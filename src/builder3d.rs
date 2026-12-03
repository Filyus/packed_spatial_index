#[cfg(feature = "parallel")]
use crate::config::DEFAULT_PARALLEL_MIN_ITEMS;
use crate::{
    build::BuildError,
    config::DEFAULT_NODE_SIZE,
    geometry::{Box3D, empty_box3d, extend_box3d},
    index3d::Index3D,
    sort3d::{
        SortKey3D, SortKey3DContext, SortKey3DStrategy, default_radix_bits_3d,
        encode_sort_by_key_3d, normalize_radix_bits_3d,
    },
    tree::{TreeLayout, normalize_node_size, try_compute_tree_layout},
};
use crate::{config::GATHER_PREFETCH_DISTANCE, traversal::prefetch_read};

/// Build parameters passed to the SoA/SIMD 3D builder.
#[cfg(any(feature = "simd", feature = "f32-storage"))]
pub(crate) struct BuildConfig3D {
    pub(crate) node_size: usize,
    pub(crate) num_items: usize,
    pub(crate) sort_key: SortKey3DStrategy,
    pub(crate) radix: bool,
    pub(crate) radix_bits: u32,
    #[cfg(feature = "parallel")]
    pub(crate) parallel: bool,
    #[cfg(feature = "parallel")]
    pub(crate) parallel_min_items: usize,
}

/// Builder for [`Index3D`] and, with the `simd` feature, `SimdIndex3D`.
///
/// # Example
///
/// ```
/// use packed_spatial_index::{Box3D, Index3DBuilder};
///
/// let mut builder = Index3DBuilder::new(2);
/// builder.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
/// builder.add(Box3D::new(5.0, 5.0, 5.0, 6.0, 6.0, 6.0));
///
/// let index = builder.finish().unwrap();
/// assert_eq!(
///     index.search(Box3D::new(0.0, 0.0, 0.0, 2.0, 2.0, 2.0)),
///     vec![0]
/// );
/// ```
#[must_use = "Index3DBuilder methods return an updated builder; assign the result or chain the call"]
pub struct Index3DBuilder {
    node_size: usize,
    num_items: usize,
    sort_key: SortKey3DStrategy,
    radix: bool,
    radix_bits: u32,
    #[cfg(feature = "parallel")]
    parallel: bool,
    #[cfg(feature = "parallel")]
    parallel_min_items: usize,
    items: Vec<Box3D>,
    agg_scalars: Option<Vec<f64>>,
    agg_masks: Option<Vec<u64>>,
}

impl Index3DBuilder {
    /// Create a builder for exactly `count` items with [`DEFAULT_NODE_SIZE`].
    pub fn new(count: usize) -> Self {
        Self {
            node_size: DEFAULT_NODE_SIZE,
            num_items: count,
            sort_key: SortKey3D::Hilbert.into(),
            radix: true,
            radix_bits: default_radix_bits_3d(),
            #[cfg(feature = "parallel")]
            parallel: false,
            #[cfg(feature = "parallel")]
            parallel_min_items: DEFAULT_PARALLEL_MIN_ITEMS,
            items: items_vec_with_root_capacity_3d(count),
            agg_scalars: None,
            agg_masks: None,
        }
    }

    /// Set the maximum number of children per tree node (clamped to `[2, 65535]`).
    pub fn node_size(mut self, node_size: usize) -> Self {
        self.node_size = normalize_node_size(node_size);
        self
    }

    /// Choose the 3D sort key (default: [`SortKey3D::Hilbert`]).
    pub fn sort_key(mut self, key: SortKey3D) -> Self {
        self.sort_key = key.into();
        self
    }

    /// Choose a 3D sort-key implementation variant.
    #[doc(hidden)]
    pub fn sort_key_strategy(mut self, key: SortKey3DStrategy) -> Self {
        self.sort_key = key;
        self
    }

    /// Use LSD radix sort on the u64 sort key instead of comparison-based sorting.
    #[doc(hidden)]
    pub fn radix(mut self, radix: bool) -> Self {
        self.radix = radix;
        self
    }

    /// Set the LSD radix-sort digit width for benchmarks and local performance tools.
    ///
    /// Values are clamped to `1..=16`; the default is 8.
    #[doc(hidden)]
    pub fn radix_sort_bits(mut self, bits: u32) -> Self {
        self.radix_bits = normalize_radix_bits_3d(bits);
        self
    }

    /// Allow adaptive parallel builds through rayon.
    ///
    /// Default is `false`. When set to `true`, rayon is used only when the item
    /// count is at least the current `parallel_min_items` threshold.
    #[cfg(feature = "parallel")]
    pub fn parallel(mut self, parallel: bool) -> Self {
        self.parallel = parallel;
        self
    }

    /// Set the minimum `count` at which [`parallel(true)`](Self::parallel)
    /// actually enables rayon.
    #[cfg(feature = "parallel")]
    pub fn parallel_min_items(mut self, min_items: usize) -> Self {
        self.parallel_min_items = min_items;
        self
    }

    /// Add one indexed box.
    #[inline]
    pub fn add(&mut self, item: Box3D) {
        self.items.push(item);
    }

    /// Reject boxes no search path can answer consistently.
    ///
    /// See [`BuildError::InvalidItemBounds`]. One pass over the items, before any
    /// of the packing work, so a rejected build costs nothing else.
    fn check_item_bounds(&self) -> Result<(), BuildError> {
        for (at, item) in self.items.iter().enumerate() {
            if !(item.min_x <= item.max_x && item.min_y <= item.max_y && item.min_z <= item.max_z) {
                return Err(BuildError::InvalidItemBounds { at });
            }
        }
        Ok(())
    }

    /// Pack the tree and return the finished 3D index.
    pub fn finish(self) -> Result<Index3D, BuildError> {
        if self.items.len() != self.num_items {
            return Err(BuildError::ItemCount {
                added: self.items.len(),
                expected: self.num_items,
            });
        }
        self.check_item_bounds()?;
        self.check_aggregate_counts()?;
        self.build()
    }

    /// Pack the tree into the SIMD-accelerated SoA 3D index.
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Index3DBuilder, Box3D};
    ///
    /// let mut builder = Index3DBuilder::new(1);
    /// builder.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
    ///
    /// let index = builder.finish_simd().unwrap();
    /// assert_eq!(index.search(Box3D::new(0.5, 0.5, 0.5, 0.5, 0.5, 0.5)), vec![0]);
    /// ```
    #[cfg(feature = "simd")]
    pub fn finish_simd(self) -> Result<crate::SimdIndex3D, BuildError> {
        if self.items.len() != self.num_items {
            return Err(BuildError::ItemCount {
                added: self.items.len(),
                expected: self.num_items,
            });
        }
        self.check_item_bounds()?;
        self.check_aggregate_counts()?;
        let config = self.config();
        let mut index = crate::index3d_soa::build_simd_index_3d(config, self.items)?;
        index.attach_aggregates(self.agg_scalars.as_deref(), self.agg_masks.as_deref());
        Ok(index)
    }

    /// Attach a per-item scalar column for the node aggregates: `values[i]` is
    /// the scalar of the item added `i`-th. Every node then stores the sum,
    /// min and max of its items' values, and
    /// [`aggregate`](crate::Index3D::aggregate) answers count / sum / min / max
    /// over any window exactly. `values.len()` must equal the item count.
    ///
    /// Aggregates are carried by both the f64 and f32 in-memory/view indexes
    /// ([`Index3D`], `SimdIndex3D`, `Index3DF32`, `SimdIndex3DF32`, and their
    /// views) and serialized as an optional `AGGR` chunk.
    pub fn aggregate_scalar(mut self, values: &[f64]) -> Self {
        self.agg_scalars = Some(values.to_vec());
        self
    }

    /// Attach a per-item category-mask column for the node aggregates:
    /// `masks[i]` is the `u64` OR-combinable mask of the item added `i`-th.
    /// `masks.len()` must equal the item count. See
    /// [`aggregate_scalar`](Self::aggregate_scalar) for what carries them.
    pub fn aggregate_mask(mut self, masks: &[u64]) -> Self {
        self.agg_masks = Some(masks.to_vec());
        self
    }

    /// Reject aggregate columns whose length does not equal the item count.
    fn check_aggregate_counts(&self) -> Result<(), BuildError> {
        if let Some(v) = &self.agg_scalars
            && v.len() != self.num_items
        {
            return Err(BuildError::AggregateCount {
                expected: self.num_items,
                got: v.len(),
            });
        }
        if let Some(v) = &self.agg_masks
            && v.len() != self.num_items
        {
            return Err(BuildError::AggregateCount {
                expected: self.num_items,
                got: v.len(),
            });
        }
        Ok(())
    }

    /// Summaries for the finished tree, or `None` when no columns were set.
    fn compute_aggregates(
        &self,
        node_size: usize,
        level_bounds: &[usize],
        indices: &[usize],
    ) -> Option<crate::aggregates::Aggregates> {
        if self.agg_scalars.is_none() && self.agg_masks.is_none() {
            return None;
        }
        Some(crate::aggregates::aggregates_for_index(
            node_size,
            level_bounds,
            indices,
            self.agg_scalars.as_deref(),
            self.agg_masks.as_deref(),
        ))
    }

    /// Pack the tree into the f32-storage 3D SIMD index.
    ///
    /// Coordinates are stored as `f32` rounded outward, halving box memory. On
    /// AVX-512 the rounded [`search`](crate::SimdIndex3DF32::search) is also
    /// *faster* than the f64 [`SimdIndex3D`](crate::SimdIndex3D) — a wider SIMD
    /// batch over half the box bytes — so it wins on speed and memory, at the cost
    /// of a few extra near-boundary hits. Use `search_exact` for exact range hits
    /// and `neighbors_exact` for exact KNN when the original f64 boxes are
    /// available. Prefer f64 indexes for exact range queries with many hits (the
    /// `*_exact` refinement is slower on broad queries) and fastest exact KNN.
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Index3DBuilder, Box3D};
    ///
    /// let mut builder = Index3DBuilder::new(1);
    /// builder.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
    ///
    /// let index = builder.finish_simd_f32().unwrap();
    /// assert!(index.search(Box3D::new(0.5, 0.5, 0.5, 0.5, 0.5, 0.5)).contains(&0));
    /// ```
    #[cfg(all(feature = "f32-storage", feature = "simd"))]
    pub fn finish_simd_f32(self) -> Result<crate::SimdIndex3DF32, BuildError> {
        self.finish_f32().map(crate::SimdIndex3DF32::from_scalar)
    }

    /// Pack the tree into the compact **scalar** f32-storage 3D index
    /// ([`Index3DF32`](crate::Index3DF32)): half the box memory of [`Index3D`],
    /// queried without SIMD. Built natively in `f32` (no transient `f64` tree).
    #[cfg(feature = "f32-storage")]
    pub fn finish_f32(self) -> Result<crate::Index3DF32, BuildError> {
        if self.items.len() != self.num_items {
            return Err(BuildError::ItemCount {
                added: self.items.len(),
                expected: self.num_items,
            });
        }
        self.check_item_bounds()?;
        self.check_aggregate_counts()?;
        let config = self.config();
        let mut index = crate::index3d_f32::build_f32_3(config, self.items)?;
        index.attach_aggregates(self.agg_scalars.as_deref(), self.agg_masks.as_deref());
        Ok(index)
    }

    #[cfg(any(feature = "simd", feature = "f32-storage"))]
    fn config(&self) -> BuildConfig3D {
        BuildConfig3D {
            node_size: self.node_size,
            num_items: self.num_items,
            sort_key: self.sort_key,
            radix: self.radix,
            radix_bits: self.radix_bits,
            #[cfg(feature = "parallel")]
            parallel: self.parallel,
            #[cfg(feature = "parallel")]
            parallel_min_items: self.parallel_min_items,
        }
    }

    fn build(self) -> Result<Index3D, BuildError> {
        let node_size = self.node_size;
        let num_items = self.num_items;
        if num_items == 0 {
            return Ok(Index3D {
                node_size,
                num_items,
                level_bounds: vec![0],
                entries: Vec::new(),
                indices: Vec::new(),
                aggregates: self.compute_aggregates(self.node_size, &[0], &[]),
            });
        }

        if num_items <= node_size {
            let aggregates = self.compute_aggregates(
                self.node_size,
                &[num_items, num_items + 1],
                &(0..num_items).chain([0]).collect::<Vec<_>>(),
            );
            return Ok(build_single_node_index_3d(
                node_size,
                num_items,
                vec![num_items, num_items + 1],
                self.items,
                aggregates,
            ));
        }

        let TreeLayout {
            level_bounds,
            num_nodes,
        } = try_compute_tree_layout(num_items, node_size)?;

        let mut entries = vec![Box3D::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0); num_nodes];
        let mut indices = vec![0usize; num_nodes];
        let items = &self.items;

        #[cfg(feature = "parallel")]
        let use_parallel = self.parallel && num_items >= self.parallel_min_items;

        let extent = extent_3d(items);
        let context = SortKey3DContext::new(extent, self.radix, self.radix_bits);
        #[cfg(feature = "parallel")]
        let context = context.parallel(use_parallel);
        let order = encode_sort_by_key_3d(items, self.sort_key, context);

        #[cfg(feature = "parallel")]
        if use_parallel {
            reorder_parallel_3d(&mut entries, &mut indices, &order, items, num_items);
        } else {
            reorder_serial_3d(&mut entries, &mut indices, &order, items);
        }
        #[cfg(not(feature = "parallel"))]
        reorder_serial_3d(&mut entries, &mut indices, &order, items);

        let mut read_pos = 0usize;
        let mut write_pos = num_items;
        for &level_end in &level_bounds[..level_bounds.len() - 1] {
            while read_pos < level_end {
                let node_index = read_pos;
                let mut node_bounds = empty_box3d();
                let mut children = 0usize;
                while children < node_size && read_pos < level_end {
                    let entry = entries[read_pos];
                    extend_box3d(&mut node_bounds, entry);
                    read_pos += 1;
                    children += 1;
                }
                entries[write_pos] = node_bounds;
                indices[write_pos] = node_index;
                write_pos += 1;
            }
        }

        let aggregates = self.compute_aggregates(self.node_size, &level_bounds, &indices);
        Ok(Index3D {
            node_size,
            num_items,
            level_bounds,
            entries,
            indices,
            aggregates,
        })
    }
}

fn items_vec_with_root_capacity_3d(count: usize) -> Vec<Box3D> {
    let capacity = count.saturating_add(1);
    if capacity <= (isize::MAX as usize) / std::mem::size_of::<Box3D>() {
        Vec::with_capacity(capacity)
    } else {
        Vec::new()
    }
}

fn reorder_serial_3d(
    entries: &mut [Box3D],
    indices: &mut [usize],
    order: &[(u64, usize)],
    items: &[Box3D],
) {
    for (slot, &(_, original)) in order.iter().enumerate() {
        if let Some(&(_, ahead)) = order.get(slot + GATHER_PREFETCH_DISTANCE) {
            prefetch_read(items.as_ptr().wrapping_add(ahead));
        }
        entries[slot] = items[original];
        indices[slot] = original;
    }
}

fn build_single_node_index_3d(
    node_size: usize,
    num_items: usize,
    level_bounds: Vec<usize>,
    mut entries: Vec<Box3D>,
    aggregates: Option<crate::aggregates::Aggregates>,
) -> Index3D {
    let mut root = empty_box3d();
    for &entry in &entries {
        extend_box3d(&mut root, entry);
    }
    entries.push(root);

    let mut indices = Vec::with_capacity(num_items + 1);
    indices.extend(0..num_items);
    indices.push(0);

    Index3D {
        node_size,
        num_items,
        level_bounds,
        entries,
        indices,
        aggregates,
    }
}

fn extent_3d(items: &[Box3D]) -> Box3D {
    let mut extent = empty_box3d();
    for &item in items {
        extend_box3d(&mut extent, item);
    }
    extent
}

#[cfg(feature = "parallel")]
fn reorder_parallel_3d(
    entries: &mut [Box3D],
    indices: &mut [usize],
    order: &[(u64, usize)],
    items: &[Box3D],
    num_items: usize,
) {
    use rayon::prelude::*;

    entries[..num_items]
        .par_iter_mut()
        .zip(indices[..num_items].par_iter_mut())
        .zip(order.par_iter())
        .for_each(|((slot_box, slot_idx), &(_, original))| {
            *slot_box = items[original];
            *slot_idx = original;
        });
}
