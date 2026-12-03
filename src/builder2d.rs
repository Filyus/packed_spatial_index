#[cfg(feature = "parallel")]
use crate::config::DEFAULT_PARALLEL_MIN_ITEMS;
use crate::{
    build::BuildError,
    config::DEFAULT_NODE_SIZE,
    geometry::{Box2D, Num, empty_box2d, extend_box2d, fold_max, fold_min},
    index2d::Index2D,
    sort2d::{
        DEFAULT_RADIX_BITS, SortKey2D, SortKey2DStrategy, SortKeyContext, encode_sort_by_key,
        normalize_radix_bits,
    },
    tree::{TreeLayout, normalize_node_size, try_compute_tree_layout},
};
use crate::{config::GATHER_PREFETCH_DISTANCE, traversal::prefetch_read};

/// Builder for [`Index2D`] and, with the `simd` feature, `SimdIndex2D`.
///
/// # Example
///
/// ```
/// use packed_spatial_index::{Index2DBuilder, Box2D};
///
/// let mut builder = Index2DBuilder::new(2);
/// builder.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
/// builder.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
///
/// let index = builder.finish().unwrap();
/// assert_eq!(index.search(Box2D::new(0.0, 0.0, 2.0, 2.0)), vec![0]);
/// ```
#[must_use = "Index2DBuilder methods return an updated builder; assign the result or chain the call"]
pub struct Index2DBuilder {
    node_size: usize,
    num_items: usize,
    sort_key: SortKey2DStrategy,
    radix: bool,
    radix_bits: u32,
    #[cfg(feature = "parallel")]
    parallel: bool,
    #[cfg(feature = "parallel")]
    parallel_min_items: usize,
    items: Vec<Box2D>,
    agg_scalars: Option<Vec<f64>>,
    agg_masks: Option<Vec<u64>>,
}

#[derive(Clone)]
#[cfg(any(feature = "simd", feature = "f32-storage"))]
pub(crate) struct BuildConfig {
    pub(crate) node_size: usize,
    pub(crate) num_items: usize,
    pub(crate) sort_key: SortKey2DStrategy,
    pub(crate) radix: bool,
    pub(crate) radix_bits: u32,
    #[cfg(feature = "parallel")]
    pub(crate) parallel: bool,
    #[cfg(feature = "parallel")]
    pub(crate) parallel_min_items: usize,
}

impl Index2DBuilder {
    /// Create a builder for exactly `count` items with [`DEFAULT_NODE_SIZE`].
    pub fn new(count: usize) -> Self {
        Index2DBuilder {
            node_size: DEFAULT_NODE_SIZE,
            num_items: count,
            sort_key: SortKey2D::Hilbert.into(),
            radix: true,
            radix_bits: DEFAULT_RADIX_BITS,
            #[cfg(feature = "parallel")]
            parallel: false,
            #[cfg(feature = "parallel")]
            parallel_min_items: DEFAULT_PARALLEL_MIN_ITEMS,
            items: items_vec_with_root_capacity_2d(count),
            agg_scalars: None,
            agg_masks: None,
        }
    }

    /// Set the maximum number of children per tree node (clamped to `[2, 65535]`).
    pub fn node_size(mut self, node_size: usize) -> Self {
        self.node_size = normalize_node_size(node_size);
        self
    }

    /// Choose the sort key (default: [`SortKey2D::Hilbert`]).
    pub fn sort_key(mut self, key: SortKey2D) -> Self {
        self.sort_key = key.into();
        self
    }

    /// Choose a sort-key implementation variant.
    #[doc(hidden)]
    pub fn sort_key_strategy(mut self, key: SortKey2DStrategy) -> Self {
        self.sort_key = key;
        self
    }

    /// Use LSD radix sort on the u32 Hilbert key instead of comparison-based sorting.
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
        self.radix_bits = normalize_radix_bits(bits);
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
    pub fn add(&mut self, item: Box2D) {
        self.items.push(item);
    }

    /// Reject boxes no search path can answer consistently.
    ///
    /// See [`BuildError::InvalidItemBounds`]. One pass over the items, before any
    /// of the packing work, so a rejected build costs nothing else.
    fn check_item_bounds(&self) -> Result<(), BuildError> {
        for (at, item) in self.items.iter().enumerate() {
            if !(item.min_x <= item.max_x && item.min_y <= item.max_y) {
                return Err(BuildError::InvalidItemBounds { at });
            }
        }
        Ok(())
    }

    /// Attach a per-item scalar column for the node aggregates: `values[i]` is
    /// the scalar of the item added `i`-th. Every node then stores the sum,
    /// min and max of its items' values, and
    /// [`aggregate`](crate::Index2D::aggregate) answers count / sum / min / max
    /// over any window exactly. `values.len()` must equal the item count.
    ///
    /// Aggregates are carried by both the f64 and f32 in-memory/view indexes
    /// ([`Index2D`], `SimdIndex2D`, `Index2DF32`, `SimdIndex2DF32`, and their
    /// views) and serialized as an optional `AGGR` chunk.
    pub fn aggregate_scalar(mut self, values: &[f64]) -> Self {
        self.agg_scalars = Some(values.to_vec());
        self
    }

    /// Attach a per-item category-mask column for the node aggregates:
    /// `masks[i]` is the `u64` OR-combinable mask of the item added `i`-th
    /// (a category bit set, a tile-id bit pattern — anything whose aggregate of
    /// interest is the bitwise OR). `masks.len()` must equal the item count.
    /// See [`aggregate_scalar`](Self::aggregate_scalar) for what carries them.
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

    /// Pack the tree and return the finished index.
    pub fn finish(self) -> Result<Index2D, BuildError> {
        check_2d_item_capacity(self.num_items)?;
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

    /// Pack the tree into the SIMD-accelerated SoA index.
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Index2DBuilder, Box2D};
    ///
    /// let mut builder = Index2DBuilder::new(1);
    /// builder.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
    ///
    /// let index = builder.finish_simd().unwrap();
    /// assert_eq!(index.search(Box2D::new(0.5, 0.5, 0.5, 0.5)), vec![0]);
    /// ```
    #[cfg(feature = "simd")]
    pub fn finish_simd(self) -> Result<crate::SimdIndex2D, BuildError> {
        check_2d_item_capacity(self.num_items)?;
        if self.items.len() != self.num_items {
            return Err(BuildError::ItemCount {
                added: self.items.len(),
                expected: self.num_items,
            });
        }
        self.check_item_bounds()?;
        self.check_aggregate_counts()?;
        let mut index = crate::index2d_soa::build_simd_index(self.config(), self.items)?;
        index.attach_aggregates(self.agg_scalars.as_deref(), self.agg_masks.as_deref());
        Ok(index)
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

    /// Pack the tree into the f32-storage SIMD index.
    ///
    /// Coordinates are stored as `f32` rounded outward, halving box memory. On
    /// AVX-512 the rounded [`search`](crate::SimdIndex2DF32::search) is also
    /// *faster* than the f64 [`SimdIndex2D`](crate::SimdIndex2D) — a wider SIMD
    /// batch over half the box bytes — so it wins on speed and memory, at the cost
    /// of a few extra near-boundary hits. Use `search_exact` for exact range hits
    /// and `neighbors_exact` for exact KNN when the original f64 boxes are
    /// available. Prefer f64 indexes for exact range queries with many hits (the
    /// `*_exact` refinement is slower on broad queries) and fastest exact KNN.
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Index2DBuilder, Box2D};
    ///
    /// let mut builder = Index2DBuilder::new(1);
    /// builder.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
    ///
    /// let index = builder.finish_simd_f32().unwrap();
    /// assert!(index.search(Box2D::new(0.5, 0.5, 0.5, 0.5)).contains(&0));
    /// ```
    #[cfg(all(feature = "f32-storage", feature = "simd"))]
    pub fn finish_simd_f32(self) -> Result<crate::SimdIndex2DF32, BuildError> {
        self.finish_f32().map(crate::SimdIndex2DF32::from_scalar)
    }

    /// Pack the tree into the compact **scalar** f32-storage 2D index
    /// ([`Index2DF32`](crate::Index2DF32)): half the box memory of [`Index2D`],
    /// queried without SIMD. Built natively in `f32` (no transient `f64` tree).
    #[cfg(feature = "f32-storage")]
    pub fn finish_f32(self) -> Result<crate::Index2DF32, BuildError> {
        check_2d_item_capacity(self.num_items)?;
        if self.items.len() != self.num_items {
            return Err(BuildError::ItemCount {
                added: self.items.len(),
                expected: self.num_items,
            });
        }
        self.check_item_bounds()?;
        self.check_aggregate_counts()?;
        let mut index = crate::index2d_f32::build_f32_2(self.config(), self.items)?;
        index.attach_aggregates(self.agg_scalars.as_deref(), self.agg_masks.as_deref());
        Ok(index)
    }

    #[cfg(any(feature = "simd", feature = "f32-storage"))]
    fn config(&self) -> BuildConfig {
        BuildConfig {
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

    fn build(self) -> Result<Index2D, BuildError> {
        let node_size = self.node_size;
        let num_items = self.num_items;
        if num_items == 0 {
            return Ok(Index2D {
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
            return Ok(build_single_node_index(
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

        let mut entries: Vec<Box2D> = vec![Box2D::new(0.0, 0.0, 0.0, 0.0); num_nodes];
        let mut indices: Vec<usize> = vec![0usize; num_nodes];
        let items = &self.items;

        #[cfg(feature = "parallel")]
        let use_parallel = self.parallel && num_items >= self.parallel_min_items;

        let mut min_x = Num::INFINITY;
        let mut min_y = Num::INFINITY;
        let mut max_x = Num::NEG_INFINITY;
        let mut max_y = Num::NEG_INFINITY;
        for b in items {
            min_x = fold_min(min_x, b.min_x);
            min_y = fold_min(min_y, b.min_y);
            max_x = fold_max(max_x, b.max_x);
            max_y = fold_max(max_y, b.max_y);
        }

        let scaled_width = u16::MAX as f64 / (max_x - min_x);
        let scaled_height = u16::MAX as f64 / (max_y - min_y);
        let context = SortKeyContext {
            scaled_width,
            scaled_height,
            min_x,
            min_y,
            radix: self.radix,
            radix_bits: self.radix_bits,
            #[cfg(feature = "parallel")]
            use_parallel,
        };

        let order = encode_sort_by_key(items, self.sort_key, context);

        #[cfg(feature = "parallel")]
        if use_parallel {
            reorder_parallel(&mut entries, &mut indices, &order, items, num_items);
        } else {
            reorder_serial(&mut entries, &mut indices, &order, items);
        }
        #[cfg(not(feature = "parallel"))]
        reorder_serial(&mut entries, &mut indices, &order, items);

        let mut read_pos = 0usize;
        let mut write_pos = num_items;
        for &level_end in &level_bounds[0..level_bounds.len() - 1] {
            while read_pos < level_end {
                let node_index = read_pos;
                let mut node_bounds = empty_box2d();
                let mut j = 0;
                while j < node_size && read_pos < level_end {
                    let b = entries[read_pos];
                    read_pos += 1;
                    extend_box2d(&mut node_bounds, b);
                    j += 1;
                }
                entries[write_pos] = node_bounds;
                indices[write_pos] = node_index;
                write_pos += 1;
            }
        }

        let aggregates = self.compute_aggregates(self.node_size, &level_bounds, &indices);
        Ok(Index2D {
            node_size,
            num_items,
            level_bounds,
            entries,
            indices,
            aggregates,
        })
    }
}

/// The 2D sort keys are `(u32 key, u32 item index)` pairs, so an index with more
/// than `u32::MAX` items cannot be built without silently truncating item indices.
#[inline]
fn check_2d_item_capacity(num_items: usize) -> Result<(), BuildError> {
    if num_items > u32::MAX as usize {
        return Err(BuildError::TreeTooLarge);
    }
    Ok(())
}

fn items_vec_with_root_capacity_2d(count: usize) -> Vec<Box2D> {
    let capacity = count.saturating_add(1);
    if capacity <= (isize::MAX as usize) / std::mem::size_of::<Box2D>() {
        Vec::with_capacity(capacity)
    } else {
        Vec::new()
    }
}

fn reorder_serial(
    entries: &mut [Box2D],
    indices: &mut [usize],
    order: &[(u32, u32)],
    items: &[Box2D],
) {
    for (slot, &(_, orig)) in order.iter().enumerate() {
        if let Some(&(_, ahead)) = order.get(slot + GATHER_PREFETCH_DISTANCE) {
            prefetch_read(items.as_ptr().wrapping_add(ahead as usize));
        }
        entries[slot] = items[orig as usize];
        indices[slot] = orig as usize;
    }
}

fn build_single_node_index(
    node_size: usize,
    num_items: usize,
    level_bounds: Vec<usize>,
    mut entries: Vec<Box2D>,
    aggregates: Option<crate::aggregates::Aggregates>,
) -> Index2D {
    let mut root = empty_box2d();
    for &b in &entries {
        extend_box2d(&mut root, b);
    }
    entries.push(root);

    let mut indices = Vec::with_capacity(num_items + 1);
    indices.extend(0..num_items);
    indices.push(0);

    Index2D {
        node_size,
        num_items,
        level_bounds,
        entries,
        indices,
        aggregates,
    }
}

#[cfg(feature = "parallel")]
fn reorder_parallel(
    entries: &mut [Box2D],
    indices: &mut [usize],
    order: &[(u32, u32)],
    items: &[Box2D],
    num_items: usize,
) {
    use rayon::prelude::*;

    entries[..num_items]
        .par_iter_mut()
        .zip(indices[..num_items].par_iter_mut())
        .zip(order.par_iter())
        .for_each(|((slot_box, slot_idx), &(_, orig))| {
            *slot_box = items[orig as usize];
            *slot_idx = orig as usize;
        });
}

#[cfg(test)]
mod tests {
    use super::check_2d_item_capacity;

    // 2D sort keys store the item index as `u32`; larger counts must be rejected
    // instead of silently truncating indices during the build.
    #[test]
    fn item_capacity_is_limited_to_u32() {
        assert!(check_2d_item_capacity(u32::MAX as usize).is_ok());
        #[cfg(target_pointer_width = "64")]
        assert!(check_2d_item_capacity(u32::MAX as usize + 1).is_err());
        #[cfg(target_pointer_width = "64")]
        assert!(check_2d_item_capacity(usize::MAX).is_err());
    }
}
