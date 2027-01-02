//! SoA 3D index variant with SIMD searches (available with the `simd` feature).
//!
//! items are stored as six separate arrays (`min_x[]`, `min_y[]`, `min_z[]`,
//! `max_x[]`, `max_y[]`, `max_z[]`). The tree is built exactly like the AoS
//! [`Index3D`](crate::Index3D); only the layout and search implementation differ.
//! This mirrors [`SimdIndex2D`](crate::SimdIndex2D) with an added Z axis.

use crate::index2d::{MASK_CHUNK, for_each_hit, frame};
use std::{collections::BinaryHeap, ops::ControlFlow};

use wide::f64x4;

mod raycast;
mod serialization;

use crate::estimate::{Estimate, box_fraction_3d, estimate_core};
#[cfg(target_arch = "x86_64")]
use crate::leftpack::{compress8, leftpack4};
use crate::{
    aggregates::{Aggregate, Aggregates, AggregatesView, aggregate_region_core},
    build::BuildError,
    builder3d::BuildConfig3D,
    config::DEFAULT_NEIGHBOR_QUEUE_CAPACITY,
    geometry::{Box3D, Overlaps3D, Point3D, fold_max, fold_min, query_covers_tree_3d},
    join::{
        DistanceTest, OverlapTest, anti_join_core, any_within_core, closest_pair_core,
        closest_pair_to_core, closest_pairs_core, closest_pairs_to_core, collect_within_switched,
        join_core, pairs_components_core, pairs_core, within_core,
    },
    neighbors::{
        ExactNeighborState, NeighborNodeState, NeighborQuery3D, NeighborState, NeighborWorkspace,
        best_first, max_distance_squared, metric_knn, push_top_k,
    },
    ordered::{
        PickHit3D, PickWorkspace, collect_ordered, collect_pick, pick_key, search_ordered_each,
        search_pick_each,
    },
    persistence::{
        LoadError, parse_aggregates, parse_index, read_f64_le_unchecked, read_u64_le_unchecked,
    },
    range::search_region_each,
    ray::Ray3D,
    sort3d::{SortKey3DContext, encode_sort_by_key_3d},
    traversal::{SearchWorkspace, upper_bound_level},
    tree::{TreeLayout, try_compute_tree_layout},
    tree_access::TreeAccess,
};
use crate::{config::GATHER_PREFETCH_DISTANCE, traversal::prefetch_read};

type Num = f64;

#[inline]
fn query_splats_3d(query: NeighborQuery3D) -> (f64x4, f64x4, f64x4, f64x4, f64x4, f64x4) {
    match query {
        NeighborQuery3D::Point(p) => {
            let x = f64x4::splat(p.x);
            let y = f64x4::splat(p.y);
            let z = f64x4::splat(p.z);
            (x, y, z, x, y, z)
        }
        NeighborQuery3D::Box(b) => (
            f64x4::splat(b.min_x),
            f64x4::splat(b.min_y),
            f64x4::splat(b.min_z),
            f64x4::splat(b.max_x),
            f64x4::splat(b.max_y),
            f64x4::splat(b.max_z),
        ),
    }
}

pub(crate) fn build_simd_index_3d(
    config: BuildConfig3D,
    items: Vec<Box3D>,
) -> Result<SimdIndex3D, BuildError> {
    let node_size = config.node_size;
    let num_items = config.num_items;

    if num_items == 0 {
        return Ok(SimdIndex3D::empty(node_size, num_items, vec![0]));
    }

    if num_items <= node_size {
        return Ok(build_single_node_soa_3d(
            node_size,
            num_items,
            vec![num_items, num_items + 1],
            items,
        ));
    }

    let TreeLayout {
        level_bounds,
        num_nodes,
    } = try_compute_tree_layout(num_items, node_size)?;

    let mut min_xs = vec![0.0f64; num_nodes];
    let mut min_ys = vec![0.0f64; num_nodes];
    let mut min_zs = vec![0.0f64; num_nodes];
    let mut max_xs = vec![0.0f64; num_nodes];
    let mut max_ys = vec![0.0f64; num_nodes];
    let mut max_zs = vec![0.0f64; num_nodes];
    let mut indices = vec![0usize; num_nodes];

    let extent = extent_3d(&items);

    #[cfg(feature = "parallel")]
    let use_parallel = config.parallel && num_items >= config.parallel_min_items;

    let context = SortKey3DContext::new(extent, config.radix, config.radix_bits);
    #[cfg(feature = "parallel")]
    let context = context.parallel(use_parallel);
    let order = encode_sort_by_key_3d(&items, config.sort_key, context);

    #[cfg(feature = "parallel")]
    let scattered_in_parallel = if use_parallel {
        reorder_parallel_soa_3d(
            &mut min_xs[..num_items],
            &mut min_ys[..num_items],
            &mut min_zs[..num_items],
            &mut max_xs[..num_items],
            &mut max_ys[..num_items],
            &mut max_zs[..num_items],
            &mut indices[..num_items],
            &order,
            &items,
        );
        true
    } else {
        false
    };
    #[cfg(not(feature = "parallel"))]
    let scattered_in_parallel = false;

    if !scattered_in_parallel {
        for (slot, &(_, orig)) in order.iter().enumerate() {
            if let Some(&(_, ahead)) = order.get(slot + GATHER_PREFETCH_DISTANCE) {
                prefetch_read(items.as_ptr().wrapping_add(ahead));
            }
            let b = items[orig];
            min_xs[slot] = b.min_x;
            min_ys[slot] = b.min_y;
            min_zs[slot] = b.min_z;
            max_xs[slot] = b.max_x;
            max_ys[slot] = b.max_y;
            max_zs[slot] = b.max_z;
            indices[slot] = orig;
        }
    }

    let mut read_pos = 0usize;
    let mut write_pos = num_items;
    for &level_end in &level_bounds[0..level_bounds.len() - 1] {
        while read_pos < level_end {
            let node_index = read_pos;
            let (mut nmnx, mut nmny, mut nmnz) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
            let (mut nmxx, mut nmxy, mut nmxz) =
                (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut j = 0;
            while j < node_size && read_pos < level_end {
                nmnx = fold_min(nmnx, min_xs[read_pos]);
                nmny = fold_min(nmny, min_ys[read_pos]);
                nmnz = fold_min(nmnz, min_zs[read_pos]);
                nmxx = fold_max(nmxx, max_xs[read_pos]);
                nmxy = fold_max(nmxy, max_ys[read_pos]);
                nmxz = fold_max(nmxz, max_zs[read_pos]);
                read_pos += 1;
                j += 1;
            }
            min_xs[write_pos] = nmnx;
            min_ys[write_pos] = nmny;
            min_zs[write_pos] = nmnz;
            max_xs[write_pos] = nmxx;
            max_ys[write_pos] = nmxy;
            max_zs[write_pos] = nmxz;
            indices[write_pos] = node_index;
            write_pos += 1;
        }
    }

    Ok(SimdIndex3D {
        node_size,
        num_items,
        level_bounds,
        min_xs,
        min_ys,
        min_zs,
        max_xs,
        max_ys,
        max_zs,
        indices,
        aggregates: None,
    })
}

fn build_single_node_soa_3d(
    node_size: usize,
    num_items: usize,
    level_bounds: Vec<usize>,
    items: Vec<Box3D>,
) -> SimdIndex3D {
    let mut min_xs = Vec::with_capacity(num_items + 1);
    let mut min_ys = Vec::with_capacity(num_items + 1);
    let mut min_zs = Vec::with_capacity(num_items + 1);
    let mut max_xs = Vec::with_capacity(num_items + 1);
    let mut max_ys = Vec::with_capacity(num_items + 1);
    let mut max_zs = Vec::with_capacity(num_items + 1);
    let mut indices = Vec::with_capacity(num_items + 1);

    let (mut rmnx, mut rmny, mut rmnz) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let (mut rmxx, mut rmxy, mut rmxz) = (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (idx, b) in items.into_iter().enumerate() {
        min_xs.push(b.min_x);
        min_ys.push(b.min_y);
        min_zs.push(b.min_z);
        max_xs.push(b.max_x);
        max_ys.push(b.max_y);
        max_zs.push(b.max_z);
        indices.push(idx);

        rmnx = fold_min(rmnx, b.min_x);
        rmny = fold_min(rmny, b.min_y);
        rmnz = fold_min(rmnz, b.min_z);
        rmxx = fold_max(rmxx, b.max_x);
        rmxy = fold_max(rmxy, b.max_y);
        rmxz = fold_max(rmxz, b.max_z);
    }

    min_xs.push(rmnx);
    min_ys.push(rmny);
    min_zs.push(rmnz);
    max_xs.push(rmxx);
    max_ys.push(rmxy);
    max_zs.push(rmxz);
    indices.push(0);

    SimdIndex3D {
        node_size,
        num_items,
        level_bounds,
        min_xs,
        min_ys,
        min_zs,
        max_xs,
        max_ys,
        max_zs,
        indices,
        aggregates: None,
    }
}

fn extent_3d(items: &[Box3D]) -> Box3D {
    let (mut mnx, mut mny, mut mnz) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let (mut mxx, mut mxy, mut mxz) = (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for b in items {
        mnx = fold_min(mnx, b.min_x);
        mny = fold_min(mny, b.min_y);
        mnz = fold_min(mnz, b.min_z);
        mxx = fold_max(mxx, b.max_x);
        mxy = fold_max(mxy, b.max_y);
        mxz = fold_max(mxz, b.max_z);
    }
    Box3D::new(mnx, mny, mnz, mxx, mxy, mxz)
}

/// Finished read-only SIMD 3D index.
///
/// Created through [`Index3DBuilder::finish_simd`](crate::Index3DBuilder::finish_simd).
/// It has the same public search and nearest-neighbor API as [`Index3D`](crate::Index3D),
/// but stores box coordinates in structure-of-arrays form for SIMD traversal.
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
#[derive(Clone)]
pub struct SimdIndex3D {
    node_size: usize,
    num_items: usize,
    level_bounds: Vec<usize>,
    min_xs: Vec<Num>,
    min_ys: Vec<Num>,
    min_zs: Vec<Num>,
    max_xs: Vec<Num>,
    max_ys: Vec<Num>,
    max_zs: Vec<Num>,
    indices: Vec<usize>,
    pub(crate) aggregates: Option<Aggregates>,
}

impl SimdIndex3D {
    /// Compute and attach the node summaries from the builder's insertion-order
    /// columns; called once by the builder at build time.
    pub(crate) fn attach_aggregates(&mut self, scalars: Option<&[f64]>, masks: Option<&[u64]>) {
        if scalars.is_none() && masks.is_none() {
            return;
        }
        self.aggregates = Some(crate::aggregates::aggregates_for_index(
            self.node_size,
            &self.level_bounds,
            &self.indices,
            scalars,
            masks,
        ));
    }

    /// Up to `max_results` items overlapping `region`, in nondecreasing `key`
    /// order.
    ///
    /// See [`Index3D::search_ordered`](crate::Index3D::search_ordered) for the
    /// admissible-lower-bound contract the `key` must satisfy and for when to
    /// prefer this over [`search_region`](Self::search_region);
    /// [`view_depth_3d`](crate::view_depth_3d) is the ready-made key for
    /// front-to-back order.
    ///
    /// The descent is scalar here, as on every frontend: a heap yields one node
    /// at a time, so there is nothing for the SIMD kernel to widen. This exists
    /// so the ordered query is available where your index already lives, not
    /// because it is faster than the owned f64 one.
    pub fn search_ordered<Q, K>(
        &self,
        region: Q,
        key: K,
        max_results: usize,
        max_key: f64,
    ) -> Vec<usize>
    where
        Q: Overlaps3D,
        K: Fn(Box3D) -> f64,
    {
        let mut results = Vec::new();
        self.search_ordered_into(region, key, max_results, max_key, &mut results);
        results
    }

    /// [`search_ordered`](Self::search_ordered) into a reused buffer (cleared first).
    pub fn search_ordered_into<Q, K>(
        &self,
        region: Q,
        key: K,
        max_results: usize,
        max_key: f64,
        results: &mut Vec<usize>,
    ) where
        Q: Overlaps3D,
        K: Fn(Box3D) -> f64,
    {
        collect_ordered(
            self,
            |b| region.overlaps_box(b),
            key,
            max_results,
            max_key,
            results,
        );
    }

    /// Visit items of `region` in nondecreasing `key` order; the visitor receives
    /// the key and may return [`ControlFlow::Break`] to stop early.
    pub fn search_ordered_each<Q, K, B, F>(
        &self,
        region: Q,
        key: K,
        max_key: f64,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        Q: Overlaps3D,
        K: Fn(Box3D) -> f64,
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        search_ordered_each(self, |b| region.overlaps_box(b), key, max_key, &mut visitor)
    }

    /// [`search_ordered_each`](Self::search_ordered_each) reusing a
    /// [`NeighborWorkspace`].
    pub fn search_ordered_each_with<Q, K, B, F>(
        &self,
        region: Q,
        key: K,
        max_key: f64,
        workspace: &mut NeighborWorkspace,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        Q: Overlaps3D,
        K: Fn(Box3D) -> f64,
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        crate::ordered::search_ordered_each_with(
            self,
            |b| region.overlaps_box(b),
            key,
            max_key,
            &mut workspace.queue,
            &mut visitor,
        )
    }
    /// Items overlapping `region`, ordered for viewport picking: pierced boxes
    /// first (near-to-far along `ray`), then grazed boxes by increasing
    /// perpendicular distance. See [`Index3D::search_pick`](crate::Index3D::search_pick).
    pub fn search_pick<Q>(&self, region: Q, ray: Ray3D, max_results: usize) -> Vec<PickHit3D>
    where
        Q: Overlaps3D,
    {
        let mut results = Vec::new();
        self.search_pick_into(region, ray, max_results, &mut results);
        results
    }

    /// [`search_pick`](Self::search_pick) into a reused result buffer (cleared
    /// first). See [`Index3D::search_pick_into`](crate::Index3D::search_pick_into).
    pub fn search_pick_into<Q>(
        &self,
        region: Q,
        ray: Ray3D,
        max_results: usize,
        results: &mut Vec<PickHit3D>,
    ) where
        Q: Overlaps3D,
    {
        collect_pick(
            self,
            max_results,
            |b| pick_key(&region, ray, b),
            results,
            &mut BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY),
        );
    }

    /// [`search_pick`](Self::search_pick) reusing a [`PickWorkspace`]. See
    /// [`Index3D::search_pick_with`](crate::Index3D::search_pick_with).
    pub fn search_pick_with<'w, Q>(
        &self,
        region: Q,
        ray: Ray3D,
        max_results: usize,
        workspace: &'w mut PickWorkspace,
    ) -> &'w [PickHit3D]
    where
        Q: Overlaps3D,
    {
        collect_pick(
            self,
            max_results,
            |b| pick_key(&region, ray, b),
            &mut workspace.results,
            &mut workspace.queue,
        );
        &workspace.results
    }

    /// Visit the items [`search_pick`](Self::search_pick) would return, in the
    /// same order. See [`Index3D::search_pick_each`](crate::Index3D::search_pick_each).
    pub fn search_pick_each<Q, B, F>(&self, region: Q, ray: Ray3D, mut visitor: F) -> ControlFlow<B>
    where
        Q: Overlaps3D,
        F: FnMut(PickHit3D) -> ControlFlow<B>,
    {
        search_pick_each(
            self,
            usize::MAX,
            |b| pick_key(&region, ray, b),
            &mut BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY),
            &mut visitor,
        )
    }
    /// Items overlapping the region `region` — any [`Overlaps3D`] shape, such as
    /// [`Frustum3D`](crate::Frustum3D) or a [`Box3D`].
    ///
    /// The `Box3D` [`search`](Self::search) stays the fast path; this walks the
    /// tree one node at a time against your shape, so reach for it when the shape
    /// is what you mean.
    ///
    /// Allocates a fresh `Vec` per call — see [`search_region_into`](Self::search_region_into),
    /// [`count_region`](Self::count_region), [`search_region_any`](Self::search_region_any).
    pub fn search_region<Q: Overlaps3D>(&self, region: Q) -> Vec<usize> {
        let mut out = Vec::new();
        self.search_region_into(region, &mut out);
        out
    }

    /// [`search_region`](Self::search_region) into a reused buffer (cleared first).
    pub fn search_region_into<Q: Overlaps3D>(&self, region: Q, out: &mut Vec<usize>) {
        out.clear();
        let _: ControlFlow<()> = self.search_region_each(region, |index| {
            out.push(index);
            ControlFlow::Continue(())
        });
    }

    /// Visit every item overlapping `region`; the visitor may return
    /// [`ControlFlow::Break`] to stop early.
    pub fn search_region_each<B, Q, F>(&self, region: Q, visitor: F) -> ControlFlow<B>
    where
        Q: Overlaps3D,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        search_region_each(
            self,
            &mut stack,
            |b| region.overlaps_box(b),
            |b| region.contains_box(b),
            visitor,
        )
    }

    /// Visit every item whose bounding box overlaps `region`, passing
    /// `covered = true` when the item comes from a subtree accepted by
    /// [`Overlaps3D::contains_box`] and `covered = false` when it was tested
    /// individually with [`Overlaps3D::overlaps_box`].
    pub fn search_region_each_covered<B, Q, F>(&self, region: Q, visitor: F) -> ControlFlow<B>
    where
        Q: Overlaps3D,
        F: FnMut(usize, bool) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        crate::range::search_region_each_covered(
            self,
            &mut stack,
            |b| region.overlaps_box(b),
            |b| region.contains_box(b),
            visitor,
        )
    }

    /// Return `true` if at least one item overlaps `region`.
    pub fn search_region_any<Q: Overlaps3D>(&self, region: Q) -> bool {
        self.search_region_each(region, |_| ControlFlow::Break(()))
            .is_break()
    }

    /// Return one item overlapping `region`, if any.
    pub fn search_region_first<Q: Overlaps3D>(&self, region: Q) -> Option<usize> {
        match self.search_region_each(region, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    /// Count the items overlapping `region` without collecting them.
    pub fn count_region<Q: Overlaps3D>(&self, region: Q) -> usize {
        let mut count = 0usize;
        let _: ControlFlow<()> = self.search_region_each(region, |_| {
            count += 1;
            ControlFlow::Continue(())
        });
        count
    }
    fn empty(node_size: usize, num_items: usize, level_bounds: Vec<usize>) -> Self {
        SimdIndex3D {
            node_size,
            num_items,
            level_bounds,
            min_xs: Vec::new(),
            min_ys: Vec::new(),
            min_zs: Vec::new(),
            max_xs: Vec::new(),
            max_ys: Vec::new(),
            max_zs: Vec::new(),
            indices: Vec::new(),
            aggregates: None,
        }
    }

    /// Number of indexed items.
    pub fn num_items(&self) -> usize {
        self.num_items
    }

    /// Whether the index has no items.
    pub fn is_empty(&self) -> bool {
        self.num_items == 0
    }

    /// Return the total extent of indexed items, or `None` for an empty index.
    pub fn extent(&self) -> Option<Box3D> {
        if self.num_items == 0 {
            None
        } else {
            let last = self.min_xs.len() - 1;
            Some(Box3D::new(
                self.min_xs[last],
                self.min_ys[last],
                self.min_zs[last],
                self.max_xs[last],
                self.max_ys[last],
                self.max_zs[last],
            ))
        }
    }

    /// Return the packed node size used by this index.
    pub fn node_size(&self) -> usize {
        self.node_size
    }

    /// Return the indices of all items whose boxes intersect `query`.
    ///
    /// Allocates a fresh `Vec` per call. For a boolean test use [`any`](Self::any)
    /// rather than `search(..).is_empty()`; in a hot loop write into a buffer you
    /// own with [`search_into`](Self::search_into) or
    /// [`search_with`](Self::search_with); to count the hits use
    /// [`count`](Self::count) and to fold over them use [`visit`](Self::visit).
    pub fn search(&self, query: Box3D) -> Vec<usize> {
        let mut out = Vec::new();
        self.search_into(query, &mut out);
        out
    }

    /// Search with a reusable result buffer.
    ///
    /// This automatically dispatches to the widest available kernel at runtime:
    /// AVX-512 (`VPCOMPRESSQ` collection), then an explicit AVX2 tier (left-pack
    /// collection), then the SSE2 `wide` fallback.
    pub fn search_into(&self, query: Box3D, out: &mut Vec<usize>) {
        let mut stack = crate::traversal::ScratchStack::take();
        self.search_avx512(query, out, &mut stack);
    }

    /// Search with reusable result and traversal buffers.
    pub fn search_with<'a>(&self, query: Box3D, workspace: &'a mut SearchWorkspace) -> &'a [usize] {
        self.search_avx512(query, &mut workspace.results, &mut workspace.stack);
        &workspace.results
    }

    /// Return `true` if at least one item intersects `query`.
    pub fn any(&self, query: Box3D) -> bool {
        self.visit(query, |_| ControlFlow::Break(())).is_break()
    }

    /// Return the number of items overlapping `query`.
    ///
    /// Counts during the traversal, so nothing is collected — prefer it to
    /// `search(query).len()`, which allocates a `Vec` to throw away.
    pub fn count(&self, query: Box3D) -> usize {
        let mut stack = crate::traversal::ScratchStack::take();
        self.count_simd_impl(query, &mut stack)
    }

    /// Count the items overlapping `query` without collecting them: whole
    /// subtrees the query contains are added by leaf-range arithmetic, leaf
    /// nodes contribute the popcount of their overlap mask, and only the
    /// internal children a query edge cuts are pushed, one packed frame each.
    /// Portable `f64x4` lanes throughout: a count has no leaf output to
    /// compress, so the intrinsic tiers would buy nothing here. The tests are
    /// four-lane, but an internal node's hits are gathered into one 64-entry
    /// mask per chunk before any is dispatched — the serial gather/containment/
    /// push chain then stays off the test loop (see `docs/performance.md`,
    /// "Profiling the two count/aggregate open questions"). An autovectorized
    /// 64-entry mask built by a plain loop over the columns was measured too
    /// and lost on small windows.
    fn count_simd_impl(&self, query: Box3D, stack: &mut Vec<usize>) -> usize {
        use crate::index2d::{MASK_CHUNK, frame};
        stack.clear();
        if self.num_items == 0 {
            return 0;
        }
        if query_covers_tree_3d(query, self.root_box()) {
            return self.num_items;
        }
        let qmxx_v = f64x4::splat(query.max_x);
        let qmnx_v = f64x4::splat(query.min_x);
        let qmxy_v = f64x4::splat(query.max_y);
        let qmny_v = f64x4::splat(query.min_y);
        let qmxz_v = f64x4::splat(query.max_z);
        let qmnz_v = f64x4::splat(query.min_z);

        let mut total = 0usize;
        let mut node_index = self.min_xs.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        let mut contained = false;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;

            if contained {
                let start = self.leaf_start_for_entry(node_index, level);
                let end = if end < self.level_bounds[level] {
                    self.leaf_start_for_entry(end, level)
                } else {
                    self.num_items
                };
                total += end - start;
            } else if is_leaf {
                let mut hits = 0u32;
                let mut pos = node_index;
                while pos + 4 <= end {
                    let mask = load4(&self.min_xs, pos).simd_le(qmxx_v)
                        & load4(&self.max_xs, pos).simd_ge(qmnx_v)
                        & load4(&self.min_ys, pos).simd_le(qmxy_v)
                        & load4(&self.max_ys, pos).simd_ge(qmny_v)
                        & load4(&self.min_zs, pos).simd_le(qmxz_v)
                        & load4(&self.max_zs, pos).simd_ge(qmnz_v);
                    hits += mask.to_bitmask().count_ones();
                    pos += 4;
                }
                while pos < end {
                    let hit = (self.min_xs[pos] <= query.max_x)
                        & (self.max_xs[pos] >= query.min_x)
                        & (self.min_ys[pos] <= query.max_y)
                        & (self.max_ys[pos] >= query.min_y)
                        & (self.min_zs[pos] <= query.max_z)
                        & (self.max_zs[pos] >= query.min_z);
                    hits += u32::from(hit);
                    pos += 1;
                }
                total += hits as usize;
            } else {
                let child_level = level - 1;
                // Mask first, dispatch after (the owned kernel's shape): the
                // per-hit gather/containment/push chain is serial, so running
                // all of a node's four-lane tests back to back before walking
                // its mask keeps that chain off the vector-test loop. A count
                // has no per-hit output, so order is free. The whole node fits
                // one mask up to 64 children — every default configuration —
                // and the chunk loop below only exists for wider nodes; the
                // straight form measured 5-10% ahead of running the chunk loop
                // once (docs/performance.md, "Profiling the two count/
                // aggregate open questions").
                if end - node_index <= MASK_CHUNK {
                    let start = node_index;
                    let mut hit_mask = 0u64;
                    let mut pos = start;
                    while pos + 4 <= end {
                        let mask = load4(&self.min_xs, pos).simd_le(qmxx_v)
                            & load4(&self.max_xs, pos).simd_ge(qmnx_v)
                            & load4(&self.min_ys, pos).simd_le(qmxy_v)
                            & load4(&self.max_ys, pos).simd_ge(qmny_v)
                            & load4(&self.min_zs, pos).simd_le(qmxz_v)
                            & load4(&self.max_zs, pos).simd_ge(qmnz_v);
                        hit_mask |= u64::from(mask.to_bitmask()) << (pos - start);
                        pos += 4;
                    }
                    while pos < end {
                        let hit = (self.min_xs[pos] <= query.max_x)
                            & (self.max_xs[pos] >= query.min_x)
                            & (self.min_ys[pos] <= query.max_y)
                            & (self.max_ys[pos] >= query.min_y)
                            & (self.min_zs[pos] <= query.max_z)
                            & (self.max_zs[pos] >= query.min_z);
                        hit_mask |= u64::from(hit) << (pos - start);
                        pos += 1;
                    }
                    let mut rest = hit_mask;
                    while rest != 0 {
                        let p = start + rest.trailing_zeros() as usize;
                        rest &= rest - 1;
                        let flag =
                            usize::from(self.query_contains_node(query, p)) * frame::CONTAINED;
                        stack.push(frame::pack(self.indices[p], child_level) | flag);
                    }
                } else {
                    let mut stop = end;
                    while stop > node_index {
                        let start = stop.saturating_sub(MASK_CHUNK).max(node_index);
                        let mut hit_mask = 0u64;
                        let mut pos = start;
                        while pos + 4 <= stop {
                            let mask = load4(&self.min_xs, pos).simd_le(qmxx_v)
                                & load4(&self.max_xs, pos).simd_ge(qmnx_v)
                                & load4(&self.min_ys, pos).simd_le(qmxy_v)
                                & load4(&self.max_ys, pos).simd_ge(qmny_v)
                                & load4(&self.min_zs, pos).simd_le(qmxz_v)
                                & load4(&self.max_zs, pos).simd_ge(qmnz_v);
                            hit_mask |= u64::from(mask.to_bitmask()) << (pos - start);
                            pos += 4;
                        }
                        while pos < stop {
                            let hit = (self.min_xs[pos] <= query.max_x)
                                & (self.max_xs[pos] >= query.min_x)
                                & (self.min_ys[pos] <= query.max_y)
                                & (self.max_ys[pos] >= query.min_y)
                                & (self.min_zs[pos] <= query.max_z)
                                & (self.max_zs[pos] >= query.min_z);
                            hit_mask |= u64::from(hit) << (pos - start);
                            pos += 1;
                        }
                        let mut rest = hit_mask;
                        while rest != 0 {
                            let p = start + rest.trailing_zeros() as usize;
                            rest &= rest - 1;
                            let flag =
                                usize::from(self.query_contains_node(query, p)) * frame::CONTAINED;
                            stack.push(frame::pack(self.indices[p], child_level) | flag);
                        }
                        stop = start;
                    }
                }
            }
            match stack.pop() {
                Some(f) => {
                    node_index = frame::node(f);
                    level = frame::level(f);
                    contained = frame::contained(f);
                }
                None => return total,
            }
        }
    }

    /// Return one intersecting item, if any.
    pub fn first(&self, query: Box3D) -> Option<usize> {
        match self.visit(query, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    /// Return up to `max_results` item indices nearest to `point`.
    pub fn neighbors(&self, point: Point3D, max_results: usize) -> Vec<usize> {
        self.neighbors_within(point, max_results, f64::INFINITY)
    }

    /// Return up to `max_results` item indices within `max_distance` of `point`.
    pub fn neighbors_within(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
    ) -> Vec<usize> {
        let mut results = Vec::new();
        self.neighbors_into(point, max_results, max_distance, &mut results);
        results
    }

    /// Nearest-neighbor search with a reusable result buffer.
    pub fn neighbors_into(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        results: &mut Vec<usize>,
    ) {
        results.clear();
        if max_results == 0 {
            return;
        }
        if max_results == 1 {
            let mut queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
            if let Some(index) =
                self.nearest_one_with_queue(NeighborQuery3D::Point(point), max_distance, &mut queue)
            {
                results.push(index);
            }
            return;
        }

        let mut top_k = BinaryHeap::with_capacity(max_results.min(self.num_items));
        let mut node_queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        self.collect_neighbors_with_queues(
            NeighborQuery3D::Point(point),
            max_results,
            max_distance,
            results,
            &mut top_k,
            &mut node_queue,
        );
    }

    /// Nearest-neighbor search with reusable result and priority-queue buffers.
    pub fn neighbors_with<'a>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        workspace: &'a mut NeighborWorkspace,
    ) -> &'a [usize] {
        workspace.results.clear();
        if max_results == 0 {
            workspace.queue.clear();
            workspace.node_queue.clear();
            return &workspace.results;
        }
        if max_results == 1 {
            workspace.queue.clear();
            if let Some(index) = self.nearest_one_with_queue(
                NeighborQuery3D::Point(point),
                max_distance,
                &mut workspace.node_queue,
            ) {
                workspace.results.push(index);
            }
            return &workspace.results;
        }

        self.collect_neighbors_with_queues(
            NeighborQuery3D::Point(point),
            max_results,
            max_distance,
            &mut workspace.results,
            &mut workspace.exact_queue,
            &mut workspace.node_queue,
        );
        &workspace.results
    }

    /// Visit items in nondecreasing squared-distance order from `point`.
    pub fn neighbors_each<B, F>(
        &self,
        point: Point3D,
        max_distance: f64,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        let mut workspace = NeighborWorkspace::with_capacity(0, DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        self.neighbors_each_with(point, max_distance, &mut workspace, visitor)
    }

    /// [`neighbors_each`](Self::neighbors_each) reusing a [`NeighborWorkspace`].
    pub fn neighbors_each_with<B, F>(
        &self,
        point: Point3D,
        max_distance: f64,
        workspace: &mut NeighborWorkspace,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        self.visit_neighbors_with_queues(
            NeighborQuery3D::Point(point),
            max_distance,
            &mut workspace.queue,
            &mut workspace.node_queue,
            &mut visitor,
        )
    }

    /// Return up to `max_results` item indices nearest to the box `query`.
    /// See [`Index2D::neighbors_of_box`](crate::Index2D::neighbors_of_box).
    pub fn neighbors_of_box(&self, query: Box3D, max_results: usize) -> Vec<usize> {
        self.neighbors_of_box_within(query, max_results, f64::INFINITY)
    }

    /// Return up to `max_results` item indices within `max_distance` of the
    /// box `query`. See [`Index2D::neighbors_of_box`](crate::Index2D::neighbors_of_box).
    pub fn neighbors_of_box_within(
        &self,
        query: Box3D,
        max_results: usize,
        max_distance: f64,
    ) -> Vec<usize> {
        let mut results = Vec::new();
        self.neighbors_of_box_into(query, max_results, max_distance, &mut results);
        results
    }

    /// Box-query nearest-neighbor search with a reusable result buffer.
    pub fn neighbors_of_box_into(
        &self,
        query: Box3D,
        max_results: usize,
        max_distance: f64,
        results: &mut Vec<usize>,
    ) {
        results.clear();
        if max_results == 0 {
            return;
        }
        if max_results == 1 {
            let mut queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
            if let Some(index) =
                self.nearest_one_with_queue(NeighborQuery3D::Box(query), max_distance, &mut queue)
            {
                results.push(index);
            }
            return;
        }

        let mut top_k = BinaryHeap::with_capacity(max_results.min(self.num_items));
        let mut node_queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        self.collect_neighbors_with_queues(
            NeighborQuery3D::Box(query),
            max_results,
            max_distance,
            results,
            &mut top_k,
            &mut node_queue,
        );
    }

    /// Box-query nearest-neighbor search with reusable result and
    /// priority-queue buffers.
    pub fn neighbors_of_box_with<'na>(
        &self,
        query: Box3D,
        max_results: usize,
        max_distance: f64,
        workspace: &'na mut NeighborWorkspace,
    ) -> &'na [usize] {
        workspace.results.clear();
        if max_results == 0 {
            workspace.queue.clear();
            workspace.node_queue.clear();
            return &workspace.results;
        }
        if max_results == 1 {
            workspace.queue.clear();
            if let Some(index) = self.nearest_one_with_queue(
                NeighborQuery3D::Box(query),
                max_distance,
                &mut workspace.node_queue,
            ) {
                workspace.results.push(index);
            }
            return &workspace.results;
        }

        self.collect_neighbors_with_queues(
            NeighborQuery3D::Box(query),
            max_results,
            max_distance,
            &mut workspace.results,
            &mut workspace.exact_queue,
            &mut workspace.node_queue,
        );
        &workspace.results
    }

    /// Visit items in nondecreasing box-to-box distance order from `query`.
    /// See [`Index2D::neighbors_of_box_each`](crate::Index2D::neighbors_of_box_each).
    pub fn neighbors_of_box_each<B, F>(
        &self,
        query: Box3D,
        max_distance: f64,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        let mut workspace = NeighborWorkspace::with_capacity(0, DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        self.neighbors_of_box_each_with(query, max_distance, &mut workspace, visitor)
    }

    /// [`neighbors_of_box_each`](Self::neighbors_of_box_each) reusing a
    /// [`NeighborWorkspace`].
    pub fn neighbors_of_box_each_with<B, F>(
        &self,
        query: Box3D,
        max_distance: f64,
        workspace: &mut NeighborWorkspace,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        self.visit_neighbors_with_queues(
            NeighborQuery3D::Box(query),
            max_distance,
            &mut workspace.queue,
            &mut workspace.node_queue,
            &mut visitor,
        )
    }

    /// Return up to `max_results` item indices nearest under a custom lower-bound
    /// `metric`. See [`Index3D::neighbors_metric`](crate::Index3D::neighbors_metric).
    pub fn neighbors_metric<M: Fn(Box3D) -> f64>(
        &self,
        metric: M,
        max_results: usize,
        max_distance: f64,
    ) -> Vec<usize> {
        let mut results = Vec::new();
        self.neighbors_metric_into(metric, max_results, max_distance, &mut results);
        results
    }

    /// [`neighbors_metric`](Self::neighbors_metric) into a reused buffer (cleared first).
    pub fn neighbors_metric_into<M: Fn(Box3D) -> f64>(
        &self,
        metric: M,
        max_results: usize,
        max_distance: f64,
        results: &mut Vec<usize>,
    ) {
        results.clear();
        let mut queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        metric_knn::collect_neighbors(
            self.tree_num_nodes(),
            self.tree_num_items(),
            self.tree_node_size(),
            |node| self.level_bounds[upper_bound_level(&self.level_bounds, node)],
            |pos| self.tree_index(pos),
            max_results,
            max_distance,
            |pos| Some(metric(self.tree_bounds(pos))),
            results,
            &mut queue,
        );
    }

    /// Visit items in nondecreasing custom-`metric` distance. See
    /// [`Index3D::neighbors_metric_each`](crate::Index3D::neighbors_metric_each).
    pub fn neighbors_metric_each<B, M, F>(
        &self,
        metric: M,
        max_distance: f64,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        M: Fn(Box3D) -> f64,
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        let mut queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        metric_knn::neighbors_each(
            self.tree_num_nodes(),
            self.tree_num_items(),
            self.tree_node_size(),
            |node| self.level_bounds[upper_bound_level(&self.level_bounds, node)],
            |pos| self.tree_index(pos),
            max_distance,
            |pos| Some(metric(self.tree_bounds(pos))),
            &mut queue,
            &mut visitor,
        )
    }

    /// Visit intersecting items without collecting a result `Vec`.
    pub fn visit<B, F>(&self, query: Box3D, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        self.visit_avx512(query, &mut stack, visitor)
    }

    /// Return every pair `(i, j)` where item `i` of `self` intersects item `j`
    /// of `other`. See [`Index2D::join`](crate::Index2D::join).
    pub fn join(&self, other: &SimdIndex3D) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let _: ControlFlow<()> = self.join_each(other, |i, j| {
            out.push((i, j));
            ControlFlow::Continue(())
        });
        out
    }

    /// Visit every intersecting pair between `self` and `other`. See
    /// [`Index2D::join_each`](crate::Index2D::join_each).
    pub fn join_each<B, F>(&self, other: &SimdIndex3D, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize, usize) -> ControlFlow<B>,
    {
        join_core(self, other, OverlapTest, visitor)
    }

    /// Return every unordered pair of distinct intersecting items within this
    /// index, each pair exactly once. See
    /// [`Index2D::pairs`](crate::Index2D::pairs).
    pub fn pairs(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let _: ControlFlow<()> = self.pairs_each(|i, j| {
            out.push((i, j));
            ControlFlow::Continue(())
        });
        out
    }

    /// Visit every unordered pair of distinct intersecting items within this
    /// index. See [`Index2D::pairs_each`](crate::Index2D::pairs_each).
    pub fn pairs_each<B, F>(&self, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize, usize) -> ControlFlow<B>,
    {
        pairs_core(self, OverlapTest, visitor)
    }

    /// Return every pair `(i, j)` where item `i` of `self` and item `j` of
    /// `other` lie within `max_distance` of each other. See
    /// [`Index2D::join_within`](crate::Index2D::join_within).
    pub fn join_within(&self, other: &SimdIndex3D, max_distance: f64) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let _: ControlFlow<()> = self.join_within_each(other, max_distance, |i, j| {
            out.push((i, j));
            ControlFlow::Continue(())
        });
        out
    }

    /// Visit every pair within `max_distance` between `self` and `other`. See
    /// [`Index2D::join_within_each`](crate::Index2D::join_within_each).
    pub fn join_within_each<B, F>(
        &self,
        other: &SimdIndex3D,
        max_distance: f64,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, usize) -> ControlFlow<B>,
    {
        join_core(self, other, DistanceTest::new(max_distance), visitor)
    }

    /// Return the ids of every item whose box lies within `max_distance` of
    /// `query`: the Euclidean distance between the two boxes is at most
    /// `max_distance`, zero when they overlap (edges are inclusive).
    ///
    /// This is the radius query — "everything within 500 m of here" — the
    /// single-index sibling of [`SimdIndex3D::join_within`]. Like every query here it
    /// is a broad phase: the box distance is a lower bound on the true
    /// distance between the underlying geometries, so hits are candidates and
    /// an exact predicate stays with the caller.
    ///
    /// A negative or NaN `max_distance` matches nothing, and `max_distance = 0.0`
    /// answers exactly [`SimdIndex3D::search`]. Result order is traversal order and is
    /// not part of the API.
    ///
    /// Allocates a fresh `Vec` per call — see
    /// [`search_within_into`](SimdIndex3D::search_within_into),
    /// [`search_within_any`](SimdIndex3D::search_within_any).
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Box3D, Index3DBuilder};
    ///
    /// let mut builder = Index3DBuilder::new(3);
    /// builder.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
    /// builder.add(Box3D::new(3.0, 0.0, 0.0, 4.0, 1.0, 1.0));
    /// builder.add(Box3D::new(50.0, 50.0, 50.0, 51.0, 51.0, 51.0));
    /// let index = builder.finish().unwrap();
    ///
    /// let mut hits = index.search_within(Box3D::new(0.5, 0.5, 0.5, 1.0, 1.0, 1.0), 2.0);
    /// hits.sort_unstable();
    /// // item 1 is exactly 2.0 away, and the bound is inclusive.
    /// assert_eq!(hits, vec![0, 1]);
    /// ```
    pub fn search_within(&self, query: Box3D, max_distance: f64) -> Vec<usize> {
        let mut out = Vec::new();
        self.search_within_into(query, max_distance, &mut out);
        out
    }

    /// [`search_within`](Self::search_within) into a reused buffer (cleared
    /// first).
    pub fn search_within_into(&self, query: Box3D, max_distance: f64, out: &mut Vec<usize>) {
        out.clear();
        self.collect_within(query, max_distance, |index| out.push(index));
    }

    /// The collect shape of the radius query, for the forms that never stop
    /// early: picks the masked or the branching traversal by the query's
    /// estimated selectivity. Both answer identically — see
    /// [`crate::join::collect_within_switched`].
    fn collect_within<F>(&self, query: Box3D, max_distance: f64, emit: F)
    where
        F: FnMut(usize),
    {
        let mut stack = crate::traversal::ScratchStack::take();
        collect_within_switched(
            self,
            query,
            max_distance,
            DistanceTest::new(max_distance),
            &mut stack,
            emit,
        );
    }

    /// Visit every item within `max_distance` of `query` without collecting a
    /// result `Vec`. See [`search_within`](Self::search_within).
    ///
    /// Return [`ControlFlow::Break`] for early exit.
    pub fn search_within_each<B, F>(
        &self,
        query: Box3D,
        max_distance: f64,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        within_core(
            self,
            query,
            DistanceTest::new(max_distance),
            &mut stack,
            visitor,
        )
    }

    /// Return `true` when at least one item lies within `max_distance` of `query`.
    ///
    /// Stops at the first hit, so it takes the prune-only descent: no
    /// whole-subtree accept is computed. See
    /// [`search_within`](Self::search_within).
    pub fn search_within_any(&self, query: Box3D, max_distance: f64) -> bool {
        any_within_core(self, query, DistanceTest::new(max_distance))
    }

    /// Count the items within `max_distance` of `query`.
    ///
    /// The same traversal as [`search_within_each`](Self::search_within_each) with a
    /// counter in place of a buffer, so nothing is allocated. Mirrors
    /// [`count`](Self::count) for the overlap query.
    pub fn count_within(&self, query: Box3D, max_distance: f64) -> usize {
        let mut count = 0usize;
        self.collect_within(query, max_distance, |_| count += 1);
        count
    }

    /// Bracket and estimate how many items `query` would hit, from node boxes
    /// alone. See [`Estimate`] and the crate's `estimate` module docs.
    ///
    /// Nodes the window contains count whole, nodes it misses are dropped,
    /// and nodes it cuts are expanded while their level is above `stop_level`
    /// and scored by the fraction of their box inside the window once it is
    /// not. `stop_level = 0` examines leaf boxes, so `lower == upper == count`;
    /// `stop_level = 1` never touches a leaf and is the cheapest bracket that
    /// still resolves single nodes. Levels count up from the leaves.
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Index3DBuilder, Box3D};
    ///
    /// let mut builder = Index3DBuilder::new(64).node_size(4);
    /// for i in 0..64 {
    ///     let v = i as f64;
    ///     builder.add(Box3D::new(v, v, v, v + 0.5, v + 0.5, v + 0.5));
    /// }
    /// let index = builder.finish_simd().unwrap();
    ///
    /// let window = Box3D::new(10.0, 10.0, 10.0, 30.2, 30.2, 30.2);
    /// let exact = index.count(window);
    /// let est = index.estimate_count(window, 1);
    /// assert!(est.lower <= exact && exact <= est.upper);
    /// assert!(est.lower as f64 <= est.estimate && est.estimate <= est.upper as f64);
    /// assert_eq!(index.estimate_count(window, 0).lower, exact);
    /// ```
    pub fn estimate_count(&self, query: Box3D, stop_level: usize) -> Estimate {
        estimate_core(
            self,
            stop_level,
            |node| node.overlaps(query),
            |node| query.contains(node),
            |node| box_fraction_3d(node, query),
        )
    }

    /// The node summaries this index carries, or `None` if it was built without
    /// any. See
    /// [`Index3DBuilder::aggregate_scalar`](crate::Index3DBuilder::aggregate_scalar).
    pub fn aggregates(&self) -> Option<&Aggregates> {
        self.aggregates.as_ref()
    }

    /// Exact aggregate over every item whose box overlaps `query`. See
    /// [`Index3D::aggregate`](crate::Index3D::aggregate); returns `None` when the
    /// index carries no aggregate columns.
    pub fn aggregate(&self, query: Box3D) -> Option<Aggregate> {
        let agg = self.aggregates.as_ref()?;
        Some(aggregate_region_core(
            self,
            agg,
            |node| node.overlaps(query),
            |node| query.contains(node),
        ))
    }

    /// Fold node aggregates over an arbitrary [`Overlaps3D`](crate::Overlaps3D)
    /// region. Subtrees accepted by `contains_box` fold in O(1); returns `None`
    /// if this index was built without aggregates.
    pub fn aggregate_region<Q: Overlaps3D>(&self, region: Q) -> Option<Aggregate> {
        let agg = self.aggregates.as_ref()?;
        Some(aggregate_region_core(
            self,
            agg,
            |node| region.overlaps_box(node),
            |node| region.contains_box(node),
        ))
    }

    /// Walk the tree with a three-way node predicate over `(Box3D, Aggregate)`.
    /// Returns `None` if this index was built without aggregates.
    pub fn search_with_aggregates_each<B, D, F>(
        &self,
        decide: D,
        visitor: F,
    ) -> Option<ControlFlow<B>>
    where
        D: FnMut(Box3D, Aggregate) -> crate::NodeDecision,
        F: FnMut(usize, bool) -> ControlFlow<B>,
    {
        let agg = self.aggregates.as_ref()?;
        Some(crate::aggregates::search_with_aggregates_each_core(
            self, agg, decide, visitor,
        ))
    }

    /// Return every unordered pair of distinct items within this index whose
    /// boxes lie within `max_distance` of each other, each pair exactly once. See
    /// [`Index2D::pairs_within`](crate::Index2D::pairs_within).
    pub fn pairs_within(&self, max_distance: f64) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let _: ControlFlow<()> = self.pairs_within_each(max_distance, |i, j| {
            out.push((i, j));
            ControlFlow::Continue(())
        });
        out
    }

    /// Visit every unordered pair of distinct items within this index whose
    /// boxes lie within `max_distance` of each other. See
    /// [`Index2D::pairs_within_each`](crate::Index2D::pairs_within_each).
    pub fn pairs_within_each<B, F>(&self, max_distance: f64, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize, usize) -> ControlFlow<B>,
    {
        pairs_core(self, DistanceTest::new(max_distance), visitor)
    }

    /// Return the ids of items of `self` with no item of `other` within
    /// `max_distance`. See [`Index2D::anti_join_within`](crate::Index2D::anti_join_within).
    pub fn anti_join_within(&self, other: &SimdIndex3D, max_distance: f64) -> Vec<usize> {
        let mut out = Vec::new();
        let _: ControlFlow<()> = self.anti_join_within_each(other, max_distance, |i| {
            out.push(i);
            ControlFlow::Continue(())
        });
        out
    }

    /// Visit every item of `self` with no item of `other` within `max_distance`.
    /// See [`Index2D::anti_join_within_each`](crate::Index2D::anti_join_within_each).
    pub fn anti_join_within_each<B, F>(
        &self,
        other: &SimdIndex3D,
        max_distance: f64,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        anti_join_core(self, other, DistanceTest::new(max_distance), visitor)
    }

    /// Label every item with the smallest item id in its component of the
    /// `max_distance`-proximity graph. See
    /// [`Index2D::pairs_within_components`](crate::Index2D::pairs_within_components).
    pub fn pairs_within_components(&self, max_distance: f64) -> Vec<usize> {
        pairs_components_core(self, DistanceTest::new(max_distance))
    }

    /// Return the closest pair of items between `self` and `other` as
    /// `(item_of_self, item_of_other, distance)`, or `None` when either index
    /// is empty.
    ///
    /// The one-answer end of the distance family: where
    /// [`SimdIndex3D::join_within`] needs an `max_distance` and reports every pair inside
    /// it, this reports the single nearest pair with no bound to guess. The
    /// traversal is best-first over node pairs and stops as soon as nothing
    /// left on the frontier can beat the pair already found.
    ///
    /// The distance is between boxes (`sqrt` of
    /// [`Box2D::distance_squared_to_box`](crate::Box2D::distance_squared_to_box)),
    /// zero when they overlap — a broad phase, like every query here, so it is
    /// a lower bound on the distance between the underlying geometries. Which
    /// pair is reported among several at the same distance is traversal order
    /// and is not part of the API.
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Box3D, Index3DBuilder};
    ///
    /// let mut a = Index3DBuilder::new(1);
    /// a.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
    /// let a = a.finish().unwrap();
    ///
    /// let mut b = Index3DBuilder::new(2);
    /// b.add(Box3D::new(90.0, 0.0, 0.0, 91.0, 1.0, 1.0));
    /// b.add(Box3D::new(3.0, 0.0, 0.0, 4.0, 1.0, 1.0));
    /// let b = b.finish().unwrap();
    ///
    /// assert_eq!(a.closest_pair_to(&b), Some((0, 1, 2.0)));
    /// ```
    pub fn closest_pair_to(&self, other: &SimdIndex3D) -> Option<(usize, usize, f64)> {
        closest_pair_to_core(self, other)
    }

    /// Return the closest pair of *distinct* items within this index as
    /// `(i, j, distance)`, or `None` for fewer than two items.
    ///
    /// See [`SimdIndex3D::closest_pair_to`] for the distance semantics. An item is never
    /// paired with itself; the order of the two ids, and which of several
    /// equally close pairs is reported, are traversal order and not part of
    /// the API.
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Box3D, Index3DBuilder};
    ///
    /// let mut builder = Index3DBuilder::new(3);
    /// builder.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
    /// builder.add(Box3D::new(3.0, 0.0, 0.0, 4.0, 1.0, 1.0));
    /// builder.add(Box3D::new(3.5, 0.0, 0.0, 4.5, 1.0, 1.0));
    /// let index = builder.finish().unwrap();
    ///
    /// // Items 1 and 2 overlap, so they are zero apart.
    /// let (i, j, distance) = index.closest_pair().unwrap();
    /// assert_eq!((i.min(j), i.max(j)), (1, 2));
    /// assert_eq!(distance, 0.0);
    /// ```
    pub fn closest_pair(&self) -> Option<(usize, usize, f64)> {
        closest_pair_core(self)
    }

    /// Return the `k` closest pairs of distinct items within this index. See
    /// [`crate::Index3D::closest_pairs`].
    pub fn closest_pairs(&self, k: usize) -> Vec<(usize, usize, f64)> {
        closest_pairs_core(self, k, f64::INFINITY)
    }

    /// Return up to `k` closest pairs of distinct items within this index
    /// that are at most `max_distance` apart. See [`crate::Index3D::closest_pairs`].
    pub fn closest_pairs_within(&self, k: usize, max_distance: f64) -> Vec<(usize, usize, f64)> {
        closest_pairs_core(self, k, max_distance)
    }

    /// Return the `k` closest pairs of items between this index and `other`.
    /// See [`crate::Index3D::closest_pairs_to`].
    pub fn closest_pairs_to(&self, other: &SimdIndex3D, k: usize) -> Vec<(usize, usize, f64)> {
        closest_pairs_to_core(self, other, k, f64::INFINITY)
    }

    /// Return up to `k` closest pairs of items between this index and `other`
    /// that are at most `max_distance` apart. See [`crate::Index3D::closest_pairs_to`].
    pub fn closest_pairs_to_within(
        &self,
        other: &SimdIndex3D,
        k: usize,
        max_distance: f64,
    ) -> Vec<(usize, usize, f64)> {
        closest_pairs_to_core(self, other, k, max_distance)
    }

    fn collect_neighbors_with_queues(
        &self,
        query: NeighborQuery3D,
        max_results: usize,
        max_distance: f64,
        results: &mut Vec<usize>,
        top_k: &mut BinaryHeap<ExactNeighborState>,
        node_queue: &mut BinaryHeap<NeighborNodeState>,
    ) {
        top_k.clear();
        node_queue.clear();
        let Some(mut cutoff) = max_distance_squared(max_distance) else {
            return;
        };
        if self.num_items == 0 || max_results == 0 || !query.is_valid() {
            return;
        }
        let root_index = self.min_xs.len() - 1;
        if cutoff.is_finite() && self.distance_squared_at(root_index, query) > cutoff {
            return;
        }

        let (q_min_x, q_min_y, q_min_z, q_max_x, q_max_y, q_max_z) = query_splats_3d(query);
        let zero = f64x4::splat(0.0);
        let mut cutoff_v = f64x4::splat(cutoff);
        let mut node_index = root_index;

        loop {
            let upper = upper_bound_level(&self.level_bounds, node_index);
            let end = (node_index + self.node_size).min(self.level_bounds[upper]);
            let is_leaf = node_index < self.num_items;

            let mut pos = node_index;
            while pos + 4 <= end {
                let dx = (load4(&self.min_xs, pos) - q_max_x)
                    .fast_max(q_min_x - load4(&self.max_xs, pos))
                    .fast_max(zero);
                let dy = (load4(&self.min_ys, pos) - q_max_y)
                    .fast_max(q_min_y - load4(&self.max_ys, pos))
                    .fast_max(zero);
                let dz = (load4(&self.min_zs, pos) - q_max_z)
                    .fast_max(q_min_z - load4(&self.max_zs, pos))
                    .fast_max(zero);
                let d2 = dx * dx + dy * dy + dz * dz;
                let mut bits = d2.simd_le(cutoff_v).to_bitmask();
                if bits != 0 {
                    let da = d2.to_array();
                    if is_leaf {
                        while bits != 0 {
                            let k = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let d = da[k];
                            if d <= cutoff
                                && push_top_k(
                                    top_k,
                                    max_results,
                                    self.indices[pos + k],
                                    d,
                                    &mut cutoff,
                                )
                            {
                                cutoff_v = f64x4::splat(cutoff);
                            }
                        }
                    } else {
                        while bits != 0 {
                            let k = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            node_queue.push(NeighborNodeState::new(self.indices[pos + k], da[k]));
                        }
                    }
                }
                pos += 4;
            }
            while pos < end {
                let d = self.distance_squared_at(pos, query);
                if d <= cutoff {
                    if is_leaf {
                        if push_top_k(top_k, max_results, self.indices[pos], d, &mut cutoff) {
                            cutoff_v = f64x4::splat(cutoff);
                        }
                    } else {
                        node_queue.push(NeighborNodeState::new(self.indices[pos], d));
                    }
                }
                pos += 1;
            }

            match node_queue.pop() {
                Some(node) if node.dist <= cutoff => {
                    if let Some(next) = node_queue.peek() {
                        self.prefetch_node(next.index);
                    }
                    node_index = node.index;
                }
                _ => break,
            }
        }

        let n = top_k.len();
        results.resize(n, 0);
        for slot in results.iter_mut().rev() {
            *slot = top_k.pop().unwrap().index;
        }
    }

    fn nearest_one_with_queue(
        &self,
        query: NeighborQuery3D,
        max_distance: f64,
        queue: &mut BinaryHeap<NeighborNodeState>,
    ) -> Option<usize> {
        queue.clear();
        let mut best_dist = max_distance_squared(max_distance)?;
        if self.num_items == 0 || !query.is_valid() {
            return None;
        }
        let (q_min_x, q_min_y, q_min_z, q_max_x, q_max_y, q_max_z) = query_splats_3d(query);
        let zero = f64x4::splat(0.0);
        let mut cutoff = f64x4::splat(best_dist);
        let mut best_index = None;
        let mut node_index = self.min_xs.len() - 1;

        loop {
            let upper = upper_bound_level(&self.level_bounds, node_index);
            let end = (node_index + self.node_size).min(self.level_bounds[upper]);
            let is_leaf = node_index < self.num_items;

            let mut pos = node_index;
            while pos + 4 <= end {
                let dx = (load4(&self.min_xs, pos) - q_max_x)
                    .fast_max(q_min_x - load4(&self.max_xs, pos))
                    .fast_max(zero);
                let dy = (load4(&self.min_ys, pos) - q_max_y)
                    .fast_max(q_min_y - load4(&self.max_ys, pos))
                    .fast_max(zero);
                let dz = (load4(&self.min_zs, pos) - q_max_z)
                    .fast_max(q_min_z - load4(&self.max_zs, pos))
                    .fast_max(zero);
                let d2 = dx * dx + dy * dy + dz * dz;
                let mut bits = d2.simd_le(cutoff).to_bitmask();
                if bits != 0 {
                    let da = d2.to_array();
                    if is_leaf {
                        while bits != 0 {
                            let k = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let d = da[k];
                            if d > best_dist {
                                continue;
                            }
                            let item = self.indices[pos + k];
                            if best_index.is_none_or(|best| d < best_dist || item < best) {
                                best_dist = d;
                                best_index = Some(item);
                                cutoff = f64x4::splat(best_dist);
                            }
                        }
                    } else {
                        while bits != 0 {
                            let k = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            queue.push(NeighborNodeState::new(self.indices[pos + k], da[k]));
                        }
                    }
                }
                pos += 4;
            }
            while pos < end {
                let d = self.distance_squared_at(pos, query);
                if d <= best_dist {
                    if is_leaf {
                        let item = self.indices[pos];
                        if best_index.is_none_or(|best| d < best_dist || item < best) {
                            best_dist = d;
                            best_index = Some(item);
                            cutoff = f64x4::splat(best_dist);
                        }
                    } else {
                        queue.push(NeighborNodeState::new(self.indices[pos], d));
                    }
                }
                pos += 1;
            }

            match queue.pop() {
                Some(state) if state.dist <= best_dist => {
                    if let Some(next) = queue.peek() {
                        self.prefetch_node(next.index);
                    }
                    node_index = state.index;
                }
                _ => return best_index,
            }
        }
    }

    fn visit_neighbors_with_queues<B, F>(
        &self,
        query: NeighborQuery3D,
        max_distance: f64,
        item_queue: &mut BinaryHeap<NeighborState>,
        node_queue: &mut BinaryHeap<NeighborNodeState>,
        visitor: &mut F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        item_queue.clear();
        node_queue.clear();
        let Some(max_dist_sq) = max_distance_squared(max_distance) else {
            return ControlFlow::Continue(());
        };
        if self.num_items == 0 || !query.is_valid() {
            return ControlFlow::Continue(());
        }
        let root_index = self.min_xs.len() - 1;
        let root_dist = self.distance_squared_at(root_index, query);
        if root_dist > max_dist_sq {
            return ControlFlow::Continue(());
        }
        node_queue.push(NeighborNodeState::new(root_index, root_dist));

        let (q_min_x, q_min_y, q_min_z, q_max_x, q_max_y, q_max_z) = query_splats_3d(query);
        let zero = f64x4::splat(0.0);
        let cutoff = f64x4::splat(max_dist_sq);

        loop {
            while let Some(&node) = node_queue.peek() {
                if node.dist > max_dist_sq {
                    break;
                }
                if item_queue.peek().is_some_and(|item| item.dist < node.dist) {
                    break;
                }

                let node = node_queue.pop().unwrap();
                if let Some(next) = node_queue.peek() {
                    self.prefetch_node(next.index);
                }
                let upper = upper_bound_level(&self.level_bounds, node.index);
                let end = (node.index + self.node_size).min(self.level_bounds[upper]);
                let is_leaf = node.index < self.num_items;

                let mut pos = node.index;
                while pos + 4 <= end {
                    let dx = (load4(&self.min_xs, pos) - q_max_x)
                        .fast_max(q_min_x - load4(&self.max_xs, pos))
                        .fast_max(zero);
                    let dy = (load4(&self.min_ys, pos) - q_max_y)
                        .fast_max(q_min_y - load4(&self.max_ys, pos))
                        .fast_max(zero);
                    let dz = (load4(&self.min_zs, pos) - q_max_z)
                        .fast_max(q_min_z - load4(&self.max_zs, pos))
                        .fast_max(zero);
                    let d2 = dx * dx + dy * dy + dz * dz;
                    let mut bits = d2.simd_le(cutoff).to_bitmask();
                    if bits != 0 {
                        let da = d2.to_array();
                        if is_leaf {
                            while bits != 0 {
                                let k = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                item_queue.push(NeighborState::new(
                                    self.indices[pos + k],
                                    true,
                                    da[k],
                                ));
                            }
                        } else {
                            while bits != 0 {
                                let k = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                node_queue
                                    .push(NeighborNodeState::new(self.indices[pos + k], da[k]));
                            }
                        }
                    }
                    pos += 4;
                }
                while pos < end {
                    let d = self.distance_squared_at(pos, query);
                    if d <= max_dist_sq {
                        if is_leaf {
                            item_queue.push(NeighborState::new(self.indices[pos], true, d));
                        } else {
                            node_queue.push(NeighborNodeState::new(self.indices[pos], d));
                        }
                    }
                    pos += 1;
                }
            }

            match item_queue.pop() {
                Some(state) if state.dist <= max_dist_sq => visitor(state.index, state.dist)?,
                _ => return ControlFlow::Continue(()),
            }
        }
    }

    #[inline]
    fn distance_squared_at(&self, pos: usize, query: NeighborQuery3D) -> f64 {
        query.distance_squared_to(Box3D::new(
            self.min_xs[pos],
            self.min_ys[pos],
            self.min_zs[pos],
            self.max_xs[pos],
            self.max_ys[pos],
            self.max_zs[pos],
        ))
    }

    /// Same as [`visit`](SimdIndex3D::visit), but the traversal stack is reused by the caller.
    #[doc(hidden)]
    pub fn visit_simd<B, F>(
        &self,
        query: Box3D,
        stack: &mut Vec<usize>,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.visit_simd_impl::<B, F>(query, stack, visitor)
    }

    /// AVX-512 visitor path, falling back to [`visit_simd`](SimdIndex3D::visit_simd).
    #[doc(hidden)]
    pub fn visit_avx512<B, F>(
        &self,
        query: Box3D,
        stack: &mut Vec<usize>,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") {
                // SAFETY: this branch is selected only after checking avx512f availability.
                return unsafe { self.visit_avx512_impl::<B, F>(query, stack, visitor) };
            }
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: selected only after checking avx2 availability.
                return unsafe { self.visit_avx2_impl::<B, F>(query, stack, visitor) };
            }
        }
        self.visit_simd(query, stack, visitor)
    }

    /// Force the AVX2 visit path (doc-hidden; for benchmarks/tests).
    #[doc(hidden)]
    pub fn visit_avx2<B, F>(
        &self,
        query: Box3D,
        stack: &mut Vec<usize>,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: guarded by the avx2 feature check.
                return unsafe { self.visit_avx2_impl::<B, F>(query, stack, visitor) };
            }
        }
        self.visit_simd(query, stack, visitor)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn visit_avx2_impl<B, F>(
        &self,
        query: Box3D,
        stack: &mut Vec<usize>,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        use std::arch::x86_64::*;

        stack.clear();
        if self.num_items == 0 {
            return ControlFlow::Continue(());
        }
        if query_covers_tree_3d(query, self.root_box()) {
            for &index in &self.indices[..self.num_items] {
                visitor(index)?;
            }
            return ControlFlow::Continue(());
        }
        let qmxx_v = _mm256_set1_pd(query.max_x);
        let qmnx_v = _mm256_set1_pd(query.min_x);
        let qmxy_v = _mm256_set1_pd(query.max_y);
        let qmny_v = _mm256_set1_pd(query.min_y);
        let qmxz_v = _mm256_set1_pd(query.max_z);
        let qmnz_v = _mm256_set1_pd(query.min_z);

        let mut node_index = self.min_xs.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        let mut contained = false;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;

            if contained {
                let start = self.leaf_start_for_entry(node_index, level);
                let end = if end < self.level_bounds[level] {
                    self.leaf_start_for_entry(end, level)
                } else {
                    self.num_items
                };
                for &index in &self.indices[start..end] {
                    visitor(index)?;
                }
            } else {
                let child_level = if is_leaf { 0 } else { level - 1 };
                let mut pos = node_index;
                while pos + 4 <= end {
                    // SAFETY: `pos + 4 <= end`, and `end` is bounded by the array length.
                    let (mnx, mxx, mny, mxy, mnz, mxz) = unsafe {
                        (
                            _mm256_loadu_pd(self.min_xs.as_ptr().add(pos)),
                            _mm256_loadu_pd(self.max_xs.as_ptr().add(pos)),
                            _mm256_loadu_pd(self.min_ys.as_ptr().add(pos)),
                            _mm256_loadu_pd(self.max_ys.as_ptr().add(pos)),
                            _mm256_loadu_pd(self.min_zs.as_ptr().add(pos)),
                            _mm256_loadu_pd(self.max_zs.as_ptr().add(pos)),
                        )
                    };
                    let overlap = _mm256_and_pd(
                        _mm256_and_pd(
                            _mm256_and_pd(
                                _mm256_cmp_pd::<_CMP_LE_OQ>(mnx, qmxx_v),
                                _mm256_cmp_pd::<_CMP_GE_OQ>(mxx, qmnx_v),
                            ),
                            _mm256_and_pd(
                                _mm256_cmp_pd::<_CMP_LE_OQ>(mny, qmxy_v),
                                _mm256_cmp_pd::<_CMP_GE_OQ>(mxy, qmny_v),
                            ),
                        ),
                        _mm256_and_pd(
                            _mm256_cmp_pd::<_CMP_LE_OQ>(mnz, qmxz_v),
                            _mm256_cmp_pd::<_CMP_GE_OQ>(mxz, qmnz_v),
                        ),
                    );
                    let mut bits = _mm256_movemask_pd(overlap) as usize;
                    if is_leaf {
                        while bits != 0 {
                            let k = bits.trailing_zeros() as usize;
                            visitor(self.indices[pos + k])?;
                            bits &= bits - 1;
                        }
                    } else {
                        let contains = _mm256_and_pd(
                            _mm256_and_pd(
                                _mm256_and_pd(
                                    _mm256_cmp_pd::<_CMP_GE_OQ>(mnx, qmnx_v),
                                    _mm256_cmp_pd::<_CMP_LE_OQ>(mxx, qmxx_v),
                                ),
                                _mm256_and_pd(
                                    _mm256_cmp_pd::<_CMP_GE_OQ>(mny, qmny_v),
                                    _mm256_cmp_pd::<_CMP_LE_OQ>(mxy, qmxy_v),
                                ),
                            ),
                            _mm256_and_pd(
                                _mm256_cmp_pd::<_CMP_GE_OQ>(mnz, qmnz_v),
                                _mm256_cmp_pd::<_CMP_LE_OQ>(mxz, qmxz_v),
                            ),
                        );
                        let cbits = _mm256_movemask_pd(contains) as usize;
                        while bits != 0 {
                            let k = bits.trailing_zeros() as usize;
                            stack.push(self.indices[pos + k]);
                            stack.push(encode_level(child_level, cbits & (1 << k) != 0));
                            bits &= bits - 1;
                        }
                    }
                    pos += 4;
                }

                while pos < end {
                    if self.hit_scalar(pos, query) {
                        let index = self.indices[pos];
                        if is_leaf {
                            visitor(index)?;
                        } else {
                            stack.push(index);
                            stack.push(encode_level(
                                child_level,
                                self.query_contains_node(query, pos),
                            ));
                        }
                    }
                    pos += 1;
                }
            }

            if stack.len() > 1 {
                let encoded = stack.pop().unwrap();
                level = encoded & LEVEL_MASK;
                contained = (encoded & CONTAINED_FLAG) != 0;
                node_index = stack.pop().unwrap();
            } else {
                return ControlFlow::Continue(());
            }
        }
    }

    /// Element-by-element traversal (SoA layout, branchless `overlaps`).
    #[doc(hidden)]
    pub fn search_scalar(&self, query: Box3D, out: &mut Vec<usize>, stack: &mut Vec<usize>) {
        out.clear();
        stack.clear();
        if self.num_items == 0 {
            return;
        }
        if query_covers_tree_3d(query, self.root_box()) {
            out.extend_from_slice(&self.indices[..self.num_items]);
            return;
        }
        let mut node_index = self.min_xs.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;
            for pos in node_index..end {
                if !self.hit_scalar(pos, query) {
                    continue;
                }
                let index = self.indices[pos];
                if is_leaf {
                    out.push(index);
                } else {
                    stack.push(index);
                    stack.push(level - 1);
                }
            }
            if stack.len() > 1 {
                level = stack.pop().unwrap();
                node_index = stack.pop().unwrap();
            } else {
                return;
            }
        }
    }

    #[inline]
    fn hit_scalar(&self, pos: usize, query: Box3D) -> bool {
        (self.min_xs[pos] <= query.max_x)
            & (self.max_xs[pos] >= query.min_x)
            & (self.min_ys[pos] <= query.max_y)
            & (self.max_ys[pos] >= query.min_y)
            & (self.min_zs[pos] <= query.max_z)
            & (self.max_zs[pos] >= query.min_z)
    }

    /// Total extent box, stored as the last node. Callers must ensure the index is
    /// non-empty.
    #[inline]
    fn root_box(&self) -> Box3D {
        let last = self.min_xs.len() - 1;
        Box3D::new(
            self.min_xs[last],
            self.min_ys[last],
            self.min_zs[last],
            self.max_xs[last],
            self.max_ys[last],
            self.max_zs[last],
        )
    }

    /// True when `query` fully contains the box stored at `pos`.
    ///
    /// The AVX2 and AVX-512 kernels below fold this into a second lane mask off the
    /// vectors the overlap test already loaded, and the portable `wide::f64x4`
    /// kernels deliberately do **not**. Porting the mask here was tried and
    /// measured worse: callgrind, 1000 queries over 100k boxes, `search_simd`,
    /// +9.9% instructions and +8.6% data refs in 2D, +13.7% / +8.3% in 3D. Four
    /// (2D) or six (3D) `f64x4` column vectors plus the query splats do not fit
    /// baseline SSE2's sixteen `xmm` registers once they have to stay live across
    /// the lane-extraction loop, and the extra data refs are the spills. The
    /// scalar test below is only reached for a hit *internal* child and
    /// short-circuits on the first failing axis, so it is the cheaper shape here.
    /// The intrinsic kernels do not have the problem because they run 256/512-bit
    /// lanes, one register per column.
    #[inline]
    fn query_contains_node(&self, query: Box3D, pos: usize) -> bool {
        query.min_x <= self.min_xs[pos]
            && self.max_xs[pos] <= query.max_x
            && query.min_y <= self.min_ys[pos]
            && self.max_ys[pos] <= query.max_y
            && query.min_z <= self.min_zs[pos]
            && self.max_zs[pos] <= query.max_z
    }

    /// Append every leaf index under the entry at `node_index` (a node at `level`)
    /// without per-item overlap tests, used when the query fully contains the node.
    #[inline]
    fn extend_contained_leaf_indices(
        &self,
        node_index: usize,
        end: usize,
        level: usize,
        out: &mut Vec<usize>,
    ) {
        let start = self.leaf_start_for_entry(node_index, level);
        let end = if end < self.level_bounds[level] {
            self.leaf_start_for_entry(end, level)
        } else {
            self.num_items
        };
        out.extend_from_slice(&self.indices[start..end]);
    }

    /// Walk a node entry down to the leaf-array position where its subtree begins.
    #[inline]
    fn leaf_start_for_entry(&self, mut index: usize, mut level: usize) -> usize {
        while level > 0 {
            index = self.indices[index];
            level -= 1;
        }
        index
    }

    /// AVX2/SSE path through `wide::f64x4`.
    #[doc(hidden)]
    pub fn search_simd(&self, query: Box3D, out: &mut Vec<usize>, stack: &mut Vec<usize>) {
        self.search_simd_impl::<1>(query, out, stack);
    }

    /// Run the portable search kernel on a chosen internal-node dispatch
    /// shape: 0 dispatches per 4 lanes, 1 (the default) builds one mask for
    /// the whole node first. Hidden, and performance-only — the two return
    /// identical results. It exists so `benches/paired_simd_search.rs` can
    /// time both in one binary, which is how the default was chosen.
    #[doc(hidden)]
    pub fn search_shape<const SHAPE: u8>(
        &self,
        query: Box3D,
        out: &mut Vec<usize>,
        stack: &mut Vec<usize>,
    ) {
        self.search_simd_impl::<SHAPE>(query, out, stack);
    }

    fn search_simd_impl<const SHAPE: u8>(
        &self,
        query: Box3D,
        out: &mut Vec<usize>,
        stack: &mut Vec<usize>,
    ) {
        out.clear();
        stack.clear();
        if self.num_items == 0 {
            return;
        }
        if query_covers_tree_3d(query, self.root_box()) {
            out.extend_from_slice(&self.indices[..self.num_items]);
            return;
        }
        let qmxx_v = f64x4::splat(query.max_x);
        let qmnx_v = f64x4::splat(query.min_x);
        let qmxy_v = f64x4::splat(query.max_y);
        let qmny_v = f64x4::splat(query.min_y);
        let qmxz_v = f64x4::splat(query.max_z);
        let qmnz_v = f64x4::splat(query.min_z);

        let mut node_index = self.min_xs.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        let mut contained = false;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;

            if contained {
                self.extend_contained_leaf_indices(node_index, end, level, out);
            } else if SHAPE == 1 && !is_leaf && end - node_index <= 64 {
                // Mask first, dispatch after: see the 2D twin for the
                // reasoning and the numbers.
                let child_level = level - 1;
                let start = node_index;
                let mut hit_mask = 0u64;
                let mut pos = start;
                while pos + 4 <= end {
                    let mask = load4(&self.min_xs, pos).simd_le(qmxx_v)
                        & load4(&self.max_xs, pos).simd_ge(qmnx_v)
                        & load4(&self.min_ys, pos).simd_le(qmxy_v)
                        & load4(&self.max_ys, pos).simd_ge(qmny_v)
                        & load4(&self.min_zs, pos).simd_le(qmxz_v)
                        & load4(&self.max_zs, pos).simd_ge(qmnz_v);
                    hit_mask |= u64::from(mask.to_bitmask()) << (pos - start);
                    pos += 4;
                }
                while pos < end {
                    hit_mask |= u64::from(self.hit_scalar(pos, query)) << (pos - start);
                    pos += 1;
                }
                let mut rest = hit_mask;
                while rest != 0 {
                    let p = start + rest.trailing_zeros() as usize;
                    rest &= rest - 1;
                    stack.push(self.indices[p]);
                    stack.push(encode_level(
                        child_level,
                        self.query_contains_node(query, p),
                    ));
                }
            } else {
                let child_level = if is_leaf { 0 } else { level - 1 };
                let mut pos = node_index;
                while pos + 4 <= end {
                    let mask = load4(&self.min_xs, pos).simd_le(qmxx_v)
                        & load4(&self.max_xs, pos).simd_ge(qmnx_v)
                        & load4(&self.min_ys, pos).simd_le(qmxy_v)
                        & load4(&self.max_ys, pos).simd_ge(qmny_v)
                        & load4(&self.min_zs, pos).simd_le(qmxz_v)
                        & load4(&self.max_zs, pos).simd_ge(qmnz_v);
                    let bits = mask.to_bitmask();
                    // Drain the set bits instead of testing all four lanes. This kernel
                    // always processes every hit, so the `tzcnt` never lands on a critical
                    // path — unlike `visit_simd_impl`, whose visitor may break, where the
                    // same rewrite measured 11% SLOWER on `index3d_simd_search/
                    // uniform_simd_any_wide4` despite fewer instructions, branches and
                    // mispredicts. Leave that one on the four-lane form.
                    let mut rest = bits;
                    while rest != 0 {
                        let k = rest.trailing_zeros() as usize;
                        rest &= rest - 1;
                        let p = pos + k;
                        let index = self.indices[p];
                        if is_leaf {
                            out.push(index);
                        } else {
                            stack.push(index);
                            stack.push(encode_level(
                                child_level,
                                self.query_contains_node(query, p),
                            ));
                        }
                    }
                    pos += 4;
                }

                while pos < end {
                    if self.hit_scalar(pos, query) {
                        let index = self.indices[pos];
                        if is_leaf {
                            out.push(index);
                        } else {
                            stack.push(index);
                            stack.push(encode_level(
                                child_level,
                                self.query_contains_node(query, pos),
                            ));
                        }
                    }
                    pos += 1;
                }
            }

            if stack.len() > 1 {
                let encoded = stack.pop().unwrap();
                level = encoded & LEVEL_MASK;
                contained = (encoded & CONTAINED_FLAG) != 0;
                node_index = stack.pop().unwrap();
            } else {
                return;
            }
        }
    }

    fn visit_simd_impl<B, F>(
        &self,
        query: Box3D,
        stack: &mut Vec<usize>,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        stack.clear();
        if self.num_items == 0 {
            return ControlFlow::Continue(());
        }
        if query_covers_tree_3d(query, self.root_box()) {
            for &index in &self.indices[..self.num_items] {
                visitor(index)?;
            }
            return ControlFlow::Continue(());
        }
        let qmxx_v = f64x4::splat(query.max_x);
        let qmnx_v = f64x4::splat(query.min_x);
        let qmxy_v = f64x4::splat(query.max_y);
        let qmny_v = f64x4::splat(query.min_y);
        let qmxz_v = f64x4::splat(query.max_z);
        let qmnz_v = f64x4::splat(query.min_z);

        let mut node_index = self.min_xs.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        let mut contained = false;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;

            if contained {
                let start = self.leaf_start_for_entry(node_index, level);
                let end = if end < self.level_bounds[level] {
                    self.leaf_start_for_entry(end, level)
                } else {
                    self.num_items
                };
                for &index in &self.indices[start..end] {
                    visitor(index)?;
                }
            } else {
                // Guarded against underflow for a single leaf-level node (`level == 0`);
                // `child_level` is only read on the internal-node push paths.
                let child_level = if is_leaf { 0 } else { level - 1 };
                let mut pos = node_index;
                while pos + 4 <= end {
                    let mask = load4(&self.min_xs, pos).simd_le(qmxx_v)
                        & load4(&self.max_xs, pos).simd_ge(qmnx_v)
                        & load4(&self.min_ys, pos).simd_le(qmxy_v)
                        & load4(&self.max_ys, pos).simd_ge(qmny_v)
                        & load4(&self.min_zs, pos).simd_le(qmxz_v)
                        & load4(&self.max_zs, pos).simd_ge(qmnz_v);
                    let bits = mask.to_bitmask();
                    if bits != 0 {
                        for k in 0..4 {
                            if bits & (1 << k) != 0 {
                                let p = pos + k;
                                let index = self.indices[p];
                                if is_leaf {
                                    visitor(index)?;
                                } else {
                                    stack.push(index);
                                    stack.push(encode_level(
                                        child_level,
                                        self.query_contains_node(query, p),
                                    ));
                                }
                            }
                        }
                    }
                    pos += 4;
                }

                while pos < end {
                    if self.hit_scalar(pos, query) {
                        let index = self.indices[pos];
                        if is_leaf {
                            visitor(index)?;
                        } else {
                            stack.push(index);
                            stack.push(encode_level(
                                child_level,
                                self.query_contains_node(query, pos),
                            ));
                        }
                    }
                    pos += 1;
                }
            }

            if stack.len() > 1 {
                let encoded = stack.pop().unwrap();
                level = encoded & LEVEL_MASK;
                contained = (encoded & CONTAINED_FLAG) != 0;
                node_index = stack.pop().unwrap();
            } else {
                return ControlFlow::Continue(());
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn visit_avx512_impl<B, F>(
        &self,
        query: Box3D,
        stack: &mut Vec<usize>,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        use std::arch::x86_64::*;

        stack.clear();
        if self.num_items == 0 {
            return ControlFlow::Continue(());
        }
        if query_covers_tree_3d(query, self.root_box()) {
            for &index in &self.indices[..self.num_items] {
                visitor(index)?;
            }
            return ControlFlow::Continue(());
        }
        let qmxx_v = _mm512_set1_pd(query.max_x);
        let qmnx_v = _mm512_set1_pd(query.min_x);
        let qmxy_v = _mm512_set1_pd(query.max_y);
        let qmny_v = _mm512_set1_pd(query.min_y);
        let qmxz_v = _mm512_set1_pd(query.max_z);
        let qmnz_v = _mm512_set1_pd(query.min_z);

        let mut node_index = self.min_xs.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        let mut contained = false;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;

            if contained {
                let start = self.leaf_start_for_entry(node_index, level);
                let end = if end < self.level_bounds[level] {
                    self.leaf_start_for_entry(end, level)
                } else {
                    self.num_items
                };
                for &index in &self.indices[start..end] {
                    visitor(index)?;
                }
            } else {
                // Guarded against underflow for a single leaf-level node (`level == 0`);
                // `child_level` is only read on the internal-node push paths.
                let child_level = if is_leaf { 0 } else { level - 1 };
                let mut pos = node_index;
                while pos + 8 <= end {
                    // SAFETY: `pos + 8 <= end`, and `end` is bounded by the array length.
                    let (mnx, mxx, mny, mxy, mnz, mxz) = unsafe {
                        (
                            _mm512_loadu_pd(self.min_xs.as_ptr().add(pos)),
                            _mm512_loadu_pd(self.max_xs.as_ptr().add(pos)),
                            _mm512_loadu_pd(self.min_ys.as_ptr().add(pos)),
                            _mm512_loadu_pd(self.max_ys.as_ptr().add(pos)),
                            _mm512_loadu_pd(self.min_zs.as_ptr().add(pos)),
                            _mm512_loadu_pd(self.max_zs.as_ptr().add(pos)),
                        )
                    };
                    let m1 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mnx, qmxx_v);
                    let m2 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mxx, qmnx_v);
                    let m3 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mny, qmxy_v);
                    let m4 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mxy, qmny_v);
                    let m5 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mnz, qmxz_v);
                    let m6 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mxz, qmnz_v);
                    let mut bits: u8 = m1 & m2 & m3 & m4 & m5 & m6;
                    if is_leaf {
                        while bits != 0 {
                            let k = bits.trailing_zeros() as usize;
                            visitor(self.indices[pos + k])?;
                            bits &= bits - 1;
                        }
                    } else {
                        // query contains child: qmin <= cmin && cmax <= qmax on all axes.
                        let c1 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mnx, qmnx_v);
                        let c2 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mxx, qmxx_v);
                        let c3 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mny, qmny_v);
                        let c4 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mxy, qmxy_v);
                        let c5 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mnz, qmnz_v);
                        let c6 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mxz, qmxz_v);
                        let cbits: u8 = c1 & c2 & c3 & c4 & c5 & c6;
                        while bits != 0 {
                            let k = bits.trailing_zeros() as usize;
                            stack.push(self.indices[pos + k]);
                            stack.push(encode_level(child_level, cbits & (1 << k) != 0));
                            bits &= bits - 1;
                        }
                    }
                    pos += 8;
                }

                while pos < end {
                    if self.hit_scalar(pos, query) {
                        let index = self.indices[pos];
                        if is_leaf {
                            visitor(index)?;
                        } else {
                            stack.push(index);
                            stack.push(encode_level(
                                child_level,
                                self.query_contains_node(query, pos),
                            ));
                        }
                    }
                    pos += 1;
                }
            }

            if stack.len() > 1 {
                let encoded = stack.pop().unwrap();
                level = encoded & LEVEL_MASK;
                contained = (encoded & CONTAINED_FLAG) != 0;
                node_index = stack.pop().unwrap();
            } else {
                return ControlFlow::Continue(());
            }
        }
    }

    /// AVX-512 path, falling back to [`search_simd`](SimdIndex3D::search_simd).
    #[doc(hidden)]
    pub fn search_avx512(&self, query: Box3D, out: &mut Vec<usize>, stack: &mut Vec<usize>) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") {
                // SAFETY: this branch is selected only after checking avx512f availability.
                unsafe { self.search_avx512_impl::<true>(query, out, stack) };
                return;
            }
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: selected only after checking avx2 availability.
                unsafe { self.search_avx2_impl(query, out, stack) };
                return;
            }
        }
        self.search_simd(query, out, stack);
    }

    /// Force the AVX-512 search with the given result compress (doc-hidden; for
    /// `benches/paired_compress_store.rs`): `true` compresses in a register and
    /// stores it whole, as shipped; `false` compresses straight to memory, the
    /// form Zen 4 microcodes. Without AVX-512 this is the normal dispatch.
    #[doc(hidden)]
    pub fn search_avx512_compress_into<const IN_REGISTER: bool>(
        &self,
        query: Box3D,
        out: &mut Vec<usize>,
    ) {
        let mut stack = crate::traversal::ScratchStack::take();
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") {
                // SAFETY: selected only after checking avx512f availability.
                unsafe { self.search_avx512_impl::<IN_REGISTER>(query, out, &mut stack) };
                return;
            }
        }
        self.search_avx512(query, out, &mut stack);
    }

    /// AVX2 (256-bit, 4 boxes/chunk) range search — the runtime tier between the
    /// `wide` fallback and AVX-512. AVX2 lacks `VPCOMPRESSQ`, so leaf results use
    /// the AVX2 left-pack (`VPERMD` + LUT, see `crate::leftpack`). Doc-hidden.
    #[doc(hidden)]
    pub fn search_avx2(&self, query: Box3D, out: &mut Vec<usize>, stack: &mut Vec<usize>) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: guarded by the avx2 feature check above.
                unsafe { self.search_avx2_impl(query, out, stack) };
                return;
            }
        }
        self.search_simd(query, out, stack);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn search_avx2_impl(&self, query: Box3D, out: &mut Vec<usize>, stack: &mut Vec<usize>) {
        use std::arch::x86_64::*;

        out.clear();
        stack.clear();
        if self.num_items == 0 {
            return;
        }
        if query_covers_tree_3d(query, self.root_box()) {
            out.extend_from_slice(&self.indices[..self.num_items]);
            return;
        }
        let qmxx_v = _mm256_set1_pd(query.max_x);
        let qmnx_v = _mm256_set1_pd(query.min_x);
        let qmxy_v = _mm256_set1_pd(query.max_y);
        let qmny_v = _mm256_set1_pd(query.min_y);
        let qmxz_v = _mm256_set1_pd(query.max_z);
        let qmnz_v = _mm256_set1_pd(query.min_z);

        let mut node_index = self.min_xs.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        let mut contained = false;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;

            if contained {
                self.extend_contained_leaf_indices(node_index, end, level, out);
            } else {
                let child_level = if is_leaf { 0 } else { level - 1 };
                if is_leaf {
                    out.reserve(end - node_index + 4);
                }
                let mut pos = node_index;
                while pos + 4 <= end {
                    // SAFETY: `pos + 4 <= end`, and `end` is bounded by the array length.
                    let (mnx, mxx, mny, mxy, mnz, mxz) = unsafe {
                        (
                            _mm256_loadu_pd(self.min_xs.as_ptr().add(pos)),
                            _mm256_loadu_pd(self.max_xs.as_ptr().add(pos)),
                            _mm256_loadu_pd(self.min_ys.as_ptr().add(pos)),
                            _mm256_loadu_pd(self.max_ys.as_ptr().add(pos)),
                            _mm256_loadu_pd(self.min_zs.as_ptr().add(pos)),
                            _mm256_loadu_pd(self.max_zs.as_ptr().add(pos)),
                        )
                    };
                    let overlap = _mm256_and_pd(
                        _mm256_and_pd(
                            _mm256_and_pd(
                                _mm256_cmp_pd::<_CMP_LE_OQ>(mnx, qmxx_v),
                                _mm256_cmp_pd::<_CMP_GE_OQ>(mxx, qmnx_v),
                            ),
                            _mm256_and_pd(
                                _mm256_cmp_pd::<_CMP_LE_OQ>(mny, qmxy_v),
                                _mm256_cmp_pd::<_CMP_GE_OQ>(mxy, qmny_v),
                            ),
                        ),
                        _mm256_and_pd(
                            _mm256_cmp_pd::<_CMP_LE_OQ>(mnz, qmxz_v),
                            _mm256_cmp_pd::<_CMP_GE_OQ>(mxz, qmnz_v),
                        ),
                    );
                    let mut bits = _mm256_movemask_pd(overlap) as usize;
                    if is_leaf {
                        if bits != 0 {
                            // SAFETY: `pos + 4 <= end <= indices.len()`; `out` has
                            // `end - node_index + 4` slack reserved.
                            unsafe {
                                let added = leftpack4(
                                    self.indices.as_ptr().add(pos),
                                    bits as u32,
                                    out.as_mut_ptr().add(out.len()),
                                );
                                out.set_len(out.len() + added);
                            }
                        }
                    } else {
                        let contains = _mm256_and_pd(
                            _mm256_and_pd(
                                _mm256_and_pd(
                                    _mm256_cmp_pd::<_CMP_GE_OQ>(mnx, qmnx_v),
                                    _mm256_cmp_pd::<_CMP_LE_OQ>(mxx, qmxx_v),
                                ),
                                _mm256_and_pd(
                                    _mm256_cmp_pd::<_CMP_GE_OQ>(mny, qmny_v),
                                    _mm256_cmp_pd::<_CMP_LE_OQ>(mxy, qmxy_v),
                                ),
                            ),
                            _mm256_and_pd(
                                _mm256_cmp_pd::<_CMP_GE_OQ>(mnz, qmnz_v),
                                _mm256_cmp_pd::<_CMP_LE_OQ>(mxz, qmxz_v),
                            ),
                        );
                        let cbits = _mm256_movemask_pd(contains) as usize;
                        while bits != 0 {
                            let k = bits.trailing_zeros() as usize;
                            stack.push(self.indices[pos + k]);
                            stack.push(encode_level(child_level, cbits & (1 << k) != 0));
                            bits &= bits - 1;
                        }
                    }
                    pos += 4;
                }

                while pos < end {
                    if self.hit_scalar(pos, query) {
                        let index = self.indices[pos];
                        if is_leaf {
                            out.push(index);
                        } else {
                            stack.push(index);
                            stack.push(encode_level(
                                child_level,
                                self.query_contains_node(query, pos),
                            ));
                        }
                    }
                    pos += 1;
                }
            }

            if stack.len() > 1 {
                let encoded = stack.pop().unwrap();
                level = encoded & LEVEL_MASK;
                contained = (encoded & CONTAINED_FLAG) != 0;
                node_index = stack.pop().unwrap();
            } else {
                return;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn search_avx512_impl<const IN_REGISTER: bool>(
        &self,
        query: Box3D,
        out: &mut Vec<usize>,
        stack: &mut Vec<usize>,
    ) {
        use std::arch::x86_64::*;

        out.clear();
        stack.clear();
        if self.num_items == 0 {
            return;
        }
        if query_covers_tree_3d(query, self.root_box()) {
            out.extend_from_slice(&self.indices[..self.num_items]);
            return;
        }
        let qmxx_v = _mm512_set1_pd(query.max_x);
        let qmnx_v = _mm512_set1_pd(query.min_x);
        let qmxy_v = _mm512_set1_pd(query.max_y);
        let qmny_v = _mm512_set1_pd(query.min_y);
        let qmxz_v = _mm512_set1_pd(query.max_z);
        let qmnz_v = _mm512_set1_pd(query.min_z);

        let mut node_index = self.min_xs.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        let mut contained = false;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;

            if contained {
                self.extend_contained_leaf_indices(node_index, end, level, out);
            } else {
                let child_level = if is_leaf { 0 } else { level - 1 };
                // Reserve the whole node's worth of results up front so the
                // compress-store below writes through a stable base pointer (no
                // reallocation mid-node).
                if is_leaf {
                    out.reserve(end - node_index);
                }
                let mut pos = node_index;
                while pos + 8 <= end {
                    // SAFETY: `pos + 8 <= end`, and `end` is bounded by the array length.
                    let (mnx, mxx, mny, mxy, mnz, mxz) = unsafe {
                        (
                            _mm512_loadu_pd(self.min_xs.as_ptr().add(pos)),
                            _mm512_loadu_pd(self.max_xs.as_ptr().add(pos)),
                            _mm512_loadu_pd(self.min_ys.as_ptr().add(pos)),
                            _mm512_loadu_pd(self.max_ys.as_ptr().add(pos)),
                            _mm512_loadu_pd(self.min_zs.as_ptr().add(pos)),
                            _mm512_loadu_pd(self.max_zs.as_ptr().add(pos)),
                        )
                    };
                    let m1 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mnx, qmxx_v);
                    let m2 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mxx, qmnx_v);
                    let m3 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mny, qmxy_v);
                    let m4 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mxy, qmny_v);
                    let m5 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mnz, qmxz_v);
                    let m6 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mxz, qmnz_v);
                    let mut bits: u8 = m1 & m2 & m3 & m4 & m5 & m6;
                    if is_leaf {
                        // VPCOMPRESSQ: pack the matching index lanes contiguously
                        // into `out` (capacity reserved above).
                        debug_assert!(out.capacity() - out.len() >= 8);
                        // SAFETY: `pos + 8 <= end <= indices.len()`. `out` got
                        // `end - node_index` slack at the node's start and has
                        // used at most `pos - node_index` of it, so the eight-lane
                        // store at `len` stays in bounds.
                        unsafe {
                            let dst = out.as_mut_ptr().add(out.len());
                            let n =
                                compress8::<IN_REGISTER>(self.indices.as_ptr().add(pos), bits, dst);
                            out.set_len(out.len() + n);
                        }
                    } else {
                        // query contains child: qmin <= cmin && cmax <= qmax on all axes.
                        let c1 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mnx, qmnx_v);
                        let c2 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mxx, qmxx_v);
                        let c3 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mny, qmny_v);
                        let c4 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mxy, qmxy_v);
                        let c5 = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(mnz, qmnz_v);
                        let c6 = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(mxz, qmxz_v);
                        let cbits: u8 = c1 & c2 & c3 & c4 & c5 & c6;
                        while bits != 0 {
                            let k = bits.trailing_zeros() as usize;
                            stack.push(self.indices[pos + k]);
                            stack.push(encode_level(child_level, cbits & (1 << k) != 0));
                            bits &= bits - 1;
                        }
                    }
                    pos += 8;
                }

                while pos < end {
                    if self.hit_scalar(pos, query) {
                        let index = self.indices[pos];
                        if is_leaf {
                            out.push(index);
                        } else {
                            stack.push(index);
                            stack.push(encode_level(
                                child_level,
                                self.query_contains_node(query, pos),
                            ));
                        }
                    }
                    pos += 1;
                }
            }

            if stack.len() > 1 {
                let encoded = stack.pop().unwrap();
                level = encoded & LEVEL_MASK;
                contained = (encoded & CONTAINED_FLAG) != 0;
                node_index = stack.pop().unwrap();
            } else {
                return;
            }
        }
    }
}

#[inline]
fn load4(a: &[f64], p: usize) -> f64x4 {
    // One range check, not four: `a[p..p + 4]` gives LLVM a length it can see, and
    // the array conversion below cannot fail because that length is exactly four.
    let four: [f64; 4] = a[p..p + 4].try_into().unwrap();
    f64x4::from(four)
}

/// High bit of the stacked level word, set when the query fully contains a node so
/// its whole subtree can be collected without further overlap tests.
const CONTAINED_FLAG: usize = 1usize << (usize::BITS - 1);
const LEVEL_MASK: usize = !CONTAINED_FLAG;

#[inline]
fn encode_level(level: usize, contained: bool) -> usize {
    if contained {
        level | CONTAINED_FLAG
    } else {
        level
    }
}

/// Scatter the Hilbert-ordered items into the SoA leaf columns in parallel. Each
/// output slot is written exactly once, so the columns can be filled independently.
#[cfg(feature = "parallel")]
#[allow(clippy::too_many_arguments)]
fn reorder_parallel_soa_3d(
    min_xs: &mut [f64],
    min_ys: &mut [f64],
    min_zs: &mut [f64],
    max_xs: &mut [f64],
    max_ys: &mut [f64],
    max_zs: &mut [f64],
    indices: &mut [usize],
    order: &[(u64, usize)],
    items: &[Box3D],
) {
    use rayon::prelude::*;

    min_xs
        .par_iter_mut()
        .zip(min_ys.par_iter_mut())
        .zip(min_zs.par_iter_mut())
        .zip(max_xs.par_iter_mut())
        .zip(max_ys.par_iter_mut())
        .zip(max_zs.par_iter_mut())
        .zip(indices.par_iter_mut())
        .zip(order.par_iter())
        .for_each(
            |(((((((mnx, mny), mnz), mxx), mxy), mxz), idx), &(_, orig))| {
                let b = items[orig];
                *mnx = b.min_x;
                *mny = b.min_y;
                *mnz = b.min_z;
                *mxx = b.max_x;
                *mxy = b.max_y;
                *mxz = b.max_z;
                *idx = orig;
            },
        );
}

/// Byte size of one persisted 3D box record (`[min_x, min_y, min_z, max_x, max_y, max_z]`).
const RECORD_3D: usize = 48;

/// Assemble one coordinate column for four consecutive 3D box records into a SIMD
/// vector. The four records are contiguous (192 bytes), so the strided reads stay
/// within a handful of cache lines.
#[inline]
fn lane4_3d(entries: &[u8], base: usize, field: usize) -> f64x4 {
    let o = base + field;
    f64x4::from([
        read_f64_le_unchecked(entries, o),
        read_f64_le_unchecked(entries, o + RECORD_3D),
        read_f64_le_unchecked(entries, o + 2 * RECORD_3D),
        read_f64_le_unchecked(entries, o + 3 * RECORD_3D),
    ])
}

/// Zero-copy SIMD view over bytes produced by [`SimdIndex3D::to_bytes`] or
/// [`Index3D::to_bytes`](crate::Index3D::to_bytes).
///
/// Like [`Index3DView`](crate::Index3DView) it borrows the buffer without
/// allocating owned tree storage, but the traversal uses `wide::f64x4` overlap
/// tests, assembling lane vectors from four contiguous box records. Ideal for
/// querying memory-mapped indexes without allocating.
///
/// Nearest-neighbor results are returned in nondecreasing distance order. Ties
/// between equal-distance items are not stable across index layouts.
///
/// # Example
///
/// ```
/// use packed_spatial_index::{Index3DBuilder, SimdIndex3DView, Box3D};
///
/// let mut builder = Index3DBuilder::new(1);
/// builder.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
/// let bytes = builder.finish_simd().unwrap().to_bytes();
///
/// let view = SimdIndex3DView::from_bytes(&bytes)?;
/// assert_eq!(view.search(Box3D::new(0.5, 0.5, 0.5, 0.5, 0.5, 0.5)), vec![0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub struct SimdIndex3DView<'a> {
    node_size: usize,
    num_items: usize,
    num_nodes: usize,
    level_count: usize,
    /// Derived at load (not stored), so owned rather than borrowed.
    level_bounds: Vec<usize>,
    entries: &'a [u8],
    indices: &'a [u8],
    aggregates: Option<AggregatesView<'a>>,
}

impl<'a> SimdIndex3DView<'a> {
    /// Up to `max_results` items overlapping `region`, in nondecreasing `key`
    /// order.
    ///
    /// See [`Index3D::search_ordered`](crate::Index3D::search_ordered) for the
    /// admissible-lower-bound contract the `key` must satisfy and for when to
    /// prefer this over [`search_region`](Self::search_region);
    /// [`view_depth_3d`](crate::view_depth_3d) is the ready-made key for
    /// front-to-back order.
    ///
    /// The descent is scalar here, as on every frontend: a heap yields one node
    /// at a time, so there is nothing for the SIMD kernel to widen. This exists
    /// so the ordered query is available where your index already lives, not
    /// because it is faster than the owned f64 one.
    pub fn search_ordered<Q, K>(
        &self,
        region: Q,
        key: K,
        max_results: usize,
        max_key: f64,
    ) -> Vec<usize>
    where
        Q: Overlaps3D,
        K: Fn(Box3D) -> f64,
    {
        let mut results = Vec::new();
        self.search_ordered_into(region, key, max_results, max_key, &mut results);
        results
    }

    /// [`search_ordered`](Self::search_ordered) into a reused buffer (cleared first).
    pub fn search_ordered_into<Q, K>(
        &self,
        region: Q,
        key: K,
        max_results: usize,
        max_key: f64,
        results: &mut Vec<usize>,
    ) where
        Q: Overlaps3D,
        K: Fn(Box3D) -> f64,
    {
        collect_ordered(
            self,
            |b| region.overlaps_box(b),
            key,
            max_results,
            max_key,
            results,
        );
    }

    /// Visit items of `region` in nondecreasing `key` order; the visitor receives
    /// the key and may return [`ControlFlow::Break`] to stop early.
    pub fn search_ordered_each<Q, K, B, F>(
        &self,
        region: Q,
        key: K,
        max_key: f64,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        Q: Overlaps3D,
        K: Fn(Box3D) -> f64,
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        search_ordered_each(self, |b| region.overlaps_box(b), key, max_key, &mut visitor)
    }

    /// [`search_ordered_each`](Self::search_ordered_each) reusing a
    /// [`NeighborWorkspace`].
    pub fn search_ordered_each_with<Q, K, B, F>(
        &self,
        region: Q,
        key: K,
        max_key: f64,
        workspace: &mut NeighborWorkspace,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        Q: Overlaps3D,
        K: Fn(Box3D) -> f64,
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        crate::ordered::search_ordered_each_with(
            self,
            |b| region.overlaps_box(b),
            key,
            max_key,
            &mut workspace.queue,
            &mut visitor,
        )
    }
    /// Items overlapping `region`, ordered for viewport picking: pierced boxes
    /// first (near-to-far along `ray`), then grazed boxes by increasing
    /// perpendicular distance. See [`Index3D::search_pick`](crate::Index3D::search_pick).
    pub fn search_pick<Q>(&self, region: Q, ray: Ray3D, max_results: usize) -> Vec<PickHit3D>
    where
        Q: Overlaps3D,
    {
        let mut results = Vec::new();
        self.search_pick_into(region, ray, max_results, &mut results);
        results
    }

    /// [`search_pick`](Self::search_pick) into a reused result buffer (cleared
    /// first). See [`Index3D::search_pick_into`](crate::Index3D::search_pick_into).
    pub fn search_pick_into<Q>(
        &self,
        region: Q,
        ray: Ray3D,
        max_results: usize,
        results: &mut Vec<PickHit3D>,
    ) where
        Q: Overlaps3D,
    {
        collect_pick(
            self,
            max_results,
            |b| pick_key(&region, ray, b),
            results,
            &mut BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY),
        );
    }

    /// [`search_pick`](Self::search_pick) reusing a [`PickWorkspace`]. See
    /// [`Index3D::search_pick_with`](crate::Index3D::search_pick_with).
    pub fn search_pick_with<'w, Q>(
        &self,
        region: Q,
        ray: Ray3D,
        max_results: usize,
        workspace: &'w mut PickWorkspace,
    ) -> &'w [PickHit3D]
    where
        Q: Overlaps3D,
    {
        collect_pick(
            self,
            max_results,
            |b| pick_key(&region, ray, b),
            &mut workspace.results,
            &mut workspace.queue,
        );
        &workspace.results
    }

    /// Visit the items [`search_pick`](Self::search_pick) would return, in the
    /// same order. See [`Index3D::search_pick_each`](crate::Index3D::search_pick_each).
    pub fn search_pick_each<Q, B, F>(&self, region: Q, ray: Ray3D, mut visitor: F) -> ControlFlow<B>
    where
        Q: Overlaps3D,
        F: FnMut(PickHit3D) -> ControlFlow<B>,
    {
        search_pick_each(
            self,
            usize::MAX,
            |b| pick_key(&region, ray, b),
            &mut BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY),
            &mut visitor,
        )
    }
    /// Items overlapping the region `region` — any [`Overlaps3D`] shape, such as
    /// [`Frustum3D`](crate::Frustum3D) or a [`Box3D`].
    ///
    /// The `Box3D` [`search`](Self::search) stays the fast path; this walks the
    /// tree one node at a time against your shape, so reach for it when the shape
    /// is what you mean.
    ///
    /// Allocates a fresh `Vec` per call — see [`search_region_into`](Self::search_region_into),
    /// [`count_region`](Self::count_region), [`search_region_any`](Self::search_region_any).
    pub fn search_region<Q: Overlaps3D>(&self, region: Q) -> Vec<usize> {
        let mut out = Vec::new();
        self.search_region_into(region, &mut out);
        out
    }

    /// [`search_region`](Self::search_region) into a reused buffer (cleared first).
    pub fn search_region_into<Q: Overlaps3D>(&self, region: Q, out: &mut Vec<usize>) {
        out.clear();
        let _: ControlFlow<()> = self.search_region_each(region, |index| {
            out.push(index);
            ControlFlow::Continue(())
        });
    }

    /// Visit every item overlapping `region`; the visitor may return
    /// [`ControlFlow::Break`] to stop early.
    pub fn search_region_each<B, Q, F>(&self, region: Q, visitor: F) -> ControlFlow<B>
    where
        Q: Overlaps3D,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        search_region_each(
            self,
            &mut stack,
            |b| region.overlaps_box(b),
            |b| region.contains_box(b),
            visitor,
        )
    }

    /// Visit every item whose bounding box overlaps `region`, passing
    /// `covered = true` when the item comes from a subtree accepted by
    /// [`Overlaps3D::contains_box`] and `covered = false` when it was tested
    /// individually with [`Overlaps3D::overlaps_box`].
    pub fn search_region_each_covered<B, Q, F>(&self, region: Q, visitor: F) -> ControlFlow<B>
    where
        Q: Overlaps3D,
        F: FnMut(usize, bool) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        crate::range::search_region_each_covered(
            self,
            &mut stack,
            |b| region.overlaps_box(b),
            |b| region.contains_box(b),
            visitor,
        )
    }

    /// Return `true` if at least one item overlaps `region`.
    pub fn search_region_any<Q: Overlaps3D>(&self, region: Q) -> bool {
        self.search_region_each(region, |_| ControlFlow::Break(()))
            .is_break()
    }

    /// Return one item overlapping `region`, if any.
    pub fn search_region_first<Q: Overlaps3D>(&self, region: Q) -> Option<usize> {
        match self.search_region_each(region, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    /// Count the items overlapping `region` without collecting them.
    pub fn count_region<Q: Overlaps3D>(&self, region: Q) -> usize {
        let mut count = 0usize;
        let _: ControlFlow<()> = self.search_region_each(region, |_| {
            count += 1;
            ControlFlow::Continue(())
        });
        count
    }
    /// Borrow a zero-copy view over the canonical `PSINDEX` 3D bytes.
    ///
    /// Any payload section is ignored: read it through
    /// [`Index3DView::payload`](crate::Index3DView::payload) over the same bytes.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, LoadError> {
        let (parsed, _payload) = parse_index(bytes, 3, 8)?;
        let aggregates = parse_aggregates(bytes, parsed.num_nodes, parsed.num_items)?;
        Ok(Self {
            node_size: parsed.node_size,
            num_items: parsed.num_items,
            num_nodes: parsed.num_nodes,
            level_count: parsed.level_count,
            level_bounds: parsed.level_bounds,
            entries: parsed.entries,
            indices: parsed.indices,
            aggregates,
        })
    }

    /// The node summaries these bytes carry, or `None` if the file was written
    /// without an `AGGR` chunk. Borrowed zero-copy.
    pub fn aggregates(&self) -> Option<&AggregatesView<'a>> {
        self.aggregates.as_ref()
    }

    /// Exact aggregate over every item whose box overlaps `query`. See
    /// [`Index3D::aggregate`](crate::Index3D::aggregate); returns `None` when
    /// the file carries no `AGGR` chunk.
    pub fn aggregate(&self, query: Box3D) -> Option<Aggregate> {
        let agg = self.aggregates.as_ref()?;
        Some(aggregate_region_core(
            self,
            agg,
            |node| node.overlaps(query),
            |node| query.contains(node),
        ))
    }

    /// Fold node aggregates over an arbitrary [`Overlaps3D`](crate::Overlaps3D)
    /// region. Subtrees accepted by `contains_box` fold in O(1); returns `None`
    /// if this index was built without aggregates.
    pub fn aggregate_region<Q: Overlaps3D>(&self, region: Q) -> Option<Aggregate> {
        let agg = self.aggregates.as_ref()?;
        Some(aggregate_region_core(
            self,
            agg,
            |node| region.overlaps_box(node),
            |node| region.contains_box(node),
        ))
    }

    /// Walk the tree with a three-way node predicate over `(Box3D, Aggregate)`.
    /// Returns `None` if this index was built without aggregates.
    pub fn search_with_aggregates_each<B, D, F>(
        &self,
        decide: D,
        visitor: F,
    ) -> Option<ControlFlow<B>>
    where
        D: FnMut(Box3D, Aggregate) -> crate::NodeDecision,
        F: FnMut(usize, bool) -> ControlFlow<B>,
    {
        let agg = self.aggregates.as_ref()?;
        Some(crate::aggregates::search_with_aggregates_each_core(
            self, agg, decide, visitor,
        ))
    }

    /// Return the number of indexed items.
    pub fn num_items(&self) -> usize {
        self.num_items
    }

    /// Whether the index has no items.
    pub fn is_empty(&self) -> bool {
        self.num_items == 0
    }

    /// Return the packed node size.
    pub fn node_size(&self) -> usize {
        self.node_size
    }

    /// Return the total extent of indexed items, or `None` for an empty view.
    pub fn extent(&self) -> Option<Box3D> {
        if self.num_items == 0 {
            None
        } else {
            Some(self.box_at(self.num_nodes - 1))
        }
    }

    #[inline]
    fn index_at(&self, pos: usize) -> usize {
        read_u64_le_unchecked(self.indices, pos * 8) as usize
    }

    #[inline]
    fn box_at(&self, pos: usize) -> Box3D {
        let b = pos * RECORD_3D;
        Box3D::new(
            read_f64_le_unchecked(self.entries, b),
            read_f64_le_unchecked(self.entries, b + 8),
            read_f64_le_unchecked(self.entries, b + 16),
            read_f64_le_unchecked(self.entries, b + 24),
            read_f64_le_unchecked(self.entries, b + 32),
            read_f64_le_unchecked(self.entries, b + 40),
        )
    }

    #[inline]
    fn level_bound_unchecked(&self, index: usize) -> usize {
        self.level_bounds[index]
    }

    #[inline]
    fn upper_bound_level(&self, node_index: usize) -> usize {
        let mut lo = 0usize;
        let mut hi = self.level_count - 1;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.level_bound_unchecked(mid) > node_index {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    /// Walk a node entry down to the leaf-array position where its subtree begins.
    #[inline]
    fn leaf_start_for_entry(&self, mut index: usize, mut level: usize) -> usize {
        while level > 0 {
            index = self.index_at(index);
            level -= 1;
        }
        index
    }

    /// Leaf-array `[start, end)` range covered by the entry at `node_index`
    /// (a node at `level`), used when the query fully contains that node.
    #[inline]
    fn contained_leaf_range(&self, node_index: usize, end: usize, level: usize) -> (usize, usize) {
        let start = self.leaf_start_for_entry(node_index, level);
        let end = if end < self.level_bound_unchecked(level) {
            self.leaf_start_for_entry(end, level)
        } else {
            self.num_items
        };
        (start, end)
    }

    /// Return the indices of all items whose boxes intersect `query`.
    ///
    /// Allocates a fresh `Vec` per call. For a boolean test use [`any`](Self::any)
    /// rather than `search(..).is_empty()`; in a hot loop write into a buffer you
    /// own with [`search_into`](Self::search_into) or
    /// [`search_with`](Self::search_with); to count the hits use
    /// [`count`](Self::count) and to fold over them use [`visit`](Self::visit).
    pub fn search(&self, query: Box3D) -> Vec<usize> {
        let mut out = Vec::new();
        self.search_into(query, &mut out);
        out
    }

    /// Search with a reusable result buffer.
    pub fn search_into(&self, query: Box3D, out: &mut Vec<usize>) {
        let mut stack = crate::traversal::ScratchStack::take();
        out.clear();
        let _: ControlFlow<()> = self.try_visit(query, &mut stack, |index| {
            out.push(index);
            ControlFlow::Continue(())
        });
    }

    /// Search with reusable result and traversal buffers.
    pub fn search_with<'b>(&self, query: Box3D, workspace: &'b mut SearchWorkspace) -> &'b [usize] {
        workspace.results.clear();
        let results = &mut workspace.results;
        let _: ControlFlow<()> = self.try_visit(query, &mut workspace.stack, |index| {
            results.push(index);
            ControlFlow::Continue(())
        });
        &workspace.results
    }

    /// Return `true` if at least one item intersects `query`.
    pub fn any(&self, query: Box3D) -> bool {
        self.visit(query, |_| ControlFlow::Break(())).is_break()
    }

    /// Return the number of items overlapping `query`.
    ///
    /// Counts during the traversal, so nothing is collected — prefer it to
    /// `search(query).len()`, which allocates a `Vec` to throw away.
    pub fn count(&self, query: Box3D) -> usize {
        let mut count = 0usize;
        let _: ControlFlow<()> = self.visit(query, |_| {
            count += 1;
            ControlFlow::Continue(())
        });
        count
    }

    /// Return one intersecting item, if any.
    pub fn first(&self, query: Box3D) -> Option<usize> {
        match self.visit(query, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    /// Visit intersecting items without collecting a result `Vec`.
    pub fn visit<B, F>(&self, query: Box3D, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        self.try_visit(query, &mut stack, visitor)
    }

    /// Return every pair `(i, j)` where item `i` of `self` intersects item `j`
    /// of `other`. See [`Index2D::join`](crate::Index2D::join).
    pub fn join(&self, other: &SimdIndex3DView<'_>) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let _: ControlFlow<()> = self.join_each(other, |i, j| {
            out.push((i, j));
            ControlFlow::Continue(())
        });
        out
    }

    /// Visit every intersecting pair between `self` and `other`. See
    /// [`Index2D::join_each`](crate::Index2D::join_each).
    pub fn join_each<B, F>(&self, other: &SimdIndex3DView<'_>, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize, usize) -> ControlFlow<B>,
    {
        join_core(self, other, OverlapTest, visitor)
    }

    /// Return every unordered pair of distinct intersecting items within this
    /// view, each pair exactly once. See
    /// [`Index2D::pairs`](crate::Index2D::pairs).
    pub fn pairs(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let _: ControlFlow<()> = self.pairs_each(|i, j| {
            out.push((i, j));
            ControlFlow::Continue(())
        });
        out
    }

    /// Visit every unordered pair of distinct intersecting items within this
    /// view. See [`Index2D::pairs_each`](crate::Index2D::pairs_each).
    pub fn pairs_each<B, F>(&self, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize, usize) -> ControlFlow<B>,
    {
        pairs_core(self, OverlapTest, visitor)
    }

    /// Return every pair `(i, j)` where item `i` of `self` and item `j` of
    /// `other` lie within `max_distance` of each other. See
    /// [`Index2D::join_within`](crate::Index2D::join_within).
    pub fn join_within(
        &self,
        other: &SimdIndex3DView<'_>,
        max_distance: f64,
    ) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let _: ControlFlow<()> = self.join_within_each(other, max_distance, |i, j| {
            out.push((i, j));
            ControlFlow::Continue(())
        });
        out
    }

    /// Visit every pair within `max_distance` between `self` and `other`. See
    /// [`Index2D::join_within_each`](crate::Index2D::join_within_each).
    pub fn join_within_each<B, F>(
        &self,
        other: &SimdIndex3DView<'_>,
        max_distance: f64,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, usize) -> ControlFlow<B>,
    {
        join_core(self, other, DistanceTest::new(max_distance), visitor)
    }

    /// Return the ids of every item of the view whose box lies within
    /// `max_distance` of `query`. See [`SimdIndex3D::search_within`].
    pub fn search_within(&self, query: Box3D, max_distance: f64) -> Vec<usize> {
        let mut out = Vec::new();
        self.search_within_into(query, max_distance, &mut out);
        out
    }

    /// [`search_within`](Self::search_within) into a reused buffer (cleared
    /// first).
    pub fn search_within_into(&self, query: Box3D, max_distance: f64, out: &mut Vec<usize>) {
        out.clear();
        self.collect_within(query, max_distance, |index| out.push(index));
    }

    /// The collect shape of the radius query, for the forms that never stop
    /// early: picks the masked or the branching traversal by the query's
    /// estimated selectivity. Both answer identically — see
    /// [`crate::join::collect_within_switched`].
    fn collect_within<F>(&self, query: Box3D, max_distance: f64, emit: F)
    where
        F: FnMut(usize),
    {
        let mut stack = crate::traversal::ScratchStack::take();
        collect_within_switched(
            self,
            query,
            max_distance,
            DistanceTest::new(max_distance),
            &mut stack,
            emit,
        );
    }

    /// Visit every item within `max_distance` of `query` without collecting a
    /// result `Vec`. See [`search_within`](Self::search_within).
    ///
    /// Return [`ControlFlow::Break`] for early exit.
    pub fn search_within_each<B, F>(
        &self,
        query: Box3D,
        max_distance: f64,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        within_core(
            self,
            query,
            DistanceTest::new(max_distance),
            &mut stack,
            visitor,
        )
    }

    /// Return `true` when at least one item lies within `max_distance` of `query`.
    ///
    /// Stops at the first hit, so it takes the prune-only descent: no
    /// whole-subtree accept is computed. See
    /// [`search_within`](Self::search_within).
    pub fn search_within_any(&self, query: Box3D, max_distance: f64) -> bool {
        any_within_core(self, query, DistanceTest::new(max_distance))
    }

    /// Count the items within `max_distance` of `query`.
    ///
    /// The same traversal as [`search_within_each`](Self::search_within_each) with a
    /// counter in place of a buffer, so nothing is allocated. Mirrors
    /// [`count`](Self::count) for the overlap query.
    pub fn count_within(&self, query: Box3D, max_distance: f64) -> usize {
        let mut count = 0usize;
        self.collect_within(query, max_distance, |_| count += 1);
        count
    }

    /// Bracket and estimate how many items `query` would hit, from node boxes
    /// alone. See [`Estimate`] and the crate's `estimate` module docs.
    ///
    /// Nodes the window contains count whole, nodes it misses are dropped,
    /// and nodes it cuts are expanded while their level is above `stop_level`
    /// and scored by the fraction of their box inside the window once it is
    /// not. `stop_level = 0` examines leaf boxes, so `lower == upper == count`;
    /// `stop_level = 1` never touches a leaf and is the cheapest bracket that
    /// still resolves single nodes. Levels count up from the leaves.
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Index3DBuilder, Box3D};
    ///
    /// let mut builder = Index3DBuilder::new(64).node_size(4);
    /// for i in 0..64 {
    ///     let v = i as f64;
    ///     builder.add(Box3D::new(v, v, v, v + 0.5, v + 0.5, v + 0.5));
    /// }
    /// let index = builder.finish_simd().unwrap();
    ///
    /// let window = Box3D::new(10.0, 10.0, 10.0, 30.2, 30.2, 30.2);
    /// let exact = index.count(window);
    /// let est = index.estimate_count(window, 1);
    /// assert!(est.lower <= exact && exact <= est.upper);
    /// assert!(est.lower as f64 <= est.estimate && est.estimate <= est.upper as f64);
    /// assert_eq!(index.estimate_count(window, 0).lower, exact);
    /// ```
    pub fn estimate_count(&self, query: Box3D, stop_level: usize) -> Estimate {
        estimate_core(
            self,
            stop_level,
            |node| node.overlaps(query),
            |node| query.contains(node),
            |node| box_fraction_3d(node, query),
        )
    }

    /// Return every unordered pair of distinct items within this view whose
    /// boxes lie within `max_distance` of each other, each pair exactly once. See
    /// [`Index2D::pairs_within`](crate::Index2D::pairs_within).
    pub fn pairs_within(&self, max_distance: f64) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let _: ControlFlow<()> = self.pairs_within_each(max_distance, |i, j| {
            out.push((i, j));
            ControlFlow::Continue(())
        });
        out
    }

    /// Visit every unordered pair of distinct items within this view whose
    /// boxes lie within `max_distance` of each other. See
    /// [`Index2D::pairs_within_each`](crate::Index2D::pairs_within_each).
    pub fn pairs_within_each<B, F>(&self, max_distance: f64, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize, usize) -> ControlFlow<B>,
    {
        pairs_core(self, DistanceTest::new(max_distance), visitor)
    }

    /// Return the ids of items of `self` with no item of `other` within
    /// `max_distance`. See [`Index2D::anti_join_within`](crate::Index2D::anti_join_within).
    pub fn anti_join_within(&self, other: &SimdIndex3DView<'_>, max_distance: f64) -> Vec<usize> {
        let mut out = Vec::new();
        let _: ControlFlow<()> = self.anti_join_within_each(other, max_distance, |i| {
            out.push(i);
            ControlFlow::Continue(())
        });
        out
    }

    /// Visit every item of `self` with no item of `other` within `max_distance`.
    /// See [`Index2D::anti_join_within_each`](crate::Index2D::anti_join_within_each).
    pub fn anti_join_within_each<B, F>(
        &self,
        other: &SimdIndex3DView<'_>,
        max_distance: f64,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        anti_join_core(self, other, DistanceTest::new(max_distance), visitor)
    }

    /// Label every item with the smallest item id in its component of the
    /// `max_distance`-proximity graph. See
    /// [`Index2D::pairs_within_components`](crate::Index2D::pairs_within_components).
    pub fn pairs_within_components(&self, max_distance: f64) -> Vec<usize> {
        pairs_components_core(self, DistanceTest::new(max_distance))
    }

    /// Return the closest pair of items between this view and `other`. See
    /// [`SimdIndex3D::closest_pair_to`].
    pub fn closest_pair_to(&self, other: &SimdIndex3DView<'_>) -> Option<(usize, usize, f64)> {
        closest_pair_to_core(self, other)
    }

    /// Return the closest pair of distinct items within this view. See
    /// [`SimdIndex3D::closest_pair`].
    pub fn closest_pair(&self) -> Option<(usize, usize, f64)> {
        closest_pair_core(self)
    }

    /// Return the `k` closest pairs of distinct items within this view. See
    /// [`crate::Index3D::closest_pairs`].
    pub fn closest_pairs(&self, k: usize) -> Vec<(usize, usize, f64)> {
        closest_pairs_core(self, k, f64::INFINITY)
    }

    /// Return up to `k` closest pairs of distinct items within this view
    /// that are at most `max_distance` apart. See [`crate::Index3D::closest_pairs`].
    pub fn closest_pairs_within(&self, k: usize, max_distance: f64) -> Vec<(usize, usize, f64)> {
        closest_pairs_core(self, k, max_distance)
    }

    /// Return the `k` closest pairs of items between this view and `other`.
    /// See [`crate::Index3D::closest_pairs_to`].
    pub fn closest_pairs_to(
        &self,
        other: &SimdIndex3DView<'_>,
        k: usize,
    ) -> Vec<(usize, usize, f64)> {
        closest_pairs_to_core(self, other, k, f64::INFINITY)
    }

    /// Return up to `k` closest pairs of items between this view and `other`
    /// that are at most `max_distance` apart. See [`crate::Index3D::closest_pairs_to`].
    pub fn closest_pairs_to_within(
        &self,
        other: &SimdIndex3DView<'_>,
        k: usize,
        max_distance: f64,
    ) -> Vec<(usize, usize, f64)> {
        closest_pairs_to_core(self, other, k, max_distance)
    }

    fn try_visit<B, F>(
        &self,
        query: Box3D,
        stack: &mut Vec<usize>,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        stack.clear();
        if self.num_items == 0 {
            return ControlFlow::Continue(());
        }
        if query_covers_tree_3d(query, self.box_at(self.num_nodes - 1)) {
            for pos in 0..self.num_items {
                visitor(self.index_at(pos))?;
            }
            return ControlFlow::Continue(());
        }
        let qmxx = f64x4::splat(query.max_x);
        let qmnx = f64x4::splat(query.min_x);
        let qmxy = f64x4::splat(query.max_y);
        let qmny = f64x4::splat(query.min_y);
        let qmxz = f64x4::splat(query.max_z);
        let qmnz = f64x4::splat(query.min_z);

        let mut node_index = self.num_nodes - 1;
        let mut level = self.level_count - 1;
        let mut contained = false;
        loop {
            let end = (node_index + self.node_size).min(self.level_bound_unchecked(level));
            let is_leaf = node_index < self.num_items;

            if contained {
                let (start, end) = self.contained_leaf_range(node_index, end, level);
                for pos in start..end {
                    visitor(self.index_at(pos))?;
                }
            } else {
                let child_level = if is_leaf { 0 } else { level - 1 };
                let mut pos = node_index;
                while pos + 4 <= end {
                    let base = pos * RECORD_3D;
                    let mnx = lane4_3d(self.entries, base, 0);
                    let mxx = lane4_3d(self.entries, base, 24);
                    let mny = lane4_3d(self.entries, base, 8);
                    let mxy = lane4_3d(self.entries, base, 32);
                    let mnz = lane4_3d(self.entries, base, 16);
                    let mxz = lane4_3d(self.entries, base, 40);
                    let mask = mnx.simd_le(qmxx)
                        & mxx.simd_ge(qmnx)
                        & mny.simd_le(qmxy)
                        & mxy.simd_ge(qmny)
                        & mnz.simd_le(qmxz)
                        & mxz.simd_ge(qmnz);
                    let bits = mask.to_bitmask();
                    if bits != 0 {
                        // query contains child: qmin <= cmin && cmax <= qmax on all axes.
                        let cmask = mnx.simd_ge(qmnx)
                            & mxx.simd_le(qmxx)
                            & mny.simd_ge(qmny)
                            & mxy.simd_le(qmxy)
                            & mnz.simd_ge(qmnz)
                            & mxz.simd_le(qmxz);
                        let cbits = cmask.to_bitmask();
                        for k in 0..4 {
                            if bits & (1 << k) != 0 {
                                let p = pos + k;
                                let index = self.index_at(p);
                                if is_leaf {
                                    visitor(index)?;
                                } else {
                                    stack.push(index);
                                    stack.push(encode_level(child_level, cbits & (1 << k) != 0));
                                }
                            }
                        }
                    }
                    pos += 4;
                }

                while pos < end {
                    let b = self.box_at(pos);
                    if b.overlaps(query) {
                        let index = self.index_at(pos);
                        if is_leaf {
                            visitor(index)?;
                        } else {
                            stack.push(index);
                            stack.push(encode_level(child_level, query.contains(b)));
                        }
                    }
                    pos += 1;
                }
            }

            if stack.len() > 1 {
                let encoded = stack.pop().unwrap();
                level = encoded & LEVEL_MASK;
                contained = (encoded & CONTAINED_FLAG) != 0;
                node_index = stack.pop().unwrap();
            } else {
                return ControlFlow::Continue(());
            }
        }
    }

    #[inline]
    fn distance_squared_at(&self, pos: usize, query: NeighborQuery3D) -> f64 {
        query.distance_squared_to(self.box_at(pos))
    }

    /// Return up to `max_results` item indices nearest to `point`.
    pub fn neighbors(&self, point: Point3D, max_results: usize) -> Vec<usize> {
        self.neighbors_within(point, max_results, f64::INFINITY)
    }

    /// Return up to `max_results` item indices within `max_distance` of `point`.
    pub fn neighbors_within(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
    ) -> Vec<usize> {
        let mut results = Vec::new();
        self.neighbors_into(point, max_results, max_distance, &mut results);
        results
    }

    /// Nearest-neighbor search with a reusable result buffer.
    pub fn neighbors_into(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        results: &mut Vec<usize>,
    ) {
        results.clear();
        if max_results == 0 {
            return;
        }
        if max_results == 1 {
            let mut queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
            if let Some(index) =
                self.nearest_one_with_queue(NeighborQuery3D::Point(point), max_distance, &mut queue)
            {
                results.push(index);
            }
            return;
        }
        let mut top_k = BinaryHeap::with_capacity(max_results.min(self.num_items));
        let mut node_queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        self.collect_neighbors_with_queues(
            NeighborQuery3D::Point(point),
            max_results,
            max_distance,
            results,
            &mut top_k,
            &mut node_queue,
        );
    }

    /// Nearest-neighbor search with reusable result and priority-queue buffers.
    pub fn neighbors_with<'b>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        workspace: &'b mut NeighborWorkspace,
    ) -> &'b [usize] {
        workspace.results.clear();
        if max_results == 0 {
            workspace.queue.clear();
            workspace.node_queue.clear();
            return &workspace.results;
        }
        if max_results == 1 {
            workspace.queue.clear();
            if let Some(index) = self.nearest_one_with_queue(
                NeighborQuery3D::Point(point),
                max_distance,
                &mut workspace.node_queue,
            ) {
                workspace.results.push(index);
            }
            return &workspace.results;
        }
        self.collect_neighbors_with_queues(
            NeighborQuery3D::Point(point),
            max_results,
            max_distance,
            &mut workspace.results,
            &mut workspace.exact_queue,
            &mut workspace.node_queue,
        );
        &workspace.results
    }

    /// Visit items in nondecreasing squared-distance order from `point`.
    pub fn neighbors_each<B, F>(
        &self,
        point: Point3D,
        max_distance: f64,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        let mut workspace = NeighborWorkspace::with_capacity(0, DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        self.neighbors_each_with(point, max_distance, &mut workspace, visitor)
    }

    /// [`neighbors_each`](Self::neighbors_each) reusing a [`NeighborWorkspace`].
    pub fn neighbors_each_with<B, F>(
        &self,
        point: Point3D,
        max_distance: f64,
        workspace: &mut NeighborWorkspace,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        self.visit_neighbors_with_queues(
            NeighborQuery3D::Point(point),
            max_distance,
            &mut workspace.queue,
            &mut workspace.node_queue,
            &mut visitor,
        )
    }

    /// Return up to `max_results` item indices nearest to the box `query`.
    /// See [`Index2D::neighbors_of_box`](crate::Index2D::neighbors_of_box).
    pub fn neighbors_of_box(&self, query: Box3D, max_results: usize) -> Vec<usize> {
        self.neighbors_of_box_within(query, max_results, f64::INFINITY)
    }

    /// Return up to `max_results` item indices within `max_distance` of the
    /// box `query`. See [`Index2D::neighbors_of_box`](crate::Index2D::neighbors_of_box).
    pub fn neighbors_of_box_within(
        &self,
        query: Box3D,
        max_results: usize,
        max_distance: f64,
    ) -> Vec<usize> {
        let mut results = Vec::new();
        self.neighbors_of_box_into(query, max_results, max_distance, &mut results);
        results
    }

    /// Box-query nearest-neighbor search with a reusable result buffer.
    pub fn neighbors_of_box_into(
        &self,
        query: Box3D,
        max_results: usize,
        max_distance: f64,
        results: &mut Vec<usize>,
    ) {
        results.clear();
        if max_results == 0 {
            return;
        }
        if max_results == 1 {
            let mut queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
            if let Some(index) =
                self.nearest_one_with_queue(NeighborQuery3D::Box(query), max_distance, &mut queue)
            {
                results.push(index);
            }
            return;
        }

        let mut top_k = BinaryHeap::with_capacity(max_results.min(self.num_items));
        let mut node_queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        self.collect_neighbors_with_queues(
            NeighborQuery3D::Box(query),
            max_results,
            max_distance,
            results,
            &mut top_k,
            &mut node_queue,
        );
    }

    /// Box-query nearest-neighbor search with reusable result and
    /// priority-queue buffers.
    pub fn neighbors_of_box_with<'na>(
        &self,
        query: Box3D,
        max_results: usize,
        max_distance: f64,
        workspace: &'na mut NeighborWorkspace,
    ) -> &'na [usize] {
        workspace.results.clear();
        if max_results == 0 {
            workspace.queue.clear();
            workspace.node_queue.clear();
            return &workspace.results;
        }
        if max_results == 1 {
            workspace.queue.clear();
            if let Some(index) = self.nearest_one_with_queue(
                NeighborQuery3D::Box(query),
                max_distance,
                &mut workspace.node_queue,
            ) {
                workspace.results.push(index);
            }
            return &workspace.results;
        }

        self.collect_neighbors_with_queues(
            NeighborQuery3D::Box(query),
            max_results,
            max_distance,
            &mut workspace.results,
            &mut workspace.exact_queue,
            &mut workspace.node_queue,
        );
        &workspace.results
    }

    /// Visit items in nondecreasing box-to-box distance order from `query`.
    /// See [`Index2D::neighbors_of_box_each`](crate::Index2D::neighbors_of_box_each).
    pub fn neighbors_of_box_each<B, F>(
        &self,
        query: Box3D,
        max_distance: f64,
        visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        let mut workspace = NeighborWorkspace::with_capacity(0, DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        self.neighbors_of_box_each_with(query, max_distance, &mut workspace, visitor)
    }

    /// [`neighbors_of_box_each`](Self::neighbors_of_box_each) reusing a
    /// [`NeighborWorkspace`].
    pub fn neighbors_of_box_each_with<B, F>(
        &self,
        query: Box3D,
        max_distance: f64,
        workspace: &mut NeighborWorkspace,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        self.visit_neighbors_with_queues(
            NeighborQuery3D::Box(query),
            max_distance,
            &mut workspace.queue,
            &mut workspace.node_queue,
            &mut visitor,
        )
    }

    /// Return up to `max_results` item indices nearest under a custom lower-bound
    /// `metric`. See [`Index3D::neighbors_metric`](crate::Index3D::neighbors_metric).
    pub fn neighbors_metric<M: Fn(Box3D) -> f64>(
        &self,
        metric: M,
        max_results: usize,
        max_distance: f64,
    ) -> Vec<usize> {
        let mut results = Vec::new();
        self.neighbors_metric_into(metric, max_results, max_distance, &mut results);
        results
    }

    /// [`neighbors_metric`](Self::neighbors_metric) into a reused buffer (cleared first).
    pub fn neighbors_metric_into<M: Fn(Box3D) -> f64>(
        &self,
        metric: M,
        max_results: usize,
        max_distance: f64,
        results: &mut Vec<usize>,
    ) {
        results.clear();
        let mut queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        metric_knn::collect_neighbors(
            self.tree_num_nodes(),
            self.tree_num_items(),
            self.tree_node_size(),
            |node| self.level_bounds[upper_bound_level(&self.level_bounds, node)],
            |pos| self.tree_index(pos),
            max_results,
            max_distance,
            |pos| Some(metric(self.tree_bounds(pos))),
            results,
            &mut queue,
        );
    }

    /// Visit items in nondecreasing custom-`metric` distance. See
    /// [`Index3D::neighbors_metric_each`](crate::Index3D::neighbors_metric_each).
    pub fn neighbors_metric_each<B, M, F>(
        &self,
        metric: M,
        max_distance: f64,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        M: Fn(Box3D) -> f64,
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        let mut queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        metric_knn::neighbors_each(
            self.tree_num_nodes(),
            self.tree_num_items(),
            self.tree_node_size(),
            |node| self.level_bounds[upper_bound_level(&self.level_bounds, node)],
            |pos| self.tree_index(pos),
            max_distance,
            |pos| Some(metric(self.tree_bounds(pos))),
            &mut queue,
            &mut visitor,
        )
    }

    fn collect_neighbors_with_queues(
        &self,
        query: NeighborQuery3D,
        max_results: usize,
        max_distance: f64,
        results: &mut Vec<usize>,
        top_k: &mut BinaryHeap<ExactNeighborState>,
        node_queue: &mut BinaryHeap<NeighborNodeState>,
    ) {
        best_first::collect_neighbors_two_queue(
            self.num_nodes,
            self.num_items,
            self.node_size,
            |n| self.level_bound_unchecked(self.upper_bound_level(n)),
            |p| self.index_at(p),
            |node| self.prefetch_node(node),
            max_results,
            max_distance,
            |pos| self.distance_squared_at(pos, query),
            results,
            top_k,
            node_queue,
        );
    }

    fn visit_neighbors_with_queues<B, F>(
        &self,
        query: NeighborQuery3D,
        max_distance: f64,
        queue: &mut BinaryHeap<NeighborState>,
        node_queue: &mut BinaryHeap<NeighborNodeState>,
        visitor: &mut F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        best_first::visit_neighbors_two_queue(
            self.num_nodes,
            self.num_items,
            self.node_size,
            |n| self.level_bound_unchecked(self.upper_bound_level(n)),
            |p| self.index_at(p),
            |node| self.prefetch_node(node),
            max_distance,
            |pos| self.distance_squared_at(pos, query),
            queue,
            node_queue,
            visitor,
        )
    }

    fn nearest_one_with_queue(
        &self,
        query: NeighborQuery3D,
        max_distance: f64,
        queue: &mut BinaryHeap<NeighborNodeState>,
    ) -> Option<usize> {
        best_first::nearest_one(
            self.num_nodes,
            self.num_items,
            self.node_size,
            |n| self.level_bound_unchecked(self.upper_bound_level(n)),
            |p| self.index_at(p),
            |node| self.prefetch_node(node),
            max_distance,
            |pos| self.distance_squared_at(pos, query),
            queue,
        )
    }
}

impl TreeAccess for SimdIndex3D {
    type Bounds = Box3D;

    #[inline]
    fn tree_num_items(&self) -> usize {
        self.num_items
    }
    #[inline]
    fn tree_num_nodes(&self) -> usize {
        self.min_xs.len()
    }
    #[inline]
    fn tree_node_size(&self) -> usize {
        self.node_size
    }
    #[inline]
    fn tree_level_count(&self) -> usize {
        self.level_bounds.len()
    }
    #[inline]
    fn tree_level_bound(&self, level: usize) -> usize {
        self.level_bounds[level]
    }
    #[inline]
    fn tree_bounds(&self, pos: usize) -> Box3D {
        Box3D::new(
            self.min_xs[pos],
            self.min_ys[pos],
            self.min_zs[pos],
            self.max_xs[pos],
            self.max_ys[pos],
            self.max_zs[pos],
        )
    }
    #[inline]
    fn tree_index(&self, pos: usize) -> usize {
        self.indices[pos]
    }
}

impl TreeAccess for SimdIndex3DView<'_> {
    type Bounds = Box3D;

    #[inline]
    fn tree_num_items(&self) -> usize {
        self.num_items
    }
    #[inline]
    fn tree_num_nodes(&self) -> usize {
        self.num_nodes
    }
    #[inline]
    fn tree_node_size(&self) -> usize {
        self.node_size
    }
    #[inline]
    fn tree_level_count(&self) -> usize {
        self.level_count
    }
    #[inline]
    fn tree_level_bound(&self, level: usize) -> usize {
        self.level_bound_unchecked(level)
    }
    #[inline]
    fn tree_bounds(&self, pos: usize) -> Box3D {
        self.box_at(pos)
    }
    #[inline]
    fn tree_index(&self, pos: usize) -> usize {
        self.index_at(pos)
    }
}

impl SimdIndex3DView<'_> {
    #[inline]
    fn prefetch_node(&self, node_index: usize) {
        crate::traversal::prefetch_node_bytes(self.entries, 48, self.indices, node_index);
    }

    /// Return the indices of all items whose boxes the ray segment touches.
    pub fn raycast(&self, ray: Ray3D) -> Vec<usize> {
        let mut results = Vec::new();
        self.raycast_into(ray, &mut results);
        results
    }

    /// Raycast with a reusable result buffer.
    pub fn raycast_into(&self, ray: Ray3D, results: &mut Vec<usize>) {
        let mut stack = crate::traversal::ScratchStack::take();
        self.raycast_into_stack(ray, results, &mut stack);
    }

    /// Raycast with reusable result and traversal buffers.
    pub fn raycast_with<'na>(
        &self,
        ray: Ray3D,
        workspace: &'na mut SearchWorkspace,
    ) -> &'na [usize] {
        self.raycast_into_stack(ray, &mut workspace.results, &mut workspace.stack);
        &workspace.results
    }

    /// Buffer-explicit raycast (mirrors `search_into_stack`).
    #[doc(hidden)]
    pub fn raycast_into_stack(&self, ray: Ray3D, results: &mut Vec<usize>, stack: &mut Vec<usize>) {
        results.clear();
        stack.clear();
        if self.num_items == 0 {
            return;
        }

        let mut node_index = self.num_nodes - 1;
        let mut level = self.level_count - 1;
        loop {
            let end = (node_index + self.node_size).min(self.level_bound_unchecked(level));
            let is_leaf = node_index < self.num_items;
            // Branch-free node test: all hits have to be collected, so the slab
            // tests fold into a bitmask and the loop branches once per hit
            // instead of once per child. A branchless test loop also gives the
            // autovectorizer something to widen, which a `continue` does not.
            let child_level = level.wrapping_sub(1);
            let mut start = node_index;
            while start < end {
                let stop = (start + MASK_CHUNK).min(end);
                let mut mask = 0u64;
                for (i, pos) in (start..stop).enumerate() {
                    mask |= u64::from(ray.intersects_box(self.box_at(pos))) << i;
                }
                for_each_hit(mask, |i| {
                    let index = self.index_at(start + i);
                    if is_leaf {
                        results.push(index);
                    } else {
                        stack.push(frame::pack(index, child_level));
                    }
                });
                start = stop;
            }
            match stack.pop() {
                Some(f) => {
                    if let Some(&next) = stack.last() {
                        self.prefetch_node(frame::node(next));
                    }
                    node_index = frame::node(f);
                    level = frame::level(f);
                }
                None => return,
            }
        }
    }

    /// Return the nearest item whose box the ray segment enters, as
    /// `(item index, entry t)`, or `None` when the segment hits nothing.
    /// See [`Index3D::raycast_closest`](crate::Index3D::raycast_closest).
    pub fn raycast_closest(&self, ray: Ray3D) -> Option<(usize, f64)> {
        let mut workspace = NeighborWorkspace::new();
        self.raycast_closest_with(ray, &mut workspace)
    }

    /// Closest-hit raycast with a reusable priority-queue workspace.
    pub fn raycast_closest_with(
        &self,
        ray: Ray3D,
        workspace: &mut NeighborWorkspace,
    ) -> Option<(usize, f64)> {
        let queue = &mut workspace.node_queue;
        queue.clear();
        if self.num_items == 0 {
            return None;
        }
        let root = self.num_nodes - 1;
        let root_t = ray.enter_t(self.box_at(root))?;
        let mut best_t = crate::ray::inclusive_ray_cutoff(ray.max_distance);
        let mut best_index = None;
        queue.push(NeighborNodeState::new(root, root_t));

        while let Some(node) = queue.pop() {
            // The heap yields nodes by ascending entry t, and a node's entry t is a
            // lower bound on every descendant's, so once it reaches the best hit we stop.
            if node.dist >= best_t {
                break;
            }
            let node_index = node.index;
            let upper = self.upper_bound_level(node_index);
            let end = (node_index + self.node_size).min(self.level_bound_unchecked(upper));
            let is_leaf = node_index < self.num_items;
            for pos in node_index..end {
                let Some(t) = ray.enter_t(self.box_at(pos)) else {
                    continue;
                };
                if t >= best_t {
                    continue;
                }
                if is_leaf {
                    best_t = t;
                    best_index = Some(self.index_at(pos));
                } else {
                    queue.push(NeighborNodeState::new(self.index_at(pos), t));
                }
            }
        }

        best_index.map(|index| (index, best_t))
    }

    /// Return `true` when the ray segment enters at least one item's box.
    ///
    /// See [`Index3D::raycast_any`](crate::Index3D::raycast_any): a depth-first
    /// descent that returns at the first leaf box the segment enters. The view
    /// reads interleaved records from its bytes, so the slab test is the scalar
    /// hit mask [`Index3DView::raycast_any`](crate::Index3DView::raycast_any)
    /// runs, not the SoA vector kernel of the owned index.
    pub fn raycast_any(&self, ray: Ray3D) -> bool {
        let mut stack = crate::traversal::ScratchStack::take();
        crate::raycast::any_hit::<true>(
            self.num_nodes,
            self.num_items,
            self.node_size,
            self.level_count,
            |level| self.level_bound_unchecked(level),
            |pos| self.index_at(pos),
            |pos| ray.intersects_box(self.box_at(pos)),
            &mut stack,
        )
    }

    /// The `raycast_any` of 0.33.0: [`raycast_each`](Self::raycast_each) stopped
    /// at its first hit. Kept so the depth-first form can be timed against it in
    /// one binary.
    #[doc(hidden)]
    pub fn raycast_any_queue(&self, ray: Ray3D) -> bool {
        self.raycast_each(ray, |_, _| ControlFlow::Break(()))
            .is_break()
    }

    /// Visit items in nondecreasing entry-`t` order along the ray segment.
    ///
    /// The visitor receives `(item index, entry t)`. Return
    /// [`ControlFlow::Break`] to stop early - for example after the first N
    /// occluders. `t` is `0.0` when the ray origin starts inside a box.
    pub fn raycast_each<B, F>(&self, ray: Ray3D, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        let mut workspace = NeighborWorkspace::with_capacity(0, DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        self.raycast_each_with(ray, &mut workspace, visitor)
    }

    /// [`raycast_each`](Self::raycast_each) reusing a [`NeighborWorkspace`].
    pub fn raycast_each_with<B, F>(
        &self,
        ray: Ray3D,
        workspace: &mut NeighborWorkspace,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        let queue = &mut workspace.queue;
        queue.clear();
        if self.num_items == 0 {
            return ControlFlow::Continue(());
        }

        let mut node_index = self.num_nodes - 1;
        loop {
            let upper = self.upper_bound_level(node_index);
            let end = (node_index + self.node_size).min(self.level_bound_unchecked(upper));
            let is_leaf = node_index < self.num_items;

            for pos in node_index..end {
                if let Some(t) = ray.enter_t(self.box_at(pos)) {
                    queue.push(NeighborState::new(self.index_at(pos), is_leaf, t));
                }
            }

            let mut continue_search = false;
            while let Some(state) = queue.pop() {
                if state.is_leaf {
                    visitor(state.index, state.dist)?;
                } else {
                    node_index = state.index;
                    continue_search = true;
                    break;
                }
            }
            if !continue_search {
                return ControlFlow::Continue(());
            }
        }
    }
}
