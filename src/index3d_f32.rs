//! f32-storage SoA index variant for 3D boxes with SIMD searches (`f32-storage` feature).
//!
//! Built from f64 input through [`Index3DBuilder::finish_simd_f32`]. Coordinates
//! are stored as `f32` rounded outward, so stored boxes can be larger than the
//! original f64 boxes. Rounded range search returns every exact hit, and may
//! also include extra near-boundary hits. Use `search_exact*` for exact range
//! hits when the original f64 boxes are available.
//!
//! Exact methods trade some speed for compact storage. Prefer f64 indexes for
//! exact range queries with many hits and fastest exact KNN.

use crate::{
    build::BuildError,
    builder3d::BuildConfig3D,
    f32_storage::{Box3DF32, CountSink, F32Columns3D, HitSink, columns3d_from_parsed},
    geometry::{Box3D, Overlaps3D},
    index2d::{MASK_CHUNK, for_each_hit, frame},
    ordered::{collect_ordered, search_ordered_each},
    persistence::{LoadError, parse_index},
    range::search_region_each,
    ray::Ray3D,
    sort3d::{SortKey3DContext, encode_sort_by_key_3d},
    tree::{TreeLayout, try_compute_tree_layout},
    tree_access::{TreeAccess, leaf_group_range},
    triangle::Triangle3,
};

mod serializer;
#[cfg(feature = "simd")]
mod simd_serialization;
pub use serializer::Serializer3DF32;

// Point kNN over the owned f32 indexes (scalar `Index3DF32` + SIMD
// `SimdIndex3DF32`) needs these whenever `f32-storage` is enabled.
#[cfg(feature = "simd")]
use crate::f32_storage::{CONTAINED_FLAG, LEVEL_MASK, encode_level};
#[cfg(feature = "simd")]
use crate::persistence::read_u64_le_unchecked;
#[cfg(feature = "simd")]
use crate::{
    config::DEFAULT_NEIGHBOR_QUEUE_CAPACITY,
    neighbors::{
        ExactNeighborState, NeighborNodeState, NeighborState, level_end_of, max_distance_squared,
        push_top_k,
    },
};
use crate::{
    geometry::{Point3D, fold_max, fold_min},
    neighbors::NeighborWorkspace,
};
#[cfg(feature = "simd")]
use std::collections::BinaryHeap;
#[cfg(feature = "simd")]
use wide::f64x4;

// Imports used only by the SIMD query frontend (SimdIndex3DF32 + its view).
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use crate::leftpack::{compress8, leftpack4};
use crate::traversal::SearchWorkspace;
use crate::{config::GATHER_PREFETCH_DISTANCE, traversal::prefetch_read};
use std::ops::ControlFlow;

/// Build the canonical scalar f32 storage from already-decoded SoA columns.
fn index3d_from_columns(columns: F32Columns3D) -> Index3DF32 {
    Index3DF32 {
        node_size: columns.node_size,
        num_items: columns.num_items,
        level_bounds: columns.level_bounds,
        min_xs: columns.min_xs,
        min_ys: columns.min_ys,
        min_zs: columns.min_zs,
        max_xs: columns.max_xs,
        max_ys: columns.max_ys,
        max_zs: columns.max_zs,
        indices: columns.indices,
        aggregates: None,
    }
}

/// Build the native `f32` SoA tree (sort + pack + outward-rounded MBRs) directly
/// from f64 input, with no transient f64 tree. Returns the neutral [`Index3DF32`]
/// storage; `SimdIndex3DF32` is built by moving its columns.
pub(crate) fn build_f32_3(
    config: BuildConfig3D,
    items: Vec<Box3D>,
) -> Result<Index3DF32, BuildError> {
    let node_size = config.node_size;
    let num_items = config.num_items;

    if num_items == 0 {
        return Ok(Index3DF32 {
            node_size,
            num_items,
            level_bounds: vec![0],
            min_xs: Vec::new(),
            min_ys: Vec::new(),
            min_zs: Vec::new(),
            max_xs: Vec::new(),
            max_ys: Vec::new(),
            max_zs: Vec::new(),
            indices: Vec::new(),
            aggregates: None,
        });
    }

    if num_items <= node_size {
        return Ok(build_single_node_3d_f32(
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

    let mut min_xs = vec![0.0f32; num_nodes];
    let mut min_ys = vec![0.0f32; num_nodes];
    let mut min_zs = vec![0.0f32; num_nodes];
    let mut max_xs = vec![0.0f32; num_nodes];
    let mut max_ys = vec![0.0f32; num_nodes];
    let mut max_zs = vec![0.0f32; num_nodes];
    let mut indices = vec![0usize; num_nodes];

    let (mut emnx, mut emny, mut emnz) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let (mut emxx, mut emxy, mut emxz) = (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for b in &items {
        emnx = fold_min(emnx, b.min_x);
        emny = fold_min(emny, b.min_y);
        emnz = fold_min(emnz, b.min_z);
        emxx = fold_max(emxx, b.max_x);
        emxy = fold_max(emxy, b.max_y);
        emxz = fold_max(emxz, b.max_z);
    }
    let extent = Box3D::new(emnx, emny, emnz, emxx, emxy, emxz);

    #[cfg(feature = "parallel")]
    let use_parallel = config.parallel && num_items >= config.parallel_min_items;
    let context = SortKey3DContext::new(extent, config.radix, config.radix_bits);
    #[cfg(feature = "parallel")]
    let context = context.parallel(use_parallel);
    let order = encode_sort_by_key_3d(&items, config.sort_key, context);

    for (slot, &(_, orig)) in order.iter().enumerate() {
        if let Some(&(_, ahead)) = order.get(slot + GATHER_PREFETCH_DISTANCE) {
            prefetch_read(items.as_ptr().wrapping_add(ahead));
        }
        let b = Box3DF32::from_box3d_outward(items[orig]);
        min_xs[slot] = b.min_x;
        min_ys[slot] = b.min_y;
        min_zs[slot] = b.min_z;
        max_xs[slot] = b.max_x;
        max_ys[slot] = b.max_y;
        max_zs[slot] = b.max_z;
        indices[slot] = orig;
    }

    let mut read_pos = 0usize;
    let mut write_pos = num_items;
    for &level_end in &level_bounds[0..level_bounds.len() - 1] {
        while read_pos < level_end {
            let node_index = read_pos;
            let (mut nmnx, mut nmny, mut nmnz) = (f32::INFINITY, f32::INFINITY, f32::INFINITY);
            let (mut nmxx, mut nmxy, mut nmxz) =
                (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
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

    Ok(Index3DF32 {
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

fn build_single_node_3d_f32(
    node_size: usize,
    num_items: usize,
    level_bounds: Vec<usize>,
    items: Vec<Box3D>,
) -> Index3DF32 {
    let cap = num_items + 1;
    let mut min_xs = Vec::with_capacity(cap);
    let mut min_ys = Vec::with_capacity(cap);
    let mut min_zs = Vec::with_capacity(cap);
    let mut max_xs = Vec::with_capacity(cap);
    let mut max_ys = Vec::with_capacity(cap);
    let mut max_zs = Vec::with_capacity(cap);
    let mut indices = Vec::with_capacity(cap);

    let (mut rmnx, mut rmny, mut rmnz) = (f32::INFINITY, f32::INFINITY, f32::INFINITY);
    let (mut rmxx, mut rmxy, mut rmxz) = (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (idx, b) in items.into_iter().enumerate() {
        let b = Box3DF32::from_box3d_outward(b);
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

    Index3DF32 {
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

/// Finished read-only f32-storage 3D SIMD index.
///
/// Created through [`Index3DBuilder::finish_simd_f32`](crate::Index3DBuilder::finish_simd_f32).
/// Half the box storage of [`SimdIndex3D`](crate::SimdIndex3D). Rounded range
/// search may include extra near-boundary hits. Use `search_exact` for exact
/// range hits when the original f64 boxes are available.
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
#[cfg(feature = "simd")]
#[derive(Clone)]
pub struct SimdIndex3DF32 {
    node_size: usize,
    num_items: usize,
    level_bounds: Vec<usize>,
    min_xs: Vec<f32>,
    min_ys: Vec<f32>,
    min_zs: Vec<f32>,
    max_xs: Vec<f32>,
    max_ys: Vec<f32>,
    max_zs: Vec<f32>,
    indices: Vec<usize>,
    aggregates: Option<crate::aggregates::Aggregates>,
}

// Point kNN is a scalar priority-queue descent (not SIMD); the heavy traversal
// lives in `crate::neighbors`. The scalar `Index3DF32` and SIMD `SimdIndex3DF32`
// are field-identical, so each carries the same thin adapter into it.
impl Index3DF32 {
    /// Up to `max_results` item indices nearest to `point` by rounded f32 boxes.
    ///
    /// Distances use the outward-rounded f32 boxes (lower bounds of the exact
    /// f64 distances). Use [`neighbors_exact`](Self::neighbors_exact) when
    /// you need exact nearest neighbors over your original f64 boxes.
    pub fn neighbors(&self, point: Point3D, max_results: usize) -> Vec<usize> {
        crate::neighbors::point_neighbors(self, point, max_results)
    }

    /// Up to `max_results` rounded-box nearest items within `max_distance`.
    pub fn neighbors_within(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
    ) -> Vec<usize> {
        crate::neighbors::point_neighbors_within(self, point, max_results, max_distance)
    }

    /// Rounded-box nearest-neighbor search with a reusable result buffer.
    pub fn neighbors_into(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        results: &mut Vec<usize>,
    ) {
        crate::neighbors::point_neighbors_into(self, point, max_results, max_distance, results);
    }

    /// Rounded-box nearest-neighbor search with reusable result and queue buffers.
    pub fn neighbors_with<'a>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        workspace: &'a mut NeighborWorkspace,
    ) -> &'a [usize] {
        crate::neighbors::point_neighbors_with(self, point, max_results, max_distance, workspace)
    }

    /// Exact nearest neighbors over caller-owned f64 boxes.
    ///
    /// The f32 tree is used as a lower-bound traversal index. `box_at` must
    /// return the original box for the item index passed to it. Prefer f64
    /// indexes for fastest exact KNN.
    pub fn neighbors_exact<F>(&self, point: Point3D, max_results: usize, box_at: F) -> Vec<usize>
    where
        F: FnMut(usize) -> Box3D,
    {
        crate::neighbors::point_neighbors_exact(self, point, max_results, box_at)
    }

    /// Exact nearest neighbors within `max_distance` over caller-owned f64 boxes.
    pub fn neighbors_exact_within<F>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        box_at: F,
    ) -> Vec<usize>
    where
        F: FnMut(usize) -> Box3D,
    {
        crate::neighbors::point_neighbors_exact_within(
            self,
            point,
            max_results,
            max_distance,
            box_at,
        )
    }

    /// Exact nearest-neighbor search with a reusable result buffer.
    pub fn neighbors_exact_into<F>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        box_at: F,
        results: &mut Vec<usize>,
    ) where
        F: FnMut(usize) -> Box3D,
    {
        crate::neighbors::point_neighbors_exact_into(
            self,
            point,
            max_results,
            max_distance,
            box_at,
            results,
        );
    }

    /// Exact nearest-neighbor search with reusable result and queue buffers.
    pub fn neighbors_exact_with<'a, F>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        box_at: F,
        workspace: &'a mut NeighborWorkspace,
    ) -> &'a [usize]
    where
        F: FnMut(usize) -> Box3D,
    {
        crate::neighbors::point_neighbors_exact_with(
            self,
            point,
            max_results,
            max_distance,
            box_at,
            workspace,
        )
    }

    /// Visit rounded-box nearest items in nondecreasing squared-distance order.
    pub fn neighbors_each<B, F>(
        &self,
        point: Point3D,
        max_distance: f64,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        crate::neighbors::visit_point_neighbors(self, point, max_distance, &mut visitor)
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
        crate::neighbors::visit_point_neighbors_with(
            self,
            point,
            max_distance,
            workspace,
            &mut visitor,
        )
    }
}

impl crate::neighbors::PointKnn for Index3DF32 {
    type Point = Point3D;
    type ExactBox = Box3D;

    #[inline]
    fn knn_prefetch(&self, node: usize) {
        crate::traversal::prefetch_node_columns(
            [
                &self.min_xs,
                &self.min_ys,
                &self.min_zs,
                &self.max_xs,
                &self.max_ys,
                &self.max_zs,
            ],
            &self.indices,
            node,
        );
    }

    #[inline]
    fn knn_num_nodes(&self) -> usize {
        self.min_xs.len()
    }

    #[inline]
    fn knn_num_items(&self) -> usize {
        self.num_items
    }

    #[inline]
    fn knn_node_size(&self) -> usize {
        self.node_size
    }

    #[inline]
    fn knn_point_is_valid(point: Point3D) -> bool {
        point.x.is_finite() && point.y.is_finite() && point.z.is_finite()
    }

    #[inline]
    fn knn_level_end(&self, node: usize) -> usize {
        crate::neighbors::level_end_of(&self.level_bounds, node)
    }

    #[inline]
    fn knn_index_at(&self, pos: usize) -> usize {
        self.indices[pos]
    }

    #[inline]
    fn knn_distance_squared_to(&self, pos: usize, point: Point3D) -> f64 {
        let dx = axis_distance(point.x, self.min_xs[pos] as f64, self.max_xs[pos] as f64);
        let dy = axis_distance(point.y, self.min_ys[pos] as f64, self.max_ys[pos] as f64);
        let dz = axis_distance(point.z, self.min_zs[pos] as f64, self.max_zs[pos] as f64);
        dx * dx + dy * dy + dz * dz
    }

    #[inline]
    fn exact_distance_squared(point: Point3D, bbox: Box3D) -> f64 {
        bbox.distance_squared_to(point)
    }
}

#[cfg(feature = "simd")]
#[inline]
fn load4_f32_as_f64(slice: &[f32], pos: usize) -> f64x4 {
    let s = &slice[pos..pos + 4];
    f64x4::from([s[0] as f64, s[1] as f64, s[2] as f64, s[3] as f64])
}

// Point kNN on the SIMD f32 index: 4-wide f64x4 distance evaluation widened
// directly from the f32 SoA columns (bit-identical to scalar `PointKnn`).
#[cfg(feature = "simd")]
impl SimdIndex3DF32 {
    /// Up to `max_results` item indices nearest to `point` by rounded f32 boxes.
    ///
    /// Distances use the outward-rounded f32 boxes (lower bounds of the exact
    /// f64 distances). Use [`neighbors_exact`](Self::neighbors_exact) when
    /// you need exact nearest neighbors over your original f64 boxes.
    pub fn neighbors(&self, point: Point3D, max_results: usize) -> Vec<usize> {
        self.neighbors_within(point, max_results, f64::INFINITY)
    }

    /// Up to `max_results` rounded-box nearest items within `max_distance`.
    pub fn neighbors_within(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
    ) -> Vec<usize> {
        let mut results = Vec::with_capacity(max_results.min(self.num_items));
        self.neighbors_into(point, max_results, max_distance, &mut results);
        results
    }

    /// Rounded-box nearest-neighbor search with a reusable result buffer.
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
            if let Some(index) = self.nearest_one_with_queue(point, max_distance, &mut queue) {
                results.push(index);
            }
            return;
        }

        let mut top_k = BinaryHeap::with_capacity(max_results.min(self.num_items));
        let mut node_queue = BinaryHeap::with_capacity(DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        self.collect_neighbors_with_queues(
            point,
            max_results,
            max_distance,
            results,
            &mut top_k,
            &mut node_queue,
        );
    }

    /// Rounded-box nearest-neighbor search with reusable result and queue buffers.
    pub fn neighbors_with<'a>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        workspace: &'a mut NeighborWorkspace,
    ) -> &'a [usize] {
        workspace.results.clear();
        if max_results == 0 {
            workspace.exact_queue.clear();
            workspace.node_queue.clear();
            return &workspace.results;
        }
        if max_results == 1 {
            workspace.exact_queue.clear();
            if let Some(index) =
                self.nearest_one_with_queue(point, max_distance, &mut workspace.node_queue)
            {
                workspace.results.push(index);
            }
            return &workspace.results;
        }

        self.collect_neighbors_with_queues(
            point,
            max_results,
            max_distance,
            &mut workspace.results,
            &mut workspace.exact_queue,
            &mut workspace.node_queue,
        );
        &workspace.results
    }

    /// Exact nearest neighbors over caller-owned f64 boxes.
    ///
    /// The f32 tree is used as a lower-bound traversal index. `box_at` must
    /// return the original box for the item index passed to it. Prefer f64
    /// indexes for fastest exact KNN.
    pub fn neighbors_exact<F>(&self, point: Point3D, max_results: usize, box_at: F) -> Vec<usize>
    where
        F: FnMut(usize) -> Box3D,
    {
        crate::neighbors::point_neighbors_exact(self, point, max_results, box_at)
    }

    /// Exact nearest neighbors within `max_distance` over caller-owned f64 boxes.
    pub fn neighbors_exact_within<F>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        box_at: F,
    ) -> Vec<usize>
    where
        F: FnMut(usize) -> Box3D,
    {
        crate::neighbors::point_neighbors_exact_within(
            self,
            point,
            max_results,
            max_distance,
            box_at,
        )
    }

    /// Exact nearest-neighbor search with a reusable result buffer.
    pub fn neighbors_exact_into<F>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        box_at: F,
        results: &mut Vec<usize>,
    ) where
        F: FnMut(usize) -> Box3D,
    {
        crate::neighbors::point_neighbors_exact_into(
            self,
            point,
            max_results,
            max_distance,
            box_at,
            results,
        );
    }

    /// Exact nearest-neighbor search with reusable result and queue buffers.
    pub fn neighbors_exact_with<'a, F>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        box_at: F,
        workspace: &'a mut NeighborWorkspace,
    ) -> &'a [usize]
    where
        F: FnMut(usize) -> Box3D,
    {
        crate::neighbors::point_neighbors_exact_with(
            self,
            point,
            max_results,
            max_distance,
            box_at,
            workspace,
        )
    }

    /// Visit rounded-box nearest items in nondecreasing squared-distance order.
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
            point,
            max_distance,
            &mut workspace.queue,
            &mut workspace.node_queue,
            &mut visitor,
        )
    }

    #[inline]
    fn point_distance_squared_at(&self, pos: usize, point: Point3D) -> f64 {
        let dx = axis_distance(point.x, self.min_xs[pos] as f64, self.max_xs[pos] as f64);
        let dy = axis_distance(point.y, self.min_ys[pos] as f64, self.max_ys[pos] as f64);
        let dz = axis_distance(point.z, self.min_zs[pos] as f64, self.max_zs[pos] as f64);
        dx * dx + dy * dy + dz * dz
    }

    fn collect_neighbors_with_queues(
        &self,
        point: Point3D,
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
        if self.num_items == 0
            || !point.x.is_finite()
            || !point.y.is_finite()
            || !point.z.is_finite()
        {
            return;
        }
        let root_index = self.min_xs.len() - 1;
        if cutoff.is_finite() && self.point_distance_squared_at(root_index, point) > cutoff {
            return;
        }

        let qx = f64x4::splat(point.x);
        let qy = f64x4::splat(point.y);
        let qz = f64x4::splat(point.z);
        let zero = f64x4::splat(0.0);
        let mut cutoff_v = f64x4::splat(cutoff);
        let mut node_index = root_index;

        loop {
            let end =
                (node_index + self.node_size).min(level_end_of(&self.level_bounds, node_index));
            let is_leaf = node_index < self.num_items;

            let mut pos = node_index;
            while pos + 4 <= end {
                let dx = (load4_f32_as_f64(&self.min_xs, pos) - qx)
                    .fast_max(qx - load4_f32_as_f64(&self.max_xs, pos))
                    .fast_max(zero);
                let dy = (load4_f32_as_f64(&self.min_ys, pos) - qy)
                    .fast_max(qy - load4_f32_as_f64(&self.max_ys, pos))
                    .fast_max(zero);
                let dz = (load4_f32_as_f64(&self.min_zs, pos) - qz)
                    .fast_max(qz - load4_f32_as_f64(&self.max_zs, pos))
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
                let d = self.point_distance_squared_at(pos, point);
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
                        crate::neighbors::PointKnn::knn_prefetch(self, next.index);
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
        point: Point3D,
        max_distance: f64,
        queue: &mut BinaryHeap<NeighborNodeState>,
    ) -> Option<usize> {
        queue.clear();
        let mut best_dist = max_distance_squared(max_distance)?;
        if self.num_items == 0
            || !point.x.is_finite()
            || !point.y.is_finite()
            || !point.z.is_finite()
        {
            return None;
        }
        let qx = f64x4::splat(point.x);
        let qy = f64x4::splat(point.y);
        let qz = f64x4::splat(point.z);
        let zero = f64x4::splat(0.0);
        let mut cutoff = f64x4::splat(best_dist);
        let mut best_index = None;
        let mut node_index = self.min_xs.len() - 1;

        loop {
            let end =
                (node_index + self.node_size).min(level_end_of(&self.level_bounds, node_index));
            let is_leaf = node_index < self.num_items;

            let mut pos = node_index;
            while pos + 4 <= end {
                let dx = (load4_f32_as_f64(&self.min_xs, pos) - qx)
                    .fast_max(qx - load4_f32_as_f64(&self.max_xs, pos))
                    .fast_max(zero);
                let dy = (load4_f32_as_f64(&self.min_ys, pos) - qy)
                    .fast_max(qy - load4_f32_as_f64(&self.max_ys, pos))
                    .fast_max(zero);
                let dz = (load4_f32_as_f64(&self.min_zs, pos) - qz)
                    .fast_max(qz - load4_f32_as_f64(&self.max_zs, pos))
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
                let d = self.point_distance_squared_at(pos, point);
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
                        crate::neighbors::PointKnn::knn_prefetch(self, next.index);
                    }
                    node_index = state.index;
                }
                _ => return best_index,
            }
        }
    }

    fn visit_neighbors_with_queues<B, F>(
        &self,
        point: Point3D,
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
        if self.num_items == 0
            || !point.x.is_finite()
            || !point.y.is_finite()
            || !point.z.is_finite()
        {
            return ControlFlow::Continue(());
        }
        let root_index = self.min_xs.len() - 1;
        let root_dist = self.point_distance_squared_at(root_index, point);
        if root_dist > max_dist_sq {
            return ControlFlow::Continue(());
        }
        node_queue.push(NeighborNodeState::new(root_index, root_dist));

        let qx = f64x4::splat(point.x);
        let qy = f64x4::splat(point.y);
        let qz = f64x4::splat(point.z);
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
                    crate::neighbors::PointKnn::knn_prefetch(self, next.index);
                }
                let end =
                    (node.index + self.node_size).min(level_end_of(&self.level_bounds, node.index));
                let is_leaf = node.index < self.num_items;

                let mut pos = node.index;
                while pos + 4 <= end {
                    let dx = (load4_f32_as_f64(&self.min_xs, pos) - qx)
                        .fast_max(qx - load4_f32_as_f64(&self.max_xs, pos))
                        .fast_max(zero);
                    let dy = (load4_f32_as_f64(&self.min_ys, pos) - qy)
                        .fast_max(qy - load4_f32_as_f64(&self.max_ys, pos))
                        .fast_max(zero);
                    let dz = (load4_f32_as_f64(&self.min_zs, pos) - qz)
                        .fast_max(qz - load4_f32_as_f64(&self.max_zs, pos))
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
                    let d = self.point_distance_squared_at(pos, point);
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
}

#[cfg(feature = "simd")]
impl crate::neighbors::PointKnn for SimdIndex3DF32 {
    type Point = Point3D;
    type ExactBox = Box3D;

    #[inline]
    fn knn_prefetch(&self, node: usize) {
        crate::traversal::prefetch_node_columns(
            [
                &self.min_xs,
                &self.min_ys,
                &self.min_zs,
                &self.max_xs,
                &self.max_ys,
                &self.max_zs,
            ],
            &self.indices,
            node,
        );
    }

    #[inline]
    fn knn_num_nodes(&self) -> usize {
        self.min_xs.len()
    }

    #[inline]
    fn knn_num_items(&self) -> usize {
        self.num_items
    }

    #[inline]
    fn knn_node_size(&self) -> usize {
        self.node_size
    }

    #[inline]
    fn knn_point_is_valid(point: Point3D) -> bool {
        point.x.is_finite() && point.y.is_finite() && point.z.is_finite()
    }

    #[inline]
    fn knn_level_end(&self, node: usize) -> usize {
        crate::neighbors::level_end_of(&self.level_bounds, node)
    }

    #[inline]
    fn knn_index_at(&self, pos: usize) -> usize {
        self.indices[pos]
    }

    #[inline]
    fn knn_distance_squared_to(&self, pos: usize, point: Point3D) -> f64 {
        let dx = axis_distance(point.x, self.min_xs[pos] as f64, self.max_xs[pos] as f64);
        let dy = axis_distance(point.y, self.min_ys[pos] as f64, self.max_ys[pos] as f64);
        let dz = axis_distance(point.z, self.min_zs[pos] as f64, self.max_zs[pos] as f64);
        dx * dx + dy * dy + dz * dz
    }

    #[inline]
    fn exact_distance_squared(point: Point3D, bbox: Box3D) -> f64 {
        bbox.distance_squared_to(point)
    }
}

#[cfg(feature = "simd")]
impl SimdIndex3DF32 {
    /// Up to `max_results` items overlapping `region`, in nondecreasing `key`
    /// order.
    ///
    /// See [`Index3D::search_ordered`](crate::Index3D::search_ordered) for the
    /// admissible-lower-bound contract the `key` must satisfy and for when to
    /// prefer this over [`search_region`](Self::search_region);
    /// [`view_depth_3d`](crate::view_depth_3d) is the ready-made key for
    /// front-to-back order.
    ///
    /// Boxes are the stored `f32` widened back to `f64`. They were rounded
    /// outward, so a widened box can only be larger — which keeps the key an
    /// admissible lower bound and makes the result the same conservative
    /// superset the other queries here return.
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
    /// Items overlapping the region `region` — any [`Overlaps3D`] shape, such as
    /// [`Frustum3D`](crate::Frustum3D) or a [`Box3D`].
    ///
    /// Boxes are tested after widening the stored `f32` back to `f64`; since they were
    /// rounded outward, the result is the same conservative superset the other
    /// queries here return.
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

    /// Return every item whose rounded `f32` bounding box lies within
    /// `max_distance` (inclusive, Euclidean) of `query`, in unsorted DFS order.
    ///
    /// Because stored boxes are rounded outward to `f32`, this returns a
    /// conservative superset of the exact `f64` answer. Use
    /// [`search_within_into`](Self::search_within_into) or
    /// [`search_within_each`](Self::search_within_each) to avoid allocating a
    /// `Vec` per call.
    pub fn search_within(&self, query: Box3D, max_distance: f64) -> Vec<usize> {
        let mut out = Vec::new();
        self.search_within_into(query, max_distance, &mut out);
        out
    }

    /// [`search_within`](Self::search_within) into a reused buffer (cleared
    /// first).
    pub fn search_within_into(&self, query: Box3D, max_distance: f64, out: &mut Vec<usize>) {
        out.clear();
        let mut stack = crate::traversal::ScratchStack::take();
        crate::join::collect_within_switched(
            self,
            query,
            max_distance,
            crate::join::DistanceTest::new(max_distance),
            &mut stack,
            |index| out.push(index),
        );
    }

    /// Visit every item within `max_distance` of `query` without collecting a
    /// result `Vec`. Return [`ControlFlow::Break`] for early exit.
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
        crate::join::within_core(
            self,
            query,
            crate::join::DistanceTest::new(max_distance),
            &mut stack,
            visitor,
        )
    }

    /// Return `true` when at least one item lies within `max_distance` of
    /// `query`.
    pub fn search_within_any(&self, query: Box3D, max_distance: f64) -> bool {
        crate::join::any_within_core(self, query, crate::join::DistanceTest::new(max_distance))
    }

    /// Count the items within `max_distance` of `query` without collecting
    /// them.
    pub fn count_within(&self, query: Box3D, max_distance: f64) -> usize {
        let mut count = 0usize;
        let mut stack = crate::traversal::ScratchStack::take();
        crate::join::collect_within_switched(
            self,
            query,
            max_distance,
            crate::join::DistanceTest::new(max_distance),
            &mut stack,
            |_| count += 1,
        );
        count
    }

    /// Bracket and estimate how many items `query` would hit, from node boxes
    /// alone.
    ///
    /// Nodes the window contains count whole, nodes it misses are dropped, and
    /// nodes it cuts are expanded while their level is above `stop_level` and
    /// scored by the fraction of their box inside the window once it is not.
    /// `stop_level = 0` examines leaf boxes (`lower == upper == count(query)`);
    /// `stop_level = 1` never touches leaves.
    pub fn estimate_count(&self, query: Box3D, stop_level: usize) -> crate::Estimate {
        crate::estimate::estimate_core(
            self,
            stop_level,
            |b| b.overlaps(query),
            |b| query.contains_box(b),
            |b| crate::estimate::box_fraction_3d(b, query),
        )
    }

    /// Fold node aggregates over `query` (exact over the stored outward-rounded
    /// `f32` boxes). Returns `None` if this index was built without aggregates.
    pub fn aggregate(&self, query: Box3D) -> Option<crate::Aggregate> {
        let agg = self.aggregates.as_ref()?;
        Some(crate::aggregates::aggregate_region_core(
            self,
            agg,
            |node| node.overlaps(query),
            |node| query.contains(node),
        ))
    }

    /// Fold node aggregates over an arbitrary [`Overlaps3D`](crate::Overlaps3D)
    /// region. Subtrees accepted by `contains_box` fold in O(1); returns `None`
    /// if this index was built without aggregates.
    pub fn aggregate_region<Q: Overlaps3D>(&self, region: Q) -> Option<crate::Aggregate> {
        let agg = self.aggregates.as_ref()?;
        Some(crate::aggregates::aggregate_region_core(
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
        D: FnMut(Box3D, crate::Aggregate) -> crate::NodeDecision,
        F: FnMut(usize, bool) -> ControlFlow<B>,
    {
        let agg = self.aggregates.as_ref()?;
        Some(crate::aggregates::search_with_aggregates_each_core(
            self, agg, decide, visitor,
        ))
    }
    /// Build the SIMD frontend by moving the columns out of the native f32 build.
    /// Per-node aggregate summaries attached to this index, if built with
    /// [`Index3DBuilder::aggregate_scalar`](crate::Index3DBuilder::aggregate_scalar)
    /// or [`Index3DBuilder::aggregate_mask`](crate::Index3DBuilder::aggregate_mask).
    pub fn aggregates(&self) -> Option<&crate::Aggregates> {
        self.aggregates.as_ref()
    }

    pub(crate) fn from_scalar(s: Index3DF32) -> Self {
        Self {
            node_size: s.node_size,
            num_items: s.num_items,
            level_bounds: s.level_bounds,
            min_xs: s.min_xs,
            min_ys: s.min_ys,
            min_zs: s.min_zs,
            max_xs: s.max_xs,
            max_ys: s.max_ys,
            max_zs: s.max_zs,
            indices: s.indices,
            aggregates: s.aggregates,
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

    /// Total extent of indexed items, or `None` for an empty index.
    ///
    /// The returned box covers the exact f64 extent.
    pub fn extent(&self) -> Option<Box3D> {
        if self.num_items == 0 {
            None
        } else {
            let last = self.min_xs.len() - 1;
            Some(Box3D::new(
                self.min_xs[last] as f64,
                self.min_ys[last] as f64,
                self.min_zs[last] as f64,
                self.max_xs[last] as f64,
                self.max_ys[last] as f64,
                self.max_zs[last] as f64,
            ))
        }
    }

    /// Packed node size used by this index.
    pub fn node_size(&self) -> usize {
        self.node_size
    }

    /// Item indices whose rounded f32 box intersects `query`.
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

    /// Rounded-box range search with a reusable result buffer.
    pub fn search_into(&self, query: Box3D, out: &mut Vec<usize>) {
        let mut stack = crate::traversal::ScratchStack::take();
        self.search_into_stack(query, out, &mut stack);
    }

    /// Rounded-box range search with reusable result and traversal buffers.
    pub fn search_with<'a>(&self, query: Box3D, workspace: &'a mut SearchWorkspace) -> &'a [usize] {
        self.search_into_stack(query, &mut workspace.results, &mut workspace.stack);
        &workspace.results
    }

    /// Exact item indices whose caller-owned f64 box intersects `query`.
    ///
    /// Best suited for compact indexes when exact range queries return few hits.
    pub fn search_exact<F>(&self, query: Box3D, box_at: F) -> Vec<usize>
    where
        F: FnMut(usize) -> Box3D,
    {
        let mut out = Vec::new();
        self.search_exact_into(query, box_at, &mut out);
        out
    }

    /// Exact search with a reusable result buffer.
    #[inline]
    pub fn search_exact_into<F>(&self, query: Box3D, box_at: F, out: &mut Vec<usize>)
    where
        F: FnMut(usize) -> Box3D,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        self.search_refined_into_stack(query, box_at, out, &mut stack);
    }

    /// Exact search with reusable result and traversal buffers.
    #[inline]
    pub fn search_exact_with<'a, F>(
        &self,
        query: Box3D,
        box_at: F,
        workspace: &'a mut SearchWorkspace,
    ) -> &'a [usize]
    where
        F: FnMut(usize) -> Box3D,
    {
        self.search_refined_into_stack(query, box_at, &mut workspace.results, &mut workspace.stack);
        &workspace.results
    }

    /// Return `true` if at least one rounded f32 box intersects `query`.
    pub fn any(&self, query: Box3D) -> bool {
        self.visit(query, |_| ControlFlow::Break(())).is_break()
    }

    /// Return the number of items whose stored box overlaps `query`.
    ///
    /// Counts during the traversal, so nothing is collected — prefer it to
    /// `search(query).len()`, which allocates a `Vec` to throw away. Like
    /// `search`, this counts a conservative superset of the exact answer.
    pub fn count(&self, query: Box3D) -> usize {
        let mut stack = crate::traversal::ScratchStack::take();
        self.count_wide(Box3DF32::from_box3d_inward(query), &mut stack)
    }

    /// Return `true` if at least one caller-owned f64 box intersects `query`.
    pub fn search_exact_any<F>(&self, query: Box3D, box_at: F) -> bool
    where
        F: FnMut(usize) -> Box3D,
    {
        self.search_exact_each(query, box_at, |_| ControlFlow::Break(()))
            .is_break()
    }

    /// Return one rounded-box hit, if any.
    pub fn first(&self, query: Box3D) -> Option<usize> {
        match self.visit(query, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    /// Return one caller-owned f64 box intersecting `query`, if any.
    pub fn search_exact_first<F>(&self, query: Box3D, box_at: F) -> Option<usize>
    where
        F: FnMut(usize) -> Box3D,
    {
        match self.search_exact_each(query, box_at, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    /// Visit rounded-box hits without collecting a result `Vec`.
    pub fn visit<B, F>(&self, query: Box3D, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        self.visit_with_stack(query, &mut stack, visitor)
    }

    /// Visit exact range hits after checking rounded-box hits against f64 boxes.
    pub fn search_exact_each<B, BF, VF>(
        &self,
        query: Box3D,
        box_at: BF,
        visitor: VF,
    ) -> ControlFlow<B>
    where
        BF: FnMut(usize) -> Box3D,
        VF: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        self.visit_refined_with_stack(query, &mut stack, box_at, visitor)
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
                let q = Box3DF32::from_box3d_inward(query);
                // SAFETY: selected only after checking avx512f availability.
                unsafe { self.search_avx512::<IN_REGISTER>(q, out, &mut stack) };
                return;
            }
        }
        self.search_into_stack(query, out, &mut stack);
    }

    fn search_into_stack(&self, query: Box3D, out: &mut Vec<usize>, stack: &mut Vec<usize>) {
        let q = Box3DF32::from_box3d_inward(query);
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") {
                // SAFETY: selected only after checking avx512f availability.
                unsafe { self.search_avx512::<true>(q, out, stack) };
                return;
            }
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: selected only after checking avx2 availability.
                unsafe { self.search_avx2(q, out, stack) };
                return;
            }
        }
        self.search_wide(q, out, stack);
    }

    /// Force the AVX2 search path (doc-hidden; for benchmarks/tests).
    #[doc(hidden)]
    pub fn search_avx2_into(&self, query: Box3D, out: &mut Vec<usize>) {
        let q = Box3DF32::from_box3d_inward(query);
        let mut stack = Vec::new();
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: guarded by the avx2 feature check.
                unsafe { self.search_avx2(q, out, &mut stack) };
                return;
            }
        }
        self.search_wide(q, out, &mut stack);
    }

    fn search_refined_into_stack<F>(
        &self,
        query: Box3D,
        mut box_at: F,
        out: &mut Vec<usize>,
        stack: &mut Vec<usize>,
    ) where
        F: FnMut(usize) -> Box3D,
    {
        let q = Box3DF32::from_box3d_inward(query);
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") {
                // SAFETY: selected only after checking avx512f availability.
                unsafe { self.search_refined_avx512(q, query, &mut box_at, out, stack) };
                return;
            }
        }
        self.search_refined_wide(q, query, &mut box_at, out, stack);
    }

    /// AVX2/SSE path through `wide::f32x8` (8 boxes per step).
    fn search_wide(&self, q: Box3DF32, out: &mut Vec<usize>, stack: &mut Vec<usize>) {
        use wide::f32x8;

        out.clear();
        stack.clear();
        if self.num_items == 0 {
            return;
        }
        if q.contains(self.box_f32_at(self.min_xs.len() - 1)) {
            out.extend_from_slice(&self.indices[..self.num_items]);
            return;
        }
        let qmxx_v = f32x8::splat(q.max_x);
        let qmnx_v = f32x8::splat(q.min_x);
        let qmxy_v = f32x8::splat(q.max_y);
        let qmny_v = f32x8::splat(q.min_y);
        let qmxz_v = f32x8::splat(q.max_z);
        let qmnz_v = f32x8::splat(q.min_z);

        // One range check, not eight: `a[p..p + 8]` gives LLVM a length it can see,
        // and the array conversion below cannot fail because that length is exactly
        // eight. See `load4` in `index2d_soa.rs` for the measurement.
        let load8 = |a: &[f32], p: usize| -> f32x8 {
            let eight: [f32; 8] = a[p..p + 8].try_into().unwrap();
            f32x8::from(eight)
        };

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
                let mut pos = node_index;
                while pos + 8 <= end {
                    let mnx = load8(&self.min_xs, pos);
                    let mxx = load8(&self.max_xs, pos);
                    let mny = load8(&self.min_ys, pos);
                    let mxy = load8(&self.max_ys, pos);
                    let mnz = load8(&self.min_zs, pos);
                    let mxz = load8(&self.max_zs, pos);
                    let mask = mnx.simd_le(qmxx_v)
                        & mxx.simd_ge(qmnx_v)
                        & mny.simd_le(qmxy_v)
                        & mxy.simd_ge(qmny_v)
                        & mnz.simd_le(qmxz_v)
                        & mxz.simd_ge(qmnz_v);
                    let bits = mask.to_bitmask();
                    if bits != 0 {
                        let cbits = if is_leaf {
                            0
                        } else {
                            (mnx.simd_ge(qmnx_v)
                                & mxx.simd_le(qmxx_v)
                                & mny.simd_ge(qmny_v)
                                & mxy.simd_le(qmxy_v)
                                & mnz.simd_ge(qmnz_v)
                                & mxz.simd_le(qmxz_v))
                            .to_bitmask()
                        };
                        for k in 0..8 {
                            if bits & (1 << k) != 0 {
                                let p = pos + k;
                                if is_leaf {
                                    out.push(self.indices[p]);
                                } else {
                                    stack.push(self.indices[p]);
                                    stack.push(encode_level(child_level, cbits & (1 << k) != 0));
                                }
                            }
                        }
                    }
                    pos += 8;
                }

                while pos < end {
                    if self.scalar_hit(pos, q) {
                        if is_leaf {
                            out.push(self.indices[pos]);
                        } else {
                            stack.push(self.indices[pos]);
                            stack.push(encode_level(child_level, self.q_contains_node(q, pos)));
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

    /// Count the items whose stored box overlaps `q` without collecting them,
    /// the f32 twin of the `f64` `count_simd_impl`: the root or any subtree the
    /// query covers adds its leaf range's length, a leaf node adds the popcount
    /// of its overlap mask; only the internal children a query edge cuts are
    /// pushed. Portable `f32x8` lanes: a count has no leaf output to
    /// compress, so the intrinsic tiers would buy nothing here.
    fn count_wide(&self, q: Box3DF32, stack: &mut Vec<usize>) -> usize {
        use wide::f32x8;

        stack.clear();
        if self.num_items == 0 {
            return 0;
        }
        if q.contains(self.box_f32_at(self.min_xs.len() - 1)) {
            return self.num_items;
        }
        let qmxx_v = f32x8::splat(q.max_x);
        let qmnx_v = f32x8::splat(q.min_x);
        let qmxy_v = f32x8::splat(q.max_y);
        let qmny_v = f32x8::splat(q.min_y);
        let qmxz_v = f32x8::splat(q.max_z);
        let qmnz_v = f32x8::splat(q.min_z);
        let load8 = |a: &[f32], p: usize| -> f32x8 {
            let eight: [f32; 8] = a[p..p + 8].try_into().unwrap();
            f32x8::from(eight)
        };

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
            } else {
                let mut pos = node_index;
                while pos + 8 <= end {
                    let mnx = load8(&self.min_xs, pos);
                    let mxx = load8(&self.max_xs, pos);
                    let mny = load8(&self.min_ys, pos);
                    let mxy = load8(&self.max_ys, pos);
                    let mnz = load8(&self.min_zs, pos);
                    let mxz = load8(&self.max_zs, pos);
                    let bits = (mnx.simd_le(qmxx_v)
                        & mxx.simd_ge(qmnx_v)
                        & mny.simd_le(qmxy_v)
                        & mxy.simd_ge(qmny_v)
                        & mnz.simd_le(qmxz_v)
                        & mxz.simd_ge(qmnz_v))
                    .to_bitmask();
                    if is_leaf {
                        total += bits.count_ones() as usize;
                    } else if bits != 0 {
                        let cbits = (mnx.simd_ge(qmnx_v)
                            & mxx.simd_le(qmxx_v)
                            & mny.simd_ge(qmny_v)
                            & mxy.simd_le(qmxy_v)
                            & mnz.simd_ge(qmnz_v)
                            & mxz.simd_le(qmxz_v))
                        .to_bitmask();
                        let mut rest = bits;
                        while rest != 0 {
                            let k = rest.trailing_zeros();
                            rest &= rest - 1;
                            stack.push(self.indices[pos + k as usize]);
                            stack.push(encode_level(level - 1, cbits & (1 << k) != 0));
                        }
                    }
                    pos += 8;
                }
                while pos < end {
                    if self.scalar_hit(pos, q) {
                        if is_leaf {
                            total += 1;
                        } else {
                            stack.push(self.indices[pos]);
                            stack.push(encode_level(level - 1, self.q_contains_node(q, pos)));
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
                return total;
            }
        }
    }

    fn search_refined_wide<F>(
        &self,
        q: Box3DF32,
        query: Box3D,
        box_at: &mut F,
        out: &mut Vec<usize>,
        stack: &mut Vec<usize>,
    ) where
        F: FnMut(usize) -> Box3D,
    {
        use wide::f32x8;

        out.clear();
        stack.clear();
        if self.num_items == 0 {
            return;
        }
        let qmxx_v = f32x8::splat(q.max_x);
        let qmnx_v = f32x8::splat(q.min_x);
        let qmxy_v = f32x8::splat(q.max_y);
        let qmny_v = f32x8::splat(q.min_y);
        let qmxz_v = f32x8::splat(q.max_z);
        let qmnz_v = f32x8::splat(q.min_z);

        // One range check, not eight: `a[p..p + 8]` gives LLVM a length it can see,
        // and the array conversion below cannot fail because that length is exactly
        // eight. See `load4` in `index2d_soa.rs` for the measurement.
        let load8 = |a: &[f32], p: usize| -> f32x8 {
            let eight: [f32; 8] = a[p..p + 8].try_into().unwrap();
            f32x8::from(eight)
        };

        let mut node_index = self.min_xs.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;

            let mut pos = node_index;
            while pos + 8 <= end {
                let mask = load8(&self.min_xs, pos).simd_le(qmxx_v)
                    & load8(&self.max_xs, pos).simd_ge(qmnx_v)
                    & load8(&self.min_ys, pos).simd_le(qmxy_v)
                    & load8(&self.max_ys, pos).simd_ge(qmny_v)
                    & load8(&self.min_zs, pos).simd_le(qmxz_v)
                    & load8(&self.max_zs, pos).simd_ge(qmnz_v);
                let bits = mask.to_bitmask();
                if bits != 0 {
                    for k in 0..8 {
                        if bits & (1 << k) != 0 {
                            self.emit_refined(pos + k, level, is_leaf, query, box_at, out, stack);
                        }
                    }
                }
                pos += 8;
            }

            while pos < end {
                if self.scalar_hit(pos, q) {
                    self.emit_refined(pos, level, is_leaf, query, box_at, out, stack);
                }
                pos += 1;
            }

            if stack.len() > 1 {
                level = stack.pop().unwrap();
                node_index = stack.pop().unwrap();
            } else {
                return;
            }
        }
    }

    /// AVX2 path: 8 boxes per step; leaf results via the AVX2 left-pack (per
    /// 4-lane half of the 8-bit mask), since AVX2 lacks `VPCOMPRESSQ`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn search_avx2(&self, q: Box3DF32, out: &mut Vec<usize>, stack: &mut Vec<usize>) {
        use std::arch::x86_64::*;

        out.clear();
        stack.clear();
        if self.num_items == 0 {
            return;
        }
        if q.contains(self.box_f32_at(self.min_xs.len() - 1)) {
            out.extend_from_slice(&self.indices[..self.num_items]);
            return;
        }
        let qmxx_v = _mm256_set1_ps(q.max_x);
        let qmnx_v = _mm256_set1_ps(q.min_x);
        let qmxy_v = _mm256_set1_ps(q.max_y);
        let qmny_v = _mm256_set1_ps(q.min_y);
        let qmxz_v = _mm256_set1_ps(q.max_z);
        let qmnz_v = _mm256_set1_ps(q.min_z);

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
                    out.reserve(end - node_index + 8);
                }
                let mut pos = node_index;
                while pos + 8 <= end {
                    // SAFETY: `pos + 8 <= end`, and `end` is bounded by the array length.
                    let (mnx, mxx, mny, mxy, mnz, mxz) = unsafe {
                        (
                            _mm256_loadu_ps(self.min_xs.as_ptr().add(pos)),
                            _mm256_loadu_ps(self.max_xs.as_ptr().add(pos)),
                            _mm256_loadu_ps(self.min_ys.as_ptr().add(pos)),
                            _mm256_loadu_ps(self.max_ys.as_ptr().add(pos)),
                            _mm256_loadu_ps(self.min_zs.as_ptr().add(pos)),
                            _mm256_loadu_ps(self.max_zs.as_ptr().add(pos)),
                        )
                    };
                    let overlap = _mm256_and_ps(
                        _mm256_and_ps(
                            _mm256_and_ps(
                                _mm256_cmp_ps::<_CMP_LE_OQ>(mnx, qmxx_v),
                                _mm256_cmp_ps::<_CMP_GE_OQ>(mxx, qmnx_v),
                            ),
                            _mm256_and_ps(
                                _mm256_cmp_ps::<_CMP_LE_OQ>(mny, qmxy_v),
                                _mm256_cmp_ps::<_CMP_GE_OQ>(mxy, qmny_v),
                            ),
                        ),
                        _mm256_and_ps(
                            _mm256_cmp_ps::<_CMP_LE_OQ>(mnz, qmxz_v),
                            _mm256_cmp_ps::<_CMP_GE_OQ>(mxz, qmnz_v),
                        ),
                    );
                    let mut bits = _mm256_movemask_ps(overlap) as usize;
                    if is_leaf {
                        if bits != 0 {
                            // SAFETY: `pos + 8 <= end <= indices.len()`; `out`
                            // reserved `end - node_index + 8` slack.
                            unsafe {
                                let lo = leftpack4(
                                    self.indices.as_ptr().add(pos),
                                    bits as u32,
                                    out.as_mut_ptr().add(out.len()),
                                );
                                out.set_len(out.len() + lo);
                                let hi = leftpack4(
                                    self.indices.as_ptr().add(pos + 4),
                                    (bits >> 4) as u32,
                                    out.as_mut_ptr().add(out.len()),
                                );
                                out.set_len(out.len() + hi);
                            }
                        }
                    } else {
                        let contains = _mm256_and_ps(
                            _mm256_and_ps(
                                _mm256_and_ps(
                                    _mm256_cmp_ps::<_CMP_GE_OQ>(mnx, qmnx_v),
                                    _mm256_cmp_ps::<_CMP_LE_OQ>(mxx, qmxx_v),
                                ),
                                _mm256_and_ps(
                                    _mm256_cmp_ps::<_CMP_GE_OQ>(mny, qmny_v),
                                    _mm256_cmp_ps::<_CMP_LE_OQ>(mxy, qmxy_v),
                                ),
                            ),
                            _mm256_and_ps(
                                _mm256_cmp_ps::<_CMP_GE_OQ>(mnz, qmnz_v),
                                _mm256_cmp_ps::<_CMP_LE_OQ>(mxz, qmxz_v),
                            ),
                        );
                        let cbits = _mm256_movemask_ps(contains) as usize;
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
                    if self.scalar_hit(pos, q) {
                        if is_leaf {
                            out.push(self.indices[pos]);
                        } else {
                            stack.push(self.indices[pos]);
                            stack.push(encode_level(child_level, self.q_contains_node(q, pos)));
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

    /// AVX-512 path: 16 boxes per step (a full `node_size = 16` node at once).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn search_avx512<const IN_REGISTER: bool>(
        &self,
        q: Box3DF32,
        out: &mut Vec<usize>,
        stack: &mut Vec<usize>,
    ) {
        use std::arch::x86_64::*;

        out.clear();
        stack.clear();
        if self.num_items == 0 {
            return;
        }
        if q.contains(self.box_f32_at(self.min_xs.len() - 1)) {
            out.extend_from_slice(&self.indices[..self.num_items]);
            return;
        }
        let qmxx_v = _mm512_set1_ps(q.max_x);
        let qmnx_v = _mm512_set1_ps(q.min_x);
        let qmxy_v = _mm512_set1_ps(q.max_y);
        let qmny_v = _mm512_set1_ps(q.min_y);
        let qmxz_v = _mm512_set1_ps(q.max_z);
        let qmnz_v = _mm512_set1_ps(q.min_z);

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
                // compress-store below writes through a stable base pointer.
                if is_leaf {
                    out.reserve(end - node_index);
                }
                let mut pos = node_index;
                while pos + 16 <= end {
                    // SAFETY: `pos + 16 <= end`, and `end` is bounded by the array length.
                    let (mnx, mxx, mny, mxy, mnz, mxz) = unsafe {
                        (
                            _mm512_loadu_ps(self.min_xs.as_ptr().add(pos)),
                            _mm512_loadu_ps(self.max_xs.as_ptr().add(pos)),
                            _mm512_loadu_ps(self.min_ys.as_ptr().add(pos)),
                            _mm512_loadu_ps(self.max_ys.as_ptr().add(pos)),
                            _mm512_loadu_ps(self.min_zs.as_ptr().add(pos)),
                            _mm512_loadu_ps(self.max_zs.as_ptr().add(pos)),
                        )
                    };
                    let mut bits: u16 = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(mnx, qmxx_v)
                        & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mxx, qmnx_v)
                        & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(mny, qmxy_v)
                        & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mxy, qmny_v)
                        & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(mnz, qmxz_v)
                        & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mxz, qmnz_v);
                    if is_leaf {
                        // VPCOMPRESSQ over both 8-lane halves of the u16 mask
                        // (indices are u64), guarded so an empty chunk pays
                        // nothing. Capacity reserved above.
                        if bits != 0 {
                            debug_assert!(out.capacity() - out.len() >= 16);
                            // SAFETY: `pos + 16 <= end <= indices.len()`. `out` got
                            // `end - node_index` slack at the node's start and has
                            // used at most `pos - node_index` of it before the low
                            // half, eight more before the high half, so both
                            // eight-lane stores stay in bounds.
                            unsafe {
                                let base = out.as_mut_ptr();
                                let mut len = out.len();
                                let src = self.indices.as_ptr().add(pos);
                                len += compress8::<IN_REGISTER>(src, bits as u8, base.add(len));
                                len += compress8::<IN_REGISTER>(
                                    src.add(8),
                                    (bits >> 8) as u8,
                                    base.add(len),
                                );
                                out.set_len(len);
                            }
                        }
                    } else {
                        // query contains child: qmin <= cmin && cmax <= qmax on all axes.
                        let cbits: u16 = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mnx, qmnx_v)
                            & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(mxx, qmxx_v)
                            & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mny, qmny_v)
                            & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(mxy, qmxy_v)
                            & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mnz, qmnz_v)
                            & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(mxz, qmxz_v);
                        while bits != 0 {
                            let k = bits.trailing_zeros() as usize;
                            stack.push(self.indices[pos + k]);
                            stack.push(encode_level(child_level, cbits & (1 << k) != 0));
                            bits &= bits - 1;
                        }
                    }
                    pos += 16;
                }

                while pos < end {
                    if self.scalar_hit(pos, q) {
                        if is_leaf {
                            out.push(self.indices[pos]);
                        } else {
                            stack.push(self.indices[pos]);
                            stack.push(encode_level(child_level, self.q_contains_node(q, pos)));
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
    unsafe fn search_refined_avx512<F>(
        &self,
        q: Box3DF32,
        query: Box3D,
        box_at: &mut F,
        out: &mut Vec<usize>,
        stack: &mut Vec<usize>,
    ) where
        F: FnMut(usize) -> Box3D,
    {
        use std::arch::x86_64::*;

        out.clear();
        stack.clear();
        if self.num_items == 0 {
            return;
        }
        let qmxx_v = _mm512_set1_ps(q.max_x);
        let qmnx_v = _mm512_set1_ps(q.min_x);
        let qmxy_v = _mm512_set1_ps(q.max_y);
        let qmny_v = _mm512_set1_ps(q.min_y);
        let qmxz_v = _mm512_set1_ps(q.max_z);
        let qmnz_v = _mm512_set1_ps(q.min_z);

        let mut node_index = self.min_xs.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;

            let mut pos = node_index;
            while pos + 16 <= end {
                // SAFETY: `pos + 16 <= end`, and `end` is bounded by the array length.
                let bits: u16 = unsafe {
                    let mnx = _mm512_loadu_ps(self.min_xs.as_ptr().add(pos));
                    let mxx = _mm512_loadu_ps(self.max_xs.as_ptr().add(pos));
                    let mny = _mm512_loadu_ps(self.min_ys.as_ptr().add(pos));
                    let mxy = _mm512_loadu_ps(self.max_ys.as_ptr().add(pos));
                    let mnz = _mm512_loadu_ps(self.min_zs.as_ptr().add(pos));
                    let mxz = _mm512_loadu_ps(self.max_zs.as_ptr().add(pos));
                    _mm512_cmp_ps_mask::<_CMP_LE_OQ>(mnx, qmxx_v)
                        & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mxx, qmnx_v)
                        & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(mny, qmxy_v)
                        & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mxy, qmny_v)
                        & _mm512_cmp_ps_mask::<_CMP_LE_OQ>(mnz, qmxz_v)
                        & _mm512_cmp_ps_mask::<_CMP_GE_OQ>(mxz, qmnz_v)
                };
                let mut bits = bits;
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    self.emit_refined(pos + k, level, is_leaf, query, box_at, out, stack);
                    bits &= bits - 1;
                }
                pos += 16;
            }

            while pos < end {
                if self.scalar_hit(pos, q) {
                    self.emit_refined(pos, level, is_leaf, query, box_at, out, stack);
                }
                pos += 1;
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
    fn scalar_hit(&self, pos: usize, q: Box3DF32) -> bool {
        (self.min_xs[pos] <= q.max_x)
            & (self.max_xs[pos] >= q.min_x)
            & (self.min_ys[pos] <= q.max_y)
            & (self.max_ys[pos] >= q.min_y)
            & (self.min_zs[pos] <= q.max_z)
            & (self.max_zs[pos] >= q.min_z)
    }

    #[inline]
    fn box_f32_at(&self, pos: usize) -> Box3DF32 {
        Box3DF32::from_soa(
            &self.min_xs,
            &self.min_ys,
            &self.min_zs,
            &self.max_xs,
            &self.max_ys,
            &self.max_zs,
            pos,
        )
    }

    /// Decode the stored box, widened to `f64`.
    #[inline]
    fn box_at(&self, pos: usize) -> Box3D {
        self.box_f32_at(pos).widen()
    }

    /// True when the rounded query `q` fully contains the stored box at `pos`.
    #[inline]
    fn q_contains_node(&self, q: Box3DF32, pos: usize) -> bool {
        q.contains(self.box_f32_at(pos))
    }

    /// Append every leaf index under the entry at `node_index` (a node at `level`)
    /// without per-item overlap tests, used on the conservative path when the query
    /// fully contains the node.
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

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn emit_refined<F>(
        &self,
        pos: usize,
        level: usize,
        is_leaf: bool,
        query: Box3D,
        box_at: &mut F,
        out: &mut Vec<usize>,
        stack: &mut Vec<usize>,
    ) where
        F: FnMut(usize) -> Box3D,
    {
        let index = self.indices[pos];
        if is_leaf {
            let stored = self.box_f32_at(pos);
            if stored.overlaps_exact_or_refined(query, || box_at(index)) {
                out.push(index);
            }
        } else {
            stack.push(index);
            stack.push(level - 1);
        }
    }

    fn visit_with_stack<B, F>(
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
        let q = Box3DF32::from_box3d_inward(query);
        let mut node_index = self.min_xs.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;
            for pos in node_index..end {
                if !self.scalar_hit(pos, q) {
                    continue;
                }
                let index = self.indices[pos];
                if is_leaf {
                    visitor(index)?;
                } else {
                    stack.push(index);
                    stack.push(level - 1);
                }
            }

            if stack.len() > 1 {
                level = stack.pop().unwrap();
                node_index = stack.pop().unwrap();
            } else {
                return ControlFlow::Continue(());
            }
        }
    }

    fn visit_refined_with_stack<B, BF, VF>(
        &self,
        query: Box3D,
        stack: &mut Vec<usize>,
        mut box_at: BF,
        mut visitor: VF,
    ) -> ControlFlow<B>
    where
        BF: FnMut(usize) -> Box3D,
        VF: FnMut(usize) -> ControlFlow<B>,
    {
        stack.clear();
        if self.num_items == 0 {
            return ControlFlow::Continue(());
        }
        let q = Box3DF32::from_box3d_inward(query);
        let mut node_index = self.min_xs.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;
            for pos in node_index..end {
                if !self.scalar_hit(pos, q) {
                    continue;
                }
                let index = self.indices[pos];
                if is_leaf {
                    let stored = self.box_f32_at(pos);
                    if stored.overlaps_exact_or_refined(query, || box_at(index)) {
                        visitor(index)?;
                    }
                } else {
                    stack.push(index);
                    stack.push(level - 1);
                }
            }

            if stack.len() > 1 {
                level = stack.pop().unwrap();
                node_index = stack.pop().unwrap();
            } else {
                return ControlFlow::Continue(());
            }
        }
    }
}

#[inline]
fn axis_distance(point: f64, min: f64, max: f64) -> f64 {
    if point < min {
        min - point
    } else if point > max {
        point - max
    } else {
        0.0
    }
}

/// Zero-copy read-only view over bytes produced by [`SimdIndex3DF32::to_bytes`].
///
/// Rounded range search may include extra near-boundary hits. Use
/// `search_exact` for exact range hits when the original f64 boxes are
/// available.
#[cfg(feature = "simd")]
#[derive(Clone)]
pub struct SimdIndex3DF32View<'a> {
    node_size: usize,
    num_items: usize,
    num_nodes: usize,
    level_count: usize,
    /// Derived at load (not stored), so owned rather than borrowed.
    level_bounds: Vec<usize>,
    entries: &'a [u8],
    indices: &'a [u8],
    aggregates: Option<crate::aggregates::AggregatesView<'a>>,
}

#[cfg(feature = "simd")]
impl<'a> SimdIndex3DF32View<'a> {
    /// Up to `max_results` items overlapping `region`, in nondecreasing `key`
    /// order.
    ///
    /// See [`Index3D::search_ordered`](crate::Index3D::search_ordered) for the
    /// admissible-lower-bound contract the `key` must satisfy and for when to
    /// prefer this over [`search_region`](Self::search_region);
    /// [`view_depth_3d`](crate::view_depth_3d) is the ready-made key for
    /// front-to-back order.
    ///
    /// Boxes are the stored `f32` widened back to `f64`. They were rounded
    /// outward, so a widened box can only be larger — which keeps the key an
    /// admissible lower bound and makes the result the same conservative
    /// superset the other queries here return.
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
    /// Items overlapping the region `region` — any [`Overlaps3D`] shape, such as
    /// [`Frustum3D`](crate::Frustum3D) or a [`Box3D`].
    ///
    /// Boxes are tested after widening the stored `f32` back to `f64`; since they were
    /// rounded outward, the result is the same conservative superset the other
    /// queries here return.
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

    /// Return every item whose rounded `f32` bounding box lies within
    /// `max_distance` (inclusive, Euclidean) of `query`, in unsorted DFS order.
    ///
    /// Because stored boxes are rounded outward to `f32`, this returns a
    /// conservative superset of the exact `f64` answer. Use
    /// [`search_within_into`](Self::search_within_into) or
    /// [`search_within_each`](Self::search_within_each) to avoid allocating a
    /// `Vec` per call.
    pub fn search_within(&self, query: Box3D, max_distance: f64) -> Vec<usize> {
        let mut out = Vec::new();
        self.search_within_into(query, max_distance, &mut out);
        out
    }

    /// [`search_within`](Self::search_within) into a reused buffer (cleared
    /// first).
    pub fn search_within_into(&self, query: Box3D, max_distance: f64, out: &mut Vec<usize>) {
        out.clear();
        let mut stack = crate::traversal::ScratchStack::take();
        crate::join::collect_within_switched(
            self,
            query,
            max_distance,
            crate::join::DistanceTest::new(max_distance),
            &mut stack,
            |index| out.push(index),
        );
    }

    /// Visit every item within `max_distance` of `query` without collecting a
    /// result `Vec`. Return [`ControlFlow::Break`] for early exit.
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
        crate::join::within_core(
            self,
            query,
            crate::join::DistanceTest::new(max_distance),
            &mut stack,
            visitor,
        )
    }

    /// Return `true` when at least one item lies within `max_distance` of
    /// `query`.
    pub fn search_within_any(&self, query: Box3D, max_distance: f64) -> bool {
        crate::join::any_within_core(self, query, crate::join::DistanceTest::new(max_distance))
    }

    /// Count the items within `max_distance` of `query` without collecting
    /// them.
    pub fn count_within(&self, query: Box3D, max_distance: f64) -> usize {
        let mut count = 0usize;
        let mut stack = crate::traversal::ScratchStack::take();
        crate::join::collect_within_switched(
            self,
            query,
            max_distance,
            crate::join::DistanceTest::new(max_distance),
            &mut stack,
            |_| count += 1,
        );
        count
    }

    /// Bracket and estimate how many items `query` would hit, from node boxes
    /// alone.
    ///
    /// Nodes the window contains count whole, nodes it misses are dropped, and
    /// nodes it cuts are expanded while their level is above `stop_level` and
    /// scored by the fraction of their box inside the window once it is not.
    /// `stop_level = 0` examines leaf boxes (`lower == upper == count(query)`);
    /// `stop_level = 1` never touches leaves.
    pub fn estimate_count(&self, query: Box3D, stop_level: usize) -> crate::Estimate {
        crate::estimate::estimate_core(
            self,
            stop_level,
            |b| b.overlaps(query),
            |b| query.contains_box(b),
            |b| crate::estimate::box_fraction_3d(b, query),
        )
    }

    /// Fold node aggregates over `query` (exact over the stored outward-rounded
    /// `f32` boxes). Returns `None` if this index was built without aggregates.
    pub fn aggregate(&self, query: Box3D) -> Option<crate::Aggregate> {
        let agg = self.aggregates.as_ref()?;
        Some(crate::aggregates::aggregate_region_core(
            self,
            agg,
            |node| node.overlaps(query),
            |node| query.contains(node),
        ))
    }

    /// Fold node aggregates over an arbitrary [`Overlaps3D`](crate::Overlaps3D)
    /// region. Subtrees accepted by `contains_box` fold in O(1); returns `None`
    /// if this index was built without aggregates.
    pub fn aggregate_region<Q: Overlaps3D>(&self, region: Q) -> Option<crate::Aggregate> {
        let agg = self.aggregates.as_ref()?;
        Some(crate::aggregates::aggregate_region_core(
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
        D: FnMut(Box3D, crate::Aggregate) -> crate::NodeDecision,
        F: FnMut(usize, bool) -> ControlFlow<B>,
    {
        let agg = self.aggregates.as_ref()?;
        Some(crate::aggregates::search_with_aggregates_each_core(
            self, agg, decide, visitor,
        ))
    }
    /// Per-node aggregate summaries attached to this view, if present in the
    /// serialized bytes.
    pub fn aggregates(&self) -> Option<&crate::AggregatesView<'a>> {
        self.aggregates.as_ref()
    }

    /// Borrow a zero-copy view over f32-format 3D `PSINDEX` bytes.
    /// Any payload section is ignored: this view carries boxes only.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, LoadError> {
        let (parsed, _payload) = parse_index(bytes, 3, 4)?;
        let aggregates =
            crate::persistence::parse_aggregates(bytes, parsed.num_nodes, parsed.num_items)?;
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

    /// Number of indexed items.
    pub fn num_items(&self) -> usize {
        self.num_items
    }

    /// Whether the index has no items.
    pub fn is_empty(&self) -> bool {
        self.num_items == 0
    }

    /// Packed node size.
    pub fn node_size(&self) -> usize {
        self.node_size
    }

    /// Total extent of indexed items, or `None` for an empty view.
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
        self.box_f32_at(pos).widen()
    }

    #[inline]
    fn box_f32_at(&self, pos: usize) -> Box3DF32 {
        Box3DF32::read_tree(self.entries, pos)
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
    /// (a node at `level`), used when the rounded query fully contains that node.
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

    /// Candidate item indices whose stored box intersects `query`.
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

    /// Candidate search with a reusable result buffer.
    pub fn search_into(&self, query: Box3D, out: &mut Vec<usize>) {
        let mut stack = crate::traversal::ScratchStack::take();
        out.clear();
        let _: ControlFlow<()> = self.try_visit(query, &mut stack, |index| {
            out.push(index);
            ControlFlow::Continue(())
        });
    }

    /// Candidate search with reusable result and traversal buffers.
    pub fn search_with<'b>(&self, query: Box3D, workspace: &'b mut SearchWorkspace) -> &'b [usize] {
        workspace.results.clear();
        let results = &mut workspace.results;
        let _: ControlFlow<()> = self.try_visit(query, &mut workspace.stack, |index| {
            results.push(index);
            ControlFlow::Continue(())
        });
        &workspace.results
    }

    /// Exact item indices whose caller-owned f64 box intersects `query`.
    ///
    /// Best suited for compact indexes when exact range queries return few hits.
    pub fn search_exact<F>(&self, query: Box3D, box_at: F) -> Vec<usize>
    where
        F: FnMut(usize) -> Box3D,
    {
        let mut out = Vec::new();
        self.search_exact_into(query, box_at, &mut out);
        out
    }

    /// Exact search with a reusable result buffer.
    pub fn search_exact_into<F>(&self, query: Box3D, box_at: F, out: &mut Vec<usize>)
    where
        F: FnMut(usize) -> Box3D,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        out.clear();
        let _: ControlFlow<()> = self.try_visit_refined(query, &mut stack, box_at, |index| {
            out.push(index);
            ControlFlow::Continue(())
        });
    }

    /// Exact search with reusable result and traversal buffers.
    pub fn search_exact_with<'b, F>(
        &self,
        query: Box3D,
        box_at: F,
        workspace: &'b mut SearchWorkspace,
    ) -> &'b [usize]
    where
        F: FnMut(usize) -> Box3D,
    {
        workspace.results.clear();
        let results = &mut workspace.results;
        let _: ControlFlow<()> =
            self.try_visit_refined(query, &mut workspace.stack, box_at, |index| {
                results.push(index);
                ControlFlow::Continue(())
            });
        &workspace.results
    }

    /// Return `true` if at least one rounded f32 box intersects `query`.
    pub fn any(&self, query: Box3D) -> bool {
        self.visit(query, |_| ControlFlow::Break(())).is_break()
    }

    /// Return the number of items whose stored box overlaps `query`.
    ///
    /// Counts during the traversal, so nothing is collected — prefer it to
    /// `search(query).len()`, which allocates a `Vec` to throw away. Like
    /// `search`, this counts a conservative superset of the exact answer.
    pub fn count(&self, query: Box3D) -> usize {
        let mut stack = crate::traversal::ScratchStack::take();
        self.count_hits(query, &mut stack)
    }

    /// Return `true` if at least one caller-owned f64 box intersects `query`.
    pub fn search_exact_any<F>(&self, query: Box3D, box_at: F) -> bool
    where
        F: FnMut(usize) -> Box3D,
    {
        self.search_exact_each(query, box_at, |_| ControlFlow::Break(()))
            .is_break()
    }

    /// Return one rounded-box hit, if any.
    pub fn first(&self, query: Box3D) -> Option<usize> {
        match self.visit(query, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    /// Return one caller-owned f64 box intersecting `query`, if any.
    pub fn search_exact_first<F>(&self, query: Box3D, box_at: F) -> Option<usize>
    where
        F: FnMut(usize) -> Box3D,
    {
        match self.search_exact_each(query, box_at, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    /// Visit rounded-box hits without collecting a result `Vec`.
    pub fn visit<B, F>(&self, query: Box3D, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        self.try_visit(query, &mut stack, visitor)
    }

    /// Visit exact range hits after checking rounded-box hits against f64 boxes.
    pub fn search_exact_each<B, BF, VF>(
        &self,
        query: Box3D,
        box_at: BF,
        visitor: VF,
    ) -> ControlFlow<B>
    where
        BF: FnMut(usize) -> Box3D,
        VF: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        self.try_visit_refined(query, &mut stack, box_at, visitor)
    }

    /// Count the items whose stored box overlaps `query` without visiting
    /// them: [`try_visit`](Self::try_visit)'s descent, except that a covered
    /// root or subtree adds its leaf range's length and a leaf node adds its
    /// hits, so nothing is called per item.
    fn count_hits(&self, query: Box3D, stack: &mut Vec<usize>) -> usize {
        stack.clear();
        if self.num_items == 0 {
            return 0;
        }
        let query = Box3DF32::from_box3d_inward(query);
        if query.contains(self.box_f32_at(self.num_nodes - 1)) {
            return self.num_items;
        }
        let mut total = 0usize;
        let mut node_index = self.num_nodes - 1;
        let mut level = self.level_count - 1;
        let mut contained = false;
        loop {
            let end = (node_index + self.node_size).min(self.level_bound_unchecked(level));
            if contained {
                let (start, end) = self.contained_leaf_range(node_index, end, level);
                total += end - start;
            } else if node_index < self.num_items {
                for pos in node_index..end {
                    total += usize::from(self.box_f32_at(pos).overlaps_branchless(query));
                }
            } else {
                for pos in node_index..end {
                    let stored = self.box_f32_at(pos);
                    if stored.overlaps(query) {
                        stack.push(self.index_at(pos));
                        stack.push(encode_level(level - 1, query.contains(stored)));
                    }
                }
            }

            if stack.len() > 1 {
                let encoded = stack.pop().unwrap();
                level = encoded & LEVEL_MASK;
                contained = (encoded & CONTAINED_FLAG) != 0;
                node_index = stack.pop().unwrap();
            } else {
                return total;
            }
        }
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
        let query = Box3DF32::from_box3d_inward(query);
        if query.contains(self.box_f32_at(self.num_nodes - 1)) {
            for pos in 0..self.num_items {
                visitor(self.index_at(pos))?;
            }
            return ControlFlow::Continue(());
        }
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
                for pos in node_index..end {
                    let stored = self.box_f32_at(pos);
                    if !stored.overlaps(query) {
                        continue;
                    }
                    let index = self.index_at(pos);
                    if is_leaf {
                        visitor(index)?;
                    } else {
                        stack.push(index);
                        stack.push(encode_level(child_level, query.contains(stored)));
                    }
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

    fn try_visit_refined<B, BF, VF>(
        &self,
        query: Box3D,
        stack: &mut Vec<usize>,
        mut box_at: BF,
        mut visitor: VF,
    ) -> ControlFlow<B>
    where
        BF: FnMut(usize) -> Box3D,
        VF: FnMut(usize) -> ControlFlow<B>,
    {
        stack.clear();
        if self.num_items == 0 {
            return ControlFlow::Continue(());
        }
        let rounded_query = Box3DF32::from_box3d_inward(query);
        let mut node_index = self.num_nodes - 1;
        let mut level = self.level_count - 1;
        loop {
            let end = (node_index + self.node_size).min(self.level_bound_unchecked(level));
            let is_leaf = node_index < self.num_items;
            for pos in node_index..end {
                let stored = self.box_f32_at(pos);
                if !stored.overlaps(rounded_query) {
                    continue;
                }
                let index = self.index_at(pos);
                if is_leaf {
                    if stored.overlaps_exact_or_refined(query, || box_at(index)) {
                        visitor(index)?;
                    }
                } else {
                    stack.push(index);
                    stack.push(level - 1);
                }
            }

            if stack.len() > 1 {
                level = stack.pop().unwrap();
                node_index = stack.pop().unwrap();
            } else {
                return ControlFlow::Continue(());
            }
        }
    }

    #[inline]
    fn distance_squared_to(&self, pos: usize, point: Point3D) -> f64 {
        let b = self.box_at(pos);
        let dx = axis_distance(point.x, b.min_x, b.max_x);
        let dy = axis_distance(point.y, b.min_y, b.max_y);
        let dz = axis_distance(point.z, b.min_z, b.max_z);
        dx * dx + dy * dy + dz * dz
    }

    /// Up to `max_results` item indices nearest to `point` by rounded f32 boxes.
    pub fn neighbors(&self, point: Point3D, max_results: usize) -> Vec<usize> {
        crate::neighbors::point_neighbors(self, point, max_results)
    }

    /// Up to `max_results` rounded-box nearest items within `max_distance`.
    pub fn neighbors_within(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
    ) -> Vec<usize> {
        crate::neighbors::point_neighbors_within(self, point, max_results, max_distance)
    }

    /// Rounded-box nearest-neighbor search with a reusable result buffer.
    pub fn neighbors_into(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        results: &mut Vec<usize>,
    ) {
        crate::neighbors::point_neighbors_into(self, point, max_results, max_distance, results);
    }

    /// Rounded-box nearest-neighbor search with reusable result and queue buffers.
    pub fn neighbors_with<'b>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        workspace: &'b mut NeighborWorkspace,
    ) -> &'b [usize] {
        crate::neighbors::point_neighbors_with(self, point, max_results, max_distance, workspace)
    }

    /// Exact nearest neighbors over caller-owned f64 boxes.
    ///
    /// The f32 tree is used as a lower-bound traversal index. `box_at` must
    /// return the original box for the item index passed to it. Prefer f64
    /// indexes for fastest exact KNN.
    pub fn neighbors_exact<F>(&self, point: Point3D, max_results: usize, box_at: F) -> Vec<usize>
    where
        F: FnMut(usize) -> Box3D,
    {
        crate::neighbors::point_neighbors_exact(self, point, max_results, box_at)
    }

    /// Exact nearest neighbors within `max_distance` over caller-owned f64 boxes.
    pub fn neighbors_exact_within<F>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        box_at: F,
    ) -> Vec<usize>
    where
        F: FnMut(usize) -> Box3D,
    {
        crate::neighbors::point_neighbors_exact_within(
            self,
            point,
            max_results,
            max_distance,
            box_at,
        )
    }

    /// Exact nearest-neighbor search with a reusable result buffer.
    pub fn neighbors_exact_into<F>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        box_at: F,
        results: &mut Vec<usize>,
    ) where
        F: FnMut(usize) -> Box3D,
    {
        crate::neighbors::point_neighbors_exact_into(
            self,
            point,
            max_results,
            max_distance,
            box_at,
            results,
        );
    }

    /// Exact nearest-neighbor search with reusable result and queue buffers.
    pub fn neighbors_exact_with<'b, F>(
        &self,
        point: Point3D,
        max_results: usize,
        max_distance: f64,
        box_at: F,
        workspace: &'b mut NeighborWorkspace,
    ) -> &'b [usize]
    where
        F: FnMut(usize) -> Box3D,
    {
        crate::neighbors::point_neighbors_exact_with(
            self,
            point,
            max_results,
            max_distance,
            box_at,
            workspace,
        )
    }

    /// Visit rounded-box nearest items in nondecreasing squared-distance order.
    pub fn neighbors_each<B, F>(
        &self,
        point: Point3D,
        max_distance: f64,
        mut visitor: F,
    ) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        crate::neighbors::visit_point_neighbors(self, point, max_distance, &mut visitor)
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
        crate::neighbors::visit_point_neighbors_with(
            self,
            point,
            max_distance,
            workspace,
            &mut visitor,
        )
    }
}

#[cfg(feature = "simd")]
impl crate::neighbors::PointKnn for SimdIndex3DF32View<'_> {
    type Point = Point3D;
    type ExactBox = Box3D;

    #[inline]
    fn knn_prefetch(&self, node: usize) {
        crate::traversal::prefetch_node_bytes(self.entries, 24, self.indices, node);
    }

    #[inline]
    fn knn_num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    fn knn_num_items(&self) -> usize {
        self.num_items
    }

    #[inline]
    fn knn_node_size(&self) -> usize {
        self.node_size
    }

    #[inline]
    fn knn_point_is_valid(point: Point3D) -> bool {
        point.x.is_finite() && point.y.is_finite() && point.z.is_finite()
    }

    #[inline]
    fn knn_level_end(&self, node: usize) -> usize {
        self.level_bound_unchecked(self.upper_bound_level(node))
    }

    #[inline]
    fn knn_index_at(&self, pos: usize) -> usize {
        self.index_at(pos)
    }

    #[inline]
    fn knn_distance_squared_to(&self, pos: usize, point: Point3D) -> f64 {
        self.distance_squared_to(pos, point)
    }

    #[inline]
    fn exact_distance_squared(point: Point3D, bbox: Box3D) -> f64 {
        bbox.distance_squared_to(point)
    }
}

/// Compact **scalar** f32-storage 3D index: the same outward-rounded `f32` boxes
/// as [`SimdIndex3DF32`] (half the box memory of [`Index3D`](crate::Index3D)),
/// queried without SIMD. Built natively in `f32` (no transient `f64` tree), so
/// peak build memory is the f32 tree, not f64. Range and ray results are a
/// conservative **superset** of the f64 index (every exact hit, plus a few
/// near-boundary false positives from the outward rounding).
#[derive(Clone)]
pub struct Index3DF32 {
    node_size: usize,
    num_items: usize,
    level_bounds: Vec<usize>,
    min_xs: Vec<f32>,
    min_ys: Vec<f32>,
    min_zs: Vec<f32>,
    max_xs: Vec<f32>,
    max_ys: Vec<f32>,
    max_zs: Vec<f32>,
    indices: Vec<usize>,
    aggregates: Option<crate::aggregates::Aggregates>,
}

impl Index3DF32 {
    /// Up to `max_results` items overlapping `region`, in nondecreasing `key`
    /// order.
    ///
    /// See [`Index3D::search_ordered`](crate::Index3D::search_ordered) for the
    /// admissible-lower-bound contract the `key` must satisfy and for when to
    /// prefer this over [`search_region`](Self::search_region);
    /// [`view_depth_3d`](crate::view_depth_3d) is the ready-made key for
    /// front-to-back order.
    ///
    /// Boxes are the stored `f32` widened back to `f64`. They were rounded
    /// outward, so a widened box can only be larger — which keeps the key an
    /// admissible lower bound and makes the result the same conservative
    /// superset the other queries here return.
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
    /// Items overlapping the region `region` — any [`Overlaps3D`] shape, such as
    /// [`Frustum3D`](crate::Frustum3D) or a [`Box3D`].
    ///
    /// Boxes are tested after widening the stored `f32` back to `f64`; since they were
    /// rounded outward, the result is the same conservative superset the other
    /// queries here return.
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

    /// Return every item whose rounded `f32` bounding box lies within
    /// `max_distance` (inclusive, Euclidean) of `query`, in unsorted DFS order.
    ///
    /// Because stored boxes are rounded outward to `f32`, this returns a
    /// conservative superset of the exact `f64` answer. Use
    /// [`search_within_into`](Self::search_within_into) or
    /// [`search_within_each`](Self::search_within_each) to avoid allocating a
    /// `Vec` per call.
    pub fn search_within(&self, query: Box3D, max_distance: f64) -> Vec<usize> {
        let mut out = Vec::new();
        self.search_within_into(query, max_distance, &mut out);
        out
    }

    /// [`search_within`](Self::search_within) into a reused buffer (cleared
    /// first).
    pub fn search_within_into(&self, query: Box3D, max_distance: f64, out: &mut Vec<usize>) {
        out.clear();
        let mut stack = crate::traversal::ScratchStack::take();
        crate::join::collect_within_switched(
            self,
            query,
            max_distance,
            crate::join::DistanceTest::new(max_distance),
            &mut stack,
            |index| out.push(index),
        );
    }

    /// Visit every item within `max_distance` of `query` without collecting a
    /// result `Vec`. Return [`ControlFlow::Break`] for early exit.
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
        crate::join::within_core(
            self,
            query,
            crate::join::DistanceTest::new(max_distance),
            &mut stack,
            visitor,
        )
    }

    /// Return `true` when at least one item lies within `max_distance` of
    /// `query`.
    pub fn search_within_any(&self, query: Box3D, max_distance: f64) -> bool {
        crate::join::any_within_core(self, query, crate::join::DistanceTest::new(max_distance))
    }

    /// Count the items within `max_distance` of `query` without collecting
    /// them.
    pub fn count_within(&self, query: Box3D, max_distance: f64) -> usize {
        let mut count = 0usize;
        let mut stack = crate::traversal::ScratchStack::take();
        crate::join::collect_within_switched(
            self,
            query,
            max_distance,
            crate::join::DistanceTest::new(max_distance),
            &mut stack,
            |_| count += 1,
        );
        count
    }

    /// Bracket and estimate how many items `query` would hit, from node boxes
    /// alone.
    ///
    /// Nodes the window contains count whole, nodes it misses are dropped, and
    /// nodes it cuts are expanded while their level is above `stop_level` and
    /// scored by the fraction of their box inside the window once it is not.
    /// `stop_level = 0` examines leaf boxes (`lower == upper == count(query)`);
    /// `stop_level = 1` never touches leaves.
    pub fn estimate_count(&self, query: Box3D, stop_level: usize) -> crate::Estimate {
        crate::estimate::estimate_core(
            self,
            stop_level,
            |b| b.overlaps(query),
            |b| query.contains_box(b),
            |b| crate::estimate::box_fraction_3d(b, query),
        )
    }

    /// Fold node aggregates over `query` (exact over the stored outward-rounded
    /// `f32` boxes). Returns `None` if this index was built without aggregates.
    pub fn aggregate(&self, query: Box3D) -> Option<crate::Aggregate> {
        let agg = self.aggregates.as_ref()?;
        Some(crate::aggregates::aggregate_region_core(
            self,
            agg,
            |node| node.overlaps(query),
            |node| query.contains(node),
        ))
    }

    /// Fold node aggregates over an arbitrary [`Overlaps3D`](crate::Overlaps3D)
    /// region. Subtrees accepted by `contains_box` fold in O(1); returns `None`
    /// if this index was built without aggregates.
    pub fn aggregate_region<Q: Overlaps3D>(&self, region: Q) -> Option<crate::Aggregate> {
        let agg = self.aggregates.as_ref()?;
        Some(crate::aggregates::aggregate_region_core(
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
        D: FnMut(Box3D, crate::Aggregate) -> crate::NodeDecision,
        F: FnMut(usize, bool) -> ControlFlow<B>,
    {
        let agg = self.aggregates.as_ref()?;
        Some(crate::aggregates::search_with_aggregates_each_core(
            self, agg, decide, visitor,
        ))
    }
    /// Build a compact index over each triangle's bounding box.
    pub fn from_triangles<T: Triangle3>(triangles: &[T]) -> Result<Self, BuildError> {
        let mut builder = crate::Index3DBuilder::new(triangles.len());
        for t in triangles {
            builder.add(t.aabb());
        }
        builder.finish_f32()
    }

    /// Serialize the index (f32 box records) into a new buffer. To attach a
    /// payload (e.g. triangles), use [`serialize`](Self::serialize).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.serialize()
            .to_bytes_into(&mut out)
            .expect("index-only serialization cannot fail");
        out
    }

    /// Start a serialization builder: attach a per-item payload (opaque blobs,
    /// fixed-width [`records`](Serializer3DF32::records), or
    /// [`triangles`](Serializer3DF32::triangles)) and descriptive metadata. The
    /// f32-box counterpart of [`Index3D::serialize`](crate::Index3D::serialize);
    /// the bytes stream through [`StreamIndex3DF32`](crate::StreamIndex3DF32).
    pub fn serialize(&self) -> Serializer3DF32<'_> {
        Serializer3DF32::new(self)
    }

    /// Load a compact f32 index from bytes produced by [`to_bytes`](Self::to_bytes)
    /// or [`serialize`](Self::serialize). Any payload section is ignored (the
    /// index loads box-only); stream the payload with
    /// [`StreamIndex3DF32`](crate::StreamIndex3DF32).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, LoadError> {
        let (parsed, _payload) = parse_index(bytes, 3, 4)?;
        let aggregates =
            crate::persistence::parse_aggregates(bytes, parsed.num_nodes, parsed.num_items)?
                .map(|v| crate::aggregates::aggregates_from_view(&v, parsed.num_items));
        let mut index = index3d_from_columns(columns3d_from_parsed(&parsed));
        index.aggregates = aggregates;
        Ok(index)
    }

    /// Per-node aggregate summaries attached to this index, if built with
    /// [`Index3DBuilder::aggregate_scalar`](crate::Index3DBuilder::aggregate_scalar)
    /// or [`Index3DBuilder::aggregate_mask`](crate::Index3DBuilder::aggregate_mask).
    pub fn aggregates(&self) -> Option<&crate::Aggregates> {
        self.aggregates.as_ref()
    }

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

    /// Number of indexed items.
    pub fn num_items(&self) -> usize {
        self.num_items
    }

    /// Whether the index has no items.
    pub fn is_empty(&self) -> bool {
        self.num_items == 0
    }

    /// Packed node size of the index.
    pub fn node_size(&self) -> usize {
        self.node_size
    }

    /// Total extent of all indexed items (widened f32 root box), or `None` when
    /// empty.
    pub fn extent(&self) -> Option<Box3D> {
        if self.num_items == 0 {
            None
        } else {
            Some(self.box_at(self.indices.len() - 1))
        }
    }

    /// Widen the stored f32 box at node `pos` to an `f64` [`Box3D`] (a superset of
    /// the true box, since it was rounded outward).
    #[inline]
    fn box_at(&self, pos: usize) -> Box3D {
        self.box_f32_at(pos).widen()
    }

    #[inline]
    fn box_f32_at(&self, pos: usize) -> Box3DF32 {
        Box3DF32::from_soa(
            &self.min_xs,
            &self.min_ys,
            &self.min_zs,
            &self.max_xs,
            &self.max_ys,
            &self.max_zs,
            pos,
        )
    }

    /// Items whose (outward-rounded) box overlaps `query`. A conservative superset
    /// of [`Index3D::search`](crate::Index3D::search).
    ///
    /// Allocates a fresh `Vec` per call. For a boolean test use [`any`](Self::any)
    /// rather than `search(..).is_empty()`; to count the hits use
    /// [`count`](Self::count) and to fold over them use [`visit`](Self::visit).
    pub fn search(&self, query: Box3D) -> Vec<usize> {
        let mut out = Vec::new();
        self.search_into(query, &mut out);
        out
    }

    /// [`search`](Self::search) into a reused buffer (cleared first).
    pub fn search_into(&self, query: Box3D, out: &mut Vec<usize>) {
        self.search_into_stack::<true>(query, out, &mut crate::traversal::ScratchStack::take());
    }

    /// [`search`](Self::search) with reusable result and traversal buffers.
    pub fn search_with<'a>(&self, query: Box3D, workspace: &'a mut SearchWorkspace) -> &'a [usize] {
        self.search_into_stack::<true>(query, &mut workspace.results, &mut workspace.stack);
        &workspace.results
    }

    fn search_into_stack<const MASKED: bool>(
        &self,
        query: Box3D,
        out: &mut Vec<usize>,
        stack: &mut Vec<usize>,
    ) {
        out.clear();
        let q = Box3DF32::from_box3d_inward(query);
        self.collect_hits::<MASKED>(|b| b.overlaps_branchless(q), |b| q.contains(b), out, stack);
    }

    /// Items whose (outward-rounded) box the ray segment crosses. A conservative
    /// superset of [`Index3D::raycast`](crate::Index3D::raycast).
    ///
    /// For a boolean test use [`raycast_any`](Self::raycast_any) rather than
    /// `raycast(..).is_empty()`.
    pub fn raycast(&self, ray: Ray3D) -> Vec<usize> {
        let mut out = Vec::new();
        self.raycast_into(ray, &mut out);
        out
    }

    /// [`raycast`](Self::raycast) into a reused buffer (cleared first).
    pub fn raycast_into(&self, ray: Ray3D, out: &mut Vec<usize>) {
        crate::raycast::collect_hits::<true>(
            self.indices.len(),
            self.num_items,
            self.node_size,
            self.level_bounds.len(),
            |level| self.level_bounds[level],
            |pos| self.indices[pos],
            |pos| ray.intersects_box(self.box_at(pos)),
            true,
            |node| crate::neighbors::PointKnn::knn_prefetch(self, node),
            out,
            &mut crate::traversal::ScratchStack::take(),
        );
    }

    /// Whether the ray segment crosses any item's (rounded) box.
    ///
    /// Stops at the first hit, in no particular order. `false` is exact: no
    /// original `f64` box is hit either. `true` may come from a box that only
    /// the outward rounding made reach the ray.
    pub fn raycast_any(&self, ray: Ray3D) -> bool {
        crate::raycast::any_hit::<true>(
            self.indices.len(),
            self.num_items,
            self.node_size,
            self.level_bounds.len(),
            |level| self.level_bounds[level],
            |pos| self.indices[pos],
            |pos| ray.intersects_box(self.box_at(pos)),
            &mut crate::traversal::ScratchStack::take(),
        )
    }

    /// Visit the items [`raycast`](Self::raycast) finds in nondecreasing entry
    /// `t` along the ray segment.
    ///
    /// The visitor receives `(item index, entry t)`; return
    /// [`ControlFlow::Break`] to stop early. `t` is where the ray enters the
    /// stored box, which is rounded outward, so it is never later than the entry
    /// into the original `f64` box: when refining against exact geometry, stop
    /// once `t` passes the best exact hit.
    pub fn raycast_each<B, F>(&self, ray: Ray3D, mut visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize, f64) -> ControlFlow<B>,
    {
        let mut workspace =
            NeighborWorkspace::with_capacity(0, crate::config::DEFAULT_NEIGHBOR_QUEUE_CAPACITY);
        crate::raycast::visit_hits(
            self.indices.len(),
            self.num_items,
            self.node_size,
            |node| self.level_bounds[crate::traversal::upper_bound_level(&self.level_bounds, node)],
            |pos| self.indices[pos],
            |pos| ray.enter_t(self.box_at(pos)),
            &mut workspace.queue,
            &mut visitor,
        )
    }

    /// Visit each item whose (rounded) box overlaps `query`; return
    /// [`ControlFlow::Break`] from `visitor` to stop early.
    pub fn visit<B>(
        &self,
        query: Box3D,
        mut visitor: impl FnMut(usize) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        let q = Box3DF32::from_box3d_inward(query);
        self.visit_hits(|b| b.overlaps(q), |i, _| visitor(i))
    }

    /// Whether any item's (rounded) box overlaps `query` (early-exit).
    pub fn any(&self, query: Box3D) -> bool {
        self.visit(query, |_| ControlFlow::Break(())).is_break()
    }

    /// Return the number of items whose stored box overlaps `query`.
    ///
    /// Counts during the traversal, so nothing is collected — prefer it to
    /// `search(query).len()`, which allocates a `Vec` to throw away. Like
    /// `search`, this counts a conservative superset of the exact answer.
    pub fn count(&self, query: Box3D) -> usize {
        let q = Box3DF32::from_box3d_inward(query);
        let mut count = CountSink(0);
        self.collect_hits::<true>(
            |b| b.overlaps_branchless(q),
            |b| q.contains(b),
            &mut count,
            &mut crate::traversal::ScratchStack::take(),
        );
        count.0
    }

    /// Some item whose (rounded) box overlaps `query`, or `None`. Traversal order
    /// is unspecified.
    pub fn first(&self, query: Box3D) -> Option<usize> {
        match self.visit(query, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    /// **Exact** item indices whose caller-owned `f64` box (from `box_at`)
    /// intersects `query`. The conservative f32 boxes prune the tree, then each
    /// candidate is refined against its true box — so the result has no
    /// near-boundary false positives, unlike [`search`](Self::search). Best when
    /// exact range queries return few hits.
    pub fn search_exact<F: FnMut(usize) -> Box3D>(&self, query: Box3D, box_at: F) -> Vec<usize> {
        let mut out = Vec::new();
        self.search_exact_into(query, box_at, &mut out);
        out
    }

    /// Exact search into a reused buffer (cleared first).
    pub fn search_exact_into<F: FnMut(usize) -> Box3D>(
        &self,
        query: Box3D,
        box_at: F,
        out: &mut Vec<usize>,
    ) {
        out.clear();
        let _ = self.search_exact_each(query, box_at, |id| {
            out.push(id);
            ControlFlow::<()>::Continue(())
        });
    }

    /// Whether any caller-owned `f64` box intersects `query` (exact, early-exit).
    pub fn search_exact_any<F: FnMut(usize) -> Box3D>(&self, query: Box3D, box_at: F) -> bool {
        self.search_exact_each(query, box_at, |_| ControlFlow::Break(()))
            .is_break()
    }

    /// Some item whose caller-owned `f64` box intersects `query` (exact), or `None`.
    pub fn search_exact_first<F: FnMut(usize) -> Box3D>(
        &self,
        query: Box3D,
        box_at: F,
    ) -> Option<usize> {
        match self.search_exact_each(query, box_at, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    /// Visit each item whose caller-owned `f64` box (from `box_at`) intersects
    /// `query` (exact); the f32 boxes prune the descent, `box_at` refines each
    /// candidate. Return [`ControlFlow::Break`] from `visitor` to stop early.
    pub fn search_exact_each<B, BF, VF>(
        &self,
        query: Box3D,
        mut box_at: BF,
        mut visitor: VF,
    ) -> ControlFlow<B>
    where
        BF: FnMut(usize) -> Box3D,
        VF: FnMut(usize) -> ControlFlow<B>,
    {
        let q = Box3DF32::from_box3d_inward(query);
        self.visit_hits(
            |b| b.overlaps(q),
            |id, stored| {
                if stored.overlaps_exact_or_refined(query, || box_at(id)) {
                    visitor(id)
                } else {
                    ControlFlow::Continue(())
                }
            },
        )
    }

    /// [`search`](Self::search) with the child test named: the mask every
    /// shipping collect runs, or the per-child branch it replaced. Same set,
    /// same order; for timing both in one binary.
    #[doc(hidden)]
    pub fn search_forced<const MASKED: bool>(&self, query: Box3D) -> Vec<usize> {
        let mut out = Vec::new();
        self.search_into_stack::<MASKED>(
            query,
            &mut out,
            &mut crate::traversal::ScratchStack::take(),
        );
        out
    }

    /// Shared stack descent: call `visitor` for each leaf item whose stored f32 box
    /// passes `hit`, recursing into internal nodes that pass. Stops early when
    /// `visitor` returns [`ControlFlow::Break`].
    /// The collect twin of [`visit_hits`](Self::visit_hits), for the forms that
    /// never stop early: a node's `hit` tests fold into a bitmask and the loop
    /// branches once per hit instead of once per child. See
    /// [`crate::index2d`]'s `overlap_mask` for why the early-exit forms keep
    /// their branches.
    ///
    /// A child the query covers whole (`covers`) is pushed with the
    /// contained flag and later handed to `sink` as one slice of its leaf
    /// range, untested — the same contained-subtree fast path the `f64`
    /// indexes and the views take (`extend_from_slice` for `search`,
    /// `+= len` for `count`). Without it a wide window tested every leaf
    /// inside it (kb:observation/529).
    fn collect_hits<const MASKED: bool>(
        &self,
        hit: impl Fn(Box3DF32) -> bool,
        covers: impl Fn(Box3DF32) -> bool,
        sink: &mut impl HitSink,
        stack: &mut Vec<usize>,
    ) {
        stack.clear();
        if self.indices.is_empty() {
            return;
        }
        let mut node_index = self.indices.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        let mut contained = false;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            if contained {
                // The query covers this node's box, and every stored box under
                // it is inside that box (node boxes are folded from their
                // children's f32 boxes), so each item passes `hit`: emit the
                // leaf range without testing it.
                let (first, last) = leaf_group_range(self, node_index, end, level);
                sink.all(&self.indices[first..last]);
            } else {
                self.collect_node::<MASKED>(node_index, end, level, &hit, &covers, sink, stack);
            }
            match stack.pop() {
                Some(f) => {
                    node_index = frame::node(f);
                    level = frame::level(f);
                    contained = frame::contained(f);
                }
                None => return,
            }
        }
    }

    /// One node of [`collect_hits`](Self::collect_hits): emit the leaf items
    /// that pass `hit`, or push the children that do, flagged when `covers`
    /// says the query holds the whole child.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn collect_node<const MASKED: bool>(
        &self,
        node_index: usize,
        end: usize,
        level: usize,
        hit: &impl Fn(Box3DF32) -> bool,
        covers: &impl Fn(Box3DF32) -> bool,
        sink: &mut impl HitSink,
        stack: &mut Vec<usize>,
    ) {
        let is_leaf = node_index < self.num_items;
        let child_level = level.wrapping_sub(1);
        let mut start = node_index;
        while start < end {
            let stop = (start + MASK_CHUNK).min(end);
            // The chunk's columns sliced once: the test loop below then reads
            // them through `zip` with no per-child bounds check, which is what
            // lets LLVM vectorize it (reading `box_f32_at(pos)` per child kept
            // it scalar, kb:observation/530).
            let min_xs = &self.min_xs[start..stop];
            let min_ys = &self.min_ys[start..stop];
            let min_zs = &self.min_zs[start..stop];
            let max_xs = &self.max_xs[start..stop];
            let max_ys = &self.max_ys[start..stop];
            let max_zs = &self.max_zs[start..stop];
            let indices = &self.indices[start..stop];
            let boxes = || {
                min_xs
                    .iter()
                    .zip(min_ys)
                    .zip(min_zs)
                    .zip(max_xs)
                    .zip(max_ys)
                    .zip(max_zs)
                    .map(
                        |(((((&min_x, &min_y), &min_z), &max_x), &max_y), &max_z)| Box3DF32 {
                            min_x,
                            min_y,
                            min_z,
                            max_x,
                            max_y,
                            max_z,
                        },
                    )
            };
            let mut take = |i: usize, b: Box3DF32| {
                let index = indices[i];
                if is_leaf {
                    sink.one(index);
                } else {
                    let flag = usize::from(covers(b)) * frame::CONTAINED;
                    stack.push(frame::pack(index, child_level) | flag);
                }
            };
            if MASKED {
                let mut mask = 0u64;
                for (i, b) in boxes().enumerate() {
                    mask |= u64::from(hit(b)) << i;
                }
                for_each_hit(mask, |i| {
                    take(
                        i,
                        Box3DF32::from_soa(min_xs, min_ys, min_zs, max_xs, max_ys, max_zs, i),
                    )
                });
            } else {
                // The per-child branch the mask replaced, for timing the two
                // in one binary (`benches/paired_mask_forms.rs`).
                for (i, b) in boxes().enumerate() {
                    if hit(b) {
                        take(i, b);
                    }
                }
            }
            start = stop;
        }
    }

    fn visit_hits<B>(
        &self,
        hit: impl Fn(Box3DF32) -> bool,
        mut visitor: impl FnMut(usize, Box3DF32) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        if self.indices.is_empty() {
            return ControlFlow::Continue(());
        }
        let mut stack: Vec<usize> = Vec::new();
        let mut node_index = self.indices.len() - 1;
        let mut level = self.level_bounds.len() - 1;
        loop {
            let end = (node_index + self.node_size).min(self.level_bounds[level]);
            let is_leaf = node_index < self.num_items;
            for pos in node_index..end {
                let b = self.box_f32_at(pos);
                if !hit(b) {
                    continue;
                }
                let index = self.indices[pos];
                if is_leaf {
                    visitor(index, b)?;
                } else {
                    stack.push(index);
                    stack.push(level - 1);
                }
            }
            if stack.len() > 1 {
                level = stack.pop().unwrap();
                node_index = stack.pop().unwrap();
            } else {
                return ControlFlow::Continue(());
            }
        }
    }
}

// `TreeAccess` lets the shared region traversal (`crate::range::search_region_each`)
// walk these trees. `Bounds` is the f64-widened box: the stored f32 box is
// rounded outward, so widening it can only grow the box, which keeps region
// overlap a conservative superset and keeps the contained-subtree fast path
// sound (a region containing the widened box contains the true one).
impl TreeAccess for Index3DF32 {
    type Bounds = Box3D;

    #[inline]
    fn tree_num_items(&self) -> usize {
        self.num_items
    }
    #[inline]
    fn tree_num_nodes(&self) -> usize {
        self.indices.len()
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
        self.box_at(pos)
    }
    #[inline]
    fn tree_index(&self, pos: usize) -> usize {
        self.indices[pos]
    }
}

#[cfg(feature = "simd")]
impl TreeAccess for SimdIndex3DF32 {
    type Bounds = Box3D;

    #[inline]
    fn tree_num_items(&self) -> usize {
        self.num_items
    }
    #[inline]
    fn tree_num_nodes(&self) -> usize {
        self.indices.len()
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
        self.box_at(pos)
    }
    #[inline]
    fn tree_index(&self, pos: usize) -> usize {
        self.indices[pos]
    }
}

#[cfg(feature = "simd")]
impl TreeAccess for SimdIndex3DF32View<'_> {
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

#[cfg(all(test, feature = "simd"))]
mod tests {
    use std::ops::ControlFlow;

    use crate::{Box3D, Index3DBuilder, Point3D, SimdIndex3DF32, SimdIndex3DF32View};

    fn build(boxes: &[Box3D]) -> SimdIndex3DF32 {
        let mut b = Index3DBuilder::new(boxes.len()).node_size(4);
        for &x in boxes {
            b.add(x);
        }
        b.finish_simd_f32().unwrap()
    }

    fn sample(n: usize) -> Vec<Box3D> {
        (0..n)
            .map(|i| {
                let x = (i as f64 * 7.0) % 300.0;
                let y = (i as f64 * 13.0) % 300.0;
                let z = (i as f64 * 5.0) % 300.0;
                Box3D::new(x, y, z, x + 2.0, y + 2.0, z + 2.0)
            })
            .collect()
    }

    #[test]
    fn empty_and_single() {
        let empty = Index3DBuilder::new(0).finish_simd_f32().unwrap();
        assert!(
            empty
                .search(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0))
                .is_empty()
        );

        let one = build(&[Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)]);
        assert!(
            one.search(Box3D::new(0.5, 0.5, 0.5, 0.5, 0.5, 0.5))
                .contains(&0)
        );
    }

    #[test]
    fn rounded_search_keeps_exact_hits() {
        let boxes = sample(200);
        let f32_index = build(&boxes);
        let mut fb = Index3DBuilder::new(boxes.len()).node_size(4);
        for &x in &boxes {
            fb.add(x);
        }
        let f64_index = fb.finish_simd().unwrap();

        for qi in 0..40 {
            let qx = (qi as f64 * 19.0) % 300.0;
            let qy = (qi as f64 * 23.0) % 300.0;
            let qz = (qi as f64 * 11.0) % 300.0;
            let query = Box3D::new(qx, qy, qz, qx + 25.0, qy + 25.0, qz + 25.0);

            let rounded_hits = f32_index.search(query);
            let truth = f64_index.search(query);
            for hit in &truth {
                assert!(rounded_hits.contains(hit));
            }
            let mut exact = f32_index.search_exact(query, |i| boxes[i]);
            exact.sort_unstable();
            let mut truth = truth;
            truth.sort_unstable();
            assert_eq!(exact, truth);
        }
    }

    #[test]
    fn large_window_search_keeps_exact_hits() {
        // Large windows that fully contain whole subtrees exercise the conservative
        // covered-range fast path on the owned index and the view.
        let boxes = sample(400);
        let f32_index = build(&boxes);
        let bytes = f32_index.to_bytes();
        let view = SimdIndex3DF32View::from_bytes(&bytes).unwrap();
        let mut fb = Index3DBuilder::new(boxes.len()).node_size(4);
        for &x in &boxes {
            fb.add(x);
        }
        let f64_index = fb.finish_simd().unwrap();

        for size in [20.0, 100.0, 350.0] {
            for qi in 0..30 {
                let qx = (qi as f64 * 19.0) % 300.0;
                let qy = (qi as f64 * 23.0) % 300.0;
                let qz = (qi as f64 * 11.0) % 300.0;
                let query = Box3D::new(qx, qy, qz, qx + size, qy + size, qz + size);

                let mut truth = f64_index.search(query);
                truth.sort_unstable();

                let rounded = f32_index.search(query);
                let view_rounded = view.search(query);
                for hit in &truth {
                    assert!(rounded.contains(hit), "owned dropped {hit}");
                    assert!(view_rounded.contains(hit), "view dropped {hit}");
                }

                let mut exact = f32_index.search_exact(query, |i| boxes[i]);
                exact.sort_unstable();
                assert_eq!(exact, truth);
            }
        }

        let extent = f32_index.extent().unwrap();
        assert_eq!(f32_index.search(extent).len(), boxes.len());
        assert_eq!(view.search(extent).len(), boxes.len());
    }

    #[test]
    fn exact_search_filters_extra_f32_boundary_hit() {
        let query = Box3D::new(1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let boxes = [
            Box3D::new(1.0 + 1e-8, 0.0, 0.0, 1.0 + 1e-8, 0.0, 0.0),
            Box3D::new(1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        ];
        let index = build(&boxes);
        let bytes = index.to_bytes();
        let view = SimdIndex3DF32View::from_bytes(&bytes).unwrap();

        let mut rounded_hits = index.search(query);
        rounded_hits.sort_unstable();
        assert_eq!(rounded_hits, vec![0, 1]);

        assert_eq!(index.search_exact(query, |i| boxes[i]), vec![1]);
        let mut out = vec![usize::MAX];
        index.search_exact_into(query, |i| boxes[i], &mut out);
        assert_eq!(out, vec![1]);

        let mut workspace = crate::SearchWorkspace::new();
        assert_eq!(
            index.search_exact_with(query, |i| boxes[i], &mut workspace),
            &[1][..]
        );
        assert!(index.search_exact_any(query, |i| boxes[i]));
        assert_eq!(index.search_exact_first(query, |i| boxes[i]), Some(1));

        let mut visited = Vec::new();
        let _: ControlFlow<()> = index.search_exact_each(
            query,
            |i| boxes[i],
            |i| {
                visited.push(i);
                ControlFlow::Continue(())
            },
        );
        assert_eq!(visited, vec![1]);

        assert_eq!(view.search_exact(query, |i| boxes[i]), vec![1]);
        assert_eq!(
            view.search_exact_with(query, |i| boxes[i], &mut workspace),
            &[1][..]
        );
        assert!(view.search_exact_any(query, |i| boxes[i]));
        assert_eq!(view.search_exact_first(query, |i| boxes[i]), Some(1));
    }

    #[test]
    fn exact_search_uses_certified_hits_without_source_lookup() {
        let boxes = [Box3D::new(0.0, 0.0, 0.0, 10.0, 10.0, 10.0)];
        let index = build(&boxes);
        let bytes = index.to_bytes();
        let view = SimdIndex3DF32View::from_bytes(&bytes).unwrap();
        let query = Box3D::new(5.0, 5.0, 5.0, 6.0, 6.0, 6.0);
        let panic_box_at = |_| panic!("source box lookup should not be needed");

        assert_eq!(index.search_exact(query, panic_box_at), vec![0]);
        assert!(index.search_exact_any(query, panic_box_at));
        assert_eq!(index.search_exact_first(query, panic_box_at), Some(0));

        let mut visited = Vec::new();
        let _: ControlFlow<()> = index.search_exact_each(query, panic_box_at, |i| {
            visited.push(i);
            ControlFlow::Continue(())
        });
        assert_eq!(visited, vec![0]);

        assert_eq!(view.search_exact(query, panic_box_at), vec![0]);
        assert!(view.search_exact_any(query, panic_box_at));
        assert_eq!(view.search_exact_first(query, panic_box_at), Some(0));
    }

    #[test]
    fn persistence_and_view() {
        let boxes = sample(120);
        let index = build(&boxes);
        let bytes = index.to_bytes();
        let loaded = SimdIndex3DF32::from_bytes(&bytes).unwrap();
        let view = SimdIndex3DF32View::from_bytes(&bytes).unwrap();

        let query = Box3D::new(20.0, 20.0, 20.0, 80.0, 80.0, 80.0);
        let mut a = index.search(query);
        let mut b = loaded.search(query);
        let mut c = view.search(query);
        a.sort_unstable();
        b.sort_unstable();
        c.sort_unstable();
        assert_eq!(a, b);
        assert_eq!(a, c);

        let mut a = index.search_exact(query, |i| boxes[i]);
        let mut c = view.search_exact(query, |i| boxes[i]);
        a.sort_unstable();
        c.sort_unstable();
        assert_eq!(a, c);

        let point = Point3D::new(40.0, 40.0, 40.0);
        assert_eq!(
            index.neighbors_exact(point, 5, |i| boxes[i]),
            view.neighbors_exact(point, 5, |i| boxes[i])
        );
    }

    #[test]
    fn exact_neighbors_match_f64_index() {
        let boxes = sample(200);
        let index = build(&boxes);
        let mut f64_builder = Index3DBuilder::new(boxes.len()).node_size(4);
        for &x in &boxes {
            f64_builder.add(x);
        }
        let f64_index = f64_builder.finish_simd().unwrap();

        for qi in 0..20 {
            let point = Point3D::new(
                (qi as f64 * 13.0) % 300.0,
                (qi as f64 * 19.0) % 300.0,
                (qi as f64 * 23.0) % 300.0,
            );
            assert_eq!(
                index.neighbors_exact(point, 5, |i| boxes[i]),
                f64_index.neighbors(point, 5)
            );

            let mut workspace = crate::NeighborWorkspace::new();
            assert_eq!(
                index.neighbors_exact_with(point, 5, f64::INFINITY, |i| boxes[i], &mut workspace),
                f64_index.neighbors(point, 5)
            );
        }
    }

    #[test]
    fn exact_neighbors_use_exact_boxes_at_f32_boundaries() {
        let point = Point3D::new(1.0, 0.0, 0.0);
        let boxes = [
            Box3D::new(1.0 + 1e-8, 0.0, 0.0, 1.0 + 1e-8, 0.0, 0.0),
            Box3D::new(1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        ];
        let index = build(&boxes);
        let bytes = index.to_bytes();
        let view = SimdIndex3DF32View::from_bytes(&bytes).unwrap();

        assert_eq!(index.neighbors_exact(point, 1, |i| boxes[i]), vec![1]);
        assert_eq!(view.neighbors_exact(point, 1, |i| boxes[i]), vec![1]);
    }

    #[test]
    fn exact_neighbors_clear_results_on_empty_or_invalid_limits() {
        let boxes = [Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)];
        let index = build(&boxes);
        let point = Point3D::new(0.5, 0.5, 0.5);

        let mut out = vec![usize::MAX];
        index.neighbors_exact_into(
            point,
            0,
            f64::INFINITY,
            |_| panic!("source box lookup should not be needed"),
            &mut out,
        );
        assert!(out.is_empty());

        out.push(usize::MAX);
        index.neighbors_exact_into(
            point,
            1,
            f64::NAN,
            |_| panic!("source box lookup should not be needed"),
            &mut out,
        );
        assert!(out.is_empty());

        let mut workspace = crate::NeighborWorkspace::with_capacity(1, 1);
        assert!(
            index
                .neighbors_exact_with(
                    point,
                    1,
                    -1.0,
                    |_| panic!("source box lookup should not be needed"),
                    &mut workspace,
                )
                .is_empty()
        );
        assert!(workspace.results().is_empty());
    }

    #[test]
    fn search_within_family_matches_f64_on_all_3d_f32_frontends() {
        let mut boxes = Vec::new();
        for gz in 0..4 {
            for gy in 0..4 {
                for gx in 0..4 {
                    let x = gx as f64 * 10.0;
                    let y = gy as f64 * 10.0;
                    let z = gz as f64 * 10.0;
                    boxes.push(Box3D::new(x, y, z, x + 2.0, y + 2.0, z + 2.0));
                }
            }
        }

        let mut b_f64 = Index3DBuilder::new(boxes.len()).node_size(4);
        let mut b_f32 = Index3DBuilder::new(boxes.len()).node_size(4);
        let mut b_simd = Index3DBuilder::new(boxes.len()).node_size(4);
        for &bx in &boxes {
            b_f64.add(bx);
            b_f32.add(bx);
            b_simd.add(bx);
        }
        let idx64 = b_f64.finish().unwrap();
        let idx32 = b_f32.finish_f32().unwrap();
        let simd32 = b_simd.finish_simd_f32().unwrap();
        let bytes = simd32.to_bytes();
        let view32 = SimdIndex3DF32View::from_bytes(&bytes).unwrap();

        let query = Box3D::new(8.0, 8.0, 8.0, 22.0, 22.0, 22.0);
        for radius in [0.0, 5.0, 15.0] {
            let mut expected = idx64.search_within(query, radius);
            expected.sort_unstable();

            for mut hits in [
                idx32.search_within(query, radius),
                simd32.search_within(query, radius),
                view32.search_within(query, radius),
            ] {
                hits.sort_unstable();
                assert_eq!(hits, expected, "radius {radius}");
            }

            let mut buf = vec![999];
            idx32.search_within_into(query, radius, &mut buf);
            buf.sort_unstable();
            assert_eq!(buf, expected);

            let mut visited = Vec::new();
            let _ = simd32.search_within_each(query, radius, |i| {
                visited.push(i);
                ControlFlow::<()>::Continue(())
            });
            visited.sort_unstable();
            assert_eq!(visited, expected);

            assert_eq!(idx32.search_within_any(query, radius), !expected.is_empty());
            assert_eq!(
                simd32.search_within_any(query, radius),
                !expected.is_empty()
            );
            assert_eq!(
                view32.search_within_any(query, radius),
                !expected.is_empty()
            );
            assert_eq!(idx32.count_within(query, radius), expected.len());
            assert_eq!(simd32.count_within(query, radius), expected.len());
            assert_eq!(view32.count_within(query, radius), expected.len());
        }
    }

    #[test]
    fn estimate_count_brackets_exact_on_all_3d_f32_frontends() {
        let mut boxes = Vec::new();
        for gz in 0..4 {
            for gy in 0..4 {
                for gx in 0..4 {
                    let x = gx as f64 * 10.0;
                    let y = gy as f64 * 10.0;
                    let z = gz as f64 * 10.0;
                    boxes.push(Box3D::new(x, y, z, x + 4.0, y + 4.0, z + 4.0));
                }
            }
        }

        let mut b_f32 = Index3DBuilder::new(boxes.len()).node_size(4);
        let mut b_simd = Index3DBuilder::new(boxes.len()).node_size(4);
        for &bx in &boxes {
            b_f32.add(bx);
            b_simd.add(bx);
        }
        let idx32 = b_f32.finish_f32().unwrap();
        let simd32 = b_simd.finish_simd_f32().unwrap();
        let bytes = simd32.to_bytes();
        let view32 = SimdIndex3DF32View::from_bytes(&bytes).unwrap();

        for query in [
            Box3D::new(5.0, 5.0, 5.0, 28.0, 28.0, 28.0),
            Box3D::new(-10.0, -10.0, -10.0, 100.0, 100.0, 100.0),
            Box3D::new(500.0, 500.0, 500.0, 510.0, 510.0, 510.0),
        ] {
            let exact = idx32.count(query);
            for stop_level in [0, 1, 2] {
                for est in [
                    idx32.estimate_count(query, stop_level),
                    simd32.estimate_count(query, stop_level),
                    view32.estimate_count(query, stop_level),
                ] {
                    assert!(est.lower <= exact && exact <= est.upper);
                    if stop_level == 0 {
                        assert_eq!(est.lower, exact);
                        assert_eq!(est.upper, exact);
                    }
                }
            }
        }
    }
}
