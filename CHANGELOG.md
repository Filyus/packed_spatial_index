# Changelog

All notable changes to this crate are documented here.

## [Unreleased]

### Persistence

- `Index2D::from_bytes` and `Index3D::from_bytes` no longer copy the tree
  sections into a temporary buffer first. Loading 100,000 boxes is about 2.6x
  faster in 2D. The extra copy came in with interleaved loading.
- The SIMD indexes and views, `f64` and `f32`, now load files that carry a
  payload and ignore it, as the scalar indexes already did.
- **Breaking:** `LoadError::PayloadNotSupported` is gone, as no loader returns it
  any more.
- **Breaking:** `LoadError`, `PayloadError` and `StreamError` are now
  `#[non_exhaustive]`, so the next variant will not be a breaking change. A
  `match` on them needs a fallback arm.

### Streaming

- Box and region queries over a stream no longer fetch the boxes of a subtree
  the query fully contains, only its item ids. On 1M 3D boxes a window with half
  the items reads 14 MB instead of 36 MB; narrow queries are unchanged. This
  covers search, count, payload and prefix queries, sync and async. Results,
  their order and the number of dependent round trips stay the same. A wide
  query may issue more, smaller reads: raise `coalesce_gap_bytes` if
  `max_reads` is tight. Files in the interleaved layout gain little.
- `extent()` is now available on all streaming index types with any reader,
  including async-only readers. It still performs no I/O.
- Added `read_tree_container` and `read_tree_container_async` to load only the
  `TREE` (and optional `AGGR`) chunks from a `RangeReader` / `AsyncRangeReader`
  into a standalone container, skipping large payload sections when constructing
  an owned index.
- Added `read_metadata_from` and `read_metadata_from_async` to read the CRS,
  content type and attribution through a `RangeReader` / `AsyncRangeReader`,
  usually in two small reads, without fetching the tree or the payload.
- Added `extent_2d()` and `extent_3d()` to `StreamDirectory` for read-free
  cached root bounds without reattaching a reader.

### Server

- Exact 2D searches move decoded records into the requested page without
  cloning WKB or GeoJSON payloads. Feature results are sorted only once.

### Search

- Added `search_pick`, `search_pick_into`, `search_pick_with`, and
  `search_pick_each` to `SimdIndex3D` and `SimdIndex3DView`, and
  `neighbors_metric`, `neighbors_metric_into`, and `neighbors_metric_each` to
  `SimdIndex2D`, `SimdIndex2DView`, `SimdIndex3D`, and `SimdIndex3DView`,
  matching the scalar `f64` frontends.

- Added `search_heaviest` and `search_heaviest_each` to the `f32` indexes and
  views, scalar and SIMD. On 1M boxes the top 10 of a window with 10 000 items
  takes about 0.12 of the time of searching and selecting; on windows with about
  one item, searching and selecting is faster on the SIMD `f32` index.

- Added `search_into`, `search_with`, `raycast_into`, `raycast_any` and
  `raycast_each` to `Index2DF32` and `Index3DF32`. `raycast_any` takes 0.04–0.19
  of the time of `raycast(..).is_empty()` on 1M boxes, 0.31–0.47 on 10 000.

- Every in-memory index and view now implements `Clone`, and has `is_empty`.
  All index types, streaming ones included, implement `Debug` as a short
  summary: item count, node size and extent.

- **Node-by-node traversal with leaf ranges.** Added `visit_nodes` and
  `visit_nodes_with_aggregates` to `Index2D`, `Index3D`, `Index2DView` and
  `Index3DView`. The visitor gets each node's box, its half-open range of leaf
  ranks and whether it is an item (`TreeNode`), and returns `NodeStep::Descend`
  or `NodeStep::Skip`, so a subtree can be handled as one unit without listing
  its items. Needs no aggregate columns. Added `leaf_ids` to `Index2DView` and
  `Index3DView` to turn leaf ranks into item ids.

- Raycasts preserve nonzero directions whose reciprocals overflow, including
  when a ray starts on a box face. SIMD views honor a zero cutoff in closest-hit
  queries, matching the other frontends.
- Distance joins and unordered radius searches compare extreme finite radii
  without losing the distance to squared underflow or overflow.

### Performance

- Anti-join distance queries reuse the traversal stack across input items.
- All-hits raycasts on views and SIMD indexes, and kNN on every index type, now
  prefetch the next tree node, as range search already did. On 1M boxes raycasts
  are 2–16% faster and kNN with `k = 100` is 4–26% faster, SIMD gaining the
  most; small indexes and most `k = 1` queries are unchanged.
- `raycast` on `Index2DF32` and `Index3DF32` uses the same traversal as the `f64`
  indexes: 6–12% faster in 3D, 10–25% faster in 2D on 1M boxes, about 5% slower
  in 2D on 100 000 boxes or fewer.

### Persistence

- Fixed-width payload serializers reject extra or incomplete bytes and strides
  that cannot be stored in the format. Empty indexes with zero stride now
  round-trip with an empty variable-width payload.

- Synchronous streaming queries check read limits before allocating range
  buffers and return `LimitExceeded` when a read buffer cannot be allocated.

- Streaming payload prefix queries report an overflow if a payload length or
  coalesced read span cannot fit in `usize`, including on 32-bit targets.

## [0.38.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.37.2...psi-v0.38.0) - 2026-12-04

### Search

- **Covered-subtree flag in region visitors.** Added
  `search_region_each_covered(region, |index, covered|)` across all 2D/3D
  owned, view, SIMD, and `f32` frontends, passing `covered = true` for items
  emitted from a subtree accepted by `contains_box` and `covered = false` for
  individually overlap-tested leaves so visitors can skip redundant per-item
  containment checks.
- **Unordered radius queries on `f32` frontends.** Added `search_within`,
  `search_within_into`, `search_within_each`, `search_within_any`, and
  `count_within` to `Index2DF32`, `SimdIndex2DF32`, `SimdIndex2DF32View`,
  `Index3DF32`, `SimdIndex3DF32`, and `SimdIndex3DF32View`.
- **Count estimation on `f32` frontends.** Added `estimate_count(query, stop_level)`
  to `Index2DF32`, `SimdIndex2DF32`, `SimdIndex2DF32View`, `Index3DF32`,
  `SimdIndex3DF32`, and `SimdIndex3DF32View`.
- **Region aggregate queries.** Added `aggregate_region(region)` accepting any
  `Overlaps2D` / `Overlaps3D` region across all aggregate-bearing frontends
  (`Index2D`/`3D`, `SimdIndex2D`/`3D`, and their views), folding covered
  subtrees in O(1).
- **Aggregate-guided traversal pruning.** Added `NodeDecision`
  (`Prune` / `Descend` / `AcceptAll`) and `search_with_aggregates_each(decide, visitor)`
  across all aggregate-bearing frontends, allowing callers to prune subtrees or
  accept whole subtrees (`covered = true`) from both node bounds and stored
  scalar/mask `Aggregate` summaries.
- **Node aggregates on `f32` frontends.** Added `aggregates()`, `aggregate()`,
  `aggregate_region()`, `search_with_aggregates_each()`, and `AGGR` chunk
  round-trip serialization to `Index2DF32`, `SimdIndex2DF32`,
  `SimdIndex2DF32View`, `Index3DF32`, `SimdIndex3DF32`, and
  `SimdIndex3DF32View`.

### Persistence

- **Early-exit streaming visitors.** Added `try_visit`,
  `try_search_region_each`, and (under `async`) `try_visit_async` and
  `try_visit_region_async` returning `Result<ControlFlow<B>, StreamError>` on
  `StreamIndex2D`, `StreamIndex3D`, `StreamIndex2DF32`, and `StreamIndex3DF32`.

## [0.37.2](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.37.1...psi-v0.37.2) - 2026-11-27

### Search

- `ConvexPolygon2D::overlaps_box` and `contains_box` preserve polygon winding
  at large coordinate offsets, keeping interior boxes in search results.
- `Cone3D::overlaps_box` retains intersections when an axis component is
  extremely small and a slab breakpoint overflows.
- `Ray3D::closest_triangle` and `closest_triangle_watertight` include hits at
  the ray interval endpoints and handle overflowing projected edge functions
  without returning non-finite hits.
- `Capsule2D::segment_box_gap_squared_bounds` and its `Capsule3D` counterpart
  preserve conservative bounds when unscaled quadratic coefficients overflow.

### Nearest Neighbors

- Preserve great-circle distance resolution near the antimeridian and antipode
  in `haversine_distance_2d`.

## [0.37.1](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.37.0...psi-v0.37.1) - 2026-11-27

### Performance

- **4-wide `f64x4` SIMD kNN for `f32` SIMD indexes.** `SimdIndex2DF32` and
  `SimdIndex3DF32` rounded-box nearest-neighbor queries (`neighbors*`,
  `neighbors_each*`) now evaluate four widened `f32` boxes per step with
  `wide::f64x4` instead of delegating to the scalar `PointKnn` loop, preserving
  bit-identical distances and tie-breaking while taking advantage of half the
  coordinate memory bandwidth.
- **Dynamic `k`-th distance cutoff in fixed-`k` kNN.** Fixed-`k` nearest-neighbor
  collection (`neighbors*`, `neighbors_of_box*`) across all 2D/3D, SIMD, `f32`,
  and view indexes now maintains a bounded `top-k` max-heap (reusing
  `NeighborWorkspace`) and tightens the pruning cutoff as soon as `k` candidates
  are found, pruning farther child nodes and leaves before pushing to the queue
  while preserving deterministic `(distance, index)` ordering.

## [0.37.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.36.1...psi-v0.37.0) - 2026-11-27

### Search

- **Two-sided `Capsule2D` / `Capsule3D` gap bounds.** Added
  `Capsule2D::segment_box_gap_squared_bounds` and
  `Capsule3D::segment_box_gap_squared_bounds` returning `(lower, upper)` with
  `0 <= lower <= d_exact² <= upper` and the unconditional nested-box invariant
  `lower(parent) <= upper(child)` for every `child ⊆ parent`, enabling sound
  box-level gatekeepers alongside capsule traversal.

### kNN

- **Zero-allocation `neighbors_with` on SIMD and `f32` frontends.** Forwarded
  `NeighborWorkspace::node_queue` directly into `collect_neighbors_two_queue`
  across `SimdIndex2D`/`SimdIndex3D` (owned and view) and all `f32` frontends,
  eliminating the per-call scratch `BinaryHeap` allocation.

### Performance

- **4-wide `f64x4` SIMD watertight ray-triangle intersection.** Under the
  `simd` feature, `Ray3D::closest_triangle` (over `Triangle3D`) and
  `Ray3D::closest_triangle_watertight` now evaluate four triangles at a time
  with `wide::f64x4` and skip all-miss chunks via `miss.all()` while preserving
  bit-identical Woop–Benthin–Wald math (−81.6% / 5.4× faster in paired
  interleaved A/B, 2.24 ns/ray×triangle).
- **4-wide `f64x4` SIMD box distances in `SimdIndex2D` and `SimdIndex3D` kNN.**
  Vectorized box-distance computation across `neighbors*`, `nearest_one`, and
  `neighbors_each*` on the SoA indexes (−14.9% to −16.5% on 1M 3D surface-cloud
  kNN at `k = 24..40`, bringing `SimdIndex3D` from 1.23× down to 1.02–1.05× of
  `Index3D`).

## [0.36.1](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.36.0...psi-v0.36.1) - 2026-11-27

### Search

- **Normalize non-unit ray directions in `Frustum3D::try_from_ray`.** Side
  planes and `near`/`max_distance` planes now scale properly when the ray
  direction is not unit length, matching the documented contract.
- **Closed-form `Cone3D::overlaps_box`.** Replaced the 70-step golden-section
  loop with an exact piecewise-quadratic solver over the KKT curve (≤ 6 kinks,
  zero iterations, with a derived `1 + 4ε` tangent rounding margin) and handled
  flat boxes perpendicular to the cone axis (−15% to −21% on `cone_3d` region
  queries).
- **O(N) `ConvexPolygon2D` SAT and conservative `f64` margins.**
  `ConvexPolygon2D::overlaps_box` now uses O(N) oriented edge half-plane tests
  with O(1) p-vertex box projection; `Triangle2D::overlaps_box` also uses O(1)
  p/n-vertex projection, and both apply a derived `8ε · (sx|nx| + sy|ny|)`
  rounding margin. `Triangle3DF32` Moller-Trumbore uses a derived
  `8 · f32::EPSILON` determinant bound.

### kNN

- **Exact spherical box distance in `haversine_distance_2d`.** Replaced the
  per-axis clamp and `asin` with the exact closed-form spherical box minimum
  (360° longitude periodicity, interior meridian optimum, and `atan2` for
  antipode conditioning without `NaN`), keeping `neighbors_metric` strictly
  admissible on large and near-polar boxes.
- **Reject `NaN` query boxes in `neighbors_of_box*`.** `NeighborQuery2D::Box`
  and `NeighborQuery3D::Box` now check for `NaN` bounds in `is_valid()`.

### Raycast

- **Subnormal direction guard in SIMD slab paths.** All `wide::f64x4` and
  masked AVX-512 raycast paths now test `!inv_dir.is_finite()` instead of
  `dir == 0.0`, avoiding `0 * inf = NaN` drops on box faces; `raycast_closest`
  also tightens its vector `max_distance` bound to `best_t`.

### Performance

- **Faster `f32` SIMD ray-triangle intersection.** `Ray3D::closest_triangle`
  over `Triangle3DF32` skips all-miss 8-triangle chunks via `miss.all()`,
  tightens `max_t` as hits land, and uses `as_chunks::<8>()` (−30.9% in paired
  interleaved A/B, 1.98 ns/ray×triangle).

## [0.36.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.35.0...psi-v0.36.0) - 2026-11-27

### kNN

- **`neighbors_of_box_each_with`.** Added the workspace-reusing twin of
  `neighbors_of_box_each` taking `&mut NeighborWorkspace` across all 2D/3D
  owned, view, and SIMD frontends, completing the `_each_with` symmetry with
  `neighbors_each_with`.

## [0.35.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.34.0...psi-v0.35.0) - 2026-11-26

### Search

- **Conservative `f64` rounding bounds in `Capsule2D` and `Capsule3D`.**
  `segment_box_gap_squared`, `overlaps_box`, `contains_box`, and
  `bounding_box_hint` now apply derived coordinate-scale rounding margins
  (`8ε · scale`) and sum-of-squares bounds (`1 ± 2ε`), preventing false misses
  on tangent boxes at micro-radii or large coordinates while keeping subtree
  containment sound.

### kNN

- **Workspace-reusing `*_each_with` traversals.** Added `neighbors_each_with`,
  `raycast_each_with`, and `search_ordered_each_with` taking
  `&mut NeighborWorkspace` across all frontends (owned, view, SIMD, and `f32`),
  eliminating per-query `BinaryHeap` allocations (−4.8% to −8.1% on 1M 3D
  surface-cloud kNN at `k = 24..40`).

### Raycast

- **Conservative ray-AABB slab bounds (Ize 2013).** `Ray2D` and `Ray3D`
  `intersects_box` and `enter_t` (scalar and SIMD) now scale `t_max` by
  `1 + 4ε` and `enter_t` by `1 - 2ε`, preventing false misses on grazing
  faces/edges and guaranteeing `enter_t` is a lower bound for early-exit
  narrow-phase pruning. `Ray3D::distance_squared_to_missed_box` drops the
  `1e-12` relative axis threshold and evaluates `dist_at(t_star)` directly.
- **Watertight ray-triangle intersection.** Added `TriangleHitDetail` and
  `Ray3D::closest_triangle_watertight(triangles, min_t, backface_cull)`
  implementing Woop, Benthin, Wald (2013) in `f64` with `min_t` filtering,
  barycentrics `[u, v]`, and `front_face` orientation for both `Triangle3D`
  and `Triangle3DF32`. `Ray3D::closest_triangle` on `Triangle3D` now uses the
  same watertight kernel.

### Documentation

- Updated `docs/internals/knn.md` to match deterministic `(d², index)`
  tie-breaking and `nearest_one` behavior at `d² = 0`.
- Added exact shadow-ray (`Overlaps3D` + `visit` / `search_region_each` with
  `ControlFlow::Break`) and exact-geometry kNN (`neighbors_each` + `Break`)
  recipes to `docs/guide.md`.

## [0.34.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.33.0...psi-v0.34.0) - 2026-11-22

### Search

- **The *k* closest pairs.** `closest_pairs(k)` and `closest_pairs_to(&other,
  k)` return pairs nearest first; `closest_pairs_within` and
  `closest_pairs_to_within` add a distance cap. Available on owned and view
  indexes in 2D and 3D, including SIMD. Ties sort by item ids; within one index,
  each pair appears once with `i < j`. On 100 000 non-overlapping points,
  `k = 1000` takes 1.26–1.39× `closest_pair`. If the *k*th pair overlaps, all
  overlapping pairs must be checked to resolve ties (about 1.15–1.35× `pairs()`
  / `join()`).
- **`search_heaviest(region, k)`: the `k` heaviest items of a region.**
  Returns by `aggregate_scalar`, heaviest first; ties sort by item id and NaNs
  are skipped. `search_heaviest_each` also passes each weight to its visitor.
  Available on owned, view and SIMD indexes; returns `None` without a scalar
  column. It descends using `AGGR` node maxima, then sweeps and selects when
  expected hits fall below a threshold from `2` to `10 + 50 * (k - 1)`.
  On 1M boxes with random weights, relative time versus `search_into` +
  `select_nth_unstable` with reused buffers on Zen 3 (EPYC 7763; lower is faster):

  | Window (hits) | k = 1 | k = 10 | k = 100 | k = 1000 |
  |---|---|---|---|---|
  | ~10 | 0.88 | 0.91 | 0.90 | 0.88 |
  | ~100 | 0.55 | 0.83 | 0.82 | 0.83 |
  | ~1000 | 0.13 | 0.74 | 0.94 | 0.82 |
  | ~10 000 | 0.02 | 0.14 | 0.86 | 1.07 |
  | ~30 000 | 0.01 | 0.05 | 0.38 | 0.91 |

  The sweep path ranges from 0.25× the descent time to parity across Zen 3,
  Zen 4, Neoverse N2 and Xeon. At ~100 hits and `k = 10`, the old descent took
  1.4–1.8× selection; the adaptive query takes 0.82–0.92×. Below one expected
  hit it takes 1.04–1.34×, partly because each call allocates its result and
  traversal state.

- **`any` and `first` stop at the first hit.** Owned and view indexes in 2D and
  3D now descend into the first overlapping child immediately, keeping the
  remaining children in a fixed array instead of a scratch stack. On 100 000
  boxes, a large-window `first` drops from 63 child tests to 37.
  Small windows (under 2 expected hits in 2D or 100 in 3D) test child masks;
  aarch64 keeps the branch-per-child path. Ratios versus the old traversal
  (lower is faster):

  | Path | Zen 3 (EPYC 7763) | Zen 4 (EPYC 9V74) | Neoverse N2 |
  |---|---|---|---|
  | 2D owned | 0.86, 0.73, 0.54 | 0.93, 0.79, 0.59 | 0.87, 0.78, 0.66 |
  | 2D view | 0.86, 0.70, 0.50 | 0.94, 0.77, 0.56 | 0.87, 0.78, 0.65 |
  | 3D owned | 0.94, 0.91, 0.65 | 0.96, 0.95, 0.75 | 1.03, 0.85, 0.66 |
  | 3D view | 1.00, 0.97, 0.67 | 0.99, 0.98, 0.77 | 1.02, 0.85, 0.67 |

  The cells that lose are 3D windows that find nothing on the N2 (2–3%).

### Persistence

- **A cold stream open takes two round trips.** `open` now reads a speculative
  16 KiB head (`StreamLimits::open_head_bytes`) containing the superblock, the
  directory and the `TREE` descriptor for typical files. Missed descriptors
  are fetched in one batch; async open also fetches variable-payload length in
  parallel.
  On 1M 2D items, async open drops from 4–8 waves to 2; sync drops from 4–8
  reads to 2–5, reading up to 16 KiB more:

  | Layout | Async waves | Sync reads |
  |---|---|---|
  | SoA | 5 → 2 | 5 → 3 |
  | interleaved | 4 → 2 | 4 → 2 |
  | variable payload | 7 → 2 | 7 → 4 |
  | fixed-width payload | 6 → 2 | 6 → 3 |
  | variable payload + prefix section | 8 → 2 | 8 → 5 |

  Files smaller than the head open in one read. If a short source hides its
  length, open falls back to reading the superblock first.

- **`StreamLimits::align_bytes` aligns query reads to blocks.** This lets range
  caches reuse overlapping reads; off by default because it trades extra bytes
  for cache hits. On 1M 2D items (sync reads and bytes; exact, 16 KiB, 64 KiB):

  | Query | Hits | Reads | Bytes |
  |---|---:|---|---|
  | point | 2 | 4 / 4 / 4 | 1.0 KB / 64 KB / 256 KB |
  | 5 x 5 window | 51 | 4 / 4 / 4 | 3.6 KB / 64 KB / 256 KB |
  | 50 x 50 window | 2 693 | 14 / 13 / 9 | 155 KB / 352 KB / 576 KB |
  | 250 x 250 window | 62 943 | 49 / 45 / 35 | 2.8 MB / 3.4 MB / 4.5 MB |
  | 250 x 250 with payloads | 62 943 | 87 / 83 / 73 | 5.4 MB / 6.6 MB / 9.4 MB |

  Async batching saves 29 and 51 reads at 64 KiB on the two widest queries,
  with the same bytes read.
  A prefix length of zero also skips prefix reads in the synchronous query
  path, matching async.

### SIMD

- **SIMD `raycast_any` descends depth first.** `SimdIndex2D` and `SimdIndex3D`
  now stop at the first leaf hit and test children with the vector slab test.
  On uniform 3D scenes, query time falls to 0.16–0.25× of the old path for
  oblique rays and 0.27–0.39× for axis-parallel rays on Zen 3, Zen 4 and Xeon;
  Neoverse N2 measures 0.34–0.41× and 0.42–0.55×. SIMD views use scalar depth
  first and take 0.51–0.85× their old time. Against `bvh` occlusion, SIMD goes
  from 1.2–3.3× `bvh`'s time to 0.40–0.71×; on clustered data, `bvh` remains
  1.15–1.7× faster.

## [0.33.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.32.0...psi-v0.33.0) - 2026-09-25

### Search

- **`raycast_any` asks whether a ray hits anything.** The occlusion or
  shadow-ray test, on `Index2D` / `Index3D`, their views and the SIMD indexes:
  `true` when the ray segment enters at least one item's box. Windows had `any`
  and radius queries `search_within_any`; rays needed `raycast_each` with a
  `Break`. The scalar indexes and views stop at the first hit of a depth-first
  descent, without the priority queue `raycast_each` keeps to deliver hits in
  order. There is deliberately no `raycast_first`: the first hit along a ray is
  `raycast_closest`.
- **`visit`, `any` and `first` fold the child tests into a mask.** Owned and
  view, 2D and 3D: they kept one branch per child after the collect paths
  moved to the mask. Owned `visit` also hands a covered subtree's leaf range
  to the callback whole now, as the views and collect paths did; `any` and
  `first` skip the containment test that finds one. Against the old form on a
  Zen 4 (EPYC 9V74), small to large windows, as a fraction of the old time:

  | Path | `visit` | `first` |
  |---|---|---|
  | 2D owned | 0.56, 0.61, 0.35 | 0.64, 0.73, 0.93 |
  | 2D view | 0.56, 0.66, 0.76 | 0.64, 0.74, 0.95 |
  | 3D owned | 0.51, 0.46, 0.55 | 0.49, 0.58, 0.75 |
  | 3D view | 0.46, 0.43, 0.57 | 0.46, 0.53, 0.72 |

  aarch64 keeps the branch, where a Neoverse N2 measured the mask slower. It
  does get the owned covered-subtree path.
- **3D radius queries take the mask even when they expect no hit.**
  `search_within_into` and `count_within` in 3D kept the branching descent
  below one expected hit, as 2D does. The 3D mask wins there too on every x86
  machine measured: 0.90–0.95 of the time at zero hits per query. The switch
  now applies only on aarch64, where a Neoverse N2 measured 1.00–1.02.
- **`Index2DView` range search keeps its result `Vec` out of a reload
  chain.** `search_into` and `search_with` pushed through a `&mut Vec<usize>`.
  Where the collect kernel is inlined under register pressure, the compiler kept
  that reference on the stack: every item of a covered subtree reloaded it,
  then the `Vec`'s buffer pointer, one load after the other. On a Zen 3 (EPYC
  7763) that cost the view's masked search a third on large windows, 1.39× the
  per-child branch's time. It now collects into a `Vec` it owns for the call
  and hands it back: 0.90× there. A Zen 4, a Neoverse N2 and a Zen 5 laptop
  measure unchanged.

### SIMD

- **`SimdIndex2DF32` / `SimdIndex3DF32` `count` no longer visits each hit.**
  It ran as `visit` with a counter, testing every item even inside a subtree
  the window covers. It now walks the tree the way the `f64` `count` does: a
  covered subtree adds its leaf range's length, a leaf node adds the popcount
  of its eight-lane overlap mask. A window that covers the root answers at
  once. The views (`SimdIndex2DF32View` / `SimdIndex3DF32View`) take the same
  shortcuts with a per-item test. On an Intel Xeon cloud VM (family 6, model
  207) owned `count` takes 0.10–0.26× the time it did on windows, going from
  2.4–6.4× the scalar `f64` `count` to 0.55–0.62×; the views take 0.48–0.72×.
  On a Zen 4, a Zen 3 and a Neoverse N2 owned `count` went from 1.4–6.4× to
  0.50–0.72×.
- **AVX-512 search and raycast collect hits in a register, so they no longer
  stall on Zen 4.** Every AVX-512 kernel — `SimdIndex2D` / `SimdIndex3D` and
  `SimdIndex2DF32` / `SimdIndex3DF32` search, all-hits raycast in 2D and 3D —
  packed its hits with `VPCOMPRESSQ` straight to memory, a form Zen 4 runs in
  microcode at about 142 cycles an instruction. They now compress into a
  register and store the whole vector. On a Zen 4 (EPYC 9V74) range search gets
  1.04–2.1× faster and all-hits raycast 2.0–2.3×: `SimdIndex2D`, which took
  1.10× the scalar `Index2D`'s time on small windows there and 1.27× on large,
  now takes 0.61× and 0.73×. Other CPUs are unchanged; on a Zen 5 laptop the
  two forms measure within 3% of each other.

### Performance

- **The scalar f32 indexes hand a covered subtree over whole.** `Index2DF32`
  and `Index3DF32` `search` append a subtree the window covers with one
  `extend_from_slice`; `count` adds its length. Before, both walked it
  item by item and read each item's box for nothing. On an Intel Xeon cloud VM
  (family 6, model 207) large windows take 0.43–0.94× the time and a
  full-extent `search` 0.12–0.15×; a full-extent `count` drops from ~370× the
  scalar `f64` index's time to 1.3×. Small windows are unchanged.
- **The scalar f32 indexes test a node's children in vector lanes.**
  `Index2DF32` and `Index3DF32` `search` and `count` read a node's children
  through column slices and a branch-free overlap test, so the child loop now
  vectorizes the way the `f64` mask does; before, it read each child through
  four (six in 3D) bounds-checked lookups joined by `&&` and stayed scalar. On
  an Intel Xeon cloud VM (family 6, model 207) small windows take 0.36–0.50× the
  time they did and large ones 0.48–0.77×: the scalar f32 indexes went from
  1.7–3.1× the scalar `f64` index's time to 0.92–2.2×. With the covered-subtree
  entry above, scalar f32 `search` on windows takes 0.65–1.07× the scalar `f64`
  index's time on that Xeon, an EPYC 9V74 (Zen 4), an EPYC 7763 (Zen 3) and a
  Neoverse N2, where it took 1.3–2.9×; `count` takes 0.87–1.41×, from
  1.4–3.1×.
- **2D radius queries on aarch64 keep the branching traversal.**
  `search_within_into` and `count_within` switch to a masked traversal once a
  query expects at least one hit — a threshold calibrated on x86, where the mask
  wins from about 14 hits up. On a Neoverse N2 the 2D mask lost at every radius
  measured, by 7–42%, so on aarch64 2D radius queries now always take the
  branching path. 3D and every x86 target are unchanged.
- **2D range search on aarch64 goes back to the per-child branch.** The owned
  `Index2D` and `Index2DView` collect paths (`search`, `search_into`,
  `search_with`) fold child tests into a bitmask, which wins 10–27% on a Zen 3
  and a Zen 5 laptop but lost 3–17% on a Neoverse N2 on every window size. On
  aarch64 they now test one child at a time. x86 keeps the mask; 3D keeps it
  everywhere. The scalar `Index2DF32` keeps the mask on every target: once its
  child test vectorized (above), the mask won 4–15% on the same N2.
- **The scalar f32 indexes skip subtrees a window covers.** `Index2DF32` and
  `Index3DF32` `search` and `count` now emit a subtree the query holds whole
  as its leaf range, without testing each item — the fast path the `f64`
  indexes and the views already had. Wide windows get much faster (2D `search`
  1.6×, 2D `count` 2.6×, 3D 1.1–1.2× on the largest windows measured); small
  windows pay 4–10% for the extra test per surviving child.

### Documentation

- **Speed claims that depend on the CPU now name the CPU.** The guide credited
  the SIMD indexes with 1.6–1.9× over the scalar ones on AVX-512, holding on
  broad queries. Re-measured, that is a Zen 5 laptop's figure for small 2D
  windows and large 3D ones. On large 2D windows the lead fades as the index
  grows; a Zen 4 gives ~1.6× on small windows and ~1.35× on large ones with
  the SIMD fix above; a server Zen 5 (EPYC 9V45) ~1.8× and ~1.5×; the AVX2 tier
  on a Zen 3 ~1.25× and ~1.05×; a Neoverse N2 stays within 10% of the scalar
  index either way. These come from query sets the branch predictor cannot
  learn; the benches' earlier, smaller sets overstated the SIMD lead on small
  windows by 5–25 points and made the mask look like a loss on small windows
  on Zen 4 and Zen 5. The scalar `f32` indexes, documented as ~30% slower
  than `f64`, took 1.0–2.8× its time on a Zen 5 and `count` on the SIMD `f32`
  indexes 1.6–5.8×, before the SIMD and Performance entries above; the docs
  now give the numbers after them. `docs/performance.md` gains a section with
  the four range-search frontends side by side and the SIMD kernels on each
  machine; `benches/paired_precision.rs` measures it anywhere.

## [0.32.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.31.0...psi-v0.32.0) - 2026-09-24

### Persistence

- **Async streaming readers can estimate before they fetch.** The four async
  stream frontends gain `estimate_count_async`, the mirror of `estimate_count`:
  the same bracket and point estimate from node boxes, and with
  `stop_level >= directory_floor()` it reads nothing, so a worker behind HTTP
  range requests can price a query before paying its round trips. Below the
  floor each level is one concurrent gather charged to the read budget.
  `directory_floor` is now available on async indexes too — it never read.

### Documentation

- **The mesh example stops early, and the guide says what that is worth.**
  `raycast_closest` answers with the nearest *box*, so an exact hit against a
  mesh is the caller's narrow phase — and running it in `raycast_each`'s
  entry-`t` order, breaking once the order passes the best exact hit, is exact
  and much cheaper than testing every candidate: measured 1.3x at 7 candidates
  per ray up to 12.8x at 2013, and faster than the unordered broad phase alone
  from ~30 candidates up, since the ordered walk runs 26 exact tests where the
  collect-everything shape runs 2013. Below ~5 candidates per ray the priority
  queue costs more than it saves and collecting is right. `examples/raycast_mesh.rs`
  now shows the ordered form, the guide gains "Exact closest hit on a mesh",
  and `benches/paired_raycast_prune.rs` carries the measurement.

## [0.31.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.30.0...psi-v0.31.0) - 2026-09-15

### API

- **Node aggregates (the aR-tree chunk).** An index built with
  `aggregate_scalar(&[f64])` and/or `aggregate_mask(&[u64])` on the builder
  stores one summary per node — sum/min/max of the scalar, OR of the mask — in
  a new optional `AGGR` chunk, and `aggregate(query)` answers the exact
  count / sum / min / max / mask over any window: nodes fully inside the window
  contribute their stored summary whole, only cut leaves read item by item.
  Measured 1.7x at ~100 hits and ~4x at ~10k hits against `search` + a fold on
  a 1M-item index; a window over the whole extent is one root summary. Carried
  by `Index2D` / `Index3D`, the `simd` indexes and all zero-copy views; the
  `f32` indexes and the streaming readers skip the chunk (follow-up). Format:
  `FORMAT.md` revision 14.

### Geometry

- **Predicate regions: half-space, capsule, cone.** Three new query shapes ride
  the ordinary region family (`search` / `count` / `any` / `first` / `visit`,
  `*_region` on SIMD and f32): `HalfSpace2D` / `HalfSpace3D` — the unbounded
  cross-section cut no bounding box can pre-filter; `Capsule2D` / `Capsule3D` —
  a thick ray with a world-unit tolerance, tested by an exact segment-to-box
  distance (convex minimization, no tolerance); `Cone3D::try_new` — the sensor
  FOV / spotlight, tested exactly (a convex minimization over the height of
  the axis-to-slice clearance against the cone radius there). Measured on 1M
  boxes vs their bbox+filter workarounds: capsule ~28-49x, cone ~51x at a 5.7°
  aperture and ~12x at 34°, and a corner-slice half-space ~260x (broad cuts
  are answered about as fast by a plain scan — documented). Also new in the
  guide: a swept-box note (a box swept along a straight line is a bigger box —
  `search` it directly) and the general top-k form (`search_ordered` + budget).

### Persistence

- **Uniform payloads drop the offset table on their own.** A variable-width
  `PYLD` spends `(num_items + 1) x u64` recording where each blob starts, which
  encodes nothing when the blobs are all the same size. The fixed-width layout
  that removes it already existed but had to be asked for by the caller
  (`.records(stride, flat)`); the serializer now detects a uniform non-zero width
  and selects that layout itself. No API change, no new encoding, and the output
  is a layout every reader has understood since `format_version` 2 — the file is
  simply smaller and the streaming reader stops fetching the table for it. Blobs
  that are all empty stay variable-width: `record_stride = 0` is the wire
  sentinel for "variable", so a fixed width of zero has no encoding.
  `FORMAT.md` revision 15 adds a `flags` bit recording that a width was
  *inferred* rather than declared, so `triangles::<T>()` / `triangle::<T>()`,
  which have only the stride to go on, keep refusing a payload that is merely
  24 bytes wide (the `f32` 2D triangle stride, and also the width of a geo
  feature reference) instead of reinterpreting it as records nobody declared.

### Performance

- **The portable SIMD search kernel builds one mask per internal node before it
  dispatches.** `search_simd` tested four children and immediately gathered,
  containment-tested and pushed each hit; the serial per-hit chain now stays off
  the vector-test loop, the same shape `count` took last release. Large windows
  on 100k boxes: 2D -6%, 3D -7%; a 2D full-extent scan -4.5%; small windows
  unresolved either way. Results are unchanged. `visit_simd` keeps the old shape
  deliberately - its visitor can break, and mask-first measured 11% worse there.

  Scope, measured after the fact and worth stating plainly: this is the `wide`
  tier, which runtime dispatch reaches only with neither AVX-512 nor AVX2 — so
  the rows above describe the kernel that runs on aarch64 and pre-AVX2 x86, not
  the one a current x86_64 box selects, where `search_into` is about twice as
  fast before any of this. Porting the same shape to the two intrinsic tiers was
  measured and does **not** ship: about -5% on large windows and +5% on small
  ones in AVX-512, opposite signs on the commoner query shape. See
  `docs/performance.md` and the `probe/simd-tier-shapes` branch.
- **Radius queries pick their traversal per query.** `search_within_into` and
  `count_within` fold a node's distance tests into a bitmask when the query is
  expected to hit at least one item, and keep the branching descent when it is
  not; the estimate is the grown query's share of the extent times the item
  count. Both traversals answer identically, so only speed changes. 2D at 100k
  items: -17% at 14 hits per query, -16% at 502, -12% at 1 478; `count_within`
  -16% at every width. 3D keeps the win across the whole range (-26% at 27 hits,
  -29% at 4 853). The threshold is a hit count rather than a covered fraction on
  purpose - the same fraction lost 25% at 100k items and won 9.5% at 1M. Very
  wide 2D collect queries (returning ~1/6 of the index) give up to 7% back; see
  `docs/performance.md`, "Radius queries: which traversal". The callback forms
  (`search_within_each`, `search_within_any`) are unchanged.
- **One traversal stack per thread.** Every query form that does not take a
  `SearchWorkspace` allocated a fresh traversal stack per call (80 sites across
  the 2D/3D owned, view, SIMD and `f32` frontends); they now lend one cached
  per-thread stack for the query. Narrow and point windows on 100k boxes:
  `count` -15..-17%, `search_into` -12..-13%, `search` -10..-13%; wide -4..-10%.
  The caller-owned forms (`search_into_stack`, `search_with`) are unchanged and
  the allocating forms are now within ~2% of them.
- **`SimdIndex2D::count` / `SimdIndex3D::count` have their own kernel.** They
  were a `visit` with a counting closure; now leaf nodes contribute the popcount
  of their overlap mask, a contained subtree adds its leaf range, and only cut
  children are pushed. 2D -28% on small and large windows, -15% on the whole
  extent; 3D -22% large, -19% whole extent, small unchanged.
- **`aggregate` folds contained subtrees on the spot** (mask-and-iterate, one
  packed frame per cut child, no per-query allocation): -42% on windows of
  ~100 hits; unchanged at ~0 and ~10k hits.
- **The SIMD count kernels dispatch a chunk's hits off one mask.** The
  gather/containment/push chain per cut child is serial; building a 64-entry
  overlap mask before walking it (the owned kernel's shape) takes that chain
  off the four-lane test loop. Large windows (2000–5000 on 100k boxes), where
  the kernel still trailed the scalar `count` by ~1.2x: now level with it
  (2D 0.60 vs 0.59, 3D 0.64 vs 0.61 of the old visit-based count). The mask
  covers the whole node when it has at most 64 children (every default
  configuration), which also took 2D small windows from 0.72 to 0.64 and put
  3D small back at 1.04 [0.96..1.07] of the old implementation.

## [0.30.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.29.0...psi-v0.30.0) - 2026-09-11

### API

- **BREAKING: query method names now end with the call mode instead of starting
  with it.** The operation leads; how you want the answer trails it.
- **BREAKING: pair queries within one index lost the `self_` prefix.** They lead
  with `pairs`, which means overlapping pairs for the same reason `search` means
  overlap. The two-index `join`, `join_within` and `anti_join_within` keep their
  names.
- **BREAKING: the two closest-pair methods swapped names.** The short one now
  belongs to the single-index form.

The endings:

| ending | you get |
| --- | --- |
| none | a fresh `Vec` |
| `_into` | your `Vec` |
| `_with` | your workspace |
| `_iter` | a lazy iterator |
| `_each` | a callback per hit |
| `_any` | a `bool`, stopping at the first hit |
| `_first` | the first hit, then stop |

The plain overlap query is the one exception and keeps `search`, `search_into`,
`search_with`, `search_iter`, `visit`, `any`, `first` and `count`: it has no
operation word for a suffix to trail. Names already shaped `_with_<noun>`, such
as `to_bytes_with_payloads`, are untouched, and so are the server's HTTP routes,
its JSON field names and the `gp2psindex` CLI verbs.

**Check every existing `closest_pair(&other)` call.** Passing an index stops
type-checking, but the name survives as the single-index method, so a call that
loses its argument in a refactor silently changes meaning. There is no
deprecation window, because the old spelling is still a live method.

Every rename, from 0.29:

| before | after |
| --- | --- |
| `self_join` | `pairs` |
| `self_join_with` | `pairs_each` |
| `self_join_within` | `pairs_within` |
| `self_join_within_with` | `pairs_within_each` |
| `self_join_within_components` | `pairs_within_components` |
| `self_closest_pair()` | `closest_pair()` |
| `closest_pair(&other)` | `closest_pair_to(&other)` |
| `join_with` | `join_each` |
| `join_within_with` | `join_within_each` |
| `anti_join_within_with` | `anti_join_within_each` |
| `visit_within` | `search_within_each` |
| `visit_region` | `search_region_each` |
| `visit_ordered` | `search_ordered_each` |
| `visit_pick` | `search_pick_each` |
| `visit_exact` | `search_exact_each` |
| `visit_neighbors` | `neighbors_each` |
| `visit_neighbors_of_box` | `neighbors_of_box_each` |
| `visit_neighbors_metric` | `neighbors_metric_each` |
| `visit_raycast` | `raycast_each` |
| `visit_payloads` | `search_payloads_each` |
| `visit_payloads_region` | `search_payloads_region_each` |
| `visit_payloads_at_ranks` | `payloads_at_ranks_each` |
| `visit_payload_prefixes` | `search_payload_prefixes_each` |
| `visit_payload_prefixes_region` | `search_payload_prefixes_region_each` |
| `any_within` | `search_within_any` |
| `any_region` | `search_region_any` |
| `any_exact` | `search_exact_any` |
| `first_region` | `search_region_first` |
| `first_exact` | `search_exact_first` |

### Nearest Neighbors

- **Asking for one nearest neighbour now agrees with asking for several and
  taking the first.** Items at equal distance come back smallest index first, so
  `neighbors(point, k)` is a prefix of `neighbors(point, k + 1)` for every `k`.

Before, `k == 1` took a separate traversal that settled ties by whichever item it
reached first, so on a point that several boxes contain, `neighbors(point, 1)`
could disagree with `neighbors(point, 4)[0]`. The fix covers all eight `f64`
frontends, the scalar `f32` indexes and `neighbors_of_box`; the custom-metric and
exact-`f32` kernels never had the special case.

`neighbors(point, 1)` pays for it. It can no longer stop at the first box it
finds containing the point, because a smaller item index may sit in another one,
so it finishes the whole zero-distance set. A query point that lands outside
every box is unaffected; one that lands inside many now costs more, in proportion
to how many. `docs/performance.md` has the measurements.

### Performance

- **The spatial join tests a node's children into a bitmask and branches once per
  surviving pair.** One kernel, so `join`, `pairs`, the `join_within` family and
  their view and SIMD forms all move together. Pair sets are unchanged.
- **The scalar collect paths do the same.** `search`, `search_into`,
  `search_with` and `count` branch once per hit rather than once per child. Along
  a query's edge that per-child branch is right about half the time, and
  callgrind put roughly half of the traversal's mispredicts on it.

| 100 000 × 100 000 uniform boxes | before | after |
| --- | ---: | ---: |
| `join`, 2D | 12.6–13.3 ms | 4.5–5.4 ms |
| `join`, 3D | 36–40 ms | 12.8–13.8 ms |

The distance forms gain 20–25%. On the collect paths, over 100 000 boxes:

| path | change |
| --- | --- |
| `Index2D` search, ~44 hits | −25–37% |
| `Index2D` search, ~1 hit | −7–25% |
| `Index2D` competitor benches | −43–49%, now 2.4–3.0× ahead of `static_aabb2d_index` |
| `Index3D` search | −33–52%, narrowing `SimdIndex3D`'s lead to 1.3–1.5× |
| `Index2DView` / `Index3DView`, wide queries | −30–33% |
| `Index2DF32` / `Index3DF32` search | −4–12% |
| all-hits raycast, long rays | −12% scalar, −15% on the SIMD views |

The traversal stack also holds one packed `(node, level)` word per child instead
of two.

The technique is applied only where it measured a win. The callback paths
(`visit`, `any`, `first`) keep the branching loop, since an early-exit query
predicts the rejected-child branch well and never pays for the mispredicts the
mask removes; the shape regions and radius queries keep it because their
per-child predicate dwarfs the branch either way. `docs/performance.md` has the
per-path numbers.

### Documentation

- **The README is a front page again rather than a reference.** It keeps the
  pitch, one worked example and a list of where to go. The method table and the
  type inventory moved to a new [API map](docs/api.md); payloads and metadata
  moved to [Persistence](docs/persistence.md). The example now names its data, so
  the returned `0` is visibly the first box you added.
- **`docs/api.md`, `docs/guide.md` and `docs/persistence.md` are compiled as
  doctests now**, alongside the README. Wiring them up caught four examples that
  had already rotted: a missing import with the wrong error type, an ε-join
  asserting one pair where joining an index with itself really returns five, and
  two that only build with `parallel` / `simd` enabled.

## [0.29.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.28.0...psi-v0.29.0) - 2026-09-05

### Search

- Added the ordered pick: `search_pick(region, ray, max_results)` (plus
  `search_pick_into`, `search_pick_with` with a reusable `PickWorkspace`, and
  the streaming `visit_pick`) on `Index3D` and `Index3DView`. It returns a
  region's candidates in the order a click means: squared perpendicular
  distance from `ray` to the item's box first, ties by the ray's entry `t` —
  every box the ray pierces before every box it only grazes, the pierced ones
  near-to-far. A single scalar cannot express that order: distance alone ties
  every pierced box at zero, depth alone puts a box grazing the pixel edge
  ahead of the box on the ray. Each `PickHit3D` carries both components; both
  are lower bounds on the geometry inside the box, which is what sets the
  narrow phase's stopping rule — stop at the first candidate whose `entry_t`
  passes the best exact `t` (the guide carries the loop). The perpendicular
  component is the new public `Ray3D::distance_squared_to_box`. Measured on
  200 000 boxes: one click costs 5.4 µs, ~2.2× a full `search` plus a sort on
  the same key, and it is the only variant with the reference order.
- Added `Frustum3D::try_from_ray(ray, half_angle, near)`: the pixel frustum of
  a click, built from the ray and its angular tolerance. The half-angle is the
  cone's angular radius (a box at depth `t` is inside when its perpendicular
  offset stays under `t * tan(half_angle)`; from the pixel's full angular size
  `delta` pass `delta / 2`). The direction need not be normalized. Building it
  caught the one latent shape of `distance_squared_to_box` — with an infinite
  `max_distance` a NaN midpoint read as "inside the slab" and dropped the
  perpendicular offset — fixed and pinned by a regression test.
- Added the distance join: `join_within` / `join_within_with` report every
  pair `(i, j)` whose boxes lie within `max_distance` of each other — the
  "within 500 m" question `join` could only answer as "intersecting, filter
  yourself". The distance is box-to-box Euclidean
  (`Box2D::distance_to_box` / `Box3D::distance_to_box`, now public): zero when
  the boxes overlap, edges inclusive, so `max_distance = 0.0` reproduces
  `join` exactly. The traversal is the join's dual-tree descent with the
  distance as the prune test, plus a whole-subtree fast path where even the
  farthest corner is within the bound. Two folds ship with the pair stream:
  `anti_join_within` (the items with no partner) and
  `self_join_within_components` (labels of the proximity graph — components,
  not clusters: proximity is not transitive). On every type that carries
  `join`. Measured 2–3× the grow-both-indexes-and-filter workaround.
- Added the closest pair: `closest_pair(&other)` between two indexes and
  `self_closest_pair()` within one — the one-answer end of the distance
  family, with no bound to guess. A best-first frontier of node pairs keyed by
  their box distance (a lower bound on any pair beneath), seeded with a real
  pair so the descent can stop; on clustered data the seed usually settles the
  query in microseconds. Broad phase like everything here: the distance is
  between boxes.
- Added selectivity estimation: `estimate_count(query, stop_level)` returns an
  exact `[lower, upper]` bracket on a window's hit count plus a point
  estimate, read from node boxes — a packed tree is its own histogram. Nodes
  the window contains count whole, nodes it misses drop, cut nodes expand to
  `stop_level` and score by their covered fraction; `stop_level = 0`
  reproduces `count` exactly. On every in-memory `f64` index and view and on
  the streaming readers, where the cached directory levels cost no reads — an
  estimate at or above `directory_floor()` answers "is this query worth its
  round trips" before the first one is paid.
- Added `Index2D::leaf_order` / `Index3D::leaf_order`: the item ids in the
  order the packed tree stores them — the Hilbert order the builder sorted
  by. The order is a resource of the built file (a stratified sample every
  m-th entry, a coarse-covering prefix, compact equal slices); the guide now
  says so, along with two other properties the index already has ("Time as an
  axis", and the `_visited` queries as the honest performance diagnostic).
- Added the radius query: `search_within` / `search_within_into` /
  `visit_within` / `any_within` / `count_within` report every item whose box
  lies within `max_distance` of a query box — "everything within 500 m of
  here", without pretending to need a `k`. Same distance semantics as the
  ε-join; `max_distance = 0.0` reproduces `search` exactly; a degenerate
  point query box works. Measured 1.25–1.5× the inflated-bbox workaround at
  ~10 hits per query, and up to ~17× as the hit count grows.
- Added `search_ordered(region, key, max_results, max_key)` (with `_into` and
  `visit_ordered`) on the owned `f64` indexes and their views, also on the
  SIMD and `f32` frontends: the same set as `search`, emitted in nondecreasing
  order of an admissible lower-bound key, so a budget ends the traversal
  instead of filtering its output. The ready-made keys `view_depth_2d` /
  `view_depth_3d` turn a frustum query into front-to-back render order.
  Measured on 1M boxes: a budget of 100 is ~186× faster than
  search-then-sort; ordering the whole result is ~1.8× slower. Streaming
  readers do not carry it — a heap cannot name the next node before the last
  one's boxes arrive (4 read waves against ~132 for a budget of 100); the
  guide's "top-k over a stream" shows the threshold recipe instead.
- The SIMD and `f32` frontends answer region shapes: triangles, convex
  polygons and frusta are no longer an `Index2D` / `Index3D` privilege. All
  ten types carry `search_region` / `search_region_into` / `visit_region` /
  `any_region` / `first_region` / `count_region`; the `Box` entry points stay
  the specialized fast path. On `f32` the shape is tested against the stored
  box widened back to `f64` — the same conservative superset those types
  return everywhere else.

### Performance

- Made the per-axis box gap branchless (two directed gaps and a `max`). The
  value is unchanged; the winners are the callers that run it per traversal
  step — box kNN measures 12–26% faster across 2D/3D and k = 1..10 on 200 000
  boxes, all twelve paired readings negative. The change also collapses the
  box-to-box distance to one implementation: the distance join now calls the
  public `Box2D::distance_squared_to_box` / `Box3D::distance_squared_to_box`
  like box kNN does.

### Persistence

- Owned indexes load interleaved artifacts. `Index2D::from_bytes` /
  `Index3D::from_bytes` rejected the interleaved layout the `geo` convert
  writes by default; the loaders now transpose it into the same in-memory
  columns and answer identically (pinned by test across sizes). Zero-copy
  views still require SoA — their columns must alias the bytes as they lie —
  and the streaming reader keeps its single-gather path.

### Server

- Added the distance join endpoint: `GET /collections/{id}/join/{other}`
  answers every pair of entries between two collections whose boxes lie within
  `max_distance`. Both artifacts load into cached in-memory owned indexes, so
  the client pays one request plus the pair download; network latency never
  enters the loop. `count=only` returns `numberMatched` without pairs;
  `limit` truncates the returned pairs while `numberMatched` keeps counting
  through. Joining a collection with itself reports each unordered pair once.
  Errors: unknown collection 404; bad parameters 400; a 2D/3D mismatch 422.
- Added `GET /collections/{id}/nearest?point=&k=`: the `k` entries nearest a
  point, nearest first, each with its distance. `metric=planar|spherical`
  chooses the distance and defaults from the artifact's declared edge model;
  `spherical` (haversine metres, 2D only) on planar-edge data is refused with
  422 unless `nonplanar=treat_as_planar` vouches for lon/lat content.
  `within` caps the distance.
- Added `count=estimate` on `/search`: an `estimate` object — exact
  `[lower, upper]` bracket, a point estimate, `nodesTested`, `stopLevel` —
  in place of `numberMatched` (absent in that mode, a breaking shape change
  only for callers that opt in). Read from the levels the server already
  holds, so it costs no index read. Bbox only; `capabilities.countModes`
  advertises it.
- Added `GET /collections/{id}/closest-pair/{other}`: the single nearest pair
  between two collections (or within one, when `other` equals `id`) and its
  distance; `pair` is `null` when there is nothing to report; a 2D/3D mismatch
  is 422.
- Added `GET /collections/{id}/pick?origin=&dir=&halfAngle=&near=&limit=`: the
  click's ordered broad phase, the server face of the core `search_pick`.
  Runs over the cached owned 3D index; `limit` defaults to `1`, the click's
  answer. A 2D collection is `unsupported_query`; a zero direction, a
  half-angle outside `(0, 90)` and an out-of-range `limit` are 400s.

## [0.28.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.27.0...psi-v0.28.0) - 2026-08-25

### Search

- Added `count(query)`, which returns how many items overlap a query without
  building a result `Vec`. It counts inside the traversal, so it costs a
  `search` minus the collection; the shape it replaces — `search(query).len()` —
  allocated a `Vec` only to read its length. Available on every frontend that
  answers a range query: the owned `f64` indexes and their views (where it also
  takes the region shapes, `Triangle2D` / `ConvexPolygon2D` / `Frustum3D`), the
  SIMD indexes and views, the scalar and SIMD `f32` frontends (counting the same
  conservative superset their `search` returns), and the streaming readers as
  `count(query) -> Result<usize, StreamError>`, charging the same read budget as
  `search`. The streaming readers also gained `count_region` for the shape
  queries (and `count_async` / `count_region_async` under the `async` feature),
  so counting is not the one query there that has no region form. The
  alternative was to keep pointing callers at `visit` with their own counter;
  that is four lines and a `ControlFlow` import for the most common aggregate
  over a query, which is how `search(..).len()` kept winning.

- The owned indexes' `count(query)` now answers a fully contained subtree from
  its leaf range instead of testing every item inside it, so a wide window costs
  node pops rather than item tests. The new `count_windows` benchmark group
  measures it against a `search_into_stack` baseline that reuses both buffers,
  over 1 000 queries and 100 000 boxes:

  | window        | before     | after    | ratio    |
  | ---           | ---:       | ---:     | ---:     |
  | `full_extent` | 61.84 ms   | 24.26 us | 0.0004   |
  | `large`       | 7.166 ms   | 2.955 ms | 0.41     |
  | `wide_sliver` | 1.375 ms   | 1.266 ms | 0.92     |
  | `small`       | 229.9 us   | 238.2 us | 1.04     |

  Small windows pay 3.6% more, reproduced across two runs while eleven control
  arms in the same group stayed inside 1.005: nothing is contained at that size,
  so the per-child containment test is pure overhead there. That is the same
  trade `search` already makes — its contained traversal runs the identical test
  — so `count` is now consistent with it rather than cheaper on the small case
  and dramatically worse on every larger one. `wide_sliver` is the designed
  control: a long thin window contains no whole node, and it moved least.

  Region queries (`&Triangle2D` / `&ConvexPolygon2D` / `&Frustum3D`) keep the
  traversal they had. The views and the SIMD frontends were already effectively
  contained-aware here — their counting enumeration collapses to an add because
  the closure ignores the item index — and are unchanged.

### Persistence

- The SoA indexes' serialize and load paths now move a whole box record at a
  time. `SimdIndex*::to_bytes` wrote one `f64` per `extend_from_slice` — a
  capacity branch and a length store-back for every eight bytes, four or six
  times per node — and `from_bytes` pushed the same way into `with_capacity`
  columns. Staging the record and appending it whole, and filling one column per
  exact-size `collect`, takes `simd_to_bytes_into` to 0.69x at 100 000 boxes and
  0.84x at 1 000 000 (2D; 0.68x / 0.84x in 3D) and `simd_from_bytes_owned` to
  0.89x at 1 000 000 2D. This is the SoA<->AoS transpose the persistence table
  in `docs/performance.md` prices as the reason the SIMD index costs more to
  persist than the scalar one. The 3D 1 000 000 load did not resolve — at 48 MB
  it is bandwidth-bound, not instruction-bound. Measured interleaved on a pinned
  performance core over 7 rounds, against the scalar `from_bytes_owned`
  benchmarks as controls (0.995 and 0.999).

### Performance

- The build's reorder gather is prefetched. Profiling a 100 000-box build put
  60.9% of all L1 read misses in one place — `finish` reading `items` in Hilbert
  order while writing its output sequentially — and every address it needs is
  already sitting in the sort's `order` array, so the loads can be started
  early. A 1 000 000-box build runs at 0.92x and 0.91x across two independently
  built binaries (spreads 0.9-2.8%, untouched baseline control at 1.004), and
  `index3d_simd_build/finish_simd_serial` at 0.967. Smaller builds do not
  resolve and change sign between builds: at a thousand items the gather fits in
  cache and there is nothing to hide. The distance (64) is swept rather than
  guessed — short distances measure *worse* than no prefetch at all, because the
  hint lands too late to help and still costs an instruction per item.

- The portable `wide` SIMD kernels — the tier the runtime dispatch falls back
  to without AVX2, which is also the wasm32 `simd128` path — assembled each lane
  vector from four (or eight) separately indexed elements, so every load carried
  that many bounds checks; `end` comes from a different `Vec` than the columns,
  so LLVM could not fold them. Slicing once gives it a length it can see. The
  collecting kernels also drain the set bits rather than testing all four lanes.
  `query/simd_simd_serial` runs at 0.80x, `index3d_simd_search/
  uniform_simd_any_wide4` at 0.90x, `query/simd_any_wide4_serial` at 0.92x,
  against controls at 1.005 and 0.997. The AVX-512 and AVX2 tiers are untouched,
  so machines that reach them see no change to range search.

- Build-time bounds folds and coordinate clamps are branch-free. `f64::min` and
  `f64::max` carry a four-instruction NaN fixup on baseline x86-64 that also
  forces an AoS row to be deinterleaved before it can fold; the inputs here are
  already proven NaN-free by `check_item_bounds`, so a compare-select is exact
  and compiles to one instruction. With the saturating clamps in `hilbert_coord`
  / `normalize_center` and an exact-size `collect` for the sort-key vector, a
  100 000-box build executes 0.86x the instructions (0.88x in 3D).

  Clocked by isolating the commit and building each side twice, because a single
  pair of binaries could not separate the effect from code layout:

  | `build/index_serial` | build 1 | build 2 | spread b/h    |
  | ---                  | ---:    | ---:    | ---           |
  | 16                   | 0.905   | 0.907   | 0.7-2.6%      |
  | 1 000                | 0.878   | 0.954   | 1.6-3.7%      |
  | 100 000              | 0.922   | 1.003   | 10-16%        |

  `build/crate` — the `static_aabb2d_index` baseline, identical code in every
  binary — stayed inside 1.003 in both pairs, and two builds of the *unchanged*
  source read 0.998-1.007 at the two small sizes. So the small-size wins are
  real; the 1 000 figure is layout-sensitive and is honestly a 5-12% band rather
  than the 12% one build alone would have claimed.

  The 100 000 row does not resolve, and the size sweep is why: the instruction
  saving is in the encode, extent and pack stages, while at that size the build
  is dominated by the radix sort and the reorder gather, which are memory-bound.
  The win is largest where the working set stays in cache.

- The zero-copy views' range search now takes the contained-subtree fast path.
  `Index2DView` / `Index3DView` had a root-contains shortcut and nothing below
  it, so a query covering a whole subtree still parsed every one of its boxes
  out of the byte buffer and tested it one by one — the last search path in the
  crate that did, since the owned indexes and the views' own region queries
  already share that traversal. `search` / `search_into` / `search_with` /
  `visit` now route through it. A query spanning the extent of 200 000 boxes
  parses 2 997 of them where it used to parse 213 337, and the rest scales the
  same way (share of the work left, so lower is better):

  | window        | 2D parses | 2D time | 3D parses | 3D time |
  | ---           | ---:      | ---:    | ---:      | ---:    |
  | 15% per axis  | 0.20      | 0.65    | 0.73      | 0.80    |
  | 40% per axis  | 0.07      | 0.48    | 0.22      | 0.68    |
  | spans extent  | 0.014     | 0.34    | 0.028     | 0.32    |

  At 1 000 000 boxes the same windows run 0.48 / 0.35 / 0.21 in 2D and
  0.49 / 0.30 / 0.18 in 3D: a deeper tree holds larger contained subtrees. The
  two dimensions are not comparable row for row — a side fraction squares in 2D
  and cubes in 3D, so "15% per axis" is 2.25% of the area against 0.34% of the
  volume.

  A window too small to contain a whole node pays a few percent instead: one
  containment test per visited node with nothing to skip, tens of nanoseconds on
  a sub-microsecond query. `any` and `first` therefore keep the overlaps-only
  traversal — they stop at the first hit, so that test could only add work.

  Measured with both traversals in one binary, paired and interleaved with the
  order alternating per round, against a sliver-window control where the
  mechanism cannot fire and an extent-covering control where both arms take the
  root shortcut; both read 1.00 ± 0.03, and an arm timed against itself reads
  0.97-1.00. The SIMD views were never affected — they carry their own
  traversal, which has had the fast path all along.

### Documentation

- The guide's "Choosing a query method" section now opens with an "I need … →
  use …" table keyed by the answer you want — a `bool`, one hit, a count, every
  hit, an early exit, a payload — rather than by the query shape, and the notes
  under it explain why short-circuiting is a property of the traversal and not a
  filter over collected results. A production consumer asked for methods that
  already existed (`any`, `search_into`, allocation-free counting) because
  nothing pointed at them from where they were looking.

- `Frustum3D` now documents picking, which it could always do and nothing said
  so: narrowed to the pixels around a cursor the same query answers "what is
  under the click", and widened to a dragged rectangle it answers rubber-band
  selection. The type carries a compiled pick-matrix example (scale the
  view-projection so the clicked NDC rectangle fills the clip cube), and both it
  and the guide are explicit about the half the index does not do — results are
  conservative bounding-box candidates in unspecified order, so the winner comes
  from a second step: `raycast_closest` along the cursor ray, `neighbors` for
  nearest-in-world-space, or an exact test against real geometry. For a
  single-pixel pick the ray alone remains the more direct tool.

- Every `search` method now says in its own rustdoc that it allocates a fresh
  `Vec` per call and names the cheaper sibling for a boolean test, a hot loop,
  or a fold — `search` is where a reader lands first, so the alternatives are
  documented there rather than only in the guide. No API change.
## [0.27.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.26.0...psi-v0.27.0) - 2026-08-12

### API

- **Breaking:** building an index from a box with `min > max` on any axis, or a
  `NaN` bound, now fails with the new `BuildError::InvalidItemBounds { at }` —
  naming the position the box was added at — instead of producing an index.
  `Box2D::try_new` / `Box3D::try_new` already rejected these and `new` does not,
  so they could reach a tree, where they were answered inconsistently: a box that
  covers no region is still *contained* by queries it does not overlap, and the
  whole-subtree search shortcut tested containment. The check is one pass over the
  items before any packing work — no measurable cost at 100 000 items, about 3% of
  build time at 1 000 000. Callers that fed boxes straight from an external source
  should route them through `try_new`, or normalize with `min`/`max`, before
  adding.
- **Breaking:** `BuildError` is now `#[non_exhaustive]`, so the next variant will
  not break callers again. An exhaustive `match` on it needs a `_` arm.

### Safety

- Corrected SAFETY.md's `unsafe` inventory, which had gone stale in silence: it
  named AVX-512 while AVX2 carries the SoA, f32 and raycast search paths, and it
  did not mention the SSE prefetch hint, the payload record casts, or the
  left-packing of SIMD hits into a result buffer's reserved capacity — the
  category an auditor would want to read first. The document now also states what
  loading deliberately does not validate, and why that is a correctness question
  rather than a memory-safety one.

### Search

- Every search entry point now agrees on an index that carries a crossed box,
  which a loaded file may still do: the whole-subtree shortcut in the owned
  indexes, the zero-copy views, the SIMD layouts and the shared range traversal
  test overlap before containment. Previously one query could return every item
  through `search` and none through `search_iter` on the same index.

## [0.26.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.25.0...psi-v0.26.0) - 2026-07-31

### API

- **Breaking:** `StreamLimits` is now `#[non_exhaustive]`, so it is built from
  `Default` and assigned field by field rather than with a struct literal. The
  fields stay public; this is the last time adding a limit breaks callers.

### Persistence

- Added the optional `PFIX` chunk (format revision 13, no `format_version`
  bump) and `Serializer*::payload_prefix_len`: a dense, leaf-rank-indexed copy
  of each payload blob's leading bytes, so a prefix scan reads runs instead of
  one range per match. The bytes stay in the blobs too, so the chunk is purely
  additive — an older reader skips it and answers identically, just with more
  reads. It is not written for a fixed-width payload whose whole record is
  already the prefix.
- Prefix scans now read that section where an artifact carries one, which is
  what turns the chunk above into fewer reads rather than only fewer bytes on
  disk: measured on 300 items with 512-byte bodies, 301 reads become 2 for the
  same 9 608 bytes. The section rides on `StreamCoreParts`, so a directory
  split off and reattached to a fresh reader keeps it — the warm-isolate case
  the chunk exists for. An artifact without the section still uses the strided
  blob path, and both answer byte for byte alike.
- Added `StreamLimits::prefix_coalesce_gap_bytes`, the coalescing gap for
  payload-prefix visits. It defaulted — and still defaults — to `prefix_len`,
  which never merges once bodies exceed `2 * prefix_len`, so a prefix scan
  issues one range read per match. That is the right trade for a local file and
  the wrong one over object storage, where it is a request per match; raising
  the gap buys those requests back by reading the bodies in between. Measured
  over 100 000 items with 64-byte bodies and 1 001 matches: 1 011 reads for
  339 188 bytes become 11 reads for 379 188.

### SIMD

- The `simd` feature now requires `wide` 1.6, which deprecates the `.blend`
  this crate called on `f64x4`/`f32x8` in favour of `.select`. Identical
  semantics at every call site and the same `rust-version = 1.89`; the floor is
  raised so the method resolves whatever a consumer's lockfile already pins.

## [0.25.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.24.1...psi-v0.25.0) - 2026-07-15

### Search

- Added async payload-prefix and sparse payload-body visitors to every streaming
  index variant: `visit_payload_prefixes_async`,
  `visit_payload_prefixes_region_async`, and
  `visit_payloads_at_ranks_async`. They let async range readers paginate and
  materialize only the selected payload bodies without a full payload scan.

### Persistence

- Made `StreamIndex*::has_payload()` available for every reader type, including
  async range readers, because it reads cached stream metadata and performs no
  I/O.

## [0.24.1](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.24.0...psi-v0.24.1) - 2026-07-06

### Documentation

- Added a compile-checked rustdoc example for paging payload reads with
  `visit_payload_prefixes` and `visit_payloads_at_ranks`.

## [0.24.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.23.0...psi-v0.24.0) - 2026-07-06

### Search

- Added payload-header streaming to the sync streaming indexes:
  `visit_payload_prefixes` / `visit_payload_prefixes_region` yield each
  match's insertion id, leaf rank, full payload length, and leading payload
  bytes without reading payload bodies, and `visit_payloads_at_ranks` fetches
  full payloads for an explicit rank set in coalesced ascending runs —
  together enabling paged payload access. The new `PayloadPrefix` struct is
  exported at the crate root. Breaking: `StreamError` gains an `InvalidRank`
  variant.

## [0.23.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.22.0...psi-v0.23.0) - 2026-07-02

### Safety

- Hardened streaming index container opening against hostile inputs: oversized
  chunk directories, overflowing chunk ranges, and unknown-length readers are
  rejected before large allocations or unchecked alignment.

### Search

- `raycast_closest` now includes hits exactly at `max_distance`, rejects
  non-finite ray origins/directions, and keeps SIMD raycast behavior aligned
  with scalar paths for zero or subnormal direction components.
- `Ray3D::closest_triangle` now uses scale-aware triangle intersection
  tolerances so tiny valid triangles can still be hit.

### Nearest Neighbors

- kNN point queries with `NaN` coordinates now return empty results across
  scalar, view, SIMD, and f32 paths; `-0.0` cutoffs are treated as zero.

### Persistence

- SIMD and view loaders now return `PayloadNotSupported` for payload-carrying
  files they cannot expose, while owning scalar loaders continue to load the
  validated index portion of those files.

### Performance

- `Index2D::from_bytes` and `Index3D::from_bytes` use little-endian aligned
  bulk copies for owning scalar loads, with the existing decoded fallback for
  other layouts.

## [0.22.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.21.1...psi-v0.22.0) - 2026-07-02

### Search

- Added async region-query APIs to the streaming indexes. `StreamIndex2D` /
  `StreamIndex3D` (and the `f32` variants) now expose
  `search_region_async` / `visit_region_async` /
  `search_payloads_region_async` / `visit_payloads_region_async`, matching the
  sync streaming coverage for 2D region and 3D frustum queries.

### Documentation

- Clarified streaming-query documentation: sync and async streaming support
  range and region queries, while kNN and raycast remain in-memory/view use
  cases.

## [0.21.1](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.21.0...psi-v0.21.1) - 2026-07-01

### 3D

- `Frustum3D::bounding_box()` now uses a scale-invariant degeneracy test.
  Previously an absolute determinant max_distance scaled with the product of the
  three plane-normal magnitudes, so a valid frustum whose (non-normalized)
  planes were uniformly scaled down could be wrongly reported degenerate
  (`None`). The check now compares the normalized triple product of the
  normals.

## [0.21.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.20.0...psi-v0.21.0) - 2026-07-01

### 3D

- Added `Frustum3D::bounding_box()`, an axis-aligned bounding box computed
  from the frustum's eight corner points. Lets downstream code (e.g. the geo
  companion crate) narrow a frustum query to a coarse box before a streaming
  or non-generic search. Returns `None` for a degenerate/near-parallel plane
  arrangement rather than a silently-wrong box.

## [0.20.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.19.0...psi-v0.20.0) - 2026-06-30

### Search

- Added region queries to the streaming indexes. `StreamIndex2D` / `StreamIndex3D`
  (and the `f32` variants) gained `search_region` / `visit_region` /
  `search_payloads_region` / `visit_payloads_region`, taking any `Overlaps2D` /
  `Overlaps3D` shape (polygon, triangle, frustum, …) instead of only a box.
  Subtrees outside the query shape are pruned during the streamed descent, so a
  region fetches only the leaves it overlaps — less data than its bounding box,
  the key win for out-of-core / remote region queries. (Pruning can fragment the
  coalesced runs, so the range-request count is shape-dependent; the bytes always
  shrink.)

## [0.19.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.18.1...psi-v0.19.0) - 2026-06-28

### API
- **BREAKING:** overlap region queries now use the same short method family as
  box range queries. Use `index.search(&triangle)`, `index.search(&polygon)`,
  or `index.search(&frustum)` plus the matching `search_into`, `search_with`,
  `search_iter`, `any`, `first`, and `visit` forms. The older shape-specific
  convenience methods such as `search_triangle`, `search_polygon`,
  `search_frustum`, and their `*_into` / `any_*` / `visit_*` variants have been
  removed.
- Added `Overlaps2D` and `Overlaps3D` as the shared predicate traits behind
  borrowed region queries. `Box2D` / `Box3D`, `Triangle2D`,
  `ConvexPolygon2D`, and `Frustum3D` implement these traits, including
  `contains_box` for contained-subtree pruning.

### Search
- **BREAKING:** `Index2D::search_iter` and `Index3D::search_iter` now dispatch
  through the same query API as `search` / `search_into` / `any` / `first` /
  `visit`: box queries return the lightweight box iterator, while borrowed
  geometry queries such as `&Triangle2D`, `&ConvexPolygon2D`, and `&Frustum3D`
  return a region iterator with contained-subtree fast paths. Existing call
  sites that simply iterate the result keep the same `index.search_iter(query)`
  shape; code that names the concrete iterator type may need to use
  `impl Iterator` or the new region iterator type.
- Lazy region iteration is much faster for broad shape queries because fully
  contained subtrees skip per-item geometry predicates; box iteration keeps a
  separate lightweight traversal path.

## [0.18.1](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.18.0...psi-v0.18.1) - 2026-06-20

### Raycast
- All-hits raycast on the scalar `Index2D` / `Index3D` is ~5–12% faster on heavy
  traversal: it prefetches the next tree node while the current one is hit-tested
  (a free cache hint, neutral when little is visited). No API change.

## [0.18.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.17.0...psi-v0.18.0) - 2026-06-20

### Geometry
- **BREAKING:** `Frustum3D::from_view_projection` now takes a second argument, the
  new `ClipSpaceZ` enum, naming the NDC depth range your projection targets. The
  old call assumed the OpenGL/WebGL `[-1, 1]` clip cube and silently produced a
  wrong near plane for D3D12 / Vulkan / Metal / WebGPU, which clip `z` to `[0, 1]`
  (only the near plane differs). Pass `ClipSpaceZ::ZeroToOne` (the modern
  majority, also the `Default`) or `ClipSpaceZ::NegOneToOne` (OpenGL/WebGL); the
  convention is not recoverable from the matrix, so there is no silent default.
  Migration: existing OpenGL callers add `ClipSpaceZ::NegOneToOne`.

### Nearest Neighbors
- kNN on the compact f32 indexes (`Index2DF32` / `Index3DF32`) and `SimdIndex2D`
  is ~7–11% faster: the SIMD and f32 frontends now use the same two-queue
  distance-browsing collect the scalar `Index2D` already used, so it is the one
  kNN collect kernel everywhere. No API change. The technique is written up in
  [docs/knn.md](docs/internals/knn.md).

## [0.17.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.16.0...psi-v0.17.0) - 2026-06-19

### Nearest Neighbors
- **Custom-metric nearest-neighbor queries.** `neighbors_metric` /
  `neighbors_metric_into` / `visit_neighbors_metric` on `Index2D`, `Index3D` and
  their zero-copy views (`Index2DView` / `Index3DView`) take a closure
  `|box| -> f64` returning the distance from your query to a box, so kNN can run
  under any admissible metric — Euclidean, Manhattan, Chebyshev, weighted axes, or
  **great-circle distance** for lon/lat data. A `haversine_distance_2d(query, box,
  earth_radius)` helper and an `EARTH_RADIUS_M` constant are provided for the
  geographic case. The default squared-Euclidean `neighbors` path is unchanged.

## [0.16.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.15.0...psi-v0.16.0) - 2026-06-19

### SIMD
- Add a runtime **AVX2 tier** to the SIMD search / visit / all-hits raycast
  kernels, so a generic binary on an AVX2-but-not-AVX-512 CPU (the large
  Haswell–Ice Lake / Zen 1–3 installed base) no longer falls back to SSE2 width.
  AVX2 has no `VPCOMPRESSQ`, so result collection uses an AVX2 *left-pack*
  (`VPERMD` over a 16-entry shuffle LUT) that emulates the compress. Range search
  runs ~1.3–1.65× and all-hits raycast ~1.3–1.6× over the SSE2 `wide` fallback,
  across `SimdIndex2D` / `SimdIndex3D` and the compact `SimdIndex2DF32` /
  `SimdIndex3DF32`. The kernels now dispatch `AVX-512 → AVX2 → SSE2` at runtime.
  No API change. See [docs/simd.md](docs/internals/simd.md).
- Collect the **AVX-512 all-hits raycast** results with `VPCOMPRESSQ` instead of a
  scalar loop (it was the one collection path still left scalar): a dense 1M-box
  ray drops ~29.5 µs to ~17.1 µs (~1.73×).

## [0.15.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.14.0...psi-v0.15.0) - 2026-06-19

### SIMD
- Collect AVX-512 range-search results with a masked compress-store
  (`VPCOMPRESSQ`) instead of a scalar bit-loop, on `SimdIndex2D` / `SimdIndex3D`
  and the compact `SimdIndex2DF32` / `SimdIndex3DF32`. This removes the
  large-result collection bottleneck: SIMD range search is now ~1.6–1.9× faster
  than the scalar index across 100k–1M boxes (it previously trailed the scalar
  index on full-extent queries), and the rounded `SimdIndex*F32` range search is
  now ~1.3–1.5× faster than the f64 `SimdIndex*` — a win on speed as well as
  memory. No API or result change; the win applies on AVX-512 CPUs.

### Configuration
- Lower `DEFAULT_PARALLEL_MIN_ITEMS` from 50,000 to 32,000, just above the
  measured serial/parallel build crossover (~30k items), so parallel builds kick
  in across the 30k–50k range where they are already faster. Override with
  `Index2DBuilder::parallel_min_items`.

### Documentation
- Document `RUSTFLAGS="-C target-cpu=native"` (or `x86-64-v3`) to enable AVX2 /
  AVX-512 codegen for the SIMD fallback and scalar autovectorization, and add
  measured scan / scalar-index / SIMD-index crossovers to the guide (a linear
  scan wins below ~100–130 boxes; an index amortizes after ~50–120 queries).

## [0.14.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.13.0...psi-v0.14.0) - 2026-06-19

### 2D
- Add the 2D region queries to the zero-copy `Index2DView`: `search_triangle` /
  `search_polygon` (plus `_into` / `any_*` / `visit_*`), so triangle and
  convex-polygon culling run straight over serialized bytes without an owned
  index.

### 3D
- Add `search_frustum` (plus `_into` / `any_frustum` / `visit_frustum`) to the
  zero-copy `Index3DView`, for frustum culling directly over serialized bytes.

## [0.13.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.12.0...psi-v0.13.0) - 2026-06-18

### 2D
- Add 2D convex-polygon region queries to `Index2D`: `search_polygon` /
  `search_polygon_into` (collect), `any_polygon` (boolean, short-circuits), and
  `visit_polygon` (fold without collecting). Build a `ConvexPolygon2D` from
  vertices in boundary order; a four-vertex polygon is a 2D view frustum / FOV
  trapezoid, and any convex shape works. The N-gon generalization of the triangle
  query, using the same exact separating-axis test (the box's two axes and the
  polygon's edge normals), so the result is precisely the boxes the polygon's
  filled area overlaps. Tighter than `search` over the polygon's bounding box —
  roughly 1.5x fewer hits for a near-round polygon, up to ~4.6x for a narrow
  trapezoid — and faster anyway (~2x for a round octagon, up to ~13x for a wide
  trapezoid), since internal nodes are pruned and subtrees fully inside are
  accepted whole instead of materializing the bounding-box result and filtering.
  For a triangle, `Triangle2D` + `search_triangle` returns the same set and is a
  touch faster. The predicates are public on `ConvexPolygon2D`: `overlaps_box`
  and `contains_box`.

## [0.12.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.11.0...psi-v0.12.0) - 2026-06-18

### 3D
- Add 3D frustum culling queries to `Index3D`: `search_frustum` /
  `search_frustum_into` (collect), `any_frustum` (boolean, short-circuits), and
  `visit_frustum` (fold without collecting). Build a `Frustum3D` from six
  inward-pointing planes (`from_planes`) or from a row-major view-projection
  matrix (`from_view_projection`, Gribb-Hartmann). The query is conservative: it
  returns every box overlapping the frustum and may include a few just past an
  edge or corner, but never drops a visible box. Far tighter than `search` over
  the frustum's bounding box — roughly 2x-4x fewer boxes and 3x-14x faster in a
  200k-box scene, since the slanted sides prune internal nodes and subtrees fully
  inside the frustum are accepted whole. The predicates are public on `Frustum3D`:
  `overlaps_box` and `contains_box`.

## [0.11.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.10.0...psi-v0.11.0) - 2026-06-18

### 2D
- Add 2D triangle region queries to `Index2D`: `search_triangle` /
  `search_triangle_into` (collect), `any_triangle` (boolean, short-circuits), and
  `visit_triangle` (fold without collecting). They return the items whose box
  overlaps the triangle's filled area — tighter than `search(tri.aabb())`, which
  over-reports the bounding-box corners the triangle misses. The traversal prunes
  internal nodes with a cheap box-vs-bbox test and accepts whole subtrees that lie
  inside the triangle without per-item tests, so it is also *faster* than
  collecting the bounding-box hits and filtering them by hand (roughly 2x-5x in a
  200k-box field, with 2x-7x fewer false positives). The predicates are public on
  `Triangle2D`: `overlaps_box` (separating-axis test) and `contains_box`.

### Documentation
- Move the API coverage matrix into the guide (`docs/guide.md`), where the full
  width renders, and leave a pointer from the README.

## [0.10.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.9.0...psi-v0.10.0) - 2026-06-18

### Nearest Neighbors
- Add point nearest-neighbor queries to the scalar `Index2DF32` / `Index3DF32`:
  `neighbors` / `neighbors_within` / `neighbors_into` / `neighbors_with`, the
  exact-refining `neighbors_exact*` (refined against your own f64 boxes), and
  `visit_neighbors`. Previously only the SIMD `SimdIndex*F32` carried them, so the
  no-`simd` compact path can now answer nearest-neighbor as well as range and
  raycast.

### Persistence
- Add `StreamLimits::coalesce_gap_bytes` to tune read coalescing. Records (tree
  nodes or payload blobs) within this many bytes of each other are fetched in one
  read; raising it to ~128-256 KB over-reads the gaps to collapse round-trips, a
  strong win on a remote source and waste on a local one, bounded by
  `max_read_bytes`. **Breaking:** `StreamLimits` gained a field, so a struct
  literal that set every field without `..StreamLimits::default()` now needs it.

### Documentation
- Add an API coverage matrix (which index type answers which query) to the README,
  and make method guidance explicit: a boolean overlap check is `any` (no
  allocation, stops early) rather than `search(..).is_empty()`, `search` returns
  an owned `Vec` so hot loops should reuse a buffer (`search_into` / `search_with`)
  or fold with `visit`, and for a few boxes a scalar index or a plain linear scan
  can beat the SIMD one.

## [0.9.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.8.0...psi-v0.9.0) - 2026-06-17

### Persistence
- Add `StreamDirectory` and `into_directory` / `from_directory`
  (`from_directory_with_limits`) on every streaming index (`StreamIndex2D` /
  `StreamIndex3D` and the compact `StreamIndex2DF32` / `StreamIndex3DF32`). Open
  an index once, split off the reader-independent directory, then rebuild a fresh
  index from it with a new reader and no I/O. A handler that uses one reader per
  request (e.g. an edge worker over object storage) caches the directory and pays
  the upper-level reads once instead of on every query. A directory rejects a
  reattach to a mismatched dimension or precision instead of misreading.
- Add `StreamLimits::directory_budget_bytes`: cache more (or all) of the internal
  tree levels at open, so a query descends through fewer round-trips. Trade a
  little memory for latency where memory is plentiful. The cached directory bytes
  are reference-counted, so reattaching across queries is a refcount bump, not a
  copy. **Breaking:** `StreamLimits` gained a field, so a struct literal that set
  every field without `..StreamLimits::default()` now needs it.

## [0.8.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.7.0...psi-v0.8.0) - 2026-06-16

### Geometry
- Add triangle primitives: `Triangle2D` / `Triangle3D` (f64) and
  `Triangle2DF32` / `Triangle3DF32` (f32), the sealed `Triangle2` / `Triangle3`
  traits, and `TriangleHit`. Build an index straight from a mesh with
  `Index2D` / `Index3D::from_triangles(..)` (and the new f32 indexes).
- Add `Ray3D::closest_triangle(&[T])` for the nearest ray-triangle hit (f64
  scalar, f32 through a wide SIMD kernel) for mesh-BVH closest-hit queries.

### Indexes
- Add scalar `Index2DF32` / `Index3DF32`: half-memory f32-box indexes (16 / 24
  byte boxes) built with `Index*Builder::finish_f32()` or `from_triangles(..)`.
  They cover `search` / `raycast` / `visit` / `any` / `first`, the
  exact-refining `search_exact` / `any_exact` / `first_exact` / `visit_exact`
  family (filter the conservative f32 hits against your own f64 boxes for no
  false positives), and `serialize()` / `to_bytes()` / `from_bytes()`. No `simd`
  dependency.
- **Breaking:** `f32-storage` no longer enables `simd`. The scalar `Index*F32`
  types build under `f32-storage` alone; the `SimdIndex*F32` frontends now need
  both `f32-storage` and `simd`.

### Persistence
- Add a fixed-width (table-less) payload layout: `serialize().records(stride,
  flat)` and `.triangles(&[T])`, read back zero-copy with `triangles::<T>()` /
  `triangle::<T>(id)`. Files are smaller than the variable-payload table when
  every record is the same size. The variable-payload bytes are byte-identical
  to 0.7.0.
- Add `Serializer2DF32` / `Serializer3DF32` (via `Index*F32::serialize()`) that
  write f32 boxes plus an optional payload, fixed-width records or triangles,
  metadata, and the interleaved node layout.
- Add `StreamIndex2DF32` / `StreamIndex3DF32` (sync and async) to range-query
  and stream payloads from a serialized f32 index at half the box bytes over the
  wire.

### Performance
- Scalar and SIMD f32 range queries round the query once onto the f32 grid (min
  up, max down) and compare f32-vs-f32 with no per-node widen. `Index*F32::search`
  and `SimdIndex*F32::search` now return the identical conservative superset, and
  scalar f32 `search` / `search_exact` are faster. `SimdIndex*F32::search`
  returns slightly fewer near-boundary false positives than 0.7.0.

## [0.7.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.6.0...psi-v0.7.0) - 2026-06-14

### API
- Add a `serialize()` builder (`Serializer2D` / `Serializer3D`) that replaces the
  growing family of `to_bytes_*` methods. Chain `.payloads(..)`, `.interleaved()`,
  `.crs(..)`, `.content_type(..)`, `.attribution(..)`, then finish with
  `.to_bytes()` or `.to_bytes_into(..)`.
- Add `FileMetadata` and `read_metadata()` to read file-level metadata (CRS,
  content type, attribution) from a serialized index without loading the tree.

### Safety
- Harden the streaming reader and the payload path against untrusted or remote
  input. Chunk ranges, tree pointers, and payload offsets are bounds-checked as
  they are followed, and broad queries are bounded by per-query cost limits. The
  new `SAFETY.md` documents the memory-safety and untrusted-input guarantees.

### Persistence
- **Breaking:** new on-disk format (`format_version` 2), a chunk container with a
  superblock and a typed chunk directory (TREE / PYLD / META). v1 files no longer
  load. The container is forward-compatible: readers skip unknown optional chunks
  and reject unknown critical ones, and descriptors can grow without breaking
  older readers.
- Add a streaming reader. `StreamIndex2D` / `StreamIndex3D` query a serialized
  index over a `RangeReader` (sync) or `AsyncRangeReader` (async) without loading
  the whole file, with coalesced per-level range reads. An optional interleaved
  layout fetches each level in a single read.
- Add an optional per-item payload (the `PYLD` chunk): attach one opaque blob per
  item to make a file self-contained. Blobs are stored in leaf (Hilbert) order so
  a spatial query reads them in coalesced runs, and they are served by both the
  zero-copy views and the streaming reader, in 2D and 3D.

## [0.6.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.5.1...psi-v0.6.0) - 2026-06-14

### Search
- Add `search_iter`, a lazy iterator over the items intersecting a query box, on
  `Index2D` and `Index3D`. It descends the tree on demand, so consuming only a
  prefix (`.next()`, `.take(k)`, `.find(..)`) stops the traversal early and never
  allocates a result `Vec`. Reach for it to compose with iterator adapters or to
  bail out partway, where `search` (a whole owned `Vec`) and `visit` (a
  push-based callback) are awkward.

## [0.5.1](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.5.0...psi-v0.5.1) - 2026-06-13

### Documentation
- Restructure the README into a concise reference and move the long-form guide,
  persistence, and performance docs into `docs/`. Link every query method and
  type to docs.rs, add examples to `search` / `any` / `first`, document querying
  large or on-disk indexes via memory mapping, and add a clickable queries
  overview to the crate landing page.

## [0.5.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.4.3...psi-v0.5.0) - 2026-06-13

### 2D
- Reject 2D builds with more than `u32::MAX` items (returns
  `BuildError::TreeTooLarge`) instead of silently truncating the `u32` item
  indices and producing a corrupt index.

### Search
- Add spatial joins. `join`/`join_with` report every intersecting pair of items
  between two indexes, and `self_join`/`self_join_with` report every unordered
  pair of distinct intersecting items within one index. A single synchronized
  descent over both trees replaces one search per item (about 7x faster than a
  search loop for 1M-by-1M joins, about 19x for 1M self-joins). Available on
  `Index2D`, `Index3D`, the SIMD indexes, and all zero-copy f64 views.
- Add ray-segment queries. New `Ray2D` and `Ray3D` types, plus `raycast` /
  `raycast_into` / `raycast_with` (all hits), `raycast_closest` /
  `raycast_closest_with` (nearest box the segment enters), and `visit_raycast`
  (visit hits in nondecreasing entry-`t` order with early exit). Available on
  every f64 index and zero-copy view. The SIMD indexes evaluate the slab test
  four (`wide`) or eight (AVX-512) children at a time, with a masked path that
  keeps axis-parallel rays exact on box faces.

### Nearest Neighbors
- Add box-query nearest-neighbor search: `neighbors_of_box`,
  `neighbors_of_box_within`, `neighbors_of_box_into`, `neighbors_of_box_with`,
  and `visit_neighbors_of_box`. Distance is the box-to-box gap, so items
  overlapping or touching the query box rank first at distance zero. Available
  on all f64 indexes and views.

### Performance
- Extend the covered-range fast path to the owned SIMD `visit` traversals (2D
  and 3D), matching the search paths and byte-view visitors.
- Prefetch the next stacked node in the default scalar range search (`Index2D`
  and `Index3D`), a consistent ~3-5% range-query speedup.

## [0.4.3](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.4.2...psi-v0.4.3) - 2026-06-09

### Performance
- Speed up covered range queries by collecting fully contained subtrees directly
  instead of testing every item.
- Apply the covered-range fast path across scalar indexes, SIMD indexes,
  zero-copy SIMD views, and `f32-storage` variants.
- Add full-extent shortcuts for 2D views and SIMD scalar search paths.
- Keep conservative `f32-storage` searches semantically unchanged; exact f32
  searches still re-check candidates.

### Documentation
- Add large-window range search benchmark results to the README.

## [0.4.2](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.4.1...psi-v0.4.2) - 2026-06-08

### SIMD
- Update SIMD comparisons for `wide` 1.5.

### Documentation
- Add README notes for AI usage and prior art.
- Clarify the live WASM demo link.

### WASM Demo
- Publish the interactive demo through GitHub Pages.

## [0.4.1](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.4.0...psi-v0.4.1) - 2026-06-05

### API
- Add opt-in `f32-storage` SIMD indexes for compact coordinate storage.
- Add exact range and KNN callbacks for `f32-storage` indexes using
  caller-owned `f64` boxes.

### Binary Format
- Document the packed spatial index binary format.
- Add distinct f32 box layout flags for `f32-storage` indexes.

### WASM
- Add the interactive WASM demo for 2D and 3D searches.
- Add 3D depth slicing, depth coloring, and an interactive depth legend.
- Tighten demo controls, query overlays, status bar, and wrapper helpers.

### Benchmarks
- Add f32-vs-f64 storage benchmarks for range queries and KNN.

### Documentation
- Document f32 storage trade-offs, exact query APIs, and benchmark guidance.

### Examples
- Add an f32 exact-query example.

### Tests
- Add f32 storage coverage for range search, exact range search, KNN,
  persistence, and views.
- Add proptest search and persistence robustness checks
- Rustfmt proptest files

## [0.4.0](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.3.3...psi-v0.4.0) - 2026-06-03

### API
- Return `BuildError::TreeTooLarge` instead of panicking when a requested tree
  layout cannot fit in memory.

### Benchmarks
- Move internal performance tools out of the published examples and into a
  local benchmark tools package.

## [0.3.3](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.3.2...psi-v0.3.3) - 2026-06-03

### Geometry
- Add point box constructors
- Share box accumulator helpers

### Documentation
- Add docs.rs feature badges and verify the docs.rs build
- Clarify query API guidance

### Lint
- Require SAFETY comments on all unsafe blocks

## [0.3.2](https://github.com/Filyus/packed_spatial_index/compare/psi-v0.3.1...psi-v0.3.2) - 2026-06-02

### SIMD

- Add zero-copy SIMD views

### Documentation

- Clarify release-plz release flow
- Document environment approval setup
- Fold tag fallback into first release
- Reorder release guide sections

### Build, CI, and Packaging

- Add safe release-plz draft workflow
- Make release-plz dry run preview only
- Run semver checks in release-plz workflow
- Simplify release workflows
- Clarify workflow names
- Use action-oriented workflow names
- Rename prepare workflow file
- Use lowercase manual run names
