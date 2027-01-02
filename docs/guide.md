# Guide

Practical recipes and configuration. For the per-method API reference, see
[docs.rs](https://docs.rs/packed_spatial_index).

## Choosing a query method

Start from the answer you want, not from the query shape. The table below names
the method for each need; the notes after it explain the reasoning.

| I need | Use | Instead of |
| --- | --- | --- |
| A `bool` — "is anything in this box?" | `any(query)` — stops at the first hit, allocates nothing | `!search(query).is_empty()`, which collects every hit first |
| Any one hit | `first(query) -> Option<usize>` | `search(query).first().copied()` |
| Just how many hits there are | `count(query)` — counts during the traversal, allocates nothing | `search(query).len()`, which builds a `Vec` to throw away |
| Roughly how many, before paying for the query | `estimate_count(query, stop_level)` (on all `f64`, `f32`, and streaming frontends) — an exact `[lower, upper]` bracket from node boxes plus a point estimate; on a streaming reader, free of reads at or above `directory_floor()` | running `count` and hoping it is cheap |
| Every hit, one call, simplest code | `search(query) -> Vec<usize>` | — |
| Every hit in a hot loop, no reallocation | `search_into(query, &mut vec)` (your `Vec`, cleared per call) or `search_with(query, &mut workspace)` (a reusable `SearchWorkspace`, returns a `&[usize]`) | `search`, which allocates a fresh `Vec` per query |
| To stop part-way through the hits | `search_iter(query)` on the owned `f64` indexes — a lazy iterator, so `.take(k)` / `.find(..)` end the traversal — `visit` returning `ControlFlow::Break`, or `try_visit` / `try_search_region_each` on streaming readers (stops callback emission and `max_items` charging after the coalesced BFS wave) | collecting everything and then breaking |
| To classify hits without re-testing items from covered subtrees | `search_region_each_covered(region, \|id, covered\|)` — passes `covered = true` when an ancestor node already passed `contains_box` | calling `region.contains_box` on every yielded item |
| Exact `count` / `sum` / `min` / `max` / `mask` over a box or region | `aggregate(box)` / `aggregate_region(region)` on any `f64` or `f32` index built with `aggregate_scalar` / `aggregate_mask` — folds covered subtrees in O(1) | `search` followed by a manual fold |
| To prune or bulk-accept subtrees by both bounds and scalar/mask attributes | `search_with_aggregates_each(\|bounds, agg\| -> NodeDecision, \|id, covered\|)` on any `f64` or `f32` index with aggregates (`Prune` / `Descend` / `AcceptAll`) | spatial `search` followed by per-item attribute filtering |
| To take whole subtrees as one unit — one prebuilt stand-in per group, one run of records | `visit_nodes(\|node\| -> NodeStep)` on the `f64` owned indexes and views (`Index2D` / `Index3D`, `Index2DView` / `Index3DView`) — each node with its box and leaf-rank range, no aggregate columns needed; see [Taking a subtree by its leaf range](#taking-a-subtree-by-its-leaf-range) | storing ranks in `aggregate_scalar` to rebuild the range from a node's min |
| To fold or aggregate hits (sum, min, push elsewhere) | `visit(query, ..)` | `search` followed by a loop |
| The *k* nearest to a point | `neighbors` / `neighbors_within` / `neighbors_into` / `neighbors_with` / `neighbors_each` / `neighbors_each_with` — same alloc-vs-buffer choice as above. `neighbors_within` adds a distance cap to the *k*; when there is no *k*, use `search_within` below, which skips the heap and the sort | sorting search results by distance |
| The *k* nearest under my own distance (lon/lat, weighted, …) | `neighbors_metric(..)` with a `\|box\| -> f64` lower bound — `haversine_distance_2d` ships for geographic data | — |
| Every hit near-to-far, or just the nearest *N* in a frustum | `search_ordered(region, key, max_results, max_key)` / `search_ordered_each` / `search_ordered_each_with` with `view_depth_3d` as the key — the traversal ends at the budget | `search(region)` and then sorting the hits |
| The object under a click, in "on the ray first, near-to-far" order | `search_pick(region, ray, max_results)` / `search_pick_each` — a lexicographic (perpendicular distance², entry `t`) key that a single scalar cannot express; `search_pick_into` / `search_pick_with` reuse the buffers | `search(region)` plus a manual sort, or `search_ordered` whose flat key ties every box the ray passes through |
| The *k* heaviest (largest, most important) items in a window | `search_heaviest(region, k)` / `search_heaviest_each` over the `aggregate_scalar` column — best-first on the per-node max (a sweep and a select on small windows), ties by item index; see [The heaviest *k* in a region](#the-heaviest-k-in-a-region) | `search(region)` and then sorting the hits by weight, or `search_ordered`, whose key never sees the stored max |
| The *k* nearest to a **box**, not a point | `neighbors_of_box` and its `_within` / `_into` / `_with` / `_each` / `_each_with` forms | — |
| Hits along a ray, or the closest one | `raycast` / `raycast_into` / `raycast_with` / `raycast_each` / `raycast_each_with`, and `raycast_closest` when only the nearest *box* matters | — |
| Whether a ray is blocked at all (shadow ray, line of sight) | `raycast_any(ray)` for a box-level test (stops at the first box the segment enters, no priority queue), or a custom `Overlaps3D` ray region + `visit` / `search_region_each` returning `ControlFlow::Break` on the first exact hit (see [Exact shadow rays](#exact-shadow-rays)) | `!raycast(ray).is_empty()`, which collects every hit, or `raycast_each`, which pays for ordering that a shadow ray does not need |
| All overlapping pairs between two indexes | `join` / `join_each` (`pairs` within one index) | a query per item |
| Everything within a distance of one place, no *k* | `search_within(query, max_distance)` / `search_within_into` / `search_within_each` / `search_within_any` / `count_within` (on all `f64` and `f32` frontends) — unordered, unlike `neighbors_within` | `search` on a `max_distance`-inflated box and then filtering the hits, or `neighbors_within` with a huge `k` |
| The single closest pair, with no distance to guess | `closest_pair()` within one index, `closest_pair_to(&other)` between two | `join_within` with a guessed `max_distance`, widened until it is non-empty |
| The *k* closest pairs, nearest first — near-duplicates, matching two datasets | `closest_pairs(k)` / `closest_pairs_to(&other, k)` plus `closest_pairs_within` / `closest_pairs_to_within` to cap the distance too | `join_within` with a guessed `max_distance` and then sorting the pairs |
| All pairs within a distance — "within 500 m", not "intersecting" | `join_within` / `join_within_each` (`pairs_within` within one index, `anti_join_within` for the unpaired items, `pairs_within_components` for groups) | joining indexes of `max_distance`-inflated boxes and filtering |
| Candidates along a moving box's path | `search` the enclosing box of both endpoints, then [test the motion](#moving-a-box) | assuming every candidate touches the moving box |
| Everything on one side of a line or plane (a cross-section cut) | `search(&HalfSpace2D::new(..))` / `search(&HalfSpace3D::new(..))` — the region is unbounded, so there is no bounding box to pre-filter with | `search` on a hand-clipped box plus a filter |
| What a thick ray touches (picking tolerance in world units) | `search(&Capsule2D::new(a, b, r))` / `search(&Capsule3D::new(a, b, r))` | `search` on the segment's bbox grown by `r` plus a per-hit distance filter |
| What a sensor cone / spotlight sees | `search(&Cone3D::try_new(..)?)` | `search` on the cone's bounding box plus a per-hit cone test |
| To query bytes I already have, with no build step | `Index2DView::from_bytes` / `Index3DView` — the same query surface, zero-copy | loading into an owned index |
| To query a file I do not want to download | `StreamIndex2D` / `StreamIndex3D` over a `RangeReader` | fetching the whole index |
| That file behind a CDN, or read from a browser | `StreamLimits::align_bytes` so the CDN caches the same block ranges for every query; `Access-Control-Max-Age` and `Expose-Headers: Content-Range, ETag` on the bucket — see [Streaming](persistence.md#streaming-out-of-core--remote) and [CORS preflight](persistence.md#cors-preflight-for-browser-range-reads) | exact ranges that never repeat in the CDN's cache; a preflight `OPTIONS` before every range read |
| The per-item blob back, not just the id | `payload(id)` / `search_payloads(query)` on a view, or `search_payloads` on a streaming reader | a side table keyed by id |
| Exact answers from an `f32` index | `search_exact` / `neighbors_exact`, passing your own `f64` boxes | trusting the conservative superset |
| To index fewer than ~100 boxes, or query fewer than ~50 times | a plain loop over your own `Box2D`s | building an index — see the crossovers below |

`any`, `first`, `count`, `search_into`, `search_with` and `visit` all exist on the `f64`
frontends — owned, SIMD and the zero-copy views alike — so a tight loop there
never has to fall back to `search`. Two exceptions: `search_iter` is on the owned
`f64` `Index2D` / `Index3D` only, and the scalar `Index2DF32` / `Index3DF32`
carry `any` / `first` / `count` / `visit` but not the buffer-reusing
`search_into` / `search_with` (the `SimdIndex*F32` frontends have those). The
streaming readers carry `count` too, as `count(query) -> Result<usize, _>`,
alongside `count_region` for the shape queries (and the `_async` twins under the
`async` feature).

### How the names are built

The operation leads, the way you want the answer trails. Once you know the
operation you can predict the rest:

| suffix | you get |
| --- | --- |
| none | a fresh `Vec` |
| `_into` | your `Vec`, cleared and refilled |
| `_with` | your workspace, returning a borrowed slice |
| `_iter` | a lazy iterator |
| `_each` | a callback per hit, returning `ControlFlow` |
| `_any` | a `bool`, stopping at the first hit |
| `_first` | the first hit, then stop |

So `search_within` collects, `search_within_each` calls you back,
`search_within_any` answers yes or no, and the same endings follow `neighbors`,
`raycast`, `search_ordered`, `join` and the rest. `_into` and `_with` are the
two ways to bring your own buffer: `_into` takes a `Vec` you own, `_with` takes
a workspace that also holds the traversal's own scratch, which is why it is the
faster of the two on queries that return a lot.

`count` and `count_within` sit outside the table because the tree answers them
from node summaries instead of enumerating hits.

The plain overlap query is the one exception, and it is a deliberate one: it has
no operation word for a suffix to trail, so its modes are spelled alone —
`search`, `search_into`, `search_with`, `search_iter`, `visit`, `any`, `first`,
`count`. The mode leads only where there is no operation to name.

`_with_<noun>` is a different thing from the `_with` mode, and the noun is what
tells them apart: `to_bytes_with_payloads` attaches the blobs,
`open_with_limits` attaches a read budget.

Why the distinctions matter:

- **`search` allocates; the alternatives do not.** Every `search` call returns a
  fresh `Vec`, so a query in a hot loop pays an allocation per call even when the
  result is one number or a `bool`. `search_into` reuses a `Vec` you own,
  `search_with` / `neighbors_with` reuse a `SearchWorkspace` / `NeighborWorkspace`,
  and `any` / `first` / `count` / `visit` never build a result buffer at all.
- **Short-circuiting is a traversal property, not a filter.** `any`, `first`,
  `visit`-with-`Break` and `search_iter` end the descent early, so they skip the
  subtrees a collected result would have walked. Collecting first and then
  breaking out of a loop over the results saves nothing.
- **`search_iter` is genuinely lazy.** It holds an O(depth) stack and descends on
  demand, so `.next()` / `.take(k)` / `.find(..)` stop mid-traversal with no
  result `Vec`. Unlike the others it is only on the owned `f64` indexes.
- **`count` is not `search(..).len()`.** It counts inside the traversal, so no
  result buffer is built; on a streaming reader it is fallible like every other
  query there, and it charges the same read budget as `search`.
- Use `search_exact` / `neighbors_exact` on the `f32` indexes for exact results
  from compact storage; prefer the `f64` indexes for exact queries with many
  hits.
- Scan, scalar index, or SIMD index? Measured crossovers (uniform 2D boxes, a
  Zen 5 laptop unless named — treat as orders of magnitude, not exact):
  - **Below ~100–130 boxes**, a plain linear scan over your own `Box2D`s beats an
    index *per query* — the traversal's fixed overhead doesn't pay off yet.
  - **Building an index amortizes after ~50–120 queries** over the same box set
    (for a few hundred boxes and up); for fewer queries than that, or under ~100
    boxes, just scan. Above the crossover the index pulls away fast — at 1M boxes
    it answers a window query ~30–50× faster than a scan.
  - **`SimdIndex*` over the scalar `Index*`** depends on the CPU more than
    anything else here. On a **Zen 5** laptop (AVX-512 on 256-bit datapaths)
    range queries ran up to ~**1.9×** faster across 100k–1M boxes, holding on
    large 3D windows and fading on large 2D ones as the index grows. A server
    **Zen 5** (AVX-512 at full width) gives ~1.8× on small 2D windows and ~1.5×
    on large ones, a **Zen 4** ~1.6× and ~1.35×. The AVX2 tier on a **Zen 3**
    gives ~1.25× on small windows and ~1.05× on large. On an aarch64
    **Neoverse N2** the portable NEON tier stayed within 10% of the scalar index
    either way. A window that covers the whole index is a tie everywhere, since
    both copy the covered range. The tier is picked at runtime
    (`AVX-512 → AVX2 → SSE2` on x86, the AVX2 tier emulating the compress with a
    [left-pack](internals/simd.md)); `-C target-cpu=native` (see
    [performance.md](performance.md#build-flags)) additionally widens the scalar
    autovectorization. Per window and per machine:
    [performance.md](performance.md#the-four-range-search-frontends-by-cpu).

## Coverage matrix

Which query each index type answers. `✓` available, `✗` not, `*` a conservative
superset over outward-rounded `f32` boxes (refine with the `*_exact` family).
"Payload" is attaching (`write`) or returning (`read`) a per-item blob;
"Streaming" is answering queries over a `RangeReader` without loading the whole
file; `search_iter` is the lazy iterator form of range search.

| Index type | Range | Region shapes | Ordered region | Point kNN | Box kNN | Raycast | Join | Payload | `search_iter` | Streaming |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| `Index2D` / `Index3D` (f64) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | write | ✓ | ✗ |
| `Index2DView` / `Index3DView` (f64) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | read | ✗ | ✗ |
| `SimdIndex2D` / `SimdIndex3D` (f64) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| SIMD views (f64) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| `Index2DF32` / `Index3DF32` (f32) | ✓* | ✓* | ✓* | ✓* | ✗ | ✓* | ✗ | write | ✗ | ✗ |
| `SimdIndex2DF32` / `SimdIndex3DF32` (f32) | ✓* | ✓* | ✓* | ✓* | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `StreamIndex2D` / `StreamIndex3D` (and `…F32`) | ✓ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | read | ✗ | ✓ |

Aggregates (`aggregate(query)`, `aggregate_region(region)`, and
`search_with_aggregates_each(decide, visitor)` over the `AGGR` chunk) ride all
in-memory and view frontends — both **f64** and **f32** (`Index2D`/`3D`,
`SimdIndex2D`/`3D`, `Index2DF32`/`3DF32`, `SimdIndex2DF32`/`3DF32`, and their
views); the streaming readers skip the chunk and answer without it. A window
covering the whole extent is one root summary; see
[the API map](api.md) for the build-time `aggregate_scalar` / `aggregate_mask`
columns.

`count` has no column because it would be a column of `✓`: every row above
answers `count(query)`, including the streaming readers, where it is fallible
like their other queries (`count(query) -> Result<usize, _>`).

"Region shapes" is the 2D triangle and convex-polygon and the 3D frustum query.
On `Index2D` / `Index3D` and their views they ride the ordinary `search` / `any`
/ `first` / `count` / `visit`, which take borrowed region geometry as well as a
box. On SIMD and `f32` frontends they are a parallel family — `search_region` /
`search_region_into` / `search_region_each` / `search_region_each_covered` /
`search_region_any` / `search_region_first` / `count_region` — so that the `Box`
entry points keep their specialized kernels. Streaming readers offer a
[smaller set of region methods](persistence.md#streaming-query-methods),
including payload queries and visitors with early exit.
`search_region_each_covered` is also
exposed on `Index2D` / `Index3D` and their views, passing `(index, covered)` so
visitors classifying items can skip per-item containment tests whenever an
ancestor node already passed `contains_box`. On the `f32` frontends the shape is tested
against the stored box widened back to `f64`; it was rounded outward, so the
answer is the same conservative superset those types return everywhere else.

The empty cells are intentional, not gaps to fill:

- Streaming covers range and region search (with payloads). kNN, raycast and
  `search_ordered` use a best-first traversal, and what rules it out is **round
  trips, not bytes**. The level-order descent fetches a whole level at once and
  the async path issues that level's reads concurrently by default, so a query costs a
  handful of *dependent* waves however many reads it makes; a heap cannot name
  the node to open next until the previous node's boxes have arrived, so each of
  its reads is its own wave. Measured on 1M boxes with a frustum holding ~160k of
  them: the region query is 433 reads in 4 waves, while a best-first descent
  budgeted to 100 items is ~132 reads in ~132 waves — a fraction of the bytes and
  thirty times the latency. Load those with a view or an in-memory index. (The
  in-memory and `f32` indexes serialize the files that `StreamIndex*` reads.) An
  ordered *result* is still available over a stream, just not through a heap —
  see [top-k over a stream](#top-k-over-a-stream). Waves are also what
  `serialize().interleaved()` buys: it puts each node's child pointer in the box
  record, so a level costs one fetch instead of two dependent ones (4 waves -> 2
  for the query above), at a similar read count and the same file size. It costs
  bytes on wide queries, which can no longer fetch a covered subtree's ids
  without its boxes.
- The ordered region query is a scalar descent on every frontend, SIMD included:
  a heap yields one node at a time, so there is nothing for a wide kernel to
  test in parallel. It is on the SIMD and `f32` types so the query is available
  where your index already lives, not because it is faster there.
- The `f32` indexes answer range, point-kNN, and (scalar only) raycast as a
  conservative superset; refine with the `*_exact` family against your own `f64`
  boxes. The scalar types raycast with `raycast`, `raycast_into`, `raycast_any`
  and `raycast_each`; there is no `raycast_closest`, because the nearest rounded
  box need not be the nearest original one. Walk `raycast_each` and refine. The
  SIMD `f32` frontend carries no payload and no raycast; the compact
  mesh-BVH story uses the scalar `Index3DF32` (AABBs from `from_triangles`,
  triangles as the payload).
- Payload read lives on the byte views and `StreamIndex*`, not the owned or SIMD
  indexes: an owned index returns ids into your own data, so attach a per-item
  blob at serialize time and read it back through a view or streamed.

## Query by a triangle (2D)

`Index2D` answers a triangle region query through the generic overlap API:
`search(&tri)` / `search_into(&tri, ...)` (collect),
`any(&tri)` (boolean, short-circuits), and
`visit(&tri, ...)` (fold without collecting). Each returns the
items whose box overlaps the triangle's filled area — the bounding-box corners
the triangle misses are rejected during the traversal.

```rust
# use packed_spatial_index::{Index2DBuilder, Box2D, Triangle2D};
# let mut b = Index2DBuilder::new(2);
# b.add(Box2D::new(0.2, 0.2, 0.3, 0.3));
# b.add(Box2D::new(9.0, 9.0, 9.5, 9.5));
# let index = b.finish()?;
let tri = Triangle2D::new([0.0, 0.0], [10.0, 0.0], [0.0, 10.0]);
assert_eq!(index.search(&tri), vec![0]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

Prefer this to `search(tri.aabb())` filtered by hand. It is both tighter and
faster: in a 200k-box field it rejects roughly 2× (fat triangle) to 7× (sliver)
of the bounding-box hits, and runs ~2.5×–5× faster than collect-then-filter —
internal nodes are pruned with a cheap box-vs-bbox test, subtrees fully inside
the triangle are accepted whole without per-item tests, and the full
triangle-AABB separating-axis test runs only at boundary leaves.
`any(&tri)` is the exact-culling analogue of `any`. The same methods
are on the zero-copy `Index2DView`, so you can run triangle queries straight
over serialized bytes.

## Query by a convex polygon (2D)

`Index2D` also answers an arbitrary **convex polygon** region query — the N-gon
generalization of the triangle query via `search(&poly)` /
`search_into(&poly, ...)` (collect), `any(&poly)` (boolean,
short-circuits), and `visit(&poly, ...)` (fold).
A four-vertex polygon is a 2D view frustum / FOV trapezoid; any convex shape
works.

```rust
# use packed_spatial_index::{Index2DBuilder, Box2D, ConvexPolygon2D};
# let mut b = Index2DBuilder::new(2);
# b.add(Box2D::new(1.0, 1.0, 2.0, 2.0));
# b.add(Box2D::new(0.0, 5.0, 0.5, 5.5));
# let index = b.finish()?;
// A trapezoid: a 2D camera frustum seen from above.
let trapezoid = ConvexPolygon2D::new(vec![
    [0.0, 0.0], [10.0, -4.0], [10.0, 8.0], [0.0, 3.0],
]);
assert_eq!(index.search(&trapezoid), vec![0]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

The test is exact (a separating-axis test over the box's two axes and the
polygon's edge normals), so the result is precisely the boxes the polygon's
filled area overlaps. Two wins over `search` on the polygon's bounding box,
measured in a 200k-box field:

- **Tighter:** ~1.5x fewer hits for a near-round polygon (hexagon/octagon), up to
  ~4.6x for a narrow trapezoid — the win tracks how much slimmer the shape is
  than its bounding box.
- **Faster anyway:** `search(&poly)` beats collecting `search(bbox)` and
  filtering by hand by **~2.2x even for the round octagon** (its weakest
  selectivity case) and up to **~13x for a wide trapezoid** — internal nodes are
  pruned with the polygon test and subtrees fully inside are accepted whole,
  instead of materializing the whole bounding-box result and filtering every box.

For triangles, use `Triangle2D` with `search(&tri)` rather than
representing the same shape as a three-vertex polygon. The same generic overlap
methods are also on the zero-copy `Index2DView`. Convex polygon winding is
computed relative to the first vertex, so a large coordinate offset does not
erase a small polygon's area.

## Slices, thick rays, and cones

Three more region shapes ride the same `search(&shape)` machinery:

- [`HalfSpace2D`](https://docs.rs/packed_spatial_index/latest/packed_spatial_index/struct.HalfSpace2D.html)
  / [`HalfSpace3D`](https://docs.rs/packed_spatial_index/latest/packed_spatial_index/struct.HalfSpace3D.html)
  — everything on one side of a line or plane: the BIM / medical / geology
  cross-section cut. The region is **unbounded**, so there is no bounding box a
  caller could pre-filter with; the two-corner sign test prunes nodes and
  accepts fully-inside subtrees. A cut that keeps only a corner slice of the
  index runs in microseconds where a scan takes its own share of the index
  (measured ~260x faster than a scan at a ~0.1% cut on 1M boxes); a cut that
  keeps a third or more of the data is answered about as fast by a plain scan —
  pick by the cut's size, as with any other query.
- [`Capsule2D`](https://docs.rs/packed_spatial_index/latest/packed_spatial_index/struct.Capsule2D.html)
  / [`Capsule3D`](https://docs.rs/packed_spatial_index/latest/packed_spatial_index/struct.Capsule3D.html)
  — a segment thickened by a radius: a thick ray, or world-unit picking
  tolerance. The box test is a closed-form segment-to-box distance with derived
  conservative `f64` rounding bounds (`segment_box_gap_squared_bounds` returns
  both `(lower, upper)` with `lower(parent) <= upper(child)` for nested boxes).
  The calculation rescales large coordinates by a power of two before forming
  the quadratic coefficients. Region search took 0.29–0.61 ms per query at
  radii from 0.5 to 50 units on 1M boxes in the pinned benchmark.
- [`Cone3D`](https://docs.rs/packed_spatial_index/latest/packed_spatial_index/struct.Cone3D.html)
  — a solid sensor-FOV / spotlight cone (`try_new` validates the axis, the
  half-angle and the height). The box test is exact up to floating point: after
  cheap early outs (a corner inside, the axis through the box, the axis too far
  for the radius at the box's top), it solves the KKT curve
  `q_i(s) = clamp(apex_i + s·axis_i, lo_i, hi_i)` in closed form over its ≤ 6
  piecewise-quadratic intervals. The slab crossings determine each interval's
  active axes, including constant-height intervals at the caps. Region search
  took 0.093 ms per query at a 5.7° aperture and 0.285 ms at 34° on 1M boxes.

See [Region and geographic distance kernels](performance.md#region-and-geographic-distance-kernels)
for the benchmark comparisons.

All three answer the full region family — `search` / `count` / `any` / `first`
/ `visit` on the owned `f64` indexes and views, the `*_region` spellings on the
SIMD and `f32` frontends.

## Exact closest hit on a mesh

The index stores boxes, so `raycast_closest` answers with the nearest **box**
the ray enters, not the nearest triangle. For a mesh the exact test is yours —
`Ray3D::closest_triangle` (or `Ray3D::closest_triangle_watertight` when you
need watertight shared edges, `min_t`, barycentrics, or backface culling) over
the candidates, with the triangles carried as a fixed-width payload (see [Keep
payloads outside the index](#keep-payloads-outside-the-index)). The watertight
kernel uses an inclusive ray interval and rescales overflowing projected edge
functions before evaluating the hit.

The obvious way to spend those candidates is the expensive one: collect every
box the ray crosses over the whole segment, then test them all. Instead, walk
them in order and stop. `raycast_each` visits candidates by nondecreasing box
entry `t`, a box is entered at or before the geometry inside it, so the same
lower-bound rule as [Where the narrow phase
stops](#where-the-narrow-phase-stops) applies:

```rust,ignore
let mut best: Option<(usize, f64)> = None;
index.raycast_each(ray, |id, entry_t| {
    // Every remaining candidate enters no earlier than this one.
    if best.is_some_and(|(_, t)| entry_t > t) {
        return ControlFlow::Break(());
    }
    if let Some(hit) = ray.closest_triangle(&[triangles[id]]) {
        if best.is_none_or(|(_, t)| hit.t < t) {
            best = Some((id, hit.t));
        }
    }
    ControlFlow::Continue(())
});
```

The answer is identical and the work is not. Measured on 200k random triangles
with rays crossing the scene's whole depth, against collecting and testing
everything: **1.3x** faster at 7 candidates per ray, 3.8x at 32, 7.1x at 129,
9.6x at 512 and **12.8x** at 2013 — because at the densest the ordered walk runs
the exact test on 26 of those 2013 boxes. From about 30 candidates per ray up it
is also faster than the unordered broad phase *alone*, which never touches a
triangle, because it never finishes the traversal.

Ordering is not free: `raycast_each` is best-first over a priority queue where
`raycast` is a depth-first stack sweep, which costs 1.3-2.7x per candidate
walked, growing with density. Below roughly **five candidates per ray** that tax
is larger than the narrow phase it saves and collecting everything is the right
shape. `examples/raycast_mesh.rs` runs the ordered form end to end;
`benches/paired_raycast_prune.rs` is where the numbers come from.

### Exact shadow rays

`raycast_any(ray)` descends depth-first with no priority queue, but it stops at
the first **box** the segment enters rather than testing the geometry inside.
When you need an exact occlusion test (shadow ray, line of sight against
triangles), ordering does not matter either — you want depth-first traversal
with early exit on the first exact hit.

Wrap the ray segment in a type implementing `Overlaps3D` (or `Overlaps2D`) and
pass it to `visit` (or `search_region_each` on SIMD / `f32` frontends),
returning `ControlFlow::Break(())` on the first narrow-phase hit:

```rust,ignore
struct ShadowRay(Ray3D);

impl Overlaps3D for ShadowRay {
    fn overlaps_box(&self, b: Box3D) -> bool {
        self.0.intersects_box(b)
    }
}

let occluded = index
    .visit(&ShadowRay(ray), |id| {
        if exact_hit(id, ray) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    })
    .is_break();
```

This keeps the depth-first stack speed of `raycast_any` while running your
exact predicate on each candidate leaf.

### Exact kNN over triangles or segments

The same lower-bound rule applies to nearest-neighbor queries over arbitrary
geometry (triangles, segments, curves) whose bounding boxes live in the index.
`neighbors_each` yields `(id, box_d2)` in nondecreasing squared box distance,
which never exceeds the squared distance to the geometry inside the box:

```rust,ignore
// Nearest single primitive (k = 1):
let mut best: Option<(usize, f64)> = None;
index.neighbors_each(query, |id, box_d2| {
    if best.is_some_and(|(_, d2)| box_d2 > d2) {
        return ControlFlow::Break(());
    }
    let d2 = exact_distance_squared(id, query);
    if best.is_none_or(|(_, b)| d2 < b) {
        best = Some((id, d2));
    }
    ControlFlow::Continue(())
});
```

For `k > 1`, hold the best `k` exact `(d2, id)` pairs in a small max-heap and
return `ControlFlow::Break(())` once the heap has `k` entries and `box_d2`
exceeds its top distance.

## Frustum culling (3D)

`Index3D` answers a view-frustum query through the generic overlap API:
`search(&frustum)` / `search_into(&frustum, ...)` (collect),
`any(&frustum)` (boolean, short-circuits), and
`visit(&frustum, ...)` (fold without collecting). Build a
[`Frustum3D`] from six
inward-pointing planes, or from a row-major view-projection matrix via
`Frustum3D::from_view_projection` (column-major engines pass the transpose).

```rust
# use packed_spatial_index::{Index3DBuilder, Box3D, Frustum3D, ClipSpaceZ};
# let mut b = Index3DBuilder::new(1);
# b.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
# let index = b.finish()?;
let identity = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
let frustum = Frustum3D::from_view_projection(identity, ClipSpaceZ::NegOneToOne); // OpenGL clip cube
assert_eq!(index.search(&frustum), vec![0]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

The query is **conservative**: it returns every box inside or crossing the
frustum and may include a few that lie just past an edge or corner (the standard
p-vertex test), but never drops a visible box. That is what culling wants — an
extra box is cheap to reject downstream; a missing one is a hole in the frame.
Prefer it to `search` over the frustum's bounding box: in a 200k-box scene it
returns ~2x-4x fewer boxes and runs ~3x-14x faster (the slanted sides prune
internal nodes, and subtrees fully inside the frustum are accepted whole). It is
also *more* correct than a hand-rolled bounding-box-plus-filter, which can miss
boxes the conservative test accepts just outside the frustum's tight bbox. The
same generic overlap methods are on the zero-copy `Index3DView`.

### Oriented boxes and tetrahedra

Any convex region with up to six faces is a [`Frustum3D`]: pass its inward
planes `[a, b, c, d]`, where a point is inside when `a*x + b*y + c*z + d >= 0`.
An oriented box has exactly six; a tetrahedron has four, so repeat two of them.

```rust
# use packed_spatial_index::{Index3DBuilder, Box3D, Frustum3D};
# let mut b = Index3DBuilder::new(2);
# b.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
# b.add(Box3D::new(3.0, -3.0, 0.0, 3.5, -2.5, 1.0));
# let index = b.finish()?;
/// A box at `center` with orthonormal `axes` and half-sizes `half`.
fn oriented_box(center: [f64; 3], axes: [[f64; 3]; 3], half: [f64; 3]) -> Frustum3D {
    let mut planes = [[0.0; 4]; 6];
    for i in 0..3 {
        let n = axes[i];
        let along = n[0] * center[0] + n[1] * center[1] + n[2] * center[2];
        planes[2 * i] = [n[0], n[1], n[2], half[i] - along];
        planes[2 * i + 1] = [-n[0], -n[1], -n[2], half[i] + along];
    }
    Frustum3D::from_planes(planes)
}

// A long thin box turned 45 degrees about z.
let s = std::f64::consts::FRAC_1_SQRT_2;
let axes = [[s, s, 0.0], [-s, s, 0.0], [0.0, 0.0, 1.0]];
let beam = oriented_box([0.0, 0.0, 0.0], axes, [5.0, 0.5, 1.0]);
assert_eq!(index.search(&beam), vec![0]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

The test stays conservative. On 1M boxes it ran 2.8-4.2x faster than an exact
separating-axis test in a custom `Overlaps3D` and returned at most 0.11% extra
boxes.

### Picking (3D)

The frustum need not be the camera's. Narrowed to the few pixels around the
cursor it answers "what is under the click", and widened to a dragged rectangle
it answers rubber-band selection — both by tree traversal, without scanning the
scene. Build the narrowed matrix the way `gluPickMatrix` did, by scaling the
view-projection so the clicked NDC rectangle fills the clip cube, then read the
planes off it with `Frustum3D::from_view_projection`; there is a complete,
compiled example on [`Frustum3D`](https://docs.rs/packed_spatial_index/latest/packed_spatial_index/struct.Frustum3D.html).

What that gives you is the **candidate set**, conservatively: an object just
outside the tolerance may be included, none that belongs is dropped. What it
does not give you is the winner. Results are boxes, in unspecified order, so
picking has a second step and the second step is where the accuracy lives:

- **Nearest along the cursor ray** — `raycast_closest` returns the first box the
  ray enters and the distance to it. For a single-pixel pick with no tolerance
  this is the whole job and the frustum is unnecessary; for a click with a
  radius, the frustum narrows the set and the ray orders it.
- **Nearest to a point in space** — `neighbors` (or `neighbors_metric` for your
  own distance) over the candidates' region, when "closest to where the user
  clicked in world space" is the question rather than "first along the ray".
- **Exact geometry** — the index stores bounding boxes, so a click inside an
  object's box but beside the object itself is a hit here and a miss against the
  real mesh. Any exact test is yours to run over the candidates; for triangle
  meshes `Ray3D::closest_triangle` does it, and the payload can carry the
  triangles (see [Keep payloads outside the index](#keep-payloads-outside-the-index)).

The practical shape is: frustum to narrow, ray or exact test to decide. The
frustum's job is to turn "test every object" into "test the handful the click
could possibly touch".

### Ordered pick

`search_pick(region, ray, max_results)` fuses those two steps into one ordered
query: it returns the frustum's candidates sorted by *squared perpendicular
distance from the ray to the box*, ties broken by the ray's entry parameter
`t` — boxes the ray passes through come before boxes it only grazes, and along
the ray near-to-far. Each [`PickHit3D`] carries both key components; the first
hit is the box the user most likely meant, and with a budget of one the
traversal stops there.

The order is deliberately **lexicographic**. A flat scalar key cannot express
it: ordering by ray distance alone ties every box the ray pierces at 0.0 (measured: ~26% of
top-10 orders wrong, decided by heap accident), and ordering by depth-first
puts a box grazing the pixel edge ahead of the box on the ray (32–46% wrong).
The two-component key gives the reference order on every query tested, and
reaches the first candidate 2–4x faster than collecting the whole frustum and
sorting it. The crossover is the same as any ordered query: past k≈100 in a
dense regime the heap loses to `search` plus a sort. The descent is available
on the owned `Index3D` and the zero-copy `Index3DView`; SIMD frontends keep
`search_ordered` with `view_depth_3d`, whose flat depth key is already
tie-free (no on-ray degeneracy) and correct for render-order culling.

```rust
# use packed_spatial_index::{Box3D, Frustum3D, Index3DBuilder, Point3D, Ray3D};
# let mut b = Index3DBuilder::new(2);
# b.add(Box3D::new(10.0, -0.5, -0.5, 11.0, 0.5, 0.5));
# b.add(Box3D::new(2.0, -0.5, -0.5, 3.0, 0.5, 0.5));
# let index = b.finish()?;
# let origin = Point3D { x: -1.0, y: 0.0, z: 0.0 };
// the clicked pixel's central ray; the direction need not be normalized
let ray = Ray3D::new(origin, 1.0, 0.0, 0.0, 1.0e9);
// half the pixel's angular size (see below), and the near distance
let pixel = Frustum3D::try_from_ray(ray, 0.05_f64.to_radians(), 1.0)?;

let hits = index.search_pick(pixel, ray, 1);
if let Some(hit) = hits.first() {
    // hit.index: the candidate; hit.distance_squared == 0.0 means the ray
    // pierces the box; exact geometry tests belong to the caller.
}
# let _ = hits;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`Frustum3D::try_from_ray` builds that pyramid; a `gluPickMatrix`-style scaled
view-projection through `Frustum3D::from_view_projection` works too, as does
any `Overlaps3D` region. The half-angle is the **half** of the pixel cone's
opening, its angular radius: a box at depth `t` is inside when its
perpendicular offset stays under `t * tan(half_angle)`. From the pixel's full
angular size `delta` pass `half_angle = delta / 2`; from a perspective
projection with vertical FOV `fov` over a viewport `h` pixels tall,
`delta = 2 * atan(2 * tan(fov / 2) / h)`. Dragged-rectangle selection takes
the frustum of the rectangle's corner rays instead; the gluPickMatrix route
keeps the exact screen rectangle.

#### Where the narrow phase stops

The keys are *lower bounds*, and that decides the stopping rule — which is not
"take the first candidate whose geometry the ray actually hits". A box is
entered at or before the geometry inside it, so a candidate further down the
stream can still hold a nearer hit, as long as its `entry_t` is below the best
exact `t` found so far. The rule is therefore:

```rust,ignore
let mut best: Option<(usize, f64)> = None;
index.search_pick_each(pixel, ray, |hit| {
    // Every remaining candidate enters no earlier than this one, so once the
    // box order passes the best exact hit, nothing left can beat it.
    if best.is_some_and(|(_, t)| hit.entry_t > t) {
        return ControlFlow::Break(());
    }
    if let Some(t) = exact_test(hit.index, ray) {
        if best.is_none_or(|(_, b)| t < b) {
            best = Some((hit.index, t));
        }
    }
    ControlFlow::Continue(())
});
```

Boxes the ray misses carry `entry_t == f64::INFINITY`, so they end the scan on
their own the moment a real hit exists. The rule is not picking's: it holds for
any ordered walk whose key is a lower bound, so `raycast_each` and
`search_ordered_each` take the same loop — see [Exact closest hit on a
mesh](#exact-closest-hit-on-a-mesh) for what it is worth there. Picking the *nearest to the cursor*
instead of the frontmost is the same loop with `distance_squared` in place of
`entry_t`. This is where picking actually pays: the break keeps the exact tests
down to the few candidates that can still win, rather than the whole frustum.

For a pick that runs per click — or per pixel of a lasso — `search_pick_with`
takes a `PickWorkspace` and reuses both the result buffer and the priority
queue, so only the first query allocates. `search_pick_into` reuses the results
alone.

`Ray3D::distance_squared_to_box` — the exact, allocation-free lower bound the
key uses for boxes the ray misses — is public, so a custom pick over another
metric can reuse it (and `Ray3D::enter_t` supplies the `t` component).

## Front-to-back region queries

`search(&frustum)` hands back an unordered bag. When you want the near objects
first — a renderer filling z, an occlusion loop, a "draw the closest 500 and
stop" budget — `search_ordered` emits the same set in nondecreasing order of a
key you supply, and `view_depth_3d` is that key for a view direction:

```rust
# use packed_spatial_index::{Box3D, Index3DBuilder, view_depth_3d};
# let mut b = Index3DBuilder::new(3);
# b.add(Box3D::new(20.0, 0.0, 0.0, 21.0, 1.0, 1.0));
# b.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
# b.add(Box3D::new(10.0, 0.0, 0.0, 11.0, 1.0, 1.0));
# let index = b.finish()?;
let eye = [-5.0, 0.0, 0.0];
let forward = [1.0, 0.0, 0.0];
let visible = Box3D::new(-100.0, -100.0, -100.0, 100.0, 100.0, 100.0);

// The two nearest visible objects, near-to-far, without touching the rest.
let closest = index.search_ordered(
    visible,
    |bx| view_depth_3d(eye, forward, bx),
    2,
    f64::INFINITY,
);
assert_eq!(closest, vec![1, 2]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

The key must be an **admissible lower bound**, the same contract
[custom-metric kNN](#geographic-and-custom-metric-knn) asks for: the key of a box
never exceeds the key of any item inside it. `view_depth_3d` satisfies it by
construction (a node box encloses its children, so its minimum depth is no
larger than theirs). So does any "smallest value over the box" score, such as
depth or distance. The key sees only the box, so a weight stored per item is out of
its reach; for that, see [the heaviest *k*](#the-heaviest-k-in-a-region). The direction
need not be normalized: a longer vector rescales the key and any `max_key`
cutoff, never the order.

**Order everything and you lose.** The ordered traversal drives a heap, while
`search` is a depth-first sweep that can emit a wholly contained subtree without
testing it. Measured on 1M boxes with a frustum holding ~160k of them
([performance](performance.md#ordered-front-to-back-region-queries)), ordering
the whole result is ~1.8x slower than `search` plus a sort, while a budget of 100
is ~185x faster, and 10 000 still ~10x. The rule of thumb: reach for
`search_ordered` when something — a budget, a `max_key` cutoff, a
`ControlFlow::Break` — lets the traversal stop; reach for `search` and `sort`
when you genuinely need every hit ordered.

`search_ordered_each` gives the same sequence through a visitor that receives the key
alongside the id, so a renderer can accumulate until its budget is spent and
break. That is also the general **top-k** form: any monotone score whose
box key is an admissible lower bound, such as depth or distance, becomes "the best
`k` by my score" through
`search_ordered(region, score_key, k, f64::INFINITY)`, and the budget stops the
traversal once the `k` are found (for a stored per-item weight, use
[`search_heaviest`](#the-heaviest-k-in-a-region)). Every f64 and `f32` in-memory frontend answers it, SIMD included, though
the descent is scalar everywhere (a heap pops one node at a time). Streaming
readers do not carry the method — a heap costs one round trip per node it opens
— but they can still answer the question it is usually asked for; see below.

### Top-k over a stream

There is no `search_ordered` on `StreamIndex2D` / `StreamIndex3D`, and adding one
would be a mistake: a best-first descent turns a query that costs four dependent
round trips into one that costs a hundred. But "the nearest k in this region" does
not need a heap. Cap the region at a key threshold and the ordinary
level-by-level `search_region` answers it, because the cap prunes internal nodes
for the same reason the region does — a child box lies inside its parent, so its
key is no smaller:

```rust
use packed_spatial_index::{Box3D, Frustum3D, Overlaps3D, view_depth_3d};

struct DepthCapped {
    frustum: Frustum3D,
    eye: [f64; 3],
    direction: [f64; 3],
    max_depth: f64,
}

impl Overlaps3D for DepthCapped {
    fn overlaps_box(&self, b: Box3D) -> bool {
        view_depth_3d(self.eye, self.direction, b) <= self.max_depth
            && self.frustum.overlaps_box(b)
    }
}
```

Pass that to `search_region` and sort the (few) results by the same key. Measured
on the same 1M-box scene, `max_depth` set to the true 100th-nearest key: **75
reads / 0.26 MB in 4 waves**, against 433 reads / 5.4 MB for the uncapped region
query — cheaper on every axis than the region query that ships, and cheaper in
latency than a heap by thirty times.

The one thing this asks of you is the threshold. Start from an estimate and
iterate: run the capped query, and if fewer than *k* items came back, raise the
cap and run it again — each round is another four waves, and one or two rounds is
typical. A useful first estimate costs no I/O at all, since `open` caches the
upper levels: a node's *far*-corner depth is an upper bound on the nearest depth
of anything inside it. Widen generously rather than tightly — an over-large cap
costs bytes, an over-small one costs a whole extra round.

## The heaviest *k* in a region

"The ten largest objects in view", LOD labels, picking by importance: the order
is a weight you store per item, not a distance. Build with
`aggregate_scalar(&weights)` and ask `search_heaviest`:

```rust
use packed_spatial_index::{Box2D, Index2DBuilder};

let mut b = Index2DBuilder::new(5);
b.add(Box2D::new(0.0, 0.0, 1.0, 1.0)); // 0
b.add(Box2D::new(2.0, 0.0, 3.0, 1.0)); // 1
b.add(Box2D::new(4.0, 0.0, 5.0, 1.0)); // 2
b.add(Box2D::new(6.0, 0.0, 7.0, 1.0)); // 3
b.add(Box2D::new(90.0, 0.0, 91.0, 1.0)); // 4, off screen
let areas = [2.0, 8.0, 5.0, 8.0, 100.0];
let index = b.aggregate_scalar(&areas).finish()?;

let screen = Box2D::new(0.0, 0.0, 10.0, 10.0);
// Heaviest first; the tie at 8.0 goes to the smaller index.
assert_eq!(index.search_heaviest(screen, 3), Some(vec![1, 3, 2]));

// Or everything above a threshold, without choosing k.
let mut big = Vec::new();
index.search_heaviest_each(screen, |id, area| {
    if area < 5.0 {
        return std::ops::ControlFlow::Break(());
    }
    big.push(id);
    std::ops::ControlFlow::Continue(())
});
assert_eq!(big, vec![1, 3, 2]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

Every node of the `AGGR` chunk stores the max of its items, an upper bound on
anything below it, so a best-first descent opens a subtree only while its max can
still beat or tie the heaviest item already found. That is the same descent as
kNN with the order flipped and it settles ties the same way: equal weights come
out in ascending item index, so `search_heaviest(region, k)` is a prefix of
`search_heaviest(region, k + 1)`. Items whose weight is NaN are never returned.
The answer is `None` when the index carries no scalar column. Every in-memory
index and view has the method, `f64` and `f32`, scalar and SIMD. On the `f32`
types the region is tested against the stored boxes, which are rounded outward,
so the items ranked are those `search_region` reports.

This is not a `search_ordered` recipe, though it looks like one: that key is a
function of a node's *box* and never sees the node, so it cannot read the stored
max.

**When it wins.** The descent costs about the same whatever the window holds
once it holds well over `k` items and grows with `k`; a plain sweep of the
window costs the same per hit whatever `k` is. So `search_heaviest` estimates
the hits from the region's bounding box (the share of the root it covers, times
the item count) and sweeps instead from 2 up to `10 + 50 * (k - 1)` expected
hits: it collects the window and splits the `k` heaviest off with
`select_nth_unstable`, with the same answer in the same order. Regions without a
bounding box (half-spaces, your own `Overlaps2D` types) always descend and so
does `search_heaviest_each`, whose visitor may stop at the first item before a
sweep would have paid for itself.

On 1M boxes with random weights (`cargo bench --bench paired_heaviest`), the
top 10 of a window holding ~10 000 items took 0.13–0.14 of the time of
`search_into` + `select_nth_unstable` with reused buffers on Zen 3 (EPYC 7763)
and Zen 4 (EPYC 9V74), 0.08 on Neoverse N2; a window of ~30 000 took 0.05 on the
Zens and 0.03 on N2. On ~100 hits, where the descent alone ran 1.4–1.8× the
select, the sweep brings it to 0.82–0.92× on those three and a Xeon (Emerald
Rapids). Under one expected hit the method costs 1.04× (Xeon) to 1.34× (Zen 4)
of a caller's reused-buffer select, for the `Vec` it returns. The descent is fast
when heavy items are spread through the tree. When the heaviest items sit just
outside the window, the node maxes near its edge promise weights the window does
not hold and the descent opens those nodes for nothing.

## Aggregate-guided pruning

When a query needs to prune or bulk-accept subtrees by **both** geometry and
per-item attributes — LOD selection by screen-space size, visibility masks,
range + threshold filters — use `search_with_aggregates_each`. It is available
on every `f64` and `f32` frontend that carries an `AGGR` chunk (owned, SIMD, and
zero-copy views):

```rust
use std::ops::ControlFlow;
use packed_spatial_index::{Box2D, Index2DBuilder, NodeDecision};

let mut b = Index2DBuilder::new(3);
b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
b.add(Box2D::new(2.0, 0.0, 3.0, 1.0));
b.add(Box2D::new(20.0, 0.0, 21.0, 1.0));
let scales = [0.2, 4.0, 10.0];
let index = b.aggregate_scalar(&scales).finish()?;

let window = Box2D::new(0.0, 0.0, 10.0, 10.0);
let mut kept = Vec::new();
index.search_with_aggregates_each(
    |bounds, agg| {
        if !window.overlaps(bounds) {
            return NodeDecision::Prune;
        }
        // Skip whole subtrees whose largest item is still below the threshold.
        if agg.max.is_some_and(|m| m < 1.0) {
            return NodeDecision::Prune;
        }
        // Single-item leaves: let the visitor run the exact per-item test once.
        if agg.count <= 1 {
            return NodeDecision::Descend;
        }
        if window.contains(bounds) && agg.min.is_some_and(|m| m >= 1.0) {
            NodeDecision::AcceptAll
        } else {
            NodeDecision::Descend
        }
    },
    |id, covered| {
        if covered || scales[id] >= 1.0 {
            kept.push(id);
        }
        ControlFlow::<()>::Continue(())
    },
);
assert_eq!(kept, vec![1]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

A few patterns that work well in practice:

- **Put static properties in aggregates, keep per-query state in the visitor.**
  Anything that does not change between queries and reduces to `sum`, `min`,
  `max`, or bitwise `OR` (item scale/LOD radius, weight, priority, layer bits)
  belongs in `aggregate_scalar` / `aggregate_mask`, so `decide` can prune whole
  subtrees with exact bounds (`agg.max`, `agg.min`, `agg.mask`) instead of
  conservative estimates derived from the node's AABB. State that changes every
  frame or every query — dynamic visibility flags, interactive clipping cuts,
  external state tables — should stay outside the index and be checked in the
  leaf visitor by `id`, where a table lookup is already cheap.
- **Let single-item leaves (`agg.count <= 1`) pass through to the visitor.**
  Once a traversal reaches a single item, returning `NodeDecision::Descend`
  avoids running a coarse node-level test right before the visitor inspects the
  item's own geometry and payload anyway.
- **Use `mask` for a second quantized bound when `scalar` is already taken.**
  `aggregate_mask` folds `u64` values by bitwise `OR`. Besides category bits,
  you can encode a second bounded quantity into up to 64 buckets (for example,
  logarithmic scale octaves via `1u64 << bucket`): `mask.trailing_zeros()` and
  `63 - mask.leading_zeros()` then give the subtree's minimum and maximum
  bucket without needing a second scalar column.
- **Why `decide` does not pass an internal `node_index`.** Node positions in
  the flat array are an internal packing detail (dependent on `node_size`, level
  order, and owned vs SoA vs view layout). Built-in aggregates replace external
  per-node tables for static folds across both owned indexes and zero-copy
  views, while cheap per-query filters belong in the leaf visitor. To address
  the items under a node, use its range of leaf ranks, below.

## Taking a subtree by its leaf range

Sometimes a whole subtree should be handled without listing its items: a far
group drawn as one prebuilt stand-in, or records stored in leaf order read as
one run. `visit_nodes` on `Index2D`, `Index3D` and their views shows each node
with its box and the half-open range of leaf ranks under it, and the visitor
answers `NodeStep::Descend` or `NodeStep::Skip`:

```rust
use std::ops::ControlFlow;
use packed_spatial_index::{Box3D, Index3DBuilder, NodeStep};

let mut b = Index3DBuilder::new(1000).node_size(8);
for i in 0..1000 {
    let x = i as f64;
    b.add(Box3D::new(x, 0.0, 0.0, x + 0.5, 1.0, 1.0));
}
let index = b.finish()?;

let (mut groups, mut items) = (Vec::new(), Vec::new());
let _: ControlFlow<()> = index.visit_nodes(|node| {
    let size = node.bounds.max_x - node.bounds.min_x;
    if node.is_leaf {
        items.push(index.leaf_order()[node.leaves.start]);
    } else if size < 0.1 * node.bounds.min_x {
        // Small for its distance from the origin: take the group whole.
        groups.push(node.leaves);
        return ControlFlow::Continue(NodeStep::Skip);
    }
    ControlFlow::Continue(NodeStep::Descend)
});
let grouped: usize = groups.iter().map(|g| g.len()).sum();
assert_eq!(grouped + items.len(), 1000);
# Ok::<(), packed_spatial_index::BuildError>(())
```

- A node comes before its children and siblings come in ascending rank. The
  ranges of the nodes not descended into are disjoint and ascending, and
  together they cover every item, so nothing is lost or repeated.
- A range addresses `leaf_order()` on an owned index and `leaf_ids(range)` on a
  view. Like the order itself, it belongs to one built index, so build data
  keyed by range against that index.
- Use `is_leaf` to recognise an item. The last node of a level can hold a single
  item, so a range of length one does not prove it.
- No aggregate columns are needed. If the index has them,
  `visit_nodes_with_aggregates` also passes each node's `Aggregate`, which
  leaves the scalar free for a real property such as the largest error or
  height under the node.

### A second aggregate column

An index stores one scalar column. Keep any further one beside it in leaf order:
with prefix sums, the total under a covered node is one subtraction. (For a
minimum or maximum, put the column in a segment tree instead.)

```rust
use std::ops::ControlFlow;
use packed_spatial_index::{Box2D, Index2DBuilder, NodeStep};

let mut b = Index2DBuilder::new(1000);
for i in 0..1000 {
    let x = i as f64;
    b.add(Box2D::new(x, 0.0, x + 0.5, 1.0));
}
let index = b.finish()?;
let price = |id: usize| (id % 7) as f64;

// prefix[r] is the sum over the first r leaves.
let mut prefix = vec![0.0];
for &id in index.leaf_order() {
    prefix.push(prefix.last().unwrap() + price(id));
}

let window = Box2D::new(100.0, 0.0, 400.2, 1.0);
let mut total = 0.0;
let _: ControlFlow<()> = index.visit_nodes(|node| {
    ControlFlow::Continue(if !node.bounds.overlaps(window) {
        NodeStep::Skip
    } else if node.is_leaf || window.contains(node.bounds) {
        total += prefix[node.leaves.end] - prefix[node.leaves.start];
        NodeStep::Skip
    } else {
        NodeStep::Descend
    })
});
assert_eq!(total, (100..=400).map(price).sum::<f64>());
# Ok::<(), packed_spatial_index::BuildError>(())
```

On 1M boxes this takes about 1.2x the time of `aggregate` on a built-in column.

### Density tiles

To count items per cell of a screen grid, take every subtree that falls into
one cell as a whole and descend only where a node straddles cells:

```rust
use std::ops::ControlFlow;
use packed_spatial_index::{Box2D, Index2DBuilder, NodeStep};

let mut b = Index2DBuilder::new(1000);
for i in 0..1000 {
    let (x, y) = ((i % 40) as f64, (i / 40) as f64);
    b.add(Box2D::from_point(packed_spatial_index::Point2D::new(x, y)));
}
let index = b.finish()?;

const SIDE: usize = 4;
let extent = index.extent().unwrap();
let cell = |v: f64, min: f64, max: f64| {
    (((v - min) / (max - min) * SIDE as f64) as usize).min(SIDE - 1)
};
let mut tiles = [[0usize; SIDE]; SIDE];
let _: ControlFlow<()> = index.visit_nodes(|node| {
    let n = node.bounds;
    let x = cell(n.min_x, extent.min_x, extent.max_x);
    let y = cell(n.min_y, extent.min_y, extent.max_y);
    let one_cell = x == cell(n.max_x, extent.min_x, extent.max_x)
        && y == cell(n.max_y, extent.min_y, extent.max_y);
    // An item is counted once, in the cell of its lower corner.
    if one_cell || node.is_leaf {
        tiles[y][x] += node.leaves.len();
        return ControlFlow::Continue(NodeStep::Skip);
    }
    ControlFlow::Continue(NodeStep::Descend)
});
assert_eq!(tiles.iter().flatten().sum::<usize>(), 1000);
# Ok::<(), packed_spatial_index::BuildError>(())
```

A 256x256 grid over 1M items took 16 ms this way and 82 ms item by item.

## Estimate before you query

`count` walks to the leaves. `estimate_count` stops above them and answers
from node boxes alone, which a packed tree can do exactly: a node at level
`L` covers `node_size^L` leaves by construction, so the number of items
under any node is known without reading it. The answer is a bracket, and the
bracket is exact whatever the data does:

- `lower` — items under nodes the window contains: guaranteed hits;
- `upper` — items under nodes the window overlaps: the most it can hit;
- `estimate` — `lower` plus, for each node the window's edge cuts, its size
  scaled by the fraction of its box inside the window. This is the one
  assumption, that items spread uniformly inside a node box, and it is the
  only number here that can be wrong.

```rust
use packed_spatial_index::{Box2D, Index2DBuilder};

let mut builder = Index2DBuilder::new(10_000).node_size(16);
for i in 0..10_000 {
    let x = (i % 100) as f64;
    let y = (i / 100) as f64;
    builder.add(Box2D::new(x, y, x + 0.5, y + 0.5));
}
let index = builder.finish()?;

let window = Box2D::new(10.0, 10.0, 60.0, 60.0);
let est = index.estimate_count(window, 1); // never touches a leaf
let exact = index.count(window);
assert!(est.lower <= exact && exact <= est.upper);
assert!(est.nodes_tested < 10_000 / 16); // cheaper than the leaf level
# Ok::<(), packed_spatial_index::BuildError>(())
```

`stop_level` is the lowest level examined, counting up from the leaves. `1`
is the cheapest bracket that still resolves single nodes; `0` examines leaf
boxes and is `count` with a bracket of width zero. Descending further can
only tighten the bracket and never widen it, and `nodes_tested` is the whole
cost, so an estimate can be refined by budget: stop high, and go one level
lower while `spread()` is larger than you can act on.

Where this changes behaviour is the streaming readers. The upper levels are
the directory `open` already cached, so `estimate_count` with a `stop_level`
at or above `directory_floor()` reads nothing: it is a local answer to "is
this window worth its round trips" before the first one is paid, the point of
decision every other streaming query lacks. Async readers (an edge worker over
HTTP ranges) get the same answer from `estimate_count_async`. Below the floor
each level costs one coalesced gather, charged to the read budget exactly like
a search, so the same call is also a budgeted refinement.

The bracket is on boxes, like everything here: `upper` bounds the candidates
a window returns, not the geometries it truly touches, and for lines and
polygons the two differ. And on clustered data the point estimate can sit
anywhere inside the bracket — a node that spans a city and the desert beside
it is scored as if the items were spread across both. Trust `lower` and
`upper`; use `estimate` for what it is.

## Search by distance (radius query)

`search` answers "which boxes overlap this one". `search_within` answers
"which boxes are within 500 m of it" — the same distance the ε-join uses, one
tree instead of a pair, and no `k` to invent. The distance is between boxes
(`Box2D::distance_to_box`, or the `sqrt`-free `distance_squared_to_box`): zero
when the boxes overlap, edges inclusive, so `max_distance = 0.0` reproduces `search`
exactly. A degenerate query box (`min == max`) is a point. A negative or NaN
`max_distance` matches nothing. Results come back in traversal order, as from
`search`.

```rust
# use packed_spatial_index::{Box2D, Index2DBuilder};
# let mut b = Index2DBuilder::new(3);
# b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
# b.add(Box2D::new(3.0, 0.0, 4.0, 1.0));
# b.add(Box2D::new(200.0, 200.0, 201.0, 201.0));
# let towers = b.finish()?;
let mut near = towers.search_within(Box2D::new(0.5, 0.5, 0.5, 0.5), 3.0);
near.sort_unstable();
assert_eq!(near, vec![0, 1]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

`search_within_into` fills a buffer you own, `search_within_each` folds without one
(return `ControlFlow::Break` to stop early), `search_within_any` answers "is there
anything near here" without collecting and `count_within` counts during the
traversal, allocating nothing — the same five forms `search` has. All five are
on the same eight types
that carry `join_within`: the owned `f64` indexes, their views, and the SIMD
indexes and views. The `f32` and streaming frontends carry no distance
operations yet.

Two node tests, deliberately different. A node is descended when its box is
within `max_distance` — items sit inside their node box, so the node distance is a
lower bound and prunes soundly. It never *accepts*, for the same reason: an
item inside a passing node box can be farther than the node box is. The
sufficient test is the node's *farthest* corner being within `max_distance`, and a
node passing that has its whole subtree emitted without per-item tests.

Measured on 1 million boxes against the workaround it replaces — `search` on
the `max_distance`-inflated query box, then an exact distance filter over the
candidates — pinned to one core, arm order alternated per round, control arm
0.99–1.07×: at ~10 hits per query `search_within` runs 1.25–1.5× faster on
uniform data and level with the workaround on clustered point queries, at ~100
hits 2.7–5.3×, and at ~7000 hits 8.5–17.5×. The win is not selectivity — for a
point query the circle-to-square area ratio is only π/4 — it is that the
pruning happens inside the traversal, where the workaround must materialize
every candidate and gather its geometry back to filter it.

A cheaper node prune was tried and rejected: overlapping against the query
grown by `max_distance` is a valid necessary condition and costs four compares where
the exact distance costs two axis gaps and two multiplies, but the extra
subtrees it descends cost 1.2–2.2× more than the predicate saves, measured
with both arms in one binary.

`search_within_into` and `count_within` pick their traversal per query in 2D. A query
expected to hit at least one item folds each node's distance tests into a
bitmask and branches once per child kept; one expected to hit nothing keeps the
plain branching descent, where that test is predicted and the mask would be pure
overhead. The estimate is the grown query's share of the total extent times the
item count, so it costs a handful of flops once per query and no result depends
on it — both traversals answer identically. It is worth 12–17% in the middle of
the range and ~16% on `count_within` at any width; `docs/performance.md` has the
table, including the one regime where it gives a few percent back. On aarch64
2D radius queries always keep the branching descent: measured on a Neoverse N2
the 2D mask lost at every width, by 7–42%, while 3D still wins with it. In 3D
the mask wins even on empty queries on x86 (5–10%), so there every query takes
it and only aarch64 keeps the expected-hit switch. The
callback forms keep the branching descent unconditionally, because they can stop
early and a mask does its work before the first hit is reported.

### Filter a point cloud by neighbor count

Keep points with at least a given number of other samples within a radius.
Use the insertion index to exclude the sample itself. Two measurements at
the same position still count as neighbors. The visitor stops at the threshold
without collecting a list for each point.

```rust
use packed_spatial_index::{Box3D, Index3DBuilder, Point3D};
use std::ops::ControlFlow::{Break, Continue};

let points = [0.0, 0.0, 1.0, 4.0].map(|x| Point3D::new(x, 0.0, 0.0));
let mut builder = Index3DBuilder::new(points.len());
for p in points {
    builder.add(Box3D::from_point(p));
}
let cloud = builder.finish()?;
let keep = |i: usize, radius: f64, minimum: usize| {
    let mut count = 0;
    minimum == 0 || cloud.search_within_each(Box3D::from_point(points[i]), radius, |j| {
        if j != i {
            count += 1;
        }
        if count >= minimum { Break(()) } else { Continue(()) }
    }).is_break()
};

let ids: Vec<_> = (0..points.len()).filter(|&i| keep(i, 1.0, 2)).collect();
assert_eq!(ids, [0, 1, 2]);
assert!(keep(0, 0.0, 1)); // The other point at x = 0 counts.
assert!(keep(3, 0.0, 0));
# Ok::<(), packed_spatial_index::BuildError>(())
```

This example uses `f64` point boxes and includes the radius boundary. With
outward-rounded `f32` storage, check the original coordinates before counting
each candidate.

## Join by distance (ε-join)

Naming: every method that takes a distance bound ends in `_within`
(`search_within`, `neighbors_within`, `join_within`, ...), and the HTTP
parameter and CLI flag are `within=` / `--within`. "ε-join" is the literature
name for the same operation; the word `epsilon` appears nowhere in the API,
and the bound parameter is `max_distance` throughout.
`radius` is reserved for the spherical lon/lat query, where it is literally a
circle on the sphere.

`join` answers "which boxes intersect". `join_within` answers the question
people actually ask — "which pairs are within 500 m of each other". The
distance is between boxes (`Box2D::distance_to_box`, `Box3D::distance_to_box`,
or the `sqrt`-free `distance_squared_to_box`): zero when the boxes overlap,
edges inclusive, so `max_distance = 0.0` reproduces `join` exactly. Like every query
here it is a broad phase — the box distance is a lower bound on the true
distance between the underlying geometries, so hits are candidates and the
exact predicate stays with the caller. A negative or NaN `max_distance` matches
nothing.

```rust
# use packed_spatial_index::{Box2D, Index2DBuilder};
# let mut b = Index2DBuilder::new(3);
# b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
# b.add(Box2D::new(3.0, 0.0, 4.0, 1.0));
# b.add(Box2D::new(200.0, 200.0, 201.0, 201.0));
# let towers = b.finish()?;
# let mut m = Index2DBuilder::new(1);
# m.add(Box2D::new(6.0, 0.0, 7.0, 1.0));
# let masts = m.finish()?;
// every tower within 5 units of a mast. Tower 1 is 2 units away; tower 0 is
// exactly 5, and the bound is inclusive, so it counts too.
let mut close = towers.join_within(&masts, 5.0);
close.sort_unstable();
assert_eq!(close, vec![(0, 0), (1, 0)]);

// within ONE index, use `pairs_within`: it reports each unordered pair once
// and never pairs an item with itself, which `join_within(&self, ..)` would.
let mut pairs = towers.pairs_within(5.0);
pairs.sort_unstable();
assert_eq!(pairs, vec![(0, 1)]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

The family shares the `join` descent with the prune test swapped for the
distance, on every type that carries `join` (the owned `f64` indexes, their
views, and the SIMD indexes and views):

- `join_within` / `join_within_each`, `pairs_within` /
  `pairs_within_each` — the pair stream. A leaf whose whole subtree lies
  within `max_distance` is emitted as a range without per-item tests.
- `anti_join_within` / `anti_join_within_each` — items of `self` with *no*
  partner within `max_distance`: the noise side of the graph, one pruned search per
  item, reusing the traversal stack for the duration of the query. An index
  queried against itself pairs with itself at distance zero, so
  isolation within one index is a components question, not an anti-join.
- `pairs_within_components` — one label per item: the smallest item id in
  its component of the `max_distance`-proximity graph, an isolated item being its
  own label. The labels identify components; they are not clusters. Distance
  proximity is *not transitive* — a chain of items each within `max_distance` of the
  next is one component no matter how far its ends lie apart — so what a
  component "is" (merge, split, keep as noise) stays with the caller. This
  reports what the graph defines, deterministically.

Measured on 100 000 × 100 000 uniform 2D boxes (extent 1000, unit size), with
the branch-free node test on both forms: `join_within` at `max_distance = 2`
(324 000 pairs) runs at parity with the workaround of joining two indexes of
`max_distance`-inflated boxes and filtering the pairs by exact distance
(0.97–1.11× either way); at `max_distance = 6` (1.6 million pairs) the
workaround is 0.77–0.94× of it. What `join_within` saves is the second, larger
index — 6–10 ms extra build and its memory — and the filter, not the join
itself: the distance test is several times the arithmetic per child of an
overlap test, so `join_within(0.0)`, the same pairs with the predicate swapped,
measures 1.2–1.4× of plain `join`. Pick by the question being asked; on clustered data
plain `join` stays the cheaper tool by a wider margin still.

### A join on several threads

The join itself is sequential. To spread it over threads, cut the items of one
side into runs of its leaf order, build a small index per run and join each one
on its own. Runs of the leaf order are compact in space, so each join stays in
its own corner of the other tree:

```rust
use std::ops::ControlFlow;
use packed_spatial_index::{Box2D, Index2DBuilder};

let boxes = |n: usize, shift: f64| -> Vec<Box2D> {
    (0..n)
        .map(|i| {
            let (x, y) = ((i % 100) as f64 + shift, (i / 100) as f64);
            Box2D::new(x, y, x + 0.6, y + 0.6)
        })
        .collect()
};
let build = |boxes: &[Box2D]| {
    let mut b = Index2DBuilder::new(boxes.len());
    for &item in boxes {
        b.add(item);
    }
    b.finish()
};
let left_boxes = boxes(10_000, 0.0);
let left = build(&left_boxes)?;
let right = build(&boxes(10_000, 0.5))?;

// One thread per run keeps the example short; with many runs, hand them to a
// thread pool such as rayon's `par_chunks`.
let mut pairs: Vec<(usize, usize)> = std::thread::scope(|scope| {
    let workers: Vec<_> = left
        .leaf_order()
        .chunks(4096)
        .map(|ids| {
            let (right, left_boxes) = (&right, &left_boxes);
            scope.spawn(move || {
                let run: Vec<Box2D> = ids.iter().map(|&id| left_boxes[id]).collect();
                let run = build(&run).unwrap();
                let mut found = Vec::new();
                let _ = run.join_each(right, |i, j| {
                    found.push((ids[i], j)); // back to the original id
                    ControlFlow::<()>::Continue(())
                });
                found
            })
        })
        .collect();
    workers.into_iter().flat_map(|w| w.join().unwrap()).collect()
});
pairs.sort_unstable();
let mut want = left.join(&right);
want.sort_unstable();
assert_eq!(pairs, want);
# Ok::<(), packed_spatial_index::BuildError>(())
```

Joining 300 000 x 300 000 boxes this way took 23 ms on four cores against 79 ms
on one.

## The closest pair

`closest_pair` answers "which two of these are nearest each other" — one
answer, no `max_distance` to guess. `join_within` can be walked up to it, but only
by picking a bound, finding it empty, and widening; this finds it directly.

```rust
# use packed_spatial_index::{Box2D, Index2DBuilder};
# let mut b = Index2DBuilder::new(3);
# b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
# b.add(Box2D::new(3.0, 0.0, 4.0, 1.0));
# b.add(Box2D::new(3.5, 0.0, 4.5, 1.0));
# let towers = b.finish()?;
let (i, j, distance) = towers.closest_pair().unwrap();
assert_eq!((i.min(j), i.max(j)), (1, 2));
assert_eq!(distance, 0.0); // items 1 and 2 overlap
# Ok::<(), packed_spatial_index::BuildError>(())
```

`closest_pair_to(&other)` does the same across two indexes, returning
`(item_of_self, item_of_other, distance)`. Both return `None` when there is no
pair to report — an empty index either side, or fewer than two items for
`closest_pair`. An item is never paired with itself. The distance is between boxes,
zero when they overlap, so like everything here it is a broad phase and a lower
bound on the distance between the underlying geometries. Which pair is
reported among several at the same distance is traversal order.

This is a different traversal from the joins: a best-first frontier of *node
pairs* keyed by the pair's box distance, which is a lower bound on any item
pair beneath it. The first time the frontier's head is no closer than the best
pair already found, everything still queued can be dropped unexamined — the
early exit is the whole point of having the operation at all.

That exit only helps once `best` is finite, so the descent seeds it first with
a real pair: a handful of items walked greedily down the other tree for the
cross form, and a sweep of adjacent entries in the leaf array for the self
form, where spatial sort order already puts near things near. Both stop the
moment they find an overlapping pair, which cannot be beaten. The seed is
worth far more than it costs — on a million non-overlapping points it took the
query from 1.58 s to 0.39 s.

Measured on 1 M boxes against the workaround the shipped API otherwise forces —
one `neighbors_of_box(item, 1)` per item, keeping the minimum — pinned to one
core, arm order alternated per round, ten paired rounds, control arm
0.98-1.03×:

| data | `closest_pair_to` | vs the kNN loop | `closest_pair` | vs the loop |
| --- | --- | --- | --- | --- |
| uniform points, no overlaps | 386 ms | 9.2× | 68 ms | 62× |
| clustered boxes | 12.4 ms | 294× | ~0 | — |

The two rows are the two regimes. Where no pair overlaps, the descent has to
work for its answer and wins by a single-digit factor on the cross form. Where
some pair is zero apart — clustered or dense box data, which is most real data
— the seed usually finds it outright and the query returns in microseconds
whatever the index size; the ratio there is large enough to be meaningless to
quote, which is the honest way to read those cells rather than a headline.

### The k closest pairs

`closest_pairs(k)` and `closest_pairs_to(&other, k)` return the `k` nearest
pairs, nearest first, on the same traversal: the frontier now stops once its
head is farther than the `k`-th pair found. Within one index each pair comes
back once as `(i, j, distance)` with `i < j` and no item is paired with
itself; fewer than `k` come back only when there are fewer pairs.
`closest_pairs_within(k, max_distance)` and
`closest_pairs_to_within(&other, k, max_distance)` also cap the distance, like
`neighbors_within`.

```rust
# use packed_spatial_index::{Box2D, Index2DBuilder};
# let mut b = Index2DBuilder::new(4);
# b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
# b.add(Box2D::new(3.0, 0.0, 4.0, 1.0));
# b.add(Box2D::new(3.5, 0.0, 4.5, 1.0));
# b.add(Box2D::new(7.0, 0.0, 8.0, 1.0));
# let towers = b.finish()?;
assert_eq!(
    towers.closest_pairs(3),
    vec![(1, 2, 0.0), (0, 1, 2.0), (0, 2, 2.5)], // (2, 3) is 2.5 too and comes next
);
# Ok::<(), packed_spatial_index::BuildError>(())
```

Ties follow the rule of [equal distances](#equal-distances) in kNN: pairs at
the same distance are ordered by `(i, j)`, smallest first, so
`closest_pairs(k)` is a prefix of `closest_pairs(k + 1)`. `closest_pairs(1)`
is at `closest_pair`'s distance and is the same pair whenever that distance is
unique; among tied pairs `closest_pair` keeps its cheaper "any of them". The
rule costs what it costs kNN: every pair tied with the `k`-th has to be seen.
Where the `k`-th pair overlaps, that is every overlapping pair, so the
traversal hands over to the depth-first join at that point and even `k = 1`
costs about a `pairs()`.

Measured on 100 000 items per index, one core of a 2.1 GHz Xeon VM, best of
seven per cell, median of three runs (the VM's run-to-run noise is about ±20%).
Points are relative to `closest_pair` (4.9 ms) / `closest_pair_to` (21 ms),
the overlapping boxes to `pairs()` (8.3 ms) / `join()` (16 ms):

| data | *k* = 1 | 10 | 100 | 1000 |
| --- | --- | --- | --- | --- |
| points, no overlaps, within one index | 1.07× | 1.20× | 1.30× | 1.39× |
| points, no overlaps, between two | 0.98× | 1.06× | 1.09× | 1.26× |
| boxes, 209 k overlapping pairs, within one | 1.16× | 1.19× | 1.26× | 1.35× |
| boxes, 416 k overlapping pairs, between two | 1.19× | 1.14× | 1.23× | 1.30× |

The overlap rows are against the join instead, because `closest_pair` stops
at the first overlap in well under a microsecond and a ratio to that says
nothing. This is not a kNN join: that asks for the `k` nearest partners of
*every* item, this for the `k` nearest pairs overall.

## Find boxes that contain a point

Search with a zero-size query box at the point. Box overlap is inclusive, so
items touching the point are included.

```rust
# use packed_spatial_index::{Box2D, Index2DBuilder, Point2D};
# let mut builder = Index2DBuilder::new(2);
# builder.add(Box2D::new(0.0, 0.0, 2.0, 2.0));
# builder.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
# let index = builder.finish()?;
let point = Point2D::new(1.0, 1.0);
assert_eq!(index.search(Box2D::from_point(point)), vec![0]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

For 3D use `Box3D::from_point(point)` the same way.

## Keep payloads outside the index

The index returns item indices. Store your own payloads in the same order as the
boxes you add to the builder.

```rust
# use packed_spatial_index::{Box2D, Index2DBuilder};
let payloads = ["park", "station"];
let boxes = [
    Box2D::new(0.0, 0.0, 2.0, 2.0),
    Box2D::new(5.0, 5.0, 6.0, 6.0),
];

let mut builder = Index2DBuilder::new(boxes.len());
for bounds in boxes {
    builder.add(bounds);
}
let index = builder.finish()?;

let names: Vec<_> = index
    .search(Box2D::new(0.0, 0.0, 3.0, 3.0))
    .into_iter()
    .map(|item| payloads[item])
    .collect();
assert_eq!(names, vec!["park"]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

## Configuring the builder

```rust
use packed_spatial_index::{DEFAULT_NODE_SIZE, Index2DBuilder, Box2D, SortKey2D};

let mut builder = Index2DBuilder::new(10_000)
    .node_size(DEFAULT_NODE_SIZE) // children per node, clamped to [2, 65535]
    .sort_key(SortKey2D::Hilbert); // stable default ordering

builder.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
builder.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
```

Parallel builds (with the `parallel` feature):

```rust
# #[cfg(feature = "parallel")] {
# use packed_spatial_index::{DEFAULT_PARALLEL_MIN_ITEMS, Index2DBuilder};
let builder = Index2DBuilder::new(100_000)
    .parallel(true)
    .parallel_min_items(DEFAULT_PARALLEL_MIN_ITEMS);
# }
```

SIMD and f32 indexes (with `simd` / `f32-storage`):

```rust
# #[cfg(feature = "simd")] {
# use packed_spatial_index::{Index2DBuilder, Box2D};
let mut builder = Index2DBuilder::new(1);
builder.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
let simd_index = builder.finish_simd()?;       // SimdIndex2D
# }
# Ok::<(), packed_spatial_index::BuildError>(())
```

`finish_simd()` is also on `Index3DBuilder` (returns `SimdIndex3D`).
`finish_simd_f32()` (both builders) returns the `f32`-storage indexes: half the
box memory, with range results that may include extra near-boundary hits, and
exact range/KNN available when you pass your source boxes back. On AVX-512 the
SIMD `f32` *rounded* range query is also **faster** than the f64 `SimdIndex`
(~1.05–1.55× on a Zen 5 across 100k–1M boxes: half the box bytes plus a wider
SIMD batch), so it is a win on speed and memory when the extra near-boundary
hits are acceptable. Its `count` is the fastest count too, 0.33–0.72× the
scalar `f64` count's time on a Xeon, a Zen 4, a Zen 3 and a Neoverse N2.
Prefer the `f64` indexes when you need *exact* results with many hits (the
`f32` `*_exact` refinement pass is slower on broad queries) and for the fastest
exact KNN. The *scalar* `f32` indexes (no `simd`) halve the memory at about the
scalar `f64` speed: `search` took 0.65–1.07× its time on the same four
machines and `count` 0.87–1.41×.

## 3D

3D uses the same builder/search shape:

```rust
use packed_spatial_index::{Box3D, Index3DBuilder, Point3D};

let mut builder = Index3DBuilder::new(2);
builder.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
builder.add(Box3D::new(5.0, 5.0, 5.0, 6.0, 6.0, 6.0));

let index = builder.finish()?;
assert_eq!(index.search(Box3D::new(0.0, 0.0, 0.0, 2.0, 2.0, 2.0)), vec![0]);
assert_eq!(index.neighbors(Point3D::new(5.5, 5.5, 5.5), 1), vec![1]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

### Equal distances

Distance is measured to the item's box, so it is zero for every box that
contains the query point, and a point sitting inside several boxes ties with all
of them. Ties are settled by item index, smallest first. That is what makes
growing `k` only append: `neighbors(point, k)` is a prefix of
`neighbors(point, k + 1)` for every `k`, including `k = 1`, which is served by a
separate single-answer traversal.

What this costs depends on your data, in one direction only: how many boxes
contain the query point. Asking for one neighbour cannot stop at the first such
box, because a smaller item index may sit in another one, so it finishes the
whole zero-distance set. A point that lands outside every box is unaffected.

On 100 000 boxes that is about 1.3 µs per call while a point sits inside a
handful of boxes, rising toward 4 µs on a field so dense that hundreds cover
every point — where "the nearest" is a question about hundreds of equally near
answers anyway. [Performance](performance.md#overlapping-boxes) has the numbers,
and shows that the rise is the answer growing rather than the tree pruning worse.

## Geographic and custom-metric kNN

`neighbors` orders by squared Euclidean distance. When your coordinates are
longitude/latitude, or you want a different distance entirely, use
`neighbors_metric` (also `neighbors_metric_into` and `neighbors_metric_each`,
and the same trio on `Index2DView` / `Index3DView`). It takes a closure
`|box| -> f64` returning the distance from your query to a box, and returns the
nearest items in that metric:

```rust
use packed_spatial_index::{Box2D, Index2DBuilder, Point2D, haversine_distance_2d, EARTH_RADIUS_M};

let mut b = Index2DBuilder::new(2);
b.add(Box2D::from_point(Point2D::new(13.405, 52.52)));  // Berlin (lon, lat)
b.add(Box2D::from_point(Point2D::new(2.3522, 48.8566))); // Paris
let index = b.finish()?;

let query = (13.0, 52.4);
let nearest = index.neighbors_metric(
    |bx| haversine_distance_2d(query, bx, EARTH_RADIUS_M),
    1,
    f64::INFINITY, // cutoff is in the metric's units (meters here), not squared
);
assert_eq!(nearest, vec![0]); // Berlin
# Ok::<(), packed_spatial_index::BuildError>(())
```

The closure must return an **admissible lower bound**: the distance to a box may
never exceed the distance to any item inside it. Every "distance to the closest
point of the box" metric satisfies this (a child box sits inside its parent), so
Euclidean, Manhattan, Chebyshev, weighted axes, and the provided
`haversine_distance_2d` all work. The haversine helper computes the closed-form
minimum great-circle distance over the box, including 360° longitude wraparound
and the meridian optimum. Near the antipode it evaluates the haversine of the
supplement separately to preserve distance resolution. `neighbors_metric` is
generic, so the default `neighbors` stays the faster path when plain Euclidean
is what you want.

All of these — default, box and custom-metric kNN — run on best-first
branch-and-bound traversal; [docs/internals/knn.md](internals/knn.md) explains
the bounded `top-k` cutoff kernel for fixed `k` and the two-queue
distance-browsing kernel for `*_each`.

## The leaf order as a resource

The builder sorts items along a Hilbert curve and the tree stores the leaves in
that order. That is usually described as an implementation detail behind the
query speed, but it is also a property of the file you now have, and three
things follow from it with no new traversal at all. `leaf_order()` on an owned
index returns the item ids in that order; the streaming readers report the
same order as `leaf_rank` on every payload prefix they visit.

**Every m-th leaf is a spatially stratified sample.** Neighbours on the curve
are neighbours in space, so taking one item in every m walks the whole extent
at a uniform density instead of drawing lots. For a preview, a level of detail,
or a quick estimate it is a better sample than a random one: no two picks land
on top of each other and no region is skipped.

```rust
use packed_spatial_index::{Box2D, Index2DBuilder};

let mut builder = Index2DBuilder::new(1000);
for i in 0..1000 {
    let x = (i % 40) as f64;
    let y = (i / 40) as f64;
    builder.add(Box2D::new(x, y, x + 0.5, y + 0.5));
}
let index = builder.finish()?;

// One item in every ten, spread evenly over the extent.
let preview: Vec<usize> = index.leaf_order().iter().copied().step_by(10).collect();
assert_eq!(preview.len(), 100);
# Ok::<(), packed_spatial_index::BuildError>(())
```

**A prefix of the order already covers the extent coarsely.** The curve visits
the whole space in the first pass and refines on later ones, so loading the
leaves in leaf order is progressive loading: after any prefix, what is loaded
is a coarse version of everything, not a detailed version of one corner. A
streaming reader that reads leaves in rank order gets this for free; there is
no separate pyramid to build.

**Equal slices of the order are compact pieces.** Cutting the leaf array into k
runs of equal length gives k parts that are each spatially compact and
together disjoint — a deterministic partition for sharding or for handing work
to threads, with no partitioning algorithm and no clustering step. The parts
are not equal in area, only in count, which is what balances the work.

All three hold for one built index. A rebuild may sort differently, so the
order is a resource of the file, not of the data.

## Moving a box

For a straight translation without rotation, the AABB enclosing the start and
end boxes covers the whole sweep. On a diagonal it also covers corners the
box never visits. To check each static obstacle, expand it by the moving
box's half-extents on each axis and trace the center segment against it.
The direction is the full displacement, so the segment ends at parameter 1.

Here a square of half-width 0.25 moves from (0, 0) to (2, 2). It reaches
(1, 1) but misses (0, 2).

```rust
use packed_spatial_index::{Box2D, Index2DBuilder, Point2D, Ray2D};

let mut builder = Index2DBuilder::new(2);
let obstacles = [Box2D::new(0.0, 2.0, 0.0, 2.0), Box2D::new(1.0, 1.0, 1.0, 1.0)];
for b in obstacles {
    builder.add(b);
}
let index = builder.finish()?;
let hull = Box2D::new(-0.25, -0.25, 2.25, 2.25);
let path = Ray2D::new(Point2D::new(0.0, 0.0), 2.0, 2.0, 1.0);
let mut hits = index.search(hull);
assert_eq!(hits.len(), 2);
hits.retain(|&id| {
    let b = obstacles[id];
    path.intersects_box(Box2D::new(
        b.min_x - 0.25, b.min_y - 0.25, b.max_x + 0.25, b.max_y + 0.25,
    ))
});
assert_eq!(hits, [1]);
# Ok::<(), packed_spatial_index::BuildError>(())
```

The same construction works in 3D. The slab test includes touching and is
conservative near floating-point boundaries.

## Time as an axis

Store a fixed 2D obstacle active for a time interval as a box in `(x, y, t)`.
A `Box3D` window then asks which obstacles overlap the area during that
interval. For moving obstacles, a box enclosing the whole motion only gives
candidates. Check that the objects occupy the same place **at the same time**.

For a point moving at constant velocity, start a `Ray3D` at `(x0, y0, t0)`
with direction `(vx, vy, 1)`. The ray parameter is elapsed time. Add `t0` to
get the absolute time. Here the point reaches the obstacle two seconds
after starting at time 10. Allow for conservative rounding of box entry.

```rust
use packed_spatial_index::{Box3D, Index3DBuilder, Point3D, Ray3D};

let mut builder = Index3DBuilder::new(1);
builder.add(Box3D::new(2.0, -1.0, 10.0, 3.0, 1.0, 15.0));
let index = builder.finish()?;
let t0 = 10.0;
let path = Ray3D::new(Point3D::new(0.0, 0.0, t0), 1.0, 0.0, 1.0, 5.0);
let (_, elapsed) = index.raycast_closest(path).unwrap();
assert!((t0 + elapsed - 12.0).abs() < 1e-12);
# Ok::<(), packed_spatial_index::BuildError>(())
```

For distance queries, convert time to length by **multiplying** elapsed
time by a reference speed. If the stored third coordinate is `speed * t`,
use `speed * t0` for the ray origin's third coordinate and `speed` for its
third direction component to keep the parameter in seconds.

## Is the index going to perform on this data?

Not every distribution suits a packed tree equally: lines, road networks and
coastlines sit thinly in a plane, and their node boxes overlap far more than
uniform points' do, so a window query visits more nodes per hit. Two things
exist for judging that before or after building.

The counts a packed tree stores are no help: how many nodes each level has is
a function of the item count and `node_size` alone, so a box-counting
dimension read off the node counts is a constant. What varies with the data is
how much the node *boxes* overlap, and the honest measure of that is what a
query actually tests. The doc-hidden `search_visited(query)` returns
`(hits, box_tests)` for a window; the tests-per-hit ratio over a few
representative windows is the diagnostic. A ratio that stays small means the
tree prunes well; one that grows as windows shrink means the node boxes overlap
and small queries pay for it. The builder's `node_size` is the knob when they
do: a smaller node tightens the boxes at the cost of a deeper tree.

## Runnable examples

```bash
cargo run --example basic_2d
cargo run --example basic_3d
cargo run --example persistence_2d
cargo run --example persistence_3d
cargo run --example raycast_mesh
cargo run --example knn_2d
cargo run --example knn_3d
cargo run --example reuse_workspace_2d
cargo run --example reuse_workspace_3d
cargo run --example f32_exact_2d --no-default-features --features f32-storage
```

## WASM demo

Live demo: <https://filyus.github.io/packed_spatial_index/>

A Vite + TypeScript demo builds `SimdIndex2D` / `SimdIndex3D` WASM wrappers for
interactive 2D and 3D box and point searches:

```bash
cd wasm-demo
npm install
npm run dev      # or: npm run build
```

It uses `wasm-pack` with `RUSTFLAGS=-Ctarget-feature=+simd128` and
`packed_spatial_index` with `default-features = false, features = ["simd"]`,
supports range and nearest-neighbor modes, and is excluded from the published
crates.io package.

