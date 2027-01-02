# Internals: how the engine goes fast

Deep-dives into the techniques behind the query kernels — for contributors and the
curious. These explain *how* a result is produced quickly. For *what* each query
does and when to use it, see the [guide](../guide.md). For the numbers, see
[performance.md](../performance.md).

- **[simd.md](simd.md)** — runtime-dispatched SIMD range search, visit and raycast
  (AVX-512 `VPCOMPRESSQ`, the AVX2 left-pack that emulates the missing compress,
  the SSE2 fallback). The "path to the black belt" of the box-test kernels.
- **[knn.md](knn.md)** — nearest-neighbor traversal: bounded `top-k`
  branch-and-bound for fixed `k`, two-queue *distance browsing* (Hjaltason &
  Samet) for `*_each`, the `k=1` fast path, SIMD `f64x4` (including widened
  `f32`), and `NeighborWorkspace` buffer reuse.
- **[prefetch.md](prefetch.md)** — hiding the cold cache miss on every tree node by
  prefetching the next node's box while the current one is hit-tested. A free
  latency hint on range search, all-hits raycast and kNN.
- **[payload-prefix-scans.md](payload-prefix-scans.md)** — why reading the first
  few bytes of every matching payload used to cost one range request per match
  over object storage, why neither coalescing setting alone fixes it, and the
  contiguous `PFIX` section that does. The body size at which each tool starts
  paying, measured.
- **[payload-compression.md](payload-compression.md)** — what the reserved
  `compression` byte should ever hold. Why an Elias-Fano offset table is worth
  25% of the payload section on point data and 0.7% on polygons (the share is
  `8 / (8 + mean_blob)` and nothing else), and why byte-stream-split was measured
  and rejected outright.
