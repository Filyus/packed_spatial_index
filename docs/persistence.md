# Persistence

`Index2D` and `Index3D` serialize to a stable little-endian byte format and load
back either as owned indexes or as zero-copy views. The binary layout is
documented in [`FORMAT.md`](https://github.com/Filyus/packed_spatial_index/blob/main/FORMAT.md).

```rust
use packed_spatial_index::{Index2D, Index2DBuilder, Index2DView, Box2D};

let mut builder = Index2DBuilder::new(1);
builder.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
let index = builder.finish()?;

let bytes = index.to_bytes();
let mut reusable = Vec::new();
index.to_bytes_into(&mut reusable); // reuse one buffer across saves
assert_eq!(reusable, bytes);

let owned = Index2D::from_bytes(&bytes)?;          // owns its tree
let view = Index2DView::from_bytes(&bytes)?;       // borrows the bytes, no alloc

assert_eq!(owned.search(Box2D::new(0.0, 0.0, 2.0, 2.0)), vec![0]);
assert_eq!(view.search(Box2D::new(0.0, 0.0, 2.0, 2.0)), vec![0]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

3D persistence uses the same container format, with the dimension recorded in the
`TREE` descriptor and six `f64` coordinates per stored box. With the `simd`
feature, `SimdIndex2D` and
`SimdIndex3D` read and write the same canonical bytes as the scalar indexes:
loading a SIMD index scatters the canonical box records into SoA columns, while
`SimdIndex2DView` / `SimdIndex3DView` borrow the same bytes for zero-copy
SIMD-over-AoS queries.

The compact `f32` indexes persist to their own `f32` box layout (`coord_bytes =
4`), halving the box bytes. With `f32-storage` the scalar `Index2DF32` /
`Index3DF32` build, query, `serialize()` (boxes plus an optional payload and
metadata), and `from_bytes` without `simd`; the SIMD `SimdIndex*F32` frontends
add the vectorized queries. The stored f32 boxes are rounded outward, so range
and ray results are a conservative superset — use `search_exact` (refining
against your `f64` boxes) when you need exact hits.

## Payload and metadata

`to_bytes` writes the index alone. The `serialize()` builder adds the optional
pieces — one opaque payload blob per item, plus descriptive metadata
(coordinate reference system, payload content type, attribution):

```rust
# use packed_spatial_index::{Box2D, Index2DBuilder, read_metadata};
# let mut b = Index2DBuilder::new(1);
# b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
# let index = b.finish()?;
let bytes = index
    .serialize()
    .crs("EPSG:4326")
    .payloads(&[b"feature-0".as_slice()])
    .to_bytes()?;

// Read the metadata back without loading the index.
assert_eq!(read_metadata(&bytes)?.crs.as_deref(), Some("EPSG:4326"));
# Ok::<(), Box<dyn std::error::Error>>(())
```

`read_metadata` needs the whole file in memory. For a file on disk or behind
HTTP, `read_metadata_from` reads the same fields through a `RangeReader`; see
[Streaming](#streaming-out-of-core--remote).

The metadata is opaque: the crate stores the strings you give it, verbatim, and
never parses them. Pair query results with their payloads through the zero-copy
views or the streaming reader below; the byte layout is in
[`FORMAT.md`](https://github.com/Filyus/packed_spatial_index/blob/main/FORMAT.md).

### Fixed-width records

When every record is the same size, `.records(stride, ..)` — or `.triangles(..)`
for `Triangle2D` / `Triangle3D` and the compact `Triangle2DF32` /
`Triangle3DF32` — stores a **fixed-width** payload. There is no offset table, so
the file is smaller, a streamed query reads one fewer time, and a view can
borrow the records as a zero-copy typed slice.
Pass exactly one full record per item. Serialization returns a `PayloadError`
if the byte length or stride is invalid. An empty index may use stride zero
with an empty slice, which writes an empty variable-width payload.

You do not have to notice this yourself. If the blobs handed to `.payloads(..)`
all turn out to be the same non-zero size, the serializer selects the same
table-less layout on its own and the file simply comes out smaller — the offset
table was recording nothing. What declaring the width still buys is the typed
view: `triangles::<T>()` and `triangle::<T>(id)` have nothing but the stride to
identify a record by, so they answer only for a width you declared. An
incidentally-uniform payload is not reinterpreted as records — plenty of things
are 24 bytes wide besides an `f32` 2D triangle.

(Blobs that are all *empty* stay variable-width. A stride of zero is how the
format spells "variable", so that one case has no table-less encoding.)

A triangle payload plus an index over each triangle's bounding box
(`Index3D::from_triangles`) is a streamable mesh BVH: `raycast` finds the
candidates and `Ray3D::closest_triangle` does the exact hit, testing eight `f32`
records at a time under `simd`. The [`raycast_mesh`](../examples/raycast_mesh.rs)
example runs the whole path.

For half the box bytes in memory and on the wire, build the same thing on the
compact `f32` index — `Index3DF32::from_triangles(..).serialize().triangles(..)`,
then stream it with `StreamIndex3DF32`. That needs `f32-storage` alone, no
`simd`. The stored boxes are rounded outward, so range and ray results are a
conservative superset, and `search_exact` refines them against your `f64` boxes.

## Large / on-disk indexes (mmap)

Loaded buffers are validated before they can be searched, and the `*View` types
borrow the bytes without allocating an owned tree. That makes a memory-mapped
file the simple way to query an index that is large or lives on disk: map the
`PSINDEX` file, hand the byte slice to a view, and the OS pages in only the tree
nodes a query actually touches. This works for files larger than RAM — the
kernel evicts unused pages — and needs no extra crate API.

```rust,ignore
// Cargo.toml: memmap2 = "0.9"
use std::fs::File;
use memmap2::Mmap;
use packed_spatial_index::{Index2DView, Box2D};

let file = File::open("city.psindex")?;
// SAFETY: the file must not be mutated while mapped.
let mmap = unsafe { Mmap::map(&file)? };

let view = Index2DView::from_bytes(&mmap)?; // borrows the mapping, no copy
let hits = view.search(Box2D::new(0.0, 0.0, 100.0, 100.0));
# Ok::<(), Box<dyn std::error::Error>>(())
```

The crate stays dependency-free here: it only consumes `&[u8]`, so you pick the
mmap crate (`memmap2`, etc.). Storing the bytes as a database BLOB works the same
way once the blob is in memory — load it and call `from_bytes`.

## Streaming (out-of-core / remote)

For sources that cannot be memory-mapped — remote object storage, a database
blob you do not want to download whole — the `stream` feature queries a
serialized index by reading only the byte ranges a traversal needs. It works
over the **same `PSINDEX` bytes**; nothing special is needed at write time.

`StreamIndex2D` / `StreamIndex3D` open over any `RangeReader` (a one-method
trait: `read_exact_at`). The crate ships `FileReader` (local file, positioned
reads) and `SliceReader` (in-memory / mmap); a remote source is your own impl.
At open the reader validates the superblock and chunk directory and prefetches
the upper tree levels; each query then streams only the lower levels, coalescing
adjacent node ranges into few reads. Queries are fallible (a read can fail) and
return item indices like the in-memory `search`. Child pointers are validated as
they are followed, so the reader is safe on untrusted data.

```rust,ignore
// Cargo.toml: packed_spatial_index = { version = "0.33", features = ["stream"] }
use packed_spatial_index::{Box2D, FileReader, StreamIndex2D};

let reader = FileReader::open("planet.psindex")?;
let index = StreamIndex2D::open(reader)?;
let hits = index.search(Box2D::new(0.0, 0.0, 100.0, 100.0))?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

For a remote source, implement `RangeReader` over HTTP range requests. It is one
method — return the bytes for `[offset, offset + len)`:

```rust,ignore
use packed_spatial_index::RangeReader;
use std::io::{self, Read};

struct HttpRange {
    url: String,
}

impl RangeReader for HttpRange {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let end = offset + buf.len() as u64 - 1;
        // Any HTTP client works; the request is a single ranged GET.
        let resp = ureq::get(&self.url)
            .set("Range", &format!("bytes={offset}-{end}"))
            .call()
            .map_err(io::Error::other)?;
        resp.into_reader().read_exact(buf)
    }

    // Optional: returning the object size (e.g. from a HEAD request) lets `open`
    // cross-check the declared length. `None` skips that check.
    fn len(&self) -> Option<u64> {
        None
    }
}
```

The server only needs to honor the HTTP `Range` header — S3, R2, GCS, and most
CDNs do. For async I/O (a browser `fetch`, or a Cloudflare Worker over R2) enable
the `async` feature and implement `AsyncRangeReader` the same way; `open_async`,
`search_async`, `estimate_count_async`, and the async region/payload methods
mirror sync streaming and issue a level's reads concurrently by default.

**Bounding async reads.** Pass `StreamLimits` to `open_with_limits_async`.
For example, set `limits.max_concurrent_reads = std::num::NonZeroUsize::new(4)`
and `limits.max_batch_bytes = Some(8 * 1024 * 1024)`. Each open or query
issues at most four reads at once, waiting for each group before starting
the next. The whole wave must still fit in 8 MiB of range buffers, even if
each group fits separately. This includes the speculative head as its own
wave. A query with `align_bytes` counts the merged block buffers plus the
logical copies returned to the traversal. Two reads of 2 and 3 bytes in
one 16-byte block cost one read and 16 bytes of query I/O, but require a
21-byte batch allowance. With alignment off, count just the fetched bytes.

The driver checks the wave before allocating its range buffers or starting
its I/O. An excess returns `StreamError::LimitExceeded`. Earlier waves may
already have run. Neither setting caps the reader's own memory, metadata,
cached data, traversal state, collected results or other concurrent queries.
Both default to `None`. A concurrency cap may add round trips to the
default wave counts below.

### CORS preflight for browser range reads

A page on one origin reading `RangeReader` / `AsyncRangeReader` bytes from
another (S3, R2, a CDN in front of either) is a cross-origin request. The
browser preflights it with an `OPTIONS` request whenever the actual request
isn't "simple" under the [Fetch spec](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/CORS).
A `Range` header carrying a single byte range (`bytes=<start>-<end>`) is now
itself CORS-safelisted, so it alone no longer forces a preflight in a current
browser — but any other header the request carries (an auth token, a custom
header, `If-Match`) still does; older browsers may not implement the
safelisted-`Range` exception. Budget for a preflight regardless.

Reading the ranged response back also needs headers of its own, whether or not
a preflight ran:

- `Access-Control-Allow-Origin` — the calling page's origin, or `*` for a
  public read-only bucket.
- `Access-Control-Allow-Headers: Range` — required only when the preflight
  fires, but harmless to always send.
- `Access-Control-Expose-Headers: Content-Range, Content-Length, ETag` —
  without it `fetch` can read the body but not these headers.
  `Content-Length` is on the browser's default-exposed list already, but
  `Content-Range` and `ETag` are not. A reader that sizes a read off one or
  pins a version by the other needs them listed explicitly.
- `Access-Control-Max-Age` — how long the browser may cache the preflight
  answer instead of repeating it before every ranged `GET`. It defaults to 5
  seconds when the header is omitted, so a page doing many small range reads —
  the whole point of streaming — pays a full preflight round trip per read
  without it. Firefox caps the honored value at 86400s (24h); Chromium at
  7200s (2h) since Chrome 76, 600s (10min) before. Asking for more than a
  browser will honor costs nothing.

An S3 bucket CORS policy for this:

```json
[
  {
    "AllowedOrigins": ["https://example.com"],
    "AllowedMethods": ["GET"],
    "AllowedHeaders": ["Range"],
    "ExposeHeaders": ["Content-Range", "Content-Length", "ETag"],
    "MaxAgeSeconds": 3000
  }
]
```

Cloudflare R2 buckets take the identical shape (`AllowedOrigins` /
`AllowedMethods` / `AllowedHeaders` / `ExposeHeaders` / `MaxAgeSeconds`), set
through the dashboard or `wrangler r2 bucket cors put`.

**A CDN in front of the bucket adds its own knob.** CloudFront does not cache
`OPTIONS` responses by default; caching them needs the cache behavior's "cache
`OPTIONS` responses" setting turned on and the `Origin`,
`Access-Control-Request-Headers` and `Access-Control-Request-Method` headers
forwarded so the cache key reflects them (AWS's
[CORS header-caching guide](https://docs.aws.amazon.com/AmazonCloudFront/latest/DeveloperGuide/header-caching.html#header-caching-web-cors)).
Skip that and every preflight round-trips to the origin no matter how high
`Access-Control-Max-Age` is set — the gap [flatgeobuf.org](https://flatgeobuf.org)
flags: "Popular CDNs, like Cloudfront, support Range Requests, but don't cache
the requisite preflight OPTIONS requests by default." Other CDNs vary; check
whether yours caches `OPTIONS` before relying on `Max-Age` alone.

### Streaming query methods

For box queries use `search` / `search_async` or `count` / `count_async`.
For stored blobs use `search_payloads` / `search_payloads_async`.
The synchronous reader also offers `search_into` and `visit`. For region
queries such as convex polygons and frustums, use the following pairs.

| Result | Sync (`stream`) | Async (`async`) |
| --- | --- | --- |
| All matching ids | `search_region` | `search_region_async` |
| Count without collecting ids | `count_region` | `count_region_async` |
| Visit ids | `search_region_each` | `visit_region_async` |
| Visit ids with early exit | `try_search_region_each` | `try_visit_region_async` |
| Collect payloads | `search_payloads_region` | `search_payloads_region_async` |
| Visit payloads | `search_payloads_region_each` | `visit_payloads_region_async` |
| Visit prefixes | `search_payload_prefixes_region_each` | `visit_payload_prefixes_region_async` |
| Fetch selected bodies by leaf rank | `payloads_at_ranks_each` | `visit_payloads_at_ranks_async` |
| Read file metadata (skip tree and payload) | `read_metadata_from` | `read_metadata_from_async` |
| Load tree-only container (skip payload) | `read_tree_container` | `read_tree_container_async` |

Every `StreamIndex*` also provides `extent()` (returning `Option<Box2D>` or
`Option<Box3D>`) with no I/O for both sync and async readers; `StreamDirectory`
exposes the same cached bounds as `extent_2d()` and `extent_3d()` without
reattaching a reader. Use `read_tree_container` / `read_tree_container_async`
to pull only the `TREE` (and optional `AGGR`) chunks from a large artifact into
a standalone buffer that loads straight into `Index2D::from_bytes` or
`Index3D::from_bytes` without fetching payload sections.

To show a remote file's CRS, content type or attribution without opening the
index, use `read_metadata_from(&reader, StreamLimits::default())` or its async
counterpart. It works on any index, 2D or 3D, `f64` or `f32`. It reads the
file's head (`open_head_bytes`, 16 KiB by default) and then the `META` chunk if
the head did not include it, so a typical call is two small reads. `max_reads`
and `max_read_bytes` cover the whole call including the head; with a tight byte
limit, lower `open_head_bytes` as well. If the reader does not report its length
and `max_read_bytes` is unset, a `META` chunk over 1 MiB is refused with
`StreamError::LimitExceeded`.

To test for any hit, break on the first id. The async method takes the same
synchronous callback. Await the traversal itself.

```rust
# #[cfg(feature = "async")]
# mod example {
use packed_spatial_index::{AsyncRangeReader, Box2D, RangeReader, StreamError, StreamIndex2D};
use std::ops::ControlFlow::Break;

fn any<R: RangeReader>(index: &StreamIndex2D<R>, q: &Box2D) -> Result<bool, StreamError> {
    Ok(index.try_search_region_each(q, Break)?.is_break())
}

async fn any_async<R: AsyncRangeReader>(
    index: &StreamIndex2D<R>, q: &Box2D,
) -> Result<bool, StreamError> {
    Ok(index.try_visit_region_async(q, Break).await?.is_break())
}
# }
```

For a box passed by value, use `try_visit` / `try_visit_async`. A break stops
callbacks and further `max_items` charges. The coalesced traversal still
counts against `max_reads` and `max_read_bytes`.

For two-stage payload reads, keep each selected prefix's `leaf_rank` and
use it with the same artifact. Ranks differ from item ids. The second call
visits distinct ranks in ascending order. Each call has its own budget
under `StreamLimits` (`open_with_limits` / `open_with_limits_async`).

To stop a payload scan early, split it the same way: collect the leaf ranks with
an empty prefix, which reads no bodies, then fetch the bodies in batches until
you have enough.

```rust
# #[cfg(feature = "stream")]
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use packed_spatial_index::{Box2D, Index2DBuilder, SliceReader, StreamIndex2D};

let mut builder = Index2DBuilder::new(1000);
for i in 0..1000 {
    builder.add(Box2D::new(i as f64, 0.0, i as f64 + 0.5, 1.0));
}
let blobs: Vec<String> = (0..1000).map(|i| format!("record {i}")).collect();
let bytes = builder.finish()?.to_bytes_with_payloads(&blobs)?;
let stream = StreamIndex2D::open(SliceReader::new(bytes))?;

let mut ranks = Vec::new();
let window = Box2D::new(0.0, 0.0, 900.0, 1.0);
stream.search_payload_prefixes_each(window, 0, |hit| ranks.push(hit.leaf_rank))?;

let mut found = Vec::new();
for batch in ranks.chunks(64) {
    stream.payloads_at_ranks_each(batch, |_, blob| {
        if blob.ends_with(b"7") {
            found.push(blob.to_vec());
        }
    })?;
    if found.len() >= 5 {
        break;
    }
}
assert!(found.len() >= 5 && found.len() < 64);
# Ok(())
# }
# #[cfg(not(feature = "stream"))]
# fn main() {}
```

For a remote-tuned layout, `to_bytes_interleaved` stores each node's box and child
pointer together, so a level costs one fetch instead of two *dependent* ones: in
the default layout the survivors' indices cannot be requested until the box tests
have picked them. Reads within one fetch go out concurrently, so this halves the
round-trip depth rather than the read count — measured on a 1M-item index and a
160k-hit query, 433 reads in 4 dependent waves against 364 reads in 2. It is a
win on a remote source and nothing on a local file. It costs bytes on wide
queries (11.6 MB against 5.4 MB here): the ids share records with the boxes, so
the shortcut below cannot fetch one without the other.

**Covered subtrees.** When the query's `contains_box` accepts a node, the reader
takes the whole subtree by its leaf range and fetches only the item ids, not the
boxes below the node. Box queries and the built-in regions do this; a region of
your own does once it implements `contains_box`. On 1M 3D boxes a window with
half the items reads 14.1 MB instead of 35.9 MB, and one with 65k hits 3.2 MB
instead of 5.8 MB ([table](performance.md#streaming-covered-subtrees)). Narrow
queries cover no subtree and read what they always did. Skipping boxes splits
some long runs, so a wide query may issue **more** reads than without it (1084 to
1220 for the half window, 4 to 669 for the whole extent), in the same number of
dependent waves. If requests cost you more than bytes, or `max_reads` is tight,
raise `coalesce_gap_bytes`: at 256 KiB the whole extent is 19 reads.

**Cold open.** `open` starts with one speculative read of the file's head
(`StreamLimits::open_head_bytes`, 16 KiB by default). That holds the superblock,
the chunk directory and the `TREE` descriptor of an ordinary file and all of a
small one. Everything the head misses — the payload descriptors and the
directory — is then located at once, so the async reader fetches it as one
concurrent batch: a cold open is two dependent round trips whatever the layout,
where it used to be one per step (4 to 8). The sync reader issues the same batch
as consecutive reads, merged where they are within `coalesce_gap_bytes`. The
price is at most the unused part of the head. A source whose length is unknown
and shorter than the head fails that read and falls back to the superblock;
`open_head_bytes = Some(0)` reads the superblock alone first.

**Cost in practice.** A query streams only the byte ranges its traversal
touches. Cost scales with the result rather than the file size, and the read
count is deterministic (machine-independent). The upper tree levels (the
"directory") are read once at `open`. With `into_directory` / `from_directory`
you reuse that parsed directory across queries and supply a fresh reader each
time, so its reads are never repaid. That is the pattern for one reader per
request. With the internal levels cached a small window over a 1M-item (about 100
MB) file streams roughly 6 ranged reads. Caching the whole tree drops a point
query to 1 or 2 reads, which happens for small files or with a larger
`StreamLimits::directory_budget_bytes`. The cached directory holds only the
internal levels (about `num_items / node_size` nodes, roughly 2.7 MB for 1M
items), so its footprint shrinks per item as the file grows. A runnable
Cloudflare Worker and R2 example lives in
[`wasm-demo/worker`](../wasm-demo/worker). It serves a 100 MB index straight from
object storage at about 6 range reads per query and uses roughly 10 MB of the
Worker's 128 MB isolate.

The second knob is `StreamLimits::coalesce_gap_bytes`: records (tree nodes or
payload blobs) within this many bytes of each other are fetched in one read. The
default is small (a few KB). Raising it to ~128-256 KB over-reads the gaps to
collapse round-trips, which is a strong win on a remote source and waste on a
local one, so set it for the source you have. It is bounded by `max_read_bytes`,
so a broad query still aborts rather than over-reading without limit. On a 1M
file a wide window drops from tens of reads to a handful with both this and a
roomy directory budget.

Direct variable-width payload queries use `coalesce_gap_bytes` on the offset
table. By default each offset run yields one body read, even when a skipped
record is large. Set `StreamLimits::payload_body_gap_bytes = Some(4096)` to
regroup the selected bodies after decoding the offsets. Gaps up to and
including 4096 bytes still merge. Zero joins adjacent bodies. The setting
leaves fixed records, prefix queries and explicit rank reads unchanged.

For example, selecting the outer records of [64 B, 1 MiB, 64 B] with the
tree cached and no alignment reads 32 B of offsets plus two 64 B bodies
instead of one 1,048,704 B body range. This trades one extra read for 1 MiB
saved. Both body reads can share an async wave. Alignment may fetch some
skipped bytes again, so use `max_read_bytes` for a total physical byte cap.

`StreamLimits::align_bytes` is for a source behind a caching proxy (a CDN,
nginx `slice`). The proxy keys on the exact byte range, so without it two
queries that read overlapping ranges never share a cache entry. With a block
size set (16 or 64 KiB), every query read is widened to whole blocks and reads
that land in the same block merge into one, so all clients ask for the same few
keys. It is off by default because it costs bytes: on a 1M-item file a point
query reads 1 KB exact, 64 KB with 16 KiB blocks and 256 KB with 64 KiB blocks,
for the same 4 reads. Wide windows save some reads (49 to 35 at 64 KiB, fewer
still async, where a whole batch merges). The blocks are charged against
`max_read_bytes`. Keep them small: whole-megabyte blocks turn a handful of point
hits into megabytes read. The sync reader checks the budget for each new
physical read before preparing its buffers. Bytes served from the previous
aligned fetch are already paid for. These are I/O limits, and query state and
result storage use additional memory. The open reads are the same for every
client and stay exact.

`StreamLimits::prefix_coalesce_gap_bytes` is the same knob for the queries that
read only the first few bytes of each matching payload. It defaults to the
requested prefix length, which never skips more than one prefix worth of bytes
and therefore never merges once bodies are larger than twice the prefix — so
such a scan issues one read per match. That is right for a local file and very
wrong over object storage; raise it there. See
[internals](internals/payload-prefix-scans.md) for the measured trade and the
body sizes at which it flips.

**Compact `f32` streaming:** `StreamIndex2DF32` / `StreamIndex3DF32` stream a
compact `f32`-box file for half the box bytes over the wire, with the same
sync and async `search` / `count` / `search_payloads` / `search_region` /
`count_region` / `search_payloads_region` API. The stored boxes are
rounded outward, so results are a conservative superset (filter against your own
`f64` boxes for exact). Write the file with the scalar `Index3DF32` or the SIMD
`SimdIndex3DF32`; `.interleaved()` on its `serialize()` builder enables the
one-read-per-level layout, and a triangle payload makes it a compact streamable
mesh BVH — all without the `simd` feature.

**What does not stream:** nearest-neighbor and raycast queries are in-memory only.
Their best-first traversal jumps around the tree, so adjacent reads do not
coalesce and streaming would be a read per node — load those with `from_bytes` or
a memory map instead.

Compared with a memory map, streaming trades per-query I/O for never needing the
whole file local or mapped — which is what makes a planet-scale index servable
straight from object storage. Untrusted and remote bytes are handled safely; see
[SAFETY.md](../SAFETY.md).
