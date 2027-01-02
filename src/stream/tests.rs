use super::*;
use crate::LoadError;
use crate::persistence::{
    CHUNK_ENTRY_LEN, PYLD_DESC_LEN, SUPERBLOCK_LEN, TAG_PYLD, TAG_TREE, TREE_DESC_LEN,
};
use crate::{Box2D, Index2DBuilder};
use std::cell::RefCell;
use std::io;
use std::ops::Range;

/// Build a deterministic index of `n` unit boxes on a diagonal.
fn build_bytes(n: usize, node_size: usize) -> Vec<u8> {
    let mut builder = Index2DBuilder::new(n).node_size(node_size);
    for i in 0..n {
        let v = i as f64;
        builder.add(Box2D::new(v, v, v + 0.5, v + 0.5));
    }
    builder.finish().unwrap().to_bytes()
}

/// A `RangeReader` that counts reads and bytes, to prove `open` is bounded.
struct CountingReader<R> {
    inner: R,
    reads: RefCell<usize>,
    bytes: RefCell<u64>,
}

impl<R: RangeReader> CountingReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            reads: RefCell::new(0),
            bytes: RefCell::new(0),
        }
    }
}

impl<R: RangeReader> RangeReader for CountingReader<R> {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        *self.reads.borrow_mut() += 1;
        *self.bytes.borrow_mut() += buf.len() as u64;
        self.inner.read_exact_at(offset, buf)
    }

    fn len(&self) -> Option<u64> {
        self.inner.len()
    }
}

fn open_slice(bytes: Vec<u8>) -> StreamIndex2D<SliceReader<Vec<u8>>> {
    StreamIndex2D::open(SliceReader::new(bytes)).expect("open should succeed")
}

fn open_slice_counting(bytes: Vec<u8>) -> StreamIndex2D<CountingReader<SliceReader<Vec<u8>>>> {
    StreamIndex2D::open(CountingReader::new(SliceReader::new(bytes))).expect("open should succeed")
}

#[test]
fn metadata_matches_owned_across_sizes() {
    for &n in &[0usize, 1, 16, 17, 1000] {
        let mut builder = Index2DBuilder::new(n).node_size(16);
        for i in 0..n {
            let v = i as f64;
            builder.add(Box2D::new(v, v, v + 0.5, v + 0.5));
        }
        let owned = builder.finish().unwrap();
        let bytes = owned.to_bytes();

        let stream = open_slice(bytes);
        assert_eq!(stream.num_items(), owned.num_items(), "n={n}");
        assert_eq!(stream.node_size(), owned.node_size(), "n={n}");
        assert_eq!(stream.is_empty(), n == 0, "n={n}");
        assert_eq!(stream.extent(), owned.extent(), "n={n}");
    }
}

#[test]
fn from_directory_reuses_directory_without_io() {
    // Large enough that the leaf level exceeds the directory budget, so a
    // query genuinely streams leaves (and the reattach saving is visible).
    let bytes = build_bytes(50_000, 16);
    let q = Box2D::new(100.0, 100.0, 140.0, 140.0);

    // Open once over a counting reader: this pays the directory reads.
    let idx = StreamIndex2D::open(CountingReader::new(SliceReader::new(bytes.clone()))).unwrap();
    let expected = idx.search(q).unwrap();
    let (dir, reader) = idx.into_directory();
    let open_plus_query_reads = *reader.reads.borrow();
    assert!(open_plus_query_reads > 0);

    // Reattach a FRESH reader from the cached directory: zero I/O until a query.
    let idx2 =
        StreamIndex2D::from_directory(&dir, CountingReader::new(SliceReader::new(bytes.clone())))
            .unwrap();
    assert_eq!(
        *idx2.core.reader.reads.borrow(),
        0,
        "from_directory must not read"
    );

    // The query returns the identical result and reads only its own descent,
    // never re-reading the directory.
    let got = idx2.search(q).unwrap();
    assert_eq!(got, expected);
    let query_only_reads = *idx2.core.reader.reads.borrow();
    assert!(query_only_reads > 0);
    assert!(
        query_only_reads < open_plus_query_reads,
        "reattached query ({query_only_reads}) should read less than open+query ({open_plus_query_reads})"
    );
    assert_eq!(dir.num_items(), 50_000);
}

#[test]
fn larger_directory_budget_cuts_per_query_reads() {
    let bytes = build_bytes(50_000, 16);
    let q = Box2D::new(100.0, 100.0, 140.0, 140.0);

    // Per-query reads (excluding the one-time open) and the hit set, for a
    // given directory budget.
    let query_cost = |budget: Option<u64>| -> (usize, Vec<usize>) {
        let limits = StreamLimits {
            directory_budget_bytes: budget,
            ..Default::default()
        };
        let idx = StreamIndex2D::open_with_limits(
            CountingReader::new(SliceReader::new(bytes.clone())),
            limits,
        )
        .unwrap();
        let after_open = *idx.core.reader.reads.borrow();
        let hits = idx.search(q).unwrap();
        let after_query = *idx.core.reader.reads.borrow();
        (after_query - after_open, hits)
    };

    let (default_reads, default_hits) = query_cost(None);
    // A budget large enough to cache the whole tree: the query reads nothing.
    let (big_reads, big_hits) = query_cost(Some(64 * 1024 * 1024));

    assert_eq!(default_hits, big_hits, "budget must not change results");
    assert!(
        default_reads > 0,
        "default budget should still stream leaves"
    );
    assert!(
        big_reads < default_reads,
        "bigger directory ({big_reads}) should read less per query than default ({default_reads})"
    );
}

/// Boxes scattered across the extent (multiplicative hash), so a window
/// query's hits land on non-contiguous leaf runs — what makes a wider
/// coalesce gap merge reads. The diagonal `build_bytes` keeps hits
/// contiguous, which already coalesce into one run.
fn build_scattered_bytes(n: usize) -> Vec<u8> {
    let mut b = Index2DBuilder::new(n).node_size(16);
    for i in 0..n {
        let x = (i.wrapping_mul(2_654_435_761) % 1000) as f64;
        let y = (i.wrapping_mul(40_503) % 1000) as f64;
        b.add(Box2D::new(x, y, x + 2.0, y + 2.0));
    }
    b.finish().unwrap().to_bytes()
}

#[test]
fn larger_coalesce_gap_cuts_per_query_reads() {
    let bytes = build_scattered_bytes(50_000);
    let q = Box2D::new(0.0, 0.0, 200.0, 200.0);

    let query_cost = |gap: Option<u64>| -> (usize, Vec<usize>) {
        let limits = StreamLimits {
            coalesce_gap_bytes: gap,
            ..Default::default()
        };
        let idx = StreamIndex2D::open_with_limits(
            CountingReader::new(SliceReader::new(bytes.clone())),
            limits,
        )
        .unwrap();
        let after_open = *idx.core.reader.reads.borrow();
        let mut hits = idx.search(q).unwrap();
        hits.sort_unstable();
        let after_query = *idx.core.reader.reads.borrow();
        (after_query - after_open, hits)
    };

    let (default_reads, default_hits) = query_cost(None);
    let (wide_reads, wide_hits) = query_cost(Some(256 * 1024));

    assert_eq!(default_hits, wide_hits, "gap must not change results");
    assert!(default_reads > 0, "leaves should stream at this size");
    assert!(
        wide_reads < default_reads,
        "wider gap ({wide_reads}) should read less than default ({default_reads})"
    );
}

#[test]
fn from_directory_rejects_dimension_mismatch() {
    // A 3D directory reattached as a 2D index must be refused, not misread.
    let mut b = crate::Index3DBuilder::new(64);
    for i in 0..64 {
        let v = i as f64;
        b.add(crate::Box3D::new(v, v, v, v + 1.0, v + 1.0, v + 1.0));
    }
    let bytes = b.finish().unwrap().to_bytes();
    let idx3d = StreamIndex3D::open(SliceReader::new(bytes)).unwrap();
    let (dir3d, _reader) = idx3d.into_directory();
    match StreamIndex2D::from_directory(&dir3d, SliceReader::new(Vec::new())) {
        Err(StreamError::Format(LoadError::UnsupportedVersion)) => {}
        Err(other) => panic!("expected dimension-mismatch rejection, got {other:?}"),
        Ok(_) => panic!("a 3D directory must not reattach as a 2D index"),
    }
}

#[test]
fn rejects_bad_magic() {
    let mut bytes = build_bytes(10, 16);
    bytes[0] ^= 0xFF;
    match StreamIndex2D::open(SliceReader::new(bytes)) {
        Err(StreamError::Format(LoadError::BadMagic)) => {}
        Ok(_) => panic!("expected BadMagic, got a valid index"),
        Err(other) => panic!("expected BadMagic, got {other:?}"),
    }
}

#[test]
fn rejects_wrong_variant() {
    // 3D bytes opened as a 2D stream must be rejected on the flags check.
    let mut builder = crate::Index3DBuilder::new(8);
    for i in 0..8 {
        let v = i as f64;
        builder.add(crate::Box3D::new(v, v, v, v + 1.0, v + 1.0, v + 1.0));
    }
    let bytes = builder.finish().unwrap().to_bytes();
    match StreamIndex2D::open(SliceReader::new(bytes)) {
        Err(StreamError::Format(LoadError::UnsupportedVersion)) => {}
        Ok(_) => panic!("expected a flag-mismatch rejection, got a valid index"),
        Err(other) => panic!("expected UnsupportedVersion (flag mismatch), got {other:?}"),
    }
}

#[test]
fn rejects_length_mismatch() {
    let mut bytes = build_bytes(10, 16);
    bytes.push(0); // one trailing byte the header does not account for
    match StreamIndex2D::open(SliceReader::new(bytes)) {
        Err(StreamError::Format(LoadError::LengthMismatch { .. })) => {}
        Ok(_) => panic!("expected LengthMismatch, got a valid index"),
        Err(other) => panic!("expected LengthMismatch, got {other:?}"),
    }
}

#[test]
fn rejects_truncated_header() {
    let bytes = build_bytes(10, 16);
    let short = bytes[..40].to_vec(); // superblock plus an incomplete directory
    match StreamIndex2D::open(SliceReader::new(short)) {
        Err(StreamError::Format(LoadError::Truncated)) => {}
        Ok(_) => panic!("expected UnexpectedEof, got a valid index"),
        Err(other) => panic!("expected Truncated, got {other:?}"),
    }
}

#[test]
fn open_is_bounded_and_does_not_read_everything() {
    // A large index: open must touch only header + level_bounds + the two
    // directory ranges, reading far less than the whole file.
    let bytes = build_bytes(100_000, 16);
    let file_len = bytes.len() as u64;
    let reader = CountingReader::new(SliceReader::new(bytes));
    let stream = StreamIndex2D::open(reader).unwrap();

    let reads = *stream.core.reader.reads.borrow();
    let read_bytes = *stream.core.reader.bytes.borrow();
    // open: the speculative head (superblock, chunk directory and TREE
    // descriptor) + the two directory ranges.
    assert_eq!(reads, 3, "open should issue exactly 3 reads, did {reads}");
    assert!(
        read_bytes * 4 < file_len,
        "open read {read_bytes} of {file_len} bytes; should be a small fraction"
    );
}

/// Reads the sync `open` issues for `bytes` under `limits` and its hits for
/// one query (so a changed read plan is also checked for correctness).
fn open_reads<R: RangeReader>(
    reader: R,
    limits: StreamLimits,
    payloads: bool,
) -> (usize, u64, Vec<usize>) {
    let stream = StreamIndex2D::open_with_limits(CountingReader::new(reader), limits).unwrap();
    let reads = *stream.core.reader.reads.borrow();
    let bytes = *stream.core.reader.bytes.borrow();
    let q = Box2D::new(300.0, 300.0, 360.0, 360.0);
    let mut hits = if payloads {
        stream
            .search_payloads(q)
            .unwrap()
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    } else {
        stream.search(q).unwrap()
    };
    hits.sort_unstable();
    (reads, bytes, hits)
}

#[test]
fn cold_open_reads_the_head_then_only_what_it_misses() {
    let (owned, soa) = random_owned(20_000, 0x0C01);
    let q = Box2D::new(300.0, 300.0, 360.0, 360.0);
    let mut want = owned.search(q);
    want.sort_unstable();
    let interleaved = owned.serialize().interleaved().to_bytes().unwrap();
    let payloads: Vec<Vec<u8>> = (0..20_000)
        .map(|i| format!("payload-{i}").into_bytes())
        .collect();
    let with_payload = owned.serialize().payloads(&payloads).to_bytes().unwrap();
    let with_prefix = owned
        .serialize()
        .payloads(&payloads)
        .payload_prefix_len(8)
        .to_bytes()
        .unwrap();

    // (bytes, has payload, reads with the default head, reads with no head)
    // Default head: head, then the directory boxes and indices (SoA), the
    // payload descriptor riding along with the indices it follows, the
    // offset table's last entry and the prefix descriptor.
    let cases = [
        (&soa, false, 3, 5),
        (&interleaved, false, 2, 4),
        (&with_payload, true, 4, 7),
        (&with_prefix, true, 5, 8),
    ];
    for (bytes, payload, head_reads, old_reads) in cases {
        let (reads, _, hits) = open_reads(
            SliceReader::new(bytes.clone()),
            StreamLimits::default(),
            payload,
        );
        assert_eq!(reads, head_reads);
        assert_eq!(hits, want);
        // A zero head reads the superblock alone first: the step-by-step open.
        let no_head = StreamLimits {
            open_head_bytes: Some(0),
            ..StreamLimits::default()
        };
        let (reads, _, hits) = open_reads(SliceReader::new(bytes.clone()), no_head, payload);
        assert_eq!(reads, old_reads);
        assert_eq!(hits, want);
    }
}

#[test]
fn cold_open_of_a_file_smaller_than_the_head_is_one_read() {
    let (owned, bytes) = random_owned(100, 0x0C02);
    assert!((bytes.len() as u64) < 16 * 1024);
    let q = Box2D::new(300.0, 300.0, 360.0, 360.0);
    let mut want = owned.search(q);
    want.sort_unstable();
    let (reads, read_bytes, hits) = open_reads(
        SliceReader::new(bytes.clone()),
        StreamLimits::default(),
        false,
    );
    assert_eq!(reads, 1);
    assert_eq!(
        read_bytes,
        bytes.len() as u64,
        "the head is clamped to the file"
    );
    assert_eq!(hits, want);

    // A source that hides its length makes the head read fail short; open
    // falls back to the superblock and still succeeds.
    let (reads, _, hits) = open_reads(
        NoLenReader(SliceReader::new(bytes)),
        StreamLimits::default(),
        false,
    );
    assert_eq!(
        reads,
        1 + 1 + 3,
        "failed head, superblock, then one read per step"
    );
    assert_eq!(hits, want);
}

#[test]
fn directory_covers_all_levels_above_the_leaves() {
    // With the default budget the directory should reach down to (but not
    // include) the leaf level for a mid-sized index, so traversal only ever
    // streams the leaves.
    let bytes = build_bytes(50_000, 16);
    let stream = open_slice(bytes);
    // Leaf level ends at level_bounds[0] = num_items; the directory starting
    // exactly there means every internal level is cached.
    assert_eq!(stream.core.dir_node_start, stream.core.level_bounds[0]);
}

/// Build random boxes; return both the owned index and its serialized bytes.
fn random_owned(n: usize, seed: u64) -> (crate::Index2D, Vec<u8>) {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    let mut rng = StdRng::seed_from_u64(seed);
    let mut builder = Index2DBuilder::new(n).node_size(16);
    for _ in 0..n {
        let cx: f64 = rng.random_range(0.0..1000.0);
        let cy: f64 = rng.random_range(0.0..1000.0);
        let w: f64 = rng.random_range(0.1..10.0);
        let h: f64 = rng.random_range(0.1..10.0);
        builder.add(Box2D::new(cx, cy, cx + w, cy + h));
    }
    let owned = builder.finish().unwrap();
    let bytes = owned.to_bytes();
    (owned, bytes)
}

#[test]
fn streamed_search_matches_owned() {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    // 20k items so the leaf level (> the 8192-node directory budget) is
    // genuinely streamed and coalesced, not served entirely from cache.
    let (owned, bytes) = random_owned(20_000, 0xC0FFEE);
    let stream = open_slice(bytes);
    assert!(stream.core.dir_node_start > 0, "leaves should be streamed");

    let mut rng = StdRng::seed_from_u64(0xBEEF);
    for _ in 0..200 {
        let qx: f64 = rng.random_range(0.0..1000.0);
        let qy: f64 = rng.random_range(0.0..1000.0);
        let qw: f64 = rng.random_range(0.0..200.0);
        let qh: f64 = rng.random_range(0.0..200.0);
        let query = Box2D::new(qx, qy, qx + qw, qy + qh);

        let mut streamed = stream.search(query).unwrap();
        let mut owned_hits = owned.search(query);
        streamed.sort_unstable();
        owned_hits.sort_unstable();
        assert_eq!(streamed, owned_hits, "query {query:?}");
    }
}

#[test]
fn edge_queries_match_owned() {
    let (owned, bytes) = random_owned(20_000, 0x1234);
    let stream = open_slice(bytes);

    // Full extent: every item.
    let full = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);
    let mut a = stream.search(full).unwrap();
    let mut b = owned.search(full);
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b);
    assert_eq!(a.len(), 20_000);

    // No match: far away.
    assert!(
        stream
            .search(Box2D::new(1e9, 1e9, 1e9 + 1.0, 1e9 + 1.0))
            .unwrap()
            .is_empty()
    );

    // Empty index.
    let empty = open_slice(build_bytes(0, 16));
    assert!(
        empty
            .search(Box2D::new(0.0, 0.0, 1.0, 1.0))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn query_streams_only_a_small_part_of_the_leaves() {
    // A tight query over a large index should fetch only a few leaf groups,
    // not the whole leaf section.
    let (_, bytes) = random_owned(50_000, 0x77);
    let file_len = bytes.len() as u64;
    let stream = StreamIndex2D::open(CountingReader::new(SliceReader::new(bytes))).unwrap();

    let reads_after_open = *stream.core.reader.reads.borrow();
    let bytes_after_open = *stream.core.reader.bytes.borrow();

    let _ = stream
        .search(Box2D::new(500.0, 500.0, 505.0, 505.0))
        .unwrap();

    let query_reads = *stream.core.reader.reads.borrow() - reads_after_open;
    let query_bytes = *stream.core.reader.bytes.borrow() - bytes_after_open;
    assert!(query_reads <= 8, "tight query issued {query_reads} reads");
    assert!(
        query_bytes * 8 < file_len,
        "tight query read {query_bytes} of {file_len} bytes"
    );
}

#[test]
fn streamed_region_matches_owned_and_prunes() {
    use crate::ConvexPolygon2D;

    let (owned, bytes) = random_owned(20_000, 0x0E6107);
    let stream = open_slice(bytes.clone());
    assert!(stream.core.dir_node_start > 0, "leaves should be streamed");

    // A right triangle filling half of its [100, 100, 500, 500] bounding box.
    let poly = ConvexPolygon2D::new(vec![[100.0, 100.0], [500.0, 100.0], [100.0, 500.0]]);

    // Correctness: streamed region search matches the in-memory region search.
    let mut streamed = stream.search_region(&poly).unwrap();
    let mut owned_hits = owned.search(&poly);
    streamed.sort_unstable();
    owned_hits.sort_unstable();
    assert_eq!(streamed, owned_hits);

    // Pruning: the triangle reads fewer bytes than its full bounding box, since
    // subtrees that fall outside it are pruned during the streamed descent.
    let region_bytes = {
        let s = StreamIndex2D::open(CountingReader::new(SliceReader::new(bytes.clone()))).unwrap();
        let base = *s.core.reader.bytes.borrow();
        let _ = s.search_region(&poly).unwrap();
        *s.core.reader.bytes.borrow() - base
    };
    let bbox = Box2D::new(100.0, 100.0, 500.0, 500.0);
    let bbox_bytes = {
        let s = StreamIndex2D::open(CountingReader::new(SliceReader::new(bytes))).unwrap();
        let base = *s.core.reader.bytes.borrow();
        let _ = s.search(bbox).unwrap();
        *s.core.reader.bytes.borrow() - base
    };
    assert!(
        region_bytes < bbox_bytes,
        "region read {region_bytes} bytes, bbox read {bbox_bytes}"
    );
}

#[test]
fn streamed_region_3d_box_query_matches_box_search() {
    use crate::{Box3D, Index3DBuilder};

    let mut builder = Index3DBuilder::new(4000).node_size(16);
    let mut seed = 0x3D_5EEDu64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..4000 {
        let (x, y, z) = (rnd() * 100.0, rnd() * 100.0, rnd() * 100.0);
        builder.add(Box3D::new(x, y, z, x + 1.0, y + 1.0, z + 1.0));
    }
    let bytes = builder.finish().unwrap().to_bytes();
    let stream = StreamIndex3D::open(SliceReader::new(bytes)).unwrap();

    // `Box3D` implements `Overlaps3D`, so the region query with a box must equal
    // the plain box query — confirms the 3D region wrapper is wired up.
    let q = Box3D::new(10.0, 10.0, 10.0, 40.0, 40.0, 40.0);
    let mut region = stream.search_region(&q).unwrap();
    let mut boxed = stream.search(q).unwrap();
    region.sort_unstable();
    boxed.sort_unstable();
    assert_eq!(region, boxed);
}

#[test]
#[cfg(any(unix, windows))]
fn file_reader_search_matches_owned() {
    let (owned, bytes) = random_owned(20_000, 0xF11E);
    let path = std::env::temp_dir().join(format!(
        "psi_stream_{}_{}.psindex",
        std::process::id(),
        "search"
    ));
    std::fs::write(&path, &bytes).unwrap();

    let stream = StreamIndex2D::open(FileReader::open(&path).unwrap()).unwrap();
    let query = Box2D::new(400.0, 400.0, 460.0, 460.0);
    let mut streamed = stream.search(query).unwrap();
    let mut owned_hits = owned.search(query);
    streamed.sort_unstable();
    owned_hits.sort_unstable();
    assert_eq!(streamed, owned_hits);

    std::fs::remove_file(&path).ok();
}

#[test]
fn streamed_search_matches_owned_3d() {
    use crate::{Box3D, Index3DBuilder};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    let mut rng = StdRng::seed_from_u64(0x3D3D);
    let n = 20_000;
    let mut builder = Index3DBuilder::new(n).node_size(16);
    for _ in 0..n {
        let cx: f64 = rng.random_range(0.0..1000.0);
        let cy: f64 = rng.random_range(0.0..1000.0);
        let cz: f64 = rng.random_range(0.0..1000.0);
        let w: f64 = rng.random_range(0.1..10.0);
        let h: f64 = rng.random_range(0.1..10.0);
        let d: f64 = rng.random_range(0.1..10.0);
        builder.add(Box3D::new(cx, cy, cz, cx + w, cy + h, cz + d));
    }
    let owned = builder.finish().unwrap();
    let stream = StreamIndex3D::open(SliceReader::new(owned.to_bytes())).unwrap();
    assert!(stream.core.dir_node_start > 0, "leaves should be streamed");

    for _ in 0..200 {
        let qx: f64 = rng.random_range(0.0..1000.0);
        let qy: f64 = rng.random_range(0.0..1000.0);
        let qz: f64 = rng.random_range(0.0..1000.0);
        let q = Box3D::new(qx, qy, qz, qx + 200.0, qy + 200.0, qz + 200.0);
        let mut streamed = stream.search(q).unwrap();
        let mut owned_hits = owned.search(q);
        streamed.sort_unstable();
        owned_hits.sort_unstable();
        assert_eq!(streamed, owned_hits, "query {q:?}");
    }
}

#[test]
fn three_d_bytes_rejected_as_2d_and_vice_versa() {
    // A 2D index opened as a 3D stream (and the reverse) must be rejected on
    // the flags check, never misread.
    let two_d = build_bytes(64, 16);
    match StreamIndex3D::open(SliceReader::new(two_d)) {
        Err(StreamError::Format(LoadError::UnsupportedVersion)) => {}
        Ok(_) => panic!("2D-as-3D should be rejected, got a valid index"),
        Err(other) => panic!("2D-as-3D should be rejected, got {other:?}"),
    }
}

// ---- Hardening: untrusted / adversarial input ----

/// A reader that hides its length, like a plain HTTP source without a HEAD.
/// `open` then skips the exact-length cross-check.
struct NoLenReader<R>(R);

impl<R: RangeReader> RangeReader for NoLenReader<R> {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.0.read_exact_at(offset, buf)
    }
    fn len(&self) -> Option<u64> {
        None
    }
}

fn set_chunk_count(bytes: &mut [u8], chunk_count: u32) {
    bytes[16..20].copy_from_slice(&chunk_count.to_le_bytes());
}

fn set_first_chunk_len(bytes: &mut [u8], len: u64) {
    bytes[48..56].copy_from_slice(&len.to_le_bytes());
}

#[test]
fn rejects_huge_chunk_count_before_directory_allocation() {
    let mut bytes = build_bytes(1, 16);
    set_chunk_count(&mut bytes, u32::MAX);
    match StreamIndex2D::open(SliceReader::new(bytes)) {
        Err(StreamError::Format(LoadError::Truncated)) => {}
        Ok(_) => panic!("expected huge directory rejection, got a valid index"),
        Err(other) => panic!("expected Truncated for huge directory, got {other:?}"),
    }
}

#[test]
fn rejects_unknown_length_huge_chunk_count_at_sane_cap() {
    let mut bytes = build_bytes(1, 16);
    set_chunk_count(&mut bytes, 1025);
    match StreamIndex2D::open(NoLenReader(SliceReader::new(bytes))) {
        Err(StreamError::Format(LoadError::InvalidTree)) => {}
        Ok(_) => panic!("expected unknown-length directory cap rejection, got a valid index"),
        Err(other) => panic!("expected InvalidTree for oversized directory, got {other:?}"),
    }
}

#[test]
fn rejects_chunk_end_overflow_before_alignment() {
    let mut bytes = build_bytes(1, 16);
    set_first_chunk_len(&mut bytes, u64::MAX);
    match StreamIndex2D::open(SliceReader::new(bytes)) {
        Err(StreamError::Format(LoadError::IntegerOverflow)) => {}
        Ok(_) => panic!("expected chunk length overflow rejection, got a valid index"),
        Err(other) => panic!("expected IntegerOverflow for chunk length, got {other:?}"),
    }
}

/// Byte offset of the index section (start of the `TREE` chunk's indices, for
/// the SoA layout) — the streaming core already resolved it as `idx0`.
fn indices_offset(stream: &StreamIndex2D<SliceReader<Vec<u8>>>) -> usize {
    stream.core.idx0 as usize
}

#[test]
fn fully_cached_small_index_search_matches_owned() {
    // Small enough that the whole tree (incl. leaves) fits the directory
    // budget, so search is served entirely from cache — exercises the
    // cached-copy path of `gather` end to end.
    let (owned, bytes) = random_owned(500, 0x5A5A);
    let stream = open_slice(bytes);
    assert_eq!(stream.core.dir_node_start, 0, "whole tree should be cached");

    for q in [
        Box2D::new(0.0, 0.0, 500.0, 500.0),
        Box2D::new(100.0, 100.0, 120.0, 120.0),
        Box2D::new(-9.0, -9.0, -8.0, -8.0),
    ] {
        let mut a = stream.search(q).unwrap();
        let mut b = owned.search(q);
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "query {q:?}");
    }
}

#[test]
fn unknown_length_reader_works() {
    let (owned, bytes) = random_owned(20_000, 0xA11);
    let stream = StreamIndex2D::open(NoLenReader(SliceReader::new(bytes))).unwrap();
    let q = Box2D::new(300.0, 300.0, 360.0, 360.0);
    let mut a = stream.search(q).unwrap();
    let mut b = owned.search(q);
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b);
}

#[test]
fn too_short_body_rejected() {
    let mut bytes = build_bytes(1000, 16);
    bytes.truncate(bytes.len() - 8); // drop one index entry
    // The TREE chunk now claims more bytes than the file holds.
    match StreamIndex2D::open(SliceReader::new(bytes)) {
        Err(StreamError::Format(LoadError::InvalidTree | LoadError::LengthMismatch { .. })) => {}
        Ok(_) => panic!("expected rejection, got a valid index"),
        Err(other) => panic!("expected InvalidTree/LengthMismatch, got {other:?}"),
    }
}

#[test]
fn corrupt_leaf_index_is_rejected_not_misread() {
    let (_, mut bytes) = random_owned(1000, 0x9);
    let idx0 = indices_offset(&open_slice(bytes.clone()));
    // Leaf position 0 -> an item id far beyond num_items.
    bytes[idx0..idx0 + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    let stream = open_slice(bytes); // open does not validate indices
    match stream.search(Box2D::new(-1.0, -1.0, 2000.0, 2000.0)) {
        Err(StreamError::Format(LoadError::InvalidTree | LoadError::IntegerOverflow)) => {}
        other => panic!("expected a rejection, got {other:?}"),
    }
}

#[test]
fn corrupt_internal_pointer_is_rejected_not_misread() {
    let (_, mut bytes) = random_owned(1000, 0xA);
    let opened = open_slice(bytes.clone());
    let idx0 = indices_offset(&opened);
    let num_items = opened.core.num_items;
    // First internal node (position num_items) -> a child pointer out of range.
    let off = idx0 + num_items * 8;
    bytes[off..off + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    let stream = open_slice(bytes);
    // A region that never claims containment, so the descent follows the pointer.
    struct Everything;
    impl crate::Overlaps2D for Everything {
        fn overlaps_box(&self, _: Box2D) -> bool {
            true
        }
    }
    match stream.search_region(&Everything) {
        Err(StreamError::Format(LoadError::InvalidTree | LoadError::IntegerOverflow)) => {}
        other => panic!("expected a rejection, got {other:?}"),
    }
    // A window over the whole tree takes it by its leaf range and never reads it.
    let full = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);
    assert_eq!(stream.search(full).unwrap().len(), num_items);
}

#[test]
fn pointers_into_a_covered_range_do_not_repeat_items() {
    // Hostile pointers: every internal node claims the first child group, so cut
    // nodes lead into leaves an accepted sibling already covers.
    for interleaved in [false, true] {
        let (owned, soa) = random_owned(1000, 0xC0B);
        let mut bytes = if interleaved {
            owned.to_bytes_interleaved()
        } else {
            soa
        };
        let (at, stride, num_items, level1_end) = {
            let opened = open_slice(bytes.clone());
            let core = &opened.core;
            let (at, stride) = if interleaved {
                (core.box0 as usize + core.record, core.box_stride)
            } else {
                (core.idx0 as usize, 8)
            };
            (at, stride, core.num_items, core.level_bounds[1])
        };
        for pos in num_items..level1_end {
            let off = at + pos * stride;
            bytes[off..off + 8].copy_from_slice(&0u64.to_le_bytes());
        }
        let stream = open_slice(bytes);
        for hi in [200.0, 500.0, 800.0] {
            let mut ids = stream.search(Box2D::new(0.0, 0.0, hi, hi)).unwrap();
            ids.sort_unstable();
            let found = ids.len();
            ids.dedup();
            assert_eq!(ids.len(), found);
        }
    }
}

#[test]
fn deep_tree_small_node_size_matches_owned() {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    // node_size 4 + 30k items: a deep tree where both the leaves and the
    // level above them are streamed (directory caches only higher levels),
    // exercising coalesced streaming of internal nodes, not just leaves.
    let mut rng = StdRng::seed_from_u64(0xDEE9);
    let n = 30_000;
    let mut builder = Index2DBuilder::new(n).node_size(4);
    for _ in 0..n {
        let cx: f64 = rng.random_range(0.0..1000.0);
        let cy: f64 = rng.random_range(0.0..1000.0);
        let w: f64 = rng.random_range(0.1..10.0);
        let h: f64 = rng.random_range(0.1..10.0);
        builder.add(Box2D::new(cx, cy, cx + w, cy + h));
    }
    let owned = builder.finish().unwrap();
    let stream = open_slice(owned.to_bytes());
    assert!(stream.core.level_count >= 7, "tree should be deep");
    assert!(
        stream.core.dir_node_start > stream.core.level_bounds[0],
        "at least leaves and the level above should be streamed"
    );

    for _ in 0..100 {
        let qx: f64 = rng.random_range(0.0..1000.0);
        let qy: f64 = rng.random_range(0.0..1000.0);
        let q = Box2D::new(qx, qy, qx + 150.0, qy + 150.0);
        let mut a = stream.search(q).unwrap();
        let mut b = owned.search(q);
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "query {q:?}");
    }
}

#[test]
fn concurrent_queries_on_shared_reader() {
    // The `&self` positioned-read contract should let one reader serve many
    // queries at once.
    let (owned, bytes) = random_owned(20_000, 0xCAFE);
    let stream = open_slice(bytes);
    std::thread::scope(|scope| {
        for t in 0..4 {
            let stream = &stream;
            let owned = &owned;
            scope.spawn(move || {
                let base = t as f64 * 200.0;
                let q = Box2D::new(base, base, base + 120.0, base + 120.0);
                let mut a = stream.search(q).unwrap();
                let mut b = owned.search(q);
                a.sort_unstable();
                b.sort_unstable();
                assert_eq!(a, b);
            });
        }
    });
}

#[test]
fn corrupt_bytes_never_panic() {
    // Flip a byte at many positions across a valid index and confirm neither
    // `open` nor a full-extent query ever panics — they return Ok or Err.
    // Covers in-range-but-reordered/aliased pointers (the frontier sort/dedup
    // guard) and arbitrary box/level corruption.
    let (_, base) = random_owned(800, 0xF0F0);
    let query = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);
    for i in (0..base.len()).step_by(37) {
        let mut bytes = base.clone();
        bytes[i] ^= 0xFF;
        if let Ok(stream) = StreamIndex2D::open(SliceReader::new(bytes)) {
            // Must terminate without panicking; result correctness is not
            // asserted for a corrupt index, only that it does not crash.
            let _ = stream.search(query);
        }
    }
}

#[test]
fn corrupt_payload_bytes_never_panic() {
    // Flip a byte across the WHOLE payload file (header, index, offset table,
    // blobs) and confirm `open` + `search_payloads` never panic. Covers the
    // untrusted-offset path (e.g. a run with out-of-order offsets, which must
    // be rejected, not underflow the blob slice).
    let (_, _, base) = random_with_payloads(500, 0xF0F1);
    let query = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);
    for i in (0..base.len()).step_by(31) {
        let mut bytes = base.clone();
        bytes[i] ^= 0xFF;
        if let Ok(stream) = StreamIndex2D::open(SliceReader::new(bytes)) {
            let _ = stream.search_payloads(query);
        }
    }
}

#[test]
fn corrupt_fixed_width_payload_bytes_never_panic() {
    // Same fuzz for the table-less layout: flip a byte across the whole file
    // (including the record_stride field and the blob region) and confirm
    // open + search_payloads never panic.
    const STRIDE: usize = 12;
    let (owned, _) = random_owned(500, 0xF1F2);
    let n = owned.num_items();
    let flat = vec![0x5Au8; n * STRIDE];
    let base = owned.serialize().records(STRIDE, &flat).to_bytes().unwrap();
    let query = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);
    for i in (0..base.len()).step_by(29) {
        let mut bytes = base.clone();
        bytes[i] ^= 0xFF;
        if let Ok(stream) = StreamIndex2D::open(SliceReader::new(bytes)) {
            let _ = stream.search_payloads(query);
        }
    }
}

#[test]
fn out_of_order_payload_offset_is_rejected() {
    // Directly craft an out-of-order offset entry and confirm search_payloads
    // rejects it (InvalidTree) rather than panicking.
    let (_, _, mut bytes) = random_with_payloads(1_000, 0x0FF5);
    let stream = open_slice(bytes.clone());
    let offsets_start = stream.core.payload.as_ref().unwrap().offsets_start as usize;
    // Set offset entry 1 to a huge value (> later entries -> out of order).
    bytes[offsets_start + 8..offsets_start + 16].copy_from_slice(&u64::MAX.to_le_bytes());
    let stream = open_slice(bytes);
    match stream.search_payloads(Box2D::new(-1.0, -1.0, 2000.0, 2000.0)) {
        Err(StreamError::Format(LoadError::InvalidTree | LoadError::IntegerOverflow)) => {}
        other => panic!("expected rejection, got {:?}", other.map(|v| v.len())),
    }
}

mod payload_gaps;

// ---- Payload ----

/// Build a random index plus a variable-length payload per item; return the
/// owned index, the payloads, and the payload-carrying bytes.
fn random_with_payloads(n: usize, seed: u64) -> (crate::Index2D, Vec<Vec<u8>>, Vec<u8>) {
    let (owned, _) = random_owned(n, seed);
    let payloads: Vec<Vec<u8>> = (0..n)
        .map(|i| format!("payload-for-item-{i}").into_bytes())
        .collect();
    let bytes = owned.to_bytes_with_payloads(&payloads).unwrap();
    (owned, payloads, bytes)
}

#[test]
fn payload_prefixes_match_search_payloads() {
    let (_, payloads, bytes) = random_with_payloads(20_000, 0xAB01);
    let stream = open_slice(bytes);
    let query = Box2D::new(400.0, 400.0, 460.0, 460.0);

    let full = stream.search_payloads(query).unwrap();
    let mut prefixes = Vec::new();
    stream
        .search_payload_prefixes_each(query, 8, |p| {
            prefixes.push((p.id, p.leaf_rank, p.prefix.to_vec(), p.payload_len));
        })
        .unwrap();

    assert_eq!(prefixes.len(), full.len());
    for ((id, blob), (pid, _rank, prefix, payload_len)) in full.iter().zip(&prefixes) {
        assert_eq!(id, pid);
        assert_eq!(*payload_len, blob.len());
        assert_eq!(&blob[..prefix.len()], &prefix[..]);
        assert_eq!(prefix.len(), blob.len().min(8));
        assert_eq!(blob, &payloads[*id]);
    }

    // A prefix longer than any blob clamps to the whole blob.
    let mut clamped = Vec::new();
    stream
        .search_payload_prefixes_each(query, 10_000, |p| {
            clamped.push((p.id, p.prefix.to_vec()));
        })
        .unwrap();
    for ((id, blob), (pid, prefix)) in full.iter().zip(&clamped) {
        assert_eq!(id, pid);
        assert_eq!(blob, prefix);
    }
}

#[test]
fn payloads_at_ranks_round_trip() {
    let (_, payloads, bytes) = random_with_payloads(5_000, 0xAB02);
    let stream = open_slice(bytes);
    let query = Box2D::new(100.0, 100.0, 500.0, 500.0);

    let mut rank_to_id = Vec::new();
    stream
        .search_payload_prefixes_each(query, 0, |p| rank_to_id.push((p.leaf_rank, p.id)))
        .unwrap();
    assert!(rank_to_id.len() > 20, "query should match a healthy sample");

    // A scattered page, unsorted with duplicates: blobs come back deduplicated
    // in ascending rank order and match the owning item's payload.
    let mut page: Vec<usize> = rank_to_id.iter().map(|&(r, _)| r).step_by(3).collect();
    page.reverse();
    let dup = page[0];
    page.push(dup);
    let mut got = Vec::new();
    stream
        .payloads_at_ranks_each(&page, |rank, blob| got.push((rank, blob.to_vec())))
        .unwrap();

    let mut want: Vec<usize> = page.clone();
    want.sort_unstable();
    want.dedup();
    assert_eq!(got.iter().map(|(r, _)| *r).collect::<Vec<_>>(), want);
    for (rank, blob) in &got {
        let id = rank_to_id.iter().find(|(r, _)| r == rank).unwrap().1;
        assert_eq!(blob, &payloads[id]);
    }
}

#[test]
fn payloads_at_ranks_rejects_out_of_range() {
    let (_, _, bytes) = random_with_payloads(100, 0xAB03);
    let stream = open_slice(bytes);
    match stream.payloads_at_ranks_each(&[0, 100], |_, _| {}) {
        Err(StreamError::InvalidRank) => {}
        other => panic!("expected InvalidRank, got {other:?}"),
    }
}

#[test]
fn payload_prefixes_stay_within_a_budget_full_blobs_exceed() {
    use super::StreamLimits;

    // Payloads much larger than the coalesce gap, so prefix reads cannot be
    // merged across blob bodies — the byte saving is real, not coalesced away.
    let (owned, _) = random_owned(300, 0xAB04);
    let n = owned.num_items();
    let payloads: Vec<Vec<u8>> = (0..n).map(|i| vec![i as u8; 8192]).collect();
    let bytes = owned.to_bytes_with_payloads(&payloads).unwrap();
    let query = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);

    // Generous enough for the tree, offsets, and 24-byte prefixes of all 300
    // items; nowhere near the ~2.4 MB of blob bodies.
    let limits = StreamLimits {
        max_read_bytes: Some(300_000),
        ..StreamLimits::default()
    };
    let stream = StreamIndex2D::open_with_limits(SliceReader::new(bytes), limits).unwrap();

    let mut seen = 0usize;
    stream
        .search_payload_prefixes_each(query, 24, |p| {
            assert_eq!(p.payload_len, 8192);
            assert_eq!(p.prefix.len(), 24);
            seen += 1;
        })
        .unwrap();
    assert_eq!(seen, n);

    match stream.search_payloads(query) {
        Err(StreamError::LimitExceeded) => {}
        other => panic!(
            "full blobs should exceed the budget, got {:?}",
            other.map(|v| v.len())
        ),
    }
}

#[test]
fn prefix_gap_trades_reads_for_bytes() {
    // Bodies well past `2 * prefix_len`, so consecutive prefixes cannot merge
    // under the default clamp: the scan degenerates to one read per match.
    const BODY: usize = 512;
    const PREFIX: usize = 24;
    let (owned, _) = random_owned(300, 0xAB07);
    let n = owned.num_items();
    let payloads: Vec<Vec<u8>> = (0..n).map(|i| vec![i as u8; BODY]).collect();
    let bytes = owned.to_bytes_with_payloads(&payloads).unwrap();
    let query = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);

    let cost = |gap: Option<u64>| -> (usize, u64, usize) {
        let limits = StreamLimits {
            prefix_coalesce_gap_bytes: gap,
            ..Default::default()
        };
        let idx = StreamIndex2D::open_with_limits(
            CountingReader::new(SliceReader::new(bytes.clone())),
            limits,
        )
        .unwrap();
        let reads0 = *idx.core.reader.reads.borrow();
        let bytes0 = *idx.core.reader.bytes.borrow();
        let mut seen = 0usize;
        idx.search_payload_prefixes_each(query, PREFIX, |p| {
            assert_eq!(p.prefix.len(), PREFIX);
            assert_eq!(p.payload_len, BODY);
            seen += 1;
        })
        .unwrap();
        (
            *idx.core.reader.reads.borrow() - reads0,
            *idx.core.reader.bytes.borrow() - bytes0,
            seen,
        )
    };

    let (clamped_reads, clamped_bytes, clamped_seen) = cost(None);
    let (wide_reads, wide_bytes, wide_seen) = cost(Some(4096));

    assert_eq!(clamped_seen, n);
    assert_eq!(wide_seen, n);
    // The default still reads each prefix on its own...
    assert!(
        clamped_reads >= n,
        "clamped scan should read once per match, got {clamped_reads} for {n}"
    );
    // ...and raising the gap collapses them into a handful of runs, paying the
    // skipped bodies in bytes.
    assert!(
        wide_reads * 10 < clamped_reads,
        "wide gap should cut reads by an order of magnitude: {wide_reads} vs {clamped_reads}"
    );
    assert!(
        wide_bytes > clamped_bytes,
        "wide gap over-reads the bodies between prefixes: {wide_bytes} vs {clamped_bytes}"
    );
}

#[test]
fn prefix_section_collapses_reads_without_over_reading() {
    const BODY: usize = 512;
    const PREFIX: usize = 24;
    let (owned, _) = random_owned(300, 0xAB08);
    let n = owned.num_items();
    let payloads: Vec<Vec<u8>> = (0..n)
        .map(|i| {
            let mut blob = vec![0u8; BODY];
            blob[..8].copy_from_slice(&(i as u64).to_le_bytes());
            blob
        })
        .collect();
    let query = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);

    let without = owned.serialize().payloads(&payloads).to_bytes().unwrap();
    let with = owned
        .serialize()
        .payloads(&payloads)
        .payload_prefix_len(PREFIX as u32)
        .to_bytes()
        .unwrap();

    let cost = |bytes: Vec<u8>| -> (usize, u64, Vec<(usize, u64)>) {
        let idx = open_slice_counting(bytes);
        let reads0 = *idx.core.reader.reads.borrow();
        let bytes0 = *idx.core.reader.bytes.borrow();
        let mut seen = Vec::new();
        idx.search_payload_prefixes_each(query, PREFIX, |p| {
            assert_eq!(p.prefix.len(), PREFIX);
            assert_eq!(p.payload_len, BODY);
            seen.push((p.id, u64::from_le_bytes(p.prefix[..8].try_into().unwrap())));
        })
        .unwrap();
        (
            *idx.core.reader.reads.borrow() - reads0,
            *idx.core.reader.bytes.borrow() - bytes0,
            seen,
        )
    };

    let (blob_reads, blob_bytes, blob_seen) = cost(without);
    let (pfix_reads, pfix_bytes, pfix_seen) = cost(with);

    // Identical answers: the section is a copy of what the blobs already say.
    assert_eq!(blob_seen, pfix_seen);
    assert_eq!(blob_seen.len(), n);
    for &(id, marker) in &pfix_seen {
        assert_eq!(marker, id as u64);
    }

    // Strided blob heads cannot coalesce, so the blob path pays a read per
    // match; the dense section is read in a couple of runs.
    assert!(
        blob_reads >= n,
        "blob scan should read once per match, got {blob_reads} for {n}"
    );
    assert!(
        pfix_reads * 10 < blob_reads,
        "section should cut reads by an order of magnitude: {pfix_reads} vs {blob_reads}"
    );
    // And unlike a wider coalescing gap, it does not buy that with bytes.
    assert!(
        pfix_bytes <= blob_bytes,
        "section should not read more bytes than the strided scan: {pfix_bytes} vs {blob_bytes}"
    );
}

#[test]
fn prefix_section_survives_a_split_directory() {
    const PREFIX: usize = 16;
    let (owned, _) = random_owned(200, 0xAB09);
    let payloads: Vec<Vec<u8>> = (0..owned.num_items())
        .map(|i| {
            let mut blob = vec![7u8; 400];
            blob[0] = i as u8;
            blob
        })
        .collect();
    let bytes = owned
        .serialize()
        .payloads(&payloads)
        .payload_prefix_len(PREFIX as u32)
        .to_bytes()
        .unwrap();
    let query = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);

    let direct = open_slice_counting(bytes.clone());
    let reads0 = *direct.core.reader.reads.borrow();
    let mut direct_seen = 0usize;
    direct
        .search_payload_prefixes_each(query, PREFIX, |_| direct_seen += 1)
        .unwrap();
    let direct_reads = *direct.core.reader.reads.borrow() - reads0;

    // A cached directory reattached to a fresh reader must keep the section;
    // dropping it there would silently restore the read-per-match behaviour in
    // exactly the warm-isolate case the section is for.
    let (dir, _reader) = direct.into_directory();
    let warm =
        StreamIndex2D::from_directory(&dir, CountingReader::new(SliceReader::new(bytes))).unwrap();
    let mut warm_seen = 0usize;
    warm.search_payload_prefixes_each(query, PREFIX, |_| warm_seen += 1)
        .unwrap();
    let warm_reads = *warm.core.reader.reads.borrow();

    assert_eq!(direct_seen, warm_seen);
    assert!(
        warm_reads <= direct_reads,
        "reattached directory should not read more: {warm_reads} vs {direct_reads}"
    );
}

#[test]
fn fixed_width_payload_prefixes_and_ranks() {
    const STRIDE: usize = 12;
    let (owned, _) = random_owned(2_000, 0xAB05);
    let n = owned.num_items();
    let mut flat = vec![0u8; n * STRIDE];
    for id in 0..n {
        flat[id * STRIDE..id * STRIDE + 8].copy_from_slice(&(id as u64).to_le_bytes());
    }
    let bytes = owned.serialize().records(STRIDE, &flat).to_bytes().unwrap();
    let stream = open_slice(bytes);
    let query = Box2D::new(100.0, 100.0, 400.0, 400.0);

    let mut ranks = Vec::new();
    stream
        .search_payload_prefixes_each(query, 8, |p| {
            assert_eq!(p.payload_len, STRIDE);
            assert_eq!(
                u64::from_le_bytes(p.prefix.try_into().unwrap()),
                p.id as u64
            );
            ranks.push((p.leaf_rank, p.id));
        })
        .unwrap();
    assert!(!ranks.is_empty());

    let page: Vec<usize> = ranks.iter().map(|&(r, _)| r).collect();
    let mut got = 0usize;
    stream
        .payloads_at_ranks_each(&page, |rank, blob| {
            assert_eq!(blob.len(), STRIDE);
            let id = ranks.iter().find(|(r, _)| *r == rank).unwrap().1;
            assert_eq!(u64::from_le_bytes(blob[..8].try_into().unwrap()), id as u64);
            got += 1;
        })
        .unwrap();
    assert_eq!(got, page.len());
}

#[test]
fn streamed_payloads_round_trip_with_search() {
    // 20k items so leaves stream; payloads come back paired with ids.
    let (owned, payloads, bytes) = random_with_payloads(20_000, 0x9EED);
    let stream = open_slice(bytes);
    assert!(stream.has_payload());

    let query = Box2D::new(400.0, 400.0, 460.0, 460.0);
    let pairs = stream.search_payloads(query).unwrap();

    // The id set equals a plain search, and each blob matches the original.
    let mut got_ids: Vec<usize> = pairs.iter().map(|(id, _)| *id).collect();
    let mut want_ids = owned.search(query);
    got_ids.sort_unstable();
    want_ids.sort_unstable();
    assert_eq!(got_ids, want_ids);
    for (id, blob) in &pairs {
        assert_eq!(blob, &payloads[*id]);
    }

    // Full-extent: every payload streams back.
    let all = stream
        .search_payloads(Box2D::new(-1.0, -1.0, 2000.0, 2000.0))
        .unwrap();
    assert_eq!(all.len(), 20_000);
    for (id, blob) in &all {
        assert_eq!(blob, &payloads[*id]);
    }
}

#[test]
fn an_inferred_fixed_width_streams_like_a_declared_one() {
    // The streaming reader has no notion of declared-vs-inferred: a payload that
    // reached the fixed-width layout by detection must plan the same table-less
    // reads as one that was asked for.
    const STRIDE: usize = 12;
    let (owned, _) = random_owned(20_000, 0x11FE);
    let n = owned.num_items();
    let uniform: Vec<Vec<u8>> = (0..n)
        .map(|id| {
            let mut r = vec![0u8; STRIDE];
            r[..8].copy_from_slice(&(id as u64).to_le_bytes());
            r
        })
        .collect();
    let ragged: Vec<Vec<u8>> = (0..n)
        .map(|id| vec![id as u8; if id % 2 == 0 { STRIDE - 1 } else { STRIDE + 1 }])
        .collect();
    let uniform_bytes = owned.serialize().payloads(&uniform).to_bytes().unwrap();
    let ragged_bytes = owned.serialize().payloads(&ragged).to_bytes().unwrap();

    let query = Box2D::new(400.0, 400.0, 460.0, 460.0);
    let stream = open_slice(uniform_bytes.clone());
    for (id, blob) in stream.search_payloads(query).unwrap() {
        assert_eq!(blob.as_slice(), uniform[id].as_slice());
    }

    let mut reads = Vec::new();
    for bytes in [uniform_bytes, ragged_bytes] {
        let r = StreamIndex2D::open(CountingReader::new(SliceReader::new(bytes))).unwrap();
        let before = *r.core.reader.reads.borrow();
        let _ = r.search_payloads(query).unwrap();
        reads.push(*r.core.reader.reads.borrow() - before);
    }
    assert!(
        reads[0] < reads[1],
        "inferred fixed-width {} should read fewer than ragged {}",
        reads[0],
        reads[1]
    );
}

#[test]
fn fixed_width_payload_streams_table_less() {
    const STRIDE: usize = 12;
    let (owned, _) = random_owned(20_000, 0x713A);
    let n = owned.num_items();
    // Record `id` encodes its own id, so streamed blobs are self-checking.
    let mut flat = vec![0u8; n * STRIDE];
    for id in 0..n {
        flat[id * STRIDE..id * STRIDE + 8].copy_from_slice(&(id as u64).to_le_bytes());
        flat[id * STRIDE + 8..id * STRIDE + STRIDE].copy_from_slice(&[0xAB, 0xCD, id as u8, 0]);
    }
    let fixed_bytes = owned.serialize().records(STRIDE, &flat).to_bytes().unwrap();
    // Ragged on purpose: a uniform payload now picks the fixed-width layout by
    // itself, so an evenly-split contrast arm would be the very same file and the
    // read-count comparison below would compare a file with itself. Lengths
    // alternate around `STRIDE`, keeping the blob region the same total size.
    let variable: Vec<Vec<u8>> = (0..n)
        .map(|id| vec![id as u8; if id % 2 == 0 { STRIDE - 1 } else { STRIDE + 1 }])
        .collect();
    let var_bytes = owned.serialize().payloads(&variable).to_bytes().unwrap();

    let stream = open_slice(fixed_bytes.clone());
    assert!(stream.has_payload());
    assert!(stream.core.dir_node_start > 0, "leaves should be streamed");

    let query = Box2D::new(400.0, 400.0, 460.0, 460.0);
    let pairs = stream.search_payloads(query).unwrap();
    let mut got: Vec<usize> = pairs.iter().map(|(id, _)| *id).collect();
    let mut want = owned.search(query);
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want);
    for (id, blob) in &pairs {
        assert_eq!(blob.as_slice(), &flat[*id * STRIDE..(*id + 1) * STRIDE]);
        assert_eq!(&blob[..8], &(*id as u64).to_le_bytes());
    }

    // Full-extent: every record streams back.
    let all = stream
        .search_payloads(Box2D::new(-1.0, -1.0, 2000.0, 2000.0))
        .unwrap();
    assert_eq!(all.len(), n);

    // Table-less wins a round trip: the same windowed query reads strictly
    // fewer times than the variable layout (which also reads the offset table).
    let fixed_r = StreamIndex2D::open(CountingReader::new(SliceReader::new(fixed_bytes))).unwrap();
    let before = *fixed_r.core.reader.reads.borrow();
    let _ = fixed_r.search_payloads(query).unwrap();
    let fixed_reads = *fixed_r.core.reader.reads.borrow() - before;

    let var_r = StreamIndex2D::open(CountingReader::new(SliceReader::new(var_bytes))).unwrap();
    let before = *var_r.core.reader.reads.borrow();
    let _ = var_r.search_payloads(query).unwrap();
    let var_reads = *var_r.core.reader.reads.borrow() - before;

    assert!(
        fixed_reads < var_reads,
        "fixed {fixed_reads} should read fewer than variable {var_reads}"
    );
}

#[test]
fn interleaved_search_matches_soa_and_owned() {
    // The interleaved layout must return identical results to the default SoA
    // layout (and the owned index) for plain search and search_payloads.
    for &n in &[0usize, 1, 16, 17, 1000, 20_000] {
        let (owned, _) = random_owned(n, 0xC0FFEE ^ n as u64);
        let payloads: Vec<Vec<u8>> = (0..n)
            .map(|i| format!("blob-{i}-xx").into_bytes())
            .collect();

        let soa = open_slice(owned.to_bytes());
        let inter = open_slice(owned.to_bytes_interleaved());
        let inter_pay = open_slice(owned.to_bytes_interleaved_with_payloads(&payloads).unwrap());
        assert!(inter_pay.has_payload(), "n={n}");

        for q in [
            Box2D::new(400.0, 400.0, 460.0, 460.0),
            Box2D::new(-1.0, -1.0, 2000.0, 2000.0),
            Box2D::new(0.0, 0.0, 100.0, 100.0),
        ] {
            let mut want = owned.search(q);
            want.sort_unstable();
            let mut from_soa = soa.search(q).unwrap();
            from_soa.sort_unstable();
            let mut from_inter = inter.search(q).unwrap();
            from_inter.sort_unstable();
            assert_eq!(from_soa, want, "soa n={n}");
            assert_eq!(from_inter, want, "interleaved n={n}");

            let pairs = inter_pay.search_payloads(q).unwrap();
            let mut ids: Vec<usize> = pairs.iter().map(|(id, _)| *id).collect();
            ids.sort_unstable();
            assert_eq!(ids, want, "interleaved payloads n={n}");
            for (id, blob) in &pairs {
                assert_eq!(blob, &payloads[*id], "blob n={n}");
            }
        }
    }
}

#[test]
fn interleaved_uses_fewer_reads_than_soa() {
    // The interleaved layout fetches a node's box and pointer together, so a
    // query issues fewer reads than the SoA layout's separate box/index passes.
    let (owned, _) = random_owned(50_000, 0x5EED);
    let query = Box2D::new(300.0, 300.0, 360.0, 360.0);

    let soa = StreamIndex2D::open(CountingReader::new(SliceReader::new(owned.to_bytes()))).unwrap();
    soa.search(query).unwrap();
    let soa_reads = *soa.core.reader.reads.borrow();

    let inter = StreamIndex2D::open(CountingReader::new(SliceReader::new(
        owned.to_bytes_interleaved(),
    )))
    .unwrap();
    inter.search(query).unwrap();
    let inter_reads = *inter.core.reader.reads.borrow();

    assert!(
        inter_reads < soa_reads,
        "interleaved {inter_reads} should be fewer reads than SoA {soa_reads}"
    );
}

#[test]
fn interleaved_owned_loader_transposes_views_still_reject() {
    // The interleaved layout is the streaming artifact default (the geo
    // convert writes it), and an owned index loads it by transposing into
    // columns, answering exactly like the original. A zero-copy view still
    // needs SoA and rejects it cleanly.
    for &n in &[0usize, 1, 100, 1000] {
        let (owned, _) = random_owned(n, 0x1 ^ n as u64);
        let bytes = owned.to_bytes_interleaved();
        let loaded = crate::Index2D::from_bytes(&bytes)
            .unwrap_or_else(|e| panic!("interleaved bytes must load into an owned index: {e}"));
        assert_eq!(loaded.num_items(), owned.num_items(), "n={n}");
        for q in [
            Box2D::new(400.0, 400.0, 460.0, 460.0),
            Box2D::new(-1.0, -1.0, 2000.0, 2000.0),
        ] {
            let mut want = owned.search(q);
            let mut got = loaded.search(q);
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(got, want, "n={n}");
        }
    }

    let (owned, _) = random_owned(100, 0x1);
    let bytes = owned.to_bytes_interleaved();
    assert!(matches!(
        crate::Index2DView::from_bytes(&bytes),
        Err(LoadError::UnsupportedVersion)
    ));
}

#[test]
fn interleaved_corrupt_bytes_never_panic() {
    // Fuzz: flipping bytes of an interleaved payload file must never panic;
    // open / search / search_payloads return Ok or Err.
    let (owned, _) = random_owned(500, 0x77);
    let payloads: Vec<Vec<u8>> = (0..500).map(|i| vec![i as u8; (i % 7) + 1]).collect();
    let clean = owned.to_bytes_interleaved_with_payloads(&payloads).unwrap();
    let query = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);
    for i in (0..clean.len()).step_by(31) {
        let mut bytes = clean.clone();
        bytes[i] ^= 0xA5;
        if let Ok(stream) = StreamIndex2D::open(SliceReader::new(bytes)) {
            let _ = stream.search(query);
            let _ = stream.search_payloads(query);
        }
    }
}

/// A `RangeReader` that serves a clean header + `level_bounds` (so `open`
/// succeeds) but returns adversarial garbage for every byte of the node and
/// payload sections, varying per read. Models a hostile or inconsistent
/// backing store: the streaming reader reads each range once and validates
/// every file-derived value at use, so the descent must yield `Ok` or `Err`,
/// never panic, no matter what bytes come back.
struct HostileReader {
    clean: Vec<u8>,
    clean_ranges: Vec<Range<u64>>,
    counter: RefCell<u8>,
    corrupted_bytes: RefCell<usize>,
}

impl HostileReader {
    fn new(clean: Vec<u8>) -> Self {
        let clean_ranges = clean_container_metadata_ranges(&clean);
        Self {
            clean,
            clean_ranges,
            counter: RefCell::new(1),
            corrupted_bytes: RefCell::new(0),
        }
    }

    fn corrupted_bytes(&self) -> usize {
        *self.corrupted_bytes.borrow()
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn descriptor_range(clean: &[u8], offset: u64, len: u64, min_len: usize) -> Range<u64> {
    let offset_usize = usize::try_from(offset).unwrap();
    assert!(len >= min_len as u64);
    assert!(offset_usize + min_len <= clean.len());
    let desc_len = read_u32_le(clean, offset_usize) as u64;
    assert!(desc_len >= min_len as u64);
    assert!(desc_len <= len);
    offset..offset + desc_len
}

fn clean_container_metadata_ranges(clean: &[u8]) -> Vec<Range<u64>> {
    let chunk_count = read_u32_le(clean, 16) as usize;
    let dir_end = SUPERBLOCK_LEN + chunk_count * CHUNK_ENTRY_LEN;
    assert!(dir_end <= clean.len());

    let mut ranges = Vec::with_capacity(chunk_count + 1);
    ranges.push(0..dir_end as u64);
    for i in 0..chunk_count {
        let base = SUPERBLOCK_LEN + i * CHUNK_ENTRY_LEN;
        let tag = &clean[base..base + 4];
        let offset = read_u64_le(clean, base + 8);
        let len = read_u64_le(clean, base + 16);
        if tag == TAG_TREE {
            ranges.push(descriptor_range(clean, offset, len, TREE_DESC_LEN));
        } else if tag == TAG_PYLD {
            ranges.push(descriptor_range(clean, offset, len, PYLD_DESC_LEN));
        }
    }
    ranges
}

impl RangeReader for HostileReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let start = usize::try_from(offset).map_err(|_| unexpected_eof())?;
        let end = start.checked_add(buf.len()).ok_or_else(unexpected_eof)?;
        let src = self.clean.get(start..end).ok_or_else(unexpected_eof)?;
        let mut c = self.counter.borrow_mut();
        for (i, (dst, &b)) in buf.iter_mut().zip(src).enumerate() {
            let pos = offset + i as u64;
            // Pristine container metadata and chunk descriptors; every node and
            // payload-body byte is corrupted with a per-read-varying mask so no
            // two reads agree.
            *dst = if self.clean_ranges.iter().any(|range| range.contains(&pos)) {
                b
            } else {
                *self.corrupted_bytes.borrow_mut() += 1;
                b ^ c.wrapping_add(pos as u8) ^ 0x5A
            };
        }
        *c = c.wrapping_add(31);
        Ok(())
    }

    fn len(&self) -> Option<u64> {
        Some(self.clean.len() as u64)
    }
}

#[test]
fn hostile_reader_never_panics() {
    // The node/payload bytes are adversarial (and inconsistent across reads),
    // but the header/level_bounds are valid. The descent reads each range once
    // and validates every file-derived value at use, so it must never panic.
    let (owned, _) = random_owned(2_000, 0xDEAD);
    let payloads: Vec<Vec<u8>> = (0..2_000).map(|i| vec![i as u8; (i % 5) + 1]).collect();
    let queries = [
        Box2D::new(-1.0, -1.0, 2000.0, 2000.0),
        Box2D::new(400.0, 400.0, 460.0, 460.0),
        Box2D::new(0.0, 0.0, 10.0, 10.0),
    ];

    // Index-only files have no blob total for `open` to read from the hostile
    // region, so `open` succeeds and the search descent runs entirely against
    // hostile node bytes.
    for clean in [owned.to_bytes(), owned.to_bytes_interleaved()] {
        let stream = StreamIndex2D::open(HostileReader::new(clean)).unwrap();
        for q in queries {
            let _ = stream.search(q);
        }
        assert!(
            stream.core.reader.corrupted_bytes() > 0,
            "hostile reader must actually mutate node bytes"
        );
    }

    // Payload files: `open` reads the (hostile) blob total and may reject the
    // file on the length cross-check — a valid outcome. When it does open, the
    // payload descent must still never panic.
    for clean in [
        owned.to_bytes_with_payloads(&payloads).unwrap(),
        owned.to_bytes_interleaved_with_payloads(&payloads).unwrap(),
    ] {
        if let Ok(stream) = StreamIndex2D::open(HostileReader::new(clean)) {
            for q in queries {
                let _ = stream.search(q);
                let _ = stream.search_payloads(q);
            }
            assert!(
                stream.core.reader.corrupted_bytes() > 0,
                "hostile reader must actually mutate payload/node bytes"
            );
        }
    }

    let fixed_payloads: Vec<u8> = (0..2_000u32).flat_map(u32::to_le_bytes).collect();
    for clean in [
        owned
            .serialize()
            .records(4, &fixed_payloads)
            .to_bytes()
            .unwrap(),
        owned
            .serialize()
            .interleaved()
            .records(4, &fixed_payloads)
            .to_bytes()
            .unwrap(),
    ] {
        let stream = StreamIndex2D::open(HostileReader::new(clean)).unwrap();
        for q in queries {
            let _ = stream.search(q);
            let _ = stream.search_payloads(q);
        }
        assert!(
            stream.core.reader.corrupted_bytes() > 0,
            "hostile reader must actually mutate fixed-width payload/node bytes"
        );
    }
}

#[test]
fn search_payloads_absent_is_nopayload() {
    let (_, bytes) = random_owned(100, 0x1);
    let stream = open_slice(bytes);
    assert!(!stream.has_payload());
    assert!(matches!(
        stream.search_payloads(Box2D::new(0.0, 0.0, 1000.0, 1000.0)),
        Err(StreamError::NoPayload)
    ));
}

#[test]
fn search_payloads_via_file_and_unknown_length_readers() {
    let (_, payloads, bytes) = random_with_payloads(5_000, 0x3);
    let query = Box2D::new(0.0, 0.0, 1000.0, 1000.0);
    let check = |stream: &dyn Fn() -> Vec<(usize, Vec<u8>)>| {
        for (id, blob) in stream() {
            assert_eq!(blob, payloads[id]);
        }
    };

    let path = std::env::temp_dir().join(format!("psi_payload_{}.psindex", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let fstream = StreamIndex2D::open(FileReader::open(&path).unwrap()).unwrap();
    check(&|| fstream.search_payloads(query).unwrap());
    std::fs::remove_file(&path).ok();

    let nstream = StreamIndex2D::open(NoLenReader(SliceReader::new(bytes))).unwrap();
    check(&|| nstream.search_payloads(query).unwrap());
}

#[test]
fn empty_payload_blobs_round_trip() {
    let (owned, _) = random_owned(50, 0x4);
    let payloads: Vec<Vec<u8>> = vec![Vec::new(); 50];
    let bytes = owned.to_bytes_with_payloads(&payloads).unwrap();
    let stream = open_slice(bytes);
    let all = stream
        .search_payloads(Box2D::new(-1.0, -1.0, 2000.0, 2000.0))
        .unwrap();
    assert!(!all.is_empty());
    assert!(all.iter().all(|(_, blob)| blob.is_empty()));
}

// ---- Per-query limits ----

#[test]
fn limits_bound_broad_queries() {
    let (owned, bytes) = random_owned(50_000, 0x71117);
    let full = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);
    let narrow = Box2D::new(500.0, 500.0, 510.0, 510.0);

    // max_items: a broad query aborts; a narrow one (few hits) succeeds.
    let item_capped = StreamIndex2D::open_with_limits(
        SliceReader::new(bytes.clone()),
        StreamLimits {
            max_items: Some(100),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        item_capped.search(full),
        Err(StreamError::LimitExceeded)
    ));
    let mut hits = item_capped.search(narrow).unwrap();
    let mut want = owned.search(narrow);
    hits.sort_unstable();
    want.sort_unstable();
    assert!(hits.len() < 100 && hits == want);

    // max_reads: coalescing keeps the count low even for a huge result (the
    // leaf section is a couple of big reads), so `max_reads` mainly guards
    // scattered queries; a budget below the minimum still aborts.
    let read_capped = StreamIndex2D::open_with_limits(
        SliceReader::new(bytes.clone()),
        StreamLimits {
            max_reads: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        read_capped.search(Box2D::new(100.0, 100.0, 900.0, 900.0)),
        Err(StreamError::LimitExceeded)
    ));

    // max_read_bytes: tiny budget aborts the broad query.
    let byte_capped = StreamIndex2D::open_with_limits(
        SliceReader::new(bytes.clone()),
        StreamLimits {
            max_read_bytes: Some(4096),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        byte_capped.search(full),
        Err(StreamError::LimitExceeded)
    ));

    // Default (no limits): the full query returns everything.
    let unlimited = open_slice(bytes);
    assert_eq!(unlimited.search(full).unwrap().len(), 50_000);
}

#[test]
fn limits_bound_payload_queries() {
    let (_, _, bytes) = random_with_payloads(20_000, 0x71118);
    let capped = StreamIndex2D::open_with_limits(
        SliceReader::new(bytes),
        StreamLimits {
            max_items: Some(50),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        capped.search_payloads(Box2D::new(-1.0, -1.0, 2000.0, 2000.0)),
        Err(StreamError::LimitExceeded)
    ));
}

#[cfg(feature = "async")]
#[test]
fn async_limits_match_sync() {
    let (_, bytes) = random_owned(50_000, 0x71119);
    let limits = StreamLimits {
        max_items: Some(100),
        ..Default::default()
    };
    let astream = pollster::block_on(StreamIndex2D::open_with_limits_async(
        AsyncSlice(bytes),
        limits,
    ))
    .unwrap();
    let full = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);
    assert!(matches!(
        pollster::block_on(astream.search_async(full)),
        Err(StreamError::LimitExceeded)
    ));
}

#[test]
fn search_payloads_streams_few_reads() {
    // A tight query over a payload index should fetch payloads in a handful
    // of coalesced reads, not one per hit.
    let (_, _, bytes) = random_with_payloads(50_000, 0x55);
    let stream = StreamIndex2D::open(CountingReader::new(SliceReader::new(bytes))).unwrap();
    let reads_before = *stream.core.reader.reads.borrow();
    let pairs = stream
        .search_payloads(Box2D::new(500.0, 500.0, 540.0, 540.0))
        .unwrap();
    let query_reads = *stream.core.reader.reads.borrow() - reads_before;
    assert!(!pairs.is_empty());
    assert!(
        query_reads <= 16,
        "search_payloads issued {query_reads} reads for {} hits",
        pairs.len()
    );
}

#[test]
fn streamed_3d_payload_round_trips_with_search() {
    use crate::{Box3D, Index3DBuilder};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    let mut rng = StdRng::seed_from_u64(0x3D_0AD);
    let n = 20_000;
    let mut builder = Index3DBuilder::new(n).node_size(16);
    for _ in 0..n {
        let c: [f64; 3] = [
            rng.random_range(0.0..1000.0),
            rng.random_range(0.0..1000.0),
            rng.random_range(0.0..1000.0),
        ];
        builder.add(Box3D::new(
            c[0],
            c[1],
            c[2],
            c[0] + 2.0,
            c[1] + 2.0,
            c[2] + 2.0,
        ));
    }
    let owned = builder.finish().unwrap();
    let payloads: Vec<Vec<u8>> = (0..n)
        .map(|i| format!("3d-blob-{i}").into_bytes())
        .collect();
    let bytes = owned.to_bytes_with_payloads(&payloads).unwrap();

    let stream = StreamIndex3D::open(SliceReader::new(bytes)).unwrap();
    assert!(stream.has_payload());

    let query = Box3D::new(400.0, 400.0, 400.0, 460.0, 460.0, 460.0);
    let pairs = stream.search_payloads(query).unwrap();
    let mut got: Vec<usize> = pairs.iter().map(|(id, _)| *id).collect();
    let mut want = owned.search(query);
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want);
    for (id, blob) in &pairs {
        assert_eq!(blob, &payloads[*id]);
    }
}

// ---- Async (equivalence with the sync path) ----

#[cfg(feature = "async")]
struct AsyncSlice(Vec<u8>);

#[cfg(feature = "async")]
impl AsyncRangeReader for AsyncSlice {
    async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let start = usize::try_from(offset).map_err(|_| unexpected_eof())?;
        let end = start.checked_add(buf.len()).ok_or_else(unexpected_eof)?;
        let src = self.0.get(start..end).ok_or_else(unexpected_eof)?;
        buf.copy_from_slice(src);
        Ok(())
    }
    fn len(&self) -> Option<u64> {
        Some(self.0.len() as u64)
    }
}

/// A future that returns `Pending` exactly once (waking itself) so that a
/// read appears in flight for one poll round before completing.
#[cfg(feature = "async")]
struct YieldOnce(bool);

#[cfg(feature = "async")]
impl std::future::Future for YieldOnce {
    type Output = ();
    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<()> {
        if self.0 {
            std::task::Poll::Ready(())
        } else {
            self.0 = true;
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    }
}

/// An async reader that yields once per read and tracks the peak number of
/// reads in flight at the same time — `> 1` proves a level's reads were
/// issued concurrently rather than awaited one by one.
#[cfg(feature = "async")]
struct YieldReader {
    inner: Vec<u8>,
    in_flight: std::cell::Cell<usize>,
    peak: std::cell::Cell<usize>,
}

#[cfg(feature = "async")]
impl AsyncRangeReader for YieldReader {
    async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.in_flight.set(self.in_flight.get() + 1);
        self.peak.set(self.peak.get().max(self.in_flight.get()));
        YieldOnce(false).await;
        self.in_flight.set(self.in_flight.get() - 1);
        let start = usize::try_from(offset).map_err(|_| unexpected_eof())?;
        let end = start.checked_add(buf.len()).ok_or_else(unexpected_eof)?;
        let src = self.inner.get(start..end).ok_or_else(unexpected_eof)?;
        buf.copy_from_slice(src);
        Ok(())
    }
    fn len(&self) -> Option<u64> {
        Some(self.inner.len() as u64)
    }
}

/// An async reader that counts dependent round trips ("waves"): reads issued
/// in the same poll share a wave, a read issued after one completed starts a
/// new one. Each read yields once, so a wave ends when its reads resume.
#[cfg(feature = "async")]
struct WaveReader {
    inner: Vec<u8>,
    waves: std::rc::Rc<std::cell::Cell<usize>>,
}

#[cfg(feature = "async")]
struct WaveYield {
    waves: std::rc::Rc<std::cell::Cell<usize>>,
    issued_in: Option<usize>,
}

#[cfg(feature = "async")]
impl std::future::Future for WaveYield {
    type Output = ();
    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<()> {
        match self.issued_in {
            None => {
                self.issued_in = Some(self.waves.get());
                cx.waker().wake_by_ref();
                std::task::Poll::Pending
            }
            Some(wave) => {
                // The first read of a wave to complete closes it.
                if self.waves.get() == wave {
                    self.waves.set(wave + 1);
                }
                std::task::Poll::Ready(())
            }
        }
    }
}

#[cfg(feature = "async")]
impl AsyncRangeReader for WaveReader {
    async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        WaveYield {
            waves: self.waves.clone(),
            issued_in: None,
        }
        .await;
        let start = usize::try_from(offset).map_err(|_| unexpected_eof())?;
        let end = start.checked_add(buf.len()).ok_or_else(unexpected_eof)?;
        let src = self.inner.get(start..end).ok_or_else(unexpected_eof)?;
        buf.copy_from_slice(src);
        Ok(())
    }
    fn len(&self) -> Option<u64> {
        Some(self.inner.len() as u64)
    }
}

#[cfg(feature = "async")]
fn async_open_waves(bytes: &[u8], limits: StreamLimits) -> (usize, Vec<(usize, Vec<u8>)>) {
    let reader = WaveReader {
        inner: bytes.to_vec(),
        waves: Default::default(),
    };
    let stream = pollster::block_on(StreamIndex2D::open_with_limits_async(reader, limits)).unwrap();
    let waves = stream.core.reader.waves.get();
    let q = Box2D::new(300.0, 300.0, 360.0, 360.0);
    let mut hits = if stream.has_payload_async() {
        pollster::block_on(stream.search_payloads_async(q)).unwrap()
    } else {
        pollster::block_on(stream.search_async(q))
            .unwrap()
            .into_iter()
            .map(|id| (id, Vec::new()))
            .collect()
    };
    hits.sort_unstable();
    (waves, hits)
}

#[cfg(feature = "async")]
#[test]
fn async_cold_open_is_the_head_plus_one_batch() {
    let (owned, soa) = random_owned(20_000, 0x0C03);
    let interleaved = owned.serialize().interleaved().to_bytes().unwrap();
    let payloads: Vec<Vec<u8>> = (0..20_000)
        .map(|i| format!("payload-{i}").into_bytes())
        .collect();
    let with_payload = owned.serialize().payloads(&payloads).to_bytes().unwrap();
    let flat: Vec<u8> = (0..20_000 * 4).map(|i| i as u8).collect();
    let fixed = owned.serialize().records(4, &flat).to_bytes().unwrap();
    let with_prefix = owned
        .serialize()
        .payloads(&payloads)
        .payload_prefix_len(8)
        .to_bytes()
        .unwrap();
    let (_, small) = random_owned(100, 0x0C04);

    // Waves with the default head. With no head the open still batches what
    // each step locates: superblock, chunk directory, descriptors, directory
    // (it was one wave per read before: 5, 4, 7, 6, 8 and 5).
    let cases = [
        (&soa, 2),
        (&interleaved, 2),
        (&with_payload, 2),
        (&fixed, 2),
        (&with_prefix, 2),
        (&small, 1),
    ];
    for (bytes, head_waves) in cases {
        let (waves, hits) = async_open_waves(bytes, StreamLimits::default());
        assert_eq!(waves, head_waves);
        let no_head = StreamLimits {
            open_head_bytes: Some(0),
            ..StreamLimits::default()
        };
        let (waves, no_head_hits) = async_open_waves(bytes, no_head);
        assert_eq!(waves, 4);
        assert_eq!(hits, no_head_hits);
    }
}

#[cfg(feature = "async")]
#[test]
fn async_open_recovers_from_a_missed_payload_guess() {
    // A variable-width payload behind a 12-byte descriptor (stride 0): legal,
    // but not where the speculative read of the offset table's last entry
    // looks, so the open takes one more batch and must still be right.
    let (_, payloads, bytes) = random_with_payloads(5_000, 0x0C05);
    let chunk_count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let entry = (0..chunk_count)
        .map(|i| 32 + i * 24)
        .find(|&e| &bytes[e..e + 4] == b"PYLD")
        .unwrap();
    let poff = u64::from_le_bytes(bytes[entry + 8..entry + 16].try_into().unwrap()) as usize;
    let plen = u64::from_le_bytes(bytes[entry + 16..entry + 24].try_into().unwrap()) as usize;
    assert!(
        poff + plen + 8 > bytes.len(),
        "PYLD must be the last chunk to grow it in place"
    );
    let mut grown = bytes[..poff + 8].to_vec();
    grown.extend_from_slice(&[0u8; 4]);
    grown.extend_from_slice(&bytes[poff + 8..poff + plen]);
    grown.resize(grown.len().next_multiple_of(8), 0);
    grown[poff..poff + 4].copy_from_slice(&12u32.to_le_bytes());
    grown[entry + 16..entry + 24].copy_from_slice(&(plen as u64 + 4).to_le_bytes());

    let (waves, hits) = async_open_waves(&grown, StreamLimits::default());
    assert_eq!(waves, 3);
    let (_, want) = async_open_waves(&bytes, StreamLimits::default());
    assert_eq!(hits, want);
    assert!(!hits.is_empty());
    for (id, blob) in &hits {
        assert_eq!(blob, &payloads[*id]);
    }
}

#[cfg(feature = "async")]
#[test]
fn async_reads_a_level_concurrently() {
    // A 2D window query crosses the Hilbert curve several times, so the leaf
    // gather has multiple coalesced runs; the async path must issue them
    // concurrently (peak in-flight > 1).
    let (owned, bytes) = random_owned(50_000, 0xC04C);
    let reader = YieldReader {
        inner: bytes,
        in_flight: std::cell::Cell::new(0),
        peak: std::cell::Cell::new(0),
    };
    let stream = pollster::block_on(StreamIndex2D::open_async(reader)).unwrap();
    let query = Box2D::new(200.0, 200.0, 600.0, 600.0);

    let mut got = pollster::block_on(stream.search_async(query)).unwrap();
    let mut want = owned.search(query);
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want);
    let peak = stream.core.reader.peak.get();
    assert!(
        peak > 1,
        "expected concurrent reads, peak in-flight was {peak}"
    );

    let reader = stream.core.reader;
    reader.peak.set(0);
    let limits = StreamLimits {
        max_concurrent_reads: std::num::NonZeroUsize::new(1),
        max_batch_bytes: Some(4 * 1024 * 1024),
        ..Default::default()
    };
    let capped = pollster::block_on(StreamIndex2D::open_with_limits_async(reader, limits)).unwrap();
    let mut limited = pollster::block_on(capped.search_async(query)).unwrap();
    limited.sort_unstable();
    assert_eq!(limited, want);
    assert_eq!(capped.core.reader.peak.get(), 1);
}

#[cfg(feature = "async")]
#[test]
fn async_search_matches_sync() {
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    let (_, bytes) = random_owned(20_000, 0xA5);
    let sync = open_slice(bytes.clone());
    let astream = pollster::block_on(StreamIndex2D::open_async(AsyncSlice(bytes))).unwrap();

    let mut rng = StdRng::seed_from_u64(0xA51);
    for _ in 0..100 {
        let qx: f64 = rng.random_range(0.0..1000.0);
        let qy: f64 = rng.random_range(0.0..1000.0);
        let q = Box2D::new(qx, qy, qx + 150.0, qy + 150.0);
        let mut s = sync.search(q).unwrap();
        let mut a = pollster::block_on(astream.search_async(q)).unwrap();
        s.sort_unstable();
        a.sort_unstable();
        assert_eq!(s, a, "query {q:?}");
    }
}

#[cfg(feature = "async")]
#[test]
fn async_search_payloads_matches_sync() {
    let (_, payloads, bytes) = random_with_payloads(20_000, 0xA6);
    let sync = open_slice(bytes.clone());
    let astream = pollster::block_on(StreamIndex2D::open_async(AsyncSlice(bytes))).unwrap();

    let q = Box2D::new(300.0, 300.0, 380.0, 380.0);
    let mut sync_pairs = sync.search_payloads(q).unwrap();
    let mut async_pairs = pollster::block_on(astream.search_payloads_async(q)).unwrap();
    sync_pairs.sort();
    async_pairs.sort();
    assert_eq!(sync_pairs, async_pairs);
    for (id, blob) in &async_pairs {
        assert_eq!(blob, &payloads[*id]);
    }
    assert!(astream.has_payload_async());
}

#[cfg(feature = "async")]
#[test]
fn async_prefix_section_matches_the_blob_scan() {
    const PREFIX: usize = 24;
    let (owned, _) = random_owned(2_000, 0xAB0A);
    let payloads: Vec<Vec<u8>> = (0..owned.num_items())
        .map(|i| {
            let mut blob = vec![0u8; 300];
            blob[..8].copy_from_slice(&(i as u64).to_le_bytes());
            blob
        })
        .collect();
    let without = owned.serialize().payloads(&payloads).to_bytes().unwrap();
    let with = owned
        .serialize()
        .payloads(&payloads)
        .payload_prefix_len(PREFIX as u32)
        .to_bytes()
        .unwrap();
    let q = Box2D::new(300.0, 300.0, 500.0, 500.0);

    let collect = |bytes: Vec<u8>| {
        let stream = pollster::block_on(StreamIndex2D::open_async(AsyncSlice(bytes))).unwrap();
        let mut out = Vec::new();
        pollster::block_on(stream.visit_payload_prefixes_async(q, PREFIX, |p| {
            out.push((p.id, p.leaf_rank, p.payload_len, p.prefix.to_vec()));
        }))
        .unwrap();
        out
    };

    let blob_scan = collect(without);
    let section_scan = collect(with);
    assert!(!blob_scan.is_empty());
    assert_eq!(blob_scan, section_scan);
}

#[cfg(feature = "async")]
#[test]
fn async_payload_prefixes_and_rank_fetch_match_sync() {
    let (_, _, bytes) = random_with_payloads(20_000, 0xA6B);
    let sync = open_slice(bytes.clone());
    let astream = pollster::block_on(StreamIndex2D::open_async(AsyncSlice(bytes))).unwrap();

    let q = Box2D::new(300.0, 300.0, 380.0, 380.0);
    let mut sync_headers = Vec::new();
    sync.search_payload_prefixes_each(q, 24, |p| {
        sync_headers.push((p.id, p.leaf_rank, p.payload_len, p.prefix.to_vec()));
    })
    .unwrap();

    let mut async_headers = Vec::new();
    pollster::block_on(astream.visit_payload_prefixes_async(q, 24, |p| {
        async_headers.push((p.id, p.leaf_rank, p.payload_len, p.prefix.to_vec()));
    }))
    .unwrap();
    assert_eq!(async_headers, sync_headers);

    let page_ranks: Vec<usize> = async_headers.iter().take(5).map(|h| h.1).collect();
    let mut sync_page = Vec::new();
    sync.payloads_at_ranks_each(&page_ranks, |rank, blob| {
        sync_page.push((rank, blob.to_vec()));
    })
    .unwrap();
    let mut async_page = Vec::new();
    pollster::block_on(
        astream.visit_payloads_at_ranks_async(&page_ranks, |rank, blob| {
            async_page.push((rank, blob.to_vec()));
        }),
    )
    .unwrap();
    assert_eq!(async_page, sync_page);
}

#[cfg(feature = "async")]
#[test]
fn async_region_matches_sync_and_payloads() {
    use crate::ConvexPolygon2D;

    let (_, payloads, bytes) = random_with_payloads(20_000, 0xA60);
    let sync = open_slice(bytes.clone());
    let astream = pollster::block_on(StreamIndex2D::open_async(AsyncSlice(bytes))).unwrap();
    let poly = ConvexPolygon2D::new(vec![[100.0, 100.0], [500.0, 100.0], [100.0, 500.0]]);

    let mut sync_ids = sync.search_region(&poly).unwrap();
    let mut async_ids = pollster::block_on(astream.search_region_async(&poly)).unwrap();
    sync_ids.sort_unstable();
    async_ids.sort_unstable();
    assert_eq!(sync_ids, async_ids);

    let mut sync_pairs = sync.search_payloads_region(&poly).unwrap();
    let mut async_pairs = pollster::block_on(astream.search_payloads_region_async(&poly)).unwrap();
    sync_pairs.sort();
    async_pairs.sort();
    assert_eq!(sync_pairs, async_pairs);
    for (id, blob) in &async_pairs {
        assert_eq!(blob, &payloads[*id]);
    }
}

#[cfg(feature = "async")]
#[test]
fn async_payload_region_requires_payload_section() {
    use crate::ConvexPolygon2D;

    let (_, bytes) = random_owned(1000, 0xA61);
    let astream = pollster::block_on(StreamIndex2D::open_async(AsyncSlice(bytes))).unwrap();
    let poly = ConvexPolygon2D::new(vec![[0.0, 0.0], [500.0, 0.0], [0.0, 500.0]]);

    assert!(matches!(
        pollster::block_on(astream.search_payloads_region_async(&poly)),
        Err(StreamError::NoPayload)
    ));
}

#[cfg(feature = "async")]
#[test]
fn async_fixed_width_payload_matches_sync() {
    const STRIDE: usize = 12;
    let (owned, _) = random_owned(20_000, 0xA6F);
    let n = owned.num_items();
    let mut flat = vec![0u8; n * STRIDE];
    for id in 0..n {
        flat[id * STRIDE..id * STRIDE + 8].copy_from_slice(&(id as u64).to_le_bytes());
    }
    let bytes = owned.serialize().records(STRIDE, &flat).to_bytes().unwrap();
    let sync = open_slice(bytes.clone());
    let astream = pollster::block_on(StreamIndex2D::open_async(AsyncSlice(bytes))).unwrap();

    let q = Box2D::new(300.0, 300.0, 380.0, 380.0);
    let mut sync_pairs = sync.search_payloads(q).unwrap();
    let mut async_pairs = pollster::block_on(astream.search_payloads_async(q)).unwrap();
    sync_pairs.sort();
    async_pairs.sort();
    assert_eq!(sync_pairs, async_pairs);
    for (id, blob) in &async_pairs {
        assert_eq!(&blob[..8], &(*id as u64).to_le_bytes());
    }
}

#[cfg(feature = "async")]
#[test]
fn async_3d_search_payloads_matches_sync() {
    use crate::{Box3D, Index3DBuilder};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    let mut rng = StdRng::seed_from_u64(0xA7);
    let n = 20_000;
    let mut builder = Index3DBuilder::new(n).node_size(16);
    for _ in 0..n {
        let c: [f64; 3] = [
            rng.random_range(0.0..1000.0),
            rng.random_range(0.0..1000.0),
            rng.random_range(0.0..1000.0),
        ];
        builder.add(Box3D::new(
            c[0],
            c[1],
            c[2],
            c[0] + 2.0,
            c[1] + 2.0,
            c[2] + 2.0,
        ));
    }
    let owned = builder.finish().unwrap();
    let payloads: Vec<Vec<u8>> = (0..n).map(|i| format!("a3d-{i}").into_bytes()).collect();
    let bytes = owned.to_bytes_with_payloads(&payloads).unwrap();

    let astream = pollster::block_on(StreamIndex3D::open_async(AsyncSlice(bytes))).unwrap();
    let q = Box3D::new(300.0, 300.0, 300.0, 380.0, 380.0, 380.0);
    let pairs = pollster::block_on(astream.search_payloads_async(q)).unwrap();
    let mut got: Vec<usize> = pairs.iter().map(|(id, _)| *id).collect();
    let mut want = owned.search(q);
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want);
    for (id, blob) in &pairs {
        assert_eq!(blob, &payloads[*id]);
    }
}

#[cfg(feature = "async")]
#[test]
fn async_3d_region_matches_sync() {
    use crate::{Box3D, Index3DBuilder};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    let mut rng = StdRng::seed_from_u64(0xA73D);
    let n = 20_000;
    let mut builder = Index3DBuilder::new(n).node_size(16);
    for _ in 0..n {
        let c: [f64; 3] = [
            rng.random_range(0.0..1000.0),
            rng.random_range(0.0..1000.0),
            rng.random_range(0.0..1000.0),
        ];
        builder.add(Box3D::new(
            c[0],
            c[1],
            c[2],
            c[0] + 2.0,
            c[1] + 2.0,
            c[2] + 2.0,
        ));
    }
    let owned = builder.finish().unwrap();
    let bytes = owned.to_bytes();
    let sync = StreamIndex3D::open(SliceReader::new(bytes.clone())).unwrap();
    let astream = pollster::block_on(StreamIndex3D::open_async(AsyncSlice(bytes))).unwrap();
    let q = Box3D::new(300.0, 300.0, 300.0, 380.0, 380.0, 380.0);

    let mut sync_ids = sync.search_region(&q).unwrap();
    let mut async_ids = pollster::block_on(astream.search_region_async(&q)).unwrap();
    sync_ids.sort_unstable();
    async_ids.sort_unstable();
    assert_eq!(sync_ids, async_ids);
}

#[cfg(all(feature = "async", feature = "f32-storage"))]
#[test]
fn async_f32_region_matches_sync() {
    use crate::{Box3D, ConvexPolygon2D, Index3DBuilder};

    let mut builder_2d = Index2DBuilder::new(10_000).node_size(16);
    for i in 0..10_000 {
        let v = i as f64 * 0.1;
        builder_2d.add(Box2D::new(v, v, v + 0.25, v + 0.25));
    }
    let bytes_2d = builder_2d.finish_f32().unwrap().to_bytes();
    let sync_2d = StreamIndex2DF32::open(SliceReader::new(bytes_2d.clone())).unwrap();
    let async_2d = pollster::block_on(StreamIndex2DF32::open_async(AsyncSlice(bytes_2d))).unwrap();
    let poly = ConvexPolygon2D::new(vec![[100.0, 100.0], [700.0, 100.0], [100.0, 700.0]]);
    let mut sync_2d_hits = sync_2d.search_region(&poly).unwrap();
    let mut async_2d_hits = pollster::block_on(async_2d.search_region_async(&poly)).unwrap();
    sync_2d_hits.sort_unstable();
    async_2d_hits.sort_unstable();
    assert_eq!(sync_2d_hits, async_2d_hits);

    let mut builder = Index3DBuilder::new(10_000).node_size(16);
    for i in 0..10_000 {
        let v = i as f64 * 0.1;
        builder.add(Box3D::new(v, v, v, v + 0.25, v + 0.25, v + 0.25));
    }
    let bytes_3d = builder.finish_f32().unwrap().to_bytes();
    let sync_3d = StreamIndex3DF32::open(SliceReader::new(bytes_3d.clone())).unwrap();
    let async_3d = pollster::block_on(StreamIndex3DF32::open_async(AsyncSlice(bytes_3d))).unwrap();
    let q = Box3D::new(200.0, 200.0, 200.0, 500.0, 500.0, 500.0);
    let mut sync_3d_hits = sync_3d.search_region(&q).unwrap();
    let mut async_3d_hits = pollster::block_on(async_3d.search_region_async(&q)).unwrap();
    sync_3d_hits.sort_unstable();
    async_3d_hits.sort_unstable();
    assert_eq!(sync_3d_hits, async_3d_hits);
}

#[test]
fn estimate_brackets_count_and_the_directory_levels_cost_no_reads() {
    // 4096 items, node_size 16: levels 0..=3 with 4096, 256, 16, 1 nodes. The
    // default directory budget caches the top levels but not the leaves.
    let bytes = build_bytes(4096, 16);
    let owned = crate::Index2D::from_bytes(&bytes).unwrap();
    // Cache only the top two levels (17 nodes): the leaves and level 1 stay
    // on the reader.
    let idx = StreamIndex2D::open_with_limits(
        CountingReader::new(SliceReader::new(bytes)),
        StreamLimits {
            directory_budget_bytes: Some(24 * 48),
            ..StreamLimits::default()
        },
    )
    .unwrap();
    let floor = idx.directory_floor();
    assert_eq!(floor, 2, "top two levels cached: floor {floor}");

    for window in [
        Box2D::new(100.0, 100.0, 900.0, 900.0),
        Box2D::new(0.0, 0.0, 5000.0, 5000.0),
        Box2D::new(2000.0, 2000.0, 2010.0, 2010.0),
        Box2D::new(9000.0, 9000.0, 9100.0, 9100.0),
    ] {
        let exact = owned.count(window);
        let before = *idx.core.reader.reads.borrow();
        let free = idx.estimate_count(window, floor).unwrap();
        assert_eq!(
            *idx.core.reader.reads.borrow(),
            before,
            "an estimate at the directory floor must not read"
        );
        assert!(
            free.lower <= exact && exact <= free.upper,
            "{window:?}: {free:?} vs {exact}"
        );
        assert_eq!(free, owned.estimate_count(window, floor));

        // Below the floor it reads, and the bracket closes.
        let refined = idx.estimate_count(window, 0).unwrap();
        assert_eq!((refined.lower, refined.upper), (exact, exact));
        assert!(refined.spread() <= free.spread());
    }
}

#[test]
fn estimate_at_the_floor_reads_nothing_even_for_the_whole_extent() {
    let bytes = build_bytes(4096, 16);
    let idx = StreamIndex2D::open_with_limits(
        CountingReader::new(SliceReader::new(bytes)),
        StreamLimits {
            directory_budget_bytes: Some(24 * 48),
            ..StreamLimits::default()
        },
    )
    .unwrap();
    let after_open = *idx.core.reader.reads.borrow();
    let est = idx
        .estimate_count(Box2D::new(-1.0, -1.0, 1e9, 1e9), idx.directory_floor())
        .unwrap();
    assert_eq!((est.lower, est.upper), (4096, 4096));
    assert_eq!(*idx.core.reader.reads.borrow(), after_open);
}

#[test]
fn estimate_honours_the_read_budget_below_the_floor() {
    let bytes = build_bytes(4096, 16);
    let idx = StreamIndex2D::open_with_limits(
        SliceReader::new(bytes),
        StreamLimits {
            max_reads: Some(0),
            directory_budget_bytes: Some(24 * 48),
            ..StreamLimits::default()
        },
    )
    .unwrap();
    // A window that cuts the tree needs leaf reads at level 0, and none are allowed.
    let window = Box2D::new(100.0, 100.0, 900.0, 900.0);
    let err = idx.estimate_count(window, 0).unwrap_err();
    assert!(matches!(err, StreamError::LimitExceeded), "{err:?}");
    // At the floor the same query reads nothing, so a zero budget is enough.
    let est = idx.estimate_count(window, idx.directory_floor()).unwrap();
    assert!(est.lower <= 801 && 801 <= est.upper, "{est:?}");
}

#[cfg(feature = "async")]
#[test]
fn async_estimate_matches_sync_and_reads_nothing_at_the_floor() {
    use crate::{Box3D, Index3DBuilder};

    // Cache the top levels only, so the floor sits above the leaves and the
    // refined estimate below it has to read.
    let limits = StreamLimits {
        directory_budget_bytes: Some(24 * 48),
        ..StreamLimits::default()
    };
    let no_reads = StreamLimits {
        max_reads: Some(0),
        ..limits
    };

    let bytes = build_bytes(4096, 16);
    let sync = StreamIndex2D::open_with_limits(SliceReader::new(bytes.clone()), limits).unwrap();
    let astream = pollster::block_on(StreamIndex2D::open_with_limits_async(
        AsyncSlice(bytes.clone()),
        limits,
    ))
    .unwrap();
    let starved = pollster::block_on(StreamIndex2D::open_with_limits_async(
        AsyncSlice(bytes),
        no_reads,
    ))
    .unwrap();
    let floor = astream.directory_floor();
    assert_eq!(floor, sync.directory_floor());
    assert!(floor > 0, "the test needs a floor above the leaves");
    for window in [
        Box2D::new(100.0, 100.0, 900.0, 900.0),
        Box2D::new(0.0, 0.0, 5000.0, 5000.0),
        Box2D::new(2000.0, 2000.0, 2010.0, 2010.0),
    ] {
        for stop in [floor, 0] {
            assert_eq!(
                pollster::block_on(astream.estimate_count_async(window, stop)).unwrap(),
                sync.estimate_count(window, stop).unwrap(),
                "{window:?} stop {stop}"
            );
        }
        // At the floor a zero read budget is enough; the whole estimate is local.
        assert_eq!(
            pollster::block_on(starved.estimate_count_async(window, floor)).unwrap(),
            sync.estimate_count(window, floor).unwrap()
        );
    }
    let cut = Box2D::new(100.0, 100.0, 900.0, 900.0);
    let err = pollster::block_on(starved.estimate_count_async(cut, 0)).unwrap_err();
    assert!(matches!(err, StreamError::LimitExceeded), "{err:?}");

    let mut builder = Index3DBuilder::new(4096).node_size(16);
    for i in 0..4096 {
        let v = i as f64 * 0.25;
        builder.add(Box3D::new(v, v, v, v + 2.0, v + 2.0, v + 2.0));
    }
    let bytes_3d = builder.finish().unwrap().to_bytes();
    let limits_3d = StreamLimits {
        directory_budget_bytes: Some(24 * 56),
        ..StreamLimits::default()
    };
    let sync_3d =
        StreamIndex3D::open_with_limits(SliceReader::new(bytes_3d.clone()), limits_3d).unwrap();
    let async_3d = pollster::block_on(StreamIndex3D::open_with_limits_async(
        AsyncSlice(bytes_3d),
        limits_3d,
    ))
    .unwrap();
    let floor_3d = async_3d.directory_floor();
    let q = Box3D::new(100.0, 100.0, 100.0, 600.0, 600.0, 600.0);
    for stop in [floor_3d, 0] {
        assert_eq!(
            pollster::block_on(async_3d.estimate_count_async(q, stop)).unwrap(),
            sync_3d.estimate_count(q, stop).unwrap(),
            "3D stop {stop}"
        );
    }
}

// ---- Block-aligned query reads (`StreamLimits::align_bytes`) ----

/// A reader that logs every `(offset, len)` it serves.
struct LogReader {
    inner: Vec<u8>,
    log: RefCell<Vec<(u64, usize)>>,
}

impl RangeReader for LogReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.log.borrow_mut().push((offset, buf.len()));
        SliceReader::new(self.inner.as_slice()).read_exact_at(offset, buf)
    }
    fn len(&self) -> Option<u64> {
        Some(self.inner.len() as u64)
    }
}

fn align_limits(block: Option<u64>) -> StreamLimits {
    StreamLimits {
        align_bytes: block,
        ..StreamLimits::default()
    }
}

/// The files the alignment tests run over: SoA, interleaved, a variable
/// payload with a prefix section and a fixed-width payload.
fn alignment_files() -> Vec<Vec<u8>> {
    let (owned, soa) = random_owned(20_000, 0xA119);
    let payloads: Vec<Vec<u8>> = (0..20_000)
        .map(|i| format!("payload-{i}-{}", "x".repeat(i % 40)).into_bytes())
        .collect();
    let flat: Vec<u8> = (0..20_000 * 12).map(|i| i as u8).collect();
    vec![
        soa,
        owned.serialize().interleaved().to_bytes().unwrap(),
        owned
            .serialize()
            .payloads(&payloads)
            .payload_prefix_len(8)
            .to_bytes()
            .unwrap(),
        owned.serialize().records(12, &flat).to_bytes().unwrap(),
    ]
}

const ALIGN_QUERIES: [Box2D; 3] = [
    Box2D {
        min_x: 500.0,
        min_y: 500.0,
        max_x: 500.0,
        max_y: 500.0,
    },
    Box2D {
        min_x: 300.0,
        min_y: 300.0,
        max_x: 340.0,
        max_y: 340.0,
    },
    Box2D {
        min_x: 100.0,
        min_y: 100.0,
        max_x: 600.0,
        max_y: 600.0,
    },
];

/// Everything the sync queries return for `bytes` under `block` and the reads
/// the queries issued (open excluded).
#[allow(clippy::type_complexity)]
fn aligned_sync_run(bytes: &[u8], block: Option<u64>) -> (Vec<String>, Vec<(u64, usize)>, u64) {
    let reader = LogReader {
        inner: bytes.to_vec(),
        log: RefCell::new(Vec::new()),
    };
    let stream = StreamIndex2D::open_with_limits(reader, align_limits(block)).unwrap();
    stream.core.reader.log.borrow_mut().clear();
    let mut out = Vec::new();
    for q in ALIGN_QUERIES {
        let mut ids = stream.search(q).unwrap();
        ids.sort_unstable();
        out.push(format!("{ids:?}"));
        if stream.has_payload() {
            let mut pairs = stream.search_payloads(q).unwrap();
            pairs.sort_unstable();
            out.push(format!("{pairs:?}"));
            let mut ranks = Vec::new();
            stream
                .search_payload_prefixes_each(q, 8, |p| {
                    ranks.push(p.leaf_rank);
                    out.push(format!("{} {} {:?}", p.id, p.payload_len, p.prefix));
                })
                .unwrap();
            let page: Vec<usize> = ranks.iter().copied().step_by(3).collect();
            stream
                .payloads_at_ranks_each(&page, |rank, blob| out.push(format!("{rank} {blob:?}")))
                .unwrap();
        }
    }
    let log = stream.core.reader.log.borrow().clone();
    (out, log, stream.core.data_end)
}

fn assert_block_aligned(log: &[(u64, usize)], block: u64, data_end: u64) {
    assert!(!log.is_empty());
    for &(offset, len) in log {
        let end = offset + len as u64;
        assert!(
            offset.is_multiple_of(block),
            "read at {offset} is not aligned to {block}"
        );
        assert!(
            end.is_multiple_of(block) || end == data_end,
            "read [{offset}, {end}) does not end on a {block}-byte block"
        );
    }
}

#[test]
fn aligned_reads_return_the_same_answers_on_block_boundaries() {
    for bytes in alignment_files() {
        let (want, exact_log, _) = aligned_sync_run(&bytes, None);
        assert!(exact_log.iter().any(|&(offset, _)| offset % 1000 != 0));
        for block in [1000, 16 * 1024, 64 * 1024] {
            let (got, log, data_end) = aligned_sync_run(&bytes, Some(block));
            assert_eq!(got, want, "block {block}");
            assert_block_aligned(&log, block, data_end);
        }
        // Zero means off.
        let (got, log, _) = aligned_sync_run(&bytes, Some(0));
        assert_eq!(got, want);
        assert_eq!(log, exact_log);
    }
}

#[test]
fn aligned_reads_merge_runs_that_share_a_block() {
    let (_, bytes) = random_owned(50_000, 0xA11A);
    let q = Box2D::new(100.0, 100.0, 400.0, 400.0);
    let cost = |block: Option<u64>| {
        let stream = StreamIndex2D::open_with_limits(
            CountingReader::new(SliceReader::new(bytes.clone())),
            align_limits(block),
        )
        .unwrap();
        let (r0, b0) = (
            *stream.core.reader.reads.borrow(),
            *stream.core.reader.bytes.borrow(),
        );
        let mut hits = stream.search(q).unwrap();
        hits.sort_unstable();
        let reads = *stream.core.reader.reads.borrow() - r0;
        let read_bytes = *stream.core.reader.bytes.borrow() - b0;
        (reads, read_bytes, hits)
    };
    let (exact_reads, exact_bytes, want) = cost(None);
    let (reads, read_bytes, hits) = cost(Some(64 * 1024));
    assert_eq!(hits, want);
    assert!(
        reads < exact_reads,
        "64 KiB blocks should merge runs: {reads} reads vs {exact_reads}"
    );
    assert!(read_bytes > exact_bytes);
}

#[test]
fn aligned_reads_are_charged_whole_blocks() {
    let (_, bytes) = random_owned(20_000, 0xA11B);
    let q = ALIGN_QUERIES[0];
    let stream = open_slice_counting(bytes.clone());
    let before = *stream.core.reader.bytes.borrow();
    stream.search(q).unwrap();
    let exact = *stream.core.reader.bytes.borrow() - before;
    assert!(exact > 0 && exact < 16 * 1024);

    let limits = StreamLimits {
        max_read_bytes: Some(exact),
        ..align_limits(Some(16 * 1024))
    };
    let aligned = StreamIndex2D::open_with_limits(SliceReader::new(bytes.clone()), limits).unwrap();
    assert!(matches!(aligned.search(q), Err(StreamError::LimitExceeded)));
    let limits = StreamLimits {
        max_read_bytes: Some(exact),
        ..StreamLimits::default()
    };
    let exact_stream = StreamIndex2D::open_with_limits(SliceReader::new(bytes), limits).unwrap();
    assert!(exact_stream.search(q).is_ok());
}

/// An async reader that logs every `(offset, len)` it serves.
#[cfg(feature = "async")]
struct AsyncLogReader {
    inner: Vec<u8>,
    log: RefCell<Vec<(u64, usize)>>,
}

#[cfg(feature = "async")]
impl AsyncRangeReader for AsyncLogReader {
    async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.log.borrow_mut().push((offset, buf.len()));
        YieldOnce(false).await;
        SliceReader::new(self.inner.as_slice()).read_exact_at(offset, buf)
    }
    fn len(&self) -> Option<u64> {
        Some(self.inner.len() as u64)
    }
}

#[cfg(feature = "async")]
#[allow(clippy::type_complexity)]
fn aligned_async_run(bytes: &[u8], block: Option<u64>) -> (Vec<String>, Vec<(u64, usize)>, u64) {
    let reader = AsyncLogReader {
        inner: bytes.to_vec(),
        log: RefCell::new(Vec::new()),
    };
    let stream = pollster::block_on(StreamIndex2D::open_with_limits_async(
        reader,
        align_limits(block),
    ))
    .unwrap();
    stream.core.reader.log.borrow_mut().clear();
    let mut out = Vec::new();
    for q in ALIGN_QUERIES {
        let mut ids = pollster::block_on(stream.search_async(q)).unwrap();
        ids.sort_unstable();
        out.push(format!("{ids:?}"));
        if stream.has_payload_async() {
            let mut pairs = pollster::block_on(stream.search_payloads_async(q)).unwrap();
            pairs.sort_unstable();
            out.push(format!("{pairs:?}"));
            let mut ranks = Vec::new();
            pollster::block_on(stream.visit_payload_prefixes_async(q, 8, |p| {
                ranks.push(p.leaf_rank);
                out.push(format!("{} {} {:?}", p.id, p.payload_len, p.prefix));
            }))
            .unwrap();
            let page: Vec<usize> = ranks.iter().copied().step_by(3).collect();
            pollster::block_on(stream.visit_payloads_at_ranks_async(&page, |rank, blob| {
                out.push(format!("{rank} {blob:?}"))
            }))
            .unwrap();
        }
    }
    let log = stream.core.reader.log.borrow().clone();
    (out, log, stream.core.data_end)
}

#[cfg(feature = "async")]
#[test]
fn async_aligned_reads_match_sync_on_block_boundaries() {
    for bytes in alignment_files() {
        let (want, _, _) = aligned_sync_run(&bytes, None);
        let (got, _, _) = aligned_async_run(&bytes, None);
        assert_eq!(got, want);
        for block in [1000, 16 * 1024, 64 * 1024] {
            let (got, log, data_end) = aligned_async_run(&bytes, Some(block));
            assert_eq!(got, want, "block {block}");
            assert_block_aligned(&log, block, data_end);
            // A batch never fetches the same block twice.
            let (_, sync_log, _) = aligned_sync_run(&bytes, Some(block));
            assert!(log.len() <= sync_log.len());
        }
    }
}

#[cfg(feature = "async")]
#[test]
fn async_wave_counts_match_layout_and_payload_mode() {
    let (owned, soa) = random_owned(20_000, 0x5A7E);
    let interleaved = owned.serialize().interleaved().to_bytes().unwrap();
    let payloads: Vec<Vec<u8>> = (0..owned.num_items())
        .map(|i| vec![(i & 0xff) as u8; 24 + (i % 32)])
        .collect();
    let var_soa = owned.serialize().payloads(&payloads).to_bytes().unwrap();
    let var_ilv = owned
        .serialize()
        .interleaved()
        .payloads(&payloads)
        .to_bytes()
        .unwrap();
    let flat: Vec<u8> = (0..owned.num_items() * 12).map(|i| i as u8).collect();
    let fixed_soa = owned.serialize().records(12, &flat).to_bytes().unwrap();
    let fixed_ilv = owned
        .serialize()
        .interleaved()
        .records(12, &flat)
        .to_bytes()
        .unwrap();

    let open_waves = |bytes: &[u8]| {
        let reader = WaveReader {
            inner: bytes.to_vec(),
            waves: Default::default(),
        };
        let stream = pollster::block_on(StreamIndex2D::open_async(reader)).unwrap();
        stream.core.reader.waves.set(0);
        stream
    };

    let q = Box2D::new(300.0, 300.0, 420.0, 420.0);

    let s_soa = open_waves(&soa);
    assert!(
        !pollster::block_on(s_soa.search_async(q))
            .unwrap()
            .is_empty()
    );
    assert_eq!(s_soa.core.reader.waves.get(), 2);

    let s_ilv = open_waves(&interleaved);
    assert!(
        !pollster::block_on(s_ilv.search_async(q))
            .unwrap()
            .is_empty()
    );
    assert_eq!(s_ilv.core.reader.waves.get(), 1);

    let s_est = open_waves(&soa);
    let floor = s_est.directory_floor();
    assert!(floor > 0);
    pollster::block_on(s_est.estimate_count_async(q, floor)).unwrap();
    assert_eq!(s_est.core.reader.waves.get(), 0);
    pollster::block_on(s_est.estimate_count_async(q, 0)).unwrap();
    assert_eq!(s_est.core.reader.waves.get(), 1);

    let s_f_soa = open_waves(&fixed_soa);
    assert!(
        !pollster::block_on(s_f_soa.search_payloads_async(q))
            .unwrap()
            .is_empty()
    );
    assert_eq!(s_f_soa.core.reader.waves.get(), 3);

    let s_f_ilv = open_waves(&fixed_ilv);
    assert!(
        !pollster::block_on(s_f_ilv.search_payloads_async(q))
            .unwrap()
            .is_empty()
    );
    assert_eq!(s_f_ilv.core.reader.waves.get(), 2);

    let s_v_soa = open_waves(&var_soa);
    assert!(
        !pollster::block_on(s_v_soa.search_payloads_async(q))
            .unwrap()
            .is_empty()
    );
    assert_eq!(s_v_soa.core.reader.waves.get(), 4);

    let s_v_ilv = open_waves(&var_ilv);
    assert!(
        !pollster::block_on(s_v_ilv.search_payloads_async(q))
            .unwrap()
            .is_empty()
    );
    assert_eq!(s_v_ilv.core.reader.waves.get(), 3);

    // Accepted subtrees add no dependent read, and a window over everything needs
    // only the leaf ids.
    let wide = Box2D::new(100.0, 100.0, 900.0, 900.0);
    let full = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);
    for (bytes, query, waves) in [
        (&soa, wide, 2),
        (&interleaved, wide, 1),
        (&soa, full, 1),
        (&interleaved, full, 1),
    ] {
        let stream = open_waves(bytes);
        let found = pollster::block_on(stream.search_async(query)).unwrap();
        assert_eq!(found.len(), owned.search(query).len());
        assert_eq!(stream.core.reader.waves.get(), waves);
    }
}

#[test]
fn prefix_len_zero_with_prefix_section_reads_no_prefixes() {
    let (owned, _) = random_owned(20_000, 0x2E80);
    let payloads: Vec<Vec<u8>> = (0..owned.num_items())
        .map(|i| vec![(i & 0xff) as u8; 64 + (i % 64)])
        .collect();
    let without_pfix = owned.serialize().payloads(&payloads).to_bytes().unwrap();
    let with_pfix = owned
        .serialize()
        .payloads(&payloads)
        .payload_prefix_len(16)
        .to_bytes()
        .unwrap();
    let q = Box2D::new(300.0, 300.0, 420.0, 420.0);

    let run_sync = |bytes: Vec<u8>| {
        let s = open_slice_counting(bytes);
        *s.core.reader.reads.borrow_mut() = 0;
        *s.core.reader.bytes.borrow_mut() = 0;
        let mut out = Vec::new();
        s.search_payload_prefixes_each(q, 0, |p| {
            assert!(p.prefix.is_empty());
            out.push((p.id, p.leaf_rank, p.payload_len));
        })
        .unwrap();
        let reads = *s.core.reader.reads.borrow();
        let read_bytes = *s.core.reader.bytes.borrow();
        (out, reads, read_bytes)
    };

    let (want_out, want_reads, want_bytes) = run_sync(without_pfix);
    let (got_out, got_reads, got_bytes) = run_sync(with_pfix.clone());
    assert!(!want_out.is_empty());
    assert_eq!(got_out, want_out);
    assert_eq!((got_reads, got_bytes), (want_reads, want_bytes));

    #[cfg(feature = "async")]
    {
        let reader = WaveReader {
            inner: with_pfix,
            waves: Default::default(),
        };
        let a = pollster::block_on(StreamIndex2D::open_async(reader)).unwrap();
        a.core.reader.waves.set(0);
        let mut a_out = Vec::new();
        pollster::block_on(a.visit_payload_prefixes_async(q, 0, |p| {
            assert!(p.prefix.is_empty());
            a_out.push((p.id, p.leaf_rank, p.payload_len));
        }))
        .unwrap();
        assert_eq!(a_out, want_out);
        // 2 descent waves (boxes + indices) + 1 offset-table wave = 3 (no PFIX wave).
        assert_eq!(a.core.reader.waves.get(), 3);
    }
}

#[test]
fn try_visit_and_try_search_region_each_support_control_flow() {
    use std::ops::ControlFlow;

    let (_, bytes) = random_owned(200, 0x75901);
    let full = Box2D::new(-1.0, -1.0, 2000.0, 2000.0);

    // Stopping early stays within max_items even when total hits exceed it.
    let stream = StreamIndex2D::open_with_limits(
        SliceReader::new(bytes.clone()),
        StreamLimits {
            max_items: Some(5),
            ..Default::default()
        },
    )
    .unwrap();

    let mut seen = 0usize;
    let res = stream
        .try_visit(full, |id| {
            seen += 1;
            if seen == 5 {
                ControlFlow::Break(id)
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert!(matches!(res, ControlFlow::Break(_)));
    assert_eq!(seen, 5);

    let mut seen_region = 0usize;
    let res_region = stream
        .try_search_region_each(&full, |id| {
            seen_region += 1;
            if seen_region == 3 {
                ControlFlow::Break(id)
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert!(matches!(res_region, ControlFlow::Break(_)));
    assert_eq!(seen_region, 3);

    // Empty match returns Continue(()).
    let miss = Box2D::new(50_000.0, 50_000.0, 50_001.0, 50_001.0);
    let res_miss = stream.try_visit(miss, ControlFlow::Break).unwrap();
    assert_eq!(res_miss, ControlFlow::Continue(()));

    #[cfg(feature = "async")]
    {
        let astream = pollster::block_on(StreamIndex2D::open_with_limits_async(
            AsyncSlice(bytes),
            StreamLimits {
                max_items: Some(4),
                ..Default::default()
            },
        ))
        .unwrap();
        let mut aseen = 0usize;
        let ares = pollster::block_on(astream.try_visit_async(full, |id| {
            aseen += 1;
            if aseen == 4 {
                ControlFlow::Break(id)
            } else {
                ControlFlow::Continue(())
            }
        }))
        .unwrap();
        assert!(matches!(ares, ControlFlow::Break(_)));
        assert_eq!(aseen, 4);

        let mut aseen_r = 0usize;
        let ares_r = pollster::block_on(astream.try_visit_region_async(&full, |id| {
            aseen_r += 1;
            if aseen_r == 2 {
                ControlFlow::Break(id)
            } else {
                ControlFlow::Continue(())
            }
        }))
        .unwrap();
        assert!(matches!(ares_r, ControlFlow::Break(_)));
        assert_eq!(aseen_r, 2);
    }
}
