//! A streamed region query takes a subtree its `contains_box` accepts by leaf
//! range. Hiding `contains_box` turns that off, so the two must agree on every
//! frontend, layout and payload kind, and the shortcut must never read more.
#![cfg(all(feature = "f32-storage", feature = "async"))]

use std::cell::Cell;
use std::io;

use packed_spatial_index::{
    AsyncRangeReader, Box2D, Box3D, Index2DBuilder, Index3DBuilder, Overlaps2D, Overlaps3D,
    PayloadPrefix, RangeReader, SliceReader, StreamIndex2D, StreamIndex2DF32, StreamIndex3D,
    StreamIndex3DF32,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const N: usize = 30_000;

/// The same region with its containment test hidden.
struct Tested<Q>(Q);

impl Overlaps2D for Tested<Box2D> {
    fn overlaps_box(&self, bx: Box2D) -> bool {
        self.0.overlaps(bx)
    }
}

impl Overlaps3D for Tested<Box3D> {
    fn overlaps_box(&self, bx: Box3D) -> bool {
        self.0.overlaps(bx)
    }
}

/// Adds up the bytes both read paths ask for.
struct Counting<'a> {
    inner: SliceReader<&'a [u8]>,
    bytes: &'a Cell<usize>,
}

impl RangeReader for Counting<'_> {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.bytes.set(self.bytes.get() + buf.len());
        self.inner.read_exact_at(offset, buf)
    }
    fn len(&self) -> Option<u64> {
        self.inner.len()
    }
}

struct AsyncCounting<'a>(Counting<'a>);

impl AsyncRangeReader for AsyncCounting<'_> {
    async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        RangeReader::read_exact_at(&self.0, offset, buf)
    }
    fn len(&self) -> Option<u64> {
        RangeReader::len(&self.0)
    }
}

type Prefixes = Vec<(usize, usize, Vec<u8>, usize)>;

fn keep(out: &mut Prefixes) -> impl FnMut(PayloadPrefix<'_>) + '_ {
    |p| out.push((p.id, p.leaf_rank, p.prefix.to_vec(), p.payload_len))
}

/// Check one serialized file against its owned index for every window.
macro_rules! check {
    ($stream:ident, $bytes:expr, $owned:expr, $windows:expr, $payload:expr) => {{
        let bytes: &[u8] = &$bytes;
        let total = Cell::new(0);
        let reader = || Counting {
            inner: SliceReader::new(bytes),
            bytes: &total,
        };
        let spent = || total.replace(0);
        let sync = $stream::open(reader()).unwrap();
        let fut = pollster::block_on($stream::open_async(AsyncCounting(reader()))).unwrap();
        spent();
        let mut saved = 0;
        for query in $windows {
            let tested = Tested(query);
            let want = sync.search_region(&tested).unwrap();
            let want_bytes = spent();
            assert_eq!(sync.search_region(&query).unwrap(), want);
            let got_bytes = spent();
            assert!(got_bytes <= want_bytes, "{got_bytes} > {want_bytes}");
            saved += want_bytes - got_bytes;
            assert_eq!(sync.search(query).unwrap(), want);
            assert_eq!(spent(), got_bytes);

            assert_eq!(pollster::block_on(fut.search_async(query)).unwrap(), want);
            assert_eq!(spent(), got_bytes);
            assert_eq!(
                pollster::block_on(fut.search_region_async(&query)).unwrap(),
                want
            );

            let mut sorted = want.clone();
            sorted.sort_unstable();
            let mut owned = $owned.search(query);
            owned.sort_unstable();
            assert_eq!(sorted, owned);

            if $payload {
                let blobs = sync.search_payloads_region(&tested).unwrap();
                assert_eq!(sync.search_payloads(query).unwrap(), blobs);
                assert_eq!(
                    pollster::block_on(fut.search_payloads_async(query)).unwrap(),
                    blobs
                );
                let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
                sync.search_payload_prefixes_region_each(&tested, 4, keep(&mut a))
                    .unwrap();
                sync.search_payload_prefixes_each(query, 4, keep(&mut b))
                    .unwrap();
                pollster::block_on(fut.visit_payload_prefixes_async(query, 4, keep(&mut c)))
                    .unwrap();
                assert_eq!(a, b);
                assert_eq!(a, c);
            }
            spent();
        }
        saved
    }};
}

/// Every layout and payload kind of one owned index.
macro_rules! check_layouts {
    ($stream:ident, $owned:expr, $windows:expr) => {{
        let owned = $owned;
        let blobs: Vec<Vec<u8>> = (0..N).map(|i| vec![i as u8; 5 + i % 20]).collect();
        let records: Vec<u8> = (0..N * 12).map(|i| i as u8).collect();
        let saved = check!(
            $stream,
            owned.serialize().to_bytes().unwrap(),
            owned,
            $windows,
            false
        );
        // Separate ids: the boxes of accepted leaves are never fetched.
        assert!(saved > 0);
        check!(
            $stream,
            owned.serialize().interleaved().to_bytes().unwrap(),
            owned,
            $windows,
            false
        );
        check!(
            $stream,
            owned.serialize().payloads(&blobs).to_bytes().unwrap(),
            owned,
            $windows,
            true
        );
        check!(
            $stream,
            owned
                .serialize()
                .interleaved()
                .records(12, &records)
                .to_bytes()
                .unwrap(),
            owned,
            $windows,
            true
        );
    }};
}

/// Empty, narrow, thin, wide, off-centre and whole-extent windows.
const SPANS: [([f64; 3], [f64; 3]); 7] = [
    ([-9.0; 3], [-8.0; 3]),
    ([500.0; 3], [510.0; 3]),
    ([0.0, 500.0, 500.0], [1000.0, 505.0, 505.0]),
    ([250.0; 3], [750.0; 3]),
    ([0.0, 0.0, 0.0], [900.0, 600.0, 1100.0]),
    ([3.0; 3], [1003.0; 3]),
    ([-1.0; 3], [2000.0; 3]),
];

fn corners(seed: u64) -> Vec<[f64; 3]> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..N)
        .map(|_| std::array::from_fn(|_| rng.random_range(0.0..1000.0)))
        .collect()
}

fn builder_2d() -> Index2DBuilder {
    let mut b = Index2DBuilder::new(N).node_size(8);
    for c in corners(2) {
        b.add(Box2D::new(c[0], c[1], c[0] + 3.0, c[1] + 3.0));
    }
    b
}

fn builder_3d() -> Index3DBuilder {
    let mut b = Index3DBuilder::new(N).node_size(8);
    for c in corners(3) {
        b.add(Box3D::new(
            c[0],
            c[1],
            c[2],
            c[0] + 3.0,
            c[1] + 3.0,
            c[2] + 3.0,
        ));
    }
    b
}

fn windows_2d() -> impl Iterator<Item = Box2D> {
    SPANS
        .into_iter()
        .map(|(lo, hi)| Box2D::new(lo[0], lo[1], hi[0], hi[1]))
}

fn windows_3d() -> impl Iterator<Item = Box3D> {
    SPANS
        .into_iter()
        .map(|(lo, hi)| Box3D::new(lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]))
}

#[test]
fn covered_subtrees_match_tested_ones_2d() {
    check_layouts!(StreamIndex2D, builder_2d().finish().unwrap(), windows_2d());
}

#[test]
fn covered_subtrees_match_tested_ones_3d() {
    check_layouts!(StreamIndex3D, builder_3d().finish().unwrap(), windows_3d());
}

#[test]
fn covered_subtrees_match_tested_ones_2d_f32() {
    check_layouts!(
        StreamIndex2DF32,
        builder_2d().finish_f32().unwrap(),
        windows_2d()
    );
}

#[test]
fn covered_subtrees_match_tested_ones_3d_f32() {
    check_layouts!(
        StreamIndex3DF32,
        builder_3d().finish_f32().unwrap(),
        windows_3d()
    );
}
