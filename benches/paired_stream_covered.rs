//! What accepting a whole subtree saves a streaming region query.
//!
//! The `tested` arm hides the region's `contains_box`, so the descent reads and
//! tests every box below an overlapping node; the `covered` arm takes an accepted
//! subtree by its leaf range. Both return the same items in the same order.
//!
//! Prints reads and bytes per query first (they do not depend on the machine),
//! then the paired timings over an in-memory reader and a local file.
//!
//! `STREAM_ITEMS` (default 1,000,000) sets the index size.

#[path = "support/paired.rs"]
mod paired;
#[path = "support/pin.rs"]
mod pin;

use std::cell::Cell;
use std::hint::black_box;
use std::io;

use packed_spatial_index::{
    Box3D, FileReader, Frustum3D, Index3D, Index3DBuilder, Overlaps3D, RangeReader, SliceReader,
    StreamDirectory, StreamIndex3D, StreamLimits,
};
use paired::{arm, run};
use rand::{RngExt, SeedableRng, rngs::StdRng};

const SIDE: f64 = 10_000.0;

/// The region with its containment test hidden.
struct Tested<Q>(Q);

impl<Q: Overlaps3D> Overlaps3D for Tested<Q> {
    fn overlaps_box(&self, bx: Box3D) -> bool {
        self.0.overlaps_box(bx)
    }
}

struct Counting<'a> {
    inner: SliceReader<&'a [u8]>,
    reads: Cell<usize>,
    bytes: Cell<usize>,
}

impl RangeReader for Counting<'_> {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.reads.set(self.reads.get() + 1);
        self.bytes.set(self.bytes.get() + buf.len());
        self.inner.read_exact_at(offset, buf)
    }

    fn len(&self) -> Option<u64> {
        self.inner.len()
    }
}

fn build(n: usize) -> Index3D {
    let mut rng = StdRng::seed_from_u64(0x57AE);
    let mut builder = Index3DBuilder::new(n);
    for _ in 0..n {
        let min: [f64; 3] = std::array::from_fn(|_| rng.random_range(0.0..SIDE));
        let len: [f64; 3] = std::array::from_fn(|_| rng.random_range(0.0..20.0));
        builder.add(Box3D::new(
            min[0],
            min[1],
            min[2],
            min[0] + len[0],
            min[1] + len[1],
            min[2] + len[2],
        ));
    }
    builder.finish().unwrap()
}

/// A centred cube holding about `share` of the items.
fn window(share: f64) -> Box3D {
    let half = SIDE * share.cbrt() / 2.0;
    let (lo, hi) = (SIDE / 2.0 - half, SIDE / 2.0 + half);
    Box3D::new(lo, lo, lo, hi, hi, hi)
}

fn count<R: RangeReader, Q: Overlaps3D>(index: &StreamIndex3D<R>, query: &Q) -> usize {
    let mut sum = 0usize;
    index
        .search_region_each(query, |id| sum = sum.wrapping_add(id))
        .unwrap();
    sum
}

/// Full x, the middle 40% of y and z: a region with 16% of the items.
fn slab() -> Frustum3D {
    let (lo, hi) = (SIDE * 0.3, SIDE * 0.7);
    Frustum3D::from_planes([
        [1.0, 0.0, 0.0, SIDE],
        [-1.0, 0.0, 0.0, 2.0 * SIDE],
        [0.0, 1.0, 0.0, -lo],
        [0.0, -1.0, 0.0, hi],
        [0.0, 0.0, 1.0, -lo],
        [0.0, 0.0, -1.0, hi],
    ])
}

/// Print reads and bytes of `query` with and without its containment test, at
/// the default coalescing gap and at one sized for a remote source.
fn report_io<Q: Overlaps3D>(title: &str, directory: &StreamDirectory, bytes: &[u8], query: &Q) {
    for gap in [4 * 1024, 64 * 1024, 256 * 1024] {
        let mut limits = StreamLimits::default();
        limits.coalesce_gap_bytes = Some(gap);
        // Reattached to the directory, so the counters hold the query's own reads.
        let attach = || {
            let reader = Counting {
                inner: SliceReader::new(bytes),
                reads: Cell::new(0),
                bytes: Cell::new(0),
            };
            StreamIndex3D::from_directory_with_limits(directory, reader, limits).unwrap()
        };
        let io = |(hits, index): (Vec<usize>, StreamIndex3D<Counting<'_>>)| {
            let (_, reader) = index.into_directory();
            (hits, reader.reads.get(), reader.bytes.get())
        };
        let index = attach();
        let (want, reads, read_bytes) = io((index.search_region(&Tested(query)).unwrap(), index));
        let index = attach();
        let (got, fast_reads, fast_bytes) = io((index.search_region(query).unwrap(), index));
        assert_eq!(got, want);
        println!(
            "{title}, gap {} KiB: {} hits, tested {reads} reads / {read_bytes} B, \
             covered {fast_reads} reads / {fast_bytes} B",
            gap / 1024,
            want.len(),
        );
    }
}

fn main() {
    pin::pin_from_env();
    let n: usize = std::env::var("STREAM_ITEMS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(1_000_000);
    let index = build(n);
    let dir = std::env::temp_dir();
    for (layout, bytes) in [
        ("default", index.to_bytes()),
        ("interleaved", index.to_bytes_interleaved()),
    ] {
        let path = dir.join(format!(
            "psi_stream_covered_{}_{layout}.psindex",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let (directory, _) = StreamIndex3D::open(SliceReader::new(&bytes[..]))
            .unwrap()
            .into_directory();
        report_io(
            &format!("{layout}, slab frustum"),
            &directory,
            &bytes,
            &slab(),
        );
        for share in [0.0, 0.001, 0.065, 0.5, 1.0] {
            let query = window(share);
            let title = format!("{layout}, {}% window", share * 100.0);
            report_io(&title, &directory, &bytes, &query);

            let slice = StreamIndex3D::open(SliceReader::new(&bytes[..])).unwrap();
            let file = StreamIndex3D::open(FileReader::open(&path).unwrap()).unwrap();
            run(
                &title,
                &mut [
                    arm("slice, tested", || count(&slice, &Tested(black_box(query)))),
                    arm("slice, covered", || count(&slice, &black_box(query))),
                    arm("file, tested", || count(&file, &Tested(black_box(query)))),
                    arm("file, covered", || count(&file, &black_box(query))),
                ],
                "slice, tested",
            );
        }
        std::fs::remove_file(&path).unwrap();
    }
}
