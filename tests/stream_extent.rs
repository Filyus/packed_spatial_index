//! `extent` reads the cached root: it works with any reader and costs no I/O.
#![cfg(all(feature = "stream", feature = "f32-storage", feature = "simd"))]

use std::cell::Cell;
use std::io;

use packed_spatial_index::{
    Box2D, Box3D, Index2DBuilder, Index3DBuilder, RangeReader, StreamIndex2D, StreamIndex2DF32,
    StreamIndex3D, StreamIndex3DF32,
};

struct Counting<'a> {
    data: &'a [u8],
    reads: &'a Cell<usize>,
}

impl Counting<'_> {
    fn read(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.reads.set(self.reads.get() + 1);
        let start = offset as usize;
        buf.copy_from_slice(&self.data[start..start + buf.len()]);
        Ok(())
    }
}

impl RangeReader for Counting<'_> {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.read(offset, buf)
    }
    fn len(&self) -> Option<u64> {
        Some(self.data.len() as u64)
    }
}

/// Implements only `AsyncRangeReader`, never `RangeReader`.
#[cfg(feature = "async")]
struct AsyncOnly<'a>(Counting<'a>);

#[cfg(feature = "async")]
impl packed_spatial_index::AsyncRangeReader for AsyncOnly<'_> {
    async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.0.read(offset, buf)
    }
    fn len(&self) -> Option<u64> {
        Some(self.0.data.len() as u64)
    }
}

macro_rules! check {
    ($index:ident, $bytes:expr, $expected:expr) => {{
        let data: &[u8] = &$bytes;
        let reads = Cell::new(0);
        let reader = || Counting {
            data,
            reads: &reads,
        };

        let index = $index::open(reader()).unwrap();
        reads.set(0);
        assert_eq!(index.extent(), $expected);
        assert_eq!(reads.get(), 0);

        #[cfg(feature = "async")]
        {
            let index = pollster::block_on($index::open_async(AsyncOnly(reader()))).unwrap();
            reads.set(0);
            assert_eq!(index.extent(), $expected);
            assert_eq!(reads.get(), 0);
        }
    }};
}

fn boxes_2d() -> [Box2D; 3] {
    [
        Box2D::new(-4.0, 1.0, -3.0, 2.0),
        Box2D::new(0.0, -8.5, 1.0, 0.0),
        Box2D::new(5.0, 3.0, 7.5, 9.0),
    ]
}

fn boxes_3d() -> [Box3D; 3] {
    [
        Box3D::new(-4.0, 1.0, 2.0, -3.0, 2.0, 3.0),
        Box3D::new(0.0, -8.5, -1.0, 1.0, 0.0, 0.0),
        Box3D::new(5.0, 3.0, -6.5, 7.5, 9.0, 11.0),
    ]
}

/// The first `n` boxes. With node size 2, three boxes need two levels above the leaves.
fn builder_2d(n: usize) -> Index2DBuilder {
    let mut builder = Index2DBuilder::new(n).node_size(2);
    for b in &boxes_2d()[..n] {
        builder.add(*b);
    }
    builder
}

fn builder_3d(n: usize) -> Index3DBuilder {
    let mut builder = Index3DBuilder::new(n).node_size(2);
    for b in &boxes_3d()[..n] {
        builder.add(*b);
    }
    builder
}

#[test]
fn extent_is_exact_and_free_on_every_stream_reader() {
    let cases = [
        (0, None, None),
        (
            3,
            Some(Box2D::new(-4.0, -8.5, 7.5, 9.0)),
            Some(Box3D::new(-4.0, -8.5, -6.5, 7.5, 9.0, 11.0)),
        ),
    ];
    for (n, flat, solid) in cases {
        check!(
            StreamIndex2D,
            builder_2d(n).finish().unwrap().to_bytes(),
            flat
        );
        check!(
            StreamIndex3D,
            builder_3d(n).finish().unwrap().to_bytes(),
            solid
        );
        check!(
            StreamIndex2DF32,
            builder_2d(n).finish_simd_f32().unwrap().to_bytes(),
            flat
        );
        check!(
            StreamIndex3DF32,
            builder_3d(n).finish_simd_f32().unwrap().to_bytes(),
            solid
        );
    }
}
