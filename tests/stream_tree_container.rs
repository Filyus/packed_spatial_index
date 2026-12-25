#![cfg(feature = "stream")]

use std::{
    io,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use packed_spatial_index::{
    Box2D, Index2D, Index2DBuilder, RangeReader, SliceReader, read_tree_container,
};

struct CountingBytes {
    inner: SliceReader<Vec<u8>>,
    bytes_read: Arc<AtomicU64>,
}

impl RangeReader for CountingBytes {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.bytes_read
            .fetch_add(buf.len() as u64, Ordering::SeqCst);
        self.inner.read_exact_at(offset, buf)
    }

    fn len(&self) -> Option<u64> {
        self.inner.len()
    }
}

#[test]
fn read_tree_container_skips_payload_and_preserves_aggregates() {
    let mut builder = Index2DBuilder::new(64).node_size(4);
    let mut weights = Vec::new();
    let mut payloads = Vec::new();
    for i in 0..64u32 {
        let x = f64::from(i);
        builder.add(Box2D::new(x, x, x + 1.0, x + 1.0));
        weights.push(f64::from(i + 1));
        payloads.push(vec![0xAB; 4096]);
    }
    let index = builder.aggregate_scalar(&weights).finish().unwrap();
    let full = index
        .to_bytes_with_payloads(&payloads.iter().map(Vec::as_slice).collect::<Vec<_>>())
        .unwrap();

    let bytes_read = Arc::new(AtomicU64::new(0));
    let reader = CountingBytes {
        inner: SliceReader::new(full.clone()),
        bytes_read: Arc::clone(&bytes_read),
    };
    let tree_only = read_tree_container(&reader).unwrap();
    let total_read = bytes_read.load(Ordering::SeqCst);

    // Payload alone is 64 * 4 KiB = 256 KiB; tree + aggregates are only a few KiB.
    assert!(
        total_read < 16 * 1024 && tree_only.len() < 16 * 1024,
        "read {total_read} bytes (tree_only {} vs full {})",
        tree_only.len(),
        full.len()
    );

    let loaded = Index2D::from_bytes(&tree_only).unwrap();
    assert_eq!(loaded.num_items(), index.num_items());
    assert_eq!(
        loaded.search(Box2D::new(10.0, 10.0, 15.0, 15.0)),
        index.search(Box2D::new(10.0, 10.0, 15.0, 15.0))
    );
    assert_eq!(loaded.aggregates().is_some(), index.aggregates().is_some());
    assert_eq!(
        loaded.aggregate(Box2D::new(0.0, 0.0, 100.0, 100.0)),
        index.aggregate(Box2D::new(0.0, 0.0, 100.0, 100.0))
    );

    let (dir, _) = packed_spatial_index::StreamIndex2D::open(SliceReader::new(full))
        .unwrap()
        .into_directory();
    assert_eq!(dir.extent_2d(), index.extent());
    assert_eq!(dir.extent_3d(), None);
}

#[cfg(feature = "async")]
#[test]
fn read_tree_container_async_matches_sync() {
    use packed_spatial_index::{AsyncRangeReader, read_tree_container_async};

    struct AsyncSlice(Vec<u8>, Arc<AtomicU64>);
    impl AsyncRangeReader for AsyncSlice {
        async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
            self.1.fetch_add(buf.len() as u64, Ordering::SeqCst);
            SliceReader::new(&self.0).read_exact_at(offset, buf)
        }
        fn len(&self) -> Option<u64> {
            Some(self.0.len() as u64)
        }
    }

    let mut builder = Index2DBuilder::new(32).node_size(4);
    let mut weights = Vec::new();
    let mut payloads = Vec::new();
    for i in 0..32u32 {
        let x = f64::from(i);
        builder.add(Box2D::new(x, x, x + 1.0, x + 1.0));
        weights.push(f64::from(i + 1));
        payloads.push(vec![0xCD; 4096]);
    }
    let index = builder.aggregate_scalar(&weights).finish().unwrap();
    let full = index
        .to_bytes_with_payloads(&payloads.iter().map(Vec::as_slice).collect::<Vec<_>>())
        .unwrap();

    let sync_bytes = read_tree_container(&SliceReader::new(&full)).unwrap();
    let bytes_read = Arc::new(AtomicU64::new(0));
    let async_bytes = pollster::block_on(read_tree_container_async(&AsyncSlice(
        full,
        Arc::clone(&bytes_read),
    )))
    .unwrap();
    assert_eq!(async_bytes, sync_bytes);
    assert!(bytes_read.load(Ordering::SeqCst) < 16 * 1024);
}
