#![cfg(feature = "stream")]

use std::io;

use packed_spatial_index::{
    Box2D, Index2DBuilder, LoadError, RangeReader, StreamError, StreamIndex2D, StreamLimits,
};

/// A small valid header and offset table backed by a virtual zero-filled body.
struct SparseReader {
    head: Vec<u8>,
    len: u64,
    blobs_start: u64,
    short_body: bool,
}

impl RangeReader for SparseReader {
    fn len(&self) -> Option<u64> {
        Some(self.len)
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        if offset + buf.len() as u64 > self.len || (self.short_body && offset == self.blobs_start) {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        buf.fill(0);
        if let Some(src) = usize::try_from(offset)
            .ok()
            .and_then(|at| self.head.get(at..))
        {
            let count = src.len().min(buf.len());
            buf[..count].copy_from_slice(&src[..count]);
        }
        Ok(())
    }
}

#[cfg(feature = "async")]
impl packed_spatial_index::AsyncRangeReader for SparseReader {
    fn len(&self) -> Option<u64> {
        RangeReader::len(self)
    }

    async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        RangeReader::read_exact_at(self, offset, buf)
    }
}

const QUERY: Box2D = Box2D::new(0., 0., 1., 1.);

fn sparse(extra: u64, short_body: bool) -> SparseReader {
    let mut builder = Index2DBuilder::new(1);
    builder.add(QUERY);
    let mut head = builder
        .finish()
        .unwrap()
        .serialize()
        .payloads(&[vec![0; 8]])
        .to_bytes()
        .unwrap();

    // Replace the inferred fixed-width PYLD with a variable-width chunk:
    // 8-byte descriptor, two 8-byte offsets, then the virtual body.
    let (entry, chunk) = payload_entry(&head);
    let len = chunk + 32 + extra;
    head[entry + 16..entry + 24].copy_from_slice(&(32 + extra).to_le_bytes());
    head.truncate(chunk as usize);
    head.extend_from_slice(&8u64.to_le_bytes());
    head.extend_from_slice(&0u64.to_le_bytes());
    head.extend_from_slice(&(8 + extra).to_le_bytes());
    SparseReader {
        head,
        len,
        blobs_start: chunk + 24,
        short_body,
    }
}

fn payload_entry(head: &[u8]) -> (usize, u64) {
    let entries = u32::from_le_bytes(head[16..20].try_into().unwrap()) as usize;
    let entry = (32..32 + entries * 24)
        .step_by(24)
        .find(|&pos| &head[pos..pos + 4] == b"PYLD")
        .unwrap();
    let chunk = u64::from_le_bytes(head[entry + 8..entry + 16].try_into().unwrap());
    (entry, chunk)
}

#[cfg(target_pointer_width = "32")]
#[test]
fn sparse_coalesced_prefix_span() {
    let mut builder = Index2DBuilder::new(3);
    builder.add(Box2D::new(0., 0., 0.25, 0.25));
    builder.add(Box2D::new(1., 5., 1.25, 5.25));
    builder.add(Box2D::new(2., 0., 2.25, 0.25));
    let payloads = [vec![0; 8], vec![0; 16], vec![0; 8]];
    let mut head = builder
        .finish()
        .unwrap()
        .serialize()
        .payloads(&payloads)
        .to_bytes()
        .unwrap();
    let query = Box2D::new(-1., -1., 3., 0.5);
    let original = StreamIndex2D::open(packed_spatial_index::SliceReader::new(&head)).unwrap();
    let mut ranks = Vec::new();
    original
        .search_payload_prefixes_each(query, 8, |p| ranks.push(p.leaf_rank))
        .unwrap();
    assert_eq!(ranks, [0, 2]);

    let (entry, chunk) = payload_entry(&head);
    let desc_len =
        u32::from_le_bytes(head[chunk as usize..chunk as usize + 4].try_into().unwrap()) as u64;
    let gap = 1u64 << 32;
    // Keep both selected records at 8 bytes while extending the skipped body.
    for (i, offset) in [0u64, 8, 24 + gap, 32 + gap].into_iter().enumerate() {
        let pos = (chunk + desc_len) as usize + i * 8;
        head[pos..pos + 8].copy_from_slice(&offset.to_le_bytes());
    }
    let chunk_len = desc_len + 32 + 32 + gap;
    head[entry + 16..entry + 24].copy_from_slice(&chunk_len.to_le_bytes());
    let blobs_start = chunk + desc_len + 32;
    head.truncate(blobs_start as usize);
    let reader = SparseReader {
        head,
        len: chunk + chunk_len,
        blobs_start,
        short_body: true,
    };
    let mut limits = limits();
    limits.coalesce_gap_bytes = Some(gap + 16);
    limits.prefix_coalesce_gap_bytes = Some(gap + 16);
    let index = StreamIndex2D::open_with_limits(reader, limits).unwrap();
    let result = index.search_payload_prefixes_each(query, 8, |_| panic!("unexpected prefix"));
    assert!(matches!(
        result,
        Err(StreamError::Format(LoadError::IntegerOverflow))
    ));
}

fn limits() -> StreamLimits {
    let mut limits = StreamLimits::default();
    limits.open_head_bytes = Some(0);
    limits
}

fn check(
    extra: u64,
    short_body: bool,
    result: Result<(), StreamError>,
    seen: Option<(usize, usize)>,
) {
    if let Ok(len) = usize::try_from(8 + extra) {
        if short_body {
            assert!(
                matches!(result, Err(StreamError::Io(e)) if e.kind() == io::ErrorKind::UnexpectedEof)
            );
            assert_eq!(seen, None);
        } else {
            result.unwrap();
            assert_eq!(seen, Some((len, len.min(24))));
        }
    } else {
        assert!(matches!(
            result,
            Err(StreamError::Format(LoadError::IntegerOverflow))
        ));
        assert_eq!(seen, None);
    }
}

#[test]
fn sparse_prefix_length_sync() {
    for extra in [0, u64::from(u32::MAX) - 8, 1 << 32] {
        for short_body in [false, true] {
            let index =
                StreamIndex2D::open_with_limits(sparse(extra, short_body), limits()).unwrap();
            let mut seen = None;
            let result = index.search_payload_prefixes_each(QUERY, 24, |p| {
                seen = Some((p.payload_len, p.prefix.len()));
            });
            check(extra, short_body, result, seen);
        }
    }
}

#[cfg(feature = "async")]
#[test]
fn sparse_prefix_length_async() {
    pollster::block_on(async {
        for extra in [0, u64::from(u32::MAX) - 8, 1 << 32] {
            for short_body in [false, true] {
                let index =
                    StreamIndex2D::open_with_limits_async(sparse(extra, short_body), limits())
                        .await
                        .unwrap();
                let mut seen = None;
                let result = index
                    .visit_payload_prefixes_async(QUERY, 24, |p| {
                        seen = Some((p.payload_len, p.prefix.len()));
                    })
                    .await;
                check(extra, short_body, result, seen);
            }
        }
    });
}

// The single leaf is cached at open. The query reads two 8-byte offsets
// and an 8-byte prefix.
const SMALL_PREFIX_READ_BYTES: u64 = 24;
const SMALL_PREFIX_CASES: [(u64, bool); 4] = [
    (0, false),
    (SMALL_PREFIX_READ_BYTES - 1, false),
    (SMALL_PREFIX_READ_BYTES, false),
    (SMALL_PREFIX_READ_BYTES, true),
];

#[test]
fn small_prefix_sync_read_budget_and_short_read() {
    for (limit, short_body) in SMALL_PREFIX_CASES {
        let mut limits = limits();
        limits.max_read_bytes = Some(limit);
        let index = StreamIndex2D::open_with_limits(sparse(0, short_body), limits).unwrap();
        let mut seen = None;
        let result = index.search_payload_prefixes_each(QUERY, 8, |p| {
            seen = Some((p.payload_len, p.prefix.len()));
        });
        check_small_prefix_budget(limit, short_body, result, seen);
    }
}

#[cfg(feature = "async")]
#[test]
fn small_prefix_async_read_budget_and_short_read() {
    pollster::block_on(async {
        for (limit, short_body) in SMALL_PREFIX_CASES {
            let mut limits = limits();
            limits.max_read_bytes = Some(limit);
            let index = StreamIndex2D::open_with_limits_async(sparse(0, short_body), limits)
                .await
                .unwrap();
            let mut seen = None;
            let result = index
                .visit_payload_prefixes_async(QUERY, 8, |p| {
                    seen = Some((p.payload_len, p.prefix.len()));
                })
                .await;
            check_small_prefix_budget(limit, short_body, result, seen);
        }
    });
}

fn check_small_prefix_budget(
    limit: u64,
    short_body: bool,
    result: Result<(), StreamError>,
    seen: Option<(usize, usize)>,
) {
    if limit < SMALL_PREFIX_READ_BYTES {
        assert!(
            matches!(result, Err(StreamError::LimitExceeded)),
            "limit {limit}: {result:?}"
        );
        assert_eq!(seen, None);
    } else {
        check(0, short_body, result, seen);
    }
}
