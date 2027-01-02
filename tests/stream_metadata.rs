//! `read_metadata_from` against `read_metadata` on the same bytes.
#![cfg(feature = "stream")]

use std::cell::RefCell;
use std::io;

use packed_spatial_index::{
    Box2D, Box3D, FileMetadata, Index2DBuilder, Index3DBuilder, LoadError, RangeReader,
    SliceReader, StreamError, StreamLimits, read_metadata, read_metadata_from,
};

const HEAD: u64 = 16 * 1024;
const ITEMS: usize = 1000;

/// Records every range it serves; optionally hides its length.
struct Recorder<'a> {
    bytes: &'a [u8],
    known_len: bool,
    reads: RefCell<Vec<(u64, usize)>>,
}

impl<'a> Recorder<'a> {
    fn new(bytes: &'a [u8], known_len: bool) -> Self {
        Self {
            bytes,
            known_len,
            reads: RefCell::default(),
        }
    }

    fn serve(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.reads.borrow_mut().push((offset, buf.len()));
        SliceReader::new(self.bytes).read_exact_at(offset, buf)
    }

    fn reported_len(&self) -> Option<u64> {
        self.known_len.then_some(self.bytes.len() as u64)
    }
}

impl RangeReader for Recorder<'_> {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.serve(offset, buf)
    }
    fn len(&self) -> Option<u64> {
        self.reported_len()
    }
}

#[cfg(feature = "async")]
impl packed_spatial_index::AsyncRangeReader for Recorder<'_> {
    async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.serve(offset, buf)
    }
    fn len(&self) -> Option<u64> {
        self.reported_len()
    }
}

type Reads = Vec<(u64, usize)>;

/// Run the sync reader, and check that the async one returns the same result
/// from the same reads.
fn read(
    bytes: &[u8],
    known_len: bool,
    limits: StreamLimits,
) -> (Result<FileMetadata, StreamError>, Reads) {
    let reader = Recorder::new(bytes, known_len);
    let result = read_metadata_from(&reader, limits);
    let reads = reader.reads.into_inner();
    #[cfg(feature = "async")]
    {
        let reader = Recorder::new(bytes, known_len);
        let other = pollster::block_on(packed_spatial_index::read_metadata_from_async(
            &reader, limits,
        ));
        assert_eq!(format!("{other:?}"), format!("{result:?}"));
        assert_eq!(reader.reads.into_inner(), reads);
    }
    (result, reads)
}

/// Every precision of 2D and 3D, each without a payload and with one.
fn files(n: usize, crs: Option<&str>) -> Vec<(String, Vec<u8>)> {
    let blobs: Vec<Vec<u8>> = (0..n).map(|i| vec![7u8; 30 + i % 5]).collect();
    let mut files = Vec::new();
    macro_rules! push {
        ($name:literal, $index:expr) => {{
            let index = $index;
            for payload in [false, true] {
                let mut ser = index.serialize();
                if let Some(crs) = crs {
                    ser = ser
                        .crs(crs)
                        .content_type("application/geo+json")
                        .attribution("© Example");
                }
                if payload {
                    ser = ser.payloads(&blobs);
                }
                files.push((
                    format!("{} payload={payload}", $name),
                    ser.to_bytes().unwrap(),
                ));
            }
        }};
    }
    let b2 = || {
        let mut b = Index2DBuilder::new(n);
        for i in 0..n {
            let v = i as f64;
            b.add(Box2D::new(v, v, v + 1.0, v + 1.0));
        }
        b
    };
    let b3 = || {
        let mut b = Index3DBuilder::new(n);
        for i in 0..n {
            let v = i as f64;
            b.add(Box3D::new(v, v, v, v + 1.0, v + 1.0, v + 1.0));
        }
        b
    };
    push!("2d f64", b2().finish().unwrap());
    push!("3d f64", b3().finish().unwrap());
    #[cfg(feature = "f32-storage")]
    {
        push!("2d f32", b2().finish_f32().unwrap());
        push!("3d f32", b3().finish_f32().unwrap());
    }
    files
}

/// Directory entry position and `(offset, len)` of the chunk tagged `tag`.
fn chunk(bytes: &[u8], tag: &[u8; 4]) -> (usize, u64, u64) {
    let count = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let at = (0..count)
        .map(|i| 32 + i * 24)
        .find(|&at| &bytes[at..at + 4] == tag)
        .unwrap();
    let word = |p: usize| u64::from_le_bytes(bytes[p..p + 8].try_into().unwrap());
    (at, word(at + 8), word(at + 16))
}

fn limits(set: impl FnOnce(&mut StreamLimits)) -> StreamLimits {
    let mut limits = StreamLimits::default();
    set(&mut limits);
    limits
}

#[test]
fn matches_read_metadata_on_every_variant() {
    for n in [0, 1, ITEMS] {
        for crs in [None, Some("EPSG:4326")] {
            for (name, bytes) in files(n, crs) {
                let want = read_metadata(&bytes).unwrap();
                assert_eq!(want.crs.as_deref(), crs, "{name}");
                for known_len in [true, false] {
                    for head in [None, Some(0), Some(40), Some(u64::from(u16::MAX))] {
                        let (got, _) =
                            read(&bytes, known_len, limits(|l| l.open_head_bytes = head));
                        assert_eq!(got.unwrap(), want, "{name} n={n} head={head:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn reads_only_the_head_and_the_meta_chunk() {
    for (name, bytes) in files(ITEMS, Some("EPSG:4326")) {
        let (_, offset, len) = chunk(&bytes, b"META");
        assert!(offset > HEAD, "{name}: META must lie past the head");
        let meta = (offset, len as usize);
        for known_len in [true, false] {
            let (_, reads) = read(&bytes, known_len, StreamLimits::default());
            assert_eq!(reads, [(0, HEAD as usize), meta], "{name}");

            // Without the speculative head: superblock, directory, META.
            let dir_len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize * 24;
            let (_, reads) = read(&bytes, known_len, limits(|l| l.open_head_bytes = Some(0)));
            assert_eq!(reads, [(0, 32), (32, dir_len), meta], "{name}");

            // A head that ends inside META leaves only the rest to read.
            let cut = offset + 3;
            let (_, reads) = read(&bytes, known_len, limits(|l| l.open_head_bytes = Some(cut)));
            assert_eq!(
                reads,
                [(0, cut as usize), (cut, len as usize - 3)],
                "{name}"
            );
        }
    }
}

#[test]
fn one_read_when_there_is_no_meta_or_the_head_holds_it() {
    for (name, bytes) in files(ITEMS, None) {
        let (got, reads) = read(&bytes, true, StreamLimits::default());
        assert_eq!(got.unwrap(), FileMetadata::default(), "{name}");
        assert_eq!(reads, [(0, HEAD as usize)], "{name}");
    }
    for (name, bytes) in files(3, Some("EPSG:4326")) {
        let (_, reads) = read(&bytes, true, StreamLimits::default());
        assert_eq!(reads, [(0, bytes.len())], "{name}");
    }
}

#[test]
fn limits_cover_the_whole_call() {
    let (_, bytes) = files(ITEMS, Some("EPSG:4326")).swap_remove(1);
    let (_, _, len) = chunk(&bytes, b"META");
    let total = HEAD + len;
    let exact = limits(|l| {
        l.max_reads = Some(2);
        l.max_read_bytes = Some(total);
    });
    assert!(read(&bytes, true, exact).0.is_ok());

    let one_read = limits(|l| l.max_reads = Some(1));
    let short = limits(|l| l.max_read_bytes = Some(total - 1));
    for limits in [one_read, short] {
        let (got, reads) = read(&bytes, true, limits);
        assert!(matches!(got, Err(StreamError::LimitExceeded)));
        assert_eq!(reads.len(), 1, "the excess read must not be issued");
    }

    // The head counts too.
    let (got, reads) = read(&bytes, true, limits(|l| l.max_read_bytes = Some(HEAD - 1)));
    assert!(matches!(got, Err(StreamError::LimitExceeded)));
    assert!(reads.is_empty());
}

#[cfg(feature = "async")]
#[test]
fn async_batch_limit_applies_to_each_read() {
    use packed_spatial_index::read_metadata_from_async;

    let crs = "x".repeat(1000);
    let (_, bytes) = files(ITEMS, Some(&crs)).swap_remove(1);
    let (_, _, len) = chunk(&bytes, b"META");
    let run = |max: usize| {
        let reader = Recorder::new(&bytes, true);
        let limits = limits(|l| {
            l.open_head_bytes = Some(0);
            l.max_batch_bytes = Some(max);
        });
        pollster::block_on(read_metadata_from_async(&reader, limits))
    };
    assert_eq!(run(len as usize).unwrap(), read_metadata(&bytes).unwrap());
    assert!(matches!(
        run(len as usize - 1),
        Err(StreamError::LimitExceeded)
    ));
}

#[test]
fn a_damaged_file_gives_the_same_error_as_read_metadata() {
    let (_, good) = files(ITEMS, Some("EPSG:4326")).swap_remove(1);
    let (entry, offset, len) = chunk(&good, b"META");
    let offset = offset as usize;
    let patch = |at: usize, with: &[u8]| {
        let mut bytes = good.clone();
        bytes[at..at + with.len()].copy_from_slice(with);
        bytes
    };
    let mut trailing = good.clone();
    trailing.extend_from_slice(&[0; 16]);
    let cases = [
        ("magic", patch(0, b"X")),
        ("version", patch(8, &99u64.to_le_bytes())),
        ("field length", patch(offset + 2, &u32::MAX.to_le_bytes())),
        ("utf-8", patch(offset + 6, &[0xFF])),
        (
            "chunk cut short",
            patch(entry + 16, &(len - 1).to_le_bytes()),
        ),
        (
            "chunk past the end",
            patch(entry + 16, &(1u64 << 40).to_le_bytes()),
        ),
        ("chunk overflow", patch(entry + 16, &u64::MAX.to_le_bytes())),
        (
            "chunk in the directory",
            patch(entry + 8, &8u64.to_le_bytes()),
        ),
        ("critical META", patch(entry + 4, &1u32.to_le_bytes())),
        ("trailing bytes", trailing),
    ];
    for (name, bytes) in cases {
        let want = read_metadata(&bytes).expect_err(name);
        match read(&bytes, true, StreamLimits::default()).0 {
            Err(StreamError::Format(got)) => assert_eq!(got, want, "{name}"),
            other => panic!("{name}: {other:?}"),
        }
    }
}

#[test]
fn an_unbounded_declared_length_is_refused_before_reading() {
    let (_, mut bytes) = files(ITEMS, Some("EPSG:4326")).swap_remove(1);
    let (entry, _, _) = chunk(&bytes, b"META");
    bytes[entry + 16..entry + 24].copy_from_slice(&(1u64 << 40).to_le_bytes());
    let (got, reads) = read(&bytes, false, StreamLimits::default());
    assert!(matches!(got, Err(StreamError::LimitExceeded)));
    assert_eq!(reads.len(), 1);

    // A real chunk that large is readable once the caller allows it.
    let crs = "x".repeat(1024 * 1024);
    let (_, bytes) = files(3, Some(&crs)).swap_remove(0);
    let (got, _) = read(&bytes, false, StreamLimits::default());
    assert!(matches!(got, Err(StreamError::LimitExceeded)));
    let (got, _) = read(&bytes, false, limits(|l| l.max_read_bytes = Some(2 << 20)));
    assert_eq!(got.unwrap().crs.as_deref(), Some(crs.as_str()));
    assert!(read(&bytes, true, StreamLimits::default()).0.is_ok());
}

#[test]
fn a_source_shorter_than_the_superblock_is_an_error() {
    for known_len in [true, false] {
        let (got, _) = read(b"PSINDEX\0", known_len, StreamLimits::default());
        assert!(matches!(
            got,
            Err(StreamError::Io(_) | StreamError::Format(LoadError::Truncated))
        ));
    }
}
