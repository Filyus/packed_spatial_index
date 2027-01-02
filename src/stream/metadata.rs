//! Read the `META` chunk through a range reader, without the tree or payload.
//!
//! Sans-IO like [`open`](super::open): [`plan_metadata`] validates what has
//! been fetched and says which ranges it still needs. The sync driver is here,
//! the async one in `async_io.rs`.

use std::io;

use crate::persistence::{FileMetadata, LoadError, SUPERBLOCK_LEN, TAG_META, TAG_TREE, parse_meta};

use super::directory::{parse_superblock_dir_span, walk_chunks};
use super::limits::Budget;
use super::open::{OpenBytes, Wants, head_len};
use super::{RangeReader, StreamError, StreamLimits};

/// Largest `META` chunk read when nothing bounds its declared length: the
/// reader does not know the source's length and the caller set no
/// [`StreamLimits::max_read_bytes`]. Keeps a corrupt directory entry from
/// turning into a huge allocation.
const MAX_META_BYTES_UNBOUNDED: u64 = 1024 * 1024;

pub(super) enum MetadataStep {
    /// Fetch these `(offset, len)` ranges, insert them and plan again.
    Read(Vec<(u64, usize)>),
    Ready(FileMetadata),
}

/// Validate as much of the container as the fetched `bytes` allow, with the
/// same checks as [`read_metadata`](crate::read_metadata).
pub(super) fn plan_metadata(
    bytes: &OpenBytes,
    limits: &StreamLimits,
    file_len: Option<u64>,
) -> Result<MetadataStep, StreamError> {
    let mut wants = Wants::new(bytes);
    let Some(head) = wants.get(0, SUPERBLOCK_LEN) else {
        return Ok(MetadataStep::Read(wants.into_reads(0)));
    };
    let head = head.as_slice().try_into().expect("superblock length");
    let (dir_len, dir_end) = parse_superblock_dir_span(head, file_len)?;
    let Some(dir) = wants.get(SUPERBLOCK_LEN as u64, dir_len) else {
        return Ok(MetadataStep::Read(wants.into_reads(0)));
    };

    let mut meta: Option<(u64, u64)> = None;
    walk_chunks(&dir, dir_end, file_len, |chunk| {
        if chunk.critical && chunk.tag != TAG_TREE {
            return Err(LoadError::UnsupportedVersion);
        }
        if chunk.tag == TAG_META && meta.is_none() {
            meta = Some((chunk.offset, chunk.len));
        }
        Ok(())
    })?;
    let Some((offset, len)) = meta else {
        return Ok(MetadataStep::Ready(FileMetadata::default()));
    };

    let bound = match (limits.max_read_bytes, file_len) {
        (Some(max), _) => max,
        // `walk_chunks` already checked the chunk against the file's length.
        (None, Some(_)) => u64::MAX,
        (None, None) => MAX_META_BYTES_UNBOUNDED,
    };
    if len > bound.min(isize::MAX as u64) {
        return Err(StreamError::LimitExceeded);
    }
    let Some(content) = wants.get(offset, len as usize) else {
        return Ok(MetadataStep::Read(wants.into_reads(0)));
    };
    Ok(MetadataStep::Ready(parse_meta(&content)?))
}

/// Read the descriptive metadata (CRS / content type / attribution) of a
/// serialized index through a [`RangeReader`], without loading the file.
///
/// The ranged counterpart of [`read_metadata`](crate::read_metadata): it works
/// on any index (2D or 3D, `f64` or `f32`) and returns the same result,
/// including an empty [`FileMetadata`] when there is no `META` chunk. It makes
/// one read of the file's head ([`StreamLimits::open_head_bytes`], 16 KiB by
/// default) and, unless the head already holds the `META` chunk, one more read
/// of that chunk. A very large chunk directory, or a smaller head, adds a read.
///
/// [`max_reads`](StreamLimits::max_reads) and
/// [`max_read_bytes`](StreamLimits::max_read_bytes) bound the whole call,
/// **including the head**: lower `open_head_bytes` along with a tight byte
/// limit. Exceeding either returns [`StreamError::LimitExceeded`]. So does a
/// `META` chunk over 1 MiB when the reader does not report its length and
/// `max_read_bytes` is unset.
///
/// ```
/// use packed_spatial_index::{
///     Box2D, Index2DBuilder, SliceReader, StreamLimits, read_metadata_from,
/// };
///
/// let mut builder = Index2DBuilder::new(1);
/// builder.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
/// let bytes = builder.finish()?.serialize().crs("EPSG:4326").to_bytes()?;
///
/// let reader = SliceReader::new(bytes); // or a file, or HTTP range requests
/// let metadata = read_metadata_from(&reader, StreamLimits::default())?;
/// assert_eq!(metadata.crs.as_deref(), Some("EPSG:4326"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn read_metadata_from<R: RangeReader>(
    reader: &R,
    limits: StreamLimits,
) -> Result<FileMetadata, StreamError> {
    let file_len = reader.len();
    let mut budget = Budget::new(limits);
    let mut bytes = OpenBytes::default();

    let len = head_len(&limits, file_len);
    budget.charge_read(len)?;
    let mut head = vec![0u8; len];
    match reader.read_exact_at(0, &mut head) {
        Ok(()) => {}
        // A source of unknown length shorter than the head: read the
        // superblock alone and locate the rest from it.
        Err(e)
            if e.kind() == io::ErrorKind::UnexpectedEof
                && file_len.is_none()
                && len > SUPERBLOCK_LEN =>
        {
            head.truncate(SUPERBLOCK_LEN);
            budget.charge_read(SUPERBLOCK_LEN)?;
            reader.read_exact_at(0, &mut head)?;
        }
        Err(e) => return Err(e.into()),
    }
    bytes.insert(0, head);

    loop {
        match plan_metadata(&bytes, &limits, file_len)? {
            MetadataStep::Read(reads) => {
                for (offset, len) in reads {
                    budget.charge_read(len)?;
                    let mut buf = vec![0u8; len];
                    reader.read_exact_at(offset, &mut buf)?;
                    bytes.insert(offset, buf);
                }
            }
            MetadataStep::Ready(metadata) => return Ok(metadata),
        }
    }
}
