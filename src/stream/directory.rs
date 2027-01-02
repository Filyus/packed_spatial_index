use std::sync::Arc;

use crate::geometry::{Box2D, Box3D};
use crate::persistence::{
    CHUNK_ENTRY_LEN, CHUNK_FLAG_CRITICAL, FORMAT_VERSION, LoadError, SUPERBLOCK_LEN, TAG_AGGR,
    TAG_PFIX, TAG_PYLD, TAG_TREE, plan_container, read_u32_at, read_u64_at,
};

use super::core::{align8_u64, checked_directory_span};
use super::payload::{PayloadSection, PrefixSection};
use super::{
    RangeReader, StreamCore, StreamError, StreamLimits, parse_box2d, parse_box2d_f32, parse_box3d,
    parse_box3d_f32,
};

/// The reader-independent half of a [`StreamCore`]: validated header counts,
/// section offsets, parsed level bounds, and the cached upper-level directory.
///
/// Splitting this out lets a caller open an index once (paying the directory
/// reads) and then run many queries, each with a *fresh* reader, without
/// re-reading the directory. In a serverless setting (one R2/HTTP reader per
/// request) this removes the directory round-trips — the dominant per-query
/// latency — from every request after the first. Cloning is a cheap in-memory
/// copy of the cached directory bytes; no I/O.
#[derive(Clone)]
pub(crate) struct StreamCoreParts {
    pub(crate) node_size: usize,
    pub(crate) num_items: usize,
    pub(crate) num_nodes: usize,
    pub(crate) level_count: usize,
    pub(crate) level_bounds: Vec<usize>,
    pub(crate) record: usize,
    pub(crate) box_stride: usize,
    pub(crate) interleaved: bool,
    pub(crate) box0: u64,
    pub(crate) idx0: u64,
    pub(crate) dir_node_start: usize,
    pub(crate) data_end: u64,
    pub(crate) dir_boxes: Arc<[u8]>,
    pub(crate) dir_indices: Arc<[u8]>,
    pub(crate) payload: Option<PayloadSection>,
    pub(crate) prefix: Option<PrefixSection>,
}

/// Choose the first node position to cache in the directory: walk levels from
/// the top down while their combined node count stays within `budget`. Always
/// includes the top level; never the leaves unless the whole tree fits.
pub(super) fn directory_start(level_bounds: &[usize], level_count: usize, budget: usize) -> usize {
    // Node count of level `l` = level_bounds[l] - level_bounds[l-1] (or - 0).
    let width = |level: usize| -> usize {
        let end = level_bounds[level];
        let start = if level == 0 {
            0
        } else {
            level_bounds[level - 1]
        };
        end - start
    };

    let mut first_level = level_count - 1;
    let mut cached_nodes = width(first_level);
    while first_level > 0 {
        let next = first_level - 1;
        let next_width = width(next);
        if cached_nodes + next_width > budget {
            break;
        }
        cached_nodes += next_width;
        first_level = next;
    }

    if first_level == 0 {
        0
    } else {
        level_bounds[first_level - 1]
    }
}

/// A reusable, reader-independent streaming directory.
///
/// Split one off any opened stream index with `into_directory`, then rebuild a
/// fresh index from it with `from_directory` and a new reader — no I/O, so the
/// directory round-trips are paid once, not per query. The typical use is a
/// serverless handler that opens the index once, caches the directory, and
/// serves each request with a per-request reader (R2 / HTTP range), eliminating
/// the directory reads that otherwise dominate per-query latency.
///
/// A directory carries its dimension and precision, so reattaching it to a
/// mismatched index type (e.g. a 2D directory to [`StreamIndex3D`](super::StreamIndex3D))
/// returns [`StreamError::Format`] rather than misreading.
#[derive(Clone)]
pub struct StreamDirectory {
    pub(crate) parts: StreamCoreParts,
}

impl StreamDirectory {
    /// Number of indexed items.
    pub fn num_items(&self) -> usize {
        self.parts.num_items
    }

    /// Whether the index has no items.
    pub fn is_empty(&self) -> bool {
        self.parts.num_items == 0
    }

    /// Packed node size of the index.
    pub fn node_size(&self) -> usize {
        self.parts.node_size
    }

    /// Whether the index carries a payload section.
    pub fn has_payload(&self) -> bool {
        self.parts.payload.is_some()
    }

    /// Cached root bounding box for a 2D directory (`f64` or `f32`), or `None`
    /// if the index is empty or 3D. Performs no I/O.
    pub fn extent_2d(&self) -> Option<Box2D> {
        if self.parts.num_items == 0 {
            return None;
        }
        let root = self.parts.num_nodes - 1;
        let offset = root.checked_sub(self.parts.dir_node_start)?;
        let start = offset.checked_mul(self.parts.box_stride)?;
        let bytes = self.parts.dir_boxes.get(start..start + self.parts.record)?;
        match self.parts.record {
            32 => Some(parse_box2d(bytes)),
            16 => Some(parse_box2d_f32(bytes)),
            _ => None,
        }
    }

    /// Cached root bounding box for a 3D directory (`f64` or `f32`), or `None`
    /// if the index is empty or 2D. Performs no I/O.
    pub fn extent_3d(&self) -> Option<Box3D> {
        if self.parts.num_items == 0 {
            return None;
        }
        let root = self.parts.num_nodes - 1;
        let offset = root.checked_sub(self.parts.dir_node_start)?;
        let start = offset.checked_mul(self.parts.box_stride)?;
        let bytes = self.parts.dir_boxes.get(start..start + self.parts.record)?;
        match self.parts.record {
            48 => Some(parse_box3d(bytes)),
            24 => Some(parse_box3d_f32(bytes)),
            _ => None,
        }
    }

    pub(crate) fn reattach<R>(
        &self,
        reader: R,
        limits: StreamLimits,
        expected_record: usize,
    ) -> Result<StreamCore<R>, StreamError> {
        if self.parts.record != expected_record {
            return Err(StreamError::Format(LoadError::UnsupportedVersion));
        }
        Ok(StreamCore::from_parts(self.parts.clone(), reader, limits))
    }
}

pub(super) struct TreeContainerPlan {
    pub(super) tree_off: u64,
    pub(super) tree_len: usize,
    pub(super) tree_out: usize,
    pub(super) aggr: Option<(u64, usize, usize, bool)>,
    pub(super) total_len: usize,
}

pub(super) fn parse_superblock_dir_span(
    head: &[u8; SUPERBLOCK_LEN],
    file_len: Option<u64>,
) -> Result<(usize, u64), StreamError> {
    if &head[..8] != b"PSINDEX\0" {
        return Err(StreamError::Format(LoadError::BadMagic));
    }
    if u64::from_le_bytes(head[8..16].try_into().unwrap()) != FORMAT_VERSION {
        return Err(StreamError::Format(LoadError::UnsupportedVersion));
    }
    let chunk_count = read_u32_at(head, 16)? as usize;
    Ok(checked_directory_span(chunk_count, file_len)?)
}

/// One chunk directory entry whose byte range has been checked.
pub(super) struct ChunkEntry {
    pub(super) tag: [u8; 4],
    pub(super) critical: bool,
    pub(super) offset: u64,
    pub(super) len: u64,
}

/// Check every directory entry's byte range and hand it to `visit`, then
/// reject a file longer than its last chunk plus the alignment pad.
pub(super) fn walk_chunks(
    dir: &[u8],
    dir_end: u64,
    file_len: Option<u64>,
    mut visit: impl FnMut(ChunkEntry) -> Result<(), LoadError>,
) -> Result<(), LoadError> {
    let mut max_end = dir_end;
    for entry in dir.as_chunks::<CHUNK_ENTRY_LEN>().0 {
        let mut tag = [0u8; 4];
        tag.copy_from_slice(&entry[..4]);
        let flags = read_u32_at(entry, 4)?;
        let offset = read_u64_at(entry, 8)?;
        let len = read_u64_at(entry, 16)?;
        let end = offset.checked_add(len).ok_or(LoadError::IntegerOverflow)?;
        if offset < dir_end || file_len.is_some_and(|fl| end > fl) {
            return Err(LoadError::InvalidTree);
        }
        max_end = max_end.max(end);
        visit(ChunkEntry {
            tag,
            critical: flags & CHUNK_FLAG_CRITICAL != 0,
            offset,
            len,
        })?;
    }

    let aligned_end = align8_u64(max_end)?;
    if let Some(fl) = file_len
        && fl > aligned_end
    {
        return Err(LoadError::LengthMismatch {
            expected: max_end as usize,
            actual: fl as usize,
        });
    }
    Ok(())
}

pub(super) fn parse_tree_container_plan(
    dir: &[u8],
    dir_end: u64,
    file_len: Option<u64>,
) -> Result<TreeContainerPlan, StreamError> {
    let mut tree: Option<(u64, u64)> = None;
    let mut aggr: Option<(u64, u64, bool)> = None;
    walk_chunks(dir, dir_end, file_len, |chunk| {
        let ChunkEntry {
            tag,
            critical,
            offset,
            len,
        } = chunk;
        if tag == TAG_TREE && tree.is_none() {
            tree = Some((offset, len));
        } else if tag == TAG_AGGR && aggr.is_none() {
            aggr = Some((offset, len, critical));
        } else if critical && tag != TAG_TREE && tag != TAG_PYLD && tag != TAG_PFIX {
            return Err(LoadError::UnsupportedVersion);
        }
        Ok(())
    })?;

    let (tree_off, tree_len_u64) = tree.ok_or(LoadError::InvalidTree)?;
    let tree_len = usize::try_from(tree_len_u64).map_err(|_| LoadError::IntegerOverflow)?;
    if let Some((aggr_off, aggr_len_u64, aggr_critical)) = aggr {
        let aggr_len = usize::try_from(aggr_len_u64).map_err(|_| LoadError::IntegerOverflow)?;
        let (total_len, offsets) = plan_container(&[tree_len, aggr_len])?;
        Ok(TreeContainerPlan {
            tree_off,
            tree_len,
            tree_out: offsets[0],
            aggr: Some((aggr_off, aggr_len, offsets[1], aggr_critical)),
            total_len,
        })
    } else {
        let (total_len, offsets) = plan_container(&[tree_len])?;
        Ok(TreeContainerPlan {
            tree_off,
            tree_len,
            tree_out: offsets[0],
            aggr: None,
            total_len,
        })
    }
}

pub(super) fn write_tree_container_header(out: &mut [u8], plan: &TreeContainerPlan) {
    let chunk_count_out: u32 = if plan.aggr.is_some() { 2 } else { 1 };
    out[0..8].copy_from_slice(b"PSINDEX\0");
    out[8..16].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    out[16..20].copy_from_slice(&chunk_count_out.to_le_bytes());
    let write_entry =
        |buf: &mut [u8], idx: usize, tag: &[u8; 4], critical: bool, off: usize, len: usize| {
            let base = SUPERBLOCK_LEN + idx * CHUNK_ENTRY_LEN;
            buf[base..base + 4].copy_from_slice(tag);
            let flags: u32 = if critical { CHUNK_FLAG_CRITICAL } else { 0 };
            buf[base + 4..base + 8].copy_from_slice(&flags.to_le_bytes());
            buf[base + 8..base + 16].copy_from_slice(&(off as u64).to_le_bytes());
            buf[base + 16..base + 24].copy_from_slice(&(len as u64).to_le_bytes());
        };
    write_entry(out, 0, &TAG_TREE, true, plan.tree_out, plan.tree_len);
    if let Some((_, aggr_len, aggr_out, aggr_critical)) = plan.aggr {
        write_entry(out, 1, &TAG_AGGR, aggr_critical, aggr_out, aggr_len);
    }
}

/// Read only the `TREE` chunk (and optional `AGGR` chunk) from `reader` into a
/// standalone PSINDEX container buffer, skipping all payload, prefix, and
/// metadata chunks.
///
/// The returned bytes load straight into [`Index2D::from_bytes`](crate::Index2D::from_bytes)
/// or [`Index3D::from_bytes`](crate::Index3D::from_bytes) without bringing a
/// large payload section into memory. Unknown critical chunks are rejected.
pub fn read_tree_container<R: RangeReader>(reader: &R) -> Result<Vec<u8>, StreamError> {
    let file_len = reader.len();
    let mut head = [0u8; SUPERBLOCK_LEN];
    reader.read_exact_at(0, &mut head)?;
    let (dir_len, dir_end) = parse_superblock_dir_span(&head, file_len)?;
    let mut dir = vec![0u8; dir_len];
    reader.read_exact_at(SUPERBLOCK_LEN as u64, &mut dir)?;

    let plan = parse_tree_container_plan(&dir, dir_end, file_len)?;
    let mut out = vec![0u8; plan.total_len];
    write_tree_container_header(&mut out, &plan);
    reader.read_exact_at(
        plan.tree_off,
        &mut out[plan.tree_out..plan.tree_out + plan.tree_len],
    )?;
    if let Some((aggr_off, aggr_len, aggr_out, _)) = plan.aggr {
        reader.read_exact_at(aggr_off, &mut out[aggr_out..aggr_out + aggr_len])?;
    }
    Ok(out)
}
