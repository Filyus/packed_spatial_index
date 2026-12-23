use crate::aggregates::Aggregates;
use crate::geometry::{Box2D, Box3D};

use super::aggr_chunk::{TAG_AGGR, aggr_chunk_len, write_aggr_chunk};
use super::container::FORMAT_MAGIC;
use super::{
    CHUNK_ENTRY_LEN, MetaFields, PFIX_DESC_LEN, PYLD_DESC_LEN, PYLD_DESC_LEN_FIXED, PayloadError,
    SUPERBLOCK_LEN, TAG_META, TAG_PFIX, TAG_PYLD, TAG_TREE, TREE_DESC_LEN, plan_container,
};

pub(crate) struct ByteWriter<'a> {
    bytes: &'a mut Vec<u8>,
    len: usize,
}

impl<'a> ByteWriter<'a> {
    /// Write into a caller-owned buffer. The buffer is cleared and reserved to at least
    /// `len` bytes; reusing the same buffer across calls amortizes the allocation and
    /// page-fault cost, which dominates serialization of large indexes. Every byte is
    /// written exactly once via `extend_from_slice`, so the buffer is never zero-filled.
    pub(crate) fn new(bytes: &'a mut Vec<u8>, len: usize) -> Self {
        bytes.clear();
        bytes.reserve_exact(len);
        Self { bytes, len }
    }

    pub(crate) fn write_magic(&mut self) {
        self.write_bytes(FORMAT_MAGIC);
    }

    #[inline]
    #[cfg(feature = "f32-storage")]
    pub(crate) fn write_f32(&mut self, value: f32) {
        self.write_bytes(&value.to_le_bytes());
    }

    /// Write 2D box records from f32 structure-of-arrays columns (one `[min_x,
    /// min_y, max_x, max_y]` record per node).
    #[cfg(feature = "f32-storage")]
    pub(crate) fn write_soa_boxes_f32_2d(
        &mut self,
        min_xs: &[f32],
        min_ys: &[f32],
        max_xs: &[f32],
        max_ys: &[f32],
    ) {
        debug_assert_eq!(min_xs.len(), min_ys.len());
        debug_assert_eq!(min_xs.len(), max_xs.len());
        debug_assert_eq!(min_xs.len(), max_ys.len());
        for i in 0..min_xs.len() {
            self.write_f32(min_xs[i]);
            self.write_f32(min_ys[i]);
            self.write_f32(max_xs[i]);
            self.write_f32(max_ys[i]);
        }
    }

    /// Write 3D box records from f32 structure-of-arrays columns (one `[min_x,
    /// min_y, min_z, max_x, max_y, max_z]` record per node).
    #[cfg(feature = "f32-storage")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_soa_boxes_f32_3d(
        &mut self,
        min_xs: &[f32],
        min_ys: &[f32],
        min_zs: &[f32],
        max_xs: &[f32],
        max_ys: &[f32],
        max_zs: &[f32],
    ) {
        debug_assert_eq!(min_xs.len(), min_ys.len());
        debug_assert_eq!(min_xs.len(), min_zs.len());
        debug_assert_eq!(min_xs.len(), max_xs.len());
        debug_assert_eq!(min_xs.len(), max_ys.len());
        debug_assert_eq!(min_xs.len(), max_zs.len());
        for i in 0..min_xs.len() {
            self.write_f32(min_xs[i]);
            self.write_f32(min_ys[i]);
            self.write_f32(min_zs[i]);
            self.write_f32(max_xs[i]);
            self.write_f32(max_ys[i]);
            self.write_f32(max_zs[i]);
        }
    }

    #[inline]
    pub(crate) fn write_u64(&mut self, value: u64) {
        self.write_bytes(&value.to_le_bytes());
    }

    // Only the big-endian box-writing fallback uses this; on little-endian targets
    // the bulk memcpy path makes it dead, so suppress the lint there.
    #[inline]
    #[cfg_attr(target_endian = "little", allow(dead_code))]
    pub(crate) fn write_f64(&mut self, value: f64) {
        self.write_bytes(&value.to_le_bytes());
    }

    /// Write 2D boxes as little-endian box records.
    ///
    /// On little-endian targets the slice is copied in one bulk memcpy. Other targets
    /// fall back to per-field writes.
    #[inline]
    pub(crate) fn write_box2d_slice(&mut self, values: &[Box2D]) {
        #[cfg(target_endian = "little")]
        {
            debug_assert_eq!(
                core::mem::size_of::<Box2D>(),
                4 * core::mem::size_of::<f64>()
            );
            debug_assert_eq!(core::mem::align_of::<Box2D>(), core::mem::align_of::<f64>());
            // SAFETY: `Box2D` is `repr(C)` with exactly four contiguous `f64`
            // fields in the persisted order and no padding; on little-endian targets
            // those native bytes are the little-endian file encoding.
            unsafe { self.write_raw_slice_bytes(values) };
        }
        #[cfg(not(target_endian = "little"))]
        for item in values {
            self.write_f64(item.min_x);
            self.write_f64(item.min_y);
            self.write_f64(item.max_x);
            self.write_f64(item.max_y);
        }
    }

    /// Write 3D boxes as little-endian box records.
    ///
    /// On little-endian targets the slice is copied in one bulk memcpy. Other targets
    /// fall back to per-field writes.
    #[inline]
    pub(crate) fn write_box3d_slice(&mut self, values: &[Box3D]) {
        #[cfg(target_endian = "little")]
        {
            debug_assert_eq!(
                core::mem::size_of::<Box3D>(),
                6 * core::mem::size_of::<f64>()
            );
            debug_assert_eq!(core::mem::align_of::<Box3D>(), core::mem::align_of::<f64>());
            // SAFETY: `Box3D` is `repr(C)` with exactly six contiguous `f64`
            // fields in the persisted order and no padding; on little-endian targets
            // those native bytes are the little-endian file encoding.
            unsafe { self.write_raw_slice_bytes(values) };
        }
        #[cfg(not(target_endian = "little"))]
        for item in values {
            self.write_f64(item.min_x);
            self.write_f64(item.min_y);
            self.write_f64(item.min_z);
            self.write_f64(item.max_x);
            self.write_f64(item.max_y);
            self.write_f64(item.max_z);
        }
    }

    /// Write 2D nodes **interleaved**: each `[min_x, min_y, max_x, max_y]` box
    /// record immediately followed by its `u64` index entry. `entries` and
    /// `indices` have one element per node (same length). Produces the node data
    /// of an interleaved-layout `TREE` chunk, trading the bulk box memcpy for a
    /// layout whose streaming descent spends one fetch per level instead of two
    /// dependent ones.
    #[cfg(feature = "stream")]
    pub(crate) fn write_interleaved_2d(&mut self, entries: &[Box2D], indices: &[usize]) {
        debug_assert_eq!(entries.len(), indices.len());
        for (b, &idx) in entries.iter().zip(indices) {
            self.write_f64(b.min_x);
            self.write_f64(b.min_y);
            self.write_f64(b.max_x);
            self.write_f64(b.max_y);
            self.write_u64(idx as u64);
        }
    }

    /// Write 3D nodes **interleaved**: each `[min_x, min_y, min_z, max_x, max_y,
    /// max_z]` box record immediately followed by its `u64` index entry. See
    /// [`write_interleaved_2d`](Self::write_interleaved_2d).
    #[cfg(feature = "stream")]
    pub(crate) fn write_interleaved_3d(&mut self, entries: &[Box3D], indices: &[usize]) {
        debug_assert_eq!(entries.len(), indices.len());
        for (b, &idx) in entries.iter().zip(indices) {
            self.write_f64(b.min_x);
            self.write_f64(b.min_y);
            self.write_f64(b.min_z);
            self.write_f64(b.max_x);
            self.write_f64(b.max_y);
            self.write_f64(b.max_z);
            self.write_u64(idx as u64);
        }
    }

    /// Interleaved `f32` 2D nodes from SoA columns: each node's `[min_x, min_y,
    /// max_x, max_y]` f32 box immediately followed by its `u64` index.
    #[cfg(all(feature = "f32-storage", feature = "stream"))]
    pub(crate) fn write_interleaved_f32_2d(
        &mut self,
        min_xs: &[f32],
        min_ys: &[f32],
        max_xs: &[f32],
        max_ys: &[f32],
        indices: &[usize],
    ) {
        for i in 0..indices.len() {
            self.write_f32(min_xs[i]);
            self.write_f32(min_ys[i]);
            self.write_f32(max_xs[i]);
            self.write_f32(max_ys[i]);
            self.write_u64(indices[i] as u64);
        }
    }

    /// Interleaved `f32` 3D nodes from SoA columns (24-byte box + `u64` index).
    #[cfg(all(feature = "f32-storage", feature = "stream"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_interleaved_f32_3d(
        &mut self,
        min_xs: &[f32],
        min_ys: &[f32],
        min_zs: &[f32],
        max_xs: &[f32],
        max_ys: &[f32],
        max_zs: &[f32],
        indices: &[usize],
    ) {
        for i in 0..indices.len() {
            self.write_f32(min_xs[i]);
            self.write_f32(min_ys[i]);
            self.write_f32(min_zs[i]);
            self.write_f32(max_xs[i]);
            self.write_f32(max_ys[i]);
            self.write_f32(max_zs[i]);
            self.write_u64(indices[i] as u64);
        }
    }

    /// Write 2D box records from structure-of-arrays columns (one `[min_x, min_y,
    /// max_x, max_y]` record per node). Produces the same bytes as
    /// [`write_box2d_slice`](Self::write_box2d_slice) on an equivalent AoS slice.
    #[cfg(feature = "simd")]
    pub(crate) fn write_soa_boxes_2d(
        &mut self,
        min_xs: &[f64],
        min_ys: &[f64],
        max_xs: &[f64],
        max_ys: &[f64],
    ) {
        debug_assert_eq!(min_xs.len(), min_ys.len());
        debug_assert_eq!(min_xs.len(), max_xs.len());
        debug_assert_eq!(min_xs.len(), max_ys.len());
        // One append per record, not one per field. Each `write_f64` is its own
        // `extend_from_slice`: a capacity branch and a store back to the `Vec`'s
        // length for every 8 bytes. Staging the record in a register-sized array
        // and appending it whole pays that once per node instead of four times,
        // and zipping the columns drops the four per-element bounds checks (which
        // are against four *different* slices, so the `debug_assert_eq!`s above
        // buy nothing in release).
        for (((&mnx, &mny), &mxx), &mxy) in min_xs.iter().zip(min_ys).zip(max_xs).zip(max_ys) {
            let record = [
                mnx.to_le_bytes(),
                mny.to_le_bytes(),
                mxx.to_le_bytes(),
                mxy.to_le_bytes(),
            ];
            self.write_bytes(record.as_flattened());
        }
    }

    /// Write 3D box records from structure-of-arrays columns (one `[min_x, min_y,
    /// min_z, max_x, max_y, max_z]` record per node). Produces the same bytes as
    /// [`write_box3d_slice`](Self::write_box3d_slice) on an equivalent AoS slice.
    #[cfg(feature = "simd")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_soa_boxes_3d(
        &mut self,
        min_xs: &[f64],
        min_ys: &[f64],
        min_zs: &[f64],
        max_xs: &[f64],
        max_ys: &[f64],
        max_zs: &[f64],
    ) {
        debug_assert_eq!(min_xs.len(), min_ys.len());
        debug_assert_eq!(min_xs.len(), min_zs.len());
        debug_assert_eq!(min_xs.len(), max_xs.len());
        debug_assert_eq!(min_xs.len(), max_ys.len());
        debug_assert_eq!(min_xs.len(), max_zs.len());
        // See `write_soa_boxes_2d`: one append per record rather than one per field.
        for (((((&mnx, &mny), &mnz), &mxx), &mxy), &mxz) in min_xs
            .iter()
            .zip(min_ys)
            .zip(min_zs)
            .zip(max_xs)
            .zip(max_ys)
            .zip(max_zs)
        {
            let record = [
                mnx.to_le_bytes(),
                mny.to_le_bytes(),
                mnz.to_le_bytes(),
                mxx.to_le_bytes(),
                mxy.to_le_bytes(),
                mxz.to_le_bytes(),
            ];
            self.write_bytes(record.as_flattened());
        }
    }

    /// Write a slice of `usize` as little-endian `u64`. Bulk-copied on 64-bit
    /// little-endian targets (where `usize` and `u64` share a layout); other targets
    /// fall back to per-element widening writes.
    #[inline]
    pub(crate) fn write_usize_slice_as_u64(&mut self, values: &[usize]) {
        #[cfg(all(target_endian = "little", target_pointer_width = "64"))]
        {
            // SAFETY: on a 64-bit little-endian target `usize` has the same size and
            // byte order as `u64`, so the slice's bytes equal the LE encoding that the
            // per-element `write_u64` path would produce.
            unsafe { self.write_raw_slice_bytes(values) };
        }
        #[cfg(not(all(target_endian = "little", target_pointer_width = "64")))]
        for &value in values {
            self.write_u64(value as u64);
        }
    }

    /// Write the optional payload section in **leaf order**: a `(num_items + 1)`
    /// prefix-offset table plus the concatenated blobs, both ordered by leaf rank
    /// so a spatial query (which visits leaves in contiguous runs) fetches them
    /// in coalesced reads. `leaf_order[r]` is the insertion id of the item at
    /// leaf rank `r` (i.e. the leaf entry of `indices`); `payloads` is indexed by
    /// insertion id.
    pub(crate) fn write_payload_offsets_and_blobs<P: AsRef<[u8]>>(
        &mut self,
        payloads: &[P],
        leaf_order: &[usize],
    ) {
        let mut acc: u64 = 0;
        self.write_u64(0);
        for &id in leaf_order {
            acc += payloads[id].as_ref().len() as u64;
            self.write_u64(acc);
        }
        for &id in leaf_order {
            self.write_bytes(payloads[id].as_ref());
        }
    }

    /// Write a fixed-width payload section in **leaf order**: just the blobs,
    /// each exactly `stride` bytes, with no offset table (the reader addresses
    /// blob `r` at `r * stride`). `leaf_order[r]` is the insertion id at leaf
    /// rank `r`; callers must have validated every blob is `stride` bytes.
    pub(crate) fn write_payload_blobs_fixed(&mut self, payloads: &[&[u8]], leaf_order: &[usize]) {
        for &id in leaf_order {
            self.write_bytes(payloads[id]);
        }
    }

    /// Write the payload-prefix section in **leaf order**: the first
    /// `prefix_len` bytes of each blob, zero-padded when a blob is shorter, so
    /// the section is a dense `num_items * prefix_len` array addressed by leaf
    /// rank. The bytes stay in the blobs too — this is a read-shape copy, not a
    /// relocation, so a reader that ignores the section is still correct.
    pub(crate) fn write_payload_prefixes(
        &mut self,
        payloads: &[&[u8]],
        leaf_order: &[usize],
        prefix_len: usize,
    ) {
        for &id in leaf_order {
            let blob = payloads[id];
            let take = blob.len().min(prefix_len);
            self.write_bytes(&blob[..take]);
            self.write_zeros(prefix_len - take);
        }
    }

    pub(crate) fn finish(self) {
        debug_assert_eq!(self.bytes.len(), self.len);
    }

    #[inline]
    pub(super) fn write_bytes(&mut self, source: &[u8]) {
        debug_assert!(self.bytes.len() + source.len() <= self.len);
        // Capacity is pre-reserved in `new`, so this appends without reallocating
        // and without re-zeroing the destination.
        self.bytes.extend_from_slice(source);
    }

    #[inline]
    unsafe fn write_raw_slice_bytes<T>(&mut self, values: &[T]) {
        // SAFETY: the caller guarantees that `values` can be persisted by copying its
        // native bytes directly. The slice itself is valid and initialized.
        let source = unsafe {
            core::slice::from_raw_parts(
                values.as_ptr().cast::<u8>(),
                core::mem::size_of_val(values),
            )
        };
        self.write_bytes(source);
    }
}

#[derive(Default)]
pub(crate) struct SerializerPayloads<'a> {
    blobs: Option<Vec<&'a [u8]>>,
    stride: Option<u32>,
    error: Option<PayloadError>,
}

type PayloadParts<'a> = (Option<Vec<&'a [u8]>>, Option<u32>);

impl<'a> SerializerPayloads<'a> {
    pub(crate) fn set_blobs<P: AsRef<[u8]>>(&mut self, payloads: &'a [P]) {
        self.blobs = Some(payloads.iter().map(|p| p.as_ref()).collect());
        self.error = None;
    }

    pub(crate) fn set_records(&mut self, count: usize, stride: usize, flat: &'a [u8]) {
        *self = match Self::from_records(count, stride, flat) {
            Ok(payloads) => payloads,
            Err(error) => Self {
                error: Some(error),
                ..Self::default()
            },
        };
    }

    fn from_records(count: usize, stride: usize, flat: &'a [u8]) -> Result<Self, PayloadError> {
        let stride_u32 = u32::try_from(stride).map_err(|_| PayloadError::TooLarge)?;
        if stride == 0 {
            if !flat.is_empty() {
                return Err(PayloadError::RecordSizeMismatch {
                    stride,
                    got: flat.len(),
                });
            }
            if count != 0 {
                return Err(PayloadError::CountMismatch {
                    expected: count,
                    got: 0,
                });
            }
            // Zero is the wire sentinel for a variable-width payload.
            return Ok(Self {
                blobs: Some(Vec::new()),
                ..Self::default()
            });
        }

        let len = count.checked_mul(stride).ok_or(PayloadError::TooLarge)?;
        if flat.len() != len {
            let got = flat.len() / stride;
            if got != count {
                return Err(PayloadError::CountMismatch {
                    expected: count,
                    got,
                });
            }
            return Err(PayloadError::RecordSizeMismatch {
                stride,
                got: flat.len() % stride,
            });
        }
        Ok(Self {
            blobs: Some(flat.chunks_exact(stride).collect()),
            stride: Some(stride_u32),
            error: None,
        })
    }

    pub(crate) fn into_parts(self) -> Result<PayloadParts<'a>, PayloadError> {
        match self.error {
            Some(error) => Err(error),
            None => Ok((self.blobs, self.stride)),
        }
    }
}

/// Frame a `TREE` chunk (+ optional `PYLD` / `PFIX` / `META`) into a container
/// in `out`. The dimension-specific node bytes are written by `write_nodes`,
/// called once after the `TREE` descriptor; everything else (sizing, directory,
/// alignment, payload, prefixes, metadata) is shared by the 2D and 3D
/// serializers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_index_container(
    out: &mut Vec<u8>,
    dimensions: u8,
    coord_bytes: u8,
    interleaved: bool,
    num_items: usize,
    num_nodes: usize,
    node_size: usize,
    write_nodes: impl FnOnce(&mut ByteWriter),
    payloads: Option<&[&[u8]]>,
    record_stride: Option<u32>,
    prefix_len: Option<u32>,
    leaf_order: &[usize],
    meta: &MetaFields<'_>,
    aggregates: Option<&Aggregates>,
) -> Result<(), PayloadError> {
    // Node bytes are `record + 8` per node regardless of layout (SoA splits them,
    // interleaved keeps them adjacent), so the TREE length is layout-independent.
    let record = dimensions as usize * 2 * coord_bytes as usize;
    let tree_len = TREE_DESC_LEN + num_nodes * (record + 8);

    // Blobs that are already all the same size need no offset table, whether or
    // not the caller knew to say so: take the fixed-width layout for them and drop
    // `(num_items + 1) * 8` bytes the table was spending on nothing. An explicit
    // `record_stride` always wins, and mismatched counts fall through to the error
    // the sizing pass below already raises.
    //
    // Zero-length blobs are excluded, and not for tidiness: `record_stride == 0`
    // is the wire sentinel for "variable-width", so there is no encoding for a
    // fixed width of zero, and inferring one would write a table-less body that
    // every reader then rejects for a missing table.
    let inferred_stride = match (record_stride, payloads) {
        (None, Some(p)) if !p.is_empty() && p.len() == num_items => {
            let stride = p[0].len();
            if stride > 0 && p.iter().all(|b| b.len() == stride) {
                u32::try_from(stride).ok()
            } else {
                None
            }
        }
        _ => None,
    };
    let stride_inferred = inferred_stride.is_some();
    let record_stride = record_stride.or(inferred_stride);

    let pyld_len = match payloads {
        Some(p) => {
            if p.len() != num_items {
                return Err(PayloadError::CountMismatch {
                    expected: num_items,
                    got: p.len(),
                });
            }
            match record_stride {
                // Fixed-width: every blob is `stride` bytes, no offset table.
                Some(stride) => {
                    let stride = stride as usize;
                    for b in p {
                        if b.len() != stride {
                            return Err(PayloadError::RecordSizeMismatch {
                                stride,
                                got: b.len(),
                            });
                        }
                    }
                    let blob_total = num_items
                        .checked_mul(stride)
                        .ok_or(PayloadError::TooLarge)?;
                    Some(PYLD_DESC_LEN_FIXED + blob_total)
                }
                // Variable-width: prefix-offset table plus the blobs.
                None => {
                    let mut blob_total: u64 = 0;
                    for b in p {
                        blob_total = blob_total
                            .checked_add(b.len() as u64)
                            .ok_or(PayloadError::TooLarge)?;
                    }
                    let blob_total =
                        usize::try_from(blob_total).map_err(|_| PayloadError::TooLarge)?;
                    Some(PYLD_DESC_LEN + (num_items + 1) * 8 + blob_total)
                }
            }
        }
        None => None,
    };
    // A prefix section is a contiguous copy of each blob's head; it only exists
    // alongside a payload, and duplicating a fixed-width payload whose whole
    // record is the prefix would buy nothing.
    let prefix_len = match (prefix_len, payloads) {
        (Some(0), _) => return Err(PayloadError::RecordSizeMismatch { stride: 0, got: 0 }),
        (Some(len), Some(_)) if record_stride != Some(len) => Some(len),
        _ => None,
    };
    let pfix_len = prefix_len
        .map(|len| {
            num_items
                .checked_mul(len as usize)
                .map(|body| PFIX_DESC_LEN + body)
                .ok_or(PayloadError::TooLarge)
        })
        .transpose()?;
    let meta_len = (!meta.is_empty()).then(|| meta.content_len());
    let aggr_len = aggregates.map(|agg| aggr_chunk_len(agg, num_nodes, num_items));

    // Chunks in write order: TREE, then optional PYLD, PFIX, META, AGGR. Each
    // length pushed remembers its own directory slot, so adding another
    // optional chunk does not shift the ones after it by hand.
    let mut lens = vec![tree_len];
    let mut push = |len: Option<usize>| {
        len.map(|len| {
            lens.push(len);
            lens.len() - 1
        })
    };
    let pyld_idx = push(pyld_len);
    let pfix_idx = push(pfix_len);
    let meta_idx = push(meta_len);
    let aggr_idx = push(aggr_len);
    let (total, off) = plan_container(&lens).map_err(|_| PayloadError::TooLarge)?;

    let mut bytes = ByteWriter::new(out, total);
    bytes.write_superblock(lens.len() as u32);
    bytes.write_chunk_entry(&TAG_TREE, true, off[0], tree_len);
    if let Some(i) = pyld_idx {
        bytes.write_chunk_entry(&TAG_PYLD, false, off[i], lens[i]);
    }
    if let Some(i) = pfix_idx {
        bytes.write_chunk_entry(&TAG_PFIX, false, off[i], lens[i]);
    }
    if let Some(i) = meta_idx {
        bytes.write_chunk_entry(&TAG_META, false, off[i], lens[i]);
    }
    if let Some(i) = aggr_idx {
        bytes.write_chunk_entry(&TAG_AGGR, false, off[i], lens[i]);
    }

    let mut pos = SUPERBLOCK_LEN + lens.len() * CHUNK_ENTRY_LEN;
    bytes.write_zeros(off[0] - pos);
    bytes.write_tree_desc(dimensions, coord_bytes, interleaved, num_items, node_size);
    write_nodes(&mut bytes);
    pos = off[0] + tree_len;
    if let (Some(i), Some(p)) = (pyld_idx, payloads) {
        bytes.write_zeros(off[i] - pos);
        bytes.write_pyld_desc(record_stride, stride_inferred);
        match record_stride {
            Some(_) => bytes.write_payload_blobs_fixed(p, leaf_order),
            None => bytes.write_payload_offsets_and_blobs(p, leaf_order),
        }
        pos = off[i] + lens[i];
    }
    if let (Some(i), Some(len), Some(p)) = (pfix_idx, prefix_len, payloads) {
        bytes.write_zeros(off[i] - pos);
        bytes.write_pfix_desc(len);
        bytes.write_payload_prefixes(p, leaf_order, len as usize);
        pos = off[i] + lens[i];
    }
    if let Some(i) = meta_idx {
        bytes.write_zeros(off[i] - pos);
        bytes.write_meta(meta);
        pos = off[i] + lens[i];
    }
    if let (Some(i), Some(agg)) = (aggr_idx, aggregates) {
        bytes.write_zeros(off[i] - pos);
        write_aggr_chunk(&mut bytes, agg);
        pos = off[i] + lens[i];
    }
    bytes.write_zeros(total - pos);
    bytes.finish();
    Ok(())
}

/// Primitive writers and chunk-body helpers. Container framing and descriptor
/// writers live next to their format parsers.
impl ByteWriter<'_> {
    pub(crate) fn write_u32(&mut self, value: u32) {
        self.write_bytes(&value.to_le_bytes());
    }

    pub(crate) fn write_u16(&mut self, value: u16) {
        self.write_bytes(&value.to_le_bytes());
    }

    pub(crate) fn write_u8(&mut self, value: u8) {
        self.write_bytes(&[value]);
    }

    /// Append a raw byte slice. Used by the container round-trip tests to frame
    /// arbitrary chunk content; the real writers append typed fields directly.
    #[cfg(test)]
    pub(crate) fn write_raw(&mut self, bytes: &[u8]) {
        self.write_bytes(bytes);
    }

    /// Append `n` zero bytes (chunk descriptor reserved fields / alignment pads).
    pub(crate) fn write_zeros(&mut self, n: usize) {
        for _ in 0..n {
            self.write_bytes(&[0]);
        }
    }
}
