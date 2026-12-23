use super::Index3DF32;
use crate::{
    f32_storage::{F32ColumnRefs3D, write_columns3d},
    persistence::{MetaFields, PayloadError, SerializerPayloads},
    triangle::{Triangle3, records_as_bytes},
};

/// Serialization builder for [`Index3DF32`], created by
/// [`Index3DF32::serialize`]. Writes f32 box records plus an optional per-item
/// payload and descriptive metadata; the f32-box counterpart of
/// [`Serializer3D`](crate::Serializer3D).
pub struct Serializer3DF32<'a> {
    index: &'a Index3DF32,
    payloads: SerializerPayloads<'a>,
    interleaved: bool,
    /// `Some(len)` also writes a contiguous copy of each blob's first `len`
    /// bytes, so a prefix scan reads runs instead of one range per match.
    prefix_len: Option<u32>,
    meta: MetaFields<'a>,
}

impl<'a> Serializer3DF32<'a> {
    pub(super) fn new(index: &'a Index3DF32) -> Self {
        Self {
            index,
            payloads: SerializerPayloads::default(),
            prefix_len: None,
            interleaved: false,
            meta: MetaFields::default(),
        }
    }

    /// Attach one opaque payload blob per item, in item order.
    pub fn payloads<P: AsRef<[u8]>>(mut self, payloads: &'a [P]) -> Self {
        self.payloads.set_blobs(payloads);
        self
    }

    /// Use the streaming-tuned interleaved node layout (box and index adjacent
    /// per node), so a [`StreamIndex3DF32`](crate::StreamIndex3DF32) descent
    /// spends one fetch per level instead of two *dependent* ones (boxes, then the
    /// survivors' indices). Same file size and about the same number of reads —
    /// what halves is the round-trip depth, which is what a remote source charges
    /// for.
    #[cfg(feature = "stream")]
    pub fn interleaved(mut self) -> Self {
        self.interleaved = true;
        self
    }

    /// Attach a fixed-width payload: `flat` is `num_items * stride` bytes (one
    /// `stride`-byte record per item). See
    /// [`Serializer3D::records`](crate::Serializer3D::records).
    ///
    /// A zero stride is only accepted for an empty index and empty input, which
    /// is encoded as an empty variable-width payload. Invalid lengths or
    /// strides are reported by the final serialization call.
    pub fn records(mut self, stride: usize, flat: &'a [u8]) -> Self {
        self.payloads
            .set_records(self.index.num_items, stride, flat);
        self
    }

    /// Attach a fixed-width triangle payload, one per item. A compact mesh BVH
    /// that streams through [`StreamIndex3DF32`](crate::StreamIndex3DF32).
    pub fn triangles<T: Triangle3>(self, triangles: &'a [T]) -> Self {
        let bytes = records_as_bytes(triangles);
        self.records(T::STRIDE, bytes)
    }

    /// Set the coordinate reference system identifier (opaque, e.g. `"EPSG:4979"`).
    pub fn crs(mut self, crs: &'a str) -> Self {
        self.meta.crs = Some(crs);
        self
    }

    /// Set the payload content type / media type.
    pub fn content_type(mut self, content_type: &'a str) -> Self {
        self.meta.content_type = Some(content_type);
        self
    }

    /// Set an attribution / license string.
    pub fn attribution(mut self, attribution: &'a str) -> Self {
        self.meta.attribution = Some(attribution);
        self
    }

    /// Serialize into a new buffer.
    pub fn to_bytes(self) -> Result<Vec<u8>, PayloadError> {
        let mut out = Vec::new();
        self.to_bytes_into(&mut out)?;
        Ok(out)
    }

    /// Also write a **payload-prefix section**: a contiguous, leaf-rank-indexed
    /// copy of the first `len` bytes of every payload blob.
    ///
    /// Queries that need only a fixed-size head of each payload — an id, a key,
    /// a record header — otherwise read those bytes where they lie, strided
    /// through variable-length bodies, which cannot coalesce and costs one range
    /// read per match. A dense copy collapses that to a handful of runs, for
    /// `len` extra bytes per item on disk. Worth it when bodies are much larger
    /// than `len` and the reader is remote; pointless otherwise.
    ///
    /// Requires [`payloads`](Self::payloads); ignored for a fixed-width payload
    /// whose whole record is already the prefix.
    pub fn payload_prefix_len(mut self, len: u32) -> Self {
        self.prefix_len = Some(len);
        self
    }

    /// Serialize into a reused buffer (cleared first).
    pub fn to_bytes_into(self, out: &mut Vec<u8>) -> Result<(), PayloadError> {
        let idx = self.index;
        let (payloads, record_stride) = self.payloads.into_parts()?;
        let interleaved = self.interleaved;
        write_columns3d(
            out,
            F32ColumnRefs3D {
                node_size: idx.node_size,
                num_items: idx.num_items,
                min_xs: &idx.min_xs,
                min_ys: &idx.min_ys,
                min_zs: &idx.min_zs,
                max_xs: &idx.max_xs,
                max_ys: &idx.max_ys,
                max_zs: &idx.max_zs,
                indices: &idx.indices,
            },
            interleaved,
            payloads.as_deref(),
            record_stride,
            self.prefix_len,
            &self.meta,
            idx.aggregates.as_ref(),
        )
    }
}
