//! Streaming reader for the packed spatial index binary format.
//!
//! Where [`Index2D::from_bytes`](crate::Index2D::from_bytes) needs the whole
//! serialized index in memory, the streaming reader answers queries by fetching
//! only the byte ranges a traversal actually touches, over a [`RangeReader`].
//! That backing store can be a local file ([`FileReader`]), an in-memory buffer
//! ([`SliceReader`]), or — by implementing the one-method [`RangeReader`] trait
//! — a remote object served through HTTP range requests.
//!
//! [`open`](StreamIndex2D::open) validates the header and level bounds and
//! prefetches the small upper levels of the tree (the "directory"). A range
//! query then descends the tree level by level, fetching each level's boxes
//! from the directory or in coalesced reads, so it touches only the lower levels
//! and the few leaf runs the query actually overlaps. A subtree the query
//! contains is taken whole: only its item ids are fetched. [`StreamIndex2D`] and
//! [`StreamIndex3D`] expose `search` / `search_into` / `visit`, and — when the
//! index carries a payload section — `search_payloads` / `search_payloads_each`, which
//! also stream each matching item's stored blob (the payload is laid out in leaf
//! order, so a query fetches its blobs in coalesced reads).
//!
//! Pointers are validated as they are followed, so the reader is safe to point
//! at untrusted data. Available behind the `stream` feature. See [`RangeReader`]
//! for implementing a remote (e.g. HTTP range) source.

use std::ops::ControlFlow;

use crate::estimate::{Estimate, box_fraction_2d, box_fraction_3d};
use crate::geometry::{Box2D, Box3D, Overlaps2D, Overlaps3D};
use crate::persistence::{read_f32_le_unchecked, read_f64_le_unchecked};

#[cfg(feature = "async")]
mod async_io;
mod core;
mod directory;
mod error;
mod limits;
mod metadata;
mod open;
mod payload;
mod planner;
mod readers;

#[cfg(feature = "async")]
pub use self::async_io::{AsyncRangeReader, read_metadata_from_async, read_tree_container_async};
pub use self::core::PayloadPrefix;
pub(crate) use self::core::{StreamCore, read_index};
pub use self::directory::{StreamDirectory, read_tree_container};
pub use self::error::StreamError;
pub use self::limits::StreamLimits;
pub use self::metadata::read_metadata_from;
#[cfg(any(unix, windows))]
pub use self::readers::FileReader;
#[cfg(test)]
use self::readers::unexpected_eof;
pub use self::readers::{RangeReader, SliceReader};

/// Streaming reader for a 2D `f64` packed spatial index.
///
/// Open one over any [`RangeReader`] — a local [`FileReader`], an in-memory
/// [`SliceReader`], or a custom remote source — and query it by fetching only
/// the byte ranges a traversal needs, instead of loading the whole serialized
/// index. [`open`](Self::open) validates the header and level bounds and
/// prefetches the upper levels of the tree.
///
/// Queries are fallible (a backing read can fail; a corrupt index is reported
/// as [`StreamError::Format`]) and otherwise mirror [`Index2D`](crate::Index2D)
/// range search. Results are item insertion indices, in traversal order.
///
/// # Example
///
/// ```
/// use packed_spatial_index::{Box2D, Index2DBuilder, SliceReader, StreamIndex2D};
///
/// // Serialize an index once...
/// let mut builder = Index2DBuilder::new(2);
/// builder.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
/// builder.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
/// let bytes = builder.finish().unwrap().to_bytes();
///
/// // ...then query it through a RangeReader without rebuilding it in memory.
/// let index = StreamIndex2D::open(SliceReader::new(bytes))?;
/// assert_eq!(index.search(Box2D::new(0.0, 0.0, 2.0, 2.0))?, vec![0]);
/// # Ok::<(), packed_spatial_index::StreamError>(())
/// ```
pub struct StreamIndex2D<R> {
    core: StreamCore<R>,
}

impl<R> StreamIndex2D<R> {
    /// Split off the reader, keeping the reusable [`StreamDirectory`]. No I/O.
    pub fn into_directory(self) -> (StreamDirectory, R) {
        let (parts, reader) = self.core.into_parts();
        (StreamDirectory { parts }, reader)
    }

    /// The lowest tree level the cached directory holds entirely, counting up
    /// from the leaves. An estimate ([`estimate_count`](Self::estimate_count),
    /// or `estimate_count_async` with the `async` feature) with a `stop_level`
    /// at or above it reads nothing. No I/O, so available for both sync and
    /// async readers.
    pub fn directory_floor(&self) -> usize {
        self.core.directory_floor()
    }

    /// Rebuild a 2D `f64` index from a cached directory and a fresh reader. No
    /// I/O: the directory reads were paid when it was first opened.
    pub fn from_directory(dir: &StreamDirectory, reader: R) -> Result<Self, StreamError> {
        Self::from_directory_with_limits(dir, reader, StreamLimits::default())
    }

    /// [`from_directory`](Self::from_directory) with per-query [`StreamLimits`].
    pub fn from_directory_with_limits(
        dir: &StreamDirectory,
        reader: R,
        limits: StreamLimits,
    ) -> Result<Self, StreamError> {
        Ok(Self {
            core: dir.reattach(reader, limits, 2 * 2 * 8)?,
        })
    }

    /// Number of indexed items.
    pub fn num_items(&self) -> usize {
        self.core.num_items
    }

    /// Whether the index has no items.
    pub fn is_empty(&self) -> bool {
        self.core.num_items == 0
    }

    /// Packed node size of the index.
    pub fn node_size(&self) -> usize {
        self.core.node_size
    }

    /// Whether this index was written with a payload section.
    pub fn has_payload(&self) -> bool {
        self.core.has_payload()
    }

    /// Total extent of all indexed items, or [`None`] for an empty index.
    ///
    /// Read from the cached root box, so this costs no I/O.
    pub fn extent(&self) -> Option<Box2D> {
        if self.core.num_items == 0 {
            return None;
        }
        // The root is the final node and always sits in the cached directory.
        let root = self.core.num_nodes - 1;
        let bytes = self.core.cached_box_bytes(root)?;
        Some(parse_box2d(bytes))
    }
}

impl<R: RangeReader> StreamIndex2D<R> {
    /// Open and validate a 2D `f64` index from `reader`.
    ///
    /// Reads and validates the header and level bounds and prefetches the upper
    /// levels of the tree. Returns [`StreamError::Format`] for a corrupt or
    /// wrong-variant index and [`StreamError::Io`] for a read failure.
    pub fn open(reader: R) -> Result<Self, StreamError> {
        Self::open_with_limits(reader, StreamLimits::default())
    }

    /// Open with per-query cost [`StreamLimits`]. Every query then aborts with
    /// [`StreamError::LimitExceeded`] if it would exceed a limit — use this to
    /// bound a broad query's reads / bytes / results to your environment (e.g. a
    /// worker's subrequest and memory budgets).
    pub fn open_with_limits(reader: R, limits: StreamLimits) -> Result<Self, StreamError> {
        Ok(Self {
            core: StreamCore::open(reader, 2, 8, limits)?,
        })
    }

    /// Stream the indices of every item whose box intersects `query`, passing
    /// each to `visitor`.
    ///
    /// Fallible: a read from the backing [`RangeReader`] can fail mid-query, and
    /// a corrupt index is reported as [`StreamError::Format`]. Items are yielded
    /// in tree-traversal order, which is not part of the API.
    pub fn visit<F: FnMut(usize)>(&self, query: Box2D, visitor: F) -> Result<(), StreamError> {
        self.core.visit_ids(
            |record| parse_box2d(record).overlaps(query),
            |record| query.contains(parse_box2d(record)),
            visitor,
        )
    }

    /// Like [`visit`](Self::visit), but supports early exit via
    /// [`ControlFlow::Break`].
    ///
    /// Note that streaming descent is level-by-level coalesced BFS: the
    /// matching leaf wave is fetched before callbacks run, so `Break` stops
    /// callback emission and `max_items` charging immediately while
    /// `max_reads` / `max_read_bytes` still apply to the coalesced descent.
    pub fn try_visit<B, F: FnMut(usize) -> ControlFlow<B>>(
        &self,
        query: Box2D,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError> {
        self.core.try_visit_ids(
            |record| parse_box2d(record).overlaps(query),
            |record| query.contains(parse_box2d(record)),
            visitor,
        )
    }

    /// Return the number of items overlapping `query`.
    ///
    /// Counts during the traversal, so no result `Vec` is built; the tree reads
    /// (and the read budget they charge) are the same as for `search`.
    pub fn count(&self, query: Box2D) -> Result<usize, StreamError> {
        let mut count = 0usize;
        self.visit(query, |_| count += 1)?;
        Ok(count)
    }

    /// Bracket and estimate how many items `query` would hit, from node boxes,
    /// without walking to the leaves. See [`Estimate`](crate::Estimate).
    ///
    /// Descends level by level like `search`, stopping at `stop_level`: a
    /// node the window contains counts whole, one it cuts at the stop level
    /// is scored by the fraction of its box inside the window. Levels the
    /// directory caches cost no reads, so with
    /// `stop_level >= directory_floor()` this is a purely local answer —
    /// the place to decide whether a query is worth its round trips before
    /// paying for them. Below the floor each level is one coalesced gather,
    /// charged to the read budget like a search.
    pub fn estimate_count(&self, query: Box2D, stop_level: usize) -> Result<Estimate, StreamError> {
        self.core.estimate(
            stop_level,
            |record| parse_box2d(record).overlaps(query),
            |record| query.contains(parse_box2d(record)),
            |record| box_fraction_2d(parse_box2d(record), query),
        )
    }

    /// Stream the indices of every item whose box intersects `query`.
    ///
    /// Builds a `Vec` per call: to count the hits use [`count`](Self::count), to
    /// reuse a buffer use [`search_into`](Self::search_into), and to stream them
    /// without collecting use [`visit`](Self::visit).
    pub fn search(&self, query: Box2D) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.search_into(query, &mut out)?;
        Ok(out)
    }

    /// Like [`search`](Self::search), but appends into a reused buffer (cleared
    /// first) to avoid reallocating across queries.
    pub fn search_into(&self, query: Box2D, out: &mut Vec<usize>) -> Result<(), StreamError> {
        out.clear();
        self.visit(query, |index| out.push(index))
    }

    /// Visit `(item index, payload blob)` for every item intersecting `query`.
    ///
    /// The payload section is stored in leaf order, so a spatial query fetches
    /// its blobs (and their offset table) in coalesced reads — a handful of
    /// round trips even over a remote source, instead of one per item. The blob
    /// slice is valid only for the duration of each call. Returns
    /// [`StreamError::NoPayload`] if the index has no payload section.
    pub fn search_payloads_each<F: FnMut(usize, &[u8])>(
        &self,
        query: Box2D,
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core.search_payloads_each(
            |record| parse_box2d(record).overlaps(query),
            |record| query.contains(parse_box2d(record)),
            visitor,
        )
    }

    /// Collect `(item index, payload blob)` for every item intersecting `query`.
    /// The owning counterpart of [`search_payloads_each`](Self::search_payloads_each).
    pub fn search_payloads(&self, query: Box2D) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.search_payloads_each(query, |id, blob| out.push((id, blob.to_vec())))?;
        Ok(out)
    }

    /// Stream the indices of every item whose box overlaps the region `query` —
    /// any [`Overlaps2D`] shape (a polygon, triangle, …), not just a box.
    ///
    /// Subtrees whose node box falls outside `query` are pruned during the
    /// streamed descent, so a region query fetches only the leaves it overlaps —
    /// less data than its bounding box. (Pruning can fragment the coalesced runs,
    /// so the range-request count is shape-dependent; the bytes always shrink.)
    pub fn search_region_each<Q, F>(&self, query: &Q, visitor: F) -> Result<(), StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(usize),
    {
        self.core.visit_ids(
            |record| query.overlaps_box(parse_box2d(record)),
            |record| query.contains_box(parse_box2d(record)),
            visitor,
        )
    }

    /// Like [`search_region_each`](Self::search_region_each), but supports
    /// early exit via [`ControlFlow::Break`].
    ///
    /// As with [`try_visit`](Self::try_visit), streaming descent is
    /// level-by-level coalesced BFS: `Break` stops callback emission and
    /// `max_items` charging immediately, while `max_reads` / `max_read_bytes`
    /// still apply to the coalesced descent.
    pub fn try_search_region_each<B, Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.core.try_visit_ids(
            |record| query.overlaps_box(parse_box2d(record)),
            |record| query.contains_box(parse_box2d(record)),
            visitor,
        )
    }

    /// Collect the indices of every item whose box overlaps the region `query`.
    pub fn search_region<Q: Overlaps2D>(&self, query: &Q) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.search_region_each(query, |index| out.push(index))?;
        Ok(out)
    }

    /// Return the number of items whose box overlaps the region `query`.
    ///
    /// The region counterpart of [`count`](Self::count): it counts inside the
    /// traversal, so nothing is collected.
    pub fn count_region<Q: Overlaps2D>(&self, query: &Q) -> Result<usize, StreamError> {
        let mut count = 0usize;
        self.search_region_each(query, |_| count += 1)?;
        Ok(count)
    }

    /// Visit `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`. Like [`search_payloads_each`](Self::search_payloads_each) but for a
    /// custom [`Overlaps2D`] shape; node-box pruning fetches only the leaves the
    /// region touches.
    pub fn search_payloads_region_each<Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(usize, &[u8]),
    {
        self.core.search_payloads_each(
            |record| query.overlaps_box(parse_box2d(record)),
            |record| query.contains_box(parse_box2d(record)),
            visitor,
        )
    }

    /// Collect `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`. The owning counterpart of
    /// [`search_payloads_region_each`](Self::search_payloads_region_each).
    pub fn search_payloads_region<Q: Overlaps2D>(
        &self,
        query: &Q,
    ) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.search_payloads_region_each(query, |id, blob| out.push((id, blob.to_vec())))?;
        Ok(out)
    }

    /// Visit a [`PayloadPrefix`] for every item intersecting `query`: id, leaf
    /// rank, full payload length, and the first `prefix_len` payload bytes.
    ///
    /// Payload bodies past the prefix are not read — lengths come from the
    /// offset table (or the fixed stride) — so identity prefixes and size
    /// summaries cost a fraction of [`search_payloads_each`](Self::search_payloads_each).
    /// Capture `leaf_rank` values here and feed a page of them to
    /// [`payloads_at_ranks_each`](Self::payloads_at_ranks_each) to fetch full
    /// payloads later. Returns [`StreamError::NoPayload`] if the index has no
    /// payload section.
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Box2D, Index2DBuilder, SliceReader, StreamIndex2D};
    ///
    /// let mut builder = Index2DBuilder::new(2);
    /// builder.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
    /// builder.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
    /// let index = builder.finish()?;
    /// let bytes = index.to_bytes_with_payloads(&[
    ///     b"first payload".as_slice(),
    ///     b"second payload".as_slice(),
    /// ])?;
    ///
    /// let stream = StreamIndex2D::open(SliceReader::new(bytes))?;
    /// let mut headers = Vec::new();
    /// stream.search_payload_prefixes_each(Box2D::new(-1.0, -1.0, 7.0, 7.0), 5, |p| {
    ///     headers.push((p.id, p.leaf_rank, p.payload_len, p.prefix.to_vec()));
    /// })?;
    /// assert_eq!(headers.len(), 2);
    ///
    /// let page_ranks = [headers[0].1];
    /// let mut page = Vec::new();
    /// stream.payloads_at_ranks_each(&page_ranks, |rank, blob| {
    ///     page.push((rank, blob.to_vec()));
    /// })?;
    /// assert_eq!(page[0].0, headers[0].1);
    /// assert_eq!(page[0].1.len(), headers[0].2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn search_payload_prefixes_each<F: FnMut(PayloadPrefix<'_>)>(
        &self,
        query: Box2D,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core.search_payload_prefixes_each(
            |record| parse_box2d(record).overlaps(query),
            |record| query.contains(parse_box2d(record)),
            prefix_len,
            visitor,
        )
    }

    /// [`search_payload_prefixes_each`](Self::search_payload_prefixes_each) for a custom
    /// [`Overlaps2D`] region; node-box pruning fetches only the leaves the
    /// region touches.
    pub fn search_payload_prefixes_region_each<Q, F>(
        &self,
        query: &Q,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(PayloadPrefix<'_>),
    {
        self.core.search_payload_prefixes_each(
            |record| query.overlaps_box(parse_box2d(record)),
            |record| query.contains_box(parse_box2d(record)),
            prefix_len,
            visitor,
        )
    }

    /// Visit `(leaf rank, payload blob)` for an explicit set of leaf ranks —
    /// random-access payload reads for ranks captured by a prefix visit. Ranks
    /// are sorted and deduplicated internally, read in coalesced ascending
    /// runs, and emitted in ascending rank order. A rank at or past the item
    /// count fails with [`StreamError::InvalidRank`].
    pub fn payloads_at_ranks_each<F: FnMut(usize, &[u8])>(
        &self,
        leaf_ranks: &[usize],
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core.payloads_at_ranks_each(leaf_ranks, visitor)
    }
}

/// Parse one 2D box record (`[min_x, min_y, max_x, max_y]` little-endian f64).
fn parse_box2d(bytes: &[u8]) -> Box2D {
    Box2D::new(
        read_f64_le_unchecked(bytes, 0),
        read_f64_le_unchecked(bytes, 8),
        read_f64_le_unchecked(bytes, 16),
        read_f64_le_unchecked(bytes, 24),
    )
}

/// Streaming reader for a 3D `f64` packed spatial index.
///
/// The 3D counterpart of [`StreamIndex2D`]: it shares the same open, validation,
/// directory prefetch, and coalesced traversal, differing only in the 48-byte
/// box record. See [`StreamIndex2D`] for the streaming model.
pub struct StreamIndex3D<R> {
    core: StreamCore<R>,
}

impl<R> StreamIndex3D<R> {
    /// Split off the reader, keeping the reusable [`StreamDirectory`]. No I/O.
    pub fn into_directory(self) -> (StreamDirectory, R) {
        let (parts, reader) = self.core.into_parts();
        (StreamDirectory { parts }, reader)
    }

    /// The lowest tree level the cached directory holds entirely, counting up
    /// from the leaves. An estimate ([`estimate_count`](Self::estimate_count),
    /// or `estimate_count_async` with the `async` feature) with a `stop_level`
    /// at or above it reads nothing. No I/O, so available for both sync and
    /// async readers.
    pub fn directory_floor(&self) -> usize {
        self.core.directory_floor()
    }

    /// Rebuild a 3D `f64` index from a cached directory and a fresh reader. No I/O.
    pub fn from_directory(dir: &StreamDirectory, reader: R) -> Result<Self, StreamError> {
        Self::from_directory_with_limits(dir, reader, StreamLimits::default())
    }

    /// [`from_directory`](Self::from_directory) with per-query [`StreamLimits`].
    pub fn from_directory_with_limits(
        dir: &StreamDirectory,
        reader: R,
        limits: StreamLimits,
    ) -> Result<Self, StreamError> {
        Ok(Self {
            core: dir.reattach(reader, limits, 3 * 2 * 8)?,
        })
    }

    /// Number of indexed items.
    pub fn num_items(&self) -> usize {
        self.core.num_items
    }

    /// Whether the index has no items.
    pub fn is_empty(&self) -> bool {
        self.core.num_items == 0
    }

    /// Packed node size of the index.
    pub fn node_size(&self) -> usize {
        self.core.node_size
    }

    /// Whether this index was written with a payload section.
    pub fn has_payload(&self) -> bool {
        self.core.has_payload()
    }

    /// Total extent of all indexed items, or [`None`] for an empty index.
    /// Read from the cached root box, so this costs no I/O.
    pub fn extent(&self) -> Option<Box3D> {
        if self.core.num_items == 0 {
            return None;
        }
        let root = self.core.num_nodes - 1;
        let bytes = self.core.cached_box_bytes(root)?;
        Some(parse_box3d(bytes))
    }
}

impl<R: RangeReader> StreamIndex3D<R> {
    /// Open and validate a 3D `f64` index from `reader`.
    pub fn open(reader: R) -> Result<Self, StreamError> {
        Self::open_with_limits(reader, StreamLimits::default())
    }

    /// Open with per-query cost [`StreamLimits`]. See
    /// [`StreamIndex2D::open_with_limits`].
    pub fn open_with_limits(reader: R, limits: StreamLimits) -> Result<Self, StreamError> {
        Ok(Self {
            core: StreamCore::open(reader, 3, 8, limits)?,
        })
    }

    /// Stream the indices of every item whose box intersects `query`, passing
    /// each to `visitor`. Fallible; see [`StreamIndex2D::visit`].
    pub fn visit<F: FnMut(usize)>(&self, query: Box3D, visitor: F) -> Result<(), StreamError> {
        self.core.visit_ids(
            |record| parse_box3d(record).overlaps(query),
            |record| query.contains(parse_box3d(record)),
            visitor,
        )
    }

    /// Like [`visit`](Self::visit), but supports early exit via
    /// [`ControlFlow::Break`].
    ///
    /// Note that streaming descent is level-by-level coalesced BFS: the
    /// matching leaf wave is fetched before callbacks run, so `Break` stops
    /// callback emission and `max_items` charging immediately while
    /// `max_reads` / `max_read_bytes` still apply to the coalesced descent.
    pub fn try_visit<B, F: FnMut(usize) -> ControlFlow<B>>(
        &self,
        query: Box3D,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError> {
        self.core.try_visit_ids(
            |record| parse_box3d(record).overlaps(query),
            |record| query.contains(parse_box3d(record)),
            visitor,
        )
    }

    /// Return the number of items overlapping `query`.
    ///
    /// Counts during the traversal, so no result `Vec` is built; the tree reads
    /// (and the read budget they charge) are the same as for `search`.
    pub fn count(&self, query: Box3D) -> Result<usize, StreamError> {
        let mut count = 0usize;
        self.visit(query, |_| count += 1)?;
        Ok(count)
    }

    /// Bracket and estimate how many items `query` would hit, from node boxes,
    /// without walking to the leaves. See [`Estimate`](crate::Estimate).
    ///
    /// Descends level by level like `search`, stopping at `stop_level`: a
    /// node the window contains counts whole, one it cuts at the stop level
    /// is scored by the fraction of its box inside the window. Levels the
    /// directory caches cost no reads, so with
    /// `stop_level >= directory_floor()` this is a purely local answer —
    /// the place to decide whether a query is worth its round trips before
    /// paying for them. Below the floor each level is one coalesced gather,
    /// charged to the read budget like a search.
    pub fn estimate_count(&self, query: Box3D, stop_level: usize) -> Result<Estimate, StreamError> {
        self.core.estimate(
            stop_level,
            |record| parse_box3d(record).overlaps(query),
            |record| query.contains(parse_box3d(record)),
            |record| box_fraction_3d(parse_box3d(record), query),
        )
    }

    /// Stream the indices of every item whose box intersects `query`.
    ///
    /// Builds a `Vec` per call: to count the hits use [`count`](Self::count), to
    /// reuse a buffer use [`search_into`](Self::search_into), and to stream them
    /// without collecting use [`visit`](Self::visit).
    pub fn search(&self, query: Box3D) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.search_into(query, &mut out)?;
        Ok(out)
    }

    /// Like [`search`](Self::search), but appends into a reused buffer.
    pub fn search_into(&self, query: Box3D, out: &mut Vec<usize>) -> Result<(), StreamError> {
        out.clear();
        self.visit(query, |index| out.push(index))
    }

    /// Visit `(item index, payload blob)` for every item intersecting `query`.
    /// See [`StreamIndex2D::search_payloads_each`].
    pub fn search_payloads_each<F: FnMut(usize, &[u8])>(
        &self,
        query: Box3D,
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core.search_payloads_each(
            |record| parse_box3d(record).overlaps(query),
            |record| query.contains(parse_box3d(record)),
            visitor,
        )
    }

    /// Collect `(item index, payload blob)` for every item intersecting `query`.
    pub fn search_payloads(&self, query: Box3D) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.search_payloads_each(query, |id, blob| out.push((id, blob.to_vec())))?;
        Ok(out)
    }

    /// Stream the indices of every item whose box overlaps the region `query` —
    /// any [`Overlaps3D`] shape (e.g. a [`Frustum3D`](crate::Frustum3D)), not just
    /// a box. Subtrees outside `query` are pruned during the streamed descent.
    pub fn search_region_each<Q, F>(&self, query: &Q, visitor: F) -> Result<(), StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(usize),
    {
        self.core.visit_ids(
            |record| query.overlaps_box(parse_box3d(record)),
            |record| query.contains_box(parse_box3d(record)),
            visitor,
        )
    }

    /// Like [`search_region_each`](Self::search_region_each), but supports
    /// early exit via [`ControlFlow::Break`].
    ///
    /// As with [`try_visit`](Self::try_visit), streaming descent is
    /// level-by-level coalesced BFS: `Break` stops callback emission and
    /// `max_items` charging immediately, while `max_reads` / `max_read_bytes`
    /// still apply to the coalesced descent.
    pub fn try_search_region_each<B, Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.core.try_visit_ids(
            |record| query.overlaps_box(parse_box3d(record)),
            |record| query.contains_box(parse_box3d(record)),
            visitor,
        )
    }

    /// Collect the indices of every item whose box overlaps the region `query`.
    pub fn search_region<Q: Overlaps3D>(&self, query: &Q) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.search_region_each(query, |index| out.push(index))?;
        Ok(out)
    }

    /// Return the number of items whose box overlaps the region `query`.
    ///
    /// The region counterpart of [`count`](Self::count): it counts inside the
    /// traversal, so nothing is collected.
    pub fn count_region<Q: Overlaps3D>(&self, query: &Q) -> Result<usize, StreamError> {
        let mut count = 0usize;
        self.search_region_each(query, |_| count += 1)?;
        Ok(count)
    }

    /// Visit `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`; node-box pruning fetches only the leaves it touches.
    pub fn search_payloads_region_each<Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(usize, &[u8]),
    {
        self.core.search_payloads_each(
            |record| query.overlaps_box(parse_box3d(record)),
            |record| query.contains_box(parse_box3d(record)),
            visitor,
        )
    }

    /// Collect `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`. The owning counterpart of
    /// [`search_payloads_region_each`](Self::search_payloads_region_each).
    pub fn search_payloads_region<Q: Overlaps3D>(
        &self,
        query: &Q,
    ) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.search_payloads_region_each(query, |id, blob| out.push((id, blob.to_vec())))?;
        Ok(out)
    }

    /// Visit a [`PayloadPrefix`] for every item intersecting `query`; the 3D
    /// counterpart of [`StreamIndex2D::search_payload_prefixes_each`].
    pub fn search_payload_prefixes_each<F: FnMut(PayloadPrefix<'_>)>(
        &self,
        query: Box3D,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core.search_payload_prefixes_each(
            |record| parse_box3d(record).overlaps(query),
            |record| query.contains(parse_box3d(record)),
            prefix_len,
            visitor,
        )
    }

    /// [`search_payload_prefixes_each`](Self::search_payload_prefixes_each) for a custom
    /// [`Overlaps3D`] region.
    pub fn search_payload_prefixes_region_each<Q, F>(
        &self,
        query: &Q,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(PayloadPrefix<'_>),
    {
        self.core.search_payload_prefixes_each(
            |record| query.overlaps_box(parse_box3d(record)),
            |record| query.contains_box(parse_box3d(record)),
            prefix_len,
            visitor,
        )
    }

    /// Visit `(leaf rank, payload blob)` for an explicit set of leaf ranks; the
    /// 3D counterpart of [`StreamIndex2D::payloads_at_ranks_each`].
    pub fn payloads_at_ranks_each<F: FnMut(usize, &[u8])>(
        &self,
        leaf_ranks: &[usize],
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core.payloads_at_ranks_each(leaf_ranks, visitor)
    }
}

/// Parse one 3D box record (`[min_x, min_y, min_z, max_x, max_y, max_z]` LE f64).
fn parse_box3d(bytes: &[u8]) -> Box3D {
    Box3D::new(
        read_f64_le_unchecked(bytes, 0),
        read_f64_le_unchecked(bytes, 8),
        read_f64_le_unchecked(bytes, 16),
        read_f64_le_unchecked(bytes, 24),
        read_f64_le_unchecked(bytes, 32),
        read_f64_le_unchecked(bytes, 40),
    )
}

/// Parse one 2D `f32` box record (16 bytes), widening to `f64`. The stored f32
/// bounds were rounded outward, so the widened box is a superset and search stays
/// conservative (no misses, a few near-boundary false positives).
fn parse_box2d_f32(bytes: &[u8]) -> Box2D {
    Box2D::new(
        read_f32_le_unchecked(bytes, 0) as f64,
        read_f32_le_unchecked(bytes, 4) as f64,
        read_f32_le_unchecked(bytes, 8) as f64,
        read_f32_le_unchecked(bytes, 12) as f64,
    )
}

/// Parse one 3D `f32` box record (24 bytes), widening to `f64` (see
/// [`parse_box2d_f32`]).
fn parse_box3d_f32(bytes: &[u8]) -> Box3D {
    Box3D::new(
        read_f32_le_unchecked(bytes, 0) as f64,
        read_f32_le_unchecked(bytes, 4) as f64,
        read_f32_le_unchecked(bytes, 8) as f64,
        read_f32_le_unchecked(bytes, 12) as f64,
        read_f32_le_unchecked(bytes, 16) as f64,
        read_f32_le_unchecked(bytes, 20) as f64,
    )
}

/// Streaming reader for a compact `f32` 2D index — the bytes of
/// [`SimdIndex2DF32`](crate::SimdIndex2DF32) / [`Index2DF32`](crate::Index2DF32).
/// Half the box bytes on the wire of [`StreamIndex2D`]; results are a
/// conservative superset (the stored f32 boxes are rounded outward). Behind the
/// `stream` feature.
pub struct StreamIndex2DF32<R> {
    core: StreamCore<R>,
}

impl<R> StreamIndex2DF32<R> {
    /// Split off the reader, keeping the reusable [`StreamDirectory`]. No I/O.
    pub fn into_directory(self) -> (StreamDirectory, R) {
        let (parts, reader) = self.core.into_parts();
        (StreamDirectory { parts }, reader)
    }

    /// The lowest tree level the cached directory holds entirely, counting up
    /// from the leaves. An estimate ([`estimate_count`](Self::estimate_count),
    /// or `estimate_count_async` with the `async` feature) with a `stop_level`
    /// at or above it reads nothing. No I/O, so available for both sync and
    /// async readers.
    pub fn directory_floor(&self) -> usize {
        self.core.directory_floor()
    }

    /// Rebuild a 2D `f32` index from a cached directory and a fresh reader. No I/O.
    pub fn from_directory(dir: &StreamDirectory, reader: R) -> Result<Self, StreamError> {
        Self::from_directory_with_limits(dir, reader, StreamLimits::default())
    }

    /// [`from_directory`](Self::from_directory) with per-query [`StreamLimits`].
    pub fn from_directory_with_limits(
        dir: &StreamDirectory,
        reader: R,
        limits: StreamLimits,
    ) -> Result<Self, StreamError> {
        Ok(Self {
            core: dir.reattach(reader, limits, 2 * 2 * 4)?,
        })
    }

    /// Number of indexed items.
    pub fn num_items(&self) -> usize {
        self.core.num_items
    }

    /// Whether the index has no items.
    pub fn is_empty(&self) -> bool {
        self.core.num_items == 0
    }

    /// Packed node size of the index.
    pub fn node_size(&self) -> usize {
        self.core.node_size
    }

    /// Whether this index was written with a payload section.
    pub fn has_payload(&self) -> bool {
        self.core.has_payload()
    }

    /// Total extent of all indexed items (widened f32 root box), or `None` when
    /// empty. Costs no I/O.
    pub fn extent(&self) -> Option<Box2D> {
        if self.core.num_items == 0 {
            return None;
        }
        let root = self.core.num_nodes - 1;
        Some(parse_box2d_f32(self.core.cached_box_bytes(root)?))
    }
}

impl<R: RangeReader> StreamIndex2DF32<R> {
    /// Open and validate a 2D `f32` index from `reader`.
    pub fn open(reader: R) -> Result<Self, StreamError> {
        Self::open_with_limits(reader, StreamLimits::default())
    }

    /// Open with per-query cost [`StreamLimits`]. See
    /// [`StreamIndex2D::open_with_limits`].
    pub fn open_with_limits(reader: R, limits: StreamLimits) -> Result<Self, StreamError> {
        Ok(Self {
            core: StreamCore::open(reader, 2, 4, limits)?,
        })
    }

    /// Stream the indices of every item whose (rounded) box intersects `query`.
    pub fn visit<F: FnMut(usize)>(&self, query: Box2D, visitor: F) -> Result<(), StreamError> {
        self.core.visit_ids(
            |r| parse_box2d_f32(r).overlaps(query),
            |r| query.contains(parse_box2d_f32(r)),
            visitor,
        )
    }

    /// Like [`visit`](Self::visit), but supports early exit via
    /// [`ControlFlow::Break`].
    ///
    /// Note that streaming descent is level-by-level coalesced BFS: the
    /// matching leaf wave is fetched before callbacks run, so `Break` stops
    /// callback emission and `max_items` charging immediately while
    /// `max_reads` / `max_read_bytes` still apply to the coalesced descent.
    pub fn try_visit<B, F: FnMut(usize) -> ControlFlow<B>>(
        &self,
        query: Box2D,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError> {
        self.core.try_visit_ids(
            |r| parse_box2d_f32(r).overlaps(query),
            |r| query.contains(parse_box2d_f32(r)),
            visitor,
        )
    }

    /// Return the number of items overlapping `query`.
    ///
    /// Counts during the traversal, so no result `Vec` is built; the tree reads
    /// (and the read budget they charge) are the same as for `search`.
    pub fn count(&self, query: Box2D) -> Result<usize, StreamError> {
        let mut count = 0usize;
        self.visit(query, |_| count += 1)?;
        Ok(count)
    }

    /// Bracket and estimate how many items `query` would hit, from node boxes,
    /// without walking to the leaves. See [`Estimate`](crate::Estimate).
    ///
    /// Descends level by level like `search`, stopping at `stop_level`: a
    /// node the window contains counts whole, one it cuts at the stop level
    /// is scored by the fraction of its box inside the window. Levels the
    /// directory caches cost no reads, so with
    /// `stop_level >= directory_floor()` this is a purely local answer —
    /// the place to decide whether a query is worth its round trips before
    /// paying for them. Below the floor each level is one coalesced gather,
    /// charged to the read budget like a search.
    pub fn estimate_count(&self, query: Box2D, stop_level: usize) -> Result<Estimate, StreamError> {
        self.core.estimate(
            stop_level,
            |record| parse_box2d_f32(record).overlaps(query),
            |record| query.contains(parse_box2d_f32(record)),
            |record| box_fraction_2d(parse_box2d_f32(record), query),
        )
    }

    /// Stream the indices of every item whose (rounded) box intersects `query`.
    ///
    /// Builds a `Vec` per call: to count the hits use [`count`](Self::count), to
    /// reuse a buffer use [`search_into`](Self::search_into), and to stream them
    /// without collecting use [`visit`](Self::visit).
    pub fn search(&self, query: Box2D) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.search_into(query, &mut out)?;
        Ok(out)
    }

    /// Like [`search`](Self::search), into a reused buffer (cleared first).
    pub fn search_into(&self, query: Box2D, out: &mut Vec<usize>) -> Result<(), StreamError> {
        out.clear();
        self.visit(query, |index| out.push(index))
    }

    /// Visit `(item index, payload blob)` for every item intersecting `query`.
    pub fn search_payloads_each<F: FnMut(usize, &[u8])>(
        &self,
        query: Box2D,
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core.search_payloads_each(
            |r| parse_box2d_f32(r).overlaps(query),
            |r| query.contains(parse_box2d_f32(r)),
            visitor,
        )
    }

    /// Collect `(item index, payload blob)` for every item intersecting `query`.
    pub fn search_payloads(&self, query: Box2D) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.search_payloads_each(query, |id, blob| out.push((id, blob.to_vec())))?;
        Ok(out)
    }

    /// Stream the indices of every item whose (rounded) box overlaps the region
    /// `query` — any [`Overlaps2D`] shape. Subtrees outside `query` are pruned.
    pub fn search_region_each<Q, F>(&self, query: &Q, visitor: F) -> Result<(), StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(usize),
    {
        self.core.visit_ids(
            |record| query.overlaps_box(parse_box2d_f32(record)),
            |record| query.contains_box(parse_box2d_f32(record)),
            visitor,
        )
    }

    /// Like [`search_region_each`](Self::search_region_each), but supports
    /// early exit via [`ControlFlow::Break`].
    ///
    /// As with [`try_visit`](Self::try_visit), streaming descent is
    /// level-by-level coalesced BFS: `Break` stops callback emission and
    /// `max_items` charging immediately, while `max_reads` / `max_read_bytes`
    /// still apply to the coalesced descent.
    pub fn try_search_region_each<B, Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.core.try_visit_ids(
            |record| query.overlaps_box(parse_box2d_f32(record)),
            |record| query.contains_box(parse_box2d_f32(record)),
            visitor,
        )
    }

    /// Collect the indices of every item whose box overlaps the region `query`.
    pub fn search_region<Q: Overlaps2D>(&self, query: &Q) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.search_region_each(query, |index| out.push(index))?;
        Ok(out)
    }

    /// Return the number of items whose box overlaps the region `query`.
    ///
    /// The region counterpart of [`count`](Self::count): it counts inside the
    /// traversal, so nothing is collected.
    pub fn count_region<Q: Overlaps2D>(&self, query: &Q) -> Result<usize, StreamError> {
        let mut count = 0usize;
        self.search_region_each(query, |_| count += 1)?;
        Ok(count)
    }

    /// Visit `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`; node-box pruning fetches only the leaves it touches.
    pub fn search_payloads_region_each<Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(usize, &[u8]),
    {
        self.core.search_payloads_each(
            |record| query.overlaps_box(parse_box2d_f32(record)),
            |record| query.contains_box(parse_box2d_f32(record)),
            visitor,
        )
    }

    /// Collect `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`.
    pub fn search_payloads_region<Q: Overlaps2D>(
        &self,
        query: &Q,
    ) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.search_payloads_region_each(query, |id, blob| out.push((id, blob.to_vec())))?;
        Ok(out)
    }

    /// Visit a [`PayloadPrefix`] for every item whose (rounded) box intersects
    /// `query`; the `f32` counterpart of
    /// [`StreamIndex2D::search_payload_prefixes_each`].
    pub fn search_payload_prefixes_each<F: FnMut(PayloadPrefix<'_>)>(
        &self,
        query: Box2D,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core.search_payload_prefixes_each(
            |record| parse_box2d_f32(record).overlaps(query),
            |record| query.contains(parse_box2d_f32(record)),
            prefix_len,
            visitor,
        )
    }

    /// [`search_payload_prefixes_each`](Self::search_payload_prefixes_each) for a custom
    /// [`Overlaps2D`] region.
    pub fn search_payload_prefixes_region_each<Q, F>(
        &self,
        query: &Q,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(PayloadPrefix<'_>),
    {
        self.core.search_payload_prefixes_each(
            |record| query.overlaps_box(parse_box2d_f32(record)),
            |record| query.contains_box(parse_box2d_f32(record)),
            prefix_len,
            visitor,
        )
    }

    /// Visit `(leaf rank, payload blob)` for an explicit set of leaf ranks; the
    /// `f32` counterpart of [`StreamIndex2D::payloads_at_ranks_each`].
    pub fn payloads_at_ranks_each<F: FnMut(usize, &[u8])>(
        &self,
        leaf_ranks: &[usize],
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core.payloads_at_ranks_each(leaf_ranks, visitor)
    }
}

/// Streaming reader for a compact `f32` 3D index. The 3D counterpart of
/// [`StreamIndex2DF32`] (24-byte box record). Behind the `stream` feature.
pub struct StreamIndex3DF32<R> {
    core: StreamCore<R>,
}

impl<R> StreamIndex3DF32<R> {
    /// Split off the reader, keeping the reusable [`StreamDirectory`]. No I/O.
    pub fn into_directory(self) -> (StreamDirectory, R) {
        let (parts, reader) = self.core.into_parts();
        (StreamDirectory { parts }, reader)
    }

    /// The lowest tree level the cached directory holds entirely, counting up
    /// from the leaves. An estimate ([`estimate_count`](Self::estimate_count),
    /// or `estimate_count_async` with the `async` feature) with a `stop_level`
    /// at or above it reads nothing. No I/O, so available for both sync and
    /// async readers.
    pub fn directory_floor(&self) -> usize {
        self.core.directory_floor()
    }

    /// Rebuild a 3D `f32` index from a cached directory and a fresh reader. No I/O.
    pub fn from_directory(dir: &StreamDirectory, reader: R) -> Result<Self, StreamError> {
        Self::from_directory_with_limits(dir, reader, StreamLimits::default())
    }

    /// [`from_directory`](Self::from_directory) with per-query [`StreamLimits`].
    pub fn from_directory_with_limits(
        dir: &StreamDirectory,
        reader: R,
        limits: StreamLimits,
    ) -> Result<Self, StreamError> {
        Ok(Self {
            core: dir.reattach(reader, limits, 3 * 2 * 4)?,
        })
    }

    /// Number of indexed items.
    pub fn num_items(&self) -> usize {
        self.core.num_items
    }

    /// Whether the index has no items.
    pub fn is_empty(&self) -> bool {
        self.core.num_items == 0
    }

    /// Packed node size of the index.
    pub fn node_size(&self) -> usize {
        self.core.node_size
    }

    /// Whether this index was written with a payload section.
    pub fn has_payload(&self) -> bool {
        self.core.has_payload()
    }

    /// Total extent (widened f32 root box), or `None` when empty. Costs no I/O.
    pub fn extent(&self) -> Option<Box3D> {
        if self.core.num_items == 0 {
            return None;
        }
        let root = self.core.num_nodes - 1;
        Some(parse_box3d_f32(self.core.cached_box_bytes(root)?))
    }
}

impl<R: RangeReader> StreamIndex3DF32<R> {
    /// Open and validate a 3D `f32` index from `reader`.
    pub fn open(reader: R) -> Result<Self, StreamError> {
        Self::open_with_limits(reader, StreamLimits::default())
    }

    /// Open with per-query cost [`StreamLimits`].
    pub fn open_with_limits(reader: R, limits: StreamLimits) -> Result<Self, StreamError> {
        Ok(Self {
            core: StreamCore::open(reader, 3, 4, limits)?,
        })
    }

    /// Stream the indices of every item whose (rounded) box intersects `query`.
    pub fn visit<F: FnMut(usize)>(&self, query: Box3D, visitor: F) -> Result<(), StreamError> {
        self.core.visit_ids(
            |r| parse_box3d_f32(r).overlaps(query),
            |r| query.contains(parse_box3d_f32(r)),
            visitor,
        )
    }

    /// Like [`visit`](Self::visit), but supports early exit via
    /// [`ControlFlow::Break`].
    ///
    /// Note that streaming descent is level-by-level coalesced BFS: the
    /// matching leaf wave is fetched before callbacks run, so `Break` stops
    /// callback emission and `max_items` charging immediately while
    /// `max_reads` / `max_read_bytes` still apply to the coalesced descent.
    pub fn try_visit<B, F: FnMut(usize) -> ControlFlow<B>>(
        &self,
        query: Box3D,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError> {
        self.core.try_visit_ids(
            |r| parse_box3d_f32(r).overlaps(query),
            |r| query.contains(parse_box3d_f32(r)),
            visitor,
        )
    }

    /// Return the number of items overlapping `query`.
    ///
    /// Counts during the traversal, so no result `Vec` is built; the tree reads
    /// (and the read budget they charge) are the same as for `search`.
    pub fn count(&self, query: Box3D) -> Result<usize, StreamError> {
        let mut count = 0usize;
        self.visit(query, |_| count += 1)?;
        Ok(count)
    }

    /// Bracket and estimate how many items `query` would hit, from node boxes,
    /// without walking to the leaves. See [`Estimate`](crate::Estimate).
    ///
    /// Descends level by level like `search`, stopping at `stop_level`: a
    /// node the window contains counts whole, one it cuts at the stop level
    /// is scored by the fraction of its box inside the window. Levels the
    /// directory caches cost no reads, so with
    /// `stop_level >= directory_floor()` this is a purely local answer —
    /// the place to decide whether a query is worth its round trips before
    /// paying for them. Below the floor each level is one coalesced gather,
    /// charged to the read budget like a search.
    pub fn estimate_count(&self, query: Box3D, stop_level: usize) -> Result<Estimate, StreamError> {
        self.core.estimate(
            stop_level,
            |record| parse_box3d_f32(record).overlaps(query),
            |record| query.contains(parse_box3d_f32(record)),
            |record| box_fraction_3d(parse_box3d_f32(record), query),
        )
    }

    /// Stream the indices of every item whose (rounded) box intersects `query`.
    ///
    /// Builds a `Vec` per call: to count the hits use [`count`](Self::count), to
    /// reuse a buffer use [`search_into`](Self::search_into), and to stream them
    /// without collecting use [`visit`](Self::visit).
    pub fn search(&self, query: Box3D) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.search_into(query, &mut out)?;
        Ok(out)
    }

    /// Like [`search`](Self::search), into a reused buffer (cleared first).
    pub fn search_into(&self, query: Box3D, out: &mut Vec<usize>) -> Result<(), StreamError> {
        out.clear();
        self.visit(query, |index| out.push(index))
    }

    /// Visit `(item index, payload blob)` for every item intersecting `query`.
    pub fn search_payloads_each<F: FnMut(usize, &[u8])>(
        &self,
        query: Box3D,
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core.search_payloads_each(
            |r| parse_box3d_f32(r).overlaps(query),
            |r| query.contains(parse_box3d_f32(r)),
            visitor,
        )
    }

    /// Collect `(item index, payload blob)` for every item intersecting `query`.
    pub fn search_payloads(&self, query: Box3D) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.search_payloads_each(query, |id, blob| out.push((id, blob.to_vec())))?;
        Ok(out)
    }

    /// Stream the indices of every item whose (rounded) box overlaps the region
    /// `query` — any [`Overlaps3D`] shape. Subtrees outside `query` are pruned.
    pub fn search_region_each<Q, F>(&self, query: &Q, visitor: F) -> Result<(), StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(usize),
    {
        self.core.visit_ids(
            |record| query.overlaps_box(parse_box3d_f32(record)),
            |record| query.contains_box(parse_box3d_f32(record)),
            visitor,
        )
    }

    /// Like [`search_region_each`](Self::search_region_each), but supports
    /// early exit via [`ControlFlow::Break`].
    ///
    /// As with [`try_visit`](Self::try_visit), streaming descent is
    /// level-by-level coalesced BFS: `Break` stops callback emission and
    /// `max_items` charging immediately, while `max_reads` / `max_read_bytes`
    /// still apply to the coalesced descent.
    pub fn try_search_region_each<B, Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.core.try_visit_ids(
            |record| query.overlaps_box(parse_box3d_f32(record)),
            |record| query.contains_box(parse_box3d_f32(record)),
            visitor,
        )
    }

    /// Collect the indices of every item whose box overlaps the region `query`.
    pub fn search_region<Q: Overlaps3D>(&self, query: &Q) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.search_region_each(query, |index| out.push(index))?;
        Ok(out)
    }

    /// Return the number of items whose box overlaps the region `query`.
    ///
    /// The region counterpart of [`count`](Self::count): it counts inside the
    /// traversal, so nothing is collected.
    pub fn count_region<Q: Overlaps3D>(&self, query: &Q) -> Result<usize, StreamError> {
        let mut count = 0usize;
        self.search_region_each(query, |_| count += 1)?;
        Ok(count)
    }

    /// Visit `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`; node-box pruning fetches only the leaves it touches.
    pub fn search_payloads_region_each<Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(usize, &[u8]),
    {
        self.core.search_payloads_each(
            |record| query.overlaps_box(parse_box3d_f32(record)),
            |record| query.contains_box(parse_box3d_f32(record)),
            visitor,
        )
    }

    /// Collect `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`.
    pub fn search_payloads_region<Q: Overlaps3D>(
        &self,
        query: &Q,
    ) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.search_payloads_region_each(query, |id, blob| out.push((id, blob.to_vec())))?;
        Ok(out)
    }

    /// Visit a [`PayloadPrefix`] for every item whose (rounded) box intersects
    /// `query`; the `f32` 3D counterpart of
    /// [`StreamIndex2D::search_payload_prefixes_each`].
    pub fn search_payload_prefixes_each<F: FnMut(PayloadPrefix<'_>)>(
        &self,
        query: Box3D,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core.search_payload_prefixes_each(
            |record| parse_box3d_f32(record).overlaps(query),
            |record| query.contains(parse_box3d_f32(record)),
            prefix_len,
            visitor,
        )
    }

    /// [`search_payload_prefixes_each`](Self::search_payload_prefixes_each) for a custom
    /// [`Overlaps3D`] region.
    pub fn search_payload_prefixes_region_each<Q, F>(
        &self,
        query: &Q,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(PayloadPrefix<'_>),
    {
        self.core.search_payload_prefixes_each(
            |record| query.overlaps_box(parse_box3d_f32(record)),
            |record| query.contains_box(parse_box3d_f32(record)),
            prefix_len,
            visitor,
        )
    }

    /// Visit `(leaf rank, payload blob)` for an explicit set of leaf ranks; the
    /// `f32` 3D counterpart of [`StreamIndex2D::payloads_at_ranks_each`].
    pub fn payloads_at_ranks_each<F: FnMut(usize, &[u8])>(
        &self,
        leaf_ranks: &[usize],
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core.payloads_at_ranks_each(leaf_ranks, visitor)
    }
}

#[cfg(test)]
mod tests;
