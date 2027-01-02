use std::io;
use std::ops::ControlFlow;

use crate::estimate::{Estimate, box_fraction_2d, box_fraction_3d};
use crate::geometry::{Box2D, Box3D, Overlaps2D, Overlaps3D};
use crate::persistence::{FileMetadata, SUPERBLOCK_LEN};

use super::core::{
    EstimateMachine, EstimateStep, TraverseMachine, TraverseStep, emit_leaf_ids, emit_leaf_ids_try,
};
use super::directory::{
    parse_superblock_dir_span, parse_tree_container_plan, write_tree_container_header,
};
use super::limits::{Budget, COALESCE_GAP_BYTES};
use super::metadata::{MetadataStep, plan_metadata};
use super::open::{OpenBytes, OpenStep, head_len, plan_open};
use super::payload::{PayloadsMachine, PrefixesMachine, RankPayloadsMachine, WaveMachine};
use super::planner::{AlignedPlan, GatherBatch, apply_gather_run, plan_aligned};
use super::{
    PayloadPrefix, StreamCore, StreamError, StreamIndex2D, StreamIndex2DF32, StreamIndex3D,
    StreamIndex3DF32, StreamLimits, parse_box2d, parse_box2d_f32, parse_box3d, parse_box3d_f32,
};

#[cfg(test)]
mod tests;

// ---- Async streaming (behind the `async` feature) ----
//
// Thin async I/O driver over the shared sans-IO traversal, estimation, and
// payload state machines in `core.rs`, `open.rs`, and `payload.rs`. Each wave
// of independent byte ranges is checked before allocation and issued
// concurrently by default. A concurrency cap splits it into sequential
// groups. Predicates and callbacks stay synchronous.

/// Async counterpart of [`RangeReader`](super::RangeReader): read a byte range,
/// returning a future.
///
/// Implement this to query an index that lives behind async I/O — an HTTP range
/// request from WebAssembly, an object-storage `get(range)` in an edge worker.
/// The returned futures need not be `Send` (edge/browser executors are
/// single-threaded). See [`RangeReader`](super::RangeReader) for the sync
/// analogue and an HTTP implementation sketch.
#[cfg(feature = "async")]
#[allow(async_fn_in_trait, clippy::len_without_is_empty)]
pub trait AsyncRangeReader {
    /// Read exactly `buf.len()` bytes starting at `offset`.
    async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()>;

    /// Total length in bytes, if known.
    fn len(&self) -> Option<u64> {
        None
    }
}

/// Async counterpart of [`read_tree_container`](super::read_tree_container):
/// read only the `TREE` chunk (and optional `AGGR` chunk) into a standalone
/// PSINDEX container, skipping payload, prefix, and metadata chunks.
///
/// When both `TREE` and `AGGR` are present, they are fetched concurrently.
pub async fn read_tree_container_async<R: AsyncRangeReader>(
    reader: &R,
) -> Result<Vec<u8>, StreamError> {
    let file_len = reader.len();
    let mut head = [0u8; SUPERBLOCK_LEN];
    reader.read_exact_at(0, &mut head).await?;
    let (dir_len, dir_end) = parse_superblock_dir_span(&head, file_len)?;
    let mut dir = vec![0u8; dir_len];
    reader
        .read_exact_at(SUPERBLOCK_LEN as u64, &mut dir)
        .await?;

    let plan = parse_tree_container_plan(&dir, dir_end, file_len)?;
    let mut out = vec![0u8; plan.total_len];
    write_tree_container_header(&mut out, &plan);
    if let Some((aggr_off, aggr_len, aggr_out, _)) = plan.aggr {
        let (tree_slice, aggr_slice) = if plan.tree_out < aggr_out {
            let (left, right) = out.split_at_mut(aggr_out);
            (
                &mut left[plan.tree_out..plan.tree_out + plan.tree_len],
                &mut right[..aggr_len],
            )
        } else {
            let (left, right) = out.split_at_mut(plan.tree_out);
            (
                &mut right[..plan.tree_len],
                &mut left[aggr_out..aggr_out + aggr_len],
            )
        };
        futures_util::future::try_join_all([
            reader.read_exact_at(plan.tree_off, tree_slice),
            reader.read_exact_at(aggr_off, aggr_slice),
        ])
        .await?;
    } else {
        reader
            .read_exact_at(
                plan.tree_off,
                &mut out[plan.tree_out..plan.tree_out + plan.tree_len],
            )
            .await?;
    }
    Ok(out)
}

/// Async counterpart of [`read_metadata_from`](super::read_metadata_from):
/// read the descriptive metadata of a serialized index through an
/// [`AsyncRangeReader`], without loading the file.
///
/// The reads and the limits are the same as in the sync version. In addition,
/// [`max_batch_bytes`](StreamLimits::max_batch_bytes) bounds the head and the
/// following read, each on its own.
pub async fn read_metadata_from_async<R: AsyncRangeReader>(
    reader: &R,
    limits: StreamLimits,
) -> Result<FileMetadata, StreamError> {
    let file_len = reader.len();
    let mut budget = Budget::new(limits);
    let mut bytes = OpenBytes::default();

    let len = head_len(&limits, file_len);
    buffer_bytes(&[(0, len)], 0, limits.max_batch_bytes)?;
    budget.charge_read(len)?;
    let mut head = vec![0u8; len];
    match reader.read_exact_at(0, &mut head).await {
        Ok(()) => {}
        // See the sync version: a short source of unknown length.
        Err(e)
            if e.kind() == io::ErrorKind::UnexpectedEof
                && file_len.is_none()
                && len > SUPERBLOCK_LEN =>
        {
            head.truncate(SUPERBLOCK_LEN);
            budget.charge_read(SUPERBLOCK_LEN)?;
            reader.read_exact_at(0, &mut head).await?;
        }
        Err(e) => return Err(e.into()),
    }
    bytes.insert(0, head);

    loop {
        match plan_metadata(&bytes, &limits, file_len)? {
            MetadataStep::Read(reads) => {
                for &(_, len) in &reads {
                    budget.charge_read(len)?;
                }
                let bufs = read_wave(reader, &reads, limits, None).await?;
                for (&(offset, _), buf) in reads.iter().zip(bufs) {
                    bytes.insert(offset, buf);
                }
            }
            MetadataStep::Ready(metadata) => return Ok(metadata),
        }
    }
}

/// Validate lengths before constructing any byte buffers. In particular a
/// single Vec cannot hold more than isize::MAX bytes, even with no limit.
fn buffer_bytes(
    reads: &[(u64, usize)],
    initial: usize,
    limit: Option<usize>,
) -> Result<usize, StreamError> {
    let mut total = initial;
    for &(offset, len) in reads {
        offset
            .checked_add(len as u64)
            .ok_or(StreamError::LimitExceeded)?;
        total = total.checked_add(len).ok_or(StreamError::LimitExceeded)?;
        if len > isize::MAX as usize || limit.is_some_and(|max| total > max) {
            return Err(StreamError::LimitExceeded);
        }
    }
    Ok(total)
}

/// Open uses the same driver, without query alignment or cumulative I/O charges.
/// Validate the entire wave before issuing even the first concurrency group.
async fn read_wave<R: AsyncRangeReader>(
    reader: &R,
    reads: &[(u64, usize)],
    limits: StreamLimits,
    query: Option<(&mut Budget, u64)>,
) -> Result<Vec<Vec<u8>>, StreamError> {
    let logical = buffer_bytes(reads, 0, limits.max_batch_bytes)?;
    let aligned = match (&query, limits.align_bytes) {
        (Some((_, end)), Some(block)) if block > 0 => Some(plan_aligned(reads, block, *end)?),
        _ => None,
    };
    let physical = if let Some(plan) = &aligned {
        buffer_bytes(&plan.fetches, logical, limits.max_batch_bytes)?;
        plan.fetches.as_slice()
    } else {
        reads
    };
    if let Some((budget, _)) = query {
        for &(_, len) in physical {
            if len > 0 {
                budget.charge_read(len)?;
            }
        }
    }
    let mut buffers: Vec<_> = physical.iter().map(|&(_, len)| vec![0u8; len]).collect();
    let width = limits.max_concurrent_reads.map_or(usize::MAX, |n| n.get());
    for (ranges, group) in physical.chunks(width).zip(buffers.chunks_mut(width)) {
        let pending = ranges
            .iter()
            .zip(group)
            .filter(|(_, buf)| !buf.is_empty())
            .map(|(&(offset, _), buf)| reader.read_exact_at(offset, buf));
        futures_util::future::try_join_all(pending).await?;
    }
    let Some(AlignedPlan { place, .. }) = aligned else {
        return Ok(buffers);
    };
    Ok(reads
        .iter()
        .zip(place)
        .map(|(&(_, len), (at, within))| {
            if len == 0 {
                Vec::new()
            } else {
                buffers[at][within..within + len].to_vec()
            }
        })
        .collect())
}

#[cfg(feature = "async")]
impl<R: AsyncRangeReader> StreamCore<R> {
    /// Async mirror of [`open`](StreamCore::open) over the same [`plan_open`],
    /// except that each batch of reads is issued concurrently and the variable
    /// payload's total length is fetched speculatively with the descriptors:
    /// a cold open is the head plus one batch.
    async fn open_async(
        reader: R,
        dimensions: usize,
        coord_bytes: usize,
        limits: StreamLimits,
    ) -> Result<Self, StreamError> {
        let file_len = reader.len();
        let mut bytes = OpenBytes::default();
        let len = head_len(&limits, file_len);
        buffer_bytes(&[(0, len)], 0, limits.max_batch_bytes)?;
        let mut head = vec![0u8; len];
        match reader.read_exact_at(0, &mut head).await {
            Ok(()) => bytes.insert(0, head),
            // See the sync `open`: a short source of unknown length.
            Err(e)
                if e.kind() == io::ErrorKind::UnexpectedEof
                    && file_len.is_none()
                    && head.len() > SUPERBLOCK_LEN =>
            {
                head.truncate(SUPERBLOCK_LEN);
                reader.read_exact_at(0, &mut head).await?;
                bytes.insert(0, head);
            }
            Err(e) => return Err(e.into()),
        }
        let gap = limits.coalesce_gap_bytes.unwrap_or(COALESCE_GAP_BYTES);
        loop {
            match plan_open(
                &mut bytes,
                dimensions,
                coord_bytes,
                &limits,
                file_len,
                gap,
                true,
            )? {
                OpenStep::Read(reads) => {
                    let bufs = read_wave(&reader, &reads, limits, None).await?;
                    for (&(offset, _), buf) in reads.iter().zip(bufs) {
                        bytes.insert(offset, buf);
                    }
                }
                OpenStep::Ready(layout) => return Ok(Self::from_layout(*layout, reader, limits)),
            }
        }
    }

    async fn read_batch_async(
        &self,
        reads: &[(u64, usize)],
        budget: &mut Budget,
    ) -> Result<Vec<Vec<u8>>, StreamError> {
        read_wave(
            &self.reader,
            reads,
            self.limits,
            Some((budget, self.data_end)),
        )
        .await
    }

    /// Execute one planned gather wave concurrently (`try_join_all`).
    async fn run_gather_async(
        &self,
        batch: GatherBatch<'_>,
        budget: &mut Budget,
    ) -> Result<(), StreamError> {
        let reads: Vec<(u64, usize)> = batch.runs.iter().map(|run| (run.offset, run.len)).collect();
        let bufs = self.read_batch_async(&reads, budget).await?;
        for (run, buf) in batch.runs.iter().zip(&bufs) {
            apply_gather_run(batch.out, run, buf, batch.stride);
        }
        Ok(())
    }

    /// Execute a sans-IO [`WaveMachine`], issuing each wave's reads concurrently.
    async fn run_waves_async<M: WaveMachine<F>, F>(
        &self,
        mut machine: M,
        budget: &mut Budget,
        mut emit: F,
    ) -> Result<(), StreamError> {
        let mut reads = Vec::new();
        while machine.next_wave(&mut reads, budget, &mut emit)? {
            if reads.iter().all(|&(_, len)| len == 0) {
                for i in 0..reads.len() {
                    machine.feed_read(i, &[], budget, &mut emit)?;
                }
            } else {
                let bufs = self.read_batch_async(&reads, budget).await?;
                for (i, buf) in bufs.iter().enumerate() {
                    machine.feed_read(i, buf, budget, &mut emit)?;
                }
            }
        }
        Ok(())
    }

    /// Descend the tree level by level via [`TraverseMachine`], returning the
    /// surviving leaf positions and gathered index bytes, or `None` if empty.
    async fn traverse_leaves_async<O, C>(
        &self,
        overlaps: O,
        contains: C,
        budget: &mut Budget,
    ) -> Result<Option<(Vec<usize>, Vec<u8>)>, StreamError>
    where
        O: Fn(&[u8]) -> bool,
        C: Fn(&[u8]) -> bool,
    {
        let mut machine = TraverseMachine::new(self, overlaps, contains);
        let found = loop {
            match machine.step()? {
                TraverseStep::Gather(batch) => self.run_gather_async(batch, budget).await?,
                TraverseStep::Leaves => break true,
                TraverseStep::Empty => break false,
            }
        };
        if !found {
            return Ok(None);
        }
        Ok(Some(machine.into_leaves()))
    }

    /// Async counterpart of [`visit_ids`](StreamCore::visit_ids).
    pub(crate) async fn visit_ids_async<O, C, F>(
        &self,
        overlaps: O,
        contains: C,
        emit: F,
    ) -> Result<(), StreamError>
    where
        O: Fn(&[u8]) -> bool,
        C: Fn(&[u8]) -> bool,
        F: FnMut(usize),
    {
        let mut budget = Budget::new(self.limits);
        let Some((survivors, indices)) = self
            .traverse_leaves_async(overlaps, contains, &mut budget)
            .await?
        else {
            return Ok(());
        };
        emit_leaf_ids(&survivors, &indices, self.num_items, &mut budget, emit)
    }

    pub(crate) async fn try_visit_ids_async<B, O, C, F>(
        &self,
        overlaps: O,
        contains: C,
        emit: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        O: Fn(&[u8]) -> bool,
        C: Fn(&[u8]) -> bool,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut budget = Budget::new(self.limits);
        let Some((survivors, indices)) = self
            .traverse_leaves_async(overlaps, contains, &mut budget)
            .await?
        else {
            return Ok(ControlFlow::Continue(()));
        };
        emit_leaf_ids_try(&survivors, &indices, self.num_items, &mut budget, emit)
    }

    /// Async counterpart of [`search_payloads_each`](StreamCore::search_payloads_each).
    pub(crate) async fn search_payloads_each_async<O, C, F>(
        &self,
        overlaps: O,
        contains: C,
        emit: F,
    ) -> Result<(), StreamError>
    where
        O: Fn(&[u8]) -> bool,
        C: Fn(&[u8]) -> bool,
        F: FnMut(usize, &[u8]),
    {
        let section = self.payload.as_ref().ok_or(StreamError::NoPayload)?;
        let mut budget = Budget::new(self.limits);
        let Some((survivors, indices)) = self
            .traverse_leaves_async(overlaps, contains, &mut budget)
            .await?
        else {
            return Ok(());
        };
        let machine = PayloadsMachine::new(
            section,
            &survivors,
            &indices,
            self.num_items,
            self.coalesce_gap(),
            self.limits.payload_body_gap_bytes,
        );
        self.run_waves_async(machine, &mut budget, emit).await
    }

    async fn visit_payload_prefixes_async<O, C, F>(
        &self,
        overlaps: O,
        contains: C,
        prefix_len: usize,
        emit: F,
    ) -> Result<(), StreamError>
    where
        O: Fn(&[u8]) -> bool,
        C: Fn(&[u8]) -> bool,
        F: FnMut(PayloadPrefix<'_>),
    {
        let section = self.payload.as_ref().ok_or(StreamError::NoPayload)?;
        let mut budget = Budget::new(self.limits);
        let Some((survivors, indices)) = self
            .traverse_leaves_async(overlaps, contains, &mut budget)
            .await?
        else {
            return Ok(());
        };
        let machine = PrefixesMachine::new(
            section,
            self.prefix.as_ref(),
            &survivors,
            &indices,
            prefix_len,
            self.num_items,
            self.coalesce_gap(),
            self.prefix_coalesce_gap(prefix_len),
        );
        self.run_waves_async(machine, &mut budget, emit).await
    }

    async fn visit_payloads_at_ranks_async<F>(
        &self,
        leaf_ranks: &[usize],
        emit: F,
    ) -> Result<(), StreamError>
    where
        F: FnMut(usize, &[u8]),
    {
        let section = self.payload.as_ref().ok_or(StreamError::NoPayload)?;
        let machine =
            RankPayloadsMachine::new(section, leaf_ranks, self.num_items, self.coalesce_gap())?;
        let mut budget = Budget::new(self.limits);
        self.run_waves_async(machine, &mut budget, emit).await
    }

    /// Async counterpart of [`estimate`](StreamCore::estimate): drives the same
    /// [`EstimateMachine`] with concurrent per-level gathers below the
    /// directory floor.
    pub(crate) async fn estimate_async<O, C, Fr>(
        &self,
        stop_level: usize,
        overlaps: O,
        contains: C,
        fraction: Fr,
    ) -> Result<Estimate, StreamError>
    where
        O: Fn(&[u8]) -> bool,
        C: Fn(&[u8]) -> bool,
        Fr: Fn(&[u8]) -> f64,
    {
        let mut budget = Budget::new(self.limits);
        let mut machine = EstimateMachine::new(self, stop_level, overlaps, contains, fraction);
        loop {
            match machine.step()? {
                EstimateStep::Gather(batch) => self.run_gather_async(batch, &mut budget).await?,
                EstimateStep::Done(out) => return Ok(out),
            }
        }
    }
}

/// Streaming reader for a 2D `f64` index over async I/O. Mirrors
/// [`StreamIndex2D`]; use it when reads return futures (e.g. browser / edge
/// worker). Behind the `async` feature.
#[cfg(feature = "async")]
impl<R: AsyncRangeReader> StreamIndex2D<R> {
    /// Open and validate a 2D `f64` index from an async `reader`.
    pub async fn open_async(reader: R) -> Result<Self, StreamError> {
        Self::open_with_limits_async(reader, StreamLimits::default()).await
    }

    /// Open from an async `reader` with per-query [`StreamLimits`]. See
    /// [`StreamIndex2D::open_with_limits`].
    pub async fn open_with_limits_async(
        reader: R,
        limits: StreamLimits,
    ) -> Result<Self, StreamError> {
        Ok(Self {
            core: StreamCore::open_async(reader, 2, 8, limits).await?,
        })
    }

    /// Stream the indices of every item whose box intersects `query`.
    pub async fn search_async(&self, query: Box2D) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.core
            .visit_ids_async(
                |r| parse_box2d(r).overlaps(query),
                |r| query.contains(parse_box2d(r)),
                |id| out.push(id),
            )
            .await?;
        Ok(out)
    }

    /// Return the number of items overlapping `query`, counted without
    /// collecting them.
    pub async fn count_async(&self, query: Box2D) -> Result<usize, StreamError> {
        self.count_region_async(&query).await
    }

    /// Async mirror of [`estimate_count`](Self::estimate_count): bracket and
    /// estimate how many items `query` would hit, from node boxes, stopping at
    /// `stop_level`. With `stop_level >= directory_floor()` nothing is read, so
    /// a worker can decide whether a query is worth its round trips first.
    pub async fn estimate_count_async(
        &self,
        query: Box2D,
        stop_level: usize,
    ) -> Result<Estimate, StreamError> {
        self.core
            .estimate_async(
                stop_level,
                |record| parse_box2d(record).overlaps(query),
                |record| query.contains(parse_box2d(record)),
                |record| box_fraction_2d(parse_box2d(record), query),
            )
            .await
    }

    /// Stream `(item index, payload blob)` for every item intersecting `query`.
    pub async fn search_payloads_async(
        &self,
        query: Box2D,
    ) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.core
            .search_payloads_each_async(
                |r| parse_box2d(r).overlaps(query),
                |r| query.contains(parse_box2d(r)),
                |id, blob| out.push((id, blob.to_vec())),
            )
            .await?;
        Ok(out)
    }

    /// Stream the indices of every item whose box overlaps the region `query` —
    /// any [`Overlaps2D`] shape, not just a box.
    pub async fn visit_region_async<Q, F>(&self, query: &Q, visitor: F) -> Result<(), StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(usize),
    {
        self.core
            .visit_ids_async(
                |r| query.overlaps_box(parse_box2d(r)),
                |r| query.contains_box(parse_box2d(r)),
                visitor,
            )
            .await
    }

    /// Like [`visit_region_async`](Self::visit_region_async), but supports
    /// early exit via [`ControlFlow::Break`].
    ///
    /// Streaming descent is level-by-level coalesced BFS: `Break` stops
    /// callback emission and `max_items` charging immediately, while
    /// `max_reads` / `max_read_bytes` still apply to the coalesced descent.
    pub async fn try_visit_region_async<B, Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.core
            .try_visit_ids_async(
                |r| query.overlaps_box(parse_box2d(r)),
                |r| query.contains_box(parse_box2d(r)),
                visitor,
            )
            .await
    }

    /// Stream indices intersecting `query` asynchronously with early exit via
    /// [`ControlFlow::Break`].
    ///
    /// Streaming descent is level-by-level coalesced BFS: `Break` stops
    /// callback emission and `max_items` charging immediately, while
    /// `max_reads` / `max_read_bytes` still apply to the coalesced descent.
    pub async fn try_visit_async<B, F>(
        &self,
        query: Box2D,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.core
            .try_visit_ids_async(
                |r| parse_box2d(r).overlaps(query),
                |r| query.contains(parse_box2d(r)),
                visitor,
            )
            .await
    }

    /// Collect the indices of every item whose box overlaps the region `query`.
    pub async fn search_region_async<Q: Overlaps2D>(
        &self,
        query: &Q,
    ) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.visit_region_async(query, |index| out.push(index))
            .await?;
        Ok(out)
    }

    /// Return the number of items whose box overlaps the region `query`.
    pub async fn count_region_async<Q: Overlaps2D>(&self, query: &Q) -> Result<usize, StreamError> {
        let mut count = 0usize;
        self.visit_region_async(query, |_| count += 1).await?;
        Ok(count)
    }

    /// Visit `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`.
    pub async fn visit_payloads_region_async<Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(usize, &[u8]),
    {
        self.core
            .search_payloads_each_async(
                |r| query.overlaps_box(parse_box2d(r)),
                |r| query.contains_box(parse_box2d(r)),
                visitor,
            )
            .await
    }

    /// Collect `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`.
    pub async fn search_payloads_region_async<Q: Overlaps2D>(
        &self,
        query: &Q,
    ) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.visit_payloads_region_async(query, |id, blob| out.push((id, blob.to_vec())))
            .await?;
        Ok(out)
    }

    /// Async counterpart of [`StreamIndex2D::search_payload_prefixes_each`].
    pub async fn visit_payload_prefixes_async<F: FnMut(PayloadPrefix<'_>)>(
        &self,
        query: Box2D,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core
            .visit_payload_prefixes_async(
                |record| parse_box2d(record).overlaps(query),
                |record| query.contains(parse_box2d(record)),
                prefix_len,
                visitor,
            )
            .await
    }

    /// Async counterpart of [`StreamIndex2D::search_payload_prefixes_region_each`].
    pub async fn visit_payload_prefixes_region_async<Q, F>(
        &self,
        query: &Q,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(PayloadPrefix<'_>),
    {
        self.core
            .visit_payload_prefixes_async(
                |record| query.overlaps_box(parse_box2d(record)),
                |record| query.contains_box(parse_box2d(record)),
                prefix_len,
                visitor,
            )
            .await
    }

    /// Async counterpart of [`StreamIndex2D::payloads_at_ranks_each`].
    pub async fn visit_payloads_at_ranks_async<F: FnMut(usize, &[u8])>(
        &self,
        leaf_ranks: &[usize],
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core
            .visit_payloads_at_ranks_async(leaf_ranks, visitor)
            .await
    }

    /// Whether this index was written with a payload section.
    pub fn has_payload_async(&self) -> bool {
        self.core.has_payload()
    }
}

/// Streaming reader for a 3D `f64` index over async I/O. See [`StreamIndex2D`]'s
/// async methods. Behind the `async` feature.
#[cfg(feature = "async")]
impl<R: AsyncRangeReader> StreamIndex3D<R> {
    /// Open and validate a 3D `f64` index from an async `reader`.
    pub async fn open_async(reader: R) -> Result<Self, StreamError> {
        Self::open_with_limits_async(reader, StreamLimits::default()).await
    }

    /// Open from an async `reader` with per-query [`StreamLimits`].
    pub async fn open_with_limits_async(
        reader: R,
        limits: StreamLimits,
    ) -> Result<Self, StreamError> {
        Ok(Self {
            core: StreamCore::open_async(reader, 3, 8, limits).await?,
        })
    }

    /// Stream the indices of every item whose box intersects `query`.
    pub async fn search_async(&self, query: Box3D) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.core
            .visit_ids_async(
                |r| parse_box3d(r).overlaps(query),
                |r| query.contains(parse_box3d(r)),
                |id| out.push(id),
            )
            .await?;
        Ok(out)
    }

    /// Return the number of items overlapping `query`, counted without
    /// collecting them.
    pub async fn count_async(&self, query: Box3D) -> Result<usize, StreamError> {
        self.count_region_async(&query).await
    }

    /// Async mirror of [`estimate_count`](Self::estimate_count): bracket and
    /// estimate how many items `query` would hit, from node boxes, stopping at
    /// `stop_level`. With `stop_level >= directory_floor()` nothing is read, so
    /// a worker can decide whether a query is worth its round trips first.
    pub async fn estimate_count_async(
        &self,
        query: Box3D,
        stop_level: usize,
    ) -> Result<Estimate, StreamError> {
        self.core
            .estimate_async(
                stop_level,
                |record| parse_box3d(record).overlaps(query),
                |record| query.contains(parse_box3d(record)),
                |record| box_fraction_3d(parse_box3d(record), query),
            )
            .await
    }

    /// Stream `(item index, payload blob)` for every item intersecting `query`.
    pub async fn search_payloads_async(
        &self,
        query: Box3D,
    ) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.core
            .search_payloads_each_async(
                |r| parse_box3d(r).overlaps(query),
                |r| query.contains(parse_box3d(r)),
                |id, blob| out.push((id, blob.to_vec())),
            )
            .await?;
        Ok(out)
    }

    /// Stream the indices of every item whose box overlaps the region `query` —
    /// any [`Overlaps3D`] shape, not just a box.
    pub async fn visit_region_async<Q, F>(&self, query: &Q, visitor: F) -> Result<(), StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(usize),
    {
        self.core
            .visit_ids_async(
                |r| query.overlaps_box(parse_box3d(r)),
                |r| query.contains_box(parse_box3d(r)),
                visitor,
            )
            .await
    }

    /// Like [`visit_region_async`](Self::visit_region_async), but supports
    /// early exit via [`ControlFlow::Break`].
    ///
    /// Streaming descent is level-by-level coalesced BFS: `Break` stops
    /// callback emission and `max_items` charging immediately, while
    /// `max_reads` / `max_read_bytes` still apply to the coalesced descent.
    pub async fn try_visit_region_async<B, Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.core
            .try_visit_ids_async(
                |r| query.overlaps_box(parse_box3d(r)),
                |r| query.contains_box(parse_box3d(r)),
                visitor,
            )
            .await
    }

    /// Stream indices intersecting `query` asynchronously with early exit via
    /// [`ControlFlow::Break`].
    ///
    /// Streaming descent is level-by-level coalesced BFS: `Break` stops
    /// callback emission and `max_items` charging immediately, while
    /// `max_reads` / `max_read_bytes` still apply to the coalesced descent.
    pub async fn try_visit_async<B, F>(
        &self,
        query: Box3D,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.core
            .try_visit_ids_async(
                |r| parse_box3d(r).overlaps(query),
                |r| query.contains(parse_box3d(r)),
                visitor,
            )
            .await
    }

    /// Collect the indices of every item whose box overlaps the region `query`.
    pub async fn search_region_async<Q: Overlaps3D>(
        &self,
        query: &Q,
    ) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.visit_region_async(query, |index| out.push(index))
            .await?;
        Ok(out)
    }

    /// Return the number of items whose box overlaps the region `query`.
    pub async fn count_region_async<Q: Overlaps3D>(&self, query: &Q) -> Result<usize, StreamError> {
        let mut count = 0usize;
        self.visit_region_async(query, |_| count += 1).await?;
        Ok(count)
    }

    /// Visit `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`.
    pub async fn visit_payloads_region_async<Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(usize, &[u8]),
    {
        self.core
            .search_payloads_each_async(
                |r| query.overlaps_box(parse_box3d(r)),
                |r| query.contains_box(parse_box3d(r)),
                visitor,
            )
            .await
    }

    /// Collect `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`.
    pub async fn search_payloads_region_async<Q: Overlaps3D>(
        &self,
        query: &Q,
    ) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.visit_payloads_region_async(query, |id, blob| out.push((id, blob.to_vec())))
            .await?;
        Ok(out)
    }

    /// Async counterpart of [`StreamIndex3D::search_payload_prefixes_each`].
    pub async fn visit_payload_prefixes_async<F: FnMut(PayloadPrefix<'_>)>(
        &self,
        query: Box3D,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core
            .visit_payload_prefixes_async(
                |record| parse_box3d(record).overlaps(query),
                |record| query.contains(parse_box3d(record)),
                prefix_len,
                visitor,
            )
            .await
    }

    /// Async counterpart of [`StreamIndex3D::search_payload_prefixes_region_each`].
    pub async fn visit_payload_prefixes_region_async<Q, F>(
        &self,
        query: &Q,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(PayloadPrefix<'_>),
    {
        self.core
            .visit_payload_prefixes_async(
                |record| query.overlaps_box(parse_box3d(record)),
                |record| query.contains_box(parse_box3d(record)),
                prefix_len,
                visitor,
            )
            .await
    }

    /// Async counterpart of [`StreamIndex3D::payloads_at_ranks_each`].
    pub async fn visit_payloads_at_ranks_async<F: FnMut(usize, &[u8])>(
        &self,
        leaf_ranks: &[usize],
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core
            .visit_payloads_at_ranks_async(leaf_ranks, visitor)
            .await
    }

    /// Whether this index was written with a payload section.
    pub fn has_payload_async(&self) -> bool {
        self.core.has_payload()
    }
}

/// Async streaming reader for a compact `f32` 2D index. Mirrors
/// [`StreamIndex2DF32`]'s sync methods over async I/O. Behind the `async` feature.
#[cfg(feature = "async")]
impl<R: AsyncRangeReader> StreamIndex2DF32<R> {
    /// Open and validate a 2D `f32` index from an async `reader`.
    pub async fn open_async(reader: R) -> Result<Self, StreamError> {
        Self::open_with_limits_async(reader, StreamLimits::default()).await
    }

    /// Open from an async `reader` with per-query [`StreamLimits`].
    pub async fn open_with_limits_async(
        reader: R,
        limits: StreamLimits,
    ) -> Result<Self, StreamError> {
        Ok(Self {
            core: StreamCore::open_async(reader, 2, 4, limits).await?,
        })
    }

    /// Stream the indices of every item whose (rounded) box intersects `query`.
    pub async fn search_async(&self, query: Box2D) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.core
            .visit_ids_async(
                |r| parse_box2d_f32(r).overlaps(query),
                |r| query.contains(parse_box2d_f32(r)),
                |id| out.push(id),
            )
            .await?;
        Ok(out)
    }

    /// Return the number of items overlapping `query`, counted without
    /// collecting them.
    pub async fn count_async(&self, query: Box2D) -> Result<usize, StreamError> {
        self.count_region_async(&query).await
    }

    /// Async mirror of [`estimate_count`](Self::estimate_count): bracket and
    /// estimate how many items `query` would hit, from node boxes, stopping at
    /// `stop_level`. With `stop_level >= directory_floor()` nothing is read, so
    /// a worker can decide whether a query is worth its round trips first.
    pub async fn estimate_count_async(
        &self,
        query: Box2D,
        stop_level: usize,
    ) -> Result<Estimate, StreamError> {
        self.core
            .estimate_async(
                stop_level,
                |record| parse_box2d_f32(record).overlaps(query),
                |record| query.contains(parse_box2d_f32(record)),
                |record| box_fraction_2d(parse_box2d_f32(record), query),
            )
            .await
    }

    /// Stream `(item index, payload blob)` for every item intersecting `query`.
    pub async fn search_payloads_async(
        &self,
        query: Box2D,
    ) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.core
            .search_payloads_each_async(
                |r| parse_box2d_f32(r).overlaps(query),
                |r| query.contains(parse_box2d_f32(r)),
                |id, blob| out.push((id, blob.to_vec())),
            )
            .await?;
        Ok(out)
    }

    /// Stream the indices of every item whose (rounded) box overlaps the region
    /// `query` — any [`Overlaps2D`] shape.
    pub async fn visit_region_async<Q, F>(&self, query: &Q, visitor: F) -> Result<(), StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(usize),
    {
        self.core
            .visit_ids_async(
                |r| query.overlaps_box(parse_box2d_f32(r)),
                |r| query.contains_box(parse_box2d_f32(r)),
                visitor,
            )
            .await
    }

    /// Like [`visit_region_async`](Self::visit_region_async), but supports
    /// early exit via [`ControlFlow::Break`].
    ///
    /// Streaming descent is level-by-level coalesced BFS: `Break` stops
    /// callback emission and `max_items` charging immediately, while
    /// `max_reads` / `max_read_bytes` still apply to the coalesced descent.
    pub async fn try_visit_region_async<B, Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.core
            .try_visit_ids_async(
                |r| query.overlaps_box(parse_box2d_f32(r)),
                |r| query.contains_box(parse_box2d_f32(r)),
                visitor,
            )
            .await
    }

    /// Stream indices intersecting `query` asynchronously with early exit via
    /// [`ControlFlow::Break`].
    ///
    /// Streaming descent is level-by-level coalesced BFS: `Break` stops
    /// callback emission and `max_items` charging immediately, while
    /// `max_reads` / `max_read_bytes` still apply to the coalesced descent.
    pub async fn try_visit_async<B, F>(
        &self,
        query: Box2D,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.core
            .try_visit_ids_async(
                |r| parse_box2d_f32(r).overlaps(query),
                |r| query.contains(parse_box2d_f32(r)),
                visitor,
            )
            .await
    }

    /// Collect the indices of every item whose box overlaps the region `query`.
    pub async fn search_region_async<Q: Overlaps2D>(
        &self,
        query: &Q,
    ) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.visit_region_async(query, |index| out.push(index))
            .await?;
        Ok(out)
    }

    /// Return the number of items whose box overlaps the region `query`.
    pub async fn count_region_async<Q: Overlaps2D>(&self, query: &Q) -> Result<usize, StreamError> {
        let mut count = 0usize;
        self.visit_region_async(query, |_| count += 1).await?;
        Ok(count)
    }

    /// Visit `(item index, payload blob)` for every item whose (rounded) box
    /// overlaps the region `query`.
    pub async fn visit_payloads_region_async<Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(usize, &[u8]),
    {
        self.core
            .search_payloads_each_async(
                |r| query.overlaps_box(parse_box2d_f32(r)),
                |r| query.contains_box(parse_box2d_f32(r)),
                visitor,
            )
            .await
    }

    /// Collect `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`.
    pub async fn search_payloads_region_async<Q: Overlaps2D>(
        &self,
        query: &Q,
    ) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.visit_payloads_region_async(query, |id, blob| out.push((id, blob.to_vec())))
            .await?;
        Ok(out)
    }

    /// Async counterpart of [`StreamIndex2DF32::search_payload_prefixes_each`].
    pub async fn visit_payload_prefixes_async<F: FnMut(PayloadPrefix<'_>)>(
        &self,
        query: Box2D,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core
            .visit_payload_prefixes_async(
                |record| parse_box2d_f32(record).overlaps(query),
                |record| query.contains(parse_box2d_f32(record)),
                prefix_len,
                visitor,
            )
            .await
    }

    /// Async counterpart of [`StreamIndex2DF32::search_payload_prefixes_region_each`].
    pub async fn visit_payload_prefixes_region_async<Q, F>(
        &self,
        query: &Q,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps2D,
        F: FnMut(PayloadPrefix<'_>),
    {
        self.core
            .visit_payload_prefixes_async(
                |record| query.overlaps_box(parse_box2d_f32(record)),
                |record| query.contains_box(parse_box2d_f32(record)),
                prefix_len,
                visitor,
            )
            .await
    }

    /// Async counterpart of [`StreamIndex2DF32::payloads_at_ranks_each`].
    pub async fn visit_payloads_at_ranks_async<F: FnMut(usize, &[u8])>(
        &self,
        leaf_ranks: &[usize],
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core
            .visit_payloads_at_ranks_async(leaf_ranks, visitor)
            .await
    }

    /// Whether this index was written with a payload section.
    pub fn has_payload_async(&self) -> bool {
        self.core.has_payload()
    }
}

/// Async streaming reader for a compact `f32` 3D index. See
/// [`StreamIndex2DF32`]'s async methods. Behind the `async` feature.
#[cfg(feature = "async")]
impl<R: AsyncRangeReader> StreamIndex3DF32<R> {
    /// Open and validate a 3D `f32` index from an async `reader`.
    pub async fn open_async(reader: R) -> Result<Self, StreamError> {
        Self::open_with_limits_async(reader, StreamLimits::default()).await
    }

    /// Open from an async `reader` with per-query [`StreamLimits`].
    pub async fn open_with_limits_async(
        reader: R,
        limits: StreamLimits,
    ) -> Result<Self, StreamError> {
        Ok(Self {
            core: StreamCore::open_async(reader, 3, 4, limits).await?,
        })
    }

    /// Stream the indices of every item whose (rounded) box intersects `query`.
    pub async fn search_async(&self, query: Box3D) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.core
            .visit_ids_async(
                |r| parse_box3d_f32(r).overlaps(query),
                |r| query.contains(parse_box3d_f32(r)),
                |id| out.push(id),
            )
            .await?;
        Ok(out)
    }

    /// Return the number of items overlapping `query`, counted without
    /// collecting them.
    pub async fn count_async(&self, query: Box3D) -> Result<usize, StreamError> {
        self.count_region_async(&query).await
    }

    /// Async mirror of [`estimate_count`](Self::estimate_count): bracket and
    /// estimate how many items `query` would hit, from node boxes, stopping at
    /// `stop_level`. With `stop_level >= directory_floor()` nothing is read, so
    /// a worker can decide whether a query is worth its round trips first.
    pub async fn estimate_count_async(
        &self,
        query: Box3D,
        stop_level: usize,
    ) -> Result<Estimate, StreamError> {
        self.core
            .estimate_async(
                stop_level,
                |record| parse_box3d_f32(record).overlaps(query),
                |record| query.contains(parse_box3d_f32(record)),
                |record| box_fraction_3d(parse_box3d_f32(record), query),
            )
            .await
    }

    /// Stream `(item index, payload blob)` for every item intersecting `query`.
    pub async fn search_payloads_async(
        &self,
        query: Box3D,
    ) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.core
            .search_payloads_each_async(
                |r| parse_box3d_f32(r).overlaps(query),
                |r| query.contains(parse_box3d_f32(r)),
                |id, blob| out.push((id, blob.to_vec())),
            )
            .await?;
        Ok(out)
    }

    /// Stream the indices of every item whose (rounded) box overlaps the region
    /// `query` — any [`Overlaps3D`] shape.
    pub async fn visit_region_async<Q, F>(&self, query: &Q, visitor: F) -> Result<(), StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(usize),
    {
        self.core
            .visit_ids_async(
                |r| query.overlaps_box(parse_box3d_f32(r)),
                |r| query.contains_box(parse_box3d_f32(r)),
                visitor,
            )
            .await
    }

    /// Like [`visit_region_async`](Self::visit_region_async), but supports
    /// early exit via [`ControlFlow::Break`].
    ///
    /// Streaming descent is level-by-level coalesced BFS: `Break` stops
    /// callback emission and `max_items` charging immediately, while
    /// `max_reads` / `max_read_bytes` still apply to the coalesced descent.
    pub async fn try_visit_region_async<B, Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.core
            .try_visit_ids_async(
                |r| query.overlaps_box(parse_box3d_f32(r)),
                |r| query.contains_box(parse_box3d_f32(r)),
                visitor,
            )
            .await
    }

    /// Stream indices intersecting `query` asynchronously with early exit via
    /// [`ControlFlow::Break`].
    ///
    /// Streaming descent is level-by-level coalesced BFS: `Break` stops
    /// callback emission and `max_items` charging immediately, while
    /// `max_reads` / `max_read_bytes` still apply to the coalesced descent.
    pub async fn try_visit_async<B, F>(
        &self,
        query: Box3D,
        visitor: F,
    ) -> Result<ControlFlow<B>, StreamError>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        self.core
            .try_visit_ids_async(
                |r| parse_box3d_f32(r).overlaps(query),
                |r| query.contains(parse_box3d_f32(r)),
                visitor,
            )
            .await
    }

    /// Collect the indices of every item whose box overlaps the region `query`.
    pub async fn search_region_async<Q: Overlaps3D>(
        &self,
        query: &Q,
    ) -> Result<Vec<usize>, StreamError> {
        let mut out = Vec::new();
        self.visit_region_async(query, |index| out.push(index))
            .await?;
        Ok(out)
    }

    /// Return the number of items whose box overlaps the region `query`.
    pub async fn count_region_async<Q: Overlaps3D>(&self, query: &Q) -> Result<usize, StreamError> {
        let mut count = 0usize;
        self.visit_region_async(query, |_| count += 1).await?;
        Ok(count)
    }

    /// Visit `(item index, payload blob)` for every item whose (rounded) box
    /// overlaps the region `query`.
    pub async fn visit_payloads_region_async<Q, F>(
        &self,
        query: &Q,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(usize, &[u8]),
    {
        self.core
            .search_payloads_each_async(
                |r| query.overlaps_box(parse_box3d_f32(r)),
                |r| query.contains_box(parse_box3d_f32(r)),
                visitor,
            )
            .await
    }

    /// Collect `(item index, payload blob)` for every item whose box overlaps the
    /// region `query`.
    pub async fn search_payloads_region_async<Q: Overlaps3D>(
        &self,
        query: &Q,
    ) -> Result<Vec<(usize, Vec<u8>)>, StreamError> {
        let mut out = Vec::new();
        self.visit_payloads_region_async(query, |id, blob| out.push((id, blob.to_vec())))
            .await?;
        Ok(out)
    }

    /// Async counterpart of [`StreamIndex3DF32::search_payload_prefixes_each`].
    pub async fn visit_payload_prefixes_async<F: FnMut(PayloadPrefix<'_>)>(
        &self,
        query: Box3D,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core
            .visit_payload_prefixes_async(
                |record| parse_box3d_f32(record).overlaps(query),
                |record| query.contains(parse_box3d_f32(record)),
                prefix_len,
                visitor,
            )
            .await
    }

    /// Async counterpart of [`StreamIndex3DF32::search_payload_prefixes_region_each`].
    pub async fn visit_payload_prefixes_region_async<Q, F>(
        &self,
        query: &Q,
        prefix_len: usize,
        visitor: F,
    ) -> Result<(), StreamError>
    where
        Q: Overlaps3D,
        F: FnMut(PayloadPrefix<'_>),
    {
        self.core
            .visit_payload_prefixes_async(
                |record| query.overlaps_box(parse_box3d_f32(record)),
                |record| query.contains_box(parse_box3d_f32(record)),
                prefix_len,
                visitor,
            )
            .await
    }

    /// Async counterpart of [`StreamIndex3DF32::payloads_at_ranks_each`].
    pub async fn visit_payloads_at_ranks_async<F: FnMut(usize, &[u8])>(
        &self,
        leaf_ranks: &[usize],
        visitor: F,
    ) -> Result<(), StreamError> {
        self.core
            .visit_payloads_at_ranks_async(leaf_ranks, visitor)
            .await
    }

    /// Whether this index was written with a payload section.
    pub fn has_payload_async(&self) -> bool {
        self.core.has_payload()
    }
}
