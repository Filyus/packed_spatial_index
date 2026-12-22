use super::StreamError;

/// Upper bound on how many nodes the open-time "directory" prefetch caches.
///
/// The tree is stored leaves-first with the root last, so the upper levels form
/// a contiguous suffix of the box section. We cache levels from the top down
/// while their combined node count stays within this budget; queries then reach
/// those levels with zero I/O and stream only the levels below. 8192 nodes is a
/// few hundred KiB of boxes — small to hold, yet enough to cover every level
/// above the leaves for indexes into the millions of items.
const DIRECTORY_NODE_BUDGET: usize = 8192;

/// Default for [`StreamLimits::coalesce_gap_bytes`]: records whose byte gap is no
/// larger than this are fetched in a single read. Coalescing trades a little
/// re-read for far fewer round trips, which dominates on high-latency (e.g. HTTP)
/// sources. A caller on a remote source can raise the limit to collapse more.
pub(super) const COALESCE_GAP_BYTES: u64 = 4096;

/// Per-query cost limits for a streaming index.
///
/// All fields are optional; `None` is unbounded (the default). The caller picks
/// values to fit its environment — for example a Cloudflare Worker bounds reads
/// by its subrequest limit and bytes/items by its memory budget. A query that
/// would exceed any limit aborts with [`StreamError::LimitExceeded`] instead of
/// running unbounded over a broad window.
///
/// The struct is `#[non_exhaustive]`, so build one from [`Default`] and assign
/// the fields you care about; a later release can then add a limit without
/// breaking callers.
///
/// ```
/// # use packed_spatial_index::StreamLimits;
/// let mut limits = StreamLimits::default();
/// limits.max_reads = Some(64);
/// limits.coalesce_gap_bytes = Some(256 * 1024);
/// ```
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct StreamLimits {
    /// Maximum number of range reads a single query may issue.
    pub max_reads: Option<usize>,
    /// Maximum total bytes a single query may read.
    pub max_read_bytes: Option<u64>,
    /// Maximum number of items a single query may return.
    pub max_items: Option<usize>,
    /// Open-time only: how many bytes the cached upper-level directory may use.
    /// `None` keeps the small built-in default; raising it caches more (or all)
    /// internal levels, so descent costs fewer round-trips per query — trade
    /// memory for latency where memory is plentiful (e.g. a serverless isolate).
    /// Read once at `open`; ignored by `from_directory` and by per-query cost
    /// checks.
    pub directory_budget_bytes: Option<u64>,
    /// Max byte gap between two records (tree nodes or payload blobs) still
    /// fetched in one read. `None` keeps the small built-in default. Raising it
    /// over-reads the gaps to collapse round-trips, which dominates latency on a
    /// remote source: a wider window is a strong win there and pure waste on a
    /// local file. Bounded by `max_read_bytes`, so a broad query still aborts
    /// rather than over-reading unbounded.
    pub coalesce_gap_bytes: Option<u64>,
    /// Direct variable-width payload queries only: after reading the offset
    /// table, group bodies by the actual byte gap between them. A gap equal
    /// to this limit still joins. Zero joins touching bodies. None preserves
    /// one body read per offset-table run. Independent of the offset-table
    /// limit, fixed records, prefix scans and explicit rank reads. Applied
    /// before block alignment. Use max_read_bytes to bound total I/O.
    pub payload_body_gap_bytes: Option<u64>,
    /// Max byte gap between two payload *prefixes* still fetched in one read,
    /// for the prefix-visiting queries. `None` keeps the built-in default of
    /// `prefix_len`, which never skips more than one prefix worth of bytes and
    /// therefore never merges once bodies exceed `2 * prefix_len` — right for a
    /// local file, where a read is nearly free, and catastrophic over object
    /// storage, where it becomes one request per match. Raise it to buy those
    /// requests back by reading the bodies in between. Still capped by
    /// [`coalesce_gap_bytes`](Self::coalesce_gap_bytes) and charged against
    /// [`max_read_bytes`](Self::max_read_bytes).
    pub prefix_coalesce_gap_bytes: Option<u64>,
    /// Open-time only: size of the speculative first read. `None` keeps the
    /// built-in 16 KiB. One read of the file's head usually holds the
    /// superblock, the chunk directory and the `TREE` descriptor (and all of a
    /// small file) and the rest is located at once: an async cold open costs
    /// two dependent round trips instead of one per step. A source whose length is unknown and shorter than the head
    /// falls back to reading the superblock alone. `Some(0)` reads only the
    /// superblock first. Ignored by `from_directory` and by per-query checks.
    pub open_head_bytes: Option<u64>,
    /// Round every query read out to whole blocks of this many bytes (e.g.
    /// 16 or 64 KiB), so a caching proxy in front of the source (a CDN, nginx
    /// `slice`) sees the same few range keys from every query instead of a new
    /// key per byte span. Reads that land in the same block are merged into one.
    /// `None` (the default) or `Some(0)` reads exact ranges. It costs bytes (up
    /// to a block per read) and saves reads only where runs share a block; keep
    /// the block small, since it is charged against `max_read_bytes` like any
    /// read. Open-time reads are unaffected.
    pub align_bytes: Option<u64>,
    /// Async only: maximum combined byte lengths of the range buffers in one
    /// open or query wave. Aligned queries count both merged blocks and the
    /// unaligned copies returned to the traversal. Checked before allocating
    /// those buffers or starting any reads in this wave. Excludes metadata,
    /// previous waves, traversal state, reader internals and collected results.
    #[cfg(feature = "async")]
    pub max_batch_bytes: Option<usize>,
    /// Async only: bound outstanding reader futures per open or query.
    /// A wave is issued in groups of at most this size, waiting for each
    /// group before starting the next. None issues the entire wave together.
    /// Does not reduce the space needed to hold the completed wave.
    #[cfg(feature = "async")]
    pub max_concurrent_reads: Option<std::num::NonZeroUsize>,
}

/// Running per-query cost counters checked against [`StreamLimits`].
pub(super) struct Budget {
    limits: StreamLimits,
    reads: usize,
    bytes: u64,
    items: usize,
    /// The last block-aligned span a sync query fetched with
    /// [`StreamLimits::align_bytes`] set: the next read of the same query is
    /// served from it where it overlaps. Queries read their runs in ascending
    /// order, so this one span catches reads that share a block.
    pub(super) last_block: Option<(u64, Vec<u8>)>,
}

impl Budget {
    pub(super) fn new(limits: StreamLimits) -> Self {
        Self {
            limits,
            reads: 0,
            bytes: 0,
            items: 0,
            last_block: None,
        }
    }

    /// Account for one read of `len` bytes; call before issuing it so an
    /// over-budget read is never performed.
    pub(super) fn charge_read(&mut self, len: usize) -> Result<(), StreamError> {
        self.reads = self
            .reads
            .checked_add(1)
            .ok_or(StreamError::LimitExceeded)?;
        self.bytes = self
            .bytes
            .checked_add(len as u64)
            .ok_or(StreamError::LimitExceeded)?;
        if self.limits.max_reads.is_some_and(|m| self.reads > m)
            || self.limits.max_read_bytes.is_some_and(|m| self.bytes > m)
        {
            return Err(StreamError::LimitExceeded);
        }
        Ok(())
    }

    /// Account for one returned item; call before emitting it.
    pub(super) fn charge_item(&mut self) -> Result<(), StreamError> {
        self.items += 1;
        if self.limits.max_items.is_some_and(|m| self.items > m) {
            return Err(StreamError::LimitExceeded);
        }
        Ok(())
    }
}

/// Node count the directory may cache: the caller's byte budget divided by the
/// per-node cache cost, or the small built-in default when unset. Per-node cost
/// is the box record plus 8 bytes for the separate SoA index (0 interleaved).
pub(super) fn directory_node_budget(
    limits: &StreamLimits,
    box_stride: usize,
    interleaved: bool,
) -> usize {
    match limits.directory_budget_bytes {
        Some(bytes) => {
            let per_node = (box_stride + if interleaved { 0 } else { 8 }).max(1) as u64;
            (bytes / per_node).min(usize::MAX as u64) as usize
        }
        None => DIRECTORY_NODE_BUDGET,
    }
}
