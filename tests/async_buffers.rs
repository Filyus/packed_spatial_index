//! One test in its own process so the allocation counter sees no parallel tests.
#![cfg(feature = "async")]
use packed_spatial_index::{
    AsyncRangeReader, Box2D, Index2DBuilder, StreamError, StreamIndex2D, StreamLimits,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Meter;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: Meter = Meter;

// SAFETY: every request is forwarded unchanged to the same system allocator.
// The lock-free counters do not allocate or unwind.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller supplies a valid nonzero layout.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            PEAK.fetch_max(
                LIVE.fetch_add(layout.size(), Relaxed)
                    .wrapping_add(layout.size()),
                Relaxed,
            );
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        // SAFETY: ptr came from System with this exact layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct Reader<'a> {
    data: &'a [u8],
    calls: &'a Cell<usize>,
}

impl AsyncRangeReader for Reader<'_> {
    async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.calls.set(self.calls.get() + 1);
        let start = offset as usize;
        buf.copy_from_slice(&self.data[start..start + buf.len()]);
        Ok(())
    }
    fn len(&self) -> Option<u64> {
        Some(self.data.len() as u64)
    }
}

#[test]
fn rejected_wave_never_allocates_its_bodies() {
    const N: usize = 2048;
    const SIZE: usize = 4096;
    let mut builder = Index2DBuilder::new(N);
    for i in 0..N {
        let x = i as f64;
        builder.add(Box2D::new(x, 0., x + 0.5, 1.));
    }
    let file = builder
        .finish()
        .unwrap()
        .to_bytes_with_payloads(&vec![[42u8; SIZE]; N])
        .unwrap();
    let ranks: Vec<_> = (0..N).collect();
    let calls = Cell::new(0);
    let mut limits = StreamLimits::default();
    limits.max_batch_bytes = Some(31);
    let opening = pollster::block_on(StreamIndex2D::open_with_limits_async(
        Reader {
            data: &file,
            calls: &calls,
        },
        limits,
    ));
    assert!(matches!(opening, Err(StreamError::LimitExceeded)));
    assert_eq!(calls.get(), 0);
    for alignment in [None, Some(8192)] {
        let calls = Cell::new(0);
        let mut limits = StreamLimits::default();
        limits.align_bytes = alignment;
        limits.coalesce_gap_bytes = Some(0);
        limits.max_read_bytes = Some((N * SIZE - 1) as u64);
        let index = pollster::block_on(StreamIndex2D::open_with_limits_async(
            Reader {
                data: &file,
                calls: &calls,
            },
            limits,
        ))
        .unwrap();
        calls.set(0);
        let base = LIVE.load(Relaxed);
        PEAK.store(base, Relaxed);
        let result =
            pollster::block_on(index.visit_payloads_at_ranks_async(&ranks, |_, _| panic!()));
        let peak = PEAK.load(Relaxed) - base;
        eprintln!("alignment={alignment:?} peak={peak}");
        assert!(matches!(result, Err(StreamError::LimitExceeded)));
        assert_eq!(calls.get(), 0);
        assert!(
            peak < 1024 * 1024,
            "allocated {peak} bytes for a rejected wave"
        );
    }
}
