use super::*;
use pollster::block_on;
use std::{cell::Cell, future::poll_fn, task::Poll};

#[derive(Default)]
struct Probe {
    calls: Cell<usize>,
    active: Cell<usize>,
    peak: Cell<usize>,
    fail: Cell<bool>,
}

struct InFlight<'a>(&'a Cell<usize>);
impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() - 1);
    }
}

impl AsyncRangeReader for Probe {
    async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.calls.set(self.calls.get() + 1);
        self.active.set(self.active.get() + 1);
        let _guard = InFlight(&self.active);
        self.peak.set(self.peak.get().max(self.active.get()));
        let mut pending = true;
        poll_fn(|cx| {
            if std::mem::take(&mut pending) {
                cx.waker().wake_by_ref();
                Poll::Pending
            } else {
                Poll::Ready(())
            }
        })
        .await;
        if self.fail.get() {
            return Err(io::Error::other("injected"));
        }
        for (i, v) in buf.iter_mut().enumerate() {
            *v = (offset + i as u64) as u8;
        }
        Ok(())
    }
}

async fn batch(
    probe: &Probe,
    reads: &[(u64, usize)],
    limits: StreamLimits,
) -> Result<Vec<Vec<u8>>, StreamError> {
    let mut budget = Budget::new(limits);
    read_wave(probe, reads, limits, Some((&mut budget, 65536))).await
}

#[test]
fn bounded_wave_preserves_order_and_drops_pending_reads() {
    let mut reads: Vec<_> = (0..2048).rev().map(|i| (i * 32 + 2, 3)).collect();
    reads.push((0, 0));
    for align_bytes in [None, Some(16)] {
        let limits = StreamLimits {
            align_bytes,
            max_concurrent_reads: std::num::NonZeroUsize::new(5),
            ..Default::default()
        };
        let probe = Probe::default();
        let output = block_on(batch(&probe, &reads, limits)).unwrap();
        assert_eq!(probe.calls.get(), 2048);
        assert_eq!(probe.peak.get(), 5);
        assert_eq!(probe.active.get(), 0);
        for (buf, &(offset, len)) in output.iter().zip(&reads) {
            assert_eq!(
                *buf,
                (0..len)
                    .map(|i| (offset + i as u64) as u8)
                    .collect::<Vec<_>>()
            );
        }
        let mut future = Box::pin(batch(&probe, &reads, limits));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(future.as_mut().poll(&mut cx).is_pending());
        assert_eq!(probe.active.get(), 5);
        drop(future);
        assert_eq!(probe.active.get(), 0);
        probe.fail.set(true);
        assert!(matches!(
            block_on(batch(&probe, &reads, limits)),
            Err(StreamError::Io(_))
        ));
        assert_eq!(probe.active.get(), 0);
    }
}

#[test]
fn aligned_blocks_and_copies_share_the_limit() {
    let probe = Probe::default();
    let reads = [(7, 2), (2, 3), (0, 0)];
    let mut limits = StreamLimits {
        align_bytes: Some(16),
        max_read_bytes: Some(16),
        max_reads: Some(1),
        max_batch_bytes: Some(20),
        ..Default::default()
    };
    assert!(matches!(
        block_on(batch(&probe, &reads, limits)),
        Err(StreamError::LimitExceeded)
    ));
    assert_eq!(probe.calls.get(), 0);
    limits.max_batch_bytes = Some(21);
    assert_eq!(
        block_on(batch(&probe, &reads, limits)).unwrap(),
        [vec![7, 8], vec![2, 3, 4], vec![]]
    );
    assert_eq!(probe.calls.get(), 1);
}

#[test]
fn overflow_and_late_budget_failure_do_no_io() {
    let probe = Probe::default();
    for align_bytes in [None, Some(16)] {
        let limits = StreamLimits {
            align_bytes,
            max_reads: Some(1),
            ..Default::default()
        };
        for reads in [
            &[(0, 1), (32, 1)][..],
            &[(u64::MAX, 1)],
            &[(0, usize::MAX)],
            &[(0, isize::MAX as usize); 3],
        ] {
            assert!(matches!(
                block_on(batch(&probe, reads, limits)),
                Err(StreamError::LimitExceeded)
            ));
        }
    }
    let limits = StreamLimits {
        max_batch_bytes: Some(31),
        ..Default::default()
    };
    assert!(matches!(
        block_on(read_wave(&probe, &[(0, 32)], limits, None)),
        Err(StreamError::LimitExceeded)
    ));
    assert_eq!(probe.calls.get(), 0);
}
