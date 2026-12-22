use super::*;

const MIB: usize = 1 << 20;

fn index() -> crate::Index2D {
    let mut b = Index2DBuilder::new(3);
    for (x, y) in [(0., 0.), (1., 5.), (2., 0.)] {
        b.add(Box2D::new(x, y, x + 0.25, y + 0.25));
    }
    b.finish().unwrap()
}
fn file(lengths: [usize; 3], pfix: bool) -> Vec<u8> {
    let index = index();
    let bodies: Vec<_> = lengths
        .iter()
        .enumerate()
        .map(|(i, &len)| vec![i as u8; len])
        .collect();
    let writer = index.serialize().payloads(&bodies);
    if pfix {
        writer.payload_prefix_len(8).to_bytes().unwrap()
    } else {
        writer.to_bytes().unwrap()
    }
}

fn edges() -> Box2D {
    Box2D::new(-1., -1., 3., 0.5)
}

fn limits() -> StreamLimits {
    StreamLimits {
        coalesce_gap_bytes: Some(4096),
        payload_body_gap_bytes: Some(4096),
        ..Default::default()
    }
}

fn open(bytes: Vec<u8>, limits: StreamLimits) -> StreamIndex2D<LogReader> {
    let s = StreamIndex2D::open_with_limits(
        LogReader {
            inner: bytes,
            log: Default::default(),
        },
        limits,
    )
    .unwrap();
    s.core.reader.log.borrow_mut().clear();
    s
}

#[test]
fn direct_ranges() {
    for (gap, skipped, lengths) in [
        (None, MIB, vec![32, MIB + 128]),
        (Some(4096), MIB, vec![32, 64, 64]),
        (Some(4096), 4096, vec![32, 4224]),
        (Some(4096), 4097, vec![32, 64, 64]),
        (Some(0), 0, vec![32, 128]),
    ] {
        let s = open(
            file([64, skipped, 64], false),
            StreamLimits {
                payload_body_gap_bytes: gap,
                ..limits()
            },
        );
        assert_eq!(
            s.search_payloads(edges()).unwrap(),
            vec![(0, vec![0; 64]), (2, vec![2; 64])]
        );
        let log = s.core.reader.log.borrow();
        assert_eq!(log.iter().map(|r| r.1).collect::<Vec<_>>(), lengths);
        if log.len() == 3 {
            let base = s.core.payload.as_ref().unwrap().blobs_start;
            assert_eq!(&log[1..], &[(base, 64), (base + 64 + skipped as u64, 64)]);
        }
    }
}

#[test]
fn empty_and_adjacent() {
    let s = open(
        file([0, 8, 0], false),
        StreamLimits {
            payload_body_gap_bytes: Some(0),
            ..limits()
        },
    );
    assert_eq!(
        s.search_payloads(edges()).unwrap(),
        vec![(0, vec![]), (2, vec![])]
    );
    s.core.reader.log.borrow_mut().clear();
    assert_eq!(
        s.search_payloads(Box2D::new(-1., -1., 3., 6.)).unwrap(),
        vec![(0, vec![]), (1, vec![1; 8]), (2, vec![])]
    );
    assert_eq!(s.core.reader.log.borrow().len(), 2);
}

#[test]
fn physical_limits() {
    let bytes = file([64, MIB, 64], false);
    let aligned = StreamLimits {
        align_bytes: Some(4096),
        ..limits()
    };
    let s = open(bytes.clone(), aligned);
    assert_eq!(s.search_payloads(edges()).unwrap().len(), 2);
    let total = s
        .core
        .reader
        .log
        .borrow()
        .iter()
        .map(|r| r.1)
        .sum::<usize>();
    assert!((161..=3 * 4096).contains(&total));
    for policy in [
        StreamLimits {
            max_reads: Some(2),
            ..limits()
        },
        StreamLimits {
            max_read_bytes: Some(159),
            ..limits()
        },
        StreamLimits {
            max_read_bytes: Some(total as u64 - 1),
            ..aligned
        },
    ] {
        assert!(matches!(
            open(bytes.clone(), policy).search_payloads(edges()),
            Err(StreamError::LimitExceeded)
        ));
    }
}

#[cfg(feature = "async")]
#[test]
fn compare_query_io() {
    use pollster::block_on;
    let direct = file([64, MIB, 64], false);
    let fixed = index()
        .serialize()
        .records(80, &[7; 240])
        .to_bytes()
        .unwrap();
    for (bytes, policy, prefix, expected) in [
        (
            direct.clone(),
            StreamLimits::default(),
            false,
            (MIB + 160, 2, 2),
        ),
        (direct.clone(), limits(), false, (160, 3, 2)),
        (
            direct.clone(),
            StreamLimits {
                max_concurrent_reads: std::num::NonZeroUsize::new(1),
                ..limits()
            },
            false,
            (160, 3, 3),
        ),
        (file([64, MIB, 64], true), limits(), true, (216, 5, 4)),
        (fixed, limits(), false, (240, 1, 1)),
    ] {
        let s = open(bytes.clone(), policy);
        let mut hits = Vec::new();
        let mut ranks = Vec::new();
        if prefix {
            s.search_payload_prefixes_each(edges(), 8, |p| ranks.push(p.leaf_rank))
                .unwrap();
            s.payloads_at_ranks_each(&ranks, |rank, b| hits.push((rank, b.to_vec())))
                .unwrap();
        } else {
            hits = s.search_payloads(edges()).unwrap();
        }
        let log = s.core.reader.log.borrow();
        let reader = WaveReader {
            inner: bytes,
            waves: Default::default(),
        };
        let a = block_on(StreamIndex2D::open_with_limits_async(reader, policy)).unwrap();
        a.core.reader.waves.set(0);
        let mut actual = Vec::new();
        if prefix {
            ranks.clear();
            block_on(a.visit_payload_prefixes_async(edges(), 8, |p| ranks.push(p.leaf_rank)))
                .unwrap();
            block_on(
                a.visit_payloads_at_ranks_async(&ranks, |rank, b| actual.push((rank, b.to_vec()))),
            )
            .unwrap();
        } else {
            actual = block_on(a.search_payloads_async(edges())).unwrap();
        }
        assert_eq!(hits, actual);
        assert_eq!(hits.len(), 2);
        let io = (
            log.iter().map(|r| r.1).sum::<usize>(),
            log.len(),
            a.core.reader.waves.get(),
        );
        eprintln!("ranges {log:?}, bytes/reads/waves {io:?}");
        assert_eq!(io, expected);
    }
}

#[cfg(feature = "async")]
#[test]
fn batch_limit_applies_to_selected_bodies() {
    use pollster::block_on;
    let direct = file([64, MIB, 64], false);
    let (dir, _) = open_slice(direct.clone()).into_directory();
    for cap in [127, 128] {
        let reader = AsyncLogReader {
            inner: direct.clone(),
            log: Default::default(),
        };
        let a = StreamIndex2D::from_directory_with_limits(
            &dir,
            reader,
            StreamLimits {
                max_batch_bytes: Some(cap),
                ..limits()
            },
        )
        .unwrap();
        let result = block_on(a.search_payloads_async(edges()));
        let log = a.core.reader.log.borrow();
        if cap == 127 {
            assert!(matches!(result, Err(StreamError::LimitExceeded)));
            assert_eq!(log.len(), 1);
        } else {
            assert_eq!(result.unwrap(), vec![(0, vec![0; 64]), (2, vec![2; 64])]);
            assert_eq!(log.iter().map(|r| r.1).collect::<Vec<_>>(), [32, 64, 64]);
        }
    }
}

#[test]
fn malformed_selected_span_is_rejected_before_body_io() {
    let mut bytes = file([64, 128, 64], false);
    let s = open_slice(bytes.clone());
    let at = s.core.payload.as_ref().unwrap().offsets_start as usize + 8;
    bytes[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    let s = open(bytes, limits());
    assert!(matches!(
        s.search_payloads(edges()),
        Err(StreamError::Format(LoadError::InvalidTree))
    ));
    assert_eq!(s.core.reader.log.borrow().len(), 1);
}
