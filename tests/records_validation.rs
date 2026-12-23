use packed_spatial_index::{
    Box2D, Box3D, Index2DBuilder, Index2DView, Index3DBuilder, Index3DView, PayloadError,
};

#[cfg(feature = "stream")]
const B2: Box2D = Box2D::new(0., 0., 1., 1.);
#[cfg(feature = "stream")]
const B3: Box3D = Box3D::new(0., 0., 0., 1., 1., 1.);
const RECORDS: [u8; 32] = [
    1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
];

fn builder2(n: usize) -> Index2DBuilder {
    let mut b = Index2DBuilder::new(n);
    for i in (0..n).rev() {
        let x = i as f64 / 4.;
        b.add(Box2D::new(x, x, x, x));
    }
    b
}

fn builder3(n: usize) -> Index3DBuilder {
    let mut b = Index3DBuilder::new(n);
    for i in (0..n).rev() {
        let x = i as f64 / 4.;
        b.add(Box3D::new(x, x, x, x, x, x));
    }
    b
}

fn shape_cases(write: impl Fn(usize, usize, &[u8]) -> Result<Vec<u8>, PayloadError>) {
    assert!(matches!(
        write(4, 8, &[0; 35]),
        Err(PayloadError::RecordSizeMismatch { stride: 8, got: 3 })
    ));
    assert!(matches!(
        write(4, 8, &[0; 31]),
        Err(PayloadError::CountMismatch {
            expected: 4,
            got: 3
        })
    ));
    assert!(matches!(
        write(4, 8, &[0; 40]),
        Err(PayloadError::CountMismatch {
            expected: 4,
            got: 5
        })
    ));
    assert!(write(4, 0, &[]).is_err());
    assert!(write(0, 0, &[1]).is_err());
    #[cfg(target_pointer_width = "64")]
    assert!(matches!(
        write(0, u32::MAX as usize + 1, &[]),
        Err(PayloadError::TooLarge)
    ));
    assert!(write(4, 8, &RECORDS).is_ok());
    assert!(write(0, 0, &[]).is_ok());
    assert!(write(0, 8, &[]).is_ok());
}

#[test]
fn record_serializers_enforce_exact_shape() {
    shape_cases(|n, stride, flat| {
        builder2(n)
            .finish()
            .unwrap()
            .serialize()
            .records(stride, flat)
            .to_bytes()
    });
    shape_cases(|n, stride, flat| {
        builder3(n)
            .finish()
            .unwrap()
            .serialize()
            .records(stride, flat)
            .to_bytes()
    });
    #[cfg(feature = "f32-storage")]
    {
        shape_cases(|n, stride, flat| {
            builder2(n)
                .finish_f32()
                .unwrap()
                .serialize()
                .records(stride, flat)
                .to_bytes()
        });
        shape_cases(|n, stride, flat| {
            builder3(n)
                .finish_f32()
                .unwrap()
                .serialize()
                .records(stride, flat)
                .to_bytes()
        });
    }
}

#[test]
fn records_roundtrip_in_views() {
    for (n, stride, flat) in [(4, 8, RECORDS.as_slice()), (0, 0, &[]), (0, 8, &[])] {
        let bytes2 = builder2(n)
            .finish()
            .unwrap()
            .serialize()
            .records(stride, flat)
            .to_bytes()
            .unwrap();
        let bytes3 = builder3(n)
            .finish()
            .unwrap()
            .serialize()
            .records(stride, flat)
            .to_bytes()
            .unwrap();
        let a = Index2DView::from_bytes(&bytes2).unwrap();
        let b = Index3DView::from_bytes(&bytes3).unwrap();
        assert!(a.has_payload() && b.has_payload());
        assert_eq!(a.num_items(), n);
        assert_eq!(b.num_items(), n);
        for (id, record) in flat.as_chunks::<8>().0.iter().enumerate() {
            assert_eq!(a.payload(id), Some(record.as_slice()));
            assert_eq!(b.payload(id), Some(record.as_slice()));
        }
    }
}

#[cfg(feature = "stream")]
#[test]
fn records_roundtrip_over_stream() {
    use packed_spatial_index::{SliceReader, StreamIndex2D, StreamIndex3D};
    for (n, stride, flat) in [(4, 8, RECORDS.as_slice()), (0, 0, &[]), (0, 8, &[])] {
        let bytes2 = builder2(n)
            .finish()
            .unwrap()
            .serialize()
            .records(stride, flat)
            .to_bytes()
            .unwrap();
        let bytes3 = builder3(n)
            .finish()
            .unwrap()
            .serialize()
            .records(stride, flat)
            .to_bytes()
            .unwrap();
        let a = StreamIndex2D::open(SliceReader::new(bytes2)).unwrap();
        let b = StreamIndex3D::open(SliceReader::new(bytes3)).unwrap();
        assert!(a.has_payload() && b.has_payload());
        let expected: Vec<_> = flat
            .as_chunks::<8>()
            .0
            .iter()
            .map(|record| record.to_vec())
            .enumerate()
            .collect();
        let mut got2 = a.search_payloads(B2).unwrap();
        let mut got3 = b.search_payloads(B3).unwrap();
        got2.sort_unstable_by_key(|p| p.0);
        got3.sort_unstable_by_key(|p| p.0);
        assert_eq!(got2, expected);
        assert_eq!(got3, expected);

        #[cfg(feature = "f32-storage")]
        {
            use packed_spatial_index::{StreamIndex2DF32, StreamIndex3DF32};
            let bytes2 = builder2(n)
                .finish_f32()
                .unwrap()
                .serialize()
                .records(stride, flat)
                .to_bytes()
                .unwrap();
            let bytes3 = builder3(n)
                .finish_f32()
                .unwrap()
                .serialize()
                .records(stride, flat)
                .to_bytes()
                .unwrap();
            let a = StreamIndex2DF32::open(SliceReader::new(bytes2)).unwrap();
            let b = StreamIndex3DF32::open(SliceReader::new(bytes3)).unwrap();
            assert!(a.has_payload() && b.has_payload());
            let mut got2 = a.search_payloads(B2).unwrap();
            let mut got3 = b.search_payloads(B3).unwrap();
            got2.sort_unstable_by_key(|p| p.0);
            got3.sort_unstable_by_key(|p| p.0);
            assert_eq!(got2, expected);
            assert_eq!(got3, expected);
        }
    }
}

#[cfg(feature = "async")]
#[test]
fn records_roundtrip_over_async_stream() {
    use packed_spatial_index::{AsyncRangeReader, RangeReader, SliceReader, StreamIndex2D};
    struct Reader(SliceReader<Vec<u8>>);
    impl AsyncRangeReader for Reader {
        async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
            self.0.read_exact_at(offset, buf)
        }
        fn len(&self) -> Option<u64> {
            self.0.len()
        }
    }
    pollster::block_on(async {
        for (n, stride, flat) in [(4, 8, RECORDS.as_slice()), (0, 0, &[]), (0, 8, &[])] {
            let bytes = builder2(n)
                .finish()
                .unwrap()
                .serialize()
                .records(stride, flat)
                .to_bytes()
                .unwrap();
            let index = StreamIndex2D::open_async(Reader(SliceReader::new(bytes)))
                .await
                .unwrap();
            assert!(index.has_payload_async());
            let mut got = index.search_payloads_async(B2).await.unwrap();
            got.sort_unstable_by_key(|p| p.0);
            let expected: Vec<_> = flat
                .as_chunks::<8>()
                .0
                .iter()
                .map(|record| record.to_vec())
                .enumerate()
                .collect();
            assert_eq!(got, expected);
        }
    });
}
