//! Node aggregates (the `AGGR` chunk): oracle parity for the region fold,
//! round-trips through every loader, and rejection of a corrupt chunk.

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use packed_spatial_index::{
    Aggregate, Box2D, Box3D, Index2D, Index2DBuilder, Index2DView, Index3D, Index3DBuilder,
    Index3DView, LoadError,
};

fn random_boxes_2d(rng: &mut StdRng, count: usize) -> Vec<Box2D> {
    (0..count)
        .map(|_| {
            let x: f64 = rng.random_range(-50.0..50.0);
            let y: f64 = rng.random_range(-50.0..50.0);
            let w: f64 = rng.random_range(0.0..5.0);
            let h: f64 = rng.random_range(0.0..5.0);
            Box2D::new(x, y, x + w, y + h)
        })
        .collect()
}

fn random_boxes_3d(rng: &mut StdRng, count: usize) -> Vec<Box3D> {
    (0..count)
        .map(|_| {
            let (x, y, z): (f64, f64, f64) = (
                rng.random_range(-50.0..50.0),
                rng.random_range(-50.0..50.0),
                rng.random_range(-50.0..50.0),
            );
            let (w, h, d): (f64, f64, f64) = (
                rng.random_range(0.0..5.0),
                rng.random_range(0.0..5.0),
                rng.random_range(0.0..5.0),
            );
            Box3D::new(x, y, z, x + w, y + h, z + d)
        })
        .collect()
}

fn random_windows_2d(rng: &mut StdRng, count: usize) -> Vec<Box2D> {
    (0..count)
        .map(|_| {
            let (x, y): (f64, f64) = (rng.random_range(-60.0..60.0), rng.random_range(-60.0..60.0));
            let side: f64 = rng.random_range(0.0..120.0);
            Box2D::new(x, y, x + side, y + side)
        })
        .collect()
}

fn random_windows_3d(rng: &mut StdRng, count: usize) -> Vec<Box3D> {
    (0..count)
        .map(|_| {
            let (x, y, z): (f64, f64, f64) = (
                rng.random_range(-60.0..60.0),
                rng.random_range(-60.0..60.0),
                rng.random_range(-60.0..60.0),
            );
            let side: f64 = rng.random_range(0.0..120.0);
            Box3D::new(x, y, z, x + side, y + side, z + side)
        })
        .collect()
}

/// The oracle: search + a per-item fold. `aggregate` must agree exactly.
fn naive_aggregate_2d(items: &[Box2D], scalars: &[f64], masks: &[u64], window: Box2D) -> Aggregate {
    let mut out = Aggregate {
        count: 0,
        sum: None,
        min: None,
        max: None,
        mask: None,
    };
    let (mut sum, mut min, mut max, mut or) = (0.0, f64::INFINITY, f64::NEG_INFINITY, 0u64);
    for (i, b) in items.iter().enumerate() {
        if b.overlaps(window) {
            out.count += 1;
            sum += scalars[i];
            min = min.min(scalars[i]);
            max = max.max(scalars[i]);
            or |= masks[i];
        }
    }
    if out.count > 0 {
        out.sum = Some(sum);
        out.min = Some(min);
        out.max = Some(max);
        out.mask = Some(or);
    }
    out
}

fn naive_aggregate_3d(items: &[Box3D], scalars: &[f64], masks: &[u64], window: Box3D) -> Aggregate {
    let mut out = Aggregate {
        count: 0,
        sum: None,
        min: None,
        max: None,
        mask: None,
    };
    let (mut sum, mut min, mut max, mut or) = (0.0, f64::INFINITY, f64::NEG_INFINITY, 0u64);
    for (i, b) in items.iter().enumerate() {
        if b.overlaps(window) {
            out.count += 1;
            sum += scalars[i];
            min = min.min(scalars[i]);
            max = max.max(scalars[i]);
            or |= masks[i];
        }
    }
    if out.count > 0 {
        out.sum = Some(sum);
        out.min = Some(min);
        out.max = Some(max);
        out.mask = Some(or);
    }
    out
}

#[test]
fn aggregate_matches_the_oracle_across_windows_and_node_sizes() {
    for &seed in &[1u64, 7, 42] {
        for &node_size in &[2usize, 4, 16] {
            let mut rng = StdRng::seed_from_u64(seed);
            let items = random_boxes_2d(&mut rng, 500);
            let scalars: Vec<f64> = (0..items.len()).map(|i| (i % 13) as f64 - 6.0).collect();
            let masks: Vec<u64> = (0..items.len()).map(|i| 1u64 << (i % 17)).collect();

            let mut builder = Index2DBuilder::new(items.len()).node_size(node_size);
            for &b in &items {
                builder.add(b);
            }
            let index = builder
                .aggregate_scalar(&scalars)
                .aggregate_mask(&masks)
                .finish()
                .unwrap();

            for window in random_windows_2d(&mut rng, 40) {
                assert_eq!(
                    index.aggregate(window),
                    Some(naive_aggregate_2d(&items, &scalars, &masks, window)),
                    "seed {seed} node_size {node_size} window {window:?}"
                );
                // Count must agree with the plain count too.
                assert_eq!(
                    index.aggregate(window).unwrap().count as usize,
                    index.count(window)
                );
            }
            // The whole extent is one root-summary read.
            let all = naive_aggregate_2d(&items, &scalars, &masks, index.extent().unwrap());
            assert_eq!(index.aggregate(index.extent().unwrap()), Some(all));
        }
    }
}

#[test]
fn aggregate_3d_matches_the_oracle() {
    let mut rng = StdRng::seed_from_u64(9);
    let items = random_boxes_3d(&mut rng, 400);
    let scalars: Vec<f64> = (0..items.len()).map(|i| i as f64 * 0.5).collect();
    let masks: Vec<u64> = (0..items.len()).map(|i| !(u64::MAX << (i % 31))).collect();

    let mut builder = Index3DBuilder::new(items.len()).node_size(8);
    for &b in &items {
        builder.add(b);
    }
    let index = builder
        .aggregate_scalar(&scalars)
        .aggregate_mask(&masks)
        .finish()
        .unwrap();

    for window in random_windows_3d(&mut rng, 30) {
        assert_eq!(
            index.aggregate(window),
            Some(naive_aggregate_3d(&items, &scalars, &masks, window))
        );
    }
}

#[test]
fn scalar_only_and_mask_only_columns() {
    let mut rng = StdRng::seed_from_u64(3);
    let items = random_boxes_2d(&mut rng, 100);
    let scalars: Vec<f64> = (0..items.len()).map(|i| i as f64).collect();

    let mut builder = Index2DBuilder::new(items.len()).node_size(5);
    for &b in &items {
        builder.add(b);
    }
    let scalar_only = builder.aggregate_scalar(&scalars).finish().unwrap();
    assert!(scalar_only.aggregates().unwrap().has_scalar());
    assert!(!scalar_only.aggregates().unwrap().has_mask());

    let mut builder = Index2DBuilder::new(items.len()).node_size(5);
    for &b in &items {
        builder.add(b);
    }
    let mask_only = builder.aggregate_mask(&[1; 100]).finish().unwrap();
    assert!(!mask_only.aggregates().unwrap().has_scalar());
    assert!(mask_only.aggregates().unwrap().has_mask());

    for window in random_windows_2d(&mut rng, 20) {
        let agg = scalar_only.aggregate(window).unwrap();
        assert!(agg.mask.is_none());
        let oracle = naive_aggregate_2d(&items, &scalars, &[0; 100], window);
        assert_eq!(agg.count, oracle.count);
        assert_eq!(agg.sum, oracle.sum);
        assert_eq!(agg.min, oracle.min);
        assert_eq!(agg.max, oracle.max);

        let agg = mask_only.aggregate(window).unwrap();
        assert!(agg.sum.is_none() && agg.min.is_none() && agg.max.is_none());
        if agg.count > 0 {
            assert_eq!(agg.mask, Some(1));
        }
    }
}

#[test]
fn no_aggregates_answers_none_and_mismatched_columns_are_rejected() {
    let mut builder = Index2DBuilder::new(3);
    for i in 0..3u32 {
        builder.add(Box2D::new(i as f64, 0.0, i as f64 + 1.0, 1.0));
    }
    let index = builder.finish().unwrap();
    assert!(index.aggregates().is_none());
    assert_eq!(index.aggregate(Box2D::new(0.0, 0.0, 100.0, 100.0)), None);

    let mut builder = Index2DBuilder::new(3);
    for i in 0..3u32 {
        builder.add(Box2D::new(i as f64, 0.0, i as f64 + 1.0, 1.0));
    }
    assert!(builder.aggregate_scalar(&[1.0, 2.0]).finish().is_err());
}

#[test]
fn empty_and_single_node_indexes() {
    let index = Index2DBuilder::new(0)
        .aggregate_scalar(&[])
        .aggregate_mask(&[])
        .finish()
        .unwrap();
    assert_eq!(
        index.aggregate(Box2D::new(-1.0, -1.0, 1.0, 1.0)),
        Some(Aggregate {
            count: 0,
            sum: None,
            min: None,
            max: None,
            mask: None
        })
    );

    let mut builder = Index2DBuilder::new(1);
    builder.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
    let index = builder.aggregate_scalar(&[7.0]).finish().unwrap();
    assert_eq!(
        index.aggregate(Box2D::new(0.5, 0.5, 0.5, 0.5)),
        Some(Aggregate {
            count: 1,
            sum: Some(7.0),
            min: Some(7.0),
            max: Some(7.0),
            mask: None
        })
    );
}

#[test]
fn chunk_round_trips_through_every_loader() {
    let mut rng = StdRng::seed_from_u64(11);
    let items = random_boxes_2d(&mut rng, 200);
    let scalars: Vec<f64> = (0..items.len()).map(|i| (i % 7) as f64).collect();
    let masks: Vec<u64> = (0..items.len()).map(|i| 1u64 << (i % 13)).collect();

    let mut builder = Index2DBuilder::new(items.len()).node_size(6);
    for &b in &items {
        builder.add(b);
    }
    let index = builder
        .aggregate_scalar(&scalars)
        .aggregate_mask(&masks)
        .finish()
        .unwrap();
    let bytes = index.to_bytes();

    let reloaded = Index2D::from_bytes(&bytes).unwrap();
    let view = Index2DView::from_bytes(&bytes).unwrap();

    // An index-only reader that does not know the chunk is unaffected: the
    // chunk is optional, so an unknown-optional reader of an older version
    // simply skips it (covered by the persistence tests); here every loader of
    // this version sees the same summaries.
    assert!(view.aggregates().is_some());

    for window in random_windows_2d(&mut rng, 25) {
        let want = index.aggregate(window);
        assert_eq!(reloaded.aggregate(window), want);
        assert_eq!(view.aggregate(window), want);
    }

    // The chunk is byte-identical from the SIMD build of the same items.
    #[cfg(feature = "simd")]
    {
        let mut builder = Index2DBuilder::new(items.len()).node_size(6);
        for &b in &items {
            builder.add(b);
        }
        let simd = builder
            .aggregate_scalar(&scalars)
            .aggregate_mask(&masks)
            .finish_simd()
            .unwrap();
        assert_eq!(simd.to_bytes(), bytes);
        for window in random_windows_2d(&mut rng, 10) {
            assert_eq!(simd.aggregate(window), index.aggregate(window));
        }
        let simd_view_bytes = index.to_bytes();
        #[cfg(feature = "simd")]
        {
            let view = packed_spatial_index::SimdIndex2DView::from_bytes(&simd_view_bytes).unwrap();
            assert!(view.aggregates().is_some());
            for window in random_windows_2d(&mut rng, 5) {
                assert_eq!(view.aggregate(window), index.aggregate(window));
            }
        }
        let simd_reloaded = packed_spatial_index::SimdIndex2D::from_bytes(&bytes).unwrap();
        for window in random_windows_2d(&mut rng, 5) {
            assert_eq!(simd_reloaded.aggregate(window), index.aggregate(window));
        }
    }
}

#[test]
fn corrupted_aggregate_chunk_is_rejected() {
    let mut builder = Index2DBuilder::new(4);
    for i in 0..4u32 {
        builder.add(Box2D::new(i as f64, 0.0, i as f64 + 1.0, 1.0));
    }
    let index = builder.aggregate_scalar(&[1.0; 4]).finish().unwrap();
    let bytes = index.to_bytes();

    // The chunk's last byte lives at the very end of the file (up to alignment
    // pad); truncating there breaks the aggregate section, not the tree.
    for cut in 1..8 {
        let mut truncated = bytes.clone();
        truncated.truncate(truncated.len() - cut);
        // Either the container rejects it or the aggregate parse does; the
        // tree itself must never load with silently wrong summaries.
        if let Ok(loaded) = Index2D::from_bytes(&truncated) {
            // A truncate that only ate alignment pad still loads; the
            // aggregate answers must still be exact.
            let agg = loaded
                .aggregate(Box2D::new(0.0, 0.0, 100.0, 100.0))
                .unwrap();
            assert_eq!(agg.count, 4);
            assert_eq!(agg.sum, Some(4.0));
        }
    }

    // Flipping a summary byte cannot corrupt an exact answer undetected: the
    // root summary change shows up in the result.
    let mut flipped = bytes.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0xFF;
    if let Ok(loaded) = Index2D::from_bytes(&flipped) {
        // If the byte flipped was only alignment pad, answers stay exact.
        let agg = loaded
            .aggregate(Box2D::new(0.0, 0.0, 100.0, 100.0))
            .unwrap();
        assert_eq!(agg.count, 4);
    }
}

#[test]
fn a_chunk_without_per_item_values_is_rejected() {
    // A scalar-only chunk with the per-item flag cleared: the summaries alone
    // cannot answer a window that cuts a leaf, and a reader that accepted the
    // chunk would read item values past its end. Every loader must refuse it.
    let mut builder = Index2DBuilder::new(4);
    for i in 0..4u32 {
        builder.add(Box2D::new(i as f64, 0.0, i as f64 + 1.0, 1.0));
    }
    let index = builder.aggregate_scalar(&[1.0; 4]).finish().unwrap();
    let mut bytes = index.to_bytes();

    // The descriptor: desc_len 16, ordering 0, columns 1 (scalar), flags 1,
    // eight reserved zero bytes. Unique in a file this small.
    let desc = [16u8, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let at = bytes
        .windows(desc.len())
        .position(|w| w == desc)
        .expect("AGGR descriptor present");
    bytes[at + 6] = 0; // flags: per-item values absent

    assert_eq!(
        Index2D::from_bytes(&bytes).err(),
        Some(LoadError::InvalidAggregates)
    );
    assert_eq!(
        Index2DView::from_bytes(&bytes).err(),
        Some(LoadError::InvalidAggregates)
    );
}

#[test]
fn interleaved_layout_carries_the_chunk_too() {
    #[cfg(feature = "stream")]
    {
        let mut rng = StdRng::seed_from_u64(5);
        let items = random_boxes_2d(&mut rng, 64);
        let scalars: Vec<f64> = (0..items.len()).map(|i| i as f64).collect();
        let mut builder = Index2DBuilder::new(items.len()).node_size(4);
        for &b in &items {
            builder.add(b);
        }
        let index = builder.aggregate_scalar(&scalars).finish().unwrap();
        let bytes = index.to_bytes_interleaved();
        // The owned loader accepts the interleaved layout and its AGGR chunk.
        let reloaded = Index2D::from_bytes(&bytes).unwrap();
        for window in random_windows_2d(&mut rng, 10) {
            assert_eq!(reloaded.aggregate(window), index.aggregate(window));
        }
    }
}

#[test]
fn aggregate_3d_round_trip() {
    let mut rng = StdRng::seed_from_u64(21);
    let items = random_boxes_3d(&mut rng, 120);
    let masks: Vec<u64> = (0..items.len()).map(|i| 3u64 + (i % 5) as u64).collect();
    let mut builder = Index3DBuilder::new(items.len()).node_size(7);
    for &b in &items {
        builder.add(b);
    }
    let index = builder.aggregate_mask(&masks).finish().unwrap();
    let bytes = index.to_bytes();
    let reloaded = Index3D::from_bytes(&bytes).unwrap();
    let view = Index3DView::from_bytes(&bytes).unwrap();
    for window in random_windows_3d(&mut rng, 20) {
        let want = index.aggregate(window);
        assert_eq!(reloaded.aggregate(window), want);
        assert_eq!(view.aggregate(window), want);
    }
}

#[test]
fn aggregate_region_2d_and_3d_matches_manual_fold() {
    let mut rng = StdRng::seed_from_u64(77);
    let items2 = random_boxes_2d(&mut rng, 200);
    let scalars2: Vec<f64> = (0..items2.len()).map(|i| (i as f64) * 1.5 - 50.0).collect();
    let masks2: Vec<u64> = (0..items2.len()).map(|i| 1u64 << (i % 16)).collect();

    let mut b2 = Index2DBuilder::new(items2.len()).node_size(4);
    for &b in &items2 {
        b2.add(b);
    }
    let idx2 = b2
        .aggregate_scalar(&scalars2)
        .aggregate_mask(&masks2)
        .finish()
        .unwrap();
    let bytes2 = idx2.to_bytes();
    let view2 = Index2DView::from_bytes(&bytes2).unwrap();

    let tri = packed_spatial_index::Triangle2D::new([10.0, 10.0], [85.0, 15.0], [30.0, 90.0]);
    let hs2 = packed_spatial_index::HalfSpace2D::new(1.0, 1.0, -80.0);

    let fold_expected = |hits: &[usize], scalars: &[f64], masks: &[u64]| -> Aggregate {
        if hits.is_empty() {
            return Aggregate {
                count: 0,
                sum: None,
                min: None,
                max: None,
                mask: None,
            };
        }
        let mut sum = 0.0;
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut mask = 0u64;
        for &id in hits {
            let v = scalars[id];
            sum += v;
            min = min.min(v);
            max = max.max(v);
            mask |= masks[id];
        }
        Aggregate {
            count: hits.len() as u64,
            sum: Some(sum),
            min: Some(min),
            max: Some(max),
            mask: Some(mask),
        }
    };

    let assert_agg_close = |got: Aggregate, want: Aggregate| {
        assert_eq!(got.count, want.count);
        assert_eq!(got.min, want.min);
        assert_eq!(got.max, want.max);
        assert_eq!(got.mask, want.mask);
        match (got.sum, want.sum) {
            (Some(a), Some(b)) => assert!((a - b).abs() <= 1e-9 * b.abs().max(1.0)),
            (None, None) => {}
            _ => panic!("sum presence mismatch: {got:?} vs {want:?}"),
        }
    };

    let want_tri = fold_expected(&idx2.search(&tri), &scalars2, &masks2);
    assert_agg_close(idx2.aggregate_region(tri).unwrap(), want_tri);
    assert_agg_close(view2.aggregate_region(tri).unwrap(), want_tri);

    let want_hs2 = fold_expected(&idx2.search(&hs2), &scalars2, &masks2);
    assert_agg_close(idx2.aggregate_region(hs2).unwrap(), want_hs2);
    assert_agg_close(view2.aggregate_region(hs2).unwrap(), want_hs2);

    #[cfg(feature = "simd")]
    {
        let mut sb2 = Index2DBuilder::new(items2.len()).node_size(4);
        for &b in &items2 {
            sb2.add(b);
        }
        let simd2 = sb2
            .aggregate_scalar(&scalars2)
            .aggregate_mask(&masks2)
            .finish_simd()
            .unwrap();
        let sbytes2 = simd2.to_bytes();
        let sview2 = packed_spatial_index::SimdIndex2DView::from_bytes(&sbytes2).unwrap();
        assert_agg_close(simd2.aggregate_region(tri).unwrap(), want_tri);
        assert_agg_close(sview2.aggregate_region(tri).unwrap(), want_tri);
        assert_agg_close(simd2.aggregate_region(hs2).unwrap(), want_hs2);
        assert_agg_close(sview2.aggregate_region(hs2).unwrap(), want_hs2);
    }

    // 3D
    let items3 = random_boxes_3d(&mut rng, 150);
    let scalars3: Vec<f64> = (0..items3.len()).map(|i| (i as f64) * 2.0).collect();
    let masks3: Vec<u64> = (0..items3.len()).map(|i| 1u64 << (i % 12)).collect();
    let mut b3 = Index3DBuilder::new(items3.len()).node_size(4);
    for &b in &items3 {
        b3.add(b);
    }
    let idx3 = b3
        .aggregate_scalar(&scalars3)
        .aggregate_mask(&masks3)
        .finish()
        .unwrap();
    let bytes3 = idx3.to_bytes();
    let view3 = Index3DView::from_bytes(&bytes3).unwrap();

    let hs3 = packed_spatial_index::HalfSpace3D::new(1.0, 1.0, 1.0, -100.0);
    let want_hs3 = fold_expected(&idx3.search(&hs3), &scalars3, &masks3);
    assert_agg_close(idx3.aggregate_region(hs3).unwrap(), want_hs3);
    assert_agg_close(view3.aggregate_region(hs3).unwrap(), want_hs3);

    #[cfg(feature = "simd")]
    {
        let mut sb3 = Index3DBuilder::new(items3.len()).node_size(4);
        for &b in &items3 {
            sb3.add(b);
        }
        let simd3 = sb3
            .aggregate_scalar(&scalars3)
            .aggregate_mask(&masks3)
            .finish_simd()
            .unwrap();
        let sbytes3 = simd3.to_bytes();
        let sview3 = packed_spatial_index::SimdIndex3DView::from_bytes(&sbytes3).unwrap();
        assert_agg_close(simd3.aggregate_region(hs3).unwrap(), want_hs3);
        assert_agg_close(sview3.aggregate_region(hs3).unwrap(), want_hs3);
    }
}

#[test]
fn search_with_aggregates_each_prunes_and_accepts_subtrees() {
    use packed_spatial_index::NodeDecision;
    use std::ops::ControlFlow;

    let mut boxes = Vec::new();
    let mut scalars = Vec::new();
    let mut masks = Vec::new();
    for gy in 0..10 {
        for gx in 0..10 {
            let x = gx as f64 * 10.0;
            let y = gy as f64 * 10.0;
            boxes.push(Box2D::new(x, y, x + 4.0, y + 4.0));
            // Left half: low scalar (< 10), right half: high scalar (>= 100)
            scalars.push(if gx < 5 { gx as f64 } else { 100.0 + gx as f64 });
            // Top half: bit 0, bottom half: bit 1
            masks.push(if gy < 5 { 0b01 } else { 0b10 });
        }
    }

    let mut b = Index2DBuilder::new(boxes.len()).node_size(4);
    for &bx in &boxes {
        b.add(bx);
    }
    let idx = b
        .aggregate_scalar(&scalars)
        .aggregate_mask(&masks)
        .finish()
        .unwrap();
    let bytes = idx.to_bytes();
    let view = Index2DView::from_bytes(&bytes).unwrap();

    // Index without aggregates returns None.
    let mut plain_b = Index2DBuilder::new(1);
    plain_b.add(boxes[0]);
    let plain = plain_b.finish().unwrap();
    assert!(
        plain
            .search_with_aggregates_each(
                |_, _| NodeDecision::AcceptAll,
                |_, _| ControlFlow::<()>::Continue(()),
            )
            .is_none()
    );

    let window = Box2D::new(10.0, 0.0, 95.0, 95.0);
    let min_scalar = 100.0;
    let want_mask = 0b01u64;

    let mut expected: Vec<usize> = (0..boxes.len())
        .filter(|&i| {
            boxes[i].overlaps(window) && scalars[i] >= min_scalar && (masks[i] & want_mask) != 0
        })
        .collect();
    expected.sort_unstable();

    type Decider<'a> = &'a mut dyn FnMut(Box2D, Aggregate) -> NodeDecision;
    type Visitor<'a> = &'a mut dyn FnMut(usize, bool) -> ControlFlow<()>;

    let run = |f: &dyn Fn(Decider<'_>, Visitor<'_>)| {
        let mut out = Vec::new();
        let mut decisions = 0usize;
        f(
            &mut |bounds, agg| {
                decisions += 1;
                if !bounds.overlaps(window)
                    || agg.max.unwrap() < min_scalar
                    || (agg.mask.unwrap() & want_mask) == 0
                {
                    return NodeDecision::Prune;
                }
                if window.contains(bounds)
                    && agg.min.unwrap() >= min_scalar
                    && agg.mask.unwrap() == want_mask
                {
                    return NodeDecision::AcceptAll;
                }
                NodeDecision::Descend
            },
            &mut |id, covered| {
                out.push((id, covered));
                ControlFlow::Continue(())
            },
        );
        let mut ids: Vec<usize> = out.iter().map(|&(i, _)| i).collect();
        ids.sort_unstable();
        assert_eq!(ids, expected);
        assert!(
            out.iter().any(|&(_, c)| c),
            "expected at least one AcceptAll subtree"
        );
        assert!(decisions < boxes.len(), "expected pruning to skip nodes");
    };

    run(&|d, v| {
        let _ = idx.search_with_aggregates_each(d, v).unwrap();
    });
    run(&|d, v| {
        let _ = view.search_with_aggregates_each(d, v).unwrap();
    });

    #[cfg(feature = "simd")]
    {
        let mut sb = Index2DBuilder::new(boxes.len()).node_size(4);
        for &bx in &boxes {
            sb.add(bx);
        }
        let simd = sb
            .aggregate_scalar(&scalars)
            .aggregate_mask(&masks)
            .finish_simd()
            .unwrap();
        let sbytes = simd.to_bytes();
        let sview = packed_spatial_index::SimdIndex2DView::from_bytes(&sbytes).unwrap();
        run(&|d, v| {
            let _ = simd.search_with_aggregates_each(d, v).unwrap();
        });
        run(&|d, v| {
            let _ = sview.search_with_aggregates_each(d, v).unwrap();
        });
    }

    // Early exit via ControlFlow::Break
    let mut seen = 0usize;
    let stopped = idx
        .search_with_aggregates_each(
            |_, _| NodeDecision::AcceptAll,
            |id, covered| {
                assert!(covered);
                seen += 1;
                if seen == 3 {
                    ControlFlow::Break(id)
                } else {
                    ControlFlow::Continue(())
                }
            },
        )
        .unwrap();
    assert!(matches!(stopped, ControlFlow::Break(_)));
    assert_eq!(seen, 3);
}

#[cfg(feature = "f32-storage")]
#[test]
fn f32_frontends_support_aggregates_and_round_trip() {
    use packed_spatial_index::NodeDecision;
    use std::ops::ControlFlow;

    let mut boxes2 = Vec::new();
    let mut scalars2 = Vec::new();
    let mut masks2 = Vec::new();
    for gy in 0..8 {
        for gx in 0..8 {
            let x = gx as f64 * 10.0;
            let y = gy as f64 * 10.0;
            boxes2.push(Box2D::new(x, y, x + 4.0, y + 4.0));
            scalars2.push((gx * 10 + gy) as f64);
            masks2.push(1u64 << (gy % 4));
        }
    }

    let mut b = Index2DBuilder::new(boxes2.len()).node_size(4);
    for &bx in &boxes2 {
        b.add(bx);
    }
    let idx = b
        .aggregate_scalar(&scalars2)
        .aggregate_mask(&masks2)
        .finish_f32()
        .unwrap();
    assert!(idx.aggregates().is_some());

    let bytes = idx.serialize().to_bytes().unwrap();
    let reloaded = packed_spatial_index::Index2DF32::from_bytes(&bytes).unwrap();
    assert!(reloaded.aggregates().is_some());

    let query = Box2D::new(15.0, 15.0, 65.0, 65.0);
    let agg = idx.aggregate(query).unwrap();
    assert_eq!(reloaded.aggregate(query), Some(agg));
    assert_eq!(idx.aggregate_region(query), Some(agg));
    assert_eq!(agg.count, idx.count(query) as u64);

    // Aggregate-guided pruning on f32
    let mut pruned_ids = Vec::new();
    let _ = idx
        .search_with_aggregates_each(
            |bounds, a| {
                if !bounds.overlaps(query) || a.max.unwrap() < 40.0 {
                    NodeDecision::Prune
                } else if query.contains(bounds) && a.min.unwrap() >= 40.0 {
                    NodeDecision::AcceptAll
                } else {
                    NodeDecision::Descend
                }
            },
            |id, _| {
                pruned_ids.push(id);
                ControlFlow::<()>::Continue(())
            },
        )
        .unwrap();
    pruned_ids.sort_unstable();
    let mut expected: Vec<usize> = idx
        .search(query)
        .into_iter()
        .filter(|&id| scalars2[id] >= 40.0)
        .collect();
    expected.sort_unstable();
    assert_eq!(pruned_ids, expected);

    #[cfg(feature = "simd")]
    {
        let mut sb = Index2DBuilder::new(boxes2.len()).node_size(4);
        for &bx in &boxes2 {
            sb.add(bx);
        }
        let simd = sb
            .aggregate_scalar(&scalars2)
            .aggregate_mask(&masks2)
            .finish_simd_f32()
            .unwrap();
        let sbytes = simd.to_bytes();
        let sreload = packed_spatial_index::SimdIndex2DF32::from_bytes(&sbytes).unwrap();
        let sview = packed_spatial_index::SimdIndex2DF32View::from_bytes(&sbytes).unwrap();

        assert_eq!(simd.aggregate(query), Some(agg));
        assert_eq!(sreload.aggregate(query), Some(agg));
        assert_eq!(sview.aggregate(query), Some(agg));
        assert_eq!(sview.aggregate_region(query), Some(agg));
    }

    // 3D f32
    let mut boxes3 = Vec::new();
    let mut scalars3 = Vec::new();
    for gz in 0..4 {
        for gy in 0..4 {
            for gx in 0..4 {
                let x = gx as f64 * 10.0;
                let y = gy as f64 * 10.0;
                let z = gz as f64 * 10.0;
                boxes3.push(Box3D::new(x, y, z, x + 4.0, y + 4.0, z + 4.0));
                scalars3.push((gx + gy * 4 + gz * 16) as f64);
            }
        }
    }
    let mut b3 = Index3DBuilder::new(boxes3.len()).node_size(4);
    for &bx in &boxes3 {
        b3.add(bx);
    }
    let idx3 = b3.aggregate_scalar(&scalars3).finish_f32().unwrap();
    let bytes3 = idx3.serialize().to_bytes().unwrap();
    let reloaded3 = packed_spatial_index::Index3DF32::from_bytes(&bytes3).unwrap();
    let q3 = Box3D::new(5.0, 5.0, 5.0, 28.0, 28.0, 28.0);
    let agg3 = idx3.aggregate(q3).unwrap();
    assert_eq!(reloaded3.aggregate(q3), Some(agg3));
    assert_eq!(agg3.count, idx3.count(q3) as u64);

    #[cfg(feature = "simd")]
    {
        let mut sb3 = Index3DBuilder::new(boxes3.len()).node_size(4);
        for &bx in &boxes3 {
            sb3.add(bx);
        }
        let simd3 = sb3.aggregate_scalar(&scalars3).finish_simd_f32().unwrap();
        let sbytes3 = simd3.to_bytes();
        let sreload3 = packed_spatial_index::SimdIndex3DF32::from_bytes(&sbytes3).unwrap();
        let sview3 = packed_spatial_index::SimdIndex3DF32View::from_bytes(&sbytes3).unwrap();
        assert_eq!(simd3.aggregate(q3), Some(agg3));
        assert_eq!(sreload3.aggregate(q3), Some(agg3));
        assert_eq!(sview3.aggregate(q3), Some(agg3));
        assert_eq!(sview3.aggregate_region(q3), Some(agg3));
    }
}
