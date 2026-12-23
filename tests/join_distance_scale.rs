use std::ops::ControlFlow;

use packed_spatial_index::{
    Box2D, Box3D, Index2DBuilder, Index2DView, Index3DBuilder, Index3DView,
};

fn box2(x: f64, y: f64) -> Box2D {
    Box2D::new(x, y, x, y)
}

fn box3(x: f64, y: f64, z: f64) -> Box3D {
    Box3D::new(x, y, z, x, y, z)
}

fn builder2(boxes: &[Box2D]) -> Index2DBuilder {
    let mut builder = Index2DBuilder::new(boxes.len()).node_size(2);
    for &bounds in boxes {
        builder.add(bounds);
    }
    builder
}

fn builder3(boxes: &[Box3D]) -> Index3DBuilder {
    let mut builder = Index3DBuilder::new(boxes.len()).node_size(2);
    for &bounds in boxes {
        builder.add(bounds);
    }
    builder
}

#[test]
fn axis_distances_do_not_collapse_when_squared() {
    let tiny = f64::from_bits(1);
    let thin = 2.0f64.powi(-530);
    let just_past_thin = f64::from_bits(thin.to_bits() + 1);
    for (gap, threshold) in [
        (1e-200, 1e-210),
        (1e-200, 1e-200),
        (tiny, 0.0),
        (tiny, tiny),
        (just_past_thin, thin),
        (thin, thin),
        (f64::MAX, f64::MAX),
        (1e200, 1e190),
        (1e200, 1e200),
        (1e200, f64::INFINITY),
        (0.0, -0.0),
        (0.0, -1.0),
        (0.0, f64::NAN),
    ] {
        // For two points on the same axis, the unsquared distance is the gap.
        let expected = gap <= threshold;
        let left2 = builder2(&[box2(0., 0.)]).finish().unwrap();
        let right2 = builder2(&[box2(gap, 0.)]).finish().unwrap();
        let left3 = builder3(&[box3(0., 0., 0.)]).finish().unwrap();
        let right3 = builder3(&[box3(0., 0., gap)]).finish().unwrap();
        assert_eq!(
            left2.join_within(&right2, threshold).len(),
            usize::from(expected),
            "{gap:e} {threshold:e}"
        );
        assert_eq!(
            left3.join_within(&right3, threshold).len(),
            usize::from(expected),
            "{gap:e} {threshold:e}"
        );
    }
}

macro_rules! check_join {
    ($a:expr, $b:expr, $threshold:expr, $expected:expr) => {{
        let (a, b) = (&$a, &$b);
        let hits = a.join_within(b, $threshold);
        let mut sorted = hits.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, $expected);
        let mut visited = Vec::new();
        let ended = a.join_within_each(b, $threshold, |i, j| {
            visited.push((i, j));
            ControlFlow::<()>::Continue(())
        });
        assert!(ended.is_continue());
        assert_eq!(visited, hits);
        let first = a.join_within_each(b, $threshold, |i, j| ControlFlow::Break((i, j)));
        assert_eq!(first, ControlFlow::Break(hits[0]));
    }};
}

#[test]
fn scaled_distances_keep_pruning_and_subtree_emission_consistent() {
    for scale in [2.0f64.powi(-650), 1.0, 2.0f64.powi(650)] {
        // Integer Pythagorean tuples supply exact distances in units of scale.
        // Include a fully accepted subtree and an outside point. With node
        // size two, the far-corner bound is exercised as well as the gap.
        let threshold = 5.0 * scale;
        let q2 = box2(0., 0.);
        let q3 = box3(0., 0., 0.);
        let points2 = [
            box2(0., 0.),
            box2(3. * scale, 4. * scale),
            box2(4. * scale, 4. * scale),
            box2(0., scale),
        ];
        let points3 = [
            box3(0., 0., 0.),
            box3(3. * scale, 0., 4. * scale),
            box3(4. * scale, 4. * scale, scale),
            box3(0., scale, 0.),
        ];
        let expected = [(0, 0), (0, 1), (0, 3)];
        let a2 = builder2(&[q2]).finish().unwrap();
        let b2 = builder2(&points2).finish().unwrap();
        let a3 = builder3(&[q3]).finish().unwrap();
        let b3 = builder3(&points3).finish().unwrap();
        check_join!(a2, b2, threshold, expected);
        check_join!(a3, b3, threshold, expected);
        let (a2_bytes, b2_bytes) = (a2.to_bytes(), b2.to_bytes());
        let (a3_bytes, b3_bytes) = (a3.to_bytes(), b3.to_bytes());
        check_join!(
            Index2DView::from_bytes(&a2_bytes).unwrap(),
            Index2DView::from_bytes(&b2_bytes).unwrap(),
            threshold,
            expected
        );
        check_join!(
            Index3DView::from_bytes(&a3_bytes).unwrap(),
            Index3DView::from_bytes(&b3_bytes).unwrap(),
            threshold,
            expected
        );
        #[cfg(feature = "simd")]
        {
            check_join!(
                builder2(&[q2]).finish_simd().unwrap(),
                builder2(&points2).finish_simd().unwrap(),
                threshold,
                expected
            );
            check_join!(
                builder3(&[q3]).finish_simd().unwrap(),
                builder3(&points3).finish_simd().unwrap(),
                threshold,
                expected
            );
        }

        let mut hits = b2.search_within(q2, threshold);
        hits.sort_unstable();
        assert_eq!(hits, [0, 1, 3]);
        assert_eq!(b3.count_within(q3, threshold), 3);
        assert_eq!(b2.anti_join_within(&a2, threshold), [2]);
    }
}

#[test]
fn zero_radius_and_overflowing_axis_gaps_keep_distinct_pairs() {
    let tiny = f64::from_bits(1);
    let boxes = [box2(0., 0.), box2(0., 0.), box2(tiny, 0.)];
    let index = builder2(&boxes).finish().unwrap();
    let mut pairs = index.pairs_within(0.0);
    for (a, b) in &mut pairs {
        if *a > *b {
            std::mem::swap(a, b);
        }
    }
    assert_eq!(pairs, [(0, 1)]);
    assert_eq!(index.pairs_within_components(0.0), [0, 0, 2]);
    let a = builder3(&[box3(-f64::MAX, 0., 0.)]).finish().unwrap();
    let b = builder3(&[box3(f64::MAX, 0., 0.)]).finish().unwrap();
    assert!(a.join_within(&b, f64::MAX).is_empty());
    assert_eq!(a.join_within(&b, f64::INFINITY), [(0, 0)]);
}

#[cfg(feature = "f32-storage")]
#[test]
fn f32_indexes_keep_the_query_threshold_in_f64() {
    // The stored points are exactly representable in f32. The query gap and
    // its cutoff are f64 and both squares would underflow.
    let tree2 = builder2(&[box2(0., 0.)]).finish_f32().unwrap();
    let tree3 = builder3(&[box3(0., 0., 0.)]).finish_f32().unwrap();
    assert!(!tree2.search_within_any(box2(1e-200, 0.), 1e-210));
    assert!(tree3.search_within_any(box3(0., 0., 1e-200), 1e-200));
    #[cfg(feature = "simd")]
    {
        let tree2 = builder2(&[box2(0., 0.)]).finish_simd_f32().unwrap();
        let tree3 = builder3(&[box3(0., 0., 0.)]).finish_simd_f32().unwrap();
        assert!(!tree2.search_within_any(box2(1e-200, 0.), 1e-210));
        assert!(tree3.search_within_any(box3(0., 0., 1e-200), 1e-200));
    }
}
