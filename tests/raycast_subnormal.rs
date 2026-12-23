use std::ops::ControlFlow;

use packed_spatial_index::{
    Box2D, Box3D, Index2DBuilder, Index2DView, Index3DBuilder, Index3DView, Point2D, Point3D,
    Ray2D, Ray3D,
};

// The fixture moves along X only. Scale the coordinates and direction together
// to keep the reference division in the ordinary f64 range.
fn axis_entry(origin: f64, dir: f64, limit: f64, lo: f64, hi: f64) -> Option<f64> {
    if !dir.is_finite() {
        return None;
    }
    if dir == 0.0 {
        return (lo <= origin && origin <= hi).then_some(0.0);
    }
    let scale = if dir.is_subnormal() {
        (1u64 << 40) as f64
    } else {
        1.0
    };
    let (near, far) = if dir > 0.0 { (lo, hi) } else { (hi, lo) };
    let entry = ((near * scale - origin * scale) / (dir * scale)).max(0.0);
    let exit = (far * scale - origin * scale) / (dir * scale);
    (entry <= exit && entry <= limit).then_some(entry)
}

fn check_hits(mut hits: Vec<usize>, expected: &[usize]) {
    hits.sort_unstable();
    assert_eq!(hits, expected);
}

macro_rules! check_ray {
    ($index:expr, $ray:expr, $expected:expr, $entry:expr) => {{
        let index = &$index;
        let ray = $ray;
        check_hits(index.raycast(ray), $expected);
        assert_eq!(index.raycast_any(ray), !$expected.is_empty());
        let mut hits = Vec::new();
        let _ = index.raycast_each(ray, |id, t| {
            hits.push((id, t));
            ControlFlow::<()>::Continue(())
        });
        assert!(hits.windows(2).all(|pair| pair[0].1 <= pair[1].1));
        check_hits(hits.into_iter().map(|(id, _)| id).collect(), $expected);
        match (index.raycast_closest(ray), $entry) {
            (Some((id, t)), Some(entry)) => {
                assert!($expected.contains(&id));
                assert!((t - entry).abs() <= entry * 1e-14);
            }
            (None, None) => {}
            (got, want) => panic!("closest hit {got:?}, expected entry {want:?}"),
        }
    }};
}

#[test]
fn raycasts_agree_with_axis_oracle_on_overflowing_reciprocals() {
    let tiny = f64::from_bits(1 << 44);
    for (bounds, cases) in [
        (
            [(0., 1.), (0., 1.), (0., 1.), (2., 3.)],
            vec![
                (1., -tiny, 10.),
                (1., tiny, 10.),
                (1., -0.0, 0.),
                (1.5, 0., 10.),
                (1., f64::INFINITY, 10.),
                (1., f64::NAN, 10.),
                (1., f32::from_bits(1) as f64, 10.),
                (1.5, 1., 0.5),
            ],
        ),
        (
            [
                (tiny, tiny),
                (2. * tiny, 3. * tiny),
                (3. * tiny, 4. * tiny),
                (5. * tiny, 6. * tiny),
            ],
            vec![
                (0., tiny, 0.5),
                (0., tiny, 1.),
                (0., tiny, 3.),
                (0., tiny, f64::INFINITY),
                (4. * tiny, -tiny, 2.),
                (4. * tiny, -tiny, 0.),
            ],
        ),
    ] {
        let mut a = Index2DBuilder::new(4);
        let mut b = Index3DBuilder::new(4);
        #[cfg(feature = "simd")]
        let (mut sa, mut sb) = (Index2DBuilder::new(4), Index3DBuilder::new(4));
        for (lo, hi) in bounds {
            let aabb2 = Box2D::new(lo, 0., hi, 1.);
            let aabb3 = Box3D::new(lo, 0., 0., hi, 1., 1.);
            a.add(aabb2);
            b.add(aabb3);
            #[cfg(feature = "simd")]
            {
                sa.add(aabb2);
                sb.add(aabb3);
            }
        }
        let (a, b) = (a.finish().unwrap(), b.finish().unwrap());
        let (bytes2, bytes3) = (a.to_bytes(), b.to_bytes());
        let view2 = Index2DView::from_bytes(&bytes2).unwrap();
        let view3 = Index3DView::from_bytes(&bytes3).unwrap();
        #[cfg(feature = "simd")]
        let (sa, sb) = (sa.finish_simd().unwrap(), sb.finish_simd().unwrap());
        #[cfg(feature = "simd")]
        let (soa2, soa3) = (sa.to_bytes(), sb.to_bytes());
        #[cfg(feature = "simd")]
        let (simd_view2, simd_view3) = (
            packed_spatial_index::SimdIndex2DView::from_bytes(&soa2).unwrap(),
            packed_spatial_index::SimdIndex3DView::from_bytes(&soa3).unwrap(),
        );
        for (origin, dir, cutoff) in cases {
            let hits: Vec<_> = bounds
                .iter()
                .enumerate()
                .filter_map(|(id, &(lo, hi))| {
                    axis_entry(origin, dir, cutoff, lo, hi).map(|t| (id, t))
                })
                .collect();
            let expected: Vec<_> = hits.iter().map(|&(id, _)| id).collect();
            let entry = hits.iter().map(|&(_, t)| t).reduce(f64::min);
            let ray2 = Ray2D::new(Point2D::new(origin, 0.5), dir, -0.0, cutoff);
            let ray3 = Ray3D::new(Point3D::new(origin, 0.5, 0.5), dir, -0.0, 0., cutoff);
            check_ray!(a, ray2, &expected, entry);
            check_ray!(b, ray3, &expected, entry);
            check_ray!(view2, ray2, &expected, entry);
            check_ray!(view3, ray3, &expected, entry);
            #[cfg(feature = "simd")]
            {
                check_ray!(sa, ray2, &expected, entry);
                check_ray!(sb, ray3, &expected, entry);
                check_ray!(simd_view2, ray2, &expected, entry);
                check_ray!(simd_view3, ray3, &expected, entry);
                let mut hits = Vec::new();
                sa.raycast_wide_into(ray2, &mut hits);
                check_hits(hits, &expected);
                let mut hits = Vec::new();
                sa.raycast_avx2_into(ray2, &mut hits);
                check_hits(hits, &expected);
                let mut hits = Vec::new();
                sb.raycast_avx512_compress_into::<true>(ray3, &mut hits);
                check_hits(hits, &expected);
                assert_eq!(sb.raycast_any_kernel::<0>(ray3), !expected.is_empty());
            }
        }
    }
}

#[cfg(feature = "f32-storage")]
#[test]
fn f32_boxes_keep_f64_ray_directions() {
    let dir = -f64::from_bits(1 << 44);
    let mut a = Index2DBuilder::new(4);
    let mut b = Index3DBuilder::new(4);
    for (lo, hi) in [(0., 1.), (0., 1.), (0., 1.), (2., 3.)] {
        a.add(Box2D::new(lo, 0., hi, 1.));
        b.add(Box3D::new(lo, 0., 0., hi, 1., 1.));
    }
    let a = a.finish_f32().unwrap();
    let b = b.finish_f32().unwrap();
    check_hits(
        a.raycast(Ray2D::new(Point2D::new(1., 0.5), dir, 0., 10.)),
        &[0, 1, 2],
    );
    check_hits(
        b.raycast(Ray3D::new(Point3D::new(1., 0.5, 0.5), dir, 0., 0., 10.)),
        &[0, 1, 2],
    );
}
