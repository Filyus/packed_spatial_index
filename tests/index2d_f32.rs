//! Scalar `Index2DF32`: native f32 build, conservative superset of `Index2D`.
#![cfg(feature = "f32-storage")]

use std::collections::HashSet;

use packed_spatial_index::{Box2D, Index2DBuilder, NeighborWorkspace, Point2D, Triangle2D};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn build_both(
    seed: u64,
    n: usize,
) -> (
    packed_spatial_index::Index2D,
    packed_spatial_index::Index2DF32,
) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut b1 = Index2DBuilder::new(n).node_size(16);
    let mut b2 = Index2DBuilder::new(n).node_size(16);
    for _ in 0..n {
        let (x, y) = (
            rng.random_range(0.0..1000.0f64),
            rng.random_range(0.0..1000.0),
        );
        let b = Box2D::new(
            x,
            y,
            x + rng.random_range(0.1..8.0),
            y + rng.random_range(0.1..8.0),
        );
        b1.add(b);
        b2.add(b);
    }
    (b1.finish().unwrap(), b2.finish_f32().unwrap())
}

#[test]
fn scalar_f32_neighbors_exact_matches_f64_and_simd() {
    use packed_spatial_index::{Index2DF32, Point2D};
    let mut rng = StdRng::seed_from_u64(0x77AA);
    let n = 5_000;
    let mut boxes = Vec::with_capacity(n);
    let mut b1 = Index2DBuilder::new(n).node_size(16);
    let mut b2 = Index2DBuilder::new(n).node_size(16);
    for _ in 0..n {
        let x = rng.random_range(0.0..1000.0f64);
        let y = rng.random_range(0.0..1000.0);
        let bx = Box2D::new(
            x,
            y,
            x + rng.random_range(0.1..8.0),
            y + rng.random_range(0.1..8.0),
        );
        boxes.push(bx);
        b1.add(bx);
        b2.add(bx);
    }
    let f64_index = b1.finish().unwrap();
    let scalar: Index2DF32 = b2.finish_f32().unwrap();
    #[cfg(feature = "simd")]
    let simd = {
        let mut bs = Index2DBuilder::new(n).node_size(16);
        for &bx in &boxes {
            bs.add(bx);
        }
        bs.finish_simd_f32().unwrap()
    };

    let mut q = StdRng::seed_from_u64(0x9090);
    for _ in 0..150 {
        let p = Point2D::new(q.random_range(0.0..1000.0), q.random_range(0.0..1000.0));
        // Exact f32-refined kNN equals the f64 index's kNN (set-equal; ties are
        // vanishingly rare with random float gap distances).
        let exact: HashSet<usize> = scalar
            .neighbors_exact(p, 5, |i| boxes[i])
            .into_iter()
            .collect();
        let f64n: HashSet<usize> = f64_index.neighbors(p, 5).into_iter().collect();
        assert_eq!(
            exact, f64n,
            "scalar f32 exact kNN must match f64 kNN at {p:?}"
        );
        // Conservative kNN returns k results.
        assert_eq!(scalar.neighbors(p, 5).len(), 5);
        // The scalar and SIMD f32 indexes are field-identical, so kNN is identical.
        #[cfg(feature = "simd")]
        assert_eq!(scalar.neighbors(p, 5), simd.neighbors(p, 5));
    }
}

#[test]
fn search_is_a_conservative_superset() {
    let (f64_index, f32_index) = build_both(0x2F32, 20_000);
    assert_eq!(f32_index.num_items(), 20_000);
    let mut rng = StdRng::seed_from_u64(0xBEEF);
    let (mut tot64, mut tot32) = (0usize, 0usize);
    for _ in 0..200 {
        let x = rng.random_range(0.0..1000.0);
        let y = rng.random_range(0.0..1000.0);
        let q = Box2D::new(x, y, x + 40.0, y + 40.0);
        let exact: HashSet<usize> = f64_index.search(q).into_iter().collect();
        let got: HashSet<usize> = f32_index.search(q).into_iter().collect();
        assert!(exact.is_subset(&got), "compact index missed a hit");
        tot64 += exact.len();
        tot32 += got.len();
    }
    assert!(
        tot32 <= tot64 + tot64 / 100 + 200,
        "fp blowup: {tot32} vs {tot64}"
    );
}

#[cfg(feature = "simd")]
#[test]
fn simd_f32_search_matches_scalar_f32_exactly() {
    // Both round the query inward, so the SIMD and scalar f32 indexes return the
    // identical tight superset (not just each a superset of f64).
    let mut rng = StdRng::seed_from_u64(0x51D2);
    let bs: Vec<Box2D> = (0..20_000)
        .map(|_| {
            let (x, y) = (
                rng.random_range(0.0..1000.0f64),
                rng.random_range(0.0..1000.0),
            );
            Box2D::new(
                x,
                y,
                x + rng.random_range(0.1..8.0),
                y + rng.random_range(0.1..8.0),
            )
        })
        .collect();
    let mut b_scalar = Index2DBuilder::new(bs.len()).node_size(16);
    let mut b_simd = Index2DBuilder::new(bs.len()).node_size(16);
    for &b in &bs {
        b_scalar.add(b);
        b_simd.add(b);
    }
    let scalar = b_scalar.finish_f32().unwrap();
    let simd = b_simd.finish_simd_f32().unwrap();
    let mut rng = StdRng::seed_from_u64(0x6061);
    for _ in 0..200 {
        let x = rng.random_range(0.0..1000.0);
        let y = rng.random_range(0.0..1000.0);
        let q = Box2D::new(x, y, x + 40.0, y + 40.0);
        let mut a = scalar.search(q);
        let mut b = simd.search(q);
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);
    }
}

#[test]
fn search_exact_matches_f64_exactly() {
    // The inward-rounded f32 query compares f32-vs-f32 yet, with box_at returning
    // the true f64 boxes, exact search has no false positives -> identical to the
    // f64 index's search.
    let mut rng = StdRng::seed_from_u64(0x2E7A);
    let bs: Vec<Box2D> = (0..20_000)
        .map(|_| {
            let (x, y) = (
                rng.random_range(0.0..1000.0f64),
                rng.random_range(0.0..1000.0),
            );
            Box2D::new(
                x,
                y,
                x + rng.random_range(0.1..8.0),
                y + rng.random_range(0.1..8.0),
            )
        })
        .collect();
    let mut b1 = Index2DBuilder::new(bs.len()).node_size(16);
    let mut b2 = Index2DBuilder::new(bs.len()).node_size(16);
    for &b in &bs {
        b1.add(b);
        b2.add(b);
    }
    let f64_index = b1.finish().unwrap();
    let compact = b2.finish_f32().unwrap();

    let mut rng = StdRng::seed_from_u64(0x9B9B);
    for _ in 0..200 {
        let x = rng.random_range(0.0..1000.0);
        let y = rng.random_range(0.0..1000.0);
        let q = Box2D::new(x, y, x + 40.0, y + 40.0);
        let mut exact = compact.search_exact(q, |id| bs[id]);
        let mut f64_hits = f64_index.search(q);
        exact.sort_unstable();
        f64_hits.sort_unstable();
        assert_eq!(exact, f64_hits);
        let conservative: HashSet<usize> = compact.search(q).into_iter().collect();
        assert!(exact.iter().all(|id| conservative.contains(id)));
        assert_eq!(compact.search_exact_any(q, |id| bs[id]), !exact.is_empty());
        if let Some(f) = compact.search_exact_first(q, |id| bs[id]) {
            assert!(exact.contains(&f));
        }
    }
}

#[test]
fn from_triangles_builds_a_queryable_index() {
    let tris: Vec<Triangle2D> = (0..300)
        .map(|i| {
            let v = i as f64;
            Triangle2D::new([v, v], [v + 1.0, v], [v, v + 2.0])
        })
        .collect();
    let index = packed_spatial_index::Index2DF32::from_triangles(&tris).unwrap();
    assert_eq!(index.num_items(), 300);
    assert!(!index.search(Box2D::new(9.0, 9.0, 14.0, 14.0)).is_empty());
}

#[test]
fn f32_knn_rejects_nan_point_and_accepts_negative_zero_cutoff() {
    let mut builder = Index2DBuilder::new(1);
    builder.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
    let index = builder.finish_f32().unwrap();

    assert_eq!(
        index.neighbors_within(Point2D::new(0.5, 0.5), 4, -0.0),
        vec![0]
    );
    let nan = Point2D::new(f64::NAN, 0.5);
    assert!(index.neighbors(nan, 4).is_empty());
    assert!(index.neighbors_within(nan, 4, 10.0).is_empty());

    let mut out = vec![usize::MAX];
    index.neighbors_into(nan, 4, 10.0, &mut out);
    assert!(out.is_empty());

    let mut workspace = NeighborWorkspace::with_capacity(8, 8);
    assert!(
        index
            .neighbors_with(nan, 4, 10.0, &mut workspace)
            .is_empty()
    );
}

/// The buffer-reusing searches and the raycast family against the two
/// allocating forms, `search` and `raycast`, and against the `f64` index.
#[test]
fn reused_buffers_and_raycast_forms_agree() {
    use packed_spatial_index::{Ray2D, SearchWorkspace};
    use std::ops::ControlFlow;

    let (f64_index, index) = build_both(0x5EED, 20_000);
    let mut rng = StdRng::seed_from_u64(0xF00D);
    let mut workspace = SearchWorkspace::new();
    let mut out = vec![usize::MAX; 3]; // stale content must not survive
    let (mut hit, mut missed) = (0, 0);
    for round in 0..400 {
        let side: f64 = if round % 2 == 0 { 5.0 } else { 600.0 };
        let (x, y) = (
            rng.random_range(-50.0..1000.0),
            rng.random_range(-50.0..1000.0),
        );
        let window = Box2D::new(x, y, x + side, y + side);
        let want = index.search(window);
        assert_eq!(index.count(window), want.len());
        index.search_into(window, &mut out);
        assert_eq!(out, want);
        assert_eq!(index.search_with(window, &mut workspace), want);

        let origin = Point2D::new(x, y);
        let (dx, dy) = (rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0));
        let ray = Ray2D::new(origin, dx, dy, side);
        for ray in [ray, Ray2D::new(Point2D::new(x, y), 0.0, 1.0, side)] {
            let mut want = index.raycast(ray);
            index.raycast_into(ray, &mut out);
            assert_eq!(out, want);
            assert_eq!(index.raycast_any(ray), !want.is_empty());
            if want.is_empty() {
                missed += 1;
            } else {
                hit += 1;
            }

            // In entry order, over the same items.
            let mut seen: Vec<(usize, f64)> = Vec::new();
            let flow = index.raycast_each(ray, |id, t| {
                seen.push((id, t));
                ControlFlow::<()>::Continue(())
            });
            assert_eq!(flow, ControlFlow::Continue(()));
            assert!(seen.windows(2).all(|w| w[0].1 <= w[1].1));
            let mut ids: Vec<usize> = seen.iter().map(|&(id, _)| id).collect();
            ids.sort_unstable();
            want.sort_unstable();
            assert_eq!(ids, want);

            // Every f64 hit is there and is entered no later than in f64.
            let _ = f64_index.raycast_each(ray, |id, t| {
                let (_, t32) = seen.iter().find(|s| s.0 == id).expect("a missed hit");
                assert!(*t32 <= t, "entry {t32} after the f64 entry {t}");
                ControlFlow::<()>::Continue(())
            });

            // Breaking hands the value back.
            let first = index.raycast_each(ray, |id, _| ControlFlow::Break(id));
            assert_eq!(first.is_break(), !want.is_empty());
        }
    }
    assert!(hit > 50 && missed > 50, "{hit} hit, {missed} missed");

    let empty = Index2DBuilder::new(0).finish_f32().unwrap();
    empty.search_into(Box2D::new(0.0, 0.0, 1.0, 1.0), &mut out);
    assert!(out.is_empty());
    out.push(7);
    let ray = Ray2D::new(Point2D::new(0.0, 0.0), 1.0, 0.0, 9.0);
    empty.raycast_into(ray, &mut out);
    assert!(out.is_empty());
    assert!(!empty.raycast_any(ray));
    let flow = empty.raycast_each(ray, |_, _| ControlFlow::Break(()));
    assert_eq!(flow, ControlFlow::Continue(()));
}
