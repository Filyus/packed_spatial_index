#![cfg(feature = "simd")]

//! Persistence interop between the AoS (`Index2D`/`Index3D`) and SoA/SIMD
//! (`SimdIndex2D`/`SimdIndex3D`) indexes. They share the canonical `PSINDEX`
//! format, so bytes written by one must load into the other.

use packed_spatial_index::{
    Box2D, Box3D, Index2D, Index2DBuilder, Index3D, Index3DBuilder, SimdIndex2D, SimdIndex2DView,
    SimdIndex3D, SimdIndex3DView,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn boxes_2d(n: usize, seed: u64) -> Vec<Box2D> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| {
            let x: f64 = rng.random_range(0.0..1_000.0);
            let y: f64 = rng.random_range(0.0..1_000.0);
            let w: f64 = rng.random_range(0.1..20.0);
            let h: f64 = rng.random_range(0.1..20.0);
            Box2D::new(x, y, x + w, y + h)
        })
        .collect()
}

fn boxes_3d(n: usize, seed: u64) -> Vec<Box3D> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| {
            let x: f64 = rng.random_range(0.0..1_000.0);
            let y: f64 = rng.random_range(0.0..1_000.0);
            let z: f64 = rng.random_range(0.0..1_000.0);
            let dx: f64 = rng.random_range(0.1..20.0);
            let dy: f64 = rng.random_range(0.1..20.0);
            let dz: f64 = rng.random_range(0.1..20.0);
            Box3D::new(x, y, z, x + dx, y + dy, z + dz)
        })
        .collect()
}

#[test]
fn simd2d_bytes_match_aos_and_round_trip() {
    let boxes = boxes_2d(5_000, 0x501);
    let mut aos = Index2DBuilder::new(boxes.len()).node_size(16);
    let mut simd = Index2DBuilder::new(boxes.len()).node_size(16);
    for &b in &boxes {
        aos.add(b);
        simd.add(b);
    }
    let aos = aos.finish().unwrap();
    let simd = simd.finish_simd().unwrap();

    // Byte-for-byte identical serialization.
    assert_eq!(simd.to_bytes(), aos.to_bytes());

    // to_bytes_into matches to_bytes.
    let mut buf = Vec::new();
    simd.to_bytes_into(&mut buf);
    assert_eq!(buf, simd.to_bytes());

    // Cross-load both directions, then compare query results.
    let from_aos_bytes = SimdIndex2D::from_bytes(&aos.to_bytes()).unwrap();
    let from_simd_bytes = Index2D::from_bytes(&simd.to_bytes()).unwrap();
    let round = SimdIndex2D::from_bytes(&simd.to_bytes()).unwrap();

    let mut rng = StdRng::seed_from_u64(0xC0FFEE);
    for _ in 0..300 {
        let x: f64 = rng.random_range(0.0..1_000.0);
        let y: f64 = rng.random_range(0.0..1_000.0);
        let w: f64 = rng.random_range(1.0..100.0);
        let q = Box2D::new(x, y, x + w, y + w);

        let mut expected = aos.search(q);
        expected.sort_unstable();
        for got in [
            from_aos_bytes.search(q),
            from_simd_bytes.search(q),
            round.search(q),
        ] {
            let mut got = got;
            got.sort_unstable();
            assert_eq!(expected, got);
        }
    }
}

#[test]
fn simd3d_bytes_match_aos_and_round_trip() {
    let boxes = boxes_3d(5_000, 0x503);
    let mut aos = Index3DBuilder::new(boxes.len()).node_size(16);
    let mut simd = Index3DBuilder::new(boxes.len()).node_size(16);
    for &b in &boxes {
        aos.add(b);
        simd.add(b);
    }
    let aos = aos.finish().unwrap();
    let simd = simd.finish_simd().unwrap();

    assert_eq!(simd.to_bytes(), aos.to_bytes());

    let mut buf = Vec::new();
    simd.to_bytes_into(&mut buf);
    assert_eq!(buf, simd.to_bytes());

    let from_aos_bytes = SimdIndex3D::from_bytes(&aos.to_bytes()).unwrap();
    let from_simd_bytes = Index3D::from_bytes(&simd.to_bytes()).unwrap();
    let round = SimdIndex3D::from_bytes(&simd.to_bytes()).unwrap();

    let mut rng = StdRng::seed_from_u64(0xBEEF);
    for _ in 0..300 {
        let x: f64 = rng.random_range(0.0..1_000.0);
        let y: f64 = rng.random_range(0.0..1_000.0);
        let z: f64 = rng.random_range(0.0..1_000.0);
        let w: f64 = rng.random_range(1.0..120.0);
        let q = Box3D::new(x, y, z, x + w, y + w, z + w);

        let mut expected = aos.search(q);
        expected.sort_unstable();
        for got in [
            from_aos_bytes.search(q),
            from_simd_bytes.search(q),
            round.search(q),
        ] {
            let mut got = got;
            got.sort_unstable();
            assert_eq!(expected, got);
        }
    }
}

#[test]
fn simd_loaders_ignore_a_payload() {
    const N: usize = 200;
    let blobs: Vec<Vec<u8>> = (0..N).map(|i| vec![i as u8; i % 7]).collect();

    let mut builder = Index2DBuilder::new(N);
    for i in 0..N {
        let x = i as f64;
        builder.add(Box2D::new(x, 0.0, x + 0.5, 1.0));
    }
    let index = builder.finish().unwrap();
    let bytes = index.to_bytes_with_payloads(&blobs).unwrap();
    let window = Box2D::new(20.0, 0.0, 60.0, 1.0);
    let mut want = index.search(window);
    want.sort_unstable();
    let simd = SimdIndex2D::from_bytes(&bytes).unwrap();
    let view = SimdIndex2DView::from_bytes(&bytes).unwrap();
    for mut got in [simd.search(window), view.search(window)] {
        got.sort_unstable();
        assert_eq!(got, want);
    }

    let mut builder = Index3DBuilder::new(N);
    for i in 0..N {
        let x = i as f64;
        builder.add(Box3D::new(x, 0.0, 0.0, x + 0.5, 1.0, 1.0));
    }
    let index = builder.finish().unwrap();
    let bytes = index.to_bytes_with_payloads(&blobs).unwrap();
    let window = Box3D::new(20.0, 0.0, 0.0, 60.0, 1.0, 1.0);
    let mut want = index.search(window);
    want.sort_unstable();
    let simd = SimdIndex3D::from_bytes(&bytes).unwrap();
    let view = SimdIndex3DView::from_bytes(&bytes).unwrap();
    for mut got in [simd.search(window), view.search(window)] {
        got.sort_unstable();
        assert_eq!(got, want);
    }
}

#[test]
fn simd_from_bytes_rejects_wrong_dimension() {
    let b2 = boxes_2d(64, 0x1);
    let mut a2 = Index2DBuilder::new(b2.len());
    for &b in &b2 {
        a2.add(b);
    }
    let bytes2d = a2.finish().unwrap().to_bytes();

    let b3 = boxes_3d(64, 0x2);
    let mut a3 = Index3DBuilder::new(b3.len());
    for &b in &b3 {
        a3.add(b);
    }
    let bytes3d = a3.finish().unwrap().to_bytes();

    // A 3D blob must not load as a 2D SIMD index, and vice versa.
    assert!(SimdIndex2D::from_bytes(&bytes3d).is_err());
    assert!(SimdIndex3D::from_bytes(&bytes2d).is_err());
}
