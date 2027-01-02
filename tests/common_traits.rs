//! `Clone`, `Debug` and `is_empty` on every index type.

use packed_spatial_index::{
    Box2D, Box3D, Index2DBuilder, Index2DView, Index3DBuilder, Index3DView,
};

fn builder_2d(n: usize) -> Index2DBuilder {
    let mut b = Index2DBuilder::new(n);
    for i in 0..n {
        let x = i as f64;
        b.add(Box2D::new(x, 0.0, x + 0.5, 1.0));
    }
    b
}

fn builder_3d(n: usize) -> Index3DBuilder {
    let mut b = Index3DBuilder::new(n);
    for i in 0..n {
        let x = i as f64;
        b.add(Box3D::new(x, 0.0, 0.0, x + 0.5, 1.0, 1.0));
    }
    b
}

/// The clone answers alike, and `Debug` names the type and its item count
/// without growing with the index.
macro_rules! check {
    ($index:expr, $name:literal, $n:expr, $window:expr) => {{
        let index = $index;
        let copy = index.clone();
        assert_eq!(copy.search($window), index.search($window));
        assert_eq!(copy.extent(), index.extent());
        assert_eq!(index.is_empty(), $n == 0);
        let text = format!("{index:?}");
        let head = format!("{} {{ num_items: {}, node_size: 16, extent: ", $name, $n);
        assert!(text.starts_with(&head), "{text}");
        assert!(text.len() < 220, "{text}");
    }};
}

#[test]
fn every_index_type_has_them() {
    let w2 = Box2D::new(3.0, 0.0, 40.0, 1.0);
    let w3 = Box3D::new(3.0, 0.0, 0.0, 40.0, 1.0, 1.0);
    for n in [0, 1, 500] {
        let bytes2 = builder_2d(n).finish().unwrap().to_bytes();
        let bytes3 = builder_3d(n).finish().unwrap().to_bytes();
        check!(builder_2d(n).finish().unwrap(), "Index2D", n, w2);
        check!(builder_3d(n).finish().unwrap(), "Index3D", n, w3);
        check!(
            Index2DView::from_bytes(&bytes2).unwrap(),
            "Index2DView",
            n,
            w2
        );
        check!(
            Index3DView::from_bytes(&bytes3).unwrap(),
            "Index3DView",
            n,
            w3
        );

        #[cfg(feature = "simd")]
        {
            use packed_spatial_index::{SimdIndex2DView, SimdIndex3DView};
            check!(builder_2d(n).finish_simd().unwrap(), "SimdIndex2D", n, w2);
            check!(builder_3d(n).finish_simd().unwrap(), "SimdIndex3D", n, w3);
            let view = SimdIndex2DView::from_bytes(&bytes2).unwrap();
            check!(view, "SimdIndex2DView", n, w2);
            let view = SimdIndex3DView::from_bytes(&bytes3).unwrap();
            check!(view, "SimdIndex3DView", n, w3);
        }

        #[cfg(feature = "f32-storage")]
        {
            check!(builder_2d(n).finish_f32().unwrap(), "Index2DF32", n, w2);
            check!(builder_3d(n).finish_f32().unwrap(), "Index3DF32", n, w3);
        }

        #[cfg(all(feature = "simd", feature = "f32-storage"))]
        {
            use packed_spatial_index::{
                SimdIndex2DF32, SimdIndex2DF32View, SimdIndex3DF32, SimdIndex3DF32View,
            };
            // From files with a payload, which these box-only types ignore.
            let blobs = vec![[7u8]; n];
            let index = builder_2d(n).finish_f32().unwrap();
            let bytes = index.serialize().payloads(&blobs).to_bytes().unwrap();
            let simd = SimdIndex2DF32::from_bytes(&bytes).unwrap();
            let view = SimdIndex2DF32View::from_bytes(&bytes).unwrap();
            assert_eq!(simd.search(w2).len(), index.search(w2).len());
            assert_eq!(view.search(w2).len(), index.search(w2).len());
            check!(simd, "SimdIndex2DF32", n, w2);
            check!(view, "SimdIndex2DF32View", n, w2);
            let index = builder_3d(n).finish_f32().unwrap();
            let bytes = index.serialize().payloads(&blobs).to_bytes().unwrap();
            let simd = SimdIndex3DF32::from_bytes(&bytes).unwrap();
            let view = SimdIndex3DF32View::from_bytes(&bytes).unwrap();
            assert_eq!(simd.search(w3).len(), index.search(w3).len());
            assert_eq!(view.search(w3).len(), index.search(w3).len());
            check!(simd, "SimdIndex3DF32", n, w3);
            check!(view, "SimdIndex3DF32View", n, w3);
        }

        #[cfg(feature = "stream")]
        {
            use packed_spatial_index::{SliceReader, StreamIndex2D};
            let stream = StreamIndex2D::open(SliceReader::new(bytes2)).unwrap();
            let text = format!("{stream:?}");
            assert!(text.starts_with("StreamIndex2D { num_items: "), "{text}");
        }
    }
}
