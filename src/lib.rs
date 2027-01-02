//! Packed static spatial index for 2D and 3D axis-aligned bounding boxes.
//!
//! The canonical flow is [`Index2DBuilder`] -> [`Index2D`] -> [`Index2D::search`].
//! With the `simd` feature, `Index2DBuilder::finish_simd` and
//! `Index3DBuilder::finish_simd` build `SimdIndex2D` and `SimdIndex3D`, which
//! share the same query API backed by SoA layouts and SIMD traversal.
//! Indexes also serialize with `to_bytes` and load back as owned indexes or as
//! zero-copy views ([`Index2DView`], [`Index3DView`]).
//!
//! # Queries
//!
//! Every query is a method on the index types ([`Index2D`] / [`Index3D`], the
//! SIMD indexes, and the zero-copy views), so docs.rs lists them on each type's
//! page (e.g. [`Index2D`]); the only crate-level free items are small distance
//! helpers such as [`haversine_distance_2d`]. Range and ray results are item
//! indices in insertion order.
//!
//! Each query below comes in several forms, and the one you reach for first is
//! usually not [`search`](Index2D::search): it returns an owned `Vec`, so a
//! boolean test wants [`any`](Index2D::any) (stops at the first hit, allocates
//! nothing) rather than `search(..).is_empty()`, a hot loop wants
//! `search_into` / `search_with` (reused buffers), a hit count wants
//! [`count`](Index2D::count) rather than `search(..).len()`, a fold wants
//! [`visit`](Index2D::visit), and an early exit wants
//! [`search_iter`](Index2D::search_iter). Each of those ends the traversal
//! early or writes into a buffer you own, so none of them is `search` with a
//! filter on top.
//!
//! * **Range / overlap** — [`search`](Index2D::search) (plus `search_into`
//!   / `search_with` / lazy [`search_iter`](Index2D::search_iter)),
//!   [`any`](Index2D::any), [`first`](Index2D::first),
//!   [`count`](Index2D::count), and
//!   [`visit`](Index2D::visit) accept `Box2D` / `Box3D` and borrowed region
//!   geometry implementing [`Overlaps2D`] or [`Overlaps3D`] (`Triangle2D`,
//!   `ConvexPolygon2D`, `Frustum3D` — the last one narrowed to the pixels around
//!   a cursor turns the same query into 3D picking, see [`Frustum3D`]).
//! * **Nearest neighbors** — from a point [`neighbors`](Index2D::neighbors)
//!   (plus `_within` / `_into` / `_with` /
//!   [`neighbors_each`](Index2D::neighbors_each)) or from a box
//!   [`neighbors_of_box`](Index2D::neighbors_of_box) and its variants; or under a
//!   custom distance metric with [`neighbors_metric`](Index2D::neighbors_metric)
//!   (e.g. great-circle distance via [`haversine_distance_2d`]).
//! * **Ordered region** — the same region geometry, but emitted in nondecreasing
//!   order of a key you supply, so a budget can stop the traversal early:
//!   [`search_ordered`](Index2D::search_ordered) (plus `_into` and
//!   [`search_ordered_each`](Index2D::search_ordered_each)). With
//!   [`view_depth_3d`] as the key, a `Frustum3D` query yields objects front to
//!   back.
//! * **Pick (3D)** — the click-in-a-viewport order: [`search_pick`](Index3D::search_pick)
//!   / [`search_pick_each`](Index3D::search_pick_each) emit a region's candidates by
//!   squared distance from a ray, ties by ray entry depth, so the first hit is
//!   the box under the cursor.
//! * **Ray segment** — [`raycast`](Index2D::raycast) (all hits),
//!   [`raycast_closest`](Index2D::raycast_closest) (nearest box entered), and
//!   [`raycast_each`](Index2D::raycast_each).
//! * **Spatial join** — [`join`](Index2D::join) /
//!   [`join_each`](Index2D::join_each) between two indexes,
//!   [`pairs`](Index2D::pairs) /
//!   [`pairs_each`](Index2D::pairs_each) within one, and the distance
//!   forms: [`join_within`](Index2D::join_within) for pairs within `max_distance`,
//!   [`anti_join_within`](Index2D::anti_join_within) for the unpaired items,
//!   and [`pairs_within_components`](Index2D::pairs_within_components)
//!   for the components of the distance graph.
//! # Quick Start
//! ```
//! use packed_spatial_index::{Index2DBuilder, Box2D};
//!
//! let mut builder = Index2DBuilder::new(2);
//! builder.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
//! builder.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
//! let index = builder.finish().unwrap();
//!
//! assert_eq!(index.search(Box2D::new(0.0, 0.0, 2.0, 2.0)), vec![0]);
//! ```
//!
//! # Cargo Features
//! * `parallel` (default): adaptive parallel builds through rayon.
//! * `simd` (default): SIMD search/raycast through `wide` and x86-64 AVX-512.
//! * `f32-storage`: compact f32-storage SIMD indexes.
//! * `stream`: query a serialized index over a `RangeReader` (local file or
//!   remote object) without loading the whole file. No extra dependencies.
//! * `async`: query over an `AsyncRangeReader` for async I/O sources (browser /
//!   edge worker over HTTP range or object storage). Implies `stream`.

// On docs.rs (built with `--cfg docsrs` on nightly), auto-render "Available on
// crate feature X" badges for feature-gated items from their `#[cfg]`s.
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(docsrs, doc(auto_cfg))]

// Compile the README's Rust examples as doctests (so they cannot rot) without
// making the README the docs.rs landing page. This keeps the README's in-repo
// links relative — they resolve on GitHub and crates.io, which render the
// README; docs.rs renders the crate-level docs above instead.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

#[cfg(doctest)]
#[doc = include_str!("../docs/api.md")]
struct ApiDoctests;

#[cfg(doctest)]
#[doc = include_str!("../docs/guide.md")]
struct GuideDoctests;

#[cfg(doctest)]
#[doc = include_str!("../docs/persistence.md")]
struct PersistenceDoctests;

mod aggregates;
mod build;
mod builder2d;
mod builder3d;
mod capsule;
mod cone;
mod config;
mod debug;
mod estimate;
#[cfg(feature = "f32-storage")]
mod f32_storage;
mod frustum;
mod geometry;
mod halfspace;
mod hilbert2d;
mod index2d;
#[cfg(feature = "f32-storage")]
mod index2d_f32;
#[cfg(feature = "simd")]
mod index2d_soa;
mod index3d;
#[cfg(feature = "f32-storage")]
mod index3d_f32;
#[cfg(feature = "simd")]
mod index3d_soa;
mod join;
#[cfg(feature = "simd")]
mod leftpack;
mod neighbors;
mod nodes;
mod ordered;
#[cfg(test)]
mod overlaps_tests;
mod persistence;
mod polygon;
mod range;
mod ray;
mod raycast;
mod sort2d;
mod sort3d;
#[cfg(feature = "stream")]
mod stream;
mod traversal;
mod tree;
mod tree_access;
mod triangle;

pub use aggregates::{Aggregate, Aggregates, AggregatesView, NodeDecision};
pub use build::BuildError;
pub use builder2d::Index2DBuilder;
pub use builder3d::Index3DBuilder;
pub use capsule::{Capsule2D, Capsule3D};
pub use cone::{Cone3D, Cone3DError};
pub use config::DEFAULT_NODE_SIZE;
#[cfg(feature = "parallel")]
pub use config::DEFAULT_PARALLEL_MIN_ITEMS;
pub use estimate::Estimate;
pub use frustum::{ClipSpaceZ, Frustum3D, FrustumRayError};
pub use geometry::{BoundsError, Box2D, Box3D, Overlaps2D, Overlaps3D, Point2D, Point3D};
pub use halfspace::{HalfSpace2D, HalfSpace3D};
#[doc(hidden)]
pub use index2d::SearchQuery2D;
pub use index2d::{Index2D, Index2DView, RegionSearch2DIter, Search2DIter, Serializer2D};
#[cfg(feature = "f32-storage")]
pub use index2d_f32::{Index2DF32, Serializer2DF32};
#[cfg(all(feature = "f32-storage", feature = "simd"))]
pub use index2d_f32::{SimdIndex2DF32, SimdIndex2DF32View};
#[cfg(feature = "simd")]
pub use index2d_soa::{SimdIndex2D, SimdIndex2DView};
#[doc(hidden)]
pub use index3d::SearchQuery3D;
pub use index3d::{Index3D, Index3DView, RegionSearch3DIter, Search3DIter, Serializer3D};
#[cfg(feature = "f32-storage")]
pub use index3d_f32::{Index3DF32, Serializer3DF32};
#[cfg(all(feature = "f32-storage", feature = "simd"))]
pub use index3d_f32::{SimdIndex3DF32, SimdIndex3DF32View};
#[cfg(feature = "simd")]
pub use index3d_soa::{SimdIndex3D, SimdIndex3DView};
pub use neighbors::{
    EARTH_RADIUS_M, NeighborWorkspace, haversine_distance_2d, view_depth_2d, view_depth_3d,
};
pub use nodes::{NodeStep, TreeNode};
pub use ordered::{PickHit3D, PickWorkspace};
pub use persistence::{FileMetadata, LoadError, PayloadError, read_metadata};
pub use polygon::ConvexPolygon2D;
pub use ray::{Ray2D, Ray3D};
pub use sort2d::SortKey2D;
pub use sort3d::SortKey3D;
#[cfg(all(feature = "stream", any(unix, windows)))]
pub use stream::FileReader;
#[cfg(feature = "async")]
pub use stream::{AsyncRangeReader, read_metadata_from_async, read_tree_container_async};
#[cfg(feature = "stream")]
pub use stream::{
    PayloadPrefix, RangeReader, SliceReader, StreamDirectory, StreamError, StreamIndex2D,
    StreamIndex2DF32, StreamIndex3D, StreamIndex3DF32, StreamLimits, read_metadata_from,
    read_tree_container,
};
pub use traversal::SearchWorkspace;
pub use triangle::{
    Triangle2, Triangle2D, Triangle2DF32, Triangle3, Triangle3D, Triangle3DF32, TriangleHit,
    TriangleHitDetail,
};

/// Internal helpers exposed only for crate benchmarks and local performance tools.
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod benchmark_support {
    pub use crate::hilbert2d::{
        ENCODERS, HilbertFn, loop_rotation, lut, magic_bits, magic_bits_batch, morton,
    };
    pub use crate::sort2d::{SortKey2DStrategy, radix_sort_pairs};
    pub use crate::sort3d::{
        SortKey3DStrategy, encode_hilbert3_nibble_lut, encode_hilbert3_pair_lut, encode_morton3,
        radix_sort_pairs_u64,
    };
}
