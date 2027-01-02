//! `Debug` for the index types: a one-line summary instead of every stored box.

use std::fmt;

use crate::{Index2D, Index2DView, Index3D, Index3DView};

/// Prints the item count, node size and extent, which identify an index in a
/// log or a failed `unwrap` whatever its size.
macro_rules! summary_debug {
    ($($name:ident $([$($generics:tt)+])?;)+) => {$(
        impl $(<$($generics)+>)? fmt::Debug for $name $(<$($generics)+>)? {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("num_items", &self.num_items())
                    .field("node_size", &self.node_size())
                    .field("extent", &self.extent())
                    .finish_non_exhaustive()
            }
        }
    )+};
}

summary_debug! {
    Index2D;
    Index3D;
    Index2DView['a];
    Index3DView['a];
}

#[cfg(feature = "simd")]
use crate::{SimdIndex2D, SimdIndex2DView, SimdIndex3D, SimdIndex3DView};
#[cfg(feature = "simd")]
summary_debug! {
    SimdIndex2D;
    SimdIndex3D;
    SimdIndex2DView['a];
    SimdIndex3DView['a];
}

#[cfg(feature = "f32-storage")]
use crate::{Index2DF32, Index3DF32};
#[cfg(feature = "f32-storage")]
summary_debug! {
    Index2DF32;
    Index3DF32;
}

#[cfg(all(feature = "simd", feature = "f32-storage"))]
use crate::{SimdIndex2DF32, SimdIndex2DF32View, SimdIndex3DF32, SimdIndex3DF32View};
#[cfg(all(feature = "simd", feature = "f32-storage"))]
summary_debug! {
    SimdIndex2DF32;
    SimdIndex3DF32;
    SimdIndex2DF32View['a];
    SimdIndex3DF32View['a];
}

#[cfg(feature = "stream")]
use crate::{StreamIndex2D, StreamIndex2DF32, StreamIndex3D, StreamIndex3DF32};
#[cfg(feature = "stream")]
summary_debug! {
    StreamIndex2D[R];
    StreamIndex3D[R];
    StreamIndex2DF32[R];
    StreamIndex3DF32[R];
}
