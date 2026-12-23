use std::{error::Error, fmt};

/// Spatial coordinates are `f64`, matching the reference default.
pub(crate) type Num = f64;

/// Error returned by [`Box2D::try_new`] and [`Box3D::try_new`] for invalid coordinate bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoundsError {
    /// Bounds do not satisfy `min_x <= max_x` and `min_y <= max_y`.
    ///
    /// This also covers `NaN`, because `NaN` is unordered and fails those
    /// comparisons.
    InvalidBounds {
        /// Minimum x coordinate.
        min_x: f64,
        /// Minimum y coordinate.
        min_y: f64,
        /// Maximum x coordinate.
        max_x: f64,
        /// Maximum y coordinate.
        max_y: f64,
    },
    /// 3D bounds do not satisfy `min <= max` on every axis.
    ///
    /// This also covers `NaN`, because `NaN` is unordered and fails those
    /// comparisons.
    InvalidBounds3D {
        /// Minimum x coordinate.
        min_x: f64,
        /// Minimum y coordinate.
        min_y: f64,
        /// Minimum z coordinate.
        min_z: f64,
        /// Maximum x coordinate.
        max_x: f64,
        /// Maximum y coordinate.
        max_y: f64,
        /// Maximum z coordinate.
        max_z: f64,
    },
}

impl fmt::Display for BoundsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BoundsError::InvalidBounds { .. } => {
                write!(f, "bounds must satisfy min_x <= max_x and min_y <= max_y")
            }
            BoundsError::InvalidBounds3D { .. } => write!(
                f,
                "bounds must satisfy min_x <= max_x, min_y <= max_y, and min_z <= max_z"
            ),
        }
    }
}

impl Error for BoundsError {}

/// Axis-aligned 2D box stored as `(min_x, min_y, max_x, max_y)`.
///
/// Boxes are inclusive: boxes that touch at an edge or corner overlap.
/// [`Box2D::new`] is a cheap constructor and does not validate or reorder
/// coordinate bounds; use [`Box2D::try_new`] when accepting unchecked input.
///
/// # Example
///
/// ```
/// use packed_spatial_index::{Point2D, Box2D, BoundsError};
///
/// let a = Box2D::new(0.0, 0.0, 1.0, 1.0);
/// let b = Box2D::try_new(1.0, 1.0, 2.0, 2.0)?;
///
/// assert!(a.overlaps(b));
/// assert!(a.contains_point(Point2D::new(0.5, 0.5)));
/// assert!(!a.contains(b));
/// # Ok::<(), BoundsError>(())
/// ```
// `repr(C)` guarantees the field layout is exactly `[min_x, min_y, max_x, max_y]` as
// four contiguous, unpadded `f64`. This matches the on-disk box record, so on
// little-endian targets the box array can be serialized with a single bulk memcpy.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Box2D {
    /// Minimum x coordinate.
    pub min_x: f64,
    /// Minimum y coordinate.
    pub min_y: f64,
    /// Maximum x coordinate.
    pub max_x: f64,
    /// Maximum y coordinate.
    pub max_y: f64,
}

impl Box2D {
    /// Create a box from `[min_x, min_y, max_x, max_y]`.
    ///
    /// This constructor does not validate or reorder coordinates. Prefer
    /// [`Box2D::try_new`] for data that may contain inverted coordinate bounds or `NaN`.
    #[inline]
    pub const fn new(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    /// Create a zero-size box at `point`.
    ///
    /// This is useful for point containment queries:
    /// `index.search(Box2D::from_point(point))` returns boxes that contain the
    /// point, because box overlap is inclusive.
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Box2D, Point2D};
    ///
    /// let point = Point2D::new(2.0, 3.0);
    /// assert_eq!(Box2D::from_point(point), Box2D::new(2.0, 3.0, 2.0, 3.0));
    /// ```
    #[inline]
    pub const fn from_point(point: Point2D) -> Self {
        Self::new(point.x, point.y, point.x, point.y)
    }

    /// Try to create a validated box.
    ///
    /// Returns [`BoundsError::InvalidBounds`] when `min_x > max_x`, `min_y > max_y`,
    /// or any bound is `NaN`.
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Box2D, BoundsError};
    ///
    /// let box2d = Box2D::try_new(0.0, 0.0, 1.0, 1.0)?;
    /// assert_eq!(box2d, Box2D::new(0.0, 0.0, 1.0, 1.0));
    ///
    /// assert!(matches!(
    ///     Box2D::try_new(2.0, 0.0, 1.0, 1.0),
    ///     Err(BoundsError::InvalidBounds { .. })
    /// ));
    /// # Ok::<(), BoundsError>(())
    /// ```
    #[inline]
    pub const fn try_new(
        min_x: f64,
        min_y: f64,
        max_x: f64,
        max_y: f64,
    ) -> Result<Self, BoundsError> {
        if min_x <= max_x && min_y <= max_y {
            Ok(Self::new(min_x, min_y, max_x, max_y))
        } else {
            Err(BoundsError::InvalidBounds {
                min_x,
                min_y,
                max_x,
                max_y,
            })
        }
    }

    /// Return `true` when this box overlaps `other`.
    ///
    /// Edges are inclusive: boxes that only touch at an edge or corner
    /// are considered overlapping.
    #[inline]
    pub fn overlaps(&self, other: Box2D) -> bool {
        // Branchless: compute all four comparisons and combine them with bitwise `&`
        // to remove hard-to-predict floating-point branches from the traversal loop.
        (self.min_x <= other.max_x)
            & (self.max_x >= other.min_x)
            & (self.min_y <= other.max_y)
            & (self.max_y >= other.min_y)
    }

    /// Return `true` when this box fully contains `other`.
    ///
    /// Edges are inclusive.
    #[inline]
    pub fn contains(&self, other: Box2D) -> bool {
        (self.min_x <= other.min_x)
            & (self.min_y <= other.min_y)
            & (self.max_x >= other.max_x)
            & (self.max_y >= other.max_y)
    }

    /// Return `true` when this box contains `point`.
    ///
    /// Edges are inclusive.
    #[inline]
    pub fn contains_point(&self, point: Point2D) -> bool {
        (self.min_x <= point.x)
            & (self.max_x >= point.x)
            & (self.min_y <= point.y)
            & (self.max_y >= point.y)
    }

    #[inline]
    pub(crate) fn distance_squared_to(&self, point: Point2D) -> f64 {
        let dx = axis_distance(point.x, self.min_x, self.max_x);
        let dy = axis_distance(point.y, self.min_y, self.max_y);
        dx * dx + dy * dy
    }

    /// Return the square of the Euclidean distance between this box and
    /// `other`, zero when the boxes overlap (edges are inclusive).
    ///
    /// This is a lower bound on the distance between any two points chosen
    /// inside the two boxes, which is what makes a distance join a broad
    /// phase. The square is returned without `sqrt`, so compare it against
    /// `max_distance * max_distance`.
    #[inline]
    pub fn distance_squared_to_box(&self, other: Box2D) -> f64 {
        let dx = axis_gap(self.min_x, self.max_x, other.min_x, other.max_x);
        let dy = axis_gap(self.min_y, self.max_y, other.min_y, other.max_y);
        dx * dx + dy * dy
    }

    /// Return the Euclidean distance between this box and `other`, zero when
    /// the boxes overlap. See [`Box2D::distance_squared_to_box`].
    #[inline]
    pub fn distance_to_box(&self, other: Box2D) -> f64 {
        self.distance_squared_to_box(other).sqrt()
    }
}

/// Axis-aligned 3D box stored as `(min_x, min_y, min_z, max_x, max_y, max_z)`.
///
/// Boxes are inclusive: boxes that touch at a face, edge, or corner overlap.
/// [`Box3D::new`] is a cheap constructor and does not validate or reorder
/// coordinate bounds; use [`Box3D::try_new`] when accepting unchecked input.
///
/// # Example
///
/// ```
/// use packed_spatial_index::{Box3D, Point3D, BoundsError};
///
/// let a = Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0);
/// let b = Box3D::try_new(1.0, 1.0, 1.0, 2.0, 2.0, 2.0)?;
///
/// assert!(a.overlaps(b));
/// assert!(a.contains_point(Point3D::new(0.5, 0.5, 0.5)));
/// assert!(!a.contains(b));
/// # Ok::<(), BoundsError>(())
/// ```
// `repr(C)` guarantees `[min_x, min_y, min_z, max_x, max_y, max_z]` as six contiguous,
// unpadded `f64`, matching the on-disk box record for single-memcpy serialization.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Box3D {
    /// Minimum x coordinate.
    pub min_x: f64,
    /// Minimum y coordinate.
    pub min_y: f64,
    /// Minimum z coordinate.
    pub min_z: f64,
    /// Maximum x coordinate.
    pub max_x: f64,
    /// Maximum y coordinate.
    pub max_y: f64,
    /// Maximum z coordinate.
    pub max_z: f64,
}

impl Box3D {
    /// Create a box from `[min_x, min_y, min_z, max_x, max_y, max_z]`.
    ///
    /// This constructor does not validate or reorder coordinates. Prefer
    /// [`Box3D::try_new`] for data that may contain inverted coordinate bounds or `NaN`.
    #[inline]
    pub const fn new(
        min_x: f64,
        min_y: f64,
        min_z: f64,
        max_x: f64,
        max_y: f64,
        max_z: f64,
    ) -> Self {
        Self {
            min_x,
            min_y,
            min_z,
            max_x,
            max_y,
            max_z,
        }
    }

    /// Create a zero-size box at `point`.
    ///
    /// This is useful for point containment queries:
    /// `index.search(Box3D::from_point(point))` returns boxes that contain the
    /// point, because box overlap is inclusive.
    ///
    /// # Example
    ///
    /// ```
    /// use packed_spatial_index::{Box3D, Point3D};
    ///
    /// let point = Point3D::new(2.0, 3.0, 4.0);
    /// assert_eq!(
    ///     Box3D::from_point(point),
    ///     Box3D::new(2.0, 3.0, 4.0, 2.0, 3.0, 4.0)
    /// );
    /// ```
    #[inline]
    pub const fn from_point(point: Point3D) -> Self {
        Self::new(point.x, point.y, point.z, point.x, point.y, point.z)
    }

    /// Try to create a validated 3D box.
    ///
    /// Returns [`BoundsError::InvalidBounds3D`] when any axis is inverted or
    /// any bound is `NaN`.
    #[inline]
    pub const fn try_new(
        min_x: f64,
        min_y: f64,
        min_z: f64,
        max_x: f64,
        max_y: f64,
        max_z: f64,
    ) -> Result<Self, BoundsError> {
        if min_x <= max_x && min_y <= max_y && min_z <= max_z {
            Ok(Self::new(min_x, min_y, min_z, max_x, max_y, max_z))
        } else {
            Err(BoundsError::InvalidBounds3D {
                min_x,
                min_y,
                min_z,
                max_x,
                max_y,
                max_z,
            })
        }
    }

    /// Return `true` when this box overlaps `other`.
    ///
    /// Edges are inclusive: boxes that only touch at a face, edge, or corner
    /// are considered overlapping.
    #[inline]
    pub fn overlaps(&self, other: Box3D) -> bool {
        (self.min_x <= other.max_x)
            & (self.max_x >= other.min_x)
            & (self.min_y <= other.max_y)
            & (self.max_y >= other.min_y)
            & (self.min_z <= other.max_z)
            & (self.max_z >= other.min_z)
    }

    /// Return `true` when this box fully contains `other`.
    ///
    /// Edges are inclusive.
    #[inline]
    pub fn contains(&self, other: Box3D) -> bool {
        (self.min_x <= other.min_x)
            & (self.min_y <= other.min_y)
            & (self.min_z <= other.min_z)
            & (self.max_x >= other.max_x)
            & (self.max_y >= other.max_y)
            & (self.max_z >= other.max_z)
    }

    /// Return `true` when this box contains `point`.
    ///
    /// Edges are inclusive.
    #[inline]
    pub fn contains_point(&self, point: Point3D) -> bool {
        (self.min_x <= point.x)
            & (self.max_x >= point.x)
            & (self.min_y <= point.y)
            & (self.max_y >= point.y)
            & (self.min_z <= point.z)
            & (self.max_z >= point.z)
    }

    #[inline]
    pub(crate) fn distance_squared_to(&self, point: Point3D) -> f64 {
        let dx = axis_distance(point.x, self.min_x, self.max_x);
        let dy = axis_distance(point.y, self.min_y, self.max_y);
        let dz = axis_distance(point.z, self.min_z, self.max_z);
        dx * dx + dy * dy + dz * dz
    }

    /// Return the square of the Euclidean distance between this box and
    /// `other`, zero when the boxes overlap (edges are inclusive).
    ///
    /// This is a lower bound on the distance between any two points chosen
    /// inside the two boxes, which is what makes a distance join a broad
    /// phase. The square is returned without `sqrt`, so compare it against
    /// `max_distance * max_distance`.
    #[inline]
    pub fn distance_squared_to_box(&self, other: Box3D) -> f64 {
        let dx = axis_gap(self.min_x, self.max_x, other.min_x, other.max_x);
        let dy = axis_gap(self.min_y, self.max_y, other.min_y, other.max_y);
        let dz = axis_gap(self.min_z, self.max_z, other.min_z, other.max_z);
        dx * dx + dy * dy + dz * dz
    }

    /// Return the Euclidean distance between this box and `other`, zero when
    /// the boxes overlap. See [`Box3D::distance_squared_to_box`].
    #[inline]
    pub fn distance_to_box(&self, other: Box3D) -> f64 {
        self.distance_squared_to_box(other).sqrt()
    }
}

/// 2D point used by nearest-neighbor searches.
///
/// # Example
///
/// ```
/// use packed_spatial_index::Point2D;
///
/// let point = Point2D::new(10.0, 20.0);
/// assert_eq!(point.x, 10.0);
/// assert_eq!(point.y, 20.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point2D {
    /// X coordinate.
    pub x: f64,
    /// Y coordinate.
    pub y: f64,
}

impl Point2D {
    /// Create a point from `x, y`.
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// 3D point used by nearest-neighbor searches.
///
/// # Example
///
/// ```
/// use packed_spatial_index::Point3D;
///
/// let point = Point3D::new(10.0, 20.0, 30.0);
/// assert_eq!(point.z, 30.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point3D {
    /// X coordinate.
    pub x: f64,
    /// Y coordinate.
    pub y: f64,
    /// Z coordinate.
    pub z: f64,
}

impl Point3D {
    /// Create a point from `x, y, z`.
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
}

/// Geometry that can be tested for overlap with 2D boxes.
///
/// Implement this trait to enable generic 2D region queries through
/// [`Index2D::search`](crate::Index2D::search) and
/// [`Index2D::visit`](crate::Index2D::visit).
///
/// # Example
///
/// ```
/// use packed_spatial_index::{Box2D, Triangle2D, Overlaps2D, Index2DBuilder};
///
/// let mut b = Index2DBuilder::new(1);
/// b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
/// let index = b.finish().unwrap();
///
/// // Works with any geometry implementing Overlaps2D.
/// let tri = Triangle2D::new([0.0, 0.0], [2.0, 0.0], [0.0, 2.0]);
/// assert_eq!(index.search(&tri), vec![0]);
/// ```
pub trait Overlaps2D {
    /// Return `true` when this query geometry accepts or overlaps `bx`.
    ///
    /// Built-in 2D region types use exact overlap predicates.
    fn overlaps_box(&self, bx: Box2D) -> bool;

    /// Whether the box `bx` lies entirely inside this geometry.
    ///
    /// Used to accept whole subtrees without per-item tests. Default is `false`
    /// (no containment optimization).
    #[inline]
    fn contains_box(&self, _bx: Box2D) -> bool {
        false
    }

    /// A box that bounds every box this geometry accepts, or `None` for none
    /// known (the default) or an unbounded region. Only the form of a
    /// traversal reads it — `search_heaviest` estimates its hits from it — so
    /// no result depends on it, and a loose box costs at most the better form.
    #[doc(hidden)]
    #[inline]
    fn bounding_box_hint(&self) -> Option<Box2D> {
        None
    }
}

impl Overlaps2D for Box2D {
    #[inline]
    fn overlaps_box(&self, other: Box2D) -> bool {
        self.overlaps(other)
    }

    #[inline]
    fn contains_box(&self, other: Box2D) -> bool {
        self.contains(other)
    }

    #[inline]
    fn bounding_box_hint(&self) -> Option<Box2D> {
        Some(*self)
    }
}

impl<T: Overlaps2D + ?Sized> Overlaps2D for &T {
    #[inline]
    fn overlaps_box(&self, bx: Box2D) -> bool {
        (**self).overlaps_box(bx)
    }

    #[inline]
    fn contains_box(&self, bx: Box2D) -> bool {
        (**self).contains_box(bx)
    }

    #[inline]
    fn bounding_box_hint(&self) -> Option<Box2D> {
        (**self).bounding_box_hint()
    }
}

/// Geometry that can be tested for overlap with 3D boxes.
///
/// Implement this trait to enable generic 3D region queries through
/// [`Index3D::search`](crate::Index3D::search) and
/// [`Index3D::visit`](crate::Index3D::visit). The overlap
/// predicate follows the query geometry's semantics; conservative query types
/// such as [`Frustum3D`](crate::Frustum3D) may accept boxes just outside the
/// exact shape.
///
/// # Example
///
/// ```
/// use packed_spatial_index::{Box3D, Frustum3D, Index3DBuilder};
///
/// let mut b = Index3DBuilder::new(1);
/// b.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
/// let index = b.finish().unwrap();
///
/// let frustum = Frustum3D::from_planes([
///     [1.0, 0.0, 0.0, 0.0],
///     [-1.0, 0.0, 0.0, 2.0],
///     [0.0, 1.0, 0.0, 0.0],
///     [0.0, -1.0, 0.0, 2.0],
///     [0.0, 0.0, 1.0, 0.0],
///     [0.0, 0.0, -1.0, 2.0],
/// ]);
/// assert_eq!(index.search(&frustum), vec![0]);
/// ```
pub trait Overlaps3D {
    /// Return `true` when this query geometry accepts or overlaps `bx`.
    fn overlaps_box(&self, bx: Box3D) -> bool;

    /// Whether the box `bx` lies entirely inside this geometry.
    ///
    /// Used to accept whole subtrees without per-item tests. Default is `false`
    /// (no containment optimization).
    #[inline]
    fn contains_box(&self, _bx: Box3D) -> bool {
        false
    }

    /// A box that bounds every box this geometry accepts, or `None` for none
    /// known (the default) or an unbounded region. Only the form of a
    /// traversal reads it — `search_heaviest` estimates its hits from it — so
    /// no result depends on it, and a loose box costs at most the better form.
    #[doc(hidden)]
    #[inline]
    fn bounding_box_hint(&self) -> Option<Box3D> {
        None
    }
}

impl Overlaps3D for Box3D {
    #[inline]
    fn overlaps_box(&self, other: Box3D) -> bool {
        self.overlaps(other)
    }

    #[inline]
    fn contains_box(&self, other: Box3D) -> bool {
        self.contains(other)
    }

    #[inline]
    fn bounding_box_hint(&self) -> Option<Box3D> {
        Some(*self)
    }
}

impl<T: Overlaps3D + ?Sized> Overlaps3D for &T {
    #[inline]
    fn overlaps_box(&self, bx: Box3D) -> bool {
        (**self).overlaps_box(bx)
    }

    #[inline]
    fn contains_box(&self, bx: Box3D) -> bool {
        (**self).contains_box(bx)
    }

    #[inline]
    fn bounding_box_hint(&self) -> Option<Box3D> {
        (**self).bounding_box_hint()
    }
}

#[inline(always)]
pub(crate) const fn empty_box2d() -> Box2D {
    Box2D::new(
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    )
}

/// Branch-free accumulator minimum for the build-time bounds folds.
///
/// `f64::min` is `llvm.minnum`; its baseline x86-64 lowering is `minsd`/`minpd`
/// *plus* a four-instruction NaN fixup (`cmpunordpd`/`andpd`/`andnpd`/`orpd`), and
/// the fixup also blocks the natural lane assignment, so an AoS row has to be
/// deinterleaved before it can be folded. `if value < acc { value } else { acc }`
/// is exactly one `minsd`.
///
/// It differs from `acc.min(value)` only when `acc` is NaN, which no caller can
/// reach: every fold starts at `INFINITY` and every folded value comes from an
/// item that `check_item_bounds` already accepted, and that check rejects NaN
/// coordinates because `!(min <= max)` holds for NaN.
#[inline(always)]
pub(crate) fn fold_min<T: Copy + PartialOrd>(acc: T, value: T) -> T {
    if value < acc { value } else { acc }
}

/// Branch-free accumulator maximum. See [`fold_min`].
#[inline(always)]
pub(crate) fn fold_max<T: Copy + PartialOrd>(acc: T, value: T) -> T {
    if value > acc { value } else { acc }
}

#[inline(always)]
pub(crate) fn extend_box2d(bounds: &mut Box2D, other: Box2D) {
    bounds.min_x = fold_min(bounds.min_x, other.min_x);
    bounds.min_y = fold_min(bounds.min_y, other.min_y);
    bounds.max_x = fold_max(bounds.max_x, other.max_x);
    bounds.max_y = fold_max(bounds.max_y, other.max_y);
}

#[inline(always)]
pub(crate) const fn empty_box3d() -> Box3D {
    Box3D::new(
        f64::INFINITY,
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    )
}

#[inline(always)]
pub(crate) fn extend_box3d(bounds: &mut Box3D, other: Box3D) {
    bounds.min_x = fold_min(bounds.min_x, other.min_x);
    bounds.min_y = fold_min(bounds.min_y, other.min_y);
    bounds.min_z = fold_min(bounds.min_z, other.min_z);
    bounds.max_x = fold_max(bounds.max_x, other.max_x);
    bounds.max_y = fold_max(bounds.max_y, other.max_y);
    bounds.max_z = fold_max(bounds.max_z, other.max_z);
}

#[inline]
fn axis_distance(point: f64, min: f64, max: f64) -> f64 {
    if point < min {
        min - point
    } else if point > max {
        point - max
    } else {
        0.0
    }
}

/// Separation between the intervals `[a_min, a_max]` and `[b_min, b_max]`
/// along one axis; `0.0` when they overlap or touch.
///
/// Branchless: both directed gaps are computed and the larger one wins, which
/// measures at parity with the branchy form on the box-kNN queries that call
/// this per node and lets the distance join run its prune phase without a
/// mispredicting branch per child pair.
#[inline]
pub(crate) fn axis_gap(a_min: f64, a_max: f64, b_min: f64, b_max: f64) -> f64 {
    (a_min - b_max).max(b_min - a_max).max(0.0)
}

/// Whether `query` covers the whole tree rooted at `root`, so a search may emit
/// every item without descending.
///
/// Containment alone would be wrong. A box with `min > max` — which the unchecked
/// [`Box2D::new`] allows, and a loaded file may carry — covers no region, so it is
/// contained by queries it does not overlap; taking the shortcut on containment
/// alone answers "every item" where the per-item test answers "none". Requiring
/// both costs nothing for well-formed boxes, where containment implies overlap.
///
/// Only the SIMD frontends need this as a function: their kernels take the
/// shortcut against the root explicitly, while the scalar traversals reach the
/// same conclusion through the contained-subtree flag in
/// [`crate::range::search_region_each`], which applies the identical rule to whatever
/// region it was given (`overlaps(root) && contains(root)`).
#[cfg(feature = "simd")]
#[inline]
pub(crate) fn query_covers_tree_2d(query: Box2D, root: Box2D) -> bool {
    root.overlaps(query) && query.contains(root)
}

/// [`query_covers_tree_2d`], in three dimensions.
#[cfg(feature = "simd")]
#[inline]
pub(crate) fn query_covers_tree_3d(query: Box3D, root: Box3D) -> bool {
    root.overlaps(query) && query.contains(root)
}
