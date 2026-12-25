use base64::{Engine as _, engine::general_purpose::STANDARD};
use std::ops::ControlFlow;

use packed_spatial_index::{EARTH_RADIUS_M, Point2D, Point3D, Ray3D, haversine_distance_2d};
use packed_spatial_index_geo::geo_types::{Coord, LineString, MultiPolygon, Polygon};
use packed_spatial_index_geo::{
    Box2D, Box3D, CoordinateDims, CrsInfo, EdgeModel, FeatureRef, Frustum3D, GeoArtifactIndex,
    GeoArtifactIndex2D, GeoArtifactIndex3D, GeoError, GeoMatch, GeoMatchHeader, GeoMatchHeaderPage,
    GeoPayload, GeoQuery2D, GeoQuery3D, GeometryEncoding, IdentityMode, LevelError,
    NonPlanarExactPolicy, PayloadMode, PayloadPlan, RangeReader, ResultLevel, SpatialPredicate,
    StoragePrecision, needs_payload_bodies, public_feature_json, resolve_identity,
    stores_feature_ids,
};
use serde::{Deserialize, Serialize};

use crate::{Collection, ServerError, collection::JoinIndex};

const DEFAULT_LIMIT: usize = 100;
const MAX_LIMIT: usize = 10_000;

/// Query parameters accepted by `/search` and `/items`.
///
/// `/items` rejects `level`, `payload`, and `identity`; both endpoints share
/// the rest. Unknown parameters are rejected rather than ignored: a misspelled
/// name would otherwise resolve to a default and silently answer a different
/// question.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchParams {
    /// Query bbox as comma-separated numbers.
    #[serde(default)]
    pub bbox: Option<String>,
    /// Query view frustum as 24 comma-separated numbers: six inward-pointing
    /// planes `a,b,c,d`. Mutually exclusive with `bbox`.
    #[serde(default)]
    pub frustum: Option<String>,
    /// Spherical point-radius query as `lon,lat,metres`, in degrees and metres.
    /// Mutually exclusive with `bbox` and `frustum`.
    #[serde(default)]
    pub radius: Option<String>,
    /// Polygon query as GeoJSON MultiPolygon coordinates:
    /// `[[[[x, y], ...], ...], ...]`, ring 0 of each polygon being its
    /// exterior. One query shape per request.
    #[serde(default)]
    pub polygon: Option<String>,
    /// What exact filtering does when the artifact's edge model does not match
    /// the query: `reject` (default) or `treat_as_planar`.
    #[serde(default)]
    pub nonplanar: Option<String>,
    /// Maximum returned records.
    #[serde(default)]
    pub limit: Option<String>,
    /// Number of matched records to skip.
    #[serde(default)]
    pub offset: Option<String>,
    /// Spatial predicate: `bbox` or `intersects`.
    #[serde(default)]
    pub predicate: Option<String>,
    /// Result level for `/search`: `feature` or `entry`.
    #[serde(default)]
    pub level: Option<String>,
    /// Payload materialization mode for `/search`.
    #[serde(default)]
    pub payload: Option<String>,
    /// Source-identity mode for `/search`.
    #[serde(default)]
    pub identity: Option<String>,
    /// Set to `only` to return `numberMatched` without any records.
    #[serde(default)]
    pub count: Option<String>,
}

/// How much of a search a caller wants back.
///
/// `Records` is the default: match the query, page it, return the records.
/// `Only` answers just `numberMatched`, which the index can count without
/// materializing a single record — the shape a "how many are in this bbox"
/// caller actually wants, and the one that previously cost a full header list.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CountMode {
    /// Return the matched page, with `numberMatched` alongside it.
    #[default]
    Records,
    /// Return `numberMatched` only, with an empty `matches` array.
    Only,
    /// Return an `estimate` bracket from the index's node boxes instead of a
    /// count: `numberMatched` is absent, `matches` is empty, and nothing
    /// below the cached directory is read.
    Estimate,
}

/// What exact filtering does when the artifact's declared edge model cannot
/// answer the query it was given.
///
/// A spherical radius over a column declaring planar edges is the case that
/// matters: GeoJSON and GeoParquet without an `edges` member declare planar,
/// which is most real data, so rejecting is right by default -- the answer
/// would silently be to a different question -- and useless as the only
/// option. `gp2psindex query` exposes the same choice as
/// `--treat-nonplanar-as-planar`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NonPlanarMode {
    /// Refuse the query rather than answer a different one.
    #[default]
    Reject,
    /// Read the stored coordinates as planar XY for the predicate.
    TreatAsPlanar,
}

impl From<NonPlanarMode> for NonPlanarExactPolicy {
    fn from(mode: NonPlanarMode) -> Self {
        match mode {
            NonPlanarMode::Reject => NonPlanarExactPolicy::Reject,
            NonPlanarMode::TreatAsPlanar => NonPlanarExactPolicy::TreatAsPlanar,
        }
    }
}

/// A `/search` request sent as a JSON body instead of a query string.
///
/// Same names, same meanings, typed rather than stringly: a polygon of any
/// size fits here, where a URL eventually stops. The body converts into
/// [`SearchParams`] and takes the identical path from there -- one
/// implementation of what a search *means*, two ways to say it. Formatting a
/// float with `{}` round-trips exactly in Rust, so nothing is lost on the way
/// through.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct SearchBody {
    /// Query bbox: 4 numbers for a 2D artifact, 6 for a 3D one.
    #[serde(default)]
    pub bbox: Option<Vec<f64>>,
    /// Six inward-pointing planes `[a, b, c, d]`.
    #[serde(default)]
    pub frustum: Option<[[f64; 4]; 6]>,
    /// `[lon, lat, metres]`.
    #[serde(default)]
    pub radius: Option<[f64; 3]>,
    /// GeoJSON MultiPolygon coordinates: `[[[[x, y], ...], ...], ...]`.
    #[serde(default)]
    pub polygon: Option<Vec<Vec<Vec<[f64; 2]>>>>,
    /// Maximum returned records.
    #[serde(default)]
    pub limit: Option<usize>,
    /// Number of matched records to skip.
    #[serde(default)]
    pub offset: Option<usize>,
    /// Spatial predicate: `bbox` or `intersects`.
    #[serde(default)]
    pub predicate: Option<String>,
    /// Edge-model policy for exact filtering.
    #[serde(default)]
    pub nonplanar: Option<String>,
    /// Result level: `feature` or `entry`.
    #[serde(default)]
    pub level: Option<String>,
    /// Payload materialization mode.
    #[serde(default)]
    pub payload: Option<String>,
    /// Source-identity mode.
    #[serde(default)]
    pub identity: Option<String>,
    /// `only` to return `numberMatched` without records.
    #[serde(default)]
    pub count: Option<String>,
}

/// Spatial predicate applied by a search.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryPredicate {
    /// Envelope intersection against the packed index only.
    #[default]
    Bbox,
    /// Exact geometry intersection refined from artifact payloads.
    Intersects,
}

/// Artifact payload kind in server wire vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PayloadKind {
    /// Artifact stores no payload section.
    None,
    /// Artifact stores fixed-width feature refs.
    RowRef,
    /// Artifact stores WKB geometry bytes.
    RowWkb,
    /// Artifact stores GeoJSON features.
    FeatureJson,
}

impl From<&PayloadPlan> for PayloadKind {
    fn from(plan: &PayloadPlan) -> Self {
        match plan {
            PayloadPlan::None => Self::None,
            PayloadPlan::RowRef => Self::RowRef,
            PayloadPlan::RowWkb => Self::RowWkb,
            PayloadPlan::FeatureJson { .. } => Self::FeatureJson,
        }
    }
}

/// Effective query echoed back in search responses.
///
/// Field names match the query parameters exactly; values reflect applied
/// defaults, so clients can see how an omitted parameter was resolved.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct QueryInfo {
    /// Parsed query bbox; absent when the query was a frustum.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bbox: Option<Vec<f64>>,
    /// Parsed frustum planes; absent when the query was a bbox.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frustum: Option<[[f64; 4]; 6]>,
    /// Parsed radius query as `[lon, lat, metres]`; absent for other shapes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub radius: Option<[f64; 3]>,
    /// Parsed polygon rings; absent for other shapes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub polygon: Option<Vec<Vec<Vec<[f64; 2]>>>>,
    /// Applied spatial predicate.
    pub predicate: QueryPredicate,
    /// Applied result level; `/items` responses omit it (always feature).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub level: Option<ResultLevel>,
    /// Applied payload mode; `/items` responses omit it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<PayloadMode>,
    /// Applied identity mode; `/items` responses omit it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub identity: Option<IdentityMode>,
    /// Applied count mode; `/items` responses omit it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub count: Option<CountMode>,
    /// Applied non-planar policy. Only meaningful for an exact query, so it is
    /// reported only when one ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nonplanar: Option<NonPlanarMode>,
    /// Applied limit.
    pub limit: usize,
    /// Applied offset.
    pub offset: usize,
}

/// Per-collection query capabilities exposed through the HTTP API.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Capabilities {
    /// Whether `/items` can serve GeoJSON from this artifact.
    pub items: bool,
    /// Spatial predicates accepted by `/search` and `/items`.
    pub predicates: Vec<QueryPredicate>,
    /// Result levels accepted by `/search`.
    pub levels: Vec<ResultLevel>,
    /// Payload modes accepted by `/search`.
    pub payload_modes: Vec<PayloadMode>,
    /// Identity modes accepted by `/search`.
    pub identity_modes: Vec<IdentityMode>,
    /// Count modes accepted by `/search`. `only` is absent when this
    /// collection cannot answer a count without materializing matches.
    pub count_modes: Vec<CountMode>,
    /// Query shapes accepted by `/search`. `frustum` needs a 3D artifact.
    pub query_shapes: Vec<QueryShapeKind>,
    /// Metrics `/nearest` accepts. `spherical` is listed for every 2D
    /// artifact; on one that does not declare spherical edges it needs
    /// `nonplanar=treat_as_planar`, the same opt-in a `radius` search takes.
    pub nearest_metrics: Vec<NearestMetric>,
}

/// A query shape a collection accepts, for [`Capabilities`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryShapeKind {
    /// An axis-aligned window, 4 numbers for 2D and 6 for 3D.
    Bbox,
    /// Six inward-pointing planes. 3D artifacts only.
    Frustum,
    /// A spherical cap around a lon/lat point. 2D artifacts whose payload can
    /// be filtered exactly, since the cap is always narrowed after the index.
    Radius,
    /// A polygon or multipolygon. 2D artifacts; needs no payload, since the
    /// polygon drives the index traversal itself.
    Polygon,
}

/// Collection summary returned by list/detail endpoints.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CollectionSummary {
    /// Collection id.
    pub id: String,
    /// Optional title.
    pub title: Option<String>,
    /// Optional description.
    pub description: Option<String>,
    /// Number of unique source features represented in the artifact.
    pub feature_count: usize,
    /// Number of index entries.
    pub entry_count: usize,
    /// Artifact coordinate dimensions.
    pub dims: CoordinateDims,
    /// Artifact coordinate precision.
    pub storage_precision: StoragePrecision,
    /// Artifact payload kind.
    pub payload_kind: PayloadKind,
    /// Server capabilities for this collection.
    pub capabilities: Capabilities,
}

/// Collection detail returned by `/collections/{id}`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CollectionDetail {
    /// Collection summary.
    #[serde(flatten)]
    pub summary: CollectionSummary,
    /// Packed node size in the artifact.
    pub node_size: usize,
    /// Cached bounding box of all indexed entries (`[min_x, min_y, max_x, max_y]`
    /// for 2D, `[min_x, min_y, min_z, max_x, max_y, max_z]` for 3D); omitted
    /// for empty collections.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extent: Option<Vec<f64>>,
    /// Source format label from `geoM`.
    pub source_format: String,
    /// Stable source metadata fingerprint.
    pub source_fingerprint: String,
    /// Selected geometry column.
    pub selected_column: String,
    /// CRS metadata from `geoM`.
    pub crs: CrsInfo,
    /// Edge model from `geoM`.
    pub edges: EdgeModel,
    /// Geometry encoding from `geoM`.
    pub encoding: GeometryEncoding,
}

/// `/search` response envelope.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchResponse {
    /// Collection id.
    pub collection_id: String,
    /// Effective query after defaults were applied.
    pub query: QueryInfo,
    /// Artifact payload kind.
    pub payload_kind: PayloadKind,
    /// Total matched records before pagination. Absent under
    /// `count=estimate`, where `estimate` stands in for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub number_matched: Option<usize>,
    /// Returned records after pagination.
    pub number_returned: usize,
    /// Returned records.
    pub matches: Vec<MatchRecord>,
    /// Under `count=estimate`: the bracket on the entry count, from node
    /// boxes alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimate: Option<EstimateInfo>,
}

/// The `count=estimate` answer: an exact bracket on how many index entries
/// the bbox matches, plus a point estimate, read from the tree levels the
/// server already holds in memory. See the core crate's `Estimate`.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EstimateInfo {
    /// Entries guaranteed to match: those under nodes the bbox contains.
    pub lower: usize,
    /// Entries that can possibly match: those under nodes the bbox overlaps.
    pub upper: usize,
    /// The point estimate, in `[lower, upper]`; assumes entries spread
    /// uniformly inside each node box the bbox cuts.
    pub estimate: f64,
    /// Node boxes tested: the whole cost.
    pub nodes_tested: usize,
    /// The tree level the walk stopped at, counting up from the leaves: the
    /// lowest level the cached directory holds, so no read was issued.
    pub stop_level: usize,
}

/// One `/search` record.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MatchRecord {
    /// Index entry ordinal in the artifact. Stable for one artifact build,
    /// not across rebuilds. At feature level this is the representative
    /// (lowest-part) entry of the source feature.
    pub entry_id: usize,
    /// Source feature ref when the payload contains one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feature_ref: Option<FeatureRefRecord>,
    /// Payload summary or value.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub payload: Option<MatchPayload>,
}

/// Payload object for a match.
#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MatchPayload {
    /// Artifact has no payload section.
    None,
    /// Payload stores only a feature ref.
    RowRef,
    /// Payload stores WKB bytes.
    RowWkb {
        /// WKB payload byte length.
        #[serde(rename = "byteLength")]
        byte_length: usize,
        /// Base64 WKB bytes, present only when `payload=full`.
        #[serde(rename = "wkbBase64")]
        #[serde(skip_serializing_if = "Option::is_none")]
        wkb_base64: Option<String>,
    },
    /// Payload stores a GeoJSON Feature.
    FeatureJson {
        /// GeoJSON Feature, present only when `payload=full`.
        #[serde(skip_serializing_if = "Option::is_none")]
        feature: Option<serde_json::Value>,
    },
}

/// Source feature reference in HTTP response casing.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FeatureRefRecord {
    /// Source-level row number.
    pub row_number: u64,
    /// GeoParquet row group when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub row_group: Option<u32>,
    /// Row within the row group when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub row_in_group: Option<u32>,
    /// Geometry part for entry-level records of split features; omitted at
    /// feature level.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub part: Option<u16>,
    /// Source feature id when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feature_id: Option<String>,
}

impl From<FeatureRef> for FeatureRefRecord {
    fn from(value: FeatureRef) -> Self {
        Self {
            row_number: value.row_number,
            row_group: value.row_group,
            row_in_group: value.row_in_group,
            part: value.part,
            feature_id: value.feature_id,
        }
    }
}

/// GeoJSON FeatureCollection response from `/items`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FeatureCollectionResponse {
    /// GeoJSON type.
    #[serde(rename = "type")]
    pub kind: &'static str,
    /// Returned GeoJSON features.
    pub features: Vec<serde_json::Value>,
    /// Total matched features before pagination.
    pub number_matched: usize,
    /// Returned features after pagination.
    pub number_returned: usize,
    /// Effective query after defaults were applied.
    pub query: QueryInfo,
}

impl CollectionSummary {
    /// Build a collection summary.
    pub fn new(collection: &Collection) -> Self {
        let manifest = collection.manifest();
        Self {
            id: collection.id().to_owned(),
            title: collection.title().map(str::to_owned),
            description: collection.description().map(str::to_owned),
            feature_count: manifest.feature_count,
            entry_count: collection.entry_count(),
            dims: manifest.dims,
            storage_precision: manifest.storage_precision,
            payload_kind: PayloadKind::from(&manifest.payload_plan),
            capabilities: capabilities(collection),
        }
    }
}

impl CollectionDetail {
    /// Build collection detail.
    pub fn new(collection: &Collection) -> Self {
        let manifest = collection.manifest();
        Self {
            summary: CollectionSummary::new(collection),
            node_size: collection.node_size(),
            extent: collection.extent().map(ToOwned::to_owned),
            source_format: manifest.source_format.clone(),
            source_fingerprint: manifest.source_fingerprint.clone(),
            selected_column: manifest.selected_column.clone(),
            crs: manifest.crs.clone(),
            edges: manifest.edges,
            encoding: manifest.encoding.clone(),
        }
    }
}

/// Return query capabilities for a collection.
pub fn capabilities(collection: &Collection) -> Capabilities {
    let manifest = collection.manifest();
    capabilities_for(
        manifest.dims,
        &manifest.payload_plan,
        collection.supports_intersects_predicate(),
        stores_feature_ids(manifest),
        collection.entries_may_duplicate_rows(),
    )
}

fn capabilities_for(
    dims: CoordinateDims,
    payload_plan: &PayloadPlan,
    supports_intersects: bool,
    stores_ids: bool,
    entries_may_duplicate_rows: bool,
) -> Capabilities {
    let payload_kind = PayloadKind::from(payload_plan);
    let mut predicates = vec![QueryPredicate::Bbox];
    if supports_intersects {
        predicates.push(QueryPredicate::Intersects);
    }
    let levels = if payload_kind == PayloadKind::None {
        vec![ResultLevel::Entry]
    } else {
        vec![ResultLevel::Feature, ResultLevel::Entry]
    };
    // `full` is still accepted everywhere — a client querying a mixed catalog
    // should not have to vary its request per collection — but advertising it
    // would promise detail this collection cannot produce.
    let identity_modes = if stores_ids {
        vec![IdentityMode::Ref, IdentityMode::Full]
    } else {
        vec![IdentityMode::Ref]
    };
    // The index counts entries. Where an entry can duplicate a source row --
    // a geometry split across the antimeridian, a multi-part feature -- that
    // is not the feature count, and collapsing to features means materializing
    // the matches after all. Such a collection advertises `only` for
    // `level=entry` and refuses it for `level=feature`; advertising it
    // unconditionally would promise a number the server has to reject.
    let count_modes = if entries_may_duplicate_rows {
        vec![CountMode::Records]
    } else {
        vec![CountMode::Records, CountMode::Only, CountMode::Estimate]
    };
    // A frustum is a 3D region; a 2D artifact has no z to test it against. A
    // radius is the other way round -- it is a lon/lat cap narrowed against
    // source geometry, so it needs what exact filtering needs.
    let is_3d_dims = is_3d(dims);
    let mut query_shapes = vec![QueryShapeKind::Bbox];
    if is_3d_dims {
        query_shapes.push(QueryShapeKind::Frustum);
    } else {
        // A polygon prunes the traversal by itself, so any 2D artifact takes
        // one; a radius is narrowed against source geometry afterwards, so it
        // needs an artifact that can be filtered exactly.
        query_shapes.push(QueryShapeKind::Polygon);
        if supports_intersects {
            query_shapes.push(QueryShapeKind::Radius);
        }
    }
    let nearest_metrics = if is_3d_dims {
        vec![NearestMetric::Planar]
    } else {
        vec![NearestMetric::Planar, NearestMetric::Spherical]
    };
    Capabilities {
        items: payload_kind == PayloadKind::FeatureJson,
        predicates,
        levels,
        payload_modes: vec![PayloadMode::None, PayloadMode::Summary, PayloadMode::Full],
        identity_modes,
        count_modes,
        query_shapes,
        nearest_metrics,
    }
}

/// Search `/search`.
pub fn search_response(
    collection: &Collection,
    params: SearchParams,
) -> Result<SearchResponse, ServerError> {
    let options = SearchOptions::from_params(&params)?;
    execute_search(
        collection,
        options,
        params.payload.as_deref(),
        params.level.as_deref(),
        params.identity.as_deref(),
        params.count.as_deref(),
    )
}

/// Search `POST /search` directly from the typed JSON body, avoiding any
/// string round-trip for large polygons, bboxes, or frustums.
pub fn search_body_response(
    collection: &Collection,
    body: SearchBody,
) -> Result<SearchResponse, ServerError> {
    let options = SearchOptions::from_body(&body)?;
    execute_search(
        collection,
        options,
        body.payload.as_deref(),
        body.level.as_deref(),
        body.identity.as_deref(),
        body.count.as_deref(),
    )
}

fn execute_search(
    collection: &Collection,
    options: SearchOptions,
    raw_payload: Option<&str>,
    raw_level: Option<&str>,
    raw_identity: Option<&str>,
    raw_count: Option<&str>,
) -> Result<SearchResponse, ServerError> {
    let payload = parse_payload_mode(raw_payload)?;
    let shape = RecordShape {
        payload,
        level: resolve_level(collection, parse_level(raw_level)?)?,
        identity: resolve_identity(
            stores_feature_ids(collection.manifest()),
            payload,
            parse_identity_mode(raw_identity)?,
        ),
    };
    let payload_kind = PayloadKind::from(&collection.manifest().payload_plan);
    let count_mode = parse_count_mode(raw_count)?;
    let outcome = if count_mode == CountMode::Only {
        count_only_outcome(collection, &options.shape, options.predicate, shape)?
    } else if count_mode == CountMode::Estimate {
        estimate_outcome(collection, &options.shape, options.predicate, shape)?
    } else {
        search_records(
            collection,
            &options.shape,
            options.predicate,
            options.nonplanar,
            shape,
            options.offset,
            options.limit,
        )?
    };
    Ok(SearchResponse {
        collection_id: collection.id().to_owned(),
        query: QueryInfo {
            bbox: options.bbox(),
            frustum: options.frustum(),
            radius: options.radius(),
            polygon: options.polygon(),
            predicate: options.predicate,
            level: Some(shape.level),
            payload: Some(shape.payload),
            identity: Some(shape.identity),
            count: Some(count_mode),
            nonplanar: (options.predicate == QueryPredicate::Intersects || options.is_exact())
                .then_some(options.nonplanar),
            limit: options.limit,
            offset: options.offset,
        },
        payload_kind,
        number_matched: outcome.number_matched,
        number_returned: outcome.records.len(),
        matches: outcome.records,
        estimate: outcome.estimate,
    })
}

/// Query parameters accepted by `/collections/{id}/join/{other}`.
///
/// Unknown parameters are rejected rather than ignored, like everywhere else:
/// a misspelled name would otherwise resolve to a default and silently answer
/// a different question. There is no `offset` — the pair stream has no
/// resumable cursor, so a page other than the first `limit` would cost a full
/// rerun; pair volumes are the caller's to shrink with a smaller `max_distance`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JoinParams {
    /// Distance bound as a number, in coordinate units. Required. A pair
    /// matches when the Euclidean distance between the two entries' boxes is
    /// at most `max_distance`; `0` answers exactly the intersecting pairs; negative
    /// or NaN is rejected.
    #[serde(default)]
    pub within: Option<String>,
    /// Maximum returned pairs, 1..=10 000. `numberMatched` always reports the
    /// true total — the traversal counts through even when collecting stops.
    #[serde(default)]
    pub limit: Option<String>,
    /// Set to `only` to return `numberMatched` without any pairs.
    #[serde(default)]
    pub count: Option<String>,
}

/// `/collections/{id}/join/{other}` response envelope.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct JoinResponse {
    /// Collection whose entries form the left side of every pair.
    pub collection_id: String,
    /// Collection whose entries form the right side of every pair. Equal to
    /// `collectionId` for a self join, which reports each unordered pair once.
    pub join_collection_id: String,
    /// Effective distance bound.
    pub within: f64,
    /// Count mode: `records` (default) or `only`.
    pub count: CountMode,
    /// Total matched pairs, before any limit.
    pub number_matched: usize,
    /// Returned pairs after the limit.
    pub number_returned: usize,
    /// Matched pairs.
    pub pairs: Vec<JoinPair>,
}

/// One distance-join pair. Both sides are index entry ordinals — stable for
/// one artifact build, not across rebuilds, exactly like `/search`'s
/// `entryId`.
#[derive(Debug, Serialize)]
pub struct JoinPair {
    /// Entry ordinal in the left collection.
    pub a: usize,
    /// Entry ordinal in the right collection.
    pub b: usize,
}

/// Distance join `GET /collections/{id}/join/{other}`.
///
/// Every pair of entries whose boxes lie within `max_distance` of each other —
/// "which places are within 500 m of which roads", where `search` can only
/// answer one side at a time. Runs the core `join_within` on in-memory owned
/// indexes of both artifacts (loaded from the artifact files on first use and
/// cached; the core loader accepts the interleaved layout the convert writes
/// by default). The traversal itself measures in tens of milliseconds per
/// 100 000 x 100 000 entries. Joining a collection with itself reports each
/// unordered pair once.
pub fn join_response(
    collection: &Collection,
    other: &Collection,
    params: JoinParams,
) -> Result<JoinResponse, ServerError> {
    let max_distance = parse_max_distance(params.within.as_deref())?;
    let limit = join_limit(params.limit.as_deref())?;
    let count_mode = parse_count_mode(params.count.as_deref())?;

    // The traversal always counts through, so `numberMatched` is the true
    // total; collection stops at the cap, or immediately in `count=only`.
    let cap = if count_mode == CountMode::Only {
        0
    } else {
        limit.unwrap_or(usize::MAX)
    };
    let total = std::cell::Cell::new(0usize);
    let mut pairs: Vec<JoinPair> = Vec::new();
    {
        let mut emit = |a: usize, b: usize| {
            total.set(total.get() + 1);
            if pairs.len() < cap {
                pairs.push(JoinPair { a, b });
            }
            ControlFlow::<()>::Continue(())
        };
        match (
            collection.join_index()?,
            (collection.id() != other.id()).then(|| other.join_index()),
        ) {
            (JoinIndex::D2(index), None) => {
                let _ = index.pairs_within_each(max_distance, &mut emit);
            }
            (JoinIndex::D3(index), None) => {
                let _ = index.pairs_within_each(max_distance, &mut emit);
            }
            (JoinIndex::D2(a), Some(views)) => match views? {
                JoinIndex::D2(b) => {
                    let _ = a.join_within_each(b, max_distance, &mut emit);
                }
                JoinIndex::D3(_) => return Err(dimension_mismatch(collection, other)),
            },
            (JoinIndex::D3(a), Some(views)) => match views? {
                JoinIndex::D3(b) => {
                    let _ = a.join_within_each(b, max_distance, &mut emit);
                }
                JoinIndex::D2(_) => return Err(dimension_mismatch(collection, other)),
            },
        }
    }

    Ok(JoinResponse {
        collection_id: collection.id().to_owned(),
        join_collection_id: other.id().to_owned(),
        within: max_distance,
        count: count_mode,
        number_matched: total.get(),
        number_returned: pairs.len(),
        pairs,
    })
}

/// Query parameters accepted by `/collections/{id}/anti-join/{other}`.
///
/// The same three as the join, and unknown parameters are rejected the same
/// way: the result is a subset of one collection's entries, so `limit` and
/// `count` mean exactly what they mean there.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AntiJoinParams {
    /// Distance bound as a number, in coordinate units. Required. An entry is
    /// reported when *no* entry of `other` lies within `max_distance` of it;
    /// negative or NaN is rejected.
    #[serde(default)]
    pub within: Option<String>,
    /// Maximum returned entries, 1..=10 000. `numberMatched` always reports
    /// the true total — the traversal counts through even when collecting
    /// stops.
    #[serde(default)]
    pub limit: Option<String>,
    /// Set to `only` to return `numberMatched` without any entries.
    #[serde(default)]
    pub count: Option<String>,
}

/// `/collections/{id}/anti-join/{other}` response envelope.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AntiJoinResponse {
    /// Collection whose entries are reported.
    pub collection_id: String,
    /// Collection searched for partners.
    pub join_collection_id: String,
    /// Effective distance bound.
    pub within: f64,
    /// Count mode: `records` (default) or `only`.
    pub count: CountMode,
    /// Total unpaired entries, before any limit.
    pub number_matched: usize,
    /// Returned entries after the limit.
    pub number_returned: usize,
    /// Entry ordinals of `collectionId` with no partner within `max_distance`.
    pub items: Vec<usize>,
}

/// Distance anti-join `GET /collections/{id}/anti-join/{other}`.
///
/// The entries of `id` that have *no* entry of `other` within `max_distance` — the
/// noise side of [`join_response`], "which towers no cable comes near". One
/// pruned descent into `other` per entry of `id`.
///
/// `other` may not equal `id`. Against itself every entry pairs with itself at
/// distance zero, so the literal answer is always empty; the question people
/// mean there — which entries have no *other* entry nearby — is what
/// `/components` answers, where an isolated entry is its own label. Rather
/// than quietly redefine the operation for one case, this rejects it and says
/// where to go. (The alternative was to define the self form as isolation and
/// skip the diagonal; that would have made `anti-join` mean two different
/// things depending on its arguments.)
pub fn anti_join_response(
    collection: &Collection,
    other: &Collection,
    params: AntiJoinParams,
) -> Result<AntiJoinResponse, ServerError> {
    if collection.id() == other.id() {
        return Err(ServerError::UnsupportedQuery(format!(
            "`{}` cannot be anti-joined with itself: every entry is at distance zero from itself, so the answer is always empty; for entries with no *other* entry within max_distance use /collections/{}/components",
            collection.id(),
            collection.id()
        )));
    }
    let max_distance = parse_max_distance(params.within.as_deref())?;
    let limit = join_limit(params.limit.as_deref())?;
    let count_mode = parse_count_mode(params.count.as_deref())?;

    // Same shape as the join: the traversal always runs to completion, so
    // `numberMatched` is the true total and the cap only bounds collection.
    let cap = if count_mode == CountMode::Only {
        0
    } else {
        limit.unwrap_or(usize::MAX)
    };
    let mut total = 0usize;
    let mut items: Vec<usize> = Vec::new();
    {
        let mut emit = |i: usize| {
            total += 1;
            if items.len() < cap {
                items.push(i);
            }
            ControlFlow::<()>::Continue(())
        };
        match (collection.join_index()?, other.join_index()?) {
            (JoinIndex::D2(a), JoinIndex::D2(b)) => {
                let _ = a.anti_join_within_each(b, max_distance, &mut emit);
            }
            (JoinIndex::D3(a), JoinIndex::D3(b)) => {
                let _ = a.anti_join_within_each(b, max_distance, &mut emit);
            }
            _ => return Err(dimension_mismatch(collection, other)),
        }
    }

    Ok(AntiJoinResponse {
        collection_id: collection.id().to_owned(),
        join_collection_id: other.id().to_owned(),
        within: max_distance,
        count: count_mode,
        number_matched: total,
        number_returned: items.len(),
        items,
    })
}

/// Query parameters accepted by `/collections/{id}/components`.
///
/// There is no `limit`: `labels` has one entry per index entry by definition,
/// so a limit would return a truncated labelling, which is not a labelling of
/// anything. `count=only` is the cheap form when only the component count is
/// wanted.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentsParams {
    /// Distance bound as a number, in coordinate units. Required. Two entries
    /// are connected when their boxes lie within `max_distance` of each other;
    /// negative or NaN is rejected.
    #[serde(default)]
    pub within: Option<String>,
    /// Set to `only` to return `componentCount` without the labels.
    #[serde(default)]
    pub count: Option<String>,
}

/// `/collections/{id}/components` response envelope.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ComponentsResponse {
    /// Collection the components are over.
    pub collection_id: String,
    /// Effective distance bound.
    pub within: f64,
    /// Count mode: `records` (default) or `only`.
    pub count: CountMode,
    /// Number of index entries, and so of labels in `records` mode.
    pub item_count: usize,
    /// Number of distinct components.
    pub component_count: usize,
    /// One label per entry, by entry ordinal: the smallest entry ordinal in
    /// that entry's component. Empty in `count=only` mode.
    pub labels: Vec<usize>,
}

/// Proximity components `GET /collections/{id}/components?within=`.
///
/// Labels every entry with the smallest entry ordinal in its component of the
/// `max_distance`-proximity graph — the graph whose edges are the pairs
/// [`join_response`] reports for this collection against itself. An entry with
/// no neighbour is its own label. There is no `{other}` segment: a component
/// is a property of one graph, and the graph here is the collection's own.
///
/// **The labels identify components; they are not clusters.** Distance
/// proximity is not transitive — a chain of entries each within `max_distance` of
/// the next is one component no matter how far its ends lie apart — so this
/// reports exactly what the graph defines, and whether a chained component
/// should stay merged is the caller's call.
///
/// `labels` is one entry per index entry, so a large collection returns a
/// large body; `count=only` returns just `componentCount`, which is the
/// distinct labels counted without shipping them.
pub fn components_response(
    collection: &Collection,
    params: ComponentsParams,
) -> Result<ComponentsResponse, ServerError> {
    let max_distance = parse_max_distance(params.within.as_deref())?;
    let count_mode = parse_count_mode(params.count.as_deref())?;

    let labels = match collection.join_index()? {
        JoinIndex::D2(index) => index.pairs_within_components(max_distance),
        JoinIndex::D3(index) => index.pairs_within_components(max_distance),
    };
    let item_count = labels.len();
    // A component's label is the smallest ordinal in it, so the distinct
    // labels are exactly the components — and every label is its own
    // component's representative, so counting the fixed points is enough.
    let component_count = labels
        .iter()
        .enumerate()
        .filter(|&(index, &label)| index == label)
        .count();

    Ok(ComponentsResponse {
        collection_id: collection.id().to_owned(),
        within: max_distance,
        count: count_mode,
        item_count,
        component_count,
        labels: if count_mode == CountMode::Only {
            Vec::new()
        } else {
            labels
        },
    })
}

/// Query parameters accepted by `/collections/{id}/nearest`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NearestParams {
    /// The query point as `x,y` (2D) or `x,y,z` (3D), in the collection's
    /// coordinates. Required.
    #[serde(default)]
    pub point: Option<String>,
    /// How many neighbours, 1..=10 000. Required.
    #[serde(default)]
    pub k: Option<String>,
    /// `planar` (Euclidean in coordinate units, the default unless the
    /// artifact declares spherical edges) or `spherical` (great-circle metres
    /// over lon/lat degrees, 2D only).
    #[serde(default)]
    pub metric: Option<String>,
    /// Optional cutoff in the metric's units: only neighbours within this
    /// distance are returned, so fewer than `k` may come back.
    #[serde(default)]
    pub within: Option<String>,
    /// `treat_as_planar` vouches that a collection declaring planar edges
    /// stores lon/lat degrees, which lets `metric=spherical` run there —
    /// the same opt-in the `radius` search takes.
    #[serde(default)]
    pub nonplanar: Option<String>,
}

/// The distance a `/nearest` query orders by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NearestMetric {
    /// Euclidean distance in the collection's coordinate units, the
    /// point-to-box distance the core kNN uses. Any dimensionality.
    Planar,
    /// Great-circle (haversine) metres from a lon/lat point to the closest
    /// point of each entry's lon/lat box. 2D only.
    Spherical,
}

/// One `/nearest` answer.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NearestItem {
    /// Entry ordinal in the collection.
    pub entry: usize,
    /// Distance in the metric's units: coordinate units for `planar`, metres
    /// for `spherical`. Box distance, so a lower bound on the distance to the
    /// entry's real geometry, exact for points.
    pub distance: f64,
}

/// `/collections/{id}/nearest` response envelope.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NearestResponse {
    /// Collection searched.
    pub collection_id: String,
    /// Effective query point.
    pub point: Vec<f64>,
    /// Requested neighbour count.
    pub k: usize,
    /// Effective metric.
    pub metric: NearestMetric,
    /// Effective cutoff, when one was given.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub within: Option<f64>,
    /// Returned neighbours, `k` at most.
    pub number_returned: usize,
    /// Nearest first.
    pub items: Vec<NearestItem>,
}

/// Nearest neighbours `GET /collections/{id}/nearest?point=&k=`.
///
/// The k entries nearest a point, nearest first, with their distances — the
/// one question `/search` cannot express: a radius needs a guess and a bbox
/// needs two. Runs the core best-first kNN over the same cached owned index
/// the join family uses, so the traversal never leaves memory.
///
/// Which distance is meant is the part worth being explicit about. A
/// collection stores numbers; whether they are metres on a plane or degrees
/// on a sphere is declared by its edge model, so `metric` defaults from that
/// declaration: `spherical` where the artifact says its edges are spherical,
/// `planar` otherwise. Asking for `spherical` on a collection that does not
/// declare it is refused (422) unless `nonplanar=treat_as_planar` vouches for
/// lon/lat content, exactly as a `radius` search is — GeoJSON and plain
/// GeoParquet declare planar edges while storing degrees, and the caller is
/// the one who knows. A 3D collection is planar only.
pub fn nearest_response(
    collection: &Collection,
    params: NearestParams,
) -> Result<NearestResponse, ServerError> {
    let manifest = collection.manifest();
    let is_3d = is_3d(manifest.dims);
    let point = parse_point(params.point.as_deref(), if is_3d { 3 } else { 2 })?;
    let k = parse_k(params.k.as_deref())?;
    let within = parse_optional_max_distance(params.within.as_deref())?;
    let nonplanar = parse_nonplanar(params.nonplanar.as_deref())?;
    let declares_spherical = matches!(manifest.edges, EdgeModel::Spherical);
    let metric = match params.metric.as_deref() {
        None => {
            if declares_spherical && !is_3d {
                NearestMetric::Spherical
            } else {
                NearestMetric::Planar
            }
        }
        Some("planar") => NearestMetric::Planar,
        Some("spherical") => NearestMetric::Spherical,
        Some(other) => {
            return Err(ServerError::InvalidMetric(format!(
                "metric must be `planar` or `spherical`, got `{other}`"
            )));
        }
    };
    if metric == NearestMetric::Spherical {
        if is_3d {
            return Err(ServerError::UnsupportedQuery(format!(
                "collection `{}` is 3D; a spherical metric is a lon/lat question -- use metric=planar",
                collection.id()
            )));
        }
        if !declares_spherical && nonplanar != NonPlanarMode::TreatAsPlanar {
            return Err(ServerError::UnsupportedQuery(format!(
                "collection `{}` declares {:?} edges, so a spherical distance over its \
                 coordinates is not known to mean anything; pass nonplanar=treat_as_planar \
                 to vouch that they are lon/lat degrees",
                collection.id(),
                manifest.edges
            )));
        }
        let (lon, lat) = (point[0], point[1]);
        if !(-180.0..=180.0).contains(&lon) || !(-90.0..=90.0).contains(&lat) {
            return Err(ServerError::InvalidPoint(format!(
                "a spherical query point is lon,lat in degrees: longitude in [-180, 180] and \
                 latitude in [-90, 90], got {lon},{lat}"
            )));
        }
    }

    let cutoff = within.unwrap_or(f64::INFINITY);
    let mut items = Vec::with_capacity(k.min(1024));
    let mut take = |entry: usize, distance: f64| -> ControlFlow<()> {
        items.push(NearestItem { entry, distance });
        if items.len() >= k {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    match (collection.join_index()?, metric) {
        (JoinIndex::D2(index), NearestMetric::Planar) => {
            let _ = index.neighbors_each(Point2D::new(point[0], point[1]), cutoff, |i, d2| {
                take(i, d2.sqrt())
            });
        }
        (JoinIndex::D2(index), NearestMetric::Spherical) => {
            let query = (point[0], point[1]);
            let _ = index.neighbors_metric_each(
                |bounds| haversine_distance_2d(query, bounds, EARTH_RADIUS_M),
                cutoff,
                &mut take,
            );
        }
        (JoinIndex::D3(index), _) => {
            let _ = index.neighbors_each(
                Point3D::new(point[0], point[1], point[2]),
                cutoff,
                |i, d2| take(i, d2.sqrt()),
            );
        }
    }

    Ok(NearestResponse {
        collection_id: collection.id().to_owned(),
        point,
        k,
        metric,
        within,
        number_returned: items.len(),
        items,
    })
}

/// Query parameters accepted by `/collections/{id}/pick`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PickParams {
    /// The ray origin as `x,y,z`, in the collection's coordinates — the
    /// camera position (the frustum's apex). Required.
    #[serde(default)]
    pub origin: Option<String>,
    /// The ray direction as `dx,dy,dz`; need not be normalized, must not be
    /// zero. Required.
    #[serde(default)]
    pub dir: Option<String>,
    /// The click's angular tolerance: the pixel frustum's half-angle in
    /// degrees, `(0, 90)`. Required — a pick with no tolerance is a raycast,
    /// not this endpoint.
    #[serde(default, rename = "halfAngle")]
    pub half_angle: Option<String>,
    /// Distance along the ray where the frustum starts, in coordinate units.
    /// Defaults to `0`.
    #[serde(default)]
    pub near: Option<String>,
    /// How many candidates, 1..=10 000. Defaults to `1` — the click's answer.
    #[serde(default)]
    pub limit: Option<String>,
}

/// One `/pick` answer.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PickItem {
    /// Entry ordinal in the collection.
    pub entry: usize,
    /// Squared perpendicular distance from the ray to the entry's box, in
    /// direction-length units squared; `0.0` when the ray pierces the box.
    /// A lower bound on the distance to the entry's real geometry.
    pub distance_squared: f64,
    /// Ray entry parameter of the box, in direction-length units
    /// ([`f64::INFINITY`] when the ray misses the box). A lower bound on the
    /// `t` of the geometry inside.
    pub entry_t: f64,
}

/// `/collections/{id}/pick` response envelope.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PickResponse {
    /// Collection searched.
    pub collection_id: String,
    /// Effective ray origin.
    pub origin: Vec<f64>,
    /// Effective ray direction, as given.
    pub dir: Vec<f64>,
    /// Effective half-angle, in degrees.
    pub half_angle_deg: f64,
    /// Effective near distance.
    pub near: f64,
    /// Requested candidate count.
    pub limit: usize,
    /// Number of candidates returned.
    pub number_returned: usize,
    /// Candidates in pick order: boxes the ray pierces first (near-to-far),
    /// then boxes it only grazes by increasing perpendicular distance.
    pub items: Vec<PickItem>,
}

/// `/collections/{id}/pick`: the click's ordered broad phase over a 3D
/// collection. See [`pick_response`].
pub fn pick_response(
    collection: &Collection,
    params: PickParams,
) -> Result<PickResponse, ServerError> {
    let manifest = collection.manifest();
    if !is_3d(manifest.dims) {
        return Err(ServerError::UnsupportedQuery(format!(
            "collection `{}` is 2D; a pick is a 3D question (a ray and a pixel frustum)",
            collection.id()
        )));
    }
    let origin = parse_point(params.origin.as_deref(), 3)?;
    let dir = parse_dir(params.dir.as_deref())?;
    let half_angle_deg = parse_half_angle(params.half_angle.as_deref())?;
    let near = match params.near.as_deref() {
        None => 0.0,
        Some(raw) => raw
            .parse::<f64>()
            .map_err(|_| ServerError::InvalidFrustum(format!("`{raw}` is not a number")))?,
    };
    let limit = match params.limit.as_deref() {
        None => 1,
        Some(raw) => parse_limit(raw)?,
    };

    let ray = Ray3D::new(
        Point3D::new(origin[0], origin[1], origin[2]),
        dir[0],
        dir[1],
        dir[2],
        f64::INFINITY,
    );
    let half_angle = half_angle_deg.to_radians();
    let frustum = Frustum3D::try_from_ray(ray, half_angle, near)
        .map_err(|e| ServerError::InvalidFrustum(e.to_string()))?;

    let JoinIndex::D3(index) = collection.join_index()? else {
        return Err(ServerError::UnsupportedQuery(
            "a pick needs a 3D collection".to_string(),
        ));
    };
    let items: Vec<PickItem> = index
        .search_pick(frustum, ray, limit)
        .into_iter()
        .map(|hit| PickItem {
            entry: hit.index,
            distance_squared: hit.distance_squared,
            entry_t: hit.entry_t,
        })
        .collect();

    Ok(PickResponse {
        collection_id: collection.id().to_owned(),
        origin,
        dir,
        half_angle_deg,
        near,
        limit,
        number_returned: items.len(),
        items,
    })
}

/// Three finite numbers, not all zero — a ray direction.
fn parse_dir(raw: Option<&str>) -> Result<Vec<f64>, ServerError> {
    let raw = raw.ok_or_else(|| {
        ServerError::InvalidQuery("dir is required: dx,dy,dz of the pick ray".to_string())
    })?;
    let mut dir = Vec::with_capacity(3);
    for part in raw.split(',') {
        let part = part.trim();
        let value: f64 = part
            .parse()
            .map_err(|_| ServerError::InvalidQuery(format!("`{part}` is not a number")))?;
        if !value.is_finite() {
            return Err(ServerError::InvalidQuery(format!("`{part}` is not finite")));
        }
        dir.push(value);
    }
    if dir.len() != 3 {
        return Err(ServerError::InvalidQuery(format!(
            "dir must have 3 components (dx,dy,dz), got {}",
            dir.len()
        )));
    }
    if dir.iter().all(|&d| d == 0.0) {
        return Err(ServerError::InvalidQuery(
            "dir must not be all zeros: a zero direction is a point, not a ray".to_string(),
        ));
    }
    Ok(dir)
}

/// The click's angular tolerance in degrees, `(0, 90)`.
fn parse_half_angle(raw: Option<&str>) -> Result<f64, ServerError> {
    let raw = raw.ok_or_else(|| {
        ServerError::InvalidFrustum(
            "halfAngle is required: the pixel frustum's half-angle in degrees, in (0, 90), \
             e.g. halfAngle=0.5"
                .to_string(),
        )
    })?;
    let value: f64 = raw
        .parse()
        .map_err(|_| ServerError::InvalidFrustum(format!("`{raw}` is not a number")))?;
    if !(value > 0.0 && value < 90.0) || !value.is_finite() {
        return Err(ServerError::InvalidFrustum(format!(
            "halfAngle must be in (0, 90) degrees, got `{raw}`"
        )));
    }
    Ok(value)
}

/// `/pick`'s candidate count: optional, defaults to 1.
fn parse_limit(raw: &str) -> Result<usize, ServerError> {
    let limit: usize = raw
        .parse()
        .map_err(|_| ServerError::InvalidLimit(format!("`{raw}` is not a number")))?;
    if limit == 0 || limit > MAX_LIMIT {
        return Err(ServerError::InvalidLimit(format!(
            "limit must be between 1 and {MAX_LIMIT}"
        )));
    }
    Ok(limit)
}

fn parse_point(raw: Option<&str>, dims: usize) -> Result<Vec<f64>, ServerError> {
    let raw = raw.ok_or_else(|| {
        ServerError::InvalidPoint(format!(
            "point is required: {} comma-separated numbers, e.g. point={}",
            dims,
            if dims == 3 { "1,2,3" } else { "1,2" }
        ))
    })?;
    let mut point = Vec::with_capacity(dims);
    for part in raw.split(',') {
        let part = part.trim();
        let value: f64 = part
            .parse()
            .map_err(|_| ServerError::InvalidPoint(format!("`{part}` is not a number")))?;
        if !value.is_finite() {
            return Err(ServerError::InvalidPoint(format!("`{part}` is not finite")));
        }
        point.push(value);
    }
    if point.len() != dims {
        return Err(ServerError::InvalidPoint(format!(
            "point must have {dims} coordinates for this collection, got {}",
            point.len()
        )));
    }
    Ok(point)
}

fn parse_k(raw: Option<&str>) -> Result<usize, ServerError> {
    let raw = raw.ok_or_else(|| {
        ServerError::InvalidK("k is required: how many neighbours, e.g. k=10".to_string())
    })?;
    let k: usize = raw
        .parse()
        .map_err(|_| ServerError::InvalidK(format!("`{raw}` is not a number")))?;
    if k == 0 || k > MAX_LIMIT {
        return Err(ServerError::InvalidK(format!(
            "k must be between 1 and {MAX_LIMIT}"
        )));
    }
    Ok(k)
}

/// `within` where it is a cutoff rather than the operation's own bound:
/// absent means unbounded, present must be finite and non-negative.
fn parse_optional_max_distance(raw: Option<&str>) -> Result<Option<f64>, ServerError> {
    raw.map(|raw| parse_max_distance(Some(raw))).transpose()
}

/// Query parameters accepted by `/collections/{id}/closest-pair/{other}`:
/// none. The struct exists so an unknown parameter is refused like everywhere
/// else, rather than silently ignored.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClosestPairParams {}

/// The closest pair, when both collections hold at least one entry (and, for
/// the self form, at least two).
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClosestPairItem {
    /// Entry ordinal in `collectionId`.
    pub a: usize,
    /// Entry ordinal in `joinCollectionId`.
    pub b: usize,
    /// Box-to-box distance in coordinate units, zero when the boxes overlap.
    pub distance: f64,
}

/// `/collections/{id}/closest-pair/{other}` response envelope.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClosestPairResponse {
    /// Collection the `a` side is drawn from.
    pub collection_id: String,
    /// Collection the `b` side is drawn from; equals `collectionId` for the
    /// self form.
    pub join_collection_id: String,
    /// The nearest pair, or `null` when there is none to report.
    pub pair: Option<ClosestPairItem>,
}

/// Closest pair `GET /collections/{id}/closest-pair/{other}`.
///
/// The one member of the join family that needs no bound: where `/join`
/// reports everything within `within`, this reports the single nearest pair
/// and its distance, so it is also the answer to "how small a `within` would
/// find anything". `other` may equal `id` — the self form reports the nearest
/// pair of *distinct* entries. Best-first over pairs of nodes on the same
/// cached owned indexes; the distance is between boxes, in coordinate units,
/// so it is a lower bound on the geometries' distance and exact for points.
///
/// `pair` is `null` when a collection is empty, or the self form has fewer
/// than two entries. Ties are broken by traversal order, which is not part of
/// the interface.
pub fn closest_pair_response(
    collection: &Collection,
    other: &Collection,
    _params: ClosestPairParams,
) -> Result<ClosestPairResponse, ServerError> {
    let found = if collection.id() == other.id() {
        match collection.join_index()? {
            JoinIndex::D2(index) => index.closest_pair(),
            JoinIndex::D3(index) => index.closest_pair(),
        }
    } else {
        match (collection.join_index()?, other.join_index()?) {
            (JoinIndex::D2(a), JoinIndex::D2(b)) => a.closest_pair_to(b),
            (JoinIndex::D3(a), JoinIndex::D3(b)) => a.closest_pair_to(b),
            _ => return Err(dimension_mismatch(collection, other)),
        }
    };
    Ok(ClosestPairResponse {
        collection_id: collection.id().to_owned(),
        join_collection_id: other.id().to_owned(),
        pair: found.map(|(a, b, distance)| ClosestPairItem { a, b, distance }),
    })
}

fn dimension_mismatch(collection: &Collection, other: &Collection) -> ServerError {
    ServerError::UnsupportedQuery(format!(
        "`{}` and `{}` are different dimensions; a distance join needs both collections in 2D or both in 3D",
        collection.id(),
        other.id()
    ))
}

fn parse_max_distance(raw: Option<&str>) -> Result<f64, ServerError> {
    let raw = raw.ok_or_else(|| {
        ServerError::InvalidWithin(
            "within is required: the distance bound in coordinate units, e.g. within=500"
                .to_string(),
        )
    })?;
    let max_distance: f64 = raw
        .parse()
        .map_err(|_| ServerError::InvalidWithin(format!("`{raw}` is not a number")))?;
    if !max_distance.is_finite() || max_distance < 0.0 {
        return Err(ServerError::InvalidWithin(format!(
            "within must be a finite non-negative number, got `{raw}`"
        )));
    }
    Ok(max_distance)
}

fn join_limit(raw: Option<&str>) -> Result<Option<usize>, ServerError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let limit: usize = raw
        .parse()
        .map_err(|_| ServerError::InvalidLimit(format!("`{raw}` is not a number")))?;
    if limit == 0 || limit > MAX_LIMIT {
        return Err(ServerError::InvalidLimit(format!(
            "limit must be between 1 and {MAX_LIMIT}"
        )));
    }
    Ok(Some(limit))
}

/// Search `/items`.
pub fn items_response(
    collection: &Collection,
    params: SearchParams,
) -> Result<FeatureCollectionResponse, ServerError> {
    if params.payload.is_some() {
        return Err(ServerError::UnsupportedQuery(
            "payload is only supported on /search".to_string(),
        ));
    }
    if params.level.is_some() {
        return Err(ServerError::UnsupportedQuery(
            "level is only supported on /search".to_string(),
        ));
    }
    if params.identity.is_some() {
        return Err(ServerError::UnsupportedQuery(
            "identity is only supported on /search".to_string(),
        ));
    }
    if params.count.is_some() {
        return Err(ServerError::UnsupportedQuery(
            "count is only supported on /search".to_string(),
        ));
    }
    if params.frustum.is_some() {
        return Err(ServerError::UnsupportedQuery(
            "frustum is only supported on /search".to_string(),
        ));
    }
    if !matches!(
        collection.manifest().payload_plan,
        PayloadPlan::FeatureJson { .. }
    ) {
        return Err(ServerError::UnsupportedPayload(format!(
            "collection `{}` cannot serve /items because its artifact payload is not feature_json; use /search",
            collection.id()
        )));
    }
    let options = SearchOptions::from_params(&params)?;
    let outcome = search_records(
        collection,
        &options.shape,
        options.predicate,
        options.nonplanar,
        RecordShape {
            payload: PayloadMode::Full,
            level: ResultLevel::Feature,
            // GeoJSON features carry their own `id`, so the server never emits
            // a separate `featureRef` here.
            identity: IdentityMode::Ref,
        },
        options.offset,
        options.limit,
    )?;
    let number_matched = outcome
        .number_matched
        .expect("/items always counts: it never takes count=estimate");
    let page_len = outcome.records.len();
    let features = outcome
        .records
        .into_iter()
        .filter_map(|record| match record.payload {
            Some(MatchPayload::FeatureJson { feature }) => feature,
            _ => None,
        })
        .collect::<Vec<_>>();
    // Nothing here can be dropped today: the payload plan is checked to be
    // `FeatureJson` above, `PayloadMode::Full` is passed unconditionally, and
    // that combination always decodes a body. Those three facts now sit three
    // layers apart, so pin the consequence rather than trusting the reader to
    // re-derive it.
    debug_assert_eq!(
        features.len(),
        page_len,
        "an /items page silently lost a feature"
    );
    Ok(FeatureCollectionResponse {
        kind: "FeatureCollection",
        number_matched,
        number_returned: features.len(),
        query: QueryInfo {
            bbox: options.bbox(),
            frustum: options.frustum(),
            radius: options.radius(),
            polygon: options.polygon(),
            predicate: options.predicate,
            level: None,
            payload: None,
            identity: None,
            count: None,
            nonplanar: (options.predicate == QueryPredicate::Intersects || options.is_exact())
                .then_some(options.nonplanar),
            limit: options.limit,
            offset: options.offset,
        },
        features,
    })
}

/// The region a search was asked for.
///
/// A frustum arrives as six planes rather than as a view-projection matrix on
/// purpose. A matrix carries two conventions the wire cannot recover -- the
/// clip-space depth range (`ClipSpaceZ`, which this project refuses to default
/// silently because it is not derivable from the matrix) and row- versus
/// column-major storage -- and getting either wrong moves the near plane
/// without failing. Planes have no conventions left in them: the client
/// resolves both locally, where it knows the answer, and sends the result.
/// `Frustum3D::from_view_projection` is right there for it to use.
enum QueryShape {
    Bbox(Vec<f64>),
    Frustum(Frustum3D),
    /// A spherical cap around a lon/lat point. Always exact: the index answers
    /// with the candidate boxes covering the cap, and the real distance test
    /// happens against source geometry afterwards.
    Radius {
        lon: f64,
        lat: f64,
        metres: f64,
    },
    /// A polygon or multipolygon. Unlike a radius this is *not* inherently
    /// exact: geo drives the index traversal with the polygon itself, pruning
    /// subtrees that fall outside it rather than fetching its bounding box, so
    /// it needs no payload. `predicate=intersects` still refines the
    /// candidates that survive against real source geometry.
    Polygon(MultiPolygon<f64>),
}

struct SearchOptions {
    shape: QueryShape,
    limit: usize,
    offset: usize,
    predicate: QueryPredicate,
    nonplanar: NonPlanarMode,
}

impl SearchOptions {
    fn from_params(params: &SearchParams) -> Result<Self, ServerError> {
        ensure_single_shape([
            ("bbox", params.bbox.is_some()),
            ("frustum", params.frustum.is_some()),
            ("radius", params.radius.is_some()),
            ("polygon", params.polygon.is_some()),
        ])?;
        let shape = match (
            params.frustum.as_deref(),
            params.radius.as_deref(),
            params.polygon.as_deref(),
            params.bbox.as_deref(),
        ) {
            (Some(raw), _, _, _) => QueryShape::Frustum(parse_frustum(raw)?),
            (_, Some(raw), _, _) => parse_radius(raw)?,
            (_, _, Some(raw), _) => QueryShape::Polygon(parse_polygon(raw)?),
            (_, _, _, raw) => QueryShape::Bbox(parse_bbox(raw)?),
        };
        let (limit, offset) = limit_offset(params.limit.as_deref(), params.offset.as_deref())?;
        let predicate = parse_predicate(params.predicate.as_deref())?;
        let nonplanar = parse_nonplanar(params.nonplanar.as_deref())?;
        Ok(Self {
            shape,
            limit,
            offset,
            predicate,
            nonplanar,
        })
    }

    fn from_body(body: &SearchBody) -> Result<Self, ServerError> {
        ensure_single_shape([
            ("bbox", body.bbox.is_some()),
            ("frustum", body.frustum.is_some()),
            ("radius", body.radius.is_some()),
            ("polygon", body.polygon.is_some()),
        ])?;
        let shape = match (
            body.frustum,
            body.radius,
            body.polygon.clone(),
            body.bbox.clone(),
        ) {
            (Some(planes), _, _, _) => QueryShape::Frustum(validate_frustum_planes(planes)?),
            (_, Some([lon, lat, metres]), _, _) => validate_radius(lon, lat, metres)?,
            (_, _, Some(rings), _) => QueryShape::Polygon(validate_polygon_rings(rings)?),
            (_, _, _, Some(values)) => QueryShape::Bbox(validate_bbox(values)?),
            (None, None, None, None) => {
                return Err(ServerError::InvalidBbox("bbox is required".to_string()));
            }
        };
        let limit = match body.limit {
            Some(limit) => validate_limit(limit)?,
            None => DEFAULT_LIMIT,
        };
        let offset = body.offset.unwrap_or(0);
        let predicate = parse_predicate(body.predicate.as_deref())?;
        let nonplanar = parse_nonplanar(body.nonplanar.as_deref())?;
        Ok(Self {
            shape,
            limit,
            offset,
            predicate,
            nonplanar,
        })
    }

    /// The bbox to echo back, if the query was one.
    fn bbox(&self) -> Option<Vec<f64>> {
        match &self.shape {
            QueryShape::Bbox(bbox) => Some(bbox.clone()),
            _ => None,
        }
    }

    /// The frustum planes to echo back, if the query was one.
    fn frustum(&self) -> Option<[[f64; 4]; 6]> {
        match &self.shape {
            QueryShape::Frustum(frustum) => Some(*frustum.planes()),
            _ => None,
        }
    }

    /// The radius to echo back, if the query was one.
    fn radius(&self) -> Option<[f64; 3]> {
        match &self.shape {
            QueryShape::Radius { lon, lat, metres } => Some([*lon, *lat, *metres]),
            _ => None,
        }
    }

    /// The polygon rings to echo back, if the query was one.
    fn polygon(&self) -> Option<Vec<Vec<Vec<[f64; 2]>>>> {
        match &self.shape {
            QueryShape::Polygon(multi) => Some(multi_polygon_rings(multi)),
            _ => None,
        }
    }

    /// Whether this shape narrows its own results against source geometry.
    ///
    /// A radius does, always: the index can only answer with the boxes covering
    /// the cap, so the distance test runs afterwards. That makes it behave like
    /// `predicate=intersects` whether or not the caller asked for it -- which is
    /// exactly how `gp2psindex query --radius` behaves.
    fn is_exact(&self) -> bool {
        matches!(self.shape, QueryShape::Radius { .. })
    }
}

/// Resolve `level` for a collection, naming the collection in the error when
/// it asked for a level the artifact cannot serve.
///
/// The decision itself lives in [`packed_spatial_index_geo::resolve_level`],
/// shared with every other artifact query frontend; this wrapper only adds
/// the collection id to the message.
fn resolve_level(
    collection: &Collection,
    requested: Option<ResultLevel>,
) -> Result<ResultLevel, ServerError> {
    // `LevelError` is `#[non_exhaustive]`, so it cannot be destructured
    // irrefutably here even though it has one variant today; only the
    // collection id in the message is server-specific.
    packed_spatial_index_geo::resolve_level(requested, &collection.manifest().payload_plan).map_err(
        |_: LevelError| {
            ServerError::UnsupportedLevel(format!(
                "collection `{}` stores no feature references; use level=entry",
                collection.id()
            ))
        },
    )
}

/// Matched-and-paged search result: the pre-pagination match count plus the
/// records of the requested page only.
///
/// `numberMatched` comes from the materialized header/id list because every
/// returned record needs its identity anyway. A caller that wants only the
/// number asks for `count=only`, which skips the list entirely through geo's
/// `count_entries`.
struct SearchOutcome {
    number_matched: Option<usize>,
    records: Vec<MatchRecord>,
    estimate: Option<EstimateInfo>,
}

/// What a returned record contains, independent of the path that produced it.
#[derive(Debug, Clone, Copy)]
struct RecordShape {
    payload: PayloadMode,
    level: ResultLevel,
    identity: IdentityMode,
}

impl RecordShape {
    /// Whether the requested shape needs payload bodies for the returned page.
    fn needs_payload_bodies(&self) -> bool {
        needs_payload_bodies(self.payload, self.identity)
    }

    /// Whether the artifact's paged header search can answer this shape.
    ///
    /// Paging happens over index entries. Feature-level results collapse split
    /// entries first, and that regrouping has to see the whole match set before
    /// anything can be counted or sliced — unless the artifact records that its
    /// entries never duplicate a source row, in which case the collapse is a
    /// no-op and entry order is already feature order.
    fn can_page_entries(&self, collection: &Collection) -> bool {
        matches!(self.level, ResultLevel::Entry) || !collection.entries_may_duplicate_rows()
    }
}

/// The synchronous artifact methods a bbox search needs, in a shape that is
/// the same for both dimensions.
///
/// The two search bodies differ only in the region type they search, so they
/// are written once against this trait rather than duplicated per dimension —
/// the shape the Worker demo's `AsyncGeoIndex` already takes for the async
/// path. Exact filtering deliberately stays off it: only 2D has a query
/// vocabulary to refine candidates against, so `GeoArtifactIndex2D` keeps that
/// path to itself instead of every implementor carrying a method one of them
/// cannot answer.
trait SyncGeoIndex {
    /// Region type this dimension searches.
    ///
    /// `Clone`, not `Copy`: `GeoQuery2D`'s polygon variant owns its rings.
    type Query: Clone;

    fn search_entry_ids(&self, query: Self::Query) -> Result<Vec<usize>, GeoError>;

    fn search_match_headers(&self, query: Self::Query) -> Result<Vec<GeoMatchHeader>, GeoError>;

    fn search_match_headers_page(
        &self,
        query: Self::Query,
        offset: usize,
        limit: usize,
    ) -> Result<GeoMatchHeaderPage, GeoError>;

    fn fetch_matches(&self, headers: &[GeoMatchHeader]) -> Result<Vec<GeoMatch>, GeoError>;
}

macro_rules! impl_sync_geo_index {
    ($index:ident, $query:ty) => {
        impl<R: RangeReader> SyncGeoIndex for $index<R> {
            type Query = $query;

            fn search_entry_ids(&self, query: Self::Query) -> Result<Vec<usize>, GeoError> {
                <$index<R>>::search_entry_ids(self, query)
            }

            fn search_match_headers(
                &self,
                query: Self::Query,
            ) -> Result<Vec<GeoMatchHeader>, GeoError> {
                <$index<R>>::search_match_headers(self, query)
            }

            fn search_match_headers_page(
                &self,
                query: Self::Query,
                offset: usize,
                limit: usize,
            ) -> Result<GeoMatchHeaderPage, GeoError> {
                <$index<R>>::search_match_headers_page(self, query, offset, limit)
            }

            fn fetch_matches(&self, headers: &[GeoMatchHeader]) -> Result<Vec<GeoMatch>, GeoError> {
                <$index<R>>::fetch_matches(self, headers)
            }
        }
    };
}

impl_sync_geo_index!(GeoArtifactIndex2D, GeoQuery2D);
impl_sync_geo_index!(GeoArtifactIndex3D, GeoQuery3D);

/// Answer `count=only`: how many index entries match, without materializing
/// one of them.
///
/// Refused rather than approximated in the two cases where the index's own
/// count is not the number the caller asked for:
///
/// * `predicate=intersects` narrows candidates by exact geometry *after* the
///   index answers, so the index count is an upper bound, not the answer.
/// * `level=feature` on a collection whose entries can duplicate a source row
///   needs those rows collapsed, which means reading the matches -- exactly
///   the work this mode exists to skip. Entry level counts fine there.
fn count_only_outcome(
    collection: &Collection,
    query_shape: &QueryShape,
    predicate: QueryPredicate,
    shape: RecordShape,
) -> Result<SearchOutcome, ServerError> {
    if predicate == QueryPredicate::Intersects || matches!(query_shape, QueryShape::Radius { .. }) {
        return Err(ServerError::UnsupportedQuery(
            "count=only counts index matches, which predicate=intersects narrows afterwards \
             (and a radius query is always exact); drop one of them"
                .to_string(),
        ));
    }
    if shape.level == ResultLevel::Feature && collection.entries_may_duplicate_rows() {
        return Err(ServerError::UnsupportedQuery(format!(
            "collection `{}` can store one source feature as several index entries, so a \
             feature-level count has to read the matches; use count=only with level=entry, \
             or drop count=only",
            collection.id()
        )));
    }
    let number_matched = match collection.open_local_index()? {
        GeoArtifactIndex::D2(index) => index
            .count_entries(query_2d(query_shape, collection)?)
            .map_err(ServerError::from_geo)?,
        GeoArtifactIndex::D3(index) => index
            .count_entries(query_3d(query_shape, collection)?)
            .map_err(ServerError::from_geo)?,
    };
    Ok(SearchOutcome {
        number_matched: Some(number_matched),
        records: Vec::new(),
        estimate: None,
    })
}

/// `count=estimate`: the bracket the index's cached upper levels give on how
/// many entries the bbox matches, before any read below them.
///
/// Refuses what `count=only` refuses, for the same reasons — an exact
/// predicate or a radius narrows after the index, a feature-level number on
/// a collection with split entries needs the matches — and additionally
/// anything but a bbox: the polygon and frustum shapes prune by a region
/// test the node-box arithmetic cannot score. The walk stops at the
/// directory floor, so the answer costs no reads; a tighter bracket is what
/// `count=only` is for.
fn estimate_outcome(
    collection: &Collection,
    query_shape: &QueryShape,
    predicate: QueryPredicate,
    shape: RecordShape,
) -> Result<SearchOutcome, ServerError> {
    if predicate == QueryPredicate::Intersects {
        return Err(ServerError::UnsupportedQuery(
            "count=estimate brackets index matches, which predicate=intersects narrows \
             afterwards; drop one of them"
                .to_string(),
        ));
    }
    if !matches!(query_shape, QueryShape::Bbox(_)) {
        return Err(ServerError::UnsupportedQuery(
            "count=estimate needs a bbox window: a radius, polygon or frustum prunes the \
             index by a region test that node boxes cannot score; use count=only"
                .to_string(),
        ));
    }
    if shape.level == ResultLevel::Feature && collection.entries_may_duplicate_rows() {
        return Err(ServerError::UnsupportedQuery(format!(
            "collection `{}` can store one source feature as several index entries, so a \
             feature-level number has to read the matches; use count=estimate with \
             level=entry",
            collection.id()
        )));
    }
    let (estimate, stop_level) = match collection.open_memory_index()? {
        GeoArtifactIndex::D2(index) => {
            let bbox = match query_2d(query_shape, collection)? {
                GeoQuery2D::Box2D(bbox) => bbox,
                _ => unreachable!("shape checked to be a bbox"),
            };
            let floor = index.directory_floor();
            (
                index
                    .estimate_entries(bbox, floor)
                    .map_err(ServerError::from_geo)?,
                floor,
            )
        }
        GeoArtifactIndex::D3(index) => {
            let bbox = match query_3d(query_shape, collection)? {
                GeoQuery3D::Box3D(bbox) => bbox,
                _ => unreachable!("shape checked to be a bbox"),
            };
            let floor = index.directory_floor();
            (
                index
                    .estimate_entries(bbox, floor)
                    .map_err(ServerError::from_geo)?,
                floor,
            )
        }
    };
    Ok(SearchOutcome {
        number_matched: None,
        records: Vec::new(),
        estimate: Some(EstimateInfo {
            lower: estimate.lower,
            upper: estimate.upper,
            estimate: estimate.estimate,
            nodes_tested: estimate.nodes_tested,
            stop_level,
        }),
    })
}

fn search_records(
    collection: &Collection,
    query_shape: &QueryShape,
    predicate: QueryPredicate,
    nonplanar: NonPlanarMode,
    shape: RecordShape,
    offset: usize,
    limit: usize,
) -> Result<SearchOutcome, ServerError> {
    // A radius narrows its own candidates whatever the predicate says.
    let exact =
        predicate == QueryPredicate::Intersects || matches!(query_shape, QueryShape::Radius { .. });
    match collection.open_local_index()? {
        GeoArtifactIndex::D2(index) => {
            let query = query_2d(query_shape, collection)?;
            if exact {
                return exact_records(&index, query, collection, nonplanar, shape, offset, limit);
            }
            bbox_records(&index, query, collection, shape, offset, limit)
        }
        GeoArtifactIndex::D3(index) => {
            // Resolve the shape first: a radius against a 3D artifact is a
            // wrong-dimension query, and saying so is more use than the
            // predicate complaint it would otherwise trip over -- the caller
            // never asked for exact filtering, the radius implies it.
            let query = query_3d(query_shape, collection)?;
            // The only thing 3D answers differently: `GeoQuery3D` has no
            // polygon variant, so there is no exact phase to refine candidates
            // with -- and a frustum has no narrow phase in this crate at all.
            // Everything below this line is shared with 2D.
            if exact {
                return Err(ServerError::UnsupportedPredicate(format!(
                    "collection `{}` is 3D; predicate=intersects is only supported for 2D artifacts in this server",
                    collection.id()
                )));
            }
            bbox_records(&index, query, collection, shape, offset, limit)
        }
    }
}

/// The 2D query a shape resolves to, or why it cannot be one.
fn query_2d(shape: &QueryShape, collection: &Collection) -> Result<GeoQuery2D, ServerError> {
    match shape {
        QueryShape::Bbox(bbox) if bbox.len() == 4 => Ok(GeoQuery2D::box2d(Box2D::new(
            bbox[0], bbox[1], bbox[2], bbox[3],
        ))),
        QueryShape::Bbox(_) => Err(ServerError::InvalidBbox(format!(
            "2D collection `{}` expects bbox=minx,miny,maxx,maxy",
            collection.id()
        ))),
        QueryShape::Radius { lon, lat, metres } => {
            Ok(GeoQuery2D::spherical_radius(*lon, *lat, *metres))
        }
        QueryShape::Polygon(multi) => Ok(GeoQuery2D::multi_polygon(multi.clone())),
        QueryShape::Frustum(_) => Err(ServerError::UnsupportedQuery(format!(
            "collection `{}` is 2D; a frustum query needs a 3D artifact -- use bbox",
            collection.id()
        ))),
    }
}

/// The 3D query a shape resolves to, or why it cannot be one.
fn query_3d(shape: &QueryShape, collection: &Collection) -> Result<GeoQuery3D, ServerError> {
    match shape {
        QueryShape::Bbox(bbox) if bbox.len() == 6 => Ok(GeoQuery3D::from(Box3D::new(
            bbox[0], bbox[1], bbox[2], bbox[3], bbox[4], bbox[5],
        ))),
        QueryShape::Bbox(_) => Err(ServerError::InvalidBbox(format!(
            "3D collection `{}` expects bbox=minx,miny,minz,maxx,maxy,maxz",
            collection.id()
        ))),
        QueryShape::Frustum(frustum) => Ok(GeoQuery3D::from(*frustum)),
        QueryShape::Radius { .. } => Err(ServerError::UnsupportedQuery(format!(
            "collection `{}` is 3D; a spherical radius is a 2D query -- use bbox or frustum",
            collection.id()
        ))),
        QueryShape::Polygon(_) => Err(ServerError::UnsupportedQuery(format!(
            "collection `{}` is 3D; a polygon is a 2D query -- use bbox or frustum",
            collection.id()
        ))),
    }
}

/// Answer a bbox search — the path both dimensions take.
///
/// Feature identity lives in the fixed payload prefix, so this sorts, dedupes,
/// and pages without reading payload bodies; bodies are fetched for the
/// returned page only, and only when the requested shape needs them.
fn bbox_records<I: SyncGeoIndex>(
    index: &I,
    query: I::Query,
    collection: &Collection,
    shape: RecordShape,
    offset: usize,
    limit: usize,
) -> Result<SearchOutcome, ServerError> {
    let payload_plan = &collection.manifest().payload_plan;
    // No payload section means no feature refs to sort or group by, so entry
    // ids are the whole answer.
    if matches!(payload_plan, PayloadPlan::None) {
        return Ok(id_outcome(
            index
                .search_entry_ids(query)
                .map_err(ServerError::from_geo)?,
            shape,
            offset,
            limit,
        ));
    }
    if shape.can_page_entries(collection) {
        let page = index
            .search_match_headers_page(query, offset, limit)
            .map_err(ServerError::from_geo)?;
        return page_outcome(page, shape, payload_plan, |page| index.fetch_matches(page));
    }
    let headers = index
        .search_match_headers(query)
        .map_err(ServerError::from_geo)?;
    header_outcome(headers, shape, offset, limit, payload_plan, |page| {
        index.fetch_matches(page)
    })
}

/// Answer `predicate=intersects`, which only 2D can serve.
///
/// The exact phase needs every match's geometry up front, so this materializes
/// the whole match set instead of paging headers the way [`bbox_records`] can.
fn exact_records<R: RangeReader>(
    index: &GeoArtifactIndex2D<R>,
    query: GeoQuery2D,
    collection: &Collection,
    nonplanar: NonPlanarMode,
    shape: RecordShape,
    offset: usize,
    limit: usize,
) -> Result<SearchOutcome, ServerError> {
    if matches!(collection.manifest().payload_plan, PayloadPlan::None) {
        return Err(ServerError::UnsupportedPredicate(format!(
            "collection `{}` cannot apply predicate=intersects because its artifact has no geometry payload",
            collection.id()
        )));
    }
    if !collection.supports_intersects_predicate() {
        return Err(ServerError::UnsupportedPredicate(format!(
            "collection `{}` cannot apply predicate=intersects from its artifact payload",
            collection.id()
        )));
    }
    let matches = index
        .search_matches(query.clone())
        .map_err(ServerError::from_geo)?;
    let matches = index
        .filter_matches(
            matches,
            query,
            SpatialPredicate::Intersects,
            nonplanar.into(),
        )
        .map_err(ServerError::from_geo)?;
    Ok(match_outcome(matches, shape, offset, limit))
}

/// Page an id-only (payload-less) result set.
fn id_outcome(
    mut ids: Vec<usize>,
    shape: RecordShape,
    offset: usize,
    limit: usize,
) -> SearchOutcome {
    ids.sort_unstable();
    ids.dedup();
    let number_matched = ids.len();
    let records = paginate(&ids, offset, limit)
        .into_iter()
        .map(|id| MatchRecord {
            entry_id: id,
            feature_ref: None,
            payload: match_payload_none(shape.payload),
        })
        .collect();
    SearchOutcome {
        number_matched: Some(number_matched),
        records,
        estimate: None,
    }
}

/// Sort, dedupe, and page fully-decoded matches; record mapping (base64/JSON
/// serialization) runs for the page only.
fn match_outcome(
    mut matches: Vec<GeoMatch>,
    shape: RecordShape,
    offset: usize,
    limit: usize,
) -> SearchOutcome {
    match shape.level {
        ResultLevel::Feature => GeoMatch::dedupe_by_feature(&mut matches),
        ResultLevel::Entry => GeoMatch::sort_by_entry(&mut matches),
    }
    let number_matched = matches.len();
    let records = matches
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|m| match_record(m.entry_id, Some(m.feature), m.payload, shape))
        .collect();
    SearchOutcome {
        number_matched: Some(number_matched),
        records,
        estimate: None,
    }
}

/// Sort, dedupe, and page match headers; payload bodies are fetched only for
/// the page, and only when the requested shape needs them.
///
/// Used when feature-level grouping has to happen before counting, which needs
/// the whole match set in memory. [`page_outcome`] is the bounded path.
fn header_outcome(
    mut headers: Vec<GeoMatchHeader>,
    shape: RecordShape,
    offset: usize,
    limit: usize,
    plan: &PayloadPlan,
    fetch: impl FnOnce(&[GeoMatchHeader]) -> Result<Vec<GeoMatch>, packed_spatial_index_geo::GeoError>,
) -> Result<SearchOutcome, ServerError> {
    match shape.level {
        ResultLevel::Feature => GeoMatchHeader::dedupe_by_feature(&mut headers),
        ResultLevel::Entry => GeoMatchHeader::sort_by_entry(&mut headers),
    }
    let number_matched = headers.len();
    let page: Vec<GeoMatchHeader> = headers.into_iter().skip(offset).take(limit).collect();
    Ok(SearchOutcome {
        number_matched: Some(number_matched),
        records: page_records(page, shape, plan, fetch)?,
        estimate: None,
    })
}

/// Build records from a page geo already counted and sliced.
fn page_outcome(
    page: GeoMatchHeaderPage,
    shape: RecordShape,
    plan: &PayloadPlan,
    fetch: impl FnOnce(&[GeoMatchHeader]) -> Result<Vec<GeoMatch>, packed_spatial_index_geo::GeoError>,
) -> Result<SearchOutcome, ServerError> {
    Ok(SearchOutcome {
        number_matched: Some(page.number_matched),
        records: page_records(page.headers, shape, plan, fetch)?,
        estimate: None,
    })
}

fn page_records(
    page: Vec<GeoMatchHeader>,
    shape: RecordShape,
    plan: &PayloadPlan,
    fetch: impl FnOnce(&[GeoMatchHeader]) -> Result<Vec<GeoMatch>, packed_spatial_index_geo::GeoError>,
) -> Result<Vec<MatchRecord>, ServerError> {
    if shape.needs_payload_bodies() {
        Ok(fetch(&page)
            .map_err(ServerError::from_geo)?
            .into_iter()
            .map(|m| match_record(m.entry_id, Some(m.feature), m.payload, shape))
            .collect())
    } else {
        Ok(page
            .into_iter()
            .map(|header| header_record(header, shape, plan))
            .collect())
    }
}

/// Build a record straight from a header — no payload body was read, so
/// summary mode derives `byteLength` from the header's payload length.
fn header_record(header: GeoMatchHeader, shape: RecordShape, plan: &PayloadPlan) -> MatchRecord {
    let payload = match (shape.payload, plan) {
        (PayloadMode::None, _) => None,
        (_, PayloadPlan::RowRef) => Some(MatchPayload::RowRef),
        (_, PayloadPlan::RowWkb) => Some(MatchPayload::RowWkb {
            byte_length: header.body_byte_len().unwrap_or(0),
            wkb_base64: None,
        }),
        // No `byteLength` for FeatureJson: the intersects path decodes bodies
        // instead of headers and has no cheap equivalent, so reporting it here
        // would make the field appear only on one of the two paths.
        (_, PayloadPlan::FeatureJson { .. }) => Some(MatchPayload::FeatureJson { feature: None }),
        // The header search rejects payload-less artifacts up front.
        (_, PayloadPlan::None) => None,
    };
    let mut feature = header.feature;
    // A representative part number is meaningless once split entries collapse
    // into one feature-level record. Feature-level dedupe already clears it,
    // but the paged path skips dedupe when the artifact cannot split entries.
    if matches!(shape.level, ResultLevel::Feature) {
        feature.part = None;
    }
    MatchRecord {
        entry_id: header.entry_id,
        feature_ref: Some(feature.into()),
        payload,
    }
}

fn match_record(
    entry_id: usize,
    feature_ref: Option<FeatureRef>,
    payload: GeoPayload,
    shape: RecordShape,
) -> MatchRecord {
    let payload = match (shape.payload, payload) {
        (PayloadMode::None, _) => None,
        (_, GeoPayload::RowRef) => Some(MatchPayload::RowRef),
        (mode, GeoPayload::RowWkb(wkb)) => Some(MatchPayload::RowWkb {
            byte_length: wkb.len(),
            wkb_base64: (mode == PayloadMode::Full).then(|| STANDARD.encode(wkb)),
        }),
        (mode, GeoPayload::FeatureJson(feature)) => Some(MatchPayload::FeatureJson {
            feature: (mode == PayloadMode::Full).then(|| public_feature_json(feature)),
        }),
    };
    let feature_ref = feature_ref.map(|mut feature| {
        // A representative part number is meaningless once split entries
        // collapse into one feature-level record.
        if matches!(shape.level, ResultLevel::Feature) {
            feature.part = None;
        }
        // Source feature ids live in payload bodies, so a body-decoding path
        // can produce one where the header path cannot. Emit it only when the
        // client asked for it, so a record describes the artifact rather than
        // the path that found it.
        if shape.identity == IdentityMode::Ref {
            feature.feature_id = None;
        }
        FeatureRefRecord::from(feature)
    });
    MatchRecord {
        entry_id,
        feature_ref,
        payload,
    }
}

fn match_payload_none(payload_mode: PayloadMode) -> Option<MatchPayload> {
    (payload_mode != PayloadMode::None).then_some(MatchPayload::None)
}

/// Parse six inward-pointing planes from 24 comma-separated numbers.
///
/// A plane is `a,b,c,d` with a point inside when `a*x + b*y + c*z + d >= 0`;
/// the planes need not be normalized, since only the sign is used. Order is
/// the frustum's own (left, right, bottom, top, near, far), which only matters
/// to a reader -- the test is against all six.
fn ensure_single_shape(given: [(&str, bool); 4]) -> Result<(), ServerError> {
    let named: Vec<&str> = given
        .into_iter()
        .filter_map(|(name, present)| present.then_some(name))
        .collect();
    if named.len() > 1 {
        return Err(ServerError::InvalidQuery(format!(
            "a search takes one query shape; got {}",
            named.join(" and ")
        )));
    }
    Ok(())
}

fn validate_frustum_planes(planes: [[f64; 4]; 6]) -> Result<Frustum3D, ServerError> {
    if let Some(bad) = planes.iter().flatten().find(|v| !v.is_finite()) {
        return Err(ServerError::InvalidFrustum(format!(
            "frustum value `{bad}` is not finite"
        )));
    }
    // A plane whose normal is zero tests nothing: `0*x + 0*y + 0*z + d` is a
    // constant, so the frustum silently becomes a half-open region instead of
    // failing. Cheaper to refuse than to explain.
    if let Some(index) = planes
        .iter()
        .position(|p| p[0] == 0.0 && p[1] == 0.0 && p[2] == 0.0)
    {
        return Err(ServerError::InvalidFrustum(format!(
            "frustum plane {index} has a zero normal, so it constrains nothing"
        )));
    }
    Ok(Frustum3D::from_planes(planes))
}

fn parse_frustum(raw: &str) -> Result<Frustum3D, ServerError> {
    let mut values = Vec::with_capacity(24);
    for part in raw.split(',') {
        let value = part.trim().parse::<f64>().map_err(|_| {
            ServerError::InvalidFrustum(format!("frustum value `{}` is not a number", part.trim()))
        })?;
        if !value.is_finite() {
            return Err(ServerError::InvalidFrustum(format!(
                "frustum value `{}` is not finite",
                part.trim()
            )));
        }
        values.push(value);
    }
    if values.len() != 24 {
        return Err(ServerError::InvalidFrustum(format!(
            "frustum must contain 24 numbers (six planes of a,b,c,d), got {}",
            values.len()
        )));
    }
    let mut planes = [[0.0f64; 4]; 6];
    for (plane, chunk) in planes.iter_mut().zip(values.as_chunks::<4>().0) {
        plane.copy_from_slice(chunk);
    }
    validate_frustum_planes(planes)
}

/// Parse GeoJSON MultiPolygon coordinates: `[[[[x, y], ...], ...], ...]`.
///
/// The same array the crate's own `GeoQuery2D` serializes, so a client that
/// already has a GeoJSON geometry sends its `coordinates` verbatim -- no new
/// wire format, and no new dependency to read one.
fn parse_polygon(raw: &str) -> Result<MultiPolygon<f64>, ServerError> {
    let rings: Vec<Vec<Vec<[f64; 2]>>> = serde_json::from_str(raw).map_err(|err| {
        ServerError::InvalidPolygon(format!(
            "polygon must be GeoJSON MultiPolygon coordinates [[[[x, y], ...]]]: {err}"
        ))
    })?;
    validate_polygon_rings(rings)
}

fn validate_polygon_rings(
    rings: Vec<Vec<Vec<[f64; 2]>>>,
) -> Result<MultiPolygon<f64>, ServerError> {
    if rings.is_empty() {
        return Err(ServerError::InvalidPolygon(
            "polygon must contain at least one polygon".to_string(),
        ));
    }
    for (index, polygon) in rings.iter().enumerate() {
        let exterior = polygon.first().ok_or_else(|| {
            ServerError::InvalidPolygon(format!("polygon {index} has no exterior ring"))
        })?;
        // Three distinct corners is the least that bounds any area; anything
        // smaller is a line or a point, which would match nothing while looking
        // like a region query that simply found nothing.
        if exterior.len() < 3 {
            return Err(ServerError::InvalidPolygon(format!(
                "polygon {index} has an exterior ring of {} points; at least 3 are needed to \
                 bound an area",
                exterior.len()
            )));
        }
        if polygon
            .iter()
            .flatten()
            .any(|[x, y]| !x.is_finite() || !y.is_finite())
        {
            return Err(ServerError::InvalidPolygon(format!(
                "polygon {index} has a non-finite coordinate"
            )));
        }
    }
    Ok(rings_to_multi_polygon(rings))
}

/// Rebuild a `MultiPolygon` from `[polygon][ring][x, y]` arrays.
fn rings_to_multi_polygon(polygons: Vec<Vec<Vec<[f64; 2]>>>) -> MultiPolygon<f64> {
    MultiPolygon::new(
        polygons
            .into_iter()
            .map(|rings| {
                let mut rings = rings.into_iter().map(|coords| {
                    LineString::new(coords.into_iter().map(|[x, y]| Coord { x, y }).collect())
                });
                let exterior = rings.next().unwrap_or_else(|| LineString::new(Vec::new()));
                Polygon::new(exterior, rings.collect())
            })
            .collect(),
    )
}

/// The inverse, for echoing the applied query back.
fn multi_polygon_rings(multi: &MultiPolygon<f64>) -> Vec<Vec<Vec<[f64; 2]>>> {
    multi
        .iter()
        .map(|polygon| {
            let ring = |line: &LineString<f64>| -> Vec<[f64; 2]> {
                line.coords().map(|c| [c.x, c.y]).collect()
            };
            let mut rings = vec![ring(polygon.exterior())];
            rings.extend(polygon.interiors().iter().map(ring));
            rings
        })
        .collect()
}

/// Parse `lon,lat,metres`.
///
/// The values are geographic: degrees on a sphere, metres on its surface. The
/// artifact's own coordinates are whatever its source used, so a projected
/// artifact will answer a radius query with nonsense rather than an error --
/// the same contract `gp2psindex query --radius` has, and the reason the
/// parameter is documented as lon/lat rather than as "a circle".
fn parse_radius(raw: &str) -> Result<QueryShape, ServerError> {
    let mut values = Vec::with_capacity(3);
    for part in raw.split(',') {
        let value = part.trim().parse::<f64>().map_err(|_| {
            ServerError::InvalidRadius(format!("radius value `{}` is not a number", part.trim()))
        })?;
        if !value.is_finite() {
            return Err(ServerError::InvalidRadius(format!(
                "radius value `{}` is not finite",
                part.trim()
            )));
        }
        values.push(value);
    }
    if values.len() != 3 {
        return Err(ServerError::InvalidRadius(
            "radius must be lon,lat,metres".to_string(),
        ));
    }
    validate_radius(values[0], values[1], values[2])
}

fn validate_radius(lon: f64, lat: f64, metres: f64) -> Result<QueryShape, ServerError> {
    if !lon.is_finite() || !lat.is_finite() || !metres.is_finite() {
        return Err(ServerError::InvalidRadius(
            "radius values must be finite numbers".to_string(),
        ));
    }
    if !(-180.0..=180.0).contains(&lon) || !(-90.0..=90.0).contains(&lat) {
        return Err(ServerError::InvalidRadius(
            "radius centre must be lon in [-180, 180] and lat in [-90, 90] degrees".to_string(),
        ));
    }
    if metres <= 0.0 {
        return Err(ServerError::InvalidRadius(
            "radius metres must be greater than zero".to_string(),
        ));
    }
    Ok(QueryShape::Radius { lon, lat, metres })
}

fn parse_bbox(raw: Option<&str>) -> Result<Vec<f64>, ServerError> {
    let raw = raw.ok_or_else(|| ServerError::InvalidBbox("bbox is required".to_string()))?;
    let mut values = Vec::new();
    for part in raw.split(',') {
        let value = part.trim().parse::<f64>().map_err(|_| {
            ServerError::InvalidBbox(format!("bbox value `{}` is not a number", part.trim()))
        })?;
        if !value.is_finite() {
            return Err(ServerError::InvalidBbox(format!(
                "bbox value `{}` is not finite",
                part.trim()
            )));
        }
        values.push(value);
    }
    validate_bbox(values)
}

fn validate_bbox(values: Vec<f64>) -> Result<Vec<f64>, ServerError> {
    if let Some(bad) = values.iter().find(|v| !v.is_finite()) {
        return Err(ServerError::InvalidBbox(format!(
            "bbox value `{bad}` is not finite"
        )));
    }
    if !matches!(values.len(), 4 | 6) {
        return Err(ServerError::InvalidBbox(
            "bbox must contain either 4 numbers (2D) or 6 numbers (3D)".to_string(),
        ));
    }
    if values.len() == 4 && (values[0] > values[2] || values[1] > values[3]) {
        return Err(ServerError::InvalidBbox(
            "2D bbox minimums must be <= maximums".to_string(),
        ));
    }
    if values.len() == 6
        && (values[0] > values[3] || values[1] > values[4] || values[2] > values[5])
    {
        return Err(ServerError::InvalidBbox(
            "3D bbox minimums must be <= maximums".to_string(),
        ));
    }
    Ok(values)
}

fn validate_limit(limit: usize) -> Result<usize, ServerError> {
    if limit == 0 || limit > MAX_LIMIT {
        return Err(ServerError::InvalidLimit(format!(
            "limit must be between 1 and {MAX_LIMIT}"
        )));
    }
    Ok(limit)
}

fn limit_offset(limit: Option<&str>, offset: Option<&str>) -> Result<(usize, usize), ServerError> {
    let limit = match limit {
        Some(raw) => validate_limit(
            raw.parse::<usize>()
                .map_err(|_| ServerError::InvalidLimit("limit must be an integer".to_string()))?,
        )?,
        None => DEFAULT_LIMIT,
    };
    let offset = match offset {
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| ServerError::InvalidOffset("offset must be an integer".to_string()))?,
        None => 0,
    };
    Ok((limit, offset))
}

fn parse_predicate(raw: Option<&str>) -> Result<QueryPredicate, ServerError> {
    match raw {
        None | Some("") | Some("bbox") => Ok(QueryPredicate::Bbox),
        Some("intersects") => Ok(QueryPredicate::Intersects),
        Some(_) => Err(ServerError::InvalidPredicate(
            "predicate must be bbox or intersects".to_string(),
        )),
    }
}

fn parse_level(raw: Option<&str>) -> Result<Option<ResultLevel>, ServerError> {
    match raw {
        None | Some("") => Ok(None),
        Some("feature") => Ok(Some(ResultLevel::Feature)),
        Some("entry") => Ok(Some(ResultLevel::Entry)),
        Some(_) => Err(ServerError::InvalidLevel(
            "level must be feature or entry".to_string(),
        )),
    }
}

fn parse_nonplanar(raw: Option<&str>) -> Result<NonPlanarMode, ServerError> {
    match raw {
        None | Some("") | Some("reject") => Ok(NonPlanarMode::Reject),
        Some("treat_as_planar") => Ok(NonPlanarMode::TreatAsPlanar),
        Some(_) => Err(ServerError::InvalidQuery(
            "nonplanar must be reject or treat_as_planar".to_string(),
        )),
    }
}

fn parse_count_mode(raw: Option<&str>) -> Result<CountMode, ServerError> {
    match raw {
        None | Some("") | Some("records") => Ok(CountMode::Records),
        Some("only") => Ok(CountMode::Only),
        Some("estimate") => Ok(CountMode::Estimate),
        Some(_) => Err(ServerError::InvalidCount(
            "count must be records, only or estimate".to_string(),
        )),
    }
}

fn parse_payload_mode(raw: Option<&str>) -> Result<PayloadMode, ServerError> {
    match raw {
        None | Some("") | Some("summary") => Ok(PayloadMode::Summary),
        Some("none") => Ok(PayloadMode::None),
        Some("full") => Ok(PayloadMode::Full),
        Some(_) => Err(ServerError::InvalidPayload(
            "payload must be none, summary, or full".to_string(),
        )),
    }
}

fn parse_identity_mode(raw: Option<&str>) -> Result<IdentityMode, ServerError> {
    match raw {
        None | Some("") | Some("ref") => Ok(IdentityMode::Ref),
        Some("full") => Ok(IdentityMode::Full),
        Some(_) => Err(ServerError::InvalidIdentity(
            "identity must be ref or full".to_string(),
        )),
    }
}

fn is_3d(dims: CoordinateDims) -> bool {
    matches!(dims, CoordinateDims::Xyz | CoordinateDims::Xyzm)
}

fn paginate<T: Clone>(records: &[T], offset: usize, limit: usize) -> Vec<T> {
    if offset >= records.len() {
        return Vec::new();
    }
    let end = records.len().min(offset.saturating_add(limit));
    records[offset..end].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bbox_rejects_wrong_arity() {
        assert!(parse_bbox(Some("1,2,3")).is_err());
    }

    #[test]
    fn parse_bbox_rejects_inverted_ranges() {
        assert!(parse_bbox(Some("10,0,0,2")).is_err());
        assert!(parse_bbox(Some("0,0,5,1,1,4")).is_err());
    }

    #[test]
    fn limit_defaults_and_caps() {
        assert_eq!(limit_offset(None, None).unwrap(), (DEFAULT_LIMIT, 0));
        assert!(limit_offset(Some("0"), None).is_err());
        assert!(limit_offset(Some(&(MAX_LIMIT + 1).to_string()), None).is_err());
    }

    #[test]
    fn payload_mode_defaults_to_summary() {
        assert_eq!(parse_payload_mode(None).unwrap(), PayloadMode::Summary);
        assert_eq!(parse_payload_mode(Some("none")).unwrap(), PayloadMode::None);
        assert!(parse_payload_mode(Some("yes")).is_err());
    }

    #[test]
    fn identity_defaults_to_ref() {
        assert_eq!(parse_identity_mode(None).unwrap(), IdentityMode::Ref);
        assert_eq!(
            parse_identity_mode(Some("full")).unwrap(),
            IdentityMode::Full
        );
        assert!(parse_identity_mode(Some("id")).is_err());
    }

    #[test]
    fn predicate_defaults_to_bbox() {
        assert_eq!(parse_predicate(None).unwrap(), QueryPredicate::Bbox);
        assert_eq!(
            parse_predicate(Some("intersects")).unwrap(),
            QueryPredicate::Intersects
        );
        assert!(parse_predicate(Some("exact")).is_err());
    }

    #[test]
    fn capabilities_treats_xyzm_as_3d() {
        let caps = capabilities_for(
            CoordinateDims::Xyzm,
            &PayloadPlan::RowRef,
            false,
            false,
            false,
        );
        assert_eq!(
            caps.query_shapes,
            vec![QueryShapeKind::Bbox, QueryShapeKind::Frustum]
        );
        assert_eq!(caps.nearest_metrics, vec![NearestMetric::Planar]);

        let caps_2d = capabilities_for(
            CoordinateDims::Xym,
            &PayloadPlan::RowWkb,
            true,
            false,
            false,
        );
        assert_eq!(
            caps_2d.query_shapes,
            vec![
                QueryShapeKind::Bbox,
                QueryShapeKind::Polygon,
                QueryShapeKind::Radius,
            ]
        );
        assert_eq!(
            caps_2d.nearest_metrics,
            vec![NearestMetric::Planar, NearestMetric::Spherical]
        );
    }

    #[test]
    fn level_is_optional_until_resolved() {
        assert_eq!(parse_level(None).unwrap(), None);
        assert_eq!(
            parse_level(Some("entry")).unwrap(),
            Some(ResultLevel::Entry)
        );
        assert!(parse_level(Some("item")).is_err());
    }
}
