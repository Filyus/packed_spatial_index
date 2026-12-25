use std::{fs, path::Path};

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use packed_spatial_index_geo::{
    AntimeridianPolicy, ConvertRequest, EnvelopePolicy, PayloadPlan, PropertyProjection,
    open_geojson_slice,
};
use packed_spatial_index_server::{Catalog, ServerState, router};
use serde_json::{Value, json};
use tempfile::tempdir;
use tower::ServiceExt;

fn sample_geojson() -> &'static [u8] {
    br#"{
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "west",
                "geometry": {"type": "Point", "coordinates": [-5.0, 1.0]},
                "properties": {"name": "west"}
            },
            {
                "type": "Feature",
                "id": "east",
                "geometry": {"type": "Point", "coordinates": [25.0, 3.0]},
                "properties": {"name": "east"}
            }
        ]
    }"#
}

/// The same places without ids — what every Parquet and FlatGeobuf source
/// looks like, since neither scan ever assigns one.
fn anonymous_geojson() -> &'static [u8] {
    br#"{
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [-5.0, 1.0]},
                "properties": {"name": "west"}
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [25.0, 3.0]},
                "properties": {"name": "east"}
            }
        ]
    }"#
}

fn antimeridian_geojson() -> &'static [u8] {
    br#"{
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "crossing",
                "geometry": {"type": "LineString", "coordinates": [[170.0, 0.0], [-170.0, 1.0]]},
                "properties": {"name": "crossing"}
            }
        ]
    }"#
}

fn elevations_geojson() -> &'static [u8] {
    br#"{
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "low",
                "geometry": {"type": "Point", "coordinates": [1.0, 1.0, 10.0]},
                "properties": {"name": "low"}
            },
            {
                "type": "Feature",
                "id": "high",
                "geometry": {"type": "Point", "coordinates": [2.0, 2.0, 90.0]},
                "properties": {"name": "high"}
            }
        ]
    }"#
}

/// A 5x5x5 grid of 3D points at x,y,z in {0, 10, 20, 30, 40}.
///
/// `elevations_geojson` has two features, which cannot show a frustum being
/// more selective than the box around it -- and that selectivity is the whole
/// reason to send a frustum over the wire instead of its corner bbox.
fn grid_3d_geojson() -> String {
    let mut features = Vec::new();
    for x in 0..5 {
        for y in 0..5 {
            for z in 0..5 {
                let (fx, fy, fz) = (x as f64 * 10.0, y as f64 * 10.0, z as f64 * 10.0);
                features.push(format!(
                    r#"{{"type":"Feature","id":"p{x}{y}{z}","geometry":{{"type":"Point","coordinates":[{fx},{fy},{fz}]}},"properties":{{}}}}"#
                ));
            }
        }
    }
    format!(
        r#"{{"type":"FeatureCollection","features":[{}]}}"#,
        features.join(",")
    )
}

/// Six inward-pointing planes describing an axis-aligned box.
///
/// A frustum this shape must answer exactly like the same box sent as `bbox`,
/// which is the cleanest correctness check the wire format has.
fn box_planes(min: [f64; 3], max: [f64; 3]) -> String {
    let planes = [
        [1.0, 0.0, 0.0, -min[0]],
        [-1.0, 0.0, 0.0, max[0]],
        [0.0, 1.0, 0.0, -min[1]],
        [0.0, -1.0, 0.0, max[1]],
        [0.0, 0.0, 1.0, -min[2]],
        [0.0, 0.0, -1.0, max[2]],
    ];
    planes
        .iter()
        .flat_map(|p| p.iter())
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn write_artifact_with_request(path: &Path, req: ConvertRequest, doc: &[u8]) {
    let mut source = open_geojson_slice(doc).unwrap();
    let bytes = source.convert(req).unwrap();
    fs::write(path, bytes).unwrap();
}

fn state_with_payload(payload: PayloadPlan) -> ServerState {
    state_with_geojson(payload, sample_geojson())
}

fn state_with_geojson(payload: PayloadPlan, doc: &[u8]) -> ServerState {
    state_with_geojson_request(
        ConvertRequest {
            payload,
            ..ConvertRequest::default()
        },
        doc,
    )
}

fn state_with_geojson_request(req: ConvertRequest, doc: &[u8]) -> ServerState {
    let dir = tempdir().unwrap().keep();
    let data_dir = dir.join("data");
    fs::create_dir(&data_dir).unwrap();
    let artifact = data_dir.join("places.psindex");
    write_artifact_with_request(&artifact, req, doc);
    let catalog_text = r#"
        [[collections]]
        id = "places"
        title = "Places"
        description = "Local places index"
        artifact = "data/places.psindex"
    "#;
    let catalog = Catalog::from_toml_str(catalog_text, &dir).unwrap();
    ServerState::from_catalog(catalog).unwrap()
}

fn state_with_catalog(payload: PayloadPlan, catalog_text: &str) -> ServerState {
    let dir = tempdir().unwrap().keep();
    let data_dir = dir.join("data");
    fs::create_dir(&data_dir).unwrap();
    let artifact = data_dir.join("places.psindex");
    write_artifact_with_request(
        &artifact,
        ConvertRequest {
            payload,
            ..ConvertRequest::default()
        },
        sample_geojson(),
    );
    let catalog = Catalog::from_toml_str(catalog_text, &dir).unwrap();
    ServerState::from_catalog(catalog).unwrap()
}

async fn get_json(app: axum::Router, uri: &str) -> (StatusCode, Value) {
    let response = app
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json = serde_json::from_slice(&bytes).unwrap();
    (status, json)
}

/// POST a JSON body and read the JSON answer.
async fn post_json(app: axum::Router, uri: &str, body: Value) -> (StatusCode, Value) {
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

async fn request_json(
    app: axum::Router,
    method: &str,
    uri: &str,
) -> (StatusCode, Option<String>, Value) {
    let response = app
        .oneshot(
            Request::builder()
                .method(method)
                .uri(uri)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let allow = response
        .headers()
        .get("allow")
        .map(|value| value.to_str().unwrap().to_owned());
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, allow, serde_json::from_slice(&bytes).unwrap())
}

fn assert_contract(actual: &Value, expected: Value) {
    assert_eq!(
        actual,
        &expected,
        "actual:\n{}\n\nexpected:\n{}",
        serde_json::to_string_pretty(actual).unwrap(),
        serde_json::to_string_pretty(&expected).unwrap()
    );
}

#[tokio::test]
async fn contract_collections_summary_shape() {
    let app = router(state_with_payload(PayloadPlan::RowRef));
    let (status, json) = get_json(app, "/collections").await;
    assert_eq!(status, StatusCode::OK);
    assert_contract(
        &json,
        json!([
            {
                "id": "places",
                "title": "Places",
                "description": "Local places index",
                "featureCount": 2,
                "entryCount": 2,
                "dims": "xy",
                "storagePrecision": "f64",
                "payloadKind": "row_ref",
                "capabilities": {
                    "items": false,
                    "predicates": ["bbox"],
                    "levels": ["feature", "entry"],
                    "payloadModes": ["none", "summary", "full"],
                    "identityModes": ["ref"],
                    "countModes": ["records", "only", "estimate"],
                    "queryShapes": ["bbox", "polygon"],
                    "nearestMetrics": ["planar", "spherical"]
                }
            }
        ]),
    );
}

#[tokio::test]
async fn contract_search_summary_shape() {
    let app = router(state_with_payload(PayloadPlan::RowRef));
    let (status, json) = get_json(app, "/collections/places/search?bbox=-10,0,0,2").await;
    assert_eq!(status, StatusCode::OK);
    assert_contract(
        &json,
        json!({
            "collectionId": "places",
            "query": {
                "bbox": [-10.0, 0.0, 0.0, 2.0],
                "predicate": "bbox",
                "level": "feature",
                "payload": "summary",
                "identity": "ref",
                "count": "records",
                "limit": 100,
                "offset": 0
            },
            "payloadKind": "row_ref",
            "numberMatched": 1,
            "numberReturned": 1,
            "matches": [
                {
                    "entryId": 0,
                    "featureRef": {
                        "rowNumber": 0
                    },
                    "payload": {"kind": "row_ref"}
                }
            ]
        }),
    );
}

#[tokio::test]
async fn contract_search_feature_json_full_shape() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (status, json) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,0,2&payload=full",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_contract(
        &json,
        json!({
            "collectionId": "places",
            "query": {
                "bbox": [-10.0, 0.0, 0.0, 2.0],
                "predicate": "bbox",
                "level": "feature",
                "payload": "full",
                // `payload=full` reads the body, which is where the id is, so
                // withholding it from `featureRef` would hide nothing.
                "identity": "full",
                "count": "records",
                "limit": 100,
                "offset": 0
            },
            "payloadKind": "feature_json",
            "numberMatched": 1,
            "numberReturned": 1,
            "matches": [
                {
                    "entryId": 0,
                    "featureRef": {
                        "rowNumber": 0,
                        "featureId": "west"
                    },
                    "payload": {
                        "kind": "feature_json",
                        "feature": {
                            "type": "Feature",
                            "id": "west",
                            "geometry": {
                                "type": "Point",
                                "coordinates": [-5.0, 1.0]
                            },
                            "properties": {"name": "west"}
                        }
                    }
                }
            ]
        }),
    );
}

#[tokio::test]
async fn contract_search_feature_json_summary_shape() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (status, json) = get_json(app, "/collections/places/search?bbox=-10,0,0,2").await;
    assert_eq!(status, StatusCode::OK);
    assert_contract(
        &json,
        json!({
            "collectionId": "places",
            "query": {
                "bbox": [-10.0, 0.0, 0.0, 2.0],
                "predicate": "bbox",
                "level": "feature",
                "payload": "summary",
                "identity": "ref",
                "count": "records",
                "limit": 100,
                "offset": 0
            },
            "payloadKind": "feature_json",
            "numberMatched": 1,
            "numberReturned": 1,
            "matches": [
                {
                    "entryId": 0,
                    "featureRef": {
                        "rowNumber": 0
                    },
                    "payload": {"kind": "feature_json"}
                }
            ]
        }),
    );
}

/// A match record describes the artifact, not the code path that found it, so
/// swapping the predicate must not change its shape.
#[tokio::test]
async fn search_records_do_not_depend_on_the_predicate() {
    for payload in [
        PayloadPlan::RowWkb,
        PayloadPlan::FeatureJson {
            properties: PropertyProjection::AllNonGeometry,
        },
    ] {
        let app = router(state_with_payload(payload));
        let (bbox_status, bbox) =
            get_json(app.clone(), "/collections/places/search?bbox=-10,0,0,2").await;
        let (exact_status, exact) = get_json(
            app,
            "/collections/places/search?bbox=-10,0,0,2&predicate=intersects",
        )
        .await;
        assert_eq!(bbox_status, StatusCode::OK);
        assert_eq!(exact_status, StatusCode::OK);
        assert_contract(&exact["matches"], bbox["matches"].clone());
    }
}

#[tokio::test]
async fn identity_full_adds_the_source_feature_id() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-10,0,0,2&identity=full",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["query"]["identity"], "full");
    assert_eq!(json["matches"][0]["featureRef"]["featureId"], "west");
    // Identity does not work the other way round: asking for an id does not
    // smuggle the payload body into the response.
    assert_eq!(json["matches"][0]["payload"]["kind"], "feature_json");
    assert!(json["matches"][0]["payload"].get("feature").is_none());

    // The default stays cheap.
    let (_, json) = get_json(app, "/collections/places/search?bbox=-10,0,0,2").await;
    assert_eq!(json["query"]["identity"], "ref");
    assert!(json["matches"][0]["featureRef"].get("featureId").is_none());
}

/// The returned GeoJSON feature carries its own `id`, so `payload=full` puts
/// the source id in the response whatever `identity` says. Withholding it from
/// `featureRef` there would hide nothing while costing a second parameter, so
/// the mode resolves up — and the echo says so.
#[tokio::test]
async fn payload_full_resolves_identity_up_because_it_reads_the_body_anyway() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (status, json) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,0,2&payload=full&identity=ref",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["query"]["identity"], "full");
    assert_eq!(json["matches"][0]["featureRef"]["featureId"], "west");
    // The same id, in the place a GeoJSON reader looks for it.
    assert_eq!(json["matches"][0]["payload"]["feature"]["id"], "west");
}

/// `identity=full` is accepted everywhere so a client need not vary its request
/// per collection, but a collection with no source id to give must not sell
/// one: `full` there would buy a page of body reads for a byte-identical
/// answer. It resolves down to `ref`, and the echo reports what applied.
#[tokio::test]
async fn identity_full_resolves_down_where_no_id_is_stored() {
    let plans = [
        // No room for an id: the fixed-width record has no such field.
        (PayloadPlan::RowRef, sample_geojson()),
        (PayloadPlan::RowWkb, sample_geojson()),
        (PayloadPlan::None, sample_geojson()),
        // Room for one, but the source supplied none. This is every artifact
        // built from Parquet or FlatGeobuf, whose scans never assign an id.
        (
            PayloadPlan::FeatureJson {
                properties: PropertyProjection::AllNonGeometry,
            },
            anonymous_geojson(),
        ),
    ];
    for (payload, doc) in plans {
        let app = router(state_with_geojson(payload.clone(), doc));

        let (status, listed) = get_json(app.clone(), "/collections").await;
        assert_eq!(status, StatusCode::OK);
        assert_contract(&listed[0]["capabilities"]["identityModes"], json!(["ref"]));

        let (status, plain) =
            get_json(app.clone(), "/collections/places/search?bbox=-10,0,30,5").await;
        assert_eq!(status, StatusCode::OK);
        let (status, asked) = get_json(
            app,
            "/collections/places/search?bbox=-10,0,30,5&identity=full",
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        // Accepted, but reported as the mode that actually applied...
        assert_eq!(asked["query"]["identity"], "ref", "{payload:?}");
        // ...and the records are the ones the cheap path already produced.
        assert_contract(&asked["matches"], plain["matches"].clone());
    }
}

#[tokio::test]
async fn identity_full_resolves_ids_for_the_requested_page() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (status, json) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,30,5&identity=full&limit=1&offset=1",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["numberMatched"], 2);
    assert_eq!(json["numberReturned"], 1);
    assert_eq!(json["matches"][0]["featureRef"]["featureId"], "east");
}

#[tokio::test]
async fn identity_full_records_do_not_depend_on_the_predicate() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (_, bbox) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-10,0,0,2&identity=full",
    )
    .await;
    let (_, exact) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,0,2&identity=full&predicate=intersects",
    )
    .await;
    assert_contract(&exact["matches"], bbox["matches"].clone());
}

#[tokio::test]
async fn contract_items_feature_collection_shape() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (status, json) = get_json(app, "/collections/places/items?bbox=-10,0,0,2").await;
    assert_eq!(status, StatusCode::OK);
    assert_contract(
        &json,
        json!({
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": "west",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [-5.0, 1.0]
                    },
                    "properties": {"name": "west"}
                }
            ],
            "numberMatched": 1,
            "numberReturned": 1,
            "query": {
                "bbox": [-10.0, 0.0, 0.0, 2.0],
                "predicate": "bbox",
                "limit": 100,
                "offset": 0
            }
        }),
    );
}

#[tokio::test]
async fn contract_error_shape() {
    let app = router(state_with_payload(PayloadPlan::RowRef));
    let (status, json) =
        get_json(app, "/collections/places/search?bbox=-10,0,0,2&payload=yes").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_contract(
        &json,
        json!({
            "error": {
                "code": "invalid_payload",
                "message": "invalid payload mode: payload must be none, summary, or full"
            }
        }),
    );
}

/// Paging happens inside the artifact when entries never duplicate a source
/// row, and in the server when feature-level grouping has to run first. Both
/// must produce the same page and the same `numberMatched`.
#[tokio::test]
async fn paged_and_grouped_searches_agree() {
    let split = state_with_geojson_request(
        ConvertRequest {
            envelope: EnvelopePolicy::Geographic {
                antimeridian: AntimeridianPolicy::Split,
            },
            payload: PayloadPlan::RowWkb,
            ..ConvertRequest::default()
        },
        antimeridian_geojson(),
    );
    let plain = state_with_payload(PayloadPlan::RowWkb);

    for (state, expected_matched) in [(split, 1), (plain, 2)] {
        let app = router(state);
        let bbox = "bbox=-180,-90,180,90";
        let (status, whole) =
            get_json(app.clone(), &format!("/collections/places/search?{bbox}")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(whole["numberMatched"], expected_matched);

        for offset in 0..=expected_matched {
            let (status, page) = get_json(
                app.clone(),
                &format!("/collections/places/search?{bbox}&limit=1&offset={offset}"),
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(page["numberMatched"], expected_matched);
            assert_contract(
                &page["matches"],
                json!(
                    whole["matches"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .skip(offset)
                        .take(1)
                        .cloned()
                        .collect::<Vec<_>>()
                ),
            );
        }
    }
}

/// `count=only` must return the number a full search would have reported —
/// that is the whole contract, and the cheap path is only worth having if it
/// cannot disagree with the expensive one.
#[tokio::test]
async fn count_only_agrees_with_a_full_search() {
    let app = router(state_with_payload(PayloadPlan::RowRef));
    for bbox in ["-10,0,0,2", "-180,-90,180,90", "100,100,101,101"] {
        let (status, full) = get_json(
            app.clone(),
            &format!("/collections/places/search?bbox={bbox}"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, counted) = get_json(
            app.clone(),
            &format!("/collections/places/search?bbox={bbox}&count=only"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        assert_eq!(
            counted["numberMatched"], full["numberMatched"],
            "bbox {bbox}"
        );
        // The point of the mode: nothing is materialized.
        assert_eq!(counted["numberReturned"], 0);
        assert_contract(&counted["matches"], json!([]));
        assert_eq!(counted["query"]["count"], "only");
    }
}

/// A 3D collection counts through the same path with a six-number bbox.
#[tokio::test]
async fn count_only_serves_three_dimensional_collections() {
    let app = router(state_with_geojson_request(
        ConvertRequest {
            payload: PayloadPlan::RowWkb,
            ..ConvertRequest::default()
        },
        elevations_geojson(),
    ));
    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=0,0,0,3,3,50&count=only",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["numberMatched"], 1);
    assert_eq!(json["numberReturned"], 0);

    // Still a 3D collection: a four-number bbox is refused before counting.
    let (status, json) = get_json(app, "/collections/places/search?bbox=0,0,3,3&count=only").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_bbox");
}

/// The two cases where the index's own count is not the number asked for are
/// refused rather than answered approximately.
#[tokio::test]
async fn count_only_refuses_what_it_cannot_answer_from_the_index() {
    // Exact filtering narrows the match set after the index answers.
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (status, json) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,0,2&predicate=intersects&count=only",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_query");

    // A split feature is several entries, so an entry count is not a feature
    // count. Entry level still counts; feature level is refused, and the
    // capabilities say so before the request is made.
    let split = router(state_with_geojson_request(
        ConvertRequest {
            envelope: EnvelopePolicy::Geographic {
                antimeridian: AntimeridianPolicy::Split,
            },
            payload: PayloadPlan::RowWkb,
            ..ConvertRequest::default()
        },
        antimeridian_geojson(),
    ));
    let (status, json) = get_json(split.clone(), "/collections/places").await;
    assert_eq!(status, StatusCode::OK);
    assert_contract(&json["capabilities"]["countModes"], json!(["records"]));

    let bbox = "bbox=-180,-90,180,90";
    let (status, json) = get_json(
        split.clone(),
        &format!("/collections/places/search?{bbox}&count=only"),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_query");

    let (status, counted) = get_json(
        split.clone(),
        &format!("/collections/places/search?{bbox}&level=entry&count=only"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, full) = get_json(
        split,
        &format!("/collections/places/search?{bbox}&level=entry"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(counted["numberMatched"], full["numberMatched"]);
    // Two index entries for one source feature is exactly the case the
    // feature-level refusal exists for.
    assert_eq!(counted["numberMatched"], 2);
}

/// `count` is a /search knob, like payload, level and identity.
#[tokio::test]
async fn count_is_rejected_on_items() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (status, json) = get_json(
        app.clone(),
        "/collections/places/items?bbox=-10,0,0,2&count=only",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_query");

    // An unknown value is a malformed request, named like its siblings
    // (`invalid_level`, `invalid_payload`) rather than a shape this collection
    // cannot serve -- that distinction is what the 422s above are for.
    let (status, json) = get_json(app, "/collections/places/search?bbox=-10,0,0,2&count=all").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_count");
}

/// The sample places are ~3300 km apart (lon -5 and lon 25 near the equator),
/// so a radius can tell them apart without the test depending on a precise
/// geodesic.
#[tokio::test]
async fn a_radius_query_selects_by_distance() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));

    // The sample source declares planar edges, as GeoJSON without an `edges`
    // member does -- which is most real data -- so a spherical radius has to be
    // opted in. The refusal without it is asserted below.
    let near_west = "radius=-5,1,100000&nonplanar=treat_as_planar";
    let both = "radius=-5,1,5000000&nonplanar=treat_as_planar";
    let nowhere = "radius=100,50,1000&nonplanar=treat_as_planar";

    let (status, json) = get_json(
        app.clone(),
        &format!("/collections/places/search?{near_west}"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["numberMatched"], 1);
    assert_eq!(json["matches"][0]["featureRef"]["rowNumber"], 0);
    // The echoed query names the shape that applied, and only that one.
    assert_contract(&json["query"]["radius"], json!([-5.0, 1.0, 100_000.0]));
    assert!(json["query"]["bbox"].is_null());

    let (status, json) = get_json(app.clone(), &format!("/collections/places/search?{both}")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["numberMatched"], 2);

    let (status, json) = get_json(
        app.clone(),
        &format!("/collections/places/search?{nowhere}"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["numberMatched"], 0);

    // It really narrows: a box covering both features keeps both, the small cap
    // around one of them keeps one.
    let (status, boxed) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-180,-90,180,90",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(boxed["numberMatched"], 2);

    // /items is the GeoJSON view of the same search, and a radius is exactly
    // the kind of query it should answer.
    let (status, json) = get_json(app, &format!("/collections/places/items?{near_west}")).await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["numberMatched"], 1);
    assert_eq!(json["features"][0]["properties"]["name"], "west");
}

/// A radius narrows its candidates against source geometry whatever the
/// predicate says, so the shapes that describe only index matches must refuse
/// it -- the rule `gp2psindex query` already enforces for `--count --radius`.
#[tokio::test]
async fn a_radius_query_is_always_exact() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?radius=-5,1,100000&count=only",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_query");

    // A spherical query against a column declaring planar edges is a different
    // question, so it is refused rather than quietly answered -- unless the
    // caller says to read the coordinates as planar.
    let (status, json) =
        get_json(app.clone(), "/collections/places/search?radius=-5,1,100000").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_query");
    assert!(
        json["error"]["message"]
            .as_str()
            .unwrap()
            .contains("spherical"),
        "{json}"
    );
    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?radius=-5,1,100000&nonplanar=treat_as_planar",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["query"]["nonplanar"], "treat_as_planar");

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?radius=-5,1,100000&nonplanar=maybe",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_query");

    // An artifact with no geometry to filter against cannot answer one at all,
    // and its capabilities say so rather than letting the request find out.
    let ref_only = router(state_with_payload(PayloadPlan::RowRef));
    let (status, json) = get_json(ref_only.clone(), "/collections/places").await;
    assert_eq!(status, StatusCode::OK);
    assert_contract(
        &json["capabilities"]["queryShapes"],
        json!(["bbox", "polygon"]),
    );
    let (status, json) = get_json(ref_only, "/collections/places/search?radius=-5,1,100000").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_predicate");

    let geometry = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (status, json) = get_json(geometry, "/collections/places").await;
    assert_eq!(status, StatusCode::OK);
    assert_contract(
        &json["capabilities"]["queryShapes"],
        json!(["bbox", "polygon", "radius"]),
    );
}

#[tokio::test]
async fn radius_queries_are_refused_where_they_cannot_apply() {
    // A spherical cap is a 2D query; a 3D artifact takes bbox or frustum.
    let three_d = router(grid_3d_state());
    let (status, json) = get_json(three_d, "/collections/places/search?radius=1,1,1000").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_query");

    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));

    // One shape per query.
    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-10,0,0,2&radius=-5,1,1000",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_query");

    for raw in [
        "1,2",         // wrong arity
        "1,2,3,4",     // wrong arity
        "x,1,1000",    // not a number
        "inf,1,1000",  // not finite
        "-200,1,1000", // lon out of range
        "1,100,1000",  // lat out of range
        "1,1,0",       // a zero radius selects nothing by construction
        "1,1,-5",      // negative
    ] {
        let (status, json) = get_json(
            app.clone(),
            &format!("/collections/places/search?radius={raw}"),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "raw {raw}: {json}");
        assert_eq!(json["error"]["code"], "invalid_radius", "raw {raw}");
    }
}

/// Two points around the origin, chosen so that a 100 km cap tells them apart
/// *and* its bounding box does not:
///
/// * `inside` at 0.5 deg east is ~55 km away -- inside the cap;
/// * `corner` at (0.7, 0.7) is ~110 km away -- outside the cap, but well
///   inside the +-0.9 deg box that covers it.
///
/// Without that second point a radius query passes while doing no distance
/// test at all, which is exactly what a probe showed.
fn cap_corner_geojson() -> &'static [u8] {
    br#"{
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "inside",
                "geometry": {"type": "Point", "coordinates": [0.5, 0.0]},
                "properties": {"name": "inside"}
            },
            {
                "type": "Feature",
                "id": "corner",
                "geometry": {"type": "Point", "coordinates": [0.7, 0.7]},
                "properties": {"name": "corner"}
            }
        ]
    }"#
}

/// A radius must reject what only its bounding box would accept.
#[tokio::test]
async fn a_radius_excludes_the_corners_of_its_own_bounding_box() {
    let app = router(state_with_geojson(
        PayloadPlan::FeatureJson {
            properties: PropertyProjection::AllNonGeometry,
        },
        cap_corner_geojson(),
    ));

    // The box that covers a 100 km cap at the equator keeps both points.
    let (status, boxed) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-0.9,-0.9,0.9,0.9",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(boxed["numberMatched"], 2);

    // The cap itself keeps only the point actually within 100 km.
    let (status, capped) = get_json(
        app,
        "/collections/places/search?radius=0,0,100000&nonplanar=treat_as_planar",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{capped}");
    assert_eq!(capped["numberMatched"], 1, "{capped}");
    assert_eq!(capped["matches"][0]["featureRef"]["rowNumber"], 0);
}

/// A 5x5 grid of points at x,y in {0, 10, 20, 30, 40}, so a polygon has
/// something to cut diagonally through.
fn grid_2d_geojson() -> String {
    let mut features = Vec::new();
    for x in 0..5 {
        for y in 0..5 {
            let (fx, fy) = (x as f64 * 10.0, y as f64 * 10.0);
            features.push(format!(
                r#"{{"type":"Feature","id":"p{x}{y}","geometry":{{"type":"Point","coordinates":[{fx},{fy}]}},"properties":{{}}}}"#
            ));
        }
    }
    format!(
        r#"{{"type":"FeatureCollection","features":[{}]}}"#,
        features.join(",")
    )
}

fn grid_2d_state() -> ServerState {
    state_with_geojson(
        PayloadPlan::FeatureJson {
            properties: PropertyProjection::AllNonGeometry,
        },
        grid_2d_geojson().as_bytes(),
    )
}

/// A polygon prunes the traversal by itself, so it must return less than the
/// box around it -- otherwise it is being answered by its own bounding box.
#[tokio::test]
async fn a_polygon_selects_less_than_its_bounding_box() {
    let app = router(grid_2d_state());

    // A triangle over the lower-left corner of the grid. Its bounding box is
    // the whole 0..40 square; the triangle keeps only the lower-left half.
    let triangle = "[[[[-1,-1],[41,-1],[-1,41],[-1,-1]]]]";
    let (status, by_polygon) = get_json(
        app.clone(),
        &format!("/collections/places/search?polygon={triangle}&limit=1000"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{by_polygon}");

    let (status, by_box) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-1,-1,41,41&limit=1000",
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let polygon_hits = by_polygon["numberMatched"].as_u64().unwrap();
    let box_hits = by_box["numberMatched"].as_u64().unwrap();
    assert_eq!(box_hits, 25, "the bounding box is the whole grid");
    // The diagonal x + y <= 40 keeps 15 of the 25 grid points.
    assert_eq!(polygon_hits, 15, "{by_polygon}");

    // The echoed query names the shape that applied, and only that one.
    assert!(by_polygon["query"]["bbox"].is_null());
    assert_eq!(
        by_polygon["query"]["polygon"][0][0]
            .as_array()
            .unwrap()
            .len(),
        4
    );

    // The GeoJSON view answers the same shape -- the README says `/items` takes
    // a polygon, so something has to hold it to that.
    let (status, items) = get_json(
        app.clone(),
        &format!("/collections/places/items?polygon={triangle}&limit=1000"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{items}");
    assert_eq!(items["numberMatched"], polygon_hits);

    // Counting takes the same traversal -- no payload is read for either.
    let (status, counted) = get_json(
        app,
        &format!("/collections/places/search?polygon={triangle}&count=only"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{counted}");
    assert_eq!(counted["numberMatched"], polygon_hits);
    assert_eq!(counted["numberReturned"], 0);
}

/// A polygon needs no payload: it drives the index traversal rather than
/// filtering fetched geometry, so even a payload-less artifact answers one.
#[tokio::test]
async fn a_polygon_needs_no_payload() {
    let app = router(state_with_payload(PayloadPlan::None));
    let (status, json) = get_json(app.clone(), "/collections/places").await;
    assert_eq!(status, StatusCode::OK);
    assert_contract(
        &json["capabilities"]["queryShapes"],
        json!(["bbox", "polygon"]),
    );

    let square = "[[[[-10,-10],[30,-10],[30,10],[-10,10],[-10,-10]]]]";
    let (status, json) = get_json(
        app,
        &format!("/collections/places/search?polygon={square}&level=entry"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert!(json["numberMatched"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn malformed_polygons_are_rejected() {
    let app = router(grid_2d_state());
    for raw in [
        "notjson",
        "[]",                               // no polygons
        "[[]]",                             // no exterior ring
        "[[[[0,0],[1,1]]]]",                // a line, not an area
        "[[[[0,0],[1,0],[1,1],[null,0]]]]", // not a number
    ] {
        let (status, json) = get_json(
            app.clone(),
            &format!("/collections/places/search?polygon={raw}"),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "raw {raw}: {json}");
        assert_eq!(json["error"]["code"], "invalid_polygon", "raw {raw}");
    }

    // A polygon is 2D; a 3D artifact takes bbox or frustum.
    let three_d = router(grid_3d_state());
    let (status, json) = get_json(
        three_d,
        "/collections/places/search?polygon=[[[[0,0],[1,0],[1,1],[0,0]]]]",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_query");
}

/// The same search, sent as a body. A polygon of any size fits here, and the
/// answer has to be the one the query string gives for the same request --
/// otherwise there are two implementations of what a search means.
#[tokio::test]
async fn a_posted_search_answers_exactly_like_the_query_string() {
    let app = router(grid_2d_state());
    let triangle = "[[[[-1,-1],[41,-1],[-1,41],[-1,-1]]]]";

    let (status, by_get) = get_json(
        app.clone(),
        &format!("/collections/places/search?polygon={triangle}&limit=3&offset=1&level=entry"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, by_post) = post_json(
        app.clone(),
        "/collections/places/search",
        json!({
            "polygon": [[[[-1,-1],[41,-1],[-1,41],[-1,-1]]]],
            "limit": 3,
            "offset": 1,
            "level": "entry"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{by_post}");
    assert_contract(&by_post, by_get.clone());

    // Every shape travels either way.
    let (status, by_post_bbox) = post_json(
        app.clone(),
        "/collections/places/search",
        json!({"bbox": [-1, -1, 41, 41], "level": "entry"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(by_post_bbox["numberMatched"], 25);
}

#[tokio::test]
async fn a_posted_search_refuses_a_split_request() {
    let app = router(grid_2d_state());

    // The body is the whole request: no merge rules, so no question about
    // which side wins per parameter.
    let (status, json) = post_json(
        app.clone(),
        "/collections/places/search?limit=2",
        json!({"bbox": [-1, -1, 41, 41]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_query");

    // A misspelled field fails loudly, as a misspelled parameter does.
    let (status, json) = post_json(
        app.clone(),
        "/collections/places/search",
        json!({"bbox": [-1, -1, 41, 41], "limitt": 2}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_query");

    // And so does a body that is not a search at all.
    let (status, json) = post_json(app, "/collections/places/search", json!([1, 2, 3])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_query");
}

fn grid_3d_state() -> ServerState {
    state_with_geojson_request(
        ConvertRequest {
            payload: PayloadPlan::RowWkb,
            ..ConvertRequest::default()
        },
        grid_3d_geojson().as_bytes(),
    )
}

/// A frustum whose six planes describe an axis-aligned box must answer exactly
/// like that box sent as `bbox`. Anything else means the planes are being read
/// with the wrong sign, order, or arity.
#[tokio::test]
async fn an_axis_aligned_frustum_answers_like_the_same_box() {
    let app = router(grid_3d_state());
    for (min, max) in [
        ([-1.0, -1.0, -1.0], [41.0, 41.0, 41.0]),
        ([-1.0, -1.0, -1.0], [11.0, 11.0, 11.0]),
        ([9.0, 9.0, 9.0], [21.0, 21.0, 21.0]),
        ([100.0, 100.0, 100.0], [200.0, 200.0, 200.0]),
    ] {
        let bbox = format!(
            "bbox={},{},{},{},{},{}",
            min[0], min[1], min[2], max[0], max[1], max[2]
        );
        let frustum = format!("frustum={}", box_planes(min, max));
        let (status, by_box) = get_json(
            app.clone(),
            &format!("/collections/places/search?{bbox}&limit=1000"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let (status, by_frustum) = get_json(
            app.clone(),
            &format!("/collections/places/search?{frustum}&limit=1000"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{by_frustum}");

        assert_eq!(
            by_frustum["numberMatched"], by_box["numberMatched"],
            "planes {min:?}..{max:?}"
        );
        assert_contract(&by_frustum["matches"], by_box["matches"].clone());
        // The echoed query reports the shape that applied, and only that one.
        assert!(by_frustum["query"]["bbox"].is_null());
        assert_eq!(by_frustum["query"]["frustum"].as_array().unwrap().len(), 6);
        assert!(by_box["query"]["frustum"].is_null());
    }
}

/// The reason a frustum travels over the wire at all: a tilted view selects far
/// less than the box around it, so a client that can only send a bbox pays for
/// everything it will never draw.
#[tokio::test]
async fn a_tilted_frustum_selects_less_than_its_corner_box() {
    let app = router(grid_3d_state());
    // A diagonal slab: |x - y| <= 5, clipped to the grid. Its corner bbox is
    // the whole grid, but it keeps only the diagonal.
    let planes = [
        [1.0, -1.0, 0.0, 5.0],
        [-1.0, 1.0, 0.0, 5.0],
        [1.0, 0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0, 41.0],
        [0.0, 0.0, 1.0, 1.0],
        [0.0, 0.0, -1.0, 41.0],
    ];
    let frustum = planes
        .iter()
        .flat_map(|p| p.iter())
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",");

    let (status, tilted) = get_json(
        app.clone(),
        &format!("/collections/places/search?frustum={frustum}&count=only"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{tilted}");
    let (status, corner_box) = get_json(
        app,
        "/collections/places/search?bbox=-1,-1,-1,41,41,41&count=only",
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let tilted = tilted["numberMatched"].as_u64().unwrap();
    let whole = corner_box["numberMatched"].as_u64().unwrap();
    assert_eq!(whole, 125, "the corner box is the whole grid");
    assert!(
        tilted > 0 && tilted < whole / 2,
        "frustum matched {tilted} of {whole}: it is not pruning"
    );
}

/// `count=only` over a frustum is what closes the loop with the core's
/// `count_region`: counting a shape query without materializing it.
#[tokio::test]
async fn count_only_works_over_a_frustum() {
    let app = router(grid_3d_state());
    let frustum = box_planes([9.0, 9.0, 9.0], [21.0, 21.0, 21.0]);
    let (status, counted) = get_json(
        app.clone(),
        &format!("/collections/places/search?frustum={frustum}&count=only"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, full) = get_json(
        app,
        &format!("/collections/places/search?frustum={frustum}&limit=1000"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(counted["numberMatched"], full["numberMatched"]);
    assert_eq!(counted["numberReturned"], 0);
}

#[tokio::test]
async fn frustum_queries_are_refused_where_they_cannot_apply() {
    let three_d = router(grid_3d_state());
    let planes = box_planes([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);

    // A 2D artifact has no z for a frustum to test against, and its
    // capabilities say so before the request is made.
    let two_d = router(state_with_payload(PayloadPlan::RowRef));
    let (status, json) = get_json(two_d.clone(), "/collections/places").await;
    assert_eq!(status, StatusCode::OK);
    assert_contract(
        &json["capabilities"]["queryShapes"],
        json!(["bbox", "polygon"]),
    );
    let (status, json) = get_json(
        two_d,
        &format!("/collections/places/search?frustum={planes}"),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_query");

    let (status, json) = get_json(three_d.clone(), "/collections/places").await;
    assert_eq!(status, StatusCode::OK);
    assert_contract(
        &json["capabilities"]["queryShapes"],
        json!(["bbox", "frustum"]),
    );

    // No narrow phase exists for a frustum, so exact filtering cannot apply.
    let (status, json) = get_json(
        three_d.clone(),
        &format!("/collections/places/search?frustum={planes}&predicate=intersects"),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_predicate");

    // One shape per query.
    let (status, json) = get_json(
        three_d.clone(),
        &format!("/collections/places/search?bbox=0,0,0,1,1,1&frustum={planes}"),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_query");

    // /items is the GeoJSON view; the frustum belongs to /search.
    let geojson = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (status, json) = get_json(
        geojson,
        &format!("/collections/places/items?frustum={planes}"),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_query");
}

/// A malformed frustum is named as such rather than folded into invalid_query.
#[tokio::test]
async fn malformed_frustum_planes_are_rejected() {
    let app = router(grid_3d_state());
    let twenty_three = vec!["1"; 23].join(",");
    for raw in [
        // wrong arity
        "1,2,3",
        &twenty_three,
        // not a number, then not finite
        "a,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0",
        "inf,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0",
        // A zero normal constrains nothing, which would silently widen the
        // frustum instead of failing.
        "0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1",
    ] {
        let (status, json) = get_json(
            app.clone(),
            &format!("/collections/places/search?frustum={raw}"),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "raw {raw}: {json}");
        assert_eq!(json["error"]["code"], "invalid_frustum", "raw {raw}");
    }
}

/// `search_records` has a whole 3D branch that no test reached: the server
/// suite contained no six-number bbox at all.
#[tokio::test]
async fn three_dimensional_collections_are_served() {
    let app = router(state_with_geojson_request(
        ConvertRequest {
            payload: PayloadPlan::RowWkb,
            ..ConvertRequest::default()
        },
        elevations_geojson(),
    ));

    let (status, json) = get_json(app.clone(), "/collections/places").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["dims"], "xyz");
    // Exact filtering is 2D-only, so a 3D collection must not advertise it.
    assert_contract(&json["capabilities"]["predicates"], json!(["bbox"]));

    // The z range is what separates the two features.
    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=0,0,0,3,3,50&payload=full",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["numberMatched"], 1);
    assert_eq!(json["matches"][0]["featureRef"]["rowNumber"], 0);

    let (status, json) =
        get_json(app.clone(), "/collections/places/search?bbox=0,0,0,3,3,100").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["numberMatched"], 2);

    // A 2D bbox cannot address a 3D collection.
    let (status, json) = get_json(app.clone(), "/collections/places/search?bbox=0,0,3,3").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_bbox");
    assert!(
        json["error"]["message"].as_str().unwrap().contains("minz"),
        "{json}"
    );

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=0,0,0,3,3,100&predicate=intersects",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_predicate");

    // /items is GeoJSON-only, and this artifact stores WKB.
    let (status, json) = get_json(app, "/collections/places/items?bbox=0,0,0,3,3,100").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_payload");
}

#[tokio::test]
async fn three_dimensional_collections_page_and_group() {
    let app = router(state_with_geojson_request(
        ConvertRequest {
            payload: PayloadPlan::FeatureJson {
                properties: PropertyProjection::AllNonGeometry,
            },
            ..ConvertRequest::default()
        },
        elevations_geojson(),
    ));
    let bbox = "bbox=0,0,0,3,3,100";

    let (status, whole) =
        get_json(app.clone(), &format!("/collections/places/search?{bbox}")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(whole["numberMatched"], 2);

    for offset in 0..2 {
        let (status, page) = get_json(
            app.clone(),
            &format!("/collections/places/search?{bbox}&limit=1&offset={offset}"),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["numberMatched"], 2);
        assert_contract(&page["matches"][0], whole["matches"][offset].clone());
    }

    // `identity=full` reads bodies on the 3D path too.
    let (status, json) = get_json(
        app,
        &format!("/collections/places/search?{bbox}&identity=full&limit=1"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["matches"][0]["featureRef"]["featureId"], "low");
}

#[tokio::test]
async fn unknown_query_parameters_are_rejected() {
    let app = router(state_with_payload(PayloadPlan::RowRef));
    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-10,0,0,2&limitt=1",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_query");
    assert!(
        json["error"]["message"]
            .as_str()
            .unwrap()
            .contains("limitt"),
        "{json}"
    );

    // The rejection is about the name, not the value: a known parameter still
    // reaches the handler and gets the domain-specific error.
    let (status, json) = get_json(app, "/collections/places/search?bbox=-10,0,0,2&limit=x").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_limit");
}

/// Because `Collection` holds one open positioned-read handle, unlinking the
/// artifact path keeps serving the original snapshot consistently instead of
/// failing per-request opens or mixing a cached directory with a new file.
#[tokio::test]
async fn shared_reader_serves_consistent_snapshot_after_unlink() {
    let dir = tempdir().unwrap();
    let data_dir = dir.path().join("data");
    fs::create_dir(&data_dir).unwrap();
    let artifact = data_dir.join("places.psindex");
    write_artifact_with_request(
        &artifact,
        ConvertRequest {
            payload: PayloadPlan::RowRef,
            ..ConvertRequest::default()
        },
        sample_geojson(),
    );
    let catalog = Catalog::from_toml_str(
        r#"
        [[collections]]
        id = "places"
        artifact = "data/places.psindex"
        "#,
        dir.path(),
    )
    .unwrap();
    let state = ServerState::from_catalog(catalog).unwrap();
    // Because Collection holds one open positioned-read handle, unlinking the
    // path leaves the original snapshot readable instead of mixing a cached
    // directory with a replacement file or failing on open.
    fs::remove_file(&artifact).unwrap();

    let (status, json) = get_json(router(state), "/collections/places/search?bbox=-10,0,0,2").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["numberMatched"], 1);
}

/// CORS is opt-in per deployment: no configured origin means no headers, so a
/// browser page from elsewhere cannot read the responses.
#[tokio::test]
async fn cross_origin_reads_are_opt_in() {
    let state = state_with_payload(PayloadPlan::RowRef);
    let closed = router(state.clone());
    let response = closed
        .oneshot(
            Request::builder()
                .uri("/health")
                .header("origin", "https://example.org")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(
        response
            .headers()
            .get("access-control-allow-origin")
            .is_none()
    );

    let open = packed_spatial_index_server::router_with_cors(
        state.clone(),
        &["https://example.org".to_string()],
    )
    .unwrap();
    let response = open
        .oneshot(
            Request::builder()
                .uri("/health")
                .header("origin", "https://example.org")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        response
            .headers()
            .get("access-control-allow-origin")
            .map(|v| v.to_str().unwrap()),
        Some("https://example.org")
    );

    // A different origin is not on the list, so it gets nothing.
    let open =
        packed_spatial_index_server::router_with_cors(state, &["https://example.org".to_string()])
            .unwrap();
    let response = open
        .oneshot(
            Request::builder()
                .uri("/health")
                .header("origin", "https://evil.example")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(
        response
            .headers()
            .get("access-control-allow-origin")
            .is_none()
    );

    assert!(
        packed_spatial_index_server::router_with_cors(
            state_with_payload(PayloadPlan::RowRef),
            &["not a header value\n".to_string()]
        )
        .is_err()
    );
}

/// A browser preflights each distinct query-string shape; without
/// `Access-Control-Max-Age` it repeats that round trip before every one.
#[tokio::test]
async fn cors_preflight_is_cacheable() {
    let state = state_with_payload(PayloadPlan::RowRef);
    let open =
        packed_spatial_index_server::router_with_cors(state, &["https://example.org".to_string()])
            .unwrap();
    let response = open
        .oneshot(
            Request::builder()
                .method("OPTIONS")
                .uri("/health")
                .header("origin", "https://example.org")
                .header("access-control-request-method", "GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        response
            .headers()
            .get("access-control-max-age")
            .map(|v| v.to_str().unwrap()),
        Some("86400")
    );

    let post_preflight = packed_spatial_index_server::router_with_cors(
        state_with_payload(PayloadPlan::RowRef),
        &["https://example.org".to_string()],
    )
    .unwrap()
    .oneshot(
        Request::builder()
            .method("OPTIONS")
            .uri("/collections/places/search")
            .header("origin", "https://example.org")
            .header("access-control-request-method", "POST")
            .header("access-control-request-headers", "content-type")
            .body(Body::empty())
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(
        post_preflight
            .headers()
            .get("access-control-allow-origin")
            .map(|v| v.to_str().unwrap()),
        Some("https://example.org")
    );
    let allow_methods = post_preflight
        .headers()
        .get("access-control-allow-methods")
        .unwrap()
        .to_str()
        .unwrap();
    assert!(allow_methods.contains("POST"), "{allow_methods}");
    assert!(!allow_methods.contains("DELETE"), "{allow_methods}");
    let allow_headers = post_preflight
        .headers()
        .get("access-control-allow-headers")
        .unwrap()
        .to_str()
        .unwrap()
        .to_ascii_lowercase();
    assert!(allow_headers.contains("content-type"), "{allow_headers}");
}

#[tokio::test]
async fn unknown_routes_and_methods_use_the_error_envelope() {
    let app = router(state_with_payload(PayloadPlan::RowRef));

    let (status, _, json) = request_json(app.clone(), "GET", "/nope").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_contract(
        &json,
        json!({"error": {"code": "not_found", "message": "no route for `/nope`"}}),
    );

    let (status, allow, json) = request_json(app.clone(), "POST", "/collections").await;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    // The envelope replaces axum's empty body; it must not cost the `Allow`
    // header a client needs to learn what the route accepts.
    assert_eq!(allow.as_deref(), Some("GET,HEAD"));
    assert_contract(
        &json,
        json!({
            "error": {
                "code": "method_not_allowed",
                "message": "method not allowed: POST /collections"
            }
        }),
    );

    // The 405 fallback attaches to the routes registered so far, so it has to
    // cover the last one as well as the first.
    let (status, _, json) =
        request_json(app, "DELETE", "/collections/places/search?bbox=0,0,1,1").await;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(json["error"]["code"], "method_not_allowed");
}

#[tokio::test]
async fn queries_over_the_catalog_limits_are_rejected() {
    let app = router(state_with_catalog(
        PayloadPlan::RowRef,
        r#"
        [server.limits]
        max_items = 1

        [[collections]]
        id = "places"
        artifact = "data/places.psindex"
        "#,
    ));
    // One match stays inside the budget.
    let (status, _) = get_json(app.clone(), "/collections/places/search?bbox=-10,0,0,2").await;
    assert_eq!(status, StatusCode::OK);

    // Two matches exceed it, and that is the client's problem, not a 500.
    let (status, json) = get_json(app, "/collections/places/search?bbox=-10,0,30,5").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "query_too_large");
}

#[tokio::test]
async fn zero_lifts_a_catalog_limit() {
    let app = router(state_with_catalog(
        PayloadPlan::RowRef,
        r#"
        [server.limits]
        max_items = 0

        [[collections]]
        id = "places"
        artifact = "data/places.psindex"
        "#,
    ));
    let (status, json) = get_json(app, "/collections/places/search?bbox=-10,0,30,5").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["numberMatched"], 2);
}

#[tokio::test]
async fn health_and_collections_work() {
    let app = router(state_with_payload(PayloadPlan::RowRef));
    let (status, json) = get_json(app.clone(), "/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["status"], "ok");

    let (status, json) = get_json(app.clone(), "/collections").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json[0]["id"], "places");
    assert_eq!(json[0]["payloadKind"], "row_ref");
    assert_eq!(json[0]["capabilities"]["items"], false);
    assert_eq!(json[0]["featureCount"], 2);
    assert_eq!(json[0]["entryCount"], 2);
    assert!(json[0].get("payloadPlan").is_none());
    assert!(json[0].get("hasPayload").is_none());
    assert!(json[0].get("nodeSize").is_none());

    let (status, json) = get_json(app, "/collections/places").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["id"], "places");
    assert_eq!(json["sourceFormat"], "geojson");
    assert_eq!(json["nodeSize"], 16);
    assert_eq!(json["extent"], json!([-5.0, 1.0, 25.0, 3.0]));
}

#[tokio::test]
async fn get_endpoints_return_etag_and_honor_if_none_match() {
    let app = router(state_with_payload(PayloadPlan::RowRef));
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/collections/places/search?bbox=-10,0,0,2")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.headers().get("cache-control").is_some());
    let etag = response
        .headers()
        .get("etag")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();

    let not_mod = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/collections/places/search?bbox=-10,0,0,2")
                .header("if-none-match", format!("W/{etag}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(not_mod.status(), StatusCode::NOT_MODIFIED);
    assert_eq!(
        not_mod.headers().get("etag").unwrap().to_str().unwrap(),
        etag
    );

    let miss = app
        .oneshot(
            Request::builder()
                .uri("/collections/places/search?bbox=-10,0,0,2")
                .header("if-none-match", "\"0000000000000000\"")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(miss.status(), StatusCode::OK);
}

#[tokio::test]
async fn post_search_respects_configured_body_limit() {
    let state = state_with_payload(PayloadPlan::RowRef);
    let app = packed_spatial_index_server::router_with_options(state, &[], 32).unwrap();
    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/collections/places/search")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"bbox":[-10,0,0,2],"limit":10,"payload":"summary"}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn search_levels_control_split_entry_grouping() {
    let app = router(state_with_geojson_request(
        ConvertRequest {
            envelope: EnvelopePolicy::Geographic {
                antimeridian: AntimeridianPolicy::Split,
            },
            payload: PayloadPlan::FeatureJson {
                properties: PropertyProjection::AllNonGeometry,
            },
            ..ConvertRequest::default()
        },
        antimeridian_geojson(),
    ));

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-180,-10,180,10&level=entry&payload=full",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["query"]["level"], "entry");
    assert_eq!(json["numberMatched"], 2);
    assert_eq!(json["numberReturned"], 2);
    assert_eq!(json["matches"][0]["featureRef"]["rowNumber"], 0);
    assert_eq!(json["matches"][1]["featureRef"]["rowNumber"], 0);
    assert_ne!(json["matches"][0]["entryId"], json["matches"][1]["entryId"]);

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-180,-10,180,10",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["query"]["level"], "feature");
    assert_eq!(json["numberMatched"], 1);
    assert_eq!(json["numberReturned"], 1);
    assert!(json["matches"][0]["featureRef"].get("part").is_none());

    let (status, json) = get_json(app, "/collections/places/items?bbox=-180,-10,180,10").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["numberMatched"], 1);
    assert_eq!(json["numberReturned"], 1);
    assert_eq!(json["features"][0]["properties"]["name"], "crossing");
}

#[tokio::test]
async fn payloadless_artifact_falls_back_to_entry_level() {
    let app = router(state_with_payload(PayloadPlan::None));

    let (status, json) = get_json(app.clone(), "/collections").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json[0]["payloadKind"], "none");
    assert_eq!(json[0]["capabilities"]["levels"], json!(["entry"]));
    assert_eq!(json[0]["capabilities"]["predicates"], json!(["bbox"]));

    let (status, json) = get_json(app.clone(), "/collections/places/search?bbox=-10,0,0,2").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["query"]["level"], "entry");
    assert_eq!(json["numberMatched"], 1);
    assert!(json["matches"][0].get("featureRef").is_none());
    assert_eq!(json["matches"][0]["payload"]["kind"], "none");

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-10,0,0,2&level=feature",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_level");

    // An exact predicate is refused for the reason that actually applies:
    // there is no stored geometry to refine against, which is a different
    // failure from an artifact whose payload simply cannot answer one.
    let (status, json) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,0,2&predicate=intersects",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_predicate");
    assert!(
        json["error"]["message"]
            .as_str()
            .unwrap()
            .contains("no geometry payload"),
        "{json}"
    );
}

#[tokio::test]
async fn intersects_predicate_filters_from_wkb_payload() {
    let app = router(state_with_payload(PayloadPlan::RowWkb));

    let (status, json) = get_json(app.clone(), "/collections").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json[0]["capabilities"]["predicates"],
        json!(["bbox", "intersects"])
    );

    let (status, json) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,0,2&predicate=intersects",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["query"]["predicate"], "intersects");
    assert_eq!(json["numberMatched"], 1);
}

#[tokio::test]
async fn items_returns_geojson_for_feature_json_payload() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (status, json) = get_json(app, "/collections/places/items?bbox=-10,0,0,2&limit=10").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["type"], "FeatureCollection");
    assert_eq!(json["numberMatched"], 1);
    assert_eq!(json["numberReturned"], 1);
    assert_eq!(
        json["query"]["bbox"],
        serde_json::json!([-10.0, 0.0, 0.0, 2.0])
    );
    assert_eq!(json["query"]["predicate"], "bbox");
    assert_eq!(json["features"][0]["properties"]["name"], "west");
}

#[tokio::test]
async fn items_rejects_non_feature_json_payload() {
    let app = router(state_with_payload(PayloadPlan::RowWkb));
    let (status, json) = get_json(app, "/collections/places/items?bbox=-10,0,0,2&limit=10").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(
        json["error"]["message"]
            .as_str()
            .unwrap()
            .contains("/search")
    );
}

#[tokio::test]
async fn search_returns_row_refs_and_paginates() {
    let app = router(state_with_payload(PayloadPlan::RowRef));
    let (status, json) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,30,5&limit=1&offset=1",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["numberMatched"], 2);
    assert_eq!(json["numberReturned"], 1);
    assert_eq!(json["query"]["payload"], "summary");
    assert_eq!(
        json["query"]["bbox"],
        serde_json::json!([-10.0, 0.0, 30.0, 5.0])
    );
    assert_eq!(json["query"]["predicate"], "bbox");
    assert_eq!(json["query"]["limit"], 1);
    assert_eq!(json["query"]["offset"], 1);
    assert_eq!(json["matches"][0]["entryId"], 1);
    assert_eq!(json["matches"][0]["featureRef"]["rowNumber"], 1);
    assert_eq!(json["matches"][0]["payload"]["kind"], "row_ref");
}

#[tokio::test]
async fn search_can_include_wkb_payload() {
    let app = router(state_with_payload(PayloadPlan::RowWkb));
    let (status, json) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,0,2&payload=full",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["query"]["payload"], "full");
    assert_eq!(json["matches"][0]["payload"]["kind"], "row_wkb");
    assert!(
        json["matches"][0]["payload"]["byteLength"]
            .as_u64()
            .unwrap()
            > 8
    );
    assert!(
        json["matches"][0]["payload"]["wkbBase64"]
            .as_str()
            .unwrap()
            .len()
            > 8
    );
}

#[tokio::test]
async fn search_can_include_feature_json_payload() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    let (status, json) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,0,2&payload=full",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["matches"][0]["payload"]["kind"], "feature_json");
    assert_eq!(
        json["matches"][0]["payload"]["feature"]["properties"]["name"],
        "west"
    );
}

#[tokio::test]
async fn search_can_omit_payload_objects() {
    let app = router(state_with_payload(PayloadPlan::RowWkb));
    let (status, json) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,0,2&payload=none",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["query"]["payload"], "none");
    assert!(json["matches"][0].get("payload").is_none());
}

#[tokio::test]
async fn row_wkb_pages_at_both_levels() {
    let app = router(state_with_payload(PayloadPlan::RowWkb));

    // Summary page at entry level: byteLength without payload bodies.
    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-10,0,30,5&limit=1&offset=1&level=entry",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["numberMatched"], 2);
    assert_eq!(json["numberReturned"], 1);
    assert_eq!(json["matches"][0]["entryId"], 1);
    assert_eq!(json["matches"][0]["featureRef"]["rowNumber"], 1);
    assert_eq!(json["matches"][0]["payload"]["kind"], "row_wkb");
    let summary_len = json["matches"][0]["payload"]["byteLength"]
        .as_u64()
        .unwrap();
    assert!(summary_len > 8);
    assert!(json["matches"][0]["payload"].get("wkbBase64").is_none());

    // Full page at feature level: body fetched for the page only; byteLength
    // must agree with the summary derived from the header.
    let (status, json) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,30,5&limit=1&offset=1&payload=full",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["query"]["level"], "feature");
    assert_eq!(json["numberMatched"], 2);
    assert_eq!(json["numberReturned"], 1);
    assert_eq!(
        json["matches"][0]["payload"]["byteLength"]
            .as_u64()
            .unwrap(),
        summary_len
    );
    assert!(
        json["matches"][0]["payload"]["wkbBase64"]
            .as_str()
            .unwrap()
            .len()
            > 8
    );
}

#[tokio::test]
async fn route_errors_are_json() {
    let app = router(state_with_payload(PayloadPlan::RowRef));
    let (status, json) = get_json(app.clone(), "/collections/missing").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(json["error"]["code"], "collection_not_found");

    let (status, json) = get_json(app.clone(), "/collections/places/search?bbox=1,2,3").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_bbox");

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-10,0,0,2&limit=0",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_limit");

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-10,0,0,2&predicate=exact",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_predicate");

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-10,0,0,2&level=item",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_level");

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/items?bbox=-10,0,0,2&payload=full",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_query");

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/items?bbox=-10,0,0,2&level=entry",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_query");

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/items?bbox=-10,0,0,2&identity=full",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_query");

    let (status, json) = get_json(
        app.clone(),
        "/collections/places/search?bbox=-10,0,0,2&identity=id",
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["code"], "invalid_identity");

    let (status, json) = get_json(
        app,
        "/collections/places/search?bbox=-10,0,0,2&predicate=intersects",
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(json["error"]["code"], "unsupported_predicate");
}

/// `count=estimate` answers from the cached upper levels: an exact bracket
/// around what `count=only` would report, `numberMatched` absent, nothing
/// materialized.
#[tokio::test]
async fn count_estimate_brackets_the_exact_count() {
    let doc = grid_2d_geojson();
    let app = router(state_with_geojson_request(
        ConvertRequest {
            payload: PayloadPlan::RowRef,
            ..ConvertRequest::default()
        },
        doc.as_bytes(),
    ));
    for bbox in ["0,0,3,3", "-1,-1,100,100", "2.5,2.5,6.5,6.5", "50,50,51,51"] {
        let (status, exact) = get_json(
            app.clone(),
            &format!("/collections/places/search?bbox={bbox}&count=only"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{exact}");
        let (status, est) = get_json(
            app.clone(),
            &format!("/collections/places/search?bbox={bbox}&count=estimate"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{est}");
        let n = exact["numberMatched"].as_u64().unwrap();
        let lower = est["estimate"]["lower"].as_u64().unwrap();
        let upper = est["estimate"]["upper"].as_u64().unwrap();
        assert!(
            lower <= n && n <= upper,
            "bbox {bbox}: {n} not in [{lower}, {upper}]"
        );
        let point = est["estimate"]["estimate"].as_f64().unwrap();
        assert!(lower as f64 <= point && point <= upper as f64, "{est}");
        assert!(est["estimate"]["nodesTested"].as_u64().unwrap() >= 1);
        assert!(est["estimate"]["stopLevel"].is_u64(), "{est}");
        assert!(est.get("numberMatched").is_none(), "{est}");
        assert_eq!(est["numberReturned"], 0);
        assert_contract(&est["matches"], json!([]));
        assert_eq!(est["query"]["count"], "estimate");
    }
    // A full search never carries an estimate.
    let (_, full) = get_json(app, "/collections/places/search?bbox=0,0,3,3").await;
    assert!(full.get("estimate").is_none(), "{full}");
    assert!(full["numberMatched"].is_u64());
}

/// The estimate is a bbox-only, index-only answer: everything that narrows
/// after the index or prunes by a region test is refused, like `count=only`
/// and then some.
#[tokio::test]
async fn count_estimate_refuses_non_bbox_shapes_and_exact_predicates() {
    let app = router(state_with_payload(PayloadPlan::FeatureJson {
        properties: PropertyProjection::AllNonGeometry,
    }));
    for uri in [
        "/collections/places/search?bbox=-10,0,0,2&predicate=intersects&count=estimate",
        "/collections/places/search?radius=0,0,1000&count=estimate",
        "/collections/places/search?polygon=[[[[-10,-10],[10,-10],[10,10],[-10,10],[-10,-10]]]]&count=estimate",
    ] {
        let (status, json) = get_json(app.clone(), uri).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{uri}: {json}");
        assert_eq!(json["error"]["code"], "unsupported_query", "{uri}");
    }
    let (status, json) = get_json(app, "/collections/places/search?bbox=0,0,1,1&count=guess").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    assert_eq!(json["error"]["code"], "invalid_count");

    // 3D: a six-number bbox estimates, a frustum does not.
    let doc = grid_3d_geojson();
    let app = router(state_with_geojson_request(
        ConvertRequest {
            payload: PayloadPlan::RowRef,
            ..ConvertRequest::default()
        },
        doc.as_bytes(),
    ));
    let (status, est) = get_json(
        app.clone(),
        "/collections/places/search?bbox=0,0,0,15,15,15&count=estimate",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{est}");
    let (_, exact) = get_json(
        app.clone(),
        "/collections/places/search?bbox=0,0,0,15,15,15&count=only",
    )
    .await;
    let n = exact["numberMatched"].as_u64().unwrap();
    assert!(
        est["estimate"]["lower"].as_u64().unwrap() <= n
            && n <= est["estimate"]["upper"].as_u64().unwrap(),
        "{est} vs {n}"
    );
    let planes = "1,0,0,0,-1,0,0,10,0,1,0,0,0,-1,0,10,0,0,1,0,0,0,-1,10";
    let (status, json) = get_json(
        app,
        &format!("/collections/places/search?frustum={planes}&count=estimate"),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{json}");
}

#[tokio::test]
async fn exact_pages_follow_feature_grouping() {
    for payload in [
        PayloadPlan::RowWkb,
        PayloadPlan::FeatureJson {
            properties: PropertyProjection::AllNonGeometry,
        },
    ] {
        for (doc, features) in [(sample_geojson(), 2usize), (antimeridian_geojson(), 1)] {
            let app = router(state_with_geojson_request(
                ConvertRequest {
                    envelope: EnvelopePolicy::Geographic {
                        antimeridian: AntimeridianPolicy::Split,
                    },
                    payload: payload.clone(),
                    ..ConvertRequest::default()
                },
                doc,
            ));
            for level in ["entry", "feature"] {
                let count = if level == "entry" { 2 } else { features };
                let url = format!(
                    "/collections/places/search?bbox=-180,-90,180,90&predicate=intersects&level={level}&payload=full"
                );
                let (status, whole) = get_json(app.clone(), &url).await;
                assert_eq!(status, StatusCode::OK, "{whole}");
                assert_eq!(whole["numberMatched"], count);
                assert_eq!(whole["numberReturned"], count);
                for i in 0..count {
                    assert_eq!(whole["matches"][i]["entryId"], i);
                }
                if level == "feature" {
                    assert!(whole["matches"][0]["featureRef"].get("part").is_none());
                }
                for offset in 0..=count + 1 {
                    let (status, page) =
                        get_json(app.clone(), &format!("{url}&limit=1&offset={offset}")).await;
                    assert_eq!(status, StatusCode::OK);
                    let mut expected = whole.clone();
                    expected["query"]["limit"] = json!(1);
                    expected["query"]["offset"] = json!(offset);
                    expected["numberReturned"] = json!(usize::from(offset < count));
                    expected["matches"] = json!(
                        whole["matches"]
                            .as_array()
                            .unwrap()
                            .get(offset)
                            .into_iter()
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(page, expected);
                }
            }
        }
    }
}
