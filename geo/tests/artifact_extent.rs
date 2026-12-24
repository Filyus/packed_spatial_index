#![cfg(feature = "geojson")]

use packed_spatial_index_geo::{
    AntimeridianPolicy, Box2D, Box3D, ConvertRequest, EnvelopePolicy, GeoArtifactIndex,
    SliceReader, StoragePrecision, open_geo_index, open_geojson_slice,
};

// The split line and the point have coordinates that are exact in f32, so both
// precisions report the same extent.
const SPLIT_2D: &[u8] = br#"{"type":"FeatureCollection","features":[
    {"type":"Feature","properties":{},
     "geometry":{"type":"LineString","coordinates":[[170.0,0.0],[-170.0,1.0]]}},
    {"type":"Feature","properties":{},
     "geometry":{"type":"Point","coordinates":[25.0,3.0]}}
]}"#;

const POINTS_3D: &[u8] = br#"{"type":"FeatureCollection","features":[
    {"type":"Feature","properties":{},
     "geometry":{"type":"Point","coordinates":[-5.0,1.0,2.0]}},
    {"type":"Feature","properties":{},
     "geometry":{"type":"Point","coordinates":[25.0,3.0,8.0]}}
]}"#;

const EMPTY: &[u8] = br#"{"type":"FeatureCollection","features":[]}"#;

const PRECISIONS: [StoragePrecision; 2] = [StoragePrecision::F64, StoragePrecision::F32];

fn convert(document: &[u8], precision: StoragePrecision) -> Vec<u8> {
    open_geojson_slice(document)
        .unwrap()
        .convert(ConvertRequest {
            envelope: EnvelopePolicy::Geographic {
                antimeridian: AntimeridianPolicy::Split,
            },
            precision,
            ..ConvertRequest::default()
        })
        .unwrap()
}

#[test]
fn extent_2d_covers_split_entries() {
    for precision in PRECISIONS {
        let bytes = convert(SPLIT_2D, precision);
        let GeoArtifactIndex::D2(index) = open_geo_index(SliceReader::new(bytes)).unwrap() else {
            panic!("expected 2D artifact");
        };
        assert_eq!(
            index.extent(),
            Some(Box2D::new(-180.0, 0.0, 180.0, 3.0)),
            "{precision:?}"
        );
    }
}

#[test]
fn extent_3d_covers_all_entries() {
    for precision in PRECISIONS {
        let bytes = convert(POINTS_3D, precision);
        let GeoArtifactIndex::D3(index) = open_geo_index(SliceReader::new(bytes)).unwrap() else {
            panic!("expected 3D artifact");
        };
        assert_eq!(
            index.extent(),
            Some(Box3D::new(-5.0, 1.0, 2.0, 25.0, 3.0, 8.0)),
            "{precision:?}"
        );
    }
}

// An empty GeoJSON scan has no z to detect, so only a 2D artifact can be empty
// through this converter.
#[test]
fn extent_of_an_empty_index_is_none() {
    for precision in PRECISIONS {
        let bytes = convert(EMPTY, precision);
        let GeoArtifactIndex::D2(index) = open_geo_index(SliceReader::new(bytes)).unwrap() else {
            panic!("expected 2D artifact");
        };
        assert_eq!(index.extent(), None, "{precision:?}");
    }
}

// `AsyncSlice` implements only `AsyncRangeReader`, so this also checks that
// `extent` does not require a synchronous reader.
#[cfg(feature = "async")]
struct AsyncSlice<'a>(Vec<u8>, &'a std::cell::Cell<usize>);

#[cfg(feature = "async")]
impl packed_spatial_index_geo::AsyncRangeReader for AsyncSlice<'_> {
    async fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        self.1.set(self.1.get() + 1);
        let source = usize::try_from(offset)
            .ok()
            .and_then(|start| self.0.get(start..start.checked_add(buf.len())?))
            .ok_or(std::io::ErrorKind::UnexpectedEof)?;
        buf.copy_from_slice(source);
        Ok(())
    }

    fn len(&self) -> Option<u64> {
        Some(self.0.len() as u64)
    }
}

#[cfg(feature = "async")]
#[test]
fn extent_works_with_an_async_only_reader() {
    for precision in PRECISIONS {
        let reads = std::cell::Cell::new(0);
        let open = |document: &'static [u8]| {
            pollster::block_on(packed_spatial_index_geo::open_geo_index_async(AsyncSlice(
                convert(document, precision),
                &reads,
            )))
            .unwrap()
        };
        let GeoArtifactIndex::D2(index) = open(SPLIT_2D) else {
            panic!("expected 2D artifact");
        };
        let reads_after_open = reads.get();
        assert_eq!(index.extent(), Some(Box2D::new(-180.0, 0.0, 180.0, 3.0)));
        assert_eq!(reads.get(), reads_after_open);

        let GeoArtifactIndex::D3(index) = open(POINTS_3D) else {
            panic!("expected 3D artifact");
        };
        let reads_after_open = reads.get();
        assert_eq!(
            index.extent(),
            Some(Box3D::new(-5.0, 1.0, 2.0, 25.0, 3.0, 8.0))
        );
        assert_eq!(reads.get(), reads_after_open);
    }
}
