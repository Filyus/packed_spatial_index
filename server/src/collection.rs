use std::{
    collections::HashMap,
    io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

use packed_spatial_index::{
    FileReader, Index2D, Index3D, RangeReader, SliceReader, StreamLimits, read_tree_container,
};
use packed_spatial_index_geo::{
    CoordinateDims, GeoArtifactDirectory, GeoArtifactIndex, GeoArtifactManifest, PayloadPlan,
    open_geo_index,
};

use crate::{Catalog, CollectionConfig, ServerError};

/// Cloneable handle to a single open [`FileReader`].
///
/// Positioned reads (`pread` on Unix, `seek_read` on Windows) take `&self` and
/// do not disturb a shared file offset, so one open descriptor per collection
/// safely serves concurrent queries without per-request `open`/`close` calls.
#[derive(Clone)]
pub struct SharedFileReader(Arc<FileReader>);

impl RangeReader for SharedFileReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.0.read_exact_at(offset, buf)
    }

    fn len(&self) -> Option<u64> {
        self.0.len()
    }
}

/// Shared server state.
#[derive(Clone)]
pub struct ServerState {
    collections: Arc<HashMap<String, Arc<Collection>>>,
}

impl ServerState {
    /// Open all catalog artifacts and cache their artifact directories.
    pub fn from_catalog(catalog: Catalog) -> Result<Self, ServerError> {
        let limits = catalog.server.limits.to_stream_limits();
        let mut collections = HashMap::with_capacity(catalog.collections.len());
        for config in catalog.collections {
            let collection = Arc::new(Collection::open(config, limits)?);
            collections.insert(collection.id().to_owned(), collection);
        }
        Ok(Self {
            collections: Arc::new(collections),
        })
    }

    /// Return a collection by id.
    pub fn collection(&self, id: &str) -> Option<Arc<Collection>> {
        self.collections.get(id).cloned()
    }

    /// Return all collections sorted by id.
    pub fn collections(&self) -> Vec<Arc<Collection>> {
        let mut collections = self.collections.values().cloned().collect::<Vec<_>>();
        collections.sort_by(|a, b| a.id().cmp(b.id()));
        collections
    }
}

/// One configured PSINDEX collection.
pub struct Collection {
    id: String,
    title: Option<String>,
    description: Option<String>,
    artifact_path: PathBuf,
    reader: SharedFileReader,
    directory: GeoArtifactDirectory,
    extent: Option<Vec<f64>>,
    limits: StreamLimits,
    /// An in-memory owned index for queries the streaming artifact does not
    /// carry (the distance join), loaded once on the first request that needs
    /// it. Only successful loads are cached, so transient I/O errors do not
    /// poison the collection until restart.
    join_index: OnceLock<JoinIndex>,
    join_load_lock: Mutex<()>,
}

impl Collection {
    fn open(config: CollectionConfig, limits: StreamLimits) -> Result<Self, ServerError> {
        if !Path::new(&config.artifact).is_file() {
            return Err(ServerError::Config(format!(
                "collection `{}` artifact does not exist or is not a file: {}",
                config.id,
                config.artifact.display()
            )));
        }
        let reader = SharedFileReader(Arc::new(
            FileReader::open(&config.artifact).map_err(|e| ServerError::io(&config.artifact, e))?,
        ));
        let index = open_geo_index(reader.clone())?;
        let extent = match &index {
            GeoArtifactIndex::D2(i) => i.extent().map(|b| vec![b.min_x, b.min_y, b.max_x, b.max_y]),
            GeoArtifactIndex::D3(i) => i
                .extent()
                .map(|b| vec![b.min_x, b.min_y, b.min_z, b.max_x, b.max_y, b.max_z]),
        };
        let (directory, _reader) = index.into_directory();
        Ok(Self {
            id: config.id,
            title: config.title,
            description: config.description,
            artifact_path: config.artifact,
            reader,
            directory,
            extent,
            limits,
            join_index: OnceLock::new(),
            join_load_lock: Mutex::new(()),
        })
    }

    /// Collection id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Optional human-readable title.
    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    /// Optional human-readable description.
    pub fn description(&self) -> Option<&str> {
        self.description.as_deref()
    }

    /// Path to the local `.psindex` artifact.
    pub fn artifact_path(&self) -> &Path {
        &self.artifact_path
    }

    /// Attach the collection's shared local file reader to the cached artifact
    /// directory without opening a new file descriptor.
    pub fn open_local_index(&self) -> Result<GeoArtifactIndex<SharedFileReader>, ServerError> {
        self.attach_reader(self.reader.clone())
    }

    /// Attach a zero-byte in-memory reader to the cached artifact directory.
    ///
    /// Suitable for directory-only operations such as `count=estimate`, which
    /// never read below the cached upper levels and perform no I/O.
    pub(crate) fn open_memory_index(
        &self,
    ) -> Result<GeoArtifactIndex<SliceReader<&'static [u8]>>, ServerError> {
        self.attach_reader(SliceReader::new(&[][..]))
    }

    /// Attach an arbitrary range reader to the cached artifact directory.
    ///
    /// The catalog's per-query cost limits ride along, so every query issued
    /// through the returned index is bounded.
    pub fn attach_reader<R: RangeReader>(
        &self,
        reader: R,
    ) -> Result<GeoArtifactIndex<R>, ServerError> {
        Ok(GeoArtifactIndex::from_directory_with_limits(
            &self.directory,
            reader,
            self.limits,
        )?)
    }

    /// Cached geospatial artifact manifest.
    pub fn manifest(&self) -> &GeoArtifactManifest {
        self.directory.manifest()
    }

    /// Number of indexed entries.
    pub fn entry_count(&self) -> usize {
        self.directory.num_entries()
    }

    /// Cached root bounding box of all indexed entries (`[min_x, min_y, max_x, max_y]`
    /// for 2D or `[min_x, min_y, min_z, max_x, max_y, max_z]` for 3D), or `None`
    /// for an empty artifact. Computed at startup with no extra I/O.
    pub fn extent(&self) -> Option<&[f64]> {
        self.extent.as_deref()
    }

    /// Packed node size in the artifact.
    pub fn node_size(&self) -> usize {
        self.directory.node_size()
    }

    /// Whether one source row can appear as several index entries, as
    /// antimeridian splitting produces.
    pub fn entries_may_duplicate_rows(&self) -> bool {
        self.manifest().entries_may_duplicate_rows
    }

    /// Whether `predicate=intersects` can run from artifact payloads alone.
    pub fn supports_intersects_predicate(&self) -> bool {
        matches!(
            self.manifest().dims,
            CoordinateDims::Xy | CoordinateDims::Xym
        ) && matches!(
            self.manifest().payload_plan,
            PayloadPlan::RowWkb | PayloadPlan::FeatureJson { .. }
        )
    }

    /// An in-memory owned index for the distance join, loaded once and cached.
    ///
    /// Reads only the `TREE` (and optional `AGGR`) chunks via
    /// [`read_tree_container`], skipping payload sections so large
    /// `RowWkb`/`FeatureJson` bodies are never brought into RAM. Only a
    /// successful load is stored in the `OnceLock`, allowing retries after
    /// transient I/O failures.
    pub(crate) fn join_index(&self) -> Result<&JoinIndex, ServerError> {
        if let Some(index) = self.join_index.get() {
            return Ok(index);
        }
        let _guard = self
            .join_load_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(index) = self.join_index.get() {
            return Ok(index);
        }
        let bytes = read_tree_container(&self.reader)
            .map_err(|e| ServerError::QueryTask(format!("artifact tree failed to load: {e}")))?;
        let index = match self.manifest().dims {
            CoordinateDims::Xy | CoordinateDims::Xym => JoinIndex::D2(
                Index2D::from_bytes(&bytes)
                    .map_err(|e| ServerError::QueryTask(format!("artifact failed to load: {e}")))?,
            ),
            CoordinateDims::Xyz | CoordinateDims::Xyzm => JoinIndex::D3(
                Index3D::from_bytes(&bytes)
                    .map_err(|e| ServerError::QueryTask(format!("artifact failed to load: {e}")))?,
            ),
            CoordinateDims::Unknown => {
                return Err(ServerError::QueryTask(format!(
                    "collection `{}` has unknown dimensions; a distance join needs a 2D or 3D artifact",
                    self.id
                )));
            }
        };
        let _ = self.join_index.set(index);
        Ok(self
            .join_index
            .get()
            .expect("join_index was just initialized"))
    }
}

/// An owned core index over a collection's whole artifact, dimension-dispatched.
pub(crate) enum JoinIndex {
    /// 2D artifact.
    D2(Index2D),
    /// 3D artifact.
    D3(Index3D),
}

#[cfg(test)]
mod tests {
    use std::{
        fs, io,
        path::Path,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use packed_spatial_index::Box2D;
    use packed_spatial_index_geo::{
        ConvertRequest, PayloadPlan, SliceReader, open_geo_index, open_geojson_slice,
    };
    use tempfile::tempdir;

    use super::*;

    struct CountingReader<T> {
        inner: SliceReader<T>,
        reads: Arc<AtomicUsize>,
    }

    impl<T: AsRef<[u8]>> CountingReader<T> {
        fn new(data: T, reads: Arc<AtomicUsize>) -> Self {
            Self {
                inner: SliceReader::new(data),
                reads,
            }
        }
    }

    impl<T: AsRef<[u8]>> RangeReader for CountingReader<T> {
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            self.inner.read_exact_at(offset, buf)
        }

        fn len(&self) -> Option<u64> {
            self.inner.len()
        }
    }

    fn write_artifact(path: &Path) -> Vec<u8> {
        let doc = br#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [1.0, 1.0]},
                    "properties": {}
                }
            ]
        }"#;
        let mut source = open_geojson_slice(doc).unwrap();
        let bytes = source
            .convert(ConvertRequest {
                payload: PayloadPlan::RowRef,
                ..ConvertRequest::default()
            })
            .unwrap();
        fs::write(path, &bytes).unwrap();
        bytes
    }

    #[test]
    fn server_state_rejects_missing_artifact() {
        let dir = tempdir().unwrap();
        let catalog = Catalog {
            server: Default::default(),
            collections: vec![CollectionConfig {
                id: "places".to_string(),
                title: None,
                description: None,
                artifact: dir.path().join("missing.psindex"),
            }],
        };
        let err = match ServerState::from_catalog(catalog) {
            Ok(_) => panic!("missing artifact should be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("artifact does not exist"));
    }

    #[test]
    fn server_state_rejects_invalid_artifact() {
        let dir = tempdir().unwrap();
        let artifact = dir.path().join("bad.psindex");
        fs::write(&artifact, b"not a psindex").unwrap();
        let catalog = Catalog {
            server: Default::default(),
            collections: vec![CollectionConfig {
                id: "places".to_string(),
                title: None,
                description: None,
                artifact,
            }],
        };
        assert!(ServerState::from_catalog(catalog).is_err());
    }

    #[test]
    fn attach_reader_performs_no_reads_until_query() {
        let dir = tempdir().unwrap();
        let artifact = dir.path().join("places.psindex");
        let bytes = write_artifact(&artifact);
        let catalog = Catalog {
            server: Default::default(),
            collections: vec![CollectionConfig {
                id: "places".to_string(),
                title: None,
                description: None,
                artifact,
            }],
        };
        let state = ServerState::from_catalog(catalog).unwrap();
        let collection = state.collection("places").unwrap();

        let reads = Arc::new(AtomicUsize::new(0));
        let reader = CountingReader::new(bytes, Arc::clone(&reads));
        let index = collection.attach_reader(reader).unwrap();
        assert_eq!(reads.load(Ordering::SeqCst), 0);

        let GeoArtifactIndex::D2(index) = index else {
            panic!("expected 2D artifact");
        };
        let refs = index
            .search_feature_refs(Box2D::new(0.0, 0.0, 2.0, 2.0))
            .unwrap();
        assert_eq!(refs.len(), 1);
        assert!(reads.load(Ordering::SeqCst) > 0);
    }

    /// `count=only` is only worth a query parameter if counting really is
    /// cheaper than the search it replaces. The response shape cannot show
    /// that -- an empty `matches` array proves nothing about what was read --
    /// so compare the reads the artifact actually issues.
    #[test]
    fn counting_reads_less_than_materializing_the_same_matches() {
        let dir = tempdir().unwrap();
        let artifact = dir.path().join("places.psindex");
        let bytes = write_artifact(&artifact);
        let query = Box2D::new(0.0, 0.0, 2.0, 2.0);

        let counted_reads = Arc::new(AtomicUsize::new(0));
        let index = open_geo_index(CountingReader::new(
            bytes.clone(),
            Arc::clone(&counted_reads),
        ))
        .unwrap();
        let GeoArtifactIndex::D2(index) = index else {
            panic!("expected 2D artifact");
        };
        let opened = counted_reads.load(Ordering::SeqCst);
        let counted = index.count_entries(query).unwrap();
        let count_only = counted_reads.load(Ordering::SeqCst) - opened;

        let header_reads = Arc::new(AtomicUsize::new(0));
        let index = open_geo_index(CountingReader::new(bytes, Arc::clone(&header_reads))).unwrap();
        let GeoArtifactIndex::D2(index) = index else {
            panic!("expected 2D artifact");
        };
        let opened = header_reads.load(Ordering::SeqCst);
        let headers = index.search_match_headers(query).unwrap();
        let materialized = header_reads.load(Ordering::SeqCst) - opened;

        assert_eq!(
            counted,
            headers.len(),
            "the two paths must agree on the count"
        );
        assert!(
            count_only < materialized,
            "counting issued {count_only} reads, materializing {materialized}:              count=only is not buying anything"
        );
    }

    #[test]
    fn open_geo_index_would_read_the_counting_reader() {
        let dir = tempdir().unwrap();
        let artifact = dir.path().join("places.psindex");
        let bytes = write_artifact(&artifact);
        let reads = Arc::new(AtomicUsize::new(0));
        let reader = CountingReader::new(bytes, Arc::clone(&reads));
        let _index = open_geo_index(reader).unwrap();
        assert!(reads.load(Ordering::SeqCst) > 0);
    }
}
