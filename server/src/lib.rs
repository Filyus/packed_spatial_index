//! Local native HTTP server for querying geospatial PSINDEX artifacts.
//!
//! The server is artifact-first: it opens `.psindex` files at startup, caches
//! their [`packed_spatial_index_geo::GeoArtifactDirectory`] values, and
//! reuses one positioned-read file handle per collection across queries.

#![warn(missing_docs)]

/// Catalog parsing and path resolution.
pub mod catalog;
mod collection;
mod error;
mod http;
mod query;

pub use catalog::{Catalog, CollectionConfig, ServerConfig};
pub use collection::{Collection, ServerState, SharedFileReader};
pub use error::{ErrorBody, ServerError};
pub use http::{
    router, router_with_cors, router_with_options, serve, serve_with_cors, serve_with_options,
};
