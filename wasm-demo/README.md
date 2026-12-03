# packed_spatial_index WASM Demo

Browser demo for `SimdIndex2D` and `SimdIndex3D` queries over boxes and points.
The Rust wrapper builds with `wasm-bindgen` and `wasm-pack`; the UI uses Vite,
TypeScript, WebGL2/WebGPU for the 2D view, and Three.js (`WebGPURenderer` with WebGPU and WebGL backends) for the 3D scene.

The demo is repository-only and excluded from the published crates.io package.

For the object-storage serving story, see:

- [`worker`](worker): low-level core `PSINDEX` range-read Worker demo.
- [`geo-worker`](geo-worker): GeoParquet -> `gp2psindex` -> R2 -> HTTP
  feature/search API demo.

The wrapper exposes these query operations:

- range search (`All`, `Any`, or `First`);
- nearest neighbors with an optional maximum distance;
- items within a distance of a dragged rectangle or volume;
- lower/upper/count estimates, with a selectable stop level;
- exact scalar aggregates (`count`, `sum`, `min`, `max`);
- heaviest items in a region;
- 2D and 3D raycasts (`All`, `Any`, or `Closest`);
- `extent`, `len`, `node_size`, and `is_empty`;
- binary persistence round-trip with `to_bytes` and `from_bytes`.

New demo-built indexes include a deterministic scalar weight column so the
aggregate and heaviest-item operations have data to query. Loaded `.psi` files
without that column still support the spatial queries and report when an
aggregate or weight query is unavailable.

The 3D mode renders actual box volumes and points with perspective, a world
grid, and axes. Left-drag to rotate the camera above or below the world grid.
Hold Shift while dragging to query the volume, or use the on-scene drag-mode
button to switch left-drag between rotation and query selection. The wheel
zooms; double-click or choose
**Reset view** to restore the camera.
The depth palette is unlit, and data geometry uses hashed transparency so its
brightness does not build up as the camera moves through overlapping items.
The depth and thickness sliders set the Z interval used by volume queries;
nearest-neighbor queries use the depth value as the query point's Z coordinate.
In 3D raycast mode, click or drag to cast a camera ray through the scene.

## Run

```bash
npm install
npm run dev
```

## Build

```bash
npm run build
```

The `wasm:build` script compiles the wrapper with:

```bash
RUSTFLAGS=-Ctarget-feature=+simd128 wasm-pack build crate --target web --out-dir ../web/pkg --release -- --no-default-features --features simd
```

This first demo targets modern browsers with WebAssembly SIMD support. It does
not build a separate scalar fallback bundle.
