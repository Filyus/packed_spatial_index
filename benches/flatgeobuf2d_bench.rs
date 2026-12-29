//! Compare the core index against FlatGeobuf's packed Hilbert R-tree.
//!
//! Run:
//!   cargo bench --bench flatgeobuf2d_bench --no-default-features --features parallel,simd

use std::hint::black_box;
use std::io::Cursor;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group};
use flatgeobuf::packed_r_tree::{NodeItem, PackedRTree, calc_extent, hilbert_sort};
use geo_index::rtree::sort::HilbertSort;
use geo_index::rtree::{RTree, RTreeBuilder, RTreeIndex};
use packed_spatial_index::benchmark_support::SortKey2DStrategy;
use packed_spatial_index::{Box2D, Index2D, Index2DBuilder, Index2DView};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use static_aabb2d_index::{StaticAABB2DIndex, StaticAABB2DIndexBuilder};

use competitors::{WINDOW_CLASSES, windows_2d};

#[path = "support/competitors.rs"]
mod competitors;

const NODE_SIZE: usize = 16;

fn gen_boxes(n: usize, seed: u64) -> Vec<[f64; 4]> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|_| {
            let cx: f64 = rng.random_range(0.0..10_000.0);
            let cy: f64 = rng.random_range(0.0..10_000.0);
            let w: f64 = rng.random_range(0.1..20.0);
            let h: f64 = rng.random_range(0.1..20.0);
            [cx, cy, cx + w, cy + h]
        })
        .collect()
}

fn to_bounds(q: &[f64; 4]) -> Box2D {
    Box2D::new(q[0], q[1], q[2], q[3])
}

fn flatgeobuf_nodes(boxes: &[[f64; 4]]) -> Vec<NodeItem> {
    boxes
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let mut node = NodeItem::bounds(b[0], b[1], b[2], b[3]);
            node.offset = i as u64;
            node
        })
        .collect()
}

fn build_flatgeobuf(boxes: &[[f64; 4]]) -> PackedRTree {
    let mut nodes = flatgeobuf_nodes(boxes);
    let extent = calc_extent(&nodes);
    hilbert_sort(&mut nodes, &extent);
    PackedRTree::build(nodes, &extent, NODE_SIZE as u16).unwrap()
}

fn build_flatgeobuf_presorted(nodes: &[NodeItem], extent: &NodeItem) -> PackedRTree {
    PackedRTree::build(nodes.to_vec(), extent, NODE_SIZE as u16).unwrap()
}

fn build_static_aabb(boxes: &[[f64; 4]]) -> StaticAABB2DIndex<f64> {
    let mut builder = StaticAABB2DIndexBuilder::<f64>::new_with_node_size(boxes.len(), NODE_SIZE);
    for b in boxes {
        builder.add(b[0], b[1], b[2], b[3]);
    }
    builder.build().unwrap()
}

fn build_geo_index(boxes: &[[f64; 4]]) -> RTree<f64> {
    let mut builder = RTreeBuilder::<f64>::new_with_node_size(boxes.len() as u32, NODE_SIZE as u16);
    for b in boxes {
        builder.add(b[0], b[1], b[2], b[3]);
    }
    builder.finish::<HilbertSort>()
}

fn build_index(boxes: &[[f64; 4]], parallel: bool) -> Index2D {
    let mut builder = Index2DBuilder::new(boxes.len())
        .node_size(NODE_SIZE)
        .parallel(parallel)
        .sort_key_strategy(SortKey2DStrategy::HilbertLut);
    for b in boxes {
        builder.add(Box2D::new(b[0], b[1], b[2], b[3]));
    }
    builder.finish().unwrap()
}

fn build_simd_index(boxes: &[[f64; 4]]) -> packed_spatial_index::SimdIndex2D {
    let mut builder = Index2DBuilder::new(boxes.len())
        .node_size(NODE_SIZE)
        .parallel(true)
        .sort_key_strategy(SortKey2DStrategy::HilbertLut);
    for b in boxes {
        builder.add(Box2D::new(b[0], b[1], b[2], b[3]));
    }
    builder.finish_simd().unwrap()
}

fn bench_build(c: &mut Criterion) {
    let mut group = c.benchmark_group("flatgeobuf_build");
    for &n in &[NODE_SIZE, 1_000, 100_000] {
        let boxes = gen_boxes(n, 0xF6B);
        let mut sorted_nodes = flatgeobuf_nodes(&boxes);
        let extent = calc_extent(&sorted_nodes);
        hilbert_sort(&mut sorted_nodes, &extent);

        group.bench_with_input(
            BenchmarkId::new("flatgeobuf_full", n),
            &boxes,
            |b, boxes| b.iter(|| black_box(build_flatgeobuf(boxes))),
        );
        group.bench_with_input(
            BenchmarkId::new("flatgeobuf_presorted_build_only", n),
            &(sorted_nodes, extent),
            |b, (nodes, extent)| b.iter(|| black_box(build_flatgeobuf_presorted(nodes, extent))),
        );
        group.bench_with_input(BenchmarkId::new("static_aabb", n), &boxes, |b, boxes| {
            b.iter(|| black_box(build_static_aabb(boxes)))
        });
        group.bench_with_input(BenchmarkId::new("geo_index", n), &boxes, |b, boxes| {
            b.iter(|| black_box(build_geo_index(boxes)))
        });
        group.bench_with_input(BenchmarkId::new("index_serial", n), &boxes, |b, boxes| {
            b.iter(|| black_box(build_index(boxes, false)))
        });
        group.bench_with_input(BenchmarkId::new("index_parallel", n), &boxes, |b, boxes| {
            b.iter(|| black_box(build_index(boxes, true)))
        });
    }
    group.finish();
}

/// One group per window class of `support/competitors.rs`, every participant on
/// the same set; `paired_competitors` times the same comparison interleaved.
fn bench_search(c: &mut Criterion) {
    let n = 100_000usize;
    let boxes = gen_boxes(n, 0xF6B);
    let flatgeobuf = build_flatgeobuf(&boxes);
    let static_aabb = build_static_aabb(&boxes);
    let geo = build_geo_index(&boxes);
    let index = build_index(&boxes, false);
    let simd = build_simd_index(&boxes);

    for (i, class) in WINDOW_CLASSES.iter().enumerate() {
        let queries = windows_2d(class, class.queries, 0xACE + i as u64);
        let mut group = c.benchmark_group(format!("flatgeobuf_search_{}", class.label));
        group.bench_function("flatgeobuf_search", |b| {
            b.iter(|| {
                let mut total = 0usize;
                for q in &queries {
                    total += flatgeobuf.search(q[0], q[1], q[2], q[3]).unwrap().len();
                }
                black_box(total)
            })
        });
        group.bench_function("static_aabb_search", |b| {
            let mut stack = Vec::new();
            b.iter(|| {
                let mut total = 0usize;
                for q in &queries {
                    total += static_aabb
                        .query_with_stack(q[0], q[1], q[2], q[3], &mut stack)
                        .len();
                }
                black_box(total)
            })
        });
        group.bench_function("geo_index_search", |b| {
            b.iter(|| {
                let mut total = 0usize;
                for q in &queries {
                    total += geo.search(q[0], q[1], q[2], q[3]).len();
                }
                black_box(total)
            })
        });
        group.bench_function("index_search_with", |b| {
            let mut workspace = packed_spatial_index::SearchWorkspace::new();
            b.iter(|| {
                let mut total = 0usize;
                for q in &queries {
                    total += index.search_with(to_bounds(q), &mut workspace).len();
                }
                black_box(total)
            })
        });
        group.bench_function("simd_search_with", |b| {
            let mut workspace = packed_spatial_index::SearchWorkspace::new();
            b.iter(|| {
                let mut total = 0usize;
                for q in &queries {
                    total += simd.search_with(to_bounds(q), &mut workspace).len();
                }
                black_box(total)
            })
        });
        group.finish();
    }
}

fn bench_persistence(c: &mut Criterion) {
    let n = 100_000usize;
    let boxes = gen_boxes(n, 0xF6B);
    let flatgeobuf = build_flatgeobuf(&boxes);
    let index = build_index(&boxes, false);
    let index_bytes = index.to_bytes();
    let simd = build_simd_index(&boxes);

    let mut flatgeobuf_bytes = Vec::new();
    flatgeobuf.stream_write(&mut flatgeobuf_bytes).unwrap();

    let mut group = c.benchmark_group("flatgeobuf_persistence");
    group.throughput(Throughput::Bytes(flatgeobuf_bytes.len() as u64));
    group.bench_function("flatgeobuf_stream_write", |b| {
        let mut out = Vec::with_capacity(flatgeobuf_bytes.len());
        b.iter(|| {
            out.clear();
            flatgeobuf.stream_write(&mut out).unwrap();
            black_box(out.len())
        })
    });
    group.bench_function("flatgeobuf_from_buf", |b| {
        b.iter(|| {
            black_box(
                PackedRTree::from_buf(Cursor::new(&flatgeobuf_bytes), n, NODE_SIZE as u16).unwrap(),
            )
        })
    });

    group.throughput(Throughput::Bytes(index_bytes.len() as u64));
    group.bench_function("index_to_bytes", |b| b.iter(|| black_box(index.to_bytes())));
    // Buffer-reusing path, the fair counterpart to FlatGeobuf's `stream_write` into a
    // reused `Vec` (both avoid re-allocating the output buffer each call).
    group.bench_function("index_to_bytes_into", |b| {
        let mut out = Vec::with_capacity(index_bytes.len());
        b.iter(|| {
            index.to_bytes_into(&mut out);
            black_box(out.len())
        })
    });
    group.bench_function("index_from_bytes_owned", |b| {
        b.iter(|| black_box(Index2D::from_bytes(&index_bytes).unwrap()))
    });
    group.bench_function("simd_to_bytes", |b| b.iter(|| black_box(simd.to_bytes())));
    group.bench_function("simd_to_bytes_into", |b| {
        let mut out = Vec::with_capacity(index_bytes.len());
        b.iter(|| {
            simd.to_bytes_into(&mut out);
            black_box(out.len())
        })
    });
    group.bench_function("simd_from_bytes_owned", |b| {
        b.iter(|| black_box(packed_spatial_index::SimdIndex2D::from_bytes(&index_bytes).unwrap()))
    });
    group.bench_function("index_from_bytes_view", |b| {
        b.iter(|| black_box(Index2DView::from_bytes(&index_bytes).unwrap()))
    });
    group.finish();
}

criterion_group! {
    name = benches;
    config = pin::criterion();
    targets = bench_build, bench_search, bench_persistence
}
#[path = "support/pin.rs"]
mod pin;

fn main() {
    pin::pin_from_env();
    benches();
    criterion::Criterion::default()
        .configure_from_args()
        .final_summary();
}
