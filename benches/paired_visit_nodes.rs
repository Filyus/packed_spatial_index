//! Taking whole subtrees by their leaf range: `visit_nodes` against the
//! workaround it replaces, where a second build stores every item's leaf rank
//! in `aggregate_scalar` and the range is rebuilt from the node's min rank and
//! count. Both arms share one predicate and must emit the same draw list.
//!
//! In 3D objects sit on a sphere, in 2D on a map. A view takes a node as one
//! group once it covers few enough pixels. This is a model of picking a level
//! of detail per group, without meshes or an error bound.
//!
//! Run:
//!   BENCH_PIN_CORE=1 cargo bench --bench paired_visit_nodes

use std::hint::black_box;
use std::ops::{ControlFlow, Range};
use std::time::Instant;

use packed_spatial_index::{
    Box2D, Box3D, Index2D, Index2DBuilder, Index3D, Index3DBuilder, NodeDecision, NodeStep,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

#[path = "support/paired.rs"]
mod paired;
#[path = "support/pin.rs"]
mod pin;

const VIEWS: usize = 64;

enum Test {
    Outside,
    Group,
    Open,
}

/// A camera over a sphere.
struct Orbit {
    eye: [f64; 3],
    range: f64,
    pixels: f64,
}

const SPHERE_ITEMS: usize = 131_072;
const RADIUS: f64 = 200_000.0;
const FOCAL: f64 = 935.0;

impl Orbit {
    #[inline]
    fn test(&self, b: Box3D) -> Test {
        let half = [b.max_x - b.min_x, b.max_y - b.min_y, b.max_z - b.min_z].map(|e| e * 0.5);
        let c = [b.min_x + half[0], b.min_y + half[1], b.min_z + half[2]];
        let radius = half.iter().map(|e| e * e).sum::<f64>().sqrt();
        let d = (0..3).map(|i| (c[i] - self.eye[i]).powi(2)).sum::<f64>();
        let near = d.sqrt() - radius;
        if near > self.range {
            Test::Outside
        } else if near > 0.0 && radius * FOCAL <= self.pixels * near {
            Test::Group
        } else {
            Test::Open
        }
    }
}

/// A map window, `limit` being the group size in map units.
struct Map {
    window: Box2D,
    limit: f64,
}

const MAP_ITEMS: usize = 1_000_000;
const EXTENT: f64 = 1_000_000.0;
const SCREEN: f64 = 1920.0;

impl Map {
    #[inline]
    fn test(&self, b: Box2D) -> Test {
        if !self.window.overlaps(b) {
            Test::Outside
        } else if (b.max_x - b.min_x).max(b.max_y - b.min_y) <= self.limit {
            Test::Group
        } else {
            Test::Open
        }
    }
}

#[derive(Default, PartialEq, Debug)]
struct Draws {
    groups: Vec<Range<u32>>,
    items: Vec<u32>,
}

impl Draws {
    fn clear(&mut self) {
        self.groups.clear();
        self.items.clear();
    }

    fn sort(&mut self) {
        self.items.sort_unstable();
        self.groups.sort_unstable_by_key(|g| (g.start, g.end));
    }
}

macro_rules! by_range {
    ($name:ident, $Index:ty, $View:ty) => {
        #[inline(never)]
        fn $name(index: &$Index, view: &$View, out: &mut Draws) {
            out.clear();
            let order = index.leaf_order();
            let _: ControlFlow<()> = index.visit_nodes(|node| {
                ControlFlow::Continue(match view.test(node.bounds) {
                    Test::Outside => NodeStep::Skip,
                    _ if node.is_leaf => {
                        out.items.push(order[node.leaves.start] as u32);
                        NodeStep::Skip
                    }
                    Test::Group => {
                        out.groups
                            .push(node.leaves.start as u32..node.leaves.end as u32);
                        NodeStep::Skip
                    }
                    Test::Open => NodeStep::Descend,
                })
            });
        }
    };
}

macro_rules! by_min_rank {
    ($name:ident, $Index:ty, $View:ty) => {
        #[inline(never)]
        fn $name(index: &$Index, view: &$View, out: &mut Draws) {
            out.clear();
            let Draws { groups, items } = out;
            let _ = index.search_with_aggregates_each(
                |b, a| match view.test(b) {
                    Test::Outside => NodeDecision::Prune,
                    _ if a.count == 1 => NodeDecision::Descend,
                    Test::Group => {
                        let start = a.min.unwrap() as u32;
                        groups.push(start..start + a.count as u32);
                        NodeDecision::Prune
                    }
                    Test::Open => NodeDecision::Descend,
                },
                |id, _| {
                    items.push(id as u32);
                    ControlFlow::<()>::Continue(())
                },
            );
        }
    };
}

by_range!(range_2d, Index2D, Map);
by_range!(range_3d, Index3D, Orbit);
by_min_rank!(min_rank_2d, Index2D, Map);
by_min_rank!(min_rank_3d, Index3D, Orbit);

fn arm<'a, I, V>(
    name: &'a str,
    tree: &'a I,
    views: &'a [V],
    f: fn(&I, &V, &mut Draws),
) -> paired::Arm<'a> {
    let mut out = Draws::default();
    paired::arm(name, move || {
        let mut n = 0;
        for v in black_box(views) {
            f(tree, v, &mut out);
            n += black_box(&out).items.len() + out.groups.len();
        }
        n
    })
}

/// Check that both indexes give one draw list, then time them.
fn compare<I, V>(
    label: &str,
    (plain, by_range): (&I, fn(&I, &V, &mut Draws)),
    (ranked, by_min_rank): (&I, fn(&I, &V, &mut Draws)),
    views: &[V],
) {
    let (mut a, mut b) = (Draws::default(), Draws::default());
    let (mut groups, mut items, mut covered) = (0, 0, 0);
    for v in views {
        by_range(plain, v, &mut a);
        by_min_rank(ranked, v, &mut b);
        a.sort();
        b.sort();
        assert_eq!(a, b);
        groups += a.groups.len();
        items += a.items.len();
        covered += a.groups.iter().map(|g| g.len()).sum::<usize>();
    }
    let n = views.len();
    let label = format!(
        "{label}: {} groups ({} items) + {} items per view, {n} views",
        groups / n,
        covered / n,
        items / n
    );
    paired::run(
        &label,
        &mut [
            arm("min rank", ranked, views, by_min_rank),
            arm("visit_nodes", plain, views, by_range),
            arm("min rank (control)", ranked, views, by_min_rank),
        ],
        "min rank",
    );
}

fn ranks(order: &[usize]) -> Vec<f64> {
    let mut out = vec![0.0; order.len()];
    for (rank, &id) in order.iter().enumerate() {
        out[id] = rank as f64;
    }
    out
}

fn median_ms<T>(f: impl Fn() -> T) -> f64 {
    let mut t: Vec<f64> = (0..9)
        .map(|_| {
            let start = Instant::now();
            black_box(f());
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[4]
}

macro_rules! pair {
    ($dim:literal, $Builder:ident, $boxes:expr) => {{
        let boxes = $boxes;
        let build = |values: Option<&[f64]>| {
            let mut b = $Builder::new(boxes.len()).node_size(16);
            for &bx in boxes {
                b.add(bx);
            }
            if let Some(v) = values {
                b = b.aggregate_scalar(v);
            }
            b.finish().unwrap()
        };
        let plain = build(None);
        let ranked = build(Some(&ranks(plain.leaf_order())));
        assert_eq!(plain.leaf_order(), ranked.leaf_order());
        println!(
            "{}, {} items: serialized plain {} bytes, with ranks {} bytes; build, median of 9, \
             plain {:.2} ms, plain then ranked {:.2} ms",
            $dim,
            boxes.len(),
            plain.to_bytes().len(),
            ranked.to_bytes().len(),
            median_ms(|| build(None)),
            median_ms(|| build(Some(&ranks(build(None).leaf_order()))))
        );
        (plain, ranked)
    }};
}

fn direction(rng: &mut StdRng) -> [f64; 3] {
    let z: f64 = rng.random_range(-1.0..1.0);
    let (s, c) = rng.random_range(0.0..std::f64::consts::TAU).sin_cos();
    let r = (1.0 - z * z).sqrt();
    [r * c, r * s, z]
}

fn sphere() {
    let mut rng = StdRng::seed_from_u64(1357);
    let boxes: Vec<Box3D> = (0..SPHERE_ITEMS)
        .map(|_| {
            let r: f64 = rng.random_range(1.0..10.0);
            let [x, y, z] = direction(&mut rng).map(|v| v * (RADIUS + r));
            Box3D::new(x - r, y - r, z - r, x + r, y + r, z + r)
        })
        .collect();
    let (plain, ranked) = pair!("3D", Index3DBuilder, &boxes);
    for (label, height, range, pixels) in [
        ("3D orbit, 32 px groups", RADIUS, 350_000.0, 32.0),
        ("3D orbit, 4 px groups", RADIUS, 350_000.0, 4.0),
        ("3D low, 32 px groups", 2_000.0, 30_000.0, 32.0),
    ] {
        let views: Vec<Orbit> = (0..VIEWS)
            .map(|_| Orbit {
                eye: direction(&mut rng).map(|v| v * (RADIUS + height)),
                range,
                pixels,
            })
            .collect();
        compare(label, (&plain, range_3d), (&ranked, min_rank_3d), &views);
    }
}

fn map() {
    let mut rng = StdRng::seed_from_u64(1361);
    let boxes: Vec<Box2D> = (0..MAP_ITEMS)
        .map(|_| {
            let [x, y]: [f64; 2] = std::array::from_fn(|_| rng.random_range(0.0..EXTENT));
            let [w, h]: [f64; 2] = std::array::from_fn(|_| rng.random_range(0.0..50.0));
            Box2D::new(x, y, x + w, y + h)
        })
        .collect();
    let (plain, ranked) = pair!("2D", Index2DBuilder, &boxes);
    for (label, side, pixels) in [
        ("2D wide window, 32 px groups", 500_000.0, 32.0),
        ("2D mid window, 8 px groups", 200_000.0, 8.0),
        ("2D close window, 32 px groups", 10_000.0, 32.0),
    ] {
        let views: Vec<Map> = (0..VIEWS)
            .map(|_| {
                let [x, y]: [f64; 2] =
                    std::array::from_fn(|_| rng.random_range(0.0..EXTENT - side));
                Map {
                    window: Box2D::new(x, y, x + side, y + side),
                    limit: pixels * side / SCREEN,
                }
            })
            .collect();
        compare(label, (&plain, range_2d), (&ranked, min_rank_2d), &views);
    }
}

fn main() {
    pin::pin_from_env();
    map();
    sphere();
}
