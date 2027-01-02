//! Taking whole subtrees by their leaf range: `visit_nodes` against the
//! workaround it replaces, where a second build stores every item's leaf rank
//! in `aggregate_scalar` and the range is rebuilt from the node's min rank and
//! count. Both arms share one predicate and must emit the same draw list.
//!
//! Objects sit on a sphere and a view takes a node as one group once it covers
//! few enough pixels. This is a model of picking a level of detail per group,
//! without meshes or an error bound.
//!
//! Run:
//!   BENCH_PIN_CORE=1 cargo bench --bench paired_visit_nodes

use std::hint::black_box;
use std::ops::{ControlFlow, Range};
use std::time::Instant;

use packed_spatial_index::{Box3D, Index3D, Index3DBuilder, NodeDecision, NodeStep};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

#[path = "support/paired.rs"]
mod paired;
#[path = "support/pin.rs"]
mod pin;

const COUNT: usize = 131_072;
const RADIUS: f64 = 200_000.0;
const FOCAL: f64 = 935.0;
const VIEWS: usize = 64;

fn direction(rng: &mut StdRng) -> [f64; 3] {
    let z: f64 = rng.random_range(-1.0..1.0);
    let (s, c) = rng.random_range(0.0..std::f64::consts::TAU).sin_cos();
    let r = (1.0 - z * z).sqrt();
    [r * c, r * s, z]
}

fn build(boxes: &[Box3D], ranks: Option<&[f64]>) -> Index3D {
    let mut b = Index3DBuilder::new(boxes.len()).node_size(16);
    for &bx in boxes {
        b.add(bx);
    }
    if let Some(r) = ranks {
        b = b.aggregate_scalar(r);
    }
    b.finish().unwrap()
}

fn ranks(index: &Index3D) -> Vec<f64> {
    let mut out = vec![0.0; index.num_items()];
    for (rank, &id) in index.leaf_order().iter().enumerate() {
        out[id] = rank as f64;
    }
    out
}

enum Test {
    Outside,
    Group,
    Open,
}

struct View {
    eye: [f64; 3],
    range: f64,
    pixels: f64,
}

impl View {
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
}

#[inline(never)]
fn by_range(index: &Index3D, view: &View, out: &mut Draws) {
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

#[inline(never)]
fn by_min_rank(index: &Index3D, view: &View, out: &mut Draws) {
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

fn main() {
    pin::pin_from_env();
    let mut rng = StdRng::seed_from_u64(1357);
    let boxes: Vec<Box3D> = (0..COUNT)
        .map(|_| {
            let r: f64 = rng.random_range(1.0..10.0);
            let [x, y, z] = direction(&mut rng).map(|v| v * (RADIUS + r));
            Box3D::new(x - r, y - r, z - r, x + r, y + r, z + r)
        })
        .collect();

    let index = build(&boxes, None);
    let ranked = build(&boxes, Some(&ranks(&index)));
    assert_eq!(index.leaf_order(), ranked.leaf_order());
    println!(
        "serialized: plain {} bytes, with ranks {} bytes",
        index.to_bytes().len(),
        ranked.to_bytes().len()
    );
    let median_ms = |f: &dyn Fn() -> Index3D| {
        let mut t: Vec<f64> = (0..9)
            .map(|_| {
                let start = Instant::now();
                black_box(f());
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        t.sort_by(f64::total_cmp);
        t[4]
    };
    println!(
        "build, median of 9: plain {:.2} ms, plain then ranked {:.2} ms",
        median_ms(&|| build(&boxes, None)),
        median_ms(&|| build(&boxes, Some(&ranks(&build(&boxes, None)))))
    );

    for (label, height, range, pixels) in [
        ("orbit, 32 px groups", RADIUS, 350_000.0, 32.0),
        ("orbit, 4 px groups", RADIUS, 350_000.0, 4.0),
        ("low, 32 px groups", 2_000.0, 30_000.0, 32.0),
    ] {
        let views: Vec<View> = (0..VIEWS)
            .map(|_| View {
                eye: direction(&mut rng).map(|v| v * (RADIUS + height)),
                range,
                pixels,
            })
            .collect();
        let (mut a, mut b) = (Draws::default(), Draws::default());
        let (mut groups, mut items, mut covered) = (0, 0, 0);
        for v in &views {
            by_range(&index, v, &mut a);
            by_min_rank(&ranked, v, &mut b);
            a.items.sort_unstable();
            b.items.sort_unstable();
            a.groups.sort_unstable_by_key(|g| (g.start, g.end));
            b.groups.sort_unstable_by_key(|g| (g.start, g.end));
            assert_eq!(a, b);
            groups += a.groups.len();
            items += a.items.len();
            covered += a.groups.iter().map(|g| g.len()).sum::<usize>();
        }
        let label = format!(
            "{label}: {} groups ({} items) + {} items per view, {VIEWS} views",
            groups / VIEWS,
            covered / VIEWS,
            items / VIEWS
        );
        fn arm<'a>(
            name: &'a str,
            tree: &'a Index3D,
            views: &'a [View],
            f: fn(&Index3D, &View, &mut Draws),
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
        paired::run(
            &label,
            &mut [
                arm("min rank", &ranked, &views, by_min_rank),
                arm("visit_nodes", &index, &views, by_range),
                arm("min rank (control)", &ranked, &views, by_min_rank),
            ],
            "min rank",
        );
    }
}
