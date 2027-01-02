//! `visit_nodes`: leaf-rank ranges of subtrees on owned and view indexes, one
//! suite run in 2D and 3D.

use std::ops::Range;

use packed_spatial_index::{Box2D, Box3D};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const SIZES: [usize; 14] = [0, 1, 2, 3, 4, 5, 8, 15, 16, 17, 64, 65, 257, 1000];
const NODE_SIZES: [usize; 5] = [2, 3, 4, 16, 100];

/// Preorder sizes of every node of a packed tree, derived independently:
/// each level groups the one below in runs of `node_size`.
fn expected_preorder(n: usize, node_size: usize) -> Vec<(Range<usize>, bool)> {
    let mut levels: Vec<Vec<Range<usize>>> = vec![(0..n).map(|i| i..i + 1).collect()];
    while levels.last().unwrap().len() > 1 || levels.len() == 1 && n == 1 {
        let next = levels
            .last()
            .unwrap()
            .chunks(node_size)
            .map(|c| c[0].start..c[c.len() - 1].end)
            .collect();
        levels.push(next);
    }
    let mut all: Vec<(Range<usize>, usize)> = levels
        .into_iter()
        .enumerate()
        .flat_map(|(level, nodes)| nodes.into_iter().map(move |r| (r, level)))
        .collect();
    // Parents start where their first child does and sit on a higher level.
    all.sort_by_key(|(r, level)| (r.start, std::cmp::Reverse(*level)));
    all.into_iter().map(|(r, level)| (r, level == 0)).collect()
}

fn random_2d(rng: &mut StdRng, n: usize) -> Vec<Box2D> {
    (0..n)
        .map(|_| {
            let [x, y]: [f64; 2] = std::array::from_fn(|_| rng.random_range(0.0..1000.0));
            let [w, h]: [f64; 2] = std::array::from_fn(|_| rng.random_range(0.0..10.0));
            Box2D::new(x, y, x + w, y + h)
        })
        .collect()
}

fn random_3d(rng: &mut StdRng, n: usize) -> Vec<Box3D> {
    (0..n)
        .map(|_| {
            let [x, y, z]: [f64; 3] = std::array::from_fn(|_| rng.random_range(0.0..1000.0));
            let [w, h, d]: [f64; 3] = std::array::from_fn(|_| rng.random_range(0.0..10.0));
            Box3D::new(x, y, z, x + w, y + h, z + d)
        })
        .collect()
}

fn union_2d(a: Box2D, b: Box2D) -> Box2D {
    Box2D::new(
        a.min_x.min(b.min_x),
        a.min_y.min(b.min_y),
        a.max_x.max(b.max_x),
        a.max_y.max(b.max_y),
    )
}

fn union_3d(a: Box3D, b: Box3D) -> Box3D {
    Box3D::new(
        a.min_x.min(b.min_x),
        a.min_y.min(b.min_y),
        a.min_z.min(b.min_z),
        a.max_x.max(b.max_x),
        a.max_y.max(b.max_y),
        a.max_z.max(b.max_z),
    )
}

macro_rules! suite {
    ($dim:ident, $Box:ident, $Index:ident, $Builder:ident, $View:ident,
     $random_boxes:ident, $union:ident, $coincident:expr) => {
        mod $dim {
            use super::*;
            use packed_spatial_index::{Aggregate, NodeStep, TreeNode, $Builder, $Index, $View};
            use std::ops::ControlFlow;

            type Node = TreeNode<$Box>;
            type Visitor<'a> = &'a mut dyn FnMut(Node) -> ControlFlow<usize, NodeStep>;

            fn build(boxes: &[$Box], node_size: usize, scalars: Option<&[f64]>) -> $Index {
                let mut b = $Builder::new(boxes.len()).node_size(node_size);
                for &bx in boxes {
                    b.add(bx);
                }
                if let Some(values) = scalars {
                    b = b.aggregate_scalar(values);
                }
                b.finish().unwrap()
            }

            /// Both frontends, with and without aggregate columns, through one closure.
            fn each_frontend(
                boxes: &[$Box],
                node_size: usize,
                test: impl Fn(
                    &dyn Fn(Visitor<'_>) -> ControlFlow<usize>,
                    &dyn Fn(Range<usize>) -> Vec<usize>,
                ),
            ) {
                let scalars: Vec<f64> = (0..boxes.len()).map(|i| i as f64).collect();
                for columns in [None, Some(&scalars[..])] {
                    let index = build(boxes, node_size, columns);
                    test(&|v| index.visit_nodes(v), &|r| {
                        index.leaf_order()[r].to_vec()
                    });
                    let bytes = index.to_bytes();
                    let view = $View::from_bytes(&bytes).unwrap();
                    test(&|v| view.visit_nodes(v), &|r| view.leaf_ids(r).collect());
                }
            }

            #[test]
            fn full_descent_lists_every_node_with_its_exact_range() {
                let mut rng = StdRng::seed_from_u64(1357);
                for n in SIZES {
                    let boxes = $random_boxes(&mut rng, n);
                    for node_size in NODE_SIZES {
                        each_frontend(&boxes, node_size, |walk, ids| {
                            let mut nodes = Vec::new();
                            let end = walk(&mut |node| {
                                nodes.push(node);
                                ControlFlow::Continue(NodeStep::Descend)
                            });
                            assert!(end.is_continue());
                            let got: Vec<_> = nodes
                                .iter()
                                .map(|x| (x.leaves.clone(), x.is_leaf))
                                .collect();
                            if n == 0 {
                                assert!(got.is_empty());
                                return;
                            }
                            assert_eq!(got, expected_preorder(n, node_size), "{n} / {node_size}");
                            for node in nodes {
                                let items = ids(node.leaves.clone());
                                assert_eq!(
                                    node.bounds,
                                    items.iter().map(|&i| boxes[i]).reduce($union).unwrap()
                                );
                            }
                        });
                    }
                }
            }

            #[test]
            fn skipped_ranges_and_leaves_tile_the_order_without_repeats() {
                let mut rng = StdRng::seed_from_u64(7);
                for n in SIZES {
                    // Coincident boxes: nothing but the range tells the nodes apart.
                    for boxes in [$random_boxes(&mut rng, n), vec![$coincident; n]] {
                        for node_size in NODE_SIZES {
                            let seed: u64 = rng.random();
                            each_frontend(&boxes, node_size, |walk, ids| {
                                let mut coin = StdRng::seed_from_u64(seed);
                                let mut next = 0;
                                let mut items = Vec::new();
                                let _ = walk(&mut |node| {
                                    // Every visited node starts where the last handled one ended.
                                    assert_eq!(node.leaves.start, next);
                                    let skip = coin.random_bool(0.3);
                                    if skip || node.is_leaf {
                                        next = node.leaves.end;
                                        items.extend(ids(node.leaves));
                                    }
                                    ControlFlow::Continue(if skip {
                                        NodeStep::Skip
                                    } else {
                                        NodeStep::Descend
                                    })
                                });
                                assert_eq!(next, n);
                                items.sort_unstable();
                                assert!(items.into_iter().eq(0..n));
                            });
                        }
                    }
                }
            }

            #[test]
            fn break_stops_at_once_and_leaves_the_index_reusable() {
                let boxes = $random_boxes(&mut StdRng::seed_from_u64(3), 257);
                for node_size in NODE_SIZES {
                    each_frontend(&boxes, node_size, |walk, _| {
                        let total = expected_preorder(boxes.len(), node_size).len();
                        for stop in [1, 2, total / 2, total] {
                            let mut seen = 0;
                            let end = walk(&mut |_| {
                                seen += 1;
                                if seen == stop {
                                    ControlFlow::Break(seen)
                                } else {
                                    ControlFlow::Continue(NodeStep::Descend)
                                }
                            });
                            assert_eq!(end, ControlFlow::Break(stop));
                            assert_eq!(seen, stop);
                        }
                    });
                }
            }

            #[test]
            fn a_query_inside_the_visitor_does_not_disturb_the_walk() {
                let boxes = $random_boxes(&mut StdRng::seed_from_u64(4), 257);
                let index = build(&boxes, 4, None);
                let mut leaves = 0;
                let _: ControlFlow<()> = index.visit_nodes(|node| {
                    assert_eq!(index.count(node.bounds), index.search(node.bounds).len());
                    leaves += usize::from(node.is_leaf);
                    ControlFlow::Continue(NodeStep::Descend)
                });
                assert_eq!(leaves, boxes.len());
            }

            #[test]
            fn aggregates_match_a_fold_over_the_range() {
                let mut rng = StdRng::seed_from_u64(5);
                for n in SIZES {
                    let boxes = $random_boxes(&mut rng, n);
                    // Integers, so that sums are exact in any order.
                    let values: Vec<f64> = (0..n)
                        .map(|_| rng.random_range(-50i32..50) as f64)
                        .collect();
                    for node_size in NODE_SIZES {
                        assert!(
                            build(&boxes, node_size, None)
                                .visit_nodes_with_aggregates(|_, _| ControlFlow::<(), _>::Continue(
                                    NodeStep::Skip
                                ))
                                .is_none()
                        );
                        let index = build(&boxes, node_size, Some(&values));
                        let bytes = index.to_bytes();
                        let view = $View::from_bytes(&bytes).unwrap();
                        let check = |node: Node, a: Aggregate| {
                            let of = || {
                                index.leaf_order()[node.leaves.clone()]
                                    .iter()
                                    .map(|&i| values[i])
                            };
                            assert_eq!(a.count, node.leaves.len() as u64);
                            assert_eq!(a.sum, Some(of().sum()));
                            assert_eq!(a.min, of().reduce(f64::min));
                            assert_eq!(a.max, of().reduce(f64::max));
                            assert_eq!(a.mask, None);
                            ControlFlow::<(), _>::Continue(NodeStep::Descend)
                        };
                        // An empty index keeps its columns but has nothing to visit.
                        assert!(index.visit_nodes_with_aggregates(check).is_some());
                        assert!(view.visit_nodes_with_aggregates(check).is_some());
                    }
                }
            }

            #[test]
            fn view_leaf_ids_match_the_owned_order_and_reject_bad_ranges() {
                let boxes = $random_boxes(&mut StdRng::seed_from_u64(6), 65);
                let index = build(&boxes, 4, None);
                let bytes = index.to_bytes();
                let view = $View::from_bytes(&bytes).unwrap();
                assert!(view.leaf_ids(0..65).eq(index.leaf_order().iter().copied()));
                assert_eq!(view.leaf_ids(65..65).len(), 0);
                assert!(std::panic::catch_unwind(|| view.leaf_ids(60..66).len()).is_err());
            }
        }
    };
}

suite!(
    two_d,
    Box2D,
    Index2D,
    Index2DBuilder,
    Index2DView,
    random_2d,
    union_2d,
    Box2D::new(1.0, 2.0, 4.0, 5.0)
);
suite!(
    three_d,
    Box3D,
    Index3D,
    Index3DBuilder,
    Index3DView,
    random_3d,
    union_3d,
    Box3D::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
);
