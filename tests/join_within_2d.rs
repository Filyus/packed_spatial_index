use std::collections::BTreeSet;
use std::ops::ControlFlow;

use packed_spatial_index::{Box2D, Index2D, Index2DBuilder, Index2DView};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn random_boxes(rng: &mut StdRng, count: usize, extent: f64, max_size: f64) -> Vec<Box2D> {
    (0..count)
        .map(|_| {
            let x: f64 = rng.random_range(0.0..extent);
            let y: f64 = rng.random_range(0.0..extent);
            let w: f64 = rng.random_range(0.0..max_size);
            let h: f64 = rng.random_range(0.0..max_size);
            Box2D::new(x, y, x + w, y + h)
        })
        .collect()
}

fn build(boxes: &[Box2D]) -> Index2D {
    let mut builder = Index2DBuilder::new(boxes.len());
    for &b in boxes {
        builder.add(b);
    }
    builder.finish().unwrap()
}

fn naive_within_join(a: &[Box2D], b: &[Box2D], max_distance: f64) -> BTreeSet<(usize, usize)> {
    let mut out = BTreeSet::new();
    for (i, box_a) in a.iter().enumerate() {
        for (j, box_b) in b.iter().enumerate() {
            if box_a.distance_to_box(*box_b) <= max_distance {
                out.insert((i, j));
            }
        }
    }
    out
}

fn naive_self_within_join(boxes: &[Box2D], max_distance: f64) -> BTreeSet<(usize, usize)> {
    let mut out = BTreeSet::new();
    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            if boxes[i].distance_to_box(boxes[j]) <= max_distance {
                out.insert((i, j));
            }
        }
    }
    out
}

fn naive_anti_join(a: &[Box2D], b: &[Box2D], max_distance: f64) -> BTreeSet<usize> {
    let paired: BTreeSet<usize> = naive_within_join(a, b, max_distance)
        .into_iter()
        .map(|(i, _)| i)
        .collect();
    (0..a.len()).filter(|i| !paired.contains(i)).collect()
}

fn sorted_ids(mut ids: Vec<usize>) -> Vec<usize> {
    ids.sort_unstable();
    ids
}

/// Components of the max_distance-proximity graph over brute-force pairs, labeled
/// by smallest member id.
fn naive_components(boxes: &[Box2D], max_distance: f64) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..boxes.len()).collect();
    fn find(parent: &[usize], mut x: usize) -> usize {
        while parent[x] != x {
            x = parent[x];
        }
        x
    }
    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            if boxes[i].distance_to_box(boxes[j]) <= max_distance {
                let (ra, rb) = (find(&parent, i), find(&parent, j));
                if ra < rb {
                    parent[rb] = ra;
                } else if rb < ra {
                    parent[ra] = rb;
                }
            }
        }
    }
    (0..boxes.len()).map(|x| find(&parent, x)).collect()
}

fn normalized(pairs: Vec<(usize, usize)>) -> BTreeSet<(usize, usize)> {
    let normalized: BTreeSet<_> = pairs.iter().map(|&(i, j)| (i.min(j), i.max(j))).collect();
    assert_eq!(normalized.len(), pairs.len(), "duplicate pairs reported");
    normalized
}

#[test]
fn join_within_matches_naive_pairs() {
    let mut rng = StdRng::seed_from_u64(111);
    for (n, m, max_size, max_distance) in [
        (0, 7, 4.0, 2.0),
        (1, 1, 4.0, 0.0),
        (37, 5, 8.0, 5.0),
        (400, 300, 3.0, 1.0),
        (400, 300, 3.0, 6.0),
    ] {
        let boxes_a = random_boxes(&mut rng, n, 100.0, max_size);
        let boxes_b = random_boxes(&mut rng, m, 100.0, max_size);
        let a = build(&boxes_a);
        let b = build(&boxes_b);

        let expected = naive_within_join(&boxes_a, &boxes_b, max_distance);
        let actual: BTreeSet<_> = a.join_within(&b, max_distance).into_iter().collect();
        assert_eq!(
            a.join_within(&b, max_distance).len(),
            expected.len(),
            "duplicate pairs reported (n={n} m={m} eps={max_distance})"
        );
        assert_eq!(actual, expected, "n={n} m={m} eps={max_distance}");
    }
}

#[test]
fn pairs_within_matches_naive_enumeration() {
    let mut rng = StdRng::seed_from_u64(222);
    for (n, max_size, max_distance) in [
        (0, 4.0, 2.0),
        (1, 4.0, 2.0),
        (33, 8.0, 4.0),
        (600, 2.5, 1.5),
    ] {
        let boxes = random_boxes(&mut rng, n, 100.0, max_size);
        let index = build(&boxes);

        let expected = naive_self_within_join(&boxes, max_distance);
        assert_eq!(
            normalized(index.pairs_within(max_distance)),
            expected,
            "n={n} eps={max_distance}"
        );
    }
}

#[test]
fn max_distance_zero_equals_overlap_join() {
    let mut rng = StdRng::seed_from_u64(333);
    let boxes_a = random_boxes(&mut rng, 250, 100.0, 6.0);
    let boxes_b = random_boxes(&mut rng, 200, 100.0, 6.0);
    let a = build(&boxes_a);
    let b = build(&boxes_b);

    let joined: BTreeSet<_> = a.join(&b).into_iter().collect();
    let joined_at_zero: BTreeSet<_> = a.join_within(&b, 0.0).into_iter().collect();
    assert_eq!(joined, joined_at_zero);

    let overlapping_pairs = normalized(a.pairs());
    let pairs_at_zero = normalized(a.pairs_within(0.0));
    assert_eq!(overlapping_pairs, pairs_at_zero);
}

#[test]
fn max_distance_boundary_is_inclusive() {
    // Exactly max_distance apart on x, overlapping spans on y.
    let a = build(&[Box2D::new(0.0, 0.0, 1.0, 1.0)]);
    let b = build(&[Box2D::new(3.0, 0.0, 4.0, 1.0)]);
    assert_eq!(a.join_within(&b, 2.0), vec![(0, 0)]);
    assert!(a.join_within(&b, 1.999_999).is_empty());
}

#[test]
fn max_distance_invalid_matches_nothing() {
    let mut rng = StdRng::seed_from_u64(444);
    let boxes = random_boxes(&mut rng, 40, 50.0, 4.0);
    let a = build(&boxes);
    let b = build(&random_boxes(&mut rng, 30, 50.0, 4.0));

    for max_distance in [-1.0, f64::NAN] {
        assert!(a.join_within(&b, max_distance).is_empty());
        assert!(a.pairs_within(max_distance).is_empty());
        // The anti-join flips it around: nothing is within the bound, so
        // every item of `a` is reported, and every item is its own component.
        assert_eq!(
            a.anti_join_within(&b, max_distance).len(),
            boxes.len(),
            "eps={max_distance}"
        );
        assert_eq!(
            a.pairs_within_components(max_distance),
            (0..boxes.len()).collect::<Vec<_>>(),
            "eps={max_distance}"
        );
    }
}

#[test]
fn max_distance_huge_reports_every_pair() {
    let mut rng = StdRng::seed_from_u64(555);
    let boxes_a = random_boxes(&mut rng, 12, 50.0, 3.0);
    let boxes_b = random_boxes(&mut rng, 9, 50.0, 3.0);
    let a = build(&boxes_a);
    let b = build(&boxes_b);

    assert_eq!(a.join_within(&b, 1.0e9).len(), 12 * 9);
    assert_eq!(a.pairs_within(1.0e9).len(), 12 * 11 / 2);
}

#[test]
fn join_within_with_supports_early_exit() {
    let mut rng = StdRng::seed_from_u64(666);
    let boxes = random_boxes(&mut rng, 400, 60.0, 6.0);
    let index = build(&boxes);

    let total = index.pairs_within(5.0).len();
    assert!(total > 10, "test needs a pair-rich input, got {total}");

    let mut seen = 0usize;
    let flow = index.pairs_within_each(5.0, |_, _| {
        seen += 1;
        if seen == 10 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    });
    assert_eq!(flow, ControlFlow::Break(()));
    assert_eq!(seen, 10);
}

#[test]
fn within_components_match_naive_union_find() {
    let mut rng = StdRng::seed_from_u64(777);
    for (max_size, max_distance) in [(8.0, 2.0), (8.0, 5.0), (20.0, 10.0)] {
        let boxes = random_boxes(&mut rng, 300, 100.0, max_size);
        let index = build(&boxes);
        assert_eq!(
            index.pairs_within_components(max_distance),
            naive_components(&boxes, max_distance),
            "max_size={max_size} eps={max_distance}"
        );
    }
}

#[test]
fn within_chain_is_one_component() {
    // Distance proximity is not transitive: 0--1--2 form a chain of 1.0 gaps
    // while the ends are 2.0 apart. All three still land in one component,
    // labeled by its smallest member.
    let boxes = [
        Box2D::new(0.0, 0.0, 1.0, 1.0),
        Box2D::new(2.0, 0.0, 3.0, 1.0),
        Box2D::new(4.0, 0.0, 5.0, 1.0),
    ];
    let index = build(&boxes);
    assert_eq!(index.pairs_within_components(1.0), vec![0, 0, 0]);
    // Queried against itself every item pairs with itself at distance zero,
    // so the anti-join is empty; isolation is a components question.
    assert!(index.anti_join_within(&index, 1.0).is_empty());
}

#[test]
fn anti_join_within_matches_naive() {
    let mut rng = StdRng::seed_from_u64(888);
    for max_distance in [0.5, 3.0, 10.0] {
        let boxes_a = random_boxes(&mut rng, 250, 100.0, 5.0);
        let boxes_b = random_boxes(&mut rng, 180, 100.0, 5.0);
        let a = build(&boxes_a);
        let b = build(&boxes_b);
        assert_eq!(
            sorted_ids(a.anti_join_within(&b, max_distance)),
            naive_anti_join(&boxes_a, &boxes_b, max_distance)
                .into_iter()
                .collect::<Vec<_>>(),
            "eps={max_distance}"
        );
    }
}

#[test]
fn anti_join_within_each_reuses_stack_across_hits_and_misses() {
    let boxes: Vec<_> = (0..64)
        .map(|i| {
            let x = f64::from(i * 4);
            Box2D::new(x, 0., x + 1., 1.)
        })
        .collect();
    let a = build(&boxes);
    let empty = build(&[]);
    let disjoint = build(&[Box2D::new(-100., 0., -99., 1.)]);
    let mut builder = Index2DBuilder::new(64).node_size(4);
    // Overlapping internal nodes leave pending entries on a successful descent.
    for _ in 0..64 {
        builder.add(boxes[0]);
    }
    let b = builder.finish().unwrap();
    let order = a.anti_join_within(&empty, 0.);
    assert_eq!(order.len(), 64);
    assert_eq!(a.anti_join_within(&disjoint, 0.), order);
    assert!(empty.anti_join_within(&b, 0.).is_empty());

    let expected: Vec<_> = order.into_iter().filter(|&id| id != 0).collect();
    let mut seen = Vec::new();
    let result = a.anti_join_within_each(&b, 0., |id| {
        seen.push(id);
        if seen.len() == 3 {
            ControlFlow::Break(id)
        } else {
            ControlFlow::Continue(())
        }
    });
    assert_eq!(seen, expected[..3]);
    assert_eq!(result, ControlFlow::Break(expected[2]));
    assert_eq!(a.anti_join_within(&b, 0.), expected);
}

#[test]
fn view_within_family_matches_owned() {
    let mut rng = StdRng::seed_from_u64(999);
    let boxes_a = random_boxes(&mut rng, 250, 100.0, 6.0);
    let boxes_b = random_boxes(&mut rng, 180, 100.0, 6.0);
    let a = build(&boxes_a);
    let b = build(&boxes_b);
    let bytes_a = a.to_bytes();
    let bytes_b = b.to_bytes();
    let view_a = Index2DView::from_bytes(&bytes_a).unwrap();
    let view_b = Index2DView::from_bytes(&bytes_b).unwrap();

    for max_distance in [0.0, 2.5] {
        let owned: BTreeSet<_> = a.join_within(&b, max_distance).into_iter().collect();
        let viewed: BTreeSet<_> = view_a
            .join_within(&view_b, max_distance)
            .into_iter()
            .collect();
        assert_eq!(owned, viewed, "eps={max_distance}");
        assert_eq!(
            normalized(view_a.pairs_within(max_distance)),
            normalized(a.pairs_within(max_distance)),
            "eps={max_distance}"
        );
        assert_eq!(
            view_a.anti_join_within(&view_b, max_distance),
            a.anti_join_within(&b, max_distance),
            "eps={max_distance}"
        );
    }
    assert_eq!(
        view_a.pairs_within_components(3.0),
        a.pairs_within_components(3.0)
    );
}

#[cfg(feature = "simd")]
mod simd {
    use super::*;
    use packed_spatial_index::SimdIndex2DView;

    fn build_simd(boxes: &[Box2D]) -> packed_spatial_index::SimdIndex2D {
        let mut builder = Index2DBuilder::new(boxes.len());
        for &b in boxes {
            builder.add(b);
        }
        builder.finish_simd().unwrap()
    }

    #[test]
    fn simd_within_family_matches_naive() {
        let mut rng = StdRng::seed_from_u64(1010);
        for max_distance in [0.0, 1.5, 5.0] {
            let boxes_a = random_boxes(&mut rng, 450, 100.0, 4.0);
            let boxes_b = random_boxes(&mut rng, 350, 100.0, 4.0);
            let a = build_simd(&boxes_a);
            let b = build_simd(&boxes_b);

            let expected = naive_within_join(&boxes_a, &boxes_b, max_distance);
            let actual: BTreeSet<_> = a.join_within(&b, max_distance).into_iter().collect();
            assert_eq!(actual, expected, "eps={max_distance}");

            let expected_self = naive_self_within_join(&boxes_a, max_distance);
            assert_eq!(normalized(a.pairs_within(max_distance)), expected_self);

            assert_eq!(
                sorted_ids(a.anti_join_within(&b, max_distance)),
                naive_anti_join(&boxes_a, &boxes_b, max_distance)
                    .into_iter()
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                a.pairs_within_components(max_distance),
                naive_components(&boxes_a, max_distance),
                "eps={max_distance}"
            );
        }
    }

    #[test]
    fn simd_view_within_family_matches_owned() {
        let mut rng = StdRng::seed_from_u64(1111);
        let boxes_a = random_boxes(&mut rng, 200, 100.0, 5.0);
        let boxes_b = random_boxes(&mut rng, 240, 100.0, 5.0);
        let a = build_simd(&boxes_a);
        let b = build_simd(&boxes_b);
        let bytes_a = a.to_bytes();
        let bytes_b = b.to_bytes();
        let view_a = SimdIndex2DView::from_bytes(&bytes_a).unwrap();
        let view_b = SimdIndex2DView::from_bytes(&bytes_b).unwrap();

        for max_distance in [0.0, 3.0] {
            let owned: BTreeSet<_> = a.join_within(&b, max_distance).into_iter().collect();
            let viewed: BTreeSet<_> = view_a
                .join_within(&view_b, max_distance)
                .into_iter()
                .collect();
            assert_eq!(owned, viewed, "eps={max_distance}");
            assert_eq!(
                normalized(view_a.pairs_within(max_distance)),
                normalized(a.pairs_within(max_distance))
            );
            assert_eq!(
                view_a.anti_join_within(&view_b, max_distance),
                a.anti_join_within(&b, max_distance)
            );
        }
        assert_eq!(
            view_a.pairs_within_components(4.0),
            a.pairs_within_components(4.0)
        );
    }
}
