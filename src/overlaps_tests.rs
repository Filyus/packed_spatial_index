#[cfg(test)]
mod tests {
    use std::ops::ControlFlow;

    use crate::geometry::{Overlaps2D, Overlaps3D};
    use crate::polygon::ConvexPolygon2D;
    use crate::triangle::Triangle2D;
    use crate::{Box2D, Box3D, Frustum3D, Index2DBuilder, Index3DBuilder, SearchWorkspace};

    fn unit_cube_frustum() -> Frustum3D {
        Frustum3D::from_planes([
            [1.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 2.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 2.0],
        ])
    }

    #[test]
    fn search_with_box() {
        let mut b = Index2DBuilder::new(2);
        b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
        b.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
        let index = b.finish().unwrap();

        let query = Box2D::new(0.0, 0.0, 2.0, 2.0);
        assert_eq!(index.search(query), vec![0]);
    }

    #[test]
    fn search_with_triangle() {
        let mut b = Index2DBuilder::new(2);
        b.add(Box2D::new(0.2, 0.2, 0.3, 0.3)); // inside triangle
        b.add(Box2D::new(9.0, 9.0, 9.5, 9.5)); // far away
        let index = b.finish().unwrap();

        let tri = Triangle2D::new([0.0, 0.0], [10.0, 0.0], [0.0, 10.0]);
        assert_eq!(index.search(&tri), vec![0]);
    }

    #[test]
    fn search_with_convex_polygon() {
        let mut b = Index2DBuilder::new(2);
        b.add(Box2D::new(1.0, 1.0, 2.0, 2.0)); // inside trapezoid
        b.add(Box2D::new(0.0, 5.0, 0.5, 5.5)); // in bbox but outside trapezoid
        let index = b.finish().unwrap();

        // A trapezoid (2D frustum)
        let trapezoid =
            ConvexPolygon2D::new(vec![[0.0, 0.0], [10.0, -4.0], [10.0, 8.0], [0.0, 3.0]]);
        assert_eq!(index.search(&trapezoid), vec![0]);
    }

    #[test]
    fn search_into_reuses_buffer() {
        let mut b = Index2DBuilder::new(2);
        b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
        b.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
        let index = b.finish().unwrap();

        let mut results = Vec::new();
        let tri = Triangle2D::new([0.0, 0.0], [2.0, 0.0], [0.0, 2.0]);

        index.search_into(&tri, &mut results);
        assert_eq!(results, vec![0]);

        // Buffer is cleared and reused
        let tri2 = Triangle2D::new([5.0, 5.0], [7.0, 5.0], [5.0, 7.0]);
        index.search_into(&tri2, &mut results);
        assert_eq!(results, vec![1]);
    }

    #[test]
    fn overlaps2d_trait_for_box() {
        let box1 = Box2D::new(0.0, 0.0, 1.0, 1.0);
        let box2 = Box2D::new(0.5, 0.5, 1.5, 1.5);

        assert!(box1.overlaps_box(box2));
        assert!(!box1.contains_box(box2));

        let box3 = Box2D::new(0.2, 0.2, 0.8, 0.8);
        assert!(box1.contains_box(box3));
    }

    #[test]
    fn overlaps2d_trait_for_triangle() {
        let tri = Triangle2D::new([0.0, 0.0], [2.0, 0.0], [0.0, 2.0]);
        let bx = Box2D::new(0.5, 0.5, 1.5, 1.5);

        assert!(tri.overlaps_box(bx));
    }

    #[test]
    fn overlaps2d_trait_for_convex_polygon() {
        let poly = ConvexPolygon2D::new(vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]);
        let bx = Box2D::new(0.5, 0.5, 1.5, 1.5);
        assert!(poly.overlaps_box(bx));

        let inner_box = Box2D::new(0.5, 0.5, 1.5, 1.5);
        assert!(poly.contains_box(inner_box));
    }

    #[test]
    fn any_and_visit_short_circuit() {
        let mut b = Index2DBuilder::new(3);
        b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
        b.add(Box2D::new(0.5, 0.5, 1.5, 1.5));
        b.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
        let index = b.finish().unwrap();

        let query = Triangle2D::new([0.0, 0.0], [2.0, 0.0], [0.0, 2.0]);
        assert!(index.any(&query));
        assert_eq!(index.first(&query), Some(0));

        let mut visited = Vec::new();
        let stopped = index.visit(&query, |i| {
            visited.push(i);
            ControlFlow::Break(i)
        });
        assert_eq!(stopped, ControlFlow::Break(0));
        assert_eq!(visited, vec![0]);
    }

    #[test]
    fn search_with_reuses_workspace() {
        let mut b = Index2DBuilder::new(2);
        b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
        b.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
        let index = b.finish().unwrap();

        let mut workspace = SearchWorkspace::new();
        let query = Triangle2D::new([0.0, 0.0], [2.0, 0.0], [0.0, 2.0]);
        let hits = index.search_with(&query, &mut workspace);
        assert_eq!(hits, &[0]);
        assert_eq!(workspace.results(), &[0]);
    }

    #[test]
    fn search_iter_accepts_region_query() {
        let mut b = Index2DBuilder::new(2);
        b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
        b.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
        let index = b.finish().unwrap();

        let query = Triangle2D::new([0.0, 0.0], [2.0, 0.0], [0.0, 2.0]);
        let hits: Vec<_> = index.search_iter(&query).collect();
        assert_eq!(hits, vec![0]);
    }

    #[test]
    fn view_search_works() {
        let mut b = Index2DBuilder::new(2);
        b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
        b.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
        let bytes = b.finish().unwrap().to_bytes();

        let view = crate::Index2DView::from_bytes(&bytes).unwrap();
        let tri = Triangle2D::new([0.0, 0.0], [2.0, 0.0], [0.0, 2.0]);

        assert_eq!(view.search(&tri), vec![0]);
    }

    #[test]
    fn view_search_into_works() {
        let mut b = Index2DBuilder::new(2);
        b.add(Box2D::new(0.0, 0.0, 1.0, 1.0));
        b.add(Box2D::new(5.0, 5.0, 6.0, 6.0));
        let bytes = b.finish().unwrap().to_bytes();

        let view = crate::Index2DView::from_bytes(&bytes).unwrap();
        let tri = Triangle2D::new([0.0, 0.0], [2.0, 0.0], [0.0, 2.0]);

        let mut results = Vec::new();
        view.search_into(&tri, &mut results);
        assert_eq!(results, vec![0]);
    }

    #[test]
    fn search_3d_with_box() {
        let mut b = Index3DBuilder::new(2);
        b.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
        b.add(Box3D::new(5.0, 5.0, 5.0, 6.0, 6.0, 6.0));
        let index = b.finish().unwrap();

        let query = Box3D::new(0.0, 0.0, 0.0, 2.0, 2.0, 2.0);
        assert_eq!(index.search(query), vec![0]);
    }

    #[test]
    fn search_3d_with_frustum() {
        let mut b = Index3DBuilder::new(2);
        b.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
        b.add(Box3D::new(5.0, 5.0, 5.0, 6.0, 6.0, 6.0));
        let index = b.finish().unwrap();

        let frustum = unit_cube_frustum();
        assert_eq!(index.search(&frustum), vec![0]);
    }

    #[test]
    fn search_into_3d_reuses_buffer() {
        let mut b = Index3DBuilder::new(2);
        b.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
        b.add(Box3D::new(5.0, 5.0, 5.0, 6.0, 6.0, 6.0));
        let index = b.finish().unwrap();

        let mut results = Vec::new();
        index.search_into(&unit_cube_frustum(), &mut results);
        assert_eq!(results, vec![0]);

        let query = Box3D::new(4.0, 4.0, 4.0, 7.0, 7.0, 7.0);
        index.search_into(query, &mut results);
        assert_eq!(results, vec![1]);
    }

    #[test]
    fn overlaps3d_trait_for_box_and_frustum() {
        let box1 = Box3D::new(0.0, 0.0, 0.0, 2.0, 2.0, 2.0);
        let box2 = Box3D::new(1.0, 1.0, 1.0, 3.0, 3.0, 3.0);
        let box3 = Box3D::new(0.5, 0.5, 0.5, 1.5, 1.5, 1.5);

        assert!(box1.overlaps_box(box2));
        assert!(!box1.contains_box(box2));
        assert!(box1.contains_box(box3));

        let frustum = unit_cube_frustum();
        assert!(frustum.overlaps_box(box3));
        assert!(frustum.contains_box(box3));
    }

    #[test]
    fn any_and_visit_3d_short_circuit() {
        let mut b = Index3DBuilder::new(3);
        b.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
        b.add(Box3D::new(0.5, 0.5, 0.5, 1.5, 1.5, 1.5));
        b.add(Box3D::new(5.0, 5.0, 5.0, 6.0, 6.0, 6.0));
        let index = b.finish().unwrap();

        let query = unit_cube_frustum();
        assert!(index.any(&query));
        assert_eq!(index.first(&query), Some(0));

        let mut visited = Vec::new();
        let stopped = index.visit(&query, |i| {
            visited.push(i);
            ControlFlow::Break(i)
        });
        assert_eq!(stopped, ControlFlow::Break(0));
        assert_eq!(visited, vec![0]);
    }

    #[test]
    fn search_iter_3d_accepts_region_query() {
        let mut b = Index3DBuilder::new(2);
        b.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
        b.add(Box3D::new(5.0, 5.0, 5.0, 6.0, 6.0, 6.0));
        let index = b.finish().unwrap();

        let query = unit_cube_frustum();
        let hits: Vec<_> = index.search_iter(&query).collect();
        assert_eq!(hits, vec![0]);
    }

    #[test]
    fn view_search_3d_works() {
        let mut b = Index3DBuilder::new(2);
        b.add(Box3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0));
        b.add(Box3D::new(5.0, 5.0, 5.0, 6.0, 6.0, 6.0));
        let bytes = b.finish().unwrap().to_bytes();

        let view = crate::Index3DView::from_bytes(&bytes).unwrap();
        let query = unit_cube_frustum();
        assert_eq!(view.search(&query), vec![0]);

        let mut results = Vec::new();
        view.search_into(&query, &mut results);
        assert_eq!(results, vec![0]);
        assert!(view.any(&query));
        assert_eq!(view.first(&query), Some(0));

        let mut workspace = SearchWorkspace::new();
        assert_eq!(view.search_with(&query, &mut workspace), &[0]);
    }

    #[test]
    fn search_region_each_covered_2d_all_frontends() {
        let mut boxes = Vec::new();
        for gy in 0..12 {
            for gx in 0..12 {
                let x = gx as f64 * 10.0;
                let y = gy as f64 * 10.0;
                boxes.push(Box2D::new(x, y, x + 4.0, y + 4.0));
            }
        }
        let mut b = Index2DBuilder::new(boxes.len()).node_size(4);
        for &bx in &boxes {
            b.add(bx);
        }
        let index = b.finish().unwrap();
        let bytes = index.to_bytes();
        let view = crate::Index2DView::from_bytes(&bytes).unwrap();

        let partial = Box2D::new(15.0, 15.0, 95.0, 95.0);
        let full = Box2D::new(-10.0, -10.0, 200.0, 200.0);

        let check =
            |visited: Vec<(usize, bool)>, expected: &[usize], q: Box2D, expect_all: bool| {
                let ids: Vec<usize> = visited.iter().map(|&(i, _)| i).collect();
                assert_eq!(ids, expected);
                let covered_count = visited.iter().filter(|&&(_, c)| c).count();
                assert!(covered_count > 0, "expected at least one covered subtree");
                if expect_all {
                    assert_eq!(covered_count, expected.len());
                }
                for &(id, covered) in &visited {
                    if covered {
                        assert!(q.contains_box(boxes[id]));
                    }
                }
            };

        for (q, expect_all) in [(partial, false), (full, true)] {
            let expected = index.search(q);

            let mut out = Vec::new();
            let _ = index.search_region_each_covered(q, |i, c| {
                out.push((i, c));
                ControlFlow::<()>::Continue(())
            });
            check(out, &expected, q, expect_all);

            let mut out = Vec::new();
            let _ = view.search_region_each_covered(q, |i, c| {
                out.push((i, c));
                ControlFlow::<()>::Continue(())
            });
            check(out, &expected, q, expect_all);

            #[cfg(feature = "simd")]
            {
                let mut sb = Index2DBuilder::new(boxes.len()).node_size(4);
                for &bx in &boxes {
                    sb.add(bx);
                }
                let simd = sb.finish_simd().unwrap();
                let sbytes = simd.to_bytes();
                let sview = crate::SimdIndex2DView::from_bytes(&sbytes).unwrap();

                let mut out = Vec::new();
                let _ = simd.search_region_each_covered(q, |i, c| {
                    out.push((i, c));
                    ControlFlow::<()>::Continue(())
                });
                check(out, &expected, q, expect_all);

                let mut out = Vec::new();
                let _ = sview.search_region_each_covered(q, |i, c| {
                    out.push((i, c));
                    ControlFlow::<()>::Continue(())
                });
                check(out, &expected, q, expect_all);
            }

            #[cfg(feature = "f32-storage")]
            {
                let mut fb = Index2DBuilder::new(boxes.len()).node_size(4);
                for &bx in &boxes {
                    fb.add(bx);
                }
                let f32_idx = fb.finish_f32().unwrap();

                let mut out = Vec::new();
                let _ = f32_idx.search_region_each_covered(q, |i, c| {
                    out.push((i, c));
                    ControlFlow::<()>::Continue(())
                });
                check(out, &expected, q, expect_all);

                #[cfg(feature = "simd")]
                {
                    let mut sfb = Index2DBuilder::new(boxes.len()).node_size(4);
                    for &bx in &boxes {
                        sfb.add(bx);
                    }
                    let sf32 = sfb.finish_simd_f32().unwrap();
                    let sfbytes = sf32.to_bytes();
                    let sfview = crate::SimdIndex2DF32View::from_bytes(&sfbytes).unwrap();

                    let mut out = Vec::new();
                    let _ = sf32.search_region_each_covered(q, |i, c| {
                        out.push((i, c));
                        ControlFlow::<()>::Continue(())
                    });
                    check(out, &expected, q, expect_all);

                    let mut out = Vec::new();
                    let _ = sfview.search_region_each_covered(q, |i, c| {
                        out.push((i, c));
                        ControlFlow::<()>::Continue(())
                    });
                    check(out, &expected, q, expect_all);
                }
            }
        }

        // Early exit via ControlFlow::Break inside covered subtree and root.
        let mut seen = 0usize;
        let stopped = index.search_region_each_covered(full, |i, c| {
            assert!(c);
            seen += 1;
            if seen == 5 {
                ControlFlow::Break(i)
            } else {
                ControlFlow::Continue(())
            }
        });
        assert!(matches!(stopped, ControlFlow::Break(_)));
        assert_eq!(seen, 5);
    }

    #[test]
    fn search_region_each_covered_3d_all_frontends() {
        let mut boxes = Vec::new();
        for gz in 0..5 {
            for gy in 0..5 {
                for gx in 0..5 {
                    let x = gx as f64 * 10.0;
                    let y = gy as f64 * 10.0;
                    let z = gz as f64 * 10.0;
                    boxes.push(Box3D::new(x, y, z, x + 4.0, y + 4.0, z + 4.0));
                }
            }
        }
        let mut b = Index3DBuilder::new(boxes.len()).node_size(4);
        for &bx in &boxes {
            b.add(bx);
        }
        let index = b.finish().unwrap();
        let bytes = index.to_bytes();
        let view = crate::Index3DView::from_bytes(&bytes).unwrap();

        let partial = Box3D::new(5.0, 5.0, 5.0, 38.0, 38.0, 38.0);
        let expected = index.search(partial);

        let check = |visited: Vec<(usize, bool)>| {
            let ids: Vec<usize> = visited.iter().map(|&(i, _)| i).collect();
            assert_eq!(ids, expected);
            assert!(visited.iter().any(|&(_, c)| c));
            for &(id, covered) in &visited {
                if covered {
                    assert!(partial.contains_box(boxes[id]));
                }
            }
        };

        let mut out = Vec::new();
        let _ = index.search_region_each_covered(partial, |i, c| {
            out.push((i, c));
            ControlFlow::<()>::Continue(())
        });
        check(out);

        let mut out = Vec::new();
        let _ = view.search_region_each_covered(partial, |i, c| {
            out.push((i, c));
            ControlFlow::<()>::Continue(())
        });
        check(out);

        #[cfg(feature = "simd")]
        {
            let mut sb = Index3DBuilder::new(boxes.len()).node_size(4);
            for &bx in &boxes {
                sb.add(bx);
            }
            let simd = sb.finish_simd().unwrap();
            let sbytes = simd.to_bytes();
            let sview = crate::SimdIndex3DView::from_bytes(&sbytes).unwrap();

            let mut out = Vec::new();
            let _ = simd.search_region_each_covered(partial, |i, c| {
                out.push((i, c));
                ControlFlow::<()>::Continue(())
            });
            check(out);

            let mut out = Vec::new();
            let _ = sview.search_region_each_covered(partial, |i, c| {
                out.push((i, c));
                ControlFlow::<()>::Continue(())
            });
            check(out);
        }

        #[cfg(feature = "f32-storage")]
        {
            let mut fb = Index3DBuilder::new(boxes.len()).node_size(4);
            for &bx in &boxes {
                fb.add(bx);
            }
            let f32_idx = fb.finish_f32().unwrap();

            let mut out = Vec::new();
            let _ = f32_idx.search_region_each_covered(partial, |i, c| {
                out.push((i, c));
                ControlFlow::<()>::Continue(())
            });
            check(out);

            #[cfg(feature = "simd")]
            {
                let mut sfb = Index3DBuilder::new(boxes.len()).node_size(4);
                for &bx in &boxes {
                    sfb.add(bx);
                }
                let sf32 = sfb.finish_simd_f32().unwrap();
                let sfbytes = sf32.to_bytes();
                let sfview = crate::SimdIndex3DF32View::from_bytes(&sfbytes).unwrap();

                let mut out = Vec::new();
                let _ = sf32.search_region_each_covered(partial, |i, c| {
                    out.push((i, c));
                    ControlFlow::<()>::Continue(())
                });
                check(out);

                let mut out = Vec::new();
                let _ = sfview.search_region_each_covered(partial, |i, c| {
                    out.push((i, c));
                    ControlFlow::<()>::Continue(())
                });
                check(out);
            }
        }
    }
}
