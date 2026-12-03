use std::ops::ControlFlow;

use crate::{
    geometry::{Box2D, Overlaps2D},
    range::search_region_each,
    traversal::SearchWorkspace,
};

use super::{Index2D, Index2DView, RegionSearch2DIter, Search2DIter};

#[doc(hidden)]
pub trait SearchQuery2D: Sized {
    type Iter<'a>: Iterator<Item = usize> + std::iter::FusedIterator
    where
        Self: 'a;

    fn search_into_index(self, index: &Index2D, out: &mut Vec<usize>);
    fn search_with_index<'a>(
        self,
        index: &Index2D,
        workspace: &'a mut SearchWorkspace,
    ) -> &'a [usize];
    fn any_index(self, index: &Index2D) -> bool;
    fn first_index(self, index: &Index2D) -> Option<usize>;
    fn visit_index<B, F>(self, index: &Index2D, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>;

    /// Count overlapping items. The default counts through [`visit_index`], which is
    /// right for region queries; `Box2D` overrides it with a traversal that answers a
    /// fully contained subtree from its leaf range.
    fn count_index(self, index: &Index2D) -> usize {
        let mut count = 0usize;
        let _: ControlFlow<()> = self.visit_index(index, |_| {
            count += 1;
            ControlFlow::Continue(())
        });
        count
    }
    fn search_iter_index<'a>(self, index: &'a Index2D) -> Self::Iter<'a>
    where
        Self: 'a;

    fn search_into_view(self, view: &Index2DView<'_>, out: &mut Vec<usize>);
    fn search_with_view<'a>(
        self,
        view: &Index2DView<'_>,
        workspace: &'a mut SearchWorkspace,
    ) -> &'a [usize];
    fn any_view(self, view: &Index2DView<'_>) -> bool;
    fn first_view(self, view: &Index2DView<'_>) -> Option<usize>;
    fn visit_view<B, F>(self, view: &Index2DView<'_>, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>;

    /// Count overlapping items in a view. See [`count_index`](Self::count_index).
    fn count_view(self, view: &Index2DView<'_>) -> usize {
        let mut count = 0usize;
        let _: ControlFlow<()> = self.visit_view(view, |_| {
            count += 1;
            ControlFlow::Continue(())
        });
        count
    }
}

impl SearchQuery2D for Box2D {
    type Iter<'a> = Search2DIter<'a>;

    #[inline]
    fn count_index(self, index: &Index2D) -> usize {
        index.count_overlaps(self)
    }

    #[inline]
    fn search_into_index(self, index: &Index2D, out: &mut Vec<usize>) {
        let mut stack = crate::traversal::ScratchStack::take();
        index.search_into_stack(self, out, &mut stack);
    }

    #[inline]
    fn search_with_index<'a>(
        self,
        index: &Index2D,
        workspace: &'a mut SearchWorkspace,
    ) -> &'a [usize] {
        index.search_into_stack(self, &mut workspace.results, &mut workspace.stack);
        &workspace.results
    }

    #[inline]
    fn any_index(self, index: &Index2D) -> bool {
        index.find(self, |_| ControlFlow::Break(())).is_break()
    }

    #[inline]
    fn first_index(self, index: &Index2D) -> Option<usize> {
        match index.find(self, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    #[inline]
    fn visit_index<B, F>(self, index: &Index2D, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        index.visit_with_stack(self, &mut stack, visitor)
    }

    #[inline]
    fn search_iter_index<'a>(self, index: &'a Index2D) -> Self::Iter<'a>
    where
        Self: 'a,
    {
        Search2DIter::new(index, self)
    }

    #[inline]
    fn search_into_view(self, view: &Index2DView<'_>, out: &mut Vec<usize>) {
        let mut stack = crate::traversal::ScratchStack::take();
        view.search_into_stack(self, out, &mut stack);
    }

    #[inline]
    fn search_with_view<'a>(
        self,
        view: &Index2DView<'_>,
        workspace: &'a mut SearchWorkspace,
    ) -> &'a [usize] {
        view.search_into_stack(self, &mut workspace.results, &mut workspace.stack);
        &workspace.results
    }

    #[inline]
    fn any_view(self, view: &Index2DView<'_>) -> bool {
        view.find(self, |_| ControlFlow::Break(())).is_break()
    }

    #[inline]
    fn first_view(self, view: &Index2DView<'_>) -> Option<usize> {
        match view.find(self, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    #[inline]
    fn visit_view<B, F>(self, view: &Index2DView<'_>, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        view.visit_with_stack(self, &mut stack, visitor)
    }
}

impl<Q: Overlaps2D> SearchQuery2D for &Q {
    type Iter<'a>
        = RegionSearch2DIter<'a, Self>
    where
        Self: 'a;

    #[inline]
    fn search_into_index(self, index: &Index2D, out: &mut Vec<usize>) {
        out.clear();
        let mut stack = crate::traversal::ScratchStack::take();
        let _ = index.visit_region_with_stack(self, &mut stack, |i| {
            out.push(i);
            ControlFlow::<()>::Continue(())
        });
    }

    #[inline]
    fn search_with_index<'a>(
        self,
        index: &Index2D,
        workspace: &'a mut SearchWorkspace,
    ) -> &'a [usize] {
        workspace.results.clear();
        let _ = index.visit_region_with_stack(self, &mut workspace.stack, |i| {
            workspace.results.push(i);
            ControlFlow::<()>::Continue(())
        });
        &workspace.results
    }

    #[inline]
    fn any_index(self, index: &Index2D) -> bool {
        let mut stack = crate::traversal::ScratchStack::take();
        index
            .visit_region_with_stack(self, &mut stack, |_| ControlFlow::Break(()))
            .is_break()
    }

    #[inline]
    fn first_index(self, index: &Index2D) -> Option<usize> {
        match self.visit_index(index, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    #[inline]
    fn visit_index<B, F>(self, index: &Index2D, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        index.visit_region_with_stack(self, &mut stack, visitor)
    }

    #[inline]
    fn search_iter_index<'a>(self, index: &'a Index2D) -> Self::Iter<'a>
    where
        Self: 'a,
    {
        RegionSearch2DIter::new(index, self)
    }

    #[inline]
    fn search_into_view(self, view: &Index2DView<'_>, out: &mut Vec<usize>) {
        out.clear();
        let mut stack = crate::traversal::ScratchStack::take();
        let _ = view.visit_region_with_stack(self, &mut stack, |i| {
            out.push(i);
            ControlFlow::<()>::Continue(())
        });
    }

    #[inline]
    fn search_with_view<'a>(
        self,
        view: &Index2DView<'_>,
        workspace: &'a mut SearchWorkspace,
    ) -> &'a [usize] {
        workspace.results.clear();
        let _ = view.visit_region_with_stack(self, &mut workspace.stack, |i| {
            workspace.results.push(i);
            ControlFlow::<()>::Continue(())
        });
        &workspace.results
    }

    #[inline]
    fn any_view(self, view: &Index2DView<'_>) -> bool {
        let mut stack = crate::traversal::ScratchStack::take();
        view.visit_region_with_stack(self, &mut stack, |_| ControlFlow::Break(()))
            .is_break()
    }

    #[inline]
    fn first_view(self, view: &Index2DView<'_>) -> Option<usize> {
        match self.visit_view(view, ControlFlow::Break) {
            ControlFlow::Break(index) => Some(index),
            ControlFlow::Continue(()) => None,
        }
    }

    #[inline]
    fn visit_view<B, F>(self, view: &Index2DView<'_>, visitor: F) -> ControlFlow<B>
    where
        F: FnMut(usize) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        view.visit_region_with_stack(self, &mut stack, visitor)
    }
}

impl Index2D {
    /// Visit every item whose bounding box overlaps `region`, passing
    /// `covered = true` when the item comes from a subtree accepted by
    /// [`Overlaps2D::contains_box`] and `covered = false` when it was tested
    /// individually with [`Overlaps2D::overlaps_box`].
    ///
    /// When `covered` is `true`, an ancestor node's bounding box already passed
    /// `contains_box`, so callers performing per-item classification can skip
    /// redundant containment checks. Return [`ControlFlow::Break`] to stop
    /// early.
    pub fn search_region_each_covered<B, Q, F>(&self, region: Q, visitor: F) -> ControlFlow<B>
    where
        Q: Overlaps2D,
        F: FnMut(usize, bool) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        crate::range::search_region_each_covered(
            self,
            &mut stack,
            |b| region.overlaps_box(b),
            |b| region.contains_box(b),
            visitor,
        )
    }

    fn visit_region_with_stack<B, Q, F>(
        &self,
        query: &Q,
        stack: &mut Vec<usize>,
        visitor: F,
    ) -> ControlFlow<B>
    where
        Q: Overlaps2D,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        search_region_each(
            self,
            stack,
            |b| query.overlaps_box(b),
            |b| query.contains_box(b),
            visitor,
        )
    }
}

impl Index2DView<'_> {
    /// Visit every item whose bounding box overlaps `region`, passing
    /// `covered = true` when the item comes from a subtree accepted by
    /// [`Overlaps2D::contains_box`] and `covered = false` when it was tested
    /// individually with [`Overlaps2D::overlaps_box`].
    pub fn search_region_each_covered<B, Q, F>(&self, region: Q, visitor: F) -> ControlFlow<B>
    where
        Q: Overlaps2D,
        F: FnMut(usize, bool) -> ControlFlow<B>,
    {
        let mut stack = crate::traversal::ScratchStack::take();
        crate::range::search_region_each_covered(
            self,
            &mut stack,
            |b| region.overlaps_box(b),
            |b| region.contains_box(b),
            visitor,
        )
    }

    fn visit_region_with_stack<B, Q, F>(
        &self,
        query: &Q,
        stack: &mut Vec<usize>,
        visitor: F,
    ) -> ControlFlow<B>
    where
        Q: Overlaps2D,
        F: FnMut(usize) -> ControlFlow<B>,
    {
        search_region_each(
            self,
            stack,
            |b| query.overlaps_box(b),
            |b| query.contains_box(b),
            visitor,
        )
    }
}
