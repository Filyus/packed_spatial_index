//! Node-level traversal: hand each visited node to the caller together with
//! the range of leaf ranks under it, and let the caller descend or step over
//! the whole subtree.

use std::ops::{ControlFlow, Range};

use crate::aggregates::{compute_level_spans, level_span};
use crate::traversal::ScratchStack;
use crate::tree_access::TreeAccess;

/// One node of a packed tree, as handed to
/// [`Index2D::visit_nodes`](crate::Index2D::visit_nodes) and
/// [`Index3D::visit_nodes`](crate::Index3D::visit_nodes).
///
/// `B` is the box type of the index: [`Box2D`](crate::Box2D) for
/// [`Index2D`](crate::Index2D) and [`Index2DView`](crate::Index2DView),
/// [`Box3D`](crate::Box3D) for [`Index3D`](crate::Index3D) and
/// [`Index3DView`](crate::Index3DView).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TreeNode<B> {
    /// Box enclosing everything under the node, or the item's own box on a
    /// leaf.
    pub bounds: B,
    /// Half-open range of leaf ranks under the node: positions in
    /// [`leaf_order`](crate::Index2D::leaf_order). Never empty.
    pub leaves: Range<usize>,
    /// Whether this is an item rather than an internal node. The length of
    /// `leaves` does not tell them apart: the last node of a level can hold a
    /// single item.
    pub is_leaf: bool,
}

/// What a node visitor wants done with the subtree it was just shown. See
/// [`Index2D::visit_nodes`](crate::Index2D::visit_nodes) and
/// [`Index3D::visit_nodes`](crate::Index3D::visit_nodes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeStep {
    /// Visit the node's children next. On a leaf, the same as
    /// [`Skip`](Self::Skip).
    Descend,
    /// Step over everything below this node, whether it was rejected or
    /// already handled as a whole through its leaf range.
    Skip,
}

/// Preorder walk in ascending leaf rank. `visitor` also gets the node's
/// position in the flat entry array, for per-node columns.
///
/// Child positions follow from the packed layout and are not read from the
/// stored pointers, so ranges stay nested and the walk ends whatever a
/// malformed file holds.
#[inline]
pub(crate) fn visit_nodes_core<B, T, F>(tree: &T, mut visitor: F) -> ControlFlow<B>
where
    T: TreeAccess,
    F: FnMut(TreeNode<T::Bounds>, usize) -> ControlFlow<B, NodeStep>,
{
    let num_items = tree.tree_num_items();
    if num_items == 0 {
        return ControlFlow::Continue(());
    }
    let node_size = tree.tree_node_size();
    let spans = compute_level_spans(node_size, tree.tree_level_count());
    let level_start = |level: usize| match level {
        0 => 0,
        _ => tree.tree_level_bound(level - 1),
    };

    // Two words per open ancestor: where its siblings resume and end.
    let mut stack = ScratchStack::take();
    let mut level = tree.tree_level_count() - 1;
    let mut pos = tree.tree_num_nodes() - 1;
    let mut end = pos + 1;
    let mut span = level_span(&spans, node_size, level);
    let mut rank = 0usize;
    loop {
        if level == 0 {
            // A leaf's position is its rank. Keeping this loop apart spares
            // every item the span arithmetic and the descent test.
            for pos in pos..end {
                let node = TreeNode {
                    bounds: tree.tree_bounds(pos),
                    leaves: pos..pos + 1,
                    is_leaf: true,
                };
                visitor(node, pos)?;
            }
            rank = end;
        } else {
            let mut descend = false;
            while pos < end {
                let stop = rank.saturating_add(span).min(num_items);
                let node = TreeNode {
                    bounds: tree.tree_bounds(pos),
                    leaves: rank..stop,
                    is_leaf: false,
                };
                if visitor(node, pos)? == NodeStep::Descend {
                    descend = true;
                    break;
                }
                rank = stop;
                pos += 1;
            }
            if descend {
                stack.push(pos + 1);
                stack.push(end);
                let ordinal = pos - level_start(level);
                level -= 1;
                span = level_span(&spans, node_size, level);
                pos = level_start(level) + ordinal * node_size;
                end = (pos + node_size).min(tree.tree_level_bound(level));
                continue;
            }
        }
        let Some(parent_end) = stack.pop() else {
            return ControlFlow::Continue(());
        };
        end = parent_end;
        pos = stack.pop().expect("frames are pushed in pairs");
        level += 1;
        span = level_span(&spans, node_size, level);
    }
}
