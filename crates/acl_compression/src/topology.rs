// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The hierarchy of the transforms of a clip: port of `topology_metadata.h`.

use super::settings::TransformSpace;
use super::track_array::TrackArray;
use acl_core::types::INVALID_TRACK_INDEX;
use alloc::vec::Vec;

/// Topology metadata for a specific transform (`transform_topology_t`).
#[derive(Clone, Debug, Default)]
pub struct TransformTopology {
    /// Transform index of our parent, [`INVALID_TRACK_INDEX`] for a root
    pub parent_index: u32,
    /// Number of transforms between this one and its chain root (root is 0)
    pub depth_from_root: u32,
    /// A list of child transform indices beneath this transform
    pub children: Vec<u32>,
    /// A list of leaf transform indices beneath this transform
    pub leaves: Vec<u32>,
    /// A list of descendant transform indices beneath this transform
    /// Descendants are sorted parent first
    pub descendants: Vec<u32>,
}

impl TransformTopology {
    /// Whether or not this transform is a leaf
    pub const fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }
}

/// Topology metadata for a clip (`clip_topology_t`).
#[derive(Clone, Debug, Default)]
pub struct ClipTopology {
    /// Topology information per transform
    pub transforms: Vec<TransformTopology>,
    /// List of transform indices sorted by parent first then sibling transforms are sorted by their
    /// transform index
    pub sorted_parent_first: Vec<u32>,
}

impl ClipTopology {
    /// `roots_first_iterator`: a transform index iterator over the list of transforms, roots first
    /// (root to leaf)
    pub fn roots_first(&self) -> impl Iterator<Item = u32> + '_ {
        self.sorted_parent_first.iter().copied()
    }

    /// `leaves_first_iterator`: a transform index iterator over the list of transforms, leaves
    /// first (leaf to root)
    pub fn leaves_first(&self) -> impl Iterator<Item = u32> + '_ {
        self.sorted_parent_first.iter().rev().copied()
    }

    /// `build_clip_topology`: the topology holds the transform hierarchy that compression uses to
    /// measure the error.
    ///
    /// In mesh space, a transform has no parent for the error: each transform is a root.
    pub fn build(track_list: &TrackArray, space: TransformSpace) -> Self {
        let num_transforms = track_list.num_tracks() as usize;
        // Assign our parent indices
        let mut transforms: Vec<TransformTopology> = track_list
            .tracks()
            .iter()
            .map(|track| {
                let parent = track
                    .transform_desc()
                    .map_or(INVALID_TRACK_INDEX, |desc| desc.parent_index);
                TransformTopology {
                    parent_index: space.error_parent_index(parent),
                    ..Default::default()
                }
            })
            .collect();
        // The parent of a transform; an index out of range has none
        let parent = |transforms: &[TransformTopology], index: u32| {
            transforms
                .get(index as usize)
                .map_or(INVALID_TRACK_INDEX, |transform| transform.parent_index)
        };

        // Populate the list of children
        for transform_index in 0..num_transforms as u32 {
            let parent_index = parent(&transforms, transform_index);
            if let Some(parent_transform) = transforms.get_mut(parent_index as usize) {
                parent_transform.children.push(transform_index);
            }
        }

        // Populate the list of leaves: each leaf goes in the list of all its ancestors
        for transform_index in 0..num_transforms as u32 {
            let is_leaf = transforms
                .get(transform_index as usize)
                .is_some_and(TransformTopology::is_leaf);
            if !is_leaf {
                // Skip non-leaf transforms
                continue;
            }
            let mut cursor = parent(&transforms, transform_index);
            while let Some(ancestor) = transforms.get_mut(cursor as usize) {
                ancestor.leaves.push(transform_index);
                cursor = ancestor.parent_index;
            }
        }

        // We sort our transform indices by parent first
        // If two transforms have the same parent index, we sort them by their transform index
        // We add 1 to parent indices to cause the invalid index to wrap around to 0
        // since parents come first, they'll have the lowest value
        let mut sorted: Vec<u32> = (0..num_transforms as u32).collect();
        // The predicate is a strict total order, thus any sort gives the same result
        sorted.sort_by_key(|&index| (parent(&transforms, index).wrapping_add(1), index));

        // Populate the list of descendants: each transform goes in the list of all its ancestors
        for &transform_index in &sorted {
            let mut cursor = parent(&transforms, transform_index);
            while let Some(ancestor) = transforms.get_mut(cursor as usize) {
                ancestor.descendants.push(transform_index);
                cursor = ancestor.parent_index;
            }
        }

        // The parents come first: the depth of our parent is known
        for &transform_index in &sorted {
            let parent_depth = transforms
                .get(parent(&transforms, transform_index) as usize)
                .map(|parent_transform| parent_transform.depth_from_root + 1);
            if let (Some(depth), Some(transform)) =
                (parent_depth, transforms.get_mut(transform_index as usize))
            {
                transform.depth_from_root = depth;
            }
        }

        Self {
            transforms,
            sorted_parent_first: sorted,
        }
    }
}
