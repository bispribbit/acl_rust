// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The hierarchy of the transforms of a clip: port of `topology_metadata.h`.

use super::settings::TransformSpace;
use super::track_array::TrackArray;
use acl_core::types::INVALID_TRACK_INDEX;
use alloc::vec::Vec;

/// `transform_topology_t`
#[derive(Clone, Debug, Default)]
pub struct TransformTopology {
    pub parent_index: u32,
    pub depth_from_root: u32,
    pub children: Vec<u32>,
    pub leaves: Vec<u32>,
    pub descendants: Vec<u32>,
}

impl TransformTopology {
    pub const fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }
}

/// `clip_topology_t`
#[derive(Clone, Debug, Default)]
pub struct ClipTopology {
    pub transforms: Vec<TransformTopology>,
    pub sorted_parent_first: Vec<u32>,
}

impl ClipTopology {
    /// `roots_first_iterator`
    pub fn roots_first(&self) -> impl Iterator<Item = u32> + '_ {
        self.sorted_parent_first.iter().copied()
    }

    /// `leaves_first_iterator`
    pub fn leaves_first(&self) -> impl Iterator<Item = u32> + '_ {
        self.sorted_parent_first.iter().rev().copied()
    }

    /// `build_clip_topology`
    pub fn build(track_list: &TrackArray, space: TransformSpace) -> Self {
        let num_transforms = track_list.num_tracks() as usize;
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

        for transform_index in 0..num_transforms as u32 {
            let parent_index = parent(&transforms, transform_index);
            if let Some(parent_transform) = transforms.get_mut(parent_index as usize) {
                parent_transform.children.push(transform_index);
            }
        }

        for transform_index in 0..num_transforms as u32 {
            let is_leaf = transforms
                .get(transform_index as usize)
                .is_some_and(TransformTopology::is_leaf);
            if !is_leaf {
                continue;
            }
            let mut cursor = parent(&transforms, transform_index);
            while let Some(ancestor) = transforms.get_mut(cursor as usize) {
                ancestor.leaves.push(transform_index);
                cursor = ancestor.parent_index;
            }
        }

        let mut sorted: Vec<u32> = (0..num_transforms as u32).collect();
        // The predicate is a strict total order, thus any sort gives the same result
        sorted.sort_by_key(|&index| (parent(&transforms, index).wrapping_add(1), index));

        for &transform_index in &sorted {
            let mut cursor = parent(&transforms, transform_index);
            while let Some(ancestor) = transforms.get_mut(cursor as usize) {
                ancestor.descendants.push(transform_index);
                cursor = ancestor.parent_index;
            }
        }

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
