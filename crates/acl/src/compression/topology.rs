//! The hierarchy of the transforms of a clip: port of `topology_metadata.h`.

use super::settings::TransformSpace;
use super::track_array::TrackArray;
use crate::core::types::INVALID_TRACK_INDEX;

/// `transform_topology_t`
#[derive(Clone, Debug, Default)]
pub(crate) struct TransformTopology {
    pub parent_index: u32,
    pub depth_from_root: u32,
    pub children: Vec<u32>,
    pub leaves: Vec<u32>,
    pub descendants: Vec<u32>,
}

impl TransformTopology {
    pub fn is_leaf(&self) -> bool {
        self.children.is_empty()
    }

    pub fn is_root(&self) -> bool {
        self.parent_index == INVALID_TRACK_INDEX
    }
}

/// `clip_topology_t`
#[derive(Clone, Debug, Default)]
pub(crate) struct ClipTopology {
    pub transforms: Vec<TransformTopology>,
    pub sorted_parent_first: Vec<u32>,
    pub num_root_transforms: u32,
    pub num_leaf_transforms: u32,
    pub num_max_leaves_per_transform: u32,
    pub max_leaf_depth: u32,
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

    /// `leaves_iterator`: the last transforms of the sorted list, as in C++.
    pub fn leaves(&self) -> &[u32] {
        let start = self.sorted_parent_first.len() - self.num_leaf_transforms as usize;
        &self.sorted_parent_first[start..]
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
        let parent =
            |transforms: &[TransformTopology], index: u32| transforms[index as usize].parent_index;

        for transform_index in 0..num_transforms {
            let parent_index = transforms[transform_index].parent_index;
            if parent_index != INVALID_TRACK_INDEX {
                transforms[parent_index as usize]
                    .children
                    .push(transform_index as u32);
            }
        }

        for transform_index in 0..num_transforms {
            if !transforms[transform_index].is_leaf() {
                continue;
            }
            let mut cursor = transforms[transform_index].parent_index;
            while cursor != INVALID_TRACK_INDEX {
                transforms[cursor as usize]
                    .leaves
                    .push(transform_index as u32);
                cursor = parent(&transforms, cursor);
            }
        }

        let mut sorted: Vec<u32> = (0..num_transforms as u32).collect();
        let (mut num_root_transforms, mut num_leaf_transforms) = (0, 0);
        for transform in &transforms {
            if transform.is_root() {
                num_root_transforms += 1;
            } else if transform.is_leaf() {
                num_leaf_transforms += 1;
            }
        }
        // The predicate is a strict total order, thus any sort gives the same result
        sorted.sort_by_key(|&index| (parent(&transforms, index).wrapping_add(1), index));

        for &transform_index in &sorted {
            let mut cursor = parent(&transforms, transform_index);
            while cursor != INVALID_TRACK_INDEX {
                transforms[cursor as usize]
                    .descendants
                    .push(transform_index);
                cursor = parent(&transforms, cursor);
            }
        }

        let num_max_leaves_per_transform = sorted[..num_root_transforms as usize]
            .iter()
            .map(|&index| transforms[index as usize].leaves.len() as u32)
            .max()
            .unwrap_or(0);

        let mut max_leaf_depth = 0;
        for &transform_index in &sorted {
            let parent_index = parent(&transforms, transform_index);
            if parent_index != INVALID_TRACK_INDEX {
                let depth = transforms[parent_index as usize].depth_from_root + 1;
                transforms[transform_index as usize].depth_from_root = depth;
                max_leaf_depth = max_leaf_depth.max(depth);
            }
        }

        Self {
            transforms,
            sorted_parent_first: sorted,
            num_root_transforms,
            num_leaf_transforms,
            num_max_leaves_per_transform,
            max_leaf_depth,
        }
    }
}
