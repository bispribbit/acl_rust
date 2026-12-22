// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Optional metadata writers: port of `write_track_metadata.h`.

use super::track_array::TrackArray;
use acl_core::types::{INVALID_TRACK_INDEX, TrackType};
use alloc::vec::Vec;

pub use acl_core::compressed_tracks::INVALID_PTR_OFFSET;

/// `write_track_list_name`: the name with its null terminator.
pub fn write_track_list_name(tracks: &TrackArray) -> Vec<u8> {
    let mut out = tracks.name().as_bytes().to_vec();
    out.push(0);
    out
}

/// `write_track_names`: an offset per output track, then the names with their null terminators.
pub fn write_track_names(tracks: &TrackArray, output_indices: &[u32]) -> Vec<u8> {
    let names: Vec<&str> = output_indices
        .iter()
        .map(|&i| tracks.track(i).name())
        .collect();
    let mut out = Vec::new();
    // Write offsets first
    let mut offset = 4 * names.len() as u32;
    for name in &names {
        out.extend_from_slice(&offset.to_le_bytes());
        // Include null terminator too
        offset += name.len() as u32 + 1;
    }
    // Next write our track names
    for name in &names {
        out.extend_from_slice(name.as_bytes());
        out.push(0);
    }
    out
}

/// `write_parent_track_indices`: the output index of the parent of each output track.
pub fn write_parent_track_indices(tracks: &TrackArray, output_indices: &[u32]) -> Vec<u8> {
    let find_output_index = |track_index: u32| {
        if track_index == INVALID_TRACK_INDEX {
            return INVALID_TRACK_INDEX;
        }
        output_indices
            .iter()
            .position(|&i| i == track_index)
            .map_or(INVALID_TRACK_INDEX, |i| i as u32)
    };
    let mut out = Vec::with_capacity(output_indices.len() * 4);
    for &track_index in output_indices {
        let parent = tracks
            .track(track_index)
            .transform_desc()
            .map_or(INVALID_TRACK_INDEX, |d| d.parent_index);
        out.extend_from_slice(&find_output_index(parent).to_le_bytes());
    }
    out
}

/// `write_track_descriptions`: the precision of scalar tracks; the precision, shell distance and
/// default value of transform tracks.
///
/// We don't write out the output index since the track has already been properly sorted or
/// stripped. We don't write out the parent index since it has already been included separately.
pub fn write_track_descriptions(tracks: &TrackArray, output_indices: &[u32]) -> Vec<u8> {
    let track_type = tracks.track_type();
    let mut out = Vec::new();
    let mut put = |v: f32| out.extend_from_slice(&v.to_le_bytes());
    for &track_index in output_indices {
        let track = tracks.track(track_index);
        if let Some(desc) = track.transform_desc().filter(|_| track_type.is_transform()) {
            put(desc.precision);
            put(desc.shell_distance);
            let default = desc.default_value;
            let [x, y, z, w] = default.rotation.to_array();
            [x, y, z, w].into_iter().for_each(&mut put);
            let [x, y, z, _] = default.translation.to_array();
            [x, y, z].into_iter().for_each(&mut put);
            let scale = match track_type {
                // A VQ track has no scale, we write the identity scale for a consistent output
                TrackType::Vqf => [1.0; 4],
                // A VQS track has a uniform scale, we write the X component of the default scale in
                // [xyz]
                TrackType::Vqsf => [default.scale.x(); 4],
                _ => default.scale.to_array(),
            };
            scale[..3].iter().for_each(|&v| put(v));
        } else {
            put(track.scalar_desc().map_or(0.0, |d| d.precision));
        }
    }
    out
}
