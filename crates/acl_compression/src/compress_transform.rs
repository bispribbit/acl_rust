// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Transform compression: port of `compress.transform.impl.h` and of the writers
//! (`write_stream_data.h`, `write_range_data.h`, `write_segment_data.h`, `write_sub_track_types.h`).
#![expect(
    clippy::indexing_slicing,
    reason = "hot path: bounds-checked access costs measurable speed against the C++ library; indices come from the clip layout"
)]

use super::clip_context::{
    ClipContext, SegmentContext, SpaceContext, TrackStream, compute_clip_shell_distances,
    transform_track_desc,
};
use super::compress::CompressError;
use super::metadata::{
    write_parent_track_indices, write_track_descriptions, write_track_list_name, write_track_names,
};
use super::metric::{ErrorMetric, TransformBase};
use super::quantize::{
    HIGHEST_BIT_RATE, is_constant_bit_rate, is_raw_bit_rate, num_bits_at_bit_rate,
    pack_scalar_unsigned, quantize_streams,
};
use super::settings::{AdditiveClipFormat, CompressionSettings, TransformSpace};
use super::topology::ClipTopology;
use super::track_array::TrackArray;
use super::transform_passes::{
    RangeReduction, SegmentingSettings, clip_range_data_size, compact_constant_streams,
    convert_rotation_streams, extract_clip_bone_ranges, extract_segment_bone_ranges,
    normalize_clip_streams, normalize_segment_streams, optimize_looping, segment_streams,
    select_dropped_rotation_components,
};
use acl_core::compressed_tracks::{
    OPTIONAL_METADATA_HEADER_SIZE, SEGMENT_HEADER_SIZE, STRIPPED_SEGMENT_HEADER_SIZE,
    TRANSFORM_TRACKS_HEADER_SIZE, hash32,
};
use acl_core::math::Vector4f;
use acl_core::types::{
    BufferTag, CompressedTracksVersion, INVALID_TRACK_INDEX, RotationFormat, RotationVariant,
    SampleLoopingPolicy, TrackType, VectorFormat,
};
use alloc::{rc::Rc, vec, vec::Vec};

const RAW_BUFFER_HEADER_SIZE: u32 = 8;
const TRACKS_HEADER_SIZE: u32 = 24;
const TRANSFORM_HEADER_OFFSET: u32 = RAW_BUFFER_HEADER_SIZE + TRACKS_HEADER_SIZE;

const fn align_to(value: u32, alignment: u32) -> u32 {
    value.div_ceil(alignment) * alignment
}

fn put_u32(buffer: &mut [u8], offset: u32, value: u32) {
    buffer[offset as usize..offset as usize + 4].copy_from_slice(&value.to_le_bytes());
}

/// `memcpy_bits`: copies bits in big-endian bit order, the other bits of `dest` are kept.
fn memcpy_bits(
    dest: &mut [u8],
    dest_bit_offset: u64,
    src: &[u8],
    src_bit_offset: u64,
    num_bits: u64,
) {
    for i in 0..num_bits {
        let src_bit = src_bit_offset + i;
        let bit = (src[(src_bit / 8) as usize] >> (7 - (src_bit % 8))) & 1;
        let dest_bit = dest_bit_offset + i;
        let byte = &mut dest[(dest_bit / 8) as usize];
        let shift = 7 - (dest_bit % 8);
        *byte = (*byte & !(1 << shift)) | (bit << shift);
    }
}

/// `create_output_track_mapping`: the input index of each output track.
fn create_output_track_mapping(track_list: &TrackArray) -> Vec<u32> {
    let num_output_tracks = track_list
        .tracks()
        .iter()
        .filter(|track| track.output_index() != INVALID_TRACK_INDEX)
        .count();
    let mut output_indices = vec![0; num_output_tracks];
    for (track_index, track) in track_list.tracks().iter().enumerate() {
        let output_index = track.output_index();
        if output_index != INVALID_TRACK_INDEX {
            output_indices[output_index as usize] = track_index as u32;
        }
    }
    output_indices
}

/// `has_trivial_default_values`
fn has_trivial_default_values(track_list: &TrackArray, clip: &ClipContext) -> bool {
    let default_scale = clip.default_scale;
    let vq_scale = Vector4f::splat(default_scale);
    let mut all_scales_zero = true;
    let mut all_scales_one = true;
    let near_equal3 = |v: Vector4f, value: f32| {
        let [x, y, z, _] = v.to_array();
        (x - value).abs() <= 0.0 && (y - value).abs() <= 0.0 && (z - value).abs() <= 0.0
    };
    for track_index in 0..track_list.num_tracks() as usize {
        let desc = transform_track_desc(track_list, track_index, vq_scale);
        // `quat_near_identity(rotation, 0.0)`: acos(min(|w|, 1)) * 2 <= 0. acos is 0 only at 1 and
        // positive below it, and min(NaN, 1) is 1, so this is |w| >= 1 or NaN.
        let abs_w = desc.default_value.rotation.to_vector().w().abs();
        if abs_w < 1.0 {
            return false;
        }
        if !near_equal3(desc.default_value.translation, 0.0) {
            return false;
        }
        all_scales_zero &= near_equal3(desc.default_value.scale, 0.0);
        all_scales_one &= near_equal3(desc.default_value.scale, 1.0);
    }
    !(clip.has_scale && ((default_scale == 0.0 && !all_scales_zero) || !all_scales_one))
}

/// `get_packed_sample_size`
fn packed_sample_size(stream: &TrackStream, is_rotation: bool) -> u32 {
    if is_rotation {
        if stream.rotation_format() == RotationFormat::QuatfFull {
            16
        } else {
            12
        }
    } else if stream.vector_format() == VectorFormat::Vector3fFull {
        12
    } else {
        0
    }
}

fn scale_packed_sample_size(clip: &ClipContext, stream: &TrackStream) -> u32 {
    if clip.has_uniform_scale {
        4
    } else {
        packed_sample_size(stream, false)
    }
}

/// `get_constant_data_size`
fn constant_data_size(clip: &ClipContext) -> u32 {
    let mut size = 0;
    for bone_stream in &clip.segments[0].bone_streams {
        if bone_stream.output_index == INVALID_TRACK_INDEX {
            continue;
        }
        if !bone_stream.is_rotation_default && bone_stream.is_rotation_constant {
            size += packed_sample_size(&bone_stream.rotations, true);
        }
        if !bone_stream.is_translation_default && bone_stream.is_translation_constant {
            size += packed_sample_size(&bone_stream.translations, false);
        }
        if clip.has_scale && !bone_stream.is_scale_default && bone_stream.is_scale_constant {
            size += scale_packed_sample_size(clip, &bone_stream.scales);
        }
    }
    size
}

/// `get_num_constant_samples`
fn num_constant_samples(clip: &ClipContext) -> [u32; 3] {
    let mut counts = [0; 3];
    for bone_stream in &clip.segments[0].bone_streams {
        if bone_stream.output_index == INVALID_TRACK_INDEX {
            continue;
        }
        counts[0] +=
            u32::from(!bone_stream.is_rotation_default && bone_stream.is_rotation_constant);
        counts[1] +=
            u32::from(!bone_stream.is_translation_default && bone_stream.is_translation_constant);
        counts[2] += u32::from(
            clip.has_scale && !bone_stream.is_scale_default && bone_stream.is_scale_constant,
        );
    }
    counts
}

/// `get_num_animated_sub_tracks`
fn num_animated_sub_tracks(segment: &SegmentContext) -> [u32; 3] {
    let mut counts = [0; 3];
    for bone_stream in &segment.bone_streams {
        if bone_stream.output_index == INVALID_TRACK_INDEX {
            continue;
        }
        counts[0] += u32::from(!bone_stream.is_rotation_constant);
        counts[1] += u32::from(!bone_stream.is_translation_constant);
        counts[2] += u32::from(!bone_stream.is_scale_constant);
    }
    counts
}

/// `get_format_per_track_data_size`: also the number of animated variable sub-tracks, padded.
fn format_per_track_data_size(clip: &ClipContext, settings: &CompressionSettings) -> u32 {
    let is_rotation_variable = settings.rotation_format.is_variable();
    let is_translation_variable = settings.translation_format.is_variable();
    let is_scale_variable = settings.scale_format.is_variable();
    let mut size = 0;
    let mut num_animated_variable_rotations = 0;
    for bone_stream in &clip.segments[0].bone_streams {
        if bone_stream.is_stripped_from_output() {
            continue;
        }
        if !bone_stream.is_rotation_constant && is_rotation_variable {
            size += 1;
            num_animated_variable_rotations += 1;
        }
        size += u32::from(!bone_stream.is_translation_constant && is_translation_variable);
        size += u32::from(!bone_stream.is_scale_constant && is_scale_variable);
    }
    let num_partial_rotations = num_animated_variable_rotations % 4;
    if num_partial_rotations != 0 {
        size += 4 - num_partial_rotations;
    }
    size
}

/// The sub-track types of the group writers (`animation_track_type8`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SubTrackType {
    Rotation,
    Translation,
    Scale,
}

/// `animated_group_writer`: the animated sub-tracks that pass the filter, in groups of up to 4.
fn animated_groups(
    segment: &SegmentContext,
    has_scale: bool,
    output_bone_mapping: &[u32],
    filter: impl Fn(SubTrackType, u32) -> bool,
) -> Vec<(SubTrackType, Vec<u32>)> {
    let mut groups = Vec::new();
    let mut types = vec![SubTrackType::Rotation, SubTrackType::Translation];
    if has_scale {
        types.push(SubTrackType::Scale);
    }
    for group_type in types {
        let bones: Vec<u32> = output_bone_mapping
            .iter()
            .copied()
            .filter(|&bone_index| {
                let bone_stream = &segment.bone_streams[bone_index as usize];
                let is_animated = match group_type {
                    SubTrackType::Rotation => !bone_stream.is_rotation_constant,
                    SubTrackType::Translation => !bone_stream.is_translation_constant,
                    SubTrackType::Scale => !bone_stream.is_scale_constant,
                };
                is_animated && filter(group_type, bone_index)
            })
            .collect();
        groups.extend(bones.chunks(4).map(|chunk| (group_type, chunk.to_vec())));
    }
    groups
}

/// `calculate_animated_data_size`
fn calculate_animated_data_size(clip: &mut ClipContext, output_bone_mapping: &[u32]) {
    let num_scale_components = if clip.has_uniform_scale { 1 } else { 3 };
    let stream_bits = |stream: &TrackStream, num_components: u32, is_rotation: bool| {
        if stream.is_bit_rate_variable() {
            num_bits_at_bit_rate(stream.bit_rate) * num_components
        } else if num_components == 1 {
            32
        } else {
            packed_sample_size(stream, is_rotation) * 8
        }
    };
    for segment in &mut clip.segments {
        let (mut rotation_bits, mut translation_bits, mut scale_bits) = (0, 0, 0);
        for &bone_index in output_bone_mapping {
            let bone_stream = &segment.bone_streams[bone_index as usize];
            if !bone_stream.is_rotation_constant {
                rotation_bits += stream_bits(&bone_stream.rotations, 3, true);
            }
            if !bone_stream.is_translation_constant {
                translation_bits += stream_bits(&bone_stream.translations, 3, false);
            }
            if !bone_stream.is_scale_constant {
                scale_bits += stream_bits(&bone_stream.scales, num_scale_components, false);
            }
        }
        let num_animated_pose_bits = rotation_bits + translation_bits + scale_bits;
        let num_animated_data_bits = num_animated_pose_bits * segment.num_samples;
        segment.animated_rotation_bit_size = rotation_bits;
        segment.animated_translation_bit_size = translation_bits;
        segment.animated_scale_bit_size = scale_bits;
        segment.animated_data_size = align_to(num_animated_data_bits, 8) / 8;
        segment.animated_pose_bit_size = num_animated_pose_bits;
    }
}

/// `write_packed_sub_track_types`
fn write_packed_sub_track_types(
    clip: &ClipContext,
    out: &mut [u8],
    output_bone_mapping: &[u32],
) -> u32 {
    let segment = &clip.segments[0];
    let mut entries: Vec<u32> = Vec::new();
    let mut write_types = |packed_type: &dyn Fn(u32) -> u32| {
        for chunk in output_bone_mapping.chunks(16) {
            let mut packed_entry = 0;
            for (packed_index, &bone_index) in chunk.iter().enumerate() {
                packed_entry |= packed_type(bone_index) << ((15 - packed_index) * 2);
            }
            entries.push(packed_entry);
        }
    };
    let classify = |is_default: bool, is_constant: bool| {
        if is_default {
            0
        } else if is_constant {
            1
        } else {
            2
        }
    };
    write_types(&|bone| {
        let s = &segment.bone_streams[bone as usize];
        classify(s.is_rotation_default, s.is_rotation_constant)
    });
    write_types(&|bone| {
        let s = &segment.bone_streams[bone as usize];
        classify(s.is_translation_default, s.is_translation_constant)
    });
    if clip.has_scale {
        write_types(&|bone| {
            let s = &segment.bone_streams[bone as usize];
            classify(s.is_scale_default, s.is_scale_constant)
        });
    }
    for (i, entry) in entries.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&entry.to_le_bytes());
    }
    entries.len() as u32 * 4
}

/// `write_constant_track_data`
fn write_constant_track_data(
    clip: &ClipContext,
    rotation_format: RotationFormat,
    out: &mut [u8],
    output_bone_mapping: &[u32],
) -> u32 {
    let segment = &clip.segments[0];
    let mut offset = 0;
    let mut write = |out: &mut [u8], bytes: &[u8]| {
        out[offset..offset + bytes.len()].copy_from_slice(bytes);
        offset += bytes.len();
    };
    let swizzle_rotations = rotation_format.variant() != RotationVariant::Quat;
    let mut swizzle: Vec<[f32; 3]> = Vec::with_capacity(4);
    let flush =
        |out: &mut [u8], swizzle: &mut Vec<[f32; 3]>, write: &mut dyn FnMut(&mut [u8], &[u8])| {
            for component in 0..3 {
                for value in swizzle.iter() {
                    write(out, &value[component].to_le_bytes());
                }
            }
            swizzle.clear();
        };
    for &bone_index in output_bone_mapping {
        let bone_stream = &segment.bone_streams[bone_index as usize];
        if bone_stream.is_rotation_default || !bone_stream.is_rotation_constant {
            continue;
        }
        if swizzle_rotations {
            let [x, y, z, _] = bone_stream.rotations.raw_vector(0).to_array();
            swizzle.push([x, y, z]);
            if swizzle.len() >= 4 {
                flush(out, &mut swizzle, &mut write);
            }
        } else {
            let size = bone_stream.rotations.sample_size as usize;
            write(out, &bone_stream.rotations.raw_sample_bytes(0)[..size]);
        }
    }
    if swizzle_rotations && !swizzle.is_empty() {
        flush(out, &mut swizzle, &mut write);
    }
    for &bone_index in output_bone_mapping {
        let bone_stream = &segment.bone_streams[bone_index as usize];
        if !bone_stream.is_translation_default && bone_stream.is_translation_constant {
            let size = bone_stream.translations.sample_size as usize;
            write(out, &bone_stream.translations.raw_sample_bytes(0)[..size]);
        }
    }
    if clip.has_scale {
        for &bone_index in output_bone_mapping {
            let bone_stream = &segment.bone_streams[bone_index as usize];
            if !bone_stream.is_scale_default && bone_stream.is_scale_constant {
                let size = if clip.has_uniform_scale {
                    4
                } else {
                    bone_stream.scales.sample_size as usize
                };
                write(out, &bone_stream.scales.raw_sample_bytes(0)[..size]);
            }
        }
    }
    offset as u32
}

fn put_f32s(out: &mut [u8], offset: &mut usize, values: impl IntoIterator<Item = f32>) {
    for value in values {
        out[*offset..*offset + 4].copy_from_slice(&value.to_le_bytes());
        *offset += 4;
    }
}

/// `write_clip_range_data`
fn write_clip_range_data(
    clip: &ClipContext,
    range_reduction: RangeReduction,
    out: &mut [u8],
    output_bone_mapping: &[u32],
) -> u32 {
    let segment = &clip.segments[0];
    // The same for every track; without tracks, nothing is written (C++ reads past the end and ignores it)
    let rotation_format = segment
        .bone_streams
        .first()
        .map_or(RotationFormat::QuatfFull, |streams| {
            streams.rotations.rotation_format()
        });
    let groups = animated_groups(
        segment,
        clip.has_scale,
        output_bone_mapping,
        |group_type, _| match group_type {
            SubTrackType::Rotation => range_reduction.rotations,
            SubTrackType::Translation => range_reduction.translations,
            SubTrackType::Scale => range_reduction.scales,
        },
    );
    let mut offset = 0;
    for (group_type, bones) in groups {
        let range = |bone_index: u32| {
            let bone_range = &clip.ranges[bone_index as usize];
            let range = match group_type {
                SubTrackType::Rotation => &bone_range.rotation,
                SubTrackType::Translation => &bone_range.translation,
                SubTrackType::Scale => &bone_range.scale,
            };
            (range.min.to_array(), range.extent.to_array())
        };
        match group_type {
            SubTrackType::Rotation => {
                let num_components = if rotation_format == RotationFormat::QuatfFull {
                    4
                } else {
                    3
                };
                for component in 0..num_components {
                    put_f32s(
                        out,
                        &mut offset,
                        bones.iter().map(|&bone| range(bone).0[component]),
                    );
                }
                for component in 0..num_components {
                    put_f32s(
                        out,
                        &mut offset,
                        bones.iter().map(|&bone| range(bone).1[component]),
                    );
                }
            }
            SubTrackType::Scale if clip.has_uniform_scale => {
                for &bone in &bones {
                    let (min, extent) = range(bone);
                    put_f32s(out, &mut offset, [min[0], extent[0]]);
                }
            }
            _ => {
                for &bone in &bones {
                    let (min, extent) = range(bone);
                    put_f32s(
                        out,
                        &mut offset,
                        [min[0], min[1], min[2], extent[0], extent[1], extent[2]],
                    );
                }
            }
        }
    }
    offset as u32
}

/// `pack_vector3_u24_unsafe`
fn pack_vector3_u24(vector: Vector4f) -> [u8; 3] {
    let [x, y, z, _] = vector.to_array();
    [
        pack_scalar_unsigned(x, 8) as u8,
        pack_scalar_unsigned(y, 8) as u8,
        pack_scalar_unsigned(z, 8) as u8,
    ]
}

/// `write_segment_range_data`
fn write_segment_range_data(
    segment: &SegmentContext,
    clip: &ClipContext,
    range_reduction: RangeReduction,
    out: &mut [u8],
    output_bone_mapping: &[u32],
) -> u32 {
    let has_uniform_scale = clip.has_uniform_scale;
    let scale_range_entry_size = if has_uniform_scale { 2 } else { 6 };
    let groups = animated_groups(
        segment,
        clip.has_scale,
        output_bone_mapping,
        |group_type, _| match group_type {
            SubTrackType::Rotation => range_reduction.rotations,
            SubTrackType::Translation => range_reduction.translations,
            SubTrackType::Scale => range_reduction.scales,
        },
    );
    let mut offset = 0;
    for (group_type, bones) in groups {
        let mut group = [0_u8; 24];
        for (group_size, &bone_index) in bones.iter().enumerate() {
            let bone_stream = &segment.bone_streams[bone_index as usize];
            let bone_range = segment.ranges.get(bone_index as usize);
            match group_type {
                SubTrackType::Rotation => {
                    if is_constant_bit_rate(bone_stream.rotations.bit_rate) {
                        let sample = bone_stream.rotations.raw_sample_bytes(0);
                        for (k, byte) in [1, 0, 3, 2, 5, 4].into_iter().enumerate() {
                            group[group_size + k * 4] = sample[byte];
                        }
                    } else {
                        let range = &bone_range.expect("segment range").rotation;
                        let min = pack_vector3_u24(range.min);
                        let extent = pack_vector3_u24(range.extent);
                        for k in 0..3 {
                            group[group_size + k * 4] = min[k];
                            group[group_size + (k + 3) * 4] = extent[k];
                        }
                    }
                }
                SubTrackType::Scale if has_uniform_scale => {
                    let entry = &mut group[group_size * 2..group_size * 2 + 2];
                    if is_constant_bit_rate(bone_stream.scales.bit_rate) {
                        entry.copy_from_slice(&bone_stream.scales.raw_sample_bytes(0)[..2]);
                    } else {
                        let range = &bone_range.expect("segment range").scale;
                        entry[0] = pack_vector3_u24(range.min)[0];
                        entry[1] = pack_vector3_u24(range.extent)[0];
                    }
                }
                _ => {
                    let stream = if group_type == SubTrackType::Translation {
                        &bone_stream.translations
                    } else {
                        &bone_stream.scales
                    };
                    let entry = &mut group[group_size * 6..group_size * 6 + 6];
                    if is_constant_bit_rate(stream.bit_rate) {
                        entry.copy_from_slice(&stream.raw_sample_bytes(0)[..6]);
                    } else {
                        let bone_range = bone_range.expect("segment range");
                        let range = if group_type == SubTrackType::Translation {
                            &bone_range.translation
                        } else {
                            &bone_range.scale
                        };
                        entry[..3].copy_from_slice(&pack_vector3_u24(range.min));
                        entry[3..].copy_from_slice(&pack_vector3_u24(range.extent));
                    }
                }
            }
        }
        let copy_size = if group_type == SubTrackType::Rotation {
            4
        } else {
            bones.len()
        };
        let entry_size = if group_type == SubTrackType::Scale {
            scale_range_entry_size
        } else {
            6
        };
        let size = copy_size * entry_size;
        out[offset..offset + size].copy_from_slice(&group[..size]);
        offset += size;
    }
    offset as u32
}

/// `write_format_per_track_data`
fn write_format_per_track_data(
    segment: &SegmentContext,
    clip: &ClipContext,
    out: &mut [u8],
    output_bone_mapping: &[u32],
) -> u32 {
    let groups = animated_groups(
        segment,
        clip.has_scale,
        output_bone_mapping,
        |group_type, bone_index| {
            let bone_stream = &segment.bone_streams[bone_index as usize];
            match group_type {
                SubTrackType::Rotation => bone_stream.rotations.is_bit_rate_variable(),
                SubTrackType::Translation => bone_stream.translations.is_bit_rate_variable(),
                SubTrackType::Scale => bone_stream.scales.is_bit_rate_variable(),
            }
        },
    );
    let mut offset = 0;
    for (group_type, bones) in groups {
        let mut group = [0_u8; 4];
        for (group_size, &bone_index) in bones.iter().enumerate() {
            let bone_stream = &segment.bone_streams[bone_index as usize];
            let mut encoded_dropped_component = 0;
            let bit_rate = match group_type {
                SubTrackType::Rotation => {
                    if bone_stream.rotations.rotation_format()
                        == RotationFormat::QuatfDropLargestVariable
                    {
                        encoded_dropped_component =
                            (u32::from(bone_stream.rotation_dropped_component) + 1) & 3;
                    }
                    bone_stream.rotations.bit_rate
                }
                SubTrackType::Translation => bone_stream.translations.bit_rate,
                SubTrackType::Scale => bone_stream.scales.bit_rate,
            };
            let num_bits_value = if bit_rate == HIGHEST_BIT_RATE {
                31
            } else {
                num_bits_at_bit_rate(bit_rate)
            };
            group[group_size] = (num_bits_value | (encoded_dropped_component << 5)) as u8;
        }
        let copy_size = if group_type == SubTrackType::Rotation {
            4
        } else {
            bones.len()
        };
        out[offset..offset + copy_size].copy_from_slice(&group[..copy_size]);
        offset += copy_size;
    }
    offset as u32
}

/// `write_animated_sample`
fn write_animated_sample(
    stream: &TrackStream,
    sample_index: u32,
    num_components: u32,
    out: &mut [u8],
    bit_offset: &mut u64,
    is_rotation: bool,
) {
    let sample = stream.raw_sample_bytes(sample_index);
    let write_float = |out: &mut [u8], component: usize, offset: u64| {
        let value = u32::from_le_bytes([
            sample[component * 4],
            sample[component * 4 + 1],
            sample[component * 4 + 2],
            sample[component * 4 + 3],
        ]);
        memcpy_bits(out, offset, &value.to_be_bytes(), 0, 32);
    };
    if stream.is_bit_rate_variable() {
        let bit_rate = stream.bit_rate;
        let num_bits = num_bits_at_bit_rate(bit_rate) * num_components;
        if is_raw_bit_rate(bit_rate) {
            write_float(out, 0, *bit_offset);
            if num_components == 3 {
                write_float(out, 1, *bit_offset + 32);
                write_float(out, 2, *bit_offset + 64);
            }
        } else {
            memcpy_bits(out, *bit_offset, sample, 0, u64::from(num_bits));
        }
        *bit_offset += u64::from(num_bits);
    } else if num_components == 1 {
        write_float(out, 0, *bit_offset);
        *bit_offset += 32;
    } else {
        write_float(out, 0, *bit_offset);
        write_float(out, 1, *bit_offset + 32);
        write_float(out, 2, *bit_offset + 64);
        let has_w_component = packed_sample_size(stream, is_rotation) == 16;
        if has_w_component {
            write_float(out, 3, *bit_offset + 96);
        }
        *bit_offset += if has_w_component { 128 } else { 96 };
    }
}

/// `write_animated_track_data`
fn write_animated_track_data(
    segment: &SegmentContext,
    clip: &ClipContext,
    out: &mut [u8],
    output_bone_mapping: &[u32],
) -> u32 {
    let has_stripped_keyframes = clip.has_stripped_keyframes;
    let num_scale_components = if clip.has_uniform_scale { 1 } else { 3 };
    let groups = animated_groups(segment, clip.has_scale, output_bone_mapping, |_, _| true);
    let mut bit_offset = 0_u64;
    for sample_index in 0..segment.num_samples {
        if has_stripped_keyframes && (segment.hard_keyframes & (1 << (31 - sample_index))) == 0 {
            continue; // This keyframe has been stripped, skip it
        }
        for (group_type, bones) in &groups {
            for &bone_index in bones {
                let bone_stream = &segment.bone_streams[bone_index as usize];
                match group_type {
                    SubTrackType::Rotation => {
                        if !is_constant_bit_rate(bone_stream.rotations.bit_rate) {
                            write_animated_sample(
                                &bone_stream.rotations,
                                sample_index,
                                3,
                                out,
                                &mut bit_offset,
                                true,
                            );
                        }
                    }
                    SubTrackType::Translation => {
                        if !is_constant_bit_rate(bone_stream.translations.bit_rate) {
                            write_animated_sample(
                                &bone_stream.translations,
                                sample_index,
                                3,
                                out,
                                &mut bit_offset,
                                false,
                            );
                        }
                    }
                    SubTrackType::Scale => {
                        if !is_constant_bit_rate(bone_stream.scales.bit_rate) {
                            write_animated_sample(
                                &bone_stream.scales,
                                sample_index,
                                num_scale_components,
                                out,
                                &mut bit_offset,
                                false,
                            );
                        }
                    }
                }
            }
        }
    }
    bit_offset.div_ceil(8) as u32
}

/// `compress_transform_track_list`
pub fn compress_transform_track_list(
    track_list: &TrackArray,
    settings: &CompressionSettings,
    transform_base: TransformBase,
) -> Result<Vec<u8>, CompressError> {
    let space = track_list.transform_space();
    let track_type = if track_list.is_empty() {
        TrackType::Vqvf
    } else {
        track_list.track_type()
    };
    let mut settings = *settings;
    settings
        .is_valid()
        .map_err(CompressError::InvalidSettings)?;

    let mut transform_base = transform_base;
    if transform_base.tracks.is_none_or(TrackArray::is_empty) {
        transform_base.format = AdditiveClipFormat::None;
    }
    let mut error_metric = ErrorMetric::new(
        settings.transform_runtime_type,
        None,
        track_list,
        transform_base,
    )?;
    // `compress_transform_track_list` initializes the metric without `set_clip_has_scale`: until compaction finds
    // whether the clip has scale, the functions with scale use the selection with scale
    error_metric.set_clip_has_scale(true);

    let mut segmenting_settings = SegmentingSettings::default();
    // If we enable database support or keyframe stripping, include the metadata we need
    let mut remove_contributing_error = false;
    if settings.enable_database_support {
        settings.metadata.include_contributing_error = true;
    } else if settings.keyframe_stripping.is_enabled() {
        // If we only enable the contributing error for keyframe stripping, make sure to strip it afterwards
        remove_contributing_error = !settings.metadata.include_contributing_error;
        settings.metadata.include_contributing_error = true;
    }
    let is_any_variable = settings.rotation_format.is_variable()
        || settings.translation_format.is_variable()
        || settings.scale_format.is_variable();
    if !is_any_variable {
        if settings.metadata.include_contributing_error {
            return Err(CompressError::InvalidSettings(
                "Raw tracks have no contributing error",
            ));
        }
        segmenting_settings.ideal_num_samples = u32::MAX;
        segmenting_settings.max_num_samples = u32::MAX;
    }
    if settings.metadata.include_track_descriptions {
        settings.metadata.include_parent_track_indices = true;
    }
    let range_reduction = RangeReduction {
        rotations: settings.rotation_format.is_variable(),
        translations: settings.translation_format.is_variable(),
        scales: settings.scale_format.is_variable(),
    };

    let additive_format = transform_base.format;
    let default_scale = transform_base.default_scale();
    let (mut raw_clip, are_samples_valid) = ClipContext::new(
        track_list,
        settings.rotation_format,
        default_scale,
        false,
        space,
    );
    if !are_samples_valid {
        return Err(CompressError::NonFiniteSamples);
    }
    let (mut lossy_clip, _) = ClipContext::new(
        track_list,
        settings.rotation_format,
        default_scale,
        false,
        space,
    );
    let is_additive = additive_format != AdditiveClipFormat::None;
    let base_clip = if is_additive {
        let base_tracks = transform_base.tracks.expect("an additive clip has a base");
        let (base_clip, are_base_samples_valid) = ClipContext::new(
            base_tracks,
            settings.rotation_format,
            default_scale,
            true,
            TransformSpace::Local,
        );
        if !are_base_samples_valid {
            return Err(CompressError::InvalidTrackList(
                "Some base samples are not finite",
            ));
        }
        Some(base_clip)
    } else {
        None
    };
    let space_context = SpaceContext::new(
        space,
        &transform_base,
        base_clip.as_ref(),
        track_list,
        raw_clip.num_samples,
        raw_clip.sample_rate,
        raw_clip.duration,
    );

    let topology = Rc::new(ClipTopology::build(track_list, space));
    raw_clip.topology = Rc::clone(&topology);
    lossy_clip.topology = Rc::clone(&topology);
    let clip_shell_metadata: Rc<[_]> =
        compute_clip_shell_distances(&raw_clip, &space_context).into();
    raw_clip.clip_shell_metadata = Rc::clone(&clip_shell_metadata);
    lossy_clip.clip_shell_metadata = Rc::clone(&clip_shell_metadata);

    optimize_looping(&mut lossy_clip, &space_context, &settings, &error_metric);
    convert_rotation_streams(&mut lossy_clip, settings.rotation_format);
    extract_clip_bone_ranges(&mut lossy_clip);
    compact_constant_streams(
        &mut lossy_clip,
        &space_context,
        track_list,
        &settings,
        &error_metric,
    );
    select_dropped_rotation_components(
        &mut lossy_clip,
        segmenting_settings,
        settings.rotation_format,
    );
    error_metric.set_clip_has_scale(lossy_clip.has_scale);

    let clip_range_data_size_ = if range_reduction.any() {
        normalize_clip_streams(&mut lossy_clip, range_reduction);
        clip_range_data_size(&lossy_clip, range_reduction, settings.rotation_format)
    } else {
        0
    };
    segment_streams(&mut lossy_clip, segmenting_settings);
    if range_reduction.any() && lossy_clip.segments.len() > 1 {
        extract_segment_bone_ranges(&mut lossy_clip);
        normalize_segment_streams(&mut lossy_clip, range_reduction);
    }

    quantize_streams(
        &mut lossy_clip,
        &settings,
        &raw_clip,
        &space_context,
        &error_metric,
    );

    let output_bone_mapping = create_output_track_mapping(track_list);
    let num_output_bones = output_bone_mapping.len() as u32;
    calculate_animated_data_size(&mut lossy_clip, &output_bone_mapping);

    // Remove whole keyframes as needed
    strip_keyframes(&mut lossy_clip, &settings);
    if remove_contributing_error {
        settings.metadata.include_contributing_error = false;
    }

    Ok(write_transform_buffer(
        track_list,
        &lossy_clip,
        &settings,
        track_type,
        default_scale,
        range_reduction,
        clip_range_data_size_,
        &output_bone_mapping,
        num_output_bones,
    ))
}

/// The second half of `compress_transform_track_list`: lays out and writes the compressed tracks.
#[expect(clippy::too_many_arguments)]
fn write_transform_buffer(
    track_list: &TrackArray,
    clip: &ClipContext,
    settings: &CompressionSettings,
    track_type: TrackType,
    default_scale: f32,
    range_reduction: RangeReduction,
    clip_range_data_size: u32,
    output_bone_mapping: &[u32],
    num_output_bones: u32,
) -> Vec<u8> {
    let num_segments = clip.segments.len() as u32;
    let has_trivial_defaults = has_trivial_default_values(track_list, clip);
    let constant_data_size = constant_data_size(clip);
    let format_per_track_data_size = format_per_track_data_size(clip, settings);
    let num_animated_variable_sub_tracks_padded = format_per_track_data_size;
    let num_sub_tracks_per_bone = if clip.has_scale { 3 } else { 2 };
    let num_sub_track_entries = num_output_bones.div_ceil(16) * num_sub_tracks_per_bone;
    let packed_sub_track_buffer_size = num_sub_track_entries * 4;
    let segment_start_indices_size = if num_segments > 1 {
        4 * (num_segments + 1)
    } else {
        0
    };
    let segment_header_type_size = if clip.has_stripped_keyframes {
        STRIPPED_SEGMENT_HEADER_SIZE
    } else {
        SEGMENT_HEADER_SIZE
    } as u32;
    let segment_headers_size = segment_header_type_size * num_segments;

    let mut buffer_size =
        RAW_BUFFER_HEADER_SIZE + TRACKS_HEADER_SIZE + TRANSFORM_TRACKS_HEADER_SIZE as u32;
    buffer_size = align_to(buffer_size, 4) + segment_start_indices_size;
    buffer_size = align_to(buffer_size, 4) + segment_headers_size;
    buffer_size = align_to(buffer_size, 4) + packed_sub_track_buffer_size;
    buffer_size = align_to(buffer_size, 4) + constant_data_size;
    buffer_size = align_to(buffer_size, 4) + clip_range_data_size;
    for segment in &clip.segments {
        buffer_size += format_per_track_data_size;
        buffer_size = align_to(buffer_size, 2) + segment.range_data_size;
        buffer_size = align_to(buffer_size, 4) + segment.animated_data_size;
    }

    let metadata = settings.metadata;
    let metadata_start_offset = align_to(buffer_size, 4);
    let list_name = metadata
        .include_track_list_name
        .then(|| write_track_list_name(track_list));
    let names = metadata
        .include_track_names
        .then(|| write_track_names(track_list, output_bone_mapping));
    let parents = metadata
        .include_parent_track_indices
        .then(|| write_parent_track_indices(track_list, output_bone_mapping));
    let descriptions = metadata
        .include_track_descriptions
        .then(|| write_track_descriptions(track_list, output_bone_mapping));
    let len = |v: &Option<Vec<u8>>| v.as_ref().map_or(0, |v| v.len() as u32);
    let contributing_error = metadata
        .include_contributing_error
        .then(|| write_contributing_error(clip));
    let mut metadata_size = len(&list_name);
    metadata_size = align_to(metadata_size, 4) + len(&names);
    metadata_size = align_to(metadata_size, 4) + len(&parents);
    metadata_size = align_to(metadata_size, 4) + len(&descriptions);
    metadata_size = align_to(metadata_size, 4) + len(&contributing_error);
    if metadata_size != 0 {
        buffer_size = align_to(align_to(buffer_size, 4) + metadata_size, 4)
            + OPTIONAL_METADATA_HEADER_SIZE as u32;
    } else {
        buffer_size += 15; // Ensure we have sufficient padding for unaligned 16 byte loads
    }

    let mut buffer = vec![0_u8; buffer_size as usize];
    // tracks_header
    put_u32(&mut buffer, 8, BufferTag::CompressedTracks as u32);
    buffer[12..14].copy_from_slice(&CompressedTracksVersion::LATEST.0.to_le_bytes());
    buffer[14] = 0; // uniformly sampled
    buffer[15] = track_type as u8;
    put_u32(&mut buffer, 16, num_output_bones);
    put_u32(
        &mut buffer,
        20,
        if num_output_bones != 0 {
            clip.num_samples
        } else {
            0
        },
    );
    put_u32(
        &mut buffer,
        24,
        if num_output_bones != 0 {
            clip.sample_rate.to_bits()
        } else {
            0
        },
    );
    let misc_packed = u32::from(clip.has_scale)
        | ((default_scale as u32 & 1) << 1)
        | ((settings.scale_format as u32) << 2)
        | ((settings.translation_format as u32) << 3)
        | ((settings.rotation_format as u32) << 4)
        | (u32::from(has_trivial_defaults) << 9)
        | (u32::from(clip.has_stripped_keyframes) << 10)
        | (u32::from(clip.looping_policy == SampleLoopingPolicy::Wrap) << 30)
        | (u32::from(metadata_size != 0) << 31);
    put_u32(&mut buffer, 28, misc_packed);

    // transform_tracks_header: the offsets are relative to it
    let header = TRANSFORM_HEADER_OFFSET;
    let [
        num_constant_rotations,
        num_constant_translations,
        num_constant_scales,
    ] = num_constant_samples(clip);
    let [
        num_animated_rotations,
        num_animated_translations,
        num_animated_scales,
    ] = num_animated_sub_tracks(&clip.segments[0]);
    let segment_start_indices_offset = align_to(TRANSFORM_TRACKS_HEADER_SIZE as u32, 4);
    let segment_headers_offset =
        align_to(segment_start_indices_offset + segment_start_indices_size, 4);
    let sub_track_types_offset = align_to(segment_headers_offset + segment_headers_size, 4);
    let constant_track_data_offset =
        align_to(sub_track_types_offset + packed_sub_track_buffer_size, 4);
    let clip_range_data_offset = align_to(constant_track_data_offset + constant_data_size, 4);
    for (i, value) in [
        num_segments,
        num_animated_variable_sub_tracks_padded,
        num_animated_rotations,
        num_animated_translations,
        num_animated_scales,
        num_constant_rotations,
        num_constant_translations,
        num_constant_scales,
        u32::MAX, // database_header_offset
        segment_headers_offset,
        sub_track_types_offset,
        constant_track_data_offset,
        clip_range_data_offset,
    ]
    .into_iter()
    .enumerate()
    {
        put_u32(&mut buffer, header + i as u32 * 4, value);
    }

    if num_segments > 1 {
        let mut offset = header + segment_start_indices_offset;
        for segment in &clip.segments {
            put_u32(&mut buffer, offset, segment.clip_sample_offset);
            offset += 4;
        }
        put_u32(&mut buffer, offset, u32::MAX);
    }

    // write_segment_headers
    let mut segment_data_offset = clip_range_data_offset + clip_range_data_size;
    let mut segment_data_offsets = Vec::with_capacity(num_segments as usize);
    for (segment_index, segment) in clip.segments.iter().enumerate() {
        let offset =
            header + segment_headers_offset + segment_index as u32 * segment_header_type_size;
        put_u32(&mut buffer, offset, segment.animated_pose_bit_size);
        put_u32(&mut buffer, offset + 4, segment.animated_rotation_bit_size);
        put_u32(
            &mut buffer,
            offset + 8,
            segment.animated_translation_bit_size,
        );
        put_u32(&mut buffer, offset + 12, segment_data_offset);
        if clip.has_stripped_keyframes {
            put_u32(&mut buffer, offset + 16, segment.hard_keyframes);
        }
        segment_data_offsets.push(segment_data_offset);
        segment_data_offset = align_to(segment_data_offset + format_per_track_data_size, 2);
        segment_data_offset = align_to(segment_data_offset + segment.range_data_size, 4);
        segment_data_offset += segment.animated_data_size;
    }

    write_packed_sub_track_types(
        clip,
        &mut buffer[(header + sub_track_types_offset) as usize..],
        output_bone_mapping,
    );
    if constant_data_size != 0 {
        write_constant_track_data(
            clip,
            settings.rotation_format,
            &mut buffer[(header + constant_track_data_offset) as usize..],
            output_bone_mapping,
        );
    }
    if range_reduction.any() {
        write_clip_range_data(
            clip,
            range_reduction,
            &mut buffer[(header + clip_range_data_offset) as usize..],
            output_bone_mapping,
        );
    }

    // write_segment_data: `get_segment_data` places the range data with the header values
    let has_uniform_scale_header = track_type == TrackType::Vqsf;
    let segment_range_data_size = if num_segments > 1 {
        let mut num_range_components = 6 * num_animated_variable_sub_tracks_padded;
        if has_uniform_scale_header && settings.scale_format.is_variable() {
            num_range_components -= 4 * num_animated_scales;
        }
        num_range_components
    } else {
        0
    };
    for (segment, &segment_data) in clip.segments.iter().zip(&segment_data_offsets) {
        let format_per_track_data = header + segment_data;
        let range_data = align_to(
            format_per_track_data + num_animated_variable_sub_tracks_padded,
            2,
        );
        let animated_data = align_to(range_data + segment_range_data_size, 4);
        if format_per_track_data_size != 0 {
            write_format_per_track_data(
                segment,
                clip,
                &mut buffer[format_per_track_data as usize..],
                output_bone_mapping,
            );
        }
        if segment.range_data_size != 0 {
            write_segment_range_data(
                segment,
                clip,
                range_reduction,
                &mut buffer[range_data as usize..],
                output_bone_mapping,
            );
        }
        if segment.animated_data_size != 0 {
            write_animated_track_data(
                segment,
                clip,
                &mut buffer[animated_data as usize..],
                output_bone_mapping,
            );
        }
    }

    if metadata_size != 0 {
        let metadata_header = buffer_size - OPTIONAL_METADATA_HEADER_SIZE as u32;
        let mut offset = metadata_start_offset;
        let mut fields = [u32::MAX; 5];
        let copy = |buffer: &mut [u8],
                    offset: &mut u32,
                    field: &mut u32,
                    bytes: &Option<Vec<u8>>,
                    align: bool| {
            if let Some(bytes) = bytes {
                if align {
                    *offset = align_to(*offset, 4);
                }
                *field = *offset;
                buffer[*offset as usize..*offset as usize + bytes.len()].copy_from_slice(bytes);
                *offset += bytes.len() as u32;
            }
        };
        let [f0, f1, f2, f3, f4] = &mut fields;
        copy(&mut buffer, &mut offset, f0, &list_name, false);
        copy(&mut buffer, &mut offset, f1, &names, true);
        copy(&mut buffer, &mut offset, f2, &parents, true);
        copy(&mut buffer, &mut offset, f3, &descriptions, true);
        copy(&mut buffer, &mut offset, f4, &contributing_error, true);
        for (i, field) in fields.iter().enumerate() {
            put_u32(&mut buffer, metadata_header + i as u32 * 4, *field);
        }
    }

    put_u32(&mut buffer, 0, buffer_size);
    let hash = hash32(&buffer[RAW_BUFFER_HEADER_SIZE as usize..]);
    put_u32(&mut buffer, 4, hash);
    buffer
}

/// `write_contributing_error`: one `keyframe_stripping_metadata_t` (20 bytes) per keyframe of the clip.
fn write_contributing_error(clip: &ClipContext) -> Vec<u8> {
    let mut out = Vec::with_capacity(clip.contributing_error.len() * 20);
    for entry in &clip.contributing_error {
        out.extend_from_slice(&entry.keyframe_index.to_le_bytes());
        out.extend_from_slice(&entry.segment_index.to_le_bytes());
        out.extend_from_slice(&entry.stripping_index.to_le_bytes());
        out.extend_from_slice(&entry.stripping_error.to_le_bytes());
        out.extend_from_slice(&[u8::from(entry.is_keyframe_trivial), 0, 0, 0]);
    }
    out
}

/// `strip_keyframes`: removes whole keyframes, in the order of their contributing error.
fn strip_keyframes(clip: &mut ClipContext, settings: &CompressionSettings) {
    if !settings.keyframe_stripping.is_enabled() {
        return; // We don't want to strip keyframes, nothing to do
    }
    let num_keyframes = clip.num_samples;
    let num_segments = clip.segments.len() as u32;
    for segment in &mut clip.segments {
        // `bitset_set_range(0, num_samples, true)`: the most significant bit is the first sample
        segment.hard_keyframes = if segment.num_samples >= 32 {
            u32::MAX
        } else {
            !(u32::MAX >> segment.num_samples)
        };
    }

    let num_movable_frames = if num_keyframes >= 2 {
        num_keyframes - num_segments * 2
    } else {
        0
    };
    let contributing_error = &clip.contributing_error;
    let mut num_keyframes_to_strip = 0;
    if settings.keyframe_stripping.strip_trivial {
        while num_keyframes_to_strip < num_movable_frames {
            if !contributing_error[num_keyframes_to_strip as usize].is_keyframe_trivial {
                break; // Found the first non-trivial keyframe
            }
            num_keyframes_to_strip += 1;
        }
    }
    while num_keyframes_to_strip < num_movable_frames {
        if contributing_error[num_keyframes_to_strip as usize].stripping_error
            > settings.keyframe_stripping.threshold
        {
            break; // The error exceeds our threshold, stop stripping keyframes
        }
        num_keyframes_to_strip += 1;
    }
    let num_proportion_keyframes_to_strip = num_movable_frames
        .min((settings.keyframe_stripping.proportion * num_keyframes as f32) as u32);
    num_keyframes_to_strip = num_keyframes_to_strip.max(num_proportion_keyframes_to_strip);

    let num_bits_saved: u32 = contributing_error[..num_keyframes_to_strip as usize]
        .iter()
        .map(|entry| clip.segments[entry.segment_index as usize].animated_pose_bit_size)
        .sum();
    let num_bytes_segment_overhead = (STRIPPED_SEGMENT_HEADER_SIZE - SEGMENT_HEADER_SIZE) as u32;
    let num_bytes_stripping_overhead = num_segments * num_bytes_segment_overhead;
    let num_bytes_saved = num_bits_saved / 8; // Round down to a full byte to be conservative
    if num_bytes_saved <= num_bytes_stripping_overhead {
        num_keyframes_to_strip = 0;
    }

    for index in 0..num_keyframes_to_strip as usize {
        let entry = clip.contributing_error[index];
        let segment = &mut clip.segments[entry.segment_index as usize];
        let segment_keyframe_index = entry.keyframe_index - segment.clip_sample_offset;
        segment.hard_keyframes &= !(1 << (31 - segment_keyframe_index));
        let num_stored_samples = segment.hard_keyframes.count_ones();
        let num_animated_data_bits = segment.animated_pose_bit_size * num_stored_samples;
        segment.animated_data_size = align_to(num_animated_data_bits, 8) / 8;
    }
    clip.has_stripped_keyframes = num_keyframes_to_strip != 0;
}

#[cfg(test)]
mod tests {
    use super::*;
    use acl_core::math::packing::unpack_vector3_u24_unsafe;

    /// Port of "`pack_vector3_24`" (`tests/sources/math/test_vector4_packing.cpp`) without the
    /// signed part: Rust has no `pack_vector3_s24`.
    #[test]
    fn pack_vector3_24() {
        for value in 0..256_u32 {
            // `unpack_scalar_unsigned(value, 8)`
            let value_unsigned = (value as f32 * (1.0 / 255.0)).min(1.0);
            let vec0 = Vector4f::splat(value_unsigned);
            let mut bytes = [0_u8; 16];
            bytes[..3].copy_from_slice(&pack_vector3_u24(vec0));
            // SAFETY: 16 readable bytes.
            let vec1 = unsafe { unpack_vector3_u24_unsafe(bytes.as_ptr()) };
            let (lhs, rhs) = (vec0.to_array(), vec1.to_array());
            assert!(
                (0..3).all(|lane| (lhs[lane] - rhs[lane]).abs() <= 1.0E-6),
                "value {value}"
            );
        }
    }
}
