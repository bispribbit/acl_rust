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

/// `create_output_track_mapping`: the input index of each output track. The tracks without an
/// output index are stripped from the output.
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

/// `has_trivial_default_values`: whether the default value of each sub-track is the identity.
fn has_trivial_default_values(track_list: &TrackArray, clip: &ClipContext) -> bool {
    let default_scale = clip.default_scale;
    // A VQ track has no scale, its default value uses this scale
    let vq_scale = Vector4f::splat(default_scale);
    // Additive clips and regular clips can have zero/one scale and be trivial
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
            // Not the identity
            return false;
        }
        if !near_equal3(desc.default_value.translation, 0.0) {
            // Not zero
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

/// `get_scale_packed_sample_size`: returns the size in bytes of a constant or full precision scale
/// sample in the compressed tracks.
///
/// A uniform scale (vqsf) stores only its X component. The compressor keeps the same value in
/// `[xyz]`.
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
    // Only use the first segment, it contains the necessary information
    for bone_stream in &clip.segments[0].bone_streams {
        if bone_stream.output_index == INVALID_TRACK_INDEX {
            // Stripped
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
    // Only use the first segment, it contains the necessary information
    for bone_stream in &clip.segments[0].bone_streams {
        if bone_stream.output_index == INVALID_TRACK_INDEX {
            // Stripped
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

/// `get_format_per_track_data_size`: also the number of animated variable sub-tracks, padded (1
/// byte per sub-track).
fn format_per_track_data_size(clip: &ClipContext, settings: &CompressionSettings) -> u32 {
    let is_rotation_variable = settings.rotation_format.is_variable();
    let is_translation_variable = settings.translation_format.is_variable();
    let is_scale_variable = settings.scale_format.is_variable();
    let mut size = 0;
    let mut num_animated_variable_rotations = 0;
    // Only use the first segment, it contains the necessary information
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
    // Rotations are padded for alignment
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
///
/// Data is ordered in groups of 4 animated sub-tracks (e.g rot0, rot1, rot2, rot3). Groups are
/// sorted per sub-track type. All rotation groups come first followed by translations then scales.
/// The last group of each sub-track may or may not have padding. The last group might be less than
/// 4 sub-tracks.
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

/// `calculate_animated_data_size`: the size of an animated pose and of the animated data of each
/// segment.
///
/// The number of components is 3 with a vector3 or a rotation, or 1 with a uniform scale.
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

/// `write_packed_sub_track_types`: each sub-track is 2 bits packed within a 32 bit entry.
///
/// All rotation types come first, followed by all translation types, and with scale types at the
/// end when present. A sub-track type never shares its last entry with the next type.
fn write_packed_sub_track_types(
    clip: &ClipContext,
    out: &mut [u8],
    output_bone_mapping: &[u32],
) -> u32 {
    // Only use the first segment, it contains the necessary information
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
            // Default
            0
        } else if is_constant {
            // Constant
            1
        } else {
            // Animated
            2
        }
    };
    // Write rotations
    write_types(&|bone| {
        let s = &segment.bone_streams[bone as usize];
        classify(s.is_rotation_default, s.is_rotation_constant)
    });
    // Write translations
    write_types(&|bone| {
        let s = &segment.bone_streams[bone as usize];
        classify(s.is_translation_default, s.is_translation_constant)
    });
    if clip.has_scale {
        // Write scales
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
    // Only use the first segment, it contains the necessary information
    let segment = &clip.segments[0];
    let mut offset = 0;
    let mut write = |out: &mut [u8], bytes: &[u8]| {
        out[offset..offset + bytes.len()].copy_from_slice(bytes);
        offset += bytes.len();
    };
    // If our rotation format drops a component, we swizzle the data to store XXXX, YYYY, ZZZZ
    // With a drop largest format, bit 30 of [x] and [y] holds the index of the dropped component,
    // see `encode_dropped_component_in_floats`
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
    // Write rotations first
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
    // Next, write translations
    for &bone_index in output_bone_mapping {
        let bone_stream = &segment.bone_streams[bone_index as usize];
        if !bone_stream.is_translation_default && bone_stream.is_translation_constant {
            let size = bone_stream.translations.sample_size as usize;
            write(out, &bone_stream.translations.raw_sample_bytes(0)[..size]);
        }
    }
    // Finally, write scales
    if clip.has_scale {
        for &bone_index in output_bone_mapping {
            let bone_stream = &segment.bone_streams[bone_index as usize];
            if !bone_stream.is_scale_default && bone_stream.is_scale_constant {
                let size = if clip.has_uniform_scale {
                    // A uniform scale stores only its X component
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

/// `write_clip_range_data`: the minimum and the extent of each animated sub-track, in the order of
/// [`animated_groups`].
fn write_clip_range_data(
    clip: &ClipContext,
    range_reduction: RangeReduction,
    out: &mut [u8],
    output_bone_mapping: &[u32],
) -> u32 {
    // Only use the first segment, it contains the necessary information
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
                // 2x float3f or float4f, we swizzle into SOA form:
                // min.xxxx, min.yyyy, min.zzzz, (min.wwww), extent.xxxx, extent.yyyy, extent.zzzz,
                // (extent.wwww)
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
                // 2x float, a uniform scale stores only its X component
                for &bone in &bones {
                    let (min, extent) = range(bone);
                    put_f32s(out, &mut offset, [min[0], extent[0]]);
                }
            }
            _ => {
                // 2x float3f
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

/// `write_segment_range_data`: the range of each animated sub-track, quantized on 8 bits, in the
/// order of [`animated_groups`].
///
/// ```text
/// normalized value is between [0.0 .. 1.0]
/// value = (normalized value * range extent) + range min
/// normalized value = (value - range min) / range extent
/// ```
fn write_segment_range_data(
    segment: &SegmentContext,
    clip: &ClipContext,
    range_reduction: RangeReduction,
    out: &mut [u8],
    output_bone_mapping: &[u32],
) -> u32 {
    // A uniform scale stores only its X component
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
        // For rotations contains: min.xxxx, min.yyyy, min.zzzz, extent.xxxx, extent.yyyy,
        // extent.zzzz
        // For trans/scale: min0.xyz, extent0.xyz, min1.xyz, extent1.xyz, min2.xyz, extent2.xyz,
        // min3.xyz, extent3.xyz
        // For a uniform scale: min0.x, extent0.x, min1.x, extent1.x, min2.x, extent2.x, min3.x,
        // extent3.x
        // To keep decompression simpler, rotations are padded to 4 elements even if the last group
        // is partial
        let mut group = [0_u8; 24];
        for (group_size, &bone_index) in bones.iter().enumerate() {
            let bone_stream = &segment.bone_streams[bone_index as usize];
            let bone_range = segment.ranges.get(bone_index as usize);
            match group_type {
                SubTrackType::Rotation => {
                    if is_constant_bit_rate(bone_stream.rotations.bit_rate) {
                        // The range holds the constant sample, 16 bits per component. Swizzle into
                        // SOA form:
                        // sample.x top 8 bits, sample.x bottom 8 bits, then the same for sample.y
                        // and sample.z
                        let sample = bone_stream.rotations.raw_sample_bytes(0);
                        for (k, byte) in [1, 0, 3, 2, 5, 4].into_iter().enumerate() {
                            group[group_size + k * 4] = sample[byte];
                        }
                    } else {
                        // Swizzle into SOA form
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
                        // The sample has 16 bits per component, X comes first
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

/// `write_format_per_track_data`: 1 byte per animated variable sub-track, in the order of
/// [`animated_groups`].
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
        // To keep decompression simpler, rotations are padded to 4 elements even if the last group
        // is partial
        let mut group = [0_u8; 4];
        for (group_size, &bone_index) in bones.iter().enumerate() {
            let bone_stream = &segment.bone_streams[bone_index as usize];
            let mut encoded_dropped_component = 0;
            let bit_rate = match group_type {
                SubTrackType::Rotation => {
                    // With the quatf_drop_largest_variable format, bits [5, 6] hold the index of
                    // the rotation component that the segment drops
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
            // We only have 25 bit rates and the largest number of bits is 32 (highest bit rate).
            // This would require 6 bits to store in the per sub-track metadata but it would leave
            // most of the entries unused.
            // Instead, we store the number of bits on 5 bits which has a max value of 31. To do so,
            // we remap 32 to 31 since that value is unused.
            // This leaves 3 unused bits in our per sub-track metadata. They are used as follows:
            //    - Bits [5, 6]: with the quatf_drop_largest_variable format, the index of the
            //      rotation component that the segment drops, see `encode_dropped_component`. W has
            //      the value 0.
            //    - Bit 7: unused, later it can tell if a rotation contains 3 or 4 components (to
            //      allow mixing full quats in with packed quats)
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
///
/// `num_components` is 3 with a vector3 or a rotation, or 1 with a uniform scale. A uniform scale
/// writes only its X component: the X bits come first in a packed sample.
/// The sample must be animated: with a constant bit rate, our constant sample is stored in the
/// range information.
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
///
/// Data is sorted first by time, second by bone. This ensures that all bones are contiguous in
/// memory when we sample a particular time. The samples at a particular time are in the order of
/// [`animated_groups`].
fn write_animated_track_data(
    segment: &SegmentContext,
    clip: &ClipContext,
    out: &mut [u8],
    output_bone_mapping: &[u32],
) -> u32 {
    let has_stripped_keyframes = clip.has_stripped_keyframes;
    let num_scale_components = if clip.has_uniform_scale { 1 } else { 3 };
    // We want a group of every animated track
    // For animated samples, when we have a constant bit rate (bit rate 0), we do not store samples
    // and as such the group that contains that sub-track won't contain 4 samples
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
    // An empty track array has no type, we use vqvf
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
    // If we have no additive base, our additive format is always none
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

    // Segmenting settings are an implementation detail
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
    // If every track retains full precision, we disable segmenting since it provides no benefit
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
    // If we want the optional track descriptions, make sure to include the parent track indices
    if settings.metadata.include_track_descriptions {
        settings.metadata.include_parent_track_indices = true;
    }
    // Variable bit rate tracks need range reduction
    // Full precision tracks do not need range reduction since samples are stored raw
    let range_reduction = RangeReduction {
        rotations: settings.rotation_format.is_variable(),
        translations: settings.translation_format.is_variable(),
        scales: settings.scale_format.is_variable(),
    };

    let additive_format = transform_base.format;
    // Our default scale is 1.0 if we have no additive base or if we don't use `additive1`,
    // otherwise it is 0.0
    // With the `custom` format, the base adapter gives it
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
    // Sample the base one time, compression reads the base poses from the space context
    let space_context = SpaceContext::new(
        space,
        &transform_base,
        base_clip.as_ref(),
        track_list,
        raw_clip.num_samples,
        raw_clip.sample_rate,
        raw_clip.duration,
    );

    // Clip topology metadata, not specific to clip context
    let topology = Rc::new(ClipTopology::build(track_list, space));
    raw_clip.topology = Rc::clone(&topology);
    lossy_clip.topology = Rc::clone(&topology);
    // Topology dependent data, not specific to clip context
    let clip_shell_metadata: Rc<[_]> =
        compute_clip_shell_distances(&raw_clip, &space_context).into();
    raw_clip.clip_shell_metadata = Rc::clone(&clip_shell_metadata);
    lossy_clip.clip_shell_metadata = Rc::clone(&clip_shell_metadata);

    // Wrap instead of clamp if we loop
    optimize_looping(&mut lossy_clip, &space_context, &settings, &error_metric);
    // Convert our rotations if we need to
    convert_rotation_streams(&mut lossy_clip, settings.rotation_format);
    // Extract our clip ranges now, we need it for compacting the constant streams
    extract_clip_bone_ranges(&mut lossy_clip);
    // Compact and collapse the constant streams
    compact_constant_streams(
        &mut lossy_clip,
        &space_context,
        track_list,
        &settings,
        &error_metric,
    );
    // With a drop largest rotation format, select the rotation component that each segment drops
    select_dropped_rotation_components(
        &mut lossy_clip,
        segmenting_settings,
        settings.rotation_format,
    );
    // We now know whether the clip has scale
    error_metric.set_clip_has_scale(lossy_clip.has_scale);

    let clip_range_data_size_ = if range_reduction.any() {
        // Normalize our samples into the clip wide ranges per bone
        normalize_clip_streams(&mut lossy_clip, range_reduction);
        clip_range_data_size(&lossy_clip, range_reduction, settings.rotation_format)
    } else {
        0
    };
    segment_streams(&mut lossy_clip, segmenting_settings);
    // If we have a single segment, skip segment range reduction since it won't help
    if range_reduction.any() && lossy_clip.segments.len() > 1 {
        // Extract and fixup our segment wide ranges per bone
        extract_segment_bone_ranges(&mut lossy_clip);
        // Normalize our samples into the segment wide ranges per bone
        normalize_segment_streams(&mut lossy_clip, range_reduction);
    }

    // Find how many bits we need per sub-track and quantize everything
    quantize_streams(
        &mut lossy_clip,
        &settings,
        &raw_clip,
        &space_context,
        &error_metric,
    );

    let output_bone_mapping = create_output_track_mapping(track_list);
    let num_output_bones = output_bone_mapping.len() as u32;
    // Calculate the pose size, we need it to estimate savings when stripping keyframes
    calculate_animated_data_size(&mut lossy_clip, &output_bone_mapping);

    // Remove whole keyframes as needed
    strip_keyframes(&mut lossy_clip, &settings);
    if remove_contributing_error {
        settings.metadata.include_contributing_error = false;
    }

    // Compression is done! Time to pack things.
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
    // Calculate how many sub-track packed entries we have
    // Each sub-track is 2 bits packed within a 32 bit entry
    // For each sub-track type, we round up to simplify bookkeeping
    // For example, if we have 3 tracks made up of rotation/translation we'll have one entry for
    // each with unused padding
    // All rotation types come first, followed by all translation types, and with scale types at the
    // end when present
    let num_sub_tracks_per_bone = if clip.has_scale { 3 } else { 2 };
    let num_sub_track_entries = num_output_bones.div_ceil(16) * num_sub_tracks_per_bone;
    let packed_sub_track_buffer_size = num_sub_track_entries * 4;
    // Adding an extra index at the end to delimit things, the index is always invalid: 0xFFFFFFFF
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

    // Per clip data: the headers, the segment start indices, the segment headers, the packed
    // sub-track types sorted by type, the constant track data and the range data, each aligned to 4
    // bytes
    let mut buffer_size =
        RAW_BUFFER_HEADER_SIZE + TRACKS_HEADER_SIZE + TRANSFORM_TRACKS_HEADER_SIZE as u32;
    buffer_size = align_to(buffer_size, 4) + segment_start_indices_size;
    buffer_size = align_to(buffer_size, 4) + segment_headers_size;
    buffer_size = align_to(buffer_size, 4) + packed_sub_track_buffer_size;
    buffer_size = align_to(buffer_size, 4) + constant_data_size;
    buffer_size = align_to(buffer_size, 4) + clip_range_data_size;
    // Per segment data: the format per track data, the range data (aligned to 2 bytes) and the
    // animated track data (aligned to 4 bytes)
    for segment in &clip.segments {
        buffer_size += format_per_track_data_size;
        buffer_size = align_to(buffer_size, 2) + segment.range_data_size;
        buffer_size = align_to(buffer_size, 4) + segment.animated_data_size;
    }

    // Optional metadata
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
    // The optional metadata header is last
    if metadata_size != 0 {
        buffer_size = align_to(align_to(buffer_size, 4) + metadata_size, 4)
            + OPTIONAL_METADATA_HEADER_SIZE as u32;
    } else {
        buffer_size += 15; // Ensure we have sufficient padding for unaligned 16 byte loads
    }

    let mut buffer = vec![0_u8; buffer_size as usize];
    // Write our primary header (tracks_header)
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

    // Write our transform tracks header (transform_tracks_header): the offsets are relative to it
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
        // Write our sentinel value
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

    // The optional metadata header is last, its offsets are relative to the start of the compressed
    // tracks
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

    // Finish the compressed tracks raw buffer header
    put_u32(&mut buffer, 0, buffer_size);
    // Hash everything but the raw buffer header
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
    // Initialize which keyframes are retained, we'll strip them later
    for segment in &mut clip.segments {
        // `bitset_set_range(0, num_samples, true)`: the most significant bit is the first sample
        segment.hard_keyframes = if segment.num_samples >= 32 {
            u32::MAX
        } else {
            !(u32::MAX >> segment.num_samples)
        };
    }

    // First determine how many we wish to strip based on proportion
    // A frame is movable if it isn't the first or last frame of a segment
    // If we have more than 1 frame, we can remove 2 frames per segment
    // We know that the only way to get a segment with 1 frame is if the whole clip contains a
    // single frame and thus has one segment
    // If we have 0 or 1 frame, none are movable
    let num_movable_frames = if num_keyframes >= 2 {
        num_keyframes - num_segments * 2
    } else {
        0
    };
    let contributing_error = &clip.contributing_error;
    let mut num_keyframes_to_strip = 0;
    // First, we strip the trivial keyframes
    if settings.keyframe_stripping.strip_trivial {
        // We only strip the ones that have the lowest error
        // Since the error depends on the order in which keyframes are removed, a trivial keyframe
        // might only become trivial after another keyframe that isn't trivial is removed.
        while num_keyframes_to_strip < num_movable_frames {
            if !contributing_error[num_keyframes_to_strip as usize].is_keyframe_trivial {
                break; // Found the first non-trivial keyframe
            }
            num_keyframes_to_strip += 1;
        }
    }
    // Then scan starting until we find our threshold if its above the proportion
    // We removed trivial keyframes above, meaning the error should be below our desired threshold
    // or it's low enough not to matter
    // Since the error depends on the order in which keyframes are removed, we process the threshold
    // first as it could decrease
    while num_keyframes_to_strip < num_movable_frames {
        if contributing_error[num_keyframes_to_strip as usize].stripping_error
            > settings.keyframe_stripping.threshold
        {
            break; // The error exceeds our threshold, stop stripping keyframes
        }
        num_keyframes_to_strip += 1;
    }
    // Make sure to at least remove as many as the proportion we want
    let num_proportion_keyframes_to_strip = num_movable_frames
        .min((settings.keyframe_stripping.proportion * num_keyframes as f32) as u32);
    num_keyframes_to_strip = num_keyframes_to_strip.max(num_proportion_keyframes_to_strip);

    // Check if stripping our keyframes actually saves any memory
    // Stripping requires us to add a small header per segment, we need to offset that cost
    let num_bits_saved: u32 = contributing_error[..num_keyframes_to_strip as usize]
        .iter()
        .map(|entry| clip.segments[entry.segment_index as usize].animated_pose_bit_size)
        .sum();
    let num_bytes_segment_overhead = (STRIPPED_SEGMENT_HEADER_SIZE - SEGMENT_HEADER_SIZE) as u32;
    let num_bytes_stripping_overhead = num_segments * num_bytes_segment_overhead;
    let num_bytes_saved = num_bits_saved / 8; // Round down to a full byte to be conservative
    // If we don't save enough memory, don't strip anything
    if num_bytes_saved <= num_bytes_stripping_overhead {
        num_keyframes_to_strip = 0;
    }

    // Now that we know how many keyframes to strip, remove them
    for index in 0..num_keyframes_to_strip as usize {
        let entry = clip.contributing_error[index];
        let segment = &mut clip.segments[entry.segment_index as usize];
        let segment_keyframe_index = entry.keyframe_index - segment.clip_sample_offset;
        segment.hard_keyframes &= !(1 << (31 - segment_keyframe_index));
        // Update how much animated data we have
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
