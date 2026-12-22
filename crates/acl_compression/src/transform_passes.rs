// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The passes of transform compression before quantization: port of `optimize_looping.transform.h`,
//! `convert_rotation.transform.h`, `compact.transform.h`, `drop_component.transform.h`,
//! `normalize.transform.h` and `segment.transform.h`.
#![expect(
    clippy::float_cmp,
    reason = "bit-exact port: these comparisons are exact in the C++ library, a tolerance would change the output"
)]
#![expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "hot path: the negated comparisons keep the NaN behavior of the C++ comparisons they port"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "hot path: bounds-checked access costs measurable speed against the C++ library; indices come from the clip layout"
)]

use super::clip_context::{
    ClipContext, INVALID_BIT_RATE, SegmentContext, SpaceContext, StreamFormat, TrackStream,
    TrackStreamRange, TransformRange, TransformStreams, clamp_scale_to_floor, transform_track_desc,
};
use super::metric::{ErrorMetric, Xform};
use super::rtm::{vector_max, vector_min};
use super::settings::CompressionSettings;
use super::track_array::TrackArray;
use acl_core::math::quatf::{
    decode_dropped_component_from_floats, encode_dropped_component_in_floats, quat_drop_component,
    quat_get_largest_component,
};
use acl_core::math::scalar;
use acl_core::math::transform::Vqvf;
use acl_core::math::{Quatf, Vector4f};
use acl_core::types::{
    INVALID_TRACK_INDEX, RotationFormat, RotationVariant, SampleLoopingPolicy, VectorFormat,
};
use alloc::{vec, vec::Vec};
use core::ops::{Add as _, Mul as _, Sub as _};

/// `compression_segmenting_settings`: encapsulates all the compression settings related to
/// segmenting.
///
/// Segmenting ensures that large clips are split into smaller segments and compressed independently
/// to allow a smaller memory footprint as well as faster compression and decompression.
/// See also: <https://nfrechette.github.io/2016/11/10/anim_compression_uniform_segmenting/>
#[derive(Clone, Copy, Debug)]
pub struct SegmentingSettings {
    /// How many samples to try and fit in our segments. Defaults to 16.
    pub ideal_num_samples: u32,
    /// Maximum number of samples per segment. Defaults to 31.
    pub max_num_samples: u32,
}

impl Default for SegmentingSettings {
    fn default() -> Self {
        Self {
            ideal_num_samples: 16,
            max_num_samples: 31,
        }
    }
}

/// `range_reduction_flags8`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RangeReduction {
    pub rotations: bool,
    pub translations: bool,
    pub scales: bool,
}

impl RangeReduction {
    pub const fn any(self) -> bool {
        self.rotations || self.translations || self.scales
    }
}

/// `k_segment_range_reduction_num_bits_per_component`
pub const SEGMENT_RANGE_REDUCTION_NUM_BITS_PER_COMPONENT: u32 = 8;
/// `k_segment_range_reduction_num_bytes_per_component`
pub const SEGMENT_RANGE_REDUCTION_NUM_BYTES_PER_COMPONENT: u32 = 1;

/// `rtm::quat_ensure_positive_w` (SSE: the sign of w flips every component).
pub fn quat_ensure_positive_w(input: Quatf) -> Quatf {
    let sign = input.0.and(Vector4f::splat(-0.0)).dup_w();
    Quatf::from_vector(input.0.xor(sign))
}

fn vector_set_w(vector: Vector4f, w: f32) -> Vector4f {
    let [x, y, z, _] = vector.to_array();
    Vector4f::new(x, y, z, w)
}

fn vector_all_equal(lhs: Vector4f, rhs: Vector4f) -> bool {
    let (l, r) = (lhs.to_array(), rhs.to_array());
    (0..4).all(|i| l[i] == r[i])
}

fn vector_all_equal3(lhs: Vector4f, rhs: Vector4f) -> bool {
    let (l, r) = (lhs.to_array(), rhs.to_array());
    (0..3).all(|i| l[i] == r[i])
}

// optimize_looping.transform.h

/// `is_clip_looping` with the clip context adapter: detects if our last sample matches the first,
/// if it does we are looping and we can remove the last sample and wrap instead of clamping.
pub fn is_clip_looping(
    raw_clip: &ClipContext,
    space_context: &SpaceContext,
    error_metric: &ErrorMetric,
) -> bool {
    let num_samples = raw_clip.num_samples;
    let num_transforms = raw_clip.num_bones as usize;
    if num_samples <= 1 || num_transforms == 0 {
        // We have 1 or fewer samples, can't wrap, or no data present
        return false;
    }
    let has_scale = true; // We assume we have scale for simplicity
    let first_sample_index = 0;
    let last_sample_index = num_samples - 1;
    let dirty: Vec<u32> = (0..num_transforms as u32).collect();
    let parents: Vec<u32> = raw_clip
        .metadata
        .iter()
        .map(|meta| meta.parent_index)
        .collect();
    // Sample our transforms in local space
    let mut first: Vec<Vqvf> = (0..num_transforms as u32)
        .map(|i| raw_clip.transform_sample(i, first_sample_index))
        .collect();
    let mut last: Vec<Vqvf> = (0..num_transforms as u32)
        .map(|i| raw_clip.transform_sample(i, last_sample_index))
        .collect();
    // Apply our base if we have one
    // We compare the first and last samples of the clip with the first and last samples of the base
    if space_context.has_base() {
        error_metric.apply_additive_to_base(
            has_scale,
            &dirty,
            space_context.base_pose_at_base_sample(0),
            &mut first,
        );
        let last_base = space_context.num_base_samples() - 1;
        error_metric.apply_additive_to_base(
            has_scale,
            &dirty,
            space_context.base_pose_at_base_sample(last_base),
            &mut last,
        );
    }

    let mut local = vec![Xform::default(); num_transforms];
    let mut object_first = vec![Xform::default(); num_transforms];
    let mut object_last = vec![Xform::default(); num_transforms];
    let mut check_wrapping = |first: &[Vqvf], last: &[Vqvf]| {
        // Convert to the transform type of the error metric, then to object space
        error_metric.convert_transforms(has_scale, &dirty, first, &mut local);
        error_metric.local_to_object_space(has_scale, &dirty, &parents, &local, &mut object_first);
        error_metric.convert_transforms(has_scale, &dirty, last, &mut local);
        error_metric.local_to_object_space(has_scale, &dirty, &parents, &local, &mut object_last);
        (0..num_transforms).all(|i| {
            let meta = &raw_clip.metadata[i];
            let precision_sq = meta.precision * meta.precision;
            let error_sq = error_metric.error_squared(
                has_scale,
                meta.shell_distance,
                &object_first[i],
                &object_last[i],
            );
            // If our error exceeds the desired precision, we are not wrapping
            error_sq <= precision_sq || error_sq.is_nan()
        })
    };

    let mut is_wrapping = check_wrapping(&first, &last);
    // If the first and last poses match, check again with small and zero scales clamped so a zero
    // ancestor scale does not hide child mismatches between the first and last frames
    if is_wrapping && !raw_clip.clip_shell_metadata.is_empty() {
        let mut any_clamped = false;
        for transform_index in 0..num_transforms {
            let shell = &raw_clip.clip_shell_metadata[transform_index];
            if !shell.needs_scale_clamp {
                continue;
            }
            let floor = shell.scale_floor();
            let first_scale = first[transform_index].scale;
            let last_scale = last[transform_index].scale;
            // The sign of the floor comes from the first scale for both samples
            let signed_floor = signed_scale_floor(first_scale, floor);
            let clamped_first = clamp_scale_to_signed_floor(first_scale, floor, signed_floor);
            let clamped_last = clamp_scale_to_signed_floor(last_scale, floor, signed_floor);
            if !vector_all_equal3(clamped_first, first_scale)
                || !vector_all_equal3(clamped_last, last_scale)
            {
                first[transform_index].scale = clamped_first;
                last[transform_index].scale = clamped_last;
                any_clamped = true;
            }
        }
        if any_clamped {
            is_wrapping = check_wrapping(&first, &last);
        }
    }
    is_wrapping
}

/// `get_signed_scale_floor`: returns a vector with magnitude `scale_floor` and the sign of
/// `raw_scale` on each axis (+floor when `raw_scale >= 0.0`, -floor when `raw_scale < 0.0`).
pub fn signed_scale_floor(raw_scale: Vector4f, scale_floor: Vector4f) -> Vector4f {
    let (s, f) = (raw_scale.to_array(), scale_floor.to_array());
    Vector4f::new(
        if s[0] < 0.0 { -f[0] } else { f[0] },
        if s[1] < 0.0 { -f[1] } else { f[1] },
        if s[2] < 0.0 { -f[2] } else { f[2] },
        if s[3] < 0.0 { -f[3] } else { f[3] },
    )
}

/// `clamp_scale_to_floor(scale, scale_floor, signed_scale_floor)`: clamps each scale component
/// whose magnitude is below `scale_floor` to `signed_floor`.
pub fn clamp_scale_to_signed_floor(
    scale: Vector4f,
    scale_floor: Vector4f,
    signed_floor: Vector4f,
) -> Vector4f {
    let (s, f, sf) = (
        scale.to_array(),
        scale_floor.to_array(),
        signed_floor.to_array(),
    );
    let lane = |i: usize| if s[i].abs() < f[i] { sf[i] } else { s[i] };
    Vector4f::new(lane(0), lane(1), lane(2), lane(3))
}

/// `optimize_looping`
pub fn optimize_looping(
    context: &mut ClipContext,
    space_context: &SpaceContext,
    settings: &CompressionSettings,
    error_metric: &ErrorMetric,
) {
    if !settings.optimize_loops || context.looping_policy == SampleLoopingPolicy::Wrap {
        // We don't want to optimize loops or it is already optimized, nothing to do
        return;
    }
    if settings.rotation_format == RotationFormat::QuatfFull
        && settings.translation_format == VectorFormat::Vector3fFull
        && settings.scale_format == VectorFormat::Vector3fFull
    {
        return; // We requested raw data, don't optimize anything
    }
    if context.num_samples <= 1 || context.num_bones == 0 {
        // We have 1 or fewer samples, can't wrap, or no data present
        return;
    }
    if is_clip_looping(context, space_context, error_metric) {
        // Our last sample matches the first, we can wrap
        context.num_samples -= 1;
        context.looping_policy = SampleLoopingPolicy::Wrap;
        let has_scale = context.has_scale;
        let segment = &mut context.segments[0];
        segment.num_samples -= 1;
        for bone_stream in &mut segment.bone_streams {
            bone_stream.rotations.strip_last_sample();
            bone_stream.translations.strip_last_sample();
            if has_scale {
                bone_stream.scales.strip_last_sample();
            }
        }
    }
}

// convert_rotation.transform.h

/// `convert_rotation_streams`: converts our rotation streams in place into the full precision
/// format of the variant of `rotation_format`.
///
/// We assume that the original format is `QuatfFull`. For all other formats, we keep the same
/// sample size.
pub fn convert_rotation_streams(context: &mut ClipContext, rotation_format: RotationFormat) {
    let high_precision_format = rotation_format.variant().highest_precision();
    for segment in &mut context.segments {
        for bone_stream in &mut segment.bone_streams {
            let num_samples = bone_stream.rotations.num_samples;
            let sample_rate = bone_stream.rotations.sample_rate;
            let mut converted = TrackStream::new(
                num_samples,
                16,
                sample_rate,
                StreamFormat::Rotation(high_precision_format),
                INVALID_BIT_RATE,
            );
            for sample_index in 0..num_samples {
                let mut rotation =
                    Quatf::from_vector(bone_stream.rotations.raw_vector(sample_index));
                if matches!(
                    high_precision_format,
                    RotationFormat::QuatfDropWFull | RotationFormat::QuatfDropLargestFull
                ) {
                    // Drop W, we just ensure it is positive and write it back, the W component can
                    // be ignored afterwards
                    // A drop largest format drops W until `select_dropped_rotation_components` runs
                    rotation = quat_ensure_positive_w(rotation);
                }
                converted.set_raw_vector(sample_index, rotation.to_vector());
            }
            bone_stream.rotations = converted;
        }
    }
}

// normalize.transform.h

/// `calculate_track_range`
pub fn calculate_track_range(stream: &TrackStream, is_vector4: bool) -> TrackStreamRange {
    let num_samples = stream.num_samples;
    if num_samples == 0 {
        return TrackStreamRange::from_min_max(Vector4f::zero(), Vector4f::zero());
    }
    let mut min = Vector4f::splat(1e10);
    let mut max = Vector4f::splat(-1e10);
    for sample_index in 0..num_samples {
        let sample = stream.raw_vector(sample_index);
        min = vector_min(min, sample);
        max = vector_max(max, sample);
    }
    // Set the 4th component to zero if we don't need it
    if !is_vector4 {
        min = vector_set_w(min, 0.0);
        max = vector_set_w(max, 0.0);
    }
    TrackStreamRange::from_min_max(min, max)
}

/// `calculate_rotation_track_range`: returns the range of a rotation stream.
///
/// With the `QuatfDropLargestFull` format, bit 30 of `[x]` and `[y]` of a sample holds the index of
/// its dropped component, we ignore it: see [`encode_dropped_component_in_floats`].
fn calculate_rotation_track_range(stream: &TrackStream) -> TrackStreamRange {
    if stream.rotation_format() != RotationFormat::QuatfDropLargestFull {
        return calculate_track_range(stream, true);
    }
    let num_samples = stream.num_samples;
    if num_samples == 0 {
        return TrackStreamRange::from_min_max(Vector4f::zero(), Vector4f::zero());
    }
    let mut min = Vector4f::splat(1e10);
    let mut max = Vector4f::splat(-1e10);
    for sample_index in 0..num_samples {
        let (sample, _) = decode_dropped_component_from_floats(stream.raw_vector(sample_index));
        min = vector_min(min, sample);
        max = vector_max(max, sample);
    }
    TrackStreamRange::from_min_max(min, max)
}

/// `extract_bone_ranges_impl`
fn extract_bone_ranges(segment: &SegmentContext, has_scale: bool) -> Vec<TransformRange> {
    segment
        .bone_streams
        .iter()
        .map(|bone_stream| TransformRange {
            rotation: calculate_rotation_track_range(&bone_stream.rotations),
            translation: calculate_track_range(&bone_stream.translations, false),
            scale: if has_scale {
                calculate_track_range(&bone_stream.scales, false)
            } else {
                TrackStreamRange::default()
            },
        })
        .collect()
}

/// `extract_clip_bone_ranges`
pub fn extract_clip_bone_ranges(context: &mut ClipContext) {
    context.ranges = extract_bone_ranges(&context.segments[0], context.has_scale);
}

/// `extract_segment_bone_ranges`: segment ranges are always normalized and live between
/// `[0.0 ... 1.0]`.
pub fn extract_segment_bone_ranges(context: &mut ClipContext) {
    let one = Vector4f::splat(1.0);
    let zero = Vector4f::zero();
    let max_range_value_flt = ((1u32 << SEGMENT_RANGE_REDUCTION_NUM_BITS_PER_COMPONENT) - 1) as f32;
    let max_range_value = Vector4f::splat(max_range_value_flt);
    let inv_max_range_value = Vector4f::splat(1.0 / max_range_value_flt);
    let clamp = |v: Vector4f| vector_min(max_range_value, vector_max(zero, v));
    let select = |mask: [bool; 4], a: Vector4f, b: Vector4f| {
        let (a, b) = (a.to_array(), b.to_array());
        Vector4f::new(
            if mask[0] { a[0] } else { b[0] },
            if mask[1] { a[1] } else { b[1] },
            if mask[2] { a[2] } else { b[2] },
            if mask[3] { a[3] } else { b[3] },
        )
    };
    let map = |v: Vector4f, f: fn(f32) -> f32| {
        let a = v.to_array();
        Vector4f::new(f(a[0]), f(a[1]), f(a[2]), f(a[3]))
    };
    let fixup_range = |range: &TrackStreamRange| {
        // In our compressed format, we store the minimum value of the track range quantized on 8
        // bits.
        // To get the best accuracy, we pick the value closest to the true minimum that is slightly
        // lower.
        // This is to ensure that we encompass the lowest value even after quantization.
        let range_min = range.min;
        let scaled_min = range_min.mul(max_range_value);
        let quantized_min0 = clamp(map(scaled_min, scalar::floor));
        let quantized_min1 = vector_max(quantized_min0.sub(one), zero);
        let padded_range_min0 = quantized_min0.mul(inv_max_range_value);
        let padded_range_min1 = quantized_min1.mul(inv_max_range_value);
        // Check if min0 is below or equal to our original range minimum value, if it is, it is good
        // enough to use otherwise min1 is guaranteed to be lower.
        let (p0, rm) = (padded_range_min0.to_array(), range_min.to_array());
        let is_min0_lower = [
            p0[0] <= rm[0],
            p0[1] <= rm[1],
            p0[2] <= rm[2],
            p0[3] <= rm[3],
        ];
        let padded_range_min = select(is_min0_lower, padded_range_min0, padded_range_min1);

        // The story is different for the extent. We do not store the max, instead we use the extent
        // for performance reasons: a single mul/add is required to reconstruct the original value.
        // Now that our minimum value changed, our extent also changed.
        // We want to pick the extent value that brings us closest to our original max value while
        // being slightly larger to encompass it.
        let range_extent = range.max.sub(padded_range_min);
        let scaled_extent = range_extent.mul(max_range_value);
        let quantized_extent0 = clamp(map(scaled_extent, scalar::ceil));
        let quantized_extent1 = vector_min(quantized_extent0.add(one), max_range_value);
        let padded_range_extent0 = quantized_extent0.mul(inv_max_range_value);
        let padded_range_extent1 = quantized_extent1.mul(inv_max_range_value);
        // Check if extent0 is above or equal to our unpadded range extent value, if it is, it is
        // good enough to use otherwise extent1 is guaranteed to be higher.
        let (e0, re) = (padded_range_extent0.to_array(), range_extent.to_array());
        let is_extent0_higher = [
            e0[0] >= re[0],
            e0[1] >= re[1],
            e0[2] >= re[2],
            e0[3] >= re[3],
        ];
        let padded_range_extent = select(
            is_extent0_higher,
            padded_range_extent0,
            padded_range_extent1,
        );
        TrackStreamRange::from_min_extent(padded_range_min, padded_range_extent)
    };

    let has_scale = context.has_scale;
    let (rotations_normalized, translations_normalized, scales_normalized) = (
        context.are_rotations_normalized,
        context.are_translations_normalized,
        context.are_scales_normalized,
    );
    for segment in &mut context.segments {
        let mut ranges = extract_bone_ranges(segment, has_scale);
        for (bone_stream, bone_range) in segment.bone_streams.iter().zip(ranges.iter_mut()) {
            if !bone_stream.is_rotation_constant && rotations_normalized {
                bone_range.rotation = fixup_range(&bone_range.rotation);
            }
            if !bone_stream.is_translation_constant && translations_normalized {
                bone_range.translation = fixup_range(&bone_range.translation);
            }
            if !bone_stream.is_scale_constant && scales_normalized {
                bone_range.scale = fixup_range(&bone_range.scale);
            }
        }
        segment.ranges = ranges;
    }
}

/// `normalize_*_streams`: maps each sample into `[0.0 .. 1.0]` in its range.
///
/// ```text
/// value = (normalized value * range extent) + range min
/// normalized value = (value - range min) / range extent
/// ```
fn normalize_stream(stream: &mut TrackStream, range: &TrackStreamRange) {
    let range_min = range.min.to_array();
    let range_extent = range.extent.to_array();
    for sample_index in 0..stream.num_samples {
        let sample = stream.raw_vector(sample_index).to_array();
        let lane = |i: usize| {
            if range_extent[i] < 0.000_000_001 {
                0.0
            } else {
                let normalized = (sample[i] - range_min[i]) / range_extent[i];
                // Clamp because the division might be imprecise
                if normalized < 1.0 { normalized } else { 1.0 }
            }
        };
        stream.set_raw_vector(
            sample_index,
            Vector4f::new(lane(0), lane(1), lane(2), lane(3)),
        );
    }
}

/// Normalizes the animated sub-tracks. Constant or default tracks are not normalized.
fn normalize_streams(
    bone_streams: &mut [TransformStreams],
    ranges: &[TransformRange],
    range_reduction: RangeReduction,
    has_scale: bool,
) {
    for (bone_stream, range) in bone_streams.iter_mut().zip(ranges) {
        if range_reduction.rotations && !bone_stream.is_rotation_constant {
            normalize_stream(&mut bone_stream.rotations, &range.rotation);
        }
    }
    for (bone_stream, range) in bone_streams.iter_mut().zip(ranges) {
        if range_reduction.translations && !bone_stream.is_translation_constant {
            normalize_stream(&mut bone_stream.translations, &range.translation);
        }
    }
    if has_scale {
        for (bone_stream, range) in bone_streams.iter_mut().zip(ranges) {
            if range_reduction.scales && !bone_stream.is_scale_constant {
                normalize_stream(&mut bone_stream.scales, &range.scale);
            }
        }
    }
}

/// `normalize_clip_streams`
pub fn normalize_clip_streams(context: &mut ClipContext, range_reduction: RangeReduction) {
    let has_scale = context.has_scale;
    let ranges = core::mem::take(&mut context.ranges);
    normalize_streams(
        &mut context.segments[0].bone_streams,
        &ranges,
        range_reduction,
        has_scale,
    );
    context.ranges = ranges;
    context.are_rotations_normalized |= range_reduction.rotations;
    context.are_translations_normalized |= range_reduction.translations;
    context.are_scales_normalized |= has_scale && range_reduction.scales;
}

/// `normalize_segment_streams`
pub fn normalize_segment_streams(context: &mut ClipContext, range_reduction: RangeReduction) {
    let has_scale = context.has_scale;
    let has_uniform_scale = context.has_uniform_scale;
    for segment in &mut context.segments {
        let ranges = core::mem::take(&mut segment.ranges);
        normalize_streams(
            &mut segment.bone_streams,
            &ranges,
            range_reduction,
            has_scale,
        );
        segment.ranges = ranges;
        segment.are_rotations_normalized |= range_reduction.rotations;
        segment.are_translations_normalized |= range_reduction.translations;
        segment.are_scales_normalized |= has_scale && range_reduction.scales;

        let mut range_data_size = 0;
        let mut range_data_rotation_num = 0;
        for bone_stream in &segment.bone_streams {
            if bone_stream.is_stripped_from_output() {
                continue;
            }
            if range_reduction.rotations && !bone_stream.is_rotation_constant {
                range_data_size += SEGMENT_RANGE_REDUCTION_NUM_BYTES_PER_COMPONENT * 6;
                range_data_rotation_num += 1;
            }
            if range_reduction.translations && !bone_stream.is_translation_constant {
                range_data_size += SEGMENT_RANGE_REDUCTION_NUM_BYTES_PER_COMPONENT * 6;
            }
            if range_reduction.scales && !bone_stream.is_scale_constant {
                // A uniform scale stores only its X component
                range_data_size += SEGMENT_RANGE_REDUCTION_NUM_BYTES_PER_COMPONENT
                    * if has_uniform_scale { 2 } else { 6 };
            }
        }
        // The last partial rotation group is padded to 4 elements to keep decompression fast
        let partial_group_size_rotation = range_data_rotation_num % 4;
        if partial_group_size_rotation != 0 {
            range_data_size += (4 - partial_group_size_rotation)
                * SEGMENT_RANGE_REDUCTION_NUM_BYTES_PER_COMPONENT
                * 6;
        }
        segment.range_data_size = range_data_size;
    }
}

/// `get_range_reduction_rotation_size`
pub const fn range_reduction_rotation_size(rotation_format: RotationFormat) -> u32 {
    match rotation_format {
        RotationFormat::QuatfFull => 4 * 8,
        _ => 4 * 6,
    }
}

/// `get_clip_range_data_size`
pub fn clip_range_data_size(
    clip: &ClipContext,
    range_reduction: RangeReduction,
    rotation_format: RotationFormat,
) -> u32 {
    let rotation_size = if range_reduction.rotations {
        range_reduction_rotation_size(rotation_format)
    } else {
        0
    };
    let translation_size = if range_reduction.translations {
        4 * 6
    } else {
        0
    };
    // A uniform scale stores only its X component: min.x and extent.x
    let scale_range_size = if clip.has_uniform_scale { 4 * 2 } else { 4 * 6 };
    let scale_size = if range_reduction.scales {
        scale_range_size
    } else {
        0
    };
    // Only use the first segment, it contains the necessary information
    clip.segments[0]
        .bone_streams
        .iter()
        .map(|bone_stream| {
            (if bone_stream.is_rotation_constant {
                0
            } else {
                rotation_size
            }) + (if bone_stream.is_translation_constant {
                0
            } else {
                translation_size
            }) + (if bone_stream.is_scale_constant {
                0
            } else {
                scale_size
            })
        })
        .sum()
}

// compact.transform.h

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SubTrack {
    Rotation,
    Translation,
    Scale,
}

/// `constant_test_context_t`: the buffers of the constant sub-track test, and the object space
/// transform of the parent of the transform that we test, at each sample, in the type of the error
/// metric.
///
/// The tests of the sub-tracks of a transform use the same parent transforms: we compute them one
/// time. The ancestors of the transform can already use their constant sample: decompression uses
/// it too. The tests read the lossy clip as compaction changes it, as in C++: the clip is a
/// parameter.
struct ConstantTestContext<'a> {
    space_context: &'a SpaceContext<'a>,
    error_metric: &'a ErrorMetric<'a>,
    prepared_transform_index: u32,
    parent_indices: Vec<u32>,
    chain_indices: Vec<u32>,
    /// The error metric reads and writes each transform at its index in a full pose.
    local_pose: Vec<Vqvf>,
    local_pose_converted: Vec<Xform>,
    object_pose: Vec<Xform>,
    parent_object_transforms: Vec<Xform>,
}

impl<'a> ConstantTestContext<'a> {
    fn new(
        clip: &ClipContext,
        space_context: &'a SpaceContext<'a>,
        error_metric: &'a ErrorMetric<'a>,
    ) -> Self {
        let num_transforms = clip.num_bones as usize;
        Self {
            space_context,
            error_metric,
            prepared_transform_index: INVALID_TRACK_INDEX,
            parent_indices: clip
                .topology
                .transforms
                .iter()
                .map(|t| t.parent_index)
                .collect(),
            chain_indices: Vec::with_capacity(num_transforms),
            local_pose: vec![Vqvf::identity(); num_transforms],
            local_pose_converted: vec![Xform::default(); num_transforms],
            object_pose: vec![Xform::default(); num_transforms],
            parent_object_transforms: vec![Xform::default(); clip.num_samples as usize],
        }
    }

    /// Returns true if the error remains within the dominant precision at each sample when the
    /// sub-track uses the reference value.
    ///
    /// To detect if a sub-track is constant, we grab the first sample as our reference. We then
    /// measure the object space error with the error metric and our dominant shell. The raw and
    /// lossy transforms use the object space transform of their parent: the scale and the shear of
    /// the parent apply to the error as in object space. The dominant shell distance is in the
    /// local space of the transform, before its own scale, see `compute_clip_shell_distances`. If
    /// the error remains within our dominant precision then the sub-track is constant. We perform
    /// the same test using the default sub-track value to determine if it is a default sub-track.
    fn are_samples_constant(
        &mut self,
        clip: &ClipContext,
        reference: Vector4f,
        transform_index: u32,
        sub_track: SubTrack,
    ) -> bool {
        self.prepare(clip, transform_index);
        let shell = clip.clip_shell_metadata[transform_index as usize];
        let parent_index = self.parent_indices[transform_index as usize];
        let precision_sq = shell.precision * shell.precision;
        let clamp_self_scale = sub_track == SubTrack::Rotation;
        let dirty = [transform_index];
        let ti = transform_index as usize;
        for sample_index in 0..clip.num_samples {
            // The object space transform of our parent
            if parent_index != INVALID_TRACK_INDEX {
                self.object_pose[parent_index as usize] =
                    self.parent_object_transforms[sample_index as usize];
            }
            let raw_transform = clip.transform_sample(transform_index, sample_index);
            self.local_pose[ti] = raw_transform;
            self.update_object_pose(clip, &dirty, sample_index, clamp_self_scale);
            let raw_object_transform = self.object_pose[ti];

            // Fix up our lossy transform with the reference value
            let mut lossy_transform = raw_transform;
            match sub_track {
                SubTrack::Rotation => lossy_transform.rotation = Quatf::from_vector(reference),
                SubTrack::Translation => lossy_transform.translation = reference,
                SubTrack::Scale => lossy_transform.scale = reference,
            }
            self.local_pose[ti] = lossy_transform;
            self.update_object_pose(clip, &dirty, sample_index, clamp_self_scale);
            let error_sq = self.error_metric.error_squared(
                true,
                shell.local_shell_distance,
                &raw_object_transform,
                &self.object_pose[ti],
            );
            // If our error exceeds the desired precision, we are not constant
            if error_sq > precision_sq {
                return false;
            }
        }
        // All samples were tested against the reference value and the error remained within
        // tolerance
        true
    }

    /// Computes the object space transform of the parent of the transform at each sample, one time
    /// for each transform.
    fn prepare(&mut self, clip: &ClipContext, transform_index: u32) {
        if transform_index == self.prepared_transform_index {
            return;
        }
        self.prepared_transform_index = transform_index;
        let parent_index = self.parent_indices[transform_index as usize];
        if parent_index == INVALID_TRACK_INDEX {
            return; // The root has no parent: its local and object space transforms are equal
        }
        // The chain from the root to our parent, the root first
        let mut chain = core::mem::take(&mut self.chain_indices);
        chain.clear();
        let mut chain_index = parent_index;
        while chain_index != INVALID_TRACK_INDEX {
            chain.push(chain_index);
            chain_index = self.parent_indices[chain_index as usize];
        }
        chain.reverse();
        for sample_index in 0..clip.num_samples {
            for &chain_transform_index in &chain {
                self.local_pose[chain_transform_index as usize] =
                    clip.transform_sample(chain_transform_index, sample_index);
            }
            self.update_object_pose(clip, &chain, sample_index, true);
            self.parent_object_transforms[sample_index as usize] =
                self.object_pose[parent_index as usize];
        }
        self.chain_indices = chain;
    }

    /// Puts the local transforms of the dirty transforms in object space, the base applies to them.
    ///
    /// The parent of each dirty transform must be in the object space pose, or before it in the
    /// list. When `clamp_scales` is true, each dirty transform scale is clamped to its scale floor
    /// after the base applies. The error metric calls always use the variants with scale, even when
    /// the clip has no scale.
    fn update_object_pose(
        &mut self,
        clip: &ClipContext,
        dirty: &[u32],
        sample_index: u32,
        clamp_scales: bool,
    ) {
        if self.space_context.has_base() {
            // The additive applies to the source transforms, before the conversion
            self.error_metric.apply_additive_to_base(
                true,
                dirty,
                self.space_context.base_pose(sample_index),
                &mut self.local_pose,
            );
        }
        if clamp_scales {
            for &dirty_index in dirty {
                let shell = &clip.clip_shell_metadata[dirty_index as usize];
                if shell.needs_scale_clamp {
                    let local = &mut self.local_pose[dirty_index as usize];
                    local.scale = clamp_scale_to_floor(local.scale, shell.scale_floor());
                }
            }
        }
        self.error_metric.convert_transforms(
            true,
            dirty,
            &self.local_pose,
            &mut self.local_pose_converted,
        );
        self.error_metric.local_to_object_space(
            true,
            dirty,
            &self.parent_indices,
            &self.local_pose_converted,
            &mut self.object_pose,
        );
    }
}

/// Replaces a stream with a constant stream of one sample.
fn make_constant(stream: &mut TrackStream, value: Vector4f) {
    let mut constant = TrackStream::new(
        1,
        stream.sample_size,
        stream.sample_rate,
        stream.format,
        INVALID_BIT_RATE,
    );
    constant.set_raw_vector(0, value);
    *stream = constant;
}

/// `compact_constant_streams`: compacts constant sub-tracks.
///
/// A sub-track is constant if every sample can be replaced by a single unique sample without
/// exceeding our error threshold. By default, constant sub-tracks will retain the first sample. A
/// constant sub-track is a default sub-track if its unique sample can be replaced by the default
/// value without exceeding our error threshold.
pub fn compact_constant_streams(
    context: &mut ClipContext,
    space_context: &SpaceContext,
    track_list: &TrackArray,
    settings: &CompressionSettings,
    error_metric: &ErrorMetric,
) {
    // A VQ track has no scale, its default value uses this scale
    let vq_scale = Vector4f::splat(context.default_scale);
    let num_transforms = context.num_bones;
    let num_samples = context.num_samples;
    let mut num_default_bone_scales = 0;
    // The tests of the sub-tracks of each transform share the object space transforms of its parent
    let mut test_context = ConstantTestContext::new(context, space_context, error_metric);

    // Iterate in any order, doesn't matter
    for transform_index in 0..num_transforms {
        let ti = transform_index as usize;
        let desc = transform_track_desc(track_list, ti, vq_scale);

        // are_rotations_constant
        // We are constant if we have no samples
        // When we are using full precision, we are only constant if range.min == range.max, meaning
        // we have a single unique and repeating sample
        // We want to test if we are binary exact
        // This is used by raw clips, we must preserve the original values
        // Otherwise check every sample to make sure we fall within the desired tolerance
        let is_constant = if num_samples == 0 {
            true
        } else if settings.rotation_format == RotationFormat::QuatfFull {
            context.ranges[ti].rotation.is_constant(0.0)
        } else {
            let reference = context.segments[0].bone_streams[ti]
                .rotations
                .rotation(0)
                .to_vector();
            test_context.are_samples_constant(
                context,
                reference,
                transform_index,
                SubTrack::Rotation,
            )
        };
        if is_constant {
            let default_rotation = desc.default_value.rotation.to_vector();
            let mut rotation = if num_samples != 0 {
                context.segments[0].bone_streams[ti].rotations.raw_vector(0)
            } else {
                default_rotation
            };
            // are_rotations_default
            // We are default if we have no samples
            // When we are using full precision, we are only default if (sample 0 == default value),
            // meaning we have a single unique and repeating default sample
            // We want to test if we are binary exact
            // This is used by raw clips, we must preserve the original values
            // Otherwise check every sample to make sure we fall within the desired tolerance
            let is_default = if num_samples == 0 {
                true
            } else if settings.rotation_format == RotationFormat::QuatfFull {
                vector_all_equal(
                    context.segments[0].bone_streams[ti].rotations.raw_vector(0),
                    default_rotation,
                )
            } else {
                test_context.are_samples_constant(
                    context,
                    default_rotation,
                    transform_index,
                    SubTrack::Rotation,
                )
            };
            if is_default {
                rotation = default_rotation;
            }
            let bone_stream = &mut context.segments[0].bone_streams[ti];
            bone_stream.is_rotation_constant = true;
            bone_stream.is_rotation_default = is_default;
            make_constant(&mut bone_stream.rotations, rotation);
            context.ranges[ti].rotation =
                TrackStreamRange::from_min_extent(rotation, Vector4f::zero());
        }

        // are_translations_constant, see the rotations
        let is_constant = if num_samples == 0 {
            true
        } else if settings.translation_format == VectorFormat::Vector3fFull {
            context.ranges[ti].translation.is_constant(0.0)
        } else {
            let reference = context.segments[0].bone_streams[ti]
                .translations
                .raw_vector(0);
            test_context.are_samples_constant(
                context,
                reference,
                transform_index,
                SubTrack::Translation,
            )
        };
        if is_constant {
            let default_translation = desc.default_value.translation;
            let mut translation = if num_samples != 0 {
                context.segments[0].bone_streams[ti]
                    .translations
                    .raw_vector(0)
            } else {
                default_translation
            };
            // are_translations_default, see the rotations
            let is_default = if num_samples == 0 {
                true
            } else if settings.translation_format == VectorFormat::Vector3fFull {
                vector_all_equal(
                    context.segments[0].bone_streams[ti]
                        .translations
                        .raw_vector(0),
                    default_translation,
                )
            } else {
                test_context.are_samples_constant(
                    context,
                    default_translation,
                    transform_index,
                    SubTrack::Translation,
                )
            };
            if is_default {
                translation = default_translation;
            }
            let bone_stream = &mut context.segments[0].bone_streams[ti];
            bone_stream.is_translation_constant = true;
            bone_stream.is_translation_default = is_default;
            make_constant(&mut bone_stream.translations, translation);
            // Zero out W, could be garbage
            context.ranges[ti].translation =
                TrackStreamRange::from_min_extent(vector_set_w(translation, 0.0), Vector4f::zero());
        }

        // are_scales_constant, see the rotations. We are also constant if we have no scale
        let has_scale = context.has_scale;
        let is_constant = if num_samples == 0 || !has_scale {
            true
        } else if settings.scale_format == VectorFormat::Vector3fFull {
            context.ranges[ti].scale.is_constant(0.0)
        } else {
            let reference = context.segments[0].bone_streams[ti].scales.raw_vector(0);
            test_context.are_samples_constant(context, reference, transform_index, SubTrack::Scale)
        };
        if is_constant {
            let default_scale = desc.default_value.scale;
            let mut scale = if has_scale && num_samples != 0 {
                context.segments[0].bone_streams[ti].scales.raw_vector(0)
            } else {
                default_scale
            };
            // are_scales_default, see the rotations. We are also default if we have no scale
            let is_default = if num_samples == 0 || !has_scale {
                true
            } else if settings.scale_format == VectorFormat::Vector3fFull {
                vector_all_equal(
                    context.segments[0].bone_streams[ti].scales.raw_vector(0),
                    default_scale,
                )
            } else {
                test_context.are_samples_constant(
                    context,
                    default_scale,
                    transform_index,
                    SubTrack::Scale,
                )
            };
            if is_default {
                scale = default_scale;
            }
            let bone_stream = &mut context.segments[0].bone_streams[ti];
            bone_stream.is_scale_constant = true;
            bone_stream.is_scale_default = is_default;
            make_constant(&mut bone_stream.scales, scale);
            // Zero out W, could be garbage
            context.ranges[ti].scale =
                TrackStreamRange::from_min_extent(vector_set_w(scale, 0.0), Vector4f::zero());
            num_default_bone_scales += u32::from(is_default);
        }
    }
    context.has_scale = num_default_bone_scales != num_transforms;
}

// drop_component.transform.h and segment.transform.h

/// `split_samples_per_segment`: the number of samples of each segment, `None` without segmenting.
///
/// This algorithm is simple in nature. Its primary aim is to avoid having the last segment being
/// partial if multiple segments are present. The extra samples from the last segment will be
/// redistributed evenly starting with the first segment. As such, in order to quickly find which
/// segment contains a particular sample you can simply divide the number of samples by the number
/// of segments to get the floored value of number of samples per segment. This guarantees an
/// accurate estimate. You can then query the segment start index by dividing the desired sample
/// index with the floored value. If the sample isn't in the current segment, it will live in one of
/// its neighbors.
///
/// If the number of samples is lesser than or equal to the max number of samples, we have a single
/// segment (or none). No segmenting is performed.
pub fn split_samples_per_segment(
    num_samples: u32,
    settings: SegmentingSettings,
) -> Option<Vec<u32>> {
    if num_samples <= settings.max_num_samples {
        return None;
    }
    // Estimate how many segments we need if each one had the ideal amount
    let num_estimated_segments = num_samples.div_ceil(settings.ideal_num_samples);
    // This is the highest number of samples we can contain if each segment has the ideal amount
    let max_num_samples = num_estimated_segments * settings.ideal_num_samples;
    // Allocate our buffer and initialize it with the ideal number of samples per segment
    let mut num_samples_per_segment =
        vec![settings.ideal_num_samples; num_estimated_segments as usize];
    let last_segment_index = (num_estimated_segments - 1) as usize;
    // Number of segments might change if we re-balance below
    let mut num_segments = num_estimated_segments;
    // Calculate how many samples our last segment actually contains
    let num_last_segment_samples = settings.ideal_num_samples - (max_num_samples - num_samples);
    // Update our last segment with its true value
    num_samples_per_segment[last_segment_index] = num_last_segment_samples;
    // How much slack is allowed within a segment if we exceed the ideal number of samples
    let slack_per_segment = settings.max_num_samples - settings.ideal_num_samples;
    // How much slack we have if we exclude the last segment
    let total_slack_present = last_segment_index as u32 * slack_per_segment;
    // Check if we need to re-balance the last segment
    // We'll re-balance the last segment by spreading it over the ones preceding it if enough slack
    // is present.
    if total_slack_present >= num_last_segment_samples {
        // Enough segments to distribute the leftover samples of the last segment
        while num_samples_per_segment[last_segment_index] != 0 {
            for segment_index in 0..last_segment_index {
                if num_samples_per_segment[last_segment_index] == 0 {
                    // No more samples to distribute, we are done
                    break;
                }
                num_samples_per_segment[segment_index] += 1;
                num_samples_per_segment[last_segment_index] -= 1;
            }
        }
        // Last segment is no longer needed, we re-balanced its samples into the other segments
        num_segments -= 1;
    }
    num_samples_per_segment.truncate(num_segments as usize);
    Some(num_samples_per_segment)
}

/// `find_dropped_rotation_component`: returns the index of the rotation component with the largest
/// smallest absolute value over the samples, W wins a tie.
///
/// The rebuild error of a dropped component grows with `1 / |c|`: the component that stays the
/// farthest from 0 gives the best precision.
fn find_dropped_rotation_component(
    rotations: &TrackStream,
    first_sample_index: u32,
    num_samples: u32,
) -> u32 {
    let mut smallest_values = [2.0_f32; 4];
    for sample_index in first_sample_index..first_sample_index + num_samples {
        let rotation = rotations.raw_vector(sample_index).to_array();
        for component in 0..4 {
            // `rtm::scalar_min(a, b)` is `a < b ? a : b`
            let value = rotation[component].abs();
            if !(smallest_values[component] < value) {
                smallest_values[component] = value;
            }
        }
    }
    let mut dropped_component = 3;
    for component in 0..3 {
        if smallest_values[component] > smallest_values[dropped_component] {
            dropped_component = component;
        }
    }
    dropped_component as u32
}

/// `select_dropped_rotation_components`: with a drop largest rotation format, selects the rotation
/// component that each transform drops and stores each rotation as (kept0, kept1, kept2, dropped),
/// see [`quat_drop_component`].
/// - A full precision sample drops its largest component, and holds its index in bit 30 of `[x]`
///   and `[y]`. This is the case of a constant rotation, and of each sample with the
///   `QuatfDropLargestFull` format.
/// - With the `QuatfDropLargestVariable` format, an animated rotation drops in each segment the
///   component with the largest smallest absolute value.
///   `TransformStreams::rotation_dropped_component` holds its index.
///
/// We run before the clip range reduction and the segmenting: the clip ranges bound the kept
/// components of each segment, thus the clip range data keeps its size. Before this function, the
/// rotations drop W, as with a format that always drops W. The segments are the ones that
/// [`segment_streams`] creates later with the same settings.
pub fn select_dropped_rotation_components(
    context: &mut ClipContext,
    segmenting_settings: SegmentingSettings,
    rotation_format: RotationFormat,
) {
    if rotation_format.variant() != RotationVariant::QuatDropLargest {
        // Only the drop largest formats drop another component than W
        return;
    }
    let num_samples = context.num_samples;
    let num_transforms = context.num_bones as usize;
    // The same split as `segment_streams`
    let num_samples_per_segment = split_samples_per_segment(num_samples, segmenting_settings);
    let num_segments = num_samples_per_segment.as_ref().map_or(1, Vec::len);
    if num_samples_per_segment.is_some() {
        context.rotation_dropped_components = vec![3; num_segments * num_transforms];
    }
    for transform_index in 0..num_transforms {
        let bone_stream = &mut context.segments[0].bone_streams[transform_index];
        if bone_stream.is_rotation_default {
            // A default rotation has no data
            continue;
        }
        let rotations = &mut bone_stream.rotations;
        if bone_stream.is_rotation_constant || !rotation_format.is_variable() {
            // Each full precision sample drops its largest component and holds its index
            for sample_index in 0..rotations.num_samples {
                let rotation = Quatf::from_vector(rotations.raw_vector(sample_index));
                let dropped_component = quat_get_largest_component(rotation);
                let packed = encode_dropped_component_in_floats(
                    quat_drop_component(rotation, dropped_component),
                    dropped_component,
                );
                rotations.set_raw_vector(sample_index, packed);
            }
            continue;
        }
        let mut first_sample_index = 0;
        for segment_index in 0..num_segments {
            let num_segment_samples = num_samples_per_segment
                .as_ref()
                .map_or(num_samples, |v| v[segment_index]);
            let dropped_component =
                find_dropped_rotation_component(rotations, first_sample_index, num_segment_samples);
            for sample_index in first_sample_index..first_sample_index + num_segment_samples {
                let rotation = Quatf::from_vector(rotations.raw_vector(sample_index));
                rotations.set_raw_vector(
                    sample_index,
                    quat_drop_component(rotation, dropped_component),
                );
            }
            if segment_index == 0 {
                bone_stream.rotation_dropped_component = dropped_component as u8;
            }
            if !context.rotation_dropped_components.is_empty() {
                context.rotation_dropped_components
                    [segment_index * num_transforms + transform_index] = dropped_component as u8;
            }
            first_sample_index += num_segment_samples;
        }
        // The clip range of each lane now bounds the kept components that it holds in each segment
        let range = calculate_track_range(&bone_stream.rotations, true);
        context.ranges[transform_index].rotation = range;
    }
}

/// Copies the samples of a segment out of a clip stream.
fn segment_stream(
    clip_stream: &TrackStream,
    is_constant: bool,
    clip_sample_index: u32,
    num_samples_in_segment: u32,
) -> TrackStream {
    if is_constant {
        return clip_stream.duplicate();
    }
    let sample_size = clip_stream.sample_size;
    let mut stream = TrackStream::new(
        num_samples_in_segment,
        sample_size,
        clip_stream.sample_rate,
        clip_stream.format,
        clip_stream.bit_rate,
    );
    let size = (num_samples_in_segment * sample_size) as usize;
    stream.raw_sample_bytes_mut(0)[..size]
        .copy_from_slice(&clip_stream.raw_sample_bytes(clip_sample_index)[..size]);
    stream
}

/// `segment_streams`
pub fn segment_streams(clip: &mut ClipContext, settings: SegmentingSettings) {
    let Some(num_samples_per_segment) = split_samples_per_segment(clip.num_samples, settings)
    else {
        return;
    };
    let clip_segment = core::mem::take(&mut clip.segments);
    let clip_segment = &clip_segment[0];
    let num_bones = clip.num_bones as usize;
    let mut clip_sample_index = 0;
    for (segment_index, &num_samples_in_segment) in num_samples_per_segment.iter().enumerate() {
        let mut bone_streams = Vec::with_capacity(num_bones);
        for (bone_index, clip_bone_stream) in clip_segment.bone_streams.iter().enumerate() {
            let rotations = segment_stream(
                &clip_bone_stream.rotations,
                clip_bone_stream.is_rotation_constant,
                clip_sample_index,
                num_samples_in_segment,
            );
            let translations = segment_stream(
                &clip_bone_stream.translations,
                clip_bone_stream.is_translation_constant,
                clip_sample_index,
                num_samples_in_segment,
            );
            let scales = segment_stream(
                &clip_bone_stream.scales,
                clip_bone_stream.is_scale_constant,
                clip_sample_index,
                num_samples_in_segment,
            );
            // With a drop largest rotation format, each segment can drop another rotation component
            let rotation_dropped_component = if clip.rotation_dropped_components.is_empty() {
                clip_bone_stream.rotation_dropped_component
            } else {
                clip.rotation_dropped_components[segment_index * num_bones + bone_index]
            };
            bone_streams.push(TransformStreams {
                default_value: clip_bone_stream.default_value,
                // Extract our potential segment constant values now before we normalize over the
                // segment
                constant_rotation: rotations.raw_vector(0),
                constant_translation: translations.raw_vector(0),
                constant_scale: scales.raw_vector(0),
                bone_index: bone_index as u32,
                parent_bone_index: clip_bone_stream.parent_bone_index,
                output_index: clip_bone_stream.output_index,
                rotations,
                translations,
                scales,
                is_rotation_constant: clip_bone_stream.is_rotation_constant,
                is_rotation_default: clip_bone_stream.is_rotation_default,
                is_translation_constant: clip_bone_stream.is_translation_constant,
                is_translation_default: clip_bone_stream.is_translation_default,
                is_scale_constant: clip_bone_stream.is_scale_constant,
                is_scale_default: clip_bone_stream.is_scale_default,
                rotation_dropped_component,
            });
        }
        clip.segments.push(SegmentContext {
            bone_streams,
            num_samples: num_samples_in_segment,
            clip_sample_offset: clip_sample_index,
            segment_index: segment_index as u32,
            ..Default::default()
        });
        clip_sample_index += num_samples_in_segment;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port of "Segment splitting" (`tests/sources/compression/impl/test_segment_streams.cpp`).
    /// The C++ array has `num_estimated_segments` entries with zeros past `num_segments`: the Rust
    /// vector has `num_segments` entries.
    #[test]
    fn segment_splitting() {
        let settings = SegmentingSettings {
            ideal_num_samples: 16,
            max_num_samples: 31,
        };

        // Test cases where no segmenting is performed
        assert_eq!(split_samples_per_segment(0, settings), None, "0 samples");
        assert_eq!(split_samples_per_segment(31, settings), None, "31 samples");

        // Max is exceeded, we have 2 segments
        assert_eq!(
            split_samples_per_segment(32, settings),
            Some(vec![16, 16]),
            "32 samples"
        );

        // 3 estimated, with balancing since last segment is too small
        assert_eq!(
            split_samples_per_segment(35, settings),
            Some(vec![18, 17]),
            "35 samples"
        );

        // 3 estimated, with maximum balancing
        assert_eq!(
            split_samples_per_segment(39, settings),
            Some(vec![20, 19]),
            "39 samples"
        );

        // 3 ideal, no need for balancing, but C++ currently does because of a bug, not optimal
        assert_eq!(
            split_samples_per_segment(48, settings),
            Some(vec![24, 24]),
            "48 samples"
        );
    }
}
