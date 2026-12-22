// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Transform quantization and the bit rate search: port of `quantize.transform.h` (the v2 bit rate
//! algorithm the runtime error metrics use), `track_bit_rate_database.h`, `sample_streams.h` and
//! `bit_rate_policies.transform.h`.
#![expect(
    clippy::float_cmp,
    reason = "bit-exact port: these comparisons are exact in the C++ library, a tolerance would change the output"
)]
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "hot path: bounds-checked access costs measurable speed against the C++ library; indices come from the clip layout"
)]

use super::TransformSpace;
use super::bit_rate_permutations::{
    LOCAL_BIT_RATE_PERMUTATIONS_1_DOF, LOCAL_BIT_RATE_PERMUTATIONS_2_DOF,
    LOCAL_BIT_RATE_PERMUTATIONS_3_DOF,
};
use super::clip_context::{
    ClipContext, INVALID_BIT_RATE, KeyframeStrippingMetadata, SegmentContext, SpaceContext,
    StreamFormat, TrackStream, TrackStreamRange, TransformStreams,
};
use super::metric::{Adapter, ErrorMetric, Metric, Selection, Xform};
use super::rtm::quat_mul_vector3;
use super::scalar::round_symmetric;
use super::settings::CompressionSettings;
use super::transform_passes::{
    clamp_scale_to_signed_floor, quat_ensure_positive_w, signed_scale_floor,
};
use acl_core::interpolation::{
    find_linear_interpolation_alpha, find_linear_interpolation_samples_with_sample_rate,
};
use acl_core::math::packing::{unpack_vector3_u48_unsafe, unpack_vector3_uxx_unsafe};
use acl_core::math::quatf::{
    decode_dropped_component_from_floats, quat_drop_component, quat_from_positive_w_stable,
    quat_lerp_stable, quat_normalize_stable, quat_restore_dropped_component,
};
use acl_core::math::scalar;
use acl_core::math::transform::Vqvf;
use acl_core::math::{Quatf, Vector4f};
use acl_core::types::{
    INVALID_TRACK_INDEX, RotationFormat, SampleLoopingPolicy, SampleRoundingPolicy, VectorFormat,
};
use alloc::{vec, vec::Vec};
use core::ops::{Add as _, Mul as _};

// variable_bit_rates.h

/// `k_bit_rate_num_bits`: the number of bits of each component at each bit rate, for ACL 2.1 and
/// later. Bit rate 0 is reserved for tracks that are constant in a segment.
const BIT_RATE_NUM_BITS: [u8; 25] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 32,
];
/// `k_highest_bit_rate`: the raw bit rate, 3x `f32`.
pub const HIGHEST_BIT_RATE: u8 = 24;

/// `get_num_bits_at_bit_rate`
#[inline(always)]
pub fn num_bits_at_bit_rate(bit_rate: u8) -> u32 {
    u32::from(BIT_RATE_NUM_BITS[bit_rate as usize])
}

/// `is_constant_bit_rate`: the track is constant, our constant sample is stored in the range
/// information.
#[inline(always)]
pub const fn is_constant_bit_rate(bit_rate: u8) -> bool {
    bit_rate == 0
}

/// `is_raw_bit_rate`
#[inline(always)]
pub const fn is_raw_bit_rate(bit_rate: u8) -> bool {
    bit_rate == HIGHEST_BIT_RATE
}

/// `transform_bit_rates`: the bit rates of the sub-tracks of a transform track. `INVALID_BIT_RATE`
/// marks a sub-track that is constant or default, or whose format is not variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitRates {
    pub rotation: u8,
    pub translation: u8,
    pub scale: u8,
}

impl Default for BitRates {
    fn default() -> Self {
        Self {
            rotation: INVALID_BIT_RATE,
            translation: INVALID_BIT_RATE,
            scale: INVALID_BIT_RATE,
        }
    }
}

// vector4_packing.h and scalar_packing.h: the packing side

#[inline(always)]
fn load4(bytes: &[u8]) -> Vector4f {
    let lane = |i: usize| f32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    Vector4f::new(lane(0), lane(4), lane(8), lane(12))
}

/// `pack_vector4_128`: writes the four components of a vector with `f32` values (16 bytes).
fn pack_vector4_128(vector: Vector4f, out: &mut [u8]) {
    for (lane, v) in vector.to_array().into_iter().enumerate() {
        out[lane * 4..lane * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
}

/// `pack_vector3_96`: writes the `x`, `y`, `z` components of a vector with `f32` values (12 bytes).
fn pack_vector3_96(vector: Vector4f, out: &mut [u8]) {
    for (lane, v) in vector.to_array().into_iter().take(3).enumerate() {
        out[lane * 4..lane * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
}

/// `pack_scalar_unsigned`: quantizes a value in the range `0.0..=1.0` to an unsigned integer with
/// the given number of bits, which must be less than 31.
#[inline(always)]
pub fn pack_scalar_unsigned(input: f32, num_bits: u32) -> u32 {
    let max_value = (1u32 << num_bits) - 1;
    round_symmetric(input * max_value as f32) as u32
}

/// `pack_vector3_u48_unsafe`: quantizes the `x`, `y`, `z` components to 16 bits each (6 bytes).
fn pack_vector3_u48(vector: Vector4f, out: &mut [u8]) {
    let [x, y, z, _] = vector.to_array();
    for (lane, v) in [x, y, z].into_iter().enumerate() {
        out[lane * 2..lane * 2 + 2]
            .copy_from_slice(&(pack_scalar_unsigned(v, 16) as u16).to_le_bytes());
    }
}

/// `pack_vector3_uXX_unsafe`: big-endian, the components follow each other. `out` must hold at
/// least 8 bytes, and every byte of the packed components.
fn pack_vector3_uxx(vector: Vector4f, num_bits: u32, out: &mut [u8]) {
    let [x, y, z, _] = vector.to_array();
    let packed = (u128::from(pack_scalar_unsigned(x, num_bits)) << (128 - num_bits))
        | (u128::from(pack_scalar_unsigned(y, num_bits)) << (128 - num_bits * 2))
        | (u128::from(pack_scalar_unsigned(z, num_bits)) << (128 - num_bits * 3));
    // The first 8 bytes are always written, `memcpy_bits` writes the rest of [z]
    let num_bytes = ((num_bits * 3).div_ceil(8) as usize).max(8);
    out[..num_bytes].copy_from_slice(&packed.to_be_bytes()[..num_bytes]);
}

/// `decay_vector3_uXX` (and `decay_vector3_u48` with 16 bits): returns the components of a vector
/// after a quantization to `num_bits` bits each, without a write to memory. The `x`, `y`, `z`
/// components must be in the range `0.0..=1.0`.
#[inline(always)]
fn decay_vector3_uxx(input: Vector4f, num_bits: u32) -> Vector4f {
    let max_value = ((1u32 << num_bits) - 1) as f32;
    let inv_max_value = 1.0 / max_value;
    input
        .mul(Vector4f::splat(max_value))
        .round_symmetric()
        .mul(Vector4f::splat(inv_max_value))
}

// sample_streams.h

/// `load_rotation_sample`: unpacks a sample, still normalized when its stream is. The full formats
/// and the raw bit rate load 16 bytes: with 3 components, the caller must ignore `w`.
#[inline(always)]
fn load_rotation_sample(bytes: &[u8], format: RotationFormat, bit_rate: u8) -> Vector4f {
    match format {
        RotationFormat::QuatfFull
        | RotationFormat::QuatfDropWFull
        | RotationFormat::QuatfDropLargestFull => load4(bytes),
        RotationFormat::QuatfDropWVariable | RotationFormat::QuatfDropLargestVariable => {
            load_variable_sample(bytes, bit_rate)
        }
    }
}

/// `load_vector_sample`: like `load_rotation_sample`, for a translation or a scale.
#[inline(always)]
fn load_vector_sample(bytes: &[u8], format: VectorFormat, bit_rate: u8) -> Vector4f {
    match format {
        VectorFormat::Vector3fFull => load4(bytes),
        VectorFormat::Vector3fVariable => load_variable_sample(bytes, bit_rate),
    }
}

#[inline(always)]
fn load_variable_sample(bytes: &[u8], bit_rate: u8) -> Vector4f {
    if is_constant_bit_rate(bit_rate) {
        // SAFETY: the streams are padded to read 16 bytes past a sample
        unsafe { unpack_vector3_u48_unsafe(bytes.as_ptr()) }
    } else if is_raw_bit_rate(bit_rate) {
        load4(bytes)
    } else {
        // SAFETY: as above
        unsafe { unpack_vector3_uxx_unsafe(num_bits_at_bit_rate(bit_rate), bytes.as_ptr(), 0) }
    }
}

/// `rotation_to_quat_32`: returns a normalized rotation quaternion. With a drop largest format,
/// `dropped_component` is the index of the dropped component, see `quat_drop_component`.
#[inline(always)]
fn rotation_to_quat_32(
    rotation: Vector4f,
    format: RotationFormat,
    dropped_component: u32,
) -> Quatf {
    match format {
        // Also used to sample the raw clip
        RotationFormat::QuatfFull => Quatf::from_vector(rotation),
        RotationFormat::QuatfDropWFull | RotationFormat::QuatfDropWVariable => {
            // `quat_from_positive_w_stable` might not yield an accurate quaternion because the
            // square-root instruction isn't very accurate on small inputs, we need to normalize
            quat_normalize_stable(quat_from_positive_w_stable(rotation))
        }
        RotationFormat::QuatfDropLargestFull => {
            // A constant sample, or a sample of the `QuatfDropLargestFull` format, holds the index
            // of its dropped component in bit 30 of [x] and [y]. Its transform stream holds W.
            // Before the quantization, the animated samples of the `QuatfDropLargestVariable`
            // format also have this format but hold no bits: the transform stream of the segment
            // holds the index.
            let (packed_rotation, sample_dropped_component) =
                decode_dropped_component_from_floats(rotation);
            let component = if sample_dropped_component != 3 {
                sample_dropped_component
            } else {
                dropped_component
            };
            quat_restore_dropped_component(
                quat_normalize_stable(quat_from_positive_w_stable(packed_rotation)),
                component,
            )
        }
        // The transform stream of the segment holds the index of the dropped component
        RotationFormat::QuatfDropLargestVariable => quat_restore_dropped_component(
            quat_normalize_stable(quat_from_positive_w_stable(rotation)),
            dropped_component,
        ),
    }
}

/// `convert_rotation`: converts a full precision quaternion into the full precision format of the
/// variant of `to`. With a drop largest format, `dropped_component` is the index of the dropped
/// component, see `quat_drop_component`.
pub fn convert_rotation(
    rotation: Vector4f,
    to: RotationFormat,
    dropped_component: u32,
) -> Vector4f {
    match to.variant().highest_precision() {
        RotationFormat::QuatfDropWFull => {
            // Drop W, we just ensure it is positive and write it back, the W component can be
            // ignored afterwards
            quat_ensure_positive_w(Quatf::from_vector(rotation)).to_vector()
        }
        RotationFormat::QuatfDropLargestFull => {
            // Move the dropped component into W, it is positive
            quat_drop_component(Quatf::from_vector(rotation), dropped_component)
        }
        // Original format, nothing to do
        _ => rotation,
    }
}

/// `vector_mul_add(value, extent, min)` for a range: undoes the normalization of a sample.
#[inline(always)]
fn denormalize(value: Vector4f, range: &TrackStreamRange) -> Vector4f {
    value.mul_add(range.extent, range.min)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VectorKind {
    Translation,
    Scale,
}

/// The parts of a translation or scale sub-track. C++ has a copy of each function for the
/// translations and for the scales.
struct VectorTrack<'a> {
    stream: &'a TrackStream,
    is_constant: bool,
    constant_value: Vector4f,
    clip_normalized: bool,
    segment_normalized: bool,
    clip_range: Option<&'a TrackStreamRange>,
    segment_range: Option<&'a TrackStreamRange>,
}

impl<'a> VectorTrack<'a> {
    #[inline(always)]
    fn new(
        clip: &'a ClipContext,
        segment: &'a SegmentContext,
        bone_stream: &'a TransformStreams,
        kind: VectorKind,
    ) -> Self {
        let bone_index = bone_stream.bone_index as usize;
        let segment_range = segment.ranges.get(bone_index);
        match kind {
            VectorKind::Translation => Self {
                stream: &bone_stream.translations,
                is_constant: bone_stream.is_translation_constant,
                constant_value: bone_stream.constant_translation,
                clip_normalized: clip.are_translations_normalized,
                segment_normalized: segment.are_translations_normalized,
                clip_range: clip.ranges.get(bone_index).map(|r| &r.translation),
                segment_range: segment_range.map(|r| &r.translation),
            },
            VectorKind::Scale => Self {
                stream: &bone_stream.scales,
                is_constant: bone_stream.is_scale_constant,
                constant_value: bone_stream.constant_scale,
                clip_normalized: clip.are_scales_normalized,
                segment_normalized: segment.are_scales_normalized,
                clip_range: clip.ranges.get(bone_index).map(|r| &r.scale),
                segment_range: segment_range.map(|r| &r.scale),
            },
        }
    }

    #[inline(always)]
    const fn segment_range(&self) -> &TrackStreamRange {
        self.segment_range.expect("normalized segments have ranges")
    }

    /// `get_translation_sample(bone_streams, sample_index)`: gets a sample from the format/bit rate
    /// stored.
    #[inline(always)]
    fn sample(&self, mut sample_index: u32) -> Vector4f {
        let format = self.stream.vector_format();
        let bit_rate = self.stream.bit_rate;
        if format == VectorFormat::Vector3fVariable && is_constant_bit_rate(bit_rate) {
            sample_index = 0;
        }
        let mut packed =
            load_vector_sample(self.stream.raw_sample_bytes(sample_index), format, bit_rate);
        // Raw samples are not normalized. Samples that are constant in the segment are only
        // normalized over the clip.
        if !self.is_constant && self.clip_normalized && !is_raw_bit_rate(bit_rate) {
            if self.segment_normalized && !is_constant_bit_rate(bit_rate) {
                packed = denormalize(packed, self.segment_range());
            }
            packed = denormalize(
                packed,
                self.clip_range.expect("normalized clips have ranges"),
            );
        }
        packed
    }

    /// `get_translation_sample(bone_streams, raw_bone_streams, sample_index, bit_rate)`: gets a
    /// sample at the specified bit rate. The sample index of the raw stream is relative to the
    /// clip, the other one is relative to the segment.
    #[inline(always)]
    fn sample_at_bit_rate(
        &self,
        raw: &TrackStream,
        raw_sample_index: u32,
        sample_index: u32,
        bit_rate: u8,
    ) -> Vector4f {
        // Pack and unpack at our desired bit rate
        let mut packed = if is_constant_bit_rate(bit_rate) {
            decay_vector3_uxx(self.constant_value, 16)
        } else if is_raw_bit_rate(bit_rate) {
            raw.raw_vector(raw_sample_index)
        } else {
            decay_vector3_uxx(
                self.stream.raw_vector(sample_index),
                num_bits_at_bit_rate(bit_rate),
            )
        };
        if !is_raw_bit_rate(bit_rate) {
            if self.segment_normalized && !is_constant_bit_rate(bit_rate) {
                packed = denormalize(packed, self.segment_range());
            }
            packed = denormalize(
                packed,
                self.clip_range.expect("normalized clips have ranges"),
            );
        }
        packed
    }

    /// `get_translation_sample(bone_streams, sample_index, desired_format)`: gets a sample with the
    /// full precision format.
    #[inline(always)]
    fn sample_full(&self, sample_index: u32) -> Vector4f {
        let format = self.stream.vector_format();
        let value = load_vector_sample(self.stream.raw_sample_bytes(sample_index), format, 0);

        let mut packed = value;
        if self.clip_normalized && !self.is_constant {
            if self.segment_normalized {
                packed = denormalize(packed, self.segment_range());
            }
            packed = denormalize(
                packed,
                self.clip_range.expect("normalized clips have ranges"),
            );
        }
        packed
    }
}

/// `get_rotation_sample(bone_streams, sample_index)`: gets a rotation sample from the format/bit
/// rate stored.
#[inline(always)]
fn rotation_sample(
    clip: &ClipContext,
    segment: &SegmentContext,
    bone_stream: &TransformStreams,
    mut sample_index: u32,
) -> Quatf {
    let stream = &bone_stream.rotations;
    let format = stream.rotation_format();
    let bit_rate = stream.bit_rate;
    if format.is_variable() && is_constant_bit_rate(bit_rate) {
        sample_index = 0;
    }
    let mut packed = load_rotation_sample(stream.raw_sample_bytes(sample_index), format, bit_rate);
    // Raw samples are not normalized. Samples that are constant in the segment are only normalized
    // over the clip.
    if !bone_stream.is_rotation_constant
        && clip.are_rotations_normalized
        && !is_raw_bit_rate(bit_rate)
    {
        let bone_index = bone_stream.bone_index as usize;
        if segment.are_rotations_normalized && !is_constant_bit_rate(bit_rate) {
            packed = denormalize(packed, &segment.ranges[bone_index].rotation);
        }
        packed = denormalize(packed, &clip.ranges[bone_index].rotation);
    }
    rotation_to_quat_32(
        packed,
        format,
        u32::from(bone_stream.rotation_dropped_component),
    )
}

/// `get_rotation_sample(bone_streams, raw_bone_streams, sample_index, bit_rate)`: gets a rotation
/// sample at the specified bit rate.
#[inline(always)]
fn rotation_sample_at_bit_rate(
    clip: &ClipContext,
    segment: &SegmentContext,
    bone_stream: &TransformStreams,
    raw_bone_stream: &TransformStreams,
    sample_index: u32,
    bit_rate: u8,
) -> Quatf {
    let format = bone_stream.rotations.rotation_format();
    let dropped_component = u32::from(bone_stream.rotation_dropped_component);
    // Pack and unpack at our desired bit rate
    let mut packed = if is_constant_bit_rate(bit_rate) {
        decay_vector3_uxx(bone_stream.constant_rotation, 16)
    } else if is_raw_bit_rate(bit_rate) {
        let rotation = raw_bone_stream
            .rotations
            .raw_vector(segment.clip_sample_offset + sample_index);
        convert_rotation(rotation, format, dropped_component)
    } else {
        let rotation = load_rotation_sample(
            bone_stream.rotations.raw_sample_bytes(sample_index),
            format,
            0,
        );
        decay_vector3_uxx(rotation, num_bits_at_bit_rate(bit_rate))
    };
    if !is_raw_bit_rate(bit_rate) {
        let bone_index = bone_stream.bone_index as usize;
        if segment.are_rotations_normalized && !is_constant_bit_rate(bit_rate) {
            packed = denormalize(packed, &segment.ranges[bone_index].rotation);
        }
        packed = denormalize(packed, &clip.ranges[bone_index].rotation);
    }
    rotation_to_quat_32(packed, format, dropped_component)
}

/// `get_rotation_sample(bone_streams, sample_index, desired_format)`: gets a rotation sample with
/// the desired format, which must be a full precision format.
#[inline(always)]
fn rotation_sample_full(
    clip: &ClipContext,
    segment: &SegmentContext,
    bone_stream: &TransformStreams,
    sample_index: u32,
    desired_format: RotationFormat,
) -> Quatf {
    let stream = &bone_stream.rotations;
    let format = stream.rotation_format();
    let rotation = load_rotation_sample(stream.raw_sample_bytes(sample_index), format, 0);
    let mut packed = if desired_format.is_variable() {
        Vector4f::zero()
    } else {
        rotation
    };
    if clip.are_rotations_normalized && !bone_stream.is_rotation_constant {
        let bone_index = bone_stream.bone_index as usize;
        if segment.are_rotations_normalized {
            packed = denormalize(packed, &segment.ranges[bone_index].rotation);
        }
        packed = denormalize(packed, &clip.ranges[bone_index].rotation);
    }
    rotation_to_quat_32(
        packed,
        format,
        u32::from(bone_stream.rotation_dropped_component),
    )
}

/// `get_uniform_sample_key` with a segment: the index in the segment of the sample nearest to
/// `sample_time`, which is relative to the clip.
#[inline(always)]
fn segment_sample_key(clip: &ClipContext, segment: &SegmentContext, sample_time: f32) -> u32 {
    // Our samples are uniform, grab the nearest samples. Never consider our clip as looping when
    // compressing
    let samples = find_linear_interpolation_samples_with_sample_rate(
        clip.num_samples,
        clip.sample_rate,
        sample_time,
        SampleRoundingPolicy::Nearest,
        SampleLoopingPolicy::Clamp,
    );
    // Offset for the current segment and clamp, a key before the segment wraps around to a large
    // value.
    let key0 = samples
        .sample_index0
        .wrapping_sub(segment.clip_sample_offset);
    let key1 = samples
        .sample_index1
        .wrapping_sub(segment.clip_sample_offset);
    let (key0, interpolation_alpha) = if key0 >= segment.num_samples {
        (0, 1.0)
    } else {
        (key0, samples.interpolation_alpha)
    };
    let (key1, interpolation_alpha) = if key1 >= segment.num_samples {
        (segment.num_samples - 1, 0.0)
    } else {
        (key1, interpolation_alpha)
    };
    // When we sample uniformly, we always round to the nearest sample. As such, we don't need to
    // interpolate.
    if interpolation_alpha == 0.0 {
        key0
    } else {
        key1
    }
}

/// `sample_streams`: samples all transforms at a point in time. This gives the local pose of a clip
/// with a single segment (the raw clip).
fn sample_streams(clip: &ClipContext, sample_time: f32, out_local_pose: &mut [Vqvf]) {
    let segment = &clip.segments[0];
    let has_scale = clip.has_scale;
    // With uniform sample distributions, we do not interpolate.
    let sample_key = segment_sample_key(clip, segment, sample_time);
    for (bone_stream, out) in segment.bone_streams.iter().zip(out_local_pose.iter_mut()) {
        let rotation = if bone_stream.is_rotation_default {
            bone_stream.default_value.rotation
        } else {
            rotation_sample(
                clip,
                segment,
                bone_stream,
                if bone_stream.is_rotation_constant {
                    0
                } else {
                    sample_key
                },
            )
        };
        let vector = |kind: VectorKind, is_default: bool, is_constant: bool, default: Vector4f| {
            if is_default {
                default
            } else {
                VectorTrack::new(clip, segment, bone_stream, kind).sample(if is_constant {
                    0
                } else {
                    sample_key
                })
            }
        };
        let translation = vector(
            VectorKind::Translation,
            bone_stream.is_translation_default,
            bone_stream.is_translation_constant,
            bone_stream.default_value.translation,
        );
        let scale = if has_scale {
            vector(
                VectorKind::Scale,
                bone_stream.is_scale_default,
                bone_stream.is_scale_constant,
                bone_stream.default_value.scale,
            )
        } else {
            bone_stream.default_value.scale
        };
        *out = Vqvf {
            rotation,
            translation,
            scale,
        };
    }
}

// track_bit_rate_database.h

/// `k_num_bit_rates_cached_per_track`
const NUM_BIT_RATES_CACHED_PER_TRACK: u32 = 4;

/// `transform_cache_entry`: the bit rates cached for each sub-track and when they were cached.
///
/// Each transform has a rotation/translation/scale, in this order. We cache up to 4 different bit
/// rates for each. We also keep a generation id to determine the oldest bit rates to evict from the
/// cache.
#[derive(Clone, Copy)]
struct TransformCacheEntry {
    /// `0xFF` when the slot is not used.
    bit_rates: [[u8; 4]; 3],
    /// 0 when the slot is not used.
    generation_ids: [[u32; 4]; 3],
}

impl Default for TransformCacheEntry {
    fn default() -> Self {
        Self {
            bit_rates: [[0xFF; 4]; 3],
            generation_ids: [[0; 4]; 3],
        }
    }
}

/// The cache slots of the sub-tracks of a transform (`transform_indices`), see
/// `find_cache_entries`.
#[derive(Clone, Copy, Debug, Default)]
struct CacheIndices {
    rotation: u32,
    translation: u32,
    scale: u32,
}

/// The clips a database samples: the lossy clip and its current segment, and the raw clip.
#[derive(Clone, Copy)]
struct SampleSource<'a> {
    /// The lossy clip.
    clip: &'a ClipContext,
    /// The segment of the lossy clip that we optimize.
    segment: &'a SegmentContext,
    /// The raw clip, it has a single segment.
    raw: &'a ClipContext,
}

/// `track_bit_rate_database`: manages bit rate queries against tracks. It caches the lossy samples
/// of the recently requested bit rates of each sub-track, to speed up repeating queries.
struct BitRateDatabase {
    /// 1 per transform, empty when the database is not used.
    transforms: Vec<TransformCacheEntry>,
    /// Whether or not each sample of `data` is cached (a bitset per cache slot in C++).
    valid: Vec<bool>,
    /// A single buffer with the samples of 4 bit rates for every rotation/translation/scale track
    /// of each transform. A cache slot has `num_samples_per_track` samples.
    data: Vec<Vector4f>,
    num_samples_per_track: usize,
    num_entries_per_transform: u32,
    rotation_format: RotationFormat,
    translation_format: VectorFormat,
    scale_format: VectorFormat,
    has_scale: bool,
    /// The generation id of the next cache slot that we reserve.
    generation_id: u32,
}

impl BitRateDatabase {
    /// With 0 samples per track, the database is not used: it allocates nothing and cannot sample.
    fn new(
        settings: &CompressionSettings,
        raw_clip: &ClipContext,
        num_transforms: u32,
        num_samples_per_track: u32,
    ) -> Self {
        let is_used = num_samples_per_track != 0;
        let has_scale = raw_clip.has_scale;
        let num_entries_per_transform =
            if has_scale { 3 } else { 2 } * NUM_BIT_RATES_CACHED_PER_TRACK;
        let num_cached_tracks = if is_used {
            (num_transforms * num_entries_per_transform) as usize
        } else {
            0
        };
        let num_samples = num_samples_per_track as usize;
        Self {
            transforms: if is_used {
                vec![TransformCacheEntry::default(); num_transforms as usize]
            } else {
                Vec::new()
            },
            valid: vec![false; num_cached_tracks * num_samples],
            data: vec![Vector4f::zero(); num_cached_tracks * num_samples],
            num_samples_per_track: num_samples,
            num_entries_per_transform,
            rotation_format: settings.rotation_format,
            translation_format: settings.translation_format,
            scale_format: settings.scale_format,
            has_scale,
            generation_id: 1,
        }
    }

    /// `set_segment`: resets our cache. `find_cache_entry` invalidates the samples of a slot when
    /// it reserves it.
    fn set_segment(&mut self) {
        self.transforms.fill(TransformCacheEntry::default());
    }

    /// Invalidates all the cached samples of a cache slot.
    fn reset_validity(&mut self, cache_index: u32) {
        let start = cache_index as usize * self.num_samples_per_track;
        self.valid[start..start + self.num_samples_per_track].fill(false);
    }

    /// Finds the cache slot of a sub-track at a bit rate, the oldest is evicted when it isn't
    /// cached.
    ///
    /// Memory layout, `num_samples_per_track` samples each:
    ///
    /// ```text
    /// track 0
    ///     rotation
    ///         entry 0     0
    ///         entry 1     1
    ///         entry 2     2
    ///         entry 3     3
    ///     translation
    ///         entry 0     4
    ///         entry 1     5
    ///         entry 2     6
    ///         entry 3     7
    ///     scale (only when the clip has scale)
    ///         entry 0     8
    ///         entry 1     9
    ///         entry 2     10
    ///         entry 3     11
    /// track 1
    /// ...
    /// ```
    fn find_cache_entry(&mut self, track_index: u32, sub_track: usize, bit_rate: u8) -> u32 {
        let base_offset = track_index * self.num_entries_per_transform
            + sub_track as u32 * NUM_BIT_RATES_CACHED_PER_TRACK;
        let entry = &mut self.transforms[track_index as usize];
        // Constant/default tracks or tracks that do not use a variable bit rate can use a single
        // slot
        if bit_rate == INVALID_BIT_RATE {
            // The first time around, we invalidate all our cached samples and they will remain
            // valid until we change segment
            if entry.generation_ids[sub_track][0] == 0 {
                entry.generation_ids[sub_track][0] = self.generation_id;
                self.generation_id += 1;
                self.reset_validity(base_offset);
            }
            return base_offset;
        }
        if let Some(slot_index) = entry.bit_rates[sub_track]
            .iter()
            .position(|&cached| cached == bit_rate)
        {
            return base_offset + slot_index as u32;
        }
        // Failed to find a cached entry for this track and bit rate, clear the oldest entry
        let ids = &entry.generation_ids[sub_track];
        let mut oldest_index = 0;
        for i in 1..4 {
            if ids[i] < ids[oldest_index] {
                oldest_index = i;
            }
        }
        entry.bit_rates[sub_track][oldest_index] = bit_rate;
        entry.generation_ids[sub_track][oldest_index] = self.generation_id;
        self.generation_id += 1;
        let cache_index = base_offset + oldest_index as u32;
        self.reset_validity(cache_index);
        cache_index
    }

    /// `find_cache_entries`: finds or reserves the cache slots of a transform at the given bit
    /// rates. Without scale, the scale slot is `u32::MAX`: the scale is always default and never
    /// cached.
    fn find_cache_entries(&mut self, track_index: u32, bit_rates: BitRates) -> CacheIndices {
        let rotation = self.find_cache_entry(track_index, 0, bit_rates.rotation);
        let translation = self.find_cache_entry(track_index, 1, bit_rates.translation);
        let scale = if self.has_scale {
            self.find_cache_entry(track_index, 2, bit_rates.scale)
        } else {
            u32::MAX
        };
        CacheIndices {
            rotation,
            translation,
            scale,
        }
    }

    /// Returns the cached sample, or computes and caches it.
    #[inline(always)]
    fn cached(
        &mut self,
        cache_index: u32,
        sample_key: u32,
        compute: impl FnOnce() -> Vector4f,
    ) -> Vector4f {
        let index = cache_index as usize * self.num_samples_per_track + sample_key as usize;
        if self.valid[index] {
            return self.data[index];
        }
        let value = compute();
        self.data[index] = value;
        self.valid[index] = true;
        value
    }

    /// `sample_rotation`: `sample_key` is relative to the segment.
    #[inline(always)]
    fn sample_rotation(
        &mut self,
        src: SampleSource,
        track_index: u32,
        sample_key: u32,
        bit_rate: u8,
        cache_index: u32,
    ) -> Quatf {
        let bone_stream = &src.segment.bone_streams[track_index as usize];
        let raw_bone_stream = &src.raw.segments[0].bone_streams[track_index as usize];
        // The compressed tracks do not contain a stripped track, thus the runtime cannot decompress
        // it. `calculate_compression_error` uses the raw value of a stripped track, thus we use it
        // too.
        if bone_stream.output_index == INVALID_TRACK_INDEX {
            return rotation_sample(
                src.raw,
                &src.raw.segments[0],
                raw_bone_stream,
                src.segment.clip_sample_offset + sample_key,
            );
        }
        if bone_stream.is_rotation_default {
            return bone_stream.default_value.rotation;
        }
        let format = self.rotation_format;
        // A constant track has a single sample, the first one of its cache slot
        let rotation = if bone_stream.is_rotation_constant {
            self.cached(cache_index, 0, || {
                if format.is_variable() {
                    rotation_sample(src.clip, src.segment, bone_stream, 0).to_vector()
                } else {
                    rotation_sample_full(src.clip, src.segment, bone_stream, 0, format).to_vector()
                }
            })
        } else {
            self.cached(cache_index, sample_key, || {
                if format.is_variable() {
                    rotation_sample_at_bit_rate(
                        src.clip,
                        src.segment,
                        bone_stream,
                        raw_bone_stream,
                        sample_key,
                        bit_rate,
                    )
                    .to_vector()
                } else {
                    rotation_sample_full(src.clip, src.segment, bone_stream, sample_key, format)
                        .to_vector()
                }
            })
        };
        Quatf::from_vector(rotation)
    }

    /// `sample_translation` and `sample_scale`: `sample_key` is relative to the segment.
    #[inline(always)]
    fn sample_vector(
        &mut self,
        src: SampleSource,
        track_index: u32,
        sample_key: u32,
        bit_rate: u8,
        cache_index: u32,
        kind: VectorKind,
    ) -> Vector4f {
        let bone_stream = &src.segment.bone_streams[track_index as usize];
        let raw_bone_stream = &src.raw.segments[0].bone_streams[track_index as usize];
        // The compressed tracks do not contain a stripped track, thus the runtime cannot decompress
        // it. `calculate_compression_error` uses the raw value of a stripped track, thus we use it
        // too.
        if bone_stream.output_index == INVALID_TRACK_INDEX {
            let raw_track = VectorTrack::new(src.raw, &src.raw.segments[0], raw_bone_stream, kind);
            return raw_track.sample(src.segment.clip_sample_offset + sample_key);
        }
        let (is_default, is_constant, default_value, format) = match kind {
            VectorKind::Translation => (
                bone_stream.is_translation_default,
                bone_stream.is_translation_constant,
                bone_stream.default_value.translation,
                self.translation_format,
            ),
            VectorKind::Scale => (
                bone_stream.is_scale_default,
                bone_stream.is_scale_constant,
                bone_stream.default_value.scale,
                self.scale_format,
            ),
        };
        if is_default {
            return default_value;
        }
        let track = VectorTrack::new(src.clip, src.segment, bone_stream, kind);
        // A constant track has a single sample, the first one of its cache slot. It has full
        // precision.
        if is_constant {
            self.cached(cache_index, 0, || track.sample_full(0))
        } else {
            let raw_stream = match kind {
                VectorKind::Translation => &raw_bone_stream.translations,
                VectorKind::Scale => &raw_bone_stream.scales,
            };
            self.cached(cache_index, sample_key, || {
                if format.is_variable() {
                    track.sample_at_bit_rate(
                        raw_stream,
                        src.segment.clip_sample_offset + sample_key,
                        sample_key,
                        bit_rate,
                    )
                } else {
                    track.sample_full(sample_key)
                }
            })
        }
    }

    /// `sample(single_track_query, sample_time)`: the lossy local transform of a track at the given
    /// bit rates. `indices` comes from `find_cache_entries` with the same bit rates.
    #[inline(always)]
    fn sample(
        &mut self,
        src: SampleSource,
        track_index: u32,
        bit_rates: BitRates,
        indices: CacheIndices,
        sample_time: f32,
    ) -> Vqvf {
        let sample_key = segment_sample_key(src.clip, src.segment, sample_time);
        let rotation = self.sample_rotation(
            src,
            track_index,
            sample_key,
            bit_rates.rotation,
            indices.rotation,
        );
        let translation = self.sample_vector(
            src,
            track_index,
            sample_key,
            bit_rates.translation,
            indices.translation,
            VectorKind::Translation,
        );
        let scale = self.sample_vector(
            src,
            track_index,
            sample_key,
            bit_rates.scale,
            indices.scale,
            VectorKind::Scale,
        );
        Vqvf {
            rotation,
            translation,
            scale,
        }
    }
}

// bit_rate_policies.transform.h

/// `mesh_rotation_cache_t`: caches what a transform adds to its descendants in mesh rotation space,
/// for VQ and VQS transforms.
///
/// In the mesh rotation space, the rotation of a transform is its object rotation. When the
/// rotation of a transform X changes, its children move but they do not turn. The subtree of X is
/// not rigid with respect to X, thus the transform of a descendant relative to X changes with the
/// rotation of X. We cannot cache relative transforms as in local space.
///
/// The search optimizes the leaves first. When it optimizes X, each descendant D of X already has
/// its final value. Let A be the child of X on the chain from X to D. With VQS transforms (a
/// uniform scale), the mesh rotation product gives the object transform of D from the object
/// transform of X:
///
/// ```text
/// D.rotation    = q_D
/// D.translation = X.translation + X.scale * (rotate(t_A, X.rotation) + K_D)
/// D.scale       = X.scale * s_D
/// ```
///
/// where `t_A` is the local translation of A, `q_D` is the rotation of D, and `K_D` and `s_D` use
/// only the transforms below A. When D is A, `K_D` is zero and `s_D` is the scale of A. VQ
/// transforms use a scale of 1.0.
///
/// The cached transform of a critical transform D holds:
/// - when D is the last transform optimized in its chain (D is A): its local transform (`q_A`,
///   `t_A`, `s_A`)
/// - otherwise: `q_D`, `K_D` in the translation, and `s_D` in the scale
///
/// When the search selects the bit rate of X, it adds X into the cached transform of each
/// descendant D, from the local transform of X (`q_X`, `t_X`, `s_X`):
///
/// ```text
/// K_D' = s_X * (rotate(t_A, q_X) + K_D)
/// s_D' = s_X * s_D
/// ```
///
/// Then the cached transform of X holds its local transform: X is the new A of its descendants. The
/// search measures each transform in constant time, as in local space.
///
/// VQV transforms need a 3x3 matrix for `K_D`, and the shear of VQM transforms turns with the
/// rotations: they use the transform chains.
///
/// This function returns `rotate(t_A, rotation) + K_D`. With VQS transforms, the W component holds
/// the uniform scale of the transforms, thus it returns `s_D` in the W component.
fn mesh_rotation_offset(
    adapter: Adapter,
    rotation: Quatf,
    chain_child: &Xform,
    measured: &Xform,
    is_chain_child: bool,
) -> Vector4f {
    let chain_child_offset = quat_mul_vector3(chain_child.0[1], rotation);
    let offset = if is_chain_child {
        chain_child_offset
    } else {
        chain_child_offset.add(measured.0[1])
    };
    if adapter == Adapter::Vqs {
        let [x, y, z, _] = offset.to_array();
        Vector4f::new(x, y, z, measured.0[1].w())
    } else {
        offset
    }
}

/// Returns the object transform of the measured transform from the object transform of the
/// transform being optimized, see `mesh_rotation_offset`.
fn mesh_rotation_measure(
    adapter: Adapter,
    transform_object: &Xform,
    chain_child: &Xform,
    measured: &Xform,
    is_chain_child: bool,
) -> Xform {
    let offset = mesh_rotation_offset(
        adapter,
        transform_object.rotation(),
        chain_child,
        measured,
        is_chain_child,
    );
    if adapter == Adapter::Vqs {
        // The translation is X.translation + X.scale * offset, the scale is X.scale * s_D
        let scale = transform_object.0[1].dup_w();
        let translation = offset.mul_add(scale, transform_object.0[1]);
        let scale_w = offset.mul(scale);
        let [x, y, z, _] = translation.to_array();
        Xform([
            measured.0[0],
            Vector4f::new(x, y, z, scale_w.w()),
            Vector4f::zero(),
            Vector4f::zero(),
        ])
    } else {
        Xform([
            measured.0[0],
            transform_object.0[1].add(offset),
            Vector4f::splat(1.0),
            Vector4f::zero(),
        ])
    }
}

/// Returns the new cached transform of the measured transform from the local transform of the
/// transform being optimized, see `mesh_rotation_offset`.
fn mesh_rotation_update(
    adapter: Adapter,
    transform_local: &Xform,
    chain_child: &Xform,
    measured: &Xform,
    is_chain_child: bool,
) -> Xform {
    let offset = mesh_rotation_offset(
        adapter,
        transform_local.rotation(),
        chain_child,
        measured,
        is_chain_child,
    );
    if adapter == Adapter::Vqs {
        let scale = transform_local.0[1].dup_w();
        Xform([
            measured.0[0],
            offset.mul(scale),
            Vector4f::zero(),
            Vector4f::zero(),
        ])
    } else {
        Xform([
            measured.0[0],
            offset,
            Vector4f::splat(1.0),
            Vector4f::zero(),
        ])
    }
}

/// Runs `$body` with `$policy` bound to the `Policy` of the selection, compiled for the selection like the
/// `v2_static_policy` instances of C++ `find_optimal_bit_rates_v2`.
macro_rules! with_policy {
    ($selection:expr, $is_mesh_rotation:expr, |$policy:ident| $body:block) => {{
        let selection: Selection = $selection;
        let is_mesh_rotation: bool = $is_mesh_rotation;
        macro_rules! run {
            ($a:expr, $m:expr) => {{
                let $policy = Policy::<{ $a }, { $m }>::new(selection, is_mesh_rotation);
                $body
            }};
        }
        const SHELL: u8 = Metric::Shell as u8;
        const PRECISE: u8 = Metric::Precise as u8;
        match (selection.adapter, selection.metric) {
            (Adapter::Vq, Metric::Precise) => run!(Adapter::Vq as u8, PRECISE),
            (Adapter::Vqs, Metric::Precise) => run!(Adapter::Vqs as u8, PRECISE),
            (Adapter::Vq, Metric::Shell) => run!(Adapter::Vq as u8, SHELL),
            (Adapter::Vqs, Metric::Shell) => run!(Adapter::Vqs as u8, SHELL),
            (Adapter::Vqv, Metric::Shell) => run!(Adapter::Vqv as u8, SHELL),
            (Adapter::Vqm, Metric::Shell) => run!(Adapter::Vqm as u8, SHELL),
            (Adapter::Matrix, Metric::Shell) => run!(Adapter::Matrix as u8, SHELL),
            _ => run!(DYNAMIC, DYNAMIC),
        }
    }};
}

/// A `Policy` const parameter that reads the adapter or the metric from the runtime selection.
const DYNAMIC: u8 = u8::MAX;

/// `v2_static_policy`: the bit rate search composes and measures transforms through a policy. A
/// policy holds the transform math and the error metric of a segment.
///
/// As in C++, the adapter `A` and the metric `M` are compile time parameters (`Adapter` and
/// `Metric` as `u8`), so that the hot loops of the bit rate search have no dispatch; `DYNAMIC`
/// falls back to the runtime selection.
///
/// When the policy uses the cache (`uses_cache()` is true), the cached transforms hold:
/// - for a transform that is not optimized: its object space transform
/// - for a critical transform: its transform relative to the parent of the last transform optimized
///   in its chain
///
/// In the mesh rotation space, the cached transforms of the critical transforms use another form,
/// see `mesh_rotation_offset`.
///
/// When the policy uses the transform chains, the cached transforms hold:
/// - for a transform that is not optimized: its object space transform
/// - for a transform that is optimized: its local space transform
///
/// See `find_optimal_bit_rates_impl` for details.
struct Policy<const A: u8, const M: u8> {
    selection: Selection,
    /// In mesh rotation space, the policy composes the transforms with the mesh rotation product.
    /// VQ and VQS transforms use the mesh rotation cache, the other types use the transform chains.
    is_mesh_rotation: bool,
    identity: Xform,
}

impl<const A: u8, const M: u8> Policy<A, M> {
    fn new(selection: Selection, is_mesh_rotation: bool) -> Self {
        debug_assert!(
            A == DYNAMIC || Adapter::from_u8(A) == selection.adapter,
            "the adapter parameter matches the selection"
        );
        debug_assert!(
            M == DYNAMIC || Metric::from_u8(M) == selection.metric,
            "the metric parameter matches the selection"
        );
        Self {
            selection,
            is_mesh_rotation,
            identity: selection.adapter.convert(&Vqvf::identity()),
        }
    }

    #[inline(always)]
    const fn adapter(&self) -> Adapter {
        if A == DYNAMIC {
            self.selection.adapter
        } else {
            Adapter::from_u8(A)
        }
    }

    #[inline(always)]
    const fn selection(&self) -> Selection {
        Selection {
            adapter: self.adapter(),
            metric: if M == DYNAMIC {
                self.selection.metric
            } else {
                Metric::from_u8(M)
            },
        }
    }

    const fn supports_mesh_rotation_cache(&self) -> bool {
        matches!(self.adapter(), Adapter::Vq | Adapter::Vqs)
    }

    /// Returns true when the search uses the cached transforms, false when it uses the transform
    /// chains. Outside of the mesh rotation space, the cache needs an associative product: the
    /// product of two VQV transforms discards the shear and it is not associative.
    fn uses_cache(&self) -> bool {
        if self.is_mesh_rotation {
            self.supports_mesh_rotation_cache()
        } else {
            self.adapter() != Adapter::Vqv
        }
    }

    /// Returns true when `measure_cached` and `update_cached` use the cached transform of the chain
    /// child.
    const fn needs_chain_child(&self) -> bool {
        self.is_mesh_rotation && self.supports_mesh_rotation_cache()
    }

    #[inline(always)]
    fn convert(&self, transform: &Vqvf) -> Xform {
        self.adapter().convert(transform)
    }

    /// Returns the object transform of a transform from the object transform of its parent.
    #[inline(always)]
    fn mul_with_parent(&self, transform: &Xform, parent_object: &Xform) -> Xform {
        if self.is_mesh_rotation {
            self.adapter().mul_mesh_rotation(transform, parent_object)
        } else {
            self.adapter().mul(transform, parent_object)
        }
    }

    /// Returns the squared error between a raw and a lossy object space transform.
    #[inline(always)]
    fn error(&self, shell_distance: f32, raw: &Xform, lossy: &Xform) -> f32 {
        self.selection().error_squared(shell_distance, raw, lossy)
    }

    /// `local_to_object_space`: converts a local space pose and takes it into object space.
    fn local_to_object_space(
        &self,
        roots_first: &[u32],
        parents: &[u32],
        local_pose: &[Vqvf],
        out_object_pose: &mut [Xform],
    ) {
        for &transform_index in roots_first {
            let ti = transform_index as usize;
            let local = self.convert(&local_pose[ti]);
            let parent_index = parents[ti];
            out_object_pose[ti] = if parent_index != INVALID_TRACK_INDEX {
                self.mul_with_parent(&local, &out_object_pose[parent_index as usize])
            } else {
                // The root has no parent: its local and object space transforms are equal
                local
            };
        }
    }

    /// `measure_cached`: measures the error with the cached transforms.
    ///
    /// ```text
    /// result = measured_to_transform * transform_being_optimized * parent_transform_to_root
    /// ```
    ///
    /// Without a parent, `parent_to_root` is the identity. `measured_index` is `None` when we
    /// measure the transform being optimized: `measured_to_transform` is then the identity. In the
    /// mesh rotation space, `chain_child_index` is the child of the transform being optimized on
    /// the chain to the measured transform, see `mesh_rotation_offset`. It is `None` when
    /// `measured_index` is `None`.
    #[inline(always)]
    fn measure_cached(
        &self,
        shell_distance: f32,
        local: &Vqvf,
        parent_to_root: Option<&Xform>,
        cached_pose: &[Xform],
        measured_index: Option<u32>,
        chain_child_index: Option<u32>,
        measured_to_root_raw: &Xform,
    ) -> f32 {
        let local = self.convert(local);
        let parent_to_root = parent_to_root.unwrap_or(&self.identity);
        if self.is_mesh_rotation {
            let transform_to_root = self.adapter().mul_mesh_rotation(&local, parent_to_root);
            let Some(measured_index) = measured_index else {
                return self.error(shell_distance, measured_to_root_raw, &transform_to_root);
            };
            let chain_child_index =
                chain_child_index.expect("a measured descendant has a chain child");
            let measured_to_root = mesh_rotation_measure(
                self.adapter(),
                &transform_to_root,
                &cached_pose[chain_child_index as usize],
                &cached_pose[measured_index as usize],
                measured_index == chain_child_index,
            );
            return self.error(shell_distance, measured_to_root_raw, &measured_to_root);
        }
        let transform_to_root = self.adapter().mul(&local, parent_to_root);
        let measured_to_transform =
            measured_index.map_or(&self.identity, |index| &cached_pose[index as usize]);
        let measured_to_root = self
            .adapter()
            .mul(measured_to_transform, &transform_to_root);
        self.error(shell_distance, measured_to_root_raw, &measured_to_root)
    }

    /// `measure_chain`: measures the error with the transform chains. The chain holds the measured
    /// transform first and the transform being optimized last. The cached transforms of the chain
    /// hold local space transforms.
    #[inline(always)]
    fn measure_chain(
        &self,
        shell_distance: f32,
        local: &Vqvf,
        parent_to_root: Option<&Xform>,
        cached_pose: &[Xform],
        chain: &[u32],
        measured_to_root_raw: &Xform,
    ) -> f32 {
        let local = self.convert(local);
        let parent_to_root = parent_to_root.unwrap_or(&self.identity);
        let mut measured_to_root = self.mul_with_parent(&local, parent_to_root);
        // Skip the transform being optimized
        for &chain_transform_index in chain[..chain.len() - 1].iter().rev() {
            measured_to_root = self.mul_with_parent(
                &cached_pose[chain_transform_index as usize],
                &measured_to_root,
            );
        }
        self.error(shell_distance, measured_to_root_raw, &measured_to_root)
    }

    /// `update_cached`: updates a cached transform after we optimize a transform.
    ///
    /// ```text
    /// measured_to_transform = measured_to_transform * transform_being_optimized
    /// ```
    ///
    /// In the mesh rotation space, see `mesh_rotation_offset` and `measure_cached`.
    #[inline(always)]
    fn update_cached(
        &self,
        local: &Xform,
        cached_pose: &mut [Xform],
        measured_index: u32,
        chain_child_index: Option<u32>,
        is_measured_transform_optimized: bool,
    ) {
        let mi = measured_index as usize;
        if self.is_mesh_rotation {
            cached_pose[mi] = if is_measured_transform_optimized {
                *local
            } else {
                let chain_child_index = chain_child_index.expect("a descendant has a chain child");
                mesh_rotation_update(
                    self.adapter(),
                    local,
                    &cached_pose[chain_child_index as usize],
                    &cached_pose[mi],
                    measured_index == chain_child_index,
                )
            };
            return;
        }
        let old = if is_measured_transform_optimized {
            self.identity
        } else {
            cached_pose[mi]
        };
        cached_pose[mi] = self.adapter().mul(&old, local);
    }
}

// quantize.transform.h

/// `get_chain_child_index`: the child of `ancestor` on the way to `descendant`. Returns
/// `INVALID_TRACK_INDEX` when the descendant is the ancestor.
const fn chain_child_index(parents: &[u32], ancestor: u32, descendant: u32) -> u32 {
    if descendant == ancestor {
        return INVALID_TRACK_INDEX;
    }
    let mut chain_transform_index = descendant;
    let mut parent_index = parents[chain_transform_index as usize];
    while parent_index != ancestor && parent_index != INVALID_TRACK_INDEX {
        chain_transform_index = parent_index;
        parent_index = parents[chain_transform_index as usize];
    }
    chain_transform_index
}

/// `get_local_bit_rate_permutation`: the bit rates of a permutation, one bit rate for each degree
/// of freedom. We try permutations from the lowest memory footprint to the highest.
fn local_bit_rate_permutation(num_dof: u32, permutation_index: usize) -> &'static [u8] {
    match num_dof {
        1 => &LOCAL_BIT_RATE_PERMUTATIONS_1_DOF[permutation_index],
        2 => &LOCAL_BIT_RATE_PERMUTATIONS_2_DOF[permutation_index],
        _ => &LOCAL_BIT_RATE_PERMUTATIONS_3_DOF[permutation_index],
    }
}

fn num_local_bit_rate_permutations(num_dof: u32) -> usize {
    match num_dof {
        1 => LOCAL_BIT_RATE_PERMUTATIONS_1_DOF.len(),
        2 => LOCAL_BIT_RATE_PERMUTATIONS_2_DOF.len(),
        _ => LOCAL_BIT_RATE_PERMUTATIONS_3_DOF.len(),
    }
}

/// `std::nextafter(value, FLT_MAX)`
fn next_float_up(value: f32) -> f32 {
    if value.is_nan() || value == f32::MAX || value == f32::INFINITY {
        value
    } else if value == 0.0 {
        f32::from_bits(1)
    } else if value > 0.0 {
        f32::from_bits(value.to_bits() + 1)
    } else {
        f32::from_bits(value.to_bits() - 1)
    }
}

/// `rtm::scalar_max(a, b)`: `a > b ? a : b`
#[inline(always)]
fn scalar_max(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// `rtm::scalar_min(a, b)`: `a < b ? a : b`
#[inline(always)]
fn scalar_min(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// What the error measurements of a segment share.
struct SegmentEnv<'a> {
    src: SampleSource<'a>,
    space_context: &'a SpaceContext<'a>,
    parents: &'a [u32],
    num_transforms: u32,
    /// Num samples within our segment.
    num_samples: u32,
    /// The clip relative index of the first sample of our segment.
    segment_sample_start_index: u32,
    sample_rate: f32,
    /// The duration of the full clip, not of the segment.
    clip_duration: f32,
    has_additive_base: bool,
}

impl SegmentEnv<'_> {
    /// The lossy local transform being optimized at a sample of the segment. `sample_indexf` is the
    /// clip relative sample index. With `clamp`, the scale is clamped to the scale floor of the
    /// transform: `clamp` holds the floor, and the signed floors of the segment.
    #[inline(always)]
    fn lossy_local(
        &self,
        database: &mut BitRateDatabase,
        transform_index: u32,
        bit_rates: BitRates,
        indices: CacheIndices,
        sample_index: u32,
        sample_indexf: f32,
        clamp: Option<(Vector4f, &[Vector4f])>,
    ) -> Vqvf {
        // The sample time is calculated from the full clip duration to be consistent with
        // decompression
        let sample_time = scalar_min(sample_indexf / self.sample_rate, self.clip_duration);
        let mut local = database.sample(self.src, transform_index, bit_rates, indices, sample_time);
        // Apply our additive onto our base, before the conversion
        if self.has_additive_base {
            local = self.space_context.apply_base(
                self.segment_sample_start_index + sample_index,
                transform_index,
                &local,
            );
        }
        if let Some((scale_floor, signed_floors)) = clamp {
            let signed_floor =
                signed_floors[(sample_index * self.num_transforms + transform_index) as usize];
            local.scale = clamp_scale_to_signed_floor(local.scale, scale_floor, signed_floor);
        }
        local
    }
}

/// The buffers of the bit rate search (`quantization_context`).
pub struct QuantizationContext<'a> {
    raw_clip: &'a ClipContext,
    space_context: &'a SpaceContext<'a>,
    error_metric: &'a ErrorMetric<'a>,
    settings: &'a CompressionSettings,
    database: BitRateDatabase,
    /// 1 per transform, the best ones once `find_optimal_bit_rates` returns.
    bit_rates: Vec<BitRates>,
    /// 1 per transform, per sample, in segment.
    local_raw: Vec<Vqvf>,
    /// 1 per transform, per sample, in segment.
    local_lossy: Vec<Vqvf>,
    /// 1 per transform, per sample, in segment. The buffers of the scale clamp are allocated on
    /// demand when a segment has a transform with scale below its scale floor.
    local_raw_clamped: Vec<Vqvf>,
    /// 1 per transform, per sample, in segment (allocated on demand).
    local_lossy_clamped: Vec<Vqvf>,
    /// 1 per transform, per sample, in segment.
    object_raw: Vec<Xform>,
    /// 1 per transform, per sample, in segment, see `Policy` for what they hold.
    cached_lossy: Vec<Xform>,
    /// 1 per transform, per sample, in segment (allocated on demand).
    object_raw_clamped: Vec<Xform>,
    /// 1 per transform, per sample, in segment (allocated on demand).
    cached_lossy_clamped: Vec<Xform>,
    /// 1 per transform, per sample, in segment (allocated on demand). The scale floor with the sign
    /// of the raw scale.
    signed_scale_floors: Vec<Vector4f>,
    /// 1 per transform, true when the clamp changes one of its scale samples in the segment.
    transform_has_clamped_scale: Vec<bool>,
    /// 1 per transform.
    has_clamped_ancestor_or_self: Vec<bool>,
}

impl<'a> QuantizationContext<'a> {
    pub fn new(
        clip: &ClipContext,
        raw_clip: &'a ClipContext,
        space_context: &'a SpaceContext<'a>,
        error_metric: &'a ErrorMetric<'a>,
        settings: &'a CompressionSettings,
    ) -> Self {
        // The bit rate search and the contributing error sample the lossy tracks with the bit rate
        // database. Without a variable format, the database has no samples.
        let is_database_used = settings.rotation_format.is_variable()
            || settings.translation_format.is_variable()
            || settings.scale_format.is_variable();
        let num_samples_per_track = if is_database_used {
            clip.segments[0].num_samples
        } else {
            0
        };
        let max_pose_size = (clip.num_bones
            * clip
                .segments
                .iter()
                .map(|s| s.num_samples)
                .max()
                .unwrap_or(0)) as usize;
        let num_bones = clip.num_bones as usize;
        Self {
            raw_clip,
            space_context,
            error_metric,
            settings,
            database: BitRateDatabase::new(
                settings,
                raw_clip,
                clip.num_bones,
                num_samples_per_track,
            ),
            bit_rates: vec![BitRates::default(); num_bones],
            local_raw: vec![Vqvf::identity(); max_pose_size],
            local_lossy: vec![Vqvf::identity(); max_pose_size],
            local_raw_clamped: Vec::new(),
            local_lossy_clamped: Vec::new(),
            object_raw: vec![Xform::default(); max_pose_size],
            cached_lossy: vec![Xform::default(); max_pose_size],
            object_raw_clamped: Vec::new(),
            cached_lossy_clamped: Vec::new(),
            signed_scale_floors: Vec::new(),
            transform_has_clamped_scale: vec![false; num_bones],
            has_clamped_ancestor_or_self: vec![false; num_bones],
        }
    }

    pub fn bit_rates(&self) -> &[BitRates] {
        &self.bit_rates
    }

    /// `initialize_bone_bit_rates_v2`: we initialize animated bit rates to the highest value
    /// possible (3x `f32`).
    fn initialize_bone_bit_rates(&mut self, clip: &ClipContext, segment: &SegmentContext) {
        let is_rotation_variable = self.settings.rotation_format.is_variable();
        let is_translation_variable = self.settings.translation_format.is_variable();
        let is_scale_variable = clip.has_scale && self.settings.scale_format.is_variable();
        for (bit_rates, bone_stream) in self.bit_rates.iter_mut().zip(&segment.bone_streams) {
            let pick = |is_variable: bool, is_constant: bool| {
                if is_variable && !is_constant {
                    HIGHEST_BIT_RATE
                } else {
                    INVALID_BIT_RATE
                }
            };
            *bit_rates = BitRates {
                rotation: pick(is_rotation_variable, bone_stream.is_rotation_constant),
                translation: pick(is_translation_variable, bone_stream.is_translation_constant),
                scale: pick(is_scale_variable, bone_stream.is_scale_constant),
            };
        }
    }

    /// `find_optimal_bit_rates_v2`: finds the bit rates of the transforms of a segment. It samples
    /// the segment, then `find_optimal_bit_rates_impl` runs the search with the policy of the
    /// segment.
    #[expect(
        clippy::excessive_nesting,
        reason = "hot loops of the bit rate search, kept in the shape of the C++ code they port"
    )]
    pub fn find_optimal_bit_rates(&mut self, clip: &ClipContext, segment_index: usize) {
        let segment = &clip.segments[segment_index];
        if !self.database.transforms.is_empty() {
            self.database.set_segment();
        }
        self.initialize_bone_bit_rates(clip, segment);

        let num_transforms = clip.num_bones;
        let n = num_transforms as usize;
        let num_samples = segment.num_samples;
        let sample_rate = clip.sample_rate;
        let clip_duration = clip.duration;
        let has_additive_base = self.space_context.has_base();
        let src = SampleSource {
            clip,
            segment,
            raw: self.raw_clip,
        };

        let all_indices: Vec<CacheIndices> = (0..num_transforms)
            .map(|t| {
                self.database
                    .find_cache_entries(t, self.bit_rates[t as usize])
            })
            .collect();
        let clip_shell_metadata = &clip.clip_shell_metadata;
        let clip_needs_scale_clamp = clip_shell_metadata
            .iter()
            .take(n)
            .any(|shell| shell.needs_scale_clamp);

        let mut has_default_scale = true;
        let mut segment_needs_scale_clamp = false;
        // Build our cached transforms by sampling everything in local space
        for sample_index in 0..num_samples {
            // The sample time is calculated from the full clip duration to be consistent with
            // decompression
            let sample_time = scalar_min(
                (segment.clip_sample_offset + sample_index) as f32 / sample_rate,
                clip_duration,
            );
            let pose = sample_index as usize * n..(sample_index as usize + 1) * n;
            // In local space
            sample_streams(
                self.raw_clip,
                sample_time,
                &mut self.local_raw[pose.clone()],
            );
            for transform_index in 0..num_transforms {
                let ti = transform_index as usize;
                self.local_lossy[pose.start + ti] = self.database.sample(
                    src,
                    transform_index,
                    self.bit_rates[ti],
                    all_indices[ti],
                    sample_time,
                );
            }
            if has_additive_base {
                let clip_sample_index = segment.clip_sample_offset + sample_index;
                // Apply our additives onto our base
                for transform_index in 0..num_transforms {
                    let i = pose.start + transform_index as usize;
                    self.local_raw[i] = self.space_context.apply_base(
                        clip_sample_index,
                        transform_index,
                        &self.local_raw[i],
                    );
                    self.local_lossy[i] = self.space_context.apply_base(
                        clip_sample_index,
                        transform_index,
                        &self.local_lossy[i],
                    );
                }
            }
            // Test if we have scale after applying our base pose since it might introduce scale
            for raw in &self.local_raw[pose.clone()] {
                let [x, y, z, _] = raw.scale.to_array();
                has_default_scale &= x == 1.0 && y == 1.0 && z == 1.0;
            }
            // Test if a raw or lossy scale is below the scale floor of its transform
            if clip_needs_scale_clamp && !segment_needs_scale_clamp {
                for transform_index in 0..n {
                    let shell = &clip_shell_metadata[transform_index];
                    if !shell.needs_scale_clamp {
                        continue;
                    }
                    let floor = shell.scale_floor().to_array();
                    let raw = self.local_raw[pose.start + transform_index]
                        .scale
                        .abs()
                        .to_array();
                    let lossy = self.local_lossy[pose.start + transform_index]
                        .scale
                        .abs()
                        .to_array();
                    if (0..3).any(|i| raw[i] < floor[i] || lossy[i] < floor[i]) {
                        segment_needs_scale_clamp = true;
                        break;
                    }
                }
            }
        }

        // Build a second set of poses with the clamped scale, we measure both
        if segment_needs_scale_clamp {
            let size = self.local_raw.len();
            self.local_raw_clamped.resize(size, Vqvf::identity());
            self.local_lossy_clamped.resize(size, Vqvf::identity());
            self.object_raw_clamped.resize(size, Xform::default());
            self.cached_lossy_clamped.resize(size, Xform::default());
            self.signed_scale_floors.resize(size, Vector4f::zero());
            self.transform_has_clamped_scale.fill(false);
            for sample_index in 0..num_samples as usize {
                for transform_index in 0..n {
                    let i = sample_index * n + transform_index;
                    let mut raw_transform = self.local_raw[i];
                    let mut lossy_transform = self.local_lossy[i];
                    let shell = &clip_shell_metadata[transform_index];
                    if shell.needs_scale_clamp {
                        let floor = shell.scale_floor();
                        // The raw and lossy scales use the same floor, it has the sign of the raw
                        // scale
                        let signed_floor = signed_scale_floor(raw_transform.scale, floor);
                        self.signed_scale_floors[i] = signed_floor;
                        let clamped_raw_scale =
                            clamp_scale_to_signed_floor(raw_transform.scale, floor, signed_floor);
                        let clamped_lossy_scale =
                            clamp_scale_to_signed_floor(lossy_transform.scale, floor, signed_floor);
                        let equal3 = |a: Vector4f, b: Vector4f| {
                            let (a, b) = (a.to_array(), b.to_array());
                            a[0] == b[0] && a[1] == b[1] && a[2] == b[2]
                        };
                        if !equal3(clamped_raw_scale, raw_transform.scale)
                            || !equal3(clamped_lossy_scale, lossy_transform.scale)
                        {
                            self.transform_has_clamped_scale[transform_index] = true;
                        }
                        raw_transform.scale = clamped_raw_scale;
                        lossy_transform.scale = clamped_lossy_scale;
                    }
                    self.local_raw_clamped[i] = raw_transform;
                    self.local_lossy_clamped[i] = lossy_transform;
                }
            }
            // The clamped scale of a transform also changes the object space transforms of its
            // descendants
            for transform_index in clip.topology.roots_first() {
                let ti = transform_index as usize;
                let parent_index = clip.topology.transforms[ti].parent_index;
                let parent_clamped = parent_index != INVALID_TRACK_INDEX
                    && self.has_clamped_ancestor_or_self[parent_index as usize];
                self.has_clamped_ancestor_or_self[ti] =
                    self.transform_has_clamped_scale[ti] || parent_clamped;
            }
        }

        let has_scale = !has_default_scale || segment_needs_scale_clamp;
        let is_mesh_rotation = self.space_context.space() == TransformSpace::MeshRotation;
        let env = SegmentEnv {
            src,
            space_context: self.space_context,
            parents: &[],
            num_transforms,
            num_samples,
            segment_sample_start_index: segment.clip_sample_offset,
            sample_rate,
            clip_duration,
            has_additive_base,
        };
        with_policy!(
            self.error_metric.selection(has_scale),
            is_mesh_rotation,
            |policy| {
                self.find_optimal_bit_rates_impl(clip, &env, &policy, segment_needs_scale_clamp);
            }
        );
    }

    /// `find_optimal_bit_rates_v2_impl`: the bit rate search.
    ///
    /// The local space poses of the segment are in `local_raw` and `local_lossy`, see
    /// `find_optimal_bit_rates`. The policy holds the transform math and the error metric, see
    /// `Policy`.
    ///
    /// # Bit rate optimization algorithm
    ///
    /// In order to properly calculate the error introduced by changing the bit rate, we need to
    /// measure the transforms most impacted by the change. These transforms form the critical
    /// transform set: ourself and all our descendants.
    ///
    /// We wish to measure the error in object/world space for each critical transform when testing
    /// a new bit rate. To that end, we need to carefully consider the best approach to avoid
    /// algorithmic complexity exploding.
    ///
    /// Let us use a single bone chain as an example:
    ///
    /// ```text
    /// r = (c2 * c1) * t * (p2 * p1)
    /// ```
    ///
    /// Where:
    /// - `c2`: a child transform of `c1`, also a leaf transform
    /// - `c1`: a child transform of `t`
    /// - `t`: the transform whose bit rate we are changing
    /// - `p2`: parent transform of `t`
    /// - `p1`: parent transform of `p2`, also a root transform
    /// - `r`: resulting local to world for `c2`
    ///
    /// Our key insight is that when `t` changes, the other transforms do not change. This means
    /// that we can pre-calculate `(c2 * c1)` and `(p2 * p1)` and re-use them over and over when
    /// testing each permutation. This converts our `O(N)` evaluation where `N` is the number of
    /// transforms into `O(1)` with just 2 multiplications to compute our final local to world
    /// transform for `c2`.
    ///
    /// Another key insight is that we wish to start optimizing the leaf transforms first. A
    /// transform has a single parent, but it can have many children. By optimizing the children
    /// first, we force the parent to retain more precision to accommodate them but each child can
    /// use fewer bits. If we went the other way around, a less precise parent may force its
    /// children to retain more bits.
    ///
    /// Our desired algorithm is thus as such:
    ///
    /// ```text
    /// for each transform X, sorted children first ...
    ///     for each bit rate permutation, sorted smallest first ...
    ///         for each critical transform of X ...
    ///             for each sample in segment ...
    ///                 Measure the error in object space, retain max error
    ///             if max error too high, break
    ///         if max error below precision threshold
    ///             update bit rate for X, break
    /// ```
    ///
    /// The algorithm complexity is thus as follows: `O(T*P*S*C)`. Where:
    /// - `T`: number of transforms
    /// - `P`: number of permutations to try
    /// - `S`: number of samples in segment
    /// - `C`: number of critical transforms
    ///
    /// # Cached transforms
    ///
    /// To facilitate the transform caching described above, we first compute every transform of
    /// every sample in object space. These represent the `t * (p2 * p1)` part above for each
    /// transform. This is reasonable because segments are fairly small and have a max of 32
    /// samples. Our algorithm starts at the leaves. The `(c2 * c1)` portion is thus missing,
    /// conceptually we can use the identity instead. Once we find the best bit rate for each
    /// transform, we need to update our cached values so that our parent transforms can leverage
    /// them. We move on from there.
    ///
    /// Let us walk through an example for this transform chain (child left, parent right): A, B, C,
    /// D. A is a leaf while D is a root.
    ///
    /// - First we optimize A, it has no children and so only its own cached transform needs to be
    ///   updated. We have no children and so `(c2 * c1)` is the identity while `(p2 * p1)` is B's
    ///   cached transform. We set A's cached transform to `A * identity` (because it has no
    ///   children).
    /// - Next, we move to optimize B. A's cached transform represents `(c2 * c1)` above while C's
    ///   cached transform is `(p2 * p1)`. We set A's cached transform to `A * B` (we roll B's
    ///   transform into it).
    /// - Next, we move to optimize C. A's cached transform represents `(c2 * c1)` while D's cached
    ///   transform is `(p2 * p1)`. We set A's cached transform to `A * B * C`.
    /// - Finally, we move to optimize D. It has no parent and so the `(p2 * p1)` portion is the
    ///   identity transform. We update A similarly and the process ends.
    ///
    /// The cached transforms of B and C follow the same process: we also measure them when we
    /// optimize their parents.
    ///
    /// # Transform chains
    ///
    /// The transform adapter selects the transform arithmetic. The product of some transform types
    /// is not associative. For example, the product of two `Vqvf` transforms with non-uniform 3D
    /// scale discards the shear. As such, the multiplication order is important and we cannot
    /// leverage caching as effectively. We have to calculate the object space transforms by
    /// traversing the transform chains manually. This is quite a bit slower, but thankfully,
    /// non-uniform 3D scale is uncommon. When the product is not associative, we take a slower
    /// path. Instead, the cached transforms will contain local space values once they have been
    /// optimized. We then multiply them one by one using transform chains as needed.
    ///
    /// In the mesh rotation space, the rotation of a parent moves its children but does not rotate
    /// them. The transform of a descendant relative to the transform being optimized changes with
    /// its rotation, thus the cache above does not apply. With VQ and VQS transforms, the cached
    /// transforms use another form that also measures each critical transform in constant time, see
    /// `mesh_rotation_offset`. It needs the child of the transform being optimized on the chain to
    /// each critical transform. The other transform types use the transform chains.
    ///
    /// Each segment selects its transform adapter and its transform metric: a segment without 3D
    /// scale uses VQ transforms when the metric supports them. With the built-in transform adapters
    /// and metrics, the compiler knows the policy code.
    ///
    /// # Potential improvements
    ///
    /// Track max error per critical transform. We stop iterating once we find a valid permutation
    /// that meets our precision thresholds but if we fail to find one, we use the best permutation.
    /// To find the best permutation, we should use the remaining optimization room instead of the
    /// best/lowest error. The optimization room is: `precision - error`. Ideally, we want our
    /// permutation error to be as close as possible to the allowed precision without exceeding it.
    /// If we exceed it, we want to minimize the amount of room left.
    ///
    /// Measure fewer transforms: we could use the dominant transforms and the leaves to trim down
    /// on the number of descendants we measure. It doesn't quite work at the moment as when bit
    /// rates change, it impacts dominance and we can't account for it easily if we calculate
    /// dominance up-front. We'd have to update the dominance as bit rates change.
    fn find_optimal_bit_rates_impl<const A: u8, const M: u8>(
        &mut self,
        clip: &ClipContext,
        env: &SegmentEnv,
        policy: &Policy<A, M>,
        segment_needs_scale_clamp: bool,
    ) {
        let topology = &*clip.topology;
        let parents: Vec<u32> = topology.transforms.iter().map(|t| t.parent_index).collect();
        let env = SegmentEnv {
            parents: &parents,
            ..*env
        };
        let n = env.num_transforms as usize;
        let num_samples = env.num_samples as usize;
        let segment = env.src.segment;
        let roots_first: Vec<u32> = topology.roots_first().collect();

        // Convert our poses into the runtime transform type and then to object space
        for sample_index in 0..num_samples {
            let pose = sample_index * n..(sample_index + 1) * n;
            policy.local_to_object_space(
                &roots_first,
                &parents,
                &self.local_raw[pose.clone()],
                &mut self.object_raw[pose.clone()],
            );
            policy.local_to_object_space(
                &roots_first,
                &parents,
                &self.local_lossy[pose.clone()],
                &mut self.cached_lossy[pose.clone()],
            );
            if segment_needs_scale_clamp {
                policy.local_to_object_space(
                    &roots_first,
                    &parents,
                    &self.local_raw_clamped[pose.clone()],
                    &mut self.object_raw_clamped[pose.clone()],
                );
                policy.local_to_object_space(
                    &roots_first,
                    &parents,
                    &self.local_lossy_clamped[pose.clone()],
                    &mut self.cached_lossy_clamped[pose],
                );
            }
        }

        // Without the cache, we multiply the transform chains manually
        let use_transform_chains = !policy.uses_cache();
        let needs_chain_child = policy.needs_chain_child();
        let rotation_supports_constant_tracks = segment.are_rotations_normalized;
        let translation_supports_constant_tracks = segment.are_translations_normalized;
        let scale_supports_constant_tracks = segment.are_scales_normalized;

        let mut critical_transform_indices: Vec<u32> = Vec::with_capacity(n);
        let mut critical_chain_child_indices: Vec<u32> = Vec::with_capacity(n);
        let mut critical_measure_order: Vec<u32> = Vec::with_capacity(n);
        let mut transform_chains: Vec<Vec<u32>> = Vec::new();

        let object_raw = core::mem::take(&mut self.object_raw);
        let mut cached_lossy = core::mem::take(&mut self.cached_lossy);
        let object_raw_clamped = core::mem::take(&mut self.object_raw_clamped);
        let mut cached_lossy_clamped = core::mem::take(&mut self.cached_lossy_clamped);
        let signed_scale_floors = core::mem::take(&mut self.signed_scale_floors);

        for transform_index in topology.leaves_first() {
            let ti = transform_index as usize;
            let transform_topology = &topology.transforms[ti];
            // Find our critical transform set: ourself + descendants. Critical transforms must be
            // sorted leaf first to ensure we update our cached transforms in the correct order.
            // Another important property is that if a transform has a descendant as its critical
            // transform, then each parent along the chain must also include the same critical
            // transform.
            critical_transform_indices.clear();
            critical_transform_indices.push(transform_index);
            critical_transform_indices.extend_from_slice(&transform_topology.descendants);
            // Sort leaf first
            critical_transform_indices.reverse();
            let num_critical_transforms = critical_transform_indices.len();

            // Find the child of the transform being optimized on the chain to each critical
            // transform
            critical_chain_child_indices.clear();
            critical_chain_child_indices.extend(critical_transform_indices.iter().map(
                |&critical| {
                    if needs_chain_child {
                        chain_child_index(&parents, transform_index, critical)
                    } else {
                        INVALID_TRACK_INDEX
                    }
                },
            ));
            // We measure the critical transforms in this order, see the permutation loop below
            critical_measure_order.clear();
            critical_measure_order.extend(0..num_critical_transforms as u32);

            // Without the cache, we need slower full chain processing: build our critical transform
            // chains up to the transform we are optimizing
            if use_transform_chains {
                transform_chains.resize(
                    num_critical_transforms.max(transform_chains.len()),
                    Vec::new(),
                );
                for (critical_chain_index, &critical_transform_index) in
                    critical_transform_indices.iter().enumerate()
                {
                    let chain = &mut transform_chains[critical_chain_index];
                    chain.clear();
                    let mut chain_transform_index = critical_transform_index;
                    chain.push(chain_transform_index);
                    while chain_transform_index != transform_index {
                        // If we haven't reached our optimizing transform, add the next one
                        chain_transform_index = parents[chain_transform_index as usize];
                        chain.push(chain_transform_index);
                    }
                }
            }

            let clamp_floor = |is_clamped: bool| {
                is_clamped.then(|| {
                    (
                        clip.clip_shell_metadata[ti].scale_floor(),
                        (&*signed_scale_floors),
                    )
                })
            };
            let transform_has_clamped_scale =
                segment_needs_scale_clamp && self.transform_has_clamped_scale[ti];

            // Bit rates at this point are the highest bit rate when the track is variable, or
            // `INVALID_BIT_RATE` when the track is constant/default for the whole clip or its
            // format is not variable
            let bone_bit_rates = self.bit_rates[ti];
            if bone_bit_rates.rotation == INVALID_BIT_RATE
                && bone_bit_rates.translation == INVALID_BIT_RATE
                && bone_bit_rates.scale == INVALID_BIT_RATE
            {
                // Update our cached transforms using our existing bit rate
                self.update_cached_transforms(
                    &env,
                    policy,
                    transform_index,
                    &critical_transform_indices,
                    &critical_chain_child_indices,
                    &mut cached_lossy,
                    None,
                );
                if segment_needs_scale_clamp {
                    self.update_cached_transforms(
                        &env,
                        policy,
                        transform_index,
                        &critical_transform_indices,
                        &critical_chain_child_indices,
                        &mut cached_lossy_clamped,
                        clamp_floor(transform_has_clamped_scale),
                    );
                }
                continue; // Every track bit rate is constant/default, nothing else to do
            }

            let mut best_bit_rates = bone_bit_rates;
            let mut best_error = 1.0e10_f32;
            // In bits
            let mut prev_transform_size = u32::MAX;
            let mut is_error_good_enough = false;

            // Determine how many degrees of freedom we have to optimize our bit rates
            let num_dof = u32::from(bone_bit_rates.rotation != INVALID_BIT_RATE)
                + u32::from(bone_bit_rates.translation != INVALID_BIT_RATE)
                + u32::from(bone_bit_rates.scale != INVALID_BIT_RATE);
            let num_bit_rate_permutations = num_local_bit_rate_permutations(num_dof);

            // If a bit rate is variable, grab a permutation for it. We'll only consume as many bit
            // rates as we have degrees of freedom. Also returns the size of the transform in bits.
            let apply_permutation = |permutation: &[u8]| {
                let mut bit_rates = bone_bit_rates;
                let mut dof_index = 0;
                let mut transform_size = 0;
                if bit_rates.rotation != INVALID_BIT_RATE {
                    bit_rates.rotation = permutation[dof_index];
                    dof_index += 1;
                    transform_size += num_bits_at_bit_rate(bit_rates.rotation);
                }
                if bit_rates.translation != INVALID_BIT_RATE {
                    bit_rates.translation = permutation[dof_index];
                    dof_index += 1;
                    transform_size += num_bits_at_bit_rate(bit_rates.translation);
                }
                if bit_rates.scale != INVALID_BIT_RATE {
                    bit_rates.scale = permutation[dof_index];
                    transform_size += num_bits_at_bit_rate(bit_rates.scale);
                }
                (bit_rates, transform_size)
            };

            // Measures the error of the critical transforms, stops at the first above
            // `reject_error`.
            //
            // A permutation is rejected when one critical transform reaches the best error, in any
            // order. When a permutation fails, the next permutations measure the critical transform
            // that failed first: the permutations of a transform are similar, and that critical
            // transform is likely to fail again. The order does not change the result, only the
            // number of critical transforms that we measure.
            let measure_critical = |this: &mut Self,
                                    bit_rates: BitRates,
                                    reject_error: f32,
                                    order: &mut Vec<u32>,
                                    mut on_error: Option<&mut dyn FnMut(u32, f32)>|
             -> bool {
                for measure_index in 0..num_critical_transforms {
                    let critical_chain_index = order[measure_index] as usize;
                    let critical_transform_index = critical_transform_indices[critical_chain_index];
                    let chain: &[u32] = if use_transform_chains {
                        &transform_chains[critical_chain_index]
                    } else {
                        &[]
                    };
                    let chain_child = critical_chain_child_indices[critical_chain_index];
                    let mut critical_transform_error = this.max_error(
                        &env,
                        policy,
                        bit_rates,
                        transform_index,
                        critical_transform_index,
                        chain_child,
                        chain,
                        &object_raw,
                        &cached_lossy,
                        reject_error,
                        None,
                    );
                    // A clamped scale changes this critical transform, also measure it with the
                    // clamped poses
                    if segment_needs_scale_clamp
                        && this.has_clamped_ancestor_or_self[critical_transform_index as usize]
                        && critical_transform_error < reject_error
                    {
                        let clamped_error = this.max_error(
                            &env,
                            policy,
                            bit_rates,
                            transform_index,
                            critical_transform_index,
                            chain_child,
                            chain,
                            &object_raw_clamped,
                            &cached_lossy_clamped,
                            reject_error,
                            clamp_floor(transform_has_clamped_scale),
                        );
                        critical_transform_error =
                            scalar_max(critical_transform_error, clamped_error);
                    }
                    if let Some(on_error) = on_error.as_mut() {
                        on_error(critical_transform_index, critical_transform_error);
                    }
                    if critical_transform_error >= reject_error {
                        // The error of this transform is too high, this permutation will not be
                        // selected. We move this critical transform to the front of the order
                        order[..=measure_index].rotate_right(1);
                        return false;
                    }
                }
                true
            };

            // The search rejects a permutation when one critical transform reaches the best error.
            // Before the search finds a permutation that is good enough, the best error is too
            // large to reject the permutations quickly. Thus, we measure the last permutation (raw)
            // first. If its error is not above the largest precision of the critical transforms, we
            // also reject each permutation with an error above that precision. The result does not
            // change:
            // - The search ends when the best permutation is good enough. Its error is then not
            //   above the largest precision.
            // - Otherwise, the search measures each permutation and selects the lowest error. The
            //   last permutation gives an upper bound for that error.
            //
            // Thus, a permutation with an error above the largest precision is never the best
            // permutation at the end of a size group, and is never selected.
            let mut search_threshold = 1.0e10_f32;
            {
                let max_critical_precision = critical_transform_indices
                    .iter()
                    .fold(0.0_f32, |acc, &critical| {
                        scalar_max(acc, clip.metadata[critical as usize].precision)
                    });
                // The smallest error that is above the largest precision
                let precision_threshold = next_float_up(max_critical_precision);
                let (last_bit_rates, _) = apply_permutation(local_bit_rate_permutation(
                    num_dof,
                    num_bit_rate_permutations - 1,
                ));
                self.bit_rates[ti] = last_bit_rates;
                let is_last_permutation_within_threshold = measure_critical(
                    self,
                    last_bit_rates,
                    precision_threshold,
                    &mut critical_measure_order,
                    None,
                );
                if is_last_permutation_within_threshold {
                    search_threshold = precision_threshold;
                }
            }

            // We try permutations from the lowest memory footprint to the highest
            for permutation_index in 0..num_bit_rate_permutations {
                let (desired_bit_rates, transform_size) =
                    apply_permutation(local_bit_rate_permutation(num_dof, permutation_index));
                // If our inputs aren't normalized per segment, we can't store them on 0 bits
                // because we'll have no segment range information. This occurs when we have a
                // single segment. Skip those permutations.
                if (!rotation_supports_constant_tracks && desired_bit_rates.rotation == 0)
                    || (!translation_supports_constant_tracks && desired_bit_rates.translation == 0)
                    || (!scale_supports_constant_tracks && desired_bit_rates.scale == 0)
                {
                    continue;
                }
                // If we already found a permutation that is good enough, we test all the others
                // that have the same size. Once the size changes, we stop.
                if is_error_good_enough && transform_size != prev_transform_size {
                    break;
                }
                prev_transform_size = transform_size;
                self.bit_rates[ti] = desired_bit_rates;

                // Calculate the error for each critical transform and find the least precise one
                let mut worst_critical_transform_error = 0.0_f32;
                let mut is_permutation_good_enough = true;
                // We reject this permutation when one critical transform reaches this error, see
                // above
                let reject_error = scalar_min(best_error, search_threshold);
                let mut on_error =
                    |critical_transform_index: u32, critical_transform_error: f32| {
                        // Each critical transform must stay within its own precision
                        let critical_transform_precision =
                            clip.metadata[critical_transform_index as usize].precision;
                        is_permutation_good_enough &=
                            critical_transform_error <= critical_transform_precision;
                        // We are only as precise as our least precise critical transform
                        worst_critical_transform_error =
                            scalar_max(critical_transform_error, worst_critical_transform_error);
                    };
                measure_critical(
                    self,
                    desired_bit_rates,
                    reject_error,
                    &mut critical_measure_order,
                    Some(&mut on_error),
                );

                if worst_critical_transform_error < best_error {
                    best_error = worst_critical_transform_error;
                    best_bit_rates = desired_bit_rates;
                    is_error_good_enough = is_permutation_good_enough;
                }
            }

            self.bit_rates[ti] = best_bit_rates;
            // Update our cached transforms using our new bit rate
            self.update_cached_transforms(
                &env,
                policy,
                transform_index,
                &critical_transform_indices,
                &critical_chain_child_indices,
                &mut cached_lossy,
                None,
            );
            if segment_needs_scale_clamp {
                self.update_cached_transforms(
                    &env,
                    policy,
                    transform_index,
                    &critical_transform_indices,
                    &critical_chain_child_indices,
                    &mut cached_lossy_clamped,
                    clamp_floor(transform_has_clamped_scale),
                );
            }
        }

        self.object_raw = object_raw;
        self.cached_lossy = cached_lossy;
        self.object_raw_clamped = object_raw_clamped;
        self.cached_lossy_clamped = cached_lossy_clamped;
        self.signed_scale_floors = signed_scale_floors;
    }

    /// `calculate_max_error_at_bit_rate_object_v2`: measures the object space error of a critical
    /// transform when we change the bit rate of the transform being optimized.
    ///
    /// When the policy uses the cache, we use the cached transforms: see
    /// `find_optimal_bit_rates_impl`. Otherwise, we multiply the transforms of the `chain`: from
    /// the critical transform up to the transform being optimized. `chain_child_index` is the child
    /// of the transform being optimized on the chain to the critical transform, or
    /// `INVALID_TRACK_INDEX` when the policy does not need it, see `mesh_rotation_offset`.
    ///
    /// Stops at the first sample whose error reaches `max_allowed_error`: the result is then only a
    /// lower bound of the error.
    #[expect(clippy::too_many_arguments)]
    fn max_error<const A: u8, const M: u8>(
        &mut self,
        env: &SegmentEnv,
        policy: &Policy<A, M>,
        bit_rates: BitRates,
        transform_index_being_optimized: u32,
        transform_index_to_measure: u32,
        chain_child_index: u32,
        chain: &[u32],
        object_raw: &[Xform],
        cached_lossy: &[Xform],
        max_allowed_error: f32,
        clamp: Option<(Vector4f, &[Vector4f])>,
    ) -> f32 {
        let n = env.num_transforms as usize;
        let parent_index = env.parents[transform_index_being_optimized as usize];
        let shell_distance =
            env.src.clip.metadata[transform_index_to_measure as usize].shell_distance;
        let uses_cache = policy.uses_cache();
        let indices = self
            .database
            .find_cache_entries(transform_index_being_optimized, bit_rates);
        // `None` is the identity
        let measured_index = (transform_index_being_optimized != transform_index_to_measure)
            .then_some(transform_index_to_measure);
        let chain_child = (chain_child_index != INVALID_TRACK_INDEX).then_some(chain_child_index);

        let mut sample_indexf = env.segment_sample_start_index as f32;
        let mut max_error_sq = 0.0_f32;
        let max_allowed_error_sq = max_allowed_error * max_allowed_error;
        for sample_index in 0..env.num_samples {
            // Sample our streams and calculate the error
            let local = env.lossy_local(
                &mut self.database,
                transform_index_being_optimized,
                bit_rates,
                indices,
                sample_index,
                sample_indexf,
                clamp,
            );
            let pose = sample_index as usize * n..(sample_index as usize + 1) * n;
            let cached_pose = &cached_lossy[pose.clone()];
            // Use our local transform being optimized and convert the transform to measure into
            // object space
            // result = measured_to_transform * transform_being_optimized * transform_to_root
            let measured_to_root_raw =
                &object_raw[pose.start + transform_index_to_measure as usize];
            let parent_to_root =
                (parent_index != INVALID_TRACK_INDEX).then(|| &cached_pose[parent_index as usize]);
            let error_sq = if uses_cache {
                policy.measure_cached(
                    shell_distance,
                    &local,
                    parent_to_root,
                    cached_pose,
                    measured_index,
                    chain_child,
                    measured_to_root_raw,
                )
            } else {
                // The cached transforms of the chain hold local space transforms, we multiply them
                // one by one
                policy.measure_chain(
                    shell_distance,
                    &local,
                    parent_to_root,
                    cached_pose,
                    chain,
                    measured_to_root_raw,
                )
            };
            max_error_sq = scalar_max(max_error_sq, error_sq);
            sample_indexf += 1.0;
            if error_sq >= max_allowed_error_sq {
                break; // The error is too high, early out
            }
        }
        scalar::sqrt(max_error_sq)
    }

    /// `update_cached_transforms_v2`: updates the cached transforms after we select the bit rate of
    /// the transform being optimized.
    ///
    /// When the policy uses the cache, we combine the transform being optimized with the cached
    /// transform of each critical transform. Otherwise, the cached transform of the transform being
    /// optimized holds its local space transform. `critical_chain_child_indices` holds the chain
    /// child of each critical transform when the policy needs it, see `mesh_rotation_offset`.
    #[expect(clippy::too_many_arguments)]
    #[expect(
        clippy::excessive_nesting,
        reason = "hot loops of the bit rate search, kept in the shape of the C++ code they port"
    )]
    fn update_cached_transforms<const A: u8, const M: u8>(
        &mut self,
        env: &SegmentEnv,
        policy: &Policy<A, M>,
        transform_index_being_optimized: u32,
        critical_transform_indices: &[u32],
        critical_chain_child_indices: &[u32],
        cached_lossy: &mut [Xform],
        clamp: Option<(Vector4f, &[Vector4f])>,
    ) {
        let n = env.num_transforms as usize;
        let uses_cache = policy.uses_cache();
        let needs_chain_child = policy.needs_chain_child();
        let bit_rates = self.bit_rates[transform_index_being_optimized as usize];
        let indices = self
            .database
            .find_cache_entries(transform_index_being_optimized, bit_rates);
        let mut sample_indexf = env.segment_sample_start_index as f32;
        for sample_index in 0..env.num_samples {
            let local = env.lossy_local(
                &mut self.database,
                transform_index_being_optimized,
                bit_rates,
                indices,
                sample_index,
                sample_indexf,
                clamp,
            );
            let cached_pose =
                &mut cached_lossy[sample_index as usize * n..(sample_index as usize + 1) * n];
            let local = policy.convert(&local);
            if needs_chain_child {
                // The new cached transform of a critical transform uses the cached transform of its
                // chain child. We update the chain children last: the children of the transform
                // being optimized, then the transform itself
                for pass_index in 0..3 {
                    for (&critical_transform_index, &chain_child_index) in
                        critical_transform_indices
                            .iter()
                            .zip(critical_chain_child_indices)
                    {
                        let is_transform_being_optimized =
                            critical_transform_index == transform_index_being_optimized;
                        let is_chain_child = critical_transform_index == chain_child_index;
                        let critical_pass_index = if is_transform_being_optimized {
                            2
                        } else {
                            i32::from(is_chain_child)
                        };
                        if critical_pass_index != pass_index {
                            continue;
                        }
                        let chain_child =
                            (chain_child_index != INVALID_TRACK_INDEX).then_some(chain_child_index);
                        policy.update_cached(
                            &local,
                            cached_pose,
                            critical_transform_index,
                            chain_child,
                            is_transform_being_optimized,
                        );
                    }
                }
            } else if uses_cache {
                // Our cached transforms contain the combined measured_to_transform from some parent
                // transform in the chain up to the transform we measure (e.g. leaf)
                for &critical_transform_index in critical_transform_indices {
                    policy.update_cached(
                        &local,
                        cached_pose,
                        critical_transform_index,
                        None,
                        critical_transform_index == transform_index_being_optimized,
                    );
                }
            } else {
                // Without the cache, our cached transforms after optimization contain the local
                // space transform
                cached_pose[transform_index_being_optimized as usize] = local;
            }
            sample_indexf += 1.0;
        }
    }

    /// `quantize_all_streams`: quantizes the streams of a segment with the bit rates of
    /// `find_optimal_bit_rates`. Default tracks aren't quantized.
    pub fn quantize_all_streams(&self, clip: &mut ClipContext, segment_index: usize) {
        let settings = self.settings;
        let has_scale = clip.has_scale;
        let raw_bone_streams = &self.raw_clip.segments[0].bone_streams;
        let segment = &mut clip.segments[segment_index];
        let segment_sample_start_index = segment.clip_sample_offset;
        for (bone_index, bone_stream) in segment.bone_streams.iter_mut().enumerate() {
            let bit_rates = self.bit_rates[bone_index];
            let raw_bone_stream = &raw_bone_streams[bone_index];

            if !bone_stream.is_rotation_default {
                if settings.rotation_format.is_variable() {
                    bone_stream.rotations = if bone_stream.is_rotation_constant {
                        // If our format is variable, we keep them fixed at the highest bit rate in
                        // the variant
                        let highest = settings.rotation_format.variant().highest_precision();
                        quantize_fixed_rotation_stream(&bone_stream.rotations, highest)
                    } else {
                        quantize_variable_rotation_stream(
                            bone_stream,
                            raw_bone_stream,
                            bit_rates.rotation,
                            settings.rotation_format,
                            segment_sample_start_index,
                        )
                    };
                } else {
                    bone_stream.rotations = quantize_fixed_rotation_stream(
                        &bone_stream.rotations,
                        settings.rotation_format,
                    );
                }
            }

            if !bone_stream.is_translation_default {
                bone_stream.translations = if settings.translation_format.is_variable()
                    && !bone_stream.is_translation_constant
                {
                    quantize_variable_vector_stream(
                        &bone_stream.translations,
                        &raw_bone_stream.translations,
                        bone_stream.constant_translation,
                        bit_rates.translation,
                        segment_sample_start_index,
                    )
                } else {
                    let format = if bone_stream.is_translation_constant {
                        // Constant translation tracks store the remaining sample with full
                        // precision
                        VectorFormat::Vector3fFull
                    } else {
                        settings.translation_format
                    };
                    quantize_fixed_vector_stream(&bone_stream.translations, format)
                };
            }

            if has_scale && !bone_stream.is_scale_default {
                bone_stream.scales =
                    if settings.scale_format.is_variable() && !bone_stream.is_scale_constant {
                        quantize_variable_vector_stream(
                            &bone_stream.scales,
                            &raw_bone_stream.scales,
                            bone_stream.constant_scale,
                            bit_rates.scale,
                            segment_sample_start_index,
                        )
                    } else {
                        let format = if bone_stream.is_scale_constant {
                            // Constant scale tracks store the remaining sample with full precision
                            VectorFormat::Vector3fFull
                        } else {
                            settings.scale_format
                        };
                        quantize_fixed_vector_stream(&bone_stream.scales, format)
                    };
            }
        }
    }
}

/// `get_packed_rotation_size`
const fn packed_rotation_size(format: RotationFormat) -> u32 {
    match format {
        RotationFormat::QuatfFull => 16,
        _ => 12,
    }
}

/// `quantize_fixed_rotation_stream`: packs a stream with a full precision format. We expect all our
/// samples to have the same width of 16 bytes.
fn quantize_fixed_rotation_stream(
    raw_stream: &TrackStream,
    rotation_format: RotationFormat,
) -> TrackStream {
    let num_samples = raw_stream.num_samples;
    let mut quantized = TrackStream::new(
        num_samples,
        packed_rotation_size(rotation_format),
        raw_stream.sample_rate,
        StreamFormat::Rotation(rotation_format),
        INVALID_BIT_RATE,
    );
    for sample_index in 0..num_samples {
        let rotation = raw_stream.raw_vector(sample_index);
        let out = quantized.raw_sample_bytes_mut(sample_index);
        match rotation_format {
            RotationFormat::QuatfFull => pack_vector4_128(rotation, out),
            // With `QuatfDropLargestFull`, the sample holds the index of its dropped component in
            // bit 30 of [x] and [y]
            RotationFormat::QuatfDropWFull | RotationFormat::QuatfDropLargestFull => {
                pack_vector3_96(rotation, out);
            }
            _ => {}
        }
    }
    quantized
}

/// `quantize_variable_rotation_stream`: packs a stream at a bit rate. The samples of the lossy
/// track are normalized and relative to the segment, the raw track has the samples of the whole
/// clip.
fn quantize_variable_rotation_stream(
    lossy_track: &TransformStreams,
    raw_track: &TransformStreams,
    bit_rate: u8,
    rotation_format: RotationFormat,
    segment_sample_start_index: u32,
) -> TrackStream {
    let lossy_rotations = &lossy_track.rotations;
    let num_samples = if is_constant_bit_rate(bit_rate) {
        1
    } else {
        lossy_rotations.num_samples
    };
    let mut quantized = TrackStream::new(
        num_samples,
        16,
        lossy_rotations.sample_rate,
        StreamFormat::Rotation(rotation_format),
        bit_rate,
    );
    if is_constant_bit_rate(bit_rate) {
        pack_vector3_u48(
            lossy_track.constant_rotation,
            quantized.raw_sample_bytes_mut(0),
        );
    } else {
        let num_bits = num_bits_at_bit_rate(bit_rate);
        for sample_index in 0..num_samples {
            if is_raw_bit_rate(bit_rate) {
                let rotation = raw_track
                    .rotations
                    .raw_vector(segment_sample_start_index + sample_index);
                let rotation = convert_rotation(
                    rotation,
                    rotation_format,
                    u32::from(lossy_track.rotation_dropped_component),
                );
                pack_vector3_96(rotation, quantized.raw_sample_bytes_mut(sample_index));
            } else {
                let rotation = lossy_rotations.raw_vector(sample_index);
                pack_vector3_uxx(
                    rotation,
                    num_bits,
                    quantized.raw_sample_bytes_mut(sample_index),
                );
            }
        }
    }
    quantized
}

/// `quantize_fixed_translation_stream` and `quantize_fixed_scale_stream`: like
/// `quantize_fixed_rotation_stream`.
fn quantize_fixed_vector_stream(raw_stream: &TrackStream, format: VectorFormat) -> TrackStream {
    let num_samples = raw_stream.num_samples;
    let sample_size = if format == VectorFormat::Vector3fFull {
        12
    } else {
        0
    };
    let mut quantized = TrackStream::new(
        num_samples,
        sample_size,
        raw_stream.sample_rate,
        StreamFormat::Vector(format),
        INVALID_BIT_RATE,
    );
    if format == VectorFormat::Vector3fFull {
        for sample_index in 0..num_samples {
            let value = raw_stream.raw_vector(sample_index);
            pack_vector3_96(value, quantized.raw_sample_bytes_mut(sample_index));
        }
    }
    quantized
}

/// `quantize_variable_translation_stream` and `quantize_variable_scale_stream`: like
/// `quantize_variable_rotation_stream`.
fn quantize_variable_vector_stream(
    lossy_stream: &TrackStream,
    raw_stream: &TrackStream,
    constant_value: Vector4f,
    bit_rate: u8,
    segment_sample_start_index: u32,
) -> TrackStream {
    let num_samples = if is_constant_bit_rate(bit_rate) {
        1
    } else {
        lossy_stream.num_samples
    };
    let mut quantized = TrackStream::new(
        num_samples,
        16,
        lossy_stream.sample_rate,
        StreamFormat::Vector(VectorFormat::Vector3fVariable),
        bit_rate,
    );
    if is_constant_bit_rate(bit_rate) {
        pack_vector3_u48(constant_value, quantized.raw_sample_bytes_mut(0));
    } else {
        let num_bits = num_bits_at_bit_rate(bit_rate);
        for sample_index in 0..num_samples {
            if is_raw_bit_rate(bit_rate) {
                let value = raw_stream.raw_vector(segment_sample_start_index + sample_index);
                pack_vector3_96(value, quantized.raw_sample_bytes_mut(sample_index));
            } else {
                let value = lossy_stream.raw_vector(sample_index);
                pack_vector3_uxx(
                    value,
                    num_bits,
                    quantized.raw_sample_bytes_mut(sample_index),
                );
            }
        }
    }
    quantized
}

/// `quantize_streams`: finds the bit rates of each segment and quantizes its streams.
pub fn quantize_streams(
    clip: &mut ClipContext,
    settings: &CompressionSettings,
    raw_clip: &ClipContext,
    space_context: &SpaceContext,
    error_metric: &ErrorMetric,
) -> Vec<Vec<BitRates>> {
    let mut bit_rates_per_segment = Vec::with_capacity(clip.segments.len());
    if clip.num_bones == 0 || clip.num_samples == 0 {
        return bit_rates_per_segment;
    }
    let is_any_variable = settings.rotation_format.is_variable()
        || settings.translation_format.is_variable()
        || settings.scale_format.is_variable();
    let mut context =
        QuantizationContext::new(clip, raw_clip, space_context, error_metric, settings);
    for segment_index in 0..clip.segments.len() {
        // If we use a variable bit rate, run our optimization algorithm to find the optimal bit
        // rates
        if is_any_variable {
            context.find_optimal_bit_rates(clip, segment_index);
        }
        // If we need the contributing error of each frame, find it now before we quantize
        if settings.metadata.include_contributing_error {
            let contributing_error = context.find_contributing_error(clip, segment_index);
            clip.segments[segment_index].contributing_error = contributing_error;
        }
        // Quantize our streams now that we found the optimal bit rates
        context.quantize_all_streams(clip, segment_index);
        bit_rates_per_segment.push(context.bit_rates().to_vec());
    }
    // If we need the contributing error of each keyframe, sort them for the whole clip
    if settings.metadata.include_contributing_error {
        sort_contributing_error(clip);
    }
    bit_rates_per_segment
}

// Contributing error: `find_contributing_error_impl`, `contributing_error_v2_t` and `sort_contributing_error`
//
// Partitioning is done in two phases: calculating the error contribution for every frame and a
// global optimization pass.
//
// Phase 1:
//
// For every clip we compress, when requested, we calculate the contributing error of every frame
// and store it in optional metadata. Later this metadata is used to create a database.
//
// To calculate the contributing error, we iterate over every segment. For every frame we can remove
// (e.g. not first/last of clip/segment), calculate the resulting error of every frame between the
// remaining frames. For example, say we have frame 0, 1, 2, 3, and 4. We first try removing frame 1
// and calculate the error. We repeat this for frame 2 and 3 individually. The frame with the lowest
// error is the least important one and can be removed first. Suppose it is frame 1, we'll append in
// the metadata for that segment that the first frame to remove is frame 1 and the contributing
// error we just calculated.
//
// We then loop again over every frame we can remove. We'll try removing frame 2 by measuring the
// error at frame 1 and 2 once it is removed (by interpolating between frame 0 and 3). The resulting
// error is the largest error of every frame we test. And we then try removing frame 3 on its own.
// Once we have a contributing error for frame 2 and 3, we again pick the lowest and append it to
// our segment metadata. We repeat this until every frame has been sorted. Each segment is processed
// individually.
//
// This metadata is stored at the end of the clip.
//
// Phase 2:
//
// `build_database` takes a list of compressed clips as inputs and outputs a list of compressed
// clips as well as a new database. Every input clip must contain the metadata from phase 1.
//
// Using our tier distribution information, we can calculate how many frames we have that can be
// moved to the database and how many each tier will contain. We then start with the highest tier
// (tier 2) which will contain the least important frames. These frames contribute the least to our
// accuracy (they have the lowest contributing error as calculated in phase 1). For every tier, we
// iterate over every clip/segment and find the lowest contributing error. Once we found it, we
// assign it to our tier until the tier is full. Repeat for every tier.
//
// This is thus a globally optimal process. If we wish to retain the 20% most important frames in
// tier 0 (our compressed clips) and 80% in the database, we can. Some clips might see more than 80%
// of their frames moved to the database while others might see less.

impl QuantizationContext<'_> {
    /// `find_contributing_error_v2`: the order in which we strip the keyframes of a segment, and
    /// the error that each keyframe contributes.
    ///
    /// We always measure with the policy with scale, to ensure that when we strip keyframes based
    /// on the measured error the resulting clip error remains consistent. Without scale in the clip
    /// and in the additive base, the runtime error metric selects the policy without scale.
    pub fn find_contributing_error(
        &mut self,
        clip: &ClipContext,
        segment_index: usize,
    ) -> Vec<KeyframeStrippingMetadata> {
        let is_mesh_rotation = self.space_context.space() == TransformSpace::MeshRotation;
        with_policy!(
            self.error_metric.selection(true),
            is_mesh_rotation,
            |policy| { self.find_contributing_error_impl(clip, segment_index, &policy) }
        )
    }

    /// `find_contributing_error_impl`, with the pose error of `contributing_error_v2_t`: it
    /// measures the error of the interpolated lossy poses with a policy of the bit rate search. A
    /// segment has no more than 32 samples.
    #[expect(
        clippy::excessive_nesting,
        reason = "hot loops of the bit rate search, kept in the shape of the C++ code they port"
    )]
    fn find_contributing_error_impl<const A: u8, const M: u8>(
        &mut self,
        clip: &ClipContext,
        segment_index: usize,
        policy: &Policy<A, M>,
    ) -> Vec<KeyframeStrippingMetadata> {
        let segment = &clip.segments[segment_index];
        let num_frames = segment.num_samples;
        let num_transforms = clip.num_bones;
        let n = num_transforms as usize;
        let segment_sample_start_index = segment.clip_sample_offset;
        let sample_rate = clip.sample_rate;
        let clip_duration = clip.duration;
        let playback_scale = clip.playback_scale;
        let has_additive_base = self.space_context.has_base();
        let topology = &*clip.topology;
        let parents: Vec<u32> = topology.transforms.iter().map(|t| t.parent_index).collect();
        let roots_first: Vec<u32> = topology.roots_first().collect();
        let clip_shell_metadata = &clip.clip_shell_metadata;

        // contributing_error_v2_t: samples the raw poses of the segment and converts them to object space
        let clip_needs_scale_clamp = clip_shell_metadata
            .iter()
            .take(n)
            .any(|shell| shell.needs_scale_clamp);
        let mut segment_needs_scale_clamp = false;
        for sample_index in 0..num_frames {
            let clip_sample_index = segment_sample_start_index + sample_index;
            // The sample time is calculated from the full clip duration to be consistent with
            // decompression
            let sample_time = scalar_min(clip_sample_index as f32 / sample_rate, clip_duration);
            let pose = sample_index as usize * n..(sample_index as usize + 1) * n;
            // In local space
            sample_streams(
                self.raw_clip,
                sample_time,
                &mut self.local_raw[pose.clone()],
            );
            if has_additive_base {
                // Apply our additives onto our base, before the conversion
                for transform_index in 0..num_transforms {
                    let i = pose.start + transform_index as usize;
                    self.local_raw[i] = self.space_context.apply_base(
                        clip_sample_index,
                        transform_index,
                        &self.local_raw[i],
                    );
                }
            }
            // Test if a raw scale is below the scale floor of its transform
            if clip_needs_scale_clamp && !segment_needs_scale_clamp {
                for transform_index in 0..n {
                    let shell = &clip_shell_metadata[transform_index];
                    if !shell.needs_scale_clamp {
                        continue;
                    }
                    let floor = shell.scale_floor().to_array();
                    let raw = self.local_raw[pose.start + transform_index]
                        .scale
                        .abs()
                        .to_array();
                    if (0..3).any(|i| raw[i] < floor[i]) {
                        segment_needs_scale_clamp = true;
                        break;
                    }
                }
            }
        }

        if segment_needs_scale_clamp {
            let size = self.local_raw.len();
            self.local_raw_clamped.resize(size, Vqvf::identity());
            self.object_raw_clamped.resize(size, Xform::default());
            self.cached_lossy_clamped.resize(size, Xform::default());
            self.signed_scale_floors.resize(size, Vector4f::zero());
            self.transform_has_clamped_scale.fill(false);
            for sample_index in 0..num_frames as usize {
                for transform_index in 0..n {
                    let i = sample_index * n + transform_index;
                    let mut raw_transform = self.local_raw[i];
                    let shell = &clip_shell_metadata[transform_index];
                    if shell.needs_scale_clamp {
                        let floor = shell.scale_floor();
                        let signed_floor = signed_scale_floor(raw_transform.scale, floor);
                        self.signed_scale_floors[i] = signed_floor;
                        let clamped_scale =
                            clamp_scale_to_signed_floor(raw_transform.scale, floor, signed_floor);
                        let (a, b) = (clamped_scale.to_array(), raw_transform.scale.to_array());
                        if !(a[0] == b[0] && a[1] == b[1] && a[2] == b[2]) {
                            self.transform_has_clamped_scale[transform_index] = true;
                        }
                        raw_transform.scale = clamped_scale;
                    }
                    self.local_raw_clamped[i] = raw_transform;
                }
                let pose = sample_index * n..(sample_index + 1) * n;
                policy.local_to_object_space(
                    &roots_first,
                    &parents,
                    &self.local_raw_clamped[pose.clone()],
                    &mut self.object_raw_clamped[pose],
                );
            }
            for transform_index in clip.topology.roots_first() {
                let ti = transform_index as usize;
                let parent_index = clip.topology.transforms[ti].parent_index;
                let parent_clamped = parent_index != INVALID_TRACK_INDEX
                    && self.has_clamped_ancestor_or_self[parent_index as usize];
                self.has_clamped_ancestor_or_self[ti] =
                    self.transform_has_clamped_scale[ti] || parent_clamped;
            }
        }

        for sample_index in 0..num_frames as usize {
            let pose = sample_index * n..(sample_index + 1) * n;
            policy.local_to_object_space(
                &roots_first,
                &parents,
                &self.local_raw[pose.clone()],
                &mut self.object_raw[pose],
            );
        }

        // find_contributing_error_impl
        let mut contributing_error =
            vec![KeyframeStrippingMetadata::default(); num_frames as usize];
        let segment_index_u32 = segment.segment_index;
        let mut frames_retained = u32::MAX; // By default, every frame is present
        // A frame is retained when its bit is set, the first frame is the most significant bit
        let is_retained = |frames: u32, frame_index: u32| (frames & (1 << (31 - frame_index))) != 0;

        // First and last frame of the segment cannot be removed and thus contribute infinite error
        // We could retain only the first/last frames of the clip instead but it would mean
        // interpolating with a frame from the previous/next segments
        contributing_error[0] =
            KeyframeStrippingMetadata::new(0, segment_index_u32, u32::MAX, f32::INFINITY, false);
        contributing_error[num_frames as usize - 1] = KeyframeStrippingMetadata::new(
            num_frames - 1,
            segment_index_u32,
            u32::MAX,
            f32::INFINITY,
            false,
        );

        let src = SampleSource {
            clip,
            segment,
            raw: self.raw_clip,
        };
        let all_indices: Vec<CacheIndices> = (0..num_transforms)
            .map(|t| {
                self.database
                    .find_cache_entries(t, self.bit_rates[t as usize])
            })
            .collect();
        let mut lossy_transforms_start = vec![Vqvf::identity(); n];
        let mut lossy_transforms_end = vec![Vqvf::identity(); n];
        let mut lossy_local_pose = vec![Vqvf::identity(); n];
        let mut lossy_local_pose_clamped = vec![Vqvf::identity(); n];
        let mut lossy_object_pose = vec![Xform::default(); n];
        let mut lossy_object_pose_clamped = vec![Xform::default(); n];

        // We iterate until every frame but the first and last have been removed
        for iteration_count in 1..num_frames.saturating_sub(1) {
            let mut best_error = KeyframeStrippingMetadata::new(
                u32::MAX,
                segment_index_u32,
                u32::MAX,
                f32::INFINITY,
                false,
            );

            // Calculate how much error each frame contributes as we remove them, skip the first and last
            // We could cache the contributing error and only invalidate it when we remove a frame
            for frame_index in 1..num_frames - 1 {
                // We'll attempt to remove the current frame if it hasn't been removed already
                if !is_retained(frames_retained, frame_index) {
                    continue; // This frame has already been removed, skip it
                }
                // Find the first frame before the current one that is retained, it'll be our
                // interpolation start point
                let mut interp_start_frame_index = frame_index - 1;
                while !is_retained(frames_retained, interp_start_frame_index) {
                    interp_start_frame_index -= 1;
                }
                // Find the first frame after the current one that is retained, it'll be our
                // interpolation end point
                let mut interp_end_frame_index = frame_index + 1;
                while !is_retained(frames_retained, interp_end_frame_index) {
                    interp_end_frame_index += 1;
                }

                // The sample time is calculated from the full clip duration to be consistent with decompression
                let interp_start_time = scalar_min(
                    (interp_start_frame_index + segment_sample_start_index) as f32 / sample_rate,
                    clip_duration,
                );
                let interp_end_time = scalar_min(
                    (interp_end_frame_index + segment_sample_start_index) as f32 / sample_rate,
                    clip_duration,
                );
                // We'll calculate the resulting error on every frame already removed that lives in
                // between the remaining two interpolation frames
                for transform_index in 0..num_transforms {
                    let ti = transform_index as usize;
                    lossy_transforms_start[ti] = self.database.sample(
                        src,
                        transform_index,
                        self.bit_rates[ti],
                        all_indices[ti],
                        interp_start_time,
                    );
                }
                for transform_index in 0..num_transforms {
                    let ti = transform_index as usize;
                    lossy_transforms_end[ti] = self.database.sample(
                        src,
                        transform_index,
                        self.bit_rates[ti],
                        all_indices[ti],
                        interp_end_time,
                    );
                }

                // We'll retain the worst error as the current frame's contributing error
                let mut max_contributing_error_sq = 0.0_f32;
                let mut is_keyframe_trivial = true;
                for interp_frame_index in interp_start_frame_index + 1..interp_end_frame_index {
                    let interpolation_alpha = find_linear_interpolation_alpha(
                        interp_frame_index as f32,
                        interp_start_frame_index,
                        interp_end_frame_index,
                        SampleRoundingPolicy::None,
                        SampleLoopingPolicy::Clamp,
                    );

                    // Interpolate our transforms in local space before we convert or apply the additive
                    for ti in 0..n {
                        let start = &lossy_transforms_start[ti];
                        let end = &lossy_transforms_end[ti];
                        lossy_local_pose[ti] = Vqvf {
                            rotation: quat_lerp_stable(
                                start.rotation,
                                end.rotation,
                                interpolation_alpha,
                            ),
                            translation: Vector4f::lerp(
                                start.translation,
                                end.translation,
                                interpolation_alpha,
                            ),
                            scale: Vector4f::lerp(start.scale, end.scale, interpolation_alpha),
                        };
                    }

                    // contributing_error_v2_t::measure
                    let clip_sample_index = segment_sample_start_index + interp_frame_index;
                    // Apply our additives onto our base, before the conversion
                    if has_additive_base {
                        for transform_index in 0..num_transforms {
                            let ti = transform_index as usize;
                            lossy_local_pose[ti] = self.space_context.apply_base(
                                clip_sample_index,
                                transform_index,
                                &lossy_local_pose[ti],
                            );
                        }
                    }
                    if segment_needs_scale_clamp {
                        let pose_signed_floors =
                            &self.signed_scale_floors[interp_frame_index as usize * n..];
                        for ti in 0..n {
                            let mut lossy_transform = lossy_local_pose[ti];
                            if self.transform_has_clamped_scale[ti] {
                                let floor = clip_shell_metadata[ti].scale_floor();
                                lossy_transform.scale = clamp_scale_to_signed_floor(
                                    lossy_transform.scale,
                                    floor,
                                    pose_signed_floors[ti],
                                );
                            }
                            lossy_local_pose_clamped[ti] = lossy_transform;
                        }
                        policy.local_to_object_space(
                            &roots_first,
                            &parents,
                            &lossy_local_pose_clamped,
                            &mut lossy_object_pose_clamped,
                        );
                    }
                    policy.local_to_object_space(
                        &roots_first,
                        &parents,
                        &lossy_local_pose,
                        &mut lossy_object_pose,
                    );

                    let pose_start = interp_frame_index as usize * n;
                    for ti in 0..n {
                        let transform_data = &clip.metadata[ti];
                        let mut error_sq = policy.error(
                            transform_data.shell_distance,
                            &self.object_raw[pose_start + ti],
                            &lossy_object_pose[ti],
                        );
                        if segment_needs_scale_clamp && self.has_clamped_ancestor_or_self[ti] {
                            let clamped_error_sq = policy.error(
                                transform_data.shell_distance,
                                &self.object_raw_clamped[pose_start + ti],
                                &lossy_object_pose_clamped[ti],
                            );
                            error_sq = scalar_max(error_sq, clamped_error_sq);
                        }
                        let precision_sq = transform_data.precision * transform_data.precision;
                        max_contributing_error_sq = scalar_max(max_contributing_error_sq, error_sq);
                        is_keyframe_trivial &= error_sq <= precision_sq;
                    }
                }

                // The keyframe stripping threshold and the database compare the contributing error of clips with
                // different playback scales, thus we store it in playback units
                let max_contributing_errorf =
                    scalar::sqrt(max_contributing_error_sq) * playback_scale;

                // If our current frame's contributing error is lowest, it is the best candidate for removal
                // If our best error is infinite, we assign it anyway in case we cannot remove any
                // more keyframes. A later keyframe may end up replacing us but if it isn't the
                // case, the keyframe will be retained as is the case for those with infinite error
                // (such as the first/last of a segment) are never removed.
                if max_contributing_errorf < best_error.stripping_error
                    || best_error.keyframe_index == u32::MAX
                {
                    best_error = KeyframeStrippingMetadata::new(
                        frame_index,
                        segment_index_u32,
                        iteration_count - 1,
                        max_contributing_errorf,
                        is_keyframe_trivial,
                    );
                }
            }

            // We found the best frame to remove, remove it
            contributing_error[best_error.keyframe_index as usize] = best_error;
            frames_retained &= !(1 << (31 - best_error.keyframe_index));
        }

        // We found the contributing error for every keyframe, sort them by the order they should be
        // stripped from this segment
        // `std::sort` uses an insertion sort with 32 entries or less: it is stable, like `sort_by_key`
        contributing_error.sort_by_key(|entry| entry.stripping_index);
        contributing_error
    }
}

/// `sort_contributing_error`: the stripping order relative to the whole clip. Now that every
/// segment has been populated, the stripping order is relative to each segment, we need it to be
/// relative to the whole clip.
fn sort_contributing_error(clip: &mut ClipContext) {
    let num_samples = clip.num_samples;
    let num_segments = clip.segments.len();
    let mut num_stripped_in_segment = vec![0_u32; num_segments];
    let mut contributing_error = Vec::with_capacity(num_samples as usize);
    for stripping_index in 0..num_samples {
        let mut best_error =
            KeyframeStrippingMetadata::new(u32::MAX, 0, u32::MAX, f32::INFINITY, false);
        for (segment, &segment_strip_index) in clip.segments.iter().zip(&num_stripped_in_segment) {
            if segment_strip_index >= segment.num_samples {
                continue; // We've stripped every keyframe from this segment
            }
            // We use <= because if the stripping error is the same, the order in which we remove
            // keyframes doesn't matter and once all keyframes that can be stripped have been
            // removed, only the boundary keyframes will remain and we'll match here with infinity.
            if segment.contributing_error[segment_strip_index as usize].stripping_error
                <= best_error.stripping_error
            {
                best_error = segment.contributing_error[segment_strip_index as usize];
            }
        }

        // Update our stripping and keyframe indices to make it relative to the clip
        best_error.stripping_index = stripping_index;
        best_error.keyframe_index +=
            clip.segments[best_error.segment_index as usize].clip_sample_offset;
        num_stripped_in_segment[best_error.segment_index as usize] += 1;
        contributing_error.push(best_error);
    }
    clip.contributing_error = contributing_error;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Track, TrackArray, TrackDescTransform};

    /// `make_clip` of `test_track_bit_rate_database.cpp`: a chain of transforms.
    fn make_clip(num_transforms: u32, num_samples: u32) -> TrackArray {
        let tracks = (0..num_transforms)
            .map(|transform_index| {
                let desc = TrackDescTransform {
                    output_index: transform_index,
                    parent_index: transform_index
                        .checked_sub(1)
                        .unwrap_or(INVALID_TRACK_INDEX),
                    ..TrackDescTransform::default()
                };
                let samples = (0..num_samples)
                    .map(|sample_index| Vqvf {
                        translation: Vector4f::new(sample_index as f32, 1.0, 2.0, 0.0),
                        ..Vqvf::identity()
                    })
                    .collect();
                Track::new_vqvf(desc, samples, 30.0)
            })
            .collect();
        TrackArray::from_tracks(tracks)
    }

    /// Port of `track_bit_rate_database allocated size` (`test_track_bit_rate_database.cpp`):
    /// the C++ test measures the allocations, here the buffers have the sizes of
    /// `get_required_size`.
    #[test]
    fn bit_rate_database_sizes() {
        let settings = CompressionSettings::default();

        // The C++ bitsets use more than one entry for each track with more than 32 samples
        let num_transforms = 5;
        for num_samples in [1, 16, 31, 40] {
            let tracks = make_clip(num_transforms, num_samples);
            let (mut clip, _) = ClipContext::new(
                &tracks,
                settings.rotation_format,
                1.0,
                false,
                TransformSpace::Local,
            );

            for has_scale in [true, false] {
                clip.has_scale = has_scale;
                let database = BitRateDatabase::new(&settings, &clip, num_transforms, num_samples);

                let num_tracks_per_transform = if has_scale { 3 } else { 2 };
                let num_cached_tracks =
                    (num_transforms * num_tracks_per_transform * NUM_BIT_RATES_CACHED_PER_TRACK)
                        as usize;
                let num_cached_samples = num_cached_tracks * num_samples as usize;
                assert_eq!(
                    database.transforms.len(),
                    num_transforms as usize,
                    "{num_samples} samples, has scale: {has_scale}"
                );
                assert_eq!(
                    database.valid.len(),
                    num_cached_samples,
                    "{num_samples} samples, has scale: {has_scale}"
                );
                assert_eq!(
                    database.data.len(),
                    num_cached_samples,
                    "{num_samples} samples, has scale: {has_scale}"
                );
            }

            // Without samples, the database is not used and allocates nothing
            let database = BitRateDatabase::new(&settings, &clip, num_transforms, 0);
            assert!(database.transforms.is_empty(), "{num_samples} samples");
            assert!(database.valid.is_empty(), "{num_samples} samples");
            assert!(database.data.is_empty(), "{num_samples} samples");
        }
    }

    // Ports of the packing tests of `tests/sources/math/test_scalar_packing.cpp` and
    // `test_vector4_packing.cpp`: the packing side is here. Rust has no signed packing
    // (`pack_scalar_signed`, `pack_vector3_s48`, ...), no `pack_vector4_64`/`pack_vector4_32`/
    // `pack_vector3_32` and no `get_packed_vector_size`: those parts are not ported. The
    // `pack_vector4_uXX` and `pack_vector2_uXX` of C++ are `pack_scalar_unsigned` for each lane,
    // with the layout of `pack_vector3_uxx`: `pack_lanes_uxx` does the same.

    use acl_core::math::packing::{
        unpack_scalarf_32_unsafe, unpack_scalarf_uxx_unsafe, unpack_vector2_64_unsafe,
        unpack_vector2_uxx_unsafe, unpack_vector3_96_unsafe, unpack_vector3_mixed_unsafe,
        unpack_vector4_128_unsafe, unpack_vector4_uxx_unsafe,
    };

    const OFFSETS: [u32; 10] = [0, 1, 5, 31, 32, 33, 63, 64, 65, 93];

    /// `unpack_scalar_unsigned`
    fn unpack_scalar_unsigned(value: u32, num_bits: u32) -> f32 {
        let max_value = (1_u32 << num_bits) - 1;
        value as f32 * (1.0 / max_value as f32)
    }

    fn near_equal_lanes(lhs: Vector4f, rhs: Vector4f, num_lanes: usize) -> bool {
        let (lhs, rhs) = (lhs.to_array(), rhs.to_array());
        (0..num_lanes).all(|lane| (lhs[lane] - rhs[lane]).abs() <= 1.0E-6)
    }

    fn shift_right_u256(value: u128, shift: u32) -> (u128, u128) {
        if shift == 0 {
            (value, 0)
        } else {
            (value >> shift, value << (128 - shift))
        }
    }

    /// `memcpy_bits(dst, bit_offset, data, 0, num_bits)`: the first `num_bits` (at most 128) bits
    /// of `data` at `bit_offset` (below 128) of a buffer filled with `fill`.
    fn copy_bits(data: &[u8], num_bits: u32, bit_offset: u32, fill: u8) -> [u8; 48] {
        let mut source = [0_u8; 16];
        let len = data.len().min(16);
        source[..len].copy_from_slice(&data[..len]);
        let mask = if num_bits >= 128 {
            u128::MAX
        } else {
            !(u128::MAX >> num_bits)
        };
        let (bits_hi, bits_lo) = shift_right_u256(u128::from_be_bytes(source) & mask, bit_offset);
        let (mask_hi, mask_lo) = shift_right_u256(mask, bit_offset);
        let fill_bits = u128::from_ne_bytes([fill; 16]);
        let mut out = [fill; 48];
        out[..16].copy_from_slice(&((fill_bits & !mask_hi) | bits_hi).to_be_bytes());
        out[16..32].copy_from_slice(&((fill_bits & !mask_lo) | bits_lo).to_be_bytes());
        out
    }

    /// `pack_vector4_128` with each lane in big-endian order, as the C++ tests byte swap it.
    fn pack_vector4_128_be(vector: Vector4f) -> [u8; 16] {
        let mut bytes = [0_u8; 16];
        pack_vector4_128(vector, &mut bytes);
        for lane in bytes.as_chunks_mut::<4>().0 {
            lane.reverse();
        }
        bytes
    }

    /// `pack_vector4_uXX_unsafe` and `pack_vector2_uXX_unsafe`: `pack_scalar_unsigned` of each
    /// lane, the lanes follow each other in big-endian order.
    fn pack_lanes_uxx(lanes: &[f32], num_bits: u32) -> [u8; 16] {
        let packed = lanes
            .iter()
            .zip(1_u32..)
            .fold(0_u128, |packed, (&lane, index)| {
                packed
                    | (u128::from(pack_scalar_unsigned(lane, num_bits)) << (128 - num_bits * index))
            });
        packed.to_be_bytes()
    }

    #[test]
    fn scalar_packing_math() {
        for num_bits in 1..23 {
            let max_value = (1_u32 << num_bits) - 1;

            assert_eq!(pack_scalar_unsigned(0.0, num_bits), 0, "{num_bits} bits");
            assert_eq!(
                pack_scalar_unsigned(1.0, num_bits),
                max_value,
                "{num_bits} bits"
            );
            assert!(
                unpack_scalar_unsigned(0, num_bits) <= 0.0,
                "{num_bits} bits"
            );
            assert!(
                (unpack_scalar_unsigned(max_value, num_bits) - 1.0).abs() <= 1.0E-6,
                "{num_bits} bits"
            );

            let num_errors = (0..max_value)
                .filter(|&value| {
                    let unpacked = unpack_scalar_unsigned(value, num_bits);
                    pack_scalar_unsigned(unpacked, num_bits) != value
                        || !(0.0..=1.0).contains(&unpacked)
                })
                .count();
            assert_eq!(num_errors, 0, "{num_bits} bits");
        }
    }

    #[test]
    #[expect(
        clippy::excessive_precision,
        reason = "the values of the C++ test, rounded to f32 as in C++"
    )]
    fn unpack_scalarf_96_unsafe() {
        let vec0 = Vector4f::new(6123.123812, 19237.01293127, 0.913912387, 0.1816253);
        let packed = pack_vector4_128_be(vec0);
        for offset in OFFSETS {
            for (lane, expected) in [vec0.x(), vec0.y()].into_iter().enumerate() {
                let bytes = copy_bits(&packed[lane * 4..], 32, offset, 0);
                // SAFETY: 8 readable bytes past the bit offset.
                let scalar1 = unsafe { unpack_scalarf_32_unsafe(bytes.as_ptr(), offset) };
                assert!(
                    (scalar1 - expected).abs() <= 1.0E-6,
                    "lane {lane}, offset {offset}"
                );
            }
        }
    }

    fn test_unpack_scalarf_uxx_unsafe(bit_rates: core::ops::Range<u8>) {
        for bit_rate in bit_rates {
            let num_bits = num_bits_at_bit_rate(bit_rate);
            let max_value = (1_u32 << num_bits) - 1;
            for value in 0..=max_value {
                let value_unsigned = unpack_scalar_unsigned(value, num_bits).clamp(0.0, 1.0);
                let buffer = pack_lanes_uxx(&[value_unsigned, value_unsigned], num_bits);
                for offset in core::iter::once(0).chain(OFFSETS) {
                    let bytes = copy_bits(&buffer, num_bits * 4, offset, 0);
                    // SAFETY: 4 readable bytes past the bit offset.
                    let scalar1 =
                        unsafe { unpack_scalarf_uxx_unsafe(num_bits, bytes.as_ptr(), offset) };
                    assert!(
                        (scalar1 - value_unsigned).abs() <= 1.0E-6,
                        "{num_bits} bits, value {value}, offset {offset}"
                    );
                }
            }
        }
    }

    /// Test is slow, split it into two parts, second highest bit rate on its own. Highest bit rate
    /// is full precision `f32`, it uses a different function.
    ///
    /// Tests every possible input up to second highest bit rate.
    #[test]
    fn unpack_scalarf_uxx_unsafe_part0() {
        test_unpack_scalarf_uxx_unsafe(1..HIGHEST_BIT_RATE - 1);
    }

    /// Tests every possible input for second highest bit rate.
    #[test]
    fn unpack_scalarf_uxx_unsafe_part1() {
        test_unpack_scalarf_uxx_unsafe(HIGHEST_BIT_RATE - 1..HIGHEST_BIT_RATE);
    }

    #[test]
    #[expect(
        clippy::excessive_precision,
        reason = "the values of the C++ test, rounded to f32 as in C++"
    )]
    fn pack_vector4_128_round_trips() {
        let vec0 = Vector4f::new(6123.123812, 19237.01293127, 1891.019231829, 0.913912387);
        let mut bytes = [0_u8; 16];
        pack_vector4_128(vec0, &mut bytes);
        let vec1 = load4(&bytes);
        assert_eq!(
            vec0.to_array().map(f32::to_bits),
            vec1.to_array().map(f32::to_bits),
            "aligned"
        );

        let packed = pack_vector4_128_be(vec0);
        for offset in OFFSETS {
            let bytes = copy_bits(&packed, 128, offset, 0);
            // SAFETY: 24 readable bytes past the bit offset.
            let vec1 = unsafe { unpack_vector4_128_unsafe(bytes.as_ptr(), offset) };
            assert!(near_equal_lanes(vec0, vec1, 4), "offset {offset}");
        }
    }

    /// The C++ test also unpacks the little-endian `pack_vector3_96` output: Rust has no unpack
    /// function for it.
    #[test]
    #[expect(
        clippy::excessive_precision,
        reason = "the values of the C++ test, rounded to f32 as in C++"
    )]
    fn pack_vector3_96_round_trips() {
        let vec0 = Vector4f::new(6123.123812, 19237.01293127, 0.913912387, 0.0);
        let mut bytes = [0_u8; 16];
        pack_vector3_96(vec0, &mut bytes);
        for lane in bytes[..12].as_chunks_mut::<4>().0 {
            lane.reverse();
        }
        for offset in OFFSETS {
            let shifted = copy_bits(&bytes, 96, offset, 0);
            // SAFETY: 24 readable bytes past the bit offset.
            let vec1 = unsafe { unpack_vector3_96_unsafe(shifted.as_ptr(), offset) };
            assert!(near_equal_lanes(vec0, vec1, 3), "offset {offset}");
        }
    }

    #[test]
    fn pack_vector3_48_round_trips() {
        for value in 0..65536 {
            let value_unsigned = unpack_scalar_unsigned(value, 16);
            let vec0 = Vector4f::splat(value_unsigned);
            let mut bytes = [0_u8; 16];
            pack_vector3_u48(vec0, &mut bytes);
            // SAFETY: 16 readable bytes.
            let vec1 = unsafe { unpack_vector3_u48_unsafe(bytes.as_ptr()) };
            assert!(near_equal_lanes(vec0, vec1, 3), "value {value}");
        }
    }

    #[test]
    fn decay_vector3_48_matches() {
        for value in 0..65536 {
            let vec0 = Vector4f::splat(unpack_scalar_unsigned(value, 16));
            let vec1 = decay_vector3_uxx(vec0, 16);
            assert!(near_equal_lanes(vec0, vec1, 3), "value {value}");
        }
    }

    /// The `value`, `value + 1` and `value + 2` lanes of the C++ tests, clamped.
    fn three_values(value: u32, max_value: u32, num_bits: u32) -> Vector4f {
        let lane = |offset: u32| {
            unpack_scalar_unsigned((value + offset).min(max_value), num_bits).clamp(0.0, 1.0)
        };
        Vector4f::new(lane(0), lane(1), lane(2), 0.0)
    }

    fn test_pack_vector3_xx(bit_rates: core::ops::Range<u8>) {
        for bit_rate in bit_rates {
            let num_bits = num_bits_at_bit_rate(bit_rate);
            let max_value = (1_u32 << num_bits) - 1;

            // 3 values at a time to speed things up
            for value in (0..=max_value).step_by(3) {
                let vec0 = three_values(value, max_value, num_bits);
                let mut buffer = [0_u8; 64];
                pack_vector3_uxx(vec0, num_bits, &mut buffer);
                // SAFETY: 64 readable bytes.
                let vec1 = unsafe { unpack_vector3_uxx_unsafe(num_bits, buffer.as_ptr(), 0) };
                assert!(
                    near_equal_lanes(vec0, vec1, 3),
                    "{num_bits} bits, value {value}"
                );

                for offset in OFFSETS {
                    let bytes = copy_bits(&buffer, num_bits * 3, offset, 0);
                    // SAFETY: 48 readable bytes.
                    let vec1 =
                        unsafe { unpack_vector3_uxx_unsafe(num_bits, bytes.as_ptr(), offset) };
                    assert!(
                        near_equal_lanes(vec0, vec1, 3),
                        "{num_bits} bits, value {value}, offset {offset}"
                    );
                }
            }
        }
    }

    /// Test is slow, split it into two parts, second highest bit rate on its own. Highest bit rate
    /// is full precision `f32`, it uses a different function.
    ///
    /// Tests every possible input up to second highest bit rate.
    #[test]
    fn pack_vector3_xx_part0() {
        test_pack_vector3_xx(1..HIGHEST_BIT_RATE - 1);
    }

    /// Tests every possible input for second highest bit rate.
    #[test]
    fn pack_vector3_xx_part1() {
        test_pack_vector3_xx(HIGHEST_BIT_RATE - 1..HIGHEST_BIT_RATE);
    }

    #[test]
    fn decay_vector3_xx_matches() {
        for bit_rate in 1..HIGHEST_BIT_RATE {
            let num_bits = num_bits_at_bit_rate(bit_rate);
            let max_value = (1_u32 << num_bits) - 1;

            // 3 values at a time to speed things up
            for value in (0..=max_value).step_by(3) {
                let vec0 = three_values(value, max_value, num_bits);
                let vec1 = decay_vector3_uxx(vec0, num_bits);
                assert!(
                    near_equal_lanes(vec0, vec1, 3),
                    "{num_bits} bits, value {value}"
                );
            }
        }
    }

    fn test_unpack_vector3_mixed(bit_rates: core::ops::Range<u8>) {
        for bit_rate in bit_rates {
            let num_bits = num_bits_at_bit_rate(bit_rate);
            let quantization_num_bits = num_bits.min(num_bits_at_bit_rate(HIGHEST_BIT_RATE - 1));
            let max_value = (1_u32 << quantization_num_bits) - 1;

            // 3 values at a time to speed things up
            for value in (0..=max_value).step_by(3) {
                let vec0 = three_values(value, max_value, quantization_num_bits);
                let mut buffer = [0_u8; 64];
                if bit_rate == HIGHEST_BIT_RATE {
                    buffer[..16].copy_from_slice(&pack_vector4_128_be(vec0));
                } else {
                    pack_vector3_uxx(vec0, num_bits, &mut buffer);
                }
                // SAFETY: 64 readable bytes.
                let vec1 = unsafe { unpack_vector3_mixed_unsafe(num_bits, buffer.as_ptr(), 0) };
                assert!(
                    near_equal_lanes(vec0, vec1, 3),
                    "{num_bits} bits, value {value}"
                );

                for offset in OFFSETS {
                    let bytes = copy_bits(&buffer, num_bits * 3, offset, 0xFF);
                    // SAFETY: 48 readable bytes.
                    let vec1 =
                        unsafe { unpack_vector3_mixed_unsafe(num_bits, bytes.as_ptr(), offset) };
                    assert!(
                        near_equal_lanes(vec0, vec1, 3),
                        "{num_bits} bits, value {value}, offset {offset}"
                    );
                }
            }
        }
    }

    /// Test is slow, split it into two parts, the two highest bit rates on their own.
    ///
    /// Tests every possible input up to second highest bit rate.
    #[test]
    fn unpack_vector3_mixed_part0() {
        test_unpack_vector3_mixed(1..HIGHEST_BIT_RATE - 1);
    }

    /// Tests every possible input for the second highest bit rate, and the same values with the
    /// highest one.
    #[test]
    fn unpack_vector3_mixed_part1() {
        test_unpack_vector3_mixed(HIGHEST_BIT_RATE - 1..HIGHEST_BIT_RATE + 1);
    }

    fn test_pack_vector4_xx(bit_rates: core::ops::Range<u8>) {
        for bit_rate in bit_rates {
            let num_bits = num_bits_at_bit_rate(bit_rate);
            let max_value = (1_u32 << num_bits) - 1;

            // 4 values at a time to speed things up
            for value in (0..=max_value).step_by(4) {
                let lanes = [0, 1, 2, 3].map(|index| {
                    unpack_scalar_unsigned((value + index).min(max_value), num_bits).clamp(0.0, 1.0)
                });
                let vec0 = Vector4f::new(lanes[0], lanes[1], lanes[2], lanes[3]);
                let buffer = pack_lanes_uxx(&lanes, num_bits);
                for offset in core::iter::once(0).chain(OFFSETS) {
                    let bytes = copy_bits(&buffer, num_bits * 4, offset, 0);
                    // SAFETY: 48 readable bytes.
                    let vec1 =
                        unsafe { unpack_vector4_uxx_unsafe(num_bits, bytes.as_ptr(), offset) };
                    assert!(
                        near_equal_lanes(vec0, vec1, 4),
                        "{num_bits} bits, value {value}, offset {offset}"
                    );
                }
            }
        }
    }

    /// Test is slow, split it into two parts, second highest bit rate on its own. Highest bit rate
    /// is full precision `f32`, it uses a different function.
    ///
    /// Tests every possible input up to second highest bit rate.
    #[test]
    fn pack_vector4_xx_part0() {
        test_pack_vector4_xx(1..HIGHEST_BIT_RATE - 1);
    }

    /// Tests every possible input for second highest bit rate.
    #[test]
    fn pack_vector4_xx_part1() {
        test_pack_vector4_xx(HIGHEST_BIT_RATE - 1..HIGHEST_BIT_RATE);
    }

    #[test]
    #[expect(
        clippy::excessive_precision,
        reason = "the values of the C++ test, rounded to f32 as in C++"
    )]
    fn pack_vector2_64_round_trips() {
        let vec0 = Vector4f::new(6123.123812, 19237.01293127, 0.913912387, 0.0);
        let packed = pack_vector4_128_be(vec0);
        for offset in OFFSETS {
            let bytes = copy_bits(&packed, 64, offset, 0);
            // SAFETY: 48 readable bytes.
            let vec1 = unsafe { unpack_vector2_64_unsafe(bytes.as_ptr(), offset) };
            assert!(near_equal_lanes(vec0, vec1, 2), "offset {offset}");
        }
    }

    fn test_pack_vector2_xx(bit_rates: core::ops::Range<u8>) {
        for bit_rate in bit_rates {
            let num_bits = num_bits_at_bit_rate(bit_rate);
            let max_value = (1_u32 << num_bits) - 1;

            // 2 values at a time to speed things up
            for value in (0..=max_value).step_by(2) {
                let lanes = [0, 1].map(|index| {
                    unpack_scalar_unsigned((value + index).min(max_value), num_bits).clamp(0.0, 1.0)
                });
                let vec0 = Vector4f::new(lanes[0], lanes[1], 0.0, 0.0);
                let buffer = pack_lanes_uxx(&lanes, num_bits);
                for offset in core::iter::once(0).chain(OFFSETS) {
                    let bytes = copy_bits(&buffer, num_bits * 2, offset, 0);
                    // SAFETY: 48 readable bytes.
                    let vec1 =
                        unsafe { unpack_vector2_uxx_unsafe(num_bits, bytes.as_ptr(), offset) };
                    assert!(
                        near_equal_lanes(vec0, vec1, 2),
                        "{num_bits} bits, value {value}, offset {offset}"
                    );
                }
            }
        }
    }

    /// Test is slow, split it into two parts, second highest bit rate on its own. Highest bit rate
    /// is full precision `f32`, it uses a different function.
    ///
    /// Tests every possible input up to second highest bit rate.
    #[test]
    fn pack_vector2_xx_part0() {
        test_pack_vector2_xx(1..HIGHEST_BIT_RATE - 1);
    }

    /// Tests every possible input for second highest bit rate.
    #[test]
    fn pack_vector2_xx_part1() {
        test_pack_vector2_xx(HIGHEST_BIT_RATE - 1..HIGHEST_BIT_RATE);
    }

    /// The size checks of "quat packing math" (`tests/sources/math/test_quat_packing.cpp`). Rust
    /// has no `pack_quat_*`/`unpack_quat_*` functions: the round trips are not ported.
    #[test]
    fn packed_rotation_sizes() {
        use super::super::transform_passes::range_reduction_rotation_size;

        assert_eq!(packed_rotation_size(RotationFormat::QuatfFull), 16, "full");
        assert_eq!(
            packed_rotation_size(RotationFormat::QuatfDropWFull),
            12,
            "drop w full"
        );
        assert_eq!(
            packed_rotation_size(RotationFormat::QuatfDropLargestFull),
            12,
            "drop largest full"
        );

        let range_sizes = [
            (RotationFormat::QuatfFull, 32),
            (RotationFormat::QuatfDropWFull, 24),
            (RotationFormat::QuatfDropWVariable, 24),
            (RotationFormat::QuatfDropLargestFull, 24),
            (RotationFormat::QuatfDropLargestVariable, 24),
        ];
        for (format, size) in range_sizes {
            assert_eq!(range_reduction_rotation_size(format), size, "{format:?}");
        }
    }

    // Port of "mesh rotation cache" (`tests/sources/compression/test_bit_rate_policies.cpp`).

    /// `rtm::quat_from_euler` with angles in degrees.
    fn quat_from_euler_deg(pitch: f32, yaw: f32, roll: f32) -> Quatf {
        let to_half_rad = |degrees: f32| degrees * (core::f32::consts::PI / 180.0) * 0.5;
        let (sp, cp) = (
            libm::sinf(to_half_rad(pitch)),
            libm::cosf(to_half_rad(pitch)),
        );
        let (sy, cy) = (libm::sinf(to_half_rad(yaw)), libm::cosf(to_half_rad(yaw)));
        let (sr, cr) = (libm::sinf(to_half_rad(roll)), libm::cosf(to_half_rad(roll)));
        Quatf::new(
            cr * sp * sy - sr * cp * cy,
            -cr * sp * cy - sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        )
    }

    /// The transforms of a chain F -> X -> A -> B -> D (parent first). F is the object transform of
    /// the parent of X, the others are the values in mesh rotation space.
    fn make_chain_values(has_scale: bool) -> [Vqvf; 5] {
        let rotations = [
            quat_from_euler_deg(10.0, -35.0, 70.0),
            quat_from_euler_deg(-60.0, 25.0, 5.0),
            quat_from_euler_deg(45.0, 80.0, -20.0),
            quat_from_euler_deg(-15.0, -50.0, 130.0),
            quat_from_euler_deg(90.0, 15.0, -75.0),
        ];
        let translations = [
            Vector4f::new(1.0, -2.0, 3.0, 0.0),
            Vector4f::new(0.0, 4.0, -1.5, 0.0),
            Vector4f::new(2.5, 0.5, 1.0, 0.0),
            Vector4f::new(-1.0, 3.0, 0.25, 0.0),
            Vector4f::new(0.75, -0.5, 2.0, 0.0),
        ];
        let scales = [1.5, 0.5, 2.0, 1.25, 0.8];
        core::array::from_fn(|index| Vqvf {
            rotation: rotations[index],
            translation: translations[index],
            scale: Vector4f::splat(if has_scale { scales[index] } else { 1.0 }),
        })
    }

    /// Simulates the search on the chain X -> A -> B -> D: it optimizes D, B, and A, then it
    /// measures each transform when it optimizes X. It compares the result with the mesh rotation
    /// product.
    fn test_mesh_rotation_cache(adapter: Adapter, values: &[Vqvf; 5]) {
        let [f_object, x_local, a_local, b_local, d_local] =
            values.map(|value| adapter.convert(&value));

        // The object transforms with the mesh rotation product
        let x_object = adapter.mul_mesh_rotation(&x_local, &f_object);
        let a_object = adapter.mul_mesh_rotation(&a_local, &x_object);
        let b_object = adapter.mul_mesh_rotation(&b_local, &a_object);
        let d_object = adapter.mul_mesh_rotation(&d_local, &b_object);

        // Optimize D: its cached transform holds its local transform
        let mut d_cached = d_local;

        // Optimize B: D is its chain child
        d_cached = mesh_rotation_update(adapter, &b_local, &d_cached, &d_cached, true);
        let mut b_cached = b_local;

        // Optimize A: B is the chain child of D and B
        d_cached = mesh_rotation_update(adapter, &a_local, &b_cached, &d_cached, false);
        b_cached = mesh_rotation_update(adapter, &a_local, &b_cached, &b_cached, true);
        let a_cached = a_local;

        // Optimize X: A is the chain child of D, B, and A
        let a_measured = mesh_rotation_measure(adapter, &x_object, &a_cached, &a_cached, true);
        let b_measured = mesh_rotation_measure(adapter, &x_object, &a_cached, &b_cached, false);
        let d_measured = mesh_rotation_measure(adapter, &x_object, &a_cached, &d_cached, false);

        let threshold = 1.0E-4;

        // We compare points: the X, Y, and Z lanes hold the X, Y, and Z unit axes, the W lane holds
        // the origin
        let points = [
            Vector4f::new(1.0, 0.0, 0.0, 0.0),
            Vector4f::new(0.0, 1.0, 0.0, 0.0),
            Vector4f::new(0.0, 0.0, 1.0, 0.0),
        ];
        let near_equal4 = |lhs: Vector4f, rhs: Vector4f| {
            let (lhs, rhs) = (lhs.to_array(), rhs.to_array());
            (0..4).all(|lane| (lhs[lane] - rhs[lane]).abs() <= threshold)
        };
        let pairs = [
            (a_object, a_measured),
            (b_object, b_measured),
            (d_object, d_measured),
        ];
        for (index, (expected, measured)) in pairs.iter().enumerate() {
            assert!(
                near_equal4(expected.0[0], measured.0[0]),
                "{adapter:?}: rotation of transform {index}"
            );
            let expected_points = adapter.mul_point3_x4(points, expected);
            let measured_points = adapter.mul_point3_x4(points, measured);
            for axis in 0..3 {
                assert!(
                    near_equal4(expected_points[axis], measured_points[axis]),
                    "{adapter:?}: points of transform {index}, axis {axis}"
                );
            }
        }
    }

    #[test]
    fn mesh_rotation_cache() {
        let supports = |adapter: Adapter| {
            Policy::<DYNAMIC, DYNAMIC>::new(
                Selection {
                    adapter,
                    metric: Metric::Shell,
                },
                true,
            )
            .supports_mesh_rotation_cache()
        };
        assert!(supports(Adapter::Vq), "vq");
        assert!(supports(Adapter::Vqs), "vqs");
        assert!(!supports(Adapter::Vqv), "vqv");
        assert!(!supports(Adapter::Vqm), "vqm");

        // VQ transforms do not have a scale
        test_mesh_rotation_cache(Adapter::Vq, &make_chain_values(false));

        // VQS transforms, with and without a scale
        test_mesh_rotation_cache(Adapter::Vqs, &make_chain_values(false));
        test_mesh_rotation_cache(Adapter::Vqs, &make_chain_values(true));
    }
}
