// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Scalar track decompression: port of `acl/decompression/impl/decompression.scalar.h`.
#![expect(
    clippy::float_cmp,
    reason = "bit-exact port: these comparisons are exact in the C++ library, a tolerance would change the output"
)]
#![expect(
    clippy::cast_ptr_alignment,
    reason = "every cast pointer is read with read_unaligned, _mm_loadu_* or _mm_loadl_epi64, which accept any alignment"
)]
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "hot path: bounds-checked access costs measurable speed against the C++ library; indices come from the clip layout"
)]

use super::settings::DecompressionSettings;
use super::track_writer::TrackWriter;
use acl_core::compressed_tracks::CompressedTracks;
use acl_core::interpolation::{
    apply_rounding_policy, find_constant_interpolation_alpha,
    find_linear_interpolation_samples_with_sample_rate,
};
use acl_core::math::Vector4f;
use acl_core::math::packing::{
    unpack_scalarf_32_unsafe, unpack_scalarf_uxx_unsafe, unpack_vector2_64_unsafe,
    unpack_vector2_uxx_unsafe, unpack_vector3_96_unsafe, unpack_vector3_uxx_unsafe,
    unpack_vector4_128_unsafe, unpack_vector4_uxx_unsafe,
};
use acl_core::types::{
    CompressedTracksVersion, SampleLoopingPolicy, SampleRoundingPolicy, TrackType,
};

/// Byte offset of the `scalar_tracks_header` from the start of the buffer.
const SCALAR_HEADER_OFFSET: usize = 32;

/// Byte offsets of the `scalar_tracks_header` fields from the start of that header.
mod scalar_header {
    /// The number of bits used for a whole frame of data.
    /// The sum of one sample per track with all bit rates taken into account.
    pub const NUM_BITS_PER_FRAME: usize = 0;
    /// One byte per track, packed like this (listed from the least significant bit):
    ///
    /// - Bits [0, 5): bit rate
    /// - Bits [5, 7): sample interpolation mode, see
    ///   [`INTERPOLATION_MODE_MIXED`](super::INTERPOLATION_MODE_MIXED)
    /// - Bit 7: unused
    ///
    /// This offset and the ones below are relative to the start of this header.
    pub const METADATA_PER_TRACK: usize = 4;
    pub const TRACK_CONSTANT_VALUES: usize = 8;
    pub const TRACK_RANGE_VALUES: usize = 12;
    pub const TRACK_ANIMATED_VALUES: usize = 16;
}

/// `k_bit_rate_num_bits_v0`: used by ACL 2.0.
const BIT_RATE_NUM_BITS_V0: [u8; 19] = [
    0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 32,
];
/// `k_bit_rate_num_bits`: used by ACL 2.1 and later.
const BIT_RATE_NUM_BITS: [u8; 25] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 32,
];

/// `k_num_sample_interpolator_bits`: the number of bits that the animated data uses for the
/// interpolator of a sample.
const NUM_SAMPLE_INTERPOLATOR_BITS: u32 = 1;

/// `sample_interpolation_mode_t`: 0 is linear, 1 is mixed (per sample), 2 is constant.
///
/// With the mixed mode, the samples use different interpolators and the animated data stores the
/// interpolator of each sample. The other modes do not store them.
const INTERPOLATION_MODE_MIXED: u8 = 1;
const INTERPOLATION_MODE_CONSTANT: u8 = 2;

/// `sample_interpolator_t`: 0 is constant, 1 is linear.
///
/// Constant interpolation means that if we sample between value X and X+1, X is returned within
/// that interval.
const INTERPOLATOR_CONSTANT: u32 = 0;
const INTERPOLATOR_LINEAR: u32 = 1;

/// `persistent_scalar_decompression_context_v0`: `tracks` first (null when not initialized), one
/// cache line.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct ScalarContext {
    /// Only member used to detect if we are initialized, must be first.
    pub tracks: *const u8,
    /// The sample time is clamped to it. It depends on the looping policy.
    pub duration: f32,
    pub interpolation_alpha: f32,
    /// The interpolation alpha of the samples that use constant interpolation: 0.0 or 1.0. Only set
    /// when the tracks have extended samples.
    pub constant_interpolation_alpha: f32,
    /// The last sample time seeked to, negative when we did not seek yet.
    pub sample_time: f32,
    /// Offsets in bits of the two samples relative to the animated values.
    pub key_frame_bit_offsets: [u32; 2],
    pub looping_policy: SampleLoopingPolicy,
    pub rounding_policy: SampleRoundingPolicy,
}

impl Default for ScalarContext {
    fn default() -> Self {
        Self {
            tracks: core::ptr::null(),
            duration: 0.0,
            interpolation_alpha: 0.0,
            constant_interpolation_alpha: 0.0,
            sample_time: 0.0,
            key_frame_bit_offsets: [0; 2],
            looping_policy: SampleLoopingPolicy::Clamp,
            rounding_policy: SampleRoundingPolicy::None,
        }
    }
}

impl ScalarContext {
    #[inline(always)]
    pub const fn is_initialized(&self) -> bool {
        !self.tracks.is_null()
    }

    #[inline(always)]
    const fn read_u32(&self, offset: usize) -> u32 {
        // SAFETY: the context was initialized with a valid buffer, which holds its headers.
        unsafe { self.tracks.add(offset).cast::<u32>().read_unaligned() }
    }

    #[inline(always)]
    const fn num_tracks(&self) -> u32 {
        self.read_u32(super::context::tracks_header::NUM_TRACKS)
    }

    #[inline(always)]
    const fn num_samples(&self) -> u32 {
        self.read_u32(super::context::tracks_header::NUM_SAMPLES)
    }

    #[inline(always)]
    const fn sample_rate(&self) -> f32 {
        f32::from_bits(self.read_u32(super::context::tracks_header::SAMPLE_RATE))
    }

    #[inline(always)]
    const fn track_type(&self) -> u8 {
        // SAFETY: see `read_u32`.
        unsafe { *self.tracks.add(super::context::tracks_header::TRACK_TYPE) }
    }

    #[inline(always)]
    const fn has_extended_samples(&self) -> bool {
        // `tracks_header::get_has_extended_samples`
        self.read_u32(super::context::tracks_header::MISC_PACKED) & (1 << 29) != 0
    }

    #[inline(always)]
    const fn version(&self) -> CompressedTracksVersion {
        // SAFETY: see `read_u32`; the version is at offset 12 (`raw_buffer_header` then `tracks_header::version`).
        CompressedTracksVersion(unsafe { self.tracks.add(12).cast::<u16>().read_unaligned() })
    }

    #[inline(always)]
    const fn scalar_header_u32(&self, offset: usize) -> u32 {
        self.read_u32(SCALAR_HEADER_OFFSET + offset)
    }

    /// A pointer into the buffer from an offset relative to the scalar header.
    #[inline(always)]
    const fn scalar_header_ptr(&self, offset_field: usize) -> *const u8 {
        self.tracks
            .wrapping_add(SCALAR_HEADER_OFFSET + self.scalar_header_u32(offset_field) as usize)
    }

    #[inline(always)]
    fn bit_rate_table(&self) -> &'static [u8] {
        if self.version() == CompressedTracksVersion::V02_00_00 {
            &BIT_RATE_NUM_BITS_V0
        } else {
            &BIT_RATE_NUM_BITS
        }
    }
}

/// `initialize_v0`. Returns false when the settings do not support the clip.
pub fn initialize<S: DecompressionSettings>(
    context: &mut ScalarContext,
    tracks: &CompressedTracks<'_>,
) -> bool {
    if !S::are_extended_samples_supported() && tracks.has_extended_samples() {
        return false;
    }

    context.tracks = tracks.as_bytes().as_ptr();
    context.sample_time = -1.0;

    if S::is_wrapping_supported() {
        context.duration = tracks.finite_duration(SampleLoopingPolicy::AsCompressed);
        context.looping_policy = tracks.looping_policy();
    } else {
        context.duration = tracks.finite_duration(SampleLoopingPolicy::Clamp);
        context.looping_policy = SampleLoopingPolicy::Clamp;
    }

    true
}

/// `set_looping_policy_v0`
pub fn set_looping_policy<S: DecompressionSettings>(
    context: &mut ScalarContext,
    tracks: &CompressedTracks<'_>,
    mut policy: SampleLoopingPolicy,
) {
    if !S::is_wrapping_supported() {
        return; // Only clamping is supported
    }

    if policy == SampleLoopingPolicy::AsCompressed {
        policy = tracks.looping_policy();
    }

    if context.looping_policy != policy {
        // Policy changed
        context.duration = tracks.finite_duration(policy);
        context.looping_policy = policy;
    }
}

/// `seek_v0`
#[inline(always)]
pub fn seek<S: DecompressionSettings>(
    context: &mut ScalarContext,
    mut sample_time: f32,
    rounding_policy: SampleRoundingPolicy,
) {
    let num_samples = context.num_samples();
    if num_samples == 0 {
        return; // Empty track list
    }

    // Clamp for safety, the caller should normally handle this but in practice, it often isn't the case
    if S::clamp_sample_time() {
        sample_time = super::context::scalar_clamp(sample_time, 0.0, context.duration);
    }

    if context.sample_time == sample_time && context.rounding_policy == rounding_policy {
        return;
    }

    context.sample_time = sample_time;

    // If the wrap looping policy isn't supported, use our statically known value
    let looping_policy = if S::is_wrapping_supported() {
        context.looping_policy
    } else {
        SampleLoopingPolicy::Clamp
    };

    let sample_rate = context.sample_rate();
    let samples = find_linear_interpolation_samples_with_sample_rate(
        num_samples,
        sample_rate,
        sample_time,
        rounding_policy,
        looping_policy,
    );
    context.interpolation_alpha = samples.interpolation_alpha;

    if S::are_extended_samples_supported() && context.has_extended_samples() {
        context.constant_interpolation_alpha = find_constant_interpolation_alpha(
            sample_time,
            sample_rate,
            samples.sample_index0,
            samples.interpolation_alpha,
            rounding_policy,
        );
    }

    context.rounding_policy = rounding_policy;

    let num_bits_per_frame = context.scalar_header_u32(scalar_header::NUM_BITS_PER_FRAME);
    context.key_frame_bit_offsets[0] = samples.sample_index0.wrapping_mul(num_bits_per_frame);
    context.key_frame_bit_offsets[1] = samples.sample_index1.wrapping_mul(num_bits_per_frame);
}

/// `unpack_sample_interpolator`: returns [`INTERPOLATOR_CONSTANT`] or [`INTERPOLATOR_LINEAR`].
///
/// # Safety
/// `packed_data` must be valid for reads of 4 bytes past `bit_offset / 8`.
#[inline(always)]
const unsafe fn unpack_sample_interpolator(packed_data: *const u8, bit_offset: u32) -> u32 {
    let byte_offset = (bit_offset / 8) as usize;
    // SAFETY: the caller guarantees 4 readable bytes.
    let packed_u32 = u32::from_be_bytes(unsafe {
        packed_data
            .add(byte_offset)
            .cast::<[u8; 4]>()
            .read_unaligned()
    });
    let interpolator_mask = (1 << NUM_SAMPLE_INTERPOLATOR_BITS) - 1;
    let bit_shift = 32 - NUM_SAMPLE_INTERPOLATOR_BITS;
    (packed_u32 >> (bit_shift - (bit_offset % 8))) & interpolator_mask
}

/// `rtm::scalar_lerp`: `end * alpha + (start - start * alpha)`, the multiply-add fused on NEON.
#[inline(always)]
fn scalar_lerp(start: f32, end: f32, alpha: f32) -> f32 {
    acl_core::math::scalar::lerp(start, end, alpha)
}

/// A scalar sample type: the unpack functions and the writer call of one track type.
trait ScalarSample: Copy {
    const NUM_COMPONENTS: u32;

    /// # Safety
    /// The pointer must hold the constant value.
    unsafe fn load(values: *const f32) -> Self;
    /// # Safety
    /// The animated data must hold the sample.
    unsafe fn unpack_raw(animated_values: *const u8, bit_offset: u32) -> Self;
    /// # Safety
    /// The animated data must hold the sample.
    unsafe fn unpack_uxx(num_bits: u32, animated_values: *const u8, bit_offset: u32) -> Self;
    /// `value * range_extent + range_min`, the range values at `range` and `range + extent_offset`.
    ///
    /// # Safety
    /// The pointer must hold the range values.
    unsafe fn remap(self, range: *const f32, extent_offset: usize) -> Self;
    fn lerp(start: Self, end: Self, alpha: f32) -> Self;
    fn skip<W: TrackWriter>(writer: &W, track_index: u32) -> bool;
    fn write<W: TrackWriter>(self, writer: &mut W, track_index: u32);
}

impl ScalarSample for f32 {
    const NUM_COMPONENTS: u32 = 1;

    #[inline(always)]
    unsafe fn load(values: *const f32) -> Self {
        // SAFETY: the caller guarantees the read is in bounds.
        unsafe { values.read_unaligned() }
    }

    #[inline(always)]
    unsafe fn unpack_raw(animated_values: *const u8, bit_offset: u32) -> Self {
        // SAFETY: the caller guarantees the read is in bounds.
        unsafe { unpack_scalarf_32_unsafe(animated_values, bit_offset) }
    }

    #[inline(always)]
    unsafe fn unpack_uxx(num_bits: u32, animated_values: *const u8, bit_offset: u32) -> Self {
        // SAFETY: the caller guarantees the read is in bounds.
        unsafe { unpack_scalarf_uxx_unsafe(num_bits, animated_values, bit_offset) }
    }

    #[inline(always)]
    unsafe fn remap(self, range: *const f32, extent_offset: usize) -> Self {
        // SAFETY: the caller guarantees the reads are in bounds.
        let (range_min, range_extent) = unsafe {
            (
                range.read_unaligned(),
                range.add(extent_offset).read_unaligned(),
            )
        };
        acl_core::math::scalar::mul_add(self, range_extent, range_min)
    }

    #[inline(always)]
    fn lerp(start: Self, end: Self, alpha: f32) -> Self {
        scalar_lerp(start, end, alpha)
    }

    #[inline(always)]
    fn skip<W: TrackWriter>(writer: &W, track_index: u32) -> bool {
        writer.skip_track_float1(track_index)
    }

    #[inline(always)]
    fn write<W: TrackWriter>(self, writer: &mut W, track_index: u32) {
        writer.write_float1(track_index, self);
    }
}

/// A `Vector4f` sample of `N` components (float2f, float3f, float4f and vector4f tracks).
#[derive(Clone, Copy)]
struct VectorSample<const N: u32, const IS_VECTOR4: bool>(Vector4f);

impl<const N: u32, const IS_VECTOR4: bool> ScalarSample for VectorSample<N, IS_VECTOR4> {
    const NUM_COMPONENTS: u32 = N;

    #[inline(always)]
    unsafe fn load(values: *const f32) -> Self {
        // SAFETY: the caller guarantees the read is in bounds; `rtm::vector_load` reads 16 bytes,
        // the constant values are followed by more data.
        Self(unsafe { Vector4f::load(values.cast::<u8>()) })
    }

    #[inline(always)]
    unsafe fn unpack_raw(animated_values: *const u8, bit_offset: u32) -> Self {
        // SAFETY: the caller guarantees the read is in bounds.
        Self(unsafe {
            match N {
                2 => unpack_vector2_64_unsafe(animated_values, bit_offset),
                3 => unpack_vector3_96_unsafe(animated_values, bit_offset),
                _ => unpack_vector4_128_unsafe(animated_values, bit_offset),
            }
        })
    }

    #[inline(always)]
    unsafe fn unpack_uxx(num_bits: u32, animated_values: *const u8, bit_offset: u32) -> Self {
        // SAFETY: the caller guarantees the read is in bounds.
        Self(unsafe {
            match N {
                2 => unpack_vector2_uxx_unsafe(num_bits, animated_values, bit_offset),
                3 => unpack_vector3_uxx_unsafe(num_bits, animated_values, bit_offset),
                _ => unpack_vector4_uxx_unsafe(num_bits, animated_values, bit_offset),
            }
        })
    }

    #[inline(always)]
    unsafe fn remap(self, range: *const f32, extent_offset: usize) -> Self {
        // SAFETY: the caller guarantees the reads are in bounds.
        let (range_min, range_extent) = unsafe {
            (
                Vector4f::load(range.cast::<u8>()),
                Vector4f::load(range.add(extent_offset).cast::<u8>()),
            )
        };
        Self(self.0.mul_add(range_extent, range_min))
    }

    #[inline(always)]
    fn lerp(start: Self, end: Self, alpha: f32) -> Self {
        Self(Vector4f::lerp(start.0, end.0, alpha))
    }

    #[inline(always)]
    fn skip<W: TrackWriter>(writer: &W, track_index: u32) -> bool {
        match (N, IS_VECTOR4) {
            (2, _) => writer.skip_track_float2(track_index),
            (3, _) => writer.skip_track_float3(track_index),
            (_, false) => writer.skip_track_float4(track_index),
            (_, true) => writer.skip_track_vector4(track_index),
        }
    }

    #[inline(always)]
    fn write<W: TrackWriter>(self, writer: &mut W, track_index: u32) {
        match (N, IS_VECTOR4) {
            (2, _) => writer.write_float2(track_index, self.0),
            (3, _) => writer.write_float3(track_index, self.0),
            (_, false) => writer.write_float4(track_index, self.0),
            (_, true) => writer.write_vector4(track_index, self.0),
        }
    }
}

/// `decompress_tracks_v0`
#[inline(always)]
pub fn decompress_tracks<S: DecompressionSettings, W: TrackWriter>(
    context: &ScalarContext,
    writer: &mut W,
) {
    if context.num_tracks() == 0 {
        return; // Empty track list
    }

    if context.sample_time < 0.0 {
        return; // Invalid sample time, we didn't seek yet
    }

    let track_type = context.track_type();
    if track_type == TrackType::Float1f as u8 && S::is_track_type_supported(TrackType::Float1f) {
        decompress_tracks_typed::<S, W, f32>(context, writer);
    } else if track_type == TrackType::Float2f as u8
        && S::is_track_type_supported(TrackType::Float2f)
    {
        decompress_tracks_typed::<S, W, VectorSample<2, false>>(context, writer);
    } else if track_type == TrackType::Float3f as u8
        && S::is_track_type_supported(TrackType::Float3f)
    {
        decompress_tracks_typed::<S, W, VectorSample<3, false>>(context, writer);
    } else if track_type == TrackType::Float4f as u8
        && S::is_track_type_supported(TrackType::Float4f)
    {
        decompress_tracks_typed::<S, W, VectorSample<4, false>>(context, writer);
    } else if track_type == TrackType::Vector4f as u8
        && S::is_track_type_supported(TrackType::Vector4f)
    {
        decompress_tracks_typed::<S, W, VectorSample<4, true>>(context, writer);
    }
}

/// The interpolation alphas of each rounding policy, for per-track rounding.
struct AlphasPerPolicy {
    interpolation: [f32; 5],
    constant: [f32; 5],
}

impl AlphasPerPolicy {
    #[inline(always)]
    fn new<S: DecompressionSettings>(context: &ScalarContext) -> Self {
        let mut interpolation = [0.0; 5];
        let mut constant = [0.0; 5];
        if S::is_per_track_rounding_supported() {
            let alpha = context.interpolation_alpha;
            let no_rounding_alpha = apply_rounding_policy(alpha, SampleRoundingPolicy::None);
            let floor_alpha = apply_rounding_policy(alpha, SampleRoundingPolicy::Floor);
            let ceil_alpha = apply_rounding_policy(alpha, SampleRoundingPolicy::Ceil);
            let nearest_alpha = apply_rounding_policy(alpha, SampleRoundingPolicy::Nearest);
            // The writer must not return `PerTrack` (the last entry), but in case it does, we
            // interpolate
            interpolation = [
                no_rounding_alpha,
                floor_alpha,
                ceil_alpha,
                nearest_alpha,
                no_rounding_alpha,
            ];

            if S::are_extended_samples_supported() {
                let constant_none_alpha = context.constant_interpolation_alpha;
                constant = [
                    constant_none_alpha,
                    floor_alpha,
                    ceil_alpha,
                    nearest_alpha,
                    constant_none_alpha,
                ];
            }
        }
        Self {
            interpolation,
            constant,
        }
    }
}

#[inline(always)]
fn decompress_tracks_typed<S: DecompressionSettings, W: TrackWriter, T: ScalarSample>(
    context: &ScalarContext,
    writer: &mut W,
) {
    let num_tracks = context.num_tracks();
    let interpolation_alpha = context.interpolation_alpha;
    let constant_interpolation_alpha = context.constant_interpolation_alpha;
    let rounding_policy = context.rounding_policy;
    let alphas_per_policy = AlphasPerPolicy::new::<S>(context);

    let per_track_metadata = context.scalar_header_ptr(scalar_header::METADATA_PER_TRACK);
    let mut constant_values = context
        .scalar_header_ptr(scalar_header::TRACK_CONSTANT_VALUES)
        .cast::<f32>();
    let mut range_values = context
        .scalar_header_ptr(scalar_header::TRACK_RANGE_VALUES)
        .cast::<f32>();
    let animated_values = context.scalar_header_ptr(scalar_header::TRACK_ANIMATED_VALUES);

    // TODO: We always consume as many bits from both keyframes since every sample has the same size
    // when we don't use segments. We could compute the bit offset between both and only increment
    // the base offset within the loop
    let mut track_bit_offset0 = context.key_frame_bit_offsets[0];
    let mut track_bit_offset1 = context.key_frame_bit_offsets[1];

    let num_bits_at_bit_rate = context.bit_rate_table();
    let num_components = T::NUM_COMPONENTS as usize;

    for track_index in 0..num_tracks {
        // SAFETY: the metadata holds one byte per track.
        let metadata = unsafe { *per_track_metadata.add(track_index as usize) };
        let bit_rate = metadata & 31;
        let interpolation_mode = if S::are_extended_samples_supported() {
            (metadata >> 5) & 3
        } else {
            0
        };
        let has_sample_interpolators = interpolation_mode == INTERPOLATION_MODE_MIXED;
        let track_interpolator = if interpolation_mode == INTERPOLATION_MODE_CONSTANT {
            INTERPOLATOR_CONSTANT
        } else {
            INTERPOLATOR_LINEAR
        };
        let num_bits_per_component = u32::from(
            num_bits_at_bit_rate
                .get(usize::from(bit_rate))
                .copied()
                .unwrap_or(0),
        );

        let mut alpha = interpolation_alpha;
        let mut constant_alpha = constant_interpolation_alpha;
        if S::is_per_track_rounding_supported() {
            let policy = writer.rounding_policy(rounding_policy, track_index) as usize;
            alpha = alphas_per_policy.interpolation[policy];
            if S::are_extended_samples_supported() {
                constant_alpha = alphas_per_policy.constant[policy];
            }
        }

        // SAFETY: the constant, range and animated data hold the samples of every track.
        let value = unsafe {
            if num_bits_per_component == 0 {
                // Constant bit rate
                let value = T::load(constant_values);
                constant_values = constant_values.add(num_components);
                value
            } else {
                // By default, each sample of the track uses the same interpolator
                let mut interpolator = track_interpolator;
                if has_sample_interpolators {
                    // Our first sample always dictates how we interpolate across to the next sample
                    interpolator = unpack_sample_interpolator(animated_values, track_bit_offset0);
                    track_bit_offset0 += NUM_SAMPLE_INTERPOLATOR_BITS;
                    track_bit_offset1 += NUM_SAMPLE_INTERPOLATOR_BITS;
                }

                let value0;
                let value1;
                if num_bits_per_component == 32 {
                    // Raw bit rate
                    value0 = T::unpack_raw(animated_values, track_bit_offset0);
                    value1 = T::unpack_raw(animated_values, track_bit_offset1);
                } else {
                    value0 =
                        T::unpack_uxx(num_bits_per_component, animated_values, track_bit_offset0)
                            .remap(range_values, num_components);
                    value1 =
                        T::unpack_uxx(num_bits_per_component, animated_values, track_bit_offset1)
                            .remap(range_values, num_components);
                    range_values = range_values.add(num_components * 2);
                }

                let value = T::lerp(
                    value0,
                    value1,
                    if interpolator == INTERPOLATOR_CONSTANT {
                        constant_alpha
                    } else {
                        alpha
                    },
                );

                let num_sample_bits = num_bits_per_component * T::NUM_COMPONENTS;
                track_bit_offset0 += num_sample_bits;
                track_bit_offset1 += num_sample_bits;
                value
            }
        };

        if !T::skip(writer, track_index) {
            value.write(writer, track_index);
        }
    }
}

/// `decompress_track_v0`
#[inline(always)]
pub fn decompress_track<S: DecompressionSettings, W: TrackWriter>(
    context: &ScalarContext,
    track_index: u32,
    writer: &mut W,
) {
    let num_tracks = context.num_tracks();
    if num_tracks == 0 {
        return; // Empty track list
    }

    if context.sample_time < 0.0 {
        return; // Invalid sample time, we didn't seek yet
    }

    if track_index >= num_tracks {
        return; // Invalid track index
    }

    let track_type = context.track_type();
    if track_type == TrackType::Float1f as u8 && S::is_track_type_supported(TrackType::Float1f) {
        decompress_track_typed::<S, W, f32>(context, track_index, writer);
    } else if track_type == TrackType::Float2f as u8
        && S::is_track_type_supported(TrackType::Float2f)
    {
        decompress_track_typed::<S, W, VectorSample<2, false>>(context, track_index, writer);
    } else if track_type == TrackType::Float3f as u8
        && S::is_track_type_supported(TrackType::Float3f)
    {
        decompress_track_typed::<S, W, VectorSample<3, false>>(context, track_index, writer);
    } else if track_type == TrackType::Float4f as u8
        && S::is_track_type_supported(TrackType::Float4f)
    {
        decompress_track_typed::<S, W, VectorSample<4, false>>(context, track_index, writer);
    } else if track_type == TrackType::Vector4f as u8
        && S::is_track_type_supported(TrackType::Vector4f)
    {
        decompress_track_typed::<S, W, VectorSample<4, true>>(context, track_index, writer);
    }
}

#[inline(always)]
fn decompress_track_typed<S: DecompressionSettings, W: TrackWriter, T: ScalarSample>(
    context: &ScalarContext,
    track_index: u32,
    writer: &mut W,
) {
    let mut interpolation_alpha = context.interpolation_alpha;
    let mut constant_interpolation_alpha = context.constant_interpolation_alpha;
    if S::is_per_track_rounding_supported() {
        let policy = writer.rounding_policy(context.rounding_policy, track_index);
        let alpha = apply_rounding_policy(context.interpolation_alpha, policy);
        interpolation_alpha = alpha;
        if S::are_extended_samples_supported() {
            let use_constant_none =
                policy == SampleRoundingPolicy::None || policy == SampleRoundingPolicy::PerTrack;
            // Floor, ceil and nearest already give an alpha of 0.0 or 1.0, else use the one of
            // constant interpolation
            constant_interpolation_alpha = if use_constant_none {
                context.constant_interpolation_alpha
            } else {
                alpha
            };
        }
    }

    let num_bits_at_bit_rate = context.bit_rate_table();
    let num_components = T::NUM_COMPONENTS as usize;

    let mut constant_values = context
        .scalar_header_ptr(scalar_header::TRACK_CONSTANT_VALUES)
        .cast::<f32>();
    let mut range_values = context
        .scalar_header_ptr(scalar_header::TRACK_RANGE_VALUES)
        .cast::<f32>();
    let per_track_metadata = context.scalar_header_ptr(scalar_header::METADATA_PER_TRACK);
    let num_bits_of = |metadata: u8| {
        u32::from(
            num_bits_at_bit_rate
                .get(usize::from(metadata & 31))
                .copied()
                .unwrap_or(0),
        )
    };

    // Skip the constant, range and animated data of the tracks before ours
    let mut track_bit_offset = 0;
    for scan_track_index in 0..track_index {
        // SAFETY: the metadata holds one byte per track.
        let metadata = unsafe { *per_track_metadata.add(scan_track_index as usize) };
        let has_sample_interpolators = S::are_extended_samples_supported()
            && ((metadata >> 5) & 3) == INTERPOLATION_MODE_MIXED;
        let num_bits_per_component = num_bits_of(metadata);
        track_bit_offset += num_bits_per_component * T::NUM_COMPONENTS;
        if has_sample_interpolators && num_bits_per_component != 0 {
            track_bit_offset += NUM_SAMPLE_INTERPOLATOR_BITS;
        }

        if num_bits_per_component == 0 {
            // Constant bit rate
            constant_values = constant_values.wrapping_add(num_components);
        } else if num_bits_per_component < 32 {
            // Not raw bit rate
            range_values = range_values.wrapping_add(num_components * 2);
        }
    }

    // SAFETY: the metadata holds one byte per track.
    let metadata = unsafe { *per_track_metadata.add(track_index as usize) };
    let interpolation_mode = if S::are_extended_samples_supported() {
        (metadata >> 5) & 3
    } else {
        0
    };
    let has_sample_interpolators = interpolation_mode == INTERPOLATION_MODE_MIXED;
    let track_interpolator = if interpolation_mode == INTERPOLATION_MODE_CONSTANT {
        INTERPOLATOR_CONSTANT
    } else {
        INTERPOLATOR_LINEAR
    };
    let num_bits_per_component = num_bits_of(metadata);

    let animated_values = context.scalar_header_ptr(scalar_header::TRACK_ANIMATED_VALUES);
    let [key_frame_bit_offset0, key_frame_bit_offset1] = context.key_frame_bit_offsets;

    // SAFETY: the constant, range and animated data hold the samples of every track.
    let value = unsafe {
        if num_bits_per_component == 0 {
            // Constant bit rate
            T::load(constant_values)
        } else {
            // By default, each sample of the track uses the same interpolator
            let mut interpolator = track_interpolator;
            if has_sample_interpolators {
                // Our first sample always dictates how we interpolate across to the next sample
                interpolator = unpack_sample_interpolator(
                    animated_values,
                    key_frame_bit_offset0 + track_bit_offset,
                );
                track_bit_offset += NUM_SAMPLE_INTERPOLATOR_BITS;
            }

            let (value0, value1) = if num_bits_per_component == 32 {
                // Raw bit rate
                (
                    T::unpack_raw(animated_values, key_frame_bit_offset0 + track_bit_offset),
                    T::unpack_raw(animated_values, key_frame_bit_offset1 + track_bit_offset),
                )
            } else {
                (
                    T::unpack_uxx(
                        num_bits_per_component,
                        animated_values,
                        key_frame_bit_offset0 + track_bit_offset,
                    )
                    .remap(range_values, num_components),
                    T::unpack_uxx(
                        num_bits_per_component,
                        animated_values,
                        key_frame_bit_offset1 + track_bit_offset,
                    )
                    .remap(range_values, num_components),
                )
            };

            T::lerp(
                value0,
                value1,
                if interpolator == INTERPOLATOR_CONSTANT {
                    constant_interpolation_alpha
                } else {
                    interpolation_alpha
                },
            )
        }
    };

    value.write(writer, track_index);
}

/// `get_compressed_sample_interpolator`: the interpolator of a sample of compressed scalar tracks,
/// `false` for constant and `true` for linear. The track index is the output index of the track.
pub fn compressed_sample_is_linear(
    tracks: &CompressedTracks<'_>,
    track_index: u32,
    sample_index: u32,
) -> bool {
    let bytes = tracks.bytes();
    let header = |offset: usize| {
        bytes
            .get(SCALAR_HEADER_OFFSET + offset..SCALAR_HEADER_OFFSET + offset + 4)
            .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let metadata_offset = SCALAR_HEADER_OFFSET + header(scalar_header::METADATA_PER_TRACK) as usize;
    let metadata = |index: u32| {
        bytes
            .get(metadata_offset + index as usize)
            .copied()
            .unwrap_or(0)
    };
    let mode = |packed: u8| (packed >> 5) & 3;

    match mode(metadata(track_index)) {
        INTERPOLATION_MODE_CONSTANT => return false,
        INTERPOLATION_MODE_MIXED => {}
        _ => return true,
    }

    // Each sample stores its interpolator before its value, find where the track starts in the frame
    let bit_rates: &[u8] = if tracks.version() == CompressedTracksVersion::V02_00_00 {
        &BIT_RATE_NUM_BITS_V0
    } else {
        &BIT_RATE_NUM_BITS
    };
    let num_components = tracks.track_type().num_scalar_components();
    let mut track_bit_offset = 0;
    for scan_track_index in 0..track_index {
        let packed = metadata(scan_track_index);
        let num_bits = u32::from(
            bit_rates
                .get(usize::from(packed & 31))
                .copied()
                .unwrap_or(0),
        );
        track_bit_offset += num_bits * num_components;
        if mode(packed) == INTERPOLATION_MODE_MIXED && num_bits != 0 {
            track_bit_offset += NUM_SAMPLE_INTERPOLATOR_BITS;
        }
    }
    let bit_offset = sample_index * header(scalar_header::NUM_BITS_PER_FRAME) + track_bit_offset;
    let animated_offset =
        SCALAR_HEADER_OFFSET + header(scalar_header::TRACK_ANIMATED_VALUES) as usize;
    let byte_offset = animated_offset + (bit_offset / 8) as usize;
    let mut packed = [0_u8; 4];
    for (i, b) in packed.iter_mut().enumerate() {
        *b = bytes.get(byte_offset + i).copied().unwrap_or(0);
    }
    let packed_u32 = u32::from_be_bytes(packed);
    let bit_shift = 32 - NUM_SAMPLE_INTERPOLATOR_BITS;
    let interpolator =
        (packed_u32 >> (bit_shift - (bit_offset % 8))) & ((1 << NUM_SAMPLE_INTERPOLATOR_BITS) - 1);
    interpolator == INTERPOLATOR_LINEAR
}
