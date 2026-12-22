// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `acl/core/track_writer.h`: decompression writes each sub-track through a writer.
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]

use acl_core::math::{Quatf, Vector4f};
use acl_core::types::SampleRoundingPolicy;
use alloc::{vec, vec::Vec};

/// `default_sub_track_mode`: how default sub-tracks are written.
///
/// Sub-tracks can be skipped and not written (assumes that the caller knows what they are doing,
/// probably pre-fills the output buffer), they can be constant (e.g. identity) or they can vary per
/// sub-track (e.g. bind pose).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DefaultSubTrackMode {
    /// Default sub-tracks are not written (e.g. caller pre-fills the output buffer).
    Skipped,
    /// Default sub-tracks use the writer's constant default value (e.g. identity).
    Constant,
    /// Default sub-tracks use the writer's default value per track (e.g. bind pose).
    Variable,
    /// Default scales come from the compressed clip (1.0 or 0.0).
    ///
    /// Scale sub-tracks have the pre ACL 2.1 behavior and will be constant and default to 1.0 for
    /// additive0 and 0.0 for additive1.
    /// This is only for backwards compatibility. To handle additive scale properly, use the correct
    /// mode and ensure the [`TrackWriter`] returns the correct value. You can query what scale
    /// value to use with `CompressedTracks::default_scale`.
    ///
    /// Used for scale sub-tracks only: rotations and translations get the identity with it.
    Legacy,
}

/// `acl::track_writer`: receives the decompressed samples of transform tracks.
///
/// We use a trait like this to allow an arbitrary format on the end user side. Since our decode
/// functions are generic over the type implemented by the user, the callbacks can trivially be
/// inlined and customized.
///
/// Every function has the default of the C++ base class; implement the `write_*` functions you
/// need. Like the C++ functions, the defaults are inlined and constant, thus skipped work compiles
/// away.
pub trait TrackWriter {
    /// If default sub-tracks aren't skipped, a value must be written. Either they are constant for
    /// every sub-track (e.g. identity) or they vary per sub-track (e.g. bind pose).
    ///
    /// By default, default sub-tracks are constant and the identity.
    const DEFAULT_ROTATION_MODE: DefaultSubTrackMode = DefaultSubTrackMode::Constant;
    /// See [`TrackWriter::DEFAULT_ROTATION_MODE`].
    const DEFAULT_TRANSLATION_MODE: DefaultSubTrackMode = DefaultSubTrackMode::Constant;
    /// See [`TrackWriter::DEFAULT_ROTATION_MODE`]. By default, the value comes from the compressed
    /// clip.
    const DEFAULT_SCALE_MODE: DefaultSubTrackMode = DefaultSubTrackMode::Legacy;

    /// These allow host runtimes to control which track types they are interested in when they
    /// decompress every track.
    ///
    /// This information allows decompression to avoid unpacking values that are not needed.
    const SKIP_ALL_ROTATIONS: bool = false;
    /// See [`TrackWriter::SKIP_ALL_ROTATIONS`].
    const SKIP_ALL_TRANSLATIONS: bool = false;
    /// See [`TrackWriter::SKIP_ALL_ROTATIONS`].
    const SKIP_ALL_SCALES: bool = false;

    /// Whether [`TrackWriter::write_uniform_scale`] is implemented (the C++ writer has the
    /// `write_scale(uint32_t, scalarf)` overload).
    ///
    /// A `vqsf` clip has a uniform scale. When this is false, [`TrackWriter::write_scale`] receives
    /// the uniform scale in `[xyzw]`.
    const HAS_UNIFORM_SCALE_WRITER: bool = false;

    /// This allows the host runtime to control which rounding policy to use per track.
    ///
    /// To enable this, make sure that the [`DecompressionSettings`](crate::DecompressionSettings)
    /// support this feature and provide [`SampleRoundingPolicy::PerTrack`] when seeking.
    /// This function is called when the decompression settings enable the feature.
    /// If per track rounding isn't used, this function must return the seek policy provided as an
    /// argument (the one provided when seeking).
    /// If per track rounding is specified when seeking, this function must return a valid per track
    /// value.
    /// This function cannot return the [`SampleRoundingPolicy::PerTrack`] value.
    #[inline(always)]
    fn rounding_policy(
        &self,
        seek_policy: SampleRoundingPolicy,
        _track_index: u32,
    ) -> SampleRoundingPolicy {
        seek_policy
    }

    /// If default sub-tracks are constant, the `constant_default_*` functions return their value.
    #[inline(always)]
    fn constant_default_rotation(&self) -> Quatf {
        Quatf::identity()
    }

    #[inline(always)]
    fn constant_default_translation(&self) -> Vector4f {
        Vector4f::zero()
    }

    #[inline(always)]
    fn constant_default_scale(&self) -> Vector4f {
        Vector4f::splat(1.0)
    }

    /// If default sub-tracks are variable, the `variable_default_*` functions return their value.
    #[inline(always)]
    fn variable_default_rotation(&self, _track_index: u32) -> Quatf {
        Quatf::identity()
    }

    #[inline(always)]
    fn variable_default_translation(&self, _track_index: u32) -> Vector4f {
        Vector4f::zero()
    }

    #[inline(always)]
    fn variable_default_scale(&self, _track_index: u32) -> Vector4f {
        Vector4f::splat(1.0)
    }

    /// The `skip_track_*` functions allow host runtimes to control which tracks they are interested
    /// in when they decompress every track.
    ///
    /// This information allows decompression to avoid writing, and sometimes unpacking, values that
    /// are not needed.
    #[inline(always)]
    fn skip_track_rotation(&self, _track_index: u32) -> bool {
        false
    }

    #[inline(always)]
    fn skip_track_translation(&self, _track_index: u32) -> bool {
        false
    }

    #[inline(always)]
    fn skip_track_scale(&self, _track_index: u32) -> bool {
        false
    }

    /// Called by the decoder to write out a rotation value for a specified track index.
    #[inline(always)]
    fn write_rotation(&mut self, _track_index: u32, _rotation: Quatf) {}

    /// Called by the decoder to write out a translation value for a specified track index.
    #[inline(always)]
    fn write_translation(&mut self, _track_index: u32, _translation: Vector4f) {}

    /// Called by the decoder to write out a scale value for a specified track index.
    #[inline(always)]
    fn write_scale(&mut self, _track_index: u32, _scale: Vector4f) {}

    /// The uniform scale of a `vqsf` track. Only called when
    /// [`TrackWriter::HAS_UNIFORM_SCALE_WRITER`] is true.
    #[inline(always)]
    fn write_uniform_scale(&mut self, _track_index: u32, _scale: f32) {}

    // Scalar tracks

    /// See [`TrackWriter::skip_track_rotation`].
    #[inline(always)]
    fn skip_track_float1(&self, _track_index: u32) -> bool {
        false
    }

    #[inline(always)]
    fn skip_track_float2(&self, _track_index: u32) -> bool {
        false
    }

    #[inline(always)]
    fn skip_track_float3(&self, _track_index: u32) -> bool {
        false
    }

    #[inline(always)]
    fn skip_track_float4(&self, _track_index: u32) -> bool {
        false
    }

    #[inline(always)]
    fn skip_track_vector4(&self, _track_index: u32) -> bool {
        false
    }

    /// The `write_float*` functions and `write_vector4` are called by the decoder to write out a
    /// value for a specified track index.
    #[inline(always)]
    fn write_float1(&mut self, _track_index: u32, _value: f32) {}

    /// The x and y components of `value` hold the sample.
    #[inline(always)]
    fn write_float2(&mut self, _track_index: u32, _value: Vector4f) {}

    /// The x, y and z components of `value` hold the sample.
    #[inline(always)]
    fn write_float3(&mut self, _track_index: u32, _value: Vector4f) {}

    #[inline(always)]
    fn write_float4(&mut self, _track_index: u32, _value: Vector4f) {}

    #[inline(always)]
    fn write_vector4(&mut self, _track_index: u32, _value: Vector4f) {}
}

/// `acl_impl::write_scale`: writes a scale value.
///
/// When `is_uniform` is true, the value must be in `[xyz]` and we write the X component as a
/// uniform scale: with [`TrackWriter::write_uniform_scale`] when the writer has it, in `[xyzw]`
/// otherwise.
#[inline(always)]
#[doc(hidden)]
pub fn write_scale<W: TrackWriter>(
    writer: &mut W,
    track_index: u32,
    scale: Vector4f,
    is_uniform: bool,
) {
    if is_uniform {
        let uniform_scale = scale.x();
        if W::HAS_UNIFORM_SCALE_WRITER {
            writer.write_uniform_scale(track_index, uniform_scale);
        } else {
            writer.write_scale(track_index, Vector4f::splat(uniform_scale));
        }
    } else {
        writer.write_scale(track_index, scale);
    }
}

/// A writer that stores the pose in arrays, like the `acl::debug_track_writer` for `qvvf`.
#[derive(Clone, Debug, Default)]
pub struct PoseWriter {
    pub rotations: Vec<Quatf>,
    pub translations: Vec<Vector4f>,
    pub scales: Vec<Vector4f>,
}

impl PoseWriter {
    pub fn new(num_tracks: u32) -> Self {
        let num_tracks = num_tracks as usize;
        Self {
            rotations: vec![Quatf::identity(); num_tracks],
            translations: vec![Vector4f::zero(); num_tracks],
            scales: vec![Vector4f::splat(1.0); num_tracks],
        }
    }
}

impl TrackWriter for PoseWriter {
    #[inline(always)]
    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        if let Some(dst) = self.rotations.get_mut(track_index as usize) {
            *dst = rotation;
        }
    }

    #[inline(always)]
    fn write_translation(&mut self, track_index: u32, translation: Vector4f) {
        if let Some(dst) = self.translations.get_mut(track_index as usize) {
            *dst = translation;
        }
    }

    #[inline(always)]
    fn write_scale(&mut self, track_index: u32, scale: Vector4f) {
        if let Some(dst) = self.scales.get_mut(track_index as usize) {
            *dst = scale;
        }
    }
}
