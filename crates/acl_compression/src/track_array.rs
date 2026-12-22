// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! A list of raw tracks of the same type to compress together (`acl/compression/track_array.h`).

use super::settings::TransformSpace;
use super::track::{
    LoadVector, SampleInterpolator, Track, TrackInterpolator, TrackSamples, TransformSample,
};
use acl_core::interpolation::{
    apply_rounding_policy, find_constant_interpolation_alpha,
    find_linear_interpolation_samples_with_sample_rate,
};
use acl_core::math::quatf::{quat_lerp_stable, quat_normalize_stable};
use acl_core::math::{Quatf, Vector4f};
use acl_core::time_utils::{calculate_duration, calculate_finite_duration};
use acl_core::types::{INVALID_TRACK_INDEX, SampleLoopingPolicy, SampleRoundingPolicy, TrackType};
use acl_decompression::context::scalar_clamp;
use acl_decompression::track_writer::{TrackWriter, write_scale};
use alloc::{string::String, vec, vec::Vec};

/// An array of tracks (`acl::track_array`).
///
/// Although each track contained within is untyped, each track must have the same type. They must
/// all have the same sample rate and the same number of samples.
#[derive(Clone, Debug)]
pub struct TrackArray {
    tracks: Vec<Track>,
    looping_policy: SampleLoopingPolicy,
    transform_space: TransformSpace,
    playback_scale: f32,
    name: String,
}

impl Default for TrackArray {
    fn default() -> Self {
        Self {
            tracks: Vec::new(),
            looping_policy: SampleLoopingPolicy::Clamp,
            transform_space: TransformSpace::Local,
            playback_scale: 1.0,
            name: String::new(),
        }
    }
}

impl TrackArray {
    /// An array with the specified number of tracks. Tracks will be empty by default.
    pub fn new(num_tracks: u32) -> Self {
        Self {
            tracks: vec![Track::default(); num_tracks as usize],
            ..Self::default()
        }
    }

    pub fn from_tracks(tracks: Vec<Track>) -> Self {
        Self {
            tracks,
            ..Self::default()
        }
    }

    pub const fn num_tracks(&self) -> u32 {
        self.tracks.len() as u32
    }

    pub const fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    pub fn tracks_mut(&mut self) -> &mut [Track] {
        &mut self.tracks
    }

    pub fn track(&self, index: u32) -> &Track {
        self.tracks
            .get(index as usize)
            .expect("a track index within the track array")
    }

    pub fn track_mut(&mut self, index: u32) -> &mut Track {
        self.tracks
            .get_mut(index as usize)
            .expect("a track index within the track array")
    }

    /// Returns the number of samples per track in this array: the number of samples of the first
    /// track, or 0.
    ///
    /// This does not account for the repeating first sample when the wrap looping policy is used.
    /// See `SampleLoopingPolicy` for details.
    pub fn num_samples_per_track(&self) -> u32 {
        self.tracks.first().map_or(0, Track::num_samples)
    }

    /// The interpolator of the first track, or linear.
    pub fn track_interpolator(&self) -> TrackInterpolator {
        self.tracks
            .first()
            .map_or(TrackInterpolator::Linear, Track::interpolator)
    }

    /// The type of the first track, or `float1f`.
    pub fn track_type(&self) -> TrackType {
        self.tracks
            .first()
            .map_or(TrackType::Float1f, Track::track_type)
    }

    /// The sample rate of the first track, or 0.
    pub fn sample_rate(&self) -> f32 {
        self.tracks.first().map_or(0.0, Track::sample_rate)
    }

    fn num_samples_for_duration(&self) -> u32 {
        let mut num_samples = self.num_samples_per_track();
        // When we wrap, we artificially insert a repeating first sample at the end of non-empty
        // clips
        if self.looping_policy == SampleLoopingPolicy::Wrap && num_samples != 0 {
            num_samples += 1;
        }
        num_samples
    }

    /// `get_duration`: the duration of the tracks in this array.
    ///
    /// Note that the duration depends on the looping policy: with the wrap looping policy, the
    /// first sample repeats at the end. See `SampleLoopingPolicy` for details.
    pub fn duration(&self) -> f32 {
        if self.tracks.is_empty() {
            return 0.0;
        }
        calculate_duration(self.num_samples_for_duration(), self.sample_rate())
    }

    /// `get_finite_duration`: the finite duration of the tracks in this array.
    ///
    /// Note that the duration depends on the looping policy. See `SampleLoopingPolicy` for details.
    pub fn finite_duration(&self) -> f32 {
        if self.tracks.is_empty() {
            return 0.0;
        }
        calculate_finite_duration(self.num_samples_for_duration(), self.sample_rate())
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = name.into();
    }

    /// Returns the space of the transform tracks, see [`TransformSpace`].
    ///
    /// Compression uses it to measure the error in object space. Scalar tracks do not use it.
    ///
    /// Defaults to `Local`.
    pub const fn transform_space(&self) -> TransformSpace {
        self.transform_space
    }

    /// Sets the space of the transform tracks, see [`TransformSpace`]. Scalar tracks do not use it.
    pub const fn set_transform_space(&mut self, space: TransformSpace) {
        self.transform_space = space;
    }

    /// Returns the uniform scale that the runtime applies to the whole clip at playback. For
    /// example, a designer scales a character, or the game spawns it with a random scale.
    ///
    /// The error that the runtime shows is the object space error multiplied by this scale. Thus
    /// compression divides the precision of each transform track by this scale, and the error
    /// functions multiply the error of the transform tracks by this scale.
    ///
    /// The precision, the error, and the keyframe stripping threshold are in playback units. The
    /// shell distance stays in the units of the clip. Scalar tracks do not use it.
    ///
    /// Defaults to 1.0.
    pub const fn playback_scale(&self) -> f32 {
        self.playback_scale
    }

    /// Sets the uniform scale that the runtime applies to the whole clip at playback. It must be
    /// positive and finite. See [`Self::playback_scale`]. Scalar tracks do not use it.
    pub const fn set_playback_scale(&mut self, scale: f32) {
        self.playback_scale = scale;
    }

    pub const fn looping_policy(&self) -> SampleLoopingPolicy {
        self.looping_policy
    }

    /// `set_looping_policy`: raw tracks cannot use `AsCompressed`, which is ignored.
    ///
    /// Note that when wrap policy is used, an extra repeating first sample is artificially inserted
    /// at the end of the clip. This artificial sample maps to the first sample, it only lives once
    /// in memory. This allows us to interpolate from the last sample back to the first sample when
    /// looping and wrapping during playback. See `SampleLoopingPolicy` for details.
    pub fn set_looping_policy(&mut self, policy: SampleLoopingPolicy) {
        if policy != SampleLoopingPolicy::AsCompressed {
            self.looping_policy = policy;
        }
    }

    /// `track_array::is_valid`: returns whether a track array is valid or not. An array is valid
    /// if:
    /// - It is empty
    /// - All tracks have the same type
    /// - All tracks have the same number of samples
    /// - All tracks have the same sample rate
    /// - All tracks are valid
    /// - The output indices are unique and contiguous
    ///
    /// # Errors
    /// The reason the track list is not valid.
    pub fn is_valid(&self) -> Result<(), &'static str> {
        // The comparison is false with NaN
        if !(self.playback_scale.is_finite() && self.playback_scale > 0.0) {
            return Err("The playback scale must be positive and finite");
        }
        let track_type = self.track_type();
        let num_samples = self.num_samples_per_track();
        let sample_rate = self.sample_rate();
        let num_tracks = self.num_tracks();
        for track in &self.tracks {
            if track.track_type() != track_type {
                return Err("Tracks must all have the same type within an array");
            }
            if track.num_samples() != num_samples {
                return Err("Track array requires the same number of samples in every track");
            }
            #[expect(
                clippy::float_cmp,
                reason = "the sample rates must be equal, as in C++"
            )]
            if track.sample_rate() != sample_rate {
                return Err("Track array requires the same sample rate in every track");
            }
            track.is_valid()?;
            if let Some(desc) = track.transform_desc()
                && track_type.is_transform()
                && desc.parent_index != INVALID_TRACK_INDEX
                && desc.parent_index >= num_tracks
            {
                return Err(
                    "Invalid parent_index. It must be 'k_invalid_track_index' or a valid track index",
                );
            }
        }

        // Validate output indices
        let mut num_outputs = 0;
        for (track_index, track) in self.tracks.iter().enumerate() {
            let output_index = track.output_index();
            if output_index != INVALID_TRACK_INDEX && output_index >= num_tracks {
                return Err(
                    "The output_index must be 'k_invalid_track_index' or less than the number of bones",
                );
            }
            if output_index != INVALID_TRACK_INDEX {
                if self
                    .tracks
                    .iter()
                    .skip(track_index + 1)
                    .any(|other| other.output_index() == output_index)
                {
                    return Err("Duplicate output_index found");
                }
                num_outputs += 1;
            }
        }
        for output_index in 0..num_outputs {
            if !self
                .tracks
                .iter()
                .any(|track| track.output_index() == output_index)
            {
                return Err("Output indices are not contiguous");
            }
        }
        Ok(())
    }

    /// `get_raw_size`: the size in bytes of the samples, without padding for transforms.
    ///
    /// Note that this differs from the actual memory used by an instance of this type. It is meant
    /// for comparison against the compressed size.
    pub fn raw_size(&self) -> u32 {
        let num_samples = self.num_samples_per_track();
        let track_type = self.track_type();
        self.tracks
            .iter()
            .map(|track| match track_type {
                // 4 rotation floats, 3 translation floats, 3 scale floats
                TrackType::Vqvf => num_samples * 10 * 4,
                // 4 rotation floats, 3 translation floats
                TrackType::Vqf => num_samples * 7 * 4,
                // 4 rotation floats, 3 translation floats, 1 scale float
                TrackType::Vqsf => num_samples * 8 * 4,
                _ => num_samples * track.samples().sample_size(),
            })
            .sum()
    }

    /// `sample_tracks`: samples all tracks within this array at the specified sample time and
    /// desired rounding policy. Track samples are written out using the [`TrackWriter`] provided.
    ///
    /// The `sample_time` value must be within `[0, clip duration]` inclusive otherwise it will be
    /// clamped.
    pub fn sample_tracks<W: TrackWriter>(
        &self,
        sample_time: f32,
        rounding_policy: SampleRoundingPolicy,
        writer: &mut W,
    ) {
        let num_samples = self.num_samples_per_track();
        let sample_rate = self.sample_rate();
        // Clamp for safety, the caller should normally handle this but in practice, it often isn't
        // the case
        let duration = self.finite_duration();
        let sample_time = scalar_clamp(sample_time, 0.0, duration);

        let samples = find_linear_interpolation_samples_with_sample_rate(
            num_samples,
            sample_rate,
            sample_time,
            // Allow per track usage, keeps the code simpler to maintain
            SampleRoundingPolicy::PerTrack,
            self.looping_policy,
        );
        let (key_frame0, key_frame1) = (
            samples.sample_index0 as usize,
            samples.sample_index1 as usize,
        );
        let interpolation_alpha = samples.interpolation_alpha;
        let no_rounding_alpha =
            apply_rounding_policy(interpolation_alpha, SampleRoundingPolicy::None);
        let alpha_per_policy = [
            no_rounding_alpha,
            apply_rounding_policy(interpolation_alpha, SampleRoundingPolicy::Floor),
            apply_rounding_policy(interpolation_alpha, SampleRoundingPolicy::Ceil),
            apply_rounding_policy(interpolation_alpha, SampleRoundingPolicy::Nearest),
            // The writer should give another policy for each track. In case it does not, we
            // interpolate
            no_rounding_alpha,
        ];
        let constant_none_alpha = find_constant_interpolation_alpha(
            sample_time,
            sample_rate,
            samples.sample_index0,
            interpolation_alpha,
            SampleRoundingPolicy::None,
        );
        let constant_alpha_per_policy = [
            constant_none_alpha,
            per_policy(alpha_per_policy, SampleRoundingPolicy::Floor),
            per_policy(alpha_per_policy, SampleRoundingPolicy::Ceil),
            per_policy(alpha_per_policy, SampleRoundingPolicy::Nearest),
            constant_none_alpha,
        ];

        for (track_index, track) in self.tracks.iter().enumerate() {
            let track_index = track_index as u32;
            let policy = writer.rounding_policy(rounding_policy, track_index);
            let alpha = per_policy(alpha_per_policy, policy);
            let constant_alpha = per_policy(constant_alpha_per_policy, policy);
            sample_track_impl(
                track,
                key_frame0,
                key_frame1,
                alpha,
                constant_alpha,
                policy,
                track_index,
                writer,
            );
        }
    }

    /// `sample_track`: samples a single track within this array at the specified sample time and
    /// desired rounding policy. The track sample is written out using the [`TrackWriter`] provided.
    ///
    /// The `sample_time` value must be within `[0, clip duration]` inclusive otherwise it will be
    /// clamped.
    pub fn sample_track<W: TrackWriter>(
        &self,
        track_index: u32,
        sample_time: f32,
        rounding_policy: SampleRoundingPolicy,
        writer: &mut W,
    ) {
        let track = self.track(track_index);
        let num_samples = self.num_samples_per_track();
        let sample_rate = self.sample_rate();
        // Clamp for safety, the caller should normally handle this but in practice, it often isn't
        // the case
        let duration = self.finite_duration();
        let sample_time = scalar_clamp(sample_time, 0.0, duration);
        let policy = writer.rounding_policy(rounding_policy, track_index);

        let samples = find_linear_interpolation_samples_with_sample_rate(
            num_samples,
            sample_rate,
            sample_time,
            policy,
            self.looping_policy,
        );
        let constant_alpha = find_constant_interpolation_alpha(
            sample_time,
            sample_rate,
            samples.sample_index0,
            samples.interpolation_alpha,
            policy,
        );
        sample_track_impl(
            track,
            samples.sample_index0 as usize,
            samples.sample_index1 as usize,
            samples.interpolation_alpha,
            constant_alpha,
            policy,
            track_index,
            writer,
        );
    }
}

/// The value of a rounding policy in a table in `SampleRoundingPolicy` order.
const fn per_policy(values: [f32; 5], policy: SampleRoundingPolicy) -> f32 {
    let [none, floor, ceil, nearest, per_track] = values;
    match policy {
        SampleRoundingPolicy::None => none,
        SampleRoundingPolicy::Floor => floor,
        SampleRoundingPolicy::Ceil => ceil,
        SampleRoundingPolicy::Nearest => nearest,
        SampleRoundingPolicy::PerTrack => per_track,
    }
}

/// `rtm::scalar_lerp`: `end * alpha + (start - start * alpha)`, the multiply-add fused on NEON.
#[inline]
fn scalar_lerp(start: f32, end: f32, alpha: f32) -> f32 {
    acl_core::math::scalar::lerp(start, end, alpha)
}

/// The rotation and translation of a transform sample at the interpolation point.
/// With a rounding policy, the alpha is 0 or 1 and the result is one of the samples exactly.
fn lerp_transform<T: TransformSample>(
    value0: &T,
    value1: &T,
    alpha: f32,
    policy: SampleRoundingPolicy,
) -> (Quatf, Vector4f, bool) {
    // We normalize rotations for safety, just like we do during compression when building the raw
    // context
    let rotation0 = quat_normalize_stable(value0.rotation());
    let rotation1 = quat_normalize_stable(value1.rotation());
    if policy != SampleRoundingPolicy::None {
        // Quat lerp isn't truly stable since we normalize, return a stable value explicitly
        // True if interpolation alpha is 0.0, false otherwise
        let use_first = alpha == 0.0;
        if use_first {
            (rotation0, value0.translation(), true)
        } else {
            (rotation1, value1.translation(), false)
        }
    } else {
        (
            quat_lerp_stable(rotation0, rotation1, alpha),
            Vector4f::lerp(value0.translation(), value1.translation(), alpha),
            false,
        )
    }
}

/// `sample_track_linear` and `sample_track_extended` of one track.
#[expect(clippy::too_many_arguments, reason = "mirrors the C++ helpers")]
fn sample_track_impl<W: TrackWriter>(
    track: &Track,
    key_frame0: usize,
    key_frame1: usize,
    alpha: f32,
    constant_alpha: f32,
    policy: SampleRoundingPolicy,
    track_index: u32,
    writer: &mut W,
) {
    fn ex_alpha(interpolator: SampleInterpolator, alpha: f32, constant_alpha: f32) -> f32 {
        if interpolator == SampleInterpolator::Constant {
            constant_alpha
        } else {
            alpha
        }
    }
    fn lerp<T: LoadVector>(v0: T, v1: T, alpha: f32) -> Vector4f {
        Vector4f::lerp(v0.load(), v1.load(), alpha)
    }
    fn key_pair<T>(samples: &[T], key_frame0: usize, key_frame1: usize) -> (&T, &T) {
        let sample = |key_frame| {
            samples
                .get(key_frame)
                .expect("a key frame within the track")
        };
        (sample(key_frame0), sample(key_frame1))
    }

    match track.samples() {
        TrackSamples::Float1(v) => {
            let (v0, v1) = key_pair(v, key_frame0, key_frame1);
            writer.write_float1(track_index, scalar_lerp(*v0, *v1, alpha));
        }
        TrackSamples::Float2(v) => {
            let (v0, v1) = key_pair(v, key_frame0, key_frame1);
            writer.write_float2(track_index, lerp(*v0, *v1, alpha));
        }
        TrackSamples::Float3(v) => {
            let (v0, v1) = key_pair(v, key_frame0, key_frame1);
            writer.write_float3(track_index, lerp(*v0, *v1, alpha));
        }
        TrackSamples::Float4(v) => {
            let (v0, v1) = key_pair(v, key_frame0, key_frame1);
            writer.write_float4(track_index, lerp(*v0, *v1, alpha));
        }
        TrackSamples::Vector4(v) => {
            let (v0, v1) = key_pair(v, key_frame0, key_frame1);
            writer.write_vector4(track_index, lerp(*v0, *v1, alpha));
        }
        TrackSamples::Float1Ex(v) => {
            let (v0, v1) = key_pair(v, key_frame0, key_frame1);
            let a = ex_alpha(v0.interpolator, alpha, constant_alpha);
            writer.write_float1(track_index, scalar_lerp(v0.value, v1.value, a));
        }
        TrackSamples::Float2Ex(v) => {
            let (v0, v1) = key_pair(v, key_frame0, key_frame1);
            let a = ex_alpha(v0.interpolator, alpha, constant_alpha);
            writer.write_float2(track_index, lerp(v0.value, v1.value, a));
        }
        TrackSamples::Float3Ex(v) => {
            let (v0, v1) = key_pair(v, key_frame0, key_frame1);
            let a = ex_alpha(v0.interpolator, alpha, constant_alpha);
            writer.write_float3(track_index, lerp(v0.value, v1.value, a));
        }
        TrackSamples::Float4Ex(v) => {
            let (v0, v1) = key_pair(v, key_frame0, key_frame1);
            let a = ex_alpha(v0.interpolator, alpha, constant_alpha);
            writer.write_float4(track_index, lerp(v0.value, v1.value, a));
        }
        TrackSamples::Vector4Ex(v) => {
            let (v0, v1) = key_pair(v, key_frame0, key_frame1);
            let a = ex_alpha(v0.interpolator, alpha, constant_alpha);
            writer.write_vector4(track_index, lerp(v0.value, v1.value, a));
        }
        TrackSamples::Vqv(v) => {
            let (value0, value1) = key_pair(v, key_frame0, key_frame1);
            let (rotation, translation, use_first) = lerp_transform(value0, value1, alpha, policy);
            let scale = if policy != SampleRoundingPolicy::None {
                if use_first {
                    value0.scale
                } else {
                    value1.scale
                }
            } else {
                Vector4f::lerp(value0.scale, value1.scale, alpha)
            };
            writer.write_rotation(track_index, rotation);
            writer.write_translation(track_index, translation);
            writer.write_scale(track_index, scale);
        }
        TrackSamples::Vq(v) => {
            let (v0, v1) = key_pair(v, key_frame0, key_frame1);
            let (rotation, translation, _) = lerp_transform(v0, v1, alpha, policy);
            // A VQ track has no scale, we do not write it
            writer.write_rotation(track_index, rotation);
            writer.write_translation(track_index, translation);
        }
        TrackSamples::Vqs(v) => {
            // A VQS track has a uniform scale in [w]
            let (v0, v1) = key_pair(v, key_frame0, key_frame1);
            let (rotation, translation_scale, _) = lerp_transform(v0, v1, alpha, policy);
            writer.write_rotation(track_index, rotation);
            writer.write_translation(track_index, translation_scale);
            write_scale(
                writer,
                track_index,
                Vector4f::splat(translation_scale.w()),
                true,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::{TrackDescScalar, TrackDescTransform};
    use acl_core::math::transform::Vqvf;
    use acl_decompression::track_writer::PoseWriter;

    #[derive(Default)]
    struct FloatWriter(Vec<f32>);

    impl TrackWriter for FloatWriter {
        fn write_float1(&mut self, _track_index: u32, value: f32) {
            self.0.push(value);
        }
    }

    #[test]
    fn samples_scalar_tracks() {
        let track = Track::new_scalar(
            TrackDescScalar {
                output_index: 0,
                ..Default::default()
            },
            TrackSamples::Float1(vec![0.0, 2.0, 4.0]),
            2.0,
        );
        let array = TrackArray::from_tracks(vec![track]);
        assert!(array.is_valid().is_ok(), "valid");
        assert_eq!(array.duration(), 1.0, "duration");
        let mut writer = FloatWriter::default();
        array.sample_tracks(0.25, SampleRoundingPolicy::None, &mut writer);
        array.sample_tracks(0.25, SampleRoundingPolicy::Floor, &mut writer);
        array.sample_tracks(5.0, SampleRoundingPolicy::None, &mut writer);
        assert_eq!(writer.0, [1.0, 0.0, 4.0], "values");
    }

    #[test]
    fn samples_transform_tracks() {
        let mut sample1 = Vqvf::identity();
        sample1.translation = Vector4f::new(2.0, 0.0, 0.0, 0.0);
        let desc = TrackDescTransform {
            output_index: 0,
            ..Default::default()
        };
        let array = TrackArray::from_tracks(vec![Track::new_vqvf(
            desc,
            vec![Vqvf::identity(), sample1],
            1.0,
        )]);
        let mut writer = PoseWriter::new(1);
        array.sample_tracks(0.5, SampleRoundingPolicy::None, &mut writer);
        assert_eq!(writer.translations[0].x(), 1.0, "lerp");
        array.sample_track(0, 0.5, SampleRoundingPolicy::Ceil, &mut writer);
        assert_eq!(writer.translations[0].x(), 2.0, "ceil");
    }
}
