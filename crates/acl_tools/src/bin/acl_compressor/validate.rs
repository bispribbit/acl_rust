// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The `-test` checks of `acl_compressor`: port of `validate_tracks.cpp`.
#![expect(
    clippy::float_cmp,
    reason = "the validation of the C++ tool compares these values exactly"
)]

use acl_compression::{
    CompressionSettings, TrackArray, TrackSamples, TransformBase, calculate_compression_error,
    convert_to_track_array, convert_track_list,
};
use acl_core::math::transform::Vqvf;
use acl_core::math::{Quatf, Vector4f};
use acl_core::time_utils::calculate_num_samples;
use acl_core::{
    AlignedBuffer, CompressedTracks, INVALID_TRACK_INDEX, SampleRoundingPolicy, TrackType,
};
use acl_decompression::{
    AllFeaturesDecompressionSettings, DecompressionContext, DefaultSubTrackMode, TrackWriter,
};
use anyhow::{Context as _, anyhow, bail, ensure};

type Context<'a> = DecompressionContext<'a, AllFeaturesDecompressionSettings>;

/// `debug_track_writer` and its variants: one `vqvf` or one vector per track.
#[derive(Clone)]
struct Writer<const MODE: u8> {
    transforms: Vec<Vqvf>,
    values: Vec<Vector4f>,
    /// The default values with `VARIABLE`; `CONSTANT` uses the constant defaults of `TrackWriter`.
    defaults: Vec<Vqvf>,
    /// The rounding policy with `PER_TRACK`.
    rounding_policy: SampleRoundingPolicy,
}

const SKIPPED: u8 = 0;
const CONSTANT: u8 = 1;
const VARIABLE: u8 = 2;
const PER_TRACK: u8 = 3;

const fn default_mode(mode: u8) -> DefaultSubTrackMode {
    match mode {
        CONSTANT => DefaultSubTrackMode::Constant,
        VARIABLE => DefaultSubTrackMode::Variable,
        _ => DefaultSubTrackMode::Skipped,
    }
}

impl<const MODE: u8> Writer<MODE> {
    fn new(num_tracks: u32) -> Self {
        let num_tracks = num_tracks as usize;
        Self {
            transforms: vec![Vqvf::identity(); num_tracks],
            values: vec![Vector4f::zero(); num_tracks],
            defaults: vec![Vqvf::identity(); num_tracks],
            rounding_policy: SampleRoundingPolicy::PerTrack,
        }
    }

    /// `initialize_with_defaults`: default sub-tracks are skipped, they keep the default values.
    fn initialize_with_defaults(&mut self, tracks: &TrackArray) {
        let is_vqs = !tracks.is_empty() && tracks.track_type() == TrackType::Vqsf;
        for track in tracks.tracks() {
            let Some(desc) = track.transform_desc() else {
                continue;
            };
            let mut default_value = desc.default_value;
            if is_vqs {
                default_value.scale = default_value.scale.dup_x();
            }
            if let Some(dst) = self.transforms.get_mut(desc.output_index as usize) {
                *dst = default_value;
            }
        }
    }

    fn set_all_scales(&mut self, scale: Vector4f) {
        self.transforms.iter_mut().for_each(|t| t.scale = scale);
    }
}

impl<const MODE: u8> TrackWriter for Writer<MODE> {
    const DEFAULT_ROTATION_MODE: DefaultSubTrackMode = default_mode(MODE);
    const DEFAULT_TRANSLATION_MODE: DefaultSubTrackMode = default_mode(MODE);
    const DEFAULT_SCALE_MODE: DefaultSubTrackMode = default_mode(MODE);

    fn rounding_policy(
        &self,
        seek_policy: SampleRoundingPolicy,
        _track_index: u32,
    ) -> SampleRoundingPolicy {
        if MODE == PER_TRACK {
            self.rounding_policy
        } else {
            seek_policy
        }
    }
    fn variable_default_rotation(&self, track_index: u32) -> Quatf {
        at(&self.defaults, track_index as usize).rotation
    }
    fn variable_default_translation(&self, track_index: u32) -> Vector4f {
        at(&self.defaults, track_index as usize).translation
    }
    fn variable_default_scale(&self, track_index: u32) -> Vector4f {
        at(&self.defaults, track_index as usize).scale
    }
    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        at_mut(&mut self.transforms, track_index as usize).rotation = rotation;
    }
    fn write_translation(&mut self, track_index: u32, translation: Vector4f) {
        at_mut(&mut self.transforms, track_index as usize).translation = translation;
    }
    fn write_scale(&mut self, track_index: u32, scale: Vector4f) {
        at_mut(&mut self.transforms, track_index as usize).scale = scale;
    }
    fn write_float1(&mut self, track_index: u32, value: f32) {
        *at_mut(&mut self.values, track_index as usize) = Vector4f::new(value, 0.0, 0.0, 0.0);
    }
    fn write_float2(&mut self, track_index: u32, value: Vector4f) {
        *at_mut(&mut self.values, track_index as usize) = value;
    }
    fn write_float3(&mut self, track_index: u32, value: Vector4f) {
        *at_mut(&mut self.values, track_index as usize) = value;
    }
    fn write_float4(&mut self, track_index: u32, value: Vector4f) {
        *at_mut(&mut self.values, track_index as usize) = value;
    }
    fn write_vector4(&mut self, track_index: u32, value: Vector4f) {
        *at_mut(&mut self.values, track_index as usize) = value;
    }
}

/// The element of a writer or a track at an index.
fn at<T: Copy>(values: &[T], index: usize) -> T {
    *values.get(index).expect("an index within the tracks")
}

/// The element of a writer at an index, to write.
fn at_mut<T>(values: &mut [T], index: usize) -> &mut T {
    values.get_mut(index).expect("an index within the tracks")
}

/// `rtm::vector_all_near_equal` on the first `n` components
fn near_equal(lhs: Vector4f, rhs: Vector4f, n: usize, threshold: f32) -> bool {
    let (lhs, rhs) = (lhs.to_array(), rhs.to_array());
    lhs.iter()
        .zip(&rhs)
        .take(n)
        .all(|(lhs, rhs)| (lhs - rhs).abs() <= threshold)
}

fn quat_near_equal(lhs: Quatf, rhs: Quatf, threshold: f32) -> bool {
    near_equal(lhs.to_vector(), rhs.to_vector(), 4, threshold)
}

/// `are_rotations_equal`: rotations are equal regardless of which half of the hyper-sphere they live on, a rotation
/// and its negation are the same rotation
fn are_rotations_equal(lhs: Quatf, rhs: Quatf, threshold: f32) -> bool {
    quat_near_equal(lhs, rhs, threshold)
        || quat_near_equal(Quatf::from_vector(-lhs.to_vector()), rhs, threshold)
}

const QUAT_ERROR_THRESHOLD: f32 = 0.001;
/// The full pose decompression and the single track decompression must match exactly.
///
/// When intrinsics aren't used with x86, C++ falls back to x87 instructions and uses 0.0001: small inaccuracies can
/// pop up because rounding happens when we store to memory. The full pose decompression stores samples into the stack
/// while working with them while the single track decompression does not which causes the issue. With SSE2 and NEON,
/// there are no such rounding issues.
const VEC3_ERROR_THRESHOLD: f32 = 0.0;

/// `validate_transform_tracks`: `tracks` must match `reference`, or have the constant default values.
fn validate_transform_tracks<const MODE: u8>(
    reference: &Writer<SKIPPED>,
    tracks: &Writer<MODE>,
    sample_time: f32,
) -> anyhow::Result<()> {
    let is_constant = MODE == CONSTANT;
    for (track_index, (ref_transform, transform)) in reference
        .transforms
        .iter()
        .zip(&tracks.transforms)
        .enumerate()
    {
        // If our default sub-track mode is skipped or variable, our lossy transform should equal the ref transform
        // But if the constant mode is used, we must check that as well
        let rotation_ok = are_rotations_equal(
            ref_transform.rotation,
            transform.rotation,
            QUAT_ERROR_THRESHOLD,
        ) || (is_constant
            && quat_near_equal(Quatf::identity(), transform.rotation, QUAT_ERROR_THRESHOLD));
        let translation_ok = near_equal(
            ref_transform.translation,
            transform.translation,
            3,
            VEC3_ERROR_THRESHOLD,
        ) || (is_constant
            && near_equal(
                Vector4f::zero(),
                transform.translation,
                3,
                VEC3_ERROR_THRESHOLD,
            ));
        let scale_ok = near_equal(
            ref_transform.scale,
            transform.scale,
            3,
            VEC3_ERROR_THRESHOLD,
        ) || (is_constant
            && near_equal(
                Vector4f::splat(1.0),
                transform.scale,
                3,
                VEC3_ERROR_THRESHOLD,
            ));
        ensure!(
            rotation_ok,
            "Failed to sample rotation with decompress_tracks for bone index {track_index} at sample time {sample_time:.2}. Expected {:?}, got {:?}.",
            ref_transform.rotation.to_array(),
            transform.rotation.to_array()
        );
        ensure!(
            translation_ok,
            "Failed to sample translation with decompress_tracks for bone index {track_index} at sample time {sample_time:.2}. Expected {:?}, got {:?}.",
            ref_transform.translation.to_array(),
            transform.translation.to_array()
        );
        ensure!(
            scale_ok,
            "Failed to sample scale with decompress_tracks for bone index {track_index} at sample time {sample_time:.2}. Expected {:?}, got {:?}.",
            ref_transform.scale.to_array(),
            transform.scale.to_array()
        );
    }
    Ok(())
}

const ROUNDING_POLICIES: [SampleRoundingPolicy; 4] = [
    SampleRoundingPolicy::None,
    SampleRoundingPolicy::Floor,
    SampleRoundingPolicy::Ceil,
    SampleRoundingPolicy::Nearest,
];

fn new_context(tracks: CompressedTracks<'_>) -> anyhow::Result<Context<'_>> {
    let mut context = Context::new();
    context
        .initialize(tracks)
        .map_err(|err| anyhow!("Failed to initialize decompression context: {err:?}"))?;
    Ok(context)
}

/// `validate_accuracy` of transform tracks
pub fn validate_accuracy_transforms(
    raw_tracks: &TrackArray,
    transform_base: TransformBase,
    settings: &CompressionSettings,
    tracks: CompressedTracks<'_>,
    regression_error_threshold: f64,
) -> anyhow::Result<()> {
    // We use the nearest sample to accurately measure the loss that happened, if any
    let rounding_policy = SampleRoundingPolicy::Nearest;
    let mut context = new_context(tracks)?;

    // We measure the error as compression does: with the base and in the transform space of the clip
    let error = calculate_compression_error(raw_tracks, &mut context, settings, transform_base)
        .map_err(|err| anyhow!("Failed to measure the error: {err:?}"))?;
    ensure!(
        error.error.is_finite(),
        "Returned error is not a finite value"
    );
    ensure!(
        f64::from(error.error) < regression_error_threshold,
        "Error too high for bone {}: {} at time {} (keyframe {})",
        error.index,
        error.error,
        error.sample_time,
        error.keyframe_index
    );

    let num_tracks = tracks.num_tracks();
    let duration = tracks.finite_duration(tracks.looping_policy());
    let sample_rate = tracks.sample_rate();
    // Calculate the number of samples from the duration to account for the repeating
    // first frame at the end when wrapping is used
    let num_samples = calculate_num_samples(duration, sample_rate);

    let mut track_writer = Writer::<SKIPPED>::new(num_tracks);
    track_writer.initialize_with_defaults(raw_tracks);
    // todo handle additive1
    let mut track_writer_constant = Writer::<CONSTANT>::new(num_tracks);
    let mut track_writer_variable = Writer::<VARIABLE>::new(num_tracks);
    let mut track_writer_per_track_rounding = Writer::<PER_TRACK>::new(num_tracks);
    track_writer_per_track_rounding.initialize_with_defaults(raw_tracks);

    // A VQ clip has no scale: decompression must not write it
    // We set the scale of each writer to a value that decompression never writes and we check it at the end
    let is_vq = tracks.track_type() == TrackType::Vqf;
    let is_vqs = tracks.track_type() == TrackType::Vqsf;
    let vq_sentinel_scale = Vector4f::splat(-123.0);
    if is_vq {
        track_writer.set_all_scales(vq_sentinel_scale);
        track_writer_constant.set_all_scales(vq_sentinel_scale);
        track_writer_variable.set_all_scales(vq_sentinel_scale);
        track_writer_per_track_rounding.set_all_scales(vq_sentinel_scale);
    }

    // The variable defaults are the values of the main writer (C++ points at its buffer):
    // it skips default sub-tracks, thus it holds the default values and we can use them
    let decompress_all = |context: &Context,
                          track_writer: &mut Writer<SKIPPED>,
                          track_writer_constant: &mut Writer<CONSTANT>,
                          track_writer_variable: &mut Writer<VARIABLE>| {
        context.decompress_tracks(track_writer);
        context.decompress_tracks(track_writer_constant);
        track_writer_variable
            .defaults
            .clone_from(&track_writer.transforms);
        context.decompress_tracks(track_writer_variable);
    };

    // Try to decompress something at 0.0, if we have no tracks or samples, it should be handled
    context.seek(0.0, rounding_policy);
    decompress_all(
        &context,
        &mut track_writer,
        &mut track_writer_constant,
        &mut track_writer_variable,
    );

    // Basic sanity checks
    if num_samples != 0 {
        let mut track_writer_clamped = Writer::<SKIPPED>::new(num_tracks);
        track_writer_clamped.initialize_with_defaults(raw_tracks);
        if is_vq {
            track_writer_clamped.set_all_scales(vq_sentinel_scale);
        }

        // Make sure clamping works properly at the start of the clip
        context.seek(-0.2, rounding_policy);
        context.decompress_tracks(&mut track_writer_clamped);
        validate_transform_tracks(&track_writer, &track_writer_clamped, 0.0)?;

        // Make sure clamping works properly at the end of the clip
        let last_sample_time = ((num_samples - 1) as f32 / sample_rate).min(duration);
        // When using the wrap looping policy, the last sample time will yield the first sample since we
        // completely wrap
        context.seek(last_sample_time, rounding_policy);
        context.decompress_tracks(&mut track_writer);
        context.seek(last_sample_time + 1.0, rounding_policy);
        context.decompress_tracks(&mut track_writer_clamped);
        validate_transform_tracks(&track_writer, &track_writer_clamped, last_sample_time)?;

        // Test a few samples with all rounding modes per track
        let sample_times = [
            0.0,
            duration * 0.2,
            duration * 0.5,
            duration * 0.75,
            duration,
        ];
        for sample_time in sample_times {
            for policy in ROUNDING_POLICIES {
                // When we have stripped keyframes or a partially streamed database, the floor/ceil/nearest do not
                // behave the same way with per-track
                // The values reconstructed may not match, no need to validate
                if tracks.has_stripped_keyframes() && policy != SampleRoundingPolicy::None {
                    continue;
                }
                context.seek(sample_time, policy);
                context.decompress_tracks(&mut track_writer);
                track_writer_per_track_rounding.rounding_policy = policy;
                context.seek(sample_time, SampleRoundingPolicy::PerTrack);
                context.decompress_tracks(&mut track_writer_per_track_rounding);
                validate_transform_tracks(
                    &track_writer,
                    &track_writer_per_track_rounding,
                    sample_time,
                )?;
            }
        }
    }

    let is_uniform = |scale: Vector4f| {
        let [x, y, z, _] = scale.to_array();
        x == y && x == z
    };
    // Regression test
    for sample_index in 0..num_samples {
        let sample_time = (sample_index as f32 / sample_rate).min(duration);
        // We use the nearest sample to accurately measure the loss that happened, if any
        context.seek(sample_time, rounding_policy);
        decompress_all(
            &context,
            &mut track_writer,
            &mut track_writer_constant,
            &mut track_writer_variable,
        );
        // Make sure constant default sub-tracks match the skipped sub-tracks
        validate_transform_tracks(&track_writer, &track_writer_constant, sample_time)?;
        // Make sure variable default sub-tracks match the skipped sub-tracks
        validate_transform_tracks(&track_writer, &track_writer_variable, sample_time)?;

        // Validate `decompress_track` against `decompress_tracks`
        for track_index in 0..num_tracks {
            let ti = track_index as usize;
            let transform0 = at(&track_writer.transforms, ti);
            // A VQS clip has a uniform scale: decompression writes the same value in [xyz]
            if is_vqs {
                ensure!(
                    is_uniform(transform0.scale)
                        && is_uniform(at(&track_writer_constant.transforms, ti).scale)
                        && is_uniform(at(&track_writer_variable.transforms, ti).scale),
                    "Decompression wrote a non-uniform scale for a VQS track"
                );
            }
            // Make sure single track decompression matches
            context.decompress_track(track_index, &mut track_writer);
            let transform1 = at(&track_writer.transforms, ti);
            // Rotations can differ a bit due to how we normalize during interpolation
            ensure!(
                are_rotations_equal(
                    transform0.rotation,
                    transform1.rotation,
                    QUAT_ERROR_THRESHOLD
                ),
                "Failed to sample rotation with decompress_track for bone index {track_index} at sample index {sample_index}"
            );
            ensure!(
                near_equal(
                    transform0.translation,
                    transform1.translation,
                    3,
                    VEC3_ERROR_THRESHOLD
                ),
                "Failed to sample translation with decompress_track for bone index {track_index} at sample index {sample_index}"
            );
            ensure!(
                near_equal(transform0.scale, transform1.scale, 3, VEC3_ERROR_THRESHOLD),
                "Failed to sample scale with decompress_track for bone index {track_index} at sample index {sample_index}"
            );
        }
    }

    if is_vq {
        let all_sentinel = |transforms: &[Vqvf]| {
            transforms
                .iter()
                .all(|t| near_equal(t.scale, vq_sentinel_scale, 3, 0.0))
        };
        ensure!(
            all_sentinel(&track_writer.transforms)
                && all_sentinel(&track_writer_constant.transforms)
                && all_sentinel(&track_writer_variable.transforms)
                && all_sentinel(&track_writer_per_track_rounding.transforms),
            "Decompression wrote the scale of a VQ track"
        );
    }
    Ok(())
}

/// The number of components of a scalar track type
const fn num_components(track_type: TrackType) -> usize {
    match track_type {
        TrackType::Float1f => 1,
        TrackType::Float2f => 2,
        TrackType::Float3f => 3,
        _ => 4,
    }
}

/// `validate_scalar_tracks`
fn validate_scalar_tracks<const A: u8, const B: u8>(
    raw_tracks: &TrackArray,
    reference: &Writer<A>,
    tracks: &Writer<B>,
    threshold: f32,
    sample_time: f32,
) -> anyhow::Result<()> {
    let n = num_components(raw_tracks.track_type());
    for (track_index, track) in raw_tracks.tracks().iter().enumerate() {
        let output_index = track.output_index();
        if output_index == INVALID_TRACK_INDEX {
            continue; // Track is being stripped, ignore it
        }
        let raw = at(&reference.values, track_index).to_array();
        let lossy = at(&tracks.values, output_index as usize).to_array();
        let errors: Vec<f32> = raw
            .iter()
            .zip(&lossy)
            .take(n)
            .map(|(raw, lossy)| (raw - lossy).abs())
            .collect();
        ensure!(
            errors.iter().all(|e| e.is_finite()),
            "Returned error is not a finite value"
        );
        ensure!(
            errors.iter().all(|&e| e < threshold),
            "Error too high for track {track_index} at time {sample_time}"
        );
    }
    Ok(())
}

/// `validate_accuracy` of scalar tracks
pub fn validate_accuracy_scalars(
    raw_tracks: &TrackArray,
    tracks: CompressedTracks<'_>,
    regression_error_threshold: f64,
) -> anyhow::Result<()> {
    let threshold = regression_error_threshold as f32;
    // We use the nearest sample to accurately measure the loss that happened, if any
    let rounding_policy = SampleRoundingPolicy::Nearest;
    let duration = tracks.finite_duration(tracks.looping_policy());
    let sample_rate = tracks.sample_rate();
    let num_tracks = tracks.num_tracks();
    let track_type = raw_tracks.track_type();
    // Calculate the number of samples from the duration to account for the repeating
    // first frame at the end when wrapping is used
    let num_samples = calculate_num_samples(duration, sample_rate);
    ensure!(
        (duration - raw_tracks.finite_duration()).abs() <= 1.0e-7,
        "Duration mismatch"
    );
    ensure!(
        sample_rate == raw_tracks.sample_rate(),
        "Sample rate mismatch"
    );
    ensure!(num_tracks <= raw_tracks.num_tracks(), "Num tracks mismatch");

    let mut context = new_context(tracks)?;
    let num_raw_tracks = raw_tracks.num_tracks();
    let mut raw_tracks_writer = Writer::<SKIPPED>::new(num_raw_tracks);
    let mut raw_track_writer = Writer::<SKIPPED>::new(num_raw_tracks);
    let mut lossy_tracks_writer = Writer::<SKIPPED>::new(num_tracks);
    let mut lossy_track_writer = Writer::<SKIPPED>::new(num_tracks);
    let mut track_writer_per_track_rounding = Writer::<PER_TRACK>::new(num_tracks);

    // Try to decompress something at 0.0, if we have no tracks or samples, it should be handled
    context.seek(0.0, rounding_policy);
    context.decompress_tracks(&mut lossy_tracks_writer);

    // Basic sanity checks
    if num_samples != 0 {
        let mut track_writer_clamped = Writer::<SKIPPED>::new(num_tracks);
        // Make sure clamping works properly at the start of the clip
        raw_tracks.sample_tracks(0.0, rounding_policy, &mut raw_tracks_writer);
        context.seek(-0.2, rounding_policy);
        context.decompress_tracks(&mut track_writer_clamped);
        validate_scalar_tracks(
            raw_tracks,
            &raw_tracks_writer,
            &track_writer_clamped,
            threshold,
            -0.2,
        )?;

        // Make sure clamping works properly at the end of the clip when we clamp
        let last_sample_time = ((num_samples - 1) as f32 / sample_rate).min(duration);
        raw_tracks.sample_tracks(last_sample_time, rounding_policy, &mut raw_tracks_writer);
        context.seek(last_sample_time + 1.0, rounding_policy);
        context.decompress_tracks(&mut track_writer_clamped);
        validate_scalar_tracks(
            raw_tracks,
            &raw_tracks_writer,
            &track_writer_clamped,
            threshold,
            last_sample_time + 1.0,
        )?;

        // Test a few samples with all rounding modes per track
        let sample_times = [
            0.0,
            duration * 0.2,
            duration * 0.5,
            duration * 0.75,
            duration,
        ];
        for sample_time in sample_times {
            for policy in ROUNDING_POLICIES {
                context.seek(sample_time, policy);
                context.decompress_tracks(&mut lossy_tracks_writer);
                track_writer_per_track_rounding.rounding_policy = policy;
                context.seek(sample_time, SampleRoundingPolicy::PerTrack);
                context.decompress_tracks(&mut track_writer_per_track_rounding);
                // Both are lossy: the raw index of a track is its output index when no track is stripped
                validate_lossy_scalar_tracks(
                    raw_tracks,
                    &lossy_tracks_writer,
                    &track_writer_per_track_rounding,
                    threshold,
                    sample_time,
                )?;
            }
        }
    }

    let n = num_components(track_type);
    // Regression test
    // Sample every sample and in between each sample
    let num_sample_points = (num_samples * 2).saturating_sub(1);
    for sample_point in 0..num_sample_points {
        let sample_index = sample_point as f32 * 0.5;
        let sample_time = (sample_index / sample_rate).min(duration);
        // We use the nearest sample to accurately measure the loss that happened, if any
        // But only if we land on a sample, otherwise we interpolate
        let policy = if sample_point % 2 == 0 {
            SampleRoundingPolicy::Nearest
        } else {
            SampleRoundingPolicy::None
        };
        raw_tracks.sample_tracks(sample_time, policy, &mut raw_tracks_writer);
        context.seek(sample_time, policy);
        context.decompress_tracks(&mut lossy_tracks_writer);
        // Validate `decompress_tracks`
        validate_scalar_tracks(
            raw_tracks,
            &raw_tracks_writer,
            &lossy_tracks_writer,
            threshold,
            sample_time,
        )?;

        // Validate `decompress_track`
        for (track_index, track) in raw_tracks.tracks().iter().enumerate() {
            let output_index = track.output_index();
            if output_index == INVALID_TRACK_INDEX {
                continue; // Track is being stripped, ignore it
            }
            raw_tracks.sample_track(
                track_index as u32,
                sample_time,
                policy,
                &mut raw_track_writer,
            );
            context.decompress_track(output_index, &mut lossy_track_writer);
            let raw_value_ = at(&raw_tracks_writer.values, track_index);
            let lossy_value_ = at(&lossy_tracks_writer.values, output_index as usize);
            let raw_value = at(&raw_track_writer.values, track_index);
            let lossy_value = at(&lossy_track_writer.values, output_index as usize);
            ensure!(
                near_equal(raw_value, lossy_value, n, threshold),
                "Error too high for track {track_index} at time {sample_time}"
            );
            ensure!(
                near_equal(raw_value_, raw_value, n, 0.00001)
                    && near_equal(lossy_value_, lossy_value, n, 0.00001),
                "Failed to sample track {track_index} at time {sample_time}"
            );
        }
    }
    Ok(())
}

/// `validate_scalar_tracks` with two lossy writers: C++ reads the reference at the raw track index.
fn validate_lossy_scalar_tracks(
    raw_tracks: &TrackArray,
    reference: &Writer<SKIPPED>,
    tracks: &Writer<PER_TRACK>,
    threshold: f32,
    sample_time: f32,
) -> anyhow::Result<()> {
    let n = num_components(raw_tracks.track_type());
    for (track_index, track) in raw_tracks.tracks().iter().enumerate() {
        let output_index = track.output_index();
        if output_index == INVALID_TRACK_INDEX {
            continue; // Track is being stripped, ignore it
        }
        let (Some(raw), Some(lossy)) = (
            reference.values.get(track_index),
            tracks.values.get(output_index as usize),
        ) else {
            continue;
        };
        let (raw, lossy) = (raw.to_array(), lossy.to_array());
        ensure!(
            raw.iter()
                .zip(&lossy)
                .take(n)
                .all(|(raw, lossy)| (raw - lossy).abs() < threshold),
            "Error too high for track {track_index} at time {sample_time}"
        );
    }
    Ok(())
}

/// `validate_metadata`: the names and descriptions of the compressed tracks are those of the raw tracks.
pub fn validate_metadata(
    raw_tracks: &TrackArray,
    tracks: CompressedTracks<'_>,
) -> anyhow::Result<()> {
    // Validate track list name
    ensure!(
        raw_tracks.name() == tracks.name(),
        "Unexpected track list name"
    );
    let converted = convert_to_track_array(tracks)
        .map_err(|err| anyhow!("Expected track descriptions: {err}"))?;
    let is_transform = !raw_tracks.is_empty() && raw_tracks.track_type().is_transform();
    // Specific to transform tracks
    // A VQ track has no scale, the compressed description has the identity scale
    let is_vq = is_transform && raw_tracks.track_type() == TrackType::Vqf;
    // A VQS track has a uniform scale, the compressed description has the X component in [xyz]
    let is_vqs = is_transform && raw_tracks.track_type() == TrackType::Vqsf;
    for raw_track in raw_tracks.tracks() {
        let output_index = raw_track.output_index();
        if output_index == INVALID_TRACK_INDEX {
            continue; // Stripped
        }
        // Validate track names
        ensure!(
            raw_track.name() == tracks.track_name(output_index),
            "Unexpected track name"
        );
        let compressed_track = converted.track(output_index);
        ensure!(
            compressed_track.output_index() == output_index,
            "Unexpected output index"
        );
        if let Some(raw_desc) = raw_track.transform_desc().filter(|_| is_transform) {
            let desc = compressed_track
                .transform_desc()
                .context("Expected track description")?;
            let parent_output_index = if raw_desc.parent_index == INVALID_TRACK_INDEX {
                INVALID_TRACK_INDEX
            } else {
                raw_tracks.track(raw_desc.parent_index).output_index()
            };
            ensure!(
                parent_output_index == tracks.parent_track_index(output_index),
                "Unexpected parent track index"
            );
            ensure!(
                parent_output_index == desc.parent_index,
                "Unexpected parent track index"
            );
            ensure!(raw_desc.precision == desc.precision, "Unexpected precision");
            ensure!(
                raw_desc.shell_distance == desc.shell_distance,
                "Unexpected shell_distance"
            );
            ensure!(
                quat_near_equal(
                    raw_desc.default_value.rotation,
                    desc.default_value.rotation,
                    0.0
                ),
                "Unexpected default_value.rotation"
            );
            ensure!(
                near_equal(
                    raw_desc.default_value.translation,
                    desc.default_value.translation,
                    3,
                    0.0
                ),
                "Unexpected default_value.translation"
            );
            let raw_default_scale = if is_vq {
                Vector4f::splat(1.0)
            } else if is_vqs {
                raw_desc.default_value.scale.dup_x()
            } else {
                raw_desc.default_value.scale
            };
            ensure!(
                near_equal(raw_default_scale, desc.default_value.scale, 3, 0.0),
                "Unexpected default_value.scale"
            );
        } else if let Some(raw_desc) = raw_track.scalar_desc() {
            let desc = compressed_track
                .scalar_desc()
                .context("Expected track description")?;
            ensure!(raw_desc.precision == desc.precision, "Unexpected precision");
        }
    }
    Ok(())
}

/// `compare_raw_with_compressed`: lossless compressed tracks hold the raw samples.
fn compare_raw_with_compressed(
    raw_tracks: &TrackArray,
    tracks: CompressedTracks<'_>,
) -> anyhow::Result<()> {
    let num_output_tracks = raw_tracks
        .tracks()
        .iter()
        .filter(|track| track.output_index() != INVALID_TRACK_INDEX)
        .count();
    ensure!(
        num_output_tracks == tracks.num_tracks() as usize,
        "Unexpected num tracks"
    );
    ensure!(
        raw_tracks.num_samples_per_track() == tracks.num_samples_per_track(),
        "Unexpected num samples"
    );
    ensure!(
        raw_tracks.sample_rate() == tracks.sample_rate(),
        "Unexpected sample rate"
    );
    if raw_tracks.is_empty() {
        return Ok(());
    }
    ensure!(
        raw_tracks.track_type() == tracks.track_type(),
        "Unexpected track type"
    );
    ensure!(
        raw_tracks.name() == tracks.name(),
        "Unexpected track list name"
    );

    let track_type = raw_tracks.track_type();
    let is_transform = track_type.is_transform();
    let converted = convert_to_track_array(tracks)
        .map_err(|err| anyhow!("Expected a track description: {err}"))?;
    for raw_track in raw_tracks.tracks() {
        let output_index = raw_track.output_index();
        if output_index == INVALID_TRACK_INDEX {
            continue; // Stripped
        }
        let compressed_track = converted.track(output_index);
        if let Some(raw_desc) = raw_track.transform_desc().filter(|_| is_transform) {
            let desc = compressed_track
                .transform_desc()
                .context("Expected a track description")?;
            ensure!(
                raw_desc.parent_index == desc.parent_index,
                "Unexpected parent index"
            );
            ensure!(raw_desc.precision == desc.precision, "Unexpected precision");
            ensure!(
                raw_desc.shell_distance == desc.shell_distance,
                "Unexpected shell_distance"
            );
            ensure!(
                quat_near_equal(
                    raw_desc.default_value.rotation,
                    desc.default_value.rotation,
                    0.0
                ),
                "Unexpected default_value.rotation"
            );
            ensure!(
                near_equal(
                    raw_desc.default_value.translation,
                    desc.default_value.translation,
                    3,
                    0.0
                ),
                "Unexpected default_value.translation"
            );
            if track_type == TrackType::Vqsf {
                // A VQS track has a uniform scale
                ensure!(
                    near_equal(
                        raw_desc.default_value.scale.dup_x(),
                        desc.default_value.scale,
                        3,
                        0.0
                    ),
                    "Unexpected default_value.scale"
                );
            } else if track_type != TrackType::Vqf {
                // Nothing to check for a VQ track, it has no scale
                ensure!(
                    near_equal(
                        raw_desc.default_value.scale,
                        desc.default_value.scale,
                        3,
                        0.0
                    ),
                    "Unexpected default_value.scale"
                );
            }
        } else if let Some(raw_desc) = raw_track.scalar_desc() {
            let desc = compressed_track
                .scalar_desc()
                .context("Expected a track description")?;
            ensure!(raw_desc.precision == desc.precision, "Unexpected precision");
        }
    }

    let num_tracks = raw_tracks.num_tracks();
    // The writer holds each transform as a `vqvf` transform
    let mut writer = Writer::<SKIPPED>::new(num_tracks);
    if is_transform {
        writer.initialize_with_defaults(raw_tracks);
    }
    let context = new_context(tracks)?;
    let mut context = context;
    let num_samples = raw_tracks.num_samples_per_track();
    let sample_rate = raw_tracks.sample_rate();
    let duration = raw_tracks.finite_duration();
    for sample_index in 0..num_samples {
        let sample_time = (sample_index as f32 / sample_rate).min(duration);
        // We use the nearest sample to accurately measure the loss that happened, if any
        context.seek(sample_time, SampleRoundingPolicy::Nearest);
        context.decompress_tracks(&mut writer);
        for (track_index, raw_track) in raw_tracks.tracks().iter().enumerate() {
            if raw_track.output_index() == INVALID_TRACK_INDEX {
                continue; // Track is stripped
            }
            // C++ reads the writer at the raw track index
            let si = sample_index as usize;
            let ok = match raw_track.samples() {
                TrackSamples::Float1(values) => {
                    at(values, si) == at(&writer.values, track_index).x()
                }
                TrackSamples::Float2(values) => near_equal(
                    Vector4f::new(at(values, si)[0], at(values, si)[1], 0.0, 0.0),
                    at(&writer.values, track_index),
                    2,
                    0.0,
                ),
                TrackSamples::Float3(values) => near_equal(
                    Vector4f::new(at(values, si)[0], at(values, si)[1], at(values, si)[2], 0.0),
                    at(&writer.values, track_index),
                    3,
                    0.0,
                ),
                TrackSamples::Float4(values) => near_equal(
                    Vector4f::new(
                        at(values, si)[0],
                        at(values, si)[1],
                        at(values, si)[2],
                        at(values, si)[3],
                    ),
                    at(&writer.values, track_index),
                    4,
                    0.0,
                ),
                TrackSamples::Vector4(values) => {
                    near_equal(at(values, si), at(&writer.values, track_index), 4, 0.0)
                }
                TrackSamples::Float1Ex(values) => {
                    at(values, si).value == at(&writer.values, track_index).x()
                }
                TrackSamples::Float2Ex(values) => {
                    let [x, y] = at(values, si).value;
                    near_equal(
                        Vector4f::new(x, y, 0.0, 0.0),
                        at(&writer.values, track_index),
                        2,
                        0.0,
                    )
                }
                TrackSamples::Float3Ex(values) => {
                    let [x, y, z] = at(values, si).value;
                    near_equal(
                        Vector4f::new(x, y, z, 0.0),
                        at(&writer.values, track_index),
                        3,
                        0.0,
                    )
                }
                TrackSamples::Float4Ex(values) => {
                    let [x, y, z, w] = at(values, si).value;
                    near_equal(
                        Vector4f::new(x, y, z, w),
                        at(&writer.values, track_index),
                        4,
                        0.0,
                    )
                }
                TrackSamples::Vector4Ex(values) => near_equal(
                    at(values, si).value,
                    at(&writer.values, track_index),
                    4,
                    0.0,
                ),
                // Rotations can differ a bit due to how we normalize during interpolation, for each transform type
                TrackSamples::Vqv(values) => {
                    let t = at(&writer.transforms, track_index);
                    quat_near_equal(at(values, si).rotation, t.rotation, 0.0001)
                        && near_equal(at(values, si).translation, t.translation, 3, 0.0)
                        && near_equal(at(values, si).scale, t.scale, 3, 0.0)
                }
                TrackSamples::Vq(values) => {
                    let t = at(&writer.transforms, track_index);
                    quat_near_equal(at(values, si).rotation, t.rotation, 0.0001)
                        && near_equal(at(values, si).translation, t.translation, 3, 0.0)
                }
                TrackSamples::Vqs(values) => {
                    let t = at(&writer.transforms, track_index);
                    quat_near_equal(at(values, si).rotation, t.rotation, 0.0001)
                        && near_equal(at(values, si).translation_scale, t.translation, 3, 0.0)
                        && near_equal(at(values, si).translation_scale.dup_w(), t.scale, 3, 0.0)
                }
            };
            ensure!(ok, "Unexpected sample");
        }
    }
    Ok(())
}

/// `validate_convert`: raw tracks convert losslessly to compressed tracks and back.
pub fn validate_convert(raw_tracks: &TrackArray) -> anyhow::Result<()> {
    let bytes = convert_track_list(raw_tracks).map_err(|err| anyhow!("Convert failed: {err:?}"))?;
    let buffer = AlignedBuffer::from_bytes(&bytes);
    let tracks = CompressedTracks::new(buffer.as_bytes(), true)
        .map_err(|err| anyhow!("Convert failed: {err:?}"))?;
    compare_raw_with_compressed(raw_tracks, tracks)?;
    let new_raw_tracks =
        convert_to_track_array(tracks).map_err(|err| anyhow!("Convert failed: {err}"))?;
    if new_raw_tracks.is_empty() != (tracks.num_tracks() == 0) {
        bail!("Convert failed");
    }
    compare_raw_with_compressed(&new_raw_tracks, tracks)
}
