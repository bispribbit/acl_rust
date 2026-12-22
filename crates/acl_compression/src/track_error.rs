// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The error of compressed tracks: port of `track_error.h` and `track_error.impl.h`.

use super::clip_context::{base_sample_time, convert_pose_to_space};
use super::compress::CompressError;
use super::convert::DebugTrackWriter;
use super::metric::{ErrorMetric, TransformBase, Xform};
use super::settings::{CompressionSettings, TransformSpace};
use super::track_array::TrackArray;
use acl_core::math::Vector4f;
use acl_core::math::scalar;
use acl_core::math::transform::Vqvf;
use acl_core::types::{INVALID_TRACK_INDEX, SampleRoundingPolicy, TrackType};
use acl_decompression::{DecompressionContext, DecompressionSettings};
use alloc::{vec, vec::Vec};

/// `track_error`: the track index that has the worst error, its error, and the sample time at which
/// it happens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackError {
    /// The index of the track with the largest error.
    pub index: u32,
    /// The largest error, in the units of the tracks.
    /// With transform tracks, it is in playback units, see [`TrackArray::playback_scale`].
    pub error: f32,
    /// The time of the largest error.
    pub sample_time: f32,
    /// The sample of the largest error.
    pub keyframe_index: u32,
}

impl Default for TrackError {
    fn default() -> Self {
        Self {
            index: INVALID_TRACK_INDEX,
            error: 0.0,
            sample_time: 0.0,
            keyframe_index: 0,
        }
    }
}

impl TrackError {
    /// `invalid_track_error`: the error of tracks that we cannot measure, for example with a base
    /// that is not valid.
    const fn invalid() -> Self {
        Self {
            index: INVALID_TRACK_INDEX,
            error: -1.0,
            sample_time: -1.0,
            keyframe_index: INVALID_TRACK_INDEX,
        }
    }

    fn update(&mut self, error: f32, index: u32, sample_time: f32, keyframe_index: u32) {
        if error > self.error {
            self.error = error;
            self.index = index;
            self.sample_time = sample_time;
            self.keyframe_index = keyframe_index;
        }
    }
}

/// `rtm::vector_get_max_component`: NaN loses against a number in the left operand.
fn max_component(v: [f32; 4]) -> f32 {
    let max = |a: f32, b: f32| if a > b { a } else { b };
    max(max(v[0], v[1]), max(v[2], v[3]))
}

/// `get_scalar_track_error`: the largest error of the components that the track type uses.
fn scalar_track_error(track_type: TrackType, raw: Vector4f, lossy: Vector4f) -> f32 {
    let [rx, ry, rz, rw] = raw.to_array();
    let [lx, ly, lz, lw] = lossy.to_array();
    let error = match track_type {
        TrackType::Float1f => {
            let e = (rx - lx).abs();
            [e, e, e, e]
        }
        TrackType::Float2f => [(rx - lx).abs(), (ry - ly).abs(), 0.0, 0.0],
        TrackType::Float3f => [(rx - lx).abs(), (ry - ly).abs(), (rz - lz).abs(), 0.0],
        _ => [
            (rx - lx).abs(),
            (ry - ly).abs(),
            (rz - lz).abs(),
            (rw - lw).abs(),
        ],
    };
    max_component(error)
}

/// `calculate_compression_error` of scalar tracks: the largest error of each sample, at the nearest sample.
fn calculate_scalar_error<S: DecompressionSettings>(
    raw_tracks: &TrackArray,
    context: &mut DecompressionContext<'_, S>,
) -> TrackError {
    let num_samples = raw_tracks.num_samples_per_track();
    let num_tracks = raw_tracks.num_tracks();
    if num_samples == 0 || num_tracks == 0 {
        return TrackError::default(); // Cannot measure any error
    }
    let duration = raw_tracks.finite_duration();
    let sample_rate = raw_tracks.sample_rate();
    let track_type = raw_tracks.track_type();
    let mut writer0 = DebugTrackWriter::new(num_tracks);
    let mut writer1 = DebugTrackWriter::new(num_tracks);
    // Can never have a negative error, use -1 so the first sample is used
    let mut result = TrackError {
        error: -1.0,
        ..TrackError::default()
    };
    for sample_index in 0..num_samples {
        let sample_time = (sample_index as f32 / sample_rate).min(duration);
        // We use the nearest sample to accurately measure the loss that happened, if any
        raw_tracks.sample_tracks(sample_time, SampleRoundingPolicy::Nearest, &mut writer0);
        context.seek(sample_time, SampleRoundingPolicy::Nearest);
        context.decompress_tracks(&mut writer1);
        for ((track_index, track), &raw_value) in
            raw_tracks.tracks().iter().enumerate().zip(&writer0.values)
        {
            // A stripped track has no output and is ignored
            let Some(&lossy_value) = writer1.values.get(track.output_index() as usize) else {
                continue;
            };
            let error = scalar_track_error(track_type, raw_value, lossy_value);
            result.update(error, track_index as u32, sample_time, sample_index);
        }
    }
    result
}

/// `calculate_compression_error_in_space`: the error of transform tracks, as compression measures it.
fn calculate_transform_error<S: DecompressionSettings>(
    raw_tracks: &TrackArray,
    context: &mut DecompressionContext<'_, S>,
    error_metric: &ErrorMetric,
    base_tracks: Option<&TrackArray>,
    space: TransformSpace,
) -> TrackError {
    let num_samples = raw_tracks.num_samples_per_track();
    let num_tracks = raw_tracks.num_tracks();
    if num_samples == 0 || num_tracks == 0 {
        return TrackError::default(); // Cannot measure any error
    }
    let compressed = context.compressed_tracks().expect("an initialized context");
    let clip_duration = raw_tracks.finite_duration();
    let sample_rate = raw_tracks.sample_rate();
    let base_tracks = base_tracks.filter(|tracks| !tracks.is_empty());
    let (base_num_samples, base_duration) = base_tracks.map_or((0, 0.0), |tracks| {
        (tracks.num_samples_per_track(), tracks.finite_duration())
    });

    // The compressed tracks give the scale of a VQ track: 0.0 with additive1, 1.0 otherwise
    // These tell which poses come from VQ tracks: a VQ track has no scale, its sampling does not
    // write it
    let are_tracks0_vq = raw_tracks.track_type() == TrackType::Vqf;
    let are_tracks1_vq = compressed.track_type() == TrackType::Vqf;
    let are_base_tracks_vq =
        base_tracks.is_some_and(|tracks| tracks.track_type() == TrackType::Vqf);
    let vq_scale = Vector4f::splat(compressed.default_scale() as f32);

    // Always calculate the error with scale, slower but we don't need to know if we have scale or not
    let has_scale = true;
    let n = num_tracks as usize;
    let mut writer0 = DebugTrackWriter::new(num_tracks);
    let mut writer1 = DebugTrackWriter::new(num_tracks);
    writer1.initialize_with_defaults(raw_tracks);
    let mut writer_base = DebugTrackWriter::new(num_tracks);
    let mut lossy_pose = vec![Vqvf::identity(); n];
    // The additive applies to the `Vqvf` source transforms, the converted poses hold the runtime
    // type
    let mut raw_converted = vec![Xform::default(); n];
    let mut lossy_converted = vec![Xform::default(); n];
    let mut raw_object = vec![Xform::default(); n];
    let mut lossy_object = vec![Xform::default(); n];

    let hierarchy_parents: Vec<u32> = raw_tracks
        .tracks()
        .iter()
        .map(|track| {
            track
                .transform_desc()
                .map_or(INVALID_TRACK_INDEX, |desc| desc.parent_index)
        })
        .collect();
    // In mesh space, a transform has no parent for the error
    let parents: Vec<u32> = hierarchy_parents
        .iter()
        .map(|&parent| space.error_parent_index(parent))
        .collect();
    let dirty: Vec<u32> = (0..num_tracks).collect();
    // `create_output_track_mapping`: the track index of each output index
    let mut output_mapping = vec![INVALID_TRACK_INDEX; n];
    for (track_index, track) in raw_tracks.tracks().iter().enumerate() {
        if let Some(slot) = output_mapping.get_mut(track.output_index() as usize) {
            *slot = track_index as u32;
        }
    }
    // In mesh and mesh rotation space, we put the base in that space with the transform hierarchy
    // of the clip
    let is_base_in_mesh_space = base_tracks.is_some() && space != TransformSpace::Local;

    // Can never have a negative error, use -1 so the first sample is used
    let mut result = TrackError {
        error: -1.0,
        ..TrackError::default()
    };
    for sample_index in 0..num_samples {
        let sample_time = (sample_index as f32 / sample_rate).min(clip_duration);
        // Sample our tracks
        // We use the nearest sample to accurately measure the loss that happened, if any
        raw_tracks.sample_tracks(sample_time, SampleRoundingPolicy::Nearest, &mut writer0);
        context.seek(sample_time, SampleRoundingPolicy::Nearest);
        context.decompress_tracks(&mut writer1);

        // A VQ track has no scale, we set it for each sample since the additive base changes it
        if are_tracks0_vq {
            writer0
                .transforms
                .iter_mut()
                .for_each(|t| t.scale = vq_scale);
        }
        if are_tracks1_vq {
            writer1
                .transforms
                .iter_mut()
                .for_each(|t| t.scale = vq_scale);
        }

        // Remap the output: the raw pose, overwritten by the decompressed pose when it is available
        lossy_pose.copy_from_slice(&writer0.transforms);
        for (&bone_index, &lossy_transform) in output_mapping.iter().zip(&writer1.transforms) {
            if let Some(transform) = lossy_pose.get_mut(bone_index as usize) {
                *transform = lossy_transform;
            }
        }

        if let Some(base_tracks) = base_tracks {
            let base_time =
                base_sample_time(sample_time, clip_duration, base_num_samples, base_duration);
            base_tracks.sample_tracks(base_time, SampleRoundingPolicy::Nearest, &mut writer_base);
            // The additive base is a regular pose, its scale is 1.0
            if are_base_tracks_vq {
                writer_base
                    .transforms
                    .iter_mut()
                    .for_each(|t| t.scale = Vector4f::splat(1.0));
            }
            // The base is in local space, the clip combines with it in its own space
            if is_base_in_mesh_space {
                convert_pose_to_space(space, &mut writer_base.transforms, &hierarchy_parents);
            }
            error_metric.apply_additive_to_base(
                has_scale,
                &dirty,
                &writer_base.transforms,
                &mut writer0.transforms,
            );
            error_metric.apply_additive_to_base(
                has_scale,
                &dirty,
                &writer_base.transforms,
                &mut lossy_pose,
            );
        }

        // Convert the transforms into the runtime type, then put them in object space
        error_metric.convert_transforms(has_scale, &dirty, &writer0.transforms, &mut raw_converted);
        error_metric.convert_transforms(has_scale, &dirty, &lossy_pose, &mut lossy_converted);
        error_metric.local_to_object_space(
            has_scale,
            &dirty,
            &parents,
            &raw_converted,
            &mut raw_object,
        );
        error_metric.local_to_object_space(
            has_scale,
            &dirty,
            &parents,
            &lossy_converted,
            &mut lossy_object,
        );

        for (bone_index, ((track, raw_transform), lossy_transform)) in raw_tracks
            .tracks()
            .iter()
            .zip(&raw_object)
            .zip(&lossy_object)
            .enumerate()
        {
            let shell_distance = track
                .transform_desc()
                .map_or(0.0, |desc| desc.shell_distance);
            let error_sq = error_metric.error_squared(
                has_scale,
                shell_distance,
                raw_transform,
                lossy_transform,
            );
            result.update(error_sq, bone_index as u32, sample_time, sample_index);
        }
    }

    // We computed the squared error in the units of the clip, we return it in playback units
    result.error = scalar::sqrt(result.error) * raw_tracks.playback_scale();
    result
}

/// `calculate_compression_error(raw_tracks, context, settings, transform_base)`.
///
/// Calculates the worst compression error between a raw track array and its compressed tracks.
/// Supports scalar tracks, and transform tracks (`vqvf`, `vqf`, or `vqsf`) with a base, see
/// [`TransformBase`].
///
/// The error of compressed tracks as compression measures it, with the error metric of the
/// settings, the base and the transform space of the tracks.
/// Scalar tracks do not use an error metric or a base.
///
/// The base, if any, can have a different transform type than the raw tracks.
/// It uses the transform space of the raw tracks, see [`TrackArray::transform_space`].
/// In mesh space, it measures the error of each transform without its parent transform, as
/// compression does.
/// Returns an invalid error (-1.0) when [`TransformBase::is_valid`] rejects the base.
///
/// # Errors
/// When the error metric of the settings does not support the tracks or their base.
pub fn calculate_compression_error<S: DecompressionSettings>(
    raw_tracks: &TrackArray,
    context: &mut DecompressionContext<'_, S>,
    settings: &CompressionSettings,
    transform_base: TransformBase,
) -> Result<TrackError, CompressError> {
    if raw_tracks.is_empty() || !raw_tracks.track_type().is_transform() {
        return Ok(calculate_scalar_error(raw_tracks, context));
    }
    let space = raw_tracks.transform_space();
    if transform_base.is_valid(space).is_err() {
        return Ok(TrackError::invalid());
    }
    let error_metric = ErrorMetric::new(
        settings.transform_runtime_type,
        None,
        raw_tracks,
        transform_base,
    )?;
    let base_tracks = if transform_base.has_base() {
        transform_base.tracks
    } else {
        None
    };
    Ok(calculate_transform_error(
        raw_tracks,
        context,
        &error_metric,
        base_tracks,
        space,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_track_error() {
        // The default member values of the C++ `track_error`
        let error = TrackError::default();
        assert_eq!(error.index, INVALID_TRACK_INDEX, "index");
        assert_eq!(error.error.to_bits(), 0, "error");
        assert_eq!(error.sample_time.to_bits(), 0, "sample time");
        assert_eq!(error.keyframe_index, 0, "keyframe index");
    }
}
