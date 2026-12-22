// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Converts compressed tracks back to raw tracks (`acl/compression/convert.h`).
//!
//! Each sample is decompressed at its exact time with the `nearest` rounding policy, thus a raw
//! (lossless) compressed clip converts back to its original samples.

use super::track::{
    ExtendedSample, SampleInterpolator, Track, TrackDescScalar, TrackDescTransform, TrackSamples,
};
use super::track_array::TrackArray;
use acl_core::compressed_tracks::CompressedTracks;
use acl_core::math::transform::{Vqf, Vqsf, Vqvf};
use acl_core::math::{Quatf, Vector4f};
use acl_core::types::{
    CompressedTracksVersion, INVALID_TRACK_INDEX, RotationFormat, SampleRoundingPolicy, TrackType,
    VectorFormat,
};
use acl_decompression::DecompressionContext;
use acl_decompression::scalar::compressed_sample_is_linear;
use acl_decompression::settings::{
    AllFeaturesDecompressionSettings, DecompressionSettings, RotationNormalizationPolicy,
};
use acl_decompression::track_writer::{DefaultSubTrackMode, TrackWriter};
use alloc::{vec, vec::Vec};

/// Field index of `track_descriptions` in `optional_metadata_header`.
const METADATA_TRACK_DESCRIPTIONS: usize = 3;
/// Field index of `parent_track_indices` in `optional_metadata_header`.
const METADATA_PARENT_TRACK_INDICES: usize = 2;

fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    bytes
        .get(offset..offset + 4)
        .and_then(|b| <[u8; 4]>::try_from(b).ok())
        .map_or(0.0, f32::from_le_bytes)
}

/// `compressed_tracks::get_track_description` of a scalar track.
pub fn scalar_track_description(
    tracks: &CompressedTracks<'_>,
    track_index: u32,
) -> Option<TrackDescScalar> {
    if track_index >= tracks.num_tracks() {
        return None;
    }
    let descriptions = tracks.metadata_field(METADATA_TRACK_DESCRIPTIONS)? as usize;
    Some(TrackDescScalar {
        output_index: track_index,
        precision: read_f32(tracks.bytes(), descriptions + track_index as usize * 4),
    })
}

/// `compressed_tracks::get_track_description` of a transform track.
pub fn transform_track_description(
    tracks: &CompressedTracks<'_>,
    track_index: u32,
) -> Option<TrackDescTransform> {
    if track_index >= tracks.num_tracks() {
        return None;
    }
    let descriptions = tracks.metadata_field(METADATA_TRACK_DESCRIPTIONS)? as usize;
    tracks.metadata_field(METADATA_PARENT_TRACK_INDICES)?;

    let version = tracks.version();
    // ACL 2.0: precision, shell_distance and 3 constant thresholds
    let mut description_size = 4 * 5;
    // ACL 2.1 adds the default value
    if version >= CompressedTracksVersion::V02_01_99 {
        description_size += 4 * 10;
    }
    // ACL 2.1 removes the constant thresholds
    if version >= CompressedTracksVersion::V02_01_99_1 {
        description_size -= 4 * 3;
    }
    let bytes = tracks.bytes();
    let mut data = descriptions + track_index as usize * description_size;
    let mut desc = TrackDescTransform {
        // The data is compressed: any output remapping already happened
        output_index: track_index,
        parent_index: tracks.parent_track_index(track_index),
        precision: read_f32(bytes, data),
        shell_distance: read_f32(bytes, data + 4),
        ..Default::default()
    };
    if version >= CompressedTracksVersion::V02_01_99 {
        if version < CompressedTracksVersion::V02_01_99_1 {
            data += 4 * 3;
        }
        let f = |i: usize| read_f32(bytes, data + i * 4);
        desc.default_value = Vqvf {
            rotation: Quatf::new(f(2), f(3), f(4), f(5)),
            translation: Vector4f::new(f(6), f(7), f(8), 0.0),
            scale: Vector4f::new(f(9), f(10), f(11), 0.0),
        };
    }
    Some(desc)
}

/// `acl_impl::raw_sampling_decompression_settings`: full precision formats, no normalization.
///
/// It only supports raw formats. This ensures we don't interpolate when we can avoid it to maintain
/// the original accuracy and it strips the code we don't need for faster decompression.
struct RawSamplingDecompressionSettings;

impl DecompressionSettings for RawSamplingDecompressionSettings {
    fn rotation_normalization_policy() -> RotationNormalizationPolicy {
        // Disable normalization. This is only safe if we know the input data is already normalized!
        RotationNormalizationPolicy::Never
    }
    fn is_rotation_format_supported(format: RotationFormat) -> bool {
        format == RotationFormat::QuatfFull
    }
    fn is_translation_format_supported(format: VectorFormat) -> bool {
        format == VectorFormat::Vector3fFull
    }
    fn is_scale_format_supported(format: VectorFormat) -> bool {
        format == VectorFormat::Vector3fFull
    }
}

/// `acl_impl::debug_track_writer`: one `vqvf` or one vector per track. Default sub-tracks are
/// skipped, thus they keep the value they were initialized with.
///
/// It holds each transform as a VQV transform: a VQ track has no scale, a VQS track has a uniform
/// scale.
pub(crate) struct DebugTrackWriter {
    pub transforms: Vec<Vqvf>,
    pub values: Vec<Vector4f>,
}

impl DebugTrackWriter {
    pub fn new(num_tracks: u32) -> Self {
        let num_tracks = num_tracks as usize;
        Self {
            transforms: vec![Vqvf::identity(); num_tracks],
            values: vec![Vector4f::zero(); num_tracks],
        }
    }

    /// `initialize_with_defaults`: default sub-tracks are skipped, they keep the default values.
    pub fn initialize_with_defaults(&mut self, tracks: &TrackArray) {
        let is_vqs = !tracks.is_empty() && tracks.track_type() == TrackType::Vqsf;
        for track in tracks.tracks() {
            let Some(desc) = track.transform_desc() else {
                continue;
            };
            if desc.output_index == INVALID_TRACK_INDEX {
                continue;
            }
            let mut default_value = desc.default_value;
            if is_vqs {
                default_value.scale = default_value.scale.dup_x();
            }
            if let Some(dst) = self.transforms.get_mut(desc.output_index as usize) {
                *dst = default_value;
            }
        }
    }
}

impl TrackWriter for DebugTrackWriter {
    const DEFAULT_ROTATION_MODE: DefaultSubTrackMode = DefaultSubTrackMode::Skipped;
    const DEFAULT_TRANSLATION_MODE: DefaultSubTrackMode = DefaultSubTrackMode::Skipped;
    const DEFAULT_SCALE_MODE: DefaultSubTrackMode = DefaultSubTrackMode::Skipped;

    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        if let Some(t) = self.transforms.get_mut(track_index as usize) {
            t.rotation = rotation;
        }
    }
    fn write_translation(&mut self, track_index: u32, translation: Vector4f) {
        if let Some(t) = self.transforms.get_mut(track_index as usize) {
            t.translation = translation;
        }
    }
    fn write_scale(&mut self, track_index: u32, scale: Vector4f) {
        if let Some(t) = self.transforms.get_mut(track_index as usize) {
            t.scale = scale;
        }
    }
    fn write_float1(&mut self, track_index: u32, value: f32) {
        if let Some(v) = self.values.get_mut(track_index as usize) {
            *v = Vector4f::new(value, 0.0, 0.0, 0.0);
        }
    }
    fn write_float2(&mut self, track_index: u32, value: Vector4f) {
        if let Some(v) = self.values.get_mut(track_index as usize) {
            *v = value;
        }
    }
    fn write_float3(&mut self, track_index: u32, value: Vector4f) {
        if let Some(v) = self.values.get_mut(track_index as usize) {
            *v = value;
        }
    }
    fn write_float4(&mut self, track_index: u32, value: Vector4f) {
        if let Some(v) = self.values.get_mut(track_index as usize) {
            *v = value;
        }
    }
    fn write_vector4(&mut self, track_index: u32, value: Vector4f) {
        if let Some(v) = self.values.get_mut(track_index as usize) {
            *v = value;
        }
    }
}

/// Why a conversion failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertError {
    /// The descriptions were not stored in the metadata of the compressed tracks.
    MissingMetadata,
    /// The compressed tracks cannot be decompressed.
    CannotDecompress,
}

impl core::fmt::Display for ConvertError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::MissingMetadata => "Metadata was missing from the input",
            Self::CannotDecompress => "Failed to initialize the decompression context",
        })
    }
}

impl core::error::Error for ConvertError {}

/// Decompresses every sample of `tracks` into `writer` and stores it with `store`.
fn sample_all<S: DecompressionSettings>(
    tracks: CompressedTracks<'_>,
    writer: &mut DebugTrackWriter,
    mut store: impl FnMut(&DebugTrackWriter, u32),
) -> Result<(), ConvertError> {
    let mut context = DecompressionContext::<S>::new();
    context
        .initialize(tracks)
        .map_err(|_error: acl_decompression::InitializeError| ConvertError::CannotDecompress)?;
    let num_samples = tracks.num_samples_per_track();
    let sample_rate = tracks.sample_rate();
    let duration = tracks.finite_duration(tracks.looping_policy());
    for sample_index in 0..num_samples {
        let sample_time = (sample_index as f32 / sample_rate).min(duration);
        // Round to nearest to land directly on a sample
        context.seek(sample_time, SampleRoundingPolicy::Nearest);
        context.decompress_tracks(writer);
        store(writer, sample_index);
    }
    Ok(())
}

/// `convert_track_list(compressed_tracks, track_array)`: the raw tracks of compressed tracks
/// that hold their descriptions in their metadata.
///
/// This is a lossless process if all the metadata is present.
/// The compressed tracks do not hold the transform space: the track array is in local space.
///
/// # Errors
/// When the descriptions are missing or the tracks cannot be decompressed.
pub fn convert_to_track_array(tracks: CompressedTracks<'_>) -> Result<TrackArray, ConvertError> {
    let num_tracks = tracks.num_tracks();
    let track_type = tracks.track_type();
    let num_samples = tracks.num_samples_per_track() as usize;
    let sample_rate = tracks.sample_rate();
    let is_transform = track_type.is_transform();
    // Scalar tracks with extended samples become extended raw tracks to retain each sample
    // interpolator
    let has_extended_samples = !is_transform && tracks.has_extended_samples();

    let mut result = TrackArray::new(num_tracks);
    result.set_name(tracks.name());
    // Setup our track metadata and allocate memory
    for track_index in 0..num_tracks {
        let mut track = if is_transform {
            let desc = transform_track_description(&tracks, track_index)
                .ok_or(ConvertError::MissingMetadata)?;
            let samples = match track_type {
                TrackType::Vqf => TrackSamples::Vq(vec![Vqf::identity(); num_samples]),
                TrackType::Vqsf => TrackSamples::Vqs(vec![Vqsf::identity(); num_samples]),
                _ => TrackSamples::Vqv(vec![Vqvf::identity(); num_samples]),
            };
            Track::new_transform(desc, samples, sample_rate)
        } else {
            let desc = scalar_track_description(&tracks, track_index)
                .ok_or(ConvertError::MissingMetadata)?;
            let samples = match (track_type, has_extended_samples) {
                (TrackType::Float1f, false) => TrackSamples::Float1(vec![0.0; num_samples]),
                (TrackType::Float2f, false) => TrackSamples::Float2(vec![[0.0; 2]; num_samples]),
                (TrackType::Float3f, false) => TrackSamples::Float3(vec![[0.0; 3]; num_samples]),
                (TrackType::Float4f, false) => TrackSamples::Float4(vec![[0.0; 4]; num_samples]),
                (TrackType::Vector4f, false) => {
                    TrackSamples::Vector4(vec![Vector4f::zero(); num_samples])
                }
                (TrackType::Float1f, true) => {
                    TrackSamples::Float1Ex(vec![ExtendedSample::default(); num_samples])
                }
                (TrackType::Float2f, true) => {
                    TrackSamples::Float2Ex(vec![ExtendedSample::default(); num_samples])
                }
                (TrackType::Float3f, true) => {
                    TrackSamples::Float3Ex(vec![ExtendedSample::default(); num_samples])
                }
                (TrackType::Float4f, true) => {
                    TrackSamples::Float4Ex(vec![ExtendedSample::default(); num_samples])
                }
                (_, _) => TrackSamples::Vector4Ex(vec![
                    ExtendedSample {
                        value: Vector4f::zero(),
                        interpolator: SampleInterpolator::Linear
                    };
                    num_samples
                ]),
            };
            Track::new_scalar(desc, samples, sample_rate)
        };
        track.set_name(tracks.track_name(track_index));
        *result.track_mut(track_index) = track;
    }

    let mut writer = DebugTrackWriter::new(num_tracks);
    if is_transform {
        writer.initialize_with_defaults(&result);
    }

    // Copies the pose of a sample into the tracks
    let mut samples: Vec<Vec<(Vqvf, Vector4f)>> =
        vec![Vec::with_capacity(num_samples); num_tracks as usize];
    let store = |writer: &DebugTrackWriter, _sample_index: u32| {
        for (track_samples, (transform, value)) in samples
            .iter_mut()
            .zip(writer.transforms.iter().zip(&writer.values))
        {
            track_samples.push((*transform, *value));
        }
    };
    let full_precision = tracks.rotation_format() == RotationFormat::QuatfFull
        && tracks.translation_format() == VectorFormat::Vector3fFull
        && tracks.scale_format() == VectorFormat::Vector3fFull;
    // Decompress and populate our track data
    if is_transform && full_precision {
        // Our input transform data uses full precision, retain it
        sample_all::<RawSamplingDecompressionSettings>(tracks, &mut writer, store)?;
    } else {
        sample_all::<AllFeaturesDecompressionSettings>(tracks, &mut writer, store)?;
    }

    for (track_index, (track, track_samples)) in
        result.tracks_mut().iter_mut().zip(samples).enumerate()
    {
        // The interpolator of each sample of a compressed scalar track, for the raw extended tracks
        let interpolator = |sample_index: usize| {
            if compressed_sample_is_linear(&tracks, track_index as u32, sample_index as u32) {
                SampleInterpolator::Linear
            } else {
                SampleInterpolator::Constant
            }
        };
        match track.samples_mut() {
            TrackSamples::Float1(v) => v
                .iter_mut()
                .zip(&track_samples)
                .for_each(|(d, s)| *d = s.1.x()),
            TrackSamples::Float2(v) => v
                .iter_mut()
                .zip(&track_samples)
                .for_each(|(d, s)| *d = [s.1.x(), s.1.y()]),
            TrackSamples::Float3(v) => {
                v.iter_mut()
                    .zip(&track_samples)
                    .for_each(|(d, s)| *d = [s.1.x(), s.1.y(), s.1.z()]);
            }
            TrackSamples::Float4(v) => v
                .iter_mut()
                .zip(&track_samples)
                .for_each(|(d, s)| *d = s.1.to_array()),
            TrackSamples::Vector4(v) => {
                v.iter_mut().zip(&track_samples).for_each(|(d, s)| *d = s.1);
            }
            TrackSamples::Float1Ex(v) => {
                v.iter_mut()
                    .zip(&track_samples)
                    .enumerate()
                    .for_each(|(i, (d, s))| {
                        *d = ExtendedSample {
                            value: s.1.x(),
                            interpolator: interpolator(i),
                        };
                    });
            }
            TrackSamples::Float2Ex(v) => {
                v.iter_mut()
                    .zip(&track_samples)
                    .enumerate()
                    .for_each(|(i, (d, s))| {
                        *d = ExtendedSample {
                            value: [s.1.x(), s.1.y()],
                            interpolator: interpolator(i),
                        };
                    });
            }
            TrackSamples::Float3Ex(v) => {
                v.iter_mut()
                    .zip(&track_samples)
                    .enumerate()
                    .for_each(|(i, (d, s))| {
                        *d = ExtendedSample {
                            value: [s.1.x(), s.1.y(), s.1.z()],
                            interpolator: interpolator(i),
                        };
                    });
            }
            TrackSamples::Float4Ex(v) => {
                v.iter_mut()
                    .zip(&track_samples)
                    .enumerate()
                    .for_each(|(i, (d, s))| {
                        *d = ExtendedSample {
                            value: s.1.to_array(),
                            interpolator: interpolator(i),
                        };
                    });
            }
            TrackSamples::Vector4Ex(v) => {
                v.iter_mut()
                    .zip(&track_samples)
                    .enumerate()
                    .for_each(|(i, (d, s))| {
                        *d = ExtendedSample {
                            value: s.1,
                            interpolator: interpolator(i),
                        };
                    });
            }
            TrackSamples::Vqv(v) => v.iter_mut().zip(&track_samples).for_each(|(d, s)| *d = s.0),
            TrackSamples::Vq(v) => v.iter_mut().zip(&track_samples).for_each(|(d, s)| {
                *d = Vqf {
                    rotation: s.0.rotation,
                    translation: s.0.translation,
                };
            }),
            TrackSamples::Vqs(v) => v
                .iter_mut()
                .zip(&track_samples)
                .for_each(|(d, s)| *d = Vqsf::new(s.0.rotation, s.0.translation, s.0.scale.x())),
        }
    }
    Ok(result)
}
