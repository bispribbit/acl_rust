// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/compression/test_transform_runtime_compression.cpp`.
//!
//! Not ported, Rust has no equivalent API:
//! - the legacy error metrics (deprecated in C++, not in Rust): "matches the legacy error metrics", "keyframe
//!   stripping with a legacy error metric", "transform runtime error with the legacy error metric", and the legacy
//!   cases of the playback scale test;
//! - custom transform adapters (`itransform_adapter`) and metrics in the settings: "gives the same result with
//!   virtual functions", "transform runtime conversion arguments", the custom cases of "keeps the precision" and the
//!   shell metric check of "with vqsf tracks";
//! - the check that two raw track arrays must have the same playback scale.
//!
//! Rust has no overload of `calculate_compression_error` that compares two raw track arrays: the tests that use it
//! convert the second track array losslessly (`convert_track_list`) and decompress it.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "test helpers, like the tests that clippy.toml allows to index: a panic fails the test"
)]
#![expect(
    clippy::suboptimal_flops,
    reason = "the C++ tests compute without fused multiply-add, a fused result would round differently"
)]
#![expect(
    clippy::unwrap_used,
    reason = "test helpers, like the tests that clippy.toml allows to unwrap: a panic fails the test"
)]

use acl_compression::{
    AdditiveClipFormat, CompressionSettings, Track, TrackArray, TrackDescTransform, TrackError,
    TrackSamples, TransformBase, TransformRuntimeType, calculate_compression_error,
    compress_track_list, compress_track_list_with_base, convert_track_list,
};
use acl_core::math::transform::{Vqsf, Vqvf};
use acl_core::math::{Quatf, Vector4f};
use acl_core::{AlignedBuffer, CompressedTracks, INVALID_TRACK_INDEX, SampleRoundingPolicy};
use acl_decompression::{
    AllFeaturesDecompressionSettings, DecompressionContext, DefaultSubTrackMode,
    DefaultTransformDecompressionSettings, TrackWriter,
};
use core::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2};

const NUM_TRANSFORMS: u32 = 5;
const NUM_SAMPLES: u32 = 40;
const SAMPLE_RATE: f32 = 30.0;
const PRECISION: f32 = 0.001;

// RTM math for the test clips and the reference error.

/// `rtm::quat_from_euler`
fn quat_from_euler(pitch: f32, yaw: f32, roll: f32) -> Quatf {
    let (sp, cp) = (pitch * 0.5).sin_cos();
    let (sy, cy) = (yaw * 0.5).sin_cos();
    let (sr, cr) = (roll * 0.5).sin_cos();
    Quatf::new(
        cr * sp * sy - sr * cp * cy,
        -cr * sp * cy - sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )
}

/// `rtm::quat_from_axis_angle` around Z
fn quat_around_z(angle: f32) -> Quatf {
    let (s, c) = (angle * 0.5).sin_cos();
    Quatf::new(0.0, 0.0, s, c)
}

/// `rtm::quat_mul`: `lhs` then `rhs`
fn quat_mul(lhs: Quatf, rhs: Quatf) -> Quatf {
    let [lx, ly, lz, lw] = lhs.to_array();
    let [rx, ry, rz, rw] = rhs.to_array();
    Quatf::new(
        ((rw * lx + rx * lw) + ry * lz) - rz * ly,
        ((rw * ly - rx * lz) + ry * lw) + rz * lx,
        ((rw * lz + rx * ly) - ry * lx) + rz * lw,
        ((rw * lw - rx * lx) - ry * ly) - rz * lz,
    )
}

/// `rtm::quat_normalize`
fn quat_normalize(q: Quatf) -> Quatf {
    let v = q.to_array();
    let inv_len = 1.0 / v.iter().map(|c| c * c).sum::<f32>().sqrt();
    Quatf::new(
        v[0] * inv_len,
        v[1] * inv_len,
        v[2] * inv_len,
        v[3] * inv_len,
    )
}

/// `rtm::quat_mul_vector3`
fn quat_mul_vector3(vector: Vector4f, rotation: Quatf) -> Vector4f {
    let [x, y, z, _] = vector.to_array();
    let [rx, ry, rz, rw] = rotation.to_array();
    let inv_rotation = Quatf::new(-rx, -ry, -rz, rw);
    let result = quat_mul(quat_mul(inv_rotation, Quatf::new(x, y, z, 0.0)), rotation);
    let [rx, ry, rz, _] = result.to_array();
    Vector4f::new(rx, ry, rz, 0.0)
}

/// `rtm::vqv_mul` with positive scales
fn vqv_mul(lhs: &Vqvf, rhs: &Vqvf) -> Vqvf {
    Vqvf {
        rotation: quat_mul(lhs.rotation, rhs.rotation),
        translation: quat_mul_vector3(lhs.translation * rhs.scale, rhs.rotation) + rhs.translation,
        scale: lhs.scale * rhs.scale,
    }
}

/// `rtm::vqv_mul_point3`
fn vqv_mul_point3(point: Vector4f, transform: &Vqvf) -> Vector4f {
    quat_mul_vector3(point * transform.scale, transform.rotation) + transform.translation
}

/// `rtm::quat_lerp`
fn quat_lerp(start: Quatf, end: Quatf, alpha: f32) -> Quatf {
    let s = start.to_array();
    let mut e = end.to_array();
    if s.iter().zip(e).map(|(a, b)| a * b).sum::<f32>() < 0.0 {
        e = e.map(|v| -v);
    }
    let l: [f32; 4] = core::array::from_fn(|i| (e[i] - s[i]).mul_add(alpha, s[i]));
    quat_normalize(Quatf::new(l[0], l[1], l[2], l[3]))
}

fn vector_lerp(start: Vector4f, end: Vector4f, alpha: f32) -> Vector4f {
    start + (end - start) * Vector4f::splat(alpha)
}

fn vector_distance3(lhs: Vector4f, rhs: Vector4f) -> f32 {
    let d = (lhs - rhs).to_array();
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

fn vqv(rotation: Quatf, translation: [f32; 3], scale: [f32; 3]) -> Vqvf {
    Vqvf {
        rotation,
        translation: Vector4f::new(translation[0], translation[1], translation[2], 0.0),
        scale: Vector4f::new(scale[0], scale[1], scale[2], 0.0),
    }
}

#[derive(Clone, Copy)]
enum ScaleKind {
    None,
    Uniform,
    NonUniform,
}

fn make_desc(transform_index: u32) -> TrackDescTransform {
    TrackDescTransform {
        output_index: transform_index,
        parent_index: if transform_index == 0 {
            INVALID_TRACK_INDEX
        } else {
            transform_index - 1
        },
        precision: PRECISION,
        shell_distance: 3.0,
        ..TrackDescTransform::default()
    }
}

fn scale(kind: ScaleKind, transform_index: u32, alpha: f32) -> Vector4f {
    let offset = transform_index as f32 * 0.3;
    match kind {
        ScaleKind::None => Vector4f::splat(1.0),
        ScaleKind::Uniform => Vector4f::splat(1.0 + 0.5 * alpha + 0.1 * offset),
        ScaleKind::NonUniform => Vector4f::new(1.0 + alpha, 1.5 - (0.5 * alpha), 0.8 + offset, 0.0),
    }
}

/// A chain of transforms with animated rotations, translations, and scales
fn make_vqv_clip(kind: ScaleKind) -> TrackArray {
    TrackArray::from_tracks(
        (0..NUM_TRANSFORMS)
            .map(|transform_index| {
                let samples = (0..NUM_SAMPLES)
                    .map(|sample_index| {
                        let alpha = sample_index as f32 / (NUM_SAMPLES - 1) as f32;
                        let offset = transform_index as f32 * 0.3;
                        Vqvf {
                            rotation: quat_from_euler(alpha + offset, 0.5 * alpha, 0.2 + offset),
                            translation: Vector4f::new(1.0 + alpha, offset, 2.0 * alpha, 0.0),
                            scale: scale(kind, transform_index, alpha),
                        }
                    })
                    .collect();
                Track::new_vqvf(make_desc(transform_index), samples, SAMPLE_RATE)
            })
            .collect(),
    )
}

/// The same clip as `make_vqv_clip` with a uniform scale, as VQS tracks
fn make_vqs_clip() -> TrackArray {
    let vqv_track_list = make_vqv_clip(ScaleKind::Uniform);
    TrackArray::from_tracks(
        vqv_track_list
            .tracks()
            .iter()
            .enumerate()
            .map(|(transform_index, vqv_track)| {
                let samples = vqv_track
                    .vqvf_samples()
                    .unwrap()
                    .iter()
                    .map(|sample| Vqsf::new(sample.rotation, sample.translation, sample.scale.x()))
                    .collect();
                Track::new_transform(
                    make_desc(transform_index as u32),
                    TrackSamples::Vqs(samples),
                    SAMPLE_RATE,
                )
            })
            .collect(),
    )
}

/// A base pose with a non-uniform scale for the additive clips
fn make_base() -> TrackArray {
    TrackArray::from_tracks(
        (0..NUM_TRANSFORMS)
            .map(|transform_index| {
                let base_offset = transform_index as f32 * 0.2;
                let base_transform = vqv(
                    quat_from_euler(0.2, base_offset, 0.1),
                    [0.5, 0.0, 0.2],
                    [1.2, 0.9, 1.1],
                );
                Track::new_vqvf(
                    make_desc(transform_index),
                    vec![base_transform],
                    SAMPLE_RATE,
                )
            })
            .collect(),
    )
}

fn transform_base(
    base_track_list: Option<&TrackArray>,
    additive_format: AdditiveClipFormat,
) -> TransformBase<'_> {
    base_track_list.map_or_else(TransformBase::default, |tracks| TransformBase {
        format: additive_format,
        tracks: Some(tracks),
        adapter: None,
    })
}

fn compress(
    track_list: &TrackArray,
    settings: &CompressionSettings,
    base_track_list: Option<&TrackArray>,
    additive_format: AdditiveClipFormat,
) -> AlignedBuffer {
    let bytes = match base_track_list {
        Some(_) => compress_track_list_with_base(
            track_list,
            settings,
            transform_base(base_track_list, additive_format),
        ),
        None => compress_track_list(track_list, settings),
    }
    .expect("compression succeeds");
    let buffer = AlignedBuffer::from_bytes(&bytes);
    CompressedTracks::new(buffer.as_bytes(), true).expect("the compressed tracks are valid");
    buffer
}

fn tracks_of(buffer: &AlignedBuffer) -> CompressedTracks<'_> {
    CompressedTracks::new(buffer.as_bytes(), false).unwrap()
}

/// Measures the error as compression does with these settings
fn measure_error(
    track_list: &TrackArray,
    tracks: &AlignedBuffer,
    settings: &CompressionSettings,
    base_track_list: Option<&TrackArray>,
    additive_format: AdditiveClipFormat,
) -> f32 {
    let mut context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
    context.initialize(tracks_of(tracks)).unwrap();
    calculate_compression_error(
        track_list,
        &mut context,
        settings,
        transform_base(base_track_list, additive_format),
    )
    .unwrap()
    .error
}

/// The error between two raw track arrays: `track_list1` is converted losslessly, then decompressed
fn raw_compression_error(
    track_list0: &TrackArray,
    track_list1: &TrackArray,
    settings: &CompressionSettings,
) -> TrackError {
    let bytes = convert_track_list(track_list1).unwrap();
    let buffer = AlignedBuffer::from_bytes(&bytes);
    let mut context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
    context.initialize(tracks_of(&buffer)).unwrap();
    calculate_compression_error(
        track_list0,
        &mut context,
        settings,
        TransformBase::default(),
    )
    .unwrap()
}

#[test]
fn transform_runtime_compression_keeps_the_precision() {
    let base_track_list = make_base();

    let test_cases = [
        // Without scale: VQ with the precise metric
        (ScaleKind::None, TransformRuntimeType::Automatic),
        (ScaleKind::None, TransformRuntimeType::Vqmf),
        // With scale: VQM, VQV, and matrices with the shell metric
        (ScaleKind::NonUniform, TransformRuntimeType::Automatic),
        (ScaleKind::NonUniform, TransformRuntimeType::Vqvf),
        (ScaleKind::NonUniform, TransformRuntimeType::Matrix3x4f),
    ];

    for additive_format in [AdditiveClipFormat::None, AdditiveClipFormat::Additive0] {
        let base_track_list_ref =
            (additive_format != AdditiveClipFormat::None).then_some(&base_track_list);

        for (kind, runtime_type) in test_cases {
            let track_list = make_vqv_clip(kind);

            let mut settings = CompressionSettings::default_settings();
            settings.transform_runtime_type = runtime_type;

            let tracks = compress(&track_list, &settings, base_track_list_ref, additive_format);

            let error = measure_error(
                &track_list,
                &tracks,
                &settings,
                base_track_list_ref,
                additive_format,
            );
            assert!(error >= 0.0, "positive error");
            assert!(
                error < 0.01,
                "{runtime_type:?} {additive_format:?}: error {error}"
            );
        }
    }
}

#[test]
fn transform_runtime_compression_with_vqsf_tracks() {
    let track_list = make_vqs_clip();
    let settings = CompressionSettings::default_settings();

    // 'automatic' uses VQS with the precise metric
    let tracks = compress(&track_list, &settings, None, AdditiveClipFormat::None);

    let error = measure_error(
        &track_list,
        &tracks,
        &settings,
        None,
        AdditiveClipFormat::None,
    );
    assert!(error >= 0.0, "positive error");
    assert!(error < 0.01, "error {error}");
}

#[test]
fn track_array_playback_scale() {
    let mut track_list = make_vqv_clip(ScaleKind::None);
    assert!(
        (track_list.playback_scale() - 1.0).abs() <= 0.0,
        "default playback scale"
    );
    assert!(track_list.is_valid().is_ok(), "valid");

    track_list.set_playback_scale(2.5);
    assert!(track_list.is_valid().is_ok(), "valid");

    // A move keeps the playback scale
    let mut moved_track_list = track_list;
    assert!(
        (moved_track_list.playback_scale() - 2.5).abs() <= 0.0,
        "the playback scale moves"
    );

    // The playback scale must be positive and finite
    for invalid_scale in [0.0, -1.0, f32::INFINITY, f32::NAN] {
        moved_track_list.set_playback_scale(invalid_scale);
        assert!(
            moved_track_list.is_valid().is_err(),
            "invalid playback scale {invalid_scale}"
        );
    }
}

#[test]
fn the_playback_scale_divides_the_precision_and_multiplies_the_error() {
    let base_track_list = make_base();

    let test_cases = [
        (
            TransformRuntimeType::Automatic,
            AdditiveClipFormat::None,
            0.0,
        ),
        (TransformRuntimeType::Vqvf, AdditiveClipFormat::None, 0.0),
        (
            TransformRuntimeType::Matrix3x4f,
            AdditiveClipFormat::None,
            0.0,
        ),
        (
            TransformRuntimeType::Automatic,
            AdditiveClipFormat::Additive1,
            0.0,
        ),
        (
            TransformRuntimeType::Automatic,
            AdditiveClipFormat::None,
            0.004,
        ),
    ];

    // With a power of two, the division of the precision and the multiplication of the error are exact
    let playback_scales = [4.0, 0.5];

    for (runtime_type, additive_format, keyframe_stripping_threshold) in test_cases {
        let base_track_list_ref =
            (additive_format != AdditiveClipFormat::None).then_some(&base_track_list);

        for playback_scale in playback_scales {
            // The clip at playback: the precision and the threshold are in playback units
            let mut scaled_track_list = make_vqv_clip(ScaleKind::NonUniform);
            scaled_track_list.set_playback_scale(playback_scale);

            // The same clip without a playback scale: the precision and the threshold are in the units of the clip
            let mut track_list = make_vqv_clip(ScaleKind::NonUniform);
            for track in track_list.tracks_mut() {
                track.transform_desc_mut().unwrap().precision = PRECISION / playback_scale;
            }

            let mut scaled_settings = CompressionSettings::default_settings();
            scaled_settings.transform_runtime_type = runtime_type;
            scaled_settings.keyframe_stripping.threshold = keyframe_stripping_threshold;

            let mut settings = scaled_settings;
            settings.keyframe_stripping.threshold = keyframe_stripping_threshold / playback_scale;

            let scaled_tracks = compress(
                &scaled_track_list,
                &scaled_settings,
                base_track_list_ref,
                additive_format,
            );
            let tracks = compress(&track_list, &settings, base_track_list_ref, additive_format);

            // Compression makes the same decisions
            assert_eq!(
                tracks_of(&scaled_tracks).size(),
                tracks_of(&tracks).size(),
                "same size"
            );
            assert_eq!(
                tracks_of(&scaled_tracks).hash(),
                tracks_of(&tracks).hash(),
                "same hash"
            );

            // The error at playback is the error in the units of the clip multiplied by the playback scale
            let scaled_error = measure_error(
                &scaled_track_list,
                &scaled_tracks,
                &scaled_settings,
                base_track_list_ref,
                additive_format,
            );
            let error = measure_error(
                &track_list,
                &tracks,
                &settings,
                base_track_list_ref,
                additive_format,
            );
            assert!(
                (scaled_error - error * playback_scale).abs() <= 0.0,
                "{runtime_type:?} {additive_format:?} {playback_scale}: {scaled_error} vs {error}"
            );
        }
    }
}

#[test]
fn the_error_between_two_raw_track_arrays_uses_the_playback_scale() {
    let mut track_list0 = make_vqv_clip(ScaleKind::NonUniform);
    let mut track_list1 = make_vqv_clip(ScaleKind::NonUniform);

    // Move one sample a little
    let sample = &mut track_list1
        .track_mut(NUM_TRANSFORMS - 1)
        .vqvf_samples_mut()
        .unwrap()[(NUM_SAMPLES / 2) as usize];
    sample.translation = sample.translation + Vector4f::new(0.01, 0.0, 0.0, 0.0);

    let settings = CompressionSettings::default_settings();
    let error = raw_compression_error(&track_list0, &track_list1, &settings);
    assert!(error.error > 0.0, "an error");

    track_list0.set_playback_scale(2.0);
    track_list1.set_playback_scale(2.0);
    let scaled_error = raw_compression_error(&track_list0, &track_list1, &settings);
    assert!(
        (scaled_error.error - error.error * 2.0).abs() <= 0.0,
        "the error is scaled"
    );
    assert_eq!(scaled_error.index, error.index, "same index");
}

#[test]
fn the_constant_translation_test_uses_the_scale_of_the_parent() {
    // A chain of three transforms. The root has a large constant scale, for example from a conversion of units.
    // The translation of the child moves by less than the precision in local space, and by much more in object space.
    let root_scale = 100.0;
    let translation_delta = 0.004;
    let precision = 0.01;

    let num_transforms = 3;
    let track_list = TrackArray::from_tracks(
        (0..num_transforms)
            .map(|transform_index| {
                let desc = TrackDescTransform {
                    output_index: transform_index,
                    parent_index: if transform_index == 0 {
                        INVALID_TRACK_INDEX
                    } else {
                        transform_index - 1
                    },
                    precision,
                    shell_distance: 3.0,
                    ..TrackDescTransform::default()
                };
                let samples = (0..NUM_SAMPLES)
                    .map(|sample_index| {
                        let alpha = sample_index as f32 / (NUM_SAMPLES - 1) as f32;
                        let mut transform = Vqvf::identity();
                        if transform_index == 0 {
                            transform.scale = Vector4f::splat(root_scale);
                        } else if transform_index == 1 {
                            transform.translation = Vector4f::new(
                                10.0 + translation_delta * (alpha * 6.0).sin(),
                                0.0,
                                0.0,
                                0.0,
                            );
                        } else {
                            transform.translation = Vector4f::new(0.0, 10.0, 0.0, 0.0);
                        }
                        transform
                    })
                    .collect();
                Track::new_vqvf(desc, samples, SAMPLE_RATE)
            })
            .collect(),
    );

    let settings = CompressionSettings::default_settings();
    let tracks = compress(&track_list, &settings, None, AdditiveClipFormat::None);

    // Before the fix, the translation of the child was constant and the error was about 'root_scale * translation_delta'
    let error = measure_error(
        &track_list,
        &tracks,
        &settings,
        None,
        AdditiveClipFormat::None,
    );
    assert!(error <= precision, "error {error}");
}

/// A transform of a small clip for the tests of the constant sub-track test:
/// (parent index, precision, shell distance, transform, noise angle around Z in radians)
type ConstantTestTransform = (u32, f32, f32, Vqvf, f32);

fn make_constant_test_clip(transforms: &[ConstantTestTransform]) -> TrackArray {
    TrackArray::from_tracks(
        transforms
            .iter()
            .enumerate()
            .map(
                |(
                    transform_index,
                    &(parent_index, precision, shell_distance, transform, noise_angle),
                )| {
                    let desc = TrackDescTransform {
                        output_index: transform_index as u32,
                        parent_index,
                        precision,
                        shell_distance,
                        ..TrackDescTransform::default()
                    };
                    let samples = (0..NUM_SAMPLES)
                        .map(|sample_index| {
                            let alpha = sample_index as f32 / (NUM_SAMPLES - 1) as f32;
                            let noise = quat_around_z(noise_angle * (alpha * 9.0).sin());
                            let mut sample = transform;
                            sample.rotation = quat_normalize(quat_mul(sample.rotation, noise));
                            sample
                        })
                        .collect();
                    Track::new_vqvf(desc, samples, SAMPLE_RATE)
                },
            )
            .collect(),
    )
}

/// `acl_impl::debug_track_writer` for transforms: default sub-tracks are skipped, they keep the default values
struct VqvWriter {
    transforms: Vec<Vqvf>,
}

impl VqvWriter {
    fn new(num_tracks: u32) -> Self {
        Self {
            transforms: vec![Vqvf::identity(); num_tracks as usize],
        }
    }

    fn initialize_with_defaults(&mut self, tracks: &TrackArray) {
        for track in tracks.tracks() {
            let desc = track.transform_desc().unwrap();
            if desc.output_index != INVALID_TRACK_INDEX {
                self.transforms[desc.output_index as usize] = desc.default_value;
            }
        }
    }
}

impl TrackWriter for VqvWriter {
    const DEFAULT_ROTATION_MODE: DefaultSubTrackMode = DefaultSubTrackMode::Skipped;
    const DEFAULT_TRANSLATION_MODE: DefaultSubTrackMode = DefaultSubTrackMode::Skipped;
    const DEFAULT_SCALE_MODE: DefaultSubTrackMode = DefaultSubTrackMode::Skipped;

    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        self.transforms[track_index as usize].rotation = rotation;
    }
    fn write_translation(&mut self, track_index: u32, translation: Vector4f) {
        self.transforms[track_index as usize].translation = translation;
    }
    fn write_scale(&mut self, track_index: u32, scale: Vector4f) {
        self.transforms[track_index as usize].scale = scale;
    }
}

/// Decompresses each sample of the first `num_transforms` tracks
fn decompress_constant_test_clip(
    tracks: &AlignedBuffer,
    raw_track_list: &TrackArray,
    num_transforms: u32,
) -> TrackArray {
    let mut context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
    context.initialize(tracks_of(tracks)).unwrap();

    let mut writer = VqvWriter::new(raw_track_list.num_tracks());
    let mut samples = vec![Vec::new(); num_transforms as usize];
    for sample_index in 0..NUM_SAMPLES {
        writer.initialize_with_defaults(raw_track_list);
        context.seek(
            sample_index as f32 / SAMPLE_RATE,
            SampleRoundingPolicy::Nearest,
        );
        context.decompress_tracks(&mut writer);
        for (transform_index, samples) in samples.iter_mut().enumerate() {
            samples.push(writer.transforms[transform_index]);
        }
    }

    TrackArray::from_tracks(
        samples
            .into_iter()
            .enumerate()
            .map(|(transform_index, samples)| {
                let desc = *raw_track_list
                    .track(transform_index as u32)
                    .transform_desc()
                    .unwrap();
                Track::new_vqvf(desc, samples, SAMPLE_RATE)
            })
            .collect(),
    )
}

/// Copies the first `num_transforms` tracks
fn copy_constant_test_clip(track_list: &TrackArray, num_transforms: u32) -> TrackArray {
    TrackArray::from_tracks(track_list.tracks()[..num_transforms as usize].to_vec())
}

#[test]
fn the_constant_rotation_test_uses_the_scale_of_the_transform_one_time() {
    // The rotation of the transform with a small scale moves by 3x the precision on the child shell.
    // Before the fix, the scale of the transform applied two times and the rotation was constant.
    let precision = 0.01;
    let none = INVALID_TRACK_INDEX;

    for scale in [0.01, 0.1, 1.0, 2.0] {
        let noise_angle = (3.0 * precision) / (13.0 * scale);
        let transforms = [
            (none, precision, 3.0, Vqvf::identity(), 0.0),
            (
                0,
                precision,
                3.0,
                vqv(Quatf::identity(), [0.0; 3], [scale; 3]),
                noise_angle,
            ),
            (
                1,
                precision,
                3.0,
                vqv(Quatf::identity(), [0.0, 10.0, 0.0], [1.0; 3]),
                0.0,
            ),
        ];

        let track_list = make_constant_test_clip(&transforms);

        let settings = CompressionSettings::default_settings();
        let tracks = compress(&track_list, &settings, None, AdditiveClipFormat::None);

        let error = measure_error(
            &track_list,
            &tracks,
            &settings,
            None,
            AdditiveClipFormat::None,
        );
        assert!(error <= precision, "scale {scale}: error {error}");
    }
}

#[test]
fn the_constant_test_uses_the_smallest_precision_of_the_descendants() {
    // Two children of the transform with the noise: a near child with a small precision and a far child.
    // The far child is dominant. Before the fix, its precision applied to the near child.
    // The transform with the noise has a small shell: the error of the first three tracks is the error of the near child.
    let near_precision = 0.001;
    let far_precision = 0.01;
    let noise_angle = (0.8 * far_precision) / 23.0;
    let none = INVALID_TRACK_INDEX;

    let transforms = [
        (none, far_precision, 0.001, Vqvf::identity(), 0.0),
        (0, far_precision, 0.001, Vqvf::identity(), noise_angle),
        (
            1,
            near_precision,
            3.0,
            vqv(Quatf::identity(), [1.0, 0.0, 0.0], [1.0; 3]),
            0.0,
        ),
        (
            1,
            far_precision,
            3.0,
            vqv(Quatf::identity(), [20.0, 0.0, 0.0], [1.0; 3]),
            0.0,
        ),
    ];

    let track_list = make_constant_test_clip(&transforms);

    let settings = CompressionSettings::default_settings();
    let tracks = compress(&track_list, &settings, None, AdditiveClipFormat::None);

    let error = measure_error(
        &track_list,
        &tracks,
        &settings,
        None,
        AdditiveClipFormat::None,
    );
    assert!(error <= far_precision, "error {error}");

    // Without the far child
    let raw_near_track_list = copy_constant_test_clip(&track_list, 3);
    let lossy_near_track_list = decompress_constant_test_clip(&tracks, &track_list, 3);
    let near_error = raw_compression_error(&raw_near_track_list, &lossy_near_track_list, &settings);
    assert!(
        near_error.error <= near_precision,
        "near error {}",
        near_error.error
    );
}

#[test]
fn the_constant_test_bounds_a_non_uniform_scale_with_a_rotation() {
    // A rotation between two non-uniform scales: the true stretch is 10x the product of the scales per component.
    // Before the fix, the shell used the product per component and the root rotation was constant.
    let precision = 0.01;
    let noise_angle = (5.0 * precision) / 400.0;
    let rotation = quat_around_z(FRAC_PI_2);
    let none = INVALID_TRACK_INDEX;

    let transforms = [
        (none, precision, 3.0, Vqvf::identity(), noise_angle),
        (
            0,
            precision,
            3.0,
            vqv(Quatf::identity(), [0.0; 3], [1.0, 10.0, 1.0]),
            0.0,
        ),
        (
            1,
            precision,
            3.0,
            vqv(rotation, [0.0; 3], [10.0, 1.0, 1.0]),
            0.0,
        ),
        (
            2,
            precision,
            3.0,
            vqv(Quatf::identity(), [1.0, 0.0, 0.0], [1.0; 3]),
            0.0,
        ),
    ];

    let track_list = make_constant_test_clip(&transforms);

    for runtime_type in [
        TransformRuntimeType::Automatic,
        TransformRuntimeType::Matrix3x4f,
    ] {
        let mut settings = CompressionSettings::default_settings();
        settings.transform_runtime_type = runtime_type;

        let tracks = compress(&track_list, &settings, None, AdditiveClipFormat::None);

        let error = measure_error(
            &track_list,
            &tracks,
            &settings,
            None,
            AdditiveClipFormat::None,
        );
        assert!(error <= precision, "{runtime_type:?}: error {error}");
    }
}

#[test]
fn the_bit_rate_search_uses_the_raw_value_of_a_stripped_track() {
    // The root is stripped and has a constant rotation with W near 0. Its children are far from it.
    // The compressed rotation rebuilds W from [xyz]: W becomes about 2.0E-4 and the error on the children is about 0.1.
    // The runtime does not decompress a stripped track, and calculate_compression_error uses its raw value.
    // Before the fix, the bit rate search used the rebuilt W: it measured an error that no bit rate removes,
    // and it selected higher bit rates: the compressed size was 88% larger than with an identity root.
    // With the raw value, the rotation of the root does not change the bit rates of its children.
    let precision = 0.01;
    let noise_angle = 0.05;
    let none = INVALID_TRACK_INDEX;

    let root_rotations = [
        Quatf::identity(),
        Quatf::new(-4.3E-17, FRAC_1_SQRT_2, -FRAC_1_SQRT_2, 4.3E-17),
    ];

    let mut compressed_sizes = [0_u32; 2];
    for (rotation_index, root_rotation) in root_rotations.into_iter().enumerate() {
        let transforms = [
            (
                none,
                precision,
                3.0,
                vqv(root_rotation, [0.0; 3], [1.0; 3]),
                0.0,
            ),
            (
                0,
                precision,
                3.0,
                vqv(Quatf::identity(), [0.0, 250.0, 0.0], [1.0; 3]),
                noise_angle,
            ),
            (
                1,
                precision,
                3.0,
                vqv(Quatf::identity(), [0.0, 30.0, 0.0], [1.0; 3]),
                noise_angle,
            ),
            (
                2,
                precision,
                3.0,
                vqv(Quatf::identity(), [0.0, 40.0, 0.0], [1.0; 3]),
                noise_angle,
            ),
        ];

        let mut track_list = make_constant_test_clip(&transforms);

        // Strip the root
        track_list
            .track_mut(0)
            .transform_desc_mut()
            .unwrap()
            .output_index = INVALID_TRACK_INDEX;
        for transform_index in 1..4 {
            track_list
                .track_mut(transform_index)
                .transform_desc_mut()
                .unwrap()
                .output_index = transform_index - 1;
        }

        let settings = CompressionSettings::default_settings();
        let tracks = compress(&track_list, &settings, None, AdditiveClipFormat::None);

        let error = measure_error(
            &track_list,
            &tracks,
            &settings,
            None,
            AdditiveClipFormat::None,
        );
        assert!(
            error <= precision,
            "root rotation {rotation_index}: error {error}"
        );

        compressed_sizes[rotation_index] = tracks_of(&tracks).size();
    }

    // The float rounding of the object space transforms can change a bit rate
    assert!(
        compressed_sizes[1] as f32 <= compressed_sizes[0] as f32 * 1.05,
        "sizes {compressed_sizes:?}"
    );
}

/// Measures the max object space error over integer frames and midpoints (s + 0.5).
/// When `override_parent_scale` > 0.0, replaces the parent scale during object space evaluation
/// to simulate a cross-blend with a clip where the prop is visible.
fn measure_midpoint_error(
    raw_tracks: &TrackArray,
    compressed: &AlignedBuffer,
    override_parent_scale: f32,
) -> f32 {
    let mut ctx = DecompressionContext::<DefaultTransformDecompressionSettings>::new();
    ctx.initialize(tracks_of(compressed)).unwrap();

    let num_tracks = raw_tracks.num_tracks() as usize;
    let num_samples = raw_tracks.num_samples_per_track();
    let sample_rate = raw_tracks.sample_rate();

    let mut lossy_writer = VqvWriter::new(num_tracks as u32);
    let mut raw_local = vec![Vqvf::identity(); num_tracks];
    let mut raw_obj = vec![Vqvf::identity(); num_tracks];
    let mut lossy_obj = vec![Vqvf::identity(); num_tracks];

    let mut worst = 0.0_f32;
    let num_steps = (num_samples * 2) - 1;
    for step in 0..num_steps {
        let idx0 = step / 2;
        let idx1 = if step % 2 == 0 || idx0 + 1 >= num_samples {
            idx0
        } else {
            idx0 + 1
        };
        let alpha = if step % 2 == 0 { 0.0 } else { 0.5 };
        let sample_time = (idx0 as f32 + alpha) / sample_rate;

        for (i, local) in raw_local.iter_mut().enumerate() {
            let samples = raw_tracks.track(i as u32).vqvf_samples().unwrap();
            let s0 = samples[idx0 as usize];
            let s1 = samples[idx1 as usize];
            local.rotation = quat_lerp(s0.rotation, s1.rotation, alpha);
            local.translation = vector_lerp(s0.translation, s1.translation, alpha);
            local.scale = vector_lerp(s0.scale, s1.scale, alpha);
        }

        lossy_writer.initialize_with_defaults(raw_tracks);
        ctx.seek(sample_time, SampleRoundingPolicy::None);
        ctx.decompress_tracks(&mut lossy_writer);

        let lossy_local = &mut lossy_writer.transforms;
        if override_parent_scale > 0.0 {
            let scale_override = Vector4f::splat(override_parent_scale);
            raw_local[0].scale = scale_override;
            lossy_local[0].scale = scale_override;
        }

        for i in 0..num_tracks {
            let parent = raw_tracks
                .track(i as u32)
                .transform_desc()
                .unwrap()
                .parent_index;
            if parent == INVALID_TRACK_INDEX {
                raw_obj[i] = raw_local[i];
                lossy_obj[i] = lossy_local[i];
            } else {
                raw_obj[i] = vqv_mul(&raw_local[i], &raw_obj[parent as usize]);
                lossy_obj[i] = vqv_mul(&lossy_local[i], &lossy_obj[parent as usize]);
            }
        }

        for i in 0..num_tracks {
            let d = raw_tracks
                .track(i as u32)
                .transform_desc()
                .unwrap()
                .shell_distance;
            let pts = [
                Vector4f::new(d, 0.0, 0.0, 0.0),
                Vector4f::new(0.0, d, 0.0, 0.0),
                Vector4f::new(0.0, 0.0, d, 0.0),
            ];
            for pt in pts {
                let p0 = vqv_mul_point3(pt, &raw_obj[i]);
                let p1 = vqv_mul_point3(pt, &lossy_obj[i]);
                worst = worst.max(vector_distance3(p0, p1));
            }
        }
    }
    worst
}

/// A parent and a child of `samples` samples each
fn make_prop_clip(precision: f32, parent: Vec<Vqvf>, child: Vec<Vqvf>) -> TrackArray {
    let parent_desc = TrackDescTransform {
        output_index: 0,
        parent_index: INVALID_TRACK_INDEX,
        precision,
        shell_distance: 3.0,
        ..TrackDescTransform::default()
    };
    let child_desc = TrackDescTransform {
        output_index: 1,
        parent_index: 0,
        precision,
        shell_distance: 3.0,
        ..TrackDescTransform::default()
    };
    TrackArray::from_tracks(vec![
        Track::new_vqvf(parent_desc, parent, SAMPLE_RATE),
        Track::new_vqvf(child_desc, child, SAMPLE_RATE),
    ])
}

#[test]
fn small_and_zero_scales_do_not_hide_errors_between_frames_or_during_cross_blends() {
    let precision = 0.01;
    let runtime_types = [
        TransformRuntimeType::Automatic,
        TransformRuntimeType::Matrix3x4f,
    ];
    let identity = Quatf::identity();

    // Case 1: Visible at frames 0..7 (child at 5.0), hidden at frames 8..15 (scale 0.0, child at 125.0).
    // Tests compact_constant_streams without pre-process.
    {
        let hidden = |s: u32| s >= 8;
        let tracks = make_prop_clip(
            precision,
            (0..16)
                .map(|s| vqv(identity, [0.0; 3], [if hidden(s) { 0.0 } else { 1.0 }; 3]))
                .collect(),
            (0..16)
                .map(|s| {
                    vqv(
                        identity,
                        [if hidden(s) { 125.0 } else { 5.0 }, 0.0, 0.0],
                        [1.0; 3],
                    )
                })
                .collect(),
        );

        for runtime_type in runtime_types {
            let mut settings = CompressionSettings::default_settings();
            settings.transform_runtime_type = runtime_type;

            let compressed = compress(&tracks, &settings, None, AdditiveClipFormat::None);
            let error = measure_midpoint_error(&tracks, &compressed, 0.0);
            assert!(error <= precision, "case 1 {runtime_type:?}: error {error}");
        }
    }

    // Case 2: Two segments: segment 0 (0..15) is hidden (scale 0.0 or 1e-4, child moves 0..120),
    // segment 1 (16..31) is visible (scale 1.0, child moves 0..10).
    // Tests quantization bit rate search (prevents bit rate 0 on segment 0).
    for hidden_scale in [0.0, 1.0E-4] {
        let hidden = |s: u32| s < 16;
        let tracks = make_prop_clip(
            precision,
            (0..32)
                .map(|s| {
                    vqv(
                        identity,
                        [0.0; 3],
                        [if hidden(s) { hidden_scale } else { 1.0 }; 3],
                    )
                })
                .collect(),
            (0..32)
                .map(|s| {
                    let x = if hidden(s) {
                        (s as f32 / 15.0) * 120.0
                    } else {
                        ((s - 16) as f32 / 15.0) * 10.0
                    };
                    vqv(identity, [x, 0.0, 0.0], [1.0; 3])
                })
                .collect(),
        );

        for runtime_type in runtime_types {
            let mut settings = CompressionSettings::default_settings();
            settings.transform_runtime_type = runtime_type;

            let compressed = compress(&tracks, &settings, None, AdditiveClipFormat::None);
            let error = measure_midpoint_error(&tracks, &compressed, 0.0);
            assert!(
                error <= precision,
                "case 2 {hidden_scale} {runtime_type:?}: error {error}"
            );
        }
    }

    // Case 3: Permanently hidden prop (scale 1e-4 on all 32 frames, child moves non-linearly).
    // Tests cross-blend safety with parent scale overridden to 1.0, and tests keyframe stripping.
    {
        let tracks = make_prop_clip(
            precision,
            (0..32)
                .map(|_| vqv(identity, [0.0; 3], [1.0E-4; 3]))
                .collect(),
            (0..32)
                .map(|s| {
                    let angle = s as f32 * 0.25;
                    vqv(identity, [50.0 * angle.sin(), 0.0, 0.0], [1.0; 3])
                })
                .collect(),
        );

        let mut settings = CompressionSettings::default_settings();
        settings.keyframe_stripping.threshold = precision;

        let compressed = compress(&tracks, &settings, None, AdditiveClipFormat::None);
        let error = measure_midpoint_error(&tracks, &compressed, 1.0);
        assert!(error <= precision, "case 3: error {error}");
    }

    // Case 4: Own scale transitions from 0.0 (frames 0..7, rotated) to 1.0 (frames 8..15, identity).
    // Tests own scale clamping during rotation quantization and compaction.
    {
        let rot = quat_around_z(1.0);
        let hidden = |s: u32| s < 8;
        let tracks = make_prop_clip(
            precision,
            (0..16)
                .map(|s| {
                    if hidden(s) {
                        vqv(rot, [0.0; 3], [0.0; 3])
                    } else {
                        vqv(identity, [0.0; 3], [1.0; 3])
                    }
                })
                .collect(),
            vec![Vqvf::identity(); 16],
        );

        let settings = CompressionSettings::default_settings();
        let compressed = compress(&tracks, &settings, None, AdditiveClipFormat::None);
        let error = measure_midpoint_error(&tracks, &compressed, 0.0);
        assert!(error <= precision, "case 4: error {error}");
    }
}

/// Port of "compression with the default error metric" (`test_transform_error_metrics.cpp`): animated rotation,
/// translation, and non-uniform scale, without a base and with an `additive1` base with scale.
#[test]
fn compression_with_the_default_error_metric() {
    const NUM_CHAIN_TRANSFORMS: u32 = 3;
    const NUM_CHAIN_SAMPLES: u32 = 20;

    let mut tracks = Vec::new();
    let mut base_tracks = Vec::new();
    for transform_index in 0..NUM_CHAIN_TRANSFORMS {
        let desc = make_desc(transform_index);
        let offset = transform_index as f32 * 0.3;
        let samples = (0..NUM_CHAIN_SAMPLES)
            .map(|sample_index| {
                let alpha = sample_index as f32 / (NUM_CHAIN_SAMPLES - 1) as f32;
                vqv(
                    quat_from_euler(alpha + offset, 0.5 * alpha, 0.2 + offset),
                    [1.0 + alpha, offset, 2.0 * alpha],
                    [1.0 + alpha, 1.5 - (0.5 * alpha), 0.8 + offset],
                )
            })
            .collect();
        tracks.push(Track::new_vqvf(desc, samples, SAMPLE_RATE));

        // A base pose with scale for the additive clip
        let base_offset = transform_index as f32 * 0.2;
        let base_transform = vqv(
            quat_from_euler(0.2, base_offset, 0.1),
            [0.5, 0.0, 0.2],
            [1.2, 0.9, 1.1],
        );
        base_tracks.push(Track::new_vqvf(desc, vec![base_transform], SAMPLE_RATE));
    }
    let track_list = TrackArray::from_tracks(tracks);
    let base_track_list = TrackArray::from_tracks(base_tracks);

    for additive_format in [AdditiveClipFormat::None, AdditiveClipFormat::Additive1] {
        let settings = CompressionSettings::default_settings();
        assert!(
            settings.is_valid().is_ok(),
            "the default settings are valid"
        );

        let base = (additive_format != AdditiveClipFormat::None).then_some(&base_track_list);
        let compressed = compress(&track_list, &settings, base, additive_format);

        // We measure the error as compression does with these settings
        let error = measure_error(&track_list, &compressed, &settings, base, additive_format);
        assert!(error >= 0.0, "{additive_format:?}: error {error}");
        assert!(error < 0.01, "{additive_format:?}: error {error}");
    }
}
