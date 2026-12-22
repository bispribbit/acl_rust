// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/compression/test_rotation_formats.cpp`.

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

use acl_compression::settings::rotation_format_from_name;
use acl_compression::{
    CompressionSettings, Track, TrackArray, TrackDescTransform, TransformBase,
    calculate_compression_error, compress_track_list,
};
use acl_core::math::transform::Vqvf;
use acl_core::math::{Quatf, Vector4f};
use acl_core::{
    AlignedBuffer, CompressedTracks, CompressedTracksVersion, INVALID_TRACK_INDEX, RotationFormat,
    RotationVariant, SampleRoundingPolicy,
};
use acl_decompression::{
    AllFeaturesDecompressionSettings, DecompressionContext, DecompressionSettings,
    DefaultSubTrackMode, DefaultTransformDecompressionSettings, TrackWriter,
};
use core::f32::consts::{FRAC_1_SQRT_2, PI, TAU};

#[test]
fn drop_largest_rotation_format_names_and_helpers() {
    for format in [
        RotationFormat::QuatfDropLargestFull,
        RotationFormat::QuatfDropLargestVariable,
    ] {
        assert_eq!(
            rotation_format_from_name(format.name().as_bytes()),
            Some(format),
            "the name parses"
        );
        assert_eq!(
            format.variant(),
            RotationVariant::QuatDropLargest,
            "drop largest variant"
        );
    }

    assert_eq!(
        RotationVariant::QuatDropLargest.highest_precision(),
        RotationFormat::QuatfDropLargestFull,
        "highest precision"
    );
    assert!(
        RotationFormat::QuatfDropLargestFull.is_full_precision(),
        "full precision"
    );
    assert!(
        !RotationFormat::QuatfDropLargestFull.is_variable(),
        "not variable"
    );
    assert!(
        RotationFormat::QuatfDropLargestVariable.is_variable(),
        "variable"
    );
    assert!(
        !RotationFormat::QuatfDropLargestVariable.is_full_precision(),
        "not full precision"
    );

    // The default settings use the drop largest format
    assert_eq!(
        CompressionSettings::default_settings().rotation_format,
        RotationFormat::QuatfDropLargestVariable,
        "default rotation format"
    );
    assert!(
        DefaultTransformDecompressionSettings::is_rotation_format_supported(
            RotationFormat::QuatfDropLargestVariable
        ),
        "the default decompression settings support it"
    );
}

const NUM_SAMPLES: u32 = 64; // More than one segment
const SAMPLE_RATE: f32 = 30.0;
const PRECISION: f32 = 0.01;

/// `rtm::quat_from_axis_angle`
fn quat_from_axis_angle(axis: [f32; 3], angle: f32) -> Quatf {
    let (s, c) = (angle * 0.5).sin_cos();
    Quatf::new(s * axis[0], s * axis[1], s * axis[2], c)
}

/// The rotation of a sample, each kind tests a case where W is small
fn test_rotation(rotation_kind: u32, sample_index: u32) -> Quatf {
    let alpha = sample_index as f32 / (NUM_SAMPLES - 1) as f32;
    match rotation_kind {
        // Animated: a full turn around Y, W crosses 0
        0 => quat_from_axis_angle([0.0, 1.0, 0.0], alpha * TAU),
        // Animated: a flip of 180 degrees in 3 samples inside a segment
        1 => {
            let flip_alpha = ((sample_index as f32 - 20.0) / 3.0).clamp(0.0, 1.0);
            let [x, y, z] = [1.0_f32, -0.4, 0.2];
            let inv_len = 1.0 / (x * x + y * y + z * z).sqrt();
            quat_from_axis_angle(
                [x * inv_len, y * inv_len, z * inv_len],
                0.3 + flip_alpha * PI,
            )
        }
        // Constant: a rotation of 180 degrees, W is near 0
        2 => {
            let q = [-4.3E-17_f32, FRAC_1_SQRT_2, -FRAC_1_SQRT_2, 4.3E-17];
            let inv_len = 1.0 / q.iter().map(|v| v * v).sum::<f32>().sqrt();
            Quatf::new(
                q[0] * inv_len,
                q[1] * inv_len,
                q[2] * inv_len,
                q[3] * inv_len,
            )
        }
        // Constant: W is the largest component
        3 => quat_from_axis_angle([0.0, 0.0, 1.0], 0.4),
        // Animated: a small rotation, W is the largest component
        _ => quat_from_axis_angle([1.0, 0.0, 0.0], 0.2 * (alpha * 7.0).sin()),
    }
}

fn make_rotation_test_clip() -> TrackArray {
    // The children are far from their parents: an error on a rotation becomes large
    let tracks = [
        (INVALID_TRACK_INDEX, Vector4f::zero(), 2),
        (0, Vector4f::new(0.0, 50.0, 0.0, 0.0), 0),
        (1, Vector4f::new(40.0, 0.0, 0.0, 0.0), 1),
        (2, Vector4f::new(0.0, 0.0, 30.0, 0.0), 3),
        (3, Vector4f::new(20.0, 0.0, 0.0, 0.0), 4),
    ];
    TrackArray::from_tracks(
        tracks
            .iter()
            .enumerate()
            .map(
                |(track_index, &(parent_index, translation, rotation_kind))| {
                    let desc = TrackDescTransform {
                        output_index: track_index as u32,
                        parent_index,
                        precision: PRECISION,
                        shell_distance: 3.0,
                        ..TrackDescTransform::default()
                    };
                    let samples = (0..NUM_SAMPLES)
                        .map(|sample_index| Vqvf {
                            rotation: test_rotation(rotation_kind, sample_index),
                            translation,
                            scale: Vector4f::splat(1.0),
                        })
                        .collect();
                    Track::new_vqvf(desc, samples, SAMPLE_RATE)
                },
            )
            .collect(),
    )
}

/// `acl_impl::debug_track_writer`: the rotations, default sub-tracks are skipped.
struct RotationWriter {
    rotations: Vec<Quatf>,
}

impl TrackWriter for RotationWriter {
    const DEFAULT_ROTATION_MODE: DefaultSubTrackMode = DefaultSubTrackMode::Skipped;
    const DEFAULT_TRANSLATION_MODE: DefaultSubTrackMode = DefaultSubTrackMode::Skipped;
    const DEFAULT_SCALE_MODE: DefaultSubTrackMode = DefaultSubTrackMode::Skipped;

    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        self.rotations[track_index as usize] = rotation;
    }
}

fn decompress_rotations<S: DecompressionSettings>(
    tracks: CompressedTracks<'_>,
    num_tracks: u32,
    per_track: bool,
) -> Vec<Quatf> {
    let mut context = DecompressionContext::<S>::new();
    context.initialize(tracks).unwrap();

    let mut writer = RotationWriter {
        rotations: vec![Quatf::identity(); num_tracks as usize],
    };
    let mut rotations = Vec::new();
    for sample_index in 0..NUM_SAMPLES {
        context.seek(
            sample_index as f32 / SAMPLE_RATE,
            SampleRoundingPolicy::Nearest,
        );
        if per_track {
            for track_index in 0..num_tracks {
                context.decompress_track(track_index, &mut writer);
            }
        } else {
            context.decompress_tracks(&mut writer);
        }
        rotations.extend_from_slice(&writer.rotations);
    }
    rotations
}

/// Returns the largest difference between the components of two rotations, q and -q are the same rotation
fn largest_difference(rotations0: &[Quatf], rotations1: &[Quatf]) -> f32 {
    let mut largest_difference = 0.0_f32;
    for (rotation0, rotation1) in rotations0.iter().zip(rotations1) {
        let rotation0 = rotation0.to_array();
        let mut rotation1 = rotation1.to_array();
        let dot: f32 = rotation0.iter().zip(rotation1).map(|(a, b)| a * b).sum();
        if dot < 0.0 {
            rotation1 = rotation1.map(|v| -v);
        }
        for (a, b) in rotation0.iter().zip(rotation1) {
            largest_difference = largest_difference.max((a - b).abs());
        }
    }
    largest_difference
}

#[test]
fn drop_largest_rotation_formats_compression() {
    let track_list = make_rotation_test_clip();
    let num_tracks = track_list.num_tracks();

    let formats = [
        RotationFormat::QuatfDropWFull,
        RotationFormat::QuatfDropWVariable,
        RotationFormat::QuatfDropLargestFull,
        RotationFormat::QuatfDropLargestVariable,
    ];

    let mut errors = [0.0_f32; 4];
    for (format_index, format) in formats.into_iter().enumerate() {
        let mut settings = CompressionSettings::default_settings();
        settings.rotation_format = format;

        let bytes = compress_track_list(&track_list, &settings).unwrap();
        let buffer = AlignedBuffer::from_bytes(&bytes);
        let tracks = CompressedTracks::new(buffer.as_bytes(), true).unwrap();
        assert_eq!(
            tracks.version(),
            CompressedTracksVersion::LATEST,
            "latest version"
        );

        let mut context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
        context.initialize(tracks).unwrap();

        errors[format_index] = calculate_compression_error(
            &track_list,
            &mut context,
            &settings,
            TransformBase::default(),
        )
        .unwrap()
        .error;

        // Each track and all the tracks give the same rotations, within the rounding of the code paths
        // With W near 0, the drop W formats rebuild W from 1 - (x^2 + y^2 + z^2): a rounding of the sum by one
        // float epsilon gives a W of sqrt(epsilon), about 3.5E-4. Each code path, and each compiler, rounds differently.
        let drops_w = format.variant() == RotationVariant::QuatDropW;
        let path_threshold = if drops_w { 1.0E-3 } else { 1.0E-5 };

        let rotations_all =
            decompress_rotations::<AllFeaturesDecompressionSettings>(tracks, num_tracks, false);
        let rotations_single =
            decompress_rotations::<AllFeaturesDecompressionSettings>(tracks, num_tracks, true);
        assert!(
            largest_difference(&rotations_all, &rotations_single) < path_threshold,
            "{}: each track and all tracks match",
            format.name()
        );

        // The default decompression settings support the default rotation format
        if format == RotationFormat::QuatfDropLargestVariable {
            let rotations_default = decompress_rotations::<DefaultTransformDecompressionSettings>(
                tracks, num_tracks, false,
            );
            assert!(
                largest_difference(&rotations_all, &rotations_default) < 1.0E-5,
                "the default settings match"
            );
        }
    }

    // With W near 0, the drop W formats cannot reach the precision
    assert!(errors[0] > PRECISION, "drop W full: {errors:?}");

    // The drop largest formats keep the precision
    assert!(errors[2] <= PRECISION, "drop largest full: {errors:?}");
    assert!(errors[3] <= PRECISION, "drop largest variable: {errors:?}");
}
