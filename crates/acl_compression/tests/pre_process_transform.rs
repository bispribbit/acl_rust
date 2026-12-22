// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/compression/test_pre_process_transform.cpp`.
//!
//! Rust has no overload of `calculate_compression_error` that compares two raw track lists. The double mutation
//! test measures the same error by converting the pre-processed tracks losslessly (`convert_track_list`) and
//! decompressing them.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::indexing_slicing,
    clippy::panic,
    reason = "test helpers, like the tests that clippy.toml allows to index and panic: a panic fails the test"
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
    CompressionSettings, PreProcessActions, PreProcessPrecisionPolicy, PreProcessSettings, Track,
    TrackArray, TrackDescTransform, TrackSamples, TransformBase, calculate_compression_error,
    convert_track_list, pre_process_track_list,
};
use acl_core::math::transform::{Vqf, Vqsf, Vqvf};
use acl_core::math::{Quatf, Vector4f};
use acl_core::{AlignedBuffer, CompressedTracks, INVALID_TRACK_INDEX, TrackType};
use acl_decompression::{AllFeaturesDecompressionSettings, DecompressionContext};

const NUM_TRANSFORMS: u32 = 4;
const NUM_SAMPLES: u32 = 10;
const SAMPLE_RATE: f32 = 30.0;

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

/// `rtm::quat_near_equal(lhs, rhs, 0.0)`
fn quat_equal(lhs: Quatf, rhs: Quatf) -> bool {
    lhs.to_array()
        .iter()
        .zip(rhs.to_array())
        .all(|(l, r)| (l - r).abs() <= 0.0)
}

/// `rtm::vector_all_near_equal3(lhs, rhs, 0.0)`
fn vector3_equal(lhs: Vector4f, rhs: Vector4f) -> bool {
    lhs.to_array()
        .iter()
        .zip(rhs.to_array())
        .take(3)
        .all(|(l, r)| (l - r).abs() <= 0.0)
}

fn vqv(rotation: Quatf, translation: [f32; 3], scale: [f32; 3]) -> Vqvf {
    Vqvf {
        rotation,
        translation: Vector4f::new(translation[0], translation[1], translation[2], 0.0),
        scale: Vector4f::new(scale[0], scale[1], scale[2], 0.0),
    }
}

fn make_desc(transform_index: u32) -> TrackDescTransform {
    TrackDescTransform {
        output_index: transform_index,
        parent_index: if transform_index == 0 {
            INVALID_TRACK_INDEX
        } else {
            transform_index - 1
        },
        precision: 0.001,
        shell_distance: 3.0,
        ..TrackDescTransform::default()
    }
}

// The rotation of each transform depends on its index:
//    - 0: W is 1.0 with small [xyz] components on the odd samples, animated on the even samples
//    - 1: W is -1.0 with small [xyz] components on each sample
//    - 2: W is 1.0 with large [xyz] components on each sample, the error exceeds the precision
//    - 3: animated
fn rotation(transform_index: u32, sample_index: u32) -> Quatf {
    let alpha = sample_index as f32 / (NUM_SAMPLES - 1) as f32;
    match transform_index {
        0 => {
            if !sample_index.is_multiple_of(2) {
                Quatf::new(1.0E-5, -2.0E-5, 1.0E-5, 1.0)
            } else {
                quat_from_euler(alpha, 0.5 * alpha, 0.2)
            }
        }
        1 => Quatf::new(-1.0E-5, 1.0E-5, 2.0E-5, -1.0),
        2 => Quatf::new(0.1, 0.0, 0.0, 1.0),
        _ => quat_from_euler(alpha + 0.3, 0.5 * alpha, 0.2),
    }
}

fn translation(transform_index: u32, sample_index: u32) -> Vector4f {
    let alpha = sample_index as f32 / (NUM_SAMPLES - 1) as f32;
    Vector4f::new(1.0 + alpha, transform_index as f32 * 0.3, 2.0 * alpha, 0.0)
}

/// Builds the tracks. The scale of each sample is the identity
fn make_tracks(track_type: TrackType) -> TrackArray {
    TrackArray::from_tracks(
        (0..NUM_TRANSFORMS)
            .map(|transform_index| {
                let samples = (0..NUM_SAMPLES).map(|sample_index| {
                    (
                        rotation(transform_index, sample_index),
                        translation(transform_index, sample_index),
                    )
                });
                let samples = match track_type {
                    TrackType::Vqf => TrackSamples::Vq(
                        samples
                            .map(|(rotation, translation)| Vqf {
                                rotation,
                                translation,
                            })
                            .collect(),
                    ),
                    TrackType::Vqsf => TrackSamples::Vqs(
                        samples
                            .map(|(rotation, translation)| Vqsf::new(rotation, translation, 1.0))
                            .collect(),
                    ),
                    _ => TrackSamples::Vqv(
                        samples
                            .map(|(rotation, translation)| Vqvf {
                                rotation,
                                translation,
                                scale: Vector4f::splat(1.0),
                            })
                            .collect(),
                    ),
                };
                Track::new_transform(make_desc(transform_index), samples, SAMPLE_RATE)
            })
            .collect(),
    )
}

/// The rotation and the translation of each sample of a track. A VQS sample has its scale in [w].
fn samples(track: &Track) -> Vec<(Quatf, Vector4f)> {
    match track.samples() {
        TrackSamples::Vq(samples) => samples
            .iter()
            .map(|s| (s.rotation, s.translation))
            .collect(),
        TrackSamples::Vqs(samples) => samples
            .iter()
            .map(|s| (s.rotation, s.translation_scale))
            .collect(),
        TrackSamples::Vqv(samples) => samples
            .iter()
            .map(|s| (s.rotation, s.translation))
            .collect(),
        _ => panic!("transform samples"),
    }
}

/// The raw samples of a track list before pre-processing
fn raw_samples(tracks: &TrackArray) -> Vec<Vec<(Quatf, Vector4f)>> {
    tracks.tracks().iter().map(samples).collect()
}

fn test_sanitize_identity_rotations(track_type: TrackType) {
    let mut settings = PreProcessSettings {
        actions: PreProcessActions::SANITIZE_IDENTITY_ROTATIONS,
        ..PreProcessSettings::default()
    };

    // With the lossless policy, the rotations do not change
    {
        let mut tracks = make_tracks(track_type);
        let raw = raw_samples(&tracks);

        settings.precision_policy = PreProcessPrecisionPolicy::Lossless;
        pre_process_track_list(&settings, &mut tracks).unwrap();

        for (track, raw) in tracks.tracks().iter().zip(&raw) {
            for (sample, raw) in samples(track).iter().zip(raw) {
                assert!(quat_equal(sample.0, raw.0), "the rotation does not change");
            }
        }
    }

    // With the lossy policy, the [xyz] components of a rotation with W = 1.0 or W = -1.0 become 0.0
    {
        let mut tracks = make_tracks(track_type);
        let raw = raw_samples(&tracks);

        settings.precision_policy = PreProcessPrecisionPolicy::Lossy;
        pre_process_track_list(&settings, &mut tracks).unwrap();

        let processed = raw_samples(&tracks);
        for sample_index in 0..NUM_SAMPLES as usize {
            // Transform 0: only the odd samples change
            let expected_rotation0 = if !sample_index.is_multiple_of(2) {
                Quatf::identity()
            } else {
                raw[0][sample_index].0
            };
            assert!(
                quat_equal(processed[0][sample_index].0, expected_rotation0),
                "transform 0"
            );

            // Transform 1: W keeps its sign
            assert!(
                quat_equal(
                    processed[1][sample_index].0,
                    Quatf::new(0.0, 0.0, 0.0, -1.0)
                ),
                "transform 1"
            );

            // Transform 2: the error exceeds the precision, the rotation does not change
            assert!(
                quat_equal(processed[2][sample_index].0, raw[2][sample_index].0),
                "transform 2"
            );

            // Transform 3: no rotation has W = 1.0
            assert!(
                quat_equal(processed[3][sample_index].0, raw[3][sample_index].0),
                "transform 3"
            );

            // The translations do not change
            for transform_index in 0..NUM_TRANSFORMS as usize {
                assert!(
                    vector3_equal(
                        processed[transform_index][sample_index].1,
                        raw[transform_index][sample_index].1
                    ),
                    "the translation does not change"
                );
            }
        }
    }
}

#[test]
fn pre_process_sanitize_identity_rotations_vqvf() {
    test_sanitize_identity_rotations(TrackType::Vqvf);
}

#[test]
fn pre_process_sanitize_identity_rotations_vqf() {
    test_sanitize_identity_rotations(TrackType::Vqf);
}

#[test]
fn pre_process_sanitize_identity_rotations_vqsf() {
    test_sanitize_identity_rotations(TrackType::Vqsf);
}

#[test]
fn pre_process_recommended_actions_sanitize_identity_rotations() {
    assert!(
        PreProcessActions::RECOMMENDED.contains(PreProcessActions::SANITIZE_IDENTITY_ROTATIONS),
        "recommended actions sanitize identity rotations"
    );
}

fn lossy(actions: PreProcessActions) -> PreProcessSettings<'static> {
    PreProcessSettings {
        actions,
        precision_policy: PreProcessPrecisionPolicy::Lossy,
        ..PreProcessSettings::default()
    }
}

fn sanitize_constant_and_default() -> PreProcessSettings<'static> {
    lossy(PreProcessActions::SANITIZE_CONSTANT_TRACKS | PreProcessActions::SANITIZE_DEFAULT_TRACKS)
}

/// A parent and a child track of two samples each.
fn make_two_track_clip(
    precision: f32,
    parent: [Vqvf; 2],
    child: [Vqvf; 2],
    child_default: Vqvf,
) -> TrackArray {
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
        default_value: child_default,
    };
    TrackArray::from_tracks(vec![
        Track::new_vqvf(parent_desc, parent.to_vec(), SAMPLE_RATE),
        Track::new_vqvf(child_desc, child.to_vec(), SAMPLE_RATE),
    ])
}

fn vqvf(tracks: &TrackArray, track_index: u32, sample_index: usize) -> Vqvf {
    tracks.track(track_index).vqvf_samples().unwrap()[sample_index]
}

#[test]
fn pre_process_lossy_actions_use_the_parent_object_transform() {
    let root_scale = 500.0;
    let precision = 0.01;

    let make_scaled_clip = |child_sample0: Vqvf, child_sample1: Vqvf, child_default: Vqvf| {
        let root_sample = vqv(Quatf::identity(), [0.0; 3], [root_scale; 3]);
        make_two_track_clip(
            precision,
            [root_sample, root_sample],
            [child_sample0, child_sample1],
            child_default,
        )
    };

    // sanitize_identity_rotations: small rotation with W = 1.0 is below precision in local space (~0.0019),
    // and far above precision in object space (~0.95) because of the root scale
    {
        let near_identity = Quatf::new(0.0001, 0.0, 0.0003, 1.0);
        let s0 = vqv(Quatf::identity(), [0.0; 3], [1.0; 3]);
        let s1 = vqv(near_identity, [0.0; 3], [1.0; 3]);
        let mut tracks = make_scaled_clip(s0, s1, Vqvf::identity());

        pre_process_track_list(
            &lossy(PreProcessActions::SANITIZE_IDENTITY_ROTATIONS),
            &mut tracks,
        )
        .unwrap();

        assert!(
            quat_equal(vqvf(&tracks, 1, 1).rotation, near_identity),
            "the rotation stays"
        );
    }

    // sanitize_constant_tracks: translation and rotation deltas are below precision in local space,
    // and far above precision in object space because of the root scale
    {
        let small_rot = quat_around_z(0.0003);
        let s0 = vqv(Quatf::identity(), [0.0; 3], [1.0; 3]);
        let s1 = vqv(small_rot, [0.004, 0.0, 0.0], [1.0, 1.001, 1.0]);
        let mut tracks = make_scaled_clip(s0, s1, Vqvf::identity());

        pre_process_track_list(
            &lossy(PreProcessActions::SANITIZE_CONSTANT_TRACKS),
            &mut tracks,
        )
        .unwrap();

        let sample = vqvf(&tracks, 1, 1);
        assert!(quat_equal(sample.rotation, small_rot), "rotation stays");
        assert!(
            vector3_equal(sample.translation, s1.translation),
            "translation stays"
        );
        assert!(vector3_equal(sample.scale, s1.scale), "scale stays");
    }

    // sanitize_default_tracks: constant offset from default is below precision in local space,
    // and far above precision in object space because of the root scale
    {
        let small_rot = quat_around_z(0.0003);
        let s = vqv(small_rot, [0.004, 0.0, 0.0], [1.001; 3]);
        let mut tracks = make_scaled_clip(s, s, Vqvf::identity());

        pre_process_track_list(
            &lossy(PreProcessActions::SANITIZE_DEFAULT_TRACKS),
            &mut tracks,
        )
        .unwrap();

        let sample = vqvf(&tracks, 1, 0);
        assert!(quat_equal(sample.rotation, small_rot), "rotation stays");
        assert!(
            vector3_equal(sample.translation, s.translation),
            "translation stays"
        );
        assert!(vector3_equal(sample.scale, s.scale), "scale stays");
    }

    // convert_transform_type to vqsf: non-uniform scale delta is below precision in local space,
    // and far above precision in object space because of the root scale
    {
        let s = vqv(Quatf::identity(), [0.0; 3], [1.0, 1.001, 1.0]);
        let mut tracks = make_scaled_clip(s, s, Vqvf::identity());

        let mut settings = lossy(PreProcessActions::CONVERT_TRANSFORM_TYPE);
        settings.transform_type = TrackType::Vqsf;
        pre_process_track_list(&settings, &mut tracks).unwrap();

        assert_eq!(tracks.track_type(), TrackType::Vqvf, "the clip stays vqvf");
    }
}

#[test]
fn pre_process_constant_and_default_sanitizers_do_not_double_mutate() {
    let precision = 0.01;

    // Track 0: sample 0 is 0.006 from default, sample 1 is 0.007 from sample 0 and 0.013 from default.
    // With both actions set, the sub-tracks must collapse to sample 0 (error 0.007), not to default (error 0.013).
    // Track 1: sample 0 is -0.007 from default, sample 1 is +0.007 from default (0.014 from sample 0).
    // Every sample is within precision of default, so the sub-tracks must collapse to default (error 0.007).
    let make_double_mutation_clip = || {
        TrackArray::from_tracks(
            (0..2_u32)
                .map(|track_index| {
                    let desc = TrackDescTransform {
                        output_index: track_index,
                        parent_index: INVALID_TRACK_INDEX,
                        precision,
                        shell_distance: 3.0,
                        default_value: Vqvf::identity(),
                    };
                    // Rotation error on sphere radius 3: angle * 3
                    // 0.002 rad -> 0.006 error from default; 0.0044 rad -> 0.0072 from sample 0, 0.0132 from default
                    let samples = if track_index == 0 {
                        vec![
                            vqv(quat_around_z(0.002), [0.006, 0.0, 0.0], [1.002; 3]),
                            vqv(quat_around_z(0.0044), [0.013, 0.0, 0.0], [1.0044; 3]),
                        ]
                    } else {
                        vec![
                            vqv(quat_around_z(-0.0022), [-0.007, 0.0, 0.0], [0.9978; 3]),
                            vqv(quat_around_z(0.0022), [0.007, 0.0, 0.0], [1.0022; 3]),
                        ]
                    };
                    Track::new_vqvf(desc, samples, SAMPLE_RATE)
                })
                .collect(),
        )
    };

    let raw_tracks = make_double_mutation_clip();
    let mut tracks = make_double_mutation_clip();

    pre_process_track_list(&sanitize_constant_and_default(), &mut tracks).unwrap();

    // Track 0 collapsed to sample 0, not to default
    let raw0 = vqvf(&raw_tracks, 0, 0);
    for sample_index in 0..2 {
        let sample = vqvf(&tracks, 0, sample_index);
        assert!(
            quat_equal(sample.rotation, raw0.rotation),
            "track 0 rotation"
        );
        assert!(
            vector3_equal(sample.translation, raw0.translation),
            "track 0 translation"
        );
        assert!(vector3_equal(sample.scale, raw0.scale), "track 0 scale");
    }

    // Track 1 collapsed to default
    let identity = Vqvf::identity();
    for sample_index in 0..2 {
        let sample = vqvf(&tracks, 1, sample_index);
        assert!(
            quat_equal(sample.rotation, identity.rotation),
            "track 1 rotation"
        );
        assert!(
            vector3_equal(sample.translation, identity.translation),
            "track 1 translation"
        );
        assert!(vector3_equal(sample.scale, identity.scale), "track 1 scale");
    }

    // Verify the total object space error stays within the precision for each sub-track
    // The pre-processed tracks are converted losslessly to measure the error against the raw tracks
    let comp_settings = CompressionSettings::default_settings();
    let bytes = convert_track_list(&tracks).unwrap();
    let buffer = AlignedBuffer::from_bytes(&bytes);
    let compressed = CompressedTracks::new(buffer.as_bytes(), true).unwrap();
    let mut context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
    context.initialize(compressed).unwrap();
    let err = calculate_compression_error(
        &raw_tracks,
        &mut context,
        &comp_settings,
        TransformBase::default(),
    )
    .unwrap();
    assert!(err.error <= 3.0 * precision, "error {}", err.error);
}

#[test]
fn pre_process_lossy_actions_clamp_small_and_zero_scales() {
    let precision = 0.01;

    let large_rot = quat_around_z(0.5);
    let child_moved = vqv(large_rot, [120.0, 0.0, 0.0], [2.0, 1.0, 1.0]);
    let identity = Vqvf::identity();

    // Parent transitions from zero (or near-zero) scale to 1.0:
    // the child differs from default only while hidden, and must not collapse to default or constant
    for hidden_scale in [0.0, 1.0E-4] {
        let p0 = vqv(Quatf::identity(), [0.0; 3], [hidden_scale; 3]);
        let mut tracks =
            make_two_track_clip(precision, [p0, identity], [child_moved, identity], identity);

        pre_process_track_list(&sanitize_constant_and_default(), &mut tracks).unwrap();

        let sample = vqvf(&tracks, 1, 0);
        assert!(
            quat_equal(sample.rotation, child_moved.rotation),
            "rotation"
        );
        assert!(
            vector3_equal(sample.translation, child_moved.translation),
            "translation"
        );
        assert!(vector3_equal(sample.scale, child_moved.scale), "scale");
    }

    // Parent has zero or near-zero scale on every frame (cross-blend safety):
    // the floor falls back to 1.0, so the child must not collapse
    for hidden_scale in [0.0, 1.0E-4] {
        let p = vqv(Quatf::identity(), [0.0; 3], [hidden_scale; 3]);
        let mut tracks = make_two_track_clip(precision, [p, p], [child_moved, identity], identity);

        pre_process_track_list(&sanitize_constant_and_default(), &mut tracks).unwrap();

        let sample = vqvf(&tracks, 1, 0);
        assert!(
            quat_equal(sample.rotation, child_moved.rotation),
            "rotation"
        );
        assert!(
            vector3_equal(sample.translation, child_moved.translation),
            "translation"
        );
        assert!(vector3_equal(sample.scale, child_moved.scale), "scale");
    }

    // Own scale transitions from 0.0 to 1.0:
    // own rotation differs from default only while hidden, and must not collapse
    {
        let p0 = vqv(large_rot, [0.0; 3], [0.0; 3]);
        let mut tracks =
            make_two_track_clip(precision, [p0, identity], [identity, identity], identity);

        pre_process_track_list(&sanitize_constant_and_default(), &mut tracks).unwrap();

        let sample = vqvf(&tracks, 0, 0);
        assert!(quat_equal(sample.rotation, large_rot), "rotation");
        assert!(vector3_equal(sample.scale, Vector4f::zero()), "zero scale");
    }

    // convert_transform_type to vqsf: child has non-uniform scale only while parent scale is 0.0,
    // so the clip must keep vqvf
    {
        let p0 = vqv(Quatf::identity(), [0.0; 3], [0.0; 3]);
        let c0 = vqv(Quatf::identity(), [0.0; 3], [2.0, 1.0, 1.0]);
        let mut tracks = make_two_track_clip(precision, [p0, identity], [c0, identity], identity);

        let mut settings = lossy(PreProcessActions::CONVERT_TRANSFORM_TYPE);
        settings.transform_type = TrackType::Vqsf;
        pre_process_track_list(&settings, &mut tracks).unwrap();

        assert_eq!(tracks.track_type(), TrackType::Vqvf, "the clip stays vqvf");
    }

    // Constant small parent scale (0.01, such as cm to m) is preserved:
    // a child with 0.5 local translation error has 0.005 object space error (below precision) and collapses
    {
        let p = vqv(Quatf::identity(), [0.0; 3], [0.01; 3]);
        let c0 = vqv(Quatf::identity(), [0.5, 0.0, 0.0], [1.0; 3]);
        let mut tracks = make_two_track_clip(precision, [p, p], [c0, identity], identity);

        pre_process_track_list(&sanitize_constant_and_default(), &mut tracks).unwrap();

        assert!(
            vector3_equal(vqvf(&tracks, 1, 0).translation, Vector4f::zero()),
            "collapsed translation"
        );
        assert!(
            vector3_equal(vqvf(&tracks, 1, 1).translation, Vector4f::zero()),
            "collapsed translation"
        );
    }
}
