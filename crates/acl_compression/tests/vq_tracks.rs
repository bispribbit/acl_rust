// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/compression/test_vq_tracks.cpp`.
//!
//! Rust has no typed track arrays (`track_array_vqf`), thus the part of "vqf pre-process transform type
//! conversion" that checks that a typed array cannot change its type is not ported; the check that the
//! target type must be a transform type is.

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
    AdditiveClipFormat, CompressionSettings, PreProcessActions, PreProcessPrecisionPolicy,
    PreProcessSettings, Track, TrackArray, TrackDescTransform, TrackSamples, TransformBase,
    TransformRuntimeType, calculate_compression_error, compress_track_list,
    compress_track_list_with_base, convert_to_track_array, convert_track_list,
    pre_process_track_list,
};
use acl_core::math::transform::{Vqf, Vqvf};
use acl_core::math::{Quatf, Vector4f};
use acl_core::{
    AlignedBuffer, CompressedTracks, CompressedTracksVersion, INVALID_TRACK_INDEX,
    SampleRoundingPolicy, TrackType,
};
use acl_decompression::{AllFeaturesDecompressionSettings, DecompressionContext, TrackWriter};

const NUM_TRANSFORMS: u32 = 4;
const NUM_SAMPLES: u32 = 20;
const SAMPLE_RATE: f32 = 30.0;

/// The size of the raw buffer header: the size and the hash.
const RAW_BUFFER_HEADER_SIZE: usize = 8;
/// The offset of the track type in the tracks header.
const TRACK_TYPE_OFFSET: usize = 15;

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

/// A chain of transforms with animated rotations and translations
fn vq_sample(transform_index: u32, sample_index: u32) -> Vqf {
    let alpha = sample_index as f32 / (NUM_SAMPLES - 1) as f32;
    let offset = transform_index as f32 * 0.3;
    Vqf {
        rotation: quat_from_euler(alpha + offset, 0.5 * alpha, 0.2 + offset),
        translation: Vector4f::new(1.0 + alpha, offset, 2.0 * alpha, 0.0),
    }
}

/// Builds the same clip as VQ tracks and as VQV tracks. The VQV tracks use `scale` for each sample.
fn make_clips(scale: f32) -> (TrackArray, TrackArray) {
    let mut vq_tracks = Vec::new();
    let mut vqv_tracks = Vec::new();
    for transform_index in 0..NUM_TRANSFORMS {
        let desc = make_desc(transform_index);
        // The default scale of the VQV tracks is the same as the scale of their samples
        let mut vqv_desc = desc;
        vqv_desc.default_value.scale = Vector4f::splat(scale);

        let samples: Vec<Vqf> = (0..NUM_SAMPLES)
            .map(|sample_index| vq_sample(transform_index, sample_index))
            .collect();
        let vqv_samples = samples
            .iter()
            .map(|sample| Vqvf {
                rotation: sample.rotation,
                translation: sample.translation,
                scale: Vector4f::splat(scale),
            })
            .collect();
        vq_tracks.push(Track::new_transform(
            desc,
            TrackSamples::Vq(samples),
            SAMPLE_RATE,
        ));
        vqv_tracks.push(Track::new_vqvf(vqv_desc, vqv_samples, SAMPLE_RATE));
    }
    (
        TrackArray::from_tracks(vq_tracks),
        TrackArray::from_tracks(vqv_tracks),
    )
}

/// A base pose with non-uniform scale for the additive clips
fn make_base() -> TrackArray {
    TrackArray::from_tracks(
        (0..NUM_TRANSFORMS)
            .map(|transform_index| {
                let base_offset = transform_index as f32 * 0.2;
                let base_transform = Vqvf {
                    rotation: quat_from_euler(0.2, base_offset, 0.1),
                    translation: Vector4f::new(0.5, 0.0, 0.2, 0.0),
                    scale: Vector4f::new(1.2, 0.9, 1.1, 0.0),
                };
                Track::new_vqvf(
                    make_desc(transform_index),
                    vec![base_transform],
                    SAMPLE_RATE,
                )
            })
            .collect(),
    )
}

/// A track writer for a pose without scale, it counts the scale writes
struct VqTrackWriter {
    poses: [Vqf; NUM_TRANSFORMS as usize],
    num_scale_writes: u32,
}

impl VqTrackWriter {
    fn new() -> Self {
        Self {
            poses: [Vqf::identity(); NUM_TRANSFORMS as usize],
            num_scale_writes: 0,
        }
    }
}

impl TrackWriter for VqTrackWriter {
    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        self.poses[track_index as usize].rotation = rotation;
    }
    fn write_translation(&mut self, track_index: u32, translation: Vector4f) {
        self.poses[track_index as usize].translation = translation;
    }
    fn write_scale(&mut self, _track_index: u32, _scale: Vector4f) {
        self.num_scale_writes += 1;
    }
}

fn compress(
    tracks: &TrackArray,
    base_tracks: Option<&TrackArray>,
    additive_format: AdditiveClipFormat,
) -> AlignedBuffer {
    let settings = CompressionSettings::default_settings();
    let bytes = base_tracks
        .map_or_else(
            || compress_track_list(tracks, &settings),
            |base_tracks| {
                compress_track_list_with_base(
                    tracks,
                    &settings,
                    TransformBase {
                        format: additive_format,
                        tracks: Some(base_tracks),
                        adapter: None,
                    },
                )
            },
        )
        .expect("compression succeeds");
    let buffer = AlignedBuffer::from_bytes(&bytes);
    CompressedTracks::new(buffer.as_bytes(), true).expect("the compressed tracks are valid");
    buffer
}

/// Compresses a clip as VQ and as VQV tracks, then compares the results
fn test_vq_compression(additive_format: AdditiveClipFormat) {
    let is_additive = additive_format != AdditiveClipFormat::None;

    // The VQV clip uses the scale that ACL uses for a VQ clip: 0.0 with additive1, 1.0 otherwise
    let scale = if additive_format == AdditiveClipFormat::Additive1 {
        0.0
    } else {
        1.0
    };

    let (vq_tracks, vqv_tracks) = make_clips(scale);
    let base_tracks = make_base();
    let base_tracks_ref = is_additive.then_some(&base_tracks);

    let vq_buffer = compress(&vq_tracks, base_tracks_ref, additive_format);
    let vqv_buffer = compress(&vqv_tracks, base_tracks_ref, additive_format);
    let vq_compressed = CompressedTracks::new(vq_buffer.as_bytes(), false).unwrap();
    let vqv_compressed = CompressedTracks::new(vqv_buffer.as_bytes(), false).unwrap();

    assert_eq!(vq_compressed.track_type(), TrackType::Vqf, "vq track type");
    assert_eq!(
        vqv_compressed.track_type(),
        TrackType::Vqvf,
        "vqv track type"
    );
    assert_eq!(
        vq_compressed.version(),
        CompressedTracksVersion::LATEST,
        "latest version"
    );
    assert_eq!(
        vq_compressed.default_scale(),
        scale as i32,
        "the default scale"
    );

    // The streams are the same, only the track type and the hash differ
    assert_eq!(vq_compressed.size(), vqv_compressed.size(), "same size");
    let vq_bytes = vq_buffer.as_bytes();
    let vqv_bytes = vqv_buffer.as_bytes();
    let size = vq_compressed.size() as usize;
    // The raw buffer header holds the size and the hash, we skip it
    let num_different_bytes = (RAW_BUFFER_HEADER_SIZE..size)
        .filter(|&offset| offset != TRACK_TYPE_OFFSET && vq_bytes[offset] != vqv_bytes[offset])
        .count();
    assert_eq!(num_different_bytes, 0, "the streams are the same");

    let mut vq_context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
    let mut vqv_context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
    vq_context.initialize(vq_compressed).unwrap();
    vqv_context.initialize(vqv_compressed).unwrap();

    let mut vq_writer = VqTrackWriter::new();
    let mut vqv_writer = VqTrackWriter::new();

    for sample_index in 0..NUM_SAMPLES {
        let sample_time = sample_index as f32 / SAMPLE_RATE;

        vq_context.seek(sample_time, SampleRoundingPolicy::Nearest);
        vq_context.decompress_tracks(&mut vq_writer);

        vqv_context.seek(sample_time, SampleRoundingPolicy::Nearest);
        vqv_context.decompress_tracks(&mut vqv_writer);

        for (vq_pose, vqv_pose) in vq_writer.poses.iter().zip(&vqv_writer.poses) {
            assert!(
                quat_equal(vq_pose.rotation, vqv_pose.rotation),
                "same rotation"
            );
            assert!(
                vector3_equal(vq_pose.translation, vqv_pose.translation),
                "same translation"
            );
        }

        // We also decompress one track at a time
        for transform_index in 0..NUM_TRANSFORMS {
            vq_context.decompress_track(transform_index, &mut vq_writer);
            vqv_context.decompress_track(transform_index, &mut vqv_writer);
        }
    }

    // A VQ clip has no scale: decompression does not write it
    assert_eq!(vq_writer.num_scale_writes, 0, "no scale writes with vqf");
    assert_ne!(vqv_writer.num_scale_writes, 0, "scale writes with vqvf");

    // The error is the same with both source types
    // We measure with the VQM runtime transform type for both source types
    let mut error_settings = CompressionSettings::default_settings();
    error_settings.transform_runtime_type = TransformRuntimeType::Vqmf;

    let transform_base = if is_additive {
        TransformBase {
            format: additive_format,
            tracks: Some(&base_tracks),
            adapter: None,
        }
    } else {
        TransformBase::default()
    };
    let vq_error =
        calculate_compression_error(&vq_tracks, &mut vq_context, &error_settings, transform_base)
            .unwrap();
    let vqv_error = calculate_compression_error(
        &vqv_tracks,
        &mut vqv_context,
        &error_settings,
        transform_base,
    )
    .unwrap();

    assert!(vq_error.error >= 0.0, "positive error");
    assert!(vq_error.error < 0.01, "small error");
    assert!(
        (vq_error.error - vqv_error.error).abs() <= 0.0,
        "same error"
    );
    assert_eq!(vq_error.index, vqv_error.index, "same index");
    assert!(
        (vq_error.sample_time - vqv_error.sample_time).abs() <= 0.0,
        "same sample time"
    );
}

#[test]
fn vqf_compression() {
    test_vq_compression(AdditiveClipFormat::None);
}

#[test]
fn vqf_compression_with_additive0() {
    test_vq_compression(AdditiveClipFormat::Additive0);
}

#[test]
fn vqf_compression_with_additive1() {
    test_vq_compression(AdditiveClipFormat::Additive1);
}

fn vq_samples(track: &Track) -> &[Vqf] {
    match track.samples() {
        TrackSamples::Vq(samples) => samples,
        _ => panic!("vqf samples"),
    }
}

#[test]
fn vqf_raw_conversion() {
    let (vq_tracks, _) = make_clips(1.0);

    let bytes = convert_track_list(&vq_tracks).unwrap();
    let buffer = AlignedBuffer::from_bytes(&bytes);
    let compressed = CompressedTracks::new(buffer.as_bytes(), true).unwrap();
    assert_eq!(compressed.track_type(), TrackType::Vqf, "vqf track type");

    let tracks = convert_to_track_array(compressed).unwrap();
    assert_eq!(tracks.track_type(), TrackType::Vqf, "vqf track type");
    assert_eq!(tracks.num_tracks(), NUM_TRANSFORMS, "number of tracks");
    assert_eq!(
        tracks.num_samples_per_track(),
        NUM_SAMPLES,
        "number of samples"
    );

    for (track0, track1) in vq_tracks.tracks().iter().zip(tracks.tracks()) {
        let desc0 = track0.transform_desc().unwrap();
        let desc1 = track1.transform_desc().unwrap();
        assert_eq!(desc1.parent_index, desc0.parent_index, "parent index");
        assert!(
            (desc1.precision - desc0.precision).abs() <= 0.0,
            "precision"
        );
        assert!(
            (desc1.shell_distance - desc0.shell_distance).abs() <= 0.0,
            "shell distance"
        );

        // The raw format keeps each value
        for (sample0, sample1) in vq_samples(track0).iter().zip(vq_samples(track1)) {
            assert!(quat_equal(sample0.rotation, sample1.rotation), "rotation");
            assert!(
                vector3_equal(sample0.translation, sample1.translation),
                "translation"
            );
        }
    }
}

#[test]
fn vqf_pre_processing() {
    let (mut vq_tracks, mut vqv_tracks) = make_clips(1.0);

    // A constant rotation that differs by less than the precision
    for sample_index in 0..NUM_SAMPLES {
        let rotation = quat_from_euler(0.1 + sample_index as f32 * 1.0E-7, 0.2, 0.3);
        match vq_tracks.track_mut(0).samples_mut() {
            TrackSamples::Vq(samples) => samples[sample_index as usize].rotation = rotation,
            _ => panic!("vqf samples"),
        }
        vqv_tracks.track_mut(0).vqvf_samples_mut().unwrap()[sample_index as usize].rotation =
            rotation;
    }

    let settings = PreProcessSettings {
        actions: PreProcessActions::RECOMMENDED,
        precision_policy: PreProcessPrecisionPolicy::Lossy,
        ..PreProcessSettings::default()
    };

    pre_process_track_list(&settings, &mut vq_tracks).unwrap();
    pre_process_track_list(&settings, &mut vqv_tracks).unwrap();

    // Pre-processing gives the same rotations and translations with both source types
    for (vq_track, vqv_track) in vq_tracks.tracks().iter().zip(vqv_tracks.tracks()) {
        for (vq, vqv) in vq_samples(vq_track)
            .iter()
            .zip(vqv_track.vqvf_samples().unwrap())
        {
            assert!(quat_equal(vq.rotation, vqv.rotation), "same rotation");
            assert!(
                vector3_equal(vq.translation, vqv.translation),
                "same translation"
            );
        }
    }

    // The constant rotation is now exactly constant
    let samples = vq_samples(vq_tracks.track(0));
    for sample in &samples[1..] {
        assert!(
            quat_equal(sample.rotation, samples[0].rotation),
            "constant rotation"
        );
    }
}

#[test]
fn vqf_pre_process_transform_type_conversion() {
    let mut settings = PreProcessSettings {
        actions: PreProcessActions::CONVERT_TRANSFORM_TYPE,
        ..PreProcessSettings::default()
    };

    // Promotion: VQ -> VQV, the scale is the identity
    {
        let (mut tracks, vqv_tracks) = make_clips(1.0);
        settings.transform_type = TrackType::Vqvf;
        pre_process_track_list(&settings, &mut tracks).unwrap();
        assert_eq!(tracks.track_type(), TrackType::Vqvf, "promoted to vqvf");

        for (track, ref_track) in tracks.tracks().iter().zip(vqv_tracks.tracks()) {
            assert!(
                vector3_equal(
                    track.transform_desc().unwrap().default_value.scale,
                    Vector4f::splat(1.0)
                ),
                "identity default scale"
            );
            for (sample, ref_sample) in track
                .vqvf_samples()
                .unwrap()
                .iter()
                .zip(ref_track.vqvf_samples().unwrap())
            {
                assert!(
                    quat_equal(sample.rotation, ref_sample.rotation),
                    "same rotation"
                );
                assert!(
                    vector3_equal(sample.translation, ref_sample.translation),
                    "same translation"
                );
                assert!(
                    vector3_equal(sample.scale, Vector4f::splat(1.0)),
                    "identity scale"
                );
            }
        }
    }

    // Promotion of an additive1 clip: the identity scale is 0.0
    {
        let (mut tracks, _) = make_clips(0.0);
        let base_tracks = make_base();
        let mut additive_settings = settings;
        additive_settings.transform_type = TrackType::Vqvf;
        additive_settings.transform_base.tracks = Some(&base_tracks);
        additive_settings.transform_base.format = AdditiveClipFormat::Additive1;
        pre_process_track_list(&additive_settings, &mut tracks).unwrap();
        assert_eq!(tracks.track_type(), TrackType::Vqvf, "promoted to vqvf");

        let track = tracks.track(0);
        assert!(
            vector3_equal(track.vqvf_samples().unwrap()[0].scale, Vector4f::zero()),
            "zero scale"
        );
        assert!(
            vector3_equal(
                track.transform_desc().unwrap().default_value.scale,
                Vector4f::zero()
            ),
            "zero default scale"
        );
    }

    // Demotion: VQV -> VQ when the scale is exactly the identity
    {
        let (vq_tracks, mut tracks) = make_clips(1.0);
        settings.transform_type = TrackType::Vqf;
        settings.precision_policy = PreProcessPrecisionPolicy::Lossless;
        pre_process_track_list(&settings, &mut tracks).unwrap();
        assert_eq!(tracks.track_type(), TrackType::Vqf, "demoted to vqf");

        for (track, ref_track) in tracks.tracks().iter().zip(vq_tracks.tracks()) {
            for (sample, ref_sample) in vq_samples(track).iter().zip(vq_samples(ref_track)) {
                assert!(
                    quat_equal(sample.rotation, ref_sample.rotation),
                    "same rotation"
                );
                assert!(
                    vector3_equal(sample.translation, ref_sample.translation),
                    "same translation"
                );
            }
        }
    }

    // Demotion with a scale that is not exactly the identity
    for scale in [1.0 + 1.0E-6, 1.5] {
        let (_, mut vqv_tracks) = make_clips(1.0);

        // One sample of the leaf transform has a different scale
        vqv_tracks
            .track_mut(NUM_TRANSFORMS - 1)
            .vqvf_samples_mut()
            .unwrap()[(NUM_SAMPLES / 2) as usize]
            .scale = Vector4f::splat(scale);

        settings.transform_type = TrackType::Vqf;

        // With the lossless policy, the scale stays
        {
            let mut tracks = vqv_tracks.clone();
            settings.precision_policy = PreProcessPrecisionPolicy::Lossless;
            pre_process_track_list(&settings, &mut tracks).unwrap();
            assert_eq!(tracks.track_type(), TrackType::Vqvf, "the scale stays");
        }

        // With the lossy policy, the error metric decides
        {
            let mut tracks = vqv_tracks.clone();
            settings.precision_policy = PreProcessPrecisionPolicy::Lossy;
            pre_process_track_list(&settings, &mut tracks).unwrap();

            // A tiny scale change is within the precision, a large one is not
            let expected_type = if scale < 1.1 {
                TrackType::Vqf
            } else {
                TrackType::Vqvf
            };
            assert_eq!(tracks.track_type(), expected_type, "lossy demotion");
        }
    }

    // The type must be a transform type
    {
        let (_, mut tracks) = make_clips(1.0);
        settings.precision_policy = PreProcessPrecisionPolicy::Lossless;
        settings.transform_type = TrackType::Float3f;
        assert!(
            pre_process_track_list(&settings, &mut tracks).is_err(),
            "a scalar type is not valid"
        );
    }
}
