// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/compression/test_vqs_tracks.cpp`.
//!
//! Rust has no typed track arrays (`track_array_vqsf`), thus the part of "vqsf pre-process transform type
//! conversion" that checks that a typed array cannot change its type is not ported. The C++ static asserts
//! on `has_uniform_scale_writer` map to `TrackWriter::HAS_UNIFORM_SCALE_WRITER`.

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
use acl_core::math::transform::{Vqf, Vqsf, Vqvf};
use acl_core::math::{Quatf, Vector4f};
use acl_core::{
    AlignedBuffer, CompressedTracks, CompressedTracksVersion, INVALID_TRACK_INDEX,
    SampleRoundingPolicy, TrackType, VectorFormat,
};
use acl_decompression::{AllFeaturesDecompressionSettings, DecompressionContext, TrackWriter};

// 40 transforms give 10 groups of 4 scale sub-tracks
// 100 samples give more than one segment
const NUM_TRANSFORMS: u32 = 40;
const NUM_SAMPLES: u32 = 100;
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

/// `rtm::scalar_near_equal`
fn near_equal(lhs: f32, rhs: f32, threshold: f32) -> bool {
    (lhs - rhs).abs() <= threshold
}

/// `rtm::quat_near_equal(lhs, rhs, 0.0)`
fn quat_equal(lhs: Quatf, rhs: Quatf) -> bool {
    lhs.to_array()
        .iter()
        .zip(rhs.to_array())
        .all(|(&l, r)| near_equal(l, r, 0.0))
}

/// `rtm::vector_all_near_equal3`
fn vector3_near_equal(lhs: Vector4f, rhs: Vector4f, threshold: f32) -> bool {
    lhs.to_array()
        .iter()
        .zip(rhs.to_array())
        .take(3)
        .all(|(&l, r)| near_equal(l, r, threshold))
}

/// `rtm::vector_all_near_equal(lhs, rhs, 0.0)`
fn vector4_equal(lhs: Vector4f, rhs: Vector4f) -> bool {
    lhs.to_array()
        .iter()
        .zip(rhs.to_array())
        .all(|(&l, r)| near_equal(l, r, 0.0))
}

fn make_desc(transform_index: u32, default_scale: f32) -> TrackDescTransform {
    let mut desc = TrackDescTransform {
        output_index: transform_index,
        parent_index: if transform_index == 0 {
            INVALID_TRACK_INDEX
        } else {
            (transform_index - 1) / 2
        },
        precision: 0.001,
        shell_distance: 3.0,
        ..TrackDescTransform::default()
    };
    desc.default_value.scale = Vector4f::splat(default_scale);
    desc
}

// A tree of transforms with animated rotations and translations
// The uniform scale of each transform depends on its index:
//    - 0: animated
//    - 1: constant, not the default value
//    - 2: the default value
//    - 3: animated with a large range
fn uniform_scale(transform_index: u32, sample_index: u32, default_scale: f32) -> f32 {
    let alpha = sample_index as f32 / (NUM_SAMPLES - 1) as f32;
    match transform_index % 4 {
        0 => default_scale + 0.2 + 0.3 * (alpha * 6.0 + transform_index as f32).sin(),
        1 => default_scale + 0.3,
        2 => default_scale,
        _ => default_scale + 0.5 + 2.0 * alpha * alpha,
    }
}

fn vqs_sample(transform_index: u32, sample_index: u32, default_scale: f32) -> Vqsf {
    let alpha = sample_index as f32 / (NUM_SAMPLES - 1) as f32;
    let offset = transform_index as f32 * 0.1;
    Vqsf::new(
        quat_from_euler(alpha + offset, 0.5 * alpha, 0.2 + offset),
        Vector4f::new(1.0 + alpha, offset, 2.0 * alpha, 0.0),
        uniform_scale(transform_index, sample_index, default_scale),
    )
}

fn vqs_to_vqv(sample: &Vqsf) -> Vqvf {
    let [x, y, z, w] = sample.translation_scale.to_array();
    Vqvf {
        rotation: sample.rotation,
        translation: Vector4f::new(x, y, z, 0.0),
        scale: Vector4f::splat(w),
    }
}

/// Builds the same clip as VQS tracks and as VQV tracks. The VQV tracks have the uniform scale in [xyz].
fn make_clips(default_scale: f32) -> (TrackArray, TrackArray) {
    let mut vqs_tracks = Vec::new();
    let mut vqv_tracks = Vec::new();
    for transform_index in 0..NUM_TRANSFORMS {
        let desc = make_desc(transform_index, default_scale);
        let samples: Vec<Vqsf> = (0..NUM_SAMPLES)
            .map(|sample_index| vqs_sample(transform_index, sample_index, default_scale))
            .collect();
        let vqv_samples = samples.iter().map(vqs_to_vqv).collect();
        vqs_tracks.push(Track::new_transform(
            desc,
            TrackSamples::Vqs(samples),
            SAMPLE_RATE,
        ));
        vqv_tracks.push(Track::new_vqvf(desc, vqv_samples, SAMPLE_RATE));
    }
    (
        TrackArray::from_tracks(vqs_tracks),
        TrackArray::from_tracks(vqv_tracks),
    )
}

/// A base pose with non-uniform scale for the additive clips
fn make_base() -> TrackArray {
    TrackArray::from_tracks(
        (0..NUM_TRANSFORMS)
            .map(|transform_index| {
                let base_offset = transform_index as f32 * 0.05;
                let base_transform = Vqvf {
                    rotation: quat_from_euler(0.2, base_offset, 0.1),
                    translation: Vector4f::new(0.5, 0.0, 0.2, 0.0),
                    scale: Vector4f::new(1.2, 0.9, 1.1, 0.0),
                };
                Track::new_vqvf(
                    make_desc(transform_index, 1.0),
                    vec![base_transform],
                    SAMPLE_RATE,
                )
            })
            .collect(),
    )
}

/// A track writer with the uniform scale overload, it counts the scale writes of each kind
struct VqsTrackWriter {
    poses: Vec<Vqvf>,
    num_uniform_scale_writes: u32,
    num_vector_scale_writes: u32,
}

impl TrackWriter for VqsTrackWriter {
    const HAS_UNIFORM_SCALE_WRITER: bool = true;

    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        self.poses[track_index as usize].rotation = rotation;
    }
    fn write_translation(&mut self, track_index: u32, translation: Vector4f) {
        self.poses[track_index as usize].translation = translation;
    }
    fn write_scale(&mut self, track_index: u32, scale: Vector4f) {
        self.poses[track_index as usize].scale = scale;
        self.num_vector_scale_writes += 1;
    }
    fn write_uniform_scale(&mut self, track_index: u32, scale: f32) {
        self.poses[track_index as usize].scale = Vector4f::splat(scale);
        self.num_uniform_scale_writes += 1;
    }
}

/// A track writer without the uniform scale overload
struct VectorScaleTrackWriter {
    poses: Vec<Vqvf>,
    num_vector_scale_writes: u32,
}

impl TrackWriter for VectorScaleTrackWriter {
    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        self.poses[track_index as usize].rotation = rotation;
    }
    fn write_translation(&mut self, track_index: u32, translation: Vector4f) {
        self.poses[track_index as usize].translation = translation;
    }
    fn write_scale(&mut self, track_index: u32, scale: Vector4f) {
        self.poses[track_index as usize].scale = scale;
        self.num_vector_scale_writes += 1;
    }
}

struct DefaultWriter;
impl TrackWriter for DefaultWriter {}

const _: () = assert!(
    VqsTrackWriter::HAS_UNIFORM_SCALE_WRITER,
    "Expected the uniform scale overload"
);
const _: () = assert!(
    !VectorScaleTrackWriter::HAS_UNIFORM_SCALE_WRITER,
    "Expected no uniform scale overload"
);
const _: () = assert!(
    !DefaultWriter::HAS_UNIFORM_SCALE_WRITER,
    "Expected no uniform scale overload"
);

fn compress(
    tracks: &TrackArray,
    settings: &CompressionSettings,
    base_tracks: Option<&TrackArray>,
    additive_format: AdditiveClipFormat,
) -> AlignedBuffer {
    let bytes = base_tracks
        .map_or_else(
            || compress_track_list(tracks, settings),
            |base_tracks| {
                compress_track_list_with_base(
                    tracks,
                    settings,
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

fn check_same_pose(vqs_pose: &[Vqvf], vqv_pose: &[Vqvf]) {
    for (vqs_transform, vqv_transform) in vqs_pose.iter().zip(vqv_pose) {
        assert!(
            quat_equal(vqs_transform.rotation, vqv_transform.rotation),
            "same rotation"
        );
        assert!(
            vector3_near_equal(vqs_transform.translation, vqv_transform.translation, 0.0),
            "same translation"
        );

        // The VQV clip has a uniform scale and the VQS clip has the same value
        // A VQS clip unpacks one scale value, a VQV clip unpacks each component. On x86 with x87 math
        // (for example without SIMD), a component can keep more precision than a stored float.
        // Thus the values can be different by 1 ULP. The largest scale is 3.5: 1 ULP is 2.4E-7.
        let scale_threshold = 1.0E-6;
        assert!(
            vector3_near_equal(vqs_transform.scale, vqv_transform.scale, scale_threshold),
            "same scale"
        );
        assert!(
            vector3_near_equal(
                vqv_transform.scale,
                vqv_transform.scale.dup_x(),
                scale_threshold
            ),
            "uniform scale"
        );
    }
}

/// Compresses a clip as VQS and as VQV tracks, then compares the results
fn test_vqs_compression(settings: &CompressionSettings, additive_format: AdditiveClipFormat) {
    let is_additive = additive_format != AdditiveClipFormat::None;
    let default_scale = if additive_format == AdditiveClipFormat::Additive1 {
        0.0
    } else {
        1.0
    };

    let (vqs_tracks, vqv_tracks) = make_clips(default_scale);
    let base_tracks = make_base();
    let base_tracks_ref = is_additive.then_some(&base_tracks);

    // We compare the storage of VQS and VQV tracks: both use the same runtime transform type
    // Thus compression makes the same decisions for both. With 'automatic', VQS tracks would use 'vqsf'
    let mut vqm_settings = *settings;
    vqm_settings.transform_runtime_type = TransformRuntimeType::Vqmf;

    let vqs_buffer = compress(&vqs_tracks, &vqm_settings, base_tracks_ref, additive_format);
    let vqv_buffer = compress(&vqv_tracks, &vqm_settings, base_tracks_ref, additive_format);
    let vqs_compressed = CompressedTracks::new(vqs_buffer.as_bytes(), false).unwrap();
    let vqv_compressed = CompressedTracks::new(vqv_buffer.as_bytes(), false).unwrap();

    assert_eq!(
        vqs_compressed.track_type(),
        TrackType::Vqsf,
        "vqs track type"
    );
    assert_eq!(
        vqv_compressed.track_type(),
        TrackType::Vqvf,
        "vqv track type"
    );
    assert_eq!(
        vqs_compressed.version(),
        CompressedTracksVersion::LATEST,
        "latest version"
    );
    assert_eq!(
        vqs_compressed.num_tracks(),
        NUM_TRANSFORMS,
        "number of tracks"
    );

    // A uniform scale stores one component instead of three
    assert!(
        vqs_compressed.size() < vqv_compressed.size(),
        "a uniform scale is smaller"
    );

    let mut vqs_context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
    let mut vqv_context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
    vqs_context.initialize(vqs_compressed).unwrap();
    vqv_context.initialize(vqv_compressed).unwrap();

    let new_writer = || VqsTrackWriter {
        poses: vec![Vqvf::identity(); NUM_TRANSFORMS as usize],
        num_uniform_scale_writes: 0,
        num_vector_scale_writes: 0,
    };
    let mut vqs_writer = new_writer();
    let mut vqv_writer = new_writer();
    let mut vqs_vector_writer = VectorScaleTrackWriter {
        poses: vec![Vqvf::identity(); NUM_TRANSFORMS as usize],
        num_vector_scale_writes: 0,
    };

    let rounding_policies = [SampleRoundingPolicy::None, SampleRoundingPolicy::Nearest];

    // We sample between the samples as well
    let num_sample_times = NUM_SAMPLES * 2;
    for sample_time_index in 0..num_sample_times {
        let sample_time = sample_time_index as f32 / (SAMPLE_RATE * 2.0);

        for rounding_policy in rounding_policies {
            vqs_context.seek(sample_time, rounding_policy);
            vqs_context.decompress_tracks(&mut vqs_writer);
            vqs_context.decompress_tracks(&mut vqs_vector_writer);

            vqv_context.seek(sample_time, rounding_policy);
            vqv_context.decompress_tracks(&mut vqv_writer);

            check_same_pose(&vqs_writer.poses, &vqv_writer.poses);
            check_same_pose(&vqs_vector_writer.poses, &vqv_writer.poses);

            // We also decompress one track at a time
            for transform_index in 0..NUM_TRANSFORMS {
                vqs_context.decompress_track(transform_index, &mut vqs_writer);
                vqv_context.decompress_track(transform_index, &mut vqv_writer);
            }

            check_same_pose(&vqs_writer.poses, &vqv_writer.poses);
        }
    }

    // A VQS clip writes its scale with the uniform scale overload when the track writer has it
    assert_ne!(vqs_writer.num_uniform_scale_writes, 0, "uniform writes");
    assert_eq!(vqs_writer.num_vector_scale_writes, 0, "no vector writes");
    assert_ne!(
        vqs_vector_writer.num_vector_scale_writes, 0,
        "vector writes"
    );
    assert_eq!(vqv_writer.num_uniform_scale_writes, 0, "no uniform writes");
    assert_ne!(vqv_writer.num_vector_scale_writes, 0, "vector writes");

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
    let vqs_error = calculate_compression_error(
        &vqs_tracks,
        &mut vqs_context,
        &error_settings,
        transform_base,
    )
    .unwrap();
    let vqv_error = calculate_compression_error(
        &vqv_tracks,
        &mut vqv_context,
        &error_settings,
        transform_base,
    )
    .unwrap();

    assert!(vqs_error.error >= 0.0, "positive error");
    assert!(vqs_error.error < 0.01, "small error");

    // With x87 math, the scales can be different by 1 ULP (see 'check_same_pose'), thus the errors can be different too.
    // When two samples have almost the same largest error, such a difference can change which sample has the largest error.
    // Thus we compare only the value of the largest error, with a threshold 10x smaller than the precision of the tracks.
    assert!(
        near_equal(vqs_error.error, vqv_error.error, 1.0E-4),
        "same error"
    );
}

#[test]
fn vqsf_compression() {
    test_vqs_compression(
        &CompressionSettings::default_settings(),
        AdditiveClipFormat::None,
    );
}

#[test]
fn vqsf_compression_with_additive0() {
    test_vqs_compression(
        &CompressionSettings::default_settings(),
        AdditiveClipFormat::Additive0,
    );
}

#[test]
fn vqsf_compression_with_additive1() {
    test_vqs_compression(
        &CompressionSettings::default_settings(),
        AdditiveClipFormat::Additive1,
    );
}

#[test]
fn vqsf_compression_with_full_precision_scale() {
    // Variable rotations and translations, full precision scales
    let mut settings = CompressionSettings::default_settings();
    settings.scale_format = VectorFormat::Vector3fFull;
    test_vqs_compression(&settings, AdditiveClipFormat::None);
}

fn vqs_samples(track: &Track) -> &[Vqsf] {
    match track.samples() {
        TrackSamples::Vqs(samples) => samples,
        _ => panic!("vqsf samples"),
    }
}

fn vqs_samples_mut(track: &mut Track) -> &mut [Vqsf] {
    match track.samples_mut() {
        TrackSamples::Vqs(samples) => samples,
        _ => panic!("vqsf samples"),
    }
}

#[test]
fn vqsf_raw_conversion() {
    let (vqs_tracks, _) = make_clips(1.0);

    let bytes = convert_track_list(&vqs_tracks).unwrap();
    let buffer = AlignedBuffer::from_bytes(&bytes);
    let compressed = CompressedTracks::new(buffer.as_bytes(), true).unwrap();
    assert_eq!(compressed.track_type(), TrackType::Vqsf, "vqsf track type");

    let tracks = convert_to_track_array(compressed).unwrap();
    assert_eq!(tracks.track_type(), TrackType::Vqsf, "vqsf track type");
    assert_eq!(tracks.num_tracks(), NUM_TRANSFORMS, "number of tracks");
    assert_eq!(
        tracks.num_samples_per_track(),
        NUM_SAMPLES,
        "number of samples"
    );

    for (track0, track1) in vqs_tracks.tracks().iter().zip(tracks.tracks()) {
        let desc0 = track0.transform_desc().unwrap();
        let desc1 = track1.transform_desc().unwrap();
        assert_eq!(desc1.parent_index, desc0.parent_index, "parent index");
        assert!(
            near_equal(desc1.precision, desc0.precision, 0.0),
            "precision"
        );
        assert!(
            near_equal(desc1.shell_distance, desc0.shell_distance, 0.0),
            "shell distance"
        );
        assert!(
            vector3_near_equal(desc1.default_value.scale, desc0.default_value.scale, 0.0),
            "default scale"
        );

        // The raw format keeps each value
        for (sample0, sample1) in vqs_samples(track0).iter().zip(vqs_samples(track1)) {
            assert!(quat_equal(sample0.rotation, sample1.rotation), "rotation");
            assert!(
                vector4_equal(sample0.translation_scale, sample1.translation_scale),
                "translation and scale"
            );
        }
    }
}

#[test]
fn vqsf_pre_processing() {
    let (mut vqs_tracks, mut vqv_tracks) = make_clips(1.0);

    // A leaf transform has a constant translation and a constant scale that differ by less than the precision
    // The scale of a parent transform also scales its children, we use a leaf transform
    let leaf_index = NUM_TRANSFORMS - 1;
    for sample_index in 0..NUM_SAMPLES as usize {
        let translation = Vector4f::new(0.1 + sample_index as f32 * 1.0E-8, 0.2, 0.3, 0.0);
        let scale = 1.25 + sample_index as f32 * 1.0E-8;
        let [x, y, z, _] = translation.to_array();
        vqs_samples_mut(vqs_tracks.track_mut(leaf_index))[sample_index].translation_scale =
            Vector4f::new(x, y, z, scale);
        let vqv = &mut vqv_tracks.track_mut(leaf_index).vqvf_samples_mut().unwrap()[sample_index];
        vqv.translation = translation;
        vqv.scale = Vector4f::splat(scale);
    }

    let settings = PreProcessSettings {
        actions: PreProcessActions::RECOMMENDED,
        precision_policy: PreProcessPrecisionPolicy::Lossy,
        ..PreProcessSettings::default()
    };

    pre_process_track_list(&settings, &mut vqs_tracks).unwrap();
    pre_process_track_list(&settings, &mut vqv_tracks).unwrap();

    // Pre-processing gives the same transforms with both source types
    for (vqs_track, vqv_track) in vqs_tracks.tracks().iter().zip(vqv_tracks.tracks()) {
        for (vqs, vqv) in vqs_samples(vqs_track)
            .iter()
            .zip(vqv_track.vqvf_samples().unwrap())
        {
            assert!(quat_equal(vqs.rotation, vqv.rotation), "same rotation");
            assert!(
                vector3_near_equal(vqs.translation_scale, vqv.translation, 0.0),
                "same translation"
            );
            assert!(
                near_equal(vqs.translation_scale.w(), vqv.scale.x(), 0.0),
                "same scale"
            );
        }
    }

    // The constant translation and scale are now exactly constant
    let samples = vqs_samples(vqs_tracks.track(leaf_index));
    for sample in &samples[1..] {
        assert!(
            vector4_equal(sample.translation_scale, samples[0].translation_scale),
            "constant translation and scale"
        );
    }
}

#[test]
fn vqsf_pre_process_transform_type_conversion() {
    let mut settings = PreProcessSettings {
        actions: PreProcessActions::CONVERT_TRANSFORM_TYPE,
        precision_policy: PreProcessPrecisionPolicy::Lossless,
        ..PreProcessSettings::default()
    };

    // Promotion: VQS -> VQV, the scale is in [xyz]
    {
        let (mut tracks, vqv_tracks) = make_clips(1.0);
        settings.transform_type = TrackType::Vqvf;
        pre_process_track_list(&settings, &mut tracks).unwrap();
        assert_eq!(tracks.track_type(), TrackType::Vqvf, "promoted to vqvf");

        for (track, ref_track) in tracks.tracks().iter().zip(vqv_tracks.tracks()) {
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
                    vector3_near_equal(sample.translation, ref_sample.translation, 0.0),
                    "same translation"
                );
                assert!(
                    vector3_near_equal(sample.scale, ref_sample.scale, 0.0),
                    "same scale"
                );
            }
        }
    }

    // Promotion: VQ -> VQS, the scale is the identity of the additive format
    for additive_format in [AdditiveClipFormat::None, AdditiveClipFormat::Additive1] {
        let identity_scale = if additive_format == AdditiveClipFormat::Additive1 {
            0.0
        } else {
            1.0
        };
        let base_tracks = make_base();

        let mut tracks = TrackArray::from_tracks(
            (0..NUM_TRANSFORMS)
                .map(|transform_index| {
                    let samples = (0..NUM_SAMPLES)
                        .map(|sample_index| {
                            let sample = vqs_sample(transform_index, sample_index, 1.0);
                            Vqf {
                                rotation: sample.rotation,
                                translation: sample.translation_scale,
                            }
                        })
                        .collect();
                    Track::new_transform(
                        make_desc(transform_index, 1.0),
                        TrackSamples::Vq(samples),
                        SAMPLE_RATE,
                    )
                })
                .collect(),
        );

        let mut vq_settings = settings;
        vq_settings.transform_type = TrackType::Vqsf;
        if additive_format != AdditiveClipFormat::None {
            vq_settings.transform_base.tracks = Some(&base_tracks);
            vq_settings.transform_base.format = additive_format;
        }

        pre_process_track_list(&vq_settings, &mut tracks).unwrap();
        assert_eq!(tracks.track_type(), TrackType::Vqsf, "promoted to vqsf");

        let track = tracks.track(0);
        assert!(
            near_equal(
                vqs_samples(track)[0].translation_scale.w(),
                identity_scale,
                0.0
            ),
            "identity scale"
        );
        assert!(
            vector3_near_equal(
                track.transform_desc().unwrap().default_value.scale,
                Vector4f::splat(identity_scale),
                0.0
            ),
            "identity default scale"
        );
    }

    // Demotion: VQV -> VQS when each scale is exactly uniform
    {
        let (vqs_tracks, mut tracks) = make_clips(1.0);
        settings.transform_type = TrackType::Vqsf;
        pre_process_track_list(&settings, &mut tracks).unwrap();
        assert_eq!(tracks.track_type(), TrackType::Vqsf, "demoted to vqsf");

        for (track, ref_track) in tracks.tracks().iter().zip(vqs_tracks.tracks()) {
            for (sample, ref_sample) in vqs_samples(track).iter().zip(vqs_samples(ref_track)) {
                assert!(
                    quat_equal(sample.rotation, ref_sample.rotation),
                    "same rotation"
                );
                assert!(
                    vector4_equal(sample.translation_scale, ref_sample.translation_scale),
                    "same translation and scale"
                );
            }
        }
    }

    // Demotion with a scale that is not exactly uniform
    for delta in [1.0E-6, 0.5] {
        let (_, mut vqv_tracks) = make_clips(1.0);

        // One sample of the leaf transform has a non-uniform scale
        let sample = {
            let sample = &mut vqv_tracks
                .track_mut(NUM_TRANSFORMS - 1)
                .vqvf_samples_mut()
                .unwrap()[(NUM_SAMPLES / 2) as usize];
            sample.scale = sample.scale + Vector4f::new(delta, 0.0, -delta, 0.0);
            *sample
        };

        settings.transform_type = TrackType::Vqsf;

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

            // A tiny difference is within the precision, a large one is not
            let expected_type = if delta < 0.1 {
                TrackType::Vqsf
            } else {
                TrackType::Vqvf
            };
            assert_eq!(tracks.track_type(), expected_type, "lossy demotion");

            if expected_type == TrackType::Vqsf {
                // The new uniform scale is the mean of [xyz]
                let [x, y, z, _] = sample.scale.to_array();
                let expected_scale = (x + y + z) * (1.0 / 3.0);
                let demoted = vqs_samples(tracks.track(NUM_TRANSFORMS - 1));
                assert!(
                    near_equal(
                        demoted[(NUM_SAMPLES / 2) as usize].translation_scale.w(),
                        expected_scale,
                        0.0
                    ),
                    "the mean scale"
                );
            }
        }
    }

    // Demotion: VQS -> VQ only when each scale is the identity
    {
        let (mut vqs_tracks, _) = make_clips(1.0);

        settings.transform_type = TrackType::Vqf;
        settings.precision_policy = PreProcessPrecisionPolicy::Lossless;

        // The clip has a scale, it stays
        {
            let mut tracks = vqs_tracks.clone();
            pre_process_track_list(&settings, &mut tracks).unwrap();
            assert_eq!(tracks.track_type(), TrackType::Vqsf, "the scale stays");
        }

        // Without scale, the clip becomes a VQ clip
        for track in vqs_tracks.tracks_mut() {
            for sample in vqs_samples_mut(track) {
                let [x, y, z, _] = sample.translation_scale.to_array();
                sample.translation_scale = Vector4f::new(x, y, z, 1.0);
            }
        }

        pre_process_track_list(&settings, &mut vqs_tracks).unwrap();
        assert_eq!(vqs_tracks.track_type(), TrackType::Vqf, "demoted to vqf");
    }
}
