// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/compression/test_transform_space.cpp`.
//!
//! Not ported, Rust has no equivalent API:
//! - the legacy error metrics: "the legacy error metric supports only the local space", "the legacy error metric does
//!   not support the custom base format";
//! - the deprecated overloads and fields (`compress_track_list` with a base and a format, `additive_base` and
//!   `additive_format` of the pre-process settings);
//! - invalid enum values (`static_cast<transform_space_t>(200)`, `static_cast<additive_clip_format8>(200)`): a Rust
//!   enum cannot hold them;
//! - transform metrics in the settings (the shell metric cases of "compression in mesh rotation space"), and the VQM
//!   arithmetic reference of that test (`find_max_mesh_rotation_error_vqm`): RTM's VQM math is not public in Rust.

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
    AdditiveClipFormat, CompressionSettings, PreProcessActions, PreProcessPrecisionPolicy,
    PreProcessSettings, Track, TrackArray, TrackDescTransform, TrackSamples, TransformBase,
    TransformBaseAdapter, TransformRuntimeType, TransformSpace, apply_additive_to_base,
    calculate_compression_error, compress_track_list, compress_track_list_with_base,
    convert_to_additive0, convert_to_additive1, convert_to_relative, convert_to_track_array,
    convert_track_list, pre_process_track_list,
};
use acl_core::math::transform::{Vqf, Vqsf, Vqvf};
use acl_core::math::{Quatf, Vector4f};
use acl_core::{AlignedBuffer, CompressedTracks, INVALID_TRACK_INDEX, SampleRoundingPolicy};
use acl_decompression::{
    AllFeaturesDecompressionSettings, DecompressionContext, DefaultTransformDecompressionSettings,
    TrackWriter,
};

const NUM_TRANSFORMS: u32 = 4;
const NUM_SAMPLES: u32 = 20;
const SAMPLE_RATE: f32 = 30.0;

// RTM math for the reference poses.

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
    let result = quat_mul(
        quat_mul(rotation.conjugate(), Quatf::new(x, y, z, 0.0)),
        rotation,
    );
    let [rx, ry, rz, _] = result.to_array();
    Vector4f::new(rx, ry, rz, 0.0)
}

/// `rtm::vqv_normalize(rtm::vqv_mul(lhs, rhs))` with positive scales
fn vqv_mul_normalize(lhs: &Vqvf, rhs: &Vqvf) -> Vqvf {
    Vqvf {
        rotation: quat_normalize(quat_mul(lhs.rotation, rhs.rotation)),
        translation: quat_mul_vector3(lhs.translation * rhs.scale, rhs.rotation) + rhs.translation,
        scale: lhs.scale * rhs.scale,
    }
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

/// The samples of a VQV track.
fn samples(tracks: &TrackArray, transform_index: u32) -> &[Vqvf] {
    tracks.track(transform_index).vqvf_samples().unwrap()
}

/// A chain of transforms with animated rotations, translations, and scales
fn make_clip() -> TrackArray {
    TrackArray::from_tracks(
        (0..NUM_TRANSFORMS)
            .map(|transform_index| {
                let samples = (0..NUM_SAMPLES)
                    .map(|sample_index| {
                        let alpha = sample_index as f32 / (NUM_SAMPLES - 1) as f32;
                        let offset = transform_index as f32 * 0.3;
                        vqv(
                            quat_from_euler(alpha + offset, 0.5 * alpha, 0.2 + offset),
                            [1.0 + alpha, offset, 2.0 * alpha],
                            [1.0 + 0.1 * alpha, 1.0, 1.0 - 0.1 * alpha],
                        )
                    })
                    .collect();
                Track::new_vqvf(make_desc(transform_index), samples, SAMPLE_RATE)
            })
            .collect(),
    )
}

/// A base with fewer samples than the clip
fn make_base() -> TrackArray {
    let num_base_samples = 3;
    TrackArray::from_tracks(
        (0..NUM_TRANSFORMS)
            .map(|transform_index| {
                let samples = (0..num_base_samples)
                    .map(|sample_index| {
                        let offset = transform_index as f32 * 0.2 + sample_index as f32 * 0.05;
                        vqv(
                            quat_from_euler(0.2, offset, 0.1),
                            [0.5, 0.0, 0.2],
                            [1.2, 0.9, 1.1],
                        )
                    })
                    .collect();
                Track::new_vqvf(make_desc(transform_index), samples, SAMPLE_RATE)
            })
            .collect(),
    )
}

fn compress(tracks: &TrackArray, transform_base: TransformBase<'_>) -> AlignedBuffer {
    let settings = CompressionSettings::default_settings();
    let bytes = compress_track_list_with_base(tracks, &settings, transform_base)
        .expect("compression succeeds");
    let buffer = AlignedBuffer::from_bytes(&bytes);
    CompressedTracks::new(buffer.as_bytes(), true).expect("the compressed tracks are valid");
    buffer
}

fn tracks_of(buffer: &AlignedBuffer) -> CompressedTracks<'_> {
    CompressedTracks::new(buffer.as_bytes(), false).unwrap()
}

fn are_equal(tracks0: &AlignedBuffer, tracks1: &AlignedBuffer) -> bool {
    tracks0.as_bytes() == tracks1.as_bytes()
}

fn base(format: AdditiveClipFormat, tracks: &TrackArray) -> TransformBase<'_> {
    TransformBase {
        format,
        tracks: Some(tracks),
        adapter: None,
    }
}

fn compression_error(
    clip: &TrackArray,
    tracks: &AlignedBuffer,
    settings: &CompressionSettings,
    transform_base: TransformBase<'_>,
) -> f32 {
    let mut context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
    context.initialize(tracks_of(tracks)).unwrap();
    calculate_compression_error(clip, &mut context, settings, transform_base)
        .unwrap()
        .error
}

/// Returns a copy of the tracks with only their first sample
fn make_first_sample_copy(tracks: &TrackArray) -> TrackArray {
    TrackArray::from_tracks(
        tracks
            .tracks()
            .iter()
            .map(|track| {
                Track::new_vqvf(
                    *track.transform_desc().unwrap(),
                    vec![track.vqvf_samples().unwrap()[0]],
                    track.sample_rate(),
                )
            })
            .collect(),
    )
}

/// Puts a local space pose of the transform chain in mesh space: the parent of a transform comes before it
fn local_to_mesh_space(local_pose: &[Vqvf]) -> Vec<Vqvf> {
    let mut mesh_pose = vec![local_pose[0]];
    for transform_index in 1..local_pose.len() {
        let parent = mesh_pose[transform_index - 1];
        mesh_pose.push(vqv_mul_normalize(&local_pose[transform_index], &parent));
    }
    mesh_pose
}

/// Puts the rotations of a local space pose of the transform chain in mesh space, the translations and scales stay local
fn local_to_mesh_rotation_space(local_pose: &[Vqvf]) -> Vec<Vqvf> {
    let mut pose = vec![local_pose[0]];
    for transform_index in 1..local_pose.len() {
        let mut transform = local_pose[transform_index];
        transform.rotation = quat_normalize(quat_mul(
            local_pose[transform_index].rotation,
            pose[transform_index - 1].rotation,
        ));
        pose.push(transform);
    }
    pose
}

/// Puts a mesh rotation space pose of the transform chain in object space
fn mesh_rotation_to_object_space(pose: &[Vqvf]) -> Vec<Vqvf> {
    let mut object_pose = vec![pose[0]];
    for transform_index in 1..pose.len() {
        let parent_object_transform = object_pose[transform_index - 1];
        let mut local_transform = pose[transform_index];
        local_transform.rotation = quat_mul(
            local_transform.rotation,
            parent_object_transform.rotation.conjugate(),
        );
        object_pose.push(vqv_mul_normalize(
            &local_transform,
            &parent_object_transform,
        ));
    }
    object_pose
}

/// Returns a copy of the clip where each pose goes through `convert`, in `space`
fn make_converted_clip(
    local_clip: &TrackArray,
    space: TransformSpace,
    convert: fn(&[Vqvf]) -> Vec<Vqvf>,
) -> TrackArray {
    let mut converted = vec![Vec::new(); NUM_TRANSFORMS as usize];
    for sample_index in 0..NUM_SAMPLES as usize {
        let local_pose: Vec<Vqvf> = (0..NUM_TRANSFORMS)
            .map(|transform_index| samples(local_clip, transform_index)[sample_index])
            .collect();
        for (track, transform) in converted.iter_mut().zip(convert(&local_pose)) {
            track.push(transform);
        }
    }
    let mut clip = TrackArray::from_tracks(
        converted
            .into_iter()
            .enumerate()
            .map(|(transform_index, samples)| {
                let desc = *local_clip
                    .track(transform_index as u32)
                    .transform_desc()
                    .unwrap();
                Track::new_vqvf(desc, samples, SAMPLE_RATE)
            })
            .collect(),
    );
    clip.set_transform_space(space);
    clip
}

/// Returns a copy of the clip where each sample is in mesh space
/// The tracks keep their parent index, the copy has the mesh transform space
fn make_mesh_space_clip(local_clip: &TrackArray) -> TrackArray {
    make_converted_clip(local_clip, TransformSpace::Mesh, local_to_mesh_space)
}

/// Returns a copy of the clip where each sample is in mesh rotation space, the copy has the mesh rotation transform space
fn make_mesh_rotation_space_clip(local_clip: &TrackArray) -> TrackArray {
    make_converted_clip(
        local_clip,
        TransformSpace::MeshRotation,
        local_to_mesh_rotation_space,
    )
}

/// Returns a copy of a clip with VQS tracks (the uniform scale is the X component of the scale), or with VQ tracks
/// The copy has the transform space of the clip
fn make_typed_clip(vqv_clip: &TrackArray, vqs: bool) -> TrackArray {
    let mut clip = TrackArray::from_tracks(
        vqv_clip
            .tracks()
            .iter()
            .map(|track| {
                let vqv_samples = track.vqvf_samples().unwrap();
                let samples = if vqs {
                    TrackSamples::Vqs(
                        vqv_samples
                            .iter()
                            .map(|t| Vqsf::new(t.rotation, t.translation, t.scale.x()))
                            .collect(),
                    )
                } else {
                    TrackSamples::Vq(
                        vqv_samples
                            .iter()
                            .map(|t| Vqf {
                                rotation: t.rotation,
                                translation: t.translation,
                            })
                            .collect(),
                    )
                };
                Track::new_transform(*track.transform_desc().unwrap(), samples, SAMPLE_RATE)
            })
            .collect(),
    );
    clip.set_transform_space(vqv_clip.transform_space());
    clip
}

/// A track writer that keeps one pose
/// The compressed tracks of these tests have `NUM_TRANSFORMS` tracks, the writer ignores the other track indices
struct PoseWriter {
    pose: [Vqvf; NUM_TRANSFORMS as usize],
}

impl TrackWriter for PoseWriter {
    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        if let Some(t) = self.pose.get_mut(track_index as usize) {
            t.rotation = rotation;
        }
    }
    fn write_translation(&mut self, track_index: u32, translation: Vector4f) {
        if let Some(t) = self.pose.get_mut(track_index as usize) {
            t.translation = translation;
        }
    }
    fn write_scale(&mut self, track_index: u32, scale: Vector4f) {
        if let Some(t) = self.pose.get_mut(track_index as usize) {
            t.scale = scale;
        }
    }
}

/// Decompresses each sample, applies the base, then returns the largest distance between the translations of
/// `to_object(pose)` and the reference
fn find_max_error(
    tracks: &AlignedBuffer,
    reference_clip: &TrackArray,
    base_pose: Option<&[Vqvf]>,
    base_format: AdditiveClipFormat,
    to_object: fn(&[Vqvf]) -> Vec<Vqvf>,
) -> f32 {
    let mut context = DecompressionContext::<DefaultTransformDecompressionSettings>::new();
    context.initialize(tracks_of(tracks)).unwrap();

    let mut max_error = 0.0_f32;
    for sample_index in 0..NUM_SAMPLES {
        context.seek(
            sample_index as f32 / SAMPLE_RATE,
            SampleRoundingPolicy::Nearest,
        );

        let mut writer = PoseWriter {
            pose: [Vqvf::identity(); NUM_TRANSFORMS as usize],
        };
        context.decompress_tracks(&mut writer);

        let pose: Vec<Vqvf> = writer
            .pose
            .iter()
            .enumerate()
            .map(|(transform_index, transform)| {
                base_pose.map_or(*transform, |base_pose| {
                    apply_additive_to_base(base_format, &base_pose[transform_index], transform)
                })
            })
            .collect();

        for (transform_index, transform) in to_object(&pose).iter().enumerate() {
            let reference = samples(reference_clip, transform_index as u32)[sample_index as usize];
            max_error = max_error.max(vector_distance3(
                transform.translation,
                reference.translation,
            ));
        }
    }
    max_error
}

/// Returns the largest distance between the reference and the decompressed translations, after we apply the base
/// `mesh_base_pose` is the base in mesh space, or none without a base
fn find_max_translation_error(
    tracks: &AlignedBuffer,
    reference_clip: &TrackArray,
    mesh_base_pose: Option<&[Vqvf]>,
    base_format: AdditiveClipFormat,
) -> f32 {
    find_max_error(
        tracks,
        reference_clip,
        mesh_base_pose,
        base_format,
        <[Vqvf]>::to_vec,
    )
}

/// Returns the largest distance between the reference object space translations and the decompressed
/// mesh rotation space clip in object space, after we apply the base
/// `base_pose` is the base in mesh rotation space, or none without a base
fn find_max_mesh_rotation_error(
    tracks: &AlignedBuffer,
    object_reference_clip: &TrackArray,
    base_pose: Option<&[Vqvf]>,
    base_format: AdditiveClipFormat,
) -> f32 {
    find_max_error(
        tracks,
        object_reference_clip,
        base_pose,
        base_format,
        mesh_rotation_to_object_space,
    )
}

#[test]
fn transform_base_names() {
    assert_eq!(TransformSpace::Local.name(), "local", "local name");
    assert_eq!(
        TransformSpace::from_name(b"local"),
        Some(TransformSpace::Local),
        "local"
    );
    assert_eq!(TransformSpace::Mesh.name(), "mesh", "mesh name");
    assert_eq!(
        TransformSpace::from_name(b"mesh"),
        Some(TransformSpace::Mesh),
        "mesh"
    );

    assert_eq!(
        TransformSpace::MeshRotation.name(),
        "mesh_rotation",
        "mesh rotation name"
    );
    assert_eq!(
        TransformSpace::from_name(b"mesh_rotation"),
        Some(TransformSpace::MeshRotation),
        "mesh rotation"
    );

    // A longer name is not a match
    assert_eq!(TransformSpace::from_name(b"mesh_space"), None, "mesh_space");
    assert_eq!(TransformSpace::from_name(b"locals"), None, "locals");

    // The name does not need a null terminator after the match
    assert_eq!(
        TransformSpace::from_name(b"local\" = 1"),
        Some(TransformSpace::Local),
        "followed by other text"
    );
}

#[test]
fn track_array_transform_space() {
    // A track array is in local space by default
    let mut clip = make_clip();
    assert_eq!(clip.transform_space(), TransformSpace::Local, "local");
    assert!(clip.is_valid().is_ok(), "valid");

    clip.set_transform_space(TransformSpace::MeshRotation);
    assert_eq!(
        clip.transform_space(),
        TransformSpace::MeshRotation,
        "mesh rotation"
    );
    assert!(clip.is_valid().is_ok(), "valid");

    // A move keeps the transform space
    let moved_clip = clip;
    assert_eq!(
        moved_clip.transform_space(),
        TransformSpace::MeshRotation,
        "moved"
    );
}

#[test]
fn convert_a_track_array_in_each_transform_space() {
    let local_clip = make_clip();
    let mesh_clip = make_mesh_space_clip(&local_clip);
    let mesh_rotation_clip = make_mesh_rotation_space_clip(&local_clip);

    for clip in [&local_clip, &mesh_clip, &mesh_rotation_clip] {
        let space = clip.transform_space();

        // The conversion is lossless in each transform space
        let bytes = convert_track_list(clip).unwrap();
        let buffer = AlignedBuffer::from_bytes(&bytes);
        let raw_tracks = convert_to_track_array(tracks_of(&buffer)).unwrap();
        assert_eq!(raw_tracks.num_tracks(), NUM_TRANSFORMS, "{space:?}: tracks");
        assert_eq!(
            raw_tracks.num_samples_per_track(),
            NUM_SAMPLES,
            "{space:?}: samples"
        );

        for transform_index in 0..NUM_TRANSFORMS {
            for (expected, actual) in samples(clip, transform_index)
                .iter()
                .zip(samples(&raw_tracks, transform_index))
            {
                let same_translation = expected
                    .translation
                    .to_array()
                    .iter()
                    .zip(actual.translation.to_array())
                    .take(3)
                    .all(|(e, a)| (e - a).abs() <= 0.0);
                assert!(same_translation, "{space:?}: translation");
                let same_rotation = expected
                    .rotation
                    .to_array()
                    .iter()
                    .zip(actual.rotation.to_array())
                    .all(|(e, a)| (e - a).abs() <= 0.0001);
                assert!(same_rotation, "{space:?}: rotation");
            }
        }
    }
}

#[test]
fn transform_base_desc_t_validation() {
    let base_tracks = make_base();
    let empty_base = TrackArray::default();

    {
        let transform_base = TransformBase::default();
        assert!(!transform_base.has_base(), "no base");
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_ok(),
            "valid"
        );
    }

    {
        let transform_base = base(AdditiveClipFormat::Additive1, &base_tracks);
        assert!(transform_base.has_base(), "a base");
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_ok(),
            "valid"
        );
    }

    {
        let mut transform_base = TransformBase {
            format: AdditiveClipFormat::Relative,
            ..TransformBase::default()
        };
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_err(),
            "no base"
        );

        transform_base.tracks = Some(&empty_base);
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_err(),
            "empty base"
        );
    }

    {
        let transform_base = TransformBase {
            tracks: Some(&base_tracks),
            ..TransformBase::default()
        };
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_err(),
            "a base without a base format"
        );
    }

    // The base must be in local space, for each space of the clip
    {
        let mut mesh_base = make_base();
        mesh_base.set_transform_space(TransformSpace::Mesh);

        let transform_base = base(AdditiveClipFormat::Additive0, &mesh_base);
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_err(),
            "local"
        );
        assert!(
            transform_base.is_valid(TransformSpace::Mesh).is_err(),
            "mesh"
        );
    }
}

#[test]
fn compression_with_a_transform_space() {
    let clip = make_clip();
    let base_tracks = make_base();
    let settings = CompressionSettings::default_settings();

    // An invalid transform space returns an error
    {
        let transform_base = TransformBase {
            format: AdditiveClipFormat::Additive0,
            ..TransformBase::default()
        };
        assert!(
            compress_track_list_with_base(&clip, &settings, transform_base).is_err(),
            "a base format without a base"
        );
    }

    // Without a base, the default transform space gives the same data as the overload without a transform space
    {
        let space_tracks = compress(&clip, TransformBase::default());
        let default_tracks =
            AlignedBuffer::from_bytes(&compress_track_list(&clip, &settings).unwrap());
        assert!(are_equal(&space_tracks, &default_tracks), "same data");
    }

    for base_format in [
        AdditiveClipFormat::Relative,
        AdditiveClipFormat::Additive0,
        AdditiveClipFormat::Additive1,
    ] {
        let transform_base = base(base_format, &base_tracks);

        let space_tracks = compress(&clip, transform_base);
        let expected_default_scale = i32::from(base_format != AdditiveClipFormat::Additive1);
        assert_eq!(
            tracks_of(&space_tracks).default_scale(),
            expected_default_scale,
            "{base_format:?}: default scale"
        );

        // The error is measured with the base
        let error = compression_error(&clip, &space_tracks, &settings, transform_base);
        assert!(error >= 0.0, "positive error");
        assert!(error < 0.01, "{base_format:?}: error {error}");
    }
}

#[test]
fn compression_of_a_clip_with_one_sample_and_a_base_with_many_samples() {
    // A clip with one sample has a duration of 0, it uses the first sample of the base
    let clip = make_first_sample_copy(&make_clip());
    let base_tracks = make_base();
    let first_sample_base = make_first_sample_copy(&base_tracks);
    assert_eq!(clip.num_samples_per_track(), 1, "one sample");
    assert!(base_tracks.num_samples_per_track() > 1, "many samples");

    let settings = CompressionSettings::default_settings();

    for base_format in [
        AdditiveClipFormat::Relative,
        AdditiveClipFormat::Additive0,
        AdditiveClipFormat::Additive1,
    ] {
        let transform_base = base(base_format, &base_tracks);
        let first_sample_transform_base = base(base_format, &first_sample_base);

        let base_tracks_buffer = compress(&clip, transform_base);
        let first_sample_base_tracks = compress(&clip, first_sample_transform_base);

        // The full base and its first sample give the same data
        assert!(
            are_equal(&base_tracks_buffer, &first_sample_base_tracks),
            "{base_format:?}: same data"
        );

        // The error is measured with the first sample of the base
        let mut context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
        context.initialize(tracks_of(&base_tracks_buffer)).unwrap();

        let error = calculate_compression_error(&clip, &mut context, &settings, transform_base)
            .unwrap()
            .error;
        let first_sample_error = calculate_compression_error(
            &clip,
            &mut context,
            &settings,
            first_sample_transform_base,
        )
        .unwrap()
        .error;
        assert!(error >= 0.0, "positive error");
        assert!(error < 0.01, "{base_format:?}: error {error}");
        assert!(
            (error - first_sample_error).abs() <= 0.0,
            "{base_format:?}: same error"
        );
    }
}

#[test]
fn pre_process_with_a_transform_space() {
    let base_tracks = make_base();

    // A base with a transform space works
    {
        let mut clip = make_clip();
        let mut settings = PreProcessSettings {
            actions: PreProcessActions::RECOMMENDED,
            precision_policy: PreProcessPrecisionPolicy::Lossy,
            ..PreProcessSettings::default()
        };
        settings.transform_base = base(AdditiveClipFormat::Additive0, &base_tracks);
        pre_process_track_list(&settings, &mut clip).unwrap();
    }

    // An invalid transform space returns an error
    {
        let mut clip = make_clip();
        let mut settings = PreProcessSettings {
            actions: PreProcessActions::RECOMMENDED,
            precision_policy: PreProcessPrecisionPolicy::Lossy,
            ..PreProcessSettings::default()
        };
        settings.transform_base.format = AdditiveClipFormat::Additive0;
        assert!(
            pre_process_track_list(&settings, &mut clip).is_err(),
            "a base format without a base"
        );
    }
}

#[test]
fn compression_in_mesh_space() {
    let settings = CompressionSettings::default_settings();

    let local_clip = make_clip();
    let mesh_clip = make_mesh_space_clip(&local_clip);

    let transform_base = TransformBase::default();
    assert!(
        transform_base.is_valid(TransformSpace::Mesh).is_ok(),
        "valid"
    );

    let tracks = compress(&mesh_clip, transform_base);

    // The error of each transform is measured without its parent
    let error = compression_error(&mesh_clip, &tracks, &settings, transform_base);
    assert!(error >= 0.0, "positive error");
    assert!(error < 0.01, "error {error}");

    // Each decompressed transform is close to its mesh space reference: the error does not add up along the chain
    let max_error = find_max_translation_error(&tracks, &mesh_clip, None, AdditiveClipFormat::None);
    assert!(max_error < 0.01, "translation error {max_error}");

    // The overloads without a base use the transform space of the clip
    {
        let default_tracks =
            AlignedBuffer::from_bytes(&compress_track_list(&mesh_clip, &settings).unwrap());
        assert!(are_equal(&tracks, &default_tracks), "same data");
    }

    // The same samples in local space measure the error along the chain: compression gives other data
    {
        let mut local_space_clip = make_mesh_space_clip(&local_clip);
        local_space_clip.set_transform_space(TransformSpace::Local);

        let local_tracks = compress(&local_space_clip, transform_base);
        assert!(!are_equal(&tracks, &local_tracks), "other data");
    }

    // The compressed tracks keep the parent indices of the clip
    {
        let mut metadata_settings = settings;
        metadata_settings.metadata.include_parent_track_indices = true;

        let bytes =
            compress_track_list_with_base(&mesh_clip, &metadata_settings, transform_base).unwrap();
        let buffer = AlignedBuffer::from_bytes(&bytes);
        let metadata_tracks = tracks_of(&buffer);

        assert_eq!(
            metadata_tracks.parent_track_index(0),
            INVALID_TRACK_INDEX,
            "root"
        );
        assert_eq!(metadata_tracks.parent_track_index(1), 0, "child");
        assert_eq!(metadata_tracks.parent_track_index(3), 2, "leaf");
    }

    // Without a hierarchy, the local and mesh spaces give the same data
    {
        let mut roots_clip = make_clip();
        for track in roots_clip.tracks_mut() {
            track.transform_desc_mut().unwrap().parent_index = INVALID_TRACK_INDEX;
        }

        let local_tracks = compress(&roots_clip, TransformBase::default());

        roots_clip.set_transform_space(TransformSpace::Mesh);
        let mesh_tracks = compress(&roots_clip, transform_base);

        assert!(are_equal(&local_tracks, &mesh_tracks), "same data");
    }
}

/// The additive clip of `clip` relative to `base_pose` in `space`
fn make_additive_clip(
    clip: &TrackArray,
    base_pose: &[Vqvf],
    base_format: AdditiveClipFormat,
    space: TransformSpace,
) -> TrackArray {
    let mut additive_clip = TrackArray::from_tracks(
        (0..NUM_TRANSFORMS)
            .map(|transform_index| {
                let mut desc = make_desc(transform_index);
                if base_format == AdditiveClipFormat::Additive1 {
                    desc.default_value.scale = Vector4f::zero();
                }
                let base_transform = &base_pose[transform_index as usize];
                let samples = samples(clip, transform_index)
                    .iter()
                    .map(|transform| match base_format {
                        AdditiveClipFormat::Relative => {
                            convert_to_relative(base_transform, transform)
                        }
                        AdditiveClipFormat::Additive0 => {
                            convert_to_additive0(base_transform, transform)
                        }
                        _ => convert_to_additive1(base_transform, transform),
                    })
                    .collect();
                Track::new_vqvf(desc, samples, SAMPLE_RATE)
            })
            .collect(),
    );
    additive_clip.set_transform_space(space);
    additive_clip
}

/// The base is a single local space pose with the transform hierarchy of the clip
fn make_single_pose_base(scale: [f32; 3]) -> (TrackArray, Vec<Vqvf>) {
    let local_base_pose: Vec<Vqvf> = (0..NUM_TRANSFORMS)
        .map(|transform_index| {
            let offset = transform_index as f32 * 0.2;
            vqv(quat_from_euler(0.2, offset, 0.1), [0.5, 0.0, 0.2], scale)
        })
        .collect();
    let base_tracks = TrackArray::from_tracks(
        local_base_pose
            .iter()
            .enumerate()
            .map(|(transform_index, transform)| {
                Track::new_vqvf(
                    make_desc(transform_index as u32),
                    vec![*transform],
                    SAMPLE_RATE,
                )
            })
            .collect(),
    );
    (base_tracks, local_base_pose)
}

#[test]
fn compression_in_mesh_space_with_a_base() {
    let settings = CompressionSettings::default_settings();

    let local_clip = make_clip();
    let mesh_clip = make_mesh_space_clip(&local_clip);

    let (base_tracks, local_base_pose) = make_single_pose_base([1.0; 3]);
    let mesh_base_pose = local_to_mesh_space(&local_base_pose);

    for base_format in [
        AdditiveClipFormat::Relative,
        AdditiveClipFormat::Additive0,
        AdditiveClipFormat::Additive1,
    ] {
        // The additive clip is relative to the base in mesh space
        let additive_clip = make_additive_clip(
            &mesh_clip,
            &mesh_base_pose,
            base_format,
            TransformSpace::Mesh,
        );

        let transform_base = base(base_format, &base_tracks);
        let tracks = compress(&additive_clip, transform_base);

        let error = compression_error(&additive_clip, &tracks, &settings, transform_base);
        assert!(error >= 0.0, "positive error");
        assert!(error < 0.01, "{base_format:?}: error {error}");

        // Compression applies the base in mesh space: with it, we find the mesh space clip
        let max_error =
            find_max_translation_error(&tracks, &mesh_clip, Some(&mesh_base_pose), base_format);
        assert!(
            max_error < 0.01,
            "{base_format:?}: translation error {max_error}"
        );
    }
}

#[test]
fn compression_in_mesh_rotation_space() {
    let settings = CompressionSettings::default_settings();

    let local_clip = make_clip();
    let mesh_clip = make_mesh_space_clip(&local_clip); // The object space reference
    let clip = make_mesh_rotation_space_clip(&local_clip);

    let transform_base = TransformBase::default();
    assert!(
        transform_base
            .is_valid(TransformSpace::MeshRotation)
            .is_ok(),
        "valid"
    );

    // The mesh rotation space does not support the relative base format
    {
        let base_tracks = make_base();
        let relative_base = base(AdditiveClipFormat::Relative, &base_tracks);
        assert!(
            relative_base.is_valid(TransformSpace::Local).is_ok(),
            "local"
        );
        assert!(
            relative_base
                .is_valid(TransformSpace::MeshRotation)
                .is_err(),
            "mesh rotation"
        );
        assert!(
            compress_track_list_with_base(&clip, &settings, relative_base).is_err(),
            "compression fails"
        );
    }

    let tracks = compress(&clip, transform_base);

    let error = compression_error(&clip, &tracks, &settings, transform_base);
    assert!(error >= 0.0, "positive error");
    assert!(error < 0.01, "error {error}");

    // With the mesh rotation product, the decompressed clip gives the object space reference
    let max_error =
        find_max_mesh_rotation_error(&tracks, &mesh_clip, None, AdditiveClipFormat::None);
    assert!(max_error < 0.01, "translation error {max_error}");

    // A matrix has no rotation that we can replace: the matrix runtime transform type does not support the mesh rotation space
    {
        let mut matrix_settings = settings;
        matrix_settings.transform_runtime_type = TransformRuntimeType::Matrix3x4f;
        assert!(
            compress_track_list_with_base(&clip, &matrix_settings, transform_base).is_err(),
            "matrices are not supported"
        );
    }

    // The VQM, VQV, VQS, and VQ runtime transform types support it
    // The VQ and VQS types use the mesh rotation cache, the VQM and VQV types use the transform chains
    let vqs_clip = make_typed_clip(&clip, true);

    for runtime_type in [
        TransformRuntimeType::Vqmf,
        TransformRuntimeType::Vqvf,
        TransformRuntimeType::Vqsf,
        TransformRuntimeType::Vqf,
    ] {
        let mut type_settings = settings;
        type_settings.transform_runtime_type = runtime_type;

        // The 'vqsf' runtime type needs VQS tracks
        let type_clip = if runtime_type == TransformRuntimeType::Vqsf {
            &vqs_clip
        } else {
            &clip
        };
        let bytes =
            compress_track_list_with_base(type_clip, &type_settings, transform_base).unwrap();
        let type_tracks = AlignedBuffer::from_bytes(&bytes);

        let error = compression_error(type_clip, &type_tracks, &type_settings, transform_base);
        assert!(error >= 0.0, "positive error");
        assert!(error < 0.01, "{runtime_type:?}: error {error}");

        // VQ and VQS arithmetic do not use the non-uniform scale: we compare with VQV arithmetic only
        if runtime_type == TransformRuntimeType::Vqvf {
            let max_error = find_max_mesh_rotation_error(
                &type_tracks,
                &mesh_clip,
                None,
                AdditiveClipFormat::None,
            );
            assert!(max_error < 0.01, "translation error {max_error}");
        }
    }
}

#[test]
fn compression_in_mesh_rotation_space_with_a_base() {
    let settings = CompressionSettings::default_settings();

    let local_clip = make_clip();
    let mesh_clip = make_mesh_space_clip(&local_clip); // The object space reference
    let clip = make_mesh_rotation_space_clip(&local_clip);

    let (base_tracks, local_base_pose) = make_single_pose_base([1.1, 0.9, 1.0]);
    let base_pose = local_to_mesh_rotation_space(&local_base_pose);

    for base_format in [AdditiveClipFormat::Additive0, AdditiveClipFormat::Additive1] {
        // The additive clip is relative to the base in mesh rotation space
        let additive_clip =
            make_additive_clip(&clip, &base_pose, base_format, TransformSpace::MeshRotation);

        let transform_base = base(base_format, &base_tracks);
        let tracks = compress(&additive_clip, transform_base);

        let error = compression_error(&additive_clip, &tracks, &settings, transform_base);
        assert!(error >= 0.0, "positive error");
        assert!(error < 0.01, "{base_format:?}: error {error}");

        // Compression applies the base in mesh rotation space: with it, we find the object space reference
        let max_error =
            find_max_mesh_rotation_error(&tracks, &mesh_clip, Some(&base_pose), base_format);
        assert!(
            max_error < 0.01,
            "{base_format:?}: translation error {max_error}"
        );
    }
}

/// A base adapter that combines the transforms with the math of a built-in base format
struct BuiltinBaseAdapter(AdditiveClipFormat);

impl TransformBaseAdapter for BuiltinBaseAdapter {
    fn name(&self) -> &'static str {
        "builtin_base_adapter_t"
    }
    fn default_scale(&self) -> f32 {
        if self.0 == AdditiveClipFormat::Additive1 {
            0.0
        } else {
            1.0
        }
    }
    fn apply_base(&self, _transform_index: u32, base_transform: &Vqvf, transform: &Vqvf) -> Vqvf {
        apply_additive_to_base(self.0, base_transform, transform)
    }
}

/// A base adapter that combines the transforms as 'additive0', but it multiplies the translation of
/// each transform except the root by 100. The root does not use the base.
struct ScaledBaseAdapter;

impl TransformBaseAdapter for ScaledBaseAdapter {
    fn name(&self) -> &'static str {
        "scaled_base_adapter_t"
    }
    fn apply_base(&self, transform_index: u32, base_transform: &Vqvf, transform: &Vqvf) -> Vqvf {
        if transform_index == 0 {
            return *transform;
        }
        let scaled_transform = Vqvf {
            translation: transform.translation * Vector4f::splat(100.0),
            ..*transform
        };
        apply_additive_to_base(
            AdditiveClipFormat::Additive0,
            base_transform,
            &scaled_transform,
        )
    }
}

/// A base adapter with a default scale that is not valid
struct InvalidDefaultScaleBaseAdapter;

impl TransformBaseAdapter for InvalidDefaultScaleBaseAdapter {
    fn name(&self) -> &'static str {
        "invalid_default_scale_base_adapter_t"
    }
    fn default_scale(&self) -> f32 {
        0.5
    }
    fn apply_base(&self, _transform_index: u32, base_transform: &Vqvf, transform: &Vqvf) -> Vqvf {
        apply_additive_to_base(AdditiveClipFormat::Additive0, base_transform, transform)
    }
}

/// Returns a base without scale with the transform hierarchy of the clip
fn make_base_without_scale() -> TrackArray {
    let mut base_tracks = make_base();
    for track in base_tracks.tracks_mut() {
        for transform in track.vqvf_samples_mut().unwrap() {
            transform.scale = Vector4f::splat(1.0);
        }
    }
    base_tracks
}

#[test]
fn custom_base_format_names() {
    assert_eq!(AdditiveClipFormat::Custom.name(), "custom", "name");
    assert_eq!(
        AdditiveClipFormat::from_name(b"custom"),
        Some(AdditiveClipFormat::Custom),
        "parse"
    );
}

#[test]
fn transform_base_desc_t_validation_with_a_base_adapter() {
    let base_tracks = make_base();
    let additive0_adapter = BuiltinBaseAdapter(AdditiveClipFormat::Additive0);
    let additive1_adapter = BuiltinBaseAdapter(AdditiveClipFormat::Additive1);
    let invalid_adapter = InvalidDefaultScaleBaseAdapter;

    {
        let mut transform_base = TransformBase {
            format: AdditiveClipFormat::Custom,
            tracks: Some(&base_tracks),
            adapter: None,
        };
        assert!(transform_base.has_base(), "a base");
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_err(),
            "no base adapter"
        );

        transform_base.adapter = Some(&additive0_adapter);
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_ok(),
            "additive0 adapter"
        );

        transform_base.adapter = Some(&additive1_adapter);
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_ok(),
            "additive1 adapter"
        );

        transform_base.adapter = Some(&invalid_adapter);
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_err(),
            "the default scale is not 0.0 or 1.0"
        );

        transform_base.adapter = Some(&additive0_adapter);
        transform_base.tracks = None;
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_err(),
            "no base"
        );
    }

    {
        let mut transform_base = TransformBase {
            format: AdditiveClipFormat::Additive0,
            tracks: Some(&base_tracks),
            adapter: Some(&additive0_adapter),
        };
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_err(),
            "a base adapter without the custom base format"
        );

        transform_base.format = AdditiveClipFormat::None;
        transform_base.tracks = None;
        assert!(
            transform_base.is_valid(TransformSpace::Local).is_err(),
            "a base adapter without a base"
        );
    }

    {
        // The mesh rotation space supports the custom base format
        let transform_base = TransformBase {
            format: AdditiveClipFormat::Custom,
            tracks: Some(&base_tracks),
            adapter: Some(&additive0_adapter),
        };
        assert!(
            transform_base
                .is_valid(TransformSpace::MeshRotation)
                .is_ok(),
            "mesh rotation"
        );
    }
}

#[test]
fn compression_with_a_custom_base_format() {
    let settings = CompressionSettings::default_settings();

    let local_clip = make_clip();
    let mesh_clip = make_mesh_space_clip(&local_clip);
    let mesh_rotation_clip = make_mesh_rotation_space_clip(&local_clip);
    let base_tracks = make_base();
    let base_without_scale = make_base_without_scale();

    // With the math of a built-in base format, a base adapter gives the same compressed data and the same error
    for vqv_clip in [&local_clip, &mesh_clip, &mesh_rotation_clip] {
        let space = vqv_clip.transform_space();
        let vq_clip = make_typed_clip(vqv_clip, false);

        for base_format in [
            AdditiveClipFormat::Relative,
            AdditiveClipFormat::Additive0,
            AdditiveClipFormat::Additive1,
        ] {
            if space == TransformSpace::MeshRotation && base_format == AdditiveClipFormat::Relative
            {
                continue; // Not supported
            }

            let base_adapter = BuiltinBaseAdapter(base_format);

            // A clip with scale, and a clip without scale with a base without scale
            for (clip_index, (clip, clip_base)) in
                [(vqv_clip, &base_tracks), (&vq_clip, &base_without_scale)]
                    .into_iter()
                    .enumerate()
            {
                let message =
                    format!("space {space:?}, base format {base_format:?}, clip {clip_index}");

                let builtin_base = base(base_format, clip_base);
                let custom_base = TransformBase {
                    format: AdditiveClipFormat::Custom,
                    tracks: Some(clip_base),
                    adapter: Some(&base_adapter),
                };

                let builtin_tracks = compress(clip, builtin_base);
                let custom_tracks = compress(clip, custom_base);

                assert!(
                    are_equal(&builtin_tracks, &custom_tracks),
                    "{message}: same data"
                );
                assert_eq!(
                    tracks_of(&custom_tracks).default_scale(),
                    i32::from(base_format != AdditiveClipFormat::Additive1),
                    "{message}: default scale"
                );

                let mut context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
                context.initialize(tracks_of(&custom_tracks)).unwrap();

                let builtin_error =
                    calculate_compression_error(clip, &mut context, &settings, builtin_base)
                        .unwrap()
                        .error;
                let custom_error =
                    calculate_compression_error(clip, &mut context, &settings, custom_base)
                        .unwrap()
                        .error;
                assert!(
                    (custom_error - builtin_error).abs() <= 0.0,
                    "{message}: same error"
                );
                assert!(custom_error < 0.01, "{message}: error {custom_error}");
            }
        }
    }

    // Compression and the error measurement use the base adapter
    {
        let base_adapter = ScaledBaseAdapter;

        let builtin_base = base(AdditiveClipFormat::Additive0, &base_tracks);
        let custom_base = TransformBase {
            format: AdditiveClipFormat::Custom,
            tracks: Some(&base_tracks),
            adapter: Some(&base_adapter),
        };

        let builtin_tracks = compress(&local_clip, builtin_base);
        let custom_tracks = compress(&local_clip, custom_base);

        // With the base adapter, the error of the clip that we compress with the base adapter is small
        let custom_error = compression_error(&local_clip, &custom_tracks, &settings, custom_base);
        assert!(custom_error < 0.01, "error {custom_error}");

        // The clip that we compress with 'additive0' does not keep enough precision for the base adapter
        let builtin_error = compression_error(&local_clip, &builtin_tracks, &settings, custom_base);
        assert!(
            custom_error < builtin_error,
            "{custom_error} vs {builtin_error}"
        );

        // The base adapter needs more precision
        assert!(
            tracks_of(&custom_tracks).size() > tracks_of(&builtin_tracks).size(),
            "larger data"
        );
    }
}

#[test]
fn pre_process_with_a_custom_base_format() {
    let base_tracks = make_base();

    let settings = PreProcessSettings {
        actions: PreProcessActions::RECOMMENDED,
        precision_policy: PreProcessPrecisionPolicy::Lossy,
        ..PreProcessSettings::default()
    };

    // With the math of a built-in base format, a base adapter gives the same result
    for base_format in [
        AdditiveClipFormat::Relative,
        AdditiveClipFormat::Additive0,
        AdditiveClipFormat::Additive1,
    ] {
        let base_adapter = BuiltinBaseAdapter(base_format);

        let mut builtin_clip = make_clip();
        let mut builtin_settings = settings;
        builtin_settings.transform_base = base(base_format, &base_tracks);
        pre_process_track_list(&builtin_settings, &mut builtin_clip).unwrap();

        let mut custom_clip = make_clip();
        let mut custom_settings = builtin_settings;
        custom_settings.transform_base.format = AdditiveClipFormat::Custom;
        custom_settings.transform_base.adapter = Some(&base_adapter);
        pre_process_track_list(&custom_settings, &mut custom_clip).unwrap();

        assert_eq!(
            builtin_clip.track_type(),
            custom_clip.track_type(),
            "track type"
        );
        assert_eq!(
            builtin_clip.num_tracks(),
            custom_clip.num_tracks(),
            "number of tracks"
        );
        assert_eq!(
            builtin_clip.num_samples_per_track(),
            custom_clip.num_samples_per_track(),
            "number of samples"
        );

        for (builtin_track, custom_track) in builtin_clip.tracks().iter().zip(custom_clip.tracks())
        {
            assert_eq!(
                format!("{:?}", builtin_track.samples()),
                format!("{:?}", custom_track.samples()),
                "{base_format:?}: same samples"
            );
        }
    }

    // The custom base format requires a base adapter
    {
        let mut clip = make_clip();
        let mut invalid_settings = settings;
        invalid_settings.transform_base = base(AdditiveClipFormat::Custom, &base_tracks);
        assert!(
            pre_process_track_list(&invalid_settings, &mut clip).is_err(),
            "no base adapter"
        );
    }
}
