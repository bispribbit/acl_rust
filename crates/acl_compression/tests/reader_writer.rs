// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of the C++ test `tests/sources/io/test_reader_writer.cpp`: writes track lists of each
//! type to temporary `.acl.sjson` files, reads them back and checks that everything round trips
//! exactly. Also checks how the reader reads the transform space and the playback scale.
//!
//! The Animation Compression Library is MIT licensed:
//! Copyright (c) 2018 Nicholas Frechette & Animation Compression Library contributors.

// The writer writes files with `std`
#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "test helpers, like the tests that clippy.toml allows to index: a panic fails the test"
)]
#![expect(clippy::panic, reason = "a panic fails the test")]
#![expect(
    clippy::excessive_precision,
    reason = "the float literals of the C++ test"
)]

use core::sync::atomic::{AtomicU32, Ordering};
use std::path::PathBuf;

use acl_compression::io::clip_reader::ClipReaderErrorKind;
use acl_compression::io::{
    ClipReader, RawTrackList, SjsonFileType, write_track_list, write_track_list_with_settings,
};
use acl_compression::{
    CompressionLevel, CompressionSettings, ExtendedSample, SampleInterpolator, ScalarFormat, Track,
    TrackArray, TrackDescScalar, TrackDescTransform, TrackSamples, TransformSpace,
};
use acl_core::math::transform::{Vqf, Vqsf, Vqvf};
use acl_core::math::{Quatf, Vector4f};
use acl_core::{RotationFormat, TrackType, VectorFormat};

const NUM_TRACKS: u32 = 3;
const NUM_SAMPLES: u32 = 4;
const SAMPLE_RATE: f32 = 32.0;

/// `rtm::quat_from_euler`.
#[expect(
    clippy::suboptimal_flops,
    reason = "RTM computes without fused multiply-add"
)]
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

/// `rtm::vector_set(x, y, z)`: w is 0.
fn vector3(x: f32, y: f32, z: f32) -> Vector4f {
    Vector4f::new(x, y, z, 0.0)
}

/// `rtm::scalar_near_equal`.
fn near_equal(a: f32, b: f32, threshold: f32) -> bool {
    (a - b).abs() <= threshold
}

/// `rtm::vector_all_near_equal` of the first `N` components; `rtm::quat_near_equal` with 4.
fn all_near_equal<const N: usize>(a: [f32; 4], b: [f32; 4], threshold: f32) -> bool {
    a.iter()
        .zip(b.iter())
        .take(N)
        .all(|(&a, &b)| near_equal(a, b, threshold))
}

fn quat_near_equal(a: Quatf, b: Quatf) -> bool {
    all_near_equal::<4>(a.to_array(), b.to_array(), 0.0)
}

fn vector3_near_equal(a: Vector4f, b: Vector4f) -> bool {
    all_near_equal::<3>(a.to_array(), b.to_array(), 0.0)
}

fn vector4_near_equal(a: Vector4f, b: Vector4f) -> bool {
    all_near_equal::<4>(a.to_array(), b.to_array(), 0.0)
}

/// `get_temporary_filename`: a new file name in the temporary directory of the tests. WASI has no
/// temporary directory nor process id: the directory comes from Cargo and the runner gives access to it.
fn temporary_filename(prefix: &str) -> PathBuf {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    #[cfg(not(target_os = "wasi"))]
    let process_id = std::process::id();
    #[cfg(target_os = "wasi")]
    let process_id = 0;
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{prefix}{process_id}_{id}.acl.sjson"))
}

/// Writes the track list to a temporary file, reads the file, removes it, then reads the track
/// list back. Returns the file content and what was read.
fn round_trip(
    track_list: &TrackArray,
    settings: Option<&CompressionSettings>,
    prefix: &str,
) -> (Vec<u8>, RawTrackList) {
    let mut filename = PathBuf::new();
    let mut result = Ok(());
    for _ in 0..20 {
        filename = temporary_filename(prefix);

        // Write the clip to a temporary file
        result = settings.map_or_else(
            || write_track_list(track_list, &filename),
            |settings| write_track_list_with_settings(track_list, settings, &filename),
        );
        if result.is_ok() {
            break; // Everything worked, stop trying
        }
    }
    assert!(result.is_ok(), "write failed: {result:?}");

    let mut content = None;
    for _ in 0..20 {
        if let Ok(bytes) = std::fs::read(&filename) {
            content = Some(bytes);
            break; // File is open, all good
        }
        // Sleep a bit before trying again
        std::thread::sleep(core::time::Duration::from_secs(1));
    }
    let content = content.expect("the written file can be read");
    std::fs::remove_file(&filename).expect("the temporary file can be removed");

    // Read back the clip; as in C++, without the last character of the file
    let size = content.len() - 1;
    let mut reader = ClipReader::new(content.get(..size).expect("a non empty file"));
    assert_eq!(reader.file_type(), SjsonFileType::RawTrackList, "file type");
    let file_track_list = reader.read_raw_track_list().expect("a valid track list");
    (content, file_track_list)
}

/// The checks of the track list itself.
fn check_track_list(file: &TrackArray, reference: &TrackArray) {
    assert_eq!(
        file.num_samples_per_track(),
        reference.num_samples_per_track(),
        "num samples per track"
    );
    assert_eq!(file.sample_rate(), reference.sample_rate(), "sample rate");
    assert_eq!(file.num_tracks(), reference.num_tracks(), "num tracks");
    assert!(
        near_equal(file.duration(), reference.duration(), 1.0e-8),
        "duration"
    );
    assert_eq!(file.track_type(), reference.track_type(), "track type");
    assert_eq!(
        file.track_type().is_transform(),
        reference.track_type().is_transform(),
        "track category"
    );
}

/// The checks of a track, without its samples.
fn check_track(file: &Track, reference: &Track) {
    match (file.scalar_desc(), reference.scalar_desc()) {
        (Some(file_desc), Some(ref_desc)) => {
            assert_eq!(
                file_desc.output_index, ref_desc.output_index,
                "output index"
            );
            assert!(
                near_equal(file_desc.precision, ref_desc.precision, 0.0),
                "precision"
            );
        }
        (None, None) => {
            let file_desc = file.transform_desc().expect("a transform track");
            let ref_desc = reference.transform_desc().expect("a transform track");
            assert_eq!(
                file_desc.output_index, ref_desc.output_index,
                "output index"
            );
            assert_eq!(
                file_desc.parent_index, ref_desc.parent_index,
                "parent index"
            );
            assert!(
                near_equal(file_desc.precision, ref_desc.precision, 0.0),
                "precision"
            );
            assert!(
                near_equal(file_desc.shell_distance, ref_desc.shell_distance, 0.0),
                "shell distance"
            );
        }
        _ => panic!("the description types differ"),
    }
    assert_eq!(file.num_samples(), reference.num_samples(), "num samples");
    assert_eq!(
        file.output_index(),
        reference.output_index(),
        "output index"
    );
    assert_eq!(file.sample_rate(), reference.sample_rate(), "sample rate");
    assert_eq!(file.track_type(), reference.track_type(), "type");
    assert_eq!(
        file.track_type().is_transform(),
        reference.track_type().is_transform(),
        "category"
    );
}

/// Checks the tracks, and each pair of samples with `check_samples`.
fn check_tracks(
    file: &TrackArray,
    reference: &TrackArray,
    check_samples: impl Fn(&TrackSamples, &TrackSamples, usize),
) {
    for track_index in 0..NUM_TRACKS {
        let ref_track = reference.track(track_index);
        let file_track = file.track(track_index);
        check_track(file_track, ref_track);
        for sample_index in 0..NUM_SAMPLES as usize {
            check_samples(file_track.samples(), ref_track.samples(), sample_index);
        }
    }
}

const fn scalar_desc() -> TrackDescScalar {
    TrackDescScalar {
        output_index: 0,
        precision: 0.001,
    }
}

const fn scalar_track(samples: TrackSamples) -> Track {
    Track::new_scalar(scalar_desc(), samples, SAMPLE_RATE)
}

const fn constant<T>(value: T) -> ExtendedSample<T> {
    ExtendedSample {
        value,
        interpolator: SampleInterpolator::Constant,
    }
}

const fn linear<T>(value: T) -> ExtendedSample<T> {
    ExtendedSample {
        value,
        interpolator: SampleInterpolator::Linear,
    }
}

/// Two constant samples then two linear samples, as the C++ extended tests do.
fn extended<T>(values: [T; 4]) -> Vec<ExtendedSample<T>> {
    let [a, b, c, d] = values;
    vec![constant(a), constant(b), linear(c), linear(d)]
}

// The sample values of the scalar tests: each track has 4 samples of 4 components, the tests use
// the first components.
const VALUES: [[[f32; 4]; 4]; 3] = [
    [
        [1.0, 3123.0, 315.13, 123.31],
        [2.333, 321.13, 31.66, 7154.1],
        [3.123, 81.0, 913.13, 9817.8135],
        [4.5, 91.13, 41.135, 755.12345],
    ],
    [
        [12.0, 91.013, 9991.13, 813.97],
        [21.1231, 911.14, 825.12351, 321.517],
        [3.1444123, 113.44, 913.51, 6136.613],
        [421.5156, 913901.0, 184.6981, 41.1254],
    ],
    [
        [11.61, 90.13, 918.011, 31.13],
        [23313.367, 13.3, 913.813, 8997.1],
        [313.7876, 931.2, 8123.123, 813.76],
        [4441.514, 913.56, 813.61, 873.612],
    ],
];

/// The first `N` components of the samples of a scalar test track.
fn values<const N: usize>(track_index: usize) -> [[f32; N]; 4] {
    VALUES[track_index].map(|sample| core::array::from_fn(|i| sample[i]))
}

fn scalar_track_list(make_samples: impl Fn(usize) -> TrackSamples) -> TrackArray {
    TrackArray::from_tracks(
        (0..NUM_TRACKS as usize)
            .map(|i| scalar_track(make_samples(i)))
            .collect(),
    )
}

#[test]
fn sjson_clip_reader_writer() {
    let make_track =
        |desc: TrackDescTransform, rotation: Quatf, translation: Vector4f, scale: Vector4f| {
            let mut track = Track::reserve_vqvf(desc, NUM_SAMPLES, SAMPLE_RATE);
            let samples = track.vqvf_samples_mut().expect("vqvf");
            samples[0] = Vqvf {
                rotation,
                translation,
                scale,
            };
            for (i, sample) in samples.iter_mut().enumerate().skip(1) {
                let alpha = 0.1 * i as f32;
                *sample = Vqvf {
                    rotation: Quatf::lerp(Quatf::identity(), rotation, alpha),
                    translation: Vector4f::lerp(Vector4f::zero(), translation, alpha),
                    scale: Vector4f::lerp(Vector4f::zero(), scale, alpha),
                };
            }
            track
        };

    let desc0 = TrackDescTransform {
        output_index: 0,
        precision: 0.001,
        ..TrackDescTransform::default()
    };
    let mut track0 = make_track(
        desc0,
        quat_from_euler(0.1, 0.5, 1.2),
        vector3(0.0, 0.6, 2.3),
        vector3(1.4, 2.1, 0.2),
    );
    track0.set_name("track 0");

    let desc1 = TrackDescTransform {
        output_index: 0,
        precision: 0.001,
        parent_index: 0,
        shell_distance: 0.1241,
        ..TrackDescTransform::default()
    };
    let mut track1 = make_track(
        desc1,
        quat_from_euler(1.1, 1.5, 1.7),
        vector3(0.0221, 10.6, 22.3),
        vector3(1.451, 24.1, 10.2),
    );
    track1.set_name("track 1");

    let track2 = make_track(
        desc1,
        quat_from_euler(1.11, 1.5333, 0.17),
        vector3(30.0221, 101.6, 22.3214),
        vector3(21.451, 244.1, 100.2),
    );

    let mut track_list = TrackArray::from_tracks(vec![track0, track1, track2]);
    track_list.set_name("some track list");

    // Not the default values, the playback scale has no exact decimal form
    track_list.set_transform_space(TransformSpace::Mesh);
    track_list.set_playback_scale(2.3);

    let settings = CompressionSettings {
        level: CompressionLevel::High,
        rotation_format: RotationFormat::QuatfDropWVariable,
        scale_format: VectorFormat::Vector3fVariable,
        translation_format: VectorFormat::Vector3fVariable,
        scalar_format: ScalarFormat::ScalarfVariable,
        ..CompressionSettings::default()
    };

    let (_, file_clip) = round_trip(&track_list, Some(&settings), "clip_");

    assert_eq!(file_clip.settings, Some(settings), "settings");

    let file_list = &file_clip.track_list;
    check_track_list(file_list, &track_list);
    assert_eq!(file_list.name(), track_list.name(), "name");
    assert_eq!(
        file_list.transform_space(),
        TransformSpace::Mesh,
        "transform space"
    );
    assert_eq!(
        file_list.playback_scale().to_bits(),
        track_list.playback_scale().to_bits(),
        "playback scale"
    );

    for track_index in 0..NUM_TRACKS {
        let ref_track = track_list.track(track_index);
        let file_track = file_list.track(track_index);
        check_track(file_track, ref_track);
        assert_eq!(file_track.name(), ref_track.name(), "track name");

        let ref_samples = ref_track.vqvf_samples().expect("vqvf");
        let file_samples = file_track.vqvf_samples().expect("vqvf");
        for (ref_sample, file_sample) in ref_samples.iter().zip(file_samples) {
            assert!(
                quat_near_equal(ref_sample.rotation, file_sample.rotation),
                "rotation"
            );
            assert!(
                vector3_near_equal(ref_sample.translation, file_sample.translation),
                "translation"
            );
            assert!(
                vector3_near_equal(ref_sample.scale, file_sample.scale),
                "scale"
            );
        }
    }
}

/// The checks of the scalar tests: each component of each sample matches exactly.
fn check_scalar_samples<const N: usize>(file: &TrackSamples, reference: &TrackSamples, i: usize) {
    let components = |samples: &TrackSamples| -> ([f32; 4], Option<SampleInterpolator>) {
        let pad = |v: &[f32]| core::array::from_fn(|c| v.get(c).copied().unwrap_or(0.0));
        match samples {
            TrackSamples::Float1(v) => (pad(&[v[i]]), None),
            TrackSamples::Float2(v) => (pad(&v[i]), None),
            TrackSamples::Float3(v) => (pad(&v[i]), None),
            TrackSamples::Float4(v) => (v[i], None),
            TrackSamples::Vector4(v) => (v[i].to_array(), None),
            TrackSamples::Float1Ex(v) => (pad(&[v[i].value]), Some(v[i].interpolator)),
            TrackSamples::Float2Ex(v) => (pad(&v[i].value), Some(v[i].interpolator)),
            TrackSamples::Float3Ex(v) => (pad(&v[i].value), Some(v[i].interpolator)),
            TrackSamples::Float4Ex(v) => (v[i].value, Some(v[i].interpolator)),
            TrackSamples::Vector4Ex(v) => (v[i].value.to_array(), Some(v[i].interpolator)),
            other => panic!("not a scalar track: {other:?}"),
        }
    };
    let (ref_value, ref_interpolator) = components(reference);
    let (file_value, file_interpolator) = components(file);
    assert_eq!(ref_interpolator, file_interpolator, "interpolator");
    assert!(
        all_near_equal::<N>(ref_value, file_value, 0.0),
        "sample {i}: {ref_value:?} != {file_value:?}"
    );
}

fn scalar_test<const N: usize>(track_list: &TrackArray, prefix: &str) {
    let (_, file_track_list) = round_trip(track_list, None, prefix);
    check_track_list(&file_track_list.track_list, track_list);
    check_tracks(
        &file_track_list.track_list,
        track_list,
        check_scalar_samples::<N>,
    );
}

#[test]
fn sjson_track_list_reader_writer_float1f() {
    let list = scalar_track_list(|t| TrackSamples::Float1(values::<1>(t).map(|v| v[0]).to_vec()));
    scalar_test::<1>(&list, "list_float1f_");
}

#[test]
fn sjson_track_list_reader_writer_float1f_ex() {
    let list =
        scalar_track_list(|t| TrackSamples::Float1Ex(extended(values::<1>(t).map(|v| v[0]))));
    scalar_test::<1>(&list, "list_float1f_ex_");
}

#[test]
fn sjson_track_list_reader_writer_float2f() {
    let list = scalar_track_list(|t| TrackSamples::Float2(values::<2>(t).to_vec()));
    scalar_test::<2>(&list, "list_float2f_");
}

#[test]
fn sjson_track_list_reader_writer_float2f_ex() {
    let list = scalar_track_list(|t| TrackSamples::Float2Ex(extended(values::<2>(t))));
    scalar_test::<2>(&list, "list_float2f_ex_");
}

#[test]
fn sjson_track_list_reader_writer_float3f() {
    let list = scalar_track_list(|t| TrackSamples::Float3(values::<3>(t).to_vec()));
    scalar_test::<3>(&list, "list_float3f_");
}

#[test]
fn sjson_track_list_reader_writer_float3f_ex() {
    let list = scalar_track_list(|t| TrackSamples::Float3Ex(extended(values::<3>(t))));
    scalar_test::<3>(&list, "list_float3f_ex_");
}

#[test]
fn sjson_track_list_reader_writer_float4f() {
    let list = scalar_track_list(|t| TrackSamples::Float4(values::<4>(t).to_vec()));
    scalar_test::<4>(&list, "list_float4f_");
}

#[test]
fn sjson_track_list_reader_writer_float4f_ex() {
    let list = scalar_track_list(|t| TrackSamples::Float4Ex(extended(values::<4>(t))));
    scalar_test::<4>(&list, "list_float4f_ex_");
}

fn vector4(v: [f32; 4]) -> Vector4f {
    Vector4f::new(v[0], v[1], v[2], v[3])
}

#[test]
fn sjson_track_list_reader_writer_vector4f() {
    let list = scalar_track_list(|t| TrackSamples::Vector4(values::<4>(t).map(vector4).to_vec()));
    scalar_test::<4>(&list, "list_vector4f_");
}

#[test]
fn sjson_track_list_reader_writer_vector4f_ex() {
    let list =
        scalar_track_list(|t| TrackSamples::Vector4Ex(extended(values::<4>(t).map(vector4))));
    scalar_test::<4>(&list, "list_vector4f_ex_");
}

/// The descriptions of the `vqf` and `vqsf` tests, with the default scale of the first one.
fn transform_descs(default_scale: Vector4f) -> (TrackDescTransform, TrackDescTransform) {
    let desc0 = TrackDescTransform {
        output_index: 0,
        precision: 0.001,
        shell_distance: 0.1233,
        default_value: Vqvf {
            rotation: quat_from_euler(0.1, 0.5, 1.2),
            translation: vector3(1.0, 2.0, 3.0),
            scale: default_scale,
        },
        ..TrackDescTransform::default()
    };
    let desc1 = TrackDescTransform {
        output_index: 2,
        parent_index: 0,
        precision: 0.01,
        shell_distance: 3.5,
        ..TrackDescTransform::default()
    };
    (desc0, desc1)
}

// The rotations (euler angles) and translations of the `vqf` and `vqsf` tests
const TRANSFORMS: [[([f32; 3], [f32; 3]); 4]; 3] = [
    [
        ([0.1, 0.5, 1.2], [0.0, 0.6, 2.3]),
        ([1.1, 1.5, 1.7], [0.02, 0.13, 3.123]),
        ([2.1, 2.5, 2.2], [0.21, 2.66, 1.33]),
        ([3.1, 3.5, 3.2], [1.21, 9.66, 21.33]),
    ],
    [
        ([10.1, 0.25, 91.2], [81.0, 0.6, 2.33]),
        ([21.1, 11.5, 13.2], [8.02, 2.13, 13.13]),
        ([32.1, 2.53, 2.24], [8.21, 12.66, 41.33]),
        ([43.1, 3.25, 73.2], [81.21, 91.66, 51.33]),
    ],
    [
        ([1.1, 0.5, 1.2], [-5.0, 0.0, 9.0]),
        ([2.1, 1.5, 1.7], [-4.0, 0.5, 8.0]),
        ([3.1, 2.5, 2.2], [-3.0, 1.0, 7.0]),
        ([4.1, 3.5, 3.2], [-2.0, 1.5, 6.0]),
    ],
];

/// The rotation and translation of a sample of the `vqf` and `vqsf` tests.
fn transform(track_index: usize, sample_index: usize) -> (Quatf, Vector4f) {
    let ([pitch, yaw, roll], [x, y, z]) = TRANSFORMS[track_index][sample_index];
    (quat_from_euler(pitch, yaw, roll), vector3(x, y, z))
}

/// Track 0 uses desc0, track 1 desc1, track 2 desc0 with output index 1 and parent index 1.
fn transform_track_list(
    default_scale: Vector4f,
    make_samples: impl Fn(usize) -> TrackSamples,
) -> TrackArray {
    let (desc0, desc1) = transform_descs(default_scale);
    let desc2 = TrackDescTransform {
        output_index: 1,
        parent_index: 1,
        ..desc0
    };
    let tracks = [desc0, desc1, desc2]
        .into_iter()
        .enumerate()
        .map(|(i, desc)| Track::new_transform(desc, make_samples(i), SAMPLE_RATE))
        .collect();
    TrackArray::from_tracks(tracks)
}

/// The checks of the `vqf` and `vqsf` tests; `file_default_scale` is the default scale that the
/// file has for a reference default scale.
fn check_transform_track_list(
    file: &TrackArray,
    reference: &TrackArray,
    track_type: TrackType,
    file_default_scale: impl Fn(Vector4f) -> Vector4f,
) {
    assert_eq!(
        file.num_samples_per_track(),
        reference.num_samples_per_track(),
        "num samples per track"
    );
    assert_eq!(file.sample_rate(), reference.sample_rate(), "sample rate");
    assert_eq!(file.num_tracks(), reference.num_tracks(), "num tracks");
    assert!(
        near_equal(file.duration(), reference.duration(), 1.0e-8),
        "duration"
    );
    assert_eq!(file.track_type(), track_type, "track type");
    assert!(file.track_type().is_transform(), "track category");

    for track_index in 0..NUM_TRACKS {
        let ref_track = reference.track(track_index);
        let file_track = file.track(track_index);

        let ref_desc = ref_track.transform_desc().expect("a transform track");
        let file_desc = file_track.transform_desc().expect("a transform track");
        assert_eq!(
            file_desc.output_index, ref_desc.output_index,
            "output index"
        );
        assert_eq!(
            file_desc.parent_index, ref_desc.parent_index,
            "parent index"
        );
        assert!(
            near_equal(file_desc.precision, ref_desc.precision, 0.0),
            "precision"
        );
        assert!(
            near_equal(file_desc.shell_distance, ref_desc.shell_distance, 0.0),
            "shell distance"
        );
        assert!(
            quat_near_equal(
                file_desc.default_value.rotation,
                ref_desc.default_value.rotation
            ),
            "default rotation"
        );
        assert!(
            vector3_near_equal(
                file_desc.default_value.translation,
                ref_desc.default_value.translation
            ),
            "default translation"
        );
        assert!(
            vector3_near_equal(
                file_desc.default_value.scale,
                file_default_scale(ref_desc.default_value.scale)
            ),
            "default scale"
        );
        assert_eq!(
            file_track.num_samples(),
            ref_track.num_samples(),
            "num samples"
        );
        assert_eq!(
            file_track.output_index(),
            ref_track.output_index(),
            "output index"
        );
        assert_eq!(
            file_track.sample_rate(),
            ref_track.sample_rate(),
            "sample rate"
        );
        assert_eq!(file_track.track_type(), track_type, "type");
        assert!(file_track.track_type().is_transform(), "category");
    }
}

fn file_text(content: &[u8]) -> &str {
    core::str::from_utf8(content).expect("the file is ASCII")
}

#[test]
fn sjson_track_list_reader_writer_vqf() {
    let track_list = transform_track_list(Vector4f::splat(1.0), |t| {
        TrackSamples::Vq(
            (0..NUM_SAMPLES as usize)
                .map(|s| {
                    let (rotation, translation) = transform(t, s);
                    Vqf {
                        rotation,
                        translation,
                    }
                })
                .collect(),
        )
    });
    assert!(track_list.is_valid().is_ok(), "valid track list");

    let (content, file_track_list) = round_trip(&track_list, None, "list_vqf_");

    // The file has no scale: the type is vqf, and there is no bind scale
    let text = file_text(&content);
    assert!(text.contains("\"vqf\""), "vqf type");
    assert!(!text.contains("bind_scale"), "no bind scale");

    let file = &file_track_list.track_list;
    check_transform_track_list(file, &track_list, TrackType::Vqf, |_| Vector4f::splat(1.0));
    for track_index in 0..NUM_TRACKS {
        let (TrackSamples::Vq(ref_samples), TrackSamples::Vq(file_samples)) = (
            track_list.track(track_index).samples(),
            file.track(track_index).samples(),
        ) else {
            panic!("vqf samples");
        };
        for (ref_sample, file_sample) in ref_samples.iter().zip(file_samples) {
            assert!(
                quat_near_equal(ref_sample.rotation, file_sample.rotation),
                "rotation"
            );
            assert!(
                vector3_near_equal(ref_sample.translation, file_sample.translation),
                "translation"
            );
        }
    }
}

#[test]
fn sjson_track_list_reader_writer_vqsf() {
    const SCALES: [[f32; 4]; 3] = [
        [1.0, 1.5, 0.5, 2.0],
        [0.25, 3.0, 1.25, 0.75],
        [1.0, 2.5, 0.1, 4.0],
    ];
    let track_list = transform_track_list(vector3(1.5, 2.0, 2.5), |t| {
        TrackSamples::Vqs(
            (0..NUM_SAMPLES as usize)
                .map(|s| {
                    let (rotation, translation) = transform(t, s);
                    Vqsf::new(rotation, translation, SCALES[t][s])
                })
                .collect(),
        )
    });
    assert!(track_list.is_valid().is_ok(), "valid track list");

    let (content, file_track_list) = round_trip(&track_list, None, "list_vqsf_");

    // The file has a uniform scale: the type is vqsf
    let text = file_text(&content);
    assert!(text.contains("\"vqsf\""), "vqsf type");
    assert!(text.contains("bind_scale"), "bind scale");

    let file = &file_track_list.track_list;
    // A VQS track has a uniform scale: the file has the X component of the default scale
    check_transform_track_list(file, &track_list, TrackType::Vqsf, Vector4f::dup_x);
    for track_index in 0..NUM_TRACKS {
        let (TrackSamples::Vqs(ref_samples), TrackSamples::Vqs(file_samples)) = (
            track_list.track(track_index).samples(),
            file.track(track_index).samples(),
        ) else {
            panic!("vqsf samples");
        };
        for (ref_sample, file_sample) in ref_samples.iter().zip(file_samples) {
            assert!(
                quat_near_equal(ref_sample.rotation, file_sample.rotation),
                "rotation"
            );
            assert!(
                vector4_near_equal(ref_sample.translation_scale, file_sample.translation_scale),
                "translation and scale"
            );
        }
    }
}

/// A raw clip with one bone, its samples use the default values.
fn make_clip(header_lines: &str) -> String {
    let mut clip = String::new();
    clip += "version = 6\n";
    clip += "clip =\n{\n";
    clip += "\tname = \"test\"\n";
    clip += "\tnum_samples = 2\n";
    clip += "\tsample_rate = 30\n";
    clip += header_lines;
    clip += "}\n";
    clip += "bones =\n[\n\t{\n\t\tname = \"root\"\n\t\tparent = \"\"\n\t\tvertex_distance = 1.0\n\t}\n]\n";
    clip += "tracks =\n[\n\t{\n\t\tname = \"root\"\n\t}\n]\n";
    clip
}

#[test]
fn sjson_clip_reader_transform_space() {
    {
        // Without the key, the transform space is local
        let clip = make_clip("");
        let mut reader = ClipReader::new(clip.as_bytes());
        assert_eq!(reader.file_type(), SjsonFileType::RawClip, "file type");

        let file_clip = reader.read_raw_clip().expect("a valid clip");
        assert_eq!(
            file_clip.track_list.transform_space(),
            TransformSpace::Local,
            "default"
        );
        assert_eq!(file_clip.track_list.num_tracks(), 1, "num tracks");
    }

    for (line, space) in [
        ("\ttransform_space = \"local\"\n", TransformSpace::Local),
        ("\ttransform_space = \"mesh\"\n", TransformSpace::Mesh),
    ] {
        let clip = make_clip(line);
        let file_clip = ClipReader::new(clip.as_bytes())
            .read_raw_clip()
            .expect("a valid clip");
        assert_eq!(file_clip.track_list.transform_space(), space, "{line}");
    }

    {
        let clip = make_clip("\ttransform_space = \"unknown\"\n");
        let error = ClipReader::new(clip.as_bytes())
            .read_raw_clip()
            .expect_err("an unknown transform space");
        assert_eq!(
            error.kind,
            ClipReaderErrorKind::InvalidTransformSpace,
            "error"
        );
    }
}

#[test]
fn sjson_clip_reader_playback_scale() {
    let header = |playback_scale_line: &str| {
        make_clip(&format!(
            "\ttransform_space = \"local\"\n{playback_scale_line}"
        ))
    };

    {
        // Without the key, the playback scale is 1.0
        let clip = header("");
        let file_clip = ClipReader::new(clip.as_bytes())
            .read_raw_clip()
            .expect("a valid clip");
        assert_eq!(
            file_clip.track_list.playback_scale().to_bits(),
            1.0_f32.to_bits(),
            "default"
        );
    }

    {
        let clip = header("\tplayback_scale = 2.5\n");
        let file_clip = ClipReader::new(clip.as_bytes())
            .read_raw_clip()
            .expect("a valid clip");
        assert_eq!(
            file_clip.track_list.playback_scale().to_bits(),
            2.5_f32.to_bits(),
            "playback scale"
        );
        assert!(file_clip.track_list.is_valid().is_ok(), "valid");
    }

    // The playback scale must be positive
    for invalid_line in ["\tplayback_scale = 0.0\n", "\tplayback_scale = -1.0\n"] {
        let clip = header(invalid_line);
        let error = ClipReader::new(clip.as_bytes())
            .read_raw_clip()
            .expect_err("an invalid playback scale");
        assert_eq!(
            error.kind,
            ClipReaderErrorKind::PositiveValueExpected,
            "{invalid_line}"
        );
    }
}
