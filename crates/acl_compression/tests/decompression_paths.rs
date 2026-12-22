// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Compresses small synthetic clips with every format, track type and feature, then decompresses them through
//! every path: seek with each rounding policy and looping policy, `decompress_tracks`, `decompress_track`, the
//! default and all-features settings. The clips are small so that the test also runs under Miri, which checks the
//! `unsafe` code of decompression: `cargo +nightly miri test -p acl_compression --test decompression_paths`.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "test helpers, like the tests that clippy.toml allows to index: a panic fails the test"
)]

use acl_compression::{
    CompressionLevel, CompressionSettings, ExtendedSample, SampleInterpolator, Track, TrackArray,
    TrackDescScalar, TrackDescTransform, TrackSamples, compress_track_list,
};
use acl_core::math::transform::{Vqf, Vqsf, Vqvf};
use acl_core::math::{Quatf, Vector4f};
use acl_core::{
    AlignedBuffer, CompressedTracks, INVALID_TRACK_INDEX, RotationFormat, SampleLoopingPolicy,
    SampleRoundingPolicy, VectorFormat,
};
use acl_decompression::{
    AllFeaturesDecompressionSettings, DecompressionContext, DecompressionSettings,
    DefaultScalarDecompressionSettings, DefaultSubTrackMode, DefaultTransformDecompressionSettings,
    TrackWriter,
};

const NUM_BONES: u32 = 4;
const NUM_SAMPLES: u32 = 9;
const SAMPLE_RATE: f32 = 30.0;

const ROUNDING_POLICIES: [SampleRoundingPolicy; 4] = [
    SampleRoundingPolicy::None,
    SampleRoundingPolicy::Floor,
    SampleRoundingPolicy::Ceil,
    SampleRoundingPolicy::Nearest,
];

/// A writer that keeps every sub-track, with a configurable rounding policy per track.
struct Writer<const MODE: u8> {
    transforms: Vec<Vqvf>,
    values: Vec<Vector4f>,
    rounding_policy: SampleRoundingPolicy,
}

const SKIPPED: u8 = 0;
const CONSTANT: u8 = 1;
const VARIABLE: u8 = 2;

const fn mode(mode: u8) -> DefaultSubTrackMode {
    match mode {
        SKIPPED => DefaultSubTrackMode::Skipped,
        CONSTANT => DefaultSubTrackMode::Constant,
        _ => DefaultSubTrackMode::Variable,
    }
}

impl<const MODE: u8> Writer<MODE> {
    fn new(num_tracks: u32) -> Self {
        Self {
            transforms: vec![Vqvf::identity(); num_tracks as usize],
            values: vec![Vector4f::zero(); num_tracks as usize],
            rounding_policy: SampleRoundingPolicy::Nearest,
        }
    }
}

impl<const MODE: u8> TrackWriter for Writer<MODE> {
    const DEFAULT_ROTATION_MODE: DefaultSubTrackMode = mode(MODE);
    const DEFAULT_TRANSLATION_MODE: DefaultSubTrackMode = mode(MODE);
    const DEFAULT_SCALE_MODE: DefaultSubTrackMode = mode(MODE);

    fn rounding_policy(
        &self,
        seek_policy: SampleRoundingPolicy,
        track_index: u32,
    ) -> SampleRoundingPolicy {
        if seek_policy == SampleRoundingPolicy::PerTrack {
            // Each track uses another policy
            ROUNDING_POLICIES[(track_index as usize + self.rounding_policy as usize) % 4]
        } else {
            seek_policy
        }
    }
    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        self.transforms[track_index as usize].rotation = rotation;
    }
    fn write_translation(&mut self, track_index: u32, translation: Vector4f) {
        self.transforms[track_index as usize].translation = translation;
    }
    fn write_scale(&mut self, track_index: u32, scale: Vector4f) {
        self.transforms[track_index as usize].scale = scale;
    }
    fn write_float1(&mut self, track_index: u32, value: f32) {
        self.values[track_index as usize] = Vector4f::new(value, 0.0, 0.0, 0.0);
    }
    fn write_float2(&mut self, track_index: u32, value: Vector4f) {
        self.values[track_index as usize] = value;
    }
    fn write_float3(&mut self, track_index: u32, value: Vector4f) {
        self.values[track_index as usize] = value;
    }
    fn write_float4(&mut self, track_index: u32, value: Vector4f) {
        self.values[track_index as usize] = value;
    }
    fn write_vector4(&mut self, track_index: u32, value: Vector4f) {
        self.values[track_index as usize] = value;
    }
}

/// A synthetic transform: bone 0 is constant, bone 1 has a default rotation and an animated translation, the
/// others are animated. Bone 3 has a non-uniform animated scale.
fn transform(bone: u32, sample: u32) -> Vqvf {
    let t = sample as f32 / SAMPLE_RATE;
    let b = bone as f32;
    match bone {
        0 => Vqvf {
            rotation: Quatf::new(0.0, 0.0, 0.38268343, 0.9238795),
            translation: Vector4f::new(1.0, 2.0, 3.0, 0.0),
            scale: Vector4f::splat(1.0),
        },
        1 => Vqvf {
            rotation: Quatf::identity(),
            translation: Vector4f::new((t * 3.0).sin(), 0.5, t, 0.0),
            scale: Vector4f::splat(1.0),
        },
        _ => {
            let angle = t * (1.0 + b) * 0.5;
            let (s, c) = angle.sin_cos();
            let scale = if bone == 3 {
                Vector4f::new(1.0 + t, 0.5f32.mul_add(-t, 1.0), 1.0, 0.0)
            } else {
                Vector4f::splat(1.0)
            };
            Vqvf {
                rotation: Quatf::new(s * 0.6, s * 0.8, 0.0, c),
                translation: Vector4f::new(b, (t * 2.0).cos() * b, -t, 0.0),
                scale,
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum TransformKind {
    Vqv,
    Vq,
    Vqs,
}

fn transform_tracks(
    kind: TransformKind,
    looping_policy: SampleLoopingPolicy,
    strip_bone: bool,
) -> TrackArray {
    let tracks = (0..NUM_BONES)
        .map(|bone| {
            let desc = TrackDescTransform {
                output_index: if strip_bone && bone == 2 {
                    INVALID_TRACK_INDEX
                } else {
                    bone - u32::from(strip_bone && bone > 2)
                },
                parent_index: if bone == 0 {
                    INVALID_TRACK_INDEX
                } else {
                    bone - 1
                },
                precision: 0.001,
                ..TrackDescTransform::default()
            };
            let samples = (0..NUM_SAMPLES).map(|sample| transform(bone, sample));
            let samples = match kind {
                TransformKind::Vqv => TrackSamples::Vqv(samples.collect()),
                TransformKind::Vq => TrackSamples::Vq(
                    samples
                        .map(|t| Vqf {
                            rotation: t.rotation,
                            translation: t.translation,
                        })
                        .collect(),
                ),
                TransformKind::Vqs => TrackSamples::Vqs(
                    samples
                        .map(|t| {
                            let [x, y, z, _] = t.translation.to_array();
                            Vqsf {
                                rotation: t.rotation,
                                translation_scale: Vector4f::new(x, y, z, t.scale.x()),
                            }
                        })
                        .collect(),
                ),
            };
            Track::new_transform(desc, samples, SAMPLE_RATE)
        })
        .collect();
    let mut list = TrackArray::from_tracks(tracks);
    list.set_looping_policy(looping_policy);
    list
}

fn compress(list: &TrackArray, settings: &CompressionSettings) -> AlignedBuffer {
    let bytes = compress_track_list(list, settings).expect("compression succeeds");
    AlignedBuffer::from_bytes(&bytes)
}

/// Every decompression path of `S` over the tracks
fn decompress_all<S: DecompressionSettings>(tracks: CompressedTracks<'_>) {
    let mut context = DecompressionContext::<S>::new();
    context
        .initialize(tracks)
        .expect("the settings support the tracks");
    let num_tracks = tracks.num_tracks();
    let duration = tracks.finite_duration(tracks.looping_policy());
    let mut skipped = Writer::<SKIPPED>::new(num_tracks);
    let mut constant = Writer::<CONSTANT>::new(num_tracks);
    let mut variable = Writer::<VARIABLE>::new(num_tracks);
    let sample_times = [
        -0.1,
        0.0,
        0.01,
        duration * 0.37,
        duration * 0.5,
        duration,
        duration + 1.0,
    ];
    for (step, sample_time) in sample_times.into_iter().enumerate() {
        for policy in ROUNDING_POLICIES
            .into_iter()
            .chain([SampleRoundingPolicy::PerTrack])
        {
            if policy == SampleRoundingPolicy::PerTrack && !S::is_per_track_rounding_supported() {
                continue;
            }
            skipped.rounding_policy = ROUNDING_POLICIES[step % 4];
            context.seek(sample_time, policy);
            context.decompress_tracks(&mut skipped);
            context.decompress_tracks(&mut constant);
            context.decompress_tracks(&mut variable);
            for track_index in 0..num_tracks {
                context.decompress_track(track_index, &mut skipped);
            }
            assert!(
                skipped
                    .transforms
                    .iter()
                    .all(|t| t.rotation.to_vector().x().is_finite()),
                "every decompressed rotation is finite"
            );
            assert!(
                skipped.values.iter().all(|v| v.x().is_finite()),
                "every decompressed scalar is finite"
            );
        }
    }
}

fn test_transforms(
    settings: &CompressionSettings,
    kind: TransformKind,
    looping_policy: SampleLoopingPolicy,
) {
    for strip_bone in [false, true] {
        let list = transform_tracks(kind, looping_policy, strip_bone);
        let buffer = compress(&list, settings);
        let tracks =
            CompressedTracks::new(buffer.as_bytes(), true).expect("valid compressed tracks");
        decompress_all::<AllFeaturesDecompressionSettings>(tracks);
        if settings.rotation_format == RotationFormat::QuatfDropLargestVariable
            && settings.translation_format == VectorFormat::Vector3fVariable
        {
            decompress_all::<DefaultTransformDecompressionSettings>(tracks);
        }
    }
}

fn settings_with(rotation: RotationFormat, vector: VectorFormat) -> CompressionSettings {
    let is_variable = rotation.is_variable() || vector.is_variable();
    let mut settings = CompressionSettings {
        level: CompressionLevel::Lowest,
        rotation_format: rotation,
        translation_format: vector,
        scale_format: vector,
        ..CompressionSettings::default_settings()
    };
    if !is_variable {
        // Full precision formats have no contributing error, thus no keyframe stripping
        settings.keyframe_stripping =
            acl_compression::CompressionKeyframeStrippingSettings::default();
    }
    settings
}

#[test]
fn transform_formats() {
    let rotations = [
        RotationFormat::QuatfFull,
        RotationFormat::QuatfDropWFull,
        RotationFormat::QuatfDropWVariable,
        RotationFormat::QuatfDropLargestFull,
        RotationFormat::QuatfDropLargestVariable,
    ];
    for rotation in rotations {
        for vector in [VectorFormat::Vector3fFull, VectorFormat::Vector3fVariable] {
            test_transforms(
                &settings_with(rotation, vector),
                TransformKind::Vqv,
                SampleLoopingPolicy::Clamp,
            );
        }
    }
}

#[test]
fn transform_track_types_and_looping() {
    let settings = settings_with(
        RotationFormat::QuatfDropLargestVariable,
        VectorFormat::Vector3fVariable,
    );
    for kind in [TransformKind::Vqv, TransformKind::Vq, TransformKind::Vqs] {
        for looping_policy in [SampleLoopingPolicy::Clamp, SampleLoopingPolicy::Wrap] {
            test_transforms(&settings, kind, looping_policy);
        }
    }
}

#[test]
fn transform_keyframe_stripping() {
    let mut settings = settings_with(
        RotationFormat::QuatfDropLargestVariable,
        VectorFormat::Vector3fVariable,
    );
    settings.keyframe_stripping.proportion = 0.5;
    test_transforms(&settings, TransformKind::Vqv, SampleLoopingPolicy::Clamp);
    test_transforms(&settings, TransformKind::Vqs, SampleLoopingPolicy::Wrap);
}

#[test]
fn transform_raw() {
    test_transforms(
        &CompressionSettings::raw(),
        TransformKind::Vqv,
        SampleLoopingPolicy::Clamp,
    );
}

fn scalar_value(track: u32, sample: u32, component: u32) -> f32 {
    let t = sample as f32 / SAMPLE_RATE;
    match track {
        0 => 2.5 + component as f32, // constant
        _ => (t * (track + component) as f32).sin() * track as f32,
    }
}

fn scalar_tracks(
    num_components: u32,
    extended: bool,
    vector4: bool,
    looping_policy: SampleLoopingPolicy,
) -> TrackArray {
    let tracks = (0..3)
        .map(|track| {
            let desc = TrackDescScalar {
                output_index: track,
                precision: 0.0001,
            };
            let value = |sample: u32| -> [f32; 4] {
                core::array::from_fn(|c| scalar_value(track, sample, c as u32))
            };
            let interpolator = |sample: u32| {
                if sample % 3 == 1 {
                    SampleInterpolator::Constant
                } else {
                    SampleInterpolator::Linear
                }
            };
            let samples = 0..NUM_SAMPLES;
            let samples = match (num_components, extended, vector4) {
                (4, false, true) => TrackSamples::Vector4(
                    samples
                        .map(|s| {
                            let [x, y, z, w] = value(s);
                            Vector4f::new(x, y, z, w)
                        })
                        .collect(),
                ),
                (4, true, true) => TrackSamples::Vector4Ex(
                    samples
                        .map(|s| {
                            let [x, y, z, w] = value(s);
                            ExtendedSample {
                                value: Vector4f::new(x, y, z, w),
                                interpolator: interpolator(s),
                            }
                        })
                        .collect(),
                ),
                (1, false, _) => TrackSamples::Float1(samples.map(|s| value(s)[0]).collect()),
                (2, false, _) => {
                    TrackSamples::Float2(samples.map(|s| [value(s)[0], value(s)[1]]).collect())
                }
                (3, false, _) => TrackSamples::Float3(
                    samples
                        .map(|s| [value(s)[0], value(s)[1], value(s)[2]])
                        .collect(),
                ),
                (4, false, _) => TrackSamples::Float4(samples.map(value).collect()),
                (1, true, _) => TrackSamples::Float1Ex(
                    samples
                        .map(|s| ExtendedSample {
                            value: value(s)[0],
                            interpolator: interpolator(s),
                        })
                        .collect(),
                ),
                (2, true, _) => TrackSamples::Float2Ex(
                    samples
                        .map(|s| ExtendedSample {
                            value: [value(s)[0], value(s)[1]],
                            interpolator: interpolator(s),
                        })
                        .collect(),
                ),
                (3, true, _) => TrackSamples::Float3Ex(
                    samples
                        .map(|s| ExtendedSample {
                            value: [value(s)[0], value(s)[1], value(s)[2]],
                            interpolator: interpolator(s),
                        })
                        .collect(),
                ),
                _ => TrackSamples::Float4Ex(
                    samples
                        .map(|s| ExtendedSample {
                            value: value(s),
                            interpolator: interpolator(s),
                        })
                        .collect(),
                ),
            };
            Track::new_scalar(desc, samples, SAMPLE_RATE)
        })
        .collect();
    let mut list = TrackArray::from_tracks(tracks);
    list.set_looping_policy(looping_policy);
    list
}

#[test]
fn scalar_track_types() {
    let variable = CompressionSettings {
        level: CompressionLevel::Lowest,
        ..CompressionSettings::default_settings()
    };
    for settings in [variable, CompressionSettings::raw()] {
        for (num_components, vector4) in [(1, false), (2, false), (3, false), (4, false), (4, true)]
        {
            for extended in [false, true] {
                for looping_policy in [SampleLoopingPolicy::Clamp, SampleLoopingPolicy::Wrap] {
                    let list = scalar_tracks(num_components, extended, vector4, looping_policy);
                    let buffer = compress(&list, &settings);
                    let tracks = CompressedTracks::new(buffer.as_bytes(), true)
                        .expect("valid compressed tracks");
                    decompress_all::<AllFeaturesDecompressionSettings>(tracks);
                    if !extended {
                        decompress_all::<DefaultScalarDecompressionSettings>(tracks);
                    }
                }
            }
        }
    }
}

/// More bones and samples than the other tests: several segments, tracks constant in a segment only (constant bit
/// rate), a constant non-default scale, and more than one group of 4 animated sub-tracks, which `decompress_track`
/// skips over.
#[test]
fn transform_segments_and_groups() {
    const BONES: u32 = 10;
    const SAMPLES: u32 = 40;
    let tracks = (0..BONES)
        .map(|bone| {
            let desc = TrackDescTransform {
                output_index: bone,
                parent_index: if bone == 0 {
                    INVALID_TRACK_INDEX
                } else {
                    bone - 1
                },
                precision: 0.001,
                ..TrackDescTransform::default()
            };
            let samples = (0..SAMPLES)
                .map(|sample| {
                    // Odd bones stop moving after the first segment
                    let sample = if bone % 2 == 1 {
                        sample.min(12)
                    } else {
                        sample
                    };
                    let mut value = transform(2 + bone % 2, sample);
                    value.translation = value.translation + Vector4f::splat(bone as f32);
                    if bone == 4 {
                        value.scale = Vector4f::new(2.0, 2.0, 2.0, 0.0);
                    }
                    value
                })
                .collect();
            Track::new_transform(desc, TrackSamples::Vqv(samples), SAMPLE_RATE)
        })
        .collect();
    let list = TrackArray::from_tracks(tracks);
    let settings = CompressionSettings {
        level: CompressionLevel::Medium,
        ..CompressionSettings::default_settings()
    };
    let buffer = compress(&list, &settings);
    let tracks = CompressedTracks::new(buffer.as_bytes(), true).expect("valid compressed tracks");
    decompress_all::<AllFeaturesDecompressionSettings>(tracks);
    decompress_all::<DefaultTransformDecompressionSettings>(tracks);
}

/// A writer that does not implement `rounding_policy`: the default returns the seek policy, which
/// [`TrackWriter`] forbids with [`SampleRoundingPolicy::PerTrack`].
struct DefaultPolicyWriter {
    transforms: Vec<Vqvf>,
}

impl TrackWriter for DefaultPolicyWriter {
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

/// C++ asserts that a writer does not return `per_track`. Rust interpolates without rounding, as
/// both libraries do with scalar tracks: safe code must not read outside of the sample cache.
#[test]
fn per_track_rounding_with_a_writer_that_returns_per_track() {
    for vector in [VectorFormat::Vector3fFull, VectorFormat::Vector3fVariable] {
        let settings = settings_with(RotationFormat::QuatfDropLargestVariable, vector);
        let list = transform_tracks(TransformKind::Vqv, SampleLoopingPolicy::Clamp, false);
        let buffer = compress(&list, &settings);
        let tracks =
            CompressedTracks::new(buffer.as_bytes(), true).expect("valid compressed tracks");
        let mut context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
        context.initialize(tracks).expect("supported tracks");

        let sample_time = 2.4 / SAMPLE_RATE;
        let mut decompress = |policy| {
            context.seek(sample_time, policy);
            let mut writer = DefaultPolicyWriter {
                transforms: vec![Vqvf::identity(); NUM_BONES as usize],
            };
            context.decompress_tracks(&mut writer);
            writer.transforms.into_iter().map(bits).collect::<Vec<_>>()
        };
        let expected = decompress(SampleRoundingPolicy::None);
        assert_eq!(
            decompress(SampleRoundingPolicy::PerTrack),
            expected,
            "interpolated without rounding"
        );
    }
}

/// The bits of the components of a transform that decompression writes.
fn bits(transform: Vqvf) -> [[u32; 4]; 3] {
    let xyz_bits = |v: Vector4f| {
        let [x, y, z, _] = v.to_array();
        [x.to_bits(), y.to_bits(), z.to_bits(), 0]
    };
    [
        transform.rotation.to_array().map(f32::to_bits),
        xyz_bits(transform.translation),
        xyz_bits(transform.scale),
    ]
}
