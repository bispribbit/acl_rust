// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/compression/test_extended_samples.cpp`.
//!
//! The per track metadata of the scalar tracks header is not exposed: the tests read it from the bytes.
//! "`find_constant_interpolation_alpha` large sample indices" is ported in `core::interpolation`.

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
    CompressionSettings, ExtendedSample, SampleInterpolator, Track, TrackArray, TrackDescScalar,
    TrackDescTransform, TrackInterpolator, TrackSamples, compress_track_list,
    convert_to_track_array, convert_track_list,
};
use acl_core::math::Vector4f;
use acl_core::math::transform::Vqvf;
use acl_core::{
    AlignedBuffer, CompressedTracks, SampleLoopingPolicy, SampleRoundingPolicy, TrackType,
};
use acl_decompression::{
    AllFeaturesDecompressionSettings, DecompressionContext, DecompressionSettings,
    DefaultScalarDecompressionSettings, TrackWriter,
};

// The sample rate is 4.0, the samples are at 0.0, 0.25, 0.5, and 0.75.
// Sample 0 and 1 are constant, sample 2 and 3 are linear.
const NUM_SAMPLES: u32 = 4;
const SAMPLE_RATE: f32 = 4.0;
const SAMPLE_VALUES: [f32; NUM_SAMPLES as usize] = [1.0, 5.0, 2.0, 8.0];

const VALUE_THRESHOLD: f32 = 0.001;

/// `k_highest_bit_rate`: the raw bit rate.
const RAW_BIT_RATE: u8 = 24;

use SampleInterpolator::{Constant as C, Linear as L};
use SampleRoundingPolicy::{Ceil, Floor, Nearest, None as NoRounding};

/// `sample_interpolation_mode_t`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Linear = 0,
    Mixed = 1,
    Constant = 2,
}

/// The per track metadata of the scalar tracks header: (bit rate, interpolation mode).
fn track_metadata(bytes: &[u8], track_index: usize) -> (u8, Mode) {
    const SCALAR_HEADER_OFFSET: usize = 32;
    let offset = u32::from_le_bytes(
        bytes[SCALAR_HEADER_OFFSET + 4..SCALAR_HEADER_OFFSET + 8]
            .try_into()
            .unwrap(),
    ) as usize;
    let metadata = bytes[SCALAR_HEADER_OFFSET + offset + track_index];
    let mode = match (metadata >> 5) & 3 {
        0 => Mode::Linear,
        1 => Mode::Mixed,
        2 => Mode::Constant,
        _ => panic!("invalid interpolation mode"),
    };
    (metadata & 31, mode)
}

/// The sample times are not on a sample. At a sample time, the ceil policy selects the next sample.
const TEST_CASES: [(f32, SampleRoundingPolicy, f32); 16] = [
    // Between sample 0 (constant) and 1, alpha = 0.4
    (0.1, NoRounding, 1.0),
    (0.1, Floor, 1.0),
    (0.1, Ceil, 5.0),
    (0.1, Nearest, 1.0),
    // Between sample 0 (constant) and 1, alpha = 0.8
    (0.2, NoRounding, 1.0),
    (0.2, Floor, 1.0),
    (0.2, Ceil, 5.0),
    (0.2, Nearest, 5.0),
    // Between sample 1 (constant) and 2, alpha = 0.6
    (0.4, NoRounding, 5.0),
    (0.4, Floor, 5.0),
    (0.4, Ceil, 2.0),
    (0.4, Nearest, 2.0),
    // Between sample 2 (linear) and 3, alpha = 0.4
    (0.6, NoRounding, 4.4),
    (0.6, Floor, 2.0),
    (0.6, Ceil, 8.0),
    (0.6, Nearest, 2.0),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Float1,
    Float4,
}

impl Kind {
    const fn track_type(self) -> TrackType {
        match self {
            Self::Float1 => TrackType::Float1f,
            Self::Float4 => TrackType::Float4f,
        }
    }
}

/// With float4f, component N has the value (value * (N + 1))
fn float4(value: f32) -> [f32; 4] {
    [value, value * 2.0, value * 3.0, value * 4.0]
}

fn make_samples(kind: Kind, values: &[f32], interpolators: &[SampleInterpolator]) -> TrackSamples {
    let samples = values.iter().zip(interpolators);
    match kind {
        Kind::Float1 => TrackSamples::Float1Ex(
            samples
                .map(|(&value, &interpolator)| ExtendedSample {
                    value,
                    interpolator,
                })
                .collect(),
        ),
        Kind::Float4 => TrackSamples::Float4Ex(
            samples
                .map(|(&value, &interpolator)| ExtendedSample {
                    value: float4(value),
                    interpolator,
                })
                .collect(),
        ),
    }
}

fn make_track(
    kind: Kind,
    output_index: u32,
    values: &[f32],
    interpolators: &[SampleInterpolator],
) -> Track {
    let desc = TrackDescScalar {
        output_index,
        precision: 0.0001,
    };
    Track::new_scalar(desc, make_samples(kind, values, interpolators), SAMPLE_RATE)
}

/// `debug_track_writer`, and `debug_track_writer_per_track_rounding` when `per_track_rounding` is set.
struct Writer {
    values: Vec<[f32; 4]>,
    per_track_rounding: Option<SampleRoundingPolicy>,
}

impl Writer {
    fn new(num_tracks: u32) -> Self {
        Self {
            values: vec![[0.0; 4]; num_tracks as usize],
            per_track_rounding: None,
        }
    }

    fn per_track(num_tracks: u32) -> Self {
        Self {
            per_track_rounding: Some(SampleRoundingPolicy::None),
            ..Self::new(num_tracks)
        }
    }

    /// Sets the rounding policy of a writer.
    /// A writer without support for a per track rounding policy uses the policy of the seek.
    const fn set_rounding_policy(&mut self, rounding_policy: SampleRoundingPolicy) {
        if self.per_track_rounding.is_some() {
            self.per_track_rounding = Some(rounding_policy);
        }
    }

    fn float1(&self, track_index: usize) -> f32 {
        self.values[track_index][0]
    }

    /// Returns true if the track value is near the expected value.
    /// With float4f, component N must be near (`expected_value` * (N + 1)).
    fn is_value_near(&self, kind: Kind, track_index: usize, expected_value: f32) -> bool {
        match kind {
            Kind::Float1 => near(self.float1(track_index), expected_value),
            Kind::Float4 => self.values[track_index]
                .iter()
                .zip(float4(expected_value))
                .all(|(&value, expected)| near(value, expected)),
        }
    }

    /// Returns true if the two writers have near values for a track
    fn are_values_near(&self, other: &Self, kind: Kind, track_index: usize) -> bool {
        let num_components = if kind == Kind::Float1 { 1 } else { 4 };
        self.values[track_index]
            .iter()
            .zip(other.values[track_index])
            .take(num_components)
            .all(|(&value, other)| near(value, other))
    }
}

fn near(value: f32, expected: f32) -> bool {
    (value - expected).abs() <= VALUE_THRESHOLD
}

impl TrackWriter for Writer {
    fn rounding_policy(
        &self,
        seek_policy: SampleRoundingPolicy,
        _track_index: u32,
    ) -> SampleRoundingPolicy {
        match self.per_track_rounding {
            Some(policy) if seek_policy == SampleRoundingPolicy::PerTrack => policy,
            _ => seek_policy,
        }
    }
    fn write_float1(&mut self, track_index: u32, value: f32) {
        self.values[track_index as usize] = [value, 0.0, 0.0, 0.0];
    }
    fn write_float4(&mut self, track_index: u32, value: Vector4f) {
        self.values[track_index as usize] = value.to_array();
    }
}

fn compress(raw_tracks: &TrackArray) -> AlignedBuffer {
    let bytes = compress_track_list(raw_tracks, &CompressionSettings::default_settings())
        .expect("compression succeeds");
    AlignedBuffer::from_bytes(&bytes)
}

// Track 0 is animated, track 1 is constant
const NUM_TRACKS: u32 = 2;
const CONSTANT_TRACK_VALUE: f32 = 3.0;

fn validate_extended_samples<S: DecompressionSettings>(
    kind: Kind,
    raw_tracks: &TrackArray,
    tracks: CompressedTracks<'_>,
    use_per_track_rounding: bool,
) {
    let mut context = DecompressionContext::<S>::new();
    context.initialize(tracks).unwrap();

    let make_writer = || {
        if use_per_track_rounding {
            Writer::per_track(NUM_TRACKS)
        } else {
            Writer::new(NUM_TRACKS)
        }
    };
    let mut raw_tracks_writer = make_writer();
    let mut raw_track_writer = make_writer();
    let mut lossy_tracks_writer = make_writer();
    let mut lossy_track_writer = make_writer();

    for (sample_time, rounding_policy, expected) in TEST_CASES {
        // With a per track rounding policy, the seek uses 'per_track' and the writer sets the policy
        let seek_rounding_policy = if use_per_track_rounding {
            SampleRoundingPolicy::PerTrack
        } else {
            rounding_policy
        };

        raw_tracks_writer.set_rounding_policy(rounding_policy);
        raw_track_writer.set_rounding_policy(rounding_policy);
        lossy_tracks_writer.set_rounding_policy(rounding_policy);
        lossy_track_writer.set_rounding_policy(rounding_policy);

        raw_tracks.sample_tracks(sample_time, seek_rounding_policy, &mut raw_tracks_writer);

        context.seek(sample_time, seek_rounding_policy);
        context.decompress_tracks(&mut lossy_tracks_writer);

        for track_index in 0..NUM_TRACKS {
            raw_tracks.sample_track(
                track_index,
                sample_time,
                seek_rounding_policy,
                &mut raw_track_writer,
            );
            context.decompress_track(track_index, &mut lossy_track_writer);

            let expected_value = if track_index == 0 {
                expected
            } else {
                CONSTANT_TRACK_VALUE
            };
            let ti = track_index as usize;
            let message = format!(
                "sample time {sample_time}, rounding policy {rounding_policy:?}, track {track_index}"
            );
            assert!(
                raw_tracks_writer.is_value_near(kind, ti, expected_value),
                "raw tracks: {message}"
            );
            assert!(
                raw_track_writer.is_value_near(kind, ti, expected_value),
                "raw track: {message}"
            );
            assert!(
                lossy_tracks_writer.is_value_near(kind, ti, expected_value),
                "lossy tracks: {message}"
            );
            assert!(
                lossy_track_writer.is_value_near(kind, ti, expected_value),
                "lossy track: {message}"
            );
        }
    }
}

fn test_extended_samples(kind: Kind) {
    let raw_tracks = TrackArray::from_tracks(vec![
        make_track(kind, 0, &SAMPLE_VALUES, &[C, C, L, L]),
        make_track(kind, 1, &[CONSTANT_TRACK_VALUE; 4], &[C; 4]),
    ]);

    // The variable format tests the extended samples with a variable bit rate
    let buffer = compress(&raw_tracks);
    let tracks = CompressedTracks::new(buffer.as_bytes(), true).unwrap();

    let (bit_rate0, mode0) = track_metadata(buffer.as_bytes(), 0);
    let (bit_rate1, mode1) = track_metadata(buffer.as_bytes(), 1);
    assert!(tracks.has_extended_samples(), "has extended samples");
    assert_eq!(mode0, Mode::Mixed, "track 0 is mixed");
    assert_ne!(bit_rate0, 0, "track 0 is animated");

    // A constant track has no animated data, thus it does not need sample interpolators
    assert_eq!(mode1, Mode::Linear, "track 1 is linear");
    assert_eq!(bit_rate1, 0, "track 1 is constant");

    // The animated track must use a variable bit rate, not the raw bit rate
    assert_ne!(bit_rate0, RAW_BIT_RATE, "not the raw bit rate");

    // The default settings do not support a per track rounding policy
    validate_extended_samples::<DefaultScalarDecompressionSettings>(
        kind,
        &raw_tracks,
        tracks,
        false,
    );

    // The debug settings support a per track rounding policy
    validate_extended_samples::<AllFeaturesDecompressionSettings>(kind, &raw_tracks, tracks, false);
    validate_extended_samples::<AllFeaturesDecompressionSettings>(kind, &raw_tracks, tracks, true);
}

/// The interpolators and the exact values of the samples of an extended track.
fn extended_samples(track: &Track) -> Vec<(SampleInterpolator, [f32; 4])> {
    match track.samples() {
        TrackSamples::Float1Ex(samples) => samples
            .iter()
            .map(|s| (s.interpolator, [s.value, 0.0, 0.0, 0.0]))
            .collect(),
        TrackSamples::Float4Ex(samples) => {
            samples.iter().map(|s| (s.interpolator, s.value)).collect()
        }
        _ => panic!("extended samples"),
    }
}

fn test_extended_samples_conversion(kind: Kind) {
    // Track 0: each sample is linear, track 1: each sample is constant, track 2: both interpolators
    let interpolators = [[L, L, L, L], [C, C, C, C], [C, C, L, L]];

    let raw_tracks = TrackArray::from_tracks(
        interpolators
            .iter()
            .enumerate()
            .map(|(track_index, interpolators)| {
                let values = SAMPLE_VALUES.map(|value| value + track_index as f32);
                make_track(kind, track_index as u32, &values, interpolators)
            })
            .collect(),
    );

    // Raw tracks -> compressed tracks
    let bytes = convert_track_list(&raw_tracks).unwrap();
    let buffer = AlignedBuffer::from_bytes(&bytes);
    let tracks = CompressedTracks::new(buffer.as_bytes(), true).unwrap();

    assert_eq!(
        track_metadata(buffer.as_bytes(), 0).1,
        Mode::Linear,
        "linear"
    );
    assert_eq!(
        track_metadata(buffer.as_bytes(), 1).1,
        Mode::Constant,
        "constant"
    );
    assert_eq!(track_metadata(buffer.as_bytes(), 2).1, Mode::Mixed, "mixed");

    // Compressed tracks -> raw tracks, each sample must keep its interpolator and its exact value
    let converted_tracks = convert_to_track_array(tracks).unwrap();
    assert_eq!(
        converted_tracks.num_tracks(),
        interpolators.len() as u32,
        "number of tracks"
    );

    for (raw_track, converted_track) in raw_tracks.tracks().iter().zip(converted_tracks.tracks()) {
        assert_eq!(
            converted_track.interpolator(),
            TrackInterpolator::Extended,
            "extended track"
        );
        assert_eq!(
            converted_track.num_samples(),
            NUM_SAMPLES,
            "number of samples"
        );
        assert_eq!(
            converted_track.track_type(),
            kind.track_type(),
            "track type"
        );

        for (converted, raw) in extended_samples(converted_track)
            .iter()
            .zip(extended_samples(raw_track))
        {
            assert_eq!(converted.0, raw.0, "same interpolator");
            assert!(
                converted
                    .1
                    .iter()
                    .zip(raw.1)
                    .all(|(&c, r)| c.to_bits() == r.to_bits()),
                "same value"
            );
        }
    }
}

// With the wrap policy, the last sample interpolates to the first sample.
// The interval from the last sample (0.75) to the first sample is [0.75, 1.0).
// Track 0: the last sample is constant, track 1: the last sample is linear, track 2: each sample is constant.
// The value of track N is (sample value + N * 10.0).
const NUM_WRAP_TRACKS: u32 = 3;
const WRAP_TRACK_OFFSET: f32 = 10.0;

const WRAP_INTERPOLATORS: [[SampleInterpolator; 4]; NUM_WRAP_TRACKS as usize] =
    [[C, C, L, C], [C, C, L, L], [C, C, C, C]];

/// The expected values are without the track offset
const WRAP_TEST_CASES: [(f32, SampleRoundingPolicy, [f32; 3]); 12] = [
    // Between sample 2 and 3, alpha = 0.4. Only track 2 is constant.
    (0.6, NoRounding, [4.4, 4.4, 2.0]),
    (0.6, Floor, [2.0, 2.0, 2.0]),
    (0.6, Ceil, [8.0, 8.0, 8.0]),
    (0.6, Nearest, [2.0, 2.0, 2.0]),
    // Between sample 3 and sample 0, alpha = 0.4
    (0.85, NoRounding, [8.0, 5.2, 8.0]),
    (0.85, Floor, [8.0, 8.0, 8.0]),
    (0.85, Ceil, [1.0, 1.0, 1.0]),
    (0.85, Nearest, [8.0, 8.0, 8.0]),
    // Between sample 3 and sample 0, alpha = 0.8
    (0.95, NoRounding, [8.0, 2.4, 8.0]),
    (0.95, Floor, [8.0, 8.0, 8.0]),
    (0.95, Ceil, [1.0, 1.0, 1.0]),
    (0.95, Nearest, [1.0, 1.0, 1.0]),
];

fn validate_extended_samples_wrap<S: DecompressionSettings>(
    kind: Kind,
    raw_tracks: &TrackArray,
    tracks: CompressedTracks<'_>,
    use_per_track_rounding: bool,
) {
    let mut context = DecompressionContext::<S>::new();
    context.initialize(tracks).unwrap();

    let make_writer = || {
        if use_per_track_rounding {
            Writer::per_track(NUM_WRAP_TRACKS)
        } else {
            Writer::new(NUM_WRAP_TRACKS)
        }
    };
    let mut raw_tracks_writer = make_writer();
    let mut lossy_tracks_writer = make_writer();

    for (sample_time, rounding_policy, expected_values) in WRAP_TEST_CASES {
        // With a per track rounding policy, the seek uses 'per_track' and the writer sets the policy
        let seek_rounding_policy = if use_per_track_rounding {
            SampleRoundingPolicy::PerTrack
        } else {
            rounding_policy
        };

        raw_tracks_writer.set_rounding_policy(rounding_policy);
        lossy_tracks_writer.set_rounding_policy(rounding_policy);

        raw_tracks.sample_tracks(sample_time, seek_rounding_policy, &mut raw_tracks_writer);

        context.seek(sample_time, seek_rounding_policy);
        context.decompress_tracks(&mut lossy_tracks_writer);

        for (track_index, expected) in expected_values.iter().enumerate() {
            let expected_value = expected + track_index as f32 * WRAP_TRACK_OFFSET;
            let message = format!(
                "sample time {sample_time}, rounding policy {rounding_policy:?}, track {track_index}"
            );
            assert!(
                raw_tracks_writer.is_value_near(kind, track_index, expected_value),
                "raw tracks: {message}"
            );
            assert!(
                lossy_tracks_writer.is_value_near(kind, track_index, expected_value),
                "lossy tracks: {message}"
            );
        }
    }
}

fn test_extended_samples_wrap(kind: Kind) {
    let mut raw_tracks = TrackArray::from_tracks(
        WRAP_INTERPOLATORS
            .iter()
            .enumerate()
            .map(|(track_index, interpolators)| {
                let values =
                    SAMPLE_VALUES.map(|value| value + track_index as f32 * WRAP_TRACK_OFFSET);
                make_track(kind, track_index as u32, &values, interpolators)
            })
            .collect(),
    );
    raw_tracks.set_looping_policy(SampleLoopingPolicy::Wrap);

    let buffer = compress(&raw_tracks);
    let tracks = CompressedTracks::new(buffer.as_bytes(), true).unwrap();

    assert_eq!(
        tracks.looping_policy(),
        SampleLoopingPolicy::Wrap,
        "wrap policy"
    );

    assert_eq!(
        track_metadata(buffer.as_bytes(), 0).1,
        Mode::Mixed,
        "track 0"
    );
    assert_eq!(
        track_metadata(buffer.as_bytes(), 1).1,
        Mode::Mixed,
        "track 1"
    );
    assert_eq!(
        track_metadata(buffer.as_bytes(), 2).1,
        Mode::Constant,
        "track 2"
    );

    validate_extended_samples_wrap::<DefaultScalarDecompressionSettings>(
        kind,
        &raw_tracks,
        tracks,
        false,
    );
    validate_extended_samples_wrap::<AllFeaturesDecompressionSettings>(
        kind,
        &raw_tracks,
        tracks,
        true,
    );
}

/// (name, looping policy, values, interpolators, expected mode)
type ModeTestCase = (
    &'static str,
    SampleLoopingPolicy,
    [f32; 4],
    [SampleInterpolator; 4],
    Mode,
);

const MODE_TEST_CASES: [ModeTestCase; 7] = [
    // Without the wrap policy, no interval follows the last sample
    (
        "last sample, clamp",
        SampleLoopingPolicy::Clamp,
        [1.0, 5.0, 2.0, 8.0],
        [C, C, C, L],
        Mode::Constant,
    ),
    // Rust has one policy for clamp and non-looping
    (
        "last sample, non-looping",
        SampleLoopingPolicy::Clamp,
        [1.0, 5.0, 2.0, 8.0],
        [L, L, L, C],
        Mode::Linear,
    ),
    // With the wrap policy, the last sample interpolates to the first sample
    (
        "last sample, wrap",
        SampleLoopingPolicy::Wrap,
        [1.0, 5.0, 2.0, 8.0],
        [C, C, C, L],
        Mode::Mixed,
    ),
    // When the next sample has the same value, the interpolator has no effect
    (
        "equal values, linear sample",
        SampleLoopingPolicy::Clamp,
        [1.0, 5.0, 5.0, 8.0],
        [C, L, C, C],
        Mode::Constant,
    ),
    (
        "equal values, constant sample",
        SampleLoopingPolicy::Clamp,
        [1.0, 5.0, 5.0, 8.0],
        [L, C, L, L],
        Mode::Linear,
    ),
    // When we wrap, the last sample and the first sample have the same value
    (
        "equal values, wrap",
        SampleLoopingPolicy::Wrap,
        [1.0, 5.0, 2.0, 1.0],
        [C, C, C, L],
        Mode::Constant,
    ),
    // Each interpolator has an effect
    (
        "mixed",
        SampleLoopingPolicy::Clamp,
        [1.0, 5.0, 2.0, 8.0],
        [L, C, L, C],
        Mode::Mixed,
    ),
];

const ROUNDING_POLICIES: [SampleRoundingPolicy; 4] = [NoRounding, Floor, Ceil, Nearest];

fn test_extended_samples_mode(kind: Kind) {
    for (name, looping_policy, values, interpolators, expected_mode) in MODE_TEST_CASES {
        let mut raw_tracks =
            TrackArray::from_tracks(vec![make_track(kind, 0, &values, &interpolators)]);
        raw_tracks.set_looping_policy(looping_policy);

        let buffer = compress(&raw_tracks);
        let tracks = CompressedTracks::new(buffer.as_bytes(), true).unwrap();

        assert_eq!(
            track_metadata(buffer.as_bytes(), 0).1,
            expected_mode,
            "{name}: interpolation mode"
        );

        // Only a track with a linear mode has no extended samples
        assert_eq!(
            tracks.has_extended_samples(),
            expected_mode != Mode::Linear,
            "{name}: has extended samples"
        );

        // The output must not change: the decompressed values must match the raw values
        let mut raw_writer = Writer::new(1);
        let mut lossy_writer = Writer::new(1);

        let mut context = DecompressionContext::<DefaultScalarDecompressionSettings>::new();
        context.initialize(tracks).unwrap();

        let duration = raw_tracks.finite_duration();
        let num_sample_times = 41;
        for sample_time_index in 0..num_sample_times {
            let sample_time =
                (duration * sample_time_index as f32 / (num_sample_times - 1) as f32).min(duration);

            for rounding_policy in ROUNDING_POLICIES {
                raw_tracks.sample_tracks(sample_time, rounding_policy, &mut raw_writer);

                context.seek(sample_time, rounding_policy);
                context.decompress_tracks(&mut lossy_writer);

                assert!(
                    raw_writer.are_values_near(&lossy_writer, kind, 0),
                    "{name}: sample time {sample_time}, rounding policy {rounding_policy:?}"
                );
            }
        }
    }
}

#[test]
fn extended_samples_float1f() {
    test_extended_samples(Kind::Float1);
}

#[test]
fn extended_samples_float4f() {
    test_extended_samples(Kind::Float4);
}

#[test]
fn extended_samples_conversion_float1f() {
    test_extended_samples_conversion(Kind::Float1);
}

#[test]
fn extended_samples_conversion_float4f() {
    test_extended_samples_conversion(Kind::Float4);
}

#[test]
fn extended_samples_wrap_float1f() {
    test_extended_samples_wrap(Kind::Float1);
}

#[test]
fn extended_samples_wrap_float4f() {
    test_extended_samples_wrap(Kind::Float4);
}

#[test]
fn extended_samples_mode_float1f() {
    test_extended_samples_mode(Kind::Float1);
}

#[test]
fn extended_samples_mode_float4f() {
    test_extended_samples_mode(Kind::Float4);
}

#[test]
fn has_extended_samples_transform_tracks() {
    let desc = TrackDescTransform {
        output_index: 0,
        ..TrackDescTransform::default()
    };
    let raw_tracks = TrackArray::from_tracks(vec![Track::new_vqvf(
        desc,
        vec![Vqvf::identity(); NUM_SAMPLES as usize],
        SAMPLE_RATE,
    )]);

    let buffer = compress(&raw_tracks);
    let tracks = CompressedTracks::new(buffer.as_bytes(), true).unwrap();
    assert!(!tracks.has_extended_samples(), "no extended samples");
}

/// A float1f extended track with the same interpolator on each sample.
fn float1_ex_track(
    output_index: u32,
    num_samples: u32,
    sample_rate: f32,
    interpolator: SampleInterpolator,
    value: impl Fn(u32) -> f32,
) -> Track {
    let desc = TrackDescScalar {
        output_index,
        precision: 0.0001,
    };
    let samples = (0..num_samples)
        .map(|sample_index| ExtendedSample {
            value: value(sample_index),
            interpolator,
        })
        .collect();
    Track::new_scalar(desc, TrackSamples::Float1Ex(samples), sample_rate)
}

#[test]
fn extended_samples_constant_steps_on_exact_frame_times() {
    // 64 samples at 30 Hz: frame 63 (the last sample) rounds down to 62.9999962 in float.
    // 16 samples at 30000 / 1001 Hz: frames 1, 2, 4, ... round down in float.
    let configs = [(64_u32, 30.0_f32), (16, 30000.0 / 1001.0)];

    for (num_samples, sample_rate) in configs {
        let value = |sample_index: u32| sample_index as f32 * 2.0 + 1.0;

        // Track 0 is constant on each sample, track 1 is linear on each sample
        let raw_tracks = TrackArray::from_tracks(vec![
            float1_ex_track(0, num_samples, sample_rate, C, value),
            float1_ex_track(1, num_samples, sample_rate, L, value),
        ]);

        let buffer = compress(&raw_tracks);
        let tracks = CompressedTracks::new(buffer.as_bytes(), true).unwrap();
        assert!(tracks.has_extended_samples(), "has extended samples");

        let mut context = DecompressionContext::<DefaultScalarDecompressionSettings>::new();
        context.initialize(tracks).unwrap();

        let mut debug_context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
        debug_context.initialize(tracks).unwrap();

        let mut raw_tracks_writer = Writer::new(2);
        let mut raw_track_writer = Writer::new(2);
        let mut lossy_tracks_writer = Writer::new(2);
        let mut lossy_track_writer = Writer::new(2);
        let mut per_track_writer = Writer::per_track(2);

        let duration = tracks.finite_duration(tracks.looping_policy());

        for sample_index in 0..num_samples {
            let message = format!("{num_samples} samples at {sample_rate}, sample {sample_index}");
            let sample_time = (sample_index as f32 / sample_rate).min(duration);
            let expected_value = value(sample_index);

            raw_tracks.sample_tracks(sample_time, NoRounding, &mut raw_tracks_writer);
            raw_tracks.sample_track(0, sample_time, NoRounding, &mut raw_track_writer);

            context.seek(sample_time, NoRounding);
            context.decompress_tracks(&mut lossy_tracks_writer);
            context.decompress_track(0, &mut lossy_track_writer);

            debug_context.seek(sample_time, SampleRoundingPolicy::PerTrack);
            debug_context.decompress_tracks(&mut per_track_writer);

            assert!(
                near(raw_tracks_writer.float1(0), expected_value),
                "raw tracks: {message}"
            );
            assert!(
                near(raw_track_writer.float1(0), expected_value),
                "raw track: {message}"
            );
            assert!(
                near(lossy_tracks_writer.float1(0), expected_value),
                "lossy tracks: {message}"
            );
            assert!(
                near(lossy_track_writer.float1(0), expected_value),
                "lossy track: {message}"
            );
            assert!(
                near(per_track_writer.float1(0), expected_value),
                "per track: {message}"
            );

            // Track 1 (linear) must also stay near the sample value
            assert!(
                near(lossy_tracks_writer.float1(1), expected_value),
                "linear track: {message}"
            );

            // A time genuinely before the step must hold the previous sample value
            if sample_index > 0 {
                let before_time = (sample_index as f32 - 0.01) / sample_rate;
                let previous_value = value(sample_index - 1);

                raw_tracks.sample_tracks(before_time, NoRounding, &mut raw_tracks_writer);
                context.seek(before_time, NoRounding);
                context.decompress_tracks(&mut lossy_tracks_writer);

                assert!(
                    near(raw_tracks_writer.float1(0), previous_value),
                    "raw tracks before the step: {message}"
                );
                assert!(
                    near(lossy_tracks_writer.float1(0), previous_value),
                    "lossy tracks before the step: {message}"
                );
            }
        }

        // Past duration clamps to the last sample and must return it
        let past_duration = duration + 1.0;
        let last_value = value(num_samples - 1);

        raw_tracks.sample_tracks(past_duration, NoRounding, &mut raw_tracks_writer);
        raw_tracks.sample_track(0, past_duration, NoRounding, &mut raw_track_writer);
        context.seek(past_duration, NoRounding);
        context.decompress_tracks(&mut lossy_tracks_writer);
        context.decompress_track(0, &mut lossy_track_writer);

        assert!(near(raw_tracks_writer.float1(0), last_value), "raw tracks");
        assert!(near(raw_track_writer.float1(0), last_value), "raw track");
        assert!(
            near(lossy_tracks_writer.float1(0), last_value),
            "lossy tracks"
        );
        assert!(
            near(lossy_track_writer.float1(0), last_value),
            "lossy track"
        );
    }
}

#[test]
fn extended_samples_wrap_at_duration_with_float_rounding() {
    // 63 samples at 30 Hz with wrap: duration is 63.0 / 30.0, whose product is 62.9999962.
    let num_samples = 63;
    let sample_rate = 30.0;

    let mut raw_tracks = TrackArray::from_tracks(vec![float1_ex_track(
        0,
        num_samples,
        sample_rate,
        C,
        |sample_index| sample_index as f32 + 1.0,
    )]);
    raw_tracks.set_looping_policy(SampleLoopingPolicy::Wrap);

    let buffer = compress(&raw_tracks);
    let tracks = CompressedTracks::new(buffer.as_bytes(), true).unwrap();
    assert_eq!(
        tracks.looping_policy(),
        SampleLoopingPolicy::Wrap,
        "wrap policy"
    );

    let mut context = DecompressionContext::<DefaultScalarDecompressionSettings>::new();
    context.initialize(tracks).unwrap();

    let mut raw_writer = Writer::new(1);
    let mut lossy_writer = Writer::new(1);
    let mut lossy_track_writer = Writer::new(1);

    let duration = tracks.finite_duration(tracks.looping_policy());
    let first_value = 1.0;

    raw_tracks.sample_tracks(duration, NoRounding, &mut raw_writer);
    context.seek(duration, NoRounding);
    context.decompress_tracks(&mut lossy_writer);
    context.decompress_track(0, &mut lossy_track_writer);

    assert!(near(raw_writer.float1(0), first_value), "raw tracks");
    assert!(near(lossy_writer.float1(0), first_value), "lossy tracks");
    assert!(
        near(lossy_track_writer.float1(0), first_value),
        "lossy track"
    );
}

/// The default scalar settings without extended samples, with a per track rounding policy.
struct LinearOnlySettings;

impl DecompressionSettings for LinearOnlySettings {
    fn is_track_type_supported(track_type: TrackType) -> bool {
        DefaultScalarDecompressionSettings::is_track_type_supported(track_type)
    }
    fn are_extended_samples_supported() -> bool {
        false
    }
    fn is_per_track_rounding_supported() -> bool {
        true
    }
}

#[test]
fn scalar_decompression_with_extended_samples_disabled() {
    let desc = TrackDescScalar {
        output_index: 0,
        precision: 0.0001,
    };
    let raw_tracks = TrackArray::from_tracks(vec![Track::new_scalar(
        desc,
        TrackSamples::Float1(SAMPLE_VALUES.to_vec()),
        SAMPLE_RATE,
    )]);

    let buffer = compress(&raw_tracks);
    let tracks = CompressedTracks::new(buffer.as_bytes(), true).unwrap();
    assert!(!tracks.has_extended_samples(), "no extended samples");

    let mut context = DecompressionContext::<LinearOnlySettings>::new();
    context.initialize(tracks).unwrap();

    let mut writer = Writer::per_track(1);

    context.seek(0.1, SampleRoundingPolicy::PerTrack);
    context.decompress_tracks(&mut writer);
    assert!(near(writer.float1(0), 2.6), "decompress_tracks");

    context.decompress_track(0, &mut writer);
    assert!(near(writer.float1(0), 2.6), "decompress_track");
}
