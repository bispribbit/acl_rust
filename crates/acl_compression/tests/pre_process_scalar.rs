// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/compression/test_pre_process_scalar.cpp`.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::indexing_slicing,
    clippy::panic,
    reason = "test helpers, like the tests that clippy.toml allows to index and panic: a panic fails the test"
)]

use acl_compression::{
    ExtendedSample, PreProcessActions, PreProcessPrecisionPolicy, PreProcessSettings,
    SampleInterpolator, Track, TrackArray, TrackDescScalar, TrackSamples, pre_process_track_list,
};

const NUM_TRACKS: usize = 3;
const NUM_SAMPLES: usize = 4;
const SAMPLE_RATE: f32 = 30.0;
const PRECISION: f32 = 0.01;

// Track 0 is animated. Its last sample is near its first sample.
// Track 1 is constant within the precision.
// Track 2 is animated. The test sets its last sample.
const SAMPLE_VALUES: [[f32; NUM_SAMPLES]; NUM_TRACKS] = [
    [1.0, 5.0, 2.0, 1.005],
    [3.0, 3.004, 2.998, 3.002],
    [-1.0, 2.0, 7.0, 0.0],
];

use SampleInterpolator::{Constant as C, Linear as L};

// The interpolators of the extended tracks. A linear track ignores them.
const SAMPLE_INTERPOLATORS: [[SampleInterpolator; NUM_SAMPLES]; NUM_TRACKS] =
    [[C, C, L, L], [L, C, L, C], [C, L, C, C]];

#[derive(Clone, Copy)]
enum Kind {
    Float1,
    Float4,
    Float1Ex,
    Float4Ex,
}

/// With float4f, component N has the value (value + N * 10.0)
fn float4(value: f32) -> [f32; 4] {
    [value, value + 10.0, value + 20.0, value + 30.0]
}

fn make_samples(kind: Kind, track_index: usize, values: &[f32]) -> TrackSamples {
    let interpolators = SAMPLE_INTERPOLATORS[track_index];
    match kind {
        Kind::Float1 => TrackSamples::Float1(values.to_vec()),
        Kind::Float4 => TrackSamples::Float4(values.iter().map(|&v| float4(v)).collect()),
        Kind::Float1Ex => TrackSamples::Float1Ex(
            values
                .iter()
                .zip(interpolators)
                .map(|(&value, interpolator)| ExtendedSample {
                    value,
                    interpolator,
                })
                .collect(),
        ),
        Kind::Float4Ex => TrackSamples::Float4Ex(
            values
                .iter()
                .zip(interpolators)
                .map(|(&v, interpolator)| ExtendedSample {
                    value: float4(v),
                    interpolator,
                })
                .collect(),
        ),
    }
}

/// The samples with the expected values, and the interpolators that pre-processing must keep. A
/// linear sample has no interpolator. We compare each member of an extended sample.
fn assert_samples(kind: Kind, track: &Track, track_index: usize, expected: &[f32; NUM_SAMPLES]) {
    let interpolators = SAMPLE_INTERPOLATORS[track_index];
    for sample_index in 0..NUM_SAMPLES {
        let value = expected[sample_index];
        let interpolator = interpolators[sample_index];
        let context = format!("track index: {track_index}, sample index: {sample_index}");
        // Bitwise comparisons, as the C++ test compares memory
        match (kind, track.samples()) {
            (Kind::Float1, TrackSamples::Float1(v)) => {
                assert_eq!(v[sample_index].to_bits(), value.to_bits(), "{context}");
            }
            (Kind::Float4, TrackSamples::Float4(v)) => {
                assert_eq!(
                    v[sample_index].map(f32::to_bits),
                    float4(value).map(f32::to_bits),
                    "{context}"
                );
            }
            (Kind::Float1Ex, TrackSamples::Float1Ex(v)) => {
                assert_eq!(
                    v[sample_index].value.to_bits(),
                    value.to_bits(),
                    "{context}"
                );
                // Pre-process changes only the values, never the interpolators
                assert_eq!(v[sample_index].interpolator, interpolator, "{context}");
            }
            (Kind::Float4Ex, TrackSamples::Float4Ex(v)) => {
                assert_eq!(
                    v[sample_index].value.map(f32::to_bits),
                    float4(value).map(f32::to_bits),
                    "{context}"
                );
                assert_eq!(v[sample_index].interpolator, interpolator, "{context}");
            }
            _ => panic!("Unexpected track type"),
        }
    }
}

fn test_pre_process_scalar_case(
    kind: Kind,
    precision_policy: PreProcessPrecisionPolicy,
    track2_last_value: f32,
    expected_values: &[[f32; NUM_SAMPLES]; NUM_TRACKS],
) {
    let tracks = (0..NUM_TRACKS)
        .map(|track_index| {
            let mut values = SAMPLE_VALUES[track_index];
            if track_index == 2 {
                values[NUM_SAMPLES - 1] = track2_last_value;
            }
            let desc = TrackDescScalar {
                output_index: track_index as u32,
                precision: PRECISION,
            };
            Track::new_scalar(desc, make_samples(kind, track_index, &values), SAMPLE_RATE)
        })
        .collect();
    let mut raw_tracks = TrackArray::from_tracks(tracks);

    let settings = PreProcessSettings {
        actions: PreProcessActions::RECOMMENDED,
        precision_policy,
        ..PreProcessSettings::default()
    };
    pre_process_track_list(&settings, &mut raw_tracks).expect("pre-process succeeds");

    for (track_index, expected) in expected_values.iter().enumerate() {
        assert_samples(
            kind,
            raw_tracks.track(track_index as u32),
            track_index,
            expected,
        );
    }
}

fn test_pre_process_scalar(kind: Kind) {
    // lossless: a lossless pre-process does not change the samples
    test_pre_process_scalar_case(
        kind,
        PreProcessPrecisionPolicy::Lossless,
        -1.008,
        &[
            [1.0, 5.0, 2.0, 1.005],
            [3.0, 3.004, 2.998, 3.002],
            [-1.0, 2.0, 7.0, -1.008],
        ],
    );

    // lossy, looping: the last sample of each track gets the value of the first sample.
    // Track 1 is constant, each sample gets the value of the first sample.
    test_pre_process_scalar_case(
        kind,
        PreProcessPrecisionPolicy::Lossy,
        -1.008,
        &[
            [1.0, 5.0, 2.0, 1.0],
            [3.0, 3.0, 3.0, 3.0],
            [-1.0, 2.0, 7.0, -1.0],
        ],
    );

    // lossy, not looping: track 2 does not loop, thus no last sample changes.
    // Track 1 is constant, each sample gets the value of the first sample.
    test_pre_process_scalar_case(
        kind,
        PreProcessPrecisionPolicy::Lossy,
        -1.5,
        &[
            [1.0, 5.0, 2.0, 1.005],
            [3.0, 3.0, 3.0, 3.0],
            [-1.0, 2.0, 7.0, -1.5],
        ],
    );
}

#[test]
fn pre_process_scalar_float1f() {
    test_pre_process_scalar(Kind::Float1);
}

#[test]
fn pre_process_scalar_float4f() {
    test_pre_process_scalar(Kind::Float4);
}

#[test]
fn pre_process_scalar_float1f_extended_samples() {
    test_pre_process_scalar(Kind::Float1Ex);
}

#[test]
fn pre_process_scalar_float4f_extended_samples() {
    test_pre_process_scalar(Kind::Float4Ex);
}
