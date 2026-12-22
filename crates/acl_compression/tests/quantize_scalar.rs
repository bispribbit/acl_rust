// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/compression/test_quantize_scalar.cpp`.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "test helpers, like the tests that clippy.toml allows to index: a panic fails the test"
)]
#![expect(
    clippy::unwrap_used,
    reason = "test helpers, like the tests that clippy.toml allows to unwrap: a panic fails the test"
)]

use acl_compression::{
    CompressionSettings, ScalarFormat, Track, TrackArray, TrackDescScalar, TrackSamples,
    compress_track_list,
};
use acl_core::math::Vector4f;
use acl_core::{AlignedBuffer, CompressedTracks, SampleRoundingPolicy, TrackType};
use acl_decompression::{AllFeaturesDecompressionSettings, DecompressionContext, TrackWriter};

const NUM_SAMPLES: u32 = 4;
const SAMPLE_RATE: f32 = 4.0;
const PRECISION: f32 = 0.0001;
const SAMPLE_VALUES: [f32; NUM_SAMPLES as usize] = [1.0, 5.0, 2.0, 8.0];

/// `k_highest_bit_rate`: the raw bit rate.
const RAW_BIT_RATE: u8 = 24;

/// Component N of sample I has the value (`SAMPLE_VALUES[I]` * (N + 1))
fn sample_value(sample_index: u32) -> [f32; 4] {
    let value = SAMPLE_VALUES[sample_index as usize];
    [value, value * 2.0, value * 3.0, value * 4.0]
}

/// The bit rate in the per track metadata of the scalar tracks header.
fn scalar_track_bit_rate(bytes: &[u8], track_index: usize) -> u8 {
    const SCALAR_HEADER_OFFSET: usize = 32;
    let offset = u32::from_le_bytes(
        bytes[SCALAR_HEADER_OFFSET + 4..SCALAR_HEADER_OFFSET + 8]
            .try_into()
            .unwrap(),
    ) as usize;
    bytes[SCALAR_HEADER_OFFSET + offset + track_index] & 31
}

/// `debug_track_writer` for one scalar track.
struct ScalarWriter {
    value: [f32; 4],
}

impl TrackWriter for ScalarWriter {
    fn write_float1(&mut self, _track_index: u32, value: f32) {
        self.value = [value, value, value, value];
    }
    fn write_float2(&mut self, _track_index: u32, value: Vector4f) {
        self.value = value.to_array();
    }
    fn write_float3(&mut self, _track_index: u32, value: Vector4f) {
        self.value = value.to_array();
    }
    fn write_float4(&mut self, _track_index: u32, value: Vector4f) {
        self.value = value.to_array();
    }
    fn write_vector4(&mut self, _track_index: u32, value: Vector4f) {
        self.value = value.to_array();
    }
}

fn test_quantize_scalar_track(track_type: TrackType) {
    let values = (0..NUM_SAMPLES).map(sample_value);
    let samples = match track_type {
        TrackType::Float1f => TrackSamples::Float1(values.map(|v| v[0]).collect()),
        TrackType::Float2f => TrackSamples::Float2(values.map(|v| [v[0], v[1]]).collect()),
        TrackType::Float3f => TrackSamples::Float3(values.map(|v| [v[0], v[1], v[2]]).collect()),
        TrackType::Float4f => TrackSamples::Float4(values.collect()),
        _ => TrackSamples::Vector4(
            values
                .map(|[x, y, z, w]| Vector4f::new(x, y, z, w))
                .collect(),
        ),
    };
    let desc = TrackDescScalar {
        output_index: 0,
        precision: PRECISION,
    };
    let raw_tracks = TrackArray::from_tracks(vec![Track::new_scalar(desc, samples, SAMPLE_RATE)]);
    assert_eq!(raw_tracks.track_type(), track_type, "track type");
    let num_components = track_type.num_scalar_components() as usize;

    // The default settings use the variable format, the raw settings use the full precision format
    for settings in [
        CompressionSettings::default_settings(),
        CompressionSettings::raw(),
    ] {
        let is_raw = settings.scalar_format == ScalarFormat::ScalarfFull;

        let bytes = compress_track_list(&raw_tracks, &settings).unwrap();
        let buffer = AlignedBuffer::from_bytes(&bytes);
        let tracks = CompressedTracks::new(buffer.as_bytes(), true).unwrap();

        // The precision applies to each component, a variable format must use a variable bit rate
        let bit_rate = scalar_track_bit_rate(buffer.as_bytes(), 0);
        assert_ne!(bit_rate, 0, "not constant");
        assert_eq!(bit_rate == RAW_BIT_RATE, is_raw, "raw bit rate");

        let mut context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
        context.initialize(tracks).unwrap();

        let mut writer = ScalarWriter { value: [0.0; 4] };

        // The nearest rounding policy returns each sample without interpolation
        for sample_index in 0..NUM_SAMPLES {
            let sample_time = sample_index as f32 / SAMPLE_RATE;
            context.seek(sample_time, SampleRoundingPolicy::Nearest);
            context.decompress_tracks(&mut writer);

            let expected = sample_value(sample_index);

            // The full precision format must return each value without loss
            for component_index in 0..num_components {
                let value = writer.value[component_index];
                let expected = expected[component_index];
                let threshold = if is_raw { 0.0 } else { PRECISION };
                assert!(
                    (value - expected).abs() <= threshold,
                    "sample {sample_index} component {component_index}: {value} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn quantize_scalar_float1f() {
    test_quantize_scalar_track(TrackType::Float1f);
}

#[test]
fn quantize_scalar_float2f() {
    test_quantize_scalar_track(TrackType::Float2f);
}

#[test]
fn quantize_scalar_float3f() {
    test_quantize_scalar_track(TrackType::Float3f);
}

#[test]
fn quantize_scalar_float4f() {
    test_quantize_scalar_track(TrackType::Float4f);
}

#[test]
fn quantize_scalar_vector4f() {
    test_quantize_scalar_track(TrackType::Vector4f);
}
