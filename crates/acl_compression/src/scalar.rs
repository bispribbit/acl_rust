// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Scalar track compression: port of `compress.scalar.impl.h` and the scalar steps it calls
//! (`track_list_context.h`, `optimize_looping.scalar.h`, `track_range_impl.h`, `compact.scalar.h`,
//! `normalize.scalar.h`, `quantize.scalar.h`, `write_track_data_impl.h`).
//!
//! The C++ code works on `rtm::vector4f`. Each lane is an independent IEEE operation (no FMA in
//! the target ISA), thus the same arithmetic on `[f32; 4]` gives the same bits.
#![expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "hot path: the negated comparisons keep the NaN behavior of the C++ comparisons they port"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "hot path: bounds-checked access costs measurable speed against the C++ library; indices come from the clip layout"
)]

use super::compress::CompressError;
use super::metadata::{write_track_descriptions, write_track_list_name, write_track_names};
use super::settings::{CompressionSettings, ScalarFormat};
use super::track::{SampleInterpolator, Track, TrackSamples};
use super::track_array::TrackArray;
use acl_core::compressed_tracks::{OPTIONAL_METADATA_HEADER_SIZE, hash32};
use acl_core::math::scalar;
use acl_core::types::{
    BufferTag, CompressedTracksVersion, INVALID_TRACK_INDEX, SampleLoopingPolicy,
};
use alloc::{vec, vec::Vec};

/// `k_bit_rate_num_bits`: the number of bits of each component at each bit rate, for ACL 2.1 and
/// later. Bit rate 0 is reserved for constant tracks.
const BIT_RATE_NUM_BITS: [u8; 25] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 32,
];
/// `k_highest_bit_rate`: the raw bit rate.
const HIGHEST_BIT_RATE: u8 = 24;

/// `sample_interpolation_mode_t`: how the samples of a scalar track interpolate. These values are
/// serialized, do not change them once assigned.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum InterpolationMode {
    /// Each sample uses linear interpolation. The animated data does not store the sample
    /// interpolators.
    Linear = 0,
    /// The samples use different interpolators. The animated data stores the interpolator of each
    /// sample.
    Mixed = 1,
    /// Every sample interpolator that has an effect is constant. The animated data does not store
    /// the sample interpolators.
    Constant = 2,
}

type V4 = [f32; 4];

/// A promoted sample (`track_vector4f_ex::sample_type`).
#[derive(Clone, Copy)]
struct Sample {
    value: V4,
    interpolator: SampleInterpolator,
}

/// A raw sample of a reference track: its value padded with zeros, and its interpolator.
fn reference_sample(track: &Track, sample_index: usize) -> Sample {
    let linear = SampleInterpolator::Linear;
    let pad = |v: &[f32]| {
        let mut out = [0.0; 4];
        out.iter_mut().zip(v).for_each(|(d, s)| *d = *s);
        out
    };
    let get = |sample: Option<Sample>| {
        sample.unwrap_or(Sample {
            value: [0.0; 4],
            interpolator: linear,
        })
    };
    get(match track.samples() {
        TrackSamples::Float1(v) => v.get(sample_index).map(|s| Sample {
            value: pad(&[*s]),
            interpolator: linear,
        }),
        TrackSamples::Float2(v) => v.get(sample_index).map(|s| Sample {
            value: pad(s),
            interpolator: linear,
        }),
        TrackSamples::Float3(v) => v.get(sample_index).map(|s| Sample {
            value: pad(s),
            interpolator: linear,
        }),
        TrackSamples::Float4(v) => v.get(sample_index).map(|s| Sample {
            value: *s,
            interpolator: linear,
        }),
        TrackSamples::Vector4(v) => v.get(sample_index).map(|s| Sample {
            value: s.to_array(),
            interpolator: linear,
        }),
        TrackSamples::Float1Ex(v) => v.get(sample_index).map(|s| Sample {
            value: pad(&[s.value]),
            interpolator: s.interpolator,
        }),
        TrackSamples::Float2Ex(v) => v.get(sample_index).map(|s| Sample {
            value: pad(&s.value),
            interpolator: s.interpolator,
        }),
        TrackSamples::Float3Ex(v) => v.get(sample_index).map(|s| Sample {
            value: pad(&s.value),
            interpolator: s.interpolator,
        }),
        TrackSamples::Float4Ex(v) => v.get(sample_index).map(|s| Sample {
            value: s.value,
            interpolator: s.interpolator,
        }),
        TrackSamples::Vector4Ex(v) => v.get(sample_index).map(|s| Sample {
            value: s.value.to_array(),
            interpolator: s.interpolator,
        }),
        TrackSamples::Vqv(_) | TrackSamples::Vq(_) | TrackSamples::Vqs(_) => None,
    })
}

/// `_mm_min_ps(a, b)`: `a < b ? a : b`, lane by lane.
fn min4(a: V4, b: V4) -> V4 {
    core::array::from_fn(|i| if a[i] < b[i] { a[i] } else { b[i] })
}

/// `_mm_max_ps(a, b)`: `a > b ? a : b`, lane by lane.
fn max4(a: V4, b: V4) -> V4 {
    core::array::from_fn(|i| if a[i] > b[i] { a[i] } else { b[i] })
}

/// `vector_round_symmetric` (SSE4 path): rounds half away from zero.
pub fn round_symmetric(value: f32) -> f32 {
    scalar::round(value)
}

/// The state of a compression (`track_list_context`).
struct Context<'a> {
    /// Original track list provided to compression (raw).
    reference_list: &'a TrackArray,
    /// Mutable tracks we operate on (lossy): the promoted tracks (`track_vector4f_ex`) with their
    /// precision. We promote scalar tracks to 4 component vectors with padding.
    tracks: Vec<(f32, Vec<Sample>)>,
    /// Range min and extent per track.
    ranges: Vec<(V4, V4)>,
    /// Whether or not each track is constant (a bitset in C++).
    constant: Vec<bool>,
    /// The bit rate of each track, `u8::MAX` when the track is constant.
    bit_rates: Vec<u8>,
    /// The track index of each output track (`track_output_indices`), without the stripped tracks.
    output_indices: Vec<u32>,
    modes: Vec<InterpolationMode>,
    num_samples: u32,
    sample_rate: f32,
    looping_policy: SampleLoopingPolicy,
}

impl<'a> Context<'a> {
    /// `initialize_context`: also returns whether or not all samples are valid. Like C++, it tests
    /// only the first component of each sample.
    fn new(track_list: &'a TrackArray) -> (Self, bool) {
        let num_samples = track_list.num_samples_per_track();
        let mut are_samples_valid = true;
        let tracks = track_list
            .tracks()
            .iter()
            .map(|track| {
                let precision = track.scalar_desc().map_or(0.0, |desc| desc.precision);
                let samples: Vec<Sample> = (0..num_samples as usize)
                    .map(|i| {
                        let sample = reference_sample(track, i);
                        are_samples_valid &= sample.value[0].is_finite();
                        sample
                    })
                    .collect();
                (precision, samples)
            })
            .collect();

        // `create_output_track_mapping`, the tracks with an invalid output index are stripped from
        // the output
        let num_output_tracks = track_list
            .tracks()
            .iter()
            .filter(|track| track.output_index() != INVALID_TRACK_INDEX)
            .count();
        let mut output_indices = vec![0; num_output_tracks];
        for (track_index, track) in track_list.tracks().iter().enumerate() {
            if let Some(slot) = output_indices.get_mut(track.output_index() as usize) {
                *slot = track_index as u32;
            }
        }

        let context = Self {
            reference_list: track_list,
            tracks,
            ranges: Vec::new(),
            constant: Vec::new(),
            bit_rates: Vec::new(),
            output_indices,
            modes: Vec::new(),
            num_samples,
            sample_rate: track_list.sample_rate(),
            looping_policy: track_list.looping_policy(),
        };
        (context, are_samples_valid)
    }

    const fn num_tracks(&self) -> usize {
        self.tracks.len()
    }

    fn reference(&self, track_index: usize) -> &Track {
        &self.reference_list.tracks()[track_index]
    }

    fn mode(&self, track_index: usize) -> InterpolationMode {
        self.modes
            .get(track_index)
            .copied()
            .unwrap_or(InterpolationMode::Linear)
    }

    /// Returns true if an output track does not use the linear sample interpolation mode.
    fn has_extended_samples(&self) -> bool {
        self.output_indices
            .iter()
            .any(|&track_index| self.mode(track_index as usize) != InterpolationMode::Linear)
    }

    /// `optimize_looping`: detects if our last sample matches the first, if it does we are looping
    /// and we can remove the last sample and wrap instead of clamping.
    fn optimize_looping(&mut self, settings: &CompressionSettings) {
        if !settings.optimize_loops
            || self.looping_policy == SampleLoopingPolicy::Wrap
            || self.num_samples <= 1
            || self.tracks.is_empty()
        {
            // Nothing to do: we don't want to optimize loops, they are already optimized, we have 1
            // or fewer samples and can't wrap, or there is no data
            return;
        }
        let last = self.num_samples as usize - 1;
        let is_wrapping = self.tracks.iter().all(|(precision, samples)| {
            let (first, last) = (samples[0].value, samples[last].value);
            (0..4).all(|i| (first[i] - last[i]).abs() <= *precision)
        });
        if is_wrapping {
            // Our last sample matches the first, we can wrap
            self.num_samples -= 1;
            self.looping_policy = SampleLoopingPolicy::Wrap;
            for (_, samples) in &mut self.tracks {
                samples.truncate(last);
            }
        }
    }

    /// `extract_track_ranges`
    fn extract_track_ranges(&mut self) {
        self.ranges = self
            .tracks
            .iter()
            .map(|(_, samples)| {
                let (min, max) = samples
                    .iter()
                    .fold(([1e10; 4], [-1e10; 4]), |(min, max), s| {
                        (min4(min, s.value), max4(max, s.value))
                    });
                (min, core::array::from_fn(|i| max[i] - min[i]))
            })
            .collect();
    }

    /// `extract_constant_tracks`: a track is constant when the extent of each component is below
    /// the precision.
    fn extract_constant_tracks(&mut self) {
        self.constant = self
            .tracks
            .iter()
            .zip(&self.ranges)
            .map(|((precision, _), (_, extent))| extent.iter().all(|e| e.abs() < *precision))
            .collect();
    }

    /// `normalize_tracks`: normalizes our samples into the track wide ranges per track.
    fn normalize_tracks(&mut self) {
        for ((samples, (min, extent)), &constant) in self
            .tracks
            .iter_mut()
            .map(|(_, s)| s)
            .zip(&self.ranges)
            .zip(&self.constant)
        {
            if constant {
                // Constant tracks don't need to be modified
                continue;
            }
            for sample in samples.iter_mut() {
                sample.value = core::array::from_fn(|i| {
                    // normalized value is between [0.0 .. 1.0]
                    // value = (normalized value * range extent) + range min
                    // normalized value = (value - range min) / range extent
                    let normalized = (sample.value[i] - min[i]) / extent[i];
                    // Clamp because the division might be imprecise
                    let normalized = if normalized < 1.0 { normalized } else { 1.0 };
                    if extent[i] < 0.000_000_001 {
                        0.0
                    } else {
                        normalized
                    }
                });
            }
        }
    }

    /// `quantize_tracks`: finds how many bits we need per track and quantizes everything.
    #[expect(
        clippy::excessive_nesting,
        reason = "hot loop of the scalar bit rate search, kept in the shape of the C++ code it ports"
    )]
    fn quantize_tracks(&mut self, scalar_format: ScalarFormat) {
        self.bit_rates = vec![u8::MAX; self.num_tracks()];
        for track_index in 0..self.num_tracks() {
            if self.constant[track_index] {
                // Constant tracks don't need to be modified
                continue;
            }
            let num_components = self
                .reference(track_index)
                .track_type()
                .num_scalar_components() as usize;
            let num_samples = self.num_samples as usize;
            let (min, extent) = self.ranges[track_index];
            let precision = self.tracks[track_index].0;
            let raw_samples: Vec<V4> = (0..num_samples)
                .map(|i| reference_sample(self.reference(track_index), i).value)
                .collect();
            let samples = &mut self.tracks[track_index].1;

            // Default to raw if we fail to find something better
            let mut best_bit_rate = HIGHEST_BIT_RATE;
            // First we look for the best bit rate possible that keeps us within our precision
            // target. With the full precision format, we keep the raw bit rate and we do not search
            if scalar_format == ScalarFormat::ScalarfVariable {
                // Skip the raw bit rate and the constant bit rate
                for bit_rate in (1..HIGHEST_BIT_RATE).rev() {
                    let max_value =
                        ((1_u32 << BIT_RATE_NUM_BITS[usize::from(bit_rate)]) - 1) as f32;
                    let inv_max_value = 1.0 / max_value;
                    let is_error_too_high =
                        samples.iter().zip(&raw_samples).any(|(sample, raw)| {
                            (0..num_components).any(|i| {
                                // Decay our value through quantization: pack and unpack the
                                // normalized value
                                let decayed =
                                    round_symmetric(sample.value[i] * max_value) * inv_max_value;
                                // Undo normalization
                                let decayed =
                                    scalar::vector_lane_mul_add(decayed, extent[i], min[i]);
                                let delta = (raw[i] - decayed).abs();
                                // `!(delta <= precision)` is also true for NaN
                                !(delta <= precision)
                            })
                        });
                    if is_error_too_high {
                        // Our error is too high, use the previous bit rate
                        break;
                    }
                    // We were accurate enough, this is the best bit rate so far
                    best_bit_rate = bit_rate;
                }
            }
            self.bit_rates[track_index] = best_bit_rate;

            // Done, update our track with the final result
            if best_bit_rate == HIGHEST_BIT_RATE {
                // We can't quantize this track, keep it raw
                for (sample, raw) in samples.iter_mut().zip(&raw_samples) {
                    sample.value[..num_components].copy_from_slice(&raw[..num_components]);
                }
            } else {
                // Use the selected bit rate to quantize our track, the packed values are still
                // floats
                let max_value =
                    ((1_u32 << BIT_RATE_NUM_BITS[usize::from(best_bit_rate)]) - 1) as f32;
                for sample in samples.iter_mut() {
                    sample.value = sample.value.map(|v| round_symmetric(v * max_value));
                }
            }
        }
    }

    /// `extract_sample_interpolation_modes`: finds the sample interpolation mode of each track.
    /// Call this function after the constant tracks are known and after the looping optimization.
    fn extract_sample_interpolation_modes(&mut self) {
        self.modes = (0..self.num_tracks())
            .map(|track_index| {
                if self.constant[track_index] {
                    // A constant track has no animated data, thus it does not need sample
                    // interpolators
                    InterpolationMode::Linear
                } else {
                    self.sample_interpolation_mode(track_index)
                }
            })
            .collect();
    }

    /// `get_sample_interpolation_mode`: how the samples of a mutable track interpolate. The mode
    /// ignores each interpolator that has no effect on the output. Call this function after the
    /// looping optimization, because it uses the final number of samples.
    fn sample_interpolation_mode(&self, track_index: usize) -> InterpolationMode {
        let reference = self.reference(track_index);
        let num_components = reference.track_type().num_scalar_components() as usize;
        let num_samples = self.num_samples as usize;
        let (mut has_constant, mut has_linear) = (false, false);
        for (sample_index, sample) in self.tracks[track_index]
            .1
            .iter()
            .enumerate()
            .take(num_samples)
        {
            // `is_sample_interpolator_used`: does the interpolator of the sample have an effect on
            // the output? The interpolator of a sample controls the interval from that sample to
            // the next sample. Two kinds of interpolators have no effect:
            // - The interpolator of the last sample, when we do not wrap: no interval follows it.
            // - The interpolator of a sample with the same value as the next sample: each
            //   interpolator gives that value. The linear interpolation can give a value that is 1
            //   ulp from it.
            let is_last_sample = sample_index == num_samples - 1;
            if is_last_sample && self.looping_policy != SampleLoopingPolicy::Wrap {
                continue;
            }
            // When we wrap, the last sample interpolates to the first sample
            let next_index = if is_last_sample { 0 } else { sample_index + 1 };
            // Equal raw values give equal quantized values, thus we compare the raw values
            let value = reference_sample(reference, sample_index).value;
            let next_value = reference_sample(reference, next_index).value;
            let differs =
                (0..num_components).any(|i| value[i].to_bits() != next_value[i].to_bits());
            if !differs {
                continue;
            }
            match sample.interpolator {
                SampleInterpolator::Constant => has_constant = true,
                SampleInterpolator::Linear => has_linear = true,
            }
        }
        if has_constant && has_linear {
            InterpolationMode::Mixed
        } else if has_constant {
            InterpolationMode::Constant
        } else {
            // A track without a used interpolator is linear, it is the default mode
            InterpolationMode::Linear
        }
    }

    fn is_raw(&self, track_index: usize) -> bool {
        self.bit_rates[track_index] == HIGHEST_BIT_RATE
    }

    fn num_components(&self) -> usize {
        self.reference_list.track_type().num_scalar_components() as usize
    }

    /// `write_track_metadata`: one byte per output track. Packing (listed from LSB):
    /// - Bits `[0, 5)`: bit rate
    /// - Bits `[5, 7)`: sample interpolation mode, see `InterpolationMode`
    /// - Bit 7: unused
    fn write_track_metadata(&self, out: &mut Vec<u8>) {
        for &track_index in &self.output_indices {
            let track_index = track_index as usize;
            let bit_rate = if self.constant[track_index] {
                0
            } else {
                self.bit_rates[track_index]
            };
            out.push((bit_rate & 31) | ((self.mode(track_index) as u8) << 5));
        }
    }

    /// `write_track_constant_values`: the first raw sample of each constant track.
    fn write_track_constant_values(&self, out: &mut Vec<u8>) {
        let num_components = self.num_components();
        for &track_index in &self.output_indices {
            let track_index = track_index as usize;
            if !self.constant[track_index] {
                continue;
            }
            let value = reference_sample(self.reference(track_index), 0).value;
            value[..num_components]
                .iter()
                .for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
        }
    }

    /// `write_track_range_values`: the range min then the range extent of each quantized track.
    /// Constant and raw tracks have no range.
    fn write_track_range_values(&self, out: &mut Vec<u8>) {
        let num_components = self.num_components();
        for &track_index in &self.output_indices {
            let track_index = track_index as usize;
            if self.constant[track_index] || self.is_raw(track_index) {
                continue;
            }
            let (min, extent) = &self.ranges[track_index];
            min[..num_components]
                .iter()
                .for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
            extent[..num_components]
                .iter()
                .for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
        }
    }

    /// `write_track_animated_values`: the components of each animated track, sample by sample. The
    /// number of bits written is in `out`.
    fn write_track_animated_values(&self, out: &mut BitWriter) {
        let num_components = self.num_components();
        for sample_index in 0..self.num_samples as usize {
            for &track_index in &self.output_indices {
                let track_index = track_index as usize;
                if self.constant[track_index] {
                    continue;
                }
                let bit_rate = self.bit_rates[track_index];
                let num_bits = u32::from(BIT_RATE_NUM_BITS[usize::from(bit_rate)]);
                let sample = self.tracks[track_index].1[sample_index];
                if self.mode(track_index) == InterpolationMode::Mixed {
                    // The interpolator precedes the value, on a single bit
                    out.write(sample.interpolator as u32, 1);
                }
                if bit_rate == HIGHEST_BIT_RATE {
                    let raw = reference_sample(self.reference(track_index), sample_index).value;
                    raw[..num_components]
                        .iter()
                        .for_each(|v| out.write(v.to_bits(), 32));
                } else {
                    sample.value[..num_components]
                        .iter()
                        // Our values are still floats, cast to int
                        .for_each(|&v| out.write(v as u32, num_bits));
                }
            }
        }
    }
}

/// Writes values MSB first into a zeroed buffer (what `memcpy_bits` does with big endian values).
#[derive(Default)]
pub struct BitWriter {
    pub bytes: Vec<u8>,
    pub num_bits: u64,
}

impl BitWriter {
    /// Writes the `num_bits` low bits of `value`, most significant first.
    pub fn write(&mut self, value: u32, num_bits: u32) {
        for bit in (0..num_bits).rev() {
            let byte_index = (self.num_bits / 8) as usize;
            if byte_index >= self.bytes.len() {
                self.bytes.push(0);
            }
            if (value >> bit) & 1 != 0 {
                self.bytes[byte_index] |= 0x80 >> (self.num_bits % 8);
            }
            self.num_bits += 1;
        }
    }
}

const fn align4(value: usize) -> usize {
    value.next_multiple_of(4)
}

fn put_u32(buffer: &mut [u8], offset: usize, value: u32) {
    buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

/// `compress_scalar_track_list`
pub fn compress_scalar_track_list(
    track_list: &TrackArray,
    settings: &CompressionSettings,
) -> Result<Vec<u8>, CompressError> {
    let (mut context, are_samples_valid) = Context::new(track_list);
    if !are_samples_valid {
        return Err(CompressError::NonFiniteSamples);
    }
    // Wrap instead of clamp if we loop
    context.optimize_looping(settings);
    // Extract our ranges now, we need it for compacting the constant tracks
    context.extract_track_ranges();
    // Compact and collapse the constant tracks
    context.extract_constant_tracks();
    // Normalize our samples into the track wide ranges per track
    context.normalize_tracks();
    // Find how many bits we need per track and quantize everything
    context.quantize_tracks(settings.scalar_format);
    // Find how each track interpolates its samples
    context.extract_sample_interpolation_modes();

    // Done transforming our input tracks, time to pack them into their final form
    let mut per_track_metadata = Vec::new();
    context.write_track_metadata(&mut per_track_metadata);
    let mut constant_values = Vec::new();
    context.write_track_constant_values(&mut constant_values);
    let mut range_values = Vec::new();
    context.write_track_range_values(&mut range_values);
    let mut animated = BitWriter::default();
    context.write_track_animated_values(&mut animated);
    // Round up to nearest byte
    let animated_values_size = animated.num_bits.div_ceil(8) as usize;
    let num_bits_per_frame = if context.num_samples != 0 {
        (animated.num_bits / u64::from(context.num_samples)) as u32
    } else {
        0
    };

    const RAW_HEADER_SIZE: usize = 8;
    const TRACKS_HEADER_SIZE: usize = 24;
    const SCALAR_HEADER_SIZE: usize = 20;
    // Buffer layout:
    // - Raw buffer header, tracks header, scalar tracks header
    // - Per track metadata
    // - Constant values, aligned to 4 bytes
    // - Range values
    // - Animated values
    // - Optional metadata, then its header, both aligned to 4 bytes
    let scalar_header_offset = RAW_HEADER_SIZE + TRACKS_HEADER_SIZE;
    let metadata_per_track_offset = scalar_header_offset + SCALAR_HEADER_SIZE;
    let constant_values_offset = align4(metadata_per_track_offset + per_track_metadata.len());
    let range_values_offset = constant_values_offset + constant_values.len();
    let animated_values_offset = range_values_offset + range_values.len();
    let mut buffer_size = animated_values_offset + animated_values_size;

    // Optional metadata
    let metadata_start_offset = align4(buffer_size);
    let metadata = &settings.metadata;
    let output_indices = &context.output_indices;
    let list_name = metadata
        .include_track_list_name
        .then(|| write_track_list_name(track_list));
    let names = metadata
        .include_track_names
        .then(|| write_track_names(track_list, output_indices));
    let descriptions = metadata
        .include_track_descriptions
        .then(|| write_track_descriptions(track_list, output_indices));
    let mut metadata_size = list_name.as_ref().map_or(0, Vec::len);
    metadata_size = align4(metadata_size) + names.as_ref().map_or(0, Vec::len);
    metadata_size = align4(metadata_size) + descriptions.as_ref().map_or(0, Vec::len);
    if metadata_size != 0 {
        buffer_size = align4(align4(buffer_size) + metadata_size) + OPTIONAL_METADATA_HEADER_SIZE;
    } else {
        buffer_size += 15; // Padding for unaligned 16 byte loads
    }

    let mut buffer = vec![0_u8; buffer_size];
    let num_output_tracks = output_indices.len() as u32;
    let has_tracks = num_output_tracks != 0;

    // Write our primary header (`tracks_header`)
    put_u32(&mut buffer, 8, BufferTag::CompressedTracks as u32);
    buffer[12..14].copy_from_slice(&CompressedTracksVersion::LATEST.0.to_le_bytes());
    buffer[14] = 0; // uniformly sampled
    buffer[15] = track_list.track_type() as u8;
    put_u32(&mut buffer, 16, num_output_tracks);
    put_u32(
        &mut buffer,
        20,
        if has_tracks { context.num_samples } else { 0 },
    );
    put_u32(
        &mut buffer,
        24,
        if has_tracks {
            context.sample_rate.to_bits()
        } else {
            0
        },
    );
    // - Bit 29: has extended samples? True when a track does not use the linear sample
    //   interpolation mode
    // - Bit 30: is wrap optimized? See `SampleLoopingPolicy` for details
    // - Bit 31: has metadata?
    let misc_packed = (u32::from(context.has_extended_samples()) << 29)
        | (u32::from(context.looping_policy == SampleLoopingPolicy::Wrap) << 30)
        | (u32::from(metadata_size != 0) << 31);
    put_u32(&mut buffer, 28, misc_packed);

    // Write our scalar tracks header (`scalar_tracks_header`): offsets are relative to it
    let relative = |offset: usize| (offset - scalar_header_offset) as u32;
    put_u32(&mut buffer, scalar_header_offset, num_bits_per_frame);
    put_u32(
        &mut buffer,
        scalar_header_offset + 4,
        relative(metadata_per_track_offset),
    );
    put_u32(
        &mut buffer,
        scalar_header_offset + 8,
        relative(constant_values_offset),
    );
    put_u32(
        &mut buffer,
        scalar_header_offset + 12,
        relative(range_values_offset),
    );
    put_u32(
        &mut buffer,
        scalar_header_offset + 16,
        relative(animated_values_offset),
    );

    fn copy(buffer: &mut [u8], offset: usize, bytes: &[u8]) {
        buffer[offset..offset + bytes.len()].copy_from_slice(bytes);
    }
    // Write our compressed data
    copy(&mut buffer, metadata_per_track_offset, &per_track_metadata);
    copy(&mut buffer, constant_values_offset, &constant_values);
    copy(&mut buffer, range_values_offset, &range_values);
    copy(&mut buffer, animated_values_offset, &animated.bytes);

    // Optional metadata header is last
    if metadata_size != 0 {
        let header = buffer_size - OPTIONAL_METADATA_HEADER_SIZE;
        let mut offset = metadata_start_offset;
        let mut fields = [super::metadata::INVALID_PTR_OFFSET; 5];
        fields[4] = 0; // contributing_error: left zeroed for scalar tracks
        if let Some(name) = &list_name {
            fields[0] = offset as u32;
            copy(&mut buffer, offset, name);
            offset += name.len();
        }
        if let Some(names) = &names {
            offset = align4(offset);
            fields[1] = offset as u32;
            copy(&mut buffer, offset, names);
            offset += names.len();
        }
        // fields[2]: parent track indices are not supported for scalar tracks
        if let Some(descriptions) = &descriptions {
            offset = align4(offset);
            fields[3] = offset as u32;
            copy(&mut buffer, offset, descriptions);
        }
        for (i, field) in fields.iter().enumerate() {
            buffer[header + i * 4..header + i * 4 + 4].copy_from_slice(&field.to_le_bytes());
        }
    }

    // Finish the raw buffer header, hash everything but the raw buffer header
    put_u32(&mut buffer, 0, buffer_size as u32);
    let hash = hash32(&buffer[RAW_HEADER_SIZE..]);
    put_u32(&mut buffer, 4, hash);
    Ok(buffer)
}
