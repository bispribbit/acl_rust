// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `acl/core/interpolation_utils.h`.
//!
//! The float operations are in the same order as the C++ code, thus the results are bit-exact.
#![expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "hot path: the negated comparisons keep the NaN behavior of the C++ comparisons they port"
)]
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]

use super::types::{SampleLoopingPolicy, SampleRoundingPolicy};
use crate::math::scalar;

/// Result of a search for the two samples to interpolate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterpolationSamples {
    /// The sample at or before the sample time.
    pub sample_index0: u32,
    /// The sample after it: the last sample repeats with the clamp looping policy, and the first
    /// sample follows the last one with the wrap looping policy.
    pub sample_index1: u32,
    /// The weight of `sample_index1`, between 0.0 and 1.0, after the rounding policy.
    pub interpolation_alpha: f32,
}

/// Returns the interpolation alpha after the rounding policy is applied.
#[inline(always)]
pub fn apply_rounding_policy(interpolation_alpha: f32, policy: SampleRoundingPolicy) -> f32 {
    match policy {
        // If we don't round, we'll interpolate and we need the alpha value unchanged.
        // If we require the value per track, we might need the alpha value unchanged as well,
        // rounding is handled later.
        SampleRoundingPolicy::None | SampleRoundingPolicy::PerTrack => interpolation_alpha,
        SampleRoundingPolicy::Floor => 0.0,
        SampleRoundingPolicy::Ceil => 1.0,
        SampleRoundingPolicy::Nearest => scalar::floor(interpolation_alpha + 0.5),
    }
}

/// Finds the two samples to interpolate from a clip duration.
///
/// Calculates the sample indices and the interpolation required to linearly interpolate when the
/// samples are uniform.
/// If the sample rate is available, prefer using
/// [`find_linear_interpolation_samples_with_sample_rate`] instead. It is faster and more accurate.
///
/// With the clamp looping policy, the returned sample indices are clamped and do not loop. If the
/// wrap looping policy is used:
/// - the `num_samples` value must be the actual number of samples stored in memory, it must not
///   include the artificially repeating first sample.
/// - the `duration` value must include the repeating first sample.
///
/// `num_samples` must not be 0, `duration` must be finite, `sample_time` must be between 0 and
/// `duration`, and `looping_policy` cannot be [`SampleLoopingPolicy::AsCompressed`]. The C++ code
/// asserts this.
pub fn find_linear_interpolation_samples_with_duration(
    num_samples: u32,
    duration: f32,
    sample_time: f32,
    rounding_policy: SampleRoundingPolicy,
    looping_policy: SampleLoopingPolicy,
) -> InterpolationSamples {
    // Samples are evenly spaced, trivially calculate the indices that we need
    let last_sample_index = num_samples.wrapping_sub(1);

    let sample_rate = if duration == 0.0 {
        0.0
    } else if looping_policy == SampleLoopingPolicy::Clamp {
        last_sample_index as f32 / duration
    } else {
        num_samples as f32 / duration // Duration includes our repeating first sample
    };

    let mut sample_index = sample_time * sample_rate;
    let mut sample_index0 = sample_index as u32;
    let next_sample_index = sample_index0.wrapping_add(1);

    let sample_index1;
    if looping_policy == SampleLoopingPolicy::Clamp {
        sample_index1 = next_sample_index.min(last_sample_index);
    } else if sample_index0 > last_sample_index {
        // We are sampling our repeating first sample with full weight
        sample_index = 0.0;
        sample_index0 = 0;
        sample_index1 = 0;
    } else {
        sample_index1 = if next_sample_index >= num_samples {
            0
        } else {
            next_sample_index
        };
    }

    let interpolation_alpha = sample_index - sample_index0 as f32;
    InterpolationSamples {
        sample_index0,
        sample_index1,
        interpolation_alpha: apply_rounding_policy(interpolation_alpha, rounding_policy),
    }
}

/// Finds the two samples to interpolate from a sample rate.
///
/// This is the function that decompression calls on every seek.
///
/// Calculates the sample indices and the interpolation required to linearly interpolate when the
/// samples are uniform.
/// With the clamp looping policy, the returned sample indices are clamped and do not loop. With the
/// wrap looping policy, `num_samples` must not include the artificially repeating first sample.
///
/// `num_samples` must not be 0 and `looping_policy` cannot be
/// [`SampleLoopingPolicy::AsCompressed`]. The C++ code asserts this.
#[inline(always)]
pub fn find_linear_interpolation_samples_with_sample_rate(
    num_samples: u32,
    sample_rate: f32,
    sample_time: f32,
    rounding_policy: SampleRoundingPolicy,
    looping_policy: SampleLoopingPolicy,
) -> InterpolationSamples {
    // Samples are evenly spaced, trivially calculate the indices that we need
    //
    // TODO: Would it be faster to do the index calculation entirely with floating point?
    // SSE4 can floor with a single instruction.
    // We don't need the index1, there are no dependencies there, we can still convert the float
    // index0 into an integer, do the min.
    // This would break the dependency chains, right now the index0 depends on `sample_index` and
    // `interpolation_alpha` depends on index0.
    // Generating index0 is slow, and converting it back to float is slow.
    // If we keep index0 as a float and floor it as a float, we can calculate index1 at the same
    // time as the interpolation alpha.
    let last_sample_index = num_samples.wrapping_sub(1);

    let mut sample_index = sample_time * sample_rate;
    let mut sample_index0 = sample_index as u32;
    let next_sample_index = sample_index0.wrapping_add(1);

    let sample_index1;
    if looping_policy == SampleLoopingPolicy::Clamp {
        sample_index1 = next_sample_index.min(last_sample_index);
    } else if sample_index0 > last_sample_index {
        // We are sampling our repeating first sample with full weight
        sample_index = 0.0;
        sample_index0 = 0;
        sample_index1 = 0;
    } else {
        sample_index1 = if next_sample_index >= num_samples {
            0
        } else {
            next_sample_index
        };
    }

    let interpolation_alpha = sample_index - sample_index0 as f32;
    InterpolationSamples {
        sample_index0,
        sample_index1,
        interpolation_alpha: apply_rounding_policy(interpolation_alpha, rounding_policy),
    }
}

/// Returns the interpolation alpha between two sample indices that are not next to each other.
///
/// This happens when the samples in between have been removed from the clip or moved to a database.
/// `sample_index` is the sample time in samples (with a fractional part). `sample_index0` must be
/// below `sample_index1`, unless `sample_index1` is 0 and the looping policy wraps.
#[inline(always)]
pub fn find_linear_interpolation_alpha(
    sample_index: f32,
    sample_index0: u32,
    sample_index1: u32,
    rounding_policy: SampleRoundingPolicy,
    _looping_policy: SampleLoopingPolicy,
) -> f32 {
    if rounding_policy == SampleRoundingPolicy::Floor {
        return 0.0;
    } else if rounding_policy == SampleRoundingPolicy::Ceil {
        return 1.0;
    } else if sample_index0 == sample_index1 {
        return 0.0;
    }

    let interpolation_alpha = if sample_index0 < sample_index1 {
        (sample_index - sample_index0 as f32) / (sample_index1 - sample_index0) as f32
    } else {
        // Wrapping: the last sample interpolates with the first sample
        sample_index - sample_index0 as f32
    };

    // If we don't round, we'll interpolate and we need the alpha value unchanged.
    // If we require the value per track, we might need the alpha value unchanged as well, rounding
    // is handled later.
    if rounding_policy == SampleRoundingPolicy::None
        || rounding_policy == SampleRoundingPolicy::PerTrack
    {
        interpolation_alpha
    } else {
        // SampleRoundingPolicy::Nearest
        scalar::floor(interpolation_alpha + 0.5)
    }
}

/// `acl_impl::find_constant_interpolation_alpha`: returns 0.0 or 1.0 for a sample that uses
/// constant interpolation.
///
/// A constant sample keeps its value until the next sample. The next sample is used when the
/// rounding policy selects it (ceil or nearest), or when the policy is none (or per track) and
/// float error at a sample time puts `sample_index` within a few ULPs below the next integer (for
/// example `63.0 / 30.0 * 30.0 = 62.9999962`).
pub fn find_constant_interpolation_alpha(
    sample_time: f32,
    sample_rate: f32,
    sample_index0: u32,
    interpolation_alpha: f32,
    rounding_policy: SampleRoundingPolicy,
) -> f32 {
    if rounding_policy != SampleRoundingPolicy::None
        && rounding_policy != SampleRoundingPolicy::PerTrack
    {
        return interpolation_alpha;
    }

    // Guard samples far from the next integer, large indices (>= 2^21) where adjacent floats are >=
    // 0.25 apart, and wrap end-of-clip where `sample_index0` resets to 0.
    if !(interpolation_alpha >= 0.5) {
        return 0.0;
    }

    let sample_index = sample_time * sample_rate;
    let next_sample_index = (sample_index0 + 1) as f32;
    if sample_index >= next_sample_index {
        return 1.0;
    }

    const MAX_ULP_DISTANCE: u32 = 4;
    let distance = next_sample_index
        .to_bits()
        .wrapping_sub(sample_index.to_bits());
    if distance < MAX_ULP_DISTANCE {
        1.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use SampleLoopingPolicy::{Clamp, Wrap};
    use SampleRoundingPolicy::{Ceil, Floor, Nearest, PerTrack};

    const ERROR_THRESHOLD: f32 = 1.0e-6;
    const NONE: SampleRoundingPolicy = SampleRoundingPolicy::None;

    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() < ERROR_THRESHOLD
    }

    type SearchCase = (u32, f32, f32, SampleRoundingPolicy, u32, u32, f32);

    fn check_with_duration(looping_policy: SampleLoopingPolicy, cases: &[SearchCase]) {
        for &(num_samples, duration, time, rounding, key0, key1, alpha) in cases {
            let result = find_linear_interpolation_samples_with_duration(
                num_samples,
                duration,
                time,
                rounding,
                looping_policy,
            );
            assert_eq!(
                result.sample_index0, key0,
                "{num_samples} {duration} {time} {rounding:?} {looping_policy:?}"
            );
            assert_eq!(
                result.sample_index1, key1,
                "{num_samples} {duration} {time} {rounding:?} {looping_policy:?}"
            );
            assert!(
                near(result.interpolation_alpha, alpha),
                "{num_samples} {duration} {time} {rounding:?} {looping_policy:?}: {}",
                result.interpolation_alpha
            );
        }
    }

    fn check_with_sample_rate(looping_policy: SampleLoopingPolicy, cases: &[SearchCase]) {
        for &(num_samples, sample_rate, time, rounding, key0, key1, alpha) in cases {
            let result = find_linear_interpolation_samples_with_sample_rate(
                num_samples,
                sample_rate,
                time,
                rounding,
                looping_policy,
            );
            assert_eq!(
                result.sample_index0, key0,
                "{num_samples} {sample_rate} {time} {rounding:?} {looping_policy:?}"
            );
            assert_eq!(
                result.sample_index1, key1,
                "{num_samples} {sample_rate} {time} {rounding:?} {looping_policy:?}"
            );
            assert!(
                near(result.interpolation_alpha, alpha),
                "{num_samples} {sample_rate} {time} {rounding:?} {looping_policy:?}: {}",
                result.interpolation_alpha
            );
        }
    }

    // Port of tests/sources/core/test_interpolation_utils.cpp
    #[test]
    fn interpolation_utils_with_duration_clamp() {
        check_with_duration(
            Clamp,
            &[
                (31, 1.0, 0.0, NONE, 0, 1, 0.0),
                (31, 1.0, 1.0 / 30.0, NONE, 1, 2, 0.0),
                (31, 1.0, 2.5 / 30.0, NONE, 2, 3, 0.5),
                (31, 1.0, 1.0, NONE, 30, 30, 0.0),
                (31, 1.0, 2.5 / 30.0, Floor, 2, 3, 0.0),
                (31, 1.0, 2.5 / 30.0, Ceil, 2, 3, 1.0),
                (31, 1.0, 2.4 / 30.0, Nearest, 2, 3, 0.0),
                (31, 1.0, 2.6 / 30.0, Nearest, 2, 3, 1.0),
                // Static pose
                (1, 0.0, 0.0, NONE, 0, 0, 0.0),
                (1, 0.0, 0.0, Floor, 0, 0, 0.0),
                (1, 0.0, 0.0, Ceil, 0, 0, 1.0),
                (1, 0.0, 0.0, Nearest, 0, 0, 0.0),
            ],
        );
    }

    #[test]
    fn interpolation_utils_with_duration_wrap() {
        check_with_duration(
            Wrap,
            &[
                (30, 1.0, 0.0, NONE, 0, 1, 0.0),
                (30, 1.0, 1.0 / 30.0, NONE, 1, 2, 0.0),
                (30, 1.0, 2.5 / 30.0, NONE, 2, 3, 0.5),
                (30, 1.0, 1.0, NONE, 0, 0, 0.0),
                (30, 1.0, 2.5 / 30.0, Floor, 2, 3, 0.0),
                (30, 1.0, 2.5 / 30.0, Ceil, 2, 3, 1.0),
                (30, 1.0, 2.4 / 30.0, Nearest, 2, 3, 0.0),
                (30, 1.0, 2.6 / 30.0, Nearest, 2, 3, 1.0),
                // Static pose
                (1, 1.0 / 30.0, 0.0, NONE, 0, 0, 0.0),
                (1, 1.0 / 30.0, 0.0, Floor, 0, 0, 0.0),
                (1, 1.0 / 30.0, 0.0, Ceil, 0, 0, 1.0),
                (1, 1.0 / 30.0, 0.0, Nearest, 0, 0, 0.0),
                // When we wrap, even a static pose has some duration
                (1, 1.0 / 30.0, 0.5 / 30.0, NONE, 0, 0, 0.5),
                (1, 1.0 / 30.0, 1.0 / 30.0, Floor, 0, 0, 0.0),
                (1, 1.0 / 30.0, 1.0 / 30.0, Ceil, 0, 0, 1.0),
            ],
        );

        // At the end of a wrapped static pose, the alpha can be 0.0 or 1.0
        for rounding in [NONE, Nearest] {
            let result = find_linear_interpolation_samples_with_duration(
                1,
                1.0 / 30.0,
                1.0 / 30.0,
                rounding,
                Wrap,
            );
            assert_eq!(result.sample_index0, 0);
            assert_eq!(result.sample_index1, 0);
            assert!(near(result.interpolation_alpha, 0.0) || near(result.interpolation_alpha, 1.0));
        }
    }

    #[test]
    fn interpolation_utils_with_sample_rate() {
        check_with_sample_rate(
            Clamp,
            &[
                (31, 30.0, 0.0, NONE, 0, 1, 0.0),
                (31, 30.0, 1.0 / 30.0, NONE, 1, 2, 0.0),
                (31, 30.0, 2.5 / 30.0, NONE, 2, 3, 0.5),
                (31, 30.0, 1.0, NONE, 30, 30, 0.0),
                (31, 30.0, 2.5 / 30.0, Floor, 2, 3, 0.0),
                (31, 30.0, 2.5 / 30.0, Ceil, 2, 3, 1.0),
                (31, 30.0, 2.4 / 30.0, Nearest, 2, 3, 0.0),
                (31, 30.0, 2.6 / 30.0, Nearest, 2, 3, 1.0),
            ],
        );
        check_with_sample_rate(
            Wrap,
            &[
                (30, 30.0, 0.0, NONE, 0, 1, 0.0),
                (30, 30.0, 1.0 / 30.0, NONE, 1, 2, 0.0),
                (30, 30.0, 2.5 / 30.0, NONE, 2, 3, 0.5),
                (30, 30.0, 1.0, NONE, 0, 0, 0.0),
                (30, 30.0, 2.5 / 30.0, Floor, 2, 3, 0.0),
                (30, 30.0, 2.5 / 30.0, Ceil, 2, 3, 1.0),
                (30, 30.0, 2.4 / 30.0, Nearest, 2, 3, 0.0),
                (30, 30.0, 2.6 / 30.0, Nearest, 2, 3, 1.0),
            ],
        );
    }

    #[test]
    fn interpolation_utils_alpha() {
        // (sample_index, key0, key1, rounding, expected) for each looping policy
        let shared: &[(f32, u32, u32, SampleRoundingPolicy, f32)] = &[
            (0.0, 1, 1, NONE, 0.0),
            (1.5, 1, 2, NONE, 0.5),
            (1.5, 0, 2, NONE, 0.75),
            (1.5, 0, 3, NONE, 0.5),
            (1.5, 1, 4, NONE, 0.16666667),
            (0.0, 1, 1, Floor, 0.0),
            (1.5, 1, 2, Floor, 0.0),
            (1.5, 0, 2, Floor, 0.0),
            (1.5, 0, 3, Floor, 0.0),
            (1.5, 1, 4, Floor, 0.0),
            (0.0, 1, 1, Ceil, 1.0),
            (1.5, 1, 2, Ceil, 1.0),
            (1.5, 0, 2, Ceil, 1.0),
            (1.5, 0, 3, Ceil, 1.0),
            (1.5, 1, 4, Ceil, 1.0),
            (0.0, 1, 1, Nearest, 0.0),
            (1.5, 1, 2, Nearest, 1.0),
            (1.5, 0, 2, Nearest, 1.0),
            (1.5, 0, 3, Nearest, 1.0),
            (1.5, 1, 4, Nearest, 0.0),
        ];
        for looping_policy in [Clamp, Wrap] {
            for &(sample_index, key0, key1, rounding, expected) in shared {
                let alpha = find_linear_interpolation_alpha(
                    sample_index,
                    key0,
                    key1,
                    rounding,
                    looping_policy,
                );
                assert!(
                    near(alpha, expected),
                    "{sample_index} {key0} {key1} {rounding:?} {looping_policy:?}: {alpha}"
                );
            }
        }

        // Wrapping from the last sample to the first sample
        let wrap_only: &[(f32, u32, u32, SampleRoundingPolicy, f32)] = &[
            (2.5, 2, 0, NONE, 0.5),
            (2.5, 2, 0, Floor, 0.0),
            (2.5, 2, 0, Ceil, 1.0),
            (2.5, 2, 0, Nearest, 1.0),
        ];
        for &(sample_index, key0, key1, rounding, expected) in wrap_only {
            let alpha = find_linear_interpolation_alpha(sample_index, key0, key1, rounding, Wrap);
            assert!(
                near(alpha, expected),
                "{sample_index} {key0} {key1} {rounding:?}: {alpha}"
            );
        }
    }

    #[test]
    fn interpolation_utils_rounding() {
        assert!(near(apply_rounding_policy(0.2, NONE), 0.2));
        assert_eq!(apply_rounding_policy(0.2, Floor), 0.0);
        assert_eq!(apply_rounding_policy(0.2, Ceil), 1.0);
        assert_eq!(apply_rounding_policy(0.2, Nearest), 0.0);
        assert!(near(apply_rounding_policy(0.2, PerTrack), 0.2));

        assert!(near(apply_rounding_policy(0.8, NONE), 0.8));
        assert_eq!(apply_rounding_policy(0.8, Floor), 0.0);
        assert_eq!(apply_rounding_policy(0.8, Ceil), 1.0);
        assert_eq!(apply_rounding_policy(0.8, Nearest), 1.0);
        assert!(near(apply_rounding_policy(0.8, PerTrack), 0.8));
    }

    /// Port of "`find_constant_interpolation_alpha` large sample indices"
    /// (`tests/sources/compression/test_extended_samples.cpp`): at 2^22 and 2^23, the next integer
    /// is within 1-2 ULPs, yet alpha is 0.0 (exact integer).
    #[test]
    fn find_constant_interpolation_alpha_large_sample_indices() {
        for sample_index in [4_194_304_u32, 8_388_608] {
            let alpha = find_constant_interpolation_alpha(
                sample_index as f32,
                1.0,
                sample_index,
                0.0,
                SampleRoundingPolicy::None,
            );
            assert!(alpha.abs() <= 0.0, "sample {sample_index}: alpha {alpha}");
        }
    }
}
