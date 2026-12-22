// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `acl/core/time_utils.h`.

use crate::math::scalar;

/// Returns the number of samples for a duration and a sample rate.
pub fn calculate_num_samples(duration: f32, sample_rate: f32) -> u32 {
    if duration == 0.0 {
        return 0; // No duration whatsoever, we have no samples
    }
    if duration == f32::INFINITY {
        return 1; // An infinite duration, we have a single sample (static pose)
    }
    scalar::floor((duration * sample_rate) + 0.5) as u32 + 1
}

/// Returns the duration for a number of samples and a sample rate.
/// A single sample has an infinite duration (a static pose).
pub fn calculate_duration(num_samples: u32, sample_rate: f32) -> f32 {
    if num_samples == 0 {
        return 0.0; // No samples means we have no duration
    }
    if num_samples == 1 {
        return f32::INFINITY; // A single sample means we have an indefinite duration (static pose)
    }
    (num_samples - 1) as f32 / sample_rate
}

/// Returns the duration for a number of samples and a sample rate.
/// A single sample has a duration of zero.
pub fn calculate_finite_duration(num_samples: u32, sample_rate: f32) -> f32 {
    if num_samples <= 1 {
        return 0.0;
    }
    (num_samples - 1) as f32 / sample_rate
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f32, b: f32, threshold: f32) -> bool {
        (a - b).abs() < threshold
    }

    // Port of tests/sources/core/test_time_utils.cpp
    #[test]
    fn misc_utils() {
        assert_eq!(calculate_num_samples(0.0, 30.0), 0);
        assert_eq!(calculate_num_samples(1.0, 30.0), 31);
        assert_eq!(calculate_num_samples(1.0, 24.0), 25);
        assert_eq!(calculate_num_samples(1.0 / 30.0, 30.0), 2);
        assert_eq!(calculate_num_samples(f32::INFINITY, 30.0), 1);

        assert_eq!(calculate_duration(0, 30.0), 0.0);
        assert_eq!(calculate_duration(1, 30.0), f32::INFINITY);
        assert_eq!(calculate_duration(1, 8.0), f32::INFINITY);
        assert!(near(calculate_duration(31, 30.0), 1.0, 1.0e-8));
        assert!(near(calculate_duration(9, 8.0), 1.0, 1.0e-8));

        assert_eq!(calculate_finite_duration(0, 30.0), 0.0);
        assert_eq!(calculate_finite_duration(1, 30.0), 0.0);
        assert_eq!(calculate_finite_duration(1, 8.0), 0.0);
        assert!(near(calculate_finite_duration(31, 30.0), 1.0, 1.0e-8));
        assert!(near(calculate_finite_duration(9, 8.0), 1.0, 1.0e-8));
    }
}
