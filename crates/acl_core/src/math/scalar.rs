// Rust translation of Realtime Math (RTM) and the Animation Compression Library (ACL).
// Copyright (c) 2018 Nicholas Frechette & Realtime Math contributors
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Scalar float functions that `core` does not offer on stable Rust.
//!
//! With the `std` feature these call the `std` methods. Without it they use the SSE instructions on
//! x86-64 with SSE4.1, which give the same results: square root and rounding to an integer are
//! exactly rounded. Other targets use the `libm` crate.

/// Square root of an `f32`.
#[inline]
pub fn sqrt(value: f32) -> f32 {
    imp::sqrt(value)
}

/// Square root of an `f64`.
#[inline]
pub fn sqrt_f64(value: f64) -> f64 {
    imp::sqrt_f64(value)
}

/// The largest integer less than or equal to `value`.
/// `floor(1.8) = 1.0` and `floor(-1.8) = -2.0`. The sign of the input is kept:
/// `floor(-0.0) = -0.0`.
#[inline]
pub fn floor(value: f32) -> f32 {
    imp::floor(value)
}

/// The smallest integer greater than or equal to `value`.
/// `ceil(1.8) = 2.0` and `ceil(-1.8) = -1.0`. The sign of the input is kept: `ceil(-0.5) = -0.0`.
#[inline]
pub fn ceil(value: f32) -> f32 {
    imp::ceil(value)
}

/// The integer part of `value`, rounded toward zero.
#[inline]
pub fn trunc(value: f32) -> f32 {
    imp::trunc(value)
}

/// `a * b + c` with one rounding (`fmaf`). Only the NEON algorithms use it: RTM fuses
/// `scalar_mul_add` with `std::fma` on NEON, and vector multiply-adds with `vfmaq_f32` on ARM64.
#[cfg(acl_neon)]
#[cfg_attr(
    feature = "std",
    expect(
        clippy::missing_const_for_fn,
        reason = "not const without `std`, where it calls `libm::fmaf`"
    )
)]
#[inline]
pub fn fused_mul_add(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(feature = "std"))]
    {
        libm::fmaf(a, b, c)
    }
}

/// `a * b + c` with one rounding (`fma`), as [`fused_mul_add`].
#[cfg(acl_neon)]
#[cfg_attr(
    feature = "std",
    expect(
        clippy::missing_const_for_fn,
        reason = "not const without `std`, where it calls `libm::fma`"
    )
)]
#[inline]
pub fn fused_mul_add_f64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(feature = "std"))]
    {
        libm::fma(a, b, c)
    }
}

/// `rtm::scalar_mul_add(s0, s1, s2)`: `s0 * s1 + s2`, fused on NEON (`std::fma`).
#[inline]
pub fn mul_add(s0: f32, s1: f32, s2: f32) -> f32 {
    #[cfg(acl_neon)]
    {
        fused_mul_add(s0, s1, s2)
    }
    #[cfg(not(acl_neon))]
    {
        s0 * s1 + s2
    }
}

/// `rtm::scalar_neg_mul_sub(s0, s1, s2)`: `s2 - s0 * s1`. RTM writes it as one expression, which
/// clang fuses (`acl_fp_contract`).
/// This is mathematically equivalent to: `-((s0 * s1) - s2)`.
#[inline]
pub fn neg_mul_sub(s0: f32, s1: f32, s2: f32) -> f32 {
    #[cfg(acl_fp_contract)]
    {
        fused_mul_add(-s0, s1, s2)
    }
    #[cfg(not(acl_fp_contract))]
    {
        s2 - s0 * s1
    }
}

/// `rtm::scalar_lerp(start, end, alpha)`: `end * alpha + (start - start * alpha)`.
///
/// The formula used is: `((1.0 - alpha) * start) + (alpha * end)`. Interpolation is stable and will
/// return `start` when `alpha` is 0.0 and `end` when it is 1.0. This is the same instruction count
/// when FMA is present but it might be slightly slower due to the extra multiplication compared to:
/// `start + (alpha * (end - start))`.
#[inline]
pub fn lerp(start: f32, end: f32, alpha: f32) -> f32 {
    mul_add(end, alpha, neg_mul_sub(start, alpha, start))
}

/// One lane of `rtm::vector_mul_add(v0, v1, v2)`: `v0 * v1 + v2`, fused on ARM64 (`vfmaq_f32`).
#[inline]
pub fn vector_lane_mul_add(v0: f32, v1: f32, v2: f32) -> f32 {
    #[cfg(acl_fused_mul_add)]
    {
        fused_mul_add(v0, v1, v2)
    }
    #[cfg(not(acl_fused_mul_add))]
    {
        v0 * v1 + v2
    }
}

/// Rounds to the nearest integer, halfway cases away from zero, as `f32::round` does.
/// `round(1.5) = 2.0`, `round(1.2) = 1.0`, `round(-1.5) = -2.0`, `round(-1.2) = -1.0`.
///
/// We do not add a bias of 0.5 and truncate because the addition rounds: 0.49999997 + 0.5 is 1.0
/// and 8388609.0 + 0.5 is 8388610.0. Instead, we truncate and look at the fractional part, both are
/// exact. NaN, infinities, and values without a fractional part (2^23 and above) are unchanged.
#[inline]
pub fn round(value: f32) -> f32 {
    let sign = value.to_bits() & 0x8000_0000;
    // The fractional part is exact. With an infinity, it is NaN and the comparison is false.
    // The bias is 1.0 with the sign of the input if the fractional part is a half or more,
    // otherwise it is 0.0.
    let integer_part = trunc(value);
    let bias = if (value - integer_part).abs() >= 0.5 {
        f32::from_bits(sign | 1.0_f32.to_bits())
    } else {
        0.0
    };
    // Keep the sign of the input when the result is zero: round(-0.0) = -0.0 and round(-0.3) = -0.0
    f32::from_bits((integer_part + bias).to_bits() | sign)
}

#[cfg(feature = "std")]
#[expect(
    clippy::missing_const_for_fn,
    reason = "the same functions are not const without `std`"
)]
mod imp {
    pub fn sqrt(value: f32) -> f32 {
        value.sqrt()
    }
    pub fn sqrt_f64(value: f64) -> f64 {
        value.sqrt()
    }
    pub fn floor(value: f32) -> f32 {
        value.floor()
    }
    pub fn ceil(value: f32) -> f32 {
        value.ceil()
    }
    pub fn trunc(value: f32) -> f32 {
        value.trunc()
    }
}

#[cfg(all(not(feature = "std"), acl_x86, target_feature = "sse4.1"))]
mod imp {
    use crate::math::arch::{
        _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEG_INF, _MM_FROUND_TO_POS_INF, _MM_FROUND_TO_ZERO,
        _mm_cvtsd_f64, _mm_cvtss_f32, _mm_round_ss, _mm_set_sd, _mm_set_ss, _mm_sqrt_sd,
        _mm_sqrt_ss,
    };

    // SAFETY (every block below): this module is compiled only when SSE4.1 is enabled.

    pub fn sqrt(value: f32) -> f32 {
        unsafe { _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(value))) }
    }
    pub fn sqrt_f64(value: f64) -> f64 {
        unsafe {
            let value = _mm_set_sd(value);
            _mm_cvtsd_f64(_mm_sqrt_sd(value, value))
        }
    }
    pub fn floor(value: f32) -> f32 {
        round::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(value)
    }
    pub fn ceil(value: f32) -> f32 {
        round::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(value)
    }
    pub fn trunc(value: f32) -> f32 {
        round::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(value)
    }
    #[inline]
    fn round<const MODE: i32>(value: f32) -> f32 {
        unsafe {
            let value = _mm_set_ss(value);
            _mm_cvtss_f32(_mm_round_ss::<MODE>(value, value))
        }
    }
}

#[cfg(all(not(feature = "std"), not(all(acl_x86, target_feature = "sse4.1"))))]
mod imp {
    pub use libm::{
        ceilf as ceil, floorf as floor, sqrt as sqrt_f64, sqrtf as sqrt, truncf as trunc,
    };
}

#[cfg(test)]
mod tests {
    use super::{ceil, floor, round, sqrt, sqrt_f64, trunc};

    #[test]
    fn matches_the_usual_results() {
        assert_eq!(sqrt(2.25).to_bits(), 1.5_f32.to_bits(), "sqrt");
        assert_eq!(sqrt_f64(6.25).to_bits(), 2.5_f64.to_bits(), "sqrt_f64");
        assert!(sqrt(-1.0).is_nan(), "sqrt of a negative");
        assert_eq!(floor(-1.5).to_bits(), (-2.0_f32).to_bits(), "floor");
        assert_eq!(floor(-0.0).to_bits(), (-0.0_f32).to_bits(), "floor of -0");
        assert_eq!(
            ceil(-0.5).to_bits(),
            (-0.0_f32).to_bits(),
            "ceil keeps the sign"
        );
        assert_eq!(ceil(1.25).to_bits(), 2.0_f32.to_bits(), "ceil");
        assert_eq!(trunc(-1.75).to_bits(), (-1.0_f32).to_bits(), "trunc");
        assert!(floor(f32::NAN).is_nan(), "floor of NaN");
        for v in [
            -2.5_f32,
            -0.5,
            -0.4,
            0.0,
            0.49,
            0.5,
            1.5,
            2.5,
            1e9,
            f32::INFINITY,
        ] {
            assert_eq!(round(v).to_bits(), v.round().to_bits(), "round {v}");
        }
    }
}
