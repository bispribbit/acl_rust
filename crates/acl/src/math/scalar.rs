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
#[inline]
pub fn floor(value: f32) -> f32 {
    imp::floor(value)
}

/// The smallest integer greater than or equal to `value`.
#[inline]
pub fn ceil(value: f32) -> f32 {
    imp::ceil(value)
}

/// The integer part of `value`, rounded toward zero.
#[inline]
pub fn trunc(value: f32) -> f32 {
    imp::trunc(value)
}

/// Rounds to the nearest integer, halfway cases away from zero, as `f32::round` does.
#[inline]
pub fn round(value: f32) -> f32 {
    let sign = value.to_bits() & 0x8000_0000;
    let integer_part = trunc(value);
    let bias = if (value - integer_part).abs() >= 0.5 {
        f32::from_bits(sign | 1.0_f32.to_bits())
    } else {
        0.0
    };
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

#[cfg(all(
    not(feature = "std"),
    target_arch = "x86_64",
    target_feature = "sse4.1"
))]
mod imp {
    use core::arch::x86_64::{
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

#[cfg(all(
    not(feature = "std"),
    not(all(target_arch = "x86_64", target_feature = "sse4.1"))
))]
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
