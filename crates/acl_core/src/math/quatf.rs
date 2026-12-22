// Rust translation of Realtime Math (RTM) and the Animation Compression Library (ACL).
// Copyright (c) 2018 Nicholas Frechette & Realtime Math contributors
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The parts of RTM `quatf` and ACL `acl/math/quatf.h` that decompression uses.
//!
//! As in [`super::vector4f`], the float operations are in the same order as the C++ SSE code.
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]

#[cfg(acl_simd = "sse")]
use crate::math::arch::{
    __m128, _mm_add_ps, _mm_and_ps, _mm_div_ps, _mm_mul_ps, _mm_set_ps1, _mm_shuffle_ps,
    _mm_sqrt_ss, _mm_sub_ps, _mm_xor_ps,
};
#[cfg(acl_x86)]
use crate::math::arch::{
    _mm_and_si128, _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_cvtsi32_si128, _mm_set1_epi32,
    _mm_setzero_si128, _mm_unpacklo_epi8, _mm_unpacklo_epi16,
};
use crate::math::scalar;
use core::ops::{Div as _, Mul as _};

use super::vector4f::{Mask4f, Vector4f};

/// A quaternion `[x, y, z, w]` (`rtm::quatf`). It has the same layout as [`Vector4f`].
///
/// A quaternion is a 4D complex number. It accurately represents a 3D rotation with no gimbal lock
/// as long as it is kept normalized.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct Quatf(pub Vector4f);

impl Quatf {
    #[inline(always)]
    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self(Vector4f::new(x, y, z, w))
    }

    /// Returns the identity rotation.
    #[inline(always)]
    pub fn identity() -> Self {
        Self::new(0.0, 0.0, 0.0, 1.0)
    }

    /// Casts a vector to a quaternion.
    #[inline(always)]
    pub const fn from_vector(v: Vector4f) -> Self {
        Self(v)
    }

    /// Casts a quaternion to a vector.
    #[inline(always)]
    pub const fn to_vector(self) -> Vector4f {
        self.0
    }

    #[inline(always)]
    pub fn to_array(self) -> [f32; 4] {
        self.0.to_array()
    }

    /// `quat_set_w`: sets the w component and returns the new value.
    #[inline(always)]
    #[must_use]
    pub fn with_w(self, w: f32) -> Self {
        let [x, y, z, _] = self.to_array();
        Self::new(x, y, z, w)
    }

    /// `quat_conjugate`: `[-x, -y, -z, w]`. It is the inverse of a normalized rotation.
    #[inline(always)]
    #[must_use]
    pub fn conjugate(self) -> Self {
        Self(self.0.xor(Vector4f::new(-0.0, -0.0, -0.0, 0.0)))
    }

    /// `rtm::quat_normalize`: `input / sqrt(dot(input, input))` with SSE and WASM, and
    /// `input * (1.0 / sqrt(dot(input, input)))` otherwise, with the `vector_dot` of NEON and the
    /// `quat_dot` of the scalar code.
    ///
    /// Note that if the input quaternion is invalid (pure zero or with NaN/Inf), the result is
    /// undefined.
    #[inline(always)]
    #[must_use]
    pub fn normalize(self) -> Self {
        #[cfg(acl_neon)]
        {
            // Use sqrt/div/mul to normalize because the sqrt/div are faster than rsqrt
            let inv_len = 1.0 / scalar::sqrt(self.0.dot(self.0));
            Self(self.0.mul_scalar(inv_len))
        }
        #[cfg(acl_simd = "sse")]
        {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe {
                let input = self.0.0;
                let len = horizontal_length(input);
                // Divide the rotation by its length in order to normalize it.
                // A vector division costs the same as a scalar division, and one division is more
                // accurate than a division followed by a multiplication.
                Self(Vector4f(_mm_div_ps(input, len)))
            }
        }
        #[cfg(acl_simd = "wasm")]
        {
            // Divide by the length to normalize, as with SSE2
            let len = scalar::sqrt(self.0.dot(self.0));
            Self(self.0.div(Vector4f::splat(len)))
        }
        #[cfg(acl_simd = "scalar")]
        {
            // Reciprocal is more accurate to normalize with
            let inv_len = 1.0 / scalar::sqrt(self.0.dot(self.0));
            Self(self.0.mul_scalar(inv_len))
        }
    }

    /// `rtm::quat_lerp`: lerp on the shortest path, then normalize.
    ///
    /// Returns the linear interpolation between start and end for a given alpha value. The formula
    /// used is: `((1.0 - alpha) * start) + (alpha * end)`.
    ///
    /// Interpolation is stable and will return `start` when `alpha` is 0.0 and `end` when it is
    /// 1.0. This is the same instruction count when FMA is present but it might be slightly slower
    /// due to the extra multiplication compared to: `start + (alpha * (end - start))`.
    ///
    /// Note that if `start` and `end` are on the opposite ends of the hypersphere, `end` is negated
    /// before we interpolate. As such, when `alpha` is 1.0, either `end` or its negated equivalent
    /// is returned. Furthermore, if `start` and `end` aren't exactly normalized, the result might
    /// not match exactly when `alpha` is 0.0 or 1.0 because we normalize the resulting quaternion.
    #[inline(always)]
    pub fn lerp(start: Self, end: Self, alpha: f32) -> Self {
        let interpolated = lerp_no_normalization(start, end, alpha);
        #[cfg(acl_simd = "sse")]
        {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe {
                // Now we need to normalize the resulting rotation, as in `normalize`
                let len = horizontal_length(interpolated.0.0);
                Self(Vector4f(_mm_div_ps(interpolated.0.0, len)))
            }
        }
        #[cfg(not(acl_simd = "sse"))]
        {
            interpolated.normalize()
        }
    }
}

/// `sqrt(x*x + y*y + z*z + w*w)` in all lanes, with the RTM SSE2 order of additions:
/// `(x2 + z2) + (y2 + w2)`.
#[cfg(acl_simd = "sse")]
#[inline(always)]
unsafe fn horizontal_length(input: __m128) -> __m128 {
    // SAFETY: SSE2 is part of the x86_64 baseline.
    unsafe {
        // We first calculate the dot product to get the length squared: dot(input, input)
        let x2_y2_z2_w2 = _mm_mul_ps(input, input);
        let z2_w2_0_0 = _mm_shuffle_ps::<0b00_00_11_10>(x2_y2_z2_w2, x2_y2_z2_w2);
        let x2z2_y2w2_0_0 = _mm_add_ps(x2_y2_z2_w2, z2_w2_0_0);
        let y2w2_0_0_0 = _mm_shuffle_ps::<0b00_00_00_01>(x2z2_y2w2_0_0, x2z2_y2w2_0_0);
        let dot = _mm_add_ps(x2z2_y2w2_0_0, y2w2_0_0_0);
        // Keep the dot product result as a scalar within the first lane, it is faster to calculate
        // the square root of a single lane VS all 4 lanes.
        // We do not use the reciprocal square root estimate because its precision changes between
        // CPU vendors.
        let len_s = _mm_sqrt_ss(dot);
        // Broadcast the vector length to all 4 lanes in order to divide the vector with it
        _mm_shuffle_ps::<0>(len_s, len_s)
    }
}

/// `acl::quat_lerp_no_normalization`: lerp on the shortest path, without normalization.
///
/// With SSE4.1 the dot product comes from `_mm_dp_ps`, as in the C++ code; only its sign is used.
///
/// The function negates `end` if necessary to interpolate along the shortest path. Due to the
/// interpolation, the result might not be anywhere near normalized! Make sure to normalize
/// afterwards before using.
#[inline(always)]
pub fn lerp_no_normalization(start: Quatf, end: Quatf, alpha: f32) -> Quatf {
    #[cfg(acl_simd = "sse")]
    {
        // SAFETY: SSE2 is part of the x86_64 baseline; `_mm_dp_ps` needs the `sse4.1` target
        // feature that the cfg checks.
        unsafe {
            let start = start.0.0;
            let end = end.0.0;
            // Calculate the vector4 dot product: dot(start, end)
            // The dpps instruction isn't as accurate but we don't care here, we only need the sign
            // of the dot product. If both rotations are on opposite ends of the hypersphere, the
            // result will be very negative. If we are on the edge, the rotations are nearly
            // opposite but not quite which means that the linear interpolation here will have
            // terrible accuracy to begin with. It is designed for interpolating rotations that are
            // reasonably close together. The bias check is mainly necessary because the W component
            // is often kept positive which flips the sign.
            // Using the dpps instruction reduces the number of registers that we need and helps the
            // function get inlined.
            #[cfg(target_feature = "sse4.1")]
            let dot = crate::math::arch::_mm_dp_ps::<0xFF>(start, end);
            #[cfg(not(target_feature = "sse4.1"))]
            let dot = {
                let x2_y2_z2_w2 = _mm_mul_ps(start, end);
                let z2_w2_0_0 = _mm_shuffle_ps::<0b00_00_11_10>(x2_y2_z2_w2, x2_y2_z2_w2);
                let x2z2_y2w2_0_0 = _mm_add_ps(x2_y2_z2_w2, z2_w2_0_0);
                let y2w2_0_0_0 = _mm_shuffle_ps::<0b00_00_00_01>(x2z2_y2w2_0_0, x2z2_y2w2_0_0);
                let x2y2z2w2_0_0_0 = _mm_add_ps(x2z2_y2w2_0_0, y2w2_0_0_0);
                // Shuffle the dot product to all SIMD lanes, there is no `_mm_and_ss` and loading
                // the constant from memory with the `and` instruction is faster, it uses fewer
                // registers and fewer instructions
                _mm_shuffle_ps::<0>(x2y2z2w2_0_0_0, x2y2z2w2_0_0_0)
            };
            // Calculate the bias, if the dot product is positive or zero, there is no bias but if
            // it is negative, we want to flip the `end` rotation XYZW components
            let bias = _mm_and_ps(dot, _mm_set_ps1(-0.0));
            // Lerp the rotation after applying the bias
            // ((1.0 - alpha) * start) + (alpha * (end ^ bias))
            // == (start - alpha * start) + (alpha * (end ^ bias))
            let alpha = _mm_set_ps1(alpha);
            let interpolated = _mm_add_ps(
                _mm_sub_ps(start, _mm_mul_ps(alpha, start)),
                _mm_mul_ps(alpha, _mm_xor_ps(end, bias)),
            );
            Quatf(Vector4f(interpolated))
        }
    }
    // 32-bit ARM: the sign of the dot product flips `end`, then `vmlaq_n_f32(vmlsq_n_f32(..))`.
    // On ARM-v7-A, the AND/XOR trick is faster than the cmp/fsel.
    #[cfg(acl_simd = "neon")]
    {
        let s = start.0;
        let bias = Vector4f::splat(s.dot(end.0)).and(Vector4f::splat(-0.0));
        Quatf(
            end.0
                .xor(bias)
                .mul_add_scalar(alpha, s.neg_mul_sub_scalar(alpha, s)),
        )
    }
    // WASM: the SSE2 code, the sign of the dot product flips `end`.
    #[cfg(acl_simd = "wasm")]
    {
        let s = start.0;
        let bias = Vector4f::splat(s.dot(end.0)).and(Vector4f::splat(-0.0));
        let alpha = Vector4f::splat(alpha);
        Quatf((s - alpha * s) + alpha * end.0.xor(bias))
    }
    // ARM64 and the scalar code: `vector_dot`, a bias of 1 or -1 and multiply-adds.
    // To ensure we take the shortest path, we apply a bias if the dot product is negative.
    // On ARM64 with NEON, we load 1.0 once and use it twice which is faster than using a AND/XOR
    // with the bias (same number of instructions).
    #[cfg(any(acl_simd = "neon64", acl_simd = "scalar"))]
    {
        let s = start.0;
        let e = end.0;
        let dot = s.dot(e);
        let bias = if dot >= 0.0 { 1.0 } else { -1.0 };
        // ((1.0 - alpha) * start) + (alpha * (end * bias))
        // == (start - alpha * start) + (alpha * (end * bias))
        Quatf(
            e.mul_scalar(bias)
                .mul_add_scalar(alpha, s.neg_mul_sub_scalar(alpha, s)),
        )
    }
}

// The following functions come in packed and scalar form and are specifically crafted to ensure
// determinism between compression and decompression. The packed functions have a numbered suffix
// dictating how many elements are processed while scalar functions have the `stable` suffix.

/// `acl_impl::quat_from_positive_w_x4`: `w = sqrt(|1 - x*x - y*y - z*z|)` for 4 rotations.
///
/// About 31 cycles with AVX on Skylake (measured with the C++ code).
#[inline(always)]
pub fn quat_from_positive_w_x4(xxxx: Vector4f, yyyy: Vector4f, zzzz: Vector4f) -> Vector4f {
    // 1.0 - (x * x)
    let result = xxxx.neg_mul_sub(xxxx, Vector4f::splat(1.0));
    // result - (y * y)
    let result = yyyy.neg_mul_sub(yyyy, result);
    // result - (z * z)
    let wwww_squared = zzzz.neg_mul_sub(zzzz, result);
    // `w_squared` can be negative either due to rounding or due to quantization imprecision, we
    // take the absolute value to ensure the resulting quaternion is always normalized with a
    // positive W component
    wwww_squared.abs().sqrt()
}

/// `acl_impl::quat_lerp_no_normalization_x4`: as [`lerp_no_normalization`], for 4 rotations.
///
/// About 28 cycles with AVX on Skylake (measured with the C++ code).
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the C++ signature, 4 lanes of 4 components"
)]
pub fn quat_lerp_no_normalization_x4(
    xxxx0: Vector4f,
    yyyy0: Vector4f,
    zzzz0: Vector4f,
    wwww0: Vector4f,
    xxxx1: Vector4f,
    yyyy1: Vector4f,
    zzzz1: Vector4f,
    wwww1: Vector4f,
    alpha: Vector4f,
) -> [Vector4f; 4] {
    // Calculate the vector4 dot product: dot(start, end)
    let dot4 = wwww0.mul_add(
        wwww1,
        zzzz0.mul_add(zzzz1, yyyy0.mul_add(yyyy1, xxxx0.mul(xxxx1))),
    );
    // Calculate the bias, if the dot product is positive or zero, there is no bias but if it is
    // negative, we want to flip the `end` rotation XYZW components
    let bias = dot4.and(Vector4f::splat(-0.0));
    // Apply our bias to the `end`
    let xxxx1 = xxxx1.xor(bias);
    let yyyy1 = yyyy1.xor(bias);
    let zzzz1 = zzzz1.xor(bias);
    let wwww1 = wwww1.xor(bias);
    // Lerp the rotation after applying the bias
    // ((1.0 - alpha) * start) + (alpha * (end ^ bias))
    // == (start - alpha * start) + (alpha * (end ^ bias))
    [
        xxxx1.mul_add(alpha, xxxx0.neg_mul_sub(alpha, xxxx0)),
        yyyy1.mul_add(alpha, yyyy0.neg_mul_sub(alpha, yyyy0)),
        zzzz1.mul_add(alpha, zzzz0.neg_mul_sub(alpha, zzzz0)),
        wwww1.mul_add(alpha, wwww0.neg_mul_sub(alpha, wwww0)),
    ]
}

/// `acl_impl::quat_normalize_x4`: as [`quat_normalize_stable`], for 4 rotations.
///
/// About 9 cycles with AVX on Skylake (measured with the C++ code).
#[inline(always)]
pub fn quat_normalize_x4(
    xxxx: &mut Vector4f,
    yyyy: &mut Vector4f,
    zzzz: &mut Vector4f,
    wwww: &mut Vector4f,
) {
    let dot4 = wwww.mul_add(
        *wwww,
        zzzz.mul_add(*zzzz, yyyy.mul_add(*yyyy, xxxx.mul(*xxxx))),
    );
    let len4 = dot4.sqrt();
    let inv_len4 = Vector4f::splat(1.0).div(len4);
    *xxxx = xxxx.mul(inv_len4);
    *yyyy = yyyy.mul(inv_len4);
    *zzzz = zzzz.mul(inv_len4);
    *wwww = wwww.mul(inv_len4);
}

/// `acl_impl::vector_dot_stable`: `((x0*x1 + y0*y1) + z0*z1) + w0*w1`, left to right.
#[inline(always)]
pub fn vector_dot_stable(input0: Vector4f, input1: Vector4f) -> f32 {
    // SIMD NEON uses fused multiply-accumulate, we need to make sure to use it with the scalar
    // version as well: `w0 * w1 + (z0 * z1 + (y0 * y1 + x0 * x1))` with `scalar_mul_add`, fused.
    #[cfg(acl_neon)]
    {
        let [x0, y0, z0, w0] = input0.to_array();
        let [x1, y1, z1, w1] = input1.to_array();
        scalar::mul_add(
            w0,
            w1,
            scalar::mul_add(z0, z1, scalar::mul_add(y0, y1, x0 * x1)),
        )
    }
    #[cfg(not(acl_neon))]
    {
        let [x, y, z, w] = input0.mul(input1).to_array();
        ((x + y) + z) + w
    }
}

/// `acl_impl::quat_from_positive_w_stable`: the scalar form of [`quat_from_positive_w_x4`].
/// The w component of `input` is ignored.
#[inline(always)]
pub fn quat_from_positive_w_stable(input: Vector4f) -> Quatf {
    let [x, y, z, _] = input.to_array();
    // 1.0 - (x * x)
    let result = scalar::neg_mul_sub(x, x, 1.0);
    // result - (y * y)
    let result = scalar::neg_mul_sub(y, y, result);
    // result - (z * z)
    let w_squared = scalar::neg_mul_sub(z, z, result);
    // `w_squared` can be negative either due to rounding or due to quantization imprecision, we
    // take the absolute value to ensure the resulting quaternion is always normalized with a
    // positive W component
    let w = scalar::sqrt(w_squared.abs());
    Quatf::new(x, y, z, w)
}

/// `acl_impl::quat_normalize_stable`: the scalar form of [`quat_normalize_x4`].
#[inline(always)]
pub fn quat_normalize_stable(input: Quatf) -> Quatf {
    let input_v = input.0;
    let dot = vector_dot_stable(input_v, input_v);
    let inv_len = 1.0 / scalar::sqrt(dot);
    Quatf(input_v.mul_scalar(inv_len))
}

/// `acl_impl::quat_lerp_stable`: lerp on the shortest path, then normalize. The scalar form of
/// [`quat_lerp_no_normalization_x4`] and [`quat_normalize_x4`].
#[inline(always)]
pub fn quat_lerp_stable(start: Quatf, end: Quatf, alpha: f32) -> Quatf {
    let start_v = start.0;
    let end_v = end.0;
    let dot = vector_dot_stable(start_v, end_v);
    let bias = if dot >= 0.0 { 1.0 } else { -1.0 };
    // ((1.0 - alpha) * start) + (alpha * (end * bias))
    // == (start - alpha * start) + (alpha * (end * bias))
    let interpolated = end_v
        .mul_scalar(bias)
        .mul_add_scalar(alpha, start_v.neg_mul_sub_scalar(alpha, start_v));
    quat_normalize_stable(Quatf(interpolated))
}

// The rotation formats that drop one component (`QuatfDropLargestFull` and
// `QuatfDropLargestVariable`).
// A packed rotation holds the three kept components in `[x, y, z]`, in their order, and the dropped
// component in w: (kept0, kept1, kept2, dropped). The dropped component is positive or zero.
// The compressed data stores the index of the dropped component on 2 bits: `[w, x, y, z]` is `[0,
// 1, 2, 3]`. W has the value 0: a rotation that drops W has the same bits as with a format that
// always drops W.
// The functions below use the index in [x, y, z, w] = [0, 1, 2, 3].

/// Bit that `quatf_drop_largest_*` sets in the x and y components to store the dropped component.
///
/// It is the bit of an `f32` that holds the index of the dropped component in a full precision
/// sample. Each component is in `[-1.0, 1.0]`, thus its exponent is 127 or less and this bit is
/// always 0. x holds the low bit of the index and y holds the high bit.
pub const DROPPED_COMPONENT_FLOAT_BIT: u32 = 0x4000_0000;

/// `acl_impl::encode_dropped_component`: returns the 2 bits that the compressed data stores for the
/// index of a dropped component.
#[inline(always)]
pub const fn encode_dropped_component(component: u32) -> u32 {
    (component + 1) & 3
}

/// `acl_impl::decode_dropped_component`: returns the index of a dropped component from the 2 bits
/// that the compressed data stores.
#[inline(always)]
pub const fn decode_dropped_component(encoded_component: u32) -> u32 {
    (encoded_component + 3) & 3
}

/// `acl_impl::quat_get_largest_component`: returns the index of the component with the largest
/// absolute value, W wins a tie.
pub fn quat_get_largest_component(rotation: Quatf) -> u32 {
    let components = rotation.to_array();
    // Keep the largest value in a variable: an array read with a variable index forces the array to
    // the stack
    let mut largest_component = 3;
    let mut largest_value = components[3].abs();
    for (component, value) in components.iter().take(3).enumerate() {
        if value.abs() > largest_value {
            largest_component = component as u32;
            largest_value = value.abs();
        }
    }
    largest_component
}

/// `acl_impl::quat_drop_component`: moves the dropped component to w and makes it positive.
///
/// Returns (kept0, kept1, kept2, dropped) with the dropped component positive or zero.
pub fn quat_drop_component(rotation: Quatf, component: u32) -> Vector4f {
    let value = rotation.0;
    let packed = match component {
        0 => {
            let [x, y, z, w] = value.to_array();
            Vector4f::new(y, z, w, x)
        }
        1 => {
            let [x, y, z, w] = value.to_array();
            Vector4f::new(x, z, w, y)
        }
        2 => {
            let [x, y, z, w] = value.to_array();
            Vector4f::new(x, y, w, z)
        }
        _ => value,
    };
    // q and -q are the same rotation: flip each sign bit with the sign bit of the dropped component
    let dropped_sign = packed.dup_w().and(Vector4f::splat(-0.0));
    packed.xor(dropped_sign)
}

/// `acl_impl::quat_restore_dropped_component`: moves w back to the dropped component.
///
/// It moves the components of (kept0, kept1, kept2, dropped) back into `[x, y, z, w]`, the inverse
/// of [`quat_drop_component`].
#[inline(always)]
pub fn quat_restore_dropped_component(rotation: Quatf, component: u32) -> Quatf {
    let [x, y, z, w] = rotation.to_array();
    match component {
        0 => Quatf::new(w, x, y, z),
        1 => Quatf::new(x, w, y, z),
        2 => Quatf::new(x, y, w, z),
        _ => rotation,
    }
}

/// `acl_impl::quat_restore_dropped_component_x4`: moves the components of 4 rotations
/// (kept0, kept1, kept2, dropped) back into `[x, y, z, w]`.
///
/// Each mask tells which lanes drop x, y, or z, the other lanes drop w.
#[inline(always)]
pub fn quat_restore_dropped_component_x4(
    xxxx: &mut Vector4f,
    yyyy: &mut Vector4f,
    zzzz: &mut Vector4f,
    wwww: &mut Vector4f,
    drops_x: Mask4f,
    drops_y: Mask4f,
    drops_z: Mask4f,
) {
    let drops_x_or_y = drops_x.or(drops_y);
    let drops_x_or_y_or_z = drops_x_or_y.or(drops_z);
    let kept0 = *xxxx;
    let kept1 = *yyyy;
    let kept2 = *zzzz;
    let dropped = *wwww;
    *xxxx = Vector4f::select(drops_x, dropped, kept0);
    *yyyy = Vector4f::select(drops_x, kept0, Vector4f::select(drops_y, dropped, kept1));
    *zzzz = Vector4f::select(
        drops_x_or_y,
        kept1,
        Vector4f::select(drops_z, dropped, kept2),
    );
    *wwww = Vector4f::select(drops_x_or_y_or_z, kept2, dropped);
}

/// `acl_impl::get_dropped_component_masks_x4`: reads the dropped component of 4 sub-tracks from
/// bits 5 and 6 of their format bytes.
///
/// Returns the masks of the lanes that drop x, y, or z.
///
/// # Safety
/// `format_per_track_data` must be valid for reads of 4 bytes.
#[inline(always)]
pub unsafe fn get_dropped_component_masks_x4(format_per_track_data: *const u8) -> [Mask4f; 3] {
    // Keep the index in place: we AND with the index bits and compare with the shifted encoded
    // values, which removes a shift
    const COMPONENT_MASK: u32 = 3 << 5;
    const DROPS_X_VALUE: u32 = encode_dropped_component(0) << 5;
    const DROPS_Y_VALUE: u32 = encode_dropped_component(1) << 5;
    const DROPS_Z_VALUE: u32 = encode_dropped_component(2) << 5;

    #[cfg(acl_x86)]
    {
        // SAFETY: the caller guarantees 4 readable bytes; SSE2 is part of the x86_64 baseline.
        unsafe {
            let packed_bytes = format_per_track_data.cast::<i32>().read_unaligned();
            let zero = _mm_setzero_si128();
            let bytes_u8 = _mm_cvtsi32_si128(packed_bytes);
            let bytes_u32 = _mm_unpacklo_epi16(_mm_unpacklo_epi8(bytes_u8, zero), zero);
            let shifted = _mm_and_si128(bytes_u32, _mm_set1_epi32(COMPONENT_MASK as i32));
            [
                Vector4f(_mm_castsi128_ps(_mm_cmpeq_epi32(
                    shifted,
                    _mm_set1_epi32(DROPS_X_VALUE as i32),
                ))),
                Vector4f(_mm_castsi128_ps(_mm_cmpeq_epi32(
                    shifted,
                    _mm_set1_epi32(DROPS_Y_VALUE as i32),
                ))),
                Vector4f(_mm_castsi128_ps(_mm_cmpeq_epi32(
                    shifted,
                    _mm_set1_epi32(DROPS_Z_VALUE as i32),
                ))),
            ]
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vandq_u32, vceqq_u32, vcreate_u8, vdupq_n_u32, vget_low_u16, vmovl_u8, vmovl_u16,
            vreinterpretq_f32_u32,
        };
        // SAFETY: the caller guarantees 4 readable bytes; NEON is part of the aarch64 baseline.
        unsafe {
            let packed_bytes = format_per_track_data.cast::<u32>().read_unaligned();
            let bytes_u8 = vcreate_u8(u64::from(packed_bytes));
            let bytes_u32 = vmovl_u16(vget_low_u16(vmovl_u8(bytes_u8)));
            let shifted = vandq_u32(bytes_u32, vdupq_n_u32(COMPONENT_MASK));
            [DROPS_X_VALUE, DROPS_Y_VALUE, DROPS_Z_VALUE].map(|value| {
                Vector4f(vreinterpretq_f32_u32(vceqq_u32(
                    shifted,
                    vdupq_n_u32(value),
                )))
            })
        }
    }
    #[cfg(acl_wasm_simd)]
    {
        use core::arch::wasm32::{
            i32x4_eq, u16x8_extend_low_u8x16, u32x4_extend_low_u16x8, u32x4_splat, v128_and,
            v128_load32_zero,
        };
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "the WASM loads accept any alignment"
        )]
        // SAFETY: the caller guarantees 4 readable bytes.
        let bytes_u8 = unsafe { v128_load32_zero(format_per_track_data.cast::<u32>()) };
        let bytes_u32 = u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(bytes_u8));
        let shifted = v128_and(bytes_u32, u32x4_splat(COMPONENT_MASK));
        [DROPS_X_VALUE, DROPS_Y_VALUE, DROPS_Z_VALUE]
            .map(|value| Vector4f(i32x4_eq(shifted, u32x4_splat(value))))
    }
    #[cfg(not(any(acl_x86, target_arch = "aarch64", acl_wasm_simd)))]
    {
        // SAFETY: the caller guarantees 4 readable bytes.
        let bytes = unsafe { format_per_track_data.cast::<[u8; 4]>().read_unaligned() };
        let lane = |value: u32| {
            let mask = |byte: u8| {
                if u32::from(byte) & COMPONENT_MASK == value {
                    0xFFFF_FFFF_u32
                } else {
                    0
                }
            };
            Vector4f::new(
                f32::from_bits(mask(bytes[0])),
                f32::from_bits(mask(bytes[1])),
                f32::from_bits(mask(bytes[2])),
                f32::from_bits(mask(bytes[3])),
            )
        };
        [
            lane(DROPS_X_VALUE),
            lane(DROPS_Y_VALUE),
            lane(DROPS_Z_VALUE),
        ]
    }
}

/// `acl_impl::encode_dropped_component_in_floats`: stores the index of the dropped component in
/// bit 30 of x and y of a packed full precision rotation.
///
/// Both components must be in `[-1.0, 1.0]`, thus their bit 30 is 0. The C++ code asserts this.
pub fn encode_dropped_component_in_floats(packed_rotation: Vector4f, component: u32) -> Vector4f {
    let encoded = encode_dropped_component(component);
    let [x, y, z, w] = packed_rotation.to_array();
    let mut x_bits = x.to_bits();
    let mut y_bits = y.to_bits();
    if encoded & 1 != 0 {
        x_bits |= DROPPED_COMPONENT_FLOAT_BIT;
    }
    if encoded & 2 != 0 {
        y_bits |= DROPPED_COMPONENT_FLOAT_BIT;
    }
    Vector4f::new(f32::from_bits(x_bits), f32::from_bits(y_bits), z, w)
}

/// `acl_impl::decode_dropped_component_from_floats`: clears bit 30 of x and y of a packed full
/// precision rotation and also returns the index of the dropped component.
pub fn decode_dropped_component_from_floats(packed_rotation: Vector4f) -> (Vector4f, u32) {
    let [x, y, z, w] = packed_rotation.to_array();
    let mut x_bits = x.to_bits();
    let mut y_bits = y.to_bits();
    let encoded = u32::from(x_bits & DROPPED_COMPONENT_FLOAT_BIT != 0)
        | (u32::from(y_bits & DROPPED_COMPONENT_FLOAT_BIT != 0) << 1);
    x_bits &= !DROPPED_COMPONENT_FLOAT_BIT;
    y_bits &= !DROPPED_COMPONENT_FLOAT_BIT;
    (
        Vector4f::new(f32::from_bits(x_bits), f32::from_bits(y_bits), z, w),
        decode_dropped_component(encoded),
    )
}

/// `acl_impl::decode_dropped_component_from_floats_x4`: returns the masks of the rotations that
/// drop x, y, and z, and clears the flag bits.
#[inline(always)]
pub fn decode_dropped_component_from_floats_x4(
    xxxx: &mut Vector4f,
    yyyy: &mut Vector4f,
) -> [Mask4f; 3] {
    let bit = Vector4f::splat_bits(DROPPED_COMPONENT_FLOAT_BIT);
    let clear_bit = Vector4f::splat_bits(!DROPPED_COMPONENT_FLOAT_BIT);
    let zero = Vector4f::zero();
    // The bit alone is the float 2.0, without it the value is 0.0
    let low_bit = xxxx.and(bit).not_equal(zero);
    let high_bit = yyyy.and(bit).not_equal(zero);
    // [w, x, y, z] = [0, 1, 2, 3]
    let drops_x = high_bit.and_not(low_bit);
    let drops_y = low_bit.and_not(high_bit);
    let drops_z = low_bit.and(high_bit);
    *xxxx = xxxx.and(clear_bit);
    *yyyy = yyyy.and(clear_bit);
    [drops_x, drops_y, drops_z]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: [f32; 4], b: [f32; 4], threshold: f32) -> bool {
        a.iter()
            .zip(b.iter())
            .all(|(x, y)| (x - y).abs() <= threshold)
    }

    #[test]
    fn normalize_and_lerp() {
        let q = Quatf::new(0.0, 0.0, 0.0, 2.0).normalize();
        assert_eq!(q.to_array(), [0.0, 0.0, 0.0, 1.0]);

        let a = Quatf::new(0.0, 0.0, 0.0, 1.0);
        let b = Quatf::new(0.0, 0.0, 0.0, -1.0); // Same rotation, opposite sign: the shortest path keeps w positive
        assert!(near(
            Quatf::lerp(a, b, 0.5).to_array(),
            [0.0, 0.0, 0.0, 1.0],
            1.0e-6
        ));
    }

    // Port of the drop largest component checks in tests/sources/math/test_quatf.cpp
    #[test]
    fn drop_and_restore_component() {
        let rotation = Quatf::new(0.1, -0.8, 0.3, 0.5).normalize();
        let largest = quat_get_largest_component(rotation);
        assert_eq!(largest, 1);
        let packed = quat_drop_component(rotation, largest);
        assert!(packed.w() >= 0.0);

        let encoded = encode_dropped_component_in_floats(packed, largest);
        let (decoded, component) = decode_dropped_component_from_floats(encoded);
        assert_eq!(component, largest);
        let restored =
            quat_restore_dropped_component(quat_from_positive_w_stable(decoded), component);
        // The restored rotation is the same rotation, maybe with the opposite sign
        let original = rotation.to_array();
        let result = restored.to_array();
        let same = near(original, result, 1.0e-6);
        let negated = near(
            original,
            [-result[0], -result[1], -result[2], -result[3]],
            1.0e-6,
        );
        assert!(same || negated, "{original:?} {result:?}");
    }

    #[test]
    fn dropped_component_encoding_round_trips() {
        for component in 0..4 {
            assert_eq!(
                decode_dropped_component(encode_dropped_component(component)),
                component
            );
        }
        // w (3) encodes as 0: a rotation that drops w has no flag bits, as in quatf_drop_w formats
        assert_eq!(encode_dropped_component(3), 0);
    }

    #[test]
    fn x4_helpers_match_scalar_helpers() {
        let rotations = [
            Quatf::new(0.1, -0.8, 0.3, 0.5).normalize(),
            Quatf::new(0.9, 0.1, 0.2, 0.3).normalize(),
            Quatf::new(0.1, 0.2, 0.95, 0.1).normalize(),
            Quatf::new(0.2, 0.1, 0.1, 0.9).normalize(),
        ];
        let mut packed = [[0.0_f32; 4]; 4];
        for (dst, rotation) in packed.iter_mut().zip(rotations.iter()) {
            let component = quat_get_largest_component(*rotation);
            *dst = encode_dropped_component_in_floats(
                quat_drop_component(*rotation, component),
                component,
            )
            .to_array();
        }
        let mut xxxx = Vector4f::new(packed[0][0], packed[1][0], packed[2][0], packed[3][0]);
        let mut yyyy = Vector4f::new(packed[0][1], packed[1][1], packed[2][1], packed[3][1]);
        let mut zzzz = Vector4f::new(packed[0][2], packed[1][2], packed[2][2], packed[3][2]);
        let [drops_x, drops_y, drops_z] =
            decode_dropped_component_from_floats_x4(&mut xxxx, &mut yyyy);
        let mut wwww = quat_from_positive_w_x4(xxxx, yyyy, zzzz);
        quat_restore_dropped_component_x4(
            &mut xxxx, &mut yyyy, &mut zzzz, &mut wwww, drops_x, drops_y, drops_z,
        );

        for (lane, packed_rotation) in packed.iter().enumerate() {
            let (decoded, component) = decode_dropped_component_from_floats(Vector4f::new(
                packed_rotation[0],
                packed_rotation[1],
                packed_rotation[2],
                packed_rotation[3],
            ));
            let expected =
                quat_restore_dropped_component(quat_from_positive_w_stable(decoded), component)
                    .to_array();
            let actual = [
                xxxx.to_array()[lane],
                yyyy.to_array()[lane],
                zzzz.to_array()[lane],
                wwww.to_array()[lane],
            ];
            assert!(
                near(expected, actual, 1.0e-6),
                "lane {lane}: {expected:?} {actual:?}"
            );
        }
    }

    // Ports of `tests/sources/math/test_quatf.cpp`. "`quat_mul_vector3_x4`" is in the tests of
    // `compression::metric`, next to the other x4 point transforms.

    #[test]
    fn dropped_component_encoding() {
        // W has the value 0: a rotation that drops W has the same bits as with a format that
        // always drops W
        assert_eq!(encode_dropped_component(3), 0, "w");
        for component in 0..4 {
            let encoded_component = encode_dropped_component(component);
            assert!(encoded_component < 4, "component {component}");
            assert_eq!(
                decode_dropped_component(encoded_component),
                component,
                "component {component}"
            );
        }
    }

    #[test]
    fn quat_get_largest_component_cases() {
        let cases = [
            (Quatf::identity(), 3),
            (Quatf::new(-0.9, 0.1, 0.2, 0.3), 0),
            (Quatf::new(0.1, 0.8, -0.2, 0.3), 1),
            (Quatf::new(0.1, 0.2, -0.8, 0.3), 2),
            // W wins a tie
            (Quatf::new(-0.707_106_77, 0.0, 0.0, 0.707_106_77), 3),
        ];
        for (rotation, expected) in cases {
            assert_eq!(
                quat_get_largest_component(rotation),
                expected,
                "{rotation:?}"
            );
        }
    }

    /// Returns true if both rotations are equal, or if one is the negation of the other.
    fn are_same_rotation(lhs: Quatf, rhs: Quatf, threshold: f32) -> bool {
        let (lhs, rhs) = (lhs.to_array(), rhs.to_array());
        near(lhs, rhs, threshold) || near(lhs, rhs.map(|value| -value), threshold)
    }

    #[expect(
        clippy::excessive_precision,
        reason = "the values of the C++ test, rounded to f32 as in C++"
    )]
    fn drop_test_rotations() -> [Quatf; 7] {
        [
            Quatf::identity(),
            Quatf::new(0.39564531, 0.04425424, 0.22768841, 0.88863060),
            Quatf::new(-0.9238795, 0.3826834, 0.0, 0.0),
            Quatf::new(0.0, -0.70710677, 0.70710677, 0.0),
            Quatf::new(-4.3E-17, 0.70710677, -0.70710677, 4.3E-17),
            Quatf::new(-0.0607873, 0.70208073, -0.14128874, -0.69528770),
            Quatf::new(-0.00876705, 0.97749585, -0.19043812, 0.000001),
        ]
    }

    #[test]
    fn quat_drop_component_cases() {
        for rotation_raw in drop_test_rotations() {
            let rotation = rotation_raw.normalize();
            for component in 0..4 {
                let packed = quat_drop_component(rotation, component);

                // The dropped component is positive or zero
                assert!(packed.w() >= 0.0, "{rotation:?} drops {component}");

                // Moving the components back gives the same rotation, maybe negated
                let restored =
                    quat_restore_dropped_component(Quatf::from_vector(packed), component);
                assert!(
                    are_same_rotation(restored, rotation, 0.0),
                    "{rotation:?} drops {component}: restored"
                );

                // The scalar function that rebuilds the dropped component gives the same rotation
                let rebuilt =
                    quat_restore_dropped_component(quat_from_positive_w_stable(packed), component);
                assert!(
                    are_same_rotation(rebuilt, rotation, 1.0E-3),
                    "{rotation:?} drops {component}: rebuilt"
                );
            }

            // When we drop the largest component, the rebuild is precise even when W is near 0
            let largest_component = quat_get_largest_component(rotation);
            let packed = quat_drop_component(rotation, largest_component);
            let rebuilt = quat_restore_dropped_component(
                quat_from_positive_w_stable(packed),
                largest_component,
            );
            assert!(
                are_same_rotation(rebuilt, rotation, 1.0E-6),
                "{rotation:?}: largest"
            );
        }
    }

    /// Transposes 4 vectors: lane `i` of the result `j` is component `j` of vector `i`.
    fn transpose(vectors: [Vector4f; 4]) -> [Vector4f; 4] {
        let arrays = vectors.map(Vector4f::to_array);
        core::array::from_fn(|component| {
            Vector4f::new(
                arrays[0][component],
                arrays[1][component],
                arrays[2][component],
                arrays[3][component],
            )
        })
    }

    fn mask_lanes(mask: Mask4f) -> [bool; 4] {
        mask.to_array().map(|lane| lane.to_bits() != 0)
    }

    #[test]
    fn quat_restore_dropped_component_x4_cases() {
        // Each lane drops another component
        let test_rotations = drop_test_rotations();
        let rotations = [
            test_rotations[1].normalize(),
            test_rotations[2].normalize(),
            test_rotations[3].normalize(),
            test_rotations[5].normalize(),
        ];
        let components = [3, 0, 1, 2];
        let packed: [Vector4f; 4] =
            core::array::from_fn(|lane| quat_drop_component(rotations[lane], components[lane]));
        let [mut xxxx, mut yyyy, mut zzzz, mut wwww] = transpose(packed);

        // The format byte of each sub-track: bits [0, 4] hold the bit rate, bits [5, 6] the
        // encoded index, and bit 7 is reserved. The masks must ignore the bits of the bit rate and
        // the reserved bit.
        let format_per_track_data = [
            (0x13 | (encode_dropped_component(components[0]) << 5) | 0x80) as u8,
            (0x1F | (encode_dropped_component(components[1]) << 5)) as u8,
            (encode_dropped_component(components[2]) << 5 | 0x80) as u8,
            (0x07 | (encode_dropped_component(components[3]) << 5)) as u8,
        ];
        // SAFETY: 4 readable bytes.
        let [drops_x, drops_y, drops_z] =
            unsafe { get_dropped_component_masks_x4(format_per_track_data.as_ptr()) };
        quat_restore_dropped_component_x4(
            &mut xxxx, &mut yyyy, &mut zzzz, &mut wwww, drops_x, drops_y, drops_z,
        );

        let restored = transpose([xxxx, yyyy, zzzz, wwww]);
        for lane in 0..4 {
            let expected =
                quat_restore_dropped_component(Quatf::from_vector(packed[lane]), components[lane]);
            assert!(
                near(restored[lane].to_array(), expected.to_array(), 0.0),
                "lane {lane}"
            );
        }
    }

    #[test]
    fn dropped_component_in_float_bits() {
        let rotation = drop_test_rotations()[5].normalize();

        let encoded: [Vector4f; 4] = core::array::from_fn(|component| {
            let component = component as u32;
            let packed = quat_drop_component(rotation, component);
            let encoded = encode_dropped_component_in_floats(packed, component);

            // W sets no bit: the floats are the same as with a format that always drops W
            if component == 3 {
                assert_eq!(
                    encoded.to_array().map(f32::to_bits),
                    packed.to_array().map(f32::to_bits),
                    "w"
                );
            }

            let (decoded, decoded_component) = decode_dropped_component_from_floats(encoded);
            assert_eq!(decoded_component, component, "component {component}");
            assert!(
                near(decoded.to_array(), packed.to_array(), 0.0),
                "component {component}"
            );
            encoded
        });

        // The SIMD version gives the same result, lane i drops component i
        let [mut xxxx, mut yyyy, zzzz, wwww] = transpose(encoded);
        let [drops_x, drops_y, drops_z] =
            decode_dropped_component_from_floats_x4(&mut xxxx, &mut yyyy);
        assert_eq!(mask_lanes(drops_x), [true, false, false, false], "drops x");
        assert_eq!(mask_lanes(drops_y), [false, true, false, false], "drops y");
        assert_eq!(mask_lanes(drops_z), [false, false, true, false], "drops z");

        for lane in 0..4 {
            let packed = quat_drop_component(rotation, lane as u32).to_array();
            let lanes = [xxxx, yyyy, zzzz, wwww].map(|vector| vector.to_array()[lane]);
            // The decode does not change [z] and [w]
            assert!(near(lanes, packed, 0.0), "lane {lane}");
        }
    }
}
