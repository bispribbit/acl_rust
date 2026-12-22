// Rust translation of Realtime Math (RTM) and the Animation Compression Library (ACL).
// Copyright (c) 2018 Nicholas Frechette & Realtime Math contributors
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The parts of RTM `vector4f` and `mask4f` that ACL uses.
//!
//! Each function does its float operations in the same order as the RTM SSE2/SSE4 code, thus the
//! results are bit-exact with the C++ library. In particular, `mul_add` is a multiply then an add
//! (two roundings), not a fused multiply-add, because the reference build (x86-64-v2) has no FMA.
//!
//! On `x86_64` the types wrap `__m128`. Other targets use a scalar fallback with the same rounding.
#![cfg_attr(
    any(acl_x86, target_arch = "aarch64", acl_wasm_simd),
    expect(
        clippy::cast_ptr_alignment,
        reason = "every cast pointer is read with read_unaligned, _mm_loadu_*, _mm_loadl_epi64, vld1q_f32 or v128_load, which accept any alignment"
    )
)]
#![cfg_attr(
    not(any(acl_x86, target_arch = "aarch64")),
    expect(
        clippy::missing_const_for_fn,
        reason = "the scalar and WASM backends could be const, but the x86-64 code they stand in for cannot"
    )
)]
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]

#[cfg(acl_x86)]
use crate::math::arch::{
    __m128, _mm_and_ps, _mm_andnot_ps, _mm_cvtss_f32, _mm_loadu_ps, _mm_movehl_ps, _mm_movelh_ps,
    _mm_or_ps, _mm_shuffle_ps, _mm_unpackhi_ps, _mm_unpacklo_ps,
};

/// A 4-wide float vector (`rtm::vector4f`).
#[cfg(acl_x86)]
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct Vector4f(pub __m128);

/// A 4-wide float vector (`rtm::vector4f`).
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct Vector4f(pub core::arch::aarch64::float32x4_t);

/// A 4-wide float vector (`rtm::vector4f`).
#[cfg(acl_wasm_simd)]
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct Vector4f(pub core::arch::wasm32::v128);

/// A 4-wide float vector (`rtm::vector4f`).
#[cfg(not(any(acl_x86, target_arch = "aarch64", acl_wasm_simd)))]
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct Vector4f(pub [f32; 4]);

/// A 4-wide mask (`rtm::mask4f`): each lane is all ones (true) or all zeros (false).
pub type Mask4f = Vector4f;

#[cfg(acl_x86)]
mod imp {
    use super::{_mm_and_ps, _mm_andnot_ps, _mm_or_ps, Vector4f};
    use crate::math::arch::{
        _mm_add_ps, _mm_cmpeq_ps, _mm_cmpge_ps, _mm_cmple_ps, _mm_cmplt_ps, _mm_cmpneq_ps,
        _mm_div_ps, _mm_movemask_ps, _mm_mul_ps, _mm_set_ps, _mm_set_ps1, _mm_sqrt_ps,
        _mm_storeu_ps, _mm_sub_ps, _mm_xor_ps,
    };

    #[inline(always)]
    pub fn set(x: f32, y: f32, z: f32, w: f32) -> Vector4f {
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Vector4f(unsafe { _mm_set_ps(w, z, y, x) })
    }

    #[inline(always)]
    pub fn splat(value: f32) -> Vector4f {
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Vector4f(unsafe { _mm_set_ps1(value) })
    }

    #[inline(always)]
    pub fn to_array(v: Vector4f) -> [f32; 4] {
        let mut out = [0.0_f32; 4];
        // SAFETY: `out` holds 4 floats; the store is unaligned.
        unsafe { _mm_storeu_ps(out.as_mut_ptr(), v.0) };
        out
    }

    macro_rules! binary {
        ($name:ident, $intrinsic:ident) => {
            #[inline(always)]
            pub fn $name(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
                // SAFETY: SSE2 is part of the x86_64 baseline.
                Vector4f(unsafe { $intrinsic(lhs.0, rhs.0) })
            }
        };
    }

    binary!(add, _mm_add_ps);
    binary!(sub, _mm_sub_ps);
    binary!(mul, _mm_mul_ps);
    binary!(div, _mm_div_ps);
    binary!(and, _mm_and_ps);
    binary!(or, _mm_or_ps);
    binary!(xor, _mm_xor_ps);
    binary!(equal, _mm_cmpeq_ps);
    binary!(not_equal, _mm_cmpneq_ps);
    binary!(less_than, _mm_cmplt_ps);
    binary!(less_equal, _mm_cmple_ps);
    binary!(greater_equal, _mm_cmpge_ps);

    /// `!lhs & rhs`
    #[inline(always)]
    pub fn and_not(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Vector4f(unsafe { _mm_andnot_ps(lhs.0, rhs.0) })
    }

    #[inline(always)]
    pub fn sqrt(v: Vector4f) -> Vector4f {
        // SAFETY: SSE2 is part of the x86_64 baseline.
        Vector4f(unsafe { _mm_sqrt_ps(v.0) })
    }

    #[inline(always)]
    pub fn select(mask: Vector4f, if_true: Vector4f, if_false: Vector4f) -> Vector4f {
        #[cfg(target_feature = "sse4.1")]
        {
            // SAFETY: the `sse4.1` target feature is enabled at compile time.
            Vector4f(unsafe { crate::math::arch::_mm_blendv_ps(if_false.0, if_true.0, mask.0) })
        }
        #[cfg(not(target_feature = "sse4.1"))]
        {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            Vector4f(unsafe {
                _mm_or_ps(
                    _mm_andnot_ps(mask.0, if_false.0),
                    _mm_and_ps(if_true.0, mask.0),
                )
            })
        }
    }

    #[inline(always)]
    pub fn any_true(mask: Vector4f) -> bool {
        // SAFETY: SSE2 is part of the x86_64 baseline.
        unsafe { _mm_movemask_ps(mask.0) != 0 }
    }

    #[inline(always)]
    pub fn all_true(mask: Vector4f) -> bool {
        // SAFETY: SSE2 is part of the x86_64 baseline.
        unsafe { _mm_movemask_ps(mask.0) == 0xF }
    }

    /// `v2 + v0 * v1` with one rounding, lane by lane (`vfmaq_f32`).
    #[cfg(acl_fused_mul_add)]
    #[inline(always)]
    pub fn fused_mul_add(v0: Vector4f, v1: Vector4f, v2: Vector4f) -> Vector4f {
        let [a0, a1, a2, a3] = to_array(v0);
        let [b0, b1, b2, b3] = to_array(v1);
        let [c0, c1, c2, c3] = to_array(v2);
        let fma = crate::math::scalar::fused_mul_add;
        set(
            fma(a0, b0, c0),
            fma(a1, b1, c1),
            fma(a2, b2, c2),
            fma(a3, b3, c3),
        )
    }

    /// `v2 - v0 * v1` with one rounding, lane by lane (`vfmsq_f32`).
    #[cfg(acl_fused_mul_add)]
    #[inline(always)]
    pub fn fused_neg_mul_sub(v0: Vector4f, v1: Vector4f, v2: Vector4f) -> Vector4f {
        let [a0, a1, a2, a3] = to_array(v0);
        let [b0, b1, b2, b3] = to_array(v1);
        let [c0, c1, c2, c3] = to_array(v2);
        let fma = crate::math::scalar::fused_mul_add;
        set(
            fma(-a0, b0, c0),
            fma(-a1, b1, c1),
            fma(-a2, b2, c2),
            fma(-a3, b3, c3),
        )
    }
}

#[cfg(target_arch = "aarch64")]
mod imp {
    use super::Vector4f;
    use core::arch::aarch64::{
        vaddq_f32, vandq_u32, vbicq_u32, vbslq_f32, vceqq_f32, vcgeq_f32, vcleq_f32, vcltq_f32,
        vdivq_f32, vdupq_n_f32, veorq_u32, vld1q_f32, vmaxvq_u32, vminvq_u32, vmulq_f32, vmvnq_u32,
        vorrq_u32, vreinterpretq_f32_u32, vreinterpretq_u32_f32, vshrq_n_u32, vsqrtq_f32,
        vst1q_f32, vsubq_f32,
    };

    #[cfg(acl_fused_mul_add)]
    use core::arch::aarch64::{vfmaq_f32, vfmsq_f32};

    // SAFETY (every block below): NEON is part of the aarch64 baseline.

    #[inline(always)]
    pub fn set(x: f32, y: f32, z: f32, w: f32) -> Vector4f {
        let lanes = [x, y, z, w];
        Vector4f(unsafe { vld1q_f32(lanes.as_ptr()) })
    }

    #[inline(always)]
    pub fn splat(value: f32) -> Vector4f {
        Vector4f(unsafe { vdupq_n_f32(value) })
    }

    #[inline(always)]
    pub fn to_array(v: Vector4f) -> [f32; 4] {
        let mut out = [0.0_f32; 4];
        unsafe { vst1q_f32(out.as_mut_ptr(), v.0) };
        out
    }

    macro_rules! binary {
        ($name:ident, $intrinsic:ident) => {
            #[inline(always)]
            pub fn $name(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
                Vector4f(unsafe { $intrinsic(lhs.0, rhs.0) })
            }
        };
    }

    macro_rules! bitwise {
        ($name:ident, $body:expr) => {
            #[inline(always)]
            pub fn $name(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
                unsafe {
                    let lhs = vreinterpretq_u32_f32(lhs.0);
                    let rhs = vreinterpretq_u32_f32(rhs.0);
                    Vector4f(vreinterpretq_f32_u32($body(lhs, rhs)))
                }
            }
        };
    }

    macro_rules! compare {
        ($name:ident, $body:expr) => {
            #[inline(always)]
            pub fn $name(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
                unsafe { Vector4f(vreinterpretq_f32_u32($body(lhs.0, rhs.0))) }
            }
        };
    }

    binary!(add, vaddq_f32);
    binary!(sub, vsubq_f32);
    binary!(mul, vmulq_f32);
    binary!(div, vdivq_f32);
    bitwise!(and, |lhs, rhs| vandq_u32(lhs, rhs));
    bitwise!(or, |lhs, rhs| vorrq_u32(lhs, rhs));
    bitwise!(xor, |lhs, rhs| veorq_u32(lhs, rhs));
    // `!lhs & rhs`
    bitwise!(and_not, |lhs, rhs| vbicq_u32(rhs, lhs));
    compare!(equal, |lhs, rhs| vceqq_f32(lhs, rhs));
    compare!(not_equal, |lhs, rhs| vmvnq_u32(vceqq_f32(lhs, rhs)));
    compare!(less_than, |lhs, rhs| vcltq_f32(lhs, rhs));
    compare!(less_equal, |lhs, rhs| vcleq_f32(lhs, rhs));
    compare!(greater_equal, |lhs, rhs| vcgeq_f32(lhs, rhs));

    #[inline(always)]
    pub fn sqrt(v: Vector4f) -> Vector4f {
        Vector4f(unsafe { vsqrtq_f32(v.0) })
    }

    #[inline(always)]
    pub fn select(mask: Vector4f, if_true: Vector4f, if_false: Vector4f) -> Vector4f {
        Vector4f(unsafe { vbslq_f32(vreinterpretq_u32_f32(mask.0), if_true.0, if_false.0) })
    }

    // As `_mm_movemask_ps`, only the sign bit of each lane counts.
    #[inline(always)]
    pub fn any_true(mask: Vector4f) -> bool {
        unsafe { vmaxvq_u32(vshrq_n_u32::<31>(vreinterpretq_u32_f32(mask.0))) != 0 }
    }

    #[inline(always)]
    pub fn all_true(mask: Vector4f) -> bool {
        unsafe { vminvq_u32(vshrq_n_u32::<31>(vreinterpretq_u32_f32(mask.0))) != 0 }
    }

    #[cfg(acl_fused_mul_add)]
    /// `vfmaq_f32(v2, v0, v1)`: `v2 + v0 * v1` with one rounding.
    #[inline(always)]
    pub fn fused_mul_add(v0: Vector4f, v1: Vector4f, v2: Vector4f) -> Vector4f {
        Vector4f(unsafe { vfmaq_f32(v2.0, v0.0, v1.0) })
    }

    #[cfg(acl_fused_mul_add)]
    /// `vfmsq_f32(v2, v0, v1)`: `v2 - v0 * v1` with one rounding.
    #[inline(always)]
    pub fn fused_neg_mul_sub(v0: Vector4f, v1: Vector4f, v2: Vector4f) -> Vector4f {
        Vector4f(unsafe { vfmsq_f32(v2.0, v0.0, v1.0) })
    }
}

#[cfg(acl_wasm_simd)]
mod imp {
    use super::Vector4f;
    use core::arch::wasm32::{
        f32x4, f32x4_add, f32x4_div, f32x4_eq, f32x4_extract_lane, f32x4_ge, f32x4_le, f32x4_lt,
        f32x4_mul, f32x4_ne, f32x4_splat, f32x4_sqrt, f32x4_sub, i32x4_all_true, i32x4_shr,
        u32x4_bitmask, v128_and, v128_andnot, v128_bitselect, v128_or, v128_xor,
    };

    #[inline(always)]
    pub fn set(x: f32, y: f32, z: f32, w: f32) -> Vector4f {
        Vector4f(f32x4(x, y, z, w))
    }

    #[inline(always)]
    pub fn splat(value: f32) -> Vector4f {
        Vector4f(f32x4_splat(value))
    }

    #[inline(always)]
    pub fn to_array(v: Vector4f) -> [f32; 4] {
        [
            f32x4_extract_lane::<0>(v.0),
            f32x4_extract_lane::<1>(v.0),
            f32x4_extract_lane::<2>(v.0),
            f32x4_extract_lane::<3>(v.0),
        ]
    }

    macro_rules! binary {
        ($name:ident, $intrinsic:ident) => {
            #[inline(always)]
            pub fn $name(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
                Vector4f($intrinsic(lhs.0, rhs.0))
            }
        };
    }

    binary!(add, f32x4_add);
    binary!(sub, f32x4_sub);
    binary!(mul, f32x4_mul);
    binary!(div, f32x4_div);
    binary!(and, v128_and);
    binary!(or, v128_or);
    binary!(xor, v128_xor);
    binary!(equal, f32x4_eq);
    binary!(not_equal, f32x4_ne);
    binary!(less_than, f32x4_lt);
    binary!(less_equal, f32x4_le);
    binary!(greater_equal, f32x4_ge);

    /// `!lhs & rhs`
    #[inline(always)]
    pub fn and_not(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        Vector4f(v128_andnot(rhs.0, lhs.0))
    }

    #[inline(always)]
    pub fn sqrt(v: Vector4f) -> Vector4f {
        Vector4f(f32x4_sqrt(v.0))
    }

    #[inline(always)]
    pub fn select(mask: Vector4f, if_true: Vector4f, if_false: Vector4f) -> Vector4f {
        Vector4f(v128_bitselect(if_true.0, if_false.0, mask.0))
    }

    // As `_mm_movemask_ps`, only the sign bit of each lane counts.
    #[inline(always)]
    pub fn any_true(mask: Vector4f) -> bool {
        u32x4_bitmask(mask.0) != 0
    }

    #[inline(always)]
    pub fn all_true(mask: Vector4f) -> bool {
        i32x4_all_true(i32x4_shr(mask.0, 31))
    }
}

#[cfg(not(any(acl_x86, target_arch = "aarch64", acl_wasm_simd)))]
#[expect(
    clippy::float_cmp,
    reason = "lane comparisons are exact, as _mm_cmp*_ps"
)]
mod imp {
    use super::Vector4f;

    #[inline(always)]
    pub fn set(x: f32, y: f32, z: f32, w: f32) -> Vector4f {
        Vector4f([x, y, z, w])
    }

    #[inline(always)]
    pub fn splat(value: f32) -> Vector4f {
        Vector4f([value; 4])
    }

    #[inline(always)]
    pub fn to_array(v: Vector4f) -> [f32; 4] {
        v.0
    }

    #[inline(always)]
    fn map2(lhs: Vector4f, rhs: Vector4f, f: impl Fn(f32, f32) -> f32) -> Vector4f {
        let [a0, a1, a2, a3] = lhs.0;
        let [b0, b1, b2, b3] = rhs.0;
        Vector4f([f(a0, b0), f(a1, b1), f(a2, b2), f(a3, b3)])
    }

    #[inline(always)]
    fn bits2(lhs: Vector4f, rhs: Vector4f, f: impl Fn(u32, u32) -> u32) -> Vector4f {
        map2(lhs, rhs, |a, b| f32::from_bits(f(a.to_bits(), b.to_bits())))
    }

    #[inline(always)]
    fn mask_of(value: bool) -> f32 {
        f32::from_bits(if value { 0xFFFF_FFFF } else { 0 })
    }

    pub fn add(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        map2(lhs, rhs, |a, b| a + b)
    }
    pub fn sub(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        map2(lhs, rhs, |a, b| a - b)
    }
    pub fn mul(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        map2(lhs, rhs, |a, b| a * b)
    }
    pub fn div(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        map2(lhs, rhs, |a, b| a / b)
    }
    pub fn and(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        bits2(lhs, rhs, |a, b| a & b)
    }
    pub fn or(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        bits2(lhs, rhs, |a, b| a | b)
    }
    pub fn xor(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        bits2(lhs, rhs, |a, b| a ^ b)
    }
    pub fn and_not(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        bits2(lhs, rhs, |a, b| !a & b)
    }
    pub fn equal(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        map2(lhs, rhs, |a, b| mask_of(a == b))
    }
    pub fn not_equal(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        map2(lhs, rhs, |a, b| mask_of(a != b))
    }
    pub fn less_than(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        map2(lhs, rhs, |a, b| mask_of(a < b))
    }
    pub fn less_equal(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        map2(lhs, rhs, |a, b| mask_of(a <= b))
    }
    pub fn greater_equal(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
        map2(lhs, rhs, |a, b| mask_of(a >= b))
    }

    pub fn sqrt(v: Vector4f) -> Vector4f {
        Vector4f(v.0.map(crate::math::scalar::sqrt))
    }

    pub fn select(mask: Vector4f, if_true: Vector4f, if_false: Vector4f) -> Vector4f {
        or(and_not(mask, if_false), and(if_true, mask))
    }

    pub fn any_true(mask: Vector4f) -> bool {
        mask.0.iter().any(|lane| lane.to_bits() & 0x8000_0000 != 0)
    }

    pub fn all_true(mask: Vector4f) -> bool {
        mask.0.iter().all(|lane| lane.to_bits() & 0x8000_0000 != 0)
    }

    /// `v2 + v0 * v1` with one rounding, lane by lane (`vfmaq_f32`).
    #[cfg(acl_fused_mul_add)]
    #[inline(always)]
    pub fn fused_mul_add(v0: Vector4f, v1: Vector4f, v2: Vector4f) -> Vector4f {
        let [a0, a1, a2, a3] = to_array(v0);
        let [b0, b1, b2, b3] = to_array(v1);
        let [c0, c1, c2, c3] = to_array(v2);
        let fma = crate::math::scalar::fused_mul_add;
        set(
            fma(a0, b0, c0),
            fma(a1, b1, c1),
            fma(a2, b2, c2),
            fma(a3, b3, c3),
        )
    }

    /// `v2 - v0 * v1` with one rounding, lane by lane (`vfmsq_f32`).
    #[cfg(acl_fused_mul_add)]
    #[inline(always)]
    pub fn fused_neg_mul_sub(v0: Vector4f, v1: Vector4f, v2: Vector4f) -> Vector4f {
        let [a0, a1, a2, a3] = to_array(v0);
        let [b0, b1, b2, b3] = to_array(v1);
        let [c0, c1, c2, c3] = to_array(v2);
        let fma = crate::math::scalar::fused_mul_add;
        set(
            fma(-a0, b0, c0),
            fma(-a1, b1, c1),
            fma(-a2, b2, c2),
            fma(-a3, b3, c3),
        )
    }
}

impl Vector4f {
    /// `vector_set(x, y, z, w)`
    #[inline(always)]
    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        imp::set(x, y, z, w)
    }

    /// `vector_set(value)`: all lanes to the same value.
    #[inline(always)]
    pub fn splat(value: f32) -> Self {
        imp::splat(value)
    }

    /// `vector_zero`: all lanes to 0.0.
    #[inline(always)]
    pub fn zero() -> Self {
        imp::splat(0.0)
    }

    /// A lane value from raw bits (for masks and sign bits).
    #[inline(always)]
    pub fn splat_bits(bits: u32) -> Self {
        imp::splat(f32::from_bits(bits))
    }

    /// `vector_load`: loads 4 floats; the pointer can be unaligned.
    ///
    /// # Safety
    /// `ptr` must be valid for reads of 16 bytes.
    #[inline(always)]
    pub unsafe fn load(ptr: *const u8) -> Self {
        #[cfg(acl_x86)]
        {
            // SAFETY: the caller guarantees 16 readable bytes.
            Self(unsafe { _mm_loadu_ps(ptr.cast::<f32>()) })
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: the caller guarantees 16 readable bytes.
            Self(unsafe { core::arch::aarch64::vld1q_f32(ptr.cast::<f32>()) })
        }
        #[cfg(acl_wasm_simd)]
        {
            // SAFETY: the caller guarantees 16 readable bytes; `v128_load` accepts any alignment.
            Self(unsafe { core::arch::wasm32::v128_load(ptr.cast::<core::arch::wasm32::v128>()) })
        }
        #[cfg(not(any(acl_x86, target_arch = "aarch64", acl_wasm_simd)))]
        {
            // SAFETY: the caller guarantees 16 readable bytes.
            Self(unsafe { ptr.cast::<[f32; 4]>().read_unaligned() })
        }
    }

    /// `vector_load3`: loads 3 floats, the w lane is 0.0.
    ///
    /// # Safety
    /// `ptr` must be valid for reads of 12 bytes.
    #[inline(always)]
    pub unsafe fn load3(ptr: *const u8) -> Self {
        // SAFETY: the caller guarantees 12 readable bytes.
        let [x, y, z] = unsafe { ptr.cast::<[f32; 3]>().read_unaligned() };
        Self::new(x, y, z, 0.0)
    }

    /// `vector_broadcast`: all lanes to the float at `ptr`.
    ///
    /// # Safety
    /// `ptr` must be valid for reads of 4 bytes.
    #[inline(always)]
    pub unsafe fn broadcast(ptr: *const u8) -> Self {
        // SAFETY: the caller guarantees 4 readable bytes.
        Self::splat(unsafe { ptr.cast::<f32>().read_unaligned() })
    }

    /// `vector_store`: writes the 4 floats, the pointer can be unaligned.
    ///
    /// # Safety
    /// `ptr` must be valid for writes of 16 bytes.
    #[inline(always)]
    pub unsafe fn store(self, ptr: *mut u8) {
        // SAFETY: the caller guarantees 16 writable bytes.
        unsafe { ptr.cast::<[f32; 4]>().write_unaligned(self.to_array()) };
    }

    /// The 4 lanes `[x, y, z, w]`.
    #[inline(always)]
    pub fn to_array(self) -> [f32; 4] {
        imp::to_array(self)
    }

    /// `vector_get_x`: returns the x component.
    #[inline(always)]
    pub fn x(self) -> f32 {
        #[cfg(acl_x86)]
        {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_cvtss_f32(self.0) }
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is part of the aarch64 baseline.
            unsafe { core::arch::aarch64::vgetq_lane_f32::<0>(self.0) }
        }
        #[cfg(acl_wasm_simd)]
        {
            core::arch::wasm32::f32x4_extract_lane::<0>(self.0)
        }
        #[cfg(not(any(acl_x86, target_arch = "aarch64", acl_wasm_simd)))]
        {
            self.0[0]
        }
    }

    /// `vector_get_y`: returns the y component.
    #[inline(always)]
    pub fn y(self) -> f32 {
        self.dup_y().x()
    }

    /// `vector_get_z`: returns the z component.
    #[inline(always)]
    pub fn z(self) -> f32 {
        self.dup_z().x()
    }

    /// `vector_get_w`: returns the w component.
    #[inline(always)]
    pub fn w(self) -> f32 {
        self.dup_w().x()
    }

    /// `vector_mul(v, s)`: multiplies each component by the same scalar.
    #[inline(always)]
    #[must_use]
    pub fn mul_scalar(self, rhs: f32) -> Self {
        imp::mul(self, Self::splat(rhs))
    }

    /// `vector_mul_add(v0, v1, v2)` = `(v0 * v1) + v2`: two roundings, or one in the ARM64 flavor
    /// (`vfmaq_f32`). All the operations are per component.
    #[inline(always)]
    #[must_use]
    pub fn mul_add(self, v1: Self, v2: Self) -> Self {
        #[cfg(acl_fused_mul_add)]
        {
            imp::fused_mul_add(self, v1, v2)
        }
        #[cfg(not(acl_fused_mul_add))]
        {
            imp::add(imp::mul(self, v1), v2)
        }
    }

    /// `vector_mul_add(v0, s1, v2)` = `(v0 * s1) + v2`, as [`Self::mul_add`].
    #[inline(always)]
    #[must_use]
    pub fn mul_add_scalar(self, s1: f32, v2: Self) -> Self {
        self.mul_add(Self::splat(s1), v2)
    }

    /// `vector_neg_mul_sub(v0, v1, v2)` = `v2 - (v0 * v1)`: two roundings, or one in the ARM64
    /// flavor (`vfmsq_f32`).
    /// This is mathematically equivalent to: `-((v0 * v1) - v2)`. All the operations are per
    /// component.
    #[inline(always)]
    #[must_use]
    pub fn neg_mul_sub(self, v1: Self, v2: Self) -> Self {
        #[cfg(acl_fused_mul_add)]
        {
            imp::fused_neg_mul_sub(self, v1, v2)
        }
        #[cfg(not(acl_fused_mul_add))]
        {
            imp::sub(v2, imp::mul(self, v1))
        }
    }

    /// `vector_neg_mul_sub(v0, s1, v2)` = `v2 - (v0 * s1)`, as [`Self::neg_mul_sub`].
    #[inline(always)]
    #[must_use]
    pub fn neg_mul_sub_scalar(self, s1: f32, v2: Self) -> Self {
        self.neg_mul_sub(Self::splat(s1), v2)
    }

    /// `rtm::vector_dot` outside of the SSE flavor: `(x + y) + (z + w)` on ARM64 (`vaddvq_f32`),
    /// `(x + z) + (y + w)` on 32-bit ARM (`vadd_f32` then `vpadd_f32`) and WASM, as the SSE code, and
    /// `((x + y) + z) + w` in the scalar code.
    #[cfg(not(acl_simd = "sse"))]
    #[inline(always)]
    pub fn dot(self, rhs: Self) -> f32 {
        let [x, y, z, w] = imp::mul(self, rhs).to_array();
        #[cfg(acl_simd = "neon64")]
        {
            (x + y) + (z + w)
        }
        #[cfg(any(acl_simd = "neon", acl_simd = "wasm"))]
        {
            (x + z) + (y + w)
        }
        #[cfg(acl_simd = "scalar")]
        {
            ((x + y) + z) + w
        }
    }

    /// `vector_lerp(start, end, alpha)` = `(end * alpha) + (start - (start * alpha))`.
    ///
    /// The formula used is: `((1.0 - alpha) * start) + (alpha * end)`. Interpolation is per
    /// component, stable and will return `start` when `alpha` is 0.0 and `end` when it is 1.0. This
    /// is the same instruction count when FMA is present but it might be slightly slower due to the
    /// extra multiplication compared to: `start + (alpha * (end - start))`.
    #[inline(always)]
    pub fn lerp(start: Self, end: Self, alpha: f32) -> Self {
        end.mul_add_scalar(alpha, start.neg_mul_sub_scalar(alpha, start))
    }

    /// `vector_lerp(start, end, alpha_v)`: as [`Self::lerp`], with one alpha per component.
    #[inline(always)]
    pub fn lerp_v(start: Self, end: Self, alpha: Self) -> Self {
        end.mul_add(alpha, start.neg_mul_sub(alpha, start))
    }

    /// `vector_sqrt`: per component square root.
    #[inline(always)]
    #[must_use]
    pub fn sqrt(self) -> Self {
        imp::sqrt(self)
    }

    /// `vector_abs`: per component absolute value, clears the sign bits.
    #[inline(always)]
    #[must_use]
    pub fn abs(self) -> Self {
        imp::and(self, Self::splat_bits(0x7FFF_FFFF))
    }

    /// `vector_and`: bitwise AND.
    #[inline(always)]
    #[must_use]
    pub fn and(self, rhs: Self) -> Self {
        imp::and(self, rhs)
    }

    /// Bitwise OR.
    #[inline(always)]
    #[must_use]
    pub fn or(self, rhs: Self) -> Self {
        imp::or(self, rhs)
    }

    /// `vector_xor`: bitwise XOR.
    #[inline(always)]
    #[must_use]
    pub fn xor(self, rhs: Self) -> Self {
        imp::xor(self, rhs)
    }

    /// `!self & rhs`
    #[inline(always)]
    #[must_use]
    pub fn and_not(self, rhs: Self) -> Self {
        imp::and_not(self, rhs)
    }

    /// `vector_equal`: returns per component ~0 if equal, otherwise 0: `==`.
    #[inline(always)]
    #[must_use]
    pub fn equal(self, rhs: Self) -> Self {
        imp::equal(self, rhs)
    }

    /// `vector_not_equal`: returns per component ~0 if not equal, otherwise 0: `!=`.
    #[inline(always)]
    #[must_use]
    pub fn not_equal(self, rhs: Self) -> Self {
        imp::not_equal(self, rhs)
    }

    /// `vector_less_than`: returns per component ~0 if less than, otherwise 0: `<`.
    #[inline(always)]
    #[must_use]
    pub fn less_than(self, rhs: Self) -> Self {
        imp::less_than(self, rhs)
    }

    /// `vector_less_equal`: returns per component ~0 if less equal, otherwise 0: `<=`.
    #[inline(always)]
    #[must_use]
    pub fn less_equal(self, rhs: Self) -> Self {
        imp::less_equal(self, rhs)
    }

    /// `vector_greater_equal`: returns per component ~0 if greater equal, otherwise 0: `>=`.
    #[inline(always)]
    #[must_use]
    pub fn greater_equal(self, rhs: Self) -> Self {
        imp::greater_equal(self, rhs)
    }

    /// `vector_select(mask, if_true, if_false)`: per component selection depending on the mask,
    /// `mask != 0 ? if_true : if_false`.
    #[inline(always)]
    pub fn select(mask: Self, if_true: Self, if_false: Self) -> Self {
        imp::select(mask, if_true, if_false)
    }

    /// `mask_any_true`: returns true if any of the 4 lanes is true, otherwise false.
    #[inline(always)]
    pub fn mask_any_true(self) -> bool {
        imp::any_true(self)
    }

    /// `mask_all_true`: returns true if all 4 lanes are true, otherwise false.
    #[inline(always)]
    pub fn mask_all_true(self) -> bool {
        imp::all_true(self)
    }

    /// `mask_not`: flips every bit of the mask.
    #[inline(always)]
    #[must_use]
    pub fn mask_not(self) -> Self {
        imp::xor(self, Self::splat_bits(0xFFFF_FFFF))
    }

    /// `vector_mix<X, Y, Z, W>(a, b)` where X and Y read `a` and Z and W read `b`, as `_mm_shuffle_ps`.
    #[inline(always)]
    pub fn shuffle<const IMM: i32>(a: Self, b: Self) -> Self {
        #[cfg(acl_x86)]
        {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            Self(unsafe { _mm_shuffle_ps::<IMM>(a.0, b.0) })
        }
        #[cfg(not(acl_x86))]
        {
            let lane = |v: Self, index: i32| {
                let [lane0, lane1, lane2, lane3] = v.to_array();
                match index & 3 {
                    0 => lane0,
                    1 => lane1,
                    2 => lane2,
                    _ => lane3,
                }
            };
            Self::new(
                lane(a, IMM),
                lane(a, IMM >> 2),
                lane(b, IMM >> 4),
                lane(b, IMM >> 6),
            )
        }
    }

    /// `vector_dup_x`: replicates the x component in all lanes.
    #[inline(always)]
    #[must_use]
    pub fn dup_x(self) -> Self {
        Self::shuffle::<0x00>(self, self)
    }

    /// `vector_dup_y`: replicates the y component in all lanes.
    #[inline(always)]
    #[must_use]
    pub fn dup_y(self) -> Self {
        Self::shuffle::<0x55>(self, self)
    }

    /// `vector_dup_z`: replicates the z component in all lanes.
    #[inline(always)]
    #[must_use]
    pub fn dup_z(self) -> Self {
        Self::shuffle::<0xAA>(self, self)
    }

    /// `vector_dup_w`: replicates the w component in all lanes.
    #[inline(always)]
    #[must_use]
    pub fn dup_w(self) -> Self {
        Self::shuffle::<0xFF>(self, self)
    }

    /// `vector_round_symmetric`: rounds half away from zero.
    /// `1.5` gives `2.0`, `1.2` gives `1.0`, `-1.5` gives `-2.0`, `-1.2` gives `-1.0`.
    ///
    /// We do not add a bias of 0.5 and truncate because the addition rounds: 0.49999997 + 0.5 is
    /// 1.0 and 8388609.0 + 0.5 is 8388610.0. Instead, we truncate and look at the fractional part,
    /// both are exact.
    #[inline(always)]
    #[must_use]
    pub fn round_symmetric(self) -> Self {
        #[cfg(all(acl_x86, target_feature = "sse4.1"))]
        {
            use crate::math::arch::{
                _MM_FROUND_NO_EXC, _MM_FROUND_TO_ZERO, _mm_add_ps, _mm_cmpge_ps, _mm_round_ps,
                _mm_set_ps1, _mm_sub_ps,
            };
            // SAFETY: the `sse4.1` target feature is enabled at compile time.
            unsafe {
                let sign_mask = _mm_set_ps1(-0.0);
                let sign = _mm_and_ps(self.0, sign_mask);
                let integer_part =
                    _mm_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(self.0);
                // The fractional part is exact. With an infinity, it is NaN and the comparison is
                // false.
                let abs_fraction = _mm_andnot_ps(sign_mask, _mm_sub_ps(self.0, integer_part));
                let is_fraction_half_or_more = _mm_cmpge_ps(abs_fraction, _mm_set_ps1(0.5));
                // The bias is 1.0 with the sign of the input if the fractional part is a half or
                // more, otherwise it is 0.0
                let bias = _mm_and_ps(is_fraction_half_or_more, _mm_or_ps(sign, _mm_set_ps1(1.0)));
                let result = _mm_add_ps(integer_part, bias);
                // Keep the sign of the input when the result is zero
                Self(_mm_or_ps(result, sign))
            }
        }
        #[cfg(not(all(acl_x86, target_feature = "sse4.1")))]
        {
            let [x, y, z, w] = self.to_array();
            let round = super::scalar::round;
            Self::new(round(x), round(y), round(z), round(w))
        }
    }
}

/// `RTM_MATRIXF_TRANSPOSE_4X4`: transposes a 4x4 matrix, rows to columns.
#[inline(always)]
pub fn transpose_4x4(r0: Vector4f, r1: Vector4f, r2: Vector4f, r3: Vector4f) -> [Vector4f; 4] {
    #[cfg(acl_x86)]
    {
        // SAFETY: SSE2 is part of the x86_64 baseline.
        unsafe {
            let tmp0 = _mm_unpacklo_ps(r0.0, r1.0);
            let tmp1 = _mm_unpacklo_ps(r2.0, r3.0);
            let tmp2 = _mm_unpackhi_ps(r0.0, r1.0);
            let tmp3 = _mm_unpackhi_ps(r2.0, r3.0);
            [
                Vector4f(_mm_movelh_ps(tmp0, tmp1)),
                Vector4f(_mm_movehl_ps(tmp1, tmp0)),
                Vector4f(_mm_movelh_ps(tmp2, tmp3)),
                Vector4f(_mm_movehl_ps(tmp3, tmp2)),
            ]
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vzip1q_f32, vzip2q_f32};
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe {
            let x0x2y0y2 = vzip1q_f32(r0.0, r2.0);
            let z0z2w0w2 = vzip2q_f32(r0.0, r2.0);
            let x1x3y1y3 = vzip1q_f32(r1.0, r3.0);
            let z1z3w1w3 = vzip2q_f32(r1.0, r3.0);
            [
                Vector4f(vzip1q_f32(x0x2y0y2, x1x3y1y3)),
                Vector4f(vzip2q_f32(x0x2y0y2, x1x3y1y3)),
                Vector4f(vzip1q_f32(z0z2w0w2, z1z3w1w3)),
                Vector4f(vzip2q_f32(z0z2w0w2, z1z3w1w3)),
            ]
        }
    }
    #[cfg(acl_wasm_simd)]
    {
        use core::arch::wasm32::i32x4_shuffle;
        let x0y0x1y1 = i32x4_shuffle::<0, 1, 4, 5>(r0.0, r1.0);
        let z0w0z1w1 = i32x4_shuffle::<2, 3, 6, 7>(r0.0, r1.0);
        let x2y2x3y3 = i32x4_shuffle::<0, 1, 4, 5>(r2.0, r3.0);
        let z2w2z3w3 = i32x4_shuffle::<2, 3, 6, 7>(r2.0, r3.0);
        [
            Vector4f(i32x4_shuffle::<0, 2, 4, 6>(x0y0x1y1, x2y2x3y3)),
            Vector4f(i32x4_shuffle::<1, 3, 5, 7>(x0y0x1y1, x2y2x3y3)),
            Vector4f(i32x4_shuffle::<0, 2, 4, 6>(z0w0z1w1, z2w2z3w3)),
            Vector4f(i32x4_shuffle::<1, 3, 5, 7>(z0w0z1w1, z2w2z3w3)),
        ]
    }
    #[cfg(not(any(acl_x86, target_arch = "aarch64", acl_wasm_simd)))]
    {
        let [a0, a1, a2, a3] = r0.to_array();
        let [b0, b1, b2, b3] = r1.to_array();
        let [c0, c1, c2, c3] = r2.to_array();
        let [d0, d1, d2, d3] = r3.to_array();
        [
            Vector4f::new(a0, b0, c0, d0),
            Vector4f::new(a1, b1, c1, d1),
            Vector4f::new(a2, b2, c2, d2),
            Vector4f::new(a3, b3, c3, d3),
        ]
    }
}

// Arithmetic operators, as RTM's `vector_add`, `vector_sub`, `vector_mul`, `vector_div` and `vector_neg`.

impl core::ops::Add for Vector4f {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        imp::add(self, rhs)
    }
}

impl core::ops::Sub for Vector4f {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        imp::sub(self, rhs)
    }
}

impl core::ops::Mul for Vector4f {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        imp::mul(self, rhs)
    }
}

impl core::ops::Div for Vector4f {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        imp::div(self, rhs)
    }
}

impl core::ops::Neg for Vector4f {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        imp::xor(self, Self::splat_bits(0x8000_0000))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn arithmetic_matches_scalar_order() {
        let a = Vector4f::new(1.0, -2.0, 3.5, 0.25);
        let b = Vector4f::new(0.5, 4.0, -1.0, 8.0);
        let c = Vector4f::new(10.0, 20.0, 30.0, 40.0);
        assert_eq!((a + b).to_array(), [1.5, 2.0, 2.5, 8.25]);
        assert_eq!((a * b).to_array(), [0.5, -8.0, -3.5, 2.0]);
        assert_eq!(a.mul_add(b, c).to_array(), [10.5, 12.0, 26.5, 42.0]);
        assert_eq!(a.neg_mul_sub(b, c).to_array(), [9.5, 28.0, 33.5, 38.0]);
        assert_eq!(a.abs().to_array(), [1.0, 2.0, 3.5, 0.25]);
        assert_eq!(a.dup_z().to_array(), [3.5; 4]);
        assert_eq!((a.x(), a.y(), a.z(), a.w()), (1.0, -2.0, 3.5, 0.25));
    }

    #[test]
    fn lerp_uses_rtm_formula() {
        let start = Vector4f::new(1.0, 2.0, 3.0, 4.0);
        let end = Vector4f::new(5.0, 6.0, 7.0, 8.0);
        let alpha = 0.3_f32;
        let expected: Vec<f32> = [(1.0_f32, 5.0_f32), (2.0, 6.0), (3.0, 7.0), (4.0, 8.0)]
            .iter()
            .map(|&(s, e)| (e * alpha) + (s - (s * alpha)))
            .collect();
        assert_eq!(
            Vector4f::lerp(start, end, alpha).to_array().to_vec(),
            expected
        );
    }

    #[test]
    fn select_and_masks() {
        let a = Vector4f::new(1.0, 2.0, 3.0, 4.0);
        let b = Vector4f::new(4.0, 2.0, 1.0, 5.0);
        let mask = a.less_than(b);
        assert!(mask.mask_any_true());
        assert!(!mask.mask_all_true());
        assert_eq!(
            Vector4f::select(mask, a, b).to_array(),
            [1.0, 2.0, 1.0, 4.0]
        );
    }

    #[test]
    fn round_symmetric_rounds_half_away_from_zero() {
        let v = Vector4f::new(-2.5, -0.4, 0.5, 1.49);
        assert_eq!(v.round_symmetric().to_array(), [-3.0, -0.0, 1.0, 1.0]);
    }

    #[test]
    fn transpose() {
        let rows = [
            Vector4f::new(0.0, 1.0, 2.0, 3.0),
            Vector4f::new(4.0, 5.0, 6.0, 7.0),
            Vector4f::new(8.0, 9.0, 10.0, 11.0),
            Vector4f::new(12.0, 13.0, 14.0, 15.0),
        ];
        let [c0, c1, c2, c3] = transpose_4x4(rows[0], rows[1], rows[2], rows[3]);
        assert_eq!(c0.to_array(), [0.0, 4.0, 8.0, 12.0]);
        assert_eq!(c1.to_array(), [1.0, 5.0, 9.0, 13.0]);
        assert_eq!(c2.to_array(), [2.0, 6.0, 10.0, 14.0]);
        assert_eq!(c3.to_array(), [3.0, 7.0, 11.0, 15.0]);
    }
}
