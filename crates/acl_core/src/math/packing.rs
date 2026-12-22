// Rust translation of Realtime Math (RTM) and the Animation Compression Library (ACL).
// Copyright (c) 2018 Nicholas Frechette & Realtime Math contributors
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The unpacking functions of `acl/math/vector4_packing.h` and `acl/math/scalar_packing.h` that
//! decompression uses.
//!
//! Animated samples are packed big endian at arbitrary bit offsets. The functions read whole
//! 16 byte (or 8 byte) blocks with unaligned loads, exactly like the C++ code, so the buffer needs
//! the 15 bytes of padding that the compressor writes after the animated data.
//!
//! With SSE4.1 (part of x86-64-v2) and on ARM64 the code uses the same intrinsics as the C++ code.
//! Otherwise a scalar version produces the same values.
#![cfg_attr(
    any(all(acl_x86, target_feature = "sse4.1"), acl_wasm_simd),
    expect(
        clippy::cast_ptr_alignment,
        reason = "every cast pointer is read with read_unaligned, _mm_loadu_*, _mm_loadl_epi64 or a WASM load, which accept any alignment"
    )
)]
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "hot path: bounds-checked access costs measurable speed against the C++ library; indices come from the clip layout"
)]

#[cfg(all(acl_x86, target_feature = "sse4.1"))]
use crate::math::arch::{
    __m128i, _mm_blend_epi16, _mm_blendv_ps, _mm_castsi128_ps, _mm_cvtepi32_ps, _mm_cvtepu8_epi16,
    _mm_cvtepu8_epi32, _mm_cvtepu16_epi32, _mm_cvtsi32_si128, _mm_load_ps, _mm_loadl_epi64,
    _mm_loadu_si128, _mm_mul_ps, _mm_set_epi64x, _mm_set_ps1, _mm_set1_epi64x, _mm_setr_epi32,
    _mm_shuffle_epi8, _mm_shuffle_epi32, _mm_shuffle_ps, _mm_shufflelo_epi16, _mm_sll_epi32,
    _mm_sll_epi64, _mm_srl_epi32, _mm_srli_epi64, _mm_unpacklo_epi64,
};

use super::vector4f::Vector4f;

/// `1.0F / 255.0F`. Unpacking multiplies with the inverse of the largest value, which is faster than
/// a division.
pub const INV_U8_MAX: f32 = 1.0 / 255.0;
/// `1.0F / 65535.0F`
pub const INV_U16_MAX: f32 = 1.0 / 65535.0;

/// The inverse of the largest value that fits in `num_bits` (0 to 23) bits.
#[inline(always)]
const fn inv_max_value(num_bits: u32) -> f32 {
    if num_bits == 0 {
        1.0
    } else {
        1.0 / ((1_u32 << num_bits) - 1) as f32
    }
}

/// [`inv_max_value`] of each number of bits: a load is much cheaper than a division.
#[cfg(not(all(acl_x86, target_feature = "sse4.1")))]
static INV_MAX_VALUES: [f32; 32] = {
    let mut table = [1.0; 32];
    let mut num_bits = 0;
    while num_bits < 32 {
        table[num_bits as usize] = inv_max_value(num_bits);
        num_bits += 1;
    }
    table
};

/// `NEONConstants_t` of `unpack_vector3_uXX_unsafe`: the inverse of the largest value, the shift
/// offsets of x, y, z, and the number of bits to shift right (negative, for `vshlq_u64`).
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
#[repr(C, align(8))]
struct NeonConstants {
    max_value: f32,
    shift_offsets: [u8; 3],
    shift_num_bits: i8,
}

/// The entries take 8 * 32 = 256 bytes, of which the 24 that C++ has are in use (3 cache lines).
/// Aligned to 256 bytes to avoid straddling over a page boundary.
#[cfg(target_arch = "aarch64")]
#[repr(C, align(256))]
struct NeonConstantsTable([NeonConstants; 32]);

#[cfg(target_arch = "aarch64")]
static NEON_CONSTANTS: NeonConstantsTable = {
    let mut table = [NeonConstants {
        max_value: 1.0,
        shift_offsets: [0; 3],
        shift_num_bits: 0,
    }; 32];
    let mut num_bits = 0;
    while num_bits < 32 {
        table[num_bits as usize] = NeonConstants {
            max_value: inv_max_value(num_bits),
            shift_offsets: [0, num_bits as u8, ((num_bits % 16) * 2) as u8],
            shift_num_bits: -(64 - num_bits as i8),
        };
        num_bits += 1;
    }
    NeonConstantsTable(table)
};

/// `SSEConstants_t` of `unpack_vector3_uXX_unsafe`: shift offsets of x, y, z, the number of bits to
/// shift right, and the inverse of the largest value. The C++ table has 24 entries; `unpack_vector3_mixed_unsafe`
/// can read entry 32 whose value it discards. Here the table has 33 entries so that read stays in bounds.
///
/// The entries in use take 8 * 24 = 192 bytes (3 cache lines). The table is aligned to 256 bytes to
/// avoid straddling over a page boundary.
#[cfg(all(acl_x86, target_feature = "sse4.1"))]
#[repr(C, align(256))]
struct PackedConstants([[u8; 8]; 33]);

#[cfg(all(acl_x86, target_feature = "sse4.1"))]
static PACKED_CONSTANTS: PackedConstants = {
    let mut table = [[0_u8; 8]; 33];
    let mut num_bits = 0_u32;
    while num_bits < 24 {
        let max_value = inv_max_value(num_bits).to_bits().to_le_bytes();
        table[num_bits as usize] = [
            0,
            num_bits as u8,
            ((num_bits % 16) * 2) as u8,
            (32 - num_bits) as u8,
            max_value[0],
            max_value[1],
            max_value[2],
            max_value[3],
        ];
        num_bits += 1;
    }
    PackedConstants(table)
};

/// `PackedTableEntry` of `unpack_scalarf_uXX_unsafe`: the inverse of the largest value and the mask.
struct ScalarConstant {
    max_value: f32,
    mask: u32,
}

static SCALAR_CONSTANTS: [ScalarConstant; 24] = {
    let mut table = [const {
        ScalarConstant {
            max_value: 0.0,
            mask: 0,
        }
    }; 24];
    let mut num_bits = 0_u32;
    while num_bits < 24 {
        table[num_bits as usize] = ScalarConstant {
            max_value: inv_max_value(num_bits),
            mask: (1_u32 << num_bits) - 1,
        };
        num_bits += 1;
    }
    table
};

/// `k_swizzle_masks_z`, indexed by `num_bits >> 4`. C++ has two entries and reads past them with the 32 bits of
/// raw floats (index 2), whose lossy lanes are then discarded. The third entry keeps that read in bounds.
#[cfg(all(acl_x86, target_feature = "sse4.1"))]
static SWIZZLE_MASKS_Z: [u64; 3] = [
    0x0001_0203_0405_0607,
    0x0405_0607_0809_1011,
    0x0405_0607_0809_1011,
];

/// `k_sse_selection_masks`
#[cfg(all(acl_x86, target_feature = "sse4.1"))]
#[repr(C, align(16))]
struct SelectionMasks([[u32; 4]; 2]);

#[cfg(all(acl_x86, target_feature = "sse4.1"))]
static SSE_SELECTION_MASKS: SelectionMasks = SelectionMasks([[0; 4], [0xFFFF_FFFF; 4]]);

/// Loads 8 bytes and reverses them.
#[inline(always)]
const unsafe fn load_u64_be(ptr: *const u8) -> u64 {
    // SAFETY: the caller guarantees 8 readable bytes.
    u64::from_be_bytes(unsafe { ptr.cast::<[u8; 8]>().read_unaligned() })
}

/// Loads 4 bytes and reverses them.
#[inline(always)]
const unsafe fn load_u32_be(ptr: *const u8) -> u32 {
    // SAFETY: the caller guarantees 4 readable bytes.
    u32::from_be_bytes(unsafe { ptr.cast::<[u8; 4]>().read_unaligned() })
}

/// Reads the 32 bits at `bit_offset` as a raw float (`unpack_scalarf_32_unsafe` core).
#[inline(always)]
const unsafe fn read_raw_u32(data: *const u8, bit_offset: u32) -> u32 {
    let byte_offset = (bit_offset / 8) as usize;
    let shift_offset = bit_offset % 8;
    // SAFETY: the caller guarantees 8 readable bytes at the byte offset.
    let value = unsafe { load_u64_be(data.add(byte_offset)) };
    // Shift left to truncate the extra leading bits, then shift right to bring the value to the
    // bottom
    ((value << shift_offset) >> 32) as u32
}

/// `[x, y]` in a 64-bit register, built with integer instructions as in C++: `Vector4f::new` goes
/// through memory.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn create_u32x2(x: u32, y: u32) -> core::arch::aarch64::uint32x2_t {
    // SAFETY: NEON is part of the aarch64 baseline.
    unsafe { core::arch::aarch64::vcreate_u32(u64::from(x) | (u64::from(y) << 32)) }
}

/// `unpack_vector4_128_unsafe`: 4 raw floats at a bit offset.
///
/// # Safety
/// `vector_data` must be valid for reads of 24 bytes past `bit_offset / 8`.
#[inline(always)]
pub unsafe fn unpack_vector4_128_unsafe(vector_data: *const u8, bit_offset: u32) -> Vector4f {
    #[cfg(acl_wasm_simd)]
    {
        use core::arch::wasm32::{
            i8x16_shuffle, i32x4_shuffle, i64x2_shl, v128, v128_load, v128_load64_zero,
        };
        let shift_offset = bit_offset % 8;
        // Load 16 bytes, and 8 more bytes for the W component
        // SAFETY: the caller guarantees 24 readable bytes.
        let (raw_bytes0, raw_bytes1) = unsafe {
            let data = vector_data.add((bit_offset / 8) as usize);
            (
                v128_load(data.cast::<v128>()),
                v128_load64_zero(data.add(12).cast::<u64>()),
            )
        };
        // Select the 8 bytes of each component and reverse them (WASM has no byte swap instruction)
        let xy = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7, 6, 5, 4>(
            raw_bytes0, raw_bytes0,
        );
        let zw = i8x16_shuffle::<15, 14, 13, 12, 11, 10, 9, 8, 23, 22, 21, 20, 19, 18, 17, 16>(
            raw_bytes0, raw_bytes1,
        );
        // Shift out the extra bits
        let xy = i64x2_shl(xy, shift_offset);
        let zw = i64x2_shl(zw, shift_offset);
        // As u64, we have: {x, y}, {z, w}, but when we cast to u32, we get: {_, x, _, y}, {_, z, _, w}
        Vector4f(i32x4_shuffle::<1, 3, 5, 7>(xy, zw))
    }
    #[cfg(not(acl_wasm_simd))]
    // SAFETY: the caller guarantees the reads are in bounds.
    unsafe {
        let x = read_raw_u32(vector_data, bit_offset);
        let y = read_raw_u32(vector_data.add(4), bit_offset);
        let z = read_raw_u32(vector_data.add(8), bit_offset);
        let w = read_raw_u32(vector_data.add(12), bit_offset);
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{vcombine_u32, vreinterpretq_f32_u32};
            Vector4f(vreinterpretq_f32_u32(vcombine_u32(
                create_u32x2(x, y),
                create_u32x2(z, w),
            )))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Vector4f::new(
                f32::from_bits(x),
                f32::from_bits(y),
                f32::from_bits(z),
                f32::from_bits(w),
            )
        }
    }
}

/// `unpack_vector3_96_unsafe`: 3 raw floats at a bit offset. The w component holds z.
///
/// # Safety
/// `vector_data` must be valid for reads of 16 bytes past `bit_offset / 8`.
#[inline(always)]
pub unsafe fn unpack_vector3_96_unsafe(vector_data: *const u8, bit_offset: u32) -> Vector4f {
    #[cfg(all(acl_x86, target_feature = "sse4.1"))]
    {
        // SAFETY: the caller guarantees 16 readable bytes; SSSE3 is enabled with SSE4.1.
        unsafe {
            let byte_offset = (bit_offset / 8) as usize;
            let shift_offset = bit_offset % 8;
            // Load 16 bytes
            // [0,1,2,3,4,5,6,7], [8,9,10,11,12,13,14,15]
            let raw_bytes = _mm_loadu_si128(vector_data.add(byte_offset).cast::<__m128i>());
            // Reverse the bytes in each 64-bit lane
            // [7,6,5,4,3,2,1,0], [15,14,13,12,11,10,9,8]
            let byte_swap_mask = _mm_setr_epi32(0x0405_0607, 0x0001_0203, 0x0c0d_0e0f, 0x0809_0a0b);
            let rev_raw_bytes = _mm_shuffle_epi8(raw_bytes, byte_swap_mask);
            // Select each component and combine our pairs
            // [7,6,5,4,3,2,1,0], [11,10,9,8,7,6,5,4]
            // [15,14,13,12,11,10,9,8], [15,14,13,12,11,10,9,8]
            let mut xy = _mm_shuffle_epi32::<0x34>(rev_raw_bytes); // _MM_SHUFFLE(0, 3, 1, 0)
            let mut zw = _mm_shuffle_epi32::<0xEE>(rev_raw_bytes); // _MM_SHUFFLE(3, 2, 3, 2)
            // Shift out the extra bits
            let shift_offset_s64 = _mm_set1_epi64x(i64::from(shift_offset));
            xy = _mm_sll_epi64(xy, shift_offset_s64);
            zw = _mm_sll_epi64(zw, shift_offset_s64);
            // Combine our result and cast
            // As u64, we have: {x, y}, but when we cast to u32, we get: {_, x, _, y}
            Vector4f(_mm_shuffle_ps::<0xDD>(
                _mm_castsi128_ps(xy),
                _mm_castsi128_ps(zw),
            )) // _MM_SHUFFLE(3, 1, 3, 1)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vcombine_u64, vdupq_n_s64, vextq_u8, vget_high_u64, vget_low_u64, vld1q_u8,
            vreinterpretq_f32_u32, vreinterpretq_u32_u64, vreinterpretq_u64_u8, vrev64q_u8,
            vshlq_u64, vuzp2q_u32,
        };
        // SAFETY: the caller guarantees 16 readable bytes; NEON is part of the aarch64 baseline.
        unsafe {
            // Same principle as `unpack_vector3_uxx_neon`, see the comments there
            // 32: {[0,39], [32,71], [64,103]} = {[0,1,2,3,4], [4,5,6,7,8], [8,9,10,11,12]}
            // Notice that X and Z start at their natural offset
            let byte_offset = (bit_offset / 8) as usize;
            let shift_offset = vdupq_n_s64(i64::from(bit_offset % 8));
            // Load 16 bytes
            // [0,1,2,3,4,5,6,7], [8,9,10,11,12,13,14,15]
            let raw_bytes = vld1q_u8(vector_data.add(byte_offset));
            // [7,6,5,4,3,2,1,0], [15,14,13,12,11,10,9,8]
            let xz = vrev64q_u8(raw_bytes);
            // [11,10,9,8,7,6,5,4], _
            let y_ = vextq_u8::<12>(xz, xz);
            // Combine our pairs
            let xz = vreinterpretq_u64_u8(xz);
            let xy = vcombine_u64(vget_low_u64(xz), vget_low_u64(vreinterpretq_u64_u8(y_)));
            let zz = vcombine_u64(vget_high_u64(xz), vget_high_u64(xz));
            // Shift out the extra bits
            let xy = vshlq_u64(xy, shift_offset);
            let zz = vshlq_u64(zz, shift_offset);
            // Combine our result and cast
            // As u64, we have: {x, y}, but when we cast to u32, we get: {_, x, _, y}
            let xyzz = vuzp2q_u32(vreinterpretq_u32_u64(xy), vreinterpretq_u32_u64(zz));
            Vector4f(vreinterpretq_f32_u32(xyzz))
        }
    }
    #[cfg(acl_wasm_simd)]
    {
        use core::arch::wasm32::{i8x16_shuffle, i32x4_shuffle, i64x2_shl, v128, v128_load};
        let shift_offset = bit_offset % 8;
        // SAFETY: the caller guarantees 16 readable bytes.
        let raw_bytes =
            unsafe { v128_load(vector_data.add((bit_offset / 8) as usize).cast::<v128>()) };
        // Select the 8 bytes of each component and reverse them (WASM has no byte swap instruction)
        let xy =
            i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7, 6, 5, 4>(raw_bytes, raw_bytes);
        let zz = i8x16_shuffle::<15, 14, 13, 12, 11, 10, 9, 8, 15, 14, 13, 12, 11, 10, 9, 8>(
            raw_bytes, raw_bytes,
        );
        // Shift out the extra bits
        let xy = i64x2_shl(xy, shift_offset);
        let zz = i64x2_shl(zz, shift_offset);
        // As u64, we have: {x, y}, but when we cast to u32, we get: {_, x, _, y}
        Vector4f(i32x4_shuffle::<1, 3, 5, 7>(xy, zz))
    }
    #[cfg(not(any(
        all(acl_x86, target_feature = "sse4.1"),
        target_arch = "aarch64",
        acl_wasm_simd
    )))]
    {
        // SAFETY: the caller guarantees the reads are in bounds.
        unsafe {
            let x = f32::from_bits(read_raw_u32(vector_data, bit_offset));
            let y = f32::from_bits(read_raw_u32(vector_data.add(4), bit_offset));
            let z = f32::from_bits(read_raw_u32(vector_data.add(8), bit_offset));
            Vector4f::new(x, y, z, z)
        }
    }
}

/// `unpack_vector3_uXX_unsafe`: 3 normalized unsigned values of `num_bits` (1 to 23) bits each.
/// The w component is unspecified.
///
/// # Safety
/// `vector_data` must be valid for reads of 16 bytes past `bit_offset / 8`.
#[inline(always)]
pub unsafe fn unpack_vector3_uxx_unsafe(
    num_bits: u32,
    vector_data: *const u8,
    bit_offset: u32,
) -> Vector4f {
    #[cfg(all(acl_x86, target_feature = "sse4.1"))]
    {
        // SAFETY: the caller guarantees 16 readable bytes.
        unsafe { unpack_vector3_uxx_sse(num_bits, vector_data, bit_offset).0 }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the caller guarantees 16 readable bytes.
        unsafe { unpack_vector3_uxx_neon(num_bits, vector_data, bit_offset) }
    }
    #[cfg(acl_wasm_simd)]
    {
        use core::arch::wasm32::{
            f32x4_convert_i32x4, f32x4_mul, f32x4_splat, i8x16_shuffle, i32x4_shuffle, i64x2_shl,
            u32x4_shr, v128_load64_lane, v128_load64_zero,
        };
        // WASM SIMD shifts each lane by the same amount, thus we cannot shift each component with
        // a single shift. X and Y live within the first 8 bytes: they use at most
        // 7 + 23 + 23 = 53 bits. Z lives within the 8 bytes that start with its first byte: it uses
        // at most 7 + 7 + 23 = 37 bits.
        let shift_offset = bit_offset % 8;
        let z_bit_offset = num_bits * 2;
        // SAFETY: the caller guarantees the reads are in bounds and `num_bits` is below 32.
        let (raw_bytes, inv_max_value) = unsafe {
            let data = vector_data.add((bit_offset / 8) as usize);
            let xy = v128_load64_zero(data.cast::<u64>());
            let z_data = data.add((z_bit_offset / 8) as usize);
            (
                v128_load64_lane::<1>(xy, z_data.cast::<u64>()),
                *INV_MAX_VALUES.get_unchecked(num_bits as usize),
            )
        };
        // Reverse the bytes in each 64-bit lane (WASM has no byte swap instruction)
        let rev_raw_bytes = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(
            raw_bytes, raw_bytes,
        );
        // Shift left to truncate the extra leading bits of each component
        let x64 = i64x2_shl(rev_raw_bytes, shift_offset);
        let y64 = i64x2_shl(rev_raw_bytes, shift_offset + num_bits);
        let z64 = i64x2_shl(rev_raw_bytes, shift_offset + (z_bit_offset % 8));
        // Each component is in the high 32 bits of its 64-bit lane
        // As u32, we have: {_, x, _, _}, {_, y, _, _}, {_, _, _, z}
        let xy32 = i32x4_shuffle::<1, 5, 1, 5>(x64, y64);
        let xyz32 = i32x4_shuffle::<0, 1, 7, 7>(xy32, z64);
        // Shift right to bring each component to the bottom, convert to float and re-scale
        let xyz32 = u32x4_shr(xyz32, 32 - num_bits);
        Vector4f(f32x4_mul(
            f32x4_convert_i32x4(xyz32),
            f32x4_splat(inv_max_value),
        ))
    }
    #[cfg(not(any(
        all(acl_x86, target_feature = "sse4.1"),
        target_arch = "aarch64",
        acl_wasm_simd
    )))]
    {
        // SAFETY: the caller guarantees the reads are in bounds.
        unsafe { unpack_vector3_uxx_scalar(num_bits, vector_data, bit_offset) }
    }
}

/// The lossy unpacking shared by `unpack_vector3_uXX_unsafe` and `unpack_vector3_mixed_unsafe`.
/// Also returns the byte swapped raw bytes and the base bit offset for the mixed version.
#[cfg(all(acl_x86, target_feature = "sse4.1"))]
#[inline(always)]
unsafe fn unpack_vector3_uxx_sse(
    num_bits: u32,
    vector_data: *const u8,
    bit_offset: u32,
) -> (Vector4f, __m128i, __m128i) {
    // SAFETY: the caller guarantees 16 readable bytes; the table reads are in bounds because
    // `num_bits` is at most 32 and both tables are large enough.
    unsafe {
        let byte_offset = (bit_offset / 8) as usize;
        let base_bit_offset = bit_offset % 8;
        // Load 16 bytes
        // [0,1,2,3,4,5,6,7], [8,9,10,11,12,13,14,15]
        let raw_bytes = _mm_loadu_si128(vector_data.add(byte_offset).cast::<__m128i>());
        // Reverse the bytes in each 64-bit lane
        // [7,6,5,4,3,2,1,0], [15,14,13,12,11,10,9,8]
        let byte_swap_mask = _mm_setr_epi32(0x0405_0607, 0x0001_0203, 0x0c0d_0e0f, 0x0809_0a0b);
        let rev_raw_bytes = _mm_shuffle_epi8(raw_bytes, byte_swap_mask);

        // Select and swizzle using our mask
        // The 3 components use at most 7 + 23 * 3 = 76 bits, only the first 10 bytes matter. With
        // 16 bits or more, z starts at bit 32 or later: skip 4 bytes.
        let swizzle_mask_z_index = (num_bits >> 4) as usize; // num_bits >= 16 ? 1 : 0
        let x = rev_raw_bytes;
        let mut y = rev_raw_bytes;
        let swizzle_mask_z = _mm_loadl_epi64(
            SWIZZLE_MASKS_Z
                .as_ptr()
                .add(swizzle_mask_z_index)
                .cast::<__m128i>(),
        );
        let mut z = _mm_shuffle_epi8(raw_bytes, swizzle_mask_z);

        // Even though it is easy to compute the shift offsets on demand, we pre-compute them and
        // load them here. We already pay the price of a load instruction for the inverse max value
        // float which is too expensive to compute on demand. As such, we tack on another 4 bytes
        // for the shift offsets and unpack them here. This uses fewer instructions.
        let raw_constant_bytes_u8 = _mm_loadl_epi64(
            PACKED_CONSTANTS
                .0
                .as_ptr()
                .add(num_bits as usize)
                .cast::<__m128i>(),
        );
        let raw_constant_bytes_u16 = _mm_cvtepu8_epi16(raw_constant_bytes_u8);
        let base_bit_offset_u64 = _mm_set_epi64x(0, i64::from(base_bit_offset));

        let shift_offset_y = _mm_shufflelo_epi16::<0x01>(raw_constant_bytes_u16);
        let shift_offset_z = _mm_shufflelo_epi16::<0x02>(raw_constant_bytes_u16);
        // Shift left to truncate the extra leading bits
        y = _mm_sll_epi64(y, shift_offset_y);
        z = _mm_sll_epi64(z, shift_offset_z);

        // Combine and mask out the extra bits
        // As u64, we have: {x, y}, but when we cast to u32, we get: {x, _, y, _}, {z, _, z, _}
        let xy = _mm_unpacklo_epi64(x, y);
        let mut zxzy_u32 = _mm_blend_epi16::<0x33>(xy, _mm_srli_epi64::<32>(z));
        zxzy_u32 = _mm_sll_epi32(zxzy_u32, base_bit_offset_u64);

        // Shift right to bring them in the right place at the bottom
        let shift_num_bits = _mm_shufflelo_epi16::<0x03>(raw_constant_bytes_u16);
        zxzy_u32 = _mm_srl_epi32(zxzy_u32, shift_num_bits);

        // Convert to float and re-scale
        let inv_max_value = _mm_castsi128_ps(_mm_shuffle_epi32::<0x55>(raw_constant_bytes_u8)); // _MM_SHUFFLE(1, 1, 1, 1)
        let zxzy_f32 = _mm_mul_ps(_mm_cvtepi32_ps(zxzy_u32), inv_max_value);
        let value = _mm_shuffle_ps::<0x0D>(zxzy_f32, zxzy_f32); // _MM_SHUFFLE(0, 0, 3, 1)
        (Vector4f(value), rev_raw_bytes, base_bit_offset_u64)
    }
}

#[cfg(not(any(all(acl_x86, target_feature = "sse4.1"), acl_wasm_simd)))]
#[inline(always)]
const unsafe fn read_bits(data: *const u8, bit_offset: u32, num_bits: u32) -> u32 {
    // SAFETY: the caller guarantees the reads are in bounds.
    let value = unsafe { load_u64_be(data.add((bit_offset / 8) as usize)) };
    // Shift left to truncate the extra leading bits, then shift right to bring the value to the
    // bottom
    let shifted = value << (bit_offset % 8);
    ((shifted >> (64 - num_bits)) & 0xFFFF_FFFF) as u32
}

/// The NEON version of [`unpack_vector3_uxx_unsafe`].
///
/// We use at most 23 bits per component and so we only care about the first `23 * 3 + 7 = 76` bits
/// as we might need to shift up to 7 bits past our byte offset: the first 10 bytes. Some components
/// span 5 bytes, thus we need 64-bit lanes until we shift out the excess. X and Y always live within
/// the first 8 bytes. So does Z below 16 bits, otherwise it lives within bytes 4 to 11.
///
/// We thus need just 3 selection masks: `{0,1,2,3,4,5,6,7}` for X and Y, and that mask or
/// `{4,5,6,7,8,9,10,11}` for Z, which depends on the 5th bit of the number of bits. The shuffle also
/// swaps the bytes.
///
/// Each lane is then shifted left by its own offset, to truncate the leading bits, then right, to
/// bring the value to the bottom. NEON has no right shift by an amount per lane: a left shift by a
/// negative offset is a truncating right shift (see `vshlq_u64` and the USHL instruction).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn unpack_vector3_uxx_neon(
    num_bits: u32,
    vector_data: *const u8,
    bit_offset: u32,
) -> Vector4f {
    use core::arch::aarch64::{
        vaddq_s64, vaddq_u8, vcvtq_f32_u32, vdupq_laneq_s64, vdupq_n_s64, vdupq_n_u8, vdupq_n_u64,
        vget_high_s16, vget_high_s32, vget_low_s32, vld1_s8, vld1q_u8, vmovl_s8, vmovl_s16,
        vmovl_s32, vmulq_lane_f32, vqtbl1q_u8, vreinterpret_f32_s8, vreinterpretq_u8_u64,
        vreinterpretq_u32_u64, vreinterpretq_u64_u8, vshlq_u64, vuzp1q_u32,
    };
    // SAFETY: the caller guarantees 16 readable bytes; NEON is part of the aarch64 baseline.
    unsafe {
        // Load 16 bytes
        let raw_bytes = vld1q_u8(vector_data.add((bit_offset / 8) as usize));

        // Select and swizzle using our mask
        let swizzle_mask_z_offset = ((num_bits >> 2) & 0x04) as u8; // num_bits >= 16 ? 4 : 0
        let swizzle_mask_xy = vreinterpretq_u8_u64(vdupq_n_u64(0x0001_0203_0405_0607));
        let swizzle_mask_zw = vaddq_u8(swizzle_mask_xy, vdupq_n_u8(swizzle_mask_z_offset));
        let xy = vreinterpretq_u64_u8(vqtbl1q_u8(raw_bytes, swizzle_mask_xy));
        let zw = vreinterpretq_u64_u8(vqtbl1q_u8(raw_bytes, swizzle_mask_zw));

        // Even though it is easy to compute the shift offsets on demand, we pre-compute them and
        // load them here. We already pay the price of a load instruction for the inverse max value
        // float which is too expensive to compute on demand. As such, we tack on another 4 bytes for
        // the shift offsets and unpack them here. This uses fewer instructions.
        let constants = &raw const NEON_CONSTANTS.0[(num_bits & 31) as usize];
        let raw_constants = vld1_s8(constants.cast::<i8>());
        let shift_offsets = vmovl_s16(vget_high_s16(vmovl_s8(raw_constants)));
        let base_shift_offset_xy = vmovl_s32(vget_low_s32(shift_offsets));
        let base_shift_offset_zw = vmovl_s32(vget_high_s32(shift_offsets));

        // Shift left to truncate the extra leading bits
        let base_bit_offset = vdupq_n_s64(i64::from(bit_offset % 8));
        let xy = vshlq_u64(xy, vaddq_s64(base_bit_offset, base_shift_offset_xy));
        let zw = vshlq_u64(zw, vaddq_s64(base_bit_offset, base_shift_offset_zw));

        // Shift right to bring them in the right place at the bottom
        let shift_num_bits = vdupq_laneq_s64::<1>(base_shift_offset_zw);
        let xy = vshlq_u64(xy, shift_num_bits);
        let zw = vshlq_u64(zw, shift_num_bits);

        // Combine our result
        // As u64, we have: {x, y}, but when we cast to u32, we get: {x, _, y, _}
        let xyzw = vuzp1q_u32(vreinterpretq_u32_u64(xy), vreinterpretq_u32_u64(zw));

        // Convert to float and re-scale
        Vector4f(vmulq_lane_f32::<0>(
            vcvtq_f32_u32(xyzw),
            vreinterpret_f32_s8(raw_constants),
        ))
    }
}

#[cfg(not(any(
    all(acl_x86, target_feature = "sse4.1"),
    target_arch = "aarch64",
    acl_wasm_simd
)))]
#[inline(always)]
unsafe fn unpack_vector3_uxx_scalar(
    num_bits: u32,
    vector_data: *const u8,
    bit_offset: u32,
) -> Vector4f {
    let inv_max = INV_MAX_VALUES[(num_bits & 31) as usize];
    // SAFETY: the caller guarantees the reads are in bounds.
    unsafe {
        let x = read_bits(vector_data, bit_offset, num_bits) as i32 as f32 * inv_max;
        let y = read_bits(vector_data, bit_offset + num_bits, num_bits) as i32 as f32 * inv_max;
        let z = read_bits(vector_data, bit_offset + num_bits * 2, num_bits) as i32 as f32 * inv_max;
        Vector4f::new(x, y, z, z)
    }
}

/// `acl_impl::unpack_vector3_mixed_unsafe`: `num_bits` is 1 to 23 for normalized values or 32
/// for raw floats.
///
/// Merges [`unpack_vector3_uxx_unsafe`] with [`unpack_vector3_96_unsafe`] to handle both variants
/// together.
///
/// # Safety
/// `vector_data` must be valid for reads of 16 bytes past `bit_offset / 8`.
#[inline(always)]
pub unsafe fn unpack_vector3_mixed_unsafe(
    num_bits: u32,
    vector_data: *const u8,
    bit_offset: u32,
) -> Vector4f {
    #[cfg(all(acl_x86, target_feature = "sse4.1"))]
    {
        // SAFETY: the caller guarantees 16 readable bytes.
        unsafe {
            let (lossy_value, rev_raw_bytes, base_bit_offset_u64) =
                unpack_vector3_uxx_sse(num_bits, vector_data, bit_offset);
            // Select each component and combine our pairs
            // [7,6,5,4,3,2,1,0], [11,10,9,8,7,6,5,4]
            // [15,14,13,12,11,10,9,8], [15,14,13,12,11,10,9,8]
            let mut xy = _mm_shuffle_epi32::<0x34>(rev_raw_bytes); // _MM_SHUFFLE(0, 3, 1, 0)
            let mut zw = _mm_shuffle_epi32::<0xEE>(rev_raw_bytes); // _MM_SHUFFLE(3, 2, 3, 2)
            // Shift out the extra bits
            xy = _mm_sll_epi64(xy, base_bit_offset_u64);
            zw = _mm_sll_epi64(zw, base_bit_offset_u64);
            // Combine our result and cast
            // As u64, we have: {x, y}, but when we cast to u32, we get: {_, x, _, y}
            let raw_value = _mm_shuffle_ps::<0xDD>(_mm_castsi128_ps(xy), _mm_castsi128_ps(zw)); // _MM_SHUFFLE(3, 1, 3, 1)

            // 30 - `num_bits` is negative only for a raw value (32 bits): its leading bit is the
            // index of the mask
            let selection_index = (30_i64 - i64::from(num_bits)) as u64 >> 63;
            let is_raw_value = _mm_load_ps(
                SSE_SELECTION_MASKS
                    .0
                    .as_ptr()
                    .add(selection_index as usize)
                    .cast::<f32>(),
            );
            Vector4f(_mm_blendv_ps(lossy_value.0, raw_value, is_raw_value))
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vbslq_f32, vcombine_u64, vcreate_u64, vcvtq_f32_u32, vdupq_n_u32, vmulq_n_f32,
            vreinterpretq_f32_u32, vreinterpretq_u32_u64,
        };
        // Extract each component in 64-bit general registers: the same shifts work for 1 to 23 bits
        // and for raw values of 32 bits
        //
        // SAFETY: the caller guarantees the reads are in bounds; NEON is part of the aarch64
        // baseline.
        unsafe {
            let x = read_bits(vector_data, bit_offset, num_bits);
            let y = read_bits(vector_data, bit_offset + num_bits, num_bits);
            let z = read_bits(vector_data, bit_offset + num_bits * 2, num_bits);

            let xy = u64::from(x) | (u64::from(y) << 32);
            let xyz_u32 =
                vreinterpretq_u32_u64(vcombine_u64(vcreate_u64(xy), vcreate_u64(u64::from(z))));

            // A raw value uses the entry 0, its lossy value is not used
            let inv_max = INV_MAX_VALUES[(num_bits & 31) as usize];
            let lossy_value = vmulq_n_f32(vcvtq_f32_u32(xyz_u32), inv_max);
            let is_raw_value = vdupq_n_u32(if num_bits == 32 { 0xFFFF_FFFF } else { 0 });
            Vector4f(vbslq_f32(
                is_raw_value,
                vreinterpretq_f32_u32(xyz_u32),
                lossy_value,
            ))
        }
    }
    #[cfg(acl_wasm_simd)]
    {
        use core::arch::wasm32::{
            f32x4_convert_i32x4, f32x4_mul, f32x4_splat, i8x16_shuffle, i32x4_shuffle, i32x4_splat,
            i64x2_shl, u32x4_shr, v128_bitselect, v128_load64_lane, v128_load64_zero,
        };
        // Each component lives within the 8 bytes that start with its first byte: it uses at most
        // 7 + 7 + 23 = 37 bits, or 7 + 32 = 39 bits when it is raw
        let shift_offset = bit_offset % 8;
        let y_bit_offset = num_bits;
        let z_bit_offset = num_bits * 2;
        // A raw value (32 bits) uses the entry 0, its lossy value is not used
        // SAFETY: the caller guarantees the reads are in bounds; the index is below 32.
        let (xy_raw_bytes, z_raw_bytes, inv_max_value) = unsafe {
            let data = vector_data.add((bit_offset / 8) as usize);
            let x = v128_load64_zero(data.cast::<u64>());
            let y_data = data.add((y_bit_offset / 8) as usize);
            let z_data = data.add((z_bit_offset / 8) as usize);
            (
                v128_load64_lane::<1>(x, y_data.cast::<u64>()),
                v128_load64_zero(z_data.cast::<u64>()),
                *INV_MAX_VALUES.get_unchecked((num_bits & 31) as usize),
            )
        };
        // Reverse the bytes in each 64-bit lane (WASM has no byte swap instruction)
        let xy_rev = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(
            xy_raw_bytes,
            xy_raw_bytes,
        );
        let z_rev = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0>(
            z_raw_bytes,
            z_raw_bytes,
        );
        // Shift left to truncate the extra leading bits of each component
        let x64 = i64x2_shl(xy_rev, shift_offset);
        let y64 = i64x2_shl(xy_rev, shift_offset + (y_bit_offset % 8));
        let z64 = i64x2_shl(z_rev, shift_offset + (z_bit_offset % 8));
        // Each component is in the high 32 bits of its 64-bit lane
        // As u32, we have: {_, x, _, _}, {_, _, _, y}, {_, z, _, _}
        let xy32 = i32x4_shuffle::<1, 7, 1, 7>(x64, y64);
        let raw_value = i32x4_shuffle::<0, 1, 5, 5>(xy32, z64);
        // Shift right to bring each component to the bottom, convert to float and re-scale
        let lossy_u32 = u32x4_shr(raw_value, (32 - num_bits) & 31);
        let lossy_value = f32x4_mul(f32x4_convert_i32x4(lossy_u32), f32x4_splat(inv_max_value));
        // With 32 bits, we are raw and we use the bits as is
        let is_raw_mask = i32x4_splat(if num_bits == 32 { -1 } else { 0 });
        Vector4f(v128_bitselect(raw_value, lossy_value, is_raw_mask))
    }
    #[cfg(not(any(
        all(acl_x86, target_feature = "sse4.1"),
        target_arch = "aarch64",
        acl_wasm_simd
    )))]
    {
        // SAFETY: the caller guarantees the reads are in bounds.
        unsafe {
            if num_bits > 30 {
                unpack_vector3_96_unsafe(vector_data, bit_offset)
            } else {
                unpack_vector3_uxx_scalar(num_bits, vector_data, bit_offset)
            }
        }
    }
}

/// `unpack_vector3_u48_unsafe`: 3 normalized `u16` values.
///
/// # Safety
/// `vector_data` must be valid for reads of 8 bytes.
#[inline(always)]
pub unsafe fn unpack_vector3_u48_unsafe(vector_data: *const u8) -> Vector4f {
    #[cfg(all(acl_x86, target_feature = "sse4.1"))]
    {
        // SAFETY: the caller guarantees 8 readable bytes.
        unsafe {
            let x16y16z16 = _mm_loadl_epi64(vector_data.cast::<__m128i>());
            let x32y32z32 = _mm_cvtepu16_epi32(x16y16z16);
            let value = _mm_cvtepi32_ps(x32y32z32);
            Vector4f(_mm_mul_ps(value, _mm_set_ps1(INV_U16_MAX)))
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vcvtq_f32_u32, vld1_u8, vmovl_u16, vmulq_n_f32, vreinterpret_u16_u8,
        };
        // SAFETY: the caller guarantees 8 readable bytes; NEON is part of the aarch64 baseline.
        unsafe {
            let x16y16z16 = vreinterpret_u16_u8(vld1_u8(vector_data));
            let x32y32z32 = vmovl_u16(x16y16z16);
            Vector4f(vmulq_n_f32(vcvtq_f32_u32(x32y32z32), INV_U16_MAX))
        }
    }
    #[cfg(acl_wasm_simd)]
    {
        use core::arch::wasm32::{
            f32x4_convert_i32x4, f32x4_mul, f32x4_splat, u32x4_load_extend_u16x4,
        };
        // SAFETY: the caller guarantees 8 readable bytes, without alignment.
        let x32y32z32 = unsafe { u32x4_load_extend_u16x4(vector_data.cast::<u16>()) };
        Vector4f(f32x4_mul(
            f32x4_convert_i32x4(x32y32z32),
            f32x4_splat(INV_U16_MAX),
        ))
    }
    #[cfg(not(any(
        all(acl_x86, target_feature = "sse4.1"),
        target_arch = "aarch64",
        acl_wasm_simd
    )))]
    {
        // SAFETY: the caller guarantees 8 readable bytes.
        let raw = unsafe { vector_data.cast::<[u16; 4]>().read_unaligned() };
        Vector4f::new(
            f32::from(raw[0]) * INV_U16_MAX,
            f32::from(raw[1]) * INV_U16_MAX,
            f32::from(raw[2]) * INV_U16_MAX,
            f32::from(raw[3]) * INV_U16_MAX,
        )
    }
}

/// `unpack_vector3_u24_unsafe`: 3 normalized `u8` values.
///
/// # Safety
/// `vector_data` must be valid for reads of 4 bytes.
#[inline(always)]
pub unsafe fn unpack_vector3_u24_unsafe(vector_data: *const u8) -> Vector4f {
    #[cfg(all(acl_x86, target_feature = "sse4.1"))]
    {
        // SAFETY: the caller guarantees 4 readable bytes.
        unsafe {
            let x8y8z8 = _mm_cvtsi32_si128(vector_data.cast::<i32>().read_unaligned());
            let x32y32z32 = _mm_cvtepu8_epi32(x8y8z8);
            let value = _mm_cvtepi32_ps(x32y32z32);
            Vector4f(_mm_mul_ps(value, _mm_set_ps1(INV_U8_MAX)))
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vcreate_u8, vcvtq_f32_u32, vget_low_u16, vmovl_u8, vmovl_u16, vmulq_n_f32,
        };
        // C++ loads 8 bytes
        // SAFETY: the caller guarantees 4 readable bytes; NEON is part of the aarch64 baseline.
        unsafe {
            let x8y8z8 = vcreate_u8(u64::from(vector_data.cast::<u32>().read_unaligned()));
            let x32y32z32 = vmovl_u16(vget_low_u16(vmovl_u8(x8y8z8)));
            Vector4f(vmulq_n_f32(vcvtq_f32_u32(x32y32z32), INV_U8_MAX))
        }
    }
    #[cfg(acl_wasm_simd)]
    {
        use core::arch::wasm32::{
            f32x4_convert_i32x4, f32x4_mul, f32x4_splat, u16x8_extend_low_u8x16,
            u32x4_extend_low_u16x8, v128_load32_zero,
        };
        // C++ loads 8 bytes
        // SAFETY: the caller guarantees 4 readable bytes.
        let x8y8z8 = unsafe { v128_load32_zero(vector_data.cast::<u32>()) };
        let x32y32z32 = u32x4_extend_low_u16x8(u16x8_extend_low_u8x16(x8y8z8));
        Vector4f(f32x4_mul(
            f32x4_convert_i32x4(x32y32z32),
            f32x4_splat(INV_U8_MAX),
        ))
    }
    #[cfg(not(any(
        all(acl_x86, target_feature = "sse4.1"),
        target_arch = "aarch64",
        acl_wasm_simd
    )))]
    {
        // SAFETY: the caller guarantees 4 readable bytes.
        let raw = unsafe { vector_data.cast::<[u8; 4]>().read_unaligned() };
        Vector4f::new(
            f32::from(raw[0]) * INV_U8_MAX,
            f32::from(raw[1]) * INV_U8_MAX,
            f32::from(raw[2]) * INV_U8_MAX,
            f32::from(raw[3]) * INV_U8_MAX,
        )
    }
}

/// `unpack_scalarf_32_unsafe`: a raw float at a bit offset.
///
/// # Safety
/// `vector_data` must be valid for reads of 8 bytes past `bit_offset / 8`.
#[inline(always)]
pub const unsafe fn unpack_scalarf_32_unsafe(vector_data: *const u8, bit_offset: u32) -> f32 {
    // SAFETY: the caller guarantees 8 readable bytes.
    f32::from_bits(unsafe { read_raw_u32(vector_data, bit_offset) })
}

/// Returns `value`, and keeps LLVM from computing it in a vector register.
///
/// With AVX2, which has a shift per lane, LLVM packs the samples of both key frames of a `float1f`
/// track in one vector, bit offsets included. The offsets then go back to general purpose registers
/// to load the samples, which makes the decompression 20% to 50% slower. The empty assembly has no
/// instruction.
#[cfg(all(acl_x86, target_feature = "avx2"))]
#[inline(always)]
fn keep_scalar(mut value: u32) -> u32 {
    // SAFETY: there is no instruction, `value` is unchanged.
    unsafe {
        core::arch::asm!("/* {0:e} */", inout(reg) value, options(pure, nomem, nostack, preserves_flags));
    }
    value
}

/// Returns `value`: only AVX2 needs the other version.
#[cfg(not(all(acl_x86, target_feature = "avx2")))]
#[inline(always)]
const fn keep_scalar(value: u32) -> u32 {
    value
}

/// `unpack_scalarf_uXX_unsafe`: a normalized unsigned value of `num_bits` (1 to 23) bits.
///
/// # Safety
/// `vector_data` must be valid for reads of 4 bytes past `bit_offset / 8`.
#[inline(always)]
pub unsafe fn unpack_scalarf_uxx_unsafe(
    num_bits: u32,
    vector_data: *const u8,
    bit_offset: u32,
) -> f32 {
    // SAFETY: `num_bits` is below 24 (caller contract) and the caller guarantees 4 readable bytes.
    unsafe {
        let constant = &*SCALAR_CONSTANTS.as_ptr().add(num_bits as usize);
        let bit_shift = 32 - num_bits;
        let byte_offset = (bit_offset / 8) as usize;
        // A component uses at most 7 + 23 = 30 bits, load 4 bytes and reverse them
        let vector_u32 = load_u32_be(vector_data.add(byte_offset));
        let x32 = vector_u32 >> (bit_shift - (bit_offset % 8));
        keep_scalar(x32 & constant.mask) as i32 as f32 * constant.max_value
    }
}

/// 2 components of `num_bits` (1 to 23) bits each.
///
/// They use at most 7 + 23 + 23 = 53 bits, thus a single 8-byte load reads both. The C++ library
/// loads 4 bytes for each component and masks them, which gives the same bits.
///
/// # Safety
/// `vector_data` must be valid for reads of 8 bytes past `bit_offset / 8`.
#[cfg(not(acl_wasm_simd))]
#[inline(always)]
const unsafe fn read_uxx_pair(num_bits: u32, vector_data: *const u8, bit_offset: u32) -> [u32; 2] {
    // SAFETY: the caller guarantees 8 readable bytes.
    let value = unsafe { load_u64_be(vector_data.add((bit_offset / 8) as usize)) };
    // Shift left to truncate the extra leading bits, then shift right to bring the component to the
    // bottom
    let x64 = value << (bit_offset % 8);
    let y64 = x64 << num_bits;
    let bit_shift = 64 - num_bits;
    [(x64 >> bit_shift) as u32, (y64 >> bit_shift) as u32]
}

/// `unpack_vector4_uXX_unsafe`: 4 normalized unsigned values of `num_bits` (1 to 23) bits each.
///
/// # Safety
/// `num_bits` must be 1 to 23 and `vector_data` must be valid for reads of 8 bytes past the byte of
/// the first and of the third component (WASM reads 8 bytes at a time, as C++).
#[inline(always)]
pub unsafe fn unpack_vector4_uxx_unsafe(
    num_bits: u32,
    vector_data: *const u8,
    bit_offset: u32,
) -> Vector4f {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vcombine_u32, vcvtq_f32_u32, vmulq_n_f32};
        // SAFETY: `num_bits` is below 24 and the reads are in bounds (caller contract); NEON is part
        // of the aarch64 baseline.
        unsafe {
            let constant = &*SCALAR_CONSTANTS.as_ptr().add(num_bits as usize);
            let [x32, y32] = read_uxx_pair(num_bits, vector_data, bit_offset);
            let [z32, w32] = read_uxx_pair(num_bits, vector_data, bit_offset + num_bits * 2);
            let value_u32 = vcombine_u32(create_u32x2(x32, y32), create_u32x2(z32, w32));
            Vector4f(vmulq_n_f32(vcvtq_f32_u32(value_u32), constant.max_value))
        }
    }
    #[cfg(acl_wasm_simd)]
    {
        use core::arch::wasm32::{
            f32x4_convert_i32x4, f32x4_mul, f32x4_splat, i8x16_shuffle, i32x4_shuffle, i64x2_shl,
            u32x4_shr, v128_load64_lane, v128_load64_zero,
        };
        // X and Y live within the first 8 bytes: they use at most 7 + 23 + 23 = 53 bits. Z and W
        // live within the 8 bytes that start with the first byte of Z: they use at most
        // 7 + 7 + 23 + 23 = 60 bits.
        let shift_offset = bit_offset % 8;
        let zw_bit_offset = num_bits * 2;
        let zw_shift_offset = shift_offset + (zw_bit_offset % 8);
        // SAFETY: `num_bits` is below 24 and the clip padding covers the 8-byte reads.
        let (raw_bytes, max_value) = unsafe {
            let data = vector_data.add((bit_offset / 8) as usize);
            let xy = v128_load64_zero(data.cast::<u64>());
            let zw_data = data.add((zw_bit_offset / 8) as usize);
            (
                v128_load64_lane::<1>(xy, zw_data.cast::<u64>()),
                (*SCALAR_CONSTANTS.as_ptr().add(num_bits as usize)).max_value,
            )
        };
        // Reverse the bytes in each 64-bit lane (WASM has no byte swap instruction)
        let rev_raw_bytes = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(
            raw_bytes, raw_bytes,
        );
        // Shift left to truncate the extra leading bits of each component
        // WASM SIMD shifts each lane by the same amount, thus we shift once for each component
        let x64 = i64x2_shl(rev_raw_bytes, shift_offset);
        let y64 = i64x2_shl(rev_raw_bytes, shift_offset + num_bits);
        let z64 = i64x2_shl(rev_raw_bytes, zw_shift_offset);
        let w64 = i64x2_shl(rev_raw_bytes, zw_shift_offset + num_bits);
        // Each component is in the high 32 bits of its 64-bit lane: X and Y in lane 0, Z and W in
        // lane 1
        // As u32, we have: {_, x, _, _}, {_, y, _, _}, {_, _, _, z}, {_, _, _, w}
        let xy32 = i32x4_shuffle::<1, 5, 1, 5>(x64, y64);
        let zw32 = i32x4_shuffle::<3, 7, 3, 7>(z64, w64);
        let value_u32 = i32x4_shuffle::<0, 1, 4, 5>(xy32, zw32);
        // Shift right to bring each component to the bottom, convert to float and re-scale
        let value_u32 = u32x4_shr(value_u32, 32 - num_bits);
        Vector4f(f32x4_mul(
            f32x4_convert_i32x4(value_u32),
            f32x4_splat(max_value),
        ))
    }
    #[cfg(not(any(target_arch = "aarch64", acl_wasm_simd)))]
    // SAFETY: `num_bits` is below 24 and the reads are in bounds (caller contract).
    unsafe {
        let constant = &*SCALAR_CONSTANTS.as_ptr().add(num_bits as usize);
        let [x32, y32] = read_uxx_pair(num_bits, vector_data, bit_offset);
        let [z32, w32] = read_uxx_pair(num_bits, vector_data, bit_offset + num_bits * 2);
        let value = Vector4f::new(
            x32 as i32 as f32,
            y32 as i32 as f32,
            z32 as i32 as f32,
            w32 as i32 as f32,
        );
        value * Vector4f::splat(constant.max_value)
    }
}

/// `unpack_vector2_uXX_unsafe`: 2 normalized unsigned values of `num_bits` (1 to 23) bits each, in
/// `[x, y, x, y]`.
///
/// # Safety
/// `num_bits` must be 1 to 23 and `vector_data` must be valid for reads of 8 bytes past the byte of
/// the first and of the third component (WASM reads 8 bytes at a time, as C++).
#[inline(always)]
pub unsafe fn unpack_vector2_uxx_unsafe(
    num_bits: u32,
    vector_data: *const u8,
    bit_offset: u32,
) -> Vector4f {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vcombine_f32, vcvt_f32_u32, vmul_n_f32};
        // SAFETY: `num_bits` is below 24 and the reads are in bounds (caller contract); NEON is part
        // of the aarch64 baseline.
        unsafe {
            let constant = &*SCALAR_CONSTANTS.as_ptr().add(num_bits as usize);
            let [x32, y32] = read_uxx_pair(num_bits, vector_data, bit_offset);
            let xy = create_u32x2(x32, y32);
            let result = vmul_n_f32(vcvt_f32_u32(xy), constant.max_value);
            Vector4f(vcombine_f32(result, result))
        }
    }
    #[cfg(acl_wasm_simd)]
    {
        use core::arch::wasm32::{
            f32x4_convert_i32x4, f32x4_mul, f32x4_splat, i8x16_shuffle, i32x4_shuffle, i64x2_shl,
            u32x4_shr, v128_load64_zero,
        };
        let shift_offset = bit_offset % 8;
        // X and Y live within the first 8 bytes: they use at most 7 + 23 + 23 = 53 bits
        // SAFETY: `num_bits` is below 24 and the clip padding covers the 8-byte read.
        let (raw_bytes, max_value) = unsafe {
            (
                v128_load64_zero(vector_data.add((bit_offset / 8) as usize).cast::<u64>()),
                (*SCALAR_CONSTANTS.as_ptr().add(num_bits as usize)).max_value,
            )
        };
        // Reverse the bytes (WASM has no byte swap instruction)
        let rev_raw_bytes =
            i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0>(raw_bytes, raw_bytes);
        // Shift left to truncate the extra leading bits of each component
        // WASM SIMD shifts each lane by the same amount, thus we shift once for each component
        let x64 = i64x2_shl(rev_raw_bytes, shift_offset);
        let y64 = i64x2_shl(rev_raw_bytes, shift_offset + num_bits);
        // Each component is in the high 32 bits of its 64-bit lane
        // As u32, we have: {_, x, _, x}, {_, y, _, y}
        let xy32 = i32x4_shuffle::<1, 5, 1, 5>(x64, y64);
        // Shift right to bring each component to the bottom, convert to float and re-scale
        let xy32 = u32x4_shr(xy32, 32 - num_bits);
        Vector4f(f32x4_mul(f32x4_convert_i32x4(xy32), f32x4_splat(max_value)))
    }
    #[cfg(not(any(target_arch = "aarch64", acl_wasm_simd)))]
    // SAFETY: `num_bits` is below 24 and the reads are in bounds (caller contract).
    unsafe {
        let constant = &*SCALAR_CONSTANTS.as_ptr().add(num_bits as usize);
        let [x32, y32] = read_uxx_pair(num_bits, vector_data, bit_offset);
        let x = x32 as i32 as f32;
        let y = y32 as i32 as f32;
        Vector4f::new(x, y, x, y) * Vector4f::splat(constant.max_value)
    }
}

/// `unpack_vector2_64_unsafe`: 2 raw floats at a bit offset, in `[x, y, x, y]`.
///
/// # Safety
/// `vector_data` must be valid for reads of 12 bytes past `bit_offset / 8`.
#[inline(always)]
pub unsafe fn unpack_vector2_64_unsafe(vector_data: *const u8, bit_offset: u32) -> Vector4f {
    let byte_offset = (bit_offset / 8) as usize;
    let shift_offset = bit_offset % 8;
    // SAFETY: the caller guarantees 12 readable bytes.
    let (x_u64, y_u64) = unsafe {
        (
            u64::from_be_bytes(
                vector_data
                    .add(byte_offset)
                    .cast::<[u8; 8]>()
                    .read_unaligned(),
            ),
            u64::from_be_bytes(
                vector_data
                    .add(byte_offset + 4)
                    .cast::<[u8; 8]>()
                    .read_unaligned(),
            ),
        )
    };
    let x = ((x_u64 << shift_offset) >> 32) as u32;
    let y = ((y_u64 << shift_offset) >> 32) as u32;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vcombine_u32, vreinterpretq_f32_u32};
        let xy = create_u32x2(x, y);
        // SAFETY: NEON is part of the aarch64 baseline.
        Vector4f(unsafe { vreinterpretq_f32_u32(vcombine_u32(xy, xy)) })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let x = f32::from_bits(x);
        let y = f32::from_bits(y);
        Vector4f::new(x, y, x, y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};

    /// Packs `values` of `num_bits` each, big endian, after `bit_offset` bits.
    fn pack_bits(values: &[u32], num_bits: u32, bit_offset: u32) -> Vec<u8> {
        let mut bytes = vec![0_u8; 64];
        let mut offset = bit_offset;
        for &value in values {
            for bit in 0..num_bits {
                if (value >> (num_bits - 1 - bit)) & 1 != 0 {
                    let index = (offset / 8) as usize;
                    bytes[index] |= 0x80 >> (offset % 8);
                }
                offset += 1;
            }
        }
        bytes
    }

    #[test]
    fn vector3_uxx_round_trips() {
        for num_bits in 1..24 {
            let max = (1_u32 << num_bits) - 1;
            let values = [max, max / 3, 0];
            for bit_offset in [0, 3, 7, 13] {
                let bytes = pack_bits(&values, num_bits, bit_offset);
                // SAFETY: 64 bytes is enough for all reads.
                let v = unsafe { unpack_vector3_uxx_unsafe(num_bits, bytes.as_ptr(), bit_offset) };
                let inv = inv_max_value(num_bits);
                assert_eq!(
                    v.x(),
                    max as f32 * inv,
                    "bits {num_bits} offset {bit_offset}"
                );
                assert_eq!(
                    v.y(),
                    (max / 3) as f32 * inv,
                    "bits {num_bits} offset {bit_offset}"
                );
                assert_eq!(v.z(), 0.0, "bits {num_bits} offset {bit_offset}");

                // SAFETY: as above.
                let mixed =
                    unsafe { unpack_vector3_mixed_unsafe(num_bits, bytes.as_ptr(), bit_offset) };
                assert_eq!(mixed.to_array()[..3], v.to_array()[..3]);
            }
        }
    }

    #[test]
    fn raw_floats_round_trip() {
        let values = [
            1.5_f32.to_bits(),
            (-2.25_f32).to_bits(),
            1.0e-3_f32.to_bits(),
            7.0_f32.to_bits(),
        ];
        for bit_offset in [0, 1, 5, 8, 12] {
            let bytes = pack_bits(&values, 32, bit_offset);
            // SAFETY: 64 bytes is enough for all reads.
            unsafe {
                let v3 = unpack_vector3_96_unsafe(bytes.as_ptr(), bit_offset);
                assert_eq!((v3.x(), v3.y(), v3.z()), (1.5, -2.25, 1.0e-3));
                let mixed = unpack_vector3_mixed_unsafe(32, bytes.as_ptr(), bit_offset);
                assert_eq!((mixed.x(), mixed.y(), mixed.z()), (1.5, -2.25, 1.0e-3));
                let v4 = unpack_vector4_128_unsafe(bytes.as_ptr(), bit_offset);
                assert_eq!(v4.to_array(), [1.5, -2.25, 1.0e-3, 7.0]);
                assert_eq!(unpack_scalarf_32_unsafe(bytes.as_ptr(), bit_offset), 1.5);
            }
        }
    }

    #[test]
    fn scalar_uxx_round_trips() {
        for num_bits in 1..24 {
            let value = ((1_u32 << num_bits) - 1) / 5;
            for bit_offset in [0, 2, 7] {
                let bytes = pack_bits(&[value], num_bits, bit_offset);
                // SAFETY: 64 bytes is enough for all reads.
                let unpacked =
                    unsafe { unpack_scalarf_uxx_unsafe(num_bits, bytes.as_ptr(), bit_offset) };
                assert_eq!(unpacked, value as f32 * inv_max_value(num_bits));
            }
        }
    }

    #[test]
    fn normalized_bytes() {
        let bytes = [255_u8, 0, 128, 0, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        // SAFETY: 16 readable bytes.
        unsafe {
            let u24 = unpack_vector3_u24_unsafe(bytes.as_ptr());
            assert_eq!((u24.x(), u24.y(), u24.z()), (1.0, 0.0, 128.0 * INV_U8_MAX));
            let u48 = unpack_vector3_u48_unsafe(bytes.as_ptr());
            assert_eq!(
                (u48.x(), u48.y(), u48.z()),
                (
                    255.0 * INV_U16_MAX,
                    128.0 * INV_U16_MAX,
                    65535.0 * INV_U16_MAX
                )
            );
        }
    }

    #[test]
    fn vector4_and_vector2_uxx_round_trip() {
        for num_bits in 1..24 {
            let max = (1_u32 << num_bits) - 1;
            let values = [max, max / 3, 0, max / 7];
            let inv = inv_max_value(num_bits);
            for bit_offset in [0, 3, 7, 13] {
                let bytes = pack_bits(&values, num_bits, bit_offset);
                // SAFETY: 64 bytes is enough for all reads.
                let (v4, v2) = unsafe {
                    (
                        unpack_vector4_uxx_unsafe(num_bits, bytes.as_ptr(), bit_offset),
                        unpack_vector2_uxx_unsafe(num_bits, bytes.as_ptr(), bit_offset),
                    )
                };
                let expected = values.map(|value| value as f32 * inv);
                assert_eq!(
                    v4.to_array(),
                    expected,
                    "bits {num_bits} offset {bit_offset}"
                );
                assert_eq!(
                    v2.to_array(),
                    [expected[0], expected[1], expected[0], expected[1]]
                );
            }
        }
    }

    #[test]
    fn vector2_raw_round_trips() {
        let values = [1.5_f32.to_bits(), (-2.25_f32).to_bits()];
        for bit_offset in [0, 1, 5, 8, 12] {
            let bytes = pack_bits(&values, 32, bit_offset);
            // SAFETY: 64 bytes is enough for all reads.
            let v2 = unsafe { unpack_vector2_64_unsafe(bytes.as_ptr(), bit_offset) };
            assert_eq!(v2.to_array(), [1.5, -2.25, 1.5, -2.25]);
        }
    }
}
