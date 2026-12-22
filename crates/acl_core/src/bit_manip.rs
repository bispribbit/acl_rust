// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `acl/core/bit_manip_utils.h`.
//!
//! The Rust intrinsics compile to `popcnt`, `lzcnt`/`bsr`, `tzcnt`/`bsf`, and `andn` when the
//! target supports them, as the C++ code does. x86-64-v2 (SSE4.2) has `popcnt`, but only x86-64-v3
//! (AVX2) has `lzcnt`, `tzcnt` and `andn`.
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]

/// Counts the number of `1` bits (aka: pop-count).
#[inline(always)]
pub const fn count_set_bits_u8(value: u8) -> u8 {
    value.count_ones() as u8
}

/// Counts the number of `1` bits (aka: pop-count).
#[inline(always)]
pub const fn count_set_bits_u16(value: u16) -> u16 {
    value.count_ones() as u16
}

/// Counts the number of `1` bits (aka: pop-count).
#[inline(always)]
pub const fn count_set_bits(value: u32) -> u32 {
    value.count_ones()
}

/// Counts the number of `1` bits (aka: pop-count).
#[inline(always)]
pub const fn count_set_bits_u64(value: u64) -> u64 {
    value.count_ones() as u64
}

/// Starting at the MSB, counts the number of leading zeros. The result is 32 when `value` is 0.
#[inline(always)]
pub const fn count_leading_zeros(value: u32) -> u32 {
    value.leading_zeros()
}

/// Starting at the MSB, counts the number of leading zeros. The result is 64 when `value` is 0.
#[inline(always)]
pub const fn count_leading_zeros_u64(value: u64) -> u64 {
    value.leading_zeros() as u64
}

/// Starting at the LSB, counts the number of trailing zeros. The result is 32 when `value` is 0.
#[inline(always)]
pub const fn count_trailing_zeros(value: u32) -> u32 {
    value.trailing_zeros()
}

/// Starting at the LSB, counts the number of trailing zeros. The result is 64 when `value` is 0.
#[inline(always)]
pub const fn count_trailing_zeros_u64(value: u64) -> u64 {
    value.trailing_zeros() as u64
}

/// Rotates the bits left by some amount. The C++ code asserts that `num_bits` is below 32.
#[inline(always)]
pub const fn rotate_bits_left(value: u32, num_bits: u32) -> u32 {
    value.rotate_left(num_bits)
}

/// Rotates the bits right by some amount. The C++ code asserts that `num_bits` is below 32.
#[inline(always)]
pub const fn rotate_bits_right(value: u32, num_bits: u32) -> u32 {
    value.rotate_right(num_bits)
}

/// Returns `!not_value & and_value`.
#[inline(always)]
pub const fn and_not(not_value: u32, and_value: u32) -> u32 {
    !not_value & and_value
}

#[cfg(test)]
mod tests {
    use super::*;

    // Port of tests/sources/core/test_bit_manip_utils.cpp
    #[test]
    fn bit_manip_utils() {
        assert_eq!(count_set_bits_u8(0x00), 0);
        assert_eq!(count_set_bits_u8(0x01), 1);
        assert_eq!(count_set_bits_u8(0x10), 1);
        assert_eq!(count_set_bits_u8(0xFF), 8);

        assert_eq!(count_set_bits_u16(0x0000), 0);
        assert_eq!(count_set_bits_u16(0x0001), 1);
        assert_eq!(count_set_bits_u16(0x1000), 1);
        assert_eq!(count_set_bits_u16(0x1001), 2);
        assert_eq!(count_set_bits_u16(0xFFFF), 16);

        assert_eq!(count_set_bits(0x0000_0000), 0);
        assert_eq!(count_set_bits(0x0000_0001), 1);
        assert_eq!(count_set_bits(0x1000_0000), 1);
        assert_eq!(count_set_bits(0x1010_1001), 4);
        assert_eq!(count_set_bits(0xFFFF_FFFF), 32);

        assert_eq!(count_set_bits_u64(0x0000_0000_0000_0000), 0);
        assert_eq!(count_set_bits_u64(0x0000_0000_0000_0001), 1);
        assert_eq!(count_set_bits_u64(0x1000_0000_0000_0000), 1);
        assert_eq!(count_set_bits_u64(0x1000_1000_0101_0101), 6);
        assert_eq!(count_set_bits_u64(0xFFFF_FFFF_FFFF_FFFF), 64);

        assert_eq!(count_leading_zeros(0x0000_0000), 32);
        assert_eq!(count_leading_zeros(0x0000_0001), 31);
        assert_eq!(count_leading_zeros(0x0000_0002), 30);
        assert_eq!(count_leading_zeros(0x8000_0000), 0);
        assert_eq!(count_leading_zeros(0x4000_0000), 1);

        assert_eq!(count_leading_zeros_u64(0x0000_0000_0000_0000), 64);
        assert_eq!(count_leading_zeros_u64(0x0000_0000_0000_0001), 63);
        assert_eq!(count_leading_zeros_u64(0x0000_0000_0000_0002), 62);
        assert_eq!(count_leading_zeros_u64(0x8000_0000_0000_0000), 0);
        assert_eq!(count_leading_zeros_u64(0x4000_0000_0000_0000), 1);

        assert_eq!(count_trailing_zeros(0x0000_0000), 32);
        assert_eq!(count_trailing_zeros(0x0000_0001), 0);
        assert_eq!(count_trailing_zeros(0x0000_0002), 1);
        assert_eq!(count_trailing_zeros(0x8000_0000), 31);
        assert_eq!(count_trailing_zeros(0x4000_0000), 30);

        assert_eq!(count_trailing_zeros_u64(0x0000_0000_0000_0000), 64);
        assert_eq!(count_trailing_zeros_u64(0x0000_0000_0000_0001), 0);
        assert_eq!(count_trailing_zeros_u64(0x0000_0000_0000_0002), 1);
        assert_eq!(count_trailing_zeros_u64(0x8000_0000_0000_0000), 63);
        assert_eq!(count_trailing_zeros_u64(0x4000_0000_0000_0000), 62);

        assert_eq!(rotate_bits_left(0x0000_0010, 0), 0x0000_0010);
        assert_eq!(rotate_bits_left(0x1000_0010, 1), 0x2000_0020);
        assert_eq!(rotate_bits_left(0x1000_0010, 2), 0x4000_0040);
        assert_eq!(rotate_bits_left(0x1000_0010, 3), 0x8000_0080);
        assert_eq!(rotate_bits_left(0x1000_0010, 4), 0x0000_0101);

        assert_eq!(rotate_bits_right(0x0000_0010, 0), 0x0000_0010);
        assert_eq!(rotate_bits_right(0x1000_0010, 1), 0x0800_0008);
        assert_eq!(rotate_bits_right(0x1000_0010, 2), 0x0400_0004);
        assert_eq!(rotate_bits_right(0x1000_0010, 3), 0x0200_0002);
        assert_eq!(rotate_bits_right(0x1000_0010, 4), 0x0100_0001);
        assert_eq!(rotate_bits_right(0x1000_0010, 12), 0x0101_0000);
        assert_eq!(rotate_bits_right(0x1000_0010, 18), 0x0004_0400);

        assert_eq!(and_not(0x0000_0010, 0x1010_1011), 0x1010_1001);
    }
}
