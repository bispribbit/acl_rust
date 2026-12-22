// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `acl/decompression/impl/animated_track_cache.transform.h`,
//! `steps/animated_unpack_vec3.h` and `steps/animated_unpack_uniform_scale.h` (the SSE 4-wide
//! path, without the AVX 8-wide variant).
//!
//! Performance notes of the C++ library:
//! - Using SOA after unpacking vec3 appears to be slightly slower. Full groups aren't super common
//!   because animated translation/scale isn't common. But even with clips with lots of full groups,
//!   SOA remains slightly slower. It seems the longer dependency chains offsets the gain from using
//!   all SIMD lanes.
//! - Removing the unpack prefetches seems to harm performance, especially on mobile. Its author
//!   also tried reworking them to be more optimal for single segment usage but while there was a
//!   small win on desktop, mobile remained under performing.
//! - On x86/x64 platforms the prefetching instruction can have a long latency and it requires a few
//!   other registers to compute the address which is problematic when registers are scarce. As
//!   such, we attempt to hide the prefetching behind longer latency instructions like square-roots
//!   and divisions. (On other platforms the C++ library prefetches as soon as possible instead;
//!   there, `prefetch` does nothing in this port.)
//! - The AVX 8-wide variant is often slower than the 4-wide code path: it is measurably slower on
//!   Intel Haswell and AMD Zen2 CPUs. It is off by default in the C++ library.
#![expect(
    clippy::cast_ptr_alignment,
    reason = "every cast pointer is read with read_unaligned, _mm_loadu_* or _mm_loadl_epi64, which accept any alignment"
)]
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "hot path: bounds-checked access costs measurable speed against the C++ library; indices come from the clip layout"
)]

use core::mem::MaybeUninit;

use super::constant_cache::write_transposed;
use super::context::{PersistentContext, prefetch, segment_header, transform_header};
use super::settings::{
    DecompressionSettings, RotationNormalizationPolicy, TranslationAdapter, VectorAdapter,
    get_rotation_format, get_vector_format, get_version,
    is_rotation_format_drop_largest_full_supported, is_rotation_format_drop_largest_supported,
    is_rotation_format_drop_largest_variable_supported, is_rotation_format_full_supported,
    is_rotation_format_variable_supported, is_vector_format_variable_supported,
    should_interpolate_samples,
};
use acl_core::math::packing::{
    INV_U8_MAX, INV_U16_MAX, unpack_scalarf_32_unsafe, unpack_scalarf_uxx_unsafe,
    unpack_vector3_96_unsafe, unpack_vector3_mixed_unsafe, unpack_vector3_u24_unsafe,
    unpack_vector3_u48_unsafe, unpack_vector3_uxx_unsafe, unpack_vector4_128_unsafe,
};
use acl_core::math::quatf::{
    decode_dropped_component, decode_dropped_component_from_floats,
    decode_dropped_component_from_floats_x4, get_dropped_component_masks_x4, lerp_no_normalization,
    quat_from_positive_w_stable, quat_from_positive_w_x4, quat_lerp_no_normalization_x4,
    quat_lerp_stable, quat_normalize_stable, quat_normalize_x4, quat_restore_dropped_component,
    quat_restore_dropped_component_x4,
};
use acl_core::math::vector4f::transpose_4x4;
use acl_core::math::{Mask4f, Quatf, Vector4f};
use acl_core::types::{CompressedTracksVersion, SampleRoundingPolicy};

/// `k_uniform_scale_segment_range_data_size`
const UNIFORM_SCALE_SEGMENT_RANGE_DATA_SIZE: usize = 2;
/// `k_uniform_scale_clip_range_data_size`
const UNIFORM_SCALE_CLIP_RANGE_DATA_SIZE: usize = 8;

/// How many rounding modes we cache: none, floor, ceil, nearest.
const NUM_ROUNDING_MODES: usize = 4;
/// Our cache size, for each rounding mode: two groups of 4 samples.
const CACHE_SIZE: u32 = 8;

/// Whether we prefetch as soon as possible (`ACL_IMPL_PREFETCH_EARLY`).
///
/// On x86/x64 platforms the prefetching instruction can have a long latency and it requires a few
/// other registers to compute the address which is problematic when registers are scarce. As such,
/// we attempt to hide the prefetching behind longer latency instructions like square-roots and
/// divisions.
///
/// On other platforms (e.g. ARM), the instruction is cheaper and we have more registers which gives
/// the compiler more freedom to hide the address calculation cost between other instructions.
/// Because the CPU is generally slower as well, we want to prefetch as soon as possible without
/// waiting for the next expensive instruction.
const PREFETCH_EARLY: bool = !cfg!(acl_x86);

/// The entry of a rounding mode in a cache of `CACHE_SIZE` entries per mode; the index is below 8 and 4 more entries fit.
#[inline(always)]
const fn entry_ptr_from(
    base: *mut Vector4f,
    policy: SampleRoundingPolicy,
    cache_index: u32,
) -> *mut Vector4f {
    base.wrapping_add(policy as usize * CACHE_SIZE as usize + cache_index as usize)
}

/// The number of bits that the per sub-track metadata holds for the raw bit rate (32 bits per
/// component).
///
/// The metadata stores the number of bits on 5 bits which has a max value of 31. To do so, we remap
/// 32 to 31 since that value is unused. Versions before 2.1.99.1 store 32. Bits 5 and 6 hold the
/// index of the rotation component that the segment drops with the `quatf_drop_largest_variable`
/// format. See `write_format_per_track_data` in `acl_compression`.
#[inline(always)]
fn num_raw_bit_rate_bits(version: CompressedTracksVersion) -> u32 {
    if version >= CompressedTracksVersion::V02_01_99_1 {
        31
    } else {
        32
    }
}

/// `range_reduction_masks_t`: per sample, whether to skip the segment and the clip range
/// reduction. On x86 it is the `__m128i` of the C++ code: 8 lanes of 16 bits, segment masks then
/// clip masks.
#[cfg(acl_x86)]
mod masks {
    use acl_core::math::arch::{
        __m128i, _mm_castsi128_ps, _mm_set_epi32, _mm_setzero_si128, _mm_unpackhi_epi16,
        _mm_unpacklo_epi8, _mm_unpacklo_epi16,
    };

    use acl_core::math::{Mask4f, Vector4f};

    #[derive(Clone, Copy)]
    pub struct RangeReductionMasks(__m128i);

    impl RangeReductionMasks {
        #[inline(always)]
        pub fn new(segment_range_ignore_mask: u32, clip_range_ignore_mask: u32) -> Self {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe {
                let ignore_masks_v8 = _mm_set_epi32(
                    0,
                    0,
                    clip_range_ignore_mask as i32,
                    segment_range_ignore_mask as i32,
                );
                Self(_mm_unpacklo_epi8(ignore_masks_v8, ignore_masks_v8))
            }
        }

        #[inline(always)]
        pub fn zero() -> Self {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            Self(unsafe { _mm_setzero_si128() })
        }

        #[inline(always)]
        pub fn segment_mask(self) -> Mask4f {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            Vector4f(unsafe { _mm_castsi128_ps(_mm_unpacklo_epi16(self.0, self.0)) })
        }

        #[inline(always)]
        pub fn clip_mask(self) -> Mask4f {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            Vector4f(unsafe { _mm_castsi128_ps(_mm_unpackhi_epi16(self.0, self.0)) })
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod masks {
    use acl_core::math::{Mask4f, Vector4f};
    use core::arch::aarch64::{
        int16x8_t, vcreate_s8, vdupq_n_s16, vget_high_s16, vget_low_s16, vmovl_s8, vmovl_s16,
        vreinterpretq_f32_s32,
    };

    #[derive(Clone, Copy)]
    pub struct RangeReductionMasks(int16x8_t);

    impl RangeReductionMasks {
        #[inline(always)]
        pub fn new(segment_range_ignore_mask: u32, clip_range_ignore_mask: u32) -> Self {
            let ignore_masks =
                (u64::from(clip_range_ignore_mask) << 32) | u64::from(segment_range_ignore_mask);
            // SAFETY: NEON is part of the aarch64 baseline.
            Self(unsafe { vmovl_s8(vcreate_s8(ignore_masks)) })
        }

        #[inline(always)]
        pub fn zero() -> Self {
            // SAFETY: NEON is part of the aarch64 baseline.
            Self(unsafe { vdupq_n_s16(0) })
        }

        #[inline(always)]
        pub fn segment_mask(self) -> Mask4f {
            // SAFETY: NEON is part of the aarch64 baseline.
            Vector4f(unsafe { vreinterpretq_f32_s32(vmovl_s16(vget_low_s16(self.0))) })
        }

        #[inline(always)]
        pub fn clip_mask(self) -> Mask4f {
            // SAFETY: NEON is part of the aarch64 baseline.
            Vector4f(unsafe { vreinterpretq_f32_s32(vmovl_s16(vget_high_s16(self.0))) })
        }
    }
}

#[cfg(acl_wasm_simd)]
mod masks {
    use acl_core::math::{Mask4f, Vector4f};
    use core::arch::wasm32::{
        i16x8_extend_low_i8x16, i32x4_extend_high_i16x8, i32x4_extend_low_i16x8, i64x2,
        i64x2_splat, v128,
    };

    #[derive(Clone, Copy)]
    pub struct RangeReductionMasks(v128);

    impl RangeReductionMasks {
        #[inline(always)]
        pub fn new(segment_range_ignore_mask: u32, clip_range_ignore_mask: u32) -> Self {
            let ignore_masks =
                (u64::from(clip_range_ignore_mask) << 32) | u64::from(segment_range_ignore_mask);
            Self(i16x8_extend_low_i8x16(i64x2(ignore_masks as i64, 0)))
        }

        #[inline(always)]
        pub fn zero() -> Self {
            Self(i64x2_splat(0))
        }

        #[inline(always)]
        pub fn segment_mask(self) -> Mask4f {
            Vector4f(i32x4_extend_low_i16x8(self.0))
        }

        #[inline(always)]
        pub fn clip_mask(self) -> Mask4f {
            Vector4f(i32x4_extend_high_i16x8(self.0))
        }
    }
}

#[cfg(not(any(acl_x86, target_arch = "aarch64", acl_wasm_simd)))]
mod masks {
    use acl_core::math::{Mask4f, Vector4f};

    #[derive(Clone, Copy)]
    pub struct RangeReductionMasks(u64);

    fn mask_from_bytes(value: u32) -> Mask4f {
        let lane = |byte: u32| {
            f32::from_bits(if value & (0xFF << (byte * 8)) != 0 {
                0xFFFF_FFFF
            } else {
                0
            })
        };
        Vector4f::new(lane(0), lane(1), lane(2), lane(3))
    }

    impl RangeReductionMasks {
        pub fn new(segment_range_ignore_mask: u32, clip_range_ignore_mask: u32) -> Self {
            Self((u64::from(clip_range_ignore_mask) << 32) | u64::from(segment_range_ignore_mask))
        }

        pub const fn zero() -> Self {
            Self(0)
        }

        pub fn segment_mask(self) -> Mask4f {
            mask_from_bytes(self.0 as u32)
        }

        pub fn clip_mask(self) -> Mask4f {
            mask_from_bytes((self.0 >> 32) as u32)
        }
    }
}

use masks::RangeReductionMasks;

/// `segment_animated_scratch_v0`: segment range data in SOA form, xyz only.
///
/// To facilitate AVX and wider SIMD usage, we store our data interleaved in a single contiguous
/// array:
/// - Segment 0 has a base offset of 0 bytes and afterwards every write has a 32 byte offset
/// - Segment 1 has a base offset of 16 bytes and afterwards every write has a 32 byte offset
#[repr(C, align(32))]
struct SegmentAnimatedScratch {
    /// min.xxxx0, min.xxxx1, min.yyyy0, min.yyyy1, min.zzzz0, min.zzzz1
    segment_range_min: [Vector4f; 6],
    /// extent.xxxx0, extent.xxxx1, extent.yyyy0, extent.yyyy1, extent.zzzz0, extent.zzzz1
    segment_range_extent: [Vector4f; 6],
}

/// `segment_animated_sampling_context_v0`
///
/// Data is ordered in groups of 4 animated sub-tracks (e.g rot0, rot1, rot2, rot3). All rotation
/// groups come first followed by translations then scales. The metadata and the segment range data
/// of rotations are padded to 4 sub-tracks. Otherwise there is no extra padding and the last group
/// of each type might be less than 4 sub-tracks. This is because we always process 4 animated
/// sub-tracks at a time and cache the results.
#[derive(Clone, Copy)]
pub struct SegmentSamplingContext {
    /// Metadata of the current sub-track
    pub format_per_track_data: *const u8,
    /// Range information (or constant sample if bit rate is 0) of the current sub-track in this segment
    pub segment_range_data: *const u8,
    /// Base of animated sample data, constant and doesn't change after init
    ///
    /// Constant bit rate sub-tracks (with a bit rate of 0) do not contain samples. As such, their
    /// group will not contain 4 sub-tracks.
    pub animated_track_data: *const u8,
    /// Bit offset of the current animated sub-track
    pub animated_track_data_bit_offset: u32,
}

impl SegmentSamplingContext {
    /// The animated data of the current key frame.
    #[inline(always)]
    pub const fn frame_animated_data(&self) -> *const u8 {
        self.animated_track_data
            .wrapping_add((self.animated_track_data_bit_offset / 8) as usize)
    }

    const fn null() -> Self {
        Self {
            format_per_track_data: core::ptr::null(),
            segment_range_data: core::ptr::null(),
            animated_track_data: core::ptr::null(),
            animated_track_data_bit_offset: 0,
        }
    }
}

/// `track_cache_v0` with 8 entries and 4 rounding modes.
pub struct TrackCache {
    /// Our cached values, `CACHE_SIZE` for each rounding mode
    cached_samples: MaybeUninit<[[Vector4f; CACHE_SIZE as usize]; NUM_ROUNDING_MODES]>,
    /// The index to write the next cache entry when we unpack
    ///
    /// Effective index value is modulo `CACHE_SIZE` what is stored here, guaranteed to never wrap
    cache_write_index: u32,
    /// The index to read the next cache entry when we consume
    ///
    /// Effective index value is modulo `CACHE_SIZE` what is stored here, guaranteed to never wrap
    cache_read_index: u32,
    /// How many we have left to unpack in total
    num_left_to_unpack: u32,
}

impl TrackCache {
    #[inline(always)]
    const fn new(num_left_to_unpack: u32) -> Self {
        Self {
            cached_samples: MaybeUninit::uninit(),
            cache_write_index: 0,
            cache_read_index: 0,
            num_left_to_unpack,
        }
    }

    /// Returns the number of cached entries.
    #[inline(always)]
    const fn num_cached(&self) -> u32 {
        self.cache_write_index.wrapping_sub(self.cache_read_index)
    }

    /// Pointer to the entry of a rounding mode; the index is below 8 and 4 more entries fit.
    #[inline(always)]
    const fn entry_ptr(&mut self, policy: SampleRoundingPolicy, cache_index: u32) -> *mut Vector4f {
        entry_ptr_from(self.base_ptr(), policy, cache_index)
    }

    /// The pointer that every entry pointer derives from: pointers to several entries that live at the same time
    /// must come from one `base_ptr`, since each `&mut self` call invalidates the pointers of the previous one.
    #[inline(always)]
    const fn base_ptr(&mut self) -> *mut Vector4f {
        self.cached_samples.as_mut_ptr().cast::<Vector4f>()
    }

    #[inline(always)]
    const fn consume(&mut self, policy: SampleRoundingPolicy) -> Vector4f {
        let cache_read_index = self.cache_read_index;
        self.cache_read_index += 1;
        // The writer must not return `PerTrack`, but in case it does, we interpolate: the cache has
        // no entries for it
        let rounding_mode = match policy {
            SampleRoundingPolicy::PerTrack => SampleRoundingPolicy::None as usize,
            _ => policy as usize,
        };
        let index = rounding_mode * CACHE_SIZE as usize + (cache_read_index % CACHE_SIZE) as usize;
        // SAFETY: the rounding mode is below `NUM_ROUNDING_MODES`, and the entry was written by an
        // unpack call before it is consumed.
        unsafe {
            self.cached_samples
                .as_ptr()
                .cast::<Vector4f>()
                .add(index)
                .read()
        }
    }
}

/// `unpack_segment_range_data`: 4 sub-tracks of segment range data into the SOA scratch.
///
/// Segment range is packed: min.xxxx, min.yyyy, min.zzzz, extent.xxxx, extent.yyyy, extent.zzzz.
///
/// About 9 cycles with AVX on Skylake (C++).
///
/// # Safety
/// `segment_range_data` must be valid for reads of 24 bytes.
#[inline(always)]
unsafe fn unpack_segment_range_data(
    segment_range_data: *const u8,
    scratch_offset: usize,
    output_scratch: &mut SegmentAnimatedScratch,
) {
    #[cfg(acl_x86)]
    let (min_xxxx, min_yyyy, min_zzzz, extent_xxxx, extent_yyyy, extent_zzzz) = {
        use acl_core::math::arch::{
            __m128i, _mm_cvtepi32_ps, _mm_loadl_epi64, _mm_loadu_si128, _mm_mul_ps, _mm_set_ps1,
            _mm_setzero_si128, _mm_unpackhi_epi8, _mm_unpackhi_epi16, _mm_unpacklo_epi8,
            _mm_unpacklo_epi16,
        };
        // SAFETY: the caller guarantees 24 readable bytes; SSE2 is part of the x86_64 baseline.
        unsafe {
            let min_xxxx_yyyy_zzzz_extent_xxxx_u8 =
                _mm_loadu_si128(segment_range_data.cast::<__m128i>());
            let extent_yyyy_zzzz_u8 = _mm_loadl_epi64(segment_range_data.add(16).cast::<__m128i>());

            // Convert from u8 to u32
            // With SSE4, `_mm_cvtepu8_epi32` would have the same instruction count: the C++ library
            // observed no measurable benefit
            let zero = _mm_setzero_si128();
            let min_xxxx_yyyy_u16 = _mm_unpacklo_epi8(min_xxxx_yyyy_zzzz_extent_xxxx_u8, zero);
            let min_zzzz_extent_xxxx_u16 =
                _mm_unpackhi_epi8(min_xxxx_yyyy_zzzz_extent_xxxx_u8, zero);
            let extent_yyyy_zzzz_u16 = _mm_unpacklo_epi8(extent_yyyy_zzzz_u8, zero);

            let normalization_value = _mm_set_ps1(INV_U8_MAX);
            let convert = |value_u32: __m128i| {
                Vector4f(_mm_mul_ps(_mm_cvtepi32_ps(value_u32), normalization_value))
            };
            (
                convert(_mm_unpacklo_epi16(min_xxxx_yyyy_u16, zero)),
                convert(_mm_unpackhi_epi16(min_xxxx_yyyy_u16, zero)),
                convert(_mm_unpacklo_epi16(min_zzzz_extent_xxxx_u16, zero)),
                convert(_mm_unpackhi_epi16(min_zzzz_extent_xxxx_u16, zero)),
                convert(_mm_unpacklo_epi16(extent_yyyy_zzzz_u16, zero)),
                convert(_mm_unpackhi_epi16(extent_yyyy_zzzz_u16, zero)),
            )
        }
    };
    #[cfg(target_arch = "aarch64")]
    let (min_xxxx, min_yyyy, min_zzzz, extent_xxxx, extent_yyyy, extent_zzzz) = {
        use core::arch::aarch64::{
            uint16x4_t, vcvtq_f32_u32, vget_high_u8, vget_high_u16, vget_low_u8, vget_low_u16,
            vld1_u8, vld1q_u8, vmovl_u8, vmovl_u16, vmulq_n_f32,
        };
        // SAFETY: the caller guarantees 24 readable bytes; NEON is part of the aarch64 baseline.
        unsafe {
            let min_xxxx_yyyy_zzzz_extent_xxxx_u8 = vld1q_u8(segment_range_data);
            let extent_yyyy_zzzz_u8 = vld1_u8(segment_range_data.add(16));

            // Convert from u8 to u32
            let min_xxxx_yyyy_u16 = vmovl_u8(vget_low_u8(min_xxxx_yyyy_zzzz_extent_xxxx_u8));
            let min_zzzz_extent_xxxx_u16 =
                vmovl_u8(vget_high_u8(min_xxxx_yyyy_zzzz_extent_xxxx_u8));
            let extent_yyyy_zzzz_u16 = vmovl_u8(extent_yyyy_zzzz_u8);

            let convert = |value_u16: uint16x4_t| {
                Vector4f(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(value_u16)), INV_U8_MAX))
            };
            (
                convert(vget_low_u16(min_xxxx_yyyy_u16)),
                convert(vget_high_u16(min_xxxx_yyyy_u16)),
                convert(vget_low_u16(min_zzzz_extent_xxxx_u16)),
                convert(vget_high_u16(min_zzzz_extent_xxxx_u16)),
                convert(vget_low_u16(extent_yyyy_zzzz_u16)),
                convert(vget_high_u16(extent_yyyy_zzzz_u16)),
            )
        }
    };
    #[cfg(acl_wasm_simd)]
    let (min_xxxx, min_yyyy, min_zzzz, extent_xxxx, extent_yyyy, extent_zzzz) = {
        use core::arch::wasm32::{
            f32x4_convert_i32x4, f32x4_mul, f32x4_splat, u16x8_load_extend_u8x8,
            u32x4_extend_high_u16x8, u32x4_extend_low_u16x8, v128,
        };
        // Load 8 bytes at a time and convert from u8 to u16
        // SAFETY: the caller guarantees 24 readable bytes.
        let [
            min_xxxx_yyyy_u16,
            min_zzzz_extent_xxxx_u16,
            extent_yyyy_zzzz_u16,
        ] = [0, 8, 16]
            .map(|offset| unsafe { u16x8_load_extend_u8x8(segment_range_data.add(offset)) });

        // Convert from u16 to u32, then to normalized floats
        let normalization_value = f32x4_splat(INV_U8_MAX);
        let convert = |value_u32: v128| {
            Vector4f(f32x4_mul(
                f32x4_convert_i32x4(value_u32),
                normalization_value,
            ))
        };
        (
            convert(u32x4_extend_low_u16x8(min_xxxx_yyyy_u16)),
            convert(u32x4_extend_high_u16x8(min_xxxx_yyyy_u16)),
            convert(u32x4_extend_low_u16x8(min_zzzz_extent_xxxx_u16)),
            convert(u32x4_extend_high_u16x8(min_zzzz_extent_xxxx_u16)),
            convert(u32x4_extend_low_u16x8(extent_yyyy_zzzz_u16)),
            convert(u32x4_extend_high_u16x8(extent_yyyy_zzzz_u16)),
        )
    };
    #[cfg(not(any(acl_x86, target_arch = "aarch64", acl_wasm_simd)))]
    let (min_xxxx, min_yyyy, min_zzzz, extent_xxxx, extent_yyyy, extent_zzzz) = {
        // SAFETY: the caller guarantees 24 readable bytes.
        let bytes = unsafe { segment_range_data.cast::<[u8; 24]>().read_unaligned() };
        let lanes = |offset: usize| {
            Vector4f::new(
                f32::from(bytes[offset]),
                f32::from(bytes[offset + 1]),
                f32::from(bytes[offset + 2]),
                f32::from(bytes[offset + 3]),
            )
            .mul_scalar(INV_U8_MAX)
        };
        (
            lanes(0),
            lanes(4),
            lanes(8),
            lanes(12),
            lanes(16),
            lanes(20),
        )
    };

    if PREFETCH_EARLY {
        // Prefetch the next cache line even if we don't have any data left
        // By the time we unpack again, it will have arrived in the CPU cache
        prefetch(segment_range_data.wrapping_add(64));
    }

    output_scratch.segment_range_min[scratch_offset] = min_xxxx;
    output_scratch.segment_range_min[scratch_offset + 2] = min_yyyy;
    output_scratch.segment_range_min[scratch_offset + 4] = min_zzzz;
    output_scratch.segment_range_extent[scratch_offset] = extent_xxxx;
    output_scratch.segment_range_extent[scratch_offset + 2] = extent_yyyy;
    output_scratch.segment_range_extent[scratch_offset + 4] = extent_zzzz;
}

/// `remap_segment_range_data4`
///
/// About 19 cycles with AVX on Skylake (C++).
///
/// We mask out the ranges that we ignore, not the remapped result. The result depends on the
/// unpacked values: if they stall (e.g. due to cache miss), masking it has to wait. Masking the
/// ranges is independent and so can happen for free if the scheduler window is long enough.
#[inline(always)]
fn remap_segment_range_data4(
    segment_scratch: &SegmentAnimatedScratch,
    scratch_offset: usize,
    range_reduction_masks: RangeReductionMasks,
    xxxx: &mut Vector4f,
    yyyy: &mut Vector4f,
    zzzz: &mut Vector4f,
) {
    let one_v = Vector4f::splat(1.0);

    let ignore_mask = range_reduction_masks.segment_mask();
    // Mask out the segment min we ignore
    let min_xxxx = ignore_mask.and_not(segment_scratch.segment_range_min[scratch_offset]);
    let min_yyyy = ignore_mask.and_not(segment_scratch.segment_range_min[scratch_offset + 2]);
    let min_zzzz = ignore_mask.and_not(segment_scratch.segment_range_min[scratch_offset + 4]);

    // Mask out the segment extent we ignore
    let extent_xxxx = Vector4f::select(
        ignore_mask,
        one_v,
        segment_scratch.segment_range_extent[scratch_offset],
    );
    let extent_yyyy = Vector4f::select(
        ignore_mask,
        one_v,
        segment_scratch.segment_range_extent[scratch_offset + 2],
    );
    let extent_zzzz = Vector4f::select(
        ignore_mask,
        one_v,
        segment_scratch.segment_range_extent[scratch_offset + 4],
    );

    // Remap
    *xxxx = xxxx.mul_add(extent_xxxx, min_xxxx);
    *yyyy = yyyy.mul_add(extent_yyyy, min_yyyy);
    *zzzz = zzzz.mul_add(extent_zzzz, min_zzzz);
}

/// `remap_clip_range_data4`
///
/// About 24 cycles with AVX on Skylake (C++).
///
/// # Safety
/// `clip_range_data` must be valid for reads of `num_to_unpack * 24 + 16` bytes.
#[inline(always)]
#[expect(clippy::too_many_arguments, reason = "mirrors the C++ signature")]
unsafe fn remap_clip_range_data4(
    clip_range_data: *const u8,
    num_to_unpack: u32,
    range_reduction_masks0: RangeReductionMasks,
    range_reduction_masks1: RangeReductionMasks,
    xxxx0: &mut Vector4f,
    yyyy0: &mut Vector4f,
    zzzz0: &mut Vector4f,
    xxxx1: &mut Vector4f,
    yyyy1: &mut Vector4f,
    zzzz1: &mut Vector4f,
) {
    // Always load 4x rotations, we might contain garbage in a few lanes but it's fine
    let load_size = num_to_unpack as usize * 4;

    let clip_range_mask0 = range_reduction_masks0.clip_mask();
    let clip_range_mask1 = range_reduction_masks1.clip_mask();

    // SAFETY: the caller guarantees the reads are in bounds.
    let (min_xxxx, min_yyyy, min_zzzz, extent_xxxx, extent_yyyy, extent_zzzz) = unsafe {
        (
            Vector4f::load(clip_range_data),
            Vector4f::load(clip_range_data.add(load_size)),
            Vector4f::load(clip_range_data.add(load_size * 2)),
            Vector4f::load(clip_range_data.add(load_size * 3)),
            Vector4f::load(clip_range_data.add(load_size * 4)),
            Vector4f::load(clip_range_data.add(load_size * 5)),
        )
    };

    // Mask out the clip ranges we ignore
    let min_xxxx0 = clip_range_mask0.and_not(min_xxxx);
    let min_yyyy0 = clip_range_mask0.and_not(min_yyyy);
    let min_zzzz0 = clip_range_mask0.and_not(min_zzzz);

    let min_xxxx1 = clip_range_mask1.and_not(min_xxxx);
    let min_yyyy1 = clip_range_mask1.and_not(min_yyyy);
    let min_zzzz1 = clip_range_mask1.and_not(min_zzzz);

    let one_v = Vector4f::splat(1.0);

    let extent_xxxx0 = Vector4f::select(clip_range_mask0, one_v, extent_xxxx);
    let extent_yyyy0 = Vector4f::select(clip_range_mask0, one_v, extent_yyyy);
    let extent_zzzz0 = Vector4f::select(clip_range_mask0, one_v, extent_zzzz);

    let extent_xxxx1 = Vector4f::select(clip_range_mask1, one_v, extent_xxxx);
    let extent_yyyy1 = Vector4f::select(clip_range_mask1, one_v, extent_yyyy);
    let extent_zzzz1 = Vector4f::select(clip_range_mask1, one_v, extent_zzzz);

    // Remap
    *xxxx0 = xxxx0.mul_add(extent_xxxx0, min_xxxx0);
    *yyyy0 = yyyy0.mul_add(extent_yyyy0, min_yyyy0);
    *zzzz0 = zzzz0.mul_add(extent_zzzz0, min_zzzz0);

    *xxxx1 = xxxx1.mul_add(extent_xxxx1, min_xxxx1);
    *yyyy1 = yyyy1.mul_add(extent_yyyy1, min_yyyy1);
    *zzzz1 = zzzz1.mul_add(extent_zzzz1, min_zzzz1);
}

/// The sample of a rotation sub-track with a constant bit rate: 16 bits per component stored in the
/// segment range data.
///
/// Segment range is packed: min.xxxx, min.yyyy, min.zzzz, extent.xxxx, extent.yyyy, extent.zzzz.
/// Our constant sample value is packed 8 bits in each group in the sample's lane. To load our
/// sample, we need to load:
/// - x: `(min.x[unpack_index] << 8) | min.y[unpack_index]`
/// - y: `(min.z[unpack_index] << 8) | extent.x[unpack_index]`
/// - z: `(extent.y[unpack_index] << 8) | extent.z[unpack_index]`
///
/// This is more complicated than if we were in AOS form but constant bit rates are somewhat rare
/// while nearly every sample has segment range information which is a lot simpler to load in SOA
/// form.
///
/// The caller offsets `shifted_segment_range_data` by `unpack_index`.
///
/// # Safety
/// `shifted_segment_range_data` must be valid for reads of 21 bytes.
#[inline(always)]
unsafe fn unpack_constant_bit_rate_rotation(shifted_segment_range_data: *const u8) -> Vector4f {
    // TODO: Use SIMD for this
    // Load min.xxxx, min.yyyy, 8 bytes, offset by our sample index such that the first byte is our
    // sample
    // Unpack low and interleave xxxx, yyyy, we end up with sample.x in our first lane as u16
    // Unpack low to convert to u32, sample.x lives in lane 0, repeat for sample.yz
    // Total of 2x loads (re-use first load and interleave high for sample.y), 5x unpack
    // Merge sample.xy together (1x shuffle)
    // Merge sample.xyz together (1x shuffle)
    // Convert to floats and normalize
    //
    // SAFETY: the caller guarantees 21 readable bytes.
    unsafe {
        let read = |offset: usize| u32::from(*shifted_segment_range_data.add(offset));
        let x = (read(0) << 8) | read(4);
        let y = (read(8) << 8) | read(12);
        let z = (read(16) << 8) | read(20);
        Vector4f::new(x as f32, y as f32, z as f32, 0.0).mul_scalar(INV_U16_MAX)
    }
}

/// `unpack_animated_quat`: unpacks up to 4 rotations of one segment, without range reduction.
///
/// Returns the masks of the samples that skip the segment and the clip range reduction.
///
/// # Safety
/// The sampling context must point into the clip and the clip must hold the samples.
#[inline(always)]
unsafe fn unpack_animated_quat<S: DecompressionSettings>(
    context: &PersistentContext,
    output_scratch: &mut [Vector4f; 4],
    num_to_unpack: u32,
    segment_sampling_context: &mut SegmentSamplingContext,
) -> RangeReductionMasks {
    let rotation_format = get_rotation_format::<S>(context.rotation_format);
    let num_raw_bit_rate_bits = num_raw_bit_rate_bits(get_version::<S>(context.version));
    let is_variable = is_rotation_format_variable_supported::<S>(rotation_format);

    let mut segment_range_ignore_mask = 0_u32;
    let mut clip_range_ignore_mask = 0_u32;

    let format_per_track_data = segment_sampling_context.format_per_track_data;
    let segment_range_data = segment_sampling_context.segment_range_data;
    let animated_track_data = segment_sampling_context.animated_track_data;
    let mut animated_track_data_bit_offset =
        segment_sampling_context.animated_track_data_bit_offset;

    // For SIMD, can we load constant samples and write them to scratch? Afterwards its the same as
    // packed on 16 bits
    // We get 4 short branches (test, cmp, 6x loads, 3x ORs, 3x writes, load immediate) followed by
    // a common code path for all 4 samples
    // Maybe we can write in SOA order directly, and we could even write the scaling value per lane,
    // load ones multiply 3 times for xyz in SOA
    //
    // SAFETY: the caller guarantees the data is in bounds.
    unsafe {
        for unpack_index in 0..num_to_unpack {
            let rotation_as_vec;
            if is_variable {
                // Bits [5, 6] hold the dropped component with the quatf_drop_largest_variable
                // format
                let num_bits_at_bit_rate =
                    u32::from(*format_per_track_data.add(unpack_index as usize)) & 0x1F;

                let sample_segment_range_ignore_mask;
                let sample_clip_range_ignore_mask;
                if num_bits_at_bit_rate == 0 {
                    // Constant bit rate
                    rotation_as_vec = unpack_constant_bit_rate_rotation(
                        segment_range_data.add(unpack_index as usize),
                    );
                    sample_segment_range_ignore_mask = 0xFF; // Ignore segment range
                    sample_clip_range_ignore_mask = 0x00;
                } else if num_bits_at_bit_rate == num_raw_bit_rate_bits {
                    // Raw bit rate
                    rotation_as_vec = unpack_vector3_96_unsafe(
                        animated_track_data,
                        animated_track_data_bit_offset,
                    );
                    animated_track_data_bit_offset += 96;
                    sample_segment_range_ignore_mask = 0xFF; // Ignore segment range
                    sample_clip_range_ignore_mask = 0xFF; // Ignore clip range
                } else {
                    rotation_as_vec = unpack_vector3_uxx_unsafe(
                        num_bits_at_bit_rate,
                        animated_track_data,
                        animated_track_data_bit_offset,
                    );
                    animated_track_data_bit_offset += num_bits_at_bit_rate * 3;
                    sample_segment_range_ignore_mask = 0x00;
                    sample_clip_range_ignore_mask = 0x00;
                }

                // Masks are used in little endian format so the first sample is in the LSB end
                segment_range_ignore_mask |= sample_segment_range_ignore_mask << (unpack_index * 8);
                clip_range_ignore_mask |= sample_clip_range_ignore_mask << (unpack_index * 8);
            } else if is_rotation_format_full_supported::<S>(rotation_format) {
                rotation_as_vec =
                    unpack_vector4_128_unsafe(animated_track_data, animated_track_data_bit_offset);
                animated_track_data_bit_offset += 128;
            } else {
                // quatf_drop_w_full or quatf_drop_largest_full
                rotation_as_vec =
                    unpack_vector3_96_unsafe(animated_track_data, animated_track_data_bit_offset);
                animated_track_data_bit_offset += 96;
            }

            *output_scratch.as_mut_ptr().add(unpack_index as usize) = rotation_as_vec;
        }
    }

    // On x86/x64 we do not prefetch here: `unpack_rotation_group` prefetches the next metadata and
    // animated data behind its square-roots and divisions
    // If our format is full precision, we have at most 4 samples per cache line
    // If our format is drop W, we have at most 5.33 samples per cache line

    if PREFETCH_EARLY {
        // Prefetch the next cache line even if we don't have any data left
        // By the time we unpack again, it will have arrived in the CPU cache
        //
        // If our pointer was already aligned to a cache line before we unpacked our 4 values, it
        // now points to the first byte of the next cache line. Any offset between 0-63 will fetch
        // it. If our pointer had some offset into a cache line, we might have spanned 2 cache
        // lines. If this happens, we probably already read some data from the next cache line in
        // which case we don't need to prefetch it and we can go to the next one. Any offset after
        // the end of this cache line will fetch it. For safety, we prefetch 63 bytes ahead.
        prefetch(
            animated_track_data.wrapping_add((animated_track_data_bit_offset / 8) as usize + 63),
        );
        if is_variable {
            prefetch(format_per_track_data.wrapping_add(64));
        }
    }

    if is_variable {
        // Skip our used metadata data, all groups are padded to 4 elements
        segment_sampling_context.format_per_track_data = format_per_track_data.wrapping_add(4);
    }

    segment_sampling_context.animated_track_data_bit_offset = animated_track_data_bit_offset;

    if is_variable {
        // Skip our used segment range data, all groups are padded to 4 elements
        segment_sampling_context.segment_range_data = segment_range_data.wrapping_add(6 * 4);
        RangeReductionMasks::new(segment_range_ignore_mask, clip_range_ignore_mask)
    } else {
        RangeReductionMasks::zero()
    }
}

/// `unpack_single_animated_quat`: one rotation of a group, without the cache.
///
/// # Safety
/// The sampling contexts must point into the clip and the clip must hold the samples.
#[inline(always)]
unsafe fn unpack_single_animated_quat<S: DecompressionSettings>(
    context: &PersistentContext,
    unpack_index: u32,
    group_size: u32,
    clip_range_data: *const u8,
    segment_sampling_context: &SegmentSamplingContext,
) -> Vector4f {
    let rotation_format = get_rotation_format::<S>(context.rotation_format);
    let num_raw_bit_rate_bits = num_raw_bit_rate_bits(get_version::<S>(context.version));

    let mut segment_range_ignore_mask = 0_u32;
    let mut clip_range_ignore_mask = 0_u32;

    let format_per_track_data = segment_sampling_context.format_per_track_data;
    let mut segment_range_data = segment_sampling_context.segment_range_data;
    let animated_track_data = segment_sampling_context.animated_track_data;
    let mut animated_track_data_bit_offset =
        segment_sampling_context.animated_track_data_bit_offset;

    // SAFETY: the caller guarantees the data is in bounds.
    unsafe {
        let mut rotation_as_vec;
        if is_rotation_format_variable_supported::<S>(rotation_format) {
            // Skip the samples before ours in the group
            // TODO: Can we do an alternate more efficient implementation? We want to increment by
            // one if num bits == 31
            let mut skip_size = 0;
            for skip_index in 0..unpack_index.min(3) {
                // Bits [5, 6] can hold the dropped component
                let num_bits_at_bit_rate =
                    u32::from(*format_per_track_data.add(skip_index as usize)) & 0x1F;
                skip_size += if num_bits_at_bit_rate == num_raw_bit_rate_bits {
                    32
                } else {
                    num_bits_at_bit_rate
                };
            }

            // Skip prior samples
            animated_track_data_bit_offset += skip_size * 3;

            let num_bits_at_bit_rate =
                u32::from(*format_per_track_data.add(unpack_index as usize)) & 0x1F;

            if num_bits_at_bit_rate == 0 {
                // Constant bit rate
                rotation_as_vec = unpack_constant_bit_rate_rotation(
                    segment_range_data.add(unpack_index as usize),
                );
                segment_range_ignore_mask = 0xFF; // Ignore segment range
                clip_range_ignore_mask = 0x00;
            } else if num_bits_at_bit_rate == num_raw_bit_rate_bits {
                // Raw bit rate
                rotation_as_vec =
                    unpack_vector3_96_unsafe(animated_track_data, animated_track_data_bit_offset);
                segment_range_ignore_mask = 0xFF; // Ignore segment range
                clip_range_ignore_mask = 0xFF; // Ignore clip range
            } else {
                rotation_as_vec = unpack_vector3_uxx_unsafe(
                    num_bits_at_bit_rate,
                    animated_track_data,
                    animated_track_data_bit_offset,
                );
            }
        } else if is_rotation_format_full_supported::<S>(rotation_format) {
            animated_track_data_bit_offset += unpack_index * 128;
            rotation_as_vec =
                unpack_vector4_128_unsafe(animated_track_data, animated_track_data_bit_offset);
        } else {
            // quatf_drop_w_full or quatf_drop_largest_full
            animated_track_data_bit_offset += unpack_index * 96;
            rotation_as_vec =
                unpack_vector3_96_unsafe(animated_track_data, animated_track_data_bit_offset);
        }

        // Remap within our ranges
        if is_rotation_format_variable_supported::<S>(rotation_format) {
            if context.has_segments && segment_range_ignore_mask == 0 {
                // Segment range is packed: min.xxxx, min.yyyy, min.zzzz, extent.xxxx, extent.yyyy,
                // extent.zzzz
                segment_range_data = segment_range_data.add(unpack_index as usize); // Offset to our sample
                let read = |offset: usize| f32::from(*segment_range_data.add(offset));
                let segment_range_min =
                    Vector4f::new(read(0), read(4), read(8), 0.0).mul_scalar(INV_U8_MAX);
                let segment_range_extent =
                    Vector4f::new(read(12), read(16), read(20), 0.0).mul_scalar(INV_U8_MAX);
                rotation_as_vec = rotation_as_vec.mul_add(segment_range_extent, segment_range_min);
            }

            if clip_range_ignore_mask == 0 {
                let clip_range = clip_range_data.cast::<f32>().add(unpack_index as usize); // Offset to our sample
                let group_size = group_size as usize;
                let read = |offset: usize| clip_range.add(offset).read_unaligned();
                let clip_range_min =
                    Vector4f::new(read(0), read(group_size), read(group_size * 2), 0.0);
                let clip_range_extent = Vector4f::new(
                    read(group_size * 3),
                    read(group_size * 4),
                    read(group_size * 5),
                    0.0,
                );
                rotation_as_vec = rotation_as_vec.mul_add(clip_range_extent, clip_range_min);
            }
        }

        rotation_as_vec
    }
}

/// `unpack_grouped_animated_vector3`
///
/// Unpacks a group of up to 4 translations or scales of one segment. The caller moves the clip
/// range data pointer since both segments share it.
///
/// # Safety
/// The sampling contexts must point into the clip and the clip must hold the samples.
#[inline(always)]
unsafe fn unpack_grouped_animated_vector3<A: VectorAdapter>(
    context: &PersistentContext,
    output_scratch: &mut [Vector4f; 4],
    num_to_unpack: u32,
    clip_range_data: *const u8,
    segment_sampling_context: &mut SegmentSamplingContext,
) {
    let format = get_vector_format::<A>(if A::IS_SCALE {
        context.scale_format
    } else {
        context.translation_format
    });

    let mut format_per_track_data = segment_sampling_context.format_per_track_data;
    let mut segment_range_data = segment_sampling_context.segment_range_data;
    let animated_track_data = segment_sampling_context.animated_track_data;
    let mut animated_track_data_bit_offset =
        segment_sampling_context.animated_track_data_bit_offset;
    let mut clip_range_data = clip_range_data;

    // TODO: Unpack segment ranges in bulk
    // Similar to what we do for rotations, we could swizzle the data for ranges and store in SoA
    // form when we have a full group of 4 (TBD if its worth it for partial groups)
    // We almost always unpack segment range data when we have segments since we are rarely constant
    // or raw
    // This would make it easy to unpack with AVX
    // AVX2 adds support for _mm256_cvtepi8_epi32 which could fold the load+cvt into a single
    // instruction
    // We could interleave range unpacking for both segments
    // Store unpacked range on the stack in AoS form
    // Range remap would then be cheap, mul+add loading directly from memory with SSE with 2 extra
    // loads on NEON
    // We could remove the need to branch to apply it if we can somehow fixup the load ptr to point
    // to constants perhaps with a cmp+cmov but I suspect the branch might still win since it'll be
    // predicted
    // For clip ranges, we almost always apply them as well meaning the branch is predicted but we
    // could benefit from moving the loads earlier. They might cache miss like the sample loads and
    // we could hide their latency.
    //
    // SAFETY: the caller guarantees the data is in bounds.
    unsafe {
        for unpack_index in 0..num_to_unpack as usize {
            let mut sample;
            if is_vector_format_variable_supported::<A>(format) {
                let mut num_bits_at_bit_rate = u32::from(*format_per_track_data);
                format_per_track_data = format_per_track_data.add(1);

                // We retain a branch for constant unpacking as it is generally correctly predicted
                // by the processor and this yields a small improvement over a branchless approach.
                // We have no branch to choose between raw/variable as the instructions to unpack
                // them are quite similar and can be folded together cheaply.
                if num_bits_at_bit_rate == 0 {
                    // Constant bit rate
                    sample = unpack_vector3_u48_unsafe(segment_range_data);
                } else {
                    // Remap 31 to 32, see `num_raw_bit_rate_bits`
                    num_bits_at_bit_rate = if num_bits_at_bit_rate >= 31 {
                        32
                    } else {
                        num_bits_at_bit_rate
                    };
                    sample = unpack_vector3_mixed_unsafe(
                        num_bits_at_bit_rate,
                        animated_track_data,
                        animated_track_data_bit_offset,
                    );
                    animated_track_data_bit_offset += num_bits_at_bit_rate * 3;
                }

                // Remap within our ranges
                if context.has_segments {
                    // If we aren't raw or constant (32 or 0 bits), apply segment range remapping
                    if num_bits_at_bit_rate & 0x1F != 0 {
                        let segment_range_min = unpack_vector3_u24_unsafe(segment_range_data);
                        let segment_range_extent =
                            unpack_vector3_u24_unsafe(segment_range_data.add(3));
                        sample = sample.mul_add(segment_range_extent, segment_range_min);
                    }
                    segment_range_data = segment_range_data.add(6);
                }

                // If we aren't raw (32 bits), apply clip range remapping
                if num_bits_at_bit_rate & 0x20 == 0 {
                    let clip_range_min = Vector4f::load(clip_range_data);
                    let clip_range_extent = Vector4f::load(clip_range_data.add(12));
                    sample = sample.mul_add(clip_range_extent, clip_range_min);
                }

                clip_range_data = clip_range_data.add(24);
            } else if A::is_vector_format_supported(acl_core::types::VectorFormat::Vector3fFull) {
                sample =
                    unpack_vector3_96_unsafe(animated_track_data, animated_track_data_bit_offset);
                animated_track_data_bit_offset += 96;
            } else {
                sample = Vector4f::zero();
            }

            // TODO: Fill in W component with something sensible?
            *output_scratch.as_mut_ptr().add(unpack_index) = sample;
        }
    }

    // Update our pointers
    segment_sampling_context.format_per_track_data = format_per_track_data;
    segment_sampling_context.segment_range_data = segment_range_data;
    segment_sampling_context.animated_track_data_bit_offset = animated_track_data_bit_offset;

    // Prefetch the next cache line even if we don't have any data left
    // By the time we unpack again, it will have arrived in the CPU cache
    //
    // If our pointer was already aligned to a cache line before we unpacked our 4 values, it now
    // points to the first byte of the next cache line. Any offset between 0-63 will fetch it.
    // If our pointer had some offset into a cache line, we might have spanned 2 cache lines. If
    // this happens, we probably already read some data from the next cache line in which case we
    // don't need to prefetch it and we can go to the next one. Any offset after the end of this
    // cache line will fetch it. For safety, we prefetch 63 bytes ahead.
    // Prefetch 4 samples ahead in all levels of the CPU cache
    prefetch(format_per_track_data.wrapping_add(60));
    prefetch(animated_track_data.wrapping_add((animated_track_data_bit_offset / 8) as usize + 63));
    prefetch(segment_range_data.wrapping_add(48));
}

/// `unpack_single_animated_vector3`
///
/// Unpacks a single translation or scale within a group, without the cache.
///
/// # Safety
/// The sampling contexts must point into the clip and the clip must hold the samples.
#[inline(always)]
unsafe fn unpack_single_animated_vector3<A: VectorAdapter>(
    context: &PersistentContext,
    unpack_index: u32,
    clip_range_data: *const u8,
    segment_sampling_context: &SegmentSamplingContext,
) -> Vector4f {
    let format = get_vector_format::<A>(if A::IS_SCALE {
        context.scale_format
    } else {
        context.translation_format
    });
    let num_raw_bit_rate_bits = num_raw_bit_rate_bits(get_version::<A::Settings>(context.version));

    let format_per_track_data = segment_sampling_context.format_per_track_data;
    let mut segment_range_data = segment_sampling_context.segment_range_data;
    let animated_track_data = segment_sampling_context.animated_track_data;
    let mut animated_track_data_bit_offset =
        segment_sampling_context.animated_track_data_bit_offset;
    let mut clip_range_data = clip_range_data;

    // SAFETY: the caller guarantees the data is in bounds.
    unsafe {
        // Range ignore flags are used to skip range normalization at the clip and/or segment levels
        // Each sample has two bits like so:
        // - 0x01 = ignore segment level
        // - 0x02 = ignore clip level
        let range_ignore_flags;
        let mut sample;
        if is_vector_format_variable_supported::<A>(format) {
            // Skip the samples before ours in the group
            // TODO: Can we do an alternate more efficient implementation? We want to increment by
            // one if num bits == 31
            let mut skip_size = 0;
            for skip_index in 0..unpack_index.min(3) {
                let num_bits_at_bit_rate =
                    u32::from(*format_per_track_data.add(skip_index as usize));
                skip_size += if num_bits_at_bit_rate == num_raw_bit_rate_bits {
                    32
                } else {
                    num_bits_at_bit_rate
                };
            }

            // Skip prior samples
            animated_track_data_bit_offset += skip_size * 3;
            segment_range_data = segment_range_data.add(6 * unpack_index as usize);
            clip_range_data = clip_range_data.add(24 * unpack_index as usize);

            let num_bits_at_bit_rate = u32::from(*format_per_track_data.add(unpack_index as usize));

            if num_bits_at_bit_rate == 0 {
                // Constant bit rate
                sample = unpack_vector3_u48_unsafe(segment_range_data);
                range_ignore_flags = 0x01; // Skip segment only
            } else if num_bits_at_bit_rate == num_raw_bit_rate_bits {
                // Raw bit rate
                sample =
                    unpack_vector3_96_unsafe(animated_track_data, animated_track_data_bit_offset);
                range_ignore_flags = 0x03; // Skip clip and segment
            } else {
                sample = unpack_vector3_uxx_unsafe(
                    num_bits_at_bit_rate,
                    animated_track_data,
                    animated_track_data_bit_offset,
                );
                range_ignore_flags = 0x00; // Don't skip range reduction
            }
        } else {
            // vector3f_full
            animated_track_data_bit_offset += unpack_index * 96;
            sample = unpack_vector3_96_unsafe(animated_track_data, animated_track_data_bit_offset);
            range_ignore_flags = 0x03; // Skip clip and segment
        }

        // Remap within our ranges
        if is_vector_format_variable_supported::<A>(format) {
            if context.has_segments && range_ignore_flags & 0x01 == 0 {
                // Apply segment range remapping
                let segment_range_min = unpack_vector3_u24_unsafe(segment_range_data);
                let segment_range_extent = unpack_vector3_u24_unsafe(segment_range_data.add(3));
                sample = sample.mul_add(segment_range_extent, segment_range_min);
            }

            if range_ignore_flags & 0x02 == 0 {
                // Apply clip range remapping
                let clip_range_min = Vector4f::load(clip_range_data);
                let clip_range_extent = Vector4f::load(clip_range_data.add(12));
                sample = sample.mul_add(clip_range_extent, clip_range_min);
            }
        }

        sample
    }
}

/// `unpack_uniform_scale_sample`: returns the sample and the number of animated bits it uses.
///
/// A uniform scale (vqsf) stores a single component for each scale sub-track:
/// - The constant bit rate sample in the segment range data: 16 bits (2 bytes)
/// - The segment range data: min.x and extent.x with 8 bits each (2 bytes)
/// - The clip range data: min.x and extent.x as floats (8 bytes)
/// - The animated sample: `num_bits_at_bit_rate` bits, or 32 bits when raw or with full precision
///
/// The compressor keeps the same value in x, y, and z. To return the same value as a vector3
/// sub-track would, we use the same vector math. The value is in each of the 4 lanes.
///
/// `num_bits_at_bit_rate` is the value in the per track metadata, or 32 with full precision.
///
/// # Safety
/// The pointers must hold the sample data.
#[inline(always)]
unsafe fn unpack_uniform_scale_sample(
    mut num_bits_at_bit_rate: u32,
    has_segments: bool,
    is_variable: bool,
    segment_range_data: *const u8,
    animated_track_data: *const u8,
    animated_track_data_bit_offset: u32,
    clip_range_data: *const u8,
) -> (Vector4f, u32) {
    // SAFETY: the caller guarantees the data is in bounds.
    unsafe {
        if !is_variable {
            return (
                Vector4f::splat(unpack_scalarf_32_unsafe(
                    animated_track_data,
                    animated_track_data_bit_offset,
                )),
                32,
            );
        }

        let (mut sample, num_animated_bits) = if num_bits_at_bit_rate == 0 {
            // Constant bit rate: the sample is in the segment range data, 16 bits
            let sample_u16 = segment_range_data.cast::<u16>().read_unaligned();
            (
                Vector4f::splat(f32::from(sample_u16)).mul_scalar(INV_U16_MAX),
                0,
            )
        } else {
            // Remap 31 to 32, see `num_raw_bit_rate_bits`
            num_bits_at_bit_rate = if num_bits_at_bit_rate >= 31 {
                32
            } else {
                num_bits_at_bit_rate
            };
            let sample = if num_bits_at_bit_rate == 32 {
                Vector4f::splat(unpack_scalarf_32_unsafe(
                    animated_track_data,
                    animated_track_data_bit_offset,
                ))
            } else {
                Vector4f::splat(unpack_scalarf_uxx_unsafe(
                    num_bits_at_bit_rate,
                    animated_track_data,
                    animated_track_data_bit_offset,
                ))
            };
            (sample, num_bits_at_bit_rate)
        };

        // If we aren't raw or constant (32 or 0 bits), apply segment range remapping
        if has_segments && num_bits_at_bit_rate & 0x1F != 0 {
            let segment_range_min =
                Vector4f::splat(f32::from(*segment_range_data)).mul_scalar(INV_U8_MAX);
            let segment_range_extent =
                Vector4f::splat(f32::from(*segment_range_data.add(1))).mul_scalar(INV_U8_MAX);
            sample = sample.mul_add(segment_range_extent, segment_range_min);
        }

        // If we aren't raw (32 bits), apply clip range remapping
        if num_bits_at_bit_rate & 0x20 == 0 {
            let clip_range_min = Vector4f::broadcast(clip_range_data);
            let clip_range_extent = Vector4f::broadcast(clip_range_data.add(4));
            sample = sample.mul_add(clip_range_extent, clip_range_min);
        }

        (sample, num_animated_bits)
    }
}

/// `unpack_grouped_animated_uniform_scale`
///
/// Unpacks a group of up to 4 uniform scale samples. Each value is in all 4 lanes. The caller moves
/// the clip range data pointer, like with `unpack_grouped_animated_vector3`.
///
/// # Safety
/// The sampling contexts must point into the clip and the clip must hold the samples.
#[inline(always)]
unsafe fn unpack_grouped_animated_uniform_scale<A: VectorAdapter>(
    context: &PersistentContext,
    output_scratch: &mut [Vector4f; 4],
    num_to_unpack: u32,
    clip_range_data: *const u8,
    segment_sampling_context: &mut SegmentSamplingContext,
) {
    let format = get_vector_format::<A>(context.scale_format);
    let is_variable = is_vector_format_variable_supported::<A>(format);
    let has_segments = context.has_segments;

    let mut format_per_track_data = segment_sampling_context.format_per_track_data;
    let mut segment_range_data = segment_sampling_context.segment_range_data;
    let animated_track_data = segment_sampling_context.animated_track_data;
    let mut animated_track_data_bit_offset =
        segment_sampling_context.animated_track_data_bit_offset;
    let mut clip_range_data = clip_range_data;

    // SAFETY: the caller guarantees the data is in bounds.
    unsafe {
        for unpack_index in 0..num_to_unpack as usize {
            let mut num_bits_at_bit_rate = 32;
            if is_variable {
                num_bits_at_bit_rate = u32::from(*format_per_track_data);
                format_per_track_data = format_per_track_data.add(1);
            }

            let (sample, num_animated_bits) = unpack_uniform_scale_sample(
                num_bits_at_bit_rate,
                has_segments,
                is_variable,
                segment_range_data,
                animated_track_data,
                animated_track_data_bit_offset,
                clip_range_data,
            );
            animated_track_data_bit_offset += num_animated_bits;

            if is_variable {
                if has_segments {
                    segment_range_data =
                        segment_range_data.add(UNIFORM_SCALE_SEGMENT_RANGE_DATA_SIZE);
                }
                clip_range_data = clip_range_data.add(UNIFORM_SCALE_CLIP_RANGE_DATA_SIZE);
            }

            *output_scratch.as_mut_ptr().add(unpack_index) = sample;
        }
    }

    // Update our pointers
    segment_sampling_context.format_per_track_data = format_per_track_data;
    segment_sampling_context.segment_range_data = segment_range_data;
    segment_sampling_context.animated_track_data_bit_offset = animated_track_data_bit_offset;

    // Prefetch the next cache line even if we don't have any data left
    // By the time we unpack again, it will have arrived in the CPU cache
    prefetch(format_per_track_data.wrapping_add(60));
    prefetch(animated_track_data.wrapping_add((animated_track_data_bit_offset / 8) as usize + 63));
    prefetch(segment_range_data.wrapping_add(48));
}

/// `unpack_single_animated_uniform_scale`
///
/// Unpacks a single uniform scale sample within a group. The value is in all 4 lanes.
///
/// # Safety
/// The sampling contexts must point into the clip and the clip must hold the samples.
#[inline(always)]
unsafe fn unpack_single_animated_uniform_scale<A: VectorAdapter>(
    context: &PersistentContext,
    unpack_index: u32,
    clip_range_data: *const u8,
    segment_sampling_context: &SegmentSamplingContext,
) -> Vector4f {
    let format = get_vector_format::<A>(context.scale_format);
    let is_variable = is_vector_format_variable_supported::<A>(format);
    let has_segments = context.has_segments;

    let format_per_track_data = segment_sampling_context.format_per_track_data;
    let mut segment_range_data = segment_sampling_context.segment_range_data;
    let animated_track_data = segment_sampling_context.animated_track_data;
    let mut animated_track_data_bit_offset =
        segment_sampling_context.animated_track_data_bit_offset;
    let mut clip_range_data = clip_range_data;

    // SAFETY: the caller guarantees the data is in bounds.
    unsafe {
        let num_bits_at_bit_rate = if is_variable {
            // Skip prior samples
            for skip_index in 0..unpack_index as usize {
                let num_bits = u32::from(*format_per_track_data.add(skip_index));
                animated_track_data_bit_offset += if num_bits >= 31 { 32 } else { num_bits };
            }

            if has_segments {
                segment_range_data = segment_range_data
                    .add(UNIFORM_SCALE_SEGMENT_RANGE_DATA_SIZE * unpack_index as usize);
            }
            clip_range_data =
                clip_range_data.add(UNIFORM_SCALE_CLIP_RANGE_DATA_SIZE * unpack_index as usize);

            u32::from(*format_per_track_data.add(unpack_index as usize))
        } else {
            animated_track_data_bit_offset += unpack_index * 32;
            32
        };

        unpack_uniform_scale_sample(
            num_bits_at_bit_rate,
            has_segments,
            is_variable,
            segment_range_data,
            animated_track_data,
            animated_track_data_bit_offset,
            clip_range_data,
        )
        .0
    }
}

/// `count_animated_group_bit_size`: the number of bits per component of the groups to skip in both
/// segments.
///
/// # Safety
/// Both pointers must hold `num_groups_to_skip * 4` bytes.
#[inline(always)]
unsafe fn count_animated_group_bit_size(
    num_raw_bit_rate_bits: u32,
    format_per_track_data0: *const u8,
    format_per_track_data1: *const u8,
    num_groups_to_skip: u32,
) -> (u32, u32) {
    let mut group_bit_size_per_component0 = 0;
    let mut group_bit_size_per_component1 = 0;
    // SAFETY: the caller guarantees the reads are in bounds.
    unsafe {
        // TODO: Can we do an alternate more efficient implementation? We want to increment by one
        // if num bits == 31
        for index in 0..(num_groups_to_skip * 4) as usize {
            // Bits [5, 6] can hold the dropped rotation component
            let num_bits_at_bit_rate0 = u32::from(*format_per_track_data0.add(index)) & 0x1F;
            let num_bits_at_bit_rate1 = u32::from(*format_per_track_data1.add(index)) & 0x1F;
            group_bit_size_per_component0 += if num_bits_at_bit_rate0 == num_raw_bit_rate_bits {
                32
            } else {
                num_bits_at_bit_rate0
            };
            group_bit_size_per_component1 += if num_bits_at_bit_rate1 == num_raw_bit_rate_bits {
                32
            } else {
                num_bits_at_bit_rate1
            };
        }
    }
    (group_bit_size_per_component0, group_bit_size_per_component1)
}

/// `animated_track_cache_v0`
///
/// Unpacks the animated sub-tracks in groups of 4, interpolates them, and caches the results. A
/// cache has room for one sample per rounding mode. The sampling contexts at index 0 and 1 are the
/// ones of the two key frames that we interpolate, which are in the same segment most of the time.
pub struct AnimatedTrackCache {
    pub rotations: TrackCache,
    pub translations: TrackCache,
    pub scales: TrackCache,

    /// Range information of the current sub-track in the clip, for each sub-track type
    ///
    /// Data is ordered in groups of 4 like in `SegmentSamplingContext`, without padding: the last
    /// group might be less than 4 sub-tracks.
    pub clip_range_data_rotations: *const u8,
    pub clip_range_data_translations: *const u8,
    pub clip_range_data_scales: *const u8,

    pub segment_sampling_context_rotations: [SegmentSamplingContext; 2],
    pub segment_sampling_context_translations: [SegmentSamplingContext; 2],
    pub segment_sampling_context_scales: [SegmentSamplingContext; 2],
}

impl AnimatedTrackCache {
    /// `initialize`
    #[inline(always)]
    pub fn new<S: DecompressionSettings>(context: &PersistentContext) -> Self {
        let transform_header_ptr = context.transform_header();
        let segment0 = context.segment_headers[0];
        let segment1 = context.segment_headers[1];
        // SAFETY: the context was seeked, its segment headers point into the clip.
        let (rotation_bit_size0, rotation_bit_size1, translation_bit_size0, translation_bit_size1) = unsafe {
            (
                super::context::read_u32(segment0, segment_header::ANIMATED_ROTATION_BIT_SIZE),
                super::context::read_u32(segment1, segment_header::ANIMATED_ROTATION_BIT_SIZE),
                super::context::read_u32(segment0, segment_header::ANIMATED_TRANSLATION_BIT_SIZE),
                super::context::read_u32(segment1, segment_header::ANIMATED_TRANSLATION_BIT_SIZE),
            )
        };

        let num_animated_rotation_sub_tracks =
            context.transform_header_u32(transform_header::NUM_ANIMATED_ROTATION_SUB_TRACKS);
        let num_animated_translation_sub_tracks =
            context.transform_header_u32(transform_header::NUM_ANIMATED_TRANSLATION_SUB_TRACKS);
        let num_animated_scale_sub_tracks =
            context.transform_header_u32(transform_header::NUM_ANIMATED_SCALE_SUB_TRACKS);

        let animated_track_data0 = context.animated_track_data[0];
        let animated_track_data1 = context.animated_track_data[1];

        let clip_range_data_rotations = transform_header_ptr.wrapping_add(
            context.transform_header_u32(transform_header::CLIP_RANGE_DATA_OFFSET) as usize,
        );

        let format_per_track_data_rotations0 = context.format_per_track_data[0];
        let segment_range_data_rotations0 = context.segment_range_data[0];
        let animated_track_data_bit_offset_rotations0 = context.key_frame_bit_offsets[0];

        let format_per_track_data_rotations1 = context.format_per_track_data[1];
        let segment_range_data_rotations1 = context.segment_range_data[1];
        let animated_track_data_bit_offset_rotations1 = context.key_frame_bit_offsets[1];

        let segment_sampling_context_rotations = [
            SegmentSamplingContext {
                format_per_track_data: format_per_track_data_rotations0,
                segment_range_data: segment_range_data_rotations0,
                animated_track_data: animated_track_data0,
                animated_track_data_bit_offset: animated_track_data_bit_offset_rotations0,
            },
            SegmentSamplingContext {
                format_per_track_data: format_per_track_data_rotations1,
                segment_range_data: segment_range_data_rotations1,
                animated_track_data: animated_track_data1,
                animated_track_data_bit_offset: animated_track_data_bit_offset_rotations1,
            },
        ];

        let rotation_format = get_rotation_format::<S>(context.rotation_format);
        let are_rotations_variable = is_rotation_format_variable_supported::<S>(rotation_format);

        let num_animated_rotation_sub_tracks_padded =
            num_animated_rotation_sub_tracks.next_multiple_of(4) as usize;

        // Translation range data follows rotations, no padding
        let rotation_clip_range_data_size = if are_rotations_variable { 24 } else { 0 };
        let clip_range_data_translations = clip_range_data_rotations.wrapping_add(
            num_animated_rotation_sub_tracks as usize * rotation_clip_range_data_size,
        );

        // Rotation metadata is padded to 4 sub-tracks (1 byte each)
        let rotation_per_track_metadata_size = usize::from(are_rotations_variable);
        let format_per_track_data_translations0 = format_per_track_data_rotations0.wrapping_add(
            num_animated_rotation_sub_tracks_padded * rotation_per_track_metadata_size,
        );
        let format_per_track_data_translations1 = format_per_track_data_rotations1.wrapping_add(
            num_animated_rotation_sub_tracks_padded * rotation_per_track_metadata_size,
        );

        // Rotation range data is padded to 4 sub-tracks (6 bytes each)
        let rotation_segment_range_data_size = if are_rotations_variable { 6 } else { 0 };
        let segment_range_data_translations0 = segment_range_data_rotations0.wrapping_add(
            num_animated_rotation_sub_tracks_padded * rotation_segment_range_data_size,
        );
        let segment_range_data_translations1 = segment_range_data_rotations1.wrapping_add(
            num_animated_rotation_sub_tracks_padded * rotation_segment_range_data_size,
        );

        let animated_track_data_bit_offset_translations0 =
            animated_track_data_bit_offset_rotations0.wrapping_add(rotation_bit_size0);
        let animated_track_data_bit_offset_translations1 =
            animated_track_data_bit_offset_rotations1.wrapping_add(rotation_bit_size1);

        // Every sub-track uses the same base animated track data pointer
        let segment_sampling_context_translations = [
            SegmentSamplingContext {
                format_per_track_data: format_per_track_data_translations0,
                segment_range_data: segment_range_data_translations0,
                animated_track_data: animated_track_data0,
                animated_track_data_bit_offset: animated_track_data_bit_offset_translations0,
            },
            SegmentSamplingContext {
                format_per_track_data: format_per_track_data_translations1,
                segment_range_data: segment_range_data_translations1,
                animated_track_data: animated_track_data1,
                animated_track_data_bit_offset: animated_track_data_bit_offset_translations1,
            },
        ];

        let (clip_range_data_scales, segment_sampling_context_scales) = if context.has_scale {
            let translation_format =
                get_vector_format::<TranslationAdapter<S>>(context.translation_format);
            let are_translations_variable =
                is_vector_format_variable_supported::<TranslationAdapter<S>>(translation_format);

            // Scale data just follows the translation data without any extra padding
            let translation_clip_range_data_size = if are_translations_variable { 24 } else { 0 };
            let clip_range_data_scales = clip_range_data_translations.wrapping_add(
                num_animated_translation_sub_tracks as usize * translation_clip_range_data_size,
            );

            let translation_per_track_metadata_size = usize::from(are_translations_variable);
            let translation_segment_range_data_size = if are_translations_variable { 6 } else { 0 };
            let num_translations = num_animated_translation_sub_tracks as usize;

            let segment_sampling_context_scales = [
                SegmentSamplingContext {
                    format_per_track_data: format_per_track_data_translations0
                        .wrapping_add(num_translations * translation_per_track_metadata_size),
                    segment_range_data: segment_range_data_translations0
                        .wrapping_add(num_translations * translation_segment_range_data_size),
                    animated_track_data: animated_track_data0,
                    animated_track_data_bit_offset: animated_track_data_bit_offset_translations0
                        .wrapping_add(translation_bit_size0),
                },
                SegmentSamplingContext {
                    format_per_track_data: format_per_track_data_translations1
                        .wrapping_add(num_translations * translation_per_track_metadata_size),
                    segment_range_data: segment_range_data_translations1
                        .wrapping_add(num_translations * translation_segment_range_data_size),
                    animated_track_data: animated_track_data1,
                    animated_track_data_bit_offset: animated_track_data_bit_offset_translations1
                        .wrapping_add(translation_bit_size1),
                },
            ];
            (clip_range_data_scales, segment_sampling_context_scales)
        } else {
            (core::ptr::null(), [SegmentSamplingContext::null(); 2])
        };

        Self {
            rotations: TrackCache::new(num_animated_rotation_sub_tracks),
            translations: TrackCache::new(num_animated_translation_sub_tracks),
            scales: TrackCache::new(num_animated_scale_sub_tracks),
            clip_range_data_rotations,
            clip_range_data_translations,
            clip_range_data_scales,
            segment_sampling_context_rotations,
            segment_sampling_context_translations,
            segment_sampling_context_scales,
        }
    }

    #[inline(always)]
    pub const fn clip_range_data_rotations(&self) -> *const u8 {
        self.clip_range_data_rotations
    }

    /// Returns true when `unpack_rotation_group` must run: rotations are left to unpack and less
    /// than 4 rotations are in the cache.
    ///
    /// The callers test it before each call. In the C++ library, the compiler can decide not to
    /// inline `unpack_rotation_group`, and on Windows x64 a call saves and restores 8 GPRs and 10
    /// XMM registers.
    #[inline(always)]
    pub const fn should_unpack_rotation_group(&self) -> bool {
        self.rotations.num_left_to_unpack != 0 && self.rotations.num_cached() < 4
    }

    /// `unpack_rotation_group`
    ///
    /// Unpacks the next group of up to 4 rotations into the cache, and prefetches the next cache
    /// line. Call it only when `should_unpack_rotation_group` returns true.
    #[inline(always)]
    pub fn unpack_rotation_group<S: DecompressionSettings>(&mut self, context: &PersistentContext) {
        let num_left_to_unpack = self.rotations.num_left_to_unpack;
        let num_to_unpack = num_left_to_unpack.min(4);
        self.rotations.num_left_to_unpack = num_left_to_unpack - num_to_unpack;

        // Write index will be either 0 or 4 here since we always unpack 4 at a time
        let cache_write_index = self.rotations.cache_write_index % CACHE_SIZE;
        self.rotations.cache_write_index += num_to_unpack;

        let rotation_format = get_rotation_format::<S>(context.rotation_format);
        let is_variable = is_rotation_format_variable_supported::<S>(rotation_format);

        let interpolation_alpha = context.interpolation_alpha;
        let should_interpolate =
            should_interpolate_samples::<S>(rotation_format, interpolation_alpha);

        let mut segment_scratch = MaybeUninit::<SegmentAnimatedScratch>::uninit();
        let segment_scratch_ptr = segment_scratch.as_mut_ptr();

        let mut scratch0 = [Vector4f::zero(); 4];
        let mut scratch1 = [Vector4f::zero(); 4];

        // SAFETY: the sampling contexts point into the clip, which holds the groups we unpack. The
        // segment scratch is fully written before it is read when the clip has segments.
        unsafe {
            // We start by unpacking our segment range data into our scratch memory
            // We often only use a single segment to interpolate, we can avoid redundant work
            if is_variable && context.has_segments {
                unpack_segment_range_data(
                    self.segment_sampling_context_rotations[0].segment_range_data,
                    0,
                    &mut *segment_scratch_ptr,
                );

                // We are interpolating between two segments (rare)
                if !context.uses_single_segment {
                    unpack_segment_range_data(
                        self.segment_sampling_context_rotations[1].segment_range_data,
                        1,
                        &mut *segment_scratch_ptr,
                    );
                }

                if !PREFETCH_EARLY {
                    // Our segment range data takes 24 bytes per group (4 samples, 6 bytes each), each
                    // cache line fits 2.67 groups
                    // The index comes from the C++ library which means to alternate between both
                    // segments, but the write index is either 0 or 4 here: we always prefetch for the
                    // first one
                    prefetch(
                        self.segment_sampling_context_rotations[(cache_write_index % 2) as usize]
                            .segment_range_data
                            .wrapping_add(64),
                    );
                }
            }

            // With the quatf_drop_largest_variable format, the per sub-track metadata of each
            // segment holds the dropped component
            let format_per_track_data_rotations0 =
                self.segment_sampling_context_rotations[0].format_per_track_data;
            let format_per_track_data_rotations1 =
                self.segment_sampling_context_rotations[1].format_per_track_data;

            let range_reduction_masks0 = unpack_animated_quat::<S>(
                context,
                &mut scratch0,
                num_to_unpack,
                &mut self.segment_sampling_context_rotations[0],
            );
            let range_reduction_masks1 = unpack_animated_quat::<S>(
                context,
                &mut scratch1,
                num_to_unpack,
                &mut self.segment_sampling_context_rotations[1],
            );

            // Swizzle our samples into SOA form
            let [
                mut scratch0_xxxx,
                mut scratch0_yyyy,
                mut scratch0_zzzz,
                mut scratch0_wwww,
            ] = transpose_4x4(scratch0[0], scratch0[1], scratch0[2], scratch0[3]);
            let [
                mut scratch1_xxxx,
                mut scratch1_yyyy,
                mut scratch1_zzzz,
                mut scratch1_wwww,
            ] = transpose_4x4(scratch1[0], scratch1[1], scratch1[2], scratch1[3]);

            // With a drop largest format, find the lanes that drop [x], [y], or [z], the other
            // lanes drop [w]
            let drops_x0: Mask4f;
            let drops_y0: Mask4f;
            let drops_z0: Mask4f;
            let drops_x1: Mask4f;
            let drops_y1: Mask4f;
            let drops_z1: Mask4f;
            let drops_other_than_w;
            if is_rotation_format_drop_largest_variable_supported::<S>(rotation_format) {
                // Bits [5, 6] of the per sub-track metadata, the groups are padded to 4 entries
                // When each track of the group drops W in both segments, we have nothing to move
                let packed_metadata0 = format_per_track_data_rotations0
                    .cast::<u32>()
                    .read_unaligned();
                let packed_metadata1 = format_per_track_data_rotations1
                    .cast::<u32>()
                    .read_unaligned();
                drops_other_than_w = ((packed_metadata0 | packed_metadata1) & 0x6060_6060) != 0;

                [drops_x0, drops_y0, drops_z0] =
                    get_dropped_component_masks_x4(format_per_track_data_rotations0);
                [drops_x1, drops_y1, drops_z1] =
                    get_dropped_component_masks_x4(format_per_track_data_rotations1);
            } else if is_rotation_format_drop_largest_full_supported::<S>(rotation_format) {
                // Bit 30 of [x] and [y] of each sample, we clear it before we rebuild the dropped
                // component
                [drops_x0, drops_y0, drops_z0] =
                    decode_dropped_component_from_floats_x4(&mut scratch0_xxxx, &mut scratch0_yyyy);
                [drops_x1, drops_y1, drops_z1] =
                    decode_dropped_component_from_floats_x4(&mut scratch1_xxxx, &mut scratch1_yyyy);
                drops_other_than_w = true;
            } else {
                let none = Vector4f::zero();
                [drops_x0, drops_y0, drops_z0, drops_x1, drops_y1, drops_z1] = [none; 6];
                drops_other_than_w = false;
            }

            // If we have a variable bit rate, we perform range reduction, skip the data we used
            if is_variable {
                if context.has_segments {
                    let segment_scratch_ref = &*segment_scratch_ptr;
                    remap_segment_range_data4(
                        segment_scratch_ref,
                        0,
                        range_reduction_masks0,
                        &mut scratch0_xxxx,
                        &mut scratch0_yyyy,
                        &mut scratch0_zzzz,
                    );
                    remap_segment_range_data4(
                        segment_scratch_ref,
                        usize::from(!context.uses_single_segment),
                        range_reduction_masks1,
                        &mut scratch1_xxxx,
                        &mut scratch1_yyyy,
                        &mut scratch1_zzzz,
                    );
                }

                let clip_range_data = self.clip_range_data_rotations;
                remap_clip_range_data4(
                    clip_range_data,
                    num_to_unpack,
                    range_reduction_masks0,
                    range_reduction_masks1,
                    &mut scratch0_xxxx,
                    &mut scratch0_yyyy,
                    &mut scratch0_zzzz,
                    &mut scratch1_xxxx,
                    &mut scratch1_yyyy,
                    &mut scratch1_zzzz,
                );

                // Skip our data
                self.clip_range_data_rotations =
                    clip_range_data.wrapping_add(num_to_unpack as usize * 24);

                if PREFETCH_EARLY {
                    // Clip range data is 24 bytes per sub-track and as such we need to prefetch two
                    // cache lines ahead to process 4 sub-tracks
                    prefetch(self.clip_range_data_rotations.wrapping_add(64));
                    prefetch(self.clip_range_data_rotations.wrapping_add(128));
                }
            }

            // Reconstruct our quaternion W component in SOA
            if !is_rotation_format_full_supported::<S>(rotation_format) {
                scratch0_wwww =
                    quat_from_positive_w_x4(scratch0_xxxx, scratch0_yyyy, scratch0_zzzz);

                // Our segment per track metadata takes 4 bytes per group (4 samples, 1 byte each),
                // each cache line fits 16 groups
                // We prefetch for one of the two segments with each group
                // We cannot prefetch earlier as it would be too soon: we prefetch here because we
                // have a square-root in quat_from_positive_w_x4(..) that we'll wait after
                // This allows us to insert the prefetch basically for free in its shadow
                // Branching is faster than prefetching every time and alternating between the two
                if !PREFETCH_EARLY && is_variable {
                    if cache_write_index == 0 {
                        prefetch(
                            self.segment_sampling_context_rotations[0]
                                .format_per_track_data
                                .wrapping_add(64),
                        );
                    } else if cache_write_index == 4 {
                        prefetch(
                            self.segment_sampling_context_rotations[1]
                                .format_per_track_data
                                .wrapping_add(64),
                        );
                    }
                }

                scratch1_wwww =
                    quat_from_positive_w_x4(scratch1_xxxx, scratch1_yyyy, scratch1_zzzz);

                if !PREFETCH_EARLY && is_variable {
                    // Our clip range data is 24 bytes per sub-track and as such we need to prefetch
                    // two cache lines ahead to process 4 sub-tracks
                    // Each group is 96 bytes (4 samples, 24 bytes each), each cache line fits 0.67
                    // groups
                    // We prefetch here because we have a square-root in quat_from_positive_w_x4(..)
                    // that we'll wait after
                    // This allows us to insert the prefetch basically for free in its shadow
                    prefetch(self.clip_range_data_rotations.wrapping_add(64));
                    prefetch(self.clip_range_data_rotations.wrapping_add(128));
                }

                // With a drop largest format, the rebuilt component is in [w], we move each
                // component to its place
                if is_rotation_format_drop_largest_supported::<S>(rotation_format)
                    && drops_other_than_w
                {
                    quat_restore_dropped_component_x4(
                        &mut scratch0_xxxx,
                        &mut scratch0_yyyy,
                        &mut scratch0_zzzz,
                        &mut scratch0_wwww,
                        drops_x0,
                        drops_y0,
                        drops_z0,
                    );
                    quat_restore_dropped_component_x4(
                        &mut scratch1_xxxx,
                        &mut scratch1_yyyy,
                        &mut scratch1_zzzz,
                        &mut scratch1_wwww,
                        drops_x1,
                        drops_y1,
                        drops_z1,
                    );
                }

                // quat_from_positive_w might not yield an accurate quaternion because the
                // square-root instruction isn't very accurate on small inputs, we need to normalize
                // If we support per track rounding, we need to normalize as we might not
                // interpolate
                // If we interpolate, we normalize after interpolation instead
                if S::rotation_normalization_policy() == RotationNormalizationPolicy::Always
                    && (S::is_per_track_rounding_supported() || !should_interpolate)
                {
                    quat_normalize_x4(
                        &mut scratch0_xxxx,
                        &mut scratch0_yyyy,
                        &mut scratch0_zzzz,
                        &mut scratch0_wwww,
                    );
                    quat_normalize_x4(
                        &mut scratch1_xxxx,
                        &mut scratch1_yyyy,
                        &mut scratch1_zzzz,
                        &mut scratch1_wwww,
                    );
                }
            }

            // Interpolate linearly and store our rotations in SOA
            let interpolation_alpha_v = Vector4f::splat(interpolation_alpha);
            if S::is_per_track_rounding_supported() {
                // Cache the floor, ceil, and nearest samples for per track rounding
                // If we support per track rounding, we have to retain everything
                // Write both floor/ceil samples and interpolate as well
                // When we consume the sample, we'll pick the right one according to the rounding
                // policy
                //
                // We swizzle and store the floor/ceil first because we have sqrt instructions in
                // flight from above. Most of the shuffles below can execute without any dependency.
                // We should have enough registers to avoid spilling and there is enough work to
                // perform to avoid any dependencies and fully hide the sqrt costs. That being said,
                // there is quite a bit of work to do and we might still be CPU bound below.
                //
                // Swizzle out our 4 floor samples
                write_transposed(
                    self.rotations
                        .entry_ptr(SampleRoundingPolicy::Floor, cache_write_index)
                        .cast::<Quatf>(),
                    scratch0_xxxx,
                    scratch0_yyyy,
                    scratch0_zzzz,
                    scratch0_wwww,
                );
                // Swizzle out our 4 ceil samples
                write_transposed(
                    self.rotations
                        .entry_ptr(SampleRoundingPolicy::Ceil, cache_write_index)
                        .cast::<Quatf>(),
                    scratch1_xxxx,
                    scratch1_yyyy,
                    scratch1_zzzz,
                    scratch1_wwww,
                );

                // Find nearest and swizzle it out
                let use_sample0 = interpolation_alpha_v.less_than(Vector4f::splat(0.5));
                write_transposed(
                    self.rotations
                        .entry_ptr(SampleRoundingPolicy::Nearest, cache_write_index)
                        .cast::<Quatf>(),
                    Vector4f::select(use_sample0, scratch0_xxxx, scratch1_xxxx),
                    Vector4f::select(use_sample0, scratch0_yyyy, scratch1_yyyy),
                    Vector4f::select(use_sample0, scratch0_zzzz, scratch1_zzzz),
                    Vector4f::select(use_sample0, scratch0_wwww, scratch1_wwww),
                );

                // Interpolate our quaternions without normalizing just yet
                let [
                    mut interp_xxxx,
                    mut interp_yyyy,
                    mut interp_zzzz,
                    mut interp_wwww,
                ] = quat_lerp_no_normalization_x4(
                    scratch0_xxxx,
                    scratch0_yyyy,
                    scratch0_zzzz,
                    scratch0_wwww,
                    scratch1_xxxx,
                    scratch1_yyyy,
                    scratch1_zzzz,
                    scratch1_wwww,
                    interpolation_alpha_v,
                );

                // Due to the interpolation, the result might not be anywhere near normalized!
                // Make sure to normalize afterwards if we need to
                if S::rotation_normalization_policy() >= RotationNormalizationPolicy::LerpOnly {
                    quat_normalize_x4(
                        &mut interp_xxxx,
                        &mut interp_yyyy,
                        &mut interp_zzzz,
                        &mut interp_wwww,
                    );
                }

                self.prefetch_next_animated_rotations();

                // Swizzle out our 4 samples
                write_transposed(
                    self.rotations
                        .entry_ptr(SampleRoundingPolicy::None, cache_write_index)
                        .cast::<Quatf>(),
                    interp_xxxx,
                    interp_yyyy,
                    interp_zzzz,
                    interp_wwww,
                );
            } else {
                let interp_xxxx;
                let interp_yyyy;
                let interp_zzzz;
                let interp_wwww;
                if should_interpolate {
                    // Interpolate our quaternions without normalizing just yet
                    let [mut xxxx, mut yyyy, mut zzzz, mut wwww] = quat_lerp_no_normalization_x4(
                        scratch0_xxxx,
                        scratch0_yyyy,
                        scratch0_zzzz,
                        scratch0_wwww,
                        scratch1_xxxx,
                        scratch1_yyyy,
                        scratch1_zzzz,
                        scratch1_wwww,
                        interpolation_alpha_v,
                    );

                    // Due to the interpolation, the result might not be anywhere near normalized!
                    // Make sure to normalize afterwards if we need to
                    if S::rotation_normalization_policy() >= RotationNormalizationPolicy::LerpOnly {
                        quat_normalize_x4(&mut xxxx, &mut yyyy, &mut zzzz, &mut wwww);
                    }
                    [interp_xxxx, interp_yyyy, interp_zzzz, interp_wwww] = [xxxx, yyyy, zzzz, wwww];
                } else {
                    // If we don't interpolate, just pick the sample we need, it is already
                    // normalized after reconstructing the W component or it was raw to begin with
                    let use_sample0 = interpolation_alpha_v.less_equal(Vector4f::zero());
                    interp_xxxx = Vector4f::select(use_sample0, scratch0_xxxx, scratch1_xxxx);
                    interp_yyyy = Vector4f::select(use_sample0, scratch0_yyyy, scratch1_yyyy);
                    interp_zzzz = Vector4f::select(use_sample0, scratch0_zzzz, scratch1_zzzz);
                    interp_wwww = Vector4f::select(use_sample0, scratch0_wwww, scratch1_wwww);
                }

                self.prefetch_next_animated_rotations();

                // Swizzle out our 4 samples, always first rounding mode (none)
                write_transposed(
                    self.rotations
                        .entry_ptr(SampleRoundingPolicy::None, cache_write_index)
                        .cast::<Quatf>(),
                    interp_xxxx,
                    interp_yyyy,
                    interp_zzzz,
                    interp_wwww,
                );
            }
        }
    }

    /// Prefetches the next animated rotation data, one cache line ahead.
    ///
    /// Our animated variable bit packed data uses at most 32 bits per component:
    /// - When we use raw data, that means each group uses 64 bytes (4 bytes per component, 4
    ///   components, 4 samples in group), we have 1 group per cache line
    /// - When we use variable data, the highest bit rate uses 32 bits per component and thus our
    ///   upper bound is 48 bytes per group (4 bytes per component, 3 components, 4 samples in
    ///   group), we have 1.33 group per cache line
    /// - In practice, the highest bit rate is rare and the second higher uses 19 bits per component
    ///   which brings us to 28.5 bytes per group, leading to 2.24 group per cache line
    ///
    /// We prefetch both key frames every time to help hide TLB miss latency in large clips.
    ///
    /// We prefetch after `quat_normalize_x4` because it has a square-root and division that we'll
    /// wait after. This allows us to insert the prefetch basically for free in their shadow.
    #[inline(always)]
    fn prefetch_next_animated_rotations(&self) {
        if PREFETCH_EARLY {
            return; // `unpack_animated_quat` prefetched it already
        }
        let animated_track_data = self.segment_sampling_context_rotations[0]
            .animated_track_data
            .wrapping_add(64); // One cache line ahead
        let animated_bit_offset0 =
            self.segment_sampling_context_rotations[0].animated_track_data_bit_offset;
        let animated_bit_offset1 =
            self.segment_sampling_context_rotations[1].animated_track_data_bit_offset;
        prefetch(animated_track_data.wrapping_add((animated_bit_offset0 / 8) as usize));
        prefetch(animated_track_data.wrapping_add((animated_bit_offset1 / 8) as usize));
    }

    /// `skip_rotation_groups`
    ///
    /// Skips full groups of 4 rotations without unpacking them.
    #[inline(always)]
    pub fn skip_rotation_groups<S: DecompressionSettings>(
        &mut self,
        context: &PersistentContext,
        num_groups_to_skip: u32,
    ) {
        let num_to_skip = num_groups_to_skip * 4;
        self.rotations.num_left_to_unpack -= num_to_skip;

        let rotation_format = get_rotation_format::<S>(context.rotation_format);
        if is_rotation_format_variable_supported::<S>(rotation_format) {
            let format_per_track_data0 =
                self.segment_sampling_context_rotations[0].format_per_track_data;
            let format_per_track_data1 =
                self.segment_sampling_context_rotations[1].format_per_track_data;

            // SAFETY: the groups we skip are in the clip.
            let (group_bit_size_per_component0, group_bit_size_per_component1) = unsafe {
                count_animated_group_bit_size(
                    num_raw_bit_rate_bits(get_version::<S>(context.version)),
                    format_per_track_data0,
                    format_per_track_data1,
                    num_groups_to_skip,
                )
            };

            let format_per_track_data_skip_size = num_groups_to_skip as usize * 4;
            let segment_range_data_skip_size = num_groups_to_skip as usize * 6 * 4;

            let [context0, context1] = &mut self.segment_sampling_context_rotations;
            context0.format_per_track_data =
                format_per_track_data0.wrapping_add(format_per_track_data_skip_size);
            context0.segment_range_data = context0
                .segment_range_data
                .wrapping_add(segment_range_data_skip_size);
            context0.animated_track_data_bit_offset += group_bit_size_per_component0 * 3;

            context1.format_per_track_data =
                format_per_track_data1.wrapping_add(format_per_track_data_skip_size);
            context1.segment_range_data = context1
                .segment_range_data
                .wrapping_add(segment_range_data_skip_size);
            context1.animated_track_data_bit_offset += group_bit_size_per_component1 * 3;

            self.clip_range_data_rotations = self
                .clip_range_data_rotations
                .wrapping_add(24 * 4 * num_groups_to_skip as usize);
        } else {
            let group_bit_size = if is_rotation_format_full_supported::<S>(rotation_format) {
                32 * 4 * 4 * num_groups_to_skip
            } else {
                // drop w full or drop largest full
                32 * 3 * 4 * num_groups_to_skip
            };

            self.segment_sampling_context_rotations[0].animated_track_data_bit_offset +=
                group_bit_size;
            self.segment_sampling_context_rotations[1].animated_track_data_bit_offset +=
                group_bit_size;
        }
    }

    /// `unpack_rotation_within_group`
    ///
    /// Unpacks a single rotation of the current group, without the cache.
    #[inline(always)]
    pub fn unpack_rotation_within_group<S: DecompressionSettings>(
        &self,
        context: &PersistentContext,
        unpack_index: u32,
    ) -> Quatf {
        let group_size = self.rotations.num_left_to_unpack.min(4);

        // SAFETY: the sampling contexts point at the group in the clip.
        let (sample_as_vec0, sample_as_vec1) = unsafe {
            (
                unpack_single_animated_quat::<S>(
                    context,
                    unpack_index,
                    group_size,
                    self.clip_range_data_rotations,
                    &self.segment_sampling_context_rotations[0],
                ),
                unpack_single_animated_quat::<S>(
                    context,
                    unpack_index,
                    group_size,
                    self.clip_range_data_rotations,
                    &self.segment_sampling_context_rotations[1],
                ),
            )
        };

        let rotation_format = get_rotation_format::<S>(context.rotation_format);
        let interpolation_alpha = context.interpolation_alpha;
        let should_interpolate =
            should_interpolate_samples::<S>(rotation_format, interpolation_alpha);
        let is_full = is_rotation_format_full_supported::<S>(rotation_format);

        // Reconstruct our quaternion W component, unless we have full precision
        let mut sample0;
        let mut sample1;
        if is_full {
            sample0 = Quatf::from_vector(sample_as_vec0);
            sample1 = Quatf::from_vector(sample_as_vec1);
        } else {
            if is_rotation_format_drop_largest_variable_supported::<S>(rotation_format) {
                // Bits [5, 6] of the per sub-track metadata of each segment hold the dropped
                // component
                // SAFETY: the format data holds the group.
                let (metadata0, metadata1) = unsafe {
                    (
                        *self.segment_sampling_context_rotations[0]
                            .format_per_track_data
                            .add(unpack_index as usize),
                        *self.segment_sampling_context_rotations[1]
                            .format_per_track_data
                            .add(unpack_index as usize),
                    )
                };
                let dropped_component0 = decode_dropped_component(u32::from(metadata0) >> 5);
                let dropped_component1 = decode_dropped_component(u32::from(metadata1) >> 5);
                sample0 = quat_restore_dropped_component(
                    quat_from_positive_w_stable(sample_as_vec0),
                    dropped_component0,
                );
                sample1 = quat_restore_dropped_component(
                    quat_from_positive_w_stable(sample_as_vec1),
                    dropped_component1,
                );
            } else if is_rotation_format_drop_largest_full_supported::<S>(rotation_format) {
                // Bit 30 of [x] and [y] of each sample holds the dropped component
                let (packed_sample0, dropped_component0) =
                    decode_dropped_component_from_floats(sample_as_vec0);
                let (packed_sample1, dropped_component1) =
                    decode_dropped_component_from_floats(sample_as_vec1);
                sample0 = quat_restore_dropped_component(
                    quat_from_positive_w_stable(packed_sample0),
                    dropped_component0,
                );
                sample1 = quat_restore_dropped_component(
                    quat_from_positive_w_stable(packed_sample1),
                    dropped_component1,
                );
            } else {
                sample0 = quat_from_positive_w_stable(sample_as_vec0);
                sample1 = quat_from_positive_w_stable(sample_as_vec1);
            }

            // quat_from_positive_w might not yield an accurate quaternion because the square-root
            // instruction isn't very accurate on small inputs, we need to normalize
            // If we support per track rounding, we need to normalize as we might not interpolate
            // If we interpolate, we normalize after interpolation instead
            if S::rotation_normalization_policy() == RotationNormalizationPolicy::Always
                && (S::is_per_track_rounding_supported() || !should_interpolate)
            {
                sample0 = quat_normalize_stable(sample0);
                sample1 = quat_normalize_stable(sample1);
            }
        }

        if should_interpolate {
            // Due to the interpolation, the result might not be anywhere near normalized!
            // Make sure to normalize afterwards before using
            if S::rotation_normalization_policy() >= RotationNormalizationPolicy::LerpOnly {
                quat_lerp_stable(sample0, sample1, interpolation_alpha)
            } else {
                lerp_no_normalization(sample0, sample1, interpolation_alpha)
            }
        } else {
            // If we don't interpolate, just pick the sample we need
            let mut result = if interpolation_alpha <= 0.0 {
                sample0
            } else {
                sample1
            };
            // quat_from_positive_w might not yield an accurate quaternion because the square-root
            // instruction isn't very accurate on small inputs, we need to normalize
            if S::rotation_normalization_policy() == RotationNormalizationPolicy::Always && !is_full
            {
                result = quat_normalize_stable(result);
            }
            result
        }
    }

    /// `consume_rotation`
    #[inline(always)]
    pub const fn consume_rotation(&mut self, policy: SampleRoundingPolicy) -> Quatf {
        Quatf::from_vector(self.rotations.consume(policy))
    }

    /// Returns true when `unpack_vector_group` must run for translations, see
    /// `should_unpack_rotation_group`.
    #[inline(always)]
    pub const fn should_unpack_translation_group(&self) -> bool {
        self.translations.num_left_to_unpack != 0 && self.translations.num_cached() < 4
    }

    /// Returns true when `unpack_vector_group` must run for scales, see
    /// `should_unpack_rotation_group`.
    #[inline(always)]
    pub const fn should_unpack_scale_group(&self) -> bool {
        self.scales.num_left_to_unpack != 0 && self.scales.num_cached() < 4
    }

    /// `unpack_translation_group` and `unpack_scale_group`
    ///
    /// Unpacks the next group of up to 4 translations or scales into the cache. Call it only when
    /// `should_unpack_translation_group` or `should_unpack_scale_group` returns true.
    ///
    /// A uniform scale (vqsf) stores a single component, see `unpack_uniform_scale_sample`.
    #[inline(always)]
    pub fn unpack_vector_group<A: VectorAdapter>(
        &mut self,
        context: &PersistentContext,
        is_uniform_scale: bool,
    ) {
        let (cache, clip_range_data, segment_sampling_contexts) = if A::IS_SCALE {
            (
                &mut self.scales,
                &mut self.clip_range_data_scales,
                &mut self.segment_sampling_context_scales,
            )
        } else {
            (
                &mut self.translations,
                &mut self.clip_range_data_translations,
                &mut self.segment_sampling_context_translations,
            )
        };

        let num_left_to_unpack = cache.num_left_to_unpack;
        let num_to_unpack = num_left_to_unpack.min(4);
        cache.num_left_to_unpack = num_left_to_unpack - num_to_unpack;

        // Write index will be either 0 or 4 here since we always unpack 4 at a time
        let cache_write_index = cache.cache_write_index % CACHE_SIZE;
        cache.cache_write_index += num_to_unpack;

        let mut scratch0 = [Vector4f::zero(); 4];
        let mut scratch1 = [Vector4f::zero(); 4];
        let [segment_context0, segment_context1] = segment_sampling_contexts;

        // SAFETY: the sampling contexts point into the clip, which holds the groups we unpack.
        unsafe {
            if A::IS_SCALE && is_uniform_scale {
                unpack_grouped_animated_uniform_scale::<A>(
                    context,
                    &mut scratch0,
                    num_to_unpack,
                    *clip_range_data,
                    segment_context0,
                );
                unpack_grouped_animated_uniform_scale::<A>(
                    context,
                    &mut scratch1,
                    num_to_unpack,
                    *clip_range_data,
                    segment_context1,
                );
            } else {
                unpack_grouped_animated_vector3::<A>(
                    context,
                    &mut scratch0,
                    num_to_unpack,
                    *clip_range_data,
                    segment_context0,
                );
                unpack_grouped_animated_vector3::<A>(
                    context,
                    &mut scratch1,
                    num_to_unpack,
                    *clip_range_data,
                    segment_context1,
                );
            }
        }

        let interpolation_alpha = Vector4f::splat(context.interpolation_alpha);
        let use_sample0 = interpolation_alpha.less_than(Vector4f::splat(0.5));

        // If we support per track rounding, we have to retain everything
        // Write both floor/ceil/nearest samples and interpolate as well
        // When we consume the sample, we'll pick the right one according to the rounding policy
        //
        // The four pointers live at the same time, they derive from one base pointer
        let cache_base = cache.base_ptr();
        let cache_ptr_none =
            entry_ptr_from(cache_base, SampleRoundingPolicy::None, cache_write_index);
        let cache_ptr_floor =
            entry_ptr_from(cache_base, SampleRoundingPolicy::Floor, cache_write_index);
        let cache_ptr_ceil =
            entry_ptr_from(cache_base, SampleRoundingPolicy::Ceil, cache_write_index);
        let cache_ptr_nearest =
            entry_ptr_from(cache_base, SampleRoundingPolicy::Nearest, cache_write_index);

        for unpack_index in 0..num_to_unpack as usize {
            // SAFETY: `unpack_index` is below 4 and the cache has room for 4 entries after the
            // write index.
            unsafe {
                let sample0 = *scratch0.as_ptr().add(unpack_index);
                let sample1 = *scratch1.as_ptr().add(unpack_index);

                if A::Settings::is_per_track_rounding_supported() {
                    // These stores have no dependency and can be dispatched right away
                    cache_ptr_floor.add(unpack_index).write(sample0);
                    cache_ptr_ceil.add(unpack_index).write(sample1);
                    cache_ptr_nearest.add(unpack_index).write(Vector4f::select(
                        use_sample0,
                        sample0,
                        sample1,
                    ));
                }

                cache_ptr_none.add(unpack_index).write(Vector4f::lerp_v(
                    sample0,
                    sample1,
                    interpolation_alpha,
                ));
            }
        }

        // If we have clip range data, skip it
        let format = get_vector_format::<A>(if A::IS_SCALE {
            context.scale_format
        } else {
            context.translation_format
        });
        if is_vector_format_variable_supported::<A>(format) {
            let clip_range_data_size = if A::IS_SCALE && is_uniform_scale {
                UNIFORM_SCALE_CLIP_RANGE_DATA_SIZE
            } else {
                24
            };
            *clip_range_data =
                clip_range_data.wrapping_add(num_to_unpack as usize * clip_range_data_size);

            // Prefetch the next cache line in all levels of the CPU cache
            // Clip range data is 24 bytes per sub-track (8 with a uniform scale) and as such we
            // need to prefetch two cache lines ahead to process 4 sub-tracks
            prefetch(clip_range_data.wrapping_add(64));
            prefetch(clip_range_data.wrapping_add(128));
        }
    }

    /// `skip_translation_groups` and `skip_scale_groups`
    ///
    /// Skips full groups of 4 translations or scales without unpacking them.
    #[inline(always)]
    pub fn skip_vector_groups<A: VectorAdapter>(
        &mut self,
        context: &PersistentContext,
        num_groups_to_skip: u32,
        is_uniform_scale: bool,
    ) {
        // A uniform scale (vqsf) stores a single component
        let num_components: u32 = if A::IS_SCALE && is_uniform_scale {
            1
        } else {
            3
        };
        let (cache, clip_range_data, segment_sampling_contexts) = if A::IS_SCALE {
            (
                &mut self.scales,
                &mut self.clip_range_data_scales,
                &mut self.segment_sampling_context_scales,
            )
        } else {
            (
                &mut self.translations,
                &mut self.clip_range_data_translations,
                &mut self.segment_sampling_context_translations,
            )
        };

        let num_to_skip = num_groups_to_skip * 4;
        cache.num_left_to_unpack -= num_to_skip;

        let format = get_vector_format::<A>(if A::IS_SCALE {
            context.scale_format
        } else {
            context.translation_format
        });
        let [context0, context1] = segment_sampling_contexts;
        if is_vector_format_variable_supported::<A>(format) {
            // SAFETY: the groups we skip are in the clip.
            let (group_bit_size_per_component0, group_bit_size_per_component1) = unsafe {
                count_animated_group_bit_size(
                    num_raw_bit_rate_bits(get_version::<A::Settings>(context.version)),
                    context0.format_per_track_data,
                    context1.format_per_track_data,
                    num_groups_to_skip,
                )
            };

            let format_per_track_data_skip_size = num_groups_to_skip as usize * 4;
            let segment_range_data_skip_size =
                (num_groups_to_skip * 2 * num_components * 4) as usize;

            context0.format_per_track_data = context0
                .format_per_track_data
                .wrapping_add(format_per_track_data_skip_size);
            context0.segment_range_data = context0
                .segment_range_data
                .wrapping_add(segment_range_data_skip_size);
            context0.animated_track_data_bit_offset +=
                group_bit_size_per_component0 * num_components;

            context1.format_per_track_data = context1
                .format_per_track_data
                .wrapping_add(format_per_track_data_skip_size);
            context1.segment_range_data = context1
                .segment_range_data
                .wrapping_add(segment_range_data_skip_size);
            context1.animated_track_data_bit_offset +=
                group_bit_size_per_component1 * num_components;

            *clip_range_data = clip_range_data
                .wrapping_add((4 * 2 * num_components * 4 * num_groups_to_skip) as usize);
        } else {
            let group_bit_size = 32 * num_components * 4 * num_groups_to_skip;
            context0.animated_track_data_bit_offset += group_bit_size;
            context1.animated_track_data_bit_offset += group_bit_size;
        }
    }

    /// `unpack_translation_within_group` and `unpack_scale_within_group`
    ///
    /// Unpacks a single translation or scale of the current group, without the cache.
    #[inline(always)]
    pub fn unpack_vector_within_group<A: VectorAdapter>(
        &self,
        context: &PersistentContext,
        unpack_index: u32,
        is_uniform_scale: bool,
    ) -> Vector4f {
        let (clip_range_data, segment_sampling_contexts) = if A::IS_SCALE {
            (
                self.clip_range_data_scales,
                &self.segment_sampling_context_scales,
            )
        } else {
            (
                self.clip_range_data_translations,
                &self.segment_sampling_context_translations,
            )
        };

        // SAFETY: the sampling contexts point at the group in the clip.
        let (sample0, sample1) = unsafe {
            if A::IS_SCALE && is_uniform_scale {
                (
                    unpack_single_animated_uniform_scale::<A>(
                        context,
                        unpack_index,
                        clip_range_data,
                        &segment_sampling_contexts[0],
                    ),
                    unpack_single_animated_uniform_scale::<A>(
                        context,
                        unpack_index,
                        clip_range_data,
                        &segment_sampling_contexts[1],
                    ),
                )
            } else {
                (
                    unpack_single_animated_vector3::<A>(
                        context,
                        unpack_index,
                        clip_range_data,
                        &segment_sampling_contexts[0],
                    ),
                    unpack_single_animated_vector3::<A>(
                        context,
                        unpack_index,
                        clip_range_data,
                        &segment_sampling_contexts[1],
                    ),
                )
            }
        };

        Vector4f::lerp(sample0, sample1, context.interpolation_alpha)
    }

    /// `consume_translation` and `consume_scale`
    #[inline(always)]
    pub const fn consume_vector<A: VectorAdapter>(
        &mut self,
        policy: SampleRoundingPolicy,
    ) -> Vector4f {
        if A::IS_SCALE {
            self.scales.consume(policy)
        } else {
            self.translations.consume(policy)
        }
    }
}
