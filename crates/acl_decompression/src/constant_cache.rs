// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `acl/decompression/impl/constant_track_cache.transform.h`: unpacking variant 1, and the
//! arithmetic of variant 2 when AVX is enabled (see [`rebuild_and_normalize_x4`]).
#![expect(
    clippy::cast_ptr_alignment,
    reason = "every cast pointer is read with read_unaligned, _mm_loadu_* or _mm_loadl_epi64, which accept any alignment"
)]
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]

use core::mem::MaybeUninit;

use super::context::{PersistentContext, prefetch, transform_header};
use super::settings::{
    DecompressionSettings, RotationNormalizationPolicy, get_rotation_format,
    is_rotation_format_drop_largest_supported, is_rotation_format_full_supported,
};
use acl_core::math::quatf::{
    DROPPED_COMPONENT_FLOAT_BIT, decode_dropped_component, decode_dropped_component_from_floats_x4,
    quat_from_positive_w_stable, quat_normalize_stable, quat_restore_dropped_component,
    quat_restore_dropped_component_x4,
};
#[cfg(not(all(acl_simd = "sse", target_feature = "avx")))]
use acl_core::math::quatf::{quat_from_positive_w_x4, quat_normalize_x4};
use acl_core::math::vector4f::transpose_4x4;
use acl_core::math::{Quatf, Vector4f};
use acl_core::types::RotationFormat;

const CACHE_SIZE: u32 = 32;

/// `get_packed_rotation_size`
#[inline(always)]
const fn packed_rotation_size(format: RotationFormat) -> u32 {
    match format {
        RotationFormat::QuatfFull => 16,
        RotationFormat::QuatfDropWFull | RotationFormat::QuatfDropLargestFull => 12,
        RotationFormat::QuatfDropWVariable | RotationFormat::QuatfDropLargestVariable => 0,
    }
}

/// Rebuilds w (and the dropped component) of 4 rotations and normalizes them when `normalize`.
///
/// Without AVX, C++ uses unpacking variant 1: `rebuild_constant_rotations_x4`, then
/// `quat_normalize_x4`. With AVX (`RTM_AVX_INTRINSICS`), it uses variant 2, which computes
/// differently: the squared length is `(x² + y²) + (z² + |1 - x² - y² - z²|)`, from the squares
/// before the square root of w, and the rotations are normalized before the dropped component
/// moves to its place.
#[inline(always)]
fn rebuild_and_normalize_x4<S: DecompressionSettings>(
    rotation_format: RotationFormat,
    normalize: bool,
    xxxx: &mut Vector4f,
    yyyy: &mut Vector4f,
    zzzz: &mut Vector4f,
) -> Vector4f {
    #[cfg(not(all(acl_simd = "sse", target_feature = "avx")))]
    {
        let mut wwww = rebuild_constant_rotations_x4::<S>(rotation_format, xxxx, yyyy, zzzz);
        if normalize {
            quat_normalize_x4(xxxx, yyyy, zzzz, &mut wwww);
        }
        wwww
    }
    #[cfg(all(acl_simd = "sse", target_feature = "avx"))]
    {
        let drop_largest = is_rotation_format_drop_largest_supported::<S>(rotation_format);
        let drops = drop_largest.then(|| decode_dropped_component_from_floats_x4(xxxx, yyyy));

        // quat_from_positive_w_avx8
        let xxxx_squared = *xxxx * *xxxx;
        let yyyy_squared = *yyyy * *yyyy;
        let zzzz_squared = *zzzz * *zzzz;
        let wwww_squared = ((Vector4f::splat(1.0) - xxxx_squared) - yyyy_squared) - zzzz_squared;
        let wwww_squared_abs = wwww_squared.abs();
        let mut wwww = wwww_squared_abs.sqrt();

        if normalize {
            // quat_normalize_avx8
            let dot = (xxxx_squared + yyyy_squared) + (zzzz_squared + wwww_squared_abs);
            let inv_length = Vector4f::splat(1.0) / dot.sqrt();
            *xxxx = *xxxx * inv_length;
            *yyyy = *yyyy * inv_length;
            *zzzz = *zzzz * inv_length;
            wwww = wwww * inv_length;
        }

        if let Some([drops_x, drops_y, drops_z]) = drops {
            quat_restore_dropped_component_x4(
                xxxx, yyyy, zzzz, &mut wwww, drops_x, drops_y, drops_z,
            );
        }
        wwww
    }
}

/// `rebuild_constant_rotations_x4`: rebuilds w (and the dropped component) of 4 rotations.
#[cfg(not(all(acl_simd = "sse", target_feature = "avx")))]
#[inline(always)]
fn rebuild_constant_rotations_x4<S: DecompressionSettings>(
    rotation_format: RotationFormat,
    xxxx: &mut Vector4f,
    yyyy: &mut Vector4f,
    zzzz: &mut Vector4f,
) -> Vector4f {
    if is_rotation_format_drop_largest_supported::<S>(rotation_format) {
        let [drops_x, drops_y, drops_z] = decode_dropped_component_from_floats_x4(xxxx, yyyy);
        let mut wwww = quat_from_positive_w_x4(*xxxx, *yyyy, *zzzz);
        if drops_x.or(drops_y).or(drops_z).mask_any_true() {
            quat_restore_dropped_component_x4(
                xxxx, yyyy, zzzz, &mut wwww, drops_x, drops_y, drops_z,
            );
        }
        wwww
    } else {
        quat_from_positive_w_x4(*xxxx, *yyyy, *zzzz)
    }
}

/// `constant_track_cache_read_cursor_v0`
#[derive(Default)]
pub struct ReadCursor {
    cache_read_index: u32,
}

/// `constant_track_cache_v0`
pub struct ConstantTrackCache {
    pub cached_rotations: MaybeUninit<[Quatf; CACHE_SIZE as usize]>,
    pub cache_write_index: u32,
    pub num_left_to_unpack: u32,
    pub constant_data_rotations: *const u8,
    pub constant_data_translations: *const u8,
    pub constant_data_scales: *const u8,
}

impl ConstantTrackCache {
    /// `initialize`
    #[inline(always)]
    pub fn new<S: DecompressionSettings>(context: &PersistentContext) -> Self {
        let transform_header_ptr = context.transform_header();
        let num_constant_rotation_samples =
            context.transform_header_u32(transform_header::NUM_CONSTANT_ROTATION_SAMPLES);
        let num_constant_translation_samples =
            context.transform_header_u32(transform_header::NUM_CONSTANT_TRANSLATION_SAMPLES);

        let rotation_format = get_rotation_format::<S>(context.rotation_format);
        let packed_format = if rotation_format.is_variable() {
            rotation_format.variant().highest_precision()
        } else {
            rotation_format
        };
        let packed_rotation_size = packed_rotation_size(packed_format) as usize;
        let packed_translation_size = 12;

        let constant_data_rotations = transform_header_ptr.wrapping_add(
            context.transform_header_u32(transform_header::CONSTANT_TRACK_DATA_OFFSET) as usize,
        );
        let constant_data_translations = constant_data_rotations
            .wrapping_add(packed_rotation_size * num_constant_rotation_samples as usize);
        let constant_data_scales = constant_data_translations
            .wrapping_add(packed_translation_size * num_constant_translation_samples as usize);

        Self {
            cached_rotations: MaybeUninit::uninit(),
            cache_write_index: 0,
            num_left_to_unpack: num_constant_rotation_samples,
            constant_data_rotations,
            constant_data_translations,
            constant_data_scales,
        }
    }

    #[inline(always)]
    const fn cache_ptr(&mut self, index: u32) -> *mut Quatf {
        self.cached_rotations
            .as_mut_ptr()
            .cast::<Quatf>()
            .wrapping_add(index as usize)
    }

    /// `unpack_rotation_group`: unpacks up to 16 rotations when fewer than 16 are cached.
    #[inline(always)]
    pub fn unpack_rotation_group<S: DecompressionSettings>(
        &mut self,
        context: &PersistentContext,
        read_cursor: &ReadCursor,
    ) {
        let num_left_to_unpack = self.num_left_to_unpack;
        if num_left_to_unpack == 0 {
            return; // Nothing left to do, we are done
        }

        let num_cached = self
            .cache_write_index
            .wrapping_sub(read_cursor.cache_read_index);
        if num_cached >= 16 {
            return; // Enough cached, nothing to do
        }

        let rotation_format = get_rotation_format::<S>(context.rotation_format);

        let mut num_to_unpack = num_left_to_unpack.min(16);
        self.num_left_to_unpack = num_left_to_unpack - num_to_unpack;

        let cache_write_index = self.cache_write_index % CACHE_SIZE;
        self.cache_write_index += num_to_unpack;

        let mut constant_track_data = self.constant_data_rotations;
        let mut cache_ptr = self.cache_ptr(cache_write_index);
        let normalize = S::rotation_normalization_policy() == RotationNormalizationPolicy::Always;

        // SAFETY: the constant data holds `num_constant_rotation_samples` packed rotations, with
        // the padding the compressor adds for unaligned 16 byte loads. The cache has 32 entries,
        // the write index is below 16 when we unpack and we write at most 16 entries.
        unsafe {
            if is_rotation_format_full_supported::<S>(rotation_format) {
                for _ in 0..num_to_unpack {
                    let sample = Quatf::from_vector(Vector4f::load(constant_track_data));
                    cache_ptr.write(sample);
                    constant_track_data = constant_track_data.add(16);
                    cache_ptr = cache_ptr.add(1);
                }
            } else {
                if num_to_unpack >= 8 {
                    num_to_unpack -= 8;

                    let mut xxxx0 = Vector4f::load(constant_track_data);
                    let mut yyyy0 = Vector4f::load(constant_track_data.add(16));
                    let mut zzzz0 = Vector4f::load(constant_track_data.add(32));
                    let mut xxxx1 = Vector4f::load(constant_track_data.add(48));
                    let mut yyyy1 = Vector4f::load(constant_track_data.add(64));
                    let mut zzzz1 = Vector4f::load(constant_track_data.add(80));
                    constant_track_data = constant_track_data.add(96);

                    let wwww0 = rebuild_and_normalize_x4::<S>(
                        rotation_format,
                        normalize,
                        &mut xxxx0,
                        &mut yyyy0,
                        &mut zzzz0,
                    );
                    let wwww1 = rebuild_and_normalize_x4::<S>(
                        rotation_format,
                        normalize,
                        &mut xxxx1,
                        &mut yyyy1,
                        &mut zzzz1,
                    );

                    write_transposed(cache_ptr, xxxx0, yyyy0, zzzz0, wwww0);
                    write_transposed(cache_ptr.add(4), xxxx1, yyyy1, zzzz1, wwww1);
                    cache_ptr = cache_ptr.add(8);
                }

                if num_to_unpack > 4 {
                    let mut xxxx0 = Vector4f::load(constant_track_data);
                    let mut yyyy0 = Vector4f::load(constant_track_data.add(16));
                    let mut zzzz0 = Vector4f::load(constant_track_data.add(32));
                    constant_track_data = constant_track_data.add(48);

                    let load_size = (num_to_unpack - 4) as usize * 4;
                    let mut xxxx1 = Vector4f::load(constant_track_data);
                    let mut yyyy1 = Vector4f::load(constant_track_data.add(load_size));
                    let mut zzzz1 = Vector4f::load(constant_track_data.add(load_size * 2));
                    constant_track_data = constant_track_data.add(load_size * 3);

                    let wwww0 = rebuild_and_normalize_x4::<S>(
                        rotation_format,
                        normalize,
                        &mut xxxx0,
                        &mut yyyy0,
                        &mut zzzz0,
                    );
                    let wwww1 = rebuild_and_normalize_x4::<S>(
                        rotation_format,
                        normalize,
                        &mut xxxx1,
                        &mut yyyy1,
                        &mut zzzz1,
                    );

                    write_transposed(cache_ptr, xxxx0, yyyy0, zzzz0, wwww0);
                    write_transposed(cache_ptr.add(4), xxxx1, yyyy1, zzzz1, wwww1);
                } else if num_to_unpack != 0 {
                    let load_size = num_to_unpack as usize * 4;
                    let mut xxxx = Vector4f::load(constant_track_data);
                    let mut yyyy = Vector4f::load(constant_track_data.add(load_size));
                    let mut zzzz = Vector4f::load(constant_track_data.add(load_size * 2));
                    constant_track_data = constant_track_data.add(load_size * 3);

                    let wwww = rebuild_and_normalize_x4::<S>(
                        rotation_format,
                        normalize,
                        &mut xxxx,
                        &mut yyyy,
                        &mut zzzz,
                    );

                    write_transposed(cache_ptr, xxxx, yyyy, zzzz, wwww);
                }
            }
        }

        self.constant_data_rotations = constant_track_data;
    }

    /// `skip_rotation_groups`
    #[inline(always)]
    pub fn skip_rotation_groups<S: DecompressionSettings>(
        &mut self,
        context: &PersistentContext,
        num_groups_to_skip: u32,
    ) {
        let num_to_skip = num_groups_to_skip * 4;
        self.num_left_to_unpack -= num_to_skip;

        let rotation_format = get_rotation_format::<S>(context.rotation_format);
        let sample_size = if is_rotation_format_full_supported::<S>(rotation_format) {
            16
        } else {
            12
        };
        self.constant_data_rotations = self
            .constant_data_rotations
            .wrapping_add(num_to_skip as usize * sample_size);
        prefetch(self.constant_data_rotations);
    }

    /// `unpack_rotation_within_group`
    #[inline(always)]
    pub fn unpack_rotation_within_group<S: DecompressionSettings>(
        &self,
        context: &PersistentContext,
        unpack_index: u32,
    ) -> Quatf {
        let rotation_format = get_rotation_format::<S>(context.rotation_format);
        let unpack_index = unpack_index as usize;

        // SAFETY: the group holds `group_size` packed rotations and `unpack_index` is in the group.
        unsafe {
            if is_rotation_format_full_supported::<S>(rotation_format) {
                return Quatf::from_vector(Vector4f::load(
                    self.constant_data_rotations.add(unpack_index * 16),
                ));
            }

            let group_size = self.num_left_to_unpack.min(4) as usize;
            let data = self.constant_data_rotations.cast::<u32>();
            let mut sample = if is_rotation_format_drop_largest_supported::<S>(rotation_format) {
                let mut x_bits = data.add(unpack_index).read_unaligned();
                let mut y_bits = data.add(unpack_index + group_size).read_unaligned();
                let z = f32::from_bits(data.add(unpack_index + group_size * 2).read_unaligned());

                let encoded_component = ((x_bits >> 30) & 1) | ((y_bits >> 29) & 2);
                let dropped_component = decode_dropped_component(encoded_component);
                x_bits &= !DROPPED_COMPONENT_FLOAT_BIT;
                y_bits &= !DROPPED_COMPONENT_FLOAT_BIT;

                let packed_sample =
                    Vector4f::new(f32::from_bits(x_bits), f32::from_bits(y_bits), z, 0.0);
                quat_restore_dropped_component(
                    quat_from_positive_w_stable(packed_sample),
                    dropped_component,
                )
            } else {
                let x = f32::from_bits(data.add(unpack_index).read_unaligned());
                let y = f32::from_bits(data.add(unpack_index + group_size).read_unaligned());
                let z = f32::from_bits(data.add(unpack_index + group_size * 2).read_unaligned());
                quat_from_positive_w_stable(Vector4f::new(x, y, z, 0.0))
            };

            if S::rotation_normalization_policy() == RotationNormalizationPolicy::Always {
                sample = quat_normalize_stable(sample);
            }
            sample
        }
    }

    /// `consume_rotation`
    #[inline(always)]
    pub const fn consume_rotation(&self, read_cursor: &mut ReadCursor) -> Quatf {
        let cache_read_index = read_cursor.cache_read_index;
        read_cursor.cache_read_index += 1;
        // SAFETY: the entry was written by `unpack_rotation_group` before it is consumed.
        unsafe {
            self.cached_rotations
                .as_ptr()
                .cast::<Quatf>()
                .add((cache_read_index % CACHE_SIZE) as usize)
                .read()
        }
    }

    /// `skip_translation_groups`
    #[inline(always)]
    pub fn skip_translation_groups(&mut self, num_groups_to_skip: u32) {
        let num_to_skip = num_groups_to_skip as usize * 4;
        self.constant_data_translations = self
            .constant_data_translations
            .wrapping_add(num_to_skip * 12);
        prefetch(self.constant_data_translations);
    }

    /// `unpack_translation_within_group`
    #[inline(always)]
    pub fn unpack_translation_within_group(&self, unpack_index: u32) -> Vector4f {
        // SAFETY: the sample is in the constant data, followed by more data or the padding.
        unsafe {
            Vector4f::load(
                self.constant_data_translations
                    .add(unpack_index as usize * 12),
            )
        }
    }

    /// `skip_scale_groups`
    #[inline(always)]
    pub fn skip_scale_groups(&mut self, num_groups_to_skip: u32, is_uniform_scale: bool) {
        let num_to_skip = num_groups_to_skip as usize * 4;
        let sample_size = if is_uniform_scale { 4 } else { 12 };
        self.constant_data_scales = self
            .constant_data_scales
            .wrapping_add(num_to_skip * sample_size);
        prefetch(self.constant_data_scales);
    }

    /// `unpack_scale_within_group`
    #[inline(always)]
    pub fn unpack_scale_within_group(&self, unpack_index: u32, is_uniform_scale: bool) -> Vector4f {
        // SAFETY: the sample is in the constant data, followed by more data or the padding.
        unsafe {
            if is_uniform_scale {
                Vector4f::broadcast(self.constant_data_scales.add(unpack_index as usize * 4))
            } else {
                Vector4f::load(self.constant_data_scales.add(unpack_index as usize * 12))
            }
        }
    }
}

/// Transposes 4 rotations from SOA to AOS and writes them to the cache.
///
/// # Safety
/// `cache_ptr` must be valid for writes of 4 rotations.
#[inline(always)]
pub unsafe fn write_transposed(
    cache_ptr: *mut Quatf,
    xxxx: Vector4f,
    yyyy: Vector4f,
    zzzz: Vector4f,
    wwww: Vector4f,
) {
    let [sample0, sample1, sample2, sample3] = transpose_4x4(xxxx, yyyy, zzzz, wwww);
    // SAFETY: the caller guarantees 4 writable entries.
    unsafe {
        cache_ptr.write(Quatf::from_vector(sample0));
        cache_ptr.add(1).write(Quatf::from_vector(sample1));
        cache_ptr.add(2).write(Quatf::from_vector(sample2));
        cache_ptr.add(3).write(Quatf::from_vector(sample3));
    }
}
