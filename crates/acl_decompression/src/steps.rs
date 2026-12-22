// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `acl/decompression/impl/steps/*.h` (variant 1: hybrid unrolled/CLZ bit scanning).
//!
//! Each step walks the packed sub-track types (2 bits per sub-track, 16 per `u32`, most
//! significant bits first) and writes the sub-tracks of one kind: 0 is default, 1 is constant,
//! 2 is animated.
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]

use super::animated_cache::AnimatedTrackCache;
use super::constant_cache::{ConstantTrackCache, ReadCursor};
use super::context::PersistentContext;
use super::settings::{DecompressionSettings, VectorAdapter};
use super::track_writer::{DefaultSubTrackMode, TrackWriter, write_scale};
use acl_core::bit_manip::{and_not, count_leading_zeros, count_set_bits};
use acl_core::math::{Quatf, Vector4f};
use acl_core::types::SampleRoundingPolicy;

/// Calls `f(track_index)` for every sub-track whose bit is set in `packed_entry`. With many set
/// bits, the groups of 4 sub-tracks are unrolled; with few, set bits are found with CLZ.
///
/// `group_mask` is the bit of the first sub-track of a group: `0x8000_0000` for default and
/// animated sub-tracks (bit 1 of the type), `0x4000_0000` for constant sub-tracks (bit 0).
/// `on_group` is called before each group in the unrolled loop and before each sub-track in the
/// CLZ loop, as the animated steps unpack their cache there.
#[inline(always)]
fn for_each_sub_track(
    mut packed_entry: u32,
    curr_entry_track_index: u32,
    group_mask: u32,
    mut on_group: impl FnMut(),
    mut f: impl FnMut(u32),
) {
    let num_set_bits = count_set_bits(packed_entry);
    if num_set_bits >= 13 {
        let mut curr_entry_track_index = curr_entry_track_index;
        while packed_entry != 0 {
            let packed_group = packed_entry;
            let curr_group_track_index = curr_entry_track_index;
            packed_entry <<= 8;
            curr_entry_track_index += 4;

            on_group();

            if packed_group & group_mask != 0 {
                f(curr_group_track_index);
            }
            if packed_group & (group_mask >> 2) != 0 {
                f(curr_group_track_index + 1);
            }
            if packed_group & (group_mask >> 4) != 0 {
                f(curr_group_track_index + 2);
            }
            if packed_group & (group_mask >> 6) != 0 {
                f(curr_group_track_index + 3);
            }
        }
    } else {
        while packed_entry != 0 {
            let set_bit_index = count_leading_zeros(packed_entry);
            let highest_set_bit = 1_u32 << (31 - set_bit_index);
            packed_entry ^= highest_set_bit;

            let curr_track_index = curr_entry_track_index + (set_bit_index / 2);
            on_group();
            f(curr_track_index);
        }
    }
}

/// The packed sub-track types of one kind (`packed_sub_track_types*`).
#[derive(Clone, Copy)]
pub struct SubTrackTypes {
    pub ptr: *const u32,
}

impl SubTrackTypes {
    /// # Safety
    /// `entry_index` must be an entry of the list.
    #[inline(always)]
    const unsafe fn entry(self, entry_index: u32) -> u32 {
        // SAFETY: the caller guarantees the entry is in bounds.
        unsafe { self.ptr.add(entry_index as usize).read_unaligned() }
    }
}

/// The default sub-tracks of an entry: `~types - 0x55555555` sets bit 1 of each `00` pair.
#[inline(always)]
const fn default_entry_bits(types: u32, is_last: bool, padding_mask: u32) -> u32 {
    let packed_entry = (!types).wrapping_sub(0x5555_5555);
    let entry_padding_mask = if is_last { padding_mask } else { 0xAAAA_AAAA };
    packed_entry & entry_padding_mask
}

/// `step_unpack_default_rotations`
#[inline(always)]
pub fn unpack_default_rotations<W: TrackWriter>(
    sub_track_types: SubTrackTypes,
    last_entry_index: u32,
    padding_mask: u32,
    writer: &mut W,
) {
    if W::SKIP_ALL_ROTATIONS || W::DEFAULT_ROTATION_MODE == DefaultSubTrackMode::Skipped {
        return;
    }

    let default_rotation = if W::DEFAULT_ROTATION_MODE == DefaultSubTrackMode::Constant {
        writer.constant_default_rotation()
    } else {
        Quatf::identity()
    };

    for entry_index in 0..=last_entry_index {
        // SAFETY: the entries up to `last_entry_index` are in the clip.
        let types = unsafe { sub_track_types.entry(entry_index) };
        let packed_entry = default_entry_bits(types, entry_index == last_entry_index, padding_mask);
        for_each_sub_track(
            packed_entry,
            entry_index * 16,
            0x8000_0000,
            || {},
            |track_index| {
                if !writer.skip_track_rotation(track_index) {
                    if W::DEFAULT_ROTATION_MODE == DefaultSubTrackMode::Variable {
                        let rotation = writer.variable_default_rotation(track_index);
                        writer.write_rotation(track_index, rotation);
                    } else {
                        writer.write_rotation(track_index, default_rotation);
                    }
                }
            },
        );
    }
}

/// `step_unpack_default_translations`
#[inline(always)]
pub fn unpack_default_translations<W: TrackWriter>(
    sub_track_types: SubTrackTypes,
    last_entry_index: u32,
    padding_mask: u32,
    writer: &mut W,
) {
    if W::SKIP_ALL_TRANSLATIONS || W::DEFAULT_TRANSLATION_MODE == DefaultSubTrackMode::Skipped {
        return;
    }

    let default_translation = if W::DEFAULT_TRANSLATION_MODE == DefaultSubTrackMode::Constant {
        writer.constant_default_translation()
    } else {
        Vector4f::zero()
    };

    for entry_index in 0..=last_entry_index {
        // SAFETY: the entries up to `last_entry_index` are in the clip.
        let types = unsafe { sub_track_types.entry(entry_index) };
        let packed_entry = default_entry_bits(types, entry_index == last_entry_index, padding_mask);
        for_each_sub_track(
            packed_entry,
            entry_index * 16,
            0x8000_0000,
            || {},
            |track_index| {
                if !writer.skip_track_translation(track_index) {
                    if W::DEFAULT_TRANSLATION_MODE == DefaultSubTrackMode::Variable {
                        let translation = writer.variable_default_translation(track_index);
                        writer.write_translation(track_index, translation);
                    } else {
                        writer.write_translation(track_index, default_translation);
                    }
                }
            },
        );
    }
}

/// The default scale value of a writer.
#[inline(always)]
fn default_scale_value<W: TrackWriter>(writer: &W, legacy_default_scale: Vector4f) -> Vector4f {
    match W::DEFAULT_SCALE_MODE {
        DefaultSubTrackMode::Constant => writer.constant_default_scale(),
        DefaultSubTrackMode::Legacy => legacy_default_scale,
        DefaultSubTrackMode::Skipped | DefaultSubTrackMode::Variable => Vector4f::zero(),
    }
}

/// `step_unpack_default_scales`
#[inline(always)]
pub fn unpack_default_scales<W: TrackWriter>(
    sub_track_types: SubTrackTypes,
    last_entry_index: u32,
    padding_mask: u32,
    legacy_default_scale: Vector4f,
    is_uniform_scale: bool,
    writer: &mut W,
) {
    if W::SKIP_ALL_SCALES || W::DEFAULT_SCALE_MODE == DefaultSubTrackMode::Skipped {
        return; // Nothing to write
    }

    let default_scale = default_scale_value(writer, legacy_default_scale);

    for entry_index in 0..=last_entry_index {
        // SAFETY: the entries up to `last_entry_index` are in the clip.
        let types = unsafe { sub_track_types.entry(entry_index) };
        let packed_entry = default_entry_bits(types, entry_index == last_entry_index, padding_mask);
        for_each_sub_track(
            packed_entry,
            entry_index * 16,
            0x8000_0000,
            || {},
            |track_index| {
                if !writer.skip_track_scale(track_index) {
                    if W::DEFAULT_SCALE_MODE == DefaultSubTrackMode::Variable {
                        let scale = writer.variable_default_scale(track_index);
                        write_scale(writer, track_index, scale, is_uniform_scale);
                    } else {
                        write_scale(writer, track_index, default_scale, is_uniform_scale);
                    }
                }
            },
        );
    }
}

/// `step_set_default_scales`: the clip has no scale, every track gets the default scale.
#[inline(always)]
pub fn set_default_scales<W: TrackWriter>(
    num_tracks: u32,
    legacy_default_scale: Vector4f,
    is_uniform_scale: bool,
    writer: &mut W,
) {
    if W::SKIP_ALL_SCALES || W::DEFAULT_SCALE_MODE == DefaultSubTrackMode::Skipped {
        return;
    }

    let scale = default_scale_value(writer, legacy_default_scale);

    for track_index in 0..num_tracks {
        if !writer.skip_track_scale(track_index) {
            if W::DEFAULT_SCALE_MODE == DefaultSubTrackMode::Variable {
                let variable_scale = writer.variable_default_scale(track_index);
                write_scale(writer, track_index, variable_scale, is_uniform_scale);
            } else {
                write_scale(writer, track_index, scale, is_uniform_scale);
            }
        }
    }
}

/// `step_unpack_constant_rotations`
#[inline(always)]
pub fn unpack_constant_rotations<S: DecompressionSettings, W: TrackWriter>(
    sub_track_types: SubTrackTypes,
    last_entry_index: u32,
    context: &PersistentContext,
    constant_track_cache: &mut ConstantTrackCache,
    writer: &mut W,
) {
    if W::SKIP_ALL_ROTATIONS {
        return;
    }

    let mut read_cursor = ReadCursor::default();

    for entry_index in 0..=last_entry_index {
        // SAFETY: the entries up to `last_entry_index` are in the clip.
        let types = unsafe { sub_track_types.entry(entry_index) };
        let packed_entry = and_not(!0x5555_5555, types);

        constant_track_cache.unpack_rotation_group::<S>(context, &read_cursor);

        let cache = &*constant_track_cache;
        for_each_sub_track(
            packed_entry,
            entry_index * 16,
            0x4000_0000,
            || {},
            |track_index| {
                let rotation = cache.consume_rotation(&mut read_cursor);
                if !writer.skip_track_rotation(track_index) {
                    writer.write_rotation(track_index, rotation);
                }
            },
        );
    }
}

/// `step_unpack_constant_translations`
#[inline(always)]
pub fn unpack_constant_translations<W: TrackWriter>(
    sub_track_types: SubTrackTypes,
    last_entry_index: u32,
    mut constant_data_translations: *const u8,
    writer: &mut W,
) {
    if W::SKIP_ALL_TRANSLATIONS {
        return;
    }

    for entry_index in 0..=last_entry_index {
        // SAFETY: the entries up to `last_entry_index` are in the clip.
        let types = unsafe { sub_track_types.entry(entry_index) };
        let packed_entry = and_not(!0x5555_5555, types);
        for_each_sub_track(
            packed_entry,
            entry_index * 16,
            0x4000_0000,
            || {},
            |track_index| {
                let translation_ptr = constant_data_translations;
                constant_data_translations = constant_data_translations.wrapping_add(12);
                if !writer.skip_track_translation(track_index) {
                    // SAFETY: the sample is in the constant data, followed by more data or padding.
                    let translation = unsafe { Vector4f::load(translation_ptr) };
                    writer.write_translation(track_index, translation);
                }
            },
        );
    }
}

/// `step_unpack_constant_scales`
#[inline(always)]
pub fn unpack_constant_scales<W: TrackWriter>(
    sub_track_types: SubTrackTypes,
    last_entry_index: u32,
    mut constant_data_scales: *const u8,
    is_uniform_scale: bool,
    writer: &mut W,
) {
    if W::SKIP_ALL_SCALES {
        return;
    }

    let scale_sample_size = if is_uniform_scale { 4 } else { 12 };

    for entry_index in 0..=last_entry_index {
        // SAFETY: the entries up to `last_entry_index` are in the clip.
        let types = unsafe { sub_track_types.entry(entry_index) };
        let packed_entry = and_not(!0x5555_5555, types);
        for_each_sub_track(
            packed_entry,
            entry_index * 16,
            0x4000_0000,
            || {},
            |track_index| {
                let scale_ptr = constant_data_scales;
                constant_data_scales = constant_data_scales.wrapping_add(scale_sample_size);
                if !writer.skip_track_scale(track_index) {
                    // SAFETY: the sample is in the constant data, followed by more data or padding.
                    let scale = unsafe {
                        if is_uniform_scale {
                            Vector4f::broadcast(scale_ptr)
                        } else {
                            Vector4f::load(scale_ptr)
                        }
                    };
                    write_scale(writer, track_index, scale, is_uniform_scale);
                }
            },
        );
    }
}

/// `step_unpack_animated_rotations`
#[inline(always)]
pub fn unpack_animated_rotations<S: DecompressionSettings, W: TrackWriter>(
    sub_track_types: SubTrackTypes,
    last_entry_index: u32,
    context: &PersistentContext,
    animated_track_cache: &mut AnimatedTrackCache,
    writer: &mut W,
) {
    if W::SKIP_ALL_ROTATIONS {
        return;
    }

    let rounding_policy = context.effective_rounding_policy;

    for entry_index in 0..=last_entry_index {
        // SAFETY: the entries up to `last_entry_index` are in the clip.
        let types = unsafe { sub_track_types.entry(entry_index) };
        let packed_entry = and_not(!0xAAAA_AAAA, types);

        // The cache is used by both closures: one unpacks, the other consumes. Use a raw pointer
        // so both can hold it, they never run at the same time.
        let cache: *mut AnimatedTrackCache = animated_track_cache;
        for_each_sub_track(
            packed_entry,
            entry_index * 16,
            0x8000_0000,
            || {
                // SAFETY: the closures never run at the same time and the cache outlives them.
                let cache = unsafe { &mut *cache };
                if cache.should_unpack_rotation_group() {
                    cache.unpack_rotation_group::<S>(context);
                }
            },
            |track_index| {
                // SAFETY: the closures never run at the same time and the cache outlives them.
                let cache = unsafe { &mut *cache };
                let policy = if S::is_per_track_rounding_supported() {
                    writer.rounding_policy(rounding_policy, track_index)
                } else {
                    SampleRoundingPolicy::None
                };
                let rotation = cache.consume_rotation(policy);
                if !writer.skip_track_rotation(track_index) {
                    writer.write_rotation(track_index, rotation);
                }
            },
        );
    }
}

/// `step_unpack_animated_translations` and `step_unpack_animated_scales`
#[inline(always)]
pub fn unpack_animated_vectors<A: VectorAdapter, W: TrackWriter>(
    sub_track_types: SubTrackTypes,
    last_entry_index: u32,
    context: &PersistentContext,
    animated_track_cache: &mut AnimatedTrackCache,
    is_uniform_scale: bool,
    writer: &mut W,
) {
    if (A::IS_SCALE && W::SKIP_ALL_SCALES) || (!A::IS_SCALE && W::SKIP_ALL_TRANSLATIONS) {
        return;
    }

    let rounding_policy = context.effective_rounding_policy;

    for entry_index in 0..=last_entry_index {
        // SAFETY: the entries up to `last_entry_index` are in the clip.
        let types = unsafe { sub_track_types.entry(entry_index) };
        let packed_entry = and_not(!0xAAAA_AAAA, types);

        // See `unpack_animated_rotations`
        let cache: *mut AnimatedTrackCache = animated_track_cache;
        for_each_sub_track(
            packed_entry,
            entry_index * 16,
            0x8000_0000,
            || {
                // SAFETY: the closures never run at the same time and the cache outlives them.
                let cache = unsafe { &mut *cache };
                let should_unpack = if A::IS_SCALE {
                    cache.should_unpack_scale_group()
                } else {
                    cache.should_unpack_translation_group()
                };
                if should_unpack {
                    cache.unpack_vector_group::<A>(context, is_uniform_scale);
                }
            },
            |track_index| {
                // SAFETY: the closures never run at the same time and the cache outlives them.
                let cache = unsafe { &mut *cache };
                let policy = if A::Settings::is_per_track_rounding_supported() {
                    writer.rounding_policy(rounding_policy, track_index)
                } else {
                    SampleRoundingPolicy::None
                };
                let sample = cache.consume_vector::<A>(policy);
                if A::IS_SCALE {
                    if !writer.skip_track_scale(track_index) {
                        write_scale(writer, track_index, sample, is_uniform_scale);
                    }
                } else if !writer.skip_track_translation(track_index) {
                    writer.write_translation(track_index, sample);
                }
            },
        );
    }
}
