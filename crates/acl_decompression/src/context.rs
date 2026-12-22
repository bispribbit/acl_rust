// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `persistent_transform_decompression_context_v0`, `initialize_v0` and `seek_v0` of
//! `acl/decompression/impl/decompression.transform.h`.
#![expect(
    clippy::float_cmp,
    reason = "bit-exact port: these comparisons are exact in the C++ library, a tolerance would change the output"
)]
#![expect(
    clippy::cast_ptr_alignment,
    reason = "every cast pointer is read with read_unaligned, _mm_loadu_* or _mm_loadl_epi64, which accept any alignment"
)]
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]

use super::settings::{
    DecompressionSettings, ScaleAdapter, TranslationAdapter, get_rotation_format, get_vector_format,
};
use acl_core::bit_manip::{and_not, count_leading_zeros, count_set_bits, count_trailing_zeros};
use acl_core::compressed_tracks::{
    CompressedTracks, SEGMENT_HEADER_SIZE, STRIPPED_SEGMENT_HEADER_SIZE, SUB_HEADER_OFFSET,
    TRANSFORM_TRACKS_HEADER_SIZE,
};
use acl_core::interpolation::{
    find_linear_interpolation_alpha, find_linear_interpolation_samples_with_sample_rate,
};
use acl_core::math::scalar;
use acl_core::types::{
    CompressedTracksVersion, RotationFormat, SampleLoopingPolicy, SampleRoundingPolicy, TrackType,
    VectorFormat,
};
use core::sync::atomic::{AtomicU64, Ordering};

use super::database::DatabaseRuntime;
use acl_core::compressed_database::DATABASE_RUNTIME_CLIP_HEADER_SIZE;

/// Byte offsets of the `tracks_header` fields from the start of the buffer.
pub mod tracks_header {
    pub const NUM_TRACKS: usize = 16;
    pub const NUM_SAMPLES: usize = 20;
    pub const SAMPLE_RATE: usize = 24;
    pub const MISC_PACKED: usize = 28;
    pub const TRACK_TYPE: usize = 15;
}

/// Byte offsets of the `transform_tracks_header` fields from the transform header.
pub mod transform_header {
    pub const NUM_SEGMENTS: usize = 0;
    pub const NUM_ANIMATED_VARIABLE_SUB_TRACKS: usize = 4;
    pub const NUM_ANIMATED_ROTATION_SUB_TRACKS: usize = 8;
    pub const NUM_ANIMATED_TRANSLATION_SUB_TRACKS: usize = 12;
    pub const NUM_ANIMATED_SCALE_SUB_TRACKS: usize = 16;
    pub const NUM_CONSTANT_ROTATION_SAMPLES: usize = 20;
    pub const NUM_CONSTANT_TRANSLATION_SAMPLES: usize = 24;
    pub const DATABASE_HEADER_OFFSET: usize = 32;
    pub const SEGMENT_HEADERS_OFFSET: usize = 36;
    pub const SUB_TRACK_TYPES_OFFSET: usize = 40;
    pub const CONSTANT_TRACK_DATA_OFFSET: usize = 44;
    pub const CLIP_RANGE_DATA_OFFSET: usize = 48;
}

/// Byte offsets of the `segment_header` fields.
pub mod segment_header {
    pub const ANIMATED_POSE_BIT_SIZE: usize = 0;
    pub const ANIMATED_ROTATION_BIT_SIZE: usize = 4;
    pub const ANIMATED_TRANSLATION_BIT_SIZE: usize = 8;
    pub const SEGMENT_DATA: usize = 12;
    /// `stripped_segment_header_t::sample_indices`
    pub const SAMPLE_INDICES: usize = 16;
}

/// Reads a native endian `u32` at `ptr + offset`.
///
/// # Safety
/// The 4 bytes must be readable.
#[inline(always)]
pub const unsafe fn read_u32(ptr: *const u8, offset: usize) -> u32 {
    // SAFETY: the caller guarantees 4 readable bytes.
    unsafe { ptr.add(offset).cast::<u32>().read_unaligned() }
}

/// `memory_prefetch`: a hint, the address does not need to be valid.
#[inline(always)]
#[cfg_attr(
    not(acl_x86),
    expect(
        clippy::missing_const_for_fn,
        reason = "a no-op without x86-64, where it cannot be const"
    )
)]
pub fn prefetch(ptr: *const u8) {
    #[cfg(acl_x86)]
    {
        // SAFETY: prefetching never faults, even on an invalid address.
        unsafe {
            acl_core::math::arch::_mm_prefetch::<{ acl_core::math::arch::_MM_HINT_T0 }>(
                ptr.cast::<i8>(),
            );
        };
    }
    #[cfg(not(acl_x86))]
    {
        _ = ptr;
    }
}

/// `rtm::scalar_clamp`, with the semantics of `minss`/`maxss` on x86.
#[inline(always)]
pub fn scalar_clamp(input: f32, min: f32, max: f32) -> f32 {
    #[cfg(acl_x86)]
    {
        use acl_core::math::arch::{_mm_cvtss_f32, _mm_max_ss, _mm_min_ss, _mm_set_ss};
        // SAFETY: SSE2 is part of the x86_64 baseline.
        unsafe {
            _mm_cvtss_f32(_mm_min_ss(
                _mm_max_ss(_mm_set_ss(input), _mm_set_ss(min)),
                _mm_set_ss(max),
            ))
        }
    }
    #[cfg(not(acl_x86))]
    {
        let clamped_min = if input > min { input } else { min };
        if clamped_min < max { clamped_min } else { max }
    }
}

/// `persistent_transform_decompression_context_v0`
///
/// Laid out like the C++ struct: the fields that seek and decompression read share two cache
/// lines, and `tracks` comes first (null when not initialized).
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct PersistentContext {
    /// Start of the compressed tracks, null when not initialized.
    pub tracks: *const u8,
    pub tracks_hash: u32,
    pub clip_duration: f32,
    pub version: CompressedTracksVersion,
    pub rotation_format: RotationFormat,
    pub translation_format: VectorFormat,
    pub scale_format: VectorFormat,
    pub has_scale: bool,
    pub has_segments: bool,
    pub looping_policy: SampleLoopingPolicy,
    pub requested_rounding_policy: SampleRoundingPolicy,
    pub effective_rounding_policy: SampleRoundingPolicy,
    pub uses_single_segment: bool,
    pub sample_time: f32,
    /// The segment headers of the two samples (`segment_offsets` in C++).
    pub segment_headers: [*const u8; 2],
    pub format_per_track_data: [*const u8; 2],
    pub segment_range_data: [*const u8; 2],
    pub animated_track_data: [*const u8; 2],
    pub key_frame_bit_offsets: [u32; 2],
    pub interpolation_alpha: f32,
    /// The runtime data of the bound database context, null without a database (`db` in C++).
    pub db: *const DatabaseRuntime,
    /// The hash of the bound database, 0 without a database.
    pub db_hash: u32,
}

const _: () = assert!(
    size_of::<PersistentContext>() == 128,
    "two cache lines, as in C++"
);

impl Default for PersistentContext {
    fn default() -> Self {
        Self {
            tracks: core::ptr::null(),
            tracks_hash: 0,
            clip_duration: 0.0,
            version: CompressedTracksVersion::NONE,
            rotation_format: RotationFormat::QuatfFull,
            translation_format: VectorFormat::Vector3fFull,
            scale_format: VectorFormat::Vector3fFull,
            has_scale: false,
            has_segments: false,
            looping_policy: SampleLoopingPolicy::Clamp,
            requested_rounding_policy: SampleRoundingPolicy::None,
            effective_rounding_policy: SampleRoundingPolicy::None,
            uses_single_segment: false,
            sample_time: 0.0,
            segment_headers: [core::ptr::null(); 2],
            format_per_track_data: [core::ptr::null(); 2],
            segment_range_data: [core::ptr::null(); 2],
            animated_track_data: [core::ptr::null(); 2],
            key_frame_bit_offsets: [0; 2],
            interpolation_alpha: 0.0,
            db: core::ptr::null(),
            db_hash: 0,
        }
    }
}

impl PersistentContext {
    #[inline(always)]
    pub const fn transform_header(&self) -> *const u8 {
        self.tracks.wrapping_add(SUB_HEADER_OFFSET)
    }

    /// A `u32` field of the `tracks_header`.
    #[inline(always)]
    pub const fn tracks_header_u32(&self, offset: usize) -> u32 {
        // SAFETY: the context is initialized with a valid buffer, which holds the whole header.
        unsafe { read_u32(self.tracks, offset) }
    }

    /// A `u32` field of the `transform_tracks_header`.
    #[inline(always)]
    pub const fn transform_header_u32(&self, offset: usize) -> u32 {
        // SAFETY: the context is initialized with a valid buffer, which holds the whole header.
        unsafe { read_u32(self.transform_header(), offset) }
    }

    #[inline(always)]
    pub const fn num_tracks(&self) -> u32 {
        self.tracks_header_u32(tracks_header::NUM_TRACKS)
    }

    #[inline(always)]
    pub const fn track_type(&self) -> u8 {
        // SAFETY: the context is initialized with a valid buffer, which holds the whole header.
        unsafe { *self.tracks.add(15) }
    }

    #[inline(always)]
    pub const fn default_scale(&self) -> f32 {
        if self.tracks_header_u32(tracks_header::MISC_PACKED) & 2 != 0 {
            1.0
        } else {
            0.0
        }
    }

    #[inline(always)]
    pub const fn has_uniform_scale(&self) -> bool {
        self.track_type() == TrackType::Vqsf as u8
    }

    /// `get_segment_data`: the format, range, and animated data of a segment.
    ///
    /// # Safety
    /// `segment_header` must point to a segment header of this clip.
    #[inline(always)]
    const unsafe fn segment_data(
        &self,
        segment_header: *const u8,
    ) -> (*const u8, *const u8, *const u8) {
        // SAFETY: the caller guarantees a valid segment header; offsets come from the valid buffer.
        unsafe {
            let segment_data_offset =
                read_u32(segment_header, segment_header::SEGMENT_DATA) as usize;
            let num_animated_variable_sub_tracks = self
                .transform_header_u32(transform_header::NUM_ANIMATED_VARIABLE_SUB_TRACKS)
                as usize;
            let format_per_track_offset = SUB_HEADER_OFFSET + segment_data_offset;
            let range_offset =
                (format_per_track_offset + num_animated_variable_sub_tracks + 1) & !1;
            let range_data_size = self.segment_range_data_size();
            let animated_offset = (range_offset + range_data_size + 3) & !3;
            (
                self.tracks.add(format_per_track_offset),
                self.tracks.add(range_offset),
                self.tracks.add(animated_offset),
            )
        }
    }

    /// `get_segment_range_data_size`
    #[inline(always)]
    const fn segment_range_data_size(&self) -> usize {
        if self.transform_header_u32(transform_header::NUM_SEGMENTS) <= 1 {
            return 0;
        }
        let mut num_range_components =
            6 * self.transform_header_u32(transform_header::NUM_ANIMATED_VARIABLE_SUB_TRACKS);
        if self.has_uniform_scale() && self.scale_format_raw().is_variable() {
            num_range_components -=
                4 * self.transform_header_u32(transform_header::NUM_ANIMATED_SCALE_SUB_TRACKS);
        }
        num_range_components as usize
    }

    #[inline(always)]
    const fn scale_format_raw(&self) -> VectorFormat {
        VectorFormat::from_u8(((self.tracks_header_u32(tracks_header::MISC_PACKED) >> 2) & 1) as u8)
    }
}

/// The runtime segment headers of a clip in its database:
/// `tracks_db_header->get_clip_header(db->clip_segment_headers)->get_segment_headers()`.
///
/// # Safety
/// The clip must be contained in the database, thus its clip header offset is valid.
#[inline(always)]
unsafe fn db_segment_headers(
    transform_header_ptr: *const u8,
    db: &DatabaseRuntime,
) -> *const AtomicU64 {
    // SAFETY: the caller guarantees the clip is contained in the database: its database header
    // holds an offset within the runtime headers.
    unsafe {
        let database_header_offset = read_u32(
            transform_header_ptr,
            transform_header::DATABASE_HEADER_OFFSET,
        ) as usize;
        let clip_header_offset = read_u32(transform_header_ptr, database_header_offset) as usize;
        db.clip_segment_headers
            .as_ptr()
            .add((clip_header_offset + DATABASE_RUNTIME_CLIP_HEADER_SIZE as usize) / 8)
    }
}

/// The medium and lowest tier metadata of a runtime segment header, loaded atomically:
/// `(sample offset << 32) | sample indices`.
///
/// # Safety
/// `db_segment_headers` must hold the segment.
#[inline(always)]
unsafe fn load_tier_metadata(db_segment_headers: *const AtomicU64, segment_index: u32) -> [u64; 2] {
    // SAFETY: the caller guarantees the segment header is within the runtime headers.
    unsafe {
        let db_segment_header = db_segment_headers.add(segment_index as usize * 2);
        [
            (*db_segment_header).load(Ordering::Relaxed),
            (*db_segment_header.add(1)).load(Ordering::Relaxed),
        ]
    }
}

/// The bulk data of the medium and lowest tiers, null if not streamed in yet.
#[inline(always)]
fn load_bulk_data(db: &DatabaseRuntime) -> [*const u8; 2] {
    [
        db.bulk_data[0].load(Ordering::Relaxed).cast_const(),
        db.bulk_data[1].load(Ordering::Relaxed).cast_const(),
    ]
}

/// Selects the database tier that holds a keyframe, if any: the medium tier first, then the
/// lowest tier.
#[inline(always)]
const fn select_database_tier(
    tier_metadata: [u64; 2],
    segment_key_frame: u32,
    bulk_data: [*const u8; 2],
    sample_indices: &mut u32,
    db_animated_track_data: &mut *const u8,
) {
    let sample_index = 1_u64.wrapping_shl(31_u32.wrapping_sub(segment_key_frame));
    let [
        medium_importance_tier_metadata,
        low_importance_tier_metadata,
    ] = tier_metadata;
    let [bulk_data_medium, bulk_data_low] = bulk_data;
    if medium_importance_tier_metadata & sample_index != 0 {
        *sample_indices = medium_importance_tier_metadata as u32;
        *db_animated_track_data =
            bulk_data_medium.wrapping_add((medium_importance_tier_metadata >> 32) as usize);
    } else if low_importance_tier_metadata & sample_index != 0 {
        *sample_indices = low_importance_tier_metadata as u32;
        *db_animated_track_data =
            bulk_data_low.wrapping_add((low_importance_tier_metadata >> 32) as usize);
    }
}

/// `initialize_v0`
pub fn initialize<S: DecompressionSettings>(
    context: &mut PersistentContext,
    tracks: &CompressedTracks<'_>,
    database: Option<(&DatabaseRuntime, u32)>,
) {
    let rotation_format = get_rotation_format::<S>(tracks.rotation_format());
    let translation_format =
        get_vector_format::<TranslationAdapter<S>>(tracks.translation_format());
    let scale_format = get_vector_format::<ScaleAdapter<S>>(tracks.scale_format());

    context.tracks = tracks.as_ptr();
    context.db = database.map_or(core::ptr::null(), |(db, _)| core::ptr::from_ref(db));
    context.tracks_hash = tracks.hash();
    context.db_hash = database.map_or(0, |(_, db_hash)| db_hash);
    context.version = tracks.version();
    context.sample_time = -1.0;
    context.rotation_format = rotation_format;
    context.translation_format = translation_format;
    context.scale_format = scale_format;
    context.has_scale = tracks.has_scale();
    context.has_segments = tracks.num_segments() > 1;

    if S::is_wrapping_supported() {
        let looping_policy = tracks.looping_policy();
        context.clip_duration = tracks.finite_duration(looping_policy);
        context.looping_policy = looping_policy;
    } else {
        context.clip_duration = tracks.finite_duration(SampleLoopingPolicy::Clamp);
        context.looping_policy = SampleLoopingPolicy::Clamp;
    }
}

/// `set_looping_policy_v0`
pub fn set_looping_policy<S: DecompressionSettings>(
    context: &mut PersistentContext,
    tracks: &CompressedTracks<'_>,
    mut policy: SampleLoopingPolicy,
) {
    if !S::is_wrapping_supported() {
        return; // Only clamping is supported
    }
    if policy == SampleLoopingPolicy::AsCompressed {
        policy = tracks.looping_policy();
    }
    if context.looping_policy != policy {
        context.clip_duration = tracks.finite_duration(policy);
        context.looping_policy = policy;
    }
}

/// `seek_v0`
#[inline(always)]
pub fn seek<S: DecompressionSettings>(
    context: &mut PersistentContext,
    mut sample_time: f32,
    rounding_policy: SampleRoundingPolicy,
) {
    let num_tracks = context.num_tracks();
    if num_tracks == 0 {
        return; // Empty track list
    }

    if S::clamp_sample_time() {
        sample_time = scalar_clamp(sample_time, 0.0, context.clip_duration);
    }

    if context.sample_time == sample_time && context.requested_rounding_policy == rounding_policy {
        return;
    }

    let tracks = context.tracks;
    let transform_header = context.transform_header();

    // SAFETY: the context was initialized with a valid compressed tracks buffer. Every offset and
    // index below comes from that buffer, as in the C++ code.
    unsafe {
        let sub_track_types = transform_header
            .add(context.transform_header_u32(transform_header::SUB_TRACK_TYPES_OFFSET) as usize);
        prefetch(sub_track_types);
        prefetch(sub_track_types.wrapping_add(64));

        context.sample_time = sample_time;

        let looping_policy = if S::is_wrapping_supported() {
            context.looping_policy
        } else {
            SampleLoopingPolicy::Clamp
        };

        let num_samples = context.tracks_header_u32(tracks_header::NUM_SAMPLES);
        let sample_rate = f32::from_bits(context.tracks_header_u32(tracks_header::SAMPLE_RATE));
        let samples = find_linear_interpolation_samples_with_sample_rate(
            num_samples,
            sample_rate,
            sample_time,
            rounding_policy,
            looping_policy,
        );
        let mut clip_key_frame0 = samples.sample_index0;
        let mut clip_key_frame1 = samples.sample_index1;
        context.interpolation_alpha = samples.interpolation_alpha;

        context.requested_rounding_policy = rounding_policy;
        context.effective_rounding_policy = rounding_policy;

        let mut segment_key_frame0;
        let mut segment_key_frame1;
        let segment_header0;
        let segment_header1;

        let segment_headers = transform_header
            .add(context.transform_header_u32(transform_header::SEGMENT_HEADERS_OFFSET) as usize);
        let num_segments = context.transform_header_u32(transform_header::NUM_SEGMENTS);

        // Without database support, `has_database` is a constant false and the database code
        // compiles away
        let misc_packed = context.tracks_header_u32(tracks_header::MISC_PACKED);
        let has_database = S::is_database_supported() && misc_packed & (1 << 8) != 0;
        let db = if S::is_database_supported() {
            context.db
        } else {
            core::ptr::null()
        };
        let has_stripped_keyframes = has_database || misc_packed & (1 << 10) != 0;

        let mut db_animated_track_data0: *const u8 = core::ptr::null();
        let mut db_animated_track_data1: *const u8 = core::ptr::null();

        if num_segments == 1 {
            if has_stripped_keyframes {
                let segment_tier0_header0 = segment_headers;
                let mut sample_indices0 =
                    read_u32(segment_tier0_header0, segment_header::SAMPLE_INDICES);

                let sample_index = context.interpolation_alpha + clip_key_frame0 as f32;

                // When we load our sample indices and offsets from the database, there can be another thread writing
                // to those memory locations at the same time (e.g. streaming in/out).
                // To ensure thread safety, we atomically load the offset and sample indices.
                let mut tier_metadata0 = [0_u64; 2];

                // Combine all our loaded samples into a single bit set to find which samples we need to interpolate
                if S::is_database_supported() && !db.is_null() {
                    let db_segment_headers = db_segment_headers(transform_header, &*db);
                    tier_metadata0 = load_tier_metadata(db_segment_headers, 0);
                    sample_indices0 |= tier_metadata0[0] as u32;
                    sample_indices0 |= tier_metadata0[1] as u32;
                }

                let candidate_indices0 = sample_indices0
                    & 0xFFFF_FFFF_u32.wrapping_shl(31_u32.wrapping_sub(clip_key_frame0));
                clip_key_frame0 = 31_u32.wrapping_sub(count_trailing_zeros(candidate_indices0));

                let candidate_indices1 =
                    sample_indices0 & 0xFFFF_FFFF_u32.wrapping_shr(clip_key_frame1);
                clip_key_frame1 = count_leading_zeros(candidate_indices1);

                context.interpolation_alpha = find_linear_interpolation_alpha(
                    sample_index,
                    clip_key_frame0,
                    clip_key_frame1,
                    SampleRoundingPolicy::None,
                    looping_policy,
                );
                if rounding_policy != SampleRoundingPolicy::PerTrack
                    && scalar::floor(context.interpolation_alpha) != context.interpolation_alpha
                {
                    context.effective_rounding_policy = SampleRoundingPolicy::None;
                }

                // Find where our data lives (clip or database tier X)
                sample_indices0 = read_u32(segment_tier0_header0, segment_header::SAMPLE_INDICES);
                let mut sample_indices1 = sample_indices0; // Identical

                if S::is_database_supported() && !db.is_null() {
                    let bulk_data = load_bulk_data(&*db);
                    select_database_tier(
                        tier_metadata0,
                        clip_key_frame0,
                        bulk_data,
                        &mut sample_indices0,
                        &mut db_animated_track_data0,
                    );
                    // Only one segment, our metadata is the same for our second key frame
                    select_database_tier(
                        tier_metadata0,
                        clip_key_frame1,
                        bulk_data,
                        &mut sample_indices1,
                        &mut db_animated_track_data1,
                    );
                }

                segment_key_frame0 = count_set_bits(and_not(
                    0xFFFF_FFFF_u32.wrapping_shr(clip_key_frame0),
                    sample_indices0,
                ));
                segment_key_frame1 = count_set_bits(and_not(
                    0xFFFF_FFFF_u32.wrapping_shr(clip_key_frame1),
                    sample_indices1,
                ));
                segment_header0 = segment_tier0_header0;
                segment_header1 = segment_tier0_header0;
            } else {
                segment_header0 = segment_headers;
                segment_header1 = segment_headers;
                segment_key_frame0 = clip_key_frame0;
                segment_key_frame1 = clip_key_frame1;
            }
        } else {
            let segment_start_indices = transform_header
                .add(TRANSFORM_TRACKS_HEADER_SIZE)
                .cast::<u32>();
            let read_start_index = |segment_index: u32| {
                segment_start_indices
                    .add(segment_index as usize)
                    .read_unaligned()
            };

            let approx_num_samples_per_segment = num_samples / num_segments;
            let approx_segment_index = clip_key_frame0 / approx_num_samples_per_segment;

            let mut segment_index0 = 0;
            let mut segment_index1 = 0;

            // Our approximate segment guess is just that, a guess. The actual segments we need could be just before or after.
            // We start looking one segment earlier and up to 2 after. If we have too few segments after, we will hit the
            // sentinel value of 0xFFFFFFFF and exit the loop.
            let start_segment_index = approx_segment_index.saturating_sub(1);
            let end_segment_index = start_segment_index + 4;

            for segment_index in start_segment_index..end_segment_index {
                let start_index = read_start_index(segment_index);
                if clip_key_frame0 < start_index {
                    // We went too far, use previous segment
                    segment_index0 = segment_index.wrapping_sub(1);
                    segment_index1 = if S::is_wrapping_supported() && clip_key_frame1 == 0 {
                        0
                    } else if clip_key_frame1 < start_index {
                        segment_index0
                    } else {
                        segment_index
                    };
                    break;
                }
            }

            segment_key_frame0 = clip_key_frame0.wrapping_sub(read_start_index(segment_index0));
            segment_key_frame1 = clip_key_frame1.wrapping_sub(read_start_index(segment_index1));

            if has_stripped_keyframes {
                let segment_tier0_header0 =
                    segment_headers.add(segment_index0 as usize * STRIPPED_SEGMENT_HEADER_SIZE);
                let segment_tier0_header1 =
                    segment_headers.add(segment_index1 as usize * STRIPPED_SEGMENT_HEADER_SIZE);

                let mut sample_indices0 =
                    read_u32(segment_tier0_header0, segment_header::SAMPLE_INDICES);
                let mut sample_indices1 =
                    read_u32(segment_tier0_header1, segment_header::SAMPLE_INDICES);

                let sample_index = context.interpolation_alpha + clip_key_frame0 as f32;

                // When we load our sample indices and offsets from the database, there can be another thread writing
                // to those memory locations at the same time (e.g. streaming in/out).
                // To ensure thread safety, we atomically load the offset and sample indices.
                let mut tier_metadata0 = [0_u64; 2];
                let mut tier_metadata1 = [0_u64; 2];

                // Combine all our loaded samples into a single bit set to find which samples we need to interpolate
                if S::is_database_supported() && !db.is_null() {
                    let db_segment_headers = db_segment_headers(transform_header, &*db);
                    tier_metadata0 = load_tier_metadata(db_segment_headers, segment_index0);
                    sample_indices0 |= tier_metadata0[0] as u32;
                    sample_indices0 |= tier_metadata0[1] as u32;

                    tier_metadata1 = load_tier_metadata(db_segment_headers, segment_index1);
                    sample_indices1 |= tier_metadata1[0] as u32;
                    sample_indices1 |= tier_metadata1[1] as u32;
                }

                let candidate_indices0 = sample_indices0
                    & 0xFFFF_FFFF_u32.wrapping_shl(31_u32.wrapping_sub(segment_key_frame0));
                let stripped_key_frame0 =
                    31_u32.wrapping_sub(count_trailing_zeros(candidate_indices0));

                let candidate_indices1 =
                    sample_indices1 & 0xFFFF_FFFF_u32.wrapping_shr(segment_key_frame1);
                let stripped_key_frame1 = count_leading_zeros(candidate_indices1);

                clip_key_frame0 = read_start_index(segment_index0) + stripped_key_frame0;
                clip_key_frame1 = read_start_index(segment_index1) + stripped_key_frame1;

                context.interpolation_alpha = find_linear_interpolation_alpha(
                    sample_index,
                    clip_key_frame0,
                    clip_key_frame1,
                    SampleRoundingPolicy::None,
                    looping_policy,
                );
                if rounding_policy != SampleRoundingPolicy::PerTrack
                    && scalar::floor(context.interpolation_alpha) != context.interpolation_alpha
                {
                    context.effective_rounding_policy = SampleRoundingPolicy::None;
                }

                // Find where our data lives (clip or database tier X)
                sample_indices0 = read_u32(segment_tier0_header0, segment_header::SAMPLE_INDICES);
                sample_indices1 = read_u32(segment_tier0_header1, segment_header::SAMPLE_INDICES);

                if S::is_database_supported() && !db.is_null() {
                    let bulk_data = load_bulk_data(&*db);
                    select_database_tier(
                        tier_metadata0,
                        stripped_key_frame0,
                        bulk_data,
                        &mut sample_indices0,
                        &mut db_animated_track_data0,
                    );
                    select_database_tier(
                        tier_metadata1,
                        stripped_key_frame1,
                        bulk_data,
                        &mut sample_indices1,
                        &mut db_animated_track_data1,
                    );
                }

                segment_key_frame0 = count_set_bits(and_not(
                    0xFFFF_FFFF_u32.wrapping_shr(stripped_key_frame0),
                    sample_indices0,
                ));
                segment_key_frame1 = count_set_bits(and_not(
                    0xFFFF_FFFF_u32.wrapping_shr(stripped_key_frame1),
                    sample_indices1,
                ));
                segment_header0 = segment_tier0_header0;
                segment_header1 = segment_tier0_header1;
            } else {
                segment_header0 =
                    segment_headers.add(segment_index0 as usize * SEGMENT_HEADER_SIZE);
                segment_header1 =
                    segment_headers.add(segment_index1 as usize * SEGMENT_HEADER_SIZE);
            }
        }

        {
            let constant_data_rotations = transform_header.add(
                context.transform_header_u32(transform_header::CONSTANT_TRACK_DATA_OFFSET) as usize,
            );
            prefetch(constant_data_rotations);
            prefetch(constant_data_rotations.wrapping_add(64));
        }

        let uses_single_segment = core::ptr::eq(segment_header0, segment_header1);
        context.uses_single_segment = uses_single_segment;

        let (format_per_track_data0, segment_range_data0, animated_track_data0) =
            context.segment_data(segment_header0);
        context.format_per_track_data[0] = format_per_track_data0;
        context.segment_range_data[0] = segment_range_data0;
        context.animated_track_data[0] = animated_track_data0;

        if uses_single_segment {
            context.format_per_track_data[1] = format_per_track_data0;
            context.segment_range_data[1] = segment_range_data0;
            context.animated_track_data[1] = animated_track_data0;
        } else {
            let (format_per_track_data1, segment_range_data1, animated_track_data1) =
                context.segment_data(segment_header1);
            context.format_per_track_data[1] = format_per_track_data1;
            context.segment_range_data[1] = segment_range_data1;
            context.animated_track_data[1] = animated_track_data1;
        }

        if has_database {
            // Update our pointers if the data lives within the database
            if !db_animated_track_data0.is_null() {
                context.animated_track_data[0] = db_animated_track_data0;
            }
            if !db_animated_track_data1.is_null() {
                context.animated_track_data[1] = db_animated_track_data1;
            }
        }

        context.key_frame_bit_offsets[0] = segment_key_frame0.wrapping_mul(read_u32(
            segment_header0,
            segment_header::ANIMATED_POSE_BIT_SIZE,
        ));
        context.key_frame_bit_offsets[1] = segment_key_frame1.wrapping_mul(read_u32(
            segment_header1,
            segment_header::ANIMATED_POSE_BIT_SIZE,
        ));

        context.segment_headers = [segment_header0, segment_header1];
        _ = tracks;
    }
}
