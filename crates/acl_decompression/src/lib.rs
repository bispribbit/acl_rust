// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Decompression: port of `acl/decompression/decompress.h` (`decompression_context`).
//!
//! It decompresses transform tracks (`decompress_tracks_v0` and `decompress_track_v0` of
//! `decompression.transform.h`) and scalar tracks (`decompression.scalar.h`).
//!
//! ```no_run
//! use acl_core::{AlignedBuffer, CompressedTracks, SampleRoundingPolicy};
//! use acl_decompression::{DecompressionContext, DefaultTransformDecompressionSettings, PoseWriter};
//!
//! let buffer = AlignedBuffer::from_bytes(&std::fs::read("clip.acl").unwrap());
//! let tracks = CompressedTracks::new(buffer.as_bytes(), false).unwrap();
//! let mut context = DecompressionContext::<DefaultTransformDecompressionSettings>::new();
//! context.initialize(tracks).unwrap();
//! context.seek(0.5, SampleRoundingPolicy::None);
//! let mut pose = PoseWriter::new(tracks.num_tracks());
//! context.decompress_tracks(&mut pose);
//! ```
//!
//! This is the runtime part of the library: `no_std`, it needs only `alloc`. The `std` feature
//! uses the `std` float functions.
#![expect(
    unsafe_code,
    reason = "SIMD intrinsics and raw-pointer decompression, as in the C++ library"
)]
#![no_std]
#![expect(
    clippy::cast_ptr_alignment,
    reason = "every cast pointer is read with read_unaligned, _mm_loadu_* or _mm_loadl_epi64, which accept any alignment"
)]
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod animated_cache;
mod constant_cache;
#[doc(hidden)]
pub mod context;
pub mod database;
#[doc(hidden)]
pub mod scalar;
pub mod settings;
mod steps;
pub mod track_writer;

use core::fmt;
use core::marker::PhantomData;

use animated_cache::AnimatedTrackCache;
use constant_cache::ConstantTrackCache;
use context::{PersistentContext, prefetch, transform_header};
use scalar::ScalarContext;
pub use settings::{
    AllFeaturesDecompressionSettings, AllFeaturesWithDatabaseDecompressionSettings,
    DecompressionSettings, DefaultScalarDecompressionSettings,
    DefaultTransformDecompressionSettings, RotationNormalizationPolicy,
};
use settings::{ScaleAdapter, TranslationAdapter};
use steps::SubTrackTypes;
pub use track_writer::{DefaultSubTrackMode, PoseWriter, TrackWriter};

use acl_core::bit_manip::{and_not, count_set_bits};
use acl_core::compressed_database::CompressedDatabase;
use acl_core::compressed_tracks::{CompressedTracks, NUM_SUB_TRACKS_PER_PACKED_ENTRY};
use acl_core::math::{Quatf, Vector4f};
use acl_core::types::{
    CompressedTracksVersion, SampleLoopingPolicy, SampleRoundingPolicy, TrackType,
};
use database::DatabaseContext;

/// Why a decompression context cannot be initialized with a compressed track list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitializeError {
    /// The settings do not support the track type.
    UnsupportedTrackType,
    /// The settings do not support the version.
    UnsupportedVersion,
    /// The settings do not support the rotation, translation, or scale format.
    UnsupportedFormat,
    /// The clip has samples stored in a database, which the settings do not support.
    DatabaseNotSupported,
    /// The database context is not initialized.
    DatabaseNotInitialized,
    /// The database does not contain the clip.
    NotContainedInDatabase,
    /// The scalar tracks have extended samples and the settings do not support them.
    ExtendedSamplesNotSupported,
}

impl fmt::Display for InitializeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::UnsupportedTrackType => {
                "the decompression settings do not support the track type"
            }
            Self::UnsupportedVersion => "the decompression settings do not support the version",
            Self::UnsupportedFormat => {
                "the decompression settings do not support a format of the clip"
            }
            Self::DatabaseNotSupported => {
                "the decompression settings do not support clips with a database"
            }
            Self::DatabaseNotInitialized => "the database context is not initialized",
            Self::NotContainedInDatabase => "the database does not contain the clip",
            Self::ExtendedSamplesNotSupported => {
                "the decompression settings do not support extended samples"
            }
        };
        f.write_str(message)
    }
}

impl core::error::Error for InitializeError {}

/// Whether the settings support any scalar track type: false makes the scalar code disappear.
#[inline(always)]
fn supports_scalar_tracks<S: DecompressionSettings>() -> bool {
    S::is_track_type_supported(TrackType::Float1f)
        || S::is_track_type_supported(TrackType::Float2f)
        || S::is_track_type_supported(TrackType::Float3f)
        || S::is_track_type_supported(TrackType::Float4f)
        || S::is_track_type_supported(TrackType::Vector4f)
}

/// Whether the settings support any transform track type: false makes the transform code disappear.
#[inline(always)]
fn supports_transform_tracks<S: DecompressionSettings>() -> bool {
    S::is_track_type_supported(TrackType::Vqvf)
        || S::is_track_type_supported(TrackType::Vqf)
        || S::is_track_type_supported(TrackType::Vqsf)
}

/// `acl::decompression_context`: decompresses transform tracks (`vqvf`, `vqf`, `vqsf`) or scalar
/// tracks (`float1f` to `float4f`, `vector4f`), as the settings allow.
///
/// As in C++, the transform context comes first and its `tracks` pointer tells whether the
/// context is initialized: seeking and decompressing touch as few cache lines as possible.
#[repr(C)]
pub struct DecompressionContext<'a, S: DecompressionSettings> {
    context: PersistentContext,
    scalar_context: ScalarContext,
    tracks: Option<CompressedTracks<'a>>,
    is_scalar: bool,
    _settings: PhantomData<fn() -> S>,
}

impl<S: DecompressionSettings> Default for DecompressionContext<'_, S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: DecompressionSettings> fmt::Debug for DecompressionContext<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecompressionContext")
            .field("tracks", &self.tracks)
            .finish_non_exhaustive()
    }
}

impl<'a, S: DecompressionSettings> DecompressionContext<'a, S> {
    pub fn new() -> Self {
        Self {
            context: PersistentContext::default(),
            scalar_context: ScalarContext::default(),
            is_scalar: false,
            tracks: None,
            _settings: PhantomData,
        }
    }

    /// Whether the context is bound to a track list, read from the persistent context in use.
    #[inline(always)]
    fn is_bound(&self) -> bool {
        if self.uses_scalar_path() {
            self.scalar_context.is_initialized()
        } else {
            !self.context.tracks.is_null()
        }
    }

    /// The scalar path is taken only when the settings support scalar tracks.
    #[inline(always)]
    fn uses_scalar_path(&self) -> bool {
        if !supports_scalar_tracks::<S>() {
            return false;
        }
        if !supports_transform_tracks::<S>() {
            return true;
        }
        self.is_scalar
    }

    /// Binds the context to a compressed track list. Seek before decompressing.
    ///
    /// # Errors
    /// When the settings do not support the track type or the compressed format.
    pub fn initialize(&mut self, tracks: CompressedTracks<'a>) -> Result<(), InitializeError> {
        self.initialize_impl(tracks, None)
    }

    /// `initialize(tracks, database)`: binds the context to a compressed track list and the
    /// database that holds its lower tiers. Seek before decompressing.
    ///
    /// # Errors
    /// When the settings do not support the track type, the compressed format or databases,
    /// when the database context is not initialized, or when it does not contain the clip.
    pub fn initialize_with_database(
        &mut self,
        tracks: CompressedTracks<'a>,
        database: &'a DatabaseContext<'_>,
    ) -> Result<(), InitializeError> {
        if !database.is_initialized() {
            return Err(InitializeError::DatabaseNotInitialized);
        }
        self.initialize_impl(tracks, Some(database))
    }

    fn initialize_impl(
        &mut self,
        tracks: CompressedTracks<'a>,
        database: Option<&'a DatabaseContext<'_>>,
    ) -> Result<(), InitializeError> {
        let track_type = tracks.track_type();
        if !S::is_track_type_supported(track_type) {
            return Err(InitializeError::UnsupportedTrackType);
        }
        let version = tracks.version();
        let version_supported = S::version_supported();
        if version_supported != CompressedTracksVersion::ANY && version != version_supported {
            return Err(InitializeError::UnsupportedVersion);
        }
        if (tracks.has_database() || database.is_some()) && !S::is_database_supported() {
            return Err(InitializeError::DatabaseNotSupported);
        }
        if let Some(database) = database
            && !database.contains(&tracks)
        {
            return Err(InitializeError::NotContainedInDatabase);
        }

        if track_type.is_transform() {
            if !S::is_rotation_format_supported(tracks.rotation_format())
                || !S::is_translation_format_supported(tracks.translation_format())
                || (tracks.has_scale() && !S::is_scale_format_supported(tracks.scale_format()))
            {
                return Err(InitializeError::UnsupportedFormat);
            }
            let database = database.map(|database| (database.runtime(), database.db_hash()));
            context::initialize::<S>(&mut self.context, &tracks, database);
        } else if !scalar::initialize::<S>(&mut self.scalar_context, &tracks) {
            return Err(InitializeError::ExtendedSamplesNotSupported);
        }

        self.is_scalar = !track_type.is_transform();
        self.tracks = Some(tracks);
        Ok(())
    }

    pub const fn is_initialized(&self) -> bool {
        self.tracks.is_some()
    }

    pub const fn compressed_tracks(&self) -> Option<CompressedTracks<'a>> {
        self.tracks
    }

    /// `relocated(tracks)`: rebinds the context to a compressed track list that moved in memory,
    /// without re-initializing it. The context must not be bound to a database.
    ///
    /// Returns whether rebinding was successful.
    #[must_use]
    pub fn relocated(&mut self, tracks: CompressedTracks<'a>) -> bool {
        self.relocated_impl(tracks, None)
    }

    /// `relocated(tracks, database)`: rebinds the context to a compressed track list and a
    /// database context that moved in memory, without re-initializing it.
    ///
    /// Returns whether rebinding was successful.
    #[must_use]
    pub fn relocated_with_database(
        &mut self,
        tracks: CompressedTracks<'a>,
        database: &'a DatabaseContext<'_>,
    ) -> bool {
        if !self.is_initialized() {
            return false; // Not initialized, cannot be relocated
        }
        if !database.is_initialized() || !database.contains(&tracks) {
            return false;
        }
        self.relocated_impl(tracks, Some(database))
    }

    /// `relocated_v0` (the scalar `relocated_v0` ignores the database).
    fn relocated_impl(
        &mut self,
        tracks: CompressedTracks<'a>,
        database: Option<&'a DatabaseContext<'_>>,
    ) -> bool {
        let Some(bound_tracks) = self.tracks else {
            return false; // Not initialized, cannot be relocated
        };
        let version_supported = S::version_supported();
        if version_supported != CompressedTracksVersion::ANY
            && tracks.version() != version_supported
        {
            return false;
        }
        if self.uses_scalar_path() {
            if bound_tracks.hash() != tracks.hash() {
                return false; // Hash is different, this instance did not relocate, it is different
            }
            self.scalar_context.tracks = tracks.as_ptr();
            // Reset the sample time to force seek() to be called again
            self.scalar_context.sample_time = -1.0;
        } else {
            if self.context.tracks_hash != tracks.hash() {
                return false; // Hash is different, this instance did not relocate, it is different
            }
            let db_hash = database.map_or(0, DatabaseContext::db_hash);
            if self.context.db_hash != db_hash {
                return false; // Hash is different, this instance did not relocate, it is different
            }

            // The instances are identical and might have relocated, update our metadata
            self.context.tracks = tracks.as_ptr();
            self.context.db = database.map_or(core::ptr::null(), |database| {
                core::ptr::from_ref(database.runtime())
            });

            // Reset the sample time to force seek() to be called again.
            // The context otherwise contains pointers within the tracks and database instances
            // that are populated during seek.
            self.context.sample_time = -1.0;
        }
        self.tracks = Some(tracks);
        true
    }

    /// `is_bound_to(tracks)`: whether the context is bound to the compressed track list.
    pub fn is_bound_to(&self, tracks: &CompressedTracks<'_>) -> bool {
        let Some(bound_tracks) = self.tracks else {
            return false;
        };
        if !core::ptr::eq(bound_tracks.as_ptr(), tracks.as_ptr()) {
            return false; // Different pointer, no guarantees
        }
        // Must be bound to it if the hash is the same
        bound_tracks.hash() == tracks.hash()
    }

    /// `is_dirty`: whether the context is not bound to the compressed track list.
    pub fn is_dirty(&self, tracks: &CompressedTracks<'_>) -> bool {
        !self.is_bound_to(tracks)
    }

    /// `is_bound_to(database)`: whether the context is bound to the compressed database.
    pub fn is_bound_to_database(&self, database: &CompressedDatabase<'_>) -> bool {
        if !self.is_initialized() || self.uses_scalar_path() {
            return false; // Not bound to anything when not initialized
        }
        let db = self.context.db;
        if db.is_null() {
            return false; // Not bound to any database
        }
        // SAFETY: the database context outlives the borrow of this context, `'a`.
        let database_address = unsafe { (*db).database_address };
        if database_address != database.as_ptr() as usize {
            return false; // Different pointer, no guarantees
        }
        // Must be bound to it if the hash is the same
        self.context.db_hash == database.hash()
    }

    /// The looping policy used when seeking.
    pub fn looping_policy(&self) -> SampleLoopingPolicy {
        if self.uses_scalar_path() {
            self.scalar_context.looping_policy
        } else {
            self.context.looping_policy
        }
    }

    /// Overrides the looping policy of the compressed clip, if the settings support wrapping.
    pub fn set_looping_policy(&mut self, policy: SampleLoopingPolicy) {
        if let Some(tracks) = &self.tracks {
            if self.uses_scalar_path() {
                scalar::set_looping_policy::<S>(&mut self.scalar_context, tracks, policy);
            } else {
                context::set_looping_policy::<S>(&mut self.context, tracks, policy);
            }
        }
    }

    /// Seeks to a sample time in seconds.
    #[inline]
    pub fn seek(&mut self, sample_time: f32, rounding_policy: SampleRoundingPolicy) {
        if !self.is_bound() {
            return;
        }
        if self.uses_scalar_path() {
            scalar::seek::<S>(&mut self.scalar_context, sample_time, rounding_policy);
        } else {
            context::seek::<S>(&mut self.context, sample_time, rounding_policy);
        }
    }

    /// `decompress_tracks`: writes every track at the sample time.
    #[inline]
    pub fn decompress_tracks<W: TrackWriter>(&self, writer: &mut W) {
        if !self.is_bound() {
            return;
        }
        if self.uses_scalar_path() {
            scalar::decompress_tracks::<S, W>(&self.scalar_context, writer);
        } else {
            decompress_tracks_v0::<S, W>(&self.context, writer);
        }
    }

    /// `decompress_track`: writes a single track at the sample time.
    #[inline]
    pub fn decompress_track<W: TrackWriter>(&self, track_index: u32, writer: &mut W) {
        if !self.is_bound() {
            return;
        }
        if self.uses_scalar_path() {
            scalar::decompress_track::<S, W>(&self.scalar_context, track_index, writer);
        } else {
            decompress_track_v0::<S, W>(&self.context, track_index, writer);
        }
    }
}

/// The sub-track type lists of the clip: rotations, translations, scales.
#[inline(always)]
const fn sub_track_type_lists(
    context: &PersistentContext,
    num_sub_track_entries: u32,
) -> [SubTrackTypes; 3] {
    let sub_track_types = context
        .transform_header()
        .wrapping_add(
            context.transform_header_u32(transform_header::SUB_TRACK_TYPES_OFFSET) as usize,
        )
        .cast::<u32>();
    let rotation_sub_track_types = sub_track_types;
    let translation_sub_track_types =
        rotation_sub_track_types.wrapping_add(num_sub_track_entries as usize);
    let scale_sub_track_types =
        translation_sub_track_types.wrapping_add(num_sub_track_entries as usize);
    [
        SubTrackTypes {
            ptr: rotation_sub_track_types,
        },
        SubTrackTypes {
            ptr: translation_sub_track_types,
        },
        SubTrackTypes {
            ptr: scale_sub_track_types,
        },
    ]
}

/// `decompress_tracks_v0`
#[inline(always)]
fn decompress_tracks_v0<S: DecompressionSettings, W: TrackWriter>(
    context: &PersistentContext,
    writer: &mut W,
) {
    let num_tracks = context.num_tracks();
    if num_tracks == 0 {
        return; // Empty track list
    }

    if context.sample_time < 0.0 {
        return; // Invalid sample time, we didn't seek yet
    }

    let default_scale = Vector4f::splat(context.default_scale());
    let has_scale = context.has_scale;
    let is_vq = context.track_type() == TrackType::Vqf as u8;
    let is_uniform_scale =
        S::is_track_type_supported(TrackType::Vqsf) && context.has_uniform_scale();

    let num_sub_track_entries = num_tracks.div_ceil(NUM_SUB_TRACKS_PER_PACKED_ENTRY);
    let last_entry_index = num_sub_track_entries - 1;

    let num_padded_sub_tracks =
        (num_sub_track_entries * NUM_SUB_TRACKS_PER_PACKED_ENTRY) - num_tracks;
    let padding_mask = if num_padded_sub_tracks != 0 {
        !(0xFFFF_FFFF_u32 >> ((NUM_SUB_TRACKS_PER_PACKED_ENTRY - num_padded_sub_tracks) * 2))
    } else {
        0xFFFF_FFFF
    };

    let [
        rotation_sub_track_types,
        translation_sub_track_types,
        scale_sub_track_types,
    ] = sub_track_type_lists(context, num_sub_track_entries);

    let mut constant_track_cache = ConstantTrackCache::new::<S>(context);

    // Prefetch the constant data
    prefetch(
        constant_track_cache
            .constant_data_rotations
            .wrapping_add(128),
    );
    prefetch(constant_track_cache.constant_data_translations);
    prefetch(
        constant_track_cache
            .constant_data_translations
            .wrapping_add(64),
    );
    prefetch(
        constant_track_cache
            .constant_data_translations
            .wrapping_add(128),
    );

    let mut animated_track_cache = AnimatedTrackCache::new::<S>(context);

    // Prefetch our sub-track types and the per track metadata
    prefetch(context.format_per_track_data[0]);
    prefetch(context.format_per_track_data[1]);

    steps::unpack_default_rotations(
        rotation_sub_track_types,
        last_entry_index,
        padding_mask,
        writer,
    );
    steps::unpack_constant_rotations::<S, W>(
        rotation_sub_track_types,
        last_entry_index,
        context,
        &mut constant_track_cache,
        writer,
    );

    {
        // By now, our bit sets have landed in the L1 and we've processed them
        // Prefetch the animated data
        let [rotations0, rotations1] = &animated_track_cache.segment_sampling_context_rotations;
        prefetch(rotations0.segment_range_data);
        prefetch(rotations0.segment_range_data.wrapping_add(64));
        prefetch(rotations1.segment_range_data);
        prefetch(rotations1.segment_range_data.wrapping_add(64));
        prefetch(rotations0.frame_animated_data());
        prefetch(rotations1.frame_animated_data());
    }

    steps::unpack_default_translations(
        translation_sub_track_types,
        last_entry_index,
        padding_mask,
        writer,
    );
    steps::unpack_constant_translations(
        translation_sub_track_types,
        last_entry_index,
        constant_track_cache.constant_data_translations,
        writer,
    );

    if has_scale {
        steps::unpack_default_scales(
            scale_sub_track_types,
            last_entry_index,
            padding_mask,
            default_scale,
            is_uniform_scale,
            writer,
        );
        steps::unpack_constant_scales(
            scale_sub_track_types,
            last_entry_index,
            constant_track_cache.constant_data_scales,
            is_uniform_scale,
            writer,
        );
    } else if !is_vq {
        steps::set_default_scales(num_tracks, default_scale, is_uniform_scale, writer);
    }

    {
        // Prefetch the per track metadata, the animated data, and the clip range data
        let [rotations0, rotations1] = &animated_track_cache.segment_sampling_context_rotations;
        prefetch(rotations0.format_per_track_data.wrapping_add(64));
        prefetch(rotations1.format_per_track_data.wrapping_add(64));
        prefetch(rotations0.frame_animated_data().wrapping_add(64));
        prefetch(rotations1.frame_animated_data().wrapping_add(64));
        prefetch(animated_track_cache.clip_range_data_rotations());
        prefetch(
            animated_track_cache
                .clip_range_data_rotations()
                .wrapping_add(64),
        );
    }

    steps::unpack_animated_rotations::<S, W>(
        rotation_sub_track_types,
        last_entry_index,
        context,
        &mut animated_track_cache,
        writer,
    );
    steps::unpack_animated_vectors::<TranslationAdapter<S>, W>(
        translation_sub_track_types,
        last_entry_index,
        context,
        &mut animated_track_cache,
        false,
        writer,
    );

    if has_scale {
        steps::unpack_animated_vectors::<ScaleAdapter<S>, W>(
            scale_sub_track_types,
            last_entry_index,
            context,
            &mut animated_track_cache,
            is_uniform_scale,
            writer,
        );
    }
}

/// `decompress_track_v0`
#[inline(always)]
fn decompress_track_v0<S: DecompressionSettings, W: TrackWriter>(
    context: &PersistentContext,
    track_index: u32,
    writer: &mut W,
) {
    let num_tracks = context.num_tracks();
    if num_tracks == 0 {
        return; // Empty track list
    }

    if context.sample_time < 0.0 {
        return; // Invalid sample time, we didn't seek yet
    }

    if track_index >= num_tracks {
        return; // Invalid track index
    }

    let default_rotation = if W::DEFAULT_ROTATION_MODE == DefaultSubTrackMode::Constant {
        writer.constant_default_rotation()
    } else {
        Quatf::identity()
    };
    let default_translation = if W::DEFAULT_TRANSLATION_MODE == DefaultSubTrackMode::Constant {
        writer.constant_default_translation()
    } else {
        Vector4f::zero()
    };
    let default_scale = match W::DEFAULT_SCALE_MODE {
        DefaultSubTrackMode::Constant => writer.constant_default_scale(),
        DefaultSubTrackMode::Legacy => Vector4f::splat(context.default_scale()),
        DefaultSubTrackMode::Skipped | DefaultSubTrackMode::Variable => Vector4f::zero(),
    };

    let has_scale = context.has_scale;
    let write_default_scale = W::DEFAULT_SCALE_MODE != DefaultSubTrackMode::Skipped
        && context.track_type() != TrackType::Vqf as u8;
    let is_uniform_scale =
        S::is_track_type_supported(TrackType::Vqsf) && context.has_uniform_scale();

    let num_sub_track_entries = num_tracks.div_ceil(NUM_SUB_TRACKS_PER_PACKED_ENTRY);
    let [
        rotation_sub_track_types,
        translation_sub_track_types,
        mut scale_sub_track_types,
    ] = sub_track_type_lists(context, num_sub_track_entries);
    if !has_scale {
        scale_sub_track_types = rotation_sub_track_types;
    }

    let scale_sub_track_mask = if has_scale { 0xFFFF_FFFF_u32 } else { 0 };

    let sub_track_entry_index = track_index / 16;
    let packed_index = track_index % 16;

    // Shift our sub-track type so that the type of our track is in the 2 least significant bits
    let packed_shift = (15 - packed_index) * 2;
    // SAFETY: the entry of the track is in the clip.
    let (rotation_types, translation_types, scale_types) = unsafe {
        (
            rotation_sub_track_types
                .ptr
                .add(sub_track_entry_index as usize)
                .read_unaligned(),
            translation_sub_track_types
                .ptr
                .add(sub_track_entry_index as usize)
                .read_unaligned(),
            scale_sub_track_types
                .ptr
                .add(sub_track_entry_index as usize)
                .read_unaligned(),
        )
    };
    let rotation_sub_track_type = (rotation_types >> packed_shift) & 0x3;
    let translation_sub_track_type = (translation_types >> packed_shift) & 0x3;
    let scale_sub_track_type = scale_sub_track_mask & (scale_types >> packed_shift) & 0x3;

    // If every track is a default track, we have nothing to unpack
    let combined_sub_track_type =
        rotation_sub_track_type | translation_sub_track_type | scale_sub_track_type;
    if combined_sub_track_type == 0 {
        write_default_track::<W>(
            writer,
            track_index,
            (default_rotation, default_translation, default_scale),
            [true, true, write_default_scale],
            is_uniform_scale,
        );
        return;
    }

    // Count how many sub-tracks of each kind come before ours
    let mut num_constant_rotations = 0;
    let mut num_constant_translations = 0;
    let mut num_constant_scales = 0;
    let mut num_animated_rotations = 0;
    let mut num_animated_translations = 0;
    let mut num_animated_scales = 0;

    let last_entry_index = track_index / NUM_SUB_TRACKS_PER_PACKED_ENTRY;
    let num_padded_sub_tracks =
        ((last_entry_index + 1) * NUM_SUB_TRACKS_PER_PACKED_ENTRY) - track_index;

    // Mask out everything after our track (and our track)
    let padding_mask = if num_padded_sub_tracks != 0 {
        0xFFFF_FFFF_u32.wrapping_shr((NUM_SUB_TRACKS_PER_PACKED_ENTRY - num_padded_sub_tracks) * 2)
    } else {
        0
    };

    for entry_index in 0..=last_entry_index {
        let entry_padding_mask = if entry_index == last_entry_index {
            padding_mask
        } else {
            0
        };
        // SAFETY: the entries up to the entry of the track are in the clip.
        let (rotation_entry, translation_entry, scale_entry) = unsafe {
            (
                rotation_sub_track_types
                    .ptr
                    .add(entry_index as usize)
                    .read_unaligned(),
                translation_sub_track_types
                    .ptr
                    .add(entry_index as usize)
                    .read_unaligned(),
                scale_sub_track_types
                    .ptr
                    .add(entry_index as usize)
                    .read_unaligned(),
            )
        };
        let rotation_sub_track_type_ = and_not(entry_padding_mask, rotation_entry);
        let translation_sub_track_type_ = and_not(entry_padding_mask, translation_entry);
        let scale_sub_track_type_ = scale_sub_track_mask & and_not(entry_padding_mask, scale_entry);

        num_constant_rotations += count_set_bits(rotation_sub_track_type_ & 0x5555_5555);
        num_animated_rotations += count_set_bits(rotation_sub_track_type_ & 0xAAAA_AAAA);
        num_constant_translations += count_set_bits(translation_sub_track_type_ & 0x5555_5555);
        num_animated_translations += count_set_bits(translation_sub_track_type_ & 0xAAAA_AAAA);
        num_constant_scales += count_set_bits(scale_sub_track_type_ & 0x5555_5555);
        num_animated_scales += count_set_bits(scale_sub_track_type_ & 0xAAAA_AAAA);
    }

    let mut rotation_group_sample_index = 0;
    let mut translation_group_sample_index = 0;
    let mut scale_group_sample_index = 0;

    let constant_track_cache = if combined_sub_track_type & 1 != 0 {
        let mut cache = ConstantTrackCache::new::<S>(context);

        if rotation_sub_track_type & 1 != 0 {
            rotation_group_sample_index = num_constant_rotations % 4;
            let num_groups_to_skip = num_constant_rotations / 4;
            if num_groups_to_skip != 0 {
                cache.skip_rotation_groups::<S>(context, num_groups_to_skip);
            }
        }

        if translation_sub_track_type & 1 != 0 {
            translation_group_sample_index = num_constant_translations % 4;
            let num_groups_to_skip = num_constant_translations / 4;
            if num_groups_to_skip != 0 {
                cache.skip_translation_groups(num_groups_to_skip);
            }
        }

        if scale_sub_track_type & 1 != 0 {
            scale_group_sample_index = num_constant_scales % 4;
            let num_groups_to_skip = num_constant_scales / 4;
            if num_groups_to_skip != 0 {
                cache.skip_scale_groups(num_groups_to_skip, is_uniform_scale);
            }
        }

        Some(cache)
    } else {
        None
    };

    let animated_track_cache = if combined_sub_track_type & 2 != 0 {
        let mut cache = AnimatedTrackCache::new::<S>(context);

        if rotation_sub_track_type & 2 != 0 {
            rotation_group_sample_index = num_animated_rotations % 4;
            let num_groups_to_skip = num_animated_rotations / 4;
            if num_groups_to_skip != 0 {
                cache.skip_rotation_groups::<S>(context, num_groups_to_skip);
            }
        }

        if translation_sub_track_type & 2 != 0 {
            translation_group_sample_index = num_animated_translations % 4;
            let num_groups_to_skip = num_animated_translations / 4;
            if num_groups_to_skip != 0 {
                cache.skip_vector_groups::<TranslationAdapter<S>>(
                    context,
                    num_groups_to_skip,
                    false,
                );
            }
        }

        if scale_sub_track_type & 2 != 0 {
            scale_group_sample_index = num_animated_scales % 4;
            let num_groups_to_skip = num_animated_scales / 4;
            if num_groups_to_skip != 0 {
                cache.skip_vector_groups::<ScaleAdapter<S>>(
                    context,
                    num_groups_to_skip,
                    is_uniform_scale,
                );
            }
        }

        Some(cache)
    } else {
        None
    };

    // Finally reached our desired track, unpack it

    if rotation_sub_track_type == 0 {
        write_default_track::<W>(
            writer,
            track_index,
            (default_rotation, default_translation, default_scale),
            [true, false, false],
            is_uniform_scale,
        );
    } else {
        let rotation = match (
            rotation_sub_track_type & 1 != 0,
            &constant_track_cache,
            &animated_track_cache,
        ) {
            (true, Some(cache), _) => {
                cache.unpack_rotation_within_group::<S>(context, rotation_group_sample_index)
            }
            (false, _, Some(cache)) => {
                cache.unpack_rotation_within_group::<S>(context, rotation_group_sample_index)
            }
            _ => Quatf::identity(),
        };
        writer.write_rotation(track_index, rotation);
    }

    if translation_sub_track_type == 0 {
        write_default_track::<W>(
            writer,
            track_index,
            (default_rotation, default_translation, default_scale),
            [false, true, false],
            is_uniform_scale,
        );
    } else {
        let translation = match (
            translation_sub_track_type & 1 != 0,
            &constant_track_cache,
            &animated_track_cache,
        ) {
            (true, Some(cache), _) => {
                cache.unpack_translation_within_group(translation_group_sample_index)
            }
            (false, _, Some(cache)) => cache.unpack_vector_within_group::<TranslationAdapter<S>>(
                context,
                translation_group_sample_index,
                false,
            ),
            _ => Vector4f::zero(),
        };
        writer.write_translation(track_index, translation);
    }

    if scale_sub_track_type == 0 {
        if write_default_scale {
            write_default_track::<W>(
                writer,
                track_index,
                (default_rotation, default_translation, default_scale),
                [false, false, true],
                is_uniform_scale,
            );
        }
    } else {
        let scale = match (
            scale_sub_track_type & 1 != 0,
            &constant_track_cache,
            &animated_track_cache,
        ) {
            (true, Some(cache), _) => {
                cache.unpack_scale_within_group(scale_group_sample_index, is_uniform_scale)
            }
            (false, _, Some(cache)) => cache.unpack_vector_within_group::<ScaleAdapter<S>>(
                context,
                scale_group_sample_index,
                is_uniform_scale,
            ),
            _ => Vector4f::zero(),
        };
        track_writer::write_scale(writer, track_index, scale, is_uniform_scale);
    }
}

/// Writes the default sub-tracks of a track that `write` selects (rotation, translation, scale).
#[inline(always)]
fn write_default_track<W: TrackWriter>(
    writer: &mut W,
    track_index: u32,
    (default_rotation, default_translation, default_scale): (Quatf, Vector4f, Vector4f),
    [write_rotation, write_translation, write_scale]: [bool; 3],
    is_uniform_scale: bool,
) {
    if write_rotation && W::DEFAULT_ROTATION_MODE != DefaultSubTrackMode::Skipped {
        let rotation = if W::DEFAULT_ROTATION_MODE == DefaultSubTrackMode::Variable {
            writer.variable_default_rotation(track_index)
        } else {
            default_rotation
        };
        writer.write_rotation(track_index, rotation);
    }

    if write_translation && W::DEFAULT_TRANSLATION_MODE != DefaultSubTrackMode::Skipped {
        let translation = if W::DEFAULT_TRANSLATION_MODE == DefaultSubTrackMode::Variable {
            writer.variable_default_translation(track_index)
        } else {
            default_translation
        };
        writer.write_translation(track_index, translation);
    }

    if write_scale {
        let scale = if W::DEFAULT_SCALE_MODE == DefaultSubTrackMode::Variable {
            writer.variable_default_scale(track_index)
        } else {
            default_scale
        };
        track_writer::write_scale(writer, track_index, scale, is_uniform_scale);
    }
}
