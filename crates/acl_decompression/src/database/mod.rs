// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The runtime database: port of `acl/decompression/database/database.h`,
//! `database_settings.h`, `impl/database.impl.h` and `impl/database_context.h`.
//!
//! The Animation Compression Library is MIT licensed:
//! Copyright (c) 2020 Nicholas Frechette & Animation Compression Library contributors.
//!
//! A [`DatabaseContext`] binds a [`CompressedDatabase`] and tracks which of its chunks are
//! streamed in. Decompression contexts initialized with it read the keyframes of the streamed in
//! tiers. The context only manages the streaming bookkeeping, the actual IO is handled by the
//! [`DatabaseStreamer`] implementation provided.
//!
//! In C++ the context is a template of its `database_settings_type`, whose only member is the
//! version it supports, and which only selects code at compile time in the decompression
//! context. Here the decompression settings carry it:
//! [`DecompressionSettings::database_version_supported`](super::DecompressionSettings::database_version_supported).

mod streamer;

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};

pub use streamer::{
    DatabaseStreamer, DebugDatabaseStreamer, NullDatabaseStreamer, StreamingAction,
    StreamingRequest, StreamingRequestId, StreamingRequests,
};

use acl_core::bit_manip::{count_leading_zeros, count_set_bits, count_trailing_zeros};
use acl_core::compressed_database::{
    CompressedDatabase, DATABASE_CHUNK_HEADER_SIZE, DATABASE_CHUNK_SEGMENT_HEADER_SIZE,
    DATABASE_RUNTIME_CLIP_HEADER_SIZE, DATABASE_RUNTIME_SEGMENT_HEADER_SIZE, chunk_segment_header,
};
use acl_core::compressed_tracks::{CompressedTracks, SUB_HEADER_OFFSET};
use acl_core::types::{NUM_DATABASE_TIERS, QualityTier};

/// `database_stream_request_result`: the possible streaming request results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatabaseStreamRequestResult {
    /// Streaming is done for the requested tier
    Done,
    /// The streaming request has been dispatched
    Dispatched,
    /// The streaming request has been ignored because streaming is already in progress
    StreamingInProgress,
    /// The database context isn't initialized
    ContextNotInitialized,
    /// Invalid database tier specified
    InvalidDatabaseTier,
    /// Ran out of streaming requests
    NoFreeStreamingRequests,
}

/// The part of `database_context_v0` that seeking reads: the runtime clip and segment headers
/// and the bulk data of each tier.
///
/// The runtime headers have the C++ layout, in 8 byte words: a clip header (the clip hash in the
/// low 32 bits) followed by one segment header per segment (two words: the medium and the lowest
/// tier metadata, each `(sample offset << 32) | sample indices`). The pattern repeats for every
/// clip contained in the database.
///
/// Each segment can be split into at most 3 tiers with tier 0 being in the compressed clip itself.
/// As such, each segment can be split into at most 2 tiers within the database, each with its own
/// chunk. Each segment contains at most 32 samples. Tiers are sorted in order from most important
/// to least important and as such should stream in that order.
///
/// For thread safety reasons when streaming in asynchronously, we use a 64 bit atomic value per
/// tier. This ensures that when we read and write to it, both the offset and the indices are
/// updated in lock step. This avoids the need for fences on 64 bit systems.
///
/// Sample indices is a bit set of which sample indices are stored in our chunk. Sample offset is
/// the offset to the data, relative to the start of the bulk data. Both are zero if the data isn't
/// used or streamed in.
#[derive(Debug)]
#[doc(hidden)]
pub struct DatabaseRuntime {
    /// Runtime related data, commonly accessed
    pub clip_segment_headers: Box<[AtomicU64]>,
    /// The bulk data of the medium and lowest tiers, null when not streamed in
    pub bulk_data: [AtomicPtr<u8>; NUM_DATABASE_TIERS],
    /// The address of the bound database buffer, to check what we are bound to
    pub database_address: usize,
}

/// `bitset_description::make_from_num_bits(num_bits).get_size()`
const fn bitset_size(num_bits: u32) -> usize {
    num_bits.div_ceil(32) as usize
}

fn new_bitset(num_bits: u32) -> Box<[AtomicU32]> {
    let mut bitset = Vec::with_capacity(bitset_size(num_bits));
    bitset.resize_with(bitset_size(num_bits), AtomicU32::default);
    bitset.into_boxed_slice()
}

/// `bitset_set_range`: sets a specified range of bits to a specified value. Bit 0 is the most
/// significant bit of the first word.
fn bitset_set_range(bitset: &[AtomicU32], start_bit_index: u32, num_bits: u32, value: bool) {
    for bit_index in start_bit_index..start_bit_index + num_bits {
        let Some(entry) = bitset.get((bit_index / 32) as usize) else {
            continue;
        };
        let mask = 1_u32 << (31 - (bit_index % 32));
        if value {
            entry.fetch_or(mask, Ordering::Relaxed);
        } else {
            entry.fetch_and(!mask, Ordering::Relaxed);
        }
    }
}

/// `bitset_count_set_bits`
fn bitset_count_set_bits(bitset: &[AtomicU32]) -> u32 {
    bitset
        .iter()
        .map(|entry| count_set_bits(entry.load(Ordering::Relaxed)))
        .sum()
}

/// Reads a native endian `u32` of the bulk data.
///
/// # Safety
/// The 4 bytes must be readable.
const unsafe fn read_bulk_u32(bulk_data: *const u8, offset: usize) -> u32 {
    // SAFETY: the caller guarantees 4 readable bytes.
    unsafe { bulk_data.add(offset).cast::<u32>().read_unaligned() }
}

/// `database_context`: binds a compressed database and manages the streaming of its tiers.
///
/// Streaming takes `&self`, as the context is shared with the decompression contexts that read
/// from it. The decompression contexts may decompress while a tier streams in, never while it
/// streams out.
///
/// Note that the context only manages the streaming bookkeeping, the actual IO is handled by the
/// [`DatabaseStreamer`] implementation provided.
pub struct DatabaseContext<'a> {
    runtime: DatabaseRuntime,
    /// The bound database, `None` when the context is not initialized
    db: Option<CompressedDatabase<'a>>,
    // Streaming related data not commonly accessed
    // We use arrays so we can index with (tier - 1) as our index
    // Index 0 = medium importance tier, index 1 = low importance
    streamers: [Option<&'a dyn DatabaseStreamer>; NUM_DATABASE_TIERS],
    /// Bit sets of the chunks that are streamed in, for each tier
    loaded_chunks: [Box<[AtomicU32]>; NUM_DATABASE_TIERS],
    /// Bit sets of the chunks that a streaming request in flight streams in or out, for each tier
    streaming_chunks: [Box<[AtomicU32]>; NUM_DATABASE_TIERS],
    /// Cached hash of the bound database instance
    db_hash: u32,
}

impl fmt::Debug for DatabaseContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DatabaseContext")
            .field("db", &self.db)
            .field("db_hash", &self.db_hash)
            .finish_non_exhaustive()
    }
}

impl Default for DatabaseContext<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// Which chunk descriptions of the header belong to a tier: the index of the tier in the arrays
/// with one entry per database tier (tier - 1), `None` for the highest tier.
const fn tier_index_of(tier: QualityTier) -> Option<usize> {
    tier.database_tier_index()
}

impl<'a> DatabaseContext<'a> {
    /// Constructs a context that is not bound to a database.
    pub fn new() -> Self {
        Self {
            runtime: DatabaseRuntime {
                clip_segment_headers: Box::default(),
                bulk_data: [
                    AtomicPtr::new(core::ptr::null_mut()),
                    AtomicPtr::new(core::ptr::null_mut()),
                ],
                database_address: 0,
            },
            db: None,
            streamers: [None, None],
            loaded_chunks: [Box::default(), Box::default()],
            streaming_chunks: [Box::default(), Box::default()],
            db_hash: 0,
        }
    }

    /// The part that seeking reads.
    #[doc(hidden)]
    pub const fn runtime(&self) -> &DatabaseRuntime {
        &self.runtime
    }

    /// The cached hash of the bound database.
    #[doc(hidden)]
    pub const fn db_hash(&self) -> u32 {
        self.db_hash
    }

    /// `get_compressed_database`: the database bound to this context.
    pub const fn compressed_database(&self) -> Option<CompressedDatabase<'a>> {
        self.db
    }

    /// `is_initialized`: whether the context is bound to a database.
    pub const fn is_initialized(&self) -> bool {
        self.db.is_some()
    }

    /// The setup that both C++ `initialize` overloads share: binds the database and allocates
    /// the runtime data, everything zeroed, with the clip hashes in the runtime clip headers.
    fn bind(&mut self, database: CompressedDatabase<'a>) {
        let num_medium_chunks = database.num_chunks(QualityTier::MediumImportance);
        let num_low_chunks = database.num_chunks(QualityTier::LowestImportance);

        // `calculate_runtime_data_size`, without the bit sets which have their own allocations
        let runtime_headers_size = database.num_clips() * DATABASE_RUNTIME_CLIP_HEADER_SIZE
            + database.num_segments() * DATABASE_RUNTIME_SEGMENT_HEADER_SIZE;
        let mut clip_segment_headers = Vec::with_capacity(runtime_headers_size as usize / 8);
        clip_segment_headers.resize_with(runtime_headers_size as usize / 8, AtomicU64::default);

        self.db = Some(database);
        self.db_hash = database.hash();
        self.loaded_chunks = [new_bitset(num_medium_chunks), new_bitset(num_low_chunks)];
        self.streaming_chunks = [new_bitset(num_medium_chunks), new_bitset(num_low_chunks)];
        self.runtime.database_address = database.as_ptr() as usize;

        // Copy our clip hashes to setup our headers
        for clip_index in 0..database.num_clips() {
            let (clip_hash, clip_header_offset) = database.clip_metadata(clip_index);
            if let Some(clip_header) = clip_segment_headers.get_mut(clip_header_offset as usize / 8)
            {
                *clip_header.get_mut() = u64::from(clip_hash);
            }
        }
        self.runtime.clip_segment_headers = clip_segment_headers.into_boxed_slice();
    }

    /// `initialize(allocator, database)`: initializes the context instance to a particular
    /// compressed database instance whose bulk data is inline. No streaming can be performed and
    /// all the data is present in memory.
    ///
    /// Returns whether initialization was successful.
    #[must_use]
    pub fn initialize(&mut self, database: CompressedDatabase<'a>) -> bool {
        debug_assert!(
            database.is_bulk_data_inline(),
            "Bulk data must be inline when initializing without a streamer"
        );
        if !database.is_bulk_data_inline() {
            return false;
        }
        debug_assert!(!self.is_initialized(), "Cannot initialize database twice");
        if self.is_initialized() {
            return false;
        }

        self.bind(database);
        self.streamers = [None, None];
        for (tier_index, tier) in [QualityTier::MediumImportance, QualityTier::LowestImportance]
            .into_iter()
            .enumerate()
        {
            let bulk_data = database
                .bulk_data(tier)
                .map_or(core::ptr::null(), <[u8]>::as_ptr);
            self.set_bulk_data(tier_index, bulk_data);
        }

        // Bulk data is inline so stream everything in right away
        for (tier_index, tier) in [QualityTier::MediumImportance, QualityTier::LowestImportance]
            .into_iter()
            .enumerate()
        {
            let bulk_data = self.bulk_data(tier_index);
            for chunk_index in 0..database.num_chunks(tier) {
                // SAFETY: the bulk data is inline in the database and holds every chunk.
                unsafe { self.register_chunk(tier_index, bulk_data, chunk_index, true) };
                if let Some(loaded_chunks) = self.loaded_chunks.get(tier_index) {
                    bitset_set_range(loaded_chunks, chunk_index, 1, true);
                }
            }
        }
        true
    }

    /// `initialize(allocator, database, medium_tier_streamer, low_tier_streamer)`: initializes the
    /// context instance to a particular compressed database instance. The streamer instances will
    /// be used to issue IO stream in/out requests. If a tier is stripped, a
    /// [`NullDatabaseStreamer`] can be used.
    ///
    /// Returns whether initialization was successful.
    #[must_use]
    pub fn initialize_with_streamers(
        &mut self,
        database: CompressedDatabase<'a>,
        medium_tier_streamer: &'a dyn DatabaseStreamer,
        low_tier_streamer: &'a dyn DatabaseStreamer,
    ) -> bool {
        debug_assert!(
            medium_tier_streamer.is_initialized(),
            "Medium importance tier streamer must be initialized"
        );
        if !medium_tier_streamer.is_initialized() {
            return false;
        }
        debug_assert!(
            low_tier_streamer.is_initialized(),
            "Low importance tier streamer must be initialized"
        );
        if !low_tier_streamer.is_initialized() {
            return false;
        }
        debug_assert!(!self.is_initialized(), "Cannot initialize database twice");
        if self.is_initialized() {
            return false;
        }

        self.bind(database);
        // Will be set during the first stream in request
        self.set_bulk_data(0, core::ptr::null());
        self.set_bulk_data(1, core::ptr::null());
        self.streamers = [Some(medium_tier_streamer), Some(low_tier_streamer)];
        true
    }

    /// `reset`: resets the context instance. If the context was currently bound to a database
    /// instance, it will no longer be bound to it and it can be initialized again.
    ///
    /// It must not be called while streaming is in progress.
    pub fn reset(&mut self) {
        if !self.is_initialized() {
            return; // Nothing to do
        }
        debug_assert!(
            !self.is_streaming(QualityTier::MediumImportance),
            "Behavior is undefined if context is reset while streaming is in progress"
        );
        debug_assert!(
            !self.is_streaming(QualityTier::LowestImportance),
            "Behavior is undefined if context is reset while streaming is in progress"
        );
        // Just reset the DB pointer, this will mark us as no longer initialized indicating everything is stale
        self.db = None;
        self.runtime.clip_segment_headers = Box::default();
        self.loaded_chunks = [Box::default(), Box::default()];
        self.streaming_chunks = [Box::default(), Box::default()];
    }

    /// `relocated(database)`: if the bound compressed database instance has relocated elsewhere in
    /// memory, this function rebinds the context to it, avoiding the need to re-initialize it
    /// entirely.
    ///
    /// Returns whether rebinding was successful.
    #[must_use]
    pub fn relocated(&mut self, database: CompressedDatabase<'a>) -> bool {
        if !self.is_initialized() {
            return false; // Not initialized, cannot be relocated
        }
        if self.db_hash != database.hash() {
            return false; // Hash is different, this instance did not relocate, it is different
        }

        // The instances are identical and might have relocated, update our metadata
        self.db = Some(database);
        self.runtime.database_address = database.as_ptr() as usize;
        for (tier_index, tier) in [QualityTier::MediumImportance, QualityTier::LowestImportance]
            .into_iter()
            .enumerate()
        {
            let bulk_data = database
                .bulk_data(tier)
                .map_or(core::ptr::null(), <[u8]>::as_ptr);
            self.set_bulk_data(tier_index, bulk_data);
        }
        true
    }

    /// `relocated(database, medium_tier_streamer, low_tier_streamer)`: if the bound compressed
    /// database instance has relocated elsewhere in memory, this function rebinds the context to
    /// it, avoiding the need to re-initialize it entirely. This can also be called if the streamers
    /// relocated, it will cause them to be rebound as well.
    ///
    /// Assumes that the streamers have retained the same bulk data state as well. If it is not the
    /// case, reset and re-initialize the context.
    ///
    /// Returns whether rebinding was successful.
    #[must_use]
    pub fn relocated_with_streamers(
        &mut self,
        database: CompressedDatabase<'a>,
        medium_tier_streamer: &'a dyn DatabaseStreamer,
        low_tier_streamer: &'a dyn DatabaseStreamer,
    ) -> bool {
        if !self.is_initialized() {
            return false; // Not initialized, cannot be relocated
        }
        if self.db_hash != database.hash() {
            return false; // Hash is different, this instance did not relocate, it is different
        }

        // The instances are identical and might have relocated, update our metadata
        self.db = Some(database);
        self.runtime.database_address = database.as_ptr() as usize;
        self.streamers = [Some(medium_tier_streamer), Some(low_tier_streamer)];
        true
    }

    /// `is_bound_to`: whether this context is bound to the database.
    pub fn is_bound_to(&self, database: &CompressedDatabase<'_>) -> bool {
        let Some(db) = self.db else {
            return false;
        };
        if db.as_ptr() != database.as_ptr() {
            return false; // Different pointer, no guarantees
        }
        // Must be bound to it if the hash is the same
        self.db_hash == database.hash()
    }

    /// `contains`: whether the bound database holds the data of the compressed tracks.
    pub fn contains(&self, tracks: &CompressedTracks<'_>) -> bool {
        debug_assert!(self.is_initialized(), "Database isn't initialized");
        let Some(db) = self.db else {
            return false;
        };
        if !tracks.has_database() {
            return false; // Clip not bound to anything
        }

        let clip_header_offset = tracks_clip_header_offset(tracks);
        if clip_header_offset == u32::MAX {
            return false; // Invalid clip header offset
        }

        let mut largest_offset = 0_u32;
        largest_offset =
            largest_offset.wrapping_add(db.num_clips() * DATABASE_RUNTIME_CLIP_HEADER_SIZE);
        largest_offset =
            largest_offset.wrapping_add(db.num_segments() * DATABASE_RUNTIME_SEGMENT_HEADER_SIZE);
        // We can't read past the end of the last entry
        largest_offset = largest_offset.wrapping_sub(DATABASE_RUNTIME_SEGMENT_HEADER_SIZE);
        if clip_header_offset > largest_offset {
            return false; // Invalid clip header offset
        }

        let clip_hash = self
            .runtime
            .clip_segment_headers
            .get(clip_header_offset as usize / 8)
            .map(|header| header.load(Ordering::Relaxed) as u32);
        // Otherwise the clip is not bound to this database instance
        clip_hash == Some(tracks.hash())
    }

    /// `is_streamed_in`: whether every chunk of a tier (medium or lowest) is streamed in.
    pub fn is_streamed_in(&self, tier: QualityTier) -> bool {
        debug_assert!(
            tier != QualityTier::HighestImportance,
            "The database does not contain data for the high importance tier, it lives inside compressed_tracks"
        );
        debug_assert!(self.is_initialized(), "Database isn't initialized");
        let (Some(db), Some(tier_index)) = (self.db, tier_index_of(tier)) else {
            return false;
        };
        let num_loaded_chunks = self
            .loaded_chunks
            .get(tier_index)
            .map_or(0, |loaded_chunks| bitset_count_set_bits(loaded_chunks));
        num_loaded_chunks == db.num_chunks(tier)
    }

    /// `is_streaming`: whether a streaming request is in flight for a tier (medium or lowest).
    pub fn is_streaming(&self, tier: QualityTier) -> bool {
        debug_assert!(
            tier != QualityTier::HighestImportance,
            "The database does not contain data for the high importance tier, it lives inside compressed_tracks"
        );
        debug_assert!(self.is_initialized(), "Database isn't initialized");
        let (Some(_), Some(tier_index)) = (self.db, tier_index_of(tier)) else {
            return false;
        };
        self.streaming_chunks
            .get(tier_index)
            .is_some_and(|streaming_chunks| bitset_count_set_bits(streaming_chunks) != 0)
    }

    /// `stream_in`: issues a stream in request of up to `num_chunks_to_stream` chunks (`u32::MAX`
    /// for every chunk) of a tier (medium or lowest) and returns the current status.
    ///
    /// Every chunk can be streamed in at once or they can be streamed progressively by providing a
    /// number of chunks.
    pub fn stream_in(
        &self,
        tier: QualityTier,
        num_chunks_to_stream: u32,
    ) -> DatabaseStreamRequestResult {
        self.stream(StreamingAction::StreamIn, tier, num_chunks_to_stream)
    }

    /// `stream_out`: issues a stream out request of up to `num_chunks_to_stream` chunks
    /// (`u32::MAX` for every chunk) of a tier (medium or lowest) and returns the current status.
    ///
    /// Every chunk can be streamed out at once or they can be streamed progressively by providing a
    /// number of chunks. Streaming out cannot happen while decompression is in progress.
    pub fn stream_out(
        &self,
        tier: QualityTier,
        num_chunks_to_stream: u32,
    ) -> DatabaseStreamRequestResult {
        self.stream(StreamingAction::StreamOut, tier, num_chunks_to_stream)
    }

    /// The shared implementation of `stream_in` and `stream_out`.
    fn stream(
        &self,
        action: StreamingAction,
        tier: QualityTier,
        num_chunks_to_stream: u32,
    ) -> DatabaseStreamRequestResult {
        debug_assert!(self.is_initialized(), "Database isn't initialized");
        let Some(db) = self.db else {
            return DatabaseStreamRequestResult::ContextNotInitialized;
        };
        debug_assert!(
            tier != QualityTier::HighestImportance,
            "The database does not contain data for the high importance tier, it lives inside compressed_tracks"
        );
        let Some(tier_index) = tier_index_of(tier) else {
            return DatabaseStreamRequestResult::InvalidDatabaseTier;
        };

        if self.is_streaming(tier) {
            return DatabaseStreamRequestResult::StreamingInProgress; // Can't stream while we are streaming
        }

        let num_chunks = db.num_chunks(tier);
        let max_chunk_size = db.max_chunk_size();

        // Clamp the total number of chunks we can stream
        let num_chunks_to_stream = num_chunks_to_stream.min(num_chunks);

        let (Some(loaded_chunks), Some(streaming_chunks)) = (
            self.loaded_chunks.get(tier_index),
            self.streaming_chunks.get(tier_index),
        ) else {
            return DatabaseStreamRequestResult::ContextNotInitialized;
        };

        // Look for chunks that aren't loaded (stream in) or unloaded (stream out) yet and aren't streaming yet
        let mut first_chunk_index = u32::MAX;
        for (entry_index, entry) in loaded_chunks.iter().enumerate() {
            let maybe_loaded = entry.load(Ordering::Relaxed);
            if action == StreamingAction::StreamIn {
                let num_pending_chunks = count_trailing_zeros(maybe_loaded);
                if num_pending_chunks != 0 {
                    first_chunk_index = (entry_index as u32 * 32) + (32 - num_pending_chunks);
                    break;
                }
            } else {
                let num_pending_chunks = count_leading_zeros(maybe_loaded);
                if num_pending_chunks != 32 {
                    first_chunk_index = (entry_index as u32 * 32) + num_pending_chunks;
                    break;
                }
            }
        }

        if first_chunk_index == u32::MAX {
            return DatabaseStreamRequestResult::Done; // Everything is streamed in/out or streaming, nothing to do
        }

        // Calculate and clamp our last chunk index (and handle wrapping for safety)
        let last_chunk_index64 =
            (u64::from(first_chunk_index) + u64::from(num_chunks_to_stream)).wrapping_sub(1);
        let last_chunk_index = if last_chunk_index64 >= u64::from(num_chunks) {
            num_chunks.wrapping_sub(1)
        } else {
            last_chunk_index64 as u32
        };

        // Calculate our stream size and account for the fact that the last chunk doesn't have the same size
        let num_streaming_chunks = last_chunk_index
            .wrapping_sub(first_chunk_index)
            .wrapping_add(1);
        if num_streaming_chunks == 0 {
            return DatabaseStreamRequestResult::Done; // Nothing more to stream
        }

        let Some(streamer) = self.streamers.get(tier_index).copied().flatten() else {
            // The C++ code requires a streamer to stream: the context was initialized without one
            return DatabaseStreamRequestResult::NoFreeStreamingRequests;
        };
        let request_id = streamer.requests().build_request(
            action,
            tier,
            first_chunk_index,
            num_streaming_chunks,
        );
        if !request_id.is_valid() {
            return DatabaseStreamRequestResult::NoFreeStreamingRequests;
        }

        // Find the stream start offset from our first chunk's offset
        let (_, stream_start_offset) = db.chunk_description(tier_index, first_chunk_index);
        let (last_chunk_size, _) = db.chunk_description(tier_index, last_chunk_index);
        let stream_size = (num_streaming_chunks - 1) * max_chunk_size + last_chunk_size;

        // Mark chunks as in-streaming
        bitset_set_range(
            streaming_chunks,
            first_chunk_index,
            num_streaming_chunks,
            true,
        );

        if action == StreamingAction::StreamIn {
            // We can allocate our bulk data if we haven't already
            let can_allocate_bulk_data = self.bulk_data(tier_index).is_null();

            // Fire the stream in request and let the streamer handle it (sync/async)
            streamer.stream_in(
                self,
                stream_start_offset,
                stream_size,
                can_allocate_bulk_data,
                tier,
                request_id,
            );
        } else {
            let bulk_data = self.bulk_data(tier_index);
            debug_assert!(
                !bulk_data.is_null(),
                "Bulk data should be allocated when we stream out"
            );

            // We can deallocate our bulk data if we are streaming out the last chunks
            let num_loaded_chunks = bitset_count_set_bits(loaded_chunks);
            let can_deallocate_bulk_data = num_streaming_chunks == num_loaded_chunks;
            if can_deallocate_bulk_data {
                self.set_bulk_data(tier_index, core::ptr::null());
            }

            // Unregister our chunks
            for chunk_index in first_chunk_index..first_chunk_index + num_streaming_chunks {
                // SAFETY: the chunks were streamed in, the bulk data holds them.
                unsafe { self.register_chunk(tier_index, bulk_data, chunk_index, false) };
            }

            // Fire the stream out request and let the streamer handle it (sync/async)
            streamer.stream_out(
                self,
                stream_start_offset,
                stream_size,
                can_deallocate_bulk_data,
                tier,
                request_id,
            );
        }

        DatabaseStreamRequestResult::Dispatched
    }

    /// `database_streamer::complete`: the streamer has completed this streaming request
    /// successfully. The bulk data must be allocated and ready to use.
    ///
    /// The streamer is an argument, C++ binds the context to its streamers instead.
    pub fn complete(&self, streamer: &dyn DatabaseStreamer, request_id: StreamingRequestId) {
        if let Some(request) = streamer.requests().take(request_id) {
            self.execute_request(true, &request);
        }
    }

    /// `database_streamer::cancel`: the streamer will not complete this streaming request.
    ///
    /// A stream out request CANNOT be canceled!
    pub fn cancel(&self, streamer: &dyn DatabaseStreamer, request_id: StreamingRequestId) {
        if let Some(request) = streamer.requests().take(request_id) {
            self.execute_request(false, &request);
        }
    }

    /// `execute_request`: updates our bookkeeping once the streamer is done with a request. When a
    /// stream in request is canceled, its chunks are only marked as no longer streaming.
    fn execute_request(&self, success: bool, request: &StreamingRequest) {
        let tier = request.tier;
        let first_chunk_index = request.first_chunk_index;
        let num_streaming_chunks = request.num_streaming_chunks;
        let Some(tier_index) = tier_index_of(tier) else {
            return;
        };
        let (Some(loaded_chunks), Some(streaming_chunks)) = (
            self.loaded_chunks.get(tier_index),
            self.streaming_chunks.get(tier_index),
        ) else {
            return;
        };

        if request.action == StreamingAction::StreamIn {
            // Streaming in
            if success {
                let mut bulk_data = self.bulk_data(tier_index);
                if bulk_data.is_null() {
                    // This is the first stream in request, our bulk data should be allocated now, query and cache it
                    bulk_data = self
                        .streamers
                        .get(tier_index)
                        .copied()
                        .flatten()
                        .map_or(core::ptr::null(), |streamer| streamer.bulk_data(tier));
                    debug_assert!(
                        !bulk_data.is_null(),
                        "Bulk data should be allocated when we stream in"
                    );
                    self.set_bulk_data(tier_index, bulk_data);
                }

                // Register our new chunks
                for chunk_index in first_chunk_index..first_chunk_index + num_streaming_chunks {
                    // SAFETY: the streamer completed the request, the bulk data holds the chunks.
                    unsafe { self.register_chunk(tier_index, bulk_data, chunk_index, true) };
                }

                // Mark chunks as done streaming
                bitset_set_range(loaded_chunks, first_chunk_index, num_streaming_chunks, true);
            }
        } else {
            // Streaming out
            debug_assert!(success, "Cannot cancel/abort stream out request");

            // Mark chunks as done streaming out
            bitset_set_range(
                loaded_chunks,
                first_chunk_index,
                num_streaming_chunks,
                false,
            );
        }

        // Mark chunks as no longer streaming
        bitset_set_range(
            streaming_chunks,
            first_chunk_index,
            num_streaming_chunks,
            false,
        );
    }

    fn bulk_data(&self, tier_index: usize) -> *const u8 {
        self.runtime
            .bulk_data
            .get(tier_index)
            .map_or(core::ptr::null(), |bulk_data| {
                bulk_data.load(Ordering::Relaxed).cast_const()
            })
    }

    fn set_bulk_data(&self, tier_index: usize, bulk_data: *const u8) {
        if let Some(slot) = self.runtime.bulk_data.get(tier_index) {
            slot.store(bulk_data.cast_mut(), Ordering::Relaxed);
        }
    }

    /// Registers (stream in) or unregisters (stream out) the segments of a chunk in the runtime
    /// segment headers. The offset and the indices of the samples of a segment are updated in lock
    /// step with a single 64 bit store.
    ///
    /// # Safety
    /// `bulk_data` must hold the chunk.
    unsafe fn register_chunk(
        &self,
        tier_index: usize,
        bulk_data: *const u8,
        chunk_index: u32,
        is_streaming_in: bool,
    ) {
        let Some(db) = self.db else {
            return;
        };
        let (_, chunk_offset) = db.chunk_description(tier_index, chunk_index);
        let chunk_header = chunk_offset as usize;

        // SAFETY: the caller guarantees that the bulk data holds the chunk, its header and its
        // segment headers.
        unsafe {
            debug_assert!(
                read_bulk_u32(bulk_data, chunk_header) == chunk_index,
                "Unexpected chunk index"
            );
            let num_segments = read_bulk_u32(bulk_data, chunk_header + 8);
            for segment_index in 0..num_segments as usize {
                let chunk_segment_header = chunk_header
                    + DATABASE_CHUNK_HEADER_SIZE as usize
                    + segment_index * DATABASE_CHUNK_SEGMENT_HEADER_SIZE as usize;
                let read = |field: usize| read_bulk_u32(bulk_data, chunk_segment_header + field);

                debug_assert!(
                    self.runtime
                        .clip_segment_headers
                        .get(read(chunk_segment_header::CLIP_HEADER_OFFSET) as usize / 8)
                        .map(|header| header.load(Ordering::Relaxed) as u32)
                        == Some(read(chunk_segment_header::CLIP_HASH)),
                    "Unexpected clip hash"
                );

                let tier_metadata = (u64::from(read(chunk_segment_header::SAMPLES_OFFSET)) << 32)
                    | u64::from(read(chunk_segment_header::SAMPLE_INDICES));
                let segment_header = read(chunk_segment_header::SEGMENT_HEADER_OFFSET) as usize / 8;
                let Some(slot) = self
                    .runtime
                    .clip_segment_headers
                    .get(segment_header + tier_index)
                else {
                    continue;
                };
                if is_streaming_in {
                    debug_assert!(
                        slot.load(Ordering::Relaxed) == 0,
                        "Tier metadata should not be initialized"
                    );
                    slot.store(tier_metadata, Ordering::Relaxed);
                } else {
                    debug_assert!(
                        slot.load(Ordering::Relaxed) == tier_metadata,
                        "Database tier metadata should have been initialized"
                    );
                    slot.store(0, Ordering::Relaxed);
                }
            }
        }
    }
}

/// `tracks_database_header::clip_header_offset` of compressed tracks bound to a database.
#[doc(hidden)]
pub fn tracks_clip_header_offset(tracks: &CompressedTracks<'_>) -> u32 {
    let database_header_offset = tracks.transform_header_u32(8);
    if database_header_offset == u32::MAX {
        return u32::MAX;
    }
    let bytes = tracks.as_bytes();
    let offset = SUB_HEADER_OFFSET + database_header_offset as usize;
    bytes
        .get(offset..offset + 4)
        .and_then(|raw| <[u8; 4]>::try_from(raw).ok())
        .map_or(u32::MAX, u32::from_le_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(bitset: &[AtomicU32]) -> Vec<u32> {
        bitset
            .iter()
            .map(|entry| entry.load(Ordering::Relaxed))
            .collect()
    }

    /// Port of "bitset" (`tests/sources/core/test_bitset.cpp`) for the bitset functions of Rust:
    /// the size, `bitset_set_range` (and `bitset_set` as a range of one bit) and
    /// `bitset_count_set_bits`. Rust has no `get_num_bits`, `bitset_reset`, `bitset_test` or
    /// `bitset_and_not`.
    #[test]
    fn bitset() {
        let sizes = [(0, 0), (1, 1), (31, 1), (32, 1), (33, 2), (64, 2), (65, 3)];
        for (num_bits, size) in sizes {
            assert_eq!(bitset_size(num_bits), size, "{num_bits} bits");
            assert_eq!(new_bitset(num_bits).len(), size, "{num_bits} bits");
        }

        // The C++ test pads the bitset with one entry: the functions must not write it
        let bitset = new_bitset(64 + 32);
        let desc_bitset = &bitset[..bitset_size(64)];

        bitset_set_range(desc_bitset, 0, 1, false);
        assert_eq!(words(&bitset), [0, 0, 0], "set 0 to false");

        bitset_set_range(desc_bitset, 0, 1, true);
        assert_eq!(words(&bitset), [0x8000_0000, 0, 0], "set 0");

        bitset_set_range(desc_bitset, 31, 1, true);
        assert_eq!(words(&bitset), [0x8000_0001, 0, 0], "set 31");

        bitset_set_range(desc_bitset, 31, 1, false);
        assert_eq!(words(&bitset), [0x8000_0000, 0, 0], "clear 31");

        bitset_set_range(desc_bitset, 32, 1, true);
        assert_eq!(words(&bitset), [0x8000_0000, 0x8000_0000, 0], "set 32");

        bitset_set_range(desc_bitset, 8, 4, true);
        assert_eq!(
            words(&bitset),
            [0x80F0_0000, 0x8000_0000, 0],
            "set range [8, 12)"
        );

        bitset_set_range(desc_bitset, 10, 2, false);
        assert_eq!(
            words(&bitset),
            [0x80C0_0000, 0x8000_0000, 0],
            "clear range [10, 12)"
        );

        bitset[2].store(0xFFFF_FFFF, Ordering::Relaxed);
        assert_eq!(bitset_count_set_bits(desc_bitset), 4, "count");
    }
}
