// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `acl/decompression/database/database_streamer.h`, its implementation
//! `impl/database_streamer.impl.h`, `null_database_streamer.h` and
//! `impl/debug_database_streamer.h`.
//!
//! The Animation Compression Library is MIT licensed:
//! Copyright (c) 2020 Nicholas Frechette & Animation Compression Library contributors.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use super::DatabaseContext;
use acl_core::types::{NUM_DATABASE_TIERS, QualityTier};

/// `streaming_action`: enum representing a streaming action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamingAction {
    /// Load the chunks of a tier into memory
    StreamIn,
    /// Release the chunks of a tier from memory
    StreamOut,
}

/// `streaming_request`: a streaming request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamingRequest {
    /// The action to do
    pub action: StreamingAction,
    /// The tier to stream. The highest tier marks the request as invalid since we never stream
    /// the highest tier
    pub tier: QualityTier,
    /// The index of the first chunk to stream
    pub first_chunk_index: u32,
    /// The number of chunks to stream
    pub num_streaming_chunks: u32,
    /// A value that changes each time the streamer reuses this request, to detect a stale request
    /// ID
    pub generation_id: u32,
}

impl StreamingRequest {
    /// Returns true if the request is in use.
    pub fn is_valid(&self) -> bool {
        self.tier != QualityTier::HighestImportance
    }
}

/// `streaming_request_id`: the internal value is an implementation detail.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StreamingRequestId {
    /// Opaque value
    pub value: u64,
}

impl StreamingRequestId {
    /// `k_invalid_streamer_request_id`: an invalid streaming request ID.
    pub const INVALID: Self = Self { value: !0 };

    /// Returns true if the ID is not the invalid ID.
    pub const fn is_valid(self) -> bool {
        self.value != !0
    }

    /// `make_request_id`: the generation ID in the high 32 bits, the request index in the low 32.
    const fn new(request_index: u32, generation_id: u32) -> Self {
        Self {
            value: ((generation_id as u64) << 32) | request_index as u64,
        }
    }

    /// `get_request_index`
    const fn request_index(self) -> u32 {
        self.value as u32
    }

    /// `get_generation_id`
    const fn generation_id(self) -> u32 {
        (self.value >> 32) as u32
    }
}

/// One `streaming_request` in a [`StreamingRequests`] pool. The fields are atomics so a streamer
/// can be shared with the threads that decompress.
#[derive(Debug, Default)]
struct RequestSlot {
    /// `tier << 1 | action`, `quality_tier::highest_importance` (0) when not in use
    tier_action: AtomicU32,
    first_chunk_index: AtomicU32,
    num_streaming_chunks: AtomicU32,
    generation_id: AtomicU32,
}

const fn tier_from_u32(value: u32) -> QualityTier {
    match value {
        1 => QualityTier::MediumImportance,
        2 => QualityTier::LowestImportance,
        _ => QualityTier::HighestImportance,
    }
}

impl RequestSlot {
    fn load(&self) -> StreamingRequest {
        let tier_action = self.tier_action.load(Ordering::Relaxed);
        StreamingRequest {
            action: if tier_action & 1 != 0 {
                StreamingAction::StreamOut
            } else {
                StreamingAction::StreamIn
            },
            tier: tier_from_u32(tier_action >> 1),
            first_chunk_index: self.first_chunk_index.load(Ordering::Relaxed),
            num_streaming_chunks: self.num_streaming_chunks.load(Ordering::Relaxed),
            generation_id: self.generation_id.load(Ordering::Relaxed),
        }
    }

    /// `streaming_request::reset`: marks the request as not in use.
    fn reset(&self) {
        self.tier_action.store(0, Ordering::Relaxed);
    }
}

/// The streaming requests that a streamer uses and recycles: the private data of the C++
/// `database_streamer` base class (`m_requests`, `m_generation_id`, `m_next_request_index`).
pub struct StreamingRequests {
    requests: Vec<RequestSlot>,
    /// The generation ID of the next request
    generation_id: AtomicU32,
    /// The request to use next: requests are recycled in order
    next_request_index: AtomicU32,
}

impl fmt::Debug for StreamingRequests {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamingRequests")
            .field("num_requests", &self.requests.len())
            .finish_non_exhaustive()
    }
}

impl StreamingRequests {
    /// The `database_streamer` constructor: a pool of `num_requests` requests (at least one). They
    /// will be used and recycled internally when we stream in/out.
    pub fn new(num_requests: u32) -> Self {
        debug_assert!(num_requests != 0, "Must have at least one request");
        let mut requests = Vec::with_capacity(num_requests as usize);
        requests.resize_with(num_requests.max(1) as usize, RequestSlot::default);
        Self {
            requests,
            generation_id: AtomicU32::new(0),
            next_request_index: AtomicU32::new(0),
        }
    }

    /// The number of requests of the pool.
    pub const fn len(&self) -> usize {
        self.requests.len()
    }

    /// Whether the pool has no requests, never the case.
    pub const fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    /// A request of the pool.
    pub fn request(&self, request_index: u32) -> Option<StreamingRequest> {
        self.requests
            .get(request_index as usize)
            .map(RequestSlot::load)
    }

    /// `build_request`: finds and builds a new streaming request if we have one to spare,
    /// otherwise the request ID is invalid.
    #[doc(hidden)]
    pub fn build_request(
        &self,
        action: StreamingAction,
        tier: QualityTier,
        first_chunk_index: u32,
        num_streaming_chunks: u32,
    ) -> StreamingRequestId {
        let request_index = self.next_request_index.load(Ordering::Relaxed);
        let Some(request) = self.requests.get(request_index as usize) else {
            return StreamingRequestId::INVALID;
        };
        let is_free = !request.load().is_valid();
        debug_assert!(is_free, "Ran out of free requests");
        if !is_free {
            return StreamingRequestId::INVALID;
        }

        // This request entry is valid, we'll use it
        self.next_request_index.store(
            (request_index + 1) % self.requests.len() as u32,
            Ordering::Relaxed,
        );

        // Get our generation id
        let generation_id = self.generation_id.fetch_add(1, Ordering::Relaxed);

        let action_bit = u32::from(action == StreamingAction::StreamOut);
        request
            .first_chunk_index
            .store(first_chunk_index, Ordering::Relaxed);
        request
            .num_streaming_chunks
            .store(num_streaming_chunks, Ordering::Relaxed);
        request
            .generation_id
            .store(generation_id, Ordering::Relaxed);
        request
            .tier_action
            .store(((tier as u32) << 1) | action_bit, Ordering::Relaxed);

        StreamingRequestId::new(request_index, generation_id)
    }

    /// The checks of `complete` and `cancel`: the request when the ID names a request in use,
    /// which is then marked as invalid.
    #[doc(hidden)]
    pub fn take(&self, request_id: StreamingRequestId) -> Option<StreamingRequest> {
        let request_index = request_id.request_index();
        let slot = self.requests.get(request_index as usize);
        debug_assert!(slot.is_some(), "Invalid request index");
        let slot = slot?;
        let request = slot.load();
        debug_assert!(request.is_valid(), "Request is invalid");
        if !request.is_valid() {
            return None;
        }
        let is_same_generation = request.generation_id == request_id.generation_id();
        debug_assert!(is_same_generation, "Unexpected request generation id");
        if !is_same_generation {
            return None;
        }
        // Mark our request as invalid
        slot.reset();
        Some(request)
    }
}

/// `database_streamer`: streamer implementations are responsible for allocating/freeing the bulk
/// data as well as streaming the data in/out.
///
/// Streaming in is safe from any thread but streaming out cannot happen while decompression is
/// in progress otherwise the behavior is undefined. A single streamer instance can be shared
/// between all quality tiers of a database. Streamers cannot be shared by multiple databases.
///
/// Once a streaming request has been fulfilled (sync or async), call
/// [`DatabaseContext::complete`] or [`DatabaseContext::cancel`] with the request ID. A stream
/// out request cannot be canceled.
pub trait DatabaseStreamer: Sync {
    /// The requests to use and recycle. A proper implementation should consider how many
    /// requests it needs.
    fn requests(&self) -> &StreamingRequests;

    /// Returns true if the streamer is initialized.
    fn is_initialized(&self) -> bool;

    /// Returns a valid pointer to the bulk data used to decompress from for the specified
    /// quality tier. The pointer is not used until after the first successful stream in request
    /// is completed: it is safe to allocate the bulk data when the first stream in request
    /// happens.
    fn bulk_data(&self, tier: QualityTier) -> *const u8;

    /// Called when we request some data to be streamed in. Only one stream in/out request can be
    /// in flight at a time per quality tier. Streaming in animation data can be done while
    /// animations are decompressing (async).
    ///
    /// The offset into the bulk data and the size in bytes to stream in are provided as arguments.
    /// On the first stream in request, the bulk data can be allocated but its pointer cannot
    /// change with subsequent stream in requests until everything has been streamed out.
    ///
    /// Once the streaming request has been fulfilled (sync or async), call
    /// [`DatabaseContext::complete`] or [`DatabaseContext::cancel`] with the provided request ID.
    fn stream_in(
        &self,
        context: &DatabaseContext<'_>,
        offset: u32,
        size: u32,
        can_allocate_bulk_data: bool,
        tier: QualityTier,
        request_id: StreamingRequestId,
    );

    /// Called when we request some data to be streamed out. Only one stream in/out request can
    /// be in flight at a time per quality tier. Streaming out animation data cannot be done
    /// while animations are decompressing. Doing so will result in undefined behavior as the data
    /// could be in use while we stream it out.
    ///
    /// The offset into the bulk data and the size in bytes to stream out are provided as arguments.
    /// On the last stream out request, the bulk data can be deallocated. It will be allocated
    /// again if the data streams back in.
    ///
    /// Once the streaming request has been fulfilled (sync or async), call
    /// [`DatabaseContext::complete`] with the provided request ID. A stream out request CANNOT be
    /// canceled!
    fn stream_out(
        &self,
        context: &DatabaseContext<'_>,
        offset: u32,
        size: u32,
        can_deallocate_bulk_data: bool,
        tier: QualityTier,
        request_id: StreamingRequestId,
    );
}

/// `null_database_streamer`: uses the provided bulk data buffer and performs no operations on
/// it as everything is already streamed in.
///
/// This streamer is the default in-memory streaming implementation. It cannot be shared between
/// multiple tiers.
pub struct NullDatabaseStreamer<'a> {
    bulk_data: &'a [u8],
    /// Everything is synchronous, we only need one request
    requests: StreamingRequests,
}

impl fmt::Debug for NullDatabaseStreamer<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NullDatabaseStreamer")
            .field("bulk_data_size", &self.bulk_data.len())
            .finish_non_exhaustive()
    }
}

impl<'a> NullDatabaseStreamer<'a> {
    /// Constructs a streamer for the given bulk data, already in memory.
    pub fn new(bulk_data: &'a [u8]) -> Self {
        Self {
            bulk_data,
            requests: StreamingRequests::new(1),
        }
    }
}

/// The checks of the C++ streamers on a streaming range.
fn debug_check_range(offset: u32, size: u32, bulk_data_size: u32) {
    debug_assert!(
        offset < bulk_data_size,
        "Steam offset is outside of the bulk data range"
    );
    debug_assert!(
        size <= bulk_data_size,
        "Stream size is larger than the bulk data size"
    );
    debug_assert!(
        u64::from(offset) + u64::from(size) <= u64::from(bulk_data_size),
        "Streaming request is outside of the bulk data range"
    );
}

impl DatabaseStreamer for NullDatabaseStreamer<'_> {
    fn requests(&self) -> &StreamingRequests {
        &self.requests
    }

    fn is_initialized(&self) -> bool {
        true
    }

    fn bulk_data(&self, tier: QualityTier) -> *const u8 {
        debug_assert!(
            tier != QualityTier::HighestImportance,
            "Cannot stream the highest importance tier"
        );
        self.bulk_data.as_ptr()
    }

    fn stream_in(
        &self,
        context: &DatabaseContext<'_>,
        offset: u32,
        size: u32,
        _can_allocate_bulk_data: bool,
        _tier: QualityTier,
        request_id: StreamingRequestId,
    ) {
        debug_check_range(offset, size, self.bulk_data.len() as u32);
        context.complete(self, request_id);
    }

    fn stream_out(
        &self,
        context: &DatabaseContext<'_>,
        offset: u32,
        size: u32,
        _can_deallocate_bulk_data: bool,
        _tier: QualityTier,
        request_id: StreamingRequestId,
    ) {
        debug_check_range(offset, size, self.bulk_data.len() as u32);
        context.complete(self, request_id);
    }
}

/// `debug_database_streamer`: duplicates the bulk data in memory and copies it to stream it in.
/// Streamed out data is explicitly set to `0xCD`. It cannot be shared between tiers.
pub struct DebugDatabaseStreamer<'a> {
    src_bulk_data: &'a [u8],
    /// The streamed bulk data, a leaked `Box<[u8]>` of the size of the source, or null
    streamed_bulk_data: AtomicPtr<u8>,
    /// One per database tier
    requests: StreamingRequests,
}

impl fmt::Debug for DebugDatabaseStreamer<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DebugDatabaseStreamer")
            .field("bulk_data_size", &self.src_bulk_data.len())
            .field(
                "is_allocated",
                &!self.streamed_bulk_data.load(Ordering::Relaxed).is_null(),
            )
            .finish_non_exhaustive()
    }
}

impl<'a> DebugDatabaseStreamer<'a> {
    /// Constructs a streamer that streams from a copy of the given bulk data.
    pub fn new(bulk_data: &'a [u8]) -> Self {
        Self {
            src_bulk_data: bulk_data,
            streamed_bulk_data: AtomicPtr::new(core::ptr::null_mut()),
            requests: StreamingRequests::new(NUM_DATABASE_TIERS as u32),
        }
    }

    const fn bulk_data_size(&self) -> usize {
        self.src_bulk_data.len()
    }

    /// Frees the streamed bulk data, if allocated.
    fn deallocate(&self) {
        let ptr = self
            .streamed_bulk_data
            .swap(core::ptr::null_mut(), Ordering::Relaxed);
        if !ptr.is_null() {
            let slice = core::ptr::slice_from_raw_parts_mut(ptr, self.bulk_data_size());
            // SAFETY: the pointer comes from `Box::into_raw` of a slice of this size, in
            // `stream_in`, and the swap above makes sure it is freed once.
            drop(unsafe { Box::from_raw(slice) });
        }
    }
}

impl Drop for DebugDatabaseStreamer<'_> {
    fn drop(&mut self) {
        self.deallocate();
    }
}

impl DatabaseStreamer for DebugDatabaseStreamer<'_> {
    fn requests(&self) -> &StreamingRequests {
        &self.requests
    }

    fn is_initialized(&self) -> bool {
        true
    }

    fn bulk_data(&self, tier: QualityTier) -> *const u8 {
        debug_assert!(
            tier != QualityTier::HighestImportance,
            "Cannot stream the highest importance tier"
        );
        self.streamed_bulk_data.load(Ordering::Relaxed)
    }

    fn stream_in(
        &self,
        context: &DatabaseContext<'_>,
        offset: u32,
        size: u32,
        can_allocate_bulk_data: bool,
        _tier: QualityTier,
        request_id: StreamingRequestId,
    ) {
        debug_check_range(offset, size, self.bulk_data_size() as u32);

        if can_allocate_bulk_data {
            debug_assert!(
                self.streamed_bulk_data.load(Ordering::Relaxed).is_null(),
                "Bulk data already allocated"
            );
            // The data that is not streamed in yet is set to `0xCD`, as streamed out data is
            let buffer: Box<[u8]> = vec![0xCD_u8; self.bulk_data_size()].into_boxed_slice();
            let ptr = Box::into_raw(buffer).cast::<u8>();
            self.streamed_bulk_data.store(ptr, Ordering::Relaxed);
        }

        let dst = self.streamed_bulk_data.load(Ordering::Relaxed);
        if let Some(src) = self
            .src_bulk_data
            .get(offset as usize..offset as usize + size as usize)
            && !dst.is_null()
        {
            // SAFETY: the streamed buffer has the size of the source, and the range is within the
            // source. Decompression only reads the chunks that are streamed in: the chunks
            // written here are not read until this request completes.
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr(), dst.add(offset as usize), src.len());
            }
        }

        context.complete(self, request_id);
    }

    fn stream_out(
        &self,
        context: &DatabaseContext<'_>,
        offset: u32,
        size: u32,
        can_deallocate_bulk_data: bool,
        _tier: QualityTier,
        request_id: StreamingRequestId,
    ) {
        debug_check_range(offset, size, self.bulk_data_size() as u32);

        let dst = self.streamed_bulk_data.load(Ordering::Relaxed);
        let end = offset as usize + size as usize;
        if !dst.is_null() && end <= self.bulk_data_size() {
            // SAFETY: the streamed buffer has the size of the source and the range is within it.
            // Streaming out cannot happen while decompressing, as in C++.
            unsafe {
                core::ptr::write_bytes(dst.add(offset as usize), 0xCD, size as usize);
            }
        }

        if can_deallocate_bulk_data {
            debug_assert!(!dst.is_null(), "Bulk data already deallocated");
            self.deallocate();
        }

        context.complete(self, request_id);
    }
}
