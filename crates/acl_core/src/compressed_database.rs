// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `acl/core/compressed_database.h`, `acl/core/impl/compressed_database.impl.h` and the
//! database headers in `acl/core/impl/compressed_headers.h`.
//!
//! A [`CompressedDatabase`] is a view over a 16 byte aligned buffer that holds the same bytes as
//! the C++ `compressed_database`: the keyframes of the medium and lowest quality tiers of one or
//! more compressed track lists, split into chunks that can be streamed in and out.
//!
//! The buffer has the following layout:
//! `[ raw_buffer_header, database_header, database_chunk_description+ (medium),
//! database_chunk_description+ (low), database_clip_metadata+, bulk data (medium),
//! bulk data (low) ]`
//!
//! The raw buffer header is not included in the hash, everything that follows it is. The bulk data
//! is optional: it is omitted when it is not inline, and lives in buffers of its own.
//!
//! The bulk data of a tier is a list of chunks. Chunk data has the following layout:
//! `[ database_chunk_header, database_chunk_segment_header+, sample data ... ]`
//!
//! Each chunk starts with a header for itself and one header per segment it contains. Segments
//! might belong to different clips within the same chunk. The actual sample data follows
//! afterwards.
//!
//! Runtime metadata, which `acl_decompression` allocates and updates when it streams, has the
//! following layout:
//! `[ database_runtime_clip_header, database_runtime_segment_header+, database_runtime_clip_header,
//! database_runtime_segment_header+, ... ]`
//!
//! Each clip header is followed by a list of segment headers, one for each segment contained in the
//! clip. The pattern repeats for every clip contained in the database.

use core::fmt;

use super::compressed_tracks::{CompressedTracks, RAW_BUFFER_HEADER_SIZE, hash32};
use super::types::{BufferTag, CompressedTracksVersion, QualityTier};

/// Alignment that the C++ library requires for a `compressed_database` buffer.
pub const COMPRESSED_DATABASE_ALIGNMENT: usize = 16;

/// `k_database_bulk_data_alignment`: the alignment in bytes of the bulk data of a compressed
/// database, `alignof(database_chunk_header)`.
pub const DATABASE_BULK_DATA_ALIGNMENT: u32 = 4;

/// `sizeof(database_header)`: the header for `compressed_database`, see [`database_header`]. The
/// chunk descriptions follow in memory.
#[doc(hidden)]
pub const DATABASE_HEADER_SIZE: u32 = 56;
/// `sizeof(database_chunk_description)`: the size in bytes of a chunk and its offset, relative to
/// the start of the bulk data.
#[doc(hidden)]
pub const DATABASE_CHUNK_DESCRIPTION_SIZE: u32 = 8;
/// `sizeof(database_clip_metadata)`: the hash of the compressed clip stored in this entry and the
/// offset of the runtime clip header to update when we stream in/out.
#[doc(hidden)]
pub const DATABASE_CLIP_METADATA_SIZE: u32 = 8;
/// `sizeof(database_chunk_header)`: the header for compressed database bulk data chunks.
///
/// It contains the chunk index, the chunk size in bytes, and the number of segments stored in this
/// chunk. Chunk segment headers and sample data follow in memory.
#[doc(hidden)]
pub const DATABASE_CHUNK_HEADER_SIZE: u32 = 12;
/// `sizeof(database_chunk_segment_header)`: the header of a segment within a chunk, see
/// [`chunk_segment_header`].
#[doc(hidden)]
pub const DATABASE_CHUNK_SEGMENT_HEADER_SIZE: u32 = 20;
/// `sizeof(database_runtime_clip_header)`: the header for runtime database clips, the hash of the
/// compressed clip stored in this entry and 4 bytes of padding.
///
/// The padding gives it an 8 byte alignment to match `database_runtime_segment_header`. Segment
/// headers follow in memory.
#[doc(hidden)]
pub const DATABASE_RUNTIME_CLIP_HEADER_SIZE: u32 = 8;
/// `sizeof(database_runtime_segment_header)`: the header for runtime database segments, one 64 bit
/// value per database tier.
///
/// Each segment can be split into at most 3 tiers with tier 0 being in the compressed clip itself.
/// As such, each segment can be split into at most 2 tiers within the database, each with its own
/// chunk.
#[doc(hidden)]
pub const DATABASE_RUNTIME_SEGMENT_HEADER_SIZE: u32 = 16;
/// `sizeof(tracks_database_header)`: the header for database related metadata in
/// `compressed_tracks`, the offset of the runtime clip header to update when we stream in/out.
#[doc(hidden)]
pub const TRACKS_DATABASE_HEADER_SIZE: u32 = 4;

/// Byte offsets of the `database_header` fields from the start of the header (which follows the
/// raw buffer header).
///
/// The fields with one value per tier are arrays so we can index them with (tier - 1): index 0 is
/// the medium importance tier, index 1 is the low importance tier.
#[doc(hidden)]
pub mod database_header {
    /// Serialization tag used to distinguish raw buffer types
    pub const TAG: usize = 0;
    /// Serialization version used to compress the database (16 bits)
    pub const VERSION: usize = 4;
    /// Misc packed data (16 bits), listed from LSB:
    /// - Bit 0: is bulk data inline?
    /// - Bits `[1, 16)`: unused (15 bits)
    pub const MISC_PACKED: usize = 6;
    /// `num_chunks[2]`: number of chunks stored in the bulk data for each tier
    pub const NUM_CHUNKS: usize = 8;
    /// Max chunk size contained within, in bytes
    pub const MAX_CHUNK_SIZE: usize = 16;
    /// Number of clips stored in the database
    pub const NUM_CLIPS: usize = 20;
    /// Number of segments stored in the database
    pub const NUM_SEGMENTS: usize = 24;
    /// Offset to a list of clip metadata contained in this database
    pub const CLIP_METADATA_OFFSET: usize = 28;
    /// `bulk_data_size[2]`: size in bytes of the bulk data for each tier
    pub const BULK_DATA_SIZE: usize = 32;
    /// `bulk_data_offset[2]`: offset to the bulk data for each tier (optional, omitted if not
    /// inline)
    pub const BULK_DATA_OFFSET: usize = 40;
    /// `bulk_data_hash[2]`: hash of the bulk data for each tier
    pub const BULK_DATA_HASH: usize = 48;
}

/// Byte offsets of the `database_chunk_segment_header` fields.
#[doc(hidden)]
pub mod chunk_segment_header {
    /// Hash of the compressed clip stored in this segment
    pub const CLIP_HASH: usize = 0;
    /// Bit set of which sample indices are stored in this chunk
    pub const SAMPLE_INDICES: usize = 4;
    /// Offset in the chunk where the segment sample data begins. Relative to start of bulk data.
    pub const SAMPLES_OFFSET: usize = 8;
    /// Offset of the runtime clip header to update when we stream in/out
    pub const CLIP_HEADER_OFFSET: usize = 12;
    /// Offset of the runtime segment header to update when we stream in/out
    pub const SEGMENT_HEADER_OFFSET: usize = 16;
}

/// Reads a little endian `u32`, zero when out of bounds.
#[inline]
#[doc(hidden)]
pub fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    let mut raw = [0_u8; 4];
    if let Some(src) = bytes.get(offset..offset + 4) {
        raw.copy_from_slice(src);
    }
    u32::from_le_bytes(raw)
}

/// Reads a little endian `u16`, zero when out of bounds.
#[inline]
fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    let mut raw = [0_u8; 2];
    if let Some(src) = bytes.get(offset..offset + 2) {
        raw.copy_from_slice(src);
    }
    u16::from_le_bytes(raw)
}

/// Why a buffer is not a valid `compressed_database` (`compressed_database::is_valid`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressedDatabaseError {
    BufferTooSmall,
    InvalidAlignment,
    InvalidTag,
    InvalidVersion,
    InvalidSize,
    InvalidHash,
}

impl CompressedDatabaseError {
    /// The message of the C++ `error_result`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BufferTooSmall => "Buffer is too small",
            Self::InvalidAlignment => "Invalid alignment",
            Self::InvalidTag => "Invalid tag",
            Self::InvalidVersion => "Invalid database version",
            Self::InvalidSize => "Buffer size does not match the header",
            Self::InvalidHash => "Invalid hash",
        }
    }
}

impl fmt::Display for CompressedDatabaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl core::error::Error for CompressedDatabaseError {}

/// A view over a compressed database (`acl::compressed_database`).
///
/// The total size of the buffer can be queried with [`size`](Self::size). A compressed database can
/// either contain all the data inline within its buffer in one blob or it can be split into smaller
/// chunks that can be streamed in and out.
#[derive(Clone, Copy)]
pub struct CompressedDatabase<'a> {
    bytes: &'a [u8],
}

impl fmt::Debug for CompressedDatabase<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompressedDatabase")
            .field("size", &self.size())
            .field("version", &self.version())
            .field("num_clips", &self.num_clips())
            .field("num_segments", &self.num_segments())
            .field("is_bulk_data_inline", &self.is_bulk_data_inline())
            .finish()
    }
}

/// Offset of the `database_header` from the start of the buffer.
const HEADER_OFFSET: usize = RAW_BUFFER_HEADER_SIZE;

impl<'a> CompressedDatabase<'a> {
    /// `make_compressed_database` followed by `is_valid(check_hash)`: creates a view of the
    /// compressed database in a raw memory buffer, if it is valid and usable.
    ///
    /// This mainly validates some invariants as well as ensuring that the memory has not been
    /// corrupted. If `check_hash` is true, the compressed database hash will also be compared.
    ///
    /// # Errors
    /// When the buffer is too small, misaligned, has the wrong tag or version, or fails the hash
    /// check.
    pub fn new(bytes: &'a [u8], check_hash: bool) -> Result<Self, CompressedDatabaseError> {
        let min_size = HEADER_OFFSET + DATABASE_HEADER_SIZE as usize;
        if bytes.len() < min_size {
            return Err(CompressedDatabaseError::BufferTooSmall);
        }
        if !(bytes.as_ptr() as usize).is_multiple_of(COMPRESSED_DATABASE_ALIGNMENT) {
            return Err(CompressedDatabaseError::InvalidAlignment);
        }
        let size = read_u32(bytes, 0) as usize;
        if size > bytes.len() || size < min_size {
            return Err(CompressedDatabaseError::InvalidSize);
        }
        let bytes = bytes
            .get(..size)
            .ok_or(CompressedDatabaseError::InvalidSize)?;
        let database = Self { bytes };

        if BufferTag::from_u32(database.header_u32(database_header::TAG))
            != Some(BufferTag::CompressedDatabase)
        {
            return Err(CompressedDatabaseError::InvalidTag);
        }
        let version = database.version();
        if version < CompressedTracksVersion::FIRST || version > CompressedTracksVersion::LATEST {
            return Err(CompressedDatabaseError::InvalidVersion);
        }
        if check_hash {
            let hash = hash32(bytes.get(RAW_BUFFER_HEADER_SIZE..).unwrap_or_default());
            if hash != database.hash() {
                return Err(CompressedDatabaseError::InvalidHash);
            }
        }
        Ok(database)
    }

    /// The bytes of the database (exactly `size()` bytes).
    #[inline]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    #[inline]
    pub const fn as_ptr(&self) -> *const u8 {
        self.bytes.as_ptr()
    }

    /// A `u32` field of the `database_header`.
    #[inline]
    #[doc(hidden)]
    pub fn header_u32(&self, offset: usize) -> u32 {
        read_u32(self.bytes, HEADER_OFFSET + offset)
    }

    /// `get_size`: the size in bytes of the compressed database.
    ///
    /// Includes the headers and the size of the inline bulk data (if present), not the bulk data
    /// when it is not inline.
    #[inline]
    pub fn size(&self) -> u32 {
        read_u32(self.bytes, 0)
    }

    /// `get_total_size`: the total size in bytes of the compressed database. Includes non-inline
    /// bulk data.
    pub fn total_size(&self) -> u32 {
        if self.is_bulk_data_inline() {
            self.size()
        } else {
            self.size()
                + self.header_u32(database_header::BULK_DATA_SIZE)
                + self.header_u32(database_header::BULK_DATA_SIZE + 4)
        }
    }

    /// `get_bulk_data_size`: the size in bytes of the bulk data for the specified tier (medium or
    /// low), zero for the highest tier.
    ///
    /// The database does not contain data for the high importance tier, it lives inside the
    /// compressed tracks.
    pub fn bulk_data_size(&self, tier: QualityTier) -> u32 {
        tier.database_tier_index().map_or(0, |tier_index| {
            self.header_u32(database_header::BULK_DATA_SIZE + tier_index * 4)
        })
    }

    /// `has_bulk_data`: whether or not the specified quality tier contains bulk data.
    pub fn has_bulk_data(&self, tier: QualityTier) -> bool {
        self.bulk_data_size(tier) != 0
    }

    /// `get_hash`: FNV-1a hash of the buffer after the raw buffer header.
    ///
    /// This is used for sanity checking in case of memory corruption, and to recognize a database
    /// that relocated in memory.
    #[inline]
    pub fn hash(&self) -> u32 {
        read_u32(self.bytes, 4)
    }

    /// `get_bulk_data_hash`: the hash of the bulk data for the specified tier (medium or low), zero
    /// for the highest tier.
    ///
    /// This is only used for sanity checking in case of memory corruption.
    pub fn bulk_data_hash(&self, tier: QualityTier) -> u32 {
        tier.database_tier_index().map_or(0, |tier_index| {
            self.header_u32(database_header::BULK_DATA_HASH + tier_index * 4)
        })
    }

    /// `get_version`: the binary format version.
    pub fn version(&self) -> CompressedTracksVersion {
        CompressedTracksVersion(read_u16(
            self.bytes,
            HEADER_OFFSET + database_header::VERSION,
        ))
    }

    /// `get_num_chunks`: the number of chunks contained in this database for the specified tier
    /// (medium or low), zero for the highest tier.
    pub fn num_chunks(&self, tier: QualityTier) -> u32 {
        tier.database_tier_index().map_or(0, |tier_index| {
            self.header_u32(database_header::NUM_CHUNKS + tier_index * 4)
        })
    }

    /// `get_max_chunk_size`: the maximum size in bytes of each chunk.
    pub fn max_chunk_size(&self) -> u32 {
        self.header_u32(database_header::MAX_CHUNK_SIZE)
    }

    /// `get_num_clips`: the number of clips contained in this database.
    pub fn num_clips(&self) -> u32 {
        self.header_u32(database_header::NUM_CLIPS)
    }

    /// `get_num_segments`: the number of segments contained in this database (for all clips).
    pub fn num_segments(&self) -> u32 {
        self.header_u32(database_header::NUM_SEGMENTS)
    }

    /// `is_bulk_data_inline`: whether or not the bulk data is stored inline in this compressed
    /// database.
    pub fn is_bulk_data_inline(&self) -> bool {
        read_u16(self.bytes, HEADER_OFFSET + database_header::MISC_PACKED) & 1 != 0
    }

    /// `get_bulk_data`: the inline bulk data of a tier, `None` when it is not inline or empty, and
    /// for the highest tier.
    pub fn bulk_data(&self, tier: QualityTier) -> Option<&'a [u8]> {
        let tier_index = tier.database_tier_index()?;
        let offset = self.header_u32(database_header::BULK_DATA_OFFSET + tier_index * 4);
        if offset == u32::MAX {
            return None;
        }
        let size = self.bulk_data_size(tier) as usize;
        let start = HEADER_OFFSET + offset as usize;
        self.bytes.get(start..start + size)
    }

    /// The byte offset of the chunk descriptions of a tier from the start of the header
    /// (`get_chunk_descriptions_medium` and `get_chunk_descriptions_low`).
    #[doc(hidden)]
    pub fn chunk_descriptions_offset(&self, tier_index: usize) -> usize {
        // The medium descriptions follow the header
        let medium = DATABASE_HEADER_SIZE.div_ceil(4) * 4;
        if tier_index == 0 {
            medium as usize
        } else {
            // The low descriptions follow the medium descriptions
            let num_medium_chunks = self.header_u32(database_header::NUM_CHUNKS);
            (medium + num_medium_chunks * DATABASE_CHUNK_DESCRIPTION_SIZE).div_ceil(4) as usize * 4
        }
    }

    /// A `database_chunk_description` of a tier: its size and its offset in the bulk data.
    #[doc(hidden)]
    pub fn chunk_description(&self, tier_index: usize, chunk_index: u32) -> (u32, u32) {
        let offset = HEADER_OFFSET
            + self.chunk_descriptions_offset(tier_index)
            + chunk_index as usize * DATABASE_CHUNK_DESCRIPTION_SIZE as usize;
        (
            read_u32(self.bytes, offset),
            read_u32(self.bytes, offset + 4),
        )
    }

    /// A `database_clip_metadata`: the hash of a clip and the offset of its runtime header.
    #[doc(hidden)]
    pub fn clip_metadata(&self, clip_index: u32) -> (u32, u32) {
        let offset = HEADER_OFFSET
            + self.header_u32(database_header::CLIP_METADATA_OFFSET) as usize
            + clip_index as usize * DATABASE_CLIP_METADATA_SIZE as usize;
        (
            read_u32(self.bytes, offset),
            read_u32(self.bytes, offset + 4),
        )
    }

    /// `contains`: whether the database holds the keyframes of a compressed track list.
    pub fn contains(&self, tracks: &CompressedTracks<'_>) -> bool {
        if !tracks.has_database() {
            return false; // Clip not bound to anything
        }
        let clip_hash = tracks.hash();
        (0..self.num_clips()).any(|clip_index| self.clip_metadata(clip_index).0 == clip_hash)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AlignedBuffer;

    #[test]
    fn rejects_bad_buffers() {
        let buffer = AlignedBuffer::from_bytes(&[0; 8]);
        assert_eq!(
            CompressedDatabase::new(buffer.as_bytes(), false).unwrap_err(),
            CompressedDatabaseError::BufferTooSmall
        );

        let mut bytes = [0_u8; 64];
        bytes[0] = 64;
        let buffer = AlignedBuffer::from_bytes(&bytes);
        assert_eq!(
            CompressedDatabase::new(buffer.as_bytes(), false).unwrap_err(),
            CompressedDatabaseError::InvalidTag
        );

        bytes[8..12].copy_from_slice(&(BufferTag::CompressedDatabase as u32).to_le_bytes());
        let buffer = AlignedBuffer::from_bytes(&bytes);
        assert_eq!(
            CompressedDatabase::new(buffer.as_bytes(), false).unwrap_err(),
            CompressedDatabaseError::InvalidVersion
        );

        bytes[12..14].copy_from_slice(&CompressedTracksVersion::LATEST.0.to_le_bytes());
        let buffer = AlignedBuffer::from_bytes(&bytes);
        let database = CompressedDatabase::new(buffer.as_bytes(), false).unwrap();
        assert_eq!(database.size(), 64);
        assert_eq!(
            CompressedDatabase::new(buffer.as_bytes(), true).unwrap_err(),
            CompressedDatabaseError::InvalidHash
        );
    }
}
