// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `acl/core/compressed_tracks.h` and the binary headers in
//! `acl/core/impl/compressed_headers.h`.
//!
//! A [`CompressedTracks`] is a view over a 16 byte aligned buffer that holds the same bytes as the
//! C++ `compressed_tracks`. The headers are read in place with unaligned-safe little endian reads
//! for the cold accessors, and with raw pointers on the decompression hot path.
//!
//! The buffer holds a raw buffer header (total size, hash), which isn't included in the hash, then:
//! - the tracks header
//! - the header of the scalar or transform tracks
//! - the compressed data
//! - the optional metadata, when it is stored: its header is at the very end of the buffer
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]

use alloc::{vec, vec::Vec};
use core::fmt;

use super::time_utils::{calculate_duration, calculate_finite_duration};
use super::types::{
    AlgorithmType, BufferTag, CompressedTracksVersion, INVALID_TRACK_INDEX, RotationFormat,
    SampleLoopingPolicy, TrackType, VectorFormat,
};

/// Alignment that the C++ library requires for a `compressed_tracks` buffer.
pub const COMPRESSED_TRACKS_ALIGNMENT: usize = 16;

/// `sizeof(raw_buffer_header)`: the common header to all binary formats.
/// Two `u32`: the total size in bytes of the raw buffer, and the hash of the raw buffer.
pub const RAW_BUFFER_HEADER_SIZE: usize = 8;
/// `sizeof(tracks_header)`
///
/// The fields, with their offset in this header:
/// - 0: `u32`, serialization tag used to distinguish raw buffer types
/// - 4: `u16`, serialization version used to compress the tracks
/// - 6: `u8`, algorithm type used to compress the tracks
/// - 7: `u8`, type of the tracks contained in this compressed stream
/// - 8: `u32`, the total number of tracks
/// - 12: `u32`, the total number of samples per track
/// - 16: `f32`, the sample rate our tracks use
/// - 20: `u32`, miscellaneous packed values
pub const TRACKS_HEADER_SIZE: usize = 24;
/// Offset of `transform_tracks_header` (and `scalar_tracks_header`) from the start of the buffer.
pub const SUB_HEADER_OFFSET: usize = RAW_BUFFER_HEADER_SIZE + TRACKS_HEADER_SIZE;
/// `sizeof(transform_tracks_header)`
///
/// It holds 13 `u32` fields. The offsets are relative to the start of this header:
/// - 0: the number of segments contained
/// - 1: the number of animated variable sub-tracks, might be padded with dummy tracks for alignment
/// - 2, 3, 4: the number of animated rotation, translation, and scale sub-tracks
/// - 5, 6, 7: the number of constant rotation, translation, and scale samples stored, does not
///   include default samples
/// - 8: offset to the database metadata header, [`INVALID_PTR_OFFSET`] without a database
/// - 9: offset to the segment headers
/// - 10: offset to the packed sub-track types
/// - 11: offset to the constant tracks data
/// - 12: offset to the clip range data
///
/// When there is more than one segment, the segment start indices follow this header.
pub const TRANSFORM_TRACKS_HEADER_SIZE: usize = 13 * 4;
/// `sizeof(optional_metadata_header)`, the header for optional track metadata.
/// See [`CompressedTracks::metadata_field`] for its fields.
pub const OPTIONAL_METADATA_HEADER_SIZE: usize = 5 * 4;
/// `sizeof(segment_header)`
///
/// Each segment is built from a uniform number of samples per track. A clip is split into one or
/// more segments. The fields of this header are:
/// - the number of bits used by a fully animated pose (excludes default/constant tracks)
/// - the same number for the rotation sub-tracks only, then for the translation sub-tracks only
/// - the offset to the animated segment data, relative to the start of the transform tracks header
///
/// Segment data is partitioned as follows:
/// - format per variable track (no alignment)
/// - range data per variable track (only when more than one segment) (2 byte alignment)
/// - track data sorted per sample then per track (4 byte alignment)
pub const SEGMENT_HEADER_SIZE: usize = 16;
/// `sizeof(stripped_segment_header_t)`
///
/// Only used when a clip is split into a database or when keyframe stripping is enabled. The fields
/// of the segment header are followed by a bit set of which sample indices are stored in this clip
/// (database tier 0).
pub const STRIPPED_SEGMENT_HEADER_SIZE: usize = 20;
/// `k_num_sub_tracks_per_packed_entry`
///
/// 2 bits each within a 32 bit entry. Each sub-track type is packed starting with the MSB: 0 =
/// default/padding, 1 = constant, 2 = animated.
pub const NUM_SUB_TRACKS_PER_PACKED_ENTRY: u32 = 16;
/// `k_segment_range_reduction_num_bytes_per_component`
///
/// The number of bytes that segment range reduction uses for each component of a range value.
pub const SEGMENT_RANGE_REDUCTION_NUM_BYTES_PER_COMPONENT: u32 = 1;
/// `ptr_offset32` value that marks an invalid offset.
pub const INVALID_PTR_OFFSET: u32 = 0xFFFF_FFFF;

/// The 32 bit FNV-1a hash (`acl::hash32`).
///
/// The accumulator starts with the offset basis. Each byte is combined with an exclusive or, then
/// the accumulator is multiplied by the FNV prime.
pub fn hash32(bytes: &[u8]) -> u32 {
    let mut acc: u32 = 2_166_136_261;
    for &byte in bytes {
        acc = (acc ^ u32::from(byte)).wrapping_mul(16_777_619);
    }
    acc
}

/// Why a buffer is not a valid `compressed_tracks`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressedTracksError {
    BufferTooSmall,
    InvalidAlignment,
    InvalidTag,
    InvalidAlgorithmType,
    InvalidVersion,
    InvalidTrackType,
    InvalidRotationFormat,
    InvalidSize,
    InvalidHash,
}

impl fmt::Display for CompressedTracksError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::BufferTooSmall => "Buffer is too small",
            Self::InvalidAlignment => "Invalid alignment",
            Self::InvalidTag => "Invalid tag",
            Self::InvalidAlgorithmType => "Invalid algorithm type",
            Self::InvalidVersion => "Invalid algorithm version",
            Self::InvalidTrackType => "Invalid track type",
            Self::InvalidRotationFormat => "Invalid rotation format",
            Self::InvalidSize => "Buffer size does not match the header",
            Self::InvalidHash => "Invalid hash",
        };
        f.write_str(text)
    }
}

impl core::error::Error for CompressedTracksError {}

#[inline(always)]
fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    let mut raw = [0_u8; 4];
    raw.copy_from_slice(bytes.get(offset..offset + 4).unwrap_or(&[0; 4]));
    u32::from_le_bytes(raw)
}

#[inline(always)]
fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    let mut raw = [0_u8; 2];
    raw.copy_from_slice(bytes.get(offset..offset + 2).unwrap_or(&[0; 2]));
    u16::from_le_bytes(raw)
}

/// An owned buffer with the 16 byte alignment that `compressed_tracks` requires.
///
/// Use it to load a compressed `.acl` file from disk.
#[derive(Clone)]
pub struct AlignedBuffer {
    blocks: Vec<Block>,
    len: usize,
}

#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Block([u8; 16]);

impl AlignedBuffer {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let num_blocks = bytes.len().div_ceil(16);
        let mut blocks = vec![Block([0; 16]); num_blocks];
        for (block, chunk) in blocks.iter_mut().zip(bytes.chunks(16)) {
            if let Some(dst) = block.0.get_mut(..chunk.len()) {
                dst.copy_from_slice(chunk);
            }
        }
        Self {
            blocks,
            len: bytes.len(),
        }
    }

    pub const fn as_bytes(&self) -> &[u8] {
        // SAFETY: `Block` is a plain array of bytes without padding; the blocks are contiguous
        // and hold at least `len` bytes.
        unsafe { core::slice::from_raw_parts(self.blocks.as_ptr().cast::<u8>(), self.len) }
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// A view over a compressed track list (`acl::compressed_tracks`).
///
/// The compressed data immediately follows the headers in memory. The total size of the buffer can
/// be queried with [`CompressedTracks::size`].
#[derive(Clone, Copy)]
pub struct CompressedTracks<'a> {
    bytes: &'a [u8],
}

impl fmt::Debug for CompressedTracks<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompressedTracks")
            .field("size", &self.size())
            .field("version", &self.version())
            .field("track_type", &self.track_type())
            .field("num_tracks", &self.num_tracks())
            .field("num_samples", &self.num_samples_per_track())
            .finish()
    }
}

impl<'a> CompressedTracks<'a> {
    /// The bytes of the compressed tracks.
    pub const fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// `make_compressed_tracks` followed by `is_valid(check_hash)`.
    ///
    /// This mainly validates some invariants as well as ensuring that the memory has not been
    /// corrupted. If `check_hash` is true, the hash of the compressed tracks will also be compared.
    ///
    /// # Errors
    /// When the buffer is too small, has the wrong tag or version, or fails the hash check.
    pub fn new(bytes: &'a [u8], check_hash: bool) -> Result<Self, CompressedTracksError> {
        if bytes.len() < SUB_HEADER_OFFSET {
            return Err(CompressedTracksError::BufferTooSmall);
        }
        if !(bytes.as_ptr() as usize).is_multiple_of(COMPRESSED_TRACKS_ALIGNMENT) {
            return Err(CompressedTracksError::InvalidAlignment);
        }

        let size = read_u32(bytes, 0) as usize;
        if size > bytes.len() || size < SUB_HEADER_OFFSET {
            return Err(CompressedTracksError::InvalidSize);
        }
        let bytes = bytes
            .get(..size)
            .ok_or(CompressedTracksError::InvalidSize)?;

        let tracks = Self { bytes };
        if BufferTag::from_u32(read_u32(bytes, RAW_BUFFER_HEADER_SIZE))
            != Some(BufferTag::CompressedTracks)
        {
            return Err(CompressedTracksError::InvalidTag);
        }
        if bytes.get(RAW_BUFFER_HEADER_SIZE + 6).copied()
            != Some(AlgorithmType::UniformlySampled as u8)
        {
            return Err(CompressedTracksError::InvalidAlgorithmType);
        }
        let version = tracks.version();
        if version < CompressedTracksVersion::FIRST || version > CompressedTracksVersion::LATEST {
            return Err(CompressedTracksError::InvalidVersion);
        }
        let Some(track_type) = TrackType::from_u8(tracks.raw_track_type()) else {
            return Err(CompressedTracksError::InvalidTrackType);
        };
        if track_type.is_transform()
            && RotationFormat::from_u8(((tracks.misc_packed() >> 4) & 15) as u8).is_none()
        {
            return Err(CompressedTracksError::InvalidRotationFormat);
        }

        if check_hash {
            let hash = hash32(bytes.get(RAW_BUFFER_HEADER_SIZE..).unwrap_or_default());
            if hash != tracks.hash() {
                return Err(CompressedTracksError::InvalidHash);
            }
        }

        Ok(tracks)
    }

    /// The bytes of the compressed tracks (exactly `size()` bytes).
    #[inline(always)]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    #[inline(always)]
    pub const fn as_ptr(&self) -> *const u8 {
        self.bytes.as_ptr()
    }

    /// Total size in bytes of the buffer.
    /// It includes the headers.
    #[inline(always)]
    pub fn size(&self) -> u32 {
        read_u32(self.bytes, 0)
    }

    /// FNV-1a hash of the buffer after the raw buffer header.
    /// This is only used for sanity checking in case of memory corruption.
    #[inline(always)]
    pub fn hash(&self) -> u32 {
        read_u32(self.bytes, 4)
    }

    /// Returns the binary format version.
    #[inline(always)]
    pub fn version(&self) -> CompressedTracksVersion {
        CompressedTracksVersion(read_u16(self.bytes, RAW_BUFFER_HEADER_SIZE + 4))
    }

    #[inline(always)]
    fn raw_track_type(&self) -> u8 {
        self.bytes
            .get(RAW_BUFFER_HEADER_SIZE + 7)
            .copied()
            .unwrap_or(0xFF)
    }

    /// The track type; [`CompressedTracks::new`] checks that it is valid.
    #[inline(always)]
    pub fn track_type(&self) -> TrackType {
        TrackType::from_u8(self.raw_track_type()).unwrap_or(TrackType::Float1f)
    }

    /// Returns the number of tracks contained.
    #[inline(always)]
    pub fn num_tracks(&self) -> u32 {
        read_u32(self.bytes, RAW_BUFFER_HEADER_SIZE + 8)
    }

    /// Returns the number of samples each track contains.
    ///
    /// This does not account for the repeating first sample when the wrap looping policy is used.
    /// See [`SampleLoopingPolicy`] for details.
    #[inline(always)]
    pub fn num_samples_per_track(&self) -> u32 {
        read_u32(self.bytes, RAW_BUFFER_HEADER_SIZE + 12)
    }

    /// Returns the sample rate used by each track.
    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        f32::from_bits(read_u32(self.bytes, RAW_BUFFER_HEADER_SIZE + 16))
    }

    #[inline(always)]
    #[doc(hidden)]
    pub fn misc_packed(&self) -> u32 {
        read_u32(self.bytes, RAW_BUFFER_HEADER_SIZE + 20)
    }

    // Scalar tracks use `misc_packed` like this (listed from LSB):
    // Bits [0, 29): unused (29 bits)
    // Bit 29: has extended samples? True when a track does not use the linear sample interpolation
    //         mode.
    // Bit 30: is wrap optimized? See `SampleLoopingPolicy` for details.
    // Bit 31: has metadata?
    //
    // Transform tracks use `misc_packed` like this (listed from LSB):
    // Bit 0: has scale?
    // Bit 1: default scale: 0,0,0 or 1,1,1
    // Bit 2: scale format
    // Bit 3: translation format
    // Bits [4, 8): rotation format (4 bits)
    // Bit 8: has database?
    // Bit 9: has trivial default values? Non-trivial default values indicate that extra data beyond
    //        the clip will be needed at decompression (e.g. bind pose)
    // Bit 10: has stripped keyframes?
    // Bits [11, 30): unused (19 bits), bit 29 has a meaning for scalar tracks only
    // Bit 30: is wrap optimized? See `SampleLoopingPolicy` for details.
    // Bit 31: has metadata?

    /// Returns whether or not a transform has scale. Only meaningful for transform tracks.
    #[inline(always)]
    pub fn has_scale(&self) -> bool {
        self.misc_packed() & 1 != 0
    }

    /// Returns the default scale value used during compression.
    /// Depending on the additive type, this value will either be 0 or 1. Only meaningful for
    /// transform tracks.
    #[inline(always)]
    pub fn default_scale(&self) -> i32 {
        ((self.misc_packed() >> 1) & 1) as i32
    }

    /// Returns the format of the scale sub-tracks. Only meaningful for transform tracks.
    #[inline(always)]
    pub fn scale_format(&self) -> VectorFormat {
        VectorFormat::from_u8(((self.misc_packed() >> 2) & 1) as u8)
    }

    /// Returns the format of the translation sub-tracks. Only meaningful for transform tracks.
    #[inline(always)]
    pub fn translation_format(&self) -> VectorFormat {
        VectorFormat::from_u8(((self.misc_packed() >> 3) & 1) as u8)
    }

    /// Returns the format of the rotation sub-tracks. Only meaningful for transform tracks.
    #[inline(always)]
    pub fn rotation_format(&self) -> RotationFormat {
        RotationFormat::from_u8(((self.misc_packed() >> 4) & 15) as u8)
            .unwrap_or(RotationFormat::QuatfFull)
    }

    /// Returns whether or not this clip is split into a compressed database instance. Always false
    /// for scalar tracks.
    #[inline(always)]
    pub fn has_database(&self) -> bool {
        self.track_type().is_transform() && self.misc_packed() & (1 << 8) != 0
    }

    /// Returns whether or not every sub-track's default value is trivial (aka the identity).
    /// Non-trivial default values indicate that extra data beyond the clip will be needed at
    /// decompression (e.g. bind pose). Only meaningful for transform tracks.
    #[inline(always)]
    pub fn has_trivial_default_values(&self) -> bool {
        self.misc_packed() & (1 << 9) != 0
    }

    /// Returns whether or not this clip has had keyframes stripped. Always false for scalar tracks.
    #[inline(always)]
    pub fn has_stripped_keyframes(&self) -> bool {
        self.track_type().is_transform() && self.misc_packed() & (1 << 10) != 0
    }

    /// Returns true if a scalar track uses an extended sample interpolator, false otherwise. Always
    /// false for transform tracks.
    #[inline(always)]
    pub fn has_extended_samples(&self) -> bool {
        !self.track_type().is_transform() && self.misc_packed() & (1 << 29) != 0
    }

    /// Returns true if the clip was compressed with the wrap looping policy.
    #[inline(always)]
    pub fn is_wrap_optimized(&self) -> bool {
        self.misc_packed() & (1 << 30) != 0
    }

    /// Returns true if the optional metadata is stored at the end of the buffer.
    #[inline(always)]
    pub fn has_metadata(&self) -> bool {
        self.misc_packed() >> 31 != 0
    }

    /// The looping policy that the clip was compressed with.
    pub fn looping_policy(&self) -> SampleLoopingPolicy {
        if self.version() <= CompressedTracksVersion::V02_00_00 {
            return SampleLoopingPolicy::Clamp; // Older versions used clamp
        }
        if self.is_wrap_optimized() {
            SampleLoopingPolicy::Wrap
        } else {
            SampleLoopingPolicy::Clamp
        }
    }

    /// Replaces [`SampleLoopingPolicy::AsCompressed`] with the policy that the clip was compressed
    /// with.
    fn resolve_looping_policy(&self, looping_policy: SampleLoopingPolicy) -> SampleLoopingPolicy {
        if looping_policy == SampleLoopingPolicy::AsCompressed {
            self.looping_policy()
        } else {
            looping_policy
        }
    }

    /// Duration of the clip; a single sample has an infinite duration.
    ///
    /// Note that when the wrap policy is used, an extra repeating first sample is artificially
    /// inserted at the end of the clip. This artificial sample maps to the first sample, it only
    /// lives once in memory. This allows us to interpolate from the last sample back to the first
    /// sample when looping and wrapping during playback. See [`SampleLoopingPolicy`] for details.
    pub fn duration(&self, looping_policy: SampleLoopingPolicy) -> f32 {
        // When we wrap, we artificially insert a repeating first sample at the end of non-empty
        // clips
        let mut num_samples = self.num_samples_per_track();
        if self.resolve_looping_policy(looping_policy) == SampleLoopingPolicy::Wrap
            && num_samples != 0
        {
            num_samples += 1;
        }
        calculate_duration(num_samples, self.sample_rate())
    }

    /// Duration of the clip; a single sample has a duration of zero.
    ///
    /// Note that when the wrap policy is used, an extra repeating first sample is artificially
    /// inserted at the end of the clip. This artificial sample maps to the first sample, it only
    /// lives once in memory. This allows us to interpolate from the last sample back to the first
    /// sample when looping and wrapping during playback. See [`SampleLoopingPolicy`] for details.
    pub fn finite_duration(&self, looping_policy: SampleLoopingPolicy) -> f32 {
        // When we wrap, we artificially insert a repeating first sample at the end of non-empty
        // clips
        let mut num_samples = self.num_samples_per_track();
        if self.resolve_looping_policy(looping_policy) == SampleLoopingPolicy::Wrap
            && num_samples != 0
        {
            num_samples += 1;
        }
        calculate_finite_duration(num_samples, self.sample_rate())
    }

    /// The metadata header is at the end of the buffer.
    const fn optional_metadata_offset(&self) -> usize {
        self.bytes.len() - OPTIONAL_METADATA_HEADER_SIZE
    }

    /// Returns an offset of the optional metadata header, or `None` when it is not stored. The
    /// offsets are relative to the start of the buffer:
    /// - 0: track list name
    /// - 1: track name offsets, one `u32` per track, relative to the start of these offsets
    /// - 2: parent track indices, one `u32` per track
    /// - 3: track descriptions
    /// - 4: contributing error
    ///
    /// In ACL 2.0, the contributing error of a keyframe is its segment relative index and its
    /// error, and is sorted by segment: each keyframe of segment 0, followed by segment 1, etc and
    /// each segment is sorted by the stripping error. In ACL 2.1, it is a full keyframe stripping
    /// metadata entry and is sorted in stripping order.
    #[doc(hidden)]
    pub fn metadata_field(&self, field_index: usize) -> Option<u32> {
        if !self.has_metadata() {
            return None;
        }
        let value = read_u32(
            self.bytes,
            self.optional_metadata_offset() + field_index * 4,
        );
        (value != INVALID_PTR_OFFSET).then_some(value)
    }

    /// Reads a null terminated string.
    fn c_string_at(&self, offset: usize) -> &'a str {
        let tail = self.bytes.get(offset..).unwrap_or_default();
        let len = tail
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(tail.len());
        core::str::from_utf8(tail.get(..len).unwrap_or_default()).unwrap_or("")
    }

    /// Name of the track list, or an empty string when the metadata is not stored.
    pub fn name(&self) -> &'a str {
        // The C++ code checks `track_name_offsets` before it reads `track_list_name`.
        if self.metadata_field(1).is_none() {
            return "";
        }
        self.metadata_field(0)
            .map_or("", |offset| self.c_string_at(offset as usize))
    }

    /// Name of a track, or an empty string when the metadata is not stored.
    pub fn track_name(&self, track_index: u32) -> &'a str {
        if track_index >= self.num_tracks() {
            return "";
        }
        let Some(offsets) = self.metadata_field(1) else {
            return "";
        };
        let entry = offsets as usize + track_index as usize * 4;
        let name_offset = read_u32(self.bytes, entry) as usize;
        self.c_string_at(offsets as usize + name_offset)
    }

    /// Parent of a transform track, or [`INVALID_TRACK_INDEX`].
    pub fn parent_track_index(&self, track_index: u32) -> u32 {
        if track_index >= self.num_tracks() {
            return INVALID_TRACK_INDEX;
        }
        self.metadata_field(2)
            .map_or(INVALID_TRACK_INDEX, |offset| {
                read_u32(self.bytes, offset as usize + track_index as usize * 4)
            })
    }

    // Transform tracks header (`transform_tracks_header`), read in place.

    /// A field of the transform tracks header, see [`TRANSFORM_TRACKS_HEADER_SIZE`].
    #[inline(always)]
    #[doc(hidden)]
    pub fn transform_header_u32(&self, field_index: usize) -> u32 {
        read_u32(self.bytes, SUB_HEADER_OFFSET + field_index * 4)
    }

    /// `transform_tracks_header::num_segments`
    #[inline(always)]
    pub fn num_segments(&self) -> u32 {
        self.transform_header_u32(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash32_matches_fnv1a() {
        // Reference values of the 32 bit FNV-1a hash
        assert_eq!(hash32(b""), 0x811c_9dc5);
        assert_eq!(hash32(b"a"), 0xe40c_292c);
        assert_eq!(hash32(b"foobar"), 0xbf9c_f968);
    }

    #[test]
    fn aligned_buffer_is_aligned() {
        let buffer = AlignedBuffer::from_bytes(&[1, 2, 3, 4, 5]);
        assert_eq!(
            buffer.as_bytes().as_ptr() as usize % COMPRESSED_TRACKS_ALIGNMENT,
            0
        );
        assert_eq!(buffer.as_bytes(), &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn rejects_bad_buffers() {
        let buffer = AlignedBuffer::from_bytes(&[0; 8]);
        assert_eq!(
            CompressedTracks::new(buffer.as_bytes(), false).unwrap_err(),
            CompressedTracksError::BufferTooSmall
        );

        let mut bytes = vec![0_u8; 64];
        bytes[0] = 64;
        let buffer = AlignedBuffer::from_bytes(&bytes);
        assert_eq!(
            CompressedTracks::new(buffer.as_bytes(), false).unwrap_err(),
            CompressedTracksError::InvalidTag
        );
    }
}
