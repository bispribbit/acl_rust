//! Port of `acl/core/compressed_tracks.h` and the binary headers in
//! `acl/core/impl/compressed_headers.h`.
//!
//! A [`CompressedTracks`] is a view over a 16 byte aligned buffer that holds the same bytes as the
//! C++ `compressed_tracks`. The headers are read in place with unaligned-safe little endian reads
//! for the cold accessors, and with raw pointers on the decompression hot path.

use core::fmt;

use super::time_utils::{calculate_duration, calculate_finite_duration};
use super::types::{
    AlgorithmType, BufferTag, CompressedTracksVersion, INVALID_TRACK_INDEX, RotationFormat,
    SampleLoopingPolicy, TrackType, VectorFormat,
};

/// Alignment that the C++ library requires for a `compressed_tracks` buffer.
pub const COMPRESSED_TRACKS_ALIGNMENT: usize = 16;

/// `sizeof(raw_buffer_header)`
pub const RAW_BUFFER_HEADER_SIZE: usize = 8;
/// `sizeof(tracks_header)`
pub const TRACKS_HEADER_SIZE: usize = 24;
/// Offset of `transform_tracks_header` (and `scalar_tracks_header`) from the start of the buffer.
pub const SUB_HEADER_OFFSET: usize = RAW_BUFFER_HEADER_SIZE + TRACKS_HEADER_SIZE;
/// `sizeof(transform_tracks_header)`
pub const TRANSFORM_TRACKS_HEADER_SIZE: usize = 13 * 4;
/// `sizeof(optional_metadata_header)`
pub const OPTIONAL_METADATA_HEADER_SIZE: usize = 5 * 4;
/// `sizeof(segment_header)`
pub const SEGMENT_HEADER_SIZE: usize = 16;
/// `sizeof(stripped_segment_header_t)`
pub const STRIPPED_SEGMENT_HEADER_SIZE: usize = 20;
/// `k_num_sub_tracks_per_packed_entry`
pub const NUM_SUB_TRACKS_PER_PACKED_ENTRY: u32 = 16;
/// `k_segment_range_reduction_num_bytes_per_component`
pub const SEGMENT_RANGE_REDUCTION_NUM_BYTES_PER_COMPONENT: u32 = 1;
/// `ptr_offset32` value that marks an invalid offset.
pub const INVALID_PTR_OFFSET: u32 = 0xFFFF_FFFF;

/// The 32 bit FNV-1a hash (`acl::hash32`).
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

    pub fn as_bytes(&self) -> &[u8] {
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
    /// `make_compressed_tracks` followed by `is_valid(check_hash)`.
    pub fn new(bytes: &'a [u8], check_hash: bool) -> Result<Self, CompressedTracksError> {
        if bytes.len() < SUB_HEADER_OFFSET {
            return Err(CompressedTracksError::BufferTooSmall);
        }
        if (bytes.as_ptr() as usize) % COMPRESSED_TRACKS_ALIGNMENT != 0 {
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
    #[inline(always)]
    pub fn size(&self) -> u32 {
        read_u32(self.bytes, 0)
    }

    /// FNV-1a hash of the buffer after the raw buffer header.
    #[inline(always)]
    pub fn hash(&self) -> u32 {
        read_u32(self.bytes, 4)
    }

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

    #[inline(always)]
    pub fn num_tracks(&self) -> u32 {
        read_u32(self.bytes, RAW_BUFFER_HEADER_SIZE + 8)
    }

    #[inline(always)]
    pub fn num_samples_per_track(&self) -> u32 {
        read_u32(self.bytes, RAW_BUFFER_HEADER_SIZE + 12)
    }

    #[inline(always)]
    pub fn sample_rate(&self) -> f32 {
        f32::from_bits(read_u32(self.bytes, RAW_BUFFER_HEADER_SIZE + 16))
    }

    #[inline(always)]
    pub(crate) fn misc_packed(&self) -> u32 {
        read_u32(self.bytes, RAW_BUFFER_HEADER_SIZE + 20)
    }

    // Transform tracks use `misc_packed` like this (listed from LSB):
    // Bit 0: has scale?
    // Bit 1: default scale: 0,0,0 or 1,1,1
    // Bit 2: scale format
    // Bit 3: translation format
    // Bits [4, 8): rotation format
    // Bit 8: has database?
    // Bit 9: has trivial default values?
    // Bit 10: has stripped keyframes?
    // Bit 29: has extended samples? (scalar tracks only)
    // Bit 30: is wrap optimized?
    // Bit 31: has metadata?

    #[inline(always)]
    pub fn has_scale(&self) -> bool {
        self.misc_packed() & 1 != 0
    }

    #[inline(always)]
    pub fn default_scale(&self) -> i32 {
        ((self.misc_packed() >> 1) & 1) as i32
    }

    #[inline(always)]
    pub fn scale_format(&self) -> VectorFormat {
        VectorFormat::from_u8(((self.misc_packed() >> 2) & 1) as u8)
    }

    #[inline(always)]
    pub fn translation_format(&self) -> VectorFormat {
        VectorFormat::from_u8(((self.misc_packed() >> 3) & 1) as u8)
    }

    #[inline(always)]
    pub fn rotation_format(&self) -> RotationFormat {
        RotationFormat::from_u8(((self.misc_packed() >> 4) & 15) as u8)
            .unwrap_or(RotationFormat::QuatfFull)
    }

    #[inline(always)]
    pub fn has_database(&self) -> bool {
        self.track_type().is_transform() && self.misc_packed() & (1 << 8) != 0
    }

    #[inline(always)]
    pub fn has_trivial_default_values(&self) -> bool {
        self.misc_packed() & (1 << 9) != 0
    }

    #[inline(always)]
    pub fn has_stripped_keyframes(&self) -> bool {
        self.track_type().is_transform() && self.misc_packed() & (1 << 10) != 0
    }

    #[inline(always)]
    pub fn has_extended_samples(&self) -> bool {
        !self.track_type().is_transform() && self.misc_packed() & (1 << 29) != 0
    }

    #[inline(always)]
    pub fn is_wrap_optimized(&self) -> bool {
        self.misc_packed() & (1 << 30) != 0
    }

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

    fn resolve_looping_policy(&self, looping_policy: SampleLoopingPolicy) -> SampleLoopingPolicy {
        if looping_policy == SampleLoopingPolicy::AsCompressed {
            self.looping_policy()
        } else {
            looping_policy
        }
    }

    /// Duration of the clip; a single sample has an infinite duration.
    pub fn duration(&self, looping_policy: SampleLoopingPolicy) -> f32 {
        let mut num_samples = self.num_samples_per_track();
        if self.resolve_looping_policy(looping_policy) == SampleLoopingPolicy::Wrap
            && num_samples != 0
        {
            num_samples += 1;
        }
        calculate_duration(num_samples, self.sample_rate())
    }

    /// Duration of the clip; a single sample has a duration of zero.
    pub fn finite_duration(&self, looping_policy: SampleLoopingPolicy) -> f32 {
        let mut num_samples = self.num_samples_per_track();
        if self.resolve_looping_policy(looping_policy) == SampleLoopingPolicy::Wrap
            && num_samples != 0
        {
            num_samples += 1;
        }
        calculate_finite_duration(num_samples, self.sample_rate())
    }

    fn optional_metadata_offset(&self) -> usize {
        self.bytes.len() - OPTIONAL_METADATA_HEADER_SIZE
    }

    fn metadata_field(&self, field_index: usize) -> Option<u32> {
        if !self.has_metadata() {
            return None;
        }
        let value = read_u32(
            self.bytes,
            self.optional_metadata_offset() + field_index * 4,
        );
        (value != INVALID_PTR_OFFSET).then_some(value)
    }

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

    #[inline(always)]
    pub(crate) fn transform_header_u32(&self, field_index: usize) -> u32 {
        read_u32(self.bytes, SUB_HEADER_OFFSET + field_index * 4)
    }

    /// `transform_tracks_header::num_segments`
    #[inline(always)]
    pub fn num_segments(&self) -> u32 {
        self.transform_header_u32(0)
    }
}

/// Offsets of the fields of `transform_tracks_header`, in units of `u32`.
pub(crate) mod transform_header_field {
    pub const NUM_SEGMENTS: usize = 0;
    pub const NUM_ANIMATED_VARIABLE_SUB_TRACKS: usize = 1;
    pub const NUM_ANIMATED_ROTATION_SUB_TRACKS: usize = 2;
    pub const NUM_ANIMATED_TRANSLATION_SUB_TRACKS: usize = 3;
    pub const NUM_ANIMATED_SCALE_SUB_TRACKS: usize = 4;
    pub const NUM_CONSTANT_ROTATION_SAMPLES: usize = 5;
    pub const NUM_CONSTANT_TRANSLATION_SAMPLES: usize = 6;
    pub const NUM_CONSTANT_SCALE_SAMPLES: usize = 7;
    pub const DATABASE_HEADER_OFFSET: usize = 8;
    pub const SEGMENT_HEADERS_OFFSET: usize = 9;
    pub const SUB_TRACK_TYPES_OFFSET: usize = 10;
    pub const CONSTANT_TRACK_DATA_OFFSET: usize = 11;
    pub const CLIP_RANGE_DATA_OFFSET: usize = 12;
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
