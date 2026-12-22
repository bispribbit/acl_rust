// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Database compression: port of `build_database`, `split_database_bulk_data` and
//! `strip_database_quality_tier` of `acl/compression/compress.h` and
//! `acl/compression/impl/compress.database.impl.h`.
//!
//! The Animation Compression Library is MIT licensed:
//! Copyright (c) 2020 Nicholas Frechette & Animation Compression Library contributors.
//!
//! The buffers are written byte for byte as the C++ library writes them, into zeroed memory, thus
//! the outputs (and their hashes) are identical.

use alloc::vec;
use alloc::vec::Vec;

use super::settings::CompressionDatabaseSettings;
use acl_core::bit_manip::count_set_bits;
use acl_core::compressed_database::{
    CompressedDatabase, CompressedDatabaseError, DATABASE_BULK_DATA_ALIGNMENT,
    DATABASE_CHUNK_DESCRIPTION_SIZE, DATABASE_CHUNK_HEADER_SIZE,
    DATABASE_CHUNK_SEGMENT_HEADER_SIZE, DATABASE_CLIP_METADATA_SIZE, DATABASE_HEADER_SIZE,
    DATABASE_RUNTIME_CLIP_HEADER_SIZE, DATABASE_RUNTIME_SEGMENT_HEADER_SIZE,
    TRACKS_DATABASE_HEADER_SIZE, database_header, read_u32,
};
use acl_core::compressed_tracks::{
    AlignedBuffer, CompressedTracks, NUM_SUB_TRACKS_PER_PACKED_ENTRY,
    OPTIONAL_METADATA_HEADER_SIZE, RAW_BUFFER_HEADER_SIZE, SEGMENT_HEADER_SIZE,
    STRIPPED_SEGMENT_HEADER_SIZE, SUB_HEADER_OFFSET, TRACKS_HEADER_SIZE,
    TRANSFORM_TRACKS_HEADER_SIZE, hash32,
};
use acl_core::types::{
    BufferTag, CompressedTracksVersion, INVALID_TRACK_INDEX, NUM_QUALITY_TIERS, QualityTier,
    TrackType,
};

/// `ptr_offset32` value of an invalid offset.
const INVALID_OFFSET: u32 = u32::MAX;
/// The padding that follows the last chunk of a tier, for unaligned SIMD loads.
const SIMD_PADDING: u32 = 15;
/// `sizeof(keyframe_stripping_metadata_t)`: the keyframe stripping related metadata information for
/// each keyframe, see [`KeyframeMetadata`].
const KEYFRAME_STRIPPING_METADATA_SIZE: u32 = 20;
/// `sizeof(frame_contributing_error)`, the ACL 2.0 metadata: the segment relative frame index and
/// its contributing error.
const FRAME_CONTRIBUTING_ERROR_SIZE: u32 = 8;

/// Byte offsets of the `tracks_header` fields from the start of the buffer.
mod tracks_header {
    pub const NUM_TRACKS: u32 = 16;
    pub const NUM_SAMPLES: u32 = 20;
    pub const MISC_PACKED: u32 = 28;
}

/// Byte offsets of the `transform_tracks_header` fields from the transform header.
mod transform_header {
    pub const NUM_SEGMENTS: u32 = 0;
    pub const NUM_ANIMATED_VARIABLE_SUB_TRACKS: u32 = 4;
    pub const NUM_ANIMATED_SCALE_SUB_TRACKS: u32 = 16;
    pub const DATABASE_HEADER_OFFSET: u32 = 32;
    pub const SEGMENT_HEADERS_OFFSET: u32 = 36;
    pub const SUB_TRACK_TYPES_OFFSET: u32 = 40;
    pub const CONSTANT_TRACK_DATA_OFFSET: u32 = 44;
    pub const CLIP_RANGE_DATA_OFFSET: u32 = 48;
}

/// Byte offsets of the `optional_metadata_header` fields.
mod metadata_header {
    pub const TRACK_LIST_NAME: u32 = 0;
    pub const TRACK_NAME_OFFSETS: u32 = 4;
    pub const PARENT_TRACK_INDICES: u32 = 8;
    pub const TRACK_DESCRIPTIONS: u32 = 12;
    pub const CONTRIBUTING_ERROR: u32 = 16;
}

/// The transform header starts after the raw buffer and tracks headers.
const TH: u32 = SUB_HEADER_OFFSET as u32;

/// `get_segment_start_indices`, as an absolute offset.
const SEGMENT_START_INDICES: u32 = TH + align_to(TRANSFORM_TRACKS_HEADER_SIZE as u32, 4);

const fn align_to(value: u32, alignment: u32) -> u32 {
    value.div_ceil(alignment) * alignment
}

fn rd(bytes: &[u8], offset: u32) -> u32 {
    read_u32(bytes, offset as usize)
}

fn put_u32(buffer: &mut [u8], offset: u32, value: u32) {
    let offset = offset as usize;
    if let Some(dst) = buffer.get_mut(offset..offset + 4) {
        dst.copy_from_slice(&value.to_le_bytes());
    }
}

fn put_u16(buffer: &mut [u8], offset: u32, value: u16) {
    let offset = offset as usize;
    if let Some(dst) = buffer.get_mut(offset..offset + 2) {
        dst.copy_from_slice(&value.to_le_bytes());
    }
}

/// `std::memcpy` between two buffers.
fn copy_bytes(dst: &mut [u8], dst_offset: u32, src: &[u8], src_offset: u32, size: u32) {
    let (dst_offset, src_offset, size) = (dst_offset as usize, src_offset as usize, size as usize);
    if let (Some(dst), Some(src)) = (
        dst.get_mut(dst_offset..dst_offset + size),
        src.get(src_offset..src_offset + size),
    ) {
        dst.copy_from_slice(src);
    }
}

/// `memcpy_bits`: copies bits in big-endian bit order, the other bits of `dest` are kept.
fn memcpy_bits(
    dest: &mut [u8],
    mut dest_bit_offset: u64,
    src: &[u8],
    mut src_bit_offset: u64,
    mut num_bits_to_copy: u64,
) {
    if num_bits_to_copy == 0 {
        return; // Nothing to copy
    }
    loop {
        let src_byte_offset = (src_bit_offset / 8) as usize;
        let src_byte_bit_offset = (src_bit_offset % 8) as u32;
        let dest_byte_offset = (dest_bit_offset / 8) as usize;
        let dest_byte_bit_offset = (dest_bit_offset % 8) as u32;

        // We'll copy only as many bits as there fits within 'dest' or as there are left
        let num_bits_dest_remain_in_byte = 8 - dest_byte_bit_offset;
        let num_bits_src_remain_in_byte = 8 - src_byte_bit_offset;
        let num_bits_copied =
            u64::from(num_bits_dest_remain_in_byte.min(num_bits_src_remain_in_byte))
                .min(num_bits_to_copy);
        let num_bits_copied_u32 = num_bits_copied as u32;

        // We'll shift and mask to retain the 'dest' bits prior to our offset and whatever remains after the copy
        let dest_byte_mask = !(0xFF_u32 >> dest_byte_bit_offset)
            | !(0xFF_u32 << (8 - num_bits_copied_u32 - dest_byte_bit_offset));
        let src_shift_offset = 8 - src_byte_bit_offset - num_bits_copied_u32;
        let src_byte_mask = 0xFF_u32 >> (8 - num_bits_copied_u32);
        let src_insert_shift_offset = 8 - num_bits_copied_u32 - dest_byte_bit_offset;

        let src_byte = u32::from(src.get(src_byte_offset).copied().unwrap_or(0));
        if let Some(dest_byte) = dest.get_mut(dest_byte_offset) {
            let partial_dest_value = u32::from(*dest_byte) & dest_byte_mask;
            let partial_src_value = (src_byte >> src_shift_offset) & src_byte_mask;
            *dest_byte =
                (partial_dest_value | (partial_src_value << src_insert_shift_offset)) as u8;
        }

        if num_bits_to_copy <= num_bits_copied {
            break; // Done
        }
        num_bits_to_copy -= num_bits_copied;
        dest_bit_offset += num_bits_copied;
        src_bit_offset += num_bits_copied;
    }
}

/// `bitset_set` on a 32 bit set: bit 0 is the most significant bit.
const fn bitset_set32(bitset: u32, bit_index: u32) -> u32 {
    bitset | (1 << (31 - bit_index))
}

/// Reads the layout of a transform `compressed_tracks` buffer, as the C++ header accessors do.
#[derive(Clone, Copy)]
struct TracksView<'a> {
    bytes: &'a [u8],
}

impl<'a> TracksView<'a> {
    const fn new(tracks: &CompressedTracks<'a>) -> Self {
        Self {
            bytes: tracks.as_bytes(),
        }
    }

    fn u32_at(&self, offset: u32) -> u32 {
        rd(self.bytes, offset)
    }

    fn th(&self, field: u32) -> u32 {
        self.u32_at(TH + field)
    }

    fn num_tracks(&self) -> u32 {
        self.u32_at(tracks_header::NUM_TRACKS)
    }

    fn num_samples(&self) -> u32 {
        self.u32_at(tracks_header::NUM_SAMPLES)
    }

    fn has_scale(&self) -> bool {
        self.u32_at(tracks_header::MISC_PACKED) & 1 != 0
    }

    fn num_segments(&self) -> u32 {
        self.th(transform_header::NUM_SEGMENTS)
    }

    fn has_multiple_segments(&self) -> bool {
        self.num_segments() > 1
    }

    fn segment_start_index(&self, segment_index: u32) -> u32 {
        self.u32_at(SEGMENT_START_INDICES + segment_index * 4)
    }

    /// `get_segment_headers`, as an absolute offset.
    fn segment_headers(&self) -> u32 {
        TH + self.th(transform_header::SEGMENT_HEADERS_OFFSET)
    }

    /// The absolute offset of a `segment_header` of a clip without stripped keyframes.
    fn segment_header(&self, segment_index: u32) -> u32 {
        self.segment_headers() + segment_index * SEGMENT_HEADER_SIZE as u32
    }

    /// `get_segment_range_data_size`
    fn segment_range_data_size(&self) -> u32 {
        if !self.has_multiple_segments() {
            return 0;
        }
        let tracks = CompressedTracks::new(self.bytes, false);
        let is_uniform_scale_variable = tracks.is_ok_and(|tracks| {
            tracks.track_type() == TrackType::Vqsf && tracks.scale_format().is_variable()
        });
        let mut num_range_components =
            6 * self.th(transform_header::NUM_ANIMATED_VARIABLE_SUB_TRACKS);
        if is_uniform_scale_variable {
            num_range_components -= 4 * self.th(transform_header::NUM_ANIMATED_SCALE_SUB_TRACKS);
        }
        num_range_components
    }

    /// `get_segment_data` of a segment header at an absolute offset: the absolute offsets of the
    /// format per track data, the range data and the animated data.
    fn segment_data(&self, segment_header: u32) -> (u32, u32, u32) {
        segment_data_offsets(
            self.u32_at(segment_header + 12),
            self.th(transform_header::NUM_ANIMATED_VARIABLE_SUB_TRACKS),
            self.segment_range_data_size(),
        )
    }

    /// The absolute offset of the `optional_metadata_header`.
    const fn metadata_header(&self) -> u32 {
        self.bytes.len() as u32 - OPTIONAL_METADATA_HEADER_SIZE as u32
    }

    fn metadata(&self, field: u32) -> u32 {
        self.u32_at(self.metadata_header() + field)
    }

    fn hash(&self) -> u32 {
        self.u32_at(4)
    }
}

/// `get_segment_data`: the absolute offsets of the format per track data, the range data and the
/// animated data of a segment whose data starts at `segment_data` (relative to the transform
/// header).
const fn segment_data_offsets(
    segment_data: u32,
    num_animated_variable_sub_tracks: u32,
    range_data_size: u32,
) -> (u32, u32, u32) {
    let format_per_track_data = TH + segment_data;
    let range_data = align_to(format_per_track_data + num_animated_variable_sub_tracks, 2);
    let animated_data = align_to(range_data + range_data_size, 4);
    (format_per_track_data, range_data, animated_data)
}

/// `keyframe_stripping_metadata_t`: keyframe stripping related metadata information for each
/// keyframe. Its last field, whether or not the keyframe is trivial, is not read here.
#[derive(Clone, Copy, Debug, Default)]
struct KeyframeMetadata {
    /// Clip relative keyframe index, from 0 to num clip keyframes
    keyframe_index: u32,
    /// Segment index this keyframe belongs to, from 0 to num clip segments
    segment_index: u32,
    /// In which order to strip keyframes, from 0 to num clip keyframes, `u32::MAX` if we cannot
    /// strip this keyframe
    stripping_index: u32,
    /// How much error remains if this keyframe is removed, inf if we cannot strip this keyframe
    stripping_error: f32,
}

/// `frame_tier_mapping`: a frame mapped to a tier.
#[derive(Clone, Copy, Debug)]
struct FrameTierMapping {
    /// The absolute offset of the animated data of the segment that contains this frame, in the
    /// input tracks.
    animated_data: u32,
    /// The index of the clip in the list of compressed tracks
    tracks_index: u32,
    segment_index: u32,
    /// Segment relative frame index
    segment_frame_index: u32,
    /// Size in bits of this frame
    frame_bit_size: u32,
    contributing_error: f32,
}

impl Default for FrameTierMapping {
    fn default() -> Self {
        Self {
            animated_data: 0,
            tracks_index: INVALID_TRACK_INDEX,
            segment_index: 0,
            segment_frame_index: 0,
            frame_bit_size: 0,
            contributing_error: 0.0,
        }
    }
}

/// `database_tier_mapping`
struct DatabaseTierMapping {
    /// Frames mapped to this tier
    frames: Vec<FrameTierMapping>,
}

/// `clip_contributing_error_t`
struct ClipContributingError {
    /// Keyframe stripping metadata, sorted in stripping order
    keyframe_metadata: Vec<KeyframeMetadata>,
    /// Number of keyframes already assigned
    num_assigned: u32,
    /// Number of keyframes in clip
    num_frames: u32,
}

/// `frame_assignment_context`
struct FrameAssignmentContext<'a, 'b> {
    compressed_tracks_list: &'b [CompressedTracks<'a>],
    /// 0 = high importance, 1 = medium importance, 2 = low importance
    mappings: [DatabaseTierMapping; NUM_QUALITY_TIERS],
    /// One instance per clip
    contributing_error_per_clip: Vec<ClipContributingError>,
}

/// Reads the keyframe stripping metadata of a clip, converting the ACL 2.0 metadata as the C++
/// code does.
fn read_keyframe_metadata(tracks: &CompressedTracks<'_>) -> Vec<KeyframeMetadata> {
    let view = TracksView::new(tracks);
    let num_samples = view.num_samples();
    let contributing_error = view.metadata(metadata_header::CONTRIBUTING_ERROR);

    if tracks.version() >= CompressedTracksVersion::V02_01_99_2 {
        return (0..num_samples)
            .map(|keyframe_index| {
                let entry = contributing_error + keyframe_index * KEYFRAME_STRIPPING_METADATA_SIZE;
                KeyframeMetadata {
                    keyframe_index: view.u32_at(entry),
                    segment_index: view.u32_at(entry + 4),
                    stripping_index: view.u32_at(entry + 8),
                    stripping_error: f32::from_bits(view.u32_at(entry + 12)),
                }
            })
            .collect();
    }

    // Old versions do not have the keyframe stripping metadata, allocate and populate
    let mut keyframe_metadata = vec![KeyframeMetadata::default(); num_samples as usize];
    let has_multiple_segments = view.has_multiple_segments();
    let num_segments = if has_multiple_segments {
        view.num_segments()
    } else {
        1
    };

    for segment_index in 0..num_segments {
        let segment_start_frame_index = if has_multiple_segments {
            view.segment_start_index(segment_index)
        } else {
            0
        };

        let num_segment_frames = if num_segments == 1 {
            num_samples // Only one segment, it has every frame
        } else if segment_index + 1 == num_segments {
            num_samples - view.segment_start_index(segment_index) // Last segment has the remaining frames
        } else {
            view.segment_start_index(segment_index + 1) - view.segment_start_index(segment_index)
        };

        for segment_keyframe_index in 0..num_segment_frames {
            let clip_keyframe_index = segment_start_frame_index + segment_keyframe_index;
            let entry = contributing_error + clip_keyframe_index * FRAME_CONTRIBUTING_ERROR_SIZE;
            if let Some(metadata) = keyframe_metadata.get_mut(clip_keyframe_index as usize) {
                // As in C++, the segment index is not set and remains zero
                metadata.keyframe_index = segment_start_frame_index + view.u32_at(entry);
                metadata.stripping_index = 0; // Calculated below
                metadata.stripping_error = f32::from_bits(view.u32_at(entry + 4));
            }
        }
    }

    // Sort by contributing error
    // It isn't fully accurate but the original sort order has been lost and we cannot recover it
    keyframe_metadata.sort_by(|lhs, rhs| lhs.stripping_error.total_cmp(&rhs.stripping_error));

    // Populate our stripping order
    for (clip_keyframe_index, metadata) in keyframe_metadata.iter_mut().enumerate() {
        metadata.stripping_index = clip_keyframe_index as u32;
    }
    keyframe_metadata
}

impl<'a, 'b> FrameAssignmentContext<'a, 'b> {
    fn new(compressed_tracks_list: &'b [CompressedTracks<'a>]) -> Self {
        // Setup our error metadata to make iterating on it easier and track what has been assigned
        let contributing_error_per_clip = compressed_tracks_list
            .iter()
            .map(|tracks| ClipContributingError {
                keyframe_metadata: read_keyframe_metadata(tracks),
                num_assigned: 0,
                num_frames: tracks.num_samples_per_track(),
            })
            .collect();
        let mapping = || DatabaseTierMapping { frames: Vec::new() };
        Self {
            compressed_tracks_list,
            mappings: [mapping(), mapping(), mapping()],
            contributing_error_per_clip,
        }
    }

    /// `get_tier_mapping`: the frames mapped to a tier.
    const fn tier_mapping(&self, tier: QualityTier) -> &DatabaseTierMapping {
        match tier {
            QualityTier::HighestImportance => &self.mappings[0],
            QualityTier::MediumImportance => &self.mappings[1],
            QualityTier::LowestImportance => &self.mappings[2],
        }
    }

    /// `get_tier_mapping`
    const fn tier_mapping_mut(
        mappings: &mut [DatabaseTierMapping; NUM_QUALITY_TIERS],
        tier: QualityTier,
    ) -> &mut DatabaseTierMapping {
        match tier {
            QualityTier::HighestImportance => &mut mappings[0],
            QualityTier::MediumImportance => &mut mappings[1],
            QualityTier::LowestImportance => &mut mappings[2],
        }
    }

    /// `set_tier_num_frames`: how many frames
    /// [`assign_frames_to_tiers`](Self::assign_frames_to_tiers) moves to a tier.
    fn set_tier_num_frames(&mut self, tier: QualityTier, num_frames: u32) {
        let mapping = Self::tier_mapping_mut(&mut self.mappings, tier);
        debug_assert!(mapping.frames.is_empty(), "Tier already setup");
        mapping.frames = vec![FrameTierMapping::default(); num_frames as usize];
    }

    /// `assign_frames_to_tier`: maps the frames that contribute the least to the error, among the
    /// ones that are not assigned yet, to a tier.
    fn assign_frames_to_tier(&mut self, tier: QualityTier) {
        let num_frames = self.tier_mapping(tier).frames.len();

        // Iterate until we've fully assigned every frame we can to this tier
        for assigned_frame_count in 0..num_frames {
            let mut best_mapping = FrameTierMapping {
                contributing_error: f32::INFINITY,
                ..FrameTierMapping::default()
            };

            // Iterate over every clip and find the one with the frame that has the lowest contributing error to assign to this tier
            for (list_index, tracks) in self.compressed_tracks_list.iter().enumerate() {
                let view = TracksView::new(tracks);
                let Some(clip_error) = self.contributing_error_per_clip.get(list_index) else {
                    continue;
                };
                if clip_error.num_assigned >= clip_error.num_frames {
                    continue; // Every keyframe has been stripped from this clip
                }
                let Some(next_keyframe_to_strip) = clip_error
                    .keyframe_metadata
                    .get(clip_error.num_assigned as usize)
                    .copied()
                else {
                    continue;
                };

                // TODO: When we populate our tiers, we should strip and ignore the trivial
                // keyframes that come first in the strip order

                // High importance frames can always be moved since they end up in our compressed tracks
                if next_keyframe_to_strip.stripping_error < best_mapping.contributing_error
                    || tier == QualityTier::HighestImportance
                {
                    // This frame has a lower error, use it
                    let segment_index = next_keyframe_to_strip.segment_index;
                    let segment_header = view.segment_header(segment_index);
                    let (_, _, animated_data) = view.segment_data(segment_header);
                    let segment_start_frame_index = if view.has_multiple_segments() {
                        view.segment_start_index(segment_index)
                    } else {
                        0
                    };

                    best_mapping = FrameTierMapping {
                        animated_data,
                        tracks_index: list_index as u32,
                        segment_index,
                        frame_bit_size: view.u32_at(segment_header),
                        segment_frame_index: next_keyframe_to_strip
                            .keyframe_index
                            .wrapping_sub(segment_start_frame_index),
                        contributing_error: next_keyframe_to_strip.stripping_error,
                    };
                }
            }

            debug_assert!(
                tier == QualityTier::HighestImportance
                    || best_mapping.contributing_error.is_finite(),
                "Error should be finite"
            );

            // Assigned our mapping
            if let Some(frame) = Self::tier_mapping_mut(&mut self.mappings, tier)
                .frames
                .get_mut(assigned_frame_count)
            {
                *frame = best_mapping;
            }

            // Mark it as being assigned so we don't try to use it again
            if let Some(clip_error) = self
                .contributing_error_per_clip
                .get_mut(best_mapping.tracks_index as usize)
            {
                clip_error.num_assigned += 1;
            }
        }

        // Once we have assigned every frame we could to this tier, sort them by clip, by segment, then by segment frame index
        // Each frame is assigned once: the keys are unique and the order does not depend on the sort algorithm
        Self::tier_mapping_mut(&mut self.mappings, tier)
            .frames
            .sort_unstable_by_key(|frame| {
                (
                    frame.tracks_index,
                    frame.segment_index,
                    frame.segment_frame_index,
                )
            });
    }

    /// `assign_frames_to_tiers`: assigns every frame, from the lowest importance tier to the
    /// highest one.
    fn assign_frames_to_tiers(&mut self) {
        // Assign frames to our lowest importance tier first
        self.assign_frames_to_tier(QualityTier::LowestImportance);
        // Assign frames to our medium importance tier next
        self.assign_frames_to_tier(QualityTier::MediumImportance);
        // Then our high importance tier
        self.assign_frames_to_tier(QualityTier::HighestImportance);

        // Sanity check that everything has been assigned
        debug_assert!(
            self.contributing_error_per_clip
                .iter()
                .all(|clip_error| clip_error.num_assigned == clip_error.num_frames),
            "Every frame should have been assigned"
        );
    }
}

/// `calculate_num_frames`: the number of frames of all the clips.
fn calculate_num_frames(compressed_tracks_list: &[CompressedTracks<'_>]) -> u32 {
    compressed_tracks_list
        .iter()
        .map(CompressedTracks::num_samples_per_track)
        .sum()
}

/// `calculate_num_movable_frames`: the number of frames that can move to the database.
fn calculate_num_movable_frames(compressed_tracks_list: &[CompressedTracks<'_>]) -> u32 {
    compressed_tracks_list
        .iter()
        .map(|tracks| {
            // A frame is movable if it isn't the first or last frame of a segment
            // If we have more than 1 frame, we can remove 2 frames per segment
            // We know that the only way to get a segment with 1 frame is if the whole clip contains
            // a single frame and thus has one segment
            // If we have 0 or 1 frame, none are movable
            let num_samples = tracks.num_samples_per_track();
            if num_samples >= 2 {
                num_samples.wrapping_sub(tracks.num_segments() * 2)
            } else {
                0
            }
        })
        .sum()
}

/// `calculate_num_segments`: the number of segments of all the clips.
fn calculate_num_segments(tracks_list: &[TracksView<'_>]) -> u32 {
    tracks_list.iter().map(TracksView::num_segments).sum()
}

/// `get_metadata_track_list_name_size` and its siblings: the size of a metadata entry is the
/// distance to the next entry present.
fn metadata_entry_size(view: &TracksView<'_>, field: u32) -> u32 {
    let offset = view.metadata(field);
    if offset == INVALID_OFFSET {
        return 0;
    }
    let mut next_field = field + 4;
    while next_field <= metadata_header::CONTRIBUTING_ERROR {
        let next_offset = view.metadata(next_field);
        if next_offset != INVALID_OFFSET {
            return next_offset - offset;
        }
        next_field += 4;
    }
    // Expected metadata to be present
    u32::MAX
}

/// `build_sample_indices(tier_mapping, tracks_index, segment_index)`: a bit set of which frames of
/// a segment are present in a tier.
fn build_sample_indices(
    tier_mapping: &DatabaseTierMapping,
    tracks_index: u32,
    segment_index: u32,
) -> u32 {
    // TODO: Binary search our first entry and bail out once done?
    tier_mapping
        .frames
        .iter()
        .filter(|frame| frame.tracks_index == tracks_index && frame.segment_index == segment_index)
        .fold(0, |sample_indices, frame| {
            bitset_set32(sample_indices, frame.segment_frame_index)
        })
}

/// `find_segment_frames`: the frames of a segment, which follow each other in the sorted tier.
fn find_segment_frames(
    tier_mapping: &DatabaseTierMapping,
    tracks_index: u32,
    segment_index: u32,
) -> &[FrameTierMapping] {
    let is_segment_frame = |frame: &FrameTierMapping| {
        frame.tracks_index == tracks_index && frame.segment_index == segment_index
    };
    let Some(first) = tier_mapping.frames.iter().position(is_segment_frame) else {
        return &[]; // This segment doesn't contain any frames
    };
    // Found our first frame, count how many we have
    let tail = tier_mapping.frames.get(first..).unwrap_or_default();
    let num_segment_frames = tail
        .iter()
        .position(|frame| !is_segment_frame(frame))
        .unwrap_or(tail.len());
    tail.get(..num_segment_frames).unwrap_or_default()
}

/// `calculate_segment_animated_data_bit_size`: the number of bits contained in the segment animated
/// data.
fn calculate_segment_animated_data_bit_size(frames: &[FrameTierMapping]) -> u32 {
    // Every frame in a segment has the same size
    frames
        .first()
        .map_or(0, |frame| frame.frame_bit_size * frames.len() as u32)
}

/// `build_sample_indices(frames, num_frames)`: a bit set of which frames are present in this
/// segment.
fn build_frame_sample_indices(frames: &[FrameTierMapping]) -> u32 {
    frames.iter().fold(0, |sample_indices, frame| {
        bitset_set32(sample_indices, frame.segment_frame_index)
    })
}

/// `write_tier_segment_data`: copies the frames of a segment from the input tracks to the bulk
/// data, one after the other without padding between them. Returns the number of bytes written.
fn write_tier_segment_data(
    frames: &[FrameTierMapping],
    input_tracks: &[CompressedTracks<'_>],
    bulk_data: &mut [u8],
    out_segment_data: u32,
) -> u32 {
    let mut num_bits_written = 0_u64;
    for frame in frames {
        let Some(tracks) = input_tracks.get(frame.tracks_index as usize) else {
            continue;
        };
        let frame_bit_offset = frame.segment_frame_index * frame.frame_bit_size;
        memcpy_bits(
            bulk_data,
            u64::from(out_segment_data) * 8 + num_bits_written,
            tracks.as_bytes(),
            u64::from(frame.animated_data) * 8 + u64::from(frame_bit_offset),
            u64::from(frame.frame_bit_size),
        );
        num_bits_written += u64::from(frame.frame_bit_size);
    }
    num_bits_written.div_ceil(8) as u32
}

/// `rewrite_segment_headers`: writes the segment headers of the new compressed tracks, with the
/// frames that remain in the highest importance tier.
fn rewrite_segment_headers(
    tier_mapping: &DatabaseTierMapping,
    tracks_index: u32,
    input: &TracksView<'_>,
    segment_data_base_offset: u32,
    buffer: &mut [u8],
    out_headers: u32,
) {
    let mut segment_data_offset = segment_data_base_offset;
    for segment_index in 0..input.num_segments() {
        let input_header = input.segment_header(segment_index);
        let out_header = out_headers + segment_index * STRIPPED_SEGMENT_HEADER_SIZE as u32;
        let animated_pose_bit_size = input.u32_at(input_header);
        let sample_indices = build_sample_indices(tier_mapping, tracks_index, segment_index);

        // The fields of `stripped_segment_header_t`: the bit sizes of the animated pose, rotations,
        // and translations, the segment data offset, and the bit set of which sample indices are
        // stored in this clip (database tier 0)
        put_u32(buffer, out_header, animated_pose_bit_size);
        put_u32(buffer, out_header + 4, input.u32_at(input_header + 4));
        put_u32(buffer, out_header + 8, input.u32_at(input_header + 8));
        put_u32(buffer, out_header + 12, segment_data_offset);
        put_u32(buffer, out_header + 16, sample_indices);

        let (format_per_track_data, range_data, animated_data) = input.segment_data(input_header);

        // Range data, whether present or not, follows the per track metadata, use it to calculate our size
        let format_per_track_data_size = range_data - format_per_track_data;
        // Animated data follows the range data (present or not), use it to calculate our size
        let range_data_size = animated_data - range_data;

        let num_animated_frames = count_set_bits(sample_indices);
        let animated_data_num_bits = num_animated_frames * animated_pose_bit_size;
        let animated_data_size = animated_data_num_bits.div_ceil(8);

        segment_data_offset += format_per_track_data_size; // Format per track data

        // TODO: Alignment only necessary with 16bit per component (segment constant tracks), need to fix scalar decoding path
        segment_data_offset = align_to(segment_data_offset, 2); // Align range data
        segment_data_offset += range_data_size; // Range data

        // TODO: Variable bit rate doesn't need alignment
        segment_data_offset = align_to(segment_data_offset, 4); // Align animated data
        segment_data_offset += animated_data_size; // Animated data
    }
}

/// `rewrite_segment_data`: writes the segment data of the new compressed tracks, where only the
/// frames of the highest importance tier remain.
fn rewrite_segment_data(
    tier_mapping: &DatabaseTierMapping,
    tracks_index: u32,
    input: &TracksView<'_>,
    buffer: &mut [u8],
    out_headers: u32,
) {
    let num_animated_variable_sub_tracks =
        input.th(transform_header::NUM_ANIMATED_VARIABLE_SUB_TRACKS);
    let range_data_size_raw = input.segment_range_data_size();

    for segment_index in 0..input.num_segments() {
        let (input_format_per_track_data, input_range_data, input_animated_data) =
            input.segment_data(input.segment_header(segment_index));

        let out_header = out_headers + segment_index * STRIPPED_SEGMENT_HEADER_SIZE as u32;
        let (output_format_per_track_data, output_range_data, output_animated_data) =
            segment_data_offsets(
                rd(buffer, out_header + 12),
                num_animated_variable_sub_tracks,
                range_data_size_raw,
            );

        // Range data, whether present or not, follows the per track metadata, use it to calculate our size
        let format_per_track_data_size = input_range_data - input_format_per_track_data;
        // Animated data follows the range data (present or not), use it to calculate our size
        let range_data_size = input_animated_data - input_range_data;

        // Copy our per track metadata, it does not change
        copy_bytes(
            buffer,
            output_format_per_track_data,
            input.bytes,
            input_format_per_track_data,
            format_per_track_data_size,
        );

        // Copy our range data whether it is present or not, it does not change
        copy_bytes(
            buffer,
            output_range_data,
            input.bytes,
            input_range_data,
            range_data_size,
        );

        // Populate our new animated data from our sorted frame mapping data
        let mut output_animated_bit_offset = 0_u64;
        for frame in tier_mapping.frames.iter().filter(|frame| {
            frame.tracks_index == tracks_index && frame.segment_index == segment_index
        }) {
            // Append this frame
            let input_animated_bit_offset = frame.segment_frame_index * frame.frame_bit_size;
            memcpy_bits(
                buffer,
                u64::from(output_animated_data) * 8 + output_animated_bit_offset,
                input.bytes,
                u64::from(input_animated_data) * 8 + u64::from(input_animated_bit_offset),
                u64::from(frame.frame_bit_size),
            );
            output_animated_bit_offset += u64::from(frame.frame_bit_size);
        }
    }
}

/// `build_compressed_tracks`: the new compressed tracks with the high importance tier data.
fn build_compressed_tracks(context: &FrameAssignmentContext<'_, '_>) -> Vec<AlignedBuffer> {
    let tier_mapping = context.tier_mapping(QualityTier::HighestImportance);
    let mut clip_header_offset = 0_u32;
    let mut out_compressed_tracks = Vec::with_capacity(context.compressed_tracks_list.len());

    for (list_index, input_tracks) in context.compressed_tracks_list.iter().enumerate() {
        let list_index = list_index as u32;
        let input = TracksView::new(input_tracks);
        let num_segments = input.num_segments();
        let num_sub_tracks_per_bone = if input.has_scale() { 3 } else { 2 };

        // Calculate how many sub-track packed entries we have
        // Each sub-track is 2 bits packed within a 32 bit entry
        // For each sub-track type, we round up to simplify bookkeeping
        // For example, if we have 3 tracks made up of rotation/translation we'll have one entry for each with unused padding
        // All rotation types come first, followed by all translation types, and with scale types at the end when present
        let num_sub_track_entries =
            input.num_tracks().div_ceil(NUM_SUB_TRACKS_PER_PACKED_ENTRY) * num_sub_tracks_per_bone;
        let packed_sub_track_buffer_size = num_sub_track_entries * 4;

        // Adding an extra index at the end to delimit things, the index is always invalid: 0xFFFFFFFF
        let segment_start_indices_size = if num_segments > 1 {
            4 * (num_segments + 1)
        } else {
            0
        };
        let segment_headers_size = STRIPPED_SEGMENT_HEADER_SIZE as u32 * num_segments;

        // Range data follows constant data, use that to calculate our size
        let input_constant_track_data = input.th(transform_header::CONSTANT_TRACK_DATA_OFFSET);
        let input_clip_range_data = input.th(transform_header::CLIP_RANGE_DATA_OFFSET);
        let constant_data_size = input_clip_range_data - input_constant_track_data;

        // The data from our first segment follows the clip range data, use that to calculate our size
        let clip_range_data_size =
            input.u32_at(input.segment_header(0) + 12) - input_clip_range_data;

        // Calculate the new size of our clip
        let mut buffer_size = 0;

        // Per clip data
        buffer_size += RAW_BUFFER_HEADER_SIZE as u32; // Header
        buffer_size += TRACKS_HEADER_SIZE as u32; // Header
        buffer_size += TRANSFORM_TRACKS_HEADER_SIZE as u32; // Header

        buffer_size = align_to(buffer_size, 4); // Align segment start indices
        buffer_size += segment_start_indices_size; // Segment start indices
        buffer_size = align_to(buffer_size, 4); // Align segment headers
        buffer_size += segment_headers_size; // Segment headers

        buffer_size = align_to(buffer_size, 4); // Align database header
        buffer_size += TRACKS_DATABASE_HEADER_SIZE; // Database header

        buffer_size = align_to(buffer_size, 4); // Align sub-track types
        buffer_size += packed_sub_track_buffer_size; // Packed sub-track types sorted by type
        buffer_size = align_to(buffer_size, 4); // Align constant track data
        buffer_size += constant_data_size; // Constant track data
        buffer_size = align_to(buffer_size, 4); // Align range data
        buffer_size += clip_range_data_size; // Range data

        let mut num_remaining_keyframes = 0;

        // Per segment data
        for segment_index in 0..num_segments {
            let segment_header = input.segment_header(segment_index);
            let (format_per_track_data, range_data, animated_data) =
                input.segment_data(segment_header);

            // Range data, whether present or not, follows the per track metadata, use it to calculate our size
            let format_per_track_data_size = range_data - format_per_track_data;
            // Animated data follows the range data (present or not), use it to calculate our size
            let range_data_size = animated_data - range_data;

            buffer_size += format_per_track_data_size; // Format per track data

            // TODO: Alignment only necessary with 16bit per component (segment constant tracks), need to fix scalar decoding path
            buffer_size = align_to(buffer_size, 2); // Align range data
            buffer_size += range_data_size; // Range data

            // Check our data mapping to find our how many frames we'll retain
            let sample_indices = build_sample_indices(tier_mapping, list_index, segment_index);
            let num_animated_frames = count_set_bits(sample_indices);
            let animated_data_size =
                (num_animated_frames * input.u32_at(segment_header)).div_ceil(8);

            num_remaining_keyframes += num_animated_frames;

            // TODO: Variable bit rate doesn't need alignment
            buffer_size = align_to(buffer_size, 4); // Align animated data
            buffer_size += animated_data_size; // Animated track data
        }

        let num_stripped_keyframes = input.num_samples() - num_remaining_keyframes;

        // Optional metadata
        let metadata_start_offset = align_to(buffer_size, 4);
        let metadata_track_list_name_size =
            metadata_entry_size(&input, metadata_header::TRACK_LIST_NAME);
        let metadata_track_names_size =
            metadata_entry_size(&input, metadata_header::TRACK_NAME_OFFSETS);
        let metadata_parent_track_indices_size =
            metadata_entry_size(&input, metadata_header::PARENT_TRACK_INDICES);
        let metadata_track_descriptions_size =
            metadata_entry_size(&input, metadata_header::TRACK_DESCRIPTIONS);
        let metadata_contributing_error_size = 0; // We'll strip it!

        let mut metadata_size = 0;
        metadata_size += metadata_track_list_name_size;
        metadata_size = align_to(metadata_size, 4);
        metadata_size += metadata_track_names_size;
        metadata_size = align_to(metadata_size, 4);
        metadata_size += metadata_parent_track_indices_size;
        metadata_size = align_to(metadata_size, 4);
        metadata_size += metadata_track_descriptions_size;
        metadata_size = align_to(metadata_size, 4);
        metadata_size += metadata_contributing_error_size;

        if metadata_size != 0 {
            buffer_size = align_to(buffer_size, 4);
            buffer_size += metadata_size;

            buffer_size = align_to(buffer_size, 4);
            buffer_size += OPTIONAL_METADATA_HEADER_SIZE as u32;
        } else {
            buffer_size += 15; // Ensure we have sufficient padding for unaligned 16 byte loads
        }

        // Allocate our new buffer
        let mut buffer = vec![0_u8; buffer_size as usize];

        // Copy our header and update the parts that change
        copy_bytes(
            &mut buffer,
            RAW_BUFFER_HEADER_SIZE as u32,
            input.bytes,
            RAW_BUFFER_HEADER_SIZE as u32,
            TRACKS_HEADER_SIZE as u32,
        );
        let mut misc_packed = rd(&buffer, tracks_header::MISC_PACKED);
        misc_packed |= 1 << 8; // set_has_database(true)
        misc_packed = (misc_packed & !(1 << 10)) | (u32::from(num_stripped_keyframes != 0) << 10);
        misc_packed = (misc_packed & !(1 << 31)) | (u32::from(metadata_size != 0) << 31);
        put_u32(&mut buffer, tracks_header::MISC_PACKED, misc_packed);

        // Copy our header and update the parts that change
        copy_bytes(
            &mut buffer,
            TH,
            input.bytes,
            TH,
            TRANSFORM_TRACKS_HEADER_SIZE as u32,
        );

        // Relative to the start of our transform_tracks_header
        let segment_start_indices_offset = align_to(TRANSFORM_TRACKS_HEADER_SIZE as u32, 4);
        let database_header_offset =
            align_to(segment_start_indices_offset + segment_start_indices_size, 4);
        let segment_headers_offset =
            align_to(database_header_offset + TRACKS_DATABASE_HEADER_SIZE, 4);
        let sub_track_types_offset = align_to(segment_headers_offset + segment_headers_size, 4);
        let constant_track_data_offset =
            align_to(sub_track_types_offset + packed_sub_track_buffer_size, 4);
        let clip_range_data_offset = align_to(constant_track_data_offset + constant_data_size, 4);
        put_u32(
            &mut buffer,
            TH + transform_header::DATABASE_HEADER_OFFSET,
            database_header_offset,
        );
        put_u32(
            &mut buffer,
            TH + transform_header::SEGMENT_HEADERS_OFFSET,
            segment_headers_offset,
        );
        put_u32(
            &mut buffer,
            TH + transform_header::SUB_TRACK_TYPES_OFFSET,
            sub_track_types_offset,
        );
        put_u32(
            &mut buffer,
            TH + transform_header::CONSTANT_TRACK_DATA_OFFSET,
            constant_track_data_offset,
        );
        put_u32(
            &mut buffer,
            TH + transform_header::CLIP_RANGE_DATA_OFFSET,
            clip_range_data_offset,
        );

        // Copy our segment start indices, they do not change
        if input.has_multiple_segments() {
            copy_bytes(
                &mut buffer,
                TH + segment_start_indices_offset,
                input.bytes,
                SEGMENT_START_INDICES,
                segment_start_indices_size,
            );
        }

        // Setup our database header: the offset of the runtime clip header to update when we stream
        // in/out
        put_u32(&mut buffer, TH + database_header_offset, clip_header_offset);

        // Update our clip header offset
        // In the runtime data, each clip header is followed by one header per segment of the clip
        clip_header_offset += DATABASE_RUNTIME_CLIP_HEADER_SIZE;
        clip_header_offset += DATABASE_RUNTIME_SEGMENT_HEADER_SIZE * num_segments;

        // Write our new segment headers
        let segment_data_base_offset = clip_range_data_offset + clip_range_data_size;
        rewrite_segment_headers(
            tier_mapping,
            list_index,
            &input,
            segment_data_base_offset,
            &mut buffer,
            TH + segment_headers_offset,
        );

        // Copy our sub-track types, they do not change
        copy_bytes(
            &mut buffer,
            TH + sub_track_types_offset,
            input.bytes,
            TH + input.th(transform_header::SUB_TRACK_TYPES_OFFSET),
            packed_sub_track_buffer_size,
        );

        // Copy our constant track data, it does not change
        copy_bytes(
            &mut buffer,
            TH + constant_track_data_offset,
            input.bytes,
            TH + input_constant_track_data,
            constant_data_size,
        );

        // Copy our clip range data, it does not change
        copy_bytes(
            &mut buffer,
            TH + clip_range_data_offset,
            input.bytes,
            TH + input_clip_range_data,
            clip_range_data_size,
        );

        // Write our new segment data
        rewrite_segment_data(
            tier_mapping,
            list_index,
            &input,
            &mut buffer,
            TH + segment_headers_offset,
        );

        if metadata_size != 0 {
            let metadata_header = buffer_size - OPTIONAL_METADATA_HEADER_SIZE as u32;
            // Relative to the start of our compressed_tracks
            let mut metadata_offset = metadata_start_offset;

            // Setup our metadata offsets, then copy our metadata, it does not change
            let entries = [
                (
                    metadata_header::TRACK_LIST_NAME,
                    metadata_track_list_name_size,
                ),
                (
                    metadata_header::TRACK_NAME_OFFSETS,
                    metadata_track_names_size,
                ),
                (
                    metadata_header::PARENT_TRACK_INDICES,
                    metadata_parent_track_indices_size,
                ),
                (
                    metadata_header::TRACK_DESCRIPTIONS,
                    metadata_track_descriptions_size,
                ),
            ];
            for (field, size) in entries {
                if size != 0 {
                    put_u32(&mut buffer, metadata_header + field, metadata_offset);
                    copy_bytes(
                        &mut buffer,
                        metadata_offset,
                        input.bytes,
                        input.metadata(field),
                        size,
                    );
                    metadata_offset += size;
                } else {
                    put_u32(&mut buffer, metadata_header + field, INVALID_OFFSET);
                }
            }

            // Strip the contributing error data, no longer needed
            put_u32(
                &mut buffer,
                metadata_header + metadata_header::CONTRIBUTING_ERROR,
                INVALID_OFFSET,
            );

            debug_assert!(
                metadata_offset - metadata_start_offset == metadata_size,
                "Unexpected metadata size"
            );
        }

        // Finish the compressed tracks raw buffer header
        put_u32(&mut buffer, 0, buffer_size);
        let hash = hash32(buffer.get(RAW_BUFFER_HEADER_SIZE..).unwrap_or_default()); // Hash everything but the raw buffer header
        put_u32(&mut buffer, 4, hash);

        out_compressed_tracks.push(AlignedBuffer::from_bytes(&buffer));
    }
    out_compressed_tracks
}

/// `write_database_clip_metadata`: writes the hash of each clip and the offset of its runtime clip
/// header. Returns the number of clips written.
///
/// Without a buffer, nothing is written: this counts the clips to calculate the database size.
fn write_database_clip_metadata(
    db_compressed_tracks_list: &[TracksView<'_>],
    buffer: Option<(&mut [u8], u32)>,
) -> u32 {
    let num_tracks = db_compressed_tracks_list.len() as u32;
    let Some((buffer, clip_metadatas)) = buffer else {
        return num_tracks; // Nothing to write
    };

    let mut clip_header_offset = 0;
    for (tracks_index, tracks) in db_compressed_tracks_list.iter().enumerate() {
        let clip_metadata = clip_metadatas + tracks_index as u32 * DATABASE_CLIP_METADATA_SIZE;
        put_u32(buffer, clip_metadata, tracks.hash());
        put_u32(buffer, clip_metadata + 4, clip_header_offset);
        clip_header_offset += DATABASE_RUNTIME_CLIP_HEADER_SIZE
            + DATABASE_RUNTIME_SEGMENT_HEADER_SIZE * tracks.num_segments();
    }
    num_tracks
}

/// `write_database_chunk_descriptions`: writes the size and the bulk data offset of each chunk of a
/// tier. Returns the number of chunks written.
///
/// Without a buffer, nothing is written: this finds our chunk limits.
fn write_database_chunk_descriptions(
    context: &FrameAssignmentContext<'_, '_>,
    settings: &CompressionDatabaseSettings,
    tier: QualityTier,
    buffer: Option<(&mut [u8], u32)>,
) -> u32 {
    debug_assert!(
        tier != QualityTier::HighestImportance,
        "No chunks for the high importance tier"
    );
    let tier_mapping = context.tier_mapping(tier);
    if tier_mapping.frames.is_empty() {
        return 0; // No data
    }

    let max_chunk_size = settings.max_chunk_size;
    let mut buffer = buffer;

    let mut bulk_data_offset = 0;
    let mut chunk_size = DATABASE_CHUNK_HEADER_SIZE;
    let mut num_chunks = 0;

    for (tracks_index, tracks) in context.compressed_tracks_list.iter().enumerate() {
        for segment_index in 0..tracks.num_segments() {
            let segment_frames =
                find_segment_frames(tier_mapping, tracks_index as u32, segment_index);
            let segment_data_bit_size = calculate_segment_animated_data_bit_size(segment_frames);
            let segment_data_size = segment_data_bit_size.div_ceil(8);
            debug_assert!(
                segment_data_size + SIMD_PADDING + DATABASE_CHUNK_SEGMENT_HEADER_SIZE
                    <= max_chunk_size,
                "Segment is larger than our max chunk size"
            );

            let new_chunk_size =
                chunk_size + segment_data_size + SIMD_PADDING + DATABASE_CHUNK_SEGMENT_HEADER_SIZE;
            if new_chunk_size >= max_chunk_size {
                // Chunk is full, write it out and start a new one
                if let Some((buffer, chunk_descriptions)) = buffer.as_mut() {
                    let chunk_description =
                        *chunk_descriptions + num_chunks * DATABASE_CHUNK_DESCRIPTION_SIZE;
                    put_u32(buffer, chunk_description, max_chunk_size);
                    put_u32(buffer, chunk_description + 4, bulk_data_offset);
                }

                bulk_data_offset += max_chunk_size;
                chunk_size = DATABASE_CHUNK_HEADER_SIZE;
                num_chunks += 1;
            }

            chunk_size += segment_data_size + DATABASE_CHUNK_SEGMENT_HEADER_SIZE;
            debug_assert!(
                chunk_size <= max_chunk_size,
                "Expected a valid chunk size, segment is larger than max chunk size?"
            );
        }
    }

    // If we have leftover data, finalize our last chunk
    // Because of this, it might end up being larger than the max chunk size which is fine since we can't split a segment over two chunks
    if chunk_size != DATABASE_CHUNK_HEADER_SIZE {
        if let Some((buffer, chunk_descriptions)) = buffer.as_mut() {
            let chunk_description =
                *chunk_descriptions + num_chunks * DATABASE_CHUNK_DESCRIPTION_SIZE;
            put_u32(buffer, chunk_description, chunk_size + SIMD_PADDING); // Last chunk needs padding
            put_u32(buffer, chunk_description + 4, bulk_data_offset);
        }
        num_chunks += 1;
    }

    num_chunks
}

/// `write_database_bulk_data`: returns the size of the bulk data.
///
/// `bulk_data` is the database buffer and the absolute offset of the bulk data of the tier. Without
/// it, nothing is written: this only calculates the size.
///
/// Each chunk starts with a header for itself and one header per segment it contains. Segments
/// might belong to different clips within the same chunk. The actual sample data follows
/// afterwards.
fn write_database_bulk_data(
    context: &FrameAssignmentContext<'_, '_>,
    settings: &CompressionDatabaseSettings,
    tier: QualityTier,
    db_compressed_tracks_list: &[TracksView<'_>],
    bulk_data: Option<(&mut [u8], u32)>,
) -> u32 {
    debug_assert!(
        tier != QualityTier::HighestImportance,
        "No bulk data for the high importance tier"
    );
    let tier_mapping = context.tier_mapping(tier);
    if tier_mapping.frames.is_empty() {
        return 0; // No data
    }

    let max_chunk_size = settings.max_chunk_size;
    let mut bulk_data = bulk_data;

    // The absolute offset of the current chunk header in the buffer
    let mut chunk_header = 0;

    let mut bulk_data_offset = 0;
    let mut chunk_sample_data_offset = 0;
    let mut chunk_size = DATABASE_CHUNK_HEADER_SIZE;
    let mut chunk_index = 0;

    let mut clip_header_offset = 0;

    if let Some((buffer, bulk_data_start)) = bulk_data.as_mut() {
        // Setup our chunk headers: the chunk index, its size, and its number of segments
        chunk_header = *bulk_data_start;
        put_u32(buffer, chunk_header, chunk_index);
        put_u32(buffer, chunk_header + 4, 0);
        put_u32(buffer, chunk_header + 8, 0);
    }

    // We first iterate to find our chunk delimitations and write our headers
    for (tracks_index, tracks) in db_compressed_tracks_list.iter().enumerate() {
        let mut segment_header_offset = clip_header_offset + DATABASE_RUNTIME_CLIP_HEADER_SIZE;

        for segment_index in 0..tracks.num_segments() {
            let segment_frames =
                find_segment_frames(tier_mapping, tracks_index as u32, segment_index);
            let segment_data_bit_size = calculate_segment_animated_data_bit_size(segment_frames);
            let segment_data_size = segment_data_bit_size.div_ceil(8);
            debug_assert!(
                segment_data_size + SIMD_PADDING + DATABASE_CHUNK_SEGMENT_HEADER_SIZE
                    <= max_chunk_size,
                "Segment is larger than our max chunk size"
            );

            let new_chunk_size =
                chunk_size + segment_data_size + SIMD_PADDING + DATABASE_CHUNK_SEGMENT_HEADER_SIZE;
            if new_chunk_size >= max_chunk_size {
                // Finalize our chunk header
                if let Some((buffer, _)) = bulk_data.as_mut() {
                    put_u32(buffer, chunk_header + 4, max_chunk_size);
                }

                // Chunk is full, start a new one
                bulk_data_offset += max_chunk_size;
                chunk_sample_data_offset = 0;
                chunk_size = DATABASE_CHUNK_HEADER_SIZE;
                chunk_index += 1;

                // Setup our chunk headers
                if let Some((buffer, bulk_data_start)) = bulk_data.as_mut() {
                    chunk_header = *bulk_data_start + bulk_data_offset;
                    put_u32(buffer, chunk_header, chunk_index);
                    put_u32(buffer, chunk_header + 4, 0);
                    put_u32(buffer, chunk_header + 8, 0);
                }
            }

            if let Some((buffer, _)) = bulk_data.as_mut() {
                // TODO: Should we skip segments with no data?

                // Update our chunk headers
                let num_chunk_segments = rd(buffer, chunk_header + 8);
                let segment_chunk_header = chunk_header
                    + DATABASE_CHUNK_HEADER_SIZE
                    + num_chunk_segments * DATABASE_CHUNK_SEGMENT_HEADER_SIZE;
                put_u32(buffer, segment_chunk_header, tracks.hash());
                put_u32(
                    buffer,
                    segment_chunk_header + 4,
                    build_frame_sample_indices(segment_frames),
                );
                // Relative to start of sample data for now
                put_u32(buffer, segment_chunk_header + 8, chunk_sample_data_offset);
                put_u32(buffer, segment_chunk_header + 12, clip_header_offset);
                put_u32(buffer, segment_chunk_header + 16, segment_header_offset);

                put_u32(buffer, chunk_header + 8, num_chunk_segments + 1);
            }

            chunk_size += segment_data_size + DATABASE_CHUNK_SEGMENT_HEADER_SIZE;
            chunk_sample_data_offset += segment_data_size;
            segment_header_offset += DATABASE_RUNTIME_SEGMENT_HEADER_SIZE;

            debug_assert!(
                chunk_size <= max_chunk_size,
                "Expected a valid chunk size, segment is larger than max chunk size?"
            );
        }

        clip_header_offset = segment_header_offset;
    }

    // If we have leftover data, finalize our last chunk
    // Because of this, it might end up being larger than the max chunk size which is fine since we can't split a segment over two chunks
    if chunk_size != DATABASE_CHUNK_HEADER_SIZE {
        chunk_size += SIMD_PADDING; // Last chunk needs padding

        if let Some((buffer, _)) = bulk_data.as_mut() {
            // Finalize our chunk header
            put_u32(buffer, chunk_header + 4, chunk_size);
        }

        bulk_data_offset += chunk_size;
    }

    // Now that our chunk headers are written, write our sample data
    if let Some((buffer, bulk_data_start)) = bulk_data {
        // Reset our header pointers
        let mut chunk_header = bulk_data_start;
        let mut chunk_segment_index = 0;

        for (tracks_index, tracks) in db_compressed_tracks_list.iter().enumerate() {
            for segment_index in 0..tracks.num_segments() {
                let segment_frames =
                    find_segment_frames(tier_mapping, tracks_index as u32, segment_index);
                let segment_data_bit_size =
                    calculate_segment_animated_data_bit_size(segment_frames);
                let segment_data_size = segment_data_bit_size.div_ceil(8);

                if chunk_segment_index >= rd(buffer, chunk_header + 8) {
                    // We hit the next chunk, update our pointers
                    chunk_header += rd(buffer, chunk_header + 4);
                    chunk_segment_index = 0;
                }

                // Calculate the finale offset for our chunk's data relative to the bulk data start and the final header size
                let chunk_data_offset = chunk_header - bulk_data_start;
                let chunk_header_size = DATABASE_CHUNK_HEADER_SIZE
                    + rd(buffer, chunk_header + 8) * DATABASE_CHUNK_SEGMENT_HEADER_SIZE;

                // Update the sample offset from being relative to the start of the sample data to the start of the bulk data
                let segment_chunk_header = chunk_header
                    + DATABASE_CHUNK_HEADER_SIZE
                    + chunk_segment_index * DATABASE_CHUNK_SEGMENT_HEADER_SIZE;
                let samples_offset =
                    chunk_data_offset + chunk_header_size + rd(buffer, segment_chunk_header + 8);
                put_u32(buffer, segment_chunk_header + 8, samples_offset);

                let size = write_tier_segment_data(
                    segment_frames,
                    context.compressed_tracks_list,
                    buffer,
                    bulk_data_start + samples_offset,
                );
                debug_assert!(size == segment_data_size, "Unexpected segment data size");

                chunk_segment_index += 1;
            }
        }
    }

    bulk_data_offset
}

/// `build_compressed_database`: the database with the lower tier data.
fn build_compressed_database(
    context: &FrameAssignmentContext<'_, '_>,
    settings: &CompressionDatabaseSettings,
    db_compressed_tracks_list: &[TracksView<'_>],
) -> AlignedBuffer {
    // Find our chunk limits and calculate our database size
    let num_tracks = write_database_clip_metadata(db_compressed_tracks_list, None);
    let num_segments = calculate_num_segments(db_compressed_tracks_list);
    let num_medium_chunks =
        write_database_chunk_descriptions(context, settings, QualityTier::MediumImportance, None);
    let num_low_chunks =
        write_database_chunk_descriptions(context, settings, QualityTier::LowestImportance, None);

    // Pad medium tier bulk data to ensure alignment since the lowest tier follows
    let bulk_data_medium_size = write_database_bulk_data(
        context,
        settings,
        QualityTier::MediumImportance,
        db_compressed_tracks_list,
        None,
    );
    let aligned_bulk_data_medium_size =
        align_to(bulk_data_medium_size, DATABASE_BULK_DATA_ALIGNMENT);

    // No need to pad lowest tier since it is last
    let bulk_data_low_size = write_database_bulk_data(
        context,
        settings,
        QualityTier::LowestImportance,
        db_compressed_tracks_list,
        None,
    );

    let layout = DatabaseLayout::new(
        num_medium_chunks,
        num_low_chunks,
        num_tracks,
        aligned_bulk_data_medium_size,
        bulk_data_low_size,
    );
    let mut buffer = vec![0_u8; layout.database_buffer_size as usize];

    // Write our header
    let db_header = RAW_BUFFER_HEADER_SIZE as u32;
    put_u32(
        &mut buffer,
        db_header + database_header::TAG as u32,
        BufferTag::CompressedDatabase as u32,
    );
    put_u16(
        &mut buffer,
        db_header + database_header::VERSION as u32,
        CompressedTracksVersion::LATEST.0,
    );
    let header_u32 = |buffer: &mut [u8], field: usize, value: u32| {
        put_u32(buffer, db_header + field as u32, value);
    };
    header_u32(&mut buffer, database_header::NUM_CHUNKS, num_medium_chunks);
    header_u32(&mut buffer, database_header::NUM_CHUNKS + 4, num_low_chunks);
    header_u32(
        &mut buffer,
        database_header::MAX_CHUNK_SIZE,
        settings.max_chunk_size,
    );
    header_u32(&mut buffer, database_header::NUM_CLIPS, num_tracks);
    header_u32(&mut buffer, database_header::NUM_SEGMENTS, num_segments);
    header_u32(
        &mut buffer,
        database_header::BULK_DATA_SIZE,
        aligned_bulk_data_medium_size,
    );
    header_u32(
        &mut buffer,
        database_header::BULK_DATA_SIZE + 4,
        bulk_data_low_size,
    );
    // Data is always inline when compressing
    put_u16(
        &mut buffer,
        db_header + database_header::MISC_PACKED as u32,
        1,
    );
    layout.write_offsets(&mut buffer);

    // Write our chunk descriptions
    let num_written_medium_chunks = write_database_chunk_descriptions(
        context,
        settings,
        QualityTier::MediumImportance,
        Some((&mut buffer, layout.chunk_descriptions_medium)),
    );
    debug_assert!(
        num_written_medium_chunks == num_medium_chunks,
        "Unexpected amount of data written"
    );

    let num_written_low_chunks = write_database_chunk_descriptions(
        context,
        settings,
        QualityTier::LowestImportance,
        Some((&mut buffer, layout.chunk_descriptions_low)),
    );
    debug_assert!(
        num_written_low_chunks == num_low_chunks,
        "Unexpected amount of data written"
    );

    // Write our clip metadata
    let num_written_tracks = write_database_clip_metadata(
        db_compressed_tracks_list,
        Some((&mut buffer, layout.clip_metadata)),
    );
    debug_assert!(
        num_written_tracks == num_tracks,
        "Unexpected amount of data written"
    );

    // Write our bulk data
    let written_bulk_data_medium_size = write_database_bulk_data(
        context,
        settings,
        QualityTier::MediumImportance,
        db_compressed_tracks_list,
        Some((&mut buffer, layout.bulk_data_medium)),
    );
    debug_assert!(
        written_bulk_data_medium_size == bulk_data_medium_size,
        "Unexpected amount of data written"
    );
    let bulk_data_medium_hash = hash32(slice(
        &buffer,
        layout.bulk_data_medium,
        aligned_bulk_data_medium_size,
    ));
    header_u32(
        &mut buffer,
        database_header::BULK_DATA_HASH,
        bulk_data_medium_hash,
    );

    let written_bulk_data_low_size = write_database_bulk_data(
        context,
        settings,
        QualityTier::LowestImportance,
        db_compressed_tracks_list,
        Some((&mut buffer, layout.bulk_data_low)),
    );
    debug_assert!(
        written_bulk_data_low_size == bulk_data_low_size,
        "Unexpected amount of data written"
    );
    let bulk_data_low_hash = hash32(slice(&buffer, layout.bulk_data_low, bulk_data_low_size));
    header_u32(
        &mut buffer,
        database_header::BULK_DATA_HASH + 4,
        bulk_data_low_hash,
    );

    // Make sure nobody overwrote our padding (contained in last chunk if we have data)
    debug_assert!(
        bulk_data_low_size == 0
            || buffer
                .iter()
                .rev()
                .take(SIMD_PADDING as usize)
                .all(|&padding| padding == 0),
        "Padding was overwritten"
    );

    finish_database(buffer)
}

/// The byte layout of a database buffer (the offsets are absolute). The bulk data sizes are already
/// padded for alignment.
struct DatabaseLayout {
    chunk_descriptions_medium: u32,
    chunk_descriptions_low: u32,
    clip_metadata: u32,
    bulk_data_medium: u32,
    bulk_data_low: u32,
    bulk_data_medium_size: u32,
    bulk_data_low_size: u32,
    database_buffer_size: u32,
}

impl DatabaseLayout {
    /// The sizes and offsets that `build_compressed_database` and `strip_database_quality_tier`
    /// compute.
    const fn new(
        num_medium_chunks: u32,
        num_low_chunks: u32,
        num_tracks: u32,
        bulk_data_medium_size: u32,
        bulk_data_low_size: u32,
    ) -> Self {
        let mut database_buffer_size = 0;
        database_buffer_size += RAW_BUFFER_HEADER_SIZE as u32; // Header
        database_buffer_size += DATABASE_HEADER_SIZE; // Header

        database_buffer_size = align_to(database_buffer_size, 4); // Align chunk descriptions
        let chunk_descriptions_medium = database_buffer_size;
        database_buffer_size += num_medium_chunks * DATABASE_CHUNK_DESCRIPTION_SIZE; // Chunk descriptions

        database_buffer_size = align_to(database_buffer_size, 4); // Align chunk descriptions
        let chunk_descriptions_low = database_buffer_size;
        database_buffer_size += num_low_chunks * DATABASE_CHUNK_DESCRIPTION_SIZE; // Chunk descriptions

        database_buffer_size = align_to(database_buffer_size, 4); // Align clip hashes
        let clip_metadata = database_buffer_size;
        database_buffer_size += num_tracks * DATABASE_CLIP_METADATA_SIZE; // Clip metadata

        database_buffer_size = align_to(database_buffer_size, DATABASE_BULK_DATA_ALIGNMENT); // Align bulk data
        let bulk_data_medium = database_buffer_size;
        database_buffer_size += bulk_data_medium_size; // Bulk data
        let bulk_data_low = database_buffer_size;
        database_buffer_size += bulk_data_low_size; // Bulk data

        Self {
            chunk_descriptions_medium,
            chunk_descriptions_low,
            clip_metadata,
            bulk_data_medium,
            bulk_data_low,
            bulk_data_medium_size,
            bulk_data_low_size,
            database_buffer_size,
        }
    }

    /// Writes the clip metadata and bulk data offsets of the header, relative to the header.
    fn write_offsets(&self, buffer: &mut [u8]) {
        let db_header = RAW_BUFFER_HEADER_SIZE as u32;
        put_u32(
            buffer,
            db_header + database_header::CLIP_METADATA_OFFSET as u32,
            self.clip_metadata - db_header,
        );
        let bulk_data_offset = |offset: u32, size: u32| {
            if size != 0 {
                offset - db_header
            } else {
                INVALID_OFFSET
            }
        };
        put_u32(
            buffer,
            db_header + database_header::BULK_DATA_OFFSET as u32,
            bulk_data_offset(self.bulk_data_medium, self.bulk_data_medium_size),
        );
        put_u32(
            buffer,
            db_header + database_header::BULK_DATA_OFFSET as u32 + 4,
            bulk_data_offset(self.bulk_data_low, self.bulk_data_low_size),
        );
    }
}

fn slice(buffer: &[u8], offset: u32, size: u32) -> &[u8] {
    buffer
        .get(offset as usize..(offset + size) as usize)
        .unwrap_or_default()
}

/// Finishes the raw buffer header of a database: its size and its hash.
fn finish_database(mut buffer: Vec<u8>) -> AlignedBuffer {
    let size = buffer.len() as u32;
    put_u32(&mut buffer, 0, size);
    let hash = hash32(buffer.get(RAW_BUFFER_HEADER_SIZE..).unwrap_or_default()); // Hash everything but the raw buffer header
    put_u32(&mut buffer, 4, hash);
    AlignedBuffer::from_bytes(&buffer)
}

/// The output of [`build_database`].
#[derive(Clone)]
pub struct DatabaseBuild {
    /// The new compressed tracks, in the order of the input, which keep only their highest tier
    /// keyframes and are bound to the database.
    pub tracks: Vec<AlignedBuffer>,
    /// The database, with its bulk data inline.
    pub database: AlignedBuffer,
}

/// `build_database`: moves the least important keyframes of compressed track lists into a
/// database with a medium and a lowest importance tier.
///
/// Takes a list of compressed track instances that contain the contributing error metadata and uses
/// their data to build a new database instance. Each compressed track instance will be duplicated
/// and split between a new instance and the database.
///
/// The input tracks must be transform tracks compressed with database support
/// (`enable_database_support`), thus with contributing error metadata.
///
/// The settings give the proportions of the frames that move to each tier. Only movable frames can
/// end up in the database: a frame is movable if it isn't the first or last frame of its segment.
///
/// # Errors
/// The C++ error message when the settings or the inputs are not valid.
pub fn build_database(
    settings: &CompressionDatabaseSettings,
    compressed_tracks_list: &[CompressedTracks<'_>],
) -> Result<DatabaseBuild, &'static str> {
    // Validate everything and early out if something isn't right
    if settings.is_valid().is_err() {
        return Err("Compression database settings are invalid");
    }

    if compressed_tracks_list.is_empty() {
        return Err("No compressed track list provided");
    }

    for tracks in compressed_tracks_list {
        if CompressedTracks::new(tracks.as_bytes(), false).is_err() {
            return Err("Compressed track instance is invalid");
        }
        if tracks.has_database() {
            return Err("Compressed track instance is already bound to a database");
        }
        if tracks.has_stripped_keyframes() {
            return Err("Compressed track instance has keyframes stripped");
        }
        if !tracks.has_metadata() {
            return Err("Compressed track instance does not contain any metadata");
        }
        if TracksView::new(tracks).metadata(metadata_header::CONTRIBUTING_ERROR) == INVALID_OFFSET {
            return Err("Compressed track instance does not contain contributing error metadata");
        }
    }

    // Calculate how many frames are movable to the database
    // A frame is movable if it isn't the first or last frame of a segment
    let num_frames = calculate_num_frames(compressed_tracks_list);
    if num_frames == 0 {
        return Err("All compressed track lists are empty");
    }

    let num_movable_frames = calculate_num_movable_frames(compressed_tracks_list);
    debug_assert!(
        num_movable_frames < num_frames,
        "Cannot move out more frames than we have"
    );

    // Calculate how many frames we'll move to every tier
    let num_low_importance_frames = num_movable_frames
        .min((settings.low_importance_tier_proportion * num_frames as f32) as u32);
    let num_medium_importance_frames = (num_movable_frames - num_low_importance_frames)
        .min((settings.medium_importance_tier_proportion * num_frames as f32) as u32);
    debug_assert!(
        num_low_importance_frames + num_medium_importance_frames <= num_movable_frames,
        "Cannot move out more frames than we have"
    );

    // Non-movable frames end up being high importance and remain in the compressed clip
    let num_high_importance_frames =
        num_frames - num_medium_importance_frames - num_low_importance_frames;

    let mut context = FrameAssignmentContext::new(compressed_tracks_list);
    context.set_tier_num_frames(QualityTier::HighestImportance, num_high_importance_frames);
    context.set_tier_num_frames(QualityTier::MediumImportance, num_medium_importance_frames);
    context.set_tier_num_frames(QualityTier::LowestImportance, num_low_importance_frames);

    // Assign every frame to its tier
    context.assign_frames_to_tiers();

    // Build our new compressed track instances with the high importance tier data
    let tracks = build_compressed_tracks(&context);
    debug_assert!(
        tracks
            .iter()
            .all(|tracks| CompressedTracks::new(tracks.as_bytes(), true).is_ok()),
        "Failed to build compressed tracks"
    );

    // Build our database with the lower tier data
    let views: Vec<TracksView<'_>> = tracks
        .iter()
        .map(|buffer| TracksView {
            bytes: buffer.as_bytes(),
        })
        .collect();
    let database = build_compressed_database(&context, settings, &views);
    debug_assert!(
        CompressedDatabase::new(database.as_bytes(), true).is_ok(),
        "Failed to build compressed database"
    );

    Ok(DatabaseBuild { tracks, database })
}

/// The output of [`split_database_bulk_data`].
#[derive(Clone)]
pub struct SplitDatabase {
    /// The database without its bulk data.
    pub database: AlignedBuffer,
    /// The bulk data of the medium importance tier, empty when the tier is empty.
    pub bulk_data_medium: AlignedBuffer,
    /// The bulk data of the lowest importance tier, empty when the tier is empty.
    pub bulk_data_low: AlignedBuffer,
}

/// `split_database_bulk_data`: moves the bulk data of a database out into its own buffers, to
/// stream it.
///
/// Takes a compressed database with inline bulk data and duplicates it into a new database instance
/// where the bulk data lives in separate buffers.
///
/// # Errors
/// When the database is not valid or its bulk data is not inline.
pub fn split_database_bulk_data(
    database: &CompressedDatabase<'_>,
) -> Result<SplitDatabase, &'static str> {
    CompressedDatabase::new(database.as_bytes(), true).map_err(CompressedDatabaseError::as_str)?;

    if !database.is_bulk_data_inline() {
        return Err("Bulk data is not inline in source database");
    }

    let total_size = database.total_size();
    let bulk_data_medium_size = database.bulk_data_size(QualityTier::MediumImportance);
    let bulk_data_low_size = database.bulk_data_size(QualityTier::LowestImportance);
    let db_size = total_size - bulk_data_medium_size - bulk_data_low_size;

    // Allocate and setup our new database
    let mut buffer = database
        .as_bytes()
        .get(..db_size as usize)
        .unwrap_or_default()
        .to_vec();

    let db_header = RAW_BUFFER_HEADER_SIZE as u32;
    put_u32(
        &mut buffer,
        db_header + database_header::BULK_DATA_OFFSET as u32,
        INVALID_OFFSET,
    );
    put_u32(
        &mut buffer,
        db_header + database_header::BULK_DATA_OFFSET as u32 + 4,
        INVALID_OFFSET,
    );
    let misc_offset = db_header + database_header::MISC_PACKED as u32;
    let misc_packed = rd(&buffer, misc_offset) as u16;
    put_u16(&mut buffer, misc_offset, misc_packed & !1); // set_is_bulk_data_inline(false)

    let split_database = finish_database(buffer);
    debug_assert!(
        CompressedDatabase::new(split_database.as_bytes(), true).is_ok(),
        "Failed to split database"
    );

    // Allocate and setup our new bulk data
    let bulk_data = |tier| AlignedBuffer::from_bytes(database.bulk_data(tier).unwrap_or_default());
    let bulk_data_medium = bulk_data(QualityTier::MediumImportance);
    let bulk_data_low = bulk_data(QualityTier::LowestImportance);

    debug_assert!(
        hash32(bulk_data_medium.as_bytes())
            == database.bulk_data_hash(QualityTier::MediumImportance),
        "Bulk data hash mismatch"
    );
    debug_assert!(
        hash32(bulk_data_low.as_bytes()) == database.bulk_data_hash(QualityTier::LowestImportance),
        "Bulk data hash mismatch"
    );

    Ok(SplitDatabase {
        database: split_database,
        bulk_data_medium,
        bulk_data_low,
    })
}

/// `strip_database_quality_tier`: removes the keyframes of a tier from a database.
///
/// Takes a compressed database and strips the specified quality tier from it. The database is
/// duplicated including its remaining bulk data (if inline). Only the medium/lowest tiers can be
/// stripped.
///
/// # Errors
/// When the database is not valid, the tier is the highest tier, or the tier is empty.
pub fn strip_database_quality_tier(
    database: &CompressedDatabase<'_>,
    tier: QualityTier,
) -> Result<AlignedBuffer, &'static str> {
    CompressedDatabase::new(database.as_bytes(), true).map_err(CompressedDatabaseError::as_str)?;

    let Some(tier_index) = tier.database_tier_index() else {
        return Err(
            "The database does not contain data for the high importance tier, it lives inside compressed_tracks",
        );
    };

    if !database.has_bulk_data(tier) {
        return Err("Cannot strip an empty quality tier");
    }

    let is_bulk_data_inline = database.is_bulk_data_inline();
    let keeps_medium = tier != QualityTier::MediumImportance;
    let keeps_low = tier != QualityTier::LowestImportance;
    let num_medium_chunks = if keeps_medium {
        database.num_chunks(QualityTier::MediumImportance)
    } else {
        0
    };
    let num_low_chunks = if keeps_low {
        database.num_chunks(QualityTier::LowestImportance)
    } else {
        0
    };
    let num_tracks = database.num_clips();

    // Bulk data sizes are already padded for alignment
    let bulk_data_medium_size = if keeps_medium {
        database.bulk_data_size(QualityTier::MediumImportance)
    } else {
        0
    };
    let bulk_data_low_size = if keeps_low {
        database.bulk_data_size(QualityTier::LowestImportance)
    } else {
        0
    };

    let layout = DatabaseLayout::new(
        num_medium_chunks,
        num_low_chunks,
        num_tracks,
        bulk_data_medium_size,
        bulk_data_low_size,
    );

    // Allocate and setup our new database
    let mut buffer = vec![0_u8; layout.database_buffer_size as usize];
    let db_header = RAW_BUFFER_HEADER_SIZE as u32;

    // Copy our header
    copy_bytes(
        &mut buffer,
        db_header,
        database.as_bytes(),
        db_header,
        DATABASE_HEADER_SIZE,
    );
    layout.write_offsets(&mut buffer);

    // Zero out our stripped tier
    let tier_field = |field: usize| db_header + field as u32 + tier_index as u32 * 4;
    put_u32(&mut buffer, tier_field(database_header::NUM_CHUNKS), 0);
    put_u32(&mut buffer, tier_field(database_header::BULK_DATA_SIZE), 0);
    put_u32(
        &mut buffer,
        tier_field(database_header::BULK_DATA_OFFSET),
        INVALID_OFFSET,
    );
    put_u32(
        &mut buffer,
        tier_field(database_header::BULK_DATA_HASH),
        hash32(&[]),
    );

    // Copy our chunk descriptions
    let src_header = db_header as usize;
    if keeps_medium {
        copy_bytes(
            &mut buffer,
            layout.chunk_descriptions_medium,
            database.as_bytes(),
            (src_header + database.chunk_descriptions_offset(0)) as u32,
            num_medium_chunks * DATABASE_CHUNK_DESCRIPTION_SIZE,
        );
    } else if keeps_low {
        copy_bytes(
            &mut buffer,
            layout.chunk_descriptions_low,
            database.as_bytes(),
            (src_header + database.chunk_descriptions_offset(1)) as u32,
            num_low_chunks * DATABASE_CHUNK_DESCRIPTION_SIZE,
        );
    }

    // Copy our clip metadata
    copy_bytes(
        &mut buffer,
        layout.clip_metadata,
        database.as_bytes(),
        db_header + database.header_u32(database_header::CLIP_METADATA_OFFSET),
        num_tracks * DATABASE_CLIP_METADATA_SIZE,
    );

    // Copy our bulk data
    if is_bulk_data_inline {
        // Copy the remaining bulk data
        if keeps_medium {
            let src = database
                .bulk_data(QualityTier::MediumImportance)
                .unwrap_or_default();
            copy_bytes(
                &mut buffer,
                layout.bulk_data_medium,
                src,
                0,
                bulk_data_medium_size,
            );
        } else if keeps_low {
            let src = database
                .bulk_data(QualityTier::LowestImportance)
                .unwrap_or_default();
            copy_bytes(
                &mut buffer,
                layout.bulk_data_low,
                src,
                0,
                bulk_data_low_size,
            );
        }
    }

    let stripped_database = finish_database(buffer);
    debug_assert!(
        CompressedDatabase::new(stripped_database.as_bytes(), true).is_ok(),
        "Failed to strip database"
    );
    Ok(stripped_database)
}
