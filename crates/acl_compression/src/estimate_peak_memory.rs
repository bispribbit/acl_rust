// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! `estimate_compression_peak_memory_usage`: port of `acl/compression/compression_memory_desc.h`,
//! `impl/estimate_peak_memory.scalar.h` and `impl/estimate_peak_memory.transform.h`.
//!
//! As in C++, the estimate follows the allocations of compression, phase by phase. The buffers of
//! the Rust compression differ from the C++ ones (for instance the bit rate search caches each
//! runtime transform as an `Xform` and grows some vectors as it pushes), thus the estimate counts
//! the Rust buffers and its values differ from the C++ values. When you change an allocation of
//! compression, update this file: the tests in `tests/estimate_peak_memory.rs` measure the real
//! peak memory usage.

use core::mem::size_of;

use super::clip_context::{
    KeyframeStrippingMetadata, RigidShellMetadata, SegmentContext, TransformMetadata,
    TransformRange, TransformStreams,
};
use super::metric::TransformBase;
use super::metric::{Xform, find_base_scale, select};
use super::settings::{AdditiveClipFormat, CompressionSettings, TransformSpace};
use super::topology::{ClipTopology, TransformTopology};
use super::track::{Track, TrackDesc};
use super::track_array::TrackArray;
use super::transform_passes::SegmentingSettings;
use acl_core::math::{Vector4f, Vqvf};
use acl_core::{SampleLoopingPolicy, TrackType};

/// `k_unknown_hierarchy_depth`: the value of [`CompressionMemoryDesc::max_hierarchy_depth`] when
/// the depth is not known.
pub const UNKNOWN_HIERARCHY_DEPTH: u32 = u32::MAX;

/// `compression_memory_desc_t`: the size of a track list (and its base) without its samples.
///
/// [`estimate_compression_peak_memory_usage_from_desc`] uses it to estimate the memory that
/// compression needs before the tracks are loaded. For example, a scheduler can fill it from the
/// metadata of an asset.
///
/// Except for `total_name_length`, the default value of each optional member gives the largest
/// estimate. A value that is closer to the real track list gives a smaller estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompressionMemoryDesc {
    /// The type of the tracks (scalar or transform).
    pub track_type: TrackType,
    /// The number of tracks.
    pub num_tracks: u32,
    /// The number of samples of each track.
    pub num_samples_per_track: u32,
    /// Optional: the looping policy of the tracks. With the `Clamp` policy, the looping
    /// optimization can remove the last sample.
    pub looping_policy: SampleLoopingPolicy,
    /// Optional: the space of the transform tracks, see [`TransformSpace`].
    pub transform_space: TransformSpace,
    /// Optional: the largest number of ancestors of a transform (a root transform has a depth of
    /// 0). With [`UNKNOWN_HIERARCHY_DEPTH`], the estimate uses a single chain of transforms: some
    /// buffers then grow with the square of the number of transforms.
    pub max_hierarchy_depth: u32,
    /// Optional: the sum of the lengths of the track list name and of the track names, in bytes
    /// and without the null terminators. Compression uses it only when the metadata settings
    /// include the names: then set it, the default value of 0 does not include the names in the
    /// estimate.
    pub total_name_length: u32,
    /// Optional: the format of the base of transform tracks, see [`TransformBase`]. The tracks have
    /// no base with `AdditiveClipFormat::None`.
    pub base_format: AdditiveClipFormat,
    /// Optional: the number of tracks of the base.
    pub num_base_tracks: u32,
    /// Optional: the number of samples of each track of the base.
    pub num_base_samples_per_track: u32,
    /// Optional: whether or not the scale of the base is not uniform. With `vqsf` tracks, a base
    /// with a uniform scale lets compression use smaller transforms.
    pub base_has_non_uniform_scale: bool,
}

impl Default for CompressionMemoryDesc {
    fn default() -> Self {
        Self {
            track_type: TrackType::Vqvf,
            num_tracks: 0,
            num_samples_per_track: 0,
            looping_policy: SampleLoopingPolicy::Clamp,
            transform_space: TransformSpace::Local,
            max_hierarchy_depth: UNKNOWN_HIERARCHY_DEPTH,
            total_name_length: 0,
            base_format: AdditiveClipFormat::None,
            num_base_tracks: 0,
            num_base_samples_per_track: 0,
            base_has_non_uniform_scale: true,
        }
    }
}

impl CompressionMemoryDesc {
    /// `make_compression_memory_desc`: the description of a track list and its base.
    pub fn from_track_list(track_list: &TrackArray, transform_base: &TransformBase) -> Self {
        let is_transform = track_list.is_empty() || track_list.track_type().is_transform();
        let mut desc = Self {
            track_type: if track_list.is_empty() {
                TrackType::Vqvf
            } else {
                track_list.track_type()
            },
            num_tracks: track_list.num_tracks(),
            num_samples_per_track: track_list.num_samples_per_track(),
            looping_policy: track_list.looping_policy(),
            total_name_length: track_list.name().len() as u32
                + track_list
                    .tracks()
                    .iter()
                    .map(|track| track.name().len() as u32)
                    .sum::<u32>(),
            ..Self::default()
        };
        if !is_transform {
            return desc;
        }
        desc.transform_space = track_list.transform_space();
        desc.max_hierarchy_depth = find_max_hierarchy_depth(track_list);
        if let Some(base_tracks) = transform_base.tracks
            && transform_base.format != AdditiveClipFormat::None
            && !base_tracks.is_empty()
        {
            desc.base_format = transform_base.format;
            desc.num_base_tracks = base_tracks.num_tracks();
            desc.num_base_samples_per_track = base_tracks.num_samples_per_track();
            // Only 'vqsf' tracks use the scale of the base to select their runtime transforms
            if desc.track_type == TrackType::Vqsf {
                desc.base_has_non_uniform_scale = find_base_scale(base_tracks).1;
            }
        }
        desc
    }
}

/// `estimate_compression_peak_memory_usage`: an estimate of the peak memory usage of
/// [`compress_track_list`](super::compress_track_list) in bytes.
///
/// The value is the largest sum of the sizes of the live allocations that compression requests
/// from the global allocator. It does not include the overhead of the allocator or the input
/// tracks. Use it to limit how many compressions run in parallel and reduce the memory pressure.
/// The function does not allocate memory and its cost is low compared to compression.
///
/// Before compression, the estimate cannot know which tracks are constant or default. It assumes
/// that each track is animated, thus the value is usually larger than the real peak memory usage.
/// A clip with many constant tracks uses less memory.
///
/// The function reads the sizes, the hierarchy and the names of the tracks, not their samples.
/// It returns 0 when compression fails before it allocates its buffers.
pub fn estimate_compression_peak_memory_usage(
    track_list: &TrackArray,
    settings: &CompressionSettings,
) -> usize {
    // Compression fails before it allocates its buffers
    if track_list.is_valid().is_err() {
        return 0;
    }
    estimate_compression_peak_memory_usage_from_desc(
        &CompressionMemoryDesc::from_track_list(track_list, &TransformBase::default()),
        settings,
    )
}

/// `estimate_compression_peak_memory_usage` with a `transform_base_desc_t`: an estimate of the
/// peak memory usage of [`compress_track_list_with_base`](super::compress_track_list_with_base)
/// in bytes, see [`estimate_compression_peak_memory_usage`].
///
/// It returns 0 when compression fails before it allocates its buffers, for instance with scalar
/// tracks.
pub fn estimate_compression_peak_memory_usage_with_base(
    track_list: &TrackArray,
    settings: &CompressionSettings,
    transform_base: &TransformBase,
) -> usize {
    // Compression fails before it allocates its buffers
    if track_list.is_valid().is_err() {
        return 0;
    }
    if !track_list.is_empty() && !track_list.track_type().is_transform() {
        return 0;
    }
    if transform_base
        .is_valid(track_list.transform_space())
        .is_err()
    {
        return 0;
    }
    estimate_compression_peak_memory_usage_from_desc(
        &CompressionMemoryDesc::from_track_list(track_list, transform_base),
        settings,
    )
}

/// `estimate_compression_peak_memory_usage` with a `compression_memory_desc_t`.
///
/// An estimate of the peak memory usage of compression in bytes, without the tracks: use it before
/// you load them. See [`estimate_compression_peak_memory_usage`].
pub fn estimate_compression_peak_memory_usage_from_desc(
    desc: &CompressionMemoryDesc,
    settings: &CompressionSettings,
) -> usize {
    if desc.track_type.is_transform() {
        estimate_transform_compression_peak_memory_usage(desc, settings)
    } else {
        estimate_scalar_compression_peak_memory_usage(desc, settings)
    }
}

/// `find_max_hierarchy_depth`: the largest number of ancestors of a transform (a root transform
/// has a depth of 0). The walk stops after `num_transforms` steps when the hierarchy is not valid.
fn find_max_hierarchy_depth(track_list: &TrackArray) -> u32 {
    let num_transforms = track_list.num_tracks();
    let parent_index = |index: u32| match track_list.tracks().get(index as usize).map(Track::desc) {
        Some(TrackDesc::Transform(desc)) => desc.parent_index,
        _ => u32::MAX,
    };
    (0..num_transforms)
        .map(|transform_index| {
            let mut depth = 0;
            // Walk the ancestors
            let mut parent = parent_index(transform_index);
            while parent < num_transforms && depth < num_transforms {
                depth += 1;
                parent = parent_index(parent);
            }
            depth
        })
        .max()
        .unwrap_or(0)
}

// Rust vectors that grow as compression pushes into them have a capacity of at most twice their
// length, and at least 4 elements (8 for bytes) once they allocate.

/// The largest capacity in bytes of `num_vectors` growing vectors of `T` with `total_len` elements.
const fn grown_vectors_size<T>(num_vectors: usize, total_len: usize) -> usize {
    let min_capacity = if size_of::<T>() == 1 { 8 } else { 4 };
    size_of::<T>() * (2 * total_len + min_capacity * num_vectors)
}

/// The largest capacity in bytes of a growing vector of `T` with `len` elements.
const fn grown_vector_size<T>(len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let min_capacity = if size_of::<T>() == 1 { 8 } else { 4 };
    let capacity = len.next_power_of_two();
    size_of::<T>()
        * if capacity < min_capacity {
            min_capacity
        } else {
            capacity
        }
}

// The estimate of scalar compression: see `compress_scalar_track_list`. It does not know which
// tracks are constant before compression. Thus it assumes that each track is animated.

/// The number of bytes that compression can use in addition to its buffers (small allocations)
const SCALAR_SCRATCH_SIZE: usize = 4096;

/// The number of bytes of each scalar track in the context and in the compressed tracks, without
/// its samples: the copy of the track, its range, its bit rate, its constant value, its metadata
/// and its output index.
const SCALAR_TRACK_SIZE: usize = 256;

/// The number of bytes of the optional metadata, written in a buffer and then copied.
const fn estimate_scalar_metadata_size(
    desc: &CompressionMemoryDesc,
    settings: &CompressionSettings,
) -> usize {
    let num_tracks = desc.num_tracks as usize;
    let metadata = &settings.metadata;
    let mut size = 0;
    // The names and their null terminators
    if metadata.include_track_list_name || metadata.include_track_names {
        size += desc.total_name_length as usize + num_tracks + 1;
    }
    if metadata.include_track_names {
        size += 4 * num_tracks; // Offsets
    }
    if metadata.include_track_descriptions {
        size += 4 * num_tracks;
    }
    if size != 0 {
        size += 64; // Header and alignment
    }
    // The buffers of each metadata type, then the compressed tracks
    2 * size
}

/// `estimate_scalar_compression_peak_memory_usage`
const fn estimate_scalar_compression_peak_memory_usage(
    desc: &CompressionMemoryDesc,
    settings: &CompressionSettings,
) -> usize {
    let num_tracks = desc.num_tracks as usize;
    let num_samples = desc.num_samples_per_track as usize;
    let mut size = 0;
    // The copy of the tracks: each track is a vector4f track with an interpolator for each sample
    size += (size_of::<Vector4f>() + 4) * num_samples * num_tracks;
    size += SCALAR_TRACK_SIZE * num_tracks;
    // The compressed tracks, a sample uses at most 32 bits for each component
    // Each sample can also store its interpolator
    size += (size_of::<Vector4f>() + 1) * num_samples * num_tracks; // Animated values
    size += 128; // Headers, padding and alignment
    size += estimate_scalar_metadata_size(desc, settings);
    size += SCALAR_SCRATCH_SIZE;
    size
}

// The estimate of transform compression: see `compress_transform_track_list`. It does not know
// which sub-tracks are constant or default before compression. Thus it assumes that each sub-track
// is animated and that the clip has scale. This gives the largest buffers.

/// The number of bytes of the small buffers with one entry for each transform. Some phases
/// allocate them temporarily (looping optimization, constant sub-tracks, rigid shells, bit rate
/// search, conversions). The value is larger than their sum.
const SCRATCH_SIZE_PER_TRANSFORM: usize = 1024;

/// The number of bytes that each phase can use in addition to its buffers (small allocations)
const SCRATCH_SIZE: usize = 4096;

/// `estimate_sum_hierarchy_depth`: the largest sum of the depths of all transforms (the number of
/// ancestor and descendant pairs). Each depth up to the largest depth has at least one transform,
/// the other transforms have the largest depth.
fn estimate_sum_hierarchy_depth(num_transforms: u32, max_depth: u32) -> usize {
    if num_transforms == 0 {
        return 0;
    }
    let depth = max_depth.min(num_transforms - 1) as usize;
    (depth * (depth + 1)) / 2 + (num_transforms as usize - depth - 1) * depth
}

/// The number of bytes of the samples of a stream, see `TrackStream::new`
const fn stream_samples_size(num_samples: u32) -> usize {
    size_of::<Vector4f>() * num_samples as usize + 15
}

/// `estimate_transform_streams_size`: the number of bytes of the samples of the three streams of
/// one transform.
const fn estimate_transform_streams_size(num_samples: u32) -> usize {
    3 * stream_samples_size(num_samples)
}

/// `estimate_clip_context_metadata_size`: the number of bytes of a clip context without its
/// samples, see `ClipContext::new`. Each transform can be a leaf: in mesh space, each transform is
/// a leaf, and the transforms of the chain of a leaf are its ancestors.
const fn estimate_clip_context_metadata_size(num_transforms: u32, sum_depth: usize) -> usize {
    let n = num_transforms as usize;
    let mut size = 0;
    size += size_of::<SegmentContext>();
    size += size_of::<TransformStreams>() * n;
    size += size_of::<TransformMetadata>() * n;
    size += 4 * n; // Sorted transforms
    size += n; // Leaf transforms
    size += grown_vector_size::<alloc::vec::Vec<u32>>(n); // Leaf transform chains
    size += grown_vectors_size::<u32>(n, sum_depth + n);
    size
}

/// `estimate_clip_topology_size`: the number of bytes of the topology, see `ClipTopology::build`
const fn estimate_clip_topology_size(num_transforms: u32, sum_depth: usize) -> usize {
    let n = num_transforms as usize;
    let mut size = 0;
    size += 16 + size_of::<ClipTopology>(); // The shared topology
    size += size_of::<TransformTopology>() * n;
    size += grown_vectors_size::<u32>(n, n); // Children
    size += grown_vectors_size::<u32>(n, sum_depth); // Leaves of each transform
    size += grown_vectors_size::<u32>(n, sum_depth); // Descendants of each transform
    size += 4 * n; // Transforms sorted parent first
    size
}

/// `estimate_segments_t`: the number of samples in each segment, see `split_samples_per_segment`
#[derive(Clone, Copy)]
#[expect(
    clippy::struct_field_names,
    reason = "the names of the C++ struct it ports"
)]
struct EstimateSegments {
    num_segments: u32,
    num_estimated_segments: u32,
    /// The first segment has the most samples
    num_first_segment_samples: u32,
}

/// `estimate_segments`: estimates the split of `num_samples` samples into segments.
const fn estimate_segments(num_samples: u32, settings: SegmentingSettings) -> EstimateSegments {
    let mut result = EstimateSegments {
        num_segments: 1,
        num_estimated_segments: 0,
        num_first_segment_samples: num_samples,
    };
    if num_samples <= settings.max_num_samples {
        return result; // A single segment
    }
    let num_estimated_segments = num_samples.div_ceil(settings.ideal_num_samples);
    let max_num_samples = num_estimated_segments * settings.ideal_num_samples;
    let num_last_segment_samples = settings.ideal_num_samples - (max_num_samples - num_samples);
    let slack_per_segment = settings.max_num_samples - settings.ideal_num_samples;
    let total_slack_present = (num_estimated_segments - 1) * slack_per_segment;
    result.num_estimated_segments = num_estimated_segments;
    if total_slack_present >= num_last_segment_samples {
        // The other segments receive the samples of the last segment, the first segments receive
        // the most
        let num_receiving_segments = num_estimated_segments - 1;
        result.num_segments = num_receiving_segments;
        result.num_first_segment_samples =
            settings.ideal_num_samples + num_last_segment_samples.div_ceil(num_receiving_segments);
    } else {
        result.num_segments = num_estimated_segments;
        result.num_first_segment_samples = settings.ideal_num_samples;
    }
    result
}

/// `estimate_metadata_size`: the number of bytes of the optional metadata, written in a buffer
/// for each metadata type and then copied into the compressed tracks.
const fn estimate_metadata_size(
    desc: &CompressionMemoryDesc,
    settings: &CompressionSettings,
    num_samples: u32,
) -> usize {
    let n = desc.num_tracks as usize;
    let metadata = &settings.metadata;
    let include_contributing_error =
        metadata.include_contributing_error || settings.enable_database_support;
    let include_parent_track_indices =
        metadata.include_parent_track_indices || metadata.include_track_descriptions;
    let mut size = 0;
    // The names and their null terminators
    if metadata.include_track_list_name || metadata.include_track_names {
        size += desc.total_name_length as usize + n + 1;
    }
    if metadata.include_track_names {
        size += 4 * n; // Offsets
    }
    if include_parent_track_indices {
        size += 4 * n;
    }
    if metadata.include_track_descriptions {
        size += 4 * 12 * n;
    }
    if include_contributing_error {
        size += size_of::<KeyframeStrippingMetadata>() * num_samples as usize;
    }
    if size != 0 {
        size += 64; // Header and alignment
    }
    size
}

/// `estimate_compressed_transform_tracks_size`: the largest number of bytes of the compressed
/// tracks and of the buffers of their metadata, see `write_transform_buffer`.
const fn estimate_compressed_transform_tracks_size(
    desc: &CompressionMemoryDesc,
    settings: &CompressionSettings,
    segments: EstimateSegments,
    num_samples: u32,
) -> usize {
    let n = desc.num_tracks as usize;
    let num_sub_tracks = n * 3;
    let num_segments = segments.num_segments as usize;
    // The largest sample of each sub-track type: a variable format uses at most 32 bits for each
    // component, a full precision rotation 4 floats
    let pose_size = 4 * 4 + 4 * 3 * 2;
    let metadata_size = estimate_metadata_size(desc, settings, num_samples);
    let mut size = 0;
    size += 128; // Headers
    size += 4 * (num_segments + 1); // Segment start indices
    size += 16 * num_segments; // Segment headers
    size += 4 * n.div_ceil(16) * 3; // Packed sub-track types
    size += size_of::<Vector4f>() * num_sub_tracks; // Constant samples
    size += 4 * 8 * num_sub_tracks; // Clip range data
    size += 9 * num_sub_tracks * num_segments; // Format and range data of each segment
    size += pose_size * n * num_samples as usize; // Animated data
    size += 8 * num_segments; // Alignment of each segment
    size += 15 + 4 * 8; // Padding and alignment
    size += 4 * num_segments; // Segment data offsets
    // The metadata is written in its own buffers and then copied into the compressed tracks
    size += 2 * metadata_size;
    size
}

/// `estimate_transform_compression_peak_memory_usage`
#[expect(
    clippy::too_many_lines,
    reason = "kept in the shape of the C++ function it ports: one block for each phase of compression"
)]
fn estimate_transform_compression_peak_memory_usage(
    desc: &CompressionMemoryDesc,
    settings: &CompressionSettings,
) -> usize {
    let num_transforms = desc.num_tracks;
    let num_samples = desc.num_samples_per_track;
    if num_transforms == 0 || num_samples == 0 {
        return SCRATCH_SIZE;
    }
    let n = num_transforms as usize;

    let has_base = desc.base_format != AdditiveClipFormat::None
        && desc.num_base_tracks != 0
        && desc.num_base_samples_per_track != 0;

    // With invalid settings, compression fails before it allocates its buffers, see `ErrorMetric::new`
    let has_non_uniform_base_scale = has_base && desc.base_has_non_uniform_scale;
    if settings.is_valid().is_err()
        || select(
            settings.transform_runtime_type,
            None,
            desc.track_type,
            true,
            has_non_uniform_base_scale,
            desc.transform_space,
        )
        .is_err()
    {
        return SCRATCH_SIZE;
    }

    let is_any_variable = settings.rotation_format.is_variable()
        || settings.translation_format.is_variable()
        || settings.scale_format.is_variable();
    let include_contributing_error = settings.enable_database_support
        || settings.keyframe_stripping.is_enabled()
        || settings.metadata.include_contributing_error;

    // Without a variable format, compression does not split the clip into segments
    let mut segmenting_settings = SegmentingSettings::default();
    if !is_any_variable {
        segmenting_settings.ideal_num_samples = u32::MAX;
        segmenting_settings.max_num_samples = u32::MAX;
    }
    let segments = estimate_segments(num_samples, segmenting_settings);
    // The looping optimization can remove the last sample, see `optimize_looping`. With one
    // sample less, the clip can have fewer segments with more samples. C++ combines the largest
    // values of both splits, a split that compression never makes: we estimate each split and
    // keep the largest estimate.
    let wrap_segments = (settings.optimize_loops
        && desc.looping_policy != SampleLoopingPolicy::Wrap
        && num_samples > 1)
        .then(|| estimate_segments(num_samples - 1, segmenting_settings));

    // Without a known depth, the hierarchy is a single chain of transforms
    let max_depth = if desc.max_hierarchy_depth == UNKNOWN_HIERARCHY_DEPTH {
        num_transforms - 1
    } else {
        desc.max_hierarchy_depth
    };
    let sum_depth = estimate_sum_hierarchy_depth(num_transforms, max_depth);

    // The base
    let mut base_size = 0;
    if has_base {
        let num_base_transforms = desc.num_base_tracks;
        let num_base_samples = desc.num_base_samples_per_track as usize;
        // The clip context of the base: in local space, with an unknown hierarchy
        base_size += estimate_clip_context_metadata_size(
            num_base_transforms,
            estimate_sum_hierarchy_depth(num_base_transforms, num_base_transforms - 1),
        );
        base_size += estimate_transform_streams_size(desc.num_base_samples_per_track)
            * num_base_transforms as usize;
        // The base poses of the space context, see `SpaceContext::new`: every base sample, then
        // the index of the base sample of each sample of the clip
        base_size += size_of::<Vqvf>() * num_base_samples * num_base_transforms as usize;
        base_size += 4 * num_samples as usize;
    }

    // The buffers that live during all of compression. The raw clip context has every sample, the
    // lossy clip context has its metadata.
    let clip_streams_size = estimate_transform_streams_size(num_samples) * n;
    let clip_context_metadata_size = estimate_clip_context_metadata_size(num_transforms, sum_depth);
    let mut persistent_size = 0;
    persistent_size += clip_context_metadata_size + clip_streams_size; // Raw clip context
    persistent_size += clip_context_metadata_size; // Lossy clip context
    persistent_size += base_size;
    persistent_size += estimate_clip_topology_size(num_transforms, sum_depth);
    // Clip shell metadata: the vector, then its copy in the shared slice
    persistent_size += 16 + 2 * size_of::<RigidShellMetadata>() * n;
    persistent_size += size_of::<TransformRange>() * n; // Clip ranges
    persistent_size += SCRATCH_SIZE_PER_TRANSFORM * n;
    persistent_size += SCRATCH_SIZE;

    // Phase 1: initialization, constant sub-tracks, and rotation conversion. The lossy clip
    // context has every sample and the conversion allocates one more stream.
    let mut initialization_size = persistent_size;
    initialization_size += clip_streams_size;
    initialization_size += stream_samples_size(num_samples);
    // The parent transforms of the constant sub-track test
    initialization_size += size_of::<Xform>() * num_samples as usize;

    // The phases that depend on the split into segments
    let estimate_phases = |segments: EstimateSegments| {
        let num_segments = segments.num_segments as usize;
        let num_first_segment_samples = segments.num_first_segment_samples;

        // The segments, see `segment_streams`
        let mut segment_streams_size = clip_streams_size;
        if num_segments > 1 {
            segment_streams_size = 0;
            segment_streams_size += grown_vector_size::<SegmentContext>(num_segments + 1);
            segment_streams_size += size_of::<TransformStreams>() * n * num_segments;
            // The first segment has the most samples
            segment_streams_size +=
                estimate_transform_streams_size(num_first_segment_samples) * n * num_segments;
        }

        // Phase 2: the split into segments, the lossy clip context and the segments have every sample
        let mut segmenting_size = 0;
        if num_segments > 1 {
            segmenting_size += persistent_size;
            segmenting_size += clip_streams_size;
            segmenting_size += segment_streams_size;
            segmenting_size += 4 * segments.num_estimated_segments as usize;
        }

        // The segment ranges, see `extract_segment_bone_ranges`
        let segment_ranges_size = if num_segments > 1 {
            size_of::<TransformRange>() * n * num_segments
        } else {
            0
        };

        // The contributing error, see `find_contributing_error` and `sort_contributing_error`
        let mut contributing_error_size = 0;
        if include_contributing_error {
            contributing_error_size += size_of::<KeyframeStrippingMetadata>() * 32 * num_segments;
            contributing_error_size +=
                2 * size_of::<KeyframeStrippingMetadata>() * num_samples as usize;
        }

        // The bit rates of each segment, see `quantize_streams`
        let bit_rates_size = 3 * n * num_segments + 32 * num_segments;

        // Phase 3: the bit rate search and the quantization, see `QuantizationContext`
        let mut quantization_size = persistent_size;
        quantization_size += segment_streams_size;
        quantization_size += segment_ranges_size;
        quantization_size += contributing_error_size;
        quantization_size += bit_rates_size;
        // A quantized stream replaces each stream, the old stream lives until the new one is complete
        quantization_size += 2 * stream_samples_size(num_first_segment_samples);
        // The bit rate database, see `BitRateDatabase::new`: without a variable format, it is empty
        if is_any_variable {
            let num_cached_tracks = n * 3 * 4;
            quantization_size += 64 * n;
            quantization_size += (1 + size_of::<Vector4f>())
                * num_cached_tracks
                * num_first_segment_samples as usize;
        }
        // The poses of the bit rate search
        let num_cached_transforms = n * num_first_segment_samples as usize;
        quantization_size += 2 * (size_of::<Vqvf>() + size_of::<Xform>()) * num_cached_transforms;
        // The poses with a clamped scale, see `segment_needs_scale_clamp`: a `vqf` clip without a base
        // has no scale to clamp
        let can_clamp_scale = desc.track_type != TrackType::Vqf || has_base;
        if can_clamp_scale {
            quantization_size +=
                2 * (size_of::<Vqvf>() + size_of::<Xform>()) * num_cached_transforms;
            quantization_size += size_of::<Vector4f>() * num_cached_transforms;
        }
        // The chains of the critical transforms and of the contributing error
        quantization_size += grown_vector_size::<alloc::vec::Vec<u32>>(n);
        quantization_size += grown_vectors_size::<u32>(n, sum_depth + n);
        if include_contributing_error {
            // Lossy transforms at the start and the end, and the lossy poses
            quantization_size += 4 * size_of::<Vqvf>() * n + 2 * size_of::<Xform>() * n;
        }

        // Phase 4: the output, the lossy streams are quantized
        let mut output_size = persistent_size;
        output_size += segment_streams_size;
        output_size += segment_ranges_size;
        output_size += contributing_error_size;
        output_size += bit_rates_size;
        output_size += 4 * n; // Output track mapping
        output_size +=
            estimate_compressed_transform_tracks_size(desc, settings, segments, num_samples);

        segmenting_size.max(quantization_size).max(output_size)
    };

    let phases_size = wrap_segments
        .map_or(0, estimate_phases)
        .max(estimate_phases(segments));
    initialization_size.max(phases_size)
}
