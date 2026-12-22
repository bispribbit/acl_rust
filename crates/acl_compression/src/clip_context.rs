// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The state of a transform compression: port of `clip_context.h`, `segment_context.h`,
//! `track_stream.h`, `transform_space_context.h` and the clip part of `rigid_shell_utils.h`.
#![expect(
    clippy::float_cmp,
    reason = "bit-exact port: these comparisons are exact in the C++ library, a tolerance would change the output"
)]
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "hot path: bounds-checked access costs measurable speed against the C++ library; indices come from the clip layout"
)]

use alloc::{rc::Rc, vec, vec::Vec};
use core::ops::{Add as _, Sub as _};

use super::metric::{TransformBase, TransformBaseAdapter, apply_additive_to_base};
use super::rtm::{quat_mul, vector_length3, vector_max, vector_min};
use super::settings::{AdditiveClipFormat, TransformSpace};
use super::topology::ClipTopology;
use super::track_array::TrackArray;
use acl_core::interpolation::find_linear_interpolation_samples_with_sample_rate;
use acl_core::math::quatf::{quat_from_positive_w_stable, quat_normalize_stable};
use acl_core::math::transform::{Vqvf, quat_is_finite, quat_is_normalized, vector_is_finite3};
use acl_core::math::{Quatf, Vector4f};
use acl_core::types::{
    INVALID_TRACK_INDEX, RotationFormat, SampleLoopingPolicy, SampleRoundingPolicy, TrackType,
    VectorFormat,
};

/// `k_invalid_bit_rate`
pub const INVALID_BIT_RATE: u8 = 0xFF;

/// The format of a track stream (`track_format8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamFormat {
    Rotation(RotationFormat),
    Vector(VectorFormat),
}

/// The samples of a sub-track, each `sample_size` bytes (`track_stream`).
#[derive(Clone, Debug)]
pub struct TrackStream {
    pub samples: Vec<u8>,
    pub num_samples_allocated: u32,
    pub num_samples: u32,
    pub sample_size: u32,
    pub sample_rate: f32,
    pub format: StreamFormat,
    pub bit_rate: u8,
}

/// `track_stream::k_padding`: in order to guarantee the safety of unaligned SIMD loads of every
/// byte, we add some padding. A vector can be read past the last packed sample.
const STREAM_PADDING: usize = 15;

impl TrackStream {
    pub fn new(
        num_samples: u32,
        sample_size: u32,
        sample_rate: f32,
        format: StreamFormat,
        bit_rate: u8,
    ) -> Self {
        Self {
            samples: vec![0; sample_size as usize * num_samples as usize + STREAM_PADDING],
            num_samples_allocated: num_samples,
            num_samples,
            sample_size,
            sample_rate,
            format,
            bit_rate,
        }
    }

    /// `duplicate`: only the live samples are copied.
    pub fn duplicate(&self) -> Self {
        let size = self.sample_size as usize * self.num_samples as usize;
        let mut samples = vec![0; size + STREAM_PADDING];
        samples[..size].copy_from_slice(&self.samples[..size]);
        Self {
            samples,
            num_samples_allocated: self.num_samples,
            ..*self
        }
    }

    pub const fn rotation_format(&self) -> RotationFormat {
        match self.format {
            StreamFormat::Rotation(format) => format,
            StreamFormat::Vector(_) => RotationFormat::QuatfFull,
        }
    }

    pub const fn vector_format(&self) -> VectorFormat {
        match self.format {
            StreamFormat::Vector(format) => format,
            StreamFormat::Rotation(_) => VectorFormat::Vector3fFull,
        }
    }

    pub const fn is_bit_rate_variable(&self) -> bool {
        self.bit_rate != INVALID_BIT_RATE
    }

    /// The bytes from a sample to the end of the buffer.
    pub fn raw_sample_bytes(&self, sample_index: u32) -> &[u8] {
        &self.samples[(sample_index * self.sample_size) as usize..]
    }

    pub fn raw_sample_bytes_mut(&mut self, sample_index: u32) -> &mut [u8] {
        let offset = (sample_index * self.sample_size) as usize;
        &mut self.samples[offset..]
    }

    /// `get_raw_sample<rtm::vector4f>`: 16 bytes.
    #[inline(always)]
    pub fn raw_vector(&self, sample_index: u32) -> Vector4f {
        let offset = (sample_index * self.sample_size) as usize;
        let bytes: &[u8; 16] = self.samples[offset..offset + 16]
            .try_into()
            .expect("16 bytes");
        // SAFETY: `bytes` holds 16 readable bytes
        unsafe { Vector4f::load(bytes.as_ptr()) }
    }

    /// `set_raw_sample<rtm::vector4f>`: 16 bytes.
    #[inline(always)]
    pub fn set_raw_vector(&mut self, sample_index: u32, value: Vector4f) {
        let offset = (sample_index * self.sample_size) as usize;
        for (lane, v) in value.to_array().into_iter().enumerate() {
            self.samples[offset + lane * 4..offset + lane * 4 + 4]
                .copy_from_slice(&v.to_le_bytes());
        }
    }

    /// `rotation_track_stream::get_sample`: returns a normalized rotation quaternion.
    #[inline(always)]
    pub fn rotation(&self, sample_index: u32) -> Quatf {
        let rotation = self.raw_vector(sample_index);
        match self.rotation_format() {
            RotationFormat::QuatfFull => Quatf::from_vector(rotation),
            // A drop largest format drops W until `select_dropped_rotation_components` runs, see
            // its comment.
            // `quat_from_positive_w_stable` might not yield an accurate quaternion because the
            // square-root instruction isn't very accurate on small inputs, we need to normalize.
            _ => quat_normalize_stable(quat_from_positive_w_stable(rotation)),
        }
    }

    #[inline(always)]
    pub fn rotation_clamped(&self, sample_index: u32) -> Quatf {
        self.rotation(sample_index.min(self.num_samples - 1))
    }

    #[inline(always)]
    pub fn vector_clamped(&self, sample_index: u32) -> Vector4f {
        self.raw_vector(sample_index.min(self.num_samples - 1))
    }

    /// `strip_last_sample`: used during loop optimization, the last sample is removed since the
    /// first one repeats.
    pub const fn strip_last_sample(&mut self) {
        if self.num_samples_allocated <= 1 {
            return;
        }
        self.num_samples = self.num_samples_allocated - 1;
    }
}

/// `track_stream_range`: the range of the samples of a sub-track.
///
/// For a rotation track, the extent only tells us if the track is constant or not since the min/max
/// we maintain aren't valid rotations. Similarly, the center isn't a valid rotation and is
/// meaningless.
#[derive(Clone, Copy, Debug)]
pub struct TrackStreamRange {
    pub min: Vector4f,
    pub max: Vector4f,
    pub extent: Vector4f,
}

impl Default for TrackStreamRange {
    fn default() -> Self {
        Self {
            min: Vector4f::zero(),
            max: Vector4f::zero(),
            extent: Vector4f::zero(),
        }
    }
}

impl TrackStreamRange {
    pub fn from_min_max(min: Vector4f, max: Vector4f) -> Self {
        Self {
            min,
            max,
            extent: max.sub(min),
        }
    }

    pub fn from_min_extent(min: Vector4f, extent: Vector4f) -> Self {
        Self {
            min,
            max: min.add(extent),
            extent,
        }
    }

    pub fn is_constant(&self, threshold: f32) -> bool {
        let (min, max, extent) = (
            self.min.to_array(),
            self.max.to_array(),
            self.extent.to_array(),
        );
        // If our error threshold is zero we want to test if we are binary exact
        // This is used by raw clips, we must preserve the original values
        if threshold == 0.0 {
            (0..4).all(|i| min[i] == max[i])
        } else {
            extent.iter().all(|&e| e <= threshold)
        }
    }
}

/// `transform_range`
#[derive(Clone, Copy, Debug, Default)]
pub struct TransformRange {
    pub rotation: TrackStreamRange,
    pub translation: TrackStreamRange,
    pub scale: TrackStreamRange,
}

/// The sub-tracks of a transform in a segment (`transform_streams`).
#[derive(Clone, Debug)]
pub struct TransformStreams {
    pub default_value: Vqvf,
    /// Rotation sample 0 before we normalize over the segment, set by `segment_streams`.
    /// This is used when a sub-track is constant over the segment.
    /// These values are normalized over the clip (but not over the segment).
    pub constant_rotation: Vector4f,
    /// Translation sample 0 before we normalize over the segment, see `constant_rotation`.
    pub constant_translation: Vector4f,
    /// Scale sample 0 before we normalize over the segment, see `constant_rotation`.
    pub constant_scale: Vector4f,
    pub bone_index: u32,
    pub parent_bone_index: u32,
    pub output_index: u32,
    pub rotations: TrackStream,
    pub translations: TrackStream,
    pub scales: TrackStream,
    pub is_rotation_constant: bool,
    pub is_rotation_default: bool,
    pub is_translation_constant: bool,
    pub is_translation_default: bool,
    pub is_scale_constant: bool,
    pub is_scale_default: bool,
    /// The index in `[x, y, z, w]` of the rotation component that a drop largest format drops in
    /// this segment.
    pub rotation_dropped_component: u8,
}

impl TransformStreams {
    pub const fn is_stripped_from_output(&self) -> bool {
        self.output_index == INVALID_TRACK_INDEX
    }
}

/// `keyframe_stripping_metadata_t`: what the compressed tracks hold for each keyframe when they
/// include the contributing error.
#[derive(Clone, Copy, Debug, Default)]
pub struct KeyframeStrippingMetadata {
    /// Clip relative keyframe index, segment relative until `sort_contributing_error`
    pub keyframe_index: u32,
    /// Segment index this keyframe belongs to, from 0 to num clip segments
    pub segment_index: u32,
    /// In which order to strip the keyframes, `u32::MAX` when the keyframe cannot be stripped
    pub stripping_index: u32,
    /// The error that remains when the keyframe is removed, in playback units, infinite when the
    /// keyframe cannot be stripped
    pub stripping_error: f32,
    /// Whether or not the error at every track is below its precision threshold if this keyframe is
    /// removed
    pub is_keyframe_trivial: bool,
}

impl KeyframeStrippingMetadata {
    pub const fn new(
        keyframe_index: u32,
        segment_index: u32,
        stripping_index: u32,
        stripping_error: f32,
        is_keyframe_trivial: bool,
    ) -> Self {
        Self {
            keyframe_index,
            segment_index,
            stripping_index,
            stripping_error,
            is_keyframe_trivial,
        }
    }
}

/// `segment_context`
#[derive(Clone, Debug, Default)]
pub struct SegmentContext {
    pub bone_streams: Vec<TransformStreams>,
    pub ranges: Vec<TransformRange>,
    /// Optional if we request it in the compression settings.
    /// Sorted by stripping order within this segment.
    pub contributing_error: Vec<KeyframeStrippingMetadata>,
    pub num_samples: u32,
    pub clip_sample_offset: u32,
    pub segment_index: u32,
    /// Bit set of which keyframes are hard and retained when keyframe stripping is used: the most
    /// significant bit is the first keyframe.
    pub hard_keyframes: u32,
    pub are_rotations_normalized: bool,
    pub are_translations_normalized: bool,
    pub are_scales_normalized: bool,
    pub animated_rotation_bit_size: u32,
    pub animated_translation_bit_size: u32,
    pub animated_scale_bit_size: u32,
    pub animated_pose_bit_size: u32,
    pub animated_data_size: u32,
    pub range_data_size: u32,
}

/// `transform_metadata`: metadata per transform.
#[derive(Clone, Copy, Debug)]
pub struct TransformMetadata {
    /// The transform chain this transform belongs to (`transform_chain`): an index in
    /// `leaf_transform_chains`. A transform in more than one chain has the first one.
    pub transform_chain: Option<u32>,
    /// Parent transform index of this transform, invalid if at the root. In mesh space, a transform
    /// has no parent for the error: it is always invalid.
    pub parent_index: u32,
    /// The precision value from the track description for this transform, divided by the playback
    /// scale: it is in the units of the clip.
    pub precision: f32,
    /// The local space shell distance from the track description for this transform.
    pub shell_distance: f32,
}

/// `rigid_shell_metadata_t`: rigid shell information per transform.
#[derive(Clone, Copy, Debug)]
pub struct RigidShellMetadata {
    /// Dominant shell distance (from transform tip), in the local space of the transform, before
    /// its own scale (see [`compute_clip_shell_distances`]).
    pub local_shell_distance: f32,
    /// Precision required on the surface of the rigid shell.
    pub precision: f32,
    /// The index of the dominant transform (current transform index for leaf transforms).
    pub dominant_transform_index: u32,
    /// Minimum magnitude of each local scale component when we measure error, so a near-zero or
    /// zero scale does not hide errors between frames or during cross-blends.
    /// Equal to `min(0.5 * max_abs_scale, 1.0)` per axis, or 1.0 when `max_abs_scale` is at or
    /// below the threshold.
    pub scale_floor: [f32; 3],
    /// True when at least one sample of this transform has a scale component below `scale_floor`.
    pub needs_scale_clamp: bool,
}

impl RigidShellMetadata {
    /// `load_scale_floor`: the scale floor of a transform with W = 0.0 so the W component is never
    /// clamped.
    pub fn scale_floor(&self) -> Vector4f {
        Vector4f::new(
            self.scale_floor[0],
            self.scale_floor[1],
            self.scale_floor[2],
            0.0,
        )
    }
}

/// `clamp_scale_to_floor`: clamps a scale sample using its own sign. Each component with a
/// magnitude below the floor gets the signed floor.
pub fn clamp_scale_to_floor(scale: Vector4f, scale_floor: Vector4f) -> Vector4f {
    let s = scale.to_array();
    let f = scale_floor.to_array();
    let lane = |i: usize| {
        let signed_floor = if s[i] < 0.0 { -f[i] } else { f[i] };
        if s[i].abs() < f[i] {
            signed_floor
        } else {
            s[i]
        }
    };
    Vector4f::new(lane(0), lane(1), lane(2), lane(3))
}

/// `clip_context`: represents the working space for a clip (raw or lossy).
#[derive(Clone, Debug, Default)]
pub struct ClipContext {
    /// List of segments contained. Raw contexts only have a single segment.
    pub segments: Vec<SegmentContext>,
    /// List of clip wide range information for each transform.
    pub ranges: Vec<TransformRange>,
    /// List of metadata for each transform.
    pub metadata: Vec<TransformMetadata>,
    /// List of transform indices for each leaf transform to track transform chains: one sorted list
    /// per leaf (`leaf_transform_chains`, a bitset per leaf in C++).
    pub leaf_transform_chains: Vec<Vec<u32>>,
    /// List of transform indices sorted by parent first then sibling transforms are sorted by their
    /// transform index.
    pub sorted_transforms_parent_first: Vec<u32>,
    /// List of shell metadata for each transform.
    /// Data is aggregate of whole clip.
    /// Shared between the raw and lossy clip contexts.
    pub clip_shell_metadata: Rc<[RigidShellMetadata]>,
    /// Topology metadata.
    /// Data is aggregate of whole clip.
    /// Shared between the raw and lossy clip contexts.
    pub topology: Rc<ClipTopology>,
    /// Optional if we request it in the compression settings.
    /// Sorted by stripping order within this clip.
    pub contributing_error: Vec<KeyframeStrippingMetadata>,
    /// With a drop largest rotation format and more than one segment: the rotation component that
    /// each segment drops, `segment_index * num_bones + transform_index`, see
    /// `select_dropped_rotation_components`. `segment_streams` copies it into the transform streams
    /// of each segment.
    pub rotation_dropped_components: Vec<u8>,
    pub num_bones: u32,
    pub num_samples: u32,
    pub sample_rate: f32,
    pub duration: f32,
    pub looping_policy: SampleLoopingPolicy,
    /// The scale of a sample without scale and the default scale of the compressed data: 0.0 or
    /// 1.0.
    /// See `TransformBase::default_scale`.
    pub default_scale: f32,
    /// The uniform scale of the clip at playback, see `TrackArray::playback_scale`.
    /// The precision in `metadata` is already divided by it: it is in the units of the clip.
    pub playback_scale: f32,
    pub are_rotations_normalized: bool,
    pub are_translations_normalized: bool,
    pub are_scales_normalized: bool,
    pub has_scale: bool,
    /// True with vqsf tracks: the compressed tracks store one scale component.
    pub has_uniform_scale: bool,
    pub has_stripped_keyframes: bool,
    pub num_leaf_transforms: u32,
}

impl ClipContext {
    /// `initialize_clip_context`: returns the context and whether all the samples are finite.
    pub fn new(
        track_list: &TrackArray,
        rotation_format: RotationFormat,
        default_scale: f32,
        is_additive_base: bool,
        space: TransformSpace,
    ) -> (Self, bool) {
        // A VQ track has no scale, each of its samples uses this scale
        // An additive base has no additive format, its default scale is 1.0
        let clip_default_scale = if is_additive_base { 1.0 } else { default_scale };
        let vq_scale = Vector4f::splat(clip_default_scale);
        let num_transforms = track_list.num_tracks();
        let num_samples = track_list.num_samples_per_track();
        let sample_rate = track_list.sample_rate();

        let mut are_samples_valid = true;
        let mut bone_streams = Vec::with_capacity(num_transforms as usize);
        let mut metadata = Vec::with_capacity(num_transforms as usize);
        for (transform_index, track) in track_list.tracks().iter().enumerate() {
            let desc = transform_track_desc(track_list, transform_index, vq_scale);
            // The parent index of each transform is the one that compression uses to measure the
            // error. In mesh space, a transform has no parent for the error
            let parent_index = space.error_parent_index(desc.parent_index);
            let mut rotations = TrackStream::new(
                num_samples,
                16,
                sample_rate,
                StreamFormat::Rotation(RotationFormat::QuatfFull),
                INVALID_BIT_RATE,
            );
            let mut translations = TrackStream::new(
                num_samples,
                16,
                sample_rate,
                StreamFormat::Vector(VectorFormat::Vector3fFull),
                INVALID_BIT_RATE,
            );
            let mut scales = TrackStream::new(
                num_samples,
                16,
                sample_rate,
                StreamFormat::Vector(VectorFormat::Vector3fFull),
                INVALID_BIT_RATE,
            );
            for sample_index in 0..num_samples {
                let transform = track.transform_sample(sample_index, vq_scale);
                // If we request raw data and we are already normalized, retain the original value
                // otherwise we normalize for safety
                let rotation = if rotation_format != RotationFormat::QuatfFull
                    || !quat_is_normalized(transform.rotation, 0.00001)
                {
                    quat_normalize_stable(transform.rotation)
                } else {
                    transform.rotation
                };
                are_samples_valid &= quat_is_finite(rotation);
                are_samples_valid &= vector_is_finite3(transform.translation);
                are_samples_valid &= vector_is_finite3(transform.scale);
                rotations.set_raw_vector(sample_index, rotation.to_vector());
                translations.set_raw_vector(sample_index, transform.translation);
                scales.set_raw_vector(sample_index, transform.scale);
            }
            bone_streams.push(TransformStreams {
                default_value: desc.default_value,
                constant_rotation: Vector4f::zero(),
                constant_translation: Vector4f::zero(),
                constant_scale: Vector4f::zero(),
                bone_index: transform_index as u32,
                parent_bone_index: parent_index,
                output_index: desc.output_index,
                rotations,
                translations,
                scales,
                // Constant and default detection is handled during sub-track compacting
                is_rotation_constant: false,
                is_rotation_default: false,
                is_translation_constant: false,
                is_translation_default: false,
                is_scale_constant: false,
                is_scale_default: false,
                rotation_dropped_component: 3,
            });
            metadata.push(TransformMetadata {
                transform_chain: None,
                parent_index,
                // The error at playback is the error in the units of the clip multiplied by the
                // playback scale. We compare the error in the units of the clip with the precision
                // in the same units
                precision: desc.precision / track_list.playback_scale(),
                shell_distance: desc.shell_distance,
            });
        }

        // Create a single segment with the whole clip
        let segment = SegmentContext {
            bone_streams,
            num_samples,
            ..Default::default()
        };

        let mut context = Self {
            segments: vec![segment],
            metadata,
            sorted_transforms_parent_first: (0..num_transforms).collect(),
            num_bones: num_transforms,
            num_samples,
            sample_rate,
            duration: track_list.finite_duration(),
            looping_policy: track_list.looping_policy(),
            default_scale: clip_default_scale,
            playback_scale: track_list.playback_scale(),
            has_scale: true, // Scale detection is handled during sub-track compacting
            has_uniform_scale: !track_list.is_empty() && track_list.track_type() == TrackType::Vqsf,
            ..Default::default()
        };

        // Initialize our hierarchy information
        if num_transforms != 0 {
            // Calculate which bones are leaf bones that have no children
            // By default everything is marked as a leaf
            // We'll then iterate on every transform and mark their parent as non-leaf
            let mut is_leaf = vec![true; num_transforms as usize];
            for meta in &context.metadata {
                // If we have a parent, mark it as not being a leaf bone (it has at least one child)
                if meta.parent_index != INVALID_TRACK_INDEX {
                    is_leaf[meta.parent_index as usize] = false;
                }
            }
            // Build our transform chains
            // Each leaf transform is part of a unique chain
            // When a leaf is found, we assign it a new chain. We then iterate through the parent
            // transforms, adding them to the chain
            // Each non-leaf transform visited is assigned the first chain that contains it
            // This allows easy traversal between one transform and its parents
            for transform_index in 0..num_transforms {
                if !is_leaf[transform_index as usize] {
                    // Skip non-leaf bones
                    continue;
                }
                let leaf_index = context.leaf_transform_chains.len() as u32;
                let mut chain = Vec::new();
                let mut chain_bone_index = transform_index;
                while chain_bone_index != INVALID_TRACK_INDEX {
                    chain.push(chain_bone_index);
                    let meta = &mut context.metadata[chain_bone_index as usize];
                    // We assign a bone chain the first time we find a bone that isn't part of one
                    // already
                    if meta.transform_chain.is_none() {
                        meta.transform_chain = Some(leaf_index);
                    }
                    chain_bone_index = meta.parent_index;
                }
                chain.sort_unstable();
                chain.dedup();
                context.leaf_transform_chains.push(chain);
            }
            context.num_leaf_transforms = context.leaf_transform_chains.len() as u32;
            // We sort our transform indices by parent first
            // If two transforms have the same parent index, we sort them by their transform index
            // We add 1 to parent indices to cause the invalid index to wrap around to 0 since
            // parents come first, they'll have the lowest value
            let metadata = &context.metadata;
            context
                .sorted_transforms_parent_first
                .sort_by_key(|&index| {
                    (metadata[index as usize].parent_index.wrapping_add(1), index)
                });
        }
        (context, are_samples_valid)
    }

    /// `transform_clip_context_adapter_t::get_transform_*`: a sample of a transform, clamped.
    pub fn transform_sample(&self, transform_index: u32, sample_index: u32) -> Vqvf {
        let streams = &self.segments[0].bone_streams[transform_index as usize];
        Vqvf {
            rotation: streams.rotations.rotation_clamped(sample_index),
            translation: streams.translations.vector_clamped(sample_index),
            scale: streams.scales.vector_clamped(sample_index),
        }
    }
}

/// `get_transform_track_desc`: `vqf` tracks use `vq_scale`, `vqsf` tracks a uniform scale.
pub fn transform_track_desc(
    track_list: &TrackArray,
    transform_index: usize,
    vq_scale: Vector4f,
) -> super::track::TrackDescTransform {
    let track = &track_list.tracks()[transform_index];
    let mut desc = *track.transform_desc().expect("Expected a transform track");
    match track_list.track_type() {
        TrackType::Vqf => desc.default_value.scale = vq_scale,
        TrackType::Vqsf => desc.default_value.scale = desc.default_value.scale.dup_x(),
        _ => {}
    }
    desc
}

/// `transform_space_context_t`: holds the data that compression uses to put a sample of a clip in
/// the space where it measures the error.
///
/// It holds the transform space of the clip, the additive base of the clip, and its additive
/// format:
/// - the pose of each sample of the base, as [`Vqvf`], in the transform space of the clip
/// - the sample of the base that each sample of the clip uses
///
/// The base holds raw data. Thus we sample it one time, when we create the context, and compression
/// reads the base poses from here. The base is in local space. In mesh and mesh rotation space, we
/// put each base pose in that space here.
///
/// A sample of the clip uses the sample of the base at the same normalized time, rounded to the
/// nearest sample. We do not interpolate.
pub struct SpaceContext<'a> {
    space: TransformSpace,
    base_format: AdditiveClipFormat,
    /// The base adapter of the `custom` format, `None` with the other formats.
    base_adapter: Option<&'a dyn TransformBaseAdapter>,
    num_transforms: u32,
    num_base_samples: u32,
    /// One pose for each base sample, one [`Vqvf`] for each transform in a pose.
    base_poses: Vec<Vqvf>,
    /// One base sample index for each clip sample.
    base_sample_indices: Vec<u32>,
}

impl<'a> SpaceContext<'a> {
    /// `transform_space_context_t::initialize`: samples the base and finds the base sample of each
    /// clip sample.
    ///
    /// - `space`: the transform space of the clip
    /// - `base`: the additive format of the clip, `None` when the clip has no base, and the base
    ///   adapter of the `Custom` format
    /// - `base_clip`: the clip context of the base, not used when the format is `None`
    /// - `clip_track_list`: the clip that uses the base, it gives the transform hierarchy
    /// - `clip_num_samples`, `clip_sample_rate`, `clip_duration`: the clip that uses the base
    pub fn new(
        space: TransformSpace,
        base: &TransformBase<'a>,
        base_clip: Option<&ClipContext>,
        clip_track_list: &TrackArray,
        clip_num_samples: u32,
        clip_sample_rate: f32,
        clip_duration: f32,
    ) -> Self {
        let mut result = Self {
            space,
            base_format: AdditiveClipFormat::None,
            base_adapter: None,
            num_transforms: 0,
            num_base_samples: 0,
            base_poses: Vec::new(),
            base_sample_indices: Vec::new(),
        };
        let Some(base_clip) = base_clip.filter(|_| base.format != AdditiveClipFormat::None) else {
            // No base, nothing to sample
            return result;
        };
        let num_transforms = base_clip.num_bones;
        let num_base_samples = base_clip.num_samples;
        let base_duration = base_clip.duration;
        result.base_format = base.format;
        result.base_adapter = if base.format == AdditiveClipFormat::Custom {
            base.adapter
        } else {
            None
        };
        result.num_transforms = num_transforms;
        result.num_base_samples = num_base_samples;
        result
            .base_poses
            .reserve(num_base_samples as usize * num_transforms as usize);
        // Sample the base
        for base_sample_index in 0..num_base_samples {
            for transform_index in 0..num_transforms {
                result
                    .base_poses
                    .push(base_clip.transform_sample(transform_index, base_sample_index));
            }
        }
        // In mesh and mesh rotation space, the clip combines with the base in that space
        // The base has the transform hierarchy of the clip
        if space != TransformSpace::Local {
            let parent_indices: Vec<u32> = clip_track_list
                .tracks()
                .iter()
                .take(num_transforms as usize)
                .map(|track| {
                    track
                        .transform_desc()
                        .map_or(INVALID_TRACK_INDEX, |desc| desc.parent_index)
                })
                .collect();
            let order = sort_transforms_parent_first(&parent_indices);
            for pose in result.base_poses.chunks_mut(num_transforms.max(1) as usize) {
                local_to_space(space, pose, &parent_indices, &order);
            }
        }
        // Find the base sample of each clip sample
        result.base_sample_indices = (0..clip_num_samples)
            .map(|clip_sample_index| {
                // The sample time is calculated from the full clip duration to be consistent with
                // decompression
                let sample_time = (clip_sample_index as f32 / clip_sample_rate).min(clip_duration);
                let base_sample_time =
                    base_sample_time(sample_time, clip_duration, num_base_samples, base_duration);
                // With uniform sample distributions, we do not interpolate.
                uniform_sample_key(num_base_samples, base_clip.sample_rate, base_sample_time)
            })
            .collect();
        result
    }

    /// The transform space of the clip.
    pub const fn space(&self) -> TransformSpace {
        self.space
    }

    /// Whether or not the clip has a base.
    pub fn has_base(&self) -> bool {
        self.base_format != AdditiveClipFormat::None
    }

    /// The base pose that a clip sample uses: one [`Vqvf`] for each transform.
    pub fn base_pose(&self, clip_sample_index: u32) -> &[Vqvf] {
        let base_sample_index = self.base_sample_indices[clip_sample_index as usize] as usize;
        let n = self.num_transforms as usize;
        &self.base_poses[base_sample_index * n..base_sample_index * n + n]
    }

    /// `apply_base`: applies the base to a transform of a clip sample and returns the result, it
    /// does not normalize it.
    ///
    /// The error measurement and the runtime combine the transforms with the same function and do
    /// not normalize the result. Thus compression must not normalize it either, or its error does
    /// not agree.
    pub fn apply_base(
        &self,
        clip_sample_index: u32,
        transform_index: u32,
        transform: &Vqvf,
    ) -> Vqvf {
        let base_transform = &self.base_pose(clip_sample_index)[transform_index as usize];
        self.combine_with_base(transform_index, base_transform, transform)
    }

    /// `combine_with_base`: combines a transform with a base transform and returns the result, it
    /// does not normalize it.
    /// With the `Custom` format, the base adapter combines them.
    pub fn combine_with_base(
        &self,
        transform_index: u32,
        base_transform: &Vqvf,
        transform: &Vqvf,
    ) -> Vqvf {
        match self.base_adapter {
            Some(adapter) if self.base_format == AdditiveClipFormat::Custom => {
                adapter.apply_base(transform_index, base_transform, transform)
            }
            _ => apply_additive_to_base(self.base_format, base_transform, transform),
        }
    }
}

/// `get_base_sample_time`: returns the time in the base of a sample time in the clip.
///
/// The clip and the base start and end together: the time in the base is proportional to the time
/// in the clip. A base with one sample and a clip with one sample (its duration is 0) use the first
/// base sample.
pub fn base_sample_time(
    clip_sample_time: f32,
    clip_duration: f32,
    num_base_samples: u32,
    base_duration: f32,
) -> f32 {
    if num_base_samples <= 1 || clip_duration <= 0.0 {
        return 0.0;
    }
    let normalized_sample_time = clip_sample_time / clip_duration;
    normalized_sample_time * base_duration
}

/// `get_uniform_sample_key` without a segment: the nearest sample.
pub fn uniform_sample_key(num_samples: u32, sample_rate: f32, sample_time: f32) -> u32 {
    let samples = find_linear_interpolation_samples_with_sample_rate(
        num_samples,
        sample_rate,
        sample_time,
        // Our samples are uniform, grab the nearest samples
        SampleRoundingPolicy::Nearest,
        // Never consider our clip as looping when compressing
        SampleLoopingPolicy::Clamp,
    );
    // When we sample uniformly, we always round to the nearest sample.
    // As such, we don't need to interpolate.
    if samples.interpolation_alpha == 0.0 {
        samples.sample_index0
    } else {
        samples.sample_index1
    }
}

/// `sort_transforms_parent_first` of `transform_space_context.h`: returns each transform index, a
/// parent before its children.
/// With a parent cycle (not valid), the transforms of the cycle come last, in index order.
fn sort_transforms_parent_first(parent_indices: &[u32]) -> Vec<u32> {
    let num_transforms = parent_indices.len();
    let mut is_sorted = vec![false; num_transforms];
    let mut order = Vec::with_capacity(num_transforms);
    while order.len() < num_transforms {
        let num_sorted_before = order.len();
        for transform_index in 0..num_transforms {
            if is_sorted[transform_index] {
                continue;
            }
            let parent_index = parent_indices[transform_index];
            if parent_index == INVALID_TRACK_INDEX
                || parent_index as usize >= num_transforms
                || is_sorted[parent_index as usize]
            {
                order.push(transform_index as u32);
                is_sorted[transform_index] = true;
            }
        }
        if order.len() == num_sorted_before {
            // A cycle, we cannot sort the remaining transforms
            for (transform_index, &sorted) in is_sorted.iter().enumerate() {
                if !sorted {
                    order.push(transform_index as u32);
                }
            }
        }
    }
    order
}

/// Converts a local pose into `space` in place, with the parents first (`sort_transforms_parent_first` and
/// `local_to_space`).
pub fn convert_pose_to_space(space: TransformSpace, pose: &mut [Vqvf], parent_indices: &[u32]) {
    let order = sort_transforms_parent_first(parent_indices);
    local_to_space(space, pose, parent_indices, &order);
}

/// `local_to_space`: puts a local space pose in a transform space in place: mesh or mesh rotation.
/// The local space does not change the pose.
/// `order` lists each parent before its children, see [`sort_transforms_parent_first`].
fn local_to_space(space: TransformSpace, pose: &mut [Vqvf], parent_indices: &[u32], order: &[u32]) {
    let num_transforms = pose.len();
    for &transform_index in order {
        let transform_index = transform_index as usize;
        let parent_index = parent_indices[transform_index];
        if parent_index == INVALID_TRACK_INDEX || parent_index as usize >= num_transforms {
            // A root is in mesh space
            continue;
        }
        let parent = pose[parent_index as usize];
        let transform = &mut pose[transform_index];
        match space {
            TransformSpace::Mesh => {
                let product = super::rtm::vqv_mul(transform, &parent);
                *transform = Vqvf {
                    rotation: product.rotation.normalize(),
                    ..product
                };
            }
            TransformSpace::MeshRotation => {
                // The rotations go in mesh space, the translations and scales stay in local space:
                // this is the base pose of the mesh rotation space, see
                // `TransformSpace::MeshRotation`
                transform.rotation = quat_mul(transform.rotation, parent.rotation).normalize();
            }
            TransformSpace::Local => {}
        }
    }
}

/// `k_min_scale_floor_threshold`: a local scale with max absolute value at or below this threshold
/// across the clip falls back to a scale floor of 1.0 when we measure error.
///
/// This catches hidden props scaled to 0.0 or 0.0001 on every frame, while keeping small constant
/// scales such as 0.01 (cm to m) and 0.001 (mm to m).
const MIN_SCALE_FLOOR_THRESHOLD: f32 = 1.0e-4;

/// `compute_clip_shell_distances` with the clip context adapter: we use the raw data to compute the
/// rigid shell of each transform.
///
/// The rigid shell of a transform covers its own shell and the shells of its descendants. Its shell
/// distance is in the local space of the transform, before its own scale: the test that uses it
/// applies the object space transform to the shell points (see `ConstantTestContext`).
///
/// A descendant at the distance `r` with the precision `P` must stay within its precision when the
/// error at the shell distance `R` stays within the precision of the shell. The error of a point is
/// at most the error of the translation plus the error of the rotation and the scale times its
/// distance, thus the error grows linearly with the distance. We keep the smallest precision
/// `P_min` of the descendants, and for each descendant, we keep the distance `r * P_min / P`: it is
/// the distance with the same ratio of error to precision. The shell distance is the largest of
/// these distances, and the dominant transform is the descendant that gives it.
///
/// A child is at the distance `|t|` from its parent, in the space of its parent before the parent
/// scale. The scale of the child multiplies the distances in its own space by up to its largest
/// scale: with a rotation between two non-uniform scales, the stretch is at most the product of the
/// largest scales. Thus the child gives its parent the distance
/// `|t| + largest scale * child shell distance`, with the largest values over the samples. In the
/// mesh space, the transforms have no parent.
pub fn compute_clip_shell_distances(
    raw_clip: &ClipContext,
    space_context: &SpaceContext,
) -> Vec<RigidShellMetadata> {
    let num_transforms = raw_clip.num_bones as usize;
    let num_samples = raw_clip.num_samples;
    if num_transforms == 0 || num_samples == 0 {
        // No transforms or no samples present, no shell distances
        return Vec::new();
    }
    let has_additive_base = space_context.has_base();
    let topology = &raw_clip.topology;
    // The largest length of the local translation and the per-axis min/max absolute local scale of
    // each transform
    let mut max_translation_lengths = vec![0.0_f32; num_transforms];
    let mut min_abs_scales = vec![Vector4f::splat(f32::MAX); num_transforms];
    let mut max_abs_scales = vec![Vector4f::zero(); num_transforms];
    // Initialize our output shell metadata
    let mut shell_metadata: Vec<RigidShellMetadata> = raw_clip
        .metadata
        .iter()
        .enumerate()
        .map(|(transform_index, meta)| RigidShellMetadata {
            local_shell_distance: meta.shell_distance,
            precision: meta.precision,
            dominant_transform_index: transform_index as u32,
            scale_floor: [1.0; 3],
            needs_scale_clamp: false,
        })
        .collect();

    for sample_index in 0..num_samples {
        for transform_index in 0..num_transforms {
            // Sample our local transform, the base applies to it
            let mut local_transform =
                raw_clip.transform_sample(transform_index as u32, sample_index);
            if has_additive_base {
                local_transform = space_context.apply_base(
                    sample_index,
                    transform_index as u32,
                    &local_transform,
                );
            }
            let abs_scale = local_transform.scale.abs();
            let translation_length = vector_length3(local_transform.translation);
            max_translation_lengths[transform_index] =
                scalar_max(translation_length, max_translation_lengths[transform_index]);
            min_abs_scales[transform_index] =
                vector_min(abs_scale, min_abs_scales[transform_index]);
            max_abs_scales[transform_index] =
                vector_max(abs_scale, max_abs_scales[transform_index]);
        }
    }

    // Compute the per-axis scale floor for each transform
    for transform_index in 0..num_transforms {
        let min_abs = min_abs_scales[transform_index].to_array();
        let max_abs = max_abs_scales[transform_index].to_array();
        let floor = |max: f32| {
            if max <= MIN_SCALE_FLOOR_THRESHOLD {
                1.0
            } else {
                scalar_min(max * 0.5, 1.0)
            }
        };
        let scale_floor = [floor(max_abs[0]), floor(max_abs[1]), floor(max_abs[2])];
        let shell = &mut shell_metadata[transform_index];
        shell.scale_floor = scale_floor;
        shell.needs_scale_clamp = min_abs[0] < scale_floor[0]
            || min_abs[1] < scale_floor[1]
            || min_abs[2] < scale_floor[2];
    }

    // Each transform gives its shell to its parent, the children come before their parent
    for transform_index in topology.leaves_first() {
        let transform_index = transform_index as usize;
        let parent_index = topology.transforms[transform_index].parent_index;
        if parent_index == INVALID_TRACK_INDEX {
            continue;
        }
        let transform_shell = shell_metadata[transform_index];
        let parent_shell = &mut shell_metadata[parent_index as usize];
        let max_abs = max_abs_scales[transform_index].to_array();
        let effective_max_x = scalar_max(max_abs[0], transform_shell.scale_floor[0]);
        let effective_max_y = scalar_max(max_abs[1], transform_shell.scale_floor[1]);
        let effective_max_z = scalar_max(max_abs[2], transform_shell.scale_floor[2]);
        let max_scale = scalar_max(
            scalar_max(effective_max_x, effective_max_y),
            effective_max_z,
        );
        // The shell of the transform in the space of its parent, before the parent scale
        let shell_distance = max_translation_lengths[transform_index]
            + (max_scale * transform_shell.local_shell_distance);
        // We scale both distances to the smallest precision
        let min_precision = scalar_min(transform_shell.precision, parent_shell.precision);
        let scaled_shell_distance = shell_distance * (min_precision / transform_shell.precision);
        let scaled_parent_shell_distance =
            parent_shell.local_shell_distance * (min_precision / parent_shell.precision);
        if scaled_shell_distance > scaled_parent_shell_distance {
            // We are the new dominant transform
            parent_shell.local_shell_distance = scaled_shell_distance;
            parent_shell.dominant_transform_index = transform_shell.dominant_transform_index;
        } else {
            parent_shell.local_shell_distance = scaled_parent_shell_distance;
        }
        parent_shell.precision = min_precision;
    }
    shell_metadata
}

/// `rtm::scalar_max` (SSE: `a > b ? a : b`).
#[inline(always)]
pub fn scalar_max(lhs: f32, rhs: f32) -> f32 {
    if lhs > rhs { lhs } else { rhs }
}

/// `rtm::scalar_min` (SSE: `a < b ? a : b`).
#[inline(always)]
pub fn scalar_min(lhs: f32, rhs: f32) -> f32 {
    if lhs < rhs { lhs } else { rhs }
}

impl SpaceContext<'_> {
    /// The number of samples in the base.
    pub const fn num_base_samples(&self) -> u32 {
        self.num_base_samples
    }

    /// The base pose of a base sample: one [`Vqvf`] for each transform.
    pub fn base_pose_at_base_sample(&self, base_sample_index: u32) -> &[Vqvf] {
        let n = self.num_transforms as usize;
        let start = base_sample_index as usize * n;
        &self.base_poses[start..start + n]
    }
}
