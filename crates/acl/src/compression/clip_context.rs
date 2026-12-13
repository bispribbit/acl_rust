//! The state of a transform compression: port of `clip_context.h`, `segment_context.h`,
//! `track_stream.h`, `transform_space_context.h` and the clip part of `rigid_shell_utils.h`.

use std::rc::Rc;

use super::metric::{TransformBase, TransformBaseAdapter, apply_additive_to_base};
use super::rtm::{quat_mul, vector_length3, vector_max, vector_min};
use super::settings::{AdditiveClipFormat, TransformSpace};
use super::topology::ClipTopology;
use super::track_array::TrackArray;
use crate::core::interpolation::find_linear_interpolation_samples_with_sample_rate;
use crate::core::types::{
    INVALID_TRACK_INDEX, RotationFormat, SampleLoopingPolicy, SampleRoundingPolicy, TrackType,
    VectorFormat,
};
use crate::math::quatf::{quat_from_positive_w_stable, quat_normalize_stable};
use crate::math::transform::{Vqvf, quat_is_finite, quat_is_normalized, vector_is_finite3};
use crate::math::{Quatf, Vector4f};

/// `k_invalid_bit_rate`
pub(crate) const INVALID_BIT_RATE: u8 = 0xFF;

/// The format of a track stream (`track_format8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StreamFormat {
    Rotation(RotationFormat),
    Vector(VectorFormat),
}

/// The samples of a sub-track, each `sample_size` bytes (`track_stream`).
#[derive(Clone, Debug)]
pub(crate) struct TrackStream {
    samples: Vec<u8>,
    pub num_samples_allocated: u32,
    pub num_samples: u32,
    pub sample_size: u32,
    pub sample_rate: f32,
    pub format: StreamFormat,
    pub bit_rate: u8,
}

/// `track_stream::k_padding`: a vector can be read past the last packed sample.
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

    /// A stream with no samples, the default value of the C++ streams.
    pub fn empty(format: StreamFormat) -> Self {
        Self {
            samples: Vec::new(),
            num_samples_allocated: 0,
            num_samples: 0,
            sample_size: 0,
            sample_rate: 0.0,
            format,
            bit_rate: 0,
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

    pub fn rotation_format(&self) -> RotationFormat {
        match self.format {
            StreamFormat::Rotation(format) => format,
            StreamFormat::Vector(_) => RotationFormat::QuatfFull,
        }
    }

    pub fn vector_format(&self) -> VectorFormat {
        match self.format {
            StreamFormat::Vector(format) => format,
            StreamFormat::Rotation(_) => VectorFormat::Vector3fFull,
        }
    }

    pub fn is_bit_rate_variable(&self) -> bool {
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
        let bytes = &self.samples[offset..offset + 16];
        let lane =
            |i: usize| f32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        Vector4f::new(lane(0), lane(4), lane(8), lane(12))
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

    /// `rotation_track_stream::get_sample`
    #[inline(always)]
    pub fn rotation(&self, sample_index: u32) -> Quatf {
        let rotation = self.raw_vector(sample_index);
        match self.rotation_format() {
            RotationFormat::QuatfFull => Quatf::from_vector(rotation),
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

    /// `strip_last_sample`
    pub fn strip_last_sample(&mut self) {
        if self.num_samples_allocated <= 1 {
            return;
        }
        self.num_samples = self.num_samples_allocated - 1;
    }
}

/// `track_stream_range`
#[derive(Clone, Copy, Debug)]
pub(crate) struct TrackStreamRange {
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

    pub fn center(&self) -> Vector4f {
        self.extent.mul_add_scalar(0.5, self.min)
    }

    pub fn is_constant(&self, threshold: f32) -> bool {
        let (min, max, extent) = (
            self.min.to_array(),
            self.max.to_array(),
            self.extent.to_array(),
        );
        if threshold == 0.0 {
            (0..4).all(|i| min[i] == max[i])
        } else {
            extent.iter().all(|&e| e <= threshold)
        }
    }
}

/// `transform_range`
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TransformRange {
    pub rotation: TrackStreamRange,
    pub translation: TrackStreamRange,
    pub scale: TrackStreamRange,
}

/// The sub-tracks of a transform in a segment (`transform_streams`).
#[derive(Clone, Debug)]
pub(crate) struct TransformStreams {
    pub default_value: Vqvf,
    pub constant_rotation: Vector4f,
    pub constant_translation: Vector4f,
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
    pub rotation_dropped_component: u8,
}

impl TransformStreams {
    pub fn is_stripped_from_output(&self) -> bool {
        self.output_index == INVALID_TRACK_INDEX
    }

    /// `duplicate`: the dropped component is not copied.
    pub fn duplicate(&self) -> Self {
        Self {
            rotations: self.rotations.duplicate(),
            translations: self.translations.duplicate(),
            scales: self.scales.duplicate(),
            rotation_dropped_component: 3,
            ..self.clone_header()
        }
    }

    fn clone_header(&self) -> Self {
        Self {
            rotations: TrackStream::empty(self.rotations.format),
            translations: TrackStream::empty(self.translations.format),
            scales: TrackStream::empty(self.scales.format),
            ..*self
        }
    }
}

/// `keyframe_stripping_metadata_t`
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct KeyframeStrippingMetadata {
    /// Clip relative keyframe index, segment relative until `sort_contributing_error`
    pub keyframe_index: u32,
    pub segment_index: u32,
    /// In which order to strip the keyframes, `u32::MAX` when the keyframe cannot be stripped
    pub stripping_index: u32,
    /// The error that remains when the keyframe is removed, in playback units
    pub stripping_error: f32,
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
pub(crate) struct SegmentContext {
    pub bone_streams: Vec<TransformStreams>,
    pub ranges: Vec<TransformRange>,
    pub contributing_error: Vec<KeyframeStrippingMetadata>,
    pub num_samples_allocated: u32,
    pub num_samples: u32,
    pub num_bones: u32,
    pub clip_sample_offset: u32,
    pub segment_index: u32,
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
    pub segment_data_size: u32,
    pub total_header_size: u32,
}

/// `transform_metadata`
#[derive(Clone, Copy, Debug)]
pub(crate) struct TransformMetadata {
    /// The leaf chain that holds this transform (`transform_chain`), an index in `leaf_transform_chains`.
    pub transform_chain: Option<u32>,
    pub parent_index: u32,
    pub precision: f32,
    pub shell_distance: f32,
}

/// `rigid_shell_metadata_t`
#[derive(Clone, Copy, Debug)]
pub(crate) struct RigidShellMetadata {
    pub local_shell_distance: f32,
    pub precision: f32,
    pub dominant_transform_index: u32,
    pub scale_floor: [f32; 3],
    pub needs_scale_clamp: bool,
}

impl RigidShellMetadata {
    /// `load_scale_floor`
    pub fn scale_floor(&self) -> Vector4f {
        Vector4f::new(
            self.scale_floor[0],
            self.scale_floor[1],
            self.scale_floor[2],
            0.0,
        )
    }
}

/// `clamp_scale_to_floor`: a scale with a magnitude below the floor gets the signed floor.
pub(crate) fn clamp_scale_to_floor(scale: Vector4f, scale_floor: Vector4f) -> Vector4f {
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

/// `clip_context`
#[derive(Clone, Debug, Default)]
pub(crate) struct ClipContext {
    pub segments: Vec<SegmentContext>,
    pub ranges: Vec<TransformRange>,
    pub metadata: Vec<TransformMetadata>,
    /// One sorted list of transform indices per leaf (`leaf_transform_chains`, a bitset per leaf in C++).
    pub leaf_transform_chains: Vec<Vec<u32>>,
    pub sorted_transforms_parent_first: Vec<u32>,
    pub clip_shell_metadata: Rc<[RigidShellMetadata]>,
    pub topology: Rc<ClipTopology>,
    pub contributing_error: Vec<KeyframeStrippingMetadata>,
    pub rotation_dropped_components: Vec<u8>,
    pub num_bones: u32,
    pub num_samples_allocated: u32,
    pub num_samples: u32,
    pub sample_rate: f32,
    pub duration: f32,
    pub looping_policy: SampleLoopingPolicy,
    pub additive_format: AdditiveClipFormat,
    pub default_scale: f32,
    pub playback_scale: f32,
    pub are_rotations_normalized: bool,
    pub are_translations_normalized: bool,
    pub are_scales_normalized: bool,
    pub has_scale: bool,
    pub has_uniform_scale: bool,
    pub has_additive_base: bool,
    pub has_stripped_keyframes: bool,
    pub num_leaf_transforms: u32,
    pub decomp_touched_bytes: u32,
    pub decomp_touched_cache_lines: u32,
}

impl Default for SampleLoopingPolicy {
    fn default() -> Self {
        Self::Clamp
    }
}

impl ClipContext {
    pub fn num_segments(&self) -> u32 {
        self.segments.len() as u32
    }

    /// `get_bone_chain`: the transforms of the leaf chain of `bone_index`, up to `bone_index`.
    pub fn bone_chain(&self, bone_index: u32) -> impl Iterator<Item = u32> + '_ {
        let chain = self.metadata[bone_index as usize]
            .transform_chain
            .map_or(
                &[][..],
                |leaf| &self.leaf_transform_chains[leaf as usize][..],
            );
        chain
            .iter()
            .copied()
            .take_while(move |&index| index <= bone_index)
    }

    /// `initialize_clip_context`: returns the context and whether all the samples are finite.
    pub fn new(
        track_list: &TrackArray,
        rotation_format: RotationFormat,
        additive_format: AdditiveClipFormat,
        default_scale: f32,
        is_additive_base: bool,
        space: TransformSpace,
    ) -> (Self, bool) {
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
                precision: desc.precision / track_list.playback_scale(),
                shell_distance: desc.shell_distance,
            });
        }

        let segment = SegmentContext {
            bone_streams,
            num_samples_allocated: num_samples,
            num_samples,
            num_bones: num_transforms,
            ..Default::default()
        };

        let mut context = Self {
            segments: vec![segment],
            metadata,
            sorted_transforms_parent_first: (0..num_transforms).collect(),
            num_bones: num_transforms,
            num_samples_allocated: num_samples,
            num_samples,
            sample_rate,
            duration: track_list.finite_duration(),
            looping_policy: track_list.looping_policy(),
            additive_format,
            default_scale: clip_default_scale,
            playback_scale: track_list.playback_scale(),
            has_scale: true, // Scale detection is handled during sub-track compacting
            has_uniform_scale: !track_list.is_empty() && track_list.track_type() == TrackType::Vqsf,
            has_additive_base: additive_format != AdditiveClipFormat::None,
            ..Default::default()
        };

        if num_transforms != 0 {
            let mut is_leaf = vec![true; num_transforms as usize];
            for meta in &context.metadata {
                if meta.parent_index != INVALID_TRACK_INDEX {
                    is_leaf[meta.parent_index as usize] = false;
                }
            }
            for transform_index in 0..num_transforms {
                if !is_leaf[transform_index as usize] {
                    continue;
                }
                let leaf_index = context.leaf_transform_chains.len() as u32;
                let mut chain = Vec::new();
                let mut chain_bone_index = transform_index;
                while chain_bone_index != INVALID_TRACK_INDEX {
                    chain.push(chain_bone_index);
                    let meta = &mut context.metadata[chain_bone_index as usize];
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
pub(crate) fn transform_track_desc(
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

/// `transform_space_context_t`: the space of the clip and the poses of its additive base.
pub(crate) struct SpaceContext<'a> {
    space: TransformSpace,
    base_format: AdditiveClipFormat,
    base_adapter: Option<&'a dyn TransformBaseAdapter>,
    num_transforms: u32,
    num_base_samples: u32,
    base_poses: Vec<Vqvf>,
    base_sample_indices: Vec<u32>,
}

impl<'a> SpaceContext<'a> {
    /// `transform_space_context_t::initialize`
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
        for base_sample_index in 0..num_base_samples {
            for transform_index in 0..num_transforms {
                result
                    .base_poses
                    .push(base_clip.transform_sample(transform_index, base_sample_index));
            }
        }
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
        result.base_sample_indices = (0..clip_num_samples)
            .map(|clip_sample_index| {
                let sample_time = (clip_sample_index as f32 / clip_sample_rate).min(clip_duration);
                let base_sample_time =
                    base_sample_time(sample_time, clip_duration, num_base_samples, base_duration);
                uniform_sample_key(num_base_samples, base_clip.sample_rate, base_sample_time)
            })
            .collect();
        result
    }

    pub fn space(&self) -> TransformSpace {
        self.space
    }

    pub fn has_base(&self) -> bool {
        self.base_format != AdditiveClipFormat::None
    }

    pub fn base_pose(&self, clip_sample_index: u32) -> &[Vqvf] {
        let base_sample_index = self.base_sample_indices[clip_sample_index as usize] as usize;
        let n = self.num_transforms as usize;
        &self.base_poses[base_sample_index * n..base_sample_index * n + n]
    }

    /// `apply_base`
    pub fn apply_base(
        &self,
        clip_sample_index: u32,
        transform_index: u32,
        transform: &Vqvf,
    ) -> Vqvf {
        let base_transform = &self.base_pose(clip_sample_index)[transform_index as usize];
        self.combine_with_base(transform_index, base_transform, transform)
    }

    /// `combine_with_base`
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

/// `get_base_sample_time`
pub(crate) fn base_sample_time(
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
pub(crate) fn uniform_sample_key(num_samples: u32, sample_rate: f32, sample_time: f32) -> u32 {
    let samples = find_linear_interpolation_samples_with_sample_rate(
        num_samples,
        sample_rate,
        sample_time,
        SampleRoundingPolicy::Nearest,
        SampleLoopingPolicy::Clamp,
    );
    if samples.interpolation_alpha == 0.0 {
        samples.sample_index0
    } else {
        samples.sample_index1
    }
}

/// `sort_transforms_parent_first` of `transform_space_context.h`.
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
            for transform_index in 0..num_transforms {
                if !is_sorted[transform_index] {
                    order.push(transform_index as u32);
                }
            }
        }
    }
    order
}

/// `mul_in_space`
pub(crate) fn mul_in_space(space: TransformSpace, transform: &Vqvf, parent_object: &Vqvf) -> Vqvf {
    if space == TransformSpace::MeshRotation {
        let mut local = *transform;
        local.rotation =
            quat_mul(transform.rotation, parent_object.rotation.conjugate()).normalize();
        let product = super::rtm::vqv_mul(&local, parent_object);
        return Vqvf {
            rotation: transform.rotation,
            ..product
        };
    }
    let product = super::rtm::vqv_mul(transform, parent_object);
    Vqvf {
        rotation: product.rotation.normalize(),
        ..product
    }
}

/// Converts a local pose into `space` in place, with the parents first (`sort_transforms_parent_first` and
/// `local_to_space`).
pub fn convert_pose_to_space(space: TransformSpace, pose: &mut [Vqvf], parent_indices: &[u32]) {
    let order = sort_transforms_parent_first(parent_indices);
    local_to_space(space, pose, parent_indices, &order);
}

/// `local_to_space`: converts a local pose in place.
fn local_to_space(space: TransformSpace, pose: &mut [Vqvf], parent_indices: &[u32], order: &[u32]) {
    let num_transforms = pose.len();
    for &transform_index in order {
        let transform_index = transform_index as usize;
        let parent_index = parent_indices[transform_index];
        if parent_index == INVALID_TRACK_INDEX || parent_index as usize >= num_transforms {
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
                transform.rotation = quat_mul(transform.rotation, parent.rotation).normalize();
            }
            TransformSpace::Local => {}
        }
    }
}

/// `k_min_scale_floor_threshold`
const MIN_SCALE_FLOOR_THRESHOLD: f32 = 1.0e-4;

/// `compute_clip_shell_distances` with the clip context adapter.
pub(crate) fn compute_clip_shell_distances(
    raw_clip: &ClipContext,
    space_context: &SpaceContext,
) -> Vec<RigidShellMetadata> {
    let num_transforms = raw_clip.num_bones as usize;
    let num_samples = raw_clip.num_samples;
    if num_transforms == 0 || num_samples == 0 {
        return Vec::new();
    }
    let has_additive_base = space_context.has_base();
    let topology = &raw_clip.topology;
    let mut max_translation_lengths = vec![0.0_f32; num_transforms];
    let mut min_abs_scales = vec![Vector4f::splat(f32::MAX); num_transforms];
    let mut max_abs_scales = vec![Vector4f::zero(); num_transforms];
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
        let shell_distance = max_translation_lengths[transform_index]
            + (max_scale * transform_shell.local_shell_distance);
        let min_precision = scalar_min(transform_shell.precision, parent_shell.precision);
        let scaled_shell_distance = shell_distance * (min_precision / transform_shell.precision);
        let scaled_parent_shell_distance =
            parent_shell.local_shell_distance * (min_precision / parent_shell.precision);
        if scaled_shell_distance > scaled_parent_shell_distance {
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
pub(crate) fn scalar_max(lhs: f32, rhs: f32) -> f32 {
    if lhs > rhs { lhs } else { rhs }
}

/// `rtm::scalar_min` (SSE: `a < b ? a : b`).
#[inline(always)]
pub(crate) fn scalar_min(lhs: f32, rhs: f32) -> f32 {
    if lhs < rhs { lhs } else { rhs }
}

impl SpaceContext<'_> {
    pub fn num_base_samples(&self) -> u32 {
        self.num_base_samples
    }

    pub fn base_pose_at_base_sample(&self, base_sample_index: u32) -> &[Vqvf] {
        let n = self.num_transforms as usize;
        let start = base_sample_index as usize * n;
        &self.base_poses[start..start + n]
    }
}
