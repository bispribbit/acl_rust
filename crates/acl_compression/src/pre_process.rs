// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Pre-processing of raw tracks before compression: port of `pre_process.h`, `pre_process.impl.h`,
//! `pre_process.common.h`, `pre_process.scalar.h` and `pre_process.transform.h`.
#![expect(
    clippy::float_cmp,
    reason = "bit-exact port: these comparisons are exact in the C++ library, a tolerance would change the output"
)]

use alloc::{rc::Rc, vec, vec::Vec};
use core::ops::Sub as _;

use super::clip_context::{
    ClipContext, RigidShellMetadata, SpaceContext, clamp_scale_to_floor,
    compute_clip_shell_distances, transform_track_desc,
};
use super::compress::CompressError;
use super::metric::{ErrorMetric, TransformBase, Xform};
use super::rtm::{vector_max, vector_min};
use super::settings::{AdditiveClipFormat, TransformRuntimeType, TransformSpace};
use super::topology::ClipTopology;
use super::track::{ExtendedSample, Track, TrackSamples};
use super::track_array::TrackArray;
use super::transform_passes::{is_clip_looping, quat_ensure_positive_w};
use acl_core::math::quatf::quat_normalize_stable;
use acl_core::math::transform::{Vqf, Vqsf, Vqvf, quat_is_normalized};
use acl_core::math::{Quatf, Vector4f};
use acl_core::types::{INVALID_TRACK_INDEX, RotationFormat, SampleLoopingPolicy, TrackType};

/// `pre_process_actions`: the pre-processing actions, a set of flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PreProcessActions(u32);

impl PreProcessActions {
    pub const NONE: Self = Self(0x00);
    /// Normalizes the rotations that are not normalized (lossy).
    pub const NORMALIZE_ROTATIONS: Self = Self(0x01);
    /// Ensures that the rotations have a positive W component (lossless).
    pub const ENSURE_QUAT_W_POSITIVE: Self = Self(0x02);
    /// Copies the first sample into the last sample when the clip loops (lossy).
    pub const OPTIMIZE_LOOPING: Self = Self(0x04);
    /// Replaces the samples of constant sub-tracks with their first sample (lossy).
    pub const SANITIZE_CONSTANT_TRACKS: Self = Self(0x08);
    /// Replaces the samples of default sub-tracks with their default value (lossy).
    pub const SANITIZE_DEFAULT_TRACKS: Self = Self(0x10);
    /// Converts the transform tracks into `transform_type` when the precision allows it.
    pub const CONVERT_TRANSFORM_TYPE: Self = Self(0x20);
    /// Replaces the identity rotations with a W of -1.0 or 1.0 by the exact identity (lossy).
    pub const SANITIZE_IDENTITY_ROTATIONS: Self = Self(0x40);
    pub const RECOMMENDED: Self = Self(0x01 | 0x40 | 0x04 | 0x08 | 0x10);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

impl core::ops::BitOr for PreProcessActions {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl core::ops::BitOrAssign for PreProcessActions {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// `pre_process_precision_policy`
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PreProcessPrecisionPolicy {
    /// Only the actions that do not change the samples run.
    #[default]
    Lossless,
    /// The lossy actions run as long as the error stays within the precision of each track.
    Lossy,
}

/// `pre_process_settings_t`
#[derive(Clone, Copy)]
pub struct PreProcessSettings<'a> {
    pub actions: PreProcessActions,
    pub precision_policy: PreProcessPrecisionPolicy,
    pub transform_runtime_type: TransformRuntimeType,
    /// The type `PreProcessActions::CONVERT_TRANSFORM_TYPE` converts the transform tracks into.
    pub transform_type: TrackType,
    pub transform_base: TransformBase<'a>,
}

impl Default for PreProcessSettings<'_> {
    fn default() -> Self {
        Self {
            actions: PreProcessActions::RECOMMENDED,
            precision_policy: PreProcessPrecisionPolicy::Lossless,
            transform_runtime_type: TransformRuntimeType::Automatic,
            transform_type: TrackType::Vqvf,
            transform_base: TransformBase::default(),
        }
    }
}

/// `pre_process_context_t`: the shell metadata, the topology and the space context are computed once,
/// the first time an action needs them.
struct PreProcessContext<'a> {
    settings: PreProcessSettings<'a>,
    error_metric: ErrorMetric<'a>,
    base_clip: Option<ClipContext>,
    shell_metadata: Option<Rc<[RigidShellMetadata]>>,
    topology: Option<Rc<ClipTopology>>,
    space_context: Option<SpaceContext<'a>>,
}

impl PreProcessContext<'_> {
    fn base_default_scale(&self) -> f32 {
        self.settings.transform_base.default_scale()
    }

    fn topology(&mut self, track_list: &TrackArray) -> Rc<ClipTopology> {
        Rc::clone(self.topology.get_or_insert_with(|| {
            Rc::new(ClipTopology::build(
                track_list,
                track_list.transform_space(),
            ))
        }))
    }

    fn ensure_space_context(&mut self, track_list: &TrackArray) {
        if self.space_context.is_some() {
            return;
        }
        let base = self.settings.transform_base;
        if base.format != AdditiveClipFormat::None && self.base_clip.is_none() {
            // `transform_track_array_adapter_t(base tracks, none, 1.0)`
            self.base_clip = base.tracks.map(|tracks| {
                ClipContext::new(
                    tracks,
                    RotationFormat::QuatfFull,
                    1.0,
                    true,
                    TransformSpace::Local,
                )
                .0
            });
        }
        // SAFETY of the lifetime: the base clip lives in `self` as long as the space context, which only
        // copies the base poses out of it during construction
        let space_context = SpaceContext::new(
            track_list.transform_space(),
            &base,
            self.base_clip.as_ref(),
            track_list,
            track_list.num_samples_per_track(),
            track_list.sample_rate(),
            track_list.finite_duration(),
        );
        self.space_context = Some(space_context);
    }

    /// A clip context of the samples of the track list, `transform_track_array_adapter_t`
    fn clip_adapter(&mut self, track_list: &TrackArray) -> ClipContext {
        let base = self.settings.transform_base;
        let (mut clip, _) = ClipContext::new(
            track_list,
            RotationFormat::QuatfFull,
            base.default_scale(),
            false,
            track_list.transform_space(),
        );
        clip.topology = self.topology(track_list);
        clip
    }

    fn shell_metadata(&mut self, track_list: &TrackArray) -> Rc<[RigidShellMetadata]> {
        if let Some(shell_metadata) = &self.shell_metadata {
            return Rc::clone(shell_metadata);
        }
        self.ensure_space_context(track_list);
        let clip = self.clip_adapter(track_list);
        let shell_metadata: Rc<[RigidShellMetadata]> =
            compute_clip_shell_distances(&clip, self.space_context.as_ref().expect("initialized"))
                .into();
        self.shell_metadata = Some(Rc::clone(&shell_metadata));
        shell_metadata
    }

    fn is_lossy(&self) -> bool {
        self.settings.precision_policy == PreProcessPrecisionPolicy::Lossy
    }
}

/// `pre_process_lossy_test_context_t`: tests whether a lossy version of a track keeps the error of each
/// sample within the precision of the track.
struct LossyTestContext {
    shell_metadata: Rc<[RigidShellMetadata]>,
    vq_scale: Vector4f,
    prepared_transform_index: u32,
    parent_indices: Vec<u32>,
    chain_indices: Vec<u32>,
    local_pose: Vec<Vqvf>,
    local_pose_converted: Vec<Xform>,
    object_pose: Vec<Xform>,
    parent_object_transforms: Vec<Xform>,
}

#[expect(
    clippy::indexing_slicing,
    reason = "inner loop of the lossy pre-process actions, as hot as the constant sub-track compaction; indices come from the clip topology"
)]
impl LossyTestContext {
    fn new(context: &mut PreProcessContext, track_list: &TrackArray) -> Self {
        let num_transforms = track_list.num_tracks() as usize;
        let topology = context.topology(track_list);
        let shell_metadata = context.shell_metadata(track_list);
        Self {
            shell_metadata,
            vq_scale: Vector4f::splat(context.base_default_scale()),
            prepared_transform_index: INVALID_TRACK_INDEX,
            parent_indices: topology.transforms.iter().map(|t| t.parent_index).collect(),
            chain_indices: Vec::with_capacity(num_transforms),
            local_pose: vec![Vqvf::identity(); num_transforms],
            local_pose_converted: vec![Xform::default(); num_transforms],
            object_pose: vec![Xform::default(); num_transforms],
            parent_object_transforms: vec![
                Xform::default();
                track_list.num_samples_per_track() as usize
            ],
        }
    }

    /// `is_lossy_track_within_precision`
    fn is_lossy_track_within_precision(
        &mut self,
        context: &PreProcessContext,
        track_list: &TrackArray,
        track_index: u32,
        lossy_transform_fn: impl Fn(&Vqvf) -> Vqvf,
        clamp_self_scale: bool,
    ) -> bool {
        self.prepare_track(context, track_list, track_index);
        let ti = track_index as usize;
        let shell = self.shell_metadata[ti];
        let parent_index = self.parent_indices[ti];
        let track = track_list.track(track_index);
        let precision_sq = shell.precision * shell.precision;
        let dirty = [track_index];
        for sample_index in 0..track_list.num_samples_per_track() {
            if parent_index != INVALID_TRACK_INDEX {
                self.object_pose[parent_index as usize] =
                    self.parent_object_transforms[sample_index as usize];
            }
            let raw_transform = track.transform_sample(sample_index, self.vq_scale);
            self.local_pose[ti] = raw_transform;
            self.update_object_pose(context, &dirty, sample_index, clamp_self_scale);
            let raw_object_transform = self.object_pose[ti];

            self.local_pose[ti] = lossy_transform_fn(&raw_transform);
            self.update_object_pose(context, &dirty, sample_index, clamp_self_scale);
            let error_sq = context.error_metric.error_squared(
                true,
                shell.local_shell_distance,
                &raw_object_transform,
                &self.object_pose[ti],
            );
            if error_sq > precision_sq {
                return false;
            }
        }
        true
    }

    /// `prepare_track` and `prepare_sample`: the object space transforms of the parent at each sample.
    fn prepare_track(
        &mut self,
        context: &PreProcessContext,
        track_list: &TrackArray,
        track_index: u32,
    ) {
        if track_index == self.prepared_transform_index {
            return;
        }
        self.prepared_transform_index = track_index;
        let parent_index = self.parent_indices[track_index as usize];
        if parent_index == INVALID_TRACK_INDEX {
            return; // The root has no parent: its local and object space transforms are equal
        }
        let mut chain = core::mem::take(&mut self.chain_indices);
        chain.clear();
        let mut chain_index = parent_index;
        while chain_index != INVALID_TRACK_INDEX {
            chain.push(chain_index);
            chain_index = self.parent_indices[chain_index as usize];
        }
        chain.reverse();
        for sample_index in 0..track_list.num_samples_per_track() {
            for &chain_transform_index in &chain {
                self.local_pose[chain_transform_index as usize] = track_list.tracks()
                    [chain_transform_index as usize]
                    .transform_sample(sample_index, self.vq_scale);
            }
            self.update_object_pose(context, &chain, sample_index, true);
            self.parent_object_transforms[sample_index as usize] =
                self.object_pose[parent_index as usize];
        }
        self.chain_indices = chain;
    }

    fn update_object_pose(
        &mut self,
        context: &PreProcessContext,
        dirty: &[u32],
        sample_index: u32,
        clamp_scales: bool,
    ) {
        let space_context = context.space_context.as_ref().expect("initialized");
        let error_metric = &context.error_metric;
        if space_context.has_base() {
            error_metric.apply_additive_to_base(
                true,
                dirty,
                space_context.base_pose(sample_index),
                &mut self.local_pose,
            );
        }
        if clamp_scales {
            for &dirty_index in dirty {
                let shell = &self.shell_metadata[dirty_index as usize];
                if shell.needs_scale_clamp {
                    let local = &mut self.local_pose[dirty_index as usize];
                    local.scale = clamp_scale_to_floor(local.scale, shell.scale_floor());
                }
            }
        }
        error_metric.convert_transforms(
            true,
            dirty,
            &self.local_pose,
            &mut self.local_pose_converted,
        );
        error_metric.local_to_object_space(
            true,
            dirty,
            &self.parent_indices,
            &self.local_pose_converted,
            &mut self.object_pose,
        );
    }
}

/// `pre_process_are_samples_constant`: whether the sub-track can be replaced by `reference`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SubTrack {
    Rotation,
    Translation,
    Scale,
}

fn are_samples_constant(
    test_context: &mut LossyTestContext,
    context: &PreProcessContext,
    track_list: &TrackArray,
    track_index: u32,
    reference: Vector4f,
    sub_track: SubTrack,
) -> bool {
    let lossy_fn = |raw: &Vqvf| {
        let mut lossy = *raw;
        match sub_track {
            SubTrack::Rotation => lossy.rotation = Quatf::from_vector(reference),
            SubTrack::Translation => lossy.translation = reference,
            SubTrack::Scale => lossy.scale = reference,
        }
        lossy
    };
    test_context.is_lossy_track_within_precision(
        context,
        track_list,
        track_index,
        lossy_fn,
        sub_track == SubTrack::Rotation,
    )
}

// Access to the samples of the three transform track types

fn rotation_at(track: &Track, sample_index: usize) -> Quatf {
    let rotation = match track.samples() {
        TrackSamples::Vqv(v) => v.get(sample_index).map(|sample| sample.rotation),
        TrackSamples::Vq(v) => v.get(sample_index).map(|sample| sample.rotation),
        TrackSamples::Vqs(v) => v.get(sample_index).map(|sample| sample.rotation),
        _ => None,
    };
    rotation.expect("a sample index within a transform track")
}

/// Calls `f` with every rotation of a transform track; other track types have none.
fn for_each_rotation_mut(track: &mut Track, mut f: impl FnMut(&mut Quatf)) {
    match track.samples_mut() {
        TrackSamples::Vqv(v) => v.iter_mut().for_each(|s| f(&mut s.rotation)),
        TrackSamples::Vq(v) => v.iter_mut().for_each(|s| f(&mut s.rotation)),
        TrackSamples::Vqs(v) => v.iter_mut().for_each(|s| f(&mut s.rotation)),
        _ => {}
    }
}

/// `pre_process_get_sample_translation`: the translation, with the uniform scale in [w] for `vqsf`.
fn translation_at(track: &Track, sample_index: usize) -> Vector4f {
    let translation = match track.samples() {
        TrackSamples::Vqv(v) => v.get(sample_index).map(|sample| sample.translation),
        TrackSamples::Vq(v) => v.get(sample_index).map(|sample| sample.translation),
        TrackSamples::Vqs(v) => v.get(sample_index).map(|sample| sample.translation_scale),
        _ => None,
    };
    translation.expect("a sample index within a transform track")
}

/// `pre_process_set_sample_translation` for every sample; other track types have no translation.
fn set_translations(track: &mut Track, translation: Vector4f) {
    match track.samples_mut() {
        TrackSamples::Vqv(v) => v.iter_mut().for_each(|s| s.translation = translation),
        TrackSamples::Vq(v) => v.iter_mut().for_each(|s| s.translation = translation),
        TrackSamples::Vqs(v) => v
            .iter_mut()
            .for_each(|s| s.translation_scale = with_w(translation, s.translation_scale.w())),
        _ => {}
    }
}

/// `pre_process_set_sample_scale` for every sample; `vqf` and non transform tracks have no scale.
fn set_scales(track: &mut Track, scale: Vector4f) {
    match track.samples_mut() {
        TrackSamples::Vqv(v) => v.iter_mut().for_each(|s| s.scale = scale),
        TrackSamples::Vqs(v) => v
            .iter_mut()
            .for_each(|s| s.translation_scale = with_w(s.translation_scale, scale.x())),
        _ => {}
    }
}

/// `pre_process_sanitize_identity_rotation`
fn sanitize_identity_rotation(rotation: Quatf) -> Quatf {
    let w = rotation.to_vector().w();
    if w != 1.0 && w != -1.0 {
        return rotation;
    }
    Quatf::new(0.0, 0.0, 0.0, w)
}

/// `rtm::quat_near_equal(lhs, rhs, 0.0)`
fn quat_equal_exact(lhs: Quatf, rhs: Quatf) -> bool {
    let (a, b) = (lhs.to_vector().to_array(), rhs.to_vector().to_array());
    a.iter().zip(&b).all(|(a, b)| (a - b).abs() <= 0.0)
}

/// `pre_process_get_uniform_scale`
fn uniform_scale(scale: Vector4f) -> f32 {
    let [x, y, z, _] = scale.to_array();
    if x == y && x == z {
        return x;
    }
    (x + y + z) * (1.0 / 3.0)
}

fn pre_process_normalize_rotations(context: &PreProcessContext, track_list: &mut TrackArray) {
    if !context.is_lossy() {
        return; // This pre-process action is lossy, do nothing
    }
    for track in track_list.tracks_mut() {
        for_each_rotation_mut(track, |rotation| {
            if !quat_is_normalized(*rotation, 0.00001) {
                *rotation = quat_normalize_stable(*rotation);
            }
        });
    }
}

fn pre_process_sanitize_identity_rotations(
    context: &mut PreProcessContext,
    track_list: &mut TrackArray,
) {
    if !context.is_lossy() {
        return; // This pre-process action is lossy, do nothing
    }
    let num_samples = track_list.num_samples_per_track() as usize;
    let mut test_context = LossyTestContext::new(context, track_list);
    for track_index in 0..track_list.num_tracks() {
        let track = track_list.track(track_index);
        let has_changes = (0..num_samples).any(|sample_index| {
            let rotation = rotation_at(track, sample_index);
            !quat_equal_exact(sanitize_identity_rotation(rotation), rotation)
        });
        if !has_changes {
            continue;
        }
        let lossy_fn = |raw: &Vqvf| Vqvf {
            rotation: sanitize_identity_rotation(raw.rotation),
            ..*raw
        };
        if !test_context.is_lossy_track_within_precision(
            context,
            track_list,
            track_index,
            lossy_fn,
            true,
        ) {
            continue;
        }
        for_each_rotation_mut(track_list.track_mut(track_index), |rotation| {
            *rotation = sanitize_identity_rotation(*rotation);
        });
    }
}

fn pre_process_ensure_quat_w_positive(track_list: &mut TrackArray) {
    for track in track_list.tracks_mut() {
        for_each_rotation_mut(track, |rotation| {
            *rotation = quat_ensure_positive_w(*rotation);
        });
    }
}

/// `vector_all_near_equal(lhs, rhs, threshold)` on 4 components
fn all_near_equal4(lhs: Vector4f, rhs: Vector4f, threshold: f32) -> bool {
    let (a, b) = (lhs.to_array(), rhs.to_array());
    a.iter().zip(&b).all(|(a, b)| (a - b).abs() <= threshold)
}

fn scalar_sample_as_vector(samples: &TrackSamples, sample_index: usize) -> Vector4f {
    let value = match samples {
        TrackSamples::Float1(values) => values
            .get(sample_index)
            .map(|&x| Vector4f::new(x, 0.0, 0.0, 0.0)),
        TrackSamples::Float2(values) => values
            .get(sample_index)
            .map(|&[x, y]| Vector4f::new(x, y, 0.0, 0.0)),
        TrackSamples::Float3(values) => values
            .get(sample_index)
            .map(|&[x, y, z]| Vector4f::new(x, y, z, 0.0)),
        TrackSamples::Float4(values) => values
            .get(sample_index)
            .map(|&[x, y, z, w]| Vector4f::new(x, y, z, w)),
        TrackSamples::Float1Ex(values) => values
            .get(sample_index)
            .map(|sample| Vector4f::new(sample.value, 0.0, 0.0, 0.0)),
        TrackSamples::Float2Ex(values) => values.get(sample_index).map(|sample| {
            let [x, y] = sample.value;
            Vector4f::new(x, y, 0.0, 0.0)
        }),
        TrackSamples::Float3Ex(values) => values.get(sample_index).map(|sample| {
            let [x, y, z] = sample.value;
            Vector4f::new(x, y, z, 0.0)
        }),
        TrackSamples::Float4Ex(values) => values.get(sample_index).map(|sample| {
            let [x, y, z, w] = sample.value;
            Vector4f::new(x, y, z, w)
        }),
        TrackSamples::Vector4Ex(values) => values.get(sample_index).map(|sample| sample.value),
        TrackSamples::Vector4(values) => values.get(sample_index).copied(),
        _ => None,
    };
    value.expect("a sample index within a scalar track")
}

/// Copies the sample `src` over the sample `dst`. An extended sample keeps its interpolator
/// (`get_sample_value_ptr`).
fn copy_sample(samples: &mut TrackSamples, src: usize, dst: usize) {
    fn copy<T: Copy>(samples: &mut [T], src: usize, dst: usize) {
        if let Some(&value) = samples.get(src)
            && let Some(sample) = samples.get_mut(dst)
        {
            *sample = value;
        }
    }
    fn copy_value<T: Copy>(samples: &mut [ExtendedSample<T>], src: usize, dst: usize) {
        if let Some(value) = samples.get(src).map(|sample| sample.value)
            && let Some(sample) = samples.get_mut(dst)
        {
            sample.value = value;
        }
    }
    match samples {
        TrackSamples::Float1(v) => copy(v, src, dst),
        TrackSamples::Float2(v) => copy(v, src, dst),
        TrackSamples::Float3(v) => copy(v, src, dst),
        TrackSamples::Float4(v) => copy(v, src, dst),
        TrackSamples::Vector4(v) => copy(v, src, dst),
        TrackSamples::Vqv(v) => copy(v, src, dst),
        TrackSamples::Vq(v) => copy(v, src, dst),
        TrackSamples::Vqs(v) => copy(v, src, dst),
        TrackSamples::Float1Ex(v) => copy_value(v, src, dst),
        TrackSamples::Float2Ex(v) => copy_value(v, src, dst),
        TrackSamples::Float3Ex(v) => copy_value(v, src, dst),
        TrackSamples::Float4Ex(v) => copy_value(v, src, dst),
        TrackSamples::Vector4Ex(v) => copy_value(v, src, dst),
    }
}

fn pre_process_optimize_looping(context: &mut PreProcessContext, track_list: &mut TrackArray) {
    if !context.is_lossy() {
        return; // This pre-process action is lossy, do nothing
    }
    if track_list.looping_policy() == SampleLoopingPolicy::Wrap {
        return; // This track list has already been optimized, the wrapping keyframe has been stripped
    }
    let num_samples = track_list.num_samples_per_track();
    if num_samples <= 1 {
        return; // We need at least two keyframes to detect if we loop or not
    }
    let last_sample_index = num_samples as usize - 1;
    let is_looping = if track_list.track_type().is_transform() {
        let shell_metadata = context.shell_metadata(track_list);
        let mut clip = context.clip_adapter(track_list);
        clip.clip_shell_metadata = shell_metadata;
        is_clip_looping(
            &clip,
            context.space_context.as_ref().expect("initialized"),
            &context.error_metric,
        )
    } else {
        track_list.tracks().iter().all(|track| {
            let precision = track
                .scalar_desc()
                .expect("Expected a scalar track")
                .precision;
            let first = scalar_sample_as_vector(track.samples(), 0);
            let last = scalar_sample_as_vector(track.samples(), last_sample_index);
            all_near_equal4(first, last, precision)
        })
    };
    if is_looping {
        for track in track_list.tracks_mut() {
            copy_sample(track.samples_mut(), 0, last_sample_index);
        }
    }
}

fn pre_process_sanitize_constant_tracks_scalar(track: &mut Track) {
    let num_samples = track.num_samples() as usize;
    let precision = track
        .scalar_desc()
        .expect("Expected a scalar track")
        .precision;
    let mut min = scalar_sample_as_vector(track.samples(), 0);
    let mut max = scalar_sample_as_vector(track.samples(), num_samples - 1);
    for sample_index in 1..num_samples {
        let sample = scalar_sample_as_vector(track.samples(), sample_index);
        min = vector_min(min, sample);
        max = vector_max(max, sample);
    }
    let extent = max.sub(min).to_array();
    if extent.iter().all(|&e| e <= precision) {
        for sample_index in 1..num_samples {
            copy_sample(track.samples_mut(), 0, sample_index);
        }
    }
}

fn pre_process_sanitize_constant_and_default_tracks_transform(
    context: &mut PreProcessContext,
    track_list: &mut TrackArray,
    sanitize_constant: bool,
    sanitize_default: bool,
) {
    let has_scale = track_list.track_type() != TrackType::Vqf;
    let mut test_context = LossyTestContext::new(context, track_list);
    for track_index in 0..track_list.num_tracks() {
        let ti = track_index as usize;
        let track = track_list.track(track_index);
        let desc = *track.transform_desc().expect("Expected a transform track");

        let mut replace_rotation = false;
        let mut new_rotation = rotation_at(track, 0);
        if sanitize_default
            && are_samples_constant(
                &mut test_context,
                context,
                track_list,
                track_index,
                desc.default_value.rotation.to_vector(),
                SubTrack::Rotation,
            )
        {
            replace_rotation = true;
            new_rotation = desc.default_value.rotation;
        } else if sanitize_constant
            && are_samples_constant(
                &mut test_context,
                context,
                track_list,
                track_index,
                new_rotation.to_vector(),
                SubTrack::Rotation,
            )
        {
            replace_rotation = true;
        }

        let mut replace_translation = false;
        let mut new_translation = translation_at(track, 0);
        if sanitize_default
            && are_samples_constant(
                &mut test_context,
                context,
                track_list,
                track_index,
                desc.default_value.translation,
                SubTrack::Translation,
            )
        {
            replace_translation = true;
            new_translation = desc.default_value.translation;
        } else if sanitize_constant
            && are_samples_constant(
                &mut test_context,
                context,
                track_list,
                track_index,
                new_translation,
                SubTrack::Translation,
            )
        {
            replace_translation = true;
        }

        let mut replace_scale = false;
        let mut new_scale = Vector4f::splat(1.0);
        if has_scale {
            let one = Vector4f::splat(1.0);
            let default_scale = transform_track_desc(track_list, ti, one)
                .default_value
                .scale;
            let reference_scale = track.transform_sample(0, one).scale;
            if sanitize_default
                && are_samples_constant(
                    &mut test_context,
                    context,
                    track_list,
                    track_index,
                    default_scale,
                    SubTrack::Scale,
                )
            {
                replace_scale = true;
                new_scale = default_scale;
            } else if sanitize_constant
                && are_samples_constant(
                    &mut test_context,
                    context,
                    track_list,
                    track_index,
                    reference_scale,
                    SubTrack::Scale,
                )
            {
                replace_scale = true;
                new_scale = reference_scale;
            }
        }

        let track = track_list.track_mut(track_index);
        if replace_rotation {
            for_each_rotation_mut(track, |rotation| *rotation = new_rotation);
        }
        if replace_translation {
            set_translations(track, new_translation);
        }
        if replace_scale {
            set_scales(track, new_scale);
        }
    }
}

fn pre_process_sanitize_constant_and_default_tracks(
    context: &mut PreProcessContext,
    track_list: &mut TrackArray,
    sanitize_constant: bool,
    sanitize_default: bool,
) {
    if !context.is_lossy() {
        return; // This pre-process action is lossy, do nothing
    }
    if track_list.track_type().is_transform() {
        pre_process_sanitize_constant_and_default_tracks_transform(
            context,
            track_list,
            sanitize_constant,
            sanitize_default,
        );
    } else if sanitize_constant {
        for track in track_list.tracks_mut() {
            pre_process_sanitize_constant_tracks_scalar(track);
        }
    }
}

/// `pre_process_can_remove_scale`
fn can_remove_scale(context: &mut PreProcessContext, track_list: &TrackArray) -> bool {
    let is_lossy = context.is_lossy();
    let identity_scale = Vector4f::splat(context.base_default_scale());
    let num_samples = track_list.num_samples_per_track();
    let mut test_context = None;
    for track_index in 0..track_list.num_tracks() {
        let track = track_list.track(track_index);
        let identity = identity_scale.to_array();
        let is_identity = (0..num_samples).all(|sample_index| {
            let scale = track
                .transform_sample(sample_index, identity_scale)
                .scale
                .to_array();
            scale
                .iter()
                .zip(&identity)
                .take(3)
                .all(|(scale, identity)| (scale - identity).abs() <= 0.0)
        });
        if is_identity {
            continue; // The samples have no scale
        }
        if !is_lossy {
            return false; // This track needs its scale
        }
        let test_context =
            test_context.get_or_insert_with(|| LossyTestContext::new(context, track_list));
        if !are_samples_constant(
            test_context,
            context,
            track_list,
            track_index,
            identity_scale,
            SubTrack::Scale,
        ) {
            return false; // This track needs its scale
        }
    }
    true
}

/// `pre_process_can_use_uniform_scale`
fn can_use_uniform_scale(context: &mut PreProcessContext, track_list: &TrackArray) -> bool {
    let is_lossy = context.is_lossy();
    let mut test_context = None;
    for (track_index, track) in track_list.tracks().iter().enumerate() {
        let samples = track.vqvf_samples().expect("Expected vqvf tracks");
        let is_uniform = samples.iter().all(|sample| {
            let [x, y, z, _] = sample.scale.to_array();
            x == y && x == z
        });
        if is_uniform {
            continue; // The samples have a uniform scale
        }
        if !is_lossy {
            return false; // This track needs its non-uniform scale
        }
        let test_context =
            test_context.get_or_insert_with(|| LossyTestContext::new(context, track_list));
        let lossy_fn = |raw: &Vqvf| Vqvf {
            scale: Vector4f::splat(uniform_scale(raw.scale)),
            ..*raw
        };
        if !test_context.is_lossy_track_within_precision(
            context,
            track_list,
            track_index as u32,
            lossy_fn,
            false,
        ) {
            return false; // This track needs its non-uniform scale
        }
    }
    true
}

/// `pre_process_get_scale_rank`
const fn scale_rank(track_type: TrackType) -> u32 {
    match track_type {
        TrackType::Vqf => 0,
        TrackType::Vqsf => 1,
        _ => 2,
    }
}

/// `pre_process_convert_transform_type`
fn pre_process_convert_transform_type(
    context: &mut PreProcessContext,
    track_list: &mut TrackArray,
) {
    let source_type = track_list.track_type();
    let target_type = context.settings.transform_type;
    if source_type == target_type {
        return; // Nothing to do
    }
    if scale_rank(target_type) < scale_rank(source_type) {
        let can_convert = if target_type == TrackType::Vqf {
            can_remove_scale(context, track_list)
        } else {
            can_use_uniform_scale(context, track_list)
        };
        if !can_convert {
            return;
        }
    }

    // pre_process_build_transform_tracks
    let identity_scale = Vector4f::splat(context.base_default_scale());
    let num_samples = track_list.num_samples_per_track();
    let sample_rate = track_list.sample_rate();
    let tracks: Vec<Track> = (0..track_list.num_tracks() as usize)
        .map(|track_index| {
            let track = track_list.track(track_index as u32);
            let mut desc = transform_track_desc(track_list, track_index, identity_scale);
            let transforms = (0..num_samples)
                .map(|sample_index| track.transform_sample(sample_index, identity_scale));
            let samples = match target_type {
                TrackType::Vqf => {
                    // A VQ track has no scale, ACL ignores the scale of its default value
                    desc.default_value.scale = Vector4f::splat(1.0);
                    TrackSamples::Vq(
                        transforms
                            .map(|t| Vqf {
                                rotation: t.rotation,
                                translation: t.translation,
                            })
                            .collect(),
                    )
                }
                TrackType::Vqsf => {
                    desc.default_value.scale =
                        Vector4f::splat(uniform_scale(desc.default_value.scale));
                    TrackSamples::Vqs(
                        transforms
                            .map(|t| Vqsf {
                                rotation: t.rotation,
                                translation_scale: with_w(t.translation, uniform_scale(t.scale)),
                            })
                            .collect(),
                    )
                }
                _ => TrackSamples::Vqv(transforms.collect()),
            };
            let mut new_track = Track::new_transform(desc, samples, sample_rate);
            new_track.set_name(track.name());
            new_track
        })
        .collect();
    let mut new_track_list = TrackArray::from_tracks(tracks);
    new_track_list.set_name(track_list.name());
    new_track_list.set_looping_policy(track_list.looping_policy());
    new_track_list.set_transform_space(track_list.transform_space());
    new_track_list.set_playback_scale(track_list.playback_scale());
    *track_list = new_track_list;
}

/// `pre_process_track_list`: modifies raw tracks to make them easier to compress, see `PreProcessActions`.
///
/// # Errors
/// When the settings or the base are not valid for the track list.
pub fn pre_process_track_list(
    settings: &PreProcessSettings,
    track_list: &mut TrackArray,
) -> Result<(), CompressError> {
    let source_type = if track_list.is_empty() {
        TrackType::Vqvf
    } else {
        track_list.track_type()
    };
    let mut error_metric = ErrorMetric::new(
        settings.transform_runtime_type,
        None,
        track_list,
        settings.transform_base,
    )?;
    // The runtime error metric of pre-processing uses the selection with scale
    error_metric.set_clip_has_scale(true);
    _ = source_type;

    if track_list.is_empty() || track_list.num_samples_per_track() == 0 {
        return Ok(()); // No tracks or no samples, nothing to do
    }
    settings
        .transform_base
        .is_valid(track_list.transform_space())
        .map_err(CompressError::InvalidSettings)?;
    let is_transform = track_list.track_type().is_transform();
    if settings.transform_base.has_base() && !is_transform {
        return Err(CompressError::InvalidSettings(
            "A base is only supported with transform tracks",
        ));
    }
    let actions = settings.actions;
    if is_transform
        && actions.contains(PreProcessActions::CONVERT_TRANSFORM_TYPE)
        && !settings.transform_type.is_transform()
    {
        return Err(CompressError::InvalidSettings(
            "'transform_type' must be a transform track type: vqvf, vqf, or vqsf",
        ));
    }

    let mut context = PreProcessContext {
        settings: *settings,
        error_metric,
        base_clip: None,
        shell_metadata: None,
        topology: None,
        space_context: None,
    };
    if actions.contains(PreProcessActions::NORMALIZE_ROTATIONS) && is_transform {
        pre_process_normalize_rotations(&context, track_list);
    }
    if actions.contains(PreProcessActions::SANITIZE_IDENTITY_ROTATIONS) && is_transform {
        pre_process_sanitize_identity_rotations(&mut context, track_list);
    }
    if actions.contains(PreProcessActions::ENSURE_QUAT_W_POSITIVE) && is_transform {
        pre_process_ensure_quat_w_positive(track_list);
    }
    if actions.contains(PreProcessActions::OPTIMIZE_LOOPING) {
        pre_process_optimize_looping(&mut context, track_list);
    }
    let sanitize_constant = actions.contains(PreProcessActions::SANITIZE_CONSTANT_TRACKS);
    let sanitize_default =
        actions.contains(PreProcessActions::SANITIZE_DEFAULT_TRACKS) && is_transform;
    if sanitize_constant || sanitize_default {
        pre_process_sanitize_constant_and_default_tracks(
            &mut context,
            track_list,
            sanitize_constant,
            sanitize_default,
        );
    }
    if actions.contains(PreProcessActions::CONVERT_TRANSFORM_TYPE) && is_transform {
        pre_process_convert_transform_type(&mut context, track_list);
    }
    Ok(())
}

/// `rtm::vector_set_w`
fn with_w(vector: Vector4f, w: f32) -> Vector4f {
    let [x, y, z, _] = vector.to_array();
    Vector4f::new(x, y, z, w)
}
