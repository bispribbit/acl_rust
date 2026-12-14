//! The [`AclPlayer`] component and the systems that play it.

use acl_core::math::{Quatf, Vector4f};
use acl_core::{SampleLoopingPolicy, SampleRoundingPolicy};
use acl_decompression::{
    AllFeaturesDecompressionSettings, DecompressionContext, DecompressionSettings,
    DefaultTransformDecompressionSettings, TrackWriter,
};
use bevy::asset::{Assets, Handle};
use bevy::ecs::change_detection::DetectChangesMut;
use bevy::ecs::entity::Entity;
use bevy::ecs::prelude::{Component, Local, Query, Res};
use bevy::math::{Quat, Vec3};
use bevy::time::Time;
use bevy::transform::components::Transform;

use crate::clip::AclClip;
use crate::targets::AclTrackTargets;

/// Plays an [`AclClip`] on the entities its tracks map to (see [`AclTrackTargets`]).
#[derive(Component, Debug, Clone)]
pub struct AclPlayer {
    /// The clip to play.
    pub clip: Handle<AclClip>,
    /// The playback time in seconds. The player advances it by the frame time times `speed`,
    /// then wraps or clamps it to the clip duration.
    pub time: f32,
    /// How fast time advances; 0 freezes the pose at `time`, a negative speed plays backwards.
    pub speed: f32,
    /// How the time behaves past the end of the clip. [`SampleLoopingPolicy::AsCompressed`] uses
    /// the policy the clip was compressed with.
    pub looping: SampleLoopingPolicy,
}

impl AclPlayer {
    /// Plays a clip from the start at normal speed, with the looping policy of the clip.
    pub const fn new(clip: Handle<AclClip>) -> Self {
        Self {
            clip,
            time: 0.0,
            speed: 1.0,
            looping: SampleLoopingPolicy::AsCompressed,
        }
    }

    /// Sets the speed.
    #[must_use]
    pub const fn with_speed(mut self, speed: f32) -> Self {
        self.speed = speed;
        self
    }

    /// Sets the looping policy.
    #[must_use]
    pub const fn with_looping(mut self, looping: SampleLoopingPolicy) -> Self {
        self.looping = looping;
        self
    }

    /// Sets the time.
    #[must_use]
    pub const fn with_time(mut self, time: f32) -> Self {
        self.time = time;
        self
    }
}

/// Resolves [`SampleLoopingPolicy::AsCompressed`].
fn resolve_looping(clip: &AclClip, looping: SampleLoopingPolicy) -> SampleLoopingPolicy {
    match looping {
        SampleLoopingPolicy::AsCompressed => clip.tracks().looping_policy(),
        policy => policy,
    }
}

pub fn advance_time(
    time: Res<Time>,
    clips: Res<Assets<AclClip>>,
    mut players: Query<&mut AclPlayer>,
) {
    let delta = time.delta_secs();
    for mut player in &mut players {
        let Some(clip) = clips.get(&player.clip) else {
            continue;
        };
        let looping = resolve_looping(clip, player.looping);
        let duration = clip.duration(looping);
        #[expect(
            clippy::suboptimal_flops,
            reason = "x86-64-v2 has no FMA: mul_add would be a library call"
        )]
        let mut new_time = player.time + delta * player.speed;
        new_time = if looping == SampleLoopingPolicy::Wrap && duration > 0.0 {
            new_time.rem_euclid(duration)
        } else {
            new_time.clamp(0.0, duration)
        };
        // Leave the component unchanged when the time does not move (paused or clamped)
        #[expect(clippy::float_cmp, reason = "any change of the time is a change")]
        let moved = new_time != player.time;
        if moved {
            player.time = new_time;
        }
    }
}

/// Writes the decompressed tracks into a pose, skipping the tracks that map to no entity.
struct PoseWriter<'a> {
    targets: &'a [Option<Entity>],
    pose: &'a mut [Transform],
}

impl PoseWriter<'_> {
    #[inline]
    fn is_skipped(&self, track_index: u32) -> bool {
        !matches!(self.targets.get(track_index as usize), Some(Some(_)))
    }

    #[inline]
    fn transform(&mut self, track_index: u32) -> Option<&mut Transform> {
        self.pose.get_mut(track_index as usize)
    }
}

/// Bevy and `acl` both keep their vectors in SSE registers; `to_array` is a single store.
#[inline]
fn to_quat(rotation: Quatf) -> Quat {
    Quat::from_array(rotation.to_array())
}

#[inline]
fn to_vec3(value: Vector4f) -> Vec3 {
    let [x, y, z, _] = value.to_array();
    Vec3::new(x, y, z)
}

impl TrackWriter for PoseWriter<'_> {
    #[inline]
    fn skip_track_rotation(&self, track_index: u32) -> bool {
        self.is_skipped(track_index)
    }

    #[inline]
    fn skip_track_translation(&self, track_index: u32) -> bool {
        self.is_skipped(track_index)
    }

    #[inline]
    fn skip_track_scale(&self, track_index: u32) -> bool {
        self.is_skipped(track_index)
    }

    #[inline]
    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        if let Some(transform) = self.transform(track_index) {
            transform.rotation = to_quat(rotation);
        }
    }

    #[inline]
    fn write_translation(&mut self, track_index: u32, translation: Vector4f) {
        if let Some(transform) = self.transform(track_index) {
            transform.translation = to_vec3(translation);
        }
    }

    #[inline]
    fn write_scale(&mut self, track_index: u32, scale: Vector4f) {
        if let Some(transform) = self.transform(track_index) {
            transform.scale = to_vec3(scale);
        }
    }
}

/// Decompresses a clip at a time into `pose`, one [`Transform`] per track. Tracks whose target is
/// `None` are skipped and keep their value.
///
/// It binds a decompression context to the clip, seeks without rounding, then decompresses. A
/// context only borrows the clip's bytes, and binding one reads a few header fields, thus the
/// systems bind one per player every frame rather than storing it.
///
/// Clips in the default formats use [`DefaultTransformDecompressionSettings`], the fast path.
/// Other clips use [`AllFeaturesDecompressionSettings`], which picks the formats at runtime.
pub fn sample_clip(
    clip: &AclClip,
    time: f32,
    looping: SampleLoopingPolicy,
    targets: &[Option<Entity>],
    pose: &mut [Transform],
) {
    let writer = &mut PoseWriter { targets, pose };
    if clip.uses_default_settings() {
        sample_with::<DefaultTransformDecompressionSettings>(clip, time, looping, writer);
    } else {
        sample_with::<AllFeaturesDecompressionSettings>(clip, time, looping, writer);
    }
}

#[inline]
fn sample_with<S: DecompressionSettings>(
    clip: &AclClip,
    time: f32,
    looping: SampleLoopingPolicy,
    writer: &mut PoseWriter<'_>,
) {
    let mut context = DecompressionContext::<S>::new();
    if context.initialize(clip.tracks()).is_err() {
        return; // Checked when the clip was created
    }
    context.set_looping_policy(looping);
    context.seek(time, SampleRoundingPolicy::None);
    context.decompress_tracks(writer);
}

pub fn sample_players(
    clips: Res<Assets<AclClip>>,
    players: Query<(&AclPlayer, &AclTrackTargets)>,
    mut transforms: Query<&mut Transform>,
    mut pose: Local<Vec<Transform>>,
) {
    for (player, targets) in &players {
        let Some(clip) = clips.get(&player.clip) else {
            continue;
        };
        let targets = targets.entities();
        let num_tracks = clip.num_tracks() as usize;
        pose.clear();
        pose.resize(num_tracks, Transform::IDENTITY);
        let targets = targets.get(..num_tracks).unwrap_or(targets);
        sample_clip(clip, player.time, player.looping, targets, &mut pose);

        for (target, sampled) in targets.iter().zip(pose.iter()) {
            if let Some(entity) = target
                && let Ok(mut transform) = transforms.get_mut(*entity)
            {
                transform.set_if_neq(*sampled);
            }
        }
    }
}
