//! Maps the tracks of a clip to the entities they drive.

use bevy::asset::{AssetId, Assets};
use bevy::ecs::entity::Entity;
use bevy::ecs::hierarchy::Children;
use bevy::ecs::name::Name;
use bevy::ecs::prelude::{Commands, Component, Query, Res};
use bevy::log::warn;
use bevy::platform::collections::HashMap;

use crate::clip::AclClip;
use crate::player::AclPlayer;

/// The entity that each track of the clip drives, indexed by track; `None` skips the track.
///
/// Insert it on an [`AclPlayer`] with [`AclTrackTargets::explicit`] to choose the entities
/// yourself. Without it, the player maps the tracks by name: see [`map_tracks_by_name`].
#[derive(Component, Debug, Clone, Default)]
pub struct AclTrackTargets {
    entities: Vec<Option<Entity>>,
    /// The clip the names were matched for; `None` when the mapping is explicit.
    mapped_by_name_for: Option<AssetId<AclClip>>,
}

impl AclTrackTargets {
    /// An explicit mapping, indexed by track. The player keeps it when the clip changes.
    pub fn explicit(entities: impl IntoIterator<Item = Option<Entity>>) -> Self {
        Self {
            entities: entities.into_iter().collect(),
            mapped_by_name_for: None,
        }
    }

    /// An explicit mapping built from `(track index, entity)` pairs.
    pub fn from_pairs(pairs: impl IntoIterator<Item = (u32, Entity)>) -> Self {
        let mut targets = Self::default();
        for (track_index, entity) in pairs {
            targets.set(track_index, Some(entity));
        }
        targets
    }

    /// Sets the entity of a track. The mapping becomes explicit.
    pub fn set(&mut self, track_index: u32, entity: Option<Entity>) {
        let index = track_index as usize;
        if self.entities.len() <= index {
            self.entities.resize(index + 1, None);
        }
        if let Some(slot) = self.entities.get_mut(index) {
            *slot = entity;
        }
        self.mapped_by_name_for = None;
    }

    /// The entity of a track, if any.
    pub fn get(&self, track_index: u32) -> Option<Entity> {
        self.entities.get(track_index as usize).copied().flatten()
    }

    /// The entities, indexed by track.
    pub fn entities(&self) -> &[Option<Entity>] {
        &self.entities
    }

    /// Whether the mapping was made by matching names, rather than set explicitly.
    pub const fn is_mapped_by_name(&self) -> bool {
        self.mapped_by_name_for.is_some()
    }
}

/// Matches the track names of a clip against the [`Name`] of `root` and its descendants.
///
/// The first entity found with a name wins, in breadth-first order from the root. Tracks without
/// a name, or whose name matches no entity, map to `None`.
pub fn map_tracks_by_name(
    clip: &AclClip,
    root: Entity,
    children: &Query<&Children>,
    names: &Query<&Name>,
) -> Vec<Option<Entity>> {
    let mut by_name: HashMap<&str, Entity> = HashMap::default();
    for entity in core::iter::once(root).chain(children.iter_descendants(root)) {
        if let Ok(name) = names.get(entity) {
            by_name.entry(name.as_str()).or_insert(entity);
        }
    }
    (0..clip.num_tracks())
        .map(|track_index| {
            let track_name = clip.track_name(track_index);
            if track_name.is_empty() {
                None
            } else {
                by_name.get(track_name).copied()
            }
        })
        .collect()
}

/// Maps the tracks of the players by name, once their clip is loaded and whenever it changes.
pub fn map_tracks(
    mut commands: Commands,
    clips: Res<Assets<AclClip>>,
    mut players: Query<(Entity, &AclPlayer, Option<&mut AclTrackTargets>)>,
    children: Query<&Children>,
    names: Query<&Name>,
) {
    for (entity, player, targets) in &mut players {
        let clip_id = player.clip.id();
        if let Some(targets) = &targets
            && (!targets.is_mapped_by_name() || targets.mapped_by_name_for == Some(clip_id))
        {
            continue; // Explicit, or already mapped for this clip
        }
        let Some(clip) = clips.get(clip_id) else {
            continue; // Not loaded yet
        };

        let entities = map_tracks_by_name(clip, entity, &children, &names);
        let num_unmapped = entities.iter().filter(|target| target.is_none()).count();
        if num_unmapped != 0 {
            warn!(
                "bevy_acl: {num_unmapped} of {} tracks of clip '{}' match no Name under {entity}",
                entities.len(),
                clip.name(),
            );
        }
        let new_targets = AclTrackTargets {
            entities,
            mapped_by_name_for: Some(clip_id),
        };
        match targets {
            Some(mut targets) => *targets = new_targets,
            None => {
                commands.entity(entity).insert(new_targets);
            }
        }
    }
}
