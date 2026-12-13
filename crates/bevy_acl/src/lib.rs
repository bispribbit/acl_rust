//! Unofficial [Bevy](https://bevy.org) integration of the `acl` crate, a Rust port of the
//! [Animation Compression Library](https://github.com/nfrechette/acl).
//!
//! This crate is a community crate. It is not affiliated with or endorsed by the Bevy project, or
//! by Nicholas Frechette and the ACL project.
//!
//! It plays back compressed transform tracks (`.acl` files) on the [`Transform`] of entities:
//!
//! 1. Add [`AclPlugin`] to the app. It registers the [`AclClip`] asset and its loader.
//! 2. Spawn an [`AclPlayer`] on the root entity of a hierarchy.
//! 3. Each track of the clip drives one entity. By default the track names stored in the clip are
//!    matched against the [`Name`] of the root and its descendants. Insert [`AclTrackTargets`] on
//!    the player to map track indices to entities yourself.
//!
//! The systems run in [`PostUpdate`], before transform propagation, in the [`AclSystems`] sets.

mod clip;
mod player;
mod targets;

pub use clip::{AclClip, AclClipError, AclClipLoader};
pub use player::{AclPlayer, sample_clip};
pub use targets::{AclTrackTargets, map_tracks_by_name};

/// Re-exported so the looping policy of [`AclPlayer`] needs no direct `acl` dependency.
pub use acl::core::SampleLoopingPolicy;

use bevy::app::{App, Plugin, PostUpdate};
use bevy::asset::AssetApp;
use bevy::ecs::schedule::{IntoScheduleConfigs, SystemSet};
use bevy::transform::TransformSystems;

#[cfg(doc)]
use bevy::{ecs::name::Name, transform::components::Transform};

/// Registers the [`AclClip`] asset, its loader, and the playback systems.
#[derive(Default)]
pub struct AclPlugin;

/// The system sets of [`AclPlugin`], in the order they run in [`PostUpdate`].
#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AclSystems {
    /// Advances the time of the players.
    AdvanceTime,
    /// Maps the tracks of the players to entities by name.
    MapTracks,
    /// Decompresses the clips into the [`Transform`] of the mapped entities.
    Sample,
}

impl Plugin for AclPlugin {
    fn build(&self, app: &mut App) {
        app.init_asset::<AclClip>()
            .init_asset_loader::<AclClipLoader>()
            .configure_sets(
                PostUpdate,
                (
                    AclSystems::AdvanceTime,
                    AclSystems::MapTracks,
                    AclSystems::Sample,
                )
                    .chain()
                    .before(TransformSystems::Propagate),
            )
            .add_systems(
                PostUpdate,
                (
                    player::advance_time.in_set(AclSystems::AdvanceTime),
                    targets::map_tracks.in_set(AclSystems::MapTracks),
                    player::sample_players.in_set(AclSystems::Sample),
                ),
            );
    }
}
