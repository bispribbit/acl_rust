//! Plays a compressed ACL clip on a hierarchy of joints and draws it with gizmos.
//!
//! ```text
//! cargo run -p bevy_acl --example skeleton --release -- path/to/clip.acl
//! ```
//!
//! Without a path, the example compresses a small procedural clip. The joints come from the
//! clip's metadata: one entity per track, named after the track and parented after its parent
//! track. When the clip stores track names, the player maps tracks to joints by name; otherwise
//! the example maps them explicitly by index.
//!
//! Keys: Space pauses, Left/Right halve/double the speed, R restarts.

use std::path::{Path, PathBuf};

use acl_compression::{
    CompressionMetadataSettings, CompressionSettings, Track, TrackArray, TrackDescTransform,
    compress_track_list,
};
use acl_core::math::transform::Vqvf;
use acl_core::math::{Quatf, Vector4f};
use acl_core::{INVALID_TRACK_INDEX, SampleLoopingPolicy};
use bevy::asset::AssetPlugin;
use bevy::core_pipeline::tonemapping::{DebandDither, Tonemapping};
use bevy::prelude::*;
use bevy_acl::{AclClip, AclPlayer, AclPlugin, AclTrackTargets};

/// Where the clip comes from.
#[derive(Resource)]
struct ClipSource(Handle<AclClip>);

/// The joint entities, indexed by track, once the skeleton is spawned.
#[derive(Resource, Default)]
struct Joints {
    entities: Vec<Entity>,
    parents: Vec<Option<usize>>,
    /// The size of the skeleton, measured once it is posed: it sets the camera distance.
    size: Option<f32>,
}

fn main() {
    let path = std::env::args_os().nth(1).map(PathBuf::from);
    // The asset server reads from the directory of the clip
    let (asset_dir, file_name) = path.as_deref().map_or_else(
        || (String::from("assets"), None),
        |path| {
            let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
            let dir = path.parent().map_or_else(PathBuf::new, Path::to_path_buf);
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
            (dir.to_string_lossy().into_owned(), name)
        },
    );

    App::new()
        .add_plugins((
            DefaultPlugins
                .set(AssetPlugin {
                    file_path: asset_dir,
                    ..AssetPlugin::default()
                })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "bevy_acl skeleton (unofficial)".into(),
                        ..Window::default()
                    }),
                    ..WindowPlugin::default()
                }),
            AclPlugin,
        ))
        .init_resource::<Joints>()
        .insert_resource(ClearColor(Color::srgb(0.08, 0.08, 0.1)))
        .add_systems(
            Startup,
            move |mut commands: Commands,
                  server: Res<AssetServer>,
                  mut clips: ResMut<Assets<AclClip>>| {
                let handle = file_name.as_ref().map_or_else(
                    || clips.add(procedural_clip()),
                    |name| server.load(name.clone()),
                );
                commands.insert_resource(ClipSource(handle));
                // Gizmos only: no tonemapping, which would need the `tonemapping_luts` feature
                commands.spawn((
                    Camera3d::default(),
                    Tonemapping::None,
                    DebandDither::Disabled,
                    Transform::from_xyz(0.0, 1.5, 6.0),
                ));
            },
        )
        .add_systems(
            Update,
            (spawn_skeleton, controls, frame_camera, draw_skeleton),
        )
        .run();
}

/// Spawns one joint per track once the clip is loaded, and the player on their root.
fn spawn_skeleton(
    mut commands: Commands,
    source: Res<ClipSource>,
    clips: Res<Assets<AclClip>>,
    mut joints: ResMut<Joints>,
) {
    if !joints.entities.is_empty() {
        return;
    }
    let Some(clip) = clips.get(&source.0) else {
        return;
    };
    let num_tracks = clip.num_tracks();
    info!(
        "clip '{}': {num_tracks} tracks, {:.2} s, {} samples at {} Hz, looping {:?}",
        clip.name(),
        clip.duration(SampleLoopingPolicy::AsCompressed),
        clip.tracks().num_samples_per_track(),
        clip.tracks().sample_rate(),
        clip.tracks().looping_policy(),
    );

    let root = commands
        .spawn((Name::new("skeleton"), Transform::IDENTITY))
        .id();
    let has_names = (0..num_tracks).any(|track| !clip.track_name(track).is_empty());
    joints.parents = (0..num_tracks)
        .map(|track| clip.parent_track_index(track).map(|parent| parent as usize))
        .collect();
    info!(
        "{} tracks have a parent track",
        joints
            .parents
            .iter()
            .filter(|parent| parent.is_some())
            .count()
    );
    joints.entities = (0..num_tracks)
        .map(|track| {
            let name = clip.track_name(track);
            let name = if name.is_empty() {
                format!("track {track}")
            } else {
                name.to_owned()
            };
            commands.spawn((Name::new(name), Transform::IDENTITY)).id()
        })
        .collect();
    for (track, entity) in joints.entities.iter().enumerate() {
        let parent = joints
            .parents
            .get(track)
            .copied()
            .flatten()
            .and_then(|parent| joints.entities.get(parent))
            .copied()
            .unwrap_or(root);
        commands.entity(*entity).insert(ChildOf(parent));
    }

    let mut player = commands.entity(root);
    player.insert(AclPlayer::new(source.0.clone()));
    if has_names {
        info!("mapping tracks to joints by name");
    } else {
        info!("the clip has no track names: mapping tracks to joints by index");
        player.insert(AclTrackTargets::explicit(
            joints.entities.iter().copied().map(Some),
        ));
    }
}

fn controls(keys: Res<ButtonInput<KeyCode>>, mut players: Query<&mut AclPlayer>) {
    for mut player in &mut players {
        if keys.just_pressed(KeyCode::Space) {
            player.speed = if player.speed == 0.0 { 1.0 } else { 0.0 };
        }
        if keys.just_pressed(KeyCode::ArrowRight) {
            player.speed *= 2.0;
        }
        if keys.just_pressed(KeyCode::ArrowLeft) {
            player.speed *= 0.5;
        }
        if keys.just_pressed(KeyCode::KeyR) {
            player.time = 0.0;
        }
    }
}

/// Keeps the camera on the skeleton. Clips come in any unit (CMU clips are in centimeters), thus
/// the distance follows the size of the skeleton, measured once it is posed.
fn frame_camera(
    mut joints: ResMut<Joints>,
    globals: Query<&GlobalTransform>,
    mut camera: Single<&mut Transform, With<Camera3d>>,
    time: Res<Time>,
) {
    if joints.entities.is_empty() || time.elapsed_secs() < 0.25 {
        return;
    }
    let mut points = joints
        .entities
        .iter()
        .filter_map(|entity| globals.get(*entity).ok())
        .map(GlobalTransform::translation);
    let Some(first) = points.next() else {
        return;
    };
    let (min, max) = points.fold((first, first), |(min, max), p| (min.min(p), max.max(p)));
    let center = (min + max) * 0.5;
    let size = *joints.size.get_or_insert_with(|| {
        let size = (max - min).max_element().max(0.01);
        info!("skeleton size {size}, centered on {center}");
        size
    });
    // Look from the side, slightly above, with Y up
    **camera = Transform::from_translation(center + Vec3::new(0.6, 0.4, 1.6) * size * 1.5)
        .looking_at(center, Vec3::Y);
}

fn draw_skeleton(joints: Res<Joints>, globals: Query<&GlobalTransform>, mut gizmos: Gizmos) {
    let position = |track: usize| {
        joints
            .entities
            .get(track)
            .and_then(|entity| globals.get(*entity).ok())
            .map(GlobalTransform::translation)
    };
    for track in 0..joints.entities.len() {
        let Some(child) = position(track) else {
            continue;
        };
        if let Some(parent) = joints
            .parents
            .get(track)
            .copied()
            .flatten()
            .and_then(position)
        {
            gizmos.line(parent, child, Color::srgb(0.9, 0.75, 0.3));
        }
        gizmos.cross(
            Isometry3d::from_translation(child),
            0.02 * joints.size.unwrap_or(1.0),
            Color::srgb(0.4, 0.8, 1.0),
        );
    }
}

/// A five-joint arm that waves, for running the example without a clip on disk.
#[expect(clippy::suboptimal_flops, reason = "x86-64-v2 has no FMA")]
fn procedural_clip() -> AclClip {
    const NUM_JOINTS: u32 = 5;
    const SAMPLE_RATE: f32 = 30.0;
    const NUM_SAMPLES: u32 = 61;
    let tracks = (0..NUM_JOINTS)
        .map(|joint| {
            let desc = TrackDescTransform {
                output_index: joint,
                parent_index: joint.checked_sub(1).unwrap_or(INVALID_TRACK_INDEX),
                precision: 0.0001,
                ..TrackDescTransform::default()
            };
            let samples = (0..NUM_SAMPLES)
                .map(|sample| {
                    let phase = sample as f32 / (NUM_SAMPLES - 1) as f32 * core::f32::consts::TAU;
                    let angle = 0.5 * (phase + joint as f32 * 0.6).sin();
                    let (s, c) = (angle * 0.5).sin_cos();
                    Vqvf {
                        rotation: Quatf::new(0.0, 0.0, s, c),
                        translation: if joint == 0 {
                            Vector4f::zero()
                        } else {
                            Vector4f::new(0.0, 0.5, 0.0, 0.0)
                        },
                        scale: Vector4f::splat(1.0),
                    }
                })
                .collect();
            let mut track = Track::new_vqvf(desc, samples, SAMPLE_RATE);
            track.set_name(format!("joint {joint}"));
            track
        })
        .collect();
    let mut list = TrackArray::from_tracks(tracks);
    list.set_name("procedural arm");
    let settings = CompressionSettings {
        metadata: CompressionMetadataSettings {
            include_track_list_name: true,
            include_track_names: true,
            include_parent_track_indices: true,
            ..CompressionMetadataSettings::default()
        },
        ..CompressionSettings::default_settings()
    };
    let bytes = compress_track_list(&list, &settings).expect("the procedural clip compresses");
    AclClip::from_bytes(&bytes).expect("the procedural clip is valid")
}
