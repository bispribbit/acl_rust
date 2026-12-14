//! Loads a tiny clip, compressed here, through the asset server, maps its tracks by name and
//! checks the sampled `Transform`s against a direct decompression.
#![expect(
    clippy::indexing_slicing,
    clippy::panic,
    clippy::suboptimal_flops,
    clippy::tests_outside_test_module,
    reason = "test code"
)]

use core::time::Duration;
use std::path::PathBuf;

use acl_compression::{
    CompressionMetadataSettings, CompressionSettings, Track, TrackArray, TrackDescTransform,
    compress_track_list,
};
use acl_core::math::transform::Vqvf;
use acl_core::math::{Quatf, Vector4f};
use acl_core::{INVALID_TRACK_INDEX, SampleLoopingPolicy, SampleRoundingPolicy};
use acl_decompression::{
    AllFeaturesDecompressionSettings, DecompressionContext, DecompressionSettings,
    DefaultTransformDecompressionSettings, PoseWriter,
};
use bevy::MinimalPlugins;
use bevy::app::App;
use bevy::asset::{AssetPlugin, AssetServer, Assets, Handle};
use bevy::ecs::entity::Entity;
use bevy::ecs::hierarchy::ChildOf;
use bevy::ecs::name::Name;
use bevy::transform::components::Transform;
use bevy_acl::{AclClip, AclPlayer, AclPlugin, AclTrackTargets};

const BONE_NAMES: [&str; 3] = ["root", "spine", "head"];
const NUM_SAMPLES: u32 = 11;
const SAMPLE_RATE: f32 = 30.0;

/// A 3-bone chain in the default formats.
fn compress_tiny_clip() -> Vec<u8> {
    compress_clip(CompressionSettings::default_settings())
}

/// A 3-bone chain: each bone turns, moves and scales over time.
fn compress_clip(base_settings: CompressionSettings) -> Vec<u8> {
    let tracks = (0..3u32)
        .map(|bone| {
            let desc = TrackDescTransform {
                output_index: bone,
                parent_index: if bone == 0 {
                    INVALID_TRACK_INDEX
                } else {
                    bone - 1
                },
                precision: 0.0001,
                ..TrackDescTransform::default()
            };
            let samples = (0..NUM_SAMPLES)
                .map(|sample| {
                    let t = sample as f32 / SAMPLE_RATE;
                    let b = bone as f32;
                    let (s, c) = (t * (1.0 + b)).sin_cos();
                    Vqvf {
                        rotation: Quatf::new(s * 0.6, 0.0, s * 0.8, c),
                        translation: Vector4f::new(b, 1.0 + t * b, -t, 0.0),
                        scale: Vector4f::new(1.0 + t, 1.0, 1.0 - 0.5 * t * b, 0.0),
                    }
                })
                .collect();
            let mut track = Track::new_vqvf(desc, samples, SAMPLE_RATE);
            track.set_name(BONE_NAMES[bone as usize]);
            track
        })
        .collect();
    let mut list = TrackArray::from_tracks(tracks);
    list.set_name("tiny");
    let settings = CompressionSettings {
        metadata: CompressionMetadataSettings {
            include_track_list_name: true,
            include_track_names: true,
            include_parent_track_indices: true,
            ..CompressionMetadataSettings::default()
        },
        ..base_settings
    };
    compress_track_list(&list, &settings).expect("the tiny clip compresses")
}

/// A directory of its own under the temporary directory, holding `tiny.acl`.
fn write_asset_dir(test_name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bevy_acl_{test_name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the asset directory is created");
    std::fs::write(dir.join("tiny.acl"), compress_tiny_clip()).expect("the clip is written");
    dir
}

fn headless_app(asset_dir: &std::path::Path) -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        AssetPlugin {
            file_path: asset_dir.to_string_lossy().into_owned(),
            ..AssetPlugin::default()
        },
        AclPlugin,
    ));
    app
}

/// Spawns `root > spine > head` with names, plus an unnamed child that no track drives.
fn spawn_skeleton(app: &mut App) -> [Entity; 3] {
    let world = app.world_mut();
    let root = world.spawn((Name::new("root"), Transform::IDENTITY)).id();
    let spine = world
        .spawn((Name::new("spine"), Transform::IDENTITY, ChildOf(root)))
        .id();
    let head = world
        .spawn((Name::new("head"), Transform::IDENTITY, ChildOf(spine)))
        .id();
    world.spawn((Transform::IDENTITY, ChildOf(head)));
    [root, spine, head]
}

fn load_clip(app: &mut App) -> Handle<AclClip> {
    let handle: Handle<AclClip> = app.world().resource::<AssetServer>().load("tiny.acl");
    for _ in 0..500 {
        app.update();
        if app.world().resource::<Assets<AclClip>>().contains(&handle) {
            return handle;
        }
        let server = app.world().resource::<AssetServer>();
        assert!(
            !server.load_state(&handle).is_failed(),
            "the clip failed to load: {:?}",
            server.load_state(&handle)
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("the clip did not load in time");
}

#[test]
fn loads_the_clip_and_maps_tracks_by_name() {
    let dir = write_asset_dir("load");
    let mut app = headless_app(&dir);
    let handle = load_clip(&mut app);

    let clips = app.world().resource::<Assets<AclClip>>();
    let clip = clips.get(&handle).expect("the clip is loaded");
    assert_eq!(clip.num_tracks(), 3, "track count");
    assert_eq!(clip.name(), "tiny", "clip name");
    let names: Vec<&str> = (0..3).map(|index| clip.track_name(index)).collect();
    assert_eq!(names, BONE_NAMES, "track names");
    assert_eq!(clip.parent_track_index(0), None, "root parent");
    assert_eq!(clip.parent_track_index(2), Some(1), "head parent");

    let bones = spawn_skeleton(&mut app);
    let player = app.world_mut().spawn(AclPlayer::new(handle)).id();
    // The player is the parent of the skeleton root
    app.world_mut().entity_mut(bones[0]).insert(ChildOf(player));
    app.update();

    let targets = app
        .world()
        .get::<AclTrackTargets>(player)
        .expect("the player mapped its tracks");
    assert!(targets.is_mapped_by_name(), "mapped by name");
    assert_eq!(targets.entities(), bones.map(Some), "track → entity");

    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn rejects_invalid_bytes() {
    let mut bytes = compress_tiny_clip();
    assert!(AclClip::from_bytes(&bytes).is_ok(), "valid clip");
    if let Some(byte) = bytes.get_mut(40) {
        *byte ^= 0xFF;
    }
    assert!(AclClip::from_bytes(&bytes).is_err(), "corrupted clip");
    assert!(AclClip::from_bytes(&[0; 8]).is_err(), "too small");
}

fn bits(transform: &Transform) -> [u32; 10] {
    let [rx, ry, rz, rw] = transform.rotation.to_array();
    let [tx, ty, tz] = transform.translation.to_array();
    let [sx, sy, sz] = transform.scale.to_array();
    [rx, ry, rz, rw, tx, ty, tz, sx, sy, sz].map(f32::to_bits)
}

fn reference_bits<S: DecompressionSettings>(
    clip: &AclClip,
    time: f32,
    looping: SampleLoopingPolicy,
) -> Vec<[u32; 10]> {
    let mut context = DecompressionContext::<S>::new();
    context
        .initialize(clip.tracks())
        .expect("the context binds");
    context.set_looping_policy(looping);
    context.seek(time, SampleRoundingPolicy::None);
    let mut pose = PoseWriter::new(clip.num_tracks());
    context.decompress_tracks(&mut pose);
    (0..pose.rotations.len())
        .map(|index| {
            let [x, y, z, _] = pose.translations[index].to_array();
            let [sx, sy, sz, _] = pose.scales[index].to_array();
            bits(&Transform {
                rotation: bevy::math::Quat::from_array(pose.rotations[index].to_array()),
                translation: bevy::math::Vec3::new(x, y, z),
                scale: bevy::math::Vec3::new(sx, sy, sz),
            })
        })
        .collect()
}

#[test]
fn transforms_match_direct_decompression() {
    let clip = AclClip::from_bytes(&compress_tiny_clip()).expect("valid clip");
    assert!(clip.uses_default_settings(), "default formats");
    check_transforms(
        &clip,
        reference_bits::<DefaultTransformDecompressionSettings>,
    );
}

/// Full precision formats fall back to the all-features settings.
#[test]
fn full_precision_transforms_match_direct_decompression() {
    let bytes = compress_clip(CompressionSettings::default());
    let clip = AclClip::from_bytes(&bytes).expect("valid clip");
    assert!(!clip.uses_default_settings(), "full precision formats");
    check_transforms(&clip, reference_bits::<AllFeaturesDecompressionSettings>);
}

fn check_transforms(
    clip: &AclClip,
    reference: fn(&AclClip, f32, SampleLoopingPolicy) -> Vec<[u32; 10]>,
) {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default(), AclPlugin));
    let handle = app
        .world_mut()
        .resource_mut::<Assets<AclClip>>()
        .add(clip.clone());

    // Explicit mapping, in reverse order, and track 1 skipped
    let bones = spawn_skeleton(&mut app);
    let player = app
        .world_mut()
        .spawn((
            AclPlayer::new(handle).with_speed(0.0),
            AclTrackTargets::from_pairs([(0, bones[2]), (2, bones[0])]),
        ))
        .id();

    for (time, looping) in [
        (0.0, SampleLoopingPolicy::Clamp),
        (0.123, SampleLoopingPolicy::Clamp),
        (0.3333, SampleLoopingPolicy::Clamp),
        (0.21, SampleLoopingPolicy::Wrap),
        (0.35, SampleLoopingPolicy::Wrap),
    ] {
        {
            let mut entity = app.world_mut().entity_mut(player);
            let mut player = entity.get_mut::<AclPlayer>().expect("player");
            player.time = time;
            player.looping = looping;
        }
        app.update();

        let expected = reference(clip, time, looping);
        let world = app.world();
        let transform = |entity: Entity| bits(world.get::<Transform>(entity).expect("transform"));
        assert_eq!(
            transform(bones[2]),
            expected[0],
            "track 0 at {time} {looping:?}"
        );
        assert_eq!(
            transform(bones[0]),
            expected[2],
            "track 2 at {time} {looping:?}"
        );
        assert_eq!(
            transform(bones[1]),
            bits(&Transform::IDENTITY),
            "unmapped entity untouched"
        );
        let targets = world.get::<AclTrackTargets>(player).expect("targets");
        assert!(!targets.is_mapped_by_name(), "explicit mapping is kept");
    }
}

#[test]
fn time_advances_and_wraps() {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, AssetPlugin::default(), AclPlugin));
    let clip = AclClip::from_bytes(&compress_tiny_clip()).expect("valid clip");
    let wrap_duration = clip.duration(SampleLoopingPolicy::Wrap);
    let clamp_duration = clip.duration(SampleLoopingPolicy::Clamp);
    let handle = app.world_mut().resource_mut::<Assets<AclClip>>().add(clip);
    let wrapping = app
        .world_mut()
        .spawn(AclPlayer::new(handle.clone()).with_looping(SampleLoopingPolicy::Wrap))
        .id();
    let clamping = app
        .world_mut()
        .spawn(AclPlayer::new(handle).with_looping(SampleLoopingPolicy::Clamp))
        .id();

    // Step time by hand: a fixed 0.1 s per update
    app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
        Duration::from_millis(100),
    ));
    for _ in 0..6 {
        app.update();
    }
    let time = |entity: Entity| app.world().get::<AclPlayer>(entity).expect("player").time;
    assert!(
        time(wrapping) >= 0.0 && time(wrapping) < wrap_duration,
        "wrapped time {} in [0, {wrap_duration})",
        time(wrapping)
    );
    assert!(
        (time(clamping) - clamp_duration).abs() < 1e-6,
        "clamped time {} at {clamp_duration}",
        time(clamping)
    );
}
