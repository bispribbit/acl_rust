# bevy_acl

**Unofficial community crate.** `bevy_acl` is not affiliated with or endorsed by the [Bevy](https://bevy.org) project, or by Nicholas Frechette and the [Animation Compression Library](https://github.com/nfrechette/acl) (ACL) project. It integrates `acl_decompression`, part of a third-party Rust port of ACL v2.2.0 that lives in this repository, with the Bevy game engine.

It plays back ACL-compressed transform tracks (`.acl` files) on the `Transform` of Bevy entities.

## Bevy compatibility

| `bevy_acl` | Bevy | Rust |
| --- | --- | --- |
| 0.1 | 0.20 | 1.97.1 or later |

## Usage

```rust,ignore
use bevy::prelude::*;
use bevy_acl::{AclPlayer, AclPlugin};

fn main() {
    App::new()
        .add_plugins((DefaultPlugins, AclPlugin))
        .add_systems(Startup, setup)
        .run();
}

fn setup(mut commands: Commands, server: Res<AssetServer>) {
    // The root of a hierarchy whose `Name`s match the track names stored in the clip
    let root = commands.spawn((Name::new("hips"), Transform::default())).id();
    commands
        .entity(root)
        .insert(AclPlayer::new(server.load("walk.acl")));
}
```

- **`AclClip`** is the asset. The loader copies the file into an aligned buffer, then checks its hash and format. Clips in ACL's default formats (variable bit rates) decompress through `DefaultTransformDecompressionSettings`, the fast path. Other clips, such as raw full-precision ones, go through `AllFeaturesDecompressionSettings`.
- **`AclPlayer`** sits on the root entity and holds the clip handle, the time, the speed and the looping policy (`AsCompressed`, `Clamp` or `Wrap`). Each frame the time advances by `speed` times the frame time.
- **Track mapping.** By default the clip's track names (its metadata, written when compressing with `include_track_names`) are matched against the `Name` of the root and its descendants. To choose the entities yourself, insert `AclTrackTargets::explicit(...)` or `AclTrackTargets::from_pairs(...)`. Tracks without an entity are skipped and not decompressed.
- **Systems** run in `PostUpdate`, in the `AclSystems` sets, before transform propagation. Each frame a decompression context is bound to the clip (this reads a few header fields), seeks without rounding, and a `TrackWriter` writes rotation, translation and scale into the mapped `Transform`s. `sample_clip` exposes the same step outside the ECS.

## Example

```text
cargo run -p bevy_acl --example skeleton --release -- path/to/clip.acl
```

The example spawns one joint per track. It names the joints after the clip's track names, parents them according to its parent track indices, and draws the skeleton with gizmos, so no mesh or skinning is needed. Without a path it compresses a small procedural clip. Keys: Space pauses, Left/Right change the speed, R restarts.

## Not supported yet

- Blending and layering several clips.
- Importing skinned meshes from glTF and driving their joints.
- Compressing Bevy `AnimationClip`s into ACL clips.
- Clips that use an ACL database (streaming).
- Scalar tracks (`float1f` to `float4f`, `vector4f`), for example for morph weights.

## License

[MIT](LICENSE), like the rest of this repository and like ACL itself, which is by Nicholas Frechette and contributors. The license files of the original libraries are in `THIRD_PARTY_LICENSES.md` at the repository root.
