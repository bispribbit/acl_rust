// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! `acl_compressor`: port of the regression and compression tool of ACL (`tools/acl_compressor`).
//!
//! `acl_compressor --acl=<clip.acl.sjson> [--config=<config.sjson>] [--out=<output.acl>] [--test] [--level=<level>]`
//! (`--help` lists every option; the single-dash spelling of the C++ tool also works)
//!
//! It reads a raw clip, applies the options of the config (transform space, additive base, error metric, formats),
//! pre-processes the tracks, compresses them, writes the compressed tracks and, with `-test`, validates them.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

mod validate;
mod validate_database;

use acl_compression::convert_to_track_array;
use acl_compression::io::sjson::Parser as SjsonParser;
use acl_compression::io::{ClipReader, SjsonFileType};
use acl_compression::settings::{rotation_format_from_name, vector_format_from_name};
use acl_compression::{
    AdditiveClipFormat, CompressionDatabaseSettings, CompressionKeyframeStrippingSettings,
    CompressionLevel, CompressionSettings, PreProcessActions, PreProcessPrecisionPolicy,
    PreProcessSettings, ScalarFormat, Track, TrackArray, TrackDescTransform, TrackSamples,
    TransformBase, TransformBaseAdapter, TransformRuntimeType, TransformSpace,
    apply_additive_to_base, compress_track_list, compress_track_list_with_base,
    convert_pose_to_space, convert_to_additive0, convert_to_additive1, convert_to_relative,
    pre_process_track_list,
};
use acl_core::math::Vector4f;
use acl_core::math::transform::{Vqf, Vqsf, Vqvf};
use acl_core::{AlignedBuffer, CompressedTracks, RotationFormat, TrackType, VectorFormat};
use anyhow::{Context as _, anyhow, bail};
use clap::Parser;

#[derive(Default)]
struct Options {
    input_filename: PathBuf,
    config_filename: Option<PathBuf>,
    output_bin_filename: Option<PathBuf>,
    regression_testing: bool,
    /// `-stats`: prints the compression time, measured like `compression_time` of the C++ stats
    output_stats: bool,
    compression_level: Option<CompressionLevel>,

    is_bind_pose_relative: bool,
    is_bind_pose_additive0: bool,
    is_bind_pose_additive1: bool,
    is_mesh_space: bool,
    is_mesh_rotation_space: bool,
    use_custom_base_format: bool,
    /// The uniform scale of the clip at playback, see `TrackArray::playback_scale`
    playback_scale: Option<f32>,
    use_matrix_error_metric: bool,
    use_precise_error_metric: bool,
    use_vqv_error_metric: bool,
}

/// Command line of `acl_compressor`. The long options keep the names of the C++ tool, and the C++ spelling with a
/// single dash (`-acl=clip.acl.sjson`) is accepted too.
#[derive(Parser, Debug)]
#[command(
    name = "acl_compressor",
    about = "Compresses a raw clip with ACL and validates the result"
)]
struct Cli {
    /// The raw clip to compress: an SJSON clip (`*.acl.sjson`) or compressed tracks (`*.acl`)
    #[arg(long = "acl", value_name = "FILE")]
    input: PathBuf,
    /// A regression config (`*.config.sjson`) that replaces the settings of the clip
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
    /// Writes the compressed tracks to this file
    #[arg(long = "out", value_name = "FILE.acl", value_parser = parse_output)]
    output: Option<PathBuf>,
    /// Validates the compressed tracks, as the regression tests do
    #[arg(long)]
    test: bool,
    /// Prints the compression time in seconds (`compression_time` of the C++ stats)
    #[arg(long)]
    stats: bool,
    /// The compression level, which replaces the level of the settings
    #[arg(long, value_parser = parse_level)]
    level: Option<CompressionLevel>,
    /// Makes the clip relative to its bind pose (the `relative` base format)
    #[arg(long = "bind_rel")]
    bind_rel: bool,
    /// Makes the clip additive to its bind pose with the `additive0` base format
    #[arg(long = "bind_add0")]
    bind_add0: bool,
    /// Makes the clip additive to its bind pose with the `additive1` base format
    #[arg(long = "bind_add1")]
    bind_add1: bool,
    /// Converts a local space clip into mesh space
    #[arg(long = "mesh_space")]
    mesh_space: bool,
    /// Converts a local space clip into mesh rotation space
    #[arg(long = "mesh_rotation_space")]
    mesh_rotation_space: bool,
    /// Uses the custom base format, with an adapter for the built-in base format of the clip
    #[arg(long = "base_custom")]
    base_custom: bool,
    /// The uniform scale of the clip at playback
    #[arg(long = "playback_scale")]
    playback_scale: Option<f32>,
    /// Uses the `matrix3x4f` runtime type for the error
    #[arg(long = "error_mtx")]
    error_mtx: bool,
    /// Uses the legacy precise error metric (not supported)
    #[arg(long = "error_precise")]
    error_precise: bool,
    /// Uses the `vqvf` runtime type for the error
    #[arg(long = "error_vqv")]
    error_vqv: bool,
}

fn parse_output(value: &str) -> Result<PathBuf, String> {
    if Path::new(value)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("acl"))
    {
        Ok(PathBuf::from(value))
    } else {
        Err("Binary output file must be an ACL binary file of the form: [*.acl]".to_owned())
    }
}

fn parse_level(value: &str) -> Result<CompressionLevel, String> {
    CompressionLevel::from_name(value.as_bytes())
        .ok_or_else(|| format!("Invalid compression level: {value}"))
}

/// The C++ tool spells its options with a single dash: `-acl=x` is `--acl=x` for clap.
fn normalize_arg(arg: std::ffi::OsString) -> std::ffi::OsString {
    match arg.to_str() {
        Some(text) if text.len() > 2 && text.starts_with('-') && !text.starts_with("--") => {
            format!("-{text}").into()
        }
        _ => arg,
    }
}

fn parse_options() -> Options {
    let cli = Cli::parse_from(std::env::args_os().map(normalize_arg));
    Options {
        input_filename: cli.input,
        config_filename: cli.config,
        output_bin_filename: cli.output,
        regression_testing: cli.test,
        output_stats: cli.stats,
        compression_level: cli.level,
        is_bind_pose_relative: cli.bind_rel,
        is_bind_pose_additive0: cli.bind_add0,
        is_bind_pose_additive1: cli.bind_add1,
        is_mesh_space: cli.mesh_space,
        is_mesh_rotation_space: cli.mesh_rotation_space,
        use_custom_base_format: cli.base_custom,
        playback_scale: cli.playback_scale,
        use_matrix_error_metric: cli.error_mtx,
        use_precise_error_metric: cli.error_precise,
        use_vqv_error_metric: cli.error_vqv,
    }
}

/// `read_config`
fn read_config(
    options: &mut Options,
    settings: &mut CompressionSettings,
    database_settings: &mut CompressionDatabaseSettings,
) -> anyhow::Result<f64> {
    let path = options.config_filename.clone().expect("a config");
    let buffer =
        std::fs::read(&path).with_context(|| format!("Failed to read {}", path.display()))?;
    let mut parser = SjsonParser::new(&buffer);

    let version = parser
        .read_f64("version")
        .ok_or_else(|| anyhow!("Missing config version"))?;
    #[expect(clippy::float_cmp, reason = "the C++ tool accepts exactly version 2.0")]
    let is_supported_version = version == 2.0;
    if !is_supported_version {
        bail!("Unsupported version: {version}");
    }
    let algorithm_name = parser
        .read_str("algorithm_name")
        .ok_or_else(|| anyhow!("Missing algorithm name"))?;
    if !algorithm_name.starts_with(b"uniformly_sampled")
        && !algorithm_name.starts_with(b"UniformlySampled")
    {
        bail!(
            "Invalid algorithm name: {}",
            String::from_utf8_lossy(algorithm_name)
        );
    }

    let default_settings = CompressionSettings::default();
    let (level, _) = parser.try_read_str("level", default_settings.level.name().as_bytes());
    settings.level = CompressionLevel::from_name(level).ok_or_else(|| {
        anyhow!(
            "Invalid compression level: {}",
            String::from_utf8_lossy(level)
        )
    })?;
    let (name, _) = parser.try_read_str(
        "rotation_format",
        default_settings.rotation_format.name().as_bytes(),
    );
    settings.rotation_format = rotation_format_from_name(name)
        .ok_or_else(|| anyhow!("Invalid rotation format: {}", String::from_utf8_lossy(name)))?;
    let (name, _) = parser.try_read_str(
        "translation_format",
        default_settings.translation_format.name().as_bytes(),
    );
    settings.translation_format = vector_format_from_name(name).ok_or_else(|| {
        anyhow!(
            "Invalid translation format: {}",
            String::from_utf8_lossy(name)
        )
    })?;
    let (name, _) = parser.try_read_str(
        "scale_format",
        default_settings.scale_format.name().as_bytes(),
    );
    settings.scale_format = vector_format_from_name(name)
        .ok_or_else(|| anyhow!("Invalid scale format: {}", String::from_utf8_lossy(name)))?;
    let (name, _) = parser.try_read_str(
        "scalar_format",
        default_settings.scalar_format.name().as_bytes(),
    );
    settings.scalar_format = ScalarFormat::from_name(name)
        .ok_or_else(|| anyhow!("Invalid scalar format: {}", String::from_utf8_lossy(name)))?;

    for key in [
        "constant_rotation_threshold_angle",
        "constant_translation_threshold",
        "constant_scale_threshold",
        "error_threshold",
    ] {
        _ = parser.try_read_f64(key, 0.0);
    }
    let (regression_error_threshold, _) = parser.try_read_f64("regression_error_threshold", 0.0);

    let read_bool = |parser: &mut SjsonParser, key: &str, value: &mut bool| {
        let (read, found) = parser.try_read_bool(key, false);
        if found {
            *value = read;
        }
    };
    read_bool(
        &mut parser,
        "is_bind_pose_relative",
        &mut options.is_bind_pose_relative,
    );
    read_bool(
        &mut parser,
        "is_bind_pose_additive0",
        &mut options.is_bind_pose_additive0,
    );
    read_bool(
        &mut parser,
        "is_bind_pose_additive1",
        &mut options.is_bind_pose_additive1,
    );
    read_bool(&mut parser, "is_mesh_space", &mut options.is_mesh_space);
    read_bool(
        &mut parser,
        "is_mesh_rotation_space",
        &mut options.is_mesh_rotation_space,
    );
    read_bool(
        &mut parser,
        "use_custom_base_format",
        &mut options.use_custom_base_format,
    );
    let (playback_scale, found) = parser.try_read_f64("playback_scale", 1.0);
    if found {
        options.playback_scale = Some(playback_scale as f32);
    }
    read_bool(
        &mut parser,
        "use_matrix_error_metric",
        &mut options.use_matrix_error_metric,
    );
    read_bool(
        &mut parser,
        "use_precise_error_metric",
        &mut options.use_precise_error_metric,
    );
    read_bool(
        &mut parser,
        "use_vqv_error_metric",
        &mut options.use_vqv_error_metric,
    );
    let (split_into_database, found) = parser.try_read_bool(
        "split_into_database",
        default_settings.enable_database_support,
    );
    if found {
        settings.enable_database_support = split_into_database;
    }

    let default_database_settings = CompressionDatabaseSettings::default();
    let (value, found) = parser.try_read_u32(
        "database_max_chunk_size",
        default_database_settings.max_chunk_size,
    );
    if found {
        database_settings.max_chunk_size = value;
    }
    let (value, found) = parser.try_read_f32(
        "medium_importance_tier",
        default_database_settings.medium_importance_tier_proportion,
    );
    if found {
        database_settings.medium_importance_tier_proportion = value;
    }
    let (value, found) = parser.try_read_f32(
        "low_importance_tier",
        default_database_settings.low_importance_tier_proportion,
    );
    if found {
        database_settings.low_importance_tier_proportion = value;
    }
    let (value, found) = parser.try_read_f32(
        "keyframe_stripping_proportion",
        default_settings.keyframe_stripping.proportion,
    );
    if found {
        settings.keyframe_stripping.proportion = value;
    }
    let (value, found) = parser.try_read_f32(
        "keyframe_stripping_threshold",
        default_settings.keyframe_stripping.threshold,
    );
    if found {
        settings.keyframe_stripping.threshold = value;
    }

    if !parser.is_valid() || !parser.remainder_is_comments_and_whitespace() {
        bail!("Error in {}: Expected end of file", path.display());
    }
    Ok(regression_error_threshold)
}

/// The base adapter of the `-base_custom` option: it combines the transforms with a built-in base format.
/// Thus the custom base format must give the same compressed data and the same error as the built-in format.
struct BuiltinBaseAdapter(AdditiveClipFormat);

impl TransformBaseAdapter for BuiltinBaseAdapter {
    fn name(&self) -> &'static str {
        "acl_compressor_builtin_base_adapter_t"
    }

    fn default_scale(&self) -> f32 {
        if self.0 == AdditiveClipFormat::Additive1 {
            0.0
        } else {
            1.0
        }
    }

    fn apply_base(&self, _transform_index: u32, base_transform: &Vqvf, transform: &Vqvf) -> Vqvf {
        apply_additive_to_base(self.0, base_transform, transform)
    }
}

/// A sample of a transform track as a `vqvf`: a VQ track has a scale of 1.0, a VQS track its uniform scale in `[xyz]`.
fn read_vqv(samples: &TrackSamples, sample_index: usize) -> Vqvf {
    let sample = match samples {
        TrackSamples::Vqv(v) => v.get(sample_index).copied(),
        TrackSamples::Vq(v) => v.get(sample_index).map(|sample| Vqvf {
            rotation: sample.rotation,
            translation: sample.translation,
            scale: Vector4f::splat(1.0),
        }),
        TrackSamples::Vqs(v) => v.get(sample_index).map(|sample| Vqvf {
            rotation: sample.rotation,
            translation: sample.translation_scale,
            scale: sample.translation_scale.dup_w(),
        }),
        _ => None,
    };
    sample.expect("a sample of a transform track")
}

/// Writes a `vqvf` into a sample: a VQ track drops the scale, a VQS track keeps the `[x]` scale.
fn write_vqv(samples: &mut TrackSamples, sample_index: usize, transform: &Vqvf) {
    let [x, y, z, _] = transform.translation.to_array();
    let written = match samples {
        TrackSamples::Vqv(v) => v.get_mut(sample_index).map(|sample| *sample = *transform),
        TrackSamples::Vq(v) => v.get_mut(sample_index).map(|sample| {
            *sample = Vqf {
                rotation: transform.rotation,
                translation: transform.translation,
            };
        }),
        TrackSamples::Vqs(v) => v.get_mut(sample_index).map(|sample| {
            *sample = Vqsf {
                rotation: transform.rotation,
                translation_scale: Vector4f::new(x, y, z, transform.scale.x()),
            };
        }),
        _ => None,
    };
    assert!(written.is_some(), "a sample of a transform track");
}

/// The bind transform of a track: its default value, with the scale of its track type.
fn bind_transform(track_type: TrackType, desc: &TrackDescTransform) -> Vqvf {
    let mut transform = desc.default_value;
    match track_type {
        TrackType::Vqf => transform.scale = Vector4f::splat(1.0),
        TrackType::Vqsf => transform.scale = transform.scale.dup_x(),
        _ => {}
    }
    transform
}

/// `convert_clip_to_space`: converts a local space clip and its default values into `space`. Returns the local
/// space bind pose: the default values before the conversion.
///
/// A VQ track has no scale, we convert through a `vqvf` transform with a scale of 1.0. A VQS track has a uniform
/// scale, we convert through a `vqvf` transform with the scale in `[xyz]`. The product of transforms without scale
/// has no scale, the product of uniform scales is uniform.
fn convert_clip_to_space(clip: &mut TrackArray, space: TransformSpace) -> Vec<Vqvf> {
    let track_type = clip.track_type();
    let num_samples = clip.num_samples_per_track() as usize;
    let descs: Vec<TrackDescTransform> = clip
        .tracks()
        .iter()
        .map(|track| *track.transform_desc().expect("Expected a transform track"))
        .collect();
    let parent_indices: Vec<u32> = descs.iter().map(|desc| desc.parent_index).collect();
    let local_bind_pose: Vec<Vqvf> = descs
        .iter()
        .map(|desc| bind_transform(track_type, desc))
        .collect();

    // The default values are the bind pose, we put it in the new space as well
    let mut pose = local_bind_pose.clone();
    convert_pose_to_space(space, &mut pose, &parent_indices);
    for (track, transform) in clip.tracks_mut().iter_mut().zip(&pose) {
        track
            .transform_desc_mut()
            .expect("Expected a transform track")
            .default_value = *transform;
    }

    for sample_index in 0..num_samples {
        for (transform, track) in pose.iter_mut().zip(clip.tracks()) {
            *transform = read_vqv(track.samples(), sample_index);
        }
        convert_pose_to_space(space, &mut pose, &parent_indices);
        for (track, transform) in clip.tracks_mut().iter_mut().zip(&pose) {
            write_vqv(track.samples_mut(), sample_index, transform);
        }
    }
    clip.set_transform_space(space);
    local_bind_pose
}

/// `create_additive_base_clip`: converts the clip to be relative to the bind pose (its default values).
/// With `local_bind_pose`, the clip is in mesh or mesh rotation space: its default values hold the bind pose in
/// that space, and `local_bind_pose` holds it in local space. The base is always in local space.
///
/// A VQ track has no scale, we convert through a `vqvf` transform with a scale of 1.0. The scale of the result is
/// the identity of the additive format, thus we can drop it. A VQS track has a uniform scale, we convert through a
/// `vqvf` transform with the scale in `[xyz]`. The scale of the result stays uniform.
fn create_additive_base_clip(
    options: &Options,
    clip: &mut TrackArray,
    local_bind_pose: Option<&[Vqvf]>,
) -> (TrackArray, AdditiveClipFormat) {
    let track_type = clip.track_type();
    let num_samples = clip.num_samples_per_track() as usize;
    let additive_format = if options.is_bind_pose_relative {
        AdditiveClipFormat::Relative
    } else if options.is_bind_pose_additive0 {
        AdditiveClipFormat::Additive0
    } else {
        AdditiveClipFormat::Additive1
    };

    let mut base_tracks = Vec::with_capacity(clip.num_tracks() as usize);
    for (bone_index, track) in clip.tracks_mut().iter_mut().enumerate() {
        let desc = track
            .transform_desc_mut()
            .expect("Expected a transform track");
        let bind = bind_transform(track_type, desc);

        // Reset our default value to the additive identity
        desc.default_value = Vqvf::identity();
        if options.is_bind_pose_additive1 {
            desc.default_value.scale = Vector4f::splat(0.0);
        }

        for sample_index in 0..num_samples {
            let transform = read_vqv(track.samples(), sample_index);
            let additive = match additive_format {
                AdditiveClipFormat::Relative => convert_to_relative(&bind, &transform),
                AdditiveClipFormat::Additive0 => convert_to_additive0(&bind, &transform),
                _ => convert_to_additive1(&bind, &transform),
            };
            write_vqv(track.samples_mut(), sample_index, &additive);
        }

        let base_transform = local_bind_pose.map_or(bind, |pose| {
            *pose
                .get(bone_index)
                .expect("a bind pose transform per bone")
        });
        base_tracks.push(Track::new_vqvf(
            TrackDescTransform::default(),
            vec![base_transform],
            30.0,
        ));
    }
    (TrackArray::from_tracks(base_tracks), additive_format)
}

fn write_output(options: &Options, bytes: &[u8]) -> anyhow::Result<()> {
    if let Some(path) = &options.output_bin_filename {
        std::fs::write(path, bytes)
            .with_context(|| format!("Failed to write {}", path.display()))?;
    }
    Ok(())
}

fn run(mut options: Options) -> anyhow::Result<()> {
    if options.is_mesh_space && options.is_mesh_rotation_space {
        bail!("Cannot use '-mesh_space' and '-mesh_rotation_space' together");
    }
    if options.is_mesh_rotation_space && options.is_bind_pose_relative {
        bail!("The mesh rotation space does not support '-bind_rel'");
    }

    let input = std::fs::read(&options.input_filename)
        .with_context(|| format!("Failed to read {}", options.input_filename.display()))?;
    let mut transform_tracks = TrackArray::default();
    let mut base_clip = TrackArray::default();
    let mut additive_format = AdditiveClipFormat::None;
    let mut scalar_tracks = TrackArray::default();
    let mut file_settings = None;
    // The category of the tracks: an empty track list keeps the type of its file
    let mut is_transform = true;
    let file_type = if is_acl_bin_file(&options.input_filename) {
        let buffer = AlignedBuffer::from_bytes(&input);
        let tracks = CompressedTracks::new(buffer.as_bytes(), true)
            .map_err(|err| anyhow!("Invalid input binary track list: {err:?}"))?;
        is_transform = tracks.track_type().is_transform();
        let track_list = convert_to_track_array(tracks)
            .map_err(|err| anyhow!("Failed to convert input binary track list: {err:?}"))?;
        if is_transform {
            transform_tracks = track_list;
        } else {
            scalar_tracks = track_list;
        }
        None
    } else {
        Some(ClipReader::new(&input).file_type())
    };
    let mut reader = ClipReader::new(&input);
    if let Some(file_type) = file_type {
        match file_type {
            SjsonFileType::RawClip => {
                let clip = reader.read_raw_clip().map_err(|err| anyhow!("{err}"))?;
                transform_tracks = clip.track_list;
                base_clip = clip.additive_base_track_list;
                additive_format = clip.additive_format;
                // Like the C++ tool, we ignore the settings of a raw clip file
            }
            SjsonFileType::RawTrackList => {
                let list = reader
                    .read_raw_track_list()
                    .map_err(|err| anyhow!("{err}"))?;
                if !list.track_list.is_empty() && list.track_list.track_type().is_transform() {
                    // Re-interpret things as a raw clip
                    transform_tracks = list.track_list;
                } else {
                    is_transform = false;
                    scalar_tracks = list.track_list;
                }
                file_settings = list.settings;
            }
            SjsonFileType::Unknown => bail!("Unknown SJSON file type"),
        }
    }

    // A clip file holds only the name of the custom base format, not its base adapter
    if additive_format == AdditiveClipFormat::Custom {
        bail!("The clip uses the custom base format, acl_compressor has no base adapter for it");
    }

    let mut regression_error_threshold = 0.1;
    let mut database_settings = CompressionDatabaseSettings::default();
    let mut settings = match (&options.config_filename, file_settings) {
        (Some(_), _) => {
            // Override whatever the ACL SJSON file might have contained
            let mut settings = CompressionSettings::default_settings();
            regression_error_threshold =
                read_config(&mut options, &mut settings, &mut database_settings)?;

            // If we enable database support, make sure we don't use keyframe stripping
            if settings.enable_database_support {
                settings.keyframe_stripping = CompressionKeyframeStrippingSettings::default();
            }
            // If we aren't using the variable packing formats, disable keyframe stripping
            if !settings.rotation_format.is_variable()
                && !settings.translation_format.is_variable()
                && !settings.scale_format.is_variable()
            {
                settings.keyframe_stripping = CompressionKeyframeStrippingSettings::default();
            }
            settings
        }
        (None, Some(settings)) => settings,
        // Use default settings if we aren't using external config
        (None, None) => CompressionSettings::default_settings(),
    };

    // The custom base format needs a base, scalar tracks do not use one
    let has_bind_pose_base = options.is_bind_pose_relative
        || options.is_bind_pose_additive0
        || options.is_bind_pose_additive1;
    if options.use_custom_base_format && is_transform && base_clip.is_empty() && !has_bind_pose_base
    {
        bail!(
            "'-base_custom' requires a clip with a base: use a clip file with a base or a '-bind_*' option"
        );
    }

    // The option and the config replace the playback scale of the clip file, scalar tracks do not use it
    if let Some(playback_scale) = options.playback_scale {
        // The comparison is false with NaN
        if !(playback_scale.is_finite() && playback_scale > 0.0) {
            bail!("The playback scale must be positive and finite");
        }
        transform_tracks.set_playback_scale(playback_scale);
    }

    // The runtime transform type that compression uses
    let mut transform_runtime_type = TransformRuntimeType::Automatic;
    if is_transform {
        // Convert a local space clip without a base into mesh or mesh rotation space
        // Keep its local space bind pose
        let local_bind_pose = if (options.is_mesh_space || options.is_mesh_rotation_space)
            && transform_tracks.transform_space() == TransformSpace::Local
            && base_clip.is_empty()
        {
            let new_space = if options.is_mesh_rotation_space {
                TransformSpace::MeshRotation
            } else {
                TransformSpace::Mesh
            };
            Some(convert_clip_to_space(&mut transform_tracks, new_space))
        } else {
            None
        };
        if base_clip.is_empty() && has_bind_pose_base {
            (base_clip, additive_format) = create_additive_base_clip(
                &options,
                &mut transform_tracks,
                local_bind_pose.as_deref(),
            );
        }

        // The legacy precise error metric does not support additive clips, those use the default runtime transform type
        if options.use_vqv_error_metric {
            transform_runtime_type = TransformRuntimeType::Vqvf;
        } else if options.use_matrix_error_metric {
            transform_runtime_type = TransformRuntimeType::Matrix3x4f;
        } else if additive_format == AdditiveClipFormat::None
            && transform_tracks.transform_space() == TransformSpace::Local
            && options.use_precise_error_metric
        {
            bail!("The legacy precise error metric is not supported");
        }
    }

    // Allow command line argument to override compression level
    if let Some(level) = options.compression_level {
        settings.level = level;
    }
    settings.transform_runtime_type = transform_runtime_type;

    // The base of the clip, if any: the clip tracks hold their transform space
    // With '-base_custom', the custom base format combines the transforms with the built-in base format of the clip
    let base_adapter = BuiltinBaseAdapter(additive_format);
    let mut transform_base = TransformBase::default();
    if additive_format != AdditiveClipFormat::None && !base_clip.is_empty() {
        transform_base.tracks = Some(&base_clip);
        if options.use_custom_base_format {
            transform_base.format = AdditiveClipFormat::Custom;
            transform_base.adapter = Some(&base_adapter);
        } else {
            transform_base.format = additive_format;
        }
    }

    // Pre-process
    // If we retain full precision, use lossless pre-processing
    let is_lossless = settings.rotation_format == RotationFormat::QuatfFull
        && settings.translation_format == VectorFormat::Vector3fFull
        && settings.scale_format == VectorFormat::Vector3fFull;
    let pre_process_settings = PreProcessSettings {
        actions: PreProcessActions::RECOMMENDED,
        precision_policy: if is_lossless {
            PreProcessPrecisionPolicy::Lossless
        } else {
            PreProcessPrecisionPolicy::Lossy
        },
        transform_runtime_type: settings.transform_runtime_type,
        transform_base,
        ..PreProcessSettings::default()
    };
    pre_process_track_list(&pre_process_settings, &mut transform_tracks)
        .map_err(|err| anyhow!("Failed to pre-process the track list: {err:?}"))?;

    // When regression testing or writing to a binary output, we include all the metadata
    if options.regression_testing || options.output_bin_filename.is_some() {
        settings.metadata.include_track_list_name = true;
        settings.metadata.include_track_names = true;
        settings.metadata.include_parent_track_indices = is_transform;
        settings.metadata.include_track_descriptions = true;
    }

    if !is_transform && scalar_tracks.is_empty() {
        return Ok(()); // Nothing to compress
    }
    let compression_start = std::time::Instant::now();
    let compressed = if is_transform {
        compress_track_list_with_base(&transform_tracks, &settings, transform_base)
    } else {
        // Scalar tracks use only some of the settings
        compress_track_list(&scalar_tracks, &settings)
    }
    .map_err(|err| anyhow!("Failed to compress: {err:?}"))?;
    if options.output_stats {
        println!(
            "compression_time: {:.9}",
            compression_start.elapsed().as_secs_f64()
        );
    }
    if options.regression_testing {
        let buffer = AlignedBuffer::from_bytes(&compressed);
        let tracks = CompressedTracks::new(buffer.as_bytes(), true)
            .map_err(|err| anyhow!("Compressed tracks are invalid: {err:?}"))?;
        if is_transform {
            validate::validate_accuracy_transforms(
                &transform_tracks,
                transform_base,
                &settings,
                tracks,
                regression_error_threshold,
            )?;
            validate::validate_metadata(&transform_tracks, tracks)?;
            validate::validate_convert(&transform_tracks)?;
            if settings.enable_database_support {
                // Drop all the metadata and make a second copy for testing
                // This will ensure we have two clips with different hashes
                let mut settings1 = settings;
                settings1.metadata.include_track_list_name = false;
                settings1.metadata.include_track_names = false;
                settings1.metadata.include_parent_track_indices = false;
                settings1.metadata.include_track_descriptions = false;
                let compressed1 =
                    compress_track_list_with_base(&transform_tracks, &settings1, transform_base)
                        .map_err(|err| anyhow!("Failed to compress: {err:?}"))?;
                let buffer1 = AlignedBuffer::from_bytes(&compressed1);
                let tracks1 = CompressedTracks::new(buffer1.as_bytes(), true)
                    .map_err(|err| anyhow!("Compressed tracks are invalid: {err:?}"))?;
                anyhow::ensure!(tracks.hash() != tracks1.hash(), "Hashes should not match");
                validate_database::validate_db(
                    &transform_tracks,
                    transform_base,
                    &database_settings,
                    &settings,
                    tracks,
                    tracks1,
                )?;
            }
        } else {
            validate::validate_accuracy_scalars(
                &scalar_tracks,
                tracks,
                regression_error_threshold,
            )?;
            validate::validate_metadata(&scalar_tracks, tracks)?;
            validate::validate_convert(&scalar_tracks)?;
        }
    }
    write_output(&options, &compressed)?;
    Ok(())
}

fn main() -> ExitCode {
    let result = run(parse_options());
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            println!("{err:#}");
            ExitCode::FAILURE
        }
    }
}

fn is_acl_bin_file(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext == "acl")
}
