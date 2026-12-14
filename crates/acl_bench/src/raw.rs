//! `read_raw`: reads SJSON raw clips and track lists, prints a hash of what was read.
//! `cpp_reference read_raw` prints the same hashes with the C++ clip reader.
//! `write_raw`: writes raw tracks as SJSON track lists, prints a hash of the text.

use std::path::{Path, PathBuf};

use acl_compression::io::clip_reader::ClipReaderErrorKind;
use acl_compression::io::{ClipReader, SjsonFileType};
use acl_compression::{CompressionSettings, TrackArray, TrackSamples};
use acl_core::math::{Quatf, Vector4f};
use anyhow::Context as _;

use crate::Fnv1a64;

struct RawHasher(Fnv1a64);

impl RawHasher {
    fn add(&mut self, value: f32) {
        self.0.add(value);
    }

    fn add_u32(&mut self, value: u32) {
        self.0.add(f32::from_bits(value));
    }

    fn add_vector3(&mut self, v: Vector4f) {
        let [x, y, z, _] = v.to_array();
        self.add(x);
        self.add(y);
        self.add(z);
    }

    fn add_quat(&mut self, q: Quatf) {
        for v in q.to_array() {
            self.add(v);
        }
    }

    fn add_settings(&mut self, settings: Option<&CompressionSettings>) {
        self.add_u32(u32::from(settings.is_some()));
        if let Some(settings) = settings {
            self.add_u32(settings.level as u32);
            self.add_u32(settings.rotation_format as u32);
            self.add_u32(settings.translation_format as u32);
            self.add_u32(settings.scale_format as u32);
            self.add_u32(settings.scalar_format as u32);
        }
    }

    fn add_track_list(&mut self, list: &TrackArray) {
        self.add_u32(list.num_tracks());
        self.add_u32(list.transform_space() as u32);
        self.add(list.playback_scale());
        for track in list.tracks() {
            self.add_u32(track.track_type() as u32);
            self.add_u32(track.interpolator() as u32);
            self.add_u32(track.num_samples());
            self.add(if track.num_samples() != 0 {
                track.sample_rate()
            } else {
                0.0
            });
            if let Some(desc) = track
                .transform_desc()
                .filter(|_| track.track_type().is_transform())
            {
                self.add_u32(desc.output_index);
                self.add_u32(desc.parent_index);
                self.add(desc.precision);
                self.add(desc.shell_distance);
                self.add_quat(desc.default_value.rotation);
                self.add_vector3(desc.default_value.translation);
                self.add_vector3(desc.default_value.scale);
            } else if let Some(desc) = track.scalar_desc() {
                self.add_u32(desc.output_index);
                self.add(desc.precision);
            } else {
                // An empty placeholder track: C++ default tracks are float1f with a transform description
                let desc = track.transform_desc().copied().unwrap_or_default();
                self.add_u32(desc.output_index);
                self.add(0.00001);
            }
            self.add_samples(track.samples());
        }
    }

    fn add_samples(&mut self, samples: &TrackSamples) {
        macro_rules! floats {
            ($v:expr) => {
                for s in $v {
                    for c in s {
                        self.add(*c);
                    }
                }
            };
        }
        macro_rules! floats_ex {
            ($v:expr) => {
                for s in $v {
                    self.add_u32(s.interpolator as u32);
                    for c in &s.value {
                        self.add(*c);
                    }
                }
            };
        }
        match samples {
            TrackSamples::Float1(v) => v.iter().for_each(|s| self.add(*s)),
            TrackSamples::Float2(v) => floats!(v),
            TrackSamples::Float3(v) => floats!(v),
            TrackSamples::Float4(v) => floats!(v),
            TrackSamples::Vector4(v) => v
                .iter()
                .for_each(|s| s.to_array().into_iter().for_each(|c| self.add(c))),
            TrackSamples::Vqv(v) => {
                for s in v {
                    self.add_quat(s.rotation);
                    self.add_vector3(s.translation);
                    self.add_vector3(s.scale);
                }
            }
            TrackSamples::Vq(v) => {
                for s in v {
                    self.add_quat(s.rotation);
                    self.add_vector3(s.translation);
                }
            }
            TrackSamples::Vqs(v) => {
                for s in v {
                    self.add_quat(s.rotation);
                    s.translation_scale
                        .to_array()
                        .into_iter()
                        .for_each(|c| self.add(c));
                }
            }
            TrackSamples::Float1Ex(v) => {
                for s in v {
                    self.add_u32(s.interpolator as u32);
                    self.add(s.value);
                }
            }
            TrackSamples::Float2Ex(v) => floats_ex!(v),
            TrackSamples::Float3Ex(v) => floats_ex!(v),
            TrackSamples::Float4Ex(v) => floats_ex!(v),
            TrackSamples::Vector4Ex(v) => {
                for s in v {
                    self.add_u32(s.interpolator as u32);
                    s.value.to_array().into_iter().for_each(|c| self.add(c));
                }
            }
        }
    }
}

/// The `.sjson` files of the arguments; directories are listed, sorted.
pub fn collect_sjson(args: &[String]) -> anyhow::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for arg in args {
        let path = PathBuf::from(arg);
        if path.is_dir() {
            let mut dir_files = Vec::new();
            for entry in std::fs::read_dir(&path)
                .with_context(|| format!("cannot list {}", path.display()))?
            {
                let entry_path = entry?.path();
                if entry_path.to_string_lossy().ends_with(".sjson") {
                    dir_files.push(entry_path);
                }
            }
            dir_files.sort();
            files.extend(dir_files);
        } else {
            files.push(path);
        }
    }
    Ok(files)
}

const fn error_code(kind: ClipReaderErrorKind) -> u32 {
    // The numbering of clip_reader_error: the parser errors, then the clip reader errors after Last (19)
    match kind {
        ClipReaderErrorKind::Parser(kind) => kind as u32,
        ClipReaderErrorKind::UnsupportedVersion => 19,
        ClipReaderErrorKind::NoParentBoneWithThatName => 20,
        ClipReaderErrorKind::NoBoneWithThatName => 21,
        ClipReaderErrorKind::UnsignedIntegerExpected => 22,
        ClipReaderErrorKind::InvalidCompressionSetting => 23,
        ClipReaderErrorKind::InvalidAdditiveClipFormat => 24,
        ClipReaderErrorKind::PositiveValueExpected => 25,
        ClipReaderErrorKind::InvalidTrackType => 26,
        ClipReaderErrorKind::InvalidTrackInterpolator => 27,
        ClipReaderErrorKind::InvalidTransformSpace => 28,
    }
}

fn read_one(path: &Path) -> anyhow::Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let name = path
        .file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    let mut reader = ClipReader::new(&bytes);
    let mut hasher = RawHasher(Fnv1a64::new());
    let result = match reader.file_type() {
        SjsonFileType::RawClip => reader.read_raw_clip().map(|clip| {
            hasher.add_settings(clip.settings.as_ref());
            hasher.add_u32(clip.additive_format as u32);
            hasher.add_track_list(&clip.track_list);
            hasher.add_track_list(&clip.additive_base_track_list);
        }),
        SjsonFileType::RawTrackList => reader.read_raw_track_list().map(|list| {
            hasher.add_settings(list.settings.as_ref());
            hasher.add_track_list(&list.track_list);
        }),
        SjsonFileType::Unknown => return Ok(format!("{name} error unknown")),
    };
    Ok(match result {
        Ok(()) => format!("{name} ok {:016x}", hasher.0.0),
        Err(error) => format!(
            "{name} error {} {} {}",
            error_code(error.kind),
            error.line,
            error.column
        ),
    })
}

pub fn read_raw(files: &[PathBuf]) -> anyhow::Result<()> {
    for path in files {
        println!("{}", read_one(path)?);
    }
    Ok(())
}

/// `convert`: converts compressed clips back to raw tracks, prints a hash of the raw tracks.
pub fn convert(clips: &[PathBuf]) -> anyhow::Result<()> {
    for path in clips {
        let name = path
            .file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
        let bytes =
            std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        let buffer = acl_core::AlignedBuffer::from_bytes(&bytes);
        let Ok(tracks) = acl_core::CompressedTracks::new(buffer.as_bytes(), true) else {
            println!("{name} invalid");
            continue;
        };
        match acl_compression::convert_to_track_array(tracks) {
            Ok(list) => {
                let mut hasher = RawHasher(Fnv1a64::new());
                hasher.add_track_list(&list);
                println!("{name} ok {:016x}", hasher.0.0);
            }
            Err(error) => println!("{name} error {error}"),
        }
    }
    Ok(())
}

/// Loads raw tracks from a compressed clip (.acl) or an sjson clip or track list.
fn load_raw_tracks(path: &std::path::Path) -> Option<acl_compression::TrackArray> {
    let bytes = std::fs::read(path).ok()?;
    if path.extension().is_some_and(|e| e == "acl") {
        let buffer = acl_core::AlignedBuffer::from_bytes(&bytes);
        let tracks = acl_core::CompressedTracks::new(buffer.as_bytes(), true).ok()?;
        return acl_compression::convert_to_track_array(tracks).ok();
    }
    let mut reader = acl_compression::io::ClipReader::new(&bytes);
    match reader.file_type() {
        acl_compression::io::SjsonFileType::RawClip => {
            reader.read_raw_clip().ok().map(|clip| clip.track_list)
        }
        acl_compression::io::SjsonFileType::RawTrackList => reader
            .read_raw_track_list()
            .ok()
            .map(|list| list.track_list),
        acl_compression::io::SjsonFileType::Unknown => None,
    }
}

/// `compress <raw|default|metadata> <out dir or -> <inputs>`: compresses raw tracks, prints the
/// size and hash of the output and writes it to `<out dir>/<name>.bin`.
pub fn compress(mode: &str, out_dir: &str, files: &[PathBuf]) -> anyhow::Result<()> {
    use acl_compression::CompressionSettings;
    let mut settings = if mode == "raw" {
        CompressionSettings::default()
    } else {
        CompressionSettings::default_settings()
    };
    if mode == "nostrip" {
        settings.keyframe_stripping.strip_trivial = false;
    }
    if mode == "metadata" {
        let metadata = &mut settings.metadata;
        metadata.include_track_list_name = true;
        metadata.include_track_names = true;
        metadata.include_parent_track_indices = true;
        metadata.include_track_descriptions = true;
        metadata.include_contributing_error = true;
    }
    for path in files {
        let name = path
            .file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
        let Some(tracks) = load_raw_tracks(path) else {
            println!("{name} invalid");
            continue;
        };
        let result = if mode == "raw" {
            acl_compression::convert_track_list(&tracks)
        } else {
            acl_compression::compress_track_list(&tracks, &settings)
        };
        match result {
            Ok(bytes) => {
                let header_u32 = |offset: usize| {
                    bytes
                        .get(offset..offset + 4)
                        .and_then(|value| <[u8; 4]>::try_from(value).ok())
                        .map_or(0, u32::from_le_bytes)
                };
                let (size, hash) = (header_u32(0), header_u32(4));
                println!("{name} ok {size} {hash:08x}");
                if out_dir != "-" {
                    std::fs::write(
                        std::path::Path::new(out_dir).join(format!("{name}.bin")),
                        &bytes,
                    )?;
                }
            }
            Err(error) => println!("{name} error {error}"),
        }
    }
    Ok(())
}

/// Loads raw tracks, and the settings of an sjson clip or track list.
fn load_raw_tracks_with_settings(path: &Path) -> Option<(TrackArray, Option<CompressionSettings>)> {
    if path.extension().is_some_and(|e| e == "acl") {
        return load_raw_tracks(path).map(|tracks| (tracks, None));
    }
    let bytes = std::fs::read(path).ok()?;
    let mut reader = ClipReader::new(&bytes);
    match reader.file_type() {
        SjsonFileType::RawClip => reader
            .read_raw_clip()
            .ok()
            .map(|clip| (clip.track_list, clip.settings)),
        SjsonFileType::RawTrackList => reader
            .read_raw_track_list()
            .ok()
            .map(|list| (list.track_list, list.settings)),
        SjsonFileType::Unknown => None,
    }
}

/// `write_raw <out dir or -> <inputs>`: reads raw tracks (with the settings of sjson files) and
/// writes them as an sjson track list, prints the size and an FNV-1a hash of the text and writes
/// it to `<out dir>/<name>` (`.sjson` appended when it is not `.acl.sjson`).
/// `cpp_reference write_raw` prints the same with the C++ clip writer.
pub fn write_raw(out_dir: &str, files: &[PathBuf]) -> anyhow::Result<()> {
    for path in files {
        let name = path
            .file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
        let Some((tracks, settings)) = load_raw_tracks_with_settings(path) else {
            println!("{name} invalid");
            continue;
        };
        let text = acl_compression::io::write_track_list_to_string(&tracks, settings.as_ref());
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for byte in text.bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        println!("{name} ok {} {hash:016x}", text.len());
        if out_dir != "-" {
            let file_name = if name.ends_with(".acl.sjson") {
                name
            } else {
                format!("{name}.sjson")
            };
            std::fs::write(Path::new(out_dir).join(file_name), text)?;
        }
    }
    Ok(())
}
