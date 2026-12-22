// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Reader of raw clips and raw track lists in the SJSON format (`acl/io/clip_reader.h`).
//!
//! Text values are parsed as doubles and rounded to floats, as in C++. Binary exact files store
//! the bits of each value in hexadecimal.

use alloc::{string::String, vec, vec::Vec};
use core::fmt;

use super::sjson::{Parser, ParserError, ParserErrorKind, parse_hex_prefix};
use crate::settings::{
    AdditiveClipFormat, CompressionLevel, CompressionSettings, ScalarFormat, TransformSpace,
    rotation_format_from_name, vector_format_from_name,
};
use crate::track::{
    ExtendedSample, SampleInterpolator, Track, TrackDescScalar, TrackDescTransform,
    TrackInterpolator, TrackSamples, track_type_from_name,
};
use crate::track_array::TrackArray;
use acl_core::math::transform::{
    Vqf, Vqsf, Vqvf, quat_from_f64, quat_is_finite, quat_normalize_deterministic,
    vector_is_finite3, vector3_from_f64,
};
use acl_core::math::{Quatf, Vector4f};
use acl_core::types::{INVALID_TRACK_INDEX, TrackType};

/// Each type of raw content that an SJSON ACL file might contain (`sjson_file_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SjsonFileType {
    Unknown,
    RawClip,
    RawTrackList,
}

/// The reasons reading a clip can fail (`clip_reader_error`).
///
/// It extends the errors of the SJSON parser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipReaderErrorKind {
    /// An error of the SJSON parser, the other variants are those that the clip reader adds.
    Parser(ParserErrorKind),
    UnsupportedVersion,
    NoParentBoneWithThatName,
    NoBoneWithThatName,
    UnsignedIntegerExpected,
    InvalidCompressionSetting,
    InvalidAdditiveClipFormat,
    PositiveValueExpected,
    InvalidTrackType,
    InvalidTrackInterpolator,
    InvalidTransformSpace,
}

impl ClipReaderErrorKind {
    /// A description of the error.
    pub const fn description(self) -> &'static str {
        match self {
            Self::Parser(kind) => kind.description(),
            Self::UnsupportedVersion => {
                "This library does not support this version of animation file"
            }
            Self::NoParentBoneWithThatName => "There is no parent bone with this name",
            Self::NoBoneWithThatName => "The skeleton does not define a bone with this name",
            Self::UnsignedIntegerExpected => "An unsigned integer is expected here",
            Self::InvalidCompressionSetting => "Invalid compression settings provided",
            Self::InvalidAdditiveClipFormat => "Invalid additive clip format provided",
            Self::PositiveValueExpected => "A positive value is expected here",
            Self::InvalidTrackType => "Invalid raw track type",
            Self::InvalidTrackInterpolator => "Invalid raw track interpolator",
            Self::InvalidTransformSpace => "Invalid transform space provided",
        }
    }
}

/// A clip reader error and where it happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClipReaderError {
    pub kind: ClipReaderErrorKind,
    pub line: u32,
    pub column: u32,
}

impl Default for ClipReaderError {
    fn default() -> Self {
        Self {
            kind: ClipReaderErrorKind::Parser(ParserErrorKind::None),
            line: 0,
            column: 0,
        }
    }
}

impl From<ParserError> for ClipReaderError {
    fn from(e: ParserError) -> Self {
        Self {
            kind: ClipReaderErrorKind::Parser(e.kind),
            line: e.line,
            column: e.column,
        }
    }
}

impl fmt::Display for ClipReaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} (line {}, column {})",
            self.kind.description(),
            self.line,
            self.column
        )
    }
}

impl core::error::Error for ClipReaderError {}

/// Raw transform tracks (`sjson_raw_clip`).
#[derive(Clone, Debug, Default)]
pub struct RawClip {
    /// The transform tracks of the clip, they hold the transform space of the clip.
    pub track_list: TrackArray,
    /// The additive base, always in local space; empty without a base.
    pub additive_base_track_list: TrackArray,
    /// The additive format of the clip, `None` when the clip has no additive base.
    pub additive_format: AdditiveClipFormat,
    /// The compression settings of the file, when it has some.
    pub settings: Option<CompressionSettings>,
}

/// Raw scalar or transform tracks (`sjson_raw_track_list`).
#[derive(Clone, Debug, Default)]
pub struct RawTrackList {
    /// The tracks of the track list.
    pub track_list: TrackArray,
    /// The compression settings of the file, when it has some.
    pub settings: Option<CompressionSettings>,
}

type ReadResult<T> = Result<T, ClipReaderError>;

/// Reads an SJSON ACL file (`acl::clip_reader`).
pub struct ClipReader<'a> {
    parser: Parser<'a>,
    version: u32,
    num_samples: u32,
    sample_rate: f32,
    clip_name: &'a [u8],
    is_binary_exact: bool,
    additive_format: AdditiveClipFormat,
    additive_base_num_samples: u32,
    additive_base_sample_rate: f32,
    transform_space: TransformSpace,
    playback_scale: f32,
    has_settings: bool,
    error_threshold: f32,
    bone_names: Vec<&'a [u8]>,
}

impl<'a> ClipReader<'a> {
    /// A reader of the SJSON text in `input`.
    ///
    /// The reader does not copy the buffer, it borrows it.
    pub fn new(input: &'a [u8]) -> Self {
        Self {
            parser: Parser::new(input),
            version: 0,
            num_samples: 0,
            sample_rate: 0.0,
            clip_name: b"",
            is_binary_exact: false,
            additive_format: AdditiveClipFormat::None,
            additive_base_num_samples: 0,
            additive_base_sample_rate: 0.0,
            transform_space: TransformSpace::Local,
            playback_scale: 1.0,
            has_settings: false,
            error_threshold: 0.0,
            bone_names: Vec::new(),
        }
    }

    /// Whether the file holds a raw clip, a raw track list, or something else.
    pub fn file_type(&mut self) -> SjsonFileType {
        self.parser.reset_state();
        if self.read_version().is_err() {
            return SjsonFileType::Unknown;
        }
        if self.parser.object_begins_named("clip") {
            return SjsonFileType::RawClip;
        }
        if self.parser.object_begins_named("track_list") {
            return SjsonFileType::RawTrackList;
        }
        SjsonFileType::Unknown
    }

    /// Reads a raw clip of transform tracks.
    ///
    /// # Errors
    /// Where and why the file is not a valid raw clip.
    pub fn read_raw_clip(&mut self) -> ReadResult<RawClip> {
        self.parser.reset_state();
        self.read_version()?;
        self.read_raw_clip_header()?;
        let settings = self.read_settings()?;
        let mut track_list = self.create_skeleton()?;
        let mut additive_base_track_list = TrackArray::default();
        self.read_tracks(&mut track_list, &mut additive_base_track_list)?;
        let additive_format = if additive_base_track_list.is_empty() {
            AdditiveClipFormat::None
        } else {
            self.additive_format
        };
        track_list.set_transform_space(self.transform_space);
        track_list.set_playback_scale(self.playback_scale);
        self.nothing_follows()?;
        Ok(RawClip {
            track_list,
            additive_base_track_list,
            additive_format,
            settings,
        })
    }

    /// Reads a raw track list.
    ///
    /// # Errors
    /// Where and why the file is not a valid raw track list.
    pub fn read_raw_track_list(&mut self) -> ReadResult<RawTrackList> {
        self.parser.reset_state();
        self.read_version()?;
        self.read_raw_track_list_header()?;
        let settings = self.read_settings()?;
        let mut track_list = self.create_track_list()?;
        track_list.set_transform_space(self.transform_space);
        track_list.set_playback_scale(self.playback_scale);
        self.nothing_follows()?;
        Ok(RawTrackList {
            track_list,
            settings,
        })
    }

    fn parser_error(&self) -> ClipReaderError {
        self.parser.error().into()
    }

    const fn error(&self, kind: ClipReaderErrorKind) -> ClipReaderError {
        let (line, column) = self.parser.position();
        ClipReaderError { kind, line, column }
    }

    /// Fails with the parser error unless `ok`.
    fn check(&self, ok: bool) -> ReadResult<()> {
        if ok { Ok(()) } else { Err(self.parser_error()) }
    }

    fn read_version(&mut self) -> ReadResult<()> {
        let Some(version) = self.parser.read_u32("version") else {
            return Err(self.parser_error());
        };
        self.version = version;
        if version > 6 {
            return Err(self.error(ClipReaderErrorKind::UnsupportedVersion));
        }
        Ok(())
    }

    /// Reads a sample count stored as a double, which must be an integer.
    fn to_num_samples(&self, value: f64) -> ReadResult<u32> {
        let num_samples = f64_to_u32(value);
        #[expect(
            clippy::float_cmp,
            reason = "the value must be an exact integer, as in C++"
        )]
        if f64::from(num_samples) != value {
            return Err(self.error(ClipReaderErrorKind::UnsignedIntegerExpected));
        }
        Ok(num_samples)
    }

    fn read_num_samples_and_sample_rate(&mut self) -> ReadResult<()> {
        let num_samples = self
            .parser
            .read_f64("num_samples")
            .ok_or_else(|| self.parser_error())?;
        self.num_samples = self.to_num_samples(num_samples)?;
        let sample_rate = self
            .parser
            .read_f64("sample_rate")
            .ok_or_else(|| self.parser_error())?;
        self.sample_rate = sample_rate as f32;
        if self.sample_rate <= 0.0 {
            return Err(self.error(ClipReaderErrorKind::PositiveValueExpected));
        }
        Ok(())
    }

    fn read_raw_clip_header(&mut self) -> ReadResult<()> {
        let ok = self.parser.object_begins_named("clip");
        self.check(ok)?;
        self.clip_name = self.parser.try_read_str("name", b"").0;
        self.read_num_samples_and_sample_rate()?;

        // Version 1 had an error_threshold field, skip it
        if self.version == 1 && self.parser.read_f64("error_threshold").is_none() {
            return Err(self.parser_error());
        }

        // Optional value
        self.is_binary_exact = self.parser.try_read_bool("is_binary_exact", false).0;

        // Optional value
        let additive_format = self.parser.try_read_str("additive_format", b"none").0;
        self.additive_format = AdditiveClipFormat::from_name(additive_format)
            .ok_or_else(|| self.error(ClipReaderErrorKind::InvalidAdditiveClipFormat))?;

        let _additive_base_name = self.parser.try_read_str("additive_base_name", b"").0;
        let num_samples = self.parser.try_read_f64("additive_base_num_samples", 1.0).0;
        self.additive_base_num_samples = f64_to_u32(num_samples);
        #[expect(
            clippy::float_cmp,
            reason = "the value must be an exact integer, as in C++"
        )]
        if f64::from(self.additive_base_num_samples) != num_samples
            || self.additive_base_num_samples == 0
        {
            return Err(self.error(ClipReaderErrorKind::UnsignedIntegerExpected));
        }
        let sample_rate = self
            .parser
            .try_read_f64("additive_base_sample_rate", 30.0)
            .0;
        self.additive_base_sample_rate = sample_rate as f32;
        if self.additive_base_sample_rate <= 0.0 {
            return Err(self.error(ClipReaderErrorKind::PositiveValueExpected));
        }

        self.read_transform_space_and_playback_scale()?;
        let ok = self.parser.object_ends();
        self.check(ok)
    }

    /// The optional transform space and playback scale of a header. The playback scale comes after
    /// `is_binary_exact`: a binary exact file holds it in hexadecimal.
    fn read_transform_space_and_playback_scale(&mut self) -> ReadResult<()> {
        let transform_space = self.parser.try_read_str("transform_space", b"local").0;
        self.transform_space = TransformSpace::from_name(transform_space)
            .ok_or_else(|| self.error(ClipReaderErrorKind::InvalidTransformSpace))?;

        // See `TrackArray::playback_scale`, the comparison is false with NaN
        self.playback_scale = self.read_optional_float("playback_scale", 1.0);
        if !(self.playback_scale.is_finite() && self.playback_scale > 0.0) {
            return Err(self.error(ClipReaderErrorKind::PositiveValueExpected));
        }
        Ok(())
    }

    fn read_raw_track_list_header(&mut self) -> ReadResult<()> {
        let ok = self.parser.object_begins_named("track_list");
        self.check(ok)?;
        self.clip_name = self.parser.try_read_str("name", b"").0;
        self.read_num_samples_and_sample_rate()?;
        // Optional values
        self.is_binary_exact = self.parser.try_read_bool("is_binary_exact", false).0;
        self.read_transform_space_and_playback_scale()?;
        let ok = self.parser.object_ends();
        self.check(ok)
    }

    fn read_settings(&mut self) -> ReadResult<Option<CompressionSettings>> {
        self.has_settings = false;
        if !self.parser.try_object_begins("settings") {
            // Settings are optional, all good
            return Ok(None);
        }

        let defaults = CompressionSettings::default();
        let p = &mut self.parser;
        let _algorithm_name = p.try_read_str("algorithm_name", b"uniformly_sampled").0;
        let level = p.try_read_str("level", defaults.level.name().as_bytes()).0;
        let rotation_format = p
            .try_read_str(
                "rotation_format",
                defaults.rotation_format.name().as_bytes(),
            )
            .0;
        let translation_format = p
            .try_read_str(
                "translation_format",
                defaults.translation_format.name().as_bytes(),
            )
            .0;
        let scale_format = p
            .try_read_str("scale_format", defaults.scale_format.name().as_bytes())
            .0;
        let scalar_format = p
            .try_read_str("scalar_format", defaults.scalar_format.name().as_bytes())
            .0;
        // Legacy, no longer used
        p.try_read_bool("rotation_range_reduction", false);
        p.try_read_bool("translation_range_reduction", false);
        p.try_read_bool("scale_range_reduction", false);

        if p.try_object_begins("segmenting") {
            // Legacy, no longer used
            p.try_read_bool("enabled", false);
            p.try_read_f64("ideal_num_samples", 0.0);
            p.try_read_f64("max_num_samples", 0.0);
            p.try_read_bool("rotation_range_reduction", false);
            p.try_read_bool("translation_range_reduction", false);
            p.try_read_bool("scale_range_reduction", false);
            if !p.is_valid() || !p.object_ends() {
                return Err(self.parser_error());
            }
        }

        // Skip deprecated values
        p.try_read_f64("constant_rotation_threshold_angle", 0.00284714461);
        p.try_read_f64("constant_translation_threshold", 0.001);
        p.try_read_f64("constant_scale_threshold", 0.00001);
        // The precision of every bone of a raw clip, see `process_each_bone`
        let error_threshold = p.try_read_f64("error_threshold", 0.01).0;

        if !p.is_valid() || !p.object_ends() {
            return Err(self.parser_error());
        }

        let invalid = || self.error(ClipReaderErrorKind::InvalidCompressionSetting);
        let settings = CompressionSettings {
            level: CompressionLevel::from_name(level).ok_or_else(invalid)?,
            rotation_format: rotation_format_from_name(rotation_format).ok_or_else(invalid)?,
            translation_format: vector_format_from_name(translation_format).ok_or_else(invalid)?,
            scale_format: vector_format_from_name(scale_format).ok_or_else(invalid)?,
            scalar_format: ScalarFormat::from_name(scalar_format).ok_or_else(invalid)?,
            ..defaults
        };
        self.error_threshold = error_threshold as f32;
        self.has_settings = true;
        Ok(Some(settings))
    }

    fn create_skeleton(&mut self) -> ReadResult<TrackArray> {
        let before_bones = self.parser.save_state();
        let num_bones = self.process_each_bone(None)?;
        self.parser.restore_state(before_bones);

        self.bone_names = vec![b"".as_slice(); num_bones as usize];
        let mut track_list = TrackArray::new(num_bones);
        track_list.set_name(lossy_string(self.clip_name));
        self.process_each_bone(Some(&mut track_list))?;
        Ok(track_list)
    }

    /// Reads the `bones` array. Without tracks it only counts the bones.
    fn process_each_bone(&mut self, mut tracks: Option<&mut TrackArray>) -> ReadResult<u32> {
        let counting = tracks.is_none();
        let mut num_bones = 0;
        let ok = self.parser.array_begins_named("bones");
        self.check(ok)?;

        let mut i = 0;
        while !self.parser.try_array_ends() {
            let ok = self.parser.object_begins();
            self.check(ok)?;
            let name = self
                .parser
                .read_str("name")
                .ok_or_else(|| self.parser_error())?;
            // The counting pass sized the names
            if !counting && let Some(bone_name) = self.bone_names.get_mut(i) {
                *bone_name = name;
            }
            let parent = self
                .parser
                .read_str("parent")
                .ok_or_else(|| self.parser_error())?;
            let mut parent_index = INVALID_TRACK_INDEX;
            if !counting && !parent.is_empty() {
                parent_index = self.find_bone(parent);
                if parent_index == INVALID_TRACK_INDEX {
                    return Err(self.error(ClipReaderErrorKind::NoParentBoneWithThatName));
                }
            }
            let vertex_distance = self
                .parser
                .read_f32("vertex_distance")
                .ok_or_else(|| self.parser_error())?;

            // The bind transform is kept in double precision until it is cast to float
            let mut rotation = [0.0, 0.0, 0.0, 1.0];
            let mut translation = [0.0; 3];
            let mut scale = [1.0; 3];
            if self.is_binary_exact {
                let mut values = [b"".as_slice(); 4];
                if self
                    .parser
                    .try_read_str_array("bind_rotation", &mut values, b"")
                    && !counting
                {
                    rotation = values.map(hex_to_double);
                }
                let mut values = [b"".as_slice(); 3];
                if self
                    .parser
                    .try_read_str_array("bind_translation", &mut values, b"")
                    && !counting
                {
                    translation = values.map(hex_to_double);
                }
                if self
                    .parser
                    .try_read_str_array("bind_scale", &mut values, b"")
                    && !counting
                {
                    scale = values.map(hex_to_double);
                }
            } else {
                let mut values = [0.0; 4];
                if self
                    .parser
                    .try_read_f64_array("bind_rotation", &mut values, 0.0)
                    && !counting
                {
                    rotation = values;
                }
                let mut values = [0.0; 3];
                if self
                    .parser
                    .try_read_f64_array("bind_translation", &mut values, 0.0)
                    && !counting
                {
                    translation = values;
                }
                if self
                    .parser
                    .try_read_f64_array("bind_scale", &mut values, 0.0)
                    && !counting
                {
                    scale = values;
                }
            }

            if let Some(tracks) = tracks.as_deref_mut() {
                let mut desc = TrackDescTransform {
                    parent_index,
                    shell_distance: vertex_distance,
                    ..Default::default()
                };
                if self.has_settings {
                    desc.precision = self.error_threshold;
                }
                desc.default_value = Vqvf {
                    rotation: quat_normalize_deterministic(quat_from_f64(rotation)),
                    translation: vector3_from_f64(translation),
                    scale: vector3_from_f64(scale),
                };
                // An empty track for now, to hold the description
                let mut track = Track::new_vqvf(desc, Vec::new(), 30.0);
                track.set_name(lossy_string(name));
                *tracks.track_mut(i as u32) = track;
            }

            let ok = self.parser.object_ends();
            self.check(ok)?;
            num_bones += 1;
            i += 1;
        }
        Ok(num_bones)
    }

    fn find_bone(&self, name: &[u8]) -> u32 {
        self.bone_names
            .iter()
            .position(|bone| *bone == name)
            .map_or(INVALID_TRACK_INDEX, |i| i as u32)
    }

    fn read_optional_float(&mut self, key: &str, default_value: f32) -> f32 {
        if self.is_binary_exact {
            let (value, found) = self.parser.try_read_str(key, b"");
            if found {
                hex_to_float(value)
            } else {
                default_value
            }
        } else {
            self.parser.try_read_f32(key, default_value).0
        }
    }

    /// `count` values as floats: hexadecimal bits in binary exact files, doubles rounded otherwise.
    fn read_float_values(&mut self, count: usize) -> Option<[f32; 4]> {
        let mut result = [0.0; 4];
        if self.is_binary_exact {
            let mut values = [b"".as_slice(); 4];
            let values = values.get_mut(..count)?;
            if !self.parser.read_str_values(values) {
                return None;
            }
            for (r, v) in result.iter_mut().zip(values.iter()) {
                *r = hex_to_float(v);
            }
        } else {
            let mut values = [0.0; 4];
            let values = values.get_mut(..count)?;
            if !self.parser.read_f64_values(values) {
                return None;
            }
            for (r, v) in result.iter_mut().zip(values.iter()) {
                *r = *v as f32;
            }
        }
        Some(result)
    }

    /// A transform sample of a track list: `[ rotation ], [ translation ], [ scale ]`, where the
    /// scale has 3 values (vqvf), 1 value (vqsf) or is absent (vqf). Returns `None` on error.
    fn read_transform_sample(&mut self, num_scale_components: u32) -> Option<Vqvf> {
        let mut sample = Vqvf::identity();
        if !self.parser.array_begins() {
            return None;
        }
        let [x, y, z, w] = self.read_float_values(4)?;
        sample.rotation = Quatf::new(x, y, z, w);
        if !quat_is_finite(sample.rotation) || !self.parser.array_ends() {
            return None;
        }
        if !self.parser.read_comma() || !self.parser.array_begins() {
            return None;
        }
        let [x, y, z, _] = self.read_float_values(3)?;
        sample.translation = Vector4f::new(x, y, z, 0.0);
        if !vector_is_finite3(sample.translation) || !self.parser.array_ends() {
            return None;
        }
        if num_scale_components != 0 {
            if !self.parser.read_comma() || !self.parser.array_begins() {
                return None;
            }
            sample.scale = if num_scale_components == 1 {
                // A uniform scale, we use it in [xyz]
                let [uniform, ..] = self.read_float_values(1)?;
                Vector4f::new(uniform, uniform, uniform, 0.0)
            } else {
                let [x, y, z, _] = self.read_float_values(3)?;
                Vector4f::new(x, y, z, 0.0)
            };
            if !vector_is_finite3(sample.scale) || !self.parser.array_ends() {
                return None;
            }
        }
        Some(sample)
    }

    /// A transform sample in its own array: `[ [ rotation ], [ translation ], [ scale ] ]`.
    fn read_track_transform_sample(&mut self, num_scale_components: u32) -> Option<Vqvf> {
        if !self.parser.array_begins() {
            return None;
        }
        let sample = self.read_transform_sample(num_scale_components)?;
        self.parser.array_ends().then_some(sample)
    }

    /// A scalar sample: `[ values ]`, or `{ interpolator = "...", value = [ values ] }` for the
    /// extended interpolator. Returns `None` on error.
    fn read_scalar_sample(
        &mut self,
        extended: bool,
        num_components: usize,
    ) -> Option<([f32; 4], SampleInterpolator)> {
        if !extended {
            // sample array
            if !self.parser.array_begins() {
                return None;
            }
            let value = self.read_float_values(num_components)?;
            return self
                .parser
                .array_ends()
                .then_some((value, SampleInterpolator::Linear));
        }
        // sample object
        if !self.parser.object_begins() {
            return None;
        }
        let interpolator_name = self.parser.read_str("interpolator")?;
        let interpolator = SampleInterpolator::from_name(interpolator_name)?;
        if !self.parser.array_begins_named("value") {
            return None;
        }
        let value = self.read_float_values(num_components)?;
        // value array, then sample object
        if !self.parser.array_ends() || !self.parser.object_ends() {
            return None;
        }
        Some((value, interpolator))
    }

    /// Reads the samples of a track of the track list. Returns `None` on error.
    fn read_track_samples(
        &mut self,
        track_type: TrackType,
        interpolator: TrackInterpolator,
    ) -> Option<TrackSamples> {
        let num_samples = self.num_samples as usize;
        let extended = interpolator == TrackInterpolator::Extended;
        let num_components = track_type.num_scalar_components() as usize;

        macro_rules! read_scalar {
            ($linear:ident, $ex:ident, |$v:ident| $convert:expr) => {{
                if extended {
                    let mut samples = Vec::with_capacity(num_samples);
                    for _ in 0..num_samples {
                        let ($v, interpolator) = self.read_scalar_sample(true, num_components)?;
                        samples.push(ExtendedSample {
                            value: $convert,
                            interpolator,
                        });
                    }
                    TrackSamples::$ex(samples)
                } else {
                    let mut samples = Vec::with_capacity(num_samples);
                    for _ in 0..num_samples {
                        let ($v, _) = self.read_scalar_sample(false, num_components)?;
                        samples.push($convert);
                    }
                    TrackSamples::$linear(samples)
                }
            }};
        }

        let samples = match track_type {
            TrackType::Float1f => read_scalar!(Float1, Float1Ex, |v| v[0]),
            TrackType::Float2f => read_scalar!(Float2, Float2Ex, |v| [v[0], v[1]]),
            TrackType::Float3f => read_scalar!(Float3, Float3Ex, |v| [v[0], v[1], v[2]]),
            TrackType::Float4f => read_scalar!(Float4, Float4Ex, |v| v),
            TrackType::Vector4f => read_scalar!(Vector4, Vector4Ex, |v| Vector4f::new(
                v[0], v[1], v[2], v[3]
            )),
            TrackType::Vqvf => {
                let mut samples = Vec::with_capacity(num_samples);
                for _ in 0..num_samples {
                    samples.push(self.read_track_transform_sample(3)?);
                }
                TrackSamples::Vqv(samples)
            }
            TrackType::Vqf => {
                let mut samples = Vec::with_capacity(num_samples);
                for _ in 0..num_samples {
                    let s = self.read_track_transform_sample(0)?;
                    samples.push(Vqf {
                        rotation: s.rotation,
                        translation: s.translation,
                    });
                }
                TrackSamples::Vq(samples)
            }
            TrackType::Vqsf => {
                let mut samples = Vec::with_capacity(num_samples);
                for _ in 0..num_samples {
                    let s = self.read_track_transform_sample(1)?;
                    samples.push(Vqsf::new(s.rotation, s.translation, s.scale.x()));
                }
                TrackSamples::Vqs(samples)
            }
        };
        Some(samples)
    }

    /// Reads the `tracks` array of a track list. Without a list it only counts the tracks.
    fn process_track_list(&mut self, mut tracks: Option<&mut TrackArray>) -> ReadResult<u32> {
        let counting = tracks.is_none();
        let mut track_list_type = TrackType::Float1f;
        let mut track_list_interpolator = TrackInterpolator::Linear;
        let mut num_tracks = 0;

        let ok = self.parser.array_begins_named("tracks");
        self.check(ok)?;

        let mut i: u32 = 0;
        while !self.parser.try_array_ends() {
            let ok = self.parser.object_begins();
            self.check(ok)?;

            let name = self.parser.try_read_str("name", b"").0;
            let type_name = self
                .parser
                .read_str("type")
                .ok_or_else(|| self.parser_error())?;
            let interpolator_name = self.parser.try_read_str("interpolator", b"linear").0;

            let track_type = track_type_from_name(type_name).ok_or_else(|| ClipReaderError {
                kind: ClipReaderErrorKind::InvalidTrackType,
                ..self.parser_error()
            })?;
            let track_interpolator =
                TrackInterpolator::from_name(interpolator_name).ok_or_else(|| ClipReaderError {
                    kind: ClipReaderErrorKind::InvalidTrackInterpolator,
                    ..self.parser_error()
                })?;

            if num_tracks == 0 {
                // Found our first track, this is the type we'll use for every track
                track_list_type = track_type;
                track_list_interpolator = track_interpolator;
            } else if track_type != track_list_type {
                // Track type doesn't match the type of the first track
                return Err(ClipReaderError {
                    kind: ClipReaderErrorKind::InvalidTrackType,
                    ..self.parser_error()
                });
            } else if track_interpolator != track_list_interpolator {
                // Track interpolator doesn't match the interpolator of the first track
                return Err(ClipReaderError {
                    kind: ClipReaderErrorKind::InvalidTrackInterpolator,
                    ..self.parser_error()
                });
            }
            // Transform tracks interpolate linearly; C++ asserts this
            if track_type.is_transform() && track_interpolator != TrackInterpolator::Linear {
                return Err(ClipReaderError {
                    kind: ClipReaderErrorKind::InvalidTrackInterpolator,
                    ..self.parser_error()
                });
            }

            let mut scalar_desc = TrackDescScalar::default();
            let mut transform_desc = TrackDescTransform::default();
            let precision = self.read_optional_float("precision", -1.0);
            // Deprecated, no longer used
            self.read_optional_float("constant_threshold", -1.0);
            let output_index = self.parser.try_read_u32("output_index", i).0;
            transform_desc.parent_index = self
                .parser
                .try_read_u32("parent_index", INVALID_TRACK_INDEX)
                .0;
            transform_desc.shell_distance =
                self.read_optional_float("shell_distance", transform_desc.shell_distance);
            // Deprecated, no longer used
            self.read_optional_float("constant_rotation_threshold_angle", -1.0);
            self.read_optional_float("constant_translation_threshold", -1.0);
            self.read_optional_float("constant_scale_threshold", -1.0);

            scalar_desc.output_index = output_index;
            transform_desc.output_index = output_index;
            if track_type.is_transform() {
                if precision >= 0.0 {
                    transform_desc.precision = precision;
                }
            } else if precision >= 0.0 {
                scalar_desc.precision = precision;
            }

            transform_desc.default_value = self.read_track_bind_transform(track_type, counting);

            let ok = self.parser.array_begins_named("data");
            self.check(ok)?;
            let samples = self.read_track_samples(track_type, track_interpolator);
            let Some(samples) = samples else {
                return Err(self.parser_error());
            };
            // data array, then track object
            if !self.parser.array_ends() || !self.parser.object_ends() {
                return Err(self.parser_error());
            }

            if let Some(tracks) = tracks.as_deref_mut() {
                let mut track = if track_type.is_transform() {
                    Track::new_transform(transform_desc, samples, self.sample_rate)
                } else {
                    Track::new_scalar(scalar_desc, samples, self.sample_rate)
                };
                track.set_name(lossy_string(name));
                *tracks.track_mut(i) = track;
            }
            num_tracks += 1;
            i += 1;
        }
        Ok(num_tracks)
    }

    /// The bind transform of a track of a track list, which is its default value.
    fn read_track_bind_transform(&mut self, track_type: TrackType, counting: bool) -> Vqvf {
        let mut bind_transform = Vqvf::identity();
        // A VQS track has a uniform scale: its bind scale has one value
        let num_scale_values = if track_type == TrackType::Vqsf { 1 } else { 3 };
        if self.is_binary_exact {
            let mut rotation = [b"".as_slice(); 4];
            if self
                .parser
                .try_read_str_array("bind_rotation", &mut rotation, b"")
                && !counting
            {
                let [x, y, z, w] = rotation.map(hex_to_float);
                bind_transform.rotation = Quatf::new(x, y, z, w);
            }
            let mut translation = [b"".as_slice(); 3];
            if self
                .parser
                .try_read_str_array("bind_translation", &mut translation, b"")
                && !counting
            {
                let [x, y, z] = translation.map(hex_to_float);
                bind_transform.translation = Vector4f::new(x, y, z, 0.0);
            }
            let mut scale = [b"".as_slice(); 3];
            if let Some(scale) = scale.get_mut(..num_scale_values)
                && self.parser.try_read_str_array("bind_scale", scale, b"")
                && !counting
            {
                bind_transform.scale = match *scale {
                    [s] => Vector4f::splat(hex_to_float(s)),
                    [x, y, z] => {
                        Vector4f::new(hex_to_float(x), hex_to_float(y), hex_to_float(z), 0.0)
                    }
                    _ => bind_transform.scale,
                };
            }
        } else {
            let mut rotation = [0.0; 4];
            if self
                .parser
                .try_read_f64_array("bind_rotation", &mut rotation, 0.0)
                && !counting
            {
                bind_transform.rotation = quat_normalize_deterministic(quat_from_f64(rotation));
            }
            let mut translation = [0.0; 3];
            if self
                .parser
                .try_read_f64_array("bind_translation", &mut translation, 0.0)
                && !counting
            {
                bind_transform.translation = vector3_from_f64(translation);
            }
            let mut scale = [0.0; 3];
            if let Some(scale) = scale.get_mut(..num_scale_values)
                && self.parser.try_read_f64_array("bind_scale", scale, 0.0)
                && !counting
            {
                bind_transform.scale = match *scale {
                    [s] => Vector4f::splat(s as f32),
                    [x, y, z] => vector3_from_f64([x, y, z]),
                    _ => bind_transform.scale,
                };
            }
        }
        // A VQ track has no scale, ACL ignores the scale of its default value
        if track_type == TrackType::Vqf {
            bind_transform.scale = Vector4f::splat(1.0);
        }
        bind_transform
    }

    fn create_track_list(&mut self) -> ReadResult<TrackArray> {
        let before_tracks = self.parser.save_state();
        let num_tracks = self.process_track_list(None)?;
        self.parser.restore_state(before_tracks);

        let mut track_list = TrackArray::new(num_tracks);
        track_list.set_name(lossy_string(self.clip_name));
        self.process_track_list(Some(&mut track_list))?;
        Ok(track_list)
    }

    /// Reads the `base_tracks` and `tracks` arrays of a raw clip.
    fn read_tracks(
        &mut self,
        track_list: &mut TrackArray,
        additive_base_track_list: &mut TrackArray,
    ) -> ReadResult<()> {
        let num_transforms = track_list.num_tracks();
        if self.parser.try_array_begins("base_tracks") {
            // Copy our metadata from the actual clip: the base uses its descriptions
            *additive_base_track_list = TrackArray::new(num_transforms);
            additive_base_track_list.set_name("additive base");
            for (base, track) in additive_base_track_list
                .tracks_mut()
                .iter_mut()
                .zip(track_list.tracks())
            {
                *base = Track::new_vqvf(
                    track.transform_desc().copied().unwrap_or_default(),
                    Vec::new(),
                    30.0,
                );
            }
            while !self.parser.try_array_ends() {
                let num_samples = self.additive_base_num_samples;
                let sample_rate = self.additive_base_sample_rate;
                self.read_bone_track(additive_base_track_list, num_samples, sample_rate)?;
            }
        }

        let ok = self.parser.array_begins_named("tracks");
        self.check(ok)?;
        while !self.parser.try_array_ends() {
            let (num_samples, sample_rate) = (self.num_samples, self.sample_rate);
            self.read_bone_track(track_list, num_samples, sample_rate)?;
        }
        Ok(())
    }

    /// Reads the samples of one bone: `{ name = "...", rotations = [...], translations = [...], scales = [...] }`.
    /// A missing array leaves the identity in its part of the samples.
    fn read_bone_track(
        &mut self,
        tracks: &mut TrackArray,
        num_samples: u32,
        sample_rate: f32,
    ) -> ReadResult<()> {
        let ok = self.parser.object_begins();
        self.check(ok)?;
        let name = self
            .parser
            .read_str("name")
            .ok_or_else(|| self.parser_error())?;
        let bone_index = self.find_bone(name);
        if bone_index == INVALID_TRACK_INDEX {
            return Err(self.error(ClipReaderErrorKind::NoBoneWithThatName));
        }

        // Copy our description
        let mut desc = tracks
            .track(bone_index)
            .transform_desc()
            .copied()
            .unwrap_or_default();
        desc.output_index = bone_index;
        let mut samples = vec![Vqvf::identity(); num_samples as usize];

        if self.parser.try_array_begins("rotations")
            && (!self.read_track_rotations(&mut samples) || !self.parser.array_ends())
        {
            return Err(self.parser_error());
        }
        if self.parser.try_array_begins("translations")
            && (!self.read_track_vectors(&mut samples, |s, v| s.translation = v)
                || !self.parser.array_ends())
        {
            return Err(self.parser_error());
        }
        if self.parser.try_array_begins("scales")
            && (!self.read_track_vectors(&mut samples, |s, v| s.scale = v)
                || !self.parser.array_ends())
        {
            return Err(self.parser_error());
        }

        let mut track = Track::new_vqvf(desc, samples, sample_rate);
        track.set_name(lossy_string(name));
        *tracks.track_mut(bone_index) = track;

        let ok = self.parser.object_ends();
        self.check(ok)
    }

    /// Rotations are read in double precision, cast to float and normalized.
    fn read_track_rotations(&mut self, samples: &mut [Vqvf]) -> bool {
        for sample in samples {
            if !self.parser.array_begins() {
                return false;
            }
            let rotation = if self.is_binary_exact {
                let mut values = [b"".as_slice(); 4];
                if !self.parser.read_str_values(&mut values) {
                    return false;
                }
                values.map(hex_to_double)
            } else {
                let mut values = [0.0; 4];
                if !self.parser.read_f64_values(&mut values) {
                    return false;
                }
                values
            };
            if !self.parser.array_ends() {
                return false;
            }
            sample.rotation = quat_normalize_deterministic(quat_from_f64(rotation));
        }
        true
    }

    /// Translations or scales, read in double precision and cast to float.
    fn read_track_vectors(
        &mut self,
        samples: &mut [Vqvf],
        mut store: impl FnMut(&mut Vqvf, Vector4f),
    ) -> bool {
        for sample in samples {
            if !self.parser.array_begins() {
                return false;
            }
            let value = if self.is_binary_exact {
                let mut values = [b"".as_slice(); 3];
                if !self.parser.read_str_values(&mut values) {
                    return false;
                }
                values.map(hex_to_double)
            } else {
                let mut values = [0.0; 3];
                if !self.parser.read_f64_values(&mut values) {
                    return false;
                }
                values
            };
            if !self.parser.array_ends() {
                return false;
            }
            store(sample, vector3_from_f64(value));
        }
        true
    }

    fn nothing_follows(&mut self) -> ReadResult<()> {
        let ok = self.parser.remainder_is_comments_and_whitespace();
        self.check(ok)
    }
}

/// `static_cast<uint32_t>(double)`: truncates; out of range values saturate here instead of being
/// undefined, and the integer check that follows rejects them.
const fn f64_to_u32(value: f64) -> u32 {
    value as u32
}

fn hex_to_double(value: &[u8]) -> f64 {
    f64::from_bits(parse_hex_prefix(value))
}

/// `strtoul` then a cast to 32 bits, as in C++ on Windows where `unsigned long` is 32 bits.
fn hex_to_float(value: &[u8]) -> f32 {
    let bits = parse_hex_prefix(value);
    let bits = u32::try_from(bits).unwrap_or(u32::MAX);
    f32::from_bits(bits)
}

fn lossy_string(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Reads a raw clip from SJSON text.
///
/// # Errors
/// Where and why the text is not a valid raw clip.
pub fn read_raw_clip(input: &[u8]) -> Result<RawClip, ClipReaderError> {
    ClipReader::new(input).read_raw_clip()
}

/// Reads a raw track list from SJSON text.
///
/// # Errors
/// Where and why the text is not a valid raw track list.
pub fn read_raw_track_list(input: &[u8]) -> Result<RawTrackList, ClipReaderError> {
    ClipReader::new(input).read_raw_track_list()
}

#[cfg(test)]
mod tests {
    use super::*;
    use acl_core::types::RotationFormat;

    const CLIP: &str = r#"
version = 5
clip =
{
    name = "test"
    num_samples = 2
    sample_rate = 30
    is_binary_exact = false
}
settings =
{
    level = "high"
    rotation_format = "quatf_drop_largest_variable"
    error_threshold = 0.05
}
bones =
[
    {
        name = "root"
        parent = ""
        vertex_distance = 3
        bind_rotation = [ 0, 0, 0, 2 ]
    }
    {
        name = "child"
        parent = "root"
        vertex_distance = 2.5
    }
]
tracks =
[
    {
        name = "child"
        translations = [ [ 1, 2, 3 ] [ 4, 5, 6 ] ]
    }
]
"#;

    #[test]
    fn reads_a_raw_clip() {
        let mut reader = ClipReader::new(CLIP.as_bytes());
        assert_eq!(reader.file_type(), SjsonFileType::RawClip, "file type");
        let clip = reader.read_raw_clip().expect("valid clip");
        let settings = clip.settings.expect("settings");
        assert_eq!(settings.level, CompressionLevel::High, "level");
        assert_eq!(
            settings.rotation_format,
            RotationFormat::QuatfDropLargestVariable,
            "rotation format"
        );
        let tracks = &clip.track_list;
        assert_eq!(tracks.num_tracks(), 2, "num tracks");
        assert_eq!(tracks.name(), "test", "name");
        let root = tracks.track(0).transform_desc().expect("transform");
        assert_eq!(
            root.default_value.rotation.to_array(),
            [0.0, 0.0, 0.0, 1.0],
            "normalized bind rotation"
        );
        assert_eq!(root.precision, 0.05, "precision from the settings");
        // The root has no track: it has no samples
        assert_eq!(tracks.track(0).num_samples(), 0, "root samples");
        let child = tracks.track(1);
        assert_eq!(
            child.transform_desc().map(|d| d.parent_index),
            Some(0),
            "parent"
        );
        let samples = child.vqvf_samples().expect("vqvf");
        assert_eq!(
            samples[1].translation.to_array(),
            [4.0, 5.0, 6.0, 0.0],
            "translation"
        );
        assert_eq!(
            samples[1].scale.to_array(),
            [1.0, 1.0, 1.0, 1.0],
            "default scale"
        );
    }

    #[test]
    fn reads_a_raw_track_list() {
        let input = r#"
version = 5
track_list = { num_samples = 2 sample_rate = 30 }
tracks =
[
    { name = "a" type = "float2f" precision = 0.001 data = [ [ 1, 2 ] [ 3, 4 ] ] }
    { type = "float2f" output_index = 0 data = [ [ 5, 6 ] [ 7, 8 ] ] }
]
"#;
        let list = read_raw_track_list(input.as_bytes())
            .expect("valid track list")
            .track_list;
        assert_eq!(list.num_tracks(), 2, "num tracks");
        assert_eq!(
            list.track(0).scalar_desc().map(|d| d.precision),
            Some(0.001),
            "precision"
        );
        assert_eq!(list.track(1).output_index(), 0, "output index");
        match list.track(1).samples() {
            TrackSamples::Float2(v) => assert_eq!(v[1], [7.0, 8.0], "sample"),
            other => panic!("unexpected samples {other:?}"),
        }
    }

    #[test]
    fn reports_unknown_bones() {
        let input = CLIP.replace(
            "name = \"child\"\n        translations",
            "name = \"nobody\"\n        translations",
        );
        let error = read_raw_clip(input.as_bytes()).expect_err("unknown bone");
        assert_eq!(error.kind, ClipReaderErrorKind::NoBoneWithThatName, "kind");
    }
}
