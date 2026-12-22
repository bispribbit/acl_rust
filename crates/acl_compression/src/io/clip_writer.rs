// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Writer of raw track lists in the SJSON format (`acl/io/clip_writer.h`).
//!
//! The Animation Compression Library is MIT licensed:
//! Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors.
//!
//! The files are binary exact: each float is the hexadecimal value of its bits, and the reader
//! reads back the same values. The text is byte for byte the text of the C++ writer, `\r\n` line
//! terminators included (see [`LINE_TERMINATOR`](super::sjson_writer::LINE_TERMINATOR)).
//!
//! As in C++ v2.2.0, the writer has no additive base: the C++ code for it is disabled.

use alloc::string::String;
use core::fmt;

use super::sjson_writer::{ArrayWriter, ObjectWriter};
use crate::settings::CompressionSettings;
use crate::track::{
    ExtendedSample, Track, TrackDesc, TrackDescScalar, TrackDescTransform, TrackSamples,
};
use crate::track_array::TrackArray;
use acl_core::math::transform::{Vqf, Vqsf, Vqvf};
use acl_core::math::{Quatf, Vector4f};
use acl_core::types::TrackType;

/// The version of the files that the writer writes.
const FILE_VERSION: i64 = 6;

/// `acl_impl::format_hex_float`: the bits of a float in uppercase hexadecimal, without leading
/// zeros (`%X`).
struct HexFloat(f32);

impl fmt::Display for HexFloat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:X}", self.0.to_bits())
    }
}

/// `get_track_type_name`.
const fn track_type_name(track_type: TrackType) -> &'static str {
    match track_type {
        TrackType::Float1f => "float1f",
        TrackType::Float2f => "float2f",
        TrackType::Float3f => "float3f",
        TrackType::Float4f => "float4f",
        TrackType::Vector4f => "vector4f",
        TrackType::Vqvf => "vqvf",
        TrackType::Vqf => "vqf",
        TrackType::Vqsf => "vqsf",
    }
}

fn push_hex_floats(writer: &mut ArrayWriter<'_>, values: &[f32]) -> fmt::Result {
    for &value in values {
        writer.push_str(HexFloat(value))?;
    }
    Ok(())
}

fn push_quat(writer: &mut ArrayWriter<'_>, rotation: Quatf) -> fmt::Result {
    writer.push_array(|w| push_hex_floats(w, &rotation.to_array()))
}

fn push_vector3(writer: &mut ArrayWriter<'_>, value: Vector4f) -> fmt::Result {
    let [x, y, z, _] = value.to_array();
    writer.push_array(|w| push_hex_floats(w, &[x, y, z]))
}

/// `acl_impl::write_sjson_settings`.
fn write_sjson_settings(
    settings: &CompressionSettings,
    writer: &mut ObjectWriter<'_>,
) -> fmt::Result {
    writer.insert_object("settings", |w| {
        w.insert_str("level", settings.level.name())?;
        w.insert_str("rotation_format", settings.rotation_format.name())?;
        w.insert_str("translation_format", settings.translation_format.name())?;
        w.insert_str("scale_format", settings.scale_format.name())?;
        w.insert_str("scalar_format", settings.scalar_format.name())
    })?;
    writer.insert_newline()
}

/// `acl_impl::write_sjson_header`.
fn write_sjson_header(track_list: &TrackArray, writer: &mut ObjectWriter<'_>) -> fmt::Result {
    writer.insert_i64("version", FILE_VERSION)?;
    writer.insert_newline()?;

    writer.insert_object("track_list", |w| {
        w.insert_str("name", track_list.name())?;
        w.insert_u64("num_samples", u64::from(track_list.num_samples_per_track()))?;
        w.insert_f64("sample_rate", f64::from(track_list.sample_rate()))?;
        w.insert_bool("is_binary_exact", true)?;

        // Transform tracks only, in the order that the reader reads them
        if !track_list.is_empty() && track_list.track_type().is_transform() {
            w.insert_str("transform_space", track_list.transform_space().name())?;
            w.insert_str("playback_scale", HexFloat(track_list.playback_scale()))?;
        }
        Ok(())
    })?;
    writer.insert_newline()
}

/// `acl_impl::write_sjson_track_desc` of a scalar track.
fn write_sjson_scalar_desc(desc: TrackDescScalar, writer: &mut ObjectWriter<'_>) -> fmt::Result {
    writer.insert_str("precision", HexFloat(desc.precision))?;
    writer.insert_u64("output_index", u64::from(desc.output_index))
}

/// `acl_impl::write_sjson_track_desc` of a transform track.
fn write_sjson_transform_desc(
    desc: &TrackDescTransform,
    track_type: TrackType,
    writer: &mut ObjectWriter<'_>,
) -> fmt::Result {
    writer.insert_str("precision", HexFloat(desc.precision))?;
    writer.insert_u64("output_index", u64::from(desc.output_index))?;
    writer.insert_u64("parent_index", u64::from(desc.parent_index))?;
    writer.insert_str("shell_distance", HexFloat(desc.shell_distance))?;
    let default_value = &desc.default_value;
    writer.insert_array("bind_rotation", |w| {
        push_hex_floats(w, &default_value.rotation.to_array())
    })?;
    let [tx, ty, tz, _] = default_value.translation.to_array();
    writer.insert_array("bind_translation", |w| push_hex_floats(w, &[tx, ty, tz]))?;

    let [sx, sy, sz, _] = default_value.scale.to_array();
    match track_type {
        // A VQ track has no scale
        TrackType::Vqf => Ok(()),
        // A VQS track has a uniform scale, we write the X component
        TrackType::Vqsf => writer.insert_array("bind_scale", |w| push_hex_floats(w, &[sx])),
        _ => writer.insert_array("bind_scale", |w| push_hex_floats(w, &[sx, sy, sz])),
    }
}

/// The value of a sample (`acl_impl::write_sjson_scalar_track_sample_value`).
trait SampleValue {
    fn write_value(&self, writer: &mut ArrayWriter<'_>) -> fmt::Result;
}

impl SampleValue for f32 {
    fn write_value(&self, writer: &mut ArrayWriter<'_>) -> fmt::Result {
        writer.push_str(HexFloat(*self))
    }
}

impl<const N: usize> SampleValue for [f32; N] {
    fn write_value(&self, writer: &mut ArrayWriter<'_>) -> fmt::Result {
        push_hex_floats(writer, self)
    }
}

impl SampleValue for Vector4f {
    fn write_value(&self, writer: &mut ArrayWriter<'_>) -> fmt::Result {
        push_hex_floats(writer, &self.to_array())
    }
}

impl SampleValue for Vqvf {
    fn write_value(&self, writer: &mut ArrayWriter<'_>) -> fmt::Result {
        push_quat(writer, self.rotation)?;
        push_vector3(writer, self.translation)?;
        push_vector3(writer, self.scale)
    }
}

impl SampleValue for Vqf {
    fn write_value(&self, writer: &mut ArrayWriter<'_>) -> fmt::Result {
        push_quat(writer, self.rotation)?;
        push_vector3(writer, self.translation)
    }
}

impl SampleValue for Vqsf {
    fn write_value(&self, writer: &mut ArrayWriter<'_>) -> fmt::Result {
        push_quat(writer, self.rotation)?;
        push_vector3(writer, self.translation_scale)?;
        // A VQS sample has a uniform scale in [w]
        writer.push_array(|w| w.push_str(HexFloat(self.translation_scale.w())))
    }
}

/// A sample of the data array (`acl_impl::write_sjson_scalar_track_sample`).
trait Sample {
    fn write_sample(&self, data_writer: &mut ArrayWriter<'_>) -> fmt::Result;
}

/// A sample of a linear track: an array of its values.
impl<T: SampleValue> Sample for T {
    fn write_sample(&self, data_writer: &mut ArrayWriter<'_>) -> fmt::Result {
        data_writer.push_array(|w| self.write_value(w))
    }
}

/// A sample of an extended track: an object with the interpolator and the value.
impl<T: SampleValue> Sample for ExtendedSample<T> {
    fn write_sample(&self, data_writer: &mut ArrayWriter<'_>) -> fmt::Result {
        data_writer.push_object(|w| {
            w.insert_str("interpolator", self.interpolator.name())?;
            w.insert_array("value", |w| self.value.write_value(w))
        })
    }
}

/// The data array of a track (`acl_impl::write_sjson_scalar_track`, without the description).
fn write_sjson_samples<S: Sample>(samples: &[S], writer: &mut ObjectWriter<'_>) -> fmt::Result {
    writer.insert_array("data", |data_writer| {
        if !samples.is_empty() {
            data_writer.push_newline()?;
        }
        for sample in samples {
            sample.write_sample(data_writer)?;
            data_writer.push_newline()?;
        }
        Ok(())
    })
}

/// One track of the `tracks` array.
fn write_sjson_track(track: &Track, writer: &mut ObjectWriter<'_>) -> fmt::Result {
    writer.insert_str("name", track.name())?;
    writer.insert_str("type", track_type_name(track.track_type()))?;
    writer.insert_str("interpolator", track.interpolator().name())?;

    match track.desc() {
        TrackDesc::Scalar(desc) => write_sjson_scalar_desc(*desc, writer)?,
        TrackDesc::Transform(desc) => write_sjson_transform_desc(desc, track.track_type(), writer)?,
    }

    match track.samples() {
        TrackSamples::Float1(v) => write_sjson_samples(v, writer),
        TrackSamples::Float2(v) => write_sjson_samples(v, writer),
        TrackSamples::Float3(v) => write_sjson_samples(v, writer),
        TrackSamples::Float4(v) => write_sjson_samples(v, writer),
        TrackSamples::Vector4(v) => write_sjson_samples(v, writer),
        TrackSamples::Vqv(v) => write_sjson_samples(v, writer),
        TrackSamples::Vq(v) => write_sjson_samples(v, writer),
        TrackSamples::Vqs(v) => write_sjson_samples(v, writer),
        TrackSamples::Float1Ex(v) => write_sjson_samples(v, writer),
        TrackSamples::Float2Ex(v) => write_sjson_samples(v, writer),
        TrackSamples::Float3Ex(v) => write_sjson_samples(v, writer),
        TrackSamples::Float4Ex(v) => write_sjson_samples(v, writer),
        TrackSamples::Vector4Ex(v) => write_sjson_samples(v, writer),
    }
}

/// `acl_impl::write_sjson_tracks`.
fn write_sjson_tracks(track_list: &TrackArray, writer: &mut ObjectWriter<'_>) -> fmt::Result {
    writer.insert_array("tracks", |tracks_writer| {
        if !track_list.is_empty() {
            tracks_writer.push_newline()?;
        }
        for track in track_list.tracks() {
            tracks_writer.push_object(|w| write_sjson_track(track, w))?;
        }
        Ok(())
    })?;
    writer.insert_newline()
}

/// Writes a track list, and its settings when given, as the text of an SJSON ACL track list file
/// (the body of `acl_impl::write_track_list`).
///
/// # Errors
/// The errors of the output.
pub fn write_track_list_to(
    out: &mut dyn fmt::Write,
    track_list: &TrackArray,
    settings: Option<&CompressionSettings>,
) -> fmt::Result {
    let mut writer = ObjectWriter::new(out);
    write_sjson_header(track_list, &mut writer)?;
    if let Some(settings) = settings {
        write_sjson_settings(settings, &mut writer)?;
    }
    write_sjson_tracks(track_list, &mut writer)
}

/// The text of an SJSON ACL track list file with a track list, and its settings when given.
pub fn write_track_list_to_string(
    track_list: &TrackArray,
    settings: Option<&CompressionSettings>,
) -> String {
    let mut out = String::new();
    write_track_list_to(&mut out, track_list, settings).expect("writing to a string never fails");
    out
}

/// The reasons writing a track list file can fail (the `error_result` of `write_track_list`).
#[derive(Debug)]
pub enum ClipWriterError {
    /// The file name does not end with `.acl.sjson`.
    InvalidFilename,
    /// The file cannot be written.
    Io(std::io::Error),
}

impl fmt::Display for ClipWriterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFilename => f.write_str(
                "'acl_filename' file must be an ACL SJSON file of the form: *.acl.sjson",
            ),
            Self::Io(error) => write!(f, "Failed to open ACL file for writing: {error}"),
        }
    }
}

impl core::error::Error for ClipWriterError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::InvalidFilename => None,
            Self::Io(error) => Some(error),
        }
    }
}

/// `acl_impl::write_track_list`: the file is written in binary, thus its lines end with `\r\n` on
/// every platform. C++ opens the file in text mode: on Windows, its lines end with `\r\r\n`.
fn write_track_list_file(
    track_list: &TrackArray,
    settings: Option<&CompressionSettings>,
    acl_filename: &std::path::Path,
) -> Result<(), ClipWriterError> {
    if !acl_filename
        .as_os_str()
        .as_encoded_bytes()
        .ends_with(b".acl.sjson")
    {
        return Err(ClipWriterError::InvalidFilename);
    }
    let text = write_track_list_to_string(track_list, settings);
    std::fs::write(acl_filename, text).map_err(ClipWriterError::Io)
}

/// Writes out an SJSON ACL track list file (`write_track_list(track_list, acl_filename)`).
///
/// # Errors
/// The file name does not end with `.acl.sjson`, or the file cannot be written.
pub fn write_track_list(
    track_list: &TrackArray,
    acl_filename: impl AsRef<std::path::Path>,
) -> Result<(), ClipWriterError> {
    write_track_list_file(track_list, None, acl_filename.as_ref())
}

/// Writes out an SJSON ACL track list file with compression settings
/// (`write_track_list(track_list, settings, acl_filename)`).
///
/// # Errors
/// The file name does not end with `.acl.sjson`, or the file cannot be written.
pub fn write_track_list_with_settings(
    track_list: &TrackArray,
    settings: &CompressionSettings,
    acl_filename: impl AsRef<std::path::Path>,
) -> Result<(), ClipWriterError> {
    write_track_list_file(track_list, Some(settings), acl_filename.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::TrackDescScalar;
    use alloc::vec;

    #[test]
    fn writes_the_cpp_text() {
        let desc = TrackDescScalar {
            output_index: 0,
            precision: 0.001,
        };
        let mut track = Track::new_scalar(desc, TrackSamples::Float2(vec![[1.0, 2.0]]), 30.0);
        track.set_name("a");
        let mut list = TrackArray::from_tracks(vec![track]);
        list.set_name("list");
        let text = write_track_list_to_string(&list, Some(&CompressionSettings::default()));
        assert_eq!(
            text,
            "version = 6\r\n\r\n\
             track_list = {\r\n\tname = \"list\"\r\n\tnum_samples = 1\r\n\tsample_rate = 30\r\n\
             \tis_binary_exact = true\r\n}\r\n\r\n\
             settings = {\r\n\tlevel = \"low\"\r\n\trotation_format = \"quatf_full\"\r\n\
             \ttranslation_format = \"vector3f_full\"\r\n\tscale_format = \"vector3f_full\"\r\n\
             \tscalar_format = \"scalarf_full\"\r\n}\r\n\r\n\
             tracks = [ \r\n\r\n\t{\r\n\t\tname = \"a\"\r\n\t\ttype = \"float2f\"\r\n\
             \t\tinterpolator = \"linear\"\r\n\t\tprecision = \"3A83126F\"\r\n\
             \t\toutput_index = 0\r\n\t\tdata = [ \r\n\t\t\t[ \"3F800000\", \"40000000\" ]\r\n\
             \t\t]\r\n\t}\r\n]\r\n\r\n",
            "text"
        );
    }
}
