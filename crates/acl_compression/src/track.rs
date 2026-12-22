// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Raw tracks to compress (`acl/compression/track.h`, `acl/core/track_desc.h`).
//!
//! A track owns its samples. The C++ `track_typed<type, interpolator>` classes are the variants of
//! [`TrackSamples`].

use acl_core::math::transform::{Vqf, Vqsf, Vqvf, quat_is_normalized};
use acl_core::math::{Quatf, Vector4f};
use acl_core::types::{INVALID_TRACK_INDEX, TrackType};
use alloc::{string::String, vec, vec::Vec};

/// How the samples of a track are interpolated (`track_interpolator_t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TrackInterpolator {
    /// One value per sample, linear interpolation.
    #[default]
    Linear = 0,
    /// Each sample has its own interpolator.
    Extended = 1,
}

impl TrackInterpolator {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Extended => "extended",
        }
    }

    /// `get_track_interpolator`: the name only has to start with a known name, as in C++.
    pub fn from_name(name: &[u8]) -> Option<Self> {
        if name.starts_with(b"linear") {
            Some(Self::Linear)
        } else if name.starts_with(b"extended") {
            Some(Self::Extended)
        } else {
            None
        }
    }
}

/// The interpolator of one sample of an extended track (`sample_interpolator_t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum SampleInterpolator {
    /// Between samples X and X+1, the value is the value of X.
    Constant = 0,
    #[default]
    Linear = 1,
}

impl SampleInterpolator {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::Linear => "linear",
        }
    }

    /// `get_sample_interpolator`: the name only has to start with a known name, as in C++.
    pub fn from_name(name: &[u8]) -> Option<Self> {
        if name.starts_with(b"constant") {
            Some(Self::Constant)
        } else if name.starts_with(b"linear") {
            Some(Self::Linear)
        } else {
            None
        }
    }
}

/// A sample of an extended track: a value and its interpolator (`track_extended_sample_t`).
#[derive(Clone, Copy, Debug, Default)]
pub struct ExtendedSample<T> {
    pub value: T,
    pub interpolator: SampleInterpolator,
}

/// `get_track_type`: the name only has to start with a known name. Double precision names exist
/// in C++ but no track has those types: they are refused here.
pub fn track_type_from_name(name: &[u8]) -> Option<TrackType> {
    const NAMES: [&[u8]; 16] = [
        b"float1f",
        b"float2f",
        b"float3f",
        b"float4f",
        b"vector4f",
        b"float1d",
        b"float2d",
        b"float3d",
        b"float4d",
        b"vector4d",
        b"quatf",
        b"quatd",
        b"vqvf",
        b"vqvd",
        b"vqf",
        b"vqsf",
    ];
    for (index, type_name) in NAMES.iter().enumerate() {
        if name.starts_with(type_name) {
            return TrackType::from_u8(index as u8);
        }
    }
    // Legacy name of vqvf
    name.starts_with(b"qvvf").then_some(TrackType::Vqvf)
}

/// Settings of a scalar track (`track_desc_scalarf`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackDescScalar {
    /// Where the track goes in the compressed data; `INVALID_TRACK_INDEX` strips it.
    pub output_index: u32,
    /// The per component precision to reach.
    pub precision: f32,
}

impl Default for TrackDescScalar {
    fn default() -> Self {
        Self {
            output_index: INVALID_TRACK_INDEX,
            precision: 0.00001,
        }
    }
}

impl TrackDescScalar {
    /// Checks the precision.
    ///
    /// # Errors
    /// The reason the description is not valid.
    pub fn is_valid(self) -> Result<(), &'static str> {
        if self.precision < 0.0 || !self.precision.is_finite() {
            return Err("Invalid precision");
        }
        Ok(())
    }
}

/// Settings of a transform track (`track_desc_transformf`).
#[derive(Clone, Copy, Debug)]
pub struct TrackDescTransform {
    /// The value of default sub-tracks, which the compressed data does not store.
    pub default_value: Vqvf,
    /// Where the track goes in the compressed data; `INVALID_TRACK_INDEX` strips it.
    pub output_index: u32,
    /// The parent transform track, or `INVALID_TRACK_INDEX`.
    pub parent_index: u32,
    /// The shell precision to reach.
    pub precision: f32,
    /// The distance of the shell around the transform where the error is measured.
    pub shell_distance: f32,
}

impl Default for TrackDescTransform {
    fn default() -> Self {
        Self {
            default_value: Vqvf::identity(),
            output_index: INVALID_TRACK_INDEX,
            parent_index: INVALID_TRACK_INDEX,
            precision: 0.01,
            shell_distance: 3.0,
        }
    }
}

impl TrackDescTransform {
    /// Checks the precision, shell distance and default value.
    ///
    /// # Errors
    /// The reason the description is not valid.
    pub fn is_valid(&self) -> Result<(), &'static str> {
        if self.precision < 0.0 || !self.precision.is_finite() {
            return Err("Invalid precision");
        }
        if self.shell_distance < 0.0 || !self.shell_distance.is_finite() {
            return Err("Invalid shell_distance");
        }
        if !self.default_value.is_finite() {
            return Err("Invalid default_value must be finite");
        }
        if !quat_is_normalized(self.default_value.rotation, 0.00001) {
            return Err("Description default_value rotation is not normalized");
        }
        Ok(())
    }
}

/// The description of a track: scalar or transform (`track::m_desc`).
#[derive(Clone, Copy, Debug)]
pub enum TrackDesc {
    Scalar(TrackDescScalar),
    Transform(TrackDescTransform),
}

impl Default for TrackDesc {
    fn default() -> Self {
        Self::Transform(TrackDescTransform::default())
    }
}

/// The samples of a track. Each variant is one C++ `track_typed` type.
#[derive(Clone, Debug)]
pub enum TrackSamples {
    Float1(Vec<f32>),
    Float2(Vec<[f32; 2]>),
    Float3(Vec<[f32; 3]>),
    Float4(Vec<[f32; 4]>),
    Vector4(Vec<Vector4f>),
    Vqv(Vec<Vqvf>),
    Vq(Vec<Vqf>),
    Vqs(Vec<Vqsf>),
    Float1Ex(Vec<ExtendedSample<f32>>),
    Float2Ex(Vec<ExtendedSample<[f32; 2]>>),
    Float3Ex(Vec<ExtendedSample<[f32; 3]>>),
    Float4Ex(Vec<ExtendedSample<[f32; 4]>>),
    Vector4Ex(Vec<ExtendedSample<Vector4f>>),
}

impl Default for TrackSamples {
    fn default() -> Self {
        Self::Float1(Vec::new())
    }
}

impl TrackSamples {
    pub const fn len(&self) -> usize {
        match self {
            Self::Float1(v) => v.len(),
            Self::Float2(v) => v.len(),
            Self::Float3(v) => v.len(),
            Self::Float4(v) => v.len(),
            Self::Vector4(v) => v.len(),
            Self::Vqv(v) => v.len(),
            Self::Vq(v) => v.len(),
            Self::Vqs(v) => v.len(),
            Self::Float1Ex(v) => v.len(),
            Self::Float2Ex(v) => v.len(),
            Self::Float3Ex(v) => v.len(),
            Self::Float4Ex(v) => v.len(),
            Self::Vector4Ex(v) => v.len(),
        }
    }

    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub const fn track_type(&self) -> TrackType {
        match self {
            Self::Float1(_) | Self::Float1Ex(_) => TrackType::Float1f,
            Self::Float2(_) | Self::Float2Ex(_) => TrackType::Float2f,
            Self::Float3(_) | Self::Float3Ex(_) => TrackType::Float3f,
            Self::Float4(_) | Self::Float4Ex(_) => TrackType::Float4f,
            Self::Vector4(_) | Self::Vector4Ex(_) => TrackType::Vector4f,
            Self::Vqv(_) => TrackType::Vqvf,
            Self::Vq(_) => TrackType::Vqf,
            Self::Vqs(_) => TrackType::Vqsf,
        }
    }

    pub const fn interpolator(&self) -> TrackInterpolator {
        match self {
            Self::Float1Ex(_)
            | Self::Float2Ex(_)
            | Self::Float3Ex(_)
            | Self::Float4Ex(_)
            | Self::Vector4Ex(_) => TrackInterpolator::Extended,
            _ => TrackInterpolator::Linear,
        }
    }

    /// The size in bytes of a sample in C++ (`sizeof(sample_type)`).
    pub const fn sample_size(&self) -> u32 {
        match self {
            // An extended sample is the value then the interpolator, padded to the alignment of the value
            Self::Float1(_) => 4,
            Self::Float2(_) | Self::Float1Ex(_) => 8,
            Self::Float3(_) | Self::Float2Ex(_) => 12,
            Self::Float4(_) | Self::Vector4(_) | Self::Float3Ex(_) => 16,
            Self::Float4Ex(_) => 20,
            Self::Vq(_) | Self::Vqs(_) | Self::Vector4Ex(_) => 32,
            Self::Vqv(_) => 48,
        }
    }
}

/// A raw track: samples at a fixed sample rate, a description and an optional name (`acl::track`).
#[derive(Clone, Debug, Default)]
pub struct Track {
    samples: TrackSamples,
    sample_rate: f32,
    desc: TrackDesc,
    name: String,
}

impl Track {
    /// `make_owner`/`make_copy` of a scalar track.
    pub const fn new_scalar(
        desc: TrackDescScalar,
        samples: TrackSamples,
        sample_rate: f32,
    ) -> Self {
        Self {
            samples,
            sample_rate,
            desc: TrackDesc::Scalar(desc),
            name: String::new(),
        }
    }

    /// `make_owner`/`make_copy` of a transform track.
    pub const fn new_transform(
        desc: TrackDescTransform,
        samples: TrackSamples,
        sample_rate: f32,
    ) -> Self {
        Self {
            samples,
            sample_rate,
            desc: TrackDesc::Transform(desc),
            name: String::new(),
        }
    }

    /// A `vqvf` track of `samples`.
    pub const fn new_vqvf(desc: TrackDescTransform, samples: Vec<Vqvf>, sample_rate: f32) -> Self {
        Self::new_transform(desc, TrackSamples::Vqv(samples), sample_rate)
    }

    /// `track_vqvf::make_reserve`: identity samples.
    pub fn reserve_vqvf(desc: TrackDescTransform, num_samples: u32, sample_rate: f32) -> Self {
        Self::new_vqvf(
            desc,
            vec![Vqvf::identity(); num_samples as usize],
            sample_rate,
        )
    }

    pub const fn samples(&self) -> &TrackSamples {
        &self.samples
    }

    pub const fn samples_mut(&mut self) -> &mut TrackSamples {
        &mut self.samples
    }

    pub const fn num_samples(&self) -> u32 {
        self.samples.len() as u32
    }

    pub const fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub const fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    pub const fn track_type(&self) -> TrackType {
        self.samples.track_type()
    }

    pub const fn interpolator(&self) -> TrackInterpolator {
        self.samples.interpolator()
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn set_name(&mut self, name: impl Into<String>) {
        self.name = name.into();
    }

    pub const fn desc(&self) -> &TrackDesc {
        &self.desc
    }

    /// The description of a scalar track, `None` for a transform track.
    pub const fn scalar_desc(&self) -> Option<&TrackDescScalar> {
        match &self.desc {
            TrackDesc::Scalar(desc) => Some(desc),
            TrackDesc::Transform(_) => None,
        }
    }

    /// The description of a transform track, `None` for a scalar track.
    pub const fn transform_desc(&self) -> Option<&TrackDescTransform> {
        match &self.desc {
            TrackDesc::Transform(desc) => Some(desc),
            TrackDesc::Scalar(_) => None,
        }
    }

    pub const fn transform_desc_mut(&mut self) -> Option<&mut TrackDescTransform> {
        match &mut self.desc {
            TrackDesc::Transform(desc) => Some(desc),
            TrackDesc::Scalar(_) => None,
        }
    }

    pub const fn scalar_desc_mut(&mut self) -> Option<&mut TrackDescScalar> {
        match &mut self.desc {
            TrackDesc::Scalar(desc) => Some(desc),
            TrackDesc::Transform(_) => None,
        }
    }

    pub const fn output_index(&self) -> u32 {
        match &self.desc {
            TrackDesc::Scalar(desc) => desc.output_index,
            TrackDesc::Transform(desc) => desc.output_index,
        }
    }

    /// The `vqvf` samples, `None` for another type.
    pub fn vqvf_samples(&self) -> Option<&[Vqvf]> {
        match &self.samples {
            TrackSamples::Vqv(v) => Some(v),
            _ => None,
        }
    }

    pub fn vqvf_samples_mut(&mut self) -> Option<&mut [Vqvf]> {
        match &mut self.samples {
            TrackSamples::Vqv(v) => Some(v),
            _ => None,
        }
    }

    /// `get_transform_track_sample`: a transform sample as a `vqvf`; `vqf` samples use `vq_scale`.
    pub(crate) fn transform_sample(&self, sample_index: u32, vq_scale: Vector4f) -> Vqvf {
        let index = sample_index as usize;
        let sample = match &self.samples {
            TrackSamples::Vqv(v) => v.get(index).copied(),
            TrackSamples::Vq(v) => v.get(index).map(|sample| Vqvf {
                rotation: sample.rotation,
                translation: sample.translation,
                scale: vq_scale,
            }),
            TrackSamples::Vqs(v) => v.get(index).map(|sample| Vqvf {
                rotation: sample.rotation,
                translation: sample.translation_scale,
                scale: sample.translation_scale.dup_w(),
            }),
            _ => None,
        };
        sample.expect("a sample index within a transform track")
    }

    /// `track::is_valid`.
    ///
    /// # Errors
    /// The reason the track is not valid.
    pub fn is_valid(&self) -> Result<(), &'static str> {
        if self.samples.is_empty() {
            return Ok(());
        }
        if self.samples.len() as u64 >= 0xFFFF_FFFF {
            return Err("Too many samples");
        }
        if self.sample_rate <= 0.0 || !self.sample_rate.is_finite() {
            return Err("Invalid sample rate");
        }
        match (&self.desc, self.track_type().is_transform()) {
            (TrackDesc::Scalar(desc), false) => desc.is_valid(),
            (TrackDesc::Transform(desc), true) => desc.is_valid(),
            _ => Err("Invalid category"),
        }
    }
}

/// Reads a sample of a vector track as a vector: missing components are 0.
pub(crate) trait LoadVector: Copy {
    fn load(self) -> Vector4f;
}

impl LoadVector for [f32; 2] {
    fn load(self) -> Vector4f {
        Vector4f::new(self[0], self[1], 0.0, 0.0)
    }
}

impl LoadVector for [f32; 3] {
    fn load(self) -> Vector4f {
        Vector4f::new(self[0], self[1], self[2], 0.0)
    }
}

impl LoadVector for [f32; 4] {
    fn load(self) -> Vector4f {
        Vector4f::new(self[0], self[1], self[2], self[3])
    }
}

impl LoadVector for Vector4f {
    fn load(self) -> Vector4f {
        self
    }
}

/// The rotation, translation and scale of a transform sample, as a `vqvf`.
pub(crate) trait TransformSample: Copy {
    fn rotation(&self) -> Quatf;
    fn translation(&self) -> Vector4f;
}

impl TransformSample for Vqvf {
    fn rotation(&self) -> Quatf {
        self.rotation
    }
    fn translation(&self) -> Vector4f {
        self.translation
    }
}

impl TransformSample for Vqf {
    fn rotation(&self) -> Quatf {
        self.rotation
    }
    fn translation(&self) -> Vector4f {
        self.translation
    }
}

impl TransformSample for Vqsf {
    fn rotation(&self) -> Quatf {
        self.rotation
    }
    fn translation(&self) -> Vector4f {
        self.translation_scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_type_names() {
        assert_eq!(
            track_type_from_name(b"float3f"),
            Some(TrackType::Float3f),
            "float3f"
        );
        assert_eq!(
            track_type_from_name(b"qvvf"),
            Some(TrackType::Vqvf),
            "legacy"
        );
        assert_eq!(track_type_from_name(b"vqsf"), Some(TrackType::Vqsf), "vqsf");
        assert_eq!(track_type_from_name(b"float1d"), None, "double");
    }

    /// Port of "track type names" (`tests/sources/core/test_track_types.cpp`): Rust has no
    /// `get_track_type_name`, the names are the ones of the C++ function.
    #[test]
    fn track_type_names_as_in_cpp() {
        let types = [
            (b"float1f".as_slice(), TrackType::Float1f),
            (b"float2f", TrackType::Float2f),
            (b"float3f", TrackType::Float3f),
            (b"float4f", TrackType::Float4f),
            (b"vector4f", TrackType::Vector4f),
            (b"vqvf", TrackType::Vqvf),
            (b"vqf", TrackType::Vqf),
            (b"vqsf", TrackType::Vqsf),
        ];
        for (name, expected_type) in types {
            assert_eq!(
                track_type_from_name(name),
                Some(expected_type),
                "{expected_type:?}"
            );
        }

        // The reader must still accept the legacy name
        assert_eq!(
            track_type_from_name(b"qvvf"),
            Some(TrackType::Vqvf),
            "legacy"
        );
        assert_eq!(track_type_from_name(b"not_a_type"), None, "not a type");
    }

    /// Port of "track type properties" (`tests/sources/core/test_track_types.cpp`): Rust has no
    /// track category or number of sample elements.
    #[test]
    fn track_type_properties() {
        assert!(TrackType::Vqvf.is_transform(), "vqvf");
        assert!(TrackType::Vqf.is_transform(), "vqf");
        assert!(TrackType::Vqsf.is_transform(), "vqsf");
        assert!(!TrackType::Float4f.is_transform(), "float4f");
        assert!(!TrackType::Vector4f.is_transform(), "vector4f");

        // The enum values are serialized in the compressed data
        assert_eq!(TrackType::Vqvf as u32, 12, "vqvf");
        assert_eq!(TrackType::Vqf as u32, 14, "vqf");
        assert_eq!(TrackType::Vqsf as u32, 15, "vqsf");
    }

    #[test]
    fn track_properties() {
        let track = Track::new_scalar(
            TrackDescScalar::default(),
            TrackSamples::Float2Ex(vec![ExtendedSample::default(); 3]),
            30.0,
        );
        assert_eq!(track.num_samples(), 3, "num_samples");
        assert_eq!(track.track_type(), TrackType::Float2f, "type");
        assert_eq!(
            track.interpolator(),
            TrackInterpolator::Extended,
            "interpolator"
        );
        assert!(track.is_valid().is_ok(), "valid");
    }
}
