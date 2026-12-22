// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `acl/decompression/decompression_settings.h` and the format helpers of
//! `acl/decompression/impl/decompression_context.transform.h`.
//!
//! As in C++, the settings are types: every query is an inlined function of constants, thus code
//! for an unsupported format compiles away.
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]

use core::marker::PhantomData;

use acl_core::types::{CompressedTracksVersion, RotationFormat, TrackType, VectorFormat};

/// `rotation_normalization_policy_t`
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RotationNormalizationPolicy {
    /// Rotations are never normalized.
    Never = 0,
    /// Only interpolated rotations are normalized.
    LerpOnly = 1,
    /// Rotations are always normalized.
    Always = 2,
}

/// `acl::decompression_settings`: what decompression supports. The defaults support everything.
pub trait DecompressionSettings {
    /// Whether to clamp the sample time to the clip duration.
    #[inline(always)]
    fn clamp_sample_time() -> bool {
        true
    }

    #[inline(always)]
    fn is_track_type_supported(_track_type: TrackType) -> bool {
        true
    }

    /// The single version to support, or [`CompressedTracksVersion::ANY`].
    #[inline(always)]
    fn version_supported() -> CompressedTracksVersion {
        CompressedTracksVersion::ANY
    }

    #[inline(always)]
    fn is_wrapping_supported() -> bool {
        true
    }

    #[inline(always)]
    fn is_per_track_rounding_supported() -> bool {
        true
    }

    #[inline(always)]
    fn is_rotation_format_supported(_format: RotationFormat) -> bool {
        true
    }

    #[inline(always)]
    fn is_translation_format_supported(_format: VectorFormat) -> bool {
        true
    }

    #[inline(always)]
    fn is_scale_format_supported(_format: VectorFormat) -> bool {
        true
    }

    #[inline(always)]
    fn rotation_normalization_policy() -> RotationNormalizationPolicy {
        RotationNormalizationPolicy::Always
    }

    /// Whether scalar tracks can store per-sample interpolators (extended samples).
    #[inline(always)]
    fn are_extended_samples_supported() -> bool {
        true
    }

    /// `database_settings_type::version_supported`: the database version to support, or
    /// [`CompressedTracksVersion::NONE`] when databases are not supported (the default). Code
    /// that reads from a database compiles away when they are not supported.
    #[inline(always)]
    fn database_version_supported() -> CompressedTracksVersion {
        CompressedTracksVersion::NONE
    }

    /// `is_database_supported_impl`
    #[inline(always)]
    fn is_database_supported() -> bool {
        Self::database_version_supported() != CompressedTracksVersion::NONE
    }
}

/// `acl::decompression_settings`: supports every format and feature.
#[derive(Clone, Copy, Debug, Default)]
pub struct AllFeaturesDecompressionSettings;

impl DecompressionSettings for AllFeaturesDecompressionSettings {}

/// Every format and feature, and databases (`debug_database_settings`): as
/// `debug_transform_decompression_settings_with_db` of the ACL tools.
#[derive(Clone, Copy, Debug, Default)]
pub struct AllFeaturesWithDatabaseDecompressionSettings;

impl DecompressionSettings for AllFeaturesWithDatabaseDecompressionSettings {
    #[inline(always)]
    fn database_version_supported() -> CompressedTracksVersion {
        CompressedTracksVersion::ANY
    }
}

/// `acl::default_scalar_decompression_settings`: scalar tracks only, without per-track rounding.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultScalarDecompressionSettings;

impl DecompressionSettings for DefaultScalarDecompressionSettings {
    #[inline(always)]
    fn is_track_type_supported(track_type: TrackType) -> bool {
        !track_type.is_transform()
    }

    #[inline(always)]
    fn is_per_track_rounding_supported() -> bool {
        false
    }
}

/// `acl::default_transform_decompression_settings`: the formats of the default compression
/// settings only, as used by the ACL benchmarks.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultTransformDecompressionSettings;

impl DecompressionSettings for DefaultTransformDecompressionSettings {
    #[inline(always)]
    fn is_track_type_supported(track_type: TrackType) -> bool {
        track_type.is_transform()
    }

    #[inline(always)]
    fn is_rotation_format_supported(format: RotationFormat) -> bool {
        matches!(format, RotationFormat::QuatfDropLargestVariable)
    }

    #[inline(always)]
    fn is_translation_format_supported(format: VectorFormat) -> bool {
        matches!(format, VectorFormat::Vector3fVariable)
    }

    #[inline(always)]
    fn is_scale_format_supported(format: VectorFormat) -> bool {
        matches!(format, VectorFormat::Vector3fVariable)
    }

    #[inline(always)]
    fn rotation_normalization_policy() -> RotationNormalizationPolicy {
        RotationNormalizationPolicy::LerpOnly
    }

    #[inline(always)]
    fn is_per_track_rounding_supported() -> bool {
        false
    }
}

#[inline(always)]
#[doc(hidden)]
pub fn num_supported_rotation_formats<S: DecompressionSettings>() -> u32 {
    u32::from(S::is_rotation_format_supported(RotationFormat::QuatfFull))
        + u32::from(S::is_rotation_format_supported(
            RotationFormat::QuatfDropWFull,
        ))
        + u32::from(S::is_rotation_format_supported(
            RotationFormat::QuatfDropWVariable,
        ))
        + u32::from(S::is_rotation_format_supported(
            RotationFormat::QuatfDropLargestFull,
        ))
        + u32::from(S::is_rotation_format_supported(
            RotationFormat::QuatfDropLargestVariable,
        ))
}

/// `get_rotation_format`: the format in the header, or the only supported format.
#[inline(always)]
#[doc(hidden)]
pub fn get_rotation_format<S: DecompressionSettings>(format: RotationFormat) -> RotationFormat {
    if num_supported_rotation_formats::<S>() > 1 {
        format
    } else if S::is_rotation_format_supported(RotationFormat::QuatfFull) {
        RotationFormat::QuatfFull
    } else if S::is_rotation_format_supported(RotationFormat::QuatfDropWFull) {
        RotationFormat::QuatfDropWFull
    } else if S::is_rotation_format_supported(RotationFormat::QuatfDropWVariable) {
        RotationFormat::QuatfDropWVariable
    } else if S::is_rotation_format_supported(RotationFormat::QuatfDropLargestFull) {
        RotationFormat::QuatfDropLargestFull
    } else {
        RotationFormat::QuatfDropLargestVariable
    }
}

#[inline(always)]
#[doc(hidden)]
pub fn is_rotation_format_full_supported<S: DecompressionSettings>(format: RotationFormat) -> bool {
    format == RotationFormat::QuatfFull
        && S::is_rotation_format_supported(RotationFormat::QuatfFull)
}

#[inline(always)]
#[doc(hidden)]
pub fn is_rotation_format_variable_supported<S: DecompressionSettings>(
    format: RotationFormat,
) -> bool {
    (format == RotationFormat::QuatfDropWVariable
        && S::is_rotation_format_supported(RotationFormat::QuatfDropWVariable))
        || (format == RotationFormat::QuatfDropLargestVariable
            && S::is_rotation_format_supported(RotationFormat::QuatfDropLargestVariable))
}

#[inline(always)]
#[doc(hidden)]
pub fn is_rotation_format_drop_largest_variable_supported<S: DecompressionSettings>(
    format: RotationFormat,
) -> bool {
    format == RotationFormat::QuatfDropLargestVariable
        && S::is_rotation_format_supported(RotationFormat::QuatfDropLargestVariable)
}

#[inline(always)]
#[doc(hidden)]
pub fn is_rotation_format_drop_largest_full_supported<S: DecompressionSettings>(
    format: RotationFormat,
) -> bool {
    format == RotationFormat::QuatfDropLargestFull
        && S::is_rotation_format_supported(RotationFormat::QuatfDropLargestFull)
}

#[inline(always)]
#[doc(hidden)]
pub fn is_rotation_format_drop_largest_supported<S: DecompressionSettings>(
    format: RotationFormat,
) -> bool {
    is_rotation_format_drop_largest_variable_supported::<S>(format)
        || is_rotation_format_drop_largest_full_supported::<S>(format)
}

/// `should_interpolate_samples`
#[inline(always)]
#[doc(hidden)]
pub fn should_interpolate_samples<S: DecompressionSettings>(
    format: RotationFormat,
    interpolation_alpha: f32,
) -> bool {
    if num_supported_rotation_formats::<S>() > 1 {
        true
    } else if format == RotationFormat::QuatfFull {
        interpolation_alpha > 0.0 && interpolation_alpha < 1.0
    } else {
        true
    }
}

/// `get_version`
#[inline(always)]
#[doc(hidden)]
pub fn get_version<S: DecompressionSettings>(
    version: CompressedTracksVersion,
) -> CompressedTracksVersion {
    if S::version_supported() == CompressedTracksVersion::ANY {
        version
    } else {
        S::version_supported()
    }
}

/// `translation_decompression_settings_adapter` and `scale_decompression_settings_adapter`.
#[doc(hidden)]
pub trait VectorAdapter {
    type Settings: DecompressionSettings;
    const IS_SCALE: bool;

    fn is_vector_format_supported(format: VectorFormat) -> bool;
}

#[doc(hidden)]
pub struct TranslationAdapter<S>(PhantomData<S>);
#[doc(hidden)]
pub struct ScaleAdapter<S>(PhantomData<S>);

impl<S: DecompressionSettings> VectorAdapter for TranslationAdapter<S> {
    type Settings = S;
    const IS_SCALE: bool = false;

    #[inline(always)]
    fn is_vector_format_supported(format: VectorFormat) -> bool {
        S::is_translation_format_supported(format)
    }
}

impl<S: DecompressionSettings> VectorAdapter for ScaleAdapter<S> {
    type Settings = S;
    const IS_SCALE: bool = true;

    #[inline(always)]
    fn is_vector_format_supported(format: VectorFormat) -> bool {
        S::is_scale_format_supported(format)
    }
}

/// `get_vector_format`: the format in the header, or the only supported format.
#[inline(always)]
#[doc(hidden)]
pub fn get_vector_format<A: VectorAdapter>(format: VectorFormat) -> VectorFormat {
    let num_supported = u32::from(A::is_vector_format_supported(VectorFormat::Vector3fFull))
        + u32::from(A::is_vector_format_supported(
            VectorFormat::Vector3fVariable,
        ));
    if num_supported > 1 {
        format
    } else if A::is_vector_format_supported(VectorFormat::Vector3fFull) {
        VectorFormat::Vector3fFull
    } else {
        VectorFormat::Vector3fVariable
    }
}

/// `format == vector3f_variable && is_vector_format_supported(vector3f_variable)`
#[inline(always)]
#[doc(hidden)]
pub fn is_vector_format_variable_supported<A: VectorAdapter>(format: VectorFormat) -> bool {
    format == VectorFormat::Vector3fVariable
        && A::is_vector_format_supported(VectorFormat::Vector3fVariable)
}
