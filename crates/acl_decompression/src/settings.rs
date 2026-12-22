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

/// `rotation_normalization_policy_t`: describes when rotations should be normalized during
/// decompression.
///
/// When lossy rotations are unpacked, the quaternions are typically very close to having a length
/// of 1.0 but this can deviate due to square root precision. When strict normalization is required,
/// make sure to always normalize.
/// Rotations can also drift considerably following linear interpolation and as such it is
/// recommended to always normalize lerp outputs.
/// Normalization should only be disabled if the caller handles it outside ACL explicitly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RotationNormalizationPolicy {
    /// Rotations are never normalized.
    Never = 0,
    /// Only interpolated rotations are normalized (recommended default value).
    LerpOnly = 1,
    /// Rotations are always normalized.
    Always = 2,
}

/// `acl::decompression_settings`: what decompression supports. The defaults support everything but
/// databases.
///
/// Implementing this trait and overriding its functions allows you to control which code is
/// stripped for maximum performance. With these, you can:
/// - Support only a subset of the formats and statically strip the rest
/// - Force a single format and statically strip the rest
/// - Etc.
///
/// Return constants: the compiler can only strip code when it knows the values statically.
///
/// Two C++ settings have no counterpart. `disable_fp_exeptions`: we assume that floating point
/// exceptions are disabled, due to the SIMD operations, we sometimes overflow in the SIMD lanes not
/// used. `skip_initialize_safety_checks`: the checks are always performed.
pub trait DecompressionSettings {
    /// Whether to clamp the sample time to the clip duration when seeking.
    #[inline(always)]
    fn clamp_sample_time() -> bool {
        true
    }

    /// Whether the specified track type is supported.
    ///
    /// If a track type is statically known not to be supported, the compiler can strip the
    /// associated code.
    #[inline(always)]
    fn is_track_type_supported(_track_type: TrackType) -> bool {
        true
    }

    /// The single version to support, or [`CompressedTracksVersion::ANY`].
    ///
    /// If `ANY` is specified, the decompression context will support every single version with full
    /// backwards compatibility.
    /// Using a specific version allows the compiler to statically strip code for all other
    /// versions.
    /// This allows the creation of context objects specialized for specific versions which yields
    /// optimal performance.
    #[inline(always)]
    fn version_supported() -> CompressedTracksVersion {
        CompressedTracksVersion::ANY
    }

    /// Whether to enable support for the wrap looping policy.
    ///
    /// When wrapping isn't supported, we will use the clamp policy.
    /// Required when loops are optimized during compression.
    /// See [`SampleLoopingPolicy`](acl_core::types::SampleLoopingPolicy) for details.
    #[inline(always)]
    fn is_wrapping_supported() -> bool {
        true
    }

    /// Whether to enable support for
    /// [`SampleRoundingPolicy::PerTrack`](acl_core::types::SampleRoundingPolicy::PerTrack).
    ///
    /// If support is disabled and that value is provided when seeking, every track is interpolated
    /// as with `SampleRoundingPolicy::None`.
    #[inline(always)]
    fn is_per_track_rounding_supported() -> bool {
        true
    }

    /// Whether the specified rotation format is supported.
    /// Use this to strip code related to formats you do not need.
    #[inline(always)]
    fn is_rotation_format_supported(_format: RotationFormat) -> bool {
        true
    }

    /// Whether the specified translation format is supported.
    /// Use this to strip code related to formats you do not need.
    #[inline(always)]
    fn is_translation_format_supported(_format: VectorFormat) -> bool {
        true
    }

    /// Whether the specified scale format is supported.
    /// Use this to strip code related to formats you do not need.
    #[inline(always)]
    fn is_scale_format_supported(_format: VectorFormat) -> bool {
        true
    }

    /// The rotation normalization policy controls when rotations are normalized.
    ///
    /// By default, we always normalize to ensure safe output no matter what.
    #[inline(always)]
    fn rotation_normalization_policy() -> RotationNormalizationPolicy {
        RotationNormalizationPolicy::Always
    }

    /// Whether scalar tracks can store per-sample interpolators (extended samples).
    /// Extended samples can be used to select per sample how to interpolate (constant or linear).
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

/// `acl::decompression_settings`: supports every format and feature, except databases.
///
/// These are debug settings, everything is enabled and nothing is stripped. It will have the worst
/// performance but allows every feature.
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
///
/// These are the default settings. Only the generally optimal settings are enabled and will offer
/// the overall best performance. Supports every version.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultScalarDecompressionSettings;

impl DecompressionSettings for DefaultScalarDecompressionSettings {
    #[inline(always)]
    fn is_track_type_supported(track_type: TrackType) -> bool {
        !track_type.is_transform()
    }

    /// Disabled by default since it is an uncommon feature
    #[inline(always)]
    fn is_per_track_rounding_supported() -> bool {
        false
    }
}

/// `acl::default_transform_decompression_settings`: the formats of the default compression
/// settings only, as used by the ACL benchmarks.
///
/// These are the default settings. Only the generally optimal settings are enabled and will offer
/// the overall best performance. Supports every version.
#[derive(Clone, Copy, Debug, Default)]
pub struct DefaultTransformDecompressionSettings;

impl DecompressionSettings for DefaultTransformDecompressionSettings {
    /// Only support transform tracks: `vqvf`, `vqf`, and `vqsf`
    #[inline(always)]
    fn is_track_type_supported(track_type: TrackType) -> bool {
        track_type.is_transform()
    }

    /// By default, we only support the variable bit rates as they are generally optimal
    #[inline(always)]
    fn is_rotation_format_supported(format: RotationFormat) -> bool {
        matches!(format, RotationFormat::QuatfDropLargestVariable)
    }

    /// By default, we only support the variable bit rates as they are generally optimal
    #[inline(always)]
    fn is_translation_format_supported(format: VectorFormat) -> bool {
        matches!(format, VectorFormat::Vector3fVariable)
    }

    /// By default, we only support the variable bit rates as they are generally optimal
    #[inline(always)]
    fn is_scale_format_supported(format: VectorFormat) -> bool {
        matches!(format, VectorFormat::Vector3fVariable)
    }

    /// By default, we only normalize following linear interpolation as this is the biggest source
    /// of deviation.
    ///
    /// Non interpolated values will typically be normalized for all intents and
    /// purposes. If safety is required, override this value.
    #[inline(always)]
    fn rotation_normalization_policy() -> RotationNormalizationPolicy {
        RotationNormalizationPolicy::LerpOnly
    }

    /// Disabled by default since it is an uncommon feature
    #[inline(always)]
    fn is_per_track_rounding_supported() -> bool {
        false
    }
}

/// The statically known number of rotation formats supported by the decompression settings.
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
///
/// The former might not be known statically, the latter is: this strips the code of other formats.
#[inline(always)]
#[doc(hidden)]
pub fn get_rotation_format<S: DecompressionSettings>(format: RotationFormat) -> RotationFormat {
    if num_supported_rotation_formats::<S>() > 1 {
        // More than one format is supported, return the input value, whatever it may be
        format
    } else if S::is_rotation_format_supported(RotationFormat::QuatfFull) {
        // Only one format is supported, figure out statically which one it is and return it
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

/// Whether the rotation format is `QuatfFull` and the decompression settings support it.
#[inline(always)]
#[doc(hidden)]
pub fn is_rotation_format_full_supported<S: DecompressionSettings>(format: RotationFormat) -> bool {
    format == RotationFormat::QuatfFull
        && S::is_rotation_format_supported(RotationFormat::QuatfFull)
}

/// Whether the rotation format stores three components with a variable bit rate and the
/// decompression settings support it.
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

/// Whether the rotation format is `QuatfDropLargestVariable` and the decompression settings support
/// it.
///
/// Bits [5, 6] of the per sub-track metadata of each segment hold the index of the dropped
/// component.
#[inline(always)]
#[doc(hidden)]
pub fn is_rotation_format_drop_largest_variable_supported<S: DecompressionSettings>(
    format: RotationFormat,
) -> bool {
    format == RotationFormat::QuatfDropLargestVariable
        && S::is_rotation_format_supported(RotationFormat::QuatfDropLargestVariable)
}

/// Whether the rotation format is `QuatfDropLargestFull` and the decompression settings support it.
///
/// Bit 30 of `x` and `y` of each sample holds the index of the dropped component.
#[inline(always)]
#[doc(hidden)]
pub fn is_rotation_format_drop_largest_full_supported<S: DecompressionSettings>(
    format: RotationFormat,
) -> bool {
    format == RotationFormat::QuatfDropLargestFull
        && S::is_rotation_format_supported(RotationFormat::QuatfDropLargestFull)
}

/// Whether the rotation format drops the largest component and the decompression settings support
/// it.
///
/// The constant rotations hold the index of the dropped component in bit 30 of `x` and `y`.
#[inline(always)]
#[doc(hidden)]
pub fn is_rotation_format_drop_largest_supported<S: DecompressionSettings>(
    format: RotationFormat,
) -> bool {
    is_rotation_format_drop_largest_variable_supported::<S>(format)
        || is_rotation_format_drop_largest_full_supported::<S>(format)
}

/// `should_interpolate_samples`: whether we should interpolate our samples.
///
/// If we support more than one format, we'll assume that we always need to interpolate and if we
/// support only the raw format, we'll check if we need to based on the interpolation alpha.
#[inline(always)]
#[doc(hidden)]
pub fn should_interpolate_samples<S: DecompressionSettings>(
    format: RotationFormat,
    interpolation_alpha: f32,
) -> bool {
    if num_supported_rotation_formats::<S>() > 1 {
        // More than one format is supported, always interpolate
        true
    } else if format == RotationFormat::QuatfFull {
        // If our format is raw, only interpolate if our alpha isn't <= 0.0 or >= 1.0
        // otherwise we always interpolate
        interpolation_alpha > 0.0 && interpolation_alpha < 1.0
    } else {
        true
    }
}

/// `get_version`: the version in the header, or the only supported version.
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
///
/// We use adapters to wrap the decompression settings. This allows us to re-use the code for
/// skipping and decompressing `Vector3` samples. The compiler generates specialized code for each
/// adapter.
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
        // More than one format is supported, return the input value, whatever it may be
        format
    } else if A::is_vector_format_supported(VectorFormat::Vector3fFull) {
        // Only one format is supported, figure out statically which one it is and return it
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
