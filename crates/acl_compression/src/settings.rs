// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Compression settings and the enums that the raw clip files name
//! (`compression_settings.h`, `compression_level.h`, `transform_space.h`, `additive_utils.h`).

use acl_core::types::{RotationFormat, VectorFormat};

/// How aggressively we attempt to reduce the memory footprint (`compression_level8`).
///
/// Higher levels will try more permutations and bit rates. The higher the level, the slower the
/// compression but the smaller the memory footprint.
///
/// The compressed data does not depend on it for now, see [`CompressionSettings::level`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum CompressionLevel {
    /// Same as medium for now.
    Lowest = 0,
    /// Same as medium for now.
    Low = 1,
    Medium = 2,
    High = 3,
    Highest = 4,
    /// Automatic attempts to pick the best compression level based on various properties of the
    /// input clip: clip length, longest transform chain, etc. This offers a nice balance between
    /// size and speed for the majority of clips.
    Automatic = 100,
}

impl CompressionLevel {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lowest => "lowest",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Highest => "highest",
            Self::Automatic => "automatic",
        }
    }

    /// `get_compression_level`: legacy names are accepted, and as in C++ the name only has to start
    /// with a known name.
    pub fn from_name(name: &[u8]) -> Option<Self> {
        const NAMES: [(&[u8], &[u8], CompressionLevel); 5] = [
            (b"Lowest", b"lowest", CompressionLevel::Lowest),
            (b"Low", b"low", CompressionLevel::Low),
            (b"Medium", b"medium", CompressionLevel::Medium),
            (b"Highest", b"highest", CompressionLevel::Highest),
            (b"High", b"high", CompressionLevel::High),
        ];
        // "low" before "lowest" would match "lowest" too: C++ tests "Lowest"/"lowest" first
        for (legacy, name_new, level) in NAMES {
            if name.starts_with(legacy) || name.starts_with(name_new) {
                return Some(level);
            }
        }
        name.starts_with(b"automatic").then_some(Self::Automatic)
    }
}

/// The format of the samples of scalar tracks (`scalar_format8`).
///
/// The compressed data does not store this value, the bit rate of each track tells how its samples
/// are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ScalarFormat {
    /// Full precision scalar track, each component stored with float32.
    ScalarfFull = 0,
    /// Quantized scalar track, each component stored with N bits (same number of bits per
    /// component), N depends on the track precision.
    ScalarfVariable = 1,
}

impl ScalarFormat {
    pub const fn name(self) -> &'static str {
        match self {
            Self::ScalarfFull => "scalarf_full",
            Self::ScalarfVariable => "scalarf_variable",
        }
    }

    pub fn from_name(name: &[u8]) -> Option<Self> {
        if name.starts_with(b"scalarf_full") {
            Some(Self::ScalarfFull)
        } else if name.starts_with(b"scalarf_variable") {
            Some(Self::ScalarfVariable)
        } else {
            None
        }
    }
}

/// `get_rotation_format`: legacy names are accepted, and the name only has to start with a known name.
pub fn rotation_format_from_name(name: &[u8]) -> Option<RotationFormat> {
    let starts = |a: &[u8], b: &[u8]| name.starts_with(a) || name.starts_with(b);
    if starts(b"Quat_128", b"quatf_full") {
        Some(RotationFormat::QuatfFull)
    } else if starts(b"QuatDropW_96", b"quatf_drop_w_full") {
        Some(RotationFormat::QuatfDropWFull)
    } else if starts(b"QuatDropW_Variable", b"quatf_drop_w_variable") {
        Some(RotationFormat::QuatfDropWVariable)
    } else if name.starts_with(b"quatf_drop_largest_full") {
        Some(RotationFormat::QuatfDropLargestFull)
    } else if name.starts_with(b"quatf_drop_largest_variable") {
        Some(RotationFormat::QuatfDropLargestVariable)
    } else {
        None
    }
}

/// `get_vector_format`: legacy names are accepted, and the name only has to start with a known name.
pub fn vector_format_from_name(name: &[u8]) -> Option<VectorFormat> {
    if name.starts_with(b"Vector3_96") || name.starts_with(b"vector3f_full") {
        Some(VectorFormat::Vector3fFull)
    } else if name.starts_with(b"Vector3_Variable") || name.starts_with(b"vector3f_variable") {
        Some(VectorFormat::Vector3fVariable)
    } else {
        None
    }
}

/// The space of the samples of transform tracks: how a sample uses the transform hierarchy
/// (`transform_space_t`).
///
/// Compression uses the space to put the samples in object space, where it measures the error. The
/// space does not change the compressed data: decompression returns the samples in the same space.
/// Each transform track array holds its space, see `TrackArray::set_transform_space`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TransformSpace {
    /// Each transform is relative to its parent transform (local space, forward kinematics). A root
    /// transform is in object space.
    ///
    /// `object_transform = mul(local_transform, parent_object_transform)`
    #[default]
    Local = 0,
    /// Each transform is in object space (mesh space): it does not use its parent transform. The
    /// error of a transform does not move its children.
    ///
    /// `object_transform = transform`
    Mesh = 1,
    /// The rotation of each transform is in object space (mesh space). Its translation and its
    /// scale are relative to its parent transform, as in local space.
    ///
    /// The object rotation of a transform is its rotation: the rotation of its parent does not
    /// change it. The parent still moves the transform: its object translation uses the parent
    /// transform.
    ///
    /// ```text
    /// object_transform = mul(local_transform, parent_object_transform)
    /// with local_transform.rotation =
    ///     mul(transform.rotation, conjugate(parent_object_transform.rotation))
    /// ```
    ///
    /// It supports the runtime transform types that compose rotations with a quaternion product:
    /// `Vqf`, `Vqsf`, `Vqvf`, and `Vqmf`. It does not support the `Relative` base format. With the
    /// `Custom` base format, the base adapter receives the base in this space.
    MeshRotation = 2,
}

impl TransformSpace {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Mesh => "mesh",
            Self::MeshRotation => "mesh_rotation",
        }
    }

    /// `get_transform_space`: a name matches only when no other name character follows it: `mesh`
    /// does not match `mesh_space`.
    pub fn from_name(name: &[u8]) -> Option<Self> {
        let is_name = |candidate: &[u8]| {
            name.starts_with(candidate)
                && !name
                    .get(candidate.len())
                    .is_some_and(|&c| c.is_ascii_alphanumeric() || c == b'_')
        };
        if is_name(b"local") {
            Some(Self::Local)
        } else if is_name(b"mesh") {
            Some(Self::Mesh)
        } else if is_name(b"mesh_rotation") {
            Some(Self::MeshRotation)
        } else {
            None
        }
    }

    /// `acl_impl::get_error_parent_index`: in mesh space, the error of a transform ignores its parent.
    pub const fn error_parent_index(self, parent_index: u32) -> u32 {
        match self {
            Self::Mesh => acl_core::types::INVALID_TRACK_INDEX,
            Self::Local | Self::MeshRotation => parent_index,
        }
    }
}

/// How an additive clip combines with its base (`additive_clip_format8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum AdditiveClipFormat {
    /// Clip is not additive. Default scale value is 1.0.
    #[default]
    None = 0,
    /// Clip is in relative space, `rtm::vqv_mul` or equivalent combines them. Default scale value
    /// is 1.0.
    ///
    /// `transform = vqv_mul(additive_transform, base_transform)`
    Relative = 1,
    /// Clip is in additive space where scale is combined with `base_scale * additive_scale` and
    /// rotation with `quat_mul(additive_rotation, base_rotation)`. Default scale value is 1.0.
    Additive0 = 2,
    /// Clip is in additive space where scale is combined with `base_scale * (1.0 + additive_scale)`
    /// and rotation with `quat_mul(base_rotation, additive_rotation)`. Default scale value is 0.0.
    Additive1 = 3,
    /// Clip is combined with its base by a custom base adapter, see `TransformBaseAdapter`. Only
    /// compression supports this format: it requires a base adapter in `TransformBase`. Default
    /// scale value is the default scale of the base adapter.
    Custom = 4,
}

impl AdditiveClipFormat {
    pub const fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Relative => "relative",
            Self::Additive0 => "additive0",
            Self::Additive1 => "additive1",
            Self::Custom => "custom",
        }
    }

    /// `get_additive_clip_format`: legacy names are accepted, and the name only has to start with a
    /// known name.
    pub fn from_name(name: &[u8]) -> Option<Self> {
        let starts = |a: &[u8], b: &[u8]| name.starts_with(a) || name.starts_with(b);
        if starts(b"None", b"none") {
            Some(Self::None)
        } else if starts(b"Relative", b"relative") {
            Some(Self::Relative)
        } else if starts(b"Additive0", b"additive0") {
            Some(Self::Additive0)
        } else if starts(b"Additive1", b"additive1") {
            Some(Self::Additive1)
        } else if name.starts_with(b"custom") {
            Some(Self::Custom)
        } else {
            None
        }
    }
}

/// The type of the transforms at runtime (`transform_runtime_type_t`), which compression uses to
/// put the transforms in object space and to measure the error.
///
/// The runtime type is not the type of the raw tracks: compression converts each `Vqvf` source
/// transform into the runtime type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TransformRuntimeType {
    /// A transform type that ACL does not know. Rust compression has no custom transform adapters:
    /// it refuses this type.
    Custom = 0,
    /// A rotation and a translation. The scale is not used. The product of two VQ transforms is
    /// exact and associative.
    Vqf = 1,
    /// A rotation, a translation, and a uniform scale. The product of two VQS transforms is exact
    /// and associative: a uniform scale creates no shear.
    Vqsf = 2,
    /// A rotation, a translation, and a 3D scale. The product of two VQV transforms discards the
    /// shear. Thus the product is not associative.
    Vqvf = 3,
    /// A rotation, a translation, and a 3x3 scale/shear matrix. The product of two VQM transforms
    /// keeps the shear. Thus the product is exact and associative.
    Vqmf = 4,
    /// A 3x4 affine matrix. The product of two matrices keeps the shear. Thus the product is exact
    /// and associative.
    Matrix3x4f = 5,
    /// For the compression settings only: compression selects the runtime transform type from the
    /// raw tracks. See [`CompressionSettings::transform_runtime_type`].
    #[default]
    Automatic = 6,
}

/// Settings of the database (`compression_database_settings`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressionDatabaseSettings {
    /// What proportions we should use when distributing our frames based on their importance to the
    /// overall error contribution. If a sample doesn't go into the medium or low importance tiers,
    /// it will end up in the high importance tier stored within each compressed track instance.
    /// Proportion values must be between 0.0 and 1.0 and their sum as well. If the sum is less than
    /// 1.0, remaining frames are considered to have high importance. A low importance proportion of
    /// 30% means that the least important 30% of frames will end up in that corresponding database
    /// tier.
    ///
    /// Note that only movable frames can end up in the database as some frames must remain within
    /// the compressed track instance. A frame is movable if it isn't the first or last frame of its
    /// segment.
    ///
    /// Defaults to `0.0` (the medium importance tier is empty).
    pub medium_importance_tier_proportion: f32,
    /// See `medium_importance_tier_proportion` for details.
    ///
    /// Defaults to `0.5` (the least important 50% of frames are moved to the database).
    pub low_importance_tier_proportion: f32,
    /// How large should each chunk be, in bytes. This value must be at least 4 KB, a multiple of
    /// 4 KB, and ideally a multiple of the virtual memory page size used on the platform that will
    /// decompress from the database.
    ///
    /// Defaults to 1 MB.
    pub max_chunk_size: u32,
}

impl Default for CompressionDatabaseSettings {
    fn default() -> Self {
        Self {
            medium_importance_tier_proportion: 0.0,
            low_importance_tier_proportion: 0.5,
            max_chunk_size: 1024 * 1024,
        }
    }
}

impl CompressionDatabaseSettings {
    /// Checks the chunk size and tier proportions.
    ///
    /// # Errors
    /// The reason the settings are not valid.
    pub fn is_valid(&self) -> Result<(), &'static str> {
        if self.max_chunk_size < 4 * 1024 {
            return Err("max_chunk_size must be greater or equal to 4 KB");
        }
        if !self.max_chunk_size.is_multiple_of(4 * 1024) {
            return Err("max_chunk_size must be a multiple of 4 KB");
        }
        let in_unit_range = |v: f32| v.is_finite() && (0.0..=1.0).contains(&v);
        if !in_unit_range(self.medium_importance_tier_proportion) {
            return Err("medium_importance_tier_proportion must be in the range [0.0, 1.0]");
        }
        if !in_unit_range(self.low_importance_tier_proportion) {
            return Err("low_importance_tier_proportion must be in the range [0.0, 1.0]");
        }
        let database_proportion =
            self.low_importance_tier_proportion + self.medium_importance_tier_proportion;
        let epsilon = 1.0e-5_f32;
        if database_proportion < epsilon || database_proportion > (1.0 + epsilon) {
            return Err(
                "The sum of medium_importance_tier_proportion + low_importance_tier_proportion must be in the range [0.0, 1.0]",
            );
        }
        Ok(())
    }
}

/// The optional metadata to include in the compressed tracks (`compression_metadata_settings`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct CompressionMetadataSettings {
    /// Whether to include the optional metadata for the track list name.
    ///
    /// Defaults to `false`.
    pub include_track_list_name: bool,
    /// Whether to include the optional metadata for track names.
    ///
    /// Defaults to `false`.
    pub include_track_names: bool,
    /// Whether to include the optional metadata for parent track indices. Transform tracks only.
    ///
    /// Defaults to `false`.
    pub include_parent_track_indices: bool,
    /// Whether to include the optional metadata for track descriptions. For transforms, also
    /// enables the parent track indices metadata.
    ///
    /// Defaults to `false`.
    pub include_track_descriptions: bool,
    /// Whether to include the optional metadata for the contributing error of each frame. These are
    /// sorted from lowest to largest error. This is required when the compressed tracks will later
    /// be merged into a database. Transform tracks only.
    ///
    /// Defaults to `false`.
    pub include_contributing_error: bool,
}

/// Encapsulates all frame stripping compression settings
/// (`compression_keyframe_stripping_settings`).
///
/// A keyframe represents all samples at a particular point in time. Keyframe stripping is a
/// destructive process and visual fidelity can degrade considerably. If a keyframe is identified as
/// a stripping candidate, it is entirely removed and reconstructed through linear interpolation of
/// its remaining neighbors. This is destructive unless the keyframe can be reconstructed below the
/// desired precision threshold, in which case it is a trivial keyframe.
///
/// Removing whole keyframes ensures that decompression remains very fast. However, enabling
/// keyframe stripping does add a fixed amount of overhead during decompression. This overhead
/// should be below 200 instructions and be on the order of nanoseconds depending on the processor
/// and its clock speed.
///
/// Note that stripping is not always appropriate and it may yield unacceptable results. Here are
/// known problematic scenarios:
/// - high velocity animations can lose a lot of momentum, yielding a swimming-like motion
/// - synchronized animations can become out of sync if keyframes are unevenly removed leading to
///   missed contacts
/// - contacts and motion apex can be missed if key keyframes are removed
///
/// Transform tracks only.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct CompressionKeyframeStrippingSettings {
    /// The minimum proportion of keyframes that should be stripped, in [0.0, 1.0].
    ///
    /// Defaults to `0.0` (no stripping).
    pub proportion: f32,
    /// The threshold error below which to strip keyframes. Keyframes that yield an error below or
    /// equal to this threshold will be removed. Keyframes that contribute more error than the
    /// threshold are retained.
    ///
    /// The threshold is in playback units, as the precision: see `TrackArray::playback_scale`.
    ///
    /// Defaults to `0.0` centimeters (no stripping).
    pub threshold: f32,
    /// Whether or not to strip trivial keyframes. If the error introduced by removing a keyframe is
    /// below the precision threshold for every transform, it is trivial. It means that if we
    /// reconstruct the stripped keyframe, the error introduced is below our precision threshold.
    ///
    /// Note that if you intend to use per-track rounding during decompression, you should keep this
    /// feature disabled. See `SampleRoundingPolicy::PerTrack`.
    ///
    /// Defaults to `false` (no stripping).
    pub strip_trivial: bool,
}

impl CompressionKeyframeStrippingSettings {
    /// Returns whether or not keyframe stripping is enabled: when `proportion`, `threshold` or
    /// `strip_trivial` are enabled.
    pub fn is_enabled(&self) -> bool {
        self.proportion > 0.0 || self.threshold > 0.0 || self.strip_trivial
    }

    /// Checks the proportion and threshold.
    ///
    /// # Errors
    /// The reason the settings are not valid.
    pub fn is_valid(&self) -> Result<(), &'static str> {
        if !self.proportion.is_finite() || self.proportion < 0.0 || self.proportion > 1.0 {
            return Err("proportion must be in the range [0.0, 1.0]");
        }
        if !self.threshold.is_finite() || self.threshold < 0.0 {
            return Err("threshold must be positive definite");
        }
        Ok(())
    }
}

/// The settings of a compression (`compression_settings`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressionSettings {
    /// The compression level determines how aggressively we attempt to reduce the memory footprint.
    /// Transform tracks only.
    ///
    /// It has no effect on the output for now: only the bit rate algorithm v1 of C++ reads it, and
    /// Rust has only the algorithm v2.
    pub level: CompressionLevel,
    /// The rotation format to use. See [`rotation_format_from_name`].
    ///
    /// Defaults to raw: `QuatfFull`. Transform tracks only.
    pub rotation_format: RotationFormat,
    /// The translation format to use. See [`vector_format_from_name`].
    ///
    /// Defaults to raw: `Vector3fFull`. Transform tracks only.
    pub translation_format: VectorFormat,
    /// The scale format to use. See [`vector_format_from_name`].
    ///
    /// Defaults to raw: `Vector3fFull`. Transform tracks only.
    pub scale_format: VectorFormat,
    /// The format of the scalar track samples. With `ScalarfFull`, each animated track keeps its
    /// samples with full precision. With `ScalarfVariable`, each animated track uses the lowest bit
    /// rate that keeps its precision.
    ///
    /// Defaults to raw: `ScalarfFull`. Scalar tracks only.
    pub scalar_format: ScalarFormat,
    /// The runtime transform type: the type that compression uses to compose transforms into object
    /// space and to measure the error. Select the type that your runtime uses to compose
    /// transforms. See [`TransformRuntimeType`].
    ///
    /// When a clip has no scale, compression uses `Vqf` in place of the other types: without scale,
    /// each runtime transform type gives the same transforms.
    ///
    /// With `Automatic`, compression selects the type from the raw tracks:
    /// - `Vqsf` for `vqsf` raw tracks, when the additive base (if any) has a uniform scale
    /// - `Vqmf` otherwise: it keeps the shear and gives exact object space transforms
    ///
    /// You can select `Vqsf` only with `vqsf` raw tracks.
    ///
    /// The type also selects the transform metric, which measures the error between the raw and
    /// lossy transforms: the exact error with `Vqf` and `Vqsf`, the error of points on the rigid
    /// shell with the other types.
    ///
    /// Defaults to `Automatic`. Transform tracks only.
    pub transform_runtime_type: TransformRuntimeType,
    /// Whether or not to enable database support on the output compressed clip. This enables the
    /// required metadata which will later be stripped once the database is built. Transform tracks
    /// only.
    pub enable_database_support: bool,
    /// Detects if the last sample matches the first for every sub-track. If it is the case, it is
    /// removed and the wrap looping policy is used otherwise we use the clamp policy and every
    /// sample is retained. See `SampleLoopingPolicy` for details.
    pub optimize_loops: bool,
    /// Keyframe stripping related settings. See [`CompressionKeyframeStrippingSettings`]. Transform
    /// tracks only.
    pub keyframe_stripping: CompressionKeyframeStrippingSettings,
    /// These are optional metadata that can be added to compressed clips.
    pub metadata: CompressionMetadataSettings,
}

impl Default for CompressionSettings {
    /// `get_raw_compression_settings`: no compression is performed and samples are all retained
    /// with full precision.
    fn default() -> Self {
        Self {
            level: CompressionLevel::Low,
            rotation_format: RotationFormat::QuatfFull,
            translation_format: VectorFormat::Vector3fFull,
            scale_format: VectorFormat::Vector3fFull,
            scalar_format: ScalarFormat::ScalarfFull,
            transform_runtime_type: TransformRuntimeType::Automatic,
            enable_database_support: false,
            optimize_loops: false,
            keyframe_stripping: CompressionKeyframeStrippingSettings::default(),
            metadata: CompressionMetadataSettings::default(),
        }
    }
}

impl CompressionSettings {
    /// `get_raw_compression_settings`: returns raw compression settings. No compression is
    /// performed and samples are all retained with full precision.
    pub fn raw() -> Self {
        Self::default()
    }

    /// `get_default_compression_settings`: variable bit rates, automatic level, loop optimization
    /// and trivial key frame stripping.
    ///
    /// These are the recommended and default compression settings. They have been tested in a wide
    /// range of scenarios and perform best overall.
    pub fn default_settings() -> Self {
        Self {
            level: CompressionLevel::Automatic,
            rotation_format: RotationFormat::QuatfDropLargestVariable,
            translation_format: VectorFormat::Vector3fVariable,
            scale_format: VectorFormat::Vector3fVariable,
            scalar_format: ScalarFormat::ScalarfVariable,
            optimize_loops: true,
            keyframe_stripping: CompressionKeyframeStrippingSettings {
                strip_trivial: true,
                ..Default::default()
            },
            ..Self::default()
        }
    }

    /// Checks the keyframe stripping settings and their combination with the database settings.
    ///
    /// # Errors
    /// The reason the settings are not valid.
    pub fn is_valid(&self) -> Result<(), &'static str> {
        self.keyframe_stripping.is_valid()?;
        if self.keyframe_stripping.is_enabled() && self.enable_database_support {
            return Err("Cannot enable keyframe stripping with database support");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_by_prefix_as_in_cpp() {
        assert_eq!(
            CompressionLevel::from_name(b"lowest"),
            Some(CompressionLevel::Lowest),
            "lowest"
        );
        assert_eq!(
            CompressionLevel::from_name(b"low"),
            Some(CompressionLevel::Low),
            "low"
        );
        assert_eq!(
            CompressionLevel::from_name(b"highest"),
            Some(CompressionLevel::Highest),
            "highest"
        );
        assert_eq!(
            CompressionLevel::from_name(b"high"),
            Some(CompressionLevel::High),
            "high"
        );
        assert_eq!(
            TransformSpace::from_name(b"mesh"),
            Some(TransformSpace::Mesh),
            "mesh"
        );
        assert_eq!(
            TransformSpace::from_name(b"mesh_rotation"),
            Some(TransformSpace::MeshRotation),
            "mesh_rotation"
        );
        assert_eq!(TransformSpace::from_name(b"mesh_space"), None, "mesh_space");
        assert_eq!(
            rotation_format_from_name(b"Quat_128"),
            Some(RotationFormat::QuatfFull),
            "legacy"
        );
        assert_eq!(
            AdditiveClipFormat::from_name(b"Additive1"),
            Some(AdditiveClipFormat::Additive1),
            "additive1"
        );
    }
}
