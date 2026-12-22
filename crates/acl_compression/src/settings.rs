// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Compression settings and the enums that the raw clip files name
//! (`compression_settings.h`, `compression_level.h`, `transform_space.h`, `additive_utils.h`).

use acl_core::types::{RotationFormat, VectorFormat};

/// How hard compression tries to find the smallest bit rates (`compression_level8`).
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
    /// Picks a level from the clip.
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ScalarFormat {
    /// Each component stored with float32.
    ScalarfFull = 0,
    /// Each component stored with N bits, N depends on the track precision.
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

/// The space of the samples of transform tracks (`transform_space_t`).
///
/// Compression measures the error in object space; the space does not change the compressed data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TransformSpace {
    /// Each transform is relative to its parent (forward kinematics).
    #[default]
    Local = 0,
    /// Each transform is in object space.
    Mesh = 1,
    /// Rotations are in object space, translations and scales are relative to the parent.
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

    /// `get_transform_space`: a name matches only when no other name character follows it.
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
    #[default]
    None = 0,
    Relative = 1,
    Additive0 = 2,
    Additive1 = 3,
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

/// The type of the transforms at runtime, which the error metric uses (`transform_runtime_type_t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TransformRuntimeType {
    Custom = 0,
    Vqf = 1,
    Vqsf = 2,
    Vqvf = 3,
    Vqmf = 4,
    Matrix3x4f = 5,
    /// Picks the runtime type from the track type.
    #[default]
    Automatic = 6,
}

/// Settings of the database (`compression_database_settings`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressionDatabaseSettings {
    pub medium_importance_tier_proportion: f32,
    pub low_importance_tier_proportion: f32,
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
    pub include_track_list_name: bool,
    pub include_track_names: bool,
    pub include_parent_track_indices: bool,
    pub include_track_descriptions: bool,
    pub include_contributing_error: bool,
}

/// Settings to remove whole key frames (`compression_keyframe_stripping_settings`).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct CompressionKeyframeStrippingSettings {
    /// The proportion of key frames to remove, in [0.0, 1.0].
    pub proportion: f32,
    /// Key frames whose removal adds less error than this are removed.
    pub threshold: f32,
    /// Removes the key frames that add no error.
    pub strip_trivial: bool,
}

impl CompressionKeyframeStrippingSettings {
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
    pub level: CompressionLevel,
    pub rotation_format: RotationFormat,
    pub translation_format: VectorFormat,
    pub scale_format: VectorFormat,
    pub scalar_format: ScalarFormat,
    pub transform_runtime_type: TransformRuntimeType,
    pub enable_database_support: bool,
    pub optimize_loops: bool,
    pub keyframe_stripping: CompressionKeyframeStrippingSettings,
    pub metadata: CompressionMetadataSettings,
}

impl Default for CompressionSettings {
    /// `get_raw_compression_settings`: full precision, no stripping.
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
    /// `get_raw_compression_settings`.
    pub fn raw() -> Self {
        Self::default()
    }

    /// `get_default_compression_settings`: variable bit rates, automatic level, loop optimization
    /// and trivial key frame stripping.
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
