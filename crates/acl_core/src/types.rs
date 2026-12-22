// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Enums of the compressed format. The values are serialized: they must match the C++ library.

/// Identifies a raw buffer type (`buffer_tag32`).
#[expect(
    clippy::enum_variant_names,
    reason = "the buffer tag names of the C++ library"
)]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferTag {
    /// Pre-2.0 format, no longer used.
    CompressedClip = 0xac10_ac10,
    /// A `compressed_tracks` buffer.
    CompressedTracks = 0xac11_ac11,
    /// A `compressed_database` buffer.
    CompressedDatabase = 0xac11_db01,
}

impl BufferTag {
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0xac10_ac10 => Some(Self::CompressedClip),
            0xac11_ac11 => Some(Self::CompressedTracks),
            0xac11_db01 => Some(Self::CompressedDatabase),
            _ => None,
        }
    }
}

/// Version of the compressed format (`compressed_tracks_version16`).
///
/// Aliases in the C++ enum (`v02_01_00 == v02_01_99_2`, `v02_02_00 == v02_02_99_2`) are constants here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompressedTracksVersion(pub u16);

impl CompressedTracksVersion {
    pub const ANY: Self = Self(0);
    pub const NONE: Self = Self(0xFFFF);
    pub const V02_00_00: Self = Self(7);
    pub const V02_01_99: Self = Self(8);
    pub const V02_01_99_1: Self = Self(9);
    pub const V02_01_99_2: Self = Self(10);
    pub const V02_01_00: Self = Self(10);
    pub const V02_02_99_0: Self = Self(11);
    pub const V02_02_99_1: Self = Self(12);
    pub const V02_02_99_2: Self = Self(13);
    pub const V02_02_00: Self = Self(13);
    pub const FIRST: Self = Self::V02_00_00;
    pub const LATEST: Self = Self::V02_02_00;
}

/// Compression algorithm (`algorithm_type8`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlgorithmType {
    UniformlySampled = 0,
}

/// Track type (`track_type8`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackType {
    Float1f = 0,
    Float2f = 1,
    Float3f = 2,
    Float4f = 3,
    Vector4f = 4,
    /// Rotation, translation, and 3D scale.
    Vqvf = 12,
    /// Rotation and translation, no scale.
    Vqf = 14,
    /// Rotation, translation, and uniform scale.
    Vqsf = 15,
}

impl TrackType {
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Float1f),
            1 => Some(Self::Float2f),
            2 => Some(Self::Float3f),
            3 => Some(Self::Float4f),
            4 => Some(Self::Vector4f),
            12 => Some(Self::Vqvf),
            14 => Some(Self::Vqf),
            15 => Some(Self::Vqsf),
            _ => None,
        }
    }

    /// `acl_impl::is_transform_track_type`
    pub const fn is_transform(self) -> bool {
        matches!(self, Self::Vqvf | Self::Vqf | Self::Vqsf)
    }

    /// Number of float components of a scalar track sample.
    pub const fn num_scalar_components(self) -> u32 {
        match self {
            Self::Float1f => 1,
            Self::Float2f => 2,
            Self::Float3f => 3,
            Self::Float4f | Self::Vector4f => 4,
            Self::Vqvf | Self::Vqf | Self::Vqsf => 0,
        }
    }
}

/// Rotation sub-track format (`rotation_format8`).
#[expect(
    clippy::enum_variant_names,
    reason = "the rotation format names of the C++ library"
)]
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationFormat {
    QuatfFull = 0,
    QuatfDropWFull = 2,
    QuatfDropWVariable = 3,
    QuatfDropLargestFull = 4,
    QuatfDropLargestVariable = 5,
}

impl RotationFormat {
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::QuatfFull),
            2 => Some(Self::QuatfDropWFull),
            3 => Some(Self::QuatfDropWVariable),
            4 => Some(Self::QuatfDropLargestFull),
            5 => Some(Self::QuatfDropLargestVariable),
            _ => None,
        }
    }

    pub const fn is_variable(self) -> bool {
        matches!(
            self,
            Self::QuatfDropWVariable | Self::QuatfDropLargestVariable
        )
    }

    pub const fn is_full_precision(self) -> bool {
        !self.is_variable()
    }

    pub const fn variant(self) -> RotationVariant {
        match self {
            Self::QuatfFull => RotationVariant::Quat,
            Self::QuatfDropWFull | Self::QuatfDropWVariable => RotationVariant::QuatDropW,
            Self::QuatfDropLargestFull | Self::QuatfDropLargestVariable => {
                RotationVariant::QuatDropLargest
            }
        }
    }

    pub const fn is_drop_largest(self) -> bool {
        matches!(
            self,
            Self::QuatfDropLargestFull | Self::QuatfDropLargestVariable
        )
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::QuatfFull => "quatf_full",
            Self::QuatfDropWFull => "quatf_drop_w_full",
            Self::QuatfDropWVariable => "quatf_drop_w_variable",
            Self::QuatfDropLargestFull => "quatf_drop_largest_full",
            Self::QuatfDropLargestVariable => "quatf_drop_largest_variable",
        }
    }
}

/// `rotation_variant8`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationVariant {
    Quat,
    QuatDropW,
    QuatDropLargest,
}

impl RotationVariant {
    /// `get_highest_variant_precision`
    pub const fn highest_precision(self) -> RotationFormat {
        match self {
            Self::Quat => RotationFormat::QuatfFull,
            Self::QuatDropW => RotationFormat::QuatfDropWFull,
            Self::QuatDropLargest => RotationFormat::QuatfDropLargestFull,
        }
    }
}

/// Translation and scale sub-track format (`vector_format8`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VectorFormat {
    Vector3fFull = 0,
    Vector3fVariable = 1,
}

impl VectorFormat {
    pub const fn from_u8(value: u8) -> Self {
        if value & 1 == 0 {
            Self::Vector3fFull
        } else {
            Self::Vector3fVariable
        }
    }

    pub const fn is_variable(self) -> bool {
        matches!(self, Self::Vector3fVariable)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Vector3fFull => "vector3f_full",
            Self::Vector3fVariable => "vector3f_variable",
        }
    }
}

/// How sample times past the last sample behave (`sample_looping_policy`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum SampleLoopingPolicy {
    /// Also known as non-looping.
    #[default]
    Clamp = 0,
    Wrap = 1,
    AsCompressed = 2,
}

/// How to round the interpolation alpha (`sample_rounding_policy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SampleRoundingPolicy {
    None = 0,
    Floor = 1,
    Ceil = 2,
    Nearest = 3,
    PerTrack = 4,
}

impl SampleRoundingPolicy {
    pub const fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Floor,
            2 => Self::Ceil,
            3 => Self::Nearest,
            4 => Self::PerTrack,
            _ => Self::None,
        }
    }
}

/// `k_invalid_track_index`
pub const INVALID_TRACK_INDEX: u32 = 0xFFFF_FFFF;

/// What quality tier a keyframe belongs to (`quality_tier`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[expect(
    clippy::enum_variant_names,
    reason = "the names of the C++ enum: highest_importance, medium_importance, lowest_importance"
)]
#[repr(u8)]
pub enum QualityTier {
    /// The keyframes that stay in the compressed tracks: they can be used to interpolate without
    /// the database.
    HighestImportance = 0,
    /// The keyframes in the database that contribute the most to the quality.
    MediumImportance = 1,
    /// The keyframes in the database that contribute the least to the quality.
    LowestImportance = 2,
}

impl QualityTier {
    /// The index of a database tier (`uint32_t(tier) - 1`): 0 for the medium tier, 1 for the
    /// lowest tier, `None` for the highest tier, which lives in the compressed tracks.
    #[inline]
    pub const fn database_tier_index(self) -> Option<usize> {
        match self {
            Self::HighestImportance => None,
            Self::MediumImportance => Some(0),
            Self::LowestImportance => Some(1),
        }
    }
}

/// `k_num_quality_tiers`
pub const NUM_QUALITY_TIERS: usize = 3;

/// `k_num_database_tiers`: the medium and lowest tiers.
pub const NUM_DATABASE_TIERS: usize = 2;
