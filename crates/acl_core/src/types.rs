// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Enums of the compressed format. The values are serialized: they must match the C++ library.
//!
//! BE CAREFUL WHEN CHANGING VALUES IN THESE ENUMS: if you change a value, the compressed clips
//! will be invalid. If you do, bump the version ([`CompressedTracksVersion`]).

/// Identifies a raw buffer type (`buffer_tag32`).
#[expect(
    clippy::enum_variant_names,
    reason = "the buffer tag names of the C++ library"
)]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferTag {
    /// Identifies a `CompressedClip` buffer: pre-2.0 format, deprecated, no longer used.
    CompressedClip = 0xac10_ac10,
    /// A `compressed_tracks` buffer.
    CompressedTracks = 0xac11_ac11,
    /// A `compressed_database` buffer.
    CompressedDatabase = 0xac11_db01,
}

impl BufferTag {
    /// Returns the tag with this value, or `None` when it is unknown.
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
///
/// These values are used by serialization, do not change them once assigned. To add a new version,
/// create a new constant and follow the naming and numbering scheme: major, minor, patch version,
/// with two digits reserved for safety and future proofing. Keep the values sequential. The values
/// 0 to 6 belonged to the versions before ACL 2.0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompressedTracksVersion(pub u16);

impl CompressedTracksVersion {
    /// Special version identifier used when decompressing.
    /// This indicates that any version is supported by decompression and the code isn't optimized
    /// for any one version in particular.
    /// It is not a valid value for compressed tracks.
    pub const ANY: Self = Self(0);
    /// Special version identifier used when decompressing.
    /// This indicates that no version is supported by decompression. It is not a valid value for
    /// compressed tracks.
    pub const NONE: Self = Self(0xFFFF);
    /// ACL v2.0.0
    pub const V02_00_00: Self = Self(7);
    /// ACL v2.1.0-wip
    pub const V02_01_99: Self = Self(8);
    /// ACL v2.1.0-wip (removed constant thresholds in the track description, increased bit rates,
    /// remapped raw num bits to 31 in compressed tracks)
    pub const V02_01_99_1: Self = Self(9);
    /// ACL v2.1.0-wip (converted error contribution metadata)
    pub const V02_01_99_2: Self = Self(10);
    /// ACL v2.1.0
    pub const V02_01_00: Self = Self(10);
    /// ACL v2.2.0-wip (extended scalar sample support)
    pub const V02_02_99_0: Self = Self(11);
    /// ACL v2.2.0-wip (`vqf` and `vqsf` transform track types)
    pub const V02_02_99_1: Self = Self(12);
    /// ACL v2.2.0-wip (rotation formats that drop the largest component)
    pub const V02_02_99_2: Self = Self(13);
    /// ACL v2.2.0
    pub const V02_02_00: Self = Self(13);
    /// First version marker, this is equal to the first version supported: ACL 2.0.0.
    /// Versions prior to ACL 2.0 are not backwards compatible. It is used for range checks.
    pub const FIRST: Self = Self::V02_00_00;
    /// Always assigned to the latest version supported.
    pub const LATEST: Self = Self::V02_02_00;
}

/// Compression algorithm (`algorithm_type8`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlgorithmType {
    /// Every sample is at the same distance in time from the next one. This is the only supported
    /// algorithm.
    UniformlySampled = 0,
}

/// Track type (`track_type8`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackType {
    /// Scalar track, 1 float per sample.
    Float1f = 0,
    /// Scalar track, 2 floats per sample.
    Float2f = 1,
    /// Scalar track, 3 floats per sample.
    Float3f = 2,
    /// Scalar track, 4 floats per sample.
    Float4f = 3,
    /// Scalar track, 4 floats per sample.
    Vector4f = 4,
    /// Rotation, translation, and 3D scale.
    Vqvf = 12,
    /// Rotation and translation, no scale.
    Vqf = 14,
    /// Rotation, translation, and uniform scale.
    Vqsf = 15,
}

impl TrackType {
    /// Returns the track type with this value, or `None` when ACL does not support it.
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

    /// `acl_impl::is_transform_track_type`: returns true if the track type is a transform type that
    /// ACL supports: `vqvf`, `vqf`, or `vqsf`.
    pub const fn is_transform(self) -> bool {
        matches!(self, Self::Vqvf | Self::Vqf | Self::Vqsf)
    }

    /// Number of float components of a scalar track sample.
    /// Transform tracks return 0.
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
    /// Full precision quaternion, `[x, y, z, w]` stored with `f32`.
    QuatfFull = 0,
    /// Full precision quaternion, `[x, y, z]` stored with `f32` (w is dropped).
    QuatfDropWFull = 2,
    /// Quantized quaternion, `[x, y, z]` stored with `[N, N, N]` bits (w is dropped, same number of
    /// bits per component).
    QuatfDropWVariable = 3,
    /// Full precision quaternion, `[a, b, c]` stored with `f32` (the largest component of each
    /// sample is dropped).
    QuatfDropLargestFull = 4,
    /// Quantized quaternion, `[a, b, c]` stored with `[N, N, N]` bits (each segment drops the
    /// component whose smallest absolute value is the largest, same number of bits per component).
    QuatfDropLargestVariable = 5,
}

impl RotationFormat {
    /// Returns the format with this value, or `None` when it is not valid. 1 is reserved for a
    /// quantized quaternion with four components, which ACL does not implement.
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

    /// Returns true if the rotation format uses a variable bit rate.
    pub const fn is_variable(self) -> bool {
        matches!(
            self,
            Self::QuatfDropWVariable | Self::QuatfDropLargestVariable
        )
    }

    /// Returns true if the rotation format stores each component with `f32`.
    pub const fn is_full_precision(self) -> bool {
        !self.is_variable()
    }

    /// Returns the rotation variant of the rotation format.
    pub const fn variant(self) -> RotationVariant {
        match self {
            Self::QuatfFull => RotationVariant::Quat,
            Self::QuatfDropWFull | Self::QuatfDropWVariable => RotationVariant::QuatDropW,
            Self::QuatfDropLargestFull | Self::QuatfDropLargestVariable => {
                RotationVariant::QuatDropLargest
            }
        }
    }

    /// Returns true if the rotation format drops the largest component.
    pub const fn is_drop_largest(self) -> bool {
        matches!(
            self,
            Self::QuatfDropLargestFull | Self::QuatfDropLargestVariable
        )
    }

    /// Returns the name of the rotation format, as in the C++ library.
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

/// The representation of a rotation, without its precision (`rotation_variant8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationVariant {
    /// A quaternion with the four components `[x, y, z, w]`.
    Quat,
    /// A quaternion with the three components `[x, y, z]`, w is dropped.
    QuatDropW,
    /// A quaternion with three components, one component is dropped.
    QuatDropLargest,
}

impl RotationVariant {
    /// `get_highest_variant_precision`: returns the full precision rotation format of the
    /// rotation variant.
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
    /// Full precision vector, `[x, y, z]` stored with `f32`.
    Vector3fFull = 0,
    /// Quantized vector, `[x, y, z]` stored with `[N, N, N]` bits (same number of bits per
    /// component).
    Vector3fVariable = 1,
}

impl VectorFormat {
    /// Returns the format from its bit in the compressed header: only the low bit of `value`
    /// counts.
    pub const fn from_u8(value: u8) -> Self {
        if value & 1 == 0 {
            Self::Vector3fFull
        } else {
            Self::Vector3fVariable
        }
    }

    /// Returns true if the vector format uses a variable bit rate.
    pub const fn is_variable(self) -> bool {
        matches!(self, Self::Vector3fVariable)
    }

    /// Returns the name of the vector format, as in the C++ library.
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
    /// The sample time is clamped between `[0, clip duration]`, inclusive. Also known as
    /// non-looping.
    ///
    /// This means that clips that need to loop seamlessly require their last sample to match the
    /// first sample because we never interpolate between the last and first samples as we loop
    /// around. This is necessary because not all tracks can interpolate the last and first samples
    /// safely.
    ///
    /// For example, root motion is often stored as a translation delta from the start of the clip
    /// meaning we would interpolate values that can be very different. e.g. a walking character
    /// would have its root start at 0,0,0 and end at 100,0,0 (walking 100cm in the X axis).
    /// This makes it possible to extract the total root motion by sampling at the full duration of
    /// the clip and at 0 seconds while subtracting the two.
    ///
    /// This is the behavior of ACL v2.0 and earlier.
    #[default]
    Clamp = 0,
    /// The sample time wraps around the end of the clip meaning that the last and first samples can
    /// interpolate. This saves a tiny bit of memory by not requiring the last sample to match the
    /// first but it adds some complexity.
    ///
    /// This means that the duration of a clip depends on whether or not its playback is looping
    /// because looping clips have a missing sample: the first sample repeats. This means that
    /// sampling a clip at 0 seconds and at its full duration is equivalent and both will return the
    /// exact same sample values.
    Wrap = 1,
    /// The loop policy used will depend on what was determined at the time the clip was compressed.
    /// The resulting loop policy will be either clamp or wrap depending on whether the last sample
    /// matched the first or not for every sub-track.
    /// Can only be used when compressed data is involved.
    AsCompressed = 2,
}

/// How to round the interpolation alpha (`sample_rounding_policy`).
///
/// This dictates how interpolation samples are calculated based on the sample time. Do not change
/// these values: they are used to index into fixed sized buffers that may not accommodate all
/// values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SampleRoundingPolicy {
    /// If the sample time lies between two samples, both sample indices are returned and the
    /// interpolation alpha lies in between.
    None = 0,
    /// If the sample time lies between two samples, both sample indices are returned and the
    /// interpolation will be 0.0.
    ///
    /// Note that when this is used to sample a clip with a partially streamed database the sample
    /// returned is the same that would have been had the database been fully streamed in. Meaning
    /// that if we have 3 samples A, B, C and you sample between B and C, normally B would be
    /// returned. If B has been moved into the database and is missing, B will be reconstructed
    /// through interpolation.
    Floor = 1,
    /// If the sample time lies between two samples, both sample indices are returned and the
    /// interpolation will be 1.0.
    ///
    /// Note that when this is used to sample a clip with a partially streamed database the sample
    /// returned is the same that would have been had the database been fully streamed in. Meaning
    /// that if we have 3 samples A, B, C and you sample between A and B, normally B would be
    /// returned. If B has been moved into the database and is missing, B will be reconstructed
    /// through interpolation.
    Ceil = 2,
    /// If the sample time lies between two samples, both sample indices are returned and the
    /// interpolation will be 0.0 or 1.0 depending on which sample is nearest.
    ///
    /// Note that this behaves similarly to floor and ceil above when used with a partially streamed
    /// database.
    Nearest = 3,
    /// Specifies that the rounding policy must be queried for every track independently.
    ///
    /// Note that this feature can be enabled/disabled in the decompression settings
    /// (`is_per_track_rounding_supported`). Since this is a niche feature, the default settings
    /// disable it.
    ///
    /// WARNING: Using per track rounding may not behave as intended if a partially streamed
    /// database is used or if keyframes have been stripped. For performance reasons, unlike the
    /// modes above, only a single value will be interpolated: the one at the specified sample time.
    /// This means that if we have 3 samples A, B, C and you sample between B and C with `Floor`, if
    /// B has been moved to a database and is missing, B (interpolated) is not returned. Normally, A
    /// and C would be used to interpolate at the sample time specified as such we do not calculate
    /// where B lies. As a result of this, A would be returned unlike the behavior of `Floor` when
    /// used to sample all tracks. This is the behavior chosen by design.
    ///
    /// During decompression, samples are unpacked and interpolated before we know which track they
    /// belong to. As such, when the per track mode is used, we output 4 samples (instead of just
    /// the one we need), one for each possible mode above. Once we know which sample we need (among
    /// the 4), we can simply index with the rounding mode to grab it. This is very fast and the
    /// cost is largely hidden. Supporting the same behavior as the rounding modes above when a
    /// partially streamed in database is used would require us to interpolate 3 samples instead of
    /// 1 which would be a lot more expensive for rotation sub-tracks. It would also add a lot of
    /// code complexity. For those reasons, the behavior differs.
    PerTrack = 4,
}

impl SampleRoundingPolicy {
    /// Returns the policy with this value. An unknown value gives [`Self::None`].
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

/// `k_invalid_track_index`: we only support up to 4294967295 tracks. We reserve 4294967295 for the
/// invalid index.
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

/// `k_num_quality_tiers`: we only support 3 tiers.
pub const NUM_QUALITY_TIERS: usize = 3;

/// `k_num_database_tiers`: the medium and lowest tiers.
pub const NUM_DATABASE_TIERS: usize = 2;
