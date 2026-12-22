// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! `compress_track_list`: port of `acl/compression/compress.h` and `impl/compress.impl.h`.

use super::compress_transform::compress_transform_track_list;
use super::metric::TransformBase;
use super::scalar::compress_scalar_track_list;
use super::settings::CompressionSettings;
use super::track_array::TrackArray;
use alloc::vec::Vec;

/// Why a compression failed (`error_result`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressError {
    /// The track list is invalid; the message is the C++ one.
    InvalidTrackList(&'static str),
    /// Some samples are not finite.
    NonFiniteSamples,
    /// The settings are invalid; the message is the C++ one.
    InvalidSettings(&'static str),
    /// The `custom` transform runtime type: Rust compression has no custom transform adapters.
    Unsupported,
}

impl core::fmt::Display for CompressError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidTrackList(message) | Self::InvalidSettings(message) => {
                f.write_str(message)
            }
            Self::NonFiniteSamples => f.write_str("Some samples are not finite"),
            Self::Unsupported => f.write_str("The custom transform runtime type is not supported"),
        }
    }
}

impl core::error::Error for CompressError {}

/// `compress_track_list`: compresses raw tracks with uniform sampling into the bytes of
/// `compressed_tracks`.
///
/// This compression algorithm is the simplest by far and as such it offers the fastest compression
/// and decompression. Every sample is retained, unless the settings strip keyframes or optimize
/// loops, and every track has the same number of samples playing back at the same sample rate. This
/// means that when we sample at a particular time within the clip, we can trivially calculate the
/// offsets required to read the desired data. All the data is sorted in order to ensure all reads
/// are as contiguous as possible for optimal cache locality during decompression.
///
/// Compression measures the error of transform tracks in their transform space, see
/// [`TrackArray::transform_space`].
///
/// # Errors
/// When the track list or settings are invalid, or when some samples are not finite.
pub fn compress_track_list(
    track_list: &TrackArray,
    settings: &CompressionSettings,
) -> Result<Vec<u8>, CompressError> {
    track_list
        .is_valid()
        .map_err(CompressError::InvalidTrackList)?;
    if !track_list.is_empty() && track_list.track_type().is_transform() {
        return compress_transform_track_list(track_list, settings, TransformBase::default());
    }
    compress_scalar_track_list(track_list, settings)
}

/// `compress_track_list` with a `transform_base_desc_t`: compresses transform tracks with the base
/// of an additive clip, or a clip in mesh space.
///
/// Compression combines each sample with the base, in the transform space of the track array (see
/// [`TrackArray::transform_space`]), then it measures the error in object space. See
/// [`TransformBase`]. [`compress_track_list`] compresses transform tracks without a base.
///
/// # Errors
/// When the track list, the base or the settings are invalid, or when some samples are not finite.
pub fn compress_track_list_with_base(
    track_list: &TrackArray,
    settings: &CompressionSettings,
    transform_base: TransformBase,
) -> Result<Vec<u8>, CompressError> {
    track_list
        .is_valid()
        .map_err(CompressError::InvalidTrackList)?;
    if !track_list.is_empty() && !track_list.track_type().is_transform() {
        return Err(CompressError::InvalidTrackList("Expected transform tracks"));
    }
    transform_base
        .is_valid(track_list.transform_space())
        .map_err(CompressError::InvalidTrackList)?;
    compress_transform_track_list(track_list, settings, transform_base)
}

/// `convert_track_list(track_array, compressed_tracks)`: lossless compression that keeps the
/// names, parents and descriptions, thus the tracks convert back to raw tracks.
///
/// # Errors
/// When the track list is invalid or when some samples are not finite.
pub fn convert_track_list(track_list: &TrackArray) -> Result<Vec<u8>, CompressError> {
    let mut settings = CompressionSettings::default();
    // C++ uses the legacy `vqvf` error metric in the local space and the `vqvf` runtime type
    // otherwise: neither changes lossless compression.
    settings.metadata.include_track_list_name = true;
    settings.metadata.include_track_names = true;
    settings.metadata.include_parent_track_indices = true;
    settings.metadata.include_track_descriptions = true;
    compress_track_list(track_list, &settings)
}
