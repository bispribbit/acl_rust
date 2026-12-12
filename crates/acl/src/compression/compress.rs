//! `compress_track_list`: port of `acl/compression/compress.h` and `impl/compress.impl.h`.

use super::scalar::compress_scalar_track_list;
use super::settings::CompressionSettings;
use super::track_array::TrackArray;

/// Why a compression failed (`error_result`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressError {
    /// The track list is invalid; the message is the C++ one.
    InvalidTrackList(&'static str),
    /// Some samples are not finite.
    NonFiniteSamples,
    /// The settings are invalid; the message is the C++ one.
    InvalidSettings(&'static str),
    /// The transform compression is not ported yet.
    Unsupported,
}

impl core::fmt::Display for CompressError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidTrackList(message) | Self::InvalidSettings(message) => {
                f.write_str(message)
            }
            Self::NonFiniteSamples => f.write_str("Some samples are not finite"),
            Self::Unsupported => f.write_str("Transform compression is not supported yet"),
        }
    }
}

impl core::error::Error for CompressError {}

/// `compress_track_list`: compresses raw tracks into the bytes of `compressed_tracks`.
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
        return Err(CompressError::Unsupported);
    }
    compress_scalar_track_list(track_list, settings)
}
