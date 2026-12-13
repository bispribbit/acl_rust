//! The [`AclClip`] asset and its loader.

use core::fmt;

use acl::core::{AlignedBuffer, CompressedTracks, CompressedTracksError, SampleLoopingPolicy};
use acl::decompression::{
    AllFeaturesDecompressionSettings, DecompressionContext, DefaultTransformDecompressionSettings,
    InitializeError,
};
use bevy::asset::io::Reader;
use bevy::asset::{Asset, AssetLoader, LoadContext};
use bevy::reflect::TypePath;

/// A compressed transform clip: the bytes of an ACL `compressed_tracks`.
///
/// The bytes are validated once, when the clip is created: the hash matches, the tracks are
/// transform tracks, and `acl` can decompress them. Clips in the default formats (variable bit
/// rates) decompress with [`DefaultTransformDecompressionSettings`], the fast path; others with
/// [`AllFeaturesDecompressionSettings`].
#[derive(Asset, TypePath, Clone)]
pub struct AclClip {
    buffer: AlignedBuffer,
    uses_default_settings: bool,
}

impl fmt::Debug for AclClip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AclClip")
            .field("tracks", &self.tracks())
            .finish()
    }
}

/// Why bytes are not a clip that [`AclClip`] can play.
#[derive(Debug)]
pub enum AclClipError {
    /// The asset could not be read.
    Io(std::io::Error),
    /// The bytes are not a valid ACL `compressed_tracks`.
    Invalid(CompressedTracksError),
    /// The tracks are scalar tracks, not transform tracks.
    NotTransformTracks,
    /// `acl` cannot decompress the clip, for example because it uses a database.
    Unsupported(InitializeError),
}

impl fmt::Display for AclClipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "could not read the ACL clip: {error}"),
            Self::Invalid(error) => write!(f, "invalid ACL clip: {error}"),
            Self::NotTransformTracks => f.write_str("the ACL clip does not hold transform tracks"),
            Self::Unsupported(error) => write!(f, "unsupported ACL clip: {error}"),
        }
    }
}

impl core::error::Error for AclClipError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Invalid(error) => Some(error),
            Self::NotTransformTracks => None,
            Self::Unsupported(error) => Some(error),
        }
    }
}

impl From<std::io::Error> for AclClipError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl AclClip {
    /// Copies the bytes of a compressed `.acl` file into an aligned buffer and validates them.
    ///
    /// # Errors
    /// When the bytes are not valid compressed transform tracks that the default transform
    /// decompression settings support.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AclClipError> {
        let buffer = AlignedBuffer::from_bytes(bytes);
        let tracks =
            CompressedTracks::new(buffer.as_bytes(), true).map_err(AclClipError::Invalid)?;
        if !tracks.track_type().is_transform() {
            return Err(AclClipError::NotTransformTracks);
        }
        let uses_default_settings =
            DecompressionContext::<DefaultTransformDecompressionSettings>::new()
                .initialize(tracks)
                .is_ok();
        if !uses_default_settings {
            DecompressionContext::<AllFeaturesDecompressionSettings>::new()
                .initialize(tracks)
                .map_err(AclClipError::Unsupported)?;
        }
        Ok(Self {
            buffer,
            uses_default_settings,
        })
    }

    /// The compressed tracks, to decompress them with `acl` directly.
    pub fn tracks(&self) -> CompressedTracks<'_> {
        CompressedTracks::new(self.buffer.as_bytes(), false)
            .expect("the bytes were validated when the clip was created")
    }

    /// Whether the clip uses the default formats, decompressed with
    /// [`DefaultTransformDecompressionSettings`]; otherwise [`AllFeaturesDecompressionSettings`].
    pub const fn uses_default_settings(&self) -> bool {
        self.uses_default_settings
    }

    /// The number of transform tracks.
    pub fn num_tracks(&self) -> u32 {
        self.tracks().num_tracks()
    }

    /// The duration in seconds with a looping policy: with [`SampleLoopingPolicy::Wrap`] the
    /// last sample blends back into the first.
    pub fn duration(&self, looping_policy: SampleLoopingPolicy) -> f32 {
        self.tracks().finite_duration(looping_policy)
    }

    /// The name of the clip, or an empty string when the clip has no metadata.
    pub fn name(&self) -> &str {
        self.tracks().name()
    }

    /// The name of a track, or an empty string when the clip has no track names.
    pub fn track_name(&self, track_index: u32) -> &str {
        self.tracks().track_name(track_index)
    }

    /// The parent of a track, or `None` for a root track or when the clip has no parent indices.
    pub fn parent_track_index(&self, track_index: u32) -> Option<u32> {
        let parent = self.tracks().parent_track_index(track_index);
        (parent != acl::core::INVALID_TRACK_INDEX).then_some(parent)
    }
}

/// Loads `.acl` files (compressed ACL transform tracks) as [`AclClip`] assets.
#[derive(Default, TypePath)]
pub struct AclClipLoader;

impl AssetLoader for AclClipLoader {
    type Asset = AclClip;
    type Settings = ();
    type Error = AclClipError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &(),
        _load_context: &mut LoadContext<'_>,
    ) -> Result<AclClip, AclClipError> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        AclClip::from_bytes(&bytes)
    }

    fn extensions(&self) -> &[&str] {
        &["acl"]
    }
}
