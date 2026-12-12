//! Compression: the raw tracks and settings to compress (`acl/compression`).

pub mod convert;
pub mod settings;
pub mod track;
pub mod track_array;

pub use convert::{ConvertError, convert_to_track_array};
pub use settings::{
    AdditiveClipFormat, CompressionDatabaseSettings, CompressionKeyframeStrippingSettings,
    CompressionLevel, CompressionMetadataSettings, CompressionSettings, ScalarFormat,
    TransformRuntimeType, TransformSpace,
};
pub use track::{
    ExtendedSample, SampleInterpolator, Track, TrackDesc, TrackDescScalar, TrackDescTransform,
    TrackInterpolator, TrackSamples,
};
pub use track_array::TrackArray;
