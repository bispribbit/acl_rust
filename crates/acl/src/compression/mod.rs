//! Compression: the raw tracks and settings to compress (`acl/compression`).

mod clip_context;
mod compress;
pub mod convert;
mod metadata;
mod metric;
mod rtm;
mod scalar;
mod topology;
mod transform_passes;
pub mod settings;
pub mod track;
pub mod track_array;

pub use compress::{CompressError, compress_track_list, convert_track_list};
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
