//! Compression: the raw tracks and settings to compress (`acl/compression`).

mod bit_rate_permutations;
mod clip_context;
mod compress;
mod compress_transform;
pub mod convert;
mod metadata;
mod metric;
mod quantize;
mod rtm;
mod scalar;
pub mod settings;
mod topology;
pub mod track;
pub mod track_array;
mod transform_passes;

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
