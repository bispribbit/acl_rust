// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Compression: the raw tracks and settings to compress (`acl/compression`), and the reading and
//! writing of raw clips in the SJSON format (`acl/io`).
//!
//! Compression runs on a development machine, ahead of time: it needs `std`.
#![expect(
    unsafe_code,
    reason = "SIMD intrinsics and raw-pointer reads, as in the C++ library"
)]
#![no_std]

extern crate alloc;
extern crate std;

mod bit_rate_permutations;
mod clip_context;
mod compress;
mod compress_transform;
pub mod convert;
pub mod database;
pub mod estimate_peak_memory;
pub mod io;
mod metadata;
mod metric;
mod pre_process;
mod quantize;
mod rtm;
mod scalar;
pub mod settings;
mod topology;
pub mod track;
pub mod track_array;
mod track_error;
mod transform_passes;

pub use clip_context::convert_pose_to_space;
pub use compress::{
    CompressError, compress_track_list, compress_track_list_with_base, convert_track_list,
};
pub use convert::{ConvertError, convert_to_track_array};
pub use database::{
    DatabaseBuild, SplitDatabase, build_database, split_database_bulk_data,
    strip_database_quality_tier,
};
pub use estimate_peak_memory::{
    CompressionMemoryDesc, UNKNOWN_HIERARCHY_DEPTH, estimate_compression_peak_memory_usage,
    estimate_compression_peak_memory_usage_from_desc,
    estimate_compression_peak_memory_usage_with_base,
};
pub use metric::{
    TransformBase, TransformBaseAdapter, apply_additive_to_base, convert_to_additive0,
    convert_to_additive1, convert_to_relative,
};
pub use pre_process::{
    PreProcessActions, PreProcessPrecisionPolicy, PreProcessSettings, pre_process_track_list,
};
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
pub use track_error::{TrackError, calculate_compression_error};
