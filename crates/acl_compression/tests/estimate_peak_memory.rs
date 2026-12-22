// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Port of `tests/sources/compression/test_estimate_peak_memory.cpp`.
//!
//! The C++ test measures the peak of the allocations of compression with an allocator that it
//! gives to compression. Rust compression uses the global allocator: this test crate installs a
//! global allocator that counts the live bytes of each thread, thus the tests can run in parallel.
//!
//! The C++ test of the legacy error metric (`vqvf_matrix3x4f_transform_error_metric`, deprecated
//! in C++) is not ported: Rust compression does not have the legacy error metrics.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
#![expect(
    clippy::cast_precision_loss,
    reason = "the sample values and the ratio of the estimate are small"
)]
#![expect(
    clippy::suboptimal_flops,
    reason = "the samples follow the C++ test, and the port never fuses multiply-adds"
)]
#![expect(
    unsafe_code,
    reason = "the global allocator that measures the peak memory usage forwards to the system allocator"
)]

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;
use std::thread::AccessError;

use acl_compression::{
    AdditiveClipFormat, CompressionKeyframeStrippingSettings, CompressionLevel,
    CompressionMemoryDesc, CompressionSettings, Track, TrackArray, TrackDescScalar,
    TrackDescTransform, TrackSamples, TransformBase, TransformRuntimeType, TransformSpace,
    UNKNOWN_HIERARCHY_DEPTH, compress_track_list, compress_track_list_with_base,
    estimate_compression_peak_memory_usage, estimate_compression_peak_memory_usage_from_desc,
    estimate_compression_peak_memory_usage_with_base,
};
use acl_core::math::{Quatf, Vector4f, Vqf, Vqsf, Vqvf};
use acl_core::{RotationFormat, TrackType, VectorFormat};

// An allocator that measures the peak of the sum of the live allocation sizes of each thread.
// The peak does not include the allocations that were live when `reset_peak` was called.
struct PeakAllocator;

thread_local! {
    static SIZE: Cell<isize> = const { Cell::new(0) };
    static PEAK_SIZE: Cell<isize> = const { Cell::new(0) };
}

fn add_size(size: usize) {
    let _: Result<(), AccessError> = SIZE.try_with(|current| {
        let new_size = current.get().wrapping_add_unsigned(size);
        current.set(new_size);
        let _: Result<(), AccessError> =
            PEAK_SIZE.try_with(|peak| peak.set(peak.get().max(new_size)));
    });
}

fn remove_size(size: usize) {
    // A thread can free what another thread allocated: the counter of a thread can be negative
    let _: Result<(), AccessError> =
        SIZE.try_with(|current| current.set(current.get().wrapping_sub_unsigned(size)));
}

// SAFETY: each function forwards to the system allocator with the same arguments
unsafe impl GlobalAlloc for PeakAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        add_size(layout.size());
        // SAFETY: the caller upholds the contract of `GlobalAlloc::alloc`
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        add_size(layout.size());
        // SAFETY: the caller upholds the contract of `GlobalAlloc::alloc_zeroed`
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        remove_size(layout.size());
        // SAFETY: the caller upholds the contract of `GlobalAlloc::dealloc`
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // The old and the new block are live together while the data moves
        add_size(new_size);
        remove_size(layout.size());
        // SAFETY: the caller upholds the contract of `GlobalAlloc::realloc`
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: PeakAllocator = PeakAllocator;

/// The live bytes of this thread when the measure starts.
fn reset_peak() -> isize {
    let size = SIZE.with(Cell::get);
    PEAK_SIZE.with(|peak| peak.set(size));
    size
}

/// The peak of the live bytes of this thread since [`reset_peak`], without the bytes that were live
/// when it was called.
fn peak_size(base_size: isize) -> usize {
    (PEAK_SIZE.with(Cell::get) - base_size).unsigned_abs()
}

const SAMPLE_RATE: f32 = 30.0;

// The hierarchy is a binary tree
fn make_desc(transform_index: u32) -> TrackDescTransform {
    TrackDescTransform {
        output_index: transform_index,
        parent_index: if transform_index == 0 {
            u32::MAX
        } else {
            (transform_index - 1) / 2
        },
        precision: 0.001,
        shell_distance: 3.0,
        ..TrackDescTransform::default()
    }
}

/// `rtm::quat_from_euler`
fn quat_from_euler(pitch: f32, yaw: f32, roll: f32) -> Quatf {
    let (sp, cp) = (pitch * 0.5).sin_cos();
    let (sy, cy) = (yaw * 0.5).sin_cos();
    let (sr, cr) = (roll * 0.5).sin_cos();
    Quatf::new(
        cr * sp * sy - sr * cp * cy,
        -cr * sp * cy - sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )
}

// Each sub-track of each transform is animated, this gives the largest peak memory usage
fn get_sample(transform_index: u32, sample_index: u32) -> Vqvf {
    let time = sample_index as f32 / SAMPLE_RATE;
    let offset = transform_index as f32 * 0.37;
    let rotation = quat_from_euler(
        (time + offset).sin(),
        0.5 * (time * 1.3 + offset).cos(),
        0.2 + 0.1 * time,
    );
    let translation = Vector4f::new(
        1.0 + (time * 2.0 + offset).sin(),
        offset * time,
        2.0 * (time + offset).cos(),
        0.0,
    );
    let scale = Vector4f::new(
        1.0 + 0.2 * (time + offset).sin(),
        0.9 + 0.1 * time,
        1.1 + 0.3 * (time * 0.7 + offset).cos(),
        0.0,
    );
    Vqvf {
        rotation,
        translation,
        scale,
    }
}

// The shapes of the clips: few or many transforms, one segment or many segments.
// When the clip loops, its last sample is equal to its first sample.
#[derive(Clone, Copy)]
struct ClipShape {
    num_transforms: u32,
    num_samples: u32,
    is_looping: bool,
}

const fn shape(num_transforms: u32, num_samples: u32, is_looping: bool) -> ClipShape {
    ClipShape {
        num_transforms,
        num_samples,
        is_looping,
    }
}

const CLIP_SHAPES: [ClipShape; 7] = [
    shape(1, 1, false),
    shape(3, 2, false),
    shape(24, 17, false),
    shape(16, 31, false),
    shape(16, 32, false), // Two segments of 16 samples
    shape(16, 32, true),  // The looping optimization removes a sample: one segment of 31 samples
    shape(8, 100, false),
];

// A smaller set of shapes for the variants of the settings and of the clip: one sample, two
// samples, and two segments. Each variant is a separate test, thus the tests can run in parallel.
const VARIANT_CLIP_SHAPES: [ClipShape; 3] =
    [shape(1, 1, false), shape(3, 2, false), shape(16, 32, false)];

#[derive(Clone, Copy)]
enum Kind {
    Vqv,
    Vq,
    Vqs,
}

fn make_clip(clip_shape: ClipShape, kind: Kind) -> TrackArray {
    let tracks = (0..clip_shape.num_transforms)
        .map(|transform_index| {
            let samples: Vec<Vqvf> = (0..clip_shape.num_samples)
                .map(|sample_index| {
                    let is_last_sample = sample_index == clip_shape.num_samples - 1;
                    let clip_sample_index = if clip_shape.is_looping && is_last_sample {
                        0
                    } else {
                        sample_index
                    };
                    get_sample(transform_index, clip_sample_index)
                })
                .collect();
            let samples = match kind {
                Kind::Vqv => TrackSamples::Vqv(samples),
                Kind::Vq => TrackSamples::Vq(
                    samples
                        .iter()
                        .map(|sample| Vqf {
                            rotation: sample.rotation,
                            translation: sample.translation,
                        })
                        .collect(),
                ),
                Kind::Vqs => TrackSamples::Vqs(
                    samples
                        .iter()
                        .map(|sample| {
                            Vqsf::new(sample.rotation, sample.translation, sample.scale.x())
                        })
                        .collect(),
                ),
            };
            let mut track = Track::new_transform(make_desc(transform_index), samples, SAMPLE_RATE);
            track.set_name("a track with a name");
            track
        })
        .collect();
    let mut track_list = TrackArray::from_tracks(tracks);
    track_list.set_name("a track list with a name");
    track_list
}

fn make_scalar_clip(num_tracks: u32, num_samples: u32) -> TrackArray {
    let tracks = (0..num_tracks)
        .map(|track_index| {
            let desc = TrackDescScalar {
                output_index: track_index,
                precision: 0.001,
            };
            let samples = (0..num_samples)
                .map(|sample_index| {
                    let translation = get_sample(track_index, sample_index).translation;
                    [translation.x(), translation.y(), translation.z()]
                })
                .collect();
            Track::new_scalar(desc, TrackSamples::Float3(samples), SAMPLE_RATE)
        })
        .collect();
    TrackArray::from_tracks(tracks)
}

// For a clip with only animated sub-tracks, the estimate must not be much larger than the peak.
// A small clip uses little memory, the fixed size of the estimate is larger than its peak.
// C++ allows twice the peak. The Rust bit rate search sizes its caches for the longest segment,
// where C++ sizes them for the largest number of samples of a segment (31): a clip of 32 samples
// that does not loop then uses less memory with its two segments of 16 samples than the clip that
// loops, whose looping optimization leaves one segment of 31 samples. The estimate cannot know
// which one it is, thus the ratio of Rust is larger.
const MAX_ESTIMATE_RATIO: f64 = 2.5;
const MAX_ESTIMATE_FIXED_SIZE: usize = 16 * 1024;

// The largest number of ancestors of a transform
fn find_max_depth(track_list: &TrackArray) -> u32 {
    let parent_index = |index: u32| {
        track_list
            .track(index)
            .transform_desc()
            .map_or(u32::MAX, |desc| desc.parent_index)
    };
    (0..track_list.num_tracks())
        .map(|track_index| {
            let mut depth = 0;
            let mut parent = parent_index(track_index);
            while parent != u32::MAX {
                depth += 1;
                parent = parent_index(parent);
            }
            depth
        })
        .max()
        .unwrap_or(0)
}

// A description of the track list without its hierarchy, as a caller can fill it before it loads
// the tracks
fn make_desc_without_hierarchy(
    track_list: &TrackArray,
    transform_base: Option<&TransformBase>,
) -> CompressionMemoryDesc {
    let mut desc = CompressionMemoryDesc {
        track_type: track_list.track_type(),
        num_tracks: track_list.num_tracks(),
        num_samples_per_track: track_list.num_samples_per_track(),
        total_name_length: track_list.name().len() as u32
            + track_list
                .tracks()
                .iter()
                .map(|track| track.name().len() as u32)
                .sum::<u32>(),
        ..CompressionMemoryDesc::default()
    };
    if track_list.track_type().is_transform() {
        desc.transform_space = track_list.transform_space();
    }
    if let Some(base) = transform_base
        && let Some(base_tracks) = base.tracks
    {
        desc.base_format = base.format;
        desc.num_base_tracks = base_tracks.num_tracks();
        desc.num_base_samples_per_track = base_tracks.num_samples_per_track();
    }
    desc
}

// Compresses and checks that the estimates are not smaller than the measured peak memory usage
fn check_estimate(
    track_list: &TrackArray,
    settings: &CompressionSettings,
    transform_base: Option<&TransformBase>,
    name: &str,
) {
    let estimate = transform_base.map_or_else(
        || estimate_compression_peak_memory_usage(track_list, settings),
        |base| estimate_compression_peak_memory_usage_with_base(track_list, settings, base),
    );

    // Without the hierarchy, the estimate uses a single chain of transforms
    let mut desc = make_desc_without_hierarchy(track_list, transform_base);
    let estimate_without_hierarchy =
        estimate_compression_peak_memory_usage_from_desc(&desc, settings);

    // With all the values of the track list, the estimate is equal to the estimate of the track list
    if track_list.track_type().is_transform() {
        desc.max_hierarchy_depth = find_max_depth(track_list);
    }
    let estimate_with_hierarchy = estimate_compression_peak_memory_usage_from_desc(&desc, settings);

    let base_size = reset_peak();
    let compressed_tracks = transform_base.map_or_else(
        || compress_track_list(track_list, settings),
        |base| compress_track_list_with_base(track_list, settings, *base),
    );
    let peak = peak_size(base_size);
    assert!(compressed_tracks.is_ok(), "{name}: compression failed");
    drop(compressed_tracks);

    let info = format!(
        "{name}: {} tracks, {} samples, estimate {estimate}, estimate without hierarchy {estimate_without_hierarchy}, peak {peak}",
        track_list.num_tracks(),
        track_list.num_samples_per_track()
    );
    if std::env::var_os("ACL_PRINT_ESTIMATES").is_some() {
        println!("{info}");
    }
    assert!(estimate >= peak, "{info}");
    assert!(
        estimate as f64 <= peak as f64 * MAX_ESTIMATE_RATIO + MAX_ESTIMATE_FIXED_SIZE as f64,
        "{info}"
    );
    assert!(estimate_without_hierarchy >= estimate, "{info}");
    assert_eq!(estimate_with_hierarchy, estimate, "{info}");
}

// The compression level changes how many bit rates the search tries, not the size of its buffers.
// The lowest level keeps the test fast.
fn transform_settings() -> CompressionSettings {
    CompressionSettings {
        level: CompressionLevel::Lowest,
        ..CompressionSettings::default_settings()
    }
}

// Compresses a VQV clip of each shape with the settings
fn check_vqv_estimates(shapes: &[ClipShape], settings: &CompressionSettings, name: &str) {
    for &clip_shape in shapes {
        let vqv_tracks = make_clip(clip_shape, Kind::Vqv);
        check_estimate(&vqv_tracks, settings, None, name);
    }
}

#[test]
fn estimate_transform_compression() {
    check_vqv_estimates(&CLIP_SHAPES, &transform_settings(), "default");

    // A clip with a zero scale exercises the clamped buffers of the bit rate search
    let mut zero_scale_tracks = make_clip(shape(16, 32, false), Kind::Vqv);
    if let Some(samples) = zero_scale_tracks.track_mut(0).vqvf_samples_mut() {
        samples[0].scale = Vector4f::zero();
    }
    let mut settings = transform_settings();
    check_estimate(&zero_scale_tracks, &settings, None, "zero scale");
    settings.transform_runtime_type = TransformRuntimeType::Matrix3x4f;
    check_estimate(&zero_scale_tracks, &settings, None, "zero scale matrix3x4f");
}

#[test]
fn estimate_transform_compression_full_precision() {
    // Full precision formats do not split the clip into segments
    let settings = CompressionSettings {
        rotation_format: RotationFormat::QuatfFull,
        translation_format: VectorFormat::Vector3fFull,
        scale_format: VectorFormat::Vector3fFull,
        keyframe_stripping: CompressionKeyframeStrippingSettings::default(),
        ..transform_settings()
    };
    check_vqv_estimates(&VARIANT_CLIP_SHAPES, &settings, "full precision");
}

#[test]
fn estimate_transform_compression_database() {
    let settings = CompressionSettings {
        enable_database_support: true,
        keyframe_stripping: CompressionKeyframeStrippingSettings::default(),
        ..transform_settings()
    };
    check_vqv_estimates(&VARIANT_CLIP_SHAPES, &settings, "database");
}

#[test]
fn estimate_transform_compression_metadata() {
    let mut settings = transform_settings();
    settings.metadata.include_track_list_name = true;
    settings.metadata.include_track_names = true;
    settings.metadata.include_parent_track_indices = true;
    settings.metadata.include_track_descriptions = true;
    settings.metadata.include_contributing_error = true;
    check_vqv_estimates(&VARIANT_CLIP_SHAPES, &settings, "metadata");
}

#[test]
fn estimate_transform_compression_matrix3x4f() {
    let settings = CompressionSettings {
        transform_runtime_type: TransformRuntimeType::Matrix3x4f,
        ..transform_settings()
    };
    check_vqv_estimates(&VARIANT_CLIP_SHAPES, &settings, "matrix3x4f");
}

#[test]
fn estimate_transform_compression_vqmf() {
    let settings = CompressionSettings {
        transform_runtime_type: TransformRuntimeType::Vqmf,
        ..transform_settings()
    };
    check_vqv_estimates(&VARIANT_CLIP_SHAPES, &settings, "vqmf");
}

#[test]
fn estimate_vqf_compression() {
    let settings = transform_settings();
    for clip_shape in VARIANT_CLIP_SHAPES {
        check_estimate(&make_clip(clip_shape, Kind::Vq), &settings, None, "vqf");
    }
}

#[test]
fn estimate_vqsf_compression() {
    let settings = transform_settings();
    for clip_shape in VARIANT_CLIP_SHAPES {
        check_estimate(&make_clip(clip_shape, Kind::Vqs), &settings, None, "vqsf");
    }
}

#[test]
fn estimate_additive_transform_compression() {
    let settings = transform_settings();
    for clip_shape in VARIANT_CLIP_SHAPES {
        let vqv_tracks = make_clip(clip_shape, Kind::Vqv);
        // A base with a different number of samples
        let base_shape = shape(clip_shape.num_transforms, clip_shape.num_samples + 5, false);
        let base_tracks = make_clip(base_shape, Kind::Vqv);
        let transform_base = TransformBase {
            format: AdditiveClipFormat::Additive1,
            tracks: Some(&base_tracks),
            adapter: None,
        };
        check_estimate(
            &vqv_tracks,
            &settings,
            Some(&transform_base),
            "additive1 base",
        );
    }
}

#[test]
fn estimate_transform_compression_mesh_space() {
    let settings = transform_settings();
    for clip_shape in VARIANT_CLIP_SHAPES {
        let mut mesh_tracks = make_clip(clip_shape, Kind::Vqv);
        mesh_tracks.set_transform_space(TransformSpace::Mesh);
        check_estimate(&mesh_tracks, &settings, None, "mesh space");
    }
}

#[test]
fn estimate_scalar_compression() {
    let settings = CompressionSettings::default_settings();
    for clip_shape in CLIP_SHAPES {
        let track_list = make_scalar_clip(clip_shape.num_transforms, clip_shape.num_samples);
        check_estimate(&track_list, &settings, None, "float3f");
    }
}

#[test]
fn estimate_compression_without_data() {
    let settings = CompressionSettings::default_settings();

    // An empty track list uses little memory
    let empty_estimate = estimate_compression_peak_memory_usage(&TrackArray::default(), &settings);
    assert!(empty_estimate > 0);
    assert!(empty_estimate < 16 * 1024);

    // Scalar tracks have no base
    let scalar_tracks = make_scalar_clip(2, 10);
    assert_eq!(
        estimate_compression_peak_memory_usage_with_base(
            &scalar_tracks,
            &settings,
            &TransformBase::default()
        ),
        0
    );

    // More samples need more memory
    let short_tracks = make_clip(shape(10, 10, false), Kind::Vqv);
    let long_tracks = make_clip(shape(10, 1000, false), Kind::Vqv);
    assert!(
        estimate_compression_peak_memory_usage(&short_tracks, &settings)
            < estimate_compression_peak_memory_usage(&long_tracks, &settings)
    );

    // A description without tracks uses little memory
    let empty_desc_estimate = estimate_compression_peak_memory_usage_from_desc(
        &CompressionMemoryDesc::default(),
        &settings,
    );
    assert!(empty_desc_estimate > 0);
    assert!(empty_desc_estimate < 16 * 1024);

    // A smaller depth gives a smaller estimate, a depth larger than the number of transforms is a
    // single chain
    let mut desc = CompressionMemoryDesc {
        num_tracks: 200,
        num_samples_per_track: 30,
        ..CompressionMemoryDesc::default()
    };
    let unknown_depth_estimate = estimate_compression_peak_memory_usage_from_desc(&desc, &settings);
    desc.max_hierarchy_depth = 10;
    assert!(
        estimate_compression_peak_memory_usage_from_desc(&desc, &settings) < unknown_depth_estimate
    );
    desc.max_hierarchy_depth = 1000;
    assert_eq!(
        estimate_compression_peak_memory_usage_from_desc(&desc, &settings),
        unknown_depth_estimate
    );

    // Scalar tracks do not use the hierarchy
    desc.track_type = TrackType::Float3f;
    let scalar_estimate = estimate_compression_peak_memory_usage_from_desc(&desc, &settings);
    desc.max_hierarchy_depth = UNKNOWN_HIERARCHY_DEPTH;
    assert_eq!(
        estimate_compression_peak_memory_usage_from_desc(&desc, &settings),
        scalar_estimate
    );
}
