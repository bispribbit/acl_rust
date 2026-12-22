// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Builds databases from small synthetic clips, then splits, strips and streams them, and
//! decompresses through them. `validate_database.cpp` of the C++ `acl_compressor` (ported in
//! `acl_tools`) runs the same checks on the regression clips.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]

use acl_compression::{
    CompressionDatabaseSettings, CompressionKeyframeStrippingSettings, CompressionLevel,
    CompressionSettings, Track, TrackArray, TrackDescTransform, TrackSamples, build_database,
    compress_track_list, split_database_bulk_data, strip_database_quality_tier,
};
use acl_core::math::transform::Vqvf;
use acl_core::math::{Quatf, Vector4f};
use acl_core::{
    AlignedBuffer, CompressedDatabase, CompressedTracks, INVALID_TRACK_INDEX, QualityTier,
    SampleRoundingPolicy,
};
use acl_decompression::database::{
    DatabaseContext, DatabaseStreamRequestResult, DatabaseStreamer, DebugDatabaseStreamer,
    NullDatabaseStreamer,
};
use acl_decompression::{
    AllFeaturesDecompressionSettings, AllFeaturesWithDatabaseDecompressionSettings,
    DecompressionContext, DecompressionSettings, InitializeError, PoseWriter,
};

const SAMPLE_RATE: f32 = 30.0;

type DbContext<'a> = DecompressionContext<'a, AllFeaturesWithDatabaseDecompressionSettings>;

/// A chain of animated bones: with 240 samples, the clip has several segments.
fn clip(num_bones: u32, num_samples: u32, phase: f32) -> TrackArray {
    let tracks = (0..num_bones)
        .map(|bone| {
            let desc = TrackDescTransform {
                output_index: bone,
                parent_index: bone.checked_sub(1).unwrap_or(INVALID_TRACK_INDEX),
                precision: 0.001,
                ..TrackDescTransform::default()
            };
            let samples = (0..num_samples)
                .map(|sample| {
                    let t = sample as f32 / SAMPLE_RATE + phase;
                    let b = bone as f32;
                    let (s, c) = (t * (1.0 + b) * 0.5).sin_cos();
                    Vqvf {
                        rotation: Quatf::new(s * 0.6, s * 0.8, 0.0, c),
                        translation: Vector4f::new(b, (t * 2.0).cos() * b, -t, 0.0),
                        scale: Vector4f::new(1.0 + t / 10.0, 1.0, 1.0, 0.0),
                    }
                })
                .collect();
            Track::new_transform(desc, TrackSamples::Vqv(samples), SAMPLE_RATE)
        })
        .collect();
    TrackArray::from_tracks(tracks)
}

/// Compresses with database support: the metadata holds the contributing error.
fn compress(list: &TrackArray) -> AlignedBuffer {
    let settings = CompressionSettings {
        level: CompressionLevel::Medium,
        enable_database_support: true,
        keyframe_stripping: CompressionKeyframeStrippingSettings::default(),
        ..CompressionSettings::default_settings()
    };
    let bytes = compress_track_list(list, &settings).expect("compression succeeds");
    AlignedBuffer::from_bytes(&bytes)
}

fn tracks(buffer: &AlignedBuffer) -> CompressedTracks<'_> {
    CompressedTracks::new(buffer.as_bytes(), true).expect("valid compressed tracks")
}

fn database(buffer: &AlignedBuffer) -> CompressedDatabase<'_> {
    CompressedDatabase::new(buffer.as_bytes(), true).expect("valid compressed database")
}

/// Every tier holds keyframes.
const fn db_settings(max_chunk_size: u32) -> CompressionDatabaseSettings {
    CompressionDatabaseSettings {
        medium_importance_tier_proportion: 0.3,
        low_importance_tier_proportion: 0.3,
        max_chunk_size,
    }
}

/// The decompressed poses at every sample and midpoint, with every rounding policy.
fn decompress<S: DecompressionSettings>(
    context: &mut DecompressionContext<'_, S>,
    tracks: &CompressedTracks<'_>,
) -> Vec<f32> {
    // Force a new seek: the database state might have changed since the last one
    context.seek(-1.0, SampleRoundingPolicy::PerTrack);
    let num_samples = tracks.num_samples_per_track();
    let num_times = 2 * (num_samples - 1) + 1;
    let duration = tracks.duration(acl_core::SampleLoopingPolicy::AsCompressed);
    let mut writer = PoseWriter::new(tracks.num_tracks());
    let mut values = Vec::new();
    for policy in [
        SampleRoundingPolicy::None,
        SampleRoundingPolicy::Floor,
        SampleRoundingPolicy::Ceil,
        SampleRoundingPolicy::Nearest,
    ] {
        for time_index in 0..num_times {
            context.seek(
                time_index as f32 / (num_times - 1) as f32 * duration,
                policy,
            );
            context.decompress_tracks(&mut writer);
            for ((rotation, translation), scale) in writer
                .rotations
                .iter()
                .zip(&writer.translations)
                .zip(&writer.scales)
            {
                values.extend(rotation.to_array());
                values.extend(translation.to_array());
                values.extend(scale.to_array());
            }
        }
    }
    values
}

fn max_difference(lhs: &[f32], rhs: &[f32]) -> f32 {
    assert_eq!(lhs.len(), rhs.len(), "same number of values");
    lhs.iter()
        .zip(rhs)
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0, f32::max)
}

struct Fixture {
    inputs: [AlignedBuffer; 2],
}

impl Fixture {
    fn new() -> Self {
        Self {
            inputs: [compress(&clip(8, 240, 0.0)), compress(&clip(4, 9, 0.5))],
        }
    }

    fn inputs(&self) -> [CompressedTracks<'_>; 2] {
        [tracks(&self.inputs[0]), tracks(&self.inputs[1])]
    }
}

#[test]
fn build_and_contains() {
    let fixture = Fixture::new();
    let inputs = fixture.inputs();
    let build = build_database(&db_settings(1024 * 1024), &inputs).expect("database builds");
    assert_eq!(build.tracks.len(), 2, "one clip per input");
    let db = database(&build.database);
    assert!(db.is_bulk_data_inline(), "bulk data is inline");
    assert_eq!(db.num_clips(), 2, "two clips");
    assert!(
        db.has_bulk_data(QualityTier::MediumImportance),
        "medium tier"
    );
    assert!(db.has_bulk_data(QualityTier::LowestImportance), "low tier");

    for (buffer, input) in build.tracks.iter().zip(inputs) {
        let db_tracks = tracks(buffer);
        assert!(db_tracks.has_database(), "bound to the database");
        assert!(db.contains(&db_tracks), "the database contains the clip");
        assert!(!db.contains(&input), "the input is not bound");
        assert!(
            db_tracks.size() < input.size(),
            "keyframes moved to the database"
        );
    }

    // A clip is bound once
    assert!(
        build_database(&db_settings(1024 * 1024), &[tracks(&build.tracks[0])]).is_err(),
        "already bound to a database"
    );

    // The contributing error is required
    let no_metadata = AlignedBuffer::from_bytes(
        &compress_track_list(&clip(4, 9, 0.0), &CompressionSettings::default_settings())
            .expect("compression succeeds"),
    );
    assert!(
        build_database(&db_settings(1024 * 1024), &[tracks(&no_metadata)]).is_err(),
        "no contributing error metadata"
    );
    assert!(
        build_database(&db_settings(1000), &inputs).is_err(),
        "invalid settings"
    );
}

#[test]
fn decompress_with_every_tier() {
    let fixture = Fixture::new();
    let inputs = fixture.inputs();
    let build = build_database(&db_settings(1024 * 1024), &inputs).expect("database builds");
    let db = database(&build.database);
    let mut db_context = DatabaseContext::new();
    assert!(db_context.initialize(db), "inline database");
    assert!(db_context.is_bound_to(&db), "bound");
    assert!(
        db_context.is_streamed_in(QualityTier::MediumImportance)
            && db_context.is_streamed_in(QualityTier::LowestImportance),
        "inline tiers are streamed in"
    );

    for (buffer, input) in build.tracks.iter().zip(inputs) {
        let db_tracks = tracks(buffer);
        let mut reference_context = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
        reference_context.initialize(input).expect("initializes");
        let reference = decompress(&mut reference_context, &input);

        let mut context = DbContext::new();
        context
            .initialize_with_database(db_tracks, &db_context)
            .expect("initializes");
        assert!(context.is_bound_to(&db_tracks), "bound to the clip");
        assert!(context.is_bound_to_database(&db), "bound to the database");
        let with_db = decompress(&mut context, &db_tracks);
        // Every keyframe is present: only the interpolation alpha is calculated differently
        assert!(
            max_difference(&reference, &with_db) < 1.0e-5,
            "all the tiers give the original keyframes"
        );

        // Without the database, the clip decompresses from its highest tier
        let mut no_db_context = DbContext::new();
        no_db_context.initialize(db_tracks).expect("initializes");
        let without_db = decompress(&mut no_db_context, &db_tracks);
        assert_ne!(without_db, with_db, "the lower tiers are missing");

        // Settings without database support refuse the clip
        let mut unsupported = DecompressionContext::<AllFeaturesDecompressionSettings>::new();
        assert_eq!(
            unsupported.initialize(db_tracks),
            Err(InitializeError::DatabaseNotSupported),
            "no database support"
        );

        // Relocation
        assert!(!context.relocated(db_tracks), "missing database");
        assert!(
            context.relocated_with_database(db_tracks, &db_context),
            "same database"
        );
    }

    // The clip of another database
    let other = build_database(&db_settings(1024 * 1024), &[inputs[1]]).expect("database builds");
    let mut context = DbContext::new();
    assert_eq!(
        context.initialize_with_database(tracks(&other.tracks[0]), &db_context),
        Err(InitializeError::NotContainedInDatabase),
        "the database does not contain the clip"
    );
    assert!(
        !db_context.relocated(database(&other.database)),
        "another database"
    );
    assert!(db_context.relocated(db), "same database");
}

#[test]
fn split_and_stream() {
    let fixture = Fixture::new();
    let inputs = fixture.inputs();
    // Small chunks: the tiers span several chunks
    let build = build_database(&db_settings(4 * 1024), &inputs).expect("database builds");
    let db = database(&build.database);

    let split = split_database_bulk_data(&db).expect("splits");
    let split_db = database(&split.database);
    assert!(!split_db.is_bulk_data_inline(), "bulk data is split");
    assert_eq!(
        split.bulk_data_medium.as_bytes(),
        db.bulk_data(QualityTier::MediumImportance)
            .expect("medium tier"),
        "medium bulk data"
    );
    assert_eq!(
        split.bulk_data_low.as_bytes(),
        db.bulk_data(QualityTier::LowestImportance)
            .expect("low tier"),
        "low bulk data"
    );
    assert!(
        split_database_bulk_data(&split_db).is_err(),
        "bulk data is not inline"
    );

    // The reference: every tier inline
    let mut inline_context = DatabaseContext::new();
    assert!(inline_context.initialize(db), "inline database");
    let db_tracks: Vec<CompressedTracks<'_>> = build.tracks.iter().map(tracks).collect();
    let all_tiers: Vec<Vec<f32>> = db_tracks
        .iter()
        .map(|clip| {
            let mut context = DbContext::new();
            context
                .initialize_with_database(*clip, &inline_context)
                .expect("initializes");
            decompress(&mut context, clip)
        })
        .collect();

    let medium_streamer = DebugDatabaseStreamer::new(split.bulk_data_medium.as_bytes());
    let low_streamer = DebugDatabaseStreamer::new(split.bulk_data_low.as_bytes());
    let mut db_context = DatabaseContext::new();
    assert!(
        db_context.initialize_with_streamers(split_db, &medium_streamer, &low_streamer),
        "streamed database"
    );
    let mut contexts: Vec<DbContext<'_>> = db_tracks
        .iter()
        .map(|clip| {
            let mut context = DbContext::new();
            context
                .initialize_with_database(*clip, &db_context)
                .expect("initializes");
            context
        })
        .collect();
    let decompress_all = |contexts: &mut [DbContext<'_>]| -> Vec<Vec<f32>> {
        contexts
            .iter_mut()
            .zip(&db_tracks)
            .map(|(context, clip)| decompress(context, clip))
            .collect()
    };

    let medium = QualityTier::MediumImportance;
    let low = QualityTier::LowestImportance;
    let num_medium_chunks = split_db.num_chunks(medium);
    let num_low_chunks = split_db.num_chunks(low);
    assert!(
        num_medium_chunks > 1 && num_low_chunks > 1,
        "several chunks: {num_medium_chunks} {num_low_chunks}"
    );

    assert!(!db_context.is_streamed_in(medium), "nothing streamed in");
    assert!(medium_streamer.bulk_data(medium).is_null(), "not allocated");
    let nothing = decompress_all(&mut contexts);

    // One chunk at a time
    assert_eq!(
        db_context.stream_in(medium, 1),
        DatabaseStreamRequestResult::Dispatched,
        "first chunk"
    );
    assert!(!medium_streamer.bulk_data(medium).is_null(), "allocated");
    assert!(!db_context.is_streamed_in(medium), "one chunk is in");
    assert!(!db_context.is_streaming(medium), "synchronous streamer");
    assert_eq!(
        db_context.stream_in(medium, u32::MAX),
        DatabaseStreamRequestResult::Dispatched,
        "the other chunks"
    );
    assert!(db_context.is_streamed_in(medium), "every chunk is in");
    assert_eq!(
        db_context.stream_in(medium, u32::MAX),
        DatabaseStreamRequestResult::Done,
        "nothing left to stream"
    );
    let medium_only = decompress_all(&mut contexts);
    assert_ne!(medium_only, nothing, "the medium tier is used");

    assert_eq!(
        db_context.stream_in(low, u32::MAX),
        DatabaseStreamRequestResult::Dispatched,
        "low tier"
    );
    assert_eq!(
        decompress_all(&mut contexts),
        all_tiers,
        "streamed tiers decompress as the inline tiers"
    );

    // Stream out the medium tier, two chunks then the rest
    assert_eq!(
        db_context.stream_out(medium, 2),
        DatabaseStreamRequestResult::Dispatched,
        "two chunks"
    );
    assert!(
        !medium_streamer.bulk_data(medium).is_null(),
        "still allocated"
    );
    assert_eq!(
        db_context.stream_out(medium, u32::MAX),
        DatabaseStreamRequestResult::Dispatched,
        "the other chunks"
    );
    assert!(medium_streamer.bulk_data(medium).is_null(), "deallocated");
    assert_eq!(
        db_context.stream_out(medium, u32::MAX),
        DatabaseStreamRequestResult::Done,
        "nothing left to stream"
    );
    let low_only = decompress_all(&mut contexts);

    // Out with the low tier: back to the highest tier only
    assert_eq!(
        db_context.stream_out(low, u32::MAX),
        DatabaseStreamRequestResult::Dispatched,
        "low tier"
    );
    assert_eq!(decompress_all(&mut contexts), nothing, "highest tier only");

    // In with the medium tier again
    assert_eq!(
        db_context.stream_in(medium, u32::MAX),
        DatabaseStreamRequestResult::Dispatched,
        "medium tier"
    );
    assert_eq!(
        decompress_all(&mut contexts),
        medium_only,
        "medium tier again"
    );
    drop(contexts);

    // Stripping a tier gives the same result as streaming it out
    let no_medium = strip_database_quality_tier(&db, medium).expect("strips");
    let no_medium_db = database(&no_medium);
    assert!(!no_medium_db.has_bulk_data(medium), "medium tier stripped");
    let mut stripped_context = DatabaseContext::new();
    assert!(stripped_context.initialize(no_medium_db), "inline database");
    let stripped: Vec<Vec<f32>> = db_tracks
        .iter()
        .map(|clip| {
            let mut context = DbContext::new();
            context
                .initialize_with_database(*clip, &stripped_context)
                .expect("initializes");
            decompress(&mut context, clip)
        })
        .collect();
    assert_eq!(stripped, low_only, "stripped medium tier");

    // A null streamer for the stripped tier
    let no_medium_split = split_database_bulk_data(&no_medium_db).expect("splits");
    let null_medium = NullDatabaseStreamer::new(&[]);
    let null_low = NullDatabaseStreamer::new(no_medium_split.bulk_data_low.as_bytes());
    let mut null_context = DatabaseContext::new();
    assert!(
        null_context.initialize_with_streamers(
            database(&no_medium_split.database),
            &null_medium,
            &null_low
        ),
        "streamed database"
    );
    assert_eq!(
        null_context.stream_in(medium, u32::MAX),
        DatabaseStreamRequestResult::Done,
        "no medium chunks"
    );
    assert_eq!(
        null_context.stream_in(low, u32::MAX),
        DatabaseStreamRequestResult::Dispatched,
        "low tier"
    );
    let streamed: Vec<Vec<f32>> = db_tracks
        .iter()
        .map(|clip| {
            let mut context = DbContext::new();
            context
                .initialize_with_database(*clip, &null_context)
                .expect("initializes");
            decompress(&mut context, clip)
        })
        .collect();
    assert_eq!(streamed, low_only, "null streamer");
}

#[test]
fn strip_tiers() {
    let fixture = Fixture::new();
    let build = build_database(&db_settings(4 * 1024), &fixture.inputs()).expect("database builds");
    let db = database(&build.database);

    assert!(
        strip_database_quality_tier(&db, QualityTier::HighestImportance).is_err(),
        "the highest tier lives in the clips"
    );

    let no_medium =
        strip_database_quality_tier(&db, QualityTier::MediumImportance).expect("strips medium");
    let no_low =
        strip_database_quality_tier(&db, QualityTier::LowestImportance).expect("strips low");
    let no_medium_db = database(&no_medium);
    let no_low_db = database(&no_low);
    assert_eq!(
        no_medium_db.num_chunks(QualityTier::LowestImportance),
        db.num_chunks(QualityTier::LowestImportance),
        "the low tier is kept"
    );
    assert_eq!(
        no_low_db.num_chunks(QualityTier::MediumImportance),
        db.num_chunks(QualityTier::MediumImportance),
        "the medium tier is kept"
    );
    assert!(
        strip_database_quality_tier(&no_medium_db, QualityTier::MediumImportance).is_err(),
        "an empty tier"
    );

    let neither0 = strip_database_quality_tier(&no_medium_db, QualityTier::LowestImportance)
        .expect("strips low");
    let neither1 = strip_database_quality_tier(&no_low_db, QualityTier::MediumImportance)
        .expect("strips medium");
    assert_eq!(
        neither0.as_bytes(),
        neither1.as_bytes(),
        "stripping order does not matter"
    );
    let neither = database(&neither0);
    for buffer in &build.tracks {
        assert!(neither.contains(&tracks(buffer)), "the clips stay bound");
    }
}
