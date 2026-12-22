// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The `-test` checks of the database: port of `validate_database.cpp`.
//!
//! The Animation Compression Library is MIT licensed:
//! Copyright (c) 2020 Nicholas Frechette & Animation Compression Library contributors.
#![expect(
    clippy::float_cmp,
    reason = "the validation of the C++ tool compares these values exactly"
)]

use acl_compression::{
    CompressionDatabaseSettings, CompressionSettings, TrackArray, TrackSamples, TransformBase,
    build_database, calculate_compression_error, split_database_bulk_data,
    strip_database_quality_tier,
};
use acl_core::{AlignedBuffer, CompressedDatabase, CompressedTracks, QualityTier, TrackType};
use acl_decompression::database::{
    DatabaseContext, DatabaseStreamRequestResult, DatabaseStreamer, DebugDatabaseStreamer,
};
use acl_decompression::{AllFeaturesWithDatabaseDecompressionSettings, DecompressionContext};
use anyhow::{anyhow, ensure};

/// `decompression_context<debug_transform_decompression_settings_with_db>`
type Context<'a> = DecompressionContext<'a, AllFeaturesWithDatabaseDecompressionSettings>;

/// Our desired error threshold
///
/// When intrinsics aren't used with x86, C++ falls back to x87 instructions and uses 1.0E-3: small inaccuracies can
/// pop up because rounding happens when we store to memory. The full pose decompression stores samples into the stack
/// while working with them while the single track decompression does not which causes the issue. With SSE2 and NEON,
/// there are no such rounding issues.
const THRESHOLD: f32 = 1.0E-4;

/// `rtm::scalar_near_equal`
fn scalar_near_equal(lhs: f32, rhs: f32, threshold: f32) -> bool {
    (lhs - rhs).abs() <= threshold
}

/// The arguments of `calculate_compression_error` that do not change.
#[derive(Clone, Copy)]
struct Metric<'r> {
    raw_tracks: &'r TrackArray,
    settings: &'r CompressionSettings,
    transform_base: TransformBase<'r>,
}

impl Metric<'_> {
    /// `calculate_compression_error(...).error`
    fn error(&self, context: &mut Context<'_>) -> anyhow::Result<f32> {
        calculate_compression_error(self.raw_tracks, context, self.settings, self.transform_base)
            .map(|error| error.error)
            .map_err(|err| anyhow!("Failed to measure the error: {err:?}"))
    }
}

fn database(buffer: &AlignedBuffer) -> anyhow::Result<CompressedDatabase<'_>> {
    CompressedDatabase::new(buffer.as_bytes(), true)
        .map_err(|err| anyhow!("Invalid compressed database: {err}"))
}

fn tracks(buffer: &AlignedBuffer) -> anyhow::Result<CompressedTracks<'_>> {
    CompressedTracks::new(buffer.as_bytes(), true)
        .map_err(|err| anyhow!("Invalid compressed tracks: {err:?}"))
}

/// The bulk data that a streamer of a tier streams from: the source bulk data, with the size of
/// the tier in the database.
fn tier_bulk_data<'b>(
    bulk_data: &'b [u8],
    db: &CompressedDatabase<'_>,
    tier: QualityTier,
) -> &'b [u8] {
    bulk_data
        .get(..db.bulk_data_size(tier) as usize)
        .unwrap_or_default()
}

/// `stream_in_database_tier`
fn stream_in_database_tier(
    context: &DatabaseContext<'_>,
    streamer: &DebugDatabaseStreamer<'_>,
    db: &CompressedDatabase<'_>,
    tier: QualityTier,
) -> anyhow::Result<()> {
    let num_chunks = db.num_chunks(tier);

    let is_streamed_in = context.is_streamed_in(tier);
    ensure!(
        num_chunks == 0 || !is_streamed_in,
        "Tier should not be streamed in"
    );
    ensure!(
        streamer.bulk_data(tier).is_null(),
        "Bulk data should not be allocated"
    );

    let stream_in_result = context.stream_in(tier, 2);
    let streamer_bulk_data = streamer.bulk_data(tier);

    ensure!(
        (num_chunks == 0 && stream_in_result == DatabaseStreamRequestResult::Done)
            || stream_in_result == DatabaseStreamRequestResult::Dispatched,
        "Failed to stream in tier"
    );
    ensure!(
        num_chunks == 0 || !streamer.bulk_data(tier).is_null(),
        "Bulk data should be allocated"
    );

    let is_streamed_in = context.is_streamed_in(tier);
    ensure!(
        num_chunks <= 2 || !is_streamed_in,
        "Failed to stream in tier (first 2 chunks)"
    );

    let stream_in_result = context.stream_in(tier, u32::MAX);

    ensure!(
        (num_chunks <= 2 && stream_in_result == DatabaseStreamRequestResult::Done)
            || stream_in_result == DatabaseStreamRequestResult::Dispatched,
        "Failed to stream in tier"
    );
    ensure!(
        num_chunks == 0 || !streamer.bulk_data(tier).is_null(),
        "Bulk data should be allocated"
    );
    ensure!(
        core::ptr::eq(streamer.bulk_data(tier), streamer_bulk_data),
        "Bulk data should not have been reallocated"
    );

    ensure!(context.is_streamed_in(tier), "Failed to stream in tier");
    Ok(())
}

/// `stream_out_database_tier`
fn stream_out_database_tier(
    context: &DatabaseContext<'_>,
    streamer: &DebugDatabaseStreamer<'_>,
    db: &CompressedDatabase<'_>,
    tier: QualityTier,
) -> anyhow::Result<()> {
    let streamer_bulk_data = streamer.bulk_data(tier);
    let num_chunks = db.num_chunks(tier);

    ensure!(context.is_streamed_in(tier), "Tier should be streamed in");
    ensure!(
        num_chunks == 0 || !streamer.bulk_data(tier).is_null(),
        "Bulk data should be allocated"
    );

    let stream_out_result = context.stream_out(tier, 2);

    ensure!(
        (num_chunks == 0 && stream_out_result == DatabaseStreamRequestResult::Done)
            || stream_out_result == DatabaseStreamRequestResult::Dispatched,
        "Failed to stream out tier 1"
    );
    if num_chunks <= 2 {
        ensure!(
            streamer.bulk_data(tier).is_null(),
            "Bulk data should not be allocated"
        );
    } else {
        ensure!(
            !streamer.bulk_data(tier).is_null(),
            "Bulk data should be allocated"
        );
        ensure!(
            core::ptr::eq(streamer.bulk_data(tier), streamer_bulk_data),
            "Bulk data should not have been reallocated"
        );
    }

    ensure!(
        num_chunks == 0 || !context.is_streamed_in(tier),
        "Failed to stream out tier 1 (first 2 chunks)"
    );

    let stream_out_result = context.stream_out(tier, u32::MAX);

    ensure!(
        (num_chunks <= 2 && stream_out_result == DatabaseStreamRequestResult::Done)
            || stream_out_result == DatabaseStreamRequestResult::Dispatched,
        "Failed to stream out tier 1"
    );
    ensure!(
        streamer.bulk_data(tier).is_null(),
        "Bulk data should not be allocated"
    );
    ensure!(
        num_chunks == 0 || !context.is_streamed_in(tier),
        "Failed to stream out tier 1"
    );
    Ok(())
}

/// A database context that streams both tiers with debug streamers, and two decompression
/// contexts bound to it, as each step of `validate_db_streaming` and `validate_db_stripping`
/// sets up.
struct StreamingSetup<'b> {
    db: CompressedDatabase<'b>,
    medium_streamer: DebugDatabaseStreamer<'b>,
    low_streamer: DebugDatabaseStreamer<'b>,
}

impl<'b> StreamingSetup<'b> {
    fn new(
        db: CompressedDatabase<'b>,
        bulk_data_medium: &'b [u8],
        bulk_data_low: &'b [u8],
    ) -> Self {
        Self {
            db,
            medium_streamer: DebugDatabaseStreamer::new(tier_bulk_data(
                bulk_data_medium,
                &db,
                QualityTier::MediumImportance,
            )),
            low_streamer: DebugDatabaseStreamer::new(tier_bulk_data(
                bulk_data_low,
                &db,
                QualityTier::LowestImportance,
            )),
        }
    }

    fn db_context(&self) -> anyhow::Result<DatabaseContext<'_>> {
        let mut db_context = DatabaseContext::new();
        ensure!(
            db_context.initialize_with_streamers(
                self.db,
                &self.medium_streamer,
                &self.low_streamer
            ),
            "Failed to initialize decompression context"
        );
        ensure!(
            db_context.is_bound_to(&self.db),
            "Failed to bind decompression context"
        );
        Ok(db_context)
    }

    fn stream_in(&self, db_context: &DatabaseContext<'_>, tier: QualityTier) -> anyhow::Result<()> {
        stream_in_database_tier(db_context, self.streamer(tier), &self.db, tier)
    }

    fn stream_out(
        &self,
        db_context: &DatabaseContext<'_>,
        tier: QualityTier,
    ) -> anyhow::Result<()> {
        stream_out_database_tier(db_context, self.streamer(tier), &self.db, tier)
    }

    const fn streamer(&self, tier: QualityTier) -> &DebugDatabaseStreamer<'b> {
        if matches!(tier, QualityTier::MediumImportance) {
            &self.medium_streamer
        } else {
            &self.low_streamer
        }
    }
}

/// Initializes a decompression context with a database and checks its bindings.
fn bound_context<'c>(
    tracks: CompressedTracks<'c>,
    db_context: &'c DatabaseContext<'_>,
    db: &CompressedDatabase<'_>,
) -> anyhow::Result<Context<'c>> {
    let mut context = Context::new();
    context
        .initialize_with_database(tracks, db_context)
        .map_err(|err| anyhow!("Failed to initialize decompression context: {err}"))?;
    ensure!(
        context.is_bound_to(&tracks) && context.is_bound_to_database(db),
        "Failed to bind decompression context"
    );
    Ok(context)
}

/// `validate_db_streaming`
fn validate_db_streaming(
    metric: Metric<'_>,
    high_quality_tier_error_ref: f32,
    tracks0: CompressedTracks<'_>,
    tracks1: CompressedTracks<'_>,
    setup: &StreamingSetup<'_>,
) -> anyhow::Result<()> {
    let db = setup.db;
    ensure!(
        setup
            .medium_streamer
            .bulk_data(QualityTier::MediumImportance)
            .is_null(),
        "Bulk data should not be allocated"
    );
    ensure!(
        setup
            .low_streamer
            .bulk_data(QualityTier::LowestImportance)
            .is_null(),
        "Bulk data should not be allocated"
    );

    let db_context = setup.db_context()?;
    let mut context0 = bound_context(tracks0, &db_context, &db)?;
    let mut context1 = bound_context(tracks1, &db_context, &db)?;

    ensure!(
        !db_context.is_streamed_in(QualityTier::MediumImportance)
            || db.num_chunks(QualityTier::MediumImportance) == 0,
        "Tier shouldn't be streamed in yet"
    );
    ensure!(
        !db_context.is_streamed_in(QualityTier::LowestImportance)
            || db.num_chunks(QualityTier::LowestImportance) == 0,
        "Tier shouldn't be streamed in yet"
    );

    // Nothing is streamed in yet, we have low quality
    let low_quality_tier_error0 = metric.error(&mut context0)?;
    ensure!(
        low_quality_tier_error0 + THRESHOLD >= high_quality_tier_error_ref,
        "Low quality tier split error should be higher or equal to high quality tier inline"
    );
    let low_quality_tier_error1 = metric.error(&mut context1)?;
    ensure!(
        low_quality_tier_error1 + THRESHOLD >= high_quality_tier_error_ref,
        "Low quality tier split error should be higher or equal to high quality tier inline"
    );

    // Stream in our medium importance tier
    setup.stream_in(&db_context, QualityTier::MediumImportance)?;

    let medium_quality_tier_error0 = metric.error(&mut context0)?;
    ensure!(
        medium_quality_tier_error0 + THRESHOLD >= high_quality_tier_error_ref,
        "Medium quality tier split error should be higher or equal to high quality tier inline"
    );
    let medium_quality_tier_error1 = metric.error(&mut context1)?;
    ensure!(
        medium_quality_tier_error1 + THRESHOLD >= high_quality_tier_error_ref,
        "Medium quality tier split error should be higher or equal to high quality tier inline"
    );

    ensure!(
        low_quality_tier_error0 + THRESHOLD >= medium_quality_tier_error0,
        "Low quality tier split error should be higher or equal to medium quality tier split error"
    );
    ensure!(
        low_quality_tier_error1 + THRESHOLD >= medium_quality_tier_error1,
        "Low quality tier split error should be higher or equal to medium quality tier split error"
    );

    // Stream in our low importance tier, restoring the full high quality
    setup.stream_in(&db_context, QualityTier::LowestImportance)?;

    for context in [&mut context0, &mut context1] {
        let high_quality_tier_error = metric.error(context)?;
        ensure!(
            scalar_near_equal(
                high_quality_tier_error,
                high_quality_tier_error_ref,
                THRESHOLD
            ),
            "High quality tier split error should be equal to high quality tier inline"
        );
    }

    // Stream out our medium importance tier, we'll have mixed quality
    // The C++ tool does not measure it: not guaranteed to always be higher due to linear interpolation
    setup.stream_out(&db_context, QualityTier::MediumImportance)?;

    // Stream in our medium importance tier, restoring the full high quality
    setup.stream_in(&db_context, QualityTier::MediumImportance)?;

    for context in [&mut context0, &mut context1] {
        let high_quality_tier_error = metric.error(context)?;
        ensure!(
            scalar_near_equal(
                high_quality_tier_error,
                high_quality_tier_error_ref,
                THRESHOLD
            ),
            "High quality tier split error should be equal to high quality tier inline"
        );
    }

    // Stream out our low importance tier, restoring medium quality
    setup.stream_out(&db_context, QualityTier::LowestImportance)?;

    ensure!(
        metric.error(&mut context0)? == medium_quality_tier_error0,
        "Medium quality should be restored"
    );
    ensure!(
        metric.error(&mut context1)? == medium_quality_tier_error1,
        "Medium quality should be restored"
    );

    // Stream out our medium importance tier, restoring low quality
    setup.stream_out(&db_context, QualityTier::MediumImportance)?;

    ensure!(
        metric.error(&mut context0)? == low_quality_tier_error0,
        "Low quality should be restored"
    );
    ensure!(
        metric.error(&mut context1)? == low_quality_tier_error1,
        "Low quality should be restored"
    );
    Ok(())
}

/// The errors of the low, medium and mixed quality of a database that is not stripped.
#[derive(Clone, Copy)]
struct TierErrors {
    low: [f32; 2],
    medium: [f32; 2],
    mixed: [f32; 2],
}

/// Checks the errors of each streaming step of a stripped database against the expected errors:
/// nothing streamed in, medium streamed in, both streamed in, medium streamed out.
fn validate_stripped_db(
    metric: Metric<'_>,
    tracks: [CompressedTracks<'_>; 2],
    setup: &StreamingSetup<'_>,
    expected: [([f32; 2], &str); 4],
) -> anyhow::Result<()> {
    let db = setup.db;
    let db_context = setup.db_context()?;
    let mut context0 = bound_context(tracks[0], &db_context, &db)?;
    let mut context1 = bound_context(tracks[1], &db_context, &db)?;

    let [nothing, medium, both, mixed] = expected;
    let mut check = |(errors, message): ([f32; 2], &str)| -> anyhow::Result<()> {
        ensure!(metric.error(&mut context0)? == errors[0], "{message}");
        ensure!(metric.error(&mut context1)? == errors[1], "{message}");
        Ok(())
    };

    // Nothing is streamed in yet, we have low quality
    check(nothing)?;

    // Stream in our medium importance tier
    setup.stream_in(&db_context, QualityTier::MediumImportance)?;
    check(medium)?;

    // Stream in our low importance tier, restoring the full high quality
    setup.stream_in(&db_context, QualityTier::LowestImportance)?;
    check(both)?;

    // Stream out our medium importance tier, we'll have mixed quality
    setup.stream_out(&db_context, QualityTier::MediumImportance)?;
    check(mixed)?;
    Ok(())
}

/// `validate_db_stripping`
fn validate_db_stripping(
    metric: Metric<'_>,
    tracks0: CompressedTracks<'_>,
    tracks1: CompressedTracks<'_>,
    db: CompressedDatabase<'_>,
    db_bulk_data_medium: &[u8],
    db_bulk_data_low: &[u8],
) -> anyhow::Result<()> {
    // Grab our reference values before we strip anything
    let reference = {
        let setup = StreamingSetup::new(db, db_bulk_data_medium, db_bulk_data_low);
        let db_context = setup.db_context()?;
        let mut context0 = bound_context(tracks0, &db_context, &db)?;
        let mut context1 = bound_context(tracks1, &db_context, &db)?;

        // Nothing is streamed in yet, we have low quality
        let low = [metric.error(&mut context0)?, metric.error(&mut context1)?];

        // Stream in our medium importance tier
        setup.stream_in(&db_context, QualityTier::MediumImportance)?;
        let medium = [metric.error(&mut context0)?, metric.error(&mut context1)?];

        // Stream in our low importance tier, restoring the full high quality
        setup.stream_in(&db_context, QualityTier::LowestImportance)?;

        // Stream out our medium importance tier, we'll have mixed quality
        setup.stream_out(&db_context, QualityTier::MediumImportance)?;
        let mixed = [metric.error(&mut context0)?, metric.error(&mut context1)?];
        TierErrors { low, medium, mixed }
    };
    let tracks = [tracks0, tracks1];

    // Strip medium tier
    let db_no_medium = if db.has_bulk_data(QualityTier::MediumImportance) {
        let buffer = strip_database_quality_tier(&db, QualityTier::MediumImportance)
            .map_err(|err| anyhow!(err))?;
        validate_stripped_db(
            metric,
            tracks,
            &StreamingSetup::new(database(&buffer)?, db_bulk_data_medium, db_bulk_data_low),
            [
                (
                    reference.low,
                    "Low quality tier stripped error should be equal to low quality tier whole",
                ),
                (
                    reference.low,
                    "Medium quality tier stripped error should be equal to low quality tier whole",
                ),
                (
                    reference.mixed,
                    "High quality tier stripped error should be equal to mixed quality tier whole",
                ),
                (
                    reference.mixed,
                    "Mixed quality tier stripped error should be equal to mixed quality tier whole",
                ),
            ],
        )?;
        Some(buffer)
    } else {
        None
    };

    // Strip lowest tier
    let db_no_low = if db.has_bulk_data(QualityTier::LowestImportance) {
        let buffer = strip_database_quality_tier(&db, QualityTier::LowestImportance)
            .map_err(|err| anyhow!(err))?;
        validate_stripped_db(
            metric,
            tracks,
            &StreamingSetup::new(database(&buffer)?, db_bulk_data_medium, db_bulk_data_low),
            [
                (
                    reference.low,
                    "Low quality tier stripped error should be equal to low quality tier whole",
                ),
                (
                    reference.medium,
                    "Medium quality tier stripped error should be equal to medium quality tier whole",
                ),
                (
                    reference.medium,
                    "High quality tier stripped error should be equal to medium quality tier whole",
                ),
                (
                    reference.low,
                    "Mixed quality tier stripped error should be equal to low quality tier whole",
                ),
            ],
        )?;
        Some(buffer)
    } else {
        None
    };

    // Strip medium and lowest tiers
    if let (Some(db_no_medium), Some(db_no_low)) = (&db_no_medium, &db_no_low) {
        let db_neither0 =
            strip_database_quality_tier(&database(db_no_medium)?, QualityTier::LowestImportance)
                .map_err(|err| anyhow!(err))?;
        let db_neither1 =
            strip_database_quality_tier(&database(db_no_low)?, QualityTier::MediumImportance)
                .map_err(|err| anyhow!(err))?;
        let db_neither0 = database(&db_neither0)?;
        ensure!(
            db_neither0.hash() == database(&db_neither1)?.hash(),
            "Stripping order should not matter"
        );

        let setup = StreamingSetup::new(db_neither0, db_bulk_data_medium, db_bulk_data_low);
        validate_stripped_db(
            metric,
            tracks,
            &setup,
            [
                (
                    reference.low,
                    "Low quality tier stripped error should be equal to low quality tier whole",
                ),
                (
                    reference.low,
                    "Medium quality tier stripped error should be equal to low quality tier whole",
                ),
                (
                    reference.low,
                    "High quality tier stripped error should be equal to low quality tier whole",
                ),
                (
                    reference.low,
                    "Mixed quality tier stripped error should be equal to low quality tier whole",
                ),
            ],
        )?;
    }
    Ok(())
}

/// `has_zero_scale`
fn has_zero_scale(raw_tracks: &TrackArray) -> bool {
    if raw_tracks.track_type() != TrackType::Vqvf {
        return false; // A VQ track has no scale
    }

    let threshold = 1.0E-6_f32;
    raw_tracks.tracks().iter().any(|raw_track| {
        let TrackSamples::Vqv(samples) = raw_track.samples() else {
            return false;
        };
        samples.iter().any(|sample| {
            let scale = sample.scale.abs();
            scale.x() <= threshold || scale.y() <= threshold || scale.z() <= threshold
        })
    })
}

/// Measures the error of a clip of a database bound to an inline database context.
fn inline_db_error(
    metric: Metric<'_>,
    db: &AlignedBuffer,
    tracks: &[&AlignedBuffer],
) -> anyhow::Result<Vec<f32>> {
    let db = database(db)?;
    let mut db_context = DatabaseContext::new();
    ensure!(
        db_context.initialize(db),
        "Failed to initialize decompression context"
    );
    ensure!(
        db_context.is_bound_to(&db),
        "Failed to bind decompression context"
    );
    tracks
        .iter()
        .map(|buffer| {
            let mut context = bound_context(self::tracks(buffer)?, &db_context, &db)?;
            metric.error(&mut context)
        })
        .collect()
}

/// `validate_db`
pub fn validate_db(
    raw_tracks: &TrackArray,
    transform_base: TransformBase<'_>,
    settings: &CompressionDatabaseSettings,
    metric_settings: &CompressionSettings,
    compressed_tracks0: CompressedTracks<'_>,
    compressed_tracks1: CompressedTracks<'_>,
) -> anyhow::Result<()> {
    // We do not support building empty databases
    if compressed_tracks0.num_tracks() == 0 || compressed_tracks0.num_samples_per_track() == 0 {
        return Ok(());
    }

    // When we have a database, we are forced to linearly interpolate our keys which means
    // we can end up with slightly different values than we otherwise would.
    // When this happens, zero scale ends up being non-zero and the results can end up vastly different.
    // Don't validate our database if we have zero scale.
    if has_zero_scale(raw_tracks) {
        return Ok(());
    }

    let metric = Metric {
        raw_tracks,
        settings: metric_settings,
        transform_base,
    };

    // Build our databases
    let build =
        |list: &[CompressedTracks<'_>]| build_database(settings, list).map_err(|err| anyhow!(err));
    let build0 = build(&[compressed_tracks0])?;
    let build1 = build(&[compressed_tracks1])?;
    let build01 = build(&[compressed_tracks0, compressed_tracks1])?;
    let [db_tracks0] = build0.tracks.as_slice() else {
        anyhow::bail!("Expected one compressed tracks");
    };
    let [db_tracks1] = build1.tracks.as_slice() else {
        anyhow::bail!("Expected one compressed tracks");
    };
    let [db_tracks01_0, db_tracks01_1] = build01.tracks.as_slice() else {
        anyhow::bail!("Expected two compressed tracks");
    };
    let db0 = database(&build0.database)?;
    let db1 = database(&build1.database)?;
    let db01 = database(&build01.database)?;

    ensure!(
        db0.contains(&tracks(db_tracks0)?),
        "Database should contain our clip"
    );
    ensure!(
        db1.contains(&tracks(db_tracks1)?),
        "Database should contain our clip"
    );
    ensure!(
        db01.contains(&tracks(db_tracks01_0)?),
        "Database should contain our clip"
    );
    ensure!(
        db01.contains(&tracks(db_tracks01_1)?),
        "Database should contain our clip"
    );

    // Reference error without the database with everything highest quality
    let high_quality_tier_error_ref = {
        let mut context = Context::new();
        context
            .initialize(compressed_tracks0)
            .map_err(|err| anyhow!("Failed to initialize decompression context: {err}"))?;
        ensure!(
            context.is_bound_to(&compressed_tracks0),
            "Failed to bind decompression context"
        );
        metric.error(&mut context)?
    };

    // Make sure the databases agree with our reference
    for (db, db_tracks, message) in [
        (
            &build0.database,
            &[db_tracks0][..],
            "Database 0 should have the same error",
        ),
        (
            &build1.database,
            &[db_tracks1][..],
            "Database 1 should have the same error",
        ),
        (
            &build01.database,
            &[db_tracks01_0, db_tracks01_1][..],
            "Database 01 should have the same error",
        ),
    ] {
        for error in inline_db_error(metric, db, db_tracks)? {
            ensure!(
                scalar_near_equal(error, high_quality_tier_error_ref, THRESHOLD),
                "{message}"
            );
        }
    }

    {
        // Validate relocation
        let mut db_context0 = DatabaseContext::new();
        let mut db_context1 = DatabaseContext::new();
        ensure!(
            db_context0.initialize(db0) && db_context1.initialize(db1),
            "Failed to initialize decompression context"
        );
        {
            let tracks0 = tracks(db_tracks0)?;
            let tracks1 = tracks(db_tracks1)?;
            let mut context0 = Context::new();
            let mut context1 = Context::new();
            context0
                .initialize_with_database(tracks0, &db_context0)
                .and_then(|()| context1.initialize_with_database(tracks1, &db_context1))
                .map_err(|err| anyhow!("Failed to initialize decompression context: {err}"))?;

            ensure!(!context0.relocated(tracks0), "Missing DB, cannot relocate");
            ensure!(
                !context0.relocated(tracks1),
                "Wrong tracks instance, cannot relocate"
            );
            ensure!(
                !context0.relocated_with_database(tracks0, &db_context1),
                "Wrong DB instance, cannot relocate"
            );
            ensure!(
                context0.relocated_with_database(tracks0, &db_context0),
                "Relocation should succeed"
            );
        }

        ensure!(
            !db_context0.relocated(db1),
            "Wrong DB instance, cannot relocate"
        );
        ensure!(db_context0.relocated(db0), "Relocation should succeed");
    }

    let tracks01_0 = tracks(db_tracks01_0)?;
    let tracks01_1 = tracks(db_tracks01_1)?;

    // Measure the tier error when stripping
    validate_db_stripping(
        metric,
        tracks01_0,
        tracks01_1,
        db01,
        db01.bulk_data(QualityTier::MediumImportance)
            .unwrap_or_default(),
        db01.bulk_data(QualityTier::LowestImportance)
            .unwrap_or_default(),
    )?;

    // Split the database bulk data out
    let split =
        split_database_bulk_data(&db01).map_err(|_err| anyhow!("Failed to split database"))?;
    let split_db = database(&split.database)?;

    ensure!(
        split_db.contains(&tracks01_0),
        "Database should contain our clip"
    );
    ensure!(
        split_db.contains(&tracks01_1),
        "Database should contain our clip"
    );

    // Measure the tier error through simulated streaming
    let setup = StreamingSetup::new(
        split_db,
        split.bulk_data_medium.as_bytes(),
        split.bulk_data_low.as_bytes(),
    );
    validate_db_streaming(
        metric,
        high_quality_tier_error_ref,
        tracks01_0,
        tracks01_1,
        &setup,
    )?;

    // Measure the tier error when stripping
    validate_db_stripping(
        metric,
        tracks01_0,
        tracks01_1,
        split_db,
        split.bulk_data_medium.as_bytes(),
        split.bulk_data_low.as_bytes(),
    )?;
    Ok(())
}
