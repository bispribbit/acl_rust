//! Validation and measurement of the Rust decompression against the C++ library.
//!
//! - `acl_bench info <clip.acl | dir>...` prints the header of each compressed clip.
//! - `acl_bench dump [--all | --db] <clip.acl | dir>...` prints a hash of the decompressed output per clip.
//! - `acl_bench bench [--cold] <clip.acl | dir>...` prints decompression times per clip.
//!
//! `cpp_reference/main.cpp` has the same `dump` and `bench` commands with the same output, using
//! the C++ library: keep both in sync.

#![expect(
    unsafe_code,
    reason = "rdtsc timing and volatile cache flushing, as cpp_reference does"
)]

use core::hint::black_box;
use core::time::Duration;
use std::path::{Path, PathBuf};
use std::time::Instant;

use acl_compression::{
    CompressionDatabaseSettings, build_database, split_database_bulk_data,
    strip_database_quality_tier,
};
use acl_core::math::{Quatf, Vector4f};
use acl_core::{
    AlignedBuffer, CompressedDatabase, CompressedTracks, QualityTier, SampleLoopingPolicy,
    SampleRoundingPolicy,
};
use acl_decompression::database::{DatabaseContext, DebugDatabaseStreamer};
use acl_decompression::{
    AllFeaturesDecompressionSettings, AllFeaturesWithDatabaseDecompressionSettings,
    DecompressionContext, DecompressionSettings, DefaultScalarDecompressionSettings,
    DefaultTransformDecompressionSettings, PoseWriter, TrackWriter,
};
use anyhow::{Context as _, anyhow, bail};

fn load(path: &Path) -> anyhow::Result<AlignedBuffer> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    Ok(AlignedBuffer::from_bytes(&bytes))
}

fn clip_name(path: &Path) -> String {
    let name = path
        .file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    name.strip_suffix(".acl")
        .map_or_else(|| name.clone(), str::to_owned)
}

/// The clips of the arguments: files, and the `*.acl` files of directories in name order.
fn collect_clips(args: &[String]) -> anyhow::Result<Vec<PathBuf>> {
    let mut clips = Vec::new();
    for arg in args {
        let path = PathBuf::from(arg);
        if path.is_dir() {
            let mut dir_clips = Vec::new();
            for entry in std::fs::read_dir(&path)
                .with_context(|| format!("cannot list {}", path.display()))?
            {
                let entry_path = entry?.path();
                if entry_path
                    .extension()
                    .is_some_and(|extension| extension == "acl")
                {
                    dir_clips.push(entry_path);
                }
            }
            dir_clips.sort();
            clips.extend(dir_clips);
        } else {
            clips.push(path);
        }
    }
    Ok(clips)
}

fn print_info(path: &Path) -> anyhow::Result<()> {
    let buffer = load(path)?;
    let tracks = CompressedTracks::new(buffer.as_bytes(), true)
        .with_context(|| format!("invalid clip {}", path.display()))?;
    println!(
        "{}: v{} {:?} tracks={} samples={} rate={} duration={:.3}s segments={} rot={} trans={} scale={}({}) size={}",
        clip_name(path),
        tracks.version().0,
        tracks.track_type(),
        tracks.num_tracks(),
        tracks.num_samples_per_track(),
        tracks.sample_rate(),
        tracks.finite_duration(SampleLoopingPolicy::AsCompressed),
        tracks.num_segments(),
        tracks.rotation_format().name(),
        tracks.translation_format().name(),
        tracks.has_scale(),
        tracks.scale_format().name(),
        tracks.size(),
    );
    Ok(())
}

/// FNV-1a 64 of the decompressed values, as `cpp_reference` computes it.
struct Fnv1a64(u64);

impl Fnv1a64 {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn add(&mut self, value: f32) {
        for byte in value.to_bits().to_le_bytes() {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn add_track(&mut self, writer: &PoseWriter, track_index: usize) {
        let rotation = track_value(&writer.rotations, track_index).to_vector();
        let translation = track_value(&writer.translations, track_index);
        let scale = track_value(&writer.scales, track_index);
        for value in [
            rotation.x(),
            rotation.y(),
            rotation.z(),
            rotation.w(),
            translation.x(),
            translation.y(),
            translation.z(),
            scale.x(),
            scale.y(),
            scale.z(),
        ] {
            self.add(value);
        }
    }
}

/// The writer of `dump`: a pose, and scalar samples in the translation slot, as `cpp_reference`
/// stores them.
struct DumpWriter(PoseWriter);

impl DumpWriter {
    fn set_value(&mut self, track_index: u32, value: Vector4f) {
        *self
            .0
            .translations
            .get_mut(track_index as usize)
            .expect("a track index within the pose") = value;
    }
}

/// The value of a track of a pose.
fn track_value<T: Copy>(values: &[T], track_index: usize) -> T {
    *values
        .get(track_index)
        .expect("a track index within the pose")
}

impl TrackWriter for DumpWriter {
    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        self.0.write_rotation(track_index, rotation);
    }

    fn write_translation(&mut self, track_index: u32, translation: Vector4f) {
        self.0.write_translation(track_index, translation);
    }

    fn write_scale(&mut self, track_index: u32, scale: Vector4f) {
        self.0.write_scale(track_index, scale);
    }

    fn write_float1(&mut self, track_index: u32, value: f32) {
        self.set_value(track_index, Vector4f::splat(value));
    }

    fn write_float2(&mut self, track_index: u32, value: Vector4f) {
        self.set_value(track_index, value);
    }

    fn write_float3(&mut self, track_index: u32, value: Vector4f) {
        self.set_value(track_index, value);
    }

    fn write_float4(&mut self, track_index: u32, value: Vector4f) {
        self.set_value(track_index, value);
    }

    fn write_vector4(&mut self, track_index: u32, value: Vector4f) {
        self.set_value(track_index, value);
    }
}

impl Fnv1a64 {
    /// A transform track, or the `num_scalar_components` components of a scalar track.
    fn add_dump_track(
        &mut self,
        writer: &DumpWriter,
        track_index: usize,
        num_scalar_components: usize,
    ) {
        if num_scalar_components == 0 {
            self.add_track(&writer.0, track_index);
        } else {
            let value = track_value(&writer.0.translations, track_index);
            for component in [value.x(), value.y(), value.z(), value.w()]
                .into_iter()
                .take(num_scalar_components)
            {
                self.add(component);
            }
        }
    }
}

/// The sample times of a clip: every key frame and every midpoint between key frames.
fn dump_sample_times(tracks: &CompressedTracks<'_>) -> Vec<f32> {
    let num_samples = tracks.num_samples_per_track();
    let duration = tracks.duration(SampleLoopingPolicy::AsCompressed);
    if num_samples <= 1 {
        return vec![0.0];
    }
    let num_times = 2 * (num_samples - 1) + 1;
    (0..num_times)
        .map(|time_index| (time_index as f32 / (num_times - 1) as f32) * duration)
        .collect()
}

fn dump<S: DecompressionSettings>(clips: &[PathBuf]) -> anyhow::Result<()> {
    for path in clips {
        let name = clip_name(path);
        let buffer = load(path)?;
        let Ok(tracks) = CompressedTracks::new(buffer.as_bytes(), true) else {
            println!("{name} invalid");
            continue;
        };

        let mut context = DecompressionContext::<S>::new();
        if context.initialize(tracks).is_err() {
            println!("{name} unsupported");
            continue;
        }

        let ([none, floor, ceil, nearest], track_hash) = hash_decompression(&mut context, &tracks);
        println!("{name} {none:016x} {floor:016x} {ceil:016x} {nearest:016x} {track_hash:016x}");
    }
    Ok(())
}

const POLICIES: [SampleRoundingPolicy; 4] = [
    SampleRoundingPolicy::None,
    SampleRoundingPolicy::Floor,
    SampleRoundingPolicy::Ceil,
    SampleRoundingPolicy::Nearest,
];

/// The hashes of `dump`: of every pose at every sample time and rounding policy, and of every
/// track decompressed alone at every sample time.
fn hash_decompression<S: DecompressionSettings>(
    context: &mut DecompressionContext<'_, S>,
    tracks: &CompressedTracks<'_>,
) -> ([u64; 4], u64) {
    {
        let num_tracks = tracks.num_tracks() as usize;
        let times = dump_sample_times(tracks);
        let track_type = tracks.track_type();
        let num_scalar_components = if track_type.is_transform() {
            0
        } else {
            track_type.num_scalar_components() as usize
        };

        // One pose hash per rounding policy, to tell which policy differs
        let mut pose_hashes = POLICIES.map(|_| Fnv1a64::new());
        let mut writer = DumpWriter(PoseWriter::new(tracks.num_tracks()));
        for (policy, pose_hash) in POLICIES.into_iter().zip(&mut pose_hashes) {
            for &time in &times {
                context.seek(time, policy);
                context.decompress_tracks(&mut writer);
                for track_index in 0..num_tracks {
                    pose_hash.add_dump_track(&writer, track_index, num_scalar_components);
                }
            }
        }

        let mut track_hash = Fnv1a64::new();
        let mut single_writer = DumpWriter(PoseWriter::new(tracks.num_tracks()));
        for &time in &times {
            context.seek(time, SampleRoundingPolicy::None);
            for track_index in 0..tracks.num_tracks() {
                context.decompress_track(track_index, &mut single_writer);
                track_hash.add_dump_track(
                    &single_writer,
                    track_index as usize,
                    num_scalar_components,
                );
            }
        }

        (pose_hashes.map(|hash| hash.0), track_hash.0)
    }
}

/// The hash of a database buffer, 0 when it is invalid.
fn database_hash(buffer: &AlignedBuffer) -> u32 {
    CompressedDatabase::new(buffer.as_bytes(), true).map_or(0, |db| db.hash())
}

/// [`hash_decompression`] after a seek that forces the next one: the streamed tiers might have
/// changed since the last seek.
fn hash_db_decompression(
    context: &mut DecompressionContext<'_, AllFeaturesWithDatabaseDecompressionSettings>,
    tracks: &CompressedTracks<'_>,
) -> ([u64; 4], u64) {
    context.seek(-1.0, SampleRoundingPolicy::PerTrack);
    hash_decompression(context, tracks)
}

/// `dump --db`: builds a database from each clip (compressed with database support) and prints
/// the hashes of the built clip and database, then the hashes of `dump` with every tier inline,
/// and streamed with nothing in, the medium tier in, both tiers in, and the lowest tier only. A
/// second database with 4 KB chunks is built, and its tiers are streamed in one chunk at a time.
/// The hashes of its split database and of the databases without each tier follow.
fn dump_db(clips: &[PathBuf]) -> anyhow::Result<()> {
    type DbContext<'a> = DecompressionContext<'a, AllFeaturesWithDatabaseDecompressionSettings>;

    for path in clips {
        let name = clip_name(path);
        let buffer = load(path)?;
        let Ok(tracks) = CompressedTracks::new(buffer.as_bytes(), true) else {
            println!("{name} invalid");
            continue;
        };
        if !tracks.track_type().is_transform() || tracks.num_samples_per_track() == 0 {
            println!("{name} unsupported");
            continue;
        }
        // Every tier holds keyframes
        let settings = CompressionDatabaseSettings {
            medium_importance_tier_proportion: 0.3,
            low_importance_tier_proportion: 0.3,
            ..CompressionDatabaseSettings::default()
        };
        let Ok(build) = build_database(&settings, &[tracks]) else {
            println!("{name} unsupported");
            continue;
        };
        let (Some(db_tracks), Ok(db)) = (
            build
                .tracks
                .first()
                .and_then(|buffer| CompressedTracks::new(buffer.as_bytes(), true).ok()),
            CompressedDatabase::new(build.database.as_bytes(), true),
        ) else {
            bail!("{name}: the built database is invalid");
        };
        let mut hashes = Vec::new();

        // Every tier inline
        {
            let mut db_context = DatabaseContext::new();
            if !db_context.initialize(db) {
                bail!("{name}: cannot initialize the database context");
            }
            let mut context = DbContext::new();
            context
                .initialize_with_database(db_tracks, &db_context)
                .map_err(|err| anyhow!("{name}: {err}"))?;
            hashes.push(hash_db_decompression(&mut context, &db_tracks));
        }

        // Streamed
        let split = split_database_bulk_data(&db).map_err(|err| anyhow!("{name}: {err}"))?;
        let split_db = CompressedDatabase::new(split.database.as_bytes(), true)
            .map_err(|err| anyhow!("{name}: {err}"))?;
        let medium_streamer = DebugDatabaseStreamer::new(split.bulk_data_medium.as_bytes());
        let low_streamer = DebugDatabaseStreamer::new(split.bulk_data_low.as_bytes());
        let mut db_context = DatabaseContext::new();
        if !db_context.initialize_with_streamers(split_db, &medium_streamer, &low_streamer) {
            bail!("{name}: cannot initialize the database context");
        }
        let mut context = DbContext::new();
        context
            .initialize_with_database(db_tracks, &db_context)
            .map_err(|err| anyhow!("{name}: {err}"))?;
        hashes.push(hash_db_decompression(&mut context, &db_tracks));
        _ = db_context.stream_in(QualityTier::MediumImportance, u32::MAX);
        hashes.push(hash_db_decompression(&mut context, &db_tracks));
        _ = db_context.stream_in(QualityTier::LowestImportance, u32::MAX);
        hashes.push(hash_db_decompression(&mut context, &db_tracks));
        _ = db_context.stream_out(QualityTier::MediumImportance, u32::MAX);
        hashes.push(hash_db_decompression(&mut context, &db_tracks));

        // Small chunks: the tiers span several chunks, streamed in one chunk at a time
        let small_settings = CompressionDatabaseSettings {
            max_chunk_size: 4 * 1024,
            ..settings
        };
        let small =
            build_database(&small_settings, &[tracks]).map_err(|err| anyhow!("{name}: {err}"))?;
        let (Some(small_tracks), Ok(small_db)) = (
            small
                .tracks
                .first()
                .and_then(|buffer| CompressedTracks::new(buffer.as_bytes(), true).ok()),
            CompressedDatabase::new(small.database.as_bytes(), true),
        ) else {
            bail!("{name}: the built database is invalid");
        };
        let small_split =
            split_database_bulk_data(&small_db).map_err(|err| anyhow!("{name}: {err}"))?;
        let small_split_db = CompressedDatabase::new(small_split.database.as_bytes(), true)
            .map_err(|err| anyhow!("{name}: {err}"))?;
        let small_medium_streamer =
            DebugDatabaseStreamer::new(small_split.bulk_data_medium.as_bytes());
        let small_low_streamer = DebugDatabaseStreamer::new(small_split.bulk_data_low.as_bytes());
        let mut small_db_context = DatabaseContext::new();
        if !small_db_context.initialize_with_streamers(
            small_split_db,
            &small_medium_streamer,
            &small_low_streamer,
        ) {
            bail!("{name}: cannot initialize the database context");
        }
        let mut small_context = DbContext::new();
        small_context
            .initialize_with_database(small_tracks, &small_db_context)
            .map_err(|err| anyhow!("{name}: {err}"))?;
        _ = small_db_context.stream_in(QualityTier::MediumImportance, 1);
        hashes.push(hash_db_decompression(&mut small_context, &small_tracks));
        _ = small_db_context.stream_in(QualityTier::LowestImportance, 1);
        hashes.push(hash_db_decompression(&mut small_context, &small_tracks));

        print!(
            "{name} {:08x} {:08x} {:08x} {} {}",
            db_tracks.hash(),
            db.hash(),
            small_db.hash(),
            small_db.num_chunks(QualityTier::MediumImportance),
            small_db.num_chunks(QualityTier::LowestImportance)
        );
        // The split and stripped databases of the 4 KB chunk database, - for an empty tier
        print!(" {:08x}", database_hash(&small_split.database));
        for tier in [QualityTier::MediumImportance, QualityTier::LowestImportance] {
            match strip_database_quality_tier(&small_db, tier) {
                Ok(stripped) => print!(" {:08x}", database_hash(&stripped)),
                Err(_) => print!(" -"),
            }
        }
        for ([none, floor, ceil, nearest], track_hash) in hashes {
            print!(" {none:016x} {floor:016x} {ceil:016x} {nearest:016x} {track_hash:016x}");
        }
        println!();
    }
    Ok(())
}

/// The LCG of `cpp_reference`, so both tools shuffle the sample times the same way.
struct Lcg(u64);

impl Lcg {
    const fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
}

const NUM_BENCH_SAMPLES: u32 = 100;
const NUM_WARM_PASSES: u32 = 50;
const FLUSH_BUFFER_SIZE: usize = 32 * 1024 * 1024;

/// 100 sample times over the clip, forward (0), backward (1), or shuffled (2).
fn bench_sample_times(duration: f32, order: u32) -> Vec<f32> {
    let mut times: Vec<f32> = (0..NUM_BENCH_SAMPLES)
        .map(|sample_index| {
            (sample_index as f32 / (NUM_BENCH_SAMPLES - 1) as f32).clamp(0.0, 1.0) * duration
        })
        .collect();
    if order == 1 {
        times.reverse();
    } else if order == 2 {
        let mut rng = Lcg(0x5eed);
        for index in (1..NUM_BENCH_SAMPLES as usize).rev() {
            let other = rng.next() as usize % (index + 1);
            times.swap(index, other);
        }
    }
    times
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    match (values.get(mid.wrapping_sub(1)), values.get(mid)) {
        (Some(&low), Some(&high)) if values.len().is_multiple_of(2) => f64::midpoint(low, high),
        (_, Some(&value)) => value,
        _ => f64::NAN,
    }
}

/// Serialized `rdtsc` (x86-64) or virtual counter (ARM64), as `cpp_reference` reads it. Other
/// targets count nanoseconds.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn read_tsc() -> u64 {
    use core::arch::x86_64::{_mm_lfence, _rdtsc};
    // SAFETY: SSE2 and rdtsc are part of the x86_64 baseline.
    unsafe {
        _mm_lfence();
        let tsc = _rdtsc();
        _mm_lfence();
        tsc
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn read_tsc() -> u64 {
    let ticks: u64;
    // SAFETY: reading the virtual counter is allowed at EL0 on every ARM64 OS that Rust supports.
    unsafe {
        core::arch::asm!("isb", "mrs {}, cntvct_el0", "isb", out(reg) ticks, options(nostack))
    };
    ticks
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn read_tsc() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn calibrate_ns_per_tick() -> f64 {
    let start_time = Instant::now();
    let start_tsc = read_tsc();
    while start_time.elapsed() < Duration::from_millis(200) {}
    let end_tsc = read_tsc();
    start_time.elapsed().as_nanos() as f64 / (end_tsc - start_tsc) as f64
}

/// Writes one byte per cache line with plain stores, as `cpp_reference` does.
fn flush_cpu_cache(flush_buffer: &mut [u8], value: u8) {
    for offset in (0..flush_buffer.len()).step_by(64) {
        // SAFETY: the offset is in bounds.
        unsafe { core::ptr::write_volatile(flush_buffer.as_mut_ptr().add(offset), value) };
    }
}

/// The `pose_writer` of `cpp_reference`, which does not check the track index. [`PoseWriter`] does:
/// a compare and a branch per sub-track that would count as decompression time.
struct UncheckedPoseWriter(PoseWriter);

// SAFETY (every block below): the writer has an entry for each track of the clip.
#[expect(
    clippy::inline_always,
    reason = "as the other writers: inlined in the decompression loops"
)]
impl TrackWriter for UncheckedPoseWriter {
    #[inline(always)]
    fn write_rotation(&mut self, track_index: u32, rotation: Quatf) {
        debug_assert!(
            (track_index as usize) < self.0.rotations.len(),
            "no such track"
        );
        unsafe { *self.0.rotations.get_unchecked_mut(track_index as usize) = rotation };
    }

    #[inline(always)]
    fn write_translation(&mut self, track_index: u32, translation: Vector4f) {
        debug_assert!(
            (track_index as usize) < self.0.translations.len(),
            "no such track"
        );
        unsafe { *self.0.translations.get_unchecked_mut(track_index as usize) = translation };
    }

    #[inline(always)]
    fn write_scale(&mut self, track_index: u32, scale: Vector4f) {
        debug_assert!(
            (track_index as usize) < self.0.scales.len(),
            "no such track"
        );
        unsafe { *self.0.scales.get_unchecked_mut(track_index as usize) = scale };
    }

    // Scalar tracks: the value goes in the translation slot
    #[inline(always)]
    fn write_float1(&mut self, track_index: u32, value: f32) {
        self.write_translation(track_index, Vector4f::splat(value));
    }

    #[inline(always)]
    fn write_float2(&mut self, track_index: u32, value: Vector4f) {
        self.write_translation(track_index, value);
    }

    #[inline(always)]
    fn write_float3(&mut self, track_index: u32, value: Vector4f) {
        self.write_translation(track_index, value);
    }

    #[inline(always)]
    fn write_float4(&mut self, track_index: u32, value: Vector4f) {
        self.write_translation(track_index, value);
    }

    #[inline(always)]
    fn write_vector4(&mut self, track_index: u32, value: Vector4f) {
        self.write_translation(track_index, value);
    }
}

/// A context on its own pages, as in `cpp_reference`: warming one never warms the other.
#[repr(C, align(4096))]
struct Isolated<T>(T);

/// A clip on its own pages, at the start of a page, as in `cpp_reference`.
struct PageAlignedClip {
    storage: Vec<u8>,
    offset: usize,
    len: usize,
}

impl PageAlignedClip {
    fn load(path: &Path) -> anyhow::Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        let mut storage = vec![0_u8; bytes.len() + 8192];
        let offset = storage.as_ptr().align_offset(4096);
        storage
            .get_mut(offset..offset + bytes.len())
            .context("cannot align the clip")?
            .copy_from_slice(&bytes);
        Ok(Self {
            storage,
            offset,
            len: bytes.len(),
        })
    }

    fn as_bytes(&self) -> &[u8] {
        self.storage
            .get(self.offset..self.offset + self.len)
            .unwrap_or_default()
    }
}

/// Prints the decompression times of a clip.
fn bench_clip<S: DecompressionSettings>(
    path: &Path,
    tracks: CompressedTracks<'_>,
    cold: bool,
    ns_per_tick: f64,
    flush_buffer: &mut [u8],
    flush_value: &mut u8,
) -> anyhow::Result<()> {
    // ACL_BENCH_SEEK_ONLY=1: time only the seek of the cold measurements (investigation aid)
    let seek_only = std::env::var_os("ACL_BENCH_SEEK_ONLY").is_some();
    // ACL_BENCH_DECOMPRESS_ONLY=1: seek before the flush, time only decompress_tracks (investigation aid)
    let decompress_only = std::env::var_os("ACL_BENCH_DECOMPRESS_ONLY").is_some();

    let mut context_storage = Box::new(Isolated(DecompressionContext::<S>::new()));
    let context = &mut context_storage.0;
    if context.initialize(tracks).is_err() {
        return Ok(());
    }

    // A second copy of the clip warms up the code cache and the output pose after each flush,
    // as the ACL benchmark does: only the data of the measured clip is cold
    let warm_buffer = PageAlignedClip::load(path)?;
    let warm_tracks = CompressedTracks::new(warm_buffer.as_bytes(), false)?;
    let mut warm_context_storage = Box::new(Isolated(DecompressionContext::<S>::new()));
    let warm_context = &mut warm_context_storage.0;
    warm_context.initialize(warm_tracks)?;

    let mut writer = UncheckedPoseWriter(PoseWriter::new(tracks.num_tracks()));
    let duration = tracks.duration(SampleLoopingPolicy::AsCompressed);

    print!("{}", clip_name(path));
    for order in 0..3 {
        let times = bench_sample_times(duration, order);
        let mut samples = Vec::new();

        if cold {
            for &time in &times {
                if decompress_only {
                    context.seek(time, SampleRoundingPolicy::None);
                }
                flush_cpu_cache(flush_buffer, *flush_value);
                *flush_value = flush_value.wrapping_add(1);
                warm_context.seek(time, SampleRoundingPolicy::None);
                warm_context.decompress_tracks(&mut writer);

                let start = read_tsc();
                context.seek(time, SampleRoundingPolicy::None);
                if seek_only {
                    samples.push((read_tsc() - start) as f64 * ns_per_tick);
                    context.decompress_tracks(&mut writer);
                } else {
                    context.decompress_tracks(&mut writer);
                    black_box(&mut writer);
                    samples.push((read_tsc() - start) as f64 * ns_per_tick);
                }
            }
        } else {
            // Warm up the caches
            for &time in &times {
                context.seek(time, SampleRoundingPolicy::None);
                context.decompress_tracks(&mut writer);
            }

            for _ in 0..NUM_WARM_PASSES {
                let start = read_tsc();
                for &time in &times {
                    context.seek(black_box(time), SampleRoundingPolicy::None);
                    context.decompress_tracks(&mut writer);
                    black_box(&mut writer);
                }
                samples
                    .push((read_tsc() - start) as f64 * ns_per_tick / f64::from(NUM_BENCH_SAMPLES));
            }
        }

        print!(" {:.1}", median(samples));
    }
    println!();
    Ok(())
}

fn bench(clips: &[PathBuf], cold: bool) -> anyhow::Result<()> {
    let mut flush_buffer = vec![0_u8; if cold { FLUSH_BUFFER_SIZE } else { 0 }];
    let mut flush_value = 1_u8;
    let ns_per_tick = calibrate_ns_per_tick();

    for path in clips {
        let buffer = PageAlignedClip::load(path)?;
        let Ok(tracks) = CompressedTracks::new(buffer.as_bytes(), true) else {
            continue;
        };
        // The default settings of the track type
        let bench_tracks = if tracks.track_type().is_transform() {
            bench_clip::<DefaultTransformDecompressionSettings>
        } else {
            bench_clip::<DefaultScalarDecompressionSettings>
        };
        bench_tracks(
            path,
            tracks,
            cold,
            ns_per_tick,
            &mut flush_buffer,
            &mut flush_value,
        )?;
    }
    Ok(())
}

mod raw;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.split_first() {
        Some((command, rest)) if command == "info" => {
            for path in collect_clips(rest)? {
                print_info(&path)?;
            }
            Ok(())
        }
        Some((command, rest)) if command == "dump" => {
            // --all: the settings that support every format and feature, instead of the defaults
            // --db: builds a database from each clip, see dump_db
            if rest.first().is_some_and(|arg| arg == "--db") {
                dump_db(&collect_clips(rest.get(1..).unwrap_or_default())?)
            } else if rest.first().is_some_and(|arg| arg == "--all") {
                dump::<AllFeaturesDecompressionSettings>(&collect_clips(
                    rest.get(1..).unwrap_or_default(),
                )?)
            } else {
                dump::<DefaultTransformDecompressionSettings>(&collect_clips(rest)?)
            }
        }
        Some((command, rest)) if command == "bench" => {
            let cold = rest.first().is_some_and(|arg| arg == "--cold");
            let clips = if cold {
                rest.get(1..).unwrap_or_default()
            } else {
                rest
            };
            bench(&collect_clips(clips)?, cold)
        }
        Some((command, [mode, out_dir, inputs @ ..]))
            if command == "compress" && !inputs.is_empty() =>
        {
            let mut files = collect_clips(inputs)?;
            for path in raw::collect_sjson(inputs)? {
                if !path.is_dir() && !files.contains(&path) {
                    files.push(path);
                }
            }
            raw::compress(mode, out_dir, &files)
        }
        Some((command, rest)) if command == "convert" => raw::convert(&collect_clips(rest)?),
        Some((command, rest)) if command == "read_raw" => raw::read_raw(&raw::collect_sjson(rest)?),
        Some((command, [out_dir, inputs @ ..])) if command == "write_raw" && !inputs.is_empty() => {
            let mut files = collect_clips(inputs)?;
            for path in raw::collect_sjson(inputs)? {
                if !path.is_dir() && !files.contains(&path) {
                    files.push(path);
                }
            }
            raw::write_raw(out_dir, &files)
        }
        _ => bail!(
            "usage: acl_bench info | dump [--all] | bench [--cold] <clip.acl | dir>... | read_raw <file.sjson | dir>... | write_raw <out dir | -> <inputs>..."
        ),
    }
}
