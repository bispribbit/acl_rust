//! Validation and measurement of the Rust decompression against the C++ library.
//!
//! - `acl_bench info <clip.acl | dir>...` prints the header of each compressed clip.
//! - `acl_bench dump [--all] <clip.acl | dir>...` prints a hash of the decompressed output per clip.
//! - `acl_bench bench [--cold] <clip.acl | dir>...` prints decompression times per clip.
//!
//! `cpp_reference/main.cpp` has the same `dump` and `bench` commands with the same output, using
//! the C++ library: keep both in sync.

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Instant;

use acl::core::{AlignedBuffer, CompressedTracks, SampleLoopingPolicy, SampleRoundingPolicy};
use acl::decompression::{
    AllFeaturesDecompressionSettings, DecompressionContext, DecompressionSettings,
    DefaultTransformDecompressionSettings, PoseWriter,
};
use anyhow::{Context as _, bail};

type Context<'a> = DecompressionContext<'a, DefaultTransformDecompressionSettings>;

fn load(path: &Path) -> anyhow::Result<AlignedBuffer> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    Ok(AlignedBuffer::from_bytes(&bytes))
}

fn clip_name(path: &Path) -> String {
    let name = path
        .file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    name.strip_suffix(".acl")
        .map_or(name.clone(), str::to_owned)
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
        let rotation = writer.rotations[track_index].to_vector();
        let translation = writer.translations[track_index];
        let scale = writer.scales[track_index];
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
    const POLICIES: [SampleRoundingPolicy; 4] = [
        SampleRoundingPolicy::None,
        SampleRoundingPolicy::Floor,
        SampleRoundingPolicy::Ceil,
        SampleRoundingPolicy::Nearest,
    ];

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

        let num_tracks = tracks.num_tracks() as usize;
        let times = dump_sample_times(&tracks);

        let mut pose_hash = Fnv1a64::new();
        let mut writer = PoseWriter::new(tracks.num_tracks());
        for policy in POLICIES {
            for &time in &times {
                context.seek(time, policy);
                context.decompress_tracks(&mut writer);
                for track_index in 0..num_tracks {
                    pose_hash.add_track(&writer, track_index);
                }
            }
        }

        let mut track_hash = Fnv1a64::new();
        let mut single_writer = PoseWriter::new(tracks.num_tracks());
        for &time in &times {
            context.seek(time, SampleRoundingPolicy::None);
            for track_index in 0..tracks.num_tracks() {
                context.decompress_track(track_index, &mut single_writer);
                track_hash.add_track(&single_writer, track_index as usize);
            }
        }

        println!("{name} {:016x} {:016x}", pose_hash.0, track_hash.0);
    }
    Ok(())
}

/// The LCG of `cpp_reference`, so both tools shuffle the sample times the same way.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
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
    if values.len() % 2 != 0 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) * 0.5
    }
}

fn bench(clips: &[PathBuf], cold: bool) -> anyhow::Result<()> {
    let mut flush_buffer = vec![0_u8; if cold { FLUSH_BUFFER_SIZE } else { 0 }];
    let mut flush_value = 1_u8;

    for path in clips {
        let buffer = load(path)?;
        let Ok(tracks) = CompressedTracks::new(buffer.as_bytes(), true) else {
            continue;
        };
        let mut context = Context::new();
        if context.initialize(tracks).is_err() {
            continue;
        }

        let mut writer = PoseWriter::new(tracks.num_tracks());
        let duration = tracks.duration(SampleLoopingPolicy::AsCompressed);

        print!("{}", clip_name(path));
        for order in 0..3 {
            let times = bench_sample_times(duration, order);
            let mut samples = Vec::new();

            if cold {
                for &time in &times {
                    flush_buffer.fill(flush_value);
                    black_box(&mut flush_buffer);
                    flush_value = flush_value.wrapping_add(1);
                    let start = Instant::now();
                    context.seek(black_box(time), SampleRoundingPolicy::None);
                    context.decompress_tracks(&mut writer);
                    black_box(&mut writer);
                    samples.push(start.elapsed().as_nanos() as f64);
                }
            } else {
                // Warm up the caches
                for &time in &times {
                    context.seek(time, SampleRoundingPolicy::None);
                    context.decompress_tracks(&mut writer);
                }

                for _ in 0..NUM_WARM_PASSES {
                    let start = Instant::now();
                    for &time in &times {
                        context.seek(black_box(time), SampleRoundingPolicy::None);
                        context.decompress_tracks(&mut writer);
                        black_box(&mut writer);
                    }
                    samples.push(start.elapsed().as_nanos() as f64 / f64::from(NUM_BENCH_SAMPLES));
                }
            }

            print!(" {:.1}", median(samples));
        }
        println!();
    }
    Ok(())
}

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
            if rest.first().is_some_and(|arg| arg == "--all") {
                dump::<AllFeaturesDecompressionSettings>(&collect_clips(&rest[1..])?)
            } else {
                dump::<DefaultTransformDecompressionSettings>(&collect_clips(rest)?)
            }
        }
        Some((command, rest)) if command == "bench" => {
            let cold = rest.first().is_some_and(|arg| arg == "--cold");
            bench(&collect_clips(if cold { &rest[1..] } else { rest })?, cold)
        }
        _ => bail!("usage: acl_bench info | dump [--all] | bench [--cold] <clip.acl | dir>..."),
    }
}
