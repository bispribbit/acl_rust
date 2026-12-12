//! `acl_bench info <clip.acl>...` prints the header of each compressed clip.
//!
//! The decompression validation and measurement commands come with the decompression port.

use std::path::Path;

use acl::core::compressed_tracks::AlignedBuffer;
use acl::core::{CompressedTracks, SampleLoopingPolicy};
use anyhow::{Context as _, bail};

fn load(path: &Path) -> anyhow::Result<AlignedBuffer> {
    let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    Ok(AlignedBuffer::from_bytes(&bytes))
}

fn print_info(path: &Path) -> anyhow::Result<()> {
    let buffer = load(path)?;
    let tracks = CompressedTracks::new(buffer.as_bytes(), true)
        .with_context(|| format!("invalid clip {}", path.display()))?;
    println!(
        "{}: v{} {:?} tracks={} samples={} rate={} duration={:.3}s segments={} rot={} trans={} scale={}({}) size={}",
        path.file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned()),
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

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.split_first() {
        Some((command, paths)) if command == "info" => {
            for path in paths {
                print_info(Path::new(path))?;
            }
            Ok(())
        }
        _ => bail!("usage: acl_bench info <clip.acl>..."),
    }
}
