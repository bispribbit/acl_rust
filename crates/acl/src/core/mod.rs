//! Types that compression and decompression share.

pub mod bit_manip;
pub mod compressed_database;
pub mod compressed_tracks;
pub mod interpolation;
pub mod time_utils;
pub mod types;

pub use compressed_database::{CompressedDatabase, CompressedDatabaseError};
pub use compressed_tracks::{AlignedBuffer, CompressedTracks, CompressedTracksError};
pub use types::*;
