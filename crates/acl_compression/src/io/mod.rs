// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Reading and writing raw clips in the SJSON format (`acl/io`).

pub mod clip_reader;
pub mod clip_writer;
pub mod sjson;
pub mod sjson_writer;

pub use clip_reader::{
    ClipReader, ClipReaderError, RawClip, RawTrackList, SjsonFileType, read_raw_clip,
    read_raw_track_list,
};
pub use clip_writer::{ClipWriterError, write_track_list, write_track_list_with_settings};
pub use clip_writer::{write_track_list_to, write_track_list_to_string};
