//! Reading and writing raw clips in the SJSON format (`acl/io`).

pub mod clip_reader;
pub mod sjson;

pub use clip_reader::{
    ClipReader, ClipReaderError, RawClip, RawTrackList, SjsonFileType, read_raw_clip,
    read_raw_track_list,
};
