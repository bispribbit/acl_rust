// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The core of the Rust port of the [Animation Compression Library](https://github.com/nfrechette/acl)
//! v2.2.0: the math (`acl/math` and the parts of RTM that ACL uses), the compressed formats
//! (`compressed_tracks`, `compressed_database`) and the types that compression and decompression
//! share (`acl/core`).
//!
//! `no_std`: it needs only `alloc`. The `std` feature uses the `std` float functions.
#![expect(
    unsafe_code,
    reason = "SIMD intrinsics and raw-pointer decompression, as in the C++ library"
)]
#![no_std]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod bit_manip;
pub mod compressed_database;
pub mod compressed_tracks;
pub mod interpolation;
pub mod math;
pub mod time_utils;
pub mod types;

pub use compressed_database::{CompressedDatabase, CompressedDatabaseError};
pub use compressed_tracks::{AlignedBuffer, CompressedTracks, CompressedTracksError};
pub use types::*;
