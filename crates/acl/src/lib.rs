//! Rust port of the [Animation Compression Library](https://github.com/nfrechette/acl) v2.2.0.
//!
//! The compressed binary format is the same as the C++ library: a buffer that the C++ library
//! writes can be decompressed here, and the reverse.
//!
//! Decompression is the hot path. It uses raw pointers and SIMD intrinsics, as the C++ code
//! does, thus this crate must use `unsafe` code.
#![expect(
    unsafe_code,
    reason = "SIMD intrinsics and raw-pointer decompression, as in the C++ library"
)]
#![no_std]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod compression;
pub mod core;
pub mod decompression;
pub mod io;
pub mod math;
