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
#![expect(
    clippy::suboptimal_flops,
    reason = "the output must be bit-exact with the C++ library, which does not fuse multiply-adds"
)]

extern crate alloc;

pub mod compression;
pub mod core;
pub mod decompression;
pub mod io;
pub mod math;
