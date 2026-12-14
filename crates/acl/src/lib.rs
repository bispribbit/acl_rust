//! Rust port of the [Animation Compression Library](https://github.com/nfrechette/acl) v2.2.0.
//!
//! The compressed binary format is the same as the C++ library: a buffer that the C++ library
//! writes can be decompressed here, and the reverse.
//!
//! This crate gathers the crates of the library, as the directories of the C++ library:
//!
//! - [`core`] and [`math`] ([`acl_core`]): the compressed formats and the shared types.
//! - [`decompression`] ([`acl_decompression`]): the runtime. Without the default features,
//!   `acl` is `no_std` and needs only `alloc`.
//! - [`compression`] and [`io`] ([`acl_compression`], feature `compression`): compression and the
//!   SJSON clip format, which need `std`.
#![no_std]

pub use acl_core as core;
pub use acl_core::math;
pub use acl_decompression as decompression;

#[cfg(feature = "compression")]
pub use acl_compression as compression;
#[cfg(feature = "compression")]
pub use acl_compression::io;
