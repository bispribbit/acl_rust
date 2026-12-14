//! Math types and helpers: the parts of Realtime Math (RTM) and of `acl/math` that ACL uses.

#[cfg(all(acl_x86, target_arch = "x86"))]
#[doc(hidden)]
pub use core::arch::x86 as arch;
/// The SSE intrinsics of the target: `core::arch::x86_64` or `core::arch::x86`.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub use core::arch::x86_64 as arch;

pub mod packing;
pub mod quatf;
pub mod scalar;
pub mod transform;
pub mod vector4f;

pub use quatf::Quatf;
pub use transform::{Vqf, Vqsf, Vqvf};
pub use vector4f::{Mask4f, Vector4f};
