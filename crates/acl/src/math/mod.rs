//! Math types and helpers: the parts of Realtime Math (RTM) and of `acl/math` that ACL uses.

pub mod packing;
pub mod quatf;
pub mod vector4f;

pub use quatf::Quatf;
pub use vector4f::{Mask4f, Vector4f};
