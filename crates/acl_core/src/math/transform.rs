// Rust translation of Realtime Math (RTM) and the Animation Compression Library (ACL).
// Copyright (c) 2018 Nicholas Frechette & Realtime Math contributors
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! Transform types of RTM: `vqvf` (rotation, translation, 3D scale), `vqf` (rotation, translation)
//! and `vqsf` (rotation, translation, uniform scale).

use super::{Quatf, Vector4f};
use crate::math::scalar;
use core::ops::Div as _;

/// A rotation, a translation and a 3D scale (`rtm::vqvf`).
///
/// WARNING: VQV transforms do NOT form a group: they have no well defined multiplication or
/// inverse. A rotated non-uniform scale introduces shear and there is no place to store it, it is
/// discarded. As a result, the multiplication is not associative.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Vqvf {
    /// The rotation.
    pub rotation: Quatf,
    /// The translation, the w component is undefined.
    pub translation: Vector4f,
    /// The 3D scale, the w component is undefined.
    pub scale: Vector4f,
}

impl Vqvf {
    /// `rtm::vqv_identity`: returns the identity transform.
    pub fn identity() -> Self {
        Self {
            rotation: Quatf::identity(),
            translation: Vector4f::zero(),
            scale: Vector4f::splat(1.0),
        }
    }

    /// `rtm::vqv_is_finite`: every component of the rotation and every xyz component is finite
    /// (does not contain any NaN or Inf).
    pub fn is_finite(&self) -> bool {
        quat_is_finite(self.rotation)
            && vector_is_finite3(self.translation)
            && vector_is_finite3(self.scale)
    }
}

impl Default for Vqvf {
    fn default() -> Self {
        Self::identity()
    }
}

/// A rotation and a translation (`rtm::vqf`).
///
/// VQ transforms form a group: they have a well defined multiplication and inverse.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Vqf {
    /// The rotation.
    pub rotation: Quatf,
    /// The translation, the w component is undefined.
    pub translation: Vector4f,
}

impl Vqf {
    /// `rtm::vq_identity`: returns the identity transform.
    pub fn identity() -> Self {
        Self {
            rotation: Quatf::identity(),
            translation: Vector4f::zero(),
        }
    }
}

impl Default for Vqf {
    fn default() -> Self {
        Self::identity()
    }
}

/// A rotation, a translation in xyz and a uniform scale in w (`rtm::vqsf`).
///
/// VQS transforms form a group: they have a well defined multiplication and inverse.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Vqsf {
    /// The rotation.
    pub rotation: Quatf,
    /// The translation in `[x, y, z]` and the uniform scale in w.
    pub translation_scale: Vector4f,
}

impl Vqsf {
    /// `rtm::vqs_identity`: returns the identity transform.
    pub fn identity() -> Self {
        Self {
            rotation: Quatf::identity(),
            translation_scale: Vector4f::new(0.0, 0.0, 0.0, 1.0),
        }
    }

    /// `rtm::vqs_set(rotation, translation, scale)`.
    pub fn new(rotation: Quatf, translation: Vector4f, scale: f32) -> Self {
        let [x, y, z, _] = translation.to_array();
        Self {
            rotation,
            translation_scale: Vector4f::new(x, y, z, scale),
        }
    }

    /// `rtm::vqs_get_translation`: the w component of the result holds the scale.
    pub const fn translation(&self) -> Vector4f {
        self.translation_scale
    }

    /// `rtm::vqs_get_scale`
    pub fn scale(&self) -> f32 {
        self.translation_scale.w()
    }
}

impl Default for Vqsf {
    fn default() -> Self {
        Self::identity()
    }
}

/// `rtm::quat_is_finite`: returns true if the input does not contain any NaN or Inf, otherwise
/// false.
pub fn quat_is_finite(q: Quatf) -> bool {
    q.to_array().iter().all(|v| v.is_finite())
}

/// `rtm::vector_is_finite3`: returns true if the xyz components do not contain any NaN or Inf,
/// otherwise false.
pub fn vector_is_finite3(v: Vector4f) -> bool {
    let [x, y, z, _] = v.to_array();
    x.is_finite() && y.is_finite() && z.is_finite()
}

/// `rtm::quat_length_squared`: `(x*x + z*z) + (y*y + w*w)`, the order of the SSE2 dot product.
/// `rtm::quat_dot` has no NEON code: with NEON and without intrinsics, the scalar code adds left
/// to right.
pub fn quat_length_squared(quat: Quatf) -> f32 {
    let [x, y, z, w] = quat.to_array();
    #[cfg(not(any(acl_simd = "sse", acl_simd = "wasm")))]
    {
        ((x * x + y * y) + z * z) + w * w
    }
    #[cfg(any(acl_simd = "sse", acl_simd = "wasm"))]
    {
        (x * x + z * z) + (y * y + w * w)
    }
}

/// `rtm::quat_is_normalized`: returns true if the squared length is within `threshold` of 1.0.
pub fn quat_is_normalized(q: Quatf, threshold: f32) -> bool {
    (quat_length_squared(q) - 1.0).abs() <= threshold
}

/// `rtm::quat_normalize_deterministic`: the length is computed in a fixed order and its square root
/// in double precision, so the result is the same on every platform.
///
/// The result is identical on all IEEE-754 platforms as long as the rounding mode is the same. This
/// can be slower than [`Quatf::normalize`].
///
/// Note that if the input quaternion is invalid (pure zero or with NaN/Inf), the result is
/// undefined.
pub fn quat_normalize_deterministic(input: Quatf) -> Quatf {
    let [x, y, z, w] = input.to_array();
    // `black_box` prevents the compiler from re-ordering the operations and from optimizations such
    // as the use of FMA (the C++ code uses volatile variables)
    let x_sq = core::hint::black_box(x * x);
    let y_sq = core::hint::black_box(y * y);
    let z_sq = core::hint::black_box(z * z);
    let w_sq = core::hint::black_box(w * w);
    let sum_xy_sq = core::hint::black_box(x_sq + y_sq);
    let sum_zw_sq = core::hint::black_box(z_sq + w_sq);
    let len_sq = sum_xy_sq + sum_zw_sq;
    let len = scalar::sqrt_f64(f64::from(len_sq)) as f32;
    Quatf::from_vector(input.to_vector().div(Vector4f::splat(len)))
}

/// `rtm::quat_cast(quatd)`: rounds each component to the nearest float.
pub fn quat_from_f64(values: [f64; 4]) -> Quatf {
    Quatf::new(
        values[0] as f32,
        values[1] as f32,
        values[2] as f32,
        values[3] as f32,
    )
}

/// `rtm::vector_cast(vector4d)` of an xyz vector: w is 0.
pub fn vector3_from_f64(values: [f64; 3]) -> Vector4f {
    Vector4f::new(values[0] as f32, values[1] as f32, values[2] as f32, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_deterministic() {
        let q = quat_normalize_deterministic(Quatf::new(0.0, 0.0, 0.0, 2.0));
        assert_eq!(q.to_array(), [0.0, 0.0, 0.0, 1.0], "unit");
        assert!(
            quat_is_normalized(
                quat_normalize_deterministic(Quatf::new(1.0, 2.0, 3.0, 4.0)),
                0.00001
            ),
            "normalized"
        );
    }
}
