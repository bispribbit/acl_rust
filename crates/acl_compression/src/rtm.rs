// Rust translation of Realtime Math (RTM) and the Animation Compression Library (ACL).
// Copyright (c) 2018 Nicholas Frechette & Realtime Math contributors
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The RTM math used by compression, with the operation order of the RTM SSE2 code.
//!
//! Each function computes lane by lane what the RTM intrinsics compute: products, sums and
//! negations happen in the same order, thus the results have the same bits.
#![expect(
    clippy::float_cmp,
    reason = "bit-exact port: these comparisons are exact in the C++ library, a tolerance would change the output"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "hot path: bounds-checked access costs measurable speed against the C++ library; indices come from the clip layout"
)]

use acl_core::math::scalar;
use acl_core::math::transform::{Vqsf, Vqvf};
use acl_core::math::{Quatf, Vector4f};
use core::ops::{Add as _, Mul as _, Sub as _};

/// Multiplies two quaternions.
///
/// Note that due to floating point rounding, the result might not be perfectly normalized.
/// Multiplication order is as follow: `local_to_world = quat_mul(local_to_object, object_to_world)`
///
/// `rtm::quat_mul`.
pub fn quat_mul(lhs: Quatf, rhs: Quatf) -> Quatf {
    let [lx, ly, lz, lw] = lhs.to_array();
    let [rx, ry, rz, rw] = rhs.to_array();
    // ARM64: `l * r.w`, then three `vfmaq_lane_f32` with shuffled and negated lanes of `l`.
    #[cfg(acl_simd = "neon64")]
    {
        let result = lhs.0.mul(Vector4f::splat(rw));
        let result = Vector4f::new(lw, -lz, ly, -lx).mul_add(Vector4f::splat(rx), result);
        let result = Vector4f::new(lz, lw, -lx, -ly).mul_add(Vector4f::splat(ry), result);
        Quatf(Vector4f::new(-ly, lx, lw, -lz).mul_add(Vector4f::splat(rz), result))
    }
    // 32-bit ARM and the scalar code: left to right.
    #[cfg(any(acl_simd = "neon", acl_simd = "scalar"))]
    {
        let x = ((rw * lx + rx * lw) + ry * lz) - rz * ly;
        let y = ((rw * ly - rx * lz) + ry * lw) + rz * lx;
        let z = ((rw * lz + rx * ly) - ry * lx) + rz * lw;
        let w = ((rw * lw - rx * lx) - ry * ly) - rz * lz;
        Quatf::new(x, y, z, w)
    }
    #[cfg(any(acl_simd = "sse", acl_simd = "wasm"))]
    {
        // result0 = r.w * l + (r.x * l.wzyx ^ (0, -0, 0, -0))
        // result1 = (r.y * l.zwxy ^ (0, 0, -0, -0)) + (r.z * l.yxwz ^ (-0, 0, 0, -0))
        let x = (rw * lx + rx * lw) + (ry * lz + -(rz * ly));
        let y = (rw * ly + -(rx * lz)) + (ry * lw + rz * lx);
        let z = (rw * lz + rx * ly) + (-(ry * lx) + rz * lw);
        let w = (rw * lw + -(rx * lx)) + (-(ry * ly) + -(rz * lz));
        Quatf::new(x, y, z, w)
    }
}

/// `rtm::quat_mul_vector3`: multiplies a quaternion and a 3D vector, rotating it.
///
/// Multiplication order is as follow:
/// `world_position = quat_mul_vector3(local_vector, local_to_world)`
pub fn quat_mul_vector3(vector: Vector4f, rotation: Quatf) -> Vector4f {
    // NEON: the two quaternion products in scalar code, left to right, with `-rotation` for the
    // conjugate. The w lane is z. Clang fuses each product with the sum on its left, or with the
    // first product when that sum is a single product (`acl_fp_contract`).
    #[cfg(acl_fp_contract)]
    {
        let fma = scalar::fused_mul_add;
        let [vx, vy, vz, _] = vector.to_array();
        let [rx, ry, rz, rw] = rotation.to_array();
        let (nx, ny, nz) = (-rx, -ry, -rz);
        // temp = quat_mul(inv_rotation, vector_quat)
        let tx = fma(-vz, ny, fma(vx, rw, vy * nz));
        let ty = fma(vz, nx, fma(-vx, nz, vy * rw));
        let tz = fma(vz, rw, fma(vx, ny, -(vy * nx)));
        let tw = fma(-vz, nz, fma(-vx, nx, -(vy * ny)));
        // result = quat_mul(temp, rotation)
        let x = fma(-rz, ty, fma(ry, tz, fma(rw, tx, rx * tw)));
        let y = fma(rz, tx, fma(ry, tw, fma(rw, ty, -(rx * tz))));
        let z = fma(rz, tw, fma(-ry, tx, fma(rw, tz, rx * ty)));
        Vector4f::new(x, y, z, z)
    }
    #[cfg(all(acl_neon, not(acl_fp_contract)))]
    {
        let [vx, vy, vz, _] = vector.to_array();
        let [rx, ry, rz, rw] = rotation.to_array();
        let (nx, ny, nz) = (-rx, -ry, -rz);
        // temp = quat_mul(inv_rotation, vector_quat)
        let tx = (vx * rw + vy * nz) - vz * ny;
        let ty = (-(vx * nz) + vy * rw) + vz * nx;
        let tz = (vx * ny - vy * nx) + vz * rw;
        let tw = (-(vx * nx) - vy * ny) - vz * nz;
        // result = quat_mul(temp, rotation)
        let x = ((rw * tx + rx * tw) + ry * tz) - rz * ty;
        let y = ((rw * ty - rx * tz) + ry * tw) + rz * tx;
        let z = ((rw * tz + rx * ty) - ry * tx) + rz * tw;
        Vector4f::new(x, y, z, z)
    }
    // The scalar code: `quat_mul(quat_mul(quat_conjugate(rotation), vector), rotation)`, with w = 0
    // in the vector.
    #[cfg(acl_simd = "scalar")]
    {
        let [vx, vy, vz, _] = vector.to_array();
        let vector_quat = Quatf::new(vx, vy, vz, 0.0);
        quat_mul(quat_mul(rotation.conjugate(), vector_quat), rotation).0
    }
    #[cfg(any(acl_simd = "sse", acl_simd = "wasm"))]
    {
        let [vx, vy, vz, _] = vector.to_array();
        let [x, y, z, w] = rotation.to_array();
        // Normally we multiply our inverse rotation quaternion with the input vector as a
        // quaternion with W = 0.0. As a result, we can strip the whole part that uses W.
        // temp = quat_mul(inv_rotation, vector_quat)
        let t0 = (vx * w + vy * -z) + vz * y;
        let t1 = (vx * z + vy * w) + vz * -x;
        let t2 = (vx * -y + vy * x) + vz * w;
        let t3 = (vx * x + vy * y) + vz * z;
        // result = quat_mul(temp, rotation)
        // We don't care about the result W lane but with SIMD it comes for free: the results have
        // it
        let r0 = (w * t0 + x * t3) + (y * t2 + -z * t1);
        let r1 = (w * t1 + -x * t2) + (y * t3 + z * t0);
        let r2 = (w * t2 + x * t1) + (-y * t0 + z * t3);
        let r3 = (w * t3 + -x * t0) + (-y * t1 + -z * t2);
        Vector4f::new(r0, r1, r2, r3)
    }
}

/// `rtm::vector_dot3` (SSE2 path): `(x * x + y * y) + z * z`.
pub fn vector_dot3(lhs: Vector4f, rhs: Vector4f) -> f32 {
    let [lx, ly, lz, _] = lhs.to_array();
    let [rx, ry, rz, _] = rhs.to_array();
    (lx * rx + ly * ry) + lz * rz
}

/// `rtm::vector_length3`
pub fn vector_length3(input: Vector4f) -> f32 {
    scalar::sqrt(vector_dot3(input, input))
}

/// `rtm::vqv_mul_no_scale`: multiplies two VQV transforms ignoring 3D scale.
///
/// The resulting VQV transform will have the LHS scale.
/// Multiplication order is as follow: `local_to_world = vqv_mul(local_to_object, object_to_world)`
pub fn vqv_mul_no_scale(lhs: &Vqvf, rhs: &Vqvf) -> Vqvf {
    Vqvf {
        rotation: quat_mul(lhs.rotation, rhs.rotation),
        translation: quat_mul_vector3(lhs.translation, rhs.rotation).add(rhs.translation),
        scale: lhs.scale,
    }
}

// Double precision (`rtm::quatd`, `rtm::vector4d`): the SSE2 code works on pairs of lanes.

pub type Quatd = [f64; 4];
pub type Vector4d = [f64; 4];

pub fn quat_cast(input: Quatf) -> Quatd {
    input.to_array().map(f64::from)
}

pub fn vector_cast(input: Vector4f) -> Vector4d {
    input.to_array().map(f64::from)
}

/// `rtm::quat_dot`: `(x * x + z * z) + (y * y + w * w)` with SSE2, WASM and on ARM64,
/// `(x * x + y * y) + (z * z + w * w)` on 32-bit ARM and in the scalar code.
pub fn quat_dot_d(lhs: Quatd, rhs: Quatd) -> f64 {
    #[cfg(any(acl_simd = "neon", acl_simd = "scalar"))]
    {
        (lhs[0] * rhs[0] + lhs[1] * rhs[1]) + (lhs[2] * rhs[2] + lhs[3] * rhs[3])
    }
    #[cfg(any(acl_simd = "sse", acl_simd = "neon64", acl_simd = "wasm"))]
    {
        (lhs[0] * rhs[0] + lhs[2] * rhs[2]) + (lhs[1] * rhs[1] + lhs[3] * rhs[3])
    }
}

/// `rtm::quat_normalize`: `input * (1.0 / sqrt(dot))`.
///
/// Note that if the input quaternion is invalid (pure zero or with NaN/Inf), the result is
/// undefined.
pub fn quat_normalize_d(input: Quatd) -> Quatd {
    // Multiply by the reciprocal length: for float64, one scalar division and a multiplication are
    // faster than two vector divisions
    let inv_len = 1.0 / scalar::sqrt_f64(quat_dot_d(input, input));
    input.map(|v| v * inv_len)
}

/// `rtm::quat_conjugate`
pub fn quat_conjugate_d(input: Quatd) -> Quatd {
    [-input[0], -input[1], -input[2], input[3]]
}

/// Multiplies two quaternions, see [`quat_mul`].
///
/// - `x = (l.x * r.w) + (l.w * r.x) + (l.z * r.y) - (l.y * r.z)`
/// - `y = (l.y * r.w) - (l.z * r.x) + (l.w * r.y) + (l.x * r.z)`
/// - `z = (l.z * r.w) + (l.y * r.x) - (l.x * r.y) + (l.w * r.z)`
/// - `w = (l.w * r.w) - (l.x * r.x) - (l.y * r.y) - (l.z * r.z)`
///
/// `rtm::quat_mul`.
pub fn quat_mul_d(lhs: Quatd, rhs: Quatd) -> Quatd {
    let [lx, ly, lz, lw] = lhs;
    let [rx, ry, rz, rw] = rhs;
    // ARM64: `l * r.w`, then three `vfmaq_laneq_f64` with shuffled and negated lanes of `l`.
    #[cfg(acl_simd = "neon64")]
    {
        let fma = scalar::fused_mul_add_f64;
        let x = fma(-ly, rz, fma(lz, ry, fma(lw, rx, lx * rw)));
        let y = fma(lx, rz, fma(lw, ry, fma(-lz, rx, ly * rw)));
        let z = fma(lw, rz, fma(-lx, ry, fma(ly, rx, lz * rw)));
        let w = fma(-lz, rz, fma(-ly, ry, fma(-lx, rx, lw * rw)));
        [x, y, z, w]
    }
    // 32-bit ARM, WASM and the scalar code: left to right.
    #[cfg(any(acl_simd = "neon", acl_simd = "wasm", acl_simd = "scalar"))]
    {
        let x = ((rw * lx + rx * lw) + ry * lz) - rz * ly;
        let y = ((rw * ly - rx * lz) + ry * lw) + rz * lx;
        let z = ((rw * lz + rx * ly) - ry * lx) + rz * lw;
        let w = ((rw * lw - rx * lx) - ry * ly) - rz * lz;
        [x, y, z, w]
    }
    #[cfg(acl_simd = "sse")]
    {
        let x = (rw * lx + rx * lw) + (ry * lz + -(rz * ly));
        let y = (rw * ly + -(rx * lz)) + (ry * lw + rz * lx);
        let z = (rw * lz + rx * ly) + (-(ry * lx) + rz * lw);
        let w = (rw * lw + -(rx * lx)) + (-(ry * ly) + -(rz * lz));
        [x, y, z, w]
    }
}

/// `rtm::vector_dot3` (SSE2 path): `(x * x + y * y) + z * z`.
pub fn vector_dot3_d(lhs: Vector4d, rhs: Vector4d) -> f64 {
    (lhs[0] * rhs[0] + lhs[1] * rhs[1]) + lhs[2] * rhs[2]
}

/// `rtm::vector_normalize3`: `input * (1.0 / sqrt(dot3))`. The reciprocal is more accurate to
/// normalize with.
///
/// If the length of the input is not finite or zero, the result is undefined.
pub fn vector_normalize3_d(input: Vector4d) -> Vector4d {
    let inv_len = 1.0 / scalar::sqrt_f64(vector_dot3_d(input, input));
    input.map(|v| v * inv_len)
}

/// The terms of the largest distance between two rigid transforms on a sphere with a radius `r`
/// (`acl_impl::rigid_error_terms_t`):
/// `error^2 = along_axis_sq + (inner_side + rotation_chord * r)^2`
///
/// The terms do not use the radius, thus one set of terms gives the error for each radius.
#[derive(Clone, Copy)]
pub struct RigidErrorTerms {
    /// The squared translation delta along the axis of the rotation delta
    pub along_axis_sq: f64,
    /// The translation delta in the plane of the rotation delta
    pub inner_side: f64,
    /// `2 * sin(a / 2)`: the largest distance that the rotation delta moves a point on the unit
    /// sphere
    pub rotation_chord: f64,
}

/// `calculate_rigid_error_terms_precise`: the terms of the largest distance between two rigid
/// transforms on a sphere, see [`RigidErrorTerms`]. The rotations must be normalized.
///
/// With `p` a point on the sphere, `R0`, `R1` the raw and lossy rotations, and `t0`, `t1` the raw
/// and lossy translations:
/// ```text
/// error(p) = |R1 * p + t1 - R0 * p - t0| = |(R1 * R0^-1 - I) * q + (t1 - t0)|
/// ```
/// with `q = R0 * p`, also on the sphere.
///
/// The rotation delta `R1 * R0^-1` moves `q` in the plane normal to its axis, by no more than the
/// chord. We split the translation delta into its parts along the axis and in the plane: the
/// largest error is when the move of `q` and the part in the plane point in the same direction.
/// The length of the translation delta and its part along the axis do not change with the frame,
/// thus we use the world frame and we do not rotate the translation delta.
pub fn rigid_error_terms_precise(
    raw_rotation: Quatd,
    raw_translation: Vector4d,
    lossy_rotation: Quatd,
    lossy_translation: Vector4d,
) -> RigidErrorTerms {
    let delta_translation: Vector4d =
        core::array::from_fn(|i| lossy_translation[i] - raw_translation[i]);
    let delta_translation_len_sq = vector_dot3_d(delta_translation, delta_translation);
    // We use the quaternion dot product to determine the cosine of the half angle between the raw
    // and lossy rotations. If the angle is very small, the absolute value of the dot product will
    // be very close to 1.0
    // Due to floating point precision, we use a threshold value (0.99999999999999822) to determine
    // if we have any delta between the two
    let raw_lossy_quat_dot = quat_dot_d(raw_rotation, lossy_rotation);
    let has_rotation_delta = raw_lossy_quat_dot.abs() < f64::from_bits(0x3fef_ffff_ffff_fff0);
    if !has_rotation_delta {
        return RigidErrorTerms {
            // If we have no rotation delta, then the transform error is just the translation error:
            // the delta length
            along_axis_sq: delta_translation_len_sq,
            inner_side: 0.0,
            rotation_chord: 0.0,
        };
    }
    // The axis of the rotation delta R1 * R0^-1, in the world frame
    // With the RTM multiplication order, quat_mul(R0^-1, R1) applies R0^-1 first, then R1
    let delta_rotation = quat_mul_d(quat_conjugate_d(raw_rotation), lossy_rotation);
    let rotation_axis = vector_normalize3_d(delta_rotation);
    // Using the unit circle to compute the sine of our half rotation angle
    // 1^2 = cos(a)^2 + sin(a)^2
    let half_sin_angle = scalar::sqrt_f64(1.0 - raw_lossy_quat_dot * raw_lossy_quat_dot);
    let along_axis = vector_dot3_d(delta_translation, rotation_axis);
    let along_axis_sq = along_axis * along_axis;
    let inner_side = scalar::sqrt_f64(max_d(delta_translation_len_sq - along_axis_sq, 0.0));
    RigidErrorTerms {
        along_axis_sq,
        inner_side,
        rotation_chord: half_sin_angle * 2.0,
    }
}

// `rtm::scalar_min` and `rtm::scalar_max`: `minss`/`maxss` (`minsd`/`maxsd`) with SSE, which return
// `rhs` when the inputs compare equal, and `std::min`/`std::max` otherwise, which return `lhs`.
// The two differ for zeros of different signs and for NaNs.

/// Returns the largest of the two inputs.
///
/// `rtm::scalar_max`.
pub fn max_d(lhs: f64, rhs: f64) -> f64 {
    #[cfg(acl_simd = "sse")]
    {
        if lhs > rhs { lhs } else { rhs }
    }
    #[cfg(not(acl_simd = "sse"))]
    {
        if lhs < rhs { rhs } else { lhs }
    }
}

/// Returns the smallest of the two inputs.
///
/// `rtm::scalar_min`.
pub fn min_d(lhs: f64, rhs: f64) -> f64 {
    #[cfg(acl_simd = "sse")]
    {
        if lhs < rhs { lhs } else { rhs }
    }
    #[cfg(not(acl_simd = "sse"))]
    {
        if rhs < lhs { rhs } else { lhs }
    }
}

/// Returns the largest of the two inputs.
///
/// `rtm::scalar_max`.
pub fn max_f(lhs: f32, rhs: f32) -> f32 {
    #[cfg(acl_simd = "sse")]
    {
        if lhs > rhs { lhs } else { rhs }
    }
    #[cfg(not(acl_simd = "sse"))]
    {
        if lhs < rhs { rhs } else { lhs }
    }
}

/// Returns the smallest of the two inputs.
///
/// `rtm::scalar_min`.
#[cfg_attr(acl_neon, expect(dead_code, reason = "NEON has its own vector_min"))]
pub fn min_f(lhs: f32, rhs: f32) -> f32 {
    #[cfg(acl_simd = "sse")]
    {
        if lhs < rhs { lhs } else { rhs }
    }
    #[cfg(not(acl_simd = "sse"))]
    {
        if rhs < lhs { rhs } else { lhs }
    }
}

/// `vminq_f32` lane: NaN if either input is NaN, and -0 is below +0.
#[cfg(acl_neon)]
fn neon_min(lhs: f32, rhs: f32) -> f32 {
    if lhs.is_nan() || rhs.is_nan() {
        f32::NAN
    } else if lhs == rhs {
        f32::from_bits(lhs.to_bits() | rhs.to_bits())
    } else if lhs < rhs {
        lhs
    } else {
        rhs
    }
}

/// `vmaxq_f32` lane: NaN if either input is NaN, and +0 is above -0.
#[cfg(acl_neon)]
fn neon_max(lhs: f32, rhs: f32) -> f32 {
    if lhs.is_nan() || rhs.is_nan() {
        f32::NAN
    } else if lhs == rhs {
        f32::from_bits(lhs.to_bits() & rhs.to_bits())
    } else if lhs > rhs {
        lhs
    } else {
        rhs
    }
}

/// `rtm::vector_min`: `_mm_min_ps`, `vminq_f32` or `scalar_min` lane by lane.
///
/// `scalar_min` has the semantics of `std::min`, as `pmin` that RTM uses with WASM: the WASM `min`
/// propagates NaN.
pub fn vector_min(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
    #[cfg(acl_neon)]
    let min = neon_min;
    #[cfg(not(acl_neon))]
    let min = min_f;
    let (lhs, rhs) = (lhs.to_array(), rhs.to_array());
    let [x, y, z, w]: [f32; 4] = core::array::from_fn(|i| min(lhs[i], rhs[i]));
    Vector4f::new(x, y, z, w)
}

/// `rtm::vector_max`: `_mm_max_ps`, `vmaxq_f32` or `scalar_max` lane by lane.
///
/// `scalar_max` has the semantics of `std::max`, as `pmax` that RTM uses with WASM: the WASM `max`
/// propagates NaN.
pub fn vector_max(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
    #[cfg(acl_neon)]
    let max = neon_max;
    #[cfg(not(acl_neon))]
    let max = max_f;
    let (lhs, rhs) = (lhs.to_array(), rhs.to_array());
    let [x, y, z, w]: [f32; 4] = core::array::from_fn(|i| max(lhs[i], rhs[i]));
    Vector4f::new(x, y, z, w)
}

/// `calculate_rigid_error_squared`: the squared error of the terms on a sphere with the provided
/// radius.
pub fn rigid_error_squared(terms: &RigidErrorTerms, sphere_radius: f64) -> f64 {
    let inner_full_side = terms.inner_side + terms.rotation_chord * sphere_radius;
    terms.along_axis_sq + inner_full_side * inner_full_side
}

/// `calculate_vq_error_squared_precise`: the largest squared distance between two VQ transforms on
/// a sphere.
///
/// The scale of the [`Vqvf`] transforms is not used. The result is exact: we find the point on the
/// sphere with the largest error.
pub fn vq_error_squared_precise(raw: &Vqvf, lossy: &Vqvf, sphere_radius: f64) -> f64 {
    // We use float64 for the added precision otherwise floating point noise in the rotation
    // can cause instability
    let terms = rigid_error_terms_precise(
        quat_normalize_d(quat_cast(raw.rotation)),
        vector_cast(raw.translation),
        quat_normalize_d(quat_cast(lossy.rotation)),
        vector_cast(lossy.translation),
    );
    rigid_error_squared(&terms, sphere_radius)
}

/// `calculate_vqs_error_squared_precise`: the largest squared distance between two VQS transforms
/// on a sphere, or a value above it. The uniform scale is in the w lane of the translation.
///
/// With `p` a point on the sphere and `s0`, `s1` the raw and lossy scales:
/// ```text
/// error(p) = |s1 * R1 * p - s0 * R0 * p + (t1 - t0)|
///          = |s0 * (R1 - R0) * p + (t1 - t0) + (s1 - s0) * R1 * p|
///         <= rigid error with a radius of |s0| * r, plus |s1 - s0| * r
/// ```
/// The same is true when we swap `s0` and `s1`. We return the smaller of the two bounds.
/// When the two scales are equal, the result is exact.
pub fn vqs_error_squared_precise(
    raw_rotation: Quatf,
    raw_translation_scale: Vector4f,
    lossy_rotation: Quatf,
    lossy_translation_scale: Vector4f,
    sphere_radius: f64,
) -> f64 {
    let raw_scale = f64::from(raw_translation_scale.w());
    let lossy_scale = f64::from(lossy_translation_scale.w());
    // We use float64 for the added precision otherwise floating point noise in the rotation
    // can cause instability
    // The terms do not use the radius, thus we compute them one time for the two radii
    let terms = rigid_error_terms_precise(
        quat_normalize_d(quat_cast(raw_rotation)),
        vector_cast(raw_translation_scale),
        quat_normalize_d(quat_cast(lossy_rotation)),
        vector_cast(lossy_translation_scale),
    );
    let scale_error = (lossy_scale - raw_scale).abs() * sphere_radius;
    let raw_rigid_error_sq = rigid_error_squared(&terms, raw_scale.abs() * sphere_radius);
    if scale_error == 0.0 {
        // The scales are equal, the result is exact
        return raw_rigid_error_sq;
    }
    let raw_rigid_error = scalar::sqrt_f64(raw_rigid_error_sq);
    let lossy_rigid_error = scalar::sqrt_f64(rigid_error_squared(
        &terms,
        lossy_scale.abs() * sphere_radius,
    ));
    let error = min_d(raw_rigid_error, lossy_rigid_error) + scale_error;
    error * error
}

// 3x3 matrices and `rtm::vqmf`

/// `rtm::matrix3x3f`: three axes, the w lanes are kept as RTM keeps them.
#[expect(clippy::struct_field_names, reason = "the axis names of RTM")]
#[derive(Clone, Copy, Debug)]
pub struct Matrix3x3 {
    pub x_axis: Vector4f,
    pub y_axis: Vector4f,
    pub z_axis: Vector4f,
}

impl Matrix3x3 {
    pub fn identity() -> Self {
        Self {
            x_axis: Vector4f::new(1.0, 0.0, 0.0, 0.0),
            y_axis: Vector4f::new(0.0, 1.0, 0.0, 0.0),
            z_axis: Vector4f::new(0.0, 0.0, 1.0, 0.0),
        }
    }

    /// `rtm::matrix_from_quat`
    pub fn from_quat(rotation: Quatf) -> Self {
        let [x, y, z, w] = rotation.to_array();
        let (x2, y2, z2) = (x + x, y + y, z + z);
        let (xx, xy, xz) = (x * x2, x * y2, x * z2);
        let (yy, yz, zz) = (y * y2, y * z2, z * z2);
        let (wx, wy, wz) = (w * x2, w * y2, w * z2);
        Self {
            x_axis: Vector4f::new(1.0 - (yy + zz), xy + wz, xz - wy, 0.0),
            y_axis: Vector4f::new(xy - wz, 1.0 - (xx + zz), yz + wx, 0.0),
            z_axis: Vector4f::new(xz + wy, yz - wx, 1.0 - (xx + yy), 0.0),
        }
    }

    /// Multiplies two 3x3 matrices.
    ///
    /// Multiplication order is as follow:
    /// `local_to_world = matrix_mul(local_to_object, object_to_world)`
    ///
    /// `rtm::matrix_mul`
    pub fn mul(lhs: &Self, rhs: &Self) -> Self {
        let row = |axis: Vector4f| {
            let tmp = axis.dup_x().mul(rhs.x_axis);
            let tmp = axis.dup_y().mul_add(rhs.y_axis, tmp);
            axis.dup_z().mul_add(rhs.z_axis, tmp)
        };
        Self {
            x_axis: row(lhs.x_axis),
            y_axis: row(lhs.y_axis),
            z_axis: row(lhs.z_axis),
        }
    }

    /// `rtm::matrix_transpose` (SSE2 shuffles, w lanes included).
    pub fn transpose(&self) -> Self {
        let [x0, y0, z0, _] = self.x_axis.to_array();
        let [x1, y1, z1, _] = self.y_axis.to_array();
        let [x2, y2, z2, w2] = self.z_axis.to_array();
        Self {
            x_axis: Vector4f::new(x0, x1, x2, z2),
            y_axis: Vector4f::new(y0, y1, y2, w2),
            z_axis: Vector4f::new(z0, z1, z2, z2),
        }
    }

    /// `rtm::matrix_mul_vector3`: multiplies a 3x3 matrix and a 3D vector.
    ///
    /// Multiplication order is as follow:
    /// `world_position = matrix_mul(local_vector, local_to_world)`
    pub fn mul_vector3(&self, vector: Vector4f) -> Vector4f {
        let tmp = vector.dup_x().mul(self.x_axis);
        let tmp = vector.dup_y().mul_add(self.y_axis, tmp);
        vector.dup_z().mul_add(self.z_axis, tmp)
    }
}

/// `k_vqmf_identity_scale_shear_flag`: a NaN in the w lane of the translation.
///
/// When the scale/shear part of a VQM transform is exactly the identity, the m22 slot can hold a
/// flag. Then the functions skip the scale/shear part. The other entries of the scale/shear part
/// hold their identity values: m00 = m11 = 1.0, and the entries that are not on the diagonal are
/// 0.0. When the m22 slot does not hold the flag, the scale/shear part can have any value, the
/// identity too.
///
/// The flag is a quiet NaN with a fixed payload. A valid scale/shear part is finite, thus m22
/// cannot have this value. The hardware does not make this payload: the default NaN is 0x7FC00000
/// (ARM, WASM) or 0xFFC00000 (x86).
/// The flag is a quiet NaN because x87 changes the bits of a signaling NaN.
/// The code reads m22 as a value only when it does not hold the flag.
const VQM_IDENTITY_FLAG: u32 = 0x7FC0_0001;

/// `rtm::vqmf`: a 3D rotation (quaternion), a 3D translation (vector), and a 3D scale/shear (3x3
/// matrix), with the third row of the matrix packed in the w lanes.
///
/// The scale/shear part can contain a non-uniform scale, shear, and a reflection. A point
/// transforms as follows: `p' = p * M * R + t`, with `M` the scale/shear matrix and `R` the
/// rotation matrix of the quaternion.
/// VQM transforms form a group: the multiplication and the inverse are well defined.
/// The multiplication is associative but not commutative, as with quaternions and matrices.
/// The rotation must be a normalized quaternion.
///
/// The w lanes hold the third row of `M`: m20 = `z_axis.x`, m21 = `z_axis.y`, and m22 = `z_axis.z`.
/// Thus the transform uses 4 registers.
///
/// Why VQM:
/// - Rotation, translation, and scale/shear do not interpolate in the same way. Thus VQM keeps them
///   separate.
/// - In an affine matrix, the scale/shear and the rotation mix in the upper 3x3 part.
///   More than one decomposition gives the same 3x3 part. Thus it is difficult to find them again.
/// - A quaternion is compact and numerically stable, and it interpolates well. Thus VQM keeps the
///   rotation as a quaternion.
///
/// Reference: "The VQM-Group and its Applications" by Michael Aristidou and Xin Li.
#[derive(Clone, Copy, Debug)]
pub struct Vqmf {
    pub rotation: Quatf,
    pub translation_m22: Vector4f,
    pub x_axis_m20: Vector4f,
    pub y_axis_m21: Vector4f,
}

fn with_w(vector: Vector4f, w: f32) -> Vector4f {
    let [x, y, z, _] = vector.to_array();
    Vector4f::new(x, y, z, w)
}

impl Vqmf {
    /// `rtm_impl::vqm_has_identity_scale_shear`: returns true if the m22 slot holds the flag: the
    /// scale/shear part is exactly the identity.
    ///
    /// The function compares the bits, not the value.
    pub fn has_identity_scale_shear(&self) -> bool {
        self.translation_m22.w().to_bits() == VQM_IDENTITY_FLAG
    }

    /// `rtm_impl::vqm_set_identity_scale_shear`: creates a VQM transform from a rotation quaternion
    /// and a translation. The scale/shear part is the identity and the m22 slot holds the flag.
    fn set_identity_scale_shear(rotation: Quatf, translation: Vector4f) -> Self {
        Self {
            rotation,
            translation_m22: with_w(translation, f32::from_bits(VQM_IDENTITY_FLAG)),
            x_axis_m20: Vector4f::new(1.0, 0.0, 0.0, 0.0),
            y_axis_m21: Vector4f::new(0.0, 1.0, 0.0, 0.0),
        }
    }

    /// `rtm_impl::vqm_set_no_flag`: creates a VQM transform from a rotation quaternion, a
    /// translation, and a 3x3 scale/shear matrix.
    ///
    /// The result does not hold the flag, even when the scale/shear matrix is the identity.
    pub fn set_no_flag(rotation: Quatf, translation: Vector4f, scale_shear: &Matrix3x3) -> Self {
        // The w lanes hold the third row of the scale/shear matrix
        let [m20, m21, m22, _] = scale_shear.z_axis.to_array();
        Self {
            rotation,
            translation_m22: with_w(translation, m22),
            x_axis_m20: with_w(scale_shear.x_axis, m20),
            y_axis_m21: with_w(scale_shear.y_axis, m21),
        }
    }

    /// `rtm::vqm_set(rotation, translation, scale)`: creates a VQM transform from a rotation
    /// quaternion, a translation, and a 3D scale. Without scale, the result holds the flag.
    pub fn from_vqv(transform: &Vqvf) -> Self {
        let [sx, sy, sz, _] = transform.scale.to_array();
        if sx == 1.0 && sy == 1.0 && sz == 1.0 {
            return Self::set_identity_scale_shear(transform.rotation, transform.translation);
        }
        Self {
            rotation: transform.rotation,
            translation_m22: with_w(transform.translation, sz),
            x_axis_m20: Vector4f::new(sx, 0.0, 0.0, 0.0),
            y_axis_m21: Vector4f::new(0.0, sy, 0.0, 0.0),
        }
    }

    /// `rtm_impl::vqm_get_scale_shear_no_flag`: the scale/shear part of a VQM transform as a 3x3
    /// matrix. The m22 slot must not hold the flag.
    pub fn scale_shear_no_flag(&self) -> Matrix3x3 {
        // The w lanes hold the third row of the scale/shear matrix
        let m20 = self.x_axis_m20.w();
        let m21 = self.y_axis_m21.w();
        let m22 = self.translation_m22.w();
        Matrix3x3 {
            x_axis: self.x_axis_m20,
            y_axis: self.y_axis_m21,
            z_axis: Vector4f::new(m20, m21, m22, m22),
        }
    }

    /// Returns the scale/shear part of a VQM transform as a 3x3 matrix.
    ///
    /// The matrix applies before the rotation: `p' = p * M * R + t`.
    ///
    /// `rtm::vqm_get_scale_shear`
    pub fn scale_shear(&self) -> Matrix3x3 {
        if self.has_identity_scale_shear() {
            Matrix3x3::identity()
        } else {
            self.scale_shear_no_flag()
        }
    }

    /// `rtm::vqm_mul`: multiplies two VQM transforms.
    ///
    /// Multiplication order is as follow:
    /// `local_to_world = vqm_mul(local_to_object, object_to_world)`
    ///
    /// Let `T1 = [v1, q1, M1]` and `T2 = [v2, q2, M2]`. `T1` transforms the point first, then `T2`
    /// transforms the result:
    /// ```text
    /// p'' = (p * M1 * R1 + v1) * M2 * R2 + v2
    /// p'' = p * M1 * R1 * M2 * R2 + v1 * M2 * R2 + v2
    /// ```
    /// The result is `T3 = [v3, q3, M3]` with `R3 = R1 * R2`. Then:
    /// ```text
    /// M3 * R1 * R2 = M1 * R1 * M2 * R2
    /// M3 = (M1 * R1) * (M2 * R1^T)
    /// v3 = v1 * M2 * R2 + v2
    /// ```
    /// The function builds `R1` once from `q1`. Then it computes `M1 * R1`, `M2 * R1^T`, and their
    /// product with matrix multiplications. A rotation of each row with the quaternion
    /// (`quat_mul_vector3`) gives the same result, but it is slower.
    ///
    /// The rotation of `T1` moves into `M3`. Thus `M3` can contain shear when `M1` and `M2` contain
    /// only scale. This is why VQV, which stores only a scale, does not form a group.
    pub fn mul(lhs: &Self, rhs: &Self) -> Self {
        let rotation = quat_mul(lhs.rotation, rhs.rotation);
        if rhs.has_identity_scale_shear() {
            // M2 = I, thus v3 = v1 * R2 + v2 and M3 = M1 * R1 * R1^T = M1
            // The result has the scale/shear part of lhs: the flag too, if lhs holds it
            let translation =
                quat_mul_vector3(lhs.translation_m22, rhs.rotation).add(rhs.translation_m22);
            return Self {
                rotation,
                translation_m22: with_w(translation, lhs.translation_m22.w()),
                x_axis_m20: lhs.x_axis_m20,
                y_axis_m21: lhs.y_axis_m21,
            };
        }
        let lhs_scale_shear = lhs.scale_shear();
        let rhs_scale_shear = rhs.scale_shear_no_flag();
        let translation = quat_mul_vector3(
            rhs_scale_shear.mul_vector3(lhs.translation_m22),
            rhs.rotation,
        )
        .add(rhs.translation_m22);
        // M3 = (M1 * R1) * (M2 * R1^T)
        // M1 * R1 does not depend on rhs, thus a chain of products (a hierarchy) has a shorter
        // dependency path
        let lhs_rotation = Matrix3x3::from_quat(lhs.rotation);
        let lhs_rotated = Matrix3x3::mul(&lhs_scale_shear, &lhs_rotation);
        let rhs_rotated = Matrix3x3::mul(&rhs_scale_shear, &lhs_rotation.transpose());
        let scale_shear = Matrix3x3::mul(&lhs_rotated, &rhs_rotated);
        Self::set_no_flag(rotation, translation, &scale_shear)
    }

    /// `rtm::vqm_normalize`: a VQM transform with the rotation part normalized.
    pub fn normalize(&self) -> Self {
        Self {
            rotation: self.rotation.normalize(),
            ..*self
        }
    }
}

// The x4 point transforms of the shell metric: each lane is one point.

/// Four points, one per lane: `xxxx`, `yyyy`, `zzzz`.
pub type Points4 = [Vector4f; 3];

/// `acl_impl::quat_mul_vector3_x4`: rotates four 3D vectors stored transposed, with one quaternion.
pub fn quat_mul_vector3_x4(points: Points4, rotation: Quatf) -> Points4 {
    // The equivalent for one vector: quat_mul(quat_mul(inv_rotation, vector_quat), rotation)
    let [vx, vy, vz] = points;
    let inv = rotation.conjugate().0;
    let rot = rotation.0;
    let (ix, iy, iz, iw) = (inv.dup_x(), inv.dup_y(), inv.dup_z(), inv.dup_w());
    let (rx, ry, rz, rw) = (rot.dup_x(), rot.dup_y(), rot.dup_z(), rot.dup_w());
    // temp = quat_mul(inv_rotation, vector_quat)
    // We know that the W of the vector is zero and so we can cut down a few operations
    //
    // The operations are in this order because Apple clang struggles to re-order the instructions
    // to minimize dependencies. Ideally, we want independent instructions to dispatch together to
    // facilitate simultaneous execution.
    // The terms with `vx` in `ty` and `tw` are negative. The inverse rotation is the conjugate,
    // thus (-inv_rotation.z) == rotation.z and (-inv_rotation.x) == rotation.x.
    let tx = vx.mul(iw);
    let ty = vx.mul(rz);
    let tz = vx.mul(iy);
    let tw = vx.mul(rx);
    let tx = vy.mul_add(iz, tx);
    let ty = vy.mul_add(iw, ty);
    let tz = vy.neg_mul_sub(ix, tz);
    let tw = vy.neg_mul_sub(iy, tw);
    let tx = vz.neg_mul_sub(iy, tx);
    let ty = vz.mul_add(ix, ty);
    let tz = vz.mul_add(iw, tz);
    let tw = vz.neg_mul_sub(iz, tw);
    // result = quat_mul(temp, rotation)
    // We know that the W of the result is discarded and so we can cut down a few operations
    let x = rw.mul(tx);
    let y = rw.mul(ty);
    let z = rw.mul(tz);
    let x = rx.mul_add(tw, x);
    let y = rx.neg_mul_sub(tz, y);
    let z = rx.mul_add(ty, z);
    let x = ry.mul_add(tz, x);
    let y = ry.mul_add(tw, y);
    let z = ry.neg_mul_sub(tx, z);
    let x = rz.neg_mul_sub(ty, x);
    let y = rz.mul_add(tx, y);
    let z = rz.mul_add(tw, z);
    [x, y, z]
}

fn add_translation(points: Points4, translation: Vector4f) -> Points4 {
    let [x, y, z] = points;
    [
        x.add(translation.dup_x()),
        y.add(translation.dup_y()),
        z.add(translation.dup_z()),
    ]
}

/// `acl_impl::vqv_mul_point3_no_scale_x4`: multiplies a VQV transform and four 3D points stored
/// transposed, ignoring the scale.
///
/// The equivalent for one point is
/// `vector_add(quat_mul_vector3(point, vqv.rotation), vqv.translation)`.
pub fn vqv_mul_point3_no_scale_x4(points: Points4, vqv: &Vqvf) -> Points4 {
    add_translation(quat_mul_vector3_x4(points, vqv.rotation), vqv.translation)
}

/// `acl_impl::vqv_mul_point3_x4`: multiplies a VQV transform and four 3D points stored transposed.
///
/// Multiplication order is as follow:
/// `world_position = vqv_mul_point3(local_position, local_to_world)`
///
/// The equivalent for one point is
/// `vector_add(quat_mul_vector3(vector_mul(vqv.scale, point), vqv.rotation), vqv.translation)`.
pub fn vqv_mul_point3_x4(points: Points4, vqv: &Vqvf) -> Points4 {
    let [x, y, z] = points;
    let scaled = [
        x.mul(vqv.scale.dup_x()),
        y.mul(vqv.scale.dup_y()),
        z.mul(vqv.scale.dup_z()),
    ];
    add_translation(quat_mul_vector3_x4(scaled, vqv.rotation), vqv.translation)
}

/// `acl_impl::vqs_mul_point3_x4`: multiplies a VQS transform and four 3D points stored transposed.
/// The uniform scale is in the w lane of the translation.
///
/// Multiplication order is as follow:
/// `world_position = vqs_mul_point3_x4(local_position, local_to_world)`
///
/// The equivalent for one point is
/// `vector_add(quat_mul_vector3(vector_mul(scale, point), rotation), translation_scale)`.
pub fn vqs_mul_point3_x4(points: Points4, rotation: Quatf, translation_scale: Vector4f) -> Points4 {
    let scale = translation_scale.dup_w();
    let [x, y, z] = points;
    add_translation(
        quat_mul_vector3_x4([x.mul(scale), y.mul(scale), z.mul(scale)], rotation),
        translation_scale,
    )
}

/// `acl_impl::vqm_mul_point3_x4`: multiplies a VQM transform and four 3D points stored transposed.
///
/// Multiplication order is as follow:
/// `world_position = vqm_mul_point3_x4(local_position, local_to_world)`
///
/// The equivalent for one point is `vqm_mul_point3(point, vqm)`: `p' = p * M * R + t`.
pub fn vqm_mul_point3_x4(points: Points4, vqm: &Vqmf) -> Points4 {
    let [px, py, pz] = points;
    let scaled = if vqm.has_identity_scale_shear() {
        // The flag tells that M is exactly the identity, thus p * M = p
        // This is the case for each transform without scale, we skip the matrix product
        points
    } else {
        // The row vector p multiplies M:
        // p * M = (p.x * M.x_axis) + (p.y * M.y_axis) + (p.z * M.z_axis)
        let m = vqm.scale_shear_no_flag();
        let x = px.mul(m.x_axis.dup_x());
        let y = px.mul(m.x_axis.dup_y());
        let z = px.mul(m.x_axis.dup_z());
        let x = py.mul_add(m.y_axis.dup_x(), x);
        let y = py.mul_add(m.y_axis.dup_y(), y);
        let z = py.mul_add(m.y_axis.dup_z(), z);
        let x = pz.mul_add(m.z_axis.dup_x(), x);
        let y = pz.mul_add(m.z_axis.dup_y(), y);
        let z = pz.mul_add(m.z_axis.dup_z(), z);
        [x, y, z]
    };
    // The xyz components of `translation_m22` hold the translation
    add_translation(
        quat_mul_vector3_x4(scaled, vqm.rotation),
        vqm.translation_m22,
    )
}

/// `acl_impl::vector_distance_squared3_x4`: the squared distances between four pairs of 3D points
/// stored transposed.
pub fn vector_distance_squared3_x4(lhs: Points4, rhs: Points4) -> Vector4f {
    let dx = lhs[0].sub(rhs[0]);
    let dy = lhs[1].sub(rhs[1]);
    let dz = lhs[2].sub(rhs[2]);
    dx.mul(dx).add(dy.mul(dy)).add(dz.mul(dz))
}

/// `itransform_metric::calculate_error_args::construct_sphere_shell`: the points on the rigid
/// shell, a sphere with the provided radius, stored transposed.
///
/// The X, Y, and Z lanes hold the points along the X, Y, and Z axes.
/// The W lane holds a point between the three axes.
pub fn sphere_shell(shell_distance: f32) -> Points4 {
    // The fourth point is between the three others
    // Because they are axis aligned, it is at 45 degrees on the XY, XZ, and YZ planes
    // (1, 1, 1) / sqrt(3) = (0.57735027, 0.57735027, 0.57735027)
    let mid = 0.577_350_27 * shell_distance;
    [
        Vector4f::new(shell_distance, 0.0, 0.0, mid),
        Vector4f::new(0.0, shell_distance, 0.0, mid),
        Vector4f::new(0.0, 0.0, shell_distance, mid),
    ]
}

/// `calculate_shell_error_squared` (3 points: the vq transforms use 2 points): the largest squared
/// distance between the raw and lossy points of the rigid shell, see [`sphere_shell`].
pub fn shell_error_squared(raw: Points4, lossy: Points4, is_vq: bool) -> f32 {
    let [x, y, z, _] = vector_distance_squared3_x4(raw, lossy).to_array();
    if is_vq {
        // Without a scale, two points are enough
        return max_f(x, y);
    }
    // Because we have a scale, we must measure all three axes. The fourth point is not used.
    // `vector_get_max_component(vector_set_w(error, 0.0))`
    vector_max_component([x, y, z, 0.0])
}

/// `rtm::vector_get_max_component` (SSE2 path).
pub fn vector_max_component(v: [f32; 4]) -> f32 {
    // max(xy, zw) then max(x, y) with the shuffles of RTM
    let zw_max = [max_f(v[0], v[2]), max_f(v[1], v[3])];
    max_f(zw_max[0], zw_max[1])
}

// `rtm::matrix3x4f`, `rtm::vqv_mul` and `rtm::vqsf`

/// `rtm::matrix3x4f`: three axes and a translation.
#[expect(clippy::struct_field_names, reason = "the axis names of RTM")]
#[derive(Clone, Copy, Debug)]
pub struct Matrix3x4 {
    pub x_axis: Vector4f,
    pub y_axis: Vector4f,
    pub z_axis: Vector4f,
    pub w_axis: Vector4f,
}

impl Matrix3x4 {
    /// `rtm::matrix_from_vqv`: converts a VQV transform into a 3x4 affine matrix.
    pub fn from_vqv(transform: &Vqvf) -> Self {
        let rotation = Matrix3x3::from_quat(transform.rotation);
        Self {
            x_axis: rotation.x_axis.mul(transform.scale.dup_x()),
            y_axis: rotation.y_axis.mul(transform.scale.dup_y()),
            z_axis: rotation.z_axis.mul(transform.scale.dup_z()),
            w_axis: transform.translation,
        }
    }

    /// Multiplies two 3x4 affine matrices.
    ///
    /// Multiplication order is as follow:
    /// `local_to_world = matrix_mul(local_to_object, object_to_world)`
    ///
    /// `rtm::matrix_mul`
    pub fn mul(lhs: &Self, rhs: &Self) -> Self {
        let row = |axis: Vector4f| {
            let tmp = axis.dup_x().mul(rhs.x_axis);
            let tmp = axis.dup_y().mul_add(rhs.y_axis, tmp);
            axis.dup_z().mul_add(rhs.z_axis, tmp)
        };
        Self {
            x_axis: row(lhs.x_axis),
            y_axis: row(lhs.y_axis),
            z_axis: row(lhs.z_axis),
            w_axis: rhs.w_axis.add(row(lhs.w_axis)),
        }
    }

    /// `rtm::matrix_remove_scale`: removes the 3D scale from a 3x4 affine matrix.
    ///
    /// Note that if the scaling is 0.0 for a particular axis, the original rotation axis cannot be
    /// recovered trivially and no attempt is done to do so. In theory, we could use the other axes
    /// to try and recover it.
    pub fn remove_scale(&self) -> Self {
        Self {
            x_axis: vector_normalize3_or(self.x_axis, self.x_axis),
            y_axis: vector_normalize3_or(self.y_axis, self.y_axis),
            z_axis: vector_normalize3_or(self.z_axis, self.z_axis),
            w_axis: self.w_axis,
        }
    }
}

/// `rtm::vector_normalize3(input, fallback)` with the default threshold.
///
/// If the squared length of the input is below the threshold, the fall back value is returned
/// instead.
pub fn vector_normalize3_or(input: Vector4f, fallback: Vector4f) -> Vector4f {
    let len_sq = vector_dot3(input, input);
    if len_sq >= 1.0e-8 {
        // `RTM_IMPL_VECTOR4F_NORMALIZE`: a division with SSE and WASM, a multiply by the reciprocal
        // otherwise
        #[cfg(not(any(acl_simd = "sse", acl_simd = "wasm")))]
        {
            input.mul_scalar(1.0 / scalar::sqrt(len_sq))
        }
        #[cfg(any(acl_simd = "sse", acl_simd = "wasm"))]
        {
            core::ops::Div::div(input, Vector4f::splat(scalar::sqrt(len_sq)))
        }
    } else {
        fallback
    }
}

fn vector_all_near_zero3(input: Vector4f) -> bool {
    let [x, y, z, _] = input.to_array();
    x.abs() <= 0.00001 && y.abs() <= 0.00001 && z.abs() <= 0.00001
}

/// `rtm_impl::quat_from_matrix`: converts a 3x3 matrix into a rotation quaternion.
///
/// The author of RTM would like to rework this function: we should be able to handle one axis with
/// zero scale by using the largest diagonal element, and to remove the case with trace > 0 as well
/// by always using the diagonal derivation. See here for details:
/// <https://www.euclideanspace.com/maths/geometry/rotations/conversions/matrixToQuaternion/>
pub fn quat_from_matrix(x_axis: Vector4f, y_axis: Vector4f, z_axis: Vector4f) -> Quatf {
    if vector_all_near_zero3(x_axis)
        || vector_all_near_zero3(y_axis)
        || vector_all_near_zero3(z_axis)
    {
        // Zero scale not supported, return the identity
        return Quatf::identity();
    }
    let rows = [x_axis.to_array(), y_axis.to_array(), z_axis.to_array()];
    let trace = rows[0][0] + rows[1][1] + rows[2][2];
    if trace > 0.0 {
        let trace_sqrt = scalar::sqrt(trace + 1.0);
        let half_inv_trace = (1.0 / trace_sqrt) * 0.5;
        let x = (rows[1][2] - rows[2][1]) * half_inv_trace;
        let y = (rows[2][0] - rows[0][2]) * half_inv_trace;
        let z = (rows[0][1] - rows[1][0]) * half_inv_trace;
        let w = trace_sqrt * 0.5;
        return Quatf::new(x, y, z, w).normalize();
    }
    let mut best = usize::from(rows[1][1] > rows[0][0]);
    if rows[2][2] > rows[best][best] {
        best = 2;
    }
    let next = (best + 1) % 3;
    let next_next = (next + 1) % 3;
    let pseudo_trace = 1.0 + rows[best][best] - rows[next][next] - rows[next_next][next_next];
    let pseudo_trace_sqrt = scalar::sqrt(pseudo_trace);
    let half_inv = (1.0 / pseudo_trace_sqrt) * 0.5;
    let mut values = [0.0_f32; 4];
    values[best] = pseudo_trace_sqrt * 0.5;
    values[next] = half_inv * (rows[best][next] + rows[next][best]);
    values[next_next] = half_inv * (rows[best][next_next] + rows[next_next][best]);
    values[3] = half_inv * (rows[next][next_next] - rows[next_next][next]);
    Quatf::new(values[0], values[1], values[2], values[3]).normalize()
}

/// The sign bit of each axis that [`vqv_mul`] flips, for a multiplication by -1.0.
#[inline]
fn scale_sign_bits(scale: Vector4f) -> Vector4f {
    let sign_bit = Vector4f::splat(-0.0);
    // Mask out the sign bit
    #[cfg(any(acl_simd = "sse", acl_simd = "wasm"))]
    {
        scale.and(sign_bit)
    }
    // `rtm::vector_sign`: 1.0 for a scale greater or equal to 0.0, which includes -0.0
    #[cfg(not(any(acl_simd = "sse", acl_simd = "wasm")))]
    {
        Vector4f::select(
            scale.greater_equal(Vector4f::zero()),
            Vector4f::zero(),
            sign_bit,
        )
    }
}

/// `rtm::vqv_mul`: multiplies two VQV transforms. With a negative scale, the product goes through
/// matrices.
///
/// Multiplication order is as follow: `local_to_world = vqv_mul(local_to_object, object_to_world)`
/// NOTE: When scale is present, multiplication will not properly handle skew/shear, use affine
/// matrices if you have issues.
pub fn vqv_mul(lhs: &Vqvf, rhs: &Vqvf) -> Vqvf {
    let min_scale = vector_min(lhs.scale, rhs.scale);
    let scale = lhs.scale.mul(rhs.scale);
    let [mx, my, mz, _] = min_scale.to_array();
    if mx < 0.0 || my < 0.0 || mz < 0.0 {
        // If we have negative scale, we go through a matrix
        let lhs_mtx = Matrix3x4::from_vqv(lhs);
        let rhs_mtx = Matrix3x4::from_vqv(rhs);
        let mut result = Matrix3x4::mul(&lhs_mtx, &rhs_mtx).remove_scale();
        let sign_bits = scale_sign_bits(scale);
        result.x_axis = result.x_axis.xor(sign_bits.dup_x());
        result.y_axis = result.y_axis.xor(sign_bits.dup_y());
        result.z_axis = result.z_axis.xor(sign_bits.dup_z());
        let rotation = quat_from_matrix(result.x_axis, result.y_axis, result.z_axis);
        return Vqvf {
            rotation,
            translation: result.w_axis,
            scale,
        };
    }
    Vqvf {
        rotation: quat_mul(lhs.rotation, rhs.rotation),
        translation: quat_mul_vector3(lhs.translation.mul(rhs.scale), rhs.rotation)
            .add(rhs.translation),
        scale,
    }
}

/// `rtm::vqs_mul`: multiplies two VQS transforms.
///
/// Multiplication order is as follow: `local_to_world = vqs_mul(local_to_object, object_to_world)`
pub fn vqs_mul(lhs: &Vqsf, rhs: &Vqsf) -> Vqsf {
    let rhs_scale = rhs.translation_scale.dup_w();
    let rotation = quat_mul(lhs.rotation, rhs.rotation);
    let translation = quat_mul_vector3(lhs.translation_scale.mul(rhs_scale), rhs.rotation)
        .add(rhs.translation_scale);
    let scale_w = lhs.translation_scale.mul(rhs.translation_scale);
    Vqsf {
        rotation,
        translation_scale: with_w(translation, scale_w.w()),
    }
}

/// `acl_impl::matrix_mul_point3_x4`: multiplies a 3x4 affine matrix and four 3D points stored
/// transposed.
///
/// Multiplication order is as follow:
/// `world_position = matrix_mul_point3_x4(local_position, local_to_world)`
///
/// Each lane uses the same operations in the same order as `rtm::matrix_mul_point3`. Thus each lane
/// gives the same result, unless the compiler merges a multiply and an add (FMA) in only one of the
/// two.
pub fn matrix_mul_point3_x4(points: Points4, mtx: &Matrix3x4) -> Points4 {
    let [px, py, pz] = points;
    // The equivalent for one point:
    // tmp0 = x * x_axis + y * y_axis
    // tmp1 = z * z_axis + w_axis
    // return tmp0 + tmp1
    let x = px.mul(mtx.x_axis.dup_x());
    let y = px.mul(mtx.x_axis.dup_y());
    let z = px.mul(mtx.x_axis.dup_z());
    let x = py.mul_add(mtx.y_axis.dup_x(), x);
    let y = py.mul_add(mtx.y_axis.dup_y(), y);
    let z = py.mul_add(mtx.y_axis.dup_z(), z);
    let x1 = pz.mul_add(mtx.z_axis.dup_x(), mtx.w_axis.dup_x());
    let y1 = pz.mul_add(mtx.z_axis.dup_y(), mtx.w_axis.dup_y());
    let z1 = pz.mul_add(mtx.z_axis.dup_z(), mtx.w_axis.dup_z());
    [x.add(x1), y.add(y1), z.add(z1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mirrored child of a parent whose scale is zero on one axis: the scale of the product is
    /// `-0.0` there. RTM flips the axis with the sign bit on SSE and WebAssembly, and with
    /// `vector_sign` elsewhere, which returns 1.0 for `-0.0`.
    #[test]
    fn vqv_mul_with_a_negative_zero_scale() {
        let lhs = Vqvf {
            // Every axis keeps a length without its X component, else the conversion of the matrix
            // to a quaternion gives the identity
            rotation: Quatf::new(0.1, 0.3, 0.5, 0.65_f32.sqrt()),
            translation: Vector4f::zero(),
            scale: Vector4f::new(-1.0, 1.0, 1.0, 0.0),
        };
        let rhs = Vqvf {
            rotation: Quatf::identity(),
            translation: Vector4f::zero(),
            scale: Vector4f::new(0.0, 1.0, 1.0, 0.0),
        };
        let result = vqv_mul(&lhs, &rhs);
        assert_eq!(
            result.scale.x().to_bits(),
            (-0.0_f32).to_bits(),
            "the scale of X is negative zero"
        );

        let product = Matrix3x4::mul(&Matrix3x4::from_vqv(&lhs), &Matrix3x4::from_vqv(&rhs));
        let mtx = product.remove_scale();
        let kept = quat_from_matrix(mtx.x_axis, mtx.y_axis, mtx.z_axis).to_array();
        let flipped_x_axis = Vector4f::zero().sub(mtx.x_axis);
        let flipped = quat_from_matrix(flipped_x_axis, mtx.y_axis, mtx.z_axis).to_array();
        assert_ne!(kept, flipped, "the sign of the X axis matters");
        let expected = if cfg!(any(acl_simd = "sse", acl_simd = "wasm")) {
            flipped
        } else {
            kept
        };
        assert_eq!(result.rotation.to_array(), expected, "rotation");
    }
}
