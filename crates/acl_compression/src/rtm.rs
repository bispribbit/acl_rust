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

/// `rtm::quat_mul_vector3`.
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
        let tx = fma(-vz, ny, fma(vx, rw, vy * nz));
        let ty = fma(vz, nx, fma(-vx, nz, vy * rw));
        let tz = fma(vz, rw, fma(vx, ny, -(vy * nx)));
        let tw = fma(-vz, nz, fma(-vx, nx, -(vy * ny)));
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
        let tx = (vx * rw + vy * nz) - vz * ny;
        let ty = (-(vx * nz) + vy * rw) + vz * nx;
        let tz = (vx * ny - vy * nx) + vz * rw;
        let tw = (-(vx * nx) - vy * ny) - vz * nz;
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
        let t0 = (vx * w + vy * -z) + vz * y;
        let t1 = (vx * z + vy * w) + vz * -x;
        let t2 = (vx * -y + vy * x) + vz * w;
        let t3 = (vx * x + vy * y) + vz * z;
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

/// `rtm::vqv_mul_no_scale`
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
pub fn quat_normalize_d(input: Quatd) -> Quatd {
    let inv_len = 1.0 / scalar::sqrt_f64(quat_dot_d(input, input));
    input.map(|v| v * inv_len)
}

/// `rtm::quat_conjugate`
pub fn quat_conjugate_d(input: Quatd) -> Quatd {
    [-input[0], -input[1], -input[2], input[3]]
}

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

/// `rtm::vector_normalize3`: `input * (1.0 / sqrt(dot3))`.
pub fn vector_normalize3_d(input: Vector4d) -> Vector4d {
    let inv_len = 1.0 / scalar::sqrt_f64(vector_dot3_d(input, input));
    input.map(|v| v * inv_len)
}

/// `acl_impl::rigid_error_terms_t`
#[derive(Clone, Copy)]
pub struct RigidErrorTerms {
    pub along_axis_sq: f64,
    pub inner_side: f64,
    pub rotation_chord: f64,
}

/// `calculate_rigid_error_terms_precise`
pub fn rigid_error_terms_precise(
    raw_rotation: Quatd,
    raw_translation: Vector4d,
    lossy_rotation: Quatd,
    lossy_translation: Vector4d,
) -> RigidErrorTerms {
    let delta_translation: Vector4d =
        core::array::from_fn(|i| lossy_translation[i] - raw_translation[i]);
    let delta_translation_len_sq = vector_dot3_d(delta_translation, delta_translation);
    let raw_lossy_quat_dot = quat_dot_d(raw_rotation, lossy_rotation);
    let has_rotation_delta = raw_lossy_quat_dot.abs() < f64::from_bits(0x3fef_ffff_ffff_fff0);
    if !has_rotation_delta {
        return RigidErrorTerms {
            along_axis_sq: delta_translation_len_sq,
            inner_side: 0.0,
            rotation_chord: 0.0,
        };
    }
    let delta_rotation = quat_mul_d(quat_conjugate_d(raw_rotation), lossy_rotation);
    let rotation_axis = vector_normalize3_d(delta_rotation);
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
pub fn vector_max(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
    #[cfg(acl_neon)]
    let max = neon_max;
    #[cfg(not(acl_neon))]
    let max = max_f;
    let (lhs, rhs) = (lhs.to_array(), rhs.to_array());
    let [x, y, z, w]: [f32; 4] = core::array::from_fn(|i| max(lhs[i], rhs[i]));
    Vector4f::new(x, y, z, w)
}

/// `calculate_rigid_error_squared`
pub fn rigid_error_squared(terms: &RigidErrorTerms, sphere_radius: f64) -> f64 {
    let inner_full_side = terms.inner_side + terms.rotation_chord * sphere_radius;
    terms.along_axis_sq + inner_full_side * inner_full_side
}

/// `calculate_vq_error_squared_precise`
pub fn vq_error_squared_precise(raw: &Vqvf, lossy: &Vqvf, sphere_radius: f64) -> f64 {
    let terms = rigid_error_terms_precise(
        quat_normalize_d(quat_cast(raw.rotation)),
        vector_cast(raw.translation),
        quat_normalize_d(quat_cast(lossy.rotation)),
        vector_cast(lossy.translation),
    );
    rigid_error_squared(&terms, sphere_radius)
}

/// `calculate_vqs_error_squared_precise`: the uniform scale is in the w lane of the translation.
pub fn vqs_error_squared_precise(
    raw_rotation: Quatf,
    raw_translation_scale: Vector4f,
    lossy_rotation: Quatf,
    lossy_translation_scale: Vector4f,
    sphere_radius: f64,
) -> f64 {
    let raw_scale = f64::from(raw_translation_scale.w());
    let lossy_scale = f64::from(lossy_translation_scale.w());
    let terms = rigid_error_terms_precise(
        quat_normalize_d(quat_cast(raw_rotation)),
        vector_cast(raw_translation_scale),
        quat_normalize_d(quat_cast(lossy_rotation)),
        vector_cast(lossy_translation_scale),
    );
    let scale_error = (lossy_scale - raw_scale).abs() * sphere_radius;
    let raw_rigid_error_sq = rigid_error_squared(&terms, raw_scale.abs() * sphere_radius);
    if scale_error == 0.0 {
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

    /// `rtm::matrix_mul_vector3`
    pub fn mul_vector3(&self, vector: Vector4f) -> Vector4f {
        let tmp = vector.dup_x().mul(self.x_axis);
        let tmp = vector.dup_y().mul_add(self.y_axis, tmp);
        vector.dup_z().mul_add(self.z_axis, tmp)
    }
}

/// `k_vqmf_identity_scale_shear_flag`: a NaN in the w lane of the translation.
const VQM_IDENTITY_FLAG: u32 = 0x7FC0_0001;

/// `rtm::vqmf`: a rotation, a translation and a 3x3 scale/shear matrix packed in the w lanes.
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
    pub fn has_identity_scale_shear(&self) -> bool {
        self.translation_m22.w().to_bits() == VQM_IDENTITY_FLAG
    }

    fn set_identity_scale_shear(rotation: Quatf, translation: Vector4f) -> Self {
        Self {
            rotation,
            translation_m22: with_w(translation, f32::from_bits(VQM_IDENTITY_FLAG)),
            x_axis_m20: Vector4f::new(1.0, 0.0, 0.0, 0.0),
            y_axis_m21: Vector4f::new(0.0, 1.0, 0.0, 0.0),
        }
    }

    /// `rtm_impl::vqm_set_no_flag`
    pub fn set_no_flag(rotation: Quatf, translation: Vector4f, scale_shear: &Matrix3x3) -> Self {
        let [m20, m21, m22, _] = scale_shear.z_axis.to_array();
        Self {
            rotation,
            translation_m22: with_w(translation, m22),
            x_axis_m20: with_w(scale_shear.x_axis, m20),
            y_axis_m21: with_w(scale_shear.y_axis, m21),
        }
    }

    /// `rtm::vqm_set(rotation, translation, scale)`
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

    /// `rtm_impl::vqm_get_scale_shear_no_flag`
    pub fn scale_shear_no_flag(&self) -> Matrix3x3 {
        let m20 = self.x_axis_m20.w();
        let m21 = self.y_axis_m21.w();
        let m22 = self.translation_m22.w();
        Matrix3x3 {
            x_axis: self.x_axis_m20,
            y_axis: self.y_axis_m21,
            z_axis: Vector4f::new(m20, m21, m22, m22),
        }
    }

    /// `rtm::vqm_get_scale_shear`
    pub fn scale_shear(&self) -> Matrix3x3 {
        if self.has_identity_scale_shear() {
            Matrix3x3::identity()
        } else {
            self.scale_shear_no_flag()
        }
    }

    /// `rtm::vqm_mul`
    pub fn mul(lhs: &Self, rhs: &Self) -> Self {
        let rotation = quat_mul(lhs.rotation, rhs.rotation);
        if rhs.has_identity_scale_shear() {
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
        let lhs_rotation = Matrix3x3::from_quat(lhs.rotation);
        let lhs_rotated = Matrix3x3::mul(&lhs_scale_shear, &lhs_rotation);
        let rhs_rotated = Matrix3x3::mul(&rhs_scale_shear, &lhs_rotation.transpose());
        let scale_shear = Matrix3x3::mul(&lhs_rotated, &rhs_rotated);
        Self::set_no_flag(rotation, translation, &scale_shear)
    }

    /// `rtm::vqm_normalize`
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

/// `acl_impl::quat_mul_vector3_x4`
pub fn quat_mul_vector3_x4(points: Points4, rotation: Quatf) -> Points4 {
    let [vx, vy, vz] = points;
    let inv = rotation.conjugate().0;
    let rot = rotation.0;
    let (ix, iy, iz, iw) = (inv.dup_x(), inv.dup_y(), inv.dup_z(), inv.dup_w());
    let (rx, ry, rz, rw) = (rot.dup_x(), rot.dup_y(), rot.dup_z(), rot.dup_w());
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

/// `acl_impl::vqv_mul_point3_no_scale_x4`
pub fn vqv_mul_point3_no_scale_x4(points: Points4, vqv: &Vqvf) -> Points4 {
    add_translation(quat_mul_vector3_x4(points, vqv.rotation), vqv.translation)
}

/// `acl_impl::vqv_mul_point3_x4`
pub fn vqv_mul_point3_x4(points: Points4, vqv: &Vqvf) -> Points4 {
    let [x, y, z] = points;
    let scaled = [
        x.mul(vqv.scale.dup_x()),
        y.mul(vqv.scale.dup_y()),
        z.mul(vqv.scale.dup_z()),
    ];
    add_translation(quat_mul_vector3_x4(scaled, vqv.rotation), vqv.translation)
}

/// `acl_impl::vqs_mul_point3_x4`: the uniform scale is in the w lane of the translation.
pub fn vqs_mul_point3_x4(points: Points4, rotation: Quatf, translation_scale: Vector4f) -> Points4 {
    let scale = translation_scale.dup_w();
    let [x, y, z] = points;
    add_translation(
        quat_mul_vector3_x4([x.mul(scale), y.mul(scale), z.mul(scale)], rotation),
        translation_scale,
    )
}

/// `acl_impl::vqm_mul_point3_x4`
pub fn vqm_mul_point3_x4(points: Points4, vqm: &Vqmf) -> Points4 {
    let [px, py, pz] = points;
    let scaled = if vqm.has_identity_scale_shear() {
        points
    } else {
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
    add_translation(
        quat_mul_vector3_x4(scaled, vqm.rotation),
        vqm.translation_m22,
    )
}

/// `acl_impl::vector_distance_squared3_x4`
pub fn vector_distance_squared3_x4(lhs: Points4, rhs: Points4) -> Vector4f {
    let dx = lhs[0].sub(rhs[0]);
    let dy = lhs[1].sub(rhs[1]);
    let dz = lhs[2].sub(rhs[2]);
    dx.mul(dx).add(dy.mul(dy)).add(dz.mul(dz))
}

/// `itransform_metric::calculate_error_args::construct_sphere_shell`
pub fn sphere_shell(shell_distance: f32) -> Points4 {
    let mid = 0.577_350_27 * shell_distance;
    [
        Vector4f::new(shell_distance, 0.0, 0.0, mid),
        Vector4f::new(0.0, shell_distance, 0.0, mid),
        Vector4f::new(0.0, 0.0, shell_distance, mid),
    ]
}

/// `calculate_shell_error_squared` (3 points: the vq transforms use 2 points)
pub fn shell_error_squared(raw: Points4, lossy: Points4, is_vq: bool) -> f32 {
    let [x, y, z, _] = vector_distance_squared3_x4(raw, lossy).to_array();
    if is_vq {
        return max_f(x, y);
    }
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
    /// `rtm::matrix_from_vqv`
    pub fn from_vqv(transform: &Vqvf) -> Self {
        let rotation = Matrix3x3::from_quat(transform.rotation);
        Self {
            x_axis: rotation.x_axis.mul(transform.scale.dup_x()),
            y_axis: rotation.y_axis.mul(transform.scale.dup_y()),
            z_axis: rotation.z_axis.mul(transform.scale.dup_z()),
            w_axis: transform.translation,
        }
    }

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

    /// `rtm::matrix_remove_scale`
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

/// `rtm_impl::quat_from_matrix`
pub fn quat_from_matrix(x_axis: Vector4f, y_axis: Vector4f, z_axis: Vector4f) -> Quatf {
    if vector_all_near_zero3(x_axis)
        || vector_all_near_zero3(y_axis)
        || vector_all_near_zero3(z_axis)
    {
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

/// `rtm::vqv_mul`: with a negative scale, the product goes through matrices.
pub fn vqv_mul(lhs: &Vqvf, rhs: &Vqvf) -> Vqvf {
    let min_scale = vector_min(lhs.scale, rhs.scale);
    let scale = lhs.scale.mul(rhs.scale);
    let [mx, my, mz, _] = min_scale.to_array();
    if mx < 0.0 || my < 0.0 || mz < 0.0 {
        let lhs_mtx = Matrix3x4::from_vqv(lhs);
        let rhs_mtx = Matrix3x4::from_vqv(rhs);
        let mut result = Matrix3x4::mul(&lhs_mtx, &rhs_mtx).remove_scale();
        let sign_bits = scale.and(Vector4f::splat(-0.0));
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

/// `rtm::vqs_mul`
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

/// `acl_impl::matrix_mul_point3_x4`
pub fn matrix_mul_point3_x4(points: Points4, mtx: &Matrix3x4) -> Points4 {
    let [px, py, pz] = points;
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
