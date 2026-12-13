//! The RTM math used by compression, with the operation order of the RTM SSE2 code.
//!
//! Each function computes lane by lane what the RTM intrinsics compute: products, sums and
//! negations happen in the same order, thus the results have the same bits.

use crate::math::transform::{Vqsf, Vqvf};
use crate::math::{Quatf, Vector4f};

/// `rtm::quat_mul` (SSE2 path).
pub(crate) fn quat_mul(lhs: Quatf, rhs: Quatf) -> Quatf {
    let [lx, ly, lz, lw] = lhs.to_array();
    let [rx, ry, rz, rw] = rhs.to_array();
    // result0 = r.w * l + (r.x * l.wzyx ^ (0, -0, 0, -0))
    // result1 = (r.y * l.zwxy ^ (0, 0, -0, -0)) + (r.z * l.yxwz ^ (-0, 0, 0, -0))
    let x = (rw * lx + rx * lw) + (ry * lz + -(rz * ly));
    let y = (rw * ly + -(rx * lz)) + (ry * lw + rz * lx);
    let z = (rw * lz + rx * ly) + (-(ry * lx) + rz * lw);
    let w = (rw * lw + -(rx * lx)) + (-(ry * ly) + -(rz * lz));
    Quatf::new(x, y, z, w)
}

/// `rtm::quat_mul_vector3` (SSE2 path).
pub(crate) fn quat_mul_vector3(vector: Vector4f, rotation: Quatf) -> Vector4f {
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

/// `rtm::vector_dot3` (SSE2 path): `(x * x + y * y) + z * z`.
pub(crate) fn vector_dot3(lhs: Vector4f, rhs: Vector4f) -> f32 {
    let [lx, ly, lz, _] = lhs.to_array();
    let [rx, ry, rz, _] = rhs.to_array();
    (lx * rx + ly * ry) + lz * rz
}

/// `rtm::vector_length3`
pub(crate) fn vector_length3(input: Vector4f) -> f32 {
    vector_dot3(input, input).sqrt()
}

/// `rtm::vector_distance3`
pub(crate) fn vector_distance3(lhs: Vector4f, rhs: Vector4f) -> f32 {
    vector_length3(lhs.sub(rhs))
}

/// `rtm::vector_normalize3`: `input / sqrt(dot3(input, input))` on every lane.
pub(crate) fn vector_normalize3(input: Vector4f) -> Vector4f {
    input.div(Vector4f::splat(vector_length3(input)))
}

/// `rtm::vqv_mul_no_scale`
pub(crate) fn vqv_mul_no_scale(lhs: &Vqvf, rhs: &Vqvf) -> Vqvf {
    Vqvf {
        rotation: quat_mul(lhs.rotation, rhs.rotation),
        translation: quat_mul_vector3(lhs.translation, rhs.rotation).add(rhs.translation),
        scale: lhs.scale,
    }
}

/// `rtm::vqv_normalize`
pub(crate) fn vqv_normalize(input: &Vqvf) -> Vqvf {
    Vqvf {
        rotation: input.rotation.normalize(),
        ..*input
    }
}

/// `rtm::vqv_mul_point3_no_scale`
pub(crate) fn vqv_mul_point3_no_scale(point: Vector4f, vqv: &Vqvf) -> Vector4f {
    quat_mul_vector3(point, vqv.rotation).add(vqv.translation)
}

/// `rtm::vqv_mul_point3`
pub(crate) fn vqv_mul_point3(point: Vector4f, vqv: &Vqvf) -> Vector4f {
    quat_mul_vector3(vqv.scale.mul(point), vqv.rotation).add(vqv.translation)
}

// Double precision (`rtm::quatd`, `rtm::vector4d`): the SSE2 code works on pairs of lanes.

pub(crate) type Quatd = [f64; 4];
pub(crate) type Vector4d = [f64; 4];

pub(crate) fn quat_cast(input: Quatf) -> Quatd {
    input.to_array().map(f64::from)
}

pub(crate) fn vector_cast(input: Vector4f) -> Vector4d {
    input.to_array().map(f64::from)
}

/// `rtm::quat_dot` (SSE2 path): `(x * x + z * z) + (y * y + w * w)`.
pub(crate) fn quat_dot_d(lhs: Quatd, rhs: Quatd) -> f64 {
    (lhs[0] * rhs[0] + lhs[2] * rhs[2]) + (lhs[1] * rhs[1] + lhs[3] * rhs[3])
}

/// `rtm::quat_normalize`: `input * (1.0 / sqrt(dot))`.
pub(crate) fn quat_normalize_d(input: Quatd) -> Quatd {
    let inv_len = 1.0 / quat_dot_d(input, input).sqrt();
    input.map(|v| v * inv_len)
}

/// `rtm::quat_conjugate`
pub(crate) fn quat_conjugate_d(input: Quatd) -> Quatd {
    [-input[0], -input[1], -input[2], input[3]]
}

/// `rtm::quat_mul` (SSE2 path).
pub(crate) fn quat_mul_d(lhs: Quatd, rhs: Quatd) -> Quatd {
    let [lx, ly, lz, lw] = lhs;
    let [rx, ry, rz, rw] = rhs;
    let x = (rw * lx + rx * lw) + (ry * lz + -(rz * ly));
    let y = (rw * ly + -(rx * lz)) + (ry * lw + rz * lx);
    let z = (rw * lz + rx * ly) + (-(ry * lx) + rz * lw);
    let w = (rw * lw + -(rx * lx)) + (-(ry * ly) + -(rz * lz));
    [x, y, z, w]
}

/// `rtm::vector_dot3` (SSE2 path): `(x * x + y * y) + z * z`.
pub(crate) fn vector_dot3_d(lhs: Vector4d, rhs: Vector4d) -> f64 {
    (lhs[0] * rhs[0] + lhs[1] * rhs[1]) + lhs[2] * rhs[2]
}

/// `rtm::vector_normalize3`: `input * (1.0 / sqrt(dot3))`.
pub(crate) fn vector_normalize3_d(input: Vector4d) -> Vector4d {
    let inv_len = 1.0 / vector_dot3_d(input, input).sqrt();
    input.map(|v| v * inv_len)
}

/// `acl_impl::rigid_error_terms_t`
#[derive(Clone, Copy)]
pub(crate) struct RigidErrorTerms {
    pub along_axis_sq: f64,
    pub inner_side: f64,
    pub rotation_chord: f64,
}

/// `calculate_rigid_error_terms_precise`
pub(crate) fn rigid_error_terms_precise(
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
    let half_sin_angle = (1.0 - raw_lossy_quat_dot * raw_lossy_quat_dot).sqrt();
    let along_axis = vector_dot3_d(delta_translation, rotation_axis);
    let along_axis_sq = along_axis * along_axis;
    let inner_side = max_d(delta_translation_len_sq - along_axis_sq, 0.0).sqrt();
    RigidErrorTerms {
        along_axis_sq,
        inner_side,
        rotation_chord: half_sin_angle * 2.0,
    }
}

/// `rtm::scalar_max` (SSE2 `maxsd`): `lhs > rhs ? lhs : rhs`.
pub(crate) fn max_d(lhs: f64, rhs: f64) -> f64 {
    if lhs > rhs { lhs } else { rhs }
}

/// `rtm::scalar_min` (SSE2 `minsd`): `lhs < rhs ? lhs : rhs`.
pub(crate) fn min_d(lhs: f64, rhs: f64) -> f64 {
    if lhs < rhs { lhs } else { rhs }
}

/// `rtm::scalar_max` (SSE `maxss`): `lhs > rhs ? lhs : rhs`.
pub(crate) fn max_f(lhs: f32, rhs: f32) -> f32 {
    if lhs > rhs { lhs } else { rhs }
}

/// `rtm::scalar_min` (SSE `minss`): `lhs < rhs ? lhs : rhs`.
pub(crate) fn min_f(lhs: f32, rhs: f32) -> f32 {
    if lhs < rhs { lhs } else { rhs }
}

/// `_mm_min_ps(lhs, rhs)` lane by lane.
pub(crate) fn vector_min(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
    let (l, r) = (lhs.to_array(), rhs.to_array());
    let [x, y, z, w]: [f32; 4] = core::array::from_fn(|i| min_f(l[i], r[i]));
    Vector4f::new(x, y, z, w)
}

/// `_mm_max_ps(lhs, rhs)` lane by lane.
pub(crate) fn vector_max(lhs: Vector4f, rhs: Vector4f) -> Vector4f {
    let (l, r) = (lhs.to_array(), rhs.to_array());
    let [x, y, z, w]: [f32; 4] = core::array::from_fn(|i| max_f(l[i], r[i]));
    Vector4f::new(x, y, z, w)
}

/// `calculate_rigid_error_squared`
pub(crate) fn rigid_error_squared(terms: &RigidErrorTerms, sphere_radius: f64) -> f64 {
    let inner_full_side = terms.inner_side + terms.rotation_chord * sphere_radius;
    terms.along_axis_sq + inner_full_side * inner_full_side
}

/// `calculate_vq_error_squared_precise`
pub(crate) fn vq_error_squared_precise(raw: &Vqvf, lossy: &Vqvf, sphere_radius: f64) -> f64 {
    let terms = rigid_error_terms_precise(
        quat_normalize_d(quat_cast(raw.rotation)),
        vector_cast(raw.translation),
        quat_normalize_d(quat_cast(lossy.rotation)),
        vector_cast(lossy.translation),
    );
    rigid_error_squared(&terms, sphere_radius)
}

/// `calculate_vqs_error_squared_precise`: the uniform scale is in the w lane of the translation.
pub(crate) fn vqs_error_squared_precise(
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
    let raw_rigid_error = raw_rigid_error_sq.sqrt();
    let lossy_rigid_error = rigid_error_squared(&terms, lossy_scale.abs() * sphere_radius).sqrt();
    let error = min_d(raw_rigid_error, lossy_rigid_error) + scale_error;
    error * error
}

// 3x3 matrices and `rtm::vqmf`

/// `rtm::matrix3x3f`: three axes, the w lanes are kept as RTM keeps them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Matrix3x3 {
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
pub(crate) struct Vqmf {
    pub rotation: Quatf,
    pub translation_m22: Vector4f,
    pub x_axis_m20: Vector4f,
    pub y_axis_m21: Vector4f,
}

fn with_w(v: Vector4f, w: f32) -> Vector4f {
    let [x, y, z, _] = v.to_array();
    Vector4f::new(x, y, z, w)
}

impl Vqmf {
    pub fn identity() -> Self {
        Self::set_identity_scale_shear(Quatf::identity(), Vector4f::zero())
    }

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
pub(crate) type Points4 = [Vector4f; 3];

/// `acl_impl::quat_mul_vector3_x4`
pub(crate) fn quat_mul_vector3_x4(points: Points4, rotation: Quatf) -> Points4 {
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
pub(crate) fn vqv_mul_point3_no_scale_x4(points: Points4, vqv: &Vqvf) -> Points4 {
    add_translation(quat_mul_vector3_x4(points, vqv.rotation), vqv.translation)
}

/// `acl_impl::vqv_mul_point3_x4`
pub(crate) fn vqv_mul_point3_x4(points: Points4, vqv: &Vqvf) -> Points4 {
    let [x, y, z] = points;
    let scaled = [
        x.mul(vqv.scale.dup_x()),
        y.mul(vqv.scale.dup_y()),
        z.mul(vqv.scale.dup_z()),
    ];
    add_translation(quat_mul_vector3_x4(scaled, vqv.rotation), vqv.translation)
}

/// `acl_impl::vqs_mul_point3_x4`: the uniform scale is in the w lane of the translation.
pub(crate) fn vqs_mul_point3_x4(
    points: Points4,
    rotation: Quatf,
    translation_scale: Vector4f,
) -> Points4 {
    let scale = translation_scale.dup_w();
    let [x, y, z] = points;
    add_translation(
        quat_mul_vector3_x4([x.mul(scale), y.mul(scale), z.mul(scale)], rotation),
        translation_scale,
    )
}

/// `acl_impl::vqm_mul_point3_x4`
pub(crate) fn vqm_mul_point3_x4(points: Points4, vqm: &Vqmf) -> Points4 {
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
pub(crate) fn vector_distance_squared3_x4(lhs: Points4, rhs: Points4) -> Vector4f {
    let dx = lhs[0].sub(rhs[0]);
    let dy = lhs[1].sub(rhs[1]);
    let dz = lhs[2].sub(rhs[2]);
    dx.mul(dx).add(dy.mul(dy)).add(dz.mul(dz))
}

/// `itransform_metric::calculate_error_args::construct_sphere_shell`
pub(crate) fn sphere_shell(shell_distance: f32) -> Points4 {
    let mid = 0.577_350_27 * shell_distance;
    [
        Vector4f::new(shell_distance, 0.0, 0.0, mid),
        Vector4f::new(0.0, shell_distance, 0.0, mid),
        Vector4f::new(0.0, 0.0, shell_distance, mid),
    ]
}

/// `calculate_shell_error_squared` (3 points: the vq transforms use 2 points)
pub(crate) fn shell_error_squared(raw: Points4, lossy: Points4, is_vq: bool) -> f32 {
    let [x, y, z, _] = vector_distance_squared3_x4(raw, lossy).to_array();
    if is_vq {
        return max_f(x, y);
    }
    // `vector_get_max_component(vector_set_w(error, 0.0))`
    vector_max_component([x, y, z, 0.0])
}

/// `rtm::vector_get_max_component` (SSE2 path).
pub(crate) fn vector_max_component(v: [f32; 4]) -> f32 {
    // max(xy, zw) then max(x, y) with the shuffles of RTM
    let zw_max = [max_f(v[0], v[2]), max_f(v[1], v[3])];
    max_f(zw_max[0], zw_max[1])
}

// `rtm::matrix3x4f`, `rtm::vqv_mul` and `rtm::vqsf`

/// `rtm::matrix3x4f`: three axes and a translation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Matrix3x4 {
    pub x_axis: Vector4f,
    pub y_axis: Vector4f,
    pub z_axis: Vector4f,
    pub w_axis: Vector4f,
}

impl Matrix3x4 {
    pub fn identity() -> Self {
        Self {
            x_axis: Vector4f::new(1.0, 0.0, 0.0, 0.0),
            y_axis: Vector4f::new(0.0, 1.0, 0.0, 0.0),
            z_axis: Vector4f::new(0.0, 0.0, 1.0, 0.0),
            w_axis: Vector4f::new(0.0, 0.0, 0.0, 1.0),
        }
    }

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
pub(crate) fn vector_normalize3_or(input: Vector4f, fallback: Vector4f) -> Vector4f {
    let len_sq = vector_dot3(input, input);
    if len_sq >= 1.0e-8 {
        input.div(Vector4f::splat(len_sq.sqrt()))
    } else {
        fallback
    }
}

fn vector_all_near_zero3(input: Vector4f) -> bool {
    let [x, y, z, _] = input.to_array();
    x.abs() <= 0.00001 && y.abs() <= 0.00001 && z.abs() <= 0.00001
}

/// `rtm_impl::quat_from_matrix`
pub(crate) fn quat_from_matrix(x_axis: Vector4f, y_axis: Vector4f, z_axis: Vector4f) -> Quatf {
    if vector_all_near_zero3(x_axis)
        || vector_all_near_zero3(y_axis)
        || vector_all_near_zero3(z_axis)
    {
        return Quatf::identity();
    }
    let m = [x_axis.to_array(), y_axis.to_array(), z_axis.to_array()];
    let trace = m[0][0] + m[1][1] + m[2][2];
    if trace > 0.0 {
        let trace_sqrt = (trace + 1.0).sqrt();
        let half_inv_trace = (1.0 / trace_sqrt) * 0.5;
        let x = (m[1][2] - m[2][1]) * half_inv_trace;
        let y = (m[2][0] - m[0][2]) * half_inv_trace;
        let z = (m[0][1] - m[1][0]) * half_inv_trace;
        let w = trace_sqrt * 0.5;
        return Quatf::new(x, y, z, w).normalize();
    }
    let mut best = 0;
    if m[1][1] > m[0][0] {
        best = 1;
    }
    if m[2][2] > m[best][best] {
        best = 2;
    }
    let next = (best + 1) % 3;
    let next_next = (next + 1) % 3;
    let pseudo_trace = 1.0 + m[best][best] - m[next][next] - m[next_next][next_next];
    let pseudo_trace_sqrt = pseudo_trace.sqrt();
    let half_inv = (1.0 / pseudo_trace_sqrt) * 0.5;
    let mut values = [0.0_f32; 4];
    values[best] = pseudo_trace_sqrt * 0.5;
    values[next] = half_inv * (m[best][next] + m[next][best]);
    values[next_next] = half_inv * (m[best][next_next] + m[next_next][best]);
    values[3] = half_inv * (m[next][next_next] - m[next_next][next]);
    Quatf::new(values[0], values[1], values[2], values[3]).normalize()
}

/// `rtm::vqv_mul`: with a negative scale, the product goes through matrices.
pub(crate) fn vqv_mul(lhs: &Vqvf, rhs: &Vqvf) -> Vqvf {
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
pub(crate) fn vqs_mul(lhs: &Vqsf, rhs: &Vqsf) -> Vqsf {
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
pub(crate) fn matrix_mul_point3_x4(points: Points4, mtx: &Matrix3x4) -> Points4 {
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
