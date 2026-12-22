// Rust translation of the Animation Compression Library (ACL).
// Copyright (c) 2017 Nicholas Frechette & Animation Compression Library contributors
// SPDX-License-Identifier: MIT (see LICENSE)

//! The error metric of transform compression: `transform_runtime_error_metric`, the built-in transform
//! adapters (`transform_adapters.h`) and the shell and precise metrics (`transform_metrics.h`).
//!
//! A transform of the runtime type is stored in an [`Xform`]: 4 vectors that the adapter interprets as
//! its own type, like the bytes of the C++ transform buffers.
#![expect(
    clippy::float_cmp,
    reason = "bit-exact port: these comparisons are exact in the C++ library, a tolerance would change the output"
)]
#![expect(
    clippy::inline_always,
    reason = "hot path: mirrors the C++ forced inlining; without it the compiler may not inline across the decompression and bit rate search loops"
)]
#![expect(
    clippy::indexing_slicing,
    reason = "hot path: bounds-checked access costs measurable speed against the C++ library; indices come from the clip layout"
)]

use super::compress::CompressError;
use super::rtm::{
    Matrix3x4, Points4, Vqmf, matrix_mul_point3_x4, quat_mul, shell_error_squared, sphere_shell,
    vq_error_squared_precise, vqm_mul_point3_x4, vqs_error_squared_precise, vqs_mul,
    vqs_mul_point3_x4, vqv_mul, vqv_mul_no_scale, vqv_mul_point3_no_scale_x4, vqv_mul_point3_x4,
};
use super::settings::{AdditiveClipFormat, TransformRuntimeType, TransformSpace};
use super::track_array::TrackArray;
use acl_core::math::transform::{Vqsf, Vqvf};
use acl_core::math::{Quatf, Vector4f};
use acl_core::types::{INVALID_TRACK_INDEX, TrackType};
use core::ops::{Add as _, Div as _, Mul as _, Neg as _, Sub as _};

/// Interface for a custom base format (`itransform_base_adapter_t`).
///
/// A base adapter combines each transform of a clip sample with the base, when the base format is
/// `custom`. See [`AdditiveClipFormat::Custom`] and [`TransformBase`].
///
/// Compression puts the base in the transform space of the clip first. Thus the base transform and
/// the clip transform that the adapter receives are in the same space. Then compression puts the
/// combined transforms in object space with the transform space of the clip.
/// The adapter combines one transform at a time: it does not use the transform hierarchy.
///
/// Compression calls [`TransformBaseAdapter::apply_base`] in its inner loops, with the raw samples
/// and with the lossy samples. The same input must always give the same output.
pub trait TransformBaseAdapter {
    /// Returns the unique name of the base adapter.
    fn name(&self) -> &str;
    /// Returns the default scale of the clip samples: 0.0 or 1.0.
    ///
    /// A track without scale (for example, a `vqf` track) gives this scale to each of its samples.
    /// Decompression returns this scale when the compressed tracks have no scale.
    /// The compressed data keeps one bit for the default scale, thus other values are not valid.
    ///
    /// Defaults to 1.0.
    fn default_scale(&self) -> f32 {
        1.0
    }
    /// Combines a transform of a clip sample with its base transform and returns the result.
    /// - `transform_index`: the index of the transform in the clip
    /// - `base_transform`: the base transform, in the transform space of the clip
    /// - `transform`: the transform of the clip sample, in the transform space of the clip
    ///
    /// Compression and the error measurement use the result as is: they do not normalize its
    /// rotation. Thus the measured error is the error of your runtime when it combines the
    /// transforms with the same function and does not normalize the result. If your runtime
    /// normalizes the result, normalize it here.
    fn apply_base(&self, transform_index: u32, base_transform: &Vqvf, transform: &Vqvf) -> Vqvf;
}

/// Describes the base of transform tracks (`transform_base_desc_t`): how each sample combines with
/// the base.
///
/// The transform tracks hold their space, see [`TrackArray::transform_space`].
/// Compression combines each sample with the base first, in the space of the transform tracks.
/// Then it puts the result in object space, where it measures the error.
/// The default value describes transform tracks that have no base.
#[derive(Clone, Copy, Default)]
pub struct TransformBase<'a> {
    /// How a sample combines with the base, see [`AdditiveClipFormat`].
    /// With `None`, the clip has no base and `tracks` must be `None`.
    ///
    /// Defaults to `None`.
    pub format: AdditiveClipFormat,
    /// The base transform tracks (`vqvf`, `vqf`, or `vqsf`). Their transform space must be `Local`.
    ///
    /// In mesh space, compression puts the base in mesh space with `vqv_mul` (the scale of a parent
    /// does not shear its children), then it combines each sample with the base in mesh space.
    /// In mesh rotation space, compression puts the rotations of the base in mesh space, then it
    /// combines each sample with the base: the rotations in mesh space, the translations and scales
    /// in local space.
    ///
    /// The base must have the same transform hierarchy as the clip.
    /// The base can have a different transform type and a different number of samples than the
    /// clip. A clip sample uses the base sample at the same normalized time, rounded to the nearest
    /// sample. Required when `format` is not `None`.
    ///
    /// Defaults to `None`.
    pub tracks: Option<&'a TrackArray>,
    /// The base adapter that combines each sample with the base, see [`TransformBaseAdapter`].
    /// Required when `format` is `Custom`, and must be `None` otherwise.
    /// The base adapter receives the base in the transform space of the clip.
    ///
    /// Defaults to `None`.
    pub adapter: Option<&'a dyn TransformBaseAdapter>,
}

impl TransformBase<'_> {
    /// `get_base_default_scale`: the default scale of the clip samples with this base, 0.0 or 1.0.
    /// With the `custom` base format, the base adapter gives the default scale.
    pub fn default_scale(&self) -> f32 {
        match (self.format, self.adapter) {
            (AdditiveClipFormat::Custom, Some(adapter)) => adapter.default_scale(),
            (format, _) => additive_default_scale(format),
        }
    }

    /// Returns whether or not the clip has a base.
    pub fn has_base(&self) -> bool {
        self.format != AdditiveClipFormat::None
    }

    /// `transform_base_desc_t::is_valid`: whether a base description is valid or not, for a clip in
    /// the specified transform space.
    ///
    /// It is valid if:
    /// - The mesh rotation space does not use the `relative` base format
    /// - With a base format, the base is a valid and non-empty list of transform tracks in local
    ///   space
    /// - Without a base format, the base is `None`
    /// - With the `custom` base format, the base adapter is not `None` and its default scale is 0.0
    ///   or 1.0
    /// - With another base format, the base adapter is `None`
    ///
    /// # Errors
    /// The C++ message when the base is not valid for a clip in `space`.
    pub fn is_valid(&self, space: TransformSpace) -> Result<(), &'static str> {
        if self.format == AdditiveClipFormat::Custom {
            let Some(adapter) = self.adapter else {
                return Err("The custom base format requires a base adapter");
            };
            let default_scale = adapter.default_scale();
            if default_scale != 0.0 && default_scale != 1.0 {
                return Err("The default scale of the base adapter must be 0.0 or 1.0");
            }
        } else if self.adapter.is_some() {
            return Err("A base adapter requires the custom base format");
        }
        // A relative base multiplies the whole transforms: the rotations and the translations are
        // in different spaces
        if space == TransformSpace::MeshRotation && self.format == AdditiveClipFormat::Relative {
            return Err("The mesh rotation space does not support the relative base format");
        }
        if self.format == AdditiveClipFormat::None {
            if self.tracks.is_some() {
                return Err("A base requires a base format");
            }
            return Ok(());
        }
        let Some(tracks) = self.tracks else {
            return Err("The base format requires a base");
        };
        tracks.is_valid()?;
        if tracks.is_empty() {
            return Err("The base cannot be empty");
        }
        if !tracks.track_type().is_transform() {
            return Err("The base must contain transform tracks");
        }
        if tracks.transform_space() != TransformSpace::Local {
            return Err("The base must be in local space");
        }
        Ok(())
    }
}

/// `get_additive_default_scale`: the default scale of a transform with the specified additive
/// format.
///
/// The scale of an `additive1` transform is an offset from 1.0, thus its default is 0.0.
/// The other formats use 1.0. With the `custom` format, the base adapter gives the default scale.
pub fn additive_default_scale(format: AdditiveClipFormat) -> f32 {
    if format == AdditiveClipFormat::Additive1 {
        0.0
    } else {
        1.0
    }
}

const fn vqv_set(rotation: Quatf, translation: Vector4f, scale: Vector4f) -> Vqvf {
    Vqvf {
        rotation,
        translation,
        scale,
    }
}

/// `acl::convert_to_relative`: a transform relative to its base transform (the `relative` format).
///
/// The result is `vqv_mul(transform, vqv_inverse(base))`.
pub fn convert_to_relative(base: &Vqvf, transform: &Vqvf) -> Vqvf {
    // rtm::vqv_inverse: if the scale of the base contains a zero, the result is undefined
    let inv_rotation = base.rotation.conjugate();
    let inv_scale = Vector4f::splat(1.0).div(base.scale);
    let inv_translation =
        super::rtm::quat_mul_vector3(base.translation.mul(inv_scale), inv_rotation).neg();
    vqv_mul(
        transform,
        &vqv_set(inv_rotation, inv_translation, inv_scale),
    )
}

/// `acl::convert_to_additive0`: an additive transform with the `additive0` format.
///
/// The rotation is: `quat_mul(transform.rotation, quat_conjugate(base.rotation))`.
pub fn convert_to_additive0(base: &Vqvf, transform: &Vqvf) -> Vqvf {
    vqv_set(
        quat_mul(transform.rotation, base.rotation.conjugate()),
        transform.translation.sub(base.translation),
        transform.scale.div(base.scale),
    )
}

/// `acl::convert_to_additive1`: an additive transform with the `additive1` format.
///
/// The rotation is: `quat_mul(quat_conjugate(base.rotation), transform.rotation)`.
/// The scale is an offset from 1.0.
pub fn convert_to_additive1(base: &Vqvf, transform: &Vqvf) -> Vqvf {
    let reciprocal = Vector4f::splat(1.0).div(base.scale);
    vqv_set(
        quat_mul(base.rotation.conjugate(), transform.rotation),
        transform.translation.sub(base.translation),
        transform.scale.mul(reciprocal).sub(Vector4f::splat(1.0)),
    )
}

/// `acl::apply_additive_to_base`: combines an additive transform with its base transform with the
/// given additive format.
///
/// With the `none` format, the function returns the additive transform.
/// The function does not support the `custom` format: it also returns the additive transform, a
/// [`TransformBaseAdapter`] combines the transforms with this format.
pub fn apply_additive_to_base(format: AdditiveClipFormat, base: &Vqvf, additive: &Vqvf) -> Vqvf {
    match format {
        AdditiveClipFormat::Relative => vqv_mul(additive, base),
        // `acl::transform_add0`: the scale is `base_scale * additive_scale`
        AdditiveClipFormat::Additive0 => vqv_set(
            quat_mul(additive.rotation, base.rotation),
            additive.translation.add(base.translation),
            additive.scale.mul(base.scale),
        ),
        // `acl::transform_add1`: the scale is `base_scale * (1.0 + additive_scale)`, and the
        // rotations multiply in the other order
        AdditiveClipFormat::Additive1 => vqv_set(
            quat_mul(base.rotation, additive.rotation),
            additive.translation.add(base.translation),
            Vector4f::splat(1.0).add(additive.scale).mul(base.scale),
        ),
        AdditiveClipFormat::None | AdditiveClipFormat::Custom => *additive,
    }
}

/// `acl::apply_additive_to_base_no_scale`: combines an additive transform with its base transform
/// with the given additive format, without the scale.
///
/// The `additive0` and `additive1` formats ignore the scale: the scale of the result is 1.0. The
/// `relative` format keeps the scale of the additive transform, and with the `none` format the
/// function returns the additive transform.
/// The function does not support the `custom` format, see [`apply_additive_to_base`].
pub fn apply_additive_to_base_no_scale(
    format: AdditiveClipFormat,
    base: &Vqvf,
    additive: &Vqvf,
) -> Vqvf {
    match format {
        AdditiveClipFormat::Relative => vqv_mul_no_scale(additive, base),
        AdditiveClipFormat::Additive0 => vqv_set(
            quat_mul(additive.rotation, base.rotation),
            additive.translation.add(base.translation),
            Vector4f::splat(1.0),
        ),
        AdditiveClipFormat::Additive1 => vqv_set(
            quat_mul(base.rotation, additive.rotation),
            additive.translation.add(base.translation),
            Vector4f::splat(1.0),
        ),
        AdditiveClipFormat::None | AdditiveClipFormat::Custom => *additive,
    }
}

/// A transform of the runtime type, see the module documentation.
#[derive(Clone, Copy, Debug)]
pub struct Xform(pub [Vector4f; 4]);

impl Default for Xform {
    fn default() -> Self {
        Self([Vector4f::zero(); 4])
    }
}

impl Xform {
    fn from_vqv(t: &Vqvf) -> Self {
        Self([
            t.rotation.to_vector(),
            t.translation,
            t.scale,
            Vector4f::zero(),
        ])
    }
    pub(crate) const fn vqv(&self) -> Vqvf {
        Vqvf {
            rotation: Quatf::from_vector(self.0[0]),
            translation: self.0[1],
            scale: self.0[2],
        }
    }
    fn from_vqs(t: &Vqsf) -> Self {
        Self([
            t.rotation.to_vector(),
            t.translation_scale,
            Vector4f::zero(),
            Vector4f::zero(),
        ])
    }
    pub(crate) const fn vqs(&self) -> Vqsf {
        Vqsf {
            rotation: Quatf::from_vector(self.0[0]),
            translation_scale: self.0[1],
        }
    }
    const fn from_vqm(t: &Vqmf) -> Self {
        Self([
            t.rotation.to_vector(),
            t.translation_m22,
            t.x_axis_m20,
            t.y_axis_m21,
        ])
    }
    const fn vqm(&self) -> Vqmf {
        Vqmf {
            rotation: Quatf::from_vector(self.0[0]),
            translation_m22: self.0[1],
            x_axis_m20: self.0[2],
            y_axis_m21: self.0[3],
        }
    }
    const fn from_matrix(t: &Matrix3x4) -> Self {
        Self([t.x_axis, t.y_axis, t.z_axis, t.w_axis])
    }
    const fn matrix(&self) -> Matrix3x4 {
        Matrix3x4 {
            x_axis: self.0[0],
            y_axis: self.0[1],
            z_axis: self.0[2],
            w_axis: self.0[3],
        }
    }
    pub(crate) const fn rotation(&self) -> Quatf {
        Quatf::from_vector(self.0[0])
    }
}

/// A built-in transform adapter (`builtin_transform_adapter`).
///
/// A transform adapter gives the operations of a runtime transform type to compression.
/// Compression uses them to put the transforms in object space and to measure the error:
/// - converting from [`Vqvf`] into the runtime transform type
/// - the product of two transforms
/// - taking local space transforms into object space
/// - transforming points
///
/// The runtime type is not the type of the raw tracks: compression converts each [`Vqvf`] source
/// transform into the runtime type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Adapter {
    /// VQ transforms: a rotation and a translation, stored as [`Vqvf`]. The scale is not used.
    /// Compression uses it when a clip has no scale.
    /// The product of two VQ transforms is exact and associative.
    Vq = 0,
    /// VQS transforms: a rotation, a translation, and a uniform scale, stored as [`Vqsf`].
    /// The source transforms must have a uniform scale: it comes from the X component of the
    /// [`Vqvf`] scale.
    /// The product of two VQS transforms is exact and associative: a uniform scale creates no
    /// shear.
    Vqs = 1,
    /// VQV transforms: a rotation, a translation, and a 3D scale, stored as [`Vqvf`].
    /// The product of two VQV transforms discards the shear, as in many game engines. Thus the
    /// product is not associative.
    Vqv = 2,
    /// VQM transforms: a rotation, a translation, and a 3x3 scale/shear matrix, stored as `Vqmf`.
    /// The product of two VQM transforms keeps the shear. Thus the product is exact and
    /// associative, and it gives exact object space transforms.
    Vqm = 3,
    /// 3x4 affine matrices, stored as `Matrix3x4`.
    /// The product of two matrices keeps the shear. Thus the product is exact and associative, and
    /// it gives exact object space transforms.
    Matrix = 4,
}

impl Adapter {
    /// The adapter of a `Policy` const parameter.
    #[inline(always)]
    pub(crate) const fn from_u8(value: u8) -> Self {
        match value {
            0 => Self::Vq,
            1 => Self::Vqs,
            2 => Self::Vqv,
            3 => Self::Vqm,
            _ => Self::Matrix,
        }
    }
}

/// A transform metric (`itransform_metric`) measures the error between a raw and a lossy transform.
///
/// It uses the transforms only through a transform adapter. Thus one metric can measure the error
/// of each runtime transform type that it supports.
///
/// We measure the error on a rigid shell around each transform: a sphere at a certain distance from
/// the transform. See `docs/error_metrics.md` of the C++ library for details.
/// A transform metric.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Metric {
    /// Measures the error on points of the rigid shell (`shell_transform_metric`).
    ///
    /// It transforms the points with the raw and lossy transforms and returns the largest distance.
    /// It supports every transform adapter. With a scale, it measures three points; without a scale
    /// (VQ), two points.
    /// The points give an approximation of the error. Use it with transforms that have a 3D scale
    /// or a shear (VQV, VQM, or a matrix). For VQ and VQS transforms, `Precise` gives the exact
    /// error.
    Shell = 0,
    /// Measures the exact largest error on the rigid shell, for VQ and VQS transforms
    /// (`precise_transform_metric`).
    ///
    /// It uses the rotation, the translation, and the uniform scale to find the point on the sphere
    /// with the largest error. It computes with float64.
    /// With a VQS transform, when the raw and lossy scales are not equal, the result can be above
    /// the exact error by no more than `|s1 - s0| * shell_distance`, see
    /// `vqs_error_squared_precise`. It supports only the `Vq` and `Vqs` transform adapters.
    Precise = 1,
}

impl Metric {
    /// The metric of a `Policy` const parameter.
    #[inline(always)]
    pub(crate) const fn from_u8(value: u8) -> Self {
        if value == 0 {
            Self::Shell
        } else {
            Self::Precise
        }
    }

    /// Returns whether or not the metric can measure the error of transforms that use the provided
    /// transform adapter.
    fn is_supported(self, adapter: Adapter) -> bool {
        self == Self::Shell || matches!(adapter, Adapter::Vq | Adapter::Vqs)
    }
}

impl Adapter {
    /// `transform_runtime_selector::get_builtin_adapter`: the built-in transform adapter of a
    /// runtime transform type, `None` with `Custom` and `Automatic`.
    const fn from_type(runtime_type: TransformRuntimeType) -> Option<Self> {
        match runtime_type {
            TransformRuntimeType::Vqf => Some(Self::Vq),
            TransformRuntimeType::Vqsf => Some(Self::Vqs),
            TransformRuntimeType::Vqvf => Some(Self::Vqv),
            TransformRuntimeType::Vqmf => Some(Self::Vqm),
            TransformRuntimeType::Matrix3x4f => Some(Self::Matrix),
            TransformRuntimeType::Custom | TransformRuntimeType::Automatic => None,
        }
    }

    /// `transform_math::from_vqv`: converts from [`Vqvf`] into the runtime transform type.
    #[inline(always)]
    pub fn convert(self, t: &Vqvf) -> Xform {
        match self {
            Self::Vq | Self::Vqv => Xform::from_vqv(t),
            Self::Vqs => Xform::from_vqs(&Vqsf::new(t.rotation, t.translation, t.scale.x())),
            Self::Vqm => Xform::from_vqm(&Vqmf::from_vqv(t)),
            Self::Matrix => Xform::from_matrix(&Matrix3x4::from_vqv(t)),
        }
    }

    /// `transform_math::mul`: multiplies two transforms.
    ///
    /// Multiplication order is as follow: `local_to_world = mul(local_to_object, object_to_world)`
    /// `transform_math::mul`
    #[inline(always)]
    pub fn mul(self, lhs: &Xform, rhs: &Xform) -> Xform {
        match self {
            Self::Vq => {
                let r = vqv_mul_no_scale(&lhs.vqv(), &rhs.vqv());
                Xform::from_vqv(&Vqvf {
                    rotation: r.rotation.normalize(),
                    ..r
                })
            }
            Self::Vqs => {
                let r = vqs_mul(&lhs.vqs(), &rhs.vqs());
                Xform::from_vqs(&Vqsf {
                    rotation: r.rotation.normalize(),
                    ..r
                })
            }
            Self::Vqv => {
                let r = vqv_mul(&lhs.vqv(), &rhs.vqv());
                Xform::from_vqv(&Vqvf {
                    rotation: r.rotation.normalize(),
                    ..r
                })
            }
            Self::Vqm => Xform::from_vqm(&Vqmf::mul(&lhs.vqm(), &rhs.vqm()).normalize()),
            Self::Matrix => Xform::from_matrix(&Matrix3x4::mul(&lhs.matrix(), &rhs.matrix())),
        }
    }

    /// `mul_mesh_rotation_impl`: the object transform of a transform in the mesh rotation space,
    /// see [`TransformSpace::MeshRotation`].
    ///
    /// The rotation of `transform` is in object space, its translation and scale are relative to
    /// its parent. We remove the parent object rotation from the rotation, then we multiply as in
    /// local space.
    /// The rotation of the result is the rotation of `transform`: the product of VQ, VQS, VQV, and
    /// VQM transforms multiplies the rotations as quaternions, thus the parent rotation cancels
    /// out. We copy it to remove the floating point noise. The scale and the shear do not change
    /// the rotation.
    #[inline(always)]
    pub(crate) fn mul_mesh_rotation(self, transform: &Xform, parent_object: &Xform) -> Xform {
        if self == Self::Matrix {
            // A matrix has no rotation that we can replace. `select` rejects this type in the mesh
            // rotation space, thus compression does not come here: it uses the local space product.
            return self.mul(transform, parent_object);
        }
        let mut local = *transform;
        local.0[0] = quat_mul(transform.rotation(), parent_object.rotation().conjugate())
            .normalize()
            .to_vector();
        let mut result = self.mul(&local, parent_object);
        result.0[0] = transform.0[0];
        result
    }

    /// `transform_math::mul_point3_x4`: multiplies a transform and four 3D points stored
    /// transposed.
    ///
    /// Multiplication order is as follow:
    /// `world_position = mul_point3_x4(local_position, local_to_world)`
    #[inline(always)]
    pub fn mul_point3_x4(self, points: Points4, t: &Xform) -> Points4 {
        match self {
            Self::Vq => vqv_mul_point3_no_scale_x4(points, &t.vqv()),
            Self::Vqs => vqs_mul_point3_x4(points, t.rotation(), t.0[1]),
            Self::Vqv => vqv_mul_point3_x4(points, &t.vqv()),
            Self::Vqm => vqm_mul_point3_x4(points, &t.vqm()),
            Self::Matrix => matrix_mul_point3_x4(points, &t.matrix()),
        }
    }
}

/// The transform adapter and the transform metric that compression uses for a clip
/// (`transform_runtime_selection`): the metric measures the transforms of the adapter.
#[derive(Clone, Copy, Debug)]
pub struct Selection {
    pub adapter: Adapter,
    pub metric: Metric,
}

impl Selection {
    /// `itransform_metric::calculate_error_squared`: the squared error between a raw and a lossy
    /// transform.
    ///
    /// - `shell_distance`: the distance from the transform to the rigid shell, the radius of the
    ///   sphere
    /// - `raw` and `lossy`: the transforms, in the runtime type of the adapter. They can be in
    ///   local or object space, both in the same space
    #[inline(always)]
    pub fn error_squared(self, shell_distance: f32, raw: &Xform, lossy: &Xform) -> f32 {
        match self.metric {
            Metric::Precise => {
                let radius = f64::from(shell_distance);
                let error_sq = if self.adapter == Adapter::Vqs {
                    vqs_error_squared_precise(
                        raw.rotation(),
                        raw.0[1],
                        lossy.rotation(),
                        lossy.0[1],
                        radius,
                    )
                } else {
                    // The VQ adapter stores a `Vqvf` and we do not use the scale
                    vq_error_squared_precise(&raw.vqv(), &lossy.vqv(), radius)
                };
                error_sq as f32
            }
            Metric::Shell => {
                let shell = sphere_shell(shell_distance);
                let raw_points = self.adapter.mul_point3_x4(shell, raw);
                let lossy_points = self.adapter.mul_point3_x4(shell, lossy);
                shell_error_squared(raw_points, lossy_points, self.adapter == Adapter::Vq)
            }
        }
    }
}

/// `transform_runtime_selector::select`: selects the transform adapter and the transform metric of
/// a clip.
/// - `runtime_type` and `metric`: the settings, without a metric we use the default of the type
/// - `source_type`: the track type of the raw tracks
/// - `has_scale`: whether or not the clip has a scale, after we apply the additive base (if any)
/// - `has_non_uniform_base_scale`: whether or not the additive base (if any) has a scale that is
///   not uniform
/// - `space`: the transform space of the clip
pub fn select(
    runtime_type: TransformRuntimeType,
    metric: Option<Metric>,
    source_type: TrackType,
    has_scale: bool,
    has_non_uniform_base_scale: bool,
    space: TransformSpace,
) -> Result<Selection, CompressError> {
    if runtime_type == TransformRuntimeType::Custom {
        return Err(CompressError::Unsupported);
    }
    // The mesh rotation space needs the rotation of each transform: a matrix has none
    if space == TransformSpace::MeshRotation && runtime_type == TransformRuntimeType::Matrix3x4f {
        return Err(CompressError::InvalidSettings(
            "The mesh rotation space does not support the 'matrix3x4f' and 'custom' transform runtime types",
        ));
    }
    if let (Some(metric), Some(adapter)) = (metric, Adapter::from_type(runtime_type))
        && !metric.is_supported(adapter)
    {
        return Err(CompressError::InvalidSettings(
            "The transform metric does not support the transform runtime type",
        ));
    }
    // The precise metric gives the exact error for VQ and VQS transforms.
    // The shell metric gives an approximation for the other types.
    let default_metric = |adapter: Adapter| match adapter {
        Adapter::Vq | Adapter::Vqs => Metric::Precise,
        _ => Metric::Shell,
    };
    // Without scale, each built-in runtime transform type gives the same transforms: we use the
    // cheapest. We keep the selected type when the transform metric does not support VQ transforms.
    if !has_scale && metric.is_none_or(|m| m.is_supported(Adapter::Vq)) {
        return Ok(Selection {
            adapter: Adapter::Vq,
            metric: metric.unwrap_or(Metric::Precise),
        });
    }
    // The compressor keeps the lossy scale uniform only with `vqsf` raw tracks
    // An additive base with a scale that is not uniform gives a scale that is not uniform
    let can_use_vqsf = source_type == TrackType::Vqsf && !has_non_uniform_base_scale;
    let adapter = match runtime_type {
        TransformRuntimeType::Automatic => {
            if can_use_vqsf {
                Adapter::Vqs
            } else {
                Adapter::Vqm
            }
        }
        TransformRuntimeType::Vqsf if !can_use_vqsf => {
            return Err(CompressError::InvalidSettings(
                "The 'vqsf' transform runtime type requires 'vqsf' raw tracks and an additive base with a uniform scale",
            ));
        }
        other => Adapter::from_type(other).ok_or(CompressError::Unsupported)?,
    };
    let metric = metric.unwrap_or_else(|| default_metric(adapter));
    if !metric.is_supported(adapter) {
        return Err(CompressError::InvalidSettings(
            "The transform metric does not support the transform runtime type",
        ));
    }
    Ok(Selection { adapter, metric })
}

/// The error metric of a clip (`transform_runtime_error_metric`), with the transform adapter and
/// the transform metric that the compression settings select:
/// - the transform adapter converts and composes the transforms
/// - the transform metric measures the error
/// - the additive base applies to the [`Vqvf`] source transforms, before the conversion
///
/// It holds two selections: one for a clip with scale, one for a clip without scale.
/// Compression knows whether the clip has scale only after it compacts the constant sub-tracks.
/// Until then, it calls [`ErrorMetric::set_clip_has_scale`] with `true` and the functions with
/// scale use the selection with scale. After, a clip without scale uses the selection without scale
/// for all functions.
///
/// The bit rate search does not use the functions of this type in its inner loops: it uses the
/// selections directly, see [`ErrorMetric::selection`].
/// `transform_runtime_error_metric`
pub struct ErrorMetric<'a> {
    /// The adapter and the metric of a clip with scale
    scale_selection: Selection,
    /// The adapter and the metric of a clip without scale
    no_scale_selection: Selection,
    /// Whether the functions with scale use the selection with scale
    use_scale_selection: bool,
    /// The base of the clip: with the `custom` format, its adapter combines each transform with it
    base: TransformBase<'a>,
    /// The transform space of the raw tracks: in mesh rotation space, we compose the transforms
    /// with the mesh rotation product, see [`TransformSpace::MeshRotation`]
    space: TransformSpace,
    base_has_scale: bool,
}

/// `find_base_scale`: whether the base has a scale, and whether it is not uniform.
pub fn find_base_scale(base: &TrackArray) -> (bool, bool) {
    let identity_scale = Vector4f::splat(1.0);
    let mut is_identity = [true; 3];
    let mut is_uniform = true;
    let num_samples = base.num_samples_per_track();
    for track in base.tracks() {
        for sample_index in 0..num_samples {
            let [x, y, z, _] = track
                .transform_sample(sample_index, identity_scale)
                .scale
                .to_array();
            is_identity[0] &= x == 1.0;
            is_identity[1] &= y == 1.0;
            is_identity[2] &= z == 1.0;
            is_uniform &= !x.is_nan() && y == x && z == x;
        }
    }
    (!is_identity.iter().all(|&v| v), !is_uniform)
}

/// `transform_tracks_have_scale`: whether or not transform tracks have a scale that is not the
/// default scale. The default scale is 0.0 or 1.0, see [`TransformBase::default_scale`].
pub fn transform_tracks_have_scale(tracks: &TrackArray, default_scale_value: f32) -> bool {
    if tracks.is_empty() || !tracks.track_type().is_transform() {
        return false;
    }
    let default_scale = Vector4f::splat(default_scale_value);
    let mut is_default = [true; 3];
    for track in tracks.tracks() {
        for sample_index in 0..tracks.num_samples_per_track() {
            let [x, y, z, _] = track
                .transform_sample(sample_index, default_scale)
                .scale
                .to_array();
            is_default[0] &= x == default_scale_value;
            is_default[1] &= y == default_scale_value;
            is_default[2] &= z == default_scale_value;
        }
    }
    !is_default.iter().all(|&v| v)
}

impl<'a> ErrorMetric<'a> {
    /// `get_settings_error_metric`: the error metric that measures the error of transform tracks as
    /// compression does with these settings.
    ///
    /// It knows whether the clip has scale from the raw tracks and the additive base.
    ///
    /// # Errors
    /// When the settings are not valid for these tracks.
    pub fn new(
        runtime_type: TransformRuntimeType,
        metric: Option<Metric>,
        tracks: &TrackArray,
        base: TransformBase<'a>,
    ) -> Result<Self, CompressError> {
        if base.format == AdditiveClipFormat::Custom && base.adapter.is_none() {
            return Err(CompressError::InvalidSettings(
                "The custom base format requires a base adapter",
            ));
        }
        // An additive base with scale gives a clip with scale
        // An additive base with a scale that is not uniform gives a scale that is not uniform
        let (base_has_scale, base_has_non_uniform_scale) = match base.tracks {
            Some(base_tracks) if base.has_base() && !base_tracks.is_empty() => {
                find_base_scale(base_tracks)
            }
            _ => (false, false),
        };
        // An empty track array has no type, we use vqvf
        let source_type = if tracks.is_empty() {
            TrackType::Vqvf
        } else {
            tracks.track_type()
        };
        let space = tracks.transform_space();
        let scale_selection = select(
            runtime_type,
            metric,
            source_type,
            true,
            base_has_non_uniform_scale,
            space,
        )?;
        let no_scale_selection = select(
            runtime_type,
            metric,
            source_type,
            false,
            base_has_non_uniform_scale,
            space,
        )?;
        let mut result = Self {
            scale_selection,
            no_scale_selection,
            use_scale_selection: true,
            base,
            space,
            base_has_scale,
        };
        result.set_clip_has_scale(transform_tracks_have_scale(tracks, base.default_scale()));
        Ok(result)
    }

    /// Sets whether or not the clip has scale, before we apply the additive base.
    ///
    /// Without scale in the clip and in the additive base, the functions with scale use the
    /// selection without scale.
    pub const fn set_clip_has_scale(&mut self, clip_has_scale: bool) {
        self.use_scale_selection = clip_has_scale || self.base_has_scale;
    }

    /// Returns the adapter and the metric that the functions use.
    pub const fn selection(&self, has_scale: bool) -> Selection {
        if has_scale && self.use_scale_selection {
            self.scale_selection
        } else {
            self.no_scale_selection
        }
    }

    /// `convert_transforms`: converts the dirty local transforms from [`Vqvf`] into the runtime
    /// transform type.
    /// - `dirty`: the indices of the transforms that need the conversion
    /// - `transforms` and `out`: a full pose, one value for each transform of the clip
    pub fn convert_transforms(
        &self,
        has_scale: bool,
        dirty: &[u32],
        transforms: &[Vqvf],
        out: &mut [Xform],
    ) {
        let adapter = self.selection(has_scale).adapter;
        for &index in dirty {
            out[index as usize] = adapter.convert(&transforms[index as usize]);
        }
    }

    /// `local_to_object_space`: takes local space transforms into object space.
    /// - `dirty`: the indices of the transforms that need it, a parent transform comes before its
    ///   children in the list
    /// - `parents`: the parent index of every transform, [`INVALID_TRACK_INDEX`] represents a root
    ///   transform with no parent
    /// - `local`: the local space transforms, in the runtime transform type
    pub fn local_to_object_space(
        &self,
        has_scale: bool,
        dirty: &[u32],
        parents: &[u32],
        local: &[Xform],
        out: &mut [Xform],
    ) {
        let adapter = self.selection(has_scale).adapter;
        let mesh_rotation = self.space == TransformSpace::MeshRotation;
        for &index in dirty {
            let index = index as usize;
            let parent = parents[index];
            out[index] = if parent == INVALID_TRACK_INDEX {
                // The root has no parent: its local and object space transforms are equal
                local[index]
            } else if mesh_rotation {
                adapter.mul_mesh_rotation(&local[index], &out[parent as usize])
            } else {
                adapter.mul(&local[index], &out[parent as usize])
            };
        }
    }

    /// `apply_additive_to_base`: combines the dirty local transforms with their base, in place.
    ///
    /// This is called when a clip has an additive base, before `convert_transforms`: the additive
    /// applies to the [`Vqvf`] source transforms. With the `custom` format, the base adapter
    /// combines them.
    pub fn apply_additive_to_base(
        &self,
        has_scale: bool,
        dirty: &[u32],
        base: &[Vqvf],
        local: &mut [Vqvf],
    ) {
        for &index in dirty {
            let i = index as usize;
            local[i] = match (self.base.adapter, has_scale) {
                (Some(adapter), true) if self.base.format == AdditiveClipFormat::Custom => {
                    adapter.apply_base(index, &base[i], &local[i])
                }
                (Some(adapter), false) if self.base.format == AdditiveClipFormat::Custom => {
                    // The clip and the base have no scale: the result has no scale
                    let r = adapter.apply_base(index, &base[i], &local[i]);
                    Vqvf {
                        scale: Vector4f::splat(1.0),
                        ..r
                    }
                }
                (_, true) => apply_additive_to_base(self.base.format, &base[i], &local[i]),
                (_, false) => {
                    apply_additive_to_base_no_scale(self.base.format, &base[i], &local[i])
                }
            };
        }
    }

    /// `calculate_error_squared`: the squared error between a raw and a lossy transform.
    /// `calculate_error_squared`
    pub fn error_squared(
        &self,
        has_scale: bool,
        shell_distance: f32,
        raw: &Xform,
        lossy: &Xform,
    ) -> f32 {
        self.selection(has_scale)
            .error_squared(shell_distance, raw, lossy)
    }
}

#[cfg(test)]
mod tests {
    use super::super::pre_process::{
        PreProcessPrecisionPolicy, PreProcessSettings, pre_process_track_list,
    };
    use super::super::rtm::{Matrix3x3, quat_mul_vector3};
    use super::super::settings::CompressionSettings;
    use super::super::track::{Track, TrackDescTransform, TrackSamples};
    use super::*;
    use alloc::vec::Vec;

    // Ports of `test_transform_adapters.cpp`, `test_transform_metrics.cpp`,
    // `test_transform_runtime.cpp` and of the shear and `vqm_mul_point3_x4` tests of
    // `test_transform_error_metrics.cpp`. Rust has no custom adapters or metrics, no legacy
    // error metrics, and no names or hashes for the adapters and the metrics.

    const NUM_TRANSFORMS: usize = 3;

    /// Two code paths with the same math can round differently: one path can merge a multiply and
    /// an add (FMA) and not the other. Thus the tests use a small threshold.
    const ROUNDING_THRESHOLD: f32 = 1.0E-5;

    /// Each transform is the child of the previous one.
    const PARENT_INDICES: [u32; NUM_TRANSFORMS] = [INVALID_TRACK_INDEX, 0, 1];
    const DIRTY_INDICES: [u32; NUM_TRANSFORMS] = [0, 1, 2];

    const SHELL_DISTANCE: f32 = 3.0;
    const NUM_PAIRS: u16 = 6;

    /// `rtm::quat_from_euler`
    fn quat_from_euler(pitch: f32, yaw: f32, roll: f32) -> Quatf {
        let (sp, cp) = (libm::sinf(pitch * 0.5), libm::cosf(pitch * 0.5));
        let (sy, cy) = (libm::sinf(yaw * 0.5), libm::cosf(yaw * 0.5));
        let (sr, cr) = (libm::sinf(roll * 0.5), libm::cosf(roll * 0.5));
        Quatf::new(
            cr * sp * sy - sr * cp * cy,
            -cr * sp * cy - sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        )
    }

    fn vector3(x: f32, y: f32, z: f32) -> Vector4f {
        Vector4f::new(x, y, z, 0.0)
    }

    fn near_equal3(lhs: Vector4f, rhs: Vector4f, threshold: f32) -> bool {
        let lhs = lhs.to_array();
        let rhs = rhs.to_array();
        (0..3).all(|i| (lhs[i] - rhs[i]).abs() <= threshold)
    }

    fn near_equal4(lhs: Vector4f, rhs: Vector4f, threshold: f32) -> bool {
        let lhs = lhs.to_array();
        let rhs = rhs.to_array();
        (0..4).all(|i| (lhs[i] - rhs[i]).abs() <= threshold)
    }

    fn quat_near_equal(lhs: Quatf, rhs: Quatf, threshold: f32) -> bool {
        near_equal4(lhs.to_vector(), rhs.to_vector(), threshold)
    }

    fn distance3(lhs: Vector4f, rhs: Vector4f) -> f32 {
        let lhs = lhs.to_array();
        let rhs = rhs.to_array();
        let (dx, dy, dz) = (lhs[0] - rhs[0], lhs[1] - rhs[1], lhs[2] - rhs[2]);
        libm::sqrtf(dx * dx + dy * dy + dz * dz)
    }

    /// `rtm::vqv_mul_point3_no_scale`
    fn vqv_mul_point3_no_scale(point: Vector4f, transform: &Vqvf) -> Vector4f {
        quat_mul_vector3(point, transform.rotation).add(transform.translation)
    }

    /// `rtm::vqv_mul_point3`
    fn vqv_mul_point3(point: Vector4f, transform: &Vqvf) -> Vector4f {
        quat_mul_vector3(transform.scale.mul(point), transform.rotation).add(transform.translation)
    }

    /// `rtm::vqs_mul_point3`
    fn vqs_mul_point3(point: Vector4f, transform: &Vqsf) -> Vector4f {
        let scale = transform.translation_scale.w();
        quat_mul_vector3(point.mul_scalar(scale), transform.rotation)
            .add(transform.translation_scale)
    }

    /// `rtm::vqm_mul_point3`
    fn vqm_mul_point3(point: Vector4f, transform: &Vqmf) -> Vector4f {
        let scale_shear = transform.scale_shear();
        quat_mul_vector3(scale_shear.mul_vector3(point), transform.rotation)
            .add(transform.translation_m22)
    }

    /// `rtm::matrix_mul_point3`
    fn matrix_mul_point3(point: Vector4f, transform: &Matrix3x4) -> Vector4f {
        let [x, y, z, _] = point.to_array();
        transform
            .x_axis
            .mul_scalar(x)
            .add(transform.y_axis.mul_scalar(y))
            .add(transform.z_axis.mul_scalar(z))
            .add(transform.w_axis)
    }

    /// Three transforms with rotation, translation, and scale. With a uniform scale, the VQS
    /// adapter can use them.
    fn make_transforms(is_uniform_scale: bool) -> [Vqvf; NUM_TRANSFORMS] {
        let scale = |uniform: f32, x: f32, y: f32, z: f32| {
            if is_uniform_scale {
                vector3(uniform, uniform, uniform)
            } else {
                vector3(x, y, z)
            }
        };
        [
            vqv_set(
                quat_from_euler(0.3, 1.1, -0.4),
                vector3(1.0, -2.0, 0.5),
                scale(1.5, 1.5, 0.5, 2.0),
            ),
            vqv_set(
                quat_from_euler(-0.7, 0.2, 0.9),
                vector3(0.25, 3.0, -1.5),
                scale(0.75, 0.8, 1.7, 1.1),
            ),
            vqv_set(
                quat_from_euler(1.4, -0.6, 0.1),
                vector3(-0.5, 0.75, 2.0),
                scale(1.25, 2.2, 0.9, 0.6),
            ),
        ]
    }

    /// Four points stored transposed: (3, 0, 0), (0, 3, 0), (0, 0, 3), (1.5, -2, 0.5).
    fn test_points() -> Points4 {
        [
            Vector4f::new(3.0, 0.0, 0.0, 1.5),
            Vector4f::new(0.0, 3.0, 0.0, -2.0),
            Vector4f::new(0.0, 0.0, 3.0, 0.5),
        ]
    }

    /// One point of four points stored transposed.
    fn get_point(points: Points4, point_index: usize) -> Vector4f {
        vector3(
            points[0].to_array()[point_index],
            points[1].to_array()[point_index],
            points[2].to_array()[point_index],
        )
    }

    fn check_same_points(points0: Points4, points1: Points4, threshold: f32) {
        for axis in 0..3 {
            assert!(
                near_equal4(points0[axis], points1[axis], threshold),
                "axis {axis}: {points0:?} != {points1:?}"
            );
        }
    }

    /// A chain of tracks with one sample each, to build an error metric of a runtime type.
    fn make_track_list(transforms: &[Vqvf], is_vqs: bool) -> TrackArray {
        let tracks = transforms
            .iter()
            .zip(0_u32..)
            .map(|(transform, index)| {
                let desc = TrackDescTransform {
                    output_index: index,
                    parent_index: PARENT_INDICES[index as usize],
                    ..TrackDescTransform::default()
                };
                let samples = if is_vqs {
                    TrackSamples::Vqs(alloc::vec![Vqsf::new(
                        transform.rotation,
                        transform.translation,
                        transform.scale.x(),
                    )])
                } else {
                    TrackSamples::Vqv(alloc::vec![*transform])
                };
                Track::new_transform(desc, samples, 30.0)
            })
            .collect();
        TrackArray::from_tracks(tracks)
    }

    /// `local_to_object_space` of the error metric of a runtime type.
    fn local_to_object_space(
        runtime_type: TransformRuntimeType,
        track_list: &TrackArray,
        expected_adapter: Adapter,
        local: &[Xform],
    ) -> Vec<Xform> {
        let metric = ErrorMetric::new(runtime_type, None, track_list, TransformBase::default())
            .expect("the runtime type is valid");
        assert_eq!(
            metric.selection(true).adapter,
            expected_adapter,
            "adapter of {runtime_type:?}"
        );
        let mut object = alloc::vec![Xform::default(); local.len()];
        metric.local_to_object_space(true, &DIRTY_INDICES, &PARENT_INDICES, local, &mut object);
        object
    }

    /// `check_builtin_adapter`: the math that all built-in adapters share. Rust has no transform
    /// size, `is_associative`, `needs_conversion` or `identity` to check: the identity is the
    /// conversion of the identity.
    fn check_builtin_adapter(
        adapter: Adapter,
        runtime_type: TransformRuntimeType,
        is_associative: bool,
        is_uniform_scale: bool,
    ) {
        assert_eq!(
            Adapter::from_type(runtime_type),
            Some(adapter),
            "type of {adapter:?}"
        );

        let transforms_vqv = make_transforms(is_uniform_scale);
        let transforms = transforms_vqv.map(|transform| adapter.convert(&transform));
        let transform_points = |transform: &Xform| adapter.mul_point3_x4(test_points(), transform);

        // The product with the identity does not change the transform
        let identity = adapter.convert(&Vqvf::identity());
        let result = adapter.mul(&transforms[0], &identity);
        check_same_points(
            transform_points(&result),
            transform_points(&transforms[0]),
            1.0E-5,
        );
        let result = adapter.mul(&identity, &transforms[0]);
        check_same_points(
            transform_points(&result),
            transform_points(&transforms[0]),
            1.0E-5,
        );

        // The product transforms a point as the two transforms in sequence do. VQV discards the
        // shear, thus this is not true for VQV transforms with a rotation and a 3D scale.
        if is_associative {
            let result = adapter.mul(&transforms[0], &transforms[1]);
            let points_in_1 = transform_points(&transforms[0]);
            check_same_points(
                transform_points(&result),
                adapter.mul_point3_x4(points_in_1, &transforms[1]),
                1.0E-4,
            );

            // (t0 * t1) * t2 == t0 * (t1 * t2)
            let product01 = adapter.mul(&transforms[0], &transforms[1]);
            let product012_left = adapter.mul(&product01, &transforms[2]);
            let product12 = adapter.mul(&transforms[1], &transforms[2]);
            let product012_right = adapter.mul(&transforms[0], &product12);
            check_same_points(
                transform_points(&product012_left),
                transform_points(&product012_right),
                1.0E-4,
            );
        }

        // 'local_to_object_space' gives the same result as a chain of 'mul' calls
        let track_list = make_track_list(&transforms_vqv, adapter == Adapter::Vqs);
        let object_transforms =
            local_to_object_space(runtime_type, &track_list, adapter, &transforms);
        let expected1 = adapter.mul(&transforms[1], &transforms[0]);
        let expected2 = adapter.mul(&transforms[2], &expected1);
        let expected_object_transforms = [transforms[0], expected1, expected2];
        for (object, expected) in object_transforms.iter().zip(&expected_object_transforms) {
            check_same_points(
                transform_points(object),
                transform_points(expected),
                ROUNDING_THRESHOLD,
            );
        }
    }

    /// `transform adapter names`: Rust has no names or hashes, each built-in adapter has its own
    /// runtime type.
    #[test]
    fn transform_adapter_types() {
        let types = [
            (TransformRuntimeType::Vqf, Adapter::Vq),
            (TransformRuntimeType::Vqsf, Adapter::Vqs),
            (TransformRuntimeType::Vqvf, Adapter::Vqv),
            (TransformRuntimeType::Vqmf, Adapter::Vqm),
            (TransformRuntimeType::Matrix3x4f, Adapter::Matrix),
        ];
        for (runtime_type, adapter) in types {
            assert_eq!(
                Adapter::from_type(runtime_type),
                Some(adapter),
                "{runtime_type:?}"
            );
        }
        assert_eq!(
            Adapter::from_type(TransformRuntimeType::Custom),
            None,
            "custom"
        );
        assert_eq!(
            Adapter::from_type(TransformRuntimeType::Automatic),
            None,
            "automatic"
        );
    }

    #[test]
    fn vqf_transform_adapter() {
        let adapter = Adapter::Vq;
        check_builtin_adapter(adapter, TransformRuntimeType::Vqf, true, false);

        // The VQ adapter does not use the scale
        let transforms = make_transforms(false);
        let converted = transforms.map(|transform| adapter.convert(&transform));
        let points = adapter.mul_point3_x4(test_points(), &converted[0]);
        for point_index in 0..4 {
            let expected_point =
                vqv_mul_point3_no_scale(get_point(test_points(), point_index), &transforms[0]);
            assert!(
                near_equal3(get_point(points, point_index), expected_point, 1.0E-5),
                "point {point_index}"
            );
        }

        let product = adapter.mul(&converted[0], &converted[1]).vqv();
        let expected_product = vqv_mul_no_scale(&transforms[0], &transforms[1]);
        assert!(
            quat_near_equal(
                product.rotation,
                expected_product.rotation.normalize(),
                ROUNDING_THRESHOLD
            ),
            "rotation"
        );
        assert!(
            near_equal3(
                product.translation,
                expected_product.translation,
                ROUNDING_THRESHOLD
            ),
            "translation"
        );
    }

    #[test]
    fn vqsf_transform_adapter() {
        let adapter = Adapter::Vqs;
        check_builtin_adapter(adapter, TransformRuntimeType::Vqsf, true, true);

        let transforms_vqv = make_transforms(true);
        let transforms = transforms_vqv.map(|transform| adapter.convert(&transform).vqs());

        // The conversion keeps the uniform scale in W
        for (transform, transform_vqv) in transforms.iter().zip(&transforms_vqv) {
            assert!(
                quat_near_equal(transform.rotation, transform_vqv.rotation, 0.0),
                "rotation"
            );
            assert!(
                near_equal3(transform.translation_scale, transform_vqv.translation, 0.0),
                "translation"
            );
            assert!(
                (transform.translation_scale.w() - transform_vqv.scale.x()).abs() <= 0.0,
                "scale"
            );
        }

        let points = adapter.mul_point3_x4(test_points(), &adapter.convert(&transforms_vqv[0]));
        for point_index in 0..4 {
            let point = get_point(points, point_index);
            let expected_point =
                vqs_mul_point3(get_point(test_points(), point_index), &transforms[0]);
            assert!(
                near_equal3(point, expected_point, 1.0E-5),
                "point {point_index}"
            );

            // With a uniform scale, VQS and VQV give the same point
            let vqv_point =
                vqv_mul_point3(get_point(test_points(), point_index), &transforms_vqv[0]);
            assert!(
                near_equal3(point, vqv_point, 1.0E-5),
                "vqv point {point_index}"
            );
        }
    }

    #[test]
    fn vqvf_transform_adapter() {
        let adapter = Adapter::Vqv;
        check_builtin_adapter(adapter, TransformRuntimeType::Vqvf, false, false);

        let transforms = make_transforms(false);
        let converted = transforms.map(|transform| adapter.convert(&transform));
        let points = adapter.mul_point3_x4(test_points(), &converted[0]);
        for point_index in 0..4 {
            let expected_point =
                vqv_mul_point3(get_point(test_points(), point_index), &transforms[0]);
            assert!(
                near_equal3(get_point(points, point_index), expected_point, 1.0E-5),
                "point {point_index}"
            );
        }

        // The product is the RTM product, it discards the shear
        let product = adapter.mul(&converted[0], &converted[1]).vqv();
        let expected_product = vqv_mul(&transforms[0], &transforms[1]);
        assert!(
            quat_near_equal(
                product.rotation,
                expected_product.rotation.normalize(),
                ROUNDING_THRESHOLD
            ),
            "rotation"
        );
        assert!(
            near_equal3(
                product.translation,
                expected_product.translation,
                ROUNDING_THRESHOLD
            ),
            "translation"
        );
        assert!(
            near_equal3(product.scale, expected_product.scale, ROUNDING_THRESHOLD),
            "scale"
        );
    }

    /// The part with the custom VQM adapter is not ported: Rust has no custom adapters.
    #[test]
    fn vqmf_transform_adapter() {
        let adapter = Adapter::Vqm;
        check_builtin_adapter(adapter, TransformRuntimeType::Vqmf, true, false);

        let transforms_vqv = make_transforms(false);
        let transforms = transforms_vqv.map(|transform| adapter.convert(&transform));
        let points = adapter.mul_point3_x4(test_points(), &transforms[0]);
        for point_index in 0..4 {
            let point = get_point(points, point_index);
            let expected_point =
                vqm_mul_point3(get_point(test_points(), point_index), &transforms[0].vqm());
            assert!(
                near_equal3(point, expected_point, 1.0E-5),
                "point {point_index}"
            );

            // Without a parent, VQM and VQV give the same point
            let vqv_point =
                vqv_mul_point3(get_point(test_points(), point_index), &transforms_vqv[0]);
            assert!(
                near_equal3(point, vqv_point, 1.0E-5),
                "vqv point {point_index}"
            );
        }
    }

    #[test]
    fn matrix3x4f_transform_adapter() {
        let adapter = Adapter::Matrix;
        check_builtin_adapter(adapter, TransformRuntimeType::Matrix3x4f, true, false);

        let transforms = make_transforms(false).map(|transform| adapter.convert(&transform));

        // Each lane uses the same operations as rtm::matrix_mul_point3
        let points = adapter.mul_point3_x4(test_points(), &transforms[0]);
        for point_index in 0..4 {
            let expected_point = matrix_mul_point3(
                get_point(test_points(), point_index),
                &transforms[0].matrix(),
            );
            assert!(
                near_equal3(
                    get_point(points, point_index),
                    expected_point,
                    ROUNDING_THRESHOLD
                ),
                "point {point_index}"
            );
        }
    }

    /// A raw transform and a lossy transform near it.
    struct TransformPair {
        raw: Vqvf,
        lossy: Vqvf,
    }

    /// `make_transform_pair` of `test_transform_metrics.cpp`: the lossy transform has a small error
    /// in the rotation, the translation, and the scale.
    fn make_transform_pair(
        pair_index: u16,
        is_uniform_scale: bool,
        has_scale_error: bool,
    ) -> TransformPair {
        let index = f32::from(pair_index);
        let offset = index * 0.37;
        let raw_rotation = quat_from_euler(0.3 + offset, 1.1 - offset, -0.4 + 0.5 * offset);
        let delta_rotation =
            quat_from_euler(0.002 * f32::from(pair_index % 3), 0.003, -0.001 * index);
        let raw_translation = vector3(1.0 + offset, -2.0, 0.5 * offset);
        let delta_translation = vector3(0.001, -0.002 * index, 0.0015);

        let scale = 1.5 + 0.25 * index;
        let raw_scale = if is_uniform_scale {
            Vector4f::splat(scale)
        } else {
            vector3(scale, 0.5, 2.0)
        };
        let scale_error = if has_scale_error {
            0.004 * f32::from(pair_index + 1)
        } else {
            0.0
        };
        let lossy_scale = raw_scale.add(Vector4f::splat(scale_error));

        TransformPair {
            raw: vqv_set(raw_rotation, raw_translation, raw_scale),
            lossy: vqv_set(
                quat_mul(delta_rotation, raw_rotation).normalize(),
                raw_translation.add(delta_translation),
                lossy_scale,
            ),
        }
    }

    /// `calculate_error`: the error of the metric with the transforms of the adapter.
    fn calculate_error(metric: Metric, adapter: Adapter, pair: &TransformPair) -> f32 {
        let selection = Selection { adapter, metric };
        let error_sq = selection.error_squared(
            SHELL_DISTANCE,
            &adapter.convert(&pair.raw),
            &adapter.convert(&pair.lossy),
        );
        libm::sqrtf(error_sq)
    }

    /// The largest error over many points that cover the sphere evenly (Fibonacci sphere).
    fn calculate_brute_force_error(
        mul_point3: fn(Vector4f, &Vqvf) -> Vector4f,
        pair: &TransformPair,
    ) -> f32 {
        const NUM_POINTS: u16 = 4096;
        const GOLDEN_ANGLE: f32 = 2.399_963_2;

        let mut max_error = 0.0_f32;
        for point_index in 0..NUM_POINTS {
            let index = f32::from(point_index);
            let y = 1.0 - (2.0 * (index + 0.5) / f32::from(NUM_POINTS));
            let radius = libm::sqrtf(1.0 - y * y);
            let angle = GOLDEN_ANGLE * index;
            let point = vector3(radius * libm::cosf(angle), y, radius * libm::sinf(angle))
                .mul_scalar(SHELL_DISTANCE);

            let error = distance3(mul_point3(point, &pair.raw), mul_point3(point, &pair.lossy));
            max_error = if error > max_error { error } else { max_error };
        }
        max_error
    }

    fn mul_point3_uniform_scale(point: Vector4f, transform: &Vqvf) -> Vector4f {
        let scale = transform.scale.x();
        vqs_mul_point3(
            point,
            &Vqsf::new(transform.rotation, transform.translation, scale),
        )
    }

    fn mul_point3_vqm(point: Vector4f, transform: &Vqvf) -> Vector4f {
        vqm_mul_point3(point, &Vqmf::from_vqv(transform))
    }

    #[test]
    fn transform_metric_support() {
        let adapters = [
            Adapter::Vq,
            Adapter::Vqs,
            Adapter::Vqv,
            Adapter::Vqm,
            Adapter::Matrix,
        ];
        for adapter in adapters {
            assert!(Metric::Shell.is_supported(adapter), "shell {adapter:?}");
            assert_eq!(
                Metric::Precise.is_supported(adapter),
                matches!(adapter, Adapter::Vq | Adapter::Vqs),
                "precise {adapter:?}"
            );
        }
    }

    /// The comparisons with the legacy error metrics are not ported: Rust has none.
    #[test]
    fn shell_transform_metric() {
        for pair_index in 0..NUM_PAIRS {
            let pair = make_transform_pair(pair_index, false, true);

            // VQM and matrix arithmetic give the same transforms. The math is not the same, thus
            // the rounding is not the same: we use an absolute threshold.
            let vqm_error = calculate_error(Metric::Shell, Adapter::Vqm, &pair);
            let matrix_error = calculate_error(Metric::Shell, Adapter::Matrix, &pair);
            assert!(
                (vqm_error - matrix_error).abs() <= 1.0E-5,
                "pair {pair_index}: {vqm_error} != {matrix_error}"
            );

            // The shell points are on the sphere, thus the error is not above the largest error on
            // the sphere
            assert!(
                vqm_error <= calculate_brute_force_error(mul_point3_vqm, &pair) + 1.0E-5,
                "pair {pair_index}: vqm"
            );
            let vq_error = calculate_error(Metric::Shell, Adapter::Vq, &pair);
            assert!(
                vq_error <= calculate_brute_force_error(vqv_mul_point3_no_scale, &pair) + 1.0E-5,
                "pair {pair_index}: vq"
            );
        }
    }

    /// The comparison with the legacy precise metric is not ported: Rust has none.
    #[test]
    fn precise_transform_metric_with_vqf() {
        for pair_index in 0..NUM_PAIRS {
            let pair = make_transform_pair(pair_index, false, true);
            let error = calculate_error(Metric::Precise, Adapter::Vq, &pair);

            // The error is the largest error on the sphere: the points of the brute force are not
            // above it, and they get near it
            let brute_force_error = calculate_brute_force_error(vqv_mul_point3_no_scale, &pair);
            assert!(
                error >= brute_force_error - 1.0E-5,
                "pair {pair_index}: {error} < {brute_force_error}"
            );
            assert!(
                error <= brute_force_error * 1.01 + 1.0E-5,
                "pair {pair_index}: {error} > {brute_force_error}"
            );
        }
    }

    #[test]
    fn precise_transform_metric_with_vqsf() {
        for pair_index in 0..NUM_PAIRS {
            // With equal scales, the error is exact
            {
                let pair = make_transform_pair(pair_index, true, false);
                let error = calculate_error(Metric::Precise, Adapter::Vqs, &pair);
                let brute_force_error =
                    calculate_brute_force_error(mul_point3_uniform_scale, &pair);
                assert!(
                    error >= brute_force_error - 1.0E-5,
                    "pair {pair_index}: {error} < {brute_force_error}"
                );
                assert!(
                    error <= brute_force_error * 1.01 + 1.0E-5,
                    "pair {pair_index}: {error} > {brute_force_error}"
                );
            }

            // With different scales, the error is a bound: not below the largest error, and not
            // above it by more than |s1 - s0| * r
            {
                let pair = make_transform_pair(pair_index, true, true);
                let max_scale_error =
                    (pair.lossy.scale.x() - pair.raw.scale.x()).abs() * SHELL_DISTANCE;
                let error = calculate_error(Metric::Precise, Adapter::Vqs, &pair);
                let brute_force_error =
                    calculate_brute_force_error(mul_point3_uniform_scale, &pair);
                assert!(
                    error >= brute_force_error - 1.0E-5,
                    "pair {pair_index}: {error} < {brute_force_error}"
                );
                assert!(
                    error <= brute_force_error + max_scale_error + 1.0E-5,
                    "pair {pair_index}: {error} > {brute_force_error} + {max_scale_error}"
                );
            }
        }

        // Without a rotation error, the error is the translation error plus the scale error on the
        // sphere
        let raw = vqv_set(
            quat_from_euler(0.3, 0.2, 0.1),
            vector3(1.0, 2.0, 3.0),
            Vector4f::splat(2.0),
        );
        let lossy = vqv_set(raw.rotation, raw.translation, Vector4f::splat(2.01));
        let error = calculate_error(Metric::Precise, Adapter::Vqs, &TransformPair { raw, lossy });
        assert!(
            (error - (0.01 * SHELL_DISTANCE)).abs() < 1.0E-5,
            "error {error}"
        );
    }

    fn select_in(
        runtime_type: TransformRuntimeType,
        metric: Option<Metric>,
        source_type: TrackType,
        has_scale: bool,
        has_non_uniform_base_scale: bool,
        space: TransformSpace,
    ) -> Option<(Adapter, Metric)> {
        select(
            runtime_type,
            metric,
            source_type,
            has_scale,
            has_non_uniform_base_scale,
            space,
        )
        .ok()
        .map(|selection| (selection.adapter, selection.metric))
    }

    fn select_local(
        runtime_type: TransformRuntimeType,
        metric: Option<Metric>,
        source_type: TrackType,
        has_scale: bool,
        has_non_uniform_base_scale: bool,
    ) -> Option<(Adapter, Metric)> {
        select_in(
            runtime_type,
            metric,
            source_type,
            has_scale,
            has_non_uniform_base_scale,
            TransformSpace::Local,
        )
    }

    /// `transform runtime built-in types`: the default metric of each type supports it, the
    /// precise metric with VQ and VQS and the shell metric otherwise.
    #[test]
    fn transform_runtime_builtin_types() {
        let builtin_types = [
            (TransformRuntimeType::Vqf, Adapter::Vq, Metric::Precise),
            (TransformRuntimeType::Vqsf, Adapter::Vqs, Metric::Precise),
            (TransformRuntimeType::Vqvf, Adapter::Vqv, Metric::Shell),
            (TransformRuntimeType::Vqmf, Adapter::Vqm, Metric::Shell),
            (
                TransformRuntimeType::Matrix3x4f,
                Adapter::Matrix,
                Metric::Shell,
            ),
        ];
        for (runtime_type, adapter, metric) in builtin_types {
            assert_eq!(
                Adapter::from_type(runtime_type),
                Some(adapter),
                "{runtime_type:?}"
            );
            assert_eq!(
                select_local(runtime_type, None, TrackType::Vqsf, true, false),
                Some((adapter, metric)),
                "{runtime_type:?}"
            );
            assert!(metric.is_supported(adapter), "{runtime_type:?}");
        }
        assert_eq!(
            Adapter::from_type(TransformRuntimeType::Custom),
            None,
            "custom"
        );
        assert_eq!(
            Adapter::from_type(TransformRuntimeType::Automatic),
            None,
            "automatic"
        );
    }

    /// `transform runtime validation`: Rust validates when it selects. The custom cases give
    /// `Unsupported`: Rust has no custom adapters.
    #[test]
    fn transform_runtime_validation() {
        use TransformRuntimeType::{Automatic, Custom, Vqmf, Vqsf, Vqvf};
        for has_scale in [false, true] {
            assert!(
                select_local(Automatic, None, TrackType::Vqvf, has_scale, false).is_some(),
                "automatic"
            );
            assert!(
                select_local(Vqvf, None, TrackType::Vqvf, has_scale, false).is_some(),
                "vqvf"
            );
            assert!(
                select_local(Custom, None, TrackType::Vqvf, has_scale, false).is_none(),
                "custom"
            );

            // The metric must support the type when we know the type
            assert!(
                select_local(
                    Vqsf,
                    Some(Metric::Precise),
                    TrackType::Vqsf,
                    has_scale,
                    false
                )
                .is_some(),
                "vqsf precise"
            );
            assert!(
                select_local(
                    Vqmf,
                    Some(Metric::Precise),
                    TrackType::Vqvf,
                    has_scale,
                    false
                )
                .is_none(),
                "vqmf precise"
            );
        }
        assert!(
            select_local(
                Automatic,
                Some(Metric::Precise),
                TrackType::Vqvf,
                false,
                false
            )
            .is_some(),
            "automatic precise"
        );
        assert!(
            matches!(
                select(
                    Custom,
                    None,
                    TrackType::Vqvf,
                    true,
                    false,
                    TransformSpace::Local
                ),
                Err(CompressError::Unsupported)
            ),
            "custom is unsupported"
        );
    }

    /// `transform runtime selection` without the custom adapter and metric cases.
    #[test]
    fn transform_runtime_selection() {
        use TransformRuntimeType::{Automatic, Matrix3x4f, Vqmf, Vqsf, Vqvf};

        // Without scale, we use VQ with the precise metric, for every built-in runtime type
        for runtime_type in [Automatic, Vqvf, Vqmf, Matrix3x4f] {
            assert_eq!(
                select_local(runtime_type, None, TrackType::Vqvf, false, false),
                Some((Adapter::Vq, Metric::Precise)),
                "{runtime_type:?}"
            );
        }

        // The metric that we select applies with VQ too
        assert_eq!(
            select_local(Vqmf, Some(Metric::Shell), TrackType::Vqvf, false, false),
            Some((Adapter::Vq, Metric::Shell)),
            "vqmf shell"
        );

        // With scale and 'automatic', we use VQS for VQS tracks and VQM otherwise
        assert_eq!(
            select_local(Automatic, None, TrackType::Vqsf, true, false),
            Some((Adapter::Vqs, Metric::Precise)),
            "vqsf tracks"
        );
        // An additive base with a scale that is not uniform gives a scale that is not uniform
        assert_eq!(
            select_local(Automatic, None, TrackType::Vqsf, true, true),
            Some((Adapter::Vqm, Metric::Shell)),
            "non-uniform base"
        );
        assert_eq!(
            select_local(Automatic, None, TrackType::Vqvf, true, false),
            Some((Adapter::Vqm, Metric::Shell)),
            "vqvf tracks"
        );
        // VQ tracks have a scale only with an additive base
        assert_eq!(
            select_local(Automatic, None, TrackType::Vqf, true, false).map(|(adapter, _)| adapter),
            Some(Adapter::Vqm),
            "vqf tracks"
        );

        // With scale and a type that we select
        assert_eq!(
            select_local(Vqvf, None, TrackType::Vqvf, true, false),
            Some((Adapter::Vqv, Metric::Shell)),
            "vqvf"
        );
        // The shell metric with VQS
        assert_eq!(
            select_local(Vqsf, Some(Metric::Shell), TrackType::Vqsf, true, false),
            Some((Adapter::Vqs, Metric::Shell)),
            "vqsf shell"
        );
        // VQS needs VQS tracks and a uniform base scale
        assert_eq!(
            select_local(Vqsf, None, TrackType::Vqvf, true, false),
            None,
            "vqsf with vqvf tracks"
        );
        assert_eq!(
            select_local(Vqsf, None, TrackType::Vqsf, true, true),
            None,
            "vqsf with a non-uniform base"
        );
        // The precise metric does not support VQM, the type that 'automatic' selects
        assert_eq!(
            select_local(
                Automatic,
                Some(Metric::Precise),
                TrackType::Vqvf,
                true,
                false
            ),
            None,
            "automatic precise"
        );
    }

    /// `transform runtime selection in mesh rotation space`
    #[test]
    fn transform_runtime_selection_in_mesh_rotation_space() {
        use TransformRuntimeType::{Automatic, Custom, Matrix3x4f, Vqmf, Vqvf};
        let space = TransformSpace::MeshRotation;

        // The automatic type uses VQM arithmetic as in local space: the product of VQM transforms
        // multiplies the rotations
        assert_eq!(
            select_in(Automatic, None, TrackType::Vqvf, true, false, space)
                .map(|(adapter, _)| adapter),
            Some(Adapter::Vqm),
            "automatic"
        );
        assert_eq!(
            select_in(Vqvf, None, TrackType::Vqvf, true, false, space).map(|(adapter, _)| adapter),
            Some(Adapter::Vqv),
            "vqvf"
        );
        // VQS raw tracks still use VQS arithmetic
        assert_eq!(
            select_in(Automatic, None, TrackType::Vqsf, true, false, space)
                .map(|(adapter, _)| adapter),
            Some(Adapter::Vqs),
            "vqsf tracks"
        );
        // Without scale, we use VQ
        assert_eq!(
            select_in(Automatic, None, TrackType::Vqvf, false, false, space)
                .map(|(adapter, _)| adapter),
            Some(Adapter::Vq),
            "no scale"
        );

        // A matrix and a custom type have no rotation that we can replace
        for has_scale in [false, true] {
            assert_eq!(
                select_in(Matrix3x4f, None, TrackType::Vqvf, has_scale, false, space),
                None,
                "matrix"
            );
            assert_eq!(
                select_in(Custom, None, TrackType::Vqvf, has_scale, false, space),
                None,
                "custom"
            );
            assert!(
                select_in(Vqmf, None, TrackType::Vqvf, has_scale, false, space).is_some(),
                "vqmf"
            );
            assert!(
                select_in(Vqvf, None, TrackType::Vqvf, has_scale, false, space).is_some(),
                "vqvf"
            );
        }
    }

    /// `transform runtime settings` without the custom adapter, metric, legacy metric and hash
    /// cases.
    #[test]
    fn transform_runtime_settings() {
        let settings = CompressionSettings::default_settings();
        assert_eq!(
            settings.transform_runtime_type,
            TransformRuntimeType::Automatic,
            "default type"
        );
        assert!(settings.is_valid().is_ok(), "default settings");

        // A custom type without a custom adapter
        let track_list = make_track_list(&make_transforms(false), false);
        assert!(
            ErrorMetric::new(
                TransformRuntimeType::Custom,
                None,
                &track_list,
                TransformBase::default()
            )
            .is_err(),
            "custom"
        );

        // Pre-processing has the same rules
        let mut empty_track_list = TrackArray::default();
        let mut pre_process_settings = PreProcessSettings {
            precision_policy: PreProcessPrecisionPolicy::Lossy,
            ..PreProcessSettings::default()
        };
        assert!(
            pre_process_track_list(&pre_process_settings, &mut empty_track_list).is_ok(),
            "lossy"
        );
        pre_process_settings.transform_runtime_type = TransformRuntimeType::Custom;
        assert!(
            pre_process_track_list(&pre_process_settings, &mut empty_track_list).is_err(),
            "custom"
        );
    }

    /// A chain of three transforms with rotation and non-uniform scale: their product contains
    /// shear. The lossy transforms have a small error on each part.
    fn get_local_transforms() -> ([Vqvf; NUM_TRANSFORMS], [Vqvf; NUM_TRANSFORMS]) {
        let raw = [
            vqv_set(
                quat_from_euler(0.1, 0.5, 1.2),
                vector3(0.0, 0.6, 2.3),
                vector3(1.4, 2.1, 0.6),
            ),
            vqv_set(
                quat_from_euler(1.1, 0.4, 0.7),
                vector3(1.2, 0.3, -0.5),
                vector3(0.5, 1.7, 1.1),
            ),
            vqv_set(
                quat_from_euler(0.3, 1.3, 0.2),
                vector3(-0.4, 2.0, 0.8),
                vector3(2.2, 0.9, 1.3),
            ),
        ];
        let lossy = raw.map(|transform| {
            vqv_set(
                quat_mul(transform.rotation, quat_from_euler(0.002, -0.001, 0.003)).normalize(),
                transform.translation.add(vector3(0.001, -0.002, 0.0015)),
                transform.scale.mul(vector3(1.001, 0.998, 1.002)),
            )
        });
        (raw, lossy)
    }

    /// `calculate_object_space_errors`: the object space error of each transform with the shell
    /// metric and the adapter of a runtime type.
    fn calculate_object_space_errors(
        runtime_type: TransformRuntimeType,
        adapter: Adapter,
    ) -> [f32; NUM_TRANSFORMS] {
        let (raw, lossy) = get_local_transforms();
        let track_list = make_track_list(&raw, false);
        let raw_object = local_to_object_space(
            runtime_type,
            &track_list,
            adapter,
            &raw.map(|transform| adapter.convert(&transform)),
        );
        let lossy_object = local_to_object_space(
            runtime_type,
            &track_list,
            adapter,
            &lossy.map(|transform| adapter.convert(&transform)),
        );
        let selection = Selection {
            adapter,
            metric: Metric::Shell,
        };
        core::array::from_fn(|index| {
            libm::sqrtf(selection.error_squared(3.0, &raw_object[index], &lossy_object[index]))
        })
    }

    #[test]
    fn transform_adapters_keep_the_shear_in_object_space() {
        let vqm_errors = calculate_object_space_errors(TransformRuntimeType::Vqmf, Adapter::Vqm);
        let matrix_errors =
            calculate_object_space_errors(TransformRuntimeType::Matrix3x4f, Adapter::Matrix);
        let vqv_errors = calculate_object_space_errors(TransformRuntimeType::Vqvf, Adapter::Vqv);

        // Both VQM and matrix arithmetic keep the shear, they must agree
        for (vqm_error, matrix_error) in vqm_errors.iter().zip(&matrix_errors) {
            assert!(*vqm_error > 0.0, "vqm error {vqm_error}");
            assert!(
                (vqm_error - matrix_error).abs() <= 1.0E-4,
                "{vqm_error} != {matrix_error}"
            );
        }

        // The root has no parent, there is no shear and all three must agree
        assert!(
            (vqm_errors[0] - vqv_errors[0]).abs() <= 1.0E-4,
            "{} != {}",
            vqm_errors[0],
            vqv_errors[0]
        );
    }

    #[test]
    fn vqm_mul_point3_x4_matches_vqm_mul_point3() {
        let rotation = quat_from_euler(0.4, 1.1, -0.6);
        let translation = vector3(1.0, -2.0, 3.0);

        // A VQM transform with shear
        let scale_shear = Matrix3x3 {
            x_axis: vector3(1.5, 0.2, -0.3),
            y_axis: vector3(0.1, 0.8, 0.4),
            z_axis: vector3(-0.2, 0.3, 2.1),
        };

        // The second transform has no scale: it holds the identity flag and uses the fast path
        let transforms = [
            Vqmf::set_no_flag(rotation, translation, &scale_shear),
            Vqmf::from_vqv(&vqv_set(rotation, translation, Vector4f::splat(1.0))),
        ];
        assert!(
            !transforms[0].has_identity_scale_shear() && transforms[1].has_identity_scale_shear(),
            "identity flags"
        );

        let points = [
            vector3(3.0, 0.0, 0.0),
            vector3(0.0, 3.0, 0.0),
            vector3(0.0, 0.0, 3.0),
            vector3(1.2, -0.7, 2.5),
        ];
        let lane = |axis: usize| {
            Vector4f::new(
                points[0].to_array()[axis],
                points[1].to_array()[axis],
                points[2].to_array()[axis],
                points[3].to_array()[axis],
            )
        };
        let points_x4 = [lane(0), lane(1), lane(2)];

        for transform in &transforms {
            let result = vqm_mul_point3_x4(points_x4, transform);
            for (point_index, point) in points.iter().enumerate() {
                let expected = vqm_mul_point3(*point, transform);
                assert!(
                    near_equal3(get_point(result, point_index), expected, 1.0E-4),
                    "point {point_index}"
                );
            }
        }
    }

    /// Port of "`quat_mul_vector3_x4`" (`tests/sources/math/test_quatf.cpp`).
    #[test]
    fn quat_mul_vector3_x4_matches_quat_mul_vector3() {
        // `rtm::quat_from_axis_angle` around Z
        let half_angle = core::f32::consts::FRAC_PI_2 * 0.5;
        let rotations = [
            Quatf::identity(),
            Quatf::new(0.0, 0.0, libm::sinf(half_angle), libm::cosf(half_angle)),
            quat_from_euler(0.4, 1.1, -0.6),
            quat_from_euler(-2.1, 0.3, 2.8),
        ];
        let vectors = [
            vector3(1.0, 0.0, 0.0),
            vector3(0.0, 2.0, 0.0),
            vector3(0.0, 0.0, 3.0),
            vector3(4.5, 0.6, -0.9),
        ];
        let lane = |axis: usize| {
            Vector4f::new(
                vectors[0].to_array()[axis],
                vectors[1].to_array()[axis],
                vectors[2].to_array()[axis],
                vectors[3].to_array()[axis],
            )
        };
        let vectors_x4 = [lane(0), lane(1), lane(2)];

        for rotation in rotations {
            let result = super::super::rtm::quat_mul_vector3_x4(vectors_x4, rotation);
            for (vector_index, vector) in vectors.iter().enumerate() {
                let expected = quat_mul_vector3(*vector, rotation);
                assert!(
                    near_equal3(get_point(result, vector_index), expected, 1.0E-4),
                    "{rotation:?}: vector {vector_index}"
                );
            }
        }
    }

    // Ports of `tests/sources/core/test_additive_utils.cpp`. Rust has no separate
    // `transform_add0`/`transform_add1` functions: `apply_additive_to_base` and
    // `apply_additive_to_base_no_scale` are the only implementations.

    /// The standard Hamilton product H(a, b): applies b first, then a. It matches Unreal Engine
    /// `VectorQuaternionMultiply(a, b)` and `FQuat::operator*(a, b)`.
    fn quat_mul_hamilton(lhs: Quatf, rhs: Quatf) -> Quatf {
        let [ax, ay, az, aw] = lhs.to_array();
        let [bx, by, bz, bw] = rhs.to_array();
        Quatf::new(
            (aw * bx) + (ax * bw) + (ay * bz) - (az * by),
            (aw * by) - (ax * bz) + (ay * bw) + (az * bx),
            (aw * bz) + (ax * by) - (ay * bx) + (az * bw),
            (aw * bw) - (ax * bx) - (ay * by) - (az * bz),
        )
    }

    fn quat_represents_same_rotation(lhs: Quatf, rhs: Quatf, threshold: f32) -> bool {
        let [x, y, z, w] = rhs.to_array();
        quat_near_equal(lhs, rhs, threshold)
            || quat_near_equal(lhs, Quatf::new(-x, -y, -z, -w), threshold)
    }

    /// Two rotations around different axes so the multiplication order matters.
    fn additive_test_rotations() -> (Quatf, Quatf) {
        (
            Quatf::new(0.3, -0.5, 0.2, 0.78).normalize(),
            Quatf::new(-0.4, 0.2, 0.6, 0.66).normalize(),
        )
    }

    fn check_same_transform(lhs: &Vqvf, rhs: &Vqvf, threshold: f32, what: &str) {
        assert!(
            quat_near_equal(lhs.rotation, rhs.rotation, threshold),
            "{what}: rotation"
        );
        assert!(
            near_equal3(lhs.translation, rhs.translation, threshold),
            "{what}: translation"
        );
        assert!(
            near_equal3(lhs.scale, rhs.scale, threshold),
            "{what}: scale"
        );
    }

    #[test]
    fn additive_clip_format_names() {
        let formats = [
            (AdditiveClipFormat::None, "none"),
            (AdditiveClipFormat::Relative, "relative"),
            (AdditiveClipFormat::Additive0, "additive0"),
            (AdditiveClipFormat::Additive1, "additive1"),
            (AdditiveClipFormat::Custom, "custom"),
        ];
        for (format, name) in formats {
            assert_eq!(format.name(), name, "name of {format:?}");
            assert_eq!(
                AdditiveClipFormat::from_name(name.as_bytes()),
                Some(format),
                "format of {name}"
            );
        }
        assert_eq!(AdditiveClipFormat::from_name(b"invalid"), None, "invalid");
    }

    #[test]
    fn additive0_rotation_order_and_round_trip() {
        let (base_rot, target_rot) = additive_test_rotations();
        let base = vqv_set(base_rot, vector3(1.0, -2.0, 3.0), vector3(2.0, 0.5, 4.0));
        let target = vqv_set(target_rot, vector3(-4.0, 5.0, 1.5), vector3(3.0, 1.5, -2.0));

        let delta = convert_to_additive0(&base, &target);

        // additive0 uses Hamilton H(base^-1, target) for the delta and H(base, delta) to apply it
        let expected_delta_rot = quat_mul_hamilton(base_rot.conjugate(), target_rot);
        assert!(
            quat_represents_same_rotation(delta.rotation, expected_delta_rot, 1.0E-5),
            "delta rotation"
        );

        let combined = apply_additive_to_base(AdditiveClipFormat::Additive0, &base, &delta);
        let expected_combined_rot = quat_mul_hamilton(base_rot, delta.rotation);
        assert!(
            quat_represents_same_rotation(combined.rotation, expected_combined_rot, 1.0E-5),
            "combined rotation"
        );
        assert!(
            quat_represents_same_rotation(combined.rotation, target.rotation, 1.0E-5),
            "round trip rotation"
        );
        assert!(
            near_equal3(combined.translation, target.translation, 1.0E-5),
            "round trip translation"
        );
        assert!(
            near_equal3(combined.scale, target.scale, 1.0E-5),
            "round trip scale"
        );

        let no_scale =
            apply_additive_to_base_no_scale(AdditiveClipFormat::Additive0, &base, &delta);
        check_same_transform(
            &no_scale,
            &Vqvf {
                scale: Vector4f::splat(1.0),
                ..combined
            },
            1.0E-6,
            "no scale",
        );
    }

    #[test]
    fn additive1_rotation_order_matches_unreal_engine_and_round_trips() {
        let (base_rot, target_rot) = additive_test_rotations();
        let base = vqv_set(base_rot, vector3(1.0, -2.0, 3.0), vector3(2.0, 0.5, 4.0));
        let target = vqv_set(target_rot, vector3(-4.0, 5.0, 1.5), vector3(3.0, 1.5, -2.0));

        let delta = convert_to_additive1(&base, &target);

        // Unreal Engine ConvertTransformToAdditive stores Delta = H(Target, Base^-1)
        let ue_delta_rot = quat_mul_hamilton(target_rot, base_rot.conjugate());
        assert!(
            quat_represents_same_rotation(delta.rotation, ue_delta_rot, 1.0E-5),
            "delta rotation"
        );

        // The scale offset is (target / base) - 1.0
        assert!(
            near_equal3(delta.scale, vector3(0.5, 2.0, -1.5), 1.0E-5),
            "delta scale"
        );

        // Unreal Engine AccumulateWithAdditiveScale computes Result = H(Delta, Base)
        let combined = apply_additive_to_base(AdditiveClipFormat::Additive1, &base, &delta);
        let ue_combined_rot = quat_mul_hamilton(delta.rotation, base_rot);
        assert!(
            quat_represents_same_rotation(combined.rotation, ue_combined_rot, 1.0E-5),
            "combined rotation"
        );
        assert!(
            quat_represents_same_rotation(combined.rotation, target.rotation, 1.0E-5),
            "round trip rotation"
        );
        assert!(
            near_equal3(combined.translation, target.translation, 1.0E-5),
            "round trip translation"
        );
        assert!(
            near_equal3(combined.scale, target.scale, 1.0E-5),
            "round trip scale"
        );

        // additive0 and additive1 do not produce the same rotation on this pair
        let add0_with_ue_delta =
            apply_additive_to_base(AdditiveClipFormat::Additive0, &base, &delta);
        assert!(
            !quat_represents_same_rotation(add0_with_ue_delta.rotation, target.rotation, 0.1),
            "additive0 with an additive1 delta"
        );

        let no_scale =
            apply_additive_to_base_no_scale(AdditiveClipFormat::Additive1, &base, &delta);
        check_same_transform(
            &no_scale,
            &Vqvf {
                scale: Vector4f::splat(1.0),
                ..combined
            },
            1.0E-6,
            "no scale",
        );

        // The identity additive1 delta has a scale of 0.0 and returns the base transform
        let identity_add1 = vqv_set(Quatf::identity(), Vector4f::zero(), Vector4f::zero());
        let with_identity =
            apply_additive_to_base(AdditiveClipFormat::Additive1, &base, &identity_add1);
        check_same_transform(&with_identity, &base, 1.0E-6, "identity");
    }

    #[test]
    fn relative_and_none_additive_formats() {
        let (base_rot, target_rot) = additive_test_rotations();

        // Uniform scale so vqv_mul and vqv_inverse round trip without shear
        let base = vqv_set(base_rot, vector3(1.0, -2.0, 3.0), Vector4f::splat(2.0));
        let target = vqv_set(target_rot, vector3(-4.0, 5.0, 1.5), Vector4f::splat(0.5));

        let delta = convert_to_relative(&base, &target);
        let combined = apply_additive_to_base(AdditiveClipFormat::Relative, &base, &delta);
        assert!(
            quat_represents_same_rotation(combined.rotation, target.rotation, 1.0E-5),
            "relative rotation"
        );
        assert!(
            near_equal3(combined.translation, target.translation, 1.0E-5),
            "relative translation"
        );
        assert!(
            near_equal3(combined.scale, target.scale, 1.0E-5),
            "relative scale"
        );

        let none_result = apply_additive_to_base(AdditiveClipFormat::None, &base, &target);
        check_same_transform(&none_result, &target, 1.0E-6, "none");
        let none_no_scale =
            apply_additive_to_base_no_scale(AdditiveClipFormat::None, &base, &target);
        check_same_transform(&none_no_scale, &target, 1.0E-6, "none without scale");
    }
}
