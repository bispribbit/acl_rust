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
use crate::core::types::{INVALID_TRACK_INDEX, TrackType};
use crate::math::transform::{Vqsf, Vqvf};
use crate::math::{Quatf, Vector4f};
use core::ops::{Add as _, Div as _, Mul as _, Neg as _, Sub as _};

/// Combines a base transform with an additive transform (`itransform_base_adapter_t`), for the
/// `custom` additive format.
pub trait TransformBaseAdapter {
    fn name(&self) -> &str;
    /// The scale of a transform without a scale.
    fn default_scale(&self) -> f32 {
        1.0
    }
    fn apply_base(&self, transform_index: u32, base_transform: &Vqvf, transform: &Vqvf) -> Vqvf;
}

/// The base of an additive clip (`transform_base_desc_t`).
#[derive(Clone, Copy, Default)]
pub struct TransformBase<'a> {
    pub format: AdditiveClipFormat,
    pub tracks: Option<&'a TrackArray>,
    pub adapter: Option<&'a dyn TransformBaseAdapter>,
}

impl TransformBase<'_> {
    /// `get_base_default_scale`
    pub fn default_scale(&self) -> f32 {
        match (self.format, self.adapter) {
            (AdditiveClipFormat::Custom, Some(adapter)) => adapter.default_scale(),
            (format, _) => additive_default_scale(format),
        }
    }

    pub fn has_base(&self) -> bool {
        self.format != AdditiveClipFormat::None
    }

    /// `transform_base_desc_t::is_valid`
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

/// `get_additive_default_scale`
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
pub fn convert_to_relative(base: &Vqvf, transform: &Vqvf) -> Vqvf {
    // rtm::vqv_inverse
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
pub fn convert_to_additive0(base: &Vqvf, transform: &Vqvf) -> Vqvf {
    vqv_set(
        quat_mul(transform.rotation, base.rotation.conjugate()),
        transform.translation.sub(base.translation),
        transform.scale.div(base.scale),
    )
}

/// `acl::convert_to_additive1`: an additive transform with the `additive1` format.
pub fn convert_to_additive1(base: &Vqvf, transform: &Vqvf) -> Vqvf {
    let reciprocal = Vector4f::splat(1.0).div(base.scale);
    vqv_set(
        quat_mul(base.rotation.conjugate(), transform.rotation),
        transform.translation.sub(base.translation),
        transform.scale.mul(reciprocal).sub(Vector4f::splat(1.0)),
    )
}

/// `acl::apply_additive_to_base`: combines an additive transform with its base transform.
pub fn apply_additive_to_base(format: AdditiveClipFormat, base: &Vqvf, additive: &Vqvf) -> Vqvf {
    match format {
        AdditiveClipFormat::Relative => vqv_mul(additive, base),
        AdditiveClipFormat::Additive0 => vqv_set(
            quat_mul(additive.rotation, base.rotation),
            additive.translation.add(base.translation),
            additive.scale.mul(base.scale),
        ),
        AdditiveClipFormat::Additive1 => vqv_set(
            quat_mul(base.rotation, additive.rotation),
            additive.translation.add(base.translation),
            Vector4f::splat(1.0).add(additive.scale).mul(base.scale),
        ),
        AdditiveClipFormat::None | AdditiveClipFormat::Custom => *additive,
    }
}

/// `acl::apply_additive_to_base_no_scale`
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Adapter {
    Vq = 0,
    Vqs = 1,
    Vqv = 2,
    Vqm = 3,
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

/// A transform metric.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Metric {
    Shell = 0,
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

    fn is_supported(self, adapter: Adapter) -> bool {
        self == Self::Shell || matches!(adapter, Adapter::Vq | Adapter::Vqs)
    }
}

impl Adapter {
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

    /// `transform_math::from_vqv`
    #[inline(always)]
    pub fn convert(self, t: &Vqvf) -> Xform {
        match self {
            Self::Vq | Self::Vqv => Xform::from_vqv(t),
            Self::Vqs => Xform::from_vqs(&Vqsf::new(t.rotation, t.translation, t.scale.x())),
            Self::Vqm => Xform::from_vqm(&Vqmf::from_vqv(t)),
            Self::Matrix => Xform::from_matrix(&Matrix3x4::from_vqv(t)),
        }
    }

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

    /// `mul_mesh_rotation_impl`: the rotation of `transform` is in object space.
    #[inline(always)]
    pub(crate) fn mul_mesh_rotation(self, transform: &Xform, parent_object: &Xform) -> Xform {
        if self == Self::Matrix {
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

    /// `transform_math::mul_point3_x4`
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

/// An adapter and the metric that measures its transforms (`transform_runtime_selection`).
#[derive(Clone, Copy, Debug)]
pub struct Selection {
    pub adapter: Adapter,
    pub metric: Metric,
}

impl Selection {
    /// `itransform_metric::calculate_error_squared`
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

/// `transform_runtime_selector::select`
pub(super) fn select(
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
    let default_metric = |adapter: Adapter| match adapter {
        Adapter::Vq | Adapter::Vqs => Metric::Precise,
        _ => Metric::Shell,
    };
    if !has_scale && metric.is_none_or(|m| m.is_supported(Adapter::Vq)) {
        return Ok(Selection {
            adapter: Adapter::Vq,
            metric: metric.unwrap_or(Metric::Precise),
        });
    }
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

/// `transform_runtime_error_metric`
pub struct ErrorMetric<'a> {
    scale_selection: Selection,
    no_scale_selection: Selection,
    use_scale_selection: bool,
    base: TransformBase<'a>,
    space: TransformSpace,
    base_has_scale: bool,
}

/// `find_base_scale`: whether the base has a scale, and whether it is not uniform.
pub(super) fn find_base_scale(base: &TrackArray) -> (bool, bool) {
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

/// `transform_tracks_have_scale`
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
    /// `get_settings_error_metric`: the default error metric of the settings.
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
        let (base_has_scale, base_has_non_uniform_scale) = match base.tracks {
            Some(base_tracks) if base.has_base() && !base_tracks.is_empty() => {
                find_base_scale(base_tracks)
            }
            _ => (false, false),
        };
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

    pub const fn set_clip_has_scale(&mut self, clip_has_scale: bool) {
        self.use_scale_selection = clip_has_scale || self.base_has_scale;
    }

    pub const fn selection(&self, has_scale: bool) -> Selection {
        if has_scale && self.use_scale_selection {
            self.scale_selection
        } else {
            self.no_scale_selection
        }
    }

    /// `convert_transforms`: converts the dirty local transforms to the runtime type.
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

    /// `local_to_object_space`: the dirty transforms must be sorted parent first.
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
                local[index]
            } else if mesh_rotation {
                adapter.mul_mesh_rotation(&local[index], &out[parent as usize])
            } else {
                adapter.mul(&local[index], &out[parent as usize])
            };
        }
    }

    /// `apply_additive_to_base`: combines the dirty local transforms with their base, in place.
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
