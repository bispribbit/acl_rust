//! Converts the CMU motion capture database (ASF/AMC, <http://mocap.cs.cmu.edu>) into raw ACL
//! clips (`.acl.sjson`) that the C++ `acl_compressor` and the Rust port can read.
//!
//! Usage: `cmu2acl <subjects dir> <output dir> [sample rate, default 24]`
//!
//! The ACL CMU data set uses 24 samples per second. The source data has 120 frames per second,
//! thus the tool keeps one frame in five.
//!
//! Transform math (the usual ASF/AMC model):
//! - Each bone has an axis frame `C` (Euler XYZ in degrees) and per-frame degrees of freedom
//!   that make a rotation `M` in that frame. The local rotation is `C * M * C^-1`.
//! - A bone starts at the end of its parent: the local translation is
//!   `parent.direction * parent.length`. The root translation comes from the AMC file.
//! - Lengths are in ASF units (`:units length`), converted to centimeters.
#![expect(
    clippy::suboptimal_flops,
    reason = "the converted clips must match the published data set, computed without fused multiply-adds"
)]

use core::fmt::Write as _;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, anyhow, bail};

#[derive(Clone, Copy, Debug)]
struct Quat {
    x: f64,
    y: f64,
    z: f64,
    w: f64,
}

impl Quat {
    const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    fn from_axis_angle(axis: usize, degrees: f64) -> Self {
        let half = degrees.to_radians() * 0.5;
        let (s, c) = half.sin_cos();
        match axis {
            0 => Self {
                x: s,
                y: 0.0,
                z: 0.0,
                w: c,
            },
            1 => Self {
                x: 0.0,
                y: s,
                z: 0.0,
                w: c,
            },
            _ => Self {
                x: 0.0,
                y: 0.0,
                z: s,
                w: c,
            },
        }
    }

    /// `self * rhs`: apply `rhs` first, then `self`.
    fn mul(self, rhs: Self) -> Self {
        Self {
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        }
    }

    fn conjugate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    fn normalized(self) -> Self {
        let len = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        Self {
            x: self.x / len,
            y: self.y / len,
            z: self.z / len,
            w: self.w / len,
        }
    }
}

/// Rotations listed in order of application (the first one is applied first).
fn compose(rotations: &[(usize, f64)]) -> Quat {
    rotations
        .iter()
        .fold(Quat::IDENTITY, |acc, &(axis, degrees)| {
            Quat::from_axis_angle(axis, degrees).mul(acc)
        })
}

fn axis_index(name: &str) -> anyhow::Result<usize> {
    match name.to_ascii_lowercase().as_str() {
        "x" | "rx" | "tx" => Ok(0),
        "y" | "ry" | "ty" => Ok(1),
        "z" | "rz" | "tz" => Ok(2),
        other => bail!("unknown axis {other}"),
    }
}

/// Euler angles with an order string such as `XYZ` (X applied first).
fn euler(angles: [f64; 3], order: &str) -> anyhow::Result<Quat> {
    let mut rotations = Vec::with_capacity(3);
    for ch in order.chars() {
        let axis = axis_index(&ch.to_string())?;
        rotations.push((axis, *angles.get(axis).unwrap_or(&0.0)));
    }
    Ok(compose(&rotations))
}

#[derive(Clone, Debug)]
enum Dof {
    Rotation(usize),
    Translation(usize),
}

#[derive(Clone, Debug)]
struct Bone {
    name: String,
    parent: Option<usize>,
    direction: [f64; 3],
    length: f64,
    axis: Quat,
    dofs: Vec<Dof>,
}

struct Skeleton {
    bones: Vec<Bone>,
    length_to_cm: f64,
}

fn parse_f64(token: &str) -> anyhow::Result<f64> {
    token
        .parse::<f64>()
        .with_context(|| format!("invalid number '{token}'"))
}

fn parse_dofs(tokens: &[&str]) -> anyhow::Result<Vec<Dof>> {
    let mut dofs = Vec::new();
    for token in tokens {
        let lower = token.to_ascii_lowercase();
        if lower.starts_with('r') {
            dofs.push(Dof::Rotation(axis_index(&lower)?));
        } else if lower.starts_with('t') {
            dofs.push(Dof::Translation(axis_index(&lower)?));
        } else if lower == "l" {
            bail!("length degrees of freedom are not supported");
        }
    }
    Ok(dofs)
}

fn parse_asf(text: &str) -> anyhow::Result<Skeleton> {
    let mut bones = vec![Bone {
        name: "root".to_owned(),
        parent: None,
        direction: [0.0; 3],
        length: 0.0,
        axis: Quat::IDENTITY,
        dofs: Vec::new(),
    }];
    let mut length_unit = 1.0;
    let mut angle_is_degrees = true;
    let mut section = String::new();
    let mut root_order = String::from("XYZ");
    let mut root_axis_order = String::from("XYZ");
    let mut root_orientation = [0.0; 3];
    let mut current: Option<Bone> = None;
    let mut hierarchy: Vec<(String, Vec<String>)> = Vec::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&first) = tokens.first() else {
            continue;
        };
        if let Some(name) = first.strip_prefix(':') {
            name.clone_into(&mut section);
            continue;
        }
        let rest = tokens.get(1..).unwrap_or_default();
        match section.as_str() {
            "units" => match first {
                "length" => length_unit = parse_f64(rest.first().copied().unwrap_or("1"))?,
                "angle" => {
                    angle_is_degrees = rest.first().is_none_or(|unit| unit.starts_with("deg"));
                }
                _ => {}
            },
            "root" => match first {
                "order" => root_order = rest.join(" "),
                "axis" => rest
                    .first()
                    .copied()
                    .unwrap_or("XYZ")
                    .clone_into(&mut root_axis_order),
                "orientation" => {
                    for (dst, token) in root_orientation.iter_mut().zip(rest) {
                        *dst = parse_f64(token)?;
                    }
                }
                _ => {}
            },
            "bonedata" => match first {
                "begin" => {
                    current = Some(Bone {
                        name: String::new(),
                        parent: None,
                        direction: [0.0; 3],
                        length: 0.0,
                        axis: Quat::IDENTITY,
                        dofs: Vec::new(),
                    });
                }
                "end" => bones.push(
                    current
                        .take()
                        .ok_or_else(|| anyhow!("'end' without 'begin'"))?,
                ),
                _ => {
                    let Some(bone) = current.as_mut() else {
                        continue;
                    };
                    match first {
                        "name" => rest
                            .first()
                            .copied()
                            .unwrap_or_default()
                            .clone_into(&mut bone.name),
                        "direction" => {
                            for (dst, token) in bone.direction.iter_mut().zip(rest) {
                                *dst = parse_f64(token)?;
                            }
                        }
                        "length" => bone.length = parse_f64(rest.first().copied().unwrap_or("0"))?,
                        "axis" => {
                            let mut angles = [0.0; 3];
                            for (dst, token) in angles.iter_mut().zip(rest) {
                                *dst = parse_f64(token)?;
                            }
                            let order = rest.get(3).copied().unwrap_or("XYZ");
                            bone.axis = euler(angles, order)?;
                        }
                        "dof" => bone.dofs = parse_dofs(rest)?,
                        _ => {}
                    }
                }
            },
            "hierarchy" if first != "begin" && first != "end" => {
                hierarchy.push((
                    first.to_owned(),
                    rest.iter().map(|&child| child.to_owned()).collect(),
                ));
            }
            _ => {}
        }
    }

    if !angle_is_degrees {
        bail!("radian angles are not supported");
    }

    // Root: dofs from 'order', axis frame from 'orientation'
    {
        let root_tokens: Vec<&str> = root_order.split_whitespace().collect();
        let root = bones.first_mut().ok_or_else(|| anyhow!("no root"))?;
        root.dofs = parse_dofs(&root_tokens)?;
        root.axis = euler(root_orientation, &root_axis_order)?;
    }

    let index_of: HashMap<String, usize> = bones
        .iter()
        .enumerate()
        .map(|(index, bone)| (bone.name.clone(), index))
        .collect();
    for (parent, children) in &hierarchy {
        let parent_index = *index_of
            .get(parent)
            .ok_or_else(|| anyhow!("unknown parent {parent}"))?;
        for child in children {
            let child_index = *index_of
                .get(child)
                .ok_or_else(|| anyhow!("unknown bone {child}"))?;
            if let Some(bone) = bones.get_mut(child_index) {
                bone.parent = Some(parent_index);
            }
        }
    }

    // ACL requires that a parent comes before its children: order the bones depth first.
    let mut order = Vec::with_capacity(bones.len());
    let mut stack = vec![0_usize];
    while let Some(index) = stack.pop() {
        order.push(index);
        let mut children: Vec<usize> = bones
            .iter()
            .enumerate()
            .filter(|(_, bone)| bone.parent == Some(index))
            .map(|(child, _)| child)
            .collect();
        children.reverse();
        stack.extend(children);
    }
    if order.len() != bones.len() {
        bail!(
            "{} bones are not attached to the root",
            bones.len() - order.len()
        );
    }
    let remap: HashMap<usize, usize> = order
        .iter()
        .enumerate()
        .map(|(new, &old)| (old, new))
        .collect();
    let mut sorted = Vec::with_capacity(bones.len());
    for &old in &order {
        let mut bone = bones
            .get(old)
            .cloned()
            .ok_or_else(|| anyhow!("bad bone index"))?;
        bone.parent = bone.parent.and_then(|parent| remap.get(&parent).copied());
        sorted.push(bone);
    }

    // 1 ASF unit = (1 / length) inches
    Ok(Skeleton {
        bones: sorted,
        length_to_cm: 2.54 / length_unit,
    })
}

/// One AMC frame: the dof values of each bone, in skeleton order.
type Frame = Vec<Vec<f64>>;

fn parse_amc(text: &str, skeleton: &Skeleton) -> anyhow::Result<Vec<Frame>> {
    let index_of: HashMap<&str, usize> = skeleton
        .bones
        .iter()
        .enumerate()
        .map(|(index, bone)| (bone.name.as_str(), index))
        .collect();
    let mut frames: Vec<Frame> = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(':') {
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&first) = tokens.first() else {
            continue;
        };
        if tokens.len() == 1 && first.parse::<u32>().is_ok() {
            frames.push(vec![Vec::new(); skeleton.bones.len()]);
            continue;
        }
        let frame = frames
            .last_mut()
            .ok_or_else(|| anyhow!("bone values before the first frame number"))?;
        let bone_index = *index_of
            .get(first)
            .ok_or_else(|| anyhow!("unknown bone '{first}' in AMC"))?;
        let values = tokens
            .get(1..)
            .unwrap_or_default()
            .iter()
            .map(|token| parse_f64(token))
            .collect::<anyhow::Result<Vec<f64>>>()?;
        if let Some(slot) = frame.get_mut(bone_index) {
            *slot = values;
        }
    }
    Ok(frames)
}

fn local_transform(skeleton: &Skeleton, bone_index: usize, values: &[f64]) -> ([f64; 4], [f64; 3]) {
    let Some(bone) = skeleton.bones.get(bone_index) else {
        return ([0.0, 0.0, 0.0, 1.0], [0.0; 3]);
    };

    let mut rotations = Vec::with_capacity(3);
    let mut translation = [0.0; 3];
    for (dof, &value) in bone.dofs.iter().zip(values) {
        match *dof {
            Dof::Rotation(axis) => rotations.push((axis, value)),
            Dof::Translation(axis) => {
                if let Some(dst) = translation.get_mut(axis) {
                    *dst = value * skeleton.length_to_cm;
                }
            }
        }
    }
    let motion = compose(&rotations);
    let rotation = bone
        .axis
        .mul(motion)
        .mul(bone.axis.conjugate())
        .normalized();

    if let Some(parent) = bone.parent.and_then(|parent| skeleton.bones.get(parent)) {
        let scale = parent.length * skeleton.length_to_cm;
        translation = [
            parent.direction[0] * scale,
            parent.direction[1] * scale,
            parent.direction[2] * scale,
        ];
    }

    (
        [rotation.x, rotation.y, rotation.z, rotation.w],
        translation,
    )
}

/// `{:e}` formatting of an f32 round-trips exactly.
fn push_f32(out: &mut String, value: f64) {
    let _ = write!(out, "{:e}", value as f32);
}

fn convert_clip(
    skeleton: &Skeleton,
    amc_path: &Path,
    out_path: &Path,
    sample_rate: u32,
) -> anyhow::Result<()> {
    let text = std::fs::read_to_string(amc_path)
        .with_context(|| format!("cannot read {}", amc_path.display()))?;
    let frames = parse_amc(&text, skeleton)?;
    if frames.is_empty() {
        bail!("no frames");
    }
    let stride = (120 / sample_rate).max(1) as usize;
    let samples: Vec<&Frame> = frames.iter().step_by(stride).collect();

    let name = amc_path
        .file_stem()
        .map_or_else(String::new, |stem| stem.to_string_lossy().into_owned());
    let mut out = String::with_capacity(samples.len() * skeleton.bones.len() * 80);
    out.push_str("version = 5\n\nclip =\n{\n");
    let _ = writeln!(
        out,
        "\tname = \"{name}\"\n\tnum_samples = {}\n\tsample_rate = {sample_rate}\n\tis_binary_exact = false\n}}\n",
        samples.len()
    );

    out.push_str("bones =\n[\n");
    for bone in &skeleton.bones {
        let parent = bone
            .parent
            .and_then(|parent| skeleton.bones.get(parent))
            .map_or("", |parent| parent.name.as_str());
        let _ = writeln!(
            out,
            "\t{{\n\t\tname = \"{}\"\n\t\tparent = \"{parent}\"\n\t\tvertex_distance = 3.0\n\t}}",
            bone.name
        );
    }
    out.push_str("]\n\ntracks =\n[\n");

    for bone_index in 0..skeleton.bones.len() {
        let bone_name = skeleton
            .bones
            .get(bone_index)
            .map_or("", |bone| bone.name.as_str());
        let mut rotations = String::new();
        let mut translations = String::new();
        for frame in &samples {
            let values = frame.get(bone_index).map_or(&[][..], Vec::as_slice);
            let (rotation, translation) = local_transform(skeleton, bone_index, values);
            rotations.push_str("\t\t\t[ ");
            for (index, component) in rotation.iter().enumerate() {
                if index != 0 {
                    rotations.push_str(", ");
                }
                push_f32(&mut rotations, *component);
            }
            rotations.push_str(" ]\n");
            translations.push_str("\t\t\t[ ");
            for (index, component) in translation.iter().enumerate() {
                if index != 0 {
                    translations.push_str(", ");
                }
                push_f32(&mut translations, *component);
            }
            translations.push_str(" ]\n");
        }
        let _ = writeln!(
            out,
            "\t{{\n\t\tname = \"{bone_name}\"\n\t\trotations =\n\t\t[\n{rotations}\t\t]\n\t\ttranslations =\n\t\t[\n{translations}\t\t]\n\t}}"
        );
    }
    out.push_str("]\n");

    std::fs::write(out_path, out).with_context(|| format!("cannot write {}", out_path.display()))
}

struct Job {
    asf: PathBuf,
    amc: PathBuf,
    out: PathBuf,
}

fn collect_jobs(subjects_dir: &Path, out_dir: &Path) -> anyhow::Result<Vec<Job>> {
    let mut jobs = Vec::new();
    let mut subjects: Vec<PathBuf> = std::fs::read_dir(subjects_dir)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    subjects.sort();
    for subject in subjects {
        let mut asf_files: Vec<PathBuf> = std::fs::read_dir(&subject)?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("asf"))
            })
            .collect();
        asf_files.sort();
        let Some(default_asf) = asf_files.first().cloned() else {
            continue;
        };
        let mut amc_files: Vec<PathBuf> = std::fs::read_dir(&subject)?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("amc"))
            })
            .collect();
        amc_files.sort();
        for amc in amc_files {
            // A few subjects have one ASF per clip with the same file stem.
            let stem = amc
                .file_stem()
                .map_or_else(String::new, |stem| stem.to_string_lossy().into_owned());
            let matching = asf_files.iter().find(|asf| {
                asf.file_stem()
                    .is_some_and(|asf_stem| asf_stem.to_string_lossy() == stem)
            });
            let asf = matching.cloned().unwrap_or_else(|| default_asf.clone());
            let out = out_dir.join(format!("{stem}.acl.sjson"));
            jobs.push(Job { asf, amc, out });
        }
    }
    Ok(jobs)
}

/// Converts one clip, parsing its skeleton the first time a thread meets it.
fn convert_job(
    skeletons: &mut HashMap<PathBuf, Skeleton>,
    job: &Job,
    sample_rate: u32,
) -> anyhow::Result<()> {
    if !skeletons.contains_key(&job.asf) {
        let text = std::fs::read_to_string(&job.asf)?;
        skeletons.insert(
            job.asf.clone(),
            parse_asf(&text).with_context(|| format!("{}", job.asf.display()))?,
        );
    }
    let skeleton = skeletons
        .get(&job.asf)
        .ok_or_else(|| anyhow!("missing skeleton"))?;
    convert_clip(skeleton, &job.amc, &job.out, sample_rate)
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(subjects_dir), Some(out_dir)) = (args.first(), args.get(1)) else {
        bail!("usage: cmu2acl <subjects dir> <output dir> [sample rate]");
    };
    let sample_rate: u32 = args.get(2).map_or(Ok(24), |rate| rate.parse())?;
    if 120 % sample_rate != 0 {
        bail!("the sample rate must divide 120");
    }
    let out_dir = PathBuf::from(out_dir);
    std::fs::create_dir_all(&out_dir)?;

    let jobs = collect_jobs(Path::new(subjects_dir), &out_dir)?;
    println!("Converting {} clips ...", jobs.len());

    let num_threads = std::thread::available_parallelism().map_or(8, core::num::NonZero::get);
    let next = AtomicUsize::new(0);
    let failures = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..num_threads {
            scope.spawn(|| {
                let mut skeletons: HashMap<PathBuf, Skeleton> = HashMap::new();
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(index) else { break };
                    let result = convert_job(&mut skeletons, job, sample_rate);
                    if let Err(error) = result {
                        failures.fetch_add(1, Ordering::Relaxed);
                        eprintln!("{}: {error:#}", job.amc.display());
                    }
                }
            });
        }
    });

    let failed = failures.load(Ordering::Relaxed);
    println!("Done: {} converted, {failed} failed", jobs.len() - failed);
    Ok(())
}
