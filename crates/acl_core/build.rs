//! Picks the SIMD flavor: the set of algorithms that the C++ library (RTM and ACL) uses on the
//! target. Each flavor does its float operations in the order of the matching C++ code path, so
//! the output is bit-exact with the C++ library built for the same target.
//!
//! - `sse`: x86 and x86-64 (`RTM_SSE2_INTRINSICS`, and SSE4.1 where enabled)
//! - `neon64`: ARM64 (`RTM_NEON64_INTRINSICS`): fused multiply-adds where RTM asks for them
//! - `neon`: 32-bit ARM with NEON (`RTM_NEON_INTRINSICS`)
//! - `wasm`: WebAssembly with SIMD (`RTM_WASM128_INTRINSICS`): the SSE algorithms, but `std::min`
//!   and `std::max` semantics and the left-to-right double `quat_mul`
//! - `scalar`: every other target (`RTM_NO_INTRINSICS`)
//!
//! The flavor only picks algorithms: the instructions follow the target. Setting the environment
//! variable `ACL_SIMD_FLAVOR` overrides the flavor, for instance to run the ARM64 algorithms on
//! an x86-64 machine and compare them with the output of the C++ library built for ARM64.
//!
//! On ARM64 the output also depends on the C++ compiler. RTM wraps its headers in
//! `#pragma float_control(precise, on)`, which turns floating point contraction on under clang,
//! whatever `-ffp-contract` says: clang fuses each multiply and add of one expression in the scalar
//! code of RTM (`scalar_neg_mul_sub`, `quat_dot`, the ARM64 `quat_mul_vector3`, ...) into one
//! instruction, and GCC does not. Clang builds every Android and Apple program, thus the `neon64`
//! flavor fuses them as clang 16 and later does (cfg `acl_fp_contract`). Setting the environment
//! variable `ACL_FP_CONTRACT` to `off` gives the output of C++ ACL built with GCC instead (`clang`
//! is the default).

fn main() {
    // The cfgs, also given to the crates that depend on `acl_core` (see `emit`)
    let mut cfgs: Vec<String> = Vec::new();
    let mut checks: Vec<String> = Vec::new();
    checks.push(
        "cfg(acl_simd, values(\"sse\", \"neon64\", \"neon\", \"wasm\", \"scalar\"))".to_owned(),
    );
    println!("cargo::rerun-if-env-changed=ACL_SIMD_FLAVOR");

    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has_feature = |name: &str| features.split(',').any(|feature| feature == name);

    // `acl_x86`: the SSE2 instructions are available (x86-64, or 32-bit x86 with SSE2). The
    // `Vector4f` backend and the integer unpacking use them whatever the flavor.
    checks.push("cfg(acl_x86)".to_owned());
    if arch == "x86_64" || (arch == "x86" && has_feature("sse2")) {
        cfgs.push("acl_x86".to_owned());
    }

    // `acl_wasm_simd`: the WebAssembly SIMD instructions are available.
    checks.push("cfg(acl_wasm_simd)".to_owned());
    if arch == "wasm32" && has_feature("simd128") {
        cfgs.push("acl_wasm_simd".to_owned());
    }

    let flavor = match std::env::var("ACL_SIMD_FLAVOR") {
        Ok(flavor) if !flavor.is_empty() => flavor,
        _ => match arch.as_str() {
            "x86_64" => "sse".to_owned(),
            "x86" if has_feature("sse2") => "sse".to_owned(),
            "aarch64" | "arm64ec" => "neon64".to_owned(),
            "arm" if has_feature("neon") => "neon".to_owned(),
            "wasm32" | "wasm64" if has_feature("simd128") => "wasm".to_owned(),
            _ => "scalar".to_owned(),
        },
    };
    assert!(
        matches!(
            flavor.as_str(),
            "sse" | "neon64" | "neon" | "wasm" | "scalar"
        ),
        "ACL_SIMD_FLAVOR must be sse, neon64, neon, wasm or scalar, not {flavor}"
    );
    assert!(
        flavor != "sse" || arch == "x86_64" || (arch == "x86" && has_feature("sse2")),
        "the sse flavor needs x86 with SSE2"
    );
    cfgs.push(format!("acl_simd=\"{flavor}\""));

    // Shorthands: `acl_neon` for both NEON flavors, `acl_fused_mul_add` where RTM fuses
    // `vector_mul_add` and `vector_neg_mul_sub` (`vfmaq_f32` and `vfmsq_f32` on ARM64).
    checks.push("cfg(acl_neon)".to_owned());
    checks.push("cfg(acl_fused_mul_add)".to_owned());
    if flavor.starts_with("neon") {
        cfgs.push("acl_neon".to_owned());
    }
    if flavor == "neon64" {
        cfgs.push("acl_fused_mul_add".to_owned());
    }

    // `acl_fp_contract`: the plain float expressions of RTM are fused as clang fuses them. A fused
    // multiply-add does not round the product, thus the result can change with the compiler flags
    // and the target. rustc never fuses a multiply and an add by itself.
    checks.push("cfg(acl_fp_contract)".to_owned());
    println!("cargo::rerun-if-env-changed=ACL_FP_CONTRACT");
    let contract = match std::env::var("ACL_FP_CONTRACT") {
        Ok(contract) if !contract.is_empty() => contract,
        _ if flavor == "neon64" => "clang".to_owned(),
        _ => "off".to_owned(),
    };
    assert!(
        matches!(contract.as_str(), "clang" | "off"),
        "ACL_FP_CONTRACT must be clang or off, not {contract}"
    );
    assert!(
        contract == "off" || flavor == "neon64",
        "ACL_FP_CONTRACT=clang needs the neon64 flavor"
    );
    if contract == "clang" {
        cfgs.push("acl_fp_contract".to_owned());
    }
    emit(&cfgs, &checks);
}

/// Prints the cfgs for this crate, and as metadata for the build scripts of the crates that
/// depend on it (`DEP_ACL_CORE_CFGS` and `DEP_ACL_CORE_CHECK_CFGS`, separated by semicolons): the
/// whole library then uses the same flavor.
fn emit(cfgs: &[String], checks: &[String]) {
    for check in checks {
        println!("cargo::rustc-check-cfg={check}");
    }
    for cfg in cfgs {
        println!("cargo::rustc-cfg={cfg}");
    }
    println!("cargo::metadata=check_cfgs={}", checks.join(";"));
    println!("cargo::metadata=cfgs={}", cfgs.join(";"));
}
