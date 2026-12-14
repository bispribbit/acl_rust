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

fn main() {
    println!(
        "cargo::rustc-check-cfg=cfg(acl_simd, values(\"sse\", \"neon64\", \"neon\", \"wasm\", \"scalar\"))"
    );
    println!("cargo::rerun-if-env-changed=ACL_SIMD_FLAVOR");

    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has_feature = |name: &str| features.split(',').any(|feature| feature == name);

    // `acl_x86`: the SSE2 instructions are available (x86-64, or 32-bit x86 with SSE2). The
    // `Vector4f` backend and the integer unpacking use them whatever the flavor.
    println!("cargo::rustc-check-cfg=cfg(acl_x86)");
    if arch == "x86_64" || (arch == "x86" && has_feature("sse2")) {
        println!("cargo::rustc-cfg=acl_x86");
    }

    // `acl_wasm_simd`: the WebAssembly SIMD instructions are available.
    println!("cargo::rustc-check-cfg=cfg(acl_wasm_simd)");
    if arch == "wasm32" && has_feature("simd128") {
        println!("cargo::rustc-cfg=acl_wasm_simd");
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
    println!("cargo::rustc-cfg=acl_simd=\"{flavor}\"");

    // Shorthands: `acl_neon` for both NEON flavors, `acl_fused_mul_add` where RTM fuses
    // `vector_mul_add` and `vector_neg_mul_sub` (`vfmaq_f32` and `vfmsq_f32` on ARM64).
    println!("cargo::rustc-check-cfg=cfg(acl_neon)");
    println!("cargo::rustc-check-cfg=cfg(acl_fused_mul_add)");
    if flavor.starts_with("neon") {
        println!("cargo::rustc-cfg=acl_neon");
    }
    if flavor == "neon64" {
        println!("cargo::rustc-cfg=acl_fused_mul_add");
    }
}
