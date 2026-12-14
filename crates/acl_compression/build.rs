//! The SIMD flavor and the other cfgs of `acl_core` (see its build script), so that the whole
//! library follows the same C++ code path.

fn main() {
    let checks = std::env::var("DEP_ACL_CORE_CHECK_CFGS").expect("acl_core gives its cfgs");
    let cfgs = std::env::var("DEP_ACL_CORE_CFGS").expect("acl_core gives its cfgs");
    for check in checks.split(';').filter(|check| !check.is_empty()) {
        println!("cargo::rustc-check-cfg={check}");
    }
    for cfg in cfgs.split(';').filter(|cfg| !cfg.is_empty()) {
        println!("cargo::rustc-cfg={cfg}");
    }
}
