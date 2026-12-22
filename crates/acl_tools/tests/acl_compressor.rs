//! Runs the `acl_compressor` tool on small files.

#![expect(
    clippy::tests_outside_test_module,
    reason = "an integration test is a test crate of its own"
)]
// WebAssembly cannot start processes
#![cfg(not(target_family = "wasm"))]

use std::path::Path;
use std::process::Command;

/// A raw clip with one animated bone, and room for a `settings` block.
fn raw_clip(settings: &str) -> String {
    format!(
        r#"
version = 5
clip =
{{
    name = "test"
    num_samples = 4
    sample_rate = 30
    is_binary_exact = false
}}
{settings}
bones =
[
    {{
        name = "root"
        parent = ""
        vertex_distance = 3
    }}
]
tracks =
[
    {{
        name = "root"
        rotations = [ [ 0, 0, 0, 1 ] [ 0, 0, 0.6, 0.8 ] [ 0, 0.6, 0, 0.8 ] [ 0.6, 0, 0, 0.8 ] ]
        translations = [ [ 1, 2, 3 ] [ 4, 5, 6 ] [ 9, 8, 7 ] [ 3, 2, 1 ] ]
    }}
]
"#
    )
}

fn compress(name: &str, clip: &str) -> Vec<u8> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let input = dir.join(format!("{name}.acl.sjson"));
    let output = dir.join(format!("{name}.acl"));
    std::fs::write(&input, clip).expect("the clip is written");
    let result = Command::new(env!("CARGO_BIN_EXE_acl_compressor"))
        .arg(format!("-acl={}", input.display()))
        .arg(format!("-out={}", output.display()))
        .output()
        .expect("acl_compressor runs");
    assert!(
        result.status.success(),
        "acl_compressor failed: {}",
        String::from_utf8_lossy(&result.stdout)
    );
    std::fs::read(&output).expect("the output is readable")
}

/// Like the C++ tool, only the settings of a track list file and of a config file are used. The
/// `settings` block of a raw clip file is ignored.
#[test]
fn ignores_the_settings_of_a_raw_clip() {
    let without_settings = compress("raw_clip_without_settings", &raw_clip(""));
    let with_settings = compress(
        "raw_clip_with_settings",
        &raw_clip(
            r#"settings =
{
    rotation_format = "quatf_full"
    translation_format = "vector3f_full"
    scale_format = "vector3f_full"
}"#,
        ),
    );
    assert!(
        with_settings == without_settings,
        "the settings of the raw clip changed the output"
    );
}
