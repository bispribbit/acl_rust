# acl_rust

A Rust port of the [Animation Compression Library](https://github.com/nfrechette/acl) (ACL) v2.2.0 by Nicholas Frechette.

The compressed format is the same as in the C++ library, so a clip that the C++ library compresses can be decompressed here. The decompression code follows the C++ SSE code path closely, using the same intrinsics in the same order. On the same input it gives bit-identical output, and it runs at the same speed.

## Status

| Part | State |
| --- | --- |
| Compressed format reader (`compressed_tracks`, format versions 7 to 13: ACL 2.0 and later; tested on 12 and 13) | Done |
| RTM math used by decompression (SSE4.2, no FMA) | Done |
| Transform decompression (`vqvf`, `vqf`, `vqsf`): seek, `decompress_tracks`, `decompress_track` | Done, bit-exact with C++ |
| Database (streaming): `build_database`, `split_database_bulk_data`, `strip_database_quality_tier`, database context and streamers, seek with a database | Done, bit-exact with C++ |
| Scalar track decompression (`float1f` to `float4f`, `vector4f`, extended samples) | Done, bit-exact with C++ |
| Compression (`acl_compressor`, every config of `acl/test_data`) | Done, bit-exact with C++ |
| Peak memory estimate (`estimate_compression_peak_memory_usage`, `compression_memory_desc_t`) | Done: counts the buffers of the Rust compression, tested against its measured peak |

## Crates

The library is split as the directories of the C++ library, so that a game ships only the runtime:

| Crate | Contents | `std` |
| --- | --- | --- |
| [`acl_core`](crates/acl_core) | Math, compressed formats (`compressed_tracks`, `compressed_database`), shared types | Optional (`no_std` + `alloc`) |
| [`acl_decompression`](crates/acl_decompression) | Decompression and database streaming: the runtime | Optional (`no_std` + `alloc`) |
| [`acl_compression`](crates/acl_compression) | Compression, database building, peak memory estimate, SJSON clip reader and writer (`io`) | Required |

A game depends on `acl_core` and `acl_decompression` (with `default-features = false` for `no_std`), and its tools also on `acl_compression`.

## Usage

```rust
use acl_core::{AlignedBuffer, CompressedTracks, SampleRoundingPolicy};
use acl_decompression::{DecompressionContext, DefaultTransformDecompressionSettings, PoseWriter};

let buffer = AlignedBuffer::from_bytes(&std::fs::read("clip.acl")?);
let tracks = CompressedTracks::new(buffer.as_bytes(), false)?;

let mut context = DecompressionContext::<DefaultTransformDecompressionSettings>::new();
context.initialize(tracks)?;
context.seek(0.5, SampleRoundingPolicy::None);

let mut pose = PoseWriter::new(tracks.num_tracks());
context.decompress_tracks(&mut pose);
```

As in C++, `TrackWriter` lets you write the output straight into your own pose format. `DecompressionSettings` removes the code for formats and features you don't use at compile time.

The runtime (`acl_core` and `acl_decompression`) is `no_std` and needs only `alloc`. Its default `std` feature only makes it use the `std` float functions. Without that feature, it uses SSE4.1 instructions on x86-64, or the `libm` crate on other targets. These functions are exactly rounded, so the output is the same with or without `std`.

The build targets `x86-64-v2` (SSE4.2 and POPCNT, see `.cargo/config.toml`), which is the instruction set of ACL's `ACL_ISA_LEVEL=v2`. With `-C target-cpu=x86-64-v3` (AVX2, FMA, BMI1, BMI2 and LZCNT), as ACL's `ACL_ISA_LEVEL=v3`, the library unpacks constant rotations with the arithmetic of the C++ AVX code path, which gives other poses than v2. FMA is never used where the C++ source does not ask for it. CI compares this build with C++ built at v3. Build C++ with `-march=x86-64-v2` or `-march=x86-64-v3` to compare: some compilers default to a higher level (GCC on Ubuntu 26.04 defaults to x86-64-v3), and AVX alone changes the output of C++ ACL. At the same level, g++, clang++ and MSVC give the same output.

## Platforms

The C++ library computes in a different order on each SIMD instruction set, so its output differs between platforms. The library follows the C++ code path of its target (see `crates/acl_core/build.rs`), and CI compares each one with the C++ library built for it:

| Target | C++ code path | Compared with |
| --- | --- | --- |
| x86-64, and 32-bit x86 with SSE2 | SSE2 to SSE4 | C++ on x86-64 (32-bit x86 gives the same output as x86-64) |
| ARM64 | NEON with fused multiply-adds | C++ built with clang on ARM64 (g++ with `ACL_FP_CONTRACT=off`) |
| 32-bit ARM with NEON | NEON | Not compared yet |
| WebAssembly with `simd128` | WASM SIMD | C++ built with emscripten, run with node |
| Others (RISC-V, WebAssembly without SIMD, ...) | No intrinsics (`RTM_NO_INTRINSICS`) | C++ built without intrinsics |

The environment variable `ACL_SIMD_FLAVOR` (`sse`, `neon64`, `neon`, `wasm` or `scalar`) runs the code path of another platform, for instance to check the ARM64 output on an x86-64 machine.

On ARM64 the C++ output also depends on the compiler. RTM's `#pragma float_control(precise, on)` turns floating point contraction on under clang, even with `-ffp-contract=off`: clang fuses the multiply and add of each expression in RTM's scalar code (`scalar_neg_mul_sub`, thus `scalar_lerp`, and the ARM64 `quat_mul_vector3`), and GCC does not. Clang builds every Android and Apple program, thus the library fuses them as clang does. Build with the environment variable `ACL_FP_CONTRACT=off` to get the output of C++ ACL built with GCC.

## Validation against the C++ library

[`cpp_reference`](cpp_reference) is a small C++ program built on the C++ library. It has the same `dump` and `bench` commands as `acl_bench`.

- `dump` decompresses every clip at every key frame and every midpoint between key frames, with each of the four rounding policies. It also runs `decompress_track` on every track, then prints a hash of the output values.
- `dump --all` does the same with the settings that support every format and feature, such as full-precision formats, per-track rounding and the `always` rotation normalization policy.
- `dump --db` builds a database from each clip compressed with database support, then prints the hashes of the built clip and databases (1 MB and 4 KB chunks, split and stripped) and of the decompressed output with every tier inline and with the tiers streamed in and out. On the 53 transform regression clips of each database config, the output is identical.

Results:

- **CMU (2,514 clips, default compression settings)**: identical output on every clip, with both the default and all-features settings.
- **Regression clips (62 clips: 53 transform clips and 9 scalar track lists, compressed with each of the 23 configs of `acl/test_data`, plus the raw inputs)**: identical output on all 1,490 clips with the all-features settings, scalar track lists with extended samples included.

```sh
cmake -S cpp_reference -B target/cpp_reference -DACL_DIR=<path to the acl clone>
cmake --build target/cpp_reference --config Release
cargo build --release -p acl_bench

target/release/acl_bench dump <dir of .acl clips> > rust.txt
target/cpp_reference/Release/acl_cpp_reference dump <dir of .acl clips> > cpp.txt
```

## Performance

Both tools time `seek` followed by `decompress_tracks` at 100 sample times over each clip, played forward, backward and in random order:

- **Warm CPU cache**: the median of 50 passes.
- **Cold CPU cache**: one byte per cache line of a 32 MB buffer is written before each decompression, then a second copy of the clip is decompressed to warm up the code and the output pose, as the ACL benchmark does. The median of the 100 times is reported.

Times come from a serialized `rdtsc`, converted to nanoseconds.

The C++ build is MSVC 2022 with `/O2 /arch:SSE4.2`, the same flags as ACL's CMake with `ACL_ISA_LEVEL=v2`. The Rust build is the release profile.

Each context and each clip sits on its own 4 KB-aligned pages in both tools, so warming one never warms another.

**CMU, 2,514 clips, warm CPU cache**: median over clips of the best of 3 runs per clip; the ratio is total Rust time over total C++ time.

| Playback | C++ | Rust | Rust / C++ |
| --- | --- | --- | --- |
| Forward | 489.3 ns | 492.5 ns | 1.009 |
| Backward | 489.0 ns | 492.4 ns | 1.009 |
| Random | 490.1 ns | 493.9 ns | 1.010 |

**CMU, every 10th clip (252 clips), cold CPU cache**: best of 2 runs per clip.

| Playback | C++ | Rust | Rust / C++ |
| --- | --- | --- | --- |
| Forward | 751.4 ns | 761.4 ns | 1.024 |
| Backward | 731.4 ns | 751.4 ns | 1.025 |
| Random | 756.4 ns | 761.4 ns | 1.016 |

Per clip, the cold ratio spreads from about 0.86 to 1.20 (5th to 95th percentile). A single cold measurement is noisy, so compare the totals.

**ARM64**: 18 clips of the ACL regression data (`uniformly_sampled_quant_drop_largest`), on a GitHub runner with a Neoverse V3. C++ is built with clang. The ratio is the geometric mean over clips and playback orders of the medians of 8 runs.

| CPU cache | Rust / C++ |
| --- | --- |
| Warm | 1.011 |
| Cold | 1.006 |

The ARM64 times were measured with a pose writer that does not check the track index, as in C++. The x86-64 tables are older: their Rust times include the bounds checks of `PoseWriter`.

**WebAssembly with SIMD**: 18 clips of the same data, in Node.js 24 (V8) on a GitHub runner with an AMD EPYC 9V45. C++ is built with emscripten and `-O3 -msimd128`, Rust for `wasm32-wasip1` with `+simd128`. Rust / C++ is 1.02 with a warm cache and 0.86 with a cold one. The ratio depends a lot on the CPU: it is 0.65 with a warm cache on a Ryzen 9 5900X, for a reason that is not known.

**Scalar tracks, warm CPU cache**: the 9 scalar track lists of the regression data, on GitHub runners. Each one decompresses in 10 to 30 ns.

| Target | CPU | Rust / C++ |
| --- | --- | --- |
| x86-64 (C++ built with clang) | Xeon 6975P-C | 1.02 |
| ARM64 (C++ built with clang) | Neoverse V3 | 0.98 |
| WebAssembly with SIMD | EPYC 9V45 | 0.92 |

**FMA on x86-64**: neither library uses it, even at `x86-64-v3`. Fusing the multiply-adds of the decompression changes the output and saved only 2% on top of `x86-64-v3`, with a warm cache on an EPYC 9V74. Building for `x86-64-v3` itself saved 8% there.

The CMU clips were converted from the public ASF/AMC files with [`cmu2acl`](crates/acl_tools) and compressed with the C++ `acl_compressor` ([`scripts/compress_with_cpp.sh`](scripts/compress_with_cpp.sh)). The ACL v2.2.0 release post used a different conversion of the CMU database, and the Paragon data it used is not public. The absolute numbers here therefore differ from that post; the comparison between C++ and Rust uses the same clips on the same machine.

## License

[MIT](LICENSE), the license of the original. This port is a machine translation of the C++ code, made with Claude, so the copyright of the original authors applies to it: keep their notices when you copy or distribute it. The license files of ACL, RTM and sjson-cpp are reproduced in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
