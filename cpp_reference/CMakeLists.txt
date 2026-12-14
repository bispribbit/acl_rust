# C++ reference harness: decompresses the same compressed clips as acl_bench with the C++ library,
# to compare the outputs bit for bit and to measure the decompression time with the same method.
#
#   cmake -S cpp_reference -B target/cpp_reference -DACL_DIR=C:/GitHub/acl
#   cmake --build target/cpp_reference --config Release
cmake_minimum_required(VERSION 3.16)
project(acl_cpp_reference CXX)

set(ACL_DIR "" CACHE PATH "Path to a clone of the C++ ACL v2.2.0 repository (with its submodules)")
if(NOT EXISTS "${ACL_DIR}/includes/acl/decompression/decompress.h")
	message(FATAL_ERROR "Set ACL_DIR to a clone of https://github.com/nfrechette/acl")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(acl_cpp_reference main.cpp)
target_include_directories(acl_cpp_reference PRIVATE "${ACL_DIR}/includes" "${ACL_DIR}/external/rtm/includes" "${ACL_DIR}/external/sjson-cpp/includes")
target_compile_definitions(acl_cpp_reference PRIVATE ACL_USE_SJSON)

# The same instruction set as the Rust build (x86-64-v2: SSE4.2 and POPCNT, no AVX), as ACL's own
# CMake does with ACL_ISA_LEVEL=v2.
if(MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
	target_compile_options(acl_cpp_reference PRIVATE /arch:SSE4.2 /Oi /W4 /permissive-)
	target_compile_definitions(acl_cpp_reference PRIVATE __SSE3__ __SSSE3__ __SSE4_1__ __SSE4_2__ _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
	target_compile_options(acl_cpp_reference PRIVATE -Wall -Wextra)
	if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
		target_compile_options(acl_cpp_reference PRIVATE -msse4.2 -mpopcnt)
	endif()
	if(WIN32)
		target_compile_definitions(acl_cpp_reference PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
	endif()
endif()

# The C++ counterpart of the scalar flavor of the Rust build (ACL_SIMD_FLAVOR=scalar): RTM and ACL
# without intrinsics, as ACL's own CMake does with USE_SIMD_INSTRUCTIONS=false.
option(ACL_NO_INTRINSICS "Build without SIMD intrinsics (RTM_NO_INTRINSICS)" OFF)
if(ACL_NO_INTRINSICS)
	target_compile_definitions(acl_cpp_reference PRIVATE RTM_NO_INTRINSICS)
endif()

# WebAssembly with emscripten (emcmake cmake ...), as ACL's own acl_compressor: WASM SIMD unless
# ACL_NO_INTRINSICS, run with node and the raw node file system.
if(EMSCRIPTEN)
	if(NOT ACL_NO_INTRINSICS)
		target_compile_options(acl_cpp_reference PRIVATE -msimd128)
	endif()
	target_compile_options(acl_cpp_reference PRIVATE -fwasm-exceptions)
	target_link_options(acl_cpp_reference PRIVATE -fwasm-exceptions "SHELL:-s NODERAWFS=1" "SHELL:-s ENVIRONMENT=node"
		"SHELL:-s ALLOW_MEMORY_GROWTH=1" "SHELL:-s STACK_SIZE=5MB")
endif()
