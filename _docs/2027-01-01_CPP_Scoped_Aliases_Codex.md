# GPU C++ scoped type aliases

## Scope and decision

Continue native Strata compilation on top of dc13d18 and local PTX work.
72 of 105 engine C++ paths resolved from the inventory contained int32_t
or uint32_t. This source search is not a compilation count. Release v0.2.5
failed on the new doorbell test at C++ token 9 (expected return type).
The canonical PC prompt was absent. Applied the stricter MILSPEC/start gate.

## Implementation

src/gpu_cpp_lower.cuh and src/gpu_cpp_library.inl store aliases with their
namespace and canonical type. Lookup walks parents for unqualified uses.
The parser accepts same-type redeclarations and rejects conflicts.
include/cpp/cstdint supplies exact 32-bit names using these declarations.
No token substitutions or widening of unsupported 8/16/64-bit types.
Updated docs/cpp.md and docs/strata.md.

## Commands and tests

* ninja -C build-win/unit-wave -j1 gpucc succeeded, with ptxas warnings
  about stack sizes. build-win/alias32/build.log.
* ctest --test-dir build-win/unit-wave -R 'cpp_subset|cpp_vendor|win64_abi'
  --output-on-failure -j1 passed 3/3 in 144.08 s. build-win/alias32/tests.log.
  tests/cpp_msvc.cpp and tests/cpp_msvc_host.cpp exercise scope shadowing,
  const pointers, decorated exports and unsigned wraparound. Negative
  cases in tests/cpp_subset.cmake verify diagnostics and output preservation.
* In build-win/alias32, cmake -Dcompiler=C:/Dev/gpucc/build-win/unit-wave/gpucc.exe
  -Dengine=C:/Dev/g246/engine -P ../../tests/strata_doorbell.cmake passed
  separately on SM 86 and SM 120. tests/strata_doorbell.cpp includes the
  unmodified ce989bd52 header. Each run compared 80 results with MSVC.
  Both GPU objects had SHA-256
  93b9e560e7ec01b44fb40805815de6726ddc8a83c8cec3623b0833aa20900105.
* git diff --check passed.

## Review and remaining work

Top-level const aliases are rejected rather than losing qualifiers.
No production edges removed. The GPU probes with just the engine include
path still rejected ink_host_avx512_gate.cpp, mmq_absent.cpp and
draft_source.cpp. These are isolated probes without full CMake flags.
Next address ordinary free-function prototypes, narrower integers and
aggregate declarations. No complete Strata link or release was attempted.
