# GPU C++ free-function declarations and Win64 entry points

## Requirement and decision

Continue native compilation of Strata on GPUCC dc13d18 with the local
scoped alias changes. The canonical CLAUDE-FABLE-5.md was missing so
the stricter MILSPEC and implementation start gate apply. No dependency
additions. The engine checkout was ce989bd52.

## Implementation

src/gpu_cpp_lower.cuh tracks one overload entry per signature and reuses
the original slot after a definition. Parameter names can be omitted.
Conflicting linkage, return type and noexcept, duplicate definitions
and propagation of hidden GPU exception state through forward declarations
are rejected. Added the standard two-argument main form.

src/main.cu, src/cpp_api.hpp and src/cpp.cu pass the opt-in Win64
--msvc-free-functions setting into the GPU parser. src/gpu_cpp_msvc.inl
handles nested pointer types. Using an explicit flag preserves GPUCC
symbol names for existing multi-file builds. docs/cpp.md and docs/strata.md
describe the limits and smoke test.

## Tests and review

* ctest --test-dir build-win/unit-wave -R 'cpp_subset|cpp_vendor|win64_abi'
  --output-on-failure -j1 passed 3/3 on the final build (133.51 seconds).
  See build-win/prototypes/abi-tests.log. git diff --check passed.

* ninja -C build-win/unit-wave -j1 gpucc succeeded with existing ptxas
  stack-size warnings. See build-win/prototypes/abi-build.log and link.log.
* tests/cpp_subset.cmake compiles a pair of translation units in one batch,
  with overloads, mutual recursion and repeated declarations. The initial
  test linked bare objects without CRT startup. Fixed the test to pass
  the runtime libraries explicitly to link.exe. The separate round trip
  calls MSVC from GPUCC and GPUCC from MSVC, including char* argv[].
* From build-win/prototypes on each GPU, cmake
  -Dcompiler=C:/Dev/gpucc/build-win/unit-wave/gpucc.exe
  -Dengine=C:/Dev/g246/engine -P ../../tests/strata_inkling_launcher.cmake
  compiled the unmodified Inkling2 launcher and linked a test MSVC run
  implementation. Both processes returned 42, checking quoted arguments
  and the argv terminator. dumpbin /symbols inkling_main.obj showed main
  and ?run@inkling2@strata@@YAHHPEAPEAD@Z. SHA-256 on both GPUs was
  97eb6159e00f35d838ab0a88b7b2b4984c5d2ac3ef1194df30c68d1e6ae97d5a.
* The local multi_engine.cpp probe included the original Inkling2, Qwen35,
  Hy4 and native_gr_norm headers. dumpbin showed three distinct run
  imports and the expected forward export.

## Limits

The standalone launcher is outside the unified target. No change to the
209 remaining external compiler invocations or evidence of end-to-end
inference. ink_host_avx512_gate.cpp progressed past available() to the
uint8_t parameter. Narrow integer types, vendor C++ library headers and
full class ABI support remain open. No public release changes.
