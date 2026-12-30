# CUDA binary64 and literal rounding

## Requirements and decisions

FP64-1 extends GPU-generated PTX for doubles. FP64-2 tests round-to-nearest,
ties-to-even and reproducibility against this PC's CUDA 13.5 toolchain.
The Windows pre-implementation prompt remained unavailable. Applied the
stricter local MILSPEC and implementation start gate. No new dependencies.

## Changes

- src/gpu_ptx_emit.cuh, src/ptx.cu: carry operand width through arithmetic,
  conversion, comparisons, helper calls, scalar arguments, pointer indexing,
  static and dynamic shared memory and host launch code. Strict arithmetic
  retains separate multiply and add unless the source explicitly uses FMA.
- src/gpu_ptx_literal.cuh, src/ptx_api.hpp, src/main.cu: parse strict CUDA
  constants as integer ratios in the GPU emitter. Bound the significand
  and preserve discarded nonzero digits for midpoint decisions. Offer
  --fp-literals=nvcc with --fp-strict for two-stage decimal float rounding.
- CMakeLists.txt, tests/fp_ops.cu, tests/ieee754.cu, tests/ptx_driver.cpp,
  tests/ptx_kernels.cu, tests/ptx_invalid.cmake: numerical comparisons,
  generated launcher, invalid inputs and contraction tests. README.md and
  docs/cuda.md describe precision and the reference profiles.

## Verification and self-review

Ran from the x64 VS environment with CMake 3.31.6.

```
cmake --build build-win -j2
ctest --test-dir build-win -V -j1
cmake --build build-win/strata-unified --target strata gpucc_strata_bitexact_check gpucc_entries_86 gpucc_entries_120 -j2
build-win/strata-unified/strata.exe --version
```

- FP64-1: the first driver load failed. ptxas -arch=sm_86 identified a
  missing rounding qualifier on cvt.f64.s32. Added explicit rn for integer
  sources. Both GPUs then loaded and executed the modules. Generated
  reverse_double matched all 64 outputs on each GPU and rejected four
  bytes of dynamic storage.
- FP64-2: SM86 and SM120 each matched NVCC for 458,752 binary32 and
  589,824 binary64 outputs per profile, including signed zeros, NaNs,
  infinities and subnormals. Separate and fused results differed on
  1,385 binary32 and 423 binary64 rows per device. Host C/C++ matched
  MSVC /fp:strict for 327,680 results per format.
- The first literal comparison exposed a real discrepancy on both GPUs.
  NVCC rounded 1.000000059604644775390626f down. Direct rounding gives
  the next binary32 value. Rejected silently changing strict semantics
  or removing the case. Retained fixed IEEE expectations in strict mode
  and a separate NVCC oracle in compatibility mode. All ten constants
  passed in each profile on both cards. Local supplementary host check
  (build-win/verify-round.cpp, cl /std:c++17 /O2 /EHsc) matched MSVC
  from_chars in 10,000 float and 9,980 double cases. Excluded 20 failed
  reference conversions. No organisation-wide rule changes.
- Supplementary GPU emitter stress test using build-win/random-round.cu
  matched Python binary64 for 2,560 constants across 20 kernels, including
  values just below, at and above the zero/subnormal midpoint. Retained
  a tie broken at decimal position 900 in tests/ptx_invalid.cmake. Ran
  cmake -Dcompiler=C:/Dev/gpucc/build-win/gpucc.exe -P ../tests/ptx_invalid.cmake
  from build-win after adding it, exit 0 (double-sticky.txt).
- Local evidence in build-win/double-full.txt and double-strata.log.
  Strata 0.20.0 linked. S2 dequant, S2 GEMV and RMSNorm had zero
  differences. Ran gpucc_entries_86.exe with CUDA_VISIBLE_DEVICES=0
  and gpucc_entries_120.exe with CUDA_VISIBLE_DEVICES=1. Both passed
  all reported comparisons, including Top64 and the SM120 BF16 checks.

Full CTest passed 27/27 in 265.16 s. The later additional sticky case
also passed separately. C99 passed 39/39. Zstd matched 128/128, with
1M calls taking 24.702 ms vs 10.480 ms for cl. SQLite returned 50005000
in both runs, taking 1270.609 ms vs 308.872 ms for 100 sums. These
single-run timings measure generated code execution, not compilation.

## Limits and next checks

Execution parity applies to the recorded inputs and flags, not object
bytes. The Strata build remains hybrid and some kernels explicitly use
approximate functions. Full IEEE exception behaviour, selectable rounding
directions, literal conversion outside strict CUDA mode, and arbitrary
C++ overload resolution remain outside these tests. Next extend the
same literal checks to the C and C++ paths and test whole-model outputs.
