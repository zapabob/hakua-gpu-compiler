# Strata warp reductions and GDN gating

## Requirement and scope

Move more CUDA device work from the NVCC frontend to GPUCC while
preserving results. Baseline 1465378, Strata g246 at 3c8f09b44.
The canonical CLAUDE-FABLE-5.md remained absent. Applied home AGENTS,
milspec-codex-standard, common, implementation start, skill selection,
security, application, C/C++ and Python SOPs and Windows design.
The independent dual246 build is still using its previous options.

## Changes

- WARP-1. src/gpu_ptx_emit.cuh emits indexed, up, down and XOR warp
  shuffles. Binary64 and wide integer values use two 32-bit operations
  with the same control and participation mask. Up uses the lower clamp.
  Added fixed-width loop declarations and evaluation of discarded
  expressions cast to void. The original RMSNorm input previously
  stopped at token 2361 on an unresolved shuffle.
- WARP-2. scripts/strata_entries.py selects rms_norm_weighted_kernel,
  gdn_gate_kernel and softplus_dev. Keep the original helper in the NVCC
  oracle and drop its unused definition from the generated host file
  only if no callers remain. README.md, docs/cuda.md and docs/strata.md
  describe the new scope.
- tests/ptx_kernels.cu and tests/ptx_driver.cpp check eight-lane groups
  with nonzero low bits in double values. tests/strata_elementwise.cu
  checks the unmodified Strata public API and the NVCC reference.

## Verification

VS 2022, CUDA 13.5, existing Ninja Release and element246 caches

~~~powershell
cmake --build build-win --target gpucc -j1
build-win/gpucc.exe --external-math --device-entry=rms_norm_weighted_kernel --device-entry=gdn_gate_kernel --device-helper=softplus_dev -IC:/Dev/g246/engine/include C:/Dev/g246/engine/src/kernels/cuda/elementwise.cu -o build-win/reduce.ptx
cmake --build build-win --target ptx_driver -j1
ctest --test-dir build-win -V -R "strict_|ptx_|gpu_sequence"
cmake --build build-win/element246 --target gpucc_elementwise_check CMakeFiles/strata_kernels.dir/gpucc-entries/elementwise.cu.obj CMakeFiles/strata_kernels.dir/gpucc-entries/elementwise.kernels.cu.obj -j1
build-win/element246/gpucc_elementwise_verify.exe
$env:GPUCC_TEST_COMPILER=(Resolve-Path build-win/gpucc.exe).Path
uv run --offline --no-project --with pytest python -m pytest -q tests/test_strata_entries.py
~~~

WARP-1 build-win/reduce-ctest.log records 23/23 passes with 64/64
double values matched in each direct and generated-host run on SM 86
and 120. Python integration passed 6/6. WARP-2 build-win/reduce-check.log
records both engine objects. build-win/reduce-final.log records the
rebuild after removing the unused definition. A direct rerun returned
0 with 96 RMS comparisons across RTX 3080 and RTX 5060 Ti. Each GPU
tested 2, 4 and 7 rows by 1, 31, 32, 33, 255, 256, 257 and 1025
columns with and without weights, including four sentinel rows.
Each GDN gate comparison matched 65,795 floats including the guard
region. Inputs included the softplus threshold and large exponents.

## Review and limits

Manual milestone review because agent-self-review-evolution was absent.
Kept checks on the actual public launch path. No global rule changes.
Existing ptxas recursive stack analysis and MSVC C4211 warnings in
NVCC-generated stubs remain. The gate test uses the one-token case.
NVCC still packages inline PTX and supplies math functions. The ongoing
full build (Ninja PID 12260, last completed step 76/247) has not yet
linked. Check link and inference separately. No throughput claim.
