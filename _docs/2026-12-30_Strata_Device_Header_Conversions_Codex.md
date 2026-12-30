# Named CUDA helpers and Strata half conversions

## Scope and decisions

Extend the mixed-file GPU path from 9c35fd9 to read conversion helpers
from the original g246 headers at 3c8f09b44. The canonical
CLAUDE-FABLE-5.md remained absent. Applied the stricter home AGENTS,
milspec-codex-standard, implementation start, skill selection, security,
application, C/C++ and Python SOPs and Windows design.

## Changes

- HDR-1. src/main.cu and src/ptx_api.hpp accept --device-helper in
  the same bounded list as --device-entry. src/gpu_ptx_emit.cuh looks
  up helpers in parallel, indexes them before kernels and inlines calls.
  Added OR precedence, compound OR, scalar prefix increment, uint16_t
  conversions and four-byte scalar representation copies. The final
  operation copies raw bits so signalling NaNs reach Strata's policy.
- HDR-2. scripts/strata_entries.py selects to_f16_kernel and to_bf16_kernel
  and the corresponding header functions. No replacement conversion
  algorithm or local edit to the engine. tests/strata_elementwise.cu
  checks the public API against original NVCC code. tests/ptx_invalid.cmake
  covers named selection, missing helpers, missing kernel, inlining,
  unsigned stores and rejecting a mismatched copy size.
- Updated README.md, docs/cuda.md and docs/strata.md with the supported
  forms and limits.

## Commands and evidence

Existing VS 2022 x64 Ninja caches, CUDA 13.5 and element246 from the
preceding elementwise work

~~~powershell
cmake --build build-win --target gpucc -j1
build-win/gpucc.exe --device-entry=to_f16_kernel --device-entry=to_bf16_kernel --device-helper=f16_from_f32 --device-helper=bf16_from_f32 -IC:/Dev/g246/engine/include C:/Dev/g246/engine/src/kernels/cuda/elementwise.cu -o build-win/bits.ptx
foreach ($sm in 86,120) { ptxas "-arch=sm_$sm" build-win/bits.ptx -o "build-win/bits-$sm.cubin" }
cmake --build build-win/element246 --target gpucc_elementwise_check CMakeFiles/strata_kernels.dir/gpucc-entries/elementwise.cu.obj CMakeFiles/strata_kernels.dir/gpucc-entries/elementwise.kernels.cu.obj -j1
ctest --test-dir build-win -V -R "strict_|ptx_|gpu_sequence"
$env:GPUCC_TEST_COMPILER=(Resolve-Path build-win/gpucc.exe).Path
uv run --offline --no-project --with pytest python -m pytest -q tests/test_strata_entries.py
~~~

HDR-1 build-win/bits-build.log recorded success with the existing
recursive emitter stack warning. PTX assembled for both SMs. The first
PowerShell invocation passed a literal variable name. Quoted the full
argument and checked both return codes. build-win/bits-ctest.log records
23/23 passing. Python bridge tests passed 6/6.

HDR-2 build-win/bits-check.log records successful engine objects and zero
differences on RTX 3080 and RTX 5060 Ti. Each format per device exercised
786,435 conversions plus 256 guard elements, covering all 65,536 upper
words with 12 selected lower words plus three tail inputs.

## Review and remaining risks

Manual milestone review because agent-self-review-evolution was unavailable.
Rejected substituting hardware half casts because the source controls NaN
payloads and rounding. No policy changes. Coverage is sampled across
binary32. General memcpy, overload resolution and arbitrary helper
signatures remain unsupported. The existing dual246 full build remains
active with its prior options at 72/247. Check final link and inference
separately. No whole-build speed or universal conformance claim.
