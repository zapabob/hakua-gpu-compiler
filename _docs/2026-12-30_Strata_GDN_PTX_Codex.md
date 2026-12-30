# Strata GDN preprocessing on GPUCC

## Requirements and decision

GDN-1 moves two additional CUDA kernel bodies to the parallel PTX emitter.
GDN-2 checks execution bits against the same unmodified source compiled
by NVCC, both directly and through Strata's public API. The required
PC prompt remained absent. Applied the stricter engineering baseline and
start gate. Did not restart or reconfigure the running b246a build.
Used the existing dual246 integration build and g246 checkout.

## Implementation

- src/gpu_ptx_emit.cuh and src/ptx.cu. Added typed per-thread local
  arrays and brace initialisation, including omitted elements. Emit
  branches for scalar conditionals so a skipped pointer load or maths
  call never runs. Added explicit RN float intrinsics and a log1pf
  device-library binding. Strict mode still rejects approximate maths.
- scripts/StrataGPUCC.cmake and scripts/strata_entries.py. Optional
  GPUCC_STRATA_GDN extracts conv_silu and gate_softplus, verifies ABI
  and bridges early returns to the end of scoped inline PTX. Preserve
  source options for unselected code. Isolate the GDN maths symbols.
- tests/strata_gdn.cu, tests/ptx_kernels.cu, tests/ptx_driver.cpp and
  tests/ptx_invalid.cmake. Test direct and public API calls, tail guards,
  conditional loads through a null pointer on the skipped arm, nested
  conversions, partial initialisation, array bounds and diagnostics.
  Updated README.md, docs/cuda.md and docs/strata.md.

## Commands and evidence

- Initial --external-math --device-entry=conv_silu --device-entry=gate_softplus
  on native_gdn_preprocess.cu failed at token 356. The parser required a
  scalar initialiser at the four-tap history array. Rebuilt with
  cmake --build build-win -j1 and assembled the new device module via
  ptxas -c -arch=sm_86 build-win/gdn-check.ptx -o build-win/gdn-check.obj.
- cmake -S C:/Dev/g246/engine -B build-win/dual246 -DGPUCC_STRATA_GDN=ON
  followed by cmake --build build-win/dual246 --target gpucc_gdn_check -j1.
  build-win/gdn-api.log records zero differing bits on RTX 3080 and
  RTX 5060 Ti. For each device the direct case used 65,539 channels,
  comparing history 197,385 and raw, SiLU and softplus 65,795 each,
  including tail guards. The non-default stream public API case used its
  maximum 65,535 channels and finite inputs, comparing history 197,373
  and raw, SiLU and softplus 65,791 each, including guards.
- Built both strata_kernels GDN objects and gpucc_entries_86 and
  gpucc_entries_120 with -j1 (build-win/gdn-production.log). Ran the
  latter executables on devices 0 and 1. Hy4 and NCX comparisons passed.
- ctest --test-dir build-win -V -R "ptx_|strict_|gpu_sequence" passed
  23/23 in 91.53 seconds (build-win/gdn-ctest.log).

## Review, limitations and next checks

Self-review exposed a 65,535 channel ceiling and mandatory stream on the
public API. Retained the direct larger stress case and added an API test
rather than inferring host integration from direct launches. No upstream
source edits or new dependencies. The selected bodies use non-contracting
arithmetic and toolkit expf/log1pf calls. These results apply to the
matching NVCC flags, not the original fast-maths configuration. The new
option is off by default. Full Strata relinking with this option and
whole-model comparisons remain unverified. Next cover the other GDN
kernels, including shared-memory pointers passed through device helpers.
