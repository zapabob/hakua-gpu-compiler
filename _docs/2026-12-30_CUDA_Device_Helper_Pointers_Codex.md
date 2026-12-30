# CUDA device helper pointers and full GDN preprocessing

## Scope and implementation

GDN-3 covers the remaining beta_sigmoid, l2_norm and out_norm kernels in
the unmodified g246 native_gdn_preprocess.cu. DEV-PTR covers passing
named scalar arrays to earlier device helpers and returning through
nested calls. The canonical PC prompt was still absent. Continued under
the stricter local standard. No changes to active external Strata builds.

- src/gpu_ptx_emit.cuh converts local, global and shared addresses to
  generic PTX addresses at the helper boundary. Forwarded addresses
  remain generic. Calls check element type and const qualification.
  Ordinary PTX calls support divergent execution. Force-inlined calls
  copy their parameters into fresh registers, isolate name lookup and
  branch to a private return continuation. Depth is limited to eight.
- src/main.cu and src/ptx.cu allow the toolkit math bridge for complete
  device modules, including rsqrtf. Strict mode remains incompatible.
- scripts/strata_entries.py compiles the complete GDN device module.
  The test oracle retains the original constants, helpers and kernels.
  The generated host file no longer needs the inlined device functions.
- tests/ptx_kernels.cu, tests/ptx_driver.cpp and tests/ptx_invalid.cmake
  cover forwarded pointer reads, writes, early returns, isolation and
  rejected scalar, type and const mismatches. tests/strata_gdn.cu checks
  all five kernels with a non-default stream. README.md, docs/cuda.md
  and docs/strata.md describe activation and limits.

## Verification

- cmake --build build-win -j1
- build-win/gpucc.exe --device-only --external-math -IC:/Dev/g246/engine/include
  C:/Dev/g246/engine/src/kernels/cuda/native_gdn_preprocess.cu -o build-win/gdn-all.ptx
- ptxas -c -arch=sm_86 build-win/gdn-all.ptx -o build-win/gdn-all.obj
- ctest --test-dir build-win -V -R "strict_|ptx_|gpu_sequence"
  passed 23/23 (build-win/ptr-ctest.log). The pointer test matched all
  64 elements via raw PTX and generated launch code on both GPUs.
- cmake --build build-win/dual246 --target gpucc_gdn_check
  gpucc_strata_bitexact_check gpucc_entries_86 gpucc_entries_120
  CMakeFiles/strata_kernels.dir/gpucc-entries/gdn.cu.obj
  CMakeFiles/strata_kernels.dir/gpucc-entries/gdn.kernels.cu.obj -j1
  passed (build-win/gdn5-final.log). RTX 3080 and RTX 5060 Ti each
  matched the non-contracting NVCC reference directly and through the
  public API. Per path both normalisations matched 32,896 values each.
  The beta gate matched 65,795 direct and 65,791 API values including
  tail guards. History, raw output, SiLU, softplus, S2 and RMSNorm had
  zero mismatches. Running gpucc_entries_86 and gpucc_entries_120 on
  their respective cards also passed Hy4 and NCX comparisons.

## Self-review and residual limits

NVCC initially warned about unused device functions left in the generated
host file. Removed the three known definitions after preserving the test
oracle and repeated the production object build and comparisons. No
warning settings changed. Named pointer arguments do not yet include
arbitrary pointer expressions. Barrier convergence is the caller's
responsibility. Toolkit maths, assembly and host launch support still
use NVIDIA tooling. No full engine link with these five kernels or
model-level equivalence is claimed. Next extend device selection to
other Strata modules with dependencies and verify their host interfaces.
