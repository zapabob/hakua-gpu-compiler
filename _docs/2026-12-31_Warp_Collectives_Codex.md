# CUDA warp votes and group ranks

## Requirement and design
Strata verify_kernels.cu uses warp matches, votes, first set bit and
population counts to assign group ranks. Implement these on the GPU
without host emulation. The canonical prompt remained unavailable.
Applied the stricter MILSPEC and SOP baseline and manual review.

## Implementation
src/gpu_ptx_emit.cuh emits activemask, ballot, any, all and match.any.
It lowers 32/64-bit population count, leading zero count, bit reversal
and first set bit. The latter explicitly handles zero. docs/cuda.md
records the supported argument types. tests/ptx_kernels.cu and
tests/ptx_driver.cpp check active masks, nonzero predicates, group
leaders, ranks, high bits and untouched output. tests/ptx_invalid.cmake
checks malformed calls, argument types and output preservation.

## Verification
Windows Release with CUDA 13.5. Both boards visible by UUID.

* cmake --build build-win --target gpucc ptx_driver -j1 passed.
* ctest --test-dir build-win -R "ptx_|gpu_sequence|strict_" -V -j1
  passed 27/27 (build-win/rank-tests.log). Direct PTX and generated
  host headers matched three 256-element arrays on each GPU.
* Copied warp_votes and warp_rank with C linkage into the local
  build-win/vote-reference.cu and reused the corresponding driver checks.
  NVCC PTX loading on SM 86 returned unsupported toolchain. Used
  nvcc -cubin -arch=sm_86 and -arch=sm_120 separately and loaded each
  native image via vote-reference.exe. All six arrays matched the same
  expected results. This is output parity on the fixtures only.
* git diff --check passed. Both boards reported problem code 0.

## Limits and review
Reviewed operand widths, masks, 1-based first-set-bit positions and
zero cases. PTXAS still warns about the recursive compiler stack.
No full Strata routing build or arbitrary CUDA support established.
Test more divergent call sites and floating-point match inputs next.
