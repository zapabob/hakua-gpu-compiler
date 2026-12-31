# Parallel PTX batches

## Goal and design
Increase CUDA concurrency across C++ CUDA definitions without changing
emitted bytes. Baseline gpucc-before-ptx-pack.exe included the local
device selection changes. The canonical prompt was absent. Applied the
stricter MILSPEC and implementation gate and reviewed manually.

## Changes
src/gpu_ptx_emit.cuh assigns one warp per module to build the job table.
Each emitter reserves its packed range on completion. The next kernel
copies disjoint stripes and the host keeps source order. src/ptx.cu groups
seven device allocations into two by lifetime. At 32 jobs per SM the
eight-lane launch still supplies at least four blocks per SM on average.
Sparse batches retain separate warps to avoid parser divergence.
docs/cuda.md describes the policy. tests/ptx_invalid.cmake crosses the
32-module and 32-function boundaries with an incomplete final group.

## Commands and checks
Windows Release, CUDA 13.5. Logs in build-win.

* cmake --build build-win --target gpucc -j1 passed (ptx-lanes-build.log).
* ctest --test-dir build-win -R "ptx_invalid|gpu_sequence|strict_bits|ptx_emit|ptx_exec" -V -j1
  passed 10/10 (ptx-lanes-tests.log), including execution and strict
  reference comparisons on SM 86 and 120.
* Compiled wide_*.cu with --device-only --outdir on both devices.
  Get-FileHash matched all 35 PTX outputs across wide_before, wide_120,
  wide_batch and wide_ref. Counted 2239 entries.
* Timed 24 modules of 64 simple stores on device 1 with --profile
  --device-only --outdir and four --next repetitions after warm-up.
  In baseline, candidate, candidate, baseline order, median PTX backend
  times were 33.23, 32.555, 33.74 and 33.52 ms. Outputs matched.
  Measurements overlap. No reliable speedup established.

## Review and limits
Reviewed arena alignment, warp participation, slice bounds and job order.
The recursive emitter still triggers a ptxas stack warning. The test covers
homogeneous dense kernels. Profile divergent kernels and allocation latency
next. No full Strata build, Linux run or complete language validation here.
