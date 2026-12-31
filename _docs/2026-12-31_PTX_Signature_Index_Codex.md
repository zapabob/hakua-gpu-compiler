# Parallel CUDA signature indexing

## Requirement and evidence
Reduce PTX generation latency while preserving output and diagnostics.
Nsight Systems 2026.5.2 identified serial indexing as the largest GPU
cost on 24 translation units of 64 simple kernels each. The comparison
executable build-win/gpucc-pre-timing.exe includes the preceding local
device selection and PTX packing work. The canonical prompt remained
absent. Applied the stricter MILSPEC and SOP baseline with manual review.

## Implementation
src/gpu_ptx_emit.cuh assigns top-level brace ends to a bounded shared array.
Each candidate derives its source rank and predecessor independently of
atomic arrival order. Only accept full coverage and valid signatures with
unique names. Clear speculative functions on fallback. Avoid scanning large
host headers by bounding the fast path to 32 through 32768 tokens.
src/ptx.cu reports accepted counts with GPUCC_TRACE. docs/cuda.md and
tests/ptx_invalid.cmake cover the fast path and ordered fallback.

## Verification
Windows Release, CUDA 13.5. Commands run from the repository or build-win.

* cmake --build build-win --target gpucc -j1 passed. The existing recursive
  stack warning remains in ptx-index-build.log.
* ctest --test-dir build-win -R "ptx_|gpu_sequence|strict_" -V -j1
  passed 27/27 in ptx-index-tests.log with both cards visible. Includes
  duplicate names, duplicate parameters, constexpr fallback, generated
  host launchers and strict arithmetic.
* GPUCC_TRACE=1 with --device-only --outdir on wide_*.cu accepted 2239/2239
  signatures on each card. Get-FileHash matched all 35 PTX modules from
  wide_before with both indexwide and index86.
* On the RTX 3080 (corrected from the Nsight device trace), nsys profile --trace=cuda --sample=none --cpuctxsw=none
  followed by nsys stats --report cuda_gpu_kern_sum measured index_functions
  averaging 26.885 ms before and 1.103 ms after across three invocations
  (tracepack.sqlite and traceindex.sqlite). emit_functions averaged about
  0.74 ms in both cases.
* For each dense_i.cu (i from 0 through 23), generate 64 kernels of the
  form `__global__ void k0_0(int* p){p[threadIdx.x]=0;}` with module and
  kernel indices in each name and the kernel index as the stored value.
  Run --profile --device-only --outdir on the batch five times via --next.
  Discard the first sample. Baseline, candidate, candidate, baseline PTX
  backend medians were 34.50, 6.80, 6.78 and 32.35 ms. All final PTX files
  matched. These timings exclude preprocessing and disk output.

## Limits and follow-up
Reviewed barriers, per-lane errors, ordering, bounded scratch and rollback.
No conclusion on full Strata speed, Linux or complete language support.
Profile header-heavy inputs and the VFS preprocessor next.
