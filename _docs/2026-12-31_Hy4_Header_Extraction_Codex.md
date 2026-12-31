# Hy4 header extraction and device execution

## Request and constraints
Expand GPU-native compilation of real Strata CUDA sources. The canonical
PC prompt was absent. Applied the stricter start gate and manual review.
Keep the v0.2.3 package and external checkouts unchanged.

## Recovery and environment
The first 18-test run was interrupted. Its checkpoint ended at test 10.
No ctest process remained. Windows reported a bugcheck 0x1a and boot at
19:56:23 JST, then CodeIntegrity 3004 at 19:56:39. The RTX 3080 showed
problem 52. The 5060 Ti showed 0. Get-AuthenticodeSignature reported Valid
on nvlddmkm.sys and NV_DISP.CAT. An elevated pnputil /restart-device on
only the verified 3080 instance returned 0. Both devices then reported
problem 0 and were visible to nvidia-smi. No Windows restart, signature
policy changes or shared driver installation performed by this recovery.
The underlying cause of the crash and repeated problem 52 is unknown.

## Implementation
src/gpu_ptx_emit.cuh accepts scalar uint16_t helper parameters through the
existing narrowing conversion and 32-bit register ABI. Integer int8_t
casts use bfe.s32 to sign-extend the low byte. Reject floating operands.
src/main.cu enables named .hip.h and .cuh extraction. The optional CMake
target in CMakeLists.txt passes the original Hy4 header directly to gpucc.
tests/ptx_extract.cpp checks four real kernels. tests/ptx_extract.cu
checks truncation and promotion without Strata. tests/ptx_invalid.cmake
checks error handling and equal PTX across three input extensions.
Updated docs/cuda.md and docs/strata.md.

## Verification
From the VS x64 environment, with both GPUs visible:

```bat
cmake -S . -B build-win/ce-test -DGPUCC_HY4_RUN=C:/Dev/g246/engine/src/hy4flash/run
cmake --build build-win/ce-test --target hy4_embed_check -j1
ctest --test-dir build-win/ce-test -R "^ptx_|gpu_sequence" -j1 --output-on-failure
ctest --test-dir build-win/ce-test -R "^ptx_invalid$" --output-on-failure
```

Evidence under build-win/hy-embed:

* after-recovery.log passed 18/18 before adding direct header support.
* direct-tests.log passed 17/18. The old .cu-only diagnostic expectation
  failed. Updated that assertion for the new supported input set and
  retained the exit-code and output preservation checks. header-tests.log
  passed the remaining test. All three extension fixtures emitted SHA-256
  1A348D5962C46E5417B12BFFA77DD52538EE1BCFDFCFDCED4AF497090BFAB470.
* batch-check.log passed on SM 86 and SM 120. Per GPU, 49216 embedding
  checks each at 64 and 257 threads, 4768 packed words, two sets of 323
  half words and 259 sums matched, including guards where applicable.
  git diff --check passed.

## Limits and follow-up
The integrated nf246 job ended with result 1 at 235/249. Five NVCC
objects failed. The separate r246f and r246q builds were both compiling
Hy4 inputs matching the nf246 SHA-256 at inspection. Avoided starting a
third concurrent host compilation. These direct GPUCC checks do not
replace the current Hy4 host object or prove a full engine link.
Next, check the other compilation results and isolate remaining failures.
