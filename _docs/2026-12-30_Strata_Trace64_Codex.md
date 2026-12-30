# GPUCC device atomics and Strata split traces

## Request and scope
Compile real Strata CUDA kernels on the GPU while preserving strict floating-point tests.
Child verification in build-win/child021/summary.log used v0.2.1 for 10 Zstd objects
and the 2112-byte reader comparison. The changes below build on c9518ac.

## Decisions and files
The original split source at g246 bcf47328d failed at token 73823 with expected an identifier.
src/gpu_ptx_emit.cuh now parses unsigned long long and wide literals, keeps 64-bit
loads and stores through shared and global pointers, and emits generic atomics in
device helpers. The ordered helper graph allows a bounded traversal when a local
array is supplied. Rejecting a potentially local atomic takes priority over accepting
a safe unrelated local argument. Strict generic float atomic addition remains rejected.
tests/ptx_kernels.cu, tests/ptx_driver.cpp and tests/ptx_invalid.cmake exercise
carry, pre-update results, forwarding, signed extrema and invalid calls.
scripts/StrataGPUCC.cmake and tests/ptx_extract.cpp add a separate optional test.
docs/cuda.md and docs/strata.md describe limits and usage.

## Commands and evidence
Run with MSVC x64, CUDA 13.5 and existing Ninja builds from C:/Dev/gpucc.

```
cmake --build build-win --target gpucc -j1
cmake --build build-win --target ptx_driver -j1
ctest --test-dir build-win -V -R "strict_|ptx_|gpu_sequence"
cmake -S C:/Dev/g246/engine -B build-win/route246 -DGPUCC_STRATA_TRACE=ON
cmake --build build-win/route246 --target gpucc_trace_check gpucc_routing_check -j1
```

build-win/wide-tests.log recorded 27/27 passing in 76.67 s. SM 86 and SM 120
each reported zero mismatches for 458752 FP32 and 589824 FP64 results in both
strict variants. Compiling the mixed general fixture manually with strict mode
correctly rejected its existing global float atomicAdd. Strict trace extraction passed.
build-win/trace-test.log recorded 67/67 histogram bins, zero errors at starts
0, 65522 and 4294967299 for 65539 inputs, and 10 passing routing cases per GPU.

## Review and residual risks
Canonical prompt and self-review skill unavailable. Applied the stricter MILSPEC
and start gate baseline and manually reviewed scope, git diff and test evidence
at milestone completion. No policy changes. Comparing raw atomic output order would
reject valid schedules. Frequency and guard checks avoid that error.
No full Strata inference, production split substitution or speedup claim.
Next verify a production split bridge against the native launch and stream contract.
