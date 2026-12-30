# Split routing launchers on CUDA

## Scope and decision
Bring GPUCC output into the real split engine at Strata bcf47328d.
The standalone trace test bypasses fnx launchers. The split build creates
nine sources that include the same file with different FNX_KPART values.
Only partition zero owns route_count and route_trace. Keep Strata untouched,
including stream and error handling. Retain the standalone check for PTX isolation.

## Changes
scripts/StrataGPUCC.cmake registers the split group in the same GPUCC process
as other groups, checks the expected target input, and substitutes only part zero.
scripts/strata_entries.py binds the 64-bit capacity and preserves the early return.
tests/test_strata_entries.py checks ABI drift and launcher preservation.
tests/strata_split_trace.cu checks the actual launchers with CUDA graph capture,
NVCC originals, CPU counts, partial capacities, high counters and guards.
docs/strata.md documents opt-in use and rollback.

## Commands and evidence
Existing build-win/route246 with the unified hook, GPUCC build-win/gpucc.exe,
routing and standalone trace enabled, MSVC x64, CUDA 13.5. Repeat for 86 and 120.

```
cmake -S C:/Dev/g246/engine -B build-win/route246 -DSTRATA_BUILD_SPLIT=ON -DGPUCC_STRATA_SPLIT_TRACE=ON -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DSTRATA_SPLIT_ARCH=120
cmake --build build-win/route246 --target gpucc_split_trace_check gpucc_routing_check gpucc_trace_check src/split/CMakeFiles/strata-split-2.dir/__/__/gpucc-entries/split_trace.cu.obj src/split/CMakeFiles/strata-split-2.dir/__/__/gpucc-entries/split_trace.kernels.cu.obj -j1
$env:GPUCC_TEST_COMPILER=(Resolve-Path build-win/gpucc.exe).Path
uv run --no-project --with pytest python -m pytest tests/test_strata_entries.py -q
```

The build.ninja link rule contains parts 1 through 8 and both generated objects.
From build-win/route246 link the same test driver directly to production objects
and run on the matching GPU using CUDA_VISIBLE_DEVICES.

```
link.exe /nologo CMakeFiles/gpucc_split_trace_verify.dir/C_/Dev/gpucc/tests/strata_split_trace.cu.obj src/split/CMakeFiles/strata-split-2.dir/__/__/gpucc-entries/split_trace.cu.obj src/split/CMakeFiles/strata-split-2.dir/__/__/gpucc-entries/split_trace.kernels.cu.obj /out:trace-prod120.exe /OPT:REF /OPT:ICF cudadevrt.lib cudart.lib /LIBPATH:"%CUDA_PATH%/lib/x64"
```

build-win/split-prod86.log and split-prod120.log each show 15 cases passed.
split120-build.log records both device runs, 10 routing cases per GPU and
zero standalone trace errors. split-repeat.log has 12 runs on both GPUs.
split-python.log records 7/7 passed. CUDA generated stubs emitted C4211 warnings.

## Review and risks
Initial missing generated include path fixed on the verifier target.
A second failure (split-diag.log) showed mismatched histograms at n=65539
and start=32769 on SM 86. The input copy was on the default stream and
kernels on a non-blocking stream. Ordered the copy on that stream and
compared both paths to the CPU instead of accepting one GPU run as truth.
No device-wide barrier. split-ordered.log and repeated runs passed.
Canonical prompt and self-review skill absent. Applied stricter baseline and
manual review at test failure and milestone completion, no policy edits.
Full executable linkage, model inference and speedup remain unverified.
Next measure the remaining partition builds and verify end-to-end execution
on a supported same-architecture configuration.
