# Shared GPU preprocessor performance

## Requirement and baseline

Speed up C, C++ and CUDA on the GPU while preserving object and PTX
bytes. Baseline 8be8295, Windows x64, CUDA 13.5. The canonical prompt
was absent. Applied home AGENTS, milspec-codex-standard, common standard,
start gate, skill selection, security, application and C/C++ SOPs.
An initial benchmark coincided with a full RTX 3080 running Strata.
Stopped only that benchmark, discarded its timings, and ran the SM 86
comparison after the device was free.

## Implementation

PP-1 in src/gpu_preprocess.cuh uses a 128-thread block scan to index
predefined macro lines. Each lane parses independent definitions into
the shared pool. Slot order governs installation even when allocation
order changes. Invalid IDs are skipped. src/common.cuh and src/host_vfs.hpp
share the 2048-line bound. Reject excess definitions before upload to
avoid silently dropping definitions or indexing beyond the pool.

PP-2 retains scan and directive buffers across jobs and releases them
with the frontend. This increases retained memory for large VFS inputs.
docs/architecture.md describes the lifecycle. tests/gpu_sequence.cmake
checks 384 definitions, a function macro, order, changed values and
preservation of output on excessive input.

## Commands and results

```powershell
cmake --build build-win --target gpucc -j1
ctest --test-dir build-win -V
```

Compare the unpacked v0.2.0 bin/gpucc.exe with build-win/gpucc.exe.
Set CUDA_VISIBLE_DEVICES to each card in turn. Repeat the following
three jobs ten times in one process, with --next between all jobs.

```text
--profile -c tests/win64_min.c -o min.obj
--profile -c tests/cpp_ranges.cpp -o ranges.obj
--profile --device-only tests/ptx_kernels.cu -o kernels.ptx
```

Median PP and Wall_Total in ms over the final nine repetitions.
Local logs in build-win/{base,par}{86,120}common.log. SHA-256 comparisons
of all six before/after output pairs matched. GPU labels identify the
device running the compiler. The default emitted PTX target was SM 86.

| Compiler GPU | Input | PP before | PP after | Wall before | Wall after |
| --- | --- | ---: | ---: | ---: | ---: |
| 3080 | C | 32.68 | 21.72 | 47.39 | 36.89 |
| 3080 | C++ | 55.27 | 44.07 | 616.04 | 600.05 |
| 3080 | CUDA | 54.54 | 43.29 | 102.99 | 91.12 |
| 5060 Ti | C | 27.34 | 22.26 | 44.91 | 40.11 |
| 5060 Ti | C++ | 42.30 | 36.78 | 362.28 | 358.02 |
| 5060 Ti | CUDA | 44.52 | 40.36 | 77.50 | 73.19 |

## Review and remaining work

build-win/pp-par-build.log records a successful build with existing ptxas
stack sizing warnings. build-win/pp-all.log records 31/31 passes before
the separate C++ lookup change. C99 torture passed 39/39. Zstd matched
128/128 cases and Strata streaming checks passed. SQLite returned
50005000 on both builds. The SQLite workload took 2399 ms on GPUCC
output versus 551 ms on MSVC output. This is execution time, separate
from the compile timings above. Manual review used because the local
self-review skill was absent. No global changes. The samples do not
establish full-build performance. Next investigate C++ lowering and
the run-time performance gap in generated x86 code.
