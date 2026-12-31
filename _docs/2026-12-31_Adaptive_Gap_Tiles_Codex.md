# Adaptive preprocessing tiles

## Requirement and decision
Reduce serial scanning on Strata sources. Nsight traces splitpre and
splitstage showed no benefit from shared-memory staging alone, so that
prototype was removed. src/gpu_preprocess.cuh now uses the existing tile
path above 1024 bytes for sparse grids with at least 32 KiB of VFS data.
Both count and emission use the same limit. Other grids retain 4096 bytes.
tests/gpu_sequence.cmake compares PTX around both thresholds with a plain
reference. The canonical prompt was absent. Applied stricter SOP baseline.

## Commands and verification
Windows Release. cmake --build build-win --target gpucc -j1 succeeded.
After the interrupted run, verified the previous process had ended.
ctest --test-dir build-win -R "^(gpu_sequence|win64_abi|cpp_subset)$" -V -j1
passed 3/3 on the 5060 Ti (build-win/tile-resume.log).

uv run --no-project python -IB scripts/bench_frontend.py build-win/gpucc.exe
build-win/gpucc-pre-split.exe --engine C:/Dev/g246/engine --split-trace
--directives build-win/seq_directives.c

Strata b2d057998. Selected GPUs by UUID. Each run matched 25 outputs.
5060 Ti warm round medians in ms, baseline then candidate, were 531.01
and 515.48 (tile120.log), then 532.05 and 514.09 in reverse order
(tile120-reverse.log). Whole process times varied with order. On the
recovered 3080 the candidate ran first, 741.38 vs 757.66 ms baseline
(tile86-recovered.log). The ABI suite overlapped the latter run.

## Review and residual scope
Confirmed both GPUs reported problem code 0 afterwards. Corrected the GPU
label in the prior signature log using Nsight traceindex.sqlite. Bare CUDA
ordinals are not sufficient for identification. Full Strata speed and
long-term driver stability remain unverified. Next test larger header sets
and measure tile workspace growth on high directive counts.
