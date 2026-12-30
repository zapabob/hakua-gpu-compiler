# Warp-parallel VFS directive indexing

## Scope and decision

GPUCC 5e39cdd assigned each 256-byte VFS chunk to a single thread.
The first GR trace spent 140.57 ms in Pass 0 of 155.07 ms of preprocessing.
Improve the common C, C++ and CUDA path while retaining exact objects and PTX.
The canonical CLAUDE-FABLE-5.md was absent. Applied the stricter home AGENTS,
milspec-codex-standard, common, implementation start, skill selection,
security, application, Python, C and C++ SOPs and the Windows design.

## Implementation

- VFS-1. In src/gpu_preprocess.cuh, four warps per block each process
  a 256-byte chunk. Each lane handles eight bytes. Ordered reduction
  composes nine-state lexical transitions. A warp vote skips words
  without directive candidates at chunk granularity. The inclusive
  scan reconstructs the state for candidate words. Count and emit
  share the line-start predicate. Empty lanes preserve the identity.
- VFS-2. tests/gpu_sequence.cmake walks 256 alignments with actual
  directives, quoted hashes and commented definitions. Link and run
  the sum of all selected macros. Expected exit code 42.
- PERF-1. scripts/bench_frontend.py compares independent binaries on
  mixed jobs, checks non-empty byte-identical files, and prints stage
  timings and process wall time. See docs/architecture.md and docs/benchmarks.md.

## Verification

VS 2022, CUDA 13.5, Ninja, Release. Baseline copied before the rebuild.

~~~powershell
cmake --build build-win --target gpucc -j1
ctest --test-dir build-win -V
ctest --test-dir build-win -V -I 25,27
$env:CUDA_VISIBLE_DEVICES='1'
uv run --no-project python -IB scripts/bench_frontend.py build-win/gpucc-before-vfswarp.exe build-win/gpucc.exe --engine C:/Dev/g246/engine --directives build-win/seq_directives.c
~~~

VFS-1 isolated checks used build-win/warpcompare.cu and warp-real.cu
with the two kernels from 5e39cdd and this tree, native code for both
SMs, 100 launches per configuration and CUDA events. Compared transitions,
newline counts, starting states and directive counts on synthetic bytes
and repeated Hy4 source at 2049, 32769, 1048579 and 8388615 bytes.
All chunks matched. For 32769 Hy4 bytes the two kernels took 199.895
and 66.406 microseconds on RTX 3080 and 119.005 and 66.172 on 5060 Ti
(baseline then candidate). At 8388615 bytes the 5060 Ti took 2768.996
and 2835.432 microseconds. See build-win/warpcompare-both.log and
build-win/warp-real-both.log. These timings exclude the rest of the compiler.

PERF-1 initial mixed workloads matched 20 outputs per GPU. Under concurrent
build load, RTX 3080 whole process time fluctuated from 10.658 s baseline
to 25.134 s candidate despite shorter DFA time. After interruption the
5060 Ti rerun with both binary orders and 4 measured rounds per process
matched 40 outputs. Baseline DFA stage medians were 62.46 and 62.19 ms,
candidate 42.71 and 42.41 ms. Warm round times were 681.48 and 700.95 ms
baseline, 711.59 and 640.34 ms candidate. No overall speed guarantee.

RTX 3080 in the same two orders returned 79.92 and 80.20 ms baseline,
51.62 and 51.66 ms candidate. Warm rounds took 993.80 and 996.48 ms
baseline, 987.93 and 976.83 ms candidate. Whole process took 5.798
and 6.152 s baseline, 5.829 and 5.870 s candidate. Another 40 outputs
matched, for 80 across the two reruns. The Strata build was active
during the 3080 measurement and regression tests during the 5060 Ti run.

VFS-2 and regression evidence in build-win/warp-ctest.log records the
first 24 passes, including gpu_sequence. CTest stopped during test 25.
After checking that the process had exited, ran only 25 through 27.
build-win/warp-resume.log confirms all three passed, including 39/39
C99 cases and Strata Zstd streaming. The SQLite sum matched 50005000.
Generated code still ran slower than MSVC in these fixtures (Zstd
39.858 vs 9.905 ms, SQLite 1232.350 vs 260.200 ms).

Full Strata build started separately with the verified helper in the
existing dual246 cache, targeting g246 revision 3c8f09b44. Logs are
build-win/dual246-full.log and build-win/dual246-full.err. Both SM
PTX batches and the shared entry job ran. Link and inference pending.

~~~powershell
cmake -S C:/Dev/g246/engine -B build-win/dual246 -DGPUIR_RUN=D:/GPUIR-temp/strata-1798619098673719900
cmake --build build-win/dual246 --target strata -j2 -- -k 0
~~~

## Self-review and limits

The first build caught a missing line offset. Return it through the shared
predicate rather than recomputing it. The first isolated test targeted
sm_86 alone and PTX JIT failed on the other card. Rebuilt the test with
native code for both devices. A comparison script used a wrong reference
folder, corrected before verifying existing files. Manual review used
the build logs because agent-self-review-evolution was absent. No global
policies changed. Larger inputs and host contention remain performance
risks. The next checks are a full engine link, inference and idle-machine
measurements. No general IEEE or language conformance claim.
