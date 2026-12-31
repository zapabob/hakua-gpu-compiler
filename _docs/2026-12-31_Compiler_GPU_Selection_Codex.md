# Compiler GPU selection under memory pressure

## Requirement and decision
Investigate the slow SM 86 compile recorded during concurrent Strata use.
Both GPUs were idle on resumption. Preserve explicit device ordering and
the recursive parser stack limit. Avoid probing extra contexts by default.

## Changes
src/main.cu and src/device_choice.hpp share the stack setting and estimate
remaining memory per compatible device when GPUCC_DEVICE_POLICY=headroom.
Bind the selected device on the compile and registration threads. Reuse
the choice across resident jobs. tests/gpu_sequence.cmake compares single
and resident outputs and checks visibility precedence. docs/benchmarks.md
describes use and probe costs.

## Evidence
Windows x64, VS 2022, CUDA 13.5, baseline f60560a.

* cmake --build build-win --target gpucc -j1 passed (device-build.log).
* ctest --test-dir build-win -R "^(gpu_sequence|strict_bits_86|strict_bits_120)$" -V -j1
  passed 5/5 including fixtures (build-win/device-tests.log).
  Both GPUs had zero mismatches for 458752 float, 589824 double and 10 literal cases each.
* CUDA_VISIBLE_DEVICES=0 with ctest --test-dir build-win -R "^gpu_sequence$" -V
  passed (build-win/device-visible.log).
* The docs/benchmarks.md example selected GPU 1 (5060 Ti). The resulting
  SHA-256 A4BFB5722725145DD7BB33760D299BFC099E287A9EE70DD5767490613F43B58E
  matched the v0.2.2 fixture. With --batch-size 1 -c -Itests on range1.cpp
  and range2.cpp from build-win/range_batch both waves matched seq2.obj.

## Review and follow-up
Manual review covered thread-local selection, ties, failed probes and opt-in
scope. Canonical prompt missing, stricter MILSPEC and SOP baseline retained.
No driver changes or stack reduction. No Linux, full suite, or simultaneous
Strata load test this round. A probe can consume extra VRAM and startup time.
Measure peak VRAM and full process time during the next shared workload
before considering a default change. No speedup claim.
