# Avoid unrelated GPU header work on Windows

## Requirement and decision
Reduce preprocessing cost when successive inputs differ and the previous
upload cannot be reused. The former loader scanned project directories and
staged unrelated headers before visiting direct includes. The mandatory
PC prompt remains absent. Applied the MILSPEC implementation gate, C/C++,
Python and security guidance. No edits to the Strata checkout.

## Implementation
src/host_vfs.hpp classifies include operands during the host scan. Traverse
the existing include graph from sources and forced includes before GPU
upload. Unknown directives, macro operands, include_next and unpaired
feature probes require directory preloading. A nested uncertainty discards
the tentative graph and rebuilds it with the original search order before
upload. src/main.cu limits the optimisation to Windows without multi-PCH.
GPUCC_PRELOAD_ALL forces the previous path. README.md documents both
paths. Linux retains directory preloading.

## Review
Initial tests used the original path even for issue numbers in comments.
Tracing the first ambiguous file showed additional cases in geometry.hpp
and stdint.h. Matched literal feature probes against the actual include
list. Token pasting inside macros is independent of directive detection.
The scanner still rejects a computed include operand. Do not remove this
fallback for a speed comparison. No PC-wide standards changed.

## Verification
- Saved gpucc-pre-closure.exe and ran cmake --build build-win/unit-wave
  --target gpucc -j1. Final build passed in build-win/closure-build4.log.
- Set GPUCC_TEST_COMPILER to the new executable and ran uv run --offline
  --no-project --with pytest python -m pytest tests/test_strata_entries.py
  tests/test_sequence_vfs.py -q. 18 passed. New cases check a nested
  macro include, a same-file literal probe with an unused sibling and byte
  equality against forced preloading.
- With GPUCC_TRACE=1, cmake --build build-win/unit-strata --target
  gpucc_entries_86_check gpucc_entries_120_check gpucc_strata_check
  gpucc_strata_bitexact_check -j1 passed. Both devices passed the inline
  tests. S2 and RMSNorm had no mismatches. See build-win/closure-strata.log.
  The four batches changed from 68, 90, 96, 74 files to 37, 65, 96, 30.
  Hy4 retained preloading because of stb_image.h. All 40 files matched
  build-win/hy-int/gpucc-entries by Get-FileHash. Both hy4_embed_check
  runs matched 49216/49216 in build-win/closure-targets.log.
- RTX 3080, eight --next jobs per executable, with a distinct unused
  -DSEQUENCE_INDEX per input. Warm Wall_Total medians of seven runs in
  ms. C int f(int x){return x+17;} 36.33 to 22.22. tests/cpp_ranges.cpp
  312.32 to 303.94. native_gdn_preprocess.cu with --external-math and
  --device-only 166.85 to 121.94. All output bytes agreed within each
  case. See build-win/unit-wave/tmpwmb3b6s3.
- RTX 5060 Ti with the same varied defines (tmp5ooa2lsi) C 41.90 to
  30.69 ms, C++ 199.70 to 211.90 ms, CUDA 141.20 to 106.88 ms.
  C++ repeat in new, old, old, new order (tmpxmdp62n6) gave 195.93,
  204.00, 248.53 and 200.37 ms. Outputs matched. There was no consistent
  C++ timing effect on this card under concurrent builds.
- ctest --test-dir build-win/unit-wave -j1 --output-on-failure passed
  31/31 in 298.59 seconds (build-win/closure-tests.log). git diff --check
  passed. The independent hy-int build was at 131/204 at 21:31 JST.
- Eight Strata groups, Python perf_counter around compile_entries with
  batch_units=True, ABBA three times, including process startup. RTX 3080
  medians 2237.58 to 2109.31 ms including a 32389.78 ms outlier in the
  new path. Repeat 2575.685 to 2521.76 ms, maximum 5276.20 ms. Both
  comparisons matched 96/96 PTX outputs each (tmphay_42tt and tmpdogfq49t
  in build-win/unit-wave). Other builds were running. No causal attribution
  for the outlier or stable full build speedup established.

## Residual risks
Late fallback may reread the graph. The original preloader has its existing
directory scan limits. Test additional macro-heavy workloads, Linux and
large multi-PCH builds separately. The older hy-int build is independent
of these checks.
