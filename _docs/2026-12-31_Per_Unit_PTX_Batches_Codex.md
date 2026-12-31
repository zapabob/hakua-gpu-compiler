# CUDA compilation with independent selections

## Requirement and decision
Reduce sequential work in Strata compilation while retaining the PTX produced
for each source. The previous grouping key included entry and helper names.
Use one GPU wave for compatible settings and keep the feature opt-in because
the v0.2.3 executable does not recognise the new separator.
The PC prompt CLAUDE-FABLE-5.md remains absent. Applied MILSPEC and the
implementation start gate, C/C++, Python and security guidance.

## Changes
src/main.cu validates --next-unit and orders selection records by the input
indices of each wave. src/ptx_api.hpp, src/ptx.cu and src/gpu_ptx_emit.cuh
pass those records through the existing device allocation, select names
per block and preserve the common math flags. Unused lanes participate in
the signature barrier. scripts/strata_entries.py and scripts/StrataGPUCC.cmake
expose --batch-units and GPUCC_STRATA_BATCH_UNITS. See docs/cuda.md and
docs/strata.md for usage. tests/ptx_invalid.cmake covers malformed separators
and wave boundaries. tests/test_strata_entries.py checks grouping and PTX
isolation including overlapping kernel names and different selection counts.

## Commands and evidence
- cmake --build build-win/unit-wave --target gpucc ptx_driver -j1 passed.
- GPUCC_TEST_COMPILER pointing at unit-wave/gpucc.exe, RTX 3080 visible,
  uv run --offline --no-project --with pytest python -m pytest tests/test_strata_entries.py -q
  passed 11/11.
- compile_entries(batch_units=True) and render on the eight Strata groups
  from g246 compared with build-win/hy-int/gpucc-entries. All 40 outputs
  matched byte for byte, including the eight PTX files. Temporary output
  in build-win/unit-wave/tmp4y36oz12.
- RTX 3080, sm_86, --external-math --profile, one process, repeated ABBA
  four times with --next. A sums Wall_Total for native_gdn_preprocess.cu
  and native_gr_postops.cu together plus elementwise.cu separately.
  B combines all three with --next-unit. The initial sample per mode was
  discarded. A in ms 337.49, 336.41, 336.16, 337.50, 337.39, 335.58, 336.90.
  B in ms 206.97, 209.09, 209.97, 205.85, 207.21, 206.03, 206.50.
  Warm medians 336.90 and 206.97 ms, a 38.6% reduction. Three PTX pairs
  compared equal. A separate Strata build was running throughout.
- cmake --build build-win/unit-wave --target fp_reference coff_test hy4_embed_check -j1
  matched 49216/49216 on each device in build-win/unit-targets.log.

- Configured build-win/unit-strata from g246/engine with the unified
  settings in docs/strata.md, GPUCC_STRATA_BATCH_UNITS=ON and the eight
  entry groups. With GPUCC_TRACE=1, cmake --build build-win/unit-strata
  --target gpucc_entries_86_check gpucc_entries_120_check -j1 reported
  per-unit selections=3 and both runtime checks passed. Get-FileHash
  comparisons for 40 files matched hy-int. See unit-strata-config2.log
  and unit-strata-tests.log under build-win.
- cmake --build build-win/unit-strata --target gpucc_strata_check
  gpucc_strata_bitexact_check -j1 passed. In build-win/unit-bitexact.log
  each GPU reported 0 differences in 657920 S2 dequant, 257 S2 GEMV and
  3855 + 15360 + 30765 RMSNorm values compared with NVCC.

- Repeated the same sm_86 compilation on RTX 5060 Ti in tmpp9_q2oku.
  All 40 files matched. Warm A times 241.67, 239.70, 289.58, 272.62,
  247.31, 248.14, 249.37 ms. Warm B times 142.65, 142.80, 142.52,
  143.40, 146.94, 144.02, 152.97 ms. Median 248.14 to 143.40 ms
  (42.2% reduction).
- ctest --test-dir build-win/unit-wave -j1 --output-on-failure passed
  31/31 in 410.25 seconds, including strict math, C++, mixed waves and
  Win64 ABI (build-win/unit-tests.log). git diff --check passed.
- At 20:57 JST the independent hy-int build using ce-test was running
  at 51/204 with no logged failures. This is not a full link result.

## Review and limitations
The first isolated configuration omitted STRATA_ENABLE_CUDA and stopped
before generating build files (build-win/unit-strata-config.log). Used
the documented CUDA flags in the second configuration. No edits to Strata
or to PC-wide instructions. Do not infer end-to-end speedup, equivalence
to arbitrary NVCC output or a complete C++ frontend from these results.
Next evaluate a clean full build with the option enabled.
