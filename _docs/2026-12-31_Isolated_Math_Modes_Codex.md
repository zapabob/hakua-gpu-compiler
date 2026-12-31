# Independent CUDA math settings in one parallel wave

## Requirement and approach
Increase parallelism for real CUDA translation units while preserving strict
IEEE-sensitive code. The three-source wave still ran verify_kernels.cu
separately. The Hy4 host and header jobs also used different math settings.
The canonical PC prompt was still absent. Continued under the stricter
MILSPECLLMOps implementation gate, security, C++, C and Python guidance.

## Changes
src/main.cu validates each unit before compilation and resets math flags at
--next-unit only when --per-unit-math is requested. Global flags retain
their original order-independent behaviour. src/gpu_ptx_emit.cuh assigns
each module its own strict, contraction, literal and external math options.
src/ptx.cu emits external function declarations only for modules using them.
scripts/strata_entries.py groups by target, macros and include paths with
--batch-units. CLI examples are in docs/cuda.md and docs/strata.md.

## Tests and measurements
- Saved the previous GPUCC binary as build-win/unit-wave/gpucc-base3.exe
  before cmake --build build-win/unit-wave --target gpucc -j1.
  Build passed (build-win/math-build.log).
- With GPUCC_TEST_COMPILER pointing to the updated binary, uv run --offline
  --no-project --with pytest python -m pytest tests/test_strata_entries.py -q
  passed 14/14 including invalid first units and prior output preservation.
- With GPUCC_TRACE=1, cmake --build build-win/unit-strata --target
  gpucc_entries_86_check gpucc_entries_120_check gpucc_strata_check
  gpucc_strata_bitexact_check -j1 passed. build-win/math-strata.log
  recorded 4 and 2 input selections. Both runtime checks passed and S2
  and RMSNorm returned zero mismatches on both devices. Separate Hy4 tests
  matched 49216/49216 on each GPU in build-win/math-targets.log.
- Four inputs, sm_86, ABBA x4 in one process with --next, --profile.
  A sums the three-source external math wave and separate strict nonfinite
  job. B runs all four with --per-unit-math. Discarded the first pair.
  Warm Wall_Total medians on RTX 3080 were 364.59 and 234.02 ms. On
  RTX 5060 Ti they were 256.43 and 163.65 ms. All 40 render outputs per
  card matched hy-int. Evidence in build-win/unit-wave/tmpc3hqeajf and
  tmpmta9pcab. The four PTX modules also matched between A and B.
- Eight groups on RTX 3080, same executable, Python perf_counter around
  compile_entries, including process startup, with the full engine build
  and CTest also running. Default times in ms 2644.71, 2658.95, 2599.06,
  2579.59, 2581.59, 2614.08. Batched times 2179.78, 2173.71, 2234.23,
  2142.39, 2098.35, 2102.78. All 96 PTX files matched the reference.
  Median reduction 17.2%. Evidence in build-win/unit-wave/tmp15c5w7rt.
- Repeated after CTest on RTX 5060 Ti with the engine build still running.
  Default 2008.40, 2069.92, 2086.75, 2120.19, 2026.16, 2036.76 ms.
  Batched 1738.70, 1687.77, 1777.37, 1655.04, 1660.90, 1667.32 ms.
  Median 2053.34 to 1677.545 ms (18.3%). All 96 PTX files matched.
  Evidence in build-win/unit-wave/tmp1omceh_r.
- ctest --test-dir build-win/unit-wave -j1 --output-on-failure passed
  31/31 in 227.34 seconds (build-win/math-tests.log). tests/ptx_invalid.cmake
  compared four modes across two waves. Two copies of tests/fp_ops.cu
  with --fp-strict after the final input also matched strict single-input
  output (build-win/unit-wave/tmpfqn5tnzo). git diff --check passed.

## Review
The comparison checks both assembly bytes and the runtime paths exercised
by the Strata tests. Combining the jobs by selecting one shared math mode
would change code generation and was rejected. The new flag is explicit
to retain compatibility on the unmodified bridge path. No PC policies
were edited. The independent hy-int build uses an earlier compiler.
Full inference and full-engine speedup remain unverified.
