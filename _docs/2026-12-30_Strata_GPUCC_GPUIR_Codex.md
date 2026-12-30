# Combined Strata build and parallel numeric token conversion

## Requirements and implementation

- STRATA-DUAL. Build the engine components with GPUCC and the Rust GGUF
  inspection helper with GPUIR. Keep the active Ninja build and other
  Strata worktrees intact. The required prompt was still missing. Used
  the PC engineering baseline and start gate. No dependency was installed.
- The running b246a configuration uses g246/engine at 4b6a340d757d344969846df129b417b51636f44d
  and StrataGPUCC.cmake, with S2, NORM and ENTRIES enabled. Confirmed ten
  Zstd objects and three SM-specific PTX modules per card. The four files
  for the Rust helper match GPUIR's tested crate tree
  f18b46e52f7ab9e4719a2453cee4e1f15d788f64 byte for byte.
- scripts/StrataWithGPUIR.cmake adds a dependency of strata on
  gpuir_strata_helper without changing the existing GPUCC-only hook.
  scripts/strata_gpuir.py supports fresh GPUIR consumer builds and reuse
  of an explicitly supplied trusted run. It compares the crate sources,
  verifies the native protocol and Python reader and publishes a JSON
  manifest after verification. tests/strata_gpuir_test.py covers rejection
  and retaining the last known good manifest. README.md and docs/strata.md
  describe setup. The helper is a separate Strata Terminal process.
- FP-LEX. Moved the integer-ratio conversion from gpu_ptx_literal.cuh
  into src/gpu_literal.cuh. src/gpu_lexer.cuh classifies literals in
  parallel, one lane per token. Exact operands permit a single rounded
  multiply or divide for short decimals. The PTX emitter consumes the
  classified values, reparsing only for requested NVCC compatibility.
  src/frontend.cu, compiler_api.hpp, main.cu, arch_d.cu, cpp.cu and
  cpp_api.hpp propagate errors including PCH and C++ reindexing.
  Updated docs/cuda.md, tests/fp_host.cmake and tests/fp_host_driver.cpp.

## Commands and evidence

From a VS x64 environment in C:/Dev/gpucc, using CMake 3.31.6.

- cmake --build build-win -j1 (classes-shared-fp.txt)
- ctest --test-dir build-win -V -R "^strict_host$" and
  ctest --test-dir build-win -V -E "^strict_host$" -j1
  (shared-host.txt, shared-rest.txt and shared-host-final.txt).
  Passed all 27 tests (1 focused and 26 remaining). C99 passed 39/39.
  Zstd matched 128/128, with 1M calls taking 26.821 ms vs 11.552 ms
  for cl. These are execution timings, not compilation timings.
  C and C++ each matched 19 fixed literal patterns. Malformed exponents
  were rejected. Both languages matched MSVC on 327,680 results per
  format. The CUDA arithmetic and literal tests passed on both GPUs.
- Local build-win/round-bench.py compared d45ea60 with this build for
  20 CUDA functions of 128 literals each, using --fp-strict --profile,
  seven sequential jobs per input and excluding the cold first job.
  Median Wall_Total in ms was 509.865 to 196.345 on short decimals and
  3806.375 to 558.09 on long random decimals. The long-input lexer cost
  increased from 21.135 to 315.765 ms while PTX generation decreased
  from 3374.94 to 142.105 ms. Both PTX files matched the prior compiler
  byte for byte. Other builds ran concurrently, so timings are indicative.
- uv run --no-project python -IB scripts/strata_gpuir.py --build C:/Dev/b246a
  --run D:/GPUIR-temp/strata-1798617924680360900 --sm 120 (also 86).
  Verified each manifest in a child process using the real g246
  strata_control.gguf_preflight native and public inspection functions.
- Configured build-win/dual246 with the combined settings in docs/strata.md,
  using C:/Dev/g246/engine. cmake --build build-win/dual246 --target
  gpuir_strata_helper gpucc_strata_check gpucc_strata_bitexact_check -j1
  passed with GPUIR_RUN=D:/GPUIR-temp/strata-1798618783523493000
  (dual246-final.log). Reader matched 2112 bytes. Both GPUs matched
  S2 dequant 657920, GEMV 257 and RMSNorm 3855, 15360 and 30765 outputs.
- Removed the GPUIR_RUN cache option and built gpuir_strata_helper twice.
  Fresh GPUIR run D:/GPUIR-temp/strata-1798619167776290000 passed 12
  tests and protocol 1 per card, followed by a Ninja no-op
  (dual246-fresh.log, dual246-incremental.log).
- uv run --no-project python -IB tests/strata_gpuir_test.py passed 3 tests.

## Self-review and limitations

PowerShell blocked script activation. Replaced it with data-only helper.json
and process-local variables. No execution policy change. The empty GGUF
probe omitted three Python defaults in protocol 1. Compared the exact
native result against the recorded JSON and normalised only those defaults
for the Python comparison. A development GPUIR runner selected an unsupported
second function during one integration run. The child isolated that change
and restored the tested scalar_bytes consumer. Both fresh and reused runs
were then checked. No automatic substitution of stock rustc on failure.

The active b246a graph was not regenerated mid-build. Staging there is a
companion step. The combined hook was exercised in the separate dual246
configuration, without starting a duplicate full engine build. GPUIR emits
one Rust function on CUDA. The other Rust functions use LLVM. GPUCC still
relies on NVCC and MSVC for other engine sources. No claim of a full native
toolchain, a full model run or complete IEEE 754 compliance. Next check
the completed engine and real model import on the target configuration.
