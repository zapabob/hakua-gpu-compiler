# Parallel compilation and floating-point parity

## Requirements and baseline

Increase CUDA parallelism inside gpucc for C, C++ and CUDA. Compare
execution bits with MSVC and NVCC, with explicit IEEE arithmetic controls.
Keep the Strata tree unchanged. Applied the PC MILSPEC, Start Gate,
DeepResearch, Security, C, C++ and Python rules. The canonical prompt
was absent at the start. Used manual self-review because the specified
agent review skill was unavailable.

## Implementation

- src/main.cu supports --next for sequential jobs in a resident CUDA
  context. Jobs have independent CLI settings. Earlier successful outputs
  survive a later failure. C and C++ jobs require -c. No network daemon.
- src/cpp.cu and src/gpu_cpp_lower.cuh split multiple TUs into up to 256
  GPU parser blocks, mask boundaries shared by adjacent TUs and repeat
  only dependent TUs in declaration order. Output spans retain TU order.
- src/ptx.cu, src/ptx_api.hpp and src/gpu_ptx_emit.cuh keep job tables
  on the GPU, scan each function for dynamic shared memory with 128
  threads, and distinguish explicit FMA from separate operations.
  --fp-strict rejects approximate maths. --fp-contract=fast opts into
  contraction of a direct product in +=. --external-math is a separate
  ABI for CUDA device helpers and is incompatible with strict mode.
- src/gpu_func_codegen.cuh keeps a rounded Win64 RHS product live in
  XMM0 when accumulating, including through parentheses. This matches
  the observed MSVC order for conflicting NaN payloads in this fixture.
- scripts/StrataGPUCC.cmake and scripts/strata_entries.py reuse one
  context for the SM 86 and SM 120 kernel batches, explicitly track
  embedded headers and use toolkit device implementations of the original
  Hy4/NCX mathematical functions. Unselected code still needs NVCC/MSVC.
- Updated CMakeLists.txt, README.md, docs/cpp.md, docs/cuda.md and
  docs/strata.md. Tests cover mixed batches, rollback, strict arithmetic,
  entry selection and comparisons with independently compiled references.

## Evidence

- ctest --test-dir build-win -V -j1 passed 23/23 in 213.69 s
  (build-win/fp-all-final.txt). This includes the explicit FMA count,
  rejection of approximate intrinsics, mixed C++ files and sequence tests.
- build-win/main-final-flags.log records the final Strata link and zero
  mismatches for S2 and RMSNorm on both GPUs. gpucc_entries_86 on RTX
  3080 and gpucc_entries_120 on RTX 5060 Ti reported zero mismatches
  for the Hy4 probe, 8192 indices, 8192 log probabilities and 128 tails.
  On SM 120 the seven NCX comparisons each checked 262144 elements with
  zero mismatches. compute-sanitizer --print-limit 1 on the SM 120 test
  reported zero errors. The engine returned strata 0.20.0.
- cmake --build build-win -j1. RTX 5060 Ti, three wall-clock samples
  per configuration. Two 48-function C++ files, 2 to 96 parser blocks.
  Baseline 1.195/1.188/1.184 s, final 0.671/0.642/0.641 s. Decl median
  556.09 to 44.94 ms. Same two object SHA-256 prefixes 5D594F033851
  and CEE781520038. This synthetic input is not a clean Strata build.
- Four commands (win64_min.c, cpp_ranges.cpp, ptx_kernels.cu SM86
  and reverse_blocks SM120) separately vs --next in the final build.
  Separate 2.468/2.280/2.305 s, grouped 1.154/1.134/1.183 s, all four
  output files identical in each pair. Different jobs run sequentially.
- tests/fp_ops.cu and tests/ieee754.cu compare 7 operations over
  65536 triples with --fmad=false --ftz=false --prec-div=true
  --prec-sqrt=true. 0/458752 mismatches on each GPU. 1385 cases
  distinguish explicit FMA from separate multiplication and addition.
- tests/fp_host.cmake and tests/fp_host_driver.cpp compile identical
  C and C++ sources with gpucc and cl /O2 /fp:strict. No tolerance
  and no NaN filtering. Each precision matched all 327680 comparisons.
- cmake --build build-win/strata-unified --target strata
  gpucc_strata_bitexact_check gpucc_entries_86 gpucc_entries_120 -j2
  with S2, NORM and ENTRIES enabled, then strata.exe --version (0.20.0).
  Tests in tests/strata_bitexact.cpp and tests/strata_entries.cu.
  Compare actual values in memory, not .obj or PTX file layouts.
- GPUCC_TEST_COMPILER=build-win/gpucc.exe, uv run --offline --no-project
  --with pytest python -m pytest -q tests/test_strata_entries.py, 4/4.

## Review triggers and limits

The initial CPU harness did not link libcmt. Fixed both tests. An
inline reference chose different operands for two simultaneous NaNs.
Disassembly showed that MSVC's choices depended on the enclosing code.
Compiled the very same source in separate TUs for each language instead
of treating NaNs as equal. Earlier mixed-precision checks exposed 26/128
Hy4 tail mismatches and 66438/262144 capped activation differences.
Using the original toolkit functions fixed them. Ninja initially failed
to recompile a bridge after a generated header changed. Added explicit
OBJECT_DEPENDS so a stale embedded module cannot pass the comparison.

Strata's own --use_fast_math on RMSNorm differed in 443/3855 and
1792/30765 results. S2 GEMV default NVCC contraction changed 229/257
rows before matching its FMA setting. The strict reference uses separate
includes without the per-source fast-maths option. This is intentional.
Explicit __expf and rsqrtf remain approximate in compatibility kernels.
No universal guarantee for NaN propagation, other compiler versions,
other rounding modes, exception flags, or general C++/CUDA coverage.
Next, extend model-level verification and non-default rounding tests.

References: [NVCC options](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html),
[PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html),
[MSVC floating-point controls](https://learn.microsoft.com/en-us/cpp/build/reference/fp-specify-floating-point-behavior?view=msvc-170).
