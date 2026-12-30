# CUDA parallelism for binary function templates

## Goal and design

The previous GPU compiler at 281eee6 prepared four variants of unary
function templates. Binary templates still parsed 16 bodies sequentially.
Keep the existing scalar model and ordered semantic checks while distributing
those bodies across CUDA blocks. No change to user source or the compiler ABI.

## Implementation

* src/gpu_cpp_lower.cuh reserves one row per second type in a single atomic
  operation. Each row has four workers. Check both parameter token positions,
  both type codes, body position and parser state before using a result.
  Allow scalar static_cast expressions while retaining ordered call resolution.
* src/gpu_cpp_templates.inl finds the first row once per declaration.
  src/cpp.cu accounts for rows inside the existing 256-parser budget.
  If the batch does not fit, no partial subset is chosen by arrival order.
* tests/cpp_scalar_pairs.cpp and tests/cpp_scalar_pairs_host.cpp compare
  two return types, casts and arithmetic for every pair against MSVC.
  tests/cpp_subset.cmake requires 32 bodies reused and tests batch linkage.
* docs/cpp.md describes the supported cases. scripts/bench_frontend.py and
  docs/benchmarks.md add an isolated native C++ benchmark.

## Commands and evidence

Windows x64 Release, CUDA 13.5, VS 2022 Build Tools. Select the intended
device per process via CUDA_VISIBLE_DEVICES.

```powershell
cmake --build build-win --target gpucc -j1
ctest --test-dir build-win -V -R "^(cpp_subset|cpp_vendor|gpu_sequence)$" -j1
uv run --no-project python scripts/bench_frontend.py build-win/gpucc-before-pairs.exe build-win/gpucc.exe --cpp-source tests/cpp_scalar_pairs.cpp
```

The individual SM 86 and SM 120 runs generated identical COFF objects
with SHA-256 A4BFB5722725145DD7BB33760D299BFC099E287A9EE70DD5767490613F43B58E.
build-win/pair-86.log confirms 32 workers and 32 reused bodies. The standalone
MSVC comparison passed all 8224 checks. Initial checks of cpp_ranges and
cpp_templates also matched their pre-change objects.
build-win/pair-regression.log reports 3/3 passing tests including both the
single and batch MSVC comparisons. Under concurrent Strata load on SM 120,
pair-forward.log and pair-reverse.log showed median warm Wall_Total changes
of 411.68 to 344.50 ms and 414.61 to 341.13 ms. All ten object pairs were
byte-identical. The time comparison is against 281eee6, with four warm jobs
per process and one discarded warm-up.

## Limits and review

The SM 86 compile took 24.1 seconds under concurrent Strata load and severe
VRAM pressure. Do not infer isolated throughput from it. The shared Strata
process was left running. PTXAS still warns that it cannot statically determine
the recursive parser stack size. No stack limit reduction was attempted.
Review covered row allocation, overflow fallback, bounds and exact
specialisation checks. The canonical prompt and self-review skill remain
unavailable. Applied the stricter MILSPEC and SOP baseline with manual review.
General dependency resolution, arbitrary STL headers and whole-engine GPU
compilation remain open. Investigate working memory under mixed GPU workloads.
