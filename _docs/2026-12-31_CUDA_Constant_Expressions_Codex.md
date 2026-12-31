# CUDA constant expressions on the GPU

## Requirement and approach
Compile dependent namespace integer constants and array bounds without a
host evaluator. The canonical PC prompt was absent. Applied the stricter
SOP baseline and reviewed the existing token and scope indexes.

## Changes
src/gpu_ptx_emit.cuh evaluates signed int expressions in the emitting
device thread. Evaluate only used initialisers, resolve dependencies at
their declarations, and check wider intermediates before narrowing.
Reject invalid shifts, division, overflow and excessive recursion. Local
and static shared arrays retain their existing byte limits.
Updated docs/cuda.md, tests/ptx_extract.cu and tests/ptx_invalid.cmake.

## Verification and review
Used a separate Release directory to avoid replacing the compiler used
by the running Strata build. Commands from a VS x64 prompt:

```bat
cmake -S . -B build-win/ce-test -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=86;120" -DCMAKE_CUDA_FLAGS=-Ofc=max -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared
cmake --build build-win/ce-test --target gpucc ptx_driver fp_reference coff_test -j2
ctest --test-dir build-win/ce-test -j1 --output-on-failure
```

Initial PTX suite passed 17/17, but the combined Strata test then exposed
a Hy4 regression. Indexing more initialisers made unrelated host headers
trigger the capacity check. Moved validation to lookup before reading a
truncated index. Added tests covering unused declarations and failed
lookups beyond each limit. Rebuilt gpucc in ce-test.

Ran scripts/strata_entries.py with the same seven groups and inputs as
build-win/nf246/build.ninja using the new compiler on RTX 3080. Compared
build-win/ce-test/groups2 against build-win/nf246/gpucc-entries with
Get-FileHash. All 35 files matched, including all seven PTX modules.
Decoded the embedded PTX in ptx_extract_86.hpp and ptx_extract_120.hpp.
Both specialisations on each target contain 64 shared and four local int
elements, immediate values 32 and 7 and no runtime division or remainder.

Repeated on the final header and scheduler build using groups-final.
All 35 files still matched. See 2026-12-31_Parser_Workers_Codex.md for
the final Win64 and remaining regression results.

## Limits
This covers a bounded signed integer subset. General C++ constexpr
functions and mixed-width arithmetic remain unsupported. The concurrent
Strata link uses the earlier compiler. Compare actual linked behaviour
before changing installed components.
