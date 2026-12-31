# Header constants in named CUDA extraction

## Requirement and implementation
Resolve Strata's kNonfiniteBlocks without injecting a compiler definition.
src/gpu_ptx_emit.cuh collects literal constexpr int declarations and namespace
braces in the parallel entry scan. Lookup checks path prefixes in lexical
order of specificity, excluding function and class scopes. The declaration
must precede the function. Reject ambiguous candidates at the winning depth.
Reviewed atomics, token bounds and shadowing manually under the stricter SOP
and MILSPEC baseline. Canonical PC prompt absent.

## Validation
Windows Release, CUDA 13.5, g246 4ffaa533d. No Strata files changed.
tests/ptx_invalid.cmake covers repeated namespace definitions, anonymous
scopes, local shadowing, unrelated scopes, duplicate and later declarations.
CTest -R "ptx_invalid|ptx_extract|gpu_sequence" passed 6/6 (build-win/ns-tests.log).
The first GPUCC job on the 3080 was stopped by PID during concurrent Strata
use with 49 MiB free. Compiling on the 5060 Ti with both target SMs yielded
byte-identical PTX to the former -D runs. The 3080 ran its own PTX.

CMakeLists.txt adds the optional strata_nonfinite driver. The commands in
docs/strata.md built tests/strata_nonfinite.cpp and ran tests/strata_nonfinite.cmake
on both architectures. Each matched 560 flags without a compiler macro.
The mixed scripts/bench_frontend.py run with --engine C:/Dev/g246/engine
--split-trace --rounds 1 matched eight outputs against gpucc-pre-split.exe.

## Limits
docs/cuda.md lists bounds and unsupported lookup forms. The CMake script
reads a literal only for reference sizing. This is a standalone verification,
not a replacement of the Strata runtime kernel. Further work includes
expression initialisers, namespace aliases and integration into the build.
