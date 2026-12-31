# Strata 0.20.2 C and Rust integration

## Requirement and scope
Move remaining compilation towards GPUCC and GPUIR. Windows x64, g246
ce989bd52, GPUCC d70fe36 with local changes. The canonical prompt was
absent. Applied the MILSPEC start gate, C/C++/Python/Rust and security
SOPs and Strata preservation rules. No changes to g246, Strata or GPUIR.

## Changes and rationale
The last MSVC C edge in the unified executable graph was resident.c.
Linking its GPUCC object failed on isfinite and fabsf. Added Win64
math declarations and bit operations in include/win64/math.h.
scripts/StrataGPUCC.cmake retains the library interface and adds
GPUCC_STRATA_RESIDENT and gpucc_resident_check. StrataWithGPUIR.cmake,
strata_gpuir.py and tests/strata_gpuir_test.py support an explicit pair
of Rust functions in an isolated manifest. docs/strata.md records usage.
Rejected silently accepting any non-empty GPUIR function list.

## Checks
From x64 VS environment, build-win/unit-strata with existing entry switches,
GPUCC_STRATA_RESIDENT=ON, CMAKE_PROJECT_strata_INCLUDE pointing to
StrataWithGPUIR.cmake, GPUIR_GEOMETRY=ON, GPUIR_SM=120 and
GPUIR_RUN=D:/GPUIR-temp/strata-1798618976965967800.

- cmake --build build-win/unit-strata --target gpuir_strata_helper gpucc_resident_check gpucc_strata_bitexact_check -j1
  exited 0. See build-win/resident-only/dual-{config,check}.log. Unmodified
  resident C17 test passed. S2 dequant and GEMV mismatches 0/657920 and
  0/257. RMSNorm 0/3855, 0/15360, 0/30765.
- uv run --offline --no-project python -IB tests/strata_gpuir_test.py passed 5.
  Also staged the same trusted run with scripts/strata_gpuir.py --geometry
  --sm 86 --build build-win/unit-strata --run D:/GPUIR-temp/strata-1798618976965967800.
  Both protocol probes matched the Python reader. This consumes previously
  built helpers. Only scalar_bytes and ggml_type_geometry use GPUIR.
- ninja -C build-win/unit-strata -t graph strata showed gpucc-resident/resident.obj
  and no C_COMPILER edge. There are still 108 CXX and 108 CUDA compiler edges.

## Review and residual risks
The new tests/win64_math.c regression returned 1 before the compiler fix.
Disassembly showed an unconditional return after the disjunction. Splitting
the same checks into separate statements returned 0. Keep the original
expression and its conjunction counterpart in tests/win64.cmake. In
src/gpu_func_codegen.cuh avoid using local entry constants after a preceding
operand with side effects. The above Strata checks preceded this change.
No release, installation or inference. Remaining work includes C++ ABI,
CUDA host generation, Rust front end and LLVM replacement. Disable the
two opt-in flags to revert to the existing integration.

## Post-fix verification
cmake --build build-win/unit-wave --target gpucc -j1 succeeded, with
ptxas static stack sizing warnings. ctest --test-dir build-win/unit-wave
-R "^win64_abi$" passed in 38.65 s including both short-circuit cases
(resident-only/logic-build.log and abi.log). Direct Ninja regenerated both
resident objects, then failed LNK1181 on kernel32.lib outside vcvars.
With process-local LIB pointing to the MSVC x64 and SDK UM/UCRT directories,
ninja -C build-win/unit-strata -j1 gpucc_resident_check gpuir_strata_helper
linked and passed (final-sdk.log). The GPUIR manifest was current. git diff
--check passed. The full engine was not rebuilt with this compiler.
