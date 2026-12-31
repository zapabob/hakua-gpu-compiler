# Strata GPUCC migration, packed S2 and QSA defaults

## Requirement and baseline
Reduce the 108 C++ and 108 CUDA compiler edges of the Strata 0.20.2
Release executable in g246 at ce989bd52. GPUCC main d70fe36 plus the
current working tree. The PC prompt file was absent. Applied the stricter
MILSPECLLMOps start gate, C++/Python SOPs and Strata preservation rules.
GPUIR and the Strata source checkout were left alone.

## Changes
- src/gpu_ptx_emit.cuh handles aligned uint2 loads, half pair reads,
  signed byte views and narrow promotions. Block-uniform early returns
  and the specific bounded halving loop allow shared reductions. Tests
  in tests/ptx_invalid.cmake reject changing or lane-dependent bounds
  and incompatible memory views.
- scripts/StrataGPUCC.cmake, EmbedPTX.cmake and strata_s2.cpp integrate
  the original s2_gemv_q8.cu and s2_gemv_quads.cu device computations.
  Keep non-default Q8 streams asynchronous and bind functions to the
  current context. tests/strata_bitexact.cpp compares against NVCC.
- src/gpu_cpp_lower.cuh and gpu_cpp_msvc.inl lower primitive extern
  declarations and static functions. scripts/strata_qsa_defaults.py
  verifies and projects declarations, preserving defaults function bodies.
  tests/cpp_msvc*.cpp, strata_qsa_defaults.cpp and test_strata_qsa_defaults.py
  exercise cross-object calls, Boolean references and header drift.
  docs/cuda.md and docs/strata.md describe the opt-in subsets.

## Verification and review
The baseline rejected the original kernels at tokens 206 and 621. Disabling
barrier checks globally was rejected. Both now assemble with ptxas for SM 86.
The six additional rejection cases passed in isolation with output preserved.
One ptxas invocation during compiler bootstrap crashed with 0xC0000005.
The cause is unknown. Retried with --keep in separate build-win/qsa-keep
and qsa-static-keep directories. Both GPU images built. The first QSA
attempt then rejected a static helper, so static linkage was implemented
and the original static declaration was retained for the final test.

Commands in the VS x64 environment, using build-win/unit-wave/gpucc.exe
and the preconfigured build-win/unit-strata tree:

~~~text
ninja -C build-win/unit-wave -j1 gpucc
cmake -S ../g246/engine -B build-win/unit-strata -DGPUCC_STRATA_PACKED_S2=ON -DGPUCC_STRATA_QSA_DEFAULTS=ON
ninja -C build-win/unit-strata -j1 gpucc_qsa_defaults_check gpucc_strata_bitexact_check
ninja -C build-win/unit-strata -t graph strata
git diff --check
~~~

build-win/q-final.log showed 320 QSA cases passed. The unmodified cl.exe
reference also passed. The RTX 3080 and 5060 Ti QSA objects matched SHA-256
72fac454818884a3d5c3acf2a1caea153d8898031b0ab2e0668ade3a562b49b1.
The independent cpp_msvc_host.cpp caller passed. Packed S2 had zero
bit mismatches over 2 kernels x 3 block sizes x 257 rows x 2 GPUs
(3084 outputs), including a non-default Q8 stream. Existing S2 and RMSNorm
comparisons had zero mismatches.
With GPUCC_TEST_COMPILER pointing to the final compiler, pytest on
tests/test_strata_entries.py, tests/test_strata_qsa_defaults.py and
tests/test_sequence_vfs.py passed 25/25 (build-win/q-final-python.log).

## Remaining risks
107 MSVC and 106 NVCC edges remain, listed in
2027-01-01_Strata_Compiler_Inventory_Codex.md. Next address strata_kernels
and its host wrappers. This is a narrow projection and an MSVC-compiled
launch bridge. No general STL/ABI completion, end-to-end Strata link,
inference, installation or publication. Disable the two options for rollback.
