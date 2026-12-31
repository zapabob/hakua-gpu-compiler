# Hy4 direct PTX launches

## Requirement and baseline

Reduce the remaining CUDA compiler work in Strata without changing the
engine sources, kernel mathematics or launch semantics. The engine checkout
was ce989bd52. GPUCC was dc13d18 with the per-module maths import changes.
The canonical CLAUDE-FABLE-5.md was absent. Applied the PC MILSPEC and SOP
start gate. No dependencies added.

## Decision and changes

The four self-contained Hy4 entries are declared in a header. The graph
header calls them at twelve sites via hipLaunchKernelGGL. Rewriting CUDA
launch expressions in the definitions would miss those callers.
scripts/strata_entries.py emits typed DriverEntry objects and an overload
of hy4::gpu_launch. The original macro supplies grid, block, dynamic
shared memory, stream and arguments. The overload honours HY4_DRY_LAUNCH.
The driver library persists across asynchronous work, with function
resolution in the current context. Normal function pointers still use
the original launch template.

scripts/StrataGPUCC.cmake excludes hy4_embed.kernels.cu from the production
target and the two comparison targets when GPUCC_STRATA_DIRECT_PTX is on.
The default inline path is retained. tests/strata_entries.cu uses the
engine's actual macro for comparisons and tests/test_strata_entries.py
checks the generated overload and aliases. See docs/strata.md for options.

## Commands and evidence

* ninja -C build-win/unit-strata -j1 CMakeFiles/strata_hy4.dir/gpucc-entries/hy4.cu.obj
  returned zero. The production mixed unit compiled for SM 86 and SM 120,
  producing a 22584356-byte object. See build-win/hy4-direct-object.log
  for warnings including unused variables in the copied Hy4 and stb headers.
  This does not verify the full executable link.

* ninja -C build-win/unit-strata -j1 gpucc_entries_86_check gpucc_entries_120_check
  passed on RTX 3080 and RTX 5060 Ti. build-win/hy4-direct.log reports zero
  mismatches in embedding, packed data, half conversion, in-place sum and
  fused conversion. Per card the four 36928-element comparisons and one
  4768-element comparison include guards. The other Hy4 and NCX checks passed.
* GPUCC_TEST_COMPILER set to build-win/unit-wave/gpucc.exe, uv run --offline
  --no-project --with pytest python -m pytest -q tests/test_strata_entries.py
  passed 18/18.
* Standalone build-win/hy4-direct-stream.cu compiled with nvcc -std=c++17
  -arch=sm_86, the generated headers and -lcuda. CUDA headers produced
  C4819 warnings. On both cards k_f2h on a non-blocking stream returned
  3.25, a warmed graph captured exactly one node and replayed correctly,
  and a separate process with HY4_DRY_LAUNCH=1 preserved the sentinel.
* ninja -C build-win/unit-strata -t graph strata showed 107 MSVC and
  102 NVCC compilation edges, one fewer than before. git diff --check passed.

## Review and limits

The comparison executable still needs NVCC for reference kernels.
No inference, speedup or standalone compiler claim. No publication.
Next address remaining host and device code in the mixed translation units.
