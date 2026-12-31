# Strata nonfinite kernel integration

## Requirement and design
Use GPUCC in the engine's logits_nonfinite_rows launch path. The canonical
PC prompt was missing. Applied the stricter MILSPEC and start gate baseline
with manual review. Kept the change opt-in and the external checkout intact.

scripts/StrataGPUCC.cmake registers GPUCC_STRATA_NONFINITE in the existing
batched generator. scripts/strata_entries.py selects the kernel with strict
arithmetic and checks the pointer, integer, integer, pointer ABI. Preserve
the host wrapper, unselected kernels and source flags. NVCC handles host
code, registration and assembly. tests/test_strata_entries.py checks the
generated alias, launch and flags. tests/strata_nonfinite.cu compares the
real function to the original NVCC kernel and CPU flags on a non-default
stream. docs/strata.md describes use and rollback.

## Commands and evidence
Windows x64 Release, CUDA 13.5, VS 2022. Strata g246 4ffaa533d. Followed
the unified configuration in docs/strata.md with C:/Dev/g246/engine,
build-win/nf246, CMAKE_CUDA_RUNTIME_LIBRARY=Shared and
GPUCC_STRATA_NONFINITE=ON. Local logs under build-win.

* First linked and ran an isolated test using the prior extracted PTX
  during another Strata process. The subsequent real CMake invocation
  generated matching PTX (SHA-256 837EF7E1824133712A0AAF26B68B6543F00F436594D0DCDD33D806392A496AB0).
* cmake --build build-win/nf246 --target gpucc_nonfinite_check -j1
  generated the wrapper and linked and ran the test. Both SM 86 and
  SM 120 matched 560 flags each (nf-config.log, nf-check.log).
* ninja -C build-win/nf246 -j1 on both nonfinite.cu.obj and
  nonfinite.kernels.cu.obj under CMakeFiles/strata_kernels.dir/gpucc-entries
  succeeded (nf-production.log). Linked these production objects with
  the test driver object and cudart.lib via link.exe. The resulting
  nonfinite-production.exe again passed 560 flags per device.
* GPUCC_TEST_COMPILER set to the absolute gpucc.exe path, uv run --offline
  --no-project --with pytest python -m pytest tests/test_strata_entries.py -q
  passed 8/8. git diff --check passed.

## Review and limits
Checked source replacement, ABI, generated host and kernel compilation,
non-default stream ordering and every output including empty slices.
Unused kernel and generated CUDA stub C4211 warnings remain. No complete
unified executable link or model inference was attempted here. Check the
remaining engine components before claiming whole-build coverage.
