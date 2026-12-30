# CUDA atomics and Qwen3.6 expert routing

## Requirement and baseline

Move more original Strata kernels onto the GPU compiler. GPUCC ec75f42
failed at CUDA token 76175 with unknown variable when selecting the three
routing functions from g246 bcf47328d. The canonical prompt remained
absent. Applied home AGENTS, milspec-codex-standard, common, start gate,
skill selection, security, application, C/C++ and Python SOPs.

## Implementation

* ATOM-1 in src/gpu_ptx_emit.cuh parses statement and expression forms,
  returns the old value, selects global or shared memory and checks types.
  Global binary32 atomic addition is rejected in strict mode. Integer
  min/max require matching signedness. See docs/cuda.md.
* ROUTE-1 in scripts/StrataGPUCC.cmake and scripts/strata_entries.py adds
  GPUCC_STRATA_ROUTING, disabled by default. It compiles the original
  count, scan and scatter kernels in strict mode. The original launches
  resolve to GPUCC wrappers. The remaining Qwen code stays with NVCC.
  See docs/strata.md. The first object build failed with C1083 because
  moving the host unit broke a quoted include. Restored the original
  include directory on that source only.
* tests/ptx_kernels.cu, tests/ptx_driver.cpp and tests/ptx_invalid.cmake
  cover atomics, old values, contention and invalid operands.
  tests/test_strata_entries.py checks job boundaries. tests/strata_routing.cu
  checks both GPUCC and NVCC bodies against a host histogram and verifies
  all row assignments, inverse maps and guard regions.

## Commands and evidence

```powershell
cmake --build build-win --target gpucc ptx_driver -j1
ctest --test-dir build-win -V -R "ptx_|strict_|gpu_sequence"
$env:GPUCC_TEST_COMPILER = (Resolve-Path build-win/gpucc.exe).Path
uv run --offline --no-project --with pytest python -m pytest -q tests/test_strata_entries.py
cmake -S C:/Dev/g246/engine -B build-win/route246 -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPUCC_EXECUTABLE=C:/Dev/gpucc/build-win/gpucc.exe -DCMAKE_PROJECT_strata_INCLUDE=C:/Dev/gpucc/scripts/StrataGPUCC.cmake -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_UNIFIED_FAMILIES=ON -DSTRATA_GEOMETRY=flash_next -DGPUCC_STRATA_ROUTING=ON "-DCMAKE_CUDA_ARCHITECTURES=86-real;120-real" -DSTRATA_PORTABLE=ON
cmake --build build-win/route246 --target CMakeFiles/strata_qwen35.dir/gpucc-entries/routing.cu.obj CMakeFiles/strata_qwen35.dir/gpucc-entries/routing.kernels.cu.obj CMakeFiles/strata_qwen35.dir/src/qwen35/expert_store.cpp.obj gpucc_routing_check -j1
```

build-win/atomic-tests.log reports 27/27 passes, including standalone
and embedded PTX on SM 86 and SM 120. Pytest passed 6/6.
build-win/route-portable2.log records the corrected build command with
all targets before -j1, following an earlier argument ordering error.
Each GPU passed ten cases including 65539 entries contending on one
counter. Scatter tickets are not deterministic, so the test checks a
permutation within each expert interval instead of requiring a fixed
thread order. A direct --emit-host invocation generated all three
invokers in build-win/q36route.hpp.

## Integration and review

Built two routing objects and expert_store.cpp.obj with the same
definitions and /MT flags as dual246. Used lib.exe to create
route246/strata_qwen35_route.lib from those three objects. From
build-win/dual246 ran link @../route246/route-link.rsp with the original
generate.cpp.obj, manifest, flags and library list, substituting only
the new Qwen library and separate EXE/PDB output paths. Exit code 0.
build-win/route246/strata-route.exe --version reported strata 0.20.0.
--list-devices detected both GPUs (route-version.log and
route-list-devices.log). The original executable digest stayed unchanged.

Manual milestone review covered conditional updates and alias spelling.
Existing ptxas stack and Strata compiler warnings remain. No Linux run,
clean full rebuild, model inference or full-build speedup is claimed.
Next validate a compatible Qwen model and extend address-space handling
for device helpers. No changes to the v0.2.1 tag.
