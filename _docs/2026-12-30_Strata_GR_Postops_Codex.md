# Strata GR post-processing and stable GPUIR selection

## Scope and decisions

Extend the CUDA compiler's parallel device emission to the five GR entries
from Strata 3c8f09b44. Keep the engine checkout and other active build trees
unchanged. The canonical CLAUDE-FABLE-5.md was absent. Applied the stricter
home AGENTS, milspec-codex-standard, implementation start gate, skill selection,
security, application, C/C++ and Python SOPs and Phase 1 design context.

## Changes

- GR-1. The original file failed at token 354 on the bool parameter.
  In src/gpu_ptx_emit.cuh each distinct literal launch gets an emission
  slice. Select the matching branch, skip discarded code, accept functional
  casts and initialised scalar lists. tests/ptx_invalid.cmake checks
  literal-only selection, both names and one fused instruction.
- GR-2. scripts/StrataGPUCC.cmake and scripts/strata_entries.py retain
  the engine launchers and emit explicit specialisations and separate
  device math symbols. tests/strata_gr.cu compares the public API to the
  original NVCC bodies. README.md and docs/{cuda,strata}.md explain usage.
- IR-1. A prefix match permitted experimental function lists. Require an
  exact selection and one leaf in scripts/strata_gpuir.py. Added rejection
  cases to tests/strata_gpuir_test.py. No changes to the shared Rust backend.

## Commands and evidence

From the VS 2022 environment with CUDA 13.5, using existing Ninja caches

~~~text
cmake --build build-win -j1
build-win/gpucc.exe --device-only --external-math -IC:/Dev/g246/engine/include C:/Dev/g246/engine/src/kernels/cuda/native_gr_postops.cu -o build-win/gr.ptx
ptxas -c -arch=sm_86 build-win/gr.ptx -o build-win/gr.obj
ctest --test-dir build-win -V -R "strict_|ptx_|gpu_sequence"
cmake -S C:/Dev/g246/engine -B build-win/dual246 -DGPUCC_STRATA_GR=ON
cmake --build build-win/dual246 --target gpucc_gr_check gpucc_gdn_check CMakeFiles/strata_kernels.dir/gpucc-entries/gr.cu.obj CMakeFiles/strata_kernels.dir/gpucc-entries/gr.kernels.cu.obj -j1
uv run --no-project python -IB tests/strata_gpuir_test.py
uv run --no-project python -IB scripts/strata_gpuir.py --build build-win/dual246 --run D:/GPUIR-temp/strata-1798619098673719900 --sm 86
uv run --no-project python -IB scripts/strata_gpuir.py --build build-win/dual246 --run D:/GPUIR-temp/strata-1798619098673719900 --sm 120
~~~

- GR-1. PTX assembled. build-win/gr-tests-ctest.log records 23/23 passing
  including strict host and CUDA comparisons.
- GR-2. build-win/gr-check.log records both engine objects built and
  GDN and GR checks passing. RTX 3080 and RTX 5060 Ti each matched in
  seven buffers of 36,180 floats including padding. The two NVCC
  accumulation modes differed as required. Tested 1,031 columns, seven
  channels and five tokens, including strided in-place output.
- IR-1. Four Python tests passed. Both original architecture logs show
  12 tests passed and scalar_bytes alone. Staging verified protocol 1
  against Strata Terminal and Python. Manifests are under
  build-win/dual246/gpuir-sm{86,120}/helper.json.

## Review and remaining work

Manual milestone review because agent-self-review-evolution was unavailable.
Kept negative tests local and rejected activating the experimental Rust
variant. No policy edits. The CUDA language subset still requires literal
arguments and simple conditions. NVCC handles packaging, math and host
launchers. Strict comparisons do not establish fast-math equivalence,
universal IEEE conformance or byte-identical object files. Next, check a
full engine link and inference and measure clean build time separately.
