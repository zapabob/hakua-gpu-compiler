# GPUCC elementwise CUDA compilation

## Requirement and scope

Expand parallel PTX compilation on real Strata inputs. Baseline a747235,
engine g246 at 3c8f09b44. The original embedding gather failed at token
1597 on a fixed-width cast. The canonical CLAUDE-FABLE-5.md was absent.
Applied home AGENTS, milspec-codex-standard, implementation start,
skill selection, security, application, C/C++, Python SOPs and the
Windows design. Kept the existing dual246 build running with its
original options and tested the new group in element246.

## Changes and rationale

- EL-1. src/gpu_ptx_emit.cuh and src/ptx.cu support fixed-width casts,
  a pointer condition in a ternary and compound element assignments
  with one subscript evaluation. Reuse the computed address for loading
  and storing. Emit the external binary64 exponential declaration only
  in modules with a corresponding call. Keep external math out of strict mode.
- EL-2. scripts/strata_entries.py and scripts/StrataGPUCC.cmake add
  GPUCC_STRATA_ELEMENTWISE, 64-bit length operands and a double device
  wrapper. The original host and unselected code stay in NVCC.
- tests/ptx_invalid.cmake exercises the arithmetic, external call ABI
  and rejection paths. tests/strata_elementwise.cu calls the public
  Strata functions and original NVCC reference kernels on each GPU.
  README.md, docs/strata.md and docs/cuda.md describe the limits.

## Commands and evidence

VS 2022 x64 prompt with Ninja and CUDA 13.5

~~~powershell
cmake --build build-win --target gpucc -j1
cmake -G Ninja -S C:/Dev/g246/engine -B build-win/element246 -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=86-real;120-real" -DSTRATA_ENABLE_CUDA=ON -DSTRATA_UNIFIED_FAMILIES=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_PROJECT_strata_INCLUDE=C:/Dev/gpucc/scripts/StrataGPUCC.cmake -DGPUCC_EXECUTABLE=C:/Dev/gpucc/build-win/gpucc.exe -DGPUCC_STRATA_ELEMENTWISE=ON
cmake --build build-win/element246 --target gpucc_elementwise_check CMakeFiles/strata_kernels.dir/gpucc-entries/elementwise.cu.obj CMakeFiles/strata_kernels.dir/gpucc-entries/elementwise.kernels.cu.obj -j1
cmake -S C:/Dev/g246/engine -B build-win/element246 -DGPUCC_STRATA_GDN=ON -DGPUCC_STRATA_GR=ON -DGPUCC_STRATA_ENTRIES=ON
cmake --build build-win/element246 --target gpucc_generate_gr gpucc_generate_gdn gpucc_generate_hy4 gpucc_generate_ncx gpucc_elementwise_check -j1
ctest --test-dir build-win -V -R "strict_|ptx_|gpu_sequence"
$env:GPUCC_TEST_COMPILER=(Resolve-Path build-win/gpucc.exe).Path
uv run --offline --no-project --with pytest python -m pytest -q tests/test_strata_entries.py
~~~

EL-1 build-win/element-ctest.log records 23 passes. EL-2 Python tests
passed 6/6. build-win/element-check.log records both engine objects
and the verification binary. Direct execution returned 0 with 22
zero-mismatch buffers on RTX 3080 and RTX 5060 Ti combined. Each card
compared 11 buffers of 65,795 floats including 256 guard values per
buffer. Coverage includes 1/2/4/8-bit codes, null and non-null offsets,
scale, add and SiLU with signed zero, a subnormal and a large negative.
build-win/element-joint.log records the combined job. All 20 existing
files matched dual246 via Get-FileHash. Only elementwise.ptx called
gpucc_math_exp.

## Review and remaining work

Manual milestone review because agent-self-review-evolution was absent.
Kept the binary64 call distinct from expf to avoid changing SiLU
rounding. No broader policy changes. This covers the tested buffers,
not arbitrary inputs, atomics or full CUDA. The full build was already
at 70/247 with native_mmvq and fused_gr in ptxas and does not include
this new option. Verify final linking and inference and measure the
remaining vendor compilation time before drawing speed conclusions.
