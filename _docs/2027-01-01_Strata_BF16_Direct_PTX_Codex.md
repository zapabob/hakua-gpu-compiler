# Strata BF16 GEMV and direct PTX execution

## Scope and baseline

Request R213 covers the remaining 213 external compiler invocations in
2027-01-01_Strata_Compiler_Inventory_Codex.md for engine ce989bd52.
This increment addresses three NVCC invocations. The engine and GPUIR
working trees are outside the change. The canonical CLAUDE-FABLE-5.md
was absent, so the stricter local AGENTS, MILSPEC and start gate apply.
No dependency additions or system changes.

## Implementation

* R213-BF16. src/gpu_ptx_emit.cuh recognises the 4-byte integer-to-float
  copy and uniform shift reduction used by bf16_gemv.cu. Previously,
  compilation stopped at the uninitialised float declaration. The BF16
  host policy is retained by scripts/strata_bf16.py. scripts/EmbedPTX.cmake,
  scripts/StrataGPUCC.cmake and scripts/strata_s2.cpp integrate four kernels
  into the existing bridge. The generator rejects unexpected definitions.
* R213-PTX. scripts/strata_entries.py and scripts/strata_direct.inl embed
  two self-contained modules. The driver resolves a function for the
  current context at launch. scripts/StrataGPUCC.cmake removes only
  routing.kernels.cu and nonfinite.kernels.cu from the production target.
  Both original mixed translation units still have NVCC work.
* Tests in tests/ptx_invalid.cmake, tests/test_strata_bf16.py,
  tests/test_strata_entries.py, tests/strata_bitexact.cpp,
  tests/strata_routing.cu and tests/strata_nonfinite.cu. Usage in
  docs/cuda.md and docs/strata.md.

## Verification commands

Use the previous unit-strata configuration and VS x64 environment.

~~~powershell
ninja -C build-win/unit-wave -j1 gpucc
cmake -S ../g246/engine -B build-win/unit-strata -DGPUCC_STRATA_BF16=ON -DGPUCC_STRATA_DIRECT_PTX=ON
ninja -C build-win/unit-strata -j1 gpucc_strata_bitexact_check
ninja -C build-win/unit-strata -j1 gpucc_routing_check gpucc_nonfinite_check
ninja -C build-win/unit-strata -t graph strata
$env:GPUCC_TEST_COMPILER=(Resolve-Path build-win/unit-wave/gpucc.exe).Path
uv run --offline --no-project --with pytest python -m pytest -q tests/test_strata_entries.py tests/test_strata_bf16.py
ctest --test-dir build-win/unit-wave --output-on-failure -R '^(ptx_invalid|strict_host)$' -j1
git diff --check
~~~

## Results and review

BF16 compared 1348 float outputs per GPU on SM 86 and 120, zero bit
mismatches against strict NVCC including split and paired GEMV. S2, packed
S2 and RMSNorm passed in build-win/bf-final.log. The BF16 input allocation
was isolated to avoid changing the packed S2 fixture. The compiler build
reported a ptxas stack warning. Python tests passed 23/23 with GPUCC enabled.
Initial driver checks passed 10 routing cases and 560 flags per GPU.
The initial run reused build-win/direct.log, replacing a prior CTest log.
Host parameter slots dropped an unnecessary restrict qualifier after a
compiler warning. The device definition retains its qualifier.
The self-review skill was absent. Manual review kept atomic scatter checks
order independent and rejected combining sources merely to reduce counts.

Final build-win/ptx-launch-final.log confirms 20 routing cases and 1120
flags across both GPUs, including warmed CUDA graph replay at width 8193.
The original unused resident_plan_par_kernel warning remains. Both CTest
checks passed in build-win/bf-ctest-final.log (155.79 s). git diff --check
returned zero. No complete regression suite was run for this increment.

## Remaining work

Ninja graph counts for strata with both switches on are 107 CXX and 103 CUDA.
The 210 outstanding rows are the prior inventory excluding the three NVCC
inputs named above. No whole-engine link, inference, cold graph capture,
or speedup claim. The production q36_engine unit needs a full rebuild.
Next address mixed host launchers and device math dependencies. Disable
GPUCC_STRATA_BF16 and GPUCC_STRATA_DIRECT_PTX for rollback.
