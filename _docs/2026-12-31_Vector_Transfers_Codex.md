# Four-lane CUDA vector transfers

## Requirement and design

Continue GPU-native CUDA compilation against the Strata elementwise source.
Both mapped copies and row scatter use float4. Preserve all lane bits,
including negative zero, subnormals and NaN payloads. The canonical prompt
was absent. Applied the stricter MILSPEC and implementation start gate
baseline. Keep the new kernels behind GPUCC_STRATA_MAPPED_IO.

## Changes

- src/gpu_ptx_emit.cuh recognises float4, int4 and uint4 pointers. Multiply
  offsets by 16 and transfer four b32 registers per vector. Reserve a
  separate result before evaluating a constructor to preserve the old
  components during reordering. Permit same-element const_cast for indexed
  reads. Reject mixed vector types and implicit scalar use.
- tests/ptx_kernels.cu and tests/ptx_driver.cpp exercise lane reversal,
  independent saved copies and signed and unsigned constructors.
  tests/ptx_invalid.cmake covers malformed constructors and type errors.
- scripts/strata_entries.py and tests/test_strata_entries.py add the two
  selections. tests/strata_elementwise.cu compares original Strata APIs
  against NVCC reference kernels and CPU expectations. Updated docs/cuda.md
  and docs/strata.md.

## Commands and results

~~~text
cmake --build build-win/unit-wave --target gpucc ptx_driver -j1
ctest --test-dir build-win/unit-wave -R "ptx_" -j1 --output-on-failure
cmake --build build-win/unit-strata --target gpucc_elementwise_check gpucc_entries_86_check gpucc_entries_120_check -j1
uv run --offline --no-project --with pytest python -m pytest tests/test_strata_entries.py tests/test_sequence_vfs.py -q
git diff --check
~~~

build-win/vector4-tests.log passed 17/17 including PTX assembly, device
execution and generated host launch paths for SM 86 and 120. An additional
temporary volatile uint4 copy emitted ld.volatile.global.v4.b32 and
st.volatile.global.v4.b32 and assembled with ptxas on both targets.
build-win/vector4-python.log reports 20 passes. Whitespace check passed.

The first integration attempt hit WinError 32 when launching GPUCC while
its executable was being linked. Confirmed that the failed Ninja process
had exited and the new executable was running successfully before retrying.
build-win/vector4-integrated2.log exited 0. RTX 3080 and RTX 5060 Ti each
had zero mismatches for 65,540 copied elements, three 516-element rows
scattered to 2, 0 and 3, the unused row and surrounding guards. Counted
39 visible PTX entries in the eight generated modules, 14 in elementwise.

## Review and remaining work

Run dependent integration builds after the compiler linker exits. No
global QA policy change. The vector operations require aligned addresses.
Member writes, arithmetic and by-value vector parameters remain unsupported.
Next check the conditional mapped row-copy kernel, which also needs default
parameters, shared scalars and pointer comparisons. The independent hy-int
build uses a different compiler executable. These tests do not establish
full application or model compatibility.
