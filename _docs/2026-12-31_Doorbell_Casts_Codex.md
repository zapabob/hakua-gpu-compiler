# CUDA pointer access and Strata doorbell

## Request and decisions

Increase the CUDA coverage of the parallel compiler. Strata's
doorbell_ring_kernel increments a mapped uint32_t through two explicit
volatile casts. The previous parser required a bare identifier after
the dereference operator. Reviewing the same path also exposed a
miscompilation of *p += n as a pointer advance. The canonical prompt
was absent. Applied the existing MILSPEC and start gate baseline.

## Implementation

- src/gpu_ptx_emit.cuh resolves each dereference on the GPU and applies
  same-element pointer qualifiers to a temporary copy of the binding.
  Pointer increments now require an undereferenced left-hand side.
- scripts/strata_entries.py includes the increment as the eleventh
  elementwise entry with mapped I/O enabled. The first integration run
  stopped at the wrapper validator (build-win/ring-integration.log).
  Permit the HIP-only extra system fence in the original reference
  source. Keep rejecting arbitrary preprocessor branches.
- tests/ptx_kernels.cu, tests/ptx_driver.cpp and tests/ptx_invalid.cmake
  cover compound stores, cast lifetime and invalid conversions.
  tests/test_strata_entries.py checks the bridge. tests/strata_elementwise.cu
  compares two independent mapped counters with the expected unsigned
  result, including rollover. Updated docs/cuda.md and docs/strata.md.

## Verification

~~~text
cmake --build build-win/unit-wave --target gpucc ptx_driver -j1
cmake --build build-win/unit-strata --target gpucc_elementwise_check gpucc_entries_86_check gpucc_entries_120_check -j1
ctest --test-dir build-win/unit-wave -R "ptx_|strict_emit|strict_bits" -j1 --output-on-failure
uv run --offline --no-project --with pytest python -m pytest tests/test_strata_entries.py tests/test_sequence_vfs.py -q
git diff --check
~~~

The build and driver rebuild succeeded. build-win/ring-integration2.log
records zero mismatches on RTX 3080 and RTX 5060 Ti. Inspected the
generated doorbell PTX for membar.sys, ld.volatile.global.b32, add.u32
and st.volatile.global.b32 in order. The ten previous elementwise entry
bodies matched the saved mapped-I/O run after stripping surrounding
whitespace. Re-rendered the previous default PTX with the updated bridge
and compared all 40 generated files with the default integration tree.
All matched. No performance claim is made for the additional entry.
build-win/ring-tests.log records 21/21 selected CTest passes, including
both PTX execution targets and the invalid-input suite (308.52 seconds
total). build-win/ring-python.log records 20/20 passes using the
development GPUCC on RTX 3080. git diff --check passed. The other ten
CTest cases were not rerun after this CUDA-only change.

## Review and limitations

The integration rejection led to a narrow validation test rather than
disabling the body check. No global QA configuration changed. The
pointer cast support does not cover reinterpretation, pointer chains
or general cast expressions. The device counter assumes a single
writer. Host polling before stream synchronisation cannot demonstrate
concurrent execution. Check the separate Strata build independently.
The next device-side dependency in doorbell_wait_kernel is a void
force-inlined helper containing __nanosleep. Use a bounded polling
fixture to verify that lowering before running a real wait loop.
