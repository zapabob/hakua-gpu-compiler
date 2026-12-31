# CUDA device calls and 64 named definitions

## Requirement and decisions

Continue GPU-parallel compilation of real Strata CUDA source. The mapped
doorbell wait needs a void device helper from dp4a.hpp and a nanosleep
instruction. Adding it consumes all 16 earlier named selection slots.
The canonical PC prompt was absent. Applied the MILSPEC and implementation
start gate baseline. The existing 64-function module and call graph provide
the upper bound. The change does not expand the per-function budgets.

## Files and implementation

- src/gpu_ptx_emit.cuh supports normal and force-inlined void calls,
  explicit returns, fallthrough, statement calls and nanosleep.u32.
  Expression contexts reject a void result. The inline return goes to the
  existing local continuation. Scalar functions still need a final return.
- src/ptx_api.hpp, src/main.cu, src/ptx.cu and src/gpu_ptx_emit.cuh share
  the 64-name limit. Use 64-bit masks, population counts and one thread
  per named definition. Place 8-byte-aligned selections before the 32-bit
  index records so odd-sized batches preserve alignment.
- scripts/strata_entries.py and tests/strata_elementwise.cu select the
  original wait and its header helper in mapped mode. The actual unbounded
  wait runs only with matching mapped counters. tests/ptx_kernels.cu and
  tests/ptx_driver.cpp exercise divergent returns and sleep in a loop of
  five iterations. tests/ptx_invalid.cmake and tests/test_strata_entries.py
  cover diagnostics, ordering, input isolation and selection flags.
  Updated docs/cuda.md and docs/strata.md.

## Command and evidence record

~~~text
cmake --build build-win/unit-wave --target gpucc ptx_driver -j1
ctest --test-dir build-win/unit-wave -R "ptx_emit_|ptx_assemble_|ptx_execute_|ptx_invalid" -j1 --output-on-failure
cmake --build build-win/unit-strata --target gpucc_elementwise_check gpucc_entries_86_check gpucc_entries_120_check -j1
ctest --test-dir build-win/unit-wave -I 1,25 -j1 --output-on-failure
uv run --offline --no-project --with pytest python -m pytest tests/test_strata_entries.py tests/test_sequence_vfs.py -q
~~~

Before widening selection, build-win/pause-tests.log passed 7/7.
build-win/pause-wait.ptx contains the volatile loop load, nanosleep and
system fence. build-win/pause-integrated.log shows zero mapped mismatches
on RTX 3080 and RTX 5060 Ti. The first wide-selection probe assembled
32 ordered kernels with 32 helpers on both devices, but GPUCC_TRACE
reported 0/64. The named path did not populate the parallel signature
counter. Set it after all selected signatures have succeeded.

The wider build passed all 25 selected tests in build-win/wide-select-tests.log
and 20 Python tests in build-win/wide-select-python.log. The tests exercise
the top mask bit, rejection of name 65 and byte equality of the middle
module with a standalone compile in a three-input batch. After the trace
fix, build-win/wide-trace-probe.log reports 64/64 on SM 86 and 120 and
both ordered modules assembled with ptxas. The final integration build
added gpucc_strata_bitexact_check to the targets above and exited 0.
build-win/wide-trace-integrated.log records zero mismatches on both
devices for mapped I/O, S2 and RMSNorm. git diff --check passed.
The new trace assertion also passed in the final ptx_invalid rerun
(build-win/wide-trace-tests.log, 135.05 s).

## Local timing sample

build-win/wide-trace-benchmark.log compares four groups of eight kernels
and eight helpers using --next with a single 64-name selection, in one
process per timed invocation on RTX 5060 Ti. Each kernel updates the element
at threadIdx.x using its own helper to add the kernel index. Compared
all 32 kernel bodies for equality and checked the trace counts each time.
After one warm-up pair, alternating order gave 609, 671, 646 ms for
four groups versus 491, 556, 882 ms for one. Median time fell 13.9%
with one slower pair during concurrent builds. This measures the entire
synthetic GPUCC invocation, including repeated preprocessing in the
four-group case. No end-to-end build speedup is established.

## Review and limits

An unbounded device wait on an unsignalled counter could hang the test.
Use the bounded fixture for the sleeping path and the real kernel for the
ready path. Concurrent publication during an actual wait remains untested.
The separate hy-int executable uses another compiler build. Do not infer
full Strata compilation, language conformance or a speedup from these tests.
