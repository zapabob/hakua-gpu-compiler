# GPUCC mapped memory and CUDA fences

## Scope and decision

Extend the parallel CUDA path for two more Strata elementwise kernels.
The v0.2.4 executable rejected signal_done_kernel and
copy_i32_from_mapped_kernel in the original Strata sources at ab762e9d5.
The canonical PC prompt was absent. Applied the stricter MILSPEC and
implementation start gate rules. Kept the integration opt-in to preserve
the existing build and avoid changing the active Strata installation.

## Implementation

- src/gpu_ptx_emit.cuh preserves volatile element access through pointer
  aliases and helpers, supports unary pointer loads and emits membar.cta,
  membar.gl and membar.sys for the three CUDA fence scopes.
- scripts/StrataGPUCC.cmake and scripts/strata_entries.py add
  GPUCC_STRATA_MAPPED_IO with the elementwise group. The two new entries
  share the existing compilation batch.
- tests/ptx_driver.cpp, tests/ptx_kernels.cu and tests/ptx_invalid.cmake
  exercise device operations and qualifier diagnostics. The bridge tests
  are tests/test_strata_entries.py and tests/strata_elementwise.cu.
  Updated docs/cuda.md and docs/strata.md.

## Commands and evidence

~~~text
cmake --build build-win/unit-wave --target gpucc ptx_driver -j1
ctest --test-dir build-win/unit-wave -j1 --output-on-failure
ctest --test-dir build-win/unit-wave -I 26,31 -j1 --output-on-failure
uv run --offline --no-project --with pytest python -m pytest tests/test_strata_entries.py tests/test_sequence_vfs.py -q
cmake --build build-win/unit-strata --target gpucc_elementwise_check gpucc_entries_86_check gpucc_entries_120_check gpucc_strata_bitexact_check -j1
git diff --check
~~~

The unit-strata tree used the development compiler and mapped I/O enabled.
The Python suite passed 19 tests. After Windows restarted, compared the
individual passed test numbers in build-win/fence-tests.log (1–25) and
build-win/fence-tail.log (26–31). All 31 passed across the two runs.
build-win/fence-integrated.log records zero mapped copy, tail and signal
mismatches on RTX 3080 and RTX 5060 Ti at lengths 0, 1, 127, 128, 129,
8193 and 65539. build-win/fence-targets.log records 49216/49216 Hy4
embedding and guard values matching. Whitespace check passed.

Recovered the existing batched PTX in build-win/unit-wave/tmpxwo7l0io
and used the separate completed Hy4, Hy4 embedding and NCX outputs for
the interrupted enabled case. Compared render() bytes over eight modules
against gpucc-entries in hy-int (off) and unit-strata (on). Both sets
matched 40/40 files. These comparisons concern generated source files.

## Host polling follow-up

The first test synchronised before reading completion words, which could
mask delayed visibility. Added bounded host polling after one non-blocking
stream query and before synchronisation. The managed arrays are read only
after synchronisation. Rebuilt with
`cmake --build build-win/unit-strata --target gpucc_elementwise_check -j1`.
build-win/fence-poll.log shows zero mismatches on both cards and exit 0.

## Paired compilation timings

On RTX 5060 Ti, timed compile_entries with batch_units=False and True for
gdn, gr, elementwise, nonfinite, routing, hy4, hy4_embed and ncx, mapped
I/O enabled. Each invocation used a fresh output directory and one GPUCC
process. Alternated order, excluded one warm-up per mode and measured
three pairs with time.perf_counter. Median wall time fell from 1.912 s to
1.725 s (9.8%). All eight runs matched the 40 reference files byte for
byte. See build-win/fence-paired.log. A separate NVCC build ran throughout.
This is a small local sample of the existing batch option, not an end-to-end
Strata build measurement or a speedup attributed to the new fences.

## Review, limits and next checks

Reviewed the interrupted run by test number and artifact contents.
Rejected a clean rebuild to preserve completed work. No changes to QA
policy. The self-review skill was absent from the listed skill roots,
so review was manual. The query can already report a finished stream.
Overlap with a running kernel and full-model inference remain unverified. The separate
hy-int build uses the earlier ce-test compiler alongside MSVC and NVCC.
Check its final link and device enumeration independently. Do not infer
the cause of the Windows restart from the compilation logs.
