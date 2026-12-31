# CUDA shared scalar, optional arguments and conditional row copy

## Scope and decisions

Continue compiling Strata CUDA sources on the GPU. The original
copy_rows_from_mapped_kernel uses a shared integer to distribute the
thread-zero decision after a block barrier. The host calls either omit
the wait arguments or supply a flag and a threshold. The canonical PC
prompt remained absent. Applied the stricter MILSPEC and SOP start gate.
Kept the new selection behind GPUCC_STRATA_MAPPED_IO.

## Changes

- src/gpu_ptx_emit.cuh allocates shared scalars using the static shared
  byte budget and emits shared loads and stores. Named pointers support
  equality with nullptr on either side. Kernel declarations can carry
  trailing zero defaults. Generated host calls can omit those parameters.
- scripts/strata_entries.py keeps defaults on the declaration and removes
  them from the definition and inline operand names. Updated docs/cuda.md
  and docs/strata.md. There are now 15 elementwise entries and 40 entries
  across the eight enabled modules in build-win/unit-strata/gpucc-entries.
- tests/ptx_driver.cpp and tests/ptx_kernels.cu exercise two blocks with
  explicit and default arguments. tests/ptx_invalid.cmake checks invalid
  defaults, comparisons and initialisation. tests/test_strata_entries.py
  checks the bridge. tests/strata_elementwise.cu checks hit counts 0, 1,
  3 and 4 with a ready wait flag or omitted arguments.

## Commands and evidence

~~~text
cmake --build build-win/unit-wave --target gpucc ptx_driver -j1
ctest --test-dir build-win/unit-wave -R "ptx_" -j1 --output-on-failure
ctest --test-dir build-win/unit-wave -R "^ptx_invalid$" -j1 --output-on-failure
cmake --build build-win/unit-strata --target gpucc_elementwise_check gpucc_entries_86_check gpucc_entries_120_check -j1
uv run --offline --no-project --with pytest python -m pytest tests/test_strata_entries.py tests/test_sequence_vfs.py -q
~~~

build-win/rows-integrated.log records zero mismatches on RTX 3080 and
RTX 5060 Ti against CPU expectations and NVCC, including padding and
zero-fill. build-win/rows-python.log records 21 passes. The initial
build-win/rows-tests.log records 16/17 passes. The mixed_2.cu reference
compile exited with CUDA 715, reported at gpu_struct_index.cuh:352.
Windows nvlddmkm events 13 and 153 at 22:36:25 recorded an illegal
instruction encoding and GPUID 700. No root cause was established.

Compiled mixed_2.cu with --fp-strict --device-entry=b and
CUDA_LAUNCH_BLOCKING=1 in an isolated directory once on each card.
Both matched the pre-existing ref_2.ptx bytes. The complete ptx_invalid
rerun pinned to RTX 5060 Ti passed in 102.06 seconds. See
build-win/rows-invalid-recheck.log. No driver reset or reboot.

## Review and remaining risks

Cross-checking CUDA_VISIBLE_DEVICES against nvidia-smi revealed that
the previous mapped I/O and 64-name timing samples used RTX 5060 Ti.
Corrected the model in both prior records. Added compiler model, SM
version and multiprocessor count to GPUCC_TRACE in src/main.cu and
tested the trace in tests/test_sequence_vfs.py. This distinguishes the
device performing compilation from the emitted PTX architecture.

After the trace change, build-win/rows-trace-python.log passed 21/21
and git diff --check passed. build-win/rows-paired.log contains eight
compiler traces per model, RTX 3080 sm_86 and RTX 5060 Ti sm_120.
Called compile_entries for eight original Strata modules with mapped I/O
enabled. Each of the 16 runs rendered 40 files byte-identical to the
unit-strata reference. Alternated batch_units=False and True and excluded
one warm-up per mode. Medians for three pairs were 24.610 s and 2.660 s
on RTX 3080, 4.453 s and 4.229 s on RTX 5060 Ti. Other work ran during
measurement and the sample variance was large. Recheck under controlled
load before making performance predictions.

The unrelated hybrid Strata build in hy-int stopped on NVCC-generated
ncx_kernels.compute_120.ptx assembly errors. The failed PTX was no
longer present. After verifying the previous build had stopped, the
object was absent and no compiler was running, resumed with -j1 and
process-local NVCC_APPEND_FLAGS set to --keep --keep-dir pointing at
build-win/hy-embed/ncx-keep. Check ncx-recheck.log before any further
action. There is no evidence that this failure and CUDA 715 share a cause.
