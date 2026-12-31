# Strata sequence staging

## Requirement and decision
Reduce pinned memory during repeated Strata builds without changing output.
Canonical prompt missing. Applied the MILSPEC and implementation start gate baseline.
Retain daemon preallocation for unknown future requests. For parsed sequences
reserve zero PTX output slots, one for single-wave objects or two for overlap.
Windows byte comparison uses local VFS storage. Other sequence uploads grow
from a 1 MiB floor. Capture registration slot count by value for thread lifetime.

## Files and checks
src/main.cu, src/host_vfs.hpp, tests/test_sequence_vfs.py and docs/cuda.md.
Ran cmake --build build-win/unit-wave --target gpucc -j1 and pytest -q
tests/test_strata_entries.py tests/test_sequence_vfs.py with GPUCC_TEST_COMPILER.
Build succeeded, 24 passed, git diff --check passed. See build-win/seq-staging-*.log.
Compared scripts.strata_entries.compile_entries(batch_units=True) across
eight g246 modules with saved gpucc-seq-before.exe and updated gpucc.exe,
alternating order and discarding the warm-up pair. All 40 rendered files
matched unit-strata per successful run. Three paired medians in seconds
were 1.580 to 1.524 on 5060 Ti and 2.116 to 2.098 on 3080.

## Review and remaining checks
build-win/seq-bench.log records CUDA 715 on the next baseline 3080 run
at gpu_preprocess.cuh line 11713. Separate seq-bench-120.log completed.
No reliable speed claim from this small sample. seq-ctest.log stopped at
ptx_invalid after 14 passes. Repeat incomplete tests and isolate 715.
No change to installed binaries or QA policy. Existing hybrid hy-int/strata.exe
reported 0.20.2 with --version. Full GPUCC-only builds remain open.
