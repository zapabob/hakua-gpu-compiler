# Block-uniform CUDA branches and scatter completion

## Requirement and design

Compile the two Strata row scatter kernels with completion counters on
the GPU. The canonical prompt remained absent. Applied the stricter
MILSPEC and SOP baseline. Both kernels guard a block barrier with
comparisons of pointer arguments against nullptr. All lanes receive
identical pointer values at launch. This reasoning does not cover the
contents of the referenced storage or a pointer advanced by a thread.

## Changes

- src/gpu_ptx_emit.cuh tracks pointer advances and enclosing loops or
  unproven branches. Recognise simple null comparisons joined by logical
  AND and OR. Reject direct barriers following a possible kernel exit.
  Keep the existing, separate vote restrictions.
- scripts/strata_entries.py adds scatter_rows_and_signal_kernel and
  scatter_rows_and_signal_fixed_kernel under GPUCC_STRATA_MAPPED_IO.
  Updated docs/cuda.md and docs/strata.md.
- tests/ptx_invalid.cmake checks thread-dependent guards, loops, nested
  divergence, advanced pointers and early returns. tests/ptx_kernels.cu
  and tests/ptx_driver.cpp exercise both sides of a conditional barrier
  by reading another warp's output with all four pointer combinations.
- tests/test_strata_entries.py checks the selection boundary.
  tests/strata_elementwise.cu compares original APIs, NVCC kernels and
  CPU row expectations for ten cases. Check destination guards, both
  mapped signals and the block counters after stream synchronisation.

## Evidence

~~~text
cmake --build build-win/unit-wave --target gpucc ptx_driver -j1
ctest --test-dir build-win/unit-wave -R "ptx_" -j1 --output-on-failure
cmake --build build-win/unit-strata --target gpucc_elementwise_check gpucc_entries_86_check gpucc_entries_120_check -j1
uv run --offline --no-project --with pytest python -m pytest tests/test_strata_entries.py -q
ctest --test-dir build-win/unit-wave -R "ptx_emit_|ptx_assemble_|ptx_execute_|ptx_host_" -j1 --output-on-failure
~~~

build-win/scatter-tests.log passed 17/17. build-win/scatter-python.log
passed 17/17. build-win/scatter-integrated.log reported zero signal,
counter and guard mismatches on RTX 5060 Ti and RTX 3080. Counted 17
elementwise kernels and 42 visible entries in the eight selected modules.
build-win/scatter-first.ptx includes bar.sync, atomic add and system fences.

## Review and limits

Do not infer publication timing from a post-synchronisation check. The
guard analysis is deliberately conservative and does not prove general
interprocedural uniformity. Callers must still ensure all threads reach
barriers in separately compiled helpers.

The separate hybrid hy-int build exited 1 in ncx-recheck.log. NVCC's
cicc reported 0xC0000005 before SM 86 PTX was written. No failed object
remained. Preserved intermediates, checked the old job had ended, and
verified the other Ninja process targeted a separate checkout. Started
a new -j1 build with inherited process affinity 0x500 and process-local
NVCC_APPEND_FLAGS for --keep --keep-dir build-win/hy-embed/ncx-affine
(absolute path). Optimisation and architecture settings are unchanged.
Inspect ncx-affine.log and the live build before any further action.
No causal link between affinity and compiler failures is established.

## Final regression and build

build-win/scatter-block.log passed 12/12 with the added two-warp fixture.
The complementary CTest selection (-E ptx_) passed 13/14 on its first run.
The numerical and lifetime comparisons in cpp_subset passed but a negative
test failed during cudaSetDevice with CUDA error 46. After the test exited,
the full cpp_subset recheck pinned to RTX 5060 Ti passed in 280.49 s.
See build-win/scatter-host-regression.log and scatter-cpp-recheck.log.
All 31 cases have passed across these runs. The device availability issue
remains unexplained. git diff --check passed.

The CPU-affinity-limited NVCC build exited 0. Both NCX cubins were saved.
The 33-entry executable passed --version, --help and --list-devices.
Saved the executable, cache and Ninja file in build-win/hy-embed/baseline33
and checked the copied executable against its original SHA-256
AAC26B8A5EB10E31B35E41FBC9A1F02C3BD0530315A284F1C0BE8A8D8A74B35A.

~~~text
cmake -S C:/Dev/g246/engine -B build-win/hy-int -DGPUCC_EXECUTABLE=C:/Dev/gpucc/build-win/unit-wave/gpucc.exe -DGPUCC_STRATA_MAPPED_IO=ON -DGPUCC_STRATA_BATCH_UNITS=ON
cmake --build build-win/hy-int --target strata -j1
build-win/hy-int/strata.exe --version
build-win/hy-int/strata.exe --help
build-win/hy-int/strata.exe --list-devices
~~~

build-win/hy-embed/build42.log exited 0 with GPUCC_TRACE enabled.
The updated build includes GPUCC's bundled Zstd decoder batch, S2 and
normalisation modules, plus the eight PTX groups. All 40 files under
hy-int/gpucc-entries matched unit-strata/gpucc-entries byte for byte.
The final strata.exe is 272029696 bytes, SHA-256
66e615935c1e99fccf5e928ed20ccc47fcf1fee288afeed7b45b6d1d7f4e28bd.
The three commands exited 0 and reported Strata 0.20.2, RTX 3080 sm_86
and RTX 5060 Ti sm_120. See build-win/hy-embed/final42-*.log.
This is an incremental hybrid MSVC/NVCC/GPUCC build. No installed
executable was replaced. Full-model inference remains unverified.
