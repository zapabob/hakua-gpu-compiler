# Windows GPU preprocessing reuse for consecutive jobs

## Requirement and findings
Reduce redundant work for C, C++ and CUDA in a single --next process.
GPUCC_TRACE showed that a repeated native_gdn_preprocess.cu input spent
83.42 ms rebuilding Pass0 on RTX 3080. The Windows CRT timestamp adapter
returns zero nanoseconds. Metadata alone cannot safely establish equality.
The PC prompt remains absent. Applied MILSPEC, the implementation start
gate and the security, C, C++ and Python guidance.

## Design
src/main.cu resolves the Windows include graph and reads the files again
for each job. It retains one packed upload by moving the previous local
buffer. The request key, input mapping and src/host_vfs.hpp comparison
must agree before reusing the device slab and Pass0. Check source bytes,
paths, file descriptors, forced includes, search directories and predefines.
The lookup table is derived from the ordered file records. Its capacity
is checked. Mismatches invalidate the preprocessing cache before upload.
Linux retains its previous metadata path. README.md explains the scope.

## Review and tests
The first tests/gpu_sequence.cmake run saw two hits instead of three
(build-win/vfs-sequence.log). Raw structure comparisons included padding
bytes. Compared the populated regions and ignored derived table padding.
The repeat passed with three hits and matching objects and PTX
(build-win/vfs-sequence2.log). A changed define produced the correct object.
tests/test_sequence_vfs.py overwrites a header after the first upload and
restores its modification time. The next job picked up the new same-size
contents. Only the third job reused the upload. Timestamp-only matching
was rejected. No changes to PC policies.

- cmake --build build-win/unit-wave --target gpucc -j1 passed.
- GPUCC_TEST_COMPILER set to the resulting executable, uv run --offline
  --no-project --with pytest python -m pytest tests/test_strata_entries.py
  tests/test_sequence_vfs.py -q passed 16/16 after adding a second case
  that creates a local header shadowing the one from the include directory.
- cmake --build build-win/unit-strata --target gpucc_entries_86_check
  gpucc_entries_120_check gpucc_strata_check gpucc_strata_bitexact_check
  -j1 passed (build-win/vfs-strata.log), including two runtime entry checks
  and zero S2 and RMSNorm mismatches on both GPUs.
- hy4_embed_check compared 49216/49216 values per device
  (build-win/vfs-full-targets.log).
- ctest --test-dir build-win/unit-wave -j1 --output-on-failure passed
  31/31 in 302.39 seconds (build-win/vfs-full-tests.log).
  git diff --check passed.

## Timings
One process per case and binary with eight repeated --profile jobs linked
by --next. Medians of the final seven Wall_Total values in milliseconds.
Compared gpucc-pre-vfs.exe and gpucc.exe in build-win/unit-wave. The C
fixture was int f(int x){return x+17;}, C++ used tests/cpp_ranges.cpp,
CUDA used --device-only --external-math on the g246 GDN source with the
engine include path. All 96 output objects or PTX files matched their
respective first baseline on the same device. See tmpzaqi8382 and
tmp68b4dhqx under build-win/unit-wave.

| GPU | C before / after | C++ before / after | CUDA before / after |
| --- | --- | --- | --- |
| RTX 3080 | 35.50 / 18.55 | 307.14 / 279.34 | 158.60 / 82.06 |
| RTX 5060 Ti | 39.10 / 22.90 | 195.57 / 173.73 | 112.77 / 59.07 |

With different inputs, compile_entries(batch_units=True) on eight Strata
groups on RTX 3080 in ABBA order three times measured 2190.045 and
2173.505 ms medians including startup. All 96 PTX files matched hy-int
(tmpjwgtzlhg). The difference is small relative to observed variability.

## Limits and follow-up
One additional host upload remains resident between jobs. Disk reads and
later GPU passes still run. The warm result does not predict independent
process startup or total build speed. The full engine build ran in parallel
with an older compiler. Linux and exceptionally large Windows PCH sets
need separate coverage. Check peak memory with larger mixed projects.
