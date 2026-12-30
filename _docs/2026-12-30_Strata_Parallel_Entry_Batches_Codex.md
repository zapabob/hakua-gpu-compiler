# Parallel Strata entry generation

## Requirement and decisions

Reduce CUDA start-up and expose independent kernel definitions to the
GPU concurrently while retaining byte-identical outputs. Baseline a588df5,
Strata g246 at 3c8f09b44, existing dual246 Ninja configuration. The
canonical CLAUDE-FABLE-5.md was absent. Applied the stricter AGENTS,
milspec-codex-standard, common, implementation start, skill selection,
security, application, C/C++ and Python SOPs and Windows design context.
Three other Strata Ninja jobs were active. Only the isolated GPUCC tree
was built with one host job.

## Implementation

- PERF-1. scripts/StrataGPUCC.cmake collects enabled groups under one
  Ninja command. scripts/strata_entries.py buckets matching flags and
  include roots. GDN and GR enter the same parallel GPUCC wave. Hy4
  and NCX retain their own selectors and architectures via --next.
  All PTX is compiled into a fresh directory. Validate every wrapper
  before publishing and retain timestamps on unchanged output.
- QA-1. tests/test_strata_entries.py checks option isolation, same-name
  kernels from two TUs and preservation of prior outputs on a later
  invalid module. docs/strata.md describes rebuild scope.
- QA-2. tests/strata_entries.cu selects a matching device and checks
  launch status. The previous sm_120 check failed at ids[0] with both
  cards visible. Restricting it to device 1 passed with the unchanged
  executable. Added GPUCC_TEST_SM in CMake to remove the ordinal assumption.

## Measurement and verification

Used Python perf_counter around four sequential uv subprocesses versus
one combined invocation, excluding file comparisons. Both modes used
the updated script with warm output directories. Order was combined,
separate, separate, combined, combined, separate. Times in seconds

| Mode | 1 | 2 | 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| Four processes | 8.6833 | 10.7291 | 8.6843 | 8.6843 |
| One process | 3.5965 | 3.6819 | 3.6636 | 3.6636 |

PERF-1 measured 2.37x for this generation stage. The initial old-script
run took 9.87 s and was excluded. All 20 outputs in
build-win/parallel-entries/{separate,combined} matched the existing
dual246/gpucc-entries bytes and subsequent CMake outputs by SHA-256.
To reproduce, use the strata_entries.py command from Ninja's build.ninja
with all four groups enabled. For separate runs split at each --also
and repeat the executable and --include arguments per group.

~~~powershell
$env:GPUCC_TEST_COMPILER=(Resolve-Path build-win/gpucc.exe).Path
uv run --offline --no-project --with pytest python -m pytest -q tests/test_strata_entries.py
cmake -S C:/Dev/g246/engine -B build-win/dual246
cmake --build build-win/dual246 --target gpucc_gr_check gpucc_gdn_check gpucc_entries_86_check gpucc_entries_120_check -j1
cmake --build build-win/dual246 --target gpucc_generate_gr gpucc_generate_gdn gpucc_generate_hy4 gpucc_generate_ncx -j1
~~~

QA-1 passed 6/6. QA-2 build-win/batch-check.log records the initial
failure. build-win/batch-verified.log records zero mismatches on the
RTX 3080 and 5060 Ti for the applicable comparisons. With only device
0 visible the sm_120 binary now exits 1 with a missing-device diagnostic.
build-win/batch-noop.log records no work on a repeated generation.

## Review and limits

Manual review after the failed check and milestone because the local
self-review skill was absent. Rejected forcing device 1 or weakening the
probe. No shared policy changes. Any changed group now reruns generation
for all enabled groups. An I/O failure during publication can still
leave partial writes. Concurrent builds affect wall time. These results
do not establish whole-engine build speed, GPU utilisation, full language
coverage or inference parity. Next measure clean and incremental full
builds separately and profile remaining compiler stages.
