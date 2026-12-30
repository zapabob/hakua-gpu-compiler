# Parallel preprocessing of short source intervals

## Requirement and evidence

Reduce C, C++ and CUDA preprocessing latency while preserving emitted bytes.
Baseline 9cc8edd, Windows x64 Release, CUDA 13.5, Strata g246 bcf47328d.
On RTX 3080 the split input took 243.52 ms in preprocessing out of 268.38 ms
for a warm compile. GPUCC_TRACE showed repeated scans during classification,
counting and emission of source between preprocessor directives.

## Implementation and trade-offs

In src/gpu_preprocess.cuh schedule independent single-thread blocks for
divergent scans up to 128 intervals per SM. This spreads small grids over
more SMs at the cost of unused lanes. Larger grids retain 256-thread blocks.
Keep up to eight subchunks per interval during counting. Copy them after
the exclusive scan, with an exact rescan for longer lists. Above 65536
intervals skip caching to bound additional device allocation at 8 MiB.
No macro expansion rules or floating-point options changed.

tests/gpu_sequence.cmake checks 1, 7, 8, 9 and 32 heavy macro invocations,
an extra 65600 directives and equivalent plain PTX. scripts/bench_frontend.py
and docs/benchmarks.md add the split translation unit and PP measurement.

## Commands and local evidence

Run from the VS x64 environment. Select each physical card with
CUDA_VISIBLE_DEVICES and swap binary order for the reverse measurement.

```powershell
cmake --build build-win --target gpucc -j1
ctest --test-dir build-win -V -j1
ctest --test-dir build-win -V -R "^(cpp_subset|cpp_vendor|win64_abi|gpu_sequence)$" -j1
cmake --build build-win/route246 --target gpucc_split_trace_check gpucc_trace_check gpucc_routing_check gpucc_strata_check -j1
uv run --no-project python scripts/bench_frontend.py build-win/gpucc-before-gap.exe build-win/gpucc.exe --engine C:/Dev/g246/engine --split-trace --directives build-win/seq_directives.c --rounds 4
```

Individual jobs used build-win/gapbench.py and gap-{86,120}-*-{old,new}.log.
One initial compile followed by five measured jobs using --next.
Median Wall_Total in ms, old to new. The split input selects k_route_count
and k_route_trace with --fp-strict. Both cards compiled the same PTX target.

| Input | RTX 3080 | RTX 5060 Ti |
| --- | --- | --- |
| split/src/kernels.cu | 268.38 to 164.87 | 191.61 to 120.11 |
| tests/c99_torture.c | 316.62 to 302.07 | 208.65 to 192.66 |
| tests/cpp_ranges.cpp | 505.47 to 490.82 | 307.58 to 302.82 |
| tests/ptx_kernels.cu | 94.93 to 94.34 | 72.80 to 73.72 |

Final per-input output bytes matched the baseline. The small CUDA fixture
was slightly slower on SM 120. Avoid generalising to full builds.
build-win/gap-resume-strata.log records 15 split and 10 routing cases per
device, zero trace errors and a 2112-byte manifest match.
build-win/gap-mix-120.log and gap-reverse-120.log each report 25 matching
outputs. Mixed wall times varied with concurrent work.
The corresponding gap-mix-86.log and gap-reverse-86.log each recorded
25 matching outputs. Warm round medians fell from 1090.18 to 954.65 ms
and from 1093.81 to 938.75 ms on SM 86. Use warm medians because the
first process overlapped the end of the host reference build.

## Review and limitations

The interrupted run stopped during cpp_subset after tests 1 through 28
passed. Ninja resumed from completed outputs. The expanded gpu_sequence
also passed separately on SM 120. build-win/gap-tests.log and
build-win/gap-resume-tests.log cover 31 distinct passing tests including
the updated sequence and tests 29 through 31. C99 passed 39/39.
Both SQLite runs returned 50005000. The generated executable took
1056.437 ms versus 259.631 ms for MSVC in the query test. This remains
a code generation performance gap independent of preprocessing latency.
Reviewed count bounds, cache lifetime,
overflow fallback and output parity manually. The canonical PC prompt and
self-review skill were unavailable. Applied the stricter MILSPEC and SOP
baseline without changing policy files.
Next profile C++ declaration processing and tune the grid threshold on
larger projects. Full language coverage and full Strata build speed remain open.
