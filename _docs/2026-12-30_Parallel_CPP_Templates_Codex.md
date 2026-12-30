# Parallel function template bodies

## Requirement and diagnosis

Speed up native C++ compilation on CUDA without changing accepted code or
overload visibility. Baseline 955394c on Windows x64, CUDA 13.5 Release.
In a cold RTX 3080 ranges run, Decl included 423.29 ms of work while
the downstream C declaration pass itself took 9.76 ms. One ordered parser
handled the header definitions and repeated scalar specialisations.

## Implementation

src/gpu_cpp_lower.cuh and src/cpp.cu collect one-type template candidates
in the existing GPU token index. Independent workers parse each scalar
specialisation. The TU parser checks signatures and duplicate declarations
in source order and looks up successful bodies by token position and type.
Reject reuse for shared state, dependent calls and extra pointer types.
If the extra workers exceed the remaining 256 parser slots, use the ordered
path for the whole wave. This avoids choosing a subset by atomic arrival time.
No host compiler fallback was introduced.

tests/cpp_subset.cmake exercises the same names with different definitions
in two TUs, calls through another template and duplicate diagnostics.
The first new test exposed an existing unknown-name error at token 35 on
the baseline. The explicit call parser only recognised concrete type keywords.
It now accepts the enclosing type parameter in twice<T>(x).
tests/gpu_sequence.cmake compares five ordered objects to a single speculative
compile. docs/cpp.md documents scope and fallback.

## Verification

Run from the project in a VS x64 shell. Use CUDA_VISIBLE_DEVICES for each
card and run the local benchmark with the matching architecture label.

```powershell
cmake --build build-win --target gpucc -j1
ctest --test-dir build-win -V -R "^(cpp_subset|cpp_vendor|gpu_sequence)$" -j1
uv run --no-project python build-win/cpprt-bench.py 86
uv run --no-project python build-win/cpprt-bench.py 120
```

build-win/cpprt-tests.log shows all three tests passed. After adding the
five-input case, ran gpu_sequence.cmake separately in build-win/cpprt-seq120
on SM 120 with exit 0. build-win/cpprt-budget.log confirms no speculative
workers for the oversized batch. All five objects matched SHA-256
39E6D6C025AB401EBBD03A1C4AC796124BD5EA305253626ACE54FEE8E2B14055.

build-win/cpprt-measure-86.log and cpprt-measure-120.log summarise two
processes per version in ABBA order. Each process compiled one input five
times using --profile -c and --next. All 120 non-empty objects matched their
per-device, per-input baseline including warm-ups. Median Wall_Total in ms
across the eight warm jobs per version, from the individual cpprt-*.log files

| Fixture | SM 86 before / after | SM 120 before / after |
| --- | --- | --- |
| cpp_ranges | 493.165 / 309.840 | 300.830 / 198.975 |
| cpp_templates | 320.645 / 321.960 | 208.090 / 207.255 |
| cpp_dispatch | 225.025 / 224.705 | 150.620 / 150.515 |

Ranges used 52 of 56 prepared bodies. The other fixtures reused none and
changed by less than 0.5 percent. Next investigate independent templates
with two parameters and reduce unnecessary candidate work.

## Review and limits

Manually checked token bounds, candidate overflow, parser arena lifetime and
cross-TU isolation after the initial test failure. The canonical prompt and
self-review skill remain absent. Applied the stricter MILSPEC and SOP baseline.
No changes to policy files. PTXAS still reports an indeterminate stack size
for the recursive parser. Speculative workers can add cost on dependent code.
This change covers the scalar function template subset. General C++ ABI,
arbitrary vendor headers and the complete Strata build remain open.
