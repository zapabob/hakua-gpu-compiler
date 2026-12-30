# GPU C++ overload candidate lookup

## Requirement and evidence

Reduce serial work on CUDA cores for C++ translation while preserving
the selected overload and generated object. Followed the same gate and
missing canonical prompt fallback as the parallel macro milestone.
Baseline a657a03. GPUCC_TRACE on cpp_ranges.cpp showed a single parser
block and about 10 ms of C backend declaration work out of about 491 ms
reported by the combined Decl counter. The C++ parser repeatedly searched
all earlier functions even when their names differed.

## Changes

src/gpu_cpp_lower.cuh uses the lexer hash to select one of 64 bitmaps
of 256 possible declarations per parser. This costs 2 KiB per worker.
Set bits enumerate potential matches in source order. Spelling, scope,
parameter and overload checks remain authoritative. src/gpu_cpp_classes.inl
indexes implicit special members and src/gpu_cpp_templates.inl rolls back
discarded specialisations. docs/cpp.md describes the lookup.
tests/cpp_subset.cmake adds colliding names, multiple bitmap words, a
late overload and a duplicate declaration that must be rejected.

## Commands and measurements

```powershell
cmake --build build-win --target gpucc -j1
ctest --test-dir build-win -V
```

Replayed the three-language --next sequence from the parallel macro
log. Local build-win/{par,idx}{86,120}common.log. Median over nine warm
cpp_ranges.cpp jobs, in milliseconds.

| GPU | Decl before | Decl after | Wall before | Wall after |
| --- | ---: | ---: | ---: | ---: |
| RTX 3080 | 489.15 | 393.78 | 600.05 | 507.09 |
| RTX 5060 Ti | 269.91 | 221.79 | 358.02 | 311.90 |

All six before/after output pairs matched by SHA-256. Also compiled
tests/cpp_{diamond,ranges,dispatch,templates,lifetime,classes,library,flow,heap,subset}.cpp
with --cxx-backend=gpu --profile -c --batch-size 3 --outdir on SM 120.
All ten objects matched the unpacked v0.2.0 compiler byte for byte
across four waves. See build-win/batch-{base,index}-index.log.
The two builds each reported 412 functions and 32455 tokens.

## Review and limits

build-win/func-index-build.log records the existing ptxas stack warning.
build-win/idx-all.log records 31/31 passes in 303.43 seconds including
the collision test, template rollback, C99 torture, Zstd and SQLite.
Manual milestone review checked all three function insertion paths and
the rollback path. Kept exact comparisons to avoid misrouting calls on
hash collisions. No global policy changes. A lookup can still scan a full
bucket. More dependent templates still use ordered GPU parsing. Measure
that stage on larger projects before extrapolating any speedup.
