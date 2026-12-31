# Independent GPU parser workers under VRAM pressure

## Requirement and cause
Preserve CUDA parallelism while other applications use VRAM. In
build-win/ce-final.log both C++ failures were resolved after staging
headers, but win64_abi reported a 2048-job parser queue falling to one
lane per warp and 864 workers. The old sizing loop reduced lane count
until a whole grid fit, then ignored the soft budget at one lane.
The canonical PC prompt was absent. Applied the stricter SOP baseline.

## Implementation
src/arch_d.cu sizes the allocation and launch with the same complete-block
calculation. Keep the dynamic queue and existing minimum scratch allocation,
reserve warp flexibility for split functions, and allow an optional
GPUCC_PARSE_MAX_WORKERS ceiling. docs/benchmarks.md describes the setting.
tests/win64.cmake now also constrains the grid to 263 slots and checks
16 blocks, 32 warps, 8 lanes, 256 workers and 2048 jobs. The MSVC driver
calls all 2048 compiled functions. No distribution assertions were relaxed.

## Verification
Ran cmake --build build-win/ce-test --target gpucc -j2 and ctest
--test-dir build-win/ce-test -R "^win64_abi$" --output-on-failure.
Passed in 16.57 s (build-win/ce-lane-test.log). Separately from
build-win/ce-test/abi86 with only the RTX 3080 visible:

```bat
cmake -Dcompiler=C:/Dev/gpucc/build-win/ce-test/gpucc.exe -Dzstd=C:/Dev/u20/engine/third_party/zstd-dec -Dsqlite=C:/Dev/gpucc/build -P C:/Dev/gpucc/tests/win64.cmake
```

abi.log recorded 39/39 C99 checks, 128/128 Zstd matches and 262144
bytes of Strata frame tests. SQLite returned 50005000 on both binaries.
Execution of generated code remains slower here. GPUCC and MSVC took
19.913 and 7.354 ms for the Zstd loop, 1685.690 and 385.564 ms for
SQLite respectively. These measurements do not establish compiler speed.

Final build passed the other 30 tests in 232.31 seconds using ctest
--test-dir build-win/ce-test -E "^win64_abi$" -j1 --output-on-failure
(build-win/ce-other.log). Together with the Win64 run this covers all
31 tests. git diff --check passed.

Under build-win/ce-test/abi86 on the RTX 3080, GPUCC_TRACE=1 and
GPUCC_PARSE_MAX_WORKERS=1800, alternated GPUCC_PARSE_LPW=1 and 4 for
four pairs of ../gpucc.exe -c lane_queue.c -o bench-L-I.obj. The first
pair was warmup. Logs bench-L-I.log show 1632 versus 1800 workers.
ParseIR times were 6.22, 6.16, 5.92 versus 5.92, 6.15, 5.66 ms.
Median 6.16 versus 5.92 ms. Linked all eight objects separately with
lane_driver.obj via link.exe and all returned zero. Concurrent Strata
compilation and the small sample preclude a general speed claim.

## Limits and next action
Dynamic VRAM availability can still change after planning. The cap does
not include other compiler arenas or guarantee a successful allocation.
Measure throughput separately with stable device load.
