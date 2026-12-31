# Combined Strata 0.20.1 build and RTX 3080 validation

## Requirement and scope
Exercise the GPUCC paths together after device recovery. Use the unmodified
engine from C:/Dev/g246 at 4ffaa533d5b9185999041b6af4d212081f706e57.
Keep the older dual246 binary and installed Strata untouched. The canonical
PC prompt was absent. Applied the stricter MILSPEC and start gate baseline.

## Implementation and review
Expanded tests/test_strata_entries.py to cover the seven groups in one
compiler invocation. Check strict math isolation and elementwise helper
selection across job boundaries. Documented the combined configuration in
docs/strata.md. No driver or Strata source changes. Selected a separate
build directory to avoid mixing engine revisions.

## Commands and evidence
Existing Release Ninja cache in build-win/nf246 with 86-real and 120-real,
shared CUDA runtime, unified families, portable flash_next, tests and split off.
From a VS x64 command prompt with the 5060 Ti first and 3080 second:

```bat
cmake -S C:/Dev/g246/engine -B build-win/nf246 -DCMAKE_PROJECT_strata_INCLUDE=C:/Dev/gpucc/scripts/StrataWithGPUIR.cmake -DGPUIR_RUN=D:/GPUIR-temp/strata-1798619098673719900 -DGPUIR_SM=120 -DGPUCC_STRATA_ENTRIES=ON -DGPUCC_STRATA_GDN=ON -DGPUCC_STRATA_GR=ON -DGPUCC_STRATA_S2=ON -DGPUCC_STRATA_NORM=ON -DGPUCC_STRATA_ELEMENTWISE=ON -DGPUCC_STRATA_ROUTING=ON -DGPUCC_STRATA_NONFINITE=ON
cmake --build build-win/nf246 --target gpuir_strata_helper gpucc_generate_nonfinite gpucc_strata_check -j1
cmake --build build-win/nf246 --target strata -j3 -- -k 0
ctest --test-dir build-win -j1 --output-on-failure
```

Configuration and generation succeeded (build-win/nf-all-config.log,
build-win/nf-all-generate.log). Reader matched 2112 bytes. GPUIR verification
passed and staged the SM120 helper. Get-FileHash matched the directory
cdf030f289a5ffb9811861793200d6af67fb5000ab723c5068b1def77810bc96.
Counted PTX entries under gpucc-entries for elementwise 8, GDN 5, GR 5,
Hy4 2, NCX 5, nonfinite 1 and routing 3.

With GPUCC_TEST_COMPILER pointing to build-win/gpucc.exe and only the
RTX 3080 visible, uv run --offline --no-project --with pytest python -m
pytest tests/test_strata_entries.py -q passed 8/8. git diff --check passed.

GPUCC CTest passed 31/31 in 287.20 seconds (build-win/nf-regression.log).
Both devices still reported ConfigManagerErrorCode 0 after testing.

## Remaining verification
By 19:45 JST build-win/nf-unified.log reached 233/249. NVCC failed on
the Hy4 host file and three Ling32 files. ptxas rejected NVCC output
for iq_kernels. The separate hy4.kernels.cu compilation succeeded.
The external checkout changed during the build (Glimmer ec487daa4 and
the project version changed to 0.20.2). No release binary of Strata
is derived from this build. Check final link
and device enumeration separately. Staging a helper does not demonstrate
runtime selection. Whole-model inference and a fully GPU-native build
remain unverified. NVCC and MSVC compile the remaining sources.
