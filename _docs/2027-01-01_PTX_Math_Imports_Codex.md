# Per-module PTX maths imports

## Request and decision

Continue GPUCC development after dc13d18. Reduce unnecessary dependencies
in parallel CUDA compilation without substituting approximate operations.
CLAUDE-FABLE-5.md was absent. The PC MILSPEC and start gate apply.

## Implementation

src/gpu_ptx_emit.cuh records a bit per imported function in the existing
per-function slice. src/ptx.cu unions those masks over just the current
module and emits the declarations in stable order. This avoids parsing
PTX again on the CPU or synchronising emitters with a shared atomic.
docs/cuda.md records the link contract. tests/ptx_invalid.cmake covers
repeated imports across kernels, an empty set and three separate units
with all seven supported symbols in one batch.

## Verification

* ctest --test-dir build-win/unit-wave -R 'ptx_|strict_host' -j1
  --output-on-failure passed 18/18 in 134.83 seconds. See
  build-win/math-deps/ctest.log. git diff --check passed.

* Saved the release executable as build-win/math-deps/baseline.exe and
  ran ninja -C build-win/unit-wave -j1 gpucc. Build passed with the
  existing ptxas stack-size warning.
* The new CMake fixture failed on the baseline with unwanted log1pf and
  rsqrtf imports. It passed on the new binary. ptxas -arch=sm_120 accepted
  imports_batch/imports_none.ptx without a device library.
* Replayed scripts/strata_entries.py using the eight groups and arguments
  from build-win/unit-strata/build.ninja with separate old/new directories
  under build-win/math-deps/GPU-41ca9d79 and GPU-984100e8. Both cards
  produced 31 declarations before and 12 after. Compared 40 files per
  GPU. All non-PTX files were byte identical. PTX was byte identical after
  removing only external maths declarations. The declarations exactly
  matched the distinct emitted calls in each new module.

## Review and limits

The NCX module still calls tanhf. Silently replacing that call with an
approximation would invalidate parity. No compile-time gain is claimed.
ninja -C build-win/unit-strata -t graph strata still shows 107 MSVC and
103 NVCC compiler edges. Next evaluate device linking for the remaining
maths wrappers against the NVCC reference. No changes to the public tag.
