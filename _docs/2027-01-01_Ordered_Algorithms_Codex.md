# GPUCC C++ and CUDA scalar range algorithms

## Request and scope
Continue GPUCC independently of GPUIR. The required prompt was absent.
Applied the implementation start gate, MILSPEC, C++ and Strata preservation
rules. Used the nested grid calculation in g246/engine/src/kernels/cuda/
verify_kernels.cu as a test case. No edits to Strata or GPUIR.

## Changes
include/cpp/algorithm adds value templates for min, max and clamp.
src/gpu_ptx_emit.cuh accepts qualified calls in launch shapes and device
expressions. Use ordered comparisons and explicit NaN bit selection for
floating operands. See docs/cpp.md and docs/cuda.md for limitations.
Tests cover C++ templates (tests/cpp_ranges.cpp), device and host launch
generation (tests/ptx_kernels.cu, tests/ptx_driver.cpp), and mixed-type
rejection (tests/ptx_invalid.cmake).

## Checks and review
Built with cmake --build build-win/unit-wave --target gpucc -j1.
Initial CTest failed because shape() looked up std as a local variable.
An isolated parenthesised probe then exposed canonicalisation of a NaN
in clamp at output 9. Preserved the raw input instead of weakening the
comparison. Windows blocked relinking a running test executable. Checked
a separate link first, then relinked gpucc.exe after CTest exited.

- GPUCC --cxx-backend=gpu -c tests/cpp_ranges.cpp and the MSVC C++20
  reference with tests/cpp_ranges_host.cpp passed 129 range and 1572 bit
  cases (build-win/unit-wave/new_alg_compare.exe).
- build-win/alg86.log and alg120.log passed 12 raw word and 4 grid checks
  each. The original ptx_invalid test passed including mixed-type rejection.
  Final gpucc.exe rejected alg-bad.cu with code 1. alg-wide.cu compiled and
  assembled with ptxas -arch=sm_86 for double, signed and unsigned 64-bit.
- ninja -C build-win/unit-strata -j1 gpucc_generate_elementwise regenerated
  the Strata batch. SHA-256 comparison with hy-int/gpucc-entries matched
  40 files (build-win/alg-compared.txt).
- Final ctest --test-dir build-win/unit-wave -R 'ptx_(emit|execute|assemble|host)|gpu_sequence'
  passed 13/13 in 100.29 seconds including both generated host wrappers
  (build-win/alg-final.log).

## Remaining work
The 64-bit probe was assembly only. No reference-returning STL overloads,
vendor header support or general MSVC C++ ABI was added. The hybrid graph
still requires 108 MSVC C++ and 108 NVCC compilation edges. Candidate for
the next ABI and header tests is native_qsa_indexer_defaults.cpp. No
engine installation, full-model inference, commit or release.
