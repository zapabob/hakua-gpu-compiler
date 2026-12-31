# CMake build tree header discovery

## Requirement and cause
GPUCC needs the bundled C and C++ headers when built outside a direct
child of the source directory. In build-win/ce-test the initial run
passed 29/31 tests. gpu_sequence and cpp_subset failed on C++ STL input
(build-win/ce-full.log). The lookup in src/main.cu only tried ../include,
include next to the binary, then include under the working directory.
With GPUCC_INCLUDE_DIR set to the source include directory, a C job
followed by tests/cpp_ranges.cpp succeeded on RTX 3080.

## Changes and verification
CMakeLists.txt stages the bundled files via configure_file COPYONLY into
gpucc-include. src/main.cu checks this directory by the executable or
one level above after any explicit override. docs/cpp.md explains the
layout. tests/gpu_sequence.cmake checks representative header hashes.
Avoided embedding an absolute source path in the executable. The mandatory
PC prompt was unavailable and the stricter SOP baseline applied.

Cleared GPUCC_INCLUDE_DIR in the test process. Ran cmake --build
build-win/ce-test --target gpucc -j2 and ctest --test-dir build-win/ce-test
-j1 --output-on-failure. Compared all 27 source and staged files via
Get-FileHash with zero differences. git diff --check passed.

Both gpu_sequence and cpp_subset passed after staging (ce-final.log).
An independent Win64 queue failure led to the parser worker change.
See 2026-12-31_Parser_Workers_Codex.md for final 31-test coverage.

## Risks and next checks
Only Windows Ninja Release tested. Check multi-config and Linux separately.
Reconfigure after changing the header set. A deleted header may remain
in an existing build directory and needs a clean build to exclude it.
