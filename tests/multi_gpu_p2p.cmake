# Verify Heterogeneous Multi-GPU SLI (--multi-gpu / --sli) & CUDA P2P (--p2p-info / --p2p-test)
include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")

string(RANDOM LENGTH 8 ALPHABET 0123456789abcdef run_id)
set(work "${CMAKE_CURRENT_BINARY_DIR}/multigpu-${run_id}")
file(MAKE_DIRECTORY "${work}/sli_out" "${work}/single_out")

# 1. Probe heterogeneous GPU topology & P2P matrix
run(0 "${compiler}" --p2p-info)
if(NOT log MATCHES "gpucc Heterogeneous Multi-GPU SLI & P2P Topology")
  message(FATAL_ERROR "Missing topology header: ${log}")
endif()
message(STATUS "${log}")

# 2. Run live cross-GPU P2P / Pinned-Staged SLI transfer & bit-exact kernel verification
run(0 "${compiler}" --p2p-test)
if(log MATCHES "FAIL")
  message(FATAL_ERROR "P2P self-test failed: ${log}")
endif()
message(STATUS "${log}")

# 3. Heterogeneous Multi-GPU SLI --next job fan-out across C, C++, and CUDA
run(0 "${compiler}" --multi-gpu --profile
    -c "${src}/win64_min.c" -o "${work}/sli_min.obj"
    --next --cxx-backend=gpu -c "${src}/cpp_subset.cpp" -o "${work}/sli_cpp.obj"
    --next --device-entry=reverse_blocks -arch=sm_86 "${src}/ptx_kernels.cu" -o "${work}/sli_86.ptx"
    --next --device-entry=reverse_blocks -arch=sm_120 "${src}/ptx_kernels.cu" -o "${work}/sli_120.ptx")

# Compare SLI-generated PTX byte-for-byte with single-GPU PTX
run(0 "${compiler}" --no-daemon --device-entry=reverse_blocks -arch=sm_86 "${src}/ptx_kernels.cu" -o "${work}/ref_86.ptx")
run(0 "${compiler}" --no-daemon --device-entry=reverse_blocks -arch=sm_120 "${src}/ptx_kernels.cu" -o "${work}/ref_120.ptx")
file(SHA256 "${work}/sli_86.ptx" h_sli_86)
file(SHA256 "${work}/ref_86.ptx" h_ref_86)
file(SHA256 "${work}/sli_120.ptx" h_sli_120)
file(SHA256 "${work}/ref_120.ptx" h_ref_120)
if(NOT h_sli_86 STREQUAL h_ref_86 OR NOT h_sli_120 STREQUAL h_ref_120)
  message(FATAL_ERROR "Multi-GPU SLI PTX mismatch")
endif()

# Link and execute the SLI-compiled C object
run(0 link /nologo /subsystem:console /defaultlib:libcmt "${work}/sli_min.obj" "/out:${work}/sli_min.exe")
run(42 "${work}/sli_min.exe")

# 4. Heterogeneous Multi-GPU SLI --outdir multi-file C batch
run(0 "${compiler}" --sli --profile -c --outdir "${work}/sli_out"
    "${src}/win64_min.c" "${src}/win64_math.c")
if(NOT EXISTS "${work}/sli_out/win64_min.obj" OR NOT EXISTS "${work}/sli_out/win64_math.obj")
  message(FATAL_ERROR "Multi-GPU SLI --outdir objects missing")
endif()

file(REMOVE_RECURSE "${work}")
message(STATUS "Heterogeneous Multi-GPU SLI & CUDA P2P passed (topology, P2P bit-exact, C+C++ +CUDA fan-out)")
