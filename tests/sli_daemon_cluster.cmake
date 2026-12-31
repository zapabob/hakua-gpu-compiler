# Verify Resident Heterogeneous Multi-GPU SLI Daemon Cluster (--multi-gpu --client)
# Spawns per-GPU resident daemons (RTX 3080 SM 86 + RTX 5060 Ti SM 120) and runs
# warm parallel C + C++ + CUDA compilation with byte-exact PTX verification.
include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")

string(RANDOM LENGTH 8 ALPHABET 0123456789abcdef run_id)
set(pipe_base "gpucc_sli_${run_id}")
set(work "${CMAKE_CURRENT_BINARY_DIR}/sli-daemon-${run_id}")
file(MAKE_DIRECTORY "${work}")

# 1. Cold round: auto-spawns per-GPU daemons on GPU 0 and GPU 1 in parallel
run(0 "${compiler}" --multi-gpu --client --daemon-sock "${pipe_base}" --profile
    -c "${src}/win64_min.c" -o "${work}/c1.obj"
    --next --cxx-backend=gpu -c "${src}/cpp_subset.cpp" -o "${work}/cpp1.obj"
    --next --device-entry=reverse_blocks -arch=sm_86 "${src}/ptx_kernels.cu" -o "${work}/p86_1.ptx"
    --next --device-entry=reverse_blocks -arch=sm_120 "${src}/ptx_kernels.cu" -o "${work}/p120_1.ptx")

# 2. Warm round: reuses both already-hot GPU daemons concurrently!
run(0 "${compiler}" --multi-gpu --client --daemon-sock "${pipe_base}" --profile
    -c "${src}/win64_min.c" -o "${work}/c2.obj"
    --next --cxx-backend=gpu -c "${src}/cpp_subset.cpp" -o "${work}/cpp2.obj"
    --next --device-entry=reverse_blocks -arch=sm_86 "${src}/ptx_kernels.cu" -o "${work}/p86_2.ptx"
    --next --device-entry=reverse_blocks -arch=sm_120 "${src}/ptx_kernels.cu" -o "${work}/p120_2.ptx")
message(STATUS "${log}")

# 3. Verify byte-identical PTX between cold and warm SLI daemon runs
file(SHA256 "${work}/p86_1.ptx" h1)
file(SHA256 "${work}/p86_2.ptx" h2)
file(SHA256 "${work}/p120_1.ptx" h3)
file(SHA256 "${work}/p120_2.ptx" h4)
if(NOT h1 STREQUAL h2 OR NOT h3 STREQUAL h4)
  message(FATAL_ERROR "SLI daemon PTX mismatch between cold and warm rounds")
endif()

# 4. Stop all per-GPU resident daemons cleanly
run(0 "${compiler}" --multi-gpu --daemon-stop --daemon-sock "${pipe_base}")
file(REMOVE_RECURSE "${work}")
message(STATUS "Resident Heterogeneous Multi-GPU SLI Daemon Cluster passed")
