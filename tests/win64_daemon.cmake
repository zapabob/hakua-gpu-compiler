# Verify Windows resident CUDA daemon (--daemon / --client / gpucc-client)
# across C, C++, and CUDA inputs with byte-identical PTX and executable parity.
include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")

string(RANDOM LENGTH 8 ALPHABET 0123456789abcdef pipe_suffix)
set(pipe_name "gpucc_test_${pipe_suffix}")
set(work "${CMAKE_CURRENT_BINARY_DIR}/daemon-test-${pipe_suffix}")
file(MAKE_DIRECTORY "${work}")

# 1. Compile C via gpucc-client (auto-spawns resident daemon)
run(0 "${client}" --daemon-sock "${pipe_name}" "${src}/win64_min.c" -o "${work}/min_daemon.exe")
run(42 "${work}/min_daemon.exe")

# 2. Compile C++ via gpucc-client against the already-warm daemon
run(0 "${client}" --daemon-sock "${pipe_name}" --cxx-backend=gpu -c "${src}/cpp_subset.cpp" -o "${work}/subset_daemon.obj")
if(NOT EXISTS "${work}/subset_daemon.obj")
  message(FATAL_ERROR "Daemon C++ object missing")
endif()

# 3. Compile CUDA PTX via gpucc-client and compare byte-for-byte with direct compile
run(0 "${client}" --daemon-sock "${pipe_name}" --device-entry=reverse_blocks -arch=sm_86 "${src}/ptx_kernels.cu" -o "${work}/reverse_daemon.ptx")
run(0 "${compiler}" --no-daemon --device-entry=reverse_blocks -arch=sm_86 "${src}/ptx_kernels.cu" -o "${work}/reverse_direct.ptx")
file(SHA256 "${work}/reverse_daemon.ptx" hash_daemon)
file(SHA256 "${work}/reverse_direct.ptx" hash_direct)
if(NOT hash_daemon STREQUAL hash_direct)
  message(FATAL_ERROR "PTX mismatch between daemon (${hash_daemon}) and direct (${hash_direct})")
endif()

# 4. Also verify --client flag on gpucc.exe itself and --next sequence via daemon
run(0 "${compiler}" --client --daemon-sock "${pipe_name}"
    -c "${src}/win64_min.c" -o "${work}/seq_c.obj"
    --next --device-entry=reverse_blocks -arch=sm_120 "${src}/ptx_kernels.cu" -o "${work}/seq_120.ptx")
if(NOT EXISTS "${work}/seq_c.obj" OR NOT EXISTS "${work}/seq_120.ptx")
  message(FATAL_ERROR "Daemon --next outputs missing")
endif()

# 5. Stop daemon cleanly
run(0 "${client}" --daemon-sock "${pipe_name}" --daemon-stop)
file(REMOVE_RECURSE "${work}")
message(STATUS "Windows CUDA daemon & thin client passed (C, C++, CUDA PTX byte-identical, --next, stop)")
