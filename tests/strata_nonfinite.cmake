# Run from the build directory. Only the reference driver gets the host
# block count. GPUCC must resolve the actual declaration in the include.
if(NOT DEFINED engine OR NOT sm MATCHES "^(86|120)$")
  message(FATAL_ERROR "Supply -Dengine=<Strata engine directory> and -Dsm=86 or 120")
endif()
file(READ "${engine}/include/strata/kernels/verify_kernels.hpp" header)
if(NOT header MATCHES "inline[ \t]+constexpr[ \t]+int[ \t]+kNonfiniteBlocks[ \t]*=[ \t]*([0-9]+)[ \t]*;")
  message(FATAL_ERROR "Missing literal kNonfiniteBlocks in reference header")
endif()
set(blocks "${CMAKE_MATCH_1}")
set(ptx "${CMAKE_CURRENT_BINARY_DIR}/strata-nonfinite-${sm}.ptx")
execute_process(COMMAND "${CMAKE_CURRENT_BINARY_DIR}/gpucc" --device-entry=logits_nonfinite_kernel
  "-arch=sm_${sm}" "-I${engine}/include" "${engine}/src/kernels/cuda/verify_kernels.cu"
  -o "${ptx}" COMMAND_ERROR_IS_FATAL ANY TIMEOUT 120)
execute_process(COMMAND "${CMAKE_CURRENT_BINARY_DIR}/strata_nonfinite" "${ptx}" "${blocks}" "${sm}"
  COMMAND_ERROR_IS_FATAL ANY TIMEOUT 60)
