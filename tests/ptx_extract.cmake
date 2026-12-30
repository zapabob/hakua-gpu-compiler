function(gpucc_extract_test target compiler sm source)
  set(base "${CMAKE_CURRENT_BINARY_DIR}/${target}")
  set(driver "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/ptx_extract.cpp")
  # Also refresh the .cpp for localised MSVC builds without header tracking.
  add_custom_command(OUTPUT "${base}.hpp" "${base}.cpp"
    COMMAND "${compiler}" --emit-host --fp-strict -arch=sm_${sm} ${ARGN} "${source}" -o "${base}.hpp"
    COMMAND "${CMAKE_COMMAND}" -E copy "${driver}" "${base}.cpp"
    DEPENDS "${compiler}" "${source}" "${driver}" "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/ptx_check.hpp"
    VERBATIM)
  add_executable(${target} EXCLUDE_FROM_ALL "${base}.cpp")
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_link_libraries(${target} PRIVATE CUDA::cuda_driver)
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  target_compile_definitions(${target} PRIVATE GPUCC_HEADER="${target}.hpp")
endfunction()
