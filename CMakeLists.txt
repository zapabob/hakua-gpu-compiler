cmake_minimum_required(VERSION 3.24)
project(gpucc LANGUAGES C CXX CUDA)
add_executable(gpucc src/frontend.cu src/arch_d.cu src/main.cu src/ptx.cu src/cpp.cu)
add_executable(gpucc-client src/gpucc_client.c)
if(MSVC)
  target_compile_definitions(gpucc-client PRIVATE _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS)
endif()
# Keep the compiler's headers available in nested and out-of-tree builds.
# A dedicated directory avoids mixing them with generated project headers.
file(GLOB_RECURSE gpucc_headers CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/include"
     "${CMAKE_CURRENT_SOURCE_DIR}/include/*")
foreach(header IN LISTS gpucc_headers)
  configure_file("include/${header}" "${CMAKE_CURRENT_BINARY_DIR}/gpucc-include/${header}" COPYONLY)
endforeach()
set_target_properties(gpucc PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
if(NOT WIN32)
  target_sources(gpucc PRIVATE src/arch_abc.cu)
endif()
if(MSVC)
  target_compile_definitions(gpucc PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_WARNINGS)
  target_compile_options(gpucc PRIVATE -Xcompiler=/arch:AVX2,/utf-8,/Zc:preprocessor)
else()
  target_compile_options(gpucc PRIVATE -Xcompiler=-mavx2)
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(CUDAToolkit REQUIRED)
  include(tests/ptx_extract.cmake)
  set(GPUCC_HY4_RUN "" CACHE PATH "Optional Strata src/hy4flash/run directory")
  if(GPUCC_HY4_RUN)
    add_custom_target(hy4_embed_check)
    foreach(sm IN ITEMS 86 120)
      set(embed hy4_embed_${sm})
      gpucc_extract_test(${embed} gpucc ${sm} "${GPUCC_HY4_RUN}/hy4_kernels.hip.h"
        "-I${GPUCC_HY4_RUN}" "-I${GPUCC_HY4_RUN}/../../../include" -DHY4_CUDA=1
        --device-helper=fp16_bits_to_f32 --device-entry=k_embed_hc
        --device-entry=k_hyb_pack --device-entry=k_f2h --device-entry=k_add_f2h)
      add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${embed}.hpp" APPEND
        DEPENDS "${GPUCC_HY4_RUN}/hy4_gpu.h")
      target_compile_definitions(${embed} PRIVATE GPUCC_HY4_EMBED)
      add_custom_target(${embed}_check COMMAND ${embed} ${sm} DEPENDS ${embed} VERBATIM)
      add_dependencies(hy4_embed_check ${embed}_check)
    endforeach()
  endif()
  add_executable(ptx_driver tests/ptx_driver.cpp)
  target_compile_features(ptx_driver PRIVATE cxx_std_17)
  target_link_libraries(ptx_driver PRIVATE CUDA::cuda_driver)
  add_executable(strata_nonfinite EXCLUDE_FROM_ALL tests/strata_nonfinite.cpp)
  target_compile_features(strata_nonfinite PRIVATE cxx_std_17)
  target_link_libraries(strata_nonfinite PRIVATE CUDA::cuda_driver)
  add_executable(fp_reference tests/ieee754.cu)
  target_link_libraries(fp_reference PRIVATE CUDA::cuda_driver)
  target_compile_options(fp_reference PRIVATE --fmad=false --ftz=false --prec-div=true --prec-sqrt=true)
  set_target_properties(fp_reference PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
  foreach(sm IN ITEMS 86 120)
    set(strict_ptx "${CMAKE_CURRENT_BINARY_DIR}/strict_${sm}.ptx")
    add_test(NAME strict_emit_${sm} COMMAND gpucc --fp-strict -arch=sm_${sm}
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp_ops.cu" -o "${strict_ptx}")
    add_test(NAME strict_bits_${sm} COMMAND fp_reference "${strict_ptx}" "${sm}")
    set_tests_properties(strict_emit_${sm} PROPERTIES FIXTURES_SETUP strict_${sm})
    set_tests_properties(strict_bits_${sm} PROPERTIES FIXTURES_REQUIRED strict_${sm} SKIP_RETURN_CODE 77)
    set(strict_nvcc_ptx "${CMAKE_CURRENT_BINARY_DIR}/strict_nvcc_${sm}.ptx")
    add_test(NAME strict_nvcc_emit_${sm} COMMAND gpucc --fp-strict --fp-literals=nvcc -arch=sm_${sm}
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp_ops.cu" -o "${strict_nvcc_ptx}")
    add_test(NAME strict_nvcc_bits_${sm} COMMAND fp_reference "${strict_nvcc_ptx}" "${sm}" nvcc)
    set_tests_properties(strict_nvcc_emit_${sm} PROPERTIES FIXTURES_SETUP strict_nvcc_${sm})
    set_tests_properties(strict_nvcc_bits_${sm} PROPERTIES FIXTURES_REQUIRED strict_nvcc_${sm} SKIP_RETURN_CODE 77)
    set(ptx "${CMAKE_CURRENT_BINARY_DIR}/kernels_${sm}.ptx")
    add_test(NAME ptx_emit_${sm} COMMAND gpucc --ptx -arch=sm_${sm}
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_kernels.cu" -o "${ptx}")
    add_test(NAME ptx_assemble_${sm} COMMAND "${CUDAToolkit_BIN_DIR}/ptxas${CMAKE_EXECUTABLE_SUFFIX}"
             -arch=sm_${sm} "${ptx}" -o "kernels_${sm}.cubin")
    add_test(NAME ptx_execute_${sm} COMMAND ptx_driver "${ptx}" "${sm}")
    set_tests_properties(ptx_emit_${sm} PROPERTIES FIXTURES_SETUP ptx_${sm})
    set_tests_properties(ptx_assemble_${sm} ptx_execute_${sm} PROPERTIES FIXTURES_REQUIRED ptx_${sm})
    set_tests_properties(ptx_execute_${sm} PROPERTIES SKIP_RETURN_CODE 77)

    set(extract ptx_extract_${sm})
    gpucc_extract_test(${extract} gpucc ${sm} "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_extract.cu" --device-only)
    add_test(NAME ${extract}_build COMMAND "${CMAKE_COMMAND}" --build "${CMAKE_BINARY_DIR}"
             --config $<CONFIG> --target ${extract} -j1)
    add_test(NAME ${extract}_execute COMMAND ${extract} ${sm})
    set_tests_properties(${extract}_build PROPERTIES FIXTURES_SETUP ${extract} RUN_SERIAL TRUE)
    set_tests_properties(${extract}_execute PROPERTIES FIXTURES_REQUIRED ${extract} SKIP_RETURN_CODE 77)

    set(host ptx_host_${sm})
    # Localized MSVC /showIncludes can leave Ninja with no header dependencies.
    # Recompile the harness whenever the fixture regenerates the header.
    add_custom_command(OUTPUT "${host}.cpp"
      COMMAND "${CMAKE_COMMAND}" -E copy "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_driver.cpp" "${host}.cpp"
      DEPENDS tests/ptx_driver.cpp "${CMAKE_CURRENT_BINARY_DIR}/${host}.hpp" VERBATIM)
    add_executable(${host} EXCLUDE_FROM_ALL "${host}.cpp")
    target_compile_features(${host} PRIVATE cxx_std_17)
    target_link_libraries(${host} PRIVATE CUDA::cuda_driver)
    target_include_directories(${host} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" tests)
    target_compile_definitions(${host} PRIVATE GPUCC_HEADER="${host}.hpp")
    add_test(NAME ${host}_emit COMMAND gpucc --emit-host -arch=sm_${sm}
             "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_kernels.cu" -o "${host}.hpp")
    add_test(NAME ${host}_build COMMAND "${CMAKE_COMMAND}" --build "${CMAKE_BINARY_DIR}"
             --config $<CONFIG> --target ${host} -j1)
    add_test(NAME ${host}_execute COMMAND ${host} embedded ${sm})
    set_tests_properties(${host}_emit PROPERTIES FIXTURES_SETUP ${host}_header)
    set_tests_properties(${host}_build PROPERTIES FIXTURES_REQUIRED ${host}_header
                         FIXTURES_SETUP ${host}_binary RUN_SERIAL TRUE)
    set_tests_properties(${host}_execute PROPERTIES FIXTURES_REQUIRED ${host}_binary SKIP_RETURN_CODE 77)
  endforeach()
  add_test(NAME ptx_invalid COMMAND "${CMAKE_COMMAND}" "-Dcompiler=$<TARGET_FILE:gpucc>"
           -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_invalid.cmake")
  if(WIN32)
    add_test(NAME gpu_sequence COMMAND "${CMAKE_COMMAND}" "-Dcompiler=$<TARGET_FILE:gpucc>"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/gpu_sequence.cmake")
    add_test(NAME strict_host COMMAND "${CMAKE_COMMAND}" "-Dcompiler=$<TARGET_FILE:gpucc>"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/fp_host.cmake")
    set(GPUCC_ZSTD_DIR "" CACHE PATH "Optional zstd-dec source tree")
    set(GPUCC_SQLITE_DIR "" CACHE PATH "Optional SQLite amalgamation directory")
    add_executable(coff_test tests/win64_coff.cu)
    set_target_properties(coff_test PROPERTIES CUDA_STANDARD 17)
    target_compile_options(coff_test PRIVATE -Xcompiler=/utf-8)
    add_test(NAME coff_overflow COMMAND coff_test)
    add_test(NAME cpp_subset COMMAND "${CMAKE_COMMAND}" "-Dcompiler=$<TARGET_FILE:gpucc>"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_subset.cmake")
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/enum-oracle")
    add_test(NAME cpp_enum COMMAND "${CMAKE_COMMAND}" "-Dcompiler=$<TARGET_FILE:gpucc>"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/oracle_enum.cmake")
    set_tests_properties(cpp_enum PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/enum-oracle")
    add_test(NAME cpp_int64_enum COMMAND "${CMAKE_COMMAND}" "-Dcompiler=$<TARGET_FILE:gpucc>"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_int64_enum.cmake")
    add_test(NAME cpp_lambda COMMAND "${CMAKE_COMMAND}" "-Dcompiler=$<TARGET_FILE:gpucc>"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_lambda.cmake")
    add_test(NAME cpp_vendor COMMAND "${CMAKE_COMMAND}" "-Dcompiler=$<TARGET_FILE:gpucc>"
             -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp_vendor.cmake")
    add_test(NAME win64_abi COMMAND "${CMAKE_COMMAND}"
      "-Dcompiler=$<TARGET_FILE:gpucc>" "-Dzstd=${GPUCC_ZSTD_DIR}"
      "-Dsqlite=${GPUCC_SQLITE_DIR}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/win64.cmake")
    add_test(NAME win64_daemon COMMAND "${CMAKE_COMMAND}"
      "-Dcompiler=$<TARGET_FILE:gpucc>" "-Dclient=$<TARGET_FILE:gpucc-client>"
      "-Dsrc=${CMAKE_CURRENT_SOURCE_DIR}/tests"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/win64_daemon.cmake")
    add_test(NAME multi_gpu_p2p COMMAND "${CMAKE_COMMAND}"
      "-Dcompiler=$<TARGET_FILE:gpucc>"
      "-Dsrc=${CMAKE_CURRENT_SOURCE_DIR}/tests"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/multi_gpu_p2p.cmake")
    add_test(NAME ptx_control_tensorcore COMMAND "${CMAKE_COMMAND}"
      "-Dcompiler=$<TARGET_FILE:gpucc>"
      "-Dptxas=${CUDAToolkit_BIN_DIR}/ptxas${CMAKE_EXECUTABLE_SUFFIX}"
      "-Dcuda_inc=${CUDAToolkit_INCLUDE_DIRS}"
      "-Dcuda_lib=${CUDA_cuda_driver_LIBRARY}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_control_tensorcore.cmake")
    add_test(NAME unified_c_cpp_cuda COMMAND "${CMAKE_COMMAND}"
      "-Dcompiler=$<TARGET_FILE:gpucc>"
      "-Dcuda_inc=${CUDAToolkit_INCLUDE_DIRS}"
      "-Dcuda_lib=${CUDA_cuda_driver_LIBRARY}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/unified_c_cpp_cuda.cmake")
    add_test(NAME sli_daemon_cluster COMMAND "${CMAKE_COMMAND}"
      "-Dcompiler=$<TARGET_FILE:gpucc>"
      "-Dsrc=${CMAKE_CURRENT_SOURCE_DIR}/tests"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/sli_daemon_cluster.cmake")
    add_test(NAME ptx_vec2_math_mma COMMAND "${CMAKE_COMMAND}"
      "-Dcompiler=$<TARGET_FILE:gpucc>"
      "-Dptxas=${CUDAToolkit_BIN_DIR}/ptxas${CMAKE_EXECUTABLE_SUFFIX}"
      "-Dcuda_inc=${CUDAToolkit_INCLUDE_DIRS}"
      "-Dcuda_lib=${CUDA_cuda_driver_LIBRARY}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/ptx_vec2_math_mma.cmake")
  endif()
endif()
