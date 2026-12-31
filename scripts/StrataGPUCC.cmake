# Opt-in via CMAKE_PROJECT_strata_INCLUDE or CMAKE_PROJECT_strata_hy4_INCLUDE.
# Retain Strata's existing library target, link interface and host toolchain.
include_guard(GLOBAL)
set(gpucc_reference_flags --fmad=false --ftz=false --prec-div=true --prec-sqrt=true)
# Called only from the deferred hook, after Strata defines its kernel library.
function(gpucc_strata_modules group)
  get_target_property(sources strata_kernels SOURCES)
  foreach(kernel IN LISTS ARGN)
    set(src "src/kernels/cuda/${kernel}.cu")
    if(NOT src IN_LIST sources OR NOT EXISTS "${engine}/${src}")
      message(FATAL_ERROR "Expected ${src} in strata_kernels")
    endif()
    list(REMOVE_ITEM sources "${src}")
  endforeach()
  if(group STREQUAL "s2")
    add_executable(gpucc_strata_s2_driver EXCLUDE_FROM_ALL
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/strata_s2_driver.cpp")
    target_link_libraries(gpucc_strata_s2_driver PRIVATE CUDA::cuda_driver)
    add_custom_target(gpucc_strata_s2_check)
  endif()
  set(all_modules)
  foreach(sm IN ITEMS 86 120)
    set(modules)
    foreach(kernel IN LISTS ARGN)
      list(APPEND modules "${CMAKE_CURRENT_BINARY_DIR}/gpucc-sm${sm}/${kernel}.ptx")
    endforeach()
    list(APPEND all_modules ${modules})
    if(group STREQUAL "s2")
      add_custom_target(gpucc_strata_s2_sm${sm}
        COMMAND "$<TARGET_FILE:gpucc_strata_s2_driver>" ${modules} "${sm}"
        DEPENDS gpucc_strata_s2_driver ${modules} JOB_POOL gpucc_strata VERBATIM)
      add_dependencies(gpucc_strata_s2_check gpucc_strata_s2_sm${sm})
    endif()
  endforeach()
  set(embed "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/EmbedPTX.cmake")
  set(header "gpucc_${group}_modules.hpp")
  add_custom_command(OUTPUT "${header}"
    COMMAND "${CMAKE_COMMAND}" "-Dgroup=${group}" -P "${embed}" DEPENDS "${embed}" ${all_modules} VERBATIM)
  add_library(gpucc_${group} OBJECT "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/strata_${group}.cpp" "${header}")
  # Localised /showIncludes output can leave Ninja without the header edge.
  set_property(SOURCE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/strata_${group}.cpp"
    APPEND PROPERTY OBJECT_DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/${header}")
  target_compile_features(gpucc_${group} PRIVATE cxx_std_17)
  target_include_directories(gpucc_${group} PRIVATE "${engine}/include" "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(gpucc_${group} PRIVATE CUDA::cuda_driver CUDA::cudart)
  set_property(TARGET strata_kernels PROPERTY SOURCES "${sources}")
  target_sources(strata_kernels PRIVATE "$<TARGET_OBJECTS:gpucc_${group}>")
  message(STATUS "gpucc: compiling Strata CUDA kernels ${ARGN} to PTX")
endfunction()

# Keep launch registration and unselected code in the original CUDA target.
# Collect all groups in the calling scope for one GPUCC process.
macro(gpucc_register_entries group input)
  set(output "${CMAKE_CURRENT_BINARY_DIR}/gpucc-entries/${group}")
  get_filename_component(local_dir "${input}" DIRECTORY)
  file(GLOB_RECURSE entry_headers CONFIGURE_DEPENDS
    "${local_dir}/*.h" "${local_dir}/*.hpp" "${local_dir}/*.cuh" "${local_dir}/*.inl"
    "${engine}/include/*.h" "${engine}/include/*.hpp" "${engine}/include/*.cuh" "${engine}/include/*.inl")
  if(entry_args)
    list(APPEND entry_args --also "${group}" "${input}" "${output}.cu")
  else()
    set(entry_args "${group}" "${GPUCC_EXECUTABLE}" "${input}" "${output}.cu")
  endif()
  list(APPEND entry_inputs "${input}" ${entry_headers})
  list(APPEND entry_products "${output}.cu" "${output}.cuh" "${output}.kernels.cu" "${output}.reference.cuh")
  list(APPEND entry_modules "${output}.ptx")
  add_custom_target(gpucc_generate_${group} DEPENDS "${output}.cu")
endmacro()

function(gpucc_strata_entries target group original)
  get_target_property(files ${target} SOURCES)
  get_target_property(root ${target} SOURCE_DIR)
  if(NOT original IN_LIST files)
    message(FATAL_ERROR "Missing CUDA input ${target}/${original}")
  endif()
  set(input "${root}/${original}")
  gpucc_register_entries("${group}" "${input}")
  foreach(var IN ITEMS entry_args entry_inputs entry_products entry_modules)
    set(${var} "${${var}}" PARENT_SCOPE)
  endforeach()
  add_dependencies(${target} gpucc_generate_${group})
  list(REMOVE_ITEM files "${original}")
  set_property(TARGET ${target} PROPERTY SOURCES "${files};${output}.cu;${output}.kernels.cu")
  # Inline PTX calls are invisible to the CUDA C++ dead-code pass.
  set_source_files_properties("${output}.kernels.cu" TARGET_DIRECTORY ${target}
    PROPERTIES COMPILE_OPTIONS "--keep-device-functions;${gpucc_reference_flags}")
  set_source_files_properties("${output}.kernels.cu"
    PROPERTIES COMPILE_OPTIONS "--keep-device-functions;${gpucc_reference_flags}")
  set_source_files_properties("${output}.cu" "${output}.kernels.cu" TARGET_DIRECTORY ${target}
    PROPERTIES GENERATED TRUE LANGUAGE CUDA)
endfunction()

function(gpucc_strata_zstd)
  if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR
     NOT CMAKE_GENERATOR STREQUAL "Ninja" OR NOT CMAKE_BUILD_TYPE STREQUAL "Release")
    message(FATAL_ERROR "Strata GPUCC requires Windows x64, MSVC, Ninja and Release")
  endif()
  if(NOT IS_ABSOLUTE "${GPUCC_EXECUTABLE}" OR NOT EXISTS "${GPUCC_EXECUTABLE}")
    message(FATAL_ERROR "Set GPUCC_EXECUTABLE to the absolute path of gpucc.exe")
  endif()
  if(NOT TARGET strata_zstd_dec)
    message(FATAL_ERROR "Expected Strata's bundled strata_zstd_dec target")
  endif()
  get_target_property(files strata_zstd_dec SOURCES)
  get_target_property(defs strata_zstd_dec COMPILE_DEFINITIONS)
  get_target_property(opts strata_zstd_dec COMPILE_OPTIONS)
  # The unified engine adds C++/CUDA-only options in its parent directory.
  if(opts)
    list(FILTER opts EXCLUDE REGEX "^[$]<[$]<COMPILE_LANGUAGE:(CXX|CUDA)>:[^<>]+>$")
  endif()
  if(NOT defs STREQUAL "ZSTD_DISABLE_ASM=1" OR opts)
    message(FATAL_ERROR "Unexpected strata_zstd_dec compiler settings: ${defs} ${opts}")
  endif()
  set(expected common/debug.c common/entropy_common.c common/error_private.c
      common/fse_decompress.c common/xxhash.c common/zstd_common.c
      decompress/huf_decompress.c decompress/zstd_ddict.c
      decompress/zstd_decompress.c decompress/zstd_decompress_block.c)
  list(GET files 0 first)
  get_filename_component(dir "${first}" DIRECTORY)
  get_filename_component(zstd "${dir}" DIRECTORY)
  if(NOT zstd MATCHES "/third_party/zstd-dec$")
    message(FATAL_ERROR "Expected the bundled zstd-dec source tree")
  endif()
  get_filename_component(bin "${GPUCC_EXECUTABLE}" DIRECTORY)
  set(inc "")
  foreach(candidate IN ITEMS "${bin}/gpucc-include" "${bin}/../gpucc-include"
                             "${bin}/../include" "${bin}/include")
    if(EXISTS "${candidate}/win64/stdlib.h" AND EXISTS "${candidate}/stddef.h")
      get_filename_component(inc "${candidate}" ABSOLUTE)
      break()
    endif()
  endforeach()
  if(NOT inc)
    message(FATAL_ERROR "Missing GPUCC headers for ${GPUCC_EXECUTABLE}")
  endif()
  file(GLOB_RECURSE headers CONFIGURE_DEPENDS "${zstd}/*.h" "${inc}/*.h")
  set(objects)
  foreach(src IN LISTS files)
    file(RELATIVE_PATH rel "${zstd}" "${src}")
    if(NOT rel IN_LIST expected)
      message(FATAL_ERROR "Unreviewed decoder input ${src}")
    endif()
    list(REMOVE_ITEM expected "${rel}")
    get_filename_component(name "${src}" NAME_WE)
    set(obj "${CMAKE_CURRENT_BINARY_DIR}/gpucc-zstd/${name}.obj")
    list(APPEND objects "${obj}")
  endforeach()
  if(expected)
    message(FATAL_ERROR "Missing decoder sources: ${expected}")
  endif()
  # Submit a whole set to one GPU frontend. A job pool still serializes
  # separate processes so concurrent builds do not oversubscribe VRAM.
  add_custom_command(OUTPUT ${objects}
    COMMAND "${CMAKE_COMMAND}" -E env "GPUCC_INCLUDE_DIR=${inc}"
      "${GPUCC_EXECUTABLE}" --target=win64 -DNDEBUG -DZSTD_DISABLE_ASM=1
      "-I${zstd}" "-I${zstd}/common" "-I${zstd}/decompress" -c ${files}
      --outdir "${CMAKE_CURRENT_BINARY_DIR}/gpucc-zstd"
    DEPENDS "${GPUCC_EXECUTABLE}" ${files} ${headers}
    COMMENT "gpucc Win64: bundled decoder batch" JOB_POOL gpucc_strata VERBATIM)
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS gpucc_strata=1)
  set_source_files_properties(${objects} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
  set_target_properties(strata_zstd_dec PROPERTIES LINKER_LANGUAGE C SOURCES "${objects}")
  get_filename_component(engine "${zstd}/../.." ABSOLUTE)
  if(EXISTS "${engine}/src/artifact/strata_reader.cpp")
    add_executable(gpucc_strata_reader_check EXCLUDE_FROM_ALL
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/strata_reader_check.cpp"
      "${engine}/src/artifact/strata_reader.cpp")
    target_compile_features(gpucc_strata_reader_check PRIVATE cxx_std_20)
    target_include_directories(gpucc_strata_reader_check PRIVATE "${engine}/include")
    target_link_libraries(gpucc_strata_reader_check PRIVATE strata_zstd_dec)
    add_custom_target(gpucc_strata_check
      COMMAND "$<TARGET_FILE:gpucc_strata_reader_check>"
      WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/gpucc-zstd"
      DEPENDS gpucc_strata_reader_check VERBATIM)
  endif()
  set(entry_args "")
  set(entry_inputs "")
  set(entry_products "")
  set(entry_modules "")
  foreach(group IN ITEMS gdn gr elementwise nonfinite)
    string(TOUPPER "${group}" upper)
    if(NOT GPUCC_STRATA_${upper})
      continue()
    endif()
    find_program(GPUCC_UV uv REQUIRED)
    if(group STREQUAL "nonfinite")
      set(entry_source "src/kernels/cuda/verify_kernels.cu")
    elseif(group STREQUAL "gdn")
      set(entry_source "src/kernels/cuda/native_gdn_preprocess.cu")
    elseif(group STREQUAL "gr")
      set(entry_source "src/kernels/cuda/native_gr_postops.cu")
    else()
      set(entry_source "src/kernels/cuda/elementwise.cu")
      include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/ptx_extract.cmake")
      add_custom_target(gpucc_conversion_check)
      foreach(sm IN ITEMS 86 120)
        set(driver gpucc_conversion_${sm})
        gpucc_extract_test(${driver} "${GPUCC_EXECUTABLE}" ${sm} "${engine}/${entry_source}"
          "-I${engine}/include" --device-entry=to_f16_kernel --device-entry=to_bf16_kernel
          --device-helper=f16_from_f32 --device-helper=bf16_from_f32)
        add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${driver}.hpp" APPEND
          DEPENDS "${engine}/include/strata/kernels/f16_bits.hpp"
                  "${engine}/include/strata/kernels/bf16_bits.hpp"
                  "${engine}/include/strata/kernels/elementwise.hpp")
        target_compile_definitions(${driver} PRIVATE GPUCC_STRATA_CONVERSIONS)
        target_include_directories(${driver} PRIVATE "${engine}/include")
        add_custom_target(${driver}_check COMMAND ${driver} ${sm} DEPENDS ${driver} VERBATIM)
        add_dependencies(gpucc_conversion_check ${driver}_check)
      endforeach()
    endif()
    get_source_file_property(entry_flags "${entry_source}" TARGET_DIRECTORY strata_kernels COMPILE_OPTIONS)
    gpucc_strata_entries(strata_kernels ${group} "${entry_source}")
    set(entry_dir "${CMAKE_CURRENT_BINARY_DIR}/gpucc-entries")
    # Keep the original options for the unselected kernels in this file.
    if(entry_flags)
      set_source_files_properties("${entry_dir}/${group}.cu" TARGET_DIRECTORY strata_kernels
        PROPERTIES COMPILE_OPTIONS "${entry_flags}")
    endif()
    add_executable(gpucc_${group}_verify EXCLUDE_FROM_ALL
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/strata_${group}.cu"
      "${entry_dir}/${group}.cu" "${entry_dir}/${group}.kernels.cu")
    add_dependencies(gpucc_${group}_verify gpucc_generate_${group})
    target_include_directories(gpucc_${group}_verify PRIVATE "${entry_dir}" "${engine}/include")
    target_compile_options(gpucc_${group}_verify PRIVATE ${gpucc_reference_flags})
    set_target_properties(gpucc_${group}_verify PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES "86;120")
    if(group STREQUAL "nonfinite")
      # The rest of verify_kernels.cu needs the engine geometry and CUDA features.
      target_compile_definitions(gpucc_nonfinite_verify PRIVATE
        "$<TARGET_PROPERTY:strata_kernels,COMPILE_DEFINITIONS>")
      target_include_directories(gpucc_nonfinite_verify PRIVATE
        "$<TARGET_PROPERTY:strata_kernels,INCLUDE_DIRECTORIES>")
      set_target_properties(gpucc_nonfinite_verify PROPERTIES CUDA_STANDARD 20)
    endif()
    add_custom_target(gpucc_${group}_check COMMAND gpucc_${group}_verify DEPENDS gpucc_${group}_verify VERBATIM)
  endforeach()
  if(GPUCC_STRATA_SPLIT_TRACE)
    if(NOT STRATA_BUILD_SPLIT OR NOT STRATA_ENABLE_CUDA OR NOT STRATA_SPLIT_CARDS)
      message(FATAL_ERROR "GPUCC_STRATA_SPLIT_TRACE requires STRATA_BUILD_SPLIT and CUDA")
    endif()
    find_program(GPUCC_UV uv REQUIRED)
    set(split_src "${engine}/src/split/src")
    gpucc_register_entries(split_trace "${split_src}/kernels.cu")
    foreach(cards IN LISTS STRATA_SPLIT_CARDS)
      set(split_target strata-split-${cards})
      get_target_property(split_dir ${split_target} BINARY_DIR)
      get_target_property(split_files ${split_target} SOURCES)
      set(part "${split_dir}/kernels_p0.cu")
      if(NOT part IN_LIST split_files)
        message(FATAL_ERROR "Missing split CUDA partition ${part}")
      endif()
      list(REMOVE_ITEM split_files "${part}")
      set_property(TARGET ${split_target} PROPERTY SOURCES "${split_files};${output}.cu;${output}.kernels.cu")
      add_dependencies(${split_target} gpucc_generate_split_trace)
      set_source_files_properties("${output}.cu" TARGET_DIRECTORY ${split_target}
        PROPERTIES GENERATED TRUE COMPILE_DEFINITIONS FNX_KPART=0)
      set_source_files_properties("${output}.kernels.cu" TARGET_DIRECTORY ${split_target}
        PROPERTIES GENERATED TRUE COMPILE_OPTIONS "${gpucc_reference_flags}")
    endforeach()
    add_executable(gpucc_split_trace_verify EXCLUDE_FROM_ALL
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/strata_split_trace.cu"
      "${output}.cu" "${output}.kernels.cu")
    add_dependencies(gpucc_split_trace_verify gpucc_generate_split_trace)
    target_include_directories(gpucc_split_trace_verify PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/gpucc-entries" "${split_src}" "${engine}/include")
    target_compile_definitions(gpucc_split_trace_verify PRIVATE FNX_KPART=0 FNX_NCARD=2
      FNX_ARCH=86 FNX_27B=0 FNX_HOSTRING=1 FNX_PF_JOB=${STRATA_SPLIT_PF_JOB})
    target_compile_options(gpucc_split_trace_verify PRIVATE --expt-relaxed-constexpr)
    set_target_properties(gpucc_split_trace_verify PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES "86;120")
    add_custom_target(gpucc_split_trace_check COMMAND gpucc_split_trace_verify
      DEPENDS gpucc_split_trace_verify VERBATIM)
  endif()
  if(GPUCC_STRATA_TRACE)
    include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/ptx_extract.cmake")
    add_custom_target(gpucc_trace_check)
    foreach(sm IN ITEMS 86 120)
      set(driver gpucc_trace_${sm})
      gpucc_extract_test(${driver} "${GPUCC_EXECUTABLE}" ${sm} "${engine}/src/split/src/kernels.cu"
        "-I${engine}/include" "-I${engine}/src/split/src"
        --device-entry=k_route_count --device-entry=k_route_trace)
      target_compile_definitions(${driver} PRIVATE GPUCC_STRATA_TRACE)
      add_custom_target(${driver}_check COMMAND ${driver} ${sm} DEPENDS ${driver} VERBATIM)
      add_dependencies(gpucc_trace_check ${driver}_check)
    endforeach()
  endif()
  if(GPUCC_STRATA_ROUTING)
    find_program(GPUCC_UV uv REQUIRED)
    gpucc_strata_entries(strata_qwen35 routing src/qwen35/q36_engine.cu)
    set(entry_dir "${CMAKE_CURRENT_BINARY_DIR}/gpucc-entries")
    # The relocated host unit still includes q36_kernels.cuh by basename.
    set_property(SOURCE "${entry_dir}/routing.cu" TARGET_DIRECTORY strata_qwen35
      APPEND PROPERTY INCLUDE_DIRECTORIES "${engine}/src/qwen35")
    add_executable(gpucc_routing_verify EXCLUDE_FROM_ALL
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/strata_routing.cu"
      "${entry_dir}/routing.kernels.cu")
    add_dependencies(gpucc_routing_verify gpucc_generate_routing)
    target_include_directories(gpucc_routing_verify PRIVATE "${entry_dir}")
    set_target_properties(gpucc_routing_verify PROPERTIES CUDA_STANDARD 17 CUDA_ARCHITECTURES "86;120")
    add_custom_target(gpucc_routing_check COMMAND gpucc_routing_verify
      DEPENDS gpucc_routing_verify VERBATIM)
  endif()
  if(GPUCC_STRATA_HY4_EMBED AND NOT GPUCC_STRATA_ENTRIES)
    message(FATAL_ERROR "GPUCC_STRATA_HY4_EMBED requires GPUCC_STRATA_ENTRIES")
  endif()
  if(GPUCC_STRATA_ENTRIES)
    find_program(GPUCC_UV uv REQUIRED)
    gpucc_strata_entries(strata_hy4 hy4 src/hy4flash/run/hy4_main.hip.cpp)
    if(GPUCC_STRATA_HY4_EMBED)
      set(run_dir "${engine}/src/hy4flash/run")
      set(entry_dir "${CMAKE_CURRENT_BINARY_DIR}/gpucc-entries")
      gpucc_register_entries(hy4_embed "${run_dir}/hy4_kernels.hip.h")
      # Quoted includes search the including header's directory first. Keep
      # all paths to hy4_kernels.hip.h inside a single build-local tree.
      file(GLOB run_headers CONFIGURE_DEPENDS RELATIVE "${run_dir}" "${run_dir}/*.h")
      string(SHA256 tree_id "${run_headers}")
      string(SUBSTRING "${tree_id}" 0 12 tree_id)
      set(tree "${entry_dir}/hy4-${tree_id}")
      foreach(header IN LISTS run_headers)
        if(NOT header STREQUAL "hy4_kernels.hip.h")
          configure_file("${run_dir}/${header}" "${tree}/${header}" COPYONLY)
        endif()
      endforeach()
      file(GENERATE OUTPUT "${tree}/hy4_kernels.hip.h"
        CONTENT "#pragma once\n#include \"../hy4_embed.cu\"\n")
      set_source_files_properties("${entry_dir}/hy4.cu" TARGET_DIRECTORY strata_hy4
        PROPERTIES INCLUDE_DIRECTORIES "${tree}" OBJECT_DEPENDS "${entry_dir}/hy4_embed.cu")
      set_source_files_properties("${entry_dir}/hy4_embed.kernels.cu" TARGET_DIRECTORY strata_hy4
        PROPERTIES GENERATED TRUE LANGUAGE CUDA COMPILE_OPTIONS "${gpucc_reference_flags}")
      target_sources(strata_hy4 PRIVATE "${entry_dir}/hy4_embed.kernels.cu")
      add_dependencies(strata_hy4 gpucc_generate_hy4_embed)
    endif()
    gpucc_strata_entries(ncx_sm120 ncx ncx/ncx_sm120.cu)
    foreach(sm IN ITEMS 86 120)
      set(test gpucc_entries_${sm})
      add_executable(${test} EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/strata_entries.cu")
      set_target_properties(${test} PROPERTIES CUDA_ARCHITECTURES ${sm})
      target_compile_definitions(${test} PRIVATE GPUCC_TEST_SM=${sm})
      set_source_files_properties("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/strata_entries.cu"
        PROPERTIES COMPILE_OPTIONS "${gpucc_reference_flags}")
      target_include_directories(${test} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/gpucc-entries")
      target_sources(${test} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/gpucc-entries/hy4.kernels.cu")
      add_dependencies(${test} gpucc_generate_hy4)
      if(GPUCC_STRATA_HY4_EMBED)
        target_sources(${test} PRIVATE "${entry_dir}/hy4_embed.kernels.cu")
        target_compile_definitions(${test} PRIVATE TEST_HY4_EMBED)
        add_dependencies(${test} gpucc_generate_hy4_embed)
      endif()
      if(sm EQUAL 120)
        target_compile_definitions(${test} PRIVATE TEST_NCX)
        target_sources(${test} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/gpucc-entries/ncx.kernels.cu")
        add_dependencies(${test} gpucc_generate_ncx)
      endif()
      add_custom_target(${test}_check COMMAND ${test} DEPENDS ${test} VERBATIM)
    endforeach()
  endif()
  if(entry_args)
    set(tool "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/strata_entries.py")
    if(GPUCC_STRATA_BATCH_UNITS)
      list(APPEND entry_args --batch-units)
    endif()
    list(REMOVE_DUPLICATES entry_inputs)
    # One Ninja producer for all enabled groups. The bridge preserves
    # timestamps for unchanged files so NVCC only rebuilds affected objects.
    add_custom_command(OUTPUT ${entry_products}
      BYPRODUCTS ${entry_modules}
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/gpucc-entries"
      COMMAND "${GPUCC_UV}" run --no-project python "${tool}" ${entry_args} --include "${engine}/include"
      DEPENDS "${GPUCC_EXECUTABLE}" "${tool}" ${entry_inputs} ${headers}
      COMMENT "gpucc PTX: compile Strata entries in one CUDA context" JOB_POOL gpucc_strata VERBATIM)
  endif()
  if(GPUCC_STRATA_S2 OR GPUCC_STRATA_NORM)
    if(NOT TARGET strata_kernels OR NOT TARGET CUDA::cuda_driver OR NOT TARGET CUDA::cudart)
      message(FATAL_ERROR "GPU kernels require the unified CUDA engine")
    endif()
    file(GLOB_RECURSE engine_headers CONFIGURE_DEPENDS "${engine}/include/*.hpp" "${engine}/include/*.h")
    set(device_kernels)
    if(GPUCC_STRATA_S2)
      list(APPEND device_kernels dequant_s2 s2_gemv)
    endif()
    if(GPUCC_STRATA_NORM)
      list(APPEND device_kernels native_gr_norm)
    endif()
    set(inputs)
    set(outputs)
    set(jobs)
    foreach(kernel IN LISTS device_kernels)
      list(APPEND inputs "${engine}/src/kernels/cuda/${kernel}.cu")
    endforeach()
    foreach(sm IN ITEMS 86 120)
      set(dir "${CMAKE_CURRENT_BINARY_DIR}/gpucc-sm${sm}")
      foreach(kernel IN LISTS device_kernels)
        list(APPEND outputs "${dir}/${kernel}.ptx")
      endforeach()
      if(jobs)
        list(APPEND jobs --next)
      endif()
      list(APPEND jobs --device-only "-arch=sm_${sm}" "-I${engine}/include" ${inputs} --outdir "${dir}")
    endforeach()
    add_custom_command(OUTPUT ${outputs}
      COMMAND "${CMAKE_COMMAND}" -E env "GPUCC_INCLUDE_DIR=${inc}" "${GPUCC_EXECUTABLE}" ${jobs}
      DEPENDS "${GPUCC_EXECUTABLE}" ${inputs} ${engine_headers} ${headers}
      COMMENT "gpucc PTX: SM 86 and SM 120 kernel batches" JOB_POOL gpucc_strata VERBATIM)
    target_link_libraries(strata_kernels PRIVATE CUDA::cuda_driver)
    if(GPUCC_STRATA_S2)
      gpucc_strata_modules(s2 dequant_s2 s2_gemv)
      foreach(kernel IN ITEMS dequant_s2 s2_gemv)
        add_executable(gpucc_${kernel}_parity EXCLUDE_FROM_ALL "${engine}/src/kernels/${kernel}_parity.cpp")
        target_include_directories(gpucc_${kernel}_parity PRIVATE "${engine}/include")
        target_link_libraries(gpucc_${kernel}_parity PRIVATE gpucc_s2 CUDA::cuda_driver CUDA::cudart)
      endforeach()
      add_custom_target(gpucc_strata_s2_parity
        COMMAND gpucc_dequant_s2_parity --selftest
        COMMAND gpucc_s2_gemv_parity --selftest
        DEPENDS gpucc_dequant_s2_parity gpucc_s2_gemv_parity VERBATIM)
    endif()
    if(GPUCC_STRATA_NORM)
      gpucc_strata_modules(norm native_gr_norm)
      add_executable(gpucc_strata_norm_driver EXCLUDE_FROM_ALL
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/strata_norm_driver.cpp")
      target_include_directories(gpucc_strata_norm_driver PRIVATE "${engine}/include")
      target_link_libraries(gpucc_strata_norm_driver PRIVATE gpucc_norm CUDA::cuda_driver CUDA::cudart)
      add_custom_target(gpucc_strata_norm_check COMMAND gpucc_strata_norm_driver
        DEPENDS gpucc_strata_norm_driver VERBATIM)
    endif()
  endif()
  if(GPUCC_STRATA_S2 AND GPUCC_STRATA_NORM)
    # Strata sets --use_fast_math on the original RMSNorm source. Isolate
    # the IEEE comparison without changing flags on any production target.
    set(reference_inputs)
    foreach(input IN LISTS inputs)
      get_filename_component(file "${input}" NAME)
      set(wrapper "${CMAKE_CURRENT_BINARY_DIR}/reference-${file}")
      file(GENERATE OUTPUT "${wrapper}" CONTENT "#include \"${input}\"\n")
      list(APPEND reference_inputs "${wrapper}")
    endforeach()
    add_library(gpucc_reference OBJECT EXCLUDE_FROM_ALL ${reference_inputs})
    target_compile_options(gpucc_reference PRIVATE ${gpucc_reference_flags})
    target_compile_definitions(gpucc_reference PRIVATE strata=nvcc_reference)
    target_include_directories(gpucc_reference PRIVATE "${engine}/include")
    add_executable(gpucc_strata_bitexact EXCLUDE_FROM_ALL
      "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../tests/strata_bitexact.cpp")
    target_include_directories(gpucc_strata_bitexact PRIVATE "${engine}/include")
    target_link_libraries(gpucc_strata_bitexact PRIVATE gpucc_s2 gpucc_norm
      gpucc_reference CUDA::cuda_driver CUDA::cudart)
    add_custom_target(gpucc_strata_bitexact_check COMMAND gpucc_strata_bitexact
      DEPENDS gpucc_strata_bitexact VERBATIM)
  endif()
  message(STATUS "gpucc: building Strata's bundled Zstd decoder on the GPU")
endfunction()
cmake_language(DEFER CALL gpucc_strata_zstd)
