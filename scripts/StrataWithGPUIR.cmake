# Separate opt-in hook so existing GPUCC builds never acquire Rust dependencies.
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/StrataGPUCC.cmake")

function(gpucc_add_gpuir)
  if(NOT TARGET strata)
    message(FATAL_ERROR "Expected the unified Strata executable")
  endif()
  find_program(GPUCC_UV uv REQUIRED)
  set(GPUIR_SM 120 CACHE STRING "GPUIR build variant to stage (86 or 120)")
  set(script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/strata_gpuir.py")
  set(crate "${CMAKE_SOURCE_DIR}/../terminal/crates/strata-gguf-preflight")
  set(deps "${script}" "${crate}/Cargo.toml" "${crate}/Cargo.lock"
    "${crate}/src/lib.rs" "${crate}/src/main.rs")
  if(GPUIR_RUN)
    set(flags --run "${GPUIR_RUN}")
    set(arch "${GPUIR_RUN}/sm_${GPUIR_SM}")
    list(APPEND deps "${arch}/release/strata-gguf-preflight.exe" "${arch}/build.log"
      "${arch}/test.log" "${arch}/response.json" "${GPUIR_RUN}/probe.gguf")
  elseif(GPUIR_ROOT AND GPUIR_NVME_DIR)
    set(flags --gpuir "${GPUIR_ROOT}" --nvme "${GPUIR_NVME_DIR}")
    list(APPEND deps "${GPUIR_ROOT}/strata-test.cmd" "${GPUIR_ROOT}/bench/strata.rs"
      "${GPUIR_ROOT}/target/gpuir-native.exe" "${GPUIR_ROOT}/target/rustc_codegen_gpuir.dll")
  else()
    message(FATAL_ERROR "Set GPUIR_ROOT and GPUIR_NVME_DIR, or GPUIR_RUN")
  endif()
  set(suffix "")
  if(GPUIR_GEOMETRY)
    if(NOT GPUIR_RUN)
      message(FATAL_ERROR "GPUIR_GEOMETRY requires an existing two-function GPUIR_RUN")
    endif()
    list(APPEND flags --geometry)
    set(suffix "-geometry")
  endif()
  set(activation "${CMAKE_BINARY_DIR}/gpuir-sm${GPUIR_SM}${suffix}/helper.json")
  add_custom_command(OUTPUT "${activation}"
    COMMAND "${GPUCC_UV}" run --no-project python -IB "${script}"
      --build "${CMAKE_BINARY_DIR}" --sm "${GPUIR_SM}" ${flags}
    DEPENDS ${deps} VERBATIM COMMENT "GPUIR Strata GGUF preflight and protocol verification")
  add_custom_target(gpuir_strata_helper DEPENDS "${activation}")
  add_dependencies(strata gpuir_strata_helper)
endfunction()

cmake_language(DEFER CALL gpucc_add_gpuir)
