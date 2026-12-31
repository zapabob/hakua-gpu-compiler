include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")
if(NOT EXISTS "${engine}/include/strata/core/doorbell_res.hpp")
  message(FATAL_ERROR "Set engine to a Strata checkout containing doorbell_res.hpp")
endif()
run(0 "${compiler}" --cxx-backend=gpu "-I${engine}/include" -c
    "${src}/strata_doorbell.cpp" -o doorbell_gpu.obj)
run(0 cl /nologo /std:c++20 /O2 /W4 /WX /DGPUCC_DOORBELL_REFERENCE
    "/I${engine}/include" "${src}/strata_doorbell.cpp" doorbell_gpu.obj)
run(0 ./strata_doorbell.exe)
message(STATUS "${log}")
