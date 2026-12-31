include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")
set(ink "${engine}/src/inkling2")
if(NOT EXISTS "${ink}/ink_host_avx512.h")
  message(FATAL_ERROR "Set engine to the Strata engine directory")
endif()
run(0 "${compiler}" --cxx-backend=gpu --msvc-free-functions "-I${ink}" -c
    "${src}/strata_inkling_rows.cpp" -o inkling_rows.obj)
run(0 cl /nologo /W4 /WX /std:c++20 /O2 /DGPUCC_ROW_REFERENCE "/I${ink}"
    "${src}/strata_inkling_rows.cpp" inkling_rows.obj)
run(0 ./strata_inkling_rows.exe)
message(STATUS "Strata Inkling2 signed row-pointer ABI passed")
