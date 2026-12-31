include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")
set(launcher "${engine}/src/inkling2/inkling2_main.cpp")
if(NOT EXISTS "${launcher}")
  message(FATAL_ERROR "Set engine to the Strata engine directory")
endif()
# Exercise the unmodified launcher and its header without loading a model.
file(WRITE inkling_probe.cpp [=[
#include "strata/inkling2/engine.hpp"
#include <cstring>
int strata::inkling2::run(int argc,char** argv) {
    return argc==3 && !std::strcmp(argv[1],"--model") &&
           !std::strcmp(argv[2],"path with spaces") && !argv[3] ? 42 : 1;
}
]=])
run(0 "${compiler}" --cxx-backend=gpu --msvc-free-functions "-I${engine}/include"
    -c "${launcher}" -o inkling_main.obj)
run(0 cl /nologo /W4 /WX /std:c++20 /O2 "/I${engine}/include" inkling_probe.cpp inkling_main.obj)
run(42 ./inkling_probe.exe --model "path with spaces")
message(STATUS "Inkling2 launcher forwarded argc, argv and the return code")
