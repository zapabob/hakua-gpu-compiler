include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")
set(ink "${engine}/src/inkling2")
if(NOT EXISTS "${ink}/ink_host_avx512_gate.cpp")
  message(FATAL_ERROR "Set engine to the Strata engine directory")
endif()
# No vector instructions are needed. The injected CPU feature query counts
# initialisations and deliberately widens the race between first callers.
file(WRITE gate_host.cpp [=[
#include "ink_host_avx512.h"
#include "strata/quant/isa.hpp"
#include <atomic>
#include <chrono>
#include <thread>
static std::atomic<int> calls{}, ready{}, failed{};
static strata::quant::Caps model{};
namespace strata::quant {
const Caps& caps() noexcept {
    ++calls;
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    return model;
}
}
int main(int argc, char**) {
    const bool expected = argc > 1;
    model.avx512 = expected;
    std::thread workers[8];
    for (auto& t : workers) t = std::thread([=] {
        ++ready;
        while (ready.load() != 8) std::this_thread::yield();
        for (int i=0; i<100; ++i)
            if (strata::ink::host_avx512::available() != expected) ++failed;
    });
    for (auto& t : workers) t.join();
    if (failed || calls != EXPECT_CALLS) return 1;
    model.avx512 = !expected;
    return strata::ink::host_avx512::available() != expected || calls != EXPECT_CALLS;
}
]=])
foreach(enabled IN ITEMS 0 1)
  set(flags)
  if(enabled)
    list(APPEND flags -DINK_HOST_AVX512_BUILT=1)
  endif()
  run(0 "${compiler}" --cxx-backend=gpu --msvc-free-functions "-I${engine}/include"
      "-I${ink}" ${flags} -c "${ink}/ink_host_avx512_gate.cpp" -o gate${enabled}.obj)
  run(0 cl /nologo /W4 /WX /EHsc /std:c++20 /O2 "/I${engine}/include" "/I${ink}"
      "/DEXPECT_CALLS=${enabled}" gate_host.cpp gate${enabled}.obj)
  run(0 ./gate_host.exe)
  if(enabled)
    run(0 ./gate_host.exe present)
  endif()
endforeach()
message(STATUS "Strata AVX-512 dispatch gate passed (8 threads, present/absent/disabled)")
