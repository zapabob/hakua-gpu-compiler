include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")
if(NOT EXISTS "${engine}/include/strata/quant/isa.hpp")
  message(FATAL_ERROR "Set engine to the Strata engine directory")
endif()
# Resolve all six imports against code compiled independently by MSVC.
file(WRITE isa_calls.cpp [=[
#include "strata/quant/isa.hpp"
int main() {
    strata::quant::Caps defaults{};
    if (defaults.avx2 || defaults.neon) return 1;
    if (!strata::quant::caps().avx2) return 2;
    if (!strata::quant::isa_ok(strata::quant::best_isa())) return 3;
    if (*strata::quant::isa_name(strata::quant::Isa::Avx1) != 'A') return 4;
    if (*strata::quant::arith_name(strata::quant::default_arith()) != 'B') return 5;
    return 0;
}
]=])
file(WRITE isa_host.cpp [=[
#include "strata/quant/isa.hpp"
namespace strata::quant {
const Caps& caps() noexcept {
    static const Caps c = [] { Caps x{}; x.avx2 = true; return x; }();
    return c;
}
Isa best_isa() noexcept { return Isa::Avx2; }
Arith default_arith() noexcept { return Arith::Neon; }
bool isa_ok(Isa x) noexcept { return x == Isa::Avx2; }
const char* isa_name(Isa x) noexcept { return x == Isa::Avx1 ? "A" : "?"; }
const char* arith_name(Arith x) noexcept { return x == Arith::Neon ? "B" : "?"; }
}
]=])
run(0 "${compiler}" --cxx-backend=gpu --msvc-free-functions "-I${engine}/include"
    -c isa_calls.cpp -o isa_calls.obj)
run(0 cl /nologo /W4 /WX /std:c++20 /O2 "/I${engine}/include" isa_host.cpp isa_calls.obj)
run(0 ./isa_host.exe)
message(STATUS "Strata ISA header and six MSVC imports passed")
