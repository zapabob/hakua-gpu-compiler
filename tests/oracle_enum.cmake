# Compare the same inputs through the native MSVC and GPUCC front ends.
include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")
set(prefix "enum class Isa : int { Scalar = 0, Wide = 3 };
enum class Arith : int { Wide = 2 };
")
file(WRITE valid.cpp "${prefix}
namespace hw::cpu {
    enum struct Code : unsigned char { Begin = 250, Next, Last = Next + 4, };
    using Alias = Code;
    constexpr Code chosen = Alias::Next;
    int read(Code code) {
        switch (code) {
        case Code::Begin: return 1;
        case Code::Last: return 2;
        default: return code == chosen ? 3 : 4;
        }
    }
}
enum class Sign { Negative = -2, Next };
struct Caps {
    bool enabled = false;
    int count = 7;
    Sign initial = Sign::Negative;
};
const Caps& caps() noexcept;
int tag(Isa x) { return 1; }
int tag(Arith x) { return 2; }
int main() {
    Isa x = Isa::Wide;
    Caps a;
    Caps b{true};
    auto code = a.initial;
    if (a.enabled || !b.enabled || b.count != 7 || code != Sign::Negative) return 5;
    if (tag(x) != 1 || tag(Arith::Wide) != 2) return 1;
    if (sizeof(hw::cpu::Code) != 1 || hw::cpu::read(hw::cpu::Code::Last) != 2) return 2;
    if (hw::cpu::read(static_cast<hw::cpu::Code>(251)) != 3) return 3;
    if (static_cast<int>(Sign::Next) != -1) return 4;
    return sizeof(Isa) == 4 && static_cast<int>(x) == 3 &&
           static_cast<int>(Arith::Wide) == 2 ? 0 : 1;
}")
file(WRITE implicit.cpp "${prefix}int main() { int x = Isa::Wide; return x; }")
file(WRITE scope.cpp "${prefix}int main() { return static_cast<int>(Wide); }")
file(WRITE mixed.cpp "${prefix}int main() { return Isa::Wide == Arith::Wide; }")
file(WRITE overflow.cpp "enum class Byte : unsigned char { Last = 255, Invalid };")
file(WRITE duplicate.cpp "enum class Bad { A, A };")
run(0 cl /nologo /std:c++20 /permissive- valid.cpp /Feref.exe)
run(0 ./ref.exe)
foreach(kind IN ITEMS implicit scope mixed overflow duplicate)
  # MSVC defaults to warning C4369 on an overflowing enumerator.
  run(2 cl /nologo /std:c++20 /permissive- /we4369 /c ${kind}.cpp)
  if((kind STREQUAL "implicit" AND NOT log MATCHES "C2440") OR
     (kind STREQUAL "scope" AND NOT log MATCHES "C2065"))
    message(FATAL_ERROR "Unexpected reference rejection: ${log}")
  endif()
endforeach()
message(STATUS "MSVC scoped enum reference passed (valid, C2440, C2065)")
# A parser rejecting every enum cannot earn credit for the negative probes.
run(0 "${compiler}" --cxx-backend=gpu -c valid.cpp -o candidate.obj)
run(0 link /nologo /subsystem:console /defaultlib:libcmt candidate.obj /out:candidate.exe)
run(0 ./candidate.exe)
foreach(kind IN ITEMS implicit scope mixed overflow duplicate)
  run(1 "${compiler}" --cxx-backend=gpu -c ${kind}.cpp -o ${kind}.obj)
  if(NOT log MATCHES "gpucc: C[+][+] token")
    message(FATAL_ERROR "Expected C++ diagnostic for ${kind}: ${log}")
  endif()
endforeach()
