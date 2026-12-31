# Verify 64-bit integers (int64_t, uint64_t, long long, size_t),
# unscoped enums, 64-bit scoped enums, and MSVC ABI interop.
include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")

string(RANDOM LENGTH 8 ALPHABET 0123456789abcdef run_id)
set(work "${CMAKE_CURRENT_BINARY_DIR}/int64-enum-${run_id}")
file(MAKE_DIRECTORY "${work}")

file(WRITE "${work}/gpu_part.cpp" [=[
#include <cstdint>
#include <cstddef>

enum Flags { Read = 1, Write = 4, Exec = 8 };
enum { BaseBias = 100 };
enum class WideTag : std::uint64_t { Low = 1ull, High = 0x100000001ull, Next };

constexpr std::int64_t mix64(std::int64_t a, std::int64_t b) {
    return (a << 33) ^ (b * 3ll) ^ -5000000000ll;
}

namespace abi64 {
std::int64_t add_signed(std::int64_t a, std::int64_t b) {
    return a + b + BaseBias;
}
std::uint64_t combine_unsigned(std::uint64_t a, std::uint64_t b, std::size_t n) {
    return (a ^ b) + n + static_cast<std::uint64_t>(WideTag::Next);
}
int check_all() {
    if (sizeof(std::int64_t) != 8 || sizeof(std::uint64_t) != 8) return 1;
    if (sizeof(std::size_t) != 8 || sizeof(std::ptrdiff_t) != 8) return 2;
    if (sizeof(WideTag) != 8) return 3;
    constexpr std::int64_t c = mix64(7ll, 11ll);
    if (c != ((7ll << 33) ^ 33ll ^ -5000000000ll)) return 4;
    Flags f = Write;
    int mask = Read | f | Exec;
    if (mask != 13) return 5;
    std::uint64_t u = 0x123456789abcdef0ull;
    if ((u >> 32) != 0x12345678ull) return 6;
    if (static_cast<std::uint64_t>(WideTag::Next) != 0x100000002ull) return 7;
    return 0;
}
}
]=])

file(WRITE "${work}/msvc_host.cpp" [=[
#include <cstdint>
#include <cstddef>

namespace abi64 {
std::int64_t add_signed(std::int64_t a, std::int64_t b);
std::uint64_t combine_unsigned(std::uint64_t a, std::uint64_t b, std::size_t n);
int check_all();
}

int main() {
    if (abi64::check_all() != 0) return 10;
    std::int64_t s = abi64::add_signed(5000000000ll, -1234567890ll);
    if (s != 3765432210ll) return 11;
    std::uint64_t u = abi64::combine_unsigned(0xF000000000000001ull, 0x0F00000000000002ull, 7u);
    if (u != (0xFF00000000000003ull + 7ull + 0x100000002ull)) return 12;
    return 0;
}
]=])

run(0 "${compiler}" --cxx-backend=gpu --msvc-free-functions -c "${work}/gpu_part.cpp" -o "${work}/gpu_part.obj")
run(0 cl /nologo /W4 /WX /std:c++20 /O2 "${work}/msvc_host.cpp" "${work}/gpu_part.obj" "/Fe:${work}/int64_test.exe")
run(0 "${work}/int64_test.exe")

file(REMOVE_RECURSE "${work}")
message(STATUS "GPU C++ 64-bit integers, unscoped/64-bit enums, and MSVC ABI interop passed")
