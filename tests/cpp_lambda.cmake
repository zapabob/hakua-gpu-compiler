# Verify GPU C++ non-capturing lambdas ([]), auto deduction, IIFE,
# 64-bit integer lambdas, explicit trailing return types, and STL algorithm callbacks.
include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")

string(RANDOM LENGTH 8 ALPHABET 0123456789abcdef run_id)
set(work "${CMAKE_CURRENT_BINARY_DIR}/cpp-lambda-${run_id}")
file(MAKE_DIRECTORY "${work}")

file(WRITE "${work}/lambda_test.cpp" [=[
#include <algorithm>
#include <cstdint>
#include <vector>

int apply_twice(int (*fn)(int), int x) {
    return fn(fn(x));
}

int main() {
    auto inc = [](int x) { return x + 1; };
    if (inc(41) != 42) return 1;
    if (apply_twice([](int v) -> int { int y = v * 2; return y + 1; }, 3) != 15) return 2;

    // Immediately invoked lambda expression (IIFE)
    int direct = ([](int a, int b) { return a * b + 2; })(5, 8);
    if (direct != 42) return 3;

    // 64-bit integer lambda
    auto mix64 = [](std::int64_t a, std::int64_t b) -> std::int64_t {
        return (a << 32) | (b & 0xffffffffll);
    };
    if (mix64(0x12ll, 0x34ll) != 0x0000001200000034ll) return 4;

    // STL algorithm callbacks using lambdas
    std::vector<int> v{3, 1, 4, 1, 5, 9, 2};
    std::sort(v.begin(), v.end(), [](int a, int b) { return a > b; });
    if (v[0] != 9 || v[6] != 1) return 5;

    int big = std::count_if(v.begin(), v.end(), [](int x) { return x >= 4; });
    if (big != 3) return 6;

    std::transform(v.begin(), v.end(), v.begin(), [](int x) { return x + 10; });
    if (v[0] != 19 || v[6] != 11) return 7;

    return 42;
}
]=])

run(0 "${compiler}" --cxx-backend=gpu -c "${work}/lambda_test.cpp" -o "${work}/lambda_test.obj")
run(0 link /nologo /subsystem:console /defaultlib:libcmt "${work}/lambda_test.obj" "/out:${work}/lambda_test.exe")
run(42 "${work}/lambda_test.exe")

file(REMOVE_RECURSE "${work}")
message(STATUS "GPU C++ non-capturing lambdas (auto, IIFE, 64-bit, std::sort/count_if/transform) passed")
