# End-to-End unified C + C++ + CUDA compilation using gpucc --multi-gpu (Heterogeneous SLI),
# linking GPU-compiled C99 COFF + GPU-compiled C++ COFF + GPU-compiled CUDA PTX launch header
# into a single native Windows x64 executable that runs on CPU and GPU together.
include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")

string(RANDOM LENGTH 8 ALPHABET 0123456789abcdef run_id)
set(work "${CMAKE_CURRENT_BINARY_DIR}/unified-e2e-${run_id}")
file(MAKE_DIRECTORY "${work}")

# 1. C99 module compiled on GPU to Win64 COFF
file(WRITE "${work}/c_math.c" [=[
#include <stdint.h>
int64_t c_checksum(const unsigned* data, int n) {
    int64_t acc = 0;
    for (int i = 0; i < n; ++i) acc += (int64_t)data[i] * (int64_t)(i + 1);
    return acc;
}
]=])

# 2. C++ module compiled on GPU to Win64 COFF (64-bit int, scoped/unscoped enum, MSVC ABI)
file(WRITE "${work}/cpp_logic.cpp" [=[
#include <cstdint>
enum Mode { ModeFast = 3 };
enum class Scale : std::int64_t { Factor = 1000000007ll };

namespace unified {
std::int64_t finalize_score(std::int64_t raw, std::uint64_t bias) {
    return (raw * ModeFast + static_cast<std::int64_t>(bias)) % static_cast<std::int64_t>(Scale::Factor);
}
}
]=])

# 3. CUDA module compiled on GPU to PTX + C++17 Driver API launch header
file(WRITE "${work}/cuda_kernel.cu" [=[
__global__ void transform_vec(unsigned* out, int n, unsigned salt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned v = (unsigned)i ^ salt;
    int k = 0;
    do {
        k += 1;
        if (k == 2) continue;
        v += (unsigned)k;
    } while (k < 4);
    switch (i & 1) {
    case 0: v ^= 0x11u; break;
    default: v ^= 0x22u; break;
    }
    out[i] = v;
}
]=])

# 4. Thin host driver linking C99 obj + C++ obj + CUDA launch header
file(WRITE "${work}/main_app.cpp" [=[
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "cuda_kernel.launch.hpp"

extern "C" int64_t c_checksum(const unsigned* data, int n);
namespace unified {
std::int64_t finalize_score(std::int64_t raw, std::uint64_t bias);
}

int main() {
    if (cuInit(0) != CUDA_SUCCESS) return 1;
    CUdevice dev = 0;
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) return 2;
    CUcontext ctx = nullptr;
    if (cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS) return 3;
    if (cuCtxSetCurrent(ctx) != CUDA_SUCCESS) return 4;

    CUmodule mod = nullptr;
    if (gpucc_generated::load(&mod) != CUDA_SUCCESS) return 5;

    constexpr int N = 128;
    constexpr unsigned SALT = 0x5Au;
    CUdeviceptr d_out = 0;
    if (cuMemAlloc(&d_out, N * sizeof(unsigned)) != CUDA_SUCCESS) return 6;
    if (gpucc_generated::invoke_transform_vec(mod, 2, 64, 0, nullptr, d_out, N, SALT) != CUDA_SUCCESS) return 7;
    if (cuCtxSynchronize() != CUDA_SUCCESS) return 8;

    std::vector<unsigned> h_out(N, 0);
    if (cuMemcpyDtoH(h_out.data(), d_out, N * sizeof(unsigned)) != CUDA_SUCCESS) return 9;
    cuMemFree(d_out);
    cuModuleUnload(mod);
    cuDevicePrimaryCtxRelease(dev);

    // Compute independent reference on CPU
    int64_t ref_sum = 0;
    for (int i = 0; i < N; ++i) {
        unsigned v = ((unsigned)i ^ SALT) + 1u + 3u + 4u;
        v ^= ((i & 1) == 0) ? 0x11u : 0x22u;
        if (h_out[i] != v) return 10;
        ref_sum += (int64_t)v * (int64_t)(i + 1);
    }
    int64_t gpu_c_sum = c_checksum(h_out.data(), N);
    if (gpu_c_sum != ref_sum) return 11;

    int64_t score = unified::finalize_score(gpu_c_sum, 42ull);
    int64_t ref_score = (ref_sum * 3ll + 42ll) % 1000000007ll;
    if (score != ref_score) return 12;

    fprintf(stdout, "[UNIFIED-E2E] C99+CPP+CUDA PASS (checksum=%lld, score=%lld)\n",
            (long long)gpu_c_sum, (long long)score);
    return 0;
}
]=])

# Compile C99 + C++ + CUDA simultaneously across heterogeneous GPUs (--multi-gpu)
run(0 "${compiler}" --multi-gpu --profile
    -c "${work}/c_math.c" -o "${work}/c_math.obj"
    --next --cxx-backend=gpu --msvc-free-functions -c "${work}/cpp_logic.cpp" -o "${work}/cpp_logic.obj"
    --next --emit-host --device-only -arch=sm_86 "${work}/cuda_kernel.cu" -o "${work}/cuda_kernel.launch.hpp")

list(GET cuda_inc 0 cuda_inc_first)
run(0 cl /nologo /utf-8 /std:c++17 /O2 "/I${work}" "/I${cuda_inc_first}"
    "${work}/main_app.cpp" "${work}/c_math.obj" "${work}/cpp_logic.obj"
    "${cuda_lib}" "/Fe:${work}/unified_app.exe")
run(0 "${work}/unified_app.exe")
message(STATUS "${log}")

file(REMOVE_RECURSE "${work}")
message(STATUS "Unified C + C++ + CUDA multi-GPU SLI end-to-end test passed")
