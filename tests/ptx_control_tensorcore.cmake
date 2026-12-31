# Verify CUDA PTX control flow (do-while, break, continue, switch),
# bit operators (^, ~, !, &=, ^=, <<=), and SM 86 / SM 120 Tensor Core MMA
# (including RTX 30 series FP16-accum 2x full-rate Tensor Core throughput benchmark).
include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")

string(RANDOM LENGTH 8 ALPHABET 0123456789abcdef run_id)
set(work "${CMAKE_CURRENT_BINARY_DIR}/ptx-tc-${run_id}")
file(MAKE_DIRECTORY "${work}")

file(WRITE "${work}/kernels.cu" [=[
__global__ void control_and_bits(unsigned* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned acc = 0u;
    int k = 0;
    do {
        k += 1;
        if (k == 2) continue;
        if (k == 6) break;
        acc += (unsigned)k;
    } while (k < 10);
    // k visited: 1, 3, 4, 5 -> sum = 13
    unsigned sw = 0u;
    switch (i & 3) {
    case 0:
        sw = 100u;
        break;
    case 1:
        sw = 200u;
        // intentional fallthrough
    case 2:
        sw += 50u;
        break;
    default:
        sw = 777u;
        break;
    }
    unsigned bits = (unsigned)i ^ 0x5Au;
    bits = ~bits;
    bits &= 0xFFu;
    bits ^= 0x0Fu;
    bits <<= 1;
    unsigned zero_check = !0 ? 1u : 0u;
    out[i] = acc + sw + bits + zero_check;
}

// Warp-synchronous Tensor Core MMA (FP16 accumulate: full 2x rate on RTX 30 series SM 86)
__global__ void tc_mma_f16_bench(unsigned* out, int iters) {
    // Packed FP16 (1.0, 1.0) = 0x3C003C00
    unsigned a0 = 0x3C003C00u, a1 = 0x3C003C00u, a2 = 0x3C003C00u, a3 = 0x3C003C00u;
    unsigned b0 = 0x3C003C00u, b1 = 0x3C003C00u;
    unsigned d[2] = {0u, 0u};
    for (int i = 0; i < iters; ++i) {
        __gpucc_mma_m16n8k16_f16(d, a0, a1, a2, a3, b0, b1, d[0], d[1]);
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    out[tid * 2] = d[0];
    out[tid * 2 + 1] = d[1];
}

// Warp-synchronous Tensor Core MMA (FP32 accumulate: 1/2 rate on RTX 30 series SM 86)
__global__ void tc_mma_f32_bench(float* out, int iters) {
    unsigned a0 = 0x3C003C00u, a1 = 0x3C003C00u, a2 = 0x3C003C00u, a3 = 0x3C003C00u;
    unsigned b0 = 0x3C003C00u, b1 = 0x3C003C00u;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < iters; ++i) {
        __gpucc_mma_m16n8k16_f32(d, a0, a1, a2, a3, b0, b1, d[0], d[1], d[2], d[3]);
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    out[tid * 4 + 0] = d[0];
    out[tid * 4 + 1] = d[1];
    out[tid * 4 + 2] = d[2];
    out[tid * 4 + 3] = d[3];
}
]=])

file(WRITE "${work}/driver.cpp" [=[
#include <cuda.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

static int check_cu(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return 0;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    fprintf(stderr, "CUDA error at %s: %s (%d)\n", what, s ? s : "?", (int)r);
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const char* ptx_path = argv[1];
    int target_sm = std::atoi(argv[2]);

    if (check_cu(cuInit(0), "cuInit")) return 1;
    int count = 0;
    if (check_cu(cuDeviceGetCount(&count), "cuDeviceGetCount")) return 1;
    CUdevice dev = -1;
    char dev_name[256] = {};
    for (int i = 0; i < count; ++i) {
        CUdevice d;
        cuDeviceGet(&d, i);
        int maj = 0, min = 0;
        cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d);
        cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d);
        if (maj * 10 + min == target_sm) {
            dev = d;
            cuDeviceGetName(dev_name, sizeof(dev_name), d);
            break;
        }
    }
    if (dev < 0) {
        fprintf(stdout, "Skipping SM %d (not visible)\n", target_sm);
        return 0;
    }

    CUcontext ctx = nullptr;
    if (check_cu(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain")) return 1;
    if (check_cu(cuCtxSetCurrent(ctx), "cuCtxSetCurrent")) return 1;
    std::ifstream ifs(ptx_path);
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string ptx = ss.str();

    CUmodule mod = nullptr;
    if (check_cu(cuModuleLoadData(&mod, ptx.c_str()), "cuModuleLoadData")) return 1;

    // 1. Verify control_and_bits
    CUfunction fn_ctrl = nullptr;
    if (check_cu(cuModuleGetFunction(&fn_ctrl, mod, "control_and_bits"), "get control_and_bits")) return 1;
    constexpr int N = 256;
    CUdeviceptr d_out = 0;
    if (check_cu(cuMemAlloc(&d_out, N * sizeof(unsigned)), "cuMemAlloc")) return 1;
    int n_arg = N;
    void* args1[] = {&d_out, &n_arg};
    if (check_cu(cuLaunchKernel(fn_ctrl, 4, 1, 1, 64, 1, 1, 0, 0, args1, nullptr), "launch control_and_bits")) return 1;
    if (check_cu(cuCtxSynchronize(), "sync control_and_bits")) return 1;
    std::vector<unsigned> h_out(N);
    if (check_cu(cuMemcpyDtoH(h_out.data(), d_out, N * sizeof(unsigned)), "DtoH")) return 1;
    for (int i = 0; i < N; ++i) {
        unsigned sw = ((i & 3) == 0) ? 100u : ((i & 3) == 1) ? 250u : ((i & 3) == 2) ? 50u : 777u;
        unsigned bits = (((~((unsigned)i ^ 0x5Au)) & 0xFFu) ^ 0x0Fu) << 1;
        unsigned expected = 13u + sw + bits + 1u;
        if (h_out[i] != expected) {
            fprintf(stderr, "control_and_bits mismatch at %d: got %u expected %u\n", i, h_out[i], expected);
            return 1;
        }
    }
    cuMemFree(d_out);

    // 2. Verify Tensor Core MMA correctness (iters=1: 16x1.0*1.0 = 16.0 -> FP16 0x4C00, packed 0x4C004C00)
    CUfunction fn_f16 = nullptr, fn_f32 = nullptr;
    if (check_cu(cuModuleGetFunction(&fn_f16, mod, "tc_mma_f16_bench"), "get tc_mma_f16_bench")) return 1;
    if (check_cu(cuModuleGetFunction(&fn_f32, mod, "tc_mma_f32_bench"), "get tc_mma_f32_bench")) return 1;

    constexpr int GRID = 256, BLOCK = 128; // 32768 threads = 1024 warps
    constexpr int THREADS = GRID * BLOCK;
    CUdeviceptr d_f16 = 0, d_f32 = 0;
    if (check_cu(cuMemAlloc(&d_f16, THREADS * 2 * sizeof(unsigned)), "alloc f16")) return 1;
    if (check_cu(cuMemAlloc(&d_f32, THREADS * 4 * sizeof(float)), "alloc f32")) return 1;

    int iters_check = 1;
    void* a16[] = {&d_f16, &iters_check};
    void* a32[] = {&d_f32, &iters_check};
    if (check_cu(cuLaunchKernel(fn_f16, 1, 1, 1, 32, 1, 1, 0, 0, a16, nullptr), "launch f16 check")) return 1;
    if (check_cu(cuLaunchKernel(fn_f32, 1, 1, 1, 32, 1, 1, 0, 0, a32, nullptr), "launch f32 check")) return 1;
    if (check_cu(cuCtxSynchronize(), "sync check")) return 1;

    unsigned h16[64] = {};
    float h32[128] = {};
    cuMemcpyDtoH(h16, d_f16, sizeof(h16));
    cuMemcpyDtoH(h32, d_f32, sizeof(h32));
    for (int i = 0; i < 64; ++i) {
        if (h16[i] != 0x4C004C00u) {
            fprintf(stderr, "TensorCore f16 mismatch at %d: got 0x%08x expected 0x4C004C00\n", i, h16[i]);
            return 1;
        }
    }
    for (int i = 0; i < 128; ++i) {
        if (h32[i] != 16.0f) {
            fprintf(stderr, "TensorCore f32 mismatch at %d: got %f expected 16.0\n", i, h32[i]);
            return 1;
        }
    }

    // 3. Benchmark Tensor Core FP16-accum vs FP32-accum throughput
    int iters_bench = 2048;
    void* b16[] = {&d_f16, &iters_bench};
    void* b32[] = {&d_f32, &iters_bench};
    // Warmup
    cuLaunchKernel(fn_f16, GRID, 1, 1, BLOCK, 1, 1, 0, 0, b16, nullptr);
    cuLaunchKernel(fn_f32, GRID, 1, 1, BLOCK, 1, 1, 0, 0, b32, nullptr);
    cuCtxSynchronize();

    auto t0 = std::chrono::high_resolution_clock::now();
    cuLaunchKernel(fn_f16, GRID, 1, 1, BLOCK, 1, 1, 0, 0, b16, nullptr);
    cuCtxSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    cuLaunchKernel(fn_f32, GRID, 1, 1, BLOCK, 1, 1, 0, 0, b32, nullptr);
    cuCtxSynchronize();
    auto t2 = std::chrono::high_resolution_clock::now();

    double s16 = std::chrono::duration<double>(t1 - t0).count();
    double s32 = std::chrono::duration<double>(t2 - t1).count();
    // Each m16n8k16 MMA performs 2 * 16 * 8 * 16 = 4096 FLOPs per warp per iter
    double total_flops = (double)(THREADS / 32) * (double)iters_bench * 4096.0;
    double tflops16 = (total_flops / s16) / 1e12;
    double tflops32 = (total_flops / s32) / 1e12;
    fprintf(stdout, "[TENSORCORE sm_%d %s] control_and_bits=PASS | MMA f16-accum=%.2f TFLOPS | f32-accum=%.2f TFLOPS | speedup=%.2fx\n",
            target_sm, dev_name, tflops16, tflops32, tflops16 / (tflops32 > 0 ? tflops32 : 1.0));

    cuMemFree(d_f16);
    cuMemFree(d_f32);
    cuModuleUnload(mod);
    cuDevicePrimaryCtxRelease(dev);
    return 0;
}
]=])

# Compile driver once with MSVC + CUDA Driver API
list(GET cuda_inc 0 cuda_inc_first)
run(0 cl /nologo /utf-8 /std:c++17 /O2 "/I${cuda_inc_first}" "${work}/driver.cpp" "${cuda_lib}" "/Fe:${work}/tc_driver.exe")

foreach(sm IN ITEMS 86 120)
  run(0 "${compiler}" --ptx "-arch=sm_${sm}" "${work}/kernels.cu" -o "${work}/kernels_${sm}.ptx")
  run(0 "${ptxas}" "-arch=sm_${sm}" "${work}/kernels_${sm}.ptx" -o "${work}/kernels_${sm}.cubin")
  run(0 "${work}/tc_driver.exe" "${work}/kernels_${sm}.ptx" "${sm}")
  message(STATUS "${log}")
endforeach()

file(REMOVE_RECURSE "${work}")
message(STATUS "CUDA PTX control flow, bit ops, and SM 86/120 Tensor Core MMA passed")
