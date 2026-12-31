# Verify CUDA PTX 2-component vectors (float2/int2/uint2), math intrinsics
# (fabsf/fabs/floorf/ceilf/truncf/rintf/copysignf/abs), and BF16/TF32 Tensor Core MMA
# on both SM 86 (RTX 3080) and SM 120 (RTX 5060 Ti).
include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")

string(RANDOM LENGTH 8 ALPHABET 0123456789abcdef run_id)
set(work "${CMAKE_CURRENT_BINARY_DIR}/ptx-v2m-${run_id}")
file(MAKE_DIRECTORY "${work}")

file(WRITE "${work}/kernels.cu" [=[
__global__ void vec2_and_math(const float2* in2, float2* out2, float* math_out, int* iabs_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 v = in2[i];
    out2[i] = make_float2(v.y + 1.0f, v.x * 2.0f);
    float x = -3.75f;
    float r = fabsf(x) + floorf(x) + ceilf(x) + truncf(x) + rintf(2.5f) + copysignf(5.0f, -1.0f);
    // 3.75 + (-4.0) + (-3.0) + (-3.0) + 2.0 + (-5.0) = -9.25
    math_out[i] = r;
    iabs_out[i] = abs(-42 - i);
}

__global__ void tc_bf16_tf32(float* bf16_out, float* tf32_out) {
    // BF16 1.0 = 0x3F80 -> packed pair 0x3F803F80
    unsigned ba = 0x3F803F80u, bb = 0x3F803F80u;
    float d_bf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    __gpucc_mma_m16n8k16_bf16(d_bf, ba, ba, ba, ba, bb, bb, d_bf[0], d_bf[1], d_bf[2], d_bf[3]);

    // TF32 1.0f = 1.0f -> 8x1.0*1.0 = 8.0f
    float ta = 1.0f, tb = 1.0f;
    float d_tf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    __gpucc_mma_m16n8k8_tf32(d_tf, ta, ta, ta, ta, tb, tb, d_tf[0], d_tf[1], d_tf[2], d_tf[3]);

    int tid = threadIdx.x;
    for (int k = 0; k < 4; ++k) {
        bf16_out[tid * 4 + k] = d_bf[k];
        tf32_out[tid * 4 + k] = d_tf[k];
    }
}
]=])

file(WRITE "${work}/driver.cpp" [=[
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

struct F2 { float x, y; };

static int chk(CUresult r, const char* w) {
    if (r == CUDA_SUCCESS) return 0;
    const char* s = nullptr; cuGetErrorString(r, &s);
    fprintf(stderr, "CUDA error at %s: %s (%d)\n", w, s ? s : "?", (int)r);
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const char* ptx_path = argv[1];
    int target_sm = std::atoi(argv[2]);

    if (chk(cuInit(0), "cuInit")) return 1;
    int count = 0;
    if (chk(cuDeviceGetCount(&count), "count")) return 1;
    CUdevice dev = -1;
    for (int i = 0; i < count; ++i) {
        CUdevice d; cuDeviceGet(&d, i);
        int maj = 0, min = 0;
        cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d);
        cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d);
        if (maj * 10 + min == target_sm) { dev = d; break; }
    }
    if (dev < 0) return 0;

    CUcontext ctx = nullptr;
    if (chk(cuDevicePrimaryCtxRetain(&ctx, dev), "retain")) return 1;
    if (chk(cuCtxSetCurrent(ctx), "setctx")) return 1;

    std::ifstream ifs(ptx_path);
    std::stringstream ss; ss << ifs.rdbuf();
    std::string ptx = ss.str();

    CUmodule mod = nullptr;
    if (chk(cuModuleLoadData(&mod, ptx.c_str()), "load")) return 1;

    // 1. vec2_and_math
    CUfunction f1 = nullptr;
    if (chk(cuModuleGetFunction(&f1, mod, "vec2_and_math"), "get f1")) return 1;
    constexpr int N = 64;
    std::vector<F2> hin(N), hout(N);
    for (int i = 0; i < N; ++i) hin[i] = {(float)i, (float)(i + 10)};
    CUdeviceptr din = 0, dout = 0, dmath = 0, diabs = 0;
    cuMemAlloc(&din, N * sizeof(F2));
    cuMemAlloc(&dout, N * sizeof(F2));
    cuMemAlloc(&dmath, N * sizeof(float));
    cuMemAlloc(&diabs, N * sizeof(int));
    cuMemcpyHtoD(din, hin.data(), N * sizeof(F2));
    int n_arg = N;
    void* a1[] = {&din, &dout, &dmath, &diabs, &n_arg};
    if (chk(cuLaunchKernel(f1, 1, 1, 1, N, 1, 1, 0, 0, a1, nullptr), "launch f1")) return 1;
    if (chk(cuCtxSynchronize(), "sync f1")) return 1;
    std::vector<float> hmath(N);
    std::vector<int> hiabs(N);
    cuMemcpyDtoH(hout.data(), dout, N * sizeof(F2));
    cuMemcpyDtoH(hmath.data(), dmath, N * sizeof(float));
    cuMemcpyDtoH(hiabs.data(), diabs, N * sizeof(int));
    for (int i = 0; i < N; ++i) {
        if (hout[i].x != (float)(i + 11) || hout[i].y != (float)(i * 2)) return 10;
        if (hmath[i] != -9.25f) { fprintf(stderr, "math got %f\n", hmath[i]); return 11; }
        if (hiabs[i] != 42 + i) return 12;
    }
    cuMemFree(din); cuMemFree(dout); cuMemFree(dmath); cuMemFree(diabs);

    // 2. tc_bf16_tf32
    CUfunction f2 = nullptr;
    if (chk(cuModuleGetFunction(&f2, mod, "tc_bf16_tf32"), "get f2")) return 1;
    CUdeviceptr dbf = 0, dtf = 0;
    cuMemAlloc(&dbf, 128 * sizeof(float));
    cuMemAlloc(&dtf, 128 * sizeof(float));
    void* a2[] = {&dbf, &dtf};
    if (chk(cuLaunchKernel(f2, 1, 1, 1, 32, 1, 1, 0, 0, a2, nullptr), "launch f2")) return 1;
    if (chk(cuCtxSynchronize(), "sync f2")) return 1;
    float hbf[128] = {}, htf[128] = {};
    cuMemcpyDtoH(hbf, dbf, sizeof(hbf));
    cuMemcpyDtoH(htf, dtf, sizeof(htf));
    for (int i = 0; i < 128; ++i) {
        if (hbf[i] != 16.0f) { fprintf(stderr, "bf16 got %f\n", hbf[i]); return 20; }
        if (htf[i] != 8.0f)  { fprintf(stderr, "tf32 got %f\n", htf[i]); return 21; }
    }
    cuMemFree(dbf); cuMemFree(dtf);
    cuModuleUnload(mod);
    cuDevicePrimaryCtxRelease(dev);
    fprintf(stdout, "[PTX-VEC2-MATH-MMA sm_%d] float2 + math + BF16(16.0) + TF32(8.0) PASS\n", target_sm);
    return 0;
}
]=])

list(GET cuda_inc 0 cuda_inc_first)
run(0 cl /nologo /utf-8 /std:c++17 /O2 "/I${cuda_inc_first}" "${work}/driver.cpp" "${cuda_lib}" "/Fe:${work}/driver.exe")
foreach(sm IN ITEMS 86 120)
  run(0 "${compiler}" --ptx "-arch=sm_${sm}" "${work}/kernels.cu" -o "${work}/k_${sm}.ptx")
  run(0 "${ptxas}" "-arch=sm_${sm}" "${work}/k_${sm}.ptx" -o "${work}/k_${sm}.cubin")
  run(0 "${work}/driver.exe" "${work}/k_${sm}.ptx" "${sm}")
  message(STATUS "${log}")
endforeach()

file(REMOVE_RECURSE "${work}")
message(STATUS "CUDA PTX float2, math intrinsics, and BF16/TF32 Tensor Core MMA passed on SM 86 & SM 120")
