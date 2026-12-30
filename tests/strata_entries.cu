// Exercise the inline bodies that go into the two Strata translation units.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <initializer_list>
#include <cstdio>
#include "hy4.cuh"
using namespace gpucc_hy4;
#ifdef TEST_NCX
#include "ncx.cuh"
using namespace gpucc_ncx;
#endif
#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); return 1; } } while (0)
#define SYNC() CHECK(cudaDeviceSynchronize() == cudaSuccess)
int main() {
    int* ids;
    float* x;
    __half* y;
    CHECK(cudaMallocManaged(&ids, 128*sizeof(int)) == cudaSuccess);
    CHECK(cudaMallocManaged(&x, 256*sizeof(float)) == cudaSuccess);
    CHECK(cudaMallocManaged(&y, 130*sizeof(__half)) == cudaSuccess);
    ids[0] = 0;
    k_hy4_arch_probe<<<1,1>>>(nullptr);
    k_hy4_arch_probe<<<1,1>>>(ids);
    SYNC();
    CHECK(ids[0] == 1);
    for (int i=0; i<128; ++i) {
        ids[i] = 63-i%64;
        x[i] = 0;
        x[i+128] = float(i%64)/32;
    }
    k_dfly_logp_top64<<<2,1024>>>(x,128,ids,y,y+128);
    SYNC();
    double sum = 0;
    for (int i=128; i<256; ++i) sum += std::exp(double(x[i]));
    for (int i=0; i<64; ++i) {
        CHECK(ids[i]==i && ids[i+64]==63-i);
        CHECK(std::abs(__half2float(y[i])+std::log(128.0))<0.003);
        CHECK(std::abs(__half2float(y[i+64])-x[191-i]+std::log(sum))<0.003);
    }
    CHECK(__half2float(y[128])==0.5f && __half2float(y[129])==0.5f);
#ifdef TEST_NCX
    __nv_bfloat16* b;
    CHECK(cudaMallocManaged(&b, 128*sizeof(*b)) == cudaSuccess);
    for (int i=0; i<128; ++i) x[i] = float(i-63)/16;
    k_f32_to_bf16_sm120<<<2,64>>>(x,b,127);
    k_bf16_to_f16_sm120<<<2,64>>>(b,y,127);
    k_bf16_to_f32_sm120<<<2,64>>>(b,x+128,127);
    SYNC();
    for (int i=0; i<127; ++i) CHECK(x[i]==x[i+128] && __half2float(y[i])==x[i]);
    k_bf16_scale_to_f32_sm120<<<2,64>>>(b,x+128,127,2.5f);
    SYNC();
    for (int i=0; i<127; ++i) CHECK(x[i]*2.5f==x[i+128]);
    for (float cap : {0.f, 2.f}) {
        k_bf16_relu2_to_f32_sm120<<<2,64>>>(b,x+128,127,cap);
        SYNC();
        for (int i=0; i<127; ++i) {
            float v = fmaxf(0.f,x[i]);
            if (cap>0) v = cap*tanhf(v/cap);
            if (fabsf(v*v-x[i+128])>=1e-5f) fprintf(stderr,"cap=%f i=%d ref=%f got=%f\n",cap,i,v*v,x[i+128]);
            CHECK(fabsf(v*v-x[i+128])<1e-5f);
        }
    }
    cudaFree(b);
#endif
    cudaFree(x);
    cudaFree(y);
    cudaFree(ids);
    puts("Strata inline GPU kernels passed");
}
