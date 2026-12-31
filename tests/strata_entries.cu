// Exercise the inline bodies that go into the two Strata translation units.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <initializer_list>
#include <cstdio>
#include <cstring>
#include "hy4.cuh"
using namespace gpucc_hy4;
#ifdef TEST_HY4_EMBED
#ifndef GPUCC_DIRECT_HY4
#include "hy4_embed.cuh"
#endif
#endif
#ifdef TEST_NCX
#include "ncx.cuh"
using namespace gpucc_ncx;
#endif
namespace reference {
#ifdef TEST_HY4_EMBED
#include "hy4_embed.reference.cuh"
#endif
#define __shfl_xor(value, offset) __shfl_xor_sync(0xffffffffu, value, offset, 32)
#include "hy4.reference.cuh"
#undef __shfl_xor
#ifdef TEST_NCX
namespace sm {
__device__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
}
#include "ncx.reference.cuh"
#endif
}

#ifdef GPUCC_DIRECT_HY4
#include "hy4_gpu.h"
#include "hy4_embed.cuh"
#define RUN_EMBED(kernel, grid, ...) hipLaunchKernelGGL(gpucc_hy4_embed::kernel, dim3(grid), dim3(256), 0, nullptr, __VA_ARGS__)
#else
#define RUN_EMBED(kernel, grid, ...) gpucc_hy4_embed::kernel<<<grid,256>>>(__VA_ARGS__)
#endif

static int mismatches;
template<class T>
static void compare(const char* name, const T* got, const T* expected, int count) {
    int bad=0;
    for (int i=0;i<count;++i) {
        if (!std::memcmp(got+i,expected+i,sizeof(T))) continue;
        if (!bad) {
            unsigned g=0,e=0;
            std::memcpy(&g,got+i,sizeof(T));
            std::memcpy(&e,expected+i,sizeof(T));
            std::fprintf(stderr,"%s[%d] gpucc=%08x nvcc=%08x\n",name,i,g,e);
        }
        ++bad;
    }
    std::printf("%s mismatched=%d/%d\n",name,bad,count);
    mismatches+=bad;
}

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); return 1; } } while (0)
#define SYNC() do { CHECK(cudaGetLastError() == cudaSuccess); CHECK(cudaDeviceSynchronize() == cudaSuccess); } while (0)
#ifdef TEST_HY4_EMBED
static int check_hy4_embed() {
    constexpr int tokens=3, n=tokens*4*3072, guard=64, size=n+guard;
    constexpr int packed=tokens*(1536+2*16);
    uint8_t* weights;
    int32_t* ids;
    float *actual,*expected,*input;
    __half *half,*ref_half;
    uint32_t *words,*ref_words;
    CHECK(cudaMallocManaged(&weights,2*12*262)==cudaSuccess);
    CHECK(cudaMallocManaged(&ids,tokens*16*sizeof(int32_t))==cudaSuccess);
    CHECK(cudaMallocManaged(&actual,size*sizeof(float))==cudaSuccess);
    CHECK(cudaMallocManaged(&expected,size*sizeof(float))==cudaSuccess);
    CHECK(cudaMallocManaged(&input,size*sizeof(float))==cudaSuccess);
    CHECK(cudaMallocManaged(&half,size*sizeof(__half))==cudaSuccess);
    CHECK(cudaMallocManaged(&ref_half,size*sizeof(__half))==cudaSuccess);
    CHECK(cudaMallocManaged(&words,(packed+guard)*sizeof(uint32_t))==cudaSuccess);
    CHECK(cudaMallocManaged(&ref_words,(packed+guard)*sizeof(uint32_t))==cudaSuccess);
    for (int i=0;i<24*262;++i) weights[i]=uint8_t(i*31);
    for (int i=0;i<24;++i) {
        weights[i*262]=uint8_t(i);
        weights[i*262+1]=i%2?0xbc:0x38;
    }
    for (int i=0;i<tokens*16;++i) ids[i]=i<tokens?(i+1)%2:-i;
    for (int i=0;i<size;++i) {
        actual[i]=expected[i]=123.5f;
        input[i]=float(i%257-128)/31.0f;
        half[i]=ref_half[i]=__float2half(-111.0f);
    }
    for (int i=0;i<packed+guard;++i) words[i]=ref_words[i]=0xdeadbeefu;
    RUN_EMBED(k_embed_hc,tokens+1,weights,ids,actual,tokens);
    reference::k_embed_hc<<<tokens+1,256>>>(weights,ids,expected,tokens);
    SYNC();
    compare("hy4 embedding",actual,expected,size);
    RUN_EMBED(k_hyb_pack,(packed+255)/256,actual,ids,input,words,tokens);
    reference::k_hyb_pack<<<(packed+255)/256,256>>>(expected,ids,input,ref_words,tokens);
    SYNC();
    compare("hy4 pack",words,ref_words,packed+guard);
    RUN_EMBED(k_f2h,n/256+1,actual,half,n);
    reference::k_f2h<<<n/256+1,256>>>(expected,ref_half,n);
    SYNC();
    compare("hy4 half",half,ref_half,size);
    RUN_EMBED(k_add_f2h,n/256+1,actual,input,half,n);
    reference::k_add_f2h<<<n/256+1,256>>>(expected,input,ref_half,n);
    SYNC();
    compare("hy4 sum",actual,expected,size);
    compare("hy4 fused half",half,ref_half,size);
    cudaFree(ref_words); cudaFree(words); cudaFree(ref_half); cudaFree(half);
    cudaFree(input); cudaFree(expected); cudaFree(actual); cudaFree(ids); cudaFree(weights);
    return mismatches!=0;
}
#endif
int main() {
#ifdef GPUCC_TEST_SM
    int count=0, selected=-1;
    CHECK(cudaGetDeviceCount(&count)==cudaSuccess);
    for (int device=0;device<count;++device) {
        cudaDeviceProp prop{};
        CHECK(cudaGetDeviceProperties(&prop,device)==cudaSuccess);
        if (10*prop.major+prop.minor==GPUCC_TEST_SM) {
            selected=device;
            std::printf("Strata entries sm_%d on %s\n",GPUCC_TEST_SM,prop.name);
            break;
        }
    }
    if (selected<0) {
        std::fprintf(stderr,"No visible device for sm_%d\n",GPUCC_TEST_SM);
        return 1;
    }
    CHECK(cudaSetDevice(selected)==cudaSuccess);
#endif
#ifdef TEST_HY4_EMBED
    CHECK(check_hy4_embed()==0);
#endif
    int* ids;
    float* x;
    __half* y;
    CHECK(cudaMallocManaged(&ids, 128*sizeof(int)) == cudaSuccess);
    CHECK(cudaMallocManaged(&x, 256*sizeof(float)) == cudaSuccess);
    CHECK(cudaMallocManaged(&y, 130*sizeof(__half)) == cudaSuccess);
    ids[0] = 0;
    k_hy4_arch_probe<<<1,1>>>(nullptr);
    CHECK(cudaGetLastError()==cudaSuccess);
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
    // Compare output representations, including signed zeros, across
    // many independent reductions, ties, magnitudes and partial blocks.
    constexpr int rows=128, cols=2048, n=rows*cols;
    float* data;
    int *a, *ref;
    __half *ha, *hr;
    CHECK(cudaMallocManaged(&data,n*sizeof(float))==cudaSuccess);
    CHECK(cudaMallocManaged(&a,n*sizeof(int))==cudaSuccess);
    CHECK(cudaMallocManaged(&ref,n*sizeof(int))==cudaSuccess);
    CHECK(cudaMallocManaged(&ha,n*sizeof(__half))==cudaSuccess);
    CHECK(cudaMallocManaged(&hr,n*sizeof(__half))==cudaSuccess);
    a[0]=ref[0]=0;
    k_hy4_arch_probe<<<1,1>>>(a);
    reference::k_hy4_arch_probe<<<1,1>>>(ref);
    SYNC();
    compare("probe",a,ref,1);
    unsigned seed=7;
    for (int i=0;i<n;++i) {
        seed=1664525u*seed+1013904223u;
        data[i]=float(int(seed>>12)-524288)*(1.f/65536.f);
        if ((i%cols)<64 && (i/cols)%2) data[i]+=14.f;
    }
    for (int i=0;i<rows*64;++i) a[i]=ref[i]=63-i%64;
    k_dfly_logp_top64<<<rows,1024>>>(data,cols,a,ha,ha+rows*64);
    reference::k_dfly_logp_top64<<<rows,1024>>>(data,cols,ref,hr,hr+rows*64);
    SYNC();
    compare("top64-index",a,ref,rows*64);
    compare("top64-logp",ha,hr,rows*64);
    compare("top64-tail",ha+rows*64,hr+rows*64,rows);
#ifdef TEST_NCX
    auto* ba=reinterpret_cast<__nv_bfloat16*>(ha);
    auto* br=reinterpret_cast<__nv_bfloat16*>(hr);
    auto* fa=reinterpret_cast<float*>(a);
    auto* fr=reinterpret_cast<float*>(ref);
    data[0]=-0.f;
    data[1]=0.f;
    k_f32_to_bf16_sm120<<<n/256,256>>>(data,ba,n);
    reference::k_f32_to_bf16_sm120<<<n/256,256>>>(data,br,n);
    SYNC();
    compare("f32-bf16",ba,br,n);
    k_bf16_to_f32_sm120<<<n/256,256>>>(br,fa,n);
    reference::k_bf16_to_f32_sm120<<<n/256,256>>>(br,fr,n);
    SYNC();
    compare("bf16-f32",fa,fr,n);
    k_bf16_scale_to_f32_sm120<<<n/256,256>>>(br,fa,n,1.2345f);
    reference::k_bf16_scale_to_f32_sm120<<<n/256,256>>>(br,fr,n,1.2345f);
    SYNC();
    compare("bf16-scale",fa,fr,n);
    for (float cap : {0.f,2.f,3.14159f}) {
        k_bf16_relu2_to_f32_sm120<<<n/256,256>>>(br,fa,n,cap);
        reference::k_bf16_relu2_to_f32_sm120<<<n/256,256>>>(br,fr,n,cap);
        SYNC();
        compare("bf16-relu2",fa,fr,n);
    }
    k_bf16_to_f16_sm120<<<n/256,256>>>(br,ha,n);
    reference::k_bf16_to_f16_sm120<<<n/256,256>>>(br,reinterpret_cast<__half*>(ref),n);
    SYNC();
    compare("bf16-f16",ha,reinterpret_cast<__half*>(ref),n);
#endif
    cudaFree(data); cudaFree(a); cudaFree(ref); cudaFree(ha); cudaFree(hr);
    CHECK(!mismatches);
    cudaFree(x);
    cudaFree(y);
    cudaFree(ids);
    puts("Strata inline GPU kernels passed");
}
