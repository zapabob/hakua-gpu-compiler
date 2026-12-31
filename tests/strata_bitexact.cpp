// Compare production Driver API bridges with NVCC on the same GPU.
#include "strata/kernels/dequant_s2.hpp"
#include "strata/kernels/s2_gemv.hpp"
#ifdef GPUCC_BF16
#include "strata/kernels/bf16_gemv.hpp"
#endif
#ifdef GPUCC_PACKED_S2
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#endif
#include "strata/kernels/native_gr_norm.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <initializer_list>

namespace nvcc_reference::kernels {
#ifdef GPUCC_BF16
void bf16_gemv(const uint16_t*,const uint16_t*,float*,int64_t,int64_t,void*);
void bf16_gemv_split(const uint16_t*,const uint16_t*,float*,int64_t,int64_t,int,void*);
void bf16_gemv_pair(const uint16_t*,const uint16_t*,float*,int64_t,const uint16_t*,float*,int64_t,int64_t,void*);
#endif
#ifdef GPUCC_PACKED_S2
void s2_gemv_quads(const uint16_t*,const uint8_t*,const float*,float*,int64_t,int64_t,int);
void s2_gemv_q8(const uint8_t*,const uint8_t*,const float*,float*,int64_t,int64_t,int,void*);
#endif
void dequant_s2(const uint8_t*, const float*, float*, int64_t);
void s2_gemv(const uint16_t*, const uint8_t*, const float*, float*, int64_t, int64_t);
void native_gr_rms_norm_weighted_multi(const float*, const float*, float*, int, int, int, float, void*);
}
static void check(cudaError_t e) {
    if (e!=cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(e));
        std::exit(2);
    }
}
template<typename T> static T* buffer(int n) {
    T* p;
    check(cudaMallocManaged(&p,n*sizeof(T)));
    return p;
}
static int compare(const char* name,const float* actual,const float* expected,int n) {
    check(cudaDeviceSynchronize());
    int bad=0;
    for (int i=0;i<n;++i) {
        if (!std::memcmp(actual+i,expected+i,sizeof(float))) continue;
        if (!bad) std::fprintf(stderr,"%s[%d] gpucc=%a nvcc=%a\n",name,i,actual[i],expected[i]);
        ++bad;
    }
    std::printf("%s mismatched=%d/%d\n",name,bad,n);
    return bad;
}
int main() {
    namespace gpu=strata::kernels;
    namespace ref=nvcc_reference::kernels;
    int devices=0;
    check(cudaGetDeviceCount(&devices));
    if (!devices) return 2;
    int errors=0;
    for (int device=0;device<devices;++device) {
        check(cudaSetDevice(device));
        std::printf("GPU %d\n",device);
        constexpr int cols=2560, rows=257, total=cols*rows, groups=total/64;
        auto* actual=buffer<float>(total);
        auto* expected=buffer<float>(total);
        auto* scales=buffer<float>(groups);
        auto* codes=buffer<uint8_t>(total/4);
        auto* x=buffer<uint16_t>(cols);
        auto* input=buffer<float>(total);
        auto* gain=buffer<float>(total);
        unsigned seed=31;
        auto next=[&]() { seed=1664525u*seed+1013904223u; return seed; };
        for (int i=0;i<groups;++i) scales[i]=float(next()>>8)/17345671.f;
        for (int i=0;i<total/4;++i) codes[i]=uint8_t(next()>>24);
        for (int i=0;i<cols;++i) x[i]=uint16_t(0x2800+(next()%0x1800)) | ((i&1)<<15);
        for (int i=0;i<total;++i) {
            input[i]=float(int(next()>>8)-8388608)/1734567.f;
            gain[i]=float(next()>>8)/15345679.f;
        }
        auto clear=[&](){
            check(cudaMemset(actual,0xff,total*sizeof(float)));
            check(cudaMemset(expected,0x7f,total*sizeof(float)));
        };
        clear();
        gpu::dequant_s2(codes,scales,actual,groups);
        ref::dequant_s2(codes,scales,expected,groups);
        errors+=compare("S2 dequant",actual,expected,total);
        clear();
        gpu::s2_gemv(x,codes,scales,actual,cols,rows);
        ref::s2_gemv(x,codes,scales,expected,cols,rows);
        errors+=compare("S2 GEMV",actual,expected,rows);
#ifdef GPUCC_BF16
        auto* bfx=buffer<uint16_t>(cols);
        auto* weights=buffer<uint16_t>(total);
        for (int i=0;i<total;++i) weights[i]=uint16_t(0x3a00+(next()%0x600)) | ((i&1)<<15);
        for (int i=0;i<cols;++i) bfx[i]=uint16_t(0x3b00+(next()%0x500)) | ((i&2)<<14);
        constexpr int width=cols-3;
        for (int count : {1,63,64,rows}) {
            clear();
            gpu::bf16_gemv(bfx,weights,actual,width,count,nullptr);
            ref::bf16_gemv(bfx,weights,expected,width,count,nullptr);
            errors+=compare("BF16 GEMV",actual,expected,count);
        }
        cudaStream_t bfStream;
        check(cudaStreamCreateWithFlags(&bfStream,cudaStreamNonBlocking));
        for (int threads : {32,64,256}) {
            clear();
            check(cudaDeviceSynchronize());
            gpu::bf16_gemv_split(bfx,weights,actual,width,rows,threads,bfStream);
            ref::bf16_gemv_split(bfx,weights,expected,width,rows,threads,bfStream);
            errors+=compare("BF16 split",actual,expected,rows);
        }
        clear();
        check(cudaDeviceSynchronize());
        gpu::bf16_gemv_pair(bfx,weights,actual,63,weights+width,actual+63,129,width,bfStream);
        ref::bf16_gemv_pair(bfx,weights,expected,63,weights+width,expected+63,129,width,bfStream);
        errors+=compare("BF16 pair",actual,expected,192);
        check(cudaStreamDestroy(bfStream));
        check(cudaFree(bfx));
        check(cudaFree(weights));
#endif
#ifdef GPUCC_PACKED_S2
        auto* q8=buffer<uint8_t>(cols/32*34);
        for (int i=0;i<cols/32;++i) {
            std::memcpy(q8+i*34,x+i,2);
            for (int j=0;j<32;++j) q8[i*34+2+j]=uint8_t(i*32+j);
        }
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        for (int threads : {32,128,256}) {
            clear();
            gpu::s2_gemv_quads(x,codes,scales,actual,cols,rows,threads);
            ref::s2_gemv_quads(x,codes,scales,expected,cols,rows,threads);
            errors+=compare("S2 quads",actual,expected,rows);
            clear();
            check(cudaDeviceSynchronize());
            auto st=threads==32?nullptr:stream;
            gpu::s2_gemv_q8(q8,codes,scales,actual,cols,rows,threads,st);
            ref::s2_gemv_q8(q8,codes,scales,expected,cols,rows,threads,st);
            errors+=compare("S2 Q8",actual,expected,rows);
        }
        check(cudaStreamDestroy(stream));
        check(cudaFree(q8));
#endif
        for (int width : {257,1024,2051}) {
            clear();
            gpu::native_gr_rms_norm_weighted_multi(input,gain,actual,width,5,3,1e-5f,nullptr);
            ref::native_gr_rms_norm_weighted_multi(input,gain,expected,width,5,3,1e-5f,nullptr);
            errors+=compare("RMSNorm",actual,expected,width*15);
        }
        check(cudaFree(input)); check(cudaFree(gain)); check(cudaFree(x));
        check(cudaFree(codes)); check(cudaFree(scales));
        check(cudaFree(actual)); check(cudaFree(expected));
    }
    return errors!=0;
}
