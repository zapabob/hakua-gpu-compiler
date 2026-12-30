// Compare the actual Strata bodies with GPUCC inline PTX, including tail lanes.
#include "gr.cuh"
#include "strata/kernels/native_gr_postops.hpp"
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <initializer_list>
namespace reference {
#include "gr.reference.cuh"
}

#define CHECK(call) do { auto err=(call); if (err!=cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(err)); return 1; } } while(0)

static int compare(const char* label,const float* got,const float* ref,int n) {
    int bad=0;
    for (int i=0;i<n;++i) {
        if (!std::memcmp(got+i,ref+i,sizeof(float))) continue;
        if (!bad) std::fprintf(stderr,"%s[%d] GPUCC=%a NVCC=%a\n",label,i,got[i],ref[i]);
        ++bad;
    }
    std::printf("%s mismatch=%d/%d\n",label,bad,n);
    return bad;
}

static int verify(int device) {
    CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop,device));
    std::printf("GR %s Strata API\n",prop.name);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    constexpr int n=1031,hc=7,tokens=5,rows=n*hc,stride=rows+19,len=stride*tokens;
    constexpr float scale=1.0f/hc;
    float *buf;
    CHECK(cudaMallocManaged(&buf,8*len*sizeof(float)));
    float *x=buf,*gate=x+len,*refGate=gate+len,*out=refGate+len,*ref=out+len;
    float *block=ref+len,*inject=block+len,*saved=inject+len;
    unsigned seed=37;
    for (int i=0;i<8*len;++i) {
        seed=1664525u*seed+1013904223u;
        buf[i]=float(int(seed>>8)-8388608)*0x1p-20f;
    }
    block[0]=-0.0f;
    block[1]=0x1p-149f;
    int bad=0;
    using namespace strata::kernels;
    std::memcpy(out,block,len*sizeof(float));
    std::memcpy(ref,block,len*sizeof(float));
    native_gr_down_silu(out,len,hc,stream);
    reference::down_silu<<<(len+255)/256,256,0,stream>>>(ref,len,scale);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
    bad+=compare("down_silu",out,ref,len);
    const dim3 grid((n+255)/256,tokens);
    for (bool fused : {false,true}) {
        std::memcpy(gate,block,len*sizeof(float));
        std::memcpy(refGate,block,len*sizeof(float));
        std::fill_n(out,len,-123.f);
        std::fill_n(ref,len,-123.f);
        native_gr_pre_gated_multi(x,gate,out,n,hc,tokens,fused,stream);
        if (fused) reference::pre_gated<true><<<grid,256,0,stream>>>(x,refGate,ref,n,hc,scale);
        else reference::pre_gated<false><<<grid,256,0,stream>>>(x,refGate,ref,n,hc,scale);
        CHECK(cudaGetLastError());
        CHECK(cudaStreamSynchronize(stream));
        bad+=compare("gate",gate,refGate,len);
        bad+=compare(fused?"mixed fused":"mixed separate",out,ref,len);
        if (!fused) std::memcpy(saved,ref,n*tokens*sizeof(float));
        else if (!std::memcmp(saved,ref,n*tokens*sizeof(float))) {
            std::fprintf(stderr,"fixture failed to distinguish fused and separate rounding\n");
            return 1;
        }
    }
    const dim3 full((rows+255)/256,tokens);
    for (bool padded : {false,true}) {
        std::memcpy(out,x,len*sizeof(float));
        std::memcpy(ref,x,len*sizeof(float));
        if (padded) {
            native_gr_post_multi(out,block,inject,out,n,hc,tokens,stride,n+3,hc+2,stream);
            reference::post_multi<<<full,256,0,stream>>>(ref,block,inject,ref,n,hc,scale,stride,n+3,hc+2);
        } else {
            native_gr_post_multi(x,block,inject,out,n,hc,tokens,stream);
            reference::post<<<full,256,0,stream>>>(x,block,inject,ref,n,hc,scale);
        }
        CHECK(cudaGetLastError());
        CHECK(cudaStreamSynchronize(stream));
        bad+=compare(padded?"post_multi in-place":"post",out,ref,len);
    }
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaFree(buf));
    return bad!=0;
}
int main() {
    int count=0;
    CHECK(cudaGetDeviceCount(&count));
    if (!count) return 1;
    int bad=0;
    for (int i=0;i<count;++i) {
        bad+=verify(i);
    }
    return bad!=0;
}
