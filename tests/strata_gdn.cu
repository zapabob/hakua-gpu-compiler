// Compare the actual Strata bodies with GPUCC inline PTX, including tail lanes.
#include "gdn.cuh"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <initializer_list>
namespace reference {
#include "gdn.reference.cuh"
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

static int verify(int device,bool viaHost) {
    CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop,device));
    std::printf("GDN %s %s\n",prop.name,viaHost?"Strata API":"direct");
    const int n=viaHost?65535:65539, stride=n+256, threads=256, grid=(n+threads-1)/threads;
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    float *buf;
    CHECK(cudaMallocManaged(&buf,18*stride*sizeof(float)));
    float *history=buf,*referenceHistory=buf+3*stride,*input=buf+6*stride;
    float *weights=buf+7*stride,*raw=buf+11*stride,*silu=buf+12*stride;
    float *refRaw=buf+13*stride,*refSilu=buf+14*stride,*gate=buf+15*stride;
    float *refGate=buf+16*stride,*dt=buf+17*stride;
    unsigned seed=1;
    for (int i=0;i<18*stride;++i) {
        seed=1664525u*seed+1013904223u;
        buf[i]=float(int(seed>>8)-8388608)*0.00000095f;
    }
    std::memcpy(referenceHistory,history,3*stride*sizeof(float));
    const float edge[]={-INFINITY,-100.0f,-20.0f,-0.0f,0.0f,19.999998f,20.0f,20.000002f,INFINITY,NAN};
    for (int i=0;i<10;++i) { input[i]=viaHost && !std::isfinite(edge[i]) ? -80.0f : edge[i]; dt[i]=0; }
    for (float* p:{raw,silu,refRaw,refSilu,gate,refGate}) {
        std::memset(p,(p==raw || p==silu || p==gate)?0x55:0xaa,n*sizeof(float));
        std::memset(p+n,0x77,(stride-n)*sizeof(float));
    }
    if (viaHost) strata::kernels::native_gdn_conv_silu(history,input,weights,raw,silu,n,4,stream);
    else gpucc_gdn::conv_silu<<<grid,threads,0,stream>>>(history,input,weights,raw,silu,n);
    CHECK(cudaGetLastError());
    reference::conv_silu<<<grid,threads,0,stream>>>(referenceHistory,input,weights,refRaw,refSilu,n);
    CHECK(cudaGetLastError());
    if (viaHost) strata::kernels::native_gdn_gate(input,dt,weights,gate,n,stream);
    else gpucc_gdn::gate_softplus<<<grid,threads,0,stream>>>(input,dt,weights,gate,n);
    CHECK(cudaGetLastError());
    reference::gate_softplus<<<grid,threads,0,stream>>>(input,dt,weights,refGate,n);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));

    int bad=compare("history",history,referenceHistory,3*stride);
    bad+=compare("raw",raw,refRaw,stride);
    bad+=compare("SiLU",silu,refSilu,stride);
    bad+=compare("softplus",gate,refGate,stride);
    constexpr int heads=257, width=128, elements=heads*width;
    constexpr float epsilon=1.0e-5f;
    // Exercise zero rows and cross-warp reductions. The two in-place
    // operators receive independent copies of the same input.
    for (int i=0;i<width;++i) input[width+i]=0.0f;
    for (float* dst:{raw,refRaw,silu,refSilu})
        std::memcpy(dst,input,n*sizeof(float));
    std::memset(gate,0x55,elements*sizeof(float));
    std::memset(refGate,0xaa,elements*sizeof(float));
    float factor=1.0f/std::sqrt(float(width));
    if (viaHost) {
        strata::kernels::native_gdn_l2_norm(raw,heads,width,epsilon,stream);
        strata::kernels::native_gdn_beta_gate(silu,n,stream);
        strata::kernels::native_gdn_out_norm(input,dt,weights,gate,heads,width,epsilon,stream);
    } else {
        gpucc_gdn::l2_norm<<<heads,256,0,stream>>>(raw,epsilon/width,factor);
        CHECK(cudaGetLastError());
        gpucc_gdn::beta_sigmoid<<<grid,256,0,stream>>>(silu,n);
        CHECK(cudaGetLastError());
        gpucc_gdn::out_norm<<<heads,256,0,stream>>>(input,dt,weights,gate,epsilon);
        CHECK(cudaGetLastError());
    }
    reference::l2_norm<<<heads,256,0,stream>>>(refRaw,epsilon/width,factor);
    CHECK(cudaGetLastError());
    reference::beta_sigmoid<<<grid,256,0,stream>>>(refSilu,n);
    CHECK(cudaGetLastError());
    reference::out_norm<<<heads,256,0,stream>>>(input,dt,weights,refGate,epsilon);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
    bad+=compare("l2_norm",raw,refRaw,elements);
    bad+=compare("beta_sigmoid",silu,refSilu,stride);
    bad+=compare("out_norm",gate,refGate,elements);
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
        bad+=verify(i,false);
        bad+=verify(i,true);
    }
    return bad!=0;
}
