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
    CHECK(cudaStreamDestroy(stream));
    int bad=compare("history",history,referenceHistory,3*stride);
    bad+=compare("raw",raw,refRaw,stride);
    bad+=compare("SiLU",silu,refSilu,stride);
    bad+=compare("softplus",gate,refGate,stride);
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
