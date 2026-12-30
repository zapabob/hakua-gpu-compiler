// Compare the actual Strata bodies with GPUCC inline PTX, including tail lanes.
#include "elementwise.cuh"
#include "strata/kernels/elementwise.hpp"
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <initializer_list>
namespace reference {
#include "elementwise.reference.cuh"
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
    std::printf("Elementwise %s Strata API\n",prop.name);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    constexpr int n=65539, size=n+256, blocks=(n+255)/256;
    float *buf;
    uint8_t *codes;
    CHECK(cudaMallocManaged(&buf,4*size*sizeof(float)));
    CHECK(cudaMallocManaged(&codes,n));
    float *out=buf, *ref=buf+size, *scales=ref+size, *offsets=scales+size;
    unsigned seed=37;
    for (int i=0;i<size;++i) {
        seed=1664525u*seed+1013904223u;
        if (i<n) codes[i]=uint8_t(seed>>24);
        scales[i]=float(int(seed>>8)-8388608)*0x1p-21f;
        offsets[i]=float(int(seed>>9)-4194304)*0x1p-19f;
    }
    int bad=0;
    using namespace strata::kernels;
    for (int bits : {1,2,4,8}) {
        for (bool bias : {false,true}) {
            std::fill_n(out,size,-999.f);
            std::fill_n(ref,size,-999.f);
            const float *offset=bias?offsets:nullptr;
            embedding_gather(codes,scales,offset,n,bits,-3,37,out,stream);
            reference::embedding_gather_kernel<<<blocks,256,0,stream>>>(codes,scales,offset,n,bits,-3,37,ref);
            CHECK(cudaGetLastError());
            CHECK(cudaStreamSynchronize(stream));
            bad+=compare(bias?"embedding with offsets":"embedding without offsets",out,ref,size);
        }
    }
    scale_inplace(out,n,-1.125f,stream);
    reference::scale_kernel<<<blocks,256,0,stream>>>(ref,n,-1.125f);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
    bad+=compare("scale",out,ref,size);
    add_inplace(out,scales,n,stream);
    reference::add_kernel<<<blocks,256,0,stream>>>(ref,scales,n);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
    bad+=compare("add",out,ref,size);
    out[0]=ref[0]=-0.0f;
    out[1]=ref[1]=0x1p-149f;
    out[2]=ref[2]=-750.f;
    silu_inplace(out,n,stream);
    reference::silu_kernel<<<blocks,256,0,stream>>>(ref,n);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
    bad+=compare("silu",out,ref,size);
    CHECK(cudaFree(codes));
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
