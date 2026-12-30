// Compile the exact same kernel with NVCC and gpucc. Keep every output bit.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include "fp_ops.cu"

#define CHECK(call) do { if ((call)!=0) { std::fprintf(stderr,"failed %s\n",#call); return 2; } } while(0)
int main(int argc,char** argv) {
    if (argc!=3) return 2;
    int ndev=0, device=-1;
    CHECK(cudaGetDeviceCount(&ndev));
    for (int i=0;i<ndev;++i) {
        cudaDeviceProp p{};
        CHECK(cudaGetDeviceProperties(&p,i));
        if (10*p.major+p.minor==std::atoi(argv[2])) device=i;
    }
    if (device<0) return 77;
    CHECK(cudaSetDevice(device));
    constexpr int n=65536;
    float *a,*b,*c,*out,*ref;
    CHECK(cudaMallocManaged(&a,n*4));
    CHECK(cudaMallocManaged(&b,n*4));
    CHECK(cudaMallocManaged(&c,n*4));
    CHECK(cudaMallocManaged(&out,n*7*4));
    CHECK(cudaMallocManaged(&ref,n*7*4));
    unsigned seed=123;
    auto next=[&]() { seed=seed*1664525u+1013904223u; return seed; };
    constexpr unsigned bits[]={0,0x80000000,1,0x80000001,0x007fffff,0x00800000,
        0x3f800000,0xbf800000,0x3f800001,0x3f7fffff,0x33800000,0x7f7fffff,
        0xff7fffff,0x7f800000,0xff800000,0x7fc00001};
    for (int i=0;i<n;++i) {
        unsigned x=i<4096?bits[i%16]:next();
        unsigned y=i<4096?bits[(i/16)%16]:next();
        unsigned z=i<4096?bits[i/256]:next();
        std::memcpy(a+i,&x,4); std::memcpy(b+i,&y,4); std::memcpy(c+i,&z,4);
    }
    CHECK(cudaMemset(out,0x55,n*7*4));
    CHECK(cudaMemset(ref,0xaa,n*7*4));
    fp_ops<<<n/128,128>>>(a,b,c,ref);
    CHECK(cudaDeviceSynchronize());
    CUmodule mod;
    CUfunction fn;
    CHECK(cuModuleLoad(&mod,argv[1]));
    CHECK(cuModuleGetFunction(&fn,mod,"fp_ops"));
    void* args[]={&a,&b,&c,&out};
    CHECK(cuLaunchKernel(fn,n/128,1,1,128,1,1,0,nullptr,args,nullptr));
    CHECK(cudaDeviceSynchronize());
    int errors=0, distinct=0;
    for (int i=0;i<7*n;++i) {
        if (i%7==5 && std::memcmp(ref+i,ref+i+1,4)) ++distinct;
        if (std::memcmp(out+i,ref+i,4)) {
            if (errors<4) std::fprintf(stderr,"row %d op %d: %a vs %a\n",i/7,i%7,out[i],ref[i]);
            ++errors;
        }
    }
    std::printf("SM%s mismatch=%d/%d distinct fused results=%d\n",argv[2],errors,7*n,distinct);
    CHECK(cuModuleUnload(mod));
    CHECK(cudaFree(a)); CHECK(cudaFree(b)); CHECK(cudaFree(c));
    CHECK(cudaFree(out)); CHECK(cudaFree(ref));
    return errors || !distinct;
}
