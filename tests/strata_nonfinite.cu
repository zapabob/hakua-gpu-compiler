#include "nonfinite.cuh"
#include "strata/kernels/verify_kernels.hpp"
#include <cstdio>
#include <vector>

namespace reference {
using strata::kernels::kNonfiniteBlocks;
#include "nonfinite.reference.cuh"
}

#define CHECK(call) do { auto err=(call); if (err!=cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(err)); return 1; } } while(0)

int main() {
    constexpr int blocks=strata::kernels::kNonfiniteBlocks, rows=7;
    constexpr unsigned patterns[]={0x80000000u,1,0x7f7fffffu,0x7f800000u,
                                   0xff800000u,0x7fc00042u,0x7f800001u};
    int devices=0, tested=0;
    CHECK(cudaGetDeviceCount(&devices));
    for (int dev=0;dev<devices;++dev) {
        cudaDeviceProp props{};
        CHECK(cudaGetDeviceProperties(&props,dev));
        int sm=10*props.major+props.minor;
        if (sm!=86 && sm!=120) continue;
        CHECK(cudaSetDevice(dev));
        cudaStream_t st;
        CHECK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
        float* x;
        unsigned *got,*ref;
        constexpr size_t bytes=rows*blocks*sizeof(unsigned);
        CHECK(cudaMalloc(&x,rows*8193*sizeof(float)));
        CHECK(cudaMalloc(&got,bytes));
        CHECK(cudaMalloc(&ref,bytes));
        int checked=0;
        for (int n : {1,257,4095,4096,8193}) {
            int per=(n+blocks-1)/blocks;
            std::vector<unsigned> bits(rows*n,0x3f800000u), expected(rows*blocks);
            for (int row=0;row<rows;++row) {
                for (int col : {n-1,per,255,256}) {
                    if (col>=n) continue;
                    bits[row*n+col]=patterns[row];
                    if ((patterns[row]&0x7f800000u)==0x7f800000u) expected[row*blocks+col/per]=1;
                }
            }
            CHECK(cudaMemcpyAsync(x,bits.data(),bits.size()*sizeof(unsigned),cudaMemcpyHostToDevice,st));
            CHECK(cudaMemsetAsync(got,0xff,bytes,st));
            CHECK(cudaMemsetAsync(ref,0xfe,bytes,st));
            if (n==8193) {
                // Exercise graph replay after the module has been initialised.
                cudaGraph_t graph;
                cudaGraphExec_t exec;
                CHECK(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
                strata::kernels::logits_nonfinite_rows(x,rows,n,got,st);
                CHECK(cudaStreamEndCapture(st,&graph));
                CHECK(cudaGraphInstantiate(&exec,graph,0));
                CHECK(cudaGraphLaunch(exec,st));
                CHECK(cudaMemsetAsync(got,0xff,bytes,st));
                CHECK(cudaGraphLaunch(exec,st));
                CHECK(cudaGraphExecDestroy(exec));
                CHECK(cudaGraphDestroy(graph));
            } else {
                strata::kernels::logits_nonfinite_rows(x,rows,n,got,st);
            }
            reference::logits_nonfinite_kernel<<<dim3(blocks,rows),256,0,st>>>(x,n,per,ref);
            CHECK(cudaGetLastError());
            std::vector<unsigned> actual(rows*blocks), baseline(rows*blocks);
            CHECK(cudaMemcpyAsync(actual.data(),got,bytes,cudaMemcpyDeviceToHost,st));
            CHECK(cudaMemcpyAsync(baseline.data(),ref,bytes,cudaMemcpyDeviceToHost,st));
            CHECK(cudaStreamSynchronize(st));
            if (actual!=expected || baseline!=expected) {
                std::fprintf(stderr,"sm_%d nonfinite mismatch at width %d\n",sm,n);
                return 1;
            }
            checked+=rows*blocks;
        }
        CHECK(cudaFree(ref));
        CHECK(cudaFree(got));
        CHECK(cudaFree(x));
        CHECK(cudaStreamDestroy(st));
        std::printf("sm_%d Strata logits_nonfinite_rows: %d flags match NVCC and CPU\n",sm,checked);
        ++tested;
    }
    return tested ? 0 : 77;
}
