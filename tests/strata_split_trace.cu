#include "kernels.hpp"
#include <cstdio>
#include <vector>

namespace reference {
#include "split_trace.reference.cuh"
}

#define CHECK(call) do { auto e=(call); if (e!=cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e)); return 1; } } while(0)

static int exercise(int n, unsigned long long start) {
    using U64=unsigned long long;
    constexpr int experts=67, layer=0xabcd;
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    int* input;
    unsigned* histogram;
    unsigned* trace;
    U64* length;
    CHECK(cudaMalloc(&input,n*sizeof(int)));
    CHECK(cudaMalloc(&histogram,experts*sizeof(unsigned)));
    CHECK(cudaMalloc(&trace,(n+32)*sizeof(unsigned)));
    CHECK(cudaMalloc(&length,sizeof(U64)));
    std::vector<int> ids(n);
    std::vector<unsigned> expected(experts), counts(experts), result(n+32);
    for (int i=0;i<n;++i) {
        ids[i]=(i*31)%experts;
        ++expected[ids[i]];
    }
    // The non-blocking stream has no ordering dependency on the default stream.
    CHECK(cudaMemcpyAsync(input,ids.data(),n*sizeof(int),cudaMemcpyHostToDevice,stream));
    for (int pass=0;pass<2;++pass) {
        CHECK(cudaMemsetAsync(histogram,0,experts*sizeof(unsigned),stream));
        CHECK(cudaMemsetAsync(trace,0xff,result.size()*sizeof(unsigned),stream));
        CHECK(cudaMemcpyAsync(length,&start,sizeof(start),cudaMemcpyHostToDevice,stream));
        if (pass==0) {
            reference::k_route_count<<<(n+255)/256,256,0,stream>>>(input,n,histogram);
            reference::k_route_trace<<<(n+255)/256,256,0,stream>>>(input,n,layer,trace,length,n);
        } else {
            // Capturing both nodes proves the original launchers use our stream.
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            fnx::route_count(input,n,histogram,stream);
            fnx::route_trace(input,n,layer,trace,length,n,stream);
            CHECK(cudaStreamEndCapture(stream,&graph));
            size_t nodes=0;
            CHECK(cudaGraphGetNodes(graph,nullptr,&nodes));
            if (nodes!=2) return 1;
            CHECK(cudaGraphInstantiate(&exec,graph,0));
            CHECK(cudaGraphLaunch(exec,stream));
            CHECK(cudaGraphExecDestroy(exec));
            CHECK(cudaGraphDestroy(graph));
        }
        CHECK(cudaGetLastError());
        U64 end;
        CHECK(cudaMemcpyAsync(&end,length,sizeof(end),cudaMemcpyDeviceToHost,stream));
        CHECK(cudaMemcpyAsync(counts.data(),histogram,counts.size()*sizeof(unsigned),cudaMemcpyDeviceToHost,stream));
        CHECK(cudaMemcpyAsync(result.data(),trace,result.size()*sizeof(unsigned),cudaMemcpyDeviceToHost,stream));
        CHECK(cudaStreamSynchronize(stream));
        if (end!=start+n) {
            std::fprintf(stderr,"pass %d length=%llu expected=%llu\n",pass,end,start+n);
            return 1;
        }
        if (counts!=expected) {
            std::fprintf(stderr,"pass %d histogram mismatch\n",pass);
            return 1;
        }
        // Scheduling may change ticket order and which IDs fit into a partial trace.
        for (size_t i=0;i<result.size();++i) {
            if (i<start || i>=size_t(n)) {
                if (result[i]!=0xffffffffu) {
                    std::fprintf(stderr,"pass %d guard[%zu]=%08x\n",pass,i,result[i]);
                    return 1;
                }
            } else {
                unsigned id=result[i]&65535;
                if (result[i]>>16!=layer || id>=experts || !counts[id]) {
                    std::fprintf(stderr,"pass %d trace[%zu]=%08x\n",pass,i,result[i]);
                    return 1;
                }
                --counts[id];
            }
        }
    }
    CHECK(cudaFree(length));
    CHECK(cudaFree(trace));
    CHECK(cudaFree(histogram));
    CHECK(cudaFree(input));
    CHECK(cudaStreamDestroy(stream));
    return 0;
}

int main() {
    int count, tested=0;
    CHECK(cudaGetDeviceCount(&count));
    for (int i=0;i<count;++i) {
        cudaDeviceProp p{};
        CHECK(cudaGetDeviceProperties(&p,i));
        int sm=p.major*10+p.minor;
        if (sm!=86 && sm!=120) continue;
        CHECK(cudaSetDevice(i));
        for (int n : {1,255,256,257,65539})
            for (auto start : {0ull, static_cast<unsigned long long>(n/2), (1ull<<32)+3})
                if (exercise(n,start)) {
                    std::fprintf(stderr,"SM %d n=%d start=%llu failed\n",sm,n,start);
                    return 1;
                }
        std::printf("SM %d split trace launchers PASS (15 cases, GPUCC and NVCC)\n",sm);
        ++tested;
    }
    return tested ? 0 : 77;
}
