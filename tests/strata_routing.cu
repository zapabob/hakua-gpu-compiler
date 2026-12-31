// Atomic scatter order may differ. Verify every entry against its expert
// interval, inverse map and token row instead of comparing racing tickets.
#include "routing.cuh"
#include <algorithm>
#include <cstdio>
#include <vector>

namespace reference {
#include "routing.reference.cuh"
}

#define CHECK(call) do { auto e=(call); if (e!=cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e)); return 1; } } while(0)

static int exercise(int n, int experts, bool skew) {
    constexpr int k=8, threads=128;
    int* data;
    int pitch=n+threads;
    CHECK(cudaMallocManaged(&data,(4*pitch+3*experts+2)*sizeof(int)));
    int *ids=data,*dst=ids+pitch,*src=dst+pitch,*inv=src+pitch;
    int *cnt=inv+pitch,*cur=cnt+experts,*bounds=cur+experts,*mx=bounds+experts+1;
    std::vector<int> hist(experts);
    for (int i=0;i<n;++i) {
        ids[i]=skew ? experts-1 : (i*37+i/7)%experts;
        ++hist[ids[i]];
    }
    for (bool gpucc : {false,true}) {
        std::fill(dst,cnt,-1);
        std::fill(cnt,cur,0);
        std::fill(cur,mx+1,-1);
        int blocks=(n+threads-1)/threads;
        if (gpucc) {
#ifdef GPUCC_DIRECT_PTX
            gpucc_routing::k_route_count(blocks,threads,0,nullptr,ids,n,cnt);
            gpucc_routing::k_route_scan(1,32,0,nullptr,cnt,experts,bounds,cur,mx);
            gpucc_routing::k_route_scatter(blocks,threads,0,nullptr,ids,n,k,cur,dst,src,inv);
#else
            gpucc_routing::k_route_count<<<blocks,threads>>>(ids,n,cnt);
            gpucc_routing::k_route_scan<<<1,32>>>(cnt,experts,bounds,cur,mx);
            gpucc_routing::k_route_scatter<<<blocks,threads>>>(ids,n,k,cur,dst,src,inv);
#endif
        } else {
            reference::k_route_count<<<blocks,threads>>>(ids,n,cnt);
            reference::k_route_scan<<<1,32>>>(cnt,experts,bounds,cur,mx);
            reference::k_route_scatter<<<blocks,threads>>>(ids,n,k,cur,dst,src,inv);
        }
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        if (*mx!=*std::max_element(hist.begin(),hist.end()) || bounds[0]!=0) return 1;
        for (int i=0;i<experts;++i) {
            if (hist[i]!=cnt[i] || bounds[i+1]!=bounds[i]+hist[i] || cur[i]!=bounds[i+1]) return 1;
        }
        for (int i=0;i<n;++i) {
            int r=inv[i];
            if (r<bounds[ids[i]] || r>=bounds[ids[i]+1] || dst[r]!=i || src[r]!=i/k) {
                std::fprintf(stderr,"gpucc=%d entry=%d bad row=%d\n",gpucc,i,r);
                return 1;
            }
        }
        for (int i=n;i<pitch;++i) if (dst[i]!=-1 || src[i]!=-1 || inv[i]!=-1) return 1;
    }
    CHECK(cudaFree(data));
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
        for (int n : {1,127,128,129,65539})
            for (bool skew : {false,true}) if (exercise(n,97,skew)) return 1;
        std::printf("SM %d count, scan, scatter and inverse maps PASS (10 cases, GPUCC and NVCC)\n",sm);
        ++tested;
    }
    return tested ? 0 : 77;
}
