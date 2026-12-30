#include "ptx_check.hpp"
#include GPUCC_HEADER
#include <cstdint>
#include <cstring>
#ifdef GPUCC_STRATA_CONVERSIONS
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/bf16_bits.hpp"
#endif

using namespace gpucc_generated;

static int verify(CUmodule module) {
    int bad=0;
#ifdef GPUCC_STRATA_TRACE
    using U64=unsigned long long;
    constexpr unsigned n=65539, experts=67, layer=0xabcd, size=n+64;
    std::vector<int> top(n);
    std::vector<unsigned> counts(experts), result(size);
    for (unsigned i=0;i<n;++i) {
        top[i]=(i*31)%experts;
        ++counts[top[i]];
    }
    CUdeviceptr input,output,length;
    DRIVER(cuMemAlloc(&input,n*sizeof(int)));
    DRIVER(cuMemAlloc(&output,size*sizeof(unsigned)));
    DRIVER(cuMemAlloc(&length,sizeof(U64)));
    DRIVER(cuMemcpyHtoD(input,top.data(),n*sizeof(int)));
    DRIVER(cuMemsetD32(output,0,experts));
    DRIVER(invoke_k_route_count(module,(n+255)/256,256,0,nullptr,input,n,output));
    verify(output,counts,"expert histogram");
    for (U64 start : {0ull, U64(n-17), (1ull<<32)+3}) {
        DRIVER(cuMemsetD32(output,0xffffffffu,size));
        DRIVER(cuMemcpyHtoD(length,&start,sizeof(start)));
        DRIVER(invoke_k_route_trace(module,(n+255)/256,256,0,nullptr,input,n,layer,output,length,n));
        verify(length,std::vector<U64>{start+n},"trace length");
        DRIVER(cuMemcpyDtoH(result.data(),output,size*sizeof(unsigned)));
        // Ticket order varies with scheduling. Check the multiset and both guards.
        auto remaining=counts;
        for (unsigned i=0;i<size;++i) {
            if (i<start || i>=n) {
                if (result[i]!=0xffffffffu) ++bad;
            } else {
                unsigned expert=result[i]&65535u;
                if ((result[i]>>16)!=layer || expert>=experts || !remaining[expert]) ++bad;
                else --remaining[expert];
            }
        }
        std::printf("trace start=%llu cumulative errors=%d\n",start,bad);
    }
    DRIVER(cuMemFree(length));
    DRIVER(cuMemFree(output));
    DRIVER(cuMemFree(input));
#elif defined(GPUCC_STRATA_CONVERSIONS)
    constexpr uint32_t low[]={0,1,0xfff,0x1000,0x1001,0x2fff,0x3000,0x3001,
                              0x7fff,0x8000,0x8001,0xffff};
    constexpr int n=65536*(sizeof(low)/sizeof(*low))+3, capacity=n+256;
    std::vector<float> input(capacity);
    std::vector<uint16_t> result(capacity);
    for (unsigned i=0;i<capacity;++i) {
        uint32_t bits=(i<<16)|low[(i>>16)%(sizeof(low)/sizeof(*low))];
        std::memcpy(&input[i],&bits,sizeof(bits));
    }
    CUdeviceptr src,dst;
    DRIVER(cuMemAlloc(&src,capacity*sizeof(float)));
    DRIVER(cuMemAlloc(&dst,capacity*sizeof(uint16_t)));
    DRIVER(cuMemcpyHtoD(src,input.data(),capacity*sizeof(float)));
    for (bool bf : {false,true}) {
        DRIVER(cuMemsetD16(dst,0x55aa,capacity));
        auto kernel=bf ? invoke_to_bf16_kernel : invoke_to_f16_kernel;
        DRIVER(kernel(module,(n+255)/256,256,0,nullptr,src,dst,n));
        DRIVER(cuMemcpyDtoH(result.data(),dst,capacity*sizeof(uint16_t)));
        int errors=0;
        for (int i=0;i<capacity;++i) {
            uint16_t expected=i>=n ? 0x55aa : bf ? strata::kernels::bf16_from_f32(input[i])
                                                   : strata::kernels::f16_from_f32(input[i]);
            if (result[i]!=expected) ++errors;
        }
        std::printf("%s mismatch=%d/%d\n",bf?"bf16":"fp16",errors,capacity);
        bad+=errors;
    }
    DRIVER(cuMemFree(src));
    DRIVER(cuMemFree(dst));
#else
    CUdeviceptr out;
    DRIVER(cuMemAlloc(&out,sizeof(int)));
    for (int n : {4,8}) {
        DRIVER(cuMemsetD32(out,0,1));
        auto kernel=n==4 ? specialize_choose_4 : specialize_choose_8;
        DRIVER(kernel(module,1,1,0,nullptr,out,-(1LL<<35),7ULL<<32));
        int result=0;
        DRIVER(cuMemcpyDtoH(&result,out,sizeof(result)));
        if (result!=n) ++bad;
    }
    DRIVER(cuMemFree(out));
#endif
    return bad!=0;
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    DRIVER(cuInit(0));
    int count;
    DRIVER(cuDeviceGetCount(&count));
    for (int i=0;i<count;++i) {
        CUdevice device;
        int major,minor;
        DRIVER(cuDeviceGet(&device,i));
        DRIVER(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device));
        DRIVER(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device));
        if (major*10+minor!=std::atoi(argv[1])) continue;
        CUcontext context;
        DRIVER(cuDevicePrimaryCtxRetain(&context,device));
        DRIVER(cuCtxSetCurrent(context));
        CUmodule module;
        DRIVER(load(&module));
        int failed=verify(module);
        DRIVER(cuModuleUnload(module));
        DRIVER(cuDevicePrimaryCtxRelease(device));
        return failed;
    }
    return 77;
}
