#include "ptx_check.hpp"
#include GPUCC_HEADER
#include <cstdint>
#include <cstring>
#ifdef GPUCC_STRATA_CONVERSIONS
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/bf16_bits.hpp"
#endif

using namespace gpucc_generated;

#ifdef GPUCC_HY4_EMBED
static void check_pack(CUmodule module) {
    constexpr int tokens=3, nz=tokens*1536, ni=tokens*16, n=nz+2*ni;
    std::vector<unsigned> expected(n+64,0xdeadbeefu);
    for (unsigned i=0;i<n;++i) expected[i]=i*0x9e3779b9u;
    expected[0]=0x80000000u;
    expected[nz+ni]=0x7fc00042u;
    // Keep the three inputs discontiguous to catch reads past each range.
    CUdeviceptr z,ids,weights,out;
    DRIVER(cuMemAlloc(&z,nz*4));
    DRIVER(cuMemAlloc(&ids,ni*4));
    DRIVER(cuMemAlloc(&weights,ni*4));
    DRIVER(cuMemAlloc(&out,expected.size()*4));
    DRIVER(cuMemcpyHtoD(z,expected.data(),nz*4));
    DRIVER(cuMemcpyHtoD(ids,expected.data()+nz,ni*4));
    DRIVER(cuMemcpyHtoD(weights,expected.data()+nz+ni,ni*4));
    DRIVER(cuMemsetD32(out,0xdeadbeefu,expected.size()));
    DRIVER(invoke_k_hyb_pack(module,(n+127)/128,128,0,nullptr,z,ids,weights,out,tokens));
    ::verify(out,expected,"Hy4 packed bits and guard");
    DRIVER(cuMemFree(out));
    DRIVER(cuMemFree(weights));
    DRIVER(cuMemFree(ids));
    DRIVER(cuMemFree(z));
}

static void check_half(CUmodule module) {
    // Include the smallest half subnormal and two halfway cases with
    // opposite tie directions. Expect the same bits after (2*x)+(-x).
    constexpr int n=259;
    const float values[]={1.f,-2.f,0.5f,65504.f,0x1p-24f,1.00048828125f,1.00146484375f};
    const unsigned short bits[]={0x3c00,0xc000,0x3800,0x7bff,1,0x3c00,0x3c02};
    std::vector<float> input(n), twice(n), negative(n);
    std::vector<unsigned short> expected(n+64,0xdead);
    for (int i=0;i<n;++i) {
        input[i]=values[i%7];
        twice[i]=2*input[i];
        negative[i]=-input[i];
        expected[i]=bits[i%7];
    }
    CUdeviceptr a,b,out;
    DRIVER(cuMemAlloc(&a,n*4));
    DRIVER(cuMemAlloc(&b,n*4));
    DRIVER(cuMemAlloc(&out,expected.size()*2));
    DRIVER(cuMemcpyHtoD(a,input.data(),n*4));
    DRIVER(cuMemsetD16(out,0xdead,expected.size()));
    DRIVER(invoke_k_f2h(module,3,128,0,nullptr,a,out,n));
    ::verify(out,expected,"Hy4 half conversion and guard");
    DRIVER(cuMemcpyHtoD(a,twice.data(),n*4));
    DRIVER(cuMemcpyHtoD(b,negative.data(),n*4));
    DRIVER(cuMemsetD16(out,0xdead,expected.size()));
    DRIVER(invoke_k_add_f2h(module,3,128,0,nullptr,a,b,out,n));
    ::verify(out,expected,"Hy4 fused half and guard");
    ::verify(a,input,"Hy4 in-place sum");
    DRIVER(cuMemFree(out));
    DRIVER(cuMemFree(b));
    DRIVER(cuMemFree(a));
}
#endif

static int verify(CUmodule module) {
    int bad=0;
#if defined(GPUCC_HY4_EMBED)
    check_pack(module);
    check_half(module);
    // Each row holds 12 blocks of 256 signed weights with four byte scales
    // per block. Repeated and reordered ids detect accidental linear reads.
    constexpr int rows=3, blocks=12, stride=262, hidden=3072, streams=4;
    const int ids[]={2,0,2,1};
    const unsigned short halves[]={0x3800,0x3c00,0xc000};
    const float scales[]={0.5f,1.0f,-2.0f};
    std::vector<unsigned char> weights(rows*blocks*stride);
    for (int b=0;b<rows*blocks;++b) {
        auto* p=weights.data()+stride*b;
        p[0]=halves[b%3]&255;
        p[1]=halves[b%3]>>8;
        for (int g=0;g<4;++g) p[2+g]=(b*37+g*85)&255;
        for (int i=0;i<256;++i) p[6+i]=(i+b*17)&255;
    }
    constexpr int tokens=4;
    std::vector<unsigned> expected(tokens*streams*hidden+64,0xdeadbeefu);
    for (int t=0;t<tokens;++t) for (int d=0;d<hidden;++d) {
        int b=ids[t]*blocks+d/256;
        const auto* p=weights.data()+stride*b;
        int raw=p[6+d%256];
        float scale=scales[b%3]*(float(p[2+(d%256)/64])/255.0f);
        float value=float(raw<128?raw:raw-256)*scale;
        for (int h=0;h<streams;++h)
            std::memcpy(&expected[(t*streams+h)*hidden+d],&value,sizeof(value));
    }
    CUdeviceptr w,index,out;
    DRIVER(cuMemAlloc(&w,weights.size()));
    DRIVER(cuMemAlloc(&index,sizeof(ids)));
    DRIVER(cuMemAlloc(&out,expected.size()*sizeof(unsigned)));
    DRIVER(cuMemcpyHtoD(w,weights.data(),weights.size()));
    DRIVER(cuMemcpyHtoD(index,ids,sizeof(ids)));
    for (int threads : {64,257}) {
        DRIVER(cuMemsetD32(out,0xdeadbeefu,expected.size()));
        DRIVER(invoke_k_embed_hc(module,tokens+1,threads,0,nullptr,w,index,out,tokens));
        ::verify(out,expected,"Hy4 embedding bits and guard");
    }
    DRIVER(cuMemFree(out));
    DRIVER(cuMemFree(index));
    DRIVER(cuMemFree(w));
#elif defined(GPUCC_STRATA_TRACE)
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
