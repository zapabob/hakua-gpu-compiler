// Synchronous Strata API bridge for gpucc PTX. Keep modules local to the
// current context so a reset or a device change never reuses a stale handle.
#include "strata/kernels/dequant_s2.hpp"
#include "strata/kernels/s2_gemv.hpp"
#ifdef GPUCC_PACKED_S2
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#endif
#include "gpucc_s2_modules.hpp"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <climits>

namespace {
void check(CUresult status, const char* name) {
    if (status==CUDA_SUCCESS) return;
    const char* reason=nullptr;
    cuGetErrorString(status,&reason);
    std::fprintf(stderr,"%s: %s\n",name,reason?reason:"CUDA driver error");
    std::exit(1);
}

int current_sm(const char* name) {
    auto init=cudaFree(nullptr);
    if (init!=cudaSuccess) {
        std::fprintf(stderr,"%s: %s\n",name,cudaGetErrorString(init));
        std::exit(1);
    }
    CUdevice device;
    check(cuCtxGetDevice(&device),name);
    int major, minor;
    check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device),name);
    check(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device),name);
    return major*10+minor;
}
void launch(const char* name, const char* sm86, const char* sm120,
            int64_t count, unsigned threads, void** args) {
    const int sm=current_sm(name);
    const auto blocks=(count-1)/threads+1;
    if ((sm!=86 && sm!=120) || blocks>INT_MAX) {
        std::fprintf(stderr,"%s: unsupported sm_%d or grid size\n",name,sm);
        std::exit(1);
    }
    CUmodule module;
    CUfunction kernel;
    check(cuModuleLoadData(&module,sm==86?sm86:sm120),name);
    check(cuModuleGetFunction(&kernel,module,name),name);
    check(cuLaunchKernel(kernel,unsigned(blocks),1,1,threads,1,1,0,nullptr,args,nullptr),name);
    check(cuCtxSynchronize(),name);
    check(cuModuleUnload(module),name);
}
#ifdef GPUCC_PACKED_S2
// Keep libraries alive for asynchronous streams and captured graphs.
// Resolve a function for the calling context on every launch.
struct PackedKernel {
    CUkernel kernel;
    PackedKernel(const char* name,const char* code) {
        CUlibrary lib;
        check(cuLibraryLoadData(&lib,code,nullptr,nullptr,0,nullptr,nullptr,0),name);
        check(cuLibraryGetKernel(&kernel,lib,name),name);
    }
};
template<class Input>
void packed(const char* name,const char* sm86,const char* sm120,const Input* x,
            const uint8_t* codes,const float* scales,float* y,int64_t cols,int64_t rows,
            int threads,void* stream,int multiple) {
    if (cols<=0 || rows<=0) return;
    const int sm=current_sm(name);
    if ((sm!=86 && sm!=120) || rows>INT_MAX || cols%multiple || threads<=0 || threads>1024) {
        std::fprintf(stderr,"%s: invalid shape or unsupported sm_%d\n",name,sm);
        std::exit(1);
    }
    // Separate statics for the two input types and architectures.
    auto resolve=[&]() {
        if (sm==86) { static const PackedKernel k(name,sm86); return k.kernel; }
        static const PackedKernel k(name,sm120);
        return k.kernel;
    };
    CUfunction function;
    check(cuKernelGetFunction(&function,resolve()),name);
    void* args[]={&x,&codes,&scales,&y,&cols,&rows,&threads};
    check(cuLaunchKernel(function,unsigned(rows),1,1,threads,1,1,threads*sizeof(float),
                         static_cast<CUstream>(stream),args,nullptr),name);
    if (!stream) check(cuCtxSynchronize(),name);
}
#endif
}

#ifdef GPUCC_BF16
namespace gpucc_bf16 {
struct Library {
    CUlibrary handle;
    explicit Library(const char* code) {
        check(cuLibraryLoadData(&handle,code,nullptr,nullptr,0,nullptr,nullptr,0),"BF16 GEMV");
    }
};
void launch(const char* name,unsigned blocks,unsigned threads,unsigned sharedBytes,
            cudaStream_t stream,void** args) {
    const int sm=current_sm(name);
    if (sm!=86 && sm!=120) check(CUDA_ERROR_NO_BINARY_FOR_GPU,name);
    auto library=[&]() {
        if (sm==86) { static const Library lib(bf16_gemv_86); return lib.handle; }
        static const Library lib(bf16_gemv_120);
        return lib.handle;
    };
    CUkernel kernel;
    CUfunction function;
    check(cuLibraryGetKernel(&kernel,library(),name),name);
    check(cuKernelGetFunction(&function,kernel),name);
    check(cuLaunchKernel(function,blocks,1,1,threads,1,1,sharedBytes,stream,args,nullptr),name);
}
}
#include "gpucc_bf16.inc"
#endif

namespace strata::kernels {
#ifdef GPUCC_PACKED_S2
void s2_gemv_quads(const uint16_t* x,const uint8_t* codes,const float* scales,float* y,
                   int64_t cols,int64_t rows,int threads) {
    packed("s2_gemv_quads_kernel",s2_gemv_quads_86,s2_gemv_quads_120,x,codes,scales,y,
           cols,rows,threads,nullptr,4);
}
void s2_gemv_q8(const uint8_t* x,const uint8_t* codes,const float* scales,float* y,
                int64_t cols,int64_t rows,int threads,void* stream) {
    packed("s2_gemv_q8_kernel",s2_gemv_q8_86,s2_gemv_q8_120,x,codes,scales,y,
           cols,rows,threads,stream,64);
}
#endif
void dequant_s2(const uint8_t* codes, const float* scales, float* out, int64_t count) {
    if (count<=0) return;
    void* args[]={&codes,&scales,&out,&count};
    launch("dequant_s2_kernel",dequant_s2_86,dequant_s2_120,count,256,args);
}

void s2_gemv(const uint16_t* x, const uint8_t* codes, const float* scales, float* y,
             int64_t columns, int64_t rows) {
    if (columns<=0 || rows<=0) return;
    if (columns%64) {
        std::fprintf(stderr,"s2_gemv: input width must be divisible by 64\n");
        std::exit(1);
    }
    void* args[]={&x,&codes,&scales,&y,&columns,&rows};
    launch("s2_gemv_kernel",s2_gemv_86,s2_gemv_120,rows,128,args);
}
}
