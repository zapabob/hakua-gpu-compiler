#include "ptx_api.hpp"
#include "gpu_ptx_emit.cuh"
#include <chrono>

namespace gpucc_ptx {
template<typename T>
struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t count) {
        CUDA_CHECK(cudaMalloc(&data,sizeof(T)*count));
    }
    ~Buffer() { CUDA_CHECK(cudaFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

static bool diagnose(const Error& error) {
    if (!error.why[0]) return false;
    fprintf(stderr,"gpucc: CUDA token %u: %s\n",error.at+1,error.why);
    return true;
}
static std::string launchHeader(const std::string& header,const std::string& wrappers) {
    // Numeric bytes avoid compiler limits on concatenated string literals.
    std::string cpp="#pragma once\n#include <cuda.h>\nnamespace gpucc_generated {\n"
                    "inline constexpr unsigned char ptx[] = {\n";
    unsigned col=0;
    for (unsigned char c : header) {
        cpp+=std::to_string(c);
        cpp+=',';
        if (++col==24) { cpp+='\n'; col=0; }
    }
    cpp+="0};\ninline CUresult load(CUmodule* module) { return cuModuleLoadData(module,ptx); }\n";
    cpp+=R"host(
struct Shape {
    long long x,y,z;
    constexpr Shape(long long x_, long long y_=1, long long z_=1) : x(x_),y(y_),z(z_) {}
};

inline CUresult dispatch(CUfunction kernel, Shape grid, Shape block, long long bytes,
                         CUstream stream, void** args) {
    if (grid.x<1 || grid.x>2147483647LL || grid.y<1 || grid.y>65535 ||
        grid.z<1 || grid.z>65535 || block.x<1 || block.x>1024 ||
        block.y<1 || block.y>1024 || block.z<1 || block.z>64 ||
        block.x*block.y*block.z>1024 || bytes<0 || bytes>2147483647LL)
        return CUDA_ERROR_INVALID_VALUE;
    if (bytes) {
        int current;
        CUresult status=cuFuncGetAttribute(&current,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,kernel);
        if (status!=CUDA_SUCCESS) return status;
        if (bytes>current) {
            CUdevice device;
            status=cuCtxGetDevice(&device);
            if (status!=CUDA_SUCCESS) return status;
            int limit, fixed;
            status=cuDeviceGetAttribute(&limit,CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,device);
            if (status!=CUDA_SUCCESS) return status;
            status=cuFuncGetAttribute(&fixed,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,kernel);
            if (status!=CUDA_SUCCESS) return status;
            if (bytes>limit-fixed) return CUDA_ERROR_INVALID_VALUE;
            // Choose the same ceiling for concurrent callers. The launch itself
            // reserves only the requested byte count.
            status=cuFuncSetAttribute(kernel,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,limit-fixed);
            if (status!=CUDA_SUCCESS) return status;
        }
    }
    return cuLaunchKernel(kernel,unsigned(grid.x),unsigned(grid.y),unsigned(grid.z),
                          unsigned(block.x),unsigned(block.y),unsigned(block.z),
                          unsigned(bytes),stream,args,nullptr);
}
)host";
    return cpp+wrappers+"} // namespace gpucc_generated\n";
}
}

bool gpu_emit_ptx(const TokenStreamSoA& ts, const TuDesc* tus, unsigned count, int sm, bool emitHost, bool deviceOnly, const PtxEntries& entries, const PtxEntries* selections, CompiledObjResult& output, CompileProfile& profile) {
    using namespace gpucc_ptx;
    using Clock = std::chrono::steady_clock;
    auto start=Clock::now();
    // Group buffers by lifetime to avoid repeated driver allocations per wave.
    static_assert(alignof(Module)==alignof(ModuleInfo) && alignof(Job)==alignof(Module));
    Buffer<char> index(count*(sizeof(Module)+sizeof(ModuleInfo)+MaxFunctions*sizeof(Job)
                              +(selections?sizeof(PtxEntries):0)));
    // The selection mask requires 8-byte alignment. Place selections first
    // so odd input counts cannot misalign them after the 32-bit records.
    static_assert(alignof(PtxEntries)>=alignof(Module));
    auto perUnit=selections?reinterpret_cast<PtxEntries*>(index.data):nullptr;
    auto module=reinterpret_cast<Module*>(index.data+(selections?count*sizeof(PtxEntries):0));
    auto summaries=reinterpret_cast<ModuleInfo*>(module+count);
    auto deviceJobs=reinterpret_cast<Job*>(summaries+count);
    CUDA_CHECK(cudaMemset(module,0,count*(sizeof(Module)+sizeof(ModuleInfo))));
    unsigned slots=entries.count?entries.count:MaxFunctions;
    if (selections) {
        CUDA_CHECK(cudaMemcpy(perUnit,selections,count*sizeof(PtxEntries),cudaMemcpyHostToDevice));
        slots=0;
        for (unsigned i=0;i<count;++i)
            slots=std::max(slots,selections[i].count?selections[i].count:MaxFunctions);
        if (getenv("GPUCC_TRACE")) fprintf(stderr,"gpucc: PTX per-unit selections=%u\n",count);
    }
    if (perUnit || entries.count) {
        locate_entries<<<dim3(128,count),128>>>(ts,tus,module,entries,perUnit);
        CUDA_CHECK(cudaGetLastError());
    }
    index_functions<<<count,slots==MaxFunctions?128:slots>>>(ts,tus,module,deviceOnly,entries,perUnit,sm);
    CUDA_CHECK(cudaGetLastError());
    prepare_functions<<<dim3(slots,count),128>>>(
        ts,module,deviceJobs,summaries);
    CUDA_CHECK(cudaGetLastError());
    std::vector<ModuleInfo> modules(count);
    CUDA_CHECK(cudaMemcpy(modules.data(),summaries,sizeof(ModuleInfo)*count,cudaMemcpyDeviceToHost));
    unsigned n=0, parallel=0;
    for (const auto& m:modules) {
        if (diagnose(m.error)) return false;
        n+=m.count;
        parallel+=m.parallelSignatures;
    }
    if (getenv("GPUCC_TRACE"))
        fprintf(stderr,"gpucc: parallel PTX signatures=%u/%u\n",parallel,n);
    static_assert(alignof(Slice)==alignof(unsigned));
    size_t capacity=size_t(n)*SliceBytes;
    Buffer<char> storage(2*capacity+n*sizeof(Slice)+sizeof(unsigned));
    char* text=storage.data;
    char* packed=text+capacity;
    auto slices=reinterpret_cast<Slice*>(packed+capacity);
    auto cursor=reinterpret_cast<unsigned*>(slices+n);
    CUDA_CHECK(cudaMemset(slices,0,n*sizeof(Slice)+sizeof(unsigned)));
    // Saturate active SMs across sparse and dense batches; --full-cores unlocks higher warp lane density.
    unsigned sms=unsigned(gpu_dev_info().sm_count);
    bool fullCores = (getenv("GPUCC_FULL_CORES") != nullptr);
    unsigned lanes = fullCores ? (n>=sms*4 ? 16u : n>=sms ? 8u : 4u)
                               : (n>=sms*8 ? 8u : n>=sms*2 ? 4u : 1u);
    if (lanes > n && n > 0) lanes = n;
    emit_functions<<<(n+lanes-1)/lanes,lanes>>>(ts,module,deviceJobs,slices,text,cursor,n,emitHost);
    CUDA_CHECK(cudaGetLastError());
    // Spread small batches across SMs without multiplying large grids.
    unsigned stripes=std::min(16u,1u+(sms-1)/n);
    pack_slices<<<dim3(n,stripes),256>>>(slices,text,packed);
    CUDA_CHECK(cudaGetLastError());
    std::vector<Slice> info(n);
    CUDA_CHECK(cudaMemcpy(info.data(),slices,n*sizeof(Slice),cudaMemcpyDeviceToHost));
    size_t used=0;
    for (const auto& slice : info) {
        if (diagnose(slice.error)) return false;
        used+=slice.size;
    }
    auto transfer=Clock::now();
    std::vector<char> chunk(used);
    CUDA_CHECK(cudaMemcpy(chunk.data(),packed,used,cudaMemcpyDeviceToHost));
    auto& bytes=output.elf_buf;
    bytes.clear();
    output.tu_size.resize(count);
    output.tu_off.resize(count);
    unsigned job=0;
    for (unsigned tu=0;tu<count;++tu) {
        const auto& host=modules[tu];
        std::string header=".version 8.7\n.target sm_"+std::to_string(sm)+"\n.address_size 64\n\n";
        std::string wrappers;
        unsigned imports=0;
        for (unsigned i=0;i<host.count;++i) imports |= info[job+i].imports;
        for (unsigned f=0;f<ImportCount;++f) {
            if (!(imports & (1u<<f))) continue;
            const char* width = f==Exp64 ? ".b64" : ".b32";
            header+=std::string(".extern .func (.param ")+width+" result) gpucc_math_"+
                    mathName(MathImport(f))+"(.param "+width+" arg);\n";
        }
        if (host.dynamic) header+=".extern .shared .align "+std::to_string(host.dynamic)+" .b8 $gpucc_dynamic[];\n";
        for (unsigned i=0;i<host.count;++i) {
            const Slice& slice=info[job++];
            const char* data=chunk.data()+slice.offset;
            header.append(data,slice.ptxBytes);
            wrappers.append(data+slice.ptxBytes,slice.size-slice.ptxBytes);
        }
        if (emitHost) header=launchHeader(header,wrappers);
        output.tu_off[tu]=uint32_t(bytes.size());
        output.tu_size[tu]=uint32_t(header.size());
        bytes.insert(bytes.end(),header.begin(),header.end());
        profile.total_funcs+=host.kernels;
    }
    output.total_bytes=uint32_t(bytes.size());
    output.tu_text_size=output.tu_size;
    profile.total_code_bytes=output.total_bytes;
    profile.gpu_func_parse_ir_ms=std::chrono::duration<double,std::milli>(transfer-start).count();
    profile.d2h_ms=std::chrono::duration<double,std::milli>(Clock::now()-transfer).count();
    return true;
}
