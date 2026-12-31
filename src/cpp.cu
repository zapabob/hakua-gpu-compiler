#include "cpp_api.hpp"
#include "gpu_cpp_lower.cuh"
#include <chrono>

bool gpu_lower_cpp(TokenStreamSoA& ts, TuDesc* tu, unsigned count, CompileProfile& profile, bool msvcFreeFunctions) {
    using namespace gpucc_cpp;
    auto start=std::chrono::steady_clock::now();
    Parser* parser=nullptr;
    Result* results=nullptr;
    unsigned* masks=nullptr;
    FunctionRanges* split=nullptr;
    TemplateBatch* batch=nullptr;
    unsigned* flags=nullptr;
    Worker* deviceJobs=nullptr;
    CUDA_CHECK(cudaMalloc(&split,sizeof(FunctionRanges)*count));
    // Return the template row count with the TU split counts in one transfer.
    CUDA_CHECK(cudaMalloc(&flags,sizeof(unsigned)*(count+1)+sizeof(TemplateBatch)));
    batch=reinterpret_cast<TemplateBatch*>(flags+count+1);
    CUDA_CHECK(cudaMemset(flags+count,0,sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&masks,sizeof(unsigned)*((ts.total_tokens+31)/32)*3));
    index_template_ids<<<(ts.total_tokens+255)/256,256>>>(ts,masks,batch,flags+count);
    CUDA_CHECK(cudaGetLastError());
    split_functions<<<count,1>>>(ts,tu,masks,split,flags);
    CUDA_CHECK(cudaGetLastError());
    std::vector<unsigned> pieces(count+1),first(count);
    CUDA_CHECK(cudaMemcpy(pieces.data(),flags,sizeof(unsigned)*(count+1),cudaMemcpyDeviceToHost));

    // Reserve one slot per TU first. Scale total parser budget with SM count
    // so all active SMs can stay saturated across multi-file waves.
    unsigned sms=unsigned(gpu_dev_info().sm_count);
    unsigned workerBudget=std::max(Functions, std::min(sms*8u, 1024u));
    std::vector<Worker> jobs;
    unsigned remaining=workerBudget>count ? workerBudget-count : 0u;
    for (unsigned u=0;u<count;++u) {
        if (pieces[u]-1>remaining) pieces[u]=1;
        remaining-=pieces[u]-1;
        first[u]=unsigned(jobs.size());
        for (unsigned j=0;j<pieces[u];++j)
            jobs.push_back({u,pieces[u]>1?j:Functions,unsigned(jobs.size())});
    }
    unsigned workers=unsigned(jobs.size());
    unsigned rows=pieces[count];
    unsigned extra=(workers<workerBudget && rows<=(workerBudget-workers)/ScalarTypes) ? rows*ScalarTypes : 0;
    CUDA_CHECK(cudaMalloc(&parser,sizeof(Parser)*(workers+extra)));
    CUDA_CHECK(cudaMalloc(&results,sizeof(Result)*workers));
    CUDA_CHECK(cudaMalloc(&deviceJobs,sizeof(Worker)*workers));
    CUDA_CHECK(cudaMemset(parser,0,sizeof(Parser)*(workers+extra)));
    constexpr unsigned kWarpsPerBlock = 4;
    if (extra) {
        unsigned grid=(extra+kWarpsPerBlock-1)/kWarpsPerBlock;
        lower<<<grid,kWarpsPerBlock*32>>>(ts,tu,parser,results,masks,nullptr,split,batch,parser+workers,extra,extra,msvcFreeFunctions);
        CUDA_CHECK(cudaGetLastError());
    }
    auto launch=[&]() {
        unsigned njob=unsigned(jobs.size());
        unsigned grid=(njob+kWarpsPerBlock-1)/kWarpsPerBlock;
        CUDA_CHECK(cudaMemcpy(deviceJobs,jobs.data(),sizeof(Worker)*njob,cudaMemcpyHostToDevice));
        lower<<<grid,kWarpsPerBlock*32>>>(ts,tu,parser,results,masks,deviceJobs,split,batch,parser+workers,extra,njob,msvcFreeFunctions);
        CUDA_CHECK(cudaGetLastError());
    };
    launch();
    if (workers>count) {
        CUDA_CHECK(cudaMemset(flags,0,sizeof(unsigned)*count));
        validate_split<<<workers,128>>>(parser,deviceJobs,flags);
        CUDA_CHECK(cudaGetLastError());
        std::vector<unsigned> invalid(count);
        CUDA_CHECK(cudaMemcpy(invalid.data(),flags,sizeof(unsigned)*count,cudaMemcpyDeviceToHost));
        jobs.clear();
        for (unsigned u=0;u<count;++u) {
            if (!invalid[u]) continue;
            pieces[u]=1;
            CUDA_CHECK(cudaMemset(parser+first[u],0,sizeof(Parser)));
            jobs.push_back({u,Functions,first[u]});
        }
        if (!jobs.empty()) launch();
    }
    std::vector<Result> host(workers);
    CUDA_CHECK(cudaMemcpy(host.data(),results,sizeof(Result)*workers,cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(deviceJobs));
    CUDA_CHECK(cudaFree(flags));
    CUDA_CHECK(cudaFree(split));
    CUDA_CHECK(cudaFree(results));
    CUDA_CHECK(cudaFree(masks));
    unsigned total=0, largest=0, reused=0;
    std::vector<OutputSpan> spans;
    for (unsigned u=0;u<count;++u) {
        const size_t head=spans.size();
        for (unsigned j=0;j<pieces[u];++j) {
            unsigned slot=first[u]+j;
            const auto& result=host[slot];
            if (result.error[0]) {
                if (count>1) fprintf(stderr,"wave TU %u: ",u+1);
                fprintf(stderr,"gpucc: C++ token %u: %s\n",result.at+1,result.error);
                CUDA_CHECK(cudaFree(parser));
                return false;
            }
            reused+=result.reused;
            unsigned size=result.size-unsigned(j+1<pieces[u]);
            spans.push_back({slot,total,size,u,0});
            total+=size;
            if (largest<size) largest=size;
        }
        spans[head].length=total-spans[head].offset;
    }
    if (getenv("GPUCC_TRACE")) fprintf(stderr,"[TRACE] C++ GPU parser blocks=%u TUs=%u template workers=%u reused=%u\n",unsigned(spans.size()),count,extra,reused);
    if (ts.src_cap<total+64) {
        CUDA_CHECK(cudaFree(ts.d_src));
        ts.src_cap=total+64;
        CUDA_CHECK(cudaMalloc(&ts.d_src,ts.src_cap));
    }
    ts.src_size=total;
    OutputSpan* layout=nullptr;
    CUDA_CHECK(cudaMalloc(&layout,sizeof(OutputSpan)*spans.size()));
    CUDA_CHECK(cudaMemcpy(layout,spans.data(),sizeof(OutputSpan)*spans.size(),cudaMemcpyHostToDevice));
    pack_cpp<<<dim3((largest+255)/256,unsigned(spans.size())),256>>>(parser,tu,ts.d_src,layout);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(layout));
    CUDA_CHECK(cudaFree(parser));
    profile.gpu_decl_pass_ms+=std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-start).count();
    return gpu_reindex_cpp(ts,tu,count,profile);
}
