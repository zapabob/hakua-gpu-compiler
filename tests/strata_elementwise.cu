// Compare the actual Strata bodies with GPUCC inline PTX, including tail lanes.
#include "elementwise.cuh"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <initializer_list>
#ifdef GPUCC_TEST_MAPPED_IO
#include "strata/kernels/dp4a.hpp"
#include <chrono>
#include <thread>
#endif
namespace reference {
using strata::kernels::f16_from_f32;
using strata::kernels::bf16_from_f32;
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

static int verify_conversions(cudaStream_t stream) {
    // Sweep all sign/exponent/high-mantissa combinations at ties and
    // adjacent values for both target formats. Include a partial block.
    constexpr uint32_t low[]={0,1,0xfff,0x1000,0x1001,0x2fff,0x3000,0x3001,
                              0x7fff,0x8000,0x8001,0xffff};
    constexpr int n=65536*(sizeof(low)/sizeof(*low))+3, capacity=n+256;
    float* input;
    uint16_t *got,*expected;
    CHECK(cudaMallocManaged(&input,capacity*sizeof(float)));
    CHECK(cudaMallocManaged(&got,capacity*sizeof(uint16_t)));
    CHECK(cudaMallocManaged(&expected,capacity*sizeof(uint16_t)));
    for (unsigned i=0;i<capacity;++i) {
        uint32_t bits=(i<<16)|low[(i>>16)%(sizeof(low)/sizeof(*low))];
        std::memcpy(input+i,&bits,sizeof(bits));
    }
    int bad=0;
    for (bool bf : {false,true}) {
        std::fill_n(got,capacity,0x55aa);
        std::fill_n(expected,capacity,0x55aa);
        if (bf) {
            strata::kernels::f32_to_bf16_bulk(input,got,n,stream);
            reference::to_bf16_kernel<<<(n+255)/256,256,0,stream>>>(input,expected,n);
        } else {
            strata::kernels::f32_to_f16_bulk(input,got,n,stream);
            reference::to_f16_kernel<<<(n+255)/256,256,0,stream>>>(input,expected,n);
        }
        CHECK(cudaGetLastError());
        CHECK(cudaStreamSynchronize(stream));
        int errors=0;
        for (int i=0;i<capacity;++i) {
            if (got[i]==expected[i] && (i<n || got[i]==0x55aa)) continue;
            if (!errors) std::fprintf(stderr,"index=%d gpucc=%04x nvcc=%04x\n",i,got[i],expected[i]);
            ++errors;
        }
        std::printf("%s mismatch=%d/%d\n",bf?"bf16":"fp16",errors,capacity);
        bad+=errors;
    }
    CHECK(cudaFree(input));
    CHECK(cudaFree(got));
    CHECK(cudaFree(expected));
    return bad!=0;
}

#ifdef GPUCC_TEST_MAPPED_IO
static int verify_mapped(cudaStream_t stream) {
    constexpr int size=65539+32;
    int32_t *src, *device_src, *got, *ref;
    uint32_t *signals, *device_signals;
    CHECK(cudaHostAlloc(&src,size*sizeof(*src),cudaHostAllocMapped));
    CHECK(cudaHostGetDevicePointer(&device_src,src,0));
    CHECK(cudaHostAlloc(&signals,6*sizeof(*signals),cudaHostAllocMapped));
    CHECK(cudaHostGetDevicePointer(&device_signals,signals,0));
    CHECK(cudaMallocManaged(&got,size*sizeof(*got)));
    CHECK(cudaMallocManaged(&ref,size*sizeof(*ref)));
    int bad=0;
    for (int n : {0,1,127,128,129,8193,65539}) {
        for (int i=0;i<size;++i) {
            src[i]=int32_t(0x9e3779b9u*i+n);
            got[i]=ref[i]=-1;
        }
        std::fill_n(signals,6,0u);
        // Include rollover and crossing the signed boundary.
        uint32_t initial=n==0?0xffffffffu:0x7fffffffu+n-1u;
        signals[3]=signals[4]=initial;
        uint32_t tag=0x80000000u+n;
        strata::kernels::copy_i32_from_mapped(got,device_src,n,stream);
        strata::kernels::signal_stream_done(device_signals+1,tag,stream);
        reference::copy_i32_from_mapped_kernel<<<64,128,0,stream>>>(ref,device_src,n);
        reference::signal_done_kernel<<<1,1,0,stream>>>(device_signals+2,tag);
        strata::kernels::doorbell_ring(device_signals+3,stream);
        reference::doorbell_ring_kernel<<<1,1,0,stream>>>(device_signals+4);
        CHECK(cudaGetLastError());
        // Submit queued WDDM work, then observe both mapped words before
        // synchronisation. Managed output must remain untouched until sync.
        const auto status=cudaStreamQuery(stream);
        if (status!=cudaErrorNotReady) CHECK(status);
        const volatile uint32_t* observed=signals;
        const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(3);
        while (observed[1]!=tag || observed[2]!=tag ||
               observed[3]!=initial+1u || observed[4]!=initial+1u) {
            if (std::chrono::steady_clock::now()>=deadline) {
                std::fprintf(stderr,"Mapped signal timeout n=%d GPUCC=%08x NVCC=%08x expected=%08x\n",
                             n,observed[1],observed[2],tag);
                std::fprintf(stderr,"Doorbell GPUCC=%08x NVCC=%08x expected=%08x\n",
                             observed[3],observed[4],initial+1u);
                ++bad;
                break;
            }
            std::this_thread::yield();
        }
        CHECK(cudaStreamSynchronize(stream));
        for (int i=0;i<size;++i)
            bad+=got[i]!=ref[i] || got[i]!=(i<n?src[i]:-1);
        bad+=signals[0]!=0 || signals[1]!=tag || signals[2]!=tag || signals[5]!=0;
        bad+=signals[3]!=initial+1u || signals[4]!=initial+1u;
        // The production wait is unbounded. Exercise only the ready path
        // here. The PTX driver tests the sleep path with a bounded loop.
        if (!bad) {
            strata::kernels::doorbell_wait(device_signals+3,device_signals+4,stream);
            reference::doorbell_wait_kernel<<<1,1,0,stream>>>(device_signals+4,device_signals+3);
            CHECK(cudaGetLastError());
            CHECK(cudaStreamSynchronize(stream));
        }
    }
    std::printf("Mapped copy, tail, signal, ring and ready wait mismatch=%d\n",bad);
    // Start one aligned vector into each buffer to check both guards.
    constexpr int guard=4, width=516, nrows=3;
    constexpr int32_t order[]={2,0,3,1};
    constexpr uint32_t special[]={0x80000000u,0x7fc00042u,1u,0x7f800001u};
    std::memcpy(src,special,sizeof(special));
    int32_t* rows;
    // Row indices, active count and separate block counters for each implementation.
    CHECK(cudaMallocManaged(&rows,sizeof(order)+3*sizeof(int32_t)));
    std::copy_n(order,4,rows);
    int vector_bad=0;
    for (bool scatter : {false,true}) {
        std::fill_n(got,size,-1);
        std::fill_n(ref,size,-1);
        auto* in=reinterpret_cast<const float*>(device_src);
        auto* out=reinterpret_cast<float*>(got+guard);
        auto* base=reinterpret_cast<float4*>(ref+guard);
        auto* input4=reinterpret_cast<const float4*>(device_src);
        constexpr int count=65540; // one more vector than 64 blocks of 256
        static_assert(count+guard<size);
        if (scatter) {
            strata::kernels::scatter_rows_f32(in,out,rows,nrows,width,stream);
            reference::scatter_rows_kernel<<<nrows,128,0,stream>>>(input4,base,rows,width/4);
        } else {
            strata::kernels::copy_from_mapped(out,in,count,stream);
            reference::copy_from_mapped_kernel<<<64,256,0,stream>>>(base,input4,count/4);
        }
        CHECK(cudaGetLastError());
        CHECK(cudaStreamSynchronize(stream));
        for (int i=0;i<size;++i) {
            int j=i-guard;
            int32_t expected=-1;
            if (!scatter && j>=0 && j<count) expected=src[j];
            if (scatter && j>=0) {
                for (int row=0;row<nrows;++row)
                    if (j/width==order[row]) expected=src[row*width+j%width];
            }
            vector_bad+=got[i]!=expected || ref[i]!=expected;
        }
    }
    std::printf("Mapped float4 copy, scatter and guards mismatch=%d\n",vector_bad);
    bad+=vector_bad;
    int row_bad=0;
    auto* count_ptr=rows+4;
    // The real polling kernel is unbounded. Supply a ready flag before
    // launch and also test calls that omit the two trailing arguments.
    constexpr uint32_t ready=0x80000001u;
    signals[1]=ready;
    for (int hits : {0,1,3,4}) for (bool wait : {false,true}) {
        *count_ptr=hits;
        std::fill_n(got,size,-1);
        std::fill_n(ref,size,-1);
        auto* in=reinterpret_cast<const float*>(device_src);
        auto* out=reinterpret_cast<float*>(got+guard);
        auto* base=reinterpret_cast<float4*>(ref+guard);
        auto* input4=reinterpret_cast<const float4*>(device_src);
        if (wait) {
            strata::kernels::copy_rows_from_mapped_after(device_signals+1,ready,out,in,4,width,rows,count_ptr,stream);
            reference::copy_rows_from_mapped_kernel<<<4,128,0,stream>>>(
                base,input4,width/4,rows,count_ptr,device_signals+1,ready);
        } else {
            strata::kernels::copy_rows_from_mapped(out,in,4,width,rows,count_ptr,stream);
            reference::copy_rows_from_mapped_kernel<<<4,128,0,stream>>>(base,input4,width/4,rows,count_ptr);
        }
        CHECK(cudaGetLastError());
        CHECK(cudaStreamSynchronize(stream));
        for (int i=0;i<size;++i) {
            int j=i-guard;
            int32_t expected=-1;
            if (j>=0 && j<4*width)
                expected=std::find(order,order+hits,j/width)==order+hits?src[j]:0;
            row_bad+=got[i]!=expected || ref[i]!=expected;
        }
    }
    std::printf("Mapped row copy, zero fill and guards mismatch=%d\n",row_bad);
    bad+=row_bad;
    constexpr uint32_t done_tag=0x80000042u, flag_tag=0xfedcba98u;
    int signal_bad=0;
    int* finished=rows+5;
    for (int active : {-1,0,2,3}) for (unsigned mask=0;mask<4;++mask) {
        const bool fixed=active!=3;
        if (fixed && (mask&1)) continue; // fixed grid has only a flag
        int blocks=fixed?4:active;
        int written=active<0?blocks:active;
        *count_ptr=written;
        finished[0]=finished[1]=0;
        std::fill_n(signals,6,0u);
        std::fill_n(got,size,-1);
        std::fill_n(ref,size,-1);
        auto* in=reinterpret_cast<const float*>(device_src);
        auto* out=reinterpret_cast<float*>(got+guard);
        auto* base=reinterpret_cast<float4*>(ref+guard);
        auto* input4=reinterpret_cast<const float4*>(device_src);
        if (fixed) {
            auto* count=active<0?nullptr:count_ptr;
            strata::kernels::scatter_rows_and_signal_fixed_f32(in,out,rows,count,blocks,width,
                finished,stream,mask&2?device_signals+2:nullptr,flag_tag);
            reference::scatter_rows_and_signal_fixed_kernel<<<blocks,128,0,stream>>>(
                input4,base,rows,count,width/4,finished+1,mask&2?device_signals+4:nullptr,flag_tag);
        } else {
            strata::kernels::scatter_rows_and_signal_f32(in,out,rows,blocks,width,
                mask&1?device_signals+1:nullptr,done_tag,finished,stream,mask&2?device_signals+2:nullptr,flag_tag);
            reference::scatter_rows_and_signal_kernel<<<blocks,128,0,stream>>>(
                input4,base,rows,width/4,mask&1?device_signals+3:nullptr,done_tag,
                finished+1,mask&2?device_signals+4:nullptr,flag_tag);
        }
        CHECK(cudaGetLastError());
        CHECK(cudaStreamSynchronize(stream));
        signal_bad+=finished[0]!=0 || finished[1]!=0 || signals[0]!=0 || signals[5]!=0;
        signal_bad+=signals[1]!=signals[3] || signals[1]!=(mask&1?done_tag:0u);
        signal_bad+=signals[2]!=signals[4] || signals[2]!=(mask&2?flag_tag:0u);
        for (int i=0;i<size;++i) {
            int j=i-guard;
            int32_t expected=-1;
            if (j>=0 && j<4*width)
                for (int row=0;row<written;++row)
                    if (j/width==order[row]) expected=src[row*width+j%width];
            signal_bad+=got[i]!=expected || ref[i]!=expected;
        }
    }
    std::printf("Scatter signals, block counters and guards mismatch=%d\n",signal_bad);
    bad+=signal_bad;
    CHECK(cudaFree(rows));
    CHECK(cudaFree(got));
    CHECK(cudaFree(ref));
    CHECK(cudaFreeHost(src));
    CHECK(cudaFreeHost(signals));
    return bad!=0;
}
#endif

static int verify(int device) {
    CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop,device));
    std::printf("Elementwise %s Strata API\n",prop.name);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
#ifdef GPUCC_TEST_MAPPED_IO
    if (verify_mapped(stream)) return 1;
#endif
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
    // Include two rows (QSA), partial warps, the short-row cache boundary
    // and full blocks. Compare the storage beyond the last row as well.
    for (int rows : {2,4,7}) {
        for (int cols : {1,31,32,33,255,256,257,1025}) {
            for (bool weighted : {false,true}) {
                const float* w=weighted?scales:nullptr;
                int length=rows*cols;
                int check=(rows+4)*cols;
                std::copy_n(offsets,length,out);
                std::fill(out+length,out+check,-777.f);
                std::copy_n(out,check,ref);
                rms_norm_weighted(out,w,rows,cols,1.e-5f,stream);
                reference::rms_norm_weighted_kernel<<<(rows+3)/4,128,0,stream>>>(ref,w,rows,cols,1.e-5f);
                CHECK(cudaGetLastError());
                CHECK(cudaStreamSynchronize(stream));
                bad+=compare(weighted?"weighted RMS":"RMS",out,ref,check);
                for (int i=length;i<check;++i) if (out[i]!=-777.f) return 1;
            }
        }
    }
    float *alpha;
    CHECK(cudaMallocManaged(&alpha,size*sizeof(float)));
    std::copy_n(offsets,size,alpha);
    for (int i=0;i<6;++i) scales[i]=0.f;
    alpha[0]=19.999998f; alpha[1]=20.f; alpha[2]=20.000002f;
    alpha[3]=89.f; alpha[4]=-105.f; alpha[5]=-0.f;
    std::fill_n(out,size,-777.f);
    std::fill_n(ref,size,-777.f);
    gdn_gate(alpha,scales,offsets,out,1,n,stream);
    reference::gdn_gate_kernel<<<blocks,256,0,stream>>>(alpha,scales,offsets,ref,n);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
    bad+=compare("gdn gate",out,ref,size);
    CHECK(cudaFree(alpha));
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
    bad+=verify_conversions(stream);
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
