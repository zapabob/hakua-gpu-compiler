// Compare the actual Strata bodies with GPUCC inline PTX, including tail lanes.
#include "elementwise.cuh"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <initializer_list>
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

static int verify(int device) {
    CHECK(cudaSetDevice(device));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop,device));
    std::printf("Elementwise %s Strata API\n",prop.name);
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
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
