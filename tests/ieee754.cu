// Compile the exact same kernel with NVCC and gpucc. Keep every output bit.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include "fp_ops.cu"

#define CHECK(call) do { if ((call)!=0) { std::fprintf(stderr,"failed %s\n",#call); return 2; } } while(0)
template<class T,class U>
int verify(CUmodule mod,const char* sm,const char* kernel,const U (&bits)[16]) {
    static_assert(sizeof(U)==sizeof(T));
    constexpr int ops=sizeof(T)==4?7:9;
    constexpr int n=65536;
    constexpr int shared=sizeof(T)==4?0:128*sizeof(T);
    constexpr int bytes=n*sizeof(T);
    T *a,*b,*c,*out,*ref;
    T scale=-0.125;
    CHECK(cudaMallocManaged(&a,bytes));
    CHECK(cudaMallocManaged(&b,bytes));
    CHECK(cudaMallocManaged(&c,bytes));
    CHECK(cudaMallocManaged(&out,ops*bytes));
    CHECK(cudaMallocManaged(&ref,ops*bytes));
    unsigned seed=123;
    auto next=[&]() -> U {
        seed=seed*1664525u+1013904223u;
        if constexpr (sizeof(U)==4) return seed;
        else {
            U high=seed;
            seed=seed*1664525u+1013904223u;
            return (high<<32)|seed;
        }
    };
    for (int i=0;i<n;++i) {
        U x=i<4096?bits[i%16]:next();
        U y=i<4096?bits[(i/16)%16]:next();
        U z=i<4096?bits[i/256]:next();
        std::memcpy(a+i,&x,sizeof(T)); std::memcpy(b+i,&y,sizeof(T)); std::memcpy(c+i,&z,sizeof(T));
    }
    CHECK(cudaMemset(out,0x55,ops*bytes));
    CHECK(cudaMemset(ref,0xaa,ops*bytes));
    if constexpr (sizeof(T)==8) fp_ops64<<<n/128,128,shared>>>(a,b,c,ref,scale);
    else fp_ops<<<n/128,128>>>(a,b,c,ref);
    CHECK(cudaDeviceSynchronize());
    CUfunction fn;
    CHECK(cuModuleGetFunction(&fn,mod,kernel));
    void* args[]={&a,&b,&c,&out,&scale};
    CHECK(cuLaunchKernel(fn,n/128,1,1,128,1,1,shared,nullptr,args,nullptr));
    CHECK(cudaDeviceSynchronize());
    int errors=0, distinct=0;
    for (int i=0;i<ops*n;++i) {
        if (i%ops==5 && std::memcmp(ref+i,ref+i+1,sizeof(T))) ++distinct;
        if (std::memcmp(out+i,ref+i,sizeof(T))) {
            if (errors<4) std::fprintf(stderr,"row %d op %d: %a vs %a\n",i/ops,i%ops,out[i],ref[i]);
            ++errors;
        }
    }
    std::printf("SM%s %s mismatch=%d/%d distinct fused results=%d\n",sm,kernel,errors,ops*n,distinct);
    CHECK(cudaFree(a)); CHECK(cudaFree(b)); CHECK(cudaFree(c));
    CHECK(cudaFree(out)); CHECK(cudaFree(ref));
    return errors || !distinct;
}

int verify_literals(CUmodule mod,bool nvcc) {
    constexpr int count=10;
    double *out,*ref;
    CHECK(cudaMallocManaged(&out,count*sizeof(double)));
    CHECK(cudaMallocManaged(&ref,count*sizeof(double)));
    CHECK(cudaMemset(out,0x55,count*sizeof(double)));
    CHECK(cudaMemset(ref,0xaa,count*sizeof(double)));
    fp_literals<<<1,1>>>(ref);
    CHECK(cudaDeviceSynchronize());
    CUfunction fn;
    CHECK(cuModuleGetFunction(&fn,mod,"fp_literals"));
    void* args[]={&out};
    CHECK(cuLaunchKernel(fn,1,1,1,1,1,1,0,nullptr,args,nullptr));
    CHECK(cudaDeviceSynchronize());
    // Exact IEEE binary64 representations after direct destination rounding.
    constexpr uint64_t golden[count]={1,0x0010000000000000ULL,0x7fefffffffffffffULL,
        0x3ff0000000000000ULL,0x3ff0000000000001ULL,0x3ff0000000000000ULL,
        0x3ff0000020000000ULL,0x8000000000000000ULL,0x3ff0000000000002ULL,
        0x3ff0000020000000ULL};
    if (!nvcc) std::memcpy(ref,golden,sizeof(golden));
    int errors=0;
    for (int i=0;i<count;++i) {
        if (std::memcmp(out+i,ref+i,sizeof(double))) {
            std::fprintf(stderr,"literal %d: %a vs %a\n",i,out[i],ref[i]);
            ++errors;
        }
    }
    std::printf("literal mismatch=%d/%d\n",errors,count);
    CHECK(cudaFree(out)); CHECK(cudaFree(ref));
    return errors;
}

int main(int argc,char** argv) {
    bool nvcc=argc==4 && std::strcmp(argv[3],"nvcc")==0;
    if (argc!=3 && !nvcc) return 2;
    int ndev=0, device=-1;
    CHECK(cudaGetDeviceCount(&ndev));
    for (int i=0;i<ndev;++i) {
        cudaDeviceProp p{};
        CHECK(cudaGetDeviceProperties(&p,i));
        if (10*p.major+p.minor==std::atoi(argv[2])) device=i;
    }
    if (device<0) return 77;
    CHECK(cudaSetDevice(device));
    constexpr unsigned bits[]={0,0x80000000,1,0x80000001,0x007fffff,0x00800000,
        0x3f800000,0xbf800000,0x3f800001,0x3f7fffff,0x33800000,0x7f7fffff,
        0xff7fffff,0x7f800000,0xff800000,0x7fc00001};
    constexpr uint64_t bits64[]={0,0x8000000000000000ULL,1,0x8000000000000001ULL,
        0x000fffffffffffffULL,0x0010000000000000ULL,0x3ff0000000000000ULL,0xbff0000000000000ULL,
        0x3ff0000000000001ULL,0x3fefffffffffffffULL,0x3ca0000000000000ULL,0x7fefffffffffffffULL,
        0xffefffffffffffffULL,0x7ff0000000000000ULL,0xfff0000000000000ULL,0x7ff8000000000001ULL};
    CHECK(cudaFree(nullptr));
    CUmodule mod;
    CHECK(cuModuleLoad(&mod,argv[1]));
    CHECK(verify<float>(mod,argv[2],"fp_ops",bits));
    CHECK(verify<double>(mod,argv[2],"fp_ops64",bits64));
    CHECK(verify_literals(mod,nvcc));
    CHECK(cuModuleUnload(mod));
    return 0;
}
