#include <algorithm>
#include <cuda.h>
#ifdef GPUCC_HEADER
#include GPUCC_HEADER
using namespace gpucc_generated;
#endif
#include "ptx_check.hpp"

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    DRIVER(cuInit(0));
    int count=0, target=std::atoi(argv[2]);
    DRIVER(cuDeviceGetCount(&count));
    CUdevice device=-1;
    for (int i=0; i<count; ++i) {
        CUdevice candidate;
        int major, minor;
        DRIVER(cuDeviceGet(&candidate,i));
        DRIVER(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,candidate));
        DRIVER(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,candidate));
        if (10*major+minor==target) { device=candidate; break; }
    }
    if (device<0) { std::printf("sm_%d is unavailable\n",target); return 77; }
    CUcontext context;
    DRIVER(cuDevicePrimaryCtxRetain(&context,device));
    DRIVER(cuCtxSetCurrent(context));
    CUmodule module;
#ifdef GPUCC_HEADER
    DRIVER(load(&module));
#else
    DRIVER(cuModuleLoad(&module,argv[1]));
#endif
    constexpr int size=256;
    CUdeviceptr x,y,out;
    DRIVER(cuMemAlloc(&x,size*4));
    DRIVER(cuMemAlloc(&y,size*4));
    DRIVER(cuMemAlloc(&out,size*4));

    std::vector<float> a(size), b(size), expected(size,-99.0f);
    int n=239;
    float gain=2.5f;
    for (int i=0; i<size; ++i) { a[i]=float(i-32); b[i]=float(2*i); }
    DRIVER(cuMemcpyHtoD(x,a.data(),size*4));
    DRIVER(cuMemcpyHtoD(y,b.data(),size*4));
    DRIVER(cuMemcpyHtoD(out,expected.data(),size*4));
    for (int i=0; i<n; ++i) expected[i]=a[i]*gain+b[i];
#ifdef GPUCC_HEADER
    DRIVER(launch_launch(module,x,y,out,gain,n));
    DRIVER(cuCtxSynchronize());
    if (launch_launch(module,x,y,out,gain,2147483647)!=CUDA_ERROR_INVALID_VALUE) return 1;
#else
    void* saxpy[]={&x,&y,&out,&gain,&n};
    run(module,"saxpy",4,1,64,1,saxpy);
#endif
    verify(out,expected,"saxpy including untouched tail");

    for (int i=0; i<n; ++i) expected[i]=a[i]<0 ? -a[i] : a[i]+1.5f;
    void* stride[]={&out,&x,&n};
    run(module,"stride",2,1,32,1,stride);
    verify(out,expected,"grid-stride loop");

    for (int i=0;i<size;++i) {
        float v=a[i^1]*2.0f+1.0f;
        expected[i]=(v<-12.0f?-12.0f:v>37.0f?37.0f:v)+a[i^16];
    }
    void* pairs[]={&x,&out};
    run(module,"warp_pairs",4,1,64,1,pairs);
    verify(out,expected,"warp shuffle and fused clamp");

    std::vector<int> input(size), reversed(size);
    for (int i=0; i<size; ++i) input[i]=i*7-150;
    for (int i=0; i<size; ++i) reversed[i]=input[(i/64)*64+63-i%64];
    DRIVER(cuMemcpyHtoD(x,input.data(),size*4));
    void* reverse[]={&x,&out};
    run(module,"reverse_blocks",4,1,64,1,reverse);
    verify(out,reversed,"shared reversal");

#ifdef GPUCC_HEADER
    CUstream stream;
    DRIVER(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    for (int width : {32,128}) {
        DRIVER(launch_reverse_async(module,out,x,size,width,stream));
        DRIVER(cuStreamSynchronize(stream));
        for (int i=0;i<size;++i) reversed[i]=input[i/width*width+width-1-i%width];
        verify(out,reversed,"dynamic shared alias");
    }
    if (launch_reverse_async(module,out,x,size,0,stream)!=CUDA_ERROR_INVALID_VALUE ||
        launch_round_trip(module,x,y,0)!=CUDA_ERROR_INVALID_VALUE ||
        launch_round_trip(module,x,y,-1)!=CUDA_ERROR_INVALID_VALUE) return 1;
    DRIVER(launch_round_trip(module,x,y,256));
    DRIVER(cuCtxSynchronize());
    verify(x,input,"ordered launches");
    for (int i=0;i<size;++i) reversed[i]=input[i/64*64+63-i%64];
    verify(y,reversed,"intermediate result");
    int limit, fixed;
    CUfunction largeFn;
    DRIVER(cuDeviceGetAttribute(&limit,CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,device));
    DRIVER(cuModuleGetFunction(&largeFn,module,"large_tile"));
    DRIVER(cuFuncGetAttribute(&fixed,CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,largeFn));
    std::printf("sm_%d opt-in %d bytes, static %d bytes\n",target,limit,fixed);
    if (fixed<256 || limit-fixed<65536) return 1;
    if (invoke_large_tile(module,1,64,limit-fixed+1,stream,out,16384)!=CUDA_ERROR_INVALID_VALUE) return 1;
    std::vector<int> tail(64);
    for (int i=0;i<64;++i) tail[i]=10+4*(63-i);
    DRIVER(launch_large(module,out,16384));
    DRIVER(cuCtxSynchronize());
    verify(out,tail,"64 KiB dynamic tail plus static");
    for (int bytes : {limit-fixed,49152,4096}) {
        DRIVER(cuMemsetD32Async(out,0,64,stream));
        DRIVER(invoke_large_tile(module,1,64,bytes,stream,out,bytes/4));
        DRIVER(cuStreamSynchronize(stream));
        verify(out,tail,"mixed shared memory");
    }
    DRIVER(cuStreamDestroy(stream));
#endif

    std::vector<unsigned> xy(size);
    for (int i=0; i<size; ++i) xy[i]=(i/16)*100+i%16+target*10;
#ifdef GPUCC_HEADER
    DRIVER(launch_plane(module,out,8));
    DRIVER(cuCtxSynchronize());
#else
    void* coords[]={&out};
    run(module,"coordinates",2,4,8,4,coords);
#endif
    verify(out,xy,"2D coordinates");
#ifdef GPUCC_HEADER
    DRIVER(launch_cube(module,out,{2,2,2}));
    DRIVER(cuCtxSynchronize());
    for (int i=0;i<size;++i) xy[i]=(i/64)*10000+(i/8%8)*100+i%8;
    verify(out,xy,"3D coordinates");
    if (launch_cube(module,out,{2,0,2})!=CUDA_ERROR_INVALID_VALUE ||
        launch_cube(module,out,{1,1,65536})!=CUDA_ERROR_INVALID_VALUE ||
        invoke_volume(module,1,{32,32,2},0,nullptr,out)!=CUDA_ERROR_INVALID_VALUE ||
        invoke_volume(module,1,{1,1,65},0,nullptr,out)!=CUDA_ERROR_INVALID_VALUE) return 1;
#endif
#ifdef GPUCC_HEADER
    if (invoke_reverse64(module,1,64,4,nullptr,out,0.5)!=CUDA_ERROR_INVALID_VALUE) return 1;
    DRIVER(launch_reverse_double(module,out,0.5));
    DRIVER(cuCtxSynchronize());
    std::vector<double> reversed64(64);
    for (int i=0;i<64;++i) reversed64[i]=63.5-i;
    verify(out,reversed64,"dynamic double");
#endif
    CUdeviceptr absent=0;
    void* conditionalArgs[]={&out,&absent};
    run(module,"conditional_local",1,1,64,1,conditionalArgs);
    std::vector<double> local(64);
    for (int i=0;i<64;++i)
        local[i]=i==0?10.0:i%4==0?i+0.5:i%4==1?i+1.5:i%4==2?0:10.5;
    verify(out,local,"conditional local array");
    void* exchange[]={&out};
    run(module,"subgroup_exchange",1,1,64,1,exchange);
    for (int i=0;i<64;++i) {
        int lane=i%8;
        auto value=[](int j){return (j+1)*1.00000000023283064365386962890625;};
        local[i]=value(lane==0?i:i-1)+value(lane==7?i:i+1)*128.0+
                 value(i-lane+3)*16384.0+value(i^2)*2097152.0;
    }
    verify(out,local,"double shuffle across eight-lane groups");
    void* spaces[]={&out};
    run(module,"pointer_spaces",1,1,64,1,spaces);
    std::vector<float> pointers(64);
    for (int i=0;i<64;++i) {
        float value=9+63-i+(i==0?1:7+i)+9;
        pointers[i]=value+2+(i==0?1:value);
    }
    verify(out,pointers,"shared, local and global helper pointers");
    DRIVER(cuMemsetD32(out,0,65));
    DRIVER(cuMemsetD32(x,0,1));
    DRIVER(cuMemsetD32(y,0,2));
    void* tickets[]={&out,&x,&y};
    run(module,"tickets",17,1,64,1,tickets);
    std::vector<unsigned> counts(65,17);
    counts[64]=17*64;
    verify(out,counts,"shared tickets and contended global counters");
    verify(x,std::vector<float>{544.0f},"float atomicAdd");
    verify(y,std::vector<double>{272.0},"double atomicAdd");
    DRIVER(cuMemsetD32(out,42,1));
    void* values[]={&out};
    run(module,"atomic_values",1,1,1,1,values);
    verify(out,std::vector<int>{12,42,7,-8,-8,-12,15,13,5,13,-8},"atomic return values");
    using U64=unsigned long long;
    const U64 base=0xffffffffull;
    DRIVER(cuMemcpyHtoD(x,&base,sizeof(base)));
    void* wideArgs[]={&out,&x};
    run(module,"wide_tickets",1,1,64,1,wideArgs);
    std::vector<U64> tickets64(65);
    DRIVER(cuMemcpyDtoH(tickets64.data(),out,65*sizeof(U64)));
    std::sort(tickets64.begin(),tickets64.begin()+64);
    for (unsigned i=0;i<=64;++i) if (tickets64[i]!=base+i) std::exit(1);
    verify(x,std::vector<U64>{base+64},"64-bit global tickets");
    DRIVER(cuMemsetD32(y,0,2));
    void* wideValues[]={&x,&y};
    run(module,"wide_values",1,1,1,1,wideValues);
    verify(x,std::vector<U64>{0,base+64,1ull<<63,1ull<<63,5,(1ull<<48)+5,
                             (1ull<<48)+1,1ull<<48},"64-bit atomics");
    verify(y,std::vector<long long>{4294967296ll,0,-4294967297ll},"signed extrema");
    for (unsigned lanes : {16u,32u}) {
        unsigned mask=lanes==32 ? 0xffffffffu : 0xffffu;
        std::vector<unsigned> votes(256,0xdeadbeefu);
        DRIVER(cuMemsetD32(out,0xdeadbeefu,256));
        void* args[]={&out,&mask};
        run(module,"warp_votes",1,1,lanes,1,args);
        for (unsigned lane=0;lane<lanes;++lane) {
            votes[lane]=mask;
            votes[32+lane]=mask & 0xaaaaaaaau;
            votes[64+lane]=lanes==32;
            votes[96+lane]=lanes==16;
            votes[128+lane]=votes[160+lane]=mask & (0x11111111u << (lane%4));
            votes[192+lane]=1;
            votes[224+lane]=mask & 0xffff0000u;
        }
        verify(out,votes,"warp votes and 32/64-bit match masks");
    }
    run(module,"warp_rank",1,1,32,1,values);
    std::vector<unsigned> ranks(256);
    for (unsigned i=0;i<32;++i) {
        ranks[i]=i%4;
        ranks[i+32]=i/4;
        ranks[i+64]=i ? i+1 : 0;
        ranks[i+96]=i ? 31-i : 32;
        ranks[i+128]=i ? 1u<<(31-i) : 0;
        ranks[i+160]=i ? 33+i : 0;
        ranks[i+192]=i ? 31-i : 64;
        ranks[i+224]=i ? i+1+(1u<<(31-i)) : 0;
    }
    verify(out,ranks,"warp group leaders, ranks and bit operations");
    DRIVER(cuMemsetD32(out,0,256));
    run(module,"block_votes",2,1,96,1,values);
    std::vector<int> blocks(256);
    for (int b=0;b<2;++b) {
        for (int i=0;i<96;++i) blocks[b*128+i]=(i+32)%96+1+32;
        blocks[b*128+96]=1-b;
        blocks[b*128+97]=b;
        blocks[b*128+98]=96;
    }
    verify(out,blocks,"block votes and shared memory visibility");
    std::vector<unsigned> words{0,0x80000000u,1,0x7f800000u,0xff800000u,0x7fc00042u,0x7f800001u};
    std::vector<U64> pairs64{0,1ull<<63,1,0x7ff0000000000000ull,0xfff0000000000000ull,
                             0x7ff8000000000042ull,0x7ff0000000000001ull};
    DRIVER(cuMemcpyHtoD(x,words.data(),words.size()*sizeof(unsigned)));
    DRIVER(cuMemcpyHtoD(y,pairs64.data(),pairs64.size()*sizeof(U64)));
    DRIVER(cuMemsetD32(x+7*sizeof(unsigned),0xdeadbeefu,7));
    DRIVER(cuMemsetD32(y+7*sizeof(U64),0xdeadbeefu,14));
    void* views[]={&x,&y};
    run(module,"bit_views",1,1,7,1,views);
    verify(x+7*sizeof(unsigned),words,"binary32 bit views");
    verify(y+7*sizeof(U64),pairs64,"binary64 bit views");
    DRIVER(cuMemFree(out));
    DRIVER(cuMemFree(y));
    DRIVER(cuMemFree(x));
    DRIVER(cuModuleUnload(module));
    DRIVER(cuCtxSetCurrent(nullptr));
    DRIVER(cuDevicePrimaryCtxRelease(device));
    return 0;
}
