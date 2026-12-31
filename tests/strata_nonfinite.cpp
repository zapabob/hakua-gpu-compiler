#include "ptx_check.hpp"

// Run the extracted Strata kernel against a host bit-pattern oracle.
int main(int argc, char** argv) {
    if (argc!=4) return 2;
    const int blocks=std::atoi(argv[2]);
    if (blocks<1 || blocks>1024) return 2;
    DRIVER(cuInit(0));
    int count=0, target=std::atoi(argv[3]);
    DRIVER(cuDeviceGetCount(&count));
    CUdevice device=-1;
    for (int i=0;i<count;++i) {
        CUdevice candidate;
        int major,minor;
        DRIVER(cuDeviceGet(&candidate,i));
        DRIVER(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,candidate));
        DRIVER(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,candidate));
        if (major*10+minor==target) { device=candidate; break; }
    }
    if (device<0) { std::fprintf(stderr,"No visible sm_%d device\n",target); return 77; }
    CUcontext ctx;
    DRIVER(cuDevicePrimaryCtxRetain(&ctx,device));
    DRIVER(cuCtxSetCurrent(ctx));
    CUmodule module;
    DRIVER(cuModuleLoad(&module,argv[1]));
    constexpr int rows=7;
    for (int n : {1,257,4095,4096,8193}) {
        int per=(n+blocks-1)/blocks;
        std::vector<unsigned> bits(rows*n), flags(rows*blocks);
        const unsigned values[]={0x80000000u,1,0x7f7fffffu,0x7f800000u,
                                 0xff800000u,0x7fc00042u,0x7f800001u};
        for (int row=0;row<rows;++row) {
            for (int col=0;col<n;++col) {
                unsigned v=(col==n-1 || col==per || col==255 || col==256)
                    ? values[row] : 0x3f800000u;
                bits[row*n+col]=v;
                if ((v&0x7f800000u)==0x7f800000u) flags[row*blocks+col/per]=1;
            }
        }
        CUdeviceptr x,out;
        DRIVER(cuMemAlloc(&x,bits.size()*sizeof(unsigned)));
        DRIVER(cuMemAlloc(&out,flags.size()*sizeof(unsigned)));
        DRIVER(cuMemcpyHtoD(x,bits.data(),bits.size()*sizeof(unsigned)));
        DRIVER(cuMemsetD32(out,0xdeadbeefu,flags.size()));
        void* args[]={&x,&n,&per,&out};
        run(module,"logits_nonfinite_kernel",blocks,rows,256,1,args);
        verify(out,flags,"Strata nonfinite flags");
        DRIVER(cuMemFree(out));
        DRIVER(cuMemFree(x));
    }
    DRIVER(cuModuleUnload(module));
    DRIVER(cuCtxSetCurrent(nullptr));
    DRIVER(cuDevicePrimaryCtxRelease(device));
}
