#include <cstdint>
#include <cstdio>
#include <cstring>
#include <float.h>
#include <immintrin.h>

extern "C" void from_c(float,float,float,float*);
extern "C" void from_cpp(float,float,float,float*);
extern "C" void from_c64(double,double,double,double*);
extern "C" void from_cpp64(double,double,double,double*);

extern "C" void ref_c(float,float,float,float*);
extern "C" void ref_cpp(float,float,float,float*);
extern "C" void ref_c64(double,double,double,double*);
extern "C" void ref_cpp64(double,double,double,double*);

template<class F,class U>
int check(const U* special,void (*c)(F,F,F,F*),void (*cpp)(F,F,F,F*),
          void (*nativeC)(F,F,F,F*),void (*nativeCpp)(F,F,F,F*)) {
    int bad=0;
    uint64_t seed=9037;
    auto value=[&](int i,int shift) {
        seed=seed*6364136223846793005ULL+1;
        U bits=i<4096?special[(i>>shift)&15]:U(seed);
        F x;
        std::memcpy(&x,&bits,sizeof(x));
        return x;
    };
    for (int i=0;i<65536;++i) {
        F x=value(i,0),y=value(i,4),z=value(i,8);
        F reference[5]={}, cppReference[5]={};
        nativeC(x,y,z,reference);
        nativeCpp(x,y,z,cppReference);
        F actual[5]={}, other[5]={};
        c(x,y,z,actual);
        cpp(x,y,z,other);
        for (int op=0;op<5;++op) {
            if (std::memcmp(actual+op,reference+op,sizeof(F)) ||
                std::memcmp(other+op,cppReference+op,sizeof(F))) {
                if (bad<10) {
                    auto raw=[](F v) {
                        U word;
                        std::memcpy(&word,&v,sizeof(v));
                        return static_cast<unsigned long long>(word);
                    };
                    std::fprintf(stderr,"case %d op %d x=%llx y=%llx MSVC-C=%llx MSVC-CPP=%llx C=%llx C++=%llx\n",
                                 i,op,raw(x),raw(y),raw(reference[op]),raw(cppReference[op]),raw(actual[op]),raw(other[op]));
                }
                ++bad;
            }
        }
    }
    std::printf("binary%zu C/C++ vs MSVC mismatch=%d/327680\n",8*sizeof(F),bad);
    return bad;
}
int main() {
    // Nearest-even, exceptions masked, no flush-to-zero or denormals-are-zero.
    _mm_setcsr(0x1f80);
    const uint32_t single[]={0,0x80000000,1,0x80000001,0x007fffff,0x00800000,
        0x3f800000,0xbf800000,0x3f800001,0x3f7fffff,0x33800000,0x7f7fffff,
        0xff7fffff,0x7f800000,0xff800000,0x7fc00001};
    const uint64_t wide[]={0,0x8000000000000000ULL,1,0x8000000000000001ULL,
        0xfffffffffffffULL,0x10000000000000ULL,0x3ff0000000000000ULL,0xbff0000000000000ULL,
        0x3ff0000000000001ULL,0x3fefffffffffffffULL,0x3ca0000000000000ULL,0x7fefffffffffffffULL,
        0xffefffffffffffffULL,0x7ff0000000000000ULL,0xfff0000000000000ULL,0x7ff8000000000001ULL};
    int bad=check(single,from_c,from_cpp,ref_c,ref_cpp);
    bad+=check(wide,from_c64,from_cpp64,ref_c64,ref_cpp64);
    return bad!=0;
}
