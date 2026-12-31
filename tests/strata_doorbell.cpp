#include "strata/core/doorbell_res.hpp"

#ifdef GPUCC_DOORBELL_REFERENCE
#include <cstdio>
extern "C" const int32_t* gpucc_res(const int32_t*,bool,int,bool);
int main() {
    int32_t layer[3]={3,5,8};
    int checked=0;
    for (int loop=0;loop<2;++loop)
        for (int pass=-2;pass<=2;++pass)
            for (int admit=0;admit<2;++admit)
                for (int index=-1;index<3;++index) {
                    const int32_t* p=index<0?nullptr:layer+index;
                    const auto expected=strata::core::doorbell_res_ptr(p,loop!=0,pass,admit!=0);
                    if (gpucc_res(p,loop!=0,pass,admit!=0)!=expected) {
                        std::fprintf(stderr,"doorbell mismatch loop=%d pass=%d admit=%d index=%d\n",
                                     loop,pass,admit,index);
                        return 1;
                    }
                    ++checked;
                }
    std::printf("Strata doorbell: %d pointer results match MSVC\n",checked);
}
#else
extern "C" const int32_t* gpucc_res(const int32_t* p,bool loop,int pass,bool admit) {
    return strata::core::doorbell_res_ptr(p,loop,pass,admit);
}
#endif
