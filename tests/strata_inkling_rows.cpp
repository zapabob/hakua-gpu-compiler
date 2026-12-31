#include "ink_host_avx512.h"

#ifdef GPUCC_ROW_REFERENCE
// Use a scalar ABI probe so this test is safe on hosts without AVX-512.
float strata::ink::host_avx512::dot_sk_sub64(const uint8_t* pl, int fmt, int g,
        const int8_t* qs, float d, float s, float eff, const int8_t (*lut)[5]) noexcept {
    return (pl[fmt]+qs[g]+lut[g][4])*d+s+eff;
}
extern "C" float gpucc_row(const uint8_t*,const int8_t*,const int8_t (*)[5]);
int main() {
    const uint8_t bytes[]={7,240};
    const int8_t codes[]={2,-120};
    const int8_t rows[2][5]={{0,0,0,0,3},{0,0,0,0,-100}};
    return gpucc_row(bytes,codes,rows)==43.5f ? 0 : 1;
}
#else
extern "C" float gpucc_row(const uint8_t* bytes,const int8_t* codes,const int8_t (*rows)[5]) {
    return strata::ink::host_avx512::dot_sk_sub64(bytes,1,1,codes,2.0f,0.5f,3.0f,rows);
}
#endif
