#include <cstdio>
#include <cstring>

extern "C" void scalar_pairs(int, double*);
extern "C" void ref_scalar_pairs(int, double*);

int main() {
    for (int n=0;n<=256;++n) {
        double actual[32]{}, expected[32]{};
        scalar_pairs(n,actual);
        ref_scalar_pairs(n,expected);
        for (int i=0;i<32;++i) {
            if (std::memcmp(actual+i,expected+i,sizeof(double))) {
                std::fprintf(stderr,"scalar pair n=%d slot=%d got=%g expected=%g\n",
                             n,i,actual[i],expected[i]);
                return 1;
            }
        }
    }
    std::puts("GPU scalar template pairs PASS (8224 bitwise comparisons)");
}
