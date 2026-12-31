#include "strata/kernels/native_qsa_indexer.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
static int setters;
void native_qsa_indexer_set_enabled(bool on) { setters |= on ? 1 : 8; }
void native_qsa_set_enabled(bool on) { setters |= on ? 2 : 16; }
void native_rope_set_enabled(bool on) { setters |= on ? 4 : 32; }
}

int main() {
    using namespace strata::kernels;
    const char* settings[] = {"", "0", "1", "00", "off"};
    for (const char* setting : settings) {
        if (_putenv_s("STRATA_NATIVE_QSA_INDEXER",setting)) return 2;
        bool enabled=!(setting[0]=='0' && !setting[1]);
        setters=0;
        hakua_apply_native_qsa_indexer_defaults();
        if (setters!=(enabled?7:0)) return 3;
        for (int mask=0;mask<64;++mask) {
            bool a=mask&1,b=mask&2,c=mask&4;
            hakua_apply_native_qsa_indexer_generate_defaults(a,b,c,mask&8,mask&16,mask&32);
            int expected=(mask&7) | (enabled?(~(mask>>3)&7):0);
            if ((int(a)+2*int(b)+4*int(c))!=expected) {
                std::fprintf(stderr,"setting=%s mask=%d expected=%d\n",setting,mask,expected);
                return 4;
            }
        }
    }
    std::puts("QSA ABI and defaults passed 320 cases");
}
