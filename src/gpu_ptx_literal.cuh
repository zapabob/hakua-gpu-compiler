#pragma once
#include <stdint.h>

namespace gpucc_ptx {
// A binary64 rounding boundary has at most 54 bits times 5^1075,
// fewer than 800 significant decimal digits. Beyond that only sticky
// information matters. 104 limbs also cover 800 hexadecimal digits.
struct LiteralInteger {
    unsigned limb[104];
    int count;

    __device__ void init(unsigned x) { count=1; limb[0]=x; }
    __device__ void append(unsigned base,unsigned digit) {
        uint64_t carry=digit;
        for (int i=0;i<count;++i) {
            carry+=uint64_t(limb[i])*base;
            limb[i]=unsigned(carry);
            carry>>=32;
        }
        if (carry) limb[count++]=unsigned(carry);
    }
    __device__ int length() const { return count*32-__clz(limb[count-1]); }
    __device__ bool below(const LiteralInteger& other) const {
        if (count!=other.count) return count<other.count;
        for (int i=count-1;i>=0;--i)
            if (limb[i]!=other.limb[i]) return limb[i]<other.limb[i];
        return false;
    }
    __device__ void subtract(const LiteralInteger& other) {
        uint64_t borrow=0;
        for (int i=0;i<count;++i) {
            uint64_t diff=uint64_t(limb[i])-borrow-(i<other.count?other.limb[i]:0);
            limb[i]=unsigned(diff);
            borrow=diff>>63;
        }
        while (count>1 && !limb[count-1]) --count;
    }
};

// Round a positive token directly to the destination format. Unary minus
// is emitted separately, including when the magnitude rounds to zero.
__device__ __noinline__ bool literal_bits(const char* p,unsigned n,bool single,uint64_t& result) {
    if (single && n && (p[n-1]=='f' || p[n-1]=='F')) --n;
    bool hex=n>=2 && p[0]=='0' && (p[1]=='x' || p[1]=='X');
    unsigned i=hex?2:0;
    LiteralInteger a,b;
    a.init(0);
    b.init(1);
    bool point=false,any=false,sticky=false;
    int digits=0;
    int64_t power=0;
    for (;i<n;++i) {
        char c=p[i];
        if (c=='.' && !point) { point=true; continue; }
        if (hex?(c=='p'||c=='P'):(c=='e'||c=='E')) break;
        int d=c>='0' && c<='9'?c-'0':hex && c>='a' && c<='f'?c-'a'+10:
              hex && c>='A' && c<='F'?c-'A'+10:-1;
        if (d<0) return false;
        any=true;
        if (point) --power;
        if (!digits && !d) continue;
        if (digits<800) { a.append(hex?16:10,d); ++digits; }
        else { ++power; sticky|=d!=0; }
    }
    if (!any || (hex && i==n)) return false;
    if (hex) power*=4;
    if (i<n) {
        ++i;
        bool negative=i<n && p[i]=='-';
        if (i<n && (negative || p[i]=='+')) ++i;
        if (i==n) return false;
        int64_t exponent=0;
        for (;i<n;++i) {
            if (p[i]<'0' || p[i]>'9') return false;
            if (exponent<(1LL<<35)) exponent=10*exponent+(p[i]-'0');
        }
        power+=negative?-exponent:exponent;
    }
    const int fraction=single?23:52, bias=single?127:1023;
    const uint64_t infinity=uint64_t(2*bias+1)<<fraction;
    result=0;
    if (!digits) return true;
    if (!hex) {
        if (power+digits < -323) return true;
        if (power+digits > 309) { result=infinity; return true; }
        for (int k=0;k<power;++k) a.append(5,0);
        for (int k=0;k<-power;++k) b.append(5,0);
    }
    // Align the top bits, then extract the significand by long division.
    int delta=a.length()-b.length();
    for (int k=0;k<delta;++k) b.append(2,0);
    for (int k=0;k<-delta;++k) a.append(2,0);
    power+=delta;
    if (a.below(b)) { a.append(2,0); --power; }
    if (power>bias) { result=infinity; return true; }
    if (power < -bias-fraction) return true;
    int normal=power<1-bias?1-bias:int(power);
    int keep=fraction+1+int(power)-normal;
    uint64_t q=0;
    for (int k=0;k<keep;++k) {
        q<<=1;
        if (!a.below(b)) { a.subtract(b); ++q; }
        a.append(2,0);
    }
    if (!a.below(b) && (sticky || (q&1) || b.below(a))) ++q;
    // Adding the implicit bit also carries a rounded subnormal into normal range.
    result=(uint64_t(normal+bias-1)<<fraction)+q;
    return true;
}
} // namespace gpucc_ptx
