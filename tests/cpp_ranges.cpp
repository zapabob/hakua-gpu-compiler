#include "cpp_ranges.hpp"
#include <algorithm>
#include <iterator>
#include <numeric>

extern "C" int ranges(int n) {
    int bound=std::min(8,std::max(1,n));
    if (bound!=std::clamp(n,1,8)) return -5;
    if (std::clamp(static_cast<double>(n),1.0,8.0)!=static_cast<double>(bound)) return -6;
    int a[4]={1,2,3,n};
    int b[4]={};
    int* end=std::partial_sum(a,a+4,b);
    if (end!=b+4 || b[3]!=6+n) return -1;
    if (std::is_sorted(b,end)!=(n>=0)) return -2;
    std::adjacent_difference(b,end,b);
    if (!std::equal(a,a+4,b)) return -3;
    std::reverse_copy(a,a+4,b);
    std::replace(b,end,2,8);
    int* p=b;
    std::advance(p,2);
    if (*p!=8 || *std::prev(end)!=1 || *std::next(b)!=3) return -4;
    double v[2]={2.0,3.0};
    return ranges_test::dot(a,a+4)+static_cast<int>(ranges_test::dot(v,v+2))
        +static_cast<int>(std::distance(b,end));
}

#include <bit>
extern "C" unsigned bits(unsigned x, int s) {
    constexpr unsigned mask=std::rotl(1u,31) ^ ~0u;
    unsigned v=std::rotl(x,s) ^ std::rotr(x,s);
    v=v+std::bit_floor(x)+std::bit_ceil(x & mask);
    return v ^ (static_cast<unsigned>(std::popcount(x))<<24)
        ^ (static_cast<unsigned>(std::countl_zero(x))<<18)
        ^ (static_cast<unsigned>(std::countl_one(x))<<12)
        ^ (static_cast<unsigned>(std::countr_zero(x))<<6)
        ^ static_cast<unsigned>(std::countr_one(x))
        ^ (std::has_single_bit(x)?0x1234u:0u);
}
