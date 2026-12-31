#include <cstdio>
#include <cstdint>
namespace strata::quant {
int row_sum(const std::int8_t (*)[5],std::uint16_t (*)[16],int);
int widen(std::int8_t,std::uint8_t,std::int16_t,std::uint16_t);
std::int8_t narrow8(int);
std::uint16_t narrow16(int);
int read_pair(const std::int8_t*,const std::uint16_t*,int);
int narrow_constants();
std::uint32_t indexed(const std::uint32_t*, std::int32_t) noexcept;
}
std::int32_t signed_offset(std::int32_t);
namespace strata {
void enable(bool& flag,bool value) { flag=value; }
int imported(bool&,int);
int steps(int,unsigned);
float ratio(float,double);
bool check(const int*);
void bump(int&);
double read(const double&);
unsigned empty();
int steps(const int*,const int*);
}
namespace strata::artifact { int next(int); }
int bridge(int);
extern "C" int host_offset(int x) { return x+2; }
int main() {
    using namespace strata::quant;
    const std::int8_t rows[2][5]={{-3,0,0,0,4},{7,0,0,0,-100}};
    std::uint16_t dst[2][16]={};
    if (row_sum(rows,dst,1)!=207 || dst[1][15]!=200 || dst[0][15]!=0) return 8;
    const std::int8_t a[]={-128,127,-1};
    const std::uint16_t b[]={65535,0,32768};
    for (int i=0;i<3;++i) if (read_pair(a,b,i)!=a[i]+b[i]) return 5;
    for (int i=-32768;i<32768;++i) {
        const auto s8=static_cast<std::int8_t>(i);
        const auto u8=static_cast<std::uint8_t>(i);
        const auto s16=static_cast<std::int16_t>(i);
        const auto u16=static_cast<std::uint16_t>(i);
        if (widen(s8,u8,s16,u16)!=s8+u8+s16+u16 ||
            narrow8(i)!=s8 || narrow16(i)!=u16) return 6;
    }
    if (narrow_constants()!=65554) return 7;
    const std::uint32_t words[]={0x7fffffffu,0xffffffffu};
    if (strata::quant::indexed(words,0)!=0x80000000u ||
        strata::quant::indexed(words,1)!=0u || signed_offset(-40)!=-41) return 4;
    bool flag=false;
    if (strata::imported(flag,39)!=42 || !flag) return 3;
    if (strata::artifact::next(20)!=41 || bridge(21)!=43) return 2;
    int x=1;
    strata::bump(x);
    if (x!=2 || strata::steps(x,40u)!=42 || strata::steps(&x,&x)!=4 ||
        !strata::check(&x) || strata::check(nullptr) || strata::ratio(9,2)!=4.5f ||
        strata::read(2.125)!=2.125 || strata::empty()!=42) return 1;
    std::puts("Win64 C++ decorated exports PASS");
}
