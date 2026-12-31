#include <cstdint>
using Word = int32_t;
namespace strata {
using Word = std::uint32_t;
typedef const Word* Words;
}
namespace strata::quant {
extern "C++" int row_sum(const int8_t (*)[5], uint16_t (*)[16], int);
extern "C++" int row_sum(const int8_t (*a)[5],uint16_t (*b)[16],int i) {
    b[i][15]=static_cast<uint16_t>(a[i][4]+300);
    return a[i][0]+b[i][15];
}
extern "C++" int widen(std::int8_t a, uint8_t b, int16_t c, std::uint16_t d) {
    return a+b+c+d;
}
extern "C++" int8_t narrow8(int n) { return static_cast<int8_t>(n); }
extern "C++" uint16_t narrow16(int n) { return static_cast<uint16_t>(n); }
extern "C++" int read_pair(const int8_t* a,const uint16_t* b,int i) {
    return a[i]+b[i];
}
static int promoted(int) { return 17; }
static int promoted(unsigned) { return 99; }
extern "C++" int narrow_constants() {
    constexpr int8_t a=static_cast<int8_t>(255);
    constexpr uint16_t b=static_cast<uint16_t>(-1);
    return a + b + promoted(b) + sizeof(a) + sizeof(b);
}
typedef std::int32_t Offset;
using Offset = int32_t;
extern "C++" Word indexed(Words data, Offset index) noexcept {
    std::uint32_t value = data[index];
    return value + 1u;
}
}
extern "C++" Word signed_offset(strata::quant::Offset n) { return n - 1; }
namespace strata {
extern "C++" void enable(bool& flag, bool value);
extern "C" int host_offset(int x);
static int local_offset(int x) { return host_offset(x)+1; }
extern "C++" int imported(bool& flag, int x) {
    enable(flag,true);
    return local_offset(x);
}
extern "C++" int steps(int n, unsigned count) { return n+count; }
extern "C++" float ratio(float f,double d) { return f/static_cast<float>(d); }
extern "C++" bool check(const int* p) { return p!=nullptr; }
extern "C++" void bump(int& n) { ++n; }
extern "C++" double read(const double& v) { return v; }
extern "C++" unsigned empty() { return 42u; }
extern "C++" int steps(const int* a,const int* b) { return *a+*b; }
}

namespace strata::artifact {
extern "C++" int ordinal(int n) { return n*2; }
}
namespace strata { namespace artifact {
extern "C++" int next(int n) { return ordinal(n)+1; }
} }
extern "C++" int bridge(int n) { return strata::artifact::next(n); }
