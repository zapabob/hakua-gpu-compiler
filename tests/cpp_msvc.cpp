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
