#include <cstdio>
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
