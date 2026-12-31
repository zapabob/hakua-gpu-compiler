include("${CMAKE_CURRENT_LIST_DIR}/cpp_test_common.cmake")

run(0 "${compiler}" -c "${src}/cpp_subset.cpp" -o subset.obj)
run(0 dumpbin /symbols subset.obj)
foreach(symbol IN ITEMS gcpp_N4calcF4pick_i gcpp_N4calcF4pick_j gcpp_N4calcF5twice_Tii
                        gcpp_N4calcF5twice_Tjj gcpp_N4calcM7CounterF3add_i exercise_unsigned)
  if(NOT log MATCHES "External +[|] ${symbol}")
    message(FATAL_ERROR "Missing ${symbol} in ${log}")
  endif()
endforeach()
run(0 cl /nologo /W4 /WX /O2 /std:c++17 /c /Dchoose=reference_choose /Dexercise=reference
    /Dexercise_unsigned=reference_unsigned /Foreference.obj "${src}/cpp_subset.cpp")
run(0 cl /nologo /W4 /WX /O2 /std:c++17 "${src}/cpp_host.cpp" reference.obj subset.obj)
run(0 ./cpp_host.exe)
message(STATUS "${log}")

run(0 "${compiler}" -c "${src}/cpp_flow.cpp" -o flow.obj)
run(0 dumpbin /symbols flow.obj)
foreach(symbol IN ITEMS gcpp_N4mathF6adjust_f gcpp_N4mathF6adjust_d
                        gcpp_N4mathF7product_Tfff gcpp_N4mathF7product_Tddd)
  if(NOT log MATCHES "External +[|] ${symbol}")
    message(FATAL_ERROR "Missing ${symbol} in ${log}")
  endif()
endforeach()
run(0 cl /nologo /W4 /WX /std:c++17 /O2 /fp:strict /c /Dsum_float=ref_float
    /Dsum_double=ref_double /Dclassify=ref_classify /Foref_flow.obj "${src}/cpp_flow.cpp")
run(0 cl /nologo /W4 /WX /std:c++17 /O2 "${src}/cpp_flow_host.cpp" ref_flow.obj flow.obj)
run(0 ./cpp_flow_host.exe)
message(STATUS "${log}")

run(0 "${compiler}" -c "${src}/cpp_memory.cpp" -o memory.obj)
run(0 dumpbin /symbols memory.obj)
foreach(symbol IN ITEMS gcpp_N6sampleF4kind_Qi gcpp_N6sampleF4kind_Pi gcpp_N6sampleF6matrix_QA3_ii)
  if(NOT log MATCHES "External +[|] ${symbol}")
    message(FATAL_ERROR "Missing ${symbol} in ${log}")
  endif()
endforeach()
# This oracle deliberately narrows numeric values and compares signed and
# unsigned operands. Keep all unrelated warnings fatal.
run(0 cl /nologo /W4 /WX /wd4244 /wd4018 /std:c++17 /O2 /fp:strict /c
    /Dstorage=ref_storage /Dbuffers=ref_buffers /Dlocal_arrays=ref_arrays
    /Dconversions=ref_conversions /Dmembers=ref_members /Dadvance=ref_advance
    /Foref_memory.obj "${src}/cpp_memory.cpp")
run(0 cl /nologo /W4 /WX /std:c++17 /O2 "${src}/cpp_memory_host.cpp" ref_memory.obj memory.obj)
run(0 ./cpp_memory_host.exe)
message(STATUS "${log}")

file(WRITE cpp_main.cc "namespace n { constexpr int x = 21; } int main(){switch(n::x){case 21: return n::x * 2; default: return 1;}}")
run(0 "${compiler}" cpp_main.cc -o cpp_main.exe)
run(42 ./cpp_main.exe)

function(reject source reason)
  file(WRITE invalid.cxx "${source}")
  file(WRITE invalid_cpp.obj "preserve")
  run(1 "${compiler}" -c invalid.cxx -o invalid_cpp.obj)
  file(READ invalid_cpp.obj contents)
  if(NOT contents STREQUAL "preserve" OR NOT log MATCHES "${reason}")
    message(FATAL_ERROR "Invalid rejection for ${source} (${log})")
  endif()
endfunction()
# fn0, fn37 and fn46 share the low six bits of their lexer hashes.
# Force the second overload and a colliding name into later bitmap words.
set(collisions "namespace table { int fn0(int x){return x+1;} int fn37(int x){return x+2;}\n")
foreach(i RANGE 1 64)
  string(APPEND collisions "int filler${i}(int x){return x+${i};}\n")
endforeach()
string(APPEND collisions "int fn0(double x){return 30;} int fn46(int x){return x+3;} }\n")
file(WRITE candidates.cpp "${collisions} int main(){return table::fn0(1)+table::fn37(2)+table::fn46(3)+table::fn0(1.0);}")
run(0 "${compiler}" -c candidates.cpp -o candidates.obj)
run(0 link /nologo /subsystem:console /defaultlib:libcmt candidates.obj)
run(42 ./candidates.exe)
reject("${collisions} namespace table {int fn0(int x){return x;}}" "duplicate overload")

# More expression nodes in total than one parser arena can hold.
set(independent "")
set(driver "int main(){\n")
set(declarations "")
foreach(i RANGE 0 95)
  string(APPEND independent "extern \"C\" int fi${i}(int x){int y=x+${i};")
  string(APPEND declarations "extern \"C\" int fi${i}(int);\n")
  set(expected 7)
  math(EXPR expected "${expected}+${i}")
  foreach(j RANGE 0 11)
    string(APPEND independent "y=(y*3+${j})%10007;")
    math(EXPR expected "(${expected}*3+${j})%10007")
  endforeach()
  string(APPEND independent "return y;}\n")
  string(APPEND driver "if(fi${i}(7)!=${expected})return 1;\n")
endforeach()
file(WRITE independent.cpp "${independent}")
file(WRITE independent_driver.cpp "${declarations}${driver}return 0;}\n")
run(0 "${CMAKE_COMMAND}" -E env GPUCC_TRACE=1 "${compiler}" -c independent.cpp -o independent.obj)
if(NOT log MATCHES "parser blocks=96 TUs=1")
  message(FATAL_ERROR "independent functions did not run in parallel")
endif()
run(0 cl /nologo /O2 independent_driver.cpp independent.obj)
run(0 ./independent_driver.exe)
# A dependent call requires ordered lookup. Repeated names must still fail.
file(WRITE dependent.cpp "${independent} int main(){return fi0(7)==0;}")
run(0 "${CMAKE_COMMAND}" -E env GPUCC_TRACE=1 "${compiler}" -c dependent.cpp -o dependent.obj)
if(NOT log MATCHES "parser blocks=1 TUs=1")
  message(FATAL_ERROR "dependent call did not use ordered lookup")
endif()
# The same names in another TU cannot invalidate the independent input.
run(0 "${CMAKE_COMMAND}" -E env GPUCC_TRACE=1 "${compiler}" -c independent.cpp dependent.cpp --outdir mixed_split)
if(NOT log MATCHES "parser blocks=97 TUs=2")
  message(FATAL_ERROR "dependent input serialised the entire batch: ${log}")
endif()
run(0 cl /nologo /O2 independent_driver.cpp mixed_split/independent.obj /Femixed_split/driver.exe)
run(0 ./mixed_split/driver.exe)
run(0 link /nologo /subsystem:console /defaultlib:libcmt mixed_split/dependent.obj /out:mixed_split/dependent.exe)
run(0 ./mixed_split/dependent.exe)
# Only the first template in each TU is independent. Equal template names
# must not allow a speculative body from a neighbouring TU to be reused.
set(simple "template<class T> T twice(T x){return x+x;}")
set(dependent_template "template<typename T> T call(T x){return twice<T>(x);}")
file(WRITE parallel_add.cpp "${simple} ${dependent_template} int main(){return call<int>(21);}")
file(WRITE parallel_sub.cpp "template<class T> T twice(T x){return x-x;} ${dependent_template} int main(){return call<int>(21);}")
run(0 "${CMAKE_COMMAND}" -E env GPUCC_TRACE=1 "${compiler}" -c parallel_add.cpp parallel_sub.cpp --outdir mixed_split)
if(NOT log MATCHES "template workers=16 reused=8")
  message(FATAL_ERROR "unexpected template reuse: ${log}")
endif()
foreach(op IN ITEMS add sub)
  run(0 link /nologo /subsystem:console /defaultlib:libcmt mixed_split/parallel_${op}.obj /out:mixed_split/parallel_${op}.exe)
endforeach()
run(42 ./mixed_split/parallel_add.exe)
run(0 ./mixed_split/parallel_sub.exe)
reject("${simple} ${simple}" "duplicate overload")
reject("${independent} extern \"C\" int fi0(int x){return x;}" "duplicate C linkage name")
reject("int f(int x){return x;} int f(int y){return y;}" "duplicate overload")
reject("int f(int); float f(int);" "conflicting function declaration")
reject("int f(int) noexcept; int f(int x){return x;}" "conflicting function declaration")
reject("int f(int); int f(int x){return x;} int f(int y){return y;}" "duplicate overload")
reject("int f(int); int f(int x){throw x;}" "forward declaration cannot propagate")
file(WRITE forward_api.hpp [=[
#pragma once
namespace dispatch::cpu {
int pick(int, int) noexcept;
int pick(int x, int y) noexcept;
int pick(const int*, int);
}
]=])
file(WRITE forward_impl.cpp [=[
#include "forward_api.hpp"
namespace dispatch::cpu {
int pick(const int* p, int n) { return pick(*p,n); }
int pick(int x,int y) noexcept { return x+y; }
int pick(int,int) noexcept;
}
]=])
file(WRITE forward_use.cpp [=[
#include "forward_api.hpp"
int odd(int);
int even(int x) { if (x==0) return 1; return odd(x-1); }
int odd(int x) { if (x==0) return 0; return even(x-1); }
int main() {
    int x=39;
    return dispatch::cpu::pick(&x,3)==42 && even(6) && odd(5) ? 0 : 1;
}
]=])
run(0 "${compiler}" --cxx-backend=gpu -c forward_impl.cpp forward_use.cpp --outdir forward_batch)
run(0 link /nologo /out:forward_test.exe forward_batch/forward_impl.obj forward_batch/forward_use.obj
    libcmt.lib libvcruntime.lib libucrt.lib kernel32.lib)
run(0 ./forward_test.exe)
reject("int main(int x){return x;}" "expected int main")
reject("int main(int, const char**){return 1;}" "expected int main")
file(WRITE argv_gpu.cpp [=[
namespace app {
int launch(int,char**);
int adjust(int);
int adjust(int n) { return n+1; }
}
int main(int argc,char* argv[]) { return app::launch(app::adjust(argc),argv); }
]=])
file(WRITE argv_host.cpp [=[
#include <cstring>
namespace app {
int adjust(int);
int launch(int n,char** argv) {
    return n==4 && adjust(n)==5 && !std::strcmp(argv[1],"red") &&
           !std::strcmp(argv[2],"green") && !argv[3] ? 0 : 1;
}
}
]=])
run(0 "${compiler}" --msvc-free-functions -c argv_gpu.cpp -o argv_gpu.obj)
run(0 cl /nologo /std:c++17 /W4 /WX /O2 argv_host.cpp argv_gpu.obj)
run(0 ./argv_host.exe red green)
reject("int f(int& x){return x;} int main(){return f(2);}" "reference binding")
reject("int f(const int& x){x=3;return x;}" "writable scalar")
reject("int f(int x){constexpr int y=x;return y;}" "not a constant expression")
reject("constexpr int bad=1/0; int main(){return bad;}" "constexpr division")
reject("constexpr int bad=2147483647+1; int main(){return bad;}" "constexpr overflow")
file(WRITE explicit.cc "template<class T> T id(T x){return x;} int main(){return id<unsigned>(42);}")
run(0 "${compiler}" explicit.cc -o explicit.exe)
run(42 ./explicit.exe)
reject("template<class T> T id(T& x){return x;} int main(){int i=1;return id<unsigned>(i);}" "reference binding")
reject("class X { int x; };" "public aggregates")
reject("namespace n { int f(){return 0;}" "unterminated namespace")
reject("int main(){return unknown();}" "no viable overload")
reject("int main(){return 1 ? 2;}" "in conditional")
reject("int f(int x){constexpr int x=3;return x;}" "duplicate local")
string(REPEAT "(" 20 opens)
string(REPEAT ")" 20 closes)
reject("int main(){return ${opens}1${closes};}" "nesting limit")
reject("float f(float x){return x%1.0f;}" "floating remainder")
reject("double f(){return 1.0L;}" "long double")
reject("constexpr double x=1.0/0.0; int main(){return 0;}" "constexpr division")
reject("int f(){break;return 1;}" "invalid jump")
reject("int f(){switch(1){case 1: continue;} return 1;}" "invalid jump")
reject("int f(){for(int i=0;i<3;++i){} return i;}" "unknown name")
reject("int f(int i){if(i)return 1;}" "missing return")
reject("int f(int i){switch(i){case 1: break;case 1:break;}return 2;}" "duplicate case")
reject("int f(float x){switch(x){}return 0;}" "switch requires integer")
reject("int f(){do {} return 0;}" "expected while")
reject("int f(){for(const int i=0;i<1;i++){}return 0;}" "writable scalar")
string(REPEAT "if (1) {" 19 blocks)
string(REPEAT "}" 19 ends)
reject("int main(){${blocks}return 1;${ends}return 0;}" "statement nesting limit")
file(WRITE flow_scope.cpp [=[
constexpr double twice(double x) { return x + x; }
constexpr double scale = twice(0.125);
int main() {
    int x = 40;
    { int x = 1; x += 10; }
    for (;;) {
        x += 2;
        break;
    }
    double d = 1.0;
    while (d > 0.0) d -= scale;
    if (d != 0.0) return 1;
    return x;
}
 ]=])
run(0 "${compiler}" flow_scope.cpp -o flow_scope.exe)
run(42 ./flow_scope.exe)

reject("void f(const int* p){*p=1;}" "writable scalar")
reject("void f(int* const p){++p;}" "writable scalar")
reject("void f(const int* p){int* q=p;}" "invalid implicit conversion")
reject("void f(int** p){const int** q=p;}" "invalid implicit conversion")
reject("void f(int* p){double* q=p;}" "invalid implicit conversion")
reject("void f(){int* p=1;}" "invalid implicit conversion")
reject("int f(int* p){return p[1.0];}" "array index must be integral")
reject("void f(int* p){p+=0.5;}" "invalid pointer update")
reject("void f(){int* p=&42;}" "address requires an lvalue")
reject("int f(int i){return *i;}" "expected typed pointer")
reject("void f(void* p){++p;}" "invalid scalar update")
reject("void f(){int a[0];}" "bound out of range")
reject("void f(int n){int a[n];}" "not a constant expression")
reject("void f(){int a[2]={1,2,3};}" "too many array elements")
reject("void f(){int a[];}" "cannot infer array bound")
reject("void f(){int a[2]; a++;}" "writable scalar")
reject("void f(int a[][2]){} void g(){int b[2][3]; f(b);}" "no viable overload")
reject("void f(float x){} void f(int x){} void g(){f(1.25);}" "ambiguous overload")
reject("void f(float x,int y){} void f(int x,float y){} void g(){f(1,1);}" "ambiguous overload")
reject("constexpr int x=1e30; int main(){return x;}" "conversion out of range")

run(0 "${compiler}" -c "${src}/cpp_library.cpp" -o library.obj)
run(0 cl /nologo /MTd /W4 /WX /std:c++17 /O2 /c
    /Dapply_callback=ref_callback /Dapply_binary=ref_binary /Dranges=ref_ranges
    /Dallocation=ref_allocation /Dcontainers=ref_containers /Dfixed_array=ref_array
    /Dstrings=ref_strings /Foref_lib.obj "${src}/cpp_library.cpp")
run(0 cl /nologo /MTd /W4 /WX /std:c++17 /O2 "${src}/cpp_library_host.cpp" ref_lib.obj library.obj)
run(0 ./cpp_library_host.exe)
message(STATUS "${log}")

file(WRITE library_main.cpp [=[
#include <vector>
#include <algorithm>
#include <string>
int inc(int x) { return x + 1; }
int main() {
    int (*f)(int) = inc;
    std::vector<int> v = {41, 20};
    std::sort(v.begin(), v.end());
    std::string s = "x";
    int* p = new int(f(v.back()));
    int result = *p;
    delete p;
    if (s.size() != 1) return 1;
    return result;
}
]=])
run(0 "${compiler}" library_main.cpp -o library_main.exe)
run(42 ./library_main.exe)
run(0 "${compiler}" "${src}/cpp_heap.cpp" -o cpp_heap.exe)
run(42 ./cpp_heap.exe)

reject("double g(double x){return x;} void f(){int (*fn)(int)=g;}" "invalid implicit conversion")
reject("void f(int (*fn)(int)){fn(1,2);}" "wrong callback argument count")
reject("void f(){delete 1;}" "delete requires an object pointer")
reject("void f(){int* p=new int[1.5];}" "expected integer allocation count")
reject("void f(){const std::vector<int> v={1}; v.push_back(2);}" "cannot mutate const container")
reject("void f(int* a,double* b){std::sort(a,b);}" "expected matching scalar iterators")
reject("void f(){std::array<int,0> a{};}" "invalid std::array extent")
reject("void f(){std::vector<int> v; v.unknown();}" "unsupported container member")

run(0 "${compiler}" -c "${src}/cpp_lifetime.cpp" -o life.obj)
run(0 cl /nologo /MTd /EHsc /W4 /WX /std:c++17 /O2 /c
    /Dunwind=ref_unwind /Dlifetime=ref_lifetime /Dconstructing=ref_constructing /Dsearches=ref_searches
    /Foref_life.obj "${src}/cpp_lifetime.cpp")
run(0 cl /nologo /MTd /W4 /WX /std:c++17 /O2 "${src}/cpp_lifetime_host.cpp" ref_life.obj life.obj)
run(0 ./cpp_lifetime_host.exe)
message(STATUS "${log}")

reject("struct A{int x; A(int n):x(n),x(1){}};" "duplicate initializer")
reject("struct A{int x; ~A(int n){}};" "destructor takes no arguments")
reject("struct A{int x; A(int n):x(n){}}; void f(){A a;}" "no viable overload")
reject("struct A{int x; ~A(){}}; void f(){A a[2][2];}" "nontrivial multidimensional array")
reject("void f(){throw;}" "rethrow outside catch")
reject("void f(){try{} catch(...){} catch(int){}}" "catch-all must be last")
reject("void f(){try{} catch(int){} catch(int){}}" "duplicate catch type")
reject("void f(){try{} }" "expected catch")
reject("int f(){throw 4;} int g(){return 2+f();}" "throwing call requires")
reject("void f(){const std::pair<int,int> p{1,2};p.second=3;}" "writable scalar")
reject("void f(){std::vector<int> v;std::sort(v.cbegin(),v.cend());}" "mutable range")

run(0 "${compiler}" -c "${src}/cpp_objects.cpp" -o objects.obj)
run(0 cl /nologo /MTd /EHsc /W4 /WX /std:c++17 /O2 /c
    /Dheap_trace=ref_heap_trace /Dchecked_access=ref_checked_access /Dalgorithms=ref_algorithms /Dfailed_new=ref_failed_new /Dpartial=ref_partial
    /Darrays=ref_arrays /Dexceptions=ref_exceptions /Foref_objects.obj "${src}/cpp_objects.cpp")
run(0 cl /nologo /MTd /W4 /WX /std:c++17 /O2 "${src}/cpp_objects_host.cpp" ref_objects.obj objects.obj)
run(0 ./cpp_objects_host.exe)
message(STATUS "${log}")

reject("struct A{int x; A(int n):x(n){}}; void f(){A a[2]={{1}};}" "no viable overload")
reject("struct A{int x; A(int n):x(n){}}; void f(){A a[1]={{1},{2}};}" "too many array elements")
reject("struct A{int x; A(){}}; void f(){const std::array<A,2> a{};a[0].x=1;}" "writable scalar")
reject("struct A{int x;}; void f(){try{}catch(const A& e){e.x=7;}}" "writable scalar")
reject("void f(){try{}catch(const std::runtime_error&){}catch(std::runtime_error){}}" "duplicate catch type")
reject("void f(){throw std::runtime_error(5);}" "invalid implicit conversion")
reject("void f(){std::vector<int> v;std::unique(v.cbegin(),v.cend());}" "mutable range")
reject("int pred(int x){return x;} void f(int* p){std::all_of(p,p,pred);}" "invalid implicit conversion")
reject("void f(){const std::vector<int> v={1};v.erase(v.begin());}" "cannot mutate const")

run(0 "${compiler}" --cxx-backend=gpu -c "${src}/cpp_classes.cpp" -o classes.obj)
run(0 cl /nologo /MTd /EHsc /W4 /WX /std:c++17 /O2 /c
    /Dinheritance=ref_inheritance /Dtransfer=ref_transfer /Dobjects=ref_objects
    /Drollback=ref_rollback /Dexceptional=ref_exceptional /Dvectors=ref_vectors
    /Foref_classes.obj "${src}/cpp_classes.cpp")
run(0 cl /nologo /MTd /W4 /WX /std:c++17 /O2 "${src}/cpp_classes_host.cpp" ref_classes.obj classes.obj)
run(0 ./cpp_classes_host.exe)
message(STATUS "${log}")

reject("struct A{int x;}; struct B:public A, public A{int y;};" "duplicate direct base")
reject("struct A{int x;}; struct B:public A{int y;}; void f(const B* p){A* a=p;}" "invalid implicit conversion")
reject("struct X{int v; X(int x):v(x){} X(X&& x):v(x.v){}}; void f(){X a(1); X b=a;}" "no viable overload")
reject("struct X{int v; X(int x):v(x){}}; void f(){const std::vector<X> v; v.emplace_back(1);}" "cannot mutate const")
reject("struct X{int v; X(int x):v(x){}}; void f(){std::vector<X> v; v.push_back(1);}" "matching vector element")
reject("struct X{int v;}; void f(){std::vector<X> v; v.insert(v.begin(),2);}" "unsupported container member")

# Two waves exercise independent parser state, helper rotation and output ordering.
run(0 "${compiler}" --cxx-backend=gpu -c --batch-size 3 --outdir cpp_batch
    "${src}/cpp_diamond.cpp" "${src}/cpp_ranges.cpp" "${src}/cpp_dispatch.cpp" "${src}/cpp_templates.cpp"
    "${src}/cpp_scalar_pairs.cpp")
foreach(case IN ITEMS diamond ranges dispatch templates scalar_pairs)
  if(case STREQUAL "diamond")
    set(rename /Dgenerated=ref_generated /Ddiamond=ref_diamond /Dsecondary=ref_secondary)
  elseif(case STREQUAL "dispatch")
    set(rename /Ddispatch=ref_dispatch)
  elseif(case STREQUAL "templates")
    set(rename /Dtemplates=ref_templates)
  elseif(case STREQUAL "scalar_pairs")
    set(rename /Dscalar_pairs=ref_scalar_pairs)
  else()
    set(rename /Dbits=ref_bits /Dranges=ref_ranges)
  endif()
  run(0 "${CMAKE_COMMAND}" -E env GPUCC_TRACE=1 "${compiler}" --cxx-backend=gpu -c "${src}/cpp_${case}.cpp" -o ${case}.obj)
  if(case STREQUAL "scalar_pairs" AND NOT log MATCHES "template workers=32 reused=32")
    message(FATAL_ERROR "expected both scalar matrices to run in parallel: ${log}")
  endif()
  run(0 cl /nologo /MTd /EHsc /W4 /WX /std:c++20 /O2 /c ${rename} /Foref_${case}.obj "${src}/cpp_${case}.cpp")
  run(0 cl /nologo /MTd /W4 /WX /std:c++17 /O2 "${src}/cpp_${case}_host.cpp" ref_${case}.obj ${case}.obj)
  run(0 ./cpp_${case}_host.exe)
  run(0 cl /nologo /MTd /W4 /WX /std:c++17 /O2 "${src}/cpp_${case}_host.cpp"
      ref_${case}.obj "cpp_batch/cpp_${case}.obj" /Fe:batch_${case}.exe)
  run(0 ./batch_${case}.exe)
  message(STATUS "${log}")
endforeach()

reject("struct A{int x;}; struct B{int x;}; struct C:A,B{}; int f(C& c){return c.x;}" "ambiguous inherited member")
reject("struct A{int x;}; struct B:A{}; struct C:A{}; struct D:B,C{}; void f(D* p){A* a=p;}" "invalid implicit conversion")
reject("struct A{int x;}; struct B:virtual A{}; void f(const B& p){p.x=1;}" "writable scalar")
reject("struct A{int x;}; struct B:virtual A{}; struct C:B{C():A(),A(){}};" "duplicate base initializer")
reject("#include <iterator>\nvoid f(int* p){std::advance(p+1,2);}" "no viable overload")

reject("int f(){constexpr unsigned x=1u<<32; return x;}" "invalid constexpr shift count")
reject("int f(float a){return a & 3;}" "integral bitwise operands")

reject("struct A{virtual int f() const=0;}; void g(){A a;}" "abstract class construction")
reject("struct A{virtual int f() const=0;}; struct B:A{int f() override{return 1;}};" "no matching virtual")
reject("struct A final {}; struct B:A{};" "cannot derive from final")
reject("struct A{virtual int f(){return 1;}}; struct B:virtual A{int f(){return 2;}}; struct C:virtual A{int f(){return 3;}}; struct D:B,C{};" "no unique final overrider")
reject("template<class T,int T> T f(T x){return x;}" "duplicate template parameter")
reject("template<class T,bool B> T f(T x){return x;} int main(){return f<int,2>(1);}" "template argument kind mismatch")
reject("template<class T,int N> T f(T x){return x;} int main(){return f<int,2097152>(1);}" "mixed template argument out of range")
reject("template<class T,class T> T f(T x){return x;}" "duplicate template parameter")
reject("template<class T> struct X{T t;}; void f(){X<int,double> x;}" "class template arity mismatch")

reject("struct A{int x;};struct B:A{};void f(A* p){B* b=dynamic_cast<B*>(p);}" "requires polymorphic source")
reject("struct A{virtual int f(){return 1;}};struct B:A{};void f(const A* p){B* b=dynamic_cast<B*>(p);}" "removes const")

run(0 "${compiler}" --cxx-backend=gpu -c "${src}/cpp_msvc.cpp" -o msvc_exports.obj)
run(0 cl /nologo /W4 /WX /std:c++20 /O2 "${src}/cpp_msvc_host.cpp" msvc_exports.obj)
run(0 ./cpp_msvc_host.exe)
message(STATUS "${log}")
reject("namespace n { using Index=int; } namespace n { typedef unsigned Index; }" "conflicting type alias")
reject("using T=const int;" "top-level const alias unsupported")
reject("constexpr unsigned char x=256.0;" "constexpr conversion out of range")
reject("constexpr short x=-32769.0;" "constexpr conversion out of range")
reject("int bad(const signed char (*p)[0]);" "array bound out of range")
reject("namespace n {using T=int;} using X=T;" "expected alias type")
reject("struct X{int x;}; extern \"C++\" int f(X& x){return x.x;}" "primitive signature")
reject("#include <memory>\nvoid f(){std::unique_ptr<int> a;std::unique_ptr<int> b=a;}" "no viable overload")
