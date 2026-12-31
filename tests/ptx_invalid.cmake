function(reject source reason)
  set(out "${CMAKE_CURRENT_BINARY_DIR}/invalid.ptx")
  file(WRITE "${out}" "preserve")
  if(NOT IS_ABSOLUTE "${source}")
    set(source "${CMAKE_CURRENT_LIST_DIR}/${source}")
  endif()
  execute_process(COMMAND "${compiler}" ${ARGN} "${source}" -o "${out}"
                  RESULT_VARIABLE rc ERROR_VARIABLE error TIMEOUT 60)
  file(READ "${out}" contents)
  if(NOT rc EQUAL 1 OR NOT error MATCHES "${reason}" OR NOT contents STREQUAL "preserve")
    message(FATAL_ERROR "Bad rejection for ${source} (${rc}): ${error}")
  endif()
endfunction()
reject(ptx_bad.cu "requires --fp-strict" --fp-literals=nvcc)
reject(ptx_bad.cu "missing kernel argument")
set(vote_input "${CMAKE_CURRENT_BINARY_DIR}/bad_vote.cu")
file(WRITE "${vote_input}" "__global__ void k(int* p){p[0]=__any_sync(1.0f,1);}")
reject("${vote_input}" "warp mask requires a 32-bit integer")
file(WRITE "${vote_input}" "__global__ void k(int* p){p[0]=__all_sync(1u,1ull);}")
reject("${vote_input}" "warp vote requires a 32-bit integer predicate")
file(WRITE "${vote_input}" "__global__ void k(int* p){p[0]=__activemask(1);}")
reject("${vote_input}" "expected empty activemask arguments")
file(WRITE "${vote_input}" "__global__ void k(int* p){p[0]=__popc(1.5f);}")
reject("${vote_input}" "bit intrinsic requires an integer")
foreach(body IN ITEMS
    "if(threadIdx.x) p[0]=__syncthreads_or(1);"
    "p[0]=threadIdx.x && __syncthreads_and(1);"
    "p[0]=threadIdx.x ? 0 : __syncthreads_count(1);"
    "while(__syncthreads_count(1)) p[0]=1;"
    "if(threadIdx.x) return; p[0]=__syncthreads_and(1);")
  file(WRITE "${vote_input}" "__global__ void k(int* p){${body}}")
  reject("${vote_input}" "block vote requires unconditional kernel execution")
endforeach()
file(WRITE "${vote_input}" "__global__ void k(int* p){p[0]=__syncthreads_count(1.5f);}")
reject("${vote_input}" "block vote requires a 32-bit integer predicate")
reject(ptx_bad_store.cu "const-qualified")
reject(ptx_kernels.cu "unsupported PTX architecture" -arch=sm_999)
reject(ptx_kernels.cu "unsupported PTX architecture" --arch=sm_999)
reject(win64_min.c "PTX requires CUDA input" --ptx)
set(input "${CMAKE_CURRENT_BINARY_DIR}/default_target.cu")
file(WRITE "${input}" "__global__ void add(int* data) { data[threadIdx.x] = __CUDA_ARCH__; }\n")
set(ptx "${CMAKE_CURRENT_BINARY_DIR}/default_target.ptx")
file(WRITE "${ptx}" "preserve")
execute_process(COMMAND "${compiler}" "${input}" RESULT_VARIABLE rc TIMEOUT 60)
file(READ "${ptx}" result)
if(NOT rc EQUAL 0 OR NOT result MATCHES "[.]target sm_86" OR NOT result MATCHES "860;")
  message(FATAL_ERROR "Automatic .cu target failed")
endif()
execute_process(COMMAND "${compiler}" "${input}" -o "${input}" RESULT_VARIABLE rc TIMEOUT 60)
file(READ "${input}" original)
if(NOT rc EQUAL 1 OR NOT original MATCHES "__global__")
  message(FATAL_ERROR "Input overwrite guard failed")
endif()

set(invalid "${CMAKE_CURRENT_BINARY_DIR}/invalid_launch.cu")
set(kernel "__global__ void dyn() { extern __shared__ int data[]; data[0]=1; }")
file(WRITE "${invalid}" "${kernel} void run() { dyn<<<1,1>>>(); }")
reject("${invalid}" "missing dynamic shared" --emit-host)
file(WRITE "${invalid}" "${kernel} void run(int s) { dyn<<<1,1,4,s>>>(); }")
reject("${invalid}" "expected stream handle" --emit-host)
file(WRITE "${invalid}" "__global__ void bad() { extern __shared__ float data[1]; }")
reject("${invalid}" "unsized dynamic shared" --ptx)
file(WRITE "${invalid}" "${kernel} void run() { dyn<<<1,1,0>>>(); }")
reject("${invalid}" "invalid dynamic shared" --emit-host)
file(WRITE "${invalid}" "${kernel} void run(float f) { dyn<<<1,1,f>>>(); }")
reject("${invalid}" "integral launch parameter" --emit-host)

set(header "${CMAKE_CURRENT_BINARY_DIR}/default_target.launch.hpp")
file(WRITE "${header}" "preserve")
execute_process(COMMAND "${compiler}" --emit-host "${input}" RESULT_VARIABLE rc TIMEOUT 60)
file(READ "${header}" generated)
if(NOT rc EQUAL 0 OR NOT generated MATCHES "invoke_add" OR NOT generated MATCHES "cuModuleLoadData")
  message(FATAL_ERROR "Default header for a standalone kernel failed")
endif()

file(WRITE "${invalid}" "${kernel} void run() { dyn<<<dim3(1,0),1,4>>>(); }")
reject("${invalid}" "invalid launch dimension" --emit-host)
file(WRITE "${invalid}" "${kernel} void run() { dyn<<<1,dim3(1,1,1,1),4>>>(); }")
reject("${invalid}" "one to three dim3" --emit-host)
file(WRITE "${invalid}" "${kernel} void run() { dim3 grid(1,2.0f); dyn<<<grid,1,4>>>(); }")
reject("${invalid}" "integer launch expression" --ptx)
file(WRITE "${invalid}" "__global__ void bad() { __shared__ int fixed[12289]; }")
reject("${invalid}" "invalid static shared" --ptx)
file(WRITE "${invalid}" "${kernel} void run(dim3 g) { dyn<<<g.w,1,4>>>(); }")
reject("${invalid}" "expected dim3 component" --emit-host)

file(WRITE "${input}" "__global__ void bad(int* p){p[0]=__shfl_xor_sync(1u,1,1,3);}")
reject("${input}" "invalid shuffle width")

reject(ptx_kernels.cu "conflicts" --device-only --external-math --emit-host)
file(WRITE "${input}" "__global__ void k(const uint8_t* p){uint8_t* q=p+1;q[0]=1;}")
reject("${input}" "incompatible global pointer alias" --device-only)
file(WRITE "${input}" "void h(){constexpr int N=2;} __global__ void k(int* p){p[0]=N;}")
reject("${input}" "unknown variable" --device-only)
file(WRITE "${input}" "namespace other {constexpr int N=2;} __global__ void k(int* p){p[0]=N;}")
reject("${input}" "unknown variable" --device-only)
reject("${input}" "unknown variable" --device-entry=k)
file(WRITE "${input}" "void h(){constexpr int N=2;} __global__ void k(int* p){p[0]=N;}")
reject("${input}" "unknown variable" --device-entry=k)
file(WRITE "${input}" "constexpr int N=1; constexpr int N=2; __global__ void k(int* p){p[0]=N;}")
reject("${input}" "ambiguous constant" --device-entry=k)
file(WRITE "${input}" "__global__ void k(int* p){p[0]=N;} constexpr int N=9;")
reject("${input}" "unknown variable" --device-entry=k)
foreach(pair IN ITEMS "2147483647+1:overflow" "65536*65536:overflow"
                      "2/(5-5):division by zero" "3%0:division by zero"
                      "1<<32:invalid constant shift" "8>>-1:invalid constant shift"
                      "N+1:unknown constant" "Later+1:unknown constant"
                      "1?2:3:unsupported constant initialiser")
  string(REGEX REPLACE ":[^:]+$" "" expr "${pair}")
  string(REGEX REPLACE "^.*:" "" reason "${pair}")
  file(WRITE "${input}" "constexpr int N=${expr}; constexpr int Later=3; __global__ void k(int* p){p[0]=N;}")
  reject("${input}" "${reason}" --device-entry=k)
endforeach()
file(WRITE "${input}" "constexpr int N=4; __global__ void k(int N){int a[N+1];}")
reject("${input}" "nonconstant array size" --device-only)
file(WRITE "${input}" "constexpr int N=128; __global__ void k(){__shared__ int a[N*N];}")
reject("${input}" "invalid static shared" --device-entry=k)
file(WRITE "${input}" "constexpr int N=32; __global__ void k(){int a[N*N+1];}")
reject("${input}" "invalid local array size" --device-only)
file(WRITE "${input}" "__global__ void k(int* p){p[0]=(int8_t)1.0f;}")
reject("${input}" "expected integer for int8_t cast" --device-entry=k)
file(WRITE "${input}" "__global__ void k(uint16_t v){}")
reject("${input}" "unsupported extended parameter type" --device-entry=k)
# Named extraction supports device headers without treating arbitrary
# headers as CUDA translation units.
foreach(ext IN ITEMS cu cuh hip.h)
  set(unit "${CMAKE_CURRENT_BINARY_DIR}/extract.${ext}")
  file(WRITE "${unit}" "#pragma once\n__global__ void k(int* p){p[0]=(int8_t)255;}")
  execute_process(COMMAND "${compiler}" --device-entry=k "${unit}" -o "extract.${ext}.ptx"
                  COMMAND_ERROR_IS_FATAL ANY TIMEOUT 60)
  file(SHA256 "extract.${ext}.ptx" hash)
  if(ext STREQUAL "cu")
    set(expected_hash "${hash}")
  elseif(NOT hash STREQUAL expected_hash)
    message(FATAL_ERROR "Named extraction changed PTX for .${ext}")
  endif()
endforeach()
reject("${unit}" "PTX requires CUDA input" --device-only)
set(unrelated "")
foreach(i RANGE 0 64)
  string(APPEND unrelated "constexpr int unused${i}=1+2;\n")
endforeach()
file(WRITE "${input}" "${unrelated}__global__ void k(int* p,int x){p[0]=x;}")
execute_process(COMMAND "${compiler}" --device-entry=k "${input}" -o unused.ptx
                RESULT_VARIABLE rc TIMEOUT 60)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "unreferenced host constants prevented kernel extraction")
endif()
file(WRITE "${input}" "${unrelated}__global__ void k(int* p){p[0]=unused0;}")
reject("${input}" "too many constants" --device-entry=k)
string(REPEAT "namespace unused {}\n" 129 unrelated)
file(WRITE "${input}" "${unrelated}constexpr int N=1; __global__ void k(int* p){p[0]=N;}")
reject("${input}" "too many namespaces" --device-entry=k)
file(WRITE ns_constants.hpp [=[
constexpr int N=7;
constexpr int Base=3;
constexpr int Scale=Base*7;
namespace a::b {
inline constexpr int Base=11;
inline constexpr int N=(Scale<<3) + Base%6;
}
namespace other {inline constexpr int N=99;}
struct X {static constexpr int N=88;};
]=])
file(WRITE "${input}" [=[
#include "ns_constants.hpp"
namespace a { namespace b { namespace {
__global__ void k(int* p){p[0]=N;}
__global__ void local(int* p){int N=241; p[0]=N;}
}}}
]=])
execute_process(COMMAND "${compiler}" --device-entry=k --device-entry=local "${input}" -o ns_actual.ptx
                RESULT_VARIABLE rc TIMEOUT 60)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "namespace constant extraction failed")
endif()
file(READ ns_actual.ptx ns_code)
if(NOT ns_code MATCHES ", 173;" OR NOT ns_code MATCHES ", 241;" OR ns_code MATCHES ", (88|99|7);")
  message(FATAL_ERROR "wrong namespace constant: ${ns_code}")
endif()
file(WRITE "${input}" "namespace a {__global__ void k(){}} namespace b {__global__ void k(){}}")
reject("${input}" "duplicate function" --device-only)
file(WRITE "${input}" [=[
namespace example {
constexpr int Width=8;
__global__ void expand(const uint16_t* data, float* out, long long count) {
  const long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=count) return;
  const uint16_t* p=data+i*Width;
  float sum=0.0f;
  for (long long j=0;j<Width;++j) {
    sum+=__half2float(__ushort_as_half(p[j]))*(float)((j>>1)&3);
  }
  out[i]=sum;
}
void host() { launch_from_host(); }
}
]=])
execute_process(COMMAND "${compiler}" --device-only "${input}" -o "${ptx}" RESULT_VARIABLE rc TIMEOUT 60)
file(READ "${ptx}" result)
if(NOT rc EQUAL 0 OR NOT result MATCHES "ld.global.u16" OR NOT result MATCHES "cvt.f32.f16"
   OR NOT result MATCHES "mul.lo.s64" OR result MATCHES "launch_from_host")
  message(FATAL_ERROR "device extraction failed")
endif()

set(templ [=[
template<int N> __global__ void reduce(const float* x,float* y) {
  const std::size_t row=std::size_t(blockIdx.x)*N;
  const float* saved=x;
  x+=row;
  float a=saved[0];
  for(int i=N;i>0;i>>=1) a+=x[i-1];
  y[blockIdx.x]=rsqrtf(a);
}
]=])
file(WRITE "${input}" "${templ}")
reject("${input}" "requires a literal launch" --device-only)
file(WRITE "${input}" "${templ} void host(){reduce<n><<<1,1>>>(x,y);}")
reject("${input}" "expected literal int" --device-only)
file(WRITE "${input}" "${templ} void host(){reduce<4><<<1,1>>>(x,y);reduce<8><<<1,1>>>(x,y);reduce<4><<<2,1>>>(x,y);}")
execute_process(COMMAND "${compiler}" --device-only "${input}" -o "${ptx}" RESULT_VARIABLE rc TIMEOUT 60)
file(READ "${ptx}" result)
string(REGEX MATCHALL "[.]entry reduce[$][0-9]+" entries "${result}")
if(NOT rc EQUAL 0 OR NOT entries STREQUAL ".entry reduce$4;.entry reduce$8" OR NOT result MATCHES "rsqrt.approx.f32")
  message(FATAL_ERROR "unexpected specializations ${entries}")
endif()

# Cross both warp boundaries: 35 modules and up to 64 definitions per module.
# Compare to a one-module wave to exercise different packing stripe counts.
set(wide)
foreach(i RANGE 0 34)
  set(source "")
  # Exercise dense emission with a partial final group on SM 86 and SM 120.
  set(last 62)
  if(i LESS 34)
    set(last 63)
  endif()
  foreach(j RANGE 0 ${last})
    string(APPEND source "__global__ void k${i}_${j}(int* p){p[threadIdx.x]=${j};}\n")
  endforeach()
  file(WRITE "wide_${i}.cu" "${source}")
  list(APPEND wide "wide_${i}.cu")
endforeach()
execute_process(COMMAND "${CMAKE_COMMAND}" -E env GPUCC_TRACE=1 --
                "${compiler}" --device-only --outdir wide_batch ${wide}
                --next --device-only --outdir wide_ref --batch-size 1 ${wide}
                RESULT_VARIABLE rc ERROR_VARIABLE trace TIMEOUT 120)
if(NOT rc EQUAL 0 OR NOT trace MATCHES "parallel PTX signatures=2239/2239")
  message(FATAL_ERROR "wide PTX batch failed: ${rc} ${trace}")
endif()
foreach(i RANGE 0 34)
  file(READ "wide_batch/wide_${i}.ptx" actual)
  file(READ "wide_ref/wide_${i}.ptx" expected)
  if(NOT actual STREQUAL expected OR NOT actual MATCHES "[.]entry k${i}_0")
    message(FATAL_ERROR "wide PTX module mismatch at ${i}")
  endif()
  if((i EQUAL 1 OR i EQUAL 33) AND NOT actual MATCHES "[.]entry k${i}_63")
    message(FATAL_ERROR "missing last function at ${i}")
  endif()
endforeach()

# Identical entry names in different translation units must not collide.
set(batch)
foreach(n IN ITEMS 11 22 33)
  set(unit "${CMAKE_CURRENT_BINARY_DIR}/device_${n}.cu")
  file(WRITE "${unit}" "constexpr int V=${n}; __global__ void k(int* p){p[0]=V;}")
  list(APPEND batch "${unit}")
endforeach()
execute_process(COMMAND "${compiler}" --device-only --outdir device_batch --batch-size 2 ${batch}
                RESULT_VARIABLE rc TIMEOUT 60)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "PTX batch failed")
endif()
foreach(n IN ITEMS 11 22 33)
  file(READ "device_batch/device_${n}.ptx" result)
  if(NOT result MATCHES "[.]entry k" OR NOT result MATCHES ", ${n};")
    message(FATAL_ERROR "Incorrect PTX module for ${n}")
  endif()
endforeach()

# Interleave whole files, named kernels and helpers. Compare a partial last
# wave and a full mixed wave with independently selected reference modules.
set(mixed)
foreach(i RANGE 0 4)
  if(i GREATER 0)
    list(APPEND mixed --next-unit)
  endif()
  set(unit "${CMAKE_CURRENT_BINARY_DIR}/mixed_${i}.cu")
  file(WRITE "${unit}" "__device__ int h(int x){return x+${i};}
    __global__ void a(int* p){p[0]=h(41);}
    __global__ void b(int* p){p[0]=${i};}")
  if(i EQUAL 1 OR i EQUAL 4)
    set(selection --device-only)
  elseif(i EQUAL 2)
    set(selection --device-entry=b)
  else()
    set(selection --device-entry=a --device-helper=h --device-entry=b)
  endif()
  list(APPEND mixed ${selection} "${unit}")
  execute_process(COMMAND "${compiler}" --fp-strict ${selection} "${unit}" -o "ref_${i}.ptx"
                  COMMAND_ERROR_IS_FATAL ANY TIMEOUT 60)
endforeach()
execute_process(COMMAND "${CMAKE_COMMAND}" -E env GPUCC_TRACE=1 --
                "${compiler}" --fp-strict --outdir mixed_batch --batch-size 3 ${mixed}
                RESULT_VARIABLE rc ERROR_VARIABLE trace TIMEOUT 120)
if(NOT rc EQUAL 0 OR NOT trace MATCHES "per-unit selections=3" OR NOT trace MATCHES "per-unit selections=2")
  message(FATAL_ERROR "Expected two mixed waves: ${rc} ${trace}")
endif()
foreach(i RANGE 0 4)
  execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files "ref_${i}.ptx" "mixed_batch/mixed_${i}.ptx"
                  COMMAND_ERROR_IS_FATAL ANY)
endforeach()
reject("${unit}" "one device input per unit" --next-unit)
reject("${unit}" "requires --outdir" --device-entry=b "${unit}" --next-unit --device-only)

# Failed speculation must restore the ordered parser's error and argument state.
set(first "__global__ void first(int *p){if(threadIdx.x){p[0]=1;}}")
file(WRITE "${input}" "${first} __global__ void first(int *q){q[0]=2;}")
reject("${input}" "duplicate function definition" --device-only)
file(WRITE "${input}" "${first} __global__ void second(int *q,int *q){q[0]=2;}")
reject("${input}" "duplicate parameter" --device-only)
file(WRITE "${input}" "${first} constexpr int N=17; __global__ void second(int *q){q[0]=N;}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env GPUCC_TRACE=1 --
                "${compiler}" --device-only "${input}" -o "${ptx}"
                RESULT_VARIABLE rc ERROR_VARIABLE trace TIMEOUT 60)
file(READ "${ptx}" fallback)
if(NOT rc EQUAL 0 OR NOT trace MATCHES "parallel PTX signatures=0/2" OR
   NOT fallback MATCHES ", 17;" OR NOT fallback MATCHES "[.]entry first")
  message(FATAL_ERROR "ordered PTX fallback failed: ${rc} ${trace}")
endif()

file(WRITE "${input}" "__global__ void pick(int* p){ if(p) *p=1; } __global__ void other(){unsupported();}")
reject("${input}" "requested device entry not found" --device-entry=absent)
execute_process(COMMAND "${compiler}" --device-entry=pick "${input}" -o "${ptx}" RESULT_VARIABLE rc TIMEOUT 60)
file(READ "${ptx}" result)
if(NOT rc EQUAL 0 OR NOT result MATCHES "[.]entry pick" OR result MATCHES "[.]entry other" OR NOT result MATCHES "st.global")
  message(FATAL_ERROR "named PTX extraction failed")
endif()
file(APPEND "${input}" "__global__ void pick(){}")
reject("${input}" "duplicate device entry definition" --device-entry=pick)

foreach(fn IN ITEMS expf __expf logf tanhf rsqrtf)
  file(WRITE "${input}" "__global__ void bad(float* p){p[0]=${fn}(p[0]);}")
  reject("${input}" "approximate .*unavailable" --fp-strict)
endforeach()
set(ops "${CMAKE_CURRENT_LIST_DIR}/fp_ops.cu")
file(WRITE "${input}" "__global__ void bad(double* p){__shared__ double a[6145];p[0]=a[0];}")
reject("${input}" "invalid static shared")
file(WRITE "${input}" "__global__ void bad(double* p){p[0]=1.0L;}")
reject("${input}" "unsupported long double" --fp-strict)
file(WRITE "${input}" "__global__ void bad(double* p){p[0]=p[0]%1;}")
reject("${input}" "floating point remainder")
foreach(mode IN ITEMS strict contract)
  if(mode STREQUAL strict)
    set(flag --fp-strict)
  else()
    set(flag --fp-contract=fast)
  endif()
  execute_process(COMMAND "${compiler}" "${flag}" "${ops}" -o "${ptx}"
                  RESULT_VARIABLE rc TIMEOUT 60)
  file(READ "${ptx}" code)
  foreach(precision IN ITEMS 32 64)
    string(REGEX MATCHALL "fma[.]rn[.]f${precision}" fmas "${code}")
    list(LENGTH fmas n)
    if(NOT rc EQUAL 0 OR (mode STREQUAL strict AND (NOT n EQUAL 1 OR code MATCHES "[.](approx|ftz)"))
       OR (mode STREQUAL contract AND NOT n EQUAL 2))
      message(FATAL_ERROR "incorrect floating-point lowering for ${mode}")
    endif()
  endforeach()
endforeach()

# Imports must be the union of all functions in one unit, even when
# neighbouring units in the same wave also enable external maths.
file(WRITE "imports_many.cu" [=[
__global__ void first(float *a){a[0]=tanhf(a[0])+logf(a[1]);}
__global__ void second(float *a){a[0]=tanhf(a[0])+__expf(a[1])+expf(a[2]);}
]=])
file(WRITE "imports_none.cu" "__global__ void plain(float *a){a[0]=a[1]+1.0f;}")
file(WRITE "imports_other.cu" [=[
__global__ void other(float *a,double *b){a[0]=rsqrtf(a[0])+log1pf(a[1]);b[0]=exp(b[1]);}
]=])
execute_process(COMMAND "${compiler}" --outdir imports_batch --batch-size 3 --per-unit-math
                --external-math --device-only imports_many.cu
                --next-unit --external-math --device-only imports_none.cu
                --next-unit --external-math --device-only imports_other.cu
                COMMAND_ERROR_IS_FATAL ANY TIMEOUT 60)
function(check_imports unit)
  file(STRINGS "imports_batch/imports_${unit}.ptx" declarations REGEX "^[.]extern [.]func")
  set(actual)
  foreach(line IN LISTS declarations)
    string(REGEX MATCH "gpucc_math_([a-z0-9_]+)" symbol "${line}")
    list(APPEND actual "${CMAKE_MATCH_1}")
  endforeach()
  list(SORT actual)
  if(NOT "${actual}" STREQUAL "${ARGN}")
    message(FATAL_ERROR "unexpected external functions for ${unit}: ${actual}")
  endif()
endfunction()
check_imports(many expf fast_expf logf tanhf)
check_imports(none)
check_imports(other exp log1pf rsqrtf)

# Per-unit modes must follow the source across wave boundaries. In particular,
# external declarations and contraction cannot leak into strict output.
set(math_args)
foreach(mode IN ITEMS external strict contract default)
  set(flags)
  if(mode STREQUAL external)
    set(flags --external-math)
  elseif(mode STREQUAL strict)
    set(flags --fp-strict --fp-literals=nvcc)
  elseif(mode STREQUAL contract)
    set(flags --fp-contract=fast)
  endif()
  set(file "${CMAKE_CURRENT_BINARY_DIR}/math_${mode}.cu")
  configure_file("${ops}" "${file}" COPYONLY)
  if(math_args)
    list(APPEND math_args --next-unit)
  endif()
  list(APPEND math_args --device-only ${flags} "${file}")
  execute_process(COMMAND "${compiler}" --device-only ${flags} "${file}" -o "single_${mode}.ptx"
                  COMMAND_ERROR_IS_FATAL ANY TIMEOUT 60)
endforeach()
execute_process(COMMAND "${compiler}" --per-unit-math --batch-size 2 --outdir math_batch ${math_args}
                COMMAND_ERROR_IS_FATAL ANY TIMEOUT 90)
foreach(mode IN ITEMS external strict contract default)
  execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files "single_${mode}.ptx" "math_batch/math_${mode}.ptx"
                  COMMAND_ERROR_IS_FATAL ANY)
endforeach()
reject("${file}" "requires --next-unit" --per-unit-math --device-only)
reject("${file}" "must precede" --device-only "${file}" --next-unit --per-unit-math --device-only)

# An extra nonzero digit beyond the retained prefix breaks an exact tie.
set(midpoint "1.00000000000000011102230246251565404236316680908203125")
string(REPEAT "0" 846 padding)
file(WRITE "${input}" "__global__ void sticky(double* p){p[0]=${midpoint}${padding}0;p[1]=${midpoint}${padding}1;}")
execute_process(COMMAND "${compiler}" --fp-strict "${input}" -o "${ptx}"
                RESULT_VARIABLE rc TIMEOUT 60)
file(READ "${ptx}" code)
if(NOT rc EQUAL 0 OR NOT code MATCHES "0x3ff0000000000000;.*0x3ff0000000000001;")
  message(FATAL_ERROR "strict rounding lost the trailing digit")
endif()

file(WRITE "${input}" "__global__ void bad(){float v[1]={1,2};}")
reject("${input}" "too many local array initializers")
file(WRITE "${input}" "__global__ void bad(){double v[513];}")
reject("${input}" "invalid local array size")
file(WRITE "${input}" "__global__ void bad(int* out){out[0]=1?2;}")
reject("${input}" "after conditional arm")
file(WRITE "${input}" "__global__ void bad(float* out){out[0]=log1pf(0.5f);}")
reject("${input}" "requires --external-math")
reject("${input}" "approximate .*unavailable" --fp-strict)

foreach(arg IN ITEMS "const float* p" "double* p" "float p")
  file(WRITE "${input}" "__device__ float modify(float* a){a[0]=2.0f;return a[0];} __global__ void k(${arg}){float x=modify(p);}")
  reject("${input}" "incompatible device pointer argument")
endforeach()
file(WRITE "${input}" "__device__ __forceinline__ int f(int i){return hidden;} __global__ void k(int* out){int hidden=1;out[0]=f(0);}")
reject("${input}" "unknown variable")

set(bool_kernel [=[
template<bool B> __global__ void choose(float* x) {
  const int i=int(threadIdx.x), j=i+1;
  if constexpr (B) { x[i]=__fmaf_rn(x[i],x[j],1.0f); }
  else x[i]=x[j]+1.0f;
}
]=])
file(WRITE "${input}" "${bool_kernel} void host(){choose<v><<<1,1>>>(x);}")
reject("${input}" "expected literal bool" --device-only)
file(WRITE "${input}" "${bool_kernel} void host(){choose<true><<<1,1>>>(x);choose<false><<<1,1>>>(x);}")
execute_process(COMMAND "${compiler}" --device-only "${input}" -o "${ptx}" RESULT_VARIABLE rc TIMEOUT 60)
file(READ "${ptx}" result)
string(REGEX MATCHALL "[.]entry choose[$][01]" entries "${result}")
string(REGEX MATCHALL "fma[.]rn[.]f32" fmas "${result}")
if(NOT rc EQUAL 0 OR NOT entries STREQUAL ".entry choose$1;.entry choose$0" OR NOT fmas STREQUAL "fma.rn.f32")
  message(FATAL_ERROR "incorrect bool specialisation or discarded branch")
endif()

file(WRITE "${input}" [=[
__global__ void update(double* x, const double* bias, int64_t n) {
  const int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  x[i]*=2.0;
  x[i]+=bias ? bias[i] : 1.0;
  x[i]-=1.0;
  x[i]/=exp(x[i]);
}
]=])
reject("${input}" "double exp requires" --device-only)
execute_process(COMMAND "${compiler}" --device-only --external-math "${input}" -o "${ptx}"
                RESULT_VARIABLE rc TIMEOUT 60)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "failed external double math compilation")
endif()
file(READ "${ptx}" result)
foreach(op IN ITEMS "mul.rn.f64" "add.rn.f64" "sub.rn.f64" "div.rn.f64"
                    ".extern .func (.param .b64 result) gpucc_math_exp(.param .b64 arg)"
                    "call (result), gpucc_math_exp, (arg)" "setp.eq.u64")
  string(FIND "${result}" "${op}" found)
  if(found EQUAL -1)
    message(FATAL_ERROR "missing ${op}")
  endif()
endforeach()
file(WRITE "${input}" "__global__ void bad(const float* x){x[0]*=2.0f;}")
reject("${input}" "assignment through a const-qualified name" --device-only)

set(bit_helper [=[
__host__ __device__ inline uint16_t bits(float x) {
  uint32_t u;
  std::memcpy(&u,&x,4);
  u |= 64u;
  uint16_t h=(uint16_t)(u >> 16 | u & 1u);
  ++h;
  return h;
}
__global__ void pack(float* src,uint16_t* dst) { dst[0]=bits(src[0]); }
__global__ void unselected() { unsupported(); }
]=])
file(WRITE "${input}" "${bit_helper}")
reject("${input}" "requested device entry not found" --device-entry=pack --device-helper=missing)
reject("${input}" "expected at least one named kernel" --device-helper=bits)
execute_process(COMMAND "${compiler}" --device-entry=pack --device-helper=bits "${input}" -o "${ptx}"
                RESULT_VARIABLE rc TIMEOUT 60)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "named inline helper failed")
endif()
file(READ "${ptx}" result)
if(NOT result MATCHES "[.]entry pack" OR result MATCHES "unselected|call "
   OR NOT result MATCHES "or[.]b32" OR NOT result MATCHES "st[.]global[.]u16")
  message(FATAL_ERROR "unexpected selected helper PTX")
endif()
string(REPLACE "&x,4" "&x,8" bad_copy "${bit_helper}")
file(WRITE "${input}" "${bad_copy}")
reject("${input}" "expected four-byte memcpy" --device-helper=bits --device-entry=pack)

set(unpack_reduce [=[
__device__ inline float unpack(uint16_t h) {
  const uint32_t u=(uint32_t)h<<16;
  float x;
  std::memcpy(&x,&u,4);
  return x;
}
__global__ void reduce(const uint16_t* input,float* output,int n) {
  extern __shared__ float partial[];
  int lane=threadIdx.x;
  partial[lane]=unpack(input[lane]);
  __syncthreads();
  for(int i=n>>1;i>0;i>>=1) {
    if(lane<i) partial[lane]+=partial[lane+i];
    __syncthreads();
  }
  if(lane==0) output[0]=partial[0];
}
]=])
file(WRITE "${input}" "${unpack_reduce}")
execute_process(COMMAND "${compiler}" --device-only "${input}" -o "${ptx}"
                COMMAND_ERROR_IS_FATAL ANY TIMEOUT 60)
file(READ "${ptx}" result)
if(NOT result MATCHES "shl[.]b32" OR NOT result MATCHES "shr[.]s32" OR NOT result MATCHES "bar[.]sync")
  message(FATAL_ERROR "missing BF16 reduction operations")
endif()
string(REPLACE "&u,4" "&u,8" bad_unpack "${unpack_reduce}")
file(WRITE "${input}" "${bad_unpack}")
reject("${input}" "expected four-byte memcpy" --device-only)
string(REPLACE "n>>1" "threadIdx.x>>1" bad_reduce "${unpack_reduce}")
file(WRITE "${input}" "${bad_reduce}")
reject("${input}" "barrier requires block-uniform control flow" --device-only)

# Fill every selection lane, alternating kernels and helpers. Output must
# preserve CLI order within each group even with non-monotonic source order.
set(selection)
set(source "")
set(expected)
foreach(i RANGE 31 0 -1)
  list(APPEND selection --device-entry=k${i} --device-helper=h${i})
  list(APPEND expected ".entry k${i}")
  string(PREPEND source "__device__ int h${i}(int a){return a+${i};}\n__global__ void k${i}(int* a){a[0]=h${i}(a[0]);}\n")
endforeach()
file(WRITE "${input}" "${source}")
execute_process(COMMAND "${CMAKE_COMMAND}" -E env GPUCC_TRACE=1 --
                "${compiler}" ${selection} "${input}" -o "${ptx}"
                RESULT_VARIABLE rc ERROR_VARIABLE trace TIMEOUT 60)
file(READ "${ptx}" result)
string(REGEX MATCHALL "[.]entry k[0-9]+" actual "${result}")
if(NOT rc EQUAL 0 OR NOT actual STREQUAL expected OR NOT trace MATCHES "parallel PTX signatures=64/64")
  message(FATAL_ERROR "mixed helper and kernel ordering or trace failed: ${actual} ${trace}")
endif()
reject("${input}" "too many entries" ${selection} --device-entry=overflow)
# Exercise the high mask bit in an odd-sized batch and check that the
# selection is reset for neighbours on both sides.
file(WRITE "before.cu" "__global__ void before(){}")
file(WRITE "after.cu" "__global__ void after(){}")
execute_process(COMMAND "${compiler}" --outdir wide_named --batch-size 3
                --device-entry=before before.cu --next-unit ${selection} "${input}"
                --next-unit --device-entry=after after.cu
                COMMAND_ERROR_IS_FATAL ANY TIMEOUT 60)
file(READ "wide_named/default_target.ptx" batched)
if(NOT batched STREQUAL result)
  message(FATAL_ERROR "64-name selection changed in mixed batch")
endif()
foreach(neighbour IN ITEMS before after)
  file(READ "wide_named/${neighbour}.ptx" adjacent)
  if(NOT adjacent MATCHES "[.]entry ${neighbour}[(]" OR adjacent MATCHES "[.]entry k[0-9]")
    message(FATAL_ERROR "selection leaked into ${neighbour}")
  endif()
endforeach()
file(APPEND "${input}" "__device__ int broken(int x,int x){return x;}")
reject("${input}" "duplicate parameter" --device-entry=missing --device-helper=broken)
file(WRITE "${input}" "__global__ void k(const int* x){atomicAdd(x,1);}")
reject("${input}" "writable global or shared")
file(WRITE "${input}" "__global__ void k(){int x=0;atomicAdd(x,1);}")
reject("${input}" "writable global or shared")
file(WRITE "${input}" "__global__ void k(float* x){atomicAdd(x,1.0f);}")
reject("${input}" "flush subnormals" --fp-strict)
file(WRITE "${input}" "__global__ void k(double* x){atomicOr(x,1);}")
reject("${input}" "unsupported atomic operand")
file(WRITE "${input}" "__global__ void k(int* x){atomicCAS(x,1);}")
reject("${input}" "expected atomic replacement")

file(WRITE "${input}" "__global__ void k(uint64_t* x){atomicSub(x,1ull);}")
reject("${input}" "unsupported atomic operand")
file(WRITE "${input}" "__device__ int a(int* p){return atomicAdd(p,1);} __device__ int b(int* p){return a(p);} __global__ void k(){int x[2];int i=b(x);}")
reject("${input}" "local pointer passed to atomic helper")

# A correct numerical result alone does not establish memory ordering.
file(WRITE "${input}" "__global__ void k(volatile int* p){
  *p=3; __threadfence_block(); p[1]=*p; __threadfence(); __threadfence_system();
}")
execute_process(COMMAND "${compiler}" --device-only "${input}" -o "${ptx}"
                COMMAND_ERROR_IS_FATAL ANY TIMEOUT 60)
file(READ "${ptx}" code)
set(previous -1)
foreach(op IN ITEMS "st.volatile.global.b32" "membar.cta;" "ld.volatile.global.b32" "membar.gl;" "membar.sys;")
  string(FIND "${code}" "${op}" at)
  if(at LESS_EQUAL previous)
    message(FATAL_ERROR "missing or misplaced ${op}")
  endif()
  set(previous ${at})
endforeach()
file(WRITE "${input}" "__global__ void k(volatile int* p){int* alias=p;alias[0]=1;}")
reject("${input}" "incompatible global pointer alias")
file(WRITE "${input}" "__device__ int read(int* p){return *p;} __global__ void k(volatile int* p){*p=read(p);}")
reject("${input}" "incompatible device pointer argument")
file(WRITE "${input}" "__global__ void k(volatile int* p){atomicAdd(p,1);}")
reject("${input}" "atomic cannot discard volatile")
file(WRITE "${input}" "__global__ void k(volatile int value){}")
reject("${input}" "volatile requires a global pointer")
file(WRITE "${input}" "__device__ void pause_once(){__nanosleep(100);} __global__ void k(){int a=pause_once();}")
reject("${input}" "void helper used as a value")
file(WRITE "${input}" "__device__ void f(){return 1;} __global__ void k(){f();}")
reject("${input}" "after return")
file(WRITE "${input}" "__global__ void k(){__nanosleep(100,200);}")
reject("${input}" "expected one nanosleep argument")
file(WRITE "${input}" "__global__ void k(int* p=nullptr,int n){}")
reject("${input}" "missing trailing kernel default")
file(WRITE "${input}" "__global__ void k(int n=nullptr){}")
reject("${input}" "expected zero or pointer nullptr default")
file(WRITE "${input}" "__global__ void k(int n=7){}")
reject("${input}" "expected zero or pointer nullptr default")
file(WRITE "${input}" "__global__ void k(int n){if(n==nullptr)return;}")
reject("${input}" "nullptr comparison requires a pointer")
file(WRITE "${input}" "__global__ void k(){__shared__ int s=42;}")
reject("${input}" "after shared scalar")
foreach(body IN ITEMS
    "if(threadIdx.x) __syncthreads()"
    "if(p!=nullptr && threadIdx.x) __syncthreads()"
    "if(p!=nullptr){if(threadIdx.x) __syncthreads();}"
    "if(threadIdx.x){if(p!=nullptr) __syncthreads();}"
    "p+=threadIdx.x; if(p!=nullptr) __syncthreads()"
    "while(p!=nullptr) __syncthreads()"
    "if(threadIdx.x)return; __syncthreads()")
  file(WRITE "${input}" "__global__ void k(int* p){${body};}")
  reject("${input}" "barrier requires block-uniform control flow")
endforeach()
file(WRITE "${input}" "__global__ void k(float4* x,int4* y){x[0]=y[0];}")
reject("${input}" "incompatible vector source")
file(WRITE "${input}" "__global__ void k(float4* x,int4* y){x[0]=const_cast<const float4*>(y)[0];}")
reject("${input}" "incompatible vector source")
file(WRITE "${input}" "__global__ void k(float4* x){float f=x[0];}")
reject("${input}" "expected scalar expression")
file(WRITE "${input}" "__global__ void k(float4* x){x[0]=make_float4(1,2,3);}")
reject("${input}" "expected four vector components")
file(WRITE "${input}" "__global__ void k(float4* x){float4 v=x[0];float f=v.q;}")
reject("${input}" "expected vector component")
file(WRITE "${input}" "__global__ void k(const int* p){*(volatile int*)p=1;}")
reject("${input}" "pointer cast must preserve element type and qualifiers")
file(WRITE "${input}" "__global__ void k(volatile int* p){int x=*(int*)p;}")
reject("${input}" "pointer cast must preserve element type and qualifiers")
file(WRITE "${input}" "__global__ void k(float* p){*(volatile int*)p=1;}")
reject("${input}" "pointer cast must preserve element type and qualifiers")
file(WRITE "${input}" "__global__ void k(int* p){*(const int*)p+=1;}")
reject("${input}" "assignment through a const-qualified name")
file(WRITE "${input}" "__global__ void k(unsigned* p){
  *(volatile unsigned*)p=*(unsigned volatile*)p+1u;
  *p+=3u;
}")
execute_process(COMMAND "${compiler}" --device-only "${input}" -o "${ptx}"
                COMMAND_ERROR_IS_FATAL ANY TIMEOUT 60)
file(READ "${ptx}" code)
foreach(op IN ITEMS "ld.volatile.global.b32" "st.volatile.global.b32" "ld.global.b32" "st.global.b32")
  string(FIND "${code}" "${op}" at)
  if(at LESS 0)
    message(FATAL_ERROR "missing ${op} for cast or compound dereference")
  endif()
endforeach()
file(WRITE "${input}" "__global__ void k(int* p){__threadfence_system(1);}")
reject("${input}" "expected '\\)'")
file(WRITE "${input}" "__global__ void k(int* p){p[0]=std::min(1,2.0f);}")
reject("${input}" "matching scalar types")
foreach(body IN ITEMS
    "n=threadIdx.x; for(int i=n/2;i>0;i>>=1){__syncthreads();}"
    "for(int i=n/2;i>0;i>>=1){i=threadIdx.x;__syncthreads();}"
    "const int row=threadIdx.x; if(row>=n)return; __syncthreads()"
    "const int row=blockIdx.x; n=threadIdx.x; if(row>=n)return; __syncthreads()")
  file(WRITE "${input}" "__global__ void k(int n){${body};}")
  reject("${input}" "barrier requires block-uniform control flow")
endforeach()
file(WRITE "${input}" "__global__ void k(float* p){const uint2 x=*reinterpret_cast<const uint2*>(p);}")
reject("${input}" "expected nonvolatile uint16_t pointer")
file(WRITE "${input}" "__global__ void k(unsigned* p){const int8_t* x=reinterpret_cast<const int8_t*>(p);}")
reject("${input}" "incompatible global pointer alias")
