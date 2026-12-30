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
reject(ptx_bad_store.cu "const-qualified")
reject(ptx_kernels.cu "unsupported PTX architecture" -arch=sm_999)
reject(ptx_kernels.cu "unsupported PTX architecture" --arch=sm_999)
reject(win64_min.c "single .cu" --ptx)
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

# Fill every selection lane, alternating kernels and helpers. Output must
# preserve CLI order within each group even with non-monotonic source order.
set(selection)
set(source "")
set(expected)
foreach(i RANGE 7 0 -1)
  list(APPEND selection --device-entry=k${i} --device-helper=h${i})
  list(APPEND expected ".entry k${i}")
  string(PREPEND source "__device__ int h${i}(int a){return a+${i};}\n__global__ void k${i}(int* a){a[0]=h${i}(a[0]);}\n")
endforeach()
file(WRITE "${input}" "${source}")
execute_process(COMMAND "${compiler}" ${selection} "${input}" -o "${ptx}" RESULT_VARIABLE rc TIMEOUT 60)
file(READ "${ptx}" result)
string(REGEX MATCHALL "[.]entry k[0-7]" actual "${result}")
if(NOT rc EQUAL 0 OR NOT actual STREQUAL expected)
  message(FATAL_ERROR "mixed helper and kernel ordering failed: ${actual}")
endif()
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
