# CUDA device code to PTX

A `.cu` input selects the experimental PTX backend. The default output is a sibling `.ptx` targeting SM 86. Select SM 120 explicitly for Blackwell. The compiler GPU and the PTX target can differ.

```powershell
.\build-win\gpucc.exe --ptx -arch=sm_86 tests\ptx_kernels.cu -o build-win\demo.ptx
ptxas -arch=sm_86 build-win\demo.ptx -o build-win\demo.cubin
.\build-win\ptx_driver.exe build-win\demo.ptx 86
ctest --test-dir build-win -R ptx_ -V
```

The test driver loads the sample PTX through the CUDA Driver API. It checks all results against CPU calculations and verifies the untouched tail of a partial grid. Execution tests skip hardware targets absent from the visible device list. Assembly tests require a toolkit with both targets.

### Packed reads and reductions

The device subset supports a read-only signed-byte view of unsigned bytes,
aligned `uint2` loads from 16-bit elements, and `__low2float` and
`__high2float` on half pairs taken from the two words. Callers must supply
eight-byte alignment and enough storage for each packed read.

A halving loop of the form `for (int s=n/2; s>0; s>>=1) { ... }` may
contain a block barrier when the bound is uniform and the body leaves
the iterator alone. A block-wide early exit such as `if (row>=rows) return;`
is supported for a constant local row copied from the block index and
an unchanged scalar kernel argument. Lane-dependent exits remain invalid
before a barrier.

### Bounded grid sizes and scalar ranges

The GPU emitter recognises `std::min`, `std::max` and `std::clamp` as
value expressions with matching scalar arguments. Device expressions
support 32- and 64-bit integers, float and double. Launch expressions use
the existing checked integer arithmetic, for example
`kernel<<<std::min(8, std::max(1, (n + 4095) / 4096)), 256>>>(p);`.
The emitter evaluates each argument once. Ordered comparisons keep the
first operand on ties. Comparator and initializer-list overloads are
unsupported. This path does not require parsing a vendor STL header.

### Different kernels in each input

Use `--next-unit` to give each input its own kernel and helper list within
one parallel batch. For example, given two files with distinct stems,

```powershell
gpucc --fp-strict -arch=sm_86 --outdir out --device-only first.cu `
  --next-unit --device-entry=pack --device-helper=convert_bits second.cu
```

This writes `out/first.ptx` and `out/second.ptx`. Give each unit exactly
one input and specify either `--device-only` or named entries. By default
the math mode applies to the entire batch, even if specified at the end.

To isolate floating-point settings, add `--per-unit-math` before the first
separator. Each `--next-unit` then resets `--fp-strict`, `--fp-literals=nvcc`,
`--fp-contract=fast` and `--external-math` to their defaults. Repeat
`--fp-strict` in every unit that requires it. For instance,

```powershell
gpucc --outdir out --per-unit-math --external-math --device-only ops.cu `
  --next-unit --fp-strict --device-entry=verify checks.cu
```

Only the first module receives external math declarations. The compiler
checks conflicting options in each input before starting the batch.
Use `--next` for different targets, definitions or include paths. Host wrappers
and single-file output via `-o` are unavailable with `--next-unit`.

With `GPUCC_TRACE=1`, `[TRACE-STAGING]` reports the number and size of
pinned host buffers reserved for object output across a `--next` sequence.
PTX-only sequences reserve none. C and C++ jobs share one buffer unless
a job spans multiple waves, when a second buffer allows writing one wave
while compiling the next. VFS uploads use a separate buffer that grows on demand.

### Named extraction

To compile just selected kernels from a mixed CUDA file use
`gpucc --device-entry=first --device-entry=second -arch=sm_120 input.cu -o selected.ptx`.
This implies `--device-only`, also accepts `.cuh`, `.hip.h` and `.hip.cpp` containing CUDA code
and emits kernels in argument order. Missing and duplicate definitions fail.
Device helpers can take scalar `uint16_t` parameters. Calls truncate to
16 bits before passing the value in a 32-bit register. A cast of an integer
to `int8_t` sign-extends its low byte for subsequent scalar arithmetic.
Only the selected definitions and recognized intrinsics are compiled.
Named extraction also indexes preceding `constexpr int` declarations
in source files and headers. Both extraction modes fold signed 32-bit
integer expressions on the GPU, including references to earlier constants,
parentheses, unary signs, arithmetic, remainder, shifts of nonnegative
values, bitwise AND and OR. Local and static shared array lengths accept
the same expressions. Evaluation rejects overflow, zero divisors and shift
counts outside 0–31. The limits are 24 nested levels and 256 expression
calls per use, including expanded dependencies.
Unqualified lookup checks local bindings first, then the nearest matching
namespace path. Nested and reopened namespaces, including `namespace a::b`,
are supported. The index holds 64 candidate declarations and 128 namespace
blocks per input, with up to 16 path components. Namespace aliases, using
directives and general constant expression evaluation are outside this subset.
Use `--device-helper=convert_bits` alongside `--device-entry=pack` to
select a scalar or void `__device__` function from the same preprocessed
input, including headers. The GPU indexes helpers before kernels and
inlines their calls. List helper dependencies before their callers.
The development build accepts 64 names per input, including at least
one kernel. In v0.2.4 the combined limit is 16. Named helper
lookup supports a single-token return type and an optional `inline` or
`__forceinline__` qualifier after `__device__`.
See [the Strata integration](strata.md) for examples and limits.

For multiple `.cu` sources, pass `--outdir <dir>`. The GPU indexes definitions
independently for each input and emits PTX 8.7 in parallel across functions
and files. For inputs with 32 to 32,768 tokens and no explicit selection,
128 threads scan for top-level closing braces. Up to 64 independent signatures
are parsed concurrently. The compiler checks body boundaries, duplicate names
and full coverage before accepting the result. Other cases use the ordered
parser, including declarations that depend on constants or template arguments.
Set `GPUCC_TRACE=1` to see the compiler GPU name, compute capability, SM
count and accepted signature count per wave. The compiler GPU may differ
from the architecture selected by `-arch`.
One warp per input computes the range of jobs in declaration order.
At 32 or more definitions per SM on average, eight threads per block emit
independent definitions. Smaller batches isolate each definition in its own
warp. Up to 16 blocks of 256 threads per function pack the result for a bulk
transfer. The host restores declaration order and writes one module per input. `ptxas` is used for validation. See [the CUDA examples](../tests/ptx_kernels.cu) for the supported syntax.

- Kernels use `__global__ void` with plain names, optionally `extern "C"`. Define `__device__` helpers before their callers. Overloads and recursion are unsupported.
- In development builds a void helper may fall through or use `return;`.
  Call it as a statement. A return from an inlined helper resumes the
  caller. Scalar helpers still require a final return. For example,
  `__device__ void pause_once(unsigned ns) { __nanosleep(ns); }`
  emits a register-based `nanosleep.u32` on supported targets.
- Device helpers can take typed pointers to global, shared and thread-local
  arrays. Pass a named pointer or array, preserving the element type and
  const qualification. The emitter uses generic addresses inside the helper.
  Ordinary calls use PTX functions. `__forceinline__` expands the body at
  the call site with a private variable scope and return label. The maximum
  inline depth is eight, subject to the per-function budgets below. A
  helper containing a barrier must be called by the entire block.
  Use `sqrtf`, `fmaf`, `fminf` and `fmaxf` for binary32. The unsuffixed
  forms take binary64. `__shfl_sync`, `__shfl_up_sync`, `__shfl_down_sync`
  and `__shfl_xor_sync` support 32- and 64-bit numeric values. The two
  halves of a 64-bit value use identical lane controls and masks.
  Use 32-bit integral masks and an optional literal shuffle width
  of 1, 2, 4, 8, 16 or 32. All lanes named by the mask must participate.
- Warp votes support `__activemask()`, `__ballot_sync`, `__any_sync`,
  `__all_sync` and `__match_any_sync`. Supply a 32-bit integer mask and
  integer vote predicate. Match compares 32- or 64-bit scalar bit patterns.
  Each participating lane must be included in the supplied mask.
  Integer mask operations include `__popc`, `__clz`, `__ffs`, `__brev`
  and their `ll` variants. See `warp_rank` in the CUDA examples for
  group leaders and zero-based ranks within a group.
- At kernel scope, `__syncthreads_count`, `__syncthreads_or` and
  `__syncthreads_and` accept 32-bit integer predicates. These operations
  synchronise the entire block. The compiler conservatively rejects votes
  in nested statements, loop headers, conditional arms, short-circuit
  right operands, device helpers and after a possible kernel return.
- Bit reinterpretation supports `__float_as_uint`, `__float_as_int`,
  `__uint_as_float`, `__int_as_float`, `__double_as_longlong` and
  `__longlong_as_double`. Matching input types preserve every bit.
- Values use 32-bit `int`, `unsigned` and `float`, or 64-bit `double`, `long long` and `unsigned long long`. An `f` suffix selects binary32. Unsuffixed floating literals select binary64. Kernel pointers support one-dimensional subscripts. Static `__shared__` arrays use constant lengths and top-level `__syncthreads()` barriers.
- Per-thread local arrays of 32-bit or 64-bit numeric elements accept a literal
  length up to 4096 bytes per array. Brace initialisers zero any remaining
  elements. An uninitialised array must be written before it is read.
- Device expressions support nested scalar `?:` conditionals. Only the chosen
  arm runs, including memory reads and external calls. The result has the
  common arithmetic type. Pointer and lvalue results are unsupported.
- Explicit `__fadd_rn`, `__fsub_rn`, `__fmul_rn`, `__fdiv_rn` and
  `__fmaf_rn` map to round-to-nearest binary32 instructions.
- Expressions support arithmetic, bitwise (`&`, `|`, `^`, `~`, `<<`, `>>`), logical (`!`, `&&`, `||`) and comparisons. Statements include initialized locals, compound assignments (`+=`, `-=`, `*=`, `/=`, `&=`, `|=`, `^=`, `<<=`, `>>=`), `if/else`, `switch` (with fallthrough and `default`), `for`, `while`, `do/while`, `break`, `continue` and early returns. Built-ins expose all three axes of threadIdx, blockIdx, blockDim and gridDim.
- On SM 80+ (including SM 86 RTX 30 series and SM 120 Blackwell), warp-synchronous Tensor Core MMA intrinsics `__gpucc_mma_m16n8k16_f16` (`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`, unlocking full 2x FP16-accumulate Tensor Core rate on RTX 30 series vs 1/2-rate FP32-accumulate), `__gpucc_mma_m16n8k16_f32`, `__gpucc_mma_m16n8k16_bf16` (`f32.bf16.bf16.f32`) and `__gpucc_mma_m16n8k8_tf32` (`f32.tf32.tf32.f32`) are supported.
- Two-component (`float2`, `int2`, `uint2` with `make_*2`, `.x`/`.y`, `ld/st.global.v2.b32`) and four-component (`float4`, `int4`, `uint4`) vectors, plus scalar math intrinsics `fabsf`/`fabs`, `floorf`/`floor`, `ceilf`/`ceil`, `truncf`/`trunc`, `rintf`/`rint`, `copysignf`/`copysign` and signed integer `abs` are supported.
- Use `extern __shared__ int tile[];` for per-block dynamic storage. Unsized arrays share one base, aligned to eight bytes if any uses `double` and four otherwise. The caller must allocate enough bytes for **all** accessed indices.
- A void host wrapper can contain a sequence of `kernel<<<grid, block[, bytes[, stream]]>>>(args);` calls to earlier definitions. Pass named arguments. Grid and block sizes accept scalars, `dim3(x[, y[, z]])` expressions, named `dim3` parameters and local constructor declarations. Missing axes default to one. Read `.x`, `.y` and `.z` in launch arithmetic. Use `sizeof(int)`, `sizeof(unsigned)`, `sizeof(float)` or `sizeof(double)` to calculate byte counts. Use `cudaStream_t` or `CUstream` parameters for streams, or zero for the default stream. Plain PTX retains launches as comments.
- Limits per input are 64 definitions and 16 named parameters per definition. Each function has 64 live names, 512 virtual register indices and 64 KiB of generated text before embedding. Diagnostics refer to preprocessed token positions. CUDA runtime headers, general C++ and device-side launches are outside this subset.

### Device definitions in a mixed source file

Use `--device-only` for a PTX module without the host wrappers. For example,
from the gpucc checkout with the Strata engine path in `$engine`:

```powershell
.\build-win\gpucc.exe --device-only -arch=sm_120 "-I$engine/include" "$engine/src/kernels/cuda/s2_gemv.cu" -o build-win/s2.ptx
```

The GPU scans preprocessed tokens for explicit device definitions. It skips
host function bodies, flattens namespace names and rejects duplicate function
names. This mode does not validate host logic, implement C++ name lookup or
resolve general template overloads. Missing vendor
headers cannot supply declarations or macros through this mode.

Supported kernel parameters additionally include signed and unsigned `long long` scalars
and `uint8_t*` or `uint16_t*` global pointers. Narrow loads promote to `int`.
A local pointer may alias a compatible global pointer plus an element offset.
Kernels can use `constexpr int` namespace constants, signed 64-bit
index arithmetic, unsigned 64-bit `std::size_t`, integer shifts, bitwise AND and OR, scalar casts and `+=`,
and `__half2float(__ushort_as_half(bits))`. Shared arrays and device helpers accept 64-bit
integers and `double`. The device parser recognises `int64_t`, `uint64_t`,
their `std::` spellings and `ll` or `ull` literals. Generated kernel invokers
accept 64-bit scalars. Parsed host launcher expressions retain their 32-bit limits.

For a `template<int N> __global__ void k(...)` definition the GPU indexes
literal launches such as `k<256><<<...>>>(...)` later in the same file.
It emits one `k$256` entry for that value, even for multiple call sites.
The launch is used to select the specialization only. Signed nonnegative
32-bit literals are supported. The same path accepts global pointer `+=`,
`>>=` loop updates and `rsqrtf` lowered to `rsqrt.approx.f32`. It does
not implement type parameters, arbitrary constant expressions or device
helper templates.

For bit conversions, `uint16_t` locals and helper returns truncate to the
low 16 bits and promote to `int` in expressions. The specific initialisation
pattern `uint32_t u; std::memcpy(&u, &x, 4);` copies the representation
of a 32-bit scalar into a register. General memory copies are unsupported.

With `--device-only`, a single `bool` parameter accepts literal launches
such as `k<true><<<...>>>(...)` and `k<false><<<...>>>(...)`. The GPU emits
`k$1` and `k$0` respectively. An `if constexpr (B)` condition must name the
template parameter directly. Use braces around nested control flow.
Device expressions accept functional casts to `int`, `unsigned`, `float`
and `double` and local declarations such as `const int i=int(x), j=i+1;`.

## Generated Driver API launches

For a single mixed file, combine `--emit-host` with `--device-only` or
`--device-entry=NAME`. This skips the source's host wrappers and generates
direct invokers. For the README example, use
`gpucc_generated::invoke_reverse_blocks(module, 4, 64, 0, stream, input, output)`
after loading the module in a current CUDA context. Literal template
specialisations such as `choose<4>` use `specialize_choose_4`. The header
cannot link external device maths functions. Omit extraction options
to translate supported host wrappers as well.

```powershell
.\build-win\gpucc.exe --emit-host -arch=sm_86 tests\ptx_kernels.cu -o build-win\kernels.hpp
```

Include `kernels.hpp` in a C++17 program linked with `CUDA::cuda_driver`. Without `-o`, the output is `<input>.launch.hpp`. Use one generated module per program because the header defines `gpucc_generated`. With a current CUDA context, load the embedded PTX once and reuse the module. For the sample, `input` and `output` are `CUdeviceptr` buffers of 256 integers each and `stream` is a `CUstream` in the same context.

```cpp
CUmodule module{};
CUresult status = gpucc_generated::load(&module);
if (status == CUDA_SUCCESS) {
    status = gpucc_generated::launch_reverse_async(module, output, input, 256, 64, stream);
    if (status == CUDA_SUCCESS) status = cuStreamSynchronize(stream);
    CUresult unload = cuModuleUnload(module);
    if (status == CUDA_SUCCESS) status = unload;
}
```

`launch_<wrapper>` takes the module and original parameters in order. `invoke_<kernel>(module, grid, block, bytes, stream, ...)` works even without a wrapper. Launches are asynchronous. Check `CUresult` and synchronize all submitted work before releasing resources, including earlier calls if a later launch fails.

For example, this wrapper launches the sample coordinate kernel over a 16 by 16 region.

```cuda
void plane(unsigned* output, int width) {
    const dim3 block(width, 4);
    dim3 grid((16 + block.x - 1) / block.x, 16 / block.y);
    coordinates<<<grid, block>>>(output);
}
```

Use a positive width that divides 16 for this unguarded kernel. In generated C++,
`gpucc_generated::Shape` represents a source `dim3`. For example,
`gpucc_generated::launch_cube(module, out, {2,2,2})` launches the sample 3D kernel.
Scalar dimensions still work. Launch arithmetic uses checked signed 32-bit values.
Division by zero, nonpositive axes, grid y/z over 65535, block z over 64 and blocks
over 1024 threads return `CUDA_ERROR_INVALID_VALUE`. The driver may impose tighter limits.

Static shared arrays remain limited to 48 KiB per block. Dynamic arrays require
an explicit byte count of at least four. When a request exceeds the function's
current dynamic limit, the generated launcher queries the current device's opt-in
limit and subtracts the function's actual static allocation. If the request fits,
it sets `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` to that ceiling for the
loaded function. This setting persists, while each launch reserves only its requested
bytes. Oversized requests fail without launching. Plain PTX users must configure
the attribute in their own driver code. See [the integration test](../tests/ptx_driver.cpp)
for context setup and result checks.

## Shared scalars and optional kernel arguments

In development builds, a static shared scalar such as `__shared__ int hit;`
reserves one element per block. A thread can assign or update it. Use
`__syncthreads()` before other threads read the result. Uninitialised
storage has no defined value. The declaration does not accept an initialiser.

Kernel parameters may have trailing defaults of integer literal `0` or,
for a pointer, `nullptr`. Generated C++ launch code supplies the omitted
values. Raw PTX still requires all arguments. A named global pointer can
be compared with `nullptr` on either side of `==` or `!=`.

A kernel can use `__syncthreads()` inside a branch when the condition
consists of these comparisons on unchanged kernel pointer arguments,
optionally joined by `&&` or `||`. The entire block receives the same
pointer values. This rule does not extend to loads through those pointers.
The compiler rejects direct barriers in loops, under unproven conditions
and following a possible kernel return. For example,

```cuda
if (done != nullptr || flag != nullptr) {
    __syncthreads();
    if (threadIdx.x == 0) __threadfence_system();
}
```

## Four-component vector transfers

Development builds support aligned global pointers to `float4`, `int4`
and `uint4`. Each index advances 16 bytes. A vector load or store uses
four 32-bit registers and preserves the bits of every lane. The caller
must provide a 16-byte aligned address. For example,

```cuda
__global__ void reverse_lanes(const float4* src, float4* dst) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 v = src[i];
    dst[i] = make_float4(v.w, v.z, v.y, v.x);
}
```

Use an initialised local vector for component reads. Whole-vector
assignment, the matching four-argument constructors and indexed reads
through an explicit same-type `const_cast` are supported. Component
stores, vector arithmetic, by-value parameters and vector arrays in
shared or local memory are outside this subset.

## Volatile pointers and memory fences

The development compiler accepts `volatile T*`, `const volatile T*` and
equivalent qualifiers after the element type. Use `*p` or `p[i]` to
access a value. Kernel pointer accesses emit `ld.volatile.global` or
`st.volatile.global`. Device helpers use generic addresses. Pointer
aliases and helper calls must preserve the pointee qualifiers. Volatile
scalars and passing volatile pointers to atomic operations are rejected.
An immediate cast such as `*(volatile unsigned*)p` adds qualifiers for
one access. The element type must stay the same. `*p += n` updates the
pointed-to value, whereas `p += n` advances the pointer.

| CUDA statement | PTX emitted |
| --- | --- |
| `__threadfence_block();` | `membar.cta;` |
| `__threadfence();` | `membar.gl;` |
| `__threadfence_system();` | `membar.sys;` |

The compiler emits these fences at the source statement. They do not
introduce a block rendezvous. The mapped-memory tests synchronise the
stream before reading the host buffer. They do not test concurrent host
polling or establish correctness for arbitrary synchronisation protocols.

## Atomic updates

Kernels and device helpers can apply `atomicAdd`, `atomicSub`, `atomicMin`, `atomicMax`,
`atomicAnd`, `atomicOr`, `atomicXor`, `atomicExch` and `atomicCAS` to writable
global or shared arrays of 32-bit signed or unsigned integers. The result
is the value before the update. Pass a pointer, `ptr + index` or
`&array[index]`. The compiler also accepts `atomicAdd` on float and double
and `atomicExch` on float. In strict mode, global float addition is
rejected because that operation can flush subnormal values to zero.
Strict mode applies the same restriction to generic float pointers in helpers.
Unsigned 64-bit integers support all the integer operations above except
`atomicSub`. Signed 64-bit integers support `atomicMin` and `atomicMax`.
A helper can receive either global or shared pointers. Local arrays cannot
be atomic targets. As a precaution the compiler rejects any local array passed
to a helper that can reach an atomic call, even through another helper.
Integer `min` and `max` require two
arguments of the same 32-bit type.

## Floating-point verification

Use `--fp-strict` for the supported CUDA binary32 and binary64 operations. The emitter
uses explicit round-to-nearest-even addition, subtraction, multiplication,
division and square root, without FTZ. It keeps a multiply followed by an
addition separate. Use `fmaf` or `fma` to request one rounding. The optional
`--fp-contract=fast` contracts a direct product in a compound addition and
conflicts with strict mode. Approximate rsqrtf, expf, __expf, logf and tanhf
are rejected in strict mode. The separate `--external-math` integration
requires either `--device-only` or named device entries and is incompatible
with strict mode. Each PTX module declares only the maths functions it
calls. Supply device implementations for those symbols when linking.
For example, a kernel calling only `tanhf` needs just `gpucc_math_tanhf`.
A neighbouring module in the same batch can use `--external-math` without
requiring any maths library if its generated code has no such calls.
For a double-precision `exp` call the consuming module must supply
`gpucc_math_exp` with a 64-bit parameter and result. The Strata bridge
generates this wrapper. Device code also accepts casts to `int64_t`,
`int32_t` and `uint32_t`, a global pointer as the condition of `?:`,
and numeric `+=`, `-=`, `*=` and `/=` on indexed elements. These
read-modify-write operations are non-atomic.

Run `ctest --test-dir build-win -R strict_ -V`. On each available GPU the
test compares 65,536 triples per precision across seven binary32 outputs and nine binary64 outputs against
NVCC with `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`.
Win64 tests compare five arithmetic expressions from GPU-compiled C and
C++ with MSVC `/fp:strict` for binary32 and binary64. Tests include
signed zeros, subnormals, infinities and NaNs and compare the actual bits.

These checks cover execution results for those inputs. They do not promise
identical object files, correctly rounded transcendental functions, every
NaN payload on every architecture, floating-point exception flags, or
runtime changes to rounding direction.

### Rounding CUDA constants

The GPU lexer rounds C, C++ and CUDA decimal and hexadecimal literals
directly to the selected precision, ties to even. This also applies at
the subnormal boundary. Short decimals with exactly representable operands
use one rounded multiply or divide. Other inputs use integer arithmetic
with a guard against losing trailing nonzero digits. Each token is
classified independently, before per-function code generation.

In our CUDA 13.5 build, NVCC evaluated `1.000000059604644775390626f`
as binary32 `0x3f800000`. The exact value lies just above the midpoint,
so direct rounding gives `0x3f800001`. For comparison builds, use
`--fp-strict --fp-literals=nvcc` to round decimal float literals via
binary64. Hexadecimal literals still round directly. CTest compares ten
constants against fixed IEEE bit patterns in strict mode and against
the installed NVCC in compatibility mode. Other toolchains may differ.

### BF16 unpacking and block reductions

The device compiler recognises the scalar unpacking idiom
`float x; std::memcpy(&x, &u, 4);` for a 32-bit integer bit pattern.
Shifting a BF16 payload into the upper half of `u` before the copy preserves
the bits without a numeric conversion. This support is limited to the
recognised form. The barrier analysis also accepts uniform halving loops
with `i >>= 1` in the supported reduction pattern.
