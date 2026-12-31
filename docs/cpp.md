# C++ compilation modes

Choose the backend explicitly when a program depends on vendor headers or a
native C++ ABI. The default GPU path and the optional host path both accept
one C++ source. Failure in one path never starts the other.

CMake copies the bundled headers to `gpucc-include` in the build tree.
Keep that directory alongside the executable when moving a single-config
build. With multi-config generators it can sit one directory above the
executable. Set `GPUCC_INCLUDE_DIR` to override the header root explicitly.

| Option | Translation | Typical use |
| --- | --- | --- |
| `--cxx-backend=gpu` (default) | GPU C++ subset and Arch D | Public multiple and virtual bases, scalar header templates, C linkage interop |
| `--cxx-backend=host` | MSVC `cl.exe` on Windows or `c++` on Linux | Full installed STL, virtual and multiple inheritance, native C++ exceptions and templates |

For the host backend, use an x64 MSVC developer shell on Windows or make
`c++` available on PATH on Linux. Headers come from the host toolchain and
your include paths. There is no header allowlist or GPU header substitution.
The selected compiler and its library version determine language and header
availability. This mode uses the CPU for the entire translation unit and
does not initialize CUDA. It defaults to C++20 and accepts `-std=c++17`,
`-std=c++20` and `-std=c++23` (MSVC `/std:c++latest` for C++23).
MSVC uses `/EHsc /MT /O2`. Match the runtime library when linking other
objects. Use `-I`, `-D`, `-include`, `-c`, `-o` and direct object/library
inputs. This mode does not pass arbitrary compiler switches through.
It stages outputs beside the destination and publishes them on success.

```powershell
.\build-win\gpucc.exe --cxx-backend=host -std=c++20 tests\cpp_vendor.cpp -o build-win\vendor.exe
.\build-win\vendor.exe
$LASTEXITCODE  # 42
.\build-win\gpucc.exe --cxx-backend=host -std=c++23 -c tests\cpp_headers.cpp -o build-win\headers.obj
```

The [native example](../tests/cpp_vendor.cpp) uses a virtual diamond hierarchy,
RTTI, ranges, smart pointers and a vector of owning objects. The
[header smoke test](../tests/cpp_headers.cpp) includes 103 standard headers.

### Experimental GPU C++ subset

Use `.cpp`, `.cc` or `.cxx` sources with Arch D. Pass `-c --outdir <dir>`
to compile multiple sources in parallel. Each wave accepts up to 96 inputs.
After preprocessing and lexing, GPU warps index candidate template IDs.
For a free function template with one or two type parameters, the GPU can
parse independent bodies for `int`, `unsigned`, `float` and `double` concurrently.
Two type parameters reserve 16 workers, covering every ordered pair.
Each declaration has a contiguous range of workers. The ordered parser
locates that range once and uses both type codes to select a result.
The ordered parser still checks signatures and overloads. It reuses a body
only when the source position, parameter and specialisation match and the
body needs no shared state. Calls such as `twice<T>(x)` resolve the enclosing
type parameter in declaration order. When a wave cannot fit all speculative
workers in the 256-parser budget, it skips speculative template parsing.
`GPUCC_TRACE=1` reports both the worker count and the number of bodies reused.
For each translation unit with at least 64 tokens, the index also marks
outer closing braces. Up to 256 GPU blocks per wave parse independent free
functions across files. Each file reserves one parser before splitting
larger files with the remaining budget. The compiler verifies that
names are distinct and no shared helpers are needed. If the split cannot
be validated, the GPU reprocesses only that file in declaration order.
This can cost extra time on dependent calls. `GPUCC_TRACE=1` reports the
number of parser blocks used for the accepted output. Parallel copies
assemble the lowered C buffers in device memory.
The GPU re-lexes that buffer and runs the existing structural index, IR and
native object backend. No host C++ compiler is invoked to translate the input.

For ordered lookup the GPU parser keeps a bitmap of function declarations
per name bucket. It uses the identifier hashes computed during lexing to
skip unrelated declarations. Candidates are visited in declaration order
and compared by spelling, scope and signature. A discarded template
specialisation also releases its entry in the bitmap.

```powershell
.\build-win\gpucc.exe -c tests\cpp_subset.cpp -o build-win\subset.obj
dumpbin /symbols build-win\subset.obj
ctest --test-dir build-win -R cpp_subset -V
```

```cpp
namespace math {
    template<class T> T larger(T a, T b) { return a > b ? a : b; }
    constexpr int square(int n) { return n * n; }
}
int main() {
    constexpr int base = math::square(6);
    int result = base;
    int& alias = result;
    alias += math::larger(3, 6);
    return result;
}
```

- Define names before use. Named nested namespaces, `bool`, `int`, `unsigned`,
  `float`, `double`, `void` results, initialized locals and overloads are
  supported. Numeric conversions apply to initialization, assignments, calls,
  arithmetic, conditional expressions and returns. Overload selection compares
  each argument, preferring exact matches, then promotions, then conversions.
  Ties with no unique best candidate are rejected. Mutable scalar references
  require an exact writable lvalue. A const reference can bind a converted value.
- Typed pointers support `&`, `*`, `[]`, `->`, `nullptr`, pointer offsets,
  differences, comparisons and prefix/postfix updates. Keep pointee qualifiers
  when passing addresses. Use `void*` to hold an object address without dereferencing
  it. Declarators allow up to four stars. For function pointers use
  `int (*fn)(int)` in a parameter or local declaration, or define a global
  `using` or `typedef` alias. Assign a matching free function, optionally
  with `&`, then call `fn(x)` or `(*fn)(x)`. An explicit signature selects
  an overload. Member pointers and arbitrary nested declarators are excluded.
- One- and two-dimensional fixed arrays work at file and block scope. The outer
  bound can be inferred from a brace list. Use nested lists for matrix rows.
  Arrays decay to pointers for calls. A matrix parameter such as `int a[][3]`
  requires matching column counts. `sizeof` retains the extent of an actual
  array. The initial subset represents sizes as 32-bit unsigned values and
  pointer differences as 32-bit signed values. Array dimensions must be
  constant with at most 65536 elements in total. The caller is responsible
  for bounds and pointer lifetime. File-scope arrays have internal linkage.
  See [the memory and conversion sample](../tests/cpp_memory.cpp).
- Control flow includes scoped blocks, `if/else`, `for`, `while`, `do/while`,
  `switch` with integer constant cases, `break`, `continue` and early returns.
  Put case-local declarations in braces. Non-void functions need a return on
  all paths. Use a final return when the compiler cannot prove this for a loop
  or switch. Conditions support `!`, short-circuit `&&` and `||`, comparisons
  and `?:`. Compound arithmetic assignments work as statements or loop updates.
  See [the floating-point and loop sample](../tests/cpp_flow.cpp).
- Use public `struct` or `class` aggregates with scalar or pointer fields before inline
  methods. Initialize all fields in order with braces. Methods receive an
  implicit object pointer. Const methods cannot modify fields.
- Scalar `constexpr` variables are evaluated on the GPU. Floating constants
  must be finite. A `constexpr` function takes value parameters and has one
  return expression. Function templates with one or two type parameters are instantiated eagerly
  for int, unsigned, float and double. Floating specializations
  that need integer remainder are omitted. Calls can specify a type explicitly.
- `main` and `extern "C"` keep their link names. Other functions use private
  `gcpp_` spelling for namespace, owner, name, specialization and parameter
  types. Use C linkage for portable interop. Vendor class layouts,
  native exception interoperability,
  `long double` and general C++ syntax are outside this subset.

### Windows C++ linkage and RTTI

Declare a free function before calling it. Ordinary prototypes can precede
the definition or refer to another GPUCC translation unit. Matching
declarations share one overload slot. Parameter names are optional, and
return types, linkage and `noexcept` must agree. Exceptions may not escape
a function called through a forward declaration. Template and member
functions still require definitions in place. The program entry point
accepts `int main()` or `int main(int argc, char** argv)`.

On Windows, use `--msvc-free-functions` with the GPU backend to apply MSVC
decoration to ordinary external free functions in an unmodified source
file. This leaves `main`, C linkage, static, inline, constexpr and template
functions on their existing paths. The flag provides a limited interface
for primitive signatures, not a general MSVC class ABI.

The explicit `extern "C++"` spelling on Windows selects the MSVC x64
symbol spelling for free functions with primitive return values and
primitive, pointer or scalar lvalue reference parameters. This path
uses the existing Win64 calling convention and COFF emitter. Overloads,
repeated pointer types and named nested namespaces are exercised by the
[export test](../tests/cpp_msvc.cpp) and its [MSVC caller](../tests/cpp_msvc_host.cpp).
Keep exceptions inside the translation unit. No C++ class values, member
exports, callbacks or template exports are supported at this boundary.

Use `dynamic_cast<T*>(p)` for a public base conversion, a checked downcast
or a cross-cast. Polymorphic sources also support `dynamic_cast<void*>(p)`.
Null pointers and failed runtime checks return null. Const cannot be removed.
Compare `typeid(object)` with `typeid(Class)` or another object using `==`
or `!=`. Use valid live objects. The underlying tags are private to one
translation unit. Reference casts, `std::type_info` objects, `bad_typeid`
and `bad_cast` are unsupported.

### Type aliases and fixed-width integers

The GPU backend accepts namespace-scope `using` and `typedef` for supported
scalar types, pointers and function pointers. An alias shares the underlying
type's overload identity and MSVC decoration. Unqualified lookup walks
enclosing namespaces. Use fully named paths such as `strata::quant::Offset`
to select a nested alias. Each translation unit has 32 alias slots.

The bundled `<cstdint>` and `<cstddef>` supply signed and unsigned 8-, 16-,
32- and 64-bit types (`int64_t`, `uint64_t`, `intptr_t`, `uintptr_t`, `size_t`,
`ptrdiff_t`) in `std` and the global namespace. The 8- and 16-bit types promote
to `int` in arithmetic; 64-bit integers (`long long`, `unsigned long long`)
support 64-bit literals, `constexpr` evaluation, shifts up to 63 bits, and
Win64 MSVC `_J`/`_K` name decoration. Both scoped (`enum class`/`enum struct`)
and unscoped `enum` declarations are supported, including 64-bit underlying
types. Plain `char` remains distinct from `signed char`. Top-level const
aliases and alias templates are outside this subset. Each translation unit has
64 alias slots. A pointer to const data is supported, for example
`using Words = const std::uint32_t*;`.

Function parameters can point to fixed-width rows of scalars, for
example `const int8_t (*table)[5]`. The row width determines both the
address stride and the decorated Win64 parameter type. This syntax is
limited to parameters. Scalar template workers and numeric containers
still use the original int, unsigned, float and double specialisations.

### Scalar range algorithms

The bundled `<algorithm>` supports `std::min(a,b)`, `std::max(a,b)` and
`std::clamp(x,lo,hi)` for matching scalar template arguments. These overloads
return values. Reference binding, custom comparators and initializer lists
are outside this subset. Supply ordered bounds to `clamp`.

### Templates and virtual calls

Class templates accept one or two type parameters. The device scans the
remaining tokens for explicit uses, then emits each distinct layout in
declaration order. Use concrete spellings such as `Scale<double>`. For
previously declared plain records, store a pointer or accept a reference.
The [template test](../tests/cpp_templates.cpp) uses `Reader<Number,double>`
and a callable `Scale`. Class template argument deduction, partial
specializations, parameter packs, dependent lookup and general nested
template-ids are unsupported. Unused class bodies receive only a structural
scan. Function templates specialize over the four numeric types above.
Alternatively use one `int` or `bool` non-type parameter, for example
`template<int N> int tile(int x) { return x/N; }` called as `tile<32>(x)`.
Use a nonnegative integer literal below 2^29 or a boolean literal.
Functions and classes also accept a type followed by an explicit `int`
or `bool`, for example `template<class T, int N> T scale(T x) { return x*N; }`
and `scale<float,4>(x)`. The mixed form reserves eight bits for the type,
so its integer must be in [0, 2097151]. Expressions and defaults remain
unsupported.

The bundled `<functional>` defines `plus`, `minus`, `multiplies`, `less`,
`greater` and `equal_to` for named scalar functors. `<optional>` supports
default and scalar construction, `has_value`, `value_or`, `reset` and
standalone `emplace`. It stores a scalar and an engagement flag. Its private
layout and emplace return type differ from vendor implementations.

The `<memory>` subset provides single-object `std::unique_ptr<T>` for
scalar allocations. Use default or pointer construction, move construction,
`get`, `release` and `reset`. Copying is rejected. Array specializations,
custom deleters, `make_unique` and overloaded dereference are unsupported.

For virtual calls, declare a public method before use. The GPU generates
a dispatcher per method in the translation unit and records the active
type and object address in each polymorphic subobject. Pure methods,
`override`, final classes and inline or defaulted virtual destructors are
supported. A qualified call like `obj->Base::read()` bypasses dispatch.
Only delete through a base with a virtual destructor. Supply explicit
copy and move operations for polymorphic values. Throwing virtual methods,
covariant return types, repeated nonvirtual polymorphic bases and
cross-translation-unit dispatch are unsupported. See the
[dispatch test](../tests/cpp_dispatch.cpp).

#### Heap allocation and standard library subset

The GPU lowers supported C++ operations to C and emits the required helpers
for each translation unit. The resulting host program uses the CRT heap.
Use `new T(value)`, `new T[n]()`, `delete` and `delete[]` for numeric types
(`int`, `unsigned`, `float`, `double`). Plain aggregates support default or
empty initialization. Pair each allocation with the matching delete.
`new (std::nothrow)` returns null on allocation failure. Ordinary allocation
failure aborts the program. See the exception rules for `at()` below. Counts are limited to
2,147,483,647. `<cstdlib>` supports `std::malloc`, `calloc`, `realloc` and
`free` with explicit `static_cast<T*>` from `void*`.

The GPU frontend reads C++ definitions from included files using the same
grammar as the source file. In addition to built-ins, the bundled headers
provide the following functions as source code.

- `<iterator>` provides distance, next, prev and advance for scalar pointer
  iterators. The mutating advance takes a reference to a pointer.
- `<numeric>` provides inner_product, partial_sum and adjacent_difference.
- `<algorithm>` provides replace, reverse_copy, equal and is_sorted.
- `<bit>` provides 32-bit unsigned popcount, bit_width, bit_floor, bit_ceil,
  countl_zero, countl_one, countr_zero, countr_one, has_single_bit, rotl and
  rotr. Use representable results for bit_ceil. The last three also work
  in scalar constant expressions. Integral expressions support complement,
  AND, OR, XOR and shifts. Constant shift counts must be in [0, 31].

The range templates specialize for int, unsigned, float and double with
matching element types. They use raw pointers and the default operation.
The compiler does not implement arbitrary vendor headers, standard-library
ABI compatibility or general iterator concepts. See the [header composition
test](../tests/cpp_ranges.cpp) and [callback example](../tests/cpp_library.cpp).

- Local `std::vector<T>` and `std::array<T,N>` support the numeric types
  above, brace lists, subscripting, `at`, `size`, `empty`, `data`, `front`,
  `back`, `begin` and `end`. Arrays support `fill` and 1 through 65536
  elements. Vectors add size/value construction, `reserve`, `capacity`,
  `resize`, `push_back`, `pop_back` and `clear`.
- Local `std::string` supports narrow C strings, `c_str`, `length`,
  `append`, `+=` and vector-style access and mutation. C string inputs end
  at the first NUL. Character literals are limited to ASCII.
- Use range-based loops over named local containers or one-dimensional
  arrays. Vector and string storage is released on scope exit, including
  early returns and loop jumps. Nested containers and copying numeric containers or strings are unsupported.
- Use matching numeric pointer ranges with `std::sort` (optional binary
  bool comparator), `reverse`, `copy`, unary `transform`, `find`, `fill`,
  `iota` and `accumulate`. Search operations include `count`, `min_element`,
  `max_element`, `lower_bound`, `upper_bound` and `binary_search`. Pass a
  sorted range to the last three. Use `cbegin()` and `cend()` for read-only
  iterators. Scalar `min`, `max` and `swap` are also available.
- A local `std::pair<int, double> p{1, 2.5};` or
  `auto p = std::make_pair(1, 2.5);` exposes `first` and `second`.
  Both elements must be numeric.
- Numeric vectors support single-element `insert` and single or range
  `erase`. Save the returned iterator when a modification moves elements.
  Use `std::unique`, `remove` and `remove_if` with range erase to shrink
  a vector. Predicates for `all_of`, `any_of`, `none_of`, `find_if`,
  `count_if` and `remove_if` are non-throwing functions of type `bool(T)`.
  Non-capturing lambdas (`[](params) { ... }` and `[](params) -> Ret { ... }`)
  lower to static C functions and work with `auto`, function pointers,
  immediate invocations (IIFE) and STL algorithm callbacks.

#### Object lifetime and exceptions

Define public inline constructors and a parameterless destructor after the
fields. Constructors can be overloaded and use member initializer lists.
The compiler initializes fields in declaration order and destroys completed
local objects in reverse order on scope exit, loop jumps, return and exception
propagation. A failed constructor leaves its object unconstructed.

One-dimensional local arrays and `std::array<T, N>` can contain these
objects. Supply a constant extent and either a default constructor or
braced constructor arguments for each element. Use subscripts, references
in range loops, or the fixed container's front/back and pointer iterators.
Object arrays support `at` but not `fill`. Use `new T(args)` or
`new T[n]` with a default constructor for dynamic arrays. Keep the new
expression as a complete initializer, assignment RHS or return expression.
Use matching `delete` or `delete[]`. On construction failure the compiler
destroys the completed prefix in reverse order and releases dynamic storage.
Declare public bases before use. The GPU path supports multiple bases,
including virtual diamonds. The most-derived constructor initializes shared
virtual bases once before nonvirtual direct bases. Exception cleanup destroys
completed bases in reverse order. Pointers, references and catch parameters
adjust to the selected subobject. Use explicit qualification such as
`obj.Left::value` to distinguish names. See [the diamond test](../tests/cpp_diamond.cpp).

The private layout reserves backing storage for virtual bases even in embedded
intermediate objects. Only the complete object's virtual storage is live.
The limit is eight nonvirtual direct plus distinct reachable virtual bases
combined, and 1 MiB per record. Mixed direct and virtual occurrences of the
same immediate base type are rejected. Avoid passing class layouts across
toolchain boundaries. Supply explicit copy and move constructors for managed
derived types. Use inline `T(const T&)` and `T(T&&) noexcept` for
copy and move construction. A named rvalue reference is an lvalue inside
its function. Use `std::move(x)` to select the move overload.

Local `std::vector<T>` also accepts records. Use default, size, copy or move
construction, `reserve`, `resize`, `push_back`, `emplace_back`, `pop_back` and
`clear`. Use these modifiers as standalone statements. Element access,
size, capacity, pointer iterators and reference loops are supported. During
growth, new elements are constructed before transferring the old range.
Relocation prefers a declared nonthrowing move or uses an available copy.
When a copy fails, completed elements in the new allocation are destroyed
and the old vector is preserved. A throwing move without a copy can leave
earlier elements moved from. See [GPU class tests](../tests/cpp_classes.cpp).

Use the host backend for general access control, virtual dispatch, nested
nontrivial members, copy/move assignment operators, allocator customization,
multidimensional nontrivial arrays or other vendor STL operations.

Use `try`, `throw value;`, typed `catch`, `catch (...)` and `throw;`.
Numeric exceptions match by value or const reference. Public records support
handlers by value or reference, including public base references.
Named objects use the applicable copy or move constructor when declared. Prefer throwing a directly constructed exception and catching
by reference. Rethrowing preserves the exception object and its mutations.

The built-in `<exception>` and `<stdexcept>` subset accepts direct throws
of `std::exception`, `runtime_error`, `logic_error`, `invalid_argument`,
`out_of_range`, `domain_error`, `length_error`, `range_error`,
`overflow_error` and `underflow_error`. Message constructors copy a
narrow C string. Catch the matching type or its standard base by const
reference and use `what()`.
A direct `at()` used as a statement, initializer, assignment operand or
return value raises `std::out_of_range` on a bad index. For nested expressions
and loop headers, move the access into a local initializer first. The inline
bounds check in those contexts still aborts on failure.

A private function that propagates an exception receives an internal error
parameter. Call it in a standalone statement or as a complete initializer,
assignment RHS or return expression. Use a temporary before combining its
result with another expression. Such functions cannot be callbacks.
An exception leaving a destructor, `main` or an `extern "C"` entry point
aborts the process. There is no native MSVC exception unwinding.
See the [lifetime example](../tests/cpp_lifetime.cpp) and
[object array, exception and algorithm tests](../tests/cpp_objects.cpp).

- Per input limits include 256 function definitions after specialization,
  8 parameters per function, 64 local names, 32 aggregates of up to 16 fields,
  4095 expression nodes, 128 derived pointer types, 128 active case labels,
  depth 16 and 256 KiB of lowered text. Errors report
  preprocessed token positions. See [the interop sample](../tests/cpp_subset.cpp).

For a complete example using mixed array types, an integer-to-double conversion
and pointer increments, save this as `ptr_demo.cpp` and build it with
`gpucc ptr_demo.cpp -o ptr_demo.exe` in the Windows developer shell. It exits with 42.

```cpp
double dot(const double* x, const int* y, int n) {
    double sum = 0;
    for (int i=0; i<n; ++i) sum += *x++ * *y++;
    return sum;
}
double plus_one(const double& x) { return x + 1; }
int main() {
    double x[] = {2.0, 3.0, 4.0};
    int y[3] = {1, 3, 6};
    const double& delta = 6;
    return dot(x, y, 3) + plus_one(2) + delta - 2;
}
```
