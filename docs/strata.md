# Building Strata on Windows with gpucc

The integration compiles the ten C sources of Strata's bundled Zstd
decoder to AMD64 COFF on the GPU. Strata still owns the static library,
its consumers and the final link. Optional switches select S2, weighted
RMSNorm, Hy4 and NCX kernels for GPU compilation.
The switch is per build directory. It never modifies the Strata checkout,
compiler registration or global environment.

## Run the Hy4 embedding kernel directly

Use a matching Strata checkout with the original `hy4_kernels.hip.h` and
`hy4_gpu.h`. From an existing Windows build configured with testing enabled:

```powershell
cmake -S . -B build-win -DGPUCC_HY4_RUN=C:/Dev/g246/engine/src/hy4flash/run
cmake --build build-win --target hy4_embed_check -j1
```

Use `hy4_embed_86_check` or `hy4_embed_120_check` for one GPU.
GPUCC extracts `k_embed_hc` and its half conversion helper directly from
the header alongside `k_hyb_pack`, `k_f2h` and `k_add_f2h`. The tests
check the packed layout, half rounding and the in-place sum. The CUDA
driver runs the embedding PTX with 64 and 257 threads
per block. The host checks four output streams, repeated token IDs, byte
sign extension, scaling and a trailing guard region. This standalone check
does not replace Hy4's host compilation in a unified Strata build.

## Check the nonfinite logits kernel separately

From the compiler repository in VS x64 Developer PowerShell, use the
single-configuration Windows build with tests enabled. GPUCC resolves
`kNonfiniteBlocks` from the included header. The reference driver gets
its expected block count independently from CMake. Both requested devices
must be visible, or run only the command for the available architecture.

```powershell
cmake --build build-win --target gpucc strata_nonfinite -j1
if ($LASTEXITCODE) { throw 'Build failed' }
Push-Location build-win
try {
    foreach ($sm in 86,120) {
        cmake -Dengine=C:/Dev/g246/engine "-Dsm=$sm" -P ../tests/strata_nonfinite.cmake
        if ($LASTEXITCODE) { throw "Nonfinite check failed on SM $sm" }
    }
} finally { Pop-Location }
```

This checks five row lengths including partial and empty slices. It leaves
the engine build unchanged.

## Use GPUCC for nonfinite detection in Strata

With a build of GPUCC that supports block votes and named header constants,
add `-DGPUCC_STRATA_NONFINITE=ON` to the unified configuration below.
The hook replaces the definition of `logits_nonfinite_kernel` in a build-local
copy of `verify_kernels.cu`. Strata keeps its `logits_nonfinite_rows` entry
point, grid, stream and error checks. GPUCC emits the selected PTX body.
NVCC builds the launch registration, remaining kernels and inline PTX wrapper.

```powershell
cmake --build build-win/strata-unified --target gpucc_nonfinite_check -j1
```

The check calls the engine function on a non-default stream and compares
all flags with both the original NVCC kernel and CPU exponent-bit checks.
It runs on each visible SM 86 or 120 device and fails if neither is visible.
For this group the generated files live in `gpucc-entries/nonfinite.*`.
Reconfigure with `-DGPUCC_STRATA_NONFINITE=OFF` to restore the original
translation unit. The source checkout is untouched.

## Build the decoder and check the real reader

Use VS 2022 x64 Developer PowerShell with CMake 3.31, Ninja and CUDA 13.5
on PATH. Start in the repository or the extracted Windows v0.2.5 ZIP.
For a ZIP, skip both compiler build commands and set
`$compiler = (Resolve-Path bin/gpucc.exe).Path.Replace('\','/')` instead.
Keep the matching bin, include, scripts and tests directories together.
Set `$engine` to the engine directory of your local Strata checkout.
Use a fresh build directory for each source checkout and configuration.

```powershell
cmake --preset win-cuda
cmake --build build-win -j1
$engine = 'C:/Dev/u20/engine'
$compiler = (Resolve-Path build-win/gpucc.exe).Path.Replace('\','/')
$hook = (Resolve-Path scripts/StrataGPUCC.cmake).Path.Replace('\','/')
$flags = @('-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
           '-DCMAKE_CUDA_ARCHITECTURES=86-real;120-real',
           "-DGPUCC_EXECUTABLE=$compiler")
cmake -S $engine -B build-win/strata-unified @flags `
  "-DCMAKE_PROJECT_strata_INCLUDE=$hook" `
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF `
  -DSTRATA_UNIFIED_FAMILIES=ON -DSTRATA_GEOMETRY=flash_next -DSTRATA_PORTABLE=ON
cmake --build build-win/strata-unified --target gpucc_strata_check -j1
```

The check links the checkout's `strata_reader.cpp` with `strata_zstd_dec.lib`.
It creates a small synthetic file in the build's `gpucc-zstd` directory,
opens it with `StrataFileReader` and checks every byte of the decoded JSON.
Expected output is `StrataFileReader manifest matched 2112 bytes`.
This checks the decoder and reader boundary. Model loading and inference
require separate validation. To build the unified executable, select
`--target strata` in the same build directory.

## Use gpucc S2 kernels in the unified engine

With the unified build configured above and both GPUs visible, run

```powershell
cmake -S "$engine" -B build-win/strata-unified -DGPUCC_STRATA_S2=ON
cmake --build build-win/strata-unified --target gpucc_strata_s2_check -j1
cmake --build build-win/strata-unified --target gpucc_strata_s2_parity -j1
cmake --build build-win/strata-unified --target strata -j2
```

The first check executes PTX on both architectures, compares against CPU
results and checks guard regions. Use `gpucc_strata_s2_sm86` or
`gpucc_strata_s2_sm120` for a single GPU. The parity target runs the
checkout's `dequant_s2_parity` and `s2_gemv_parity` self-tests on the
default visible GPU, linked against the same bridge used by the engine.

With the switch on, the hook removes `dequant_s2.cu` and `s2_gemv.cu` from
the NVCC source list of `strata_kernels`. It compiles their device code
with gpucc, embeds four PTX modules and links a small MSVC-compiled
[Driver API bridge](../scripts/strata_s2.cpp) for the two public functions.
The bridge requires SM 86 or SM 120, loads and unloads the selected module
per synchronous call and adds launch overhead. Recheck the signatures,
launch geometry and behavior when upgrading Strata. Other kernels,
including optimized S2 variants, retain their original toolchain.
Reconfigure with `-DGPUCC_STRATA_S2=OFF` to restore the original S2 path.

## Use gpucc weighted RMSNorm

Enable this option separately or alongside S2 in the unified build.

```powershell
cmake -S "$engine" -B build-win/strata-unified -DGPUCC_STRATA_NORM=ON
cmake --build build-win/strata-unified --target gpucc_strata_norm_check -j1
cmake --build build-win/strata-unified --target strata -j2
```

The hook replaces the NVCC object for `native_gr_norm.cu` with the
[gpucc launch bridge](../scripts/strata_norm.cpp) and embedded PTX.
The bridge selects 256 threads below 1024 columns and 1024 otherwise.
It caches CUDA library handles for process lifetime, resolves the function
in the current context and enqueues work on the supplied stream without
an explicit wait. First use includes PTX JIT overhead. The check exercises
both launch sizes on every visible GPU, including nonblocking streams and
multiple tokens. Only SM 86 and SM 120 are supported. The check uses a
double-precision CPU reference with absolute tolerance 0.00002.
It does not measure model quality, throughput or CUDA graph capture.

## Build standalone Hy4

Reuse the variables above. The standalone project name differs from the
unified engine project, so use the corresponding CMake hook name.

```powershell
cmake -S "$engine/src/hy4flash/run" -B build-win/strata-hy4 @flags `
  "-DCMAKE_PROJECT_strata_hy4_INCLUDE=$hook"
cmake --build build-win/strata-hy4 --target gpucc_strata_check -j1
cmake --build build-win/strata-hy4 --target strata-hy4 -j2
.\build-win\strata-hy4\strata-hy4.exe --version
```

## Integrate the four Hy4 header kernels into the unified build

Use a compiler built with direct `.hip.h` extraction support (newer than
v0.2.3). In the unified build described below, enable both options:

```powershell
cmake -S $engine -B build-win/strata-unified -DGPUCC_STRATA_ENTRIES=ON -DGPUCC_STRATA_HY4_EMBED=ON
cmake --build build-win/strata-unified --target gpucc_entries_86_check gpucc_entries_120_check -j1
```

The extra job compiles the original header with strict floating-point
options. The hook mirrors the run headers in the build tree so that
quoted includes in the generated Hy4 host source all reach the same
replacement header. The existing launch sites retain their stream and
grid arguments. The two checks compare the inline PTX against NVCC on
the selected device. Build `strata` to link the engine. Set
`GPUCC_STRATA_HY4_EMBED=OFF` to restore the original header path.

## Compile selected kernels from mixed Hy4 and NCX files

Use the unified CUDA build with the real SM 120a NCX target, uv and
Python 3.10 or later. Keep the same settings as above and add
`-DGPUCC_STRATA_ENTRIES=ON` at configure time. Build `strata` to use the
new objects. Each test selects a visible GPU matching its architecture
and fails if no matching card is available.

```powershell
cmake --build build-win/strata-unified --target gpucc_entries_86_check
cmake --build build-win/strata-unified --target gpucc_entries_120_check
```

The hook passes the original `hy4_main.hip.cpp` and `ncx_sm120.cu` to
gpucc with repeated `--device-entry=NAME` options. The GPU searches
128 blocks of 128 threads per translation unit and emits one PTX slice
per selected function. Named mode accepts up to 64 distinct non-template
kernels and explicitly selected device helpers in total in development
builds (16 in v0.2.4).
It skips unselected definitions and does not validate the entire file.

Hy4 uses the architecture probe and top-64 log probabilities. NCX uses
the five BF16 conversion, scaling and activation kernels. The bridge
checks signatures, maps PTX arguments to inline assembly operands and
keeps generated files under `gpucc-entries` in the build directory.
NVCC builds separate kernel objects, registers launches and compiles
the remaining source, including attention templates and header kernels.
The first build still compiles those large files. When only a selected
body changes, unchanged host source and declarations keep their timestamps
so Ninja can reuse the expensive objects. Header or signature changes
can still require a full rebuild. The bridge uses `--external-math` to
call CUDA device functions for expf, __expf, logf and tanhf. NVCC supplies
these functions and builds the independent reference from the original
kernel bodies. Both entry checks compare the output bytes, including
top-64 indices, half-precision probabilities and BF16 conversions.

With both S2 and RMSNorm enabled, build `gpucc_strata_bitexact_check`.
It compares the production launch bridges against NVCC using the same
inputs and devices, with contraction and flush-to-zero disabled, and
precise division and square root. The test compiles the original sources
via separate includes to avoid inheriting Strata's per-file fast maths
option for RMSNorm. This is a different reference from an unmodified
fast-maths build. An explicit rsqrtf remains approximate. Passing these
fixtures does not establish reproducibility for arbitrary model inputs.

## Boundaries

- Only use a Release Ninja configuration with the bundled decoder and
  `ZSTD_DISABLE_ASM=1`. The hook checks the source list and target options.
  It skips C++ and CUDA-only option expressions. Do not rely on custom
  per-source flags, global C flags or instrumentation being forwarded.
- One invocation processes the ten decoder files together. A separate
  batch per SM processes S2 and RMSNorm in one `--next` invocation.
  The enabled GDN, GR, elementwise, Hy4 and NCX groups share a single additional CUDA
  context. GDN and GR enter the same parallel device batch when their
  flags and include directories match. Elementwise, Hy4 and NCX use separate jobs
  within that process by default. With a compiler supporting both
  `--next-unit` and `--per-unit-math`, set `-DGPUCC_STRATA_BATCH_UNITS=ON`
  to combine GDN, GR, elementwise and nonfinite checks when the target
  and preprocessor settings match. Each source keeps its own kernels,
  helpers and math mode. The nonfinite module retains `--fp-strict`
  even when its neighbours use `--external-math`. Leave this off with v0.2.3.
  An edit to one group regenerates the enabled set.
  The bridge validates all wrappers before writing files and preserves
  timestamps for identical outputs to avoid redundant NVCC builds.
  A one-job Ninja pool
  limits concurrent gpucc processes. Changing one input rebuilds its
  batch. A gpucc failure fails the build.
- To return to the ordinary toolchain, configure a clean build directory
  without either project include flag.
- The bundled STL and PTX subsets cannot yet compile the entire Strata
  engine on the GPU. No native compiler fallback runs inside gpucc.

## Gated DeltaNet preprocessing

Add `-DGPUCC_STRATA_GDN=ON` to the unified configuration. This setting
is independent of `GPUCC_STRATA_ENTRIES`. GPUCC parses the complete
device module in the engine's original `native_gdn_preprocess.cu`.
It emits all five kernels. `conv_silu` uses per-thread history,
`gate_softplus` skips the transcendental calls above its threshold,
`beta_sigmoid` updates an array in place, and `l2_norm` and `out_norm`
reduce across eight warps through a shared scratch array. GPUCC inlines
the three device helpers. NVCC still assembles the inline PTX and
compiles the original host launchers with their source options.

Run `cmake --build build-win/dual --target gpucc_gdn_check -j1` to compare
the inline PTX against the original NVCC bodies on each visible test card.
This test checks all five kernels directly and via the Strata API with
a non-default stream, including zero rows and untouched tail elements. Both sides use the same non-contracting NVCC settings and
toolkit `expf`, `log1pf` and `rsqrtf` functions. These calls require
`--external-math`. This check does not imply equivalence to the upstream
`--use_fast_math` build or correctly rounded transcendental functions.

## GR post-processing

Set `-DGPUCC_STRATA_GR=ON` in the unified build. GPUCC reads
`native_gr_postops.cu` and emits five entries covering SiLU, both
`pre_gated` specialisations, contiguous post-processing and strided
post-processing. NVCC builds the original host launchers and packages the
inline PTX. Run `cmake --build <build> --target gpucc_gr_check -j1` to
compare the public API with the original NVCC kernels on each visible GPU.
The comparison uses explicit rounding and precise division. It covers
padding and in-place output and checks that the fixture distinguishes the
two accumulation modes. It does not test an entire inference run.

## Qwen3.6 expert routing

With the unified engine and `strata_qwen35` enabled, add
`-DGPUCC_STRATA_ROUTING=ON` to the configuration. The hook selects
`k_route_count`, `k_route_scan` and `k_route_scatter` from
`src/qwen35/q36_engine.cu` and emits their PTX in strict mode. NVCC
packages the inline PTX and compiles the rest of the file. The option
is independent of `GPUCC_STRATA_ENTRIES`.

Run `cmake --build build-win/strata-unified --target gpucc_routing_check -j1`.
The check executes both the selected bodies and their original NVCC
versions. Concurrent updates can assign different row numbers within
one expert. The check compares counts, bounds and maximum load, then
checks every destination and inverse mapping against its input and
verifies the guard region. It exercises partial blocks and sends up to
65,539 entries to a single expert.

## Elementwise kernels

GPUCC v0.2.5 supports nine additional kernels.
Enable both options in the unified build directory to compile the mapped
integer and `float4` copies, conditional row copy, row scatter with or
without completion signals, stream completion signal and doorbell
increment and wait kernels with GPUCC.

```powershell
cmake -S $engine -B build-win/strata-unified -DGPUCC_STRATA_ELEMENTWISE=ON -DGPUCC_STRATA_MAPPED_IO=ON
cmake --build build-win/strata-unified --target gpucc_elementwise_check -j1
```

This selects seventeen kernels and four helpers, including the inline
`strata_spin_pause` from `dp4a.hpp`. The check exercises the original Strata host
calls with mapped host buffers. After one non-blocking stream query, the
CPU polls the GPUCC and NVCC completion words and doorbell counters for up
to three seconds. Counter cases include unsigned rollover.
The check then synchronises the stream and compares the copied data and
guard values. The Strata wait runs only after the counters match. A
separate PTX test exercises the sleep instruction in a bounded loop.
The vector check compares the GPUCC and NVCC paths with the expected
bits for 65,540 copied floats and three scattered rows of 516 floats.
It checks untouched guards and the gap between destination rows.
The conditional row test runs with both omitted arguments and an explicit
ready flag. It copies four rows of 516 floats, varying the number of rows
to zero from none to all four, and compares every output bit with the
reference kernel and a CPU calculation.
The scatter tests also cover a fixed grid with zero, two or all four
rows active and a three-block grid with each combination of completion
and flag pointers. After synchronisation they check the mapped signals,
the reset block counters and the destination buffers.
Keep `GPUCC_STRATA_MAPPED_IO` off with v0.2.4.

With `-DGPUCC_STRATA_ELEMENTWISE=ON` alone, GPUCC compiles
eight entries from `elementwise.cu`. The remaining kernels and host
launchers stay with NVCC. SiLU computes the exponential in binary64 via
the CUDA device library and rounds the result of the division to binary32.
Run `cmake --build <build> --target gpucc_elementwise_check -j1` to
compare the Strata API with the original kernels on every visible GPU.
The embedding test covers 1-, 2-, 4- and 8-bit packed values with and
without offsets. The FP16 and BF16 kernels inline the original
`f16_from_f32` and `bf16_from_f32` definitions from Strata's headers.
The test varies all 65,536 high words of binary32 with twelve low words
covering rounding ties and adjacent values, including NaNs and subnormals.
The GDN gate test covers the softplus threshold and extreme inputs.
The weighted RMSNorm kernel reduces one row per warp and broadcasts the
inverse RMS from lane zero. Its tests cover 2, 4 and 7 rows, with and
without weights, including both sides of the 256-column cache boundary.
Four guard rows detect writes from excess warps in the last block.
This entry is separate from the `GPUCC_STRATA_NORM` module.
All comparisons include guard elements after the array.

## Packed S2 kernels and QSA defaults

For a unified Windows build configured with the GPUCC hook, enable
the following switches. These options are independent of GPUIR.

~~~powershell
cmake -S $engine -B $build -DGPUCC_STRATA_S2=ON -DGPUCC_STRATA_NORM=ON -DGPUCC_STRATA_PACKED_S2=ON -DGPUCC_STRATA_QSA_DEFAULTS=ON
cmake --build $build --target gpucc_strata_bitexact_check gpucc_qsa_defaults_check -j1
~~~

The packed S2 switch requires S2. It replaces the NVCC objects for
`s2_gemv_quads.cu` and `s2_gemv_q8.cu` with GPUCC device code from the
original files. The existing C++ S2 bridge supplies the launch interface.
The Q8 path keeps a non-null stream asynchronous. The comparison target
uses NVCC to compile separate reference objects with contraction disabled.

The QSA switch replaces the MSVC object for `native_qsa_indexer_defaults.cpp`.
The build checks the include list, setter declarations and public signatures
against the source tree. It substitutes the required external declarations
for those headers and marks exported functions with `extern "C++"`.
GPUCC compiles the original function bodies. The MSVC test caller checks
the resulting Win64 symbols and Boolean references over 320 combinations.
This is a narrow header projection. It does not compile the entire vendor STL.

## Compile the resident KV reference with GPUCC

Add `-DGPUCC_STRATA_RESIDENT=ON` to the unified Windows configuration.
The hook retains the `strata_resident_ref` static library and its include
interface. GPUCC compiles the original `src/core/resident.c`. Run
`cmake --build <build> --target gpucc_resident_check -j1` to compile
Strata's own C17 test with GPUCC, link it against that library and execute it.
The Windows SDK, librarian, linker and CRT are still required.

In the tested Strata 0.20.2 configuration the decoder and resident reference
cover all C compilation in the Ninja dependency graph for `strata`.
With both packed S2 and QSA switches enabled the graph contains 107 C++
and 106 CUDA compiler edges, down from 108 of each. These counts
depend on the checkout and build options. They exclude unrelated test targets.

## Check the Inkling2 launcher

In a VS x64 developer shell, run the following from the GPUCC build
directory with the absolute engine path in `$engine`.

```powershell
cmake "-Dcompiler=$PWD/gpucc.exe" "-Dengine=$engine" -P ../tests/strata_inkling_launcher.cmake
```

GPUCC compiles the original standalone Inkling2 main file with
`--msvc-free-functions`. A small MSVC implementation of the declared
`run` function checks argument forwarding, including spaces in a path,
and returns 42. The test does not load the engine or a model.

To check the Inkling2 row-pointer interface in the same shell, run
`cmake "-Dcompiler=$PWD/gpucc.exe" "-Dengine=$engine" -P ../tests/strata_inkling_rows.cmake`.
GPUCC reads the engine's original `ink_host_avx512.h` and calls an MSVC
scalar implementation of its eight-argument `dot_sk_sub64` declaration.
The test checks argument passing and row addressing without executing
AVX-512 instructions.

## Compare the C++ doorbell helper with MSVC

Run this optional check from the GPUCC repository in an x64 developer
shell. Set `$engine` to the absolute path of the Strata engine directory.
The test compiles the original `strata/core/doorbell_res.hpp` twice and
compares the returned addresses for 80 input combinations.

```powershell
$cc = (Resolve-Path build-win/gpucc.exe).Path
Push-Location build-win
try {
  cmake "-Dcompiler=$cc" "-Dengine=$engine" -P ../tests/strata_doorbell.cmake
  if ($LASTEXITCODE) { throw "Doorbell comparison failed" }
} finally { Pop-Location }
```

This header check does not replace any production translation unit.

## BF16 GEMV and direct PTX launches

In a unified Windows build already configured with the GPUCC hook, enable
BF16 alongside S2. The direct PTX option applies to enabled routing,
nonfinite and Hy4 embedding groups. Both switches default to off.

```powershell
cmake -S $engine -B $build -DGPUCC_STRATA_S2=ON -DGPUCC_STRATA_NORM=ON `
  -DGPUCC_STRATA_BF16=ON -DGPUCC_STRATA_ROUTING=ON `
  -DGPUCC_STRATA_NONFINITE=ON -DGPUCC_STRATA_DIRECT_PTX=ON
cmake --build $build -j1 --target gpucc_strata_bitexact_check gpucc_routing_check gpucc_nonfinite_check
```

GPUCC compiles the four BF16 kernels from the original translation unit for
SM 86 and SM 120. The existing MSVC bridge compiles the extracted host code,
including the choice of kernel and stream. The comparison target still
builds the original kernels with NVCC as a reference.

For routing, nonfinite detection and Hy4 embedding, the CUDA driver loads GPUCC's standalone
SM 86 PTX and resolves the function in the current context. The driver may
JIT on first use. Initialise the kernels before capturing a graph. With
all three groups enabled, three generated inline PTX translation units
drop out of the Strata build. NVCC still compiles the remaining mixed code.
The hook rejects unexpected launch configurations and external PTX symbols.
Disable the direct option to restore the inline PTX path.

For Hy4, also enable `GPUCC_STRATA_ENTRIES` and `GPUCC_STRATA_HY4_EMBED`.
The four embedding and conversion kernels use the original launch macro
through a typed overload of `hy4::gpu_launch`. This preserves the stream
and the `HY4_DRY_LAUNCH` switch. Leave that variable unset for comparisons.
Run the `gpucc_entries_86_check` and `gpucc_entries_120_check` targets.

On engine revision `ce989bd52`, enabling both switches on top of the
213-invocation configuration above with Hy4 leaves 107 MSVC and 102 NVCC invocations
in the dependency graph for `strata`. This is a build graph count. It does
not establish whole-program equivalence or measure build time.

## Build with GPUIR as well as GPUCC

For a new unified build, use the combined hook below with the engine
and flags from the first example. This requires the local GPUIR Rust
backend and native CUDA generator to be built, both cards available and
a trusted, matching Strata checkout. The GPUIR runner checks its pinned
helper tree and both SM variants. The integration then verifies the four
crate files against the working tree and exercises Strata's native helper
protocol. Use a local NVMe scratch directory without spaces.

```powershell
$both = (Resolve-Path scripts/StrataWithGPUIR.cmake).Path.Replace('\','/')
cmake -S $engine -B build-win/dual @flags `
  "-DCMAKE_PROJECT_strata_INCLUDE=$both" `
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF `
  -DSTRATA_UNIFIED_FAMILIES=ON -DSTRATA_GEOMETRY=flash_next -DSTRATA_PORTABLE=ON `
  -DGPUCC_STRATA_S2=ON -DGPUCC_STRATA_NORM=ON -DGPUCC_STRATA_ENTRIES=ON `
  -DGPUIR_ROOT=C:/Dev/GPUIR -DGPUIR_NVME_DIR=D:/GPUIR-temp -DGPUIR_SM=120
cmake --build build-win/dual --target strata -j2
$helper = Get-Content -Raw .\build-win\dual\gpuir-sm120\helper.json | ConvertFrom-Json
$env:STRATA_NATIVE_HELPERS = 'gguf-preflight'
$env:STRATA_NATIVE_HELPER_DIR = $helper.directory
```

For the unified engine with the original seven entry groups, add the following
options to the configure command above, before building `strata`:

```powershell
  -DGPUCC_STRATA_GDN=ON -DGPUCC_STRATA_GR=ON -DGPUCC_STRATA_ELEMENTWISE=ON `
  -DGPUCC_STRATA_ROUTING=ON -DGPUCC_STRATA_NONFINITE=ON
```

Keep `GPUCC_STRATA_ENTRIES=ON` for Hy4 and NCX. On the 0.20.1 source
tree these seven groups produce 29 PTX entries under `gpucc-entries`.
On 0.20.2, add `-DGPUCC_STRATA_HY4_EMBED=ON` for eight groups and 33 PTX entries.
With the development compiler and `-DGPUCC_STRATA_MAPPED_IO=ON`, the same
eight groups provide 42 entries. Use `-DGPUCC_STRATA_BATCH_UNITS=ON` with v0.2.4 to batch compatible sources. S2 and weighted RMSNorm have separate modules. To check the reader and
stage the helper before the full link, run
`cmake --build build-win/dual --target gpucc_strata_check gpuir_strata_helper -j1`.
The remaining engine sources still need the host compiler and NVCC.

The helper can be built separately with target `gpuir_strata_helper`.
The stable integration requires exactly one selected function (`scalar_bytes`)
and one generated leaf. Experimental multi-function runs are rejected.
For an existing trusted GPUIR test run, pass `-DGPUIR_RUN=<run-directory>`
instead of the root and scratch options. The run must contain the source,
probe, architecture logs and tested executable. To stage it alongside
an already configured GPUCC build without regenerating Ninja files, run

```powershell
uv run --no-project python -IB scripts/strata_gpuir.py --build $build --run $run --sm 120
$helper = Get-Content -Raw "$build\gpuir-sm120\helper.json" | ConvertFrom-Json
$env:STRATA_NATIVE_HELPERS = 'gguf-preflight'
$env:STRATA_NATIVE_HELPER_DIR = $helper.directory
```

Read the manifest only after a successful build or staging step, then
start Strata Terminal from that PowerShell session. The example sets
`STRATA_NATIVE_HELPERS` to `gguf-preflight` and `STRATA_NATIVE_HELPER_DIR`
to the verified folder in that session. No registry or global PATH changes
are made. Both variants run on x86-64. By default GPUIR generates `scalar_bytes`,
LLVM handles the remaining Rust code, and the Terminal calls this program
during GGUF inspection. The helper is separate from the engine executable.

For a trusted two-function run, set `-DGPUIR_GEOMETRY=ON` alongside
`-DGPUIR_RUN=<run-directory>` or pass `--geometry` with `--run` to
`strata_gpuir.py`. The check requires exactly `scalar_bytes` and
`ggml_type_geometry`, with two generated functions. Read the separate
`gpuir-sm120-geometry/helper.json` (or `gpuir-sm86-geometry/helper.json`).
This mode consumes an existing build. It leaves the single-function
manifest and the shared GPUIR backend untouched. Rustc still supplies
the Rust front end and LLVM handles the rest of the crate.

## Split expert trace verification

Configure the unified build with `-DGPUCC_STRATA_TRACE=ON`, then run
`cmake --build build-win/strata-unified --target gpucc_trace_check -j1`.
This optional target extracts `k_route_count` and `k_route_trace` directly
from `src/split/src/kernels.cu` and runs the generated invokers on SM 86
and SM 120. Both devices must be present. The test checks the histogram,
packed layer and expert IDs, the 64-bit counter and untouched output slots.
Atomic updates can arrive in any order, so the test compares frequencies.
This check alone leaves the split engine unchanged.

## Build the split engine with GPUCC routing

In a unified CUDA build configured with the GPUCC hook, enable the split
engine and its routing bridge together. For example, in a VS x64 shell
with `$engine` pointing to Strata's engine directory, run

```powershell
cmake -S $engine -B build-win/strata-unified -DSTRATA_BUILD_SPLIT=ON `
  -DSTRATA_SPLIT_ARCH=86 -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared `
  -DGPUCC_STRATA_SPLIT_TRACE=ON
cmake --build build-win/strata-unified --target gpucc_split_trace_check -j1
cmake --build build-win/strata-unified --target strata-split-2 -j1
```

Use `STRATA_SPLIT_ARCH=120` for an SM 120 engine. Strata builds each split
executable for one architecture. Testing each card individually does not
establish that a mixed-architecture pair can run a split model.

The hook replaces the generated `kernels_p0.cu` input for each selected
card count. GPUCC emits PTX for the count and trace kernels in one batch
with other enabled groups. NVCC assembles that PTX and compiles the original
launchers, registration code and other kernels. Partitions 1 through 8
keep their existing inputs. Set `GPUCC_STRATA_SPLIT_TRACE=OFF` to restore
the original partition. The Strata checkout is unchanged.

The check builds the partition with two-card settings and runs on each
available SM 86 or SM 120 device. It captures both launchers on a non-blocking
stream and replays them as a CUDA graph. It checks CPU histograms, original
NVCC kernels, 64-bit lengths, ticket bounds and packed IDs across five
input sizes and three initial counter values. It does not load a model.
