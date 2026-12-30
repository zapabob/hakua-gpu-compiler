# Parallel CUDA signature parsing and direct launch headers

## Scope and decisions

Baseline b64f397 and Strata g246 3c8f09b44. Reduce serial work for named
CUDA functions and allow the driver to load selected kernels directly.
The canonical CLAUDE-FABLE-5.md was absent. Used the home AGENTS, MILSPEC
skill, common standard, start gate, skill selection, security, application,
C/C++ SOPs and Windows design. Kept the running dual246 build separate.

## Implementation

* SIG-1 in src/ptx.cu and src/gpu_ptx_emit.cuh assigns one lane per named
  signature. Prefix population counts rank helpers before kernels.
  Each lane owns a function slot and diagnostic. Lane zero selects the
  first error in rank order after the block barrier.
* HOST-1 in src/main.cu and src/gpu_ptx_emit.cuh supports --emit-host with
  device extraction. The driver lookup shares the PTX symbol formatter.
  Specialisations use a separate C++ prefix. Preserve signed and unsigned
  64-bit arguments. Reject external maths without a linker.
* CMakeLists.txt, scripts/StrataGPUCC.cmake, tests/ptx_extract.{cmake,cpp,cu}
  and tests/ptx_invalid.cmake cover both paths. README.md covers usage.

## Reproduction and evidence

```powershell
cmake --build build-win --target gpucc -j1
cmake --build build-win/element246 --target gpucc_conversion_check -j1
ctest --test-dir build-win -V -R "strict_|ptx_|gpu_sequence"
```

With GPUCC_STRATA_ELEMENTWISE enabled, the independent conversion target
uses GPUCC, MSVC C++17 and the CUDA driver. build-win/sig-strata.log
records zero differences from Strata CPU header functions for FP16 and
BF16 on both SM 86 and SM 120. Each check covers 786435 inputs and 256
sentinels. build-win/sig-build.log records the existing ptxas warning
about recursive stack sizing.

SIG-1 benchmark in PowerShell, repeated before and after parallelisation
with the same compiler configuration and the ongoing Strata build.

```powershell
$jobs=@();
$flags=@();
$source=foreach($i in 0..15){$flags+="--device-entry=k$i";"__global__ void k$i(float* a, int n, float b, float c, float d, float e){if(threadIdx.x<n)a[threadIdx.x]=b+c+d+e;}"};Set-Content -Encoding ASCII build-win/sig16.cu $source;foreach($i in 0..20){if($i){$jobs+="--next"};
$jobs+=$flags;
$jobs+=@("--profile","build-win/sig16.cu","-o","build-win/sigRun.ptx")}
& build-win/gpucc.exe @jobs *> build-win/sigRun.log;Get-Content build-win/sigRun.log -Tail 4
```

Discard the first job. Median PTX backend wall time for 20 samples on
SM 86 was 24.19 ms before and 6.53 ms after. Ranges were 21.70–191.86
and 6.40–7.83 ms. Local build-win/sigBefore.log and sigAfter.log record
the samples. Both PTX files have SHA-256
6C91E10883C6FA07620FAF1D09705DC05420F54417C1EE5B8DB51CE536A227EB.
The timing includes scheduling delays. It covers a synthetic workload
and cannot establish a speedup for an entire build.

## Verification and review

build-win/sig-ctest.log records 27/27 passes in 161.71 seconds including
mixed helper order, diagnostic priority, two literal specialisations with
high-bit arguments on both cards, strict floating-point comparisons and
the mixed GPU job sequence. The README reverse_blocks example generated
the expected invocation signature. Manual milestone review was used as
agent-self-review-evolution was unavailable. Kept the external maths
guard and isolated test target to avoid changing Strata runtime behaviour.
No shared rules changed. The existing dual246 build reached step 119/247.
Check its link and inference separately. The driver fixture does not
replace the main build's NVCC packaging or cover every CUDA construct.
