# Benchmarks

## Parser workers under memory pressure

GPUCC sizes the function queue using existing scratch capacity plus one
third of the remaining device memory. Independent functions can run in
multiple waves of complete blocks while preserving the selected lanes per
warp. Split functions can still reduce the lane count to keep independent
warps available. The minimum scratch reservation is 256 workers.

Set `GPUCC_TRACE=1` to inspect blocks, lanes, workers and jobs separately.
For reproducible constrained runs, `GPUCC_PARSE_MAX_WORKERS` accepts a
decimal ceiling of at least 256. For example, a ceiling of 263 with
`GPUCC_PARSE_LPW=8` allows 16 blocks of 16 workers, subject to queue size
and the hardware limit. This ceiling applies to the parser queue only.

## Choosing a compiler GPU under memory pressure

In a fresh PowerShell session with CUDA_VISIBLE_DEVICES unset, try

```powershell
$env:GPUCC_DEVICE_POLICY = 'headroom'
& .\build-win\gpucc.exe --profile --cxx-backend=gpu -c tests\cpp_scalar_pairs.cpp -o pairs.obj
Remove-Item Env:GPUCC_DEVICE_POLICY
```

This opt-in mode probes each device for a compatible compiler kernel image.
It ranks free bytes minus 48 KiB per potential resident thread, keeping the
first device on ties. This is an estimate. The driver can allocate differently
and other processes can consume memory after the probe. Each probe may create
a CUDA context that consumes memory until the process exits. Use elapsed
process time to include this startup cost. A resident process chooses once.
Setting CUDA_VISIBLE_DEVICES bypasses ranking and uses the first visible
device as usual. The PTX target architecture remains independent.

## Comparing the Windows front end

Save the baseline executable before rebuilding. Use the same device and
working tree for both binaries. This command needs Python 3.10 or later.

```powershell
$env:CUDA_VISIBLE_DEVICES = '0'
uv run --no-project python -IB scripts/bench_frontend.py build-win/gpucc-before.exe build-win/gpucc.exe
```

Each process compiles C, C++ and CUDA in sequence, with independent flags.
The script checks every output byte, including the warm-up round. To test
Strata GR, add `--engine C:/path/to/Strata/engine`. Add `--split-trace`
with that directory to compile the split engine's count and trace kernels
from their original translation unit as a separate strict PTX job.
To include a directive
at each possible chunk alignment, run the `gpu_sequence` CTest first and
add `--directives build-win/seq_directives.c`.

For a single native C++ input, pass `--cpp-source tests/cpp_scalar_pairs.cpp`
on its own with the two executable paths. This reports the combined
C++ lowering and declaration time as well as the total compile time.
The fixture exercises all 16 ordered scalar pairs in two function templates.

The VFS DFA measurement covers the prefix scans, directive index and
associated allocations. It is part of Pass 0. The PP column covers the
whole GPU preprocessing stage, including Pass 0, macro expansion and
gathering. The warm round is the
median sum of per-job wall times after discarding the first round.
Whole-process time includes startup, warm-up, tracing and shutdown.
Use an idle machine and repeat in both orders to compare build latency.

## Linux benchmark results

All measurements below were collected on the same machine:
- **GPU**: NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 24 GiB GDDR6X, CUDA 13.2)
- **CPU**: AMD EPYC 7H12 (31.125 vCPUs via cgroup quota), Ubuntu 24.04
- **Baselines**: `gcc 13.3.0`, `clang 18.1.3` (`-j32`)

Warm-daemon timings use the zero-CUDA thin client (`build/gpucc-client`) communicating over a local Unix socket (`proc_wall` includes client startup and IPC).

---

## 1. End-to-End Compilation Time

| Codebase | Files | LOC | `gpucc` Cold Wall | **`gpucc` Daemon Wall** *(GPU)* | `gcc -O0 -j32` | `clang -O0 -j32` | `gcc -O2 -j32` | `clang -O2 -j32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single file (`c99_torture.c`) | 1 | 231 | 150 ms | **15.9 ms** *(12.0 ms)* | 76.7 ms | 83.4 ms | 128.7 ms | 101.9 ms |
| zlib 1.3.1 | 15 | 9.5K | 159 ms | **21.0 ms** *(15.0 ms)* | 132 ms | 106 ms | 441 ms | 432 ms |
| Lua 5.4.7 | 33 | 23.9K | 171 ms | **29.5 ms** *(24.5 ms)* | 250 ms | 204 ms | 1,091 ms | 650 ms |
| zstd 1.5.6 | 32 | 32.4K | 198 ms | **34.4 ms** *(29.1 ms)* | 1,610 ms | 1,202 ms | 6,564 ms | 3,397 ms |
| mbedTLS 2.28.9 | 96 | 100.2K | 319 ms | **48.7 ms** *(42.5 ms)* | 368 ms | 321 ms | 953 ms | 784 ms |
| SQLite 3.47 (amalgamation) | 2 | 293.9K | 212 ms | **62.8 ms** *(57.8 ms)* | 3,839 ms | 1,905 ms | 23,158 ms | 21,429 ms |
| **5 Mid-Scale Combined** | **178** | **460.0K** | **1.06 s** | **196 ms** *(169 ms)* | **6.20 s** | **3.74 s** | **32.21 s** | **26.69 s** |
| FFmpeg 7.1 (pure C99, 1 wave) | 1,891 | 905.1K | 426 ms | **215 ms** *(177 ms)* | 7.49 s | 7.09 s | 17.37 s | 17.18 s |
| Linux 6.12.6 UP (QEMU, 1 wave) | 695 | 613.6K | 544 ms | **246 ms** *(197 ms)* | N/A\* | N/A\* | 11.55 s | 15.21 s |
| Linux 6.12.6 SMP (QEMU, 3 waves) | 1,648 | 1.46M | 1.10 s | **567 ms** *(515 ms)* | N/A\* | N/A\* | 27.60 s | 38.03 s |

*\*Linux 6.12.6 does not compile under GCC/Clang `-O0` because kernel `BUILD_BUG_ON` and constant-inlining checks require `-O2`. Full Kbuild `make -j32` takes 27.1 s (UP) and 54.5 s (SMP).*

---

## 2. Per-Stage GPU Pipeline Breakdown (Warm Daemon)

| Codebase | Waves | PP Size | Tokens | Live Funcs | VFS+H2D | PP | DFA+Tok+Idx | Decl+Sort | ParseIR | OptRA+Lower | ELF | D2H+Disk | GPU Total | Wall Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SQLite 3.47** | 1 | 3.4 MB | 0.83M | 3,017 | 0.4 ms | 13.9 ms | 0.5 ms | 20.1 ms | 16.7 ms | 6.3 ms | 0.3 ms | 1.1 ms | **57.8 ms** | **59.6 ms** |
| **FFmpeg 7.1** | 1 | 93.0 MB | 21.5M | 32,126 | 5.2 ms | 29.3 ms | 5.5 ms | 35.4 ms | 95.8 ms | 14.0 ms | 1.1 ms | 21.7 ms | **180.9 ms** | **209.8 ms** |
| **Linux 6.12 UP** | 1 | 232.3 MB | 54.9M | 53,564 | 4.0 ms | 44.9 ms | 13.1 ms | 68.4 ms | 63.1 ms | 5.1 ms | 2.3 ms | 33.8 ms | **196.8 ms** | **241.8 ms** |
| **Linux 6.12 SMP** | 3 | 495.5 MB | 113.8M | 134,353 | 5.3 ms | 119.7 ms | 28.2 ms | 174.8 ms | 169.1 ms | 14.6 ms | 8.5 ms | 24.3 ms | **514.8 ms** | **561.7 ms** |

*On cold runs, building the Multi-PCH (`K=20`) cache adds ~131 ms (FFmpeg), ~195 ms (Linux UP), and ~222 ms (Linux SMP).*

**Peak RTX 3090 Frontend Throughput**:
- **9-State DFA Monoid Scan**: 122–141 GB/s
- **SMEM-Staged Lexer + Classifier**: 5.76 billion tokens/s
- **Vectorized Brace Indexer**: 37.35 billion tokens/s
- **Parallel GPU ELF64 Emitter**: 45–88 GB/s

---

## 3. Generated x86-64 Code Size & Runtime

All 5 binaries below were compiled from unmodified C99 sources, linked into native x86-64 executables, and verified to produce **bit-identical output** compared to `gcc -O2`:

| Workload | `gpucc` `.text` | `gcc -O0` `.text` | `gcc -O2` `.text` | `gpucc` Time | `gcc -O0` Time | `clang -O0` Time | `gcc -O2` Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **zlib** (4 MB compress) | 140 KB | 123 KB | 80 KB | **0.093 s** | 0.112 s | 0.104 s | 0.036 s |
| **Lua 5.4** (`fib(32)`) | 497 KB | 310 KB | 230 KB | **0.908 s** | 0.497 s | 0.463 s | 0.198 s |
| **zstd** (4 MB compress) | **792 KB** | 1,601 KB | 641 KB | **0.059 s** | 0.033 s | 0.033 s | 0.019 s |
| **mbedTLS** (16 MB SHA-256) | 1,336 KB | 807 KB | 622 KB | **0.674 s** | 0.176 s | 0.221 s | 0.093 s |
| **SQLite** (10K SQL rows) | 2,411 KB | 1,406 KB | 1,216 KB | **0.095 s** | 0.061 s | 0.066 s | 0.038 s |

---

## 4. Reproducing Benchmarks

```bash
# Fetch the 5 mid-scale C99 codebases (pass --all for FFmpeg 7.1 + Linux 6.12.6)
bash scripts/fetch_benchmarks.sh

# Run generated-code size & execution runtime benchmarks
python3 scripts/bench_runtime.py

# Run full compile-time benchmarks
python3 scripts/bench.py
```
