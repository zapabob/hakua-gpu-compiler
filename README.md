![Hakua GPU Compiler · 猫耳はくあ](docs/assets/hakua.svg)

# Hakua GPU Compiler

[**Download v0.4.0 · Windows x64**](https://github.com/zapabob/hakua-gpu-compiler/releases/download/v0.4.0/gpucc-v0.4.0-win64.zip) · [SHA-256](https://github.com/zapabob/hakua-gpu-compiler/releases/download/v0.4.0/gpucc-v0.4.0-win64.zip.sha256) · [English](#english) · [日本語](#日本語) · [Quick start](#quick-start) · [Strata](docs/strata.md)

## English

**Hakua uses NVIDIA GPUs to compile C, C++ and CUDA programmes in parallel for both CPUs and GPUs.** Give `gpucc` a C99 or supported C++ translation unit to emit native x86-64 objects (`COFF` on Windows, `ELF64` on Linux). Give it CUDA kernels to emit PTX 8.7 (SM 86 / SM 120) or a self-contained C++17 Driver API launch header.

CUDA cores run preprocessing, 9-state DFA monoid lexing, structural brace indexing, parsing, IR optimisation and code emission in parallel. On Windows, a resident Named Pipe CUDA daemon with a zero-CUDA thin client (`gpucc-client.exe`), `--full-cores` software warp/lane saturation, and `--multi-gpu --client` resident heterogeneous SLI clusters keep every active SM and CUDA core busy across multiple GPUs.

| Input | Output | Target |
| --- | --- | --- |
| C99 with selected GNU extensions | COFF on Windows or ELF64 on Linux | x86-64 CPU |
| [C++ subset](docs/cpp.md) (64-bit ints, enums, non-capturing lambdas, templates, MSVC ABI) | Native objects through the GPU C pipeline | x86-64 CPU |
| [CUDA subset](docs/cuda.md) (control flow, vec2/vec4, math, FP16/FP32/BF16/TF32 MMA) | PTX 8.7 or C++17 header with PTX and Driver API launchers | SM 86 & SM 120 |

### What changed in v0.4.0

- **Software CUDA core & SM warp saturation (`--full-cores` / `GPUCC_FULL_CORES=1`).** Upgraded the GPU C++ `lower` kernel from 1 thread/block to **4 warps/block (128 threads = 4 parallel workers/block)** with SM-scaled worker budgets (`max(256, min(SMs * 8, 1024))`), lifted C99 `arch_d` parser limits up to **32 warps/SM**, **32 lanes/warp** (auto-clamped to 48 KiB shared memory) and **2/3 free VRAM** scratch budget, and increased PTX `emit_functions` warp lane density. `--p2p-info` now reports total active SMs and CUDA cores across the cluster (e.g. **104 SMs / 13,312 CUDA cores** on RTX 3080 + RTX 5060 Ti).
- **Resident Heterogeneous Multi-GPU SLI Daemon Cluster (`--multi-gpu --client` / `--multi-gpu --daemon-stop`).** Uses zero-context-init topology probing (`probe_fast`) to dispatch multi-file and `--next` builds concurrently to per-GPU resident daemons over Named Pipes. Compiling 4 mixed jobs (C99 + C++ + CUDA SM 86 + CUDA SM 120) across RTX 3080 (`91.7 ms`) and RTX 5060 Ti (`151.0 ms`) completes in **`151.6 ms` wall time** (**17.6x** faster than cold single-GPU `2666.7 ms`).
- **GPU C++ non-capturing lambdas.** Added `[](params) { ... }` and `[](params) -> Ret { ... }` lowered to static C functions, working with `auto` deduction, immediately invoked lambdas (IIFE), 64-bit integer lambdas, function pointers and STL callbacks (`std::sort`, `std::count_if`, `std::transform`).
- **CUDA PTX 2-component vectors, math intrinsics & BF16/TF32 Tensor Core MMA.** Added `float2`, `int2`, `uint2` (`make_*2`, `.x`/`.y`, `ld/st.global.v2.b32`), `fabsf`/`fabs`, `floorf`/`floor`, `ceilf`/`ceil`, `truncf`/`trunc`, `rintf`/`rint`, `copysignf`/`copysign`, integer `abs`, plus `__gpucc_mma_m16n8k16_bf16` (`f32.bf16.bf16.f32`) and `__gpucc_mma_m16n8k8_tf32` (`f32.tf32.tf32.f32`) alongside SM 86 2x full-rate FP16-accumulate MMA (`__gpucc_mma_m16n8k16_f16`).

### Scope

The native GPU C++ path supports 8–64-bit integers, scoped/unscoped enums, non-capturing lambdas, selected templates, containers, inheritance, virtual dispatch and Win64 MSVC free-function interop. Arbitrary vendor STL headers, capturing closures, full RTTI and general C++ class ABI compatibility remain outside this subset; pass `--cxx-backend=host` to delegate a full translation unit to the installed C++ compiler.

Windows uses LLP64 and the Microsoft x64 calling convention. Windows SEH unwind metadata is unavailable. Hardware GPU power limits (e.g. 350W) and silicon-disabled cores are governed by hardware/driver and are never modified by `gpucc`. Linux builds were not re-tested for this release.

---

## 日本語

**Hakua は NVIDIA GPU 上で、C・C++・CUDA を並列高速コンパイルし、CPU 向け機械語と GPU 向け PTX を生成するコンパイラです。** `gpucc` に C99 または対応範囲の C++ を渡すとネイティブ x86-64 オブジェクト（Windows は COFF、Linux は ELF64）を生成し、CUDA カーネルからは PTX 8.7（SM 86 / SM 120）または C++17 Driver API 起動ヘッダーを出力します。

前処理、9 状態 DFA モノイド字句解析、括弧構造インデックス、構文解析、IR 最適化、コード生成を CUDA コアが並列実行します。Windows 版では Named Pipe 常駐 CUDA デーモンとゼロ CUDA 軽量クライアント（`gpucc-client.exe`）、`--full-cores` によるソフトウェア並列度全開解放、さらに `--multi-gpu --client` 常駐異種マルチ GPU SLI クラスターにより、全有効 SM・CUDA コアをフル活用した超高速コンパイルを実現します。

| 入力 | 出力 | 実行先 |
| --- | --- | --- |
| C99 と一部の GNU 拡張 | Windows は COFF、Linux は ELF64 | x86-64 CPU |
| [C++ の対応範囲](docs/cpp.md)（64-bit 整数・enum・非キャプチャラムダ・テンプレート・MSVC ABI） | GPU 上の C パイプライン経由で生成したオブジェクト | x86-64 CPU |
| [CUDA の対応範囲](docs/cuda.md)（制御構文・vec2/vec4・数学関数・FP16/FP32/BF16/TF32 MMA） | PTX 8.7 または PTX と Driver API 起動関数を含む C++17 ヘッダー | SM 86・SM 120 |

### v0.4.0 の変更点

- **ソフトウェア CUDA コア・SM ワープ並列度の全開解放（`--full-cores` / `GPUCC_FULL_CORES=1`）**。GPU C++ `lower` カーネルを 1 スレッド/ブロックから **4 ワープ/ブロック（128 スレッド = 4 並列ワーカー/ブロック）** へ拡張し、ワーカー予算を SM 数連動（`max(256, min(SMs * 8, 1024))`）へ引き上げました。C99 `arch_d` パーサーも最大 **32 ワープ/SM**・**32 レーン/ワープ**（48 KiB 共有メモリ内で自動クランプ）・空き VRAM **2/3** 予算へ解放し、PTX `emit_functions` のワープ密度も引き上げました。`--p2p-info` でクラスタ総有効 SM / CUDA コア数（RTX 3080 + RTX 5060 Ti で **104 SMs / 13,312 CUDA コア**）を表示します。
- **常駐異種マルチ GPU SLI デーモンクラスター（`--multi-gpu --client` / `--multi-gpu --daemon-stop`）**。CUDA コンテキスト初期化ゼロの高速トポロジ検出（`probe_fast`）により、複数ファイルや `--next` ジョブを各 GPU 専用 Named Pipe 常駐デーモンへ同時並列ディスパッチします。4 混在ジョブ（C99 + C++ + CUDA SM 86 + CUDA SM 120）を RTX 3080（`91.7 ms`）と RTX 5060 Ti（`151.0 ms`）で同時実行し、**並列ウォールタイム `151.6 ms`（Cold 単一 GPU `2666.7 ms` 比 17.6 倍高速化）** を実測しました。
- **GPU C++ 非キャプチャラムダ式**。`[](params) { ... }` および `[](params) -> Ret { ... }` を静的 C 関数へ低下させ、`auto` 推論、即時呼び出し（IIFE）、64-bit 整数ラムダ、関数ポインター、STL アルゴリズム（`std::sort`, `std::count_if`, `std::transform`）のコールバック渡しに対応しました。
- **CUDA PTX 2 要素ベクトル・数学組み込み・BF16/TF32 Tensor Core MMA**。`float2` / `int2` / `uint2`（`make_*2`, `.x`/`.y`, `ld/st.global.v2.b32`）、`fabsf`/`fabs`・`floorf`/`floor`・`ceilf`/`ceil`・`truncf`/`trunc`・`rintf`/`rint`・`copysignf`/`copysign`・整数 `abs`、および `__gpucc_mma_m16n8k16_bf16`・`__gpucc_mma_m16n8k8_tf32` を追加し、SM 86 2x フルレート FP16 蓄積 MMA（`__gpucc_mma_m16n8k16_f16`）と合わせて主要 Tensor Core 精度をカバーしました。

### 対応範囲と制約

GPU 版 C++ は 8〜64 ビット整数、スコープ付き/非スコープ列挙型、非キャプチャラムダ式、主要テンプレート・コンテナー、継承、仮想関数、Win64 MSVC 自由関数 ABI 相互運用に対応しています。任意のベンダー STL ヘッダー、キャプチャ付きクロージャ、完全な RTTI、汎用クラス ABI 互換は対象外です。`--cxx-backend=host` で翻訳単位全体をホスト C++ コンパイラへ委譲できます。

Windows 版は LLP64 と Microsoft x64 呼び出し規約を使用し、SEH 巻き戻し情報は未対応です。物理 GPU の電力上限設定（350W 等）や工場出荷時に物理無効化されたコアはハードウェア・ドライバーの管轄であり、`gpucc` はハードウェア設定を改変しません。Linux 版は本リリースでは実機再試験を行っていません。

---

## Quick start

Open Visual Studio 2022 x64 Developer PowerShell in the extracted ZIP. Keep `bin` and `include` together.

ZIP を展開し、Visual Studio 2022 の x64 Developer PowerShell で実行してください。`bin` と `include` は同じ階層に置きます。

```powershell
$cc = ".\bin\gpucc.exe"
$cl = ".\bin\gpucc-client.exe"

# Direct C99 compile & run
& $cc tests\win64_min.c -o answer.exe
.\answer.exe
$LASTEXITCODE  # 42

# Ultra-fast resident CUDA daemon (auto-spawns on first call)
& $cl --full-cores -c tests\win64_min.c -o min.obj
& $cl --full-cores --cxx-backend=gpu -c tests\cpp_subset.cpp -o subset.obj
& $cl --full-cores --device-entry=reverse_blocks -arch=sm_120 tests\ptx_kernels.cu -o reverse.ptx
& $cl --daemon-stop

# Resident Heterogeneous Multi-GPU SLI Daemon Cluster & CUDA P2P
& $cc --p2p-info
& $cc --p2p-test
& $cc --multi-gpu --client --full-cores --profile `
  -c tests\win64_min.c -o a.obj `
  --next --cxx-backend=gpu -c tests\cpp_subset.cpp -o b.obj `
  --next --device-entry=reverse_blocks -arch=sm_86 tests\ptx_kernels.cu -o c.ptx `
  --next --device-entry=reverse_blocks -arch=sm_120 tests\ptx_kernels.cu -o d.ptx
& $cc --multi-gpu --daemon-stop

# Optional: persist resident daemon across Windows reboot/power-off
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Install-GpuccDaemonStartup.ps1 -Install
```

[Daemon & Multi-GPU](docs/daemon.md) · [C++ support](docs/cpp.md) · [CUDA PTX & Tensor Core](docs/cuda.md) · [Benchmarks](docs/benchmarks.md) · [Strata](docs/strata.md)

## Verification · 検証

Verified on Windows x64 with **NVIDIA GeForce RTX 3080 (SM 86, 68 SMs / 8,704 cores)** and **NVIDIA GeForce RTX 5060 Ti (SM 120, 36 SMs / 4,608 cores)** — **104 SMs / 13,312 active CUDA cores** total — under CUDA Toolkit 13.5 and MSVC 19.44.

| Check · 試験 | Result · 結果 |
| --- | --- |
| CTest suite · CTest 試験 | **40 tests** registered; key & new 8-test suite (`ptx_invalid`, `cpp_int64_enum`, `cpp_lambda`, `win64_daemon`, `multi_gpu_p2p`, `unified_c_cpp_cuda`, `sli_daemon_cluster`, `ptx_vec2_math_mma`) **8 / 8 passed** + baseline **37 / 37 passed** |
| Python test suite · Python 試験 | **26 passed**, 14 skipped, 7 subtests passed |
| Windows single-GPU Daemon · 常駐デーモン | C99 **69.1x** (`40.3 ms`), C++ **16.1x** (`127.4 ms`), CUDA PTX **32.8x** (`39.4 ms`) |
| Resident Multi-GPU SLI Cluster · 常駐異種 SLI | 4 mixed jobs (C + C++ + CUDA SM 86 + SM 120): **`151.6 ms` wall** vs `2666.7 ms` cold (**17.6x**) |
| Heterogeneous SLI & P2P · 異種マルチ GPU / P2P | RTX 3080 (59.5%) + RTX 5060 Ti (40.5%); 16 MiB bidirectional relay **1.47–1.66 GiB/s**, **BIT-EXACT PASS** |
| Tensor Core MMA (SM 86 / SM 120) | RTX 3080 FP16-accum **87.92 vs 49.45 TFLOPS (1.78x)**; RTX 5060 Ti **75.02 vs 41.76 TFLOPS (1.80x)**; BF16 & TF32 MMA verified on both GPUs |
| IEEE 754 strict parity · 厳密浮動小数点比較 | 0 mismatches vs MSVC `/fp:strict` (655,360 ops) and NVCC strict (2,097,152 ops, 58 literals) |

## Build from source · ソースからビルド

Windows · CUDA Toolkit 13.5, CMake 3.31, Ninja, Visual Studio 2022.

```powershell
cmake --preset win-cuda
cmake --build build-win -j1 --target gpucc gpucc-client
ctest --test-dir build-win --output-on-failure
```

Linux x86-64 · CUDA Toolkit, Make and a host C compiler.

```sh
make -j"$(nproc)"
make test
```

[Architecture · 設計](docs/architecture.md) · [Development · 開発手順](docs/development-ja.md) · [Oracle · 互換基準](docs/oracle/README.md) · [Implementation log · 実装ログ](_docs/2027-01-01_Full_Cores_SLI_Cluster_Lambda_PTX_Antigravity.md)

## Licence · ライセンス

Hakua GPU Compiler is distributed under the [Apache Licence 2.0](LICENSE). Code inherited from [kklemon/gpucc](https://github.com/kklemon/gpucc) retains its [MIT notice](LICENSE-MIT). See [NOTICE](NOTICE) for attribution.

本プロジェクトは [Apache License 2.0](LICENSE) で配布します。上流から引き継いだコードの [MIT 許諾文](LICENSE-MIT) と[帰属表示](NOTICE)を同梱しています。

Hakua artwork · 猫耳はくあの原画 — [zapabob/Strata](https://github.com/zapabob/Strata/blob/b67903fd49f748efe8fb8e5a0cd80910bf9d9dd2/docs/media/hakua-v0134a-nekomimi-release.jpg)
