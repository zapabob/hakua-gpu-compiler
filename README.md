![Hakua GPU Compiler · 猫耳はくあ](docs/assets/hakua.svg)

# Hakua GPU Compiler

[**Download v0.3.0 · Windows x64**](https://github.com/zapabob/hakua-gpu-compiler/releases/download/v0.3.0/gpucc-v0.3.0-win64.zip) · [SHA-256](https://github.com/zapabob/hakua-gpu-compiler/releases/download/v0.3.0/gpucc-v0.3.0-win64.zip.sha256) · [English](#english) · [日本語](#日本語) · [Quick start](#quick-start) · [Strata](docs/strata.md)

## English

**Hakua uses NVIDIA GPUs to compile C, C++ and CUDA programmes in parallel for both CPUs and GPUs.** Give `gpucc` a C99 or supported C++ translation unit to emit native x86-64 objects (`COFF` on Windows, `ELF64` on Linux). Give it CUDA kernels to emit PTX 8.7 (SM 86 / SM 120) or a self-contained C++17 Driver API launch header.

CUDA cores run preprocessing, 9-state DFA monoid lexing, structural brace indexing, parsing, IR optimisation and code emission in parallel. On Windows, a resident Named Pipe CUDA daemon with a zero-CUDA thin client (`gpucc-client.exe`) eliminates cold driver initialisation overhead, and `--multi-gpu` / `--sli` fans out multi-file and `--next` builds concurrently across heterogeneous GPUs.

| Input | Output | Target |
| --- | --- | --- |
| C99 with selected GNU extensions | COFF on Windows or ELF64 on Linux | x86-64 CPU |
| [C++ subset](docs/cpp.md) (64-bit ints, scoped/unscoped enums, templates, MSVC ABI) | Native objects through the GPU C pipeline | x86-64 CPU |
| [CUDA subset](docs/cuda.md) (control flow, bit ops, SM 86/120 Tensor Core MMA) | PTX 8.7 or C++17 header with PTX and Driver API launchers | SM 86 & SM 120 |

### What changed in v0.3.0

- **Windows resident CUDA daemon & thin client (`gpucc-client.exe`).** Named Pipe IPC (`--daemon`, `--client`, `--daemon-stop`, `--daemon-sock`) keeps the CUDA context and VRAM pools warm across compilations. Auto-spawns on first use; optional logon persistence via `scripts/Install-GpuccDaemonStartup.ps1` survives reboot/power-off in user space. Measured speedups on Windows: **69.1x** on C99 (`40.3 ms`), **16.1x** on C++ (`127.4 ms`), **32.8x** on CUDA PTX (`39.4 ms`).
- **Heterogeneous Multi-GPU SLI & CUDA P2P (`--multi-gpu`, `--sli`, `--p2p-info`, `--p2p-test`).** Automatically probes all compatible GPUs, assigns architecture-weighted SLI shares (e.g., RTX 3080 SM 86 + RTX 5060 Ti SM 120), isolates each GPU worker by UUID and compiles C, C++ and CUDA jobs concurrently. Cross-GPU transfers use Direct P2P (`cudaMemcpyPeerAsync`) when supported and automatically fall back to a double-buffered pinned host SLI relay with bit-exact verification.
- **RTX 30 series (SM 86) & SM 120 Tensor Core MMA intrinsics.** Added `__gpucc_mma_m16n8k16_f16` (`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`) and `__gpucc_mma_m16n8k16_f32`. On RTX 3080 (SM 86), FP16-accumulate MMA unlocks full Tensor Core throughput (**87.92 TFLOPS vs 49.45 TFLOPS** FP32-accumulate, **1.78x**). Topology output includes a non-intrusive 350W safe power guard check.
- **GPU C++ 64-bit integers, enums & MSVC ABI.** Bundled `<cstdint>` and `<cstddef>` now provide `int64_t`, `uint64_t`, `intptr_t`, `uintptr_t`, `size_t` and `ptrdiff_t` with 64-bit literals, shifts, `constexpr` evaluation, scoped (`enum class`) and unscoped `enum` declarations, enclosing namespace lookup and Win64 MSVC `_J`/`_K` name decoration.
- **CUDA PTX control flow & bit operations.** Added `do/while`, `break`, `continue`, `switch` (with fallthrough and `default`), bitwise `^`, `~`, logical `!` and compound `&=`, `^=`, `<<=`.

### Scope

The native GPU C++ path supports 8–64-bit integers, enums, selected templates, containers, inheritance, virtual dispatch and Win64 MSVC free-function interop. Arbitrary vendor STL headers, full RTTI and general C++ class ABI compatibility remain outside this subset; pass `--cxx-backend=host` to delegate a full translation unit to the installed C++ compiler.

Windows uses LLP64 and the Microsoft x64 calling convention. Windows SEH unwind metadata is unavailable. Hardware GPU power limits (e.g. 350W) are governed by the NVIDIA driver and are never modified by `gpucc`. Linux builds were not re-tested for this release.

---

## 日本語

**Hakua は NVIDIA GPU 上で、C・C++・CUDA を並列高速コンパイルし、CPU 向け機械語と GPU 向け PTX を生成するコンパイラです。** `gpucc` に C99 または対応範囲の C++ を渡すとネイティブ x86-64 オブジェクト（Windows は COFF、Linux は ELF64）を生成し、CUDA カーネルからは PTX 8.7（SM 86 / SM 120）または C++17 Driver API 起動ヘッダーを出力します。

前処理、9 状態 DFA モノイド字句解析、括弧構造インデックス、構文解析、IR 最適化、コード生成を CUDA コアが並列実行します。Windows 版では Named Pipe 常駐 CUDA デーモンとゼロ CUDA 軽量クライアント（`gpucc-client.exe`）により起動オーバーヘッドを大幅に削減し、`--multi-gpu` / `--sli` で異種マルチ GPU による並列分散コンパイルを行えます。

| 入力 | 出力 | 実行先 |
| --- | --- | --- |
| C99 と一部の GNU 拡張 | Windows は COFF、Linux は ELF64 | x86-64 CPU |
| [C++ の対応範囲](docs/cpp.md)（64-bit 整数・enum・テンプレート・MSVC ABI） | GPU 上の C パイプライン経由で生成したオブジェクト | x86-64 CPU |
| [CUDA の対応範囲](docs/cuda.md)（制御構文・ビット演算・SM 86/120 Tensor Core MMA） | PTX 8.7 または PTX と Driver API 起動関数を含む C++17 ヘッダー | SM 86・SM 120 |

### v0.3.0 の変更点

- **Windows 常駐 CUDA デーモン & 軽量クライアント（`gpucc-client.exe`）**。Named Pipe IPC（`--daemon` / `--client` / `--daemon-stop` / `--daemon-sock`）で CUDA コンテキストと VRAM プールを常駐化しました。初回呼び出し時に自動起動し、`scripts/Install-GpuccDaemonStartup.ps1` によりユーザー権限のみで Windows 再起動・電源オフ後の自動起動登録も行えます。Windows 実測で **C99 69.1 倍（40.3 ms）**、**C++ 16.1 倍（127.4 ms）**、**CUDA PTX 32.8 倍（39.4 ms）** の高速化を達成しました。
- **異種マルチ GPU SLI 並列コンパイル & CUDA P2P（`--multi-gpu` / `--sli` / `--p2p-info` / `--p2p-test`）**。複数の互換 GPU（例: RTX 3080 SM 86 + RTX 5060 Ti SM 120）を自動検出し、世代・SM 数に応じた SLI 重み配分で C / C++ / CUDA のバッチや `--next` ジョブを UUID 隔離ワーカーへ並列分散します。GPU 間データ転送は Direct P2P（`cudaMemcpyPeerAsync`）に対応し、非対応構成ではダブルバッファのピン留めステージング SLI リレーへ自動フォールバックします。
- **RTX 30 シリーズ（SM 86）& SM 120 Tensor Core MMA 命令**。`__gpucc_mma_m16n8k16_f16`（`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`）と `__gpucc_mma_m16n8k16_f32` を追加しました。RTX 3080（SM 86）で 1/2 レートとなる FP32 蓄積（49.45 TFLOPS）に対し、FP16 蓄積 MMA で **87.92 TFLOPS（1.78 倍）** のフル Tensor Core 帯域を引き出します。トポロジ表示には 350W 安全電力上限ガード確認を含みます。
- **GPU C++ の 64-bit 整数・enum・MSVC ABI 拡張**。同梱の `<cstdint>` / `<cstddef>` に `int64_t` / `uint64_t` / `intptr_t` / `uintptr_t` / `size_t` / `ptrdiff_t` を追加し、64-bit リテラル・シフト・`constexpr`・`enum class` / 非スコープ `enum`・上位名前空間探索・Win64 MSVC `_J`/`_K` 名装飾に対応しました。
- **CUDA PTX の制御構文・ビット演算拡張**。`do/while`、`break`、`continue`、`switch`（フォールスルー・`default`）、`^`、`~`、`!`、`&=`、`^=`、`<<=` に対応しました。

### 対応範囲と制約

GPU 版 C++ は 8〜64 ビット整数、列挙型、主要テンプレート・コンテナー、継承、仮想関数、Win64 MSVC 自由関数 ABI 相互運用に対応しています。任意のベンダー STL ヘッダー、完全な RTTI、汎用クラス ABI 互換は対象外です。`--cxx-backend=host` で翻訳単位全体をホスト C++ コンパイラへ委譲できます。

Windows 版は LLP64 と Microsoft x64 呼び出し規約を使用し、SEH 巻き戻し情報は未対応です。物理 GPU の電力上限設定（350W 等）は NVIDIA ドライバーの管轄であり、`gpucc` はハードウェア設定を改変しません。Linux 版は本リリースでは実機再試験を行っていません。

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
& $cl -c tests\win64_min.c -o min.obj
& $cl --cxx-backend=gpu -c tests\cpp_subset.cpp -o subset.obj
& $cl --device-entry=reverse_blocks -arch=sm_120 tests\ptx_kernels.cu -o reverse.ptx
& $cl --daemon-stop

# Heterogeneous Multi-GPU SLI & CUDA P2P
& $cc --p2p-info
& $cc --p2p-test
& $cc --multi-gpu --profile `
  -c tests\win64_min.c -o a.obj `
  --next --cxx-backend=gpu -c tests\cpp_subset.cpp -o b.obj `
  --next --device-entry=reverse_blocks -arch=sm_86 tests\ptx_kernels.cu -o c.ptx

# Optional: persist resident daemon across Windows reboot/power-off
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Install-GpuccDaemonStartup.ps1 -Install
```

[Daemon & Multi-GPU](docs/daemon.md) · [C++ support](docs/cpp.md) · [CUDA PTX & Tensor Core](docs/cuda.md) · [Benchmarks](docs/benchmarks.md) · [Strata](docs/strata.md)

## Verification · 検証

Verified on Windows x64 with **NVIDIA GeForce RTX 3080 (SM 86)** and **NVIDIA GeForce RTX 5060 Ti (SM 120)** under CUDA Toolkit 13.5 and MSVC 19.44.

| Check · 試験 | Result · 結果 |
| --- | --- |
| CTest regression suite · CTest 全回帰試験 | **37 / 37 passed** (0 failed, including `win64_daemon`, `multi_gpu_p2p`, `cpp_int64_enum`, `ptx_control_tensorcore`, `unified_c_cpp_cuda`) |
| Python test suite · Python 試験 | **26 passed**, 14 skipped, 7 subtests passed |
| Windows Daemon speedup · 常駐デーモン高速化 | C99 **69.1x** (`40.3 ms`), C++ **16.1x** (`127.4 ms`), CUDA PTX **32.8x** (`39.4 ms`) |
| Heterogeneous SLI & P2P · 異種マルチ GPU / P2P | RTX 3080 (59.5%) + RTX 5060 Ti (40.5%); 16 MiB bidirectional relay **1.62 / 1.66 GiB/s**, **BIT-EXACT PASS** |
| Tensor Core MMA (SM 86 / SM 120) | RTX 3080: **87.92 vs 49.45 TFLOPS (1.78x)**; RTX 5060 Ti: **75.02 vs 41.76 TFLOPS (1.80x)** |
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

[Architecture · 設計](docs/architecture.md) · [Development · 開発手順](docs/development-ja.md) · [Oracle · 互換基準](docs/oracle/README.md) · [Implementation log · 実装ログ](_docs/2027-01-01_CUDA_Parallel_C_CPP_CUDA_MultiGPU_Daemon_Antigravity.md)

## Licence · ライセンス

Hakua GPU Compiler is distributed under the [Apache Licence 2.0](LICENSE). Code inherited from [kklemon/gpucc](https://github.com/kklemon/gpucc) retains its [MIT notice](LICENSE-MIT). See [NOTICE](NOTICE) for attribution.

本プロジェクトは [Apache License 2.0](LICENSE) で配布します。上流から引き継いだコードの [MIT 許諾文](LICENSE-MIT) と[帰属表示](NOTICE)を同梱しています。

Hakua artwork · 猫耳はくあの原画 — [zapabob/Strata](https://github.com/zapabob/Strata/blob/b67903fd49f748efe8fb8e5a0cd80910bf9d9dd2/docs/media/hakua-v0134a-nekomimi-release.jpg)
