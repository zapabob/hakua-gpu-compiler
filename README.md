![Hakua GPU Compiler · 猫耳はくあ](docs/assets/hakua.svg)

# Hakua GPU Compiler

[**Download v0.2.4 · Windows x64**](https://github.com/zapabob/hakua-gpu-compiler/releases/download/v0.2.4/gpucc-v0.2.4-win64.zip) · [SHA-256](https://github.com/zapabob/hakua-gpu-compiler/releases/download/v0.2.4/gpucc-v0.2.4-win64.zip.sha256) · [English](#english) · [日本語](#日本語) · [Quick start](#quick-start) · [Strata](docs/strata.md)

## English

**Compile C, C++ and CUDA on an NVIDIA GPU.** Hakua (`gpucc`) uses CUDA cores for preprocessing, tokenisation, parsing and code generation. The host reads files, schedules work and calls the system linker.

| Input | Output | Target |
| --- | --- | --- |
| C99 with selected GNU extensions | COFF on Windows or ELF64 on Linux | x86-64 CPU |
| [C++ subset](docs/cpp.md) | Native objects through the GPU C pipeline | x86-64 CPU |
| [CUDA subset](docs/cuda.md) | PTX or a C++17 header with PTX and launch functions | SM 86 and SM 120 |

### What changed in v0.2.4

- **Batch different CUDA kernels together.** Use `--next-unit` to choose kernels and helpers separately for each file. Add `--per-unit-math` to keep strict floating-point operations in one module while another uses external maths functions.
- **Reduce preprocessing work on Windows.** GPUCC follows literal includes and falls back to directory preloading for computed includes, `#include_next` and multi-PCH jobs. Consecutive `--next` jobs can reuse GPU preprocessing state after checking the input contents.
- **Extract kernels from headers.** Named extraction accepts `.cuh` and `.hip.h` files containing CUDA code. The optional [Strata integration](docs/strata.md) now covers eight kernel groups, including four Hy4 embedding kernels.

### Scope

The native C++ path supports selected templates, containers, inheritance and virtual functions. Arbitrary STL headers, full RTTI and general C++ ABI compatibility remain incomplete. Use `--cxx-backend=host` to delegate a whole translation unit to the installed C++ compiler.

Windows uses LLP64 and the Microsoft x64 calling convention. Bundled C headers are partial. Windows SEH unwind metadata and daemon mode are unavailable. Strata still uses MSVC and NVCC. A complete engine build and model inference with this release remain unverified.

## 日本語

**Hakua（`gpucc`）は、NVIDIA GPUのCUDAコアでC・C++・CUDAをコンパイルします。** GPUが前処理、字句解析、構文解析、コード生成を担当し、ホストがファイルを読み込み、ジョブを管理してリンカーを呼び出します。

| 入力 | 出力 | 実行先 |
| --- | --- | --- |
| C99と一部のGNU拡張 | WindowsではCOFF、LinuxではELF64 | x86-64 CPU |
| [C++の対応範囲](docs/cpp.md) | GPU上のCコンパイラを経由して生成したオブジェクト | x86-64 CPU |
| [CUDAの対応範囲](docs/cuda.md) | PTX、またはPTXと起動関数を含むC++17ヘッダー | SM 86・SM 120 |

### v0.2.4の変更点

- **異なるCUDAカーネルをまとめて並列処理。** `--next-unit` でファイルごとにカーネルと補助関数を選べます。`--per-unit-math` を加えると、厳密な浮動小数点演算を指定したファイルと、外部数学関数を使うファイルを同じバッチで処理できます。
- **Windowsで前処理を削減。** ファイル名を直接指定したインクルードをたどり、GPUへの転送量を抑えます。マクロ指定、`#include_next`、複数のプリコンパイル済みヘッダーを使う場合は従来の先読みを維持します。`--next` で連続実行すると、入力内容の一致を確認して前処理結果の一部を再利用します。
- **ヘッダーからカーネルを抽出。** CUDAコードを含む `.cuh` と `.hip.h` から関数名を指定して抽出できます。[Strata連携](docs/strata.md)はHy4の埋め込み処理4カーネルを含む8グループに対応しました。

### 対応範囲と制約

GPU版C++はテンプレート、コンテナー、継承、仮想関数の一部に対応しています。任意のSTLヘッダー、完全なRTTI、汎用C++ ABI互換は未完成です。`--cxx-backend=host` を指定すると、翻訳単位全体をインストール済みのC++コンパイラに渡します。

Windows版はLLP64とMicrosoft x64呼び出し規約を使います。同梱Cヘッダーは一部に限られ、SEH巻き戻し情報の生成と常駐モードには未対応です。Strataには引き続きMSVCとNVCCが必要です。この版によるエンジン全体のビルドと実モデル推論は未検証です。

## Quick start

Open Visual Studio 2022 x64 Developer PowerShell in the extracted ZIP. Keep `bin` and `include` together. Use an AVX2-capable CPU, a supported NVIDIA GPU with a compatible driver and the MSVC linker.

ZIPを展開し、そのディレクトリでVisual Studio 2022のx64 Developer PowerShellを開きます。`bin` と `include` は同じ階層に置きます。AVX2対応CPU、対応するNVIDIA GPUとドライバー、MSVCリンカーが必要です。

```powershell
$cc = ".\bin\gpucc.exe"
& $cc tests\win64_min.c -o answer.exe
.\answer.exe
$LASTEXITCODE  # 42

& $cc --profile --cxx-backend=gpu -c tests\cpp_scalar_pairs.cpp -o pairs.obj
& $cc --device-entry=reverse_blocks -arch=sm_120 tests\ptx_kernels.cu -o reverse.ptx
& $cc --device-entry=reverse_blocks -arch=sm_86 --emit-host tests\ptx_kernels.cu -o reverse.launch.hpp
```

### Parallel CUDA example · CUDA並列コンパイル例

```powershell
& $cc --profile -arch=sm_86 --outdir out --per-unit-math `
  --fp-strict --device-only tests\fp_ops.cu `
  --next-unit --device-entry=reverse_blocks tests\ptx_kernels.cu
```

This writes `out/fp_ops.ptx` and `out/ptx_kernels.ptx`. With `--per-unit-math`, repeat `--fp-strict` in each unit requiring it. Use `--next` for different targets, definitions or include paths. These jobs run in order within one CUDA context.

この例では2つのPTXを出力し、最初のファイルだけに厳密演算を適用します。`--per-unit-math` を使う場合は厳密演算が必要な入力ごとに `--fp-strict` を指定します。ターゲット、マクロ定義、インクルードパスが異なる場合は `--next` で区切ります。同じCUDAコンテキストで順番に実行します。

[Kernel selection · 関数選択](docs/cuda.md#different-kernels-in-each-input) · [Launch functions · 起動例](docs/cuda.md#generated-driver-api-launches) · [GPU selection and profiling · GPU選択と計測](docs/benchmarks.md)

## Verification · 検証

Windows x64, RTX 3080 and RTX 5060 Ti. **31/31 CTest and 18/18 Python tests passed.** The four-file Strata comparison below was measured during v0.2.4 development using the same compiler with two scheduling choices. Each figure is the median of seven warm runs, targeting SM 86 on both cards.

Windows x64でCTest 31件、Python試験18件がすべて合格しました。下表はv0.2.4の開発中にStrataの4ファイルを同じコンパイラで処理した結果です。両GPUとも出力先をSM 86に固定し、初回を除く7回の中央値を比較しました。

| Compiler GPU | Three inputs + separate job / 3入力＋別ジョブ | Four inputs together / 4入力一括 |
| --- | ---: | ---: |
| RTX 3080 | 364.59 ms | 234.02 ms |
| RTX 5060 Ti | 256.43 ms | 163.65 ms |

[Measurement record · 測定条件](_docs/2026-12-31_Isolated_Math_Modes_Codex.md) · [Header tests · ヘッダー試験](_docs/2026-12-31_Literal_Include_Graph_Codex.md) · [Floating point · 浮動小数点](docs/cuda.md#floating-point-verification)

The timings cover GDN, GR, elementwise operations and non-finite checks only. S2 and RMSNorm tests matched the NVCC reference on both GPUs. Full IEEE 754 conformance and general NVCC equivalence remain unverified.

測定対象はGDN、GR、要素ごとの演算、非有限値検出の4ファイルです。S2とRMSNormの試験では両GPUでNVCCの参照値と一致しました。IEEE 754への完全準拠や任意のコードでのNVCCとの一致は未検証です。

## Build from source · ソースからビルド

Windows · CUDA Toolkit 13.5, CMake 3.31, Ninja, Visual Studio 2022. Run from the source repository. ソース一式のルートで実行してください。

```powershell
cmake --preset win-cuda
cmake --build build-win -j1
ctest --test-dir build-win --output-on-failure
```

Linux x86-64 · CUDA Toolkit, Make and a host C compiler. Linux was not tested for this release. 今回はLinux版の実機試験を行っていません。

```sh
make -j"$(nproc)"
make test
```

[Architecture · 設計](docs/architecture.md) · [Development · 開発手順](docs/development-ja.md) · [Linux kernel · カーネル](docs/linux-workflow.md) · [Boot · 起動](docs/linux-kernel.md) · [Daemon · 常駐モード](docs/daemon.md)

## Licence · ライセンス

Hakua GPU Compiler is distributed under the [Apache Licence 2.0](LICENSE). Code inherited from [kklemon/gpucc](https://github.com/kklemon/gpucc) retains its [MIT notice](LICENSE-MIT). See [NOTICE](NOTICE) for attribution.

本プロジェクトは [Apache License 2.0](LICENSE) で配布します。上流から引き継いだコードの [MIT 許諾文](LICENSE-MIT) と[帰属表示](NOTICE)を同梱しています。

Hakua artwork · 猫耳はくあの原画 — [zapabob/Strata](https://github.com/zapabob/Strata/blob/b67903fd49f748efe8fb8e5a0cd80910bf9d9dd2/docs/media/hakua-v0134a-nekomimi-release.jpg)
