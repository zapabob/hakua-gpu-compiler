![Hakua GPU Compiler · 猫耳はくあ](docs/assets/hakua.svg)

# Hakua GPU Compiler

[**Download v0.2.5 · Windows x64**](https://github.com/zapabob/hakua-gpu-compiler/releases/download/v0.2.5/gpucc-v0.2.5-win64.zip) · [SHA-256](https://github.com/zapabob/hakua-gpu-compiler/releases/download/v0.2.5/gpucc-v0.2.5-win64.zip.sha256) · [English](#english) · [日本語](#日本語) · [Quick start](#quick-start) · [Strata](docs/strata.md)

## English

**Hakua uses an NVIDIA GPU to compile programmes for both CPUs and GPUs.** Give `gpucc` a C or supported C++ source file to produce x86-64 code. Give it a CUDA kernel to produce PTX, optionally packaged with a C++ launch function.

CUDA cores handle preprocessing, tokenisation, parsing and code generation. The host reads files, schedules the work and invokes the system linker. [Try the examples](#quick-start).

| Input | Output | Target |
| --- | --- | --- |
| C99 with selected GNU extensions | COFF on Windows or ELF64 on Linux | x86-64 CPU |
| [C++ subset](docs/cpp.md) | Native objects through the GPU C pipeline | x86-64 CPU |
| [CUDA subset](docs/cuda.md) | PTX or a C++17 header with PTX and launch functions | SM 86 and SM 120 |

### What changed in v0.2.5

- **BF16 matrix–vector products.** GPUCC now recognises the bit copy used to unpack BF16 values and the shift loop used for block reductions. Strata can compile all four BF16 GEMV kernels with GPUCC.
- **Direct PTX launches.** The optional [Strata integration](docs/strata.md#bf16-gemv-and-direct-ptx-launches) loads routing and non-finite detection kernels through the CUDA driver. This removes two NVCC compilation steps.
- **C++ scalar algorithms.** The bundled `<algorithm>` now offers value-returning `std::min`, `std::max` and `std::clamp` for matching scalar types.
- **CUDA transfers.** The device compiler handles selected vector copies, conditional row transfers and mapped-memory operations. See [CUDA support](docs/cuda.md) for restrictions.

### Scope

The native C++ path supports selected templates, containers, inheritance and virtual functions. Arbitrary STL headers, full RTTI and general C++ ABI compatibility remain incomplete. Use `--cxx-backend=host` to delegate a whole translation unit to the installed C++ compiler.

Windows uses LLP64 and the Microsoft x64 calling convention. Bundled C headers are partial. Windows SEH unwind metadata and daemon mode are unavailable. Strata still uses MSVC and NVCC. A complete engine build and model inference with this release remain unverified.

## 日本語

**HakuaはNVIDIA GPU上で、CPU向けの機械語とGPU向けのPTXを生成するコンパイラです。** `gpucc` にCまたは対応範囲内のC++を渡すと、x86-64用のオブジェクトを生成します。CUDAカーネルからはPTXを生成し、必要に応じてC++の起動関数も出力できます。

前処理、字句解析、構文解析、コード生成はCUDAコアが担当します。ホスト側はファイルの読み込み、ジョブ管理、システムリンカーの呼び出しを行います。[実行例](#quick-start)から試せます。

| 入力 | 出力 | 実行先 |
| --- | --- | --- |
| C99と一部のGNU拡張 | WindowsではCOFF、LinuxではELF64 | x86-64 CPU |
| [C++の対応範囲](docs/cpp.md) | GPU上のCコンパイラを経由して生成したオブジェクト | x86-64 CPU |
| [CUDAの対応範囲](docs/cuda.md) | PTX、またはPTXと起動関数を含むC++17ヘッダー | SM 86・SM 120 |

### v0.2.5の変更点

- **BF16行列ベクトル積**。BF16のビット列を展開するコピーと、シフトで反復幅を半減するブロック内リダクションに対応しました。StrataのBF16 GEMV全4カーネルをGPUCCでコンパイルできます。
- **PTXの直接起動**。[Strata連携](docs/strata.md#bf16-gemv-and-direct-ptx-launches)でルーティングと非有限値検出のPTXをCUDAドライバーから読み込み、NVCCのコンパイル工程を2件削減できます。
- **C++のスカラー演算**。同じスカラー型の引数に対して、値を返す `std::min`、`std::max`、`std::clamp` を同梱の `<algorithm>` に追加しました。
- **CUDAのデータ転送**。ベクトルコピー、条件付きの行転送、マップ済みメモリ操作の一部に対応しました。[CUDAの対応範囲](docs/cuda.md)に制約をまとめています。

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

The following checks ran on an RTX 3080 and an RTX 5060 Ti under Windows x64. Counts combine both cards. Float comparisons use the strict NVCC reference build.

Windows x64でRTX 3080とRTX 5060 Tiを使い、次の結果を得ました。件数は2枚の合計です。浮動小数点の比較には厳密演算を指定したNVCC版を使いました。

| Check · 試験 | Result · 結果 |
| --- | --- |
| BF16 GEMV | 2,696 outputs matched bit for bit · 2,696出力がビット一致 |
| Expert routing · エキスパート振り分け | 20 cases passed · 20ケース合格 |
| Non-finite logits · 非有限値検出 | 1,120 flags agreed with CPU and NVCC, including CUDA Graph replay · グラフ再実行を含む1,120件がCPU版・NVCC版と一致 |

**Strata still requires MSVC and NVCC.** With the options in the [test record](_docs/2027-01-01_Strata_BF16_Direct_PTX_Codex.md), the build graph for `ce989bd52` went from 213 to 210 external compiler invocations (107 MSVC, 103 NVCC). This count measures dependencies. It gives no estimate of build time or general [IEEE 754 conformance](docs/cuda.md#floating-point-verification).

**Strataのビルドには引き続きMSVCとNVCCが必要です。** [検証時の設定](_docs/2027-01-01_Strata_BF16_Direct_PTX_Codex.md)では、`ce989bd52` の外部コンパイラ呼び出しは213件から210件（MSVC 107件、NVCC 103件）に減りました。これはビルド依存関係の集計です。ビルド時間の短縮率やIEEE 754への完全準拠は未検証です。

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
