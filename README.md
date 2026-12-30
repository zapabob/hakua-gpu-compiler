![Hakua GPU Compiler · 猫耳はくあ](docs/assets/hakua.svg)

# Hakua GPU Compiler

**[Download v0.2.1 · Windows x64](https://github.com/zapabob/hakua-gpu-compiler/releases/tag/v0.2.1)**　·　[English](#english)　·　[日本語](#日本語)　·　[Quick start · 実行例](#quick-start)　·　[Strata](docs/strata.md)

## English

**Compile CPU programmes and GPU kernels on an NVIDIA GPU.** Hakua GPU Compiler (`gpucc`) runs preprocessing, tokenisation, parsing and code generation on CUDA cores. The host handles files, schedules work and calls the system linker.

| Input | Output | Target |
| --- | --- | --- |
| C99 with selected GNU extensions | COFF on Windows, ELF64 on Linux | x86-64 |
| [C++ subset](docs/cpp.md) | Native objects via the GPU C pipeline | x86-64 |
| [CUDA subset](docs/cuda.md) | PTX or a C++17 header containing PTX and launch functions | SM 86 and SM 120 |

### What changed in v0.2.1

GPUCC now parses predefined macros with 128 CUDA threads and reuses scan buffers between jobs. The C++ parser uses identifier hashes to narrow overload searches. On an RTX 3080, the median warm compile of `cpp_ranges.cpp` fell from 616 ms to 507 ms with identical object bytes. The Windows ZIP also includes the [Strata CMake integration](docs/strata.md).

### Compiler features

- **Select kernels from mixed CUDA files.** Name up to 16 kernels and device helpers. GPUCC parses their signatures in parallel. The generated header lets a C++ application launch them through the CUDA Driver API without invoking NVCC for that step.
- **Reuse a CUDA context.** Batch files with common options using `--outdir`. Separate jobs with different options using `--next`. Jobs run in order and stop at the first failure.
- **Control rounding.** For supported binary32 and binary64 operations, `--fp-strict` preserves subnormals, rounds to nearest with ties to even and rejects approximate maths. Explicit FMA rounds once. See [literal rounding and test coverage](docs/cuda.md#floating-point-verification).
- **Build Strata on Windows.** The optional [CMake hook](docs/strata.md) compiles the bundled Zstd decoder and selected CUDA kernels. MSVC and NVCC handle the remaining sources. [GPUIR](docs/strata.md#build-with-gpuir-as-well-as-gpucc) can also provide a GGUF inspection helper for Strata Terminal.

### Scope

The native C++ path supports selected templates, inheritance, virtual dispatch and library operations. Full RTTI, arbitrary STL headers and general C++ ABI compatibility remain incomplete. Choose `--cxx-backend=host` explicitly to compile an entire translation unit with the installed C++ compiler. On Windows the C backend uses LLP64 and the Microsoft x64 calling convention. The bundled C library headers are partial. SEH unwind metadata and daemon mode are unavailable on Windows.

## 日本語

**NVIDIA GPUで、CPU向けのプログラムとGPU向けのカーネルをコンパイルします。** Hakua GPU Compiler（`gpucc`）は前処理、字句解析、構文解析、コード生成をCUDAコアで実行します。ファイルの読み書き、ジョブの管理、リンカーの呼び出しはホストが担当します。

| 入力 | 生成物 | 実行環境 |
| --- | --- | --- |
| C99と一部のGNU拡張 | WindowsではCOFF、LinuxではELF64 | x86-64 |
| [C++の対応範囲](docs/cpp.md) | GPU上のCコンパイル処理を経て生成したオブジェクト | x86-64 |
| [CUDAの対応範囲](docs/cuda.md) | PTX、またはPTXと起動関数を埋め込んだC++17ヘッダー | SM 86、SM 120 |

### v0.2.1の主な変更

定義済みマクロを128本のCUDAスレッドで並列解析し、ジョブ間で作業メモリを再利用します。C++では識別子のハッシュでオーバーロード候補を絞り込みます。RTX 3080でCUDA初期化後に測った `cpp_ranges.cpp` のコンパイル時間の中央値は616 msから507 msに短縮し、オブジェクトはバイト単位で一致しました。Windows版ZIPに[Strata用のCMake連携](docs/strata.md)も同梱しました。

### 主な機能

- **CUDAファイルから必要な関数を抽出。** カーネルとデバイス補助関数を合わせて最大16件まで指定でき、引数を並列解析します。生成ヘッダーを使えば、NVCCを呼び出さずにC++からCUDA Driver API経由で起動できます。
- **CUDAコンテキストを再利用。** 同じオプションのファイルは `--outdir` で一括処理し、条件が異なるジョブは `--next` で連結できます。ジョブは順に実行し、最初の失敗で停止します。
- **浮動小数点の丸めを制御。** `--fp-strict` は対応する単精度・倍精度演算で非正規化数を保持し、最近接偶数丸めを使い、近似演算を拒否します。明示的なFMAは丸めを1回だけ行います。[リテラルの扱いと検証範囲](docs/cuda.md#floating-point-verification)も参照してください。
- **WindowsでStrataをビルド。** [CMake連携](docs/strata.md)で同梱のZstdデコーダーと一部のCUDAカーネルをGPUCCに割り当てます。残りはMSVCとNVCCが担当します。Strata TerminalのGGUF検査ヘルパーには[GPUIRも併用](docs/strata.md#build-with-gpuir-as-well-as-gpucc)できます。

### 対応範囲

GPU版C++はテンプレート、継承、仮想関数、標準ライブラリの一部に対応します。完全なRTTI、任意のSTLヘッダー、一般的なC++ ABIとの互換性は未完成です。`--cxx-backend=host` を明示すると、翻訳単位全体をインストール済みのC++コンパイラで処理します。Windows版CはLLP64とMicrosoft x64呼び出し規約を使います。同梱のCライブラリヘッダーは一部に限られ、WindowsではSEHの巻き戻し情報の生成と常駐モードに未対応です。

## Quick start

**Windows x64** · Open Visual Studio 2022 x64 Developer PowerShell in the extracted ZIP. Keep `bin` and `include` together. The examples use an NVIDIA GPU with a compatible driver and the MSVC linker.

ZIPを展開し、展開先でVisual Studio 2022のx64 Developer PowerShellを開きます。`bin` と `include` は同じ階層に置きます。対応するNVIDIAドライバーとMSVCリンカーを使用します。

```powershell
$cc = ".\bin\gpucc.exe"
& $cc tests\win64_min.c -o answer.exe
.\answer.exe
$LASTEXITCODE  # 42

& $cc -c tests\cpp_ranges.cpp -o ranges.obj
& $cc --device-entry=reverse_blocks -arch=sm_120 tests\ptx_kernels.cu -o reverse.ptx
& $cc --device-entry=reverse_blocks -arch=sm_86 --emit-host tests\ptx_kernels.cu -o reverse.launch.hpp
```

Choose the architecture for your card. See [the launch example](docs/cuda.md#generated-driver-api-launches) for context creation, module loading and kernel arguments.

使用するGPUに合わせてアーキテクチャを選びます。コンテキストの設定、モジュールの読み込み、引数の渡し方は[起動例](docs/cuda.md#generated-driver-api-launches)を参照してください。

### Build from source · ソースからビルド

Windows · CUDA Toolkit 13.5, CMake 3.31, Ninja, Visual Studio 2022. Run at the repository root. 上記の実行例では `$cc` をビルド先に変更します。

```powershell
cmake --preset win-cuda
cmake --build build-win -j1
ctest --test-dir build-win --output-on-failure
$cc = ".\build-win\gpucc.exe"
```

Linux x86-64 · CUDA Toolkit, `nvidia-smi`, Make and a host C compiler. Linux版は今回のWindows実機試験の対象外です。

```sh
make -j"$(nproc)"
make test
./build/gpucc tests/win64_min.c -o answer
./answer
echo $?  # 42
```

### Verification · 検証結果

| Windows x64 · RTX 3080 + RTX 5060 Ti | Result · 結果 |
| --- | --- |
| Windows CTest suite · Windows回帰試験 | 31/31 passed · 全件合格 |
| Strata FP16 and BF16 conversions · 変換結果と領域外書き込み検査 | 0 mismatches in 786,691 values per format per GPU · 各形式・各GPUで不一致0件 |
| Strata 0.20.0 mixed build · 混合ビルド | Linked and detected both GPUs · リンクと両GPUの認識に成功 |

The Strata build began before the final signature change. Model inference and full IEEE 754 conformance remain unverified. Strata本体のビルド開始後に引数解析を更新しました。実モデルでの推論とIEEE 754への完全準拠は未検証です。

[Preprocessing · 前処理](_docs/2026-12-30_Parallel_Macro_Parsing_Codex.md) · [C++ lookup · 関数検索](_docs/2026-12-30_GPU_CPP_Function_Lookup_Codex.md) · [CUDA test log · CUDA試験記録](_docs/2026-12-30_Parallel_PTX_Signatures_Codex.md) · [Strata build log · ビルド記録](_docs/2026-12-30_Strata_Dual_Link_Codex.md)

## Further reading · 関連資料

[Architecture · 設計](docs/architecture.md) · [Linux kernel · カーネル](docs/linux-workflow.md) · [Boot · 起動](docs/linux-kernel.md) · [Daemon · 常駐モード](docs/daemon.md) · [Benchmarks · 過去の計測](docs/benchmarks.md)

## Licence · ライセンス

Hakua GPU Compiler is distributed under the [Apache Licence 2.0](LICENSE). Code inherited from [kklemon/gpucc](https://github.com/kklemon/gpucc) retains its [MIT notice](LICENSE-MIT). See [NOTICE](NOTICE) for attribution.

本プロジェクトは [Apache License 2.0](LICENSE) で配布します。上流から引き継いだコードの [MIT 許諾文](LICENSE-MIT) と[帰属表示](NOTICE)を同梱しています。

Hakua artwork · 猫耳はくあの原画 — [zapabob/Strata](https://github.com/zapabob/Strata/blob/b67903fd49f748efe8fb8e5a0cd80910bf9d9dd2/docs/media/hakua-v0134a-nekomimi-release.jpg)
