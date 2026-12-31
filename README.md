![Hakua GPU Compiler · 猫耳はくあ](docs/assets/hakua.svg)

# Hakua GPU Compiler

[**Windows x64 · v0.2.3**](https://github.com/zapabob/hakua-gpu-compiler/releases/tag/v0.2.3) · [English](#english) · [日本語](#日本語) · [Quick start](#quick-start) · [Strata](docs/strata.md)

## English

**Use NVIDIA GPUs to compile C and C++ for x86-64, and CUDA kernels for NVIDIA GPUs.** Hakua (`gpucc`) runs preprocessing, tokenisation, parsing and code generation on CUDA cores. The host reads files, schedules batches and invokes the system linker.

| Source | What GPUCC produces | Where it runs |
| --- | --- | --- |
| C99 with selected GNU extensions | COFF on Windows or ELF64 on Linux | x86-64 CPU |
| [C++ subset](docs/cpp.md) | Native objects through the GPU C pipeline | x86-64 CPU |
| [CUDA subset](docs/cuda.md) | PTX or a C++17 header with PTX and launch functions | SM 86 and SM 120 |

### What changed in v0.2.3

- **Parallel compilation.** GPUCC indexes PTX signatures and packs output slices in parallel. Independent C functions retain their selected lanes per warp under memory pressure. See [worker limits and GPU selection](docs/benchmarks.md).
- **CUDA.** Warp and block votes, bit casts and a signed integer subset of `constexpr` now work on the GPU. Constant expressions can size local and shared arrays.
- **Strata.** The [optional integration](docs/strata.md) can compile non-finite logit detection alongside six other kernel groups. MSVC and NVCC still handle the rest. The latest unified build encountered NVCC failures before linking.

### Choosing a compilation path

Use `--outdir` to batch files with the same options. Use `--next` for jobs with different options in one CUDA context. Jobs run in order and stop on the first error. Use `--profile` to see where time goes.

The native C++ path supports selected templates, containers, inheritance and virtual functions. Arbitrary STL headers, full RTTI and general C++ ABI compatibility remain incomplete. `--cxx-backend=host` explicitly delegates the entire translation unit to the installed C++ compiler. Windows uses LLP64 and the Microsoft x64 calling convention. The bundled C headers are partial. Windows SEH unwind metadata and daemon mode are unavailable.

## 日本語

**NVIDIA GPUのCUDAコアでC・C++・CUDAをコンパイルします。** CとC++からはx86-64 CPU向けのオブジェクトを生成します。WindowsではCOFF、LinuxではELF64を使います。CUDAからはSM 86・SM 120向けのPTX、またはPTXと起動関数を収めたC++17ヘッダーを生成できます。

前処理、字句解析、構文解析、コード生成をGPUが担当します。ファイルの読み込み、ジョブの管理、システムリンカーの呼び出しはホスト側で行います。

### v0.2.3の変更点

- **並列コンパイル**　PTXの関数シグネチャの検索と出力の結合を並列化しました。独立したC関数ではVRAMの空きに応じてブロック数を調整し、ワープ内のレーン数を維持します。[GPU選択と並列数の設定](docs/benchmarks.md)を参照してください。
- **CUDA**　ワープ・ブロック単位の投票、ビット再解釈、符号付き整数の定数式に対応しました。ローカル配列と静的共有メモリの長さにも定数式を使えます。
- **Strata**　[連携設定](docs/strata.md)で、非有限値を検出するカーネルを含む7グループをまとめて処理できます。残りの処理にはMSVCとNVCCが必要です。今回の統合ビルドではリンク前にNVCCのエラーが発生しました。

### コンパイル方法の選び方

同じオプションのファイルは `--outdir` でまとめます。オプションが異なるジョブは `--next` でつなぐと、同じCUDAコンテキストを再利用できます。ジョブは順番に実行され、最初のエラーで停止します。工程別の時間は `--profile` で確認できます。

[GPU版C++](docs/cpp.md)はテンプレート、コンテナー、継承、仮想関数の一部に対応しています。任意のSTLヘッダー、完全なRTTI、汎用C++ ABI互換は未完成です。`--cxx-backend=host` を明示すると、翻訳単位全体をインストール済みのC++コンパイラに渡します。Windows版はLLP64とMicrosoft x64呼び出し規約を使用します。同梱Cヘッダーは一部に限られ、WindowsではSEH巻き戻し情報の生成と常駐モードに未対応です。

## Quick start

**Windows x64** · Open Visual Studio 2022 x64 Developer PowerShell in the extracted ZIP. Keep `bin` and `include` together. The examples use an NVIDIA GPU with a compatible driver and the MSVC linker.

ZIPを展開し、展開先でVisual Studio 2022のx64 Developer PowerShellを開きます。`bin` と `include` は同じ階層に置きます。対応するNVIDIAドライバーとMSVCリンカーを使用します。

```powershell
$cc = ".\bin\gpucc.exe"
& $cc tests\win64_min.c -o answer.exe
.\answer.exe
$LASTEXITCODE  # 42

& $cc --profile --cxx-backend=gpu -c tests\cpp_scalar_pairs.cpp -o pairs.obj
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

## Verification · 検証

The v0.2.3 Windows build passed [31 tests](_docs/2026-12-31_Parser_Workers_Codex.md). The figures below are the v0.2.2 baseline.

v0.2.3のWindows版は全31試験に合格しました。以下の速度は前版の測定値です。

On an RTX 5060 Ti running Strata concurrently, the median warm compile of `cpp_scalar_pairs.cpp` fell from 412 to 345 ms against commit `281eee6`. Reversing the run order gave 415 and 341 ms. These figures cover one file. Each run excluded the first compile and measured four more.

Strata実行中のRTX 5060 Tiで、`cpp_scalar_pairs.cpp` のコンパイル時間の中央値は変更前の `281eee6` で412 ms、変更後で345 msでした。実行順を逆にした場合は変更前415 ms、変更後341 msです。初回を除く各4回の測定値で、対象はこの1ファイルです。

The two-template fixture checks 16 ordered type pairs per function. In standalone and batch builds, all 8,224 results matched MSVC bit for bit. The RTX 3080 and RTX 5060 Ti produced identical objects for this fixture.

2本の関数テンプレートでそれぞれ16通りの型の組み合わせを検査しました。単独・一括コンパイルの両方で、実行結果8,224件がMSVCとビット単位で一致しました。この試験のオブジェクトはRTX 3080とRTX 5060 Tiで同一です。

[Strict floating point · 浮動小数点](docs/cuda.md#floating-point-verification) — `--fp-strict` preserves subnormals and rounds to nearest with ties to even for supported operations. Full IEEE 754 conformance and whole-model Strata inference remain unverified. 対応演算では非正規化数を保持し、最近接偶数丸めを使います。IEEE 754への完全準拠とStrataの実モデル推論は未検証です。

[Measure compilation time · 性能の測り方](docs/benchmarks.md) · [C++ test record · C++検証記録](_docs/2026-12-30_CPP_Scalar_Pairs_Codex.md) · [Strata launch tests · 起動試験](_docs/2026-12-30_Strata_Split_Launchers_Codex.md)

## Further reading · 関連資料

[Architecture · 設計](docs/architecture.md) · [Linux kernel · カーネル](docs/linux-workflow.md) · [Boot · 起動](docs/linux-kernel.md) · [Daemon · 常駐モード](docs/daemon.md) · [Benchmarks · 過去の計測](docs/benchmarks.md)

## Licence · ライセンス

Hakua GPU Compiler is distributed under the [Apache Licence 2.0](LICENSE). Code inherited from [kklemon/gpucc](https://github.com/kklemon/gpucc) retains its [MIT notice](LICENSE-MIT). See [NOTICE](NOTICE) for attribution.

本プロジェクトは [Apache License 2.0](LICENSE) で配布します。上流から引き継いだコードの [MIT 許諾文](LICENSE-MIT) と[帰属表示](NOTICE)を同梱しています。

Hakua artwork · 猫耳はくあの原画 — [zapabob/Strata](https://github.com/zapabob/Strata/blob/b67903fd49f748efe8fb8e5a0cd80910bf9d9dd2/docs/media/hakua-v0134a-nekomimi-release.jpg)
