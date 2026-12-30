![Hakua GPU Compiler · C / C++ / CUDA · 猫耳はくあ](docs/assets/hakua.svg)

# Hakua GPU Compiler

[English (UK)](#english-uk) · [日本語](#日本語) · [C++](docs/cpp.md) · [CUDA](docs/cuda.md) · [Strata](docs/strata.md) · [Apache 2.0](LICENSE)

## English (UK)

**Hakua GPU Compiler (`gpucc`) uses an NVIDIA GPU to compile C and a subset of C++ for x86-64, and CUDA kernels to PTX.** You can build a CPU program, generate a GPU kernel, or compile several source files in one invocation to share the cost of starting CUDA.

| Source | What gpucc produces | Where it runs |
| --- | --- | --- |
| C99 and selected GNU C extensions | AMD64 COFF on Windows or ELF64 on Linux | x86-64 CPU |
| A subset of C++ | Native objects via the GPU C pipeline | x86-64 CPU |
| A subset of CUDA | PTX for SM 86 or SM 120, with an optional Driver API launch header | NVIDIA GPU |

The host reads files, submits work and links executables. The GPU parallelises preprocessing, tokenisation, parsing and code generation. Independent C++ functions and CUDA kernels can be compiled concurrently. The default C++ backend reports unsupported code. Choose `--cxx-backend=host` explicitly to use the installed C++ compiler for a whole translation unit.

### Build your first program

On Windows, open **Visual Studio 2022 x64 Developer PowerShell** at the repository root. Put CUDA Toolkit 13.5, CMake 3.31 and Ninja on your path. The preset targets the RTX 3080 and RTX 5060 Ti.

```powershell
cmake --preset win-cuda
cmake --build build-win -j1
.\build-win\gpucc.exe tests\win64_min.c -o build-win\answer.exe
.\build-win\answer.exe
$LASTEXITCODE  # 42
ctest --test-dir build-win --output-on-failure
```

On Linux x86-64, install the CUDA Toolkit and a host C compiler for linking. The Makefile detects the GPU architecture with `nvidia-smi`.

```sh
make -j"$(nproc)"
make test
./build/gpucc tests/win64_min.c -o answer
./answer
echo $?  # 42
```

### Compile a batch or select a kernel

Use one language and one set of flags per invocation. These examples use the Windows build.

```powershell
.\build-win\gpucc.exe -c --outdir build-win\cpp --profile tests\cpp_templates.cpp tests\cpp_ranges.cpp
.\build-win\gpucc.exe --device-only --outdir build-win\ptx --profile tests\ptx_kernels.cu
.\build-win\gpucc.exe --device-entry=reverse_blocks -arch=sm_120 tests\ptx_kernels.cu -o build-win\selected.ptx
```

The last command selects `reverse_blocks` from the sample. Repeat the option to select up to 16 kernels. Named selection scans each translation unit using 128 blocks of 128 threads. Only selected definitions are compiled.

For a single file, add `--emit-host` and change the output to `selected.launch.hpp`. GPUCC parses up to 16 selected signatures in parallel, including any `--device-helper` definitions. Compile the header as C++17 and link the CUDA Driver API. With a current CUDA context, call `gpucc_generated::load(&module)`, then `gpucc_generated::invoke_reverse_blocks` with the module, grid, block, shared bytes, stream and kernel arguments. The driver JIT compiles the embedded PTX. This path needs no NVCC invocation. With `--device-only --emit-host`, literal template launches generate functions such as `specialize_choose_4`. External maths functions require separate device linking and cannot be embedded this way.

GPU C++ and CUDA batches allow up to 96 files per wave. Reduce `--batch-size` if memory is tight. Earlier waves may have written files when a later wave fails. For C, set `GPUCC_TRACE=1` to see the parse grid and scratch allocation. The parser chooses one, two or four lanes per warp. To benchmark other limits, use `GPUCC_PARSE_LPW=1` to `8` and `GPUCC_PARSE_WPS=2` to `24`. Grid size alone cannot tell you how many threads run at once.

Use `--next` between independent jobs to reuse one CUDA context. Each job has its own flags. Jobs run in order, with GPU parallelism inside each batch. Use `-c` for C and C++. Linking and the host C++ backend are excluded. The first failure stops the sequence.

```powershell
.\build-win\gpucc.exe -c tests\win64_min.c -o build-win\tiny.obj --next -c tests\cpp_ranges.cpp -o build-win\ranges.obj --next --fp-strict tests\fp_ops.cu -o build-win\ops.ptx
```

For CUDA binary32 and binary64 arithmetic, `--fp-strict` requests round-to-nearest, ties-to-even, preserves subnormals and rejects approximate maths. Explicit `fmaf` and `fma` round once. Strict mode rounds literals directly. Add `--fp-literals=nvcc` to round decimal float literals via binary64 as observed with NVCC 13.5. See [floating-point verification](docs/cuda.md#floating-point-verification) for the scope and limitations.

### Build Strata on Windows

The [combined CMake hook](docs/strata.md#build-with-gpuir-as-well-as-gpucc) also builds the Rust GGUF inspection helper with GPUIR. CUDA compiles `scalar_bytes`, and LLVM compiles the remaining Rust functions. Strata Terminal uses this helper when explicitly enabled.

The [Strata guide](docs/strata.md) explains how to use gpucc without editing the engine checkout. The CMake hook compiles the ten bundled Zstd decoder sources together. Six optional settings extend its scope.

| CMake option | Work assigned to gpucc |
| --- | --- |
| `GPUCC_STRATA_S2=ON` | S2 dequantisation and matrix–vector multiplication |
| `GPUCC_STRATA_NORM=ON` | Two weighted RMSNorm specialisations |
| `GPUCC_STRATA_GDN=ON` | All five Gated DeltaNet preprocessing kernels |
| `GPUCC_STRATA_GR=ON` | GR post-processing, including both fused and separate rounding in the gated reduction |
| `GPUCC_STRATA_ELEMENTWISE=ON` | Packed embedding lookup, scaling, addition, SiLU, FP16 and BF16 conversion, GDN gating and weighted RMSNorm |
| `GPUCC_STRATA_ENTRIES=ON` | Two Hy4 kernels and five NCX kernels from the original mixed source files |

The last option separates the seven kernel bodies from the large host files. Editing a body without changing its declaration lets Ninja reuse the host object. MSVC and NVCC still compile the remaining code. A clean Strata build can take considerably longer than an incremental one.

### Compatibility and releases

- The [C++ guide](docs/cpp.md) covers inheritance, virtual dispatch, templates, object lifetimes, exceptions and the supported library operations. Arbitrary vendor STL headers, full RTTI and general C++ ABI compatibility remain incomplete.
- The [CUDA guide](docs/cuda.md) covers multidimensional launches, shared memory above 48 KiB and PTX validation. Hardware tests may skip unavailable devices.
- Win64 uses LLP64, the Microsoft x64 calling convention and `link.exe`. Keep the bundled `include` directory beside the build directory or set `GPUCC_INCLUDE_DIR`. The headers cover part of the C library. Windows lacks daemon mode, GNU archives, GAS fallback, custom sections and SEH unwind metadata.
- The [Windows alpha](https://github.com/zapabob/hakua-gpu-compiler/releases/tag/v0.1.0-alpha.1) predates the Strata integration and newer RTTI support. Build from source to try the features described here.

## 日本語

**Hakua GPU Compiler（`gpucc`）は、NVIDIA GPU 上で C と C++ の一部を x86-64 向けにコンパイルし、CUDA カーネルから PTX を生成します。** 複数のソースを一度に渡すと、CUDA の初期化を共有できます。

| 入力 | 出力 | 実行先 |
| --- | --- | --- |
| C99 と一部の GNU C 拡張 | Windows では AMD64 COFF、Linux では ELF64 | x86-64 CPU |
| C++ の対応範囲内のコード | GPU 上で C に変換して生成したオブジェクト | x86-64 CPU |
| CUDA の対応範囲内のコード | SM 86、SM 120 用の PTX。Driver API 用の起動ヘッダーも生成可能 | NVIDIA GPU |

ホストはファイルの読み込み、GPU への処理の投入、リンクを担当します。GPU は前処理、字句解析、構文解析、コード生成を並列に進めます。独立した C++ 関数や CUDA カーネルは同時にコンパイルできます。既定の C++ バックエンドは未対応のコードをエラーとして報告します。翻訳単位全体を既存の C++ コンパイラに任せる場合は `--cxx-backend=host` を指定します。

### 最初のプログラムを動かす

Windows では、リポジトリ直下で **Visual Studio 2022 x64 Developer PowerShell** を開き、CUDA Toolkit 13.5、CMake 3.31、Ninja にパスを通します。プリセットの対象は RTX 3080 と RTX 5060 Ti です。

```powershell
cmake --preset win-cuda
cmake --build build-win -j1
.\build-win\gpucc.exe tests\win64_min.c -o build-win\answer.exe
.\build-win\answer.exe
$LASTEXITCODE  # 42
ctest --test-dir build-win --output-on-failure
```

Linux x86-64 では CUDA Toolkit とリンク用の C コンパイラを用意します。Makefile が `nvidia-smi` で GPU のアーキテクチャを検出します。

```sh
make -j"$(nproc)"
make test
./build/gpucc tests/win64_min.c -o answer
./answer
echo $?  # 42
```

### 複数ファイルの処理とカーネルの選択

同じ言語、同じコンパイルオプションのソースをまとめて渡します。以下は Windows での実行例です。

```powershell
.\build-win\gpucc.exe -c --outdir build-win\cpp --profile tests\cpp_templates.cpp tests\cpp_ranges.cpp
.\build-win\gpucc.exe --device-only --outdir build-win\ptx --profile tests\ptx_kernels.cu
.\build-win\gpucc.exe --device-entry=reverse_blocks -arch=sm_120 tests\ptx_kernels.cu -o build-win\selected.ptx
```

最後の例ではサンプル内の `reverse_blocks` を選択します。オプションを繰り返すと最大 16 本まで選べます。GPU が翻訳単位ごとに 128 ブロック × 128 スレッドで定義を検索し、選択したカーネルだけをコンパイルします。

単一ファイルでは `--emit-host` を追加して出力を `selected.launch.hpp` にすると、NVCC を呼び出さずに起動できます。`--device-helper` を含めて最大 16 関数の引数を並列解析します。生成ヘッダーを C++17 でコンパイルし、CUDA Driver API をリンクします。CUDA コンテキストを設定し、`gpucc_generated::load(&module)` を呼ぶと、ドライバーが埋め込み PTX を JIT コンパイルします。`gpucc_generated::invoke_reverse_blocks` にはモジュール、グリッド、ブロック、共有メモリのバイト数、ストリーム、カーネル引数を順に渡します。`--device-only --emit-host` では、リテラルで指定したテンプレート引数ごとに `specialize_choose_4` などの関数を生成します。外部数学関数を使う場合は別途デバイスリンクが必要です。

GPU 版 C++ と CUDA は一度に最大 96 ファイルを処理します。メモリが足りない場合は `--batch-size` を小さくしてください。途中で失敗した場合、それまでの出力は残ります。C では `GPUCC_TRACE=1` で構文解析のグリッドと作業メモリを確認できます。通常は 1 ワープあたり 1、2、4 レーンを自動選択します。比較計測では `GPUCC_PARSE_LPW` を 1～8、`GPUCC_PARSE_WPS` を 2～24 に設定できます。実際の同時実行数はレジスターや共有メモリの使用量にも左右されます。

独立した処理を `--next` で区切ると、CUDA の初期化を共有できます。オプションは処理ごとに指定します。各処理は順に実行し、バッチの内部を GPU で並列化します。C と C++ には `-c` が必要です。リンクとホスト版 C++ は対象外で、最初の失敗で停止します。

```powershell
.\build-win\gpucc.exe -c tests\win64_min.c -o build-win\tiny.obj --next -c tests\cpp_ranges.cpp -o build-win\ranges.obj --next --fp-strict tests\fp_ops.cu -o build-win\ops.ptx
```

CUDA の単精度・倍精度演算では、`--fp-strict` で最近接偶数丸めを指定し、非正規化数を保持して近似演算を拒否します。明示した `fmaf` と `fma` は丸めを 1 回だけ行います。定数は指定された精度へ直接丸めます。NVCC 13.5 で観測した挙動に合わせて単精度の十進定数を倍精度経由で丸めるには、`--fp-literals=nvcc` を併用します。[浮動小数点の検証範囲](docs/cuda.md#floating-point-verification)も参照してください。

### Windows で Strata をビルドする

[GPUCC と GPUIR を併用する CMake 設定](docs/strata.md#build-with-gpuir-as-well-as-gpucc)では、GGUF を検査する Rust ヘルパーもビルドできます。GPUIR が CUDA 上で `scalar_bytes` をコンパイルし、残りの Rust 関数は LLVM が担当します。Strata Terminal で明示的に有効化すると、このヘルパーを使用します。

[Strata 連携ガイド](docs/strata.md)の手順で、エンジンのソースを変更せずに導入できます。CMake の連携機能は同梱の Zstd デコーダーの C ソース 10 本をまとめてコンパイルします。以下の設定で GPU に任せる処理を追加できます。

| CMake オプション | gpucc が担当する処理 |
| --- | --- |
| `GPUCC_STRATA_S2=ON` | S2 の逆量子化と行列ベクトル積 |
| `GPUCC_STRATA_NORM=ON` | 重み付き RMSNorm の特殊化 2 種類 |
| `GPUCC_STRATA_GDN=ON` | Gated DeltaNet 前処理の全 5 カーネル |
| `GPUCC_STRATA_GR=ON` | GR 後処理の 5 エントリー。ゲート付き集約の融合演算と個別丸めの両方に対応 |
| `GPUCC_STRATA_ELEMENTWISE=ON` | 埋め込みの展開、スケーリング、加算、SiLU、FP16・BF16 への変換、GDN ゲート、重み付き RMSNorm |
| `GPUCC_STRATA_ENTRIES=ON` | 元の Hy4 ファイルから 2 本、NCX ファイルから 5 本のカーネル |

最後の設定では、カーネル 7 本の本体を大きなホストファイルから分離します。宣言を変えずに本体だけを編集した場合、Ninja はホスト側のオブジェクトを再利用できます。残りの処理には MSVC と NVCC を使うため、初回は差分ビルドより時間がかかります。

### 対応範囲とリリース

- [C++ ガイド](docs/cpp.md)では継承、仮想関数、テンプレート、オブジェクトの生存期間、例外、標準ライブラリの対応範囲を説明しています。任意のベンダー製 STL ヘッダー、完全な RTTI、一般的な C++ ABI 互換性は未対応です。
- [CUDA ガイド](docs/cuda.md)では多次元起動、48 KiB を超える共有メモリ、PTX の検証を扱います。対象の GPU がない場合、実機試験はスキップされることがあります。
- Win64 は LLP64、Microsoft x64 呼び出し規約、`link.exe` を使います。同梱の `include` をビルドディレクトリの隣に置くか、`GPUCC_INCLUDE_DIR` を設定します。C ライブラリの対応は一部です。Windows ではデーモン、GNU アーカイブ、GAS への切り替え、独自セクション、SEH アンワインド情報は利用できません。
- [Windows アルファ版](https://github.com/zapabob/hakua-gpu-compiler/releases/tag/v0.1.0-alpha.1)は Strata 連携や RTTI 拡張より前の版です。ここで紹介した機能を試す場合はソースからビルドしてください。

## Further reading · 関連資料

[Architecture · 設計](docs/architecture.md) · [Linux kernel · カーネル](docs/linux-workflow.md) · [Boot · 起動](docs/linux-kernel.md) · [Daemon · 常駐モード](docs/daemon.md) · [Benchmarks · 過去の計測](docs/benchmarks.md)

## Licence · ライセンス

Hakua GPU Compiler is distributed under the [Apache Licence 2.0](LICENSE). Code inherited from [kklemon/gpucc](https://github.com/kklemon/gpucc) retains its [MIT notice](LICENSE-MIT). See [NOTICE](NOTICE) for attribution.

本プロジェクトは [Apache License 2.0](LICENSE) で配布します。上流から引き継いだコードの [MIT 許諾文](LICENSE-MIT) と[帰属表示](NOTICE)を同梱しています。

Hakua artwork · 猫耳はくあの原画 — [zapabob/Strata](https://github.com/zapabob/Strata/blob/b67903fd49f748efe8fb8e5a0cd80910bf9d9dd2/docs/media/hakua-v0134a-nekomimi-release.jpg)
