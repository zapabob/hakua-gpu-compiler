# GPUCC の互換性オラクル

**既知の差分**　[enum class の独立試験](../../tests/oracle_enum.cmake) では MSVC が正常例を実行し、暗黙変換を C2440、非修飾参照を C2065 で拒否した。GPUCC は正常例の token 1 で停止。負例は未判定。空の作業ディレクトリから `cmake -Dcompiler=C:/Dev/gpucc/build-win/unit-wave/gpucc.exe -P C:/Dev/gpucc/tests/oracle_enum.cmake` で再現できる。

2027-01-01 JST。Windows x64 の C・C++ は cl.exe、CUDA は nvcc の実行結果を基準にする。CMake は試験を組み立てる。Strata のソースをコンパイルできるか、外部コンパイラを介さずオブジェクトを生成できるか、速度が改善したかは別々に測る。

## 何を調べたか

[inventory.csv](inventory.csv) の 3,437 行は調査項目。[sources.json](sources.json) で source ごとの URL、取得した HTML の SHA-256 と抽出数を引ける。CSV はすべて文字列として読む。identifier はオプション名、命令名、提案番号など。番号のない行は表内の位置で示す。reference_context の行番号は見出しを含む HTML の tr を 1 から数える。✅ や VS の版は資料側の情報であり、GPUCC の実装状況は全行 untested から始める。id は出典キー、分類、識別子、文脈から作るため、資料更新時には対応を再確認する。

- [MSVC オプション](https://learn.microsoft.com/en-us/cpp/build/reference/compiler-options-listed-alphabetically?view=msvc-170) 249 行、浮動小数点モード 3 行、[言語・ライブラリ対応表](https://learn.microsoft.com/en-us/cpp/overview/visual-cpp-language-conformance?view=msvc-170) 576 行、標準ヘッダー 111 件。キーワード欄の識別子は C 70 件、C++ 199 件で Microsoft 拡張も含む。定義済みマクロ 89 件、x64 組み込み関数 1,257 行、呼出規約の表 5 行、PE/COFF の定数 116 件。
- [NVCC](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/) のオプション節 220 件と拡張子 10 件。転送先のオプションも含む。同名の --fmad はドライバー節と ptxas 節を区別する。
- [CUDA C++11～23](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-support.html) の機能行 216 件、拡張の節 89 件、Math API の分類 15 件。[PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/) の命令キーワード 138 件、ディレクティブ 36 件、特殊レジスター 38 件。

同じ機能の別資料での登場、複数提案を含む行、分類見出しがある。全仕様の件数や対応率の分母には使えない。命令修飾子の全組合せ、数学関数の全シグネチャ、標準ライブラリの全 API は未収録。

## 実測

[verified.json](verified.json) の cases 内の references から CSV の id を引く。これらは比較条件の根拠であり、同名オプションの受理や全仕様への準拠を証明しない。

- MSVC 19.44.35230、[/fp:strict](https://learn.microsoft.com/en-us/cpp/build/reference/fp-specify-floating-point-behavior?view=msvc-170)。binary32 と binary64 各 327,680 組。各組で C と C++ の双方を MSVC とバイト比較。リテラルはそれぞれ 19 件を固定ビット列と比較。
- NVCC 13.5.79、--fmad=false --ftz=false --prec-div=true --prec-sqrt=true。GPUCC は --fp-strict --fp-literals=nvcc。sm_86 と sm_120 の各 GPU で binary32 が 458,752 件、binary64 が 589,824 件、リテラル 10 件。NVCC カーネルと GPUCC 生成 PTX の結果を同一 GPU 上で比較。
- 全比較で不一致 0。符号付きゼロ、非正規数、無限大、NaN など選定した入力に限る。任意の丸め環境、例外フラグ、オブジェクトファイル全体のバイト一致は未確認。

## 再現手順

リポジトリ直下、x64 VS 開発者シェルで Python 3.10 以上、CMake、CUDA Toolkit と両 GPU を使用。出力は新しいディレクトリにする。--fetch-missing は公式ページを取得するためオンライン接続が必要。HTML はローカルに置く。保存済みなら同フラグを省く。公開ページは変化するため再取得結果を sources.json と照合する。

```powershell
python -X utf8 scripts/compiler_catalog.py build-win/ref-cache build-win/ref-list --fetch-missing
python -X utf8 scripts/compiler_catalog.py build-win/ref-cache build-win/ref-list --find enum
python tests/test_compiler_oracle.py
python scripts/compiler_oracle.py build-win/unit-wave/gpucc.exe build-win/ref-run-01
```

--find はローカルの原表から機能名を復元する。実測スクリプトはリポジトリ内の inventory.csv を使用し、ログと results.json を出力する。GPU 不在、終了コード異常、比較行の欠落、件数・対象の違い、不一致は失敗。新規対応時はまず資料 ID と最小再現例を結び、参照側と GPUCC の双方で実行する。次は Strata の isa.hpp で止まる enum class を対象に、基底型・名前解決・暗黙変換の拒否を確認する。
