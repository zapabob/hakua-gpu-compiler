# Hakua GPU Compiler 開発手順書

2026-12-30 時点の基準は [v0.2.2](https://github.com/zapabob/hakua-gpu-compiler/releases/tag/v0.2.2)（main、4e01302）。Windows の実行ファイル名は gpucc.exe。開発はここで一時中断した。再開時は **Strata 併用中の RTX 3080 でコンパイル時間が延びる原因の切り分け** から始める。GPU 選択やスタック設定はまだ変更していない。

## 1. 作業状態を確認する

VS 2022 の Developer PowerShell（x64）で実行する。既存の変更、ビルド、公開処理があれば、出力と終了状態を調べてから再実行を判断する。

```powershell
Set-Location C:\Dev\gpucc
git status -sb
git log -1 --decorate --oneline
git remote -v
git ls-remote origin refs/heads/main 'refs/tags/v0.2.2^{}'
Get-Process gpucc,ninja,nvcc,ctest,git,gh,strata -ErrorAction SilentlyContinue
nvidia-smi --query-gpu=name,uuid,memory.free,utilization.gpu --format=csv
```

公開先は origin（zapabob/hakua-gpu-compiler）。fork-backup と upstream には書き込まない。ほかのセッションの Strata は停止せず、作業ツリーも変更しない。

この PC ではホームと .codex の AGENTS.md、_docs/prompts/CLAUDE-FABLE-5.md、milspec-codex-standard、共通 SOP と Implementation Start Gate、対象言語の SOP を確認する。正本が欠けていれば記録し、より厳しい適用基準を維持する。

## 2. 変更範囲を決める

| 対象 | 読む資料と起点 | 最初の確認 |
|---|---|---|
| C・Win64 | [設計書](../_docs/2026-12-30_Phase1_Windows_COFF_Design_Antigravity.md)、src/gpu_coff.cuh | main の終了値、COFF、C99 |
| C++ | [対応範囲](cpp.md)、src/cpp.cu、src/gpu_cpp_lower.cuh、src/gpu_cpp_templates.inl | GPU バックエンドを明示し MSVC と比較 |
| CUDA | [PTX とホスト起動](cuda.md)、src/gpu_ptx_emit.cuh | 両 SM の生成、アセンブル、実機実行 |
| 共通処理 | [構成](architecture.md)、src/main.cu、[計測方法](benchmarks.md) | 単発と連続ジョブの結果を比較 |
| Strata | [統合手順](strata.md) | GPUCC が生成した部分と外部ツールの担当を区別 |

不具合は先に最小入力と期待値を tests に追加する。通常系、境界、未対応入力の診断を確認する。浮動小数点の変更では符号付きゼロ、非正規数、丸め、無限大、NaN の比較条件を明記する。

## 3. Windows 版をビルドする

CUDA Toolkit 13.5、MSVC 19.44、CMake 3.31.6、Ninja を使用。以下は現在のシェルだけに適用される。各コマンドでエラーが出たら、その時点で原因を確認する。

```powershell
$env:Path = "$HOME\strata-tools\cmake-3.31.6-windows-x86_64\bin;$HOME\strata-tools\bin;$env:Path"
Get-Command cl,nvcc,cmake,ninja,ctest,ptxas,uv
cmake --preset win-cuda
if ($LASTEXITCODE) { throw 'configure failed' }
cmake --build build-win -j1
if ($LASTEXITCODE) { throw 'build failed' }
ctest --test-dir build-win -N
```

プリセットは Release、SM 86 と 120。-j1 はホストのビルド負荷を抑える指定。生成したコンパイラ内部の CUDA 並列度は別に計測する。

## 4. 動作確認と回帰試験

空き VRAM を確認してから実行する。生成物は毎回別のディレクトリに置く。

```powershell
$cc = '.\build-win\gpucc.exe'
$out = New-Item -ItemType Directory -Path ("build-win\check-" + (Get-Date -Format yyyyMMdd-HHmmss)) -ErrorAction Stop
& $cc tests\win64_min.c -o "$out\answer.exe"
if ($LASTEXITCODE) { throw 'C compile failed' }
& "$out\answer.exe"
if ($LASTEXITCODE -ne 42) { throw 'C result mismatch' }
& $cc --profile --cxx-backend=gpu -c tests\cpp_scalar_pairs.cpp -o "$out\pairs.obj"
if ($LASTEXITCODE) { throw 'C++ compile failed' }
Get-FileHash "$out\pairs.obj"
foreach ($sm in 86,120) {
    & $cc --device-entry=reverse_blocks "-arch=sm_$sm" tests\ptx_kernels.cu -o "$out\reverse-$sm.ptx"
    if ($LASTEXITCODE) { throw "PTX generation failed for $sm" }
    ptxas "-arch=sm_$sm" "$out\reverse-$sm.ptx" -o "$out\reverse-$sm.cubin"
    if ($LASTEXITCODE) { throw "assembly failed for $sm" }
}
ctest --test-dir build-win -V -j1 --output-log "$out\ctest.log"
if ($LASTEXITCODE) { throw 'regression failed' }
```

ログでスキップと実機の実行対象を確認する。両 GPU の実行確認には両方が見える環境を使う。v0.2.2 は合計 31 試験に合格した。[公開時の記録](../_docs/2026-12-30_Hakua_v0.2.2_Codex.md) と [C++ 比較記録](../_docs/2026-12-30_CPP_Scalar_Pairs_Codex.md) にハッシュと条件がある。特定入力の一致だけでは全入力の IEEE 754 準拠、任意の STL、標準 C++ ABI、Strata 全体の GPU ネイティブビルドを保証できない。

## 5. 次の調査と引き継ぎ

1. 前回は Strata 併用時に SM 86 の C++ コンパイルが約 24.1 秒かかった。VRAM 不足との因果関係は未確認。まず src/main.cu の CUDA 初期化、スタック上限、各ホストスレッドのデバイス指定を追う。再帰パーサーの必要量が未確定なのでスタックを安易に縮小しない。
2. 専用の子シェルで CUDA_VISIBLE_DEVICES に手順 1 の UUID を 1 個指定する。比較対象は同じ GPU、入力、フラグで揃える。別シェルで nvidia-smi の空き容量と使用率を記録する。空きが逼迫したら追加実行を見送る。
3. v0.2.2 の展開済み実行ファイルを Get-FileHash で公開記録と照合する。次のコマンドで変更前後を比較し、引数順を逆にして再測定する。初回とウォーム時、単独と併用を区別する。

```powershell
uv run --no-project python scripts/bench_frontend.py build-win/verify-v022/bin/gpucc.exe build-win/gpucc.exe --cpp-source tests/cpp_scalar_pairs.cpp
```

4. 出力が食い違った場合は入力・生成物・ログを保存し、速度評価を保留する。自動 GPU 選択を導入する場合は明示指定、単一 GPU、連続ジョブを回帰試験に含める。
5. _docs/YYYY-MM-DD_作業名_Codex.md に要求、判断、変更、コマンド、結果、未検証範囲、再開地点を記録する。git diff --check と対象差分を確認する。公開時は対象コミットとリモートタグを照合し、既存タグを動かさず、配布物を再取得してハッシュを確認する。
