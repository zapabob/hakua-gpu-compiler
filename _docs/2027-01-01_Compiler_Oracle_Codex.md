# ORACLE-01 MSVC・NVCC 比較基準

## 背景と判断
C・C++・CUDA の GPU 並列コンパイラ開発に先立ち、NICC は文脈から NVCC と解釈。公式資料の列挙と検証済みの挙動を区別する。2027-01-01 JST 時点で指定の CLAUDE-FABLE-5.md は不在。AGENTS、deepresearch-defense-standard、milspec-codex-standard、共通・開始ゲート・Skill Selection・DeepResearch・Security・Python・C/CPP の基準を優先。MSVC 更新は現行版で目的を満たすため見送り。コンパイラ本体と他リポジトリは今回変更していない。

## 実装と出典
scripts/compiler_catalog.py で docs/oracle/sources.json 記載の Microsoft・NVIDIA 15 ページを処理。docs/oracle/inventory.csv は 3,437 行。--find はキャッシュの SHA-256 を照合して表の名称も検索。docs/oracle/.gitattributes で証跡データの改行を固定。scripts/compiler_oracle.py は資料 ID、試験入力と実行ファイルの SHA-256、バージョン、各終了コードと比較結果を記録。docs/oracle/README.md に適用範囲を記述。

## コマンド・検証結果
以下は x64 VS 環境で uv run --offline --no-project python を使用。
- scripts/compiler_catalog.py build-win/oracle-01 docs/oracle と別出力 build-win/oracle-01/replay の CSV、JSON がバイト一致。--find enum で N2347 等を確認。
- scripts/compiler_oracle.py build-win/unit-wave/gpucc.exe build-win/oracle-01/contract が 6 段階成功。ログは同ディレクトリ、results.json を docs/oracle/verified.json に保存。MSVC 19.44.35230 の演算 655,360 組、NVCC 13.5.79 の演算 2,097,152 件、定数 58 件で不一致ゼロ。元ログ run と判定強化後の contract を分離。入力・ランナーのハッシュ照合成功。
- tests/test_compiler_oracle.py は 3 試験成功。git diff --check は既存の改行警告のみ。

## ENUM-01 追加の差分試験
build-win/oracle-01/enums で cmake -Dcompiler=C:/Dev/gpucc/build-win/unit-wave/gpucc.exe -P ../../../tests/oracle_enum.cmake を実行。Strata の include/strata/quant/isa.hpp にある同名列挙子を最小化。MSVC は正常例が終了 0、暗黙変換 C2440、非修飾参照 C2065。GPUCC の正常例は token 1 expected return type で終了 1。構文未対応を負例の合格として扱わず、独立試験のまま残す。

## 自己レビュー・リスク・次の作業
完了前レビュー。agent-self-review-evolution は両スキルディレクトリに見当たらず手動点検。件数が正数なら通す初期案を撤回し、比較ラベル・分母・終了コードの一致を要求。重複、件数不足、GPU 違い、非ゼロの不一致と終了コードを拒否。検索初回は CUDA 表末尾の単行レイアウト表 3 件で失敗し、複数行の機能表に絞って再検証。資料の構造変更時は再監査が必要。数値試験の成功は全 IEEE 754 適合、全オプション対応、Strata 全体の自立ビルド、速度の証明には使わない。次は enum class の正例と拒否例を MSVC で固定し GPUCC と比較する。
