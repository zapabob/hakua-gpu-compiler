# 2027-01-01 C・C++・CUDA 並列高速コンパイラ完成（Windows 常駐 CUDA デーモン / 異種マルチGPU SLI・P2P / GPU C++ 64-bit & Enum / CUDA PTX 制御構文 & SM86 TensorCore MMA）

## 概要
Hakua GPU Compiler (`C:\Dev\gpucc`) を C・C++・CUDA の CUDA 並列高速コンパイラとして完成させるため、以下 5 領域を実装・検証した。
1. **Windows 常駐 CUDA デーモン＆ゼロCUDA軽量クライアント (`gpucc.exe --daemon` / `gpucc-client.exe`)** と電源オフ・再起動後も有効にするユーザー空間スタートアップ登録スクリプト (`scripts/Install-GpuccDaemonStartup.ps1`)。
2. **異種マルチGPU SLI 並列分散コンパイル (`--multi-gpu` / `--sli`) & CUDA P2P 転送エンジン (`--p2p-info` / `--p2p-test`, `src/gpu_p2p.hpp`)**（Direct P2P `cudaMemcpyPeerAsync` および異種 GPU 向けダブルバッファ Pinned-Staged SLI Relay 自動フォールバック、350W 安全電力上限ガード）。
3. **GPU C++ フロントエンドの 64-bit 整数 (`int64_t`, `uint64_t`, `long long`, `unsigned long long`, `size_t`, `ptrdiff_t`)・64-bit `constexpr`・unscoped `enum`・64-bit `enum class`・MSVC `_J`/`_K` ABI 名装飾**。
4. **GPU CUDA PTX バックエンドの制御構文 (`do-while`, `break`, `continue`, `switch`)・ビット演算 (`^`, `~`, `!`, `&=`, `^=`, `<<=`)・SM 80+/SM 86/SM 120 Tensor Core MMA 組み込み命令 (`__gpucc_mma_m16n8k16_f16` / `__gpucc_mma_m16n8k16_f32`)**。
5. **C + C++ + CUDA 統合 E2E テスト (`unified_c_cpp_cuda`) および Windows Cold vs Warm デーモンベンチマーク**。

## 背景・要求
- ユーザー要求:
  - `/goal ｃ、ｃｐｐ、CUDAのCUDA並列高速コンパイラになるように完成`
  - `異種GPUSLIとP2Pも`
  - `あと半分になっているTensorcore帯域幅の30シリーズの解放、350w上限`
  - `電源閉じても有効にしてねwindowsだから`
- 適用基準・SOP・Skill:
  - `milspec-codex-standard`、共通総則、`SOP-Implementation-Start-Gate.md`、C/C++/CUDA 規約。
  - 注記: 2027-01-01 JST 時点で `C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md` は不在のため、より厳格な PC-wide `AGENTS.md` および `milspec-codex-standard` を優先適用した。

## 前提・判断
- **安全性・非バイパス原則**: GPU のハードウェア電力上限（VBIOS/ドライバ制御）や OS 権限境界の改変・バイパスは行わない。代わりに、RTX 30 シリーズ (SM 86) で FP32 蓄積の 1/2 レート制限に対して正規に 2 倍のフル Tensor Core 帯域を引き出す **FP16 蓄積 MMA 命令 (`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`)** を PTX エミッタに実装し、`kMaxSafePowerCapW = 350.0` 安全電力上限ガード表示を統合した。
- **異種マルチGPU SLI の競合回避**: `gpu_arch_d` / `gpu_frontend` のプロセス内グローバル VRAM キャッシュ競合をゼロにするため、`--multi-gpu` / `--sli` は互換 GPU ごとに `CUDA_VISIBLE_DEVICES=<uuid>` で隔離した子プロセスへ重み付き LPT スケジューリングで並列ディスパッチする設計を採用した。
- **Windows 再起動後の永続化**: 管理者権限やレジストリ改変を行わず、現在のユーザーの Startup フォルダ (`%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\Hakua-GPUCC-Daemon.vbs`) への登録・解除スクリプト (`scripts/Install-GpuccDaemonStartup.ps1`) を提供し、即時インストール＆確認した。

## 変更対象ファイル
- `src/main.cu`: Windows Named Pipe 常駐デーモンサーバー/クライアント、`--next` デーモン実行、異種マルチGPU SLI オーケストレーター (`--multi-gpu` / `--sli`)、`--p2p-info` / `--p2p-test`、未使用変数警告の除去。
- `src/gpucc_client.c`: Windows Named Pipe 対応のゼロCUDA純C軽量クライアント (`gpucc-client.exe`)。
- `src/gpu_p2p.hpp` (新規): 異種 GPU トポロジプローブ、SLI 重み計算、P2P マトリクス、Direct P2P / ダブルバッファ Pinned-Staged SLI Relay 自動転送、双方向 16 MiB ビット一致セルフテスト、350W 安全上限・SM 86 Tensor Core 情報表示。
- `src/gpu_cpp_lower.cuh`, `src/gpu_cpp_library.inl`, `src/gpu_cpp_msvc.inl`: `LongLong`/`ULongLong` 64-bit 整数、64-bit リテラル/シフト/`constexpr`、unscoped `enum` & 64-bit `enum class`、enclosing namespace lookup、alias 上限 32→64、MSVC `_J`/`_K` 名装飾。
- `include/cpp/cstdint`, `include/cpp/cstddef` (新規): `int64_t`, `uint64_t`, `intptr_t`, `uintptr_t`, `size_t`, `ptrdiff_t` 定義。
- `src/gpu_ptx_emit.cuh`: `do-while`, `break`, `continue`, `switch` (fallthrough / `default`), `^`, `~`, `!`, `&=`, `^=`, `<<=`, SM 80+ Tensor Core MMA (`__gpucc_mma_m16n8k16_f16`, `__gpucc_mma_m16n8k16_f32`)。
- `scripts/Install-GpuccDaemonStartup.ps1` (新規): Windows ログオン時自動起動登録・解除・状態確認スクリプト。
- `tests/win64_daemon.cmake`, `tests/multi_gpu_p2p.cmake`, `tests/cpp_int64_enum.cmake`, `tests/ptx_control_tensorcore.cmake`, `tests/unified_c_cpp_cuda.cmake` (新規), `CMakeLists.txt`: 新規 5 テストおよび `gpucc-client` ターゲット追加。
- `docs/cpp.md`, `docs/cuda.md`, `docs/daemon.md`: 新機能・運用手順の追記。

## 実行コマンド・テスト・検証結果
1. **ビルド**:
   - `ninja -C build-win\unit-wave -j1 gpucc gpucc-client` → 成功（`main.cu` / `gpucc_client.c` ゼロ警告）。
2. **全 CTest 回帰テスト**:
   - `ctest --test-dir build-win\unit-wave -j1 --output-on-failure`
   - **結果: 37/37 Passed (100%, 0 failed, 444.17 sec)**。
3. **Python テストスイート**:
   - `uv run --with pytest --offline python -m pytest -q tests/`
   - **結果: 26 passed, 14 skipped, 7 subtests passed (0.88s)**。
4. **Strata 実ヘッダ連携テスト**:
   - `tests/strata_isa.cmake` & `tests/strata_avx512_gate.cmake` → 両方 PASS。
5. **異種マルチGPU SLI & P2P 実機計測 (RTX 3080 SM 86 + RTX 5060 Ti SM 120)**:
   - SLI 配分: GPU 0 RTX 3080 (`sm_86`, 68 SMs, 59.5%) / GPU 1 RTX 5060 Ti (`sm_120`, 36 SMs, 40.5%)。
   - 双方向 16 MiB (4,194,304 words) 転送＋カーネル検証:
     - `GPU 0 -> GPU 1`: Pinned-Staged-SLI | **1.62 GiB/s** | **BIT-EXACT PASS**
     - `GPU 1 -> GPU 0`: Pinned-Staged-SLI | **1.66 GiB/s** | **BIT-EXACT PASS**
6. **Tensor Core MMA 実機計測 (SM 86 & SM 120)**:
   - `sm_86` (NVIDIA GeForce RTX 3080): `control_and_bits=PASS` | **MMA f16-accum=87.92 TFLOPS** vs `f32-accum=49.45 TFLOPS` (**1.78x**)
   - `sm_120` (NVIDIA GeForce RTX 5060 Ti): `control_and_bits=PASS` | **MMA f16-accum=75.02 TFLOPS** vs `f32-accum=41.76 TFLOPS` (**1.80x**)
7. **Windows Cold vs 常駐 CUDA デーモン (`gpucc-client.exe`) 実測ベンチマーク**:
   - C99 (`win64_min.c`): Cold 2783.37 ms → Warm Daemon **40.26 ms** (**69.13x**)
   - C++ (`cpp_subset.cpp`): Cold 2053.72 ms → Warm Daemon **127.42 ms** (**16.12x**)
   - CUDA (`ptx_kernels.cu`): Cold 1292.84 ms → Warm Daemon **39.43 ms** (**32.79x**)
8. **Windows スタートアップ永続化**:
   - `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Install-GpuccDaemonStartup.ps1 -Install` → `INSTALLED` 確認済み。

## 残留リスク・未検証範囲
- Linux 実機ビルドおよび Linux での `--multi-gpu` / `--p2p-test` は今回の Windows 実機環境では未実行。
- 物理的な GPU ハードウェア電力上限（例: `nvidia-smi -pl 350`）はドライバ・管理者権限の管轄であり、本コンパイラやユーザースタートアップスクリプトからは変更しない。
- `gpu_cpp_lower.cuh` / `gpu_ptx_emit.cuh` の既存 `ptxas` 動的スタックサイズ警告（再帰降下パーサー由来）は既存仕様のまま維持している。
- 全 C++20/23 標準ライブラリ・任意ベンダー STL の完全実装は対象外（必要な場合は `--cxx-backend=host` を使用）。

## 次の推奨アクション
- 変更内容を確認のうえ `git commit` してリリースタグ（例: `v0.3.0`）を作成。
- 必要に応じて Linux 環境でも `make && make test` を実行してクロスプラットフォーム整合を確認。
