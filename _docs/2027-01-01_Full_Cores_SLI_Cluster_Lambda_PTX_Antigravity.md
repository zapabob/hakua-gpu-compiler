# 2027-01-01 ソフトウェア CUDA コア全開最適化 (`--full-cores`)・常駐異種マルチGPU SLI クラスター・GPU C++ ラムダ式・CUDA PTX 2要素ベクトル＆BF16/TF32 MMA

## 概要
Hakua GPU Compiler (`C:\Dev\gpucc`) において、コンパイラ内部のソフトウェア並列度制限（1 ブロック 1 スレッド・ワープ内レーン上限・ワーカー上限）を解放して有効な全 SM / 全 CUDA コア（RTX 3080: 68 SMs / 8,704 コア + RTX 5060 Ti: 36 SMs / 4,608 コア = 計 104 SMs / 13,312 CUDA コア）を最大限に活用できるようにし、さらに常駐異種マルチGPU SLI デーモンクラスター、GPU C++ 非キャプチャラムダ式、CUDA PTX 2要素ベクトル・数学組み込み・BF16/TF32 Tensor Core MMA を実装・検証した。

## 背景・要求
- ユーザー要求:
  - `/goal ｃ、ｃｐｐ、CUDAのCUDA並列高速コンパイラになるように完成`
  - `非活性にされてるＣＵＤＡこあ全部開放して` → `物理ではなくソフト的に`
- 適用基準: `milspec-codex-standard`、共通総則、`SOP-Implementation-Start-Gate.md`、C/C++/CUDA 規約。

## 変更対象ファイル
- `src/gpu_cpp_lower.cuh`, `src/cpp.cu`, `src/gpu_cpp_runtime.inl`:
  - `lower` カーネルを 1 ブロック 1 スレッドから **4 ワープ/ブロック（128 スレッド = 4 並列ワーカー/ブロック）** へ拡張し、SM 常駐ワープ占有率を最大 4 倍に解放。
  - ワーカー予算を 256 固定から SM 数連動 `max(256, min(sms * 8, 1024))` へ拡張。
  - 非キャプチャラムダ式 `[] (params) { ... }` / `[] (params) -> Ret { ... }`（`LambdaDef`, `LambdaRef`, `emitLambdas`, `runtime()` 前方宣言）を実装。
- `src/arch_d.cu`:
  - `--full-cores` (`GPUCC_FULL_CORES=1`) で C99 パーサーの `parse_wps` 上限を 24→32、`GPUCC_PARSE_LPW` 上限を 8→32（48 KiB 共有メモリ制約内で自動クランプ）、VRAM スクラッチ予算を空き VRAM の 1/3 → 2/3 へ解放。
- `src/ptx.cu`, `src/gpu_ptx_emit.cuh`:
  - `emit_functions` のワープ内レーン密度を中規模バッチから引き上げ（`--full-cores` で最大 16 レーン/ワープ）。
  - 2 要素ベクトル型 (`float2`, `int2`, `uint2`, `make_*2`, `.x`/`.y`, `ld/st.global.v2.b32`)、数学組み込み (`fabsf`/`fabs`, `floorf`/`floor`, `ceilf`/`ceil`, `truncf`/`trunc`, `rintf`/`rint`, `copysignf`/`copysign`, 整数 `abs`)、BF16/TF32 Tensor Core MMA (`__gpucc_mma_m16n8k16_bf16`, `__gpucc_mma_m16n8k8_tf32`) を実装。
  - 4 要素ベクトルの診断文言 `"expected four vector components"` との後方互換を維持。
- `src/gpu_p2p.hpp`, `src/main.cu`, `src/gpucc_client.c`:
  - コンテキスト初期化ゼロの高速トポロジプローブ `probe_fast()` と、`--multi-gpu --client` / `--multi-gpu --daemon-stop`（常駐異種マルチGPU SLI デーモンクラスター）を実装。
  - `--full-cores` CLI オプションおよび `--p2p-info` の総 CUDA コア数（104 SMs / 13,312 CUDA cores）表示を追加。
- `tests/sli_daemon_cluster.cmake`, `tests/ptx_vec2_math_mma.cmake`, `tests/cpp_lambda.cmake`, `CMakeLists.txt`, `docs/cpp.md`, `docs/cuda.md`, `docs/daemon.md`:
  - 新規テスト 3 件（計 40 CTest）およびドキュメント更新。

## 検証結果
- `ninja -C build-win\unit-wave -j1 gpucc gpucc-client` → 成功。
- 主要 8 テスト一括実行:
  - `ptx_invalid`, `cpp_int64_enum`, `cpp_lambda`, `win64_daemon`, `multi_gpu_p2p`, `unified_c_cpp_cuda`, `sli_daemon_cluster`, `ptx_vec2_math_mma` → **8/8 Passed (100%)**。
- 常駐異種マルチGPU SLI デーモンクラスター（4 混在ジョブ: C99 + C++ + CUDA SM 86 + CUDA SM 120）:
  - GPU 0 (RTX 3080, 68 SMs / 8,704 cores): **`91.7 ms`**
  - GPU 1 (RTX 5060 Ti, 36 SMs / 4,608 cores): **`151.0 ms`**
  - **並列ウォールタイム: `151.6 ms`**（Cold 単一 GPU `2666.67 ms` に対し **17.6x 高速化**）。
- `ptx_vec2_math_mma`: SM 86 / SM 120 両実機で `float2 + math + BF16(16.0) + TF32(8.0) PASS`。
- `cpp_lambda`: `auto` 推論、IIFE、64-bit ラムダ、`std::sort`/`count_if`/`transform` コールバックすべて PASS。
- Python テスト: `26 passed, 14 skipped, 7 subtests passed`。
- `--full-cores --multi-gpu` C/C++/CUDA スモークテスト: PASS。

## 残留リスク・次の推奨アクション
- 新規変更分はまだ未コミット（`v0.3.0` の次期 `v0.4.0` としてコミット・タグ付け可能）。
- Linux 環境での `make && make test` は未再実行。
