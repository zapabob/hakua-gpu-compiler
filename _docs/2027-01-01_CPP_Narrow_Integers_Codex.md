# CPP-NARROW-01 先行作業の検証記録

## 背景・判断と変更
Strata Inkling2 の行ポインターを Windows x64 の GPU C++ 経路で扱う。先行作業で src/gpu_cpp_lower.cuh、src/gpu_cpp_msvc.inl、include/cpp/cstdint に符号付き・符号なしの 8/16 ビット整数、整数昇格、サイズ、定数式、固定幅行ポインターの引数と MSVC 名装飾を追加。tests/cpp_msvc.cpp、tests/cpp_msvc_host.cpp、tests/cpp_subset.cmake、tests/strata_inkling_rows.cpp と同 .cmake、docs/cpp.md、docs/strata.md が対象。中断後は完了済みのビルドと試験ログを再確認した。

## コマンド・証跡
- build-win/narrow で cl /c rows.cpp と dumpbin /symbols rows.obj により行幅の装飾を照合。
- ninja -C build-win/unit-wave -j1 gpucc 成功。ptxas スタック警告あり。
- ctest --test-dir build-win/unit-wave -R 'cpp_subset|cpp_vendor|win64_abi' --output-on-failure -j1 は build-win/narrow/tests.log で 3/3、209.38 秒。両 GPU で 65,536 値のループと行アクセスを確認。
- build-win/narrow で cmake "-Dcompiler=$PWD/../unit-wave/gpucc.exe" -Dengine=C:/Dev/g246/engine -P ../../tests/strata_inkling_rows.cmake を GPU ごとに実施。実ヘッダーと MSVC スカラー参照で dot_sk_sub64 の 8 引数呼出が成功。inkling_rows.obj SHA-256 は 2C342E6D43DA6D88BF1C671B529A6105FAA398AD474F280704BC953B0EC2732E。

## 自己レビューと残課題
スカラー試験を AVX512 本体の成功として計上しない。INK_HOST_AVX512_BUILT=1 の実翻訳単位は token 213、isa.hpp 単独は token 93 で停止。次は参照コンパイラの enum class 試験を先行させる。
