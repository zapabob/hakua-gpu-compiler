# GPUCC inline PTX in the Strata Hy4 engine

## Requirement and scope
Use the four extracted kernels in the engine's existing host calls.
The external Strata tree was at ab762e9d5 (0.20.2) during configuration.
Kept its sources and installed binaries unchanged. The canonical PC
prompt was absent. Used the stricter SOP baseline and manual review.

## Implementation
scripts/StrataGPUCC.cmake registers an optional hy4_embed job when
GPUCC_STRATA_ENTRIES and GPUCC_STRATA_HY4_EMBED are both enabled. A
build-local header tree handles quoted includes from multiple parents.
Only the generated Hy4 host source gets the extra include directory.
The header set selects the directory so a removed header cannot shadow
the new checkout. The initial configure failed because the hook only
searched ../include. Added lookup of the staged gpucc-include directory
used by nested builds while retaining the release ZIP layout.

scripts/strata_entries.py requests strict mode for the header and
checks 64-bit size_t operands. tests/strata_entries.cu compares the
original NVCC kernels with the inline PTX wrappers. Updated
tests/test_strata_entries.py and docs/strata.md.

## Commands and evidence
Run in the x64 VS shell from the GPUCC root:

```bat
cmake -S C:/Dev/g246/engine -B build-win/hy-int -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=86-real;120-real" -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared -DCMAKE_PROJECT_strata_INCLUDE=C:/Dev/gpucc/scripts/StrataGPUCC.cmake -DGPUCC_EXECUTABLE=C:/Dev/gpucc/build-win/ce-test/gpucc.exe -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_UNIFIED_FAMILIES=ON -DSTRATA_GEOMETRY=flash_next -DSTRATA_PORTABLE=ON -DGPUCC_STRATA_ENTRIES=ON -DGPUCC_STRATA_HY4_EMBED=ON
cmake --build build-win/hy-int --target gpucc_entries_86_check gpucc_entries_120_check gpucc_strata_check -j1
ninja -C build-win/hy-int -j1 CMakeFiles/strata_hy4.dir/gpucc-entries/hy4_embed.kernels.cu.obj CMakeFiles/strata_hy4.dir/gpucc-entries/hy4.kernels.cu.obj
cd build-win\hy-int && link /nologo /libpath:"%CUDA_PATH%\lib\x64" /out:hy4-prod-86.exe CMakeFiles\gpucc_entries_86.dir\C_\Dev\gpucc\tests\strata_entries.cu.obj CMakeFiles\strata_hy4.dir\gpucc-entries\hy4.kernels.cu.obj CMakeFiles\strata_hy4.dir\gpucc-entries\hy4_embed.kernels.cu.obj cudart.lib cudadevrt.lib && hy4-prod-86.exe >..\hy-embed\prod-86.log 2>&1 && link /nologo /libpath:"%CUDA_PATH%\lib\x64" /out:hy4-prod-120.exe CMakeFiles\gpucc_entries_120.dir\C_\Dev\gpucc\tests\strata_entries.cu.obj CMakeFiles\strata_hy4.dir\gpucc-entries\hy4.kernels.cu.obj CMakeFiles\strata_hy4.dir\gpucc-entries\hy4_embed.kernels.cu.obj CMakeFiles\gpucc_entries_120.dir\gpucc-entries\ncx.kernels.cu.obj cudart.lib cudadevrt.lib && hy4-prod-120.exe >..\hy-embed\prod-120.log 2>&1
uv run --offline --no-project --with pytest python -m pytest tests/test_strata_entries.py -q
```

Evidence in build-win/hy-embed. int-config2.log and int-check.log show
successful configuration and tests. StrataFileReader matched 2112 bytes.
Both production objects compiled (production.log). Linked them separately
with the test drivers. prod-86.log and prod-120.log reported zero differing
elements for embedding, half, sum and fused half (36928 each) and packing
(4768). The tests include trailing guards. With GPUCC_TEST_COMPILER set
to build-win/ce-test/gpucc.exe by absolute path, pytest passed 9/9.
git diff --check passed.

Preprocessed the generated Hy4 source using nvcc -E for sm_120 with
the production include order, macros and compiler options. In
build-win/hy-int/hy4.pre.ii, each selected name has one extern declaration
and one GPUCC alias. The original gpu_launch calls remain for k_embed_hc
(1), k_add_f2h (3), k_f2h (6) and k_hyb_pack (2).

## Production host and archive
ctest --test-dir build-win/ce-test --output-on-failure -j1 passed 31/31
in 236.16 seconds (integrated-regression.log). The following steps ran
from the repository root, except the final command which changes directory:

```bat
ninja -C build-win/hy-int -j1 CMakeFiles/strata_hy4.dir/gpucc-entries/hy4.cu.obj
cmake --build build-win/hy-int --target strata_hy4 -j2
cd build-win\hy-int && link /nologo /libpath:"%CUDA_PATH%\lib\x64" /out:hy4-lib-86.exe CMakeFiles\gpucc_entries_86.dir\C_\Dev\gpucc\tests\strata_entries.cu.obj strata_hy4.lib cudart.lib cudadevrt.lib && hy4-lib-86.exe >..\hy-embed\lib-86.log 2>&1 && link /nologo /libpath:"%CUDA_PATH%\lib\x64" /out:hy4-lib-120.exe CMakeFiles\gpucc_entries_120.dir\C_\Dev\gpucc\tests\strata_entries.cu.obj strata_hy4.lib CMakeFiles\gpucc_entries_120.dir\gpucc-entries\ncx.kernels.cu.obj cudart.lib cudadevrt.lib && hy4-lib-120.exe >..\hy-embed\lib-120.log 2>&1
```

int-host.log recorded successful dual-architecture host compilation.
Compared dumpbin /symbols in host-syms.log and wrap-syms.log. The four
undefined GPUCC Hy4 embedding symbols matched the four external definitions.
library.log recorded the completed 47499138-byte strata_hy4.lib.
lib-86.log and lib-120.log again reported zero differences using the
library instead of individual wrapper objects. This does not establish
the root cause of earlier NVCC crashes on a different revision.

## Unified engine in progress
cmake -S C:/Dev/g246/engine -B build-win/hy-int -DGPUCC_STRATA_GDN=ON -DGPUCC_STRATA_GR=ON -DGPUCC_STRATA_S2=ON -DGPUCC_STRATA_NORM=ON -DGPUCC_STRATA_ELEMENTWISE=ON -DGPUCC_STRATA_ROUTING=ON -DGPUCC_STRATA_NONFINITE=ON

all-config.log and all-gen.log succeeded. Counted 33 entries across
eight modules in build-win/hy-int/gpucc-entries. The archive timestamp
was unchanged after regenerating. Started cmake --build build-win/hy-int
--target strata -j2 -- -k 0 with output in build-win/hy-embed/all-build.log.

## Remaining risks
Full Strata linking, inference, other engine revisions and performance
under a stable workload require separate validation. The published v0.2.3
compiler predates direct header support.
