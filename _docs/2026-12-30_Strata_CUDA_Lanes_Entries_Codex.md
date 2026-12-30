# Strata GPU compilation and separate kernel objects

## Request and decisions

Increase CUDA parallelism inside gpucc and handle the two mixed CUDA
translation units that were taking time during the unified Strata build.
Keep Ninja concurrency unchanged and leave the Strata checkout untouched.
The canonical CLAUDE-FABLE-5.md was absent. Applied the PC MILSPEC
baseline and Implementation Start Gate, Skill Selection, Security and
C/C++/Python SOPs. Used uv with Python 3.13.18 for the bridge and pytest.
Earlier shell snippets used python for text editing. No dependency changes.

## Implementation

- src/arch_d.cu gives C parser lanes independent state, scratch and queue
  jobs. Choose 1/2/4 lanes by workload, constrain by scratch and shared
  memory, and retain single-lane scheduling for short split workloads.
  src/gpu_preprocess.cuh raises parallel work limits. src/main.cu raises
  the C++ and PTX wave limit to 96.
- src/ptx_api.hpp, src/main.cu, src/ptx.cu and src/gpu_ptx_emit.cuh
  add named selection, 128 x 128 GPU token search per TU, shuffle adapters,
  checked PDL wrappers, BF16/half conversion, float math and control flow.
  PTX generation is parallel across functions. A single function's
  statements still depend on each other.
- scripts/StrataGPUCC.cmake and scripts/strata_entries.py implement
  GPUCC_STRATA_ENTRIES. gpucc reads the original Hy4 and NCX sources.
  Preserve host launches and replace selected definitions with imports.
  Package their inline PTX in separate CUDA objects. NVCC still handles
  registration, assembly, unselected templates and header kernels. Keep
  identical files unchanged so Ninja can reuse existing objects.
- Tests in tests/win64.cmake, tests/ptx_invalid.cmake, tests/strata_entries.cu
  and tests/test_strata_entries.py. Usage in README.md and docs/{cpp,cuda,strata}.md.

## Evidence

- cmake --build build-win -j1 and ctest --test-dir build-win -V -j1.
  build-win/entries-parallel.txt records 17/17 passing in 237.61 s,
  including C99 39/39, the multi-lane fixture and invalid entry handling.
- RTX 5060 Ti synthetic 2048-function C input, 20 warps/SM and one
  lane vs adaptive scheduling. 720 to 2048 grid workers, median main
  parse kernel 3.19 to 2.27 ms, parse/IR 5.37 to 4.33 ms, whole process
  0.7736 to 0.7578 s. Identical COFF. Grid size does not measure occupancy.
  Zstd initially went from 1.090 to 1.097 s. Avoided extra lanes for
  split work fitting the ordinary queue. No Zstd speedup claim.
- Ran gpucc --device-entry for the 2 Hy4 and 5 NCX entries, ptxas and
  compared original-file output with isolated definitions. Matching PTX
  SHA-256 prefixes 53917FB149D2 (SM86 Hy4) and C61658E7F802 (SM120 NCX).
  Single original-file runs took 0.826 and 1.114 s excluding NVCC.
- Configured build-win/strata-split per docs/strata.md with all three
  switches enabled. Built gpucc_entries_86 and gpucc_entries_120,
  ran on 3080 and 5060 Ti respectively. Both passed. compute-sanitizer
  --print-limit 1 on the 120 executable reported zero errors.
  build-win/refresh-build.log shows only two generation commands after
  switching from isolated to full inputs. No NVCC rebuild for identical PTX.
- GPUCC_TEST_COMPILER set to build-win/gpucc.exe, uv run --offline
  --no-project --with pytest python -m pytest -q tests/test_strata_entries.py
  passed 4/4, including a real kernel edit with unchanged host timestamps.
  Black and flake8 unavailable in the offline uv cache.
- Built gpucc_strata_check, gpucc_strata_s2_check, gpucc_strata_s2_parity
  and gpucc_strata_norm_check. build-win/split-combined.txt contains
  2112 reader bytes, 12800000 dequant elements with zero mismatches,
  640 GEMV rows with zero relative error and RMSNorm max abs 4.11e-7.

## Self-review and remaining risks

Manual review after failed GPU tests and task corrections. The local
self-review skill was unavailable. Compute Sanitizer identified invalid
reads when inline registers shadowed NVCC operands. Prefixing the private
registers fixed this. The hardware tanh approximation exceeded the
activation tolerance. Used exp(-2 abs(x)) with a small-input branch
and reran the original tolerance. Rejected weakening the test, changing
Ninja parallelism or silently forwarding unsupported code. Approximate
math still requires workload-level validation, including PDL chains.
The first build still needs expensive header instantiations. Further
work should target those templates and the attention kernel.
