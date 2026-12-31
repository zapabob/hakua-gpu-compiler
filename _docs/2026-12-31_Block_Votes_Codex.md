# Block votes and nonfinite logits

## Goal and implementation
Compile Strata's logits_nonfinite_kernel using GPUCC. src/gpu_ptx_emit.cuh
now lowers three block votes to bar.red and handles six CUDA bit views.
Reject potentially conditional votes conservatively. Arguments undergo
parameter conversion before reusing the PTX register. Documented in
docs/cuda.md. The PC prompt was missing. Applied the stricter SOP and
MILSPEC baseline with manual review.

## Evidence
Windows Release, SM 86 and 120, CUDA 13.5. Tests in tests/ptx_kernels.cu,
tests/ptx_driver.cpp and tests/ptx_invalid.cmake.

* cmake --build build-win --target gpucc ptx_driver -j1 passed.
* ctest --test-dir build-win -R "ptx_|gpu_sequence|strict_" -V -j1
  passed 27/27 (build-win/views-tests.log). Checked nested statements,
  loop conditions, short circuits, ternaries and early returns.
* Compiled the same block_votes fixture with C linkage using nvcc -cubin
  for sm_86 and sm_120. Both matched the same 256 expected values as
  GPUCC, including cross-warp shared reads. Build tree block-vote-reference
  driver and source were used for this comparison.
* Changed the bit view tests to write to separate sentinel-filled slots
  so missing stores cannot pass. Rebuilt the driver and ran CTest with
  -R "ptx_(emit|execute|host|assemble)" (12/12, build-win/views-final.log).
  Binary32 and binary64 checks included NaN payloads and signed zero.
* Followed docs/strata.md using tests/strata_nonfinite.cpp with device UUIDs.
  Read the block count 16 from the g246 header and passed it with -D.
  Five row lengths from 1 to 8193, seven rows each. Both cards matched
  all 560 flags independently. No engine files modified. The shared g246
  worktree was at 4ffaa533d at final inspection.

## Residual scope
Named entry extraction alone failed on the namespace constant. Automatic
header constant resolution and engine integration remain open. Vote
validation rejects some uniform loops and blocks. The tests establish
specific output cases only. No general IEEE or whole-engine claim.
