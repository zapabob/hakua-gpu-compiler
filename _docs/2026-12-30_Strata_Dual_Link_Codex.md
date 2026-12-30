# Strata 0.20.0 unified executable

## Requirement and scope

Verify that the existing GPUCC and GPUIR build can link and enumerate
both GPUs. Continued the pre-existing Ninja process 12260 without
reconfiguring or restarting it. This milestone adds only this record.
Same start gate and missing canonical prompt fallback as the parallel
PTX signatures log. The Strata checkout moved from 3c8f09b44 to bcf47328d.
Git showed no differences between these revisions in engine or the
GGUF preflight crate. No local engine edits were reported.

## Build and checks

The existing dual246 cache used StrataWithGPUIR.cmake, GPUCC S2, NORM,
GDN, GR and ENTRIES, GPUIR SM 120 and run strata-1798619098673719900.
The GPUCC generators had already run before commit 2eb5e7e. This is a
mixed build with MSVC and NVCC. The separate element246 checks cover
the new header generator. Elementwise was off for dual246.

```powershell
cmake --build build-win/dual246 --target strata -j2 -- -k 0
build-win/dual246/strata.exe --version
build-win/dual246/strata.exe --help
build-win/dual246/strata.exe --list-devices
build-win/dual246/gpucc_strata_bitexact.exe
```

* build-win/dual246-full.log ends with the executable link at 246/247
  and build_result=0. No FAILED lines. The Ninja log records strata.exe
  at 7262336 ms into the build. The binary is 257171456 bytes, SHA-256
  7DAF34957B2D242D215EDA2E2FACDAA07837210801CED802EE02F9B6C84CC799.
* build-win/dual246-{version,help,list-devices}.log record successful
  exit codes checked in PowerShell. Version 0.20.0. Help writes usage
  to stderr. Device 0 is RTX 3080 SM 86 and device 1 RTX 5060 Ti SM 120.
* build-win/dual246-smoke-parity.log records zero NVCC differences per
  GPU for S2 dequant (657920), GEMV (257) and RMSNorm (3855, 15360,
  30765). Rechecked the helper.json digest against the staged executable
  and ran scripts/strata_gpuir.py verify with the g246 terminal, staged
  directory, probe.gguf and sm_120/response.json result. Protocol 1,
  native response, public API and normalised Python result agreed.
* Ninja object durations under concurrent load included iq_kernels.cu
  2786 s, ink_cuda_backend.cu 1351 s and native_mmvq.cu 1180 s.
  Durations overlap. These are candidates for further GPUCC work.

## Review and remaining risk

Manual milestone review. No global policy changes. The opt-in helper is
for the terminal. No evidence that strata.exe invokes it. Device discovery
and kernel checks do not prove inference parity. The local GLM54 tiny
fixture requires a family disabled in this cache. Test a compatible model
and compare generated tokens before claiming end-to-end inference.
