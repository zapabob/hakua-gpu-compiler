# RTX 3080 recovery during compiler validation

## Request and diagnostics
Restore CUDA on the RTX 3080 without rebooting Windows. At 18:19:29 JST
CodeIntegrity event 3004 reported an unavailable hash for nvlddmkm.sys.
Win32_VideoController showed problem 52 on the 3080 and 0 on the 5060 Ti.
Both devices used oem17.inf version 32.0.16.1088. Get-AuthenticodeSignature
reported Valid on the active driver and NV_DISP.CAT at inspection time.
The canonical PC prompt was absent. Applied the stricter SOP baseline.

## Action and evidence
After confirming the unique 3080 device ID and current error, ran elevated
pnputil /restart-device with that exact ID. Exit status 0. Both boards
returned problem 0 and appeared in nvidia-smi. No PC reboot, shared driver
reinstallation or signature policy change. Only this log was added for recovery.

With CUDA_VISIBLE_DEVICES set to the RTX 3080 UUID in the test process:

```powershell
build-win/gpucc.exe --fp-strict -arch=sm_86 tests/fp_ops.cu -o build-win/recovered-86.ptx
build-win/fp_reference.exe build-win/recovered-86.ptx 86
```

Exit 0. Zero mismatches across 458752 single, 589824 double and 10 literal
checks. Get-FileHash matched strict_86.ptx and recovered-86.ptx
(EDA1711A35013F2B4D5F6C4361BACC9B8AD30385ACC2EEC675D8A9B4A92923C5).
Both devices still showed problem 0 after execution.

## Review
Recovery is verified for this session. The underlying cause of the recurring
integrity failure remains unknown. If it recurs, preserve CodeIntegrity and
PnP events and verify driver files again before considering reinstallation.
