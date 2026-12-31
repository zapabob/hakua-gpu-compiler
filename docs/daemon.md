# Resident Daemon Mode & `gpucc-client`

Cold-starting a CUDA process incurs ~150–300 ms of driver/context initialization and VRAM pool allocation. For fast edit-compile-test loops, `gpucc` includes a persistent daemon mode and a zero-CUDA pure-C thin client (`build/gpucc-client`, ~18 KB) with `< 0.5 ms` Unix-socket IPC overhead.

---

## Usage

### Automatic (via `gpucc-client`)

`build/gpucc-client` automatically spawns a background `gpucc --daemon` on first use and reuses it on subsequent calls:

```bash
# First call starts the daemon in the background; subsequent calls reuse hot VRAM pools
./build/gpucc-client hello.c -o hello
./build/gpucc-client --outdir /tmp/objs src/*.c

# Stop the background daemon when done
./build/gpucc-client --daemon-stop
```

### Explicit Daemon Control

```bash
# Start daemon manually on a custom socket
./build/gpucc --daemon --daemon-sock /tmp/my_gpucc.sock &

# Send jobs to it using either gpucc-client or GPUCC_DAEMON=1
GPUCC_DAEMON_SOCK=/tmp/my_gpucc.sock ./build/gpucc-client -c foo.c -o foo.o

# Or via gpucc directly
GPUCC_DAEMON=1 ./build/gpucc -c foo.c -o foo.o

# Stop daemon
./build/gpucc --daemon-stop --daemon-sock /tmp/my_gpucc.sock
```

---

## What Stays Cached in VRAM

The daemon maintains a sound `mtime` + `size` + `inode` + directory-validated snapshot of:
- **CUDA context & VRAM memory pools** (eliminates cold driver init and `cudaMalloc` overhead)
- **Host/GPU VFS & Pass-0 directive index**
- **Multi-PCH header snapshots** (unchanged header closures are served in ~0 ms; editing a `.c` file reuses cached headers automatically)

## Environment Variables

| Variable | Effect |
|---|---|
| `GPUCC_DAEMON=1` | Route `gpucc` invocations through the resident daemon |
| `GPUCC_DAEMON_SOCK=<path>` | Override default Unix socket (`/tmp/gpucc_daemon_<uid>.sock`) |
| `GPUCC_INCLUDE_DIR=<dir>` | Override built-in C99/C11 header directory |
| `GPUCC_NO_PCH=1` | Disable automatic Multi-PCH |
| `GPUCC_MAX_PCHS=<N>` | Cap the number of Multi-PCH anchors (`0–32`) |
| `GPUCC_NO_INPROC_ASM=1` | Force external GNU `as` instead of in-process Mini-GAS |
| `GPUCC_MULTI_GPU=1` | Enable heterogeneous multi-GPU SLI fan-out (`--multi-gpu` / `--sli`) |

---

## Windows Resident Daemon & Heterogeneous Multi-GPU SLI / P2P

Windows builds include both `gpucc.exe` (`--daemon`, `--client`, `--daemon-stop`, `--daemon-sock`) and the zero-CUDA thin client `gpucc-client.exe` communicating over Windows Named Pipes (`\\.\pipe\gpucc_daemon_<user>`).

```powershell
# Auto-spawns the background CUDA daemon on first call; subsequent calls reuse the hot CUDA context
.\build-win\unit-wave\gpucc-client.exe -c tests\win64_min.c -o min.obj
.\build-win\unit-wave\gpucc-client.exe --cxx-backend=gpu -c tests\cpp_subset.cpp -o subset.obj
.\build-win\unit-wave\gpucc-client.exe --device-entry=reverse_blocks -arch=sm_86 tests\ptx_kernels.cu -o reverse.ptx

# Optional: persist daemon startup across Windows reboot/power-off (current user only)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Install-GpuccDaemonStartup.ps1 -Install

# Heterogeneous multi-GPU SLI fan-out (e.g., RTX 3080 SM 86 + RTX 5060 Ti SM 120) & P2P probe/test
.\build-win\unit-wave\gpucc.exe --p2p-info
.\build-win\unit-wave\gpucc.exe --p2p-test
.\build-win\unit-wave\gpucc.exe --multi-gpu --profile -c tests\win64_min.c -o a.obj --next --cxx-backend=gpu -c tests\cpp_subset.cpp -o b.obj --next --device-entry=reverse_blocks -arch=sm_120 tests\ptx_kernels.cu -o c.ptx

# Resident heterogeneous multi-GPU SLI daemon cluster (zero-context-init warm fan-out across all GPUs)
.\build-win\unit-wave\gpucc.exe --multi-gpu --client --profile -c tests\win64_min.c -o a.obj --next --cxx-backend=gpu -c tests\cpp_subset.cpp -o b.obj --next --device-entry=reverse_blocks -arch=sm_86 tests\ptx_kernels.cu -o c.ptx
.\build-win\unit-wave\gpucc.exe --multi-gpu --daemon-stop
```
