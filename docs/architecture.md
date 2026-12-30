# Architecture

`gpucc` splits compilation into a **shared GPU-resident frontend** (`src/frontend.cu`) and a **GPU backend** (default: Architecture D in `src/arch_d.cu`).

---

## 1. Host VFS (`src/host_vfs.hpp`)

Before launching kernels, the host discovers all reachable headers via multi-threaded POSIX `open/fstat/read` and SIMD `memchr('#')` BFS, detects `#ifndef` include guards, deduplicates files, and uploads the entire source closure into a single GPU-resident Virtual File System (VFS) slab in one bulk `cudaMemcpy`.

For large multi-file builds (`--batch-size N`), the VFS stays resident in VRAM across waves.

---

## 2. Shared GPU Frontend (`src/frontend.cu`)

### GPU Preprocessor (`src/gpu_preprocess.cuh`)
- A block of 128 threads indexes the lines containing built-in and
  command-line macro definitions. A block prefix sum assigns each line
  a position in source order. Threads parse definitions concurrently,
  then the template builder installs them in order so the last definition
  wins. The host rejects more than 2,048 lines including built-ins before
  upload. The VFS scan and directive mapping buffers retain their peak
  capacity across `--next` jobs until the frontend cache is released.
- The C, C++ and CUDA paths share the directive index. Each warp reads
  one 256-byte chunk, eight consecutive bytes per lane. An ordered tree
  combines lexical transitions and counts newlines. The global prefix
  scan supplies the state at each chunk boundary. A warp vote skips
  chunks without a `#`. For the rest, a prefix scan within the warp
  reconstructs the state before each word, so a comment or string can
  span words and chunks. Empty lanes contribute the identity transition.
  Directive counting and emission share the line-start check.
- **Pass 0 / 0.5 (once per VFS)**: Indexes `#` directives across all VFS files using the 9-state lexical DFA, builds a shared immutable macro pool (`VfsMacroDef`), snapshots CLI `-D` / `-include` state, and folds template-constant `#if`/`#ifdef` guards (such as Linux `IS_ENABLED(CONFIG_*)`).
- **Automatic Multi-PCH (`K` up to 20)**: Identifies shared header closures across translation units (including Linux TUs with `#define pr_fmt`), preprocesses and declaration-parses them once, and clones their state into matching TUs.
- **Pass 1 & Pass 2**: Work-stealing directive skeleton with per-TU Bloom filters and 1-bit include-guard skips, followed by a 2-phase expander backed by a lock-free 2-way header expansion cache in VRAM.

### 9-State DFA Monoid Lexer (`src/gpu_lexer.cuh`)
- Encodes C99 lexical states (normal, `//` comment, `/*` comment, string/char literals, escapes) as a 9-element finite transformation function packed into a `uint64_t` monoid element.
- A parallel prefix scan resolves every chunk's entry lexical state without sequential scanning.
- Shared-memory-staged tokenization emits coalesced Structure-of-Arrays (`TokenStreamSoA`) tokens and classifies keywords via a `constexpr` FNV-1a hash switch.

### Structural Brace Indexer (`src/gpu_struct_index.cuh`)
- Computes brace nesting depth with a vectorized 2-pass `uint4` scan and stably sorts `(tu_id, depth)` pairs via `cub::DeviceRadixSort` to build an $O(1)$ `{` ↔ `}` match table (`d_match[]`).
- Allows the declaration pass to skip function bodies in $O(1)$ time and dispatch function bodies independently across GPU workers.

---

## 3. Backend Architectures (`--arch=A|B|C|D`)

During development we implemented four GPU backend architectures to study parallelism trade-offs:

| Arch | Parallelism Model | Notes |
|---|---|---|
| **A** (`--arch=A`) | 1 TU per CUDA thread | Severe intra-warp SIMT divergence on heterogeneous files. |
| **B** (`--arch=B`) | 1 TU per SM block | Eliminates inter-TU warp divergence, but underutilizes SMs on few-file builds (e.g., SQLite). |
| **C** (`--arch=C`) | Function-parallel work-stealing | Direct codegen sorted by function size; fast on mid-scale C99 builds. |
| **D** (default) | **5-stage decoupled GPU IR pipeline** | **Default.** Supports full Linux kernel ABI, inline asm, peepholes, regalloc, cross-TU ICF, and parallel GPU ELF64 emission. |

### Architecture D Pipeline (`src/arch_d.cu`)
1. **D0 — Declaration Pass & Dead-Function BFS (`src/gpu_decl_pass.cuh`)**: Builds types, struct/bitfield layouts, global initializers, custom ELF sections, and weak/alias bindings, then runs GPU-parallel BFS to prune unreachable `static inline` functions before codegen.
2. **D1 — Parse to IR (`src/gpu_func_codegen.cuh`)**: Zero-divergence work-stealing parser emitting a compact 16-byte `IrOp` arena (`128-bit` stores). Giant functions split `switch` arms across parallel GPU workers.
3. **D2 — IR Peepholes & Register Allocation (`src/gpu_ir.cuh`)**: Push/pop elimination, immediate-RHS folding, compare-branch fusion, and loop-weighted callee-saved register allocation (`RBX`, `R12–R15`).
4. **D3 — x86-64 Lowering (`src/gpu_x86_enc.cuh`)**: Encodes x86-64 + SSE2 (or `-mno-sse` / `-mcmodel=kernel`) machine code directly on GPU.
5. **D4 — Parallel GPU ELF64 Emission (`src/gpu_elf.cuh`)**: Builds relocatable ELF64 `.o` buffers in parallel on GPU, transfers them via double-buffered pinned D2H, and writes to disk asynchronously (or directly to a GNU `ar` archive via `--emit-archive`).

---

## 4. Source Layout

```text
src/
├── main.cu                 # CLI, auto-linker, resident --daemon driver, wave scheduler
├── gpucc_client.c          # Zero-CUDA pure-C thin client for daemon mode
├── common.cuh              # Shared SoA token structs, GpuVfs, TuDesc, DFA monoid
├── compiler_api.hpp        # Frontend/backend interface & ABI flags
├── frontend.cu             # Shared GPU frontend orchestration
├── host_vfs.hpp            # Multi-threaded deduplicated host VFS & Multi-PCH planner
├── gpu_preprocess.cuh      # GPU C99 preprocessor + Multi-PCH
├── gpu_lexer.cuh           # 9-state DFA monoid prefix-scan lexer
├── gpu_struct_index.cuh    # Vectorized brace-depth scan & O(1) match table
├── gpu_types.cuh           # C99 type pool, struct layout, SysV ABI classifier
├── gpu_decl_pass.cuh       # Declaration pass, initializers & dead-function BFS
├── gpu_func_codegen.cuh    # C99/GNU-C parser, inline asm & IR builder
├── gpu_parse_lean.cuh      # Opt-in lean bulk parser variant
├── gpu_ir.cuh              # 16-byte IrOp IR, peephole optimizer & regalloc
├── gpu_x86_enc.cuh         # x86-64 / SSE2 / kernel-model machine-code encoder
├── gpu_elf.cuh             # Parallel GPU ELF64 .o emitter
├── arch_d.cu               # Default Architecture D backend
├── arch_abc.cu             # Experimental Architectures A, B, and C backends
├── host_mini_x86_asm.hpp   # In-process AT&T x86-64 assembler for inline-asm slices
├── host_asm_emit.hpp       # Mini-GAS formatter & fallback driver
└── host_elf_merge.hpp      # In-memory ELF64 relocatable object merger
```
