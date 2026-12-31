#pragma once
#include "common.cuh"
#include <cub/cub.cuh>
#include <vector>
#include <algorithm>

// ============================================================
// GPU-Resident C99 Preprocessor v2 (High-Throughput Architecture)
// ============================================================
// Pass 0 (Hoisted ONCE per process into GpuPpVfsCache):
//   - 9-state Lexical DFA monoid scan across entire VFS
//   - Parallel directive pre-decoding (kind, pre-resolved #include file_id,
//     folded #if 0/1/defined(X)/!defined(X), pre-hashed arg_hash)
//   - Shared immutable VfsMacroDef pool (0 bytes per-TU macro text/params!)
//   - VFS-wide global macro-name & undef Bloom filters
//   - O(1) #if/#elif/#else/#endif skip-jump links + 1-bit include-guard promotion
//   - Pre-classified GAP_WS_ONLY & GAP_RAW_COPY_SAFE flags
//   - Template snapshot of CLI -D predefs + -include forced headers (cloned in <0.5ms!)
// Pass 1 (k_pp_skeleton):
//   - Persistent LPT work-stealing across 40 SMs (<<<min(tus,640), 1>>>)
//   - Compact 16-byte PpMacroVer + 16KB per-TU Bloom filter + SMEM stacks
//   - O(1) #if skipping, O(1) pre-resolved includes, 1-bit guard skips
// Pass 2 (Single-Pass k_pp_expand_single_pass + uint4 Coalesced Gather):
//   - All 40 SMs active (160 blocks x 128 threads), TU-grouped tiles
//   - 16KB __shared__ per-TU Bloom filter (95-99.6% non-macro reject in 2 SMEM cycles!)
//   - Fast paths: CHK_TMPL_BLOB, CHK_RAW_COPY_SAFE, VMD_EMPTY, VMD_SIMPLE_LIT
//   - Single-pass staging buffer with exact rare-overflow retry + uint4 gather

static constexpr uint32_t PP_MAX_PARAMS     = 64;
static constexpr uint32_t PP_MAX_HIDESET    = 16;
static constexpr uint32_t PP_MAX_INC_DEPTH  = 32;
static constexpr uint32_t PP_MAX_IF_DEPTH   = 128;
static constexpr uint32_t PP_CHUNK_TARGET   = 4096;
static constexpr uint32_t PP_BLOOM_WORDS    = 4096;  // 16 KB = 131,072 bits per TU
static constexpr uint32_t PP_BLOOM_MASK     = (PP_BLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t PP_GBLOOM_WORDS   = 16384; // 64 KB = 524,288 bits VFS-wide
static constexpr uint32_t PP_GBLOOM_MASK    = (PP_GBLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t PP_UBLOOM_WORDS   = 4096;  // 16 KB = 131,072 bits VFS-wide #undefs
static constexpr uint32_t PP_UBLOOM_MASK    = (PP_UBLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t PP_HBLOOM_WORDS   = 8192;  // 32 KB = 262,144 bits heavy macros (<0.05% FP rate!)
static constexpr uint32_t PP_HBLOOM_MASK    = (PP_HBLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t VFS_DFA_CHUNK     = 256;

enum DirKind : uint8_t {
    DIR_OTHER        = 0,
    DIR_DEFINE       = 1,
    DIR_UNDEF        = 2,
    DIR_INCLUDE      = 3,
    DIR_INCLUDE_NEXT = 4,
    DIR_IFDEF        = 5,
    DIR_IFNDEF       = 6,
    DIR_IF           = 7,
    DIR_IF_0         = 8,
    DIR_IF_1         = 9,
    DIR_ELIF         = 10,
    DIR_ELSE         = 11,
    DIR_ENDIF        = 12,
    DIR_PRAGMA_ONCE  = 13,
    DIR_ELIF_0       = 14,
    DIR_ELIF_1       = 15,
    DIR_PRAGMA_PACK  = 16
};

enum GapFlags : uint8_t {
    GAP_WS_ONLY          = 1 << 0, // gap contains only whitespace/comments -> emit 0 chunks!
    GAP_RAW_COPY_SAFE    = 1 << 1, // no macro hits, no comments, no \\\n, no __LINE__/__FILE__/__COUNTER__
    GAP_UNBAL_OPEN_PAREN = 1 << 2, // gap has unclosed '(' (only then does Pass 1 need scan_paren_bal!)
    GAP_HAS_HEAVY        = 1 << 3, // gap references a heavy macro (pre-computed in k_vfs_classify_gaps!)
};

enum VmdFlags : uint8_t {
    VMD_EMPTY          = 1 << 0, // body_len == 0 (e.g. __user, __iomem, __rcu, av_cold)
    VMD_SIMPLE_LIT     = 1 << 1, // object-like, no #, no macro hits in body -> direct puts!
    VMD_HAS_HASH       = 1 << 2, // body contains '#' (stringify or ## token paste)
    VMD_FUNC_NO_RESCAN = 1 << 3, // function-like, no #, no non-param macro hits, no param(...) -> direct to out!
    VMD_PASTE_SUFFIX   = 1 << 4, // 1-param `P ## SFX` (e.g. UINT64_C(c) c ## UL) -> direct numeric paste!
    VMD_SIMPLE_INT     = 1 << 5, // object-like single (optionally parenthesized) integer literal -> direct #if eval!
    VMD_FUNC_CONST     = 1 << 6, // function-like, no #, no macros, uses ZERO params (e.g. __compiletime_assert, trace_*)!
    VMD_CALL_WRAPPER   = 1 << 7, // function-like body is strictly `CALLEE(...)` -> live-collapsible if CALLEE -> VMD_FUNC_CONST!
};

enum ChunkFlags : uint8_t {
    CHK_NORMAL        = 0,
    CHK_RAW_COPY_SAFE = 1 << 0,
    CHK_TMPL_BLOB     = 1 << 1,
    CHK_TU_END        = 1 << 2,
    CHK_CACHEABLE     = 1 << 3,
    CHK_HAS_CONT      = 1 << 4, // leader chunk whose macro/paren arg list continues across #if/#else/#endif
    CHK_CONT_PREV     = 1 << 5, // absorbed into preceding CHK_HAS_CONT leader (emits 0 bytes!)
    CHK_HEAVY         = 1 << 6, // contains heavy macro -> scheduled FIRST (LPT) in Pass 2!
};

struct VfsMacroParam {
    uint64_t hash;
    uint32_t off; // offset in d_vmd_text
    uint32_t len;
};

enum VmdIfKind : uint8_t {
    IFK_NONE         = 0,
    IFK_IS_ENABLED   = 1, // Linux kconfig.h IS_ENABLED(opt)
    IFK_IS_BUILTIN   = 2, // Linux kconfig.h IS_BUILTIN(opt)
    IFK_IS_MODULE    = 3, // Linux kconfig.h IS_MODULE(opt)
    IFK_IS_REACHABLE = 4, // Linux kconfig.h IS_REACHABLE(opt)
    IFK_GNUC_PREREQ  = 5, // glibc __GNUC_PREREQ(maj, min)
    IFK_PREFIX_PASTE = 6, // 1-param `PREFIX ## P0` (e.g. glibc __GLIBC_USE(F) -> __GLIBC_USE_ ## F)
};

enum VmdExtraFlags : uint8_t {
    VMDX_NONE           = 0,
    VMDX_INT_UNSIGNED   = 1 << 0, // simple_int_val is unsigned
    VMDX_IS_LIT_ONE     = 1 << 1, // trimmed body is literally "1" (for Linux kconfig IS_ENABLED/IS_BUILTIN)
    VMDX_FUNC_CONST_INT = 1 << 2, // VMD_FUNC_CONST whose body is a simple integer literal (simple_int_val valid!)
    VMDX_SINGLE_IDENT   = 1 << 3, // object-like macro whose trimmed body is a single identifier (alias candidate!)
    VMDX_PAREN_ARG      = 1 << 4, // VMD_FUNC_NO_RESCAN whose trimmed body is literally `param_k` or `(param_k)`!
    VMDX_SIMPLE_PASTE   = 1 << 5, // 1-param single `PFX##P` or `P##SFX` template with no other macros -> direct emit!
};

// Pre-compiled template segment for VMD_FUNC_NO_RESCAN macros (crushes gf128mul.c / xpmdec.c 5x-10x!)
struct VfsNrSeg {
    uint16_t lit_off;
    uint16_t lit_len;
    int16_t  param_idx; // -1 if trailing literal only
    uint16_t _pad;
};

// Shared immutable macro definition parsed ONCE across entire VFS!
struct VfsMacroDef {
    uint64_t name_hash;
    int64_t  simple_int_val; // pre-parsed integer value for VMD_SIMPLE_INT / VMDX_FUNC_CONST_INT
    uint32_t name_off;       // offset in d_vmd_text
    uint32_t name_len;
    uint32_t body_off;       // offset in d_vmd_text
    uint32_t body_len;
    uint32_t param_start;    // index in d_vmd_params
    uint32_t nr_seg_off;     // index in d_nr_segs (valid when nr_seg_cnt > 0)
    uint16_t nr_seg_cnt;     // number of VfsNrSeg segments for VMD_FUNC_NO_RESCAN
    int16_t  num_params;     // -1 = object-like, >=0 = function-like
    uint8_t  is_variadic;
    uint8_t  has_named_va;
    uint8_t  flags;          // VmdFlags
    uint8_t  paste_sfx_off;
    uint8_t  paste_sfx_len;
    uint8_t  if_kind;        // VmdIfKind
    uint8_t  extra_flags;    // VmdExtraFlags
    uint8_t  _pad_vmd;
};

// Pre-compiled 16-byte #if/#elif bytecode instruction (built ONCE in Pass 0 across 82 SMs!)
enum IfBcOp : uint8_t {
    IBC_END            = 0,
    IBC_PUSH_INT       = 1,  // val = int64_t, flags&1 = is_u
    IBC_PUSH_DEFINED   = 2,  // val = hash, aux = vfs.d_data off, len = ident len, flags&1 = negated (!defined)
    IBC_PUSH_IDENT     = 3,  // val = hash, aux = vfs.d_data off, len = ident len
    IBC_CALL_GNUC_PRQ  = 4,  // val = (maj<<16)|min
    IBC_CALL_KCFG      = 5,  // flags = if_kind (1..4), val = hash(OPT), aux = off(OPT), len = len(OPT); next inst = hash(OPT_MODULE)
    IBC_ARG_HASH2      = 6,  // companion slot for IBC_CALL_KCFG: val = hash(OPT_MODULE)
    IBC_CALL_PFX_PASTE = 7,  // __GLIBC_USE(F): val = hash("__GLIBC_USE_"+F), aux = off(F), len = len(F)
    IBC_CALL_UNDEF_CHK = 8,  // ID(...): val = hash(ID), aux = off(ID), len = len(ID) -> 0 if undef, simple_int if VMDX_FUNC_CONST_INT
    IBC_UNARY          = 9,  // flags: 0=+, 1=-, 2=~, 3=!
    IBC_BINOP          = 10, // flags = PpIfOp (IOP_BOR..IOP_MOD)
    IBC_JZ_KEEP        = 11, // short-circuit &&: if top==0 -> top=0, pc=aux; else pop
    IBC_JNZ_KEEP       = 12, // short-circuit ||: if top!=0 -> top=1, pc=aux; else pop
    IBC_TO_BOOL        = 13, // top = (top != 0) ? 1 : 0
    IBC_TERN_JZ        = 14, // pop cond; if cond==0 -> pc=aux
    IBC_JMP            = 15, // pc=aux
};

struct alignas(16) IfBcInst {
    uint64_t val;
    uint32_t aux;
    uint16_t len;
    uint8_t  op;
    uint8_t  flags;
};

static constexpr uint16_t PP_HASH_EMPTY = 0xFFFFu;

// Compact 16-byte per-TU epoch-stamped macro version (separate-chained + 16-bit hash tag!)
struct PpMacroVer {
    uint32_t def_id;      // index in d_vmd_defs
    uint32_t def_epoch;
    uint32_t undef_epoch; // UINT32_MAX while active
    uint16_t next;        // next entry in hash bucket (PP_HASH_EMPTY = end)
    uint16_t tag16;       // (uint16_t)(name_hash >> 32) -> 99.998% collision reject without reading sh.defs!
};

struct PpChunk {
    uint32_t tu_id;
    int32_t  file_id;
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t epoch;
    uint32_t flags;       // ChunkFlags
    uint32_t dir_id;      // VfsDirEntry index for d_dir_cache, or UINT32_MAX if uncacheable
};

static constexpr uint32_t PP_MAX_CACHE_DEPS = 256;

struct HdrCacheMeta {
    uint32_t out_off;
    uint32_t out_len;
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t dep_off;
    uint16_t dep_cnt;
    uint16_t _pad;
};

struct HdrCacheDep {
    uint64_t hash;
    uint32_t def_id;      // active VfsMacroDef id, or UINT32_MAX if undefined
    uint32_t _pad;
};

struct PpHdrCacheDev {
    uint32_t*       state;        // [num_buckets * 2]: 0=empty, 1=filling, 2=ready, 3=uncacheable
    HdrCacheMeta*   meta;         // [num_buckets * 2]
    HdrCacheDep*    deps;         // [deps_cap]
    uint32_t*       deps_bump;
    uint32_t        deps_cap;
    char*           buf;          // [buf_cap]
    uint32_t*       buf_bump;
    uint32_t        buf_cap;
    const uint32_t* global_bloom; // VFS-wide macro Bloom filter
    uint32_t        bucket_mask;  // num_buckets - 1 (power of 2)
};

__device__ __forceinline__ uint32_t hc_bucket_of(uint32_t src_off, uint32_t src_len, uint32_t mask) {
    uint64_t k = ((uint64_t)src_off << 24) ^ ((uint64_t)src_len * 0x9e3779b97f4a7c15ULL);
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return (uint32_t)k & mask;
}

struct PpDepLog {
    uint64_t hash[PP_MAX_CACHE_DEPS];
    uint32_t def_id[PP_MAX_CACHE_DEPS];
    uint16_t htab[512]; // open-addressed O(1) index into hash[] (0xFFFF = empty)
    uint32_t cnt;
    bool     overflow;

    __device__ __forceinline__ void reset() {
        cnt = 0;
        overflow = false;
        uint32_t* p32 = (uint32_t*)htab;
        for (uint32_t i = 0; i < 256; i++) p32[i] = 0xFFFFFFFFu;
    }

    __device__ __forceinline__ void record(uint64_t h, uint32_t did) {
        if (overflow) return;
        uint32_t slot = (uint32_t)(h ^ (h >> 17)) & 511u;
        for (uint32_t p = 0; p < 512u; p++) {
            uint16_t idx = htab[(slot + p) & 511u];
            if (idx == 0xFFFFu) {
                if (cnt < PP_MAX_CACHE_DEPS) {
                    htab[(slot + p) & 511u] = (uint16_t)cnt;
                    hash[cnt] = h;
                    def_id[cnt] = did;
                    cnt++;
                } else {
                    overflow = true;
                }
                return;
            }
            if (hash[idx] == h) {
                if (def_id[idx] != did) overflow = true;
                return;
            }
        }
        overflow = true;
    }
};

__device__ __forceinline__ uint32_t ld_acquire_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_release_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v));
}

struct PpTuState {
    uint16_t*   hash_head;
    uint32_t    hash_cap;
    PpMacroVer* macros;
    uint32_t    num_macros;
    uint32_t    max_macros;
    uint32_t*   bloom;       // [PP_BLOOM_WORDS] = 16 KB per TU
    uint32_t*   pragma_once;
    uint32_t    epoch;
    int32_t     err_code;
};

// ftlc-style Per-Header Pass-1 Macro-Batch Replay Log (16B uint4 actions, persists across waves!)
enum PpP1ActKind : uint8_t {
    P1ACT_DEF         = 0,
    P1ACT_UNDEF       = 1,
    P1ACT_INC         = 2,
    P1ACT_CHUNK       = 3,
    P1ACT_PRAGMA_PACK = 4,
};

struct alignas(16) PpP1Act {
    uint64_t w0; // DEF: name_hash | UNDEF: arg_hash | INC: target_fid | CHUNK/PACK: (src_len<<32)|src_off
    uint32_t w1; // DEF: def_id    | UNDEF: arg_off  | INC: 0          | CHUNK: dir_id | PACK: 0
    uint32_t w2; // bits 0..23: line_start/arg_len | bits 24..27: cflags | bits 28..31: PpP1ActKind
};

struct PpP1HdrMeta {
    uint32_t act_off;
    uint32_t act_cnt;
    uint32_t dep_off;
    uint32_t dep_cnt;
};

struct PpP1HdrCache {
    uint32_t*     state;    // [num_files]: 0=empty, 1=recording, 2=ready, 3=uncacheable
    PpP1HdrMeta*  meta;     // [num_files]
    PpP1Act*      acts;     // [acts_cap]
    HdrCacheDep*  deps;     // [deps_cap]
    uint32_t*     bumps;    // [0]=act_bump, [1]=dep_bump, [2]=replay_hits, [3]=fills
    uint32_t      acts_cap;
    uint32_t      deps_cap;
};

// Dep-verified per-directive #if/#elif fallback memoization cache (eliminates repeated slow #if fallbacks!)
struct PpIfFbMeta {
    uint32_t dep_off;
    uint16_t dep_cnt;
    uint8_t  res_bool;
    uint8_t  _pad;
};

struct PpIfFbCache {
    uint32_t*    state;    // [total_dirs]: 0=empty, 1=filling, 2=ready, 3=uncacheable
    PpIfFbMeta*  meta;     // [total_dirs]
    HdrCacheDep* deps;     // [deps_cap]
    uint32_t*    dep_bump;
    uint32_t     deps_cap;
    const uint32_t* global_bloom;
};

struct PpVfsShared {
    const VfsMacroDef*   defs;
    const VfsMacroParam* params;
    const char*          text;
    const char*          tmpl_pp_buf;
    uint32_t             tmpl_pp_len;
    const IfBcInst*      if_bc;
    const VfsNrSeg*      nr_segs;
};

// Enriched VFS Directive Entry (built ONCE in Pass 0!)
struct VfsDirEntry {
    uint32_t global_start;
    uint32_t global_hash;
    uint32_t global_end;
    uint32_t global_nl;
    uint32_t end_global_nl;
    uint64_t arg_hash;      // pre-hashed ident for IFDEF/IFNDEF/UNDEF
    uint32_t arg_off;       // offset in vfs.d_data (for IFDEF/IFNDEF/UNDEF)
    uint32_t arg_len;
    int32_t  resolved_fid;  // >=0 resolved include, -1 missing, -2 computed macro include
    uint32_t alt_dir_idx;   // O(1) jump to matching #elif/#else/#endif on false branch
    uint32_t endif_dir_idx; // O(1) jump to matching #endif when skipping taken branch
    uint32_t macro_def_id;  // index into d_vmd_defs for DIR_DEFINE
    uint8_t  kind;          // DirKind
    uint8_t  gap_flags;     // GapFlags for gap preceding this directive
    uint8_t  _pad[2];
};

// Lock-free per-thread bump-stack scratchpad in VRAM
struct PpScratch {
    char*    base;
    uint32_t pos;
    uint32_t cap;

    __device__ __forceinline__ uint32_t mark() const { return pos; }
    __device__ __forceinline__ void restore(uint32_t m) { pos = m; }
    __device__ __forceinline__ char* alloc(uint32_t bytes, uint32_t& out_cap) {
        pos = (pos + 7u) & ~7u;
        uint32_t rem = (pos < cap) ? (cap - pos) : 0;
        uint32_t take = (bytes < rem) ? bytes : rem;
        char* ptr = base + pos;
        pos += (take + 7u) & ~7u;
        out_cap = take;
        return ptr;
    }
};

__device__ __forceinline__ void bloom_set(uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    bloom[b1 >> 5] |= (1u << (b1 & 31));
    bloom[b2 >> 5] |= (1u << (b2 & 31));
}

__device__ __forceinline__ void bloom_set_atomic(uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    atomicOr(&bloom[b1 >> 5], 1u << (b1 & 31));
    atomicOr(&bloom[b2 >> 5], 1u << (b2 & 31));
}

__device__ __forceinline__ bool bloom_test(const uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    return ((bloom[b1 >> 5] >> (b1 & 31)) & 1u) && ((bloom[b2 >> 5] >> (b2 & 31)) & 1u);
}

__device__ __forceinline__ bool bloom_test_ldg(const uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    return ((__ldg(&bloom[b1 >> 5]) >> (b1 & 31)) & 1u) && ((__ldg(&bloom[b2 >> 5]) >> (b2 & 31)) & 1u);
}

// ============================================================
// VFS Path Normalization & Lookup
// ============================================================
__device__ __noinline__ uint32_t dev_norm_join_path(
    const char* dir, uint32_t dir_len,
    const char* rel, uint32_t rel_len,
    char* out, uint32_t out_cap)
{
    char tmp[384];
    uint32_t tlen = 0;
    if (rel_len > 0 && rel[0] == '/') {
        for (uint32_t i = 0; i < rel_len && tlen + 1 < 384; i++) tmp[tlen++] = rel[i];
    } else {
        for (uint32_t i = 0; i < dir_len && tlen + 1 < 384; i++) tmp[tlen++] = dir[i];
        if (tlen > 0 && tmp[tlen - 1] != '/' && tlen + 1 < 384) tmp[tlen++] = '/';
        for (uint32_t i = 0; i < rel_len && tlen + 1 < 384; i++) tmp[tlen++] = rel[i];
    }

    uint16_t seg_s[32], seg_l[32];
    int nseg = 0;
    bool abs = (tlen > 0 && tmp[0] == '/');
    uint32_t i = 0;
    while (i < tlen) {
        while (i < tlen && tmp[i] == '/') i++;
        uint32_t j = i;
        while (j < tlen && tmp[j] != '/') j++;
        uint32_t sl = j - i;
        if (sl > 0) {
            if (sl == 1 && tmp[i] == '.') {
            } else if (sl == 2 && tmp[i] == '.' && tmp[i+1] == '.') {
                if (nseg > 0) nseg--;
            } else if (nseg < 32) {
                seg_s[nseg] = (uint16_t)i;
                seg_l[nseg] = (uint16_t)sl;
                nseg++;
            }
        }
        i = j;
    }

    uint32_t o = 0;
    if (abs && o < out_cap) out[o++] = '/';
    for (int k = 0; k < nseg; k++) {
        if (k > 0 && o < out_cap) out[o++] = '/';
        for (uint32_t c = 0; c < seg_l[k] && o < out_cap; c++) out[o++] = tmp[seg_s[k] + c];
    }
    return o;
}

__device__ __noinline__ int32_t vfs_lookup_path(const GpuVfs& vfs, const char* path, uint32_t len) {
    uint64_t h = fnv1a_hash(path, len);
    uint32_t mask = vfs.hash_cap - 1;
    uint32_t slot = (uint32_t)(h & mask);
    for (uint32_t probe = 0; probe < vfs.hash_cap; probe++) {
        const VfsLookupSlot& s = vfs.d_hash[slot];
        if (s.file_id < 0) return -1;
        if (s.key_hash == h && s.key_len == len &&
            dev_streq(vfs.d_paths + s.key_off, s.key_len, path, len)) {
            return s.file_id;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

__device__ __noinline__ int32_t vfs_resolve_include(
    const GpuVfs& vfs, int32_t cur_file_id,
    const char* rel, uint32_t rel_len,
    bool is_quoted, bool is_next)
{
    char cand[384];
    int32_t cur_inc_dir = (cur_file_id >= 0) ? vfs.d_files[cur_file_id].include_dir_id : -1;

    if (is_quoted && !is_next && cur_file_id >= 0) {
        const VfsFileEntry& cf = vfs.d_files[cur_file_id];
        uint32_t clen = dev_norm_join_path(vfs.d_paths + cf.dir_off, cf.dir_len, rel, rel_len, cand, 384);
        int32_t id = vfs_lookup_path(vfs, cand, clen);
        if (id >= 0) return id;
    }

    int start_dir = is_next ? (cur_inc_dir + 1) : 0;
    if (start_dir < 0) start_dir = 0;
    for (int d = start_dir; d < (int)vfs.num_inc_dirs; d++) {
        const char* idir = vfs.d_paths + vfs.d_inc_off[d];
        uint32_t ilen = vfs.d_inc_len[d];
        uint32_t clen = dev_norm_join_path(idir, ilen, rel, rel_len, cand, 384);
        int32_t id = vfs_lookup_path(vfs, cand, clen);
        if (id >= 0) return id;
    }
    return -1;
}

// ============================================================
// Macro Table Operations (Epoch-Aware, Compact Shared VfsMacroDef)
// ============================================================
// Fast 4-byte funnel-shifted read-only global string compare (4x fewer __ldg serial latencies on long macro names!)
__device__ __forceinline__ bool pp_streq_global(const char* a, const char* b, uint32_t len) {
    uint32_t i = 0;
    if (len >= 4u) {
        uint32_t end4 = len & ~3u;
        uint32_t am = (uint32_t)((uintptr_t)a & 3u);
        uint32_t bm = (uint32_t)((uintptr_t)b & 3u);
        const uint32_t* ap = (const uint32_t*)((uintptr_t)a & ~uintptr_t(3u));
        const uint32_t* bp = (const uint32_t*)((uintptr_t)b & ~uintptr_t(3u));
        uint32_t ash = am << 3, bsh = bm << 3;
        uint32_t aw0 = __ldg(ap++);
        uint32_t bw0 = __ldg(bp++);
        for (; i < end4; i += 4u) {
            uint32_t wa = aw0;
            if (am) { uint32_t aw1 = __ldg(ap++); wa = __funnelshift_r(aw0, aw1, ash); aw0 = aw1; }
            else if (i + 4u < end4) aw0 = __ldg(ap++);
            uint32_t wb = bw0;
            if (bm) { uint32_t bw1 = __ldg(bp++); wb = __funnelshift_r(bw0, bw1, bsh); bw0 = bw1; }
            else if (i + 4u < end4) bw0 = __ldg(bp++);
            if (wa != wb) return false;
        }
    }
    for (; i < len; i++) {
        if (__ldg(&a[i]) != __ldg(&b[i])) return false;
    }
    return true;
}

// Fast 4-byte funnel-shifted generic string compare (works on both global and local/stack pointers!)
__device__ __forceinline__ bool pp_streq_fast(const char* a, const char* b, uint32_t len) {
    uint32_t i = 0;
    if (len >= 4u) {
        uint32_t end4 = len & ~3u;
        uint32_t am = (uint32_t)((uintptr_t)a & 3u);
        uint32_t bm = (uint32_t)((uintptr_t)b & 3u);
        const uint32_t* ap = (const uint32_t*)((uintptr_t)a & ~uintptr_t(3u));
        const uint32_t* bp = (const uint32_t*)((uintptr_t)b & ~uintptr_t(3u));
        uint32_t ash = am << 3, bsh = bm << 3;
        uint32_t aw0 = *ap++;
        uint32_t bw0 = *bp++;
        for (; i < end4; i += 4u) {
            uint32_t wa = aw0;
            if (am) { uint32_t aw1 = *ap++; wa = __funnelshift_r(aw0, aw1, ash); aw0 = aw1; }
            else if (i + 4u < end4) aw0 = *ap++;
            uint32_t wb = bw0;
            if (bm) { uint32_t bw1 = *bp++; wb = __funnelshift_r(bw0, bw1, bsh); bw0 = bw1; }
            else if (i + 4u < end4) bw0 = *bp++;
            if (wa != wb) return false;
        }
    }
    for (; i < len; i++) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

__device__ __noinline__ int32_t pp_find_macro_epoch(
    const PpTuState& st, const PpVfsShared& sh,
    const char* name, uint32_t len, uint64_t h, uint32_t query_epoch)
{
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st.macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= query_epoch && query_epoch < mv.undef_epoch) {
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == h && hd.name_len == len &&
                pp_streq_fast(sh.text + hd.name_off, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = mv.next;
    }
    return -1;
}

__device__ __forceinline__ void pp_undef_macro(
    PpTuState& st, const PpVfsShared& sh,
    const char* name, uint32_t len, uint64_t h)
{
    if (!bloom_test(st.bloom, PP_BLOOM_MASK, h)) return; // O(1) Bloom short-circuit!
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        PpMacroVer& mv = st.macros[cur];
        if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag) {
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == h && hd.name_len == len &&
                pp_streq_fast(sh.text + hd.name_off, name, len)) {
                st.epoch++;
                mv.undef_epoch = st.epoch;
                return;
            }
        }
        cur = mv.next;
    }
}

__device__ __forceinline__ void pp_install_macro_def(
    PpTuState& st, const PpVfsShared& sh, uint32_t def_id, uint64_t pre_nh = 0ULL)
{
    if (st.num_macros >= st.max_macros || st.num_macros >= 65534u) { st.err_code = -11; return; }
    uint64_t nh = pre_nh ? pre_nh : sh.defs[def_id].name_hash;
    uint16_t tag = (uint16_t)(nh >> 32);
    uint32_t b = (uint32_t)(nh & (st.hash_cap - 1u));
    uint16_t head = st.hash_head[b];
    if (head == PP_HASH_EMPTY || !bloom_test(st.bloom, PP_BLOOM_MASK, nh)) {
        // Guaranteed brand-new macro -> ZERO chain walk, ZERO sh.defs/sh.text reads, single 128-bit STG.128!
        uint32_t ep = ++st.epoch;
        uint32_t mid = st.num_macros++;
        *(uint4*)&st.macros[mid] = make_uint4(def_id, ep, UINT32_MAX, (uint32_t)head | ((uint32_t)tag << 16));
        st.hash_head[b] = (uint16_t)mid;
        bloom_set(st.bloom, PP_BLOOM_MASK, nh);
        return;
    }
    const VfsMacroDef& nd = sh.defs[def_id];
    uint16_t cur = head;
    while (cur != PP_HASH_EMPTY) {
        PpMacroVer& mv = st.macros[cur];
        if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag) {
            if (mv.def_id == def_id) return; // Identical active def -> skip redundant install!
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == nh && hd.name_len == nd.name_len &&
                pp_streq_global(sh.text + hd.name_off, sh.text + nd.name_off, nd.name_len)) {
                st.epoch++;
                mv.undef_epoch = st.epoch;
                uint32_t mid = st.num_macros++;
                st.macros[mid] = {def_id, st.epoch, UINT32_MAX, head, tag};
                st.hash_head[b] = (uint16_t)mid;
                return;
            }
        }
        cur = mv.next;
    }
    st.epoch++;
    uint32_t mid = st.num_macros++;
    st.macros[mid] = {def_id, st.epoch, UINT32_MAX, head, tag};
    st.hash_head[b] = (uint16_t)mid;
    bloom_set(st.bloom, PP_BLOOM_MASK, nh);
}

// ============================================================
// Output Buffer Helper (Always Tracks Exact Required Length!)
// ============================================================
__device__ __noinline__ void pp_copy_long(char* d, const char* s, uint32_t take) {
    uint32_t i = 0;
    while (i < take && (((uintptr_t)(d + i)) & 3u) != 0u) { d[i] = s[i]; i++; }
    uint32_t rem = take - i;
    if (rem >= 4u) {
        uint32_t end4 = i + (rem & ~3u);
        uint32_t s_mis = (uint32_t)(((uintptr_t)(s + i)) & 3u);
        if (s_mis == 0u) {
            for (; i < end4; i += 4u) *(uint32_t*)(d + i) = *(const uint32_t*)(s + i);
        } else {
            const uint32_t* sp = (const uint32_t*)(((uintptr_t)(s + i)) & ~uintptr_t(3u));
            uint32_t sh = s_mis << 3;
            uint32_t w0 = *sp++;
            for (; i < end4; i += 4u) {
                uint32_t w1 = *sp++;
                *(uint32_t*)(d + i) = __funnelshift_r(w0, w1, sh);
                w0 = w1;
            }
        }
    }
    for (; i < take; i++) d[i] = s[i];
}

struct PpOutBuf {
    char*    buf;
    uint32_t cap;
    uint32_t len;
    bool     overflow;

    __device__ __forceinline__ void putc(char c) {
        if (len < cap) buf[len] = c;
        else overflow = true;
        len++;
    }
    __device__ __forceinline__ void puts(const char* s, uint32_t n) {
        uint32_t avail = (len < cap) ? (cap - len) : 0u;
        uint32_t take  = (n < avail) ? n : avail;
        char* d = buf + len;
        if (take >= 16u) {
            pp_copy_long(d, s, take);
        } else {
            for (uint32_t i = 0; i < take; i++) d[i] = s[i];
        }
        if (take < n) overflow = true;
        len += n;
    }
    __device__ __forceinline__ void put_uint(uint32_t v) {
        char tmp[16];
        int k = 0;
        if (v == 0) tmp[k++] = '0';
        else { while (v > 0) { tmp[k++] = '0' + (v % 10); v /= 10; } }
        for (int i = k - 1; i >= 0; i--) putc(tmp[i]);
    }
};

struct PpSpanSkip {
    uint32_t s;
    uint32_t e;
};

__device__ __forceinline__ int hideset_index(const int32_t* hs, int hs_len, int32_t mid) {
    for (int i = 0; i < hs_len; i++) if (hs[i] == mid) return i;
    return -1;
}

__device__ __forceinline__ bool hideset_contains(const int32_t* hs, int hs_len, int32_t mid) {
    return hideset_index(hs, hs_len, mid) >= 0;
}

// 256-byte character class LUT in constant cache (1-cycle L1C hit vs 15 serial branches!)
// 0=PASS (emit verbatim), 1=IDENT_START (a-zA-Z_$), 2=DIGIT (0-9), 3=SPECIAL (\0,\n,\\,/,\",')
static __device__ __constant__ const uint8_t PP_CC[256] = {
    3,0,0,0,0,0,0,0, 0,0,3,0,0,0,0,0, // 0x00..0x0F (\0=3, \n=3)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x10..0x1F
    0,0,3,0,1,0,0,3, 0,0,0,0,0,0,0,3, // 0x20..0x2F ("=3, $=1, '=3, /=3)
    2,2,2,2,2,2,2,2, 2,2,0,0,0,0,0,0, // 0x30..0x3F (0-9=2)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x40..0x4F (A-O=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,3,0,0,1, // 0x50..0x5F (P-Z=1, \=3, _=1)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x60..0x6F (a-o=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,0, // 0x70..0x7F (p-z=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
};

// 256-byte LUT for pp_collect_func_args: 0=plain char (skip in tight loop), 1=special (\n, ", ', (, ), ,, /, \)
static __device__ __constant__ const uint8_t PP_ARG_CC[256] = {
    0,0,0,0,0,0,0,0, 0,0,1,0,0,0,0,0, // 0x00..0x0F (\n=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x10..0x1F
    0,0,1,0,0,0,0,1, 1,1,0,0,1,0,0,1, // 0x20..0x2F ("=1, '=1, (=1, )=1, ,=1, /=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x30..0x3F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x40..0x4F
    0,0,0,0,0,0,0,0, 0,0,0,0,1,0,0,0, // 0x50..0x5F (\=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x60..0x6F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x70..0x7F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
};

// Cross-frame per-worker 64-entry hideset-independent call memoization cache for Pass 2 stragglers
// (works BOTH in root_out_buf AND inside sub_buf via 16KB per-worker text pool -> collapses mm/debug.c gfpflag_names,
//  UL(1)/BIT(...), printk.c this_cpu_xchg, IP6_*_STATS, blk-flush, tcp.h WARN_ONCE!)
static constexpr uint32_t PP_CCACHE_SIZE     = 128;
static constexpr uint32_t PP_CCACHE_MASK     = 127;
static constexpr uint32_t PP_CCACHE_TEXT_CAP = 32768;

struct PpCallCacheEntry {
    uint64_t h1;
    uint64_t h2;
    uint64_t exp_bloom[4]; // 256-bit 2-hash bloom of macro `mid`s expanded inside call (<6% FP at 50 macros, 32B!)
    uint32_t def_id;
    uint32_t arg_len;      // UINT32_MAX for object-like macros
    uint32_t out_off;      // bit 31 = 1 -> root_out_buf + (out_off & 0x7FFFFFFF), bit 31 = 0 -> cc_text + out_off
    uint32_t out_len;
    uint32_t tag;          // chunk sequence counter -> O(1) invalidation between chunks!
    uint32_t _pad;
};

struct PpCallCache {
    PpCallCacheEntry entries[PP_CCACHE_SIZE];
    uint32_t         seq;
    uint32_t         text_pos;
};

__device__ __forceinline__ void pp_exp_bloom_set(uint64_t eb[4], int32_t mid) {
    uint32_t m = (uint32_t)mid;
    uint32_t b1 = m & 255u;
    uint32_t b2 = ((m * 2654435761u) >> 24) & 255u;
    eb[b1 >> 6] |= (1ULL << (b1 & 63u));
    eb[b2 >> 6] |= (1ULL << (b2 & 63u));
}

__device__ __forceinline__ bool pp_exp_bloom_test(const uint64_t eb[4], int32_t mid) {
    uint32_t m = (uint32_t)mid;
    uint32_t b1 = m & 255u;
    uint32_t b2 = ((m * 2654435761u) >> 24) & 255u;
    return (((eb[b1 >> 6] >> (b1 & 63u)) & 1ULL) != 0ULL) &&
           (((eb[b2 >> 6] >> (b2 & 63u)) & 1ULL) != 0ULL);
}

__device__ __noinline__ bool pp_ccache_lookup(
    const PpCallCache* cc, const char* cc_text, const char* root_out,
    uint32_t def_id, const char* a, uint32_t alen,
    const int32_t* eff_hs, int eff_hs_len,
    uint64_t& out_h1, uint64_t& out_h2, uint32_t& out_slot,
    const char*& out_ptr, uint32_t& out_len)
{
    uint32_t a1 = 2166136261u, a2 = 5381u ^ alen;
    uint32_t b1 = 0x9e3779b9u ^ def_id, b2 = 0x85ebca6bu ^ (alen * 2654435761u);
    if (a && alen != UINT32_MAX) {
        for (uint32_t q = 0; q < alen; q++) {
            uint32_t ch = (uint32_t)(unsigned char)__ldg(a + q);
            a1 = (a1 ^ ch) * 16777619u;
            a2 = ((a2 << 5) + a2) ^ ch;
            b1 = ch + (b1 << 6) + (b1 << 16) - b1;
            b2 = (b2 ^ (ch * 0x27d4eb2du)) * 2246822519u;
        }
    }
    uint64_t h1 = ((uint64_t)a1 << 32) | (uint64_t)a2;
    uint64_t h2 = ((uint64_t)b1 << 32) | (uint64_t)b2;
    uint32_t slot = (a1 ^ a2 ^ (def_id * 2654435761u)) & PP_CCACHE_MASK;
    out_h1 = h1; out_h2 = h2; out_slot = slot;
    const PpCallCacheEntry& ce = cc->entries[slot];
    if (ce.tag != cc->seq || ce.def_id != def_id || ce.arg_len != alen || ce.h1 != h1 || ce.h2 != h2) {
        return false;
    }
    if (eff_hs_len > 0) {
        // 100% sound hideset-independence check: verify NO macro in caller's hideset was expanded inside cached call!
        for (int k = 0; k < eff_hs_len; k++) {
            if (pp_exp_bloom_test(ce.exp_bloom, eff_hs[k])) return false;
        }
    }
    if (ce.out_off & 0x80000000u) {
        if (!root_out) return false;
        out_ptr = root_out + (ce.out_off & 0x7FFFFFFFu);
    } else {
        if (!cc_text) return false;
        out_ptr = cc_text + ce.out_off;
    }
    out_len = ce.out_len;
    return true;
}

__device__ __noinline__ void pp_ccache_store(
    PpCallCache* cc, char* cc_text, const char* root_out,
    uint32_t slot, uint64_t h1, uint64_t h2, const uint64_t exp_bloom[4],
    uint32_t def_id, uint32_t arg_len, const char* src_buf, uint32_t src_off, uint32_t out_len)
{
    uint32_t stored_off = 0u;
    if (cc_text && out_len <= 1024u && cc->text_pos + out_len <= PP_CCACHE_TEXT_CAP) {
        uint32_t tp = cc->text_pos;
        const char* sp = src_buf + src_off;
        char* dp = cc_text + tp;
        for (uint32_t k = 0; k < out_len; k++) dp[k] = sp[k];
        cc->text_pos = (tp + out_len + 3u) & ~3u;
        stored_off = tp;
    } else if (root_out && src_buf == root_out && src_off < 0x80000000u) {
        stored_off = src_off | 0x80000000u;
    } else {
        return;
    }
    PpCallCacheEntry& ce = cc->entries[slot];
    ce.h1 = h1; ce.h2 = h2;
    ce.exp_bloom[0] = exp_bloom[0]; ce.exp_bloom[1] = exp_bloom[1];
    ce.exp_bloom[2] = exp_bloom[2]; ce.exp_bloom[3] = exp_bloom[3];
    ce.def_id = def_id; ce.arg_len = arg_len; ce.out_off = stored_off; ce.out_len = out_len;
    ce.tag = cc->seq; ce._pad = 0u;
}

// Packed invariant context for pp_expand_buffer & pp_substitute_and_expand
// (1 register instead of 28 ABI parameter registers -> slashes recursive stack spills!)
struct PpExpCtx {
    const PpTuState*   st;
    const PpVfsShared* sh;
    const GpuVfs*      vfs;
    const uint32_t*    bloom;
    PpScratch*         scr;
    PpDepLog*          deps;
    const uint32_t*    gbloom;
    const uint32_t*    mut_bloom;
    bool*              hit_mut;
    int32_t            file_id;
    uint32_t           epoch;
    bool               for_if_expr;
    bool               used_dynamic_builtin;
    PpCallCache*       ccache;
    char*              cc_text;
    const char*        root_out_buf;
    int                min_hs_hit;
    uint64_t           call_exp_bloom[4];
};

// Forward declaration
template <bool TRACK_MUT = false>
__device__ __noinline__ void pp_expand_buffer(
    PpExpCtx& ctx, uint32_t line_no,
    const char* in, uint32_t in_len,
    PpOutBuf& out, const int32_t* hideset, int hs_len, int depth,
    const PpSpanSkip* skips = nullptr, int num_skips = 0);

// Verify an already-expanded parameter slice (>=128B) is balanced & safe to skip during rescanning
__device__ __noinline__ bool pp_is_clean_span(const char* s, uint32_t len) {
    if (len < 128u) return false;
    uint32_t e = len;
    while (e > 0 && is_space_ch((unsigned char)s[e - 1])) e--;
    if (e == 0 || is_ident_cont_ch((unsigned char)s[e - 1])) return false;
    int pd = 0;
    uint32_t i = 0;
    while (i < e) {
        char c = s[i];
        if (c == '(') { pd++; i++; }
        else if (c == ')') { if (--pd < 0) return false; i++; }
        else if (c == '"' || c == '\'') {
            char q = c; i++;
            while (i < e && s[i] != q) {
                if (s[i] == '\\') { if (i + 1 >= e) return false; i += 2; }
                else i++;
            }
            if (i >= e) return false;
            i++;
        } else if (c == '\\') {
            return false;
        } else if (c == '/' && i + 1 < e && (s[i + 1] == '/' || s[i + 1] == '*')) {
            return false;
        } else {
            i++;
        }
    }
    return (pd == 0);
}

__device__ __forceinline__ bool pp_is_special_builtin(const char* s, uint32_t ilen) {
    if (ilen < 8u || s[0] != '_' || s[1] != '_') return false;
    if (ilen == 8u)  return dev_streq_cstr(s, 8, "__LINE__") || dev_streq_cstr(s, 8, "__FILE__");
    if (ilen == 11u) return dev_streq_cstr(s, 11, "__COUNTER__");
    if (ilen == 14u) return dev_streq_cstr(s, 14, "__GPUCC_STEM__");
    return false;
}

__device__ __forceinline__ bool pp_is_special_builtin_mut(const char* s, uint32_t ilen) {
    if (ilen < 8u || s[0] != '_' || s[1] != '_') return false;
    if (pp_is_special_builtin(s, ilen)) return true;
    if (ilen == 13u) return dev_streq_cstr(s, 13, "__has_include");
    if (ilen == 17u) return dev_streq_cstr(s, 17, "__INCLUDE_LEVEL__");
    if (ilen == 18u) return dev_streq_cstr(s, 18, "__has_include_next");
    return false;
}

// Fast numeric-literal-aware + Bloom-filtered check whether a slice needs macro expansion!
template <bool TRACK_MUT = false>
__device__ __forceinline__ bool pp_slice_needs_expand(
    const char* s, uint32_t len,
    const uint32_t* bloom, const uint32_t* gbloom,
    bool for_if_expr, const uint32_t* mut_bloom, bool* hit_mut,
    PpDepLog* deps = nullptr)
{
    uint32_t k = 0;
    while (k < len) {
        unsigned char c = (unsigned char)s[k];
        if (c == '/' || c == '\\') return true;
        if (c == '"' || c == '\'') {
            char q = (char)c; k++;
            while (k < len && s[k] != q) {
                if (s[k] == '\\' && k + 1 < len) { if (s[k + 1] == '\n') return true; k += 2; }
                else k++;
            }
            if (k < len) k++;
            continue;
        }
        if (is_digit_ch(c)) {
            bool hex = (c == '0' && k + 1 < len && (s[k + 1] == 'x' || s[k + 1] == 'X'));
            k++;
            while (k < len) {
                unsigned char nc = (unsigned char)s[k];
                if (is_ident_cont_ch(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        k++;
                        if (k < len && (s[k] == '+' || s[k] == '-')) k++;
                        continue;
                    }
                    k++;
                } else break;
            }
            continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t ih = 14695981039346656037ULL;
            ih ^= c; ih *= 1099511628211ULL;
            uint32_t j = k + 1;
            while (j < len && is_ident_cont_ch((unsigned char)s[j])) {
                ih ^= (unsigned char)s[j++]; ih *= 1099511628211ULL;
            }
            uint32_t ilen = j - k;
            if (c == '_' && ilen >= 8 && s[k + 1] == '_') {
                if constexpr (TRACK_MUT) {
                    if (pp_is_special_builtin_mut(s + k, ilen)) {
                        if (hit_mut) *hit_mut = true;
                        return true;
                    }
                } else {
                    if (pp_is_special_builtin(s + k, ilen)) return true;
                }
            }
            if (for_if_expr && ilen == 7 && c == 'd' && dev_streq_cstr(s + k, 7, "defined")) return true;
            if constexpr (TRACK_MUT) {
                if (mut_bloom && bloom_test_ldg(mut_bloom, PP_GBLOOM_MASK, ih)) {
                    if (hit_mut) *hit_mut = true;
                    return true;
                }
            }
            bool in_gb = (!gbloom || bloom_test_ldg(gbloom, PP_GBLOOM_MASK, ih));
            if (in_gb) {
                if (bloom_test(bloom, PP_BLOOM_MASK, ih)) return true;
                if (deps) deps->record(ih, UINT32_MAX);
            }
            k = j;
            continue;
        }
        k++;
    }
    return false;
}

__device__ __noinline__ void pp_emit_arg_stringified(
    const char* arg_buf, uint32_t aoff, uint32_t alen, bool valid, PpOutBuf& dst)
{
    dst.putc('"');
    if (valid) {
        const char* a = arg_buf + aoff;
        uint32_t al = alen;
        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
        bool in_str = false, in_chr = false, prev_sp = false;
        for (uint32_t k = 0; k < al; k++) {
            char ch = a[k];
            if (!in_str && !in_chr && is_space_ch((unsigned char)ch)) {
                if (!prev_sp) { dst.putc(' '); prev_sp = true; }
                continue;
            }
            prev_sp = false;
            if (ch == '"' && !in_chr) {
                in_str = !in_str;
                dst.putc('\\'); dst.putc('"');
            } else if (ch == '\\') {
                dst.putc('\\');
                if (in_str || in_chr) dst.putc('\\');
                if (k + 1 < al && (in_str || in_chr)) {
                    k++;
                    if (a[k] == '"' || a[k] == '\\') dst.putc('\\');
                    dst.putc(a[k]);
                }
            } else {
                if (ch == '\'' && !in_str) in_chr = !in_chr;
                dst.putc(ch);
            }
        }
    }
    dst.putc('"');
}

__device__ __forceinline__ int pp_find_param_idx(
    const VfsMacroDef& m, const PpVfsShared& sh,
    const char* id, uint32_t ilen, uint64_t ih)
{
    if (m.num_params < 0) return -1;
    if (m.is_variadic && !m.has_named_va && ilen == 11 && id[0] == '_' && dev_streq_cstr(id, 11, "__VA_ARGS__")) {
        return m.num_params;
    }
    int tot = m.num_params + (m.has_named_va ? 1 : 0);
    for (int k = 0; k < tot; k++) {
        const VfsMacroParam& pr = sh.params[m.param_start + k];
        if (pr.hash == ih && pr.len == ilen && dev_streq(sh.text + pr.off, pr.len, id, ilen)) {
            return k;
        }
    }
    return -1;
}

// Lean standalone template expander for VMD_FUNC_NO_RESCAN with pre-compiled VfsNrSeg segments
// (extracted out of pp_substitute_and_expand to eliminate 140B of stack arrays from every recursive frame!)
template <bool TRACK_MUT = false>
__device__ __noinline__ void pp_expand_nr_segs(
    PpExpCtx& ctx, uint32_t line_no, const VfsMacroDef& m,
    const char* arg_buf, const uint32_t* arg_off, const uint32_t* arg_len, int nargs,
    PpOutBuf& out, const int32_t* hideset, int hs_len, int depth)
{
    const PpVfsShared& sh = *ctx.sh;
    const char* body = sh.text + m.body_off;
    const VfsNrSeg* segs = sh.nr_segs + m.nr_seg_off;
    uint32_t nseg = m.nr_seg_cnt;
    const char* p_ptr[8];
    uint32_t    p_off[8];
    uint32_t    p_len[8];
    uint8_t     p_st[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t s = 0; s < nseg; s++) {
        VfsNrSeg sg = segs[s];
        if (sg.lit_len) out.puts(body + sg.lit_off, sg.lit_len);
        int pidx = sg.param_idx;
        if (pidx >= 0 && pidx < nargs) {
            if (pidx < 8 && p_st[pidx] == 1) {
                if (p_len[pidx]) out.puts(p_ptr[pidx], p_len[pidx]);
            } else if (pidx < 8 && p_st[pidx] == 2) {
                out.puts(out.buf + p_off[pidx], p_len[pidx]);
            } else {
                const char* a = arg_buf + arg_off[pidx];
                uint32_t al = arg_len[pidx];
                while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                if (al == 0) {
                    if (pidx < 8) { p_ptr[pidx] = a; p_len[pidx] = 0; p_st[pidx] = 1; }
                } else if (!pp_slice_needs_expand<TRACK_MUT>(a, al, ctx.bloom, ctx.gbloom, ctx.for_if_expr, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                    out.puts(a, al);
                    if (pidx < 8) { p_ptr[pidx] = a; p_len[pidx] = al; p_st[pidx] = 1; }
                } else {
                    uint32_t s0 = out.len;
                    pp_expand_buffer<TRACK_MUT>(ctx, line_no, a, al, out, hideset, hs_len, depth + 1);
                    if (pidx < 8 && !out.overflow && out.len <= out.cap) {
                        p_off[pidx] = s0;
                        p_len[pidx] = out.len - s0;
                        p_st[pidx]  = 2;
                    }
                }
            }
        }
    }
}

// Substitute params, handle # and ##, then rescan with hideset U {mid}
template <bool TRACK_MUT = false>
__device__ __noinline__ void pp_substitute_and_expand(
    PpExpCtx& ctx, uint32_t line_no, int32_t mid,
    const char* arg_buf, const uint32_t* arg_off, const uint32_t* arg_len, int nargs,
    PpOutBuf& out, const int32_t* hideset, int hs_len, int depth,
    uint32_t pre_exp_mask = 0u)
{
    const PpVfsShared& sh = *ctx.sh;
    PpScratch& scr = *ctx.scr;

    const VfsMacroDef& m = sh.defs[ctx.st->macros[mid].def_id];
    const char* body = sh.text + m.body_off;
    uint32_t blen = m.body_len;
    if (blen == 0) return;

    // Ultra-fast path 1: 1-param numeric paste suffix (e.g. UINT64_C(0x1000001) -> 0x1000001UL)!
    if ((m.flags & VMD_PASTE_SUFFIX) && nargs >= 1) {
        const char* a = arg_buf + arg_off[0];
        uint32_t al = arg_len[0];
        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
        if (al > 0 && is_digit_ch((unsigned char)a[0])) {
            bool simple_num = true;
            for (uint32_t q = 1; q < al; q++) {
                if (!is_ident_cont_ch((unsigned char)a[q])) { simple_num = false; break; }
            }
            if (simple_num) {
                out.puts(a, al);
                out.puts(body + m.paste_sfx_off, m.paste_sfx_len);
                return;
            }
        }
    }

    // Ultra-fast path 2: VMD_FUNC_NO_RESCAN -> emit directly into `out`!
    if ((m.flags & VMD_FUNC_NO_RESCAN) && !ctx.for_if_expr) {
        if (sh.nr_segs && m.nr_seg_cnt > 0) {
            pp_expand_nr_segs<TRACK_MUT>(ctx, line_no, m, arg_buf, arg_off, arg_len, nargs, out, hideset, hs_len, depth);
            return;
        }
        uint64_t p_fchar_mask = 0;
        {
            int tot = m.num_params + (m.has_named_va ? 1 : 0);
            for (int k = 0; k < tot; k++) {
                unsigned char fc = (unsigned char)sh.text[sh.params[m.param_start + k].off];
                p_fchar_mask |= (1ULL << (fc & 63u));
            }
            if (m.is_variadic && !m.has_named_va) p_fchar_mask |= (1ULL << ('_' & 63u));
        }
        uint32_t arg_memo_off[4];
        uint32_t arg_memo_len[4];
        uint8_t  arg_memo_st[4] = {0, 0, 0, 0};
        bool is_1p = (m.num_params == 1 && !m.is_variadic);
        const char*   p0_str = nullptr;
        uint32_t      p0_len = 0u;
        unsigned char p0_fc  = 0;
        if (is_1p) {
            const VfsMacroParam& pr = sh.params[m.param_start];
            p0_str = sh.text + pr.off;
            p0_len = pr.len;
            p0_fc  = (unsigned char)p0_str[0];
        }
        uint32_t i = 0;
        while (i < blen) {
            unsigned char c = (unsigned char)body[i];
            uint8_t cc = PP_CC[c];
            if (cc == 0) {
                uint32_t s = i++;
                while (i < blen && PP_CC[(unsigned char)body[i]] == 0) i++;
                out.puts(body + s, i - s);
                continue;
            }
            if (cc == 1) {
                int pidx = -1;
                uint32_t j = i + 1;
                if (is_1p) {
                    while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
                    if (c == p0_fc && (j - i) == p0_len && (p0_len == 1u || dev_streq(p0_str, p0_len, body + i, p0_len))) {
                        pidx = 0;
                    }
                } else if (p_fchar_mask & (1ULL << (c & 63u))) {
                    uint64_t ih = 14695981039346656037ULL;
                    ih ^= c; ih *= 1099511628211ULL;
                    while (j < blen && is_ident_cont_ch((unsigned char)body[j])) {
                        ih ^= (unsigned char)body[j++]; ih *= 1099511628211ULL;
                    }
                    pidx = pp_find_param_idx(m, sh, body + i, j - i, ih);
                } else {
                    while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
                }
                if (pidx >= 0) {
                    if (pidx < nargs) {
                        if (pidx < 4 && arg_memo_st[pidx]) {
                            out.puts(out.buf + arg_memo_off[pidx], arg_memo_len[pidx]);
                        } else {
                            const char* a = arg_buf + arg_off[pidx];
                            uint32_t al = arg_len[pidx];
                            while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                            while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                            uint32_t s0 = out.len;
                            if (al > 0) {
                                if (!pp_slice_needs_expand<TRACK_MUT>(a, al, ctx.bloom, ctx.gbloom, ctx.for_if_expr, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                                    out.puts(a, al);
                                } else {
                                    pp_expand_buffer<TRACK_MUT>(ctx, line_no, a, al, out, hideset, hs_len, depth + 1);
                                }
                            }
                            if (pidx < 4 && !out.overflow && out.len <= out.cap) {
                                arg_memo_off[pidx] = s0;
                                arg_memo_len[pidx] = out.len - s0;
                                arg_memo_st[pidx]  = 1;
                            }
                        }
                    }
                } else {
                    out.puts(body + i, j - i);
                }
                i = j;
                continue;
            }
            if (cc == 2) {
                uint32_t j = i + 1;
                while (j < blen && (is_ident_cont_ch((unsigned char)body[j]) || body[j] == '.')) j++;
                out.puts(body + i, j - i);
                i = j;
                continue;
            }
            if (c == '"' || c == '\'') {
                char q = (char)c;
                uint32_t s = i++;
                while (i < blen && body[i] != q) {
                    if (body[i] == '\\' && i + 1 < blen) i += 2;
                    else i++;
                }
                if (i < blen) i++;
                out.puts(body + s, i - s);
                continue;
            }
            out.putc((char)c);
            i++;
        }
        return;
    }

    // Build 64-bit first-char bitmask of parameter names: rejects non-param identifiers in 1 cycle (ZERO FNV-1a)!
    uint64_t p_fchar_mask = 0;
    if (m.num_params >= 0) {
        int tot = m.num_params + (m.has_named_va ? 1 : 0);
        for (int k = 0; k < tot; k++) {
            unsigned char fc = (unsigned char)sh.text[sh.params[m.param_start + k].off];
            p_fchar_mask |= (1ULL << (fc & 63u));
        }
        if (m.is_variadic && !m.has_named_va) p_fchar_mask |= (1ULL << ('_' & 63u));
    }

    // Per-invocation memoization of expanded parameters (4 slots -> compact stack frame!)
    uint32_t arg_memo_off[4];
    uint32_t arg_memo_len[4];
    uint8_t  arg_memo_st[4] = {0, 0, 0, 0};

    uint32_t smark = scr.mark();
    uint32_t sub_cap = 0;
    uint32_t arg_bytes = 0;
    for (int k = 0; k < nargs; k++) arg_bytes += arg_len[k];
    uint32_t avail = (scr.pos < scr.cap) ? (scr.cap - scr.pos) : 0;
    uint32_t want = blen * 2u + arg_bytes * 4u + 65536u;
    if (want > 196608u) want = 196608u;
    if (avail > 8192u && want > (avail * 3u) / 4u) want = (avail * 3u) / 4u;
    char* sub_buf = scr.alloc(want, sub_cap);
    if (sub_cap < 16) { scr.restore(smark); return; }
    PpOutBuf sub{sub_buf, sub_cap - 1, 0, false};

    bool has_hash = (m.flags & VMD_HAS_HASH) != 0;
    bool prev_was_paste = false;
    PpSpanSkip* skips = nullptr;
    int n_skips = 0;
    bool can_skip = (!TRACK_MUT && !ctx.for_if_expr);
    uint32_t i = 0;
    while (i < blen) {
        unsigned char c = (unsigned char)body[i];
        if (!has_hash && PP_CC[c] == 0) {
            uint32_t s = i++;
            while (i < blen && PP_CC[(unsigned char)body[i]] == 0) i++;
            sub.puts(body + s, i - s);
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            bool np = false;
            if (has_hash) {
                uint32_t q = i;
                while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                np = (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
            }
            if (!prev_was_paste && !np) sub.putc(' ');
            while (i < blen && is_space_ch((unsigned char)body[i])) i++;
            continue;
        }
        if (c == '"' || c == '\'') {
            prev_was_paste = false;
            char q = (char)c;
            uint32_t s = i++;
            while (i < blen && body[i] != q) {
                if (body[i] == '\\' && i + 1 < blen) i += 2;
                else i++;
            }
            if (i < blen) i++;
            sub.puts(body + s, i - s);
            continue;
        }
        if (c == '#' && i + 1 < blen && body[i + 1] == '#') {
            i += 2;
            while (i < blen && (body[i] == ' ' || body[i] == '\t')) i++;
            while (sub.len > 0 && sub.len <= sub.cap && (sub_buf[sub.len - 1] == ' ' || sub_buf[sub.len - 1] == '\t')) sub.len--;
            if (m.is_variadic && sub.len > 0 && sub.len <= sub.cap && sub_buf[sub.len - 1] == ',' &&
                i < blen && is_ident_start_ch((unsigned char)body[i])) {
                uint32_t j = i;
                while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
                int pidx = pp_find_param_idx(m, sh, body + i, j - i, fnv1a_hash(body + i, j - i));
                if (pidx == m.num_params) {
                    bool va_empty = (pidx >= nargs);
                    if (!va_empty) {
                        uint32_t k = 0;
                        while (k < arg_len[pidx] && is_space_ch((unsigned char)arg_buf[arg_off[pidx] + k])) k++;
                        if (k == arg_len[pidx]) va_empty = true;
                    }
                    if (va_empty) { sub.len--; i = j; prev_was_paste = false; continue; }
                }
            }
            prev_was_paste = true;
            continue;
        }
        if (c == '#' && m.num_params >= 0) {
            prev_was_paste = false;
            i++;
            while (i < blen && (body[i] == ' ' || body[i] == '\t')) i++;
            if (i < blen && is_ident_start_ch((unsigned char)body[i])) {
                uint32_t j = i;
                while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
                int pidx = pp_find_param_idx(m, sh, body + i, j - i, fnv1a_hash(body + i, j - i));
                if (pidx >= 0) {
                    bool v = (pidx < nargs);
                    pp_emit_arg_stringified(arg_buf, v ? arg_off[pidx] : 0u, v ? arg_len[pidx] : 0u, v, sub);
                    i = j; continue;
                }
            }
            sub.putc('#');
            continue;
        }
        if (is_ident_start_ch(c)) {
            int pidx = -1;
            uint32_t j = i + 1;
            if (p_fchar_mask & (1ULL << (c & 63u))) {
                uint64_t ih = 14695981039346656037ULL;
                ih ^= c; ih *= 1099511628211ULL;
                while (j < blen && is_ident_cont_ch((unsigned char)body[j])) {
                    ih ^= (unsigned char)body[j++]; ih *= 1099511628211ULL;
                }
                pidx = pp_find_param_idx(m, sh, body + i, j - i, ih);
            } else {
                while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
            }
            bool np = false;
            if (has_hash) {
                uint32_t q = j;
                while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                np = (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
            }
            bool paste_adj = prev_was_paste || np;
            prev_was_paste = false;
            if (pidx >= 0) {
                if (pidx < nargs) {
                    if (paste_adj) {
                        const char* a = arg_buf + arg_off[pidx];
                        uint32_t al = arg_len[pidx];
                        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                        sub.puts(a, al);
                    } else if (pidx < 4 && arg_memo_st[pidx]) {
                        uint32_t ms = sub.len;
                        sub.puts(sub_buf + arg_memo_off[pidx], arg_memo_len[pidx]);
                        if (can_skip && arg_memo_st[pidx] == 2 && !sub.overflow && sub.len <= sub.cap && n_skips < 16) {
                            uint32_t q = j;
                            while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                            if (q >= blen || body[q] != '(') {
                                if (!skips) {
                                    uint32_t scap = 0;
                                    skips = (PpSpanSkip*)scr.alloc(16u * sizeof(PpSpanSkip), scap);
                                    if (scap < 16u * sizeof(PpSpanSkip)) skips = nullptr;
                                }
                                if (skips) skips[n_skips++] = {ms, sub.len};
                            }
                        }
                    } else {
                        const char* a = arg_buf + arg_off[pidx];
                        uint32_t al = arg_len[pidx];
                        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                        uint32_t s0 = sub.len;
                        bool was_pre = (pidx < 32 && (pre_exp_mask & (1u << pidx)) != 0u);
                        if (al > 0) {
                            if (was_pre || !pp_slice_needs_expand<TRACK_MUT>(a, al, ctx.bloom, ctx.gbloom, ctx.for_if_expr, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                                sub.puts(a, al);
                            } else {
                                pp_expand_buffer<TRACK_MUT>(ctx, line_no, a, al, sub, hideset, hs_len, depth + 1);
                            }
                        }
                        if (pidx < 4 && !sub.overflow && sub.len <= sub.cap) {
                            uint32_t alen = sub.len - s0;
                            uint8_t mst = 1;
                            if (can_skip && alen >= 128u && (was_pre || pp_is_clean_span(sub_buf + s0, alen))) {
                                mst = 2;
                                uint32_t q = j;
                                while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                                if ((q >= blen || body[q] != '(') && n_skips < 16) {
                                    if (!skips) {
                                        uint32_t scap = 0;
                                        skips = (PpSpanSkip*)scr.alloc(16u * sizeof(PpSpanSkip), scap);
                                        if (scap < 16u * sizeof(PpSpanSkip)) skips = nullptr;
                                    }
                                    if (skips) skips[n_skips++] = {s0, sub.len};
                                }
                            }
                            arg_memo_off[pidx] = s0;
                            arg_memo_len[pidx] = alen;
                            arg_memo_st[pidx]  = mst;
                        }
                    }
                }
            } else {
                sub.puts(body + i, j - i);
            }
            i = j;
            continue;
        }
        if (is_digit_ch(c)) {
            prev_was_paste = false;
            uint32_t j = i + 1;
            while (j < blen && (is_ident_cont_ch((unsigned char)body[j]) || body[j] == '.')) j++;
            sub.puts(body + i, j - i);
            i = j;
            continue;
        }
        prev_was_paste = false;
        sub.putc((char)c);
        i++;
    }

    uint32_t sub_actual = (sub.len < sub_cap) ? sub.len : (sub_cap - 1);
    if (!skips) scr.pos = smark + ((sub_actual + 7u) & ~7u);

    if (sub_actual <= 64u && !pp_slice_needs_expand<TRACK_MUT>(sub_buf, sub_actual, ctx.bloom, ctx.gbloom, ctx.for_if_expr, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
        out.puts(sub_buf, sub_actual);
        scr.restore(smark);
        return;
    }

    uint32_t hcap = 0;
    int32_t* new_hs = (int32_t*)scr.alloc(PP_MAX_HIDESET * sizeof(int32_t), hcap);
    int new_hs_len = hs_len;
    if (hcap >= PP_MAX_HIDESET * sizeof(int32_t)) {
        for (int k = 0; k < hs_len && k < PP_MAX_HIDESET; k++) new_hs[k] = hideset[k];
        if (new_hs_len < PP_MAX_HIDESET) new_hs[new_hs_len++] = mid;
        pp_expand_buffer<TRACK_MUT>(ctx, line_no, sub_buf, sub_actual, out, new_hs, new_hs_len, depth + 1, skips, n_skips);
    } else {
        pp_expand_buffer<TRACK_MUT>(ctx, line_no, sub_buf, sub_actual, out, hideset, hs_len, depth + 1, skips, n_skips);
    }
    scr.restore(smark);
}

// Cold helper: collect function-like macro argument slices (extracted to keep pp_expand_buffer stack tiny!)
__device__ __noinline__ int pp_collect_func_args(
    const char* in, uint32_t in_len, uint32_t& k,
    const VfsMacroDef& m,
    uint32_t* arg_off, uint32_t* arg_len, int max_args,
    uint32_t& out_lines)
{
    int nargs = 0, pdepth = 1;
    uint32_t cur_as = k, arg_lines = 0;
    while (k < in_len && pdepth > 0) {
        while (k < in_len && PP_ARG_CC[(unsigned char)__ldg(in + k)] == 0) k++;
        if (k >= in_len) break;
        char ac = __ldg(in + k);
        if (ac == '\n') { arg_lines++; k++; continue; }
        if (ac == '\\' && k + 1 < in_len && in[k + 1] == '\n') { arg_lines++; k += 2; continue; }
        if (ac == '/' && k + 1 < in_len && in[k + 1] == '/') {
            k += 2; while (k < in_len && in[k] != '\n') k++; continue;
        }
        if (ac == '/' && k + 1 < in_len && in[k + 1] == '*') {
            k += 2;
            while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) {
                if (in[k] == '\n') arg_lines++;
                k++;
            }
            if (k + 1 < in_len) k += 2;
            continue;
        }
        if (ac == '"' || ac == '\'') {
            char q = ac; k++;
            while (k < in_len && in[k] != q) {
                if (in[k] == '\\' && k + 1 < in_len) k += 2;
                else k++;
            }
            if (k < in_len) k++;
            continue;
        }
        if (ac == '(') { pdepth++; k++; continue; }
        if (ac == ')') {
            pdepth--;
            if (pdepth == 0) {
                if (nargs < max_args && !(nargs == 0 && m.num_params == 0 && !m.is_variadic)) {
                    arg_off[nargs] = cur_as;
                    arg_len[nargs] = k - cur_as;
                    nargs++;
                }
                k++; break;
            }
            k++; continue;
        }
        if (ac == ',' && pdepth == 1) {
            if (!m.is_variadic || nargs < m.num_params) {
                if (nargs < max_args) {
                    arg_off[nargs] = cur_as;
                    arg_len[nargs] = k - cur_as;
                    nargs++;
                }
                cur_as = k + 1;
            }
            k++; continue;
        }
        k++;
    }
    out_lines = arg_lines;
    return nargs;
}

// Cold helper: follow C99 object-like macro alias chains (extracted to remove hop_hs[16] from pp_expand_buffer!)
template <bool TRACK_MUT>
__device__ __noinline__ void pp_follow_obj_alias(
    PpExpCtx& ctx, const char* in, uint32_t in_len, uint32_t j,
    int32_t& mid, int32_t* hop_hs, int& eff_hs_len)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    uint32_t epoch = ctx.epoch;
    PpDepLog* deps = ctx.deps;
    const uint32_t* gbloom = ctx.gbloom;
    int hop = 0;
    while (hop < 8 && sh.defs[st.macros[mid].def_id].num_params < 0) {
        const VfsMacroDef& om = sh.defs[st.macros[mid].def_id];
        const char* ob = sh.text + om.body_off;
        uint32_t ol = om.body_len;
        while (ol > 0 && is_space_ch((unsigned char)*ob)) { ob++; ol--; }
        while (ol > 0 && is_space_ch((unsigned char)ob[ol - 1])) ol--;
        if (ol > 0 && is_ident_start_ch((unsigned char)ob[0])) {
            uint32_t q = 1;
            while (q < ol && is_ident_cont_ch((unsigned char)ob[q])) q++;
            if (q == ol) {
                uint64_t nh = fnv1a_hash(ob, ol);
                if constexpr (TRACK_MUT) {
                    if (ctx.mut_bloom && bloom_test_ldg(ctx.mut_bloom, PP_GBLOOM_MASK, nh)) {
                        if (ctx.hit_mut) *ctx.hit_mut = true;
                        return;
                    }
                }
                int32_t nmid = (bloom_test(bloom, PP_BLOOM_MASK, nh) &&
                                st.hash_head[(uint32_t)(nh & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                               ? pp_find_macro_epoch(st, sh, ob, ol, nh, epoch) : -1;
                if (deps) {
                    if (nmid >= 0) deps->record(nh, st.macros[nmid].def_id);
                    else if (gbloom && bloom_test_ldg(gbloom, PP_GBLOOM_MASK, nh)) deps->record(nh, UINT32_MAX);
                }
                if (nmid >= 0 && nmid != mid && !hideset_contains(hop_hs, eff_hs_len, nmid)) {
                    if (sh.defs[st.macros[nmid].def_id].num_params >= 0) {
                        uint32_t pk = j;
                        while (pk < in_len && is_space_ch((unsigned char)in[pk])) pk++;
                        if (pk >= in_len || in[pk] != '(') break;
                    }
                    if (eff_hs_len < PP_MAX_HIDESET) hop_hs[eff_hs_len++] = mid;
                    mid = nmid;
                    hop++;
                    continue;
                }
            }
        }
        break;
    }
}

// Cold helper: C99 trailing rescan when expansion ends with func-like macro name followed by '(' in `in`
template <bool TRACK_MUT>
__device__ __noinline__ void pp_expand_trailing_chain(
    PpExpCtx& ctx, uint32_t& cur_line,
    const char* in, uint32_t in_len, uint32_t& i,
    uint32_t out_mark, PpOutBuf& out,
    const int32_t* eff_hs, int eff_hs_len, int depth,
    uint32_t& extra_lines)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    PpScratch& scr = *ctx.scr;
    uint32_t epoch = ctx.epoch;
    PpDepLog* deps = ctx.deps;
    for (int chain = 0; chain < 8 && i < in_len; chain++) {
        uint32_t pk = i;
        while (pk < in_len && is_space_ch((unsigned char)in[pk])) pk++;
        if (pk >= in_len || in[pk] != '(' || out.len <= out_mark || out.overflow) break;
        uint32_t te = out.len;
        while (te > out_mark && is_space_ch((unsigned char)out.buf[te - 1])) te--;
        uint32_t ts = te;
        while (ts > out_mark && is_ident_cont_ch((unsigned char)out.buf[ts - 1])) ts--;
        if (ts >= te || !is_ident_start_ch((unsigned char)out.buf[ts])) break;
        uint32_t tlen = te - ts;
        uint64_t th = fnv1a_hash(out.buf + ts, tlen);
        int32_t tmid = (bloom_test(bloom, PP_BLOOM_MASK, th) &&
                        st.hash_head[(uint32_t)(th & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                       ? pp_find_macro_epoch(st, sh, out.buf + ts, tlen, th, epoch) : -1;
        if (tmid < 0 || hideset_contains(eff_hs, eff_hs_len, tmid)) break;
        const VfsMacroDef& tm = sh.defs[st.macros[tmid].def_id];
        if (tm.num_params < 0) break;
        if (deps) deps->record(th, st.macros[tmid].def_id);
        out.len = ts;
        uint32_t ck = pk + 1;
        uint32_t cam = scr.mark();
        uint32_t cac = 0;
        uint32_t* caa = (uint32_t*)scr.alloc((PP_MAX_PARAMS + 2) * 2 * sizeof(uint32_t), cac);
        uint32_t csf[16];
        uint32_t* cao = (cac >= (PP_MAX_PARAMS + 2) * 2 * sizeof(uint32_t)) ? caa : csf;
        uint32_t* cal = (cac >= (PP_MAX_PARAMS + 2) * 2 * sizeof(uint32_t)) ? (caa + PP_MAX_PARAMS + 2) : (csf + 8);
        int cma = (cac >= (PP_MAX_PARAMS + 2) * 2 * sizeof(uint32_t)) ? (int)(PP_MAX_PARAMS + 1) : 8;
        uint32_t calines = 0;
        int cna = pp_collect_func_args(in, in_len, ck, tm, cao, cal, cma, calines);
        pp_substitute_and_expand<TRACK_MUT>(ctx, cur_line, tmid, in, cao, cal, cna, out, eff_hs, eff_hs_len, depth + 1);
        scr.restore(cam);
        extra_lines += calines;
        i = ck;
    }
}

template <bool TRACK_MUT>
__device__ __noinline__ void pp_expand_buffer(
    PpExpCtx& ctx, uint32_t line_no,
    const char* in, uint32_t in_len,
    PpOutBuf& out, const int32_t* hideset, int hs_len, int depth,
    const PpSpanSkip* skips, int num_skips)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    PpScratch& scr = *ctx.scr;
    uint32_t epoch = ctx.epoch;

    if constexpr (TRACK_MUT) {
        if (ctx.hit_mut && *ctx.hit_mut) return;
        if (depth > 18) { if (ctx.hit_mut) *ctx.hit_mut = true; return; }
    }
    if (depth > 20) { out.puts(in, in_len); return; }

    uint32_t cur_line = line_no;
    // 1-entry identical-call memoization (turns binary-tree RPT_1024 -> RPT_512 -> ... -> RPT_2 from O(N) into O(log N)!)
    int32_t  last_fmid   = -1;
    uint32_t last_farg_s = 0, last_farg_l = 0;
    uint32_t last_fout_s = 0, last_fout_l = 0;
    uint32_t last_fline  = 0;
    int sk_idx = 0;
    uint32_t next_sk_s = (skips && num_skips > 0) ? skips[0].s : UINT32_MAX;
    uint32_t i = 0;
    while (i < in_len) {
        if (i >= next_sk_s) {
            if (i == next_sk_s) {
                uint32_t se = skips[sk_idx].e;
                if (se > in_len) se = in_len;
                out.puts(in + i, se - i);
                i = se;
                sk_idx++;
                next_sk_s = (sk_idx < num_skips) ? skips[sk_idx].s : UINT32_MAX;
                continue;
            }
            while (sk_idx < num_skips && skips[sk_idx].s < i) sk_idx++;
            next_sk_s = (sk_idx < num_skips) ? skips[sk_idx].s : UINT32_MAX;
        }
        unsigned char c = (unsigned char)in[i];
        uint8_t cc = PP_CC[c];
        // Fast-path 1: batch-copy runs of whitespace & punctuation via 1-cycle LUT!
        if (cc == 0) {
            uint32_t s = i++;
            uint32_t lim0 = (next_sk_s < in_len) ? next_sk_s : in_len;
            while (i < lim0 && PP_CC[(unsigned char)in[i]] == 0) i++;
            out.puts(in + s, i - s);
            continue;
        }
        // Fast-path 2: identifiers (macros or normal tokens)
        if (cc == 1) {
            uint64_t ih = 14695981039346656037ULL;
            ih ^= c; ih *= 1099511628211ULL;
            uint32_t j = i + 1;
            while (j < in_len && is_ident_cont_ch((unsigned char)in[j])) {
                ih ^= (unsigned char)in[j++]; ih *= 1099511628211ULL;
            }
            uint32_t ilen = j - i;
            const char* id = in + i;

            if (c == '_' && ilen >= 8 && id[1] == '_') {
                if constexpr (TRACK_MUT) {
                    if (ctx.hit_mut && (
                        (ilen == 8 && (dev_streq_cstr(id, 8, "__LINE__") || dev_streq_cstr(id, 8, "__FILE__"))) ||
                        (ilen == 14 && dev_streq_cstr(id, 14, "__GPUCC_STEM__")) ||
                        (ilen == 11 && dev_streq_cstr(id, 11, "__COUNTER__")) ||
                        (ilen == 13 && dev_streq_cstr(id, 13, "__has_include")) ||
                        (ilen == 18 && dev_streq_cstr(id, 18, "__has_include_next")) ||
                        (ilen == 17 && dev_streq_cstr(id, 17, "__INCLUDE_LEVEL__")))) {
                        *ctx.hit_mut = true; return;
                    }
                }
                if (ilen == 8 && dev_streq_cstr(id, 8, "__LINE__")) {
                    ctx.used_dynamic_builtin = true;
                    out.put_uint(cur_line); i = j; continue;
                }
                if (ilen == 8 && dev_streq_cstr(id, 8, "__FILE__")) {
                    ctx.used_dynamic_builtin = true;
                    out.putc('"');
                    const GpuVfs& vfs = *ctx.vfs;
                    if (ctx.file_id >= 0 && ctx.file_id < (int32_t)vfs.num_files) {
                        const VfsFileEntry& f = vfs.d_files[ctx.file_id];
                        out.puts(vfs.d_paths + f.path_off, f.path_len);
                    }
                    out.putc('"'); i = j; continue;
                }
                if (ilen == 14 && dev_streq_cstr(id, 14, "__GPUCC_STEM__")) {
                    ctx.used_dynamic_builtin = true;
                    out.putc('"');
                    const GpuVfs& vfs = *ctx.vfs;
                    if (ctx.file_id >= 0 && ctx.file_id < (int32_t)vfs.num_files) {
                        const VfsFileEntry& f = vfs.d_files[ctx.file_id];
                        const char* p = vfs.d_paths + f.path_off;
                        uint32_t s0 = 0, e0 = f.path_len;
                        for (uint32_t q = 0; q < f.path_len; q++) if (p[q] == '/') s0 = q + 1;
                        for (uint32_t q = f.path_len; q > s0; q--) if (p[q - 1] == '.') { e0 = q - 1; break; }
                        for (uint32_t q = s0; q < e0; q++) out.putc(p[q] == '-' ? '_' : p[q]);
                    }
                    out.putc('"'); i = j; continue;
                }
                if (ilen == 11 && dev_streq_cstr(id, 11, "__COUNTER__")) {
                    ctx.used_dynamic_builtin = true;
                    out.put_uint(cur_line * 31u + i); i = j; continue;
                }
            }
            if (ctx.for_if_expr && ilen == 7 && c == 'd' && dev_streq_cstr(id, 7, "defined")) {
                uint32_t k = j;
                while (k < in_len && (in[k] == ' ' || in[k] == '\t')) k++;
                bool paren = false;
                if (k < in_len && in[k] == '(') {
                    paren = true; k++;
                    while (k < in_len && (in[k] == ' ' || in[k] == '\t')) k++;
                }
                uint32_t ns = k;
                while (k < in_len && is_ident_cont_ch((unsigned char)in[k])) k++;
                uint32_t ne = k;
                if (paren) {
                    while (k < in_len && (in[k] == ' ' || in[k] == '\t')) k++;
                    if (k < in_len && in[k] == ')') k++;
                }
                bool is_def = false;
                if (ne > ns) {
                    uint64_t nh = fnv1a_hash(in + ns, ne - ns);
                    if constexpr (TRACK_MUT) {
                        if (ctx.mut_bloom && bloom_test_ldg(ctx.mut_bloom, PP_GBLOOM_MASK, nh)) {
                            if (ctx.hit_mut) *ctx.hit_mut = true;
                            return;
                        }
                    }
                    int32_t dmid = (bloom_test(bloom, PP_BLOOM_MASK, nh))
                                   ? pp_find_macro_epoch(st, sh, in + ns, ne - ns, nh, epoch) : -1;
                    if (ctx.deps) {
                        if (dmid >= 0) ctx.deps->record(nh, st.macros[dmid].def_id);
                        else if (ctx.gbloom && bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, nh)) ctx.deps->record(nh, UINT32_MAX);
                    }
                    is_def = (dmid >= 0) ||
                             dev_streq_cstr(in + ns, ne - ns, "__LINE__") ||
                             dev_streq_cstr(in + ns, ne - ns, "__FILE__");
                }
                out.putc(is_def ? '1' : '0');
                i = k; continue;
            }

            if constexpr (TRACK_MUT) {
                if (ctx.mut_bloom && bloom_test_ldg(ctx.mut_bloom, PP_GBLOOM_MASK, ih)) {
                    if (ctx.hit_mut) *ctx.hit_mut = true;
                    return;
                }
            }

            int32_t mid = -1;
            if ((!ctx.gbloom || bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, ih)) &&
                bloom_test(bloom, PP_BLOOM_MASK, ih) &&
                st.hash_head[(uint32_t)(ih & (st.hash_cap - 1))] != PP_HASH_EMPTY) {
                mid = pp_find_macro_epoch(st, sh, id, ilen, ih, epoch);
            }
            if (ctx.deps) {
                if (mid >= 0) ctx.deps->record(ih, st.macros[mid].def_id);
                else if (ctx.gbloom && bloom_test(ctx.gbloom, PP_GBLOOM_MASK, ih)) ctx.deps->record(ih, UINT32_MAX);
            }
            if (mid >= 0) {
                int hidx = hideset_index(hideset, hs_len, mid);
                if (hidx >= 0) {
                    if (hidx < ctx.min_hs_hit) ctx.min_hs_hit = hidx;
                } else {
                if (ctx.ccache) pp_exp_bloom_set(ctx.call_exp_bloom, mid);
                const VfsMacroDef& m0 = sh.defs[st.macros[mid].def_id];
                if (m0.num_params < 0) {
                    if (m0.flags & VMD_EMPTY) {
                        out.putc(' '); i = j; continue;
                    }
                    if (m0.flags & VMD_SIMPLE_LIT) {
                        out.putc(' ');
                        out.puts(sh.text + m0.body_off, m0.body_len);
                        out.putc(' ');
                        i = j; continue;
                    }
                }

                const int32_t* eff_hs = hideset;
                int eff_hs_len = hs_len;
                uint32_t alias_hs_mark = scr.mark();
                if (m0.num_params < 0 && (m0.extra_flags & VMDX_SINGLE_IDENT)) {
                    uint32_t hcap = 0;
                    int32_t* hop_hs = (int32_t*)scr.alloc(PP_MAX_HIDESET * sizeof(int32_t), hcap);
                    if (hcap >= PP_MAX_HIDESET * sizeof(int32_t)) {
                        for (int h_i = 0; h_i < hs_len && h_i < PP_MAX_HIDESET; h_i++) hop_hs[h_i] = hideset[h_i];
                        eff_hs = hop_hs;
                        pp_follow_obj_alias<TRACK_MUT>(ctx, in, in_len, j, mid, hop_hs, eff_hs_len);
                        if constexpr (TRACK_MUT) { if (ctx.hit_mut && *ctx.hit_mut) { scr.restore(alias_hs_mark); return; } }
                    }
                }
                const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
                if (m.num_params < 0) {
                    if (m.flags & VMD_EMPTY) { scr.restore(alias_hs_mark); out.putc(' '); i = j; continue; }
                    if (m.flags & VMD_SIMPLE_LIT) {
                        scr.restore(alias_hs_mark);
                        out.putc(' '); out.puts(sh.text + m.body_off, m.body_len); out.putc(' ');
                        i = j; continue;
                    }
                    uint32_t pk_chk = j;
                    while (pk_chk < in_len && is_space_ch((unsigned char)in[pk_chk])) pk_chk++;
                    bool no_trail_paren = (pk_chk >= in_len || in[pk_chk] != '(');
                    // 1-entry object-like macro memoization (e.g. FFmpeg sha512.c `R512_16; R512_16; R512_16; R512_16;`!)
                    if (!ctx.for_if_expr && !out.overflow && no_trail_paren &&
                        mid == last_fmid && cur_line == last_fline && last_farg_l == UINT32_MAX && last_fout_l > 0) {
                        scr.restore(alias_hs_mark);
                        out.putc(' ');
                        out.puts(out.buf + last_fout_s, last_fout_l);
                        out.putc(' ');
                        i = j;
                        continue;
                    }
                    // Cross-frame 64-entry hideset-independent call memoization for non-simple object-like macros
                    // (works EVEN inside sub_buf -> collapses mm/debug.c gfpflag_names GFP_*/__GFP_*/___GFP_*!)
                    bool use_cc = (!TRACK_MUT && !ctx.for_if_expr && !out.overflow && no_trail_paren &&
                                   ctx.ccache != nullptr && m.body_len >= 12u);
                    uint64_t cc_h1 = 0, cc_h2 = 0;
                    uint32_t cc_slot = 0, cc_len = 0, cc_def = st.macros[mid].def_id;
                    const char* cc_ptr = nullptr;
                    if (use_cc && pp_ccache_lookup(ctx.ccache, ctx.cc_text, ctx.root_out_buf, cc_def, nullptr, UINT32_MAX, eff_hs, eff_hs_len, cc_h1, cc_h2, cc_slot, cc_ptr, cc_len)) {
                        scr.restore(alias_hs_mark);
                        out.putc(' ');
                        out.puts(cc_ptr, cc_len);
                        out.putc(' ');
                        i = j;
                        continue;
                    }
                    uint32_t out_mark = out.len;
                    out.putc(' ');
                    uint32_t body_out_s = out.len;
                    bool prev_dyn = ctx.used_dynamic_builtin;
                    int  prev_mhs = ctx.min_hs_hit;
                    uint64_t prev_eb0 = 0, prev_eb1 = 0, prev_eb2 = 0, prev_eb3 = 0;
                    if (use_cc) {
                        prev_eb0 = ctx.call_exp_bloom[0]; prev_eb1 = ctx.call_exp_bloom[1];
                        prev_eb2 = ctx.call_exp_bloom[2]; prev_eb3 = ctx.call_exp_bloom[3];
                        ctx.call_exp_bloom[0] = 0ULL; ctx.call_exp_bloom[1] = 0ULL;
                        ctx.call_exp_bloom[2] = 0ULL; ctx.call_exp_bloom[3] = 0ULL;
                        pp_exp_bloom_set(ctx.call_exp_bloom, mid);
                    }
                    ctx.used_dynamic_builtin = false;
                    ctx.min_hs_hit = 9999;
                    pp_substitute_and_expand<TRACK_MUT>(ctx, cur_line, mid, nullptr, nullptr, nullptr, 0, out, eff_hs, eff_hs_len, depth);
                    bool call_dyn = ctx.used_dynamic_builtin;
                    int  call_mhs = ctx.min_hs_hit;
                    ctx.used_dynamic_builtin = prev_dyn || call_dyn;
                    ctx.min_hs_hit           = (prev_mhs < call_mhs) ? prev_mhs : call_mhs;
                    if (!call_dyn && !ctx.for_if_expr && !out.overflow && out.len <= out.cap && no_trail_paren) {
                        uint32_t out_l = out.len - body_out_s;
                        if (out_l >= 32u) {
                            last_fmid   = mid;
                            last_farg_s = 0;
                            last_farg_l = UINT32_MAX;
                            last_fout_s = body_out_s;
                            last_fout_l = out_l;
                            last_fline  = cur_line;
                        }
                        if (use_cc && call_mhs >= eff_hs_len && out_l >= 16u) {
                            pp_ccache_store(ctx.ccache, ctx.cc_text, ctx.root_out_buf, cc_slot, cc_h1, cc_h2, ctx.call_exp_bloom, cc_def, UINT32_MAX, out.buf, body_out_s, out_l);
                        }
                    }
                    if (use_cc) {
                        ctx.call_exp_bloom[0] |= prev_eb0; ctx.call_exp_bloom[1] |= prev_eb1;
                        ctx.call_exp_bloom[2] |= prev_eb2; ctx.call_exp_bloom[3] |= prev_eb3;
                    }
                    i = j;
                    if (!no_trail_paren && out.len > out_mark) {
                        uint32_t extra_lines = 0;
                        pp_expand_trailing_chain<TRACK_MUT>(ctx, cur_line, in, in_len, i, out_mark, out, eff_hs, eff_hs_len, depth, extra_lines);
                        for (uint32_t nl = 0; nl < extra_lines; nl++) out.putc('\n');
                        cur_line += extra_lines;
                    }
                    scr.restore(alias_hs_mark);
                    out.putc(' ');
                    continue;
                } else {
                    uint32_t k = j;
                    while (k < in_len) {
                        if (is_space_ch((unsigned char)in[k])) { k++; continue; }
                        if (in[k] == '\\' && k + 1 < in_len && in[k + 1] == '\n') { k += 2; continue; }
                        if (in[k] == '/' && k + 1 < in_len && in[k + 1] == '*') {
                            k += 2;
                            while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) k++;
                            if (k + 1 < in_len) k += 2;
                            continue;
                        }
                        if (in[k] == '/' && k + 1 < in_len && in[k + 1] == '/') {
                            k += 2; while (k < in_len && in[k] != '\n') k++; continue;
                        }
                        break;
                    }
                    if (k < in_len && in[k] == '(') {
                        // Ultra-fast path: VMD_FUNC_CONST or live VMD_CALL_WRAPPER chain terminating in VMD_FUNC_CONST or VMDX_PAREN_ARG
                        // (collapses BUILD_BUG_ON -> __compiletime_assert AND FFmpeg AV_LE2NE64C(x) -> AV_LE2NEC(64, x) -> (x)!)
                        const VfsMacroDef* const_m = nullptr;
                        int8_t paren_wrap_mode = -1; // 0 = direct `arg`, 1 = `(arg)`
                        if (!ctx.for_if_expr) {
                            if (m.flags & VMD_FUNC_CONST) {
                                const_m = &m;
                            } else if ((m.extra_flags & VMDX_PAREN_ARG) && m.num_params == 1 && !m.is_variadic && m.paste_sfx_off == 0u) {
                                paren_wrap_mode = (int8_t)m.paste_sfx_len;
                            } else if (m.flags & VMD_CALL_WRAPPER) {
                                int32_t cmid = mid;
                                for (int hop = 0; hop < 6; hop++) {
                                    const VfsMacroDef& cm = sh.defs[st.macros[cmid].def_id];
                                    const char* cn = sh.text + cm.body_off + cm.paste_sfx_off;
                                    uint32_t cl = cm.paste_sfx_len;
                                    uint64_t ch = fnv1a_hash(cn, cl);
                                    int32_t nmid = (bloom_test(bloom, PP_BLOOM_MASK, ch) &&
                                                    st.hash_head[(uint32_t)(ch & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                                                   ? pp_find_macro_epoch(st, sh, cn, cl, ch, epoch) : -1;
                                    if (nmid < 0 || nmid == cmid || hideset_contains(eff_hs, eff_hs_len, nmid)) break;
                                    const VfsMacroDef& nm = sh.defs[st.macros[nmid].def_id];
                                    if (nm.num_params < 0) break;
                                    if (nm.flags & VMD_FUNC_CONST) {
                                        if (ctx.deps) {
                                            int32_t rmid = mid;
                                            for (int rh = 0; rh <= hop; rh++) {
                                                const VfsMacroDef& rm = sh.defs[st.macros[rmid].def_id];
                                                const char* rn = sh.text + rm.body_off + rm.paste_sfx_off;
                                                uint32_t rl = rm.paste_sfx_len;
                                                uint64_t rh_h = fnv1a_hash(rn, rl);
                                                int32_t rnmid = pp_find_macro_epoch(st, sh, rn, rl, rh_h, epoch);
                                                if (rnmid < 0) break;
                                                ctx.deps->record(rh_h, st.macros[rnmid].def_id);
                                                rmid = rnmid;
                                            }
                                        }
                                        const_m = &nm;
                                        break;
                                    }
                                    if (hop == 0 && (nm.extra_flags & VMDX_PAREN_ARG) && m._pad_vmd > 0 &&
                                        nm.paste_sfx_off == (uint8_t)(m._pad_vmd - 1u)) {
                                        if (ctx.deps) ctx.deps->record(ch, st.macros[nmid].def_id);
                                        paren_wrap_mode = (int8_t)nm.paste_sfx_len;
                                        break;
                                    }
                                    if (!(nm.flags & VMD_CALL_WRAPPER)) break;
                                    cmid = nmid;
                                }
                            }
                        }
                        if (const_m) {
                            k++;
                            int pd = 1;
                            uint32_t alines = 0;
                            while (k < in_len && pd > 0) {
                                char ac = in[k];
                                if (ac == '\n') { alines++; k++; continue; }
                                if (ac == '\\' && k + 1 < in_len && in[k + 1] == '\n') { alines++; k += 2; continue; }
                                if (ac == '/' && k + 1 < in_len && in[k + 1] == '/') {
                                    k += 2; while (k < in_len && in[k] != '\n') k++; continue;
                                }
                                if (ac == '/' && k + 1 < in_len && in[k + 1] == '*') {
                                    k += 2;
                                    while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) {
                                        if (in[k] == '\n') alines++;
                                        k++;
                                    }
                                    if (k + 1 < in_len) k += 2;
                                    continue;
                                }
                                if (ac == '"' || ac == '\'') {
                                    char q = ac; k++;
                                    while (k < in_len && in[k] != q) {
                                        if (in[k] == '\\' && k + 1 < in_len) { if (in[k + 1] == '\n') alines++; k += 2; }
                                        else { if (in[k] == '\n') alines++; k++; }
                                    }
                                    if (k < in_len) k++;
                                    continue;
                                }
                                if (ac == '(') pd++;
                                else if (ac == ')') pd--;
                                k++;
                            }
                            scr.restore(alias_hs_mark);
                            out.putc(' ');
                            if (const_m->body_len > 0) out.puts(sh.text + const_m->body_off, const_m->body_len);
                            out.putc(' ');
                            for (uint32_t nl = 0; nl < alines; nl++) out.putc('\n');
                            cur_line += alines;
                            i = k;
                            continue;
                        }
                        k++;
                        uint32_t raw_a_s = k;
                        uint32_t arg_mark = scr.mark();
                        uint32_t s_aoff[2];
                        uint32_t s_alen[2];
                        uint32_t* arg_off = s_aoff;
                        uint32_t* arg_len = s_alen;
                        uint32_t arg_lines = 0;
                        int nargs = 0;
                        bool fast_1p_done = false;
                        if (m.num_params == 1 && !m.is_variadic) {
                            // Zero-scratch-alloc inline single-arg scanner (hits TIMES256/ENTRY/HWEIGHT/BIT/UINT64_C!)
                            uint32_t fk = k;
                            int pd = 1;
                            bool simple = true;
                            while (fk < in_len && pd > 0) {
                                char ac = in[fk];
                                if (ac == '(') { pd++; fk++; }
                                else if (ac == ')') { pd--; fk++; }
                                else if (ac == '"' || ac == '\'' || ac == '/' || ac == '\\' || ac == '\n' || (ac == ',' && pd == 1)) {
                                    simple = false; break;
                                } else fk++;
                            }
                            if (simple && pd == 0) {
                                s_aoff[0] = k;
                                s_alen[0] = (fk > k + 1u) ? (fk - 1u - k) : 0u;
                                nargs = 1;
                                k = fk;
                                fast_1p_done = true;
                            }
                        }
                        if (!fast_1p_done) {
                            uint32_t acap = 0;
                            uint32_t need_a = (uint32_t)(m.num_params + 2);
                            if (need_a < 8u) need_a = 8u;
                            if (need_a > PP_MAX_PARAMS + 2u) need_a = PP_MAX_PARAMS + 2u;
                            uint32_t* arg_arr = (uint32_t*)scr.alloc(need_a * 2u * sizeof(uint32_t), acap);
                            int max_args = (int)(acap / (2u * sizeof(uint32_t)));
                            if (max_args > (int)(PP_MAX_PARAMS + 1)) max_args = (int)(PP_MAX_PARAMS + 1);
                            arg_off = arg_arr;
                            arg_len = arg_arr + max_args;
                            nargs = pp_collect_func_args(in, in_len, k, m, arg_off, arg_len, max_args, arg_lines);
                        }
                        uint32_t raw_a_l = (k > raw_a_s) ? (k - 1u - raw_a_s) : 0u;
                        uint32_t pk_chk = k;
                        while (pk_chk < in_len && is_space_ch((unsigned char)in[pk_chk])) pk_chk++;
                        bool no_trail_paren = (pk_chk >= in_len || in[pk_chk] != '(');

                        // Inline VMD_PASTE_SUFFIX fast path (e.g. UINT64_C(0x1010101) -> 0x1010101UL): ZERO pp_substitute_and_expand call!
                        if ((m.flags & VMD_PASTE_SUFFIX) && nargs >= 1 && no_trail_paren && arg_lines == 0) {
                            const char* a = in + arg_off[0];
                            uint32_t al = arg_len[0];
                            while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                            while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                            if (al > 0 && is_digit_ch((unsigned char)a[0])) {
                                bool simple_num = true;
                                for (uint32_t q = 1; q < al; q++) {
                                    if (!is_ident_cont_ch((unsigned char)a[q])) { simple_num = false; break; }
                                }
                                if (simple_num) {
                                    out.putc(' ');
                                    out.puts(a, al);
                                    out.puts(sh.text + m.body_off + m.paste_sfx_off, m.paste_sfx_len);
                                    out.putc(' ');
                                    scr.restore(arg_mark);
                                    scr.restore(alias_hs_mark);
                                    i = k;
                                    continue;
                                }
                            }
                        }

                        // Inline VMDX_PAREN_ARG / VMD_CALL_WRAPPER->VMDX_PAREN_ARG fast path (e.g. AV_LE2NE64C(x) -> (x)): ZERO sub_buf/rescan!
                        if (paren_wrap_mode >= 0 && nargs >= 1 && no_trail_paren && arg_lines == 0) {
                            const char* a = in + arg_off[0];
                            uint32_t al = arg_len[0];
                            while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                            while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                            out.putc(' ');
                            if (paren_wrap_mode) out.putc('(');
                            if (al > 0) {
                                if (!pp_slice_needs_expand<TRACK_MUT>(a, al, bloom, ctx.gbloom, false, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                                    out.puts(a, al);
                                } else {
                                    pp_expand_buffer<TRACK_MUT>(ctx, cur_line, a, al, out, eff_hs, eff_hs_len, depth + 1);
                                }
                            }
                            if (paren_wrap_mode) out.putc(')');
                            out.putc(' ');
                            scr.restore(arg_mark);
                            scr.restore(alias_hs_mark);
                            i = k;
                            continue;
                        }

                        if (!ctx.for_if_expr && !out.overflow && no_trail_paren && arg_lines == 0 &&
                            mid == last_fmid && cur_line == last_fline && raw_a_l == last_farg_l &&
                            last_fout_l > 0 && dev_streq(in + raw_a_s, raw_a_l, in + last_farg_s, raw_a_l)) {
                            scr.restore(arg_mark);
                            scr.restore(alias_hs_mark);
                            out.putc(' ');
                            out.puts(out.buf + last_fout_s, last_fout_l);
                            out.putc(' ');
                            i = k;
                            continue;
                        }

                        // Cross-frame 64-entry hideset-independent call memoization
                        // (caches heavy calls body_len>=48 AND tiny 1-arg calls like UL(1)/_UL(1)/BIT(nr); skips unique-arg tiny wrappers like AV_LE2NE64C!)
                        bool tiny_1p_cc = (m.num_params == 1 && !m.is_variadic && raw_a_l <= 12u);
                        bool use_cc = (!TRACK_MUT && !ctx.for_if_expr && !out.overflow && no_trail_paren &&
                                       arg_lines == 0 && raw_a_l <= 512u && ctx.ccache != nullptr &&
                                       !(m.flags & (VMD_FUNC_NO_RESCAN | VMD_PASTE_SUFFIX)) &&
                                       (m.body_len >= 48u || tiny_1p_cc));
                        uint64_t cc_h1 = 0, cc_h2 = 0;
                        uint32_t cc_slot = 0, cc_len = 0, cc_def = st.macros[mid].def_id;
                        const char* cc_ptr = nullptr;
                        if (use_cc && pp_ccache_lookup(ctx.ccache, ctx.cc_text, ctx.root_out_buf, cc_def, in + raw_a_s, raw_a_l, eff_hs, eff_hs_len, cc_h1, cc_h2, cc_slot, cc_ptr, cc_len)) {
                            scr.restore(arg_mark);
                            scr.restore(alias_hs_mark);
                            out.putc(' ');
                            out.puts(cc_ptr, cc_len);
                            out.putc(' ');
                            i = k;
                            continue;
                        }

                        uint32_t out_mark = out.len;
                        out.putc(' ');
                        uint32_t body_out_s = out.len;
                        bool prev_dyn = ctx.used_dynamic_builtin;
                        int  prev_mhs = ctx.min_hs_hit;
                        uint64_t prev_eb0 = 0, prev_eb1 = 0, prev_eb2 = 0, prev_eb3 = 0;
                        if (use_cc) {
                            prev_eb0 = ctx.call_exp_bloom[0]; prev_eb1 = ctx.call_exp_bloom[1];
                            prev_eb2 = ctx.call_exp_bloom[2]; prev_eb3 = ctx.call_exp_bloom[3];
                            ctx.call_exp_bloom[0] = 0ULL; ctx.call_exp_bloom[1] = 0ULL;
                            ctx.call_exp_bloom[2] = 0ULL; ctx.call_exp_bloom[3] = 0ULL;
                            pp_exp_bloom_set(ctx.call_exp_bloom, mid);
                        }
                        ctx.used_dynamic_builtin = false;
                        ctx.min_hs_hit = 9999;
                        if (m.body_len > 0) {
                            if ((m.flags & VMD_FUNC_NO_RESCAN) && !ctx.for_if_expr && sh.nr_segs && m.nr_seg_cnt > 0) {
                                pp_expand_nr_segs<TRACK_MUT>(ctx, cur_line, m, in, arg_off, arg_len, nargs, out, eff_hs, eff_hs_len, depth);
                            } else {
                                uint32_t c_pre_mask = 0u;
                                if (!TRACK_MUT && !ctx.for_if_expr && skips && sk_idx < num_skips) {
                                    int lim_a = (nargs < 32) ? nargs : 32;
                                    for (int ai = 0; ai < lim_a; ai++) {
                                        uint32_t ts = arg_off[ai];
                                        uint32_t te = ts + arg_len[ai];
                                        while (ts < te && is_space_ch((unsigned char)in[ts])) ts++;
                                        while (te > ts && is_space_ch((unsigned char)in[te - 1])) te--;
                                        if (te >= ts + 32u) {
                                            for (int si = sk_idx; si < num_skips; si++) {
                                                if (skips[si].s <= ts && te <= skips[si].e) { c_pre_mask |= (1u << ai); break; }
                                                if (skips[si].s > ts) break;
                                            }
                                        }
                                    }
                                }
                                pp_substitute_and_expand<TRACK_MUT>(ctx, cur_line, mid, in, arg_off, arg_len, nargs, out, eff_hs, eff_hs_len, depth, c_pre_mask);
                            }
                        }
                        bool call_dyn = ctx.used_dynamic_builtin;
                        int  call_mhs = ctx.min_hs_hit;
                        ctx.used_dynamic_builtin = prev_dyn || call_dyn;
                        ctx.min_hs_hit           = (prev_mhs < call_mhs) ? prev_mhs : call_mhs;
                        if (!call_dyn && !ctx.for_if_expr && !out.overflow && out.len <= out.cap &&
                            no_trail_paren && arg_lines == 0) {
                            uint32_t out_l = out.len - body_out_s;
                            if (out_l >= 8u) {
                                last_fmid   = mid;
                                last_farg_s = raw_a_s;
                                last_farg_l = raw_a_l;
                                last_fout_s = body_out_s;
                                last_fout_l = out_l;
                                last_fline  = cur_line;
                            }
                            if (use_cc && call_mhs >= eff_hs_len && out_l >= (tiny_1p_cc ? 5u : 32u)) {
                                pp_ccache_store(ctx.ccache, ctx.cc_text, ctx.root_out_buf, cc_slot, cc_h1, cc_h2, ctx.call_exp_bloom, cc_def, raw_a_l, out.buf, body_out_s, out_l);
                            }
                        }
                        if (use_cc) {
                            ctx.call_exp_bloom[0] |= prev_eb0; ctx.call_exp_bloom[1] |= prev_eb1;
                            ctx.call_exp_bloom[2] |= prev_eb2; ctx.call_exp_bloom[3] |= prev_eb3;
                        }
                        scr.restore(arg_mark);
                        i = k;
                        if (!no_trail_paren && out.len > out_mark) {
                            pp_expand_trailing_chain<TRACK_MUT>(ctx, cur_line, in, in_len, i, out_mark, out, eff_hs, eff_hs_len, depth, arg_lines);
                        }
                        scr.restore(alias_hs_mark);
                        out.putc(' ');
                        for (uint32_t nl = 0; nl < arg_lines; nl++) out.putc('\n');
                        cur_line += arg_lines;
                        continue;
                    }
                    scr.restore(alias_hs_mark);
                }
                }
            }
            out.puts(id, ilen);
            i = j; continue;
        }
        // Fast-path 3: numeric literals
        if (cc == 2) {
            uint32_t j = i + 1;
            bool hex = (c == '0' && j < in_len && (in[j] == 'x' || in[j] == 'X'));
            while (j < in_len) {
                unsigned char nc = (unsigned char)in[j];
                if (is_ident_cont_ch(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        j++;
                        if (j < in_len && (in[j] == '+' || in[j] == '-')) j++;
                        continue;
                    }
                    j++;
                } else break;
            }
            out.puts(in + i, j - i);
            i = j;
            continue;
        }
        // Special characters (\0, \n, \, /, ", ')
        if (c == '\n') { cur_line++; out.putc('\n'); i++; continue; }
        if (c == '\0') { i++; continue; }
        if (c == '\\' && i + 1 < in_len && in[i + 1] == '\n') { cur_line++; i += 2; continue; }
        if (c == '/' && i + 1 < in_len && in[i + 1] == '/') {
            i += 2; while (i < in_len && in[i] != '\n') i++;
            out.putc(' '); continue;
        }
        if (c == '/' && i + 1 < in_len && in[i + 1] == '*') {
            i += 2; out.putc(' ');
            uint32_t nl_cnt = 0;
            while (i + 1 < in_len) {
                // 8-byte borrow-free SWAR fast-skip for large block comments (e.g. Linux bpf.h 165KB doc comment!)
                if (i + 9 < in_len && (((uintptr_t)(in + i) & 7u) == 0u)) {
                    while (i + 9 < in_len) {
                        uint64_t w = *(const uint64_t*)(in + i);
                        uint64_t x1 = w ^ 0x2A2A2A2A2A2A2A2AULL; // '*'
                        uint64_t m1 = ~(((x1 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x1 | 0x7F7F7F7F7F7F7F7FULL);
                        if (m1 != 0ULL) {
                            uint64_t x3 = w ^ 0x2F2F2F2F2F2F2F2FULL; // '/'
                            uint64_t m3 = ~(((x3 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x3 | 0x7F7F7F7F7F7F7F7FULL);
                            if (m3 != 0ULL || in[i + 8] == '/') break;
                        }
                        uint64_t x2 = w ^ 0x0A0A0A0A0A0A0A0AULL; // '\n'
                        uint64_t m2 = ~(((x2 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x2 | 0x7F7F7F7F7F7F7F7FULL);
                        if (m2 != 0ULL) nl_cnt += (uint32_t)__popcll(m2);
                        i += 8;
                    }
                }
                char ch = in[i];
                if (ch == '*' && in[i + 1] == '/') { i += 2; break; }
                if (ch == '\n') nl_cnt++;
                i++;
            }
            if (nl_cnt > 0) {
                cur_line += nl_cnt;
                uint32_t can = (out.len < out.cap) ? (out.cap - out.len) : 0u;
                uint32_t wr = (nl_cnt < can) ? nl_cnt : can;
                for (uint32_t q = 0; q < wr; q++) out.buf[out.len + q] = '\n';
                if (nl_cnt > can) out.overflow = true;
                out.len += nl_cnt;
            }
            continue;
        }
        if (c == '"' || c == '\'') {
            char q = (char)c;
            out.putc(q); i++;
            while (i < in_len && in[i] != q) {
                if (in[i] == '\\' && i + 1 < in_len) {
                    if (in[i + 1] == '\n') { cur_line++; i += 2; continue; }
                    out.putc(in[i++]); out.putc(in[i++]);
                } else {
                    if (in[i] == '\n') cur_line++;
                    out.putc(in[i++]);
                }
            }
            if (i < in_len) out.putc(in[i++]);
            continue;
        }
        out.putc((char)c);
        i++;
    }
}

// 256-byte LUT for ITF_SUBST when has_hash==true: 0=safe batch copy (punctuation), 1=ident, 2=digit, 3=ws/quote/#
static __device__ __constant__ const uint8_t PP_CC_SUB[256] = {
    0,0,0,0,0,0,0,0, 0,3,3,0,0,3,0,0, // 0x00..0x0F (\t,\n,\r=3)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x10..0x1F
    3,0,3,3,1,0,0,3, 0,0,0,0,0,0,0,0, // 0x20..0x2F (' '=3, "=3, #=3, $=1, '=3)
    2,2,2,2,2,2,2,2, 2,2,0,0,0,0,0,0, // 0x30..0x3F (0-9=2)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x40..0x4F (A-O=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,1, // 0x50..0x5F (P-Z=1, _=1)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x60..0x6F (a-o=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,0, // 0x70..0x7F (p-z=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
};

__device__ __noinline__ void pp_out_puts_ni(PpOutBuf& out, const char* s, uint32_t n) {
    out.puts(s, n);
}

// ============================================================
// Outlined Cold Helpers + Explicit-Stack Iterative Macro Expander (k_pp_expand_misses)
// Eliminates 231KB mutual recursion & ~300 local-memory ABI spills per macro call!
// ============================================================
__device__ __noinline__ bool pp_slice_needs_expand_ni(
    const char* s, uint32_t len,
    const uint32_t* bloom, const uint32_t* gbloom, PpDepLog* deps)
{
    return pp_slice_needs_expand<false>(s, len, bloom, gbloom, false, nullptr, nullptr, deps);
}

__device__ __noinline__ bool pp_emit_special_builtin_ni(
    PpExpCtx& ctx, uint32_t cur_line, const char* id, uint32_t ilen, uint32_t pos_i, PpOutBuf& out)
{
    if (ilen == 8 && dev_streq_cstr(id, 8, "__LINE__")) {
        ctx.used_dynamic_builtin = true;
        out.put_uint(cur_line);
        return true;
    }
    if (ilen == 8 && dev_streq_cstr(id, 8, "__FILE__")) {
        ctx.used_dynamic_builtin = true;
        out.putc('"');
        const GpuVfs& vfs = *ctx.vfs;
        if (ctx.file_id >= 0 && ctx.file_id < (int32_t)vfs.num_files) {
            const VfsFileEntry& f = vfs.d_files[ctx.file_id];
            out.puts(vfs.d_paths + f.path_off, f.path_len);
        }
        out.putc('"');
        return true;
    }
    if (ilen == 14 && dev_streq_cstr(id, 14, "__GPUCC_STEM__")) {
        ctx.used_dynamic_builtin = true;
        out.putc('"');
        const GpuVfs& vfs = *ctx.vfs;
        if (ctx.file_id >= 0 && ctx.file_id < (int32_t)vfs.num_files) {
            const VfsFileEntry& f = vfs.d_files[ctx.file_id];
            const char* p = vfs.d_paths + f.path_off;
            uint32_t s0 = 0, e0 = f.path_len;
            for (uint32_t q = 0; q < f.path_len; q++) if (p[q] == '/') s0 = q + 1;
            for (uint32_t q = f.path_len; q > s0; q--) if (p[q - 1] == '.') { e0 = q - 1; break; }
            for (uint32_t q = s0; q < e0; q++) out.putc(p[q] == '-' ? '_' : p[q]);
        }
        out.putc('"');
        return true;
    }
    if (ilen == 11 && dev_streq_cstr(id, 11, "__COUNTER__")) {
        ctx.used_dynamic_builtin = true;
        out.put_uint(cur_line * 31u + pos_i);
        return true;
    }
    return false;
}

__device__ __noinline__ void pp_skip_block_comment_ni(
    const char* in, uint32_t in_len, uint32_t& i, uint32_t& cur_line, PpOutBuf& out)
{
    i += 2;
    out.putc(' ');
    uint32_t nl_cnt = 0;
    while (i + 1 < in_len) {
        if (i + 9 < in_len && (((uintptr_t)(in + i) & 7u) == 0u)) {
            while (i + 9 < in_len) {
                uint64_t w = *(const uint64_t*)(in + i);
                uint64_t x1 = w ^ 0x2A2A2A2A2A2A2A2AULL;
                uint64_t m1 = ~(((x1 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x1 | 0x7F7F7F7F7F7F7F7FULL);
                if (m1 != 0ULL) {
                    uint64_t x3 = w ^ 0x2F2F2F2F2F2F2F2FULL;
                    uint64_t m3 = ~(((x3 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x3 | 0x7F7F7F7F7F7F7F7FULL);
                    if (m3 != 0ULL || in[i + 8] == '/') break;
                }
                uint64_t x2 = w ^ 0x0A0A0A0A0A0A0A0AULL;
                uint64_t m2 = ~(((x2 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x2 | 0x7F7F7F7F7F7F7F7FULL);
                if (m2 != 0ULL) nl_cnt += (uint32_t)__popcll(m2);
                i += 8;
            }
        }
        char ch = in[i];
        if (ch == '*' && in[i + 1] == '/') { i += 2; break; }
        if (ch == '\n') nl_cnt++;
        i++;
    }
    if (nl_cnt > 0) {
        cur_line += nl_cnt;
        uint32_t can = (out.len < out.cap) ? (out.cap - out.len) : 0u;
        uint32_t wr = (nl_cnt < can) ? nl_cnt : can;
        for (uint32_t q = 0; q < wr; q++) out.buf[out.len + q] = '\n';
        if (nl_cnt > can) out.overflow = true;
        out.len += nl_cnt;
    }
}

__device__ __noinline__ void pp_resolve_call_wrapper_ni(
    PpExpCtx& ctx, int32_t mid, const VfsMacroDef& m,
    const int32_t* eff_hs, int eff_hs_len,
    const VfsMacroDef*& out_const_m, int8_t& out_paren_mode)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    uint32_t epoch = ctx.epoch;
    int32_t cmid = mid;
    for (int hop = 0; hop < 6; hop++) {
        const VfsMacroDef& cm = sh.defs[st.macros[cmid].def_id];
        const char* cn = sh.text + cm.body_off + cm.paste_sfx_off;
        uint32_t cl = cm.paste_sfx_len;
        uint64_t ch = fnv1a_hash(cn, cl);
        int32_t nmid = (bloom_test(bloom, PP_BLOOM_MASK, ch) &&
                        st.hash_head[(uint32_t)(ch & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                       ? pp_find_macro_epoch(st, sh, cn, cl, ch, epoch) : -1;
        if (nmid < 0 || nmid == cmid || hideset_contains(eff_hs, eff_hs_len, nmid)) break;
        const VfsMacroDef& nm = sh.defs[st.macros[nmid].def_id];
        if (nm.num_params < 0) break;
        if (nm.flags & VMD_FUNC_CONST) {
            if (ctx.deps) {
                int32_t rmid = mid;
                for (int rh = 0; rh <= hop; rh++) {
                    const VfsMacroDef& rm = sh.defs[st.macros[rmid].def_id];
                    const char* rn = sh.text + rm.body_off + rm.paste_sfx_off;
                    uint32_t rl = rm.paste_sfx_len;
                    uint64_t rh_h = fnv1a_hash(rn, rl);
                    int32_t rnmid = pp_find_macro_epoch(st, sh, rn, rl, rh_h, epoch);
                    if (rnmid < 0) break;
                    ctx.deps->record(rh_h, st.macros[rnmid].def_id);
                    rmid = rnmid;
                }
            }
            out_const_m = &nm;
            return;
        }
        if (hop == 0 && (nm.extra_flags & VMDX_PAREN_ARG) && m._pad_vmd > 0 &&
            nm.paste_sfx_off == (uint8_t)(m._pad_vmd - 1u)) {
            if (ctx.deps) ctx.deps->record(ch, st.macros[nmid].def_id);
            out_paren_mode = (int8_t)nm.paste_sfx_len;
            return;
        }
        if (!(nm.flags & VMD_CALL_WRAPPER)) break;
        cmid = nmid;
    }
}

__device__ __noinline__ uint32_t pp_skip_func_const_args_ni(
    const char* in, uint32_t in_len, uint32_t& k)
{
    k++;
    int pd = 1;
    uint32_t alines = 0;
    while (k < in_len && pd > 0) {
        char ac = in[k];
        if (ac == '\n') { alines++; k++; continue; }
        if (ac == '\\' && k + 1 < in_len && in[k + 1] == '\n') { alines++; k += 2; continue; }
        if (ac == '/' && k + 1 < in_len && in[k + 1] == '/') {
            k += 2; while (k < in_len && in[k] != '\n') k++; continue;
        }
        if (ac == '/' && k + 1 < in_len && in[k + 1] == '*') {
            k += 2;
            while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) {
                if (in[k] == '\n') alines++;
                k++;
            }
            if (k + 1 < in_len) k += 2;
            continue;
        }
        if (ac == '"' || ac == '\'') {
            char q = ac; k++;
            while (k < in_len && in[k] != q) {
                if (in[k] == '\\' && k + 1 < in_len) { if (in[k + 1] == '\n') alines++; k += 2; }
                else { if (in[k] == '\n') alines++; k++; }
            }
            if (k < in_len) k++;
            continue;
        }
        if (ac == '(') pd++;
        else if (ac == ')') pd--;
        k++;
    }
    return alines;
}

__device__ __noinline__ bool pp_try_paste_suffix_ni(
    const VfsMacroDef& m, const PpVfsShared& sh,
    const char* arg_buf, uint32_t aoff, uint32_t alen, PpOutBuf& out)
{
    const char* a = arg_buf + aoff;
    uint32_t al = alen;
    while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
    while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
    if (al > 0 && is_digit_ch((unsigned char)a[0])) {
        for (uint32_t q = 1; q < al; q++) {
            if (!is_ident_cont_ch((unsigned char)a[q])) return false;
        }
        out.puts(a, al);
        out.puts(sh.text + m.body_off + m.paste_sfx_off, m.paste_sfx_len);
        return true;
    }
    return false;
}

__device__ __noinline__ uint32_t pp_check_pre_exp_mask_ni(
    const char* in, const PpSpanSkip* skips, int sk_idx, int num_skips,
    const uint32_t* arg_off, const uint32_t* arg_len, int nargs)
{
    uint32_t mask = 0u;
    int lim_a = (nargs < 32) ? nargs : 32;
    for (int ai = 0; ai < lim_a; ai++) {
        uint32_t ts = arg_off[ai];
        uint32_t te = ts + arg_len[ai];
        while (ts < te && is_space_ch((unsigned char)in[ts])) ts++;
        while (te > ts && is_space_ch((unsigned char)in[te - 1])) te--;
        if (te >= ts + 32u) {
            for (int si = sk_idx; si < num_skips; si++) {
                if (skips[si].s <= ts && te <= skips[si].e) { mask |= (1u << ai); break; }
                if (skips[si].s > ts) break;
            }
        }
    }
    return mask;
}

__device__ __noinline__ uint64_t pp_build_param_fchar_mask_ni(const VfsMacroDef& m, const PpVfsShared& sh) {
    uint64_t mask = 0ULL;
    if (m.num_params >= 0) {
        int tot = m.num_params + (m.has_named_va ? 1 : 0);
        for (int k = 0; k < tot; k++) {
            unsigned char fc = (unsigned char)sh.text[sh.params[m.param_start + k].off];
            mask |= (1ULL << (fc & 63u));
        }
        if (m.is_variadic && !m.has_named_va) mask |= (1ULL << ('_' & 63u));
    }
    return mask;
}

enum PpIterKind : uint8_t {
    ITF_SCAN  = 0,
    ITF_SUBST = 1,
    ITF_NRSEG = 2,
};

enum PpPopAction : uint8_t {
    POP_ROOT       = 0,
    POP_OBJ_DONE   = 1,
    POP_FUNC_DONE  = 2,
    POP_PAREN_DONE = 3,
    POP_SUBST_ARG  = 4,
    POP_NRSEG_ARG  = 5,
    POP_TRAIL_DONE = 6,
    POP_NRSEG_DONE = 7,
};

enum PpCallFlags : uint8_t {
    CF_NO_TRAIL   = 1 << 0,
    CF_USE_CC     = 1 << 1,
    CF_TINY_CC    = 1 << 2,
    CF_PREV_DYN   = 1 << 3,
    CF_PAREN_WRAP = 1 << 4,
};

static constexpr int PP_ITER_MAX_STK = 20;

// Compact <=200B explicit stack frame (20 * 200 = 4,000B -> 16 blocks = 64,000B <= 64KB SMEM, keeping 64KB L1/SM!)
struct PpIterFrame {
    const char* in;
    const int32_t* hs;
    PpOutBuf out;
    uint32_t cur_line;
    uint32_t scr_mark;
    uint32_t i;
    uint32_t in_len;
    int16_t  hs_len;
    uint8_t  kind;
    uint8_t  pop_act;
    uint8_t  depth;
    uint8_t  sub_flags; // bit0=has_hash, bit1=prev_was_paste, bit2=has_scr_mark
    uint16_t _pad0;

    union {
        struct {
            const PpSpanSkip* skips;
            const int32_t* call_eff_hs;
            uint64_t call_cc_h1, call_cc_h2;
            uint64_t call_prev_eb[4];
            uint32_t next_sk_s;
            int32_t  last_fmid;
            uint32_t last_farg_s, last_farg_l, last_fout_s, last_fout_l, last_fline;
            int32_t  call_mid;
            uint32_t call_def_id;
            uint32_t call_out_mark, call_body_s;
            uint32_t call_arg_mark, call_alias_mark;
            uint32_t call_raw_as, call_raw_al;
            uint16_t call_arg_lines;
            int16_t  call_eff_hs_len;
            int16_t  call_prev_mhs;
            uint8_t  num_skips;
            uint8_t  sk_idx;
            uint8_t  call_cc_slot;
            uint8_t  call_flags;
            uint8_t  trail_cnt;
        } scan;

        struct {
            const char*     arg_buf;
            const uint32_t* arg_off;
            const uint32_t* arg_len;
            PpSpanSkip*     skips;
            uint64_t        p_fchar_mask;
            int32_t  mid;
            uint32_t def_id;
            uint32_t pre_exp_mask;
            uint32_t arg_memo_off[6];
            uint32_t arg_memo_len[6];
            uint32_t arg_s0;
            uint32_t post_j;
            uint32_t s_aoff0, s_alen0; // inline storage for fast 1-param arg so no scratch needed!
            int16_t  nargs;
            uint8_t  cur_pidx;
            uint8_t  n_skips;
            uint8_t  arg_memo_st[6];
        } subst;

        struct {
            const char*     arg_buf;
            const uint32_t* arg_off;
            const uint32_t* arg_len;
            uint32_t nr_seg_off;
            uint32_t def_id;
            uint32_t p_off[6]; // if p_st==1 -> offset in arg_buf; if p_st==2 -> offset in out.buf
            uint32_t p_len[6];
            uint32_t arg_s0;
            uint32_t s_aoff0, s_alen0;
            int16_t  nargs;
            uint8_t  cur_pidx;
            uint8_t  p_st[6];
        } nrseg;
    } u;
};
static_assert(sizeof(PpIterFrame) <= 200u, "PpIterFrame must be <= 200B for 16 blocks/SM in 64KB SMEM");

// Outlined helper: push macro body frame (ITF_NRSEG or ITF_SUBST) onto stk[parent_sp + 1]
// Eliminates 3x lambda inlining (~50KB SASS!) inside pp_expand_iter!
__device__ __noinline__ bool pp_iter_start_macro_body_ni(
    PpExpCtx& ctx, PpIterFrame* stk, int parent_sp, uint8_t pop_act, uint32_t cur_line, int32_t mid,
    const char* arg_buf, const uint32_t* arg_off, const uint32_t* arg_len, int nargs,
    uint32_t s_aoff0, uint32_t s_alen0, bool use_inline_1p,
    PpOutBuf& dst_out, const int32_t* eff_hs, int eff_hs_len,
    uint8_t depth, uint32_t pre_exp_mask)
{
    const PpTuState&   st  = *ctx.st;
    const PpVfsShared& sh  = *ctx.sh;
    PpScratch&         scr = *ctx.scr;

    uint32_t def_id = st.macros[mid].def_id;
    const VfsMacroDef& m = sh.defs[def_id];
    if (m.body_len == 0) return false;

    if ((m.flags & VMD_PASTE_SUFFIX) && nargs >= 1) {
        uint32_t a0o = use_inline_1p ? s_aoff0 : arg_off[0];
        uint32_t a0l = use_inline_1p ? s_alen0 : arg_len[0];
        if (pp_try_paste_suffix_ni(m, sh, arg_buf, a0o, a0l, dst_out)) return false;
    }

    if ((m.flags & VMD_FUNC_NO_RESCAN) && sh.nr_segs && m.nr_seg_cnt > 0) {
        if (parent_sp + 1 >= PP_ITER_MAX_STK) return false;
        PpIterFrame& nf = stk[parent_sp + 1];
        nf.kind = ITF_NRSEG; nf.pop_act = pop_act; nf.depth = depth; nf.sub_flags = 0;
        nf.cur_line = cur_line; nf.scr_mark = 0; nf.i = 0; nf.in_len = m.nr_seg_cnt;
        nf.in = sh.text + m.body_off; nf.out = dst_out; nf.hs = eff_hs; nf.hs_len = (int16_t)eff_hs_len;
        nf.u.nrseg.nr_seg_off = m.nr_seg_off;
        nf.u.nrseg.def_id     = def_id;
        nf.u.nrseg.arg_buf    = arg_buf;
        nf.u.nrseg.s_aoff0    = s_aoff0;
        nf.u.nrseg.s_alen0    = s_alen0;
        nf.u.nrseg.arg_off    = use_inline_1p ? &nf.u.nrseg.s_aoff0 : arg_off;
        nf.u.nrseg.arg_len    = use_inline_1p ? &nf.u.nrseg.s_alen0 : arg_len;
        nf.u.nrseg.nargs      = (int16_t)nargs;
        for (int k = 0; k < 6; k++) nf.u.nrseg.p_st[k] = 0;
        return true;
    }

    if (m.num_params < 0 && !(m.flags & VMD_HAS_HASH)) {
        if (parent_sp + 1 >= PP_ITER_MAX_STK) return false;
        uint32_t smark = scr.mark();
        uint32_t hcap = 0;
        int32_t* new_hs = (int32_t*)scr.alloc(PP_MAX_HIDESET * sizeof(int32_t), hcap);
        const int32_t* rescan_hs = eff_hs;
        int rescan_hs_len = eff_hs_len;
        if (hcap >= PP_MAX_HIDESET * sizeof(int32_t)) {
            for (int k = 0; k < eff_hs_len && k < PP_MAX_HIDESET; k++) new_hs[k] = eff_hs[k];
            if (rescan_hs_len < (int)PP_MAX_HIDESET) new_hs[rescan_hs_len++] = mid;
            rescan_hs = new_hs;
        }
        PpIterFrame& sf = stk[parent_sp + 1];
        sf.kind      = ITF_SCAN;
        sf.pop_act   = pop_act;
        sf.depth     = depth + 1u;
        sf.sub_flags = 4u;
        sf.cur_line  = cur_line;
        sf.scr_mark  = smark;
        sf.i         = 0u;
        sf.in_len    = m.body_len;
        sf.in        = sh.text + m.body_off;
        sf.out       = dst_out;
        sf.hs        = rescan_hs;
        sf.hs_len    = (int16_t)rescan_hs_len;
        sf.u.scan.skips     = nullptr;
        sf.u.scan.num_skips = 0;
        sf.u.scan.sk_idx    = 0;
        sf.u.scan.next_sk_s = UINT32_MAX;
        sf.u.scan.last_fmid = -1;
        sf.u.scan.last_fout_l = 0;
        return true;
    }

    if (parent_sp + 1 >= PP_ITER_MAX_STK) return false;
    uint32_t smark = scr.mark();
    uint32_t arg_bytes = 0;
    if (use_inline_1p) arg_bytes = s_alen0;
    else { for (int k = 0; k < nargs; k++) arg_bytes += arg_len[k]; }
    uint32_t avail = (scr.pos < scr.cap) ? (scr.cap - scr.pos) : 0u;
    uint32_t want  = m.body_len * 2u + arg_bytes * 4u + 65536u;
    if (want > 196608u) want = 196608u;
    if (avail > 8192u && want > (avail * 3u) / 4u) want = (avail * 3u) / 4u;
    uint32_t sub_cap = 0;
    char* sub_buf = scr.alloc(want, sub_cap);
    if (sub_cap < 16u) { scr.restore(smark); return false; }

    PpIterFrame& sf = stk[parent_sp + 1];
    sf.kind      = ITF_SUBST;
    sf.pop_act   = pop_act;
    sf.depth     = depth;
    sf.sub_flags = ((m.flags & VMD_HAS_HASH) ? 1u : 0u) | 4u;
    sf.cur_line  = cur_line;
    sf.scr_mark  = smark;
    sf.i         = 0u;
    sf.in_len    = m.body_len;
    sf.in        = sh.text + m.body_off;
    sf.out       = PpOutBuf{sub_buf, sub_cap - 1u, 0u, false};
    sf.hs        = eff_hs;
    sf.hs_len    = (int16_t)eff_hs_len;
    sf.u.subst.mid          = mid;
    sf.u.subst.def_id       = def_id;
    sf.u.subst.arg_buf      = arg_buf;
    sf.u.subst.s_aoff0      = s_aoff0;
    sf.u.subst.s_alen0      = s_alen0;
    sf.u.subst.arg_off      = use_inline_1p ? &sf.u.subst.s_aoff0 : arg_off;
    sf.u.subst.arg_len      = use_inline_1p ? &sf.u.subst.s_alen0 : arg_len;
    sf.u.subst.nargs        = (int16_t)nargs;
    sf.u.subst.n_skips      = 0u;
    sf.u.subst.pre_exp_mask = pre_exp_mask;
    sf.u.subst.p_fchar_mask = pp_build_param_fchar_mask_ni(m, sh);
    sf.u.subst.skips        = nullptr;
    for (int k = 0; k < 6; k++) sf.u.subst.arg_memo_st[k] = 0;
    return true;
}

// Outlined cold helper: attempt 1 hop of C99 trailing `(` chain
__device__ __noinline__ bool pp_iter_try_trail_hop_ni(PpExpCtx& ctx, PpIterFrame* stk, int parent_sp) {
    const PpTuState&   st    = *ctx.st;
    const PpVfsShared& sh    = *ctx.sh;
    const uint32_t*    bloom = ctx.bloom;
    PpScratch&         scr   = *ctx.scr;
    uint32_t           epoch = ctx.epoch;
    uint32_t           hmask = st.hash_cap - 1u;

    PpIterFrame& pf = stk[parent_sp];
    if (pf.u.scan.trail_cnt >= 8u || pf.i >= pf.in_len || pf.out.len <= pf.u.scan.call_out_mark || pf.out.overflow) return false;
    uint32_t pk = pf.i;
    while (pk < pf.in_len && is_space_ch((unsigned char)pf.in[pk])) pk++;
    if (pk >= pf.in_len || pf.in[pk] != '(') return false;
    uint32_t te = pf.out.len;
    while (te > pf.u.scan.call_out_mark && is_space_ch((unsigned char)pf.out.buf[te - 1])) te--;
    uint32_t ts = te;
    while (ts > pf.u.scan.call_out_mark && is_ident_cont_ch((unsigned char)pf.out.buf[ts - 1])) ts--;
    if (ts >= te || !is_ident_start_ch((unsigned char)pf.out.buf[ts])) return false;
    uint32_t tlen = te - ts;
    uint64_t th = fnv1a_hash(pf.out.buf + ts, tlen);
    int32_t tmid = (bloom_test(bloom, PP_BLOOM_MASK, th) &&
                    st.hash_head[(uint32_t)(th & hmask)] != PP_HASH_EMPTY)
                   ? pp_find_macro_epoch(st, sh, pf.out.buf + ts, tlen, th, epoch) : -1;
    if (tmid < 0 || hideset_contains(pf.u.scan.call_eff_hs, pf.u.scan.call_eff_hs_len, tmid)) return false;
    const VfsMacroDef& tm = sh.defs[st.macros[tmid].def_id];
    if (tm.num_params < 0) return false;
    if (ctx.deps) ctx.deps->record(th, st.macros[tmid].def_id);
    pf.out.len = ts;
    uint32_t ck = pk + 1u;
    uint32_t cam = scr.mark();
    uint32_t cac = 0;
    uint32_t need_a = (uint32_t)(tm.num_params + 2);
    if (need_a < 8u) need_a = 8u;
    if (need_a > PP_MAX_PARAMS + 2u) need_a = PP_MAX_PARAMS + 2u;
    uint32_t* caa = (uint32_t*)scr.alloc(need_a * 2u * sizeof(uint32_t), cac);
    int cma = (int)(cac / (2u * sizeof(uint32_t)));
    if (cma > (int)(PP_MAX_PARAMS + 1)) cma = (int)(PP_MAX_PARAMS + 1);
    uint32_t calines = 0;
    int cna = (cma > 0) ? pp_collect_func_args(pf.in, pf.in_len, ck, tm, caa, caa + cma, cma, calines) : 0;
    pf.u.scan.call_arg_mark = cam;
    pf.u.scan.call_arg_lines += calines;
    pf.u.scan.trail_cnt++;
    pf.i = ck;
    if (pp_iter_start_macro_body_ni(ctx, stk, parent_sp, POP_TRAIL_DONE, pf.cur_line, tmid,
                                    pf.in, caa, caa + cma, cna, 0u, 0u, false,
                                    pf.out, pf.u.scan.call_eff_hs, pf.u.scan.call_eff_hs_len,
                                    pf.depth + 1u, 0u)) {
        return true;
    }
    scr.restore(cam);
    return false;
}

// Outlined cold helper: handle `#` and `##` inside ITF_SUBST
__device__ __noinline__ void pp_iter_subst_hash_ni(
    const VfsMacroDef& m, const PpVfsShared& sh,
    const char* body, uint32_t blen, uint32_t& i,
    PpIterFrame& f, bool& prev_was_paste)
{
    if (i + 1 < blen && body[i + 1] == '#') {
        i += 2;
        while (i < blen && (body[i] == ' ' || body[i] == '\t')) i++;
        while (f.out.len > 0 && f.out.len <= f.out.cap &&
               (f.out.buf[f.out.len - 1] == ' ' || f.out.buf[f.out.len - 1] == '\t')) f.out.len--;
        if (m.is_variadic && f.out.len > 0 && f.out.len <= f.out.cap && f.out.buf[f.out.len - 1] == ',' &&
            i < blen && is_ident_start_ch((unsigned char)body[i])) {
            uint32_t j = i;
            while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
            int pidx = pp_find_param_idx(m, sh, body + i, j - i, fnv1a_hash(body + i, j - i));
            if (pidx == m.num_params) {
                bool va_empty = (pidx >= f.u.subst.nargs);
                if (!va_empty) {
                    uint32_t k = 0;
                    while (k < f.u.subst.arg_len[pidx] && is_space_ch((unsigned char)f.u.subst.arg_buf[f.u.subst.arg_off[pidx] + k])) k++;
                    if (k == f.u.subst.arg_len[pidx]) va_empty = true;
                }
                if (va_empty) { f.out.len--; i = j; prev_was_paste = false; return; }
            }
        }
        prev_was_paste = true;
        return;
    }
    prev_was_paste = false;
    if (m.num_params >= 0) {
        i++;
        while (i < blen && (body[i] == ' ' || body[i] == '\t')) i++;
        if (i < blen && is_ident_start_ch((unsigned char)body[i])) {
            uint32_t j = i;
            while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
            int pidx = pp_find_param_idx(m, sh, body + i, j - i, fnv1a_hash(body + i, j - i));
            if (pidx >= 0) {
                bool v = (pidx < f.u.subst.nargs);
                pp_emit_arg_stringified(f.u.subst.arg_buf, v ? f.u.subst.arg_off[pidx] : 0u, v ? f.u.subst.arg_len[pidx] : 0u, v, f.out);
                i = j; return;
            }
        }
        f.out.putc('#');
        return;
    }
    f.out.putc('#');
    i++;
}

// Inline fast copy: ALWAYS 4-byte aligned destination stores + __funnelshift_r for ALL relative alignments (0,1,2,3)!
// Uses __restrict__ + __ldg so ptxas pipelines multiple LDGs in flight -> 3x-5x faster on ITF_NRSEG / PpSpanSkip / PpCallCache!
__device__ __forceinline__ void pp_out_puts_fast(PpOutBuf& out, const char* __restrict__ s, uint32_t len) {
    char* __restrict__ ob = out.buf;
    uint32_t oc = out.cap;
    uint32_t ol = out.len;
    if (ol + len <= oc) {
        char* __restrict__ dp = ob + ol;
        if (len >= 8u) {
            uint32_t k = 0;
            while (((uintptr_t)(dp + k) & 3u) != 0u) { dp[k] = __ldg(s + k); k++; }
            uint32_t rem = len - k;
            uint32_t n4  = rem >> 2;
            uint32_t* __restrict__ d4 = (uint32_t*)(dp + k);
            const char* __restrict__ sp = s + k;
            uint32_t smis = (uint32_t)((uintptr_t)sp & 3u);
            if (smis == 0u) {
                const uint32_t* __restrict__ s4 = (const uint32_t*)sp;
                uint32_t j = 0;
                for (; j + 1u < n4; j += 2u) {
                    uint32_t w0 = __ldg(s4 + j);
                    uint32_t w1 = __ldg(s4 + j + 1u);
                    d4[j]      = w0;
                    d4[j + 1u] = w1;
                }
                if (j < n4) d4[j] = __ldg(s4 + j);
            } else {
                const uint32_t* __restrict__ s4 = (const uint32_t*)((uintptr_t)sp & ~uintptr_t(3u));
                uint32_t sh_bits = smis << 3;
                uint32_t prev = __ldg(s4);
                for (uint32_t j = 0; j < n4; j++) {
                    uint32_t cur = __ldg(s4 + j + 1u);
                    d4[j] = __funnelshift_r(prev, cur, sh_bits);
                    prev = cur;
                }
            }
            for (uint32_t j = k + (n4 << 2); j < len; j++) dp[j] = __ldg(s + j);
        } else {
            for (uint32_t k = 0; k < len; k++) dp[k] = __ldg(s + k);
        }
        out.len = ol + len;
    } else {
        uint32_t avail = (ol < oc) ? (oc - ol) : 0u;
        for (uint32_t k = 0; k < avail; k++) ob[ol + k] = __ldg(s + k);
        out.len = ol + len;
        out.overflow = true;
    }
}

// Inline 1-token fast-path for pp_slice_needs_expand: handles ~80% of macro args (single non-macro ident or number) with ZERO ABI call!
__device__ __forceinline__ bool pp_slice_needs_expand_fast(
    const char* s, uint32_t len, const PpTuState& st, const uint32_t* bloom,
    const uint32_t* gbloom, PpDepLog* deps, uint32_t hmask)
{
    if (len == 0u) return false;
    if (!deps && len <= 32u) {
        unsigned char c0 = (unsigned char)s[0];
        if (is_digit_ch(c0)) {
            uint32_t q = 1u;
            while (q < len && (is_ident_cont_ch((unsigned char)s[q]) || s[q] == '.')) q++;
            if (q == len) return false;
        } else if (is_ident_start_ch(c0) && !(c0 == '_' && len >= 8u && s[1] == '_')) {
            uint64_t h = 14695981039346656037ULL;
            h ^= c0; h *= 1099511628211ULL;
            uint32_t q = 1u;
            while (q < len) {
                unsigned char ch = (unsigned char)s[q];
                if (!is_ident_cont_ch(ch)) break;
                h ^= ch; h *= 1099511628211ULL;
                q++;
            }
            if (q == len) {
                if ((gbloom && !bloom_test_ldg(gbloom, PP_GBLOOM_MASK, h)) ||
                    !bloom_test(bloom, PP_BLOOM_MASK, h) ||
                    st.hash_head[(uint32_t)(h & hmask)] == PP_HASH_EMPTY) {
                    return false;
                }
                return true;
            }
        }
    }
    return pp_slice_needs_expand_ni(s, len, bloom, gbloom, deps);
}

// Outlined cold helper: dispatch function-like macro call from ITF_SCAN!
// Split from object-like dispatch so neither path pays the other's register/spill footprint!
__device__ __noinline__ bool pp_iter_dispatch_func_ni(
    PpExpCtx& ctx, PpIterFrame* stk, int& sp, PpOutBuf& out,
    uint32_t& cur_line, uint32_t& i, uint32_t j, uint32_t next_sk_s,
    int32_t mid, const int32_t* eff_hs, int eff_hs_len, uint32_t alias_hs_mark, bool& pushed)
{
    const PpTuState&   st    = *ctx.st;
    const PpVfsShared& sh    = *ctx.sh;
    const uint32_t*    bloom = ctx.bloom;
    PpScratch&         scr   = *ctx.scr;
    PpIterFrame&       f     = stk[sp];
    const char*        in    = f.in;
    uint32_t           in_len = f.in_len;

    uint32_t k = j;
    while (k < in_len) {
        if (is_space_ch((unsigned char)in[k])) { k++; continue; }
        if (in[k] == '\\' && k + 1 < in_len && in[k + 1] == '\n') { k += 2; continue; }
        if (in[k] == '/' && k + 1 < in_len && in[k + 1] == '*') {
            k += 2;
            while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) k++;
            if (k + 1 < in_len) k += 2;
            continue;
        }
        if (in[k] == '/' && k + 1 < in_len && in[k + 1] == '/') {
            k += 2; while (k < in_len && in[k] != '\n') k++; continue;
        }
        break;
    }
    if (k >= in_len || in[k] != '(') {
        scr.restore(alias_hs_mark);
        return false;
    }

    uint32_t m_def_id = st.macros[mid].def_id;
    const VfsMacroDef& m = sh.defs[m_def_id];

    const VfsMacroDef* const_m = nullptr;
    int8_t paren_wrap_mode = -1;
    if (m.flags & VMD_FUNC_CONST) {
        const_m = &m;
    } else if ((m.extra_flags & VMDX_PAREN_ARG) && m.num_params == 1 && !m.is_variadic && m.paste_sfx_off == 0u) {
        paren_wrap_mode = (int8_t)m.paste_sfx_len;
    } else if (m.flags & VMD_CALL_WRAPPER) {
        pp_resolve_call_wrapper_ni(ctx, mid, m, eff_hs, eff_hs_len, const_m, paren_wrap_mode);
    }
    if (const_m) {
        uint32_t alines = pp_skip_func_const_args_ni(in, in_len, k);
        scr.restore(alias_hs_mark);
        out.putc(' ');
        if (const_m->body_len > 0) pp_out_puts_fast(out, sh.text + const_m->body_off, const_m->body_len);
        out.putc(' ');
        for (uint32_t nl = 0; nl < alines; nl++) out.putc('\n');
        cur_line += alines;
        i = k; return true;
    }
    k++;
    uint32_t raw_a_s = k;
    uint32_t arg_mark = scr.mark();
    uint32_t s_aoff0 = 0u, s_alen0 = 0u;
    uint32_t* arg_off = nullptr;
    uint32_t* arg_len = nullptr;
    uint32_t arg_lines = 0;
    int nargs = 0;
    bool fast_1p_done = false;
    if (m.num_params == 1 && !m.is_variadic) {
        uint32_t fk = k;
        int pd = 1;
        bool simple = true;
        while (fk < in_len && pd > 0) {
            char ac = in[fk];
            if (ac == '(') { pd++; fk++; }
            else if (ac == ')') { pd--; fk++; }
            else if (ac == '"' || ac == '\'' || ac == '/' || ac == '\\' || ac == '\n' || (ac == ',' && pd == 1)) {
                simple = false; break;
            } else fk++;
        }
        if (simple && pd == 0) {
            s_aoff0 = k;
            s_alen0 = (fk > k + 1u) ? (fk - 1u - k) : 0u;
            nargs = 1;
            k = fk;
            fast_1p_done = true;
        }
    }
    if (!fast_1p_done) {
        uint32_t acap = 0;
        uint32_t need_a = (uint32_t)(m.num_params + 2);
        if (need_a < 8u) need_a = 8u;
        if (need_a > PP_MAX_PARAMS + 2u) need_a = PP_MAX_PARAMS + 2u;
        uint32_t* arg_arr = (uint32_t*)scr.alloc(need_a * 2u * sizeof(uint32_t), acap);
        int max_args = (int)(acap / (2u * sizeof(uint32_t)));
        if (max_args > (int)(PP_MAX_PARAMS + 1)) max_args = (int)(PP_MAX_PARAMS + 1);
        arg_off = arg_arr;
        arg_len = arg_arr + max_args;
        nargs = pp_collect_func_args(in, in_len, k, m, arg_off, arg_len, max_args, arg_lines);
    }
    uint32_t raw_a_l = (k > raw_a_s) ? (k - 1u - raw_a_s) : 0u;
    uint32_t pk_chk = k;
    while (pk_chk < in_len && is_space_ch((unsigned char)in[pk_chk])) pk_chk++;
    bool no_trail_paren = (pk_chk >= in_len || in[pk_chk] != '(');

    if ((m.extra_flags & VMDX_SIMPLE_PASTE) && nargs >= 1 && no_trail_paren && arg_lines == 0 && !ctx.deps) {
        uint32_t a0o = fast_1p_done ? s_aoff0 : arg_off[0];
        uint32_t a0l = fast_1p_done ? s_alen0 : arg_len[0];
        const char* a = in + a0o;
        uint32_t al = a0l;
        while (al > 0 && is_space_ch((unsigned char)__ldg(a))) { a++; al--; }
        while (al > 0 && is_space_ch((unsigned char)__ldg(a + al - 1))) al--;
        if (al > 0) {
            uint32_t pk = m.nr_seg_off;
            uint32_t pre_len  = pk & 0xFFu;
            uint32_t post_off = (pk >> 8) & 0xFFu;
            uint32_t tok_off  = (pk >> 16) & 0xFFu;
            bool is_pfx       = (pk >> 24) != 0u;
            const char* body  = sh.text + m.body_off;
            uint64_t ph = 14695981039346656037ULL;
            uint32_t plen = 0u;
            bool ok_tok = true;
            unsigned char fc = is_pfx ? (unsigned char)__ldg(body + tok_off) : (unsigned char)__ldg(a);
            if (is_pfx) {
                for (uint32_t q = tok_off; q < pre_len; q++) {
                    ph ^= (unsigned char)__ldg(body + q); ph *= 1099511628211ULL; plen++;
                }
                for (uint32_t q = 0; q < al; q++) {
                    unsigned char ac = (unsigned char)__ldg(a + q);
                    if ((uint32_t)(PP_CC[ac] - 1u) >= 2u) { ok_tok = false; break; }
                    ph ^= ac; ph *= 1099511628211ULL; plen++;
                }
            } else {
                for (uint32_t q = 0; q < al; q++) {
                    unsigned char ac = (unsigned char)__ldg(a + q);
                    if ((uint32_t)(PP_CC[ac] - 1u) >= 2u) { ok_tok = false; break; }
                    ph ^= ac; ph *= 1099511628211ULL; plen++;
                }
                for (uint32_t q = post_off; q < tok_off; q++) {
                    ph ^= (unsigned char)__ldg(body + q); ph *= 1099511628211ULL; plen++;
                }
            }
            if (ok_tok && !(fc == '_' && plen >= 8u) &&
                (!ctx.gbloom || !bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, ph))) {
                out.putc(' ');
                if (pre_len) pp_out_puts_fast(out, body, pre_len);
                pp_out_puts_fast(out, a, al);
                if (post_off < m.body_len) pp_out_puts_fast(out, body + post_off, m.body_len - post_off);
                out.putc(' ');
                scr.restore(arg_mark); scr.restore(alias_hs_mark);
                i = k; return true;
            }
        }
    }

    if ((m.flags & VMD_PASTE_SUFFIX) && nargs >= 1 && no_trail_paren && arg_lines == 0) {
        uint32_t a0o = fast_1p_done ? s_aoff0 : arg_off[0];
        uint32_t a0l = fast_1p_done ? s_alen0 : arg_len[0];
        uint32_t out_save = out.len;
        out.putc(' ');
        if (pp_try_paste_suffix_ni(m, sh, in, a0o, a0l, out)) {
            out.putc(' ');
            scr.restore(arg_mark); scr.restore(alias_hs_mark);
            i = k; return true;
        }
        out.len = out_save;
    }

    if (paren_wrap_mode >= 0 && nargs >= 1 && no_trail_paren && arg_lines == 0) {
        uint32_t a0o = fast_1p_done ? s_aoff0 : arg_off[0];
        uint32_t a0l = fast_1p_done ? s_alen0 : arg_len[0];
        const char* a = in + a0o;
        uint32_t al = a0l;
        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
        out.putc(' ');
        if (paren_wrap_mode) out.putc('(');
        if (al == 0 || !pp_slice_needs_expand_fast(a, al, st, bloom, ctx.gbloom, ctx.deps, st.hash_cap - 1u)) {
            if (al > 0) pp_out_puts_fast(out, a, al);
            if (paren_wrap_mode) out.putc(')');
            out.putc(' ');
            scr.restore(arg_mark); scr.restore(alias_hs_mark);
            i = k; return true;
        }
        if (sp + 1 < PP_ITER_MAX_STK) {
            f.u.scan.call_arg_mark   = arg_mark;
            f.u.scan.call_alias_mark = alias_hs_mark;
            f.u.scan.call_flags      = paren_wrap_mode ? CF_PAREN_WRAP : 0u;
            f.i = k; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
            PpIterFrame& cf = stk[sp + 1];
            cf.kind = ITF_SCAN; cf.pop_act = POP_PAREN_DONE; cf.depth = f.depth + 1u; cf.sub_flags = 0;
            cf.cur_line = cur_line; cf.scr_mark = 0; cf.i = 0; cf.in_len = al;
            cf.in = a; cf.out = out; cf.hs = eff_hs; cf.hs_len = (int16_t)eff_hs_len;
            cf.u.scan.skips = nullptr; cf.u.scan.num_skips = 0; cf.u.scan.sk_idx = 0; cf.u.scan.next_sk_s = UINT32_MAX;
            cf.u.scan.last_fmid = -1; cf.u.scan.last_fout_l = 0;
            sp++; pushed = true; return true;
        }
    }

    if ((m.flags & VMD_FUNC_NO_RESCAN) && sh.nr_segs && m.nr_seg_cnt > 0 &&
        no_trail_paren && arg_lines == 0 && sp + 1 < PP_ITER_MAX_STK) {
        out.putc(' ');
        f.u.scan.call_arg_mark   = arg_mark;
        f.u.scan.call_alias_mark = alias_hs_mark;
        f.i = k; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
        PpIterFrame& nf = stk[sp + 1];
        nf.kind = ITF_NRSEG; nf.pop_act = POP_NRSEG_DONE; nf.depth = f.depth; nf.sub_flags = 0;
        nf.cur_line = cur_line; nf.scr_mark = 0; nf.i = 0; nf.in_len = m.nr_seg_cnt;
        nf.in = sh.text + m.body_off; nf.out = out; nf.hs = eff_hs; nf.hs_len = (int16_t)eff_hs_len;
        nf.u.nrseg.nr_seg_off = m.nr_seg_off;
        nf.u.nrseg.def_id     = m_def_id;
        nf.u.nrseg.arg_buf    = in;
        nf.u.nrseg.s_aoff0    = s_aoff0;
        nf.u.nrseg.s_alen0    = s_alen0;
        nf.u.nrseg.arg_off    = fast_1p_done ? &nf.u.nrseg.s_aoff0 : arg_off;
        nf.u.nrseg.arg_len    = fast_1p_done ? &nf.u.nrseg.s_alen0 : arg_len;
        nf.u.nrseg.nargs      = (int16_t)nargs;
        for (int q = 0; q < 6; q++) nf.u.nrseg.p_st[q] = 0;
        sp++; pushed = true; return true;
    }

    if (!out.overflow && no_trail_paren && arg_lines == 0 &&
        mid == f.u.scan.last_fmid && cur_line == f.u.scan.last_fline &&
        raw_a_l == f.u.scan.last_farg_l && f.u.scan.last_fout_l > 0 &&
        dev_streq(in + raw_a_s, raw_a_l, in + f.u.scan.last_farg_s, raw_a_l)) {
        scr.restore(arg_mark); scr.restore(alias_hs_mark);
        out.putc(' '); pp_out_puts_fast(out, out.buf + f.u.scan.last_fout_s, f.u.scan.last_fout_l); out.putc(' ');
        i = k; return true;
    }

    bool tiny_cc = ((m.num_params == 1 && !m.is_variadic && raw_a_l <= 16u) ||
                    (m.num_params <= 4 && !m.is_variadic && raw_a_l <= 32u && m.body_len >= 12u));
    bool use_cc = (!out.overflow && no_trail_paren && arg_lines == 0 &&
                   raw_a_l <= 256u && m.num_params <= 6 && ctx.ccache != nullptr &&
                   !(m.flags & (VMD_FUNC_NO_RESCAN | VMD_PASTE_SUFFIX)) &&
                   (m.body_len >= 48u || tiny_cc));
    uint64_t cc_h1 = 0, cc_h2 = 0;
    uint32_t cc_slot = 0, cc_len = 0;
    const char* cc_ptr = nullptr;
    if (use_cc && pp_ccache_lookup(ctx.ccache, ctx.cc_text, ctx.root_out_buf, m_def_id, in + raw_a_s, raw_a_l, eff_hs, eff_hs_len, cc_h1, cc_h2, cc_slot, cc_ptr, cc_len)) {
        scr.restore(arg_mark); scr.restore(alias_hs_mark);
        out.putc(' '); pp_out_puts_fast(out, cc_ptr, cc_len); out.putc(' ');
        i = k; return true;
    }

    uint32_t c_pre_mask = 0u;
    if (f.u.scan.skips && f.u.scan.sk_idx < f.u.scan.num_skips && !(m.flags & VMD_FUNC_NO_RESCAN)) {
        uint32_t tmp_o = s_aoff0, tmp_l = s_alen0;
        c_pre_mask = pp_check_pre_exp_mask_ni(in, f.u.scan.skips, f.u.scan.sk_idx, f.u.scan.num_skips,
                                              fast_1p_done ? &tmp_o : arg_off,
                                              fast_1p_done ? &tmp_l : arg_len, nargs);
    }

    f.u.scan.call_mid        = mid;
    f.u.scan.call_def_id     = m_def_id;
    f.u.scan.call_out_mark   = out.len;
    out.putc(' ');
    f.u.scan.call_body_s     = out.len;
    f.u.scan.call_arg_mark   = arg_mark;
    f.u.scan.call_alias_mark = alias_hs_mark;
    f.u.scan.call_raw_as     = raw_a_s;
    f.u.scan.call_raw_al     = raw_a_l;
    f.u.scan.call_arg_lines  = (uint16_t)arg_lines;
    f.u.scan.call_eff_hs     = eff_hs;
    f.u.scan.call_eff_hs_len = (int16_t)eff_hs_len;
    f.u.scan.call_prev_mhs   = (int16_t)ctx.min_hs_hit;
    f.u.scan.call_cc_h1      = cc_h1;
    f.u.scan.call_cc_h2      = cc_h2;
    f.u.scan.call_cc_slot    = (uint8_t)cc_slot;
    f.u.scan.call_flags      = (no_trail_paren ? CF_NO_TRAIL : 0u) |
                               (use_cc ? CF_USE_CC : 0u) |
                               (tiny_cc ? CF_TINY_CC : 0u) |
                               (ctx.used_dynamic_builtin ? CF_PREV_DYN : 0u);
    f.u.scan.trail_cnt       = 0u;
    if (use_cc) {
        for (int q = 0; q < 4; q++) { f.u.scan.call_prev_eb[q] = ctx.call_exp_bloom[q]; ctx.call_exp_bloom[q] = 0ULL; }
        pp_exp_bloom_set(ctx.call_exp_bloom, mid);
    }
    ctx.used_dynamic_builtin = false;
    ctx.min_hs_hit = 9999;
    f.i = k; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
    if (m.body_len > 0 &&
        pp_iter_start_macro_body_ni(ctx, stk, sp, POP_FUNC_DONE, cur_line, mid,
                                    in, arg_off, arg_len, nargs, s_aoff0, s_alen0, fast_1p_done,
                                    f.out, eff_hs, eff_hs_len, f.depth, c_pre_mask)) {
        sp++;
        pushed = true;
        return true;
    }
    out = f.out;
    bool call_dyn = ctx.used_dynamic_builtin;
    int  call_mhs = ctx.min_hs_hit;
    ctx.used_dynamic_builtin = ((f.u.scan.call_flags & CF_PREV_DYN) != 0) || call_dyn;
    ctx.min_hs_hit = (f.u.scan.call_prev_mhs < call_mhs) ? f.u.scan.call_prev_mhs : call_mhs;
    if (use_cc) { for (int q = 0; q < 4; q++) ctx.call_exp_bloom[q] |= f.u.scan.call_prev_eb[q]; }
    scr.restore(arg_mark);
    if (!no_trail_paren && out.len > f.u.scan.call_out_mark) {
        f.out = out;
        if (pp_iter_try_trail_hop_ni(ctx, stk, sp)) { sp++; pushed = true; return true; }
        out = f.out;
    }
    scr.restore(alias_hs_mark);
    out.putc(' ');
    for (uint32_t nl = 0; nl < f.u.scan.call_arg_lines; nl++) out.putc('\n');
    cur_line += f.u.scan.call_arg_lines;
    i = f.i; return true;
}

// Outlined lean helper: dispatch non-trivial object-like macro call from ITF_SCAN!
__device__ __noinline__ bool pp_iter_dispatch_obj_ni(
    PpExpCtx& ctx, PpIterFrame* stk, int& sp, PpOutBuf& out,
    uint32_t& cur_line, uint32_t& i, uint32_t j, uint32_t next_sk_s,
    int32_t mid, bool& pushed)
{
    const PpTuState&   st    = *ctx.st;
    const PpVfsShared& sh    = *ctx.sh;
    PpScratch&         scr   = *ctx.scr;
    PpIterFrame&       f     = stk[sp];
    const char*        in    = f.in;
    uint32_t           in_len = f.in_len;

    const VfsMacroDef& m0 = sh.defs[st.macros[mid].def_id];
    const int32_t* eff_hs = f.hs;
    int eff_hs_len = f.hs_len;
    uint32_t alias_hs_mark = scr.mark();
    if (m0.extra_flags & VMDX_SINGLE_IDENT) {
        uint32_t hcap = 0;
        int32_t* hop_hs = (int32_t*)scr.alloc(PP_MAX_HIDESET * sizeof(int32_t), hcap);
        if (hcap >= PP_MAX_HIDESET * sizeof(int32_t)) {
            for (int h_i = 0; h_i < f.hs_len && h_i < PP_MAX_HIDESET; h_i++) hop_hs[h_i] = f.hs[h_i];
            eff_hs = hop_hs;
            pp_follow_obj_alias<false>(ctx, in, in_len, j, mid, hop_hs, eff_hs_len);
        }
    }
    uint32_t m_def_id = st.macros[mid].def_id;
    const VfsMacroDef& m = sh.defs[m_def_id];
    if (m.num_params >= 0) {
        return pp_iter_dispatch_func_ni(ctx, stk, sp, out, cur_line, i, j, next_sk_s, mid, eff_hs, eff_hs_len, alias_hs_mark, pushed);
    }

    if (m.flags & VMD_EMPTY) { scr.restore(alias_hs_mark); out.putc(' '); i = j; return true; }
    if (m.flags & VMD_SIMPLE_LIT) {
        scr.restore(alias_hs_mark);
        out.putc(' '); pp_out_puts_fast(out, sh.text + m.body_off, m.body_len); out.putc(' ');
        i = j; return true;
    }
    uint32_t pk_chk = j;
    while (pk_chk < in_len && is_space_ch((unsigned char)in[pk_chk])) pk_chk++;
    bool no_trail_paren = (pk_chk >= in_len || in[pk_chk] != '(');
    if (!out.overflow && no_trail_paren &&
        mid == f.u.scan.last_fmid && cur_line == f.u.scan.last_fline &&
        f.u.scan.last_farg_l == UINT32_MAX && f.u.scan.last_fout_l > 0) {
        scr.restore(alias_hs_mark);
        out.putc(' '); pp_out_puts_fast(out, out.buf + f.u.scan.last_fout_s, f.u.scan.last_fout_l); out.putc(' ');
        i = j; return true;
    }
    bool use_cc = (!out.overflow && no_trail_paren && ctx.ccache != nullptr && m.body_len >= 12u);
    uint64_t cc_h1 = 0, cc_h2 = 0;
    uint32_t cc_slot = 0, cc_len = 0;
    const char* cc_ptr = nullptr;
    if (use_cc && pp_ccache_lookup(ctx.ccache, ctx.cc_text, ctx.root_out_buf, m_def_id, nullptr, UINT32_MAX, eff_hs, eff_hs_len, cc_h1, cc_h2, cc_slot, cc_ptr, cc_len)) {
        scr.restore(alias_hs_mark);
        out.putc(' '); pp_out_puts_fast(out, cc_ptr, cc_len); out.putc(' ');
        i = j; return true;
    }

    f.u.scan.call_mid        = mid;
    f.u.scan.call_def_id     = m_def_id;
    f.u.scan.call_out_mark   = out.len;
    out.putc(' ');
    f.u.scan.call_body_s     = out.len;
    f.u.scan.call_alias_mark = alias_hs_mark;
    f.u.scan.call_arg_mark   = alias_hs_mark;
    f.u.scan.call_arg_lines  = 0u;
    f.u.scan.call_eff_hs     = eff_hs;
    f.u.scan.call_eff_hs_len = (int16_t)eff_hs_len;
    f.u.scan.call_prev_mhs   = (int16_t)ctx.min_hs_hit;
    f.u.scan.call_cc_h1      = cc_h1;
    f.u.scan.call_cc_h2      = cc_h2;
    f.u.scan.call_cc_slot    = (uint8_t)cc_slot;
    f.u.scan.call_flags      = (no_trail_paren ? CF_NO_TRAIL : 0u) |
                               (use_cc ? CF_USE_CC : 0u) |
                               (ctx.used_dynamic_builtin ? CF_PREV_DYN : 0u);
    f.u.scan.trail_cnt       = 0u;
    if (use_cc) {
        for (int q = 0; q < 4; q++) { f.u.scan.call_prev_eb[q] = ctx.call_exp_bloom[q]; ctx.call_exp_bloom[q] = 0ULL; }
        pp_exp_bloom_set(ctx.call_exp_bloom, mid);
    }
    ctx.used_dynamic_builtin = false;
    ctx.min_hs_hit = 9999;
    f.i = j; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
    if (pp_iter_start_macro_body_ni(ctx, stk, sp, POP_OBJ_DONE, cur_line, mid,
                                    nullptr, nullptr, nullptr, 0, 0u, 0u, false,
                                    f.out, eff_hs, eff_hs_len, f.depth, 0u)) {
        sp++;
        pushed = true;
        return true;
    }
    out = f.out;
    bool call_dyn = ctx.used_dynamic_builtin;
    int  call_mhs = ctx.min_hs_hit;
    ctx.used_dynamic_builtin = ((f.u.scan.call_flags & CF_PREV_DYN) != 0) || call_dyn;
    ctx.min_hs_hit = (f.u.scan.call_prev_mhs < call_mhs) ? f.u.scan.call_prev_mhs : call_mhs;
    if (use_cc) { for (int q = 0; q < 4; q++) ctx.call_exp_bloom[q] |= f.u.scan.call_prev_eb[q]; }
    scr.restore(alias_hs_mark);
    out.putc(' ');
    i = j; return true;
}

// Outlined cold helper: handle POP_OBJ_DONE / POP_FUNC_DONE / POP_TRAIL_DONE
__device__ __noinline__ void pp_iter_pop_call_ni(PpExpCtx& ctx, PpIterFrame* stk, int& sp, uint8_t pact) {
    PpScratch& scr = *ctx.scr;
    PpIterFrame& p = stk[sp];
    if (pact == POP_OBJ_DONE || pact == POP_FUNC_DONE) {
        bool is_func = (pact == POP_FUNC_DONE);
        bool call_dyn = ctx.used_dynamic_builtin;
        int  call_mhs = ctx.min_hs_hit;
        uint8_t cf = p.u.scan.call_flags;
        bool no_trail = (cf & CF_NO_TRAIL) != 0;
        bool use_cc   = (cf & CF_USE_CC) != 0;
        ctx.used_dynamic_builtin = ((cf & CF_PREV_DYN) != 0) || call_dyn;
        ctx.min_hs_hit = (p.u.scan.call_prev_mhs < call_mhs) ? p.u.scan.call_prev_mhs : call_mhs;
        if (!call_dyn && !p.out.overflow && p.out.len <= p.out.cap && no_trail && p.u.scan.call_arg_lines == 0) {
            uint32_t out_l = p.out.len - p.u.scan.call_body_s;
            uint32_t min_l = is_func ? 8u : 32u;
            if (out_l >= min_l) {
                p.u.scan.last_fmid   = p.u.scan.call_mid;
                p.u.scan.last_farg_s = is_func ? p.u.scan.call_raw_as : 0u;
                p.u.scan.last_farg_l = is_func ? p.u.scan.call_raw_al : UINT32_MAX;
                p.u.scan.last_fout_s = p.u.scan.call_body_s;
                p.u.scan.last_fout_l = out_l;
                p.u.scan.last_fline  = p.cur_line;
            }
            uint32_t cc_min = is_func ? ((cf & CF_TINY_CC) ? 5u : 32u) : 16u;
            if (use_cc && call_mhs >= p.u.scan.call_eff_hs_len && out_l >= cc_min) {
                pp_ccache_store(ctx.ccache, ctx.cc_text, ctx.root_out_buf,
                                p.u.scan.call_cc_slot, p.u.scan.call_cc_h1, p.u.scan.call_cc_h2,
                                ctx.call_exp_bloom, p.u.scan.call_def_id,
                                is_func ? p.u.scan.call_raw_al : UINT32_MAX,
                                p.out.buf, p.u.scan.call_body_s, out_l);
            }
        }
        if (use_cc) {
            for (int q = 0; q < 4; q++) ctx.call_exp_bloom[q] |= p.u.scan.call_prev_eb[q];
        }
        if (is_func) scr.restore(p.u.scan.call_arg_mark);
        if (!no_trail && p.out.len > p.u.scan.call_out_mark) {
            if (pp_iter_try_trail_hop_ni(ctx, stk, sp)) { sp++; return; }
        }
        scr.restore(p.u.scan.call_alias_mark);
        p.out.putc(' ');
        if (p.u.scan.call_arg_lines > 0) {
            for (uint32_t nl = 0; nl < p.u.scan.call_arg_lines; nl++) p.out.putc('\n');
            p.cur_line += p.u.scan.call_arg_lines;
        }
    } else if (pact == POP_TRAIL_DONE) {
        scr.restore(p.u.scan.call_arg_mark);
        if (pp_iter_try_trail_hop_ni(ctx, stk, sp)) { sp++; return; }
        scr.restore(p.u.scan.call_alias_mark);
        p.out.putc(' ');
        if (p.u.scan.call_arg_lines > 0) {
            for (uint32_t nl = 0; nl < p.u.scan.call_arg_lines; nl++) p.out.putc('\n');
            p.cur_line += p.u.scan.call_arg_lines;
        }
    }
}

// 100% Non-Recursive Explicit-Stack Iterative Macro Expander (L1-resident stack, ~0 hot spills!)
__device__ __forceinline__ void pp_expand_iter(
    PpExpCtx& ctx, uint32_t line_no,
    const char* root_in, uint32_t root_in_len,
    PpOutBuf& root_out, PpIterFrame* stk)
{
    const PpTuState&   st    = *ctx.st;
    const PpVfsShared& sh    = *ctx.sh;
    const uint32_t*    bloom = ctx.bloom;
    PpScratch&         scr   = *ctx.scr;
    uint32_t           epoch = ctx.epoch;
    uint32_t           hmask = st.hash_cap - 1u;

    int sp = 0;
    {
        PpIterFrame& f0 = stk[0];
        f0.kind = ITF_SCAN; f0.pop_act = POP_ROOT; f0.depth = 0; f0.sub_flags = 0;
        f0.cur_line = line_no; f0.scr_mark = 0; f0.i = 0; f0.in_len = root_in_len;
        f0.in = root_in; f0.out = root_out; f0.hs = nullptr; f0.hs_len = 0;
        f0.u.scan.skips = nullptr; f0.u.scan.num_skips = 0; f0.u.scan.sk_idx = 0; f0.u.scan.next_sk_s = UINT32_MAX;
        f0.u.scan.last_fmid = -1; f0.u.scan.last_fout_l = 0;
    }

    while (sp >= 0) {
        PpIterFrame& f = stk[sp];

        if (f.kind == ITF_SCAN) {
            PpOutBuf out = f.out;
            uint32_t cur_line = f.cur_line;
            if (f.depth > 20u) {
                pp_out_puts_fast(out, f.in + f.i, f.in_len - f.i);
                f.i = f.in_len;
            }
            const char* __restrict__ in = f.in;
            uint32_t in_len = f.in_len;
            uint32_t i = f.i;
            uint32_t next_sk_s = f.u.scan.next_sk_s;
            bool pushed = false;

            while (i < in_len) {
                if (i >= next_sk_s) {
                    if (i == next_sk_s) {
                        uint32_t se = f.u.scan.skips[f.u.scan.sk_idx].e;
                        if (se > in_len) se = in_len;
                        pp_out_puts_fast(out, in + i, se - i);
                        i = se;
                        f.u.scan.sk_idx++;
                        next_sk_s = (f.u.scan.sk_idx < f.u.scan.num_skips) ? f.u.scan.skips[f.u.scan.sk_idx].s : UINT32_MAX;
                        continue;
                    }
                    while (f.u.scan.sk_idx < f.u.scan.num_skips && f.u.scan.skips[f.u.scan.sk_idx].s < i) f.u.scan.sk_idx++;
                    next_sk_s = (f.u.scan.sk_idx < f.u.scan.num_skips) ? f.u.scan.skips[f.u.scan.sk_idx].s : UINT32_MAX;
                }

                unsigned char c = (unsigned char)__ldg(in + i);
                uint8_t cc = PP_CC[c];
                if (cc == 0) {
                    uint32_t lim0 = (next_sk_s < in_len) ? next_sk_s : in_len;
                    char* __restrict__ ob = out.buf;
                    uint32_t oc = out.cap;
                    uint32_t ol = out.len;
                    if (ol + (lim0 - i) <= oc) {
                        ob[ol++] = (char)c;
                        i++;
                        while (i + 1u < lim0) {
                            unsigned char ch0 = (unsigned char)__ldg(in + i);
                            unsigned char ch1 = (unsigned char)__ldg(in + i + 1u);
                            if (PP_CC[ch0] != 0) break;
                            ob[ol++] = (char)ch0; i++;
                            if (PP_CC[ch1] != 0) break;
                            ob[ol++] = (char)ch1; i++;
                        }
                        if (i < lim0) {
                            unsigned char ch = (unsigned char)__ldg(in + i);
                            if (PP_CC[ch] == 0) { ob[ol++] = (char)ch; i++; }
                        }
                    } else {
                        if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                        ol++; i++;
                        while (i < lim0) {
                            unsigned char ch = (unsigned char)__ldg(in + i);
                            if (PP_CC[ch] != 0) break;
                            if (ol < oc) ob[ol] = (char)ch; else out.overflow = true;
                            ol++; i++;
                        }
                    }
                    out.len = ol;
                    continue;
                }
                if (cc == 1) {
                    uint64_t ih = 14695981039346656037ULL;
                    ih ^= c; ih *= 1099511628211ULL;
                    char* __restrict__ ob = out.buf;
                    uint32_t oc = out.cap;
                    uint32_t ol = out.len;
                    uint32_t j = i + 1;
                    if (ol + 64u <= oc) {
                        ob[ol++] = (char)c;
                        while (j < in_len) {
                            unsigned char ch = (unsigned char)__ldg(in + j);
                            if ((uint32_t)(PP_CC[ch] - 1u) >= 2u) break;
                            ih ^= ch; ih *= 1099511628211ULL;
                            if (ol < oc) ob[ol] = (char)ch;
                            ol++; j++;
                        }
                    } else {
                        if (ol < oc) ob[ol] = (char)c;
                        ol++;
                        while (j < in_len) {
                            unsigned char ch = (unsigned char)__ldg(in + j);
                            if ((uint32_t)(PP_CC[ch] - 1u) >= 2u) break;
                            ih ^= ch; ih *= 1099511628211ULL;
                            if (ol < oc) ob[ol] = (char)ch;
                            ol++; j++;
                        }
                    }
                    uint32_t ilen = j - i;
                    const char* id = in + i;

                    if (c == '_' && ilen >= 8 && id[1] == '_') {
                        if (pp_emit_special_builtin_ni(ctx, cur_line, id, ilen, i, out)) {
                            i = j; continue;
                        }
                    }

                    bool in_gb = (!ctx.gbloom || bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, ih));
                    int32_t mid = -1;
                    if (in_gb && bloom_test_ldg(bloom, PP_BLOOM_MASK, ih)) {
                        // Inline 1-hop head check (eliminates ABI call + register spills on 95%+ of macro hits & Bloom FPs!)
                        uint16_t cur = __ldg(st.hash_head + (uint32_t)(ih & hmask));
                        if (cur != PP_HASH_EMPTY) {
                            uint4 raw = __ldg((const uint4*)(st.macros + cur));
                            uint16_t tag = (uint16_t)(ih >> 32);
                            if ((uint16_t)(raw.w >> 16) == tag && raw.y <= epoch && epoch < raw.z) {
                                const VfsMacroDef& hd = sh.defs[raw.x];
                                if (hd.name_hash == ih && hd.name_len == ilen && pp_streq_fast(sh.text + hd.name_off, id, ilen)) {
                                    mid = (int32_t)cur;
                                } else if ((uint16_t)(raw.w & 0xFFFFu) != PP_HASH_EMPTY) {
                                    mid = pp_find_macro_epoch(st, sh, id, ilen, ih, epoch);
                                }
                            } else if ((uint16_t)(raw.w & 0xFFFFu) != PP_HASH_EMPTY) {
                                mid = pp_find_macro_epoch(st, sh, id, ilen, ih, epoch);
                            }
                        }
                    }
                    if (ctx.deps) {
                        if (mid >= 0) ctx.deps->record(ih, st.macros[mid].def_id);
                        else if (ctx.gbloom && in_gb) ctx.deps->record(ih, UINT32_MAX);
                    }
                    if (mid >= 0) {
                        int hidx = hideset_index(f.hs, f.hs_len, mid);
                        if (hidx >= 0) {
                            if (hidx < ctx.min_hs_hit) ctx.min_hs_hit = hidx;
                        } else {
                            if (ctx.ccache) pp_exp_bloom_set(ctx.call_exp_bloom, mid);
                            const VfsMacroDef& m0 = sh.defs[st.macros[mid].def_id];
                            if (m0.num_params < 0 && (m0.flags & (VMD_EMPTY | VMD_SIMPLE_LIT))) {
                                out.putc(' ');
                                if (m0.flags & VMD_SIMPLE_LIT) {
                                    pp_out_puts_fast(out, sh.text + m0.body_off, m0.body_len);
                                    out.putc(' ');
                                }
                                i = j; continue;
                            }
                            if (m0.num_params < 0) {
                                if (pp_iter_dispatch_obj_ni(ctx, stk, sp, out, cur_line, i, j, next_sk_s, mid, pushed)) {
                                    if (pushed) break;
                                    continue;
                                }
                            } else {
                                if (pp_iter_dispatch_func_ni(ctx, stk, sp, out, cur_line, i, j, next_sk_s, mid, f.hs, f.hs_len, scr.mark(), pushed)) {
                                    if (pushed) break;
                                    continue;
                                }
                            }
                        }
                    }
                    if (ol > oc) out.overflow = true;
                    out.len = ol;
                    i = j; continue;
                }
                if (cc == 2) {
                    char* ob = out.buf;
                    uint32_t oc = out.cap;
                    uint32_t ol = out.len;
                    if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                    ol++;
                    uint32_t j = i + 1;
                    bool hex = (c == '0' && j < in_len && (in[j] == 'x' || in[j] == 'X'));
                    while (j < in_len) {
                        unsigned char nc = (unsigned char)in[j];
                        if (is_ident_cont_ch(nc) || nc == '.') {
                            if (ol < oc) ob[ol] = (char)nc; else out.overflow = true;
                            ol++; j++;
                            if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                                if (j < in_len && (in[j] == '+' || in[j] == '-')) {
                                    if (ol < oc) ob[ol] = in[j]; else out.overflow = true;
                                    ol++; j++;
                                }
                            }
                        } else break;
                    }
                    out.len = ol;
                    i = j; continue;
                }
                if (c == '\n') { cur_line++; out.putc('\n'); i++; continue; }
                if (c == '\0') { i++; continue; }
                if (c == '\\' && i + 1 < in_len && in[i + 1] == '\n') { cur_line++; i += 2; continue; }
                if (c == '/' && i + 1 < in_len && in[i + 1] == '/') {
                    i += 2; while (i < in_len && in[i] != '\n') i++;
                    out.putc(' '); continue;
                }
                if (c == '/' && i + 1 < in_len && in[i + 1] == '*') {
                    pp_skip_block_comment_ni(in, in_len, i, cur_line, out);
                    continue;
                }
                if (c == '"' || c == '\'') {
                    char q = (char)c;
                    out.putc(q); i++;
                    while (i < in_len && in[i] != q) {
                        if (in[i] == '\\' && i + 1 < in_len) {
                            if (in[i + 1] == '\n') { cur_line++; i += 2; continue; }
                            out.putc(in[i++]); out.putc(in[i++]);
                        } else {
                            if (in[i] == '\n') cur_line++;
                            out.putc(in[i++]);
                        }
                    }
                    if (i < in_len) out.putc(in[i++]);
                    continue;
                }
                out.putc((char)c);
                i++;
            }
            if (pushed) continue;
            f.i = i; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
            if (f.sub_flags & 4u) scr.restore(f.scr_mark);

        } else if (f.kind == ITF_NRSEG) {
            PpOutBuf out = f.out;
            const char* __restrict__ body = f.in;
            const VfsNrSeg* segs = sh.nr_segs + f.u.nrseg.nr_seg_off;
            uint32_t nseg = f.in_len;
            uint32_t s = f.i;
            bool pushed = false;
            while (s < nseg) {
                VfsNrSeg sg = segs[s++];
                if (sg.lit_len) pp_out_puts_fast(out, body + sg.lit_off, sg.lit_len);
                int pidx = sg.param_idx;
                if (pidx >= 0 && pidx < f.u.nrseg.nargs) {
                    if (pidx < 6 && f.u.nrseg.p_st[pidx] == 1) {
                        if (f.u.nrseg.p_len[pidx]) pp_out_puts_fast(out, f.u.nrseg.arg_buf + f.u.nrseg.p_off[pidx], f.u.nrseg.p_len[pidx]);
                    } else if (pidx < 6 && f.u.nrseg.p_st[pidx] == 2) {
                        pp_out_puts_fast(out, out.buf + f.u.nrseg.p_off[pidx], f.u.nrseg.p_len[pidx]);
                    } else {
                        uint32_t aoff = f.u.nrseg.arg_off[pidx];
                        uint32_t al   = f.u.nrseg.arg_len[pidx];
                        const char* a = f.u.nrseg.arg_buf + aoff;
                        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; aoff++; al--; }
                        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                        if (al == 0) {
                            if (pidx < 6) { f.u.nrseg.p_off[pidx] = aoff; f.u.nrseg.p_len[pidx] = 0; f.u.nrseg.p_st[pidx] = 1; }
                        } else if (!pp_slice_needs_expand_fast(a, al, st, bloom, ctx.gbloom, ctx.deps, hmask)) {
                            pp_out_puts_fast(out, a, al);
                            if (pidx < 6) { f.u.nrseg.p_off[pidx] = aoff; f.u.nrseg.p_len[pidx] = al; f.u.nrseg.p_st[pidx] = 1; }
                        } else if (sp + 1 < PP_ITER_MAX_STK) {
                            f.i = s; f.out = out;
                            f.u.nrseg.cur_pidx = (uint8_t)pidx;
                            f.u.nrseg.arg_s0   = out.len;
                            PpIterFrame& cf = stk[sp + 1];
                            cf.kind = ITF_SCAN; cf.pop_act = POP_NRSEG_ARG; cf.depth = f.depth + 1u; cf.sub_flags = 0;
                            cf.cur_line = f.cur_line; cf.scr_mark = 0; cf.i = 0; cf.in_len = al;
                            cf.in = a; cf.out = out; cf.hs = f.hs; cf.hs_len = f.hs_len;
                            cf.u.scan.skips = nullptr; cf.u.scan.num_skips = 0; cf.u.scan.sk_idx = 0; cf.u.scan.next_sk_s = UINT32_MAX;
                            cf.u.scan.last_fmid = -1; cf.u.scan.last_fout_l = 0;
                            sp++; pushed = true; break;
                        }
                    }
                }
            }
            if (pushed) continue;
            f.i = s; f.out = out;

        } else {
            PpOutBuf out = f.out;
            const VfsMacroDef& m = sh.defs[f.u.subst.def_id];
            const char* __restrict__ body = f.in;
            uint32_t blen = f.in_len;
            uint32_t i = f.i;
            bool has_hash = (f.sub_flags & 1u) != 0u;
            bool prev_was_paste = (f.sub_flags & 2u) != 0u;
            uint64_t p_fchar_mask = f.u.subst.p_fchar_mask;
            bool pushed = false;

            while (i < blen) {
                unsigned char c = (unsigned char)__ldg(body + i);
                if (!has_hash) {
                    if (PP_CC[c] == 0) {
                        char* __restrict__ ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                        if (ol + (blen - i) <= oc) {
                            ob[ol++] = (char)c; i++;
                            while (i + 1u < blen) {
                                unsigned char ch0 = (unsigned char)__ldg(body + i);
                                unsigned char ch1 = (unsigned char)__ldg(body + i + 1u);
                                if (PP_CC[ch0] != 0) break;
                                ob[ol++] = (char)ch0; i++;
                                if (PP_CC[ch1] != 0) break;
                                ob[ol++] = (char)ch1; i++;
                            }
                            if (i < blen) {
                                unsigned char ch = (unsigned char)__ldg(body + i);
                                if (PP_CC[ch] == 0) { ob[ol++] = (char)ch; i++; }
                            }
                        } else {
                            if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                            ol++; i++;
                            while (i < blen) {
                                unsigned char ch = (unsigned char)__ldg(body + i);
                                if (PP_CC[ch] != 0) break;
                                if (ol < oc) ob[ol] = (char)ch; else out.overflow = true;
                                ol++; i++;
                            }
                        }
                        out.len = ol;
                        continue;
                    }
                } else {
                    if (PP_CC_SUB[c] == 0) {
                        prev_was_paste = false;
                        char* __restrict__ ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                        if (ol + (blen - i) <= oc) {
                            ob[ol++] = (char)c; i++;
                            while (i + 1u < blen) {
                                unsigned char ch0 = (unsigned char)__ldg(body + i);
                                unsigned char ch1 = (unsigned char)__ldg(body + i + 1u);
                                if (PP_CC_SUB[ch0] != 0) break;
                                ob[ol++] = (char)ch0; i++;
                                if (PP_CC_SUB[ch1] != 0) break;
                                ob[ol++] = (char)ch1; i++;
                            }
                            if (i < blen) {
                                unsigned char ch = (unsigned char)__ldg(body + i);
                                if (PP_CC_SUB[ch] == 0) { ob[ol++] = (char)ch; i++; }
                            }
                        } else {
                            if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                            ol++; i++;
                            while (i < blen) {
                                unsigned char ch = (unsigned char)__ldg(body + i);
                                if (PP_CC_SUB[ch] != 0) break;
                                if (ol < oc) ob[ol] = (char)ch; else out.overflow = true;
                                ol++; i++;
                            }
                        }
                        out.len = ol;
                        continue;
                    }
                }
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                    uint32_t q = i + 1;
                    while (q < blen && is_space_ch((unsigned char)body[q])) q++;
                    bool np = has_hash && (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
                    if (!prev_was_paste && !np) out.putc(' ');
                    i = q;
                    continue;
                }
                if (c == '"' || c == '\'') {
                    prev_was_paste = false;
                    char q = (char)c;
                    char* ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                    if (ol < oc) ob[ol] = q; else out.overflow = true;
                    ol++; i++;
                    while (i < blen && body[i] != q) {
                        if (body[i] == '\\' && i + 1 < blen) {
                            if (ol < oc) ob[ol] = body[i]; else out.overflow = true;
                            ol++; i++;
                            if (ol < oc) ob[ol] = body[i]; else out.overflow = true;
                            ol++; i++;
                        } else {
                            if (ol < oc) ob[ol] = body[i]; else out.overflow = true;
                            ol++; i++;
                        }
                    }
                    if (i < blen) {
                        if (ol < oc) ob[ol] = body[i]; else out.overflow = true;
                        ol++; i++;
                    }
                    out.len = ol;
                    continue;
                }
                if (c == '#') {
                    f.out = out;
                    pp_iter_subst_hash_ni(m, sh, body, blen, i, f, prev_was_paste);
                    out = f.out;
                    continue;
                }
                if (PP_CC[c] == 1) {
                    int pidx = -1;
                    char* __restrict__ ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                    if (ol < oc) ob[ol] = (char)c;
                    ol++;
                    uint32_t j = i + 1;
                    if (p_fchar_mask & (1ULL << (c & 63u))) {
                        uint64_t ih = 14695981039346656037ULL;
                        ih ^= c; ih *= 1099511628211ULL;
                        while (j < blen) {
                            unsigned char ch = (unsigned char)__ldg(body + j);
                            if ((uint32_t)(PP_CC[ch] - 1u) >= 2u) break;
                            ih ^= ch; ih *= 1099511628211ULL;
                            if (ol < oc) ob[ol] = (char)ch;
                            ol++; j++;
                        }
                        pidx = pp_find_param_idx(m, sh, body + i, j - i, ih);
                    } else {
                        while (j < blen) {
                            unsigned char ch = (unsigned char)__ldg(body + j);
                            if ((uint32_t)(PP_CC[ch] - 1u) >= 2u) break;
                            if (ol < oc) ob[ol] = (char)ch;
                            ol++; j++;
                        }
                    }
                    bool np = false;
                    if (has_hash) {
                        uint32_t q = j;
                        while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                        np = (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
                    }
                    bool paste_adj = prev_was_paste || np;
                    prev_was_paste = false;
                    if (pidx >= 0) {
                        if (pidx < f.u.subst.nargs) {
                            if (paste_adj) {
                                const char* a = f.u.subst.arg_buf + f.u.subst.arg_off[pidx];
                                uint32_t al = f.u.subst.arg_len[pidx];
                                while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                                while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                                pp_out_puts_fast(out, a, al);
                            } else if (pidx < 6 && f.u.subst.arg_memo_st[pidx]) {
                                uint32_t ms = out.len;
                                pp_out_puts_fast(out, out.buf + f.u.subst.arg_memo_off[pidx], f.u.subst.arg_memo_len[pidx]);
                                if (f.u.subst.arg_memo_st[pidx] == 2 && !out.overflow && out.len <= out.cap && f.u.subst.n_skips < 16) {
                                    uint32_t q = j;
                                    while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                                    if (q >= blen || body[q] != '(') {
                                        if (!f.u.subst.skips) {
                                            uint32_t scap = 0;
                                            f.u.subst.skips = (PpSpanSkip*)scr.alloc(16u * sizeof(PpSpanSkip), scap);
                                            if (scap < 16u * sizeof(PpSpanSkip)) f.u.subst.skips = nullptr;
                                        }
                                        if (f.u.subst.skips) f.u.subst.skips[f.u.subst.n_skips++] = {ms, out.len};
                                    }
                                }
                            } else {
                                const char* a = f.u.subst.arg_buf + f.u.subst.arg_off[pidx];
                                uint32_t al = f.u.subst.arg_len[pidx];
                                while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                                while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                                uint32_t s0 = out.len;
                                bool was_pre = (pidx < 32 && (f.u.subst.pre_exp_mask & (1u << pidx)) != 0u);
                                if (al == 0 || was_pre || !pp_slice_needs_expand_fast(a, al, st, bloom, ctx.gbloom, ctx.deps, hmask)) {
                                    if (al > 0) pp_out_puts_fast(out, a, al);
                                    if (pidx < 6 && !out.overflow && out.len <= out.cap) {
                                        uint32_t alen = out.len - s0;
                                        uint8_t mst = 1;
                                        if (alen >= 32u && (was_pre || pp_is_clean_span(out.buf + s0, alen))) {
                                            mst = 2;
                                            uint32_t q = j;
                                            while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                                            if ((q >= blen || body[q] != '(') && f.u.subst.n_skips < 16) {
                                                if (!f.u.subst.skips) {
                                                    uint32_t scap = 0;
                                                    f.u.subst.skips = (PpSpanSkip*)scr.alloc(16u * sizeof(PpSpanSkip), scap);
                                                    if (scap < 16u * sizeof(PpSpanSkip)) f.u.subst.skips = nullptr;
                                                }
                                                if (f.u.subst.skips) f.u.subst.skips[f.u.subst.n_skips++] = {s0, out.len};
                                            }
                                        }
                                        f.u.subst.arg_memo_off[pidx] = s0;
                                        f.u.subst.arg_memo_len[pidx] = alen;
                                        f.u.subst.arg_memo_st[pidx]  = mst;
                                    }
                                } else if (sp + 1 < PP_ITER_MAX_STK) {
                                    f.sub_flags = (f.sub_flags & ~2u);
                                    f.u.subst.cur_pidx = (uint8_t)pidx;
                                    f.u.subst.arg_s0   = s0;
                                    f.u.subst.post_j   = j;
                                    f.i = j; f.out = out;
                                    PpIterFrame& cf = stk[sp + 1];
                                    cf.kind = ITF_SCAN; cf.pop_act = POP_SUBST_ARG; cf.depth = f.depth + 1u; cf.sub_flags = 0;
                                    cf.cur_line = f.cur_line; cf.scr_mark = 0; cf.i = 0; cf.in_len = al;
                                    cf.in = a; cf.out = out; cf.hs = f.hs; cf.hs_len = f.hs_len;
                                    cf.u.scan.skips = nullptr; cf.u.scan.num_skips = 0; cf.u.scan.sk_idx = 0; cf.u.scan.next_sk_s = UINT32_MAX;
                                    cf.u.scan.last_fmid = -1; cf.u.scan.last_fout_l = 0;
                                    sp++; pushed = true; break;
                                }
                            }
                        }
                    } else {
                        if (ol > oc) out.overflow = true;
                        out.len = ol;
                    }
                    i = j; continue;
                }
                if (is_digit_ch(c)) {
                    prev_was_paste = false;
                    char* ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                    if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                    ol++;
                    uint32_t j = i + 1;
                    while (j < blen && (is_ident_cont_ch((unsigned char)body[j]) || body[j] == '.')) {
                        if (ol < oc) ob[ol] = body[j]; else out.overflow = true;
                        ol++; j++;
                    }
                    out.len = ol;
                    i = j; continue;
                }
                prev_was_paste = false;
                out.putc((char)c);
                i++;
            }
            if (pushed) continue;
            f.out = out;

            char* sub_buf = out.buf;
            uint32_t sub_actual = (out.len <= out.cap) ? out.len : out.cap;
            PpSpanSkip* skips = f.u.subst.skips;
            int n_skips = (int)f.u.subst.n_skips;
            int32_t smid = f.u.subst.mid;
            uint32_t smark = f.scr_mark;
            if (!skips) scr.pos = smark + ((sub_actual + 7u) & ~7u);

            if (sub_actual <= 64u && !pp_slice_needs_expand_fast(sub_buf, sub_actual, st, bloom, ctx.gbloom, ctx.deps, hmask)) {
                PpOutBuf& pout = stk[sp - 1].out;
                pp_out_puts_fast(pout, sub_buf, sub_actual);
                f.out = pout;
                scr.restore(smark);
            } else {
                uint32_t hcap = 0;
                int32_t* new_hs = (int32_t*)scr.alloc(PP_MAX_HIDESET * sizeof(int32_t), hcap);
                const int32_t* rescan_hs = f.hs;
                int rescan_hs_len = f.hs_len;
                if (hcap >= PP_MAX_HIDESET * sizeof(int32_t)) {
                    for (int k = 0; k < f.hs_len && k < PP_MAX_HIDESET; k++) new_hs[k] = f.hs[k];
                    if (rescan_hs_len < (int)PP_MAX_HIDESET) new_hs[rescan_hs_len++] = smid;
                    rescan_hs = new_hs;
                }
                f.kind      = ITF_SCAN;
                f.depth     = f.depth + 1u;
                f.sub_flags = 4u;
                f.scr_mark  = smark;
                f.i         = 0u;
                f.in_len    = sub_actual;
                f.in        = sub_buf;
                f.out       = stk[sp - 1].out;
                f.hs        = rescan_hs;
                f.hs_len    = (int16_t)rescan_hs_len;
                f.u.scan.skips     = skips;
                f.u.scan.num_skips = (uint8_t)n_skips;
                f.u.scan.sk_idx    = 0;
                f.u.scan.next_sk_s = (skips && n_skips > 0) ? skips[0].s : UINT32_MAX;
                f.u.scan.last_fmid = -1;
                f.u.scan.last_fout_l = 0;
                continue;
            }
        }

        // ===== POP HANDLER =====
        uint8_t pact = f.pop_act;
        if (pact == POP_ROOT) {
            root_out = f.out;
            break;
        }
        PpOutBuf child_out = f.out;
        sp--;
        PpIterFrame& p = stk[sp];
        p.out = child_out;

        if (pact == POP_SUBST_ARG) {
            int pidx = (int)p.u.subst.cur_pidx;
            if (pidx < 6 && !p.out.overflow && p.out.len <= p.out.cap) {
                uint32_t s0   = p.u.subst.arg_s0;
                uint32_t alen = p.out.len - s0;
                uint8_t  mst  = 1;
                if (alen >= 32u && pp_is_clean_span(p.out.buf + s0, alen)) {
                    mst = 2;
                    uint32_t q = p.u.subst.post_j;
                    while (q < p.in_len && (p.in[q] == ' ' || p.in[q] == '\t')) q++;
                    if ((q >= p.in_len || p.in[q] != '(') && p.u.subst.n_skips < 16) {
                        if (!p.u.subst.skips) {
                            uint32_t scap = 0;
                            p.u.subst.skips = (PpSpanSkip*)scr.alloc(16u * sizeof(PpSpanSkip), scap);
                            if (scap < 16u * sizeof(PpSpanSkip)) p.u.subst.skips = nullptr;
                        }
                        if (p.u.subst.skips) p.u.subst.skips[p.u.subst.n_skips++] = {s0, p.out.len};
                    }
                }
                p.u.subst.arg_memo_off[pidx] = s0;
                p.u.subst.arg_memo_len[pidx] = alen;
                p.u.subst.arg_memo_st[pidx]  = mst;
            }
        } else if (pact == POP_NRSEG_ARG) {
            int pidx = (int)p.u.nrseg.cur_pidx;
            if (pidx < 6 && !p.out.overflow && p.out.len <= p.out.cap) {
                p.u.nrseg.p_off[pidx] = p.u.nrseg.arg_s0;
                p.u.nrseg.p_len[pidx] = p.out.len - p.u.nrseg.arg_s0;
                p.u.nrseg.p_st[pidx]  = 2;
            }
        } else if (pact == POP_PAREN_DONE) {
            if (p.u.scan.call_flags & CF_PAREN_WRAP) p.out.putc(')');
            p.out.putc(' ');
            scr.restore(p.u.scan.call_arg_mark);
            scr.restore(p.u.scan.call_alias_mark);
        } else if (pact == POP_NRSEG_DONE) {
            p.out.putc(' ');
            scr.restore(p.u.scan.call_arg_mark);
            scr.restore(p.u.scan.call_alias_mark);
        } else {
            pp_iter_pop_call_ni(ctx, stk, sp, pact);
        }
    }
}

// ============================================================
// C99 #if / #elif Constant Integer Expression Evaluator
// ============================================================
struct PpIfVal {
    int64_t val;
    bool    is_u;
};

struct PpIfParser {
    const char*        s;
    uint32_t           n;
    uint32_t           p;
    const PpTuState*   st;   // non-null => direct zero-alloc macro-aware eval!
    const PpVfsShared* sh;
    bool               need_expand;

    __device__ void skip_ws() { while (p < n && is_space_ch((unsigned char)s[p])) p++; }

    __device__ bool match(const char* op, uint32_t olen) {
        skip_ws();
        if (p + olen > n) return false;
        for (uint32_t i = 0; i < olen; i++) if (s[p + i] != op[i]) return false;
        if (olen == 1) {
            char c = op[0], nx = (p + 1 < n) ? s[p + 1] : 0;
            if ((c == '<' || c == '>') && (nx == c || nx == '=')) return false;
            if ((c == '&' || c == '|') && nx == c) return false;
            if ((c == '=' || c == '!') && nx == '=') return false;
        }
        p += olen;
        return true;
    }

    __device__ PpIfVal parse_expr(bool active = true) { return parse_ternary(active); }

    __device__ PpIfVal parse_primary(bool active) {
        skip_ws();
        if (p >= n || need_expand) return {0, false};
        if (s[p] == '(') {
            p++; PpIfVal v = parse_expr(active); skip_ws();
            if (p < n && s[p] == ')') p++;
            return v;
        }
        if (s[p] == '\'') {
            p++; int64_t cv = 0;
            while (p < n && s[p] != '\'') {
                int ch = (s[p] == '\\') ? (p++, decode_escape_char(s, p, n)) : (unsigned char)s[p++];
                cv = (cv << 8) | (ch & 0xFF);
            }
            if (p < n && s[p] == '\'') p++;
            return {cv, false};
        }
        if (is_digit_ch((unsigned char)s[p])) {
            uint64_t v = 0; bool is_u = false;
            if (s[p] == '0' && p + 1 < n && (s[p+1] == 'x' || s[p+1] == 'X')) {
                p += 2;
                while (p < n && is_xdigit_ch((unsigned char)s[p])) {
                    char c = s[p++];
                    uint64_t d = (c >= '0' && c <= '9') ? (c - '0') : (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
                    v = (v << 4) | d;
                }
            } else if (s[p] == '0' && p + 1 < n && (s[p+1] == 'b' || s[p+1] == 'B')) {
                p += 2;
                while (p < n && (s[p] == '0' || s[p] == '1')) v = (v << 1) | (s[p++] - '0');
            } else if (s[p] == '0') {
                p++;
                while (p < n && s[p] >= '0' && s[p] <= '7') v = (v << 3) | (s[p++] - '0');
            } else {
                while (p < n && is_digit_ch((unsigned char)s[p])) v = v * 10ULL + (s[p++] - '0');
            }
            while (p < n && (s[p] == 'u' || s[p] == 'U' || s[p] == 'l' || s[p] == 'L')) {
                if (s[p] == 'u' || s[p] == 'U') is_u = true;
                p++;
            }
            if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
            return {(int64_t)v, is_u};
        }
        if (is_ident_start_ch((unsigned char)s[p])) {
            uint32_t ns = p;
            uint64_t h = 14695981039346656037ULL;
            while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                h ^= (unsigned char)s[p++]; h *= 1099511628211ULL;
            }
            uint32_t nl = p - ns;
            if (!st) {
                skip_ws();
                if (p < n && s[p] == '(') {
                    int d = 1; p++;
                    while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                }
                return {0, false};
            }
            if (nl == 7 && s[ns] == 'd' && dev_streq_cstr(s + ns, 7, "defined")) {
                skip_ws();
                bool par = false;
                if (p < n && s[p] == '(') { par = true; p++; skip_ws(); }
                uint32_t ms = p;
                uint64_t mh = 14695981039346656037ULL;
                while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                    mh ^= (unsigned char)s[p++]; mh *= 1099511628211ULL;
                }
                uint32_t ml = p - ms;
                if (par) { skip_ws(); if (p < n && s[p] == ')') p++; }
                if (!active) return {0, false};
                bool is_def = false;
                if (ml > 0) {
                    is_def = (bloom_test(st->bloom, PP_BLOOM_MASK, mh) &&
                              pp_find_macro_epoch(*st, *sh, s + ms, ml, mh, st->epoch) >= 0) ||
                             (ml == 8 && (dev_streq_cstr(s + ms, 8, "__LINE__") || dev_streq_cstr(s + ms, 8, "__FILE__")));
                }
                return {is_def ? 1 : 0, false};
            }
            if (!active) {
                // Dead branch of short-circuited `0 && ...` or `1 || ...`: skip balanced call args without expanding!
                skip_ws();
                if (p < n && s[p] == '(') {
                    int d = 1; p++;
                    while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                }
                return {0, false};
            }
            if (s[ns] == '_' && s[ns + 1] == '_' &&
                ((nl == 8 && (dev_streq_cstr(s + ns, 8, "__LINE__") || dev_streq_cstr(s + ns, 8, "__FILE__"))) ||
                 (nl == 11 && dev_streq_cstr(s + ns, 11, "__COUNTER__")))) {
                need_expand = true;
                return {0, false};
            }
            if (bloom_test(st->bloom, PP_BLOOM_MASK, h)) {
                int32_t mid = pp_find_macro_epoch(*st, *sh, s + ns, nl, h, st->epoch);
                if (mid >= 0) {
                    const VfsMacroDef& m = sh->defs[st->macros[mid].def_id];
                    if (m.num_params < 0 && (m.flags & VMD_SIMPLE_INT)) {
                        PpIfParser sub{sh->text + m.body_off, m.body_len, 0, nullptr, nullptr, false};
                        return sub.parse_expr(true);
                    }
                    if (m.num_params >= 0) {
                        skip_ws();
                        if (p < n && s[p] == '(') { need_expand = true; return {0, false}; }
                        return {0, false};
                    }
                    need_expand = true;
                    return {0, false};
                }
            }
            skip_ws();
            if (p < n && s[p] == '(') {
                int d = 1; p++;
                while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
            }
            return {0, false};
        }
        return {0, false};
    }

    __device__ PpIfVal parse_unary(bool active) {
        skip_ws();
        if (p < n) {
            if (s[p] == '+') { p++; return parse_unary(active); }
            if (s[p] == '-') { p++; PpIfVal v = parse_unary(active); return {-v.val, v.is_u}; }
            if (s[p] == '~') { p++; PpIfVal v = parse_unary(active); return {~v.val, v.is_u}; }
            if (s[p] == '!' && (p + 1 >= n || s[p + 1] != '=')) { p++; PpIfVal v = parse_unary(active); return {v.val == 0 ? 1 : 0, false}; }
        }
        return parse_primary(active);
    }
    __device__ PpIfVal parse_mul(bool active) {
        PpIfVal l = parse_unary(active);
        while (true) {
            if (match("*", 1)) { PpIfVal r = parse_unary(active); bool u = l.is_u || r.is_u; l = {u ? (int64_t)((uint64_t)l.val * (uint64_t)r.val) : (l.val * r.val), u}; }
            else if (match("/", 1)) { PpIfVal r = parse_unary(active); bool u = l.is_u || r.is_u; l = {(r.val == 0) ? 0 : (u ? (int64_t)((uint64_t)l.val / (uint64_t)r.val) : (l.val / r.val)), u}; }
            else if (match("%", 1)) { PpIfVal r = parse_unary(active); bool u = l.is_u || r.is_u; l = {(r.val == 0) ? 0 : (u ? (int64_t)((uint64_t)l.val % (uint64_t)r.val) : (l.val % r.val)), u}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_add(bool active) {
        PpIfVal l = parse_mul(active);
        while (true) {
            if (match("+", 1)) { PpIfVal r = parse_mul(active); l = {l.val + r.val, l.is_u || r.is_u}; }
            else if (match("-", 1)) { PpIfVal r = parse_mul(active); l = {l.val - r.val, l.is_u || r.is_u}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_shift(bool active) {
        PpIfVal l = parse_add(active);
        while (true) {
            if (match("<<", 2)) { PpIfVal r = parse_add(active); l = {(int64_t)((uint64_t)l.val << (r.val & 63)), l.is_u}; }
            else if (match(">>", 2)) { PpIfVal r = parse_add(active); l = {l.is_u ? (int64_t)((uint64_t)l.val >> (r.val & 63)) : (l.val >> (r.val & 63)), l.is_u}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_rel(bool active) {
        PpIfVal l = parse_shift(active);
        while (true) {
            if (match("<=", 2)) { PpIfVal r = parse_shift(active); bool u = l.is_u || r.is_u; l = {u ? ((uint64_t)l.val <= (uint64_t)r.val) : (l.val <= r.val), false}; }
            else if (match(">=", 2)) { PpIfVal r = parse_shift(active); bool u = l.is_u || r.is_u; l = {u ? ((uint64_t)l.val >= (uint64_t)r.val) : (l.val >= r.val), false}; }
            else if (match("<", 1)) { PpIfVal r = parse_shift(active); bool u = l.is_u || r.is_u; l = {u ? ((uint64_t)l.val < (uint64_t)r.val) : (l.val < r.val), false}; }
            else if (match(">", 1)) { PpIfVal r = parse_shift(active); bool u = l.is_u || r.is_u; l = {u ? ((uint64_t)l.val > (uint64_t)r.val) : (l.val > r.val), false}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_eq(bool active) {
        PpIfVal l = parse_rel(active);
        while (true) {
            if (match("==", 2)) { PpIfVal r = parse_rel(active); l = {(l.val == r.val) ? 1 : 0, false}; }
            else if (match("!=", 2)) { PpIfVal r = parse_rel(active); l = {(l.val != r.val) ? 1 : 0, false}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_bitand(bool active) { PpIfVal l = parse_eq(active); while (match("&", 1)) { PpIfVal r = parse_eq(active); l = {l.val & r.val, l.is_u || r.is_u}; } return l; }
    __device__ PpIfVal parse_bitxor(bool active) { PpIfVal l = parse_bitand(active); while (match("^", 1)) { PpIfVal r = parse_bitand(active); l = {l.val ^ r.val, l.is_u || r.is_u}; } return l; }
    __device__ PpIfVal parse_bitor(bool active)  { PpIfVal l = parse_bitxor(active); while (match("|", 1)) { PpIfVal r = parse_bitxor(active); l = {l.val | r.val, l.is_u || r.is_u}; } return l; }
    __device__ PpIfVal parse_land(bool active)   { PpIfVal l = parse_bitor(active); while (match("&&", 2)) { PpIfVal r = parse_bitor(active && l.val != 0); l = {(l.val != 0 && r.val != 0) ? 1 : 0, false}; } return l; }
    __device__ PpIfVal parse_lor(bool active)    { PpIfVal l = parse_land(active); while (match("||", 2)) { PpIfVal r = parse_land(active && l.val == 0); l = {(l.val != 0 || r.val != 0) ? 1 : 0, false}; } return l; }
    __device__ PpIfVal parse_ternary(bool active) {
        PpIfVal c = parse_lor(active);
        if (match("?", 1)) { PpIfVal t = parse_expr(active && c.val != 0); match(":", 1); PpIfVal f = parse_ternary(active && c.val == 0); return c.val ? t : f; }
        return c;
    }
};

__device__ __noinline__ bool pp_parse_simple_int_lit(const char* s, uint32_t n, PpIfVal& out) {
    uint32_t p = 0, e = n;
    while (p < e && is_space_ch((unsigned char)s[p])) p++;
    while (e > p && is_space_ch((unsigned char)s[e - 1])) e--;
    while (p < e && s[p] == '(' && s[e - 1] == ')') {
        p++; e--;
        while (p < e && is_space_ch((unsigned char)s[p])) p++;
        while (e > p && is_space_ch((unsigned char)s[e - 1])) e--;
    }
    char uop = 0;
    if (p < e && (s[p] == '+' || s[p] == '-' || s[p] == '~')) {
        uop = s[p++];
        while (p < e && is_space_ch((unsigned char)s[p])) p++;
    }
    if (p >= e || !is_digit_ch((unsigned char)s[p])) return false;
    uint64_t v = 0; bool is_u = false;
    if (s[p] == '0' && p + 1 < e && (s[p+1] == 'x' || s[p+1] == 'X')) {
        p += 2;
        while (p < e && is_xdigit_ch((unsigned char)s[p])) {
            char c = s[p++];
            uint64_t d = (c >= '0' && c <= '9') ? (c - '0') : (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
            v = (v << 4) | d;
        }
    } else if (s[p] == '0' && p + 1 < e && (s[p+1] == 'b' || s[p+1] == 'B')) {
        p += 2;
        while (p < e && (s[p] == '0' || s[p] == '1')) v = (v << 1) | (s[p++] - '0');
    } else if (s[p] == '0') {
        p++;
        while (p < e && s[p] >= '0' && s[p] <= '7') v = (v << 3) | (s[p++] - '0');
    } else {
        while (p < e && is_digit_ch((unsigned char)s[p])) v = v * 10ULL + (s[p++] - '0');
    }
    while (p < e && (s[p] == 'u' || s[p] == 'U' || s[p] == 'l' || s[p] == 'L')) {
        if (s[p] == 'u' || s[p] == 'U') is_u = true;
        p++;
    }
    if (p != e) return false;
    if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
    int64_t iv = (int64_t)v;
    if (uop == '-') iv = -iv;
    else if (uop == '~') iv = ~iv;
    out = {iv, is_u};
    return true;
}

enum PpIfOp : uint8_t {
    IOP_LPAREN = 0,
    IOP_TERN_Q = 1, IOP_TERN_C = 2,
    IOP_LOR    = 3, IOP_LAND   = 4,
    IOP_BOR    = 5, IOP_BXOR   = 6, IOP_BAND = 7,
    IOP_EQ     = 8, IOP_NE     = 9,
    IOP_LT     = 10, IOP_LE    = 11, IOP_GT  = 12, IOP_GE = 13,
    IOP_SHL    = 14, IOP_SHR   = 15,
    IOP_ADD    = 16, IOP_SUB   = 17,
    IOP_MUL    = 18, IOP_DIV   = 19, IOP_MOD = 20,
    IOP_UPLUS  = 21, IOP_UMINUS = 22, IOP_UBNOT = 23, IOP_ULNOT = 24
};

__device__ __forceinline__ uint8_t pp_if_op_prec(uint8_t op) {
    static constexpr uint8_t PREC[25] = {
        0, 1, 1, 2, 3, 4, 5, 6, 7, 7, 8, 8, 8, 8, 9, 9, 10, 10, 11, 11, 11, 12, 12, 12, 12
    };
    return (op < 25u) ? PREC[op] : 12u;
}

__device__ __noinline__ int32_t pp_if_lookup_active(
    const PpTuState* st, const PpVfsShared* sh, const char* name, uint32_t len, uint64_t h)
{
    if (!bloom_test(st->bloom, PP_BLOOM_MASK, h)) return -1;
    uint16_t cur = st->hash_head[(uint32_t)(h & (st->hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    uint16_t tag = (uint16_t)(h >> 32);
    uint32_t ep = st->epoch;
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st->macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= ep && ep < mv.undef_epoch) {
            const VfsMacroDef& hd = sh->defs[mv.def_id];
            if (hd.name_hash == h && hd.name_len == len && dev_streq(sh->text + hd.name_off, hd.name_len, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = mv.next;
    }
    return -1;
}

__device__ __noinline__ int64_t pp_if_divmod(int64_t l, int64_t r, bool u, bool is_mod) {
    if (r == 0) return 0;
    if (is_mod) return u ? (int64_t)((uint64_t)l % (uint64_t)r) : (l % r);
    return u ? (int64_t)((uint64_t)l / (uint64_t)r) : (l / r);
}

__device__ __noinline__ bool pp_if_reduce_top(
    int64_t* vals, uint32_t& is_u_mask, uint8_t* ops,
    int& vsp, int& osp, int& dead_depth)
{
    uint8_t raw = ops[--osp];
    if (raw & 0x80u) dead_depth--;
    uint8_t op = raw & 0x7Fu;
    if (op == IOP_TERN_Q) return false;
    if (op == IOP_TERN_C) {
        if (vsp < 3) return false;
        int fi = --vsp, ti = --vsp, ci = vsp - 1;
        int64_t f = vals[fi], t = vals[ti], c = vals[ci];
        bool u = (((is_u_mask >> ti) | (is_u_mask >> fi)) & 1u) != 0u;
        vals[ci] = c ? t : f;
        if (u) is_u_mask |= (1u << ci); else is_u_mask &= ~(1u << ci);
        return true;
    }
    if (op >= IOP_UPLUS) {
        if (vsp < 1) return false;
        int idx = vsp - 1;
        if (op == IOP_UMINUS) vals[idx] = -vals[idx];
        else if (op == IOP_UBNOT) vals[idx] = ~vals[idx];
        else if (op == IOP_ULNOT) { vals[idx] = (vals[idx] == 0) ? 1 : 0; is_u_mask &= ~(1u << idx); }
        return true;
    }
    if (vsp < 2) return false;
    int ri = --vsp, li = vsp - 1;
    int64_t r = vals[ri], l = vals[li];
    bool lu = ((is_u_mask >> li) & 1u) != 0u;
    bool ru = ((is_u_mask >> ri) & 1u) != 0u;
    bool u = lu || ru;
    int64_t rv = 0;
    bool res_u = false;
    switch (op) {
        case IOP_LOR:  rv = (l != 0 || r != 0) ? 1 : 0; break;
        case IOP_LAND: rv = (l != 0 && r != 0) ? 1 : 0; break;
        case IOP_BOR:  rv = l | r; res_u = u; break;
        case IOP_BXOR: rv = l ^ r; res_u = u; break;
        case IOP_BAND: rv = l & r; res_u = u; break;
        case IOP_EQ:   rv = (l == r) ? 1 : 0; break;
        case IOP_NE:   rv = (l != r) ? 1 : 0; break;
        case IOP_LT:   rv = u ? ((uint64_t)l < (uint64_t)r) : (l < r); break;
        case IOP_LE:   rv = u ? ((uint64_t)l <= (uint64_t)r) : (l <= r); break;
        case IOP_GT:   rv = u ? ((uint64_t)l > (uint64_t)r) : (l > r); break;
        case IOP_GE:   rv = u ? ((uint64_t)l >= (uint64_t)r) : (l >= r); break;
        case IOP_SHL:  rv = (int64_t)((uint64_t)l << (r & 63)); res_u = lu; break;
        case IOP_SHR:  rv = lu ? (int64_t)((uint64_t)l >> (r & 63)) : (l >> (r & 63)); res_u = lu; break;
        case IOP_ADD:  rv = l + r; res_u = u; break;
        case IOP_SUB:  rv = l - r; res_u = u; break;
        case IOP_MUL:  rv = u ? (int64_t)((uint64_t)l * (uint64_t)r) : (l * r); res_u = u; break;
        case IOP_DIV:  rv = pp_if_divmod(l, r, u, false); res_u = u; break;
        case IOP_MOD:  rv = pp_if_divmod(l, r, u, true);  res_u = u; break;
        default: return false;
    }
    vals[li] = rv;
    if (res_u) is_u_mask |= (1u << li); else is_u_mask &= ~(1u << li);
    return true;
}

// Cold helper for special function-like #if macros (IS_ENABLED/IS_BUILTIN/IS_MODULE/IS_REACHABLE/__GNUC_PREREQ/__GLIBC_USE/VMD_FUNC_CONST)
// Returns: 1 = produced integer value in out_val, 2 = push macro body (out_push_mid), 0 = fallback
__device__ __noinline__ int pp_if_eval_special_func(
    const PpTuState* st, const PpVfsShared* sh, const VfsMacroDef& m,
    const char* cs, uint32_t arg_s, uint32_t arg_e,
    PpIfVal& out_val, int32_t& out_push_mid)
{
    if (m.flags & VMD_FUNC_CONST) {
        if (m.body_len > 0 && pp_parse_simple_int_lit(sh->text + m.body_off, m.body_len, out_val)) {
            return 1;
        }
        return 0;
    }
    uint8_t ifk = m.if_kind;
    if (ifk >= IFK_IS_ENABLED && ifk <= IFK_IS_REACHABLE) {
        uint32_t as = arg_s, ae = arg_e;
        while (as < ae && is_space_ch((unsigned char)cs[as])) as++;
        while (ae > as && is_space_ch((unsigned char)cs[ae - 1])) ae--;
        uint32_t al = ae - as;
        if (al == 0 || al > 112u || !is_ident_start_ch((unsigned char)cs[as])) return 0;
        for (uint32_t q = as + 1; q < ae; q++) if (!is_ident_cont_ch((unsigned char)cs[q])) return 0;
        auto kcfg_def1 = [&](const char* nm, uint32_t nlen, int& ov) -> bool {
            int32_t kmid = pp_if_lookup_active(st, sh, nm, nlen, fnv1a_hash(nm, nlen));
            if (kmid < 0) { ov = 0; return true; }
            const VfsMacroDef& dm = sh->defs[st->macros[kmid].def_id];
            if (dm.num_params >= 0 || (dm.flags & VMD_EMPTY)) { ov = 0; return true; }
            if (dm.flags & VMD_SIMPLE_LIT) {
                const char* db = sh->text + dm.body_off;
                uint32_t bs = 0, be = dm.body_len;
                while (bs < be && is_space_ch((unsigned char)db[bs])) bs++;
                while (be > bs && is_space_ch((unsigned char)db[be - 1])) be--;
                ov = (be - bs == 1u && db[bs] == '1') ? 1 : 0;
                return true;
            }
            return false;
        };
        int res = 0;
        if (ifk == IFK_IS_BUILTIN) {
            if (!kcfg_def1(cs + as, al, res)) return 0;
        } else {
            int bval = 0, mval = 0;
            if (ifk != IFK_IS_MODULE && !kcfg_def1(cs + as, al, bval)) return 0;
            if (bval) {
                res = 1;
            } else {
                char mbuf[128];
                for (uint32_t q = 0; q < al; q++) mbuf[q] = cs[as + q];
                const char sfx[7] = {'_','M','O','D','U','L','E'};
                for (int q = 0; q < 7; q++) mbuf[al + q] = sfx[q];
                if (!kcfg_def1(mbuf, al + 7u, mval)) return 0;
                if (ifk == IFK_IS_REACHABLE && mval) {
                    int modv = 0;
                    if (!kcfg_def1("MODULE", 6u, modv)) return 0;
                    res = modv ? 1 : 0;
                } else {
                    res = mval;
                }
            }
        }
        out_val = {res, false};
        return 1;
    }
    if (ifk == IFK_GNUC_PREREQ) {
        uint32_t comma = arg_e;
        for (uint32_t q = arg_s; q < arg_e; q++) if (cs[q] == ',') { comma = q; break; }
        if (comma >= arg_e) return 0;
        PpIfVal majv, minv;
        if (!pp_parse_simple_int_lit(cs + arg_s, comma - arg_s, majv) ||
            !pp_parse_simple_int_lit(cs + comma + 1u, arg_e - (comma + 1u), minv)) return 0;
        auto get_int_macro = [&](const char* nm, uint32_t nlen, int64_t& ov) -> bool {
            int32_t kmid = pp_if_lookup_active(st, sh, nm, nlen, fnv1a_hash(nm, nlen));
            if (kmid < 0) { ov = 0; return true; }
            const VfsMacroDef& dm = sh->defs[st->macros[kmid].def_id];
            PpIfVal tv;
            if (dm.num_params < 0 && (dm.flags & VMD_SIMPLE_INT) &&
                pp_parse_simple_int_lit(sh->text + dm.body_off, dm.body_len, tv)) {
                ov = tv.val; return true;
            }
            return false;
        };
        int64_t gnuc = 0, gnuc_min = 0;
        if (!get_int_macro("__GNUC__", 8u, gnuc) || !get_int_macro("__GNUC_MINOR__", 14u, gnuc_min)) return 0;
        out_val = {(((gnuc << 16) + gnuc_min) >= ((majv.val << 16) + minv.val)) ? 1 : 0, false};
        return 1;
    }
    if (ifk == IFK_PREFIX_PASTE) {
        uint32_t as = arg_s, ae = arg_e;
        while (as < ae && is_space_ch((unsigned char)cs[as])) as++;
        while (ae > as && is_space_ch((unsigned char)cs[ae - 1])) ae--;
        uint32_t al = ae - as;
        uint32_t pl = m.paste_sfx_len;
        if (al == 0 || pl + al > 120u || !is_ident_start_ch((unsigned char)cs[as])) return 0;
        for (uint32_t q = as + 1; q < ae; q++) if (!is_ident_cont_ch((unsigned char)cs[q])) return 0;
        char pbuf[128];
        const char* pfx = sh->text + m.body_off + m.paste_sfx_off;
        for (uint32_t q = 0; q < pl; q++) pbuf[q] = pfx[q];
        for (uint32_t q = 0; q < al; q++) pbuf[pl + q] = cs[as + q];
        int32_t pmid = pp_if_lookup_active(st, sh, pbuf, pl + al, fnv1a_hash(pbuf, pl + al));
        if (pmid < 0) { out_val = {0, false}; return 1; }
        const VfsMacroDef& dm = sh->defs[st->macros[pmid].def_id];
        if (dm.num_params < 0 && (dm.flags & VMD_SIMPLE_INT) &&
            pp_parse_simple_int_lit(sh->text + dm.body_off, dm.body_len, out_val)) {
            return 1;
        }
        if (dm.num_params < 0 && !(dm.flags & VMD_HAS_HASH)) {
            out_push_mid = pmid;
            return 2;
        }
        return 0;
    }
    return 0;
}

// Compact, L0 I-cache-resident (<4KB SASS!), register-cursor shunting-yard C99 #if evaluator!
__device__ __noinline__ bool pp_eval_if_iterative(
    const PpTuState* st, const PpVfsShared* sh,
    const char* expr, uint32_t expr_len, int64_t& out_val)
{
    int64_t  vals[24];
    uint32_t is_u_mask = 0u;
    uint8_t  ops[32]; // bit 7 = dead flag, bits 0..6 = PpIfOp
    int vsp = 0, osp = 0, dead_depth = 0;

    struct IfCur { const char* s; uint32_t n; uint32_t p; int32_t mid; };
    IfCur cstk[3];
    int csp = 0;
    const char* s = expr;
    uint32_t    n = expr_len;
    uint32_t    p = 0;
    int32_t     cur_mid = -1;

    auto push_val = [&](int64_t v, bool u) -> bool {
        if (vsp >= 24) return false;
        vals[vsp] = v;
        if (u) is_u_mask |= (1u << vsp); else is_u_mask &= ~(1u << vsp);
        vsp++;
        return true;
    };

    bool expect_val = true;
    while (true) {
        while (true) {
            while (p < n && is_space_ch((unsigned char)s[p])) p++;
            if (p < n || csp == 0) break;
            csp--;
            s = cstk[csp].s; n = cstk[csp].n; p = cstk[csp].p; cur_mid = cstk[csp].mid;
        }
        if (p >= n) break;

        unsigned char c = (unsigned char)s[p];
        if (expect_val) {
            if (c == '(') {
                if (osp >= 32) return false;
                ops[osp++] = IOP_LPAREN;
                p++; continue;
            }
            if (c == '+' || c == '-' || c == '~' || (c == '!' && (p + 1 >= n || s[p + 1] != '='))) {
                if (osp >= 32) return false;
                ops[osp++] = (c == '+') ? IOP_UPLUS : (c == '-') ? IOP_UMINUS : (c == '~') ? IOP_UBNOT : IOP_ULNOT;
                p++; continue;
            }
            if (is_digit_ch(c)) {
                uint64_t v = 0; bool is_u = false;
                if (c == '0' && p + 1 < n && (s[p+1] == 'x' || s[p+1] == 'X')) {
                    p += 2;
                    while (p < n && is_xdigit_ch((unsigned char)s[p])) {
                        char ch = s[p++];
                        uint64_t d = (ch >= '0' && ch <= '9') ? (ch - '0') : (ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10) : (ch - 'A' + 10);
                        v = (v << 4) | d;
                    }
                } else if (c == '0' && p + 1 < n && (s[p+1] == 'b' || s[p+1] == 'B')) {
                    p += 2;
                    while (p < n && (s[p] == '0' || s[p] == '1')) v = (v << 1) | (s[p++] - '0');
                } else if (c == '0') {
                    p++;
                    while (p < n && s[p] >= '0' && s[p] <= '7') v = (v << 3) | (s[p++] - '0');
                } else {
                    while (p < n && is_digit_ch((unsigned char)s[p])) v = v * 10ULL + (s[p++] - '0');
                }
                while (p < n && (s[p] == 'u' || s[p] == 'U' || s[p] == 'l' || s[p] == 'L')) {
                    if (s[p] == 'u' || s[p] == 'U') is_u = true;
                    p++;
                }
                if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
                if (!push_val((int64_t)v, is_u)) return false;
                expect_val = false;
                continue;
            }
            if (c == '\'') {
                p++; int64_t cv = 0;
                while (p < n && s[p] != '\'') {
                    int ch = (s[p] == '\\') ? (p++, decode_escape_char(s, p, n)) : (unsigned char)s[p++];
                    cv = (cv << 8) | (ch & 0xFF);
                }
                if (p < n && s[p] == '\'') p++;
                if (!push_val(cv, false)) return false;
                expect_val = false;
                continue;
            }
            if (is_ident_start_ch(c)) {
                uint32_t ns = p;
                uint64_t h = 14695981039346656037ULL;
                while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                    h ^= (unsigned char)s[p++]; h *= 1099511628211ULL;
                }
                uint32_t nl = p - ns;
                if (st && nl == 7 && c == 'd' && dev_streq_cstr(s + ns, 7, "defined")) {
                    while (p < n && is_space_ch((unsigned char)s[p])) p++;
                    bool par = false;
                    if (p < n && s[p] == '(') { par = true; p++; while (p < n && is_space_ch((unsigned char)s[p])) p++; }
                    uint32_t ms = p;
                    uint64_t mh = 14695981039346656037ULL;
                    while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                        mh ^= (unsigned char)s[p++]; mh *= 1099511628211ULL;
                    }
                    uint32_t ml = p - ms;
                    if (par) { while (p < n && is_space_ch((unsigned char)s[p])) p++; if (p < n && s[p] == ')') p++; }
                    bool is_def = false;
                    if (dead_depth == 0 && ml > 0) {
                        is_def = (pp_if_lookup_active(st, sh, s + ms, ml, mh) >= 0) ||
                                 (ml == 8 && (dev_streq_cstr(s + ms, 8, "__LINE__") || dev_streq_cstr(s + ms, 8, "__FILE__")));
                    }
                    if (!push_val(is_def ? 1 : 0, false)) return false;
                    expect_val = false;
                    continue;
                }
                if (!st || dead_depth > 0) {
                    while (p < n && is_space_ch((unsigned char)s[p])) p++;
                    if (p < n && s[p] == '(') {
                        int d = 1; p++;
                        while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                        if (d > 0) return false;
                    }
                    if (!push_val(0, false)) return false;
                    expect_val = false;
                    continue;
                }
                if (c == '_' && nl >= 8 && s[ns + 1] == '_' &&
                    ((nl == 8 && (dev_streq_cstr(s + ns, 8, "__LINE__") || dev_streq_cstr(s + ns, 8, "__FILE__"))) ||
                     (nl == 11 && dev_streq_cstr(s + ns, 11, "__COUNTER__")))) {
                    return false;
                }
                int32_t mid = pp_if_lookup_active(st, sh, s + ns, nl, h);
                if (mid >= 0) {
                    bool hidden = (cur_mid == mid);
                    for (int k = 1; !hidden && k < csp; k++) if (cstk[k].mid == mid) hidden = true;
                    if (!hidden) {
                        const VfsMacroDef& m = sh->defs[st->macros[mid].def_id];
                        if (m.num_params < 0) {
                            if (m.flags & VMD_EMPTY) continue;
                            if (m.flags & VMD_SIMPLE_INT) {
                                PpIfVal sv;
                                if (pp_parse_simple_int_lit(sh->text + m.body_off, m.body_len, sv)) {
                                    if (!push_val(sv.val, sv.is_u)) return false;
                                    expect_val = false;
                                    continue;
                                }
                            }
                            if (!(m.flags & VMD_HAS_HASH) && csp < 3) {
                                cstk[csp++] = {s, n, p, cur_mid};
                                s = sh->text + m.body_off; n = m.body_len; p = 0; cur_mid = mid;
                                continue;
                            }
                            return false;
                        } else {
                            while (true) {
                                while (p < n && is_space_ch((unsigned char)s[p])) p++;
                                if (p < n || csp == 0) break;
                                csp--;
                                s = cstk[csp].s; n = cstk[csp].n; p = cstk[csp].p; cur_mid = cstk[csp].mid;
                            }
                            if (p < n && s[p] == '(') {
                                uint32_t arg_s = p + 1u;
                                uint32_t cp = arg_s;
                                int pd = 1;
                                while (cp < n && pd > 0) {
                                    if (s[cp] == '(') pd++;
                                    else if (s[cp] == ')') pd--;
                                    cp++;
                                }
                                if (pd != 0) return false;
                                PpIfVal sv{0, false};
                                int32_t pmid = -1;
                                int sp_rc = pp_if_eval_special_func(st, sh, m, s, arg_s, cp - 1u, sv, pmid);
                                if (sp_rc == 1) {
                                    p = cp;
                                    if (!push_val(sv.val, sv.is_u)) return false;
                                    expect_val = false;
                                    continue;
                                }
                                if (sp_rc == 2 && csp < 3) {
                                    p = cp;
                                    const VfsMacroDef& dm = sh->defs[st->macros[pmid].def_id];
                                    cstk[csp++] = {s, n, p, cur_mid};
                                    s = sh->text + dm.body_off; n = dm.body_len; p = 0; cur_mid = pmid;
                                    continue;
                                }
                                return false;
                            }
                            if (!push_val(0, false)) return false;
                            expect_val = false;
                            continue;
                        }
                    }
                }
                while (p < n && is_space_ch((unsigned char)s[p])) p++;
                if (p < n && s[p] == '(') {
                    int d = 1; p++;
                    while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                    if (d > 0) return false;
                }
                if (!push_val(0, false)) return false;
                expect_val = false;
                continue;
            }
            return false;
        } else {
            if (c == ')') {
                p++;
                while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_LPAREN) {
                    if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
                }
                if (osp == 0) return false;
                osp--;
                continue;
            }
            if (c == '?') {
                p++;
                while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_LPAREN && pp_if_op_prec(ops[osp - 1] & 0x7Fu) > 1u) {
                    if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
                }
                if (vsp < 1 || osp >= 32) return false;
                uint8_t dflag = (vals[vsp - 1] == 0) ? 0x80u : 0u;
                if (dflag) dead_depth++;
                ops[osp++] = IOP_TERN_Q | dflag;
                expect_val = true;
                continue;
            }
            if (c == ':') {
                p++;
                while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_TERN_Q) {
                    if ((ops[osp - 1] & 0x7Fu) == IOP_LPAREN) return false;
                    if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
                }
                if (osp == 0 || vsp < 2) return false;
                if (ops[--osp] & 0x80u) dead_depth--;
                uint8_t dflag = (vals[vsp - 2] != 0) ? 0x80u : 0u;
                if (dflag) dead_depth++;
                ops[osp++] = IOP_TERN_C | dflag;
                expect_val = true;
                continue;
            }
            uint8_t bop = 0;
            uint32_t adv = 1;
            char nx = (p + 1 < n) ? s[p + 1] : 0;
            if (c == '|' && nx == '|')      { bop = IOP_LOR;  adv = 2; }
            else if (c == '&' && nx == '&') { bop = IOP_LAND; adv = 2; }
            else if (c == '|')              { bop = IOP_BOR;  adv = 1; }
            else if (c == '^')              { bop = IOP_BXOR; adv = 1; }
            else if (c == '&')              { bop = IOP_BAND; adv = 1; }
            else if (c == '=' && nx == '=') { bop = IOP_EQ;   adv = 2; }
            else if (c == '!' && nx == '=') { bop = IOP_NE;   adv = 2; }
            else if (c == '<' && nx == '<') { bop = IOP_SHL;  adv = 2; }
            else if (c == '>' && nx == '>') { bop = IOP_SHR;  adv = 2; }
            else if (c == '<' && nx == '=') { bop = IOP_LE;   adv = 2; }
            else if (c == '>' && nx == '=') { bop = IOP_GE;   adv = 2; }
            else if (c == '<')              { bop = IOP_LT;   adv = 1; }
            else if (c == '>')              { bop = IOP_GT;   adv = 1; }
            else if (c == '+')              { bop = IOP_ADD;  adv = 1; }
            else if (c == '-')              { bop = IOP_SUB;  adv = 1; }
            else if (c == '*')              { bop = IOP_MUL;  adv = 1; }
            else if (c == '/')              { bop = IOP_DIV;  adv = 1; }
            else if (c == '%')              { bop = IOP_MOD;  adv = 1; }
            else return false;

            p += adv;
            uint8_t bp = pp_if_op_prec(bop);
            while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_LPAREN && pp_if_op_prec(ops[osp - 1] & 0x7Fu) >= bp) {
                if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
            }
            if (osp >= 32) return false;
            uint8_t dflag = 0u;
            if (vsp > 0 && ((bop == IOP_LAND && vals[vsp - 1] == 0) ||
                            (bop == IOP_LOR  && vals[vsp - 1] != 0))) {
                dflag = 0x80u; dead_depth++;
            }
            ops[osp++] = bop | dflag;
            expect_val = true;
        }
    }
    if (expect_val) return false;
    while (osp > 0) {
        if ((ops[osp - 1] & 0x7Fu) == IOP_LPAREN) return false;
        if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
    }
    if (vsp != 1) return false;
    out_val = vals[0];
    return true;
}

// Per-TU O(1) active-macro version cache for __GNUC_PREREQ / __GLIBC_USE / IS_ENABLED..IS_REACHABLE!
// Verified in ONE 4-byte load (`st.macros[mid].undef_epoch == UINT32_MAX`) -> 100% sound even on #undef/#define!
struct PpIfFastCache {
    int32_t mid_gnuc;
    int32_t mid_gnuc_minor;
    int32_t mid_gnuc_prereq;
    int32_t mid_glibc_use;
    int32_t mid_kcfg[4]; // [0]=IS_ENABLED, [1]=IS_BUILTIN, [2]=IS_MODULE, [3]=IS_REACHABLE
    int64_t gnuc_ver;

    __device__ __forceinline__ void init() {
        mid_gnuc = -1; mid_gnuc_minor = -1; mid_gnuc_prereq = -1; mid_glibc_use = -1;
        mid_kcfg[0] = -1; mid_kcfg[1] = -1; mid_kcfg[2] = -1; mid_kcfg[3] = -1;
        gnuc_ver = 0;
    }
};

__device__ __noinline__ int32_t pp_bc_lookup_global_slow(
    const PpTuState& st, const PpVfsShared& sh, const char* name, uint32_t len, uint64_t h, uint16_t cur)
{
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        uint4 raw = *(const uint4*)(st.macros + cur);
        uint32_t def_id = raw.x;
        uint32_t undef_ep = raw.z;
        uint16_t next = (uint16_t)(raw.w & 0xFFFFu);
        uint16_t mv_tag = (uint16_t)(raw.w >> 16);
        if (mv_tag == tag && undef_ep == UINT32_MAX) {
            const VfsMacroDef& hd = sh.defs[def_id];
            if (hd.name_hash == h && hd.name_len == len && pp_streq_global(sh.text + hd.name_off, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = next;
    }
    return -1;
}

__device__ __forceinline__ int32_t pp_bc_lookup_global(
    const PpTuState& st, const PpVfsShared& sh, const char* name, uint32_t len, uint64_t h)
{
    if (!bloom_test(st.bloom, PP_BLOOM_MASK, h)) return -1;
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    // Zero-ABI-call 1-hop fast check (hits 95%+ of active lookups without calling pp_bc_lookup_global_slow or reading sh.text/vfs.d_data!)
    uint4 raw = *(const uint4*)(st.macros + cur);
    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == (uint16_t)(h >> 32)) {
        const VfsMacroDef& hd = sh.defs[raw.x];
        if (hd.name_hash == h && hd.name_len == len) return (int32_t)cur;
    }
    uint16_t nxt = (uint16_t)(raw.w & 0xFFFFu);
    if (nxt == PP_HASH_EMPTY) return -1;
    return pp_bc_lookup_global_slow(st, sh, name, len, h, nxt);
}

// Lookup `OPT` + `"_MODULE"` (is_pfx=false) or `"__GLIBC_USE_"` + `F` (is_pfx=true) with ZERO stack copy & ZERO runtime hash!
__device__ __noinline__ int32_t pp_bc_lookup_joined(
    const PpTuState& st, const PpVfsShared& sh,
    const char* part, uint32_t part_len, uint64_t full_hash, bool is_glibc_pfx)
{
    if (!bloom_test(st.bloom, PP_BLOOM_MASK, full_hash)) return -1;
    uint16_t cur = st.hash_head[(uint32_t)(full_hash & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    uint16_t tag = (uint16_t)(full_hash >> 32);
    uint32_t full_len = part_len + (is_glibc_pfx ? 12u : 7u);
    uint32_t ep = st.epoch;
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st.macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= ep && ep < mv.undef_epoch) {
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == full_hash && hd.name_len == full_len) {
                const char* nm = sh.text + hd.name_off;
                bool eq = is_glibc_pfx
                    ? (dev_streq_cstr(nm, 12u, "__GLIBC_USE_") && pp_streq_global(nm + 12u, part, part_len))
                    : (pp_streq_global(nm, part, part_len) && dev_streq_cstr(nm + part_len, 7u, "_MODULE"));
                if (eq) return (int32_t)cur;
            }
        }
        cur = mv.next;
    }
    return -1;
}

__device__ __noinline__ bool pp_bc_check_gnuc_prereq(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc)
{
    if (fc.mid_gnuc_prereq >= 0 && st.macros[fc.mid_gnuc_prereq].undef_epoch == UINT32_MAX &&
        fc.mid_gnuc >= 0 && st.macros[fc.mid_gnuc].undef_epoch == UINT32_MAX &&
        fc.mid_gnuc_minor >= 0 && st.macros[fc.mid_gnuc_minor].undef_epoch == UINT32_MAX) {
        return true;
    }
    constexpr uint64_t H_PRQ  = 14695981039346656037ULL; // computed via fnv1a below
    (void)H_PRQ;
    uint64_t h_prq = fnv1a_hash("__GNUC_PREREQ", 13u);
    int32_t mp = pp_if_lookup_active(&st, &sh, "__GNUC_PREREQ", 13u, h_prq);
    if (mp < 0 || sh.defs[st.macros[mp].def_id].if_kind != IFK_GNUC_PREREQ) return false;
    int32_t mg = pp_if_lookup_active(&st, &sh, "__GNUC__", 8u, fnv1a_hash("__GNUC__", 8u));
    int32_t mm = pp_if_lookup_active(&st, &sh, "__GNUC_MINOR__", 14u, fnv1a_hash("__GNUC_MINOR__", 14u));
    int64_t gv = 0, mv = 0;
    if (mg >= 0) {
        const VfsMacroDef& dm = sh.defs[st.macros[mg].def_id];
        if (dm.num_params >= 0 || !(dm.flags & VMD_SIMPLE_INT)) return false;
        gv = dm.simple_int_val;
    }
    if (mm >= 0) {
        const VfsMacroDef& dm = sh.defs[st.macros[mm].def_id];
        if (dm.num_params >= 0 || !(dm.flags & VMD_SIMPLE_INT)) return false;
        mv = dm.simple_int_val;
    }
    fc.mid_gnuc_prereq = mp;
    fc.mid_gnuc = mg;
    fc.mid_gnuc_minor = mm;
    fc.gnuc_ver = (gv << 16) + mv;
    return true;
}

__device__ __noinline__ bool pp_bc_check_kcfg_callee(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc, uint8_t ifk)
{
    int idx = (int)ifk - 1;
    if (idx < 0 || idx >= 4) return false;
    int32_t cm = fc.mid_kcfg[idx];
    if (cm >= 0 && st.macros[cm].undef_epoch == UINT32_MAX) return true;
    const char* nm = (ifk == IFK_IS_ENABLED) ? "IS_ENABLED" :
                     (ifk == IFK_IS_BUILTIN) ? "IS_BUILTIN" :
                     (ifk == IFK_IS_MODULE)  ? "IS_MODULE"  : "IS_REACHABLE";
    uint32_t nl = (ifk == IFK_IS_MODULE) ? 9u : (ifk == IFK_IS_REACHABLE) ? 12u : 10u;
    int32_t mid = pp_if_lookup_active(&st, &sh, nm, nl, fnv1a_hash(nm, nl));
    if (mid < 0 || sh.defs[st.macros[mid].def_id].if_kind != ifk) return false;
    fc.mid_kcfg[idx] = mid;
    return true;
}

__device__ __noinline__ bool pp_bc_check_glibc_use(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc)
{
    if (fc.mid_glibc_use >= 0 && st.macros[fc.mid_glibc_use].undef_epoch == UINT32_MAX) return true;
    int32_t mid = pp_if_lookup_active(&st, &sh, "__GLIBC_USE", 11u, fnv1a_hash("__GLIBC_USE", 11u));
    if (mid < 0) return false;
    const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
    if (m.if_kind != IFK_PREFIX_PASTE || m.paste_sfx_len != 12u ||
        !dev_streq_cstr(sh.text + m.body_off + m.paste_sfx_off, 12u, "__GLIBC_USE_")) return false;
    fc.mid_glibc_use = mid;
    return true;
}

// Outlined cold helper for pp_eval_if_bc: alias-chain & `!IDENT` macro resolution (shrinks pp_eval_if_bc by ~15KB!)
__device__ __noinline__ bool pp_bc_eval_non_simple_ident_ni(
    const PpTuState& st, const PpVfsShared& sh, int32_t mid, int64_t& out_v, bool& out_u)
{
    const VfsMacroDef* pm = &sh.defs[st.macros[mid].def_id];
    for (int hop = 0; hop < 2 && pm->num_params < 0 && (pm->extra_flags & VMDX_SINGLE_IDENT); hop++) {
        const char* ab = sh.text + pm->body_off;
        uint32_t al = pm->body_len;
        while (al > 0 && is_space_ch((unsigned char)*ab)) { ab++; al--; }
        while (al > 0 && is_space_ch((unsigned char)ab[al - 1])) al--;
        if (al == 0 || !is_ident_start_ch((unsigned char)ab[0])) break;
        uint32_t q = 1;
        while (q < al && is_ident_cont_ch((unsigned char)ab[q])) q++;
        if (q != al) break;
        uint64_t ah = fnv1a_hash(ab, al);
        int32_t nmid = pp_bc_lookup_global(st, sh, ab, al, ah);
        if (nmid < 0) { pm = nullptr; break; }
        if (nmid == mid) break;
        mid = nmid;
        pm = &sh.defs[st.macros[mid].def_id];
    }
    if (!pm || pm->num_params >= 0) { out_v = 0; out_u = false; return true; }
    if (pm->flags & VMD_SIMPLE_INT) {
        out_v = pm->simple_int_val;
        out_u = (pm->extra_flags & VMDX_INT_UNSIGNED) != 0;
        return true;
    }
    const char* ab = sh.text + pm->body_off;
    uint32_t al = pm->body_len;
    while (al > 0 && is_space_ch((unsigned char)*ab)) { ab++; al--; }
    while (al > 0 && is_space_ch((unsigned char)ab[al - 1])) al--;
    // Zero-recursion simple constant-expression evaluator for Linux #if macros like:
    //   MAX_NUMNODES = (1 << NODES_SHIFT), PAGE_SIZE = (_AC(1,UL) << PAGE_SHIFT),
    //   SECTIONS_WIDTH = (MAX_PHYSMEM_BITS - SECTION_SIZE_BITS), PAGE_FRAG_CACHE_MAX_SIZE = ...
    auto eval_simple_atom = [&](const char* s, uint32_t sl, int64_t& av, bool& au, int depth) -> bool {
        while (sl > 0 && is_space_ch((unsigned char)*s)) { s++; sl--; }
        while (sl > 0 && is_space_ch((unsigned char)s[sl - 1])) sl--;
        while (sl >= 2u && s[0] == '(' && s[sl - 1] == ')') {
            int pd = 0; bool wrap = true;
            for (uint32_t k = 0; k + 1u < sl; k++) {
                if (s[k] == '(') pd++;
                else if (s[k] == ')') { pd--; if (pd == 0) { wrap = false; break; } }
            }
            if (!wrap) break;
            s++; sl -= 2u;
            while (sl > 0 && is_space_ch((unsigned char)*s)) { s++; sl--; }
            while (sl > 0 && is_space_ch((unsigned char)s[sl - 1])) sl--;
        }
        if (sl == 0) return false;
        PpIfVal sv{0, false};
        if (pp_parse_simple_int_lit(s, sl, sv)) { av = sv.val; au = sv.is_u; return true; }
        // Check Linux _AC(num, UL) (100% verified against active _AC macro definition!)
        if (sl >= 7u && s[0] == '_' && s[1] == 'A' && s[2] == 'C' && s[3] == '(' && s[sl - 1] == ')') {
            int32_t acm = pp_bc_lookup_global(st, sh, "_AC", 3u, fnv1a_hash("_AC", 3u));
            if (acm >= 0) {
                const VfsMacroDef& amd = sh.defs[st.macros[acm].def_id];
                if (amd.num_params == 2 && !amd.is_variadic && amd.body_len >= 6u && amd.body_len <= 16u &&
                    sh.text[amd.body_off] == '_' && sh.text[amd.body_off + 1] == '_' && sh.text[amd.body_off + 2] == 'A' && sh.text[amd.body_off + 3] == 'C') {
                    uint32_t cpos = 4u;
                    while (cpos < sl - 1u && s[cpos] != ',') cpos++;
                    if (cpos < sl - 1u && pp_parse_simple_int_lit(s + 4u, cpos - 4u, sv)) {
                        av = sv.val; au = sv.is_u;
                        for (uint32_t q = cpos + 1u; q < sl - 1u; q++) if (s[q] == 'U' || s[q] == 'u') au = true;
                        return true;
                    }
                }
            }
            return false;
        }
        // Single identifier -> resolve 2 hops of VMDX_SINGLE_IDENT / VMD_SIMPLE_INT (undef => 0!)
        if (is_ident_start_ch((unsigned char)s[0])) {
            uint32_t q = 1u;
            while (q < sl && is_ident_cont_ch((unsigned char)s[q])) q++;
            if (q == sl) {
                int32_t cm = pp_bc_lookup_global(st, sh, s, sl, fnv1a_hash(s, sl));
                if (cm < 0) { av = 0; au = false; return true; }
                const VfsMacroDef* cmdef = &sh.defs[st.macros[cm].def_id];
                for (int h = 0; h < 2 && cmdef->num_params < 0 && (cmdef->extra_flags & VMDX_SINGLE_IDENT); h++) {
                    const char* b2 = sh.text + cmdef->body_off; uint32_t l2 = cmdef->body_len;
                    while (l2 > 0 && is_space_ch((unsigned char)*b2)) { b2++; l2--; }
                    while (l2 > 0 && is_space_ch((unsigned char)b2[l2 - 1])) l2--;
                    int32_t nm = pp_bc_lookup_global(st, sh, b2, l2, fnv1a_hash(b2, l2));
                    if (nm < 0) { av = 0; au = false; return true; }
                    if (nm == cm) break;
                    cm = nm; cmdef = &sh.defs[st.macros[cm].def_id];
                }
                if (cmdef->num_params < 0 && (cmdef->flags & VMD_SIMPLE_INT)) {
                    av = cmdef->simple_int_val; au = (cmdef->extra_flags & VMDX_INT_UNSIGNED) != 0; return true;
                }
            }
        }
        return false;
    };

    auto eval_simple_bin = [&](const char* s, uint32_t sl, int64_t& rv, bool& ru) -> bool {
        while (sl > 0 && is_space_ch((unsigned char)*s)) { s++; sl--; }
        while (sl > 0 && is_space_ch((unsigned char)s[sl - 1])) sl--;
        while (sl >= 2u && s[0] == '(' && s[sl - 1] == ')') {
            int pd = 0; bool wrap = true;
            for (uint32_t k = 0; k + 1u < sl; k++) {
                if (s[k] == '(') pd++;
                else if (s[k] == ')') { pd--; if (pd == 0) { wrap = false; break; } }
            }
            if (!wrap) break;
            s++; sl -= 2u;
            while (sl > 0 && is_space_ch((unsigned char)*s)) { s++; sl--; }
            while (sl > 0 && is_space_ch((unsigned char)s[sl - 1])) sl--;
        }
        if (sl == 0) return false;
        if (eval_simple_atom(s, sl, rv, ru, 0)) return true;
        if (sl >= 2u && (s[0] == '!' || s[0] == '~' || s[0] == '-')) {
            int64_t xv = 0; bool xu = false;
            if (eval_simple_atom(s + 1u, sl - 1u, xv, xu, 0)) {
                if (s[0] == '!') { rv = (xv == 0) ? 1 : 0; ru = false; }
                else if (s[0] == '~') { rv = ~xv; ru = xu; }
                else { rv = -xv; ru = xu; }
                return true;
            }
        }
        // Scan for a single top-level binary operator (<<, >>, +, -, *, /, &, |, ^)
        int pd = 0;
        int op_pos = -1, op_len = 0, op_cnt = 0;
        for (uint32_t k = 0; k < sl; k++) {
            char ch = s[k];
            if (ch == '(') { pd++; continue; }
            if (ch == ')') { pd--; if (pd < 0) return false; continue; }
            if (pd != 0) continue;
            if (k > 0 && ((ch == '<' && k + 1u < sl && s[k + 1u] == '<') ||
                          (ch == '>' && k + 1u < sl && s[k + 1u] == '>'))) {
                op_pos = (int)k; op_len = 2; op_cnt++; k++;
            } else if (k > 0 && (ch == '+' || ch == '-' || ch == '*' || ch == '/' || ch == '&' || ch == '|' || ch == '^')) {
                if ((ch == '&' || ch == '|') && k + 1u < sl && s[k + 1u] == ch) return false;
                if (k + 1u < sl && s[k + 1u] == '=') return false;
                op_pos = (int)k; op_len = 1; op_cnt++;
            }
        }
        if (op_cnt != 1 || op_pos <= 0 || (uint32_t)(op_pos + op_len) >= sl) return false;
        int64_t lv = 0, rval = 0; bool lu = false, ru2 = false;
        if (!eval_simple_atom(s, (uint32_t)op_pos, lv, lu, 0)) return false;
        if (!eval_simple_atom(s + op_pos + op_len, sl - (uint32_t)(op_pos + op_len), rval, ru2, 0)) return false;
        ru = lu || ru2;
        char c0 = s[op_pos];
        if (op_len == 2) {
            if (c0 == '<') rv = (int64_t)((uint64_t)lv << ((uint32_t)rval & 63u));
            else rv = ru ? (int64_t)((uint64_t)lv >> ((uint32_t)rval & 63u)) : (lv >> ((uint32_t)rval & 63u));
        } else {
            if (c0 == '+') rv = lv + rval;
            else if (c0 == '-') rv = lv - rval;
            else if (c0 == '*') rv = lv * rval;
            else if (c0 == '/') { if (rval == 0) return false; rv = ru ? (int64_t)((uint64_t)lv / (uint64_t)rval) : (lv / rval); }
            else if (c0 == '&') rv = lv & rval;
            else if (c0 == '|') rv = lv | rval;
            else rv = lv ^ rval;
        }
        return true;
    };

    if (eval_simple_bin(ab, al, out_v, out_u)) return true;
    return false;
}

// Outlined cold helper for pp_eval_if_bc: IS_ENABLED/IS_BUILTIN/IS_MODULE/IS_REACHABLE (shrinks pp_eval_if_bc by ~15KB!)
__device__ __noinline__ bool pp_bc_eval_kcfg_ni(
    const PpTuState& st, const PpVfsShared& sh, const char* vfs_data,
    PpIfFastCache& fc, IfBcInst inst, uint64_t h_mod, int64_t& out_res)
{
    uint8_t ifk = inst.flags;
    if (!pp_bc_check_kcfg_callee(st, sh, fc, ifk)) return false;
    auto eval_lit1 = [&](int32_t mid, int& ov) -> bool {
        if (mid < 0) { ov = 0; return true; }
        const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
        if (dm.num_params >= 0 || (dm.flags & VMD_EMPTY)) { ov = 0; return true; }
        if (dm.flags & VMD_SIMPLE_LIT) { ov = (dm.extra_flags & VMDX_IS_LIT_ONE) ? 1 : 0; return true; }
        return false;
    };
    int res = 0;
    if (ifk == IFK_IS_BUILTIN) {
        int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
        if (!eval_lit1(mid, res)) return false;
    } else {
        int bval = 0, mval = 0;
        if (ifk != IFK_IS_MODULE) {
            int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
            if (!eval_lit1(mid, bval)) return false;
        }
        if (bval) {
            res = 1;
        } else {
            int32_t mmid = pp_bc_lookup_joined(st, sh, vfs_data + inst.aux, inst.len, h_mod, false);
            if (!eval_lit1(mmid, mval)) return false;
            if (ifk == IFK_IS_REACHABLE && mval) {
                int32_t mflag = pp_if_lookup_active(&st, &sh, "MODULE", 6u, fnv1a_hash("MODULE", 6u));
                int mv = 0;
                if (!eval_lit1(mflag, mv)) return false;
                res = mv ? 1 : 0;
            } else {
                res = mval;
            }
        }
    }
    out_res = res;
    return true;
}

// Ultra-fast Pre-Compiled #if/#elif Bytecode VM (compact ~10KB SASS -> fits 100% in 32KB L0 I-cache!)
__device__ __noinline__ bool pp_eval_if_bc(
    const PpTuState& st, const PpVfsShared& sh, const char* vfs_data,
    PpIfFastCache& fc, uint32_t bc_off, int64_t& out_val,
    int64_t* __restrict__ vals)
{
    const IfBcInst* bc = sh.if_bc + bc_off;
    uint32_t is_u = 0u;
    int sp = 0;
    uint32_t pc = 0;

    while (true) {
        IfBcInst inst = bc[pc++];
        uint8_t op = inst.op;
        if (op == IBC_END) break;
        switch (op) {
            case IBC_PUSH_INT: {
                if (sp >= 16) return false;
                vals[sp] = (int64_t)inst.val;
                if (inst.flags & 1u) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_PUSH_DEFINED: {
                if (sp >= 16) return false;
                bool is_def = (pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val) >= 0);
                if (!is_def && inst.len == 8u &&
                    (dev_streq_cstr(vfs_data + inst.aux, 8u, "__LINE__") ||
                     dev_streq_cstr(vfs_data + inst.aux, 8u, "__FILE__"))) {
                    is_def = true;
                }
                if (inst.flags & 1u) is_def = !is_def;
                vals[sp] = is_def ? 1 : 0;
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_PUSH_IDENT: {
                if (sp >= 16) return false;
                int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
                if (mid < 0) {
                    vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                } else {
                    const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
                    if (dm.num_params >= 0) {
                        vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                    } else if (dm.flags & VMD_SIMPLE_INT) {
                        vals[sp] = dm.simple_int_val;
                        if (dm.extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    } else {
                        int64_t nv = 0; bool nu = false;
                        if (!pp_bc_eval_non_simple_ident_ni(st, sh, mid, nv, nu)) return false;
                        vals[sp] = nv;
                        if (nu) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    }
                }
                break;
            }
            case IBC_CALL_GNUC_PRQ: {
                if (sp >= 16) return false;
                if (!(fc.mid_gnuc_prereq >= 0 && st.macros[fc.mid_gnuc_prereq].undef_epoch == UINT32_MAX &&
                      fc.mid_gnuc >= 0 && st.macros[fc.mid_gnuc].undef_epoch == UINT32_MAX &&
                      fc.mid_gnuc_minor >= 0 && st.macros[fc.mid_gnuc_minor].undef_epoch == UINT32_MAX)) {
                    if (!pp_bc_check_gnuc_prereq(st, sh, fc)) return false;
                }
                vals[sp] = (fc.gnuc_ver >= (int64_t)inst.val) ? 1 : 0;
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_CALL_KCFG: {
                if (sp >= 16) return false;
                uint64_t h_mod = bc[pc++].val;
                int64_t res = 0;
                if (!pp_bc_eval_kcfg_ni(st, sh, vfs_data, fc, inst, h_mod, res)) return false;
                vals[sp] = res;
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_CALL_PFX_PASTE: {
                if (sp >= 16) return false;
                if (!(fc.mid_glibc_use >= 0 && st.macros[fc.mid_glibc_use].undef_epoch == UINT32_MAX)) {
                    if (!pp_bc_check_glibc_use(st, sh, fc)) return false;
                }
                int32_t pmid = pp_bc_lookup_joined(st, sh, vfs_data + inst.aux, inst.len, inst.val, true);
                if (pmid < 0) {
                    vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                } else {
                    const VfsMacroDef& dm = sh.defs[st.macros[pmid].def_id];
                    if (dm.num_params < 0 && (dm.flags & VMD_SIMPLE_INT)) {
                        vals[sp] = dm.simple_int_val;
                        if (dm.extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    } else {
                        return false;
                    }
                }
                break;
            }
            case IBC_CALL_UNDEF_CHK: {
                if (sp >= 16) return false;
                int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
                if (mid < 0) {
                    vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                } else {
                    const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
                    if ((m.flags & VMD_FUNC_CONST) && (m.extra_flags & VMDX_FUNC_CONST_INT)) {
                        vals[sp] = m.simple_int_val;
                        if (m.extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    } else {
                        return false;
                    }
                }
                break;
            }
            case IBC_UNARY: {
                if (sp < 1) return false;
                int idx = sp - 1;
                if (inst.flags == 1u) vals[idx] = -vals[idx];
                else if (inst.flags == 2u) vals[idx] = ~vals[idx];
                else if (inst.flags == 3u) { vals[idx] = (vals[idx] == 0) ? 1 : 0; is_u &= ~(1u << idx); }
                break;
            }
            case IBC_BINOP: {
                if (sp < 2) return false;
                int ri = --sp, li = sp - 1;
                int64_t r = vals[ri], l = vals[li];
                bool lu = ((is_u >> li) & 1u) != 0u;
                bool ru = ((is_u >> ri) & 1u) != 0u;
                bool u = lu || ru;
                int64_t rv = 0;
                bool res_u = false;
                switch (inst.flags) {
                    case IOP_BOR:  rv = l | r; res_u = u; break;
                    case IOP_BXOR: rv = l ^ r; res_u = u; break;
                    case IOP_BAND: rv = l & r; res_u = u; break;
                    case IOP_EQ:   rv = (l == r) ? 1 : 0; break;
                    case IOP_NE:   rv = (l != r) ? 1 : 0; break;
                    case IOP_LT:   rv = u ? ((uint64_t)l < (uint64_t)r) : (l < r); break;
                    case IOP_LE:   rv = u ? ((uint64_t)l <= (uint64_t)r) : (l <= r); break;
                    case IOP_GT:   rv = u ? ((uint64_t)l > (uint64_t)r) : (l > r); break;
                    case IOP_GE:   rv = u ? ((uint64_t)l >= (uint64_t)r) : (l >= r); break;
                    case IOP_SHL:  rv = (int64_t)((uint64_t)l << (r & 63)); res_u = lu; break;
                    case IOP_SHR:  rv = lu ? (int64_t)((uint64_t)l >> (r & 63)) : (l >> (r & 63)); res_u = lu; break;
                    case IOP_ADD:  rv = l + r; res_u = u; break;
                    case IOP_SUB:  rv = l - r; res_u = u; break;
                    case IOP_MUL:  rv = u ? (int64_t)((uint64_t)l * (uint64_t)r) : (l * r); res_u = u; break;
                    case IOP_DIV:  rv = pp_if_divmod(l, r, u, false); res_u = u; break;
                    case IOP_MOD:  rv = pp_if_divmod(l, r, u, true);  res_u = u; break;
                    default: return false;
                }
                vals[li] = rv;
                if (res_u) is_u |= (1u << li); else is_u &= ~(1u << li);
                break;
            }
            case IBC_JZ_KEEP: {
                if (sp < 1) return false;
                if (vals[sp - 1] == 0) {
                    vals[sp - 1] = 0; is_u &= ~(1u << (sp - 1));
                    pc = inst.aux;
                } else {
                    sp--;
                }
                break;
            }
            case IBC_JNZ_KEEP: {
                if (sp < 1) return false;
                if (vals[sp - 1] != 0) {
                    vals[sp - 1] = 1; is_u &= ~(1u << (sp - 1));
                    pc = inst.aux;
                } else {
                    sp--;
                }
                break;
            }
            case IBC_TO_BOOL: {
                if (sp < 1) return false;
                vals[sp - 1] = (vals[sp - 1] != 0) ? 1 : 0;
                is_u &= ~(1u << (sp - 1));
                break;
            }
            case IBC_TERN_JZ: {
                if (sp < 1) return false;
                int64_t cv = vals[--sp];
                if (cv == 0) pc = inst.aux;
                break;
            }
            case IBC_JMP: {
                pc = inst.aux;
                break;
            }
            default:
                return false;
        }
    }
    if (sp != 1) return false;
    out_val = vals[0];
    return true;
}

__device__ __noinline__ int64_t pp_eval_if_expr(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs,
    int32_t file_id, uint32_t line_no,
    const char* expr, uint32_t expr_len, PpScratch& scr,
    uint32_t* p_dir_cnt = nullptr, uint32_t* p_fb_cnt = nullptr, uint64_t* p_fb_clk = nullptr)
{
    // Zero-stack 0-alloc ultra-fast path for `#if IDENT` / `#if !IDENT` (~35% of #ifs in SQLite/FFmpeg/zlib!)
    {
        uint32_t p = 0, e = expr_len;
        while (p < e && is_space_ch((unsigned char)expr[p])) p++;
        while (e > p && is_space_ch((unsigned char)expr[e - 1])) e--;
        bool neg = false;
        if (p < e && expr[p] == '!') {
            neg = true; p++;
            while (p < e && is_space_ch((unsigned char)expr[p])) p++;
        }
        if (p < e && is_ident_start_ch((unsigned char)expr[p])) {
            uint32_t ns = p;
            uint64_t h = 14695981039346656037ULL;
            while (p < e && is_ident_cont_ch((unsigned char)expr[p])) {
                h ^= (unsigned char)expr[p++]; h *= 1099511628211ULL;
            }
            if (p == e) {
                uint32_t nl = p - ns;
                int32_t mid = -1;
                if (bloom_test(st.bloom, PP_BLOOM_MASK, h) &&
                    st.hash_head[(uint32_t)(h & (st.hash_cap - 1))] != PP_HASH_EMPTY) {
                    mid = pp_find_macro_epoch(st, sh, expr + ns, nl, h, st.epoch);
                }
                if (mid < 0) {
                    if (p_dir_cnt) (*p_dir_cnt)++;
                    return neg ? 1 : 0;
                }
                const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
                if (m.num_params < 0 && (m.flags & VMD_SIMPLE_INT)) {
                    PpIfVal sv;
                    if (pp_parse_simple_int_lit(sh.text + m.body_off, m.body_len, sv)) {
                        if (p_dir_cnt) (*p_dir_cnt)++;
                        return neg ? (sv.val == 0 ? 1 : 0) : sv.val;
                    }
                }
            }
        }
    }
    // Direct non-recursive, zero-alloc macro-aware evaluation (handles 99%+ of #if/#elif with ZERO recursion!)
    int64_t fast_val = 0;
    if (pp_eval_if_iterative(&st, &sh, expr, expr_len, fast_val)) {
        if (p_dir_cnt) (*p_dir_cnt)++;
        return fast_val;
    }
    uint64_t tf0 = p_fb_clk ? clock64() : 0ULL;
    if (p_fb_cnt) (*p_fb_cnt)++;
    uint32_t smark = scr.mark();
    uint32_t cap = 0;
    char* exp_buf = scr.alloc(4096, cap);
    PpOutBuf out{exp_buf, (cap > 0) ? (cap - 1) : 0, 0, false};
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, nullptr, nullptr, nullptr, file_id, st.epoch, true, false, nullptr, nullptr, nullptr, 9999, {}};
    pp_expand_buffer<false>(ectx, line_no, expr, expr_len, out, nullptr, 0, 0);
    uint32_t actual = (out.len < cap) ? out.len : ((cap > 0) ? (cap - 1) : 0);
    int64_t res = 0;
    if (!pp_eval_if_iterative(nullptr, nullptr, exp_buf, actual, res)) {
        PpIfParser p{exp_buf, actual, 0, nullptr, nullptr, false};
        res = p.parse_expr().val;
    }
    scr.restore(smark);
    if (p_fb_clk) *p_fb_clk += clock64() - tf0;
    return res;
}

__device__ __noinline__ int64_t pp_eval_if_expr_track_mut(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs,
    int32_t file_id, uint32_t line_no,
    const char* expr, uint32_t expr_len, PpScratch& scr,
    const uint32_t* gbloom, const uint32_t* mut_bloom, bool& hit_mut)
{
    hit_mut = false;
    uint32_t smark = scr.mark();
    uint32_t cap = 0;
    char* exp_buf = scr.alloc(4096, cap);
    PpOutBuf out{exp_buf, (cap > 0) ? (cap - 1) : 0, 0, false};
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, gbloom, mut_bloom, &hit_mut, file_id, st.epoch, true, false, nullptr, nullptr, nullptr, 9999, {}};
    pp_expand_buffer<true>(ectx, line_no, expr, expr_len, out, nullptr, 0, 0);
    if (out.overflow) hit_mut = true;
    int64_t res = 0;
    if (!hit_mut) {
        uint32_t actual = (out.len < cap) ? out.len : ((cap > 0) ? (cap - 1) : 0);
        PpIfParser p{exp_buf, actual, 0, nullptr, nullptr, false};
        res = p.parse_expr().val;
    }
    scr.restore(smark);
    return res;
}

__device__ __noinline__ void pp_strip_comments_and_splice(
    const char* src, uint32_t slen, char* dst, uint32_t dcap, uint32_t& out_len, bool collapse_ws = false)
{
    uint32_t o = 0, i = 0;
    bool prev_ws = false;
    while (i < slen && o + 1 < dcap) {
        if (src[i] == '\\' && i + 1 < slen && src[i + 1] == '\n') { i += 2; continue; }
        if (src[i] == '/' && i + 1 < slen && src[i + 1] == '/') break;
        if (src[i] == '/' && i + 1 < slen && src[i + 1] == '*') {
            i += 2;
            if (!collapse_ws || !prev_ws) { dst[o++] = ' '; prev_ws = true; }
            while (i + 1 < slen && !(src[i] == '*' && src[i + 1] == '/')) i++;
            if (i + 1 < slen) i += 2;
            continue;
        }
        if (src[i] == '"' || src[i] == '\'') {
            prev_ws = false;
            char q = src[i]; dst[o++] = src[i++];
            while (i < slen && src[i] != q && o + 2 < dcap) {
                if (src[i] == '\\' && i + 1 < slen) { dst[o++] = src[i++]; dst[o++] = src[i++]; }
                else dst[o++] = src[i++];
            }
            if (i < slen && o + 1 < dcap) dst[o++] = src[i++];
            continue;
        }
        char ch = src[i++];
        if (collapse_ws && (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')) {
            if (!prev_ws) { dst[o++] = ' '; prev_ws = true; }
            continue;
        }
        prev_ws = false;
        dst[o++] = ch;
    }
    while (o > 0 && (dst[o - 1] == ' ' || dst[o - 1] == '\t' || dst[o - 1] == '\n')) o--;
    out_len = o;
}

// ============================================================
// Pass 0 Kernels (Run ONCE per invocation across entire VFS!)
// ============================================================
// A warp owns one VFS chunk. Each lane reads one contiguous word. Keep
// inactive tail lanes in the shuffle tree with identity transitions.
static constexpr uint32_t VFS_WARPS_PER_BLOCK = 4;
static_assert(VFS_DFA_CHUNK == 32 * sizeof(uint64_t));

struct VfsWord {
    uint64_t bytes;
    unsigned length;

    __device__ unsigned char at(unsigned i) const {
        return static_cast<unsigned char>(bytes >> (8*i));
    }
    __device__ uint64_t transition() const {
        DfaComposeOp compose;
        uint64_t t = DFA_IDENTITY;
        #pragma unroll
        for (unsigned i=0; i<8; ++i)
            if (i<length) t=compose(t,dfa_char_trans(at(i)));
        return t;
    }
};

__device__ __forceinline__ VfsWord vfs_word(const char* data, unsigned n, unsigned offset) {
    if (offset>=n) return {0,0};
    if (n-offset>=8) return {*reinterpret_cast<const uint64_t*>(data+offset),8};
    uint64_t bytes=0;
    for (unsigned i=0; i<n-offset; ++i)
        bytes |= uint64_t(static_cast<unsigned char>(data[offset+i])) << (8*i);
    return {bytes,n-offset};
}

__global__ void k_vfs_dfa_reduce(
    const char* __restrict__ data, uint32_t n,
    uint64_t* __restrict__ chunk_trans,
    uint32_t* __restrict__ chunk_nl,
    uint32_t num_chunks)
{
    unsigned cid = blockIdx.x * VFS_WARPS_PER_BLOCK + threadIdx.x/32;
    if (cid>=num_chunks) return;
    unsigned lane=threadIdx.x%32;
    VfsWord word=vfs_word(data,n,cid*VFS_DFA_CHUNK+lane*8);
    uint64_t t=word.transition();
    unsigned nl=0;
    #pragma unroll
    for (unsigned i=0; i<8; ++i) nl+=word.at(i)=='\n';
    // DFA composition is associative but order matters. Combine adjacent
    // runs, keeping the leftmost lane of each pair as its representative.
    DfaComposeOp compose;
    #pragma unroll
    for (unsigned step=1; step<32; step*=2) {
        t=compose(t,__shfl_down_sync(0xffffffffu,t,step));
        nl+=__shfl_down_sync(0xffffffffu,nl,step);
    }
    if (!lane) {
        chunk_trans[cid]=t;
        chunk_nl[cid]=nl;
    }
}

__device__ __forceinline__ bool vfs_directive_start(const char* data, unsigned& pos) {
    while (pos>0) {
        char prev=data[pos-1];
        if (prev=='\n' || prev=='\0') break;
        if (prev!=' ' && prev!='\t') return false;
        --pos;
    }
    return !(pos>=2 && data[pos-1]=='\n' && data[pos-2]=='\\');
}

__device__ __forceinline__ uint32_t vfs_scan_chunk_dirs(
    const char* __restrict__ data, uint32_t n,
    uint32_t cid, uint8_t entry_st, uint32_t entry_nl,
    bool emit, uint32_t out_base,
    VfsDirEntry* __restrict__ out_dirs,
    uint32_t* __restrict__ out_keys)
{
    uint32_t s = cid * VFS_DFA_CHUNK;
    uint32_t e = s + VFS_DFA_CHUNK;
    if (e > n) e = n;

    uint8_t st = entry_st;
    uint32_t nl = entry_nl;
    uint32_t cnt = 0;

    for (uint32_t i = s; i < e; i++) {
        unsigned char c = (unsigned char)data[i];
        if (c == '#' && st == S_CODE) {
            uint32_t ls=i;
            if (vfs_directive_start(data,ls)) {
                if (emit) {
                    uint32_t end_p = i + 1;
                    uint32_t end_nl = nl;
                    bool in_bcom = false, in_str = false, in_chr = false;
                    while (end_p < n && data[end_p] != '\0') {
                        char ch = data[end_p];
                        if (in_bcom) {
                            if (ch == '\n') end_nl++;
                            if (ch == '*' && end_p + 1 < n && data[end_p + 1] == '/') { in_bcom = false; end_p += 2; continue; }
                            end_p++; continue;
                        }
                        if (ch == '\\' && end_p + 1 < n && data[end_p + 1] == '\n') { end_nl++; end_p += 2; continue; }
                        if (ch == '\n') { end_nl++; end_p++; break; }
                        if (!in_str && !in_chr) {
                            if (ch == '/' && end_p + 1 < n && data[end_p + 1] == '*') { in_bcom = true; end_p += 2; continue; }
                            if (ch == '/' && end_p + 1 < n && data[end_p + 1] == '/') {
                                end_p += 2;
                                while (end_p < n && data[end_p] != '\n' && data[end_p] != '\0') {
                                    if (data[end_p] == '\\' && end_p + 1 < n && data[end_p + 1] == '\n') { end_nl++; end_p += 2; }
                                    else end_p++;
                                }
                                if (end_p < n && data[end_p] == '\n') { end_nl++; end_p++; }
                                break;
                            }
                            if (ch == '"') in_str = true;
                            else if (ch == '\'') in_chr = true;
                        } else if (in_str) {
                            if (ch == '\\' && end_p + 1 < n) { end_p += 2; continue; }
                            if (ch == '"') in_str = false;
                        } else if (in_chr) {
                            if (ch == '\\' && end_p + 1 < n) { end_p += 2; continue; }
                            if (ch == '\'') in_chr = false;
                        }
                        end_p++;
                    }
                    uint32_t idx = out_base + cnt;
                    VfsDirEntry d{};
                    d.global_start = ls;
                    d.global_hash  = i;
                    d.global_end   = end_p;
                    d.global_nl    = nl;
                    d.end_global_nl = end_nl;
                    d.resolved_fid = -1;
                    d.macro_def_id = UINT32_MAX;
                    out_dirs[idx] = d;
                    out_keys[idx] = ls;
                }
                cnt++;
            }
        }
        st = dfa_apply(dfa_char_trans(c), st);
        if (c == '\n') nl++;
    }
    return cnt;
}

__global__ void k_vfs_dir_count(
    const char* __restrict__ data, uint32_t n,
    const uint64_t* __restrict__ chunk_dfa_pre,
    uint32_t* __restrict__ chunk_dcnt,
    uint8_t* __restrict__ chunk_st_out,
    uint32_t num_chunks)
{
    unsigned cid=blockIdx.x*VFS_WARPS_PER_BLOCK+threadIdx.x/32;
    if (cid>=num_chunks) return;
    unsigned lane=threadIdx.x%32;
    uint8_t st=dfa_apply(chunk_dfa_pre[cid],S_CODE);
    if (!lane) chunk_st_out[cid]=st;
    unsigned offset=cid*VFS_DFA_CHUNK+lane*8;
    VfsWord word=vfs_word(data,n,offset);
    uint64_t x=word.bytes ^ 0x2323232323232323ULL;
    bool candidate=((x-0x0101010101010101ULL) & ~x & 0x8080808080808080ULL)!=0;
    if (!__any_sync(0xffffffffu,candidate)) {
        if (!lane) chunk_dcnt[cid]=0;
        return;
    }
    // Recover the entry state of each candidate word from the prefix of
    // earlier words. A '#' inside a comment or literal is not a directive.
    uint64_t t=word.transition();
    DfaComposeOp compose;
    #pragma unroll
    for (unsigned step=1; step<32; step*=2) {
        uint64_t left=__shfl_up_sync(0xffffffffu,t,step);
        if (lane>=step) t=compose(left,t);
    }
    uint64_t before=__shfl_up_sync(0xffffffffu,t,1);
    if (lane) st=dfa_apply(before,st);
    unsigned count=0;
    if (candidate) {
        for (unsigned i=0; i<word.length; ++i) {
            unsigned char c=word.at(i);
            unsigned start=offset+i;
            if (c=='#' && st==S_CODE && vfs_directive_start(data,start)) ++count;
            st=dfa_apply(dfa_char_trans(c),st);
        }
    }
    for (unsigned step=16; step; step/=2)
        count+=__shfl_down_sync(0xffffffffu,count,step);
    if (!lane) chunk_dcnt[cid]=count;
}

__global__ void k_vfs_dir_emit(
    const char* __restrict__ data, uint32_t n,
    const uint64_t* __restrict__ chunk_dfa_pre,
    const uint32_t* __restrict__ chunk_nl_pre,
    const uint32_t* __restrict__ chunk_dcnt,
    const uint32_t* __restrict__ chunk_doff,
    uint32_t num_chunks,
    VfsDirEntry* __restrict__ out_dirs,
    uint32_t* __restrict__ out_keys)
{
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_chunks || chunk_dcnt[cid] == 0u) return; // Skip ~95% of chunks in 1 instruction!
    uint8_t st = dfa_apply(chunk_dfa_pre[cid], S_CODE);
    vfs_scan_chunk_dirs(data, n, cid, st, chunk_nl_pre[cid], true, chunk_doff[cid], out_dirs, out_keys);
}

__global__ void k_vfs_map_file_dirs(
    const VfsFileEntry* __restrict__ files, uint32_t num_files,
    const uint32_t* __restrict__ dir_keys, uint32_t total_dirs,
    const uint32_t* __restrict__ chunk_nl_pre,
    const char* __restrict__ data,
    uint32_t* __restrict__ file_dir_start,
    uint32_t* __restrict__ file_dir_end,
    uint32_t* __restrict__ file_base_nl)
{
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_files) return;
    uint32_t lo_off = files[fid].data_off;
    uint32_t hi_off = lo_off + files[fid].data_len;

    uint32_t l = 0, r = total_dirs;
    while (l < r) { uint32_t m = (l + r) >> 1; if (dir_keys[m] < lo_off) l = m + 1; else r = m; }
    uint32_t ds = l;
    r = total_dirs;
    while (l < r) { uint32_t m = (l + r) >> 1; if (dir_keys[m] < hi_off) l = m + 1; else r = m; }
    file_dir_start[fid] = ds;
    file_dir_end[fid]   = l;

    uint32_t cid = lo_off / VFS_DFA_CHUNK;
    uint32_t nl = chunk_nl_pre[cid];
    for (uint32_t i = cid * VFS_DFA_CHUNK; i < lo_off; i++) if (data[i] == '\n') nl++;
    file_base_nl[fid] = nl;
}

__global__ void k_vfs_dir_owner(
    const VfsFileEntry* __restrict__ files, uint32_t num_files,
    const uint32_t* __restrict__ dir_keys, uint32_t total_dirs,
    int32_t* __restrict__ dir_owner_fid)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    uint32_t key = dir_keys[did];
    uint32_t l = 0, r = num_files;
    while (l < r) {
        uint32_t m = (l + r) >> 1;
        if (files[m].data_off + files[m].data_len <= key) l = m + 1;
        else r = m;
    }
    int32_t fid = -1;
    if (l < num_files && key >= files[l].data_off && key < files[l].data_off + files[l].data_len) {
        fid = (int32_t)l;
    }
    dir_owner_fid[did] = fid;
}

// Parse one #define line into the shared VfsMacroDef pool (stack-lean, thread-safe!)
__device__ __noinline__ uint32_t vfs_parse_define_shared(
    const char* raw, uint32_t rlen,
    VfsMacroDef* d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* d_params, uint32_t* d_num_params, uint32_t max_params,
    char* d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* d_global_macro_bloom)
{
    // Fast-path: 92% of #defines have no '/' or '\' -> parse directly out of `raw` (ZERO local stack copy!)
    bool need_strip = false;
    for (uint32_t i = 0; i < rlen; i++) {
        char ch = raw[i];
        if (ch == '/' || ch == '\\') { need_strip = true; break; }
    }
    const char* clean = raw;
    uint32_t clen = rlen;
    uint32_t tmp_dtext_off = UINT32_MAX;
    char small_clean[256];
    if (!need_strip) {
        while (clen > 0 && (clean[clen - 1] == ' ' || clean[clen - 1] == '\t' || clean[clen - 1] == '\n' || clean[clen - 1] == '\r')) clen--;
    } else {
        char* dst = small_clean;
        uint32_t dcap = sizeof(small_clean);
        if (rlen + 16 > dcap) {
            uint32_t tmp_off = atomicAdd(d_text_used, rlen + 16);
            if (tmp_off + rlen + 16 <= max_text) {
                dst = d_text + tmp_off;
                dcap = rlen + 16;
                tmp_dtext_off = tmp_off;
            }
        }
        pp_strip_comments_and_splice(raw, rlen, dst, dcap, clen, true);
        clean = dst;
    }

    uint32_t p = 0;
    while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
    if (p >= clen || !is_ident_start_ch((unsigned char)clean[p])) return UINT32_MAX;
    uint32_t ns = p;
    while (p < clen && is_ident_cont_ch((unsigned char)clean[p])) p++;
    uint32_t nlen = p - ns;

    int16_t num_params = -1;
    uint8_t is_variadic = 0, has_named_va = 0;
    int pcnt = 0;
    uint32_t params_txt_bytes = 0;
    uint32_t plist_start = p;

    // Pass A over param list: count params & text bytes with ZERO local stack arrays!
    if (p < clen && clean[p] == '(') {
        num_params = 0;
        p++;
        while (p < clen) {
            while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
            if (p < clen && clean[p] == ')') { p++; break; }
            if (p + 2 < clen && clean[p] == '.' && clean[p+1] == '.' && clean[p+2] == '.') {
                is_variadic = 1; p += 3;
                while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
                if (p < clen && clean[p] == ')') p++;
                break;
            }
            if (p < clen && is_ident_start_ch((unsigned char)clean[p])) {
                uint32_t ps = p;
                while (p < clen && is_ident_cont_ch((unsigned char)clean[p])) p++;
                uint32_t pl = p - ps;
                while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
                if (p + 2 < clen && clean[p] == '.' && clean[p+1] == '.' && clean[p+2] == '.') {
                    is_variadic = 1; has_named_va = 1;
                    if (pcnt < (int)PP_MAX_PARAMS) { params_txt_bytes += pl + 1u; pcnt++; }
                    p += 3;
                    while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
                    if (p < clen && clean[p] == ')') p++;
                    break;
                }
                if (pcnt < (int)PP_MAX_PARAMS) { params_txt_bytes += pl + 1u; pcnt++; num_params++; }
            }
            while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
            if (p < clen && clean[p] == ',') { p++; continue; }
            if (p < clen && clean[p] == ')') { p++; break; }
            break;
        }
    }

    while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
    uint32_t blen = (p < clen) ? (clen - p) : 0;

    uint32_t def_id = atomicAdd(d_num_defs, 1u);
    if (def_id >= max_defs) return UINT32_MAX;

    bool reuse_body = (tmp_dtext_off != UINT32_MAX && blen > 0);
    uint32_t total_txt = (nlen + 1u) + ((blen > 0 && !reuse_body) ? (blen + 1u) : 0u) + params_txt_bytes;
    uint32_t tbase = atomicAdd(d_text_used, total_txt);
    uint32_t tcur = tbase;
    bool txt_ok = (tbase + total_txt <= max_text);

    auto copy_txt = [&](const char* src, uint32_t l) -> uint32_t {
        if (!txt_ok) return 0u;
        uint32_t off = tcur;
        for (uint32_t i = 0; i < l; i++) d_text[off + i] = src[i];
        d_text[off + l] = '\0';
        tcur += l + 1u;
        return off;
    };

    uint64_t nh = fnv1a_hash(clean + ns, nlen);
    VfsMacroDef d{};
    d.name_hash    = nh;
    d.name_off     = copy_txt(clean + ns, nlen);
    d.name_len     = nlen;
    if (reuse_body) {
        d_text[tmp_dtext_off + clen] = '\0';
        d.body_off = tmp_dtext_off + p;
    } else {
        d.body_off = (blen > 0) ? copy_txt(clean + p, blen) : 0u;
    }
    d.body_len     = blen;
    d.num_params   = num_params;
    d.is_variadic  = is_variadic;
    d.has_named_va = has_named_va;
    d.flags        = (num_params < 0 && blen == 0) ? VMD_EMPTY : 0;

    // Pass B over param list (only when pcnt > 0): emit directly into d_params!
    if (pcnt > 0) {
        uint32_t pstart = atomicAdd(d_num_params, (uint32_t)pcnt);
        if (pstart + (uint32_t)pcnt <= max_params) {
            d.param_start = pstart;
            uint32_t q = plist_start + 1u;
            int k = 0;
            while (q < clen && k < pcnt) {
                while (q < clen && (clean[q] == ' ' || clean[q] == '\t')) q++;
                if (q < clen && clean[q] == ')') break;
                if (q + 2 < clen && clean[q] == '.' && clean[q+1] == '.' && clean[q+2] == '.') break;
                if (q < clen && is_ident_start_ch((unsigned char)clean[q])) {
                    uint32_t ps = q;
                    while (q < clen && is_ident_cont_ch((unsigned char)clean[q])) q++;
                    uint32_t pl = q - ps;
                    d_params[pstart + k] = {fnv1a_hash(clean + ps, pl), copy_txt(clean + ps, pl), pl};
                    k++;
                    while (q < clen && (clean[q] == ' ' || clean[q] == '\t')) q++;
                    if (q + 2 < clen && clean[q] == '.' && clean[q+1] == '.' && clean[q+2] == '.') break;
                }
                while (q < clen && (clean[q] == ' ' || clean[q] == '\t')) q++;
                if (q < clen && clean[q] == ',') { q++; continue; }
                break;
            }
        }
    }
    d_defs[def_id] = d;
    bloom_set_atomic(d_global_macro_bloom, PP_GBLOOM_MASK, nh);
    return def_id;
}

// Parallel Pass 0b: Pre-decode EVERY directive across the entire VFS in parallel!
__global__ void k_vfs_predecode_dirs(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    VfsMacroDef* __restrict__ d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* __restrict__ d_params, uint32_t* d_num_params, uint32_t max_params,
    char* __restrict__ d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_global_undef_bloom)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;

    VfsDirEntry& d = d_dirs[did];
    int32_t fid = d_owner_fid[did];
    const char* data = vfs.d_data;
    uint32_t file_end = (fid >= 0) ? (vfs.d_files[fid].data_off + vfs.d_files[fid].data_len) : vfs.data_size;
    uint32_t g_end = (d.global_end > file_end) ? file_end : d.global_end;

    uint32_t dp = d.global_hash + 1;
    while (dp < g_end && (data[dp] == ' ' || data[dp] == '\t')) dp++;
    uint32_t kw_s = dp;
    while (dp < g_end && is_ident_cont_ch((unsigned char)data[dp])) dp++;
    uint32_t kw_l = dp - kw_s;
    uint32_t rest_s = dp, rest_e = g_end;
    if (rest_e > rest_s && data[rest_e - 1] == '\n') rest_e--;
    uint32_t rlen = (rest_e > rest_s) ? (rest_e - rest_s) : 0;

    if (kw_l == 6 && dev_streq_cstr(data + kw_s, 6, "define")) {
        d.kind = DIR_DEFINE;
        uint32_t did_m = vfs_parse_define_shared(
            data + rest_s, rlen,
            d_defs, d_num_defs, max_defs,
            d_params, d_num_params, max_params,
            d_text, d_text_used, max_text,
            d_global_macro_bloom);
        d.macro_def_id = did_m;
        if (did_m != UINT32_MAX) d.arg_hash = d_defs[did_m].name_hash;
    } else if (kw_l == 5 && dev_streq_cstr(data + kw_s, 5, "undef")) {
        d.kind = DIR_UNDEF;
        uint32_t k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        uint32_t ns = k;
        while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
        if (k > ns) {
            d.arg_off  = ns;
            d.arg_len  = k - ns;
            d.arg_hash = fnv1a_hash(data + ns, k - ns);
            bloom_set_atomic(d_global_undef_bloom, PP_UBLOOM_MASK, d.arg_hash);
        }
    } else if (kw_l == 5 && dev_streq_cstr(data + kw_s, 5, "ifdef")) {
        d.kind = DIR_IFDEF;
        uint32_t k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        uint32_t ns = k;
        while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
        if (k > ns) { d.arg_off = ns; d.arg_len = k - ns; d.arg_hash = fnv1a_hash(data + ns, k - ns); }
    } else if (kw_l == 6 && dev_streq_cstr(data + kw_s, 6, "ifndef")) {
        d.kind = DIR_IFNDEF;
        uint32_t k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        uint32_t ns = k;
        while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
        if (k > ns) { d.arg_off = ns; d.arg_len = k - ns; d.arg_hash = fnv1a_hash(data + ns, k - ns); }
    } else if (kw_l == 2 && dev_streq_cstr(data + kw_s, 2, "if")) {
        d.kind = DIR_IF;
        // Fast-fold simple `#if 0`, `#if 1`, `#if defined(X)`, `#if !defined(X)`!
        char cl[256]; uint32_t cln = 0;
        if (rlen < 240) {
            pp_strip_comments_and_splice(data + rest_s, rlen, cl, sizeof(cl), cln);
            uint32_t k = 0; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
            if (cln - k == 1 && cl[k] == '0') { d.kind = DIR_IF_0; return; }
            if (cln - k == 1 && cl[k] == '1') { d.kind = DIR_IF_1; return; }
            bool neg = false;
            if (k < cln && cl[k] == '!') { neg = true; k++; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++; }
            if (cln - k >= 8 && dev_streq_cstr(cl + k, 7, "defined") &&
                !is_ident_cont_ch((unsigned char)cl[k + 7])) {
                k += 7;
                while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                bool par = false;
                if (k < cln && cl[k] == '(') { par = true; k++; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++; }
                uint32_t ns = k;
                while (k < cln && is_ident_cont_ch((unsigned char)cl[k])) k++;
                uint32_t ne = k;
                if (par) { while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++; if (k < cln && cl[k] == ')') k++; }
                while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                if (k == cln && ne > ns) {
                    // Locate exact identifier substring in raw vfs.d_data (if simple)
                    uint32_t rk = rest_s;
                    while (rk + (ne - ns) <= rest_e) {
                        if (dev_streq(data + rk, ne - ns, cl + ns, ne - ns) &&
                            (rk == rest_s || !is_ident_cont_ch((unsigned char)data[rk - 1])) &&
                            (rk + (ne - ns) == rest_e || !is_ident_cont_ch((unsigned char)data[rk + (ne - ns)]))) {
                            d.kind = neg ? DIR_IFNDEF : DIR_IFDEF;
                            d.arg_off  = rk;
                            d.arg_len  = ne - ns;
                            d.arg_hash = fnv1a_hash(data + rk, ne - ns);
                            break;
                        }
                        rk++;
                    }
                }
            }
        }
        if (d.kind == DIR_IF) {
            bool clean_expr = true;
            for (uint32_t q = rest_s; q < rest_e; q++) {
                if (data[q] == '/' || data[q] == '\\') { clean_expr = false; break; }
            }
            d._pad[0] = clean_expr ? 1 : 0;
            d.arg_off = rest_s;
            d.arg_len = rlen;
        }
    } else if (kw_l == 4 && dev_streq_cstr(data + kw_s, 4, "elif")) {
        d.kind = DIR_ELIF;
        bool clean_expr = true;
        for (uint32_t q = rest_s; q < rest_e; q++) {
            if (data[q] == '/' || data[q] == '\\') { clean_expr = false; break; }
        }
        if (clean_expr) {
            uint32_t k = rest_s;
            while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
            uint32_t ke = rest_e;
            while (ke > k && (data[ke - 1] == ' ' || data[ke - 1] == '\t' || data[ke - 1] == '\r')) ke--;
            if (ke - k == 1 && data[k] == '0') { d.kind = DIR_ELIF_0; return; }
            if (ke - k == 1 && data[k] == '1') { d.kind = DIR_ELIF_1; return; }
        }
        d._pad[0] = clean_expr ? 1 : 0;
        d.arg_off = rest_s;
        d.arg_len = rlen;
    } else if (kw_l == 4 && dev_streq_cstr(data + kw_s, 4, "else")) {
        d.kind = DIR_ELSE;
    } else if (kw_l == 5 && dev_streq_cstr(data + kw_s, 5, "endif")) {
        d.kind = DIR_ENDIF;
    } else if ((kw_l == 7 && dev_streq_cstr(data + kw_s, 7, "include")) ||
               (kw_l == 12 && dev_streq_cstr(data + kw_s, 12, "include_next"))) {
        bool is_next = (kw_l == 12);
        d.kind = is_next ? DIR_INCLUDE_NEXT : DIR_INCLUDE;
        char cl[384]; uint32_t cln = 0;
        pp_strip_comments_and_splice(data + rest_s, rlen, cl, sizeof(cl), cln);
        uint32_t k = 0; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
        if (k < cln && (cl[k] == '"' || cl[k] == '<')) {
            bool quoted = (cl[k] == '"');
            char close = quoted ? '"' : '>';
            uint32_t e = k + 1;
            while (e < cln && cl[e] != close) e++;
            if (e > k + 1 && e < cln) {
                d.resolved_fid = vfs_resolve_include(vfs, fid, cl + k + 1, e - (k + 1), quoted, is_next);
            } else {
                d.resolved_fid = -1;
            }
        } else {
            d.resolved_fid = -2; // computed `#include MACRO`
        }
    } else if (kw_l == 6 && dev_streq_cstr(data + kw_s, 6, "pragma")) {
        char cl[128]; uint32_t cln = 0;
        pp_strip_comments_and_splice(data + rest_s, rlen, cl, sizeof(cl), cln);
        uint32_t k = 0; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
        if (cln - k >= 4 && dev_streq_cstr(cl + k, 4, "once")) d.kind = DIR_PRAGMA_ONCE;
        else if (cln - k >= 4 && dev_streq_cstr(cl + k, 4, "pack") &&
                 (cln - k == 4 || !is_ident_cont_ch((unsigned char)cl[k + 4]))) d.kind = DIR_PRAGMA_PACK;
    }
}

// Assign contiguous byte ranges to lanes, then parse one line per lane.
// Pool offsets are atomic, but installation must follow command-line order.
static constexpr unsigned PP_PREDEF_THREADS = 128;
__global__ void k_vfs_parse_predefs(
    const char* __restrict__ d_predefs, uint32_t predefs_len,
    VfsMacroDef* __restrict__ d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* __restrict__ d_params, uint32_t* d_num_params, uint32_t max_params,
    char* __restrict__ d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_predef_ids, uint32_t* d_num_predefs)
{
    using Scan = cub::BlockScan<uint32_t, PP_PREDEF_THREADS>;
    __shared__ Scan::TempStorage scratch;
    __shared__ uint32_t starts[GPUCC_MAX_PREDEFS];
    const uint32_t span = (predefs_len + blockDim.x - 1) / blockDim.x;
    const uint32_t begin = threadIdx.x * span;
    const uint32_t end = min(begin + span, predefs_len);
    uint32_t lines = 0;
    for (uint32_t p = begin; p < end; ++p)
        lines += (p == 0 || d_predefs[p-1] == '\n');
    uint32_t base, total;
    Scan(scratch).ExclusiveSum(lines, base, total);
    // HostVfs emits a trailing newline and checks the line count before upload.
    for (uint32_t p = begin; p < end; ++p)
        if (p == 0 || d_predefs[p-1] == '\n') starts[base++] = p;
    __syncthreads();
    if (!threadIdx.x) *d_num_predefs = total;
    for (uint32_t i = threadIdx.x; i < total; i += blockDim.x) {
        const uint32_t ls = starts[i];
        const uint32_t le = (i+1 < total ? starts[i+1] : predefs_len) - 1;
        uint32_t id = UINT32_MAX;
        if (le - ls > 8 && dev_streq_cstr(d_predefs + ls, 8, "#define ")) {
            id = vfs_parse_define_shared(
                d_predefs + ls + 8, le - ls - 8,
                d_defs, d_num_defs, max_defs,
                d_params, d_num_params, max_params,
                d_text, d_text_used, max_text,
                d_global_macro_bloom);
        }
        d_predef_ids[i] = id;
    }
}

// Classify VMD_SIMPLE_LIT, VMD_HAS_HASH, VMD_FUNC_NO_RESCAN, VMD_FUNC_CONST, VMD_PASTE_SUFFIX + heavy macro Bloom + VfsNrSeg templates!
__global__ void k_vfs_classify_macros(
    VfsMacroDef* __restrict__ d_defs, uint32_t num_defs,
    const VfsMacroParam* __restrict__ d_params,
    const char* __restrict__ d_text,
    const uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_heavy_bloom,
    VfsNrSeg* __restrict__ d_nr_segs = nullptr,
    uint32_t* __restrict__ d_num_nr_segs = nullptr,
    uint32_t max_nr_segs = 0u,
    uint32_t* __restrict__ d_sheavy_bloom = nullptr)
{
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= num_defs) return;
    VfsMacroDef& m = d_defs[id];
    if (m.body_len == 0) {
        if (m.num_params >= 0) m.flags |= VMD_FUNC_NO_RESCAN | VMD_FUNC_CONST;
        return;
    }
    const char* b = d_text + m.body_off;
    uint32_t bl = m.body_len;
    bool has_hash = false;
    bool simple = (m.num_params < 0);
    bool func_nr = (m.num_params >= 0);
    bool uses_param = false;
    bool is_repeater = false;
    uint64_t call_h[4] = {0, 0, 0, 0};
    int n_call_h = 0;
    int tot_p = (m.num_params >= 0) ? (m.num_params + (m.has_named_va ? 1 : 0)) : 0;

    uint32_t i = 0;
    while (i < bl) {
        if (!simple && !func_nr && bl >= 384u) {
            if (!has_hash) {
                while (i < bl) {
                    if (b[i] == '#') { has_hash = true; break; }
                    i++;
                }
            }
            break;
        }
        unsigned char c = (unsigned char)b[i];
        if (c == '#') { has_hash = true; simple = false; func_nr = false; i++; continue; }
        if (c == '\\' || (c == '/' && i + 1 < bl && (b[i+1] == '/' || b[i+1] == '*'))) {
            simple = false; func_nr = false; i++; continue;
        }
        if (c == '"' || c == '\'') {
            char q = (char)c; i++;
            while (i < bl && b[i] != q) { if (b[i] == '\\' && i + 1 < bl) i += 2; else i++; }
            if (i < bl) i++;
            continue;
        }
        if (is_digit_ch(c)) {
            bool hex = (c == '0' && i + 1 < bl && (b[i + 1] == 'x' || b[i + 1] == 'X'));
            i++;
            while (i < bl) {
                unsigned char nc = (unsigned char)b[i];
                if (is_ident_cont_ch(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        i++;
                        if (i < bl && (b[i] == '+' || b[i] == '-')) i++;
                        continue;
                    }
                    i++;
                } else break;
            }
            continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t h = 14695981039346656037ULL;
            h ^= c; h *= 1099511628211ULL;
            uint32_t j = i + 1;
            while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                h ^= (unsigned char)b[j++]; h *= 1099511628211ULL;
            }
            uint32_t ilen = j - i;
            bool is_spec = pp_is_special_builtin(b + i, ilen);
            bool in_gb = bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, h);
            if (simple && (is_spec || in_gb)) {
                simple = false;
            }
            if (m.num_params >= 0) {
                bool is_param = false;
                if (func_nr || !is_repeater) {
                    is_param = (m.is_variadic && !m.has_named_va && ilen == 11 && dev_streq_cstr(b + i, 11, "__VA_ARGS__"));
                    for (int k = 0; !is_param && k < tot_p; k++) {
                        const VfsMacroParam& pr = d_params[m.param_start + k];
                        if (pr.hash == h && pr.len == ilen && dev_streq(d_text + pr.off, pr.len, b + i, ilen)) {
                            is_param = true;
                        }
                    }
                }
                if (is_param) {
                    uses_param = true;
                    uint32_t q = j;
                    while (q < bl && (b[q] == ' ' || b[q] == '\t')) q++;
                    if (q < bl && b[q] == '(') func_nr = false;
                } else {
                    if (is_spec || in_gb) {
                        func_nr = false;
                        // Detect multiplicative/repeater macros (e.g. CORE4 -> 2x CORE2, LUT8 -> 2x LUT4, UNI -> 3x FIELD_PREP)!
                        if (!is_repeater && in_gb) {
                            uint32_t q = j;
                            while (q < bl && (b[q] == ' ' || b[q] == '\t')) q++;
                            if (q < bl && b[q] == '(') {
                                bool seen = false;
                                for (int k = 0; k < n_call_h; k++) if (call_h[k] == h) { seen = true; break; }
                                if (seen) is_repeater = true;
                                else if (n_call_h < 4) call_h[n_call_h++] = h;
                            }
                        }
                    }
                }
            }
            i = j; continue;
        }
        i++;
    }
    if (simple) {
        m.flags |= VMD_SIMPLE_LIT;
        // Detect trimmed literal "1" for Linux kconfig IS_ENABLED/IS_BUILTIN fast-path
        {
            uint32_t bs = 0, be = bl;
            while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
            while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
            if (be - bs == 1u && b[bs] == '1') m.extra_flags |= VMDX_IS_LIT_ONE;
        }
        // Pre-parse single (optionally parenthesized) integer literal -> VMD_SIMPLE_INT + simple_int_val!
        PpIfVal sv{0, false};
        if (pp_parse_simple_int_lit(b, bl, sv)) {
            m.flags |= VMD_SIMPLE_INT;
            m.simple_int_val = sv.val;
            if (sv.is_u) m.extra_flags |= VMDX_INT_UNSIGNED;
        }
    }
    if (has_hash) m.flags |= VMD_HAS_HASH;
    if (m.num_params < 0 && !simple && !has_hash && bl > 0) {
        uint32_t bs = 0, be = bl;
        while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
        while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
        if (bs < be && is_ident_start_ch((unsigned char)b[bs])) {
            uint32_t q = bs + 1u;
            while (q < be && is_ident_cont_ch((unsigned char)b[q])) q++;
            if (q == be) m.extra_flags |= VMDX_SINGLE_IDENT;
        }
    }
    if (func_nr) {
        m.flags |= VMD_FUNC_NO_RESCAN;
        if (!uses_param) {
            m.flags |= VMD_FUNC_CONST;
            PpIfVal sv{0, false};
            if (pp_parse_simple_int_lit(b, bl, sv)) {
                m.simple_int_val = sv.val;
                m.extra_flags |= VMDX_FUNC_CONST_INT;
                if (sv.is_u) m.extra_flags |= VMDX_INT_UNSIGNED;
            }
        } else if (!m.is_variadic && m.num_params >= 1 && m.num_params <= 8 && bl >= 1u && bl <= 1024u) {
            // Detect VMDX_PAREN_ARG: trimmed body is literally `param_k` or `(param_k)` (e.g. AV_LE2NEC(s, x) -> (x)!)
            if (bl < 64u) {
                uint32_t ps = 0, pe = bl;
                while (ps < pe && is_space_ch((unsigned char)b[ps])) ps++;
                while (pe > ps && is_space_ch((unsigned char)b[pe - 1])) pe--;
                bool has_par = false;
                if (pe - ps >= 3u && b[ps] == '(' && b[pe - 1] == ')') {
                    has_par = true; ps++; pe--;
                    while (ps < pe && is_space_ch((unsigned char)b[ps])) ps++;
                    while (pe > ps && is_space_ch((unsigned char)b[pe - 1])) pe--;
                }
                if (ps < pe && is_ident_start_ch((unsigned char)b[ps])) {
                    uint32_t q = ps + 1u;
                    while (q < pe && is_ident_cont_ch((unsigned char)b[q])) q++;
                    if (q == pe) {
                        uint32_t il = pe - ps;
                        uint64_t ih = fnv1a_hash(b + ps, il);
                        for (int k = 0; k < tot_p; k++) {
                            const VfsMacroParam& pr = d_params[m.param_start + k];
                            if (pr.hash == ih && pr.len == il && dev_streq(d_text + pr.off, pr.len, b + ps, il)) {
                                m.extra_flags |= VMDX_PAREN_ARG;
                                m.paste_sfx_off = (uint8_t)k;
                                m.paste_sfx_len = has_par ? 1u : 0u;
                                break;
                            }
                        }
                    }
                }
            }
            if (d_nr_segs && d_num_nr_segs && bl >= 3u) {
            // Pre-compile literal+param template segments so Pass 2 expands xda_le/xda_be/ENTRY in bulk 4B puts!
            VfsNrSeg segs[48];
            uint32_t nsegs = 0;
            uint32_t lit_s = 0;
            uint32_t p = 0;
            bool ok_seg = true;
            while (p < bl) {
                unsigned char c = (unsigned char)b[p];
                if (c == '"' || c == '\'') {
                    char q = (char)c; p++;
                    while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                    if (p < bl) p++;
                    continue;
                }
                if (is_digit_ch(c)) {
                    bool hex = (c == '0' && p + 1 < bl && (b[p + 1] == 'x' || b[p + 1] == 'X'));
                    p++;
                    while (p < bl) {
                        unsigned char nc = (unsigned char)b[p];
                        if (is_ident_cont_ch(nc) || nc == '.') {
                            if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                                p++;
                                if (p < bl && (b[p] == '+' || b[p] == '-')) p++;
                                continue;
                            }
                            p++;
                        } else break;
                    }
                    continue;
                }
                if (is_ident_start_ch(c)) {
                    uint64_t h = 14695981039346656037ULL;
                    h ^= c; h *= 1099511628211ULL;
                    uint32_t j = p + 1;
                    while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                        h ^= (unsigned char)b[j++]; h *= 1099511628211ULL;
                    }
                    uint32_t ilen = j - p;
                    int pidx = -1;
                    for (int k = 0; k < tot_p; k++) {
                        const VfsMacroParam& pr = d_params[m.param_start + k];
                        if (pr.hash == h && pr.len == ilen && dev_streq(d_text + pr.off, pr.len, b + p, ilen)) {
                            pidx = k; break;
                        }
                    }
                    if (pidx >= 0) {
                        if (nsegs >= 47u) { ok_seg = false; break; }
                        segs[nsegs++] = {(uint16_t)lit_s, (uint16_t)(p - lit_s), (int16_t)pidx, 0u};
                        lit_s = j;
                    }
                    p = j; continue;
                }
                p++;
            }
            if (ok_seg && nsegs > 0) {
                if (lit_s < bl) segs[nsegs++] = {(uint16_t)lit_s, (uint16_t)(bl - lit_s), (int16_t)-1, 0u};
                uint32_t soff = atomicAdd(d_num_nr_segs, nsegs);
                if (soff + nsegs <= max_nr_segs) {
                    for (uint32_t s = 0; s < nsegs; s++) d_nr_segs[soff + s] = segs[s];
                    m.nr_seg_off = soff;
                    m.nr_seg_cnt = (uint16_t)nsegs;
                }
            }
            }
        }
    }
    if (d_heavy_bloom && (is_repeater ||
                          (m.num_params >= 0 && !func_nr && bl >= 140u) ||
                          (m.num_params >= 5 && !func_nr && bl >= 48u) ||
                          (m.num_params >= 0 && bl >= 384u) ||
                          (m.num_params < 0 && !simple && bl >= 384u))) {
        bloom_set_atomic(d_heavy_bloom, PP_HBLOOM_MASK, m.name_hash);
    }
    if (d_sheavy_bloom && ((m.num_params >= 3 && !func_nr && bl >= 380u) ||
                           (m.num_params >= 0 && !func_nr && bl >= 512u) ||
                           (m.num_params < 0 && !simple && bl >= 1024u))) {
        bloom_set_atomic(d_sheavy_bloom, PP_HBLOOM_MASK, m.name_hash);
    }

    // Detect VMDX_SIMPLE_PASTE: 1-param template with single `PFX##P` or `P##SFX` and ZERO other macros/params!
    // (Crushes FFmpeg mov_chan.c `ID(_0) {.id = c_##_0}` & Linux `X86_FEATURE_##x` / `CONFIG_##x`!)
    if (has_hash && m.num_params == 1 && !m.is_variadic && bl > 2u && bl < 128u && m.nr_seg_cnt == 0u) {
        const VfsMacroParam& pr = d_params[m.param_start];
        int hh_cnt = 0;
        uint32_t hh_pos = 0u;
        bool bad_sp = false;
        for (uint32_t p = 0; p < bl && !bad_sp; ) {
            unsigned char ch = (unsigned char)b[p];
            if (ch == '"' || ch == '\'') {
                char q = (char)ch; p++;
                while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                if (p < bl) p++;
                continue;
            }
            if (ch == '\\' || (ch == '/' && p + 1 < bl && (b[p + 1] == '/' || b[p + 1] == '*'))) {
                bad_sp = true; break;
            }
            if (ch == '#') {
                if (p + 1 < bl && b[p + 1] == '#') {
                    hh_pos = p; hh_cnt++; p += 2;
                    if (hh_cnt > 1) { bad_sp = true; break; }
                    continue;
                }
                bad_sp = true; break;
            }
            p++;
        }
        if (!bad_sp && hh_cnt == 1) {
            uint32_t le = hh_pos;
            while (le > 0 && (b[le - 1] == ' ' || b[le - 1] == '\t')) le--;
            uint32_t ls = le;
            while (ls > 0 && is_ident_cont_ch((unsigned char)b[ls - 1])) ls--;
            uint32_t rs = hh_pos + 2u;
            while (rs < bl && (b[rs] == ' ' || b[rs] == '\t')) rs++;
            uint32_t re = rs;
            while (re < bl && is_ident_cont_ch((unsigned char)b[re])) re++;
            uint32_t ll = le - ls, rl = re - rs;
            bool l_is_p = (ll == pr.len && dev_streq(d_text + pr.off, pr.len, b + ls, ll));
            bool r_is_p = (rl == pr.len && dev_streq(d_text + pr.off, pr.len, b + rs, rl));
            if ((l_is_p ^ r_is_p) && ll > 0 && rl > 0 && (r_is_p ? is_ident_start_ch((unsigned char)b[ls]) : true)) {
                // Verify NO other identifiers in body are param_0, special builtins, or global macros!
                bool ok_rest = true;
                for (uint32_t p = 0; p < bl && ok_rest; ) {
                    if (p == ls) { p = re; continue; }
                    unsigned char ch = (unsigned char)b[p];
                    if (ch == '"' || ch == '\'') {
                        char q = (char)ch; p++;
                        while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                        if (p < bl) p++;
                        continue;
                    }
                    if (is_digit_ch(ch)) {
                        p++;
                        while (p < bl && (is_ident_cont_ch((unsigned char)b[p]) || b[p] == '.')) p++;
                        continue;
                    }
                    if (is_ident_start_ch(ch)) {
                        uint64_t ih = 14695981039346656037ULL;
                        ih ^= ch; ih *= 1099511628211ULL;
                        uint32_t j = p + 1u;
                        while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                            ih ^= (unsigned char)b[j++]; ih *= 1099511628211ULL;
                        }
                        uint32_t il = j - p;
                        if ((il == pr.len && ih == pr.hash && dev_streq(d_text + pr.off, pr.len, b + p, il)) ||
                            pp_is_special_builtin(b + p, il) ||
                            bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, ih)) {
                            ok_rest = false; break;
                        }
                        p = j; continue;
                    }
                    p++;
                }
                if (ok_rest) {
                    uint32_t pre_len  = r_is_p ? le : ls;
                    uint32_t post_off = r_is_p ? re : rs;
                    uint32_t tok_off  = r_is_p ? ls : re;
                    uint32_t is_pfx   = r_is_p ? 1u : 0u;
                    m.extra_flags |= VMDX_SIMPLE_PASTE;
                    m.nr_seg_off = pre_len | (post_off << 8) | (tok_off << 16) | (is_pfx << 24);
                }
            }
        }
    }

    // Detect 1-param `P ## SFX` (UINT64_C) AND `PFX ## P` (__GLIBC_USE) + kconfig/glibc #if fast-eval tags!
    if (has_hash && m.num_params == 1 && !m.is_variadic && bl < 200u) {
        uint32_t p = 0;
        while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
        uint32_t ns = p;
        while (p < bl && is_ident_cont_ch((unsigned char)b[p])) p++;
        uint32_t nl = p - ns;
        const VfsMacroParam& pr = d_params[m.param_start];
        while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
        if (p + 1 < bl && b[p] == '#' && b[p + 1] == '#') {
            p += 2;
            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
            uint32_t ss = p;
            while (p < bl && is_ident_cont_ch((unsigned char)b[p])) p++;
            uint32_t sl = p - ss;
            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
            if (p == bl) {
                if (nl == pr.len && dev_streq(d_text + pr.off, pr.len, b + ns, nl) && sl > 0 && sl < 64u && ss < 255u) {
                    m.flags |= VMD_PASTE_SUFFIX;
                    m.paste_sfx_off = (uint8_t)ss;
                    m.paste_sfx_len = (uint8_t)sl;
                } else if (sl == pr.len && dev_streq(d_text + pr.off, pr.len, b + ss, sl) && nl > 0 && nl < 64u && ns < 255u) {
                    m.if_kind = IFK_PREFIX_PASTE;
                    m.paste_sfx_off = (uint8_t)ns;
                    m.paste_sfx_len = (uint8_t)nl;
                }
            }
        }
    }
    // Tag exact Linux kconfig.h & glibc features.h #if macros (100% body-verified!)
    if (m.if_kind == IFK_NONE && m.num_params == 1 && !m.is_variadic) {
        const char* nm = d_text + m.name_off;
        if (m.name_len == 10 && dev_streq_cstr(nm, 10, "IS_ENABLED") &&
            bl == 43 && dev_streq_cstr(b, 43, "__or(IS_BUILTIN(option), IS_MODULE(option))")) {
            m.if_kind = IFK_IS_ENABLED;
        } else if (m.name_len == 10 && dev_streq_cstr(nm, 10, "IS_BUILTIN") &&
                   bl == 20 && dev_streq_cstr(b, 20, "__is_defined(option)")) {
            m.if_kind = IFK_IS_BUILTIN;
        } else if (m.name_len == 9 && dev_streq_cstr(nm, 9, "IS_MODULE") &&
                   bl == 29 && dev_streq_cstr(b, 29, "__is_defined(option##_MODULE)")) {
            m.if_kind = IFK_IS_MODULE;
        } else if (m.name_len == 12 && dev_streq_cstr(nm, 12, "IS_REACHABLE") &&
                   bl >= 60 && dev_streq_cstr(b, 24, "__or(IS_BUILTIN(option),") &&
                   dev_streq_cstr(b + bl - 22, 22, "__is_defined(MODULE)))")) {
            m.if_kind = IFK_IS_REACHABLE;
        }
    } else if (m.if_kind == IFK_NONE && m.num_params == 2 && !m.is_variadic &&
               m.name_len == 13 && dev_streq_cstr(d_text + m.name_off, 13, "__GNUC_PREREQ")) {
        uint32_t bs = 0, be = bl;
        while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
        while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
        if (be - bs == 60 && dev_streq_cstr(b + bs, 60, "((__GNUC__ << 16) + __GNUC_MINOR__ >= ((maj) << 16) + (min))")) {
            m.if_kind = IFK_GNUC_PREREQ;
        }
    }

    // Detect VMD_CALL_WRAPPER: function-like macro whose entire body is strictly `CALLEE(...)`
    // (collapses BUILD_BUG_ON -> BUILD_BUG_ON_MSG -> compiletime_assert -> _compiletime_assert -> __compiletime_assert!)
    if (m.num_params >= 0 && bl < 512u && !(m.flags & (VMD_FUNC_CONST | VMD_PASTE_SUFFIX)) && m.if_kind != IFK_PREFIX_PASTE) {
        uint32_t p = 0;
        while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
        if (p < bl && p < 255u && is_ident_start_ch((unsigned char)b[p])) {
            uint32_t cs = p;
            uint64_t ch = 14695981039346656037ULL;
            while (p < bl && is_ident_cont_ch((unsigned char)b[p])) {
                ch ^= (unsigned char)b[p++]; ch *= 1099511628211ULL;
            }
            uint32_t cl = p - cs;
            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
            if (cl > 0 && cl < 64u && p < bl && b[p] == '(' &&
                ch != m.name_hash && bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, ch)) {
                bool is_p = (m.is_variadic && !m.has_named_va && cl == 11 && dev_streq_cstr(b + cs, 11, "__VA_ARGS__"));
                for (int k = 0; !is_p && k < tot_p; k++) {
                    const VfsMacroParam& pr = d_params[m.param_start + k];
                    if (pr.hash == ch && pr.len == cl && dev_streq(d_text + pr.off, pr.len, b + cs, cl)) is_p = true;
                }
                if (!is_p) {
                    int pd = 1;
                    p++;
                    uint32_t a0_start = p;
                    while (p < bl && pd > 0) {
                        char ac = b[p];
                        if (ac == '"' || ac == '\'') {
                            char q = ac; p++;
                            while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                            if (p < bl) p++; continue;
                        }
                        if (ac == '(') pd++;
                        else if (ac == ')') pd--;
                        p++;
                    }
                    if (pd == 0) {
                        uint32_t a_end = p - 1u;
                        while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
                        if (p == bl) {
                            m.flags |= VMD_CALL_WRAPPER;
                            m.paste_sfx_off = (uint8_t)cs;
                            m.paste_sfx_len = (uint8_t)cl;
                            // For 1-param wrappers (e.g. AV_LE2NE64C(x) -> AV_LE2NEC(64, x)), check if arg K is literally p0!
                            if (m.num_params == 1 && !m.is_variadic && !has_hash) {
                                const VfsMacroParam& p0 = d_params[m.param_start];
                                uint32_t ap = a0_start;
                                int aidx = 0, apd = 0;
                                uint32_t cur_s = ap;
                                while (ap <= a_end) {
                                    bool at_end = (ap == a_end);
                                    char ac = at_end ? ',' : b[ap];
                                    if (!at_end && ac == '(') { apd++; ap++; continue; }
                                    if (!at_end && ac == ')') { apd--; ap++; continue; }
                                    if (ac == ',' && apd == 0) {
                                        uint32_t ts = cur_s, te = ap;
                                        while (ts < te && is_space_ch((unsigned char)b[ts])) ts++;
                                        while (te > ts && is_space_ch((unsigned char)b[te - 1])) te--;
                                        if (te - ts == p0.len && dev_streq(d_text + p0.off, p0.len, b + ts, p0.len)) {
                                            if (aidx < 8) m._pad_vmd = (uint8_t)(aidx + 1);
                                            break;
                                        }
                                        aidx++;
                                        cur_s = ap + 1u;
                                    }
                                    ap++;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// Propagate heavy-macro Bloom 1 hop (catches wrappers like raw_cpu_inc -> raw_cpu_add -> percpu_add_op!)
__global__ void k_vfs_propagate_heavy_macros(
    const VfsMacroDef* __restrict__ d_defs, uint32_t num_defs,
    const char* __restrict__ d_text,
    const uint32_t* __restrict__ d_hbloom_in,
    uint32_t* __restrict__ d_hbloom_out)
{
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= num_defs) return;
    const VfsMacroDef& m = d_defs[id];
    if (m.body_len == 0 || (m.flags & (VMD_EMPTY | VMD_SIMPLE_LIT | VMD_FUNC_NO_RESCAN))) return;
    if (m.num_params < 0 && m.body_len < 48u) return;
    if (bloom_test_ldg(d_hbloom_in, PP_HBLOOM_MASK, m.name_hash)) return;
    const char* b = d_text + m.body_off;
    uint32_t bl = m.body_len;
    uint32_t i = 0;
    while (i < bl) {
        unsigned char c = (unsigned char)b[i];
        if (c == '"' || c == '\'') {
            char q = (char)c; i++;
            while (i < bl && b[i] != q) { if (b[i] == '\\' && i + 1 < bl) i += 2; else i++; }
            if (i < bl) i++; continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t h = 14695981039346656037ULL;
            h ^= c; h *= 1099511628211ULL;
            uint32_t j = i + 1;
            while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                h ^= (unsigned char)b[j++]; h *= 1099511628211ULL;
            }
            if (bloom_test_ldg(d_hbloom_in, PP_HBLOOM_MASK, h)) {
                bloom_set_atomic(d_hbloom_out, PP_HBLOOM_MASK, m.name_hash);
                return;
            }
            i = j; continue;
        }
        i++;
    }
}

// Parallel 1-thread-per-directive gap classifier (fast even on 9MB single-file sqlite3.c!)
__global__ void k_vfs_classify_gaps(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_global_macro_bloom,
    const uint32_t* __restrict__ d_heavy_bloom)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;

    const char* data = vfs.d_data;
    uint32_t ds = d_fdir_s[fid];
    uint32_t gs = (did == ds) ? vfs.d_files[fid].data_off : d_dirs[did - 1].global_end;
    uint32_t ge = d_dirs[did].global_start;
    uint8_t gf = 0;
    uint32_t glen = (ge > gs) ? (ge - gs) : 0u;
    if (glen == 0) {
        gf = GAP_WS_ONLY | GAP_RAW_COPY_SAFE;
    } else if (glen <= 4096u) {
        bool ws_only = true;
        bool raw_safe = true;
        bool has_heavy = false;
        int  pbal = 0;
        uint32_t p = gs;
        while (p < ge) {
            unsigned char c = (unsigned char)data[p];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { p++; continue; }
            if (c == '/' && p + 1 < ge && data[p+1] == '/') {
                raw_safe = false; p += 2;
                while (p < ge && data[p] != '\n') p++;
                continue;
            }
            if (c == '/' && p + 1 < ge && data[p+1] == '*') {
                raw_safe = false; p += 2;
                while (p + 1 < ge && !(data[p] == '*' && data[p+1] == '/')) p++;
                if (p + 1 < ge) p += 2;
                continue;
            }
            ws_only = false;
            if (c == '(') { pbal++; p++; continue; }
            if (c == ')') { if (pbal > 0) pbal--; p++; continue; }
            if (c == '\\' && p + 1 < ge && data[p+1] == '\n') { raw_safe = false; p += 2; continue; }
            if (c == '"' || c == '\'') {
                char q = (char)c; p++;
                while (p < ge && data[p] != q) {
                    if (data[p] == '\\' && p + 1 < ge) {
                        if (data[p+1] == '\n') raw_safe = false;
                        p += 2;
                    } else p++;
                }
                if (p < ge) p++;
                continue;
            }
            if ((raw_safe || !has_heavy) && is_ident_start_ch(c)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= c; h *= 1099511628211ULL;
                uint32_t j = p + 1;
                while (j < ge && is_ident_cont_ch((unsigned char)data[j])) {
                    h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                }
                if (raw_safe && (pp_is_special_builtin(data + p, j - p) ||
                                 bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, h))) {
                    raw_safe = false;
                }
                if (!has_heavy && d_heavy_bloom && bloom_test_ldg(d_heavy_bloom, PP_HBLOOM_MASK, h)) {
                    has_heavy = true;
                }
                p = j; continue;
            }
            p++;
        }
        if (ws_only) gf |= GAP_WS_ONLY;
        if (raw_safe) gf |= GAP_RAW_COPY_SAFE;
        if (pbal > 0) {
            gf |= GAP_UNBAL_OPEN_PAREN;
            uint8_t cl = (pbal < 15) ? (uint8_t)pbal : (uint8_t)15u;
            gf |= (uint8_t)(cl << 4);
        }
        if (has_heavy) gf |= GAP_HAS_HEAVY;
    } else if (glen <= 8192u) {
        uint8_t dk = d_dirs[did].kind;
        bool is_cond = (dk >= DIR_IFDEF && dk <= DIR_ENDIF) || dk == DIR_ELIF_0 || dk == DIR_ELIF_1;
        if (is_cond) {
            int pbal = 0;
            uint32_t p = gs;
            while (p < ge) {
                unsigned char c = (unsigned char)data[p];
                if (c == '(') { pbal++; p++; continue; }
                if (c == ')') { if (pbal > 0) pbal--; p++; continue; }
                if (c == '/' && p + 1 < ge && data[p+1] == '/') {
                    p += 2; while (p < ge && data[p] != '\n') p++; continue;
                }
                if (c == '/' && p + 1 < ge && data[p+1] == '*') {
                    p += 2; while (p + 1 < ge && !(data[p] == '*' && data[p+1] == '/')) p++;
                    if (p + 1 < ge) p += 2; continue;
                }
                if (c == '"' || c == '\'') {
                    char q = (char)c; p++;
                    while (p < ge && data[p] != q) { if (data[p] == '\\' && p + 1 < ge) p += 2; else p++; }
                    if (p < ge) p++; continue;
                }
                p++;
            }
            if (pbal > 0) {
                gf |= GAP_UNBAL_OPEN_PAREN;
                uint8_t cl = (pbal < 15) ? (uint8_t)pbal : (uint8_t)15u;
                gf |= (uint8_t)(cl << 4);
            }
        }
    }
    d_dirs[did].gap_flags = gf;
}

// Per-file kernel: link O(1) #if/#elif/#else/#endif jump targets + detect pure include guards!
__global__ void k_vfs_link_if_and_guards(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_global_undef_bloom,
    uint8_t* __restrict__ d_file_pure_guard)
{
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= vfs.num_files) return;

    uint32_t ds = d_fdir_s[fid];
    uint32_t de = d_fdir_e[fid];
    const VfsFileEntry& f = vfs.d_files[fid];
    const char* data = vfs.d_data;

    // 1. Link #if/#ifdef/#ifndef -> matching #elif/#else/#endif
    uint32_t stk_open[PP_MAX_IF_DEPTH];
    uint32_t stk_prev[PP_MAX_IF_DEPTH];
    int sp = 0;

    for (uint32_t i = ds; i < de; i++) {
        uint8_t k = d_dirs[i].kind;
        if (k < DIR_IFDEF || k == DIR_PRAGMA_ONCE || k == DIR_PRAGMA_PACK) continue; // Skip #define/#undef/#include/#pragma (~80% of dirs!)
        d_dirs[i].alt_dir_idx   = de;
        d_dirs[i].endif_dir_idx = de;
        if (k == DIR_IF || k == DIR_IF_0 || k == DIR_IF_1 || k == DIR_IFDEF || k == DIR_IFNDEF) {
            if (sp < (int)PP_MAX_IF_DEPTH) {
                stk_open[sp] = i;
                stk_prev[sp] = i;
                sp++;
            }
        } else if (k == DIR_ELIF || k == DIR_ELIF_0 || k == DIR_ELIF_1 || k == DIR_ELSE) {
            if (sp > 0) {
                uint32_t prev = stk_prev[sp - 1];
                d_dirs[prev].alt_dir_idx = i;
                stk_prev[sp - 1] = i;
            }
        } else if (k == DIR_ENDIF) {
            if (sp > 0) {
                sp--;
                uint32_t prev = stk_prev[sp];
                d_dirs[prev].alt_dir_idx = i;
                uint32_t cur = stk_open[sp];
                int guard = 0;
                while (cur < i && guard++ < 256) {
                    d_dirs[cur].endif_dir_idx = i;
                    uint32_t nx = d_dirs[cur].alt_dir_idx;
                    if (nx <= cur || nx >= i) break;
                    cur = nx;
                }
            }
        }
    }

    // 2. Detect pure whole-file include guards (promotable to 1-bit SMEM bitset in Pass 1 + d_dir_cache!)
    uint8_t pure = 0;
    if (de > ds && d_dirs[ds].kind == DIR_PRAGMA_ONCE && (d_dirs[ds].gap_flags & GAP_WS_ONLY)) {
        pure = 1;
    } else if (de > ds + 1 && d_dirs[ds].kind == DIR_IFNDEF && d_dirs[ds].endif_dir_idx == de - 1 &&
        (d_dirs[ds].gap_flags & GAP_WS_ONLY)) {
        bool trail_ws = true;
        uint32_t p = d_dirs[de - 1].global_end;
        uint32_t fend = f.data_off + f.data_len;
        while (p < fend) {
            unsigned char c = (unsigned char)data[p];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { p++; continue; }
            if (c == '/' && p + 1 < fend && data[p+1] == '/') { while (p < fend && data[p] != '\n') p++; continue; }
            if (c == '/' && p + 1 < fend && data[p+1] == '*') {
                p += 2; while (p + 1 < fend && !(data[p] == '*' && data[p+1] == '/')) p++;
                if (p + 1 < fend) p += 2; continue;
            }
            trail_ws = false; break;
        }
        if (trail_ws && d_dirs[ds].arg_hash != 0 &&
            !bloom_test(d_global_undef_bloom, PP_UBLOOM_MASK, d_dirs[ds].arg_hash)) {
            pure = 1;
        }
    }
    d_file_pure_guard[fid] = pure;
}

// ============================================================
// Pass 1: Persistent Work-Stealing O(1) Directive-Jumping Skeleton
// ============================================================
struct PpIncFrame {
    int32_t  file_id;
    uint32_t data_off;
    uint32_t len;
    uint32_t pos;
    uint32_t line;
    uint32_t dir_idx;
    uint32_t dir_end;
    uint32_t base_nl;
    uint32_t act_idx; // non-zero act_end => ftlc-style Pass-1 header replay frame!
    uint32_t act_end;
};

__device__ __noinline__ void pp_eval_and_record_if_fb(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs,
    int32_t file_id, uint32_t line_no,
    const char* expr, uint32_t expr_len, PpScratch& scr,
    PpIfFbCache iffb, uint32_t dir_idx, int64_t res_val)
{
    if (!iffb.state || !iffb.global_bloom) return;
    // 2-way associative per-directive cache (handles directives evaluated under 2 macro contexts!)
    uint32_t slot = UINT32_MAX;
    for (uint32_t w = 0; w < 2u; w++) {
        uint32_t s = dir_idx * 2u + w;
        uint32_t stv = ld_acquire_u32(iffb.state + s);
        if (stv == 0u) {
            if (atomicCAS(iffb.state + s, 0u, 1u) == 0u) { slot = s; break; }
        }
    }
    if (slot == UINT32_MAX) return;
    uint32_t smark = scr.mark();
    uint32_t lcap = 0, ecap = 0;
    char* lptr = scr.alloc((uint32_t)((sizeof(PpDepLog) + 7u) & ~7u), lcap);
    char* exp_buf = scr.alloc(4096u, ecap);
    if (lcap < sizeof(PpDepLog) || ecap < 64u) {
        scr.restore(smark);
        st_release_u32(iffb.state + slot, 3u);
        return;
    }
    PpDepLog* dlog = (PpDepLog*)lptr;
    dlog->reset();
    PpOutBuf out{exp_buf, ecap - 1u, 0, false};
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, dlog, iffb.global_bloom, nullptr, nullptr, file_id, st.epoch, true, false, nullptr, nullptr, nullptr, 9999, {}};
    pp_expand_buffer<false>(ectx, line_no, expr, expr_len, out, nullptr, 0, 0);
    bool ok = (!out.overflow && !dlog->overflow && !ectx.used_dynamic_builtin && dlog->cnt <= PP_MAX_CACHE_DEPS);
    if (ok) {
        uint32_t doff = (dlog->cnt > 0) ? atomicAdd(iffb.dep_bump, dlog->cnt) : 0u;
        if (doff + dlog->cnt <= iffb.deps_cap) {
            for (uint32_t k = 0; k < dlog->cnt; k++) {
                iffb.deps[doff + k] = {dlog->hash[k], dlog->def_id[k], 0u};
            }
            iffb.meta[slot] = {doff, (uint16_t)dlog->cnt, (uint8_t)(res_val != 0 ? 1 : 0), 0u};
            __threadfence();
            st_release_u32(iffb.state + slot, 2u);
        } else {
            st_release_u32(iffb.state + slot, 3u);
        }
    } else {
        st_release_u32(iffb.state + slot, 3u);
    }
    scr.restore(smark);
}

__device__ __noinline__ bool pp_verify_dep_list_serial(
    const PpTuState& st, const PpVfsShared& sh,
    const HdrCacheDep* deps, uint32_t d0, uint32_t dc)
{
    for (uint32_t k = 0; k < dc; k++) {
        HdrCacheDep dep = deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) {
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
                uint16_t tag = (uint16_t)(dep.hash >> 32);
                while (cur != PP_HASH_EMPTY) {
                    uint4 raw = *(const uint4*)(st.macros + cur);
                    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && sh.defs[raw.x].name_hash == dep.hash) {
                        return false;
                    }
                    cur = (uint16_t)(raw.w & 0xFFFFu);
                }
            }
        } else {
            if (!bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) return false;
            uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
            uint16_t tag = (uint16_t)(dep.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(st.macros + cur);
                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dep.def_id) {
                    found = true; break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) return false;
        }
    }
    return true;
}

__device__ __noinline__ void run_pp_skeleton_one(
    uint32_t tu,
    int32_t root_fid,
    bool is_template_build,
    const GpuVfs& vfs,
    const PpVfsShared& sh,
    PpTuState& st,
    PpScratch& scr,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_start,
    const uint32_t* __restrict__ d_fdir_end,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    const uint32_t* __restrict__ d_predef_ids,
    uint32_t num_predefs,
    PpChunk* my_chunks,
    uint32_t max_chunks_per_tu,
    uint32_t& out_nchunks,
    PpIncFrame* inc_stk,
    uint32_t* if_endif_stk,
    uint32_t* d_tmpl_fids = nullptr,
    bool skip_tmpl_blob = false,
    uint32_t* d_p1_prof = nullptr,
    PpP1HdrCache p1h = {},
    int64_t* s_if_vals = nullptr,
    PpIfFbCache iffb = {})
{
    uint32_t nchunks = 0;
    uint64_t t_tu0 = d_p1_prof ? clock64() : 0ULL;
    uint64_t t_gap = 0, t_def = 0, t_inc = 0, t_if = 0, t_if_fb = 0;
    uint32_t n_dirs_vis = 0, n_inc_vis = 0, n_gap_bytes = 0, n_if_dir = 0, n_if_fb = 0;
    uint32_t max_fb_kclk = 0, max_fb_off = 0, max_fb_len = 0, max_fb_fid = 0;

    // ftlc-style Per-Header Pass-1 recording state (records 1 pure-guarded header at a time!)
    int32_t      rec_fid         = -1;
    int          rec_sp          = -1;
    int          rec_entry_if_sp = 0;
    uint32_t     rec_entry_epoch = 0;
    uint32_t     rec_smark       = 0;
    PpP1Act*     rec_acts        = nullptr;
    HdrCacheDep* rec_deps        = nullptr;
    uint32_t     rec_nacts       = 0;
    uint32_t     rec_ndeps       = 0;
    bool         rec_ok          = false;
    bool         rec_child_inc   = false;
    bool         rec_had_undef   = false;
    static constexpr uint32_t P1_MAX_REC_ACTS = 2048u;
    static constexpr uint32_t P1_MAX_REC_DEPS = 64u;

    auto rec_push_act = [&](uint64_t w0, uint32_t w1, uint32_t w2) {
        if (!rec_ok) return;
        if (rec_nacts < P1_MAX_REC_ACTS) {
            rec_acts[rec_nacts++] = {w0, w1, w2};
        } else {
            rec_ok = false;
        }
    };
    auto rec_push_dep = [&](uint64_t dh, uint32_t ddid) {
        if (!rec_ok) return;
        for (uint32_t k = 0; k < rec_ndeps; k++) {
            if (rec_deps[k].hash == dh) {
                if (rec_deps[k].def_id != ddid) rec_ok = false;
                return;
            }
        }
        if (rec_ndeps < P1_MAX_REC_DEPS) {
            rec_deps[rec_ndeps++] = {dh, ddid, 0u};
        } else {
            rec_ok = false;
        }
    };

    auto emit_chunk = [&](int32_t fid, uint32_t global_off, uint32_t len, uint32_t lstart, uint32_t cflags, uint32_t cache_did = UINT32_MAX) {
        if (!(cflags & (CHK_TU_END | CHK_TMPL_BLOB)) && len == 0) return;
        uint32_t limit = (cflags & CHK_TU_END) ? max_chunks_per_tu : (max_chunks_per_tu > 0 ? max_chunks_per_tu - 1 : 0);
        if (nchunks < limit) {
            PpChunk& c = my_chunks[nchunks++];
            c.tu_id      = tu;
            c.file_id    = fid;
            c.src_off    = global_off;
            c.src_len    = len;
            c.line_start = lstart;
            c.epoch      = st.epoch;
            c.flags      = cflags;
            c.dir_id     = cache_did;
        }
    };

    // O(1) gap emission! ZERO byte scanning in Pass 1 — all chunk splitting runs in parallel Pass 1.5 across 82 SMs!
    auto emit_active_gap = [&](const PpIncFrame& fr, uint32_t rel_s, uint32_t rel_e, uint32_t line_s, uint8_t gflags, uint32_t cur_did) {
        if (rel_e <= rel_s || (gflags & GAP_WS_ONLY)) return;
        uint32_t cflags = (gflags & GAP_RAW_COPY_SAFE) ? CHK_RAW_COPY_SAFE : CHK_NORMAL;
        bool is_hdr = (fr.file_id >= 0 && fr.file_id != root_fid);
        if (is_hdr && !(cflags & CHK_RAW_COPY_SAFE)) cflags |= CHK_CACHEABLE;
        emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, cflags, cur_did);
    };

    int inc_sp = 0;
    int if_sp  = 0;
    uint32_t total_includes = 0;
    PpIfFastCache if_fc;
    if_fc.init();

    // Cross-#if/#else/#endif unbalanced-paren macro continuation state (e.g. malloc(\n#ifdef...\n#else...\n#endif\n);)
    int      cont_pbal   = 0;
    int32_t  cont_fid    = -1;
    uint32_t cont_leader = UINT32_MAX;
    uint32_t cont_bytes  = 0;

    auto scan_paren_bal = [&](const char* s, uint32_t len, int bal, uint32_t& out_close_pos) -> int {
        out_close_pos = UINT32_MAX;
        bool in_lcom = false, in_bcom = false, in_str = false, in_chr = false;
        for (uint32_t p = 0; p < len; p++) {
            char ch = s[p];
            if (in_lcom) { if (ch == '\n') in_lcom = false; continue; }
            if (in_bcom) { if (ch == '*' && p + 1 < len && s[p + 1] == '/') { in_bcom = false; p++; } continue; }
            if (in_str || in_chr) {
                if (ch == '\\' && p + 1 < len) { p++; continue; }
                if ((in_str && ch == '"') || (in_chr && ch == '\'')) { in_str = false; in_chr = false; }
                continue;
            }
            if (ch == '/' && p + 1 < len && s[p + 1] == '/') { in_lcom = true; p++; continue; }
            if (ch == '/' && p + 1 < len && s[p + 1] == '*') { in_bcom = true; p++; continue; }
            if (ch == '"') { in_str = true; continue; }
            if (ch == '\'') { in_chr = true; continue; }
            if (ch == '(') { bal++; }
            else if (ch == ')') {
                if (bal > 0) {
                    bal--;
                    if (bal == 0 && out_close_pos == UINT32_MAX) {
                        uint32_t q = p + 1;
                        while (q < len && s[q] != '\n') q++;
                        if (q < len) q++;
                        out_close_pos = q;
                        return 0;
                    }
                }
            }
        }
        return bal;
    };

    auto emit_gap_with_cont = [&](const PpIncFrame& fr, uint32_t rel_s, uint32_t rel_e, uint32_t line_s, uint8_t gflags, uint32_t cur_did, bool before_cond_dir) {
        if (rel_e <= rel_s || (gflags & GAP_WS_ONLY)) return;
        const char* fdata = vfs.d_data + fr.data_off;
        if (cont_pbal > 0 && fr.file_id == cont_fid && cont_leader < nchunks) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            uint32_t close_rel = UINT32_MAX;
            int nbal = scan_paren_bal(fdata + rel_s, rel_e - rel_s, cont_pbal, close_rel);
            if (close_rel != UINT32_MAX && cont_bytes + close_rel <= 49152u) {
                emit_chunk(fr.file_id, fr.data_off + rel_s, close_rel, line_s, CHK_CONT_PREV, UINT32_MAX);
                my_chunks[cont_leader].epoch = st.epoch;
                cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
                for (uint32_t p = rel_s; p < rel_s + close_rel; p++) if (fdata[p] == '\n') line_s++;
                rel_s += close_rel;
                cur_did = UINT32_MAX;
                gflags = 0;
                if (rel_s >= rel_e) return;
                // Fall through to emit remainder normally (and check if it opens a new unbalanced paren!)
            } else if (close_rel == UINT32_MAX && cont_bytes + (rel_e - rel_s) <= 49152u) {
                emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, CHK_CONT_PREV, UINT32_MAX);
                my_chunks[cont_leader].epoch = st.epoch;
                cont_pbal = nbal;
                cont_bytes += (rel_e - rel_s);
                return;
            } else {
                cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
            }
        }
        uint32_t prev_nc = nchunks;
        emit_active_gap(fr, rel_s, rel_e, line_s, gflags, cur_did);
        if (before_cond_dir && cont_pbal == 0 && nchunks > prev_nc &&
            ((gflags & GAP_UNBAL_OPEN_PAREN) != 0)) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            PpChunk& lc = my_chunks[nchunks - 1];
            if (lc.src_len > 0 && lc.src_len <= 49152u && !(lc.flags & (CHK_TMPL_BLOB | CHK_TU_END))) {
                // O(1) exact pbal from k_vfs_classify_gaps upper 4 bits (eliminates 5M+ clk scan_paren_bal on sqlite3.c!)
                int b = (int)(gflags >> 4);
                if (b == 0 || b >= 15) {
                    uint32_t dummy_close = UINT32_MAX;
                    b = scan_paren_bal(vfs.d_data + lc.src_off, lc.src_len, 0, dummy_close);
                    if (dummy_close != UINT32_MAX) {
                        uint32_t pos = dummy_close;
                        b = 0;
                        while (pos < lc.src_len) {
                            uint32_t sub_c = UINT32_MAX;
                            b = scan_paren_bal(vfs.d_data + lc.src_off + pos, lc.src_len - pos, 0, sub_c);
                            if (sub_c == UINT32_MAX) break;
                            pos += sub_c;
                            b = 0;
                        }
                    }
                }
                if (b > 0) {
                    lc.flags  = (lc.flags & ~(CHK_RAW_COPY_SAFE | CHK_CACHEABLE)) | CHK_HAS_CONT;
                    lc.dir_id = UINT32_MAX;
                    cont_pbal   = b;
                    cont_fid    = fr.file_id;
                    cont_leader = nchunks - 1;
                    cont_bytes  = lc.src_len;
                }
            }
        }
        if (rec_ok && inc_sp - 1 == rec_sp && nchunks > prev_nc) {
            const PpChunk& ec = my_chunks[nchunks - 1];
            if (ec.line_start < 0x1000000u && !(ec.flags & (CHK_HAS_CONT | CHK_CONT_PREV | CHK_TU_END | CHK_TMPL_BLOB))) {
                uint64_t w0 = ((uint64_t)ec.src_len << 32) | (uint64_t)ec.src_off;
                uint32_t w2 = (ec.line_start & 0xFFFFFFu) | ((ec.flags & 0xFu) << 24) | ((uint32_t)P1ACT_CHUNK << 28);
                rec_push_act(w0, ec.dir_id, w2);
            } else {
                rec_ok = false;
            }
        }
    };

    auto verify_p1_deps = [&](const PpP1HdrMeta& meta) -> bool {
        uint32_t d0 = meta.dep_off, dc = meta.dep_cnt & 0x7FFFFFFFu;
        for (uint32_t k = 0; k < dc; k++) {
            HdrCacheDep dep = p1h.deps[d0 + k];
            if (dep.def_id == UINT32_MAX) {
                if (bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) {
                    uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
                    uint16_t tag = (uint16_t)(dep.hash >> 32);
                    while (cur != PP_HASH_EMPTY) {
                        const PpMacroVer& mv = st.macros[cur];
                        if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag && sh.defs[mv.def_id].name_hash == dep.hash) {
                            return false;
                        }
                        cur = mv.next;
                    }
                }
            } else {
                if (!bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) return false;
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
                uint16_t tag = (uint16_t)(dep.hash >> 32);
                bool found = false;
                while (cur != PP_HASH_EMPTY) {
                    const PpMacroVer& mv = st.macros[cur];
                    if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag && mv.def_id == dep.def_id) {
                        found = true; break;
                    }
                    cur = mv.next;
                }
                if (!found) return false;
            }
        }
        return true;
    };

    auto push_file = [&](int32_t fid) {
        if (inc_sp < (int)PP_MAX_INC_DEPTH && total_includes < 8192) {
            int same_cnt = 0;
            for (int k = 0; k < inc_sp; k++) if (inc_stk[k].file_id == fid) same_cnt++;
            if (same_cnt >= 2) return;
            total_includes++;
            if (d_tmpl_fids && fid >= 0) d_tmpl_fids[(uint32_t)fid >> 5] |= (1u << ((uint32_t)fid & 31));
            const VfsFileEntry& f = vfs.d_files[fid];
            uint32_t ds = d_fdir_start[fid], de = d_fdir_end[fid];
            if (!is_template_build && p1h.state && cont_pbal == 0 && fid >= 0 && fid != root_fid && d_file_pure_guard[fid]) {
                uint32_t st_h = ld_acquire_u32(p1h.state + fid);
                if (st_h == 2u) {
                    PpP1HdrMeta meta = p1h.meta[fid];
                    if (verify_p1_deps(meta)) {
                        if (p1h.bumps) atomicAdd(p1h.bumps + 2, 1u);
                        if (meta.act_cnt > 0) {
                            inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, 0, 0, 0, meta.act_off, meta.act_off + meta.act_cnt};
                        }
                        return;
                    }
                } else if (st_h == 0u && rec_fid < 0 && (de - ds) >= 8u && atomicCAS(p1h.state + fid, 0u, 1u) == 0u) {
                    rec_smark = scr.mark();
                    uint32_t acap = 0, dcap = 0;
                    rec_acts = (PpP1Act*)scr.alloc(P1_MAX_REC_ACTS * sizeof(PpP1Act), acap);
                    rec_deps = (HdrCacheDep*)scr.alloc(P1_MAX_REC_DEPS * sizeof(HdrCacheDep), dcap);
                    if (acap >= P1_MAX_REC_ACTS * sizeof(PpP1Act) && dcap >= P1_MAX_REC_DEPS * sizeof(HdrCacheDep)) {
                        rec_fid         = fid;
                        rec_sp          = inc_sp;
                        rec_entry_if_sp = if_sp;
                        rec_entry_epoch = st.epoch;
                        rec_nacts       = 0;
                        rec_ndeps       = 0;
                        rec_ok          = true;
                        rec_child_inc   = false;
                        rec_had_undef   = false;
                    } else {
                        scr.restore(rec_smark);
                        st_release_u32(p1h.state + fid, 3u);
                    }
                }
            }
            inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, ds, de, d_fbase_nl[fid], 0u, 0u};
        }
    };

    if (is_template_build) {
        for (uint32_t i = 0; i < num_predefs; i++) {
            if (d_predef_ids[i] != UINT32_MAX) pp_install_macro_def(st, sh, d_predef_ids[i]);
        }
        for (int fi = (int)vfs.num_force_inc - 1; fi >= 0; fi--) {
            if (vfs.force_inc_fids[fi] >= 0) push_file(vfs.force_inc_fids[fi]);
        }
    } else {
        // Emit cached pre-expanded forced-header blob as chunk 0 (skipped if cloned from a Multi-PCH!)
        if (!skip_tmpl_blob && sh.tmpl_pp_len > 0) {
            emit_chunk(-1, 0, sh.tmpl_pp_len, 1, CHK_TMPL_BLOB);
        }
        push_file(root_fid);
    }

    while (inc_sp > 0) {
        PpIncFrame& fr = inc_stk[inc_sp - 1];

        // Ultra-fast tight-loop ftlc-style header macro-batch replay (ZERO d_dirs reads, ZERO #if evals!)
        if (fr.act_end > 0u) {
            uint32_t aidx = fr.act_idx;
            uint32_t aend = fr.act_end;
            int32_t  rfid = fr.file_id;
            const PpP1Act* acts = p1h.acts;
            bool pushed_child = false;
            while (aidx < aend) {
                PpP1Act act = acts[aidx++];
                uint8_t ak = (uint8_t)(act.w2 >> 28);
                if (ak == P1ACT_DEF) {
                    uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                    pp_install_macro_def(st, sh, act.w1, act.w0);
                    if (d_p1_prof) t_def += clock64() - td0;
                } else if (ak == P1ACT_CHUNK) {
                    uint32_t src_off = (uint32_t)(act.w0 & 0xFFFFFFFFULL);
                    uint32_t src_len = (uint32_t)(act.w0 >> 32);
                    uint32_t lstart  = act.w2 & 0xFFFFFFu;
                    uint32_t cflags  = (act.w2 >> 24) & 0xFu;
                    emit_chunk(rfid, src_off, src_len, lstart, cflags, act.w1);
                } else if (ak == P1ACT_INC) {
                    uint64_t ti0 = d_p1_prof ? clock64() : 0ULL;
                    if (d_p1_prof) n_inc_vis++;
                    int32_t target = (int32_t)(uint32_t)act.w0;
                    uint32_t word = (uint32_t)target >> 5;
                    uint32_t bit  = 1u << ((uint32_t)target & 31);
                    if (!(st.pragma_once[word] & bit)) {
                        const VfsFileEntry& tf = vfs.d_files[target];
                        bool guarded = (tf.guard_hash != 0 &&
                                        pp_bc_lookup_global(st, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash) >= 0);
                        if (guarded) {
                            if (d_file_pure_guard[target]) st.pragma_once[word] |= bit;
                        } else {
                            if (d_file_pure_guard[target]) st.pragma_once[word] |= bit;
                            fr.act_idx = aidx;
                            push_file(target);
                            if (d_p1_prof) t_inc += clock64() - ti0;
                            pushed_child = true;
                            break;
                        }
                    }
                    if (d_p1_prof) t_inc += clock64() - ti0;
                } else if (ak == P1ACT_UNDEF) {
                    uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                    pp_undef_macro(st, sh, vfs.d_data + act.w1, act.w2 & 0xFFFFFFu, act.w0);
                    if (d_p1_prof) t_def += clock64() - td0;
                } else if (ak == P1ACT_PRAGMA_PACK) {
                    uint32_t src_off = (uint32_t)(act.w0 & 0xFFFFFFFFULL);
                    uint32_t src_len = (uint32_t)(act.w0 >> 32);
                    emit_chunk(rfid, src_off, src_len, act.w2 & 0xFFFFFFu, CHK_RAW_COPY_SAFE, UINT32_MAX);
                }
            }
            if (!pushed_child) inc_sp--;
            continue;
        }

        if (fr.dir_idx >= fr.dir_end) {
            if (fr.pos < fr.len) {
                uint32_t tail_did = (fr.file_id >= 0) ? (total_dirs + (uint32_t)fr.file_id) : UINT32_MAX;
                emit_gap_with_cont(fr, fr.pos, fr.len, fr.line, 0, tail_did, false);
            }
            if (fr.file_id == cont_fid) { cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0; }
            if (rec_fid >= 0 && inc_sp - 1 == rec_sp) {
                if (rec_ok && if_sp == rec_entry_if_sp && cont_pbal == 0) {
                    uint32_t aoff = (rec_nacts > 0) ? atomicAdd(p1h.bumps + 0, rec_nacts) : 0u;
                    uint32_t doff = (rec_ndeps > 0) ? atomicAdd(p1h.bumps + 1, rec_ndeps) : 0u;
                    if (aoff + rec_nacts <= p1h.acts_cap && doff + rec_ndeps <= p1h.deps_cap) {
                        for (uint32_t k = 0; k < rec_nacts; k++) p1h.acts[aoff + k] = rec_acts[k];
                        for (uint32_t k = 0; k < rec_ndeps; k++) p1h.deps[doff + k] = rec_deps[k];
                        p1h.meta[rec_fid] = {aoff, rec_nacts, doff, rec_ndeps};
                        __threadfence();
                        st_release_u32(p1h.state + rec_fid, 2u);
                        if (p1h.bumps) atomicAdd(p1h.bumps + 3, 1u);
                    } else {
                        st_release_u32(p1h.state + rec_fid, 3u);
                    }
                } else {
                    st_release_u32(p1h.state + rec_fid, 3u);
                }
                scr.restore(rec_smark);
                rec_fid = -1; rec_sp = -1; rec_ok = false;
            }
            inc_sp--;
            continue;
        }

        uint32_t cur_did = fr.dir_idx++;
        const VfsDirEntry& dir = d_dirs[cur_did];
        uint32_t rel_ls  = dir.global_start - fr.data_off;
        uint32_t rel_end = dir.global_end   - fr.data_off;
        if (rel_end > fr.len) rel_end = fr.len;
        uint32_t line_start_no = (dir.global_nl - fr.base_nl) + 1;
        uint32_t end_line_no   = (dir.end_global_nl - fr.base_nl) + 1;

        uint8_t dk = dir.kind;
        bool is_cond_dir = (dk >= DIR_IFDEF && dk <= DIR_ENDIF) || dk == DIR_ELIF_0 || dk == DIR_ELIF_1;

        if (rel_ls > fr.pos) {
            uint64_t tg0 = d_p1_prof ? clock64() : 0ULL;
            if (d_p1_prof) n_gap_bytes += (rel_ls - fr.pos);
            emit_gap_with_cont(fr, fr.pos, rel_ls, fr.line, dir.gap_flags, cur_did, is_cond_dir);
            if (d_p1_prof) t_gap += clock64() - tg0;
        }
        fr.pos  = rel_end;
        fr.line = end_line_no;
        if (d_p1_prof) n_dirs_vis++;

        // O(1) fast path: #define installs pre-parsed shared VfsMacroDef in 1 global load!
        if (dk == DIR_DEFINE) {
            uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
            if (dir.macro_def_id != UINT32_MAX) {
                pp_install_macro_def(st, sh, dir.macro_def_id, dir.arg_hash);
                if (rec_ok && inc_sp - 1 == rec_sp) {
                    rec_push_act(dir.arg_hash, dir.macro_def_id, ((uint32_t)P1ACT_DEF << 28));
                }
            }
            if (d_p1_prof) t_def += clock64() - td0;
            continue;
        }
        if (dk == DIR_UNDEF) {
            uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
            if (dir.arg_len > 0) {
                pp_undef_macro(st, sh, vfs.d_data + dir.arg_off, dir.arg_len, dir.arg_hash);
                if (rec_ok && inc_sp - 1 == rec_sp) {
                    rec_had_undef = true;
                    if (dir.arg_len < 0x1000000u) {
                        rec_push_act(dir.arg_hash, dir.arg_off, (dir.arg_len & 0xFFFFFFu) | ((uint32_t)P1ACT_UNDEF << 28));
                    } else rec_ok = false;
                }
            }
            if (d_p1_prof) t_def += clock64() - td0;
            continue;
        }
        if (dk == DIR_INCLUDE || dk == DIR_INCLUDE_NEXT) {
            uint64_t ti0 = d_p1_prof ? clock64() : 0ULL;
            if (d_p1_prof) n_inc_vis++;
            int32_t target = dir.resolved_fid;
            if (target == -2) {
                if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                // Rare computed `#include MACRO`
                const char* s = vfs.d_data + fr.data_off;
                uint32_t dp = (dir.global_hash - fr.data_off) + 1;
                while (dp < rel_end && (s[dp] == ' ' || s[dp] == '\t')) dp++;
                while (dp < rel_end && is_ident_cont_ch((unsigned char)s[dp])) dp++;
                uint32_t rest_e = rel_end;
                if (rest_e > dp && s[rest_e - 1] == '\n') rest_e--;
                uint32_t rlen = rest_e - dp;
                uint32_t sm = scr.mark(), cap = 0, cap2 = 0;
                char* cl = scr.alloc(rlen + 32, cap);
                char* exp_inc = scr.alloc(512, cap2);
                uint32_t cln = 0;
                pp_strip_comments_and_splice(s + dp, rlen, cl, cap, cln);
                uint32_t k = 0; while (k < cln && is_space_ch((unsigned char)cl[k])) k++;
                PpOutBuf ob{exp_inc, cap2 > 0 ? (cap2 - 1) : 0, 0, false};
                PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, nullptr, nullptr, nullptr, fr.file_id, st.epoch, false, false, nullptr, nullptr, nullptr, 9999, {}};
                pp_expand_buffer<false>(ectx, line_start_no, cl + k, cln - k, ob, nullptr, 0, 0);
                uint32_t inc_l = (ob.len < cap2) ? ob.len : (cap2 > 0 ? cap2 - 1 : 0);
                uint32_t z = 0; while (z < inc_l && is_space_ch((unsigned char)exp_inc[z])) z++;
                const char* inc_s = exp_inc + z; inc_l -= z;
                if (inc_l >= 2 && (inc_s[0] == '"' || inc_s[0] == '<')) {
                    bool quoted = (inc_s[0] == '"');
                    char close = quoted ? '"' : '>';
                    uint32_t e = 1; while (e < inc_l && inc_s[e] != close) e++;
                    if (e > 1) target = vfs_resolve_include(vfs, fr.file_id, inc_s + 1, e - 1, quoted, dk == DIR_INCLUDE_NEXT);
                }
                scr.restore(sm);
            }
            if (target >= 0) {
                if (rec_ok && inc_sp - 1 == rec_sp) {
                    rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                }
                uint32_t word = (uint32_t)target >> 5;
                uint32_t bit  = 1u << ((uint32_t)target & 31);
                if (st.pragma_once[word] & bit) {
                    if (d_p1_prof) t_inc += clock64() - ti0;
                    continue; // 1-bit O(1) skip!
                }
                const VfsFileEntry& tf = vfs.d_files[target];
                bool guarded = (tf.guard_hash != 0 &&
                                pp_bc_lookup_global(st, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash) >= 0);
                if (guarded) {
                    if (d_file_pure_guard[target]) st.pragma_once[word] |= bit;
                    if (d_p1_prof) t_inc += clock64() - ti0;
                    continue;
                }
                if (d_file_pure_guard[target]) st.pragma_once[word] |= bit; // promote pure guard to 1-bit!
                if (rec_ok && inc_sp - 1 == rec_sp) rec_child_inc = true;
                push_file(target);
            }
            if (d_p1_prof) t_inc += clock64() - ti0;
            continue;
        }
        if (dk == DIR_PRAGMA_ONCE) {
            uint32_t word = (uint32_t)fr.file_id >> 5;
            uint32_t bit  = 1u << ((uint32_t)fr.file_id & 31);
            st.pragma_once[word] |= bit;
            continue;
        }
        if (dk == DIR_PRAGMA_PACK) {
            uint32_t plen = dir.global_end - dir.global_start;
            emit_chunk(fr.file_id, dir.global_start, plen, line_start_no, CHK_RAW_COPY_SAFE, UINT32_MAX);
            if (rec_ok && inc_sp - 1 == rec_sp) {
                if (line_start_no < 0x1000000u) {
                    rec_push_act(((uint64_t)plen << 32) | (uint64_t)dir.global_start, 0u,
                                 (line_start_no & 0xFFFFFFu) | ((uint32_t)P1ACT_PRAGMA_PACK << 28));
                } else rec_ok = false;
            }
            continue;
        }
        if (dk == DIR_ENDIF) {
            if (if_sp > 0) if_sp--;
            continue;
        }
        if (dk == DIR_ELIF || dk == DIR_ELIF_0 || dk == DIR_ELIF_1 || dk == DIR_ELSE) {
            // We were executing the TAKEN branch! Jump O(1) directly past matching #endif!
            if (if_sp > 0) {
                uint32_t end_i = if_endif_stk[--if_sp];
                if (end_i < fr.dir_end) {
                    const VfsDirEntry& ed = d_dirs[end_i];
                    uint32_t er = ed.global_end - fr.data_off;
                    if (er > fr.len) er = fr.len;
                    fr.pos = er;
                    fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                    fr.dir_idx = end_i + 1;
                }
            }
            continue;
        }
        if (dk == DIR_IF || dk == DIR_IF_0 || dk == DIR_IF_1 || dk == DIR_IFDEF || dk == DIR_IFNDEF) {
            uint64_t tif0 = d_p1_prof ? clock64() : 0ULL;
            // Evaluate branch chain iteratively with O(1) alt_dir_idx jumps when false!
            uint32_t b_idx = cur_did;
            uint32_t end_i = dir.endif_dir_idx;
            bool taken = false;
            while (b_idx < end_i && b_idx < fr.dir_end) {
                const VfsDirEntry& bd = d_dirs[b_idx];
                uint8_t bk = bd.kind;
                bool cond = false;
                if (bk == DIR_IF_1 || bk == DIR_ELIF_1 || bk == DIR_ELSE) {
                    cond = true;
                } else if (bk == DIR_IF_0 || bk == DIR_ELIF_0) {
                    cond = false;
                } else if (bk == DIR_IFDEF || bk == DIR_IFNDEF) {
                    int32_t mid = (bd.arg_len > 0)
                                  ? pp_bc_lookup_global(st, sh, vfs.d_data + bd.arg_off, bd.arg_len, bd.arg_hash) : -1;
                    cond = (bk == DIR_IFDEF) ? (mid >= 0) : (mid < 0);
                    if (rec_ok && inc_sp - 1 == rec_sp) {
                        bool is_own_guard = (bk == DIR_IFNDEF && b_idx == d_fdir_start[rec_fid]);
                        if (!is_own_guard) {
                            if (rec_child_inc || rec_had_undef) {
                                rec_ok = false;
                            } else if (mid >= 0) {
                                if (st.macros[mid].def_epoch <= rec_entry_epoch) {
                                    rec_push_dep(bd.arg_hash, st.macros[mid].def_id);
                                }
                            } else {
                                rec_push_dep(bd.arg_hash, UINT32_MAX);
                            }
                        }
                    }
                } else if (bk == DIR_IF || bk == DIR_ELIF) {
                    bool rec_this_if = (rec_ok && inc_sp - 1 == rec_sp);
                    uint32_t* p_dc = d_p1_prof ? &n_if_dir : nullptr;
                    uint32_t* p_fc = d_p1_prof ? &n_if_fb  : nullptr;
                    uint64_t* p_fk = d_p1_prof ? &t_if_fb  : nullptr;
                    uint64_t prev_fk = t_if_fb;
                    int64_t bc_val = 0;
                    if (sh.if_bc && bd.macro_def_id != UINT32_MAX &&
                        pp_eval_if_bc(st, sh, vfs.d_data, if_fc, bd.macro_def_id, bc_val, s_if_vals)) {
                        cond = (bc_val != 0);
                        if (p_dc) (*p_dc)++;
                        if (rec_this_if) {
                            if (rec_child_inc || rec_had_undef) {
                                rec_ok = false;
                            } else {
                                // Record external macro dependencies of all bytecode ops in this #if!
                                const IfBcInst* bc = sh.if_bc + bd.macro_def_id;
                                for (uint32_t q = 0; rec_ok; q++) {
                                    IfBcInst bi = bc[q];
                                    if (bi.op == IBC_END) break;
                                    if (bi.op == IBC_PUSH_DEFINED || bi.op == IBC_PUSH_IDENT || bi.op == IBC_CALL_UNDEF_CHK) {
                                        int32_t mid = pp_bc_lookup_global(st, sh, vfs.d_data + bi.aux, bi.len, bi.val);
                                        if (mid >= 0) {
                                            const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
                                            if (bi.op == IBC_PUSH_IDENT && dm.num_params < 0 && !(dm.flags & VMD_SIMPLE_INT)) {
                                                rec_ok = false; // alias chain -> abort conservatively
                                            } else if (st.macros[mid].def_epoch <= rec_entry_epoch) {
                                                rec_push_dep(bi.val, st.macros[mid].def_id);
                                            }
                                        } else {
                                            rec_push_dep(bi.val, UINT32_MAX);
                                        }
                                    } else if (bi.op == IBC_CALL_GNUC_PRQ) {
                                        // __GNUC__ / __GNUC_MINOR__ / __GNUC_PREREQ are constant in glibc/Linux headers, still verify!
                                        if (if_fc.mid_gnuc >= 0 && st.macros[if_fc.mid_gnuc].def_epoch <= rec_entry_epoch)
                                            rec_push_dep(sh.defs[st.macros[if_fc.mid_gnuc].def_id].name_hash, st.macros[if_fc.mid_gnuc].def_id);
                                        if (if_fc.mid_gnuc_minor >= 0 && st.macros[if_fc.mid_gnuc_minor].def_epoch <= rec_entry_epoch)
                                            rec_push_dep(sh.defs[st.macros[if_fc.mid_gnuc_minor].def_id].name_hash, st.macros[if_fc.mid_gnuc_minor].def_id);
                                    } else if (bi.op == IBC_CALL_KCFG) {
                                        uint64_t h_mod = bc[++q].val;
                                        int32_t m1 = pp_bc_lookup_global(st, sh, vfs.d_data + bi.aux, bi.len, bi.val);
                                        if (m1 >= 0) { if (st.macros[m1].def_epoch <= rec_entry_epoch) rec_push_dep(bi.val, st.macros[m1].def_id); }
                                        else rec_push_dep(bi.val, UINT32_MAX);
                                        int32_t m2 = pp_bc_lookup_joined(st, sh, vfs.d_data + bi.aux, bi.len, h_mod, false);
                                        if (m2 >= 0) { if (st.macros[m2].def_epoch <= rec_entry_epoch) rec_push_dep(h_mod, st.macros[m2].def_id); }
                                        else rec_push_dep(h_mod, UINT32_MAX);
                                        if (bi.flags == IFK_IS_REACHABLE) rec_ok = false;
                                    } else if (bi.op == IBC_CALL_PFX_PASTE) {
                                        int32_t m1 = pp_bc_lookup_joined(st, sh, vfs.d_data + bi.aux, bi.len, bi.val, true);
                                        if (m1 >= 0) { if (st.macros[m1].def_epoch <= rec_entry_epoch) rec_push_dep(bi.val, st.macros[m1].def_id); }
                                        else rec_push_dep(bi.val, UINT32_MAX);
                                    }
                                }
                            }
                        }
                    } else if (bd._pad[0] != 0) {
                        if (rec_this_if) rec_ok = false;
                        // Clean single-line #if/#elif (no comments, no \\\n): ZERO scr.alloc, ZERO pp_strip_comments_and_splice!
                        int64_t ev = pp_eval_if_expr(st, sh, vfs, fr.file_id, (bd.global_nl - fr.base_nl) + 1,
                                                     vfs.d_data + bd.arg_off, bd.arg_len, scr, p_dc, p_fc, p_fk);
                        cond = (ev != 0);
                        if (!is_template_build && iffb.state) {
                            bool already = false;
                            for (uint32_t w = 0; w < 2u; w++) {
                                uint32_t sl = b_idx * 2u + w;
                                if (ld_acquire_u32(iffb.state + sl) == 2u) {
                                    PpIfFbMeta fm = iffb.meta[sl];
                                    if (pp_verify_dep_list_serial(st, sh, iffb.deps, fm.dep_off, fm.dep_cnt)) { already = true; break; }
                                }
                            }
                            if (!already) {
                                pp_eval_and_record_if_fb(st, sh, vfs, fr.file_id, (bd.global_nl - fr.base_nl) + 1,
                                                         vfs.d_data + bd.arg_off, bd.arg_len, scr, iffb, b_idx, ev);
                            }
                        }
                    } else {
                        if (rec_this_if) rec_ok = false;
                        const char* s = vfs.d_data + fr.data_off;
                        uint32_t b_re = bd.global_end - fr.data_off;
                        if (b_re > fr.len) b_re = fr.len;
                        uint32_t dp = (bd.global_hash - fr.data_off) + 1;
                        while (dp < b_re && (s[dp] == ' ' || s[dp] == '\t')) dp++;
                        while (dp < b_re && is_ident_cont_ch((unsigned char)s[dp])) dp++;
                        uint32_t rest_e = b_re;
                        if (rest_e > dp && s[rest_e - 1] == '\n') rest_e--;
                        uint32_t rlen = rest_e - dp;
                        uint32_t sm = scr.mark(), cap = 0;
                        char* cl = scr.alloc(rlen + 32, cap);
                        uint32_t cln = 0;
                        pp_strip_comments_and_splice(s + dp, rlen, cl, cap, cln);
                        int64_t ev = pp_eval_if_expr(st, sh, vfs, fr.file_id, (bd.global_nl - fr.base_nl) + 1, cl, cln, scr, p_dc, p_fc, p_fk);
                        cond = (ev != 0);
                        if (!is_template_build && iffb.state) {
                            bool already = false;
                            for (uint32_t w = 0; w < 2u; w++) {
                                uint32_t sl = b_idx * 2u + w;
                                if (ld_acquire_u32(iffb.state + sl) == 2u) {
                                    PpIfFbMeta fm = iffb.meta[sl];
                                    if (pp_verify_dep_list_serial(st, sh, iffb.deps, fm.dep_off, fm.dep_cnt)) { already = true; break; }
                                }
                            }
                            if (!already) {
                                pp_eval_and_record_if_fb(st, sh, vfs, fr.file_id, (bd.global_nl - fr.base_nl) + 1, cl, cln, scr, iffb, b_idx, ev);
                            }
                        }
                        scr.restore(sm);
                    }
                    if (d_p1_prof && t_if_fb > prev_fk) {
                        uint32_t dfk = (uint32_t)((t_if_fb - prev_fk) >> 10);
                        if (dfk > max_fb_kclk) {
                            max_fb_kclk = dfk;
                            max_fb_off  = bd.arg_off;
                            max_fb_len  = bd.arg_len;
                            max_fb_fid  = (uint32_t)fr.file_id;
                        }
                    }
                }
                if (cond) {
                    // Enter taken branch!
                    uint32_t b_re = bd.global_end - fr.data_off;
                    if (b_re > fr.len) b_re = fr.len;
                    fr.pos = b_re;
                    fr.line = (bd.end_global_nl - fr.base_nl) + 1;
                    fr.dir_idx = b_idx + 1;
                    if (if_sp < (int)PP_MAX_IF_DEPTH) if_endif_stk[if_sp++] = end_i;
                    taken = true;
                    break;
                }
                // False -> O(1) jump straight to next #elif / #else / #endif!
                uint32_t next_b = bd.alt_dir_idx;
                if (next_b <= b_idx || next_b >= end_i) break;
                b_idx = next_b;
            }
            if (!taken && end_i < fr.dir_end) {
                // Entire #if..#endif block skipped in O(1)!
                const VfsDirEntry& ed = d_dirs[end_i];
                uint32_t er = ed.global_end - fr.data_off;
                if (er > fr.len) er = fr.len;
                fr.pos = er;
                fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                fr.dir_idx = end_i + 1;
            }
            if (d_p1_prof) t_if += clock64() - tif0;
            continue;
        }
    }

    if (rec_fid >= 0 && p1h.state) {
        st_release_u32(p1h.state + rec_fid, 3u);
    }
    if (!is_template_build) {
        emit_chunk(root_fid, 0, 1, 1, CHK_TU_END);
    }
    out_nchunks = nchunks;
    if (d_p1_prof) {
        uint32_t dt_kclk = (uint32_t)((clock64() - t_tu0) >> 10);
        uint32_t old_mx = atomicMax(d_p1_prof + 0, dt_kclk);
        if (dt_kclk > old_mx) {
            d_p1_prof[1] = (uint32_t)root_fid;
            d_p1_prof[2] = (uint32_t)(t_gap >> 10);
            d_p1_prof[3] = (uint32_t)(t_def >> 10);
            d_p1_prof[4] = (uint32_t)(t_inc >> 10);
            d_p1_prof[5] = (uint32_t)(t_if >> 10);
            d_p1_prof[6] = n_dirs_vis;
            d_p1_prof[7] = n_gap_bytes;
            d_p1_prof[8] = nchunks;
            d_p1_prof[9] = n_if_dir;
            d_p1_prof[10] = n_if_fb;
            d_p1_prof[11] = (uint32_t)(t_if_fb >> 10);
            d_p1_prof[12] = max_fb_kclk;
            d_p1_prof[13] = max_fb_off;
            d_p1_prof[14] = max_fb_len;
            d_p1_prof[15] = max_fb_fid;
        }
    }
}

__global__ void k_pp_build_template(
    GpuVfs vfs, PpVfsShared sh,
    PpTuState* __restrict__ d_tmpl_state,
    char* __restrict__ d_scr, uint32_t scr_sz,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    const uint32_t* __restrict__ d_predef_ids,
    uint32_t num_predefs,
    PpChunk* __restrict__ d_tmpl_chunks,
    uint32_t max_tmpl_chunks,
    uint32_t* __restrict__ d_tmpl_nchunks,
    uint32_t* __restrict__ d_tmpl_fids)
{
    __shared__ PpIncFrame inc_stk[PP_MAX_INC_DEPTH];
    __shared__ uint32_t   if_endif_stk[PP_MAX_IF_DEPTH];
    __shared__ int64_t    s_if_vals[16];
    PpScratch scr{d_scr, 0, scr_sz};
    uint32_t nc = 0;
    run_pp_skeleton_one(0, -1, true, vfs, sh, d_tmpl_state[0], scr,
                        d_dirs, total_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, d_file_pure_guard,
                        d_predef_ids, num_predefs, d_tmpl_chunks, max_tmpl_chunks, nc,
                        inc_stk, if_endif_stk, d_tmpl_fids, false, nullptr, {}, s_if_vals);
    *d_tmpl_nchunks = nc;
}

// Pass 0.5a: Mark every macro #define'd or #undef'd outside template files into d_mut_bloom!
// Also detect if any non-guarded template file is #include'd from outside (conservative soundness).
__global__ void k_vfs_mark_mutable_macros(
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    const VfsMacroDef* __restrict__ d_defs,
    const uint32_t* __restrict__ d_tmpl_fids,
    const PpTuState* __restrict__ d_tmpl_state,
    uint32_t* __restrict__ d_mut_bloom,
    uint32_t* __restrict__ d_reinc_tmpl)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    bool in_tmpl = (d_tmpl_fids[(uint32_t)fid >> 5] & (1u << ((uint32_t)fid & 31))) != 0;
    if (in_tmpl) return;

    const VfsDirEntry& d = d_dirs[did];
    if (d.kind == DIR_DEFINE && d.macro_def_id != UINT32_MAX) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d_defs[d.macro_def_id].name_hash);
    } else if (d.kind == DIR_UNDEF && d.arg_len > 0) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d.arg_hash);
    } else if ((d.kind == DIR_INCLUDE || d.kind == DIR_INCLUDE_NEXT) && d.resolved_fid >= 0) {
        uint32_t tf = (uint32_t)d.resolved_fid;
        if ((d_tmpl_fids[tf >> 5] & (1u << (tf & 31))) &&
            !(d_tmpl_state[0].pragma_once[tf >> 5] & (1u << (tf & 31)))) {
            atomicOr(d_reinc_tmpl + (tf >> 5), 1u << (tf & 31));
        }
    }
}

__global__ void k_vfs_mark_reinc_tmpl_macros(
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    const VfsMacroDef* __restrict__ d_defs,
    const uint32_t* __restrict__ d_reinc_tmpl,
    uint32_t* __restrict__ d_mut_bloom)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    if (!(d_reinc_tmpl[(uint32_t)fid >> 5] & (1u << ((uint32_t)fid & 31)))) return;
    const VfsDirEntry& d = d_dirs[did];
    if (d.kind == DIR_DEFINE && d.macro_def_id != UINT32_MAX) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d_defs[d.macro_def_id].name_hash);
    } else if (d.kind == DIR_UNDEF && d.arg_len > 0) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d.arg_hash);
    }
}

// Pass 0.5b: Parallel fold of DIR_IFDEF / DIR_IFNDEF whose symbol is immutable across all non-template files!
__global__ void k_vfs_fold_tmpl_ifdefs(
    GpuVfs vfs, PpVfsShared sh,
    const PpTuState* __restrict__ d_tmpl_state,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_tmpl_fids,
    const uint32_t* __restrict__ d_mut_bloom,
    uint32_t* __restrict__ d_if_list,
    uint32_t* __restrict__ d_num_ifs,
    uint32_t* __restrict__ d_folded_cnt)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    if (d_tmpl_fids[(uint32_t)fid >> 5] & (1u << ((uint32_t)fid & 31))) return;

    VfsDirEntry& d = d_dirs[did];
    if (d.kind == DIR_IFDEF || d.kind == DIR_IFNDEF) {
        if (d.arg_len > 0 && !bloom_test_ldg(d_mut_bloom, PP_GBLOOM_MASK, d.arg_hash)) {
            const PpTuState& ts = d_tmpl_state[0];
            bool is_def = (bloom_test(ts.bloom, PP_BLOOM_MASK, d.arg_hash) &&
                           pp_find_macro_epoch(ts, sh, vfs.d_data + d.arg_off, d.arg_len, d.arg_hash, ts.epoch) >= 0);
            bool cond = (d.kind == DIR_IFDEF) ? is_def : !is_def;
            d.kind = cond ? DIR_IF_1 : DIR_IF_0;
            if (d_folded_cnt) atomicAdd(d_folded_cnt, 1u);
        }
    } else if (d.kind == DIR_IF || d.kind == DIR_ELIF) {
        uint32_t pos = atomicAdd(d_num_ifs, 1u);
        d_if_list[pos] = did;
    }
}

// Pass 0.5c: Zero-divergence work-stealing evaluator folding template-pure #if/#elif (e.g. IS_ENABLED(CONFIG_*))!
__global__ __launch_bounds__(1, 16) void k_vfs_fold_tmpl_ifs(
    GpuVfs vfs, PpVfsShared sh,
    const PpTuState* __restrict__ d_tmpl_state,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint32_t* __restrict__ d_gbloom,
    const uint32_t* __restrict__ d_mut_bloom,
    const uint32_t* __restrict__ d_if_list,
    uint32_t num_ifs,
    uint32_t* __restrict__ d_next_if,
    char* __restrict__ d_scr_all,
    uint32_t scr_per_worker,
    uint32_t* __restrict__ d_folded_cnt)
{
    uint32_t wid = blockIdx.x;
    PpScratch scr{d_scr_all + (size_t)wid * scr_per_worker, 0, scr_per_worker};
    const PpTuState& ts = d_tmpl_state[0];

    while (true) {
        uint32_t slot = atomicAdd(d_next_if, 1u);
        if (slot >= num_ifs) break;
        uint32_t did = d_if_list[slot];
        VfsDirEntry& d = d_dirs[did];
        int32_t fid = d_owner_fid[did];
        if (fid < 0) continue;

        const VfsFileEntry& f = vfs.d_files[fid];
        const char* s = vfs.d_data + f.data_off;
        uint32_t b_re = d.global_end - f.data_off;
        if (b_re > f.data_len) b_re = f.data_len;
        uint32_t dp = (d.global_hash - f.data_off) + 1;
        while (dp < b_re && (s[dp] == ' ' || s[dp] == '\t')) dp++;
        while (dp < b_re && is_ident_cont_ch((unsigned char)s[dp])) dp++;
        uint32_t rest_e = b_re;
        if (rest_e > dp && s[rest_e - 1] == '\n') rest_e--;
        uint32_t rlen = (rest_e > dp) ? (rest_e - dp) : 0;

        scr.pos = 0;
        uint32_t cap = 0;
        char* cl = scr.alloc(rlen + 32, cap);
        uint32_t cln = 0;
        pp_strip_comments_and_splice(s + dp, rlen, cl, cap, cln);

        bool hit_mut = false;
        int64_t val = pp_eval_if_expr_track_mut(ts, sh, vfs, fid, (d.global_nl - d_fbase_nl[fid]) + 1,
                                                cl, cln, scr, d_gbloom, d_mut_bloom, hit_mut);
        if (!hit_mut) {
            if (d.kind == DIR_IF) d.kind = (val != 0) ? DIR_IF_1 : DIR_IF_0;
            else if (d.kind == DIR_ELIF) d.kind = (val != 0) ? DIR_ELIF_1 : DIR_ELIF_0;
            if (d_folded_cnt) atomicAdd(d_folded_cnt, 1u);
        }
    }
}

// Pass 0.5d: Parallel #if/#elif -> 16-byte Bytecode Compiler (runs ONCE across 82 SMs in <0.2ms!)
struct IfBcCompiler {
    const char* data;
    uint32_t    p;
    uint32_t    end;
    IfBcInst*   out;
    uint32_t    cnt;
    uint32_t    cap;
    bool        ok;

    __device__ void skip_ws() {
        while (p < end) {
            char c = data[p];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { p++; continue; }
            if (c == '\\' && p + 1 < end && data[p + 1] == '\n') { p += 2; continue; }
            if (c == '/' && p + 1 < end && data[p + 1] == '/') { p = end; break; }
            if (c == '/' && p + 1 < end && data[p + 1] == '*') {
                p += 2;
                while (p + 1 < end && !(data[p] == '*' && data[p + 1] == '/')) p++;
                if (p + 1 < end) p += 2;
                else { ok = false; break; }
                continue;
            }
            break;
        }
    }

    __device__ uint32_t emit(uint8_t op, uint8_t flags = 0, uint64_t val = 0, uint32_t aux = 0, uint16_t len = 0) {
        if (cnt >= cap) { ok = false; return 0; }
        uint32_t idx = cnt++;
        out[idx] = {val, aux, len, op, flags};
        return idx;
    }

    __device__ bool match_op(const char* op, uint32_t olen) {
        skip_ws();
        if (p + olen > end) return false;
        for (uint32_t i = 0; i < olen; i++) if (data[p + i] != op[i]) return false;
        if (olen == 1u) {
            char c = op[0], nx = (p + 1 < end) ? data[p + 1] : 0;
            if ((c == '<' || c == '>') && (nx == c || nx == '=')) return false;
            if ((c == '&' || c == '|') && nx == c) return false;
            if ((c == '=' || c == '!') && nx == '=') return false;
        }
        p += olen;
        return true;
    }

    __device__ void parse_expr(int depth) {
        if (!ok || depth > 12) { ok = false; return; }
        parse_ternary(depth);
    }

    __device__ void parse_primary(int depth) {
        skip_ws();
        if (!ok || p >= end) { ok = false; return; }
        unsigned char c = (unsigned char)data[p];
        if (c == '(') {
            p++;
            parse_expr(depth + 1);
            skip_ws();
            if (p >= end || data[p] != ')') { ok = false; return; }
            p++;
            return;
        }
        if (c == '\'') {
            p++;
            int64_t cv = 0;
            if (p < end && data[p] == '\\') {
                p++;
                if (p >= end) { ok = false; return; }
                cv = (int64_t)decode_escape_char(data, p, end);
            } else if (p < end && data[p] != '\'') {
                cv = (unsigned char)data[p++];
            } else { ok = false; return; }
            if (p >= end || data[p] != '\'') { ok = false; return; }
            p++;
            emit(IBC_PUSH_INT, 0u, (uint64_t)cv);
            return;
        }
        if (is_digit_ch(c)) {
            uint64_t v = 0; bool is_u = false;
            if (c == '0' && p + 1 < end && (data[p + 1] == 'x' || data[p + 1] == 'X')) {
                p += 2;
                while (p < end && is_xdigit_ch((unsigned char)data[p])) {
                    char ch = data[p++];
                    uint64_t d = (ch >= '0' && ch <= '9') ? (ch - '0') : (ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10) : (ch - 'A' + 10);
                    v = (v << 4) | d;
                }
            } else if (c == '0' && p + 1 < end && (data[p + 1] == 'b' || data[p + 1] == 'B')) {
                p += 2;
                while (p < end && (data[p] == '0' || data[p] == '1')) v = (v << 1) | (data[p++] - '0');
            } else if (c == '0') {
                p++;
                while (p < end && data[p] >= '0' && data[p] <= '7') v = (v << 3) | (data[p++] - '0');
            } else {
                while (p < end && is_digit_ch((unsigned char)data[p])) v = v * 10ULL + (data[p++] - '0');
            }
            while (p < end && (data[p] == 'u' || data[p] == 'U' || data[p] == 'l' || data[p] == 'L')) {
                if (data[p] == 'u' || data[p] == 'U') is_u = true;
                p++;
            }
            if (p < end && is_ident_cont_ch((unsigned char)data[p])) { ok = false; return; }
            if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
            emit(IBC_PUSH_INT, is_u ? 1u : 0u, v);
            return;
        }
        if (is_ident_start_ch(c)) {
            uint32_t ns = p;
            uint64_t h = 14695981039346656037ULL;
            while (p < end && is_ident_cont_ch((unsigned char)data[p])) {
                h ^= (unsigned char)data[p++]; h *= 1099511628211ULL;
            }
            if (p < end && data[p] == '\\') { ok = false; return; } // line-spliced ident
            uint32_t nl = p - ns;
            if (nl > 65535u) { ok = false; return; }
            if (nl == 7u && c == 'd' && dev_streq_cstr(data + ns, 7u, "defined")) {
                skip_ws();
                bool par = false;
                if (p < end && data[p] == '(') { par = true; p++; skip_ws(); }
                if (p >= end || !is_ident_start_ch((unsigned char)data[p])) { ok = false; return; }
                uint32_t ms = p;
                uint64_t mh = 14695981039346656037ULL;
                while (p < end && is_ident_cont_ch((unsigned char)data[p])) {
                    mh ^= (unsigned char)data[p++]; mh *= 1099511628211ULL;
                }
                if (p < end && data[p] == '\\') { ok = false; return; }
                uint32_t ml = p - ms;
                if (par) { skip_ws(); if (p >= end || data[p] != ')') { ok = false; return; } p++; }
                if (ml == 0 || ml > 65535u) { ok = false; return; }
                emit(IBC_PUSH_DEFINED, 0u, mh, ms, (uint16_t)ml);
                return;
            }
            if (c == '_' && nl >= 8u && data[ns + 1] == '_' &&
                ((nl == 8u && (dev_streq_cstr(data + ns, 8u, "__LINE__") || dev_streq_cstr(data + ns, 8u, "__FILE__"))) ||
                 (nl == 11u && dev_streq_cstr(data + ns, 11u, "__COUNTER__")))) {
                ok = false; return;
            }
            skip_ws();
            if (p < end && data[p] == '(') {
                uint32_t arg_s = ++p;
                int pd = 1;
                while (p < end && pd > 0) {
                    char ch = data[p];
                    if (ch == '\\' && p + 1 < end && data[p + 1] == '\n') { p += 2; continue; }
                    if (ch == '"' || ch == '\'' || ch == '\\' || ch == '/') { ok = false; return; }
                    if (ch == '(') pd++;
                    else if (ch == ')') pd--;
                    p++;
                }
                if (pd != 0) { ok = false; return; }
                uint32_t arg_e = p - 1u;

                // 1) __GNUC_PREREQ(maj, min)
                if (nl == 13u && dev_streq_cstr(data + ns, 13u, "__GNUC_PREREQ")) {
                    uint32_t comma = arg_e;
                    for (uint32_t q = arg_s; q < arg_e; q++) if (data[q] == ',') { comma = q; break; }
                    if (comma < arg_e) {
                        PpIfVal majv, minv;
                        if (pp_parse_simple_int_lit(data + arg_s, comma - arg_s, majv) &&
                            pp_parse_simple_int_lit(data + comma + 1u, arg_e - (comma + 1u), minv)) {
                            uint64_t ver = (uint64_t)((majv.val << 16) + minv.val);
                            emit(IBC_CALL_GNUC_PRQ, 0u, ver);
                            return;
                        }
                    }
                    ok = false; return;
                }
                // 2) Linux kconfig IS_ENABLED / IS_BUILTIN / IS_MODULE / IS_REACHABLE(OPT)
                uint8_t kcfg = 0;
                if (nl == 10u && dev_streq_cstr(data + ns, 10u, "IS_ENABLED")) kcfg = IFK_IS_ENABLED;
                else if (nl == 10u && dev_streq_cstr(data + ns, 10u, "IS_BUILTIN")) kcfg = IFK_IS_BUILTIN;
                else if (nl == 9u && dev_streq_cstr(data + ns, 9u, "IS_MODULE")) kcfg = IFK_IS_MODULE;
                else if (nl == 12u && dev_streq_cstr(data + ns, 12u, "IS_REACHABLE")) kcfg = IFK_IS_REACHABLE;
                if (kcfg) {
                    uint32_t as = arg_s, ae = arg_e;
                    while (as < ae && is_space_ch((unsigned char)data[as])) as++;
                    while (ae > as && is_space_ch((unsigned char)data[ae - 1])) ae--;
                    uint32_t al = ae - as;
                    if (al > 0 && al <= 112u && is_ident_start_ch((unsigned char)data[as])) {
                        bool all_id = true;
                        uint64_t oh = 14695981039346656037ULL;
                        for (uint32_t q = as; q < ae; q++) {
                            unsigned char ch = (unsigned char)data[q];
                            if (!is_ident_cont_ch(ch)) { all_id = false; break; }
                            oh ^= ch; oh *= 1099511628211ULL;
                        }
                        if (all_id) {
                            uint64_t mh = oh;
                            const char sfx[7] = {'_','M','O','D','U','L','E'};
                            for (int q = 0; q < 7; q++) { mh ^= (unsigned char)sfx[q]; mh *= 1099511628211ULL; }
                            emit(IBC_CALL_KCFG, kcfg, oh, as, (uint16_t)al);
                            emit(IBC_ARG_HASH2, 0u, mh);
                            return;
                        }
                    }
                    ok = false; return;
                }
                // 3) glibc __GLIBC_USE(F)
                if (nl == 11u && dev_streq_cstr(data + ns, 11u, "__GLIBC_USE")) {
                    uint32_t as = arg_s, ae = arg_e;
                    while (as < ae && is_space_ch((unsigned char)data[as])) as++;
                    while (ae > as && is_space_ch((unsigned char)data[ae - 1])) ae--;
                    uint32_t al = ae - as;
                    if (al > 0 && al <= 112u && is_ident_start_ch((unsigned char)data[as])) {
                        bool all_id = true;
                        uint64_t ph = 14695981039346656037ULL;
                        const char pfx[12] = {'_','_','G','L','I','B','C','_','U','S','E','_'};
                        for (int q = 0; q < 12; q++) { ph ^= (unsigned char)pfx[q]; ph *= 1099511628211ULL; }
                        for (uint32_t q = as; q < ae; q++) {
                            unsigned char ch = (unsigned char)data[q];
                            if (!is_ident_cont_ch(ch)) { all_id = false; break; }
                            ph ^= ch; ph *= 1099511628211ULL;
                        }
                        if (all_id) {
                            emit(IBC_CALL_PFX_PASTE, 0u, ph, as, (uint16_t)al);
                            return;
                        }
                    }
                    ok = false; return;
                }
                // 4) Other function-like call (e.g. __glibc_has_attribute(...), __glibc_clang_prereq(...), __has_builtin(...)):
                // emits IBC_CALL_UNDEF_CHK -> resolves in O(1) if undefined or VMDX_FUNC_CONST_INT, else clean fallback!
                emit(IBC_CALL_UNDEF_CHK, 0u, h, ns, (uint16_t)nl);
                return;
            }
            emit(IBC_PUSH_IDENT, 0u, h, ns, (uint16_t)nl);
            return;
        }
        ok = false;
    }

    __device__ void parse_unary(int depth) {
        skip_ws();
        if (!ok || p >= end) { ok = false; return; }
        char c = data[p];
        if (c == '+') { p++; parse_unary(depth + 1); return; }
        if (c == '-') { p++; parse_unary(depth + 1); emit(IBC_UNARY, 1u); return; }
        if (c == '~') { p++; parse_unary(depth + 1); emit(IBC_UNARY, 2u); return; }
        if (c == '!' && (p + 1 >= end || data[p + 1] != '=')) {
            p++;
            uint32_t before = cnt;
            parse_unary(depth + 1);
            // Fuse `!defined(X)` into single IBC_PUSH_DEFINED(flags^1)!
            if (ok && cnt == before + 1u && out[before].op == IBC_PUSH_DEFINED) {
                out[before].flags ^= 1u;
            } else {
                emit(IBC_UNARY, 3u);
            }
            return;
        }
        parse_primary(depth);
    }
    __device__ void parse_mul(int d) {
        parse_unary(d);
        while (ok) {
            if (match_op("*", 1)) { parse_unary(d); emit(IBC_BINOP, IOP_MUL); }
            else if (match_op("/", 1)) { parse_unary(d); emit(IBC_BINOP, IOP_DIV); }
            else if (match_op("%", 1)) { parse_unary(d); emit(IBC_BINOP, IOP_MOD); }
            else break;
        }
    }
    __device__ void parse_add(int d) {
        parse_mul(d);
        while (ok) {
            if (match_op("+", 1)) { parse_mul(d); emit(IBC_BINOP, IOP_ADD); }
            else if (match_op("-", 1)) { parse_mul(d); emit(IBC_BINOP, IOP_SUB); }
            else break;
        }
    }
    __device__ void parse_shift(int d) {
        parse_add(d);
        while (ok) {
            if (match_op("<<", 2)) { parse_add(d); emit(IBC_BINOP, IOP_SHL); }
            else if (match_op(">>", 2)) { parse_add(d); emit(IBC_BINOP, IOP_SHR); }
            else break;
        }
    }
    __device__ void parse_rel(int d) {
        parse_shift(d);
        while (ok) {
            if (match_op("<=", 2)) { parse_shift(d); emit(IBC_BINOP, IOP_LE); }
            else if (match_op(">=", 2)) { parse_shift(d); emit(IBC_BINOP, IOP_GE); }
            else if (match_op("<", 1)) { parse_shift(d); emit(IBC_BINOP, IOP_LT); }
            else if (match_op(">", 1)) { parse_shift(d); emit(IBC_BINOP, IOP_GT); }
            else break;
        }
    }
    __device__ void parse_eq(int d) {
        parse_rel(d);
        while (ok) {
            if (match_op("==", 2)) { parse_rel(d); emit(IBC_BINOP, IOP_EQ); }
            else if (match_op("!=", 2)) { parse_rel(d); emit(IBC_BINOP, IOP_NE); }
            else break;
        }
    }
    __device__ void parse_bitand(int d) { parse_eq(d); while (ok && match_op("&", 1)) { parse_eq(d); emit(IBC_BINOP, IOP_BAND); } }
    __device__ void parse_bitxor(int d) { parse_bitand(d); while (ok && match_op("^", 1)) { parse_bitand(d); emit(IBC_BINOP, IOP_BXOR); } }
    __device__ void parse_bitor(int d)  { parse_bitxor(d); while (ok && match_op("|", 1)) { parse_bitxor(d); emit(IBC_BINOP, IOP_BOR); } }
    __device__ void parse_land(int d) {
        parse_bitor(d);
        while (ok && match_op("&&", 2)) {
            uint32_t jz = emit(IBC_JZ_KEEP);
            parse_bitor(d);
            emit(IBC_TO_BOOL);
            if (ok) out[jz].aux = cnt;
        }
    }
    __device__ void parse_lor(int d) {
        parse_land(d);
        while (ok && match_op("||", 2)) {
            uint32_t jnz = emit(IBC_JNZ_KEEP);
            parse_land(d);
            emit(IBC_TO_BOOL);
            if (ok) out[jnz].aux = cnt;
        }
    }
    __device__ void parse_ternary(int d) {
        parse_lor(d);
        if (ok && match_op("?", 1)) {
            uint32_t jz = emit(IBC_TERN_JZ);
            parse_expr(d + 1);
            if (!ok || !match_op(":", 1)) { ok = false; return; }
            uint32_t jmp = emit(IBC_JMP);
            if (ok) out[jz].aux = cnt;
            parse_ternary(d + 1);
            if (ok) out[jmp].aux = cnt;
        }
    }
};

__global__ void k_vfs_compile_ifs(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const uint32_t* __restrict__ d_if_list,
    uint32_t num_ifs,
    IfBcInst* __restrict__ d_if_bc,
    uint32_t* __restrict__ d_bc_bump,
    uint32_t max_if_bc)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_ifs) return;
    uint32_t did = d_if_list[idx];
    VfsDirEntry& d = d_dirs[did];
    if (d.kind != DIR_IF && d.kind != DIR_ELIF) return;
    if (d.arg_len == 0 || d.arg_off + d.arg_len > vfs.data_size) return;

    IfBcInst tmp[48];
    IfBcCompiler comp{vfs.d_data, d.arg_off, d.arg_off + d.arg_len, tmp, 0u, 47u, true};
    comp.parse_expr(0);
    comp.skip_ws();
    if (!comp.ok || comp.p != comp.end || comp.cnt == 0) return;
    tmp[comp.cnt++] = {0ULL, 0u, 0u, IBC_END, 0u};

    uint32_t base = atomicAdd(d_bc_bump, comp.cnt);
    if (base + comp.cnt > max_if_bc) return;
    for (uint32_t k = 0; k < comp.cnt; k++) d_if_bc[base + k] = tmp[k];
    d.macro_def_id = base;
}

// Vectorized 240 GB/s template/PCH clone into all TUs in wave (1 block per TU!)
__global__ void k_pp_clone_template(
    const PpTuState* __restrict__ d_tmpl,
    const PpTuState* __restrict__ d_pch_states,
    const int8_t* __restrict__ d_tu_pch_id,
    PpTuState* __restrict__ d_states,
    uint32_t num_tus,
    uint32_t once_words,
    const uint32_t* __restrict__ d_tu_list = nullptr)
{
    uint32_t idx = blockIdx.x;
    if (idx >= num_tus) return;
    uint32_t tu = d_tu_list ? d_tu_list[idx] : idx;
    int8_t pid = d_tu_pch_id ? d_tu_pch_id[tu] : -1;
    const PpTuState& src = (pid >= 0 && d_pch_states) ? d_pch_states[(uint32_t)pid] : d_tmpl[0];
    PpTuState& dst = d_states[tu];

    // Copy hash_head (uint4 vectorized)
    uint32_t h8 = src.hash_cap >> 3;
    const uint4* hs = (const uint4*)src.hash_head;
    uint4*       hd = (uint4*)dst.hash_head;
    for (uint32_t i = threadIdx.x; i < h8; i += blockDim.x) hd[i] = hs[i];

    // Copy active PpMacroVer entries (16B each == uint4!)
    uint32_t nm = src.num_macros;
    const uint4* ms = (const uint4*)src.macros;
    uint4*       md = (uint4*)dst.macros;
    for (uint32_t i = threadIdx.x; i < nm; i += blockDim.x) md[i] = ms[i];

    // Copy 16KB Bloom filter (uint4 vectorized)
    uint32_t b4 = PP_BLOOM_WORDS >> 2;
    const uint4* bs = (const uint4*)src.bloom;
    uint4*       bd = (uint4*)dst.bloom;
    for (uint32_t i = threadIdx.x; i < b4; i += blockDim.x) bd[i] = bs[i];

    // Copy pragma_once bitset
    for (uint32_t i = threadIdx.x; i < once_words; i += blockDim.x) dst.pragma_once[i] = src.pragma_once[i];

    if (threadIdx.x == 0) {
        dst.num_macros = src.num_macros;
        dst.epoch      = src.epoch;
        dst.err_code   = 0;
    }
}

// Save built PCH PpTuState snapshots into persistent cache (1 block per PCH!)
__global__ void k_pp_save_pch_states(
    const PpTuState* __restrict__ d_src_states,
    PpTuState* __restrict__ d_pch_states,
    uint32_t num_pchs,
    uint32_t once_words)
{
    uint32_t k = blockIdx.x;
    if (k >= num_pchs) return;
    const PpTuState& src = d_src_states[k];
    PpTuState& dst = d_pch_states[k];

    uint32_t h8 = src.hash_cap >> 3;
    const uint4* hs = (const uint4*)src.hash_head;
    uint4*       hd = (uint4*)dst.hash_head;
    for (uint32_t i = threadIdx.x; i < h8; i += blockDim.x) hd[i] = hs[i];

    uint32_t nm = (src.num_macros < dst.max_macros) ? src.num_macros : dst.max_macros;
    const uint4* ms = (const uint4*)src.macros;
    uint4*       md = (uint4*)dst.macros;
    for (uint32_t i = threadIdx.x; i < nm; i += blockDim.x) md[i] = ms[i];

    uint32_t b4 = PP_BLOOM_WORDS >> 2;
    const uint4* bs = (const uint4*)src.bloom;
    uint4*       bd = (uint4*)dst.bloom;
    for (uint32_t i = threadIdx.x; i < b4; i += blockDim.x) bd[i] = bs[i];

    for (uint32_t i = threadIdx.x; i < once_words; i += blockDim.x) dst.pragma_once[i] = src.pragma_once[i];

    if (threadIdx.x == 0) {
        dst.num_macros = nm;
        dst.epoch      = src.epoch;
        dst.err_code   = src.err_code;
    }
}

// Zero-recursion fast resolver for common computed `#include MACRO` patterns
// (1) Linux `#include TRACE_INCLUDE(TRACE_INCLUDE_FILE)` (2) `#include SINGLE_OBJ_MACRO` -> `"..."` or `<...>`
// Returns true and sets out_target if resolved soundly, else false (cleanly aborts to k_pp_skeleton).
__device__ __noinline__ bool pp_try_resolve_computed_inc_fast(
    const GpuVfs& vfs, const PpVfsShared& sh, const PpTuState& st,
    int32_t cur_fid, const VfsDirEntry& dir, uint32_t f_data_off, uint32_t f_len,
    bool is_next, int32_t& out_target)
{
    const char* s = vfs.d_data + f_data_off;
    uint32_t rel_end = dir.global_end - f_data_off;
    if (rel_end > f_len) rel_end = f_len;
    uint32_t dp = (dir.global_hash - f_data_off) + 1u;
    while (dp < rel_end && (s[dp] == ' ' || s[dp] == '\t')) dp++;
    while (dp < rel_end && is_ident_cont_ch((unsigned char)s[dp])) dp++;
    uint32_t pe = rel_end;
    while (pe > dp && (s[pe - 1] == '\n' || s[pe - 1] == '\r' || s[pe - 1] == ' ' || s[pe - 1] == '\t')) pe--;
    while (dp < pe && (s[dp] == ' ' || s[dp] == '\t')) dp++;
    if (dp >= pe) return false;
    // Reject comments or line splices conservatively
    for (uint32_t q = dp; q < pe; q++) if (s[q] == '/' || s[q] == '\\') return false;
    uint32_t elen = pe - dp;
    const char* expr = s + dp;

    // Pattern 1: Linux `TRACE_INCLUDE(TRACE_INCLUDE_FILE)`
    if (elen == 33u && dev_streq_cstr(expr, 33u, "TRACE_INCLUDE(TRACE_INCLUDE_FILE)")) {
        int32_t m_ti = pp_bc_lookup_global(st, sh, "TRACE_INCLUDE", 13u, fnv1a_hash("TRACE_INCLUDE", 13u));
        int32_t m_ti2 = pp_bc_lookup_global(st, sh, "__TRACE_INCLUDE", 15u, fnv1a_hash("__TRACE_INCLUDE", 15u));
        int32_t m_tif = pp_bc_lookup_global(st, sh, "TRACE_INCLUDE_FILE", 18u, fnv1a_hash("TRACE_INCLUDE_FILE", 18u));
        if (m_ti < 0 || m_ti2 < 0 || m_tif < 0) return false;
        const VfsMacroDef& d_ti = sh.defs[st.macros[m_ti].def_id];
        const VfsMacroDef& d_ti2 = sh.defs[st.macros[m_ti2].def_id];
        if (d_ti.num_params != 1 || d_ti2.num_params != 1) return false;
        const char* b_ti = sh.text + d_ti.body_off;
        uint32_t bl_ti = d_ti.body_len;
        while (bl_ti > 0 && is_space_ch((unsigned char)*b_ti)) { b_ti++; bl_ti--; }
        while (bl_ti > 0 && is_space_ch((unsigned char)b_ti[bl_ti - 1])) bl_ti--;
        if (bl_ti != 23u || !dev_streq_cstr(b_ti, 23u, "__TRACE_INCLUDE(system)")) return false;

        // Resolve TRACE_INCLUDE_FILE (follow up to 3 single-ident aliases, e.g. TRACE_INCLUDE_FILE -> TRACE_SYSTEM -> sched)
        int32_t cur_m = m_tif;
        const char* sys_s = nullptr;
        uint32_t sys_l = 0u;
        for (int hop = 0; hop < 4; hop++) {
            const VfsMacroDef& dm = sh.defs[st.macros[cur_m].def_id];
            if (dm.num_params >= 0) return false;
            const char* b = sh.text + dm.body_off;
            uint32_t bl = dm.body_len;
            while (bl > 0 && is_space_ch((unsigned char)*b)) { b++; bl--; }
            while (bl > 0 && is_space_ch((unsigned char)b[bl - 1])) bl--;
            if (bl == 0) return false;
            if (dm.extra_flags & VMDX_SINGLE_IDENT) {
                int32_t nm = pp_bc_lookup_global(st, sh, b, bl, fnv1a_hash(b, bl));
                if (nm >= 0 && nm != cur_m && sh.defs[st.macros[nm].def_id].num_params < 0) { cur_m = nm; continue; }
            }
            // Verify simple path/ident token (no nested macros)
            for (uint32_t q = 0; q < bl; q++) {
                unsigned char ch = (unsigned char)b[q];
                if (!is_ident_cont_ch(ch) && ch != '/' && ch != '-' && ch != '.') return false;
            }
            sys_s = b; sys_l = bl;
            break;
        }
        if (!sys_s || sys_l == 0 || sys_l > 128u) return false;

        const char* b2 = sh.text + d_ti2.body_off;
        uint32_t bl2 = d_ti2.body_len;
        while (bl2 > 0 && is_space_ch((unsigned char)*b2)) { b2++; bl2--; }
        while (bl2 > 0 && is_space_ch((unsigned char)b2[bl2 - 1])) bl2--;

        char path[256];
        uint32_t plen = 0u;
        bool quoted = false;
        if (bl2 == 23u && dev_streq_cstr(b2, 23u, "<trace/events/system.h>")) {
            const char* pfx = "trace/events/";
            for (uint32_t q = 0; q < 13u; q++) path[plen++] = pfx[q];
            for (uint32_t q = 0; q < sys_l; q++) path[plen++] = sys_s[q];
            path[plen++] = '.'; path[plen++] = 'h';
            quoted = false;
        } else if (bl2 == 40u && dev_streq_cstr(b2, 40u, "__stringify(TRACE_INCLUDE_PATH/system.h)")) {
            int32_t m_tip = pp_bc_lookup_global(st, sh, "TRACE_INCLUDE_PATH", 18u, fnv1a_hash("TRACE_INCLUDE_PATH", 18u));
            if (m_tip < 0) return false;
            const VfsMacroDef& d_tip = sh.defs[st.macros[m_tip].def_id];
            if (d_tip.num_params >= 0) return false;
            const char* ps = sh.text + d_tip.body_off;
            uint32_t pl = d_tip.body_len;
            while (pl > 0 && is_space_ch((unsigned char)*ps)) { ps++; pl--; }
            while (pl > 0 && is_space_ch((unsigned char)ps[pl - 1])) pl--;
            if (pl == 0 || pl + sys_l + 6u >= 256u) return false;
            for (uint32_t q = 0; q < pl; ) {
                unsigned char ch = (unsigned char)ps[q];
                if (is_ident_start_ch(ch)) {
                    uint32_t j = q + 1;
                    while (j < pl && is_ident_cont_ch((unsigned char)ps[j])) j++;
                    if (pp_bc_lookup_global(st, sh, ps + q, j - q, fnv1a_hash(ps + q, j - q)) >= 0) return false;
                    q = j;
                } else if (ch == '/' || ch == '.' || ch == '-' || is_digit_ch(ch)) {
                    q++;
                } else {
                    return false;
                }
            }
            // Exact match to pp_expand_buffer: object-like TRACE_INCLUDE_PATH emits trailing ' ' before '/'
            for (uint32_t q = 0; q < pl; q++) path[plen++] = ps[q];
            path[plen++] = ' ';
            path[plen++] = '/';
            for (uint32_t q = 0; q < sys_l; q++) path[plen++] = sys_s[q];
            path[plen++] = '.'; path[plen++] = 'h';
            quoted = true;
        } else {
            return false;
        }
        out_target = vfs_resolve_include(vfs, cur_fid, path, plen, quoted, is_next);
        return true;
    }

    // Pattern 2: Single identifier object-like macro expanding to `"..."` or `<...>`
    if (is_ident_start_ch((unsigned char)expr[0])) {
        uint32_t q = 1;
        while (q < elen && is_ident_cont_ch((unsigned char)expr[q])) q++;
        if (q == elen) {
            int32_t mid = pp_bc_lookup_global(st, sh, expr, elen, fnv1a_hash(expr, elen));
            for (int hop = 0; hop < 4 && mid >= 0; hop++) {
                const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
                if (dm.num_params >= 0) return false;
                const char* b = sh.text + dm.body_off;
                uint32_t bl = dm.body_len;
                while (bl > 0 && is_space_ch((unsigned char)*b)) { b++; bl--; }
                while (bl > 0 && is_space_ch((unsigned char)b[bl - 1])) bl--;
                if (bl >= 3u && ((b[0] == '"' && b[bl - 1] == '"') || (b[0] == '<' && b[bl - 1] == '>'))) {
                    bool quoted = (b[0] == '"');
                    out_target = vfs_resolve_include(vfs, cur_fid, b + 1, bl - 2u, quoted, is_next);
                    return true;
                }
                if (dm.extra_flags & VMDX_SINGLE_IDENT) {
                    int32_t nm = pp_bc_lookup_global(st, sh, b, bl, fnv1a_hash(b, bl));
                    if (nm >= 0 && nm != mid) { mid = nm; continue; }
                }
                break;
            }
        }
    }
    return false;
}

// Outlined cold helper for unbalanced-paren continuation scan (keeps k_pp_skeleton_fast hot loop tiny!)
__device__ __noinline__ int pp_scan_paren_bal(const char* s, uint32_t len, int bal, uint32_t& out_close_pos) {
    out_close_pos = UINT32_MAX;
    bool in_lcom = false, in_bcom = false, in_str = false, in_chr = false;
    for (uint32_t p = 0; p < len; p++) {
        char ch = s[p];
        if (in_lcom) { if (ch == '\n') in_lcom = false; continue; }
        if (in_bcom) { if (ch == '*' && p + 1 < len && s[p + 1] == '/') { in_bcom = false; p++; } continue; }
        if (in_str || in_chr) {
            if (ch == '\\' && p + 1 < len) { p++; continue; }
            if ((in_str && ch == '"') || (in_chr && ch == '\'')) { in_str = false; in_chr = false; }
            continue;
        }
        if (ch == '/' && p + 1 < len && s[p + 1] == '/') { in_lcom = true; p++; continue; }
        if (ch == '/' && p + 1 < len && s[p + 1] == '*') { in_bcom = true; p++; continue; }
        if (ch == '"') { in_str = true; continue; }
        if (ch == '\'') { in_chr = true; continue; }
        if (ch == '(') { bal++; }
        else if (ch == ')') {
            if (bal > 0) {
                bal--;
                if (bal == 0 && out_close_pos == UINT32_MAX) {
                    uint32_t q = p + 1;
                    while (q < len && s[q] != '\n') q++;
                    if (q < len) q++;
                    out_close_pos = q;
                    return 0;
                }
            }
        }
    }
    return bal;
}

// 32-lane warp-parallel dep verification for cached p1hdr headers!
__device__ __forceinline__ bool pp_verify_deps_warp(
    uint32_t lane, const PpTuState& st, const PpVfsShared& sh,
    const HdrCacheDep* deps, uint32_t d0, uint32_t dc)
{
    bool ok = true;
    uint32_t hmask = st.hash_cap - 1u;
    for (uint32_t k = lane; k < dc; k += 32u) {
        if (!ok) continue;
        HdrCacheDep dep = deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) {
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
                uint16_t tag = (uint16_t)(dep.hash >> 32);
                while (cur != PP_HASH_EMPTY) {
                    uint4 raw = *(const uint4*)(st.macros + cur);
                    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && sh.defs[raw.x].name_hash == dep.hash) {
                        ok = false; break;
                    }
                    cur = (uint16_t)(raw.w & 0xFFFFu);
                }
            }
        } else {
            if (!bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) { ok = false; continue; }
            uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
            uint16_t tag = (uint16_t)(dep.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(st.macros + cur);
                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dep.def_id) {
                    found = true; break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) ok = false;
        }
    }
    return __all_sync(0xFFFFFFFFu, ok);
}

// Outlined cold Pass 1 recording helpers (keeps k_pp_skeleton_fast main directive loop <40KB for 32KB L0 I-cache!)
__device__ __forceinline__ void pp_rec_push_dep_h(
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok, uint64_t dh, uint32_t ddid)
{
    if (!rec_ok) return;
    for (uint32_t k = 0; k < rec_ndeps; k++) {
        if (rec_deps[k].hash == dh) { if (rec_deps[k].def_id != ddid) rec_ok = false; return; }
    }
    if (rec_ndeps < max_deps) rec_deps[rec_ndeps++] = {dh, ddid, 0u};
    else rec_ok = false;
}

__device__ __noinline__ void pp_rec_if_bc_deps_ni(
    const PpTuState& lst, const PpVfsShared& sh, const char* vfs_data,
    const PpIfFastCache& if_fc, uint32_t bc_off, uint32_t rec_entry_epoch,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok)
{
    const IfBcInst* bc = sh.if_bc + bc_off;
    for (uint32_t q = 0; rec_ok; q++) {
        IfBcInst bi = bc[q];
        if (bi.op == IBC_END) break;
        if (bi.op == IBC_PUSH_DEFINED || bi.op == IBC_PUSH_IDENT || bi.op == IBC_CALL_UNDEF_CHK) {
            int32_t mid = pp_bc_lookup_global(lst, sh, vfs_data + bi.aux, bi.len, bi.val);
            if (mid >= 0) {
                const VfsMacroDef& dm = sh.defs[lst.macros[mid].def_id];
                if (bi.op == IBC_PUSH_IDENT && dm.num_params < 0 && !(dm.flags & VMD_SIMPLE_INT)) rec_ok = false;
                else if (lst.macros[mid].def_epoch <= rec_entry_epoch)
                    pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[mid].def_id);
            } else pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, UINT32_MAX);
        } else if (bi.op == IBC_CALL_GNUC_PRQ) {
            if (if_fc.mid_gnuc >= 0 && lst.macros[if_fc.mid_gnuc].def_epoch <= rec_entry_epoch)
                pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[if_fc.mid_gnuc].def_id].name_hash, lst.macros[if_fc.mid_gnuc].def_id);
            if (if_fc.mid_gnuc_minor >= 0 && lst.macros[if_fc.mid_gnuc_minor].def_epoch <= rec_entry_epoch)
                pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[if_fc.mid_gnuc_minor].def_id].name_hash, lst.macros[if_fc.mid_gnuc_minor].def_id);
        } else if (bi.op == IBC_CALL_KCFG) {
            uint64_t h_mod = bc[++q].val;
            int32_t m1 = pp_bc_lookup_global(lst, sh, vfs_data + bi.aux, bi.len, bi.val);
            if (m1 >= 0) { if (lst.macros[m1].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[m1].def_id); }
            else pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, UINT32_MAX);
            int32_t m2 = pp_bc_lookup_joined(lst, sh, vfs_data + bi.aux, bi.len, h_mod, false);
            if (m2 >= 0) { if (lst.macros[m2].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, h_mod, lst.macros[m2].def_id); }
            else pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, h_mod, UINT32_MAX);
            if (bi.flags == IFK_IS_REACHABLE) rec_ok = false;
        } else if (bi.op == IBC_CALL_PFX_PASTE) {
            int32_t m1 = pp_bc_lookup_joined(lst, sh, vfs_data + bi.aux, bi.len, bi.val, true);
            if (m1 >= 0) { if (lst.macros[m1].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[m1].def_id); }
            else pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, UINT32_MAX);
        }
    }
}

__device__ __noinline__ bool pp_check_if_fb_cache_ni(
    const PpTuState& lst, const PpVfsShared& sh, const PpIfFbCache& iffb, uint32_t b_idx,
    bool rec_this_if, bool rec_child_inc, bool rec_had_undef, uint32_t rec_entry_epoch,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok, bool& out_cond)
{
    if (!iffb.state) return false;
    uint32_t hmask = lst.hash_cap - 1u;
    for (uint32_t w = 0; w < 2u; w++) {
        uint32_t sl = b_idx * 2u + w;
        if (ld_acquire_u32(iffb.state + sl) != 2u) continue;
        PpIfFbMeta fm = iffb.meta[sl];
        if (pp_verify_dep_list_serial(lst, sh, iffb.deps, fm.dep_off, fm.dep_cnt)) {
            out_cond = (fm.res_bool != 0);
            if (rec_this_if) {
                if (rec_child_inc || rec_had_undef) rec_ok = false;
                else {
                    for (uint32_t dk_i = 0; dk_i < fm.dep_cnt && rec_ok; dk_i++) {
                        HdrCacheDep dp = iffb.deps[fm.dep_off + dk_i];
                        if (dp.def_id == UINT32_MAX) {
                            pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, UINT32_MAX);
                        } else {
                            uint16_t cur = lst.hash_head[(uint32_t)(dp.hash & hmask)];
                            uint16_t tag = (uint16_t)(dp.hash >> 32);
                            while (cur != PP_HASH_EMPTY) {
                                uint4 raw = *(const uint4*)(lst.macros + cur);
                                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dp.def_id) {
                                    if (raw.y <= rec_entry_epoch)
                                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, dp.def_id);
                                    break;
                                }
                                cur = (uint16_t)(raw.w & 0xFFFFu);
                            }
                        }
                    }
                }
            }
            return true;
        }
    }
    return false;
}

__device__ __noinline__ bool pp_rec_child_p1_deps_ni(
    const PpTuState& lst, const PpVfsShared& sh, const PpP1HdrCache& p1h,
    int32_t target, uint64_t guard_hash, uint32_t rec_entry_epoch,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps,
    bool& rec_ok, bool& rec_had_undef)
{
    PpP1HdrMeta tm = p1h.meta[target];
    uint32_t tdc = tm.dep_cnt & 0x7FFFFFFFu;
    if (!pp_verify_dep_list_serial(lst, sh, p1h.deps, tm.dep_off, tdc)) return false;
    if (tm.dep_cnt & 0x80000000u) rec_had_undef = true;
    pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, guard_hash, UINT32_MAX);
    uint32_t hmask = lst.hash_cap - 1u;
    for (uint32_t dk_i = 0; dk_i < tdc && rec_ok; dk_i++) {
        HdrCacheDep dp = p1h.deps[tm.dep_off + dk_i];
        if (dp.def_id == UINT32_MAX) {
            pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, UINT32_MAX);
        } else {
            uint16_t cur = lst.hash_head[(uint32_t)(dp.hash & hmask)];
            uint16_t tag = (uint16_t)(dp.hash >> 32);
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(lst.macros + cur);
                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dp.def_id) {
                    if (raw.y <= rec_entry_epoch)
                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, dp.def_id);
                    break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
        }
    }
    return true;
}

__device__ __noinline__ void pp_commit_p1hdr_ni(
    PpP1HdrCache p1h, int32_t rec_fid, const PpP1Act* rec_acts, uint32_t rec_nacts,
    const HdrCacheDep* rec_deps, uint32_t rec_ndeps, bool rec_had_undef)
{
    uint32_t aoff = (rec_nacts > 0) ? atomicAdd(p1h.bumps + 0, rec_nacts) : 0u;
    uint32_t doff = (rec_ndeps > 0) ? atomicAdd(p1h.bumps + 1, rec_ndeps) : 0u;
    if (aoff + rec_nacts <= p1h.acts_cap && doff + rec_ndeps <= p1h.deps_cap) {
        for (uint32_t k = 0; k < rec_nacts; k++) p1h.acts[aoff + k] = rec_acts[k];
        for (uint32_t k = 0; k < rec_ndeps; k++) p1h.deps[doff + k] = rec_deps[k];
        p1h.meta[rec_fid] = {aoff, rec_nacts, doff, rec_ndeps | (rec_had_undef ? 0x80000000u : 0u)};
        __threadfence();
        st_release_u32(p1h.state + rec_fid, 2u);
        if (p1h.bumps) atomicAdd(p1h.bumps + 3, 1u);
    } else {
        st_release_u32(p1h.state + rec_fid, 3u);
    }
}

// ============================================================
// ULTRA-LEAN Pass 1 Fast Kernel (~30KB SASS vs 608KB! ZERO macro-expander bloat!
// 32-lane Warp-Parallel p1hdr DEF+CHUNK Batch Replay + Dep-Verified IfFbCache!)
// Any TU hitting computed #include MACRO or uncached #if fallback cleanly aborts to k_pp_skeleton!
// ============================================================
__global__ __launch_bounds__(32, 2) void k_pp_skeleton_fast(
    GpuVfs vfs, PpVfsShared sh,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    uint32_t* __restrict__ d_next_tu,
    PpTuState* __restrict__ d_states,
    char* __restrict__ d_scratch_all,
    uint32_t scratch_per_worker,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_start,
    const uint32_t* __restrict__ d_fdir_end,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    PpChunk* __restrict__ d_chunks,
    uint32_t* __restrict__ d_tu_chunk_counts,
    uint32_t max_chunks_per_tu,
    const int8_t* __restrict__ d_tu_pch_id,
    uint32_t* d_p1_prof,
    PpP1HdrCache p1h,
    PpIfFbCache iffb,
    uint32_t once_words,
    uint32_t* __restrict__ d_fb_tus,
    uint32_t* __restrict__ d_num_fb,
    uint32_t* __restrict__ d_fb_diag = nullptr)
{
    __shared__ alignas(16) uint16_t s_hash_head[8192];
    __shared__ alignas(16) uint32_t s_bloom[PP_BLOOM_WORDS];
    __shared__ uint32_t             s_once[256];
    __shared__ int64_t              s_if_vals[16];
    __shared__ PpIncFrame           inc_stk[PP_MAX_INC_DEPTH];
    __shared__ uint32_t             if_endif_stk[PP_MAX_IF_DEPTH];
    __shared__ uint32_t             s_tu;
    __shared__ uint32_t             s_ctrl[8]; // [0]=inc_sp, [1]=nchunks, [2]=epoch, [3]=num_macros, [4]=err_code, [5]=abort_fb, [6]=pending_push_fid, [7]=warp_dep_ok

    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    PpScratch scr{d_scratch_all + (size_t)wid * scratch_per_worker, 0, scratch_per_worker};

    while (true) {
        if (lane == 0) s_tu = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t tu = s_tu;
        if (tu >= num_tus) break;

        PpTuState g_st = d_states[tu];
        bool use_shash = (g_st.hash_cap <= 8192u && (g_st.hash_cap & 7u) == 0u);
        bool use_sonce = (once_words > 0u && once_words <= 256u);
        if (!use_shash) {
            if (lane == 0) d_fb_tus[atomicAdd(d_num_fb, 1u)] = tu;
            __syncwarp();
            continue;
        }

        // 100% coalesced uint4 SMEM load
        {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)g_st.hash_head;
            uint4*       dst_h = (uint4*)s_hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
            const uint4* src_b = (const uint4*)g_st.bloom;
            uint4*       dst_b = (uint4*)s_bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
            if (use_sonce) {
                for (uint32_t i = lane; i < once_words; i += 32u) s_once[i] = g_st.pragma_once[i];
            }
        }
        __syncwarp();

        PpTuState lst = g_st;
        lst.hash_head = s_hash_head;
        lst.bloom     = s_bloom;
        if (use_sonce) lst.pragma_once = s_once;
        PpChunk* my_chunks = d_chunks + (size_t)tu * max_chunks_per_tu;
        int32_t  root_fid  = d_tus[tu].vfs_file_id;
        uint32_t chunk_lim = (max_chunks_per_tu > 0) ? (max_chunks_per_tu - 1u) : 0u;
        uint32_t hmask     = lst.hash_cap - 1u;

        // Per-TU scalar state (lane 0 owns during scalar mode; synced across warp via s_ctrl)
        uint64_t t_tu0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
        uint64_t t_gap = 0, t_def = 0, t_inc = 0, t_if = 0;
        uint32_t n_dirs_vis = 0, n_inc_vis = 0, n_gap_bytes = 0, n_if_dir = 0;
        int      inc_sp = 0, if_sp = 0;
        uint32_t nchunks = 0, total_includes = 0;
        PpIfFastCache if_fc;
        if_fc.init();

        int      cont_pbal   = 0;
        int32_t  cont_fid    = -1;
        uint32_t cont_leader = UINT32_MAX;
        uint32_t cont_bytes  = 0;

        int32_t      rec_fid         = -1;
        int          rec_sp          = -1;
        int          rec_entry_if_sp = 0;
        uint32_t     rec_entry_epoch = 0;
        uint32_t     rec_smark       = 0;
        PpP1Act*     rec_acts        = nullptr;
        HdrCacheDep* rec_deps        = nullptr;
        uint32_t     rec_nacts       = 0;
        uint32_t     rec_ndeps       = 0;
        bool         rec_ok          = false;
        bool         rec_child_inc   = false;
        bool         rec_had_undef   = false;
        bool         rec_retry_child = false;
        static constexpr uint32_t P1_MAX_REC_ACTS = 4096u;
        static constexpr uint32_t P1_MAX_REC_DEPS = 192u;

        auto rec_push_act = [&](uint64_t w0, uint32_t w1, uint32_t w2) {
            if (!rec_ok) return;
            if (rec_nacts < P1_MAX_REC_ACTS) rec_acts[rec_nacts++] = {w0, w1, w2};
            else rec_ok = false;
        };
        auto rec_push_dep = [&](uint64_t dh, uint32_t ddid) {
            if (!rec_ok) return;
            for (uint32_t k = 0; k < rec_ndeps; k++) {
                if (rec_deps[k].hash == dh) { if (rec_deps[k].def_id != ddid) rec_ok = false; return; }
            }
            if (rec_ndeps < P1_MAX_REC_DEPS) rec_deps[rec_ndeps++] = {dh, ddid, 0u};
            else rec_ok = false;
        };
        auto emit_chunk = [&](int32_t fid, uint32_t global_off, uint32_t len, uint32_t lstart, uint32_t cflags, uint32_t cache_did = UINT32_MAX) {
            if (!(cflags & (CHK_TU_END | CHK_TMPL_BLOB)) && len == 0) return;
            uint32_t limit = (cflags & CHK_TU_END) ? max_chunks_per_tu : chunk_lim;
            if (nchunks < limit) {
                PpChunk& c = my_chunks[nchunks++];
                c.tu_id = tu; c.file_id = fid; c.src_off = global_off; c.src_len = len;
                c.line_start = lstart; c.epoch = lst.epoch; c.flags = cflags; c.dir_id = cache_did;
            }
        };
        auto emit_gap_with_cont = [&](const PpIncFrame& fr, uint32_t rel_s, uint32_t rel_e, uint32_t line_s, uint8_t gflags, uint32_t cur_did, bool before_cond_dir) {
            if (rel_e <= rel_s || (gflags & GAP_WS_ONLY)) return;
            const char* fdata = vfs.d_data + fr.data_off;
            if (cont_pbal > 0 && fr.file_id == cont_fid && cont_leader < nchunks) {
                if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                uint32_t close_rel = UINT32_MAX;
                int nbal = pp_scan_paren_bal(fdata + rel_s, rel_e - rel_s, cont_pbal, close_rel);
                if (close_rel != UINT32_MAX && cont_bytes + close_rel <= 49152u) {
                    emit_chunk(fr.file_id, fr.data_off + rel_s, close_rel, line_s, CHK_CONT_PREV, UINT32_MAX);
                    my_chunks[cont_leader].epoch = lst.epoch;
                    cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
                    for (uint32_t p = rel_s; p < rel_s + close_rel; p++) if (fdata[p] == '\n') line_s++;
                    rel_s += close_rel;
                    cur_did = UINT32_MAX; gflags = 0;
                    if (rel_s >= rel_e) return;
                } else if (close_rel == UINT32_MAX && cont_bytes + (rel_e - rel_s) <= 49152u) {
                    emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, CHK_CONT_PREV, UINT32_MAX);
                    my_chunks[cont_leader].epoch = lst.epoch;
                    cont_pbal = nbal;
                    cont_bytes += (rel_e - rel_s);
                    return;
                } else {
                    cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
                }
            }
            uint32_t prev_nc = nchunks;
            {
                uint32_t cflags = (gflags & GAP_RAW_COPY_SAFE) ? CHK_RAW_COPY_SAFE : CHK_NORMAL;
                bool is_hdr = (fr.file_id >= 0 && fr.file_id != root_fid);
                if (is_hdr && !(cflags & CHK_RAW_COPY_SAFE)) cflags |= CHK_CACHEABLE;
                emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, cflags, cur_did);
            }
            if (before_cond_dir && cont_pbal == 0 && nchunks > prev_nc && ((gflags & GAP_UNBAL_OPEN_PAREN) != 0)) {
                if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                PpChunk& lc = my_chunks[nchunks - 1];
                if (lc.src_len > 0 && lc.src_len <= 49152u && !(lc.flags & (CHK_TMPL_BLOB | CHK_TU_END))) {
                    int b = (int)(gflags >> 4);
                    if (b == 0 || b >= 15) {
                        uint32_t dummy_close = UINT32_MAX;
                        b = pp_scan_paren_bal(vfs.d_data + lc.src_off, lc.src_len, 0, dummy_close);
                        if (dummy_close != UINT32_MAX) {
                            uint32_t pos = dummy_close; b = 0;
                            while (pos < lc.src_len) {
                                uint32_t sub_c = UINT32_MAX;
                                b = pp_scan_paren_bal(vfs.d_data + lc.src_off + pos, lc.src_len - pos, 0, sub_c);
                                if (sub_c == UINT32_MAX) break;
                                pos += sub_c; b = 0;
                            }
                        }
                    }
                    if (b > 0) {
                        lc.flags  = (lc.flags & ~(CHK_RAW_COPY_SAFE | CHK_CACHEABLE)) | CHK_HAS_CONT;
                        lc.dir_id = UINT32_MAX;
                        cont_pbal = b; cont_fid = fr.file_id; cont_leader = nchunks - 1; cont_bytes = lc.src_len;
                    }
                }
            }
            if (rec_ok && inc_sp - 1 == rec_sp && nchunks > prev_nc) {
                const PpChunk& ec = my_chunks[nchunks - 1];
                if (ec.line_start < 0x1000000u && !(ec.flags & (CHK_HAS_CONT | CHK_CONT_PREV | CHK_TU_END | CHK_TMPL_BLOB))) {
                    uint64_t w0 = ((uint64_t)ec.src_len << 32) | (uint64_t)ec.src_off;
                    uint32_t w2 = (ec.line_start & 0xFFFFFFu) | ((ec.flags & 0xFu) << 24) | ((uint32_t)P1ACT_CHUNK << 28);
                    rec_push_act(w0, ec.dir_id, w2);
                } else {
                    rec_ok = false;
                }
            }
        };
        auto push_file_scalar = [&](int32_t fid, bool warp_checked_hit = false) {
            if (inc_sp < (int)PP_MAX_INC_DEPTH && total_includes < 8192) {
                int same_cnt = 0;
                for (int k = 0; k < inc_sp; k++) if (inc_stk[k].file_id == fid) same_cnt++;
                if (same_cnt >= 2) return;
                total_includes++;
                const VfsFileEntry& f = vfs.d_files[fid];
                uint32_t ds = d_fdir_start[fid], de = d_fdir_end[fid];
                if (p1h.state && cont_pbal == 0 && fid >= 0 && fid != root_fid && d_file_pure_guard[fid]) {
                    uint32_t st_h = ld_acquire_u32(p1h.state + fid);
                    if (st_h == 2u) {
                        PpP1HdrMeta meta = p1h.meta[fid];
                        uint32_t dc = meta.dep_cnt & 0x7FFFFFFFu;
                        if (warp_checked_hit || pp_verify_dep_list_serial(lst, sh, p1h.deps, meta.dep_off, dc)) {
                            if (p1h.bumps) atomicAdd(p1h.bumps + 2, 1u);
                            if (meta.act_cnt > 0) {
                                inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, 0, 0, 0, meta.act_off, meta.act_off + meta.act_cnt};
                            }
                            return;
                        }
                    } else if (st_h == 0u && rec_fid < 0 && (de - ds) >= 2u && atomicCAS(p1h.state + fid, 0u, 1u) == 0u) {
                        rec_smark = scr.mark();
                        uint32_t acap = 0, dcap = 0;
                        rec_acts = (PpP1Act*)scr.alloc(P1_MAX_REC_ACTS * sizeof(PpP1Act), acap);
                        rec_deps = (HdrCacheDep*)scr.alloc(P1_MAX_REC_DEPS * sizeof(HdrCacheDep), dcap);
                        if (acap >= P1_MAX_REC_ACTS * sizeof(PpP1Act) && dcap >= P1_MAX_REC_DEPS * sizeof(HdrCacheDep)) {
                            rec_fid = fid; rec_sp = inc_sp; rec_entry_if_sp = if_sp; rec_entry_epoch = lst.epoch;
                            rec_nacts = 0; rec_ndeps = 0; rec_ok = true; rec_child_inc = false; rec_had_undef = false; rec_retry_child = false;
                        } else {
                            scr.restore(rec_smark);
                            st_release_u32(p1h.state + fid, 3u);
                        }
                    }
                }
                inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, ds, de, d_fbase_nl[fid], 0u, 0u};
            }
        };

        if (lane == 0) {
            scr.pos = 0;
            bool skip_tmpl = (d_tu_pch_id && d_tu_pch_id[tu] >= 0);
            if (!skip_tmpl && sh.tmpl_pp_len > 0) emit_chunk(-1, 0, sh.tmpl_pp_len, 1, CHK_TMPL_BLOB);
            push_file_scalar(root_fid);
            s_ctrl[0] = (uint32_t)inc_sp;
            s_ctrl[1] = nchunks;
            s_ctrl[2] = lst.epoch;
            s_ctrl[3] = lst.num_macros;
            s_ctrl[4] = (uint32_t)lst.err_code;
            s_ctrl[5] = 0u; // abort_fb
            s_ctrl[6] = 0u; // warp_def_mode
        }
        __syncwarp();

        // Main warp-cooperative loop: uniform dispatch between Warp-Parallel p1hdr Replay, Warp-Parallel DIR_DEFINE Batch & Scalar VFS Directives!
        while (s_ctrl[0] > 0u && s_ctrl[5] == 0u) {
            int cur_sp = (int)s_ctrl[0];
            uint32_t top_aend = inc_stk[cur_sp - 1].act_end;

            if (s_ctrl[6] != 0u) {
                // ===== 32-LANE WARP-PARALLEL CONSECUTIVE DIR_DEFINE BATCH ENGINE (non-p1hdr files like sqlite3.c!) =====
                PpIncFrame& fr = inc_stk[cur_sp - 1];
                uint32_t didx   = fr.dir_idx;
                uint32_t dend   = fr.dir_end;
                uint32_t cur_ep = s_ctrl[2];
                uint32_t cur_nm = s_ctrl[3];
                PpMacroVer* macros = lst.macros;
                uint32_t max_m = (lst.max_macros < 65534u) ? lst.max_macros : 65534u;
                bool first_batch = true;
                uint32_t last_did = UINT32_MAX;

                while (didx < dend) {
                    bool in_r = (didx + lane < dend);
                    VfsDirEntry d{};
                    bool is_def = false;
                    if (in_r) {
                        d = d_dirs[didx + lane];
                        is_def = (d.kind == DIR_DEFINE && d.macro_def_id != UINT32_MAX &&
                                  ((first_batch && lane == 0u) || (d.gap_flags & GAP_WS_ONLY)));
                    }
                    uint32_t non_def_m = __ballot_sync(0xFFFFFFFFu, !is_def);
                    uint32_t run = non_def_m ? (uint32_t)(__ffs(non_def_m) - 1) : 32u;
                    if (run < 2u) break;

                    uint64_t t0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
                    bool active = (lane < run);
                    uint64_t nh = d.arg_hash;
                    uint32_t b  = (uint32_t)(nh & hmask);
                    uint16_t head = PP_HASH_EMPTY;
                    uint16_t tag  = (uint16_t)(nh >> 32);
                    bool bad_def = false;
                    if (active) {
                        head = s_hash_head[b];
                        if (head != PP_HASH_EMPTY && bloom_test(s_bloom, PP_BLOOM_MASK, nh)) {
                            uint16_t cur = head;
                            while (cur != PP_HASH_EMPTY) {
                                uint4 raw = *(const uint4*)(macros + cur);
                                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag) {
                                    bad_def = true; break;
                                }
                                cur = (uint16_t)(raw.w & 0xFFFFu);
                            }
                        }
                    }
                    uint32_t bkey   = active ? b : (0x80000000u | lane);
                    uint32_t same_b = __match_any_sync(0xFFFFFFFFu, bkey);
                    uint32_t lt_m   = (1u << lane) - 1u;
                    bool dup_b      = active && ((same_b & lt_m) != 0u);
                    uint32_t bad_m  = __ballot_sync(0xFFFFFFFFu, (!active) || bad_def || dup_b);
                    uint32_t par_cnt = bad_m ? (uint32_t)(__ffs(bad_m) - 1) : 32u;

                    if (par_cnt == 0u || cur_nm + par_cnt > max_m) break;

                    if (lane < par_cnt) {
                        uint32_t ep  = cur_ep + 1u + lane;
                        uint32_t mid = cur_nm + lane;
                        *(uint4*)&macros[mid] = make_uint4(d.macro_def_id, ep, UINT32_MAX, (uint32_t)head | ((uint32_t)tag << 16));
                        s_hash_head[b] = (uint16_t)mid;
                        bloom_set_atomic(s_bloom, PP_BLOOM_MASK, nh);
                    }
                    cur_ep += par_cnt;
                    cur_nm += par_cnt;
                    last_did = didx + par_cnt - 1u;
                    didx += par_cnt;
                    first_batch = false;
                    if (lane == 0 && d_p1_prof) {
                        t_def += clock64() - t0;
                        n_dirs_vis += par_cnt;
                    }
                    __syncwarp();
                    if (par_cnt < 32u) break;
                }
                if (lane == 0) {
                    if (last_did != UINT32_MAX) {
                        const VfsDirEntry& ld = d_dirs[last_did];
                        uint32_t rel_end = ld.global_end - fr.data_off;
                        if (rel_end > fr.len) rel_end = fr.len;
                        fr.pos = rel_end;
                        fr.line = (ld.end_global_nl - fr.base_nl) + 1u;
                        fr.dir_idx = didx;
                    } else {
                        // Collision on very first define -> install serially so scalar loop makes progress!
                        uint32_t cur_did = fr.dir_idx++;
                        const VfsDirEntry& d0 = d_dirs[cur_did];
                        uint32_t rel_end = d0.global_end - fr.data_off;
                        if (rel_end > fr.len) rel_end = fr.len;
                        fr.pos = rel_end;
                        fr.line = (d0.end_global_nl - fr.base_nl) + 1u;
                        lst.epoch = cur_ep; lst.num_macros = cur_nm;
                        uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                        pp_install_macro_def(lst, sh, d0.macro_def_id, d0.arg_hash);
                        if (d_p1_prof) { t_def += clock64() - td0; n_dirs_vis++; }
                        cur_ep = lst.epoch; cur_nm = lst.num_macros;
                    }
                    lst.epoch = cur_ep; lst.num_macros = cur_nm;
                    s_ctrl[2] = cur_ep;
                    s_ctrl[3] = cur_nm;
                    s_ctrl[6] = 0u;
                }
                __syncwarp();
                continue;
            }

            if (top_aend > 0u) {
                // ===== 32-LANE WARP-PARALLEL p1hdr REPLAY ENGINE =====
                uint32_t aidx   = inc_stk[cur_sp - 1].act_idx;
                uint32_t aend   = top_aend;
                int32_t  rfid   = inc_stk[cur_sp - 1].file_id;
                uint32_t cur_nc = s_ctrl[1];
                uint32_t cur_ep = s_ctrl[2];
                uint32_t cur_nm = s_ctrl[3];
                const PpP1Act* acts = p1h.acts;
                PpMacroVer* macros  = lst.macros;
                uint32_t max_m = (lst.max_macros < 65534u) ? lst.max_macros : 65534u;
                bool pushed_child = false;

                while (aidx < aend) {
                    // Coalesced 32-lane uint4 load of up to 32 consecutive PpP1Acts!
                    bool in_r = (aidx + lane < aend);
                    PpP1Act act = in_r ? acts[aidx + lane] : PpP1Act{0ULL, 0u, 0xF0000000u};
                    uint8_t ak  = in_r ? (uint8_t)(act.w2 >> 28) : 255u;
                    bool is_par = (ak == P1ACT_DEF || ak == P1ACT_CHUNK);
                    uint32_t non_par_m = __ballot_sync(0xFFFFFFFFu, !is_par);
                    uint32_t run = non_par_m ? (uint32_t)(__ffs(non_par_m) - 1) : 32u;

                    if (run >= 2u) {
                        uint64_t t0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
                        bool is_def = (lane < run && ak == P1ACT_DEF);
                        uint64_t nh = act.w0;
                        uint32_t b  = (uint32_t)(nh & hmask);
                        uint16_t head = PP_HASH_EMPTY;
                        uint16_t tag  = (uint16_t)(nh >> 32);
                        bool bad_def = false;
                        if (is_def) {
                            head = s_hash_head[b];
                            if (head != PP_HASH_EMPTY && bloom_test(s_bloom, PP_BLOOM_MASK, nh)) {
                                // Parallel chain tag check: rejects 99.998% of Bloom FPs without sh.defs loads!
                                uint16_t cur = head;
                                while (cur != PP_HASH_EMPTY) {
                                    uint4 raw = *(const uint4*)(macros + cur);
                                    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag) {
                                        bad_def = true; break;
                                    }
                                    cur = (uint16_t)(raw.w & 0xFFFFu);
                                }
                            }
                        }
                        // Intra-batch hash-bucket collision check via Ampere __match_any_sync!
                        uint32_t bkey   = is_def ? b : (0x80000000u | lane);
                        uint32_t same_b = __match_any_sync(0xFFFFFFFFu, bkey);
                        uint32_t lt_m   = (1u << lane) - 1u;
                        bool dup_b      = is_def && ((same_b & lt_m) != 0u);
                        uint32_t bad_m  = __ballot_sync(0xFFFFFFFFu, (lane >= run) || bad_def || dup_b);
                        uint32_t par_cnt = bad_m ? (uint32_t)(__ffs(bad_m) - 1) : 32u;

                        if (par_cnt >= 1u) {
                            uint32_t def_m = __ballot_sync(0xFFFFFFFFu, lane < par_cnt && ak == P1ACT_DEF);
                            uint32_t chk_m = __ballot_sync(0xFFFFFFFFu, lane < par_cnt && ak == P1ACT_CHUNK);
                            uint32_t tot_d = (uint32_t)__popc(def_m);
                            uint32_t tot_c = (uint32_t)__popc(chk_m);
                            if (cur_nm + tot_d <= max_m) {
                                uint32_t d_bef = (uint32_t)__popc(def_m & lt_m);
                                uint32_t c_bef = (uint32_t)__popc(chk_m & lt_m);
                                if (lane < par_cnt && ak == P1ACT_DEF) {
                                    uint32_t ep  = cur_ep + 1u + d_bef;
                                    uint32_t mid = cur_nm + d_bef;
                                    *(uint4*)&macros[mid] = make_uint4(act.w1, ep, UINT32_MAX, (uint32_t)head | ((uint32_t)tag << 16));
                                    s_hash_head[b] = (uint16_t)mid;
                                    bloom_set_atomic(s_bloom, PP_BLOOM_MASK, nh);
                                } else if (lane < par_cnt && ak == P1ACT_CHUNK) {
                                    uint32_t cidx = cur_nc + c_bef;
                                    if (cidx < chunk_lim) {
                                        PpChunk& c = my_chunks[cidx];
                                        c.tu_id      = tu;
                                        c.file_id    = rfid;
                                        c.src_off    = (uint32_t)(act.w0 & 0xFFFFFFFFULL);
                                        c.src_len    = (uint32_t)(act.w0 >> 32);
                                        c.line_start = act.w2 & 0xFFFFFFu;
                                        c.epoch      = cur_ep + d_bef;
                                        c.flags      = (act.w2 >> 24) & 0xFu;
                                        c.dir_id     = act.w1;
                                    }
                                }
                                cur_ep += tot_d;
                                cur_nm += tot_d;
                                if (cur_nc + tot_c <= chunk_lim) cur_nc += tot_c;
                                else cur_nc = chunk_lim;
                                aidx += par_cnt;
                                if (lane == 0 && d_p1_prof && tot_d > 0u) t_def += clock64() - t0;
                                __syncwarp();
                                continue;
                            }
                        }
                    }

                    // Scalar fallback for 1 action at `aidx` (P1ACT_INC, P1ACT_UNDEF, P1ACT_PRAGMA_PACK, or colliding DEF)
                    uint8_t ak0 = (uint8_t)(__shfl_sync(0xFFFFFFFFu, (uint32_t)ak, 0));
                    if (ak0 == P1ACT_INC) {
                        int32_t target = (int32_t)(uint32_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)act.w0, 0);
                        uint32_t w2_0  = __shfl_sync(0xFFFFFFFFu, act.w2, 0);
                        bool pre_verified = ((w2_0 & (1u << 27)) != 0u);
                        uint32_t need_push = 0u;
                        uint32_t p1_ready  = 0u;
                        uint32_t dep_off = 0u, dep_cnt = 0u;
                        uint64_t ti0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
                        if (lane == 0) {
                            lst.epoch = cur_ep; lst.num_macros = cur_nm; nchunks = cur_nc;
                            if (d_p1_prof) n_inc_vis++;
                            uint32_t word = (uint32_t)target >> 5;
                            uint32_t bit  = 1u << ((uint32_t)target & 31);
                            if (pre_verified && !(lst.pragma_once[word] & bit)) {
                                // Parent p1hdr deps ALREADY proved target guard absent & all target deps match!
                                // Zero guard lookup, zero redundant warp dep-check!
                                if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                need_push = 2u; // 2 = push directly with warp_checked_hit=true!
                            } else if (!(lst.pragma_once[word] & bit)) {
                                const VfsFileEntry& tf = vfs.d_files[target];
                                bool guarded = (tf.guard_hash != 0 &&
                                                pp_bc_lookup_global(lst, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash) >= 0);
                                if (guarded) {
                                    if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                } else {
                                    if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                    need_push = 1u;
                                    if (p1h.state && cont_pbal == 0 && target >= 0 && target != root_fid && d_file_pure_guard[target] &&
                                        ld_acquire_u32(p1h.state + target) == 2u) {
                                        PpP1HdrMeta meta = p1h.meta[target];
                                        p1_ready = 1u; dep_off = meta.dep_off; dep_cnt = meta.dep_cnt & 0x7FFFFFFFu;
                                    }
                                }
                            }
                        }
                        need_push = __shfl_sync(0xFFFFFFFFu, need_push, 0);
                        aidx++;
                        if (need_push) {
                            bool dep_ok = (need_push == 2u);
                            if (!dep_ok) {
                                p1_ready = __shfl_sync(0xFFFFFFFFu, p1_ready, 0);
                                if (p1_ready) {
                                    dep_off = __shfl_sync(0xFFFFFFFFu, dep_off, 0);
                                    dep_cnt = __shfl_sync(0xFFFFFFFFu, dep_cnt, 0);
                                    dep_ok = (dep_cnt == 0u) ? true : pp_verify_deps_warp(lane, lst, sh, p1h.deps, dep_off, dep_cnt);
                                }
                            }
                            if (lane == 0) {
                                inc_stk[cur_sp - 1].act_idx = aidx;
                                push_file_scalar(target, dep_ok);
                                if (d_p1_prof) t_inc += clock64() - ti0;
                                s_ctrl[0] = (uint32_t)inc_sp;
                                s_ctrl[1] = nchunks;
                                s_ctrl[2] = lst.epoch;
                                s_ctrl[3] = lst.num_macros;
                            }
                            __syncwarp();
                            pushed_child = true;
                            break;
                        } else {
                            if (lane == 0 && d_p1_prof) t_inc += clock64() - ti0;
                        }
                    } else {
                        if (lane == 0) {
                            lst.epoch = cur_ep; lst.num_macros = cur_nm; nchunks = cur_nc;
                            if (ak0 == P1ACT_DEF) {
                                uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                                pp_install_macro_def(lst, sh, act.w1, act.w0);
                                if (d_p1_prof) t_def += clock64() - td0;
                            } else if (ak0 == P1ACT_CHUNK) {
                                emit_chunk(rfid, (uint32_t)(act.w0 & 0xFFFFFFFFULL), (uint32_t)(act.w0 >> 32),
                                           act.w2 & 0xFFFFFFu, (act.w2 >> 24) & 0xFu, act.w1);
                            } else if (ak0 == P1ACT_UNDEF) {
                                uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                                pp_undef_macro(lst, sh, vfs.d_data + act.w1, act.w2 & 0xFFFFFFu, act.w0);
                                if (d_p1_prof) t_def += clock64() - td0;
                            } else if (ak0 == P1ACT_PRAGMA_PACK) {
                                emit_chunk(rfid, (uint32_t)(act.w0 & 0xFFFFFFFFULL), (uint32_t)(act.w0 >> 32),
                                           act.w2 & 0xFFFFFFu, CHK_RAW_COPY_SAFE, UINT32_MAX);
                            }
                            cur_ep = lst.epoch; cur_nm = lst.num_macros; cur_nc = nchunks;
                        }
                        cur_ep = __shfl_sync(0xFFFFFFFFu, cur_ep, 0);
                        cur_nm = __shfl_sync(0xFFFFFFFFu, cur_nm, 0);
                        cur_nc = __shfl_sync(0xFFFFFFFFu, cur_nc, 0);
                        aidx++;
                        __syncwarp();
                    }
                }
                if (!pushed_child) {
                    if (lane == 0) {
                        inc_sp--;
                        lst.epoch = cur_ep; lst.num_macros = cur_nm; nchunks = cur_nc;
                        s_ctrl[0] = (uint32_t)inc_sp;
                        s_ctrl[1] = nchunks;
                        s_ctrl[2] = lst.epoch;
                        s_ctrl[3] = lst.num_macros;
                    }
                    __syncwarp();
                }
                continue;
            }

            // ===== SCALAR VFS DIRECTIVE LOOP (lane 0 runs until inc_sp==0, top becomes p1hdr, or fallback abort) =====
            if (lane == 0) {
                bool abort_fb = false;
                uint32_t fb_reason = 0u, fb_dir = 0u, fb_st = 0u;
                while (inc_sp > 0 && inc_stk[inc_sp - 1].act_end == 0u) {
                    PpIncFrame& fr = inc_stk[inc_sp - 1];
                    if (fr.dir_idx >= fr.dir_end) {
                        if (fr.pos < fr.len) {
                            uint32_t tail_did = (fr.file_id >= 0) ? (total_dirs + (uint32_t)fr.file_id) : UINT32_MAX;
                            emit_gap_with_cont(fr, fr.pos, fr.len, fr.line, 0, tail_did, false);
                        }
                        if (fr.file_id == cont_fid) { cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0; }
                        if (rec_fid >= 0 && inc_sp - 1 == rec_sp) {
                            if (rec_ok && if_sp == rec_entry_if_sp && cont_pbal == 0) {
                                pp_commit_p1hdr_ni(p1h, rec_fid, rec_acts, rec_nacts, rec_deps, rec_ndeps, rec_had_undef);
                            } else {
                                st_release_u32(p1h.state + rec_fid, rec_retry_child ? 0u : 3u);
                            }
                            scr.restore(rec_smark);
                            rec_fid = -1; rec_sp = -1; rec_ok = false; rec_retry_child = false;
                        }
                        inc_sp--;
                        continue;
                    }

                    uint32_t cur_did = fr.dir_idx++;
                    const VfsDirEntry& dir = d_dirs[cur_did];
                    uint32_t rel_ls  = dir.global_start - fr.data_off;
                    uint32_t rel_end = dir.global_end   - fr.data_off;
                    if (rel_end > fr.len) rel_end = fr.len;
                    uint32_t line_start_no = (dir.global_nl - fr.base_nl) + 1;
                    uint32_t end_line_no   = (dir.end_global_nl - fr.base_nl) + 1;
                    uint8_t dk = dir.kind;
                    bool is_cond_dir = (dk >= DIR_IFDEF && dk <= DIR_ENDIF) || dk == DIR_ELIF_0 || dk == DIR_ELIF_1;

                    if (rel_ls > fr.pos) {
                        uint64_t tg0 = d_p1_prof ? clock64() : 0ULL;
                        if (d_p1_prof) n_gap_bytes += (rel_ls - fr.pos);
                        emit_gap_with_cont(fr, fr.pos, rel_ls, fr.line, dir.gap_flags, cur_did, is_cond_dir);
                        if (d_p1_prof) t_gap += clock64() - tg0;
                    }
                    fr.pos  = rel_end;
                    fr.line = end_line_no;
                    if (d_p1_prof) n_dirs_vis++;

                    if (dk == DIR_DEFINE) {
                        if (rec_fid < 0 && cont_pbal == 0 && dir.macro_def_id != UINT32_MAX &&
                            cur_did + 3u < fr.dir_end) {
                            const VfsDirEntry& d1 = d_dirs[cur_did + 1u];
                            const VfsDirEntry& d2 = d_dirs[cur_did + 2u];
                            if (d1.kind == DIR_DEFINE && (d1.gap_flags & GAP_WS_ONLY) && d1.macro_def_id != UINT32_MAX &&
                                d2.kind == DIR_DEFINE && (d2.gap_flags & GAP_WS_ONLY) && d2.macro_def_id != UINT32_MAX) {
                                fr.dir_idx = cur_did;
                                if (d_p1_prof) n_dirs_vis--; // will be counted in warp batch
                                s_ctrl[6] = 1u;
                                break;
                            }
                        }
                        uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                        if (dir.macro_def_id != UINT32_MAX) {
                            pp_install_macro_def(lst, sh, dir.macro_def_id, dir.arg_hash);
                            if (rec_ok && inc_sp - 1 == rec_sp) {
                                rec_push_act(dir.arg_hash, dir.macro_def_id, ((uint32_t)P1ACT_DEF << 28));
                            }
                        }
                        if (d_p1_prof) t_def += clock64() - td0;
                        continue;
                    }
                    if (dk == DIR_UNDEF) {
                        uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                        if (dir.arg_len > 0) {
                            pp_undef_macro(lst, sh, vfs.d_data + dir.arg_off, dir.arg_len, dir.arg_hash);
                            if (rec_ok && inc_sp - 1 == rec_sp) {
                                rec_had_undef = true;
                                if (dir.arg_len < 0x1000000u) {
                                    rec_push_act(dir.arg_hash, dir.arg_off, (dir.arg_len & 0xFFFFFFu) | ((uint32_t)P1ACT_UNDEF << 28));
                                } else rec_ok = false;
                            }
                        }
                        if (d_p1_prof) t_def += clock64() - td0;
                        continue;
                    }
                    if (dk == DIR_INCLUDE || dk == DIR_INCLUDE_NEXT) {
                        uint64_t ti0 = d_p1_prof ? clock64() : 0ULL;
                        if (d_p1_prof) n_inc_vis++;
                        int32_t target = dir.resolved_fid;
                        if (target == -2) {
                            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                            if (!pp_try_resolve_computed_inc_fast(vfs, sh, lst, fr.file_id, dir, fr.data_off, fr.len, dk == DIR_INCLUDE_NEXT, target)) {
                                // Rare complex computed `#include MACRO` -> cleanly abort TU to k_pp_skeleton slow path!
                                abort_fb = true; fb_reason = 1u; fb_dir = cur_did; fb_st = 0u;
                                break;
                            }
                        }
                        if (target >= 0) {
                            bool rec_here = (rec_ok && inc_sp - 1 == rec_sp);
                            uint32_t word = (uint32_t)target >> 5;
                            uint32_t bit  = 1u << ((uint32_t)target & 31);
                            const VfsFileEntry& tf = vfs.d_files[target];
                            bool already_once = ((lst.pragma_once[word] & bit) != 0u);
                            int32_t gmid = -1;
                            bool guarded = false;
                            if (!already_once && tf.guard_hash != 0) {
                                gmid = pp_bc_lookup_global(lst, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash);
                                guarded = (gmid >= 0);
                            }
                            if (already_once || guarded) {
                                if (guarded && d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                if (rec_here) {
                                    // 100% sound guard dep propagation: omit skipped pure-guard P1ACT_INC completely!
                                    if (d_file_pure_guard[target] && tf.guard_hash != 0) {
                                        if (already_once) {
                                            gmid = pp_bc_lookup_global(lst, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash);
                                        }
                                        if (gmid >= 0) {
                                            if (lst.macros[gmid].def_epoch <= rec_entry_epoch) {
                                                rec_push_dep(tf.guard_hash, lst.macros[gmid].def_id);
                                            }
                                        } else {
                                            rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                                            rec_child_inc = true;
                                        }
                                    } else {
                                        rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                                        rec_child_inc = true;
                                    }
                                }
                                if (d_p1_prof) t_inc += clock64() - ti0;
                                continue;
                            }
                            if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                            bool pre_p1_hit = false;
                            if (rec_here) {
                                if (p1h.state && cont_pbal == 0 && !rec_had_undef && target != root_fid &&
                                    d_file_pure_guard[target] && tf.guard_hash != 0) {
                                    uint32_t tst = ld_acquire_u32(p1h.state + target);
                                    if (tst == 2u) {
                                        if (pp_rec_child_p1_deps_ni(lst, sh, p1h, target, tf.guard_hash, rec_entry_epoch,
                                                                    rec_deps, rec_ndeps, P1_MAX_REC_DEPS, rec_ok, rec_had_undef)) {
                                            pre_p1_hit = true;
                                        } else {
                                            rec_child_inc = true;
                                        }
                                    } else if (tst == 0u || tst == 1u) {
                                        uint32_t cds = d_fdir_start[target], cde = d_fdir_end[target];
                                        if (tst == 0u && (cde - cds) >= 2u) {
                                            st_release_u32(p1h.state + rec_fid, 0u);
                                            scr.restore(rec_smark);
                                            rec_fid = -1; rec_sp = -1; rec_ok = false; rec_retry_child = false;
                                            rec_here = false;
                                        } else {
                                            rec_child_inc = true;
                                            rec_retry_child = true;
                                        }
                                    } else {
                                        rec_child_inc = true;
                                    }
                                } else {
                                    rec_child_inc = true;
                                }
                                if (rec_here && rec_ok) {
                                    // Bit 27 = pre_verified child p1hdr (replay skips guard & warp dep check!)
                                    rec_push_act((uint64_t)(uint32_t)target, 0u,
                                                 ((uint32_t)P1ACT_INC << 28) | (pre_p1_hit ? (1u << 27) : 0u));
                                }
                            }
                            push_file_scalar(target, pre_p1_hit);
                        }
                        if (d_p1_prof) t_inc += clock64() - ti0;
                        continue;
                    }
                    if (dk == DIR_PRAGMA_ONCE) {
                        uint32_t word = (uint32_t)fr.file_id >> 5;
                        lst.pragma_once[word] |= (1u << ((uint32_t)fr.file_id & 31));
                        continue;
                    }
                    if (dk == DIR_PRAGMA_PACK) {
                        uint32_t plen = dir.global_end - dir.global_start;
                        emit_chunk(fr.file_id, dir.global_start, plen, line_start_no, CHK_RAW_COPY_SAFE, UINT32_MAX);
                        if (rec_ok && inc_sp - 1 == rec_sp) {
                            if (line_start_no < 0x1000000u) {
                                rec_push_act(((uint64_t)plen << 32) | (uint64_t)dir.global_start, 0u,
                                             (line_start_no & 0xFFFFFFu) | ((uint32_t)P1ACT_PRAGMA_PACK << 28));
                            } else rec_ok = false;
                        }
                        continue;
                    }
                    if (dk == DIR_ENDIF) {
                        if (if_sp > 0) if_sp--;
                        continue;
                    }
                    if (dk == DIR_ELIF || dk == DIR_ELIF_0 || dk == DIR_ELIF_1 || dk == DIR_ELSE) {
                        if (if_sp > 0) {
                            uint32_t end_i = if_endif_stk[--if_sp];
                            if (end_i < fr.dir_end) {
                                const VfsDirEntry& ed = d_dirs[end_i];
                                uint32_t er = ed.global_end - fr.data_off;
                                if (er > fr.len) er = fr.len;
                                fr.pos = er;
                                fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                                fr.dir_idx = end_i + 1;
                            }
                        }
                        continue;
                    }
                    if (dk == DIR_IF || dk == DIR_IF_0 || dk == DIR_IF_1 || dk == DIR_IFDEF || dk == DIR_IFNDEF) {
                        uint64_t tif0 = d_p1_prof ? clock64() : 0ULL;
                        uint32_t b_idx = cur_did;
                        uint32_t end_i = dir.endif_dir_idx;
                        bool taken = false;
                        while (b_idx < end_i && b_idx < fr.dir_end) {
                            const VfsDirEntry& bd = d_dirs[b_idx];
                            uint8_t bk = bd.kind;
                            bool cond = false;
                            if (bk == DIR_IF_1 || bk == DIR_ELIF_1 || bk == DIR_ELSE) {
                                cond = true;
                            } else if (bk == DIR_IF_0 || bk == DIR_ELIF_0) {
                                cond = false;
                            } else if (bk == DIR_IFDEF || bk == DIR_IFNDEF) {
                                int32_t mid = (bd.arg_len > 0)
                                              ? pp_bc_lookup_global(lst, sh, vfs.d_data + bd.arg_off, bd.arg_len, bd.arg_hash) : -1;
                                cond = (bk == DIR_IFDEF) ? (mid >= 0) : (mid < 0);
                                if (rec_ok && inc_sp - 1 == rec_sp) {
                                    bool is_own_guard = (bk == DIR_IFNDEF && b_idx == d_fdir_start[rec_fid]);
                                    if (!is_own_guard) {
                                        if (rec_child_inc || rec_had_undef) rec_ok = false;
                                        else if (mid >= 0) { if (lst.macros[mid].def_epoch <= rec_entry_epoch) rec_push_dep(bd.arg_hash, lst.macros[mid].def_id); }
                                        else rec_push_dep(bd.arg_hash, UINT32_MAX);
                                    }
                                }
                            } else if (bk == DIR_IF || bk == DIR_ELIF) {
                                bool rec_this_if = (rec_ok && inc_sp - 1 == rec_sp);
                                int64_t bc_val = 0;
                                if (sh.if_bc && bd.macro_def_id != UINT32_MAX &&
                                    pp_eval_if_bc(lst, sh, vfs.d_data, if_fc, bd.macro_def_id, bc_val, s_if_vals)) {
                                    cond = (bc_val != 0);
                                    if (d_p1_prof) n_if_dir++;
                                    if (rec_this_if) {
                                        if (rec_child_inc || rec_had_undef) rec_ok = false;
                                        else pp_rec_if_bc_deps_ni(lst, sh, vfs.d_data, if_fc, bd.macro_def_id, rec_entry_epoch,
                                                                  rec_deps, rec_ndeps, P1_MAX_REC_DEPS, rec_ok);
                                    }
                                } else {
                                    bool hit_fb_cache = pp_check_if_fb_cache_ni(
                                        lst, sh, iffb, b_idx, rec_this_if, rec_child_inc, rec_had_undef,
                                        rec_entry_epoch, rec_deps, rec_ndeps, P1_MAX_REC_DEPS, rec_ok, cond);
                                    if (hit_fb_cache) {
                                        if (d_p1_prof) n_if_dir++;
                                    } else {
                                        abort_fb = true;
                                        fb_reason = 2u;
                                        fb_dir = b_idx;
                                        fb_st = iffb.state ? ld_acquire_u32(iffb.state + b_idx * 2u) : 99u;
                                        break;
                                    }
                                }
                            }
                            if (cond) {
                                uint32_t b_re = bd.global_end - fr.data_off;
                                if (b_re > fr.len) b_re = fr.len;
                                fr.pos = b_re;
                                fr.line = (bd.end_global_nl - fr.base_nl) + 1;
                                fr.dir_idx = b_idx + 1;
                                if (if_sp < (int)PP_MAX_IF_DEPTH) if_endif_stk[if_sp++] = end_i;
                                taken = true;
                                break;
                            }
                            uint32_t next_b = bd.alt_dir_idx;
                            if (next_b <= b_idx || next_b >= end_i) break;
                            b_idx = next_b;
                        }
                        if (abort_fb) break;
                        if (!taken && end_i < fr.dir_end) {
                            const VfsDirEntry& ed = d_dirs[end_i];
                            uint32_t er = ed.global_end - fr.data_off;
                            if (er > fr.len) er = fr.len;
                            fr.pos = er;
                            fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                            fr.dir_idx = end_i + 1;
                        }
                        if (d_p1_prof) t_if += clock64() - tif0;
                        continue;
                    }
                }
                if (abort_fb) {
                    if (rec_fid >= 0 && p1h.state) st_release_u32(p1h.state + rec_fid, 0u);
                    uint32_t fpos = atomicAdd(d_num_fb, 1u);
                    d_fb_tus[fpos] = tu;
                    if (d_fb_diag && fpos == 0u) {
                        d_fb_diag[0] = (uint32_t)root_fid;
                        d_fb_diag[1] = fb_reason;
                        d_fb_diag[2] = fb_dir;
                        d_fb_diag[3] = fb_st;
                    }
                    d_tu_chunk_counts[tu] = 0u;
                    s_ctrl[5] = 1u;
                } else {
                    s_ctrl[0] = (uint32_t)inc_sp;
                    s_ctrl[1] = nchunks;
                    s_ctrl[2] = lst.epoch;
                    s_ctrl[3] = lst.num_macros;
                    s_ctrl[4] = (uint32_t)lst.err_code;
                }
            }
            __syncwarp();
        }

        if (s_ctrl[5] != 0u) {
            continue; // Aborted to fallback list; host will re-clone and run k_pp_skeleton on this TU!
        }

        if (lane == 0) {
            if (rec_fid >= 0 && p1h.state) st_release_u32(p1h.state + rec_fid, 3u);
            emit_chunk(root_fid, 0, 1, 1, CHK_TU_END);
            d_tu_chunk_counts[tu]   = nchunks;
            d_states[tu].num_macros = lst.num_macros;
            d_states[tu].epoch      = lst.epoch;
            d_states[tu].err_code   = lst.err_code;
            if (d_p1_prof) {
                uint32_t dt_kclk = (uint32_t)((clock64() - t_tu0) >> 10);
                uint32_t old_mx = atomicMax(d_p1_prof + 0, dt_kclk);
                if (dt_kclk > old_mx) {
                    d_p1_prof[1]  = (uint32_t)root_fid;
                    d_p1_prof[2]  = (uint32_t)(t_gap >> 10);
                    d_p1_prof[3]  = (uint32_t)(t_def >> 10);
                    d_p1_prof[4]  = (uint32_t)(t_inc >> 10);
                    d_p1_prof[5]  = (uint32_t)(t_if >> 10);
                    d_p1_prof[6]  = n_dirs_vis;
                    d_p1_prof[7]  = n_gap_bytes;
                    d_p1_prof[8]  = nchunks;
                    d_p1_prof[9]  = n_if_dir;
                    d_p1_prof[10] = 0u;
                    d_p1_prof[11] = 0u;
                    d_p1_prof[12] = 0u;
                    d_p1_prof[13] = 0u;
                    d_p1_prof[14] = 0u;
                    d_p1_prof[15] = 0u;
                }
            }
        }
        __syncwarp();

        // 100% coalesced uint4 SMEM flush back to global d_states[tu] for Pass 2!
        {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)s_hash_head;
            uint4*       dst_h = (uint4*)g_st.hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
            const uint4* src_b = (const uint4*)s_bloom;
            uint4*       dst_b = (uint4*)g_st.bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
            if (use_sonce) {
                for (uint32_t i = lane; i < once_words; i += 32u) g_st.pragma_once[i] = s_once[i];
            }
        }
        __syncwarp();
    }
}

// Persistent work-stealing Pass 1 kernel (full fallback with computed #include & arbitrary #if expansion)
// 1 warp (32 lanes) per block: all 32 lanes coalesced-uint4 load/flush SMEM in ~0.001ms; lane 0 runs at 20-cycle SMEM latency!
__global__ __launch_bounds__(32, 2) void k_pp_skeleton(
    GpuVfs vfs, PpVfsShared sh,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    uint32_t* __restrict__ d_next_tu,
    PpTuState* __restrict__ d_states,
    char* __restrict__ d_scratch_all,
    uint32_t scratch_per_worker,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_start,
    const uint32_t* __restrict__ d_fdir_end,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    PpChunk* __restrict__ d_chunks,
    uint32_t* __restrict__ d_tu_chunk_counts,
    uint32_t max_chunks_per_tu,
    const int8_t* __restrict__ d_tu_pch_id = nullptr,
    uint32_t* d_p1_prof = nullptr,
    PpP1HdrCache p1h = {},
    uint32_t once_words = 0u,
    PpIfFbCache iffb = {},
    const uint32_t* __restrict__ d_tu_list = nullptr)
{
    __shared__ alignas(16) uint16_t s_hash_head[8192];
    __shared__ alignas(16) uint32_t s_bloom[PP_BLOOM_WORDS];
    __shared__ uint32_t             s_once[256];
    __shared__ int64_t              s_if_vals[16];
    __shared__ PpIncFrame           inc_stk[PP_MAX_INC_DEPTH];
    __shared__ uint32_t             if_endif_stk[PP_MAX_IF_DEPTH];
    __shared__ uint32_t             s_tu;

    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    PpScratch scr{d_scratch_all + (size_t)wid * scratch_per_worker, 0, scratch_per_worker};

    while (true) {
        if (lane == 0) s_tu = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t idx = s_tu;
        if (idx >= num_tus) break;
        uint32_t tu = d_tu_list ? d_tu_list[idx] : idx;

        PpTuState g_st = d_states[tu];
        bool use_shash = (g_st.hash_cap <= 8192u && (g_st.hash_cap & 7u) == 0u);
        bool use_sonce = (once_words > 0u && once_words <= 256u);

        // 100% coalesced 16-byte uint4 load of hash_head + bloom + pragma_once into on-chip SMEM!
        if (use_shash) {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)g_st.hash_head;
            uint4*       dst_h = (uint4*)s_hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
        }
        {
            const uint4* src_b = (const uint4*)g_st.bloom;
            uint4*       dst_b = (uint4*)s_bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
        }
        if (use_sonce) {
            for (uint32_t i = lane; i < once_words; i += 32u) s_once[i] = g_st.pragma_once[i];
        }
        __syncwarp();

        if (lane == 0) {
            PpTuState lst = g_st;
            if (use_shash) lst.hash_head = s_hash_head;
            lst.bloom = s_bloom;
            if (use_sonce) lst.pragma_once = s_once;
            scr.pos = 0;
            uint32_t nc = 0;
            bool skip_tmpl = (d_tu_pch_id && d_tu_pch_id[tu] >= 0);
            run_pp_skeleton_one(tu, d_tus[tu].vfs_file_id, false, vfs, sh, lst, scr,
                                d_dirs, total_dirs, d_fdir_start, d_fdir_end, d_fbase_nl, d_file_pure_guard,
                                nullptr, 0,
                                d_chunks + (size_t)tu * max_chunks_per_tu, max_chunks_per_tu, nc,
                                inc_stk, if_endif_stk, nullptr, skip_tmpl, d_p1_prof, p1h, s_if_vals, iffb);
            d_tu_chunk_counts[tu]   = nc;
            d_states[tu].num_macros = lst.num_macros;
            d_states[tu].epoch      = lst.epoch;
            d_states[tu].err_code   = lst.err_code;
        }
        __syncwarp();

        // 100% coalesced 16-byte uint4 flush back to global d_states[tu] for Pass 2!
        if (use_shash) {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)s_hash_head;
            uint4*       dst_h = (uint4*)g_st.hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
        }
        {
            const uint4* src_b = (const uint4*)s_bloom;
            uint4*       dst_b = (uint4*)g_st.bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
        }
        if (use_sonce) {
            for (uint32_t i = lane; i < once_words; i += 32u) g_st.pragma_once[i] = s_once[i];
        }
        __syncwarp();
    }
}

// ============================================================
// Pass 2: Single-Pass Parallel Macro Expansion + SMEM Bloom + uint4 Gather!
// ============================================================
__global__ void k_pp_compact_chunks(
    const PpChunk* __restrict__ d_raw_chunks,
    const uint32_t* __restrict__ d_tu_counts,
    const uint32_t* __restrict__ d_tu_offsets,
    uint32_t num_tus, uint32_t max_chunks_per_tu,
    PpChunk* __restrict__ d_flat_chunks)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t cnt = d_tu_counts[tu];
    uint32_t dst_base = d_tu_offsets[tu];
    const PpChunk* src = d_raw_chunks + (size_t)tu * max_chunks_per_tu;
    for (uint32_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        d_flat_chunks[dst_base + i] = src[i];
    }
}

// ============================================================
// Pass 0 Static VFS Gap Pre-Splitting + Zero-Scan Pass 1.5!
// ============================================================
struct VfsSubChunk {
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t flags; // CHK_NORMAL or CHK_RAW_COPY_SAFE
};

__device__ __forceinline__ uint32_t pp_vfs_line_at(
    const char* data, const uint32_t* d_chunk_nl, uint32_t file_base_nl, uint32_t g_off)
{
    uint32_t cid = g_off >> 8;
    uint32_t nl = d_chunk_nl[cid];
    uint32_t base = cid << 8;
    for (uint32_t p = base; p < g_off; p++) if (data[p] == '\n') nl++;
    return (nl - file_base_nl) + 1u;
}

__device__ __forceinline__ uint8_t pp_vfs_dfa_state_at(
    const char* data, const uint8_t* d_chunk_st, uint32_t g_off)
{
    uint32_t cid = g_off >> 8;
    uint8_t st = d_chunk_st[cid];
    uint32_t base = cid << 8;
    for (uint32_t p = base; p < g_off; p++) st = dfa_apply(dfa_char_trans((unsigned char)data[p]), st);
    return st;
}

__device__ __forceinline__ bool pp_subchunk_is_raw_safe(
    const char* data, uint32_t s, uint32_t e, const uint32_t* d_gbloom)
{
    uint32_t p = s;
    while (p < e) {
        unsigned char c = (unsigned char)data[p];
        if (c == '/' || c == '\\') return false;
        if (c == '"' || c == '\'') {
            char q = (char)c; p++;
            while (p < e && data[p] != q) {
                if (data[p] == '\\' && p + 1 < e) {
                    if (data[p + 1] == '\n') return false;
                    p += 2;
                } else p++;
            }
            if (p < e) p++;
            continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t h = 14695981039346656037ULL;
            h ^= c; h *= 1099511628211ULL;
            uint32_t j = p + 1;
            while (j < e && is_ident_cont_ch((unsigned char)data[j])) {
                h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
            }
            if (pp_is_special_builtin(data + p, j - p) ||
                bloom_test_ldg(d_gbloom, PP_GBLOOM_MASK, h)) {
                return false;
            }
            p = j; continue;
        }
        p++;
    }
    return true;
}

__device__ __forceinline__ void vfs_gap_bounds(
    const GpuVfs& vfs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid,
    const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl,
    uint32_t total_dirs, uint32_t gid,
    int32_t& out_fid, uint32_t& out_gs, uint32_t& out_ge, uint32_t& out_line0, uint8_t& out_gflags)
{
    if (gid < total_dirs) {
        int32_t fid = d_owner_fid[gid];
        out_fid = fid;
        if (fid < 0) { out_gs = out_ge = 0; out_line0 = 1; out_gflags = GAP_WS_ONLY; return; }
        uint32_t ds = d_fdir_s[fid];
        if (gid == ds) {
            out_gs    = vfs.d_files[fid].data_off;
            out_line0 = 1u;
        } else {
            out_gs    = d_dirs[gid - 1u].global_end;
            out_line0 = (d_dirs[gid - 1u].end_global_nl - d_fbase_nl[fid]) + 1u;
        }
        out_ge     = d_dirs[gid].global_start;
        out_gflags = d_dirs[gid].gap_flags;
    } else {
        int32_t fid = (int32_t)(gid - total_dirs);
        out_fid = fid;
        uint32_t ds = d_fdir_s[fid];
        uint32_t de = d_fdir_e[fid];
        if (de > ds) {
            out_gs    = d_dirs[de - 1u].global_end;
            out_line0 = (d_dirs[de - 1u].end_global_nl - d_fbase_nl[fid]) + 1u;
        } else {
            out_gs    = vfs.d_files[fid].data_off;
            out_line0 = 1u;
        }
        out_ge     = vfs.d_files[fid].data_off + vfs.d_files[fid].data_len;
        out_gflags = 0;
    }
}

__device__ __noinline__ uint32_t pp_vfs_split_small_scan(
    const char* data, const uint32_t* d_hbloom,
    uint32_t gs, uint32_t len, uint32_t line0, uint32_t norm_tgt,
    bool known_heavy, bool init_heavy,
    uint32_t capacity, VfsSubChunk* out, uint32_t out_base)
{
    if (len <= 24u) {
        if (capacity) out[out_base] = {gs, len, line0, CHK_NORMAL | ((known_heavy && init_heavy) ? CHK_HEAVY : 0u)};
        return 1u;
    }
    const char* s = data + gs;

    bool saw_heavy = known_heavy ? init_heavy : false;
    if (!known_heavy && len <= norm_tgt) {
        uint32_t p = 0;
        while (p < len) {
            unsigned char ch = (unsigned char)s[p];
            if (ch == '/' && p + 1 < len && s[p + 1] == '/') { p += 2; while (p < len && s[p] != '\n') p++; continue; }
            if (ch == '/' && p + 1 < len && s[p + 1] == '*') {
                p += 2; while (p + 1 < len && !(s[p] == '*' && s[p + 1] == '/')) p++;
                if (p + 1 < len) p += 2; continue;
            }
            if (ch == '"' || ch == '\'') {
                char q = (char)ch; p++;
                while (p < len && s[p] != q) { if (s[p] == '\\' && p + 1 < len) p += 2; else p++; }
                if (p < len) p++; continue;
            }
            if (is_ident_start_ch(ch)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= ch; h *= 1099511628211ULL;
                uint32_t j = p + 1;
                while (j < len && is_ident_cont_ch((unsigned char)s[j])) {
                    h ^= (unsigned char)s[j++]; h *= 1099511628211ULL;
                }
                if (bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) { saw_heavy = true; break; }
                p = j; continue;
            }
            p++;
        }
        if (!saw_heavy) {
            if (capacity) out[out_base] = {gs, len, line0, CHK_NORMAL};
            return 1u;
        }
    }
    if (known_heavy && !saw_heavy && len <= norm_tgt) {
        if (capacity) out[out_base] = {gs, len, line0, CHK_NORMAL};
        return 1u;
    }

    uint32_t cnt = 0;
    uint32_t cur = 0;
    uint32_t cur_line = line0;
    uint32_t lines_since_cur = 0;
    int pdepth = 0;
    bool in_bcom = false, in_lcom = false, in_str = false, in_chr = false;
    bool check_heavy = (!known_heavy || init_heavy);
    bool cur_has_heavy = false;
    char last_non_ws = 0;
    uint32_t p = 0;

    auto emit_piece = [&](uint32_t piece_end) {
        uint32_t plen = piece_end - cur;
        if (plen == 0) return;
        if (cnt < capacity) out[out_base + cnt] = {gs + cur, plen, cur_line, CHK_NORMAL | (cur_has_heavy ? CHK_HEAVY : 0u)};
        cnt++;
        cur_line += lines_since_cur;
        lines_since_cur = 0;
        cur = piece_end;
        cur_has_heavy = false;
    };

    while (p < len) {
        unsigned char ch = (unsigned char)s[p];
        if (in_lcom) {
            if (ch == '\n') { in_lcom = false; lines_since_cur++; }
            p++; continue;
        }
        if (in_bcom) {
            if (ch == '\n') lines_since_cur++;
            if (ch == '*' && p + 1 < len && s[p + 1] == '/') { in_bcom = false; p += 2; continue; }
            p++; continue;
        }
        if (in_str || in_chr) {
            if (ch == '\\' && p + 1 < len) {
                if (s[p + 1] == '\n') lines_since_cur++;
                p += 2; continue;
            }
            if (ch == '\n') lines_since_cur++;
            if ((in_str && ch == '"') || (in_chr && ch == '\'')) { in_str = false; in_chr = false; }
            p++; continue;
        }
        if (ch == '\\' && p + 1 < len && s[p + 1] == '\n') { lines_since_cur++; p += 2; continue; }
        if (ch == '/' && p + 1 < len && s[p + 1] == '/') { in_lcom = true; p += 2; continue; }
        if (ch == '/' && p + 1 < len && s[p + 1] == '*') { in_bcom = true; p += 2; continue; }
        if (ch == '"') { in_str = true; last_non_ws = '"'; p++; continue; }
        if (ch == '\'') { in_chr = true; last_non_ws = '\''; p++; continue; }
        if (ch == '(') { pdepth++; last_non_ws = '('; p++; continue; }
        if (ch == ')') { if (pdepth > 0) pdepth--; last_non_ws = ')'; p++; continue; }

        if (check_heavy && !cur_has_heavy && is_ident_start_ch(ch)) {
            uint64_t h = 14695981039346656037ULL;
            h ^= ch; h *= 1099511628211ULL;
            uint32_t j = p + 1;
            while (j < len && is_ident_cont_ch((unsigned char)s[j])) {
                h ^= (unsigned char)s[j++]; h *= 1099511628211ULL;
            }
            if (bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) cur_has_heavy = true;
            last_non_ws = s[j - 1];
            p = j; continue;
        }

        if (ch == ',' && cur_has_heavy && pdepth == 0 && last_non_ws == ')' && p + 1 < len) {
            emit_piece(p + 1);
            last_non_ws = ',';
            p++; continue;
        }

        if (ch == '\n') {
            lines_since_cur++;
            bool heavy_end = cur_has_heavy && (last_non_ws == ';' || last_non_ws == ')' || last_non_ws == ',');
            if (pdepth == 0 && (heavy_end || (p + 1 - cur >= norm_tgt && last_non_ws != 0 &&
                                              !is_ident_cont_ch((unsigned char)last_non_ws)))) {
                emit_piece(p + 1);
            }
            p++; continue;
        }
        if (ch != ' ' && ch != '\t' && ch != '\r') last_non_ws = (char)ch;
        p++;
    }
    if (cur < len) emit_piece(len);
    return (cnt > 0) ? cnt : 1u;
}

static constexpr uint32_t PP_MAX_GIANT_SPLITS = 2047u;

__device__ __forceinline__ uint32_t pp_vfs_giant_compute_splits(
    const char* data, const uint8_t* d_chunk_st, const uint32_t* d_gbloom, const uint32_t* d_hbloom,
    uint32_t gs, uint32_t ge, uint32_t norm_tgt,
    uint32_t* s_splits, bool& out_all_raw)
{
    __shared__ int      s_uc[256];
    __shared__ int      s_uo[256];
    __shared__ int      s_pbal[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_total;
    __shared__ uint8_t  s_dfa_ok;
    __shared__ uint8_t  s_has_heavy;
    __shared__ uint8_t  s_not_raw;

    uint32_t L = ge - gs;
    uint32_t base_tgt = norm_tgt;
    if (L / base_tgt > 1536u) base_tgt = (L / 1536u) + 1u;

    uint32_t tid = threadIdx.x;
    if (tid == 0) {
        s_dfa_ok = (pp_vfs_dfa_state_at(data, d_chunk_st, gs) == S_CODE) ? 1u : 0u;
        s_has_heavy = 0u;
        s_not_raw = 0u;
    }
    __syncthreads();

    if (!s_dfa_ok) {
        if (tid == 0) { s_splits[0] = gs; s_splits[1] = ge; s_total = 1u; }
        __syncthreads();
        out_all_raw = false;
        return s_total;
    }

    // Guarantee step >= base_tgt (>= heavy target too!) so EVERY active slice emits >=1 split!
    uint32_t step = (L + 255u) >> 8;
    if (step < base_tgt) step = base_tgt;
    step = (step + 255u) & ~255u;
    uint32_t s_t = (tid == 0) ? gs : (((gs + tid * step) & ~255u));
    if (s_t < gs) s_t = gs;
    if (s_t > ge) s_t = ge;
    uint32_t e_t = (tid == 255u) ? ge : (((gs + (tid + 1u) * step) & ~255u));
    if (e_t < s_t) e_t = s_t;
    if (e_t > ge) e_t = ge;

    uint8_t entry_st = (s_t == gs) ? S_CODE : d_chunk_st[s_t >> 8];

    int uc = 0, uo = 0;
    bool my_heavy = false;
    bool my_raw = (s_t >= e_t) || (entry_st == S_CODE);
    {
        uint8_t st = entry_st;
        uint32_t p = s_t;
        while (p < e_t) {
            unsigned char ch = (unsigned char)data[p];
            if (st == S_CODE) {
                if (ch == '/' || ch == '\\') { my_raw = false; st = dfa_apply(dfa_char_trans(ch), st); p++; continue; }
                if (ch == '(') { uo++; p++; continue; }
                if (ch == ')') { if (uo > 0) uo--; else uc++; p++; continue; }
                if (ch == '"' || ch == '\'') { st = dfa_apply(dfa_char_trans(ch), st); p++; continue; }
                if ((my_raw || !my_heavy) && is_ident_start_ch(ch)) {
                    uint64_t h = 14695981039346656037ULL;
                    h ^= ch; h *= 1099511628211ULL;
                    uint32_t j = p + 1;
                    while (j < e_t && is_ident_cont_ch((unsigned char)data[j])) {
                        h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                    }
                    if (my_raw && (pp_is_special_builtin(data + p, j - p) ||
                                   bloom_test_ldg(d_gbloom, PP_GBLOOM_MASK, h))) {
                        my_raw = false;
                    }
                    if (!my_heavy && d_hbloom && bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) my_heavy = true;
                    p = j; continue;
                }
                p++; continue;
            }
            if (ch == '\\' && p + 1 < e_t && data[p + 1] == '\n') my_raw = false;
            st = dfa_apply(dfa_char_trans(ch), st);
            p++;
        }
    }
    s_uc[tid] = uc;
    s_uo[tid] = uo;
    if (my_heavy) s_has_heavy = 1u;
    if (!my_raw)  s_not_raw   = 1u;
    __syncthreads();

    // Instant 1-pass exit for giant RAW_COPY_SAFE data tables (e.g. crc32.h, metasound_data.h, twinvq_data.h)!
    // Split every ~32KB at a newline so k_pp_gather_chunks copies 900KB across 28 warps in parallel!
    if (s_not_raw == 0u) {
        uint32_t nraw = (L + 32767u) >> 15;
        if (nraw < 1u) nraw = 1u;
        if (nraw > 255u) nraw = 255u;
        uint32_t rstep = (L + nraw - 1u) / nraw;
        uint32_t my_cut = 0u;
        if (tid > 0u && tid < nraw) {
            uint32_t p = gs + tid * rstep;
            uint32_t lim = p + 1024u;
            if (lim > ge) lim = ge;
            while (p < lim && data[p] != '\n') p++;
            if (p < ge && data[p] == '\n') my_cut = p + 1u;
        }
        s_cnt[tid] = my_cut;
        __syncthreads();
        if (tid == 0u) {
            uint32_t k = 0u;
            s_splits[k++] = gs;
            uint32_t prev = gs;
            for (uint32_t i = 1u; i < nraw; i++) {
                uint32_t c = s_cnt[i];
                if (c > prev && c < ge) {
                    s_splits[k++] = c;
                    prev = c;
                }
            }
            s_splits[k] = ge;
            s_total = k;
        }
        __syncthreads();
        out_all_raw = true;
        return s_total;
    }
    out_all_raw = false;

    if (tid == 0) {
        int bal = 0;
        for (int k = 0; k < 256; k++) {
            s_pbal[k] = bal;
            bal -= s_uc[k];
            if (bal < 0) bal = 0;
            bal += s_uo[k];
        }
    }
    __syncthreads();

    bool has_heavy = (s_has_heavy != 0u);
    uint32_t target = has_heavy ? 192u : base_tgt;
    if (L / target > 1536u) target = (L / 1536u) + 1u;

    char init_non_ws = 0;
    if (s_t > gs && s_t < ge) {
        uint32_t q = s_t;
        uint32_t lim = (s_t > gs + 32u) ? (s_t - 32u) : gs;
        while (q > lim) {
            char pc = data[q - 1];
            if (pc != ' ' && pc != '\t' && pc != '\r') { init_non_ws = pc; break; }
            q--;
        }
    }

    uint32_t my_sp[16];
    uint32_t my_cnt = 0;
    if (s_t < e_t) {
        uint8_t st = entry_st;
        int pdepth = s_pbal[tid];
        uint32_t last_cut = s_t;
        bool allow_first = (s_t > gs);
        bool cur_h = false;
        char last_non_ws = init_non_ws;
        uint32_t p = s_t;
        while (p < e_t) {
            unsigned char ch = (unsigned char)data[p];
            if (st == S_CODE) {
                if (ch == '(') { pdepth++; last_non_ws = '('; p++; continue; }
                if (ch == ')') { if (pdepth > 0) pdepth--; last_non_ws = ')'; p++; continue; }
                if (my_heavy && !cur_h && d_hbloom && is_ident_start_ch(ch)) {
                    uint64_t h = 14695981039346656037ULL;
                    h ^= ch; h *= 1099511628211ULL;
                    uint32_t j = p + 1;
                    while (j < e_t && is_ident_cont_ch((unsigned char)data[j])) {
                        h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                    }
                    if (bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) cur_h = true;
                    last_non_ws = data[j - 1];
                    p = j; continue;
                }
                if (ch == '\n') {
                    bool heavy_end = cur_h && (last_non_ws == ';' || last_non_ws == ')' || last_non_ws == ',');
                    if (p + 1 < ge && pdepth == 0 &&
                        (heavy_end || ((allow_first || (p + 1 - last_cut >= target)) &&
                                       last_non_ws != 0 && !is_ident_cont_ch((unsigned char)last_non_ws)))) {
                        if (my_cnt < 16u) my_sp[my_cnt] = (p + 1u) | (cur_h ? 0x80000000u : 0u);
                        my_cnt++;
                        last_cut = p + 1;
                        allow_first = false;
                        cur_h = false;
                    }
                    p++; continue;
                }
                if (ch == '/' || ch == '\\' || ch == '"' || ch == '\'') {
                    if (ch != '/' && ch != '\\') last_non_ws = (char)ch;
                    st = dfa_apply(dfa_char_trans(ch), st);
                    p++; continue;
                }
                if (ch != ' ' && ch != '\t' && ch != '\r') last_non_ws = (char)ch;
                p++; continue;
            }
            st = dfa_apply(dfa_char_trans(ch), st);
            p++;
        }
    }
    s_cnt[tid] = my_cnt;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0;
        for (int k = 0; k < 256; k++) {
            s_off[k] = acc;
            acc += s_cnt[k];
        }
        if (acc >= PP_MAX_GIANT_SPLITS) acc = PP_MAX_GIANT_SPLITS - 1u;
        s_splits[0] = gs;
        s_splits[acc + 1u] = ge | (s_has_heavy ? 0x80000000u : 0u);
        s_total = acc + 1u;
    }
    __syncthreads();

    if (my_cnt > 0) {
        uint32_t wbase = s_off[tid] + 1u;
        if (my_cnt <= 16u) {
            for (uint32_t k = 0; k < my_cnt; k++) {
                if (wbase + k < PP_MAX_GIANT_SPLITS) s_splits[wbase + k] = my_sp[k];
            }
        } else {
            uint32_t widx = 0;
            uint8_t st = entry_st;
            int pdepth = s_pbal[tid];
            uint32_t last_cut = s_t;
            bool allow_first = (s_t > gs);
            bool cur_h = false;
            char last_non_ws = init_non_ws;
            uint32_t p = s_t;
            while (p < e_t) {
                unsigned char ch = (unsigned char)data[p];
                if (st == S_CODE) {
                    if (ch == '(') { pdepth++; last_non_ws = '('; p++; continue; }
                    if (ch == ')') { if (pdepth > 0) pdepth--; last_non_ws = ')'; p++; continue; }
                    if (my_heavy && !cur_h && d_hbloom && is_ident_start_ch(ch)) {
                        uint64_t h = 14695981039346656037ULL;
                        h ^= ch; h *= 1099511628211ULL;
                        uint32_t j = p + 1;
                        while (j < e_t && is_ident_cont_ch((unsigned char)data[j])) {
                            h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                        }
                        if (bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) cur_h = true;
                        last_non_ws = data[j - 1];
                        p = j; continue;
                    }
                    if (ch == '\n') {
                        bool heavy_end = cur_h && (last_non_ws == ';' || last_non_ws == ')' || last_non_ws == ',');
                        if (p + 1 < ge && pdepth == 0 &&
                            (heavy_end || ((allow_first || (p + 1 - last_cut >= target)) &&
                                           last_non_ws != 0 && !is_ident_cont_ch((unsigned char)last_non_ws)))) {
                            if (wbase + widx < PP_MAX_GIANT_SPLITS) {
                                s_splits[wbase + widx] = (p + 1u) | (cur_h ? 0x80000000u : 0u);
                            }
                            widx++;
                            last_cut = p + 1;
                            allow_first = false;
                            cur_h = false;
                        }
                        p++; continue;
                    }
                    if (ch == '/' || ch == '\\' || ch == '"' || ch == '\'') {
                        if (ch != '/' && ch != '\\') last_non_ws = (char)ch;
                        st = dfa_apply(dfa_char_trans(ch), st);
                        p++; continue;
                    }
                    if (ch != ' ' && ch != '\t' && ch != '\r') last_non_ws = (char)ch;
                    p++; continue;
                }
                st = dfa_apply(dfa_char_trans(ch), st);
                p++;
            }
        }
    }
    __syncthreads();
    return s_total;
}

// A normal 4 KiB gap typically needs at most eight 512-byte pieces.
// Keep counts exact for dense macro lists and replay those on overflow.
static constexpr uint32_t PP_GAP_CACHE_PIECES = 8u;
static constexpr uint32_t PP_GAP_CACHE_LIMIT = 65536u; // 8 MiB at 16 bytes per piece

__global__ void k_vfs_presplit_small_count(
    GpuVfs vfs,
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint32_t* __restrict__ d_hbloom,
    uint32_t total_dirs, uint32_t num_gaps, uint32_t norm_tgt,
    uint32_t* __restrict__ d_gap_sub_cnt,
    uint32_t* __restrict__ d_giant_gids,
    uint32_t* __restrict__ d_num_giants,
    VfsSubChunk* __restrict__ cache, uint32_t serial_limit)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_gaps) return;
    int32_t fid; uint32_t gs, ge, line0; uint8_t gflags;
    vfs_gap_bounds(vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, total_dirs, gid, fid, gs, ge, line0, gflags);
    if (ge <= gs || (gflags & GAP_WS_ONLY)) { d_gap_sub_cnt[gid] = 0; return; }
    if (gflags & GAP_RAW_COPY_SAFE) { d_gap_sub_cnt[gid] = 1u; return; }
    uint32_t glen = ge - gs;
    if (glen > serial_limit) {
        d_gap_sub_cnt[gid] = 0;
        d_giant_gids[atomicAdd(d_num_giants, 1u)] = gid;
        return;
    }
    bool known_h = (gid < total_dirs);
    bool is_h    = (gflags & GAP_HAS_HEAVY) != 0;
    if (known_h && !is_h && glen <= norm_tgt) {
        d_gap_sub_cnt[gid] = 1u;
        return;
    }
    d_gap_sub_cnt[gid] = pp_vfs_split_small_scan(vfs.d_data, d_hbloom, gs, glen, line0, norm_tgt, known_h, is_h,
        cache ? PP_GAP_CACHE_PIECES : 0u, cache, gid * PP_GAP_CACHE_PIECES);
}

__global__ void k_vfs_presplit_small_emit(
    GpuVfs vfs,
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint32_t* __restrict__ d_hbloom,
    uint32_t total_dirs, uint32_t num_gaps, uint32_t norm_tgt,
    const uint32_t* __restrict__ d_gap_sub_off,
    VfsSubChunk* __restrict__ d_subchunks,
    const VfsSubChunk* __restrict__ cache, uint32_t serial_limit)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_gaps) return;
    int32_t fid; uint32_t gs, ge, line0; uint8_t gflags;
    vfs_gap_bounds(vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, total_dirs, gid, fid, gs, ge, line0, gflags);
    if (ge <= gs || (gflags & GAP_WS_ONLY)) return;
    uint32_t out_base = d_gap_sub_off[gid];
    if (gflags & GAP_RAW_COPY_SAFE) {
        d_subchunks[out_base] = {gs, ge - gs, line0, CHK_RAW_COPY_SAFE};
        return;
    }
    uint32_t glen = ge - gs;
    if (glen > serial_limit) return;
    bool known_h = (gid < total_dirs);
    bool is_h    = (gflags & GAP_HAS_HEAVY) != 0;
    if (known_h && !is_h && glen <= norm_tgt) {
        d_subchunks[out_base] = {gs, glen, line0, CHK_NORMAL};
        return;
    }
    uint32_t count = d_gap_sub_off[gid + 1] - out_base;
    if (cache && count <= PP_GAP_CACHE_PIECES) {
        for (uint32_t i = 0; i < count; ++i)
            d_subchunks[out_base + i] = cache[gid * PP_GAP_CACHE_PIECES + i];
        return;
    }
    pp_vfs_split_small_scan(vfs.d_data, d_hbloom, gs, glen, line0, norm_tgt, known_h, is_h,
                            count, d_subchunks, out_base);
}

struct GiantTileDesc {
    uint32_t gi;
    uint32_t gid;
    uint32_t tidx;
    uint32_t ts;
    uint32_t te;
};

struct GiantTileScan {
    int      uc;
    int      uo;
    uint32_t flags; // bit0=has_heavy, bit1=not_raw, bit2=dfa_bad
};

struct GiantGapMeta {
    uint32_t gs;
    uint32_t ge;
    uint32_t line0;
    uint32_t fbase;
    uint32_t target;
    uint32_t flags; // bit0=all_raw, bit1=has_heavy, bit2=dfa_bad
};

static constexpr uint32_t PP_GIANT_TILE_BYTES = 32768u;
static constexpr uint32_t PP_MAX_TILE_CUTS    = 512u;

__global__ void k_vfs_giant_count_tiles(
    GpuVfs vfs,
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_chunk_st,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_giant_gids,
    uint32_t num_giants,
    uint32_t* __restrict__ d_gtile_cnt,
    GiantGapMeta* __restrict__ d_ggap_meta)
{
    uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= num_giants) return;
    uint32_t gid = d_giant_gids[gi];
    int32_t fid; uint32_t gs, ge, line0; uint8_t gflags;
    vfs_gap_bounds(vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, total_dirs, gid, fid, gs, ge, line0, gflags);
    uint32_t L = (ge > gs) ? (ge - gs) : 0u;
    bool dfa_ok = (L > 0u) && (pp_vfs_dfa_state_at(vfs.d_data, d_chunk_st, gs) == S_CODE);
    uint32_t nt = 1u;
    if (dfa_ok) {
        nt = (L + PP_GIANT_TILE_BYTES - 1u) / PP_GIANT_TILE_BYTES;
        if (nt < 1u) nt = 1u;
        if (nt > 256u) nt = 256u;
    }
    d_gtile_cnt[gi] = nt;
    d_ggap_meta[gi] = {gs, ge, line0, (fid >= 0) ? d_fbase_nl[fid] : 0u, 0u, dfa_ok ? 0u : 4u};
}

__global__ void k_vfs_giant_build_tiles(
    const uint32_t* __restrict__ d_giant_gids,
    const uint32_t* __restrict__ d_gtile_cnt,
    const uint32_t* __restrict__ d_gtile_off,
    const GiantGapMeta* __restrict__ d_ggap_meta,
    uint32_t num_giants,
    GiantTileDesc* __restrict__ d_tiles)
{
    uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= num_giants) return;
    uint32_t gid = d_giant_gids[gi];
    uint32_t nt  = d_gtile_cnt[gi];
    uint32_t off = d_gtile_off[gi];
    uint32_t gs  = d_ggap_meta[gi].gs;
    uint32_t ge  = d_ggap_meta[gi].ge;
    uint32_t L   = ge - gs;
    uint32_t step = ((L + nt - 1u) / nt + 255u) & ~255u;
    if (step < 256u) step = 256u;
    for (uint32_t t = 0; t < nt; t++) {
        uint32_t ts = (t == 0u) ? gs : ((gs + t * step) & ~255u);
        if (ts < gs) ts = gs;
        if (ts > ge) ts = ge;
        uint32_t te = (t + 1u == nt) ? ge : ((gs + (t + 1u) * step) & ~255u);
        if (te < ts) te = ts;
        if (te > ge) te = ge;
        d_tiles[off + t] = {gi, gid, t, ts, te};
    }
}

// 1 block of 256 threads per 32KB tile (128 bytes/thread across ALL 82 SMs!)
__global__ void k_vfs_giant_tile_scan(
    const char* __restrict__ data,
    const uint8_t* __restrict__ d_chunk_st,
    const uint32_t* __restrict__ d_gbloom,
    const uint32_t* __restrict__ d_hbloom,
    const GiantTileDesc* __restrict__ d_tiles,
    const GiantGapMeta* __restrict__ d_ggap_meta,
    uint32_t num_tiles,
    GiantTileScan* __restrict__ d_scans)
{
    uint32_t ti = blockIdx.x;
    if (ti >= num_tiles) return;
    __shared__ int      s_uc[256];
    __shared__ int      s_uo[256];
    __shared__ uint32_t s_fl;

    GiantTileDesc td = d_tiles[ti];
    GiantGapMeta  gm = d_ggap_meta[td.gi];
    uint32_t tid = threadIdx.x;
    if (gm.flags & 4u) {
        if (tid == 0) d_scans[ti] = {0, 0, 4u};
        return;
    }
    if (tid == 0) s_fl = 0u;
    __syncthreads();

    uint32_t ts = td.ts, te = td.te;
    uint32_t L = (te > ts) ? (te - ts) : 0u;
    uint32_t step = (L + 255u) >> 8;
    if (step < 256u) step = 256u;
    step = (step + 255u) & ~255u;
    uint32_t s_t = (tid == 0u) ? ts : (((ts + tid * step) & ~255u));
    if (s_t < ts) s_t = ts;
    if (s_t > te) s_t = te;
    uint32_t e_t = (tid == 255u) ? te : (((ts + (tid + 1u) * step) & ~255u));
    if (e_t < s_t) e_t = s_t;
    if (e_t > te) e_t = te;

    uint8_t entry_st = (s_t == gm.gs) ? S_CODE : d_chunk_st[s_t >> 8];
    int uc = 0, uo = 0;
    bool my_heavy = false;
    bool my_raw = (s_t >= e_t) || (entry_st == S_CODE);
    uint8_t st = entry_st;
    uint32_t p = s_t;
    while (p < e_t) {
        unsigned char ch = (unsigned char)data[p];
        if (st == S_CODE) {
            if (ch == '/' || ch == '\\') { my_raw = false; st = dfa_apply(dfa_char_trans(ch), st); p++; continue; }
            if (ch == '(') { uo++; p++; continue; }
            if (ch == ')') { if (uo > 0) uo--; else uc++; p++; continue; }
            if (ch == '"' || ch == '\'') { st = dfa_apply(dfa_char_trans(ch), st); p++; continue; }
            if ((my_raw || !my_heavy) && is_ident_start_ch(ch)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= ch; h *= 1099511628211ULL;
                uint32_t j = p + 1u;
                while (j < e_t && is_ident_cont_ch((unsigned char)data[j])) {
                    h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                }
                if (my_raw && (pp_is_special_builtin(data + p, j - p) ||
                               bloom_test_ldg(d_gbloom, PP_GBLOOM_MASK, h))) {
                    my_raw = false;
                }
                if (!my_heavy && d_hbloom && bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) my_heavy = true;
                p = j; continue;
            }
            p++; continue;
        }
        if (ch == '\\' && p + 1u < e_t && data[p + 1u] == '\n') my_raw = false;
        st = dfa_apply(dfa_char_trans(ch), st);
        p++;
    }
    s_uc[tid] = uc;
    s_uo[tid] = uo;
    uint32_t my_fl = (my_heavy ? 1u : 0u) | (!my_raw ? 2u : 0u);
    if (my_fl) atomicOr(&s_fl, my_fl);
    __syncthreads();

    if (tid == 0) {
        int t_uc = 0, t_uo = 0;
        for (int k = 0; k < 256; k++) {
            int m = (t_uo < s_uc[k]) ? t_uo : s_uc[k];
            t_uc += (s_uc[k] - m);
            t_uo = (t_uo - m) + s_uo[k];
        }
        d_scans[ti] = {t_uc, t_uo, s_fl};
    }
}

__global__ void k_vfs_giant_reduce(
    const uint32_t* __restrict__ d_gtile_cnt,
    const uint32_t* __restrict__ d_gtile_off,
    const GiantTileScan* __restrict__ d_scans,
    uint32_t num_giants, uint32_t norm_tgt,
    GiantGapMeta* __restrict__ d_ggap_meta,
    int* __restrict__ d_tile_pbal)
{
    uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= num_giants) return;
    GiantGapMeta gm = d_ggap_meta[gi];
    uint32_t nt  = d_gtile_cnt[gi];
    uint32_t off = d_gtile_off[gi];
    if (gm.flags & 4u) {
        d_tile_pbal[off] = 0;
        return;
    }
    int bal = 0;
    uint32_t or_fl = 0;
    for (uint32_t t = 0; t < nt; t++) {
        d_tile_pbal[off + t] = bal;
        GiantTileScan sc = d_scans[off + t];
        or_fl |= sc.flags;
        bal -= sc.uc;
        if (bal < 0) bal = 0;
        bal += sc.uo;
    }
    bool has_heavy = (or_fl & 1u) != 0u;
    bool all_raw   = (or_fl & 2u) == 0u;
    uint32_t L = gm.ge - gm.gs;
    uint32_t tgt = has_heavy ? 192u : norm_tgt;
    if (L / tgt > 1536u) tgt = (L / 1536u) + 1u;
    if (tgt < 192u) tgt = 192u;
    gm.target = tgt;
    gm.flags  = (all_raw ? 1u : 0u) | (has_heavy ? 2u : 0u);
    d_ggap_meta[gi] = gm;
}

__global__ void k_vfs_giant_tile_split(
    const char* __restrict__ data,
    const uint8_t* __restrict__ d_chunk_st,
    const uint32_t* __restrict__ d_hbloom,
    const GiantTileDesc* __restrict__ d_tiles,
    const GiantGapMeta* __restrict__ d_ggap_meta,
    const int* __restrict__ d_tile_pbal,
    uint32_t num_tiles,
    uint32_t* __restrict__ d_tile_cut_cnt,
    uint32_t* __restrict__ d_tile_cuts)
{
    uint32_t ti = blockIdx.x;
    if (ti >= num_tiles) return;
    __shared__ int      s_uc[256];
    __shared__ int      s_uo[256];
    __shared__ int      s_pbal[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];

    GiantTileDesc td = d_tiles[ti];
    GiantGapMeta  gm = d_ggap_meta[td.gi];
    uint32_t tid = threadIdx.x;
    uint32_t* my_cuts_out = d_tile_cuts + (size_t)ti * PP_MAX_TILE_CUTS;

    if (gm.flags & 4u) {
        if (tid == 0) d_tile_cut_cnt[ti] = 0u;
        return;
    }
    // Instant O(1) newline cut for all-raw data tables (metasound_data.h, twinvq_data.h, ralfdata.h, crc32.h!)
    if (gm.flags & 1u) {
        if (tid == 0) {
            if (td.tidx == 0u || td.ts >= gm.ge) {
                d_tile_cut_cnt[ti] = 0u;
            } else {
                uint32_t p = td.ts;
                uint32_t lim = p + 1024u;
                if (lim > td.te) lim = td.te;
                while (p < lim && data[p] != '\n') p++;
                if (p < td.te && data[p] == '\n' && p + 1u < gm.ge) {
                    my_cuts_out[0] = p + 1u;
                    d_tile_cut_cnt[ti] = 1u;
                } else {
                    d_tile_cut_cnt[ti] = 0u;
                }
            }
        }
        return;
    }

    uint32_t ts = td.ts, te = td.te;
    uint32_t L = (te > ts) ? (te - ts) : 0u;
    uint32_t target = gm.target;
    uint32_t step = (L + 255u) >> 8;
    if (step < target) step = target;
    step = (step + 255u) & ~255u;
    uint32_t s_t = (tid == 0u) ? ts : (((ts + tid * step) & ~255u));
    if (s_t < ts) s_t = ts;
    if (s_t > te) s_t = te;
    uint32_t e_t = (tid == 255u) ? te : (((ts + (tid + 1u) * step) & ~255u));
    if (e_t < s_t) e_t = s_t;
    if (e_t > te) e_t = te;

    uint8_t entry_st = (s_t == gm.gs) ? S_CODE : d_chunk_st[s_t >> 8];
    int uc = 0, uo = 0;
    {
        uint8_t st = entry_st;
        uint32_t p = s_t;
        while (p < e_t) {
            unsigned char ch = (unsigned char)data[p];
            if (st == S_CODE) {
                if (ch == '(') { uo++; p++; continue; }
                if (ch == ')') { if (uo > 0) uo--; else uc++; p++; continue; }
                if (ch == '/' || ch == '\\' || ch == '"' || ch == '\'') {
                    st = dfa_apply(dfa_char_trans(ch), st);
                }
                p++; continue;
            }
            st = dfa_apply(dfa_char_trans(ch), st);
            p++;
        }
    }
    s_uc[tid] = uc;
    s_uo[tid] = uo;
    __syncthreads();

    if (tid == 0) {
        int bal = d_tile_pbal[ti];
        for (int k = 0; k < 256; k++) {
            s_pbal[k] = bal;
            bal -= s_uc[k];
            if (bal < 0) bal = 0;
            bal += s_uo[k];
        }
    }
    __syncthreads();

    char init_non_ws = 0;
    if (s_t > gm.gs && s_t < gm.ge) {
        uint32_t q = s_t;
        uint32_t lim = (s_t > gm.gs + 32u) ? (s_t - 32u) : gm.gs;
        while (q > lim) {
            char pc = data[q - 1u];
            if (pc != ' ' && pc != '\t' && pc != '\r') { init_non_ws = pc; break; }
            q--;
        }
    }

    bool check_h = (gm.flags & 2u) != 0u && d_hbloom != nullptr;
    uint32_t my_sp[16];
    uint32_t my_cnt = 0u;
    if (s_t < e_t) {
        uint8_t st = entry_st;
        int pdepth = s_pbal[tid];
        uint32_t last_cut = s_t;
        bool allow_first = (s_t > gm.gs);
        bool cur_h = false;
        char last_non_ws = init_non_ws;
        uint32_t p = s_t;
        while (p < e_t) {
            unsigned char ch = (unsigned char)data[p];
            if (st == S_CODE) {
                if (ch == '(') { pdepth++; last_non_ws = '('; p++; continue; }
                if (ch == ')') { if (pdepth > 0) pdepth--; last_non_ws = ')'; p++; continue; }
                if (check_h && !cur_h && is_ident_start_ch(ch)) {
                    uint64_t h = 14695981039346656037ULL;
                    h ^= ch; h *= 1099511628211ULL;
                    uint32_t j = p + 1u;
                    while (j < e_t && is_ident_cont_ch((unsigned char)data[j])) {
                        h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                    }
                    if (bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) cur_h = true;
                    last_non_ws = data[j - 1u];
                    p = j; continue;
                }
                if (ch == '\n') {
                    bool heavy_end = cur_h && (last_non_ws == ';' || last_non_ws == ')' || last_non_ws == ',');
                    if (p + 1u < gm.ge && pdepth == 0 &&
                        (heavy_end || ((allow_first || (p + 1u - last_cut >= target)) &&
                                       last_non_ws != 0 && !is_ident_cont_ch((unsigned char)last_non_ws)))) {
                        if (my_cnt < 16u) my_sp[my_cnt] = (p + 1u) | (cur_h ? 0x80000000u : 0u);
                        my_cnt++;
                        last_cut = p + 1u;
                        allow_first = false;
                        cur_h = false;
                    }
                    p++; continue;
                }
                if (ch == '/' || ch == '\\' || ch == '"' || ch == '\'') {
                    if (ch != '/' && ch != '\\') last_non_ws = (char)ch;
                    st = dfa_apply(dfa_char_trans(ch), st);
                    p++; continue;
                }
                if (ch != ' ' && ch != '\t' && ch != '\r') last_non_ws = (char)ch;
                p++; continue;
            }
            st = dfa_apply(dfa_char_trans(ch), st);
            p++;
        }
    }
    if (my_cnt > 16u) my_cnt = 16u;
    s_cnt[tid] = my_cnt;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        for (int k = 0; k < 256; k++) {
            s_off[k] = acc;
            acc += s_cnt[k];
        }
        if (acc > PP_MAX_TILE_CUTS) acc = PP_MAX_TILE_CUTS;
        d_tile_cut_cnt[ti] = acc;
    }
    __syncthreads();

    uint32_t wbase = s_off[tid];
    for (uint32_t k = 0; k < my_cnt; k++) {
        if (wbase + k < PP_MAX_TILE_CUTS) my_cuts_out[wbase + k] = my_sp[k];
    }
}

__global__ void k_vfs_giant_fill_gap_cnt(
    const uint32_t* __restrict__ d_giant_gids,
    const uint32_t* __restrict__ d_gtile_cnt,
    const uint32_t* __restrict__ d_gtile_off,
    const uint32_t* __restrict__ d_tile_cut_off,
    uint32_t num_giants,
    uint32_t* __restrict__ d_gap_sub_cnt)
{
    uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= num_giants) return;
    uint32_t t0 = d_gtile_off[gi];
    uint32_t t1 = t0 + d_gtile_cnt[gi];
    uint32_t ncuts = d_tile_cut_off[t1] - d_tile_cut_off[t0];
    d_gap_sub_cnt[d_giant_gids[gi]] = ncuts + 1u;
}

__global__ void k_vfs_giant_compact_cuts(
    const uint32_t* __restrict__ d_tile_cut_cnt,
    const uint32_t* __restrict__ d_tile_cut_off,
    const uint32_t* __restrict__ d_tile_cuts,
    uint32_t num_tiles,
    uint32_t* __restrict__ d_flat_cuts)
{
    uint32_t ti = blockIdx.x;
    if (ti >= num_tiles) return;
    uint32_t cnt = d_tile_cut_cnt[ti];
    uint32_t dst = d_tile_cut_off[ti];
    const uint32_t* src = d_tile_cuts + (size_t)ti * PP_MAX_TILE_CUTS;
    for (uint32_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        d_flat_cuts[dst + i] = src[i];
    }
}

// 1 block per giant tile -> emits ALL subchunks across ALL 82 SMs in parallel!
__global__ void k_vfs_giant_tile_emit(
    const char* __restrict__ data,
    const uint32_t* __restrict__ d_chunk_nl,
    const uint32_t* __restrict__ d_gbloom,
    const GiantTileDesc* __restrict__ d_tiles,
    const GiantGapMeta* __restrict__ d_ggap_meta,
    const uint32_t* __restrict__ d_gtile_cnt,
    const uint32_t* __restrict__ d_gtile_off,
    const uint32_t* __restrict__ d_tile_cut_cnt,
    const uint32_t* __restrict__ d_tile_cut_off,
    const uint32_t* __restrict__ d_flat_cuts,
    const uint32_t* __restrict__ d_gap_sub_off,
    uint32_t num_tiles,
    VfsSubChunk* __restrict__ d_subchunks)
{
    uint32_t ti = blockIdx.x;
    if (ti >= num_tiles) return;
    GiantTileDesc td = d_tiles[ti];
    GiantGapMeta  gm = d_ggap_meta[td.gi];
    uint32_t nt       = d_gtile_cnt[td.gi];
    uint32_t gap_t0   = d_gtile_off[td.gi];
    uint32_t gap_c0   = d_tile_cut_off[gap_t0];
    uint32_t gap_c1   = d_tile_cut_off[gap_t0 + nt];
    uint32_t total_c  = gap_c1 - gap_c0;
    uint32_t my_c0    = d_tile_cut_off[ti] - gap_c0;
    uint32_t my_cnt   = d_tile_cut_cnt[ti];
    bool is_last_tile = (td.tidx + 1u == nt);
    uint32_t emit_n   = my_cnt + (is_last_tile ? 1u : 0u);
    uint32_t out_base = d_gap_sub_off[td.gid];
    bool all_raw      = (gm.flags & 1u) != 0u;
    bool gap_heavy    = (gm.flags & 2u) != 0u;

    for (uint32_t j = threadIdx.x; j < emit_n; j += blockDim.x) {
        uint32_t k = my_c0 + j;
        uint32_t ss = (k == 0u) ? gm.gs : (d_flat_cuts[gap_c0 + k - 1u] & 0x7FFFFFFFu);
        uint32_t se = (k == total_c) ? gm.ge : (d_flat_cuts[gap_c0 + k] & 0x7FFFFFFFu);
        bool is_h   = (k == total_c) ? gap_heavy : ((d_flat_cuts[gap_c0 + k] & 0x80000000u) != 0u);
        uint32_t ls = (k == 0u) ? gm.line0 : pp_vfs_line_at(data, d_chunk_nl, gm.fbase, ss);
        bool is_raw = all_raw || pp_subchunk_is_raw_safe(data, ss, se, d_gbloom);
        uint32_t fl = is_raw ? CHK_RAW_COPY_SAFE : (CHK_NORMAL | (is_h ? CHK_HEAVY : 0u));
        d_subchunks[out_base + k] = {ss, (se > ss) ? (se - ss) : 0u, ls, fl};
    }
}

// Zero-scan O(1) Pass 1.5: looks up pre-split VFS sub-chunks per raw gap! (~0.5ms on Linux 695!)
__global__ void k_pp_presplit_count(
    const PpChunk* __restrict__ d_raw_flat,
    uint32_t num_raw,
    const uint32_t* __restrict__ d_gap_sub_cnt,
    uint32_t num_gaps,
    uint32_t* __restrict__ d_split_cnt)
{
    uint32_t rid = blockIdx.x * blockDim.x + threadIdx.x;
    if (rid >= num_raw) return;
    PpChunk c = d_raw_flat[rid];
    bool use_pre = (c.dir_id < num_gaps) &&
                   !(c.flags & (CHK_TU_END | CHK_TMPL_BLOB | CHK_HAS_CONT | CHK_CONT_PREV));
    d_split_cnt[rid] = use_pre ? d_gap_sub_cnt[c.dir_id] : 1u;
}

__global__ void k_pp_presplit_emit(
    const PpChunk* __restrict__ d_raw_flat,
    uint32_t num_raw,
    const uint32_t* __restrict__ d_gap_sub_off,
    const uint32_t* __restrict__ d_gap_sub_cnt,
    const VfsSubChunk* __restrict__ d_vfs_subchunks,
    uint32_t num_gaps,
    const uint32_t* __restrict__ d_split_off,
    PpChunk* __restrict__ d_flat_chunks)
{
    uint32_t rid = blockIdx.x * blockDim.x + threadIdx.x;
    if (rid >= num_raw) return;
    PpChunk c = d_raw_flat[rid];
    uint32_t out_base = d_split_off[rid];
    bool use_pre = (c.dir_id < num_gaps) &&
                   !(c.flags & (CHK_TU_END | CHK_TMPL_BLOB | CHK_HAS_CONT | CHK_CONT_PREV));
    if (!use_pre) {
        d_flat_chunks[out_base] = c;
        return;
    }
    uint32_t soff = d_gap_sub_off[c.dir_id];
    uint32_t scnt = d_gap_sub_cnt[c.dir_id];
    uint32_t inherit_cache = c.flags & CHK_CACHEABLE;
    for (uint32_t k = 0; k < scnt; k++) {
        VfsSubChunk sc = d_vfs_subchunks[soff + k];
        PpChunk pc = c;
        pc.src_off    = sc.src_off;
        pc.src_len    = sc.src_len;
        pc.line_start = sc.line_start;
        pc.flags      = (sc.flags & CHK_RAW_COPY_SAFE) ? CHK_RAW_COPY_SAFE : (CHK_NORMAL | inherit_cache | (sc.flags & CHK_HEAVY));
        pc.dir_id     = UINT32_MAX;
        d_flat_chunks[out_base + k] = pc;
    }
}

__global__ void k_pp_remap_tu_chunks(
    const uint32_t* __restrict__ d_raw_tu_coff,
    const uint32_t* __restrict__ d_split_off,
    uint32_t num_tus,
    uint32_t* __restrict__ d_final_tu_coff,
    uint32_t* __restrict__ d_final_tu_ccnt)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu > num_tus) return;
    uint32_t ns = d_split_off[d_raw_tu_coff[tu]];
    d_final_tu_coff[tu] = ns;
    if (tu < num_tus) {
        uint32_t ne = d_split_off[d_raw_tu_coff[tu + 1u]];
        d_final_tu_ccnt[tu] = ne - ns;
    }
}

// Source tag in d_chunk_stage_off (upper 32 bits):
//   0x00000000: offset inside d_stage_buf
//   STAGE_TAG_VFS    (0x80000000): raw copy directly from vfs.d_data + lo32
//   STAGE_TAG_HCACHE (0xA0000000): dependency-verified cached header expansion in hc.buf + lo32
//   STAGE_TAG_TMPL   (0xC0000000): cached template blob sh.tmpl_pp_buf + 0
static constexpr uint32_t STAGE_TAG_VFS    = 0x80000000u;
static constexpr uint32_t STAGE_TAG_HCACHE = 0xA0000000u;
static constexpr uint32_t STAGE_TAG_TMPL   = 0xC0000000u;

struct PpTile {
    uint32_t tu_id;
    uint32_t chunk_start;
    uint32_t chunk_end;
};

__device__ __forceinline__ bool pp_hash_is_active_epoch(
    const PpTuState& st, const PpVfsShared& sh, uint64_t h, uint32_t query_epoch)
{
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return false;
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st.macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= query_epoch && query_epoch < mv.undef_epoch) {
            if (sh.defs[mv.def_id].name_hash == h) return true;
        }
        cur = mv.next;
    }
    return false;
}

__device__ __forceinline__ bool pp_validate_hdr_cache(
    const PpTuState& st, const PpVfsShared& sh, const uint32_t* s_bloom,
    const PpChunk& c, const HdrCacheMeta& m, const HdrCacheDep* all_deps)
{
    if (m.src_off != c.src_off || m.src_len != c.src_len || m.line_start != c.line_start) return false;
    uint32_t d0 = m.dep_off;
    uint32_t dc = m.dep_cnt;
    uint32_t hmask = st.hash_cap - 1u;
    uint32_t ep = c.epoch;
    for (uint32_t k = 0; k < dc; k++) {
        HdrCacheDep dep = all_deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (bloom_test(s_bloom, PP_BLOOM_MASK, dep.hash)) {
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
                if (cur != PP_HASH_EMPTY) {
                    uint16_t tag = (uint16_t)(dep.hash >> 32);
                    while (cur != PP_HASH_EMPTY) {
                        uint4 raw = *(const uint4*)(st.macros + cur);
                        if ((uint16_t)(raw.w >> 16) == tag && raw.y <= ep && ep < raw.z) {
                            if (sh.defs[raw.x].name_hash == dep.hash) return false;
                        }
                        cur = (uint16_t)(raw.w & 0xFFFFu);
                    }
                }
            }
        } else {
            if (!bloom_test(s_bloom, PP_BLOOM_MASK, dep.hash)) return false;
            uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
            uint16_t tag = (uint16_t)(dep.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(st.macros + cur);
                if ((uint16_t)(raw.w >> 16) == tag && raw.y <= ep && ep < raw.z && raw.x == dep.def_id) {
                    found = true;
                    break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) return false;
        }
    }
    return true;
}

// Phase 2a: High-throughput 20,480-thread fast-path & 2-way d_dir_cache resolver (ZERO recursion!)
// Resolves 93-98% of all chunks (TMPL, RAW_COPY_SAFE, d_dir_cache hits) using 16KB SMEM Bloom filter;
// appends only the ~2-7% cache misses to d_miss_cids for zero-divergence expansion in Phase 2b!
__global__ void k_pp_fast_resolve(
    PpVfsShared sh, PpHdrCacheDev hc,
    const PpTuState* __restrict__ d_states,
    const PpChunk* __restrict__ d_chunks,
    const PpTile* __restrict__ d_tiles,
    uint32_t num_tiles,
    uint32_t* __restrict__ d_next_tile,
    uint32_t* __restrict__ d_chunk_out_len,
    uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t* __restrict__ d_miss_cids,
    uint32_t* __restrict__ d_num_misses,
    uint32_t* __restrict__ d_hc_stats)
{
    __shared__ alignas(16) uint32_t s_bloom[PP_BLOOM_WORDS]; // 16 KB SMEM per-TU Bloom filter!
    __shared__ uint32_t s_tile_idx;
    uint32_t loaded_tu = UINT32_MAX;

    while (true) {
        if (threadIdx.x == 0) s_tile_idx = atomicAdd(d_next_tile, 1u);
        __syncthreads();
        uint32_t t_idx = s_tile_idx;
        if (t_idx >= num_tiles) break;

        PpTile tile = d_tiles[t_idx];
        if (tile.tu_id != loaded_tu) {
            const uint4* bsrc = (const uint4*)d_states[tile.tu_id].bloom;
            uint4*       bdst = (uint4*)s_bloom;
            for (uint32_t i = threadIdx.x; i < (PP_BLOOM_WORDS >> 2); i += blockDim.x) bdst[i] = bsrc[i];
            loaded_tu = tile.tu_id;
        }
        __syncthreads();

        const PpTuState& st = d_states[tile.tu_id];
        for (uint32_t cid = tile.chunk_start + threadIdx.x; cid < tile.chunk_end; cid += blockDim.x) {
            PpChunk c = d_chunks[cid];
            if (c.flags & CHK_TU_END) {
                d_chunk_out_len[cid] = 1;
                d_chunk_stage_off[cid] = 0;
                continue;
            }
            if (c.flags & CHK_TMPL_BLOB) {
                d_chunk_out_len[cid] = c.src_len;
                d_chunk_stage_off[cid] = (uint64_t)STAGE_TAG_TMPL << 32;
                continue;
            }
            if (c.flags & CHK_CONT_PREV) {
                d_chunk_out_len[cid] = 0;
                d_chunk_stage_off[cid] = 0;
                continue;
            }
            if (c.flags & CHK_RAW_COPY_SAFE) {
                d_chunk_out_len[cid] = c.src_len + 1;
                d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_VFS << 32) | (uint64_t)c.src_off;
                if (d_hc_stats) atomicAdd(d_hc_stats + 6, 1u);
                continue;
            }
            if (hc.state && (c.flags & CHK_CACHEABLE)) {
                uint32_t b0 = hc_bucket_of(c.src_off, c.src_len, hc.bucket_mask);
                bool hit = false;
                for (uint32_t p = 0; p < 4u && !hit; p++) {
                    uint32_t base = ((b0 + p) & hc.bucket_mask) * 2u;
                    for (uint32_t w = 0; w < 2u; w++) {
                        uint32_t slot = base + w;
                        uint32_t stv = ld_acquire_u32(hc.state + slot);
                        if (stv == 2u) {
                            HdrCacheMeta m = hc.meta[slot];
                            if (m.src_off == c.src_off && m.src_len == c.src_len && m.line_start == c.line_start &&
                                pp_validate_hdr_cache(st, sh, s_bloom, c, m, hc.deps)) {
                                d_chunk_out_len[cid]   = m.out_len;
                                d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_HCACHE << 32) | (uint64_t)m.out_off;
                                if (d_hc_stats) atomicAdd(d_hc_stats + 0, 1u);
                                hit = true;
                                break;
                            }
                        } else if (stv == 0u) {
                            p = 4u; break;
                        }
                    }
                }
                if (hit) continue;
            }
            uint32_t mpos = atomicAdd(d_num_misses, 1u);
            d_miss_cids[mpos] = cid;
        }
        __syncthreads();
    }
}

// Phase 2b: Zero-divergence 1-thread-per-warp TU-Sorted L2-Friendly Macro Expander (<<<min(misses, 984), 1>>>)!
// Zero __syncthreads() barrier stalls (100% worker utilization!), 64KB L1/SM, 100% pure LDS/STS SMEM s_stk,
// and TU-grouped d_sorted_cids keeps only ~10 TUs active at once -> bloom + hash_head + macros fit 100% in 6MB L2!
__global__ __launch_bounds__(1, 16) void k_pp_expand_misses(
    GpuVfs vfs, PpVfsShared sh, PpHdrCacheDev hc,
    const PpTuState* __restrict__ d_states,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_sorted_cids, // nullptr => expand 0..total_work-1 directly
    uint32_t total_work,
    uint32_t* __restrict__ d_next_miss,
    char* __restrict__ d_scratch_all,
    uint32_t scratch_per_worker,
    char* __restrict__ d_worker_out_all,
    uint32_t worker_out_cap,
    char* __restrict__ d_stage_buf,
    uint64_t* __restrict__ d_stage_bump,
    uint64_t stage_cap,
    uint32_t* __restrict__ d_chunk_out_len,
    uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t* __restrict__ d_hc_stats,
    PpCallCache* __restrict__ d_ccache_all = nullptr,
    char* __restrict__ d_cc_text_all = nullptr)
{
    __shared__ PpIterFrame s_stk[PP_ITER_MAX_STK];
    uint32_t wid = blockIdx.x;
    PpScratch scr{d_scratch_all + (size_t)wid * scratch_per_worker, 0, scratch_per_worker};
    char* w_out = d_worker_out_all + (size_t)wid * worker_out_cap;
    PpCallCache* my_cc = d_ccache_all ? (d_ccache_all + wid) : nullptr;
    char* my_cc_text = d_cc_text_all ? (d_cc_text_all + (size_t)wid * PP_CCACHE_TEXT_CAP) : nullptr;

    while (true) {
        uint32_t m_idx = atomicAdd(d_next_miss, 1u);
        if (m_idx >= total_work) break;

        uint32_t cid = d_sorted_cids ? d_sorted_cids[m_idx] : m_idx;
        PpChunk c = d_chunks[cid];
        if (c.flags & CHK_CONT_PREV) { d_chunk_out_len[cid] = 0; d_chunk_stage_off[cid] = 0; continue; }
        if (!d_sorted_cids) {
            if (c.flags & CHK_TU_END) { d_chunk_out_len[cid] = 1; d_chunk_stage_off[cid] = 0; continue; }
            if (c.flags & CHK_TMPL_BLOB) { d_chunk_out_len[cid] = c.src_len; d_chunk_stage_off[cid] = (uint64_t)STAGE_TAG_TMPL << 32; continue; }
            if (c.flags & CHK_RAW_COPY_SAFE) { d_chunk_out_len[cid] = c.src_len + 1; d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_VFS << 32) | (uint64_t)c.src_off; continue; }
        }
        const PpTuState& st = d_states[c.tu_id];
        const uint32_t* bloom = st.bloom;

        // Re-check content-keyed 2-way open-addressed header cache (caches EVERY header & split sub-chunk!)
        bool claim_fill = false;
        uint32_t fill_slot = UINT32_MAX;
        if (hc.state && (c.flags & CHK_CACHEABLE)) {
            uint32_t b0 = hc_bucket_of(c.src_off, c.src_len, hc.bucket_mask);
            bool hit = false;
            bool saw_busy = false;
            int  same_key_ready = 0;
            uint32_t first_empty = UINT32_MAX;
            for (uint32_t p = 0; p < 4u && !hit; p++) {
                uint32_t base = ((b0 + p) & hc.bucket_mask) * 2u;
                for (uint32_t w = 0; w < 2u; w++) {
                    uint32_t slot = base + w;
                    uint32_t stv = ld_acquire_u32(hc.state + slot);
                    if (stv == 2u) {
                        HdrCacheMeta m = hc.meta[slot];
                        if (m.src_off == c.src_off && m.src_len == c.src_len && m.line_start == c.line_start) {
                            if (pp_validate_hdr_cache(st, sh, bloom, c, m, hc.deps)) {
                                d_chunk_out_len[cid]   = m.out_len;
                                d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_HCACHE << 32) | (uint64_t)m.out_off;
                                if (d_hc_stats) atomicAdd(d_hc_stats + 0, 1u);
                                hit = true;
                                break;
                            }
                            same_key_ready++;
                        }
                    } else if (stv == 1u) {
                        saw_busy = true;
                    } else if (stv == 0u) {
                        if (first_empty == UINT32_MAX) first_empty = slot;
                        p = 4u; break;
                    }
                }
            }
            if (hit) continue;
            if (!saw_busy && same_key_ready < 4 && first_empty != UINT32_MAX) {
                if (atomicCAS(hc.state + first_empty, 0u, 1u) == 0u) {
                    claim_fill = true;
                    fill_slot = first_empty;
                } else if (d_hc_stats) {
                    atomicAdd(d_hc_stats + 7, 1u);
                }
            } else if (d_hc_stats) {
                if (saw_busy) atomicAdd(d_hc_stats + 7, 1u);
                else if (same_key_ready >= 4) atomicAdd(d_hc_stats + 2, 1u);
            }
        } else if (d_hc_stats) {
            atomicAdd(d_hc_stats + 5, 1u);
        }

            uint64_t t_clk0 = d_hc_stats ? clock64() : 0ULL;
        scr.pos = 0;
        PpDepLog* dlog = nullptr;
        if (claim_fill) {
            uint32_t lcap = 0;
            char* lptr = scr.alloc((uint32_t)((sizeof(PpDepLog) + 7u) & ~7u), lcap);
            if (lcap >= sizeof(PpDepLog)) {
                dlog = (PpDepLog*)lptr;
                dlog->reset();
            } else {
                st_release_u32(hc.state + fill_slot, 3u);
                claim_fill = false;
            }
        }
        const char* in_ptr = vfs.d_data + c.src_off;
        uint32_t    in_len = c.src_len;
        if (c.flags & CHK_HAS_CONT) {
            uint32_t tot = c.src_len + 1u;
            uint32_t k = cid + 1u;
            while ((d_chunks[k].flags & CHK_CONT_PREV) && d_chunks[k].tu_id == c.tu_id) {
                tot += d_chunks[k].src_len + 1u;
                k++;
            }
            uint32_t jcap = 0;
            char* jbuf = scr.alloc(tot + 16u, jcap);
            if (jbuf && jcap >= tot) {
                uint32_t wp = 0;
                const char* s0 = vfs.d_data + c.src_off;
                for (uint32_t i = 0; i < c.src_len; i++) jbuf[wp++] = s0[i];
                jbuf[wp++] = '\n';
                for (uint32_t ci = cid + 1u; ci < k; ci++) {
                    const char* sk = vfs.d_data + d_chunks[ci].src_off;
                    uint32_t lk = d_chunks[ci].src_len;
                    for (uint32_t i = 0; i < lk; i++) jbuf[wp++] = sk[i];
                    jbuf[wp++] = '\n';
                }
                in_ptr = jbuf;
                in_len = wp;
            }
        }
        uint32_t exp_mark = scr.mark();
        if (my_cc) { my_cc->seq++; my_cc->text_pos = 0u; }
        // Expand ONCE into worker's 384KB private output buffer via SMEM explicit-stack iterative state machine!
        // Single pp_expand_iter call site (2-pass loop for rare >384KB overflow) -> 100% pure LDS/STS SMEM stack, 1 copy in SASS!
        uint64_t soff = 0;
        const char* final_src = w_out;
        PpOutBuf out{w_out, worker_out_cap - 1u, 0, false};
        PpExpCtx ectx{&st, &sh, &vfs, bloom, &scr, dlog, hc.global_bloom, nullptr, nullptr, c.file_id, c.epoch, false, false, my_cc, my_cc_text, w_out, 9999, {}};
        for (int attempt = 0; attempt < 2; attempt++) {
            pp_expand_iter(ectx, c.line_start, in_ptr, in_len, out, s_stk);
            out.putc('\n');
            if (attempt == 0) {
                if (!out.overflow) {
                    uint32_t exact = out.len;
                    soff = (uint64_t)atomicAdd((unsigned long long*)d_stage_bump, (unsigned long long)((exact + 15u) & ~15u));
                    if (soff + exact <= stage_cap) {
                        char* dst = d_stage_buf + soff;
                        uint32_t n16 = exact >> 4;
                        const uint4* s16 = (const uint4*)w_out;
                        uint4*       d16 = (uint4*)dst;
                        for (uint32_t k = 0; k < n16; k++) d16[k] = s16[k];
                        for (uint32_t k = n16 << 4; k < exact; k++) dst[k] = w_out[k];
                        final_src = dst;
                    } else {
                        out.len = 0;
                    }
                    break;
                }
                // Truly huge >384KB chunk: retry ONCE directly into d_stage_buf with exact size!
                uint32_t exact = out.len + 16u;
                soff = (uint64_t)atomicAdd((unsigned long long*)d_stage_bump, (unsigned long long)((exact + 15u) & ~15u));
                if (soff + exact <= stage_cap) {
                    scr.restore(exp_mark);
                    if (dlog) { dlog->cnt = 0; dlog->overflow = false; }
                    ectx.ccache = nullptr;
                    ectx.cc_text = nullptr;
                    ectx.root_out_buf = nullptr;
                    out = PpOutBuf{d_stage_buf + soff, exact - 1u, 0, false};
                    final_src = d_stage_buf + soff;
                } else {
                    out.len = 0;
                    break;
                }
            }
        }

        if (claim_fill) {
            bool ok = (dlog && !dlog->overflow && !out.overflow && out.len > 0 && out.len <= 1048576u);
            if (ok) {
                uint32_t h_off = atomicAdd(hc.buf_bump, (out.len + 15u) & ~15u);
                uint32_t d_off = (dlog->cnt > 0) ? atomicAdd(hc.deps_bump, dlog->cnt) : 0u;
                if (h_off + out.len <= hc.buf_cap && d_off + dlog->cnt <= hc.deps_cap) {
                    char* dp = hc.buf + h_off;
                    uint32_t n4 = out.len >> 2;
                    const uint32_t* s4 = (const uint32_t*)final_src;
                    uint32_t*       d4 = (uint32_t*)dp;
                    for (uint32_t k = 0; k < n4; k++) d4[k] = s4[k];
                    for (uint32_t k = n4 << 2; k < out.len; k++) dp[k] = final_src[k];
                    for (uint32_t k = 0; k < dlog->cnt; k++) {
                        hc.deps[d_off + k] = {dlog->hash[k], dlog->def_id[k], 0u};
                    }
                    hc.meta[fill_slot] = {h_off, out.len, c.src_off, c.src_len, c.line_start, d_off, (uint16_t)dlog->cnt, 0u};
                    __threadfence();
                    st_release_u32(hc.state + fill_slot, 2u);
                    if (d_hc_stats) atomicAdd(d_hc_stats + 1, 1u);
                } else {
                    st_release_u32(hc.state + fill_slot, 3u);
                }
            } else {
                st_release_u32(hc.state + fill_slot, 3u);
                if (d_hc_stats && dlog && dlog->overflow) atomicAdd(d_hc_stats + 3, 1u);
            }
        }

        d_chunk_out_len[cid]   = out.len;
        d_chunk_stage_off[cid] = soff;
        if (d_hc_stats) {
            uint32_t dt_kclk = (uint32_t)((clock64() - t_clk0) >> 10);
            uint32_t old_mx = atomicMax(d_hc_stats + 8, dt_kclk);
            if (dt_kclk > old_mx) {
                d_hc_stats[9]  = (uint32_t)c.file_id;
                d_hc_stats[10] = c.src_len;
                d_hc_stats[11] = out.len;
                d_hc_stats[12] = c.line_start;
            }
        }
    }
}

// Fast 2-pass GPU TU-grouper: places ALL super-heavy chunks at [0..n_h) (TU-sorted, t=0.00ms LPT!)
// and ALL remaining chunks at [n_h..tot) strictly TU-sorted so only ~10 TUs are active in 6MB L2 at once!
__global__ void k_pp_count_tu_misses(
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_cids_h, uint32_t n_h,
    const uint32_t* __restrict__ d_cids_u, uint32_t n_u,
    const uint32_t* __restrict__ d_cids_e, uint32_t n_e,
    uint32_t* __restrict__ d_tu_hcnt,
    uint32_t* __restrict__ d_tu_ucnt)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tot = n_h + n_u + n_e;
    if (idx >= tot) return;
    bool is_h = (idx < n_h);
    uint32_t cid = is_h ? d_cids_h[idx]
                        : ((idx < n_h + n_u) ? d_cids_u[idx - n_h] : d_cids_e[idx - n_h - n_u]);
    uint32_t tu = d_chunks[cid].tu_id;
    if (is_h) atomicAdd(d_tu_hcnt + tu, 1u);
    else      atomicAdd(d_tu_ucnt + tu, 1u);
}

__global__ void k_pp_scatter_tu_misses(
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_cids_h, uint32_t n_h,
    const uint32_t* __restrict__ d_cids_u, uint32_t n_u,
    const uint32_t* __restrict__ d_cids_e, uint32_t n_e,
    const uint32_t* __restrict__ d_tu_hoff,
    const uint32_t* __restrict__ d_tu_uoff,
    uint32_t* __restrict__ d_tu_hpos,
    uint32_t* __restrict__ d_tu_upos,
    uint32_t* __restrict__ d_sorted_cids)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tot = n_h + n_u + n_e;
    if (idx >= tot) return;
    bool is_h = (idx < n_h);
    uint32_t cid = is_h ? d_cids_h[idx]
                        : ((idx < n_h + n_u) ? d_cids_u[idx - n_h] : d_cids_e[idx - n_h - n_u]);
    uint32_t tu = d_chunks[cid].tu_id;
    uint32_t dst = is_h
        ? (d_tu_hoff[tu] + atomicAdd(d_tu_hpos + tu, 1u))
        : (n_h + d_tu_uoff[tu] + atomicAdd(d_tu_upos + tu, 1u));
    d_sorted_cids[dst] = cid;
}

// Warp-per-chunk coalesced gather into contiguous ts.d_src!
__global__ void k_pp_gather_chunks(
    const char* __restrict__ d_vfs_data,
    const char* __restrict__ d_tmpl_pp,
    const char* __restrict__ d_hcache_buf,
    const char* __restrict__ d_stage_buf,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_chunk_out_len,
    const uint32_t* __restrict__ d_chunk_out_off,
    const uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t total_chunks,
    char* __restrict__ d_pp_buf)
{
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane    = threadIdx.x & 31;
    uint32_t nwarps  = (gridDim.x * blockDim.x) >> 5;

    for (uint32_t cid = warp_id; cid < total_chunks; cid += nwarps) {
        uint32_t len = d_chunk_out_len[cid];
        uint32_t dst_off = d_chunk_out_off[cid];
        char* dst = d_pp_buf + dst_off;
        if (d_chunks[cid].flags & CHK_TU_END) {
            if (lane == 0) dst[0] = '\0';
            continue;
        }
        if (len == 0) continue;
        uint64_t stag = d_chunk_stage_off[cid];
        uint32_t hi   = (uint32_t)(stag >> 32);
        const char* src = nullptr;
        bool append_nl = false;
        uint32_t copy_len = len;
        if (hi == STAGE_TAG_TMPL) {
            src = d_tmpl_pp;
        } else if (hi == STAGE_TAG_VFS) {
            src = d_vfs_data + (uint32_t)(stag & 0xFFFFFFFFULL);
            copy_len = (len > 0) ? (len - 1) : 0;
            append_nl = true;
        } else if (hi == STAGE_TAG_HCACHE) {
            src = d_hcache_buf + (uint32_t)(stag & 0xFFFFFFFFULL);
        } else {
            src = d_stage_buf + stag;
        }

        if (copy_len >= 64u) {
            uint32_t head = (uint32_t)((4u - ((uintptr_t)dst & 3u)) & 3u);
            if (lane < head) dst[lane] = src[lane];
            uint32_t rem = copy_len - head;
            char* d_al = dst + head;
            const char* s_al = src + head;
            uint32_t smis = (uint32_t)((uintptr_t)s_al & 3u);
            if (smis == 0u && rem >= 128u && ((((uintptr_t)d_al | (uintptr_t)s_al) & 15u) == 0u)) {
                uint32_t n16 = rem >> 4;
                const uint4* s16 = (const uint4*)s_al;
                uint4*       d16 = (uint4*)d_al;
                for (uint32_t i = lane; i < n16; i += 32) d16[i] = s16[i];
                for (uint32_t i = (n16 << 4) + lane; i < rem; i += 32) d_al[i] = s_al[i];
            } else if (smis == 0u) {
                uint32_t n4 = rem >> 2;
                const uint32_t* s4 = (const uint32_t*)s_al;
                uint32_t*       d4 = (uint32_t*)d_al;
                for (uint32_t i = lane; i < n4; i += 32) d4[i] = s4[i];
                for (uint32_t i = (n4 << 2) + lane; i < rem; i += 32) d_al[i] = s_al[i];
            } else {
                uint32_t n4 = rem >> 2;
                const uint32_t* sp = (const uint32_t*)((uintptr_t)s_al & ~uintptr_t(3u));
                uint32_t*       d4 = (uint32_t*)d_al;
                uint32_t sh = smis << 3;
                for (uint32_t i = lane; i < n4; i += 32) {
                    d4[i] = __funnelshift_r(__ldg(sp + i), __ldg(sp + i + 1u), sh);
                }
                for (uint32_t i = (n4 << 2) + lane; i < rem; i += 32) d_al[i] = s_al[i];
            }
        } else {
            for (uint32_t i = lane; i < copy_len; i += 32) dst[i] = src[i];
        }
        if (append_nl && lane == 0) dst[copy_len] = '\n';
    }
}

__global__ void k_pp_fill_tu_offsets(
    const uint32_t* __restrict__ d_tu_chunk_off,
    const uint32_t* __restrict__ d_tu_chunk_cnt,
    const uint32_t* __restrict__ d_chunk_out_off,
    uint32_t num_tus,
    TuDesc* __restrict__ d_tus)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    uint32_t c_start = d_tu_chunk_off[tu];
    uint32_t c_end   = c_start + d_tu_chunk_cnt[tu];
    uint32_t b_start = d_chunk_out_off[c_start];
    uint32_t b_end   = d_chunk_out_off[c_end];
    d_tus[tu].pp_off = b_start;
    d_tus[tu].pp_len = (b_end > b_start) ? (b_end - b_start) : 0;
}

// ============================================================
// Persistent VFS Pass-0 Cache + Wave Scratch Pool (Run Pass 0 ONCE!)
// ============================================================
struct PpDevBuf {
    void*  ptr = nullptr;
    size_t cap = 0;
    template <typename T>
    T* ensure(size_t count) {
        size_t bytes = count * sizeof(T);
        if (bytes == 0) bytes = 16;
        if (bytes > cap) {
            if (ptr) CUDA_CHECK(cudaFree(ptr));
            CUDA_CHECK(cudaMalloc(&ptr, bytes));
            cap = bytes;
        }
        return (T*)ptr;
    }
    void release() { if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; } }
};

// Two-stage miss deduplication + TRUE super-heavy-first LPT bucketing (top ~1% stragglers launch at t=0.00ms!)
__global__ void k_pp_dedup_misses(
    const char* __restrict__ d_vfs_data,
    const uint32_t* __restrict__ d_sheavy_bloom,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_miss_cids,
    uint32_t num_misses,
    uint32_t* __restrict__ d_dedup_ht, // [65536] initialized to 0
    uint32_t* __restrict__ d_heavy_cids,
    uint32_t* __restrict__ d_heavy_cnt,
    uint32_t* __restrict__ d_uniq_cids,
    uint32_t* __restrict__ d_uniq_cnt,
    uint32_t* __restrict__ d_dup_cids,
    uint32_t* __restrict__ d_dup_cnt)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_misses) return;
    uint32_t cid = d_miss_cids[idx];
    PpChunk c = d_chunks[cid];
    if (c.flags & CHK_CACHEABLE) {
        uint32_t slot = hc_bucket_of(c.src_off, c.src_len, 65535u);
        uint32_t key = (c.src_off ^ (c.src_len * 2654435761u)) | 1u;
        uint32_t prev = atomicCAS(d_dedup_ht + slot, 0u, key);
        if (prev == key) {
            d_dup_cids[atomicAdd(d_dup_cnt, 1u)] = cid;
            return;
        }
    }
    bool is_super_heavy = false;
    if ((c.flags & CHK_HEAVY) && d_sheavy_bloom && d_vfs_data && c.src_len <= 1024u) {
        const char* s = d_vfs_data + c.src_off;
        uint32_t n = c.src_len;
        uint32_t p = 0;
        while (p < n) {
            unsigned char ch = (unsigned char)s[p];
            if (is_ident_start_ch(ch)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= ch; h *= 1099511628211ULL;
                p++;
                while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                    h ^= (unsigned char)s[p++]; h *= 1099511628211ULL;
                }
                if (bloom_test_ldg(d_sheavy_bloom, PP_HBLOOM_MASK, h)) {
                    is_super_heavy = true;
                    break;
                }
                continue;
            }
            p++;
        }
    } else if (c.flags & CHK_HEAVY) {
        is_super_heavy = (c.src_len > 1024u);
    }
    if (is_super_heavy) {
        d_heavy_cids[atomicAdd(d_heavy_cnt, 1u)] = cid;
    } else {
        d_uniq_cids[atomicAdd(d_uniq_cnt, 1u)] = cid;
    }
}

__global__ void k_pp_recheck_dups(
    PpVfsShared sh,
    PpHdrCacheDev hc,
    const PpTuState* __restrict__ d_states,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_dup_cids,
    uint32_t num_dups,
    uint32_t* __restrict__ d_chunk_out_len,
    uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t* __restrict__ d_rem_cids,
    uint32_t* __restrict__ d_rem_cnt,
    uint32_t* __restrict__ d_hc_stats)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_dups) return;
    uint32_t cid = d_dup_cids[idx];
    PpChunk c = d_chunks[cid];
    const PpTuState& st = d_states[c.tu_id];
    uint32_t b0 = hc_bucket_of(c.src_off, c.src_len, hc.bucket_mask);
    for (uint32_t p = 0; p < 4u; p++) {
        uint32_t base = ((b0 + p) & hc.bucket_mask) * 2u;
        for (uint32_t w = 0; w < 2u; w++) {
            uint32_t slot = base + w;
            uint32_t stv = ld_acquire_u32(hc.state + slot);
            if (stv == 2u) {
                HdrCacheMeta m = hc.meta[slot];
                if (m.src_off == c.src_off && m.src_len == c.src_len && m.line_start == c.line_start) {
                    if (pp_validate_hdr_cache(st, sh, st.bloom, c, m, hc.deps)) {
                        d_chunk_out_len[cid]   = m.out_len;
                        d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_HCACHE << 32) | (uint64_t)m.out_off;
                        if (d_hc_stats) atomicAdd(d_hc_stats + 0, 1u);
                        return;
                    }
                }
            } else if (stv == 0u) {
                p = 4u; break;
            }
        }
    }
    d_rem_cids[atomicAdd(d_rem_cnt, 1u)] = cid;
}

struct GpuPpCache {
    const char* cached_vfs_data = nullptr;
    uint32_t    cached_num_files = 0;
    uint32_t    cached_predefs_len = 0;

    // Pass 0 VFS-wide artifacts (built ONCE per process!)
    uint32_t total_dirs = 0;
    uint32_t num_vfs_gaps = 0;
    uint32_t num_vmd_defs = 0;
    uint32_t tmpl_hash_cap = 0;
    uint32_t tmpl_once_words = 0;
    uint32_t tmpl_pp_len = 0;
    PpDevBuf vfs_scan, vfs_keys, vfs_owners;
    PpDevBuf dirs, fdir_s, fdir_e, fbase_nl, file_pure_guard, chunk_st, chunk_nl;
    PpDevBuf gap_sub_cnt, gap_sub_off, vfs_subchunks, gap_cache;
    PpDevBuf gtile_cnt, gtile_off, gtile_desc, gtile_scan, gtile_pbal, ggap_meta, gtile_ccnt, gtile_coff, gtile_cuts, gflat_cuts;
    PpDevBuf vmd_defs, vmd_params, vmd_text, vmd_nr_segs, global_bloom, undef_bloom, mut_bloom, heavy_bloom, heavy_bloom2, sheavy_bloom, predef_ids, if_bc;
    PpDevBuf tmpl_hash, tmpl_macros, tmpl_bloom, tmpl_once, tmpl_state, tmpl_pp_buf;
    // Persistent ftlc-style Pass-1 per-header macro-batch replay cache
    PpDevBuf p1_hdr_state, p1_hdr_meta, p1_hdr_acts, p1_hdr_deps, p1_hdr_bumps;
    uint32_t p1_hdr_acts_cap = 0;
    uint32_t p1_hdr_deps_cap = 0;
    // Persistent dep-verified per-directive #if fallback cache
    PpDevBuf if_fb_state, if_fb_meta, if_fb_deps, if_fb_bump;
    uint32_t if_fb_deps_cap = 0;
    PpDevBuf fb_tus;
    // Persistent Multi-PCH PpTuState snapshots (K <= 4, cloned in ~0.5ms per wave!)
    uint32_t num_pch_states = 0;
    PpDevBuf pch_hash, pch_macros, pch_bloom, pch_once, pch_states;
    // Persistent cross-wave content-keyed 2-way header expansion cache
    PpDevBuf hcache_state, hcache_meta, hcache_deps, hcache_buf, hcache_bumps;
    uint32_t hcache_buckets  = 0;
    uint32_t hcache_deps_cap = 0;
    uint32_t hcache_buf_cap  = 0;

    // Reusable per-wave buffers (0 per-wave cudaMalloc/cudaFree!)
    PpDevBuf all_hash, all_macros, all_bloom, all_once, states;
    PpDevBuf skel_scr, raw_chunks, tu_ccnt, tu_coff, raw_flat_chunks, split_cnt, split_off, giant_rids, tu_ccnt_final, tu_coff_final, flat_chunks;
    PpDevBuf tiles, miss_cids, dedup_ht, heavy_cids, uniq_cids, dup_cids, rem_cids, cout_len, cout_off, stage_off, stage_buf, exp_scr, worker_out, exp_ccache, exp_cc_text;
    PpDevBuf tu_mcnt, tu_hcnt, tu_moff, tu_hoff, tu_hpos, tu_upos, sorted_cids;
    PpDevBuf cub_tmp, counters;
    cudaEvent_t e0 = nullptr, e1 = nullptr;

    void init_events() {
        if (!e0) {
            CUDA_CHECK(cudaEventCreate(&e0));
            gpu_prefer_max_l1(k_vfs_fold_tmpl_ifs);
            cudaFuncSetAttribute(k_pp_skeleton_fast, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_pp_skeleton, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_pp_fast_resolve, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_pp_expand_misses, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
        }
        if (!e1) CUDA_CHECK(cudaEventCreate(&e1));
    }

    void release_all() {
        cached_vfs_data = nullptr;
        dirs.release(); fdir_s.release(); fdir_e.release(); fbase_nl.release(); file_pure_guard.release();
        vfs_scan.release(); vfs_keys.release(); vfs_owners.release();
        chunk_st.release(); chunk_nl.release();
        gap_sub_cnt.release(); gap_sub_off.release(); vfs_subchunks.release(); gap_cache.release();
        gtile_cnt.release(); gtile_off.release(); gtile_desc.release(); gtile_scan.release();
        gtile_pbal.release(); ggap_meta.release(); gtile_ccnt.release(); gtile_coff.release();
        gtile_cuts.release(); gflat_cuts.release();
        vmd_defs.release(); vmd_params.release(); vmd_text.release(); vmd_nr_segs.release();
        global_bloom.release(); undef_bloom.release(); mut_bloom.release(); heavy_bloom.release(); heavy_bloom2.release(); sheavy_bloom.release(); predef_ids.release(); if_bc.release();
        tmpl_hash.release(); tmpl_macros.release(); tmpl_bloom.release();
        tmpl_once.release(); tmpl_state.release(); tmpl_pp_buf.release();
        p1_hdr_state.release(); p1_hdr_meta.release(); p1_hdr_acts.release(); p1_hdr_deps.release(); p1_hdr_bumps.release();
        if_fb_state.release(); if_fb_meta.release(); if_fb_deps.release(); if_fb_bump.release(); fb_tus.release();
        num_pch_states = 0;
        pch_hash.release(); pch_macros.release(); pch_bloom.release(); pch_once.release(); pch_states.release();
        hcache_state.release(); hcache_meta.release(); hcache_deps.release();
        hcache_buf.release(); hcache_bumps.release();
        all_hash.release(); all_macros.release(); all_bloom.release(); all_once.release(); states.release();
        skel_scr.release(); raw_chunks.release(); tu_ccnt.release(); tu_coff.release();
        raw_flat_chunks.release(); split_cnt.release(); split_off.release(); giant_rids.release();
        tu_ccnt_final.release(); tu_coff_final.release(); flat_chunks.release();
        tiles.release(); miss_cids.release(); dedup_ht.release(); heavy_cids.release(); uniq_cids.release(); dup_cids.release(); rem_cids.release(); cout_len.release(); cout_off.release(); stage_off.release(); stage_buf.release(); exp_scr.release(); worker_out.release(); exp_ccache.release(); exp_cc_text.release();
        tu_mcnt.release(); tu_hcnt.release(); tu_moff.release(); tu_hoff.release(); tu_hpos.release(); tu_upos.release(); sorted_cids.release();
        cub_tmp.release(); counters.release();
        if (e0) { cudaEventDestroy(e0); e0 = nullptr; }
        if (e1) { cudaEventDestroy(e1); e1 = nullptr; }
    }
};

static GpuPpCache g_pp_cache;

inline void pp_invalidate_cache() {
    g_pp_cache.cached_vfs_data = nullptr;
    g_pp_cache.cached_num_files = 0;
    g_pp_cache.cached_predefs_len = 0;
    g_pp_cache.num_pch_states = 0;
}

inline void pp_release_cache() {
    g_pp_cache.release_all();
}

inline void pp_ensure_vfs_pass0(const GpuVfs& vfs, bool heavy_hdrs, bool linux_hdrs) {
    GpuPpCache& C = g_pp_cache;
    uint32_t want_hash_cap = linux_hdrs ? 8192u : 4096u;
    if (C.cached_vfs_data == vfs.d_data && C.cached_num_files == vfs.num_files &&
        C.cached_predefs_len == vfs.predefs_len && C.tmpl_hash_cap == want_hash_cap) {
        return; // Pass 0 + Template ALREADY CACHED!
    }
    bool tr0 = (getenv("GPUCC_TRACE") != nullptr);
    cudaEvent_t p0e[8], p0c[5];
    if (tr0) {
        for (int i = 0; i < 8; i++) cudaEventCreate(&p0e[i]);
        for (int i = 0; i < 5; i++) cudaEventCreate(&p0c[i]);
        cudaEventRecord(p0e[0]);
    }

    uint32_t vn = vfs.data_size;
    uint32_t vchunks = (vn + VFS_DFA_CHUNK - 1) / VFS_DFA_CHUNK;
    if (vchunks < 1) vchunks = 1;

    // Reuse scan storage across waves and --next jobs. Put 64-bit arrays
    // first so the three trailing uint32_t arrays need no padding.
    size_t words = 4ull * vchunks + 3ull * (vchunks + 1);
    auto* d_vdfa = C.vfs_scan.ensure<uint64_t>((words + 1) / 2);
    auto* d_vdfa_pre = d_vdfa + vchunks;
    auto* d_vnl = reinterpret_cast<uint32_t*>(d_vdfa_pre + vchunks);
    auto* d_vdcnt = d_vnl + vchunks + 1;
    auto* d_vdoff = d_vdcnt + vchunks + 1;
    uint32_t *d_vnl_pre = C.chunk_nl.ensure<uint32_t>(vchunks + 1);
    uint8_t  *d_chunk_st = C.chunk_st.ensure<uint8_t>(vchunks + 1);
    CUDA_CHECK(cudaMemset(d_vnl + vchunks, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_vdcnt + vchunks, 0, sizeof(uint32_t)));

    uint32_t warp_grid = (vchunks + VFS_WARPS_PER_BLOCK - 1) / VFS_WARPS_PER_BLOCK;
    uint32_t vgrid   = (vchunks + 255u) / 256u;
    k_vfs_dfa_reduce<<<warp_grid, 32 * VFS_WARPS_PER_BLOCK>>>(vfs.d_data, vn, d_vdfa, d_vnl, vchunks);

    DfaComposeOp dfa_op;
    size_t tb1 = 0, tb2 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveScan(nullptr, tb1, d_vdfa, d_vdfa_pre, dfa_op, DFA_IDENTITY, vchunks));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb2, d_vnl, d_vnl_pre, vchunks + 1));
    void* d_vtmp = C.cub_tmp.ensure<uint8_t>((tb1 > tb2 ? tb1 : tb2) + 16);
    CUDA_CHECK(cub::DeviceScan::ExclusiveScan(d_vtmp, tb1, d_vdfa, d_vdfa_pre, dfa_op, DFA_IDENTITY, vchunks));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_vtmp, tb2, d_vnl, d_vnl_pre, vchunks + 1));

    k_vfs_dir_count<<<warp_grid, 32 * VFS_WARPS_PER_BLOCK>>>(vfs.d_data, vn, d_vdfa_pre, d_vdcnt, d_chunk_st, vchunks);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_vtmp, tb2, d_vdcnt, d_vdoff, vchunks + 1));
    uint32_t total_dirs = 0;
    CUDA_CHECK(cudaMemcpy(&total_dirs, d_vdoff + vchunks, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    C.total_dirs = total_dirs;

    VfsDirEntry* d_dirs = C.dirs.ensure<VfsDirEntry>(total_dirs + 1);
    uint32_t* d_fdir_s  = C.fdir_s.ensure<uint32_t>(vfs.num_files + 1);
    uint32_t* d_fdir_e  = C.fdir_e.ensure<uint32_t>(vfs.num_files + 1);
    uint32_t* d_fbase_nl = C.fbase_nl.ensure<uint32_t>(vfs.num_files + 1);
    uint8_t*  d_pure_g  = C.file_pure_guard.ensure<uint8_t>(vfs.num_files + 1);

    auto* d_dir_keys = C.vfs_keys.ensure<uint32_t>(total_dirs + 1);
    auto* d_owner_fid = C.vfs_owners.ensure<int32_t>(total_dirs + 1);
    CUDA_CHECK(cudaMemset(d_owner_fid, 0xFF, sizeof(int32_t) * (total_dirs + 1)));

    k_vfs_dir_emit<<<vgrid, 256>>>(vfs.d_data, vn, d_vdfa_pre, d_vnl_pre, d_vdcnt, d_vdoff, vchunks, d_dirs, d_dir_keys);
    k_vfs_map_file_dirs<<<(vfs.num_files + 255) / 256, 256>>>(
        vfs.d_files, vfs.num_files, d_dir_keys, total_dirs, d_vnl_pre, vfs.d_data,
        d_fdir_s, d_fdir_e, d_fbase_nl);
    if (total_dirs > 0) {
        k_vfs_dir_owner<<<(total_dirs + 255) / 256, 256>>>(
            vfs.d_files, vfs.num_files, d_dir_keys, total_dirs, d_owner_fid);
    }
    if (tr0) cudaEventRecord(p0e[1]);


    // Build shared immutable VfsMacroDef pool + global Bloom filters!
    uint32_t max_defs   = total_dirs + GPUCC_MAX_PREDEFS;
    uint32_t max_params = max_defs * 2u + 4096u;
    uint32_t max_text   = vfs.data_size + vfs.predefs_len + 65536u;
    if (max_text < 4 * 1024 * 1024u) max_text = 4 * 1024 * 1024u;

    VfsMacroDef*   d_defs   = C.vmd_defs.ensure<VfsMacroDef>(max_defs);
    VfsMacroParam* d_params = C.vmd_params.ensure<VfsMacroParam>(max_params);
    char*          d_text   = C.vmd_text.ensure<char>(max_text + 16u);
    uint32_t*      d_gbloom = C.global_bloom.ensure<uint32_t>(PP_GBLOOM_WORDS);
    uint32_t*      d_ubloom = C.undef_bloom.ensure<uint32_t>(PP_UBLOOM_WORDS);
    uint32_t*      d_hbloom  = C.heavy_bloom.ensure<uint32_t>(PP_HBLOOM_WORDS);
    uint32_t*      d_shbloom = C.sheavy_bloom.ensure<uint32_t>(PP_HBLOOM_WORDS);
    uint32_t*      d_pids    = C.predef_ids.ensure<uint32_t>(GPUCC_MAX_PREDEFS);
    uint32_t*      d_cnts    = C.counters.ensure<uint32_t>(16); // [0]=ndefs,[1]=nparams,[2]=txt,[3]=npdefs,[4]=tmpl_nc
    CUDA_CHECK(cudaMemset(d_gbloom,  0, PP_GBLOOM_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_ubloom,  0, PP_UBLOOM_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_hbloom,  0, PP_HBLOOM_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_shbloom, 0, PP_HBLOOM_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_cnts,    0, 16 * sizeof(uint32_t)));

    if (total_dirs > 0) {
        k_vfs_predecode_dirs<<<(total_dirs + 255) / 256, 256>>>(
            vfs, d_dirs, d_owner_fid, total_dirs,
            d_defs, d_cnts + 0, max_defs,
            d_params, d_cnts + 1, max_params,
            d_text, d_cnts + 2, max_text,
            d_gbloom, d_ubloom);
    }

    k_vfs_parse_predefs<<<1, PP_PREDEF_THREADS>>>(
        vfs.d_predefs, vfs.predefs_len,
        d_defs, d_cnts + 0, max_defs,
        d_params, d_cnts + 1, max_params,
        d_text, d_cnts + 2, max_text,
        d_gbloom, d_pids, d_cnts + 3);

    uint32_t h_cnts[4] = {};
    CUDA_CHECK(cudaMemcpy(h_cnts, d_cnts, sizeof(uint32_t) * 4, cudaMemcpyDeviceToHost));
    if (tr0) cudaEventRecord(p0e[2]);
    C.num_vmd_defs = h_cnts[0];
    uint32_t num_predefs = h_cnts[3];

    if (C.num_vmd_defs > 0) {
        uint32_t mgrid = (C.num_vmd_defs + 255) / 256;
        uint32_t max_nr_segs = C.num_vmd_defs * 4u + 4096u;
        VfsNrSeg* d_nr_segs = C.vmd_nr_segs.ensure<VfsNrSeg>(max_nr_segs);
        CUDA_CHECK(cudaMemset(d_cnts + 5, 0, sizeof(uint32_t)));
        k_vfs_classify_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_params, d_text, d_gbloom, d_hbloom,
                                              d_nr_segs, d_cnts + 5, max_nr_segs, d_shbloom);
        // Propagate heavy-macro Bloom 4 hops + super-heavy Bloom 4 hops (catches percpu_add_op -> __IP6_ADD_STATS & ALTERNATIVE_2 -> cpu_feature_enabled!)
        uint32_t* d_hbloom2 = C.heavy_bloom2.ensure<uint32_t>(PP_HBLOOM_WORDS);
        CUDA_CHECK(cudaMemcpy(d_hbloom2, d_shbloom, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_shbloom, d_hbloom2);
        CUDA_CHECK(cudaMemcpy(d_shbloom, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom2, d_shbloom);
        CUDA_CHECK(cudaMemcpy(d_hbloom2, d_shbloom, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_shbloom, d_hbloom2);
        CUDA_CHECK(cudaMemcpy(d_shbloom, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom2, d_shbloom);

        CUDA_CHECK(cudaMemcpy(d_hbloom2, d_hbloom, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom, d_hbloom2);
        CUDA_CHECK(cudaMemcpy(d_hbloom, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom2, d_hbloom);
        CUDA_CHECK(cudaMemcpy(d_hbloom2, d_hbloom, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom, d_hbloom2);
        CUDA_CHECK(cudaMemcpy(d_hbloom, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom2, d_hbloom);
    }
    if (tr0) cudaEventRecord(p0c[0]);
    // Small batches otherwise schedule only a handful of blocks. Give
    // divergent scans independent warps while the grid is occupancy limited.
    uint32_t gap_threads = total_dirs + vfs.num_files <= 128u * gpu_dev_info().sm_count ? 1u : 256u;
    if (total_dirs > 0) {
        k_vfs_classify_gaps<<<(total_dirs + gap_threads - 1) / gap_threads, gap_threads>>>(
            vfs, d_dirs, d_owner_fid, d_fdir_s, total_dirs, d_gbloom, d_hbloom);
    }
    if (tr0) cudaEventRecord(p0c[1]);
    // Pre-split ALL static VFS gaps ONCE across 82 SMs (makes Pass 1.5 an O(1) zero-scan table lookup!)
    uint32_t num_vfs_gaps = total_dirs + vfs.num_files;
    C.num_vfs_gaps = num_vfs_gaps;
    if (num_vfs_gaps > 0) {
        uint32_t norm_tgt = heavy_hdrs ? 1024u : 512u;
        uint32_t* d_gcnt = C.gap_sub_cnt.ensure<uint32_t>(num_vfs_gaps + 1);
        uint32_t* d_goff = C.gap_sub_off.ensure<uint32_t>(num_vfs_gaps + 1);
        uint32_t* d_ggid = C.giant_rids.ensure<uint32_t>(num_vfs_gaps + 1);
        CUDA_CHECK(cudaMemset(d_gcnt + num_vfs_gaps, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_cnts + 6, 0, sizeof(uint32_t)));
        VfsSubChunk* gap_cache = num_vfs_gaps <= PP_GAP_CACHE_LIMIT
            ? C.gap_cache.ensure<VfsSubChunk>(num_vfs_gaps * PP_GAP_CACHE_PIECES) : nullptr;
        uint32_t ggrid = (num_vfs_gaps + gap_threads - 1u) / gap_threads;
        // Amortise the tile scans over substantial inputs with too few
        // independent gaps to hide the latency of long sequential scans.
        // Count and emit must use the same partition to avoid double writes.
        uint32_t serial_limit = gap_threads == 1 && vfs.data_size >= PP_GIANT_TILE_BYTES
            ? 1024u : 4096u;
        k_vfs_presplit_small_count<<<ggrid, gap_threads>>>(
            vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_hbloom,
            total_dirs, num_vfs_gaps, norm_tgt, d_gcnt, d_ggid, d_cnts + 6, gap_cache, serial_limit);
        uint32_t num_vfs_giants = 0;
        CUDA_CHECK(cudaMemcpy(&num_vfs_giants, d_cnts + 6, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (tr0) cudaEventRecord(p0c[2]);
        uint32_t total_gtiles = 0;
        uint32_t*      d_gt_cnt  = nullptr;
        uint32_t*      d_gt_off  = nullptr;
        GiantGapMeta*  d_gg_meta = nullptr;
        GiantTileDesc* d_gt_desc = nullptr;
        uint32_t*      d_gt_ccnt = nullptr;
        uint32_t*      d_gt_coff = nullptr;
        uint32_t*      d_gflat   = nullptr;
        if (num_vfs_giants > 0) {
            d_gt_cnt  = C.gtile_cnt.ensure<uint32_t>(num_vfs_giants + 1);
            d_gt_off  = C.gtile_off.ensure<uint32_t>(num_vfs_giants + 1);
            d_gg_meta = C.ggap_meta.ensure<GiantGapMeta>(num_vfs_giants);
            CUDA_CHECK(cudaMemset(d_gt_cnt + num_vfs_giants, 0, sizeof(uint32_t)));
            uint32_t gng = (num_vfs_giants + 63u) / 64u;
            k_vfs_giant_count_tiles<<<gng, 64u>>>(
                vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_chunk_st,
                total_dirs, d_ggid, num_vfs_giants, d_gt_cnt, d_gg_meta);
            size_t tbt = 0;
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tbt, d_gt_cnt, d_gt_off, num_vfs_giants + 1));
            void* d_ttmp = C.cub_tmp.ensure<uint8_t>(tbt + 16);
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_ttmp, tbt, d_gt_cnt, d_gt_off, num_vfs_giants + 1));
            CUDA_CHECK(cudaMemcpy(&total_gtiles, d_gt_off + num_vfs_giants, sizeof(uint32_t), cudaMemcpyDeviceToHost));

            d_gt_desc = C.gtile_desc.ensure<GiantTileDesc>(total_gtiles + 1);
            GiantTileScan* d_gt_scan = C.gtile_scan.ensure<GiantTileScan>(total_gtiles + 1);
            int*           d_gt_pbal = C.gtile_pbal.ensure<int>(total_gtiles + 1);
            d_gt_ccnt = C.gtile_ccnt.ensure<uint32_t>(total_gtiles + 1);
            d_gt_coff = C.gtile_coff.ensure<uint32_t>(total_gtiles + 1);
            uint32_t* d_gt_cuts = C.gtile_cuts.ensure<uint32_t>((size_t)total_gtiles * PP_MAX_TILE_CUTS + 16);
            CUDA_CHECK(cudaMemset(d_gt_ccnt + total_gtiles, 0, sizeof(uint32_t)));

            k_vfs_giant_build_tiles<<<gng, 64u>>>(d_ggid, d_gt_cnt, d_gt_off, d_gg_meta, num_vfs_giants, d_gt_desc);
            k_vfs_giant_tile_scan<<<total_gtiles, 256u>>>(
                vfs.d_data, d_chunk_st, d_gbloom, d_hbloom, d_gt_desc, d_gg_meta, total_gtiles, d_gt_scan);
            k_vfs_giant_reduce<<<gng, 64u>>>(
                d_gt_cnt, d_gt_off, d_gt_scan, num_vfs_giants, norm_tgt, d_gg_meta, d_gt_pbal);
            k_vfs_giant_tile_split<<<total_gtiles, 256u>>>(
                vfs.d_data, d_chunk_st, d_hbloom, d_gt_desc, d_gg_meta, d_gt_pbal, total_gtiles, d_gt_ccnt, d_gt_cuts);

            size_t tbc = 0;
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tbc, d_gt_ccnt, d_gt_coff, total_gtiles + 1));
            void* d_ctmp = C.cub_tmp.ensure<uint8_t>(tbc + 16);
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_ctmp, tbc, d_gt_ccnt, d_gt_coff, total_gtiles + 1));
            uint32_t total_gcuts = 0;
            CUDA_CHECK(cudaMemcpy(&total_gcuts, d_gt_coff + total_gtiles, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            d_gflat = C.gflat_cuts.ensure<uint32_t>(total_gcuts + 1);
            k_vfs_giant_compact_cuts<<<total_gtiles, 128u>>>(d_gt_ccnt, d_gt_coff, d_gt_cuts, total_gtiles, d_gflat);
            k_vfs_giant_fill_gap_cnt<<<gng, 64u>>>(d_ggid, d_gt_cnt, d_gt_off, d_gt_coff, num_vfs_giants, d_gcnt);
        }
        if (tr0) cudaEventRecord(p0c[3]);
        size_t tbg = 0;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tbg, d_gcnt, d_goff, num_vfs_gaps + 1));
        void* d_gtmp = C.cub_tmp.ensure<uint8_t>(tbg + 16);
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_gtmp, tbg, d_gcnt, d_goff, num_vfs_gaps + 1));
        uint32_t total_vfs_sub = 0;
        CUDA_CHECK(cudaMemcpy(&total_vfs_sub, d_goff + num_vfs_gaps, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        VfsSubChunk* d_vsub = C.vfs_subchunks.ensure<VfsSubChunk>(total_vfs_sub + 1);
        k_vfs_presplit_small_emit<<<ggrid, gap_threads>>>(
            vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_hbloom,
            total_dirs, num_vfs_gaps, norm_tgt, d_goff, d_vsub, gap_cache, serial_limit);
        if (tr0) cudaEventRecord(p0c[4]);
        if (total_gtiles > 0) {
            k_vfs_giant_tile_emit<<<total_gtiles, 128u>>>(
                vfs.d_data, d_vnl_pre, d_gbloom, d_gt_desc, d_gg_meta, d_gt_cnt, d_gt_off,
                d_gt_ccnt, d_gt_coff, d_gflat, d_goff, total_gtiles, d_vsub);
        }
    } else if (tr0) {
        cudaEventRecord(p0c[2]); cudaEventRecord(p0c[3]); cudaEventRecord(p0c[4]);
    }
    if (tr0) cudaEventRecord(p0e[3]);
    k_vfs_link_if_and_guards<<<(vfs.num_files + 255) / 256, 256>>>(
        vfs, d_dirs, d_fdir_s, d_fdir_e, d_ubloom, d_pure_g);
    if (tr0) cudaEventRecord(p0e[4]);

    // Build Template Snapshot (CLI -D predefs + -include forced headers ONCE!)
    uint32_t once_words = (vfs.num_files + 31) / 32 + 1;
    uint32_t tmpl_max_macros = linux_hdrs ? 49152u : 16384u;
    C.tmpl_hash_cap   = want_hash_cap;
    C.tmpl_once_words = once_words;

    uint16_t*   d_thash   = C.tmpl_hash.ensure<uint16_t>(want_hash_cap);
    PpMacroVer* d_tmacros = C.tmpl_macros.ensure<PpMacroVer>(tmpl_max_macros);
    uint32_t*   d_tbloom  = C.tmpl_bloom.ensure<uint32_t>(PP_BLOOM_WORDS);
    uint32_t*   d_tonce   = C.tmpl_once.ensure<uint32_t>(once_words);
    PpTuState*  d_tstate  = C.tmpl_state.ensure<PpTuState>(1);
    CUDA_CHECK(cudaMemset(d_thash,  0xFF, want_hash_cap * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemset(d_tbloom, 0,    PP_BLOOM_WORDS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_tonce,  0,    once_words * sizeof(uint32_t)));

    PpTuState h_ts{};
    h_ts.hash_head   = d_thash;
    h_ts.hash_cap    = want_hash_cap;
    h_ts.macros      = d_tmacros;
    h_ts.max_macros  = tmpl_max_macros;
    h_ts.bloom       = d_tbloom;
    h_ts.pragma_once = d_tonce;
    CUDA_CHECK(cudaMemcpy(d_tstate, &h_ts, sizeof(PpTuState), cudaMemcpyHostToDevice));

    uint32_t* d_tmpl_fids = nullptr;
    uint32_t* d_reinc_tmpl = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmpl_fids,  once_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_reinc_tmpl, once_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_tmpl_fids,  0, once_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_reinc_tmpl, 0, once_words * sizeof(uint32_t)));

    PpVfsShared sh{d_defs, d_params, d_text, nullptr, 0, nullptr, (const VfsNrSeg*)C.vmd_nr_segs.ptr};
    char* d_tscr = C.skel_scr.ensure<char>(65536);
    PpChunk* d_tchunks = C.raw_chunks.ensure<PpChunk>(4096);
    k_pp_build_template<<<1, 1>>>(
        vfs, sh, d_tstate, d_tscr, 65536,
        d_dirs, total_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, d_pure_g,
        d_pids, num_predefs, d_tchunks, 4096, d_cnts + 4, d_tmpl_fids);
    if (tr0) cudaEventRecord(p0e[5]);

    // Pass 0.5: Fold ALL template-constant #ifdef/#ifndef/#if/#elif (e.g. Linux IS_ENABLED(CONFIG_*)) ONCE in parallel!
    uint32_t h_folded = 0, h_num_ifs = 0;
    if (total_dirs > 0) {
        uint32_t* d_mbloom = C.mut_bloom.ensure<uint32_t>(PP_GBLOOM_WORDS);
        CUDA_CHECK(cudaMemset(d_mbloom, 0, PP_GBLOOM_WORDS * sizeof(uint32_t)));
        uint32_t dgrid = (total_dirs + 255) / 256;
        k_vfs_mark_mutable_macros<<<dgrid, 256>>>(d_dirs, d_owner_fid, total_dirs, d_defs, d_tmpl_fids, d_tstate, d_mbloom, d_reinc_tmpl);
        k_vfs_mark_reinc_tmpl_macros<<<dgrid, 256>>>(d_dirs, d_owner_fid, total_dirs, d_defs, d_reinc_tmpl, d_mbloom);

        uint32_t* d_if_list = C.miss_cids.ensure<uint32_t>(total_dirs + 1);
        // d_cnts[12]=num_ifs, d_cnts[13]=next_if, d_cnts[14]=folded_cnt
        CUDA_CHECK(cudaMemset(d_cnts + 12, 0, 4 * sizeof(uint32_t)));
        k_vfs_fold_tmpl_ifdefs<<<dgrid, 256>>>(
            vfs, sh, d_tstate, d_dirs, d_owner_fid, total_dirs, d_tmpl_fids, d_mbloom,
            d_if_list, d_cnts + 12, d_cnts + 14);
        CUDA_CHECK(cudaMemcpy(&h_num_ifs, d_cnts + 12, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (h_num_ifs > 0) {
            uint32_t max_fw = (uint32_t)gpu_dev_info().sm_count * 16u;
            uint32_t fw = (h_num_ifs < max_fw) ? h_num_ifs : max_fw;
            const uint32_t fscr_sz = 16384u;
            char* d_fscr = C.skel_scr.ensure<char>((size_t)fw * fscr_sz);
            k_vfs_fold_tmpl_ifs<<<fw, 1>>>(
                vfs, sh, d_tstate, d_dirs, d_owner_fid, d_fbase_nl, d_gbloom, d_mbloom,
                d_if_list, h_num_ifs, d_cnts + 13, d_fscr, fscr_sz, d_cnts + 14);
            // Pass 0.5d: Pre-compile remaining unfolded #if/#elif into 16B bytecode!
            uint32_t max_if_bc = h_num_ifs * 16u + 4096u;
            IfBcInst* d_if_bc = C.if_bc.ensure<IfBcInst>(max_if_bc);
            CUDA_CHECK(cudaMemset(d_cnts + 15, 0, sizeof(uint32_t)));
            k_vfs_compile_ifs<<<(h_num_ifs + 127u) / 128u, 128u>>>(
                vfs, d_dirs, d_if_list, h_num_ifs, d_if_bc, d_cnts + 15, max_if_bc);
        }
        if (getenv("GPUCC_TRACE")) {
            CUDA_CHECK(cudaMemcpy(&h_folded, d_cnts + 14, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }
    }
    cudaFree(d_tmpl_fids);
    cudaFree(d_reinc_tmpl);

    uint32_t tmpl_nc = 0;
    CUDA_CHECK(cudaMemcpy(&tmpl_nc, d_cnts + 4, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    C.tmpl_pp_len = 0;
    if (tmpl_nc > 0) {
        // Expand template forced-header chunks ONCE into C.tmpl_pp_buf!
        PpTile h_tile{0, 0, tmpl_nc};
        PpTile* d_tile = C.tiles.ensure<PpTile>(1);
        CUDA_CHECK(cudaMemcpy(d_tile, &h_tile, sizeof(PpTile), cudaMemcpyHostToDevice));
        uint32_t* d_clen = C.cout_len.ensure<uint32_t>(tmpl_nc + 1);
        uint32_t* d_coff = C.cout_off.ensure<uint32_t>(tmpl_nc + 1);
        uint64_t* d_soff = C.stage_off.ensure<uint64_t>(tmpl_nc + 1);
        char* d_sbuf = C.stage_buf.ensure<char>(8 * 1024 * 1024);
        PpHdrCacheDev no_hc{};
        uint32_t tw = (tmpl_nc < 64u) ? tmpl_nc : 64u;
        char* d_escr = C.exp_scr.ensure<char>((size_t)tw * 262144u);
        char* d_wout = C.worker_out.ensure<char>((size_t)tw * 262144u);
        uint64_t* d_sbump = (uint64_t*)(d_cnts + 8);
        CUDA_CHECK(cudaMemset(d_cnts + 5, 0, 11 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_clen, 0, (tmpl_nc + 1) * sizeof(uint32_t)));

        k_pp_expand_misses<<<tw, 1>>>(
            vfs, sh, no_hc, d_tstate, d_tchunks, nullptr, tmpl_nc, d_cnts + 5,
            d_escr, 262144u, d_wout, 262144u, d_sbuf, d_sbump, 8ULL * 1024 * 1024, d_clen, d_soff, nullptr);

        size_t tb = 0;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb, d_clen, d_coff, tmpl_nc + 1));
        void* dt = C.cub_tmp.ensure<uint8_t>(tb + 16);
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(dt, tb, d_clen, d_coff, tmpl_nc + 1));
        uint32_t tbytes = 0;
        CUDA_CHECK(cudaMemcpy(&tbytes, d_coff + tmpl_nc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        C.tmpl_pp_len = tbytes;
        if (tbytes > 0) {
            char* d_tpp = C.tmpl_pp_buf.ensure<char>(tbytes + 16);
            k_pp_gather_chunks<<<16, 128>>>(vfs.d_data, nullptr, nullptr, d_sbuf, d_tchunks, d_clen, d_coff, d_soff, tmpl_nc, d_tpp);
        }
    }

    // Initialize persistent cross-wave content-keyed 2-way open-addressed header cache!
    C.hcache_buckets  = heavy_hdrs ? 131072u : 16384u;
    C.hcache_deps_cap = heavy_hdrs ? 6000000u : 500000u;
    C.hcache_buf_cap  = heavy_hdrs ? (192u * 1024 * 1024) : (16u * 1024 * 1024);
    size_t hc_slots = (size_t)C.hcache_buckets * 2u;
    uint32_t* d_hcs = C.hcache_state.ensure<uint32_t>(hc_slots);
    C.hcache_meta.ensure<HdrCacheMeta>(hc_slots);
    C.hcache_deps.ensure<HdrCacheDep>(C.hcache_deps_cap);
    C.hcache_buf.ensure<char>(C.hcache_buf_cap);
    uint32_t* d_hcb = C.hcache_bumps.ensure<uint32_t>(16);
    CUDA_CHECK(cudaMemset(d_hcs, 0, sizeof(uint32_t) * hc_slots));
    CUDA_CHECK(cudaMemset(d_hcb, 0, sizeof(uint32_t) * 16));

    // Initialize persistent ftlc-style Pass-1 per-header macro-batch replay cache!
    C.p1_hdr_acts_cap = heavy_hdrs ? 1572864u : 262144u;
    C.p1_hdr_deps_cap = heavy_hdrs ? 262144u  : 32768u;
    uint32_t* d_p1s = C.p1_hdr_state.ensure<uint32_t>(vfs.num_files + 1);
    C.p1_hdr_meta.ensure<PpP1HdrMeta>(vfs.num_files + 1);
    C.p1_hdr_acts.ensure<PpP1Act>(C.p1_hdr_acts_cap);
    C.p1_hdr_deps.ensure<HdrCacheDep>(C.p1_hdr_deps_cap);
    uint32_t* d_p1b = C.p1_hdr_bumps.ensure<uint32_t>(8);
    CUDA_CHECK(cudaMemset(d_p1s, 0, sizeof(uint32_t) * (vfs.num_files + 1)));
    CUDA_CHECK(cudaMemset(d_p1b, 0, sizeof(uint32_t) * 8));

    // Initialize persistent 2-way dep-verified per-directive #if fallback cache!
    C.if_fb_deps_cap = heavy_hdrs ? 32768u : 8192u;
    size_t iffb_slots = ((size_t)total_dirs + 1u) * 2u;
    uint32_t* d_iffbs = C.if_fb_state.ensure<uint32_t>(iffb_slots);
    C.if_fb_meta.ensure<PpIfFbMeta>(iffb_slots);
    C.if_fb_deps.ensure<HdrCacheDep>(C.if_fb_deps_cap);
    uint32_t* d_iffbb = C.if_fb_bump.ensure<uint32_t>(4);
    CUDA_CHECK(cudaMemset(d_iffbs, 0, sizeof(uint32_t) * iffb_slots));
    CUDA_CHECK(cudaMemset(d_iffbb, 0, sizeof(uint32_t) * 4));

    if (tr0) {
        cudaEventRecord(p0e[6]);
        CUDA_CHECK(cudaDeviceSynchronize());
        float dfa_ms=0, pre_ms=0, cls_ms=0, lnk_ms=0, tmp_ms=0, fld_ms=0;
        float cm_ms=0, cg_ms=0, psc_ms=0, pgc_ms=0, pse_ms=0, pge_ms=0;
        cudaEventElapsedTime(&dfa_ms, p0e[0], p0e[1]);
        cudaEventElapsedTime(&pre_ms, p0e[1], p0e[2]);
        cudaEventElapsedTime(&cls_ms, p0e[2], p0e[3]);
        cudaEventElapsedTime(&lnk_ms, p0e[3], p0e[4]);
        cudaEventElapsedTime(&tmp_ms, p0e[4], p0e[5]);
        cudaEventElapsedTime(&fld_ms, p0e[5], p0e[6]);
        cudaEventElapsedTime(&cm_ms,  p0e[2], p0c[0]);
        cudaEventElapsedTime(&cg_ms,  p0c[0], p0c[1]);
        cudaEventElapsedTime(&psc_ms, p0c[1], p0c[2]);
        cudaEventElapsedTime(&pgc_ms, p0c[2], p0c[3]);
        cudaEventElapsedTime(&pse_ms, p0c[3], p0c[4]);
        cudaEventElapsedTime(&pge_ms, p0c[4], p0e[3]);
        fprintf(stderr, "[TRACE-PP] Pass0+Template cached ONCE (vfs_files=%u dirs=%u vmd_defs=%u folded_ifs=%u/%u tmpl_nc=%u tmpl_pp=%uB) [dfa=%.2f pre=%.2f cls=%.2f(cm=%.2f cg=%.2f psc=%.2f pgc=%.2f pse=%.2f pge=%.2f) lnk=%.2f tmpl=%.2f fold=%.2f]\n",
                vfs.num_files, total_dirs, C.num_vmd_defs, h_folded, h_num_ifs, tmpl_nc, C.tmpl_pp_len,
                dfa_ms, pre_ms, cls_ms, cm_ms, cg_ms, psc_ms, pgc_ms, pse_ms, pge_ms, lnk_ms, tmp_ms, fld_ms);
        fflush(stderr);
        for (int i = 0; i < 8; i++) cudaEventDestroy(p0e[i]);
        for (int i = 0; i < 5; i++) cudaEventDestroy(p0c[i]);
    }

    C.cached_vfs_data    = vfs.d_data;
    C.cached_num_files   = vfs.num_files;
    C.cached_predefs_len = vfs.predefs_len;
}

// ============================================================
// Main Entry Point: run_gpu_preprocessor
// ============================================================
inline void run_gpu_preprocessor(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    double& out_ms,
    bool save_as_pchs = false,
    const int8_t* d_tu_pch_id = nullptr)
{
    GpuPpCache& C = g_pp_cache;
    C.init_events();

    bool linux_hdrs = (vfs.num_force_inc > 0);
    bool heavy_hdrs = (vfs.num_files > 400 || linux_hdrs);
    CUDA_CHECK(cudaEventRecord(C.e0));

    bool tr = (getenv("GPUCC_TRACE") != nullptr);
    cudaEvent_t et0, et1, et2, et3;
    if (tr) { cudaEventCreate(&et0); cudaEventCreate(&et1); cudaEventCreate(&et2); cudaEventCreate(&et3); }

    // Pass 0 (cached across all waves!)
    pp_ensure_vfs_pass0(vfs, heavy_hdrs, linux_hdrs);
    if (tr) cudaEventRecord(et0);

    const uint32_t hash_cap_per_tu   = C.tmpl_hash_cap;
    const uint32_t max_macros_per_tu = linux_hdrs ? 49152u : 16384u;
    const uint32_t once_words        = C.tmpl_once_words;
    const uint32_t max_chunks_per_tu = (num_tus <= 16u) ? 65536u : (linux_hdrs ? 16384u : 8192u);
    const uint32_t sm_cnt            = (uint32_t)gpu_dev_info().sm_count;
    const uint32_t max_skeleton_workers = sm_cnt * 4u;
    const uint32_t max_w16           = sm_cnt * 16u;
    const uint32_t max_exp_w         = (gpu_dev_info().vram_bytes >= (9ULL << 30)) ? max_w16 : ((sm_cnt * 8u < 512u) ? (sm_cnt * 8u) : 512u);
    const uint32_t skel_workers      = (num_tus < max_skeleton_workers) ? num_tus : max_skeleton_workers;
    const uint32_t skel_scratch_sz   = 98304u;

    uint16_t*   d_all_hash   = C.all_hash.ensure<uint16_t>((size_t)num_tus * hash_cap_per_tu);
    PpMacroVer* d_all_macros = C.all_macros.ensure<PpMacroVer>((size_t)num_tus * max_macros_per_tu);
    uint32_t*   d_all_bloom  = C.all_bloom.ensure<uint32_t>((size_t)num_tus * PP_BLOOM_WORDS);
    uint32_t*   d_all_once   = C.all_once.ensure<uint32_t>((size_t)num_tus * once_words);
    PpTuState*  d_states     = C.states.ensure<PpTuState>(num_tus);
    char*       d_skel_scr   = C.skel_scr.ensure<char>((size_t)skel_workers * skel_scratch_sz);
    PpChunk*    d_raw_chunks = C.raw_chunks.ensure<PpChunk>((size_t)num_tus * max_chunks_per_tu);
    uint32_t*   d_tu_ccnt    = C.tu_ccnt.ensure<uint32_t>(num_tus + 1);
    uint32_t*   d_tu_coff    = C.tu_coff.ensure<uint32_t>(num_tus + 1);
    uint32_t*   d_cnts       = C.counters.ensure<uint32_t>(20);

    CUDA_CHECK(cudaMemset(d_tu_ccnt, 0, (num_tus + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_cnts + 5, 0, 15 * sizeof(uint32_t)));

    std::vector<PpTuState> h_states(num_tus);
    for (uint32_t t = 0; t < num_tus; t++) {
        PpTuState& s = h_states[t];
        memset(&s, 0, sizeof(s));
        s.hash_head   = d_all_hash   + (size_t)t * hash_cap_per_tu;
        s.hash_cap    = hash_cap_per_tu;
        s.macros      = d_all_macros + (size_t)t * max_macros_per_tu;
        s.max_macros  = max_macros_per_tu;
        s.bloom       = d_all_bloom  + (size_t)t * PP_BLOOM_WORDS;
        s.pragma_once = d_all_once   + (size_t)t * once_words;
    }
    CUDA_CHECK(cudaMemcpy(d_states, h_states.data(), sizeof(PpTuState) * num_tus, cudaMemcpyHostToDevice));

    // Clone pre-expanded -D + -include template (or Multi-PCH snapshot!) into all TUs in wave (~0.3ms!)
    const PpTuState* d_pch_st = (!save_as_pchs && C.num_pch_states > 0 && d_tu_pch_id)
                                ? (const PpTuState*)C.pch_states.ptr : nullptr;
    k_pp_clone_template<<<num_tus, 256>>>(
        (const PpTuState*)C.tmpl_state.ptr, d_pch_st, d_pch_st ? d_tu_pch_id : nullptr,
        d_states, num_tus, once_words);

    PpVfsShared sh{
        (const VfsMacroDef*)C.vmd_defs.ptr,
        (const VfsMacroParam*)C.vmd_params.ptr,
        (const char*)C.vmd_text.ptr,
        (const char*)C.tmpl_pp_buf.ptr,
        C.tmpl_pp_len,
        (const IfBcInst*)C.if_bc.ptr,
        (const VfsNrSeg*)C.vmd_nr_segs.ptr
    };

    PpP1HdrCache p1h{
        (uint32_t*)C.p1_hdr_state.ptr,
        (PpP1HdrMeta*)C.p1_hdr_meta.ptr,
        (PpP1Act*)C.p1_hdr_acts.ptr,
        (HdrCacheDep*)C.p1_hdr_deps.ptr,
        (uint32_t*)C.p1_hdr_bumps.ptr,
        C.p1_hdr_acts_cap,
        C.p1_hdr_deps_cap
    };

    PpIfFbCache iffb{
        (uint32_t*)C.if_fb_state.ptr,
        (PpIfFbMeta*)C.if_fb_meta.ptr,
        (HdrCacheDep*)C.if_fb_deps.ptr,
        (uint32_t*)C.if_fb_bump.ptr,
        C.if_fb_deps_cap,
        (const uint32_t*)C.global_bloom.ptr
    };
    uint32_t* d_fb_tus = C.fb_tus.ensure<uint32_t>(num_tus + 1);

    // Pass 1: Lean ~30KB SASS k_pp_skeleton_fast (32-lane warp-parallel p1hdr replay) + exact fallback for rare TUs!
    uint32_t* d_p1_prof = nullptr;
    uint32_t* d_fb_diag = nullptr;
    if (tr) {
        CUDA_CHECK(cudaMalloc(&d_p1_prof, 16 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_p1_prof, 0, 16 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_fb_diag, 4 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_fb_diag, 0, 4 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset((uint32_t*)C.p1_hdr_bumps.ptr + 2, 0, 2 * sizeof(uint32_t)));
    }
    // d_cnts[5]=next_tu_fast, d_cnts[16]=num_fb, d_cnts[17]=next_tu_slow
    k_pp_skeleton_fast<<<skel_workers, 32>>>(
        vfs, sh, d_tus, num_tus, d_cnts + 5, d_states, d_skel_scr, skel_scratch_sz,
        (const VfsDirEntry*)C.dirs.ptr, C.total_dirs, (const uint32_t*)C.fdir_s.ptr,
        (const uint32_t*)C.fdir_e.ptr, (const uint32_t*)C.fbase_nl.ptr,
        (const uint8_t*)C.file_pure_guard.ptr,
        d_raw_chunks, d_tu_ccnt, max_chunks_per_tu, d_pch_st ? d_tu_pch_id : nullptr,
        d_p1_prof, p1h, iffb, once_words, d_fb_tus, d_cnts + 16, d_fb_diag);
    uint32_t h_num_fb = 0;
    CUDA_CHECK(cudaMemcpy(&h_num_fb, d_cnts + 16, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (tr && d_fb_diag) {
        if (h_num_fb > 0) {
            uint32_t fd[4] = {};
            CUDA_CHECK(cudaMemcpy(fd, d_fb_diag, sizeof(fd), cudaMemcpyDeviceToHost));
            char dtxt[96] = "";
            if (fd[2] < C.total_dirs) {
                VfsDirEntry de{};
                CUDA_CHECK(cudaMemcpy(&de, (const VfsDirEntry*)C.dirs.ptr + fd[2], sizeof(de), cudaMemcpyDeviceToHost));
                uint32_t dl = (de.global_end > de.global_start) ? (de.global_end - de.global_start) : 0;
                if (dl > 95) dl = 95;
                if (de.global_start + dl <= vfs.data_size) {
                    CUDA_CHECK(cudaMemcpy(dtxt, vfs.d_data + de.global_start, dl, cudaMemcpyDeviceToHost));
                    for (uint32_t q = 0; q < dl; q++) if (dtxt[q] == '\n' || dtxt[q] == '\r') dtxt[q] = ' ';
                    dtxt[dl] = '\0';
                }
            }
            fprintf(stderr, "[TRACE-PP-P1-FB] h_num_fb=%u/%u first(fid=%u reason=%u dir=%u iffb_st=%u txt=\"%s\")\n",
                    h_num_fb, num_tus, fd[0], fd[1], fd[2], fd[3], dtxt);
        }
        cudaFree(d_fb_diag);
    }
    if (h_num_fb > 0) {
        k_pp_clone_template<<<h_num_fb, 256>>>(
            (const PpTuState*)C.tmpl_state.ptr, d_pch_st, d_pch_st ? d_tu_pch_id : nullptr,
            d_states, h_num_fb, once_words, d_fb_tus);
        uint32_t fb_workers = (h_num_fb < max_skeleton_workers) ? h_num_fb : max_skeleton_workers;
        k_pp_skeleton<<<fb_workers, 32>>>(
            vfs, sh, d_tus, h_num_fb, d_cnts + 17, d_states, d_skel_scr, skel_scratch_sz,
            (const VfsDirEntry*)C.dirs.ptr, C.total_dirs, (const uint32_t*)C.fdir_s.ptr,
            (const uint32_t*)C.fdir_e.ptr, (const uint32_t*)C.fbase_nl.ptr,
            (const uint8_t*)C.file_pure_guard.ptr,
            d_raw_chunks, d_tu_ccnt, max_chunks_per_tu, d_pch_st ? d_tu_pch_id : nullptr,
            d_p1_prof, p1h, once_words, iffb, d_fb_tus);
    }
    if (save_as_pchs && num_tus > 0) {
        // Persist post-skeleton PCH macro & pragma_once states in VRAM for all subsequent waves!
        uint16_t*   dp_hash   = C.pch_hash.ensure<uint16_t>((size_t)num_tus * hash_cap_per_tu);
        PpMacroVer* dp_macros = C.pch_macros.ensure<PpMacroVer>((size_t)num_tus * max_macros_per_tu);
        uint32_t*   dp_bloom  = C.pch_bloom.ensure<uint32_t>((size_t)num_tus * PP_BLOOM_WORDS);
        uint32_t*   dp_once   = C.pch_once.ensure<uint32_t>((size_t)num_tus * once_words);
        PpTuState*  dp_states = C.pch_states.ensure<PpTuState>(num_tus);
        std::vector<PpTuState> hp_st(num_tus);
        for (uint32_t k = 0; k < num_tus; k++) {
            memset(&hp_st[k], 0, sizeof(PpTuState));
            hp_st[k].hash_head   = dp_hash   + (size_t)k * hash_cap_per_tu;
            hp_st[k].hash_cap    = hash_cap_per_tu;
            hp_st[k].macros      = dp_macros + (size_t)k * max_macros_per_tu;
            hp_st[k].max_macros  = max_macros_per_tu;
            hp_st[k].bloom       = dp_bloom  + (size_t)k * PP_BLOOM_WORDS;
            hp_st[k].pragma_once = dp_once   + (size_t)k * once_words;
        }
        CUDA_CHECK(cudaMemcpy(dp_states, hp_st.data(), sizeof(PpTuState) * num_tus, cudaMemcpyHostToDevice));
        k_pp_save_pch_states<<<num_tus, 256>>>(d_states, dp_states, num_tus, once_words);
        C.num_pch_states = num_tus;
    }
    if (tr) cudaEventRecord(et1);

    size_t tb = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb, d_tu_ccnt, d_tu_coff, num_tus + 1));
    void* d_tmp = C.cub_tmp.ensure<uint8_t>(tb + 16);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tb, d_tu_ccnt, d_tu_coff, num_tus + 1));

    uint32_t raw_total = 0;
    CUDA_CHECK(cudaMemcpy(&raw_total, d_tu_coff + num_tus, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    PpChunk*  d_raw_flat  = C.raw_flat_chunks.ensure<PpChunk>(raw_total + 1);
    uint32_t* d_split_cnt = C.split_cnt.ensure<uint32_t>(raw_total + 1);
    uint32_t* d_split_off = C.split_off.ensure<uint32_t>(raw_total + 1);
    uint32_t* d_tu_ccnt_f = C.tu_ccnt_final.ensure<uint32_t>(num_tus + 1);
    uint32_t* d_tu_coff_f = C.tu_coff_final.ensure<uint32_t>(num_tus + 1);
    CUDA_CHECK(cudaMemset(d_split_cnt + raw_total, 0, sizeof(uint32_t)));

    k_pp_compact_chunks<<<num_tus, 128>>>(d_raw_chunks, d_tu_ccnt, d_tu_coff, num_tus, max_chunks_per_tu, d_raw_flat);

    // Zero-scan O(1) Pass 1.5: expand raw gaps via Pass 0's pre-split VfsSubChunk table! (<0.6ms on Linux 695!)
    if (raw_total > 0) {
        uint32_t rgrid = (raw_total + 255u) / 256u;
        k_pp_presplit_count<<<rgrid, 256u>>>(
            d_raw_flat, raw_total, (const uint32_t*)C.gap_sub_cnt.ptr, C.num_vfs_gaps, d_split_cnt);
        size_t tbs = 0;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tbs, d_split_cnt, d_split_off, raw_total + 1));
        d_tmp = C.cub_tmp.ensure<uint8_t>(tbs + 16);
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tbs, d_split_cnt, d_split_off, raw_total + 1));

        uint32_t total_chunks_tmp = 0;
        CUDA_CHECK(cudaMemcpy(&total_chunks_tmp, d_split_off + raw_total, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        PpChunk* d_fc_tmp = C.flat_chunks.ensure<PpChunk>(total_chunks_tmp + 1);
        k_pp_presplit_emit<<<rgrid, 256u>>>(
            d_raw_flat, raw_total, (const uint32_t*)C.gap_sub_off.ptr, (const uint32_t*)C.gap_sub_cnt.ptr,
            (const VfsSubChunk*)C.vfs_subchunks.ptr, C.num_vfs_gaps, d_split_off, d_fc_tmp);
        k_pp_remap_tu_chunks<<<(num_tus + 64u) / 64u, 64u>>>(d_tu_coff, d_split_off, num_tus, d_tu_coff_f, d_tu_ccnt_f);
    } else {
        CUDA_CHECK(cudaMemset(d_tu_coff_f, 0, sizeof(uint32_t) * (num_tus + 1)));
        CUDA_CHECK(cudaMemset(d_tu_ccnt_f, 0, sizeof(uint32_t) * (num_tus + 1)));
    }
    if (tr) cudaEventRecord(et3);

    std::vector<uint32_t> h_tu_coff(num_tus + 1);
    CUDA_CHECK(cudaMemcpy(h_tu_coff.data(), d_tu_coff_f, sizeof(uint32_t) * (num_tus + 1), cudaMemcpyDeviceToHost));
    uint32_t total_chunks = h_tu_coff[num_tus];

    PpChunk*  d_flat_chunks = C.flat_chunks.ensure<PpChunk>(total_chunks + 1);
    uint32_t* d_cout_len    = C.cout_len.ensure<uint32_t>(total_chunks + 1);
    uint32_t* d_cout_off    = C.cout_off.ensure<uint32_t>(total_chunks + 1);
    uint64_t* d_stage_off   = C.stage_off.ensure<uint64_t>(total_chunks + 1);
    CUDA_CHECK(cudaMemset(d_cout_len, 0, sizeof(uint32_t) * (total_chunks + 1)));
    d_tu_coff = d_tu_coff_f;
    d_tu_ccnt = d_tu_ccnt_f;

    // Build TU-grouped tiles (128 chunks/tile -> each block loads 16KB SMEM Bloom filter ONCE per tile!)
    std::vector<PpTile> h_tiles;
    h_tiles.reserve(total_chunks / 64 + num_tus);
    const uint32_t TILE_CHUNKS = 128;
    for (uint32_t t = 0; t < num_tus; t++) {
        uint32_t cs = h_tu_coff[t], ce = h_tu_coff[t + 1];
        for (uint32_t p = cs; p < ce; p += TILE_CHUNKS) {
            h_tiles.push_back({t, p, (p + TILE_CHUNKS < ce) ? (p + TILE_CHUNKS) : ce});
        }
    }
    uint32_t num_tiles = (uint32_t)h_tiles.size();
    PpTile* d_tiles = C.tiles.ensure<PpTile>(num_tiles ? num_tiles : 1);
    if (num_tiles > 0) CUDA_CHECK(cudaMemcpy(d_tiles, h_tiles.data(), sizeof(PpTile) * num_tiles, cudaMemcpyHostToDevice));

    // Pass 2: 2-Phase Expansion!
    //   2a: 20,480-thread fast-path & 2-way d_dir_cache resolver (16KB SMEM Bloom, 0 recursion!)
    //   2b: Zero-divergence <<<min(misses, 640), 1>>> persistent expander (16 warps/SM, 64KB scratch/warp!)
    uint32_t max_wb  = sm_cnt * 12u;
    uint32_t wblocks = (num_tiles < max_wb) ? num_tiles : max_wb;
    if (wblocks < 1) wblocks = 1;
    uint32_t* d_miss_cids = C.miss_cids.ensure<uint32_t>(total_chunks + 1);
    uint64_t* d_stage_bump = (uint64_t*)(d_cnts + 8);
    // d_cnts[6]=next_tile, d_cnts[7]=num_misses, d_cnts[8..9]=stage_bump, d_cnts[10]=next_miss
    CUDA_CHECK(cudaMemset(d_cnts + 6, 0, 10 * sizeof(uint32_t)));

    uint32_t* d_hcb = (uint32_t*)C.hcache_bumps.ptr;
    PpHdrCacheDev hc{
        (uint32_t*)C.hcache_state.ptr,
        (HdrCacheMeta*)C.hcache_meta.ptr,
        (HdrCacheDep*)C.hcache_deps.ptr,
        d_hcb + 1,
        C.hcache_deps_cap,
        (char*)C.hcache_buf.ptr,
        d_hcb + 0,
        C.hcache_buf_cap,
        (const uint32_t*)C.global_bloom.ptr,
        C.hcache_buckets - 1u
    };
    if (tr) CUDA_CHECK(cudaMemset(d_hcb + 2, 0, sizeof(uint32_t) * 14));

    uint32_t num_misses = 0;
    uint32_t tr_nh = 0, tr_nu = 0, tr_nd = 0, tr_nr = 0;
    cudaEvent_t et_fr = nullptr, et_exp1 = nullptr;
    if (tr) { cudaEventCreate(&et_fr); cudaEventCreate(&et_exp1); }
    char* d_stage_buf = (char*)C.stage_buf.ptr;
    if (num_tiles > 0) {
        k_pp_fast_resolve<<<wblocks, 128>>>(
            sh, hc, d_states, d_flat_chunks, d_tiles, num_tiles, d_cnts + 6,
            d_cout_len, d_stage_off, d_miss_cids, d_cnts + 7, tr ? (d_hcb + 2) : nullptr);
        if (tr) cudaEventRecord(et_fr);
        CUDA_CHECK(cudaMemcpy(&num_misses, d_cnts + 7, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (num_misses > 0) {
            uint64_t stage_cap = (uint64_t)num_misses * 8192ULL + (64ULL * 1024 * 1024);
            if (stage_cap < 128ULL * 1024 * 1024) stage_cap = 128ULL * 1024 * 1024;
            if (stage_cap > 512ULL * 1024 * 1024) stage_cap = 512ULL * 1024 * 1024;
            d_stage_buf = C.stage_buf.ensure<char>(stage_cap);
            const uint32_t exp_scratch_sz  = 524288u;
            const uint32_t worker_out_cap  = 393216u;

            auto launch_expand_tu_sorted = [&](const uint32_t* d_h, uint32_t n_h,
                                               const uint32_t* d_u, uint32_t n_u,
                                               const uint32_t* d_e, uint32_t n_e,
                                               uint32_t* d_next_m) {
                uint32_t tot_m = n_h + n_u + n_e;
                if (tot_m == 0u) return;
                const uint32_t* d_feed = d_u;
                if (num_tus > 1u && tot_m > 256u) {
                    // 100% GPU-resident 2-pass TU sort (ZERO host sync!):
                    // [0..n_h) = TU-sorted super-heavy stragglers (launch at t=0.00ms!)
                    // [n_h..tot_m) = TU-sorted bulk chunks (~10 active TUs in 6MB L2 at any instant!)
                    uint32_t* d_hcnt = C.tu_hcnt.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_ucnt = C.tu_mcnt.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_hoff = C.tu_hoff.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_uoff = C.tu_moff.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_hpos = C.tu_hpos.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_upos = C.tu_upos.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_scid = C.sorted_cids.ensure<uint32_t>(tot_m + 1);
                    CUDA_CHECK(cudaMemset(d_hcnt, 0, sizeof(uint32_t) * (num_tus + 1)));
                    CUDA_CHECK(cudaMemset(d_ucnt, 0, sizeof(uint32_t) * (num_tus + 1)));
                    CUDA_CHECK(cudaMemset(d_hpos, 0, sizeof(uint32_t) * (num_tus + 1)));
                    CUDA_CHECK(cudaMemset(d_upos, 0, sizeof(uint32_t) * (num_tus + 1)));

                    uint32_t mgrid = (tot_m + 127u) / 128u;
                    k_pp_count_tu_misses<<<mgrid, 128u>>>(d_flat_chunks, d_h, n_h, d_u, n_u, d_e, n_e, d_hcnt, d_ucnt);
                    size_t tbm = 0;
                    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tbm, d_ucnt, d_uoff, num_tus + 1));
                    void* d_tmpm = C.cub_tmp.ensure<uint8_t>(tbm + 16);
                    if (n_h > 0u) CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmpm, tbm, d_hcnt, d_hoff, num_tus + 1));
                    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmpm, tbm, d_ucnt, d_uoff, num_tus + 1));
                    k_pp_scatter_tu_misses<<<mgrid, 128u>>>(d_flat_chunks, d_h, n_h, d_u, n_u, d_e, n_e, d_hoff, d_uoff, d_hpos, d_upos, d_scid);
                    d_feed = d_scid;
                } else if (n_h > 0u || n_e > 0u) {
                    // Small single-TU merge into sorted_cids without CUB
                    uint32_t* d_scid = C.sorted_cids.ensure<uint32_t>(tot_m + 1);
                    if (n_h > 0u) CUDA_CHECK(cudaMemcpy(d_scid, d_h, sizeof(uint32_t) * n_h, cudaMemcpyDeviceToDevice));
                    if (n_u > 0u) CUDA_CHECK(cudaMemcpy(d_scid + n_h, d_u, sizeof(uint32_t) * n_u, cudaMemcpyDeviceToDevice));
                    if (n_e > 0u) CUDA_CHECK(cudaMemcpy(d_scid + n_h + n_u, d_e, sizeof(uint32_t) * n_e, cudaMemcpyDeviceToDevice));
                    d_feed = d_scid;
                }

                uint32_t ew = (tot_m < max_exp_w) ? tot_m : max_exp_w;
                char* d_exp_scr   = C.exp_scr.ensure<char>((size_t)ew * exp_scratch_sz);
                char* d_wout      = C.worker_out.ensure<char>((size_t)ew * worker_out_cap);
                PpCallCache* d_cc = C.exp_ccache.ensure<PpCallCache>(ew);
                char* d_cct       = C.exp_cc_text.ensure<char>((size_t)ew * PP_CCACHE_TEXT_CAP);
                CUDA_CHECK(cudaMemset(d_cc, 0, sizeof(PpCallCache) * ew));
                k_pp_expand_misses<<<ew, 1>>>(
                    vfs, sh, hc, d_states, d_flat_chunks, d_feed, tot_m, d_next_m,
                    d_exp_scr, exp_scratch_sz, d_wout, worker_out_cap, d_stage_buf, d_stage_bump, stage_cap,
                    d_cout_len, d_stage_off, tr ? (d_hcb + 2) : nullptr, d_cc, d_cct);
            };

            if (num_misses > 256u) {
                uint32_t* d_dht   = C.dedup_ht.ensure<uint32_t>(65536u);
                uint32_t* d_heavy = C.heavy_cids.ensure<uint32_t>(num_misses);
                uint32_t* d_uniq  = C.uniq_cids.ensure<uint32_t>(num_misses);
                uint32_t* d_dup   = C.dup_cids.ensure<uint32_t>(num_misses);
                uint32_t* d_rem   = C.rem_cids.ensure<uint32_t>(num_misses);
                CUDA_CHECK(cudaMemset(d_dht, 0, 65536u * sizeof(uint32_t)));
                CUDA_CHECK(cudaMemset(d_cnts + 11, 0, 6 * sizeof(uint32_t))); // [11]=uniq,[12]=dup,[13]=rem,[14]=next2,[15]=heavy

                k_pp_dedup_misses<<<(num_misses + 127u) / 128u, 128u>>>(
                    vfs.d_data, (const uint32_t*)C.sheavy_bloom.ptr,
                    d_flat_chunks, d_miss_cids, num_misses, d_dht,
                    d_heavy, d_cnts + 15, d_uniq, d_cnts + 11, d_dup, d_cnts + 12);
                uint32_t h_ud[5] = {};
                CUDA_CHECK(cudaMemcpy(h_ud, d_cnts + 11, sizeof(uint32_t) * 5, cudaMemcpyDeviceToHost));
                uint32_t n_uniq = h_ud[0], n_dup = h_ud[1], n_heavy = h_ud[4];
                tr_nh = n_heavy; tr_nu = n_uniq; tr_nd = n_dup;

                bool two_stage_dup = (n_dup >= 2048u);
                uint32_t n_extra1 = two_stage_dup ? 0u : n_dup;
                launch_expand_tu_sorted(d_heavy, n_heavy, d_uniq, n_uniq, n_extra1 ? d_dup : nullptr, n_extra1, d_cnts + 10);
                if (tr) cudaEventRecord(et_exp1);
                if (two_stage_dup) {
                    k_pp_recheck_dups<<<(n_dup + 127u) / 128u, 128u>>>(
                        sh, hc, d_states, d_flat_chunks, d_dup, n_dup,
                        d_cout_len, d_stage_off, d_rem, d_cnts + 13, tr ? (d_hcb + 2) : nullptr);
                    uint32_t n_rem = 0;
                    CUDA_CHECK(cudaMemcpy(&n_rem, d_cnts + 13, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    tr_nr = n_rem;
                    if (n_rem > 0) {
                        launch_expand_tu_sorted(nullptr, 0u, d_rem, n_rem, nullptr, 0u, d_cnts + 14);
                    }
                }
            } else {
                launch_expand_tu_sorted(nullptr, 0u, d_miss_cids, num_misses, nullptr, 0u, d_cnts + 10);
                if (tr) cudaEventRecord(et_exp1);
            }
        } else {
            if (tr) cudaEventRecord(et_exp1);
        }
    } else {
        if (tr) { cudaEventRecord(et_fr); cudaEventRecord(et_exp1); }
    }
    if (tr) cudaEventRecord(et2);

    size_t tb2 = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, tb2, d_cout_len, d_cout_off, total_chunks + 1));
    d_tmp = C.cub_tmp.ensure<uint8_t>(tb2 + 16);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_tmp, tb2, d_cout_len, d_cout_off, total_chunks + 1));

    uint32_t total_pp_bytes = 0;
    CUDA_CHECK(cudaMemcpy(&total_pp_bytes, d_cout_off + total_chunks, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    if (total_pp_bytes + 64u > ts.src_cap) {
        if (ts.d_src) cudaFree(ts.d_src);
        ts.src_cap = total_pp_bytes + (total_pp_bytes >> 3) + 65536u;
        CUDA_CHECK(cudaMalloc(&ts.d_src, ts.src_cap));
    }
    ts.src_size = total_pp_bytes;

    // Coalesced warp-per-chunk gather into contiguous ts.d_src!
    if (total_chunks > 0) {
        k_pp_gather_chunks<<<sm_cnt * 4u, 128>>>(
            vfs.d_data, sh.tmpl_pp_buf, hc.buf, d_stage_buf,
            d_flat_chunks, d_cout_len, d_cout_off, d_stage_off, total_chunks, ts.d_src);
    }
    k_pp_fill_tu_offsets<<<(num_tus + 63) / 64, 64>>>(d_tu_coff, d_tu_ccnt, d_cout_off, num_tus, d_tus);

    CUDA_CHECK(cudaEventRecord(C.e1));
    CUDA_CHECK(cudaEventSynchronize(C.e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, C.e0, C.e1));
    if (tr) {
        float m0 = 0, m1 = 0, m15 = 0, m2 = 0, m3 = 0, m2_fr = 0, m2_e1 = 0, m2_e2 = 0;
        cudaEventElapsedTime(&m0, C.e0, et0);
        cudaEventElapsedTime(&m1, et0, et1);
        cudaEventElapsedTime(&m15, et1, et3);
        cudaEventElapsedTime(&m2, et3, et2);
        cudaEventElapsedTime(&m2_fr, et3, et_fr);
        cudaEventElapsedTime(&m2_e1, et_fr, et_exp1);
        cudaEventElapsedTime(&m2_e2, et_exp1, et2);
        cudaEventElapsedTime(&m3, et2, C.e1);
        cudaEventDestroy(et_fr); cudaEventDestroy(et_exp1);
        uint32_t hcs[16] = {};
        CUDA_CHECK(cudaMemcpy(hcs, d_hcb, sizeof(uint32_t) * 16, cudaMemcpyDeviceToHost));
        char slow_path[256] = "?";
        if (hcs[11] < vfs.num_files) {
            VfsFileEntry fe{};
            CUDA_CHECK(cudaMemcpy(&fe, vfs.d_files + hcs[11], sizeof(fe), cudaMemcpyDeviceToHost));
            uint32_t pl = fe.path_len < 255 ? fe.path_len : 255;
            CUDA_CHECK(cudaMemcpy(slow_path, vfs.d_paths + fe.path_off, pl, cudaMemcpyDeviceToHost));
            slow_path[pl] = '\0';
        }
        fprintf(stderr, "[TRACE-PP-SPLIT] Pass0=%.2fms | Pass1=%.2fms | Pass1.5=%.2fms | Pass2=%.2fms[fr=%.2f e1=%.2f e2=%.2f H=%u U=%u D=%u R=%u] | Gather=%.2fms (chunks=%u pp=%uB hit=%u fill=%u raw=%u vfail=%u dovf=%u st3=%u nhdr=%u busy=%u slow=%uKclk@fid=%u:%u(%u->%uB)[%s] buf=%.1fMB deps=%u)\n",
                m0, m1, m15, m2, m2_fr, m2_e1, m2_e2, tr_nh, tr_nu, tr_nd, tr_nr, m3, total_chunks, total_pp_bytes,
                hcs[2], hcs[3], hcs[8], hcs[4], hcs[5], hcs[6], hcs[7], hcs[9],
                hcs[10], hcs[11], hcs[14], hcs[12], hcs[13], slow_path,
                hcs[0] / 1048576.0, hcs[1]);
        if (d_p1_prof) {
            uint32_t p1[16] = {};
            CUDA_CHECK(cudaMemcpy(p1, d_p1_prof, sizeof(p1), cudaMemcpyDeviceToHost));
            char p1_path[256] = "?";
            if (p1[1] < vfs.num_files) {
                VfsFileEntry fe{};
                CUDA_CHECK(cudaMemcpy(&fe, vfs.d_files + p1[1], sizeof(fe), cudaMemcpyDeviceToHost));
                uint32_t pl = fe.path_len < 255 ? fe.path_len : 255;
                CUDA_CHECK(cudaMemcpy(p1_path, vfs.d_paths + fe.path_off, pl, cudaMemcpyDeviceToHost));
                p1_path[pl] = '\0';
            }
            char fb_txt[96] = "";
            if (p1[12] > 0 && p1[13] < vfs.data_size && p1[14] > 0) {
                uint32_t fl = p1[14] < 95 ? p1[14] : 95;
                if (p1[13] + fl > vfs.data_size) fl = vfs.data_size - p1[13];
                CUDA_CHECK(cudaMemcpy(fb_txt, vfs.d_data + p1[13], fl, cudaMemcpyDeviceToHost));
                for (uint32_t k = 0; k < fl; k++) if (fb_txt[k] == '\n' || fb_txt[k] == '\r') fb_txt[k] = ' ';
                fb_txt[fl] = '\0';
            }
            uint32_t p1b[4] = {};
            if (C.p1_hdr_bumps.ptr) CUDA_CHECK(cudaMemcpy(p1b, C.p1_hdr_bumps.ptr, sizeof(p1b), cudaMemcpyDeviceToHost));
            fprintf(stderr, "[TRACE-PP-P1] slow_tu=%uKclk@fid=%u[%s] (gap=%uKclk def=%uKclk inc=%uKclk if=%uKclk[dir=%u fb=%u fbKclk=%u maxFb=%uKclk:\"%s\"] dirs=%u gapB=%u chunks=%u p1hdr[hit=%u fill=%u acts=%u])\n",
                    p1[0], p1[1], p1_path, p1[2], p1[3], p1[4], p1[5], p1[9], p1[10], p1[11], p1[12], fb_txt, p1[6], p1[7], p1[8], p1b[2], p1b[3], p1b[0]);
            cudaFree(d_p1_prof);
        }
        fflush(stderr);
        cudaEventDestroy(et0); cudaEventDestroy(et1); cudaEventDestroy(et2); cudaEventDestroy(et3);
    }
    out_ms = ms;
}

// Fast Tier-2 PCH macro-state refresh (when .c files changed while PCH headers are unchanged):
// Runs ONLY Pass 0 + Pass 1 on the K synthetic PCH files to populate C.pch_states with the new VFS's
// vmd_defs & file_ids, skipping Pass 1.5, Pass 2, Gather, Lex, Idx, and ALL of PCH Decl!
inline void run_gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    double& out_ms)
{
    out_ms = 0.0;
    if (num_pchs == 0) return;
    GpuPpCache& C = g_pp_cache;
    C.init_events();

    bool linux_hdrs = (vfs.num_force_inc > 0);
    bool heavy_hdrs = (vfs.num_files > 400 || linux_hdrs);
    CUDA_CHECK(cudaEventRecord(C.e0));

    pp_ensure_vfs_pass0(vfs, heavy_hdrs, linux_hdrs);

    const uint32_t hash_cap_per_tu   = C.tmpl_hash_cap;
    const uint32_t max_macros_per_tu = linux_hdrs ? 49152u : 16384u;
    const uint32_t once_words        = C.tmpl_once_words;
    const uint32_t max_chunks_per_tu = 65536u;
    const uint32_t skel_scratch_sz   = 65536u;

    uint16_t*   d_all_hash   = C.all_hash.ensure<uint16_t>((size_t)num_pchs * hash_cap_per_tu);
    PpMacroVer* d_all_macros = C.all_macros.ensure<PpMacroVer>((size_t)num_pchs * max_macros_per_tu);
    uint32_t*   d_all_bloom  = C.all_bloom.ensure<uint32_t>((size_t)num_pchs * PP_BLOOM_WORDS);
    uint32_t*   d_all_once   = C.all_once.ensure<uint32_t>((size_t)num_pchs * once_words);
    PpTuState*  d_states     = C.states.ensure<PpTuState>(num_pchs);
    char*       d_skel_scr   = C.skel_scr.ensure<char>((size_t)num_pchs * skel_scratch_sz);
    PpChunk*    d_raw_chunks = C.raw_chunks.ensure<PpChunk>((size_t)num_pchs * max_chunks_per_tu);
    uint32_t*   d_tu_ccnt    = C.tu_ccnt.ensure<uint32_t>(num_pchs + 1);
    uint32_t*   d_cnts       = C.counters.ensure<uint32_t>(20);

    CUDA_CHECK(cudaMemset(d_tu_ccnt, 0, (num_pchs + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_cnts + 5, 0, 15 * sizeof(uint32_t)));

    std::vector<PpTuState> h_states(num_pchs);
    for (uint32_t t = 0; t < num_pchs; t++) {
        PpTuState& s = h_states[t];
        memset(&s, 0, sizeof(s));
        s.hash_head   = d_all_hash   + (size_t)t * hash_cap_per_tu;
        s.hash_cap    = hash_cap_per_tu;
        s.macros      = d_all_macros + (size_t)t * max_macros_per_tu;
        s.max_macros  = max_macros_per_tu;
        s.bloom       = d_all_bloom  + (size_t)t * PP_BLOOM_WORDS;
        s.pragma_once = d_all_once   + (size_t)t * once_words;
    }
    CUDA_CHECK(cudaMemcpy(d_states, h_states.data(), sizeof(PpTuState) * num_pchs, cudaMemcpyHostToDevice));

    k_pp_clone_template<<<num_pchs, 256>>>(
        (const PpTuState*)C.tmpl_state.ptr, nullptr, nullptr,
        d_states, num_pchs, once_words);

    PpVfsShared sh{
        (const VfsMacroDef*)C.vmd_defs.ptr,
        (const VfsMacroParam*)C.vmd_params.ptr,
        (const char*)C.vmd_text.ptr,
        (const char*)C.tmpl_pp_buf.ptr,
        C.tmpl_pp_len,
        (const IfBcInst*)C.if_bc.ptr,
        (const VfsNrSeg*)C.vmd_nr_segs.ptr
    };

    PpP1HdrCache p1h{
        (uint32_t*)C.p1_hdr_state.ptr,
        (PpP1HdrMeta*)C.p1_hdr_meta.ptr,
        (PpP1Act*)C.p1_hdr_acts.ptr,
        (HdrCacheDep*)C.p1_hdr_deps.ptr,
        (uint32_t*)C.p1_hdr_bumps.ptr,
        C.p1_hdr_acts_cap,
        C.p1_hdr_deps_cap
    };

    PpIfFbCache iffb{
        (uint32_t*)C.if_fb_state.ptr,
        (PpIfFbMeta*)C.if_fb_meta.ptr,
        (HdrCacheDep*)C.if_fb_deps.ptr,
        (uint32_t*)C.if_fb_bump.ptr,
        C.if_fb_deps_cap,
        (const uint32_t*)C.global_bloom.ptr
    };
    k_pp_skeleton<<<num_pchs, 32>>>(
        vfs, sh, d_pch_tus, num_pchs, d_cnts + 5, d_states, d_skel_scr, skel_scratch_sz,
        (const VfsDirEntry*)C.dirs.ptr, C.total_dirs, (const uint32_t*)C.fdir_s.ptr,
        (const uint32_t*)C.fdir_e.ptr, (const uint32_t*)C.fbase_nl.ptr,
        (const uint8_t*)C.file_pure_guard.ptr,
        d_raw_chunks, d_tu_ccnt, max_chunks_per_tu, nullptr, nullptr, p1h, once_words, iffb);

    uint16_t*   dp_hash   = C.pch_hash.ensure<uint16_t>((size_t)num_pchs * hash_cap_per_tu);
    PpMacroVer* dp_macros = C.pch_macros.ensure<PpMacroVer>((size_t)num_pchs * max_macros_per_tu);
    uint32_t*   dp_bloom  = C.pch_bloom.ensure<uint32_t>((size_t)num_pchs * PP_BLOOM_WORDS);
    uint32_t*   dp_once   = C.pch_once.ensure<uint32_t>((size_t)num_pchs * once_words);
    PpTuState*  dp_states = C.pch_states.ensure<PpTuState>(num_pchs);
    std::vector<PpTuState> hp_st(num_pchs);
    for (uint32_t k = 0; k < num_pchs; k++) {
        memset(&hp_st[k], 0, sizeof(PpTuState));
        hp_st[k].hash_head   = dp_hash   + (size_t)k * hash_cap_per_tu;
        hp_st[k].hash_cap    = hash_cap_per_tu;
        hp_st[k].macros      = dp_macros + (size_t)k * max_macros_per_tu;
        hp_st[k].max_macros  = max_macros_per_tu;
        hp_st[k].bloom       = dp_bloom  + (size_t)k * PP_BLOOM_WORDS;
        hp_st[k].pragma_once = dp_once   + (size_t)k * once_words;
    }
    CUDA_CHECK(cudaMemcpy(dp_states, hp_st.data(), sizeof(PpTuState) * num_pchs, cudaMemcpyHostToDevice));
    k_pp_save_pch_states<<<num_pchs, 256>>>(d_states, dp_states, num_pchs, once_words);
    C.num_pch_states = num_pchs;

    CUDA_CHECK(cudaEventRecord(C.e1));
    CUDA_CHECK(cudaEventSynchronize(C.e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, C.e0, C.e1));
    out_ms = ms;
}
