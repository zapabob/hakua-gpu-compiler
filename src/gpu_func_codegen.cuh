#pragma once
#include "common.cuh"
#include "gpu_x86_enc.cuh"
#include "gpu_types.cuh"
#include "gpu_decl_pass.cuh"

// ============================================================
// Arch C: Massively Parallel Function-Per-Thread C99 Compiler
// (Direct Single-Pass C99 Parser -> x86-64 SysV AMD64 Machine Code)
// ============================================================
// All per-function mutable tables live in a VRAM FuncScratch workspace
// (zero large stack arrays -> tiny CUDA stack, handles giant functions like sqlite3VdbeExec!).

static constexpr uint32_t FC_MAX_LOCALS   = 2048;
static constexpr uint32_t FC_MAX_SCOPES   = 64;
static constexpr uint32_t FC_MAX_BREAKS   = 1024;
static constexpr uint32_t FC_MAX_CONTS    = 512;
static constexpr uint32_t FC_MAX_CASES    = 1024;
static constexpr uint32_t FC_MAX_SWITCHES = 32;
static constexpr uint32_t FC_MAX_LOOPS    = 64;
static constexpr uint32_t FC_MAX_LABELS   = 512;
static constexpr uint32_t FC_MAX_GOTOS    = 1024;
static constexpr uint32_t FC_MAX_RETS     = 512;

struct SwitchCaseRec {
    int64_t  val;
    uint32_t target_pos;  // code offset of case body
    uint8_t  is_default;
};

struct SwitchFrame {
    uint32_t dispatch_jmp; // jmp from switch(expr) to dispatch table at end
    uint32_t case_start;
    uint32_t case_count;
    int32_t  default_pos;  // -1 if none
    uint32_t break_start;
    uint32_t expr_tid;
    int32_t  expr_slot;    // rbp offset holding switch value
};

struct LoopFrame {
    uint32_t break_start;
    uint32_t cont_start;
    bool     is_switch;    // if true, break targets switch, continue searches outer loop!
    uint32_t local_base;   // num_locals at loop/switch body entry (for __attribute__((cleanup)))
};

struct LabelRec {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t code_pos;
    uint32_t inline_id;
};

struct GotoPatch {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t jmp_disp_at;
    uint32_t inline_id;
};

struct FuncProf {
    uint64_t clk_const;
    uint64_t clk_inval;
    uint64_t clk_inline;
    uint64_t clk_asm;
    uint64_t clk_assign_rw;
    uint64_t clk_decl;
    uint64_t clk_sym;
    uint64_t clk_type_probe;
    uint32_t cnt_const;
    uint32_t cnt_inval;
    uint32_t toks_inval;
    uint32_t cnt_inl1;
    uint32_t cnt_inl4;
    uint32_t toks_inl;
    uint32_t cnt_asm;
    uint32_t cnt_assign_rw;
    uint32_t cnt_decl;
    uint32_t cnt_sym;
    uint32_t cnt_type_probe;
    uint32_t in_const_depth;
};

struct ConstMemoEntry {
    uint32_t s;
    uint32_t e;
    uint32_t epoch;
    uint8_t  status;       // 0=empty, 1=pure_true, 2=pure_false, 3=bool_true_nose, 4=bool_true_se, 5=bool_false
    uint8_t  is_bool_expr; // 1 if top-level || / && / ! -> guaranteed C99 type int (TID_I32)
    uint16_t pad;
    int64_t  val;
};

struct FieldCacheEntry {
    uint32_t agg_tid;
    uint32_t name_len;
    uint32_t extra_off;
    uint32_t pad;
    uint64_t name_hash;
    FieldRec field;
};

struct SymCacheEntry {
    uint64_t name_hash;
    uint32_t name_len;
    int32_t  sid;
    uint32_t epoch;
    uint32_t pad;
};

struct FuncScratch {
    // Hot per-function prefix (~6 KB contiguous -> L1D/L2 resident for 99% of functions!)
    int16_t           local_hash[256];
    uint32_t          scope_base[FC_MAX_SCOPES];
    uint32_t          ltypedef_base[FC_MAX_SCOPES];
    int32_t           scope_frame_base[FC_MAX_SCOPES];
    uint32_t          scope_label_base[FC_MAX_SCOPES];
    uint16_t          const_local_list[64];
    uint32_t          if_jmp_sp;
    uint32_t          memo_epoch;
    uint32_t          cache_epoch;
    FieldCacheEntry   field_cache[64];
    SymCacheEntry     sym_cache[64];
    LocalVar          locals[FC_MAX_LOCALS];
    // Cold / large-function-only arrays
    LocalTypedefEntry ltypedefs[128];
    uint32_t          break_patches[FC_MAX_BREAKS];
    uint32_t          cont_patches[FC_MAX_CONTS];
    SwitchCaseRec     cases[FC_MAX_CASES];
    SwitchFrame       switches[FC_MAX_SWITCHES];
    LoopFrame         loops[FC_MAX_LOOPS];
    LabelRec          labels[FC_MAX_LABELS];
    GotoPatch         gotos[FC_MAX_GOTOS];
    uint32_t          ret_patches[FC_MAX_RETS];
    uint32_t          if_end_jmps[512];
    ConstMemoEntry    const_memo[256];
    char              asm_tpl[4096];
    char              asm_inst[8192];
    DeclScratch       dscr;
    FuncProf          prof_buf;
};

// Expression result metadata
struct ExprVal {
    uint32_t type_id;
    bool     is_lval;
    uint8_t  bit_off;
    uint8_t  bit_width;
    uint8_t  addr_space; // 0=normal, 1=__seg_gs, 2=__seg_fs
};

#ifdef GPUCC_ARCH_D_ONLY
static constexpr uint32_t PAR_MAX_FUNCS           = 256;
static constexpr uint32_t PAR_MAX_CHUNKS_PER_FUNC = 32;
static constexpr uint32_t PAR_MIN_FUNC_TOKS       = 1000;
static constexpr uint32_t PAR_MIN_REGION_TOKS     = 650;
static constexpr uint32_t PAR_TARGET_CHUNK_TOKS   = 600;
static constexpr uint32_t DEF_STATIC_CAP          = 256;

struct DeferredLocalStaticInit {
    uint32_t tu_id;
    uint32_t doff;
    uint32_t decl_tid;
    uint32_t brace_pos;
    uint32_t rb_pos;
    uint32_t arr_len;
    uint8_t  in_pch;
    uint8_t  ssec;
    uint16_t pad;
};

enum ParSplitMode : uint8_t {
    PAR_NONE    = 0,
    PAR_SWITCH  = 1,
    PAR_IFCHAIN = 2,
    PAR_SEQ     = 3,
};

struct ParChunkResult {
    uint32_t par_fid;
    uint32_t chunk_idx;
    uint32_t tok_start;
    uint32_t tok_end;
    uint32_t ir_off;
    uint32_t ir_len;
    int32_t  frame_used;
    int32_t  default_pos;
    uint32_t num_cases;
    uint32_t num_breaks;
    uint32_t num_exits;
    uint32_t num_conts;
    uint32_t num_rets;
    uint32_t num_labels;
    uint32_t num_gotos;
    uint32_t abort_flag;
    int32_t  err_code;
    uint32_t ended_dead;

    SwitchCaseRec cases[256];
    uint32_t      break_patches[256];
    uint32_t      exit_patches[128];
    uint32_t      cont_patches[128];
    uint32_t      ret_patches[128];
    LabelRec      labels[128];
    GotoPatch     gotos[256];
};

struct ParFuncDesc {
    uint32_t jid;
    uint8_t  mode;
    uint8_t  has_outer_loop;
    uint8_t  has_const_local;
    uint8_t  pad0;
    uint32_t split_lbrace;
    uint32_t split_rbrace;
    uint32_t seq_start_tok;
    uint32_t seq_end_tok;
    uint32_t num_chunks;
    uint32_t chunk_base;
    uint32_t chunk_start[PAR_MAX_CHUNKS_PER_FUNC];
    uint32_t chunk_end[PAR_MAX_CHUNKS_PER_FUNC];

    // Filled by Skeleton Pass:
    uint32_t skel_ok;
    uint32_t skel_ir_off;
    uint32_t skel_ir_len;
    uint32_t hole_ir_pos;
    uint32_t suffix_skel_pos;
    uint32_t frame_imm_at;
    uint32_t sw_j_disp;
    int32_t  sw_expr_slot;
    uint32_t sw_expr_tid;
    int32_t  skel_frame_used;
    uint32_t skel_epi_pos;
    uint32_t skel_cont_pos;
    uint32_t skel_brk_pos;
    uint32_t skel_num_labels;
    uint32_t skel_num_gotos;
    uint32_t ret_tid;
    int32_t  sret_rbp_off;
    int32_t  rsa_rbp_off;
    uint32_t va_gp_start;
    uint32_t va_fp_start;
    int32_t  va_overflow_off;
    uint32_t snap_num_locals;
    uint32_t snap_num_ltypedefs;
    uint32_t snap_scope_depth;
    uint32_t snap_num_const_locals;
    int32_t  snap_branch_depth;

    LocalVar          snap_locals[FC_MAX_LOCALS];
    int16_t           snap_local_hash[256];
    LocalTypedefEntry snap_ltypedefs[128];
    uint32_t          snap_scope_base[FC_MAX_SCOPES];
    uint32_t          snap_ltypedef_base[FC_MAX_SCOPES];
    uint16_t          snap_const_local_list[64];
    LabelRec          skel_labels[FC_MAX_LABELS];
    GotoPatch         skel_gotos[FC_MAX_GOTOS];
};
#endif

template <typename AsmT = X64Asm, bool ENABLE_INLINE_ASM = false, bool KERNEL_MODEL = true>
struct FuncCompilerT {
    TokCursor    cur;
    const TokenStreamSoA* wave_ts;
    const TokenStreamSoA* pch_ts;
    TuEnv*       env;
    AsmT         a;
    FuncScratch* sc;
    int16_t*         local_hash_ptr;
    SymCacheEntry*   sym_cache_ptr;
    FieldCacheEntry* field_cache_ptr;
    uint32_t         sym_cache_mask;
    uint32_t         field_cache_mask;
    uint32_t         func_sym_id;
    uint32_t     func_type_id;
    uint32_t     ret_tid;
    int32_t      sret_rbp_off;   // non-zero if returning >16B struct via hidden RDI ptr
    int32_t      rsa_rbp_off;    // non-zero if variadic (176-byte Reg Save Area at [rbp + rsa_rbp_off])
    uint32_t     va_gp_start;
    uint32_t     va_fp_start;
    int32_t      va_overflow_off;

    int32_t      frame_used;     // positive bytes allocated below rbp
    int32_t      max_frame_used; // peak frame_used across scope/call slot reuse
    uint32_t     num_locals;
    uint32_t     num_ltypedefs;
    uint32_t     scope_depth;
    uint32_t     num_breaks;
    uint32_t     num_conts;
    uint32_t     num_cases;
    uint32_t     switch_depth;
    uint32_t     loop_depth;
    uint32_t     num_labels;
    uint32_t     num_gotos;
    uint32_t     num_rets;
    uint32_t     static_seq;
    uint32_t     asm_seq;
    uint32_t     inline_depth;
    uint32_t     inline_seq;     // monotonic unique ID per inlined helper call (disambiguates C labels in asm goto!)
    uint32_t     cur_inline_id;  // 0 = top-level function, >0 = active inlined helper instance
    uint32_t     fn_local_base;  // local base of current function / inlined helper (for return cleanups)
    int32_t      branch_depth;
    bool         stmt_terminated;
    bool         has_any_const_local; // O(1) guard for invalidate_mutated_locals!
    bool         has_any_cleanup;     // O(1) guard for has_cleanup_in!
    uint32_t     num_const_locals;    // tracked known_kind==1 locals in sc->const_local_list
    uint64_t     const_local_bloom;   // 64-bit bloom filter of known_kind==1 local name_hashes!
    uint32_t     tu_id;
    uint32_t     const_local_gen;     // bumped when a new known_kind==1 local is added
    uint32_t     last_inval_gen;      // const_local_gen at last scan
    uint32_t     last_inval_end;      // exclusive token end already scanned for last_inval_gen
    uint32_t     const_memo_epoch;    // bumped whenever cur.ts or any known_kind==1 local changes
    uint32_t     cache_epoch;         // epoch for field_cache & sym_cache (zero per-func clears!)
    int32_t      err_code;
    FuncProf*    prof;
#ifdef GPUCC_ARCH_D_ONLY
    ParFuncDesc*             par_desc;
    ParChunkResult*          par_chunk_res;
    DeferredLocalStaticInit* d_def_static;
    uint32_t*                d_def_static_cnt;
    uint32_t                 par_root_scope_depth;
    bool                     par_in_chunk;
    bool                     par_chunk_abort;
    bool                     par_ifchain_top;
    bool                     par_ifchain_has_more;
#endif

    __device__ __forceinline__ bool win64() const {
        return (env->compile_flags & CF_TARGET_WIN64) != 0;
    }
    __device__ __forceinline__ bool is_kernel_model() const {
        if constexpr (!KERNEL_MODEL) return false;
        return (env->compile_flags & CF_KERNEL_MODEL) != 0;
    }

    __device__ __forceinline__ uint32_t memo_idx(uint32_t s, uint32_t e) const {
        return ((s * 2654435761u) ^ (e * 40503u)) & 255u;
    }
    __device__ __forceinline__ void bump_const_memo() {
        const_memo_epoch++;
    }
    __device__ __forceinline__ void register_const_local(uint32_t idx) {
        has_any_const_local = true;
        const_local_gen++;
        const_memo_epoch++;
        const_local_bloom |= (1ULL << (sc->locals[idx].name_hash & 63u));
        if (num_const_locals < 64u) sc->const_local_list[num_const_locals++] = (uint16_t)idx;
        else num_const_locals = 65u; // overflow sentinel -> scan locals[]
    }

    __device__ __noinline__ void invalidate_mutated_locals(uint32_t s, uint32_t e) {
        if (!has_any_const_local || num_locals == 0 || s >= e) return;
        uint64_t pt0 = prof ? clock64() : 0ULL;
        // Fast O(k) invalidation in non-kernel C99 builds (C99 doesn't rely on cross-loop mutable local const folding!)
        if (!is_kernel_model()) {
            if (num_const_locals <= 64u) {
                for (uint32_t i = 0; i < num_const_locals; i++) {
                    uint32_t li = sc->const_local_list[i];
                    if (li < num_locals && sc->locals[li].known_kind == 1) sc->locals[li].known_kind = 0;
                }
            } else {
                for (uint32_t i = 0; i < num_locals; i++) {
                    if (sc->locals[i].known_kind == 1) sc->locals[i].known_kind = 0;
                }
            }
            num_const_locals = 0;
            has_any_const_local = false;
            const_local_bloom = 0ULL;
            const_memo_epoch++;
            if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
            return;
        }
        if constexpr (KERNEL_MODEL) {
        // Kernel mode: verify at least one known_kind==1 local is still live + build 64-bit hash bloom filter!
        bool any_k1 = false;
        uint64_t cl_bloom = 0ULL;
        if (num_const_locals <= 64u) {
            uint32_t w = 0;
            for (uint32_t i = 0; i < num_const_locals; i++) {
                uint32_t li = sc->const_local_list[i];
                if (li < num_locals && sc->locals[li].known_kind == 1) {
                    sc->const_local_list[w++] = (uint16_t)li;
                    cl_bloom |= (1ULL << (sc->locals[li].name_hash & 63u));
                    any_k1 = true;
                }
            }
            num_const_locals = w;
        } else {
            for (uint32_t i = 0; i < num_locals; i++) {
                if (sc->locals[i].known_kind == 1) {
                    cl_bloom |= (1ULL << (sc->locals[i].name_hash & 63u));
                    any_k1 = true;
                }
            }
        }
        if (!any_k1) {
            has_any_const_local = false;
            if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
            return;
        }
        // Amortized O(N) scan: skip tokens already scanned for this exact const_local_gen!
        uint32_t lim = (e - s > 4096u) ? (s + 4096u) : e;
        uint32_t scan_s = s;
        if (last_inval_gen == const_local_gen && last_inval_end > s) {
            if (last_inval_end >= lim) {
                if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
                return;
            }
            scan_s = last_inval_end;
        }
        last_inval_gen = const_local_gen;
        last_inval_end = lim;
        if (prof) prof->toks_inval += (lim - scan_s);
        bool any_cleared = false;
        for (uint32_t p = scan_s; p < lim; p++) {
            if (__ldg(cur.kinds + p) == TK_IDENT) {
                uint8_t pk = (p > s) ? __ldg(cur.kinds + p - 1) : 0;
                uint8_t nk = (p + 1 < lim) ? __ldg(cur.kinds + p + 1) : 0;
                bool mut = (pk == TK_AMP || pk == TK_INC || pk == TK_DEC) ||
                           (nk == TK_INC || nk == TK_DEC || (nk >= TK_ASSIGN && nk <= TK_OR_ASSIGN));
                if (mut) {
                    uint64_t vh = __ldg(cur.vals + p);
                    if (((cl_bloom >> (vh & 63u)) & 1ULL) == 0ULL) continue;
                    int32_t li = find_local(vh, cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p));
                    if (li >= 0 && sc->locals[li].known_kind == 1) {
                        sc->locals[li].known_kind = 0;
                        any_cleared = true;
                    }
                }
            }
        }
        if (any_cleared) const_memo_epoch++;
        if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
        }
    }

    __device__ inline int32_t alloc_stack(uint32_t size, uint32_t align) {
        if (align < 8) align = 8;
        if (size == 0) size = 8;
        frame_used = (int32_t)(((uint32_t)frame_used + size + align - 1u) & ~(align - 1u));
        if (frame_used > max_frame_used) max_frame_used = frame_used;
        return -frame_used;
    }

    __device__ inline uint32_t tag_cur_off(uint32_t off) const {
        if (pch_ts && cur.ts == pch_ts && !(off & 0xC0000000u)) return off | 0x40000000u;
        return off;
    }

    __device__ inline void add_local(uint64_t nh, uint32_t no, uint32_t nl, uint32_t tid, int32_t rbp_off, uint8_t kind, int64_t eval = 0, uint8_t known_kind = 0, int32_t known_sym_id = -1) {
        if (num_locals < FC_MAX_LOCALS) {
            uint32_t idx = num_locals++;
            uint32_t b = (uint32_t)(nh & 255u);
            LocalVar& lv = sc->locals[idx];
            lv.name_hash    = nh;
            lv.name_off     = tag_cur_off(no);
            lv.name_len     = nl;
            lv.type_id      = tid;
            lv.rbp_off      = rbp_off;
            lv.kind         = kind;
            lv.known_kind   = known_kind;
            if (known_kind == 1) register_const_local(idx);
            if (kind == 0 && known_kind == 4 && known_sym_id >= 0) has_any_cleanup = true;
            lv.prev_local   = local_hash_ptr[b];
            lv.known_sym_id = known_sym_id;
            lv.enum_val     = eval;
            local_hash_ptr[b] = (int16_t)idx;
        }
    }

    __device__ inline bool has_cleanup_in(uint32_t target) const {
        if (!has_any_cleanup) return false;
        for (int32_t i = (int32_t)num_locals - 1; i >= (int32_t)target; i--) {
            if (sc->locals[i].kind == 0 && sc->locals[i].known_kind == 4 && sc->locals[i].known_sym_id >= 0) return true;
        }
        return false;
    }

    __device__ __noinline__ void emit_cleanups_down_to(uint32_t target) {
        for (int32_t i = (int32_t)num_locals - 1; i >= (int32_t)target; i--) {
            const LocalVar& lv = sc->locals[i];
            if (lv.kind == 0 && lv.known_kind == 4 && lv.known_sym_id >= 0) {
                uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8;
                a.lea(RAX, RBP, lv.rbp_off, lsz);
                int32_t tmp = alloc_stack(8, 8);
                a.mov_mr64(RBP, tmp, RAX);
                a.mov_rr64(R11, RSP);
                a.sub_ri64(RSP, 16);
                a.and_ri64(RSP, -16);
                a.mov_mr64(RSP, 0, R11);
                a.mov_rm64(win64() ? RCX : RDI, RBP, tmp);
                if (win64()) a.sub_ri64(RSP, 32);
                a.call_sym((uint32_t)lv.known_sym_id);
                if (win64()) a.add_ri64(RSP, 32);
                a.mov_rm64(RSP, RSP, 0);
            }
        }
    }

    __device__ inline void push_scope() {
        if (scope_depth < FC_MAX_SCOPES) {
            sc->scope_base[scope_depth] = num_locals;
            sc->ltypedef_base[scope_depth] = num_ltypedefs;
            sc->scope_frame_base[scope_depth] = frame_used;
            sc->scope_label_base[scope_depth] = num_labels;
            scope_depth++;
        }
    }
    __device__ inline void pop_scope(bool run_cleanups = true, bool reclaim_frame = true) {
        if (scope_depth > 0) {
            scope_depth--;
            uint32_t target = sc->scope_base[scope_depth];
            if (run_cleanups && !stmt_terminated && has_cleanup_in(target)) {
                emit_cleanups_down_to(target);
            }
            bool popped_const = false;
            while (num_locals > target) {
                num_locals--;
                if (sc->locals[num_locals].known_kind == 1) popped_const = true;
                uint32_t b = (uint32_t)(sc->locals[num_locals].name_hash & 255u);
                local_hash_ptr[b] = sc->locals[num_locals].prev_local;
            }
            if (popped_const) const_memo_epoch++;
            num_ltypedefs = sc->ltypedef_base[scope_depth];
            if (reclaim_frame && scope_depth >= 1u &&
                num_labels == sc->scope_label_base[scope_depth] &&
                frame_used > sc->scope_frame_base[scope_depth]) {
                frame_used = sc->scope_frame_base[scope_depth];
            }
        }
    }
    __device__ inline LocalTypedefTable get_ltabs() const {
        return {sc->ltypedefs, num_ltypedefs, sc->locals, local_hash_ptr, env};
    }

    __device__ inline int32_t find_local(uint64_t h, const char* /*nm*/, uint32_t len) const {
        int32_t i = (int32_t)local_hash_ptr[(uint32_t)(h & 255u)];
        while (i >= 0) {
            const LocalVar& lv = sc->locals[i];
            if (lv.name_hash == h && lv.name_len == len) {
                return i;
            }
            i = (int32_t)lv.prev_local;
        }
        return -1;
    }

    __device__ __forceinline__ int32_t find_global_sym_cached(uint64_t h, const char* nm, uint32_t nl) const {
        SymCacheEntry& ce = sym_cache_ptr[(uint32_t)h & sym_cache_mask];
        if (ce.epoch == cache_epoch && ce.sid >= 0 && ce.name_hash == h && ce.name_len == nl) return ce.sid;
        int32_t sid = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, h, nm, nl);
        if (sid >= 0) { ce.name_hash = h; ce.name_len = nl; ce.sid = sid; ce.epoch = cache_epoch; }
        return sid;
    }

    __device__ __forceinline__ bool find_field_cached(uint32_t agg_tid, uint64_t h, const char* nm, uint32_t nl,
                                                      FieldRec& out_f, uint32_t& out_ex) const {
        FieldCacheEntry& fe = field_cache_ptr[(((agg_tid * 2654435761u) ^ (uint32_t)h) & field_cache_mask)];
        if (fe.pad == cache_epoch && fe.agg_tid == agg_tid && fe.name_hash == h && fe.name_len == nl) {
            out_f = fe.field; out_ex = fe.extra_off; return true;
        }
        if (tu_find_field(*env, cur.ts->d_src, agg_tid, h, nm, nl, out_f, out_ex)) {
            fe.agg_tid = agg_tid; fe.name_len = nl; fe.extra_off = out_ex; fe.pad = cache_epoch; fe.name_hash = h; fe.field = out_f;
            return true;
        }
        return false;
    }

    __device__ inline bool is_local_or_global_type_start() const {
        uint8_t k0 = cur.kind();
        // O(1) fast-reject for statements that can NEVER start a local declaration!
        if (k0 == TK_IF || k0 == TK_WHILE || k0 == TK_FOR || k0 == TK_DO || k0 == TK_SWITCH ||
            k0 == TK_CASE || k0 == TK_DEFAULT || k0 == TK_RETURN || k0 == TK_GOTO || k0 == TK_BREAK ||
            k0 == TK_CONTINUE || k0 == TK_LBRACE || k0 == TK_SEMI || k0 == TK_ASM || k0 == TK_LPAREN ||
            k0 == TK_STAR || k0 == TK_INC || k0 == TK_DEC) return false;
        if (k0 == TK_IDENT) {
            uint8_t k1 = cur.kind(1);
            if (k1 == TK_ARROW || k1 == TK_DOT || k1 == TK_LBRACK || k1 == TK_COLON ||
                k1 == TK_INC || k1 == TK_DEC || (k1 >= TK_ASSIGN && k1 <= TK_OR_ASSIGN)) return false;
            if (k1 == TK_LPAREN) {
                uint8_t k2 = cur.kind(2);
                if (k2 != TK_STAR && k2 != TK_LPAREN && k2 != TK_ATTRIBUTE &&
                    !(k2 == TK_IDENT && cur.kind(3) == TK_RPAREN)) return false;
            }
        }
        uint64_t pt0 = prof ? clock64() : 0ULL;
        bool res;
        if (k0 == TK_AUTO_TYPE) res = true;
        else if (k0 == TK_IDENT) {
            int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
            if (li >= 0) res = (sc->locals[li].kind == 2); // local typedef (shadows global!)
            else res = is_type_start(cur, *env);
        } else {
            res = is_type_start(cur, *env);
        }
        if (prof) { prof->clk_type_probe += (clock64() - pt0); prof->cnt_type_probe++; }
        return res;
    }

    // ---- Strict Compile-Time Integer Constant Checker & Dead-Branch Skippers ----
    struct ConstProfGuard {
        FuncProf* p;
        uint64_t  t0;
        __device__ __forceinline__ ConstProfGuard(FuncProf* pf)
            : p((pf && pf->in_const_depth == 0) ? pf : nullptr), t0(0) {
            if (p) { p->in_const_depth++; t0 = clock64(); }
        }
        __device__ __forceinline__ ~ConstProfGuard() {
            if (p) { p->in_const_depth--; p->clk_const += (clock64() - t0); p->cnt_const++; }
        }
    };
    __device__ __forceinline__ void peel_outer_parens(uint32_t& s, uint32_t& e) const {
        const uint32_t* dm = cur.ts->d_match;
        while (s + 1 < e && __ldg(cur.kinds + s) == TK_LPAREN && __ldg(cur.kinds + e - 1) == TK_RPAREN) {
            if (dm) {
                uint32_t m = __ldg(dm + s);
                if (m != UINT32_MAX) {
                    if (m == e - 1) { s++; e--; continue; }
                    break;
                }
            }
            int d = 0; bool encloses = true;
            for (uint32_t p = s; p < e - 1; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN) d++;
                else if (k == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
            }
            if (encloses) { s++; e--; } else break;
        }
    }

    // Zero-ABI-call iterative Shunting-Yard integer constant evaluator for pure arithmetic ranges!
    // Returns: 1 = evaluated cleanly (out_val set), 0 = definitely impure (runtime var/call), -1 = needs ConstEval fallback.
    __device__ __noinline__ int try_eval_fast_const(uint32_t s, uint32_t e, int64_t& out_val) const {
        int64_t vst[24];
        uint8_t ust[24];
        uint8_t ost[24];
        vst[0] = 0; ust[0] = 0; ost[0] = 0;
        int vsp = 0, osp = 0;
        bool expect_val = true;
        auto op_prec = [](uint8_t op) -> int {
            if (op >= 200u) return 11;
            switch (op) {
                case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
                case TK_PLUS: case TK_MINUS:                  return 9;
                case TK_SHL:  case TK_SHR:                    return 8;
                case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
                case TK_EQ: case TK_NE:                       return 6;
                case TK_AMP:                                  return 5;
                case TK_CARET:                                return 4;
                case TK_PIPE:                                 return 3;
                case TK_LAND:                                 return 2;
                case TK_LOR:                                  return 1;
                default: return 0;
            }
        };
        auto apply_top = [&]() -> bool {
            uint8_t op = ost[--osp];
            if (op >= 200u) {
                if (vsp < 1) return false;
                if (op == 201u) vst[vsp - 1] = -vst[vsp - 1];
                else if (op == 202u) vst[vsp - 1] = ~vst[vsp - 1];
                else if (op == 203u) { vst[vsp - 1] = (vst[vsp - 1] == 0) ? 1 : 0; ust[vsp - 1] = 0; }
                return true;
            }
            if (vsp < 2) return false;
            int64_t r = vst[--vsp]; uint8_t ru = ust[vsp];
            int64_t l = vst[vsp - 1]; uint8_t lu = ust[vsp - 1];
            uint8_t cu = lu | ru;
            int64_t res = 0; uint8_t res_u = cu;
            switch (op) {
                case TK_PLUS:    res = l + r; break;
                case TK_MINUS:   res = l - r; break;
                case TK_STAR:    res = l * r; break;
                case TK_SLASH:   if (r == 0) return false; res = cu ? (int64_t)((uint64_t)l / (uint64_t)r) : (l / r); break;
                case TK_PERCENT: if (r == 0) return false; res = cu ? (int64_t)((uint64_t)l % (uint64_t)r) : (l % r); break;
                case TK_SHL:     res = (int64_t)((uint64_t)l << ((uint64_t)r & 63u)); res_u = lu; break;
                case TK_SHR:     res = lu ? (int64_t)((uint64_t)l >> ((uint64_t)r & 63u)) : (l >> ((uint64_t)r & 63u)); res_u = lu; break;
                case TK_AMP:     res = l & r; break;
                case TK_CARET:   res = l ^ r; break;
                case TK_PIPE:    res = l | r; break;
                case TK_EQ:      res = (l == r) ? 1 : 0; res_u = 0; break;
                case TK_NE:      res = (l != r) ? 1 : 0; res_u = 0; break;
                case TK_LT:      res = (cu ? ((uint64_t)l <  (uint64_t)r) : (l <  r)) ? 1 : 0; res_u = 0; break;
                case TK_LE:      res = (cu ? ((uint64_t)l <= (uint64_t)r) : (l <= r)) ? 1 : 0; res_u = 0; break;
                case TK_GT:      res = (cu ? ((uint64_t)l >  (uint64_t)r) : (l >  r)) ? 1 : 0; res_u = 0; break;
                case TK_GE:      res = (cu ? ((uint64_t)l >= (uint64_t)r) : (l >= r)) ? 1 : 0; res_u = 0; break;
                case TK_LAND:    res = (l != 0 && r != 0) ? 1 : 0; res_u = 0; break;
                case TK_LOR:     res = (l != 0 || r != 0) ? 1 : 0; res_u = 0; break;
                default: return false;
            }
            vst[vsp - 1] = res;
            ust[vsp - 1] = res_u;
            return true;
        };
        for (uint32_t p = s; p < e; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (expect_val) {
                if (k == TK_INT) {
                    if (vsp >= 24) return -1;
                    vst[vsp] = (int64_t)__ldg(cur.vals + p);
                    ust[vsp] = (__ldg(cur.ts->d_flags + p) & TF_UNSIGNED) ? 1u : 0u;
                    vsp++; expect_val = false;
                } else if (k == TK_CHAR) {
                    if (vsp >= 24) return -1;
                    vst[vsp] = (int64_t)__ldg(cur.vals + p);
                    ust[vsp] = 0u;
                    vsp++; expect_val = false;
                } else if (k == TK_LPAREN) {
                    if (osp >= 24) return -1;
                    ost[osp++] = 0u; // OP_LPAREN
                } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                    if (osp >= 24) return -1;
                    ost[osp++] = (k == TK_PLUS) ? 200u : (k == TK_MINUS) ? 201u : (k == TK_TILDE) ? 202u : 203u;
                } else if (k == TK_IDENT) {
                    uint64_t h = __ldg(cur.vals + p);
                    const char* nm = cur.src + __ldg(cur.offs + p);
                    uint32_t nl = __ldg(cur.lens + p);
                    int32_t li = find_local(h, nm, nl);
                    if (li >= 0) {
                        const LocalVar& lv = sc->locals[li];
                        if (lv.kind == 0 && lv.known_kind == 1) {
                            if (vsp >= 24) return -1;
                            vst[vsp] = lv.enum_val;
                            ust[vsp] = env->types[lv.type_id].is_unsigned ? 1u : 0u;
                            vsp++; expect_val = false;
                        } else if (lv.kind == 3) {
                            if (vsp >= 24) return -1;
                            vst[vsp] = lv.enum_val; ust[vsp] = 0u;
                            vsp++; expect_val = false;
                        } else if (lv.kind == 2) {
                            return -1; // local typedef (possible cast)
                        } else {
                            return 0;  // runtime local variable!
                        }
                    } else {
                        int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
                        if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) {
                            if (vsp >= 24) return -1;
                            vst[vsp] = env->syms[sid].val; ust[vsp] = 0u;
                            vsp++; expect_val = false;
                        } else if (sid >= 0 && (env->syms[sid].kind == SYM_TYPEDEF ||
                                                (env->syms[sid].kind == SYM_FUNC && env->syms[sid].is_inline_asm == 2))) {
                            return -1; // typedef cast or const-return helper -> ConstEval fallback
                        } else {
                            return 0;  // runtime global / func / unknown!
                        }
                    }
                } else if (k == TK_STR || k == TK_FLOAT || k == TK_INC || k == TK_DEC ||
                           k == TK_LBRACE || k == TK_ASM || k == TK_GENERIC || k == TK_STAR || k == TK_AMP) {
                    return 0;
                } else {
                    return -1; // sizeof, cast keyword, __builtin_*, etc. -> ConstEval fallback
                }
            } else {
                if (k == TK_RPAREN) {
                    while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return -1; }
                    if (osp == 0) return -1;
                    osp--; // pop OP_LPAREN
                } else {
                    int pr = op_prec(k);
                    if (pr > 0) {
                        while (osp > 0 && ost[osp - 1] != 0u && op_prec(ost[osp - 1]) >= pr) {
                            if (!apply_top()) return -1;
                        }
                        if (osp >= 24) return -1;
                        ost[osp++] = k;
                        expect_val = true;
                    } else if (k == TK_ARROW || k == TK_DOT || k == TK_LBRACK || k == TK_LPAREN ||
                               k == TK_INC || k == TK_DEC || k == TK_COMMA ||
                               (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) {
                        return 0;
                    } else {
                        return -1;
                    }
                }
            }
        }
        if (expect_val) return -1;
        while (osp > 0) {
            if (ost[osp - 1] == 0u) return -1;
            if (!apply_top()) return -1;
        }
        if (vsp != 1) return -1;
        out_val = vst[0];
        return 1;
    }

    __device__ __noinline__ bool is_range_pure_const(uint32_t s, uint32_t e, int64_t& out_val, int pdep = 0) {
        ConstProfGuard _pg(prof);
        if (pdep > 48 || s >= e || e - s > 16384) return false;
        uint32_t orig_s = s, orig_e = e;
        if (orig_e - orig_s >= 6u) {
            const ConstMemoEntry& me = sc->const_memo[memo_idx(orig_s, orig_e)];
            if (me.epoch == const_memo_epoch && me.s == orig_s && me.e == orig_e) {
                if (me.status == 1u) { out_val = me.val; return true; }
                if (me.status == 2u || me.status == 5u) return false;
            }
        }
        // O(1) fast path for 1-token expressions
        if (e - s == 1) {
            uint8_t k0 = __ldg(cur.kinds + s);
            if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                    if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                    return false;
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, __ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
                return false;
            }
            return false;
        }
        // O(1) peel outer wrapping parentheses `(...)` using d_match!
        peel_outer_parens(s, e);
        if (e - s == 1) {
            uint8_t k0 = __ldg(cur.kinds + s);
            if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                    if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                    return false;
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, __ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
                return false;
            }
            return false;
        }
        auto memo_store = [&](bool ok, int64_t v, uint8_t is_b) -> bool {
            if (orig_e - orig_s >= 6u) {
                sc->const_memo[memo_idx(orig_s, orig_e)] = {orig_s, orig_e, const_memo_epoch, ok ? (uint8_t)1u : (uint8_t)2u, is_b, 0u, v};
            }
            if (s != orig_s || e != orig_e) {
                if (e - s >= 6u) {
                    sc->const_memo[memo_idx(s, e)] = {s, e, const_memo_epoch, ok ? (uint8_t)1u : (uint8_t)2u, is_b, 0u, v};
                }
            }
            return ok;
        };
        const uint32_t* dm = cur.ts->d_match;
        // O(1) Fast-path for `__builtin_constant_p(arg)` (avoids full ConstEval on Linux `static_cpu_has` / `cpu_feature_enabled`!)
        if (dm && s + 3 < e && __ldg(cur.kinds + s) == TK_BUILTIN_CONSTANT_P &&
            __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
            int64_t dummy = 0;
            out_val = is_range_pure_const(s + 2, e - 1, dummy, pdep + 1) ? 1 : 0;
            return memo_store(true, out_val, 1);
        }
        // O(1) Fast-path for Linux `BUILD_BUG_ON_ZERO(e)` = `(int)(sizeof(struct { int : (-!!(e)); }))` -> always 0!
        if (dm && e - s >= 9u) {
            uint32_t ps = s, pe = e;
            if (__ldg(cur.kinds + ps) == TK_LPAREN && __ldg(cur.kinds + ps + 1) == TK_INT_KW &&
                __ldg(cur.kinds + ps + 2) == TK_RPAREN) {
                ps += 3;
                peel_outer_parens(ps, pe);
            }
            if (pe - ps >= 8u && __ldg(cur.kinds + ps) == TK_SIZEOF &&
                __ldg(cur.kinds + ps + 1) == TK_LPAREN && __ldg(dm + ps + 1) == pe - 1 &&
                __ldg(cur.kinds + ps + 2) == TK_STRUCT && __ldg(cur.kinds + ps + 3) == TK_LBRACE) {
                uint32_t rb = __ldg(dm + ps + 3);
                if (rb == pe - 2 && __ldg(cur.kinds + ps + 4) == TK_INT_KW &&
                    __ldg(cur.kinds + ps + 5) == TK_COLON && __ldg(cur.kinds + rb - 1) == TK_SEMI) {
                    // Verify single unnamed bitfield (no other ';' inside `{ ... }`)
                    bool single_bf = true;
                    for (uint32_t q = ps + 6; q + 1 < rb; q++) {
                        uint8_t qk = __ldg(cur.kinds + q);
                        if (qk == TK_LPAREN || qk == TK_LBRACE) {
                            uint32_t m = __ldg(dm + q);
                            if (m != UINT32_MAX && m < rb) { q = m; continue; }
                        }
                        if (qk == TK_SEMI) { single_bf = false; break; }
                    }
                    if (single_bf) { out_val = 0; return memo_store(true, 0, 0); }
                }
            }
        }
        // Single O(top-level tokens) scan for `?:`, `||`, `&&` using O(1) d_match jumps!
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = s; p < e; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) {
                        uint32_t m = __ldg(dm + p);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                } else if (k == TK_RPAREN) pd--;
                else if (k == TK_RBRACE) bd--;
                else if (k == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (k == TK_COMMA) return memo_store(false, 0, 0);
                    if (k == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (k == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (k == TK_LAND && first_land == UINT32_MAX) first_land = p;
                }
            }
        }
        // 1. Top-level ternary `C ? T : F` (ITERATIVE loop + try_eval_fast_const avoids 24-deep ABI recursion on Linux REQUIRED_MASK_BIT_SET!)
        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            uint32_t ts = s, te = e, tq = qpos, tc = cpos;
            for (int t_iter = 0; t_iter < 48; t_iter++) {
                int64_t cv = 0;
                int fr = try_eval_fast_const(ts, tq, cv);
                if (fr == 0) return memo_store(false, 0, 0);
                if (fr < 0 && !is_range_pure_const(ts, tq, cv, pdep + 1)) return memo_store(false, 0, 0);
                if (cv != 0) {
                    if (tq + 1 == tc) { out_val = cv; return memo_store(true, out_val, 0); }
                    ts = tq + 1; te = tc;
                } else {
                    ts = tc + 1;
                }
                peel_outer_parens(ts, te);
                tq = UINT32_MAX; tc = UINT32_MAX;
                int pd = 0, bd = 0, sd = 0, qd = 0;
                for (uint32_t p = ts; p < te; p++) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < te) { p = m; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0) {
                        if (k == TK_QUEST) { if (qd == 0 && tq == UINT32_MAX) tq = p; qd++; }
                        else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && tc == UINT32_MAX) tc = p; }
                    }
                }
                if (tq == UINT32_MAX || tc == UINT32_MAX) {
                    int fr2 = try_eval_fast_const(ts, te, out_val);
                    if (fr2 == 1) return memo_store(true, out_val, 0);
                    if (fr2 == 0) return memo_store(false, 0, 0);
                    bool ok = is_range_pure_const(ts, te, out_val, pdep + 1);
                    return memo_store(ok, out_val, 0);
                }
            }
            return memo_store(false, 0, 0);
        }
        // 2. Top-level `||` short-circuit (ITERATIVE O(N) with O(1) d_match jumps!)
        if (first_lor != UINT32_MAX) {
            uint32_t seg_s = s;
            uint32_t p = first_lor;
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0;
                if (!is_range_pure_const(seg_s, p, sv, pdep + 1)) return memo_store(false, 0, 0);
                if (sv != 0) { out_val = 1; return memo_store(true, 1, 1); }
                if (p >= e) { out_val = 0; return memo_store(true, 0, 1); }
                seg_s = p + 1;
                p = seg_s;
                while (p < e) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LOR) break;
                    p++;
                }
            }
        }
        // 3. Top-level `&&` short-circuit (ITERATIVE O(N) with O(1) d_match jumps!)
        if (first_land != UINT32_MAX) {
            uint32_t seg_s = s;
            uint32_t p = first_land;
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0;
                if (!is_range_pure_const(seg_s, p, sv, pdep + 1)) return memo_store(false, 0, 0);
                if (sv == 0) { out_val = 0; return memo_store(true, 0, 1); }
                if (p >= e) { out_val = 1; return memo_store(true, 1, 1); }
                seg_s = p + 1;
                p = seg_s;
                while (p < e) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LAND) break;
                    p++;
                }
            }
        }
        // Fast zero-ABI-call iterative Shunting-Yard evaluator (handles >95% of pure integer clauses in ~120 cycles!)
        {
            int fr = try_eval_fast_const(s, e, out_val);
            if (fr == 1) return memo_store(true, out_val, 0);
            if (fr == 0) return memo_store(false, 0, 0);
        }
        // Quick purity scan across [s, e) (fallback for sizeof / casts / __builtin_* / const-return helpers)
        for (uint32_t p = s; p < e; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_STR || k == TK_FLOAT || k == TK_INC || k == TK_DEC ||
                (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_COMMA ||
                k == TK_LBRACE || k == TK_RBRACE || k == TK_ARROW || k == TK_DOT ||
                k == TK_LBRACK || k == TK_RBRACK || k == TK_GENERIC || k == TK_ASM) {
                return memo_store(false, 0, 0);
            }
            if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OFFSETOF ||
                k == TK_BUILTIN_TYPES_COMPAT || k == TK_BUILTIN_CONSTANT_P) {
                if (p + 1 < e && __ldg(cur.kinds + p + 1) == TK_LPAREN) {
                    if (dm) {
                        uint32_t m = __ldg(dm + p + 1);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    int d = 1; p += 2;
                    while (p < e && d > 0) {
                        if (cur.kinds[p] == TK_LPAREN) d++;
                        else if (cur.kinds[p] == TK_RPAREN) d--;
                        p++;
                    }
                    p--;
                    continue;
                }
                return memo_store(false, 0, 0);
            }
            if (k == TK_BUILTIN_EXPECT && p + 1 < e && cur.kinds[p + 1] == TK_LPAREN) {
                // Allow `__builtin_expect(const_expr, 0/1)` by scanning its balanced args (allowing top-level comma inside)!
                int d = 1; uint32_t q = p + 2;
                uint32_t comma_at = UINT32_MAX;
                while (q < e && d > 0) {
                    if (cur.kinds[q] == TK_LPAREN) d++;
                    else if (cur.kinds[q] == TK_RPAREN) d--;
                    else if (cur.kinds[q] == TK_COMMA && d == 1 && comma_at == UINT32_MAX) comma_at = q;
                    q++;
                }
                if (d == 0 && comma_at != UINT32_MAX) {
                    int64_t tmp1 = 0, tmp2 = 0;
                    if (is_range_pure_const(p + 2, comma_at, tmp1) && is_range_pure_const(comma_at + 1, q - 1, tmp2)) {
                        p = q - 1;
                        continue;
                    }
                }
                return false;
            }
            if (k == TK_IDENT) {
                uint64_t h = cur.vals[p];
                const char* nm = cur.src + cur.offs[p];
                uint32_t nl = cur.lens[p];
                int32_t li = find_local(h, nm, nl);
                if (li >= 0) {
                    if (sc->locals[li].kind == 3 || sc->locals[li].kind == 2 ||
                        (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1)) continue; // local enumval/typedef/known const
                    return false; // local variable!
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
                if (sid >= 0 && (env->syms[sid].kind == SYM_ENUMVAL || env->syms[sid].kind == SYM_TYPEDEF)) continue;
                if (sid >= 0 && env->syms[sid].kind == SYM_FUNC && env->syms[sid].is_inline_asm == 2 &&
                    p + 1 < e && cur.kinds[p + 1] == TK_LPAREN) {
                    // Constant-return `static inline` helper (e.g. `pgtable_l5_enabled()`, `folio_test_hugetlb(f)`)!
                    // Verify args have no side effects (`=`, `++`, `--`, calls)!
                    int d = 1; uint32_t q = p + 2; bool safe = true;
                    while (q < e && d > 0) {
                        uint8_t ak = cur.kinds[q];
                        if (ak == TK_INC || ak == TK_DEC || ak == TK_ASM || ak == TK_LBRACE ||
                            (ak >= TK_ASSIGN && ak <= TK_OR_ASSIGN)) { safe = false; break; }
                        if (ak == TK_IDENT && q + 1 < e && cur.kinds[q + 1] == TK_LPAREN) {
                            int32_t asid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[q], cur.src + cur.offs[q], cur.lens[q]);
                            if (asid < 0 || env->syms[asid].is_inline_asm != 2) { safe = false; break; }
                        }
                        if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                        q++;
                    }
                    if (safe && d == 0) { p = q - 1; continue; }
                }
                return false; // global variable, function, or unknown!
            }
            if (k == TK_LPAREN && p + 1 < e) {
                // Allow casts `(type)` and parenthesized expressions; disallow function calls `)(`
                if (p > s && (cur.kinds[p - 1] == TK_RPAREN)) return false;
            }
            // Disallow unary deref `*x` or address-of `&x` (heuristic: `*` after unary/open, `&` after unary/open)
            if ((k == TK_STAR || k == TK_AMP) && (p == s || cur.kinds[p - 1] == TK_LPAREN ||
                cur.kinds[p - 1] == TK_QUEST || cur.kinds[p - 1] == TK_COLON)) {
                // Could be pointer cast `(int*)` -> check if followed by `)` or `*`
                if (k == TK_STAR && p + 1 < e && (cur.kinds[p + 1] == TK_RPAREN || cur.kinds[p + 1] == TK_STAR ||
                    cur.kinds[p + 1] == TK_CONST || cur.kinds[p + 1] == TK_VOLATILE || cur.kinds[p + 1] == TK_RESTRICT)) {
                    continue;
                }
                return false;
            }
        }
        // Evaluate using ConstEval on [s, e) with local variable visibility for sizeof(*(ptr))!
        TokCursor ec{cur.ts, s, e, cur.dscr};
        LocalTypedefTable lt = get_ltabs();
        ConstEval ev{ec, *env, 0, &lt};
        out_val = ev.eval_cond();
        bool ok = (ec.pos == e && !ev.failed);
        return memo_store(ok, out_val, 0);
    }

    // Helper: check if token range [a, b) may have runtime side effects
    __device__ __noinline__ bool range_may_have_se(uint32_t a, uint32_t b) {
        for (uint32_t p = a; p < b; p++) {
            uint8_t k = cur.kinds[p];
            if (k == TK_INC || k == TK_DEC || k == TK_ASM || k == TK_LBRACE ||
                (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) return true;
            if (k == TK_IDENT && p + 1 < b && cur.kinds[p + 1] == TK_LPAREN) {
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[p], cur.src + cur.offs[p], cur.lens[p]);
                if (sid < 0 || (env->syms[sid].is_inline_asm != 2 && env->syms[sid].is_inline_asm != 3)) return true;
            }
        }
        return false;
    }

    // Short-circuit constant-boolean evaluator for `if (cond)` dead-branch elimination:
    // Handles `0 && runtime()`, `runtime() && 0`, `1 || runtime()`, `runtime() || 1`,
    // `likely(0 && ...)`, `flags & 0`, `!1`, and constant-return `static inline`!
    // If `out_has_se` is non-null, sets `*out_has_se = true` when a runtime operand must still
    // be evaluated for side effects before taking the known constant branch!
    __device__ __noinline__ bool is_range_const_bool(uint32_t s, uint32_t e, int64_t& out_val, int bdep = 0, bool* out_has_se = nullptr) {
        ConstProfGuard _pg(prof);
        if (bdep > 48 || s >= e || e - s > 16384) return false;
        uint32_t orig_s = s, orig_e = e;
        if (orig_e - orig_s >= 6u) {
            const ConstMemoEntry& me = sc->const_memo[memo_idx(orig_s, orig_e)];
            if (me.epoch == const_memo_epoch && me.s == orig_s && me.e == orig_e) {
                if (me.status == 1u || me.status == 3u) { out_val = me.val; return true; }
                if (me.status == 4u) {
                    if (out_has_se) { *out_has_se = true; out_val = me.val; return true; }
                    return false;
                }
                if (me.status == 5u) return false;
                if (me.status == 6u && !out_has_se) return false;
            }
        }
        // O(1) fast path / fast reject for 1-token expressions
        if (e - s == 1) {
            uint8_t k0 = __ldg(cur.kinds + s);
            if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                    if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                    return false;
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, __ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
                return false;
            }
            return false;
        }
        // O(1) peel wrapping parentheses `( ... )` using d_match!
        peel_outer_parens(s, e);
        if (e - s == 1) {
            uint8_t k0 = __ldg(cur.kinds + s);
            if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (li >= 0) {
                    if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                    if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                    return false;
                }
                int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, __ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
                if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
                return false;
            }
            return false;
        }
        auto memo_bstore = [&](bool ok, int64_t v, bool has_se_flag, bool pure_bool) -> bool {
            if (orig_e - orig_s >= 6u) {
                uint32_t mi = memo_idx(orig_s, orig_e);
                const ConstMemoEntry& cur_m = sc->const_memo[mi];
                // Never downgrade an existing pure_true entry for the same range!
                if (!(cur_m.epoch == const_memo_epoch && cur_m.s == orig_s && cur_m.e == orig_e && cur_m.status == 1u)) {
                    uint8_t st = ok ? (has_se_flag ? 4u : (pure_bool ? 1u : 3u)) : (out_has_se ? 5u : 6u);
                    if (st != 0u) sc->const_memo[mi] = {orig_s, orig_e, const_memo_epoch, st, pure_bool ? (uint8_t)1u : (uint8_t)0u, 0u, v};
                }
            }
            if ((s != orig_s || e != orig_e) && e - s >= 6u) {
                uint32_t mi = memo_idx(s, e);
                const ConstMemoEntry& cur_m = sc->const_memo[mi];
                if (!(cur_m.epoch == const_memo_epoch && cur_m.s == s && cur_m.e == e && cur_m.status == 1u)) {
                    uint8_t st = ok ? (has_se_flag ? 4u : (pure_bool ? 1u : 3u)) : (out_has_se ? 5u : 6u);
                    if (st != 0u) sc->const_memo[mi] = {s, e, const_memo_epoch, st, pure_bool ? (uint8_t)1u : (uint8_t)0u, 0u, v};
                }
            }
            return ok;
        };
        const uint32_t* dm = cur.ts->d_match;
        // O(1) Fast-path for `__builtin_constant_p(arg)` (avoids full ConstEval on Linux `cpu_feature_enabled` / `static_cpu_has`!)
        if (dm && s + 3 < e && __ldg(cur.kinds + s) == TK_BUILTIN_CONSTANT_P &&
            __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
            int64_t dummy = 0;
            out_val = is_range_pure_const(s + 2, e - 1, dummy, bdep + 1) ? 1 : 0;
            return memo_bstore(true, out_val, false, true);
        }
        // Unwrap `__builtin_expect(inner, expected)` using O(1) d_match jumps!
        if (s + 3 < e && __ldg(cur.kinds + s) == TK_BUILTIN_EXPECT && __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(cur.kinds + e - 1) == TK_RPAREN) {
            if (!dm || __ldg(dm + s + 1) == e - 1) {
                uint32_t comma_at = UINT32_MAX;
                int d = 0;
                for (uint32_t p = s + 2; p < e - 1; p++) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e - 1) { p = m; continue; } }
                        d++;
                    } else if (k == TK_RPAREN || k == TK_RBRACE || k == TK_RBRACK) d--;
                    else if (k == TK_COMMA && d == 0) { comma_at = p; break; }
                }
                if (comma_at != UINT32_MAX) {
                    bool se = false;
                    bool ok = is_range_const_bool(s + 2, comma_at, out_val, bdep + 1, out_has_se ? &se : nullptr);
                    if (ok && out_has_se && se) *out_has_se = true;
                    return memo_bstore(ok, out_val, se, false);
                }
            }
        }
        // SINGLE O(top-level tokens) scan using O(1) d_match jumps over `(...)`, `{...}`, `[...]`!
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX, first_amp = UINT32_MAX;
        bool has_or_xor = false, has_bin_after_s = false, has_impure = false, has_meta_kw = false;
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = s; p < e; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (k != TK_LPAREN && pd == 0) has_impure = true;
                    if (dm) {
                        uint32_t m = __ldg(dm + p);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    continue;
                }
                if (k == TK_RPAREN) { pd--; continue; }
                if (k == TK_RBRACE) { bd--; continue; }
                if (k == TK_RBRACK) { sd--; continue; }
                if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OFFSETOF ||
                    k == TK_BUILTIN_TYPES_COMPAT || k == TK_BUILTIN_CONSTANT_P || k == TK_BUILTIN_EXPECT) {
                    has_meta_kw = true;
                } else if (k == TK_INC || k == TK_DEC || (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_ASM) {
                    has_impure = true;
                } else if (pd == 0 && (k == TK_ARROW || k == TK_DOT || k == TK_STR || k == TK_GENERIC)) {
                    has_impure = true;
                }
                if (pd == 0 && bd == 0 && sd == 0) {
                    if (k == TK_COMMA) return memo_bstore(false, 0, false, false);
                    if (k == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (k == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (k == TK_LAND && first_land == UINT32_MAX) first_land = p;
                    else if (k == TK_PIPE || k == TK_CARET) { has_or_xor = true; if (p > s) has_bin_after_s = true; }
                    else if (k == TK_AMP && p > s) {
                        uint8_t pk = __ldg(cur.kinds + p - 1);
                        if (pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_RPAREN ||
                            pk == TK_RBRACK || pk == TK_RBRACE || pk == TK_INC || pk == TK_DEC) {
                            if (first_amp == UINT32_MAX) first_amp = p;
                            has_bin_after_s = true;
                        }
                    } else if (p > s && (k == TK_EQ || k == TK_NE || k == TK_LT || k == TK_LE || k == TK_GT || k == TK_GE ||
                                         k == TK_SHL || k == TK_SHR || k == TK_PLUS || k == TK_MINUS ||
                                         k == TK_STAR || k == TK_SLASH || k == TK_PERCENT ||
                                         (k >= TK_ASSIGN && k <= TK_OR_ASSIGN))) {
                        has_bin_after_s = true;
                    }
                }
            }
        }
        // 1. Ternary `C ? T : F` (lowest precedence after comma)
        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            int64_t cv = 0; bool cse = false;
            if (is_range_const_bool(s, qpos, cv, bdep + 1, out_has_se ? &cse : nullptr)) {
                if (cv != 0) {
                    if (qpos + 1 == cpos) { if (out_has_se && cse) *out_has_se = true; out_val = 1; return memo_bstore(true, 1, cse, false); }
                    bool tse = false;
                    if (is_range_const_bool(qpos + 1, cpos, out_val, bdep + 1, out_has_se ? &tse : nullptr)) {
                        if (out_has_se && (cse || tse)) *out_has_se = true;
                        return memo_bstore(true, out_val, cse || tse, false);
                    }
                } else {
                    bool fse = false;
                    if (is_range_const_bool(cpos + 1, e, out_val, bdep + 1, out_has_se ? &fse : nullptr)) {
                        if (out_has_se && (cse || fse)) *out_has_se = true;
                        return memo_bstore(true, out_val, cse || fse, false);
                    }
                }
            }
            return memo_bstore(false, 0, false, false);
        }
        // 2. Logical OR `||` (ITERATIVE O(N) with O(1) d_match jumps!)
        if (first_lor != UINT32_MAX) {
            uint32_t seg_s = s, p = first_lor;
            bool all_const = true, any_se = false;
            bool is_kern = is_kernel_model();
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                // A preceding operand can change a local before the next read.
                // The constant table still describes entry to the expression.
                if (any_se && has_any_const_local) return memo_bstore(false, 0, false, false);
                int64_t sv = 0; bool sse = false;
                bool try_seg = all_const || is_kern || (p - seg_s <= 4u);
                if (try_seg && is_range_const_bool(seg_s, p, sv, bdep + 1, out_has_se ? &sse : nullptr)) {
                    if (sse) any_se = true;
                    if (sv != 0) {
                        if (all_const || out_has_se || !any_se) {
                            if (out_has_se && any_se) *out_has_se = true;
                            out_val = 1;
                            return memo_bstore(true, 1, any_se, all_const && !any_se);
                        }
                        return memo_bstore(false, 0, false, false);
                    }
                } else {
                    all_const = false;
                    if (!any_se && range_may_have_se(seg_s, p)) any_se = true;
                    if (any_se && !out_has_se) return memo_bstore(false, 0, false, false);
                }
                if (p >= e) {
                    if (all_const) {
                        if (out_has_se && any_se) *out_has_se = true;
                        out_val = 0;
                        return memo_bstore(true, 0, any_se, !any_se);
                    }
                    return memo_bstore(false, 0, false, false);
                }
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LOR) break;
                    p++;
                }
            }
        }
        // 3. Logical AND `&&` (ITERATIVE O(N) with O(1) d_match jumps!)
        if (first_land != UINT32_MAX) {
            uint32_t seg_s = s, p = first_land;
            bool all_const = true, any_se = false;
            bool is_kern = is_kernel_model();
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                if (any_se && has_any_const_local) return memo_bstore(false, 0, false, false);
                int64_t sv = 0; bool sse = false;
                bool try_seg = all_const || is_kern || (p - seg_s <= 4u);
                if (try_seg && is_range_const_bool(seg_s, p, sv, bdep + 1, out_has_se ? &sse : nullptr)) {
                    if (sse) any_se = true;
                    if (sv == 0) {
                        if (all_const || out_has_se || !any_se) {
                            if (out_has_se && any_se) *out_has_se = true;
                            out_val = 0;
                            return memo_bstore(true, 0, any_se, all_const && !any_se);
                        }
                        return memo_bstore(false, 0, false, false);
                    }
                } else {
                    all_const = false;
                    if (!any_se && range_may_have_se(seg_s, p)) any_se = true;
                    if (any_se && !out_has_se) return memo_bstore(false, 0, false, false);
                }
                if (p >= e) {
                    if (all_const) {
                        if (out_has_se && any_se) *out_has_se = true;
                        out_val = 1;
                        return memo_bstore(true, 1, any_se, !any_se);
                    }
                    return memo_bstore(false, 0, false, false);
                }
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                    } else if (k == TK_RPAREN) pd--;
                    else if (k == TK_RBRACE) bd--;
                    else if (k == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LAND) break;
                    p++;
                }
            }
        }
        // 4. Bitwise `& 0` (only when no lower-precedence `|` or `^`)
        if (first_amp != UINT32_MAX && !has_or_xor) {
            int pd = 0, bd = 0, sd = 0;
            for (uint32_t p = first_amp; p < e; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m; continue; } }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                } else if (k == TK_RPAREN) pd--;
                else if (k == TK_RBRACE) bd--;
                else if (k == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && k == TK_AMP && p > s) {
                    uint8_t pk = __ldg(cur.kinds + p - 1);
                    if (pk != TK_IDENT && pk != TK_INT && pk != TK_CHAR && pk != TK_RPAREN &&
                        pk != TK_RBRACK && pk != TK_RBRACE && pk != TK_INC && pk != TK_DEC) continue;
                    int64_t v = 0;
                    if (is_range_pure_const(p + 1, e, v) && v == 0) {
                        bool lhs_se = range_may_have_se(s, p);
                        if (!lhs_se || out_has_se) { if (out_has_se && lhs_se) *out_has_se = true; out_val = 0; return memo_bstore(true, 0, lhs_se, false); }
                    }
                    if (is_range_pure_const(s, p, v) && v == 0) {
                        bool rhs_se = range_may_have_se(p + 1, e);
                        if (!rhs_se || out_has_se) { if (out_has_se && rhs_se) *out_has_se = true; out_val = 0; return memo_bstore(true, 0, rhs_se, false); }
                    }
                }
            }
        }
        // 5. Unary `!expr` (only when NO top-level binary operator splits the expression)
        if (s + 1 < e && __ldg(cur.kinds + s) == TK_BANG && !has_bin_after_s) {
            int64_t iv = 0; bool ise = false;
            if (is_range_const_bool(s + 1, e, iv, bdep + 1, out_has_se ? &ise : nullptr)) {
                if (out_has_se && ise) *out_has_se = true;
                out_val = (iv == 0) ? 1 : 0;
                return memo_bstore(true, out_val, ise, false);
            }
        }
        // Fast reject: if an impure token (`->`, `.`, `[`, `{`, `=`, `++`, etc.) was seen at top level and no `sizeof`/`__builtin_*` wraps it!
        if (has_impure && !has_meta_kw) return memo_bstore(false, 0, false, false);
        if (!has_impure && !has_meta_kw) {
            int fr = try_eval_fast_const(s, e, out_val);
            if (fr == 1) return memo_bstore(true, out_val, false, true);
            if (fr == 0) return memo_bstore(false, 0, false, false);
        }
        bool ok = is_range_pure_const(s, e, out_val);
        if (!ok) return memo_bstore(false, 0, false, false);
        return true;
    }

    // Check if a dead-branch token range contains a C statement label (`ident:`) that a `goto` might target
    // (e.g. Linux 6.12 `scoped_guard`: `if (0) { __UNIQUE_ID_label: break; } else { ... }`)!
    __device__ __noinline__ bool range_has_label(uint32_t s, uint32_t e) const {
        int pd = 0;
        for (uint32_t p = s; p + 1 < e; p++) {
            uint8_t k = cur.kinds[p];
            if (k == TK_LPAREN) pd++;
            else if (k == TK_RPAREN) { if (pd > 0) pd--; }
            else if (pd == 0 && k == TK_IDENT && cur.kinds[p + 1] == TK_COLON) {
                if (p == s) return true;
                uint8_t prev = cur.kinds[p - 1];
                if (prev == TK_LBRACE || prev == TK_SEMI || prev == TK_RBRACE ||
                    prev == TK_COLON || prev == TK_RPAREN || prev == TK_ELSE) {
                    return true;
                }
            }
        }
        return false;
    }

    // Skip one balanced C statement (for dead-branch elimination on constant `if (0)` / `if (1)`)!
    __device__ __noinline__ void skip_dead_stmt(int depth = 0) {
        if (depth > 128 || cur.pos >= cur.end) return;
        uint8_t k = cur.kind();
        if (k == TK_SEMI) { cur.pos++; return; }
        if (k == TK_LBRACE) { cur.skip_balanced(TK_LBRACE, TK_RBRACE); return; }
        if (k == TK_IF) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            skip_dead_stmt(depth + 1);
            if (cur.match(TK_ELSE)) skip_dead_stmt(depth + 1);
            return;
        }
        if (k == TK_WHILE || k == TK_FOR || k == TK_SWITCH) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            skip_dead_stmt(depth + 1);
            return;
        }
        if (k == TK_DO) {
            cur.pos++; skip_dead_stmt(depth + 1);
            if (cur.match(TK_WHILE)) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            cur.match(TK_SEMI);
            return;
        }
        if ((k == TK_IDENT && cur.kind(1) == TK_COLON) || k == TK_DEFAULT) {
            cur.pos += (k == TK_DEFAULT) ? 1 : 2;
            if (k == TK_DEFAULT) cur.match(TK_COLON);
            skip_dead_stmt(depth + 1);
            return;
        }
        if (k == TK_CASE) {
            cur.pos++;
            while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                else cur.pos++;
            }
            cur.match(TK_COLON);
            skip_dead_stmt(depth + 1);
            return;
        }
        // Simple statement: scan to matching ';' at paren/brace/bracket depth 0
        while (cur.pos < cur.end) {
            uint8_t tk = cur.kind();
            if (tk == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            else if (tk == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
            else if (tk == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
            else if (tk == TK_SEMI) { cur.pos++; break; }
            else if (tk == TK_RBRACE) break;
            else cur.pos++;
        }
    }

    // Skip one balanced expression up to stop token (`,` or `)` or `:`) at depth 0
    __device__ __noinline__ void skip_dead_expr(uint8_t stop1, uint8_t stop2 = TK_EOF) {
        while (cur.pos < cur.end) {
            uint8_t tk = cur.kind();
            if (tk == stop1 || tk == stop2) break;
            if (tk == TK_RPAREN || tk == TK_RBRACE || tk == TK_RBRACK || tk == TK_SEMI) break;
            if (tk == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            else if (tk == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
            else if (tk == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
            else if (tk == TK_QUEST && stop1 == TK_COLON) {
                // Skip nested ternary `? ... :`
                cur.pos++;
                skip_dead_expr(TK_COLON, TK_EOF);
                cur.match(TK_COLON);
            } else cur.pos++;
        }
    }

    // Find or synthesize an extern function symbol by C-string name (for __builtin_memcpy etc.)
    __device__ __noinline__ int32_t find_or_add_extern_func(const char* cname, uint32_t clen, uint32_t ret_t) {
        uint64_t h = fnv1a_hash(cname, clen);
        int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, cname, clen);
        if (sid >= 0) return sid;
        uint32_t soff = atomicAdd(&env->synth_used, clen + 1);
        if (soff + clen < env->synth_cap) {
            for (uint32_t i = 0; i < clen; i++) env->synth_names[soff + i] = cname[i];
            env->synth_names[soff + clen] = '\0';
        }
        TypeRec ft{};
        ft.kind = TY_FUNC; ft.is_complete = 1; ft.size = 8; ft.align = 8; ft.base = ret_t;
        uint32_t ftid = tu_alloc_type(*env, ft);
        SymRec sr{};
        sr.name_hash = h; sr.name_off = soff | 0x80000000u; sr.name_len = clen;
        sr.type_id = ftid; sr.kind = SYM_FUNC; sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
        return tu_add_sym(*env, env->sym_hash, sr);
    }

    // ---- Load / Store helpers ----
    // Load scalar of type `tid` from address in `base_reg + disp` into RAX (int/ptr) or XMM0 (float/double)
    __device__ __noinline__ void emit_load_slow(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0) {
        const TypeRec& t = env->types[tid];
        switch (t.kind) {
            case TY_BOOL:
            case TY_U8:   if (seg) a.set_next_seg(seg); a.movzx_rm8(RAX, base_reg, disp); break;
            case TY_I8:   if (seg) a.set_next_seg(seg); a.movsx_rm8(RAX, base_reg, disp); break;
            case TY_U16:  if (seg) a.set_next_seg(seg); a.movzx_rm16(RAX, base_reg, disp); break;
            case TY_I16:  if (seg) a.set_next_seg(seg); a.movsx_rm16(RAX, base_reg, disp); break;
            case TY_ENUM:
                if (seg) a.set_next_seg(seg);
                if (t.size == 1) { if (t.is_unsigned) a.movzx_rm8(RAX, base_reg, disp); else a.movsx_rm8(RAX, base_reg, disp); }
                else if (t.size == 2) { if (t.is_unsigned) a.movzx_rm16(RAX, base_reg, disp); else a.movsx_rm16(RAX, base_reg, disp); }
                else if (t.size == 8) { a.mov_rm64(RAX, base_reg, disp); }
                else { if (t.is_unsigned) a.mov_rm32(RAX, base_reg, disp); else a.movsxd_rm(RAX, base_reg, disp); }
                break;
            case TY_F32:  a.movss_xm(XMM0, base_reg, disp); break;
            case TY_F64:
            case TY_F80:  a.movsd_xm(XMM0, base_reg, disp); break;
            default:
                // Aggregate / array: leave address in RAX!
                if (base_reg != RAX || disp != 0) a.lea(RAX, base_reg, disp, t.size ? t.size : 8);
                break;
        }
    }
    __device__ __forceinline__ void emit_load(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0) {
        uint8_t tk = env->types[tid].kind;
        if (tk == TY_I64 || tk == TY_U64 || tk == TY_PTR) { if (seg) a.set_next_seg(seg); a.mov_rm64(RAX, base_reg, disp); return; }
        if (tk == TY_I32) { if (seg) a.set_next_seg(seg); a.movsxd_rm(RAX, base_reg, disp); return; }
        if (tk == TY_U32) { if (seg) a.set_next_seg(seg); a.mov_rm32(RAX, base_reg, disp); return; }
        emit_load_slow(tid, base_reg, disp, seg);
    }

    // Store RAX (or XMM0) of type `tid` into [base_reg + disp]
    // For aggregates: RAX holds src address -> memcpy `t.size` bytes to [base_reg + disp]!
    __device__ __noinline__ void emit_store_slow(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0) {
        const TypeRec& t = env->types[tid];
        switch (t.kind) {
            case TY_BOOL:
                a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX);
                if (seg) a.set_next_seg(seg);
                a.mov_mr8(base_reg, disp, RAX); break;
            case TY_I8: case TY_U8:   if (seg) a.set_next_seg(seg); a.mov_mr8(base_reg, disp, RAX); break;
            case TY_I16: case TY_U16: if (seg) a.set_next_seg(seg); a.mov_mr16(base_reg, disp, RAX); break;
            case TY_ENUM:
                if (seg) a.set_next_seg(seg);
                if (t.size == 1) a.mov_mr8(base_reg, disp, RAX);
                else if (t.size == 2) a.mov_mr16(base_reg, disp, RAX);
                else if (t.size == 8) a.mov_mr64(base_reg, disp, RAX);
                else a.mov_mr32(base_reg, disp, RAX);
                break;
            case TY_F32: a.movss_mx(base_reg, disp, XMM0); break;
            case TY_F64: case TY_F80: a.movsd_mx(base_reg, disp, XMM0); break;
            case TY_STRUCT: case TY_UNION: case TY_I128: case TY_U128:
                if (t.size > 0) {
                    a.push(RDI); a.push(RSI); a.push(RCX);
                    a.mov_rr64(RSI, RAX);
                    a.lea(RDI, base_reg, disp, t.size ? t.size : 8);
                    a.mov_ri64(RCX, t.size);
                    a.rep_movsb();
                    a.pop(RCX); a.pop(RSI); a.pop(RDI);
                }
                break;
            default: break;
        }
    }
    __device__ __forceinline__ void emit_store(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0) {
        uint8_t tk = env->types[tid].kind;
        if (tk == TY_I64 || tk == TY_U64 || tk == TY_PTR) { if (seg) a.set_next_seg(seg); a.mov_mr64(base_reg, disp, RAX); return; }
        if (tk == TY_I32 || tk == TY_U32) { if (seg) a.set_next_seg(seg); a.mov_mr32(base_reg, disp, RAX); return; }
        emit_store_slow(tid, base_reg, disp, seg);
    }

    // Extract bitfield after loading storage unit into RAX
    __device__ __noinline__ void emit_bitfield_extract(uint32_t tid, uint8_t bit_off, uint8_t bit_width) {
        if (bit_width == 0 || bit_width >= 64) return;
        const TypeRec& t = env->types[tid];
        if (t.is_unsigned || t.kind == TY_BOOL) {
            if (bit_off > 0) a.shr_i64(RAX, bit_off);
            uint64_t mask = (1ULL << bit_width) - 1ULL;
            a.mov_ri64(RCX, mask);
            a.and_rr64(RAX, RCX);
        } else {
            uint8_t shl_amt = (uint8_t)(64 - (bit_off + bit_width));
            uint8_t shr_amt = (uint8_t)(64 - bit_width);
            if (shl_amt > 0) a.shl_i64(RAX, shl_amt);
            if (shr_amt > 0) a.sar_i64(RAX, shr_amt);
        }
    }

    // Store RAX into bitfield at [dst_reg] (uses R11 for dst addr; clobbers RCX, RDX, R10, R11)
    __device__ __noinline__ void emit_bitfield_store(uint32_t tid, uint8_t dst_reg, uint8_t bit_off, uint8_t bit_width, uint8_t seg = 0) {
        a.mov_rr64(R11, dst_reg);     // preserve dst address in R11!
        uint64_t mask = (bit_width >= 64) ? ~0ULL : ((1ULL << bit_width) - 1ULL);
        a.mov_ri64(RCX, mask);
        a.and_rr64(RAX, RCX);         // val & mask
        a.mov_rr64(R10, RAX);         // save masked value
        if (bit_off > 0) a.shl_i64(R10, bit_off);
        // Load existing storage unit into RDX
        a.push(RAX);
        emit_load(tid, R11, 0, seg);
        a.mov_rr64(RDX, RAX);
        a.pop(RAX);
        uint64_t clear_mask = ~(mask << bit_off);
        a.mov_ri64(RCX, clear_mask);
        a.and_rr64(RDX, RCX);
        a.or_rr64(RDX, R10);
        a.push(RAX);
        a.mov_rr64(RAX, RDX);
        uint32_t raw_tid = (env->types[tid].kind == TY_BOOL) ? TID_U8 : tid;
        emit_store(raw_tid, R11, 0, seg);
        a.pop(RAX);
        // Sign-extend return value if signed bitfield
        if (!env->types[tid].is_unsigned && env->types[tid].kind != TY_BOOL && bit_width < 64) {
            uint8_t sh = (uint8_t)(64 - bit_width);
            a.shl_i64(RAX, sh);
            a.sar_i64(RAX, sh);
        }
    }

    // Type conversion: convert value currently in RAX / XMM0 from `from_tid` to `to_tid`
    __device__ __forceinline__ void emit_cast(uint32_t from_tid, uint32_t to_tid) {
        if (from_tid == to_tid) return;
        uint8_t tk = env->types[to_tid].kind;
        if (tk == TY_VOID) return;
        if (tk == TY_I64 || tk == TY_U64 || tk == TY_PTR) {
            uint8_t fk = env->types[from_tid].kind;
            if ((fk >= TY_BOOL && fk <= TY_U64) || fk == TY_PTR || fk == TY_ENUM) return;
        }
        emit_cast_slow(from_tid, to_tid);
    }
    __device__ __noinline__ void emit_cast_slow(uint32_t from_tid, uint32_t to_tid) {
        if (from_tid == to_tid) return;
        const TypeRec& f = env->types[from_tid];
        const TypeRec& t = env->types[to_tid];
        if (t.kind == TY_VOID) return;
        bool f128 = (f.kind == TY_I128 || f.kind == TY_U128);
        bool t128 = (t.kind == TY_I128 || t.kind == TY_U128);
        if (f128 && t128) return;
        if (t128 && !f128) {
            emit_cast(from_tid, (t.kind == TY_U128) ? TID_U64 : TID_I64);
            int32_t s = alloc_stack(16, 16);
            a.mov_mr64(RBP, s, RAX);
            if (t.kind == TY_U128) { a.xor_rr32(RCX, RCX); a.mov_mr64(RBP, s + 8, RCX); }
            else { a.cqo(); a.mov_mr64(RBP, s + 8, RDX); }
            a.lea(RAX, RBP, s, 16);
            return;
        }
        if (f128 && !t128) {
            if (t.kind == TY_BOOL) {
                a.mov_rm64(RCX, RAX, 8);
                a.mov_rm64(RAX, RAX, 0);
                a.or_rr64(RAX, RCX);
                a.test_rr64(RAX, RAX);
                a.setcc(CC_NE, RAX);
                return;
            }
            a.mov_rm64(RAX, RAX, 0);
            emit_cast(TID_U64, to_tid);
            return;
        }
        if (ty_is_agg(t) || t.kind == TY_ARRAY) return;

        bool ff = ty_is_float(f);
        bool tf = ty_is_float(t);

        if (t.kind == TY_BOOL) {
            if (ff) {
                a.pxor_xx(XMM1, XMM1);
                if (f.kind == TY_F32) a.ucomiss(XMM0, XMM1);
                else a.ucomisd(XMM0, XMM1);
                a.setcc(CC_NE, RAX);
                // NaN is truthy (PF=1)
                a.setcc(CC_P, RCX);
                a.or_rr64(RAX, RCX);
            } else {
                a.test_rr64(RAX, RAX);
                a.setcc(CC_NE, RAX);
            }
            return;
        }

        if (!ff && !tf) {
            // Integer/Ptr -> Integer/Ptr
            switch (t.kind) {
                case TY_I8:  a.movsx_rr8(RAX, RAX); break;
                case TY_U8:  a.movzx_rr8(RAX, RAX); break;
                case TY_I16: a.movsx_rr16(RAX, RAX); break;
                case TY_U16: a.movzx_rr16(RAX, RAX); break;
                case TY_I32:
                    if (t.is_unsigned) a.mov_rr32(RAX, RAX);
                    else a.movsxd_rr(RAX, RAX);
                    break;
                case TY_ENUM:
                    if (t.size == 1) { if (t.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
                    else if (t.size == 2) { if (t.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
                    else if (t.size == 8) { /* already 64-bit */ }
                    else { if (t.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
                    break;
                case TY_U32: a.mov_rr32(RAX, RAX); break;
                case TY_I64: case TY_U64: case TY_PTR:
                    // Values in RAX are already properly sign/zero extended when loaded/computed!
                    break;
                default: break;
            }
            return;
        }

        if (!ff && tf) {
            // Integer -> Float/Double
            if (f.kind == TY_U64) {
                // Unsigned 64-bit -> double/float (handle high bit >= 2^63!)
                a.test_rr64(RAX, RAX);
                uint32_t j_neg = a.jcc_rel32(CC_S);
                if (t.kind == TY_F32) a.cvtsi2ss64(XMM0, RAX);
                else a.cvtsi2sd64(XMM0, RAX);
                uint32_t j_done = a.jmp_rel32();
                a.patch_branch(j_neg, a.pos);
                a.mov_rr64(RCX, RAX);
                a.shr_i64(RAX, 1);
                a.and_ri64(RCX, 1);
                a.or_rr64(RAX, RCX);
                if (t.kind == TY_F32) { a.cvtsi2ss64(XMM0, RAX); a.addss(XMM0, XMM0); }
                else { a.cvtsi2sd64(XMM0, RAX); a.addsd(XMM0, XMM0); }
                a.patch_branch(j_done, a.pos);
            } else {
                if (t.kind == TY_F32) a.cvtsi2ss64(XMM0, RAX);
                else a.cvtsi2sd64(XMM0, RAX);
            }
            return;
        }

        if (ff && !tf) {
            // Float/Double -> Integer
            if (t.kind == TY_U64) {
                // Handle values >= 2^63 cleanly
                if (f.kind == TY_F32) { a.cvtss2sd(XMM0, XMM0); }
                // 2^63 as double = 0x43E0000000000000ULL
                a.mov_ri64(RCX, 0x43E0000000000000ULL);
                a.movq_xr(XMM1, RCX);
                a.ucomisd(XMM0, XMM1);
                uint32_t j_big = a.jcc_rel32(CC_AE);
                a.cvttsd2si64(RAX, XMM0);
                uint32_t j_end = a.jmp_rel32();
                a.patch_branch(j_big, a.pos);
                a.subsd(XMM0, XMM1);
                a.cvttsd2si64(RAX, XMM0);
                a.mov_ri64(RCX, 0x8000000000000000ULL);
                a.xor_rr64(RAX, RCX);
                a.patch_branch(j_end, a.pos);
            } else {
                if (f.kind == TY_F32) a.cvttss2si64(RAX, XMM0);
                else a.cvttsd2si64(RAX, XMM0);
                emit_cast(TID_I64, to_tid);
            }
            return;
        }

        // Float <-> Double
        if (f.kind == TY_F32 && (t.kind == TY_F64 || t.kind == TY_F80)) a.cvtss2sd(XMM0, XMM0);
        else if ((f.kind == TY_F64 || f.kind == TY_F80) && t.kind == TY_F32) a.cvtsd2ss(XMM0, XMM0);
    }

    // Emit test against 0 and jump if zero (or non-zero)
    __device__ __noinline__ uint32_t emit_branch_cond_slow(uint32_t tid, bool jump_if_zero) {
        if (ty_is_float(env->types[tid])) {
            a.pxor_xx(XMM1, XMM1);
            if (env->types[tid].kind == TY_F32) a.ucomiss(XMM0, XMM1);
            else a.ucomisd(XMM0, XMM1);
            // Note: NaN sets PF=1, ZF=1! For C99, NaN is truthy (non-zero).
            if (jump_if_zero) {
                uint32_t j_nan = a.jcc_rel32(CC_P); // NaN -> do NOT jump (fall through to true!)
                uint32_t j_z   = a.jcc_rel32(CC_E);
                a.patch_branch(j_nan, a.pos);
                return j_z;
            } else {
                // jump if non-zero (NE or P)
                a.setcc(CC_NE, RAX);
                a.setcc(CC_P, RCX);
                a.or_rr64(RAX, RCX);
                a.test_rr64(RAX, RAX);
                return a.jcc_rel32(CC_NE);
            }
        }
        if (env->types[tid].kind == TY_I128 || env->types[tid].kind == TY_U128) {
            a.mov_rm64(RCX, RAX, 8);
            a.mov_rm64(RAX, RAX, 0);
            a.or_rr64(RAX, RCX);
        }
        a.test_rr64(RAX, RAX);
        return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
    }
    __device__ __forceinline__ uint32_t emit_branch_cond(uint32_t tid, bool jump_if_zero) {
        const TypeRec& t = env->types[tid];
        if (!ty_is_float(t) && t.kind != TY_I128 && t.kind != TY_U128) {
            a.test_rr64(RAX, RAX);
            return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
        }
        return emit_branch_cond_slow(tid, jump_if_zero);
    }

    // Emit symbol address into `dst_reg` (PIE-safe GOTPCREL for userspace, direct PC32 under -mcmodel=kernel/-fno-PIE!)
    __device__ __noinline__ void emit_sym_addr(uint8_t dst_reg, uint32_t sid) {
        const SymRec& s = env->syms[sid];
        if (is_kernel_model()) {
            // -mcmodel=kernel: sign-extended 32-bit absolute virtual address (`movq $sym, %dst`, R_X86_64_32S)!
            // Required by early boot (.head.text __startup_64) where RIP is physical while _text/_end are virtual!
            a.mov_sym_32s(dst_reg, sid);
        } else if ((env->compile_flags & CF_TARGET_WIN64) || s.linkage == LINK_STATIC || (s.is_defined && s.section != SEC_UNDEF)) {
            // Local/defined symbol in this TU -> direct RIP-relative LEA (R_X86_64_PC32)!
            a.lea_rip_reloc(dst_reg, sid, 0, REL_SYM);
        } else {
            // External symbol (e.g., stdout, errno, malloc, external globals) -> PIE-safe GOT load!
            a.mov_rip_got(dst_reg, sid);
        }
    }

    // Emit double/float constant into XMM0 via immediate register transfer (zero .rodata bloat!)
    __device__ __noinline__ void emit_float_imm(uint64_t dbl_bits, bool is_f32) {
        if (is_f32) {
            double dv; memcpy(&dv, &dbl_bits, 8);
            float fv = (float)dv;
            uint32_t fb; memcpy(&fb, &fv, 4);
            a.mov_ri32(RAX, fb);
            a.movd_xr(XMM0, RAX);
        } else {
            a.mov_ri64(RAX, dbl_bits);
            a.movq_xr(XMM0, RAX);
        }
    }

    // Helper: detect if [es, ee) is a direct global symbol reference (+ optional struct fields / array index / const offset!)
    __device__ __noinline__ bool try_extract_global_sym_expr(
        uint32_t es, uint32_t ee, bool allow_deref, uint32_t& out_sid, int64_t& out_add)
    {
        uint32_t p = es, e = ee;
        out_add = 0;
        if (p >= e) return false;

        // Peel trailing `[const_idx]` or `+ const` / `- const` BEFORE peeling outer parens/casts!
        // Handles `&((const char *)boot_cpu_data.x86_capability)[bit >> 3]` cleanly!
        bool had_outer_amp = false;
        while (p < e && cur.kinds[p] == TK_LPAREN && e > p + 1 && cur.kinds[e - 1] == TK_RPAREN) {
            int d = 0; bool encloses = true;
            for (uint32_t k = p; k < e - 1; k++) {
                if (cur.kinds[k] == TK_LPAREN) d++;
                else if (cur.kinds[k] == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
            }
            if (encloses) { p++; e--; } else break;
        }
        if (p < e && cur.kinds[p] == TK_AMP) { had_outer_amp = true; p++; }

        // Check trailing `[const_expr]` at end of [p, e)
        int64_t trail_brack_idx = 0;
        bool has_trail_brack = false;
        if (had_outer_amp && e > p + 2 && cur.kinds[e - 1] == TK_RBRACK) {
            int bd = 1;
            uint32_t lb = e - 2;
            while (lb > p && bd > 0) {
                if (cur.kinds[lb] == TK_RBRACK) bd++;
                else if (cur.kinds[lb] == TK_LBRACK) { bd--; if (bd == 0) break; }
                lb--;
            }
            if (bd == 0 && cur.kinds[lb] == TK_LBRACK && is_range_pure_const(lb + 1, e - 1, trail_brack_idx)) {
                has_trail_brack = true;
                e = lb;
            }
        }

        // Peel leading parens, `*`, `&`, and type casts `(const char *)`
        uint32_t cast_elem_sz = 0;
        bool stripped = true;
        while (stripped && p < e) {
            stripped = false;
            while (p < e && cur.kinds[p] == TK_LPAREN && e > p + 1 && cur.kinds[e - 1] == TK_RPAREN) {
                int d = 0; bool encloses = true;
                for (uint32_t k = p; k < e - 1; k++) {
                    if (cur.kinds[k] == TK_LPAREN) d++;
                    else if (cur.kinds[k] == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
                }
                if (encloses) { p++; e--; stripped = true; } else break;
            }
            if ((allow_deref || had_outer_amp) && p < e && cur.kinds[p] == TK_STAR) { p++; stripped = true; continue; }
            if (p < e && cur.kinds[p] == TK_AMP) { had_outer_amp = true; p++; stripped = true; continue; }
            if (p < e && cur.kinds[p] == TK_LPAREN) {
                TokCursor pr{cur.ts, p + 1, e, cur.dscr};
                LocalTypedefTable lt = get_ltabs();
                if (is_type_start(pr, *env, &lt)) {
                    uint32_t ctid = parse_type_name(pr, *env, 0, &lt);
                    if (pr.match(TK_RPAREN) && pr.pos < e) {
                        if (cast_elem_sz == 0 && env->types[ctid].kind == TY_PTR) {
                            cast_elem_sz = env->types[env->types[ctid].base].size;
                            if (cast_elem_sz == 0) cast_elem_sz = 1;
                        }
                        p = pr.pos;
                        stripped = true;
                        continue;
                    }
                }
            }
        }

        if (p < e && cur.kinds[p] == TK_IDENT) {
            uint64_t h = cur.vals[p];
            const char* nm = cur.src + cur.offs[p];
            uint32_t nl = cur.lens[p];
            int32_t li = find_local(h, nm, nl);
            int32_t sid = -1;
            bool from_known_ptr = false;
            if (li >= 0) {
                if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 2) {
                    // Known compile-time global symbol + offset (e.g. inlined param or local ptr init)!
                    sid = sc->locals[li].known_sym_id;
                    out_add += sc->locals[li].enum_val;
                    from_known_ptr = true;
                } else if (sc->locals[li].kind == 1) {
                    sid = sc->locals[li].rbp_off;
                } else {
                    return false;
                }
            } else {
                sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
            }
            if (sid >= 0 && (env->syms[sid].kind == SYM_VAR || env->syms[sid].kind == SYM_FUNC)) {
                uint32_t ctid = env->syms[sid].type_id;
                p++;
                // Follow `.field` and `[const_idx]`!
                while (p < e) {
                    if (cur.kinds[p] == TK_DOT && p + 1 < e && cur.kinds[p + 1] == TK_IDENT) {
                        FieldRec f{}; uint32_t ex = 0;
                        if (tu_find_field(*env, cur.src, ctid, cur.vals[p + 1], cur.src + cur.offs[p + 1], cur.lens[p + 1], f, ex)) {
                            out_add += (int64_t)(f.offset + ex);
                            ctid = f.type_id;
                        }
                        p += 2;
                    } else if (cur.kinds[p] == TK_LBRACK) {
                        uint32_t rb = p + 1; int bd = 1;
                        while (rb < e && bd > 0) { if (cur.kinds[rb] == TK_LBRACK) bd++; else if (cur.kinds[rb] == TK_RBRACK) bd--; rb++; }
                        int64_t bidx = 0;
                        if (bd == 0 && is_range_pure_const(p + 1, rb - 1, bidx)) {
                            uint32_t esz = (env->types[ctid].kind == TY_ARRAY || env->types[ctid].kind == TY_PTR) ? env->types[env->types[ctid].base].size : 1;
                            if (env->types[ctid].kind == TY_ARRAY || env->types[ctid].kind == TY_PTR) ctid = env->types[ctid].base;
                            out_add += bidx * (int64_t)(esz ? esz : 1);
                            p = rb;
                        } else return false;
                    } else break;
                }
                if (has_trail_brack) {
                    uint32_t esz = cast_elem_sz ? cast_elem_sz :
                                   ((env->types[ctid].kind == TY_ARRAY || env->types[ctid].kind == TY_PTR) ? env->types[env->types[ctid].base].size : 1);
                    out_add += trail_brack_idx * (int64_t)(esz ? esz : 1);
                }
                bool ok_addr = allow_deref || had_outer_amp || from_known_ptr ||
                               env->syms[sid].kind == SYM_FUNC ||
                               (ctid < env->max_types && env->types[ctid].kind == TY_ARRAY);
                if (!ok_addr) return false;
                if (p == e) { out_sid = (uint32_t)sid; return true; }
                if (p + 1 < e && (cur.kinds[p] == TK_PLUS || cur.kinds[p] == TK_MINUS)) {
                    int64_t delta = 0;
                    if (is_range_pure_const(p + 1, e, delta)) {
                        out_sid = (uint32_t)sid;
                        out_add += (cur.kinds[p] == TK_MINUS) ? -delta : delta;
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // Outlined cold inliner for `is_inline_asm == 1` & `is_inline_asm == 4` (keeps gen_call tiny & low-stack!)
    __device__ __noinline__ bool try_gen_call_inline(int32_t direct_sym, int depth, ExprVal& out_val) {
        if constexpr (ENABLE_INLINE_ASM) {
            uint32_t hbs_raw = env->syms[direct_sym].body_start & 0x7FFFFFFFu;
            const TokenStreamSoA* hts = (env->syms[direct_sym].body_start & 0x80000000u)
                                        ? pch_ts : (wave_ts ? wave_ts : cur.ts);
            if (env->syms[direct_sym].type_id < env->max_types &&
                hts && hbs_raw < env->syms[direct_sym].body_end &&
                env->syms[direct_sym].body_end < hts->total_tokens) {
                const SymRec& hs = env->syms[direct_sym];
                const TypeRec& hft = env->types[hs.type_id];
                uint32_t nparams = (hft.kind == TY_FUNC) ? hft.members_count : 0;
                uint32_t arg_s[16], arg_e[16];
                int nargs = 0;
                uint32_t save_call_pos = cur.pos;
                cur.match(TK_LPAREN);
                while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) {
                    uint32_t as = cur.pos;
                    int pd = 0, bd = 0;
                    while (cur.pos < cur.end) {
                        uint8_t tk = cur.kind();
                        if (tk == TK_LPAREN) pd++;
                        else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                        else if (tk == TK_LBRACE) bd++;
                        else if (tk == TK_RBRACE) { if (bd > 0) bd--; }
                        else if (tk == TK_COMMA && pd == 0 && bd == 0) break;
                        cur.pos++;
                    }
                    if (nargs < 16) { arg_s[nargs] = as; arg_e[nargs] = cur.pos; nargs++; }
                    if (!cur.match(TK_COMMA)) break;
                }
                cur.match(TK_RPAREN);

                // For `is_inline_asm == 4`, ONLY inline at depth 0 if an argument ACTUALLY tested in `if(...)`
                // (`if_param_mask` stored in `hs.val`) is a known compile-time constant!
                bool do_inline = (hs.is_inline_asm == 1);
                bool callee_in_pch = (hs.body_start & 0x80000000u) != 0;
                uint32_t bs_raw = hs.body_start & 0x7FFFFFFFu;
                uint32_t callee_toks = (hs.body_end > bs_raw) ? (hs.body_end - bs_raw) : 0u;
                uint32_t need_ir = callee_toks * 6u + 384u;
                if (!do_inline && hs.is_inline_asm == 4 && inline_depth == 0 && nargs <= 16 &&
                    a.pos + need_ir < a.cap) {
                    uint32_t pmask = (hs.val != 0) ? (uint32_t)hs.val : 0xFFu;
                    for (uint32_t i = 0; i < nparams && (int)i < nargs && i < 16; i++) {
                        if (i < 8u && !(pmask & (1u << i))) continue;
                        int64_t dummy_cv = 0;
                        if (arg_s[i] < arg_e[i] && is_range_const_bool(arg_s[i], arg_e[i], dummy_cv)) {
                            do_inline = true;
                            break;
                        }
                    }
                }
                if (!do_inline) {
                    cur.pos = save_call_pos;
                    return false;
                }
                uint64_t pt_inl0 = (prof && inline_depth == 0) ? clock64() : 0ULL;
                if (prof) {
                    if (hs.is_inline_asm == 1) prof->cnt_inl1++;
                    else prof->cnt_inl4++;
                    prof->toks_inl += callee_toks;
                }
                uint8_t  pknown[16];
                int32_t  pksym[16];
                int64_t  pcval[16];
                int32_t  pslot[16];
                uint32_t ptids[16];
                TokCursor saved_caller = cur;
                for (uint32_t i = 0; i < nparams && i < 16 && (hft.members_start + i) < env->max_params; i++) {
                    const FuncParamRec& pr = env->params[hft.members_start + i];
                    ptids[i] = pr.type_id;
                    const TypeRec& pt = env->types[pr.type_id];
                    pslot[i] = alloc_stack(pt.size ? pt.size : 8, pt.align ? pt.align : 8);
                    pknown[i] = 0; pksym[i] = -1; pcval[i] = 0;
                    if ((int)i < nargs && arg_s[i] < arg_e[i]) {
                        int64_t cv = 0;
                        uint32_t gsid = 0; int64_t gadd = 0;
                        if (!ty_is_agg(pt) && is_range_const_bool(arg_s[i], arg_e[i], cv)) {
                            a.mov_ri64(RAX, (uint64_t)cv);
                            emit_store(pr.type_id, RBP, pslot[i]);
                            pknown[i] = 1;
                            pcval[i] = cv;
                        } else if (!ty_is_agg(pt) && try_extract_global_sym_expr(arg_s[i], arg_e[i], false, gsid, gadd)) {
                            emit_sym_addr(RAX, gsid);
                            if (gadd != 0) a.add_ri64(RAX, (int32_t)gadd);
                            emit_store(pr.type_id, RBP, pslot[i]);
                            pknown[i] = 2;
                            pksym[i] = (int32_t)gsid;
                            pcval[i] = gadd;
                        } else {
                            cur.pos = arg_s[i]; cur.end = arg_e[i];
                            ExprVal av = gen_assign(depth + 1);
                            uint32_t dt = ty_decay(*env, av.type_id);
                            if (!ty_is_agg(pt)) emit_cast(dt, pr.type_id);
                            emit_store(pr.type_id, RBP, pslot[i]);
                        }
                    }
                }

                push_scope();
                for (uint32_t i = 0; i < nparams && i < 16 && (hft.members_start + i) < env->max_params; i++) {
                    const FuncParamRec& pr = env->params[hft.members_start + i];
                    if (pr.name_len > 0) {
                        add_local(pr.name_hash, pr.name_off, pr.name_len, ptids[i], pslot[i], 0, pcval[i], pknown[i], pksym[i]);
                    }
                }
                uint32_t saved_ret_tid = ret_tid;
                uint32_t saved_ret_base = num_rets;
                uint32_t saved_fn_lbase = fn_local_base;
                uint32_t saved_inline_id = cur_inline_id;
                int32_t  saved_sret = sret_rbp_off;
                bool     saved_term = stmt_terminated;
                ret_tid = hft.base;
                fn_local_base = num_locals;
                cur_inline_id = ++inline_seq;
                sret_rbp_off = 0;
                const TypeRec& inl_rt = env->types[hft.base];
                bool inl_is_agg = (ty_is_agg(inl_rt) && inl_rt.size > 0);
                int32_t inl_ret_slot = 0;
                SysvClass inl_rc{};
                if (inl_is_agg) {
                    inl_ret_slot = alloc_stack(inl_rt.size, inl_rt.align);
                    inl_rc = classify_sysv_agg(*env, hft.base);
                    if (inl_rc.n_eightbytes == 0) {
                        int32_t sret_ptr_slot = alloc_stack(8, 8);
                        a.lea(RAX, RBP, inl_ret_slot, inl_rt.size);
                        a.mov_mr64(RBP, sret_ptr_slot, RAX);
                        sret_rbp_off = sret_ptr_slot;
                    }
                }
                inline_depth++;

                if (callee_in_pch && pch_ts) {
                    cur = TokCursor{pch_ts, bs_raw, hs.body_end + 1, cur.dscr};
                } else if (!callee_in_pch && wave_ts) {
                    cur = TokCursor{wave_ts, bs_raw, hs.body_end + 1, cur.dscr};
                } else {
                    cur.pos = bs_raw;
                    cur.end = hs.body_end + 1;
                }
                const_memo_epoch++;
                const_local_gen++;
                gen_stmt(depth + 1);
                const_memo_epoch++;
                const_local_gen++;

                inline_depth--;
                uint32_t inline_end = a.pos;
                for (uint32_t ri = saved_ret_base; ri < num_rets; ri++) {
                    a.patch_branch(sc->ret_patches[ri], inline_end);
                }
                if (inl_is_agg) {
                    if (inl_rc.n_eightbytes > 0) {
                        int gp_r = 0, fp_r = 0;
                        if (inl_rc.lo == SYSV_INT) { a.mov_mr64(RBP, inl_ret_slot, gp_r == 0 ? RAX : RDX); gp_r++; }
                        else if (inl_rc.lo == SYSV_SSE) { a.movsd_mx(RBP, inl_ret_slot, (uint8_t)fp_r++); }
                        if (inl_rc.n_eightbytes == 2) {
                            if (inl_rc.hi == SYSV_INT) { a.mov_mr64(RBP, inl_ret_slot + 8, gp_r == 0 ? RAX : RDX); gp_r++; }
                            else if (inl_rc.hi == SYSV_SSE) { a.movsd_mx(RBP, inl_ret_slot + 8, (uint8_t)fp_r++); }
                        }
                    }
                    a.lea(RAX, RBP, inl_ret_slot, inl_rt.size);
                }
                num_rets = saved_ret_base;
                ret_tid = saved_ret_tid;
                fn_local_base = saved_fn_lbase;
                cur_inline_id = saved_inline_id;
                sret_rbp_off = saved_sret;
                stmt_terminated = saved_term;
                pop_scope(false, !inl_is_agg);
                cur = saved_caller;
                if (prof && inline_depth == 0) prof->clk_inline += (clock64() - pt_inl0);
                out_val = {hft.base, false, 0, 0};
                return true;
            }
        }
        return false;
    }

    // ---- Expression Parser & Codegen (Precedence Climbing!) ----
    // Emit function call! `fn_val` has either callee function type or fn-ptr type;
    // If `direct_sym >= 0`, emit direct `call sym@PLT`, else callee addr is pushed on stack!
    __device__ __noinline__ ExprVal gen_call(uint32_t fn_tid, int32_t direct_sym, int depth) {
        // Skip calls to empty `[static inline] void foo(...) {}` (`is_inline_asm == 3`) when args have no side effects!
        // Prevents references to undefined linker symbols like `__retpoline_sites` / `__cfi_sites` passed to disabled stubs!
        if (direct_sym >= 0 && (uint32_t)direct_sym < env->num_syms &&
            env->syms[direct_sym].is_inline_asm == 3 && cur.kind() == TK_LPAREN) {
            uint32_t lp = cur.pos;
            uint32_t rp = 0;
            {
                int pd = 1; uint32_t q = lp + 1;
                while (q < cur.end && pd > 0) {
                    if (cur.kinds[q] == TK_LPAREN) pd++;
                    else if (cur.kinds[q] == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
                    q++;
                }
            }
            if (rp > lp) {
                bool pure_args = true;
                for (uint32_t ap = lp + 1; ap < rp; ap++) {
                    uint8_t ak = cur.kinds[ap];
                    if (ak == TK_INC || ak == TK_DEC || ak == TK_ASM || ak == TK_LBRACE ||
                        (ak >= TK_ASSIGN && ak <= TK_OR_ASSIGN)) { pure_args = false; break; }
                    if (ak == TK_IDENT && ap + 1 < rp && cur.kinds[ap + 1] == TK_LPAREN) {
                        int32_t asid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[ap], cur.src + cur.offs[ap], cur.lens[ap]);
                        if (asid < 0 || (env->syms[asid].is_inline_asm != 2 && env->syms[asid].is_inline_asm != 3)) { pure_args = false; break; }
                    }
                }
                if (pure_args) {
                    cur.pos = rp + 1;
                    return {TID_VOID, false, 0, 0};
                }
            }
        }
        // Outlined GPU-side constant/symbol-propagating inlining for `is_inline_asm == 1` & `is_inline_asm == 4`!
        if constexpr (ENABLE_INLINE_ASM) {
            if (direct_sym >= 0 && (uint32_t)direct_sym < env->num_syms &&
                direct_sym != (int32_t)func_sym_id &&
                (env->syms[direct_sym].is_inline_asm == 1 || env->syms[direct_sym].is_inline_asm == 4) &&
                inline_depth < 8 && depth < 112) {
                ExprVal inl_res{};
                if (try_gen_call_inline(direct_sym, depth, inl_res)) return inl_res;
            }
        }
        const TypeRec& ft = env->types[fn_tid];
        uint32_t rtid = (ft.kind == TY_FUNC) ? ft.base : TID_I32;
        bool is_var = (ft.kind == TY_FUNC && ft.is_variadic != 0);
        uint32_t nparams = (ft.kind == TY_FUNC) ? ft.members_count : 0;

        bool ret_mem = (ty_is_agg(env->types[rtid]) && classify_sysv_agg(*env, rtid).n_eightbytes == 0 && env->types[rtid].size > 0);
        int32_t ret_slot = 0;
        if (ty_is_agg(env->types[rtid]) && env->types[rtid].size > 0) {
            ret_slot = alloc_stack(env->types[rtid].size, env->types[rtid].align);
        }

        // Parse and evaluate arguments right-to-left? No, evaluate left-to-right into temp stack slots
        // so nested calls inside arguments NEVER collide!
        static constexpr int MAX_CALL_ARGS = 32;
        struct ArgSlot {
            uint32_t tid;
            int32_t  rbp_off;
            uint8_t  cls_lo, cls_hi, n_eb; // for structs <= 16B
            bool     is_agg_mem;
        };
        ArgSlot args[MAX_CALL_ARGS];
        int nargs = 0;
        int32_t f_before_args = frame_used;
        bool any_arg_expr_alloc = false;

        cur.match(TK_LPAREN);
        while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) {
            uint32_t arg_before = cur.pos;
            int32_t f_pre_arg = frame_used;
            ExprVal av;
            uint8_t ak0 = cur.kind();
            uint8_t ak1 = cur.kind(1);
            bool arg_fast = false;
            if (ak1 == TK_COMMA || ak1 == TK_RPAREN) {
                if (ak0 == TK_INT) {
                    uint64_t val = cur.tok_val();
                    a.mov_ri64(RAX, val);
                    av = {int_lit_type(val, cur.tok_flags()), false, 0, 0};
                    cur.pos++; arg_fast = true;
                } else if (ak0 == TK_CHAR) {
                    a.mov_ri64(RAX, cur.tok_val());
                    av = {TID_I32, false, 0, 0};
                    cur.pos++; arg_fast = true;
                } else if (ak0 == TK_STR) {
                    uint32_t slen = 0;
                    uint32_t roff = emit_string_to_rodata(cur, *env, slen);
                    a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
                    av = {tu_make_array(*env, TID_I8, slen, true), true, 0, 0};
                    arg_fast = true;
                } else if (ak0 == TK_IDENT) {
                    int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                    if (li >= 0) {
                        const LocalVar& lv = sc->locals[li];
                        if (lv.kind == 3) {
                            a.mov_ri64(RAX, (uint64_t)lv.enum_val);
                            av = {lv.type_id ? lv.type_id : TID_I32, false, 0, 0};
                            cur.pos++; arg_fast = true;
                        } else if (lv.kind == 0) {
                            const TypeRec& lt = env->types[lv.type_id];
                            if (!ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                                lt.kind != TY_I128 && lt.kind != TY_U128 && lt.kind != TY_VOID && lt.kind != TY_FUNC) {
                                emit_load(lv.type_id, RBP, lv.rbp_off);
                                av = {lv.type_id, true, 0, 0};
                                cur.pos++; arg_fast = true;
                            }
                        }
                    }
                }
            }
            if (!arg_fast) av = gen_assign(depth + 1);
            if (frame_used != f_pre_arg) any_arg_expr_alloc = true;
            uint32_t atid = ty_decay(*env, av.type_id);

            // Convert argument to parameter type (or default argument promotions for variadics!)
            if (nargs < (int)nparams) {
                uint32_t ptid = env->params[ft.members_start + nargs].type_id;
                if (!ty_is_agg(env->types[ptid]) || env->types[ptid].kind == TY_I128 || env->types[ptid].kind == TY_U128) {
                    emit_cast(atid, ptid);
                    atid = ptid;
                }
            } else {
                // Default argument promotions (C99 §6.5.2.2): float -> double, small ints -> int
                if (env->types[atid].kind == TY_F32) { emit_cast(atid, TID_F64); atid = TID_F64; }
                else if (ty_is_int(env->types[atid]) && env->types[atid].size < 4) {
                    uint32_t p = ty_int_promote(*env, atid);
                    emit_cast(atid, p);
                    atid = p;
                }
            }

            if (nargs < MAX_CALL_ARGS) {
                ArgSlot& as = args[nargs++];
                as.tid = atid;
                as.cls_lo = as.cls_hi = as.n_eb = 0;
                as.is_agg_mem = false;
                if (ty_is_agg(env->types[atid])) {
                    uint32_t sz = env->types[atid].size;
                    as.rbp_off = alloc_stack(sz ? sz : 8, win64() ? 16 : 8);
                    emit_store(atid, RBP, as.rbp_off);
                    SysvClass sc_cls = classify_sysv_agg(*env, atid);
                    as.cls_lo = sc_cls.lo; as.cls_hi = sc_cls.hi; as.n_eb = sc_cls.n_eightbytes;
                    as.is_agg_mem = (sc_cls.n_eightbytes == 0 && sz > 0);
                } else {
                    as.rbp_off = alloc_stack(8, 8);
                    if (ty_is_float(env->types[atid])) {
                        if (env->types[atid].kind == TY_F32) a.movss_mx(RBP, as.rbp_off, XMM0);
                        else a.movsd_mx(RBP, as.rbp_off, XMM0);
                    } else {
                        a.mov_mr64(RBP, as.rbp_off, RAX);
                    }
                }
            }
            if (!cur.match(TK_COMMA)) break;
            if (cur.pos == arg_before) break;
        }
        cur.match(TK_RPAREN);

        // Save indirect callee function pointer if not direct call
        int32_t fn_ptr_slot = 0;
        if (direct_sym < 0) {
            fn_ptr_slot = alloc_stack(8, 8);
            a.pop(RAX);
            a.mov_mr64(RBP, fn_ptr_slot, RAX);
        }

        static const uint8_t WIN_GP[4] = {RCX, RDX, R8, R9};
        // SysV AMD64 register assignment pass
        static const uint8_t GP_REGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
        int gp_idx = ret_mem ? 1 : 0;
        int fp_idx = 0;
        int stack_qwords = 0;
        bool on_stack[MAX_CALL_ARGS];

        for (int i = 0; i < nargs; i++) {
            if (win64()) {
                on_stack[i] = i + int(ret_mem) >= 4;
                if (on_stack[i]) stack_qwords++;
                continue;
            }
            on_stack[i] = false;
            const TypeRec& at = env->types[args[i].tid];
            if (ty_is_agg(at)) {
                if (args[i].is_agg_mem) {
                    on_stack[i] = true;
                    stack_qwords += (int)((at.size + 7) / 8);
                } else {
                    int need_gp = (args[i].cls_lo == SYSV_INT ? 1 : 0) + (args[i].n_eb == 2 && args[i].cls_hi == SYSV_INT ? 1 : 0);
                    int need_fp = (args[i].cls_lo == SYSV_SSE ? 1 : 0) + (args[i].n_eb == 2 && args[i].cls_hi == SYSV_SSE ? 1 : 0);
                    if (gp_idx + need_gp <= 6 && fp_idx + need_fp <= 8) {
                        gp_idx += need_gp;
                        fp_idx += need_fp;
                    } else {
                        on_stack[i] = true;
                        stack_qwords += (int)((at.size + 7) / 8);
                    }
                }
            } else if (ty_is_float(at)) {
                if (fp_idx < 8) fp_idx++;
                else { on_stack[i] = true; stack_qwords++; }
            } else {
                if (gp_idx < 6) gp_idx++;
                else { on_stack[i] = true; stack_qwords++; }
            }
        }

        // Dynamic 16-byte stack alignment + stack arg space!
        if (win64()) stack_qwords += 4;
        int32_t stack_bytes = ((stack_qwords * 8 + 15) & ~15);
        a.mov_rr64(R11, RSP);
        a.sub_ri64(RSP, 16);
        a.and_ri64(RSP, -16);
        a.mov_mr64(RSP, 0, R11); // saved original RSP at [rsp + stack_bytes]!
        if (stack_bytes > 0) a.sub_ri64(RSP, stack_bytes);

        // Populate stack arguments at [rsp + off]
        int32_t stk_off = win64() ? 32 : 0;
        for (int i = 0; i < nargs; i++) {
            if (!on_stack[i]) continue;
            if (win64()) {
                if (args[i].is_agg_mem) a.lea(RAX, RBP, args[i].rbp_off, env->types[args[i].tid].size);
                else a.mov_rm64(RAX, RBP, args[i].rbp_off);
                a.mov_mr64(RSP, stk_off, RAX);
                stk_off += 8;
                continue;
            }
            const TypeRec& at = env->types[args[i].tid];
            if (ty_is_agg(at)) {
                int nq = (int)((at.size + 7) / 8);
                for (int q = 0; q < nq; q++) {
                    a.mov_rm64(RAX, RBP, args[i].rbp_off + q * 8);
                    a.mov_mr64(RSP, stk_off + q * 8, RAX);
                }
                stk_off += nq * 8;
            } else {
                a.mov_rm64(RAX, RBP, args[i].rbp_off);
                a.mov_mr64(RSP, stk_off, RAX);
                stk_off += 8;
            }
        }

        // Populate register arguments
        gp_idx = 0;
        fp_idx = 0;
        if (ret_mem) {
            a.lea(win64() ? RCX : GP_REGS[gp_idx++], RBP, ret_slot, env->types[rtid].size ? env->types[rtid].size : 8);
        }
        for (int i = 0; i < nargs; i++) {
            if (on_stack[i]) continue;
            const TypeRec& at = env->types[args[i].tid];
            if (win64()) {
                uint8_t slot = uint8_t(i + int(ret_mem));
                if (args[i].is_agg_mem) a.lea(WIN_GP[slot], RBP, args[i].rbp_off, at.size);
                else a.mov_rm64(WIN_GP[slot], RBP, args[i].rbp_off);
                if (at.kind == TY_F32) a.movss_xm(slot, RBP, args[i].rbp_off);
                else if (ty_is_float(at)) a.movsd_xm(slot, RBP, args[i].rbp_off);
                continue;
            }
            if (ty_is_agg(at)) {
                if (args[i].cls_lo == SYSV_INT) a.mov_rm64(GP_REGS[gp_idx++], RBP, args[i].rbp_off);
                else if (args[i].cls_lo == SYSV_SSE) a.movsd_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off);
                if (args[i].n_eb == 2) {
                    if (args[i].cls_hi == SYSV_INT) a.mov_rm64(GP_REGS[gp_idx++], RBP, args[i].rbp_off + 8);
                    else if (args[i].cls_hi == SYSV_SSE) a.movsd_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off + 8);
                }
            } else if (ty_is_float(at)) {
                if (at.kind == TY_F32) a.movss_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off);
                else a.movsd_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off);
            } else {
                a.mov_rm64(GP_REGS[gp_idx++], RBP, args[i].rbp_off);
            }
        }

        // SysV AMD64 variadic rule: AL = number of XMM registers passed (0..8)
        if (!win64() && (is_var || nparams == 0)) {
            a.mov_ri32(RAX, (uint32_t)fp_idx);
        }

        if (direct_sym >= 0) {
            a.call_sym((uint32_t)direct_sym);
        } else {
            a.mov_rm64(R10, RBP, fn_ptr_slot);
            a.call_r64(R10);
        }

        // Restore original RSP!
        if (stack_bytes > 0) a.add_ri64(RSP, stack_bytes);
        a.mov_rm64(RSP, RSP, 0);
        // Reclaim dead call-argument & fn-ptr temp slots (cuts kernel stack frame sizes ~2-3x!)
        if (!any_arg_expr_alloc && frame_used > f_before_args) frame_used = f_before_args;

        // Handle struct return values (copy from rax:rdx / xmm0:xmm1 into ret_slot and return addr in RAX!)
        if (ty_is_agg(env->types[rtid]) && env->types[rtid].size > 0) {
            if (!ret_mem) {
                SysvClass rc = classify_sysv_agg(*env, rtid);
                int gp_r = 0, fp_r = 0;
                if (rc.lo == SYSV_INT) { a.mov_mr64(RBP, ret_slot, gp_r == 0 ? RAX : RDX); gp_r++; }
                else if (rc.lo == SYSV_SSE) { a.movsd_mx(RBP, ret_slot, (uint8_t)fp_r++); }
                if (rc.n_eightbytes == 2) {
                    if (rc.hi == SYSV_INT) { a.mov_mr64(RBP, ret_slot + 8, gp_r == 0 ? RAX : RDX); gp_r++; }
                    else if (rc.hi == SYSV_SSE) { a.movsd_mx(RBP, ret_slot + 8, (uint8_t)fp_r++); }
                }
            }
            a.lea(RAX, RBP, ret_slot, env->types[rtid].size ? env->types[rtid].size : 8);
        } else {
            // Normalize small return types (SysV allows upper bits of RAX to be garbage for <32b returns!)
            const TypeRec& rt = env->types[rtid];
            if (rt.kind == TY_I8) a.movsx_rr8(RAX, RAX);
            else if (rt.kind == TY_U8 || rt.kind == TY_BOOL) a.movzx_rr8(RAX, RAX);
            else if (rt.kind == TY_I16) a.movsx_rr16(RAX, RAX);
            else if (rt.kind == TY_U16) a.movzx_rr16(RAX, RAX);
            else if (rt.kind == TY_I32) a.movsxd_rr(RAX, RAX);
            else if (rt.kind == TY_ENUM) {
                if (rt.size == 1) { if (rt.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
                else if (rt.size == 2) { if (rt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
                else if (rt.size == 4) { if (rt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
            }
            else if (rt.kind == TY_U32) a.mov_rr32(RAX, RAX);
        }

        return {rtid, false, 0, 0};
    }

    // Evaluate lvalue address into RAX (does NOT dereference final object!)
    __device__ __noinline__ ExprVal gen_addr(int depth) {
        if (depth > 128) return {TID_I32, true, 0, 0};
        uint8_t k = cur.kind();
        if (k == TK_STAR) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            uint32_t dt = ty_decay(*env, v.type_id);
            uint32_t elem = (env->types[dt].kind == TY_PTR) ? env->types[dt].base : TID_I8;
            return {elem, true, 0, 0, env->types[elem].addr_space};
        }
        if (k == TK_LPAREN) {
            // GNU statement expression `({ ...; ptr; })->field` (e.g. `&PF_NO_TAIL(page, 1)->flags`!)
            if (cur.kind(1) == TK_LBRACE) {
                ExprVal v = gen_primary(depth + 1);
                v.is_lval = false; // RAX already holds the evaluated rvalue pointer, NOT ptr-to-ptr!
                return gen_postfix_addr(v, depth + 1);
            }
            // Check compound literal `(Type){ ... }` or cast `(Type)expr` vs grouped expr `(expr)`
            TokCursor probe{cur.ts, cur.pos + 1, cur.end};
            LocalTypedefTable lt = get_ltabs();
            bool probe_is_ty = is_type_start(probe, *env) ||
                (probe.kind() == TK_IDENT && lt.find(cur.ts->d_src, probe.tok_val(), probe.tok_str(), probe.tok_len()) >= 0);
            if (!probe_is_ty) {
                uint32_t save_p = cur.pos + 1;
                uint32_t save_c = a.pos;
                uint32_t save_r = a.num_relocs;
                cur.pos++;
                ExprVal v = gen_addr(depth + 1);
                if (cur.kind() != TK_RPAREN) {
                    // Inner expression was a non-lvalue like `(p + 4)` or `(c ? p : q)` -> evaluate as rvalue!
                    cur.pos = save_p;
                    a.pos = save_c;
                    a.num_relocs = save_r;
                    v = gen_expr(depth + 1);
                    v.is_lval = false;
                }
                cur.match(TK_RPAREN);
                return gen_postfix_addr(v, depth + 1);
            }
        }
        // Start with primary lvalue (ident / string / compound literal) then postfix `.`, `->`, `[]`
        ExprVal base = gen_primary_addr(depth + 1);
        return gen_postfix_addr(base, depth + 1);
    }

    __device__ __noinline__ ExprVal gen_primary_addr(int depth) {
        if (cur.kind() == TK_IDENT) {
            uint64_t h = cur.tok_val();
            const char* nm = cur.tok_str();
            uint32_t nl = cur.tok_len();
            cur.pos++;
            int32_t li = find_local(h, nm, nl);
            if (li >= 0) {
                LocalVar& lv = sc->locals[li];
                if (lv.kind == 0) {
                    if (lv.known_kind == 1) { lv.known_kind = 0; const_memo_epoch++; } // address taken / mutated via pointer!
                    uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8;
                    a.lea(RAX, RBP, lv.rbp_off, lsz);
                    return {lv.type_id, true, 0, 0};
                } else if (lv.kind == 4) {
                    // VLA: stack slot holds base pointer to VLA buffer (already a value, not ptr-to-ptr!)
                    a.mov_rm64(RAX, RBP, lv.rbp_off);
                    return {lv.type_id, false, 0, 0};
                } else if (lv.kind == 1) {
                    emit_sym_addr(RAX, (uint32_t)lv.rbp_off);
                    return {lv.type_id, true, 0, 0};
                }
            }
            uint64_t pt_sym0 = prof ? clock64() : 0ULL;
            int32_t sid = find_global_sym_cached(h, nm, nl);
            if (prof) { prof->clk_sym += (clock64() - pt_sym0); prof->cnt_sym++; }
            if (sid >= 0) {
                if (env->syms[sid].kind == SYM_FUNC && cur.kind() == TK_LPAREN) {
                    ExprVal rv = gen_call(env->syms[sid].type_id, sid, depth + 1);
                    rv.is_lval = false;
                    return rv;
                }
                emit_sym_addr(RAX, (uint32_t)sid);
                return {env->syms[sid].type_id, true, 0, 0};
            }
            a.mov_ri64(RAX, 0);
            return {TID_I32, true, 0, 0};
        }
        if (cur.kind() == TK_STR) {
            uint32_t slen = 0;
            uint32_t roff = emit_string_to_rodata(cur, *env, slen);
            a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
            return {tu_make_array(*env, TID_I8, slen, true), true, 0, 0};
        }
        if (cur.kind() == TK_LPAREN) {
            TokCursor probe{cur.ts, cur.pos + 1, cur.end};
            LocalTypedefTable lt = get_ltabs();
            bool probe_is_ty = is_type_start(probe, *env) ||
                (probe.kind() == TK_IDENT && lt.find(cur.ts->d_src, probe.tok_val(), probe.tok_str(), probe.tok_len()) >= 0);
            if (probe_is_ty) {
                cur.pos++;
                uint32_t tid = parse_type_name(cur, *env, 0, &lt);
                cur.match(TK_RPAREN);
                if (cur.kind() == TK_LBRACE) {
                    if (env->types[tid].kind == TY_ARRAY && !env->types[tid].is_complete) {
                        uint32_t cnt = count_init_array_len(cur, *env);
                        tid = tu_make_array(*env, env->types[tid].base, cnt, true);
                    }
                    int32_t slot = alloc_stack(env->types[tid].size, env->types[tid].align);
                    gen_local_init(tid, slot, false, depth + 1);
                    a.lea(RAX, RBP, slot, env->types[tid].size ? env->types[tid].size : 8);
                    return {tid, true, 0, 0};
                }
                // Cast expression `(Type*)expr` used as base of `((Type*)expr)[i]` or `((Type*)expr)->f`!
                // RAX holds the cast pointer VALUE (NOT an lvalue pointer-to-pointer!).
                ExprVal v = gen_unary(depth + 1);
                emit_cast(ty_decay(*env, v.type_id), tid);
                return {tid, false, 0, 0};
            }
        }
        // Fallback: evaluate as value (RAX holds value, NOT address-of-pointer!)
        ExprVal fv = gen_primary(depth + 1);
        fv.is_lval = false;
        return fv;
    }

    __device__ __noinline__ ExprVal gen_postfix_addr(ExprVal v, int depth) {
        while (cur.pos < cur.end) {
            uint8_t k = cur.kind();
            if (k == TK_LBRACK) {
                cur.pos++;
                bool was_ptr = (env->types[v.type_id].kind == TY_PTR);
                // If v is a pointer lvalue (not array), load pointer value first!
                if (was_ptr && v.is_lval) {
                    if (v.addr_space) a.set_next_seg(v.addr_space);
                    a.mov_rm64(RAX, RAX, 0);
                }
                uint32_t ptid = ty_decay(*env, v.type_id);
                uint32_t elem_tid = (env->types[ptid].kind == TY_PTR) ? env->types[ptid].base : TID_I8;
                uint8_t new_as = was_ptr ? env->types[elem_tid].addr_space : (v.addr_space ? v.addr_space : env->types[elem_tid].addr_space);
                a.push(RAX);
                ExprVal iv = gen_expr(depth + 1);
                cur.match(TK_RBRACK);
                if (ty_is_float(env->types[iv.type_id])) emit_cast(iv.type_id, TID_I64);
                uint32_t esz = env->types[elem_tid].size;
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.pop(RCX);
                a.add_rr64(RAX, RCX);
                v = {elem_tid, true, 0, 0, new_as};
            } else if (k == TK_DOT || k == TK_ARROW) {
                bool is_arrow = (k == TK_ARROW);
                cur.pos++;
                uint8_t new_as = v.addr_space;
                if (is_arrow) {
                    if (v.is_lval && env->types[v.type_id].kind == TY_PTR) {
                        if (v.addr_space) a.set_next_seg(v.addr_space);
                        a.mov_rm64(RAX, RAX, 0);
                    }
                    uint32_t dt = ty_decay(*env, v.type_id);
                    if (env->types[dt].kind == TY_PTR) v.type_id = env->types[dt].base;
                    new_as = env->types[v.type_id].addr_space;
                }
                FieldRec f{}; uint32_t ex = 0;
                if (cur.kind() == TK_IDENT) {
                    find_field_cached(v.type_id, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex);
                    cur.pos++;
                }
                uint32_t off = f.offset + ex;
                if (off > 0) a.add_ri64(RAX, (int32_t)off);
                if (!new_as) new_as = env->types[f.type_id].addr_space;
                v = {f.type_id, true, f.bit_offset, f.bit_width, new_as};
            } else if (k == TK_LPAREN) {
                // Function call returning struct or pointer used as base of .field or [i]!
                uint32_t ftid = v.type_id;
                if (env->types[ftid].kind == TY_PTR) {
                    if (v.is_lval) a.mov_rm64(RAX, RAX, 0);
                    ftid = env->types[ftid].base;
                }
                a.push(RAX);
                v = gen_call(ftid, -1, depth + 1);
            } else {
                break;
            }
        }
        return v;
    }

    __device__ __noinline__ ExprVal gen_primary(int depth) {
        if (depth > 128) return {TID_I32, false, 0, 0};
        uint8_t k = cur.kind();

        if (k == TK_INT) {
            uint64_t val = cur.tok_val();
            uint16_t fl  = cur.tok_flags();
            cur.pos++;
            a.mov_ri64(RAX, val);
            uint32_t tid = TID_I32;
            bool is_u = (fl & TF_UNSIGNED) != 0;
            bool is_l = wide_integer_suffix(*env, fl) != 0;
            if (is_l) tid = is_u ? TID_U64 : TID_I64;
            else if (is_u) tid = (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
            else if (val > 0x7FFFFFFFULL) tid = (val > 0xFFFFFFFFULL || !(fl & TF_HEX)) ? ((val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64) : TID_U32;
            return {tid, false, 0, 0};
        }
        if (k == TK_CHAR) {
            uint64_t val = cur.tok_val();
            cur.pos++;
            a.mov_ri64(RAX, val);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_FLOAT) {
            uint64_t bits = cur.tok_val();
            uint16_t fl   = cur.tok_flags();
            cur.pos++;
            bool is_f32 = (fl & TF_FLOAT32) != 0;
            emit_float_imm(bits, is_f32);
            return {is_f32 ? TID_F32 : ((fl & TF_LDOUBLE) ? TID_F80 : TID_F64), false, 0, 0};
        }
        if (k == TK_STR) {
            uint32_t slen = 0;
            uint32_t roff = emit_string_to_rodata(cur, *env, slen);
            a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
            return {tu_make_array(*env, TID_I8, slen, true), true, 0, 0};
        }
        if (k == TK_IDENT) {
            uint64_t h = cur.tok_val();
            const char* nm = cur.tok_str();
            uint32_t nl = cur.tok_len();
            // C99 __func__ / __FUNCTION__ / __PRETTY_FUNCTION__ (hash-filtered: 0 d_src reads for 99.9% of idents!)
            constexpr uint64_t H_FUNC   = decl_fnv1a_cstr("__func__");
            constexpr uint64_t H_FN     = decl_fnv1a_cstr("__FUNCTION__");
            constexpr uint64_t H_PFN    = decl_fnv1a_cstr("__PRETTY_FUNCTION__");
            if ((h == H_FUNC && nl == 8 && dev_streq_cstr(nm, 8, "__func__")) ||
                (h == H_FN && nl == 12 && dev_streq_cstr(nm, 12, "__FUNCTION__")) ||
                (h == H_PFN && nl == 19 && dev_streq_cstr(nm, 19, "__PRETTY_FUNCTION__"))) {
                cur.pos++;
                const SymRec& fs = env->syms[func_sym_id];
                const char* fnm_p = tu_str_ptr(*env, cur.ts->d_src, fs.name_off);
                uint32_t roff = tu_alloc_rodata(*env, fs.name_len + 1, 1);
                for (uint32_t i = 0; i < fs.name_len && roff + i < env->rodata_cap; i++)
                    env->rodata[roff + i] = (uint8_t)fnm_p[i];
                if (roff + fs.name_len < env->rodata_cap) env->rodata[roff + fs.name_len] = 0;
                a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
                return {tu_make_array(*env, TID_I8, fs.name_len + 1, true), true, 0, 0};
            }
            cur.pos++;

            int32_t li = find_local(h, nm, nl);
            if (li >= 0) {
                const LocalVar& lv = sc->locals[li];
                if (lv.kind == 3) { // local enumval
                    a.mov_ri64(RAX, (uint64_t)lv.enum_val);
                    return {lv.type_id ? lv.type_id : TID_I32, false, 0, 0};
                }
                if (lv.kind == 4) { // VLA
                    a.mov_rm64(RAX, RBP, lv.rbp_off);
                    return {lv.type_id, true, 0, 0};
                }
                if (lv.kind == 1) { // static local
                    emit_sym_addr(RAX, (uint32_t)lv.rbp_off);
                    if (env->types[lv.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[lv.type_id]) && env->types[lv.type_id].kind != TY_VA_LIST) {
                        emit_load(lv.type_id, RAX, 0);
                    }
                    return {lv.type_id, true, 0, 0};
                }
                // Stack local
                if (env->types[lv.type_id].kind == TY_ARRAY || ty_is_agg(env->types[lv.type_id]) || env->types[lv.type_id].kind == TY_VA_LIST) {
                    uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8;
                    a.lea(RAX, RBP, lv.rbp_off, lsz);
                } else {
                    emit_load(lv.type_id, RBP, lv.rbp_off);
                }
                return {lv.type_id, true, 0, 0};
            }

            uint64_t pt_sym0 = prof ? clock64() : 0ULL;
            int32_t sid = find_global_sym_cached(h, nm, nl);
            if (prof) { prof->clk_sym += (clock64() - pt_sym0); prof->cnt_sym++; }
            if (sid >= 0) {
                const SymRec& sr = env->syms[sid];
                if (sr.kind == SYM_ENUMVAL) {
                    a.mov_ri64(RAX, (uint64_t)sr.val);
                    return {TID_I32, false, 0, 0};
                }
                if (sr.kind == SYM_FUNC) {
                    // Direct call fast-path if followed immediately by '('!
                    if (cur.kind() == TK_LPAREN) {
                        return gen_call(sr.type_id, sid, depth + 1);
                    }
                    emit_sym_addr(RAX, (uint32_t)sid);
                    return {sr.type_id, false, 0, 0};
                }
                // Global register variable (e.g. `register unsigned long current_stack_pointer asm("rsp");`)
                if (sr.section == SEC_REGVAR) {
                    uint8_t rr = RSP;
                    if (sr.asm_name_len > 0) {
                        const char* rn = tu_str_ptr(*env, cur.src, sr.asm_name_off);
                        uint32_t rl = sr.asm_name_len;
                        if (rl > 0 && rn[0] == '%') { rn++; rl--; }
                        if (dev_streq_cstr(rn, rl, "rsp") || dev_streq_cstr(rn, rl, "esp")) rr = RSP;
                        else if (dev_streq_cstr(rn, rl, "rbp") || dev_streq_cstr(rn, rl, "ebp")) rr = RBP;
                        else if (dev_streq_cstr(rn, rl, "rbx") || dev_streq_cstr(rn, rl, "ebx")) rr = RBX;
                    }
                    a.mov_rr64(RAX, rr);
                    return {sr.type_id, false, 0, 0};
                }
                // Global variable
                emit_sym_addr(RAX, (uint32_t)sid);
                if (env->types[sr.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[sr.type_id]) && env->types[sr.type_id].kind != TY_VA_LIST) {
                    emit_load(sr.type_id, RAX, 0);
                }
                return {sr.type_id, true, 0, 0};
            }

            // Implicit external function call (C89/legacy compatibility)
            if (cur.kind() == TK_LPAREN) {
                SymRec sr{};
                sr.name_hash = h; sr.name_off = tag_cur_off(cur.ts->d_off[cur.pos - 1]); sr.name_len = nl;
                TypeRec ft{}; ft.kind = TY_FUNC; ft.base = TID_I32; ft.is_complete = 1; ft.size = 8; ft.align = 8;
                sr.type_id = tu_alloc_type(*env, ft);
                sr.kind = SYM_FUNC; sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
                sid = tu_add_sym(*env, env->sym_hash, sr);
                return gen_call(sr.type_id, sid, depth + 1);
            }
            a.mov_ri64(RAX, 0);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_LPAREN) {
            // GNU statement expression `({ ... })` (cold -> __noinline__!)
            if (cur.kind(1) == TK_LBRACE) return gen_primary_stmt_expr(depth);
            // Compound literal `(Type){ ... }`: O(1) pre-filter via d_match so 99.99% of `(` skip is_type_start!
            uint32_t rp_m = cur.ts->d_match ? __ldg(cur.ts->d_match + cur.pos) : UINT32_MAX;
            if (rp_m == UINT32_MAX || (rp_m + 1 < cur.end && __ldg(cur.kinds + rp_m + 1) == TK_LBRACE)) {
                ExprVal clv{};
                if (try_gen_primary_complit(depth, clv)) return clv;
            }
            // O(1) Memo shortcut for pure compile-time boolean parenthesized expressions (e.g. Linux REQUIRED_MASK_BIT_SET!)
            if (rp_m != UINT32_MAX && rp_m < cur.end && rp_m > cur.pos + 16u) {
                const ConstMemoEntry& m1 = sc->const_memo[memo_idx(cur.pos, rp_m + 1u)];
                if (m1.epoch == const_memo_epoch && m1.s == cur.pos && m1.e == rp_m + 1u &&
                    m1.status == 1u && m1.is_bool_expr == 1u) {
                    a.mov_ri32(RAX, (uint32_t)m1.val);
                    cur.pos = rp_m + 1u;
                    return {TID_I32, false, 0, 0};
                }
                const ConstMemoEntry& m2 = sc->const_memo[memo_idx(cur.pos + 1u, rp_m)];
                if (m2.epoch == const_memo_epoch && m2.s == cur.pos + 1u && m2.e == rp_m &&
                    m2.status == 1u && m2.is_bool_expr == 1u) {
                    a.mov_ri32(RAX, (uint32_t)m2.val);
                    cur.pos = rp_m + 1u;
                    return {TID_I32, false, 0, 0};
                }
            }
            // Peel redundant nested parentheses `((((expr))))` in 0 recursive calls
            uint32_t peeled = 1;
            cur.pos++;
            if (cur.ts->d_match && rp_m != UINT32_MAX) {
                uint32_t cur_rp = rp_m;
                while (cur.kind() == TK_LPAREN && cur.kind(1) != TK_LBRACE) {
                    uint32_t inner_rp = __ldg(cur.ts->d_match + cur.pos);
                    if (inner_rp + 1 == cur_rp) {
                        cur.pos++;
                        cur_rp = inner_rp;
                        peeled++;
                    } else break;
                }
            }
            // Zero-recursion fast-path for parenthesized integer literal `(28)`!
            if (cur.kind() == TK_INT && cur.kind(1) == TK_RPAREN) {
                uint64_t val = cur.tok_val();
                uint16_t fl  = cur.tok_flags();
                uint32_t tid = TID_I32;
                bool is_u = (fl & TF_UNSIGNED) != 0;
                bool is_l = wide_integer_suffix(*env, fl) != 0;
                if (is_l) tid = is_u ? TID_U64 : TID_I64;
                else if (is_u) tid = (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
                else if (val > 0x7FFFFFFFULL) tid = (val > 0xFFFFFFFFULL || !(fl & TF_HEX)) ? ((val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64) : TID_U32;
                if ((tid == TID_I32 || tid == TID_U32) && val <= 0xFFFFFFFFULL) a.mov_ri32(RAX, (uint32_t)val);
                else a.mov_ri64(RAX, val);
                cur.pos += 1 + peeled;
                return {tid, false, 0, 0};
            }
            ExprVal v = gen_expr(depth + 1);
            for (uint32_t pi = 0; pi < peeled; pi++) cur.match(TK_RPAREN);
            return v;
        }

        // Cold compiler builtins -> separated into __noinline__ helper so gen_primary fits in L1 I-cache!
        return gen_primary_builtin(k, depth);
    }

    __device__ __noinline__ ExprVal gen_primary_stmt_expr(int depth) {
        cur.pos += 2;
        push_scope();
        bool saved_term = stmt_terminated;
        ExprVal last = {TID_VOID, false, 0, 0};
        while (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
            uint32_t before = cur.pos;
            if (cur.kind() == TK_SEMI) { cur.pos++; continue; }
            while (cur.kind() == TK_IDENT && cur.kind(1) == TK_COLON) {
                uint64_t lh = cur.tok_val();
                uint32_t lo_raw = cur.tok_off(), ll = cur.tok_len();
                uint32_t lo = tag_cur_off(lo_raw);
                bool dup_lbl = false;
                for (uint32_t li = 0; li < num_labels; li++) {
                    if (sc->labels[li].inline_id == cur_inline_id && sc->labels[li].hash == lh && sc->labels[li].len == ll &&
                        dev_streq(tu_str_ptr(*env, cur.src, sc->labels[li].off), sc->labels[li].len, cur.src + lo_raw, ll)) {
                        dup_lbl = true; break;
                    }
                }
                if (num_labels < FC_MAX_LABELS) sc->labels[num_labels++] = {lh, lo, ll, a.pos, cur_inline_id};
                if (!dup_lbl) a.clabel(lo, ll, cur_inline_id);
                cur.pos += 2;
            }
            if (cur.kind() == TK_RBRACE || cur.kind() == TK_EOF) break;
            if (cur.kind() == TK_SEMI) { cur.pos++; continue; }
            if (is_local_or_global_type_start()) {
                gen_local_decl(depth + 1);
            } else {
                bool is_ctrl = (cur.kind() == TK_IF || cur.kind() == TK_WHILE || cur.kind() == TK_FOR ||
                                cur.kind() == TK_DO || cur.kind() == TK_SWITCH || cur.kind() == TK_RETURN ||
                                cur.kind() == TK_GOTO || cur.kind() == TK_BREAK || cur.kind() == TK_CONTINUE ||
                                cur.kind() == TK_LBRACE || cur.kind() == TK_ASM || cur.kind() == TK_STATIC_ASSERT);
                if (is_ctrl) gen_stmt(depth + 1);
                else { last = gen_expr(depth + 1); cur.match(TK_SEMI); }
            }
            if (cur.pos == before) cur.pos++;
        }
        if (scope_depth > 0 && !stmt_terminated && has_cleanup_in(sc->scope_base[scope_depth - 1])) {
            uint32_t ldt = ty_decay(*env, last.type_id);
            bool lf = ty_is_float(env->types[ldt]);
            int32_t ctmp = alloc_stack(8, 8);
            if (lf) a.movsd_mx(RBP, ctmp, XMM0); else a.mov_mr64(RBP, ctmp, RAX);
            pop_scope(true, false);
            if (lf) a.movsd_xm(XMM0, RBP, ctmp); else a.mov_rm64(RAX, RBP, ctmp);
        } else {
            bool keep_agg = (last.type_id < env->max_types) &&
                            (ty_is_agg(env->types[last.type_id]) || env->types[last.type_id].kind == TY_ARRAY);
            pop_scope(false, !keep_agg);
        }
        stmt_terminated = saved_term;
        cur.match(TK_RBRACE);
        cur.match(TK_RPAREN);
        return last;
    }

    __device__ __noinline__ bool try_gen_primary_complit(int depth, ExprVal& out) {
        TokCursor probe{cur.ts, cur.pos + 1, cur.end};
        LocalTypedefTable lt_p = get_ltabs();
        if (!is_type_start(probe, *env, &lt_p)) return false;
        uint32_t save_p = cur.pos;
        cur.pos++;
        uint32_t tid = parse_type_name(cur, *env, 0, &lt_p);
        if (cur.kind() == TK_RPAREN && cur.kind(1) == TK_LBRACE) {
            cur.pos++; // consume ')'
            if (env->types[tid].kind == TY_ARRAY && !env->types[tid].is_complete) {
                uint32_t cnt = count_init_array_len(cur, *env);
                tid = tu_make_array(*env, env->types[tid].base, cnt, true);
            }
            int32_t slot = alloc_stack(env->types[tid].size, env->types[tid].align);
            gen_local_init(tid, slot, false, depth + 1);
            if (ty_is_agg(env->types[tid]) || env->types[tid].kind == TY_ARRAY) a.lea(RAX, RBP, slot, env->types[tid].size ? env->types[tid].size : 8);
            else emit_load(tid, RBP, slot);
            out = {tid, true, 0, 0};
            return true;
        }
        cur.pos = save_p;
        return false;
    }

    __device__ __noinline__ ExprVal gen_primary_builtin(uint8_t k, int depth) {
        // ---- Compiler Builtins (va_start, va_arg, va_end, va_copy, offsetof, expect, bswap, clz, ctz, popcount) ----
        if (k == TK_BUILTIN_VA_START) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal ap = gen_assign(depth + 1); // evaluates va_list address (decays to ptr!) in RAX
            (void)ap;
            cur.match(TK_COMMA);
            // Skip `last` parameter expression without clobbering RAX!
            int pd = 0;
            while (cur.pos < cur.end) {
                uint8_t tk = cur.kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                cur.pos++;
            }
            cur.match(TK_RPAREN);
            if (win64()) {
                a.lea(RCX, RBP, va_overflow_off);
                a.mov_mr64(RAX, 0, RCX);
                return {TID_VOID, false, 0, 0};
            }
            // SysV va_list layout: { uint32 gp_offset; uint32 fp_offset; void* overflow_arg_area; void* reg_save_area; }
            a.mov_ri32(RCX, va_gp_start);
            a.mov_mr32(RAX, 0, RCX);
            a.mov_ri32(RCX, va_fp_start);
            a.mov_mr32(RAX, 4, RCX);
            a.lea(RCX, RBP, va_overflow_off);
            a.mov_mr64(RAX, 8, RCX);
            a.lea(RCX, RBP, rsa_rbp_off, 176u);
            a.mov_mr64(RAX, 16, RCX);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_VA_END) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_VA_COPY) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1); // dst ptr in RAX
            a.push(RAX);
            cur.match(TK_COMMA);
            gen_assign(depth + 1); // src ptr in RAX
            a.pop(RCX);            // dst in RCX
            for (int off = 0; off < 24; off += 8) {
                a.mov_rm64(RDX, RAX, off);
                a.mov_mr64(RCX, off, RDX);
            }
            cur.match(TK_RPAREN);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_VA_ARG) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1); // ap pointer in RAX
            a.push(RAX);
            cur.match(TK_COMMA);
            uint32_t vtid = parse_type_name(cur, *env, 0);
            cur.match(TK_RPAREN);
            a.pop(R10); // ap pointer in R10

            const TypeRec& vt = env->types[vtid];
            if (win64()) {
                a.mov_rm64(RDX, R10, 0);
                a.lea(RCX, RDX, 8);
                a.mov_mr64(R10, 0, RCX);
                if (!ty_is_agg(vt)) emit_load(vtid, RDX, 0);
                else if (classify_sysv_agg(*env, vtid).n_eightbytes) a.mov_rr64(RAX, RDX);
                else a.mov_rm64(RAX, RDX, 0);
                return {vtid, false, 0, 0};
            }
            if (ty_is_float(vt)) {
                // Check fp_offset ([R10+4]) <= 160
                a.mov_rm32(RCX, R10, 4);
                a.cmp_ri32(RCX, 160);
                uint32_t j_ovf = a.jcc_rel32(CC_A);
                a.mov_rm64(RDX, R10, 16); // reg_save_area
                a.add_rr64(RDX, RCX);
                a.add_ri64(RCX, 16);
                a.mov_mr32(R10, 4, RCX);
                uint32_t j_load = a.jmp_rel32();
                a.patch_branch(j_ovf, a.pos);
                a.mov_rm64(RDX, R10, 8);  // overflow_arg_area
                a.lea(RCX, RDX, 8);
                a.mov_mr64(R10, 8, RCX);
                a.patch_branch(j_load, a.pos);
                emit_load(vtid, RDX, 0);
            } else if (!ty_is_agg(vt)) {
                // Integer/pointer: check gp_offset ([R10+0]) <= 40
                a.mov_rm32(RCX, R10, 0);
                a.cmp_ri32(RCX, 40);
                uint32_t j_ovf = a.jcc_rel32(CC_A);
                a.mov_rm64(RDX, R10, 16); // reg_save_area
                a.add_rr64(RDX, RCX);
                a.add_ri64(RCX, 8);
                a.mov_mr32(R10, 0, RCX);
                uint32_t j_load = a.jmp_rel32();
                a.patch_branch(j_ovf, a.pos);
                a.mov_rm64(RDX, R10, 8);
                a.lea(RCX, RDX, 8);
                a.mov_mr64(R10, 8, RCX);
                a.patch_branch(j_load, a.pos);
                emit_load(vtid, RDX, 0);
            } else {
                // Aggregate via overflow_arg_area (rounded to 8B)
                uint32_t step = (vt.size + 7u) & ~7u;
                a.mov_rm64(RAX, R10, 8);
                a.lea(RCX, RAX, (int32_t)step);
                a.mov_mr64(R10, 8, RCX);
            }
            return {vtid, false, 0, 0};
        }
        if (k == TK_BUILTIN_OFFSETOF) {
            cur.pos++;
            cur.match(TK_LPAREN);
            LocalTypedefTable lt = get_ltabs();
            uint32_t cur_tid = parse_type_name(cur, *env, 0, &lt);
            cur.match(TK_COMMA);
            uint64_t const_off = 0;
            bool has_dyn = false;
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
                if (cur.kind() == TK_DOT) cur.pos++;
                if (cur.kind() == TK_IDENT) {
                    FieldRec f{}; uint32_t ex = 0;
                    if (tu_find_field(*env, cur.ts->d_src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex)) {
                        const_off += (uint64_t)(f.offset + ex);
                        cur_tid = f.type_id;
                    }
                    cur.pos++;
                } else if (cur.kind() == TK_LBRACK) {
                    cur.pos++;
                    uint32_t elem_sz = 1;
                    if (env->types[cur_tid].kind == TY_ARRAY) {
                        cur_tid = env->types[cur_tid].base;
                        elem_sz = env->types[cur_tid].size;
                    }
                    uint32_t idx_s = cur.pos, idx_e = idx_s;
                    {
                        int bd = 1;
                        while (idx_e < cur.end && bd > 0) {
                            uint8_t tk = cur.kinds[idx_e];
                            if (tk == TK_LBRACK) bd++;
                            else if (tk == TK_RBRACK) { bd--; if (bd == 0) break; }
                            idx_e++;
                        }
                    }
                    int64_t cidx = 0;
                    if (is_range_pure_const(idx_s, idx_e, cidx)) {
                        const_off += (uint64_t)(cidx * (int64_t)elem_sz);
                        cur.pos = (idx_e < cur.end) ? (idx_e + 1) : idx_e;
                    } else {
                        if (has_dyn) a.push(RAX);
                        ExprVal iv = gen_expr(depth + 1);
                        cur.match(TK_RBRACK);
                        emit_cast(iv.type_id, TID_U64);
                        if (elem_sz == 0) a.mov_ri64(RAX, 0);
                        else if (elem_sz > 1) a.imul_rri64(RAX, RAX, (int32_t)elem_sz);
                        if (has_dyn) {
                            a.pop(RCX);
                            a.add_rr64(RAX, RCX);
                        }
                        has_dyn = true;
                    }
                } else break;
            }
            cur.match(TK_RPAREN);
            if (!has_dyn) {
                a.mov_ri64(RAX, const_off);
            } else if (const_off != 0) {
                if (const_off <= 0x7FFFFFFFULL) a.add_ri64(RAX, (int32_t)const_off);
                else { a.mov_ri64(RCX, const_off); a.add_rr64(RAX, RCX); }
            }
            return {TID_U64, false, 0, 0};
        }
        if (k == TK_BUILTIN_EXPECT) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal v = gen_assign(depth + 1);
            if (cur.match(TK_COMMA)) {
                a.push(RAX);
                gen_assign(depth + 1);
                a.pop(RAX);
            }
            cur.match(TK_RPAREN);
            return v;
        }
        if (k == TK_BUILTIN_CONSTANT_P) {
            cur.pos++;
            int64_t is_c = 0;
            if (cur.kind() == TK_LPAREN) {
                uint32_t arg_s = cur.pos + 1;
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                uint32_t arg_e = (cur.pos > arg_s) ? (cur.pos - 1) : arg_s;
                int64_t dummy = 0;
                if (is_range_pure_const(arg_s, arg_e, dummy)) is_c = 1;
            }
            a.mov_ri64(RAX, (uint64_t)is_c);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_CHOOSE_EXPR) {
            cur.pos++; cur.match(TK_LPAREN);
            int64_t cond = parse_const_expr(cur, *env, 0);
            cur.match(TK_COMMA);
            ExprVal res{TID_I32, false, 0, 0};
            if (cond) {
                res = gen_assign(depth + 1);
                cur.match(TK_COMMA);
                skip_dead_expr(TK_RPAREN);
            } else {
                skip_dead_expr(TK_COMMA, TK_RPAREN);
                cur.match(TK_COMMA);
                res = gen_assign(depth + 1);
            }
            cur.match(TK_RPAREN);
            return res;
        }
        if (k == TK_BUILTIN_TYPES_COMPAT) {
            cur.pos++; cur.match(TK_LPAREN);
            LocalTypedefTable lt = get_ltabs();
            uint32_t t1 = parse_type_name(cur, *env, 0, &lt);
            cur.match(TK_COMMA);
            uint32_t t2 = parse_type_name(cur, *env, 0, &lt);
            cur.match(TK_RPAREN);
            a.mov_ri64(RAX, ty_are_compatible(*env, t1, t2) ? 1ULL : 0ULL);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_GENERIC) {
            cur.pos++; cur.match(TK_LPAREN);
            // Dry-run controlling expression to get its exact decayed type with zero emitted code!
            uint32_t save_a = a.pos, save_r = a.num_relocs;
            bool save_ov = a.overflow;
            ExprVal ctrl = gen_assign(depth + 1);
            a.pos = save_a; a.num_relocs = save_r; a.overflow = save_ov;
            uint32_t ctrl_tid = ty_decay(*env, ctrl.type_id);
            cur.match(TK_COMMA);

            uint32_t matched_pos = UINT32_MAX, default_pos = UINT32_MAX;
            LocalTypedefTable lt = get_ltabs();
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
                bool is_def = cur.match(TK_DEFAULT);
                uint32_t cand_tid = TID_VOID;
                if (!is_def) cand_tid = parse_type_name(cur, *env, 0, &lt);
                cur.match(TK_COLON);
                uint32_t expr_pos = cur.pos;
                if (is_def) { default_pos = expr_pos; }
                else if (matched_pos == UINT32_MAX && ty_are_compatible(*env, ctrl_tid, cand_tid)) {
                    matched_pos = expr_pos;
                }
                skip_dead_expr(TK_COMMA, TK_RPAREN);
                if (!cur.match(TK_COMMA)) break;
            }
            cur.match(TK_RPAREN);
            uint32_t after_generic = cur.pos;
            uint32_t pick = (matched_pos != UINT32_MAX) ? matched_pos : default_pos;
            ExprVal res{TID_I32, false, 0, 0};
            if (pick != UINT32_MAX) {
                cur.pos = pick;
                res = gen_assign(depth + 1);
            }
            cur.pos = after_generic;
            return res;
        }
        if (k == TK_BUILTIN_UNREACHABLE) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_TRAP) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            a.ud2();
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_PREFETCH) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            return {TID_VOID, false, 0, 0};
        }
        if (k == TK_BUILTIN_EXTRACT_RET) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            return {tu_make_ptr(*env, TID_VOID), false, 0, 0};
        }
        if (k == TK_BUILTIN_FFS || k == TK_BUILTIN_FFSLL) {
            cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_FFS) a.test_rr32(RAX, RAX); else a.test_rr64(RAX, RAX);
            uint32_t jz = a.jcc_rel32(CC_E);
            if (k == TK_BUILTIN_FFS) a.bsf32(RAX, RAX); else a.bsf64(RAX, RAX);
            a.add_ri32(RAX, 1);
            uint32_t je = a.jmp_rel32();
            a.patch_branch(jz, a.pos);
            a.mov_ri32(RAX, 0);
            a.patch_branch(je, a.pos);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_OBJ_SIZE) {
            cur.pos++; cur.match(TK_LPAREN);
            skip_dead_expr(TK_COMMA, TK_RPAREN);
            int64_t os_type = 0;
            if (cur.match(TK_COMMA)) os_type = parse_const_expr(cur, *env, 0);
            cur.match(TK_RPAREN);
            a.mov_ri64(RAX, (os_type & 2) ? 0ULL : ~0ULL);
            return {TID_U64, false, 0, 0};
        }
        if (k == TK_BUILTIN_RET_ADDR) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            a.mov_rm64(RAX, RBP, 8);
            return {TID_VOIDPTR, false, 0, 0};
        }
        if (k == TK_BUILTIN_FRAME_ADDR) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            a.mov_rr64(RAX, RBP);
            return {TID_VOIDPTR, false, 0, 0};
        }
        if (k == TK_BUILTIN_ALLOCA) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal szv = gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            emit_cast(ty_decay(*env, szv.type_id), TID_U64);
            a.add_ri64(RAX, 15);
            a.and_ri64(RAX, -16);
            a.sub_rr64(RSP, RAX);
            a.mov_rr64(RAX, RSP);
            return {TID_VOIDPTR, false, 0, 0};
        }
        if (k == TK_BUILTIN_MEMCPY || k == TK_BUILTIN_MEMSET || k == TK_BUILTIN_MEMMOVE ||
            k == TK_BUILTIN_MEMCMP || k == TK_BUILTIN_STRLEN) {
            cur.pos++;
            const char* fn = (k == TK_BUILTIN_MEMCPY) ? "memcpy" :
                             (k == TK_BUILTIN_MEMSET) ? "memset" :
                             (k == TK_BUILTIN_MEMMOVE) ? "memmove" :
                             (k == TK_BUILTIN_MEMCMP) ? "memcmp" : "strlen";
            uint32_t flen = (k == TK_BUILTIN_MEMMOVE) ? 7u : 6u;
            uint32_t rt = (k == TK_BUILTIN_MEMCMP) ? TID_I32 :
                          (k == TK_BUILTIN_STRLEN) ? TID_U64 : TID_VOIDPTR;
            int32_t sid = find_or_add_extern_func(fn, flen, rt);
            if (sid >= 0) return gen_call(env->syms[sid].type_id, sid, depth + 1);
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            return {rt, false, 0, 0};
        }
        if (k == TK_BUILTIN_ADD_OVF || k == TK_BUILTIN_SUB_OVF || k == TK_BUILTIN_MUL_OVF) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal va = gen_assign(depth + 1);
            a.push(RAX);
            cur.match(TK_COMMA);
            ExprVal vb = gen_assign(depth + 1);
            a.push(RAX);
            cur.match(TK_COMMA);
            ExprVal vp = gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            uint32_t dt = ty_decay(*env, vp.type_id);
            uint32_t res_tid = (env->types[dt].kind == TY_PTR) ? env->types[dt].base : TID_U64;
            const TypeRec& rt = env->types[res_tid];
            a.mov_rr64(R10, RAX); // res_ptr
            a.pop(R11);           // b
            a.pop(RAX);           // a
            bool is64 = (rt.size == 8);
            bool is_u = (rt.is_unsigned != 0);
            if (k == TK_BUILTIN_ADD_OVF) {
                if (is64) a.add_rr64(RAX, R11); else a.add_rr32(RAX, R11);
                a.setcc(is_u ? CC_B : CC_O, RCX);
            } else if (k == TK_BUILTIN_SUB_OVF) {
                if (is64) a.sub_rr64(RAX, R11); else a.sub_rr32(RAX, R11);
                a.setcc(is_u ? CC_B : CC_O, RCX);
            } else {
                // mul overflow: compute product (for 32/64-bit)
                if (is64) a.imul_rr64(RAX, R11); else a.imul_rr32(RAX, R11);
                a.setcc(CC_O, RCX);
            }
            emit_store(res_tid, R10, 0);
            a.mov_rr64(RAX, RCX);
            return {TID_BOOL, false, 0, 0};
        }
        if (k == TK_BUILTIN_BSWAP16 || k == TK_BUILTIN_BSWAP32 || k == TK_BUILTIN_BSWAP64) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_BSWAP16) {
                a.mov_rr32(RCX, RAX); a.shr_i64(RAX, 8); a.and_ri64(RAX, 0xFF);
                a.shl_i64(RCX, 8); a.and_ri64(RCX, 0xFF00); a.or_rr64(RAX, RCX);
                return {TID_U16, false, 0, 0};
            } else if (k == TK_BUILTIN_BSWAP32) {
                a.bswap32(RAX); return {TID_U32, false, 0, 0};
            } else {
                a.bswap64(RAX); return {TID_U64, false, 0, 0};
            }
        }
        if (k == TK_BUILTIN_CLZ || k == TK_BUILTIN_CLZLL) {
            cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_CLZ) { a.bsr32(RAX, RAX); a.xor_ri64(RAX, 31); }
            else { a.bsr64(RAX, RAX); a.xor_ri64(RAX, 63); }
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_CTZ || k == TK_BUILTIN_CTZLL) {
            cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_CTZ) a.bsf32(RAX, RAX); else a.bsf64(RAX, RAX);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_POPCOUNT || k == TK_BUILTIN_POPCOUNTLL) {
            cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_POPCOUNT) a.popcnt32(RAX, RAX); else a.popcnt64(RAX, RAX);
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_BUILTIN_INF) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            emit_float_imm(0x7FF0000000000000ULL, false);
            return {TID_F64, false, 0, 0};
        }
        if (k == TK_BUILTIN_NAN) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            emit_float_imm(0x7FF8000000000000ULL, false);
            return {TID_F64, false, 0, 0};
        }

        return {TID_I32, false, 0, 0};
    }

    __device__ __noinline__ ExprVal gen_postfix(int depth) {
        // Arch E Fast-Path: direct stack-local scalar `i++` / `i--` (ZERO IR_LEA, ZERO PUSH/POP -> unblocks RegAlloc!)
        if (cur.kind() == TK_IDENT && (cur.kind(1) == TK_INC || cur.kind(1) == TK_DEC)) {
            int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
            if (li >= 0 && sc->locals[li].kind == 0) {
                uint32_t ltid = sc->locals[li].type_id;
                const TypeRec& lt = env->types[ltid];
                if (!ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                    lt.kind != TY_FUNC && lt.kind != TY_VOID && !ty_is_float(lt)) {
                    if (sc->locals[li].known_kind == 1) { sc->locals[li].known_kind = 0; const_memo_epoch++; }
                    bool is_inc = (cur.kind(1) == TK_INC);
                    int32_t slot = sc->locals[li].rbp_off;
                    cur.pos += 2;
                    emit_load(ltid, RBP, slot);
                    a.mov_rr64(R11, RAX); // preserve old value in R11 (no stack push/pop!)
                    int64_t step = (lt.kind == TY_PTR) ? (int64_t)(env->types[lt.base].size ? env->types[lt.base].size : 1) : 1;
                    if (!is_inc) step = -step;
                    a.add_ri64(RAX, (int32_t)step);
                    emit_cast(TID_I64, ltid);
                    emit_store(ltid, RBP, slot);
                    a.mov_rr64(RAX, R11); // return old value!
                    ExprVal v = {ltid, false, 0, 0};
                    // Continue postfix loop if followed by `[i]` or `->f` (e.g. `*p++` or `p++[0]`)!
                    uint8_t nk = cur.kind();
                    if (nk != TK_LBRACK && nk != TK_DOT && nk != TK_ARROW && nk != TK_LPAREN) return v;
                    // Fall into postfix loop with v!
                    while (cur.pos < cur.end) {
                        uint8_t k2 = cur.kind();
                        if (k2 == TK_LBRACK) {
                            cur.pos++;
                            bool was_ptr = (env->types[v.type_id].kind == TY_PTR);
                            uint32_t ptid = ty_decay(*env, v.type_id);
                            uint32_t elem_tid = (env->types[ptid].kind == TY_PTR) ? env->types[ptid].base : TID_I8;
                            uint8_t new_as = was_ptr ? env->types[elem_tid].addr_space : (v.addr_space ? v.addr_space : env->types[elem_tid].addr_space);
                            a.push(RAX);
                            ExprVal iv = gen_expr(depth + 1);
                            cur.match(TK_RBRACK);
                            if (ty_is_float(env->types[iv.type_id])) emit_cast(iv.type_id, TID_I64);
                            uint32_t esz = env->types[elem_tid].size;
                            if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                            a.pop(RCX);
                            a.add_rr64(RAX, RCX);
                            if (env->types[elem_tid].kind != TY_ARRAY && !ty_is_agg(env->types[elem_tid])) emit_load(elem_tid, RAX, 0, new_as);
                            v = {elem_tid, true, 0, 0, new_as};
                        } else if (k2 == TK_ARROW) {
                            cur.pos++;
                            uint32_t dt = ty_decay(*env, v.type_id);
                            if (env->types[dt].kind == TY_PTR) v.type_id = env->types[dt].base;
                            uint8_t new_as = env->types[v.type_id].addr_space;
                            FieldRec f{}; uint32_t ex = 0;
                            if (cur.kind() == TK_IDENT) {
                                find_field_cached(v.type_id, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex);
                                cur.pos++;
                            }
                            uint32_t off = f.offset + ex;
                            if (off > 0) a.add_ri64(RAX, (int32_t)off);
                            if (!new_as) new_as = env->types[f.type_id].addr_space;
                            if (env->types[f.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[f.type_id])) {
                                emit_load(f.type_id, RAX, 0, new_as);
                                if (f.bit_width > 0) emit_bitfield_extract(f.type_id, f.bit_offset, f.bit_width);
                            }
                            v = {f.type_id, true, f.bit_offset, f.bit_width, new_as};
                        } else break;
                    }
                    return v;
                }
            }
        }

        uint32_t save_pos = cur.pos;
        uint32_t save_code = a.pos;
        uint32_t save_rel = a.num_relocs;

        ExprVal v = gen_primary(depth + 1);

        while (cur.pos < cur.end) {
            uint8_t k = cur.kind();
            if (k == TK_LBRACK) {
                cur.pos++;
                bool was_ptr = (env->types[v.type_id].kind == TY_PTR);
                uint32_t ptid = ty_decay(*env, v.type_id);
                uint32_t elem_tid = (env->types[ptid].kind == TY_PTR) ? env->types[ptid].base : TID_I8;
                uint8_t new_as = was_ptr ? env->types[elem_tid].addr_space : (v.addr_space ? v.addr_space : env->types[elem_tid].addr_space);
                a.push(RAX);
                ExprVal iv = gen_expr(depth + 1);
                cur.match(TK_RBRACK);
                if (ty_is_float(env->types[iv.type_id])) emit_cast(iv.type_id, TID_I64);
                // Handle reversed `idx[ptr]` too!
                if (env->types[v.type_id].kind != TY_PTR && env->types[v.type_id].kind != TY_ARRAY &&
                    (env->types[iv.type_id].kind == TY_PTR || env->types[iv.type_id].kind == TY_ARRAY)) {
                    uint32_t dt = ty_decay(*env, iv.type_id);
                    elem_tid = env->types[dt].base;
                    new_as = env->types[elem_tid].addr_space;
                    uint32_t esz = env->types[elem_tid].size;
                    a.pop(RCX);
                    if (esz > 1) a.imul_rri64(RCX, RCX, (int32_t)esz);
                    a.add_rr64(RAX, RCX);
                } else {
                    uint32_t esz = env->types[elem_tid].size;
                    if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                    a.pop(RCX);
                    a.add_rr64(RAX, RCX);
                }
                if (env->types[elem_tid].kind != TY_ARRAY && !ty_is_agg(env->types[elem_tid])) {
                    emit_load(elem_tid, RAX, 0, new_as);
                }
                v = {elem_tid, true, 0, 0, new_as};
            } else if (k == TK_DOT || k == TK_ARROW) {
                bool is_arrow = (k == TK_ARROW);
                cur.pos++;
                uint8_t new_as = v.addr_space;
                if (is_arrow) {
                    uint32_t dt = ty_decay(*env, v.type_id);
                    if (env->types[dt].kind == TY_PTR) v.type_id = env->types[dt].base;
                    new_as = env->types[v.type_id].addr_space;
                }
                FieldRec f{}; uint32_t ex = 0;
                if (cur.kind() == TK_IDENT) {
                    find_field_cached(v.type_id, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex);
                    cur.pos++;
                }
                uint32_t off = f.offset + ex;
                if (off > 0) a.add_ri64(RAX, (int32_t)off);
                if (!new_as) new_as = env->types[f.type_id].addr_space;
                if (env->types[f.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[f.type_id])) {
                    emit_load(f.type_id, RAX, 0, new_as);
                    if (f.bit_width > 0) emit_bitfield_extract(f.type_id, f.bit_offset, f.bit_width);
                }
                v = {f.type_id, true, f.bit_offset, f.bit_width, new_as};
            } else if (k == TK_LPAREN) {
                // Indirect call (function pointer or computed callee in RAX)
                uint32_t ftid = v.type_id;
                if (env->types[ftid].kind == TY_PTR) ftid = env->types[ftid].base;
                a.push(RAX);
                v = gen_call(ftid, -1, depth + 1);
            } else if (k == TK_INC || k == TK_DEC) {
                bool is_inc = (k == TK_INC);
                ExprVal lv = v;
                const TypeRec& vt_inc = env->types[v.type_id];
                bool popped_addr = (v.is_lval && v.bit_width == 0 &&
                                    !ty_is_agg(vt_inc) && vt_inc.kind != TY_ARRAY &&
                                    vt_inc.kind != TY_VA_LIST && vt_inc.kind != TY_FUNC &&
                                    a.try_pop_rax_load(save_code));
                if (!popped_addr) {
                    // Fallback: re-evaluate lvalue address cleanly by rewinding to save_pos!
                    cur.pos = save_pos;
                    a.pos = save_code;
                    a.num_relocs = save_rel;
                    lv = gen_addr(depth + 1);
                }
                cur.pos++; // consume ++/--
                a.push(RAX); // save lvalue address
                if (ty_is_float(env->types[lv.type_id])) {
                    emit_load(lv.type_id, RAX, 0);
                    a.movsd_rr(XMM2, XMM0); // old value
                    emit_float_imm(0x3FF0000000000000ULL, env->types[lv.type_id].kind == TY_F32); // 1.0 in XMM0
                    if (env->types[lv.type_id].kind == TY_F32) {
                        a.movss_rr(XMM1, XMM0); a.movss_rr(XMM0, XMM2);
                        if (is_inc) a.addss(XMM0, XMM1); else a.subss(XMM0, XMM1);
                    } else {
                        a.movsd_rr(XMM1, XMM0); a.movsd_rr(XMM0, XMM2);
                        if (is_inc) a.addsd(XMM0, XMM1); else a.subsd(XMM0, XMM1);
                    }
                    a.pop(RCX);
                    emit_store(lv.type_id, RCX, 0);
                    a.movsd_rr(XMM0, XMM2); // return OLD value!
                } else {
                    emit_load(lv.type_id, RAX, 0, lv.addr_space);
                    if (lv.bit_width > 0) emit_bitfield_extract(lv.type_id, lv.bit_off, lv.bit_width);
                    a.mov_rr64(R11, RAX); // save OLD value
                    int64_t step = (env->types[lv.type_id].kind == TY_PTR) ? (int64_t)(env->types[env->types[lv.type_id].base].size ? env->types[env->types[lv.type_id].base].size : 1) : 1;
                    if (!is_inc) step = -step;
                    a.add_ri64(RAX, (int32_t)step);
                    a.pop(RCX); // lvalue addr
                    a.push(R11);
                    if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
                    else emit_store(lv.type_id, RCX, 0, lv.addr_space);
                    a.pop(RAX); // return OLD value!
                }
                v = {lv.type_id, false, 0, 0};
                break;
            } else {
                break;
            }
        }
        return v;
    }

    __device__ __noinline__ ExprVal gen_unary(int depth) {
        if (depth > 128) return {TID_I32, false, 0, 0};
        uint8_t k = cur.kind();
        if (k == TK_EXTENSION) { cur.pos++; return gen_unary(depth + 1); }

        // Cast `(Type)unary` vs compound literal `(Type){...}` vs grouped expr `(expr)`
        if (k == TK_LPAREN) {
            uint8_t k1 = cur.kind(1);
            bool maybe_type = false;
            if (k1 == TK_IDENT) {
                // Fast local check: if `k1` is a local variable/enum (not typedef), it's NEVER a cast -> skip global tu_find_sym!
                int32_t li = find_local(cur.tok_val(1), cur.tok_str(1), cur.tok_len(1));
                maybe_type = (li < 0 || sc->locals[li].kind == 2);
            } else if (k1 != TK_LPAREN && k1 != TK_LBRACE && k1 != TK_INT && k1 != TK_CHAR && k1 != TK_FLOAT &&
                       k1 != TK_STR && k1 != TK_MINUS && k1 != TK_PLUS && k1 != TK_TILDE && k1 != TK_BANG &&
                       k1 != TK_STAR && k1 != TK_AMP && k1 != TK_INC && k1 != TK_DEC && k1 != TK_SIZEOF) {
                maybe_type = true;
            }
            if (maybe_type) {
                TokCursor probe{cur.ts, cur.pos + 1, cur.end};
                LocalTypedefTable lt_u = get_ltabs();
                if (is_type_start(probe, *env, &lt_u)) {
                    uint32_t save = cur.pos;
                    cur.pos++;
                    uint32_t tid = parse_type_name(cur, *env, 0, &lt_u);
                    if (cur.kind() == TK_RPAREN) {
                        cur.pos++;
                        if (cur.kind() == TK_LBRACE) {
                            // Compound literal -> handle in gen_postfix!
                            cur.pos = save;
                            return gen_postfix(depth + 1);
                        }
                        ExprVal v = gen_unary(depth + 1);
                        uint32_t from = ty_decay(*env, v.type_id);
                        emit_cast(from, tid);
                        return {tid, false, 0, 0};
                    }
                    cur.pos = save;
                }
            }
        }

        if (k == TK_SIZEOF || k == TK_ALIGNOF) {
            bool is_al = (k == TK_ALIGNOF);
            cur.pos++;
            uint32_t tid = TID_I32;
            if (cur.kind() == TK_LPAREN) {
                TokCursor probe{cur.ts, cur.pos + 1, cur.end};
                LocalTypedefTable lt_s = get_ltabs();
                if (is_type_start(probe, *env, &lt_s)) {
                    uint32_t save = cur.pos;
                    cur.pos++;
                    tid = parse_type_name(cur, *env, 0, &lt_s);
                    if (cur.kind() == TK_RPAREN) {
                        cur.pos++;
                        a.mov_ri64(RAX, is_al ? env->types[tid].align : env->types[tid].size);
                        return {TID_U64, false, 0, 0};
                    }
                    cur.pos = save;
                }
            }
            // sizeof(expr): parse expression for its type WITHOUT emitting code!
            uint32_t save_code = a.pos;
            uint32_t save_rel  = a.num_relocs;
            ExprVal v = gen_unary(depth + 1);
            a.pos = save_code;
            a.num_relocs = save_rel;
            tid = v.type_id;
            a.mov_ri64(RAX, is_al ? env->types[tid].align : env->types[tid].size);
            return {TID_U64, false, 0, 0};
        }

        if (k == TK_AMP) {
            cur.pos++;
            ExprVal lv = gen_addr(depth + 1);
            uint32_t ptid = lv.addr_space ? tu_make_ptr(*env, tu_make_addr_space(*env, lv.type_id, lv.addr_space))
                                          : tu_make_ptr(*env, lv.type_id);
            return {ptid, false, 0, 0};
        }
        if (k == TK_STAR) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            uint32_t pt = ty_decay(*env, v.type_id);
            uint32_t elem = (env->types[pt].kind == TY_PTR) ? env->types[pt].base : TID_I8;
            uint8_t as = env->types[elem].addr_space;
            if (env->types[elem].kind != TY_ARRAY && !ty_is_agg(env->types[elem]) && env->types[elem].kind != TY_FUNC) {
                emit_load(elem, RAX, 0, as);
            }
            return {elem, true, 0, 0, as};
        }
        if (k == TK_PLUS) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            uint32_t dt = ty_decay(*env, v.type_id);
            if (ty_is_int(env->types[dt])) { uint32_t pt = ty_int_promote(*env, dt); emit_cast(dt, pt); dt = pt; }
            return {dt, false, 0, 0};
        }
        if (k == TK_MINUS) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            uint32_t dt = ty_decay(*env, v.type_id);
            if (ty_is_float(env->types[dt])) {
                a.pxor_xx(XMM1, XMM1);
                if (env->types[dt].kind == TY_F32) { a.subss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); }
                else { a.subsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); }
            } else {
                uint32_t pt = ty_int_promote(*env, dt);
                emit_cast(dt, pt);
                dt = pt;
                if (env->types[dt].size <= 4) { a.neg32(RAX); if (!env->types[dt].is_unsigned) a.movsxd_rr(RAX, RAX); }
                else a.neg64(RAX);
            }
            return {dt, false, 0, 0};
        }
        if (k == TK_TILDE) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            uint32_t dt = ty_int_promote(*env, ty_decay(*env, v.type_id));
            emit_cast(v.type_id, dt);
            if (env->types[dt].size <= 4) { a.not32(RAX); if (!env->types[dt].is_unsigned) a.movsxd_rr(RAX, RAX); }
            else a.not64(RAX);
            return {dt, false, 0, 0};
        }
        if (k == TK_BANG) {
            cur.pos++;
            ExprVal v = gen_unary(depth + 1);
            uint32_t dt = ty_decay(*env, v.type_id);
            if (ty_is_float(env->types[dt])) {
                a.pxor_xx(XMM1, XMM1);
                if (env->types[dt].kind == TY_F32) a.ucomiss(XMM0, XMM1);
                else a.ucomisd(XMM0, XMM1);
                a.setcc(CC_E, RAX);
                a.setcc(CC_NP, RCX);
                a.and_rr64(RAX, RCX);
            } else {
                a.test_rr64(RAX, RAX);
                a.setcc(CC_E, RAX);
            }
            return {TID_I32, false, 0, 0};
        }
        if (k == TK_INC || k == TK_DEC) {
            bool is_inc = (k == TK_INC);
            // Arch E Fast-Path: direct stack-local scalar `++i` / `--i` (ZERO IR_LEA, ZERO PUSH/POP!)
            if (cur.kind(1) == TK_IDENT) {
                uint8_t nk = cur.kind(2);
                if (nk != TK_LBRACK && nk != TK_DOT && nk != TK_ARROW && nk != TK_LPAREN) {
                    uint32_t ip = cur.pos + 1;
                    int32_t li = find_local(cur.ts->d_val[ip], cur.ts->d_src + cur.ts->d_off[ip], cur.ts->d_len[ip]);
                    if (li >= 0 && sc->locals[li].kind == 0) {
                        uint32_t ltid = sc->locals[li].type_id;
                        const TypeRec& lt = env->types[ltid];
                        if (!ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                            lt.kind != TY_FUNC && lt.kind != TY_VOID && !ty_is_float(lt)) {
                            if (sc->locals[li].known_kind == 1) { sc->locals[li].known_kind = 0; const_memo_epoch++; }
                            int32_t slot = sc->locals[li].rbp_off;
                            cur.pos += 2;
                            emit_load(ltid, RBP, slot);
                            int64_t step = (lt.kind == TY_PTR) ? (int64_t)(env->types[lt.base].size ? env->types[lt.base].size : 1) : 1;
                            if (!is_inc) step = -step;
                            a.add_ri64(RAX, (int32_t)step);
                            emit_cast(TID_I64, ltid);
                            emit_store(ltid, RBP, slot);
                            return {ltid, false, 0, 0};
                        }
                    }
                }
            }
            cur.pos++;
            ExprVal lv = gen_addr(depth + 1);
            a.push(RAX);
            if (ty_is_float(env->types[lv.type_id])) {
                emit_load(lv.type_id, RAX, 0);
                a.movsd_rr(XMM2, XMM0);
                emit_float_imm(0x3FF0000000000000ULL, env->types[lv.type_id].kind == TY_F32);
                if (env->types[lv.type_id].kind == TY_F32) {
                    a.movss_rr(XMM1, XMM0); a.movss_rr(XMM0, XMM2);
                    if (is_inc) a.addss(XMM0, XMM1); else a.subss(XMM0, XMM1);
                } else {
                    a.movsd_rr(XMM1, XMM0); a.movsd_rr(XMM0, XMM2);
                    if (is_inc) a.addsd(XMM0, XMM1); else a.subsd(XMM0, XMM1);
                }
                a.pop(RCX);
                emit_store(lv.type_id, RCX, 0);
            } else {
                emit_load(lv.type_id, RAX, 0, lv.addr_space);
                if (lv.bit_width > 0) emit_bitfield_extract(lv.type_id, lv.bit_off, lv.bit_width);
                int64_t step = (env->types[lv.type_id].kind == TY_PTR) ? (int64_t)(env->types[env->types[lv.type_id].base].size ? env->types[env->types[lv.type_id].base].size : 1) : 1;
                if (!is_inc) step = -step;
                a.add_ri64(RAX, (int32_t)step);
                emit_cast(TID_I64, lv.type_id);
                a.pop(RCX);
                if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
                else emit_store(lv.type_id, RCX, 0, lv.addr_space);
            }
            return {lv.type_id, false, 0, 0};
        }
        return gen_postfix(depth + 1);
    }

    // Binary operator helper (LHS in RCX/XMM1, RHS in RAX/XMM0 -> result in RAX/XMM0)
    __device__ __noinline__ uint32_t emit_binary_op(uint8_t op, uint32_t ltid, uint32_t rtid) {
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];

        // 128-bit integer binary operations (e.g. Linux lib/math/div64.c `(u128)a * b` & `prod >> 64`!)
        bool l128 = (lt.kind == TY_I128 || lt.kind == TY_U128);
        bool r128 = (rt.kind == TY_I128 || rt.kind == TY_U128);
        if (l128 || r128) {
            uint32_t res128 = (lt.kind == TY_U128 || rt.kind == TY_U128) ? TID_U128 : TID_I128;
            if (op == TK_STAR) {
                // Full 64x64 -> 128-bit multiply (RDX:RAX = lo(LHS) * lo(RHS))
                if (l128) a.mov_rm64(RCX, RCX, 0);
                if (r128) a.mov_rm64(RAX, RAX, 0);
                a.mul64(RCX);
                int32_t s = alloc_stack(16, 16);
                a.mov_mr64(RBP, s, RAX);
                a.mov_mr64(RBP, s + 8, RDX);
                a.lea(RAX, RBP, s, 16);
                return res128;
            }
            if (op == TK_SHR && l128) {
                // 128-bit right shift by RAX (handles both < 64 and >= 64 cleanly!)
                if (r128) a.mov_rm64(RAX, RAX, 0);
                a.mov_rr64(R10, RCX); // R10 = &lhs
                a.mov_rr64(RCX, RAX); // RCX = shift amount
                a.cmp_ri64(RCX, 64);
                uint32_t j_ge64 = a.jcc_rel32(CC_AE);
                // shift < 64: lo = (lo >> c) | (hi << (64-c)), hi = hi >> c
                a.mov_rm64(RAX, R10, 0);
                a.shr_cl64(RAX);
                a.mov_rm64(RDX, R10, 8);
                a.shr_cl64(RDX);
                a.test_rr64(RCX, RCX);
                uint32_t j_done1 = a.jcc_rel32(CC_E);
                a.mov_ri64(R11, 64);
                a.sub_rr64(R11, RCX);
                a.mov_rr64(RCX, R11);
                a.mov_rm64(R11, R10, 8);
                a.shl_cl64(R11);
                a.or_rr64(RAX, R11);
                uint32_t j_done2 = a.jmp_rel32();
                a.patch_branch(j_ge64, a.pos);
                a.sub_ri64(RCX, 64);
                a.mov_rm64(RAX, R10, 8);
                a.shr_cl64(RAX);
                a.xor_rr32(RDX, RDX);
                a.patch_branch(j_done1, a.pos);
                a.patch_branch(j_done2, a.pos);
                int32_t s = alloc_stack(16, 16);
                a.mov_mr64(RBP, s, RAX);
                a.mov_mr64(RBP, s + 8, RDX);
                a.lea(RAX, RBP, s, 16);
                return res128;
            }
            // Fallback for other 128-bit ops: load low 64 bits and run 64-bit op
            if (l128) { a.mov_rm64(RCX, RCX, 0); ltid = (lt.kind == TY_U128) ? TID_U64 : TID_I64; }
            if (r128) { a.mov_rm64(RAX, RAX, 0); rtid = (rt.kind == TY_U128) ? TID_U64 : TID_I64; }
            uint32_t r64 = emit_binary_op(op, ltid, rtid);
            if (op >= TK_LT && op <= TK_NE) return r64;
            emit_cast(r64, res128);
            return res128;
        }

        // Pointer arithmetic!
        if (op == TK_PLUS && (lt.kind == TY_PTR || rt.kind == TY_PTR)) {
            if (lt.kind == TY_PTR) {
                uint32_t esz = env->types[lt.base].size;
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.add_rr64(RAX, RCX);
                return ltid;
            } else {
                uint32_t esz = env->types[rt.base].size;
                if (esz > 1) a.imul_rri64(RCX, RCX, (int32_t)esz);
                a.add_rr64(RAX, RCX);
                return rtid;
            }
        }
        if (op == TK_MINUS && lt.kind == TY_PTR) {
            if (rt.kind == TY_PTR) {
                // ptr - ptr -> ptrdiff_t (signed 64-bit) divided by sizeof(*ptr)
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
                uint32_t esz = env->types[lt.base].size;
                if (esz > 1) {
                    a.mov_ri64(RCX, esz);
                    a.cqo();
                    a.idiv64(RCX);
                }
                return TID_I64;
            } else {
                uint32_t esz = env->types[lt.base].size;
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.sub_rr64(RCX, RAX);
                a.mov_rr64(RAX, RCX);
                return ltid;
            }
        }

        // Floating-point arithmetic & comparisons
        if (ty_is_float(lt) || ty_is_float(rt)) {
            uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
            bool is_f32 = (env->types[ctid].kind == TY_F32);
            // Convert LHS (currently in RCX/XMM1) and RHS (RAX/XMM0) into XMM1 (LHS) and XMM0 (RHS)
            if (!ty_is_float(rt)) {
                a.movsd_rr(XMM2, XMM1); // preserve LHS
                emit_cast(rtid, ctid);  // RHS -> XMM0
                a.movsd_rr(XMM1, XMM2);
            } else if (rtid != ctid) {
                emit_cast(rtid, ctid);
            }
            if (!ty_is_float(lt)) {
                a.movsd_rr(XMM2, XMM0); // preserve RHS
                a.mov_rr64(RAX, RCX);
                emit_cast(ltid, ctid);  // LHS -> XMM0
                a.movsd_rr(XMM1, XMM0);
                a.movsd_rr(XMM0, XMM2);
            } else if (ltid != ctid) {
                a.movsd_rr(XMM2, XMM0);
                a.movsd_rr(XMM0, XMM1);
                emit_cast(ltid, ctid);
                a.movsd_rr(XMM1, XMM0);
                a.movsd_rr(XMM0, XMM2);
            }
            // Now XMM1 = LHS, XMM0 = RHS!
            switch (op) {
                case TK_PLUS:  if (is_f32) { a.addss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.addsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_MINUS: if (is_f32) { a.subss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.subsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_STAR:  if (is_f32) { a.mulss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.mulsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_SLASH: if (is_f32) { a.divss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.divsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
                case TK_EQ:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_E, RAX); a.setcc(CC_NP, RCX); a.and_rr64(RAX, RCX); return TID_I32;
                case TK_NE:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_NE, RAX); a.setcc(CC_P, RCX); a.or_rr64(RAX, RCX); return TID_I32;
                case TK_LT:
                    if (is_f32) a.ucomiss(XMM0, XMM1); else a.ucomisd(XMM0, XMM1); // RHS > LHS (false on NaN!)
                    a.setcc(CC_A, RAX); return TID_I32;
                case TK_LE:
                    if (is_f32) a.ucomiss(XMM0, XMM1); else a.ucomisd(XMM0, XMM1);
                    a.setcc(CC_AE, RAX); return TID_I32;
                case TK_GT:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_A, RAX); return TID_I32;
                case TK_GE:
                    if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                    a.setcc(CC_AE, RAX); return TID_I32;
                default: return ctid;
            }
        }

        // Shifts: result type is promoted LHS type (C99 §6.5.7)!
        if (op == TK_SHL || op == TK_SHR) {
            uint32_t pt = ty_int_promote(*env, ltid);
            a.mov_rr64(RDX, RAX); // shift count -> RDX
            a.mov_rr64(RAX, RCX); // LHS -> RAX
            emit_cast(ltid, pt);
            a.mov_rr64(RCX, RDX); // shift count -> CL
            bool is64 = (env->types[pt].size == 8);
            bool is_u = env->types[pt].is_unsigned != 0;
            if (op == TK_SHL) { if (is64) a.shl_cl64(RAX); else a.shl_cl32(RAX); }
            else {
                if (is64) { if (is_u) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
                else { if (is_u) a.shr_cl32(RAX); else a.sar_cl32(RAX); }
            }
            if (!is64 && !is_u) a.movsxd_rr(RAX, RAX);
            return pt;
        }

        // Integer / Pointer binary ops: usual arithmetic conversions (or 64-bit unsigned if ptrs)
        uint32_t ctid = (lt.kind == TY_PTR || rt.kind == TY_PTR) ? TID_U64 : ty_usual_arith(*env, ltid, rtid);
        bool is64 = (env->types[ctid].size == 8);
        bool is_u = env->types[ctid].is_unsigned != 0;

        // Ensure both operands properly extended to ctid
        if (is64) {
            if (!lt.is_unsigned && lt.size < 8) a.movsxd_rr(RCX, RCX);
            if (!rt.is_unsigned && rt.size < 8) a.movsxd_rr(RAX, RAX);
        }

        // LHS = RCX, RHS = RAX!
        switch (op) {
            case TK_PLUS:
                if (is64) a.add_rr64(RAX, RCX);
                else { a.add_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_MINUS:
                if (is64) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                else { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_STAR:
                if (is64) a.imul_rr64(RAX, RCX);
                else { a.imul_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_SLASH:
            case TK_PERCENT:
                a.mov_rr64(R10, RAX); // divisor -> R10
                a.mov_rr64(RAX, RCX); // dividend -> RAX
                if (is64) {
                    if (is_u) { a.xor_rr32(RDX, RDX); a.div64(R10); }
                    else { a.cqo(); a.idiv64(R10); }
                    if (op == TK_PERCENT) a.mov_rr64(RAX, RDX);
                } else {
                    if (is_u) { a.xor_rr32(RDX, RDX); a.div32(R10); }
                    else { a.cdq(); a.idiv32(R10); }
                    if (op == TK_PERCENT) a.mov_rr32(RAX, RDX);
                    if (!is_u) a.movsxd_rr(RAX, RAX);
                }
                return ctid;
            case TK_AMP:
                if (is64) a.and_rr64(RAX, RCX); else { a.and_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_CARET:
                if (is64) a.xor_rr64(RAX, RCX); else { a.xor_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_PIPE:
                if (is64) a.or_rr64(RAX, RCX); else { a.or_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            case TK_EQ: case TK_NE: case TK_LT: case TK_LE: case TK_GT: case TK_GE: {
                if (is64) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
                uint8_t cc = CC_E;
                if (op == TK_EQ) cc = CC_E;
                else if (op == TK_NE) cc = CC_NE;
                else if (op == TK_LT) cc = is_u ? CC_B  : CC_L;
                else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
                else if (op == TK_GT) cc = is_u ? CC_A  : CC_G;
                else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
                a.setcc(cc, RAX);
                return TID_I32;
            }
            default: return ctid;
        }
    }

    __device__ __forceinline__ int binop_prec_of(uint8_t op) const {
        switch (op) {
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            case TK_PLUS: case TK_MINUS:                  return 9;
            case TK_SHL:  case TK_SHR:                    return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_EQ: case TK_NE:                       return 6;
            case TK_AMP:                                  return 5;
            case TK_CARET:                                return 4;
            case TK_PIPE:                                 return 3;
            case TK_LAND:                                 return 2;
            case TK_LOR:                                  return 1;
            default: return 0;
        }
    }

    __device__ __forceinline__ uint32_t int_lit_type(uint64_t val, uint16_t fl) const {
        bool is_u = (fl & TF_UNSIGNED) != 0;
        bool is_l = wide_integer_suffix(*env, fl) != 0;
        if (is_l) return is_u ? TID_U64 : TID_I64;
        if (is_u) return (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
        if (val > 0x7FFFFFFFULL) return (val > 0xFFFFFFFFULL || !(fl & TF_HEX)) ? ((val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64) : TID_U32;
        return TID_I32;
    }

    // Peek pure integer constant leaf (literal, char, local enum, or parenthesized `((14))`) WITHOUT emitting IR!
    __device__ __noinline__ bool try_peek_imm_leaf_slow(uint32_t& out_next, int64_t& out_val, uint32_t& out_tid) const {
        uint8_t k = cur.kind();
        if (k == TK_CHAR) {
            if (cur.kind(1) == TK_LBRACK) return false;
            out_val = (int64_t)cur.tok_val();
            out_tid = TID_I32;
            out_next = cur.pos + 1u;
            return true;
        }
        if (k == TK_LPAREN) {
            const uint32_t* dm = cur.ts->d_match;
            if (!dm) return false;
            uint32_t outer_rp = __ldg(dm + cur.pos);
            if (outer_rp == UINT32_MAX || outer_rp >= cur.end || outer_rp <= cur.pos + 1u) return false;
            uint8_t ka = (outer_rp + 1u < cur.end) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
            if (ka == TK_LBRACK || ka == TK_DOT || ka == TK_ARROW || ka == TK_LPAREN || ka == TK_INC || ka == TK_DEC || ka == TK_LBRACE) return false;
            uint32_t in_s = cur.pos + 1u, in_e = outer_rp;
            while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN && __ldg(dm + in_s) == in_e - 1u) {
                in_s++; in_e--;
            }
            if (in_e != in_s + 1u) return false;
            uint8_t ik = __ldg(cur.kinds + in_s);
            if (ik == TK_INT) {
                uint64_t val = __ldg(cur.vals + in_s);
                out_val = (int64_t)val;
                out_tid = int_lit_type(val, __ldg(cur.ts->d_flags + in_s));
                out_next = outer_rp + 1u;
                return true;
            }
            if (ik == TK_CHAR) {
                out_val = (int64_t)__ldg(cur.vals + in_s);
                out_tid = TID_I32;
                out_next = outer_rp + 1u;
                return true;
            }
            if (ik == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + in_s), cur.src + __ldg(cur.offs + in_s), __ldg(cur.lens + in_s));
                if (li >= 0 && sc->locals[li].kind == 3) {
                    out_val = sc->locals[li].enum_val;
                    out_tid = sc->locals[li].type_id ? sc->locals[li].type_id : TID_I32;
                    out_next = outer_rp + 1u;
                    return true;
                }
            }
            return false;
        }
        if (k == TK_IDENT) {
            uint8_t k1 = cur.kind(1);
            if (k1 != TK_LBRACK && k1 != TK_DOT && k1 != TK_ARROW && k1 != TK_LPAREN && k1 != TK_INC && k1 != TK_DEC) {
                int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (li >= 0 && sc->locals[li].kind == 3) {
                    out_val = sc->locals[li].enum_val;
                    out_tid = sc->locals[li].type_id ? sc->locals[li].type_id : TID_I32;
                    out_next = cur.pos + 1u;
                    return true;
                }
            }
        }
        return false;
    }
    __device__ __forceinline__ bool try_peek_imm_leaf(uint32_t& out_next, int64_t& out_val, uint32_t& out_tid) const {
        uint8_t k = cur.kind();
        if (k == TK_INT) {
            if (cur.kind(1) == TK_LBRACK) return false;
            uint64_t val = cur.tok_val();
            out_val = (int64_t)val;
            out_tid = int_lit_type(val, cur.tok_flags());
            out_next = cur.pos + 1u;
            return true;
        }
        if (k == TK_LPAREN || k == TK_IDENT || k == TK_CHAR) return try_peek_imm_leaf_slow(out_next, out_val, out_tid);
        return false;
    }

    // Peek non-float local scalar variable leaf (`x` or `((x))`) WITHOUT emitting IR!
    __device__ __noinline__ bool try_peek_local_scalar_leaf_slow(uint32_t& out_next, int32_t& out_slot, uint32_t& out_tid) const {
        uint8_t k = cur.kind();
        uint32_t id_pos = UINT32_MAX, next_p = 0;
        if (k == TK_IDENT) {
            uint8_t k1 = cur.kind(1);
            if (k1 == TK_LBRACK || k1 == TK_DOT || k1 == TK_ARROW || k1 == TK_LPAREN || k1 == TK_INC || k1 == TK_DEC) return false;
            id_pos = cur.pos; next_p = cur.pos + 1u;
        } else if (k == TK_LPAREN) {
            const uint32_t* dm = cur.ts->d_match;
            if (!dm) return false;
            uint32_t outer_rp = __ldg(dm + cur.pos);
            if (outer_rp == UINT32_MAX || outer_rp >= cur.end || outer_rp <= cur.pos + 1u) return false;
            uint8_t ka = (outer_rp + 1u < cur.end) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
            if (ka == TK_LBRACK || ka == TK_DOT || ka == TK_ARROW || ka == TK_LPAREN || ka == TK_INC || ka == TK_DEC || ka == TK_LBRACE) return false;
            uint32_t in_s = cur.pos + 1u, in_e = outer_rp;
            while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN && __ldg(dm + in_s) == in_e - 1u) {
                in_s++; in_e--;
            }
            if (in_e != in_s + 1u || __ldg(cur.kinds + in_s) != TK_IDENT) return false;
            id_pos = in_s; next_p = outer_rp + 1u;
        } else {
            return false;
        }
        int32_t li = find_local(__ldg(cur.vals + id_pos), cur.src + __ldg(cur.offs + id_pos), __ldg(cur.lens + id_pos));
        if (li < 0 || sc->locals[li].kind != 0) return false;
        uint32_t tid = sc->locals[li].type_id;
        const TypeRec& lt = env->types[tid];
        if (lt.kind == TY_ARRAY || ty_is_agg(lt) || lt.kind == TY_VA_LIST || ty_is_float(lt) ||
            lt.kind == TY_I128 || lt.kind == TY_U128 || lt.kind == TY_VOID || lt.kind == TY_FUNC) return false;
        out_slot = sc->locals[li].rbp_off;
        out_tid  = tid;
        out_next = next_p;
        return true;
    }
    __device__ __forceinline__ bool try_peek_local_scalar_leaf(uint32_t& out_next, int32_t& out_slot, uint32_t& out_tid) const {
        uint8_t k = cur.kind();
        if (k != TK_IDENT && k != TK_LPAREN) return false;
        return try_peek_local_scalar_leaf_slow(out_next, out_slot, out_tid);
    }

    // Compile-time pure integer binary constant folder (e.g., `64 - (14)` -> `50`!)
    __device__ __noinline__ bool try_fold_int_const(uint8_t op, uint32_t ltid, int64_t lv, uint32_t rtid, int64_t rv,
                                                    int64_t& out_v, uint32_t& out_tid) const {
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];
        if (!ty_is_int(lt) || !ty_is_int(rt) || lt.size < 4 || rt.size < 4) return false;
        if (op == TK_SHL || op == TK_SHR) {
            uint32_t pt = ty_int_promote(*env, ltid);
            bool is64 = (env->types[pt].size == 8);
            bool is_u = (env->types[pt].is_unsigned != 0);
            if (rv < 0 || rv >= (is64 ? 64 : 32)) return false;
            if (is64) {
                out_v = (op == TK_SHL) ? (int64_t)((uint64_t)lv << rv)
                                       : (is_u ? (int64_t)((uint64_t)lv >> rv) : (lv >> rv));
            } else {
                uint32_t lu = (uint32_t)lv;
                if (op == TK_SHL) { uint32_t r = lu << rv; out_v = is_u ? (int64_t)r : (int64_t)(int32_t)r; }
                else out_v = is_u ? (int64_t)(lu >> rv) : (int64_t)((int32_t)lv >> rv);
            }
            out_tid = pt;
            return true;
        }
        if (op != TK_PLUS && op != TK_MINUS && op != TK_STAR && op != TK_AMP && op != TK_PIPE && op != TK_CARET &&
            (op < TK_LT || op > TK_NE)) return false;
        uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
        bool is64 = (env->types[ctid].size == 8);
        bool is_u = (env->types[ctid].is_unsigned != 0);
        uint64_t a64 = (lt.size < 8) ? (lt.is_unsigned ? (uint64_t)(uint32_t)lv : (uint64_t)(int64_t)(int32_t)lv) : (uint64_t)lv;
        uint64_t b64 = (rt.size < 8) ? (rt.is_unsigned ? (uint64_t)(uint32_t)rv : (uint64_t)(int64_t)(int32_t)rv) : (uint64_t)rv;
        if (op >= TK_LT && op <= TK_NE) {
            bool c = false;
            if (is64) {
                if (is_u) c = (op==TK_EQ)?(a64==b64):(op==TK_NE)?(a64!=b64):(op==TK_LT)?(a64<b64):(op==TK_LE)?(a64<=b64):(op==TK_GT)?(a64>b64):(a64>=b64);
                else { int64_t sa=(int64_t)a64, sb=(int64_t)b64; c = (op==TK_EQ)?(sa==sb):(op==TK_NE)?(sa!=sb):(op==TK_LT)?(sa<sb):(op==TK_LE)?(sa<=sb):(op==TK_GT)?(sa>sb):(sa>=sb); }
            } else {
                if (is_u) { uint32_t ua=(uint32_t)a64, ub=(uint32_t)b64; c = (op==TK_EQ)?(ua==ub):(op==TK_NE)?(ua!=ub):(op==TK_LT)?(ua<ub):(op==TK_LE)?(ua<=ub):(op==TK_GT)?(ua>ub):(ua>=ub); }
                else { int32_t sa=(int32_t)a64, sb=(int32_t)b64; c = (op==TK_EQ)?(sa==sb):(op==TK_NE)?(sa!=sb):(op==TK_LT)?(sa<sb):(op==TK_LE)?(sa<=sb):(op==TK_GT)?(sa>sb):(sa>=sb); }
            }
            out_v = c ? 1 : 0; out_tid = TID_I32; return true;
        }
        uint64_t res = 0;
        if (op == TK_PLUS) res = a64 + b64;
        else if (op == TK_MINUS) res = a64 - b64;
        else if (op == TK_STAR) res = a64 * b64;
        else if (op == TK_AMP) res = a64 & b64;
        else if (op == TK_PIPE) res = a64 | b64;
        else res = a64 ^ b64;
        if (!is64) res = is_u ? (uint64_t)(uint32_t)res : (uint64_t)(int64_t)(int32_t)res;
        out_v = (int64_t)res;
        out_tid = ctid;
        return true;
    }

    // Direct immediate-RHS binary op emission (RAX = LHS, rval = imm RHS -> RAX; ZERO PUSH/POP/MOV!)
    __device__ __forceinline__ bool try_emit_binary_op_imm(uint8_t op, uint32_t ltid, int64_t rval, uint32_t rtid, uint32_t& out_tid) {
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];
        if (!ty_is_int(rt)) return false;
        // Pointer +/- imm or ptr ==/!= 0
        if (lt.kind == TY_PTR) {
            if ((op == TK_PLUS || op == TK_MINUS) && rval >= -100000000LL && rval <= 100000000LL) {
                uint32_t esz = env->types[lt.base].size;
                int64_t scale = (esz > 1) ? (int64_t)esz : 1LL;
                if (scale <= 1048576LL) {
                    int64_t delta = rval * scale;
                    if (delta >= -2147483648LL && delta <= 2147483647LL) {
                        if (delta != 0) {
                            if (op == TK_PLUS) a.add_ri64(RAX, (int32_t)delta);
                            else a.sub_ri64(RAX, (int32_t)delta);
                        }
                        out_tid = ltid;
                        return true;
                    }
                }
            } else if ((op == TK_EQ || op == TK_NE) && rval == 0) {
                a.cmp_ri64(RAX, 0);
                a.setcc(op == TK_EQ ? CC_E : CC_NE, RAX);
                out_tid = TID_I32;
                return true;
            }
            return false;
        }
        if (!ty_is_int(lt)) return false;
        if (op == TK_SHL || op == TK_SHR) {
            uint32_t pt = ty_int_promote(*env, ltid);
            bool is64 = (env->types[pt].size == 8);
            bool is_u = (env->types[pt].is_unsigned != 0);
            if (rval < 0 || rval >= (is64 ? 64 : 32)) return false;
            emit_cast(ltid, pt);
            if (rval != 0) {
                if (is64) {
                    if (op == TK_SHL) a.shl_i64(RAX, (uint8_t)rval);
                    else if (is_u) a.shr_i64(RAX, (uint8_t)rval);
                    else a.sar_i64(RAX, (uint8_t)rval);
                } else {
                    if (op == TK_SHL) {
                        a.shl_i64(RAX, (uint8_t)rval);
                        if (is_u) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX);
                    } else if (is_u) {
                        a.mov_rr32(RAX, RAX);
                        a.shr_i64(RAX, (uint8_t)rval);
                    } else {
                        a.movsxd_rr(RAX, RAX);
                        a.sar_i64(RAX, (uint8_t)rval);
                    }
                }
            }
            out_tid = pt;
            return true;
        }
        if (op != TK_PLUS && op != TK_MINUS && op != TK_STAR && op != TK_AMP && op != TK_PIPE && op != TK_CARET &&
            (op < TK_LT || op > TK_NE)) return false;
        uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
        bool is64 = (env->types[ctid].size == 8);
        bool is_u = (env->types[ctid].is_unsigned != 0);
        int64_t imm64 = (rt.size < 8) ? (rt.is_unsigned ? (int64_t)(uint64_t)(uint32_t)rval : (int64_t)(int32_t)rval) : rval;
        if (is64 && (imm64 < -2147483648LL || imm64 > 2147483647LL)) return false;
        if (is64 && !lt.is_unsigned && lt.size < 8) a.movsxd_rr(RAX, RAX);
        int32_t imm32 = (int32_t)imm64;
        if (op == TK_PLUS) {
            if (is64) a.add_ri64(RAX, imm32); else { a.add_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_MINUS) {
            if (is64) a.sub_ri64(RAX, imm32); else { a.sub_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_STAR) {
            a.imul_rri64(RAX, RAX, imm32);
            if (!is64) { if (is_u) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_AMP) {
            if (is64) a.and_ri64(RAX, imm32); else { a.and_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_PIPE) {
            if (is64) a.or_ri64(RAX, imm32); else { a.or_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (op == TK_CARET) {
            if (is64) a.xor_ri64(RAX, imm32); else { a.xor_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
            out_tid = ctid; return true;
        }
        if (is64) a.cmp_ri64(RAX, imm32); else a.cmp_ri32(RAX, imm32);
        uint8_t cc = CC_E;
        if (op == TK_EQ) cc = CC_E;
        else if (op == TK_NE) cc = CC_NE;
        else if (op == TK_LT) cc = is_u ? CC_B  : CC_L;
        else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
        else if (op == TK_GT) cc = is_u ? CC_A  : CC_G;
        else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
        a.setcc(cc, RAX);
        out_tid = TID_I32;
        return true;
    }

    // Shared compact integer binary op emitter (+, -, *, <<, >>, &, |, ^, ==, !=, <, <=, >, >=)
    __device__ __forceinline__ uint32_t emit_binary_op_fast(uint8_t op, uint32_t ltid, uint32_t rtid) {
        const TypeRec& lt = env->types[ltid];
        const TypeRec& rt = env->types[rtid];
        if (ty_is_int(lt) && ty_is_int(rt)) {
            if (op == TK_SHL || op == TK_SHR) {
                uint32_t pt = ty_int_promote(*env, ltid);
                a.mov_rr64(RDX, RAX);
                a.mov_rr64(RAX, RCX);
                emit_cast(ltid, pt);
                a.mov_rr64(RCX, RDX);
                bool is64 = (env->types[pt].size == 8);
                bool is_u = env->types[pt].is_unsigned != 0;
                if (op == TK_SHL) { if (is64) a.shl_cl64(RAX); else a.shl_cl32(RAX); }
                else {
                    if (is64) { if (is_u) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
                    else { if (is_u) a.shr_cl32(RAX); else a.sar_cl32(RAX); }
                }
                if (!is64 && !is_u) a.movsxd_rr(RAX, RAX);
                return pt;
            }
            if (op == TK_PLUS || op == TK_MINUS || op == TK_STAR || op == TK_AMP || op == TK_CARET || op == TK_PIPE ||
                (op >= TK_LT && op <= TK_NE)) {
                uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
                bool is64 = (env->types[ctid].size == 8);
                bool is_u = env->types[ctid].is_unsigned != 0;
                if (is64) {
                    if (!lt.is_unsigned && lt.size < 8) a.movsxd_rr(RCX, RCX);
                    if (!rt.is_unsigned && rt.size < 8) a.movsxd_rr(RAX, RAX);
                }
                if (op == TK_PLUS) {
                    if (is64) a.add_rr64(RAX, RCX); else { a.add_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_MINUS) {
                    if (is64) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                    else { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_STAR) {
                    if (is64) a.imul_rr64(RAX, RCX); else { a.imul_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_AMP) {
                    if (is64) a.and_rr64(RAX, RCX); else { a.and_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_CARET) {
                    if (is64) a.xor_rr64(RAX, RCX); else { a.xor_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (op == TK_PIPE) {
                    if (is64) a.or_rr64(RAX, RCX); else { a.or_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                    return ctid;
                }
                if (is64) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
                uint8_t cc = CC_E;
                if (op == TK_EQ) cc = CC_E;
                else if (op == TK_NE) cc = CC_NE;
                else if (op == TK_LT) cc = is_u ? CC_B  : CC_L;
                else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
                else if (op == TK_GT) cc = is_u ? CC_A  : CC_G;
                else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
                a.setcc(cc, RAX);
                return TID_I32;
            }
        }
        return emit_binary_op(op, ltid, rtid);
    }

    __device__ __noinline__ bool try_emit_binary_op_imm_ni(uint8_t op, uint32_t ltid, int64_t rval, uint32_t rtid, uint32_t& out_tid) {
        return try_emit_binary_op_imm(op, ltid, rval, rtid, out_tid);
    }
    __device__ __noinline__ uint32_t emit_binary_op_fast_ni(uint8_t op, uint32_t ltid, uint32_t rtid) {
        return emit_binary_op_fast(op, ltid, rtid);
    }

    // Outlined Fast-Path C helper for `arr_or_ptr[imm | local | local +/- imm]` (keeps gen_binop compact in L1I!)
    __device__ __noinline__ bool try_gen_binop_arr_leaf(ExprVal& out_lhs) {
        uint32_t rb = __ldg(cur.ts->d_match + cur.pos + 1u);
        if (rb == UINT32_MAX || rb >= cur.end || (rb != cur.pos + 3u && rb != cur.pos + 5u)) return false;
        uint8_t ka = (rb + 1u < cur.end) ? __ldg(cur.kinds + rb + 1u) : TK_EOF;
        if (ka == TK_LBRACK || ka == TK_DOT || ka == TK_ARROW || ka == TK_LPAREN || ka == TK_INC || ka == TK_DEC) return false;
        uint8_t base_kind = 0; // 1=local_arr, 2=local_ptr, 3=global_arr
        int32_t base_slot = 0;
        uint32_t base_sid = 0, base_tid = 0;
        int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
        if (li >= 0) {
            if (sc->locals[li].kind == 0) {
                base_tid = sc->locals[li].type_id;
                uint8_t bk = env->types[base_tid].kind;
                if (bk == TY_ARRAY) { base_kind = 1; base_slot = sc->locals[li].rbp_off; }
                else if (bk == TY_PTR) { base_kind = 2; base_slot = sc->locals[li].rbp_off; }
            }
        } else {
            int32_t sid = find_global_sym_cached(cur.tok_val(), cur.tok_str(), cur.tok_len());
            if (sid >= 0 && env->syms[sid].kind == SYM_VAR && env->types[env->syms[sid].type_id].kind == TY_ARRAY) {
                base_kind = 3; base_sid = (uint32_t)sid; base_tid = env->syms[sid].type_id;
            }
        }
        if (base_kind == 0) return false;
        uint32_t elem_tid = env->types[base_tid].base;
        const TypeRec& et = env->types[elem_tid];
        if (ty_is_agg(et) || et.kind == TY_ARRAY || et.kind == TY_VA_LIST ||
            et.kind == TY_FUNC || et.kind == TY_VOID || et.size == 0) return false;
        uint32_t esz = et.size;
        uint8_t new_as = (base_kind == 2) ? et.addr_space : (env->types[base_tid].addr_space ? env->types[base_tid].addr_space : et.addr_space);
        uint32_t p_i = cur.pos + 2u;
        uint8_t k_i = __ldg(cur.kinds + p_i);
        bool handled_arr = false;
        if (rb == cur.pos + 3u && k_i == TK_INT) {
            uint64_t ic = __ldg(cur.vals + p_i);
            if (ic <= 0x100000ULL) {
                int64_t boff = (int64_t)ic * (int64_t)esz;
                if (boff <= 0x7FFFFFFFLL) {
                    if (base_kind == 1 && !new_as && (ka < TK_ASSIGN || ka > TK_OR_ASSIGN)) {
                        emit_load(elem_tid, RBP, base_slot + (int32_t)boff);
                    } else {
                        if (base_kind == 1) a.lea(RAX, RBP, base_slot, env->types[base_tid].size ? env->types[base_tid].size : 8u);
                        else if (base_kind == 2) a.mov_rm64(RAX, RBP, base_slot);
                        else emit_sym_addr(RAX, base_sid);
                        if (boff != 0) a.add_ri64(RAX, (int32_t)boff);
                        emit_load(elem_tid, RAX, 0, new_as);
                    }
                    handled_arr = true;
                }
            }
        } else if (k_i == TK_IDENT) {
            bool ok_idx = (rb == cur.pos + 3u);
            uint8_t op_i = 0; uint64_t dval = 0;
            if (!ok_idx && rb == cur.pos + 5u) {
                op_i = __ldg(cur.kinds + p_i + 1u);
                if ((op_i == TK_PLUS || op_i == TK_MINUS) && __ldg(cur.kinds + p_i + 2u) == TK_INT) {
                    dval = __ldg(cur.vals + p_i + 2u);
                    if (dval <= 0x7FFFFFFFULL) ok_idx = true;
                }
            }
            if (ok_idx) {
                int32_t ili = find_local(__ldg(cur.vals + p_i), cur.src + __ldg(cur.offs + p_i), __ldg(cur.lens + p_i));
                if (ili >= 0 && sc->locals[ili].kind == 0) {
                    uint32_t itid = sc->locals[ili].type_id;
                    const TypeRec& it = env->types[itid];
                    if (ty_is_int(it) && (op_i == 0 || !it.is_unsigned || it.size == 8)) {
                        emit_load(itid, RBP, sc->locals[ili].rbp_off);
                        if (op_i != 0 && dval != 0) {
                            if (op_i == TK_PLUS) a.add_ri64(RAX, (int32_t)dval);
                            else a.sub_ri64(RAX, (int32_t)dval);
                        }
                        if (esz == 8u) a.shl_i64(RAX, 3);
                        else if (esz == 4u) a.shl_i64(RAX, 2);
                        else if (esz == 2u) a.shl_i64(RAX, 1);
                        else if (esz > 1u) a.imul_rri64(RAX, RAX, (int32_t)esz);
                        if (base_kind == 1) a.lea(RCX, RBP, base_slot, env->types[base_tid].size ? env->types[base_tid].size : 8u);
                        else if (base_kind == 2) a.mov_rm64(RCX, RBP, base_slot);
                        else emit_sym_addr(RCX, base_sid);
                        a.add_rr64(RAX, RCX);
                        emit_load(elem_tid, RAX, 0, new_as);
                        handled_arr = true;
                    }
                }
            }
        }
        if (handled_arr) {
            cur.pos = rb + 1u;
            out_lhs = {elem_tid, true, 0, 0, new_as};
            return true;
        }
        return false;
    }

    __device__ __noinline__ void skip_logical_rhs(uint8_t stop_op) {
        // Skip tokens of an unevaluated `0 && rhs` or `1 || rhs` operand using O(1) d_match jumps!
        const uint32_t* dm = cur.ts->d_match;
        int pd = 0, bd = 0, sd = 0;
        while (cur.pos < cur.end) {
            uint8_t k = cur.kind();
            if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                if (dm) { uint32_t m = __ldg(dm + cur.pos); if (m != UINT32_MAX && m < cur.end) { cur.pos = m + 1; continue; } }
                if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                cur.pos++; continue;
            }
            if (k == TK_RPAREN) { if (pd == 0) break; pd--; cur.pos++; continue; }
            if (k == TK_RBRACE) { if (bd == 0) break; bd--; cur.pos++; continue; }
            if (k == TK_RBRACK) { if (sd == 0) break; sd--; cur.pos++; continue; }
            if (pd == 0 && bd == 0 && sd == 0) {
                if (k == TK_COMMA || k == TK_SEMI || k == TK_COLON || k == TK_QUEST ||
                    (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_LOR ||
                    (stop_op == TK_LAND && k == TK_LAND)) {
                    break;
                }
            }
            cur.pos++;
        }
    }

    struct BinFrame {
        uint8_t  kind;   // 0 = pending binary op (prec >= 3), 1 = opened non-cast '('
        uint8_t  op;     // kind==0: binary op
        uint8_t  prec;   // kind==0: operator precedence
        uint8_t  flags;  // kind==0: bit0=lfloat, bit1=lhs_in_imm; kind==1: saved a.overflow
        uint32_t u0;     // kind==0: decayed ltid;     kind==1: saved cur.end
        uint32_t u1;     // kind==0: push_ir_pos;      kind==1: outer_rp
        uint32_t u2;     // kind==0: after_push_pos;   kind==1: in_s
        uint32_t u3;     // kind==0: push_rel_s;       kind==1: ir_s
        int64_t  imm;    // kind==0: constant LHS val; kind==1: (save_la << 32) | rel_s
    };

    // Iterative non-recursive binary + parenthesized expression parser with direct imm/leaf emission & const folding!
    __device__ __noinline__ ExprVal gen_binop(int min_prec, int depth) {
        BinFrame stk[16];
        int sp = 0;
        uint32_t clause_tok_s = cur.pos;
        uint32_t lhs_ir_s  = a.pos;
        uint32_t lhs_rel_s = a.num_relocs;
        bool     lhs_ovf_s = a.overflow;
        int8_t   lhs_known_bool = -1;
        bool     has_runtime_lhs = false;
        bool     need_bool_norm  = false;

        ExprVal  lhs{TID_I32, false, 0, 0};
        bool     cur_is_imm = false;
        int64_t  cur_imm    = 0;
        uint32_t cur_imm_ir = 0;
        uint32_t product_end = UINT32_MAX;

    fetch_operand:
        product_end = UINT32_MAX;
        while (true) {
            uint32_t next_p = 0, tid_f = 0;
            int64_t  iv_f = 0;
            int32_t  slot_f = 0;
            if (try_peek_imm_leaf(next_p, iv_f, tid_f)) {
                cur_imm_ir = a.pos;
                a.mov_ri64(RAX, (uint64_t)iv_f);
                cur.pos = next_p;
                lhs = {tid_f, false, 0, 0};
                cur_is_imm = true;
                cur_imm = iv_f;
                break;
            }
            if (try_peek_local_scalar_leaf(next_p, slot_f, tid_f)) {
                emit_load(tid_f, RBP, slot_f);
                cur.pos = next_p;
                lhs = {tid_f, true, 0, 0};
                cur_is_imm = false;
                has_runtime_lhs = true;
                break;
            }
            // Fast-Path A: Unary `~`, `!`, `-`, `+` on immediate or local scalar leaf (e.g. `~(e)`, `-1`, `!x`!)
            {
                uint8_t uk = cur.kind();
                if (uk == TK_TILDE || uk == TK_BANG || uk == TK_MINUS || uk == TK_PLUS) {
                    uint32_t save_up = cur.pos;
                    cur.pos++;
                    if (try_peek_imm_leaf(next_p, iv_f, tid_f) && ty_is_int(env->types[tid_f])) {
                        uint32_t pt = ty_int_promote(*env, tid_f);
                        bool is64 = (env->types[pt].size == 8);
                        bool is_u = (env->types[pt].is_unsigned != 0);
                        int64_t rv = iv_f;
                        uint32_t rt_u = pt;
                        if (uk == TK_MINUS) {
                            rv = is64 ? (int64_t)(0ULL - (uint64_t)iv_f)
                                      : (is_u ? (int64_t)(uint32_t)(0u - (uint32_t)iv_f) : (int64_t)(int32_t)(0u - (uint32_t)iv_f));
                        } else if (uk == TK_TILDE) {
                            rv = is64 ? ~iv_f
                                      : (is_u ? (int64_t)(uint32_t)(~(uint32_t)iv_f) : (int64_t)(int32_t)(~(uint32_t)iv_f));
                        } else if (uk == TK_BANG) {
                            rv = (iv_f == 0) ? 1 : 0; rt_u = TID_I32;
                        }
                        cur_imm_ir = a.pos;
                        a.mov_ri64(RAX, (uint64_t)rv);
                        cur.pos = next_p;
                        lhs = {rt_u, false, 0, 0};
                        cur_is_imm = true;
                        cur_imm = rv;
                        break;
                    }
                    if (try_peek_local_scalar_leaf(next_p, slot_f, tid_f) &&
                        (ty_is_int(env->types[tid_f]) || (uk == TK_BANG && env->types[tid_f].kind == TY_PTR))) {
                        emit_load(tid_f, RBP, slot_f);
                        cur.pos = next_p;
                        if (uk == TK_BANG) {
                            a.test_rr64(RAX, RAX); a.setcc(CC_E, RAX);
                            lhs = {TID_I32, false, 0, 0};
                        } else {
                            uint32_t pt = ty_int_promote(*env, tid_f);
                            emit_cast(tid_f, pt);
                            bool is64 = (env->types[pt].size == 8);
                            bool is_u = (env->types[pt].is_unsigned != 0);
                            if (uk == TK_MINUS) { if (is64) a.neg64(RAX); else { a.neg32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); } }
                            else if (uk == TK_TILDE) { if (is64) a.not64(RAX); else { a.not32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); } }
                            lhs = {pt, false, 0, 0};
                        }
                        cur_is_imm = false;
                        has_runtime_lhs = true;
                        break;
                    }
                    cur.pos = save_up;
                }
            }
            // Fast-Path B: `local_ptr->field` & `local_struct.field` (0 ABI calls, zero-rewind compatible on `->`!)
            if (cur.kind() == TK_IDENT && (cur.kind(1) == TK_ARROW || cur.kind(1) == TK_DOT) && cur.kind(2) == TK_IDENT) {
                bool is_arr = (cur.kind(1) == TK_ARROW);
                uint8_t k3 = cur.kind(3);
                if (k3 != TK_LBRACK && k3 != TK_DOT && k3 != TK_ARROW && k3 != TK_LPAREN && k3 != TK_INC && k3 != TK_DEC &&
                    (is_arr || k3 < TK_ASSIGN || k3 > TK_OR_ASSIGN)) {
                    int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                    if (li >= 0 && sc->locals[li].kind == 0) {
                        uint32_t btid = sc->locals[li].type_id;
                        uint32_t stid = UINT32_MAX;
                        if (is_arr && env->types[btid].kind == TY_PTR) stid = env->types[btid].base;
                        else if (!is_arr && ty_is_agg(env->types[btid])) stid = btid;
                        if (stid != UINT32_MAX) {
                            FieldRec f{}; uint32_t ex = 0;
                            if (find_field_cached(stid, cur.tok_val(2), cur.tok_str(2), cur.tok_len(2), f, ex) &&
                                f.bit_width == 0 && f.type_id < env->max_types) {
                                const TypeRec& ft = env->types[f.type_id];
                                if (!ty_is_agg(ft) && ft.kind != TY_ARRAY && ft.kind != TY_VA_LIST &&
                                    ft.kind != TY_FUNC && ft.kind != TY_VOID) {
                                    uint32_t off = f.offset + ex;
                                    uint8_t new_as = is_arr ? env->types[stid].addr_space : 0;
                                    if (!new_as) new_as = ft.addr_space;
                                    if (is_arr) {
                                        a.mov_rm64(RAX, RBP, sc->locals[li].rbp_off);
                                        if (off > 0) a.add_ri64(RAX, (int32_t)off);
                                        emit_load(f.type_id, RAX, 0, new_as);
                                    } else {
                                        emit_load(f.type_id, RBP, sc->locals[li].rbp_off + (int32_t)off);
                                    }
                                    cur.pos += 3u;
                                    lhs = {f.type_id, true, 0, 0, new_as};
                                    cur_is_imm = false;
                                    has_runtime_lhs = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            // Fast-Path C (outlined): `arr_or_ptr[imm | local | local +/- imm]`
            if (cur.kind() == TK_IDENT && cur.kind(1) == TK_LBRACK && cur.ts->d_match) {
                if (try_gen_binop_arr_leaf(lhs)) {
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    break;
                }
            }
            // Fast-Path D: Direct global function call `foo(...)` from gen_binop (skips gen_unary + gen_postfix + gen_primary!)
            if (cur.kind() == TK_IDENT && cur.kind(1) == TK_LPAREN && cur.ts->d_match) {
                uint32_t rp = __ldg(cur.ts->d_match + cur.pos + 1u);
                if (rp != UINT32_MAX && rp < cur.end) {
                    uint8_t ka = (rp + 1u < cur.end) ? __ldg(cur.kinds + rp + 1u) : TK_EOF;
                    if (ka != TK_LBRACK && ka != TK_DOT && ka != TK_ARROW && ka != TK_LPAREN && ka != TK_INC && ka != TK_DEC) {
                        uint64_t fh = cur.tok_val();
                        const char* fnm = cur.tok_str();
                        uint32_t fnl = cur.tok_len();
                        if (find_local(fh, fnm, fnl) < 0) {
                            int32_t fsid = find_global_sym_cached(fh, fnm, fnl);
                            if (fsid >= 0 && env->syms[fsid].kind == SYM_FUNC) {
                                cur.pos++;
                                lhs = gen_call(env->syms[fsid].type_id, fsid, depth + 1);
                                cur_is_imm = false;
                                has_runtime_lhs = true;
                                break;
                            }
                        }
                    }
                }
            }
            if (cur.kind() == TK_LPAREN && cur.ts->d_match && sp < 15) {
                const uint32_t* dm = cur.ts->d_match;
                uint32_t outer_rp = __ldg(dm + cur.pos);
                if (outer_rp != UINT32_MAX && outer_rp < cur.end && outer_rp > cur.pos + 1u) {
                    uint8_t ka = (outer_rp + 1u < cur.end) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
                    if (ka != TK_LBRACK && ka != TK_DOT && ka != TK_ARROW && ka != TK_LPAREN &&
                        ka != TK_INC && ka != TK_DEC && ka != TK_LBRACE) {
                        // O(1) Memo shortcut for pure compile-time boolean parenthesized expressions!
                        if (outer_rp > cur.pos + 16u) {
                            const ConstMemoEntry& m1 = sc->const_memo[memo_idx(cur.pos, outer_rp + 1u)];
                            if (m1.epoch == const_memo_epoch && m1.s == cur.pos && m1.e == outer_rp + 1u &&
                                m1.status == 1u && m1.is_bool_expr == 1u) {
                                cur_imm_ir = a.pos;
                                a.mov_ri32(RAX, (uint32_t)m1.val);
                                cur.pos = outer_rp + 1u;
                                lhs = {TID_I32, false, 0, 0};
                                cur_is_imm = true;
                                cur_imm = m1.val;
                                break;
                            }
                            const ConstMemoEntry& m2 = sc->const_memo[memo_idx(cur.pos + 1u, outer_rp)];
                            if (m2.epoch == const_memo_epoch && m2.s == cur.pos + 1u && m2.e == outer_rp &&
                                m2.status == 1u && m2.is_bool_expr == 1u) {
                                cur_imm_ir = a.pos;
                                a.mov_ri32(RAX, (uint32_t)m2.val);
                                cur.pos = outer_rp + 1u;
                                lhs = {TID_I32, false, 0, 0};
                                cur_is_imm = true;
                                cur_imm = m2.val;
                                break;
                            }
                        }
                        uint32_t in_s = cur.pos + 1u, in_e = outer_rp;
                        while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN && __ldg(dm + in_s) == in_e - 1u) {
                            in_s++; in_e--;
                        }
                        uint8_t ik = __ldg(cur.kinds + in_s);
                        bool def_expr = (ik == TK_LPAREN || ik == TK_INT || ik == TK_CHAR || ik == TK_MINUS ||
                                         ik == TK_PLUS || ik == TK_TILDE || ik == TK_BANG || ik == TK_STAR || ik == TK_AMP);
                        if (!def_expr && ik == TK_IDENT) {
                            int32_t li = find_local(__ldg(cur.vals + in_s), cur.src + __ldg(cur.offs + in_s), __ldg(cur.lens + in_s));
                            if (li >= 0 && sc->locals[li].kind != 2) def_expr = true;
                        }
                        if (def_expr) {
                            uint32_t save_la = ((num_labels & 0xFFFFu) << 16) ^ (asm_seq & 0xFFFFu);
                            int64_t packed = (int64_t)(((uint64_t)save_la << 32) | (uint64_t)a.num_relocs);
                            stk[sp++] = {1, 0, 0, a.overflow ? (uint8_t)1u : (uint8_t)0u,
                                         cur.end, outer_rp, in_s, a.pos, packed};
                            cur.pos = in_s;
                            cur.end = in_e;
                            continue;
                        }
                    }
                }
            }
            lhs = gen_unary(depth + 1);
            cur_is_imm = false;
            has_runtime_lhs = true;
            break;
        }

        while (true) {
            uint8_t op = (cur.pos < cur.end) ? cur.kind() : TK_EOF;
            int prec = binop_prec_of(op);

            // Step 2A: Reduce pending binary ops with precedence >= prec (or all if prec < 3)
            while (sp > 0 && stk[sp - 1].kind == 0 && (prec < 3 || stk[sp - 1].prec >= prec)) {
                const BinFrame& f = stk[--sp];
                // A closing parenthesis emits no instructions, so the
                // product can remain live across nested expression frames.
                bool use_product = product_end==a.pos;
                product_end=UINT32_MAX;
                uint32_t rtid = ty_decay(*env, lhs.type_id);
                bool lhs_in_imm = (f.flags & 2u) != 0;
                bool lfloat     = (f.flags & 1u) != 0;
                if (lhs_in_imm) {
                    int64_t fv = 0; uint32_t ftid = 0;
                    if (cur_is_imm && try_fold_int_const(f.op, f.u0, f.imm, rtid, cur_imm, fv, ftid)) {
                        a.pos = cur_imm_ir;
                        a.mov_ri64(RAX, (uint64_t)fv);
                        lhs = {ftid, false, 0, 0};
                        cur_imm = fv;
                        continue;
                    }
                    a.mov_ri64(RCX, (uint64_t)f.imm);
                } else {
                    uint32_t imm_res_tid = 0;
                    if (!lfloat && cur_is_imm && cur_imm_ir == f.u2 && a.num_relocs == f.u3 && !a.overflow) {
                        uint32_t save_p = a.pos;
                        a.pos = f.u1;
                        if (try_emit_binary_op_imm_ni(f.op, f.u0, cur_imm, rtid, imm_res_tid)) {
                            lhs = {imm_res_tid, false, 0, 0};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            continue;
                        }
                        a.pos = save_p;
                    }
                    if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
                    else a.pop(RCX);
                }
                // MSVC /fp:strict accumulates into the already rounded
                // product. SSE operand order determines the surviving NaN
                // when both the product and the addend are NaNs.
                if (use_product && win64() && f.op==TK_PLUS && lfloat && f.u0==rtid) {
                    if (env->types[rtid].kind==TY_F32) a.addss(XMM0,XMM1);
                    else a.addsd(XMM0,XMM1);
                    lhs={rtid,false,0,0};
                    cur_is_imm=false;
                    has_runtime_lhs=true;
                    continue;
                }
                uint32_t res_tid = emit_binary_op_fast_ni(f.op, f.u0, rtid);
                if (f.op==TK_STAR && (res_tid==TID_F32 || res_tid==TID_F64)) product_end=a.pos;
                lhs = {res_tid, false, 0, 0};
                cur_is_imm = false;
                has_runtime_lhs = true;
            }

            // Step 2B: Close opened parenthesized frame `kind == 1`
            if (sp > 0 && stk[sp - 1].kind == 1) {
                if (cur.pos >= cur.end) {
                    const BinFrame& f = stk[--sp];
                    cur.end = f.u0;
                    cur.pos = f.u1 + 1u;
                    continue;
                }
                if (prec < 3) {
                    const BinFrame& f = stk[--sp];
                    uint32_t saved_end = f.u0;
                    uint32_t outer_rp  = f.u1;
                    uint32_t in_s      = f.u2;
                    uint32_t ir_s      = f.u3;
                    uint32_t rel_s     = (uint32_t)((uint64_t)f.imm & 0xFFFFFFFFULL);
                    uint32_t save_la   = (uint32_t)((uint64_t)f.imm >> 32);
                    uint32_t cur_la    = ((num_labels & 0xFFFFu) << 16) ^ (asm_seq & 0xFFFFu);
                    if (op == TK_QUEST) {
                        lhs = gen_cond_tail(lhs, in_s, ir_s, rel_s, f.flags != 0, depth);
                        while (cur.match(TK_COMMA)) lhs = gen_assign(depth + 1);
                    } else if (op == TK_COMMA) {
                        while (cur.match(TK_COMMA)) lhs = gen_assign(depth + 1);
                    } else if (cur_la == save_la) {
                        a.pos = ir_s; a.num_relocs = rel_s; a.overflow = (f.flags != 0);
                        cur.pos = in_s;
                        lhs = gen_expr(depth + 1);
                    } else {
                        while (cur.pos < cur.end && (cur.kind() == TK_LAND || cur.kind() == TK_LOR)) {
                            bool is_and = (cur.kind() == TK_LAND);
                            cur.pos++;
                            uint32_t j_sc = emit_branch_cond(ty_decay(*env, lhs.type_id), is_and);
                            ExprVal rv = gen_binop(is_and ? 3 : 2, depth + 1);
                            uint32_t j_sc2 = emit_branch_cond(ty_decay(*env, rv.type_id), is_and);
                            a.mov_ri32(RAX, is_and ? 1 : 0);
                            uint32_t j_end = a.jmp_rel32();
                            a.patch_branch(j_sc, a.pos); a.patch_branch(j_sc2, a.pos);
                            a.mov_ri32(RAX, is_and ? 0 : 1);
                            a.patch_branch(j_end, a.pos);
                            lhs = {TID_I32, false, 0, 0};
                        }
                        if (cur.kind() == TK_QUEST) lhs = gen_cond_tail(lhs, in_s, ir_s, rel_s, f.flags != 0, depth);
                        while (cur.match(TK_COMMA)) lhs = gen_assign(depth + 1);
                    }
                    cur.end = saved_end;
                    cur.pos = outer_rp + 1u;
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    continue;
                }
            }

            // Step 2C: Top-level exit or `&&` / `||`
            if (sp == 0) {
                if (prec == 0 || prec < min_prec) break;
                if (op == TK_LAND) {
                    uint32_t lhs_tok_e = cur.pos;
                    cur.pos++;
                    uint32_t ltid = ty_decay(*env, lhs.type_id);
                    int64_t lcv = 0;
                    bool lknown = (lhs_known_bool >= 0);
                    if (lknown) lcv = lhs_known_bool;
                    else if (!has_runtime_lhs && cur_is_imm) { lcv = cur_imm; lknown = true; }
                    else if (!has_runtime_lhs && a.try_get_single_imm(lhs_ir_s, lcv)) lknown = true;
                    else if ((!has_runtime_lhs || is_kernel_model() || (lhs_tok_e - clause_tok_s <= 4u)) &&
                             if_cond_maybe_const(clause_tok_s, lhs_tok_e) &&
                             is_range_const_bool(clause_tok_s, lhs_tok_e, lcv)) lknown = true;
                    if (lknown && lcv == 0) {
                        if (!has_runtime_lhs) {
                            a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                            cur_imm_ir = a.pos;
                            a.mov_ri32(RAX, 0);
                            cur_is_imm = true; cur_imm = 0;
                        } else cur_is_imm = false;
                        skip_logical_rhs(TK_LAND);
                        lhs = {TID_I32, false, 0, 0};
                        lhs_known_bool = 0;
                        need_bool_norm = false;
                        clause_tok_s = cur.pos;
                        continue;
                    }
                    if (lknown && lcv != 0 && !has_runtime_lhs) {
                        a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                        clause_tok_s = cur.pos;
                        lhs = gen_binop(prec + 1, depth + 1);
                        lhs_known_bool = -1;
                        cur_is_imm = false;
                        need_bool_norm = true;
                        continue;
                    }
                    lhs_known_bool = -1;
                    need_bool_norm = false;
                    uint32_t j_false = emit_branch_cond(ltid, true);
                    clause_tok_s = cur.pos;
                    ExprVal rhs = gen_binop(prec + 1, depth + 1);
                    uint32_t j_false2 = emit_branch_cond(ty_decay(*env, rhs.type_id), true);
                    a.mov_ri32(RAX, 1);
                    uint32_t j_end = a.jmp_rel32();
                    a.patch_branch(j_false, a.pos);
                    a.patch_branch(j_false2, a.pos);
                    a.mov_ri32(RAX, 0);
                    a.patch_branch(j_end, a.pos);
                    lhs = {TID_I32, false, 0, 0};
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    continue;
                }
                if (op == TK_LOR) {
                    uint32_t lhs_tok_e = cur.pos;
                    cur.pos++;
                    uint32_t ltid = ty_decay(*env, lhs.type_id);
                    int64_t lcv = 0;
                    bool lknown = (lhs_known_bool >= 0);
                    if (lknown) lcv = lhs_known_bool;
                    else if (!has_runtime_lhs && cur_is_imm) { lcv = cur_imm; lknown = true; }
                    else if (!has_runtime_lhs && a.try_get_single_imm(lhs_ir_s, lcv)) lknown = true;
                    else if ((!has_runtime_lhs || is_kernel_model() || (lhs_tok_e - clause_tok_s <= 4u)) &&
                             if_cond_maybe_const(clause_tok_s, lhs_tok_e) &&
                             is_range_const_bool(clause_tok_s, lhs_tok_e, lcv)) lknown = true;
                    if (lknown && lcv != 0) {
                        if (!has_runtime_lhs) {
                            a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                            cur_imm_ir = a.pos;
                            a.mov_ri32(RAX, 1);
                            cur_is_imm = true; cur_imm = 1;
                        } else cur_is_imm = false;
                        skip_logical_rhs(TK_LOR);
                        lhs = {TID_I32, false, 0, 0};
                        lhs_known_bool = 1;
                        need_bool_norm = false;
                        clause_tok_s = cur.pos;
                        continue;
                    }
                    if (lknown && lcv == 0 && !has_runtime_lhs) {
                        a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                        clause_tok_s = cur.pos;
                        lhs = gen_binop(prec + 1, depth + 1);
                        lhs_known_bool = -1;
                        cur_is_imm = false;
                        need_bool_norm = true;
                        continue;
                    }
                    lhs_known_bool = -1;
                    need_bool_norm = false;
                    uint32_t j_true = emit_branch_cond(ltid, false);
                    clause_tok_s = cur.pos;
                    ExprVal rhs = gen_binop(prec + 1, depth + 1);
                    uint32_t j_true2 = emit_branch_cond(ty_decay(*env, rhs.type_id), false);
                    a.mov_ri32(RAX, 0);
                    uint32_t j_end = a.jmp_rel32();
                    a.patch_branch(j_true, a.pos);
                    a.patch_branch(j_true2, a.pos);
                    a.mov_ri32(RAX, 1);
                    a.patch_branch(j_end, a.pos);
                    lhs = {TID_I32, false, 0, 0};
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    continue;
                }
                lhs_known_bool = -1;
                need_bool_norm = false;
            }

            // Binary operator with prec >= 3
            cur.pos++;
            uint32_t ltid = ty_decay(*env, lhs.type_id);

            // Fast-Path 1: Direct Immediate-RHS leaf with next_prec <= prec (ZERO PUSH/POP!)
            {
                uint32_t imm_next = 0, rtid = 0; int64_t rval = 0;
                if (try_peek_imm_leaf(imm_next, rval, rtid)) {
                    uint8_t nk = (imm_next < cur.end) ? __ldg(cur.kinds + imm_next) : TK_EOF;
                    if (binop_prec_of(nk) <= prec) {
                        int64_t fv = 0; uint32_t ftid = 0;
                        if (cur_is_imm && try_fold_int_const(op, ltid, cur_imm, rtid, rval, fv, ftid)) {
                            a.pos = cur_imm_ir;
                            a.mov_ri64(RAX, (uint64_t)fv);
                            cur.pos = imm_next;
                            lhs = {ftid, false, 0, 0};
                            cur_imm = fv;
                            continue;
                        }
                        if (try_emit_binary_op_imm_ni(op, ltid, rval, rtid, ftid)) {
                            cur.pos = imm_next;
                            lhs = {ftid, false, 0, 0};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            continue;
                        }
                    }
                }
            }

            // Fast-Path 2: Direct Local-Scalar-RHS leaf with next_prec <= prec (ZERO PUSH/POP!)
            if (!ty_is_float(env->types[ltid]) && env->types[ltid].kind != TY_I128 && env->types[ltid].kind != TY_U128) {
                uint32_t loc_next = 0, loc_tid = 0; int32_t loc_slot = 0;
                if (try_peek_local_scalar_leaf(loc_next, loc_slot, loc_tid)) {
                    uint8_t nk = (loc_next < cur.end) ? __ldg(cur.kinds + loc_next) : TK_EOF;
                    if (binop_prec_of(nk) <= prec) {
                        a.mov_rr64(RCX, RAX);
                        emit_load(loc_tid, RBP, loc_slot);
                        cur.pos = loc_next;
                        uint32_t res_tid = emit_binary_op_fast_ni(op, ltid, ty_decay(*env, loc_tid));
                        lhs = {res_tid, false, 0, 0};
                        cur_is_imm = false;
                        has_runtime_lhs = true;
                        continue;
                    }
                }
            }

            // General Path: push pending binary op onto iterative stack (or recurse if stack full)
            bool lfloat = ty_is_float(env->types[ltid]);
            if (sp < 15) {
                if (!lfloat && cur_is_imm && ty_is_int(env->types[ltid]) && env->types[ltid].size >= 4 && !a.overflow) {
                    a.pos = cur_imm_ir;
                    stk[sp++] = {0, op, (uint8_t)prec, 2u, ltid, 0, 0, 0, cur_imm};
                } else {
                    uint32_t push_ir = a.pos;
                    uint32_t push_rel = a.num_relocs;
                    if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
                    else a.push(RAX);
                    uint32_t after_push = a.pos;
                    stk[sp++] = {0, op, (uint8_t)prec, lfloat ? (uint8_t)1u : (uint8_t)0u, ltid, push_ir, after_push, push_rel, 0};
                    has_runtime_lhs = true;
                }
                goto fetch_operand;
            }
            if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
            else a.push(RAX);
            ExprVal rhs = gen_binop(prec + 1, depth + 1);
            uint32_t rtid = ty_decay(*env, rhs.type_id);
            if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
            else a.pop(RCX);
            lhs = {emit_binary_op_fast_ni(op, ltid, rtid), false, 0, 0};
            cur_is_imm = false;
            has_runtime_lhs = true;
        }

        if (need_bool_norm) {
            uint32_t j_zero = emit_branch_cond(ty_decay(*env, lhs.type_id), true);
            a.mov_ri32(RAX, 1);
            uint32_t j_end = a.jmp_rel32();
            a.patch_branch(j_zero, a.pos);
            a.mov_ri32(RAX, 0);
            a.patch_branch(j_end, a.pos);
            lhs = {TID_I32, false, 0, 0};
        }
        return lhs;
    }

    __device__ __noinline__ ExprVal gen_cond_tail(ExprVal c, uint32_t cond_s, uint32_t ir_s, uint32_t rel_s, bool ovf_s, int depth) {
        uint32_t qpos = cur.pos;
        cur.pos++; // consume '?'
        {
            int64_t cv = 0;
            bool is_const_c = a.try_get_single_imm(ir_s, cv) ||
                              ((is_kernel_model() || (qpos - cond_s <= 8u)) && is_range_pure_const(cond_s, qpos, cv));
            if (is_const_c) {
                a.pos = ir_s; a.num_relocs = rel_s; a.overflow = ovf_s;
                if (cv != 0) {
                    ExprVal tv;
                    if (cur.kind() == TK_COLON) { a.mov_ri64(RAX, (uint64_t)cv); tv = {TID_I64, false, 0, 0}; }
                    else tv = gen_expr(depth + 1);
                    cur.match(TK_COLON);
                    skip_dead_expr(TK_COMMA, TK_RPAREN);
                    return tv;
                } else {
                    skip_dead_expr(TK_COLON, TK_EOF);
                    cur.match(TK_COLON);
                    return gen_cond(depth + 1);
                }
            }
        }

        uint32_t j_false = emit_branch_cond(ty_decay(*env, c.type_id), true);
        ExprVal tv;
        if (cur.kind() == TK_COLON) {
            tv = c;
        } else {
            tv = gen_expr(depth + 1);
        }
        uint32_t ttid = ty_decay(*env, tv.type_id);
        cur.match(TK_COLON);

        uint32_t j_end = a.jmp_rel32();
        a.patch_branch(j_false, a.pos);
        ExprVal fv = gen_cond(depth + 1);
        uint32_t ftid = ty_decay(*env, fv.type_id);

        uint32_t res_tid = ttid;
        if (env->types[ttid].kind == TY_VOID || env->types[ftid].kind == TY_VOID) {
            res_tid = TID_VOID;
        } else if (ty_is_arith(env->types[ttid]) && ty_is_arith(env->types[ftid]) && ttid != ftid) {
            res_tid = ty_usual_arith(*env, ttid, ftid);
            if (ftid != res_tid) emit_cast(ftid, res_tid);
            if (ttid != res_tid) {
                uint32_t j_skip_fix = a.jmp_rel32();
                a.patch_branch(j_end, a.pos);
                emit_cast(ttid, res_tid);
                a.patch_branch(j_skip_fix, a.pos);
                return {res_tid, false, 0, 0};
            }
        } else if (env->types[ttid].kind == TY_PTR && env->types[ftid].kind != TY_PTR) {
            res_tid = ttid;
        } else if (env->types[ftid].kind == TY_PTR && env->types[ttid].kind != TY_PTR) {
            res_tid = ftid;
        }
        a.patch_branch(j_end, a.pos);
        return {res_tid, false, 0, 0};
    }

    __device__ __forceinline__ ExprVal gen_cond(int depth) {
        uint32_t cond_s = cur.pos;
        uint32_t ir_s = a.pos, rel_s = a.num_relocs; bool ovf_s = a.overflow;
        ExprVal c = gen_binop(1, depth + 1);
        if (cur.kind() != TK_QUEST) return c;
        return gen_cond_tail(c, cond_s, ir_s, rel_s, ovf_s, depth);
    }

    __device__ __noinline__ ExprVal gen_assign(int depth) {
        // Arch E Fast-Path: direct stack-local scalar assignment `x = rhs` / `(x) = rhs` / `x op= rhs` / `(x) op= rhs`!
        // Zero rewind, zero IR_LEA [RBP+slot], zero outer PUSH/POP -> unlocks RegAlloc for EVERY local!
        {
            uint32_t id_pos = UINT32_MAX, op_pos = UINT32_MAX;
            uint8_t k0 = cur.kind();
            if (k0 == TK_IDENT) {
                uint8_t k1 = cur.kind(1);
                if (k1 >= TK_ASSIGN && k1 <= TK_OR_ASSIGN) { id_pos = cur.pos; op_pos = cur.pos + 1u; }
            } else if (k0 == TK_LPAREN && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_RPAREN) {
                uint8_t k3 = cur.kind(3);
                if (k3 >= TK_ASSIGN && k3 <= TK_OR_ASSIGN) { id_pos = cur.pos + 1u; op_pos = cur.pos + 3u; }
            }
            if (id_pos != UINT32_MAX) {
                uint8_t op = __ldg(cur.kinds + op_pos);
                int32_t li = find_local(__ldg(cur.vals + id_pos), cur.src + __ldg(cur.offs + id_pos), __ldg(cur.lens + id_pos));
                if (li >= 0 && sc->locals[li].kind == 0) {
                    uint32_t ltid = sc->locals[li].type_id;
                    const TypeRec& lt = env->types[ltid];
                    if (!ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                        lt.kind != TY_FUNC && lt.kind != TY_VOID) {
                        if (sc->locals[li].known_kind == 1) const_memo_epoch++;
                        if (sc->locals[li].known_kind != 3 && sc->locals[li].known_kind != 4) sc->locals[li].known_kind = 0;
                        int32_t slot = sc->locals[li].rbp_off;
                        cur.pos = op_pos + 1u; // consume ident (and optional parens) + assign op
                        if (op == TK_ASSIGN) {
                            uint32_t rs = cur.pos;
                            ExprVal rhs{TID_I32, false, 0, 0};
                            bool fast_imm = false, fast_loc = false;
                            int64_t r_iv = 0; uint32_t r_next = 0, r_tid = 0; int32_t r_slot = 0;
                            if (try_peek_imm_leaf(r_next, r_iv, r_tid)) {
                                uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                    a.mov_ri64(RAX, (uint64_t)r_iv);
                                    cur.pos = r_next;
                                    rhs = {r_tid, false, 0, 0};
                                    fast_imm = true;
                                }
                            }
                            if (!fast_imm && try_peek_local_scalar_leaf(r_next, r_slot, r_tid)) {
                                uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                    emit_load(r_tid, RBP, r_slot);
                                    cur.pos = r_next;
                                    rhs = {r_tid, true, 0, 0};
                                    fast_loc = true;
                                }
                            }
                            uint32_t rhs_ir_s = a.pos;
                            if (!fast_imm && !fast_loc) {
                                rhs = gen_assign(depth + 1);
                            }
                            uint32_t re = cur.pos;
                            if (branch_depth == 0 && !ty_is_float(lt)) {
                                int64_t rcv = 0;
                                if (fast_imm) {
                                    sc->locals[li].known_kind = 1;
                                    sc->locals[li].enum_val   = r_iv;
                                    register_const_local((uint32_t)li);
                                } else if (!fast_loc && a.try_get_single_imm(rhs_ir_s, rcv)) {
                                    sc->locals[li].known_kind = 1;
                                    sc->locals[li].enum_val   = rcv;
                                    register_const_local((uint32_t)li);
                                } else if (!fast_loc && (re - rs <= 48u) && is_kernel_model() && is_range_const_bool(rs, re, rcv)) {
                                    sc->locals[li].known_kind = 1;
                                    sc->locals[li].enum_val   = rcv;
                                    register_const_local((uint32_t)li);
                                }
                            }
                            uint32_t rtid = ty_decay(*env, rhs.type_id);
                            emit_cast(rtid, ltid);
                            emit_store(ltid, RBP, slot);
                            return {ltid, false, 0, 0};
                        }
                        // Compound assignment `x op= rhs` directly on [RBP + slot]!
                        emit_load(ltid, RBP, slot);
                        bool lfloat = ty_is_float(lt);
                        uint8_t binop = TK_PLUS;
                        switch (op) {
                            case TK_MUL_ASSIGN: binop = TK_STAR; break;
                            case TK_DIV_ASSIGN: binop = TK_SLASH; break;
                            case TK_MOD_ASSIGN: binop = TK_PERCENT; break;
                            case TK_ADD_ASSIGN: binop = TK_PLUS; break;
                            case TK_SUB_ASSIGN: binop = TK_MINUS; break;
                            case TK_SHL_ASSIGN: binop = TK_SHL; break;
                            case TK_SHR_ASSIGN: binop = TK_SHR; break;
                            case TK_AND_ASSIGN: binop = TK_AMP; break;
                            case TK_XOR_ASSIGN: binop = TK_CARET; break;
                            case TK_OR_ASSIGN:  binop = TK_PIPE; break;
                        }
                        if (!lfloat && lt.kind != TY_I128 && lt.kind != TY_U128) {
                            uint32_t imm_next = 0, rtid_f = 0, res_tid_f = 0; int64_t rval_f = 0;
                            if (try_peek_imm_leaf(imm_next, rval_f, rtid_f)) {
                                uint8_t nk = (imm_next < cur.end) ? __ldg(cur.kinds + imm_next) : TK_EOF;
                                if ((nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) &&
                                    try_emit_binary_op_imm_ni(binop, ltid, rval_f, rtid_f, res_tid_f)) {
                                    cur.pos = imm_next;
                                    if (op == TK_AND_ASSIGN && branch_depth == 0 && rval_f == 0) {
                                        sc->locals[li].known_kind = 1;
                                        sc->locals[li].enum_val   = 0;
                                        register_const_local((uint32_t)li);
                                    }
                                    emit_cast(res_tid_f, ltid);
                                    emit_store(ltid, RBP, slot);
                                    return {ltid, false, 0, 0};
                                }
                            }
                            uint32_t loc_next = 0, loc_tid = 0; int32_t loc_slot = 0;
                            if (try_peek_local_scalar_leaf(loc_next, loc_slot, loc_tid)) {
                                uint8_t nk = (loc_next < cur.end) ? __ldg(cur.kinds + loc_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                    a.mov_rr64(RCX, RAX);
                                    emit_load(loc_tid, RBP, loc_slot);
                                    cur.pos = loc_next;
                                    uint32_t res_tid = emit_binary_op_fast_ni(binop, ltid, ty_decay(*env, loc_tid));
                                    emit_cast(res_tid, ltid);
                                    emit_store(ltid, RBP, slot);
                                    return {ltid, false, 0, 0};
                                }
                            }
                        }
                        if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
                        else a.push(RAX);

                        uint32_t rs = cur.pos;
                        ExprVal rhs = gen_assign(depth + 1);
                        uint32_t re = cur.pos;
                        if (op == TK_AND_ASSIGN && branch_depth == 0 && !lfloat && is_kernel_model()) {
                            int64_t rcv = 0;
                            if (is_range_const_bool(rs, re, rcv) && rcv == 0) {
                                sc->locals[li].known_kind = 1;
                                sc->locals[li].enum_val   = 0;
                                register_const_local((uint32_t)li);
                            }
                        }
                        uint32_t rtid = ty_decay(*env, rhs.type_id);

                        if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
                        else a.pop(RCX);

                        uint32_t res_tid = emit_binary_op_fast_ni(binop, ltid, rtid);
                        emit_cast(res_tid, ltid);
                        emit_store(ltid, RBP, slot);
                        return {ltid, false, 0, 0};
                    }
                }
            }
        }

        uint32_t save_pos  = cur.pos;
        uint32_t save_code = a.pos;
        uint32_t save_rel  = a.num_relocs;
        bool     save_ovf  = a.overflow;

        ExprVal lhs = gen_binop(1, depth + 1);
        if (cur.kind() == TK_QUEST) lhs = gen_cond_tail(lhs, save_pos, save_code, save_rel, save_ovf, depth);
        uint8_t op = cur.kind();
        if (op < TK_ASSIGN || op > TK_OR_ASSIGN) return lhs;

        // Zero-rewind Arch D fast-path: pop trailing load `[RAX+0]` (or keep agg addr in RAX) -> 0 double-parsing!
        ExprVal lv = lhs;
        const TypeRec& lht = env->types[lhs.type_id];
        bool zero_rw = false;
        if (lhs.is_lval && lhs.bit_width == 0 && !a.overflow) {
            if (ty_is_agg(lht)) {
                zero_rw = true; // aggregate lvalue already leaves address in RAX!
            } else if (lht.kind != TY_ARRAY && lht.kind != TY_VA_LIST && lht.kind != TY_FUNC &&
                       a.try_pop_rax_load(save_code)) {
                zero_rw = true;
            }
        }
        if (!zero_rw) {
            // Fallback (bitfields, Arch C, or parenthesized local): rewind and compute lvalue address cleanly!
            uint64_t pt_rw0 = prof ? clock64() : 0ULL;
            cur.pos = save_pos;
            a.pos = save_code;
            a.num_relocs = save_rel;
            lv = gen_addr(depth + 1);
            if (prof) { prof->clk_assign_rw += (clock64() - pt_rw0); prof->cnt_assign_rw++; }
        }
        cur.pos++; // consume assignment operator
        a.push(RAX); // save lvalue address on stack

        if (op == TK_ASSIGN) {
            ExprVal rhs = gen_assign(depth + 1);
            uint32_t rtid = ty_decay(*env, rhs.type_id);
            if (!ty_is_agg(env->types[lv.type_id]) || env->types[lv.type_id].kind == TY_I128 || env->types[lv.type_id].kind == TY_U128) emit_cast(rtid, lv.type_id);
            a.pop(RCX); // lvalue addr
            if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
            else emit_store(lv.type_id, RCX, 0, lv.addr_space);
            if (ty_is_agg(env->types[lv.type_id])) a.mov_rr64(RAX, RCX);
            return {lv.type_id, false, 0, 0};
        }

        // Compound assignment: += -= *= /= %= <<= >>= &= ^= |=
        // Load current LHS value from [rsp] (addr)
        a.mov_rm64(RAX, RSP, 0);
        emit_load(lv.type_id, RAX, 0, lv.addr_space);
        if (lv.bit_width > 0) emit_bitfield_extract(lv.type_id, lv.bit_off, lv.bit_width);

        bool lfloat = ty_is_float(env->types[lv.type_id]);
        if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
        else a.push(RAX);

        ExprVal rhs = gen_assign(depth + 1);
        uint32_t rtid = ty_decay(*env, rhs.type_id);

        if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
        else a.pop(RCX);

        uint8_t binop = TK_PLUS;
        switch (op) {
            case TK_MUL_ASSIGN: binop = TK_STAR; break;
            case TK_DIV_ASSIGN: binop = TK_SLASH; break;
            case TK_MOD_ASSIGN: binop = TK_PERCENT; break;
            case TK_ADD_ASSIGN: binop = TK_PLUS; break;
            case TK_SUB_ASSIGN: binop = TK_MINUS; break;
            case TK_SHL_ASSIGN: binop = TK_SHL; break;
            case TK_SHR_ASSIGN: binop = TK_SHR; break;
            case TK_AND_ASSIGN: binop = TK_AMP; break;
            case TK_XOR_ASSIGN: binop = TK_CARET; break;
            case TK_OR_ASSIGN:  binop = TK_PIPE; break;
        }
        uint32_t res_tid = emit_binary_op(binop, lv.type_id, rtid);
        emit_cast(res_tid, lv.type_id);
        a.pop(RCX); // lvalue addr
        if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
        else emit_store(lv.type_id, RCX, 0, lv.addr_space);
        return {lv.type_id, false, 0, 0};
    }

    __device__ __forceinline__ ExprVal gen_expr(int depth) {
        ExprVal v = gen_assign(depth + 1);
        while (cur.match(TK_COMMA)) {
            v = gen_assign(depth + 1);
        }
        return v;
    }

    // ---- Local Aggregate / Scalar / Designated Initializer Codegen ----
    __device__ __noinline__ void emit_zero_stack(int32_t rbp_off, uint32_t sz) {
        if (sz == 0) return;
        if (sz <= 32) {
            a.xor_rr32(RAX, RAX);
            uint32_t off = 0;
            while (off + 8 <= sz) { a.mov_mr64(RBP, rbp_off + (int32_t)off, RAX); off += 8; }
            while (off + 4 <= sz) { a.mov_mr32(RBP, rbp_off + (int32_t)off, RAX); off += 4; }
            while (off < sz) { a.mov_mr8(RBP, rbp_off + (int32_t)off, RAX); off++; }
        } else {
            a.push(RDI); a.push(RCX);
            a.lea(RDI, RBP, rbp_off, sz);
            a.xor_rr32(RAX, RAX);
            a.mov_ri64(RCX, sz);
            a.rep_stosb();
            a.pop(RCX); a.pop(RDI);
        }
    }

    __device__ __noinline__ void gen_local_init(uint32_t tid, int32_t base_rbp_off, bool zero_done, int depth) {
        if (depth > 128) return;
        // Strip C99 compound literal prefix `(raw_spinlock_t){...}` and parenthesized `((kernel_cap_t){...})`!
        // ONLY when initializing an aggregate/array AND the compound literal is the ENTIRE initializer (no trailing `.field` or binary ops!).
        const TypeRec& t = env->types[tid];
        int clit_parens = 0;
        if (cur.kind() == TK_LPAREN && (ty_is_agg(t) || t.kind == TY_ARRAY)) {
            TokCursor probe{cur.ts, cur.pos, cur.end, cur.dscr};
            LocalTypedefTable lt_c = get_ltabs();
            int np = 0;
            while (probe.kind() == TK_LPAREN) {
                TokCursor tp{probe.ts, probe.pos + 1, probe.end, probe.dscr};
                if (is_type_start(tp, *env, &lt_c)) {
                    probe.pos++;
                    uint32_t ctid = parse_type_name(probe, *env, depth + 1, &lt_c);
                    if (probe.match(TK_RPAREN) && probe.kind() == TK_LBRACE) {
                        uint32_t lb_pos = probe.pos;
                        probe.skip_balanced(TK_LBRACE, TK_RBRACE);
                        bool ok_p = true;
                        for (int pk = 0; pk < np; pk++) {
                            if (!probe.match(TK_RPAREN)) { ok_p = false; break; }
                        }
                        uint8_t ak = probe.kind();
                        if (ok_p && (ak == TK_COMMA || ak == TK_RBRACE || ak == TK_SEMI || ak == TK_EOF) &&
                            ctid < env->max_types && env->types[ctid].kind == t.kind &&
                            (t.kind == TY_ARRAY || env->types[ctid].size == t.size)) {
                            cur.pos = lb_pos;
                            clit_parens = np;
                        }
                    }
                    break;
                }
                probe.pos++;
                np++;
            }
        }

        // String literal initializing char[]
        if (t.kind == TY_ARRAY && (env->types[t.base].kind == TY_I8 || env->types[t.base].kind == TY_U8) && cur.kind() == TK_STR) {
            if (!zero_done) emit_zero_stack(base_rbp_off, t.size);
            uint32_t slen = 0;
            uint32_t roff = emit_string_to_rodata(cur, *env, slen);
            uint32_t copy_n = (slen < t.size) ? slen : t.size;
            a.push(RDI); a.push(RSI); a.push(RCX);
            a.lea_rip_reloc(RSI, roff, 0, REL_RODATA);
            a.lea(RDI, RBP, base_rbp_off, t.size ? t.size : 8);
            a.mov_ri64(RCX, copy_n);
            a.rep_movsb();
            a.pop(RCX); a.pop(RSI); a.pop(RDI);
            return;
        }

        if (cur.kind() == TK_LBRACE) {
            if (!zero_done && t.size > 0) emit_zero_stack(base_rbp_off, t.size);
            cur.pos++;
            if (t.kind == TY_ARRAY) {
                uint32_t esz = env->types[t.base].size;
                uint32_t idx = 0;
                while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
                    uint32_t range_hi = UINT32_MAX;
                    if (cur.kind() == TK_LBRACK) {
                        cur.pos++;
                        idx = (uint32_t)parse_const_expr(cur, *env, 0);
                        if (cur.match(TK_ELLIPSIS)) range_hi = (uint32_t)parse_const_expr(cur, *env, 0);
                        cur.match(TK_RBRACK);
                        if (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) {
                            int32_t cur_off = base_rbp_off + (int32_t)(idx * esz);
                            uint32_t cur_tid = t.base;
                            while (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) {
                                if (cur.match(TK_DOT) && cur.kind() == TK_IDENT) {
                                    FieldRec sf{}; uint32_t sex = 0;
                                    if (tu_find_field(*env, cur.ts->d_src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), sf, sex)) {
                                        cur_off += (int32_t)(sf.offset + sex); cur_tid = sf.type_id;
                                    }
                                    cur.pos++;
                                } else if (cur.match(TK_LBRACK)) {
                                    uint32_t si = (uint32_t)parse_const_expr(cur, *env, 0);
                                    cur.match(TK_RBRACK);
                                    if (env->types[cur_tid].kind == TY_ARRAY) {
                                        cur_tid = env->types[cur_tid].base;
                                        cur_off += (int32_t)(si * env->types[cur_tid].size);
                                    }
                                }
                            }
                            cur.match(TK_ASSIGN);
                            gen_local_init(cur_tid, cur_off, true, depth + 1);
                            idx++;
                            if (!cur.match(TK_COMMA)) break;
                            continue;
                        }
                        cur.match(TK_ASSIGN);
                    }
                    if (range_hi != UINT32_MAX && range_hi >= idx) {
                        uint32_t save_v = cur.pos, after_v = save_v;
                        uint32_t lim = (range_hi < t.array_len) ? range_hi : (t.array_len ? t.array_len - 1 : 0);
                        for (uint32_t ri = idx; ri <= lim && ri < idx + 256u; ri++) {
                            cur.pos = save_v;
                            gen_local_init(t.base, base_rbp_off + (int32_t)(ri * esz), true, depth + 1);
                            after_v = cur.pos;
                        }
                        if (after_v == save_v) {
                            if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                            else gen_assign(depth + 1);
                        } else cur.pos = after_v;
                        idx = range_hi + 1;
                        if (!cur.match(TK_COMMA)) break;
                        continue;
                    }
                    if (idx < t.array_len) {
                        gen_local_init(t.base, base_rbp_off + (int32_t)(idx * esz), true, depth + 1);
                    } else {
                        if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                        else gen_assign(depth + 1);
                    }
                    idx++;
                    if (!cur.match(TK_COMMA)) break;
                }
            } else if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
                uint32_t fidx = 0;
                while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
                    if (cur.kind() == TK_DOT) {
                        cur.pos++;
                        FieldRec df{}; uint32_t dex = 0;
                        bool found_f = false, direct_f = false;
                        if (cur.kind() == TK_IDENT) {
                            for (uint32_t k = 0; k < t.members_count; k++) {
                                const FieldRec& cf = env->fields[t.members_start + k];
                                if (!cf.is_anon && cf.name_hash == cur.tok_val() && cf.name_len == cur.tok_len() &&
                                    dev_streq(tu_str_ptr(*env, cur.ts->d_src, cf.name_off), cf.name_len, cur.tok_str(), cur.tok_len())) {
                                    fidx = k; df = cf; dex = 0; found_f = true; direct_f = true; break;
                                }
                            }
                            if (!found_f) {
                                found_f = tu_find_field(*env, cur.ts->d_src, tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), df, dex);
                            }
                            cur.pos++;
                        }
                        if (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK || (found_f && !direct_f)) {
                            int32_t cur_off = base_rbp_off + (found_f ? (int32_t)(df.offset + dex) : 0);
                            uint32_t cur_tid = found_f ? df.type_id : TID_I32;
                            uint8_t bw = found_f ? df.bit_width : 0;
                            uint8_t bo = found_f ? df.bit_offset : 0;
                            while (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) {
                                if (cur.match(TK_DOT) && cur.kind() == TK_IDENT) {
                                    FieldRec sf{}; uint32_t sex = 0;
                                    if (tu_find_field(*env, cur.ts->d_src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), sf, sex)) {
                                        cur_off += (int32_t)(sf.offset + sex); cur_tid = sf.type_id; bw = sf.bit_width; bo = sf.bit_offset;
                                    }
                                    cur.pos++;
                                } else if (cur.match(TK_LBRACK)) {
                                    uint32_t si = (uint32_t)parse_const_expr(cur, *env, 0);
                                    cur.match(TK_RBRACK);
                                    if (env->types[cur_tid].kind == TY_ARRAY) {
                                        cur_tid = env->types[cur_tid].base;
                                        cur_off += (int32_t)(si * env->types[cur_tid].size);
                                        bw = 0; bo = 0;
                                    }
                                }
                            }
                            cur.match(TK_ASSIGN);
                            if (found_f) {
                                if (bw > 0) {
                                    ExprVal ev = gen_assign(depth + 1);
                                    emit_cast(ty_decay(*env, ev.type_id), cur_tid);
                                    a.lea(RCX, RBP, cur_off, env->types[cur_tid].size ? env->types[cur_tid].size : 8);
                                    emit_bitfield_store(cur_tid, RCX, bo, bw);
                                } else {
                                    gen_local_init(cur_tid, cur_off, true, depth + 1);
                                }
                            } else {
                                if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                                else gen_assign(depth + 1);
                            }
                            if (!cur.match(TK_COMMA)) break;
                            continue;
                        }
                        cur.match(TK_ASSIGN);
                    }
                    if (fidx < t.members_count) {
                        const FieldRec& f = env->fields[t.members_start + fidx];
                        if (f.bit_width > 0) {
                            ExprVal ev = gen_assign(depth + 1);
                            emit_cast(ty_decay(*env, ev.type_id), f.type_id);
                            a.lea(RCX, RBP, base_rbp_off + (int32_t)f.offset, env->types[f.type_id].size ? env->types[f.type_id].size : 8);
                            emit_bitfield_store(f.type_id, RCX, f.bit_offset, f.bit_width);
                        } else {
                            gen_local_init(f.type_id, base_rbp_off + (int32_t)f.offset, true, depth + 1);
                        }
                        fidx++;
                    } else {
                        if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                        else gen_assign(depth + 1);
                    }
                    if (!cur.match(TK_COMMA)) break;
                }
            } else {
                if (cur.kind() != TK_RBRACE) {
                    ExprVal ev = gen_assign(depth + 1);
                    emit_cast(ty_decay(*env, ev.type_id), tid);
                    emit_store(tid, RBP, base_rbp_off);
                }
            }
            cur.match(TK_RBRACE);
            while (clit_parens > 0 && cur.match(TK_RPAREN)) clit_parens--;
            return;
        }

        // Scalar or struct copy initialization
        ExprVal ev = gen_assign(depth + 1);
        uint32_t etid = ty_decay(*env, ev.type_id);
        if (!ty_is_agg(t) || t.kind == TY_I128 || t.kind == TY_U128) emit_cast(etid, tid);
        emit_store(tid, RBP, base_rbp_off);
    }

    // ---- Local Declaration Parser inside Function Bodies ----
    // O(N) fast counter & emitter for large static local integer array initializers (e.g. FFmpeg xpmdec.c TIMES256(0) 75K toks!)
    __device__ __noinline__ bool try_count_static_int_array_fast(uint32_t& out_cnt) const {
        const uint32_t* dm = cur.ts->d_match;
        if (!dm || cur.kind() != TK_LBRACE) return false;
        uint32_t rb = __ldg(dm + cur.pos);
        if (rb == UINT32_MAX || rb >= cur.end || (rb - cur.pos) < 64u) return false;
        uint32_t p = cur.pos + 1u;
        uint32_t cur_idx = 0u, max_len = 0u;
        while (p < rb) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LBRACK) {
                uint32_t rbr = __ldg(dm + p);
                if (rbr == UINT32_MAX || rbr >= rb || rbr <= p + 1u) return false;
                int64_t iv = 0;
                if (try_eval_fast_const(p + 1u, rbr, iv) != 1 || iv < 0 || iv > 65536LL) return false;
                cur_idx = (uint32_t)iv;
                p = rbr + 1u;
                if (p < rb && __ldg(cur.kinds + p) == TK_ASSIGN) p++;
            } else if (k == TK_DOT || k == TK_LBRACE) {
                return false;
            }
            if (p >= rb) break;
            // Skip value expression to top-level `,` or `rb` using O(1) d_match jumps!
            int pd = 0, bd = 0, sd = 0;
            while (p < rb) {
                uint8_t vk = __ldg(cur.kinds + p);
                if (vk == TK_LPAREN || vk == TK_LBRACE || vk == TK_LBRACK) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < rb) { p = m + 1u; continue; }
                    if (vk == TK_LPAREN) pd++; else if (vk == TK_LBRACE) bd++; else sd++;
                } else if (vk == TK_RPAREN) pd--;
                else if (vk == TK_RBRACE) bd--;
                else if (vk == TK_RBRACK) sd--;
                else if (vk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) break;
                p++;
            }
            cur_idx++;
            if (cur_idx > max_len) max_len = cur_idx;
            if (p < rb && __ldg(cur.kinds + p) == TK_COMMA) p++;
        }
        out_cnt = max_len;
        return true;
    }

    // Fast iterative Shunting-Yard double evaluator for static float/Q30 table initializers (e.g. FFmpeg ps_tableinit!)
    __device__ __noinline__ bool try_eval_fast_const_fp(uint32_t s, uint32_t e, double& out_d) const {
        double vst[24];
        uint8_t ost[24]; // 0='(', 1='+', 2='-', 3='*', 4='/', 200=u+, 201=u-, 202=(int), 203=(float), 204=(double)
        vst[0] = 0.0; ost[0] = 0u;
        int vsp = 0, osp = 0;
        bool expect_val = true;
        auto prec = [](uint8_t op) -> int {
            if (op >= 200u) return 4;
            if (op == 3u || op == 4u) return 3;
            if (op == 1u || op == 2u) return 2;
            return 0;
        };
        auto apply_top = [&]() -> bool {
            uint8_t op = ost[--osp];
            if (op >= 200u) {
                if (vsp < 1) return false;
                if (op == 201u) vst[vsp - 1] = -vst[vsp - 1];
                else if (op == 202u) vst[vsp - 1] = (double)(int64_t)vst[vsp - 1];
                else if (op == 203u) vst[vsp - 1] = (double)(float)vst[vsp - 1];
                return true;
            }
            if (vsp < 2) return false;
            double r = vst[--vsp], l = vst[vsp - 1];
            if (op == 1u) vst[vsp - 1] = l + r;
            else if (op == 2u) vst[vsp - 1] = l - r;
            else if (op == 3u) vst[vsp - 1] = l * r;
            else if (op == 4u) { if (r == 0.0) return false; vst[vsp - 1] = l / r; }
            else return false;
            return true;
        };
        for (uint32_t p = s; p < e; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (expect_val) {
                if (k == TK_FLOAT) {
                    if (vsp >= 24) return false;
                    uint64_t bits = __ldg(cur.vals + p);
                    double dv; memcpy(&dv, &bits, 8);
                    if (__ldg(cur.ts->d_flags + p) & TF_FLOAT32) dv = (double)(float)dv;
                    vst[vsp++] = dv; expect_val = false;
                } else if (k == TK_INT) {
                    if (vsp >= 24) return false;
                    vst[vsp++] = (double)__ldg(cur.vals + p); expect_val = false;
                } else if (k == TK_LPAREN) {
                    // Check simple scalar cast: `(int)`, `(float)`, `(double)`
                    if (p + 2u < e && __ldg(cur.kinds + p + 2u) == TK_RPAREN) {
                        uint8_t tk1 = __ldg(cur.kinds + p + 1u);
                        if (tk1 == TK_INT_KW || tk1 == TK_FLOAT_KW || tk1 == TK_DOUBLE) {
                            if (osp >= 24) return false;
                            ost[osp++] = (tk1 == TK_INT_KW) ? 202u : (tk1 == TK_FLOAT_KW) ? 203u : 204u;
                            p += 2u; continue;
                        }
                    }
                    if (osp >= 24) return false;
                    ost[osp++] = 0u;
                } else if (k == TK_PLUS || k == TK_MINUS) {
                    if (osp >= 24) return false;
                    ost[osp++] = (k == TK_PLUS) ? 200u : 201u;
                } else return false;
            } else {
                if (k == TK_RPAREN) {
                    while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return false; }
                    if (osp == 0) return false;
                    osp--;
                } else {
                    uint8_t mop = (k == TK_PLUS) ? 1u : (k == TK_MINUS) ? 2u : (k == TK_STAR) ? 3u : (k == TK_SLASH) ? 4u : 0u;
                    if (mop == 0u) return false;
                    int pr = prec(mop);
                    while (osp > 0 && ost[osp - 1] != 0u && prec(ost[osp - 1]) >= pr) {
                        if (!apply_top()) return false;
                    }
                    if (osp >= 24) return false;
                    ost[osp++] = mop; expect_val = true;
                }
            }
        }
        if (expect_val) return false;
        while (osp > 0) { if (ost[osp - 1] == 0u || !apply_top()) return false; }
        if (vsp != 1) return false;
        out_d = vst[0];
        return true;
    }

    __device__ __noinline__ bool try_emit_static_int_array_fast(uint32_t doff, uint32_t decl_tid) {
        const uint32_t* dm = cur.ts->d_match;
        if (!dm || cur.kind() != TK_LBRACE) return false;
        const TypeRec& at = env->types[decl_tid];
        if (at.kind != TY_ARRAY) return false;
        const TypeRec& et = env->types[at.base];
        bool is_fp = (et.kind == TY_F32 || et.kind == TY_F64);
        if (!is_fp && (!ty_is_int(et) || (et.size != 1 && et.size != 2 && et.size != 4 && et.size != 8))) return false;
        uint32_t rb = __ldg(dm + cur.pos);
        if (rb == UINT32_MAX || rb >= cur.end || (rb - cur.pos) < 64u) return false;
        uint32_t esz = et.size;
        uint32_t arr_len = at.array_len;
        bool is_bool = (et.kind == TY_BOOL);
        uint32_t p = cur.pos + 1u;
        uint32_t cur_idx = 0u;
        while (p < rb) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LBRACK) {
                uint32_t rbr = __ldg(dm + p);
                if (rbr == UINT32_MAX || rbr >= rb || rbr <= p + 1u) return false;
                int64_t iv = 0;
                if (try_eval_fast_const(p + 1u, rbr, iv) != 1 || iv < 0 || iv > 65536LL) return false;
                cur_idx = (uint32_t)iv;
                p = rbr + 1u;
                if (p < rb && __ldg(cur.kinds + p) == TK_ASSIGN) p++;
            } else if (k == TK_DOT || k == TK_LBRACE) {
                return false;
            }
            if (p >= rb) break;
            uint32_t val_s = p;
            int pd = 0, bd = 0, sd = 0;
            while (p < rb) {
                uint8_t vk = __ldg(cur.kinds + p);
                if (vk == TK_LPAREN || vk == TK_LBRACE || vk == TK_LBRACK) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < rb) { p = m + 1u; continue; }
                    if (vk == TK_LPAREN) pd++; else if (vk == TK_LBRACE) bd++; else sd++;
                } else if (vk == TK_RPAREN) pd--;
                else if (vk == TK_RBRACE) bd--;
                else if (vk == TK_RBRACK) sd--;
                else if (vk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) break;
                p++;
            }
            uint32_t val_e = p;
            uint64_t uv = 0;
            if (is_fp) {
                double dv = 0.0;
                if (!try_eval_fast_const_fp(val_s, val_e, dv)) return false;
                if (et.kind == TY_F32) { float fv = (float)dv; uint32_t fb; memcpy(&fb, &fv, 4); uv = fb; }
                else memcpy(&uv, &dv, 8);
            } else {
                int64_t ev = 0;
                // Iterative short-circuit ternary `cond ? a : b` evaluator using fast Shunting-Yard!
                uint32_t es = val_s, ee = val_e;
                bool fast_ok = false;
                for (int t_iter = 0; t_iter < 32 && es < ee; t_iter++) {
                    // Peel outer balanced parentheses
                    while (es + 1u < ee && __ldg(cur.kinds + es) == TK_LPAREN && __ldg(dm + es) == ee - 1u) {
                        es++; ee--;
                    }
                    // Scan for top-level '?' using O(1) d_match jumps!
                    uint32_t qpos = UINT32_MAX;
                    for (uint32_t q = es; q < ee; ) {
                        uint8_t qk = __ldg(cur.kinds + q);
                        if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                            uint32_t m = __ldg(dm + q);
                            if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                            qpos = UINT32_MAX; break;
                        }
                        if (qk == TK_QUEST) { qpos = q; break; }
                        q++;
                    }
                    if (qpos == UINT32_MAX) {
                        if (try_eval_fast_const(es, ee, ev) == 1) fast_ok = true;
                        break;
                    }
                    // Find matching ':' at ternary depth 0
                    uint32_t colpos = UINT32_MAX;
                    int qd = 0;
                    for (uint32_t q = qpos + 1u; q < ee; ) {
                        uint8_t qk = __ldg(cur.kinds + q);
                        if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                            uint32_t m = __ldg(dm + q);
                            if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                            break;
                        }
                        if (qk == TK_QUEST) qd++;
                        else if (qk == TK_COLON) {
                            if (qd == 0) { colpos = q; break; }
                            qd--;
                        }
                        q++;
                    }
                    if (colpos == UINT32_MAX) break;
                    int64_t cv = 0;
                    if (try_eval_fast_const(es, qpos, cv) != 1) break;
                    if (cv != 0) { es = qpos + 1u; ee = colpos; }
                    else         { es = colpos + 1u; }
                }
                if (!fast_ok && !is_range_pure_const(val_s, val_e, ev)) {
                    double dv = 0.0;
                    if (!try_eval_fast_const_fp(val_s, val_e, dv)) return false;
                    ev = (int64_t)dv;
                }
                if (is_bool) ev = (ev != 0) ? 1 : 0;
                uv = (uint64_t)ev;
            }
            if (cur_idx < arr_len && doff + (cur_idx + 1u) * esz <= env->data_cap) {
                uint8_t* dst = env->data + doff + cur_idx * esz;
                for (uint32_t b = 0; b < esz; b++) dst[b] = (uint8_t)((uv >> (b * 8u)) & 0xFFu);
            }
            cur_idx++;
            if (p < rb && __ldg(cur.kinds + p) == TK_COMMA) p++;
        }
        cur.pos = rb + 1u;
        return true;
    }

    __device__ __noinline__ void gen_local_decl(int depth) {
#ifdef GPUCC_ARCH_D_ONLY
        if (par_in_chunk && scope_depth <= par_root_scope_depth) {
            par_chunk_abort = true;
            return;
        }
#endif
        // GNU `__auto_type x = expr;` (used in Linux 6.12.6 min()/max()/clamp()/swap()!)
        if (cur.kind() == TK_AUTO_TYPE || (cur.kind() == TK_CONST && cur.kind(1) == TK_AUTO_TYPE)) {
            if (cur.kind() == TK_CONST) cur.pos++;
            cur.pos++; // consume __auto_type
            if (cur.kind() == TK_IDENT) {
                uint32_t nt = cur.pos++;
                cur.match(TK_ASSIGN);
                uint32_t is = cur.pos;
                ExprVal rhs = gen_assign(depth + 1);
                uint32_t ie = cur.pos;
                uint32_t decl_tid = ty_decay(*env, rhs.type_id);
                const TypeRec& vt = env->types[decl_tid];
                int32_t slot = alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                emit_store(decl_tid, RBP, slot);
                int64_t l_kval = 0; uint8_t l_kk = 0;
                if (is < ie && !ty_is_agg(vt) && !ty_is_float(vt) && is_range_pure_const(is, ie, l_kval)) {
                    l_kk = 1;
                }
                add_local(cur.vals[nt], cur.offs[nt], cur.lens[nt], decl_tid, slot, 0, l_kval, l_kk, -1);
            }
            cur.match(TK_SEMI);
            return;
        }
        // Fast-path: simple primitive scalar local decl `[const] (int|unsigned int|long|unsigned long|float|double|bool) name ( ; | = imm/local ; )`!
        // Skips parse_type_specifiers (75KB) + VLA scan + parse_declarator (98KB) + skip_gnu_attrs + gen_local_init (64KB)!
        {
            uint32_t fp = cur.pos;
            if (fp < cur.end && __ldg(cur.kinds + fp) == TK_CONST) fp++;
            uint32_t ftid = UINT32_MAX;
            if (fp < cur.end) {
                uint8_t fk0 = __ldg(cur.kinds + fp);
                if (fk0 == TK_INT_KW)        { ftid = TID_I32; fp++; }
                else if (fk0 == TK_LONG)     { ftid = win64() ? TID_I32 : TID_I64; fp++; }
                else if (fk0 == TK_FLOAT_KW) { ftid = TID_F32; fp++; }
                else if (fk0 == TK_DOUBLE)   { ftid = TID_F64; fp++; }
                else if (fk0 == TK_BOOL)     { ftid = TID_BOOL; fp++; }
                else if (fk0 == TK_UNSIGNED && fp + 1u < cur.end) {
                    uint8_t fk1 = __ldg(cur.kinds + fp + 1u);
                    if (fk1 == TK_INT_KW)   { ftid = TID_U32; fp += 2u; }
                    else if (fk1 == TK_LONG){ ftid = win64() ? TID_U32 : TID_U64; fp += 2u; }
                }
            }
            if (ftid != UINT32_MAX && fp + 1u < cur.end && __ldg(cur.kinds + fp) == TK_IDENT) {
                uint8_t fk_after = __ldg(cur.kinds + fp + 1u);
                if (fk_after == TK_SEMI) {
                    const TypeRec& vt = env->types[ftid];
                    int32_t slot = alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                    add_local(__ldg(cur.vals + fp), __ldg(cur.offs + fp), __ldg(cur.lens + fp), ftid, slot, 0, 0, 0, -1);
                    cur.pos = fp + 2u;
                    return;
                }
                if (fk_after == TK_ASSIGN) {
                    uint32_t save_p = cur.pos;
                    cur.pos = fp + 2u;
                    uint32_t r_next = 0, r_tid = 0; int64_t r_iv = 0; int32_t r_slot = 0;
                    if (try_peek_imm_leaf(r_next, r_iv, r_tid) &&
                        r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI &&
                        (ftid != TID_BOOL || r_iv == 0 || r_iv == 1)) {
                        const TypeRec& vt = env->types[ftid];
                        int32_t slot = alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                        uint8_t l_kk = (!ty_is_float(vt)) ? 1u : 0u;
                        add_local(__ldg(cur.vals + fp), __ldg(cur.offs + fp), __ldg(cur.lens + fp), ftid, slot, 0, r_iv, l_kk, -1);
                        a.mov_ri64(RAX, (uint64_t)r_iv);
                        emit_cast(r_tid, ftid);
                        emit_store(ftid, RBP, slot);
                        cur.pos = r_next + 1u;
                        return;
                    }
                    if (!is_kernel_model() && try_peek_local_scalar_leaf(r_next, r_slot, r_tid) &&
                        r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI) {
                        const TypeRec& vt = env->types[ftid];
                        int32_t slot = alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                        add_local(__ldg(cur.vals + fp), __ldg(cur.offs + fp), __ldg(cur.lens + fp), ftid, slot, 0, 0, 0, -1);
                        emit_load(r_tid, RBP, r_slot);
                        emit_cast(r_tid, ftid);
                        emit_store(ftid, RBP, slot);
                        cur.pos = r_next + 1u;
                        return;
                    }
                    cur.pos = save_p;
                }
            }
        }
        uint16_t flags = 0, align_ov = 0;
        DeclAttrInfo base_attr{};
        LocalTypedefTable lt = get_ltabs();
        uint32_t base_tid = parse_type_specifiers(cur, *env, flags, align_ov, 0, &lt, &base_attr);
        if (cur.match(TK_SEMI)) return;

        while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_EOF) {
            // Check for C99 VLA `Type name[runtime_expr]`!
            uint32_t name_tok = UINT32_MAX;
            // Quick check for simple VLA: `IDENT [ non_const_expr ]`
            bool is_vla = false;
            uint32_t decl_tid = base_tid;
            if (cur.kind() == TK_IDENT && cur.kind(1) == TK_LBRACK && cur.kind(2) != TK_RBRACK) {
                // Probe if bracket contains non-constant runtime expression (contains a local var)
                uint32_t p = cur.pos + 2;
                int bd = 1;
                while (p < cur.end && bd > 0) {
                    uint8_t pk = cur.ts->d_kind[p];
                    if (pk == TK_LBRACK) bd++;
                    else if (pk == TK_RBRACK) { bd--; if (bd == 0) break; }
                    else if (pk == TK_SIZEOF || pk == TK_ALIGNOF || pk == TK_BUILTIN_OFFSETOF || pk == TK_TYPEOF) {
                        // sizeof(local_var) / alignof / offsetof / typeof are compile-time constants, NOT VLAs!
                        p++;
                        if (p < cur.end && cur.ts->d_kind[p] == TK_LPAREN) {
                            int pd = 1; p++;
                            while (p < cur.end && pd > 0) {
                                uint8_t qk = cur.ts->d_kind[p];
                                if (qk == TK_LPAREN) pd++;
                                else if (qk == TK_RPAREN) pd--;
                                p++;
                            }
                            continue;
                        } else if (p < cur.end && cur.ts->d_kind[p] == TK_IDENT) {
                            p++;
                            continue;
                        }
                        continue;
                    }
                    else if (pk == TK_IDENT) {
                        int32_t li = find_local(cur.ts->d_val[p], cur.ts->d_src + cur.ts->d_off[p], cur.ts->d_len[p]);
                        if (li >= 0 && sc->locals[li].kind != 2 && sc->locals[li].kind != 3) is_vla = true;
                        else {
                            int32_t gs = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, cur.ts->d_val[p], cur.ts->d_src + cur.ts->d_off[p], cur.ts->d_len[p]);
                            if (gs >= 0 && env->syms[gs].kind == SYM_VAR) is_vla = true;
                        }
                    }
                    p++;
                }
            }

            if (is_vla) {
                name_tok = cur.pos++;
                cur.match(TK_LBRACK);
                gen_expr(depth + 1); // count in RAX
                cur.match(TK_RBRACK);
                uint32_t esz = env->types[base_tid].size ? env->types[base_tid].size : 1;
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.add_ri64(RAX, 15);
                a.and_ri64(RAX, -16);
                a.sub_rr64(RSP, RAX);
                int32_t ptr_slot = alloc_stack(8, 8);
                a.mov_mr64(RBP, ptr_slot, RSP);
                add_local(cur.ts->d_val[name_tok], cur.ts->d_off[name_tok], cur.ts->d_len[name_tok],
                          tu_make_ptr(*env, base_tid), ptr_slot, 4);
                if (!cur.match(TK_COMMA)) break;
                continue;
            }

            decl_tid = parse_declarator(cur, *env, base_tid, name_tok, false, 0, &lt);
            DeclAttrInfo dattr = base_attr;
            uint16_t dflags = flags, dalign = align_ov;
            skip_gnu_attrs(cur, *env, dflags, dalign, &dattr.asm_off, &dattr.asm_len, &dattr);

            if (name_tok != UINT32_MAX) {
                uint64_t nh = cur.ts->d_val[name_tok];
                uint32_t no = cur.ts->d_off[name_tok];
                uint32_t nl = cur.ts->d_len[name_tok];

                if (flags & SF_TYPEDEF) {
                    add_local(nh, no, nl, decl_tid, 0, 2);
                    if (num_ltypedefs < 128) {
                        sc->ltypedefs[num_ltypedefs++] = {nh, tag_cur_off(no), nl, decl_tid};
                    }
                } else if (flags & SF_EXTERN || env->types[decl_tid].kind == TY_FUNC) {
                    // Extern local declaration -> ensure global sym exists
                    int32_t sid = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, nh, cur.ts->d_src + no, nl);
                    if (sid < 0) {
                        SymRec sr{};
                        sr.name_hash = nh; sr.name_off = tag_cur_off(no); sr.name_len = nl;
                        sr.type_id = decl_tid;
                        sr.kind = (env->types[decl_tid].kind == TY_FUNC) ? SYM_FUNC : SYM_VAR;
                        sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
                        tu_add_sym(*env, env->sym_hash, sr);
                    }
                } else if (flags & SF_STATIC) {
                    // Static local variable -> emit into TU .data / .bss with unique synthetic name!
                    bool has_init = cur.match(TK_ASSIGN);
                    if (has_init && env->types[decl_tid].kind == TY_ARRAY && !env->types[decl_tid].is_complete) {
                        uint32_t cnt = 0;
                        const TypeRec& bt = env->types[env->types[decl_tid].base];
                        if ((!ty_is_int(bt) && !ty_is_float(bt)) || !try_count_static_int_array_fast(cnt)) {
                            cnt = count_init_array_len(cur, *env);
                        }
                        decl_tid = tu_make_array(*env, env->types[decl_tid].base, cnt, true);
                    }
                    const TypeRec& vt = env->types[decl_tid];
                    uint32_t al = (align_ov > vt.align) ? align_ov : (vt.align ? vt.align : 1);
                    uint32_t sz = vt.size ? vt.size : 8;
                    if (has_init && vt.kind == TY_STRUCT) sz += struct_flex_extra_bytes(cur, *env, decl_tid);

                    // Create unique synthetic name "L$<func_sym>$<seq>" in env->synth_names
                    uint32_t seq = static_seq++;
                    char nbuf[64];
                    int npos = 0;
                    nbuf[npos++] = '.'; nbuf[npos++] = 'L'; nbuf[npos++] = 's';
                    uint32_t v1 = func_sym_id, v2 = seq;
                    char tmp[16]; int k = 0;
                    do { tmp[k++] = '0' + (v1 % 10); v1 /= 10; } while (v1);
                    while (k--) nbuf[npos++] = tmp[k];
                    nbuf[npos++] = '_'; k = 0;
                    do { tmp[k++] = '0' + (v2 % 10); v2 /= 10; } while (v2);
                    while (k--) nbuf[npos++] = tmp[k];

                    uint32_t soff = atomicAdd(&env->synth_used, (uint32_t)npos + 1);
                    if (soff + npos < env->synth_cap) {
                        for (int c = 0; c < npos; c++) env->synth_names[soff + c] = nbuf[c];
                        env->synth_names[soff + npos] = '\0';
                    }

                    SymRec sr{};
                    sr.name_hash = fnv1a_hash(nbuf, (uint32_t)npos);
                    sr.name_off  = soff | 0x80000000u; // flag: lives in env->synth_names!
                    sr.name_len  = (uint32_t)npos;
                    sr.type_id   = decl_tid;
                    sr.kind      = SYM_VAR;
                    sr.linkage   = LINK_STATIC;
                    sr.is_defined = 1;

                    if (has_init) {
                        uint32_t sec_off_t = tag_cur_off(dattr.sec_off);
                        uint8_t ssec = (dattr.sec_len > 0)
                            ? tu_get_or_add_custom_sec(*env, cur.src, sec_off_t, dattr.sec_len, false, (dflags & SF_CONST) != 0, false, al)
                            : SEC_DATA;
                        uint32_t doff = tu_alloc_data(*env, sz, al);
                        for (uint32_t z = 0; z < sz && doff + z < env->data_cap; z++) env->data[doff + z] = 0;
                        // Register symbol & local BEFORE emit_global_init so self-referential initializers
                        // (e.g. `LIST_HEAD_INIT(fn##_na.list)` in `register_nmi_handler`) resolve to `sym_idx`!
                        sr.section = ssec;
                        sr.val = (int64_t)doff;
                        uint32_t sym_idx = atomicAdd(&env->num_syms, 1u);
                        if (sym_idx < env->max_syms) env->syms[sym_idx] = sr;
                        if (ssec >= SEC_FIRST_CUSTOM && env->cdata_items) {
                            uint32_t ci = atomicAdd(&env->num_cdata_items, 1u);
                            if (ci < env->max_cdata_items) env->cdata_items[ci] = {sym_idx, doff, sz, al, 0, (uint8_t)(ssec - SEC_FIRST_CUSTOM), {0,0,0}};
                        }
                        add_local(nh, no, nl, decl_tid, (int32_t)sym_idx, 1);
                        bool deferred_init = false;
#ifdef GPUCC_ARCH_D_ONLY
                        if (d_def_static && d_def_static_cnt && num_ltypedefs == 0 && cur.ts->d_match &&
                            cur.kind() == TK_LBRACE && env->types[decl_tid].kind == TY_ARRAY) {
                            const TypeRec& dat = env->types[decl_tid];
                            const TypeRec& det = env->types[dat.base];
                            bool d_fp = (det.kind == TY_F32 || det.kind == TY_F64);
                            uint32_t drb = __ldg(cur.ts->d_match + cur.pos);
                            if ((d_fp || (ty_is_int(det) && (det.size == 1 || det.size == 2 || det.size == 4 || det.size == 8))) &&
                                drb != UINT32_MAX && drb < cur.end && (drb - cur.pos) >= 8192u) {
                                uint32_t di = atomicAdd(d_def_static_cnt, 1u);
                                if (di < DEF_STATIC_CAP) {
                                    uint8_t is_pch_ts = (pch_ts && cur.ts == pch_ts) ? 1u : 0u;
                                    d_def_static[di] = { tu_id, doff, decl_tid, cur.pos, drb, dat.array_len, is_pch_ts, ssec, 0u };
                                    cur.pos = drb + 1u;
                                    deferred_init = true;
                                }
                            }
                        }
#endif
                        if (!deferred_init) {
                            uint32_t save_init_p = cur.pos;
                            if (!try_emit_static_int_array_fast(doff, decl_tid)) {
                                cur.pos = save_init_p;
                                for (uint32_t z = 0; z < sz && doff + z < env->data_cap; z++) env->data[doff + z] = 0;
                                LocalTypedefTable lt_g = get_ltabs();
                                emit_global_init(cur, *env, doff, decl_tid, 0, ssec, &lt_g);
                            }
                        }
                    } else {
                        uint32_t sec_off_t = tag_cur_off(dattr.sec_off);
                        uint8_t ssec = (dattr.sec_len > 0)
                            ? tu_get_or_add_custom_sec(*env, cur.src, sec_off_t, dattr.sec_len, false, (dflags & SF_CONST) != 0, true, al)
                            : SEC_BSS;
                        sr.section = ssec;
                        if (ssec >= SEC_FIRST_CUSTOM) sr.val = 0LL;
                        else if (ssec == SEC_DATA) sr.val = (int64_t)tu_alloc_data(*env, sz, al);
                        else if (ssec == SEC_RODATA) sr.val = (int64_t)tu_alloc_rodata(*env, sz, al);
                        else sr.val = (int64_t)tu_alloc_bss(*env, sz, al);
                        uint32_t sym_idx = atomicAdd(&env->num_syms, 1u);
                        if (sym_idx < env->max_syms) env->syms[sym_idx] = sr;
                        if (ssec >= SEC_FIRST_CUSTOM && env->cdata_items) {
                            uint32_t ci = atomicAdd(&env->num_cdata_items, 1u);
                            if (ci < env->max_cdata_items) env->cdata_items[ci] = {sym_idx, UINT32_MAX, sz, al, 0, (uint8_t)(ssec - SEC_FIRST_CUSTOM), {0,0,0}};
                        }
                        add_local(nh, no, nl, decl_tid, (int32_t)sym_idx, 1);
                    }
                } else {
                    // Normal stack local variable
                    bool has_init = cur.match(TK_ASSIGN);
                    if (has_init && env->types[decl_tid].kind == TY_ARRAY && !env->types[decl_tid].is_complete) {
                        uint32_t cnt = count_init_array_len(cur, *env);
                        decl_tid = tu_make_array(*env, env->types[decl_tid].base, cnt, true);
                    }
                    const TypeRec& vt = env->types[decl_tid];
                    uint32_t al = (dalign > vt.align) ? dalign : (vt.align ? vt.align : 8);
                    int32_t slot = alloc_stack(vt.size ? vt.size : 8, al);
                    if (dflags & SF_VOLATILE) {
                        // Mark volatile slot as address-taken so GPU RegAlloc NEVER promotes it!
                        a.lea(R11, RBP, slot, vt.size ? vt.size : 8);
                    }
                    uint8_t l_kk = 0;
                    int32_t l_ksym = -1;
                    int64_t l_kval = 0;
                    // Local explicit register variable: `register unsigned long __val_gu asm("%rdx");` (get_user/put_user!)
                    if ((dflags & SF_REGISTER) && dattr.asm_len > 0) {
                        const char* rn = tu_str_ptr(*env, cur.src, dattr.asm_off);
                        uint32_t rl = dattr.asm_len;
                        if (rl > 0 && rn[0] == '%') { rn++; rl--; }
                        int8_t rr = -1;
                        if (dev_streq_cstr(rn, rl, "rax") || dev_streq_cstr(rn, rl, "eax") || dev_streq_cstr(rn, rl, "ax") || dev_streq_cstr(rn, rl, "al")) rr = RAX;
                        else if (dev_streq_cstr(rn, rl, "rcx") || dev_streq_cstr(rn, rl, "ecx") || dev_streq_cstr(rn, rl, "cx") || dev_streq_cstr(rn, rl, "cl")) rr = RCX;
                        else if (dev_streq_cstr(rn, rl, "rdx") || dev_streq_cstr(rn, rl, "edx") || dev_streq_cstr(rn, rl, "dx") || dev_streq_cstr(rn, rl, "dl")) rr = RDX;
                        else if (dev_streq_cstr(rn, rl, "rbx") || dev_streq_cstr(rn, rl, "ebx") || dev_streq_cstr(rn, rl, "bx") || dev_streq_cstr(rn, rl, "bl")) rr = RBX;
                        else if (dev_streq_cstr(rn, rl, "rsi") || dev_streq_cstr(rn, rl, "esi") || dev_streq_cstr(rn, rl, "si")) rr = RSI;
                        else if (dev_streq_cstr(rn, rl, "rdi") || dev_streq_cstr(rn, rl, "edi") || dev_streq_cstr(rn, rl, "di")) rr = RDI;
                        else if (dev_streq_cstr(rn, rl, "rsp") || dev_streq_cstr(rn, rl, "esp")) rr = RSP;
                        else if (dev_streq_cstr(rn, rl, "rbp") || dev_streq_cstr(rn, rl, "ebp")) rr = RBP;
                        else if (dev_streq_cstr(rn, rl, "r8")  || dev_streq_cstr(rn, rl, "r8d"))  rr = R8;
                        else if (dev_streq_cstr(rn, rl, "r9")  || dev_streq_cstr(rn, rl, "r9d"))  rr = R9;
                        else if (dev_streq_cstr(rn, rl, "r10") || dev_streq_cstr(rn, rl, "r10d")) rr = R10;
                        else if (dev_streq_cstr(rn, rl, "r11") || dev_streq_cstr(rn, rl, "r11d")) rr = R11;
                        else if (dev_streq_cstr(rn, rl, "r12") || dev_streq_cstr(rn, rl, "r12d")) rr = R12;
                        else if (dev_streq_cstr(rn, rl, "r13") || dev_streq_cstr(rn, rl, "r13d")) rr = R13;
                        else if (dev_streq_cstr(rn, rl, "r14") || dev_streq_cstr(rn, rl, "r14d")) rr = R14;
                        else if (dev_streq_cstr(rn, rl, "r15") || dev_streq_cstr(rn, rl, "r15d")) rr = R15;
                        if (rr >= 0) { l_kk = 3; l_ksym = (int32_t)rr; }
                    }
                    // GNU `__attribute__((cleanup(fn)))` (Linux 6.12 `guard()` / `scoped_guard()` / `CLASS()`!)
                    if (l_kk == 0 && dattr.cleanup_len > 0) {
                        int32_t csid = tu_find_sym(*env, cur.src, env->sym_hash,
                                                   dattr.cleanup_hash, cur.src + dattr.cleanup_off, dattr.cleanup_len);
                        if (csid >= 0) {
                            l_kk = 4;
                            l_ksym = csid;
                            env->syms[csid].is_referenced |= 1u;
                        }
                    }
                    if (l_kk == 0 && has_init && !ty_is_agg(vt) && vt.kind != TY_ARRAY && cur.kind() != TK_LBRACE) {
                        if (!is_kernel_model()) {
                            uint8_t ik0 = cur.kind();
                            uint8_t ik1 = cur.kind(1);
                            if ((ik0 == TK_INT || ik0 == TK_CHAR) && (ik1 == TK_SEMI || ik1 == TK_COMMA) &&
                                !ty_is_float(vt) && !(dflags & SF_VOLATILE)) {
                                l_kk = 1; l_kval = (int64_t)cur.tok_val();
                            }
                        } else {
                        uint32_t is = cur.pos, ie = cur.pos;
                        int pd = 0, bd = 0;
                        while (ie < cur.end) {
                            uint8_t tk = cur.kinds[ie];
                            if (tk == TK_LPAREN) pd++;
                            else if (tk == TK_RPAREN) { if (pd > 0) pd--; else break; }
                            else if (tk == TK_LBRACE) bd++;
                            else if (tk == TK_RBRACE) { if (bd > 0) bd--; else break; }
                            else if ((tk == TK_COMMA || tk == TK_SEMI) && pd == 0 && bd == 0) break;
                            ie++;
                        }
                        uint32_t gsid = 0; int64_t gadd = 0;
                        int64_t cval = 0;
                        if (!ty_is_float(vt) && !(dflags & SF_VOLATILE) && if_cond_maybe_const(is, ie) && is_range_const_bool(is, ie, cval)) {
                            l_kk = 1; l_kval = cval;
                        } else if ((vt.kind == TY_I8 || vt.kind == TY_I16 || vt.kind == TY_I32 || vt.kind == TY_I64) && !(dflags & SF_VOLATILE) &&
                                   is < ie && cur.kinds[is] == TK_BUILTIN_OBJ_SIZE && is + 1 < ie && cur.kinds[is + 1] == TK_LPAREN) {
                            // `int sz = __builtin_object_size(addr, type)`: fold unknown size to -1 (type 0/1) or 0 (type 2/3)
                            // for signed integer locals (e.g. Linux `check_copy_size` eliminating `__bad_copy_from`/`__bad_copy_to`).
                            TokCursor oc{cur.ts, is + 2, ie, cur.dscr};
                            int d = 0;
                            while (oc.pos < oc.end) {
                                uint8_t tk = oc.kind();
                                if (tk == TK_LPAREN) d++;
                                else if (tk == TK_RPAREN) { if (d == 0) break; d--; }
                                else if (tk == TK_COMMA && d == 0) break;
                                oc.pos++;
                            }
                            int64_t os_type = 0;
                            if (oc.match(TK_COMMA)) os_type = parse_const_expr(oc, *env, 0);
                            l_kk = 1;
                            l_kval = (os_type & 2) ? 0LL : -1LL;
                        } else if (try_extract_global_sym_expr(is, ie, false, gsid, gadd)) {
                            l_kk = 2; l_ksym = (int32_t)gsid; l_kval = gadd;
                        }
                        }
                    }
                    add_local(nh, no, nl, decl_tid, slot, 0, l_kval, l_kk, l_ksym);
                    if (has_init) {
                        bool fast_init_done = false;
                        if (!ty_is_agg(vt) && vt.kind != TY_ARRAY && cur.kind() != TK_LBRACE) {
                            uint32_t r_next = 0, r_tid = 0; int64_t r_iv = 0; int32_t r_slot = 0;
                            if (try_peek_imm_leaf(r_next, r_iv, r_tid)) {
                                uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA) {
                                    a.mov_ri64(RAX, (uint64_t)r_iv);
                                    emit_cast(r_tid, decl_tid);
                                    emit_store(decl_tid, RBP, slot);
                                    cur.pos = r_next;
                                    fast_init_done = true;
                                }
                            } else if (try_peek_local_scalar_leaf(r_next, r_slot, r_tid)) {
                                uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                                if (nk == TK_SEMI || nk == TK_COMMA) {
                                    emit_load(r_tid, RBP, r_slot);
                                    emit_cast(r_tid, decl_tid);
                                    emit_store(decl_tid, RBP, slot);
                                    cur.pos = r_next;
                                    fast_init_done = true;
                                }
                            }
                        }
                        if (!fast_init_done) gen_local_init(decl_tid, slot, false, depth + 1);
                    }
                }
            }
            if (!cur.match(TK_COMMA)) break;
        }
        cur.match(TK_SEMI);
    }

    // ---- Full GNU Extended Inline Assembly (`asm` / `asm volatile` / `asm goto`) ----
    __device__ __noinline__ void gen_inline_asm(int depth) {
        if constexpr (!ENABLE_INLINE_ASM) {
            cur.pos++;
            while (cur.kind() == TK_VOLATILE || cur.kind() == TK_CONST || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO) cur.pos++;
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            cur.match(TK_SEMI);
            return;
        }
        cur.pos++; // consume TK_ASM
        bool is_goto = false;
        while (cur.kind() == TK_VOLATILE || cur.kind() == TK_CONST || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO) {
            if (cur.kind() == TK_GOTO) is_goto = true;
            cur.pos++;
        }
        if (cur.kind() != TK_LPAREN) { cur.match(TK_SEMI); return; }
        uint32_t lp_save = cur.pos;
        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        uint32_t asm_end = (cur.pos > lp_save) ? (cur.pos - 1) : lp_save;
        cur.match(TK_SEMI);
        uint32_t after_semi = cur.pos;

        // Work inside [lp_save + 1, asm_end)
        TokCursor saved_cur = cur;
        cur.pos = lp_save + 1;
        cur.end = asm_end;

        // Helper: decode concatenated TK_STR tokens into dst[cap]
        auto decode_strs = [&](char* dst, uint32_t cap) -> uint32_t {
            uint32_t w = 0;
            while (cur.pos < cur.end && cur.kind() == TK_STR) {
                const char* s = cur.tok_str();
                uint32_t l = cur.tok_len();
                uint32_t i = (cur.tok_flags() & TF_WIDE) ? 2 : 1;
                uint32_t e = (l > 0) ? (l - 1) : 0;
                while (i < e) {
                    int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (unsigned char)s[i++];
                    if (w + 1 < cap) dst[w++] = (char)ch;
                }
                cur.pos++;
            }
            if (cap > 0) dst[w] = '\0';
            return w;
        };

        // 1. Decode template string (also record token span so Pass 7 re-decodes after nested-asm operands!)
        char* tpl = sc->asm_tpl;
        uint32_t tpl_tok_s = cur.pos;
        uint32_t tpl_len = decode_strs(tpl, 4095);
        uint32_t tpl_tok_e = cur.pos;

        // Fast path: empty barrier `asm volatile("" ::: "memory")` or `OPTIMIZER_HIDE_VAR`
        bool all_ws = true;
        for (uint32_t i = 0; i < tpl_len; i++) {
            char c = tpl[i];
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') { all_ws = false; break; }
        }
        if (all_ws && !is_goto) {
            // Handle tied input->output empty-template asm such as Linux `RELOC_HIDE` / `SHIFT_PERCPU_PTR`:
            //   `asm("" : "=r"(__ptr) : "0"(__p))` -> pure GPU IR `__ptr = __p;` (ZERO GAS!)
            if (cur.match(TK_COLON)) {
                uint32_t out_s[8], out_e[8], out_nl[8];
                uint64_t out_nh[8];
                int n_out = 0;
                while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                    uint64_t nh = 0; uint32_t nl = 0;
                    if (cur.match(TK_LBRACK)) {
                        if (cur.kind() == TK_IDENT) { nh = cur.tok_val(); nl = cur.tok_len(); cur.pos++; }
                        cur.match(TK_RBRACK);
                    }
                    char cstr[32];
                    decode_strs(cstr, 31);
                    if (cur.kind() == TK_LPAREN) {
                        uint32_t es = cur.pos + 1;
                        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        uint32_t ee = (cur.pos > es) ? (cur.pos - 1) : es;
                        if (n_out < 8) { out_s[n_out] = es; out_e[n_out] = ee; out_nh[n_out] = nh; out_nl[n_out] = nl; n_out++; }
                    }
                    if (!cur.match(TK_COMMA)) break;
                }
                if (n_out > 0 && cur.match(TK_COLON)) {
                    uint32_t in_s[8] = {}, in_e[8] = {};
                    bool has_tied[8] = {};
                    while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                        if (cur.match(TK_LBRACK)) {
                            if (cur.kind() == TK_IDENT) cur.pos++;
                            cur.match(TK_RBRACK);
                        }
                        char cstr[32];
                        uint32_t clen = decode_strs(cstr, 31);
                        int tied = -1;
                        for (uint32_t ci = 0; ci < clen; ci++) {
                            if (cstr[ci] >= '0' && cstr[ci] <= '7') { tied = cstr[ci] - '0'; break; }
                            if (cstr[ci] == '[') {
                                uint32_t ns = ci + 1;
                                while (ci < clen && cstr[ci] != ']') ci++;
                                uint32_t nlen = ci - ns;
                                uint64_t th = fnv1a_hash(cstr + ns, nlen);
                                for (int oi = 0; oi < n_out; oi++) {
                                    if (out_nl[oi] == nlen && out_nh[oi] == th) { tied = oi; break; }
                                }
                                break;
                            }
                        }
                        if (cur.kind() == TK_LPAREN) {
                            uint32_t is = cur.pos + 1;
                            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                            uint32_t ie = (cur.pos > is) ? (cur.pos - 1) : is;
                            if (tied >= 0 && tied < n_out && out_s[tied] < out_e[tied] && is < ie) {
                                in_s[tied] = is; in_e[tied] = ie; has_tied[tied] = true;
                            }
                        }
                        if (!cur.match(TK_COMMA)) break;
                    }
                    // Evaluate all tied inputs first into temp slots, then store to outputs (safe for swaps!)
                    int32_t val_slot[8] = {};
                    uint32_t in_tid[8] = {};
                    for (int oi = 0; oi < n_out; oi++) {
                        if (!has_tied[oi]) continue;
                        cur.pos = in_s[oi]; cur.end = in_e[oi];
                        ExprVal iv = gen_assign(depth + 1);
                        in_tid[oi] = ty_decay(*env, iv.type_id);
                        val_slot[oi] = alloc_stack(8, 8);
                        a.mov_mr64(RBP, val_slot[oi], RAX);
                    }
                    for (int oi = 0; oi < n_out; oi++) {
                        if (!has_tied[oi]) continue;
                        cur.pos = out_s[oi]; cur.end = out_e[oi];
                        ExprVal lv = gen_addr(depth + 1);
                        a.push(RAX);
                        a.mov_rm64(RAX, RBP, val_slot[oi]);
                        emit_cast(in_tid[oi], lv.type_id);
                        a.pop(RCX);
                        emit_store(lv.type_id, RCX, 0, lv.addr_space);
                    }
                }
            }
            a.asm_barrier();
            cur = saved_cur;
            cur.pos = after_semi;
            return;
        }

        // Real inline assembly -> mark TU for hybrid GAS `.s` + `/usr/bin/as`!
        atomicOr(&env->has_real_asm, 1u);

        struct AsmOp {
            uint64_t name_hash;
            uint32_t name_off, name_len;
            uint32_t expr_s, expr_e;
            uint32_t expr_tid;
            uint32_t sym_id;
            int64_t  imm_val;
            int32_t  addr_slot;
            int32_t  val_slot;
            uint32_t lbl_off, lbl_len;
            uint8_t  kind;          // 0=reg, 1=mem_reg, 2=mem_sym, 3=imm_const, 4=imm_sym, 5=cc_flag, 6=goto_lbl
            uint8_t  reg;           // 0..15
            uint8_t  size_bytes;    // 1,2,4,8
            uint8_t  is_output;
            uint8_t  addr_space;    // 0=normal, 1=__seg_gs, 2=__seg_fs
            uint8_t  is_rw;
            uint8_t  is_early;
            uint8_t  cc_code;
            uint8_t  allow_reg;
            uint8_t  allow_mem;
            uint8_t  allow_imm;
            uint8_t  want_qreg;     // 'q'/'Q' -> prefer RAX/RCX/RDX/RBX
            uint8_t  is_reg_var;    // global register var (`current_stack_pointer` -> %rsp directly!)
            int8_t   fixed_reg;     // -1 if none, else 0..15
            int8_t   tied_to;       // -1 if none, else output idx
        };

        static constexpr int MAX_ASM_OPS = 24;
        AsmOp ops[MAX_ASM_OPS];
        int n_ops = 0;
        int n_outputs = 0;
        uint32_t clobber_mask = 0;

        auto parse_cc_str = [](const char* s, uint32_t l) -> uint8_t {
            if (dev_streq_cstr(s, l, "e") || dev_streq_cstr(s, l, "z")) return CC_E;
            if (dev_streq_cstr(s, l, "ne") || dev_streq_cstr(s, l, "nz")) return CC_NE;
            if (dev_streq_cstr(s, l, "c") || dev_streq_cstr(s, l, "b") || dev_streq_cstr(s, l, "nae")) return CC_B;
            if (dev_streq_cstr(s, l, "nc") || dev_streq_cstr(s, l, "nb") || dev_streq_cstr(s, l, "ae")) return CC_AE;
            if (dev_streq_cstr(s, l, "a") || dev_streq_cstr(s, l, "nbe")) return CC_A;
            if (dev_streq_cstr(s, l, "be") || dev_streq_cstr(s, l, "na")) return CC_BE;
            if (dev_streq_cstr(s, l, "s")) return CC_S;
            if (dev_streq_cstr(s, l, "ns")) return CC_NS;
            if (dev_streq_cstr(s, l, "o")) return CC_O;
            if (dev_streq_cstr(s, l, "no")) return CC_NO;
            if (dev_streq_cstr(s, l, "p") || dev_streq_cstr(s, l, "pe")) return CC_P;
            if (dev_streq_cstr(s, l, "np") || dev_streq_cstr(s, l, "po")) return CC_NP;
            if (dev_streq_cstr(s, l, "l") || dev_streq_cstr(s, l, "nge")) return CC_L;
            if (dev_streq_cstr(s, l, "ge") || dev_streq_cstr(s, l, "nl")) return CC_GE;
            if (dev_streq_cstr(s, l, "le") || dev_streq_cstr(s, l, "ng")) return CC_LE;
            if (dev_streq_cstr(s, l, "g") || dev_streq_cstr(s, l, "nle")) return CC_G;
            return CC_E;
        };

        auto parse_operand_list = [&](bool is_out) {
            while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                if (n_ops >= MAX_ASM_OPS) {
                    while (cur.pos < cur.end && cur.kind() != TK_COLON) cur.pos++;
                    break;
                }
                AsmOp& op = ops[n_ops];
                memset(&op, 0, sizeof(op));
                op.fixed_reg = -1;
                op.tied_to = -1;
                op.is_output = is_out ? 1 : 0;
                op.size_bytes = 8;

                // Optional `[name]`
                if (cur.match(TK_LBRACK)) {
                    if (cur.kind() == TK_IDENT) {
                        op.name_hash = cur.tok_val();
                        op.name_off  = cur.tok_off();
                        op.name_len  = cur.tok_len();
                        cur.pos++;
                    }
                    cur.match(TK_RBRACK);
                }

                // Constraint string
                char cstr[64];
                uint32_t clen = decode_strs(cstr, 63);
                uint32_t ci = 0;
                while (ci < clen && cstr[ci] != ',') {
                    char ch = cstr[ci++];
                    if (ch == '=') { op.is_output = 1; }
                    else if (ch == '+') { op.is_output = 1; op.is_rw = 1; }
                    else if (ch == '&') { op.is_early = 1; }
                    else if (ch == '@' && ci + 2 <= clen && cstr[ci] == 'c' && cstr[ci+1] == 'c') {
                        ci += 2;
                        op.kind = 5; // cc_flag
                        op.cc_code = parse_cc_str(cstr + ci, clen - ci);
                        break;
                    }
                    else if (ch == 'a') { op.fixed_reg = RAX; op.allow_reg = 1; }
                    else if (ch == 'b') { op.fixed_reg = RBX; op.allow_reg = 1; }
                    else if (ch == 'c') { op.fixed_reg = RCX; op.allow_reg = 1; }
                    else if (ch == 'd') { op.fixed_reg = RDX; op.allow_reg = 1; }
                    else if (ch == 'S') { op.fixed_reg = RSI; op.allow_reg = 1; }
                    else if (ch == 'D') { op.fixed_reg = RDI; op.allow_reg = 1; }
                    else if (ch == 'A') { op.fixed_reg = RAX; op.allow_reg = 1; clobber_mask |= (1u << RDX); }
                    else if (ch == 'q' || ch == 'Q') { op.allow_reg = 1; op.want_qreg = 1; }
                    else if (ch == 'r' || ch == 'R' || ch == 'l' || ch == 'U') { op.allow_reg = 1; }
                    else if (ch == 'g') { op.allow_reg = 1; op.allow_mem = 1; op.allow_imm = 1; }
                    else if (ch == 'm' || ch == 'o' || ch == 'V') { op.allow_mem = 1; }
                    else if (ch == 'p') { op.allow_imm = 1; op.allow_reg = 1; }
                    else if (ch == 'i' || ch == 'n' || ch == 'N' || ch == 'I' || ch == 'J' ||
                             ch == 'K' || ch == 'L' || ch == 'M' || ch == 'e' || ch == 'Z' || ch == 's') {
                        op.allow_imm = 1;
                    } else if (ch >= '0' && ch <= '9') {
                        int tidx = ch - '0';
                        while (ci < clen && cstr[ci] >= '0' && cstr[ci] <= '9') tidx = tidx * 10 + (cstr[ci++] - '0');
                        if (tidx < n_outputs) op.tied_to = (int8_t)tidx;
                    } else if (ch == '[') {
                        uint32_t ns = ci;
                        while (ci < clen && cstr[ci] != ']') ci++;
                        uint32_t nl = ci - ns;
                        if (ci < clen) ci++;
                        uint64_t nh = fnv1a_hash(cstr + ns, nl);
                        for (int k = 0; k < n_outputs; k++) {
                            if (ops[k].name_len == nl && ops[k].name_hash == nh &&
                                dev_streq(cur.src + ops[k].name_off, ops[k].name_len, cstr + ns, nl)) {
                                op.tied_to = (int8_t)k; break;
                            }
                        }
                    }
                }

                // Operand expression `( expr )`
                if (cur.kind() == TK_LPAREN) {
                    op.expr_s = cur.pos + 1;
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    op.expr_e = (cur.pos > op.expr_s) ? (cur.pos - 1) : op.expr_s;
                }
                n_ops++;
                if (is_out) n_outputs++;
                if (!cur.match(TK_COMMA)) break;
            }
        };

        // 2. Parse : outputs : inputs : clobbers : goto_labels
        if (cur.match(TK_COLON)) {
            parse_operand_list(true);
            if (cur.match(TK_COLON)) {
                parse_operand_list(false);
                if (cur.match(TK_COLON)) {
                    // Clobbers
                    while (cur.pos < cur.end && cur.kind() != TK_COLON) {
                        char cl[32];
                        uint32_t cll = decode_strs(cl, 31);
                        const char* r = (cll > 0 && cl[0] == '%') ? (cl + 1) : cl;
                        uint32_t rl = (cll > 0 && cl[0] == '%') ? (cll - 1) : cll;
                        if (dev_streq_cstr(r, rl, "rax") || dev_streq_cstr(r, rl, "eax") || dev_streq_cstr(r, rl, "ax") || dev_streq_cstr(r, rl, "al")) clobber_mask |= (1u << RAX);
                        else if (dev_streq_cstr(r, rl, "rcx") || dev_streq_cstr(r, rl, "ecx") || dev_streq_cstr(r, rl, "cx") || dev_streq_cstr(r, rl, "cl")) clobber_mask |= (1u << RCX);
                        else if (dev_streq_cstr(r, rl, "rdx") || dev_streq_cstr(r, rl, "edx") || dev_streq_cstr(r, rl, "dx") || dev_streq_cstr(r, rl, "dl")) clobber_mask |= (1u << RDX);
                        else if (dev_streq_cstr(r, rl, "rbx") || dev_streq_cstr(r, rl, "ebx") || dev_streq_cstr(r, rl, "bx") || dev_streq_cstr(r, rl, "bl")) clobber_mask |= (1u << RBX);
                        else if (dev_streq_cstr(r, rl, "rsi") || dev_streq_cstr(r, rl, "esi") || dev_streq_cstr(r, rl, "si")) clobber_mask |= (1u << RSI);
                        else if (dev_streq_cstr(r, rl, "rdi") || dev_streq_cstr(r, rl, "edi") || dev_streq_cstr(r, rl, "di")) clobber_mask |= (1u << RDI);
                        else if (dev_streq_cstr(r, rl, "r8") || dev_streq_cstr(r, rl, "r8d")) clobber_mask |= (1u << R8);
                        else if (dev_streq_cstr(r, rl, "r9") || dev_streq_cstr(r, rl, "r9d")) clobber_mask |= (1u << R9);
                        else if (dev_streq_cstr(r, rl, "r10") || dev_streq_cstr(r, rl, "r10d")) clobber_mask |= (1u << R10);
                        else if (dev_streq_cstr(r, rl, "r11") || dev_streq_cstr(r, rl, "r11d")) clobber_mask |= (1u << R11);
                        else if (dev_streq_cstr(r, rl, "r12") || dev_streq_cstr(r, rl, "r12d")) clobber_mask |= (1u << R12);
                        else if (dev_streq_cstr(r, rl, "r13") || dev_streq_cstr(r, rl, "r13d")) clobber_mask |= (1u << R13);
                        else if (dev_streq_cstr(r, rl, "r14") || dev_streq_cstr(r, rl, "r14d")) clobber_mask |= (1u << R14);
                        else if (dev_streq_cstr(r, rl, "r15") || dev_streq_cstr(r, rl, "r15d")) clobber_mask |= (1u << R15);
                        if (!cur.match(TK_COMMA)) break;
                    }
                    if (cur.match(TK_COLON)) {
                        // Goto labels (`asm goto (... : : : : lbl1, lbl2)`)
                        while (cur.pos < cur.end && n_ops < MAX_ASM_OPS) {
                            if (cur.kind() == TK_IDENT) {
                                AsmOp& op = ops[n_ops++];
                                memset(&op, 0, sizeof(op));
                                op.kind = 6; // goto_lbl
                                op.name_hash = cur.tok_val();
                                op.name_off  = cur.tok_off();
                                op.name_len  = cur.tok_len();
                                op.lbl_off   = cur.tok_off();
                                op.lbl_len   = cur.tok_len();
                                op.fixed_reg = -1; op.tied_to = -1;
                                cur.pos++;
                            }
                            if (!cur.match(TK_COMMA)) break;
                        }
                    }
                }
            }
        }

        // 3. Classify operands & allocate registers cleanly (avoiding conflicts + clobbers!)
        uint32_t used_regs = 0;
        // Pass 3a: reserve global register variables (e.g. ASM_CALL_CONSTRAINT `"+r"(current_stack_pointer)`) & fixed regs first!
        for (int i = 0; i < n_ops; i++) {
            if (ops[i].kind == 5 || ops[i].kind == 6) continue;
            if (ops[i].expr_s + 1 == ops[i].expr_e && cur.kinds[ops[i].expr_s] == TK_IDENT) {
                uint32_t ep = ops[i].expr_s;
                int32_t li = find_local(cur.vals[ep], cur.src + cur.offs[ep], cur.lens[ep]);
                if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind == 3 &&
                    ops[i].fixed_reg < 0 && ops[i].tied_to < 0 && ops[i].allow_reg) {
                    // Local explicit register variable (`register unsigned long __val_gu asm("%rdx");`)!
                    ops[i].fixed_reg = (int8_t)sc->locals[li].known_sym_id;
                }
                if (li < 0) {
                    int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[ep], cur.src + cur.offs[ep], cur.lens[ep]);
                    if (sid >= 0 && env->syms[sid].section == SEC_REGVAR) {
                        uint8_t rr = RSP;
                        if (env->syms[sid].asm_name_len > 0) {
                            const char* rn = tu_str_ptr(*env, cur.src, env->syms[sid].asm_name_off);
                            uint32_t rl = env->syms[sid].asm_name_len;
                            if (rl > 0 && rn[0] == '%') { rn++; rl--; }
                            if (dev_streq_cstr(rn, rl, "rsp") || dev_streq_cstr(rn, rl, "esp")) rr = RSP;
                            else if (dev_streq_cstr(rn, rl, "rbp") || dev_streq_cstr(rn, rl, "ebp")) rr = RBP;
                            else if (dev_streq_cstr(rn, rl, "rbx") || dev_streq_cstr(rn, rl, "ebx")) rr = RBX;
                        }
                        ops[i].kind = 0;
                        ops[i].fixed_reg = (int8_t)rr;
                        ops[i].reg = rr;
                        ops[i].size_bytes = 8;
                        ops[i].is_reg_var = 1;
                        used_regs |= (1u << rr);
                        continue;
                    }
                }
            }
            if (ops[i].fixed_reg >= 0 && ops[i].tied_to < 0) {
                ops[i].kind = 0;
                ops[i].reg = (uint8_t)ops[i].fixed_reg;
                used_regs |= (1u << ops[i].reg);
            }
        }
        // Pass 3b: classify immediates & direct memory symbols
        for (int i = 0; i < n_ops; i++) {
            AsmOp& op = ops[i];
            if (op.kind == 5 || op.kind == 6 || op.fixed_reg >= 0 || op.tied_to >= 0) continue;
            if (!op.is_output && op.allow_imm) {
                int64_t iv = 0;
                if (is_range_pure_const(op.expr_s, op.expr_e, iv)) {
                    op.kind = 3; op.imm_val = iv; continue;
                }
                uint32_t gsid = 0; int64_t gadd = 0;
                if (try_extract_global_sym_expr(op.expr_s, op.expr_e, false, gsid, gadd)) {
                    op.kind = 4; op.sym_id = gsid; op.imm_val = gadd; continue;
                }
                // String-literal immediate `"i"(__FILE__)` (e.g. Linux CONFIG_DEBUG_BUGVERBOSE `__bug_table`)!
                uint32_t ss = op.expr_s, se = op.expr_e;
                while (ss + 1 < se && cur.kinds[ss] == TK_LPAREN && cur.kinds[se - 1] == TK_RPAREN) { ss++; se--; }
                if (ss < se && cur.kinds[ss] == TK_STR) {
                    bool all_str = true;
                    for (uint32_t sp = ss; sp < se; sp++) if (cur.kinds[sp] != TK_STR) { all_str = false; break; }
                    if (all_str) {
                        TokCursor sc_str{cur.ts, ss, se, cur.dscr};
                        uint32_t slen = 0;
                        uint32_t roff = emit_string_to_rodata(sc_str, *env, slen);
                        op.kind = 7; op.imm_val = (int64_t)roff; continue;
                    }
                }
                if (!op.allow_reg && !op.allow_mem) {
                    TokCursor ec{cur.ts, op.expr_s, op.expr_e, cur.dscr};
                    LocalTypedefTable lt = get_ltabs();
                    ConstEval ev{ec, *env, 0, &lt};
                    int64_t cv = ev.eval_cond();
                    if (ec.pos == op.expr_e && !ev.failed) {
                        op.kind = 3; op.imm_val = cv; continue;
                    }
                }
            }
            if (op.allow_mem && !op.allow_reg) {
                uint32_t gsid = 0; int64_t gadd = 0;
                if (try_extract_global_sym_expr(op.expr_s, op.expr_e, true, gsid, gadd)) {
                    op.kind = 2; op.sym_id = gsid; op.imm_val = gadd; continue;
                }
                op.kind = 1; // mem_reg: will allocate addr reg below!
            } else {
                op.kind = 0; // general reg
            }
        }
        // Pass 3c: allocate GP registers for remaining reg and mem_reg operands
        static const uint8_t Q_POOL[14] = {RAX, RCX, RDX, RBX, RSI, RDI, R8, R9, R10, R11, R12, R13, R14, R15};
        static const uint8_t R_POOL[14] = {RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11, RBX, R12, R13, R14, R15};
        for (int i = 0; i < n_ops; i++) {
            AsmOp& op = ops[i];
            if (op.tied_to >= 0 || op.fixed_reg >= 0) continue;
            if (op.kind != 0 && op.kind != 1) continue;
            const uint8_t* pool = op.want_qreg ? Q_POOL : R_POOL;
            uint32_t avoid = used_regs | clobber_mask;
            int chosen = -1;
            for (int k = 0; k < 14; k++) {
                if (!(avoid & (1u << pool[k]))) { chosen = pool[k]; break; }
            }
            if (chosen < 0) {
                for (int k = 0; k < 14; k++) {
                    if (!(used_regs & (1u << pool[k]))) { chosen = pool[k]; break; }
                }
            }
            if (chosen < 0) chosen = RAX;
            op.reg = (uint8_t)chosen;
            used_regs |= (1u << op.reg);
        }
        // Pass 3d: resolve tied inputs ("0" / "[name]")
        for (int i = 0; i < n_ops; i++) {
            if (ops[i].tied_to >= 0) {
                int t = ops[i].tied_to;
                ops[i].kind = ops[t].kind;
                ops[i].reg  = ops[t].reg;
                ops[i].sym_id = ops[t].sym_id;
                ops[i].imm_val = ops[t].imm_val;
            }
        }

        // 4. Evaluate all C operand expressions into dedicated stack temp slots (ZERO reg collisions!)
        for (int i = 0; i < n_ops; i++) {
            AsmOp& op = ops[i];
            if (op.kind == 6 || op.is_reg_var || op.expr_s >= op.expr_e) continue;
            cur.pos = op.expr_s;
            cur.end = op.expr_e;
            if (op.is_output) {
                if (op.kind == 2) {
                    // Direct global mem symbol — just infer type size + addr_space
                    uint32_t sa = a.pos, sr = a.num_relocs; bool sov = a.overflow;
                    ExprVal v = gen_addr(depth + 1);
                    a.pos = sa; a.num_relocs = sr; a.overflow = sov;
                    op.expr_tid = v.type_id;
                    op.addr_space = v.addr_space;
                    uint32_t sz = env->types[v.type_id].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                } else {
                    ExprVal lv = gen_addr(depth + 1);
                    op.expr_tid = lv.type_id;
                    op.addr_space = lv.addr_space;
                    uint32_t sz = env->types[lv.type_id].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                    op.addr_slot = alloc_stack(8, 8);
                    a.mov_mr64(RBP, op.addr_slot, RAX);
                    op.val_slot = alloc_stack(8, 8);
                    if (op.kind == 1) {
                        // mem_reg: val_slot holds the lvalue ADDRESS to load into (%reg)!
                        a.mov_mr64(RBP, op.val_slot, RAX);
                    } else if (op.is_rw && op.kind == 0) {
                        // "+r": load current value into val_slot!
                        emit_load(lv.type_id, RAX, 0, lv.addr_space);
                        a.mov_mr64(RBP, op.val_slot, RAX);
                    }
                }
            } else {
                if (op.kind == 0) {
                    ExprVal iv = gen_assign(depth + 1);
                    uint32_t dt = ty_decay(*env, iv.type_id);
                    op.expr_tid = dt;
                    uint32_t sz = env->types[dt].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                    if (op.tied_to >= 0) {
                        // Tied input overwrites output's input val_slot!
                        a.mov_mr64(RBP, ops[op.tied_to].val_slot, RAX);
                        op.val_slot = ops[op.tied_to].val_slot;
                    } else {
                        op.val_slot = alloc_stack(8, 8);
                        a.mov_mr64(RBP, op.val_slot, RAX);
                    }
                } else if (op.kind == 1) {
                    ExprVal lv = gen_addr(depth + 1);
                    op.expr_tid = lv.type_id;
                    op.addr_space = lv.addr_space;
                    uint32_t sz = env->types[lv.type_id].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                    op.val_slot = alloc_stack(8, 8);
                    a.mov_mr64(RBP, op.val_slot, RAX);
                } else if (op.kind == 2) {
                    uint32_t sa = a.pos, sr = a.num_relocs; bool sov = a.overflow;
                    ExprVal v = gen_addr(depth + 1);
                    a.pos = sa; a.num_relocs = sr; a.overflow = sov;
                    op.expr_tid = env->syms[op.sym_id].type_id;
                    op.addr_space = v.addr_space;
                    uint32_t sz = env->types[op.expr_tid].size;
                    op.size_bytes = (sz == 1 || sz == 2 || sz == 4 || sz == 8) ? (uint8_t)sz : 8;
                }
            }
        }

        // 5. Save any callee-saved registers used or clobbered by this asm block into [rbp - slot] (RSP untouched!)
        static const uint8_t CALLEE_R[5] = {RBX, R12, R13, R14, R15};
        uint32_t touch_mask = used_regs | clobber_mask;
        int32_t csave_slot[5] = {0, 0, 0, 0, 0};
        for (int r = 0; r < 5; r++) {
            if (touch_mask & (1u << CALLEE_R[r])) {
                csave_slot[r] = alloc_stack(8, 8);
                a.mov_mr64(RBP, csave_slot[r], CALLEE_R[r]);
            }
        }

        // 6. Load input / read-write / mem_reg registers right before IR_INLINE_ASM!
        for (int i = 0; i < n_ops; i++) {
            const AsmOp& op = ops[i];
            if (op.is_reg_var) continue;
            if (op.kind == 0) {
                if (!op.is_output || op.is_rw) {
                    a.mov_rm64(op.reg, RBP, op.val_slot);
                }
            } else if (op.kind == 1) {
                a.mov_rm64(op.reg, RBP, op.val_slot);
            }
        }

        // 7. Re-decode template (Pass 4 nested `asm` operands may have reused sc->asm_tpl!) and instantiate -> env.asm_text!
        cur.pos = tpl_tok_s;
        cur.end = tpl_tok_e;
        tpl_len = decode_strs(tpl, 4095);
        for (int i = 0; i < n_ops; i++) {
            if ((ops[i].kind == 2 || ops[i].kind == 4) && ops[i].sym_id < env->num_syms) {
                env->syms[ops[i].sym_id].is_referenced = 2;
            }
        }
        char* inst = sc->asm_inst;
        uint32_t ipos = 0;
        const uint32_t icap = 8190;
        auto putc_i = [&](char c) { if (ipos < icap) inst[ipos++] = c; };
        auto puts_i = [&](const char* s, uint32_t l) { for (uint32_t k = 0; k < l && ipos < icap; k++) inst[ipos++] = s[k]; };
        auto put_cstr = [&](const char* s) { while (*s && ipos < icap) inst[ipos++] = *s++; };
        auto put_i64 = [&](int64_t v) {
            if (v < 0) { putc_i('-'); v = -v; }
            char tmp[24]; int k = 0;
            uint64_t u = (uint64_t)v;
            do { tmp[k++] = '0' + (char)(u % 10); u /= 10; } while (u);
            while (k--) putc_i(tmp[k]);
        };
        auto put_reg = [&](uint8_t r, char mod, uint8_t sz, bool no_pct) {
            static const char* R64[16] = {"rax","rcx","rdx","rbx","rsp","rbp","rsi","rdi","r8","r9","r10","r11","r12","r13","r14","r15"};
            static const char* R32[16] = {"eax","ecx","edx","ebx","esp","ebp","esi","edi","r8d","r9d","r10d","r11d","r12d","r13d","r14d","r15d"};
            static const char* R16[16] = {"ax","cx","dx","bx","sp","bp","si","di","r8w","r9w","r10w","r11w","r12w","r13w","r14w","r15w"};
            static const char* R8L[16] = {"al","cl","dl","bl","spl","bpl","sil","dil","r8b","r9b","r10b","r11b","r12b","r13b","r14b","r15b"};
            static const char* R8H[4]  = {"ah","ch","dh","bh"};
            if (!no_pct) putc_i('%');
            if (mod == 'h' && r < 4) put_cstr(R8H[r]);
            else if (mod == 'b' || (mod == 0 && sz == 1)) put_cstr(R8L[r & 15]);
            else if (mod == 'w' || (mod == 0 && sz == 2)) put_cstr(R16[r & 15]);
            else if (mod == 'k' || (mod == 0 && sz == 4)) put_cstr(R32[r & 15]);
            else put_cstr(R64[r & 15]);
        };
        auto put_sym_name = [&](uint32_t sid) {
            const SymRec& s = env->syms[sid];
            if (s.asm_name_len > 0) puts_i(tu_str_ptr(*env, cur.src, s.asm_name_off), s.asm_name_len);
            else puts_i(tu_str_ptr(*env, cur.src, s.name_off), s.name_len);
        };

        uint32_t uniq_id = func_sym_id * 1024u + (asm_seq++);
        uint32_t ti = 0;
        bool in_dialect = false;
        while (ti < tpl_len) {
            char c = tpl[ti++];
            if (c == '{') {
                // Only enter AT&T/Intel dialect mode `{att|intel}` if matching `|` precedes `}`!
                bool has_bar = false;
                for (uint32_t k = ti; k < tpl_len && tpl[k] != '}' && tpl[k] != '\n'; k++) {
                    if (tpl[k] == '|') { has_bar = true; break; }
                }
                if (has_bar) { in_dialect = true; continue; }
                putc_i(c); continue;
            }
            if (c == '|' && in_dialect) {
                while (ti < tpl_len && tpl[ti] != '}') ti++;
                if (ti < tpl_len) ti++;
                in_dialect = false;
                continue;
            }
            if (c == '}' && in_dialect) { in_dialect = false; continue; }
            if (c != '%') { putc_i(c); continue; }
            if (ti >= tpl_len) { putc_i('%'); break; }
            char nc = tpl[ti];
            if (nc == '%') { putc_i('%'); ti++; continue; }
            if (nc == '=') { put_i64((int64_t)uniq_id); ti++; continue; }
            if (nc == '{' || nc == '}' || nc == '|') { putc_i(nc); ti++; continue; }

            char mod = 0;
            if (nc == 'b' || nc == 'h' || nc == 'w' || nc == 'k' || nc == 'q' ||
                nc == 'c' || nc == 'n' || nc == 'P' || nc == 'a' || nc == 'l' ||
                nc == 'z' || nc == 'V' || nc == 'p') {
                mod = nc; ti++;
            }
            int op_idx = -1;
            if (ti < tpl_len && tpl[ti] == '[') {
                ti++;
                uint32_t ns = ti;
                while (ti < tpl_len && tpl[ti] != ']') ti++;
                uint32_t nl = ti - ns;
                if (ti < tpl_len) ti++;
                uint64_t nh = fnv1a_hash(tpl + ns, nl);
                for (int k = 0; k < n_ops; k++) {
                    if (ops[k].name_len == nl && ops[k].name_hash == nh &&
                        dev_streq(cur.src + ops[k].name_off, ops[k].name_len, tpl + ns, nl)) {
                        op_idx = k; break;
                    }
                }
            } else if (ti < tpl_len && tpl[ti] >= '0' && tpl[ti] <= '9') {
                int idx = tpl[ti++] - '0';
                if (ti < tpl_len && tpl[ti] >= '0' && tpl[ti] <= '9' && (idx * 10 + (tpl[ti] - '0')) < n_ops) {
                    idx = idx * 10 + (tpl[ti++] - '0');
                }
                if (idx < n_ops) op_idx = idx;
            }

            if (op_idx < 0) {
                putc_i('%'); if (mod) putc_i(mod);
                continue;
            }

            const AsmOp& op = ops[op_idx];
            if (mod == 'z') {
                putc_i(op.size_bytes == 1 ? 'b' : (op.size_bytes == 2 ? 'w' : (op.size_bytes == 4 ? 'l' : 'q')));
                continue;
            }
            if (op.kind == 6 || mod == 'l') {
                // C goto label: .Lclbl_<func_sym_id>[_i<inline_id>]_<name>
                put_cstr(".Lclbl_"); put_i64((int64_t)func_sym_id);
                if (cur_inline_id > 0) { put_cstr("_i"); put_i64((int64_t)cur_inline_id); }
                putc_i('_');
                puts_i(cur.src + op.lbl_off, op.lbl_len);
            } else if (op.kind == 0) {
                put_reg(op.reg, (mod == 'V') ? 'q' : mod, op.size_bytes, mod == 'V');
            } else if (op.kind == 1) {
                if (mod == 'a' || mod == 'P' || mod == 'c') {
                    put_reg(op.reg, 'q', 8, false);
                } else {
                    if (op.addr_space == 1) put_cstr("%gs:");
                    else if (op.addr_space == 2) put_cstr("%fs:");
                    putc_i('('); put_reg(op.reg, 'q', 8, false); putc_i(')');
                }
            } else if (op.kind == 2) {
                if (mod != 'c' && mod != 'P' && mod != 'a') {
                    if (op.addr_space == 1) put_cstr("%gs:");
                    else if (op.addr_space == 2) put_cstr("%fs:");
                }
                put_sym_name(op.sym_id);
                if (op.imm_val > 0) { putc_i('+'); put_i64(op.imm_val); }
                else if (op.imm_val < 0) { put_i64(op.imm_val); }
                if (mod != 'c' && mod != 'P' && mod != 'a') put_cstr("(%rip)");
            } else if (op.kind == 3) {
                int64_t v = (mod == 'n') ? -op.imm_val : op.imm_val;
                if (mod != 'c' && mod != 'n' && mod != 'P' && mod != 'a') putc_i('$');
                put_i64(v);
            } else if (op.kind == 4) {
                if (mod != 'c' && mod != 'P' && mod != 'a') putc_i('$');
                put_sym_name(op.sym_id);
                if (op.imm_val > 0) { putc_i('+'); put_i64(op.imm_val); }
                else if (op.imm_val < 0) { put_i64(op.imm_val); }
            } else if (op.kind == 7) {
                if (mod != 'c' && mod != 'P' && mod != 'a') putc_i('$');
                put_cstr("__gpucc_rodata");
                if (op.imm_val > 0) { putc_i('+'); put_i64(op.imm_val); }
            }
        }
        putc_i('\n');

        // Tier-1 On-GPU Inline-ASM Encoder: encodes common 1-instruction kernel inline asm
        // directly into IR_RAW_BYTES with ZERO GAS! Complex/directive/label asm falls through cleanly to Mini-GAS!
        auto try_encode_simple_asm = [&](const char* s, uint32_t len, uint8_t out[16], uint8_t& olen) -> bool {
            olen = 0;
            uint32_t p = 0;
            auto skip_ws_cmt = [&]() {
                while (p < len) {
                    if (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r' || s[p] == ';') { p++; continue; }
                    if (p + 1 < len && s[p] == '/' && s[p + 1] == '*') {
                        p += 2;
                        while (p + 1 < len && !(s[p] == '*' && s[p + 1] == '/')) p++;
                        if (p + 1 < len) p += 2; else p = len;
                        continue;
                    }
                    break;
                }
            };
            auto parse_reg = [&](uint8_t& reg, uint8_t& sz) -> bool {
                while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
                if (p >= len || s[p] != '%') return false;
                p++;
                uint32_t rs = p;
                while (p < len && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= '0' && s[p] <= '9'))) p++;
                uint32_t rl = p - rs;
                const char* r = s + rs;
                // 64-bit
                if (rl == 3 && r[0] == 'r') {
                    if (r[1]=='a'&&r[2]=='x') { reg=0; sz=8; return true; }
                    if (r[1]=='c'&&r[2]=='x') { reg=1; sz=8; return true; }
                    if (r[1]=='d'&&r[2]=='x') { reg=2; sz=8; return true; }
                    if (r[1]=='b'&&r[2]=='x') { reg=3; sz=8; return true; }
                    if (r[1]=='s'&&r[2]=='p') { reg=4; sz=8; return true; }
                    if (r[1]=='b'&&r[2]=='p') { reg=5; sz=8; return true; }
                    if (r[1]=='s'&&r[2]=='i') { reg=6; sz=8; return true; }
                    if (r[1]=='d'&&r[2]=='i') { reg=7; sz=8; return true; }
                    if (r[1]=='1'&&r[2]>='0'&&r[2]<='5') { reg=10+(r[2]-'0'); sz=8; return true; }
                }
                if (rl == 2 && r[0] == 'r' && r[1] >= '8' && r[1] <= '9') { reg = (uint8_t)(r[1]-'0'); sz=8; return true; }
                // 32-bit
                if (rl == 3 && r[0] == 'e') {
                    if (r[1]=='a'&&r[2]=='x') { reg=0; sz=4; return true; }
                    if (r[1]=='c'&&r[2]=='x') { reg=1; sz=4; return true; }
                    if (r[1]=='d'&&r[2]=='x') { reg=2; sz=4; return true; }
                    if (r[1]=='b'&&r[2]=='x') { reg=3; sz=4; return true; }
                    if (r[1]=='s'&&r[2]=='p') { reg=4; sz=4; return true; }
                    if (r[1]=='b'&&r[2]=='p') { reg=5; sz=4; return true; }
                    if (r[1]=='s'&&r[2]=='i') { reg=6; sz=4; return true; }
                    if (r[1]=='d'&&r[2]=='i') { reg=7; sz=4; return true; }
                }
                if (rl == 3 && r[0] == 'r' && r[1] >= '8' && r[1] <= '9' && r[2] == 'd') { reg=(uint8_t)(r[1]-'0'); sz=4; return true; }
                if (rl == 4 && r[0] == 'r' && r[1] == '1' && r[2] >= '0' && r[2] <= '5' && r[3] == 'd') { reg=10+(r[2]-'0'); sz=4; return true; }
                // 16-bit & 8-bit (for in/out)
                if (rl == 2) {
                    if (r[0]=='a'&&r[1]=='l') { reg=0; sz=1; return true; }
                    if (r[0]=='a'&&r[1]=='x') { reg=0; sz=2; return true; }
                    if (r[0]=='d'&&r[1]=='x') { reg=2; sz=2; return true; }
                }
                return false;
            };
            auto parse_mem_ind = [&](uint8_t& base) -> bool {
                while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
                if (p >= len || s[p] != '(') return false;
                p++;
                uint8_t sz = 0;
                if (!parse_reg(base, sz) || sz != 8) return false;
                while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
                if (p >= len || s[p] != ')') return false;
                p++;
                return true;
            };
            auto emit_rex = [&](bool w, uint8_t reg, uint8_t rm) {
                uint8_t v = 0x40 | (w ? 8 : 0) | ((reg >> 3) ? 4 : 0) | ((rm >> 3) ? 1 : 0);
                if (v != 0x40) out[olen++] = v;
            };
            auto emit_modrm_ind = [&](uint8_t reg_f, uint8_t base) {
                uint8_t b3 = base & 7;
                if (b3 == 5) { // %rbp/%r13 needs disp8=0
                    out[olen++] = (uint8_t)((1 << 6) | ((reg_f & 7) << 3) | 5);
                    out[olen++] = 0;
                } else if (b3 == 4) { // %rsp/%r12 needs SIB
                    out[olen++] = (uint8_t)(((reg_f & 7) << 3) | 4);
                    out[olen++] = 0x24;
                } else {
                    out[olen++] = (uint8_t)(((reg_f & 7) << 3) | b3);
                }
            };
            auto check_end = [&]() -> bool { skip_ws_cmt(); return p == len; };
            auto eat_comma = [&]() -> bool {
                while (p < len && (s[p] == ' ' || s[p] == '\t')) p++;
                if (p >= len || s[p] != ',') return false;
                p++; return true;
            };

            skip_ws_cmt();
            if (p == len) return true; // empty / comment-only -> 0 bytes!

            // `.byte 0x0f, 0x0b` (BUG() / ud2)
            if (p + 5 < len && dev_streq_cstr(s + p, 5, ".byte") && (s[p + 5] == ' ' || s[p + 5] == '\t')) {
                uint32_t sp = p + 5;
                while (sp < len && (s[sp] == ' ' || s[sp] == '\t')) sp++;
                if (sp + 10 <= len && dev_streq_cstr(s + sp, 4, "0x0f")) {
                    sp += 4;
                    while (sp < len && (s[sp] == ' ' || s[sp] == '\t' || s[sp] == ',')) sp++;
                    if (sp + 4 <= len && dev_streq_cstr(s + sp, 4, "0x0b")) {
                        p = sp + 4;
                        if (check_end()) { out[0] = 0x0F; out[1] = 0x0B; olen = 2; return true; }
                    }
                }
                return false;
            }

            // Optional `lock` prefix
            bool has_lock = false;
            if (p + 4 < len && dev_streq_cstr(s + p, 4, "lock") &&
                (s[p + 4] == ' ' || s[p + 4] == '\t' || s[p + 4] == ';' || s[p + 4] == '\n')) {
                has_lock = true; p += 4;
                skip_ws_cmt();
            }

            uint32_t ms = p;
            while (p < len && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= '0' && s[p] <= '9'))) p++;
            uint32_t ml = p - ms;
            const char* m = s + ms;
            if (ml == 0) return false;

            // Zero-operand instructions
            if (!has_lock) {
                if (ml == 3 && dev_streq_cstr(m, 3, "ud2") && check_end())    { out[0]=0x0F; out[1]=0x0B; olen=2; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "cli") && check_end())    { out[0]=0xFA; olen=1; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "sti") && check_end())    { out[0]=0xFB; olen=1; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "nop") && check_end())    { out[0]=0x90; olen=1; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "cld") && check_end())    { out[0]=0xFC; olen=1; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "std") && check_end())    { out[0]=0xFD; olen=1; return true; }
                if (ml == 5 && dev_streq_cstr(m, 5, "pause") && check_end())  { out[0]=0xF3; out[1]=0x90; olen=2; return true; }
                if (ml == 5 && dev_streq_cstr(m, 5, "cpuid") && check_end())  { out[0]=0x0F; out[1]=0xA2; olen=2; return true; }
                if (ml == 5 && dev_streq_cstr(m, 5, "rdtsc") && check_end())  { out[0]=0x0F; out[1]=0x31; olen=2; return true; }
                if (ml == 6 && dev_streq_cstr(m, 6, "lfence") && check_end()) { out[0]=0x0F; out[1]=0xAE; out[2]=0xE8; olen=3; return true; }
                if (ml == 6 && dev_streq_cstr(m, 6, "mfence") && check_end()) { out[0]=0x0F; out[1]=0xAE; out[2]=0xF0; olen=3; return true; }
                if (ml == 6 && dev_streq_cstr(m, 6, "sfence") && check_end()) { out[0]=0x0F; out[1]=0xAE; out[2]=0xF8; olen=3; return true; }
                if (ml == 3 && dev_streq_cstr(m, 3, "rep")) {
                    skip_ws_cmt();
                    if (p + 3 <= len && dev_streq_cstr(s + p, 3, "nop")) {
                        p += 3;
                        if (check_end()) { out[0]=0xF3; out[1]=0x90; olen=2; return true; }
                    }
                    return false;
                }
                // `pushf; pop %r64` / `pushfq; pop %r64`
                if ((ml == 5 && dev_streq_cstr(m, 5, "pushf")) || (ml == 6 && dev_streq_cstr(m, 6, "pushfq"))) {
                    skip_ws_cmt();
                    if (p + 3 < len && dev_streq_cstr(s + p, 3, "pop") && (s[p + 3] == ' ' || s[p + 3] == '\t' || s[p + 3] == 'q')) {
                        p += (s[p + 3] == 'q') ? 4 : 3;
                        uint8_t r = 0, sz = 0;
                        if (parse_reg(r, sz) && sz == 8 && check_end()) {
                            out[olen++] = 0x9C;
                            if (r >= 8) out[olen++] = 0x41;
                            out[olen++] = (uint8_t)(0x58 + (r & 7));
                            return true;
                        }
                    }
                    return false;
                }
                // `push %r64; popf` / `pushq %r64; popfq`
                if ((ml == 4 && dev_streq_cstr(m, 4, "push")) || (ml == 5 && dev_streq_cstr(m, 5, "pushq"))) {
                    uint8_t r = 0, sz = 0;
                    if (parse_reg(r, sz) && sz == 8) {
                        skip_ws_cmt();
                        if (p + 4 <= len && dev_streq_cstr(s + p, 4, "popf")) {
                            p += 4;
                            if (p < len && s[p] == 'q') p++;
                            if (check_end()) {
                                if (r >= 8) out[olen++] = 0x41;
                                out[olen++] = (uint8_t)(0x50 + (r & 7));
                                out[olen++] = 0x9D;
                                return true;
                            }
                        }
                    }
                    return false;
                }
                // Port I/O: inb/inw/inl %dx, %al/%ax/%eax and outb/outw/outl %al/%ax/%eax, %dx
                if (ml == 3 && m[0] == 'i' && m[1] == 'n' && (m[2]=='b'||m[2]=='w'||m[2]=='l')) {
                    uint8_t r1=0, sz1=0, r2=0, sz2=0;
                    if (parse_reg(r1, sz1) && r1==2 && sz1==2 && eat_comma() && parse_reg(r2, sz2) && r2==0 && check_end()) {
                        if (m[2]=='b' && sz2==1) { out[0]=0xEC; olen=1; return true; }
                        if (m[2]=='w' && sz2==2) { out[0]=0x66; out[1]=0xED; olen=2; return true; }
                        if (m[2]=='l' && sz2==4) { out[0]=0xED; olen=1; return true; }
                    }
                    return false;
                }
                if (ml == 4 && m[0] == 'o' && m[1] == 'u' && m[2] == 't' && (m[3]=='b'||m[3]=='w'||m[3]=='l')) {
                    uint8_t r1=0, sz1=0, r2=0, sz2=0;
                    if (parse_reg(r1, sz1) && r1==0 && eat_comma() && parse_reg(r2, sz2) && r2==2 && sz2==2 && check_end()) {
                        if (m[3]=='b' && sz1==1) { out[0]=0xEE; olen=1; return true; }
                        if (m[3]=='w' && sz1==2) { out[0]=0x66; out[1]=0xEF; olen=2; return true; }
                        if (m[3]=='l' && sz1==4) { out[0]=0xEF; olen=1; return true; }
                    }
                    return false;
                }
                // bsf/bsr/popcnt %r, %r
                if ((ml == 3 || ml == 4) && (dev_streq_cstr(m, 3, "bsf") || dev_streq_cstr(m, 3, "bsr"))) {
                    uint8_t rs=0, szs=0, rd=0, szd=0;
                    if (parse_reg(rs, szs) && eat_comma() && parse_reg(rd, szd) && szs==szd && (szs==4||szs==8) && check_end()) {
                        emit_rex(szs==8, rd, rs);
                        out[olen++] = 0x0F;
                        out[olen++] = (m[2] == 'f') ? 0xBC : 0xBD;
                        out[olen++] = (uint8_t)(0xC0 | ((rd & 7) << 3) | (rs & 7));
                        return true;
                    }
                    return false;
                }
                if ((ml == 7) && (dev_streq_cstr(m, 7, "popcntl") || dev_streq_cstr(m, 7, "popcntq"))) {
                    uint8_t rs=0, szs=0, rd=0, szd=0;
                    uint8_t want = (m[6] == 'q') ? 8 : 4;
                    if (parse_reg(rs, szs) && eat_comma() && parse_reg(rd, szd) && szs==want && szd==want && check_end()) {
                        out[olen++] = 0xF3;
                        emit_rex(want==8, rd, rs);
                        out[olen++] = 0x0F; out[olen++] = 0xB8;
                        out[olen++] = (uint8_t)(0xC0 | ((rd & 7) << 3) | (rs & 7));
                        return true;
                    }
                    return false;
                }
            }

            // [lock] btq/btsq/btrq/btcq %r64, (%r64)
            if ((ml == 3 && dev_streq_cstr(m, 3, "btq")) ||
                (ml == 4 && (dev_streq_cstr(m, 4, "btsq") || dev_streq_cstr(m, 4, "btrq") || dev_streq_cstr(m, 4, "btcq")))) {
                uint8_t rs=0, sz=0, base=0;
                if (parse_reg(rs, sz) && sz == 8 && eat_comma() && parse_mem_ind(base) && check_end()) {
                    if (has_lock) out[olen++] = 0xF0;
                    emit_rex(true, rs, base);
                    out[olen++] = 0x0F;
                    out[olen++] = (ml == 3) ? 0xA3 : ((m[2]=='s') ? 0xAB : ((m[2]=='r') ? 0xB3 : 0xBB));
                    emit_modrm_ind(rs, base);
                    return true;
                }
                return false;
            }
            // [lock] xadd{l,q} / cmpxchg{l,q} / xchg{l,q} %r, (%r)
            if ((ml == 5 && (dev_streq_cstr(m, 5, "xaddl") || dev_streq_cstr(m, 5, "xaddq") ||
                             dev_streq_cstr(m, 5, "xchgl") || dev_streq_cstr(m, 5, "xchgq"))) ||
                (ml == 8 && (dev_streq_cstr(m, 8, "cmpxchgl") || dev_streq_cstr(m, 8, "cmpxchgq")))) {
                uint8_t want = (m[ml - 1] == 'q') ? 8 : 4;
                uint8_t rs=0, sz=0, base=0;
                if (parse_reg(rs, sz) && sz == want && eat_comma() && parse_mem_ind(base) && check_end()) {
                    if (has_lock) out[olen++] = 0xF0;
                    emit_rex(want == 8, rs, base);
                    if (ml == 8) { out[olen++] = 0x0F; out[olen++] = 0xB1; }
                    else if (m[1] == 'a') { out[olen++] = 0x0F; out[olen++] = 0xC1; }
                    else { out[olen++] = 0x87; }
                    emit_modrm_ind(rs, base);
                    return true;
                }
                return false;
            }
            // [lock] inc{l,q} / dec{l,q} (%r)
            if (ml == 4 && (dev_streq_cstr(m, 4, "incl") || dev_streq_cstr(m, 4, "incq") ||
                            dev_streq_cstr(m, 4, "decl") || dev_streq_cstr(m, 4, "decq"))) {
                uint8_t base=0;
                if (parse_mem_ind(base) && check_end()) {
                    if (has_lock) out[olen++] = 0xF0;
                    emit_rex(m[3] == 'q', 0, base);
                    out[olen++] = 0xFF;
                    emit_modrm_ind((m[0] == 'i') ? 0 : 1, base);
                    return true;
                }
                return false;
            }
            // [lock] add/sub/and/or/xor{l,q} %r, (%r)
            if ((ml == 4 && (dev_streq_cstr(m, 4, "addl") || dev_streq_cstr(m, 4, "addq") ||
                             dev_streq_cstr(m, 4, "subl") || dev_streq_cstr(m, 4, "subq") ||
                             dev_streq_cstr(m, 4, "andl") || dev_streq_cstr(m, 4, "andq") ||
                             dev_streq_cstr(m, 4, "xorl") || dev_streq_cstr(m, 4, "xorq"))) ||
                (ml == 3 && (dev_streq_cstr(m, 3, "orl") || dev_streq_cstr(m, 3, "orq")))) {
                uint8_t want = (m[ml - 1] == 'q') ? 8 : 4;
                uint8_t rs=0, sz=0, base=0;
                if (parse_reg(rs, sz) && sz == want && eat_comma() && parse_mem_ind(base) && check_end()) {
                    if (has_lock) out[olen++] = 0xF0;
                    emit_rex(want == 8, rs, base);
                    uint8_t opc = (m[0]=='a' && m[1]=='d') ? 0x01 :
                                  (m[0]=='s') ? 0x29 :
                                  (m[0]=='a') ? 0x21 :
                                  (m[0]=='o') ? 0x09 : 0x31;
                    out[olen++] = opc;
                    emit_modrm_ind(rs, base);
                    return true;
                }
                return false;
            }
            return false;
        };

        uint8_t raw_b[16]; uint8_t raw_len = 0;
        if (!is_goto && try_encode_simple_asm(inst, ipos, raw_b, raw_len)) {
            if (raw_len > 0) a.raw_bytes(raw_b, raw_len);
        } else {
            uint32_t aoff = tu_alloc_asm_text(*env, ipos + 1);
            if (aoff != UINT32_MAX) {
                for (uint32_t k = 0; k < ipos; k++) env->asm_text[aoff + k] = inst[k];
                env->asm_text[aoff + ipos] = '\0';
                a.inline_asm(aoff, ipos);
            }
        }

        // 8. Capture `=@cc*` flag outputs IMMEDIATELY (before any instruction can modify EFLAGS!)
        for (int i = 0; i < n_ops; i++) {
            const AsmOp& op = ops[i];
            if (op.is_output && op.kind == 5) {
                a.setcc(op.cc_code, R11);
                a.mov_mr64(RBP, op.val_slot, R11);
            }
        }

        // 9. Spill all register outputs to their val_slots
        for (int i = 0; i < n_ops; i++) {
            const AsmOp& op = ops[i];
            if (op.is_output && op.kind == 0 && !op.is_reg_var) {
                a.mov_mr64(RBP, op.val_slot, op.reg);
            }
        }

        // 10. Restore callee-saved registers!
        for (int r = 0; r < 5; r++) {
            if (touch_mask & (1u << CALLEE_R[r])) {
                a.mov_rm64(CALLEE_R[r], RBP, csave_slot[r]);
            }
        }

        // 11. Write all register / cc_flag outputs back to their C lvalues!
        for (int i = 0; i < n_ops; i++) {
            const AsmOp& op = ops[i];
            if (op.is_reg_var) continue;
            if (op.is_output && (op.kind == 0 || op.kind == 5) && op.addr_slot != 0) {
                a.mov_rm64(RAX, RBP, op.val_slot);
                a.mov_rm64(RCX, RBP, op.addr_slot);
                emit_store(op.expr_tid, RCX, 0, op.addr_space);
            }
        }

        cur = saved_cur;
        cur.pos = after_semi;
    }

    // O(1) inline fast-reject for obviously-runtime `if (cond)` expressions (avoids ABI call to is_range_const_bool!)
    __device__ __forceinline__ bool if_cond_maybe_const(uint32_t cs, uint32_t ce) const {
        peel_outer_parens(cs, ce);
        uint32_t n = ce - cs;
        if (n == 0) return false;
        if (n == 1) {
            uint8_t k0 = __ldg(cur.kinds + cs);
            if (k0 == TK_INT || k0 == TK_CHAR) return true;
            if (k0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + cs), cur.src + __ldg(cur.offs + cs), __ldg(cur.lens + cs));
                if (li >= 0) return (sc->locals[li].kind == 3) || (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1);
                return true;
            }
            return false;
        }
        if (n == 2) {
            uint8_t k0 = __ldg(cur.kinds + cs);
            if (k0 == TK_STAR) return false;
            if (k0 == TK_BANG) {
                uint8_t k1 = __ldg(cur.kinds + cs + 1u);
                if (k1 == TK_IDENT) {
                    int32_t li = find_local(__ldg(cur.vals + cs + 1u), cur.src + __ldg(cur.offs + cs + 1u), __ldg(cur.lens + cs + 1u));
                    if (li >= 0) return (sc->locals[li].kind == 3) || (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1);
                }
                return true;
            }
        }
        if (n == 3 && __ldg(cur.kinds + cs) == TK_IDENT) {
            uint8_t k1 = __ldg(cur.kinds + cs + 1u);
            if (k1 == TK_ARROW || k1 == TK_DOT) return false;
            if (k1 >= TK_LT && k1 <= TK_NE) {
                int32_t li = find_local(__ldg(cur.vals + cs), cur.src + __ldg(cur.offs + cs), __ldg(cur.lens + cs));
                if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind == 0) return false;
            }
        }
        // Fast-reject `!p->field`, `p->field == x`, `a[i] == x` (100% runtime in both C99 and kernel!)
        if (n == 4 && __ldg(cur.kinds + cs) == TK_BANG && __ldg(cur.kinds + cs + 1u) == TK_IDENT) {
            uint8_t k2 = __ldg(cur.kinds + cs + 2u);
            if (k2 == TK_ARROW || k2 == TK_DOT) return false;
        }
        if (n == 5 && __ldg(cur.kinds + cs) == TK_IDENT) {
            uint8_t k1 = __ldg(cur.kinds + cs + 1u);
            uint8_t k3 = __ldg(cur.kinds + cs + 3u);
            if ((k1 == TK_ARROW || k1 == TK_DOT) && k3 >= TK_LT && k3 <= TK_NE) return false;
        }
        // In pure-C99 non-kernel builds, skip full recursive is_range_const_bool on multi-clause runtime expressions
        // unless they contain a standalone boolean literal (`0`/`1`), `sizeof`/`__builtin_constant_p`, `int cmp int`,
        // or a known-const local (checked in O(1) via 64-bit const_local_bloom)!
        if (!is_kernel_model() && (!has_any_const_local || num_const_locals <= 64u) && n >= 4u) {
            uint64_t bloom = has_any_const_local ? const_local_bloom : 0ULL;
            for (uint32_t p = cs; p < ce; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_IDENT && bloom != 0ULL) {
                    if (bloom & (1ULL << (__ldg(cur.vals + p) & 63u))) return true;
                }
                if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_CONSTANT_P ||
                    k == TK_BUILTIN_CHOOSE_EXPR || k == TK_GENERIC || k == TK_BUILTIN_OFFSETOF) {
                    return true;
                }
                if (k == TK_INT || k == TK_CHAR) {
                    uint8_t pk = (p > cs) ? __ldg(cur.kinds + p - 1u) : TK_LPAREN;
                    uint8_t nk = (p + 1u < ce) ? __ldg(cur.kinds + p + 1u) : TK_RPAREN;
                    if ((pk == TK_LPAREN || pk == TK_BANG || pk == TK_LAND || pk == TK_LOR) &&
                        (nk == TK_RPAREN || nk == TK_LAND || nk == TK_LOR)) {
                        return true;
                    }
                    if (p + 2u < ce && nk >= TK_LT && nk <= TK_NE) {
                        uint8_t k2 = __ldg(cur.kinds + p + 2u);
                        if (k2 == TK_INT || k2 == TK_CHAR) return true;
                    }
                }
            }
            return false;
        }
        return true;
    }

    // Outlined `switch (expr) stmt` handler (keeps gen_stmt compact in L1I!)
    __device__ __noinline__ void gen_stmt_switch(int depth) {
        cur.pos++;
        if (cur.kind() == TK_LPAREN) {
            uint32_t cond_s = cur.pos + 1;
            uint32_t save_lp = cur.pos;
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            uint32_t cond_e = (cur.pos > cond_s) ? (cur.pos - 1) : cond_s;
            int64_t sw_val = 0;
            if (cur.kind() == TK_LBRACE && if_cond_maybe_const(cond_s, cond_e) && is_range_pure_const(cond_s, cond_e, sw_val)) {
                uint32_t body_lbrace = cur.pos;
                uint32_t body_rbrace = (cur.ts->d_match[body_lbrace] != UINT32_MAX && cur.ts->d_match[body_lbrace] < cur.end)
                                       ? cur.ts->d_match[body_lbrace] : cur.end;
                uint32_t match_pos = UINT32_MAX, def_pos = UINT32_MAX;
                uint32_t p = body_lbrace + 1;
                int bdep = 0;
                while (p < body_rbrace) {
                    uint8_t tk = cur.kinds[p];
                    if (tk == TK_LBRACE) { bdep++; p++; continue; }
                    if (tk == TK_RBRACE) { if (bdep > 0) bdep--; p++; continue; }
                    if (bdep == 0 && tk == TK_CASE) {
                        TokCursor cc{cur.ts, p + 1, body_rbrace, cur.dscr};
                        int64_t cv = parse_const_expr(cc, *env, 0);
                        int64_t cv_hi = cv;
                        if (cc.match(TK_ELLIPSIS)) cv_hi = parse_const_expr(cc, *env, 0);
                        cc.match(TK_COLON);
                        if (sw_val >= cv && sw_val <= cv_hi && match_pos == UINT32_MAX) match_pos = cc.pos;
                        p = cc.pos;
                        continue;
                    }
                    if (bdep == 0 && tk == TK_DEFAULT) {
                        p++;
                        if (p < body_rbrace && cur.kinds[p] == TK_COLON) p++;
                        if (def_pos == UINT32_MAX) def_pos = p;
                        continue;
                    }
                    p++;
                }
                uint32_t pick = (match_pos != UINT32_MAX) ? match_pos : def_pos;
                uint32_t b_start = num_breaks;
                if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, num_conts, true, num_locals};
                if (pick != UINT32_MAX) {
                    TokCursor saved = cur;
                    cur.pos = pick;
                    cur.end = body_rbrace;
                    push_scope();
                    bool broke = false;
                    while (cur.pos < cur.end && !broke) {
                        uint8_t nk = cur.kind();
                        if (nk == TK_CASE || nk == TK_DEFAULT) {
                            if (num_breaks > b_start) { broke = true; break; }
                            if (nk == TK_CASE) {
                                cur.pos++; parse_const_expr(cur, *env, 0);
                                if (cur.match(TK_ELLIPSIS)) parse_const_expr(cur, *env, 0);
                                cur.match(TK_COLON);
                            } else { cur.pos++; cur.match(TK_COLON); }
                            continue;
                        }
                        if (nk == TK_BREAK) { cur.pos++; cur.match(TK_SEMI); broke = true; break; }
                        uint32_t bf = cur.pos;
                        uint32_t r_before = num_rets;
                        if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                        else gen_stmt(depth + 1);
                        if (num_breaks > b_start || num_rets > r_before) {
                            uint8_t after_k = cur.kind();
                            if (after_k == TK_CASE || after_k == TK_DEFAULT || after_k == TK_RBRACE) { broke = true; break; }
                        }
                        if (cur.pos == bf) cur.pos++;
                    }
                    pop_scope();
                    cur = saved;
                }
                if (loop_depth > 0) loop_depth--;
                uint32_t exit_pos = a.pos;
                for (uint32_t bi = b_start; bi < num_breaks; bi++) a.patch_branch(sc->break_patches[bi], exit_pos);
                num_breaks = b_start;
                cur.pos = (body_rbrace < cur.end) ? (body_rbrace + 1) : cur.end;
                stmt_terminated = false;
                return;
            }
            cur.pos = save_lp;
        }
        cur.match(TK_LPAREN);
        ExprVal ev = gen_expr(depth + 1);
        cur.match(TK_RPAREN);
        uint32_t etid = ty_int_promote(*env, ty_decay(*env, ev.type_id));
        emit_cast(ev.type_id, etid);
        int32_t slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, slot, RAX);

        uint32_t j_disp = a.jmp_rel32();
        uint32_t b_start = num_breaks;
        uint32_t c_start = num_cases;

        if (switch_depth < FC_MAX_SWITCHES) {
            sc->switches[switch_depth++] = {j_disp, c_start, 0, -1, b_start, etid, slot};
        }
        if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, num_conts, true, num_locals};

        invalidate_mutated_locals(cur.pos, cur.end);
#ifdef GPUCC_ARCH_D_ONLY
        if (par_desc && par_desc->mode == PAR_SWITCH && !par_desc->skel_ok &&
            !inline_depth && cur.pos == par_desc->split_lbrace &&
            !has_any_cleanup && num_locals < FC_MAX_LOCALS && switch_depth > 0 && loop_depth > 0) {
            push_scope();
            if (par_desc->seq_start_tok > par_desc->split_lbrace + 1u) {
                TokCursor saved_sw = cur;
                cur.pos = par_desc->split_lbrace + 1u;
                cur.end = par_desc->seq_start_tok;
                while (cur.pos < cur.end && cur.kind() != TK_EOF) {
                    uint32_t bf = cur.pos;
                    if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                    else gen_stmt(depth + 1);
                    if (cur.pos == bf) cur.pos++;
                }
                cur = saved_sw;
                invalidate_mutated_locals(par_desc->seq_start_tok, par_desc->split_rbrace);
            }
            branch_depth++;
            snapshot_par_state(*par_desc);
            branch_depth--;
            par_desc->hole_ir_pos = a.pos;
            par_desc->sw_j_disp = j_disp;
            par_desc->sw_expr_slot = slot;
            par_desc->sw_expr_tid = etid;
            bool has_ol = false;
            for (int32_t li = (int32_t)loop_depth - 2; li >= 0; li--) {
                if (!sc->loops[li].is_switch) { has_ol = true; break; }
            }
            par_desc->has_outer_loop = has_ol ? 1u : 0u;
            uint32_t d_brk = a.jmp_rel32();
            if (num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = d_brk;
            uint32_t d_cnt = a.jmp_rel32();
            if (has_ol && num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = d_cnt;
            uint32_t d_ret = a.jmp_rel32();
            if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = d_ret;
            par_desc->suffix_skel_pos = a.pos;
            par_desc->skel_ok = (!has_any_cleanup && num_locals < FC_MAX_LOCALS) ? 1u : 0u;
            pop_scope(false);
            cur.pos = (par_desc->split_rbrace < cur.end) ? (par_desc->split_rbrace + 1u) : cur.end;
            if (loop_depth > 0) loop_depth--;
            if (switch_depth > 0) {
                SwitchFrame sf = sc->switches[--switch_depth];
                num_cases = sf.case_start;
            }
            uint32_t exit_pos = a.pos;
            par_desc->skel_brk_pos = exit_pos;
            for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
            num_breaks = b_start;
            stmt_terminated = false;
            return;
        }
#endif
        branch_depth++;
        gen_stmt(depth + 1);
        branch_depth--;

        if (loop_depth > 0) loop_depth--;
        uint32_t j_after_body = a.jmp_rel32();

        a.patch_branch(j_disp, a.pos);
        if (switch_depth > 0) {
            SwitchFrame sf = sc->switches[--switch_depth];
            a.mov_rm64(RAX, RBP, sf.expr_slot);
            for (uint32_t i = sf.case_start; i < sf.case_start + sf.case_count; i++) {
                const SwitchCaseRec& cr = sc->cases[i];
                if (cr.val >= -2147483648LL && cr.val <= 2147483647LL) {
                    a.cmp_ri64(RAX, (int32_t)cr.val);
                } else {
                    a.mov_ri64(RCX, (uint64_t)cr.val);
                    a.cmp_rr64(RAX, RCX);
                }
                uint32_t jm = a.jcc_rel32(CC_E);
                a.patch_branch(jm, cr.target_pos);
            }
            if (sf.default_pos >= 0) {
                uint32_t jd = a.jmp_rel32();
                a.patch_branch(jd, (uint32_t)sf.default_pos);
            }
            num_cases = sf.case_start;
        }

        uint32_t exit_pos = a.pos;
        a.patch_branch(j_after_body, exit_pos);
        for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
        num_breaks = b_start;
        stmt_terminated = false;
    }

    // ---- Statement Codegen ----
    __device__ __noinline__ void gen_stmt(int depth) {
        stmt_terminated = false;
        if (depth > 128 || cur.pos >= cur.end) return;
        uint8_t k = cur.kind();

        if (k == TK_SEMI) { cur.pos++; return; }
        if (k == TK_STATIC_ASSERT) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN); cur.match(TK_SEMI); return;
        }
        if (k == TK_ASM) {
            if constexpr (ENABLE_INLINE_ASM) {
                uint64_t pt_asm0 = prof ? clock64() : 0ULL;
                gen_inline_asm(depth + 1);
                if (prof) { prof->clk_asm += (clock64() - pt_asm0); prof->cnt_asm++; }
            } else {
                cur.pos++;
                while (cur.pos < cur.end && (cur.kind() == TK_VOLATILE || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO)) cur.pos++;
                if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                cur.match(TK_SEMI);
            }
            return;
        }

        // Compound block { ... } with unreachable-after-return dead-code elimination!
        if (k == TK_LBRACE) {
#ifdef GPUCC_ARCH_D_ONLY
            uint32_t lbrace_pos = cur.pos;
#endif
            cur.pos++;
            push_scope();
            bool block_dead = false;
            while (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
#ifdef GPUCC_ARCH_D_ONLY
                if (par_desc && par_desc->mode == PAR_SEQ && !par_desc->skel_ok &&
                    !inline_depth && lbrace_pos == par_desc->split_lbrace && cur.pos == par_desc->seq_start_tok) {
                    bool skip_kern_bool = false;
                    if (is_kernel_model() && has_any_const_local &&
                        (par_desc->seq_end_tok - par_desc->seq_start_tok) < 3000u) {
                        uint32_t nchk = (num_const_locals <= 64u) ? num_const_locals : num_locals;
                        for (uint32_t ci = 0; ci < nchk; ci++) {
                            uint32_t li = (num_const_locals <= 64u) ? sc->const_local_list[ci] : ci;
                            if (li < num_locals && sc->locals[li].known_kind == 1 &&
                                env->types[sc->locals[li].type_id].kind == TY_BOOL) {
                                skip_kern_bool = true;
                                break;
                            }
                        }
                    }
                    if (!skip_kern_bool && !block_dead && !has_any_cleanup && num_locals < FC_MAX_LOCALS && switch_depth == 0) {
                        invalidate_mutated_locals(par_desc->seq_start_tok, par_desc->seq_end_tok);
                        snapshot_par_state(*par_desc);
                        par_desc->hole_ir_pos = a.pos;
                        par_desc->sw_j_disp = UINT32_MAX;
                        bool has_ol = (loop_depth > 0);
                        par_desc->has_outer_loop = has_ol ? 1u : 0u;
                        uint32_t d_brk = a.jmp_rel32();
                        if (has_ol && num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = d_brk;
                        uint32_t d_cnt = a.jmp_rel32();
                        if (has_ol && num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = d_cnt;
                        uint32_t d_ret = a.jmp_rel32();
                        if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = d_ret;
                        par_desc->suffix_skel_pos = a.pos;
                        par_desc->skel_brk_pos = a.pos;
                        par_desc->skel_ok = 1;
                        cur.pos = par_desc->seq_end_tok;
                        stmt_terminated = false;
                        block_dead = false;
                        continue;
                    }
                }
#endif
                uint32_t before = cur.pos;
                if (block_dead) {
                    uint8_t dk = cur.kind();
                    if ((dk == TK_IDENT && cur.kind(1) == TK_COLON) || dk == TK_CASE || dk == TK_DEFAULT) {
                        block_dead = false;
                    } else {
                        // Check if this skipped statement (including do/while/for/if/switch/block!) contains ANY internal C label!
                        // Critical for `goto inside; do { ... inside: ... } while (...);` (Linux fs/namei.c `hashlen_string`)!
                        uint32_t save_p = cur.pos;
                        skip_dead_stmt(0);
                        uint32_t probe_end = cur.pos;
                        cur.pos = save_p;
                        bool has_inner_lbl = range_has_label(save_p, probe_end);
                        if (!has_inner_lbl && switch_depth > 0) {
                            for (uint32_t p = save_p; p < probe_end; p++) {
                                if (cur.kinds[p] == TK_CASE || cur.kinds[p] == TK_DEFAULT) { has_inner_lbl = true; break; }
                            }
                        }
                        if (!has_inner_lbl) {
                            cur.pos = probe_end;
                            if (cur.pos == before) cur.pos++;
                            continue;
                        }
                        block_dead = false;
                    }
                }
                if (is_local_or_global_type_start()) {
                    gen_local_decl(depth + 1);
                    stmt_terminated = false;
                } else {
                    gen_stmt(depth + 1);
                    if (stmt_terminated) block_dead = true;
                }
                if (cur.pos == before) cur.pos++; // progress guarantee
            }
            pop_scope(!block_dead);
            cur.match(TK_RBRACE);
            stmt_terminated = block_dead;
            return;
        }

        // Labels (`ident:`), `case expr [ ... expr2 ]:`, and `default:`
        // Handled iteratively so 200 stacked `case` labels in FFmpeg/Linux use ZERO recursion stack!
        if ((k == TK_IDENT && cur.kind(1) == TK_COLON) || k == TK_CASE || k == TK_DEFAULT) {
            invalidate_mutated_locals(cur.pos, cur.end);
            while (cur.pos < cur.end) {
                uint8_t lk = cur.kind();
                if (lk == TK_IDENT && cur.kind(1) == TK_COLON) {
                    uint64_t lh = cur.tok_val();
                    uint32_t lo_raw = cur.tok_off(), ll = cur.tok_len();
                    uint32_t lo = tag_cur_off(lo_raw);
                    bool dup_lbl = false;
                    for (uint32_t li = 0; li < num_labels; li++) {
                        if (sc->labels[li].inline_id == cur_inline_id && sc->labels[li].hash == lh && sc->labels[li].len == ll &&
                            dev_streq(tu_str_ptr(*env, cur.src, sc->labels[li].off), sc->labels[li].len, cur.src + lo_raw, ll)) {
                            dup_lbl = true; break;
                        }
                    }
                    if (num_labels < FC_MAX_LABELS) {
                        sc->labels[num_labels++] = {lh, lo, ll, a.pos, cur_inline_id};
                    }
                    if (!dup_lbl) a.clabel(lo, ll, cur_inline_id);
                    // A label may be a backward goto target: invalidate ONLY locals mutated after this label!
                    invalidate_mutated_locals(cur.pos, cur.end);
                    cur.pos += 2;
                    continue;
                }
                if (lk == TK_CASE) {
                    cur.pos++;
                    int64_t val = parse_const_expr(cur, *env, 0);
                    int64_t val_hi = val;
                    if (cur.match(TK_ELLIPSIS)) {
                        // GNU C case range: `case lo ... hi:` (used in Linux kernel & FFmpeg!)
                        val_hi = parse_const_expr(cur, *env, 0);
                        if (val_hi - val > 256) val_hi = val + 256;
                    }
                    cur.match(TK_COLON);
                    if (switch_depth > 0) {
                        for (int64_t cv = val; cv <= val_hi && num_cases < FC_MAX_CASES; cv++) {
                            sc->cases[num_cases++] = {cv, a.pos, 0};
                            sc->switches[switch_depth - 1].case_count++;
                        }
                    }
                    continue;
                }
                if (lk == TK_DEFAULT) {
                    cur.pos++;
                    cur.match(TK_COLON);
                    if (switch_depth > 0) {
                        sc->switches[switch_depth - 1].default_pos = (int32_t)a.pos;
                    }
                    continue;
                }
                break;
            }
            if (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
                if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                else gen_stmt(depth + 1);
            }
            return;
        }

        // `if (cond) stmt [else if (cond) stmt]* [else stmt]`
        // Includes compile-time constant dead-branch elimination (prevents undefined __compiletime_assert_* refs!)
        if (k == TK_IF) {
#ifdef GPUCC_ARCH_D_ONLY
            if (par_desc && par_desc->mode == PAR_IFCHAIN && !par_desc->skel_ok &&
                !inline_depth && cur.pos == par_desc->seq_start_tok) {
                if (!has_any_cleanup && num_locals < FC_MAX_LOCALS && switch_depth == 0) {
                    invalidate_mutated_locals(par_desc->seq_start_tok, par_desc->seq_end_tok);
                    snapshot_par_state(*par_desc);
                    par_desc->hole_ir_pos = a.pos;
                    par_desc->sw_j_disp = UINT32_MAX;
                    bool has_ol = (loop_depth > 0);
                    par_desc->has_outer_loop = has_ol ? 1u : 0u;
                    uint32_t d_brk = a.jmp_rel32();
                    if (has_ol && num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = d_brk;
                    uint32_t d_cnt = a.jmp_rel32();
                    if (has_ol && num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = d_cnt;
                    uint32_t d_ret = a.jmp_rel32();
                    if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = d_ret;
                    par_desc->suffix_skel_pos = a.pos;
                    par_desc->skel_brk_pos = a.pos;
                    par_desc->skel_ok = 1;
                    cur.pos = par_desc->seq_end_tok;
                    stmt_terminated = false;
                    return;
                }
            }
            bool is_par_if = par_in_chunk && par_ifchain_top;
            if (is_par_if) par_ifchain_top = false;
#endif
            uint32_t jmp_base = sc->if_jmp_sp;
            int n_end_jmps = 0;
            while (cur.pos < cur.end) {
                cur.pos++; // consume 'if'
                if (cur.kind() == TK_LPAREN) {
                    uint32_t cond_s = cur.pos + 1;
                    uint32_t save_lp = cur.pos;
                    uint32_t m_rp = cur.ts->d_match ? __ldg(cur.ts->d_match + save_lp) : UINT32_MAX;
                    if (m_rp != UINT32_MAX && m_rp < cur.end) cur.pos = m_rp + 1u;
                    else cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    uint32_t cond_e = (cur.pos > cond_s) ? (cur.pos - 1) : cond_s;
                    int64_t cval = 0;
                    bool cond_has_se = false;
                    if (if_cond_maybe_const(cond_s, cond_e) && is_range_const_bool(cond_s, cond_e, cval, 0, &cond_has_se)) {
                        // Do NOT dead-branch-skip if the skipped branch contains a C label (`goto _label;` in Linux `scoped_guard`)!
                        bool dead_has_label = false;
                        {
                            uint32_t save_after = cur.pos;
                            if (cval == 0) {
                                uint32_t ds = cur.pos;
                                skip_dead_stmt(0);
                                dead_has_label = range_has_label(ds, cur.pos);
                            } else {
                                skip_dead_stmt(0);
                                if (cur.match(TK_ELSE)) {
                                    uint32_t ds = cur.pos;
                                    skip_dead_stmt(0);
                                    dead_has_label = range_has_label(ds, cur.pos);
                                }
                            }
                            cur.pos = save_after;
                        }
                        if (!dead_has_label) {
                            if (cond_has_se) {
                                uint32_t after_cond = cur.pos;
                                cur.pos = save_lp;
                                cur.match(TK_LPAREN);
                                gen_expr(depth + 1);
                                cur.match(TK_RPAREN);
                                cur.pos = after_cond;
                            }
                            if (cval != 0) {
                                gen_stmt(depth + 1);
                                if (cur.match(TK_ELSE)) skip_dead_stmt(0);
#ifdef GPUCC_ARCH_D_ONLY
                                if (is_par_if && par_ifchain_has_more) {
                                    uint32_t j_end = a.jmp_rel32();
                                    if (par_chunk_res->num_exits < 128u) par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                                    else par_chunk_abort = true;
                                }
#endif
                            } else {
                                skip_dead_stmt(0);
                                if (cur.match(TK_ELSE)) {
                                    if (cur.kind() == TK_IF) continue;
                                    gen_stmt(depth + 1);
                                } else {
                                    stmt_terminated = false;
                                }
                            }
                            break;
                        }
                    }
                    cur.pos = save_lp;
                }
                cur.match(TK_LPAREN);
                uint32_t j_else = 0u;
                bool fast_if = false;
                {
                    uint8_t ik0 = cur.kind();
                    // Fast-path: `if (local)` / `if (!local)` / `if (local == 0)` / `if (local != 0)` for scalar int/ptr stack locals!
                    uint32_t loc_p = UINT32_MAX, end_p = UINT32_MAX;
                    bool neg_cond = false;
                    if (ik0 == TK_IDENT) {
                        uint8_t ik1 = cur.kind(1);
                        if (ik1 == TK_RPAREN) {
                            loc_p = cur.pos; end_p = cur.pos + 2u; neg_cond = false;
                        } else if ((ik1 == TK_EQ || ik1 == TK_NE) && cur.kind(2) == TK_INT &&
                                   cur.tok_val(2) == 0ULL && cur.kind(3) == TK_RPAREN) {
                            loc_p = cur.pos; end_p = cur.pos + 4u; neg_cond = (ik1 == TK_EQ);
                        }
                    } else if (ik0 == TK_BANG && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_RPAREN) {
                        loc_p = cur.pos + 1u; end_p = cur.pos + 3u; neg_cond = true;
                    }
                    if (loc_p != UINT32_MAX) {
                        int32_t li = find_local(__ldg(cur.vals + loc_p), nullptr, __ldg(cur.lens + loc_p));
                        if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind != 3 && sc->locals[li].known_kind != 4) {
                            uint32_t ltid = sc->locals[li].type_id;
                            uint8_t ltk = env->types[ltid].kind;
                            if ((ltk >= TY_BOOL && ltk <= TY_U64) || ltk == TY_PTR || ltk == TY_ENUM) {
                                emit_load(ltid, RBP, sc->locals[li].rbp_off);
                                a.test_rr64(RAX, RAX);
                                j_else = a.jcc_rel32(neg_cond ? CC_NE : CC_E);
                                cur.pos = end_p;
                                fast_if = true;
                            }
                        }
                    }
                }
                if (!fast_if) {
                    ExprVal cv = gen_expr(depth + 1);
                    cur.match(TK_RPAREN);
                    j_else = emit_branch_cond(ty_decay(*env, cv.type_id), true);
                }
                branch_depth++;
                gen_stmt(depth + 1);
                if (cur.match(TK_ELSE)) {
                    uint32_t j_end = a.jmp_rel32();
#ifdef GPUCC_ARCH_D_ONLY
                    if (is_par_if && par_ifchain_has_more) {
                        if (par_chunk_res->num_exits < 128u) par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                        else par_chunk_abort = true;
                    } else
#endif
                    if (sc->if_jmp_sp < 512) {
                        sc->if_end_jmps[sc->if_jmp_sp++] = j_end;
                        n_end_jmps++;
                    }
                    a.patch_branch(j_else, a.pos);
                    if (cur.kind() == TK_IF && (sc->if_jmp_sp < 511
#ifdef GPUCC_ARCH_D_ONLY
                        || (is_par_if && par_ifchain_has_more)
#endif
                    )) {
                        branch_depth--;
                        continue; // iterate instead of recursing!
                    }
                    gen_stmt(depth + 1);
                    branch_depth--;
                    stmt_terminated = false;
                    break;
                } else {
#ifdef GPUCC_ARCH_D_ONLY
                    if (is_par_if && par_ifchain_has_more) {
                        uint32_t j_end = a.jmp_rel32();
                        if (par_chunk_res->num_exits < 128u) par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                        else par_chunk_abort = true;
                    }
#endif
                    branch_depth--;
                    a.patch_branch(j_else, a.pos);
                    stmt_terminated = false;
                    break;
                }
            }
            for (int i = 0; i < n_end_jmps; i++) a.patch_branch(sc->if_end_jmps[jmp_base + (uint32_t)i], a.pos);
            sc->if_jmp_sp = jmp_base;
            return;
        }

        // `while (cond) stmt`
        if (k == TK_WHILE) {
            invalidate_mutated_locals(cur.pos, cur.end);
            cur.pos++; cur.match(TK_LPAREN);
            uint32_t loop_top = a.pos;
            ExprVal cv = gen_expr(depth + 1);
            cur.match(TK_RPAREN);
            uint32_t j_exit = emit_branch_cond(ty_decay(*env, cv.type_id), true);

            uint32_t b_start = num_breaks, c_start = num_conts;
            if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, c_start, false, num_locals};
            branch_depth++;
            gen_stmt(depth + 1);
            branch_depth--;
            if (loop_depth > 0) loop_depth--;

            uint32_t j_back = a.jmp_rel32();
            a.patch_branch(j_back, loop_top);
            uint32_t exit_pos = a.pos;
            a.patch_branch(j_exit, exit_pos);
            for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], loop_top);
            for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
            num_conts = c_start; num_breaks = b_start;
            stmt_terminated = false;
            return;
        }

        // `do stmt while (cond);`
        if (k == TK_DO) {
            invalidate_mutated_locals(cur.pos, cur.end);
            cur.pos++;
            uint32_t loop_top = a.pos;
            uint32_t b_start = num_breaks, c_start = num_conts;
            if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, c_start, false, num_locals};
            branch_depth++;
            gen_stmt(depth + 1);
            branch_depth--;
            if (loop_depth > 0) loop_depth--;

            uint32_t cont_pos = a.pos;
            for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], cont_pos);
            num_conts = c_start;

            cur.match(TK_WHILE); cur.match(TK_LPAREN);
            ExprVal cv = gen_expr(depth + 1);
            cur.match(TK_RPAREN); cur.match(TK_SEMI);
            uint32_t j_back = emit_branch_cond(ty_decay(*env, cv.type_id), false);
            a.patch_branch(j_back, loop_top);

            uint32_t exit_pos = a.pos;
            for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
            num_breaks = b_start;
            stmt_terminated = false;
            return;
        }

        // `for (init; cond; inc) stmt` (including C99 `for (int i = 0; ...)`)
        if (k == TK_FOR) {
            invalidate_mutated_locals(cur.pos, cur.end);
            cur.pos++; cur.match(TK_LPAREN);
            push_scope();
            if (cur.kind() != TK_SEMI) {
                if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                else { gen_expr(depth + 1); cur.match(TK_SEMI); }
            } else cur.pos++;
            invalidate_mutated_locals(cur.pos, cur.end);

            uint32_t cond_pos = a.pos;
            uint32_t j_exit = UINT32_MAX;
            if (cur.kind() != TK_SEMI) {
                ExprVal cv = gen_expr(depth + 1);
                j_exit = emit_branch_cond(ty_decay(*env, cv.type_id), true);
            }
            cur.match(TK_SEMI);

            // Jump over inc to body, emit inc after body!
            uint32_t inc_tok_start = cur.pos;
            // Skip inc tokens cleanly until matching ')'
            int pd = 0;
            while (cur.pos < cur.end) {
                uint8_t tk = cur.kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                cur.pos++;
            }
            uint32_t inc_tok_end = cur.pos;
            cur.match(TK_RPAREN);

            uint32_t b_start = num_breaks, c_start = num_conts;
            if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, c_start, false, num_locals};
            branch_depth++;
            gen_stmt(depth + 1);
            if (loop_depth > 0) loop_depth--;

            uint32_t cont_pos = a.pos;
            for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], cont_pos);
            num_conts = c_start;

            if (inc_tok_start < inc_tok_end) {
                TokCursor saved = cur;
                cur.pos = inc_tok_start;
                cur.end = inc_tok_end;
                gen_expr(depth + 1);
                cur = saved;
            }
            branch_depth--;
            uint32_t j_back = a.jmp_rel32();
            a.patch_branch(j_back, cond_pos);

            uint32_t exit_pos = a.pos;
            if (j_exit != UINT32_MAX) a.patch_branch(j_exit, exit_pos);
            for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
            num_breaks = b_start;
            stmt_terminated = false;
            pop_scope(true);
            return;
        }

        // `switch (expr) stmt` (outlined!)
        if (k == TK_SWITCH) {
            gen_stmt_switch(depth);
            return;
        }

        if (k == TK_BREAK) {
            cur.pos++; cur.match(TK_SEMI);
            if (loop_depth > 0 && has_cleanup_in(sc->loops[loop_depth - 1].local_base)) {
                emit_cleanups_down_to(sc->loops[loop_depth - 1].local_base);
            }
            if (num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = a.jmp_rel32();
            stmt_terminated = true;
            return;
        }
        if (k == TK_CONTINUE) {
            cur.pos++; cur.match(TK_SEMI);
            for (int32_t li = (int32_t)loop_depth - 1; li >= 0; li--) {
                if (!sc->loops[li].is_switch) {
                    if (has_cleanup_in(sc->loops[li].local_base)) emit_cleanups_down_to(sc->loops[li].local_base);
                    break;
                }
            }
            if (num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = a.jmp_rel32();
            stmt_terminated = true;
            return;
        }
        if (k == TK_GOTO) {
            cur.pos++;
            if (cur.kind() == TK_IDENT) {
                uint32_t jp = a.jmp_rel32();
                if (num_gotos < FC_MAX_GOTOS) sc->gotos[num_gotos++] = {cur.tok_val(), tag_cur_off(cur.tok_off()), cur.tok_len(), jp, cur_inline_id};
                cur.pos++;
            }
            cur.match(TK_SEMI);
            stmt_terminated = true;
            return;
        }
        if (k == TK_RETURN) {
            cur.pos++;
            bool has_rv = (cur.kind() != TK_SEMI);
            if (has_rv) {
                bool fast_ret = false;
                if (!ty_is_agg(env->types[ret_tid])) {
                    uint32_t r_next = 0, r_tid = 0; int64_t r_iv = 0; int32_t r_slot = 0;
                    if (try_peek_imm_leaf(r_next, r_iv, r_tid) &&
                        r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI) {
                        a.mov_ri64(RAX, (uint64_t)r_iv);
                        emit_cast(r_tid, ret_tid);
                        cur.pos = r_next;
                        fast_ret = true;
                    } else if (try_peek_local_scalar_leaf(r_next, r_slot, r_tid) &&
                               r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI) {
                        emit_load(r_tid, RBP, r_slot);
                        emit_cast(r_tid, ret_tid);
                        cur.pos = r_next;
                        fast_ret = true;
                    }
                }
                if (!fast_ret) {
                    ExprVal rv = gen_expr(depth + 1);
                    uint32_t rvt = ty_decay(*env, rv.type_id);
                    if (ty_is_agg(env->types[ret_tid]) && env->types[ret_tid].size > 0) {
                        if (!ty_is_agg(env->types[rvt])) {
                            // Already scalar value in RAX (e.g. cast/bit-pattern return of <=8B struct) — do NOT deref!
                        } else if (sret_rbp_off != 0) {
                            // Copy struct at [RAX] to hidden sret ptr at [rbp + sret_rbp_off] and return sret ptr in RAX!
                            a.mov_rm64(RDI, RBP, sret_rbp_off);
                            a.mov_rr64(RSI, RAX);
                            a.mov_ri64(RCX, env->types[ret_tid].size);
                            a.rep_movsb();
                            a.mov_rm64(RAX, RBP, sret_rbp_off);
                        } else {
                            SysvClass rc = classify_sysv_agg(*env, ret_tid);
                            a.mov_rr64(R10, RAX);
                            int gp_r = 0, fp_r = 0;
                            if (rc.lo == SYSV_INT) { a.mov_rm64(gp_r == 0 ? RAX : RDX, R10, 0); gp_r++; }
                            else if (rc.lo == SYSV_SSE) { a.movsd_xm((uint8_t)fp_r++, R10, 0); }
                            if (rc.n_eightbytes == 2) {
                                if (rc.hi == SYSV_INT) { a.mov_rm64(gp_r == 0 ? RAX : RDX, R10, 8); gp_r++; }
                                else if (rc.hi == SYSV_SSE) { a.movsd_xm((uint8_t)fp_r++, R10, 8); }
                            }
                        }
                    } else {
                        emit_cast(rvt, ret_tid);
                    }
                }
            }
            cur.match(TK_SEMI);
            if (has_cleanup_in(fn_local_base)) {
                if (has_rv && env->types[ret_tid].kind != TY_VOID) {
                    bool rf = ty_is_float(env->types[ret_tid]);
                    int32_t s1 = alloc_stack(8, 8);
                    int32_t s2 = alloc_stack(8, 8);
                    if (rf) { a.movsd_mx(RBP, s1, XMM0); a.movsd_mx(RBP, s2, XMM1); }
                    else { a.mov_mr64(RBP, s1, RAX); a.mov_mr64(RBP, s2, RDX); }
                    emit_cleanups_down_to(fn_local_base);
                    if (rf) { a.movsd_xm(XMM0, RBP, s1); a.movsd_xm(XMM1, RBP, s2); }
                    else { a.mov_rm64(RAX, RBP, s1); a.mov_rm64(RDX, RBP, s2); }
                } else {
                    emit_cleanups_down_to(fn_local_base);
                }
            }
            if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = a.jmp_rel32();
            stmt_terminated = true;
            return;
        }

        // Fast-path: `local++;` / `local--;` / `++local;` / `--local;` for 32/64-bit integer stack locals!
        if ((k == TK_IDENT && (cur.kind(1) == TK_INC || cur.kind(1) == TK_DEC) && cur.kind(2) == TK_SEMI) ||
            ((k == TK_INC || k == TK_DEC) && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_SEMI)) {
            uint32_t idp = (k == TK_IDENT) ? cur.pos : (cur.pos + 1u);
            uint8_t  opk = (k == TK_IDENT) ? cur.kind(1) : k;
            int32_t li = find_local(__ldg(cur.vals + idp), nullptr, __ldg(cur.lens + idp));
            if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind != 3 && sc->locals[li].known_kind != 4) {
                uint32_t ltid = sc->locals[li].type_id;
                uint8_t ltk = env->types[ltid].kind;
                if (ltk == TY_I32 || ltk == TY_U32 || ltk == TY_I64 || ltk == TY_U64) {
                    if (sc->locals[li].known_kind == 1) const_memo_epoch++;
                    sc->locals[li].known_kind = 0;
                    int32_t slot = sc->locals[li].rbp_off;
                    emit_load(ltid, RBP, slot);
                    if (opk == TK_INC) a.add_ri64(RAX, 1); else a.sub_ri64(RAX, 1);
                    emit_store(ltid, RBP, slot);
                    cur.pos += 3u;
                    stmt_terminated = false;
                    return;
                }
            }
        }

        // Expression statement
        gen_expr(depth + 1);
        cur.match(TK_SEMI);
        stmt_terminated = false;
    }

    // ---- Top-Level Function Compilation Entry ----
    __device__ __noinline__ void compile_function() {
        const TypeRec& ft = env->types[func_type_id];
        ret_tid = ft.base;
        frame_used = 0;
        max_frame_used = 0;
        num_locals = num_ltypedefs = scope_depth = num_breaks = num_conts = num_cases = 0;
        switch_depth = loop_depth = num_labels = num_gotos = num_rets = 0;
        sret_rbp_off = rsa_rbp_off = 0;
        va_gp_start = va_fp_start = 0;
        va_overflow_off = 16;
        static_seq = 0;
        asm_seq = 0;
        inline_depth = 0;
        inline_seq = 0;
        cur_inline_id = 0;
        fn_local_base = 0;
        branch_depth = 0;
        has_any_const_local = false;
        has_any_cleanup = false;
        num_const_locals = 0;
        const_local_bloom = 0ULL;
        const_local_gen = 1;
        last_inval_gen = 0;
        last_inval_end = 0;
        err_code = 0;
        if (!local_hash_ptr)  local_hash_ptr = sc->local_hash;
        if (!sym_cache_ptr)   { sym_cache_ptr = sc->sym_cache; sym_cache_mask = 63u; }
        if (!field_cache_ptr) { field_cache_ptr = sc->field_cache; field_cache_mask = 63u; }
#ifdef GPUCC_ARCH_D_ONLY
        // Epoch-based O(1) cache invalidation (eliminates 640 strided global stores = 10.7KB per function!)
        const_memo_epoch = ++sc->memo_epoch;
        if (const_memo_epoch == 0u) {
            for (int m = 0; m < 256; m++) sc->const_memo[m].epoch = 0;
            const_memo_epoch = sc->memo_epoch = 1u;
        }
        cache_epoch = ++sc->cache_epoch;
        if (cache_epoch == 0u) {
            for (uint32_t c = 0; c <= field_cache_mask; c++) field_cache_ptr[c].pad = 0;
            for (uint32_t c = 0; c <= sym_cache_mask; c++) sym_cache_ptr[c].epoch = 0;
            cache_epoch = sc->cache_epoch = 1u;
        }
#else
        const_memo_epoch = 1;
        cache_epoch = 1;
        for (int b = 0; b < 256; b++) local_hash_ptr[b] = -1;
        for (int m = 0; m < 256; m++) sc->const_memo[m].epoch = 0;
        for (uint32_t c = 0; c <= field_cache_mask; c++) field_cache_ptr[c].pad = 0;
        for (uint32_t c = 0; c <= sym_cache_mask; c++) sym_cache_ptr[c].epoch = 0;
#endif

        // Prologue: push rbp; mov rbp, rsp; sub rsp, <imm32 patched at end>
        a.push(RBP);
        a.mov_rr64(RBP, RSP);
        a.rex(true, 0, 0, RSP); a.emit8(0x81); a.modrm(3, 5, RSP); // sub rsp, imm32
        uint32_t frame_imm_at = a.pos;
        a.emit32(0);

        static const uint8_t WIN_GP[4] = {RCX, RDX, R8, R9};
        int32_t saved_di = 0, saved_si = 0;
        if (win64()) {
            saved_di = alloc_stack(8, 8);
            saved_si = alloc_stack(8, 8);
            a.mov_mr64(RBP, saved_di, RDI);
            a.mov_mr64(RBP, saved_si, RSI);
            // Home all slots before aggregate copies can clobber RCX.
            for (int i = 0; i < 4; ++i) a.mov_mr64(RBP, 16 + 8*i, WIN_GP[i]);
        } else if (ft.is_variadic) {
            rsa_rbp_off = alloc_stack(176, 16);
            a.mov_mr64(RBP, rsa_rbp_off + 0,  RDI);
            a.mov_mr64(RBP, rsa_rbp_off + 8,  RSI);
            a.mov_mr64(RBP, rsa_rbp_off + 16, RDX);
            a.mov_mr64(RBP, rsa_rbp_off + 24, RCX);
            a.mov_mr64(RBP, rsa_rbp_off + 32, R8);
            a.mov_mr64(RBP, rsa_rbp_off + 40, R9);
            if (!(env->compile_flags & CF_NO_SSE)) {
                for (int x = 0; x < 8; x++) a.movsd_mx(RBP, rsa_rbp_off + 48 + x * 16, (uint8_t)x);
            }
        }

        static const uint8_t GP_REGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
        int gp_idx = 0, fp_idx = 0;
        int32_t caller_stk_off = 16; // first stack arg is at [rbp + 16]

        // Hidden sret pointer in RDI if returning >16B struct
        if (ty_is_agg(env->types[ret_tid]) && env->types[ret_tid].size > 0 &&
            classify_sysv_agg(*env, ret_tid).n_eightbytes == 0) {
            sret_rbp_off = alloc_stack(8, 8);
            if (win64()) {
                a.mov_mr64(RBP, sret_rbp_off, RCX);
                caller_stk_off += 8;
            } else a.mov_mr64(RBP, sret_rbp_off, GP_REGS[gp_idx++]);
        }

        // Bind named function parameters to local stack slots!
        for (uint32_t i = 0; i < ft.members_count; i++) {
            const FuncParamRec& pr = env->params[ft.members_start + i];
            const TypeRec& pt = env->types[pr.type_id];
            int32_t slot = alloc_stack(pt.size ? pt.size : 8, pt.align ? pt.align : 8);

            if (win64()) {
                int index = (caller_stk_off - 16) / 8;
                if (index < 4 && ty_is_float(pt)) {
                    if (pt.kind == TY_F32) a.movss_mx(RBP, slot, uint8_t(index));
                    else a.movsd_mx(RBP, slot, uint8_t(index));
                } else if (ty_is_agg(pt) && !classify_sysv_agg(*env, pr.type_id).n_eightbytes) {
                    a.mov_rm64(RSI, RBP, caller_stk_off);
                    a.lea(RDI, RBP, slot, pt.size);
                    a.mov_ri32(RCX, pt.size);
                    a.rep_movsb();
                } else {
                    // The caller need not extend narrow values to a full slot.
                    if (pt.kind == TY_I32 || pt.kind == TY_ENUM)
                        a.movsxd_rm(RAX, RBP, caller_stk_off);
                    else if (pt.kind == TY_U32)
                        a.mov_rm32(RAX, RBP, caller_stk_off);
                    else a.mov_rm64(RAX, RBP, caller_stk_off);
                    a.mov_mr64(RBP, slot, RAX);
                }
                caller_stk_off += 8;
            } else if (ty_is_agg(pt)) {
                SysvClass pc = classify_sysv_agg(*env, pr.type_id);
                int need_gp = (pc.lo == SYSV_INT ? 1 : 0) + (pc.n_eightbytes == 2 && pc.hi == SYSV_INT ? 1 : 0);
                int need_fp = (pc.lo == SYSV_SSE ? 1 : 0) + (pc.n_eightbytes == 2 && pc.hi == SYSV_SSE ? 1 : 0);
                if (pc.n_eightbytes > 0 && gp_idx + need_gp <= 6 && fp_idx + need_fp <= 8) {
                    if (pc.lo == SYSV_INT) a.mov_mr64(RBP, slot, GP_REGS[gp_idx++]);
                    else if (pc.lo == SYSV_SSE) a.movsd_mx(RBP, slot, (uint8_t)fp_idx++);
                    if (pc.n_eightbytes == 2) {
                        if (pc.hi == SYSV_INT) a.mov_mr64(RBP, slot + 8, GP_REGS[gp_idx++]);
                        else if (pc.hi == SYSV_SSE) a.movsd_mx(RBP, slot + 8, (uint8_t)fp_idx++);
                    }
                } else {
                    int nq = (int)((pt.size + 7) / 8);
                    for (int q = 0; q < nq; q++) {
                        a.mov_rm64(R10, RBP, caller_stk_off + q * 8);
                        a.mov_mr64(RBP, slot + q * 8, R10);
                    }
                    caller_stk_off += nq * 8;
                }
            } else if (ty_is_float(pt)) {
                if (fp_idx < 8) {
                    if (pt.kind == TY_F32) a.movss_mx(RBP, slot, (uint8_t)fp_idx++);
                    else a.movsd_mx(RBP, slot, (uint8_t)fp_idx++);
                } else {
                    a.mov_rm64(R10, RBP, caller_stk_off);
                    a.mov_mr64(RBP, slot, R10);
                    caller_stk_off += 8;
                }
            } else {
                bool is32 = (pt.kind == TY_I32 || pt.kind == TY_U32 || pt.kind == TY_ENUM);
                if (gp_idx < 6) {
                    if (is32) a.mov_mr32(RBP, slot, GP_REGS[gp_idx++]);
                    else a.mov_mr64(RBP, slot, GP_REGS[gp_idx++]);
                } else {
                    a.mov_rm64(R10, RBP, caller_stk_off);
                    if (is32) a.mov_mr32(RBP, slot, R10);
                    else a.mov_mr64(RBP, slot, R10);
                    caller_stk_off += 8;
                }
            }

            if (pr.name_len > 0) {
                add_local(pr.name_hash, pr.name_off, pr.name_len, pr.type_id, slot, 0);
            }
        }

        va_gp_start = (uint32_t)(gp_idx * 8);
        va_fp_start = (uint32_t)(48 + fp_idx * 16);
        va_overflow_off = caller_stk_off;

        // Parse and compile function body `{ ... }`!
        gen_stmt(0);

        // Patch all goto statements to their target labels (scoped by inline_id so multiple inlined helpers don't collide!)
        for (uint32_t g = 0; g < num_gotos; g++) {
            const GotoPatch& gp = sc->gotos[g];
            for (uint32_t l = 0; l < num_labels; l++) {
                const LabelRec& lr = sc->labels[l];
                if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                    dev_streq(tu_str_ptr(*env, cur.ts->d_src, lr.off), lr.len, tu_str_ptr(*env, cur.ts->d_src, gp.off), gp.len)) {
                    a.patch_branch(gp.jmp_disp_at, lr.code_pos);
                    break;
                }
            }
        }

        // Epilogue (all return statements jump here!)
        uint32_t epi_pos = a.pos;
        for (uint32_t r = 0; r < num_rets; r++) a.patch_branch(sc->ret_patches[r], epi_pos);
        if (win64()) {
            a.mov_rm64(RDI, RBP, saved_di);
            a.mov_rm64(RSI, RBP, saved_si);
        }
        a.leave();
        a.ret();

        // Patch stack frame allocation (16-byte aligned!)
        uint32_t aligned_frame = ((uint32_t)max_frame_used + 15u) & ~15u;
        a.patch32(frame_imm_at, aligned_frame);
#ifdef GPUCC_ARCH_D_ONLY
        // IR promotion can extend a frame by up to five saved registers.
        if (win64() && aligned_frame >= 4096 - 48 && frame_imm_at < a.cap) {
            int32_t probe = find_or_add_extern_func("__chkstk", 8, TID_VOID);
            if (probe < 0) err_code = -98;
            else a.ops[frame_imm_at].aux = uint32_t(probe) + 1;
        }
#endif

#ifdef GPUCC_ARCH_D_ONLY
        // Persist const_memo_epoch back to scratch (may have incremented during function!)
        sc->memo_epoch = const_memo_epoch;
        // Restore local_hash[] to all -1 in O(num_locals) (~2-4 writes instead of 256!)
        for (uint32_t i = 0; i < num_locals; i++) {
            local_hash_ptr[(uint32_t)(sc->locals[i].name_hash & 255u)] = -1;
        }
        if (par_desc && par_desc->skel_ok) {
            uint32_t hpos = par_desc->hole_ir_pos;
            if (a.overflow || err_code != 0 || num_labels > FC_MAX_LABELS || num_gotos > FC_MAX_GOTOS ||
                hpos + 3u > a.cap) {
                par_desc->skel_ok = 0;
            } else {
                uint32_t epi_from_d  = (uint32_t)a.ops[hpos + 2u].imm;
                uint32_t cont_from_d = par_desc->has_outer_loop ? (uint32_t)a.ops[hpos + 1u].imm : UINT32_MAX;
                uint32_t brk_from_d  = (par_desc->mode != PAR_SWITCH && par_desc->has_outer_loop)
                                       ? (uint32_t)a.ops[hpos + 0u].imm : par_desc->skel_brk_pos;
                if (epi_from_d == UINT32_MAX ||
                    (par_desc->has_outer_loop && cont_from_d == UINT32_MAX) ||
                    (par_desc->mode != PAR_SWITCH && par_desc->has_outer_loop && brk_from_d == UINT32_MAX)) {
                    par_desc->skel_ok = 0;
                } else {
                    par_desc->skel_ir_len     = a.pos;
                    par_desc->skel_frame_used = max_frame_used;
                    par_desc->frame_imm_at    = frame_imm_at;
                    par_desc->skel_epi_pos    = epi_from_d;
                    par_desc->skel_cont_pos   = cont_from_d;
                    par_desc->skel_brk_pos    = brk_from_d;
                    par_desc->skel_num_labels = num_labels;
                    for (uint32_t l = 0; l < num_labels; l++) par_desc->skel_labels[l] = sc->labels[l];
                    uint32_t ug = 0;
                    for (uint32_t g = 0; g < num_gotos; g++) {
                        uint32_t jp = sc->gotos[g].jmp_disp_at;
                        if (jp < a.cap && a.ops[jp].imm == UINT32_MAX) {
                            par_desc->skel_gotos[ug++] = sc->gotos[g];
                        }
                    }
                    par_desc->skel_num_gotos = ug;
                }
            }
        }
#endif
    }

#ifdef GPUCC_ARCH_D_ONLY
    __device__ __noinline__ void snapshot_par_state(ParFuncDesc& pd) {
        pd.ret_tid               = ret_tid;
        pd.sret_rbp_off          = sret_rbp_off;
        pd.rsa_rbp_off           = rsa_rbp_off;
        pd.va_gp_start           = va_gp_start;
        pd.va_fp_start           = va_fp_start;
        pd.va_overflow_off       = va_overflow_off;
        pd.snap_num_locals       = num_locals;
        pd.snap_num_ltypedefs    = num_ltypedefs;
        pd.snap_scope_depth      = scope_depth;
        pd.snap_num_const_locals = num_const_locals;
        pd.has_const_local       = has_any_const_local ? 1u : 0u;
        pd.snap_branch_depth     = branch_depth;
        for (uint32_t i = 0; i < num_locals; i++) pd.snap_locals[i] = sc->locals[i];
        for (uint32_t b = 0; b < 256u; b++) pd.snap_local_hash[b] = local_hash_ptr[b];
        for (uint32_t i = 0; i < num_ltypedefs; i++) pd.snap_ltypedefs[i] = sc->ltypedefs[i];
        for (uint32_t i = 0; i < scope_depth; i++) {
            pd.snap_scope_base[i]    = sc->scope_base[i];
            pd.snap_ltypedef_base[i] = sc->ltypedef_base[i];
        }
        uint32_t ncl = (num_const_locals < 64u) ? num_const_locals : 64u;
        for (uint32_t i = 0; i < ncl; i++) pd.snap_const_local_list[i] = sc->const_local_list[i];
    }

    __device__ __noinline__ void compile_par_chunk(const ParFuncDesc& pd, ParChunkResult& res) {
        ret_tid               = pd.ret_tid;
        sret_rbp_off          = pd.sret_rbp_off;
        rsa_rbp_off           = pd.rsa_rbp_off;
        va_gp_start           = pd.va_gp_start;
        va_fp_start           = pd.va_fp_start;
        va_overflow_off       = pd.va_overflow_off;
        frame_used            = pd.skel_frame_used;
        max_frame_used        = pd.skel_frame_used;
        num_locals            = pd.snap_num_locals;
        num_ltypedefs         = pd.snap_num_ltypedefs;
        scope_depth           = pd.snap_scope_depth;
        num_breaks = num_conts = num_cases = num_labels = num_gotos = num_rets = 0;
        switch_depth = loop_depth = 0;
        static_seq            = (res.chunk_idx + 1u) * 10000u;
        asm_seq               = (res.chunk_idx + 1u) * 10000u;
        inline_seq            = (res.chunk_idx + 1u) * 10000u;
        inline_depth          = 0;
        cur_inline_id         = 0;
        fn_local_base         = 0;
        branch_depth          = pd.snap_branch_depth;
        stmt_terminated       = false;
        has_any_const_local   = (pd.has_const_local != 0u);
        has_any_cleanup       = false;
        num_const_locals      = pd.snap_num_const_locals;
        const_local_gen       = 1;
        last_inval_gen        = 0;
        last_inval_end        = 0;
        const_memo_epoch      = ++sc->memo_epoch;
        if (const_memo_epoch == 0u) {
            for (int m = 0; m < 256; m++) sc->const_memo[m].epoch = 0;
            const_memo_epoch = sc->memo_epoch = 1u;
        }
        if (!local_hash_ptr)  local_hash_ptr = sc->local_hash;
        if (!sym_cache_ptr)   { sym_cache_ptr = sc->sym_cache; sym_cache_mask = 63u; }
        if (!field_cache_ptr) { field_cache_ptr = sc->field_cache; field_cache_mask = 63u; }
        cache_epoch           = ++sc->cache_epoch;
        if (cache_epoch == 0u) {
            for (uint32_t c = 0; c <= field_cache_mask; c++) field_cache_ptr[c].pad = 0;
            for (uint32_t c = 0; c <= sym_cache_mask; c++) sym_cache_ptr[c].epoch = 0;
            cache_epoch = sc->cache_epoch = 1u;
        }
        err_code              = 0;
        par_desc              = nullptr;
        par_chunk_res         = &res;
        par_root_scope_depth  = scope_depth;
        par_in_chunk          = true;
        par_chunk_abort       = false;
        par_ifchain_top       = (pd.mode == PAR_IFCHAIN) && (cur.kind() == TK_IF);
        par_ifchain_has_more  = (pd.mode == PAR_IFCHAIN) && (res.chunk_idx + 1u < pd.num_chunks);

        for (uint32_t i = 0; i < num_locals; i++) sc->locals[i] = pd.snap_locals[i];
        for (uint32_t b = 0; b < 256u; b++) local_hash_ptr[b] = pd.snap_local_hash[b];
        for (uint32_t i = 0; i < num_ltypedefs; i++) sc->ltypedefs[i] = pd.snap_ltypedefs[i];
        for (uint32_t i = 0; i < scope_depth; i++) {
            sc->scope_base[i]       = pd.snap_scope_base[i];
            sc->ltypedef_base[i]    = pd.snap_ltypedef_base[i];
            sc->scope_frame_base[i] = pd.skel_frame_used;
            sc->scope_label_base[i] = 0u;
        }
        const_local_bloom = 0ULL;
        uint32_t ncl = (num_const_locals < 64u) ? num_const_locals : 64u;
        for (uint32_t i = 0; i < ncl; i++) {
            uint16_t li = pd.snap_const_local_list[i];
            sc->const_local_list[i] = li;
            if (li < num_locals) const_local_bloom |= (1ULL << (sc->locals[li].name_hash & 63u));
        }

        res.num_exits   = 0;
        res.default_pos = -1;
        res.abort_flag  = 0;

        if (pd.mode == PAR_SWITCH) {
            switch_depth = 1;
            sc->switches[0] = {UINT32_MAX, 0, 0, -1, 0, pd.sw_expr_tid, pd.sw_expr_slot};
            loop_depth = 1;
            sc->loops[0] = {0, 0, true, num_locals};
        } else if (pd.has_outer_loop) {
            loop_depth = 1;
            sc->loops[0] = {0, 0, false, num_locals};
        }

        bool ended_dead = false;
        if (pd.mode == PAR_IFCHAIN) {
            gen_stmt(1);
            if (cur.pos < cur.end) par_chunk_abort = true;
            ended_dead = stmt_terminated;
        } else {
            bool block_dead = false;
            while (cur.pos < cur.end && cur.kind() != TK_EOF && !par_chunk_abort) {
                uint32_t before = cur.pos;
                if (block_dead) {
                    uint8_t dk = cur.kind();
                    if ((dk == TK_IDENT && cur.kind(1) == TK_COLON) || dk == TK_CASE || dk == TK_DEFAULT) {
                        block_dead = false;
                    } else {
                        uint32_t save_p = cur.pos;
                        skip_dead_stmt(0);
                        uint32_t probe_end = cur.pos;
                        cur.pos = save_p;
                        bool has_inner_lbl = range_has_label(save_p, probe_end);
                        if (!has_inner_lbl && switch_depth > 0) {
                            for (uint32_t p = save_p; p < probe_end; p++) {
                                if (cur.kinds[p] == TK_CASE || cur.kinds[p] == TK_DEFAULT) { has_inner_lbl = true; break; }
                            }
                        }
                        if (!has_inner_lbl) {
                            cur.pos = probe_end;
                            if (cur.pos == before) cur.pos++;
                            continue;
                        }
                        block_dead = false;
                    }
                }
                if (is_local_or_global_type_start()) {
                    par_chunk_abort = true;
                    break;
                }
                gen_stmt(1);
                if (stmt_terminated) block_dead = true;
                if (cur.pos == before) cur.pos++;
            }
            ended_dead = block_dead;
        }

        // Resolve intra-chunk gotos immediately!
        for (uint32_t g = 0; g < num_gotos; g++) {
            const GotoPatch& gp = sc->gotos[g];
            for (uint32_t l = 0; l < num_labels; l++) {
                const LabelRec& lr = sc->labels[l];
                if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                    dev_streq(tu_str_ptr(*env, cur.ts->d_src, lr.off), lr.len, tu_str_ptr(*env, cur.ts->d_src, gp.off), gp.len)) {
                    a.patch_branch(gp.jmp_disp_at, lr.code_pos);
                    break;
                }
            }
        }

        // Count unresolved gotos
        uint32_t ug = 0;
        for (uint32_t g = 0; g < num_gotos; g++) {
            uint32_t jp = sc->gotos[g].jmp_disp_at;
            if (jp < a.cap && a.ops[jp].imm == UINT32_MAX) {
                if (ug < 256u) res.gotos[ug++] = sc->gotos[g];
                else { par_chunk_abort = true; break; }
            }
        }

        uint32_t nc = (pd.mode == PAR_SWITCH) ? num_cases : 0u;
        sc->memo_epoch = const_memo_epoch;
        // Restore local_hash[] to all -1 so subsequent compile_function() calls on this worker see a clean table!
        for (uint32_t b = 0; b < 256u; b++) local_hash_ptr[b] = -1;
        if (par_chunk_abort || has_any_cleanup || a.overflow || err_code != 0 ||
            nc > 256u || num_breaks > 256u || num_conts > 128u || num_rets > 128u || num_labels > 128u) {
            res.abort_flag = 1u;
            res.ir_len     = 0;
            res.err_code   = a.overflow ? -98 : err_code;
            return;
        }

        res.ir_len      = a.pos;
        res.frame_used  = max_frame_used;
        res.default_pos = (pd.mode == PAR_SWITCH) ? sc->switches[0].default_pos : -1;
        res.num_cases   = nc;
        res.num_breaks  = num_breaks;
        res.num_conts   = num_conts;
        res.num_rets    = num_rets;
        res.num_labels  = num_labels;
        res.num_gotos   = ug;
        res.err_code    = 0;
        res.ended_dead  = ended_dead ? 1u : 0u;
        for (uint32_t i = 0; i < nc; i++) res.cases[i] = sc->cases[i];
        for (uint32_t i = 0; i < num_breaks; i++) res.break_patches[i] = sc->break_patches[i];
        for (uint32_t i = 0; i < num_conts; i++) res.cont_patches[i] = sc->cont_patches[i];
        for (uint32_t i = 0; i < num_rets; i++) res.ret_patches[i] = sc->ret_patches[i];
        for (uint32_t i = 0; i < num_labels; i++) res.labels[i] = sc->labels[i];
    }
#endif
};

#ifndef GPUCC_ARCH_D_ONLY
using FuncCompiler = FuncCompilerT<X64Asm>;

// ============================================================
// Arch C Persistent Work-Stealing Function Codegen Kernel
// (Processes Length-Sorted Function Jobs across ALL SMs simultaneously!)
// ============================================================
static __global__ void k_arch_c_func_codegen(
    TokenStreamSoA ts,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx, // sorted descending by tok_len!
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,             // atomic work-stealing counter
    FuncScratch* __restrict__ d_scratches,         // [total_workers]
    uint8_t* __restrict__ d_code_arena,
    uint32_t* __restrict__ d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap)
{
    uint32_t wid = blockIdx.x * blockDim.x + threadIdx.x;
    FuncScratch* my_sc = &d_scratches[wid];

    while (true) {
        uint32_t slot = atomicAdd(d_next_job, 1u);
        if (slot >= num_jobs) break;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        FuncJob& fj = d_jobs[jid];

        // Estimate generous code & reloc slice from function token count (typically ~12 bytes/token!)
        uint32_t est_code = fj.tok_len * 28u + 4096u;
        if (est_code > 4 * 1024 * 1024u) est_code = 4 * 1024 * 1024u;
        uint32_t est_rel  = fj.tok_len / 2u + 256u;

        uint32_t code_off = atomicAdd(d_code_bump, (est_code + 15u) & ~15u);
        uint32_t rel_off  = atomicAdd(d_reloc_bump, est_rel);
        if (code_off + est_code > code_arena_cap || rel_off + est_rel > reloc_arena_cap) {
            fj.error_code = -99;
            continue;
        }

        FuncCompiler fc{};
        fc.cur = {&ts, fj.body_start, fj.body_end + 1, &my_sc->dscr};
        fc.env = &d_envs[fj.tu_id];
        fc.a   = {d_code_arena + code_off, 0, est_code, d_reloc_arena + rel_off, 0, est_rel, false};
        fc.sc  = my_sc;
        my_sc->dscr.field_sp = 0; my_sc->dscr.param_sp = 0; my_sc->if_jmp_sp = 0;
        fc.func_sym_id  = fj.sym_id;
        fc.func_type_id = fj.type_id;

        fc.compile_function();

        fj.code_off    = code_off;
        fj.code_len    = fc.a.pos;
        fj.reloc_off   = rel_off;
        fj.reloc_count = (fc.a.num_relocs <= est_rel) ? fc.a.num_relocs : est_rel;
        fj.error_code  = fc.a.overflow ? -98 : fc.err_code;
    }
}
#endif // !GPUCC_ARCH_D_ONLY
