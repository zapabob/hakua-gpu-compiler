#pragma once
#include "common.cuh"
#include "gpu_literal.cuh"
#include <cub/cub.cuh>

// ============================================================
// Data-Parallel 9-State Lexical DFA Monoid Prefix Scan
// (DFA primitives live in common.cuh)
// ============================================================

// Coarsened chunk size for DFA scan & parallel tokenization
static constexpr uint32_t LEX_CHUNK     = 32;
static constexpr uint32_t LEX_BLOCK     = 128;  // 128*32 = 4KB tile -> 4 warps/block, 2x coalescing, 2x less warp tail divergence!
static constexpr uint32_t LEX_SMEM_TOKS = 1536; // 1536 * 6B = 9.2KB -> 10 blocks/SM = 40 warps/SM (100KB SMEM)!
static constexpr uint32_t LEX_PAD_W     = (LEX_CHUNK / 4) + 1; // 9 words/chunk -> gcd(9,32)=1 => 0% SMEM bank conflicts!
static constexpr uint32_t LEX_PAD_B     = LEX_PAD_W * 4;       // 36 bytes/chunk

// Zero-constant-cache pure register ALU char classifiers (eliminates 32-way constant-cache serialization!)
__device__ __forceinline__ bool lex_is_space(unsigned char c)  { return (c == ' ') | ((uint32_t)(c - 9u) <= 4u); }
__device__ __forceinline__ bool lex_is_id_s(unsigned char c)   { return ((uint32_t)((c | 32u) - 'a') <= 25u) | (c == '_') | (c == '$'); }
__device__ __forceinline__ bool lex_is_id_c(unsigned char c)   { return ((uint32_t)((c | 32u) - 'a') <= 25u) | ((uint32_t)(c - '0') <= 9u) | (c == '_') | (c == '$'); }
__device__ __forceinline__ bool lex_is_digit(unsigned char c)  { return (uint32_t)(c - '0') <= 9u; }
__device__ __forceinline__ bool lex_is_xdigit(unsigned char c) { return ((uint32_t)(c - '0') <= 9u) | ((uint32_t)((c | 32u) - 'a') <= 5u); }

// Step 1: Bank-conflict-free SMEM-buffered 32B DFA transition reduction (4B word unpack -> 4x fewer SMEM loads!)
__global__ void k_dfa_chunk_reduce(const char* __restrict__ src, uint32_t n, uint64_t* __restrict__ chunk_trans, uint32_t num_chunks) {
    __shared__ uint32_t s_src4[LEX_BLOCK * LEX_PAD_W];

    uint32_t block_base = blockIdx.x * (LEX_CHUNK * LEX_BLOCK);
    uint32_t block_end  = block_base + (LEX_CHUNK * LEX_BLOCK);
    if (block_end > n) block_end = n;
    uint32_t block_len  = (block_end > block_base) ? (block_end - block_base) : 0;

    // 100% coalesced 4-byte vectorized load into bank-conflict-free padded SMEM
    uint32_t n4 = block_len >> 2;
    const uint32_t* g4 = (const uint32_t*)(src + block_base);
    for (uint32_t k = threadIdx.x; k < n4; k += LEX_BLOCK) {
        s_src4[(k >> 3) * LEX_PAD_W + (k & 7u)] = g4[k];
    }
    uint32_t tail_s = n4 << 2;
    if (tail_s < block_len) {
        char* s_src = (char*)s_src4;
        for (uint32_t k = tail_s + threadIdx.x; k < block_len; k += LEX_BLOCK) {
            s_src[(k >> 5) * LEX_PAD_B + (k & 31u)] = src[block_base + k];
        }
    }
    __syncthreads();

    uint32_t cid = blockIdx.x * LEX_BLOCK + threadIdx.x;
    if (cid >= num_chunks) return;
    uint32_t c_start = threadIdx.x * LEX_CHUNK;
    uint32_t c_end   = c_start + LEX_CHUNK;
    if (c_end > block_len) c_end = block_len;
    uint32_t clen = (c_end > c_start) ? (c_end - c_start) : 0;

    DfaComposeOp op;
    uint64_t acc = DFA_IDENTITY;
    uint32_t wbase = threadIdx.x * LEX_PAD_W;
    uint32_t full_w = clen >> 2;
    #pragma unroll 4
    for (uint32_t w = 0; w < full_w; w++) {
        uint32_t v = s_src4[wbase + w];
        acc = op(acc, dfa_char_trans(v & 0xFFu));
        acc = op(acc, dfa_char_trans((v >> 8) & 0xFFu));
        acc = op(acc, dfa_char_trans((v >> 16) & 0xFFu));
        acc = op(acc, dfa_char_trans(v >> 24));
    }
    if (clen & 3u) {
        const char* s_src = (const char*)s_src4;
        uint32_t bbase = threadIdx.x * LEX_PAD_B;
        for (uint32_t i = full_w << 2; i < clen; i++) {
            acc = op(acc, dfa_char_trans((unsigned char)s_src[bbase + i]));
        }
    }
    chunk_trans[cid] = acc;
}

// ============================================================
// Single-Pass FNV-1a Hash-Switch Keyword Classifier (Zero String Reloads!)
// ============================================================
__host__ __device__ constexpr uint64_t lex_kw_hash(const char* s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) { h ^= (unsigned char)*s++; h *= 1099511628211ULL; }
    return h;
}

__device__ __noinline__ TokKind classify_underscore_kw(uint64_t h, uint32_t len) {
    if (len < 5 || len > 30) return TK_IDENT;
    switch (h) {
        case lex_kw_hash("_Bool"):                 return (len == 5)  ? TK_BOOL : TK_IDENT;
        case lex_kw_hash("_Generic"):              return (len == 8)  ? TK_GENERIC : TK_IDENT;
        case lex_kw_hash("__auto_type"):           return (len == 11) ? TK_AUTO_TYPE : TK_IDENT;
        case lex_kw_hash("_Complex"):              return (len == 8)  ? TK_COMPLEX : TK_IDENT;
        case lex_kw_hash("_Alignof"):              return (len == 8)  ? TK_ALIGNOF : TK_IDENT;
        case lex_kw_hash("_Alignas"):              return (len == 8)  ? TK_ALIGNAS : TK_IDENT;
        case lex_kw_hash("_Noreturn"):             return (len == 9)  ? TK_NORETURN : TK_IDENT;
        case lex_kw_hash("_Float32"):              return (len == 8)  ? TK_FLOAT32 : TK_IDENT;
        case lex_kw_hash("_Float64"):              return (len == 8)  ? TK_FLOAT64 : TK_IDENT;
        case lex_kw_hash("_Float32x"):             return (len == 9)  ? TK_FLOAT32X : TK_IDENT;
        case lex_kw_hash("_Float64x"):             return (len == 9)  ? TK_FLOAT64X : TK_IDENT;
        case lex_kw_hash("_Static_assert"):        return (len == 14) ? TK_STATIC_ASSERT : TK_IDENT;
        case lex_kw_hash("_Thread_local"):         return (len == 13) ? TK_THREAD : TK_IDENT;
        case lex_kw_hash("__attribute__"):         return (len == 13) ? TK_ATTRIBUTE : TK_IDENT;
        case lex_kw_hash("__attribute"):           return (len == 11) ? TK_ATTRIBUTE : TK_IDENT;
        case lex_kw_hash("__extension__"):         return (len == 13) ? TK_EXTENSION : TK_IDENT;
        case lex_kw_hash("__restrict"):            return (len == 10) ? TK_RESTRICT : TK_IDENT;
        case lex_kw_hash("__restrict__"):          return (len == 12) ? TK_RESTRICT : TK_IDENT;
        case lex_kw_hash("__inline"):              return (len == 8)  ? TK_INLINE : TK_IDENT;
        case lex_kw_hash("__inline__"):            return (len == 10) ? TK_INLINE : TK_IDENT;
        case lex_kw_hash("__const"):               return (len == 7)  ? TK_CONST : TK_IDENT;
        case lex_kw_hash("__const__"):             return (len == 9)  ? TK_CONST : TK_IDENT;
        case lex_kw_hash("__volatile"):            return (len == 10) ? TK_VOLATILE : TK_IDENT;
        case lex_kw_hash("__volatile__"):          return (len == 12) ? TK_VOLATILE : TK_IDENT;
        case lex_kw_hash("__signed"):              return (len == 8)  ? TK_SIGNED : TK_IDENT;
        case lex_kw_hash("__signed__"):            return (len == 10) ? TK_SIGNED : TK_IDENT;
        case lex_kw_hash("__asm"):                 return (len == 5)  ? TK_ASM : TK_IDENT;
        case lex_kw_hash("__asm__"):               return (len == 7)  ? TK_ASM : TK_IDENT;
        case lex_kw_hash("__typeof"):              return (len == 8)  ? TK_TYPEOF : TK_IDENT;
        case lex_kw_hash("__typeof__"):            return (len == 10) ? TK_TYPEOF : TK_IDENT;
        case lex_kw_hash("__alignof"):             return (len == 9)  ? TK_ALIGNOF : TK_IDENT;
        case lex_kw_hash("__alignof__"):           return (len == 11) ? TK_ALIGNOF : TK_IDENT;
        case lex_kw_hash("__thread"):              return (len == 8)  ? TK_THREAD : TK_IDENT;
        case lex_kw_hash("__int128"):              return (len == 8)  ? TK_INT128 : TK_IDENT;
        case lex_kw_hash("__int128_t"):            return (len == 10) ? TK_INT128 : TK_IDENT;
        case lex_kw_hash("__builtin_va_list"):     return (len == 17) ? TK_BUILTIN_VA_LIST : TK_IDENT;
        case lex_kw_hash("__builtin_va_start"):    return (len == 18) ? TK_BUILTIN_VA_START : TK_IDENT;
        case lex_kw_hash("__builtin_va_arg"):      return (len == 16) ? TK_BUILTIN_VA_ARG : TK_IDENT;
        case lex_kw_hash("__builtin_va_end"):      return (len == 16) ? TK_BUILTIN_VA_END : TK_IDENT;
        case lex_kw_hash("__builtin_va_copy"):     return (len == 17) ? TK_BUILTIN_VA_COPY : TK_IDENT;
        case lex_kw_hash("__builtin_offsetof"):    return (len == 18) ? TK_BUILTIN_OFFSETOF : TK_IDENT;
        case lex_kw_hash("__builtin_expect"):      return (len == 16) ? TK_BUILTIN_EXPECT : TK_IDENT;
        case lex_kw_hash("__builtin_constant_p"):  return (len == 20) ? TK_BUILTIN_CONSTANT_P : TK_IDENT;
        case lex_kw_hash("__builtin_unreachable"): return (len == 21) ? TK_BUILTIN_UNREACHABLE : TK_IDENT;
        case lex_kw_hash("__builtin_bswap16"):     return (len == 17) ? TK_BUILTIN_BSWAP16 : TK_IDENT;
        case lex_kw_hash("__builtin_bswap32"):     return (len == 17) ? TK_BUILTIN_BSWAP32 : TK_IDENT;
        case lex_kw_hash("__builtin_bswap64"):     return (len == 17) ? TK_BUILTIN_BSWAP64 : TK_IDENT;
        case lex_kw_hash("__builtin_clz"):         return (len == 13) ? TK_BUILTIN_CLZ : TK_IDENT;
        case lex_kw_hash("__builtin_clzl"):        return (len == 14) ? TK_BUILTIN_CLZLL : TK_IDENT;
        case lex_kw_hash("__builtin_clzll"):       return (len == 15) ? TK_BUILTIN_CLZLL : TK_IDENT;
        case lex_kw_hash("__builtin_ctz"):         return (len == 13) ? TK_BUILTIN_CTZ : TK_IDENT;
        case lex_kw_hash("__builtin_ctzl"):        return (len == 14) ? TK_BUILTIN_CTZLL : TK_IDENT;
        case lex_kw_hash("__builtin_ctzll"):       return (len == 15) ? TK_BUILTIN_CTZLL : TK_IDENT;
        case lex_kw_hash("__builtin_popcount"):    return (len == 18) ? TK_BUILTIN_POPCOUNT : TK_IDENT;
        case lex_kw_hash("__builtin_popcountl"):   return (len == 19) ? TK_BUILTIN_POPCOUNTLL : TK_IDENT;
        case lex_kw_hash("__builtin_popcountll"):  return (len == 20) ? TK_BUILTIN_POPCOUNTLL : TK_IDENT;
        case lex_kw_hash("__builtin_inf"):         return (len == 13) ? TK_BUILTIN_INF : TK_IDENT;
        case lex_kw_hash("__builtin_inff"):        return (len == 14) ? TK_BUILTIN_INF : TK_IDENT;
        case lex_kw_hash("__builtin_huge_val"):    return (len == 18) ? TK_BUILTIN_INF : TK_IDENT;
        case lex_kw_hash("__builtin_nan"):         return (len == 13) ? TK_BUILTIN_NAN : TK_IDENT;
        case lex_kw_hash("__builtin_nanf"):        return (len == 14) ? TK_BUILTIN_NAN : TK_IDENT;
        case lex_kw_hash("__builtin_choose_expr"): return (len == 21) ? TK_BUILTIN_CHOOSE_EXPR : TK_IDENT;
        case lex_kw_hash("__builtin_types_compatible_p"): return (len == 28) ? TK_BUILTIN_TYPES_COMPAT : TK_IDENT;
        case lex_kw_hash("__builtin_trap"):        return (len == 14) ? TK_BUILTIN_TRAP : TK_IDENT;
        case lex_kw_hash("__builtin_prefetch"):    return (len == 18) ? TK_BUILTIN_PREFETCH : TK_IDENT;
        case lex_kw_hash("__builtin_extract_return_addr"): return (len == 29) ? TK_BUILTIN_EXTRACT_RET : TK_IDENT;
        case lex_kw_hash("__builtin_ffs"):         return (len == 13) ? TK_BUILTIN_FFS : TK_IDENT;
        case lex_kw_hash("__builtin_ffsl"):        return (len == 14) ? TK_BUILTIN_FFSLL : TK_IDENT;
        case lex_kw_hash("__builtin_ffsll"):       return (len == 15) ? TK_BUILTIN_FFSLL : TK_IDENT;
        case lex_kw_hash("__builtin_object_size"): return (len == 21) ? TK_BUILTIN_OBJ_SIZE : TK_IDENT;
        case lex_kw_hash("__builtin_dynamic_object_size"): return (len == 29) ? TK_BUILTIN_OBJ_SIZE : TK_IDENT;
        case lex_kw_hash("__builtin_return_address"): return (len == 24) ? TK_BUILTIN_RET_ADDR : TK_IDENT;
        case lex_kw_hash("__builtin_frame_address"): return (len == 23) ? TK_BUILTIN_FRAME_ADDR : TK_IDENT;
        case lex_kw_hash("__builtin_memcpy"):      return (len == 16) ? TK_BUILTIN_MEMCPY : TK_IDENT;
        case lex_kw_hash("__builtin_memset"):      return (len == 16) ? TK_BUILTIN_MEMSET : TK_IDENT;
        case lex_kw_hash("__builtin_memmove"):     return (len == 17) ? TK_BUILTIN_MEMMOVE : TK_IDENT;
        case lex_kw_hash("__builtin_memcmp"):      return (len == 16) ? TK_BUILTIN_MEMCMP : TK_IDENT;
        case lex_kw_hash("__builtin_strlen"):      return (len == 16) ? TK_BUILTIN_STRLEN : TK_IDENT;
        case lex_kw_hash("__builtin_add_overflow"): return (len == 22) ? TK_BUILTIN_ADD_OVF : TK_IDENT;
        case lex_kw_hash("__builtin_sub_overflow"): return (len == 22) ? TK_BUILTIN_SUB_OVF : TK_IDENT;
        case lex_kw_hash("__builtin_mul_overflow"): return (len == 22) ? TK_BUILTIN_MUL_OVF : TK_IDENT;
        case lex_kw_hash("__builtin_alloca"):       return (len == 16) ? TK_BUILTIN_ALLOCA : TK_IDENT;
        case lex_kw_hash("__builtin_alloca_uninitialized"): return (len == 30) ? TK_BUILTIN_ALLOCA : TK_IDENT;
        case lex_kw_hash("__uint128_t"):           return (len == 11) ? TK_INT128 : TK_IDENT;
        case lex_kw_hash("__typeof_unqual__"):     return (len == 17) ? TK_TYPEOF : TK_IDENT;
        default:                                    return TK_IDENT;
    }
}

// Compile-time 3-mask 64-bit register Bloom filter for all 37 lowercase C keywords
// (rejects 92% of non-keyword identifiers in 3 register ALU ops without touching CONSTANT[2]!)
__host__ __device__ constexpr uint64_t lex_kw_bloom_mask(int shift) {
    const char* const kws[37] = {
        "typeof_unqual","auto","asm","break","case","char","const","continue","do","double",
        "default","else","enum","extern","for","float","goto","if","int","inline","long",
        "return","register","restrict","short","signed","sizeof","static","struct","switch",
        "typedef","typeof","union","unsigned","void","volatile","while"
    };
    uint64_t m = 0ULL;
    for (int i = 0; i < 37; i++) m |= (1ULL << ((lex_kw_hash(kws[i]) >> shift) & 63u));
    return m;
}

__device__ __forceinline__ TokKind classify_keyword_hash_fast(unsigned char c0, uint64_t h, uint32_t len) {
    if (c0 == '_') return classify_underscore_kw(h, len);
    if (len < 2 || len > 13 || c0 < 'a' || c0 > 'w' || !((0x007E097Fu >> (c0 - 'a')) & 1u)) return TK_IDENT;
    constexpr uint64_t BM0 = lex_kw_bloom_mask(0);
    constexpr uint64_t BM1 = lex_kw_bloom_mask(13);
    constexpr uint64_t BM2 = lex_kw_bloom_mask(27);
    if (!((BM0 >> (h & 63u)) & 1ULL) || !((BM1 >> ((h >> 13) & 63u)) & 1ULL) || !((BM2 >> ((h >> 27) & 63u)) & 1ULL)) {
        return TK_IDENT;
    }
    switch (h) {
        case lex_kw_hash("typeof_unqual"):         return (len == 13) ? TK_TYPEOF : TK_IDENT;
        case lex_kw_hash("auto"):                  return (len == 4)  ? TK_AUTO : TK_IDENT;
        case lex_kw_hash("asm"):                   return (len == 3)  ? TK_ASM : TK_IDENT;
        case lex_kw_hash("break"):                 return (len == 5)  ? TK_BREAK : TK_IDENT;
        case lex_kw_hash("case"):                  return (len == 4)  ? TK_CASE : TK_IDENT;
        case lex_kw_hash("char"):                  return (len == 4)  ? TK_CHAR_KW : TK_IDENT;
        case lex_kw_hash("const"):                 return (len == 5)  ? TK_CONST : TK_IDENT;
        case lex_kw_hash("continue"):              return (len == 8)  ? TK_CONTINUE : TK_IDENT;
        case lex_kw_hash("do"):                    return (len == 2)  ? TK_DO : TK_IDENT;
        case lex_kw_hash("double"):                return (len == 6)  ? TK_DOUBLE : TK_IDENT;
        case lex_kw_hash("default"):               return (len == 7)  ? TK_DEFAULT : TK_IDENT;
        case lex_kw_hash("else"):                  return (len == 4)  ? TK_ELSE : TK_IDENT;
        case lex_kw_hash("enum"):                  return (len == 4)  ? TK_ENUM : TK_IDENT;
        case lex_kw_hash("extern"):                return (len == 6)  ? TK_EXTERN : TK_IDENT;
        case lex_kw_hash("for"):                   return (len == 3)  ? TK_FOR : TK_IDENT;
        case lex_kw_hash("float"):                 return (len == 5)  ? TK_FLOAT_KW : TK_IDENT;
        case lex_kw_hash("goto"):                  return (len == 4)  ? TK_GOTO : TK_IDENT;
        case lex_kw_hash("if"):                    return (len == 2)  ? TK_IF : TK_IDENT;
        case lex_kw_hash("int"):                   return (len == 3)  ? TK_INT_KW : TK_IDENT;
        case lex_kw_hash("inline"):                return (len == 6)  ? TK_INLINE : TK_IDENT;
        case lex_kw_hash("long"):                  return (len == 4)  ? TK_LONG : TK_IDENT;
        case lex_kw_hash("return"):                return (len == 6)  ? TK_RETURN : TK_IDENT;
        case lex_kw_hash("register"):              return (len == 8)  ? TK_REGISTER : TK_IDENT;
        case lex_kw_hash("restrict"):              return (len == 8)  ? TK_RESTRICT : TK_IDENT;
        case lex_kw_hash("short"):                 return (len == 5)  ? TK_SHORT : TK_IDENT;
        case lex_kw_hash("signed"):                return (len == 6)  ? TK_SIGNED : TK_IDENT;
        case lex_kw_hash("sizeof"):                return (len == 6)  ? TK_SIZEOF : TK_IDENT;
        case lex_kw_hash("static"):                return (len == 6)  ? TK_STATIC : TK_IDENT;
        case lex_kw_hash("struct"):                return (len == 6)  ? TK_STRUCT : TK_IDENT;
        case lex_kw_hash("switch"):                return (len == 6)  ? TK_SWITCH : TK_IDENT;
        case lex_kw_hash("typedef"):               return (len == 7)  ? TK_TYPEDEF : TK_IDENT;
        case lex_kw_hash("typeof"):                return (len == 6)  ? TK_TYPEOF : TK_IDENT;
        case lex_kw_hash("union"):                 return (len == 5)  ? TK_UNION : TK_IDENT;
        case lex_kw_hash("unsigned"):              return (len == 8)  ? TK_UNSIGNED : TK_IDENT;
        case lex_kw_hash("void"):                  return (len == 4)  ? TK_VOID : TK_IDENT;
        case lex_kw_hash("volatile"):              return (len == 8)  ? TK_VOLATILE : TK_IDENT;
        case lex_kw_hash("while"):                 return (len == 5)  ? TK_WHILE : TK_IDENT;
        default:                                   return TK_IDENT;
    }
}

__device__ __forceinline__ TokKind classify_keyword_hash(uint64_t h, uint32_t len) {
    TokKind kw = classify_keyword_hash_fast('a', h, len);
    (void)kw;
    return TK_IDENT; // unused; kept for source compatibility
}

// ============================================================
// Literal Parsers (device helpers used by parallel classifier)
// ============================================================
// The token ABI stores binary32 as an exactly widened binary64.
constexpr uint16_t InvalidFloat=0x8000;
__device__ __noinline__ void parse_float_token(
    const char* s, uint32_t len, bool is_hex, uint64_t& out_val, uint16_t& out_flags)
{
    char suffix=s[len-1];
    bool single=suffix=='f' || suffix=='F';
    bool extended=suffix=='l' || suffix=='L';
    out_flags=single?TF_FLOAT32:extended?TF_LDOUBLE:0;
    double value;
    if (!is_hex && gpucc_fp::short_decimal(s,len-single-extended,single,value)) {
        out_val=__double_as_longlong(value);
        return;
    }
    uint64_t bits=0;
    if (!gpucc_fp::literal_bits(s,len-extended,single,bits)) {
        out_flags=InvalidFloat;
        return;
    }
    out_val=single?uint64_t(__double_as_longlong(double(__uint_as_float(unsigned(bits))))):bits;
}

__device__ __forceinline__ void parse_number_token(
    const char* s, uint32_t len, uint8_t& out_kind, uint64_t& out_val, uint16_t& out_flags)
{
    bool is_float = false;
    bool is_hex = (len >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'));
    for (uint32_t i = 0; i < len; i++) {
        char c = s[i];
        if (c == '.') { is_float = true; break; }
        if (!is_hex && (c == 'e' || c == 'E')) { is_float = true; break; }
        if (is_hex && (c == 'p' || c == 'P')) { is_float = true; break; }
    }
    if (!is_float) {
        out_kind = TK_INT;
        uint16_t fl = is_hex ? TF_HEX : 0;
        uint64_t v = 0;
        uint32_t i = 0;
        if (is_hex) {
            i = 2;
            while (i < len && is_xdigit_ch((unsigned char)s[i])) {
                char c = s[i++];
                uint64_t d = (c >= '0' && c <= '9') ? (c - '0') :
                             (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
                v = (v << 4) | d;
            }
        } else if (len >= 2 && s[0] == '0' && (s[1] == 'b' || s[1] == 'B')) {
            i = 2;
            while (i < len && (s[i] == '0' || s[i] == '1')) {
                v = (v << 1) | (s[i++] - '0');
            }
        } else if (s[0] == '0' && len > 1) {
            i = 1;
            while (i < len && s[i] >= '0' && s[i] <= '7') {
                v = (v << 3) | (s[i++] - '0');
            }
        } else {
            while (i < len && is_digit_ch((unsigned char)s[i])) {
                v = v * 10ULL + (uint64_t)(s[i++] - '0');
            }
        }
        int lcnt = 0;
        while (i < len) {
            char c = s[i++];
            if (c == 'u' || c == 'U') fl |= TF_UNSIGNED;
            else if (c == 'l' || c == 'L') lcnt++;
        }
        if (lcnt >= 2) fl |= TF_LLONG;
        else if (lcnt == 1) fl |= TF_LONG;
        out_val = v;
        out_flags = fl;
    } else {
        out_kind = TK_FLOAT;
        parse_float_token(s, len, is_hex, out_val, out_flags);
    }
}

// ============================================================
// Safe-Boundary Chunk Tokenizer (handles exact C99 maximal-munch!)
// ============================================================
// Given chunk [cstart, cend) and entry DFA state `st_in` at `cstart`:
// Every chunk `cid > 0` skips ahead from `cstart` until it reaches the FIRST
// safe split point (a byte where DFA state is S_CODE and byte is whitespace or '\0' or ';',
// EXCEPT we check cleanly: a safe boundary is right after whitespace/newline/'\0' in S_CODE!).
// Chunk `cid` then scans from its snapped start up to the snapped start of chunk `cid+1`!
// That guarantees EVERY token (even one straddling a 256-byte chunk boundary, like a 500-byte string
// or a comment or `<<=` or `1.5e-3`) is owned by EXACTLY ONE chunk with ZERO duplication or splitting!

__device__ __forceinline__ uint32_t find_chunk_safe_start(
    const char* __restrict__ src, uint32_t n, uint32_t pos, uint8_t st)
{
    if (pos == 0) return 0;
    while (pos < n) {
        unsigned char c = (unsigned char)__ldg(&src[pos]);
        uint8_t next_st = dfa_apply(dfa_char_trans(c), st);
        if (st == S_CODE && (lex_is_space(c) || c == '\0')) return pos;
        if (st == S_SLASH && (lex_is_space(c) || c == '\0')) return pos;
        if (st == S_LCOM && c == '\n') return pos;
        if (st == S_BSTAR && c == '/') return pos + 1;
        st = next_st;
        pos++;
    }
    return n;
}

// 1-thread-per-token inline classifier (called inside the coalesced write-out loop while `src` is hot in L1!)
__device__ __forceinline__ void lex_classify_and_store_one(
    const char* __restrict__ src, uint32_t gidx,
    uint8_t k, uint16_t fl, uint32_t off, uint32_t len,
    uint8_t* __restrict__ d_kind,
    uint32_t* __restrict__ d_off,
    uint32_t* __restrict__ d_len,
    uint64_t* __restrict__ d_val,
    uint16_t* __restrict__ d_flags)
{
    d_off[gidx] = off;
    d_len[gidx] = len;
    if (k == TK_IDENT) {
        const char* s = src + off;
        unsigned char c0 = (unsigned char)__ldg(&s[0]);
        uint64_t h = 14695981039346656037ULL;
        h ^= c0; h *= 1099511628211ULL;
        for (uint32_t q = 1; q < len; q++) {
            h ^= (unsigned char)__ldg(&s[q]); h *= 1099511628211ULL;
        }
        if (h == 0ULL) h = 1ULL;
        TokKind kw = classify_keyword_hash_fast(c0, h, len);
        d_kind[gidx]  = (uint8_t)kw;
        d_flags[gidx] = fl;
        if (kw == TK_IDENT) d_val[gidx] = h;
    } else if (k == TK_INT) {
        uint8_t nk = TK_INT;
        uint64_t nv = 0;
        uint16_t nf = 0;
        parse_number_token(src + off, len, nk, nv, nf);
        d_kind[gidx]  = nk;
        d_flags[gidx] = nf;
        d_val[gidx]   = nv;
    } else if (k == TK_CHAR) {
        const char* s = src + off;
        uint32_t ci = (fl & TF_WIDE) ? 2u : 1u;
        uint32_t cend = (len > 0) ? (len - 1u) : 0u;
        uint64_t ch = 0;
        while (ci < cend) {
            int cv;
            if (s[ci] == '\\') { ci++; cv = decode_escape_char(s, ci, cend); }
            else { cv = (unsigned char)s[ci++]; }
            ch = (ch << 8) | (uint64_t)(cv & 0xFF);
        }
        d_kind[gidx]  = TK_CHAR;
        d_flags[gidx] = fl;
        d_val[gidx]   = ch;
    } else {
        d_kind[gidx]  = k;
        d_flags[gidx] = fl;
    }
}

template <bool EMIT, bool SMEM_OUT = false>
__device__ __forceinline__ uint32_t tokenize_range(
    const char* __restrict__ src, uint32_t n,
    uint32_t p_start, uint32_t p_end,
    uint32_t out_base,
    uint8_t* __restrict__ d_kind,
    uint32_t* __restrict__ d_off,
    uint32_t* __restrict__ d_len,
    uint64_t* __restrict__ d_val,
    uint16_t* __restrict__ d_flags,
    uint32_t b_src_base = 0,
    uint32_t* s_ol = nullptr,
    uint16_t* s_kf = nullptr)
{
    uint32_t count = 0;
    uint32_t i = p_start;
    while (i < p_end) {
        unsigned char c = (unsigned char)__ldg(&src[i]);
        // Skip whitespace
        if (lex_is_space(c)) { i++; continue; }
        // TU separator '\0' emits TK_EOF!
        if (c == '\0') {
            if constexpr (EMIT) {
                uint32_t idx = out_base + count;
                if constexpr (SMEM_OUT) {
                    s_ol[idx] = ((i - b_src_base) << 16) | 1u;
                    s_kf[idx] = (uint16_t)TK_EOF;
                } else {
                    d_kind[idx]  = TK_EOF;
                    d_off[idx]   = i;
                    d_len[idx]   = 1;
                    d_flags[idx] = 0;
                }
            }
            count++;
            i++;
            continue;
        }
        // Comments
        if (c == '/' && i + 1 < n) {
            unsigned char c1 = (unsigned char)__ldg(&src[i + 1]);
            if (c1 == '/') {
                i += 2;
                while (i < n) { unsigned char cc = (unsigned char)__ldg(&src[i]); if (cc == '\n' || cc == '\0') break; i++; }
                continue;
            }
            if (c1 == '*') {
                i += 2;
                while (i + 1 < n) {
                    unsigned char cc = (unsigned char)__ldg(&src[i]);
                    if (cc == '\0') break;
                    if (cc == '*' && __ldg(&src[i + 1]) == '/') { i += 2; break; }
                    i++;
                }
                continue;
            }
        }
        // Preprocessor line marker '#' (skip line EXCEPT preserved `#pragma pack(...)`!)
        if (c == '#') {
            unsigned char prev = (i > 0) ? (unsigned char)__ldg(&src[i - 1]) : (unsigned char)'\0';
            if (prev == '\n' || prev == '\0') {
                uint32_t j = i + 1;
                while (j < n && (src[j] == ' ' || src[j] == '\t')) j++;
                bool is_pragma = (j + 6 <= n &&
                    src[j] == 'p' && src[j+1] == 'r' && src[j+2] == 'a' &&
                    src[j+3] == 'g' && src[j+4] == 'm' && src[j+5] == 'a' &&
                    (j + 6 == n || !lex_is_id_c((unsigned char)src[j + 6])));
                if (!is_pragma) {
                    while (i < n && src[i] != '\n' && src[i] != '\0') i++;
                    continue;
                }
            }
        }

        uint32_t tstart = i;
        uint8_t kind = TK_EOF;
        uint16_t flags = 0;

        // Wide string/char literal L"..." / L'...'
        if (c == 'L' && i + 1 < n) {
            unsigned char c1 = (unsigned char)__ldg(&src[i + 1]);
            if (c1 == '"' || c1 == '\'') {
                flags = TF_WIDE;
                i++;
                c = c1;
            }
        }

        if (c == '"') {
            kind = TK_STR;
            i++;
            while (i < n) {
                unsigned char cc = (unsigned char)__ldg(&src[i]);
                if (cc == '"' || cc == '\n' || cc == '\0') { if (cc == '"') i++; break; }
                if (cc == '\\' && i + 1 < n) i += 2;
                else i++;
            }
        } else if (c == '\'') {
            kind = TK_CHAR;
            i++;
            while (i < n) {
                unsigned char cc = (unsigned char)__ldg(&src[i]);
                if (cc == '\'' || cc == '\n' || cc == '\0') { if (cc == '\'') i++; break; }
                if (cc == '\\' && i + 1 < n) i += 2;
                else i++;
            }
        } else if (lex_is_id_s(c)) {
            kind = TK_IDENT;
            i++;
            while (i < n && lex_is_id_c((unsigned char)__ldg(&src[i]))) i++;
        } else if (lex_is_digit(c) || (c == '.' && i + 1 < n && lex_is_digit((unsigned char)__ldg(&src[i + 1])))) {
            kind = TK_INT;
            unsigned char c1 = (i + 1 < n) ? (unsigned char)__ldg(&src[i + 1]) : 0;
            bool hex = (c == '0' && (c1 == 'x' || c1 == 'X'));
            i++;
            while (i < n) {
                unsigned char nc = (unsigned char)__ldg(&src[i]);
                if (lex_is_id_c(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        i++;
                        if (i < n) {
                            unsigned char sc = (unsigned char)__ldg(&src[i]);
                            if (sc == '+' || sc == '-') i++;
                        }
                        continue;
                    }
                    i++;
                } else {
                    break;
                }
            }
        } else {
            // Punctuators / Operators (C99 maximal munch) — lazy c2/c3 load only for multi-char starters!
            i++;
            switch (c) {
                case '(': kind = TK_LPAREN; break;
                case ')': kind = TK_RPAREN; break;
                case '[': kind = TK_LBRACK; break;
                case ']': kind = TK_RBRACK; break;
                case '{': kind = TK_LBRACE; break;
                case '}': kind = TK_RBRACE; break;
                case ';': kind = TK_SEMI; break;
                case ',': kind = TK_COMMA; break;
                case '?': kind = TK_QUEST; break;
                case ':': kind = TK_COLON; break;
                case '~': kind = TK_TILDE; break;
                default: {
                    unsigned char c2 = (i < n) ? (unsigned char)__ldg(&src[i]) : 0;
                    switch (c) {
                        case '.':
                            if (c2 == '.' && i + 1 < n && __ldg(&src[i + 1]) == '.') { kind = TK_ELLIPSIS; i += 2; }
                            else kind = TK_DOT;
                            break;
                        case '-':
                            if (c2 == '>') { kind = TK_ARROW; i++; }
                            else if (c2 == '-') { kind = TK_DEC; i++; }
                            else if (c2 == '=') { kind = TK_SUB_ASSIGN; i++; }
                            else kind = TK_MINUS;
                            break;
                        case '+':
                            if (c2 == '+') { kind = TK_INC; i++; }
                            else if (c2 == '=') { kind = TK_ADD_ASSIGN; i++; }
                            else kind = TK_PLUS;
                            break;
                        case '*':
                            if (c2 == '=') { kind = TK_MUL_ASSIGN; i++; }
                            else kind = TK_STAR;
                            break;
                        case '/':
                            if (c2 == '=') { kind = TK_DIV_ASSIGN; i++; }
                            else kind = TK_SLASH;
                            break;
                        case '%':
                            if (c2 == '=') { kind = TK_MOD_ASSIGN; i++; }
                            else kind = TK_PERCENT;
                            break;
                        case '&':
                            if (c2 == '&') { kind = TK_LAND; i++; }
                            else if (c2 == '=') { kind = TK_AND_ASSIGN; i++; }
                            else kind = TK_AMP;
                            break;
                        case '|':
                            if (c2 == '|') { kind = TK_LOR; i++; }
                            else if (c2 == '=') { kind = TK_OR_ASSIGN; i++; }
                            else kind = TK_PIPE;
                            break;
                        case '^':
                            if (c2 == '=') { kind = TK_XOR_ASSIGN; i++; }
                            else kind = TK_CARET;
                            break;
                        case '!':
                            if (c2 == '=') { kind = TK_NE; i++; }
                            else kind = TK_BANG;
                            break;
                        case '=':
                            if (c2 == '=') { kind = TK_EQ; i++; }
                            else kind = TK_ASSIGN;
                            break;
                        case '<':
                            if (c2 == '<') {
                                if (i + 1 < n && __ldg(&src[i + 1]) == '=') { kind = TK_SHL_ASSIGN; i += 2; }
                                else { kind = TK_SHL; i++; }
                            } else if (c2 == '=') { kind = TK_LE; i++; }
                            else kind = TK_LT;
                            break;
                        case '>':
                            if (c2 == '>') {
                                if (i + 1 < n && __ldg(&src[i + 1]) == '=') { kind = TK_SHR_ASSIGN; i += 2; }
                                else { kind = TK_SHR; i++; }
                            } else if (c2 == '=') { kind = TK_GE; i++; }
                            else kind = TK_GT;
                            break;
                        case '#':
                            if (c2 == '#') { kind = TK_HASHHASH; i++; }
                            else kind = TK_HASH;
                            break;
                        default:
                            continue; // ignore stray byte
                    }
                    break;
                }
            }
        }

        if constexpr (EMIT) {
            uint32_t idx = out_base + count;
            if constexpr (SMEM_OUT) {
                s_ol[idx] = ((tstart - b_src_base) << 16) | ((i - tstart) & 0xFFFFu);
                s_kf[idx] = (uint16_t)kind | (uint16_t)(flags << 8);
            } else {
                d_kind[idx]  = kind;
                d_off[idx]   = tstart;
                d_len[idx]   = i - tstart;
                d_flags[idx] = flags;
            }
        }
        count++;
    }
    return count;
}

// Pass 1a: 256-thread/block (48 warps/SM, ZERO SMEM, ZERO __syncthreads()!)
__global__ void k_lex_find_starts(
    const char* __restrict__ src, uint32_t n,
    const uint64_t* __restrict__ chunk_prefix,
    uint32_t* __restrict__ chunk_starts,
    uint32_t num_chunks)
{
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_chunks) return;
    if (cid == 0) { chunk_starts[0] = 0; return; }
    uint8_t entry_st = dfa_apply(chunk_prefix[cid], S_CODE);
    chunk_starts[cid] = find_chunk_safe_start(src, n, cid * LEX_CHUNK, entry_st);
}

// Pass 1b: Dedicated ultra-lean token counter (48 warps/SM, ZERO SMEM, ZERO kind/flags/switch!)
__global__ void k_lex_count_chunks(
    const char* __restrict__ src, uint32_t n,
    const uint32_t* __restrict__ chunk_starts,
    uint32_t* __restrict__ chunk_counts,
    uint32_t num_chunks)
{
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_chunks) return;
    uint32_t s = chunk_starts[cid];
    uint32_t e = (cid + 1 < num_chunks) ? chunk_starts[cid + 1] : n;
    if (s >= e) { chunk_counts[cid] = 0; return; }

    uint32_t count = 0;
    uint32_t i = s;
    while (i < e) {
        unsigned char c = (unsigned char)__ldg(&src[i]);
        if (lex_is_space(c)) { i++; continue; }
        if (lex_is_id_s(c)) {
            if (c == 'L' && i + 1 < n) {
                unsigned char c1 = (unsigned char)__ldg(&src[i + 1]);
                if (c1 == '"' || c1 == '\'') {
                    i += 2;
                    while (i < n) {
                        unsigned char cc = (unsigned char)__ldg(&src[i]);
                        if (cc == c1 || cc == '\n' || cc == '\0') { if (cc == c1) i++; break; }
                        i += (cc == '\\' && i + 1 < n) ? 2u : 1u;
                    }
                    count++; continue;
                }
            }
            i++;
            while (i < n && lex_is_id_c((unsigned char)__ldg(&src[i]))) i++;
            count++; continue;
        }
        // 1-char punctuators: ( ) , ; : ? [ ] { } ~
        if (c == '(' || c == ')' || c == ',' || c == ';' || c == '{' || c == '}' ||
            c == '[' || c == ']' || c == ':' || c == '?' || c == '~' || c == '\0') {
            i++; count++; continue;
        }
        if (lex_is_digit(c) || (c == '.' && i + 1 < n && lex_is_digit((unsigned char)__ldg(&src[i + 1])))) {
            unsigned char c1 = (i + 1 < n) ? (unsigned char)__ldg(&src[i + 1]) : 0;
            bool hex = (c == '0' && (c1 == 'x' || c1 == 'X'));
            i++;
            while (i < n) {
                unsigned char nc = (unsigned char)__ldg(&src[i]);
                if (lex_is_id_c(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        i++;
                        if (i < n) { unsigned char sc = (unsigned char)__ldg(&src[i]); if (sc == '+' || sc == '-') i++; }
                        continue;
                    }
                    i++;
                } else break;
            }
            count++; continue;
        }
        if (c == '"' || c == '\'') {
            i++;
            while (i < n) {
                unsigned char cc = (unsigned char)__ldg(&src[i]);
                if (cc == c || cc == '\n' || cc == '\0') { if (cc == c) i++; break; }
                i += (cc == '\\' && i + 1 < n) ? 2u : 1u;
            }
            count++; continue;
        }
        if (c == '/' && i + 1 < n) {
            unsigned char c1 = (unsigned char)__ldg(&src[i + 1]);
            if (c1 == '/') {
                i += 2;
                while (i < n) { unsigned char cc = (unsigned char)__ldg(&src[i]); if (cc == '\n' || cc == '\0') break; i++; }
                continue;
            }
            if (c1 == '*') {
                i += 2;
                while (i + 1 < n) {
                    unsigned char cc = (unsigned char)__ldg(&src[i]);
                    if (cc == '\0') break;
                    if (cc == '*' && __ldg(&src[i + 1]) == '/') { i += 2; break; }
                    i++;
                }
                continue;
            }
        }
        if (c == '#') {
            unsigned char prev = (i > 0) ? (unsigned char)__ldg(&src[i - 1]) : (unsigned char)'\0';
            if (prev == '\n' || prev == '\0') {
                uint32_t j = i + 1;
                while (j < n && (src[j] == ' ' || src[j] == '\t')) j++;
                bool is_pragma = (j + 6 <= n &&
                    src[j] == 'p' && src[j+1] == 'r' && src[j+2] == 'a' &&
                    src[j+3] == 'g' && src[j+4] == 'm' && src[j+5] == 'a' &&
                    (j + 6 == n || !lex_is_id_c((unsigned char)src[j + 6])));
                if (!is_pragma) {
                    while (i < n && src[i] != '\n' && src[i] != '\0') i++;
                    continue;
                }
            }
        }
        // Remaining multi-char operators (. - + * / % & | ^ ! = < > #)
        i++;
        unsigned char c2 = (i < n) ? (unsigned char)__ldg(&src[i]) : 0;
        if (c == '.') { if (c2 == '.' && i + 1 < n && __ldg(&src[i + 1]) == '.') i += 2; count++; }
        else if (c == '-') { if (c2 == '>' || c2 == '-' || c2 == '=') i++; count++; }
        else if (c == '+') { if (c2 == '+' || c2 == '=') i++; count++; }
        else if (c == '*' || c == '/' || c == '%' || c == '^' || c == '!' || c == '=') { if (c2 == '=') i++; count++; }
        else if (c == '&' || c == '|') { if (c2 == c || c2 == '=') i++; count++; }
        else if (c == '<' || c == '>') {
            if (c2 == c) { i += (i + 1 < n && __ldg(&src[i + 1]) == '=') ? 2u : 1u; }
            else if (c2 == '=') i++;
            count++;
        } else if (c == '#') { if (c2 == '#') i++; count++; }
        // else stray byte ignored (no count++)
    }
    chunk_counts[cid] = count;
}

// Pass 2: Lean SMEM-coalesced emit (20+ warps/SM at 100KB SMEM, ~22 regs, 0 stack!)
__global__ void k_lex_emit_chunks(
    const char* __restrict__ src, uint32_t n,
    const uint32_t* __restrict__ chunk_starts,
    const uint32_t* __restrict__ chunk_offsets,
    uint32_t num_chunks,
    uint8_t* __restrict__ d_kind,
    uint32_t* __restrict__ d_off,
    uint32_t* __restrict__ d_len,
    uint16_t* __restrict__ d_flags)
{
    __shared__ uint32_t s_ol[LEX_SMEM_TOKS];
    __shared__ uint16_t s_kf[LEX_SMEM_TOKS];

    uint32_t cid0    = blockIdx.x * LEX_BLOCK;
    uint32_t cid_end = cid0 + LEX_BLOCK;
    if (cid_end > num_chunks) cid_end = num_chunks;
    if (cid0 >= num_chunks) return;

    uint32_t b_base_src = chunk_starts[cid0];
    uint32_t b_end_src  = (cid_end < num_chunks) ? chunk_starts[cid_end] : n;
    uint32_t b_base_tok = chunk_offsets[cid0];
    uint32_t b_toks     = chunk_offsets[cid_end] - b_base_tok;
    if (b_toks == 0) return;

    uint32_t cid = cid0 + threadIdx.x;
    bool use_smem_out = (b_toks <= LEX_SMEM_TOKS && b_end_src >= b_base_src && (b_end_src - b_base_src) < 65000u);

    if (use_smem_out) {
        if (cid < cid_end) {
            uint32_t s = chunk_starts[cid];
            uint32_t e = (cid + 1 < num_chunks) ? chunk_starts[cid + 1] : n;
            if (s < e) {
                uint32_t lbase = chunk_offsets[cid] - b_base_tok;
                tokenize_range<true, true>(
                    src, n, s, e, lbase,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    b_base_src, s_ol, s_kf);
            }
        }
        __syncthreads();
        for (uint32_t t = threadIdx.x; t < b_toks; t += LEX_BLOCK) {
            uint32_t gidx = b_base_tok + t;
            uint32_t ol   = s_ol[t];
            uint16_t kf   = s_kf[t];
            d_kind[gidx]  = (uint8_t)(kf & 0xFFu);
            d_flags[gidx] = (kf >> 8);
            d_off[gidx]   = b_base_src + (ol >> 16);
            d_len[gidx]   = ol & 0xFFFFu;
        }
    } else {
        if (cid < cid_end) {
            uint32_t s = chunk_starts[cid];
            uint32_t e = (cid + 1 < num_chunks) ? chunk_starts[cid + 1] : n;
            if (s < e) {
                tokenize_range<true, false>(src, n, s, e, chunk_offsets[cid], d_kind, d_off, d_len, nullptr, d_flags);
            }
        }
    }
}

// Pass 3: 48-warp/SM parallel classifier (skips 57% non-ident/int/char BEFORE reading d_off/d_len,
// 1-cycle single-digit int fast path, 1-cycle first-char keyword bitmask + conditional d_kind write!)
__global__ void k_lex_classify_tokens(
    const char* __restrict__ src,
    uint8_t* __restrict__ d_kind,
    const uint32_t* __restrict__ d_off,
    const uint32_t* __restrict__ d_len,
    uint64_t* __restrict__ d_val,
    uint16_t* __restrict__ d_flags,
    uint32_t total_tokens, uint32_t* first_invalid)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_tokens) return;

    uint8_t k = d_kind[tid];
    if (k != TK_IDENT && k != TK_INT && k != TK_CHAR) return;

    uint32_t off = d_off[tid];
    uint32_t len = d_len[tid];
    const char* s = src + off;

    if (k == TK_IDENT) {
        unsigned char c0 = (unsigned char)__ldg(&s[0]);
        uint64_t h = 14695981039346656037ULL;
        h ^= c0; h *= 1099511628211ULL;
        for (uint32_t q = 1; q < len; q++) {
            h ^= (unsigned char)__ldg(&s[q]); h *= 1099511628211ULL;
        }
        if (h == 0ULL) h = 1ULL;
        TokKind kw = classify_keyword_hash_fast(c0, h, len);
        if (kw != TK_IDENT) {
            d_kind[tid] = (uint8_t)kw;
        } else {
            d_val[tid] = h;
        }
    } else if (k == TK_INT) {
        if (len == 1u) {
            d_val[tid] = (uint64_t)((unsigned char)__ldg(&s[0]) - (unsigned char)'0');
            return;
        }
        uint8_t nk = TK_INT;
        uint64_t nv = 0;
        uint16_t nf = 0;
        parse_number_token(s, len, nk, nv, nf);
        if (nf==InvalidFloat) atomicMin(first_invalid,off);
        if (nk != TK_INT) d_kind[tid] = nk;
        d_val[tid] = nv;
        if (nf != 0) d_flags[tid] = nf;
    } else {
        uint32_t i = (d_flags[tid] & TF_WIDE) ? 2u : 1u;
        uint32_t end = (len > 0) ? (len - 1u) : 0u;
        uint64_t ch = 0;
        while (i < end) {
            int c;
            if (s[i] == '\\') { i++; c = decode_escape_char(s, i, end); }
            else { c = (unsigned char)s[i++]; }
            ch = (ch << 8) | (uint64_t)(c & 0xFF);
        }
        d_val[tid] = ch;
    }
}

struct LexDevBuf {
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

struct GpuLexCache {
    LexDevBuf chunk_trans, chunk_prefix, chunk_starts, chunk_counts, chunk_offsets, cub_tmp;
    cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    void init_events() {
        if (!e0) {
            CUDA_CHECK(cudaEventCreate(&e0));
            cudaFuncSetAttribute(k_dfa_chunk_reduce, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            gpu_prefer_max_l1(k_lex_find_starts);
            gpu_prefer_max_l1(k_lex_count_chunks);
            gpu_prefer_max_l1(k_lex_classify_tokens);
            // 9.2KB SMEM -> 100KB SMEM carveout gives 10 blocks/SM * 4 warps = 40 warps/SM!
            cudaFuncSetAttribute(k_lex_emit_chunks, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        if (!e1) CUDA_CHECK(cudaEventCreate(&e1));
        if (!e2) CUDA_CHECK(cudaEventCreate(&e2));
    }
    void release_all() {
        chunk_trans.release(); chunk_prefix.release(); chunk_starts.release();
        chunk_counts.release(); chunk_offsets.release(); cub_tmp.release();
        if (e0) { cudaEventDestroy(e0); e0 = nullptr; }
        if (e1) { cudaEventDestroy(e1); e1 = nullptr; }
        if (e2) { cudaEventDestroy(e2); e2 = nullptr; }
    }
};
static GpuLexCache g_lex_cache;
inline void lex_release_cache() { g_lex_cache.release_all(); }

// Host wrapper for Data-Parallel GPU Lexer (returns timing in ms)
inline bool run_gpu_data_parallel_lexer(
    TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    double& out_dfa_ms, double& out_tok_ms)
{
    GpuLexCache& L = g_lex_cache;
    L.init_events();

    uint32_t n = ts.src_size;
    uint32_t num_chunks = (n + LEX_CHUNK - 1) / LEX_CHUNK;
    if (num_chunks == 0) num_chunks = 1;

    uint64_t* d_chunk_trans   = L.chunk_trans.ensure<uint64_t>(num_chunks);
    uint64_t* d_chunk_prefix  = L.chunk_prefix.ensure<uint64_t>(num_chunks);
    uint32_t* d_chunk_starts  = L.chunk_starts.ensure<uint32_t>(num_chunks);
    uint32_t* d_chunk_counts  = L.chunk_counts.ensure<uint32_t>(num_chunks + 1);
    uint32_t* d_chunk_offsets = L.chunk_offsets.ensure<uint32_t>(num_chunks + 1);

    // Query CUB temp storage sizes
    size_t temp_bytes_dfa = 0, temp_bytes_sum = 0;
    DfaComposeOp compose_op;
    CUDA_CHECK(cub::DeviceScan::ExclusiveScan(nullptr, temp_bytes_dfa, d_chunk_trans, d_chunk_prefix, compose_op, DFA_IDENTITY, num_chunks));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes_sum, d_chunk_counts, d_chunk_offsets, num_chunks + 1));
    size_t temp_bytes = (temp_bytes_dfa > temp_bytes_sum) ? temp_bytes_dfa : temp_bytes_sum;
    void* d_temp = L.cub_tmp.ensure<uint8_t>(temp_bytes + 16);

    uint32_t grid  = (num_chunks + 255) / 256;
    uint32_t bgrid = (num_chunks + LEX_BLOCK - 1) / LEX_BLOCK;

    CUDA_CHECK(cudaEventRecord(L.e0));
    // Stage 2a: Bank-conflict-free 4B-unpack 32B DFA Monoid Prefix Scan -> 48-warp safe-starts!
    k_dfa_chunk_reduce<<<bgrid, LEX_BLOCK>>>(ts.d_src, n, d_chunk_trans, num_chunks);
    CUDA_CHECK(cub::DeviceScan::ExclusiveScan(d_temp, temp_bytes_dfa, d_chunk_trans, d_chunk_prefix, compose_op, DFA_IDENTITY, num_chunks));
    k_lex_find_starts<<<grid, 256>>>(ts.d_src, n, d_chunk_prefix, d_chunk_starts, num_chunks);
    CUDA_CHECK(cudaEventRecord(L.e1));

    bool tr_lex = (getenv("GPUCC_TRACE") != nullptr);
    cudaEvent_t el_c = nullptr, el_s = nullptr, el_e = nullptr;
    if (tr_lex) { cudaEventCreate(&el_c); cudaEventCreate(&el_s); cudaEventCreate(&el_e); }

    // Stage 2b: Parallel Chunk Count -> Prefix Sum -> SMEM-Coalesced Emit -> Early-Exit 48-Warp Classifier
    k_lex_count_chunks<<<grid, 256>>>(ts.d_src, n, d_chunk_starts, d_chunk_counts, num_chunks);
    if (tr_lex) cudaEventRecord(el_c);
    CUDA_CHECK(cudaMemset(d_chunk_counts + num_chunks, 0, sizeof(uint32_t)));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes_sum, d_chunk_counts, d_chunk_offsets, num_chunks + 1));
    if (tr_lex) cudaEventRecord(el_s);

    uint32_t total_tokens = 0;
    CUDA_CHECK(cudaMemcpy(&total_tokens, d_chunk_offsets + num_chunks, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    ts.total_tokens = total_tokens;

    if (total_tokens > ts.cap_tokens) {
        if (ts.d_kind) cudaFree(ts.d_kind);
        if (ts.d_off) cudaFree(ts.d_off);
        if (ts.d_len) cudaFree(ts.d_len);
        if (ts.d_val) cudaFree(ts.d_val);
        if (ts.d_flags) cudaFree(ts.d_flags);
        if (ts.d_match) cudaFree(ts.d_match);
        if (ts.d_depth) cudaFree(ts.d_depth);
        if (ts.d_line) cudaFree(ts.d_line);
        // Allocate 12.5% headroom so subsequent waves NEVER reallocate TokenStreamSoA!
        ts.cap_tokens = total_tokens + (total_tokens >> 3) + 65536u;
        CUDA_CHECK(cudaMalloc(&ts.d_kind,  sizeof(uint8_t)  * ts.cap_tokens));
        CUDA_CHECK(cudaMalloc(&ts.d_off,   sizeof(uint32_t) * ts.cap_tokens));
        CUDA_CHECK(cudaMalloc(&ts.d_len,   sizeof(uint32_t) * ts.cap_tokens));
        CUDA_CHECK(cudaMalloc(&ts.d_val,   sizeof(uint64_t) * ts.cap_tokens));
        CUDA_CHECK(cudaMalloc(&ts.d_flags, sizeof(uint16_t) * ts.cap_tokens));
        CUDA_CHECK(cudaMalloc(&ts.d_match, sizeof(uint32_t) * ts.cap_tokens));
        CUDA_CHECK(cudaMalloc(&ts.d_depth, sizeof(int32_t)  * ts.cap_tokens));
        ts.d_line = nullptr; // unused (saves ~400MB/wave on Linux!)
    }

    if (total_tokens > 0) {
        k_lex_emit_chunks<<<bgrid, LEX_BLOCK>>>(ts.d_src, n, d_chunk_starts, d_chunk_offsets, num_chunks,
                                                ts.d_kind, ts.d_off, ts.d_len, ts.d_flags);
        if (tr_lex) cudaEventRecord(el_e);
        uint32_t tgrid = (total_tokens + 255) / 256;
        // Chunk counts are dead after the scan. Reuse one word for the
        // earliest malformed literal, without a second token traversal.
        CUDA_CHECK(cudaMemsetAsync(d_chunk_counts,0xff,sizeof(uint32_t)));
        k_lex_classify_tokens<<<tgrid, 256>>>(ts.d_src, ts.d_kind, ts.d_off, ts.d_len, ts.d_val, ts.d_flags, total_tokens, d_chunk_counts);
    } else if (tr_lex) {
        cudaEventRecord(el_e);
    }
    CUDA_CHECK(cudaEventRecord(L.e2));
    CUDA_CHECK(cudaEventSynchronize(L.e2));

    float ms1 = 0, ms2 = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms1, L.e0, L.e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms2, L.e1, L.e2));
    if (tr_lex) {
        float mc = 0, ms = 0, me = 0, mcl = 0;
        cudaEventElapsedTime(&mc, L.e1, el_c);
        cudaEventElapsedTime(&ms, el_c, el_s);
        cudaEventElapsedTime(&me, el_s, el_e);
        cudaEventElapsedTime(&mcl, el_e, L.e2);
        fprintf(stderr, "[TRACE-LEX] dfa=%.2fms | cnt=%.2fms | scan=%.2fms | emit=%.2fms | cls=%.2fms (chunks=%u toks=%u)\n",
                ms1, mc, ms, me, mcl, num_chunks, total_tokens);
        fflush(stderr);
        cudaEventDestroy(el_c); cudaEventDestroy(el_s); cudaEventDestroy(el_e);
    }
    out_dfa_ms = ms1;
    out_tok_ms = ms2;
    if (total_tokens) {
        uint32_t invalid;
        CUDA_CHECK(cudaMemcpy(&invalid,d_chunk_counts,sizeof(invalid),cudaMemcpyDeviceToHost));
        if (invalid!=UINT32_MAX) {
            fprintf(stderr,"gpucc: invalid floating literal at preprocessed byte %u\n",invalid);
            return false;
        }
    }
    return true;
}
