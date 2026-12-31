#pragma once
#include "common.cuh"
#include "gpu_literal.cuh"

// CUDA subset. The first pass indexes complete definitions; the
// second pass gives each function an independent register file and text slice.
namespace gpucc_ptx {
constexpr unsigned MaxFunctions = PtxEntries::Capacity, MaxArgs = 16, MaxVars = 64;
static_assert(MaxFunctions<=64);
constexpr unsigned SliceBytes = 65536, MaxRegisters = 512;
enum Type : unsigned char { Void, Int, UInt, Float, Double, Stream, Dim, I64, U64, U8, U16, Half, BFloat, Float4, Int4, UInt4, Float2, Int2, UInt2, I8 };
__device__ inline bool vector4(Type t) { return t==Float4 || t==Int4 || t==UInt4; }
__device__ inline bool vector2(Type t) { return t==Float2 || t==Int2 || t==UInt2; }
__device__ inline bool vectorN(Type t) { return vector4(t) || vector2(t); }
__device__ inline unsigned vecLanes(Type t) { return vector4(t)?4u:vector2(t)?2u:1u; }
__device__ inline bool wide(Type t) { return t==I64 || t==U64 || t==Double; }
__device__ inline bool floating(Type t) { return t==Float || t==Double; }
__device__ inline unsigned width(Type t) { return vector4(t)?16:(wide(t) || vector2(t))?8:(t==U8 || t==I8)?1:t>=U16?2:4; }
enum Space : unsigned char { Scalar, Global, Shared, Local, SharedScalar, WordPair, PackedHalves };
enum Role : unsigned char { Kernel, Helper, Launcher };

struct Decl {
    unsigned name;
    Type type;
    Space space;
    bool readonly, isVolatile, defaultZero;
};
struct Function {
    unsigned name, begin, end, argc, templateParam, templateArg, threads;
    Role role;
    bool forceInline;
    Type result;
    unsigned dynamic; // minimum bytes and alignment
    Decl args[MaxArgs];
};
struct Error { unsigned at; char why[96]; };
struct Module {
    Function functions[MaxFunctions];
    unsigned count, kernels, sm, parallelSignatures;
    bool externalMath, strict, nvccLiterals, contract;
    unsigned intrinsics[16], nintrinsics;
    unsigned entryStart[MaxFunctions], duplicateEntry, shuffleAdapters[16], nadapters;
    unsigned constants[MaxVars], scopeEnd[MaxVars], nconstants;
    unsigned namespaceBraces[128], namespaceCount;
    bool namedExtraction;
    Error error;
};
struct Job { unsigned tu, fn; };
// Each emitter owns its dependency bits, including calls from inlined helpers.
enum MathImport : unsigned { Exp64, TanhF, LogF, Log1pF, FastExpF, ExpF, RsqrtF, ImportCount };
static_assert(ImportCount <= 32);
__host__ __device__ inline const char* mathName(MathImport fn) {
    switch (fn) {
    case Exp64: return "exp";
    case TanhF: return "tanhf";
    case LogF: return "logf";
    case Log1pF: return "log1pf";
    case FastExpF: return "fast_expf";
    case ExpF: return "expf";
    case RsqrtF: return "rsqrtf";
    default: return "";
    }
}
struct Slice { unsigned size, ptxBytes, offset, imports; Error error; };
struct Cursor {
    TokenStreamSoA ts;
    Error* error;
    unsigned pos, end;

    __device__ bool ok() const { return !error->why[0]; }
    __device__ void fail(const char* reason) {
        if (!ok()) return;
        error->at = pos;
        unsigned i = 0;
        for (; i+1 < sizeof(error->why) && reason[i]; ++i) error->why[i] = reason[i];
        error->why[i] = 0;
    }
    __device__ unsigned kind() const { return pos < end ? ts.d_kind[pos] : unsigned(TK_EOF); }
    __device__ bool take(unsigned k) {
        if (kind() != k) return false;
        ++pos;
        return true;
    }
    __device__ void require(unsigned k, const char* why) {
        if (!take(k)) fail(why);
    }
    __device__ bool word(unsigned i, const char* text) const {
        if (i >= ts.total_tokens) return false;
        unsigned n = ts.d_len[i];
        const char* p = ts.d_src + ts.d_off[i];
        for (unsigned j=0; j<n; ++j) if (!text[j] || p[j]!=text[j]) return false;
        return !text[n];
    }
    __device__ bool match(const char* text) {
        if (pos >= end || !word(pos,text)) return false;
        ++pos;
        return true;
    }
    __device__ bool same(unsigned a, unsigned b) const {
        if (ts.d_len[a]!=ts.d_len[b]) return false;
        for (unsigned j=0; j<ts.d_len[a]; ++j)
            if (ts.d_src[ts.d_off[a]+j]!=ts.d_src[ts.d_off[b]+j]) return false;
        return true;
    }
    __device__ unsigned identifier() {
        if (!take(TK_IDENT)) { fail("expected an identifier"); return 0; }
        return pos-1;
    }
    __device__ Type type() {
        if (match("float4")) return Float4;
        if (match("int4")) return Int4;
        if (match("uint4")) return UInt4;
        if (match("float2")) return Float2;
        if (match("int2")) return Int2;
        if (match("uint2")) return UInt2;
        if (take(TK_LONG)) {
            require(TK_LONG,"expected long long");
            take(TK_INT_KW);
            return I64;
        }
        if (match("std")) {
            require(TK_COLON,"expected std::size_t");
            require(TK_COLON,"expected std::size_t");
            if (match("int64_t")) return I64;
            if (!match("size_t") && !match("uint64_t")) fail("expected 64-bit integer type");
            return U64;
        }
        if (match("size_t") || match("uint64_t")) return U64;
        if (match("int32_t")) return Int;
        if (match("__half")) return Half;
        if (match("__nv_bfloat16")) return BFloat;
        if (match("int64_t")) return I64;
        if (match("uint8_t")) return U8;
        if (match("uint16_t")) return U16;
        if (match("uint32_t")) return UInt;
        if (take(TK_UNSIGNED)) {
            bool isWide=take(TK_LONG);
            if (isWide) require(TK_LONG,"expected unsigned long long");
            take(TK_INT_KW);
            return isWide?U64:UInt;
        }
        if (take(TK_INT_KW)) return Int;
        if (take(TK_FLOAT_KW)) return Float;
        if (take(TK_DOUBLE)) return Double;
        if (take(TK_VOID)) return Void;
        fail("expected int, unsigned, float or void");
        return Void;
    }
    __device__ void qualifiers(bool& readonly, bool& isVolatile) {
        while (ok()) {
            if (take(TK_CONST)) readonly=true;
            else if (take(TK_VOLATILE)) isVolatile=true;
            else break;
        }
    }
    __device__ Decl parameter() {
        Decl d{};
        qualifiers(d.readonly,d.isVolatile);
        d.type = (match("cudaStream_t") || match("CUstream")) ? Stream : match("dim3") ? Dim : type();
        qualifiers(d.readonly,d.isVolatile);
        if (take(TK_STAR)) {
            d.space = Global;
            if (!take(TK_RESTRICT)) match("__restrict__");
        }
        d.name = identifier();
        if (d.isVolatile && d.space!=Global) fail("volatile requires a global pointer");
        if (d.type == Void) fail("void parameters are unsupported");
        return d;
    }
    __device__ void signature(Function& f) {
        if (take(TK_EXTERN) && !match("\"C\"")) fail("expected extern C linkage");
        take(TK_STATIC);
        if (match("__global__")) f.role = Kernel;
        else if (match("__device__")) f.role = Helper;
        else f.role = Launcher;
        if (!take(TK_INLINE)) f.forceInline=match("__forceinline__");
        f.result = type();
        if (f.result>=U8 && f.result!=U16) fail("unsupported device return width");
        if (f.role!=Helper && f.result!=Void)
            fail("kernels and host wrappers return void");
        if (match("__launch_bounds__")) {
            require(TK_LPAREN,"expected launch bounds");
            if (kind()!=TK_INT || !ts.d_val[pos] || ts.d_val[pos]>1024) { fail("invalid thread bound"); return; }
            f.threads=unsigned(ts.d_val[pos++]);
            require(TK_RPAREN,"expected a single thread bound");
        }
        f.name = identifier();
        require(TK_LPAREN,"expected parameter list");
        if (take(TK_VOID)) require(TK_RPAREN,"expected ')' after void");
        else if (!take(TK_RPAREN)) {
            do {
                if (f.argc == MaxArgs) { fail("too many parameters"); return; }
                Decl d = parameter();
                if (!ok()) return;
                if (take(TK_ASSIGN)) {
                    if (f.role!=Kernel) { fail("defaults require a kernel parameter"); return; }
                    if (d.space==Global && match("nullptr")) d.defaultZero=true;
                    else if (kind()==TK_INT && ts.d_val[pos]==0) { ++pos; d.defaultZero=true; }
                    else { fail("expected zero or pointer nullptr default"); return; }
                } else if (f.argc && f.args[f.argc-1].defaultZero) {
                    fail("missing trailing kernel default"); return;
                }
                // Helper call sites narrow scalar bits before the b32 register ABI.
                bool bitsArg=f.role==Helper && d.type==U16 && d.space==Scalar;
                if ((d.type>=U8 && !bitsArg && (f.role!=Kernel || d.space==Scalar)) ||
                    (d.type>=I64 && f.role==Launcher && d.space==Scalar))
                    fail("unsupported extended parameter type");
                if (d.type==Dim && (f.role!=Launcher || d.space!=Scalar)) fail("expected host dim3 parameter");
                if (d.type==Stream && (f.role!=Launcher || d.space!=Scalar)) fail("expected host stream handle");
                for (unsigned i=0;i<f.argc;++i)
                    if (same(f.args[i].name,d.name)) fail("duplicate parameter");
                f.args[f.argc++] = d;
            } while (ok() && take(TK_COMMA));
            require(TK_RPAREN,"expected ')' after parameters");
        }
        if (!ok()) return;
        require(TK_LBRACE,"expected a function definition");
        if (!ok()) return;
        f.begin = pos;
        f.end = ts.d_match[pos-1];
        if (f.end < pos || f.end >= end) { fail("unmatched function brace"); return; }
        pos = f.end + 1;
    }
};

// Full host headers can contain hundreds of thousands of tokens. Scan
// them in parallel, then parse only selected signatures in CLI order.
static __global__ void locate_entries(TokenStreamSoA ts, const TuDesc* tus, Module* m,
                                      const __grid_constant__ PtxEntries common, const PtxEntries* selections) {
    const auto& entries=selections?selections[blockIdx.y]:common;
    if (!entries.count) return;
    m+=blockIdx.y;
    const auto& tu=tus[blockIdx.y];
    ts.total_tokens=tu.tok_start+tu.tok_count;
    Cursor c{ts,&m->error,tu.tok_start,ts.total_tokens};
    for (unsigned offset=blockIdx.x*blockDim.x+threadIdx.x; offset<tu.tok_count;
         offset+=gridDim.x*blockDim.x) {
        unsigned i=tu.tok_start+offset;
        if (ts.d_len[i]==9 && c.word(i,"namespace")) {
            unsigned j=i+1;
            if (j<c.end && ts.d_kind[j]==TK_IDENT) {
                ++j;
                while (j+2<c.end && ts.d_kind[j]==TK_COLON && ts.d_kind[j+1]==TK_COLON &&
                       ts.d_kind[j+2]==TK_IDENT) j+=3;
            }
            if (j<c.end && ts.d_kind[j]==TK_LBRACE && ts.d_match[j]<c.end) {
                unsigned slot=atomicAdd(&m->namespaceCount,1u);
                if (slot<128) m->namespaceBraces[slot]=j;
            }
        }
        if (ts.d_len[i]==9 && i+5<c.end && c.word(i,"constexpr") &&
            ts.d_kind[i+1]==TK_INT_KW && ts.d_kind[i+2]==TK_IDENT &&
            ts.d_kind[i+3]==TK_ASSIGN) {
            unsigned slot=atomicAdd(&m->nconstants,1u);
            if (slot<MaxVars) m->constants[slot]=i+2;
        }
        if (ts.d_len[i]!=10) continue; // __device__ and __global__
        if (c.word(i,"__device__") && i+4<c.end && entries.helperMask) {
            unsigned type=i+1;
            if (c.word(type,"inline") || c.word(type,"__forceinline__")) ++type;
            if (c.word(type+2,"(")) {
                for (unsigned j=0;j<entries.count;++j) {
                    if (!(entries.helperMask&(1ull<<j)) || !c.word(type+1,entries.names[j])) continue;
                    if (atomicCAS(&m->entryStart[j],0u,i+1)!=0) atomicExch(&m->duplicateEntry,1u);
                }
            }
        }
        if (c.word(i,"__device__") && i+16<c.end) {
            unsigned j=i+1;
            if (c.word(j,"__forceinline__") || c.word(j,"inline")) ++j;
            // Recognize only a direct, full-mask shuffle adapter with
            // value, offset and an optional width defaulting to 32.
            if (j+27<c.end && c.word(j,"T") && c.word(j+2,"(") &&
                c.word(j+3,"T") && c.word(j+5,",") && c.word(j+6,"int") &&
                c.word(j+8,",") && c.word(j+9,"int") && c.word(j+11,"=") &&
                c.word(j+12,"32") && c.word(j+13,")") && c.word(j+14,"{") &&
                c.word(j+15,"return") && c.word(j+16,"__shfl_xor_sync") &&
                c.word(j+17,"(") && ts.d_kind[j+18]==TK_INT && ts.d_val[j+18]==0xffffffffu &&
                c.word(j+19,",") && c.same(j+20,j+4) && c.word(j+21,",") &&
                c.same(j+22,j+7) && c.word(j+23,",") && c.same(j+24,j+10) &&
                c.word(j+25,")") && c.word(j+26,";") && c.word(j+27,"}")) {
                unsigned slot=atomicAdd(&m->nadapters,1u);
                if (slot<16) m->shuffleAdapters[slot]=j+1;
            }
            if (c.word(j,"void") && c.word(j+2,"(") && c.word(j+3,")") &&
                c.word(j+4,"{") && c.word(j+5,"asm") && c.word(j+6,"volatile") &&
                c.word(j+7,"(") && (c.word(j+8,"\"griddepcontrol.wait;\"") ||
                c.word(j+8,"\"griddepcontrol.launch_dependents;\"")) &&
                c.word(j+9,":") && c.word(j+10,":") && c.word(j+11,":") &&
                c.word(j+12,"\"memory\"") && c.word(j+13,")") && c.word(j+14,";") && c.word(j+15,"}")) {
                unsigned slot=atomicAdd(&m->nintrinsics,1u);
                if (slot<16) m->intrinsics[slot]=j+1;
            }
        }
        if (!c.word(i,"__global__") || !c.word(i+1,"void")) continue;
        unsigned id=i+2;
        if (c.word(id,"__launch_bounds__") && c.word(id+1,"(")) {
            id+=2;
            while (id<c.end && !c.word(id,")")) ++id;
            ++id;
        }
        for (unsigned j=0;j<entries.count;++j) {
            if ((entries.helperMask&(1ull<<j)) || !c.word(id,entries.names[j])) continue;
            if (atomicCAS(&m->entryStart[j],0u,i+1)!=0) atomicExch(&m->duplicateEntry,1u);
        }
    }
}

// Only commit when signatures and matched bodies cover the entire TU.
// Otherwise discard speculation and let the ordered parser diagnose it.
static __device__ bool index_flat(Cursor c, Module* m, bool deviceOnly) {
    __shared__ unsigned count, ends[MaxFunctions];
    __shared__ Error errors[MaxFunctions];
    unsigned lane=threadIdx.x;
    if (!lane) count=0;
    __syncthreads();
    for (unsigned i=c.pos+lane;i<c.end;i+=blockDim.x) {
        if (c.ts.d_kind[i]!=TK_RBRACE || c.ts.d_depth[i]!=1) continue;
        unsigned slot=atomicAdd(&count,1u);
        if (slot<MaxFunctions) ends[slot]=i;
    }
    __syncthreads();
    if (count<2 || count>MaxFunctions) return false;
    unsigned rank=0;
    bool valid=true;
    if (lane<count) {
        unsigned end=ends[lane];
        for (unsigned j=0;j<count;++j) {
            if (ends[j]<end) {
                ++rank;
                if (ends[j]>=c.pos) c.pos=ends[j]+1;
            }
        }
        errors[lane].why[0]=0;
        c.error=&errors[lane];
        Function& f=m->functions[rank];
        valid=!deviceOnly || c.word(c.pos,"__global__") || c.word(c.pos,"__device__");
        if (valid) {
            c.signature(f);
            valid=c.ok() && f.end==end;
            if (!deviceOnly)
                for (unsigned j=0;j<f.argc;++j) valid &= f.args[j].type<U8;
            if (rank+1==count) valid &= c.kind()==TK_EOF;
        }
    }
    bool parsed=__syncthreads_and(valid);
    if (parsed && lane<count) {
        for (unsigned j=0;j<lane;++j)
            if (c.same(m->functions[lane].name,m->functions[j].name)) valid=false;
    }
    int kernels=__syncthreads_count(lane<count && m->functions[lane].role==Kernel);
    if (!__syncthreads_and(valid) || !kernels) {
        if (lane<count) m->functions[lane]=Function{};
        __syncthreads();
        return false;
    }
    if (!lane) {
        m->count=count;
        m->kernels=kernels;
        m->parallelSignatures=count;
    }
    return true;
}

static __global__ void index_functions(TokenStreamSoA ts, const TuDesc* tus, Module* m, bool deviceOnly,
                                       const __grid_constant__ PtxEntries common, const PtxEntries* selections, int sm) {
    const auto& entries=selections?selections[blockIdx.x]:common;
    m+=blockIdx.x;
    const auto& tu=tus[blockIdx.x];
    ts.total_tokens=tu.tok_start+tu.tok_count;
    Cursor c{ts,&m->error,tu.tok_start,ts.total_tokens};
    unsigned scopes[16]={ts.total_tokens}, level=0;
    bool namespaceBody=false;
    if (!threadIdx.x) {
        m->externalMath=entries.externalMath;
        m->strict=entries.strict;
        m->nvccLiterals=entries.nvccLiterals;
        m->contract=entries.contract;
        m->sm=sm;
    }
    if (entries.count) {
        // One lane per selection. Rank helpers first so calls resolve and
        // diagnostics stay deterministic even when CLI options interleave.
        __shared__ Error errors[MaxFunctions];
        unsigned j=threadIdx.x;
        unsigned helpers=__popcll(entries.helperMask);
        if (j<entries.count) {
            unsigned before=__popcll(entries.helperMask & ((1ull<<j)-1));
            bool helper=(entries.helperMask & (1ull<<j))!=0;
            unsigned rank=helper ? before : helpers+j-before;
            errors[rank].why[0]=0;
            Cursor selected{ts,&errors[rank],tu.tok_start,ts.total_tokens};
            if (!m->entryStart[j]) selected.fail("requested device entry not found");
            else {
                selected.pos=m->entryStart[j]-1;
                Function& f=m->functions[rank];
                selected.signature(f);
                if (helper) f.forceInline=true;
            }
        }
        __syncthreads();
        if (j) return;
        m->namedExtraction=true;
        if (m->nintrinsics>16 || m->nadapters>16) { c.fail("too many inline intrinsics"); return; }
        if (m->duplicateEntry) { c.fail("duplicate device entry definition"); return; }
        for (unsigned i=0;i<entries.count;++i)
            if (errors[i].why[0]) { m->error=errors[i]; return; }
        m->count=entries.count;
        m->kernels=entries.count-helpers;
        m->parallelSignatures=entries.count;
        if (!m->kernels) c.fail("expected at least one named kernel");
        return;
    }
    if (tu.tok_count>=32 && tu.tok_count<=32768 && index_flat(c,m,deviceOnly)) return;
    if (threadIdx.x) return;
    unsigned templateParam=0;
    bool boolTemplate=false;
    while (c.ok() && c.kind()!=TK_EOF) {
        if (c.take(TK_SEMI)) { namespaceBody=false; continue; }
        // Keep initialisers lazy so unrelated host declarations need no evaluation.
        if (deviceOnly && !c.word(c.pos,"__global__") && !c.word(c.pos,"__device__")) {
            if (c.match("namespace")) {
                namespaceBody=true;
            } else if (c.kind()==TK_LBRACE) {
                unsigned close=ts.d_match[c.pos];
                if (close<=c.pos || close>=c.end) { c.fail("unmatched brace"); return; }
                if (namespaceBody || (c.pos && c.word(c.pos-1,"\"C\""))) {
                    if (level==15) { c.fail("too many namespace levels"); return; }
                    scopes[++level]=close;
                    ++c.pos;
                } else {
                    // A host function's local constants must never leak into a kernel.
                    for (unsigned i=c.pos+1;i<close;++i)
                        if (c.word(i,"__global__") || c.word(i,"__device__")) {
                            c.fail("nested device definitions are unsupported"); return;
                        }
                    c.pos=close+1;
                }
                namespaceBody=false;
            } else if (c.take(TK_RBRACE)) {
                if (!level || scopes[level--]!=c.pos-1) c.fail("unmatched namespace");
            } else if (c.match("constexpr")) {
                if (c.take(TK_INT_KW) && c.kind()==TK_IDENT) {
                    unsigned id=c.pos++;
                    if (c.take(TK_ASSIGN)) {
                        if (m->nconstants==MaxVars) { c.fail("too many constants"); return; }
                        m->scopeEnd[m->nconstants]=scopes[level];
                        m->constants[m->nconstants++]=id;
                    }
                }
            } else if (c.match("template")) {
                c.require(TK_LT,"expected '<' after template");
                boolTemplate=c.match("bool");
                if (!boolTemplate) c.require(TK_INT_KW,"expected one int or bool kernel template parameter");
                templateParam=c.identifier();
                c.require(TK_GT,"expected '>' after kernel template parameter");
                if (!c.word(c.pos,"__global__")) c.fail("only kernel templates are supported");
            } else ++c.pos;
            continue;
        }
        if (m->count == MaxFunctions) { c.fail("too many functions"); return; }
        Function& f = m->functions[m->count];
        c.signature(f);
        if (!c.ok()) return;
        for (unsigned j=0;j<f.argc;++j)
            if (!deviceOnly && f.args[j].type>=U8 && !vectorN(f.args[j].type))
                c.fail("extended parameters require --device-only");
        for (unsigned i=0;i<m->count;++i)
            if (c.same(f.name,m->functions[i].name)) c.fail("duplicate function definition");
        if (!templateParam) {
            ++m->count;
            if (f.role == Kernel) ++m->kernels;
            continue;
        }
        // Specialize once per distinct literal launch argument. Each copy
        // shares token ranges but owns an independent PTX emission slice.
        f.templateParam=templateParam;
        templateParam=0;
        unsigned first=m->count;
        for (unsigned i=c.pos;i+1<c.end;++i) {
            if (ts.d_kind[i]!=TK_IDENT || !c.same(i,f.name) || ts.d_kind[i+1]!=TK_LT) continue;
            bool valid=i+5<c.end && (boolTemplate ? (c.word(i+2,"true") || c.word(i+2,"false"))
                                                   : ts.d_kind[i+2]==TK_INT && ts.d_val[i+2]<=INT32_MAX);
            if (!valid ||
                ts.d_kind[i+3]!=TK_GT || ts.d_kind[i+4]!=TK_SHL || ts.d_kind[i+5]!=TK_LT) {
                c.pos=i; c.fail(boolTemplate?"expected literal bool kernel specialization followed by launch":"expected literal int kernel specialization followed by launch"); return;
            }
            unsigned arg=boolTemplate?unsigned(c.word(i+2,"true")):unsigned(ts.d_val[i+2]);
            bool seen=false;
            for (unsigned j=first;j<m->count;++j) seen|=m->functions[j].templateArg==arg;
            if (seen) continue;
            if (m->count==MaxFunctions) { c.fail("too many kernel specializations"); return; }
            if (m->count!=first) m->functions[m->count]=f;
            m->functions[m->count++].templateArg=arg;
            ++m->kernels;
        }
        if (m->count==first) c.fail("kernel template requires a literal launch");
    }
    if (!m->kernels) c.fail("expected at least one __global__ definition");
}

// One block per potential function scans its body cooperatively. Only
// small summaries cross PCIe. The full declaration tables stay on device.
struct ModuleInfo { unsigned count, kernels, dynamic, parallelSignatures; Error error; };
static __global__ void prepare_functions(TokenStreamSoA ts,Module* modules,Job* jobs,ModuleInfo* info) {
    unsigned tu=blockIdx.y, fn=blockIdx.x;
    Module& m=modules[tu];
    if (!fn && !threadIdx.x) {
        info[tu].count=m.count;
        info[tu].kernels=m.kernels;
        info[tu].parallelSignatures=m.parallelSignatures;
        info[tu].error=m.error;
    }
    if (m.error.why[0] || fn>=m.count) return;
    // One warp per TU builds its contiguous job range in source order.
    if (!fn && threadIdx.x<32) {
        unsigned lane=threadIdx.x, base=0;
        for (unsigned j=lane;j<tu;j+=32) base+=modules[j].count;
        for (int step=16;step;step/=2) base+=__shfl_down_sync(0xffffffffu,base,step);
        base=__shfl_sync(0xffffffffu,base,0);
        for (unsigned j=lane;j<m.count;j+=32) jobs[base+j]={tu,j};
    }
    Function& f=m.functions[fn];
    if (f.role!=Kernel) return;
    Cursor c{ts,nullptr,f.begin,f.end};
    unsigned dynamic=0;
    for (unsigned i=f.begin+threadIdx.x;i<f.end;i+=blockDim.x) {
        if (ts.d_kind[i]==TK_EXTERN && c.word(i+1,"__shared__")) {
            unsigned j=i+2;
            if (j<f.end && ts.d_kind[j]==TK_CONST) ++j;
            if (j<f.end && ts.d_kind[j]==TK_UNSIGNED) ++j;
            if (j<f.end && (ts.d_kind[j]==TK_DOUBLE || ts.d_kind[j]==TK_LONG ||
                c.word(j,"size_t") || c.word(j,"std") || c.word(j,"int64_t") || c.word(j,"uint64_t"))) { dynamic=8; break; }
            dynamic=4;
        }
    }
    int aligned=__syncthreads_or(dynamic==8);
    int found=__syncthreads_or(dynamic);
    if (!threadIdx.x && found) {
        f.dynamic=aligned?8:4;
        atomicMax(&info[tu].dynamic,f.dynamic);
    }
}

struct Value { Type type; unsigned reg; };
struct Variable { Decl decl; unsigned reg; bool uniform=false; };

struct Emitter : Cursor {
    const Module* module;
    const Function* fn;
    char* text;
    unsigned used, nextReg, nvars, label, sharedBytes;
    unsigned scopeBase, inlineDepth, returnReg, returnLabel;
    unsigned guardedDepth;
    unsigned divergentDepth, changedPointers;
    unsigned breakStack[8], continueStack[8], breakDepth, continueDepth;
    bool kernelExit;
    struct Product { unsigned reg, left, right, begin, end; } product;
    bool emitHost;
    unsigned imports;
    Variable vars[MaxVars];

    __device__ void ch(char c) {
        if (used == SliceBytes) { fail("PTX function exceeds 64 KiB"); return; }
        text[used++] = c;
    }
    __device__ void write(const char* s) { for (; *s; ++s) ch(*s); }
    __device__ void name(unsigned tok) {
        for (unsigned j=0;j<ts.d_len[tok];++j) ch(ts.d_src[ts.d_off[tok]+j]);
    }
    __device__ void number(unsigned x) {
        char digits[10];
        unsigned i=0;
        do { digits[i++]=char('0'+x%10); x/=10; } while(x);
        while (i) ch(digits[--i]);
    }
    __device__ unsigned fresh() {
        if (nextReg >= MaxRegisters) { fail("PTX virtual register limit exceeded"); return 0; }
        return nextReg++;
    }
    __device__ void reg(unsigned r, char kind='r') { ch('%'); ch(kind); number(r); }
    __device__ char bank(Type t) { return wide(t)?'d':'r'; }
    __device__ void comma(unsigned r, Type t=Int) { write(", "); reg(r,bank(t)); }
    __device__ void move(unsigned dest, Value a) {
        write(wide(a.type)?"mov.b64 ":"mov.b32 ");
        reg(dest,bank(a.type)); comma(a.reg,a.type); finish();
    }
    __device__ void finish() { write(";\n"); }
    __device__ const char* suffix(Type type) {
        return type==U64 ? ".u64" : type==I64 ? ".s64" : type==Double ? ".f64" : type==Float ? ".f32" : type==UInt ? ".u32" : ".s32";
    }
    __device__ Variable* lookup(unsigned id) {
        for (unsigned i=nvars;i>scopeBase;--i) if (same(vars[i-1].decl.name,id)) return &vars[i-1];
        fail("unknown variable");
        return nullptr;
    }
    __device__ void bind(Decl d, unsigned r) {
        if (fn->templateParam && same(fn->templateParam,d.name)) fail("shadowed template parameter");
        if (nvars == MaxVars) { fail("too many variables"); return; }
        for (unsigned i=scopeBase;i<nvars;++i)
            if (same(vars[i].decl.name,d.name)) { fail("duplicate or shadowed variable"); return; }
        vars[nvars++] = {d,r};
    }
    __device__ const Function* find(unsigned id, Role role) {
        for (unsigned i=0;i<module->count;++i) {
            const Function& other=module->functions[i];
            if (&other==fn) break;
            if (other.role==role && same(id,other.name)) return &other;
        }
        fail("callee must have an earlier definition with the correct qualifier");
        return nullptr;
    }
    __device__ Value convert(Value a, Type target) {
        if (a.type==Half || a.type==BFloat) {
            if (a.type!=target) fail("explicit half conversion required");
            return a;
        }
        if (target==U16 || target==U8) {
            Value bits=convert(a,UInt);
            unsigned r=fresh();
            write("and.b32 "); reg(r); comma(bits.reg); write(target==U16?", 65535":", 255"); finish();
            return {Int,r};
        }
        if (a.type==target || (!floating(a.type) && !floating(target) && wide(a.type)==wide(target))) return {target,a.reg};
        unsigned r=fresh();
        // Only f32 to f64 widening omits the floating rounding qualifier.
        if (target==Float || (target==Double && a.type!=Float)) write("cvt.rn");
        else write(!floating(target) && floating(a.type) ? "cvt.rzi" : "cvt");
        write(suffix(target)); write(suffix(a.type)); ch(' '); reg(r,bank(target)); comma(a.reg,a.type); finish();
        return {target,r};
    }
    // Launch expressions use widened arithmetic. Check each intermediate
    // before it can feed a product or a division in the generated wrapper.
    __device__ void temp(unsigned r) { ch('v'); number(r); }
    __device__ void hostLet(unsigned r) { write("    long long "); temp(r); write(" = "); }
    __device__ Value hostEnd(unsigned r) {
        write(";\n    if ("); temp(r); write(" < -2147483648LL || "); temp(r);
        write(" > 2147483647LL) return CUDA_ERROR_INVALID_VALUE;\n");
        return {Int,r};
    }
    // C++ compares with < and keeps the first operand on ties or unordered
    // inputs. PTX floating min/max have different NaN and signed-zero rules.
    __device__ Value orderedChoice(Value a, Value b, bool minimum) {
        Type t=a.type;
        unsigned r=fresh();
        if (fn->role==Launcher) {
            hostLet(r); temp(b.reg); write(minimum?" < ":" > "); temp(a.reg);
            write(" ? "); temp(b.reg); write(" : "); temp(a.reg);
            return hostEnd(r);
        }
        if (!floating(t) && !wide(t)) {
            write(minimum?"min":"max"); write(suffix(t)); ch(' ');
            reg(r); comma(a.reg); comma(b.reg); finish();
        } else {
            write(minimum?"setp.lt":"setp.gt"); write(suffix(t)); ch(' ');
            reg(r,'p'); comma(b.reg,t); comma(a.reg,t); finish();
            write(wide(t)?"selp.b64 ":"selp.b32 ");
            reg(r,bank(t)); comma(b.reg,t); comma(a.reg,t); write(", "); reg(r,'p'); finish();
        }
        return {t,r};
    }
    __device__ Value literal() {
        unsigned token=pos++, r=fresh();
        uint64_t bits=ts.d_val[token];
        if (fn->role==Launcher) {
            if (ts.d_kind[token]!=TK_INT || bits>INT32_MAX || (ts.d_flags[token]&TF_LLONG))
                fail("expected 32-bit integer launch expression");
            hostLet(r); number(unsigned(bits)); return hostEnd(r);
        }
        if (ts.d_kind[token]==TK_FLOAT) {
            if (ts.d_flags[token]&TF_LDOUBLE) fail("unsupported long double literal");
            bool single=ts.d_flags[token]&TF_FLOAT32;
            // Classification already rounded to the source precision.
            // Only the requested decimal double-round needs the text again.
            if (single && module->nvccLiterals) {
                const char* p=ts.d_src+ts.d_off[token];
                unsigned n=ts.d_len[token];
                bool hex=n>=2 && p[0]=='0' && (p[1]=='x' || p[1]=='X');
                if (!hex && !gpucc_fp::literal_bits(p,n-1,false,bits)) {
                    fail("invalid floating literal");
                    return {};
                }
            }
            if (!single) {
                write("mov.b64 "); reg(r,'d'); write(", 0x");
                for (int shift=60;shift>=0;shift-=4) ch("0123456789abcdef"[(bits>>shift)&15]);
                finish();
                return {Double,r};
            }
            unsigned u=__float_as_uint(__double2float_rn(__longlong_as_double((long long)bits)));
            write("mov.b32 "); reg(r); write(", "); number(u); finish();
            return {Float,r};
        }
        unsigned flags=ts.d_flags[token];
        if (bits>UINT32_MAX || (flags&TF_LLONG) ||
            (bits>INT32_MAX && !(flags&(TF_UNSIGNED|TF_HEX)) && ts.d_src[ts.d_off[token]]!='0')) {
            write("mov.b64 "); reg(r,'d'); write(", 0x");
            for (int shift=60;shift>=0;shift-=4) ch("0123456789abcdef"[(bits>>shift)&15]);
            finish();
            return {(flags&TF_UNSIGNED) || bits>INT64_MAX ? U64 : I64,r};
        }
        write("mov.b32 "); reg(r); write(", "); number(unsigned(bits)); finish();
        return {(ts.d_flags[token]&TF_UNSIGNED) || bits>INT32_MAX ? UInt : Int,r};
    }
    __device__ Value special(unsigned id) {
        const char* prefix=word(id,"threadIdx") ? "%tid." : word(id,"blockIdx") ? "%ctaid." :
                           word(id,"blockDim") ? "%ntid." : word(id,"gridDim") ? "%nctaid." : nullptr;
        if (!prefix) { fail("unknown CUDA built-in"); return {}; }
        unsigned axis=identifier(), r=fresh();
        if (!(word(axis,"x") || word(axis,"y") || word(axis,"z"))) fail("expected x, y or z");
        write("mov.u32 "); reg(r); write(", "); write(prefix); name(axis); finish();
        return {UInt,r};
    }
    __device__ unsigned address(const Variable& v, unsigned depth) {
        require(TK_LBRACK,"expected a subscript");
        Value index=expression(0,depth+1);
        require(TK_RBRACK,"expected ']'");
        return offset(v,index);
    }
    __device__ unsigned offset(const Variable& v, Value index) {
        if (floating(index.type)) fail("array index must be integral");
        unsigned r=fresh();
        write(wide(index.type)?"mul.lo":"mul.wide"); write(suffix(index.type)); ch(' ');
        reg(r,'d'); comma(index.reg,index.type);
        write(", "); number(width(v.decl.type)); finish();
        write("add.u64 "); reg(r,'d'); write(", "); reg(r,'d'); write(", "); reg(v.reg,'d'); finish();
        return r;
    }
    __device__ const char* atomicOp(unsigned id) {
        if (word(id,"atomicAdd")) return "add";
        if (word(id,"atomicSub")) return "sub";
        if (word(id,"atomicMin")) return "min";
        if (word(id,"atomicMax")) return "max";
        if (word(id,"atomicAnd")) return "and";
        if (word(id,"atomicOr")) return "or";
        if (word(id,"atomicXor")) return "xor";
        if (word(id,"atomicExch")) return "exch";
        if (word(id,"atomicCAS")) return "cas";
        return nullptr;
    }
    // Only inspect the call graph for local arguments. Descending indices
    // visit each reachable helper once because calls require earlier definitions.
    __device__ bool requiresNonlocalPointer(const Function* entry) {
        static_assert(MaxFunctions<=64);
        uint64_t pending=1ull<<(entry-module->functions);
        while (pending) {
            unsigned k=63-__clzll(pending);
            pending^=1ull<<k;
            const Function& f=module->functions[k];
            for (unsigned i=0;i<f.argc;++i)
                if (f.args[i].isVolatile) return true;
            for (unsigned i=f.begin;i+1<f.end;++i) {
                if (ts.d_kind[i]==TK_VOLATILE) return true;
                if (ts.d_kind[i]!=TK_IDENT || ts.d_kind[i+1]!=TK_LPAREN) continue;
                if (atomicOp(i)) return true;
                for (unsigned j=0;j<k;++j)
                    if (module->functions[j].role==Helper && same(i,module->functions[j].name))
                        pending|=1ull<<j;
            }
        }
        return false;
    }
    __device__ Value atomicCall(unsigned id,const char* op,unsigned depth) {
        if (fn->role==Launcher) { fail("atomics require device code"); return {}; }
        bool subscript=take(TK_AMP);
        unsigned nameId=identifier();
        if (!ok()) return {};
        auto* v=lookup(nameId);
        if (!v) return {};
        Type t=v->decl.type;
        if (v->decl.isVolatile) { fail("atomic cannot discard volatile"); return {}; }
        if (v->decl.readonly || (v->decl.space!=Global && v->decl.space!=Shared)) {
            fail("atomic requires writable global or shared memory"); return {};
        }
        bool add=word(id,"atomicAdd"), sub=word(id,"atomicSub"), cas=word(id,"atomicCAS");
        bool ordered=word(id,"atomicMin") || word(id,"atomicMax");
        if (t!=Int && t!=UInt && !(t==U64 && !sub) && !(t==I64 && ordered) && !(add && floating(t)) && !(t==Float && word(id,"atomicExch"))) {
            fail("unsupported atomic operand type"); return {};
        }
        if (add && t==Float && module->strict && v->decl.space==Global) {
            fail("global float atomicAdd may flush subnormals under --fp-strict"); return {};
        }
        unsigned ptr=v->reg;
        if (subscript) ptr=address(*v,depth);
        else if (take(TK_PLUS)) ptr=offset(*v,expression(0,depth+1));
        require(TK_COMMA,"expected atomic value");
        Value a=convert(expression(0,depth+1),t), b{};
        if (cas) {
            require(TK_COMMA,"expected atomic replacement");
            b=convert(expression(0,depth+1),t);
        }
        require(TK_RPAREN,"expected end of atomic call");
        if (!ok()) return {};
        if (sub) {
            unsigned neg=fresh();
            write("neg.s32 "); reg(neg); comma(a.reg); finish();
            a.reg=neg;
        }
        // Keep the old value even for a standalone call. Expressions such
        // as scatter indices depend on the pre-update value.
        unsigned r=fresh();
        write(v->decl.space==Shared?"atom.shared.":fn->role==Helper?"atom.":"atom.global.");
        write(sub?"add":op);
        write(ordered ? suffix(t) : add || sub ? (floating(t) || wide(t)?suffix(t):".u32") : wide(t)?".b64":".b32");
        ch(' '); reg(r,bank(t)); write(", ["); reg(ptr,'d'); ch(']'); comma(a.reg,t);
        if (cas) comma(b.reg,t);
        finish();
        return {t,r};
    }
    __device__ Value call(unsigned id, unsigned depth) {
        if (word(id,"__low2float") || word(id,"__high2float")) {
            unsigned name=identifier();
            if (!ok()) return {};
            auto* v=lookup(name);
            if (!v || v->decl.space!=PackedHalves) { fail("expected packed half pair"); return {}; }
            require(TK_RPAREN,"expected end of half pair");
            unsigned r=fresh(), bits=v->reg;
            if (word(id,"__high2float")) {
                write("shr.u32 "); reg(r); comma(bits); write(", 16"); finish();
                bits=r;
            }
            write("cvt.u16.u32 %h0"); comma(bits); finish();
            write("cvt.f32.f16 "); reg(r); write(", %h0;\n");
            return {Float,r};
        }
        if (auto op=atomicOp(id)) return atomicCall(id,op,depth);
        Type from=Void, to=Void;
        if (word(id,"__float_as_uint")) { from=Float; to=UInt; }
        else if (word(id,"__float_as_int")) { from=Float; to=Int; }
        else if (word(id,"__int_as_float")) { from=Int; to=Float; }
        else if (word(id,"__uint_as_float")) { from=UInt; to=Float; }
        else if (word(id,"__double_as_longlong")) { from=Double; to=I64; }
        else if (word(id,"__longlong_as_double")) { from=I64; to=Double; }
        if (from!=Void) {
            Value v=expression(0,depth+1);
            require(TK_RPAREN,"expected one bit reinterpretation argument");
            if (!ok()) return {};
            // Apply argument conversion only. The result aliases the same
            // untyped PTX register so NaN payloads and signed zero survive.
            return {to,convert(v,from).reg};
        }
        bool countVotes=word(id,"__syncthreads_count");
        bool anyVotes=word(id,"__syncthreads_or");
        if (countVotes || anyVotes || word(id,"__syncthreads_and")) {
            if (guardedDepth || kernelExit || fn->role!=Kernel) {
                fail("block vote requires unconditional kernel execution");
                return {};
            }
            Value v=expression(0,depth+1);
            require(TK_RPAREN,"expected one block vote argument");
            if (!ok()) return {};
            if (v.type!=Int && v.type!=UInt) {
                fail("block vote requires a 32-bit integer predicate");
                return {};
            }
            unsigned p=fresh(), r=fresh();
            write("setp.ne.u32 "); reg(p,'p'); comma(v.reg); write(", 0;\n");
            write(countVotes?"bar.red.popc.u32 ":anyVotes?"bar.red.or.pred ":"bar.red.and.pred ");
            reg(r,countVotes?'r':'p'); write(", 0, "); reg(p,'p'); finish();
            if (!countVotes) {
                write("selp.u32 "); reg(r); write(", 1, 0, "); reg(r,'p'); finish();
            }
            return {Int,r};
        }
        bool pop=word(id,"__popc") || word(id,"__popcll");
        bool first=word(id,"__ffs") || word(id,"__ffsll");
        bool reverse=word(id,"__brev") || word(id,"__brevll");
        if (pop || first || reverse || word(id,"__clz") || word(id,"__clzll")) {
            bool bits64=word(id,"__popcll") || word(id,"__ffsll") ||
                        word(id,"__brevll") || word(id,"__clzll");
            Value v=expression(0,depth+1);
            require(TK_RPAREN,"expected one bit intrinsic argument");
            if (!ok()) return {};
            if (v.type!=Int && v.type!=UInt && v.type!=I64 && v.type!=U64) {
                fail("bit intrinsic requires an integer"); return {};
            }
            Type t=bits64?U64:UInt;
            v=convert(v,t);
            unsigned r=fresh();
            if (first || reverse) {
                unsigned b=fresh();
                write(bits64?"brev.b64 ":"brev.b32 "); reg(b,bank(t)); comma(v.reg,t); finish();
                if (reverse) return {t,b};
                v.reg=b;
            }
            write(pop?"popc":"clz"); write(bits64?".b64 ":".b32 ");
            reg(r); comma(v.reg,t); finish();
            if (first) {
                // clz(brev(0)) is the operand width. CUDA ffs(0) returns zero.
                unsigned p=fresh();
                write("setp.eq.u32 "); reg(p,'p'); comma(r); write(bits64?", 64;\n":", 32;\n");
                write("add.u32 "); reg(r); comma(r); write(", 1;\n");
                write("selp.u32 "); reg(r); write(", 0"); comma(r); write(", "); reg(p,'p'); finish();
            }
            return {Int,r};
        }
        if (word(id,"__activemask")) {
            require(TK_RPAREN,"expected empty activemask arguments");
            unsigned r=fresh();
            write("activemask.b32 "); reg(r); finish();
            return {UInt,r};
        }
        bool ballot=word(id,"__ballot_sync"), any=word(id,"__any_sync");
        bool matchAny=word(id,"__match_any_sync");
        if (ballot || any || matchAny || word(id,"__all_sync")) {
            Value mask=expression(0,depth+1);
            require(TK_COMMA,"expected warp collective value");
            Value v=expression(0,depth+1);
            require(TK_RPAREN,"expected end of warp collective");
            if (!ok()) return {};
            if (mask.type!=Int && mask.type!=UInt) {
                fail("warp mask requires a 32-bit integer"); return {};
            }
            unsigned r=fresh();
            if (matchAny) {
                if (v.type!=Int && v.type!=UInt && v.type!=I64 && v.type!=U64 && !floating(v.type)) {
                    fail("unsupported warp match value"); return {};
                }
                write(wide(v.type)?"match.any.sync.b64 ":"match.any.sync.b32 ");
                reg(r); comma(v.reg,v.type); comma(mask.reg); finish();
                return {UInt,r};
            }
            if (v.type!=Int && v.type!=UInt) {
                fail("warp vote requires a 32-bit integer predicate"); return {};
            }
            // CUDA votes treat every nonzero integer as true.
            unsigned p=fresh();
            write("setp.ne.u32 "); reg(p,'p'); comma(v.reg); write(", 0;\n");
            if (ballot) {
                write("vote.sync.ballot.b32 "); reg(r);
            } else {
                write(any?"vote.sync.any.pred ":"vote.sync.all.pred "); reg(r,'p');
            }
            write(", "); reg(p,'p'); comma(mask.reg); finish();
            if (ballot) return {UInt,r};
            write("selp.u32 "); reg(r); write(", 1, 0, "); reg(r,'p'); finish();
            return {Int,r};
        }
        if (word(id,"max") || word(id,"min")) {
            Value a=expression(0,depth+1);
            require(TK_COMMA,"expected second integer argument");
            Value b=expression(0,depth+1);
            require(TK_RPAREN,"expected end of integer min/max");
            if (a.type!=b.type || (a.type!=Int && a.type!=UInt)) {
                fail("min/max require matching 32-bit integers"); return {};
            }
            unsigned r=fresh();
            write(word(id,"min")?"min":"max"); write(suffix(a.type)); ch(' ');
            reg(r); comma(a.reg); comma(b.reg); finish();
            return {a.type,r};
        }
        if (word(id,"__bfloat162float")) {
            Value bits=expression(0,depth+1);
            require(TK_RPAREN,"expected end of bfloat conversion");
            if (bits.type!=BFloat) fail("expected bfloat16");
            unsigned r=fresh();
            write("shl.b32 "); reg(r); comma(bits.reg); write(", 16;\n");
            return {Float,r};
        }
        if (word(id,"__float2half") || word(id,"__float2half_rn") || word(id,"__float2bfloat16_rn")) {
            Value a=convert(expression(0,depth+1),Float);
            require(TK_RPAREN,"expected end of half conversion");
            bool bf=word(id,"__float2bfloat16_rn");
            write(bf?"cvt.rn.bf16.f32 %h0":"cvt.rn.f16.f32 %h0"); comma(a.reg); finish();
            unsigned r=fresh();
            write("cvt.u32.u16 "); reg(r); write(", %h0;\n");
            return {bf?BFloat:Half,r};
        }
        if (word(id,"fabsf") || word(id,"fabs") || word(id,"floorf") || word(id,"floor") ||
            word(id,"ceilf") || word(id,"ceil") || word(id,"truncf") || word(id,"trunc") ||
            word(id,"rintf") || word(id,"rint")) {
            bool dbl=word(id,"fabs") || word(id,"floor") || word(id,"ceil") || word(id,"trunc") || word(id,"rint");
            Type t=dbl?Double:Float;
            Value a=convert(expression(0,depth+1),t);
            require(TK_RPAREN,"expected end of math intrinsic");
            unsigned r=fresh();
            if (word(id,"fabsf") || word(id,"fabs")) write(dbl?"abs.f64 ":"abs.f32 ");
            else if (word(id,"floorf") || word(id,"floor")) write(dbl?"cvt.rmi.f64.f64 ":"cvt.rmi.f32.f32 ");
            else if (word(id,"ceilf") || word(id,"ceil")) write(dbl?"cvt.rpi.f64.f64 ":"cvt.rpi.f32.f32 ");
            else if (word(id,"truncf") || word(id,"trunc")) write(dbl?"cvt.rzi.f64.f64 ":"cvt.rzi.f32.f32 ");
            else write(dbl?"cvt.rni.f64.f64 ":"cvt.rni.f32.f32 ");
            reg(r,bank(t)); comma(a.reg,t); finish();
            return {t,r};
        }
        if (word(id,"copysignf") || word(id,"copysign")) {
            bool dbl=word(id,"copysign");
            Type t=dbl?Double:Float;
            Value mag=convert(expression(0,depth+1),t);
            require(TK_COMMA,"expected second copysign argument");
            Value sgn=convert(expression(0,depth+1),t);
            require(TK_RPAREN,"expected end of copysign");
            unsigned r=fresh();
            // PTX copysign d, a, b copies sign from a and magnitude from b.
            write(dbl?"copysign.f64 ":"copysign.f32 ");
            reg(r,bank(t)); comma(sgn.reg,t); comma(mag.reg,t); finish();
            return {t,r};
        }
        if (word(id,"abs")) {
            Value a=expression(0,depth+1);
            require(TK_RPAREN,"expected end of abs");
            if (a.type!=Int && a.type!=I64) { fail("abs requires signed integer"); return {}; }
            unsigned r=fresh();
            write(a.type==I64?"abs.s64 ":"abs.s32 "); reg(r,bank(a.type)); comma(a.reg,a.type); finish();
            return {a.type,r};
        }
        if (word(id,"__fadd_rn") || word(id,"__fmul_rn") || word(id,"__fsub_rn") || word(id,"__fdiv_rn")) {
            Value a=convert(expression(0,depth+1),Float);
            require(TK_COMMA,"expected second arithmetic argument");
            Value b=convert(expression(0,depth+1),Float);
            require(TK_RPAREN,"expected end of arithmetic intrinsic");
            unsigned r=fresh();
            write(word(id,"__fadd_rn")?"add.rn.f32 ":word(id,"__fmul_rn")?"mul.rn.f32 ":
                  word(id,"__fsub_rn")?"sub.rn.f32 ":"div.rn.f32 ");
            reg(r); comma(a.reg); comma(b.reg); finish();
            return {Float,r};
        }
        if (word(id,"exp")) {
            if (!module->externalMath || module->strict) {
                fail("double exp requires --external-math without --fp-strict"); return {};
            }
            Value a=convert(expression(0,depth+1),Double);
            require(TK_RPAREN,"expected end of exp argument");
            unsigned r=fresh();
            write("{ .param .b64 arg, result;\nst.param.b64 [arg], "); reg(a.reg,'d'); finish();
            imports |= 1u << Exp64;
            write("call (result), gpucc_math_exp, (arg);\nld.param.b64 ");
            reg(r,'d'); write(", [result];\n}\n");
            return {Double,r};
        }
        if ((module->externalMath && word(id,"rsqrtf")) || word(id,"log1pf") || word(id,"expf") || word(id,"__expf") || word(id,"logf") || word(id,"tanhf")) {
            if (module->strict) { fail("approximate math unavailable with --fp-strict"); return {}; }
            Value a=convert(expression(0,depth+1),Float);
            require(TK_RPAREN,"expected end of math argument");
            unsigned r=fresh();
            if (word(id,"log1pf") && !module->externalMath) {
                fail("log1pf requires --external-math"); return {};
            }
            if (module->externalMath) {
                // The bridge supplies the same toolkit functions as the
                // original kernels. Each call owns its parameter scope.
                write("{ .param .b32 arg, result;\n");
                write("st.param.b32 [arg], "); reg(a.reg); finish();
                write("call (result), gpucc_math_");
                const auto fn = word(id,"rsqrtf") ? RsqrtF : word(id,"log1pf") ? Log1pF :
                                word(id,"tanhf") ? TanhF : word(id,"logf") ? LogF :
                                word(id,"__expf") ? FastExpF : ExpF;
                imports |= 1u << fn;
                write(mathName(fn));
                write(", (arg);\nld.param.b32 "); reg(r); write(", [result];\n}\n");
            } else if (word(id,"tanhf")) {
                // Hardware tanh has visible error after squaring a capped
                // activation. Use exp(-2|x|) to avoid overflow at saturation.
                unsigned t=fresh(), q=fresh();
                write("abs.f32 "); reg(t); comma(a.reg); finish();
                write("setp.lt.f32 %p"); number(q); comma(t); write(", 0f39800000;\n");
                write("mul.rn.f32 "); reg(t); comma(t); write(", 0fc038aa3b;\n");
                write("ex2.approx.f32 "); reg(t); comma(t); finish();
                write("sub.rn.f32 "); reg(r); write(", 0f3f800000"); comma(t); finish();
                write("add.rn.f32 "); reg(t); comma(t); write(", 0f3f800000;\n");
                write("div.rn.f32 "); reg(r); comma(r); comma(t); finish();
                write("copysign.f32 "); reg(r); comma(a.reg); comma(r); finish();
                write("selp.f32 "); reg(r); comma(a.reg); comma(r); write(", %p"); number(q); finish();
            } else if (word(id,"logf")) {
                write("lg2.approx.f32 "); reg(r); comma(a.reg); finish();
                write("mul.rn.f32 "); reg(r); comma(r); write(", 0f3f317218;\n");
            } else {
                write("mul.rn.f32 "); reg(r); comma(a.reg); write(", 0f3fb8aa3b;\n");
                write("ex2.approx.f32 "); reg(r); comma(r); finish();
            }
            return {Float,r};
        }
        if (word(id,"sqrt") || word(id,"sqrtf") || word(id,"rsqrtf")) {
            if (module->strict && word(id,"rsqrtf")) {
                fail("approximate rsqrtf unavailable with --fp-strict"); return {};
            }
            Type t=word(id,"sqrt")?Double:Float;
            Value arg=convert(expression(0,depth+1),t);
            require(TK_RPAREN,"expected end of square root");
            unsigned r=fresh();
            write(t==Double?"sqrt.rn.f64 ":word(id,"sqrtf")?"sqrt.rn.f32 ":"rsqrt.approx.f32 ");
            reg(r,bank(t)); comma(arg.reg,t); finish();
            return {t,r};
        }
        if (word(id,"__half2float")) {
            if (!match("__ushort_as_half")) fail("expected __ushort_as_half");
            require(TK_LPAREN,"expected half bits");
            Value bits=expression(0,depth+1);
            if (bits.type!=Int && bits.type!=UInt) fail("expected 32-bit integer half bits");
            require(TK_RPAREN,"expected end of half bits");
            require(TK_RPAREN,"expected end of half conversion");
            unsigned r=fresh();
            write("cvt.u16.u32 %h0"); comma(bits.reg); finish();
            write("cvt.f32.f16 "); reg(r); write(", %h0;\n");
            return {Float,r};
        }
        bool dbl=word(id,"fma") || word(id,"fmin") || word(id,"fmax");
        if (dbl || word(id,"__fmaf_rn") || word(id,"fmaxf") || word(id,"fminf") || word(id,"fmaf")) {
            Type t=dbl?Double:Float;
            Value a=convert(expression(0,depth+1),t);
            require(TK_COMMA,"expected second math argument");
            Value b=convert(expression(0,depth+1),t);
            bool fused=word(id,"__fmaf_rn") || word(id,"fma") || word(id,"fmaf");
            Value c{};
            if (fused) {
                require(TK_COMMA,"expected third fused argument");
                c=convert(expression(0,depth+1),t);
            }
            require(TK_RPAREN,"expected end of math intrinsic");
            unsigned r=fresh();
            write(fused?"fma.rn":(word(id,"fmaxf") || word(id,"fmax"))?"max":"min");
            write(suffix(t)); ch(' ');
            reg(r,bank(t)); comma(a.reg,t); comma(b.reg,t); if (fused) comma(c.reg,t); finish();
            return {t,r};
        }
        bool fullMask=word(id,"__shfl_xor");
        for (unsigned j=0;j<module->nadapters;++j) {
            if (!same(id,module->shuffleAdapters[j])) continue;
            if (fullMask) { fail("ambiguous shuffle adapter"); return {}; }
            fullMask=true;
        }
        bool up=word(id,"__shfl_up_sync"), down=word(id,"__shfl_down_sync");
        bool indexed=word(id,"__shfl_sync");
        if (word(id,"__shfl_xor_sync") || fullMask || up || down || indexed) {
            Value mask{};
            if (fullMask) {
                mask={UInt,fresh()};
                write("mov.u32 "); reg(mask.reg); write(", 0xffffffff;\n");
            } else {
                mask=expression(0,depth+1);
                require(TK_COMMA,"expected shuffle value");
            }
            Value value=expression(0,depth+1);
            require(TK_COMMA,"expected shuffle lane mask");
            Value lane=expression(0,depth+1);
            if (wide(mask.type) || wide(lane.type)) fail("shuffle control requires 32-bit arguments");
            if (mask.type==Float || lane.type==Float) fail("shuffle masks must be integral");
            unsigned width=32;
            if (take(TK_COMMA)) {
                if (kind()!=TK_INT || ts.d_val[pos]>32) { fail("invalid shuffle width"); return {}; }
                width=unsigned(ts.d_val[pos++]);
                if (!width || (width&(width-1))) { fail("invalid shuffle width"); return {}; }
            }
            require(TK_RPAREN,"expected end of shuffle");
            // PTX encodes the segment mask in bits 12:8 and the clamp in 4:0.
            unsigned control=((32-width)<<8)|(up?0:31);
            unsigned r=fresh(), lo=value.reg, hi=0;
            if (wide(value.type)) {
                lo=fresh(); hi=fresh();
                write("mov.b64 {"); reg(lo); comma(hi); write("}"); comma(value.reg,value.type); finish();
            }
            // Both halves of a 64-bit value must see the same participating lanes.
            for (unsigned part=0;part<(wide(value.type)?2u:1u);++part) {
                unsigned src=part?hi:lo;
                write(up?"shfl.sync.up.b32 ":down?"shfl.sync.down.b32 ":
                      indexed?"shfl.sync.idx.b32 ":"shfl.sync.bfly.b32 ");
                reg(wide(value.type)?src:r); comma(src); comma(lane.reg);
                write(", "); number(control); comma(mask.reg); finish();
            }
            if (wide(value.type)) {
                write("mov.b64 "); reg(r,'d'); write(", {"); reg(lo); comma(hi); write("};\n");
            }
            return {value.type,r};
        }
        return helper_call(id,depth,false);
    }
    __device__ Value helper_call(unsigned id,unsigned depth,bool discard) {
        const Function* f=find(id,Helper);
        if (!f) return {};
        if (!discard && f->result==Void) { fail("void helper used as a value"); return {}; }
        unsigned args[MaxArgs];
        for (unsigned i=0;i<f->argc;++i) {
            if (i) require(TK_COMMA,"expected another argument");
            const Decl& param=f->args[i];
            if (param.space==Scalar) args[i]=convert(expression(0,depth+1),param.type).reg;
            else {
                unsigned arg=identifier();
                if (!ok()) return {};
                auto* v=lookup(arg);
                if (!v || v->decl.space==Scalar || v->decl.space==SharedScalar || v->decl.type!=param.type ||
                    (v->decl.readonly && !param.readonly) || (v->decl.isVolatile && !param.isVolatile) ||
                    (param.isVolatile && v->decl.space==Local)) {
                    fail("incompatible device pointer argument"); return {};
                }
                if (v->decl.space==Local && requiresNonlocalPointer(f)) {
                    fail("local pointer passed to atomic helper or volatile helper"); return {};
                }
                // Helper pointers use generic addressing, including when
                // forwarded through another helper. Kernel params are global.
                args[i]=v->reg;
                if (v->decl.space!=Global || fn->role==Kernel) {
                    unsigned addr=fresh();
                    write(v->decl.space==Shared?"cvta.shared.u64 ":
                          v->decl.space==Local?"cvta.local.u64 ":"cvta.global.u64 ");
                    reg(addr,'d'); comma(v->reg,U64); finish();
                    args[i]=addr;
                }
            }
            if (!ok()) return {};
        }
        require(TK_RPAREN,"wrong device argument count");
        unsigned r=f->result==Void?0:fresh();
        if (f->forceInline) return inline_call(f,args,r);
        write("call ");
        if (f->result!=Void) { ch('('); reg(r,bank(f->result)); write("), "); }
        name(id); write(", (");
        for (unsigned i=0;i<f->argc;++i) { if(i) write(", "); reg(args[i],f->args[i].space==Scalar?bank(f->args[i].type):'d'); }
        write(");\n");
        return {f->result==U16?Int:f->result,r};
    }
    // Emit into the caller's register and label sequence. Only the
    // lexical scope and return continuation are local to this call.
    __device__ __noinline__ Value inline_call(const Function* callee,const unsigned* args,unsigned result) {
        if (inlineDepth>=8) { fail("inline nesting exceeds 8"); return {}; }
        const Function* caller=fn;
        unsigned resume=pos, limit=end, base=scopeBase, saved=nvars;
        unsigned prevReg=returnReg, prevLabel=returnLabel;
        fn=callee;
        pos=fn->begin; end=fn->end;
        scopeBase=nvars;
        ++inlineDepth;
        returnReg=result; returnLabel=label++;
        for (unsigned i=0;i<fn->argc && ok();++i) {
            const Decl& d=fn->args[i];
            unsigned dest=fresh();
            move(dest,{d.space==Scalar?d.type:U64,args[i]});
            bind(d,dest);
        }
        bool returned=false;
        while (pos<end && ok()) {
            returned=kind()==TK_RETURN;
            statement(0);
        }
        if (fn->result!=Void && !returned) fail("device helper requires a final return");
        mark(returnLabel);
        --inlineDepth;
        returnReg=prevReg; returnLabel=prevLabel;
        fn=caller; pos=resume; end=limit; scopeBase=base; nvars=saved;
        return {callee->result==U16?Int:callee->result,result};
    }
    // Flatten nested and C++17 qualified namespaces to the same path.
    // Every enclosing brace must be a namespace (never a class or function).
    __device__ int namespacePath(unsigned tok, unsigned* path) const {
        int nesting=ts.d_depth[tok];
        if (nesting<0 || nesting>16) return -1;
        unsigned braces[16]={};
        for (unsigned i=0;i<module->namespaceCount;++i) {
            unsigned b=module->namespaceBraces[i];
            int level=ts.d_depth[b];
            if (level>=0 && level<nesting && b<tok && tok<ts.d_match[b]) braces[level]=b;
        }
        int size=0;
        for (int i=0;i<nesting;++i) {
            if (!braces[i]) return -1;
            unsigned j=braces[i]-1;
            // The namespace keyword itself represents an anonymous component.
            if (!word(j,"namespace")) while (j>=3 && ts.d_kind[j-1]==TK_COLON &&
                                             ts.d_kind[j-2]==TK_COLON) j-=3;
            for (;j<braces[i];j+=3) {
                if (size==16) return -1;
                path[size++]=j;
            }
        }
        return size;
    }
    __device__ __noinline__ unsigned namedConstant(unsigned id, unsigned context) {
        // Large host headers need no complete index when a selected kernel
        // uses only parameters and locals. Never search a truncated index.
        if (module->nconstants>MaxVars) { fail("too many constants for named extraction"); return 0; }
        unsigned use[16], decl[16], best=0;
        int depth=-1, nearest=-1;
        bool duplicate=false;
        for (unsigned i=0;i<module->nconstants;++i) {
            unsigned tok=module->constants[i];
            if (tok>=context || !same(tok,id)) continue;
            if (!module->namedExtraction) {
                if (module->scopeEnd[i]<=context) continue;
                if (best) duplicate=true;
                best=tok;
                continue;
            }
            if (module->namespaceCount>128) { fail("too many namespaces for named extraction"); return 0; }
            if (depth<0) depth=namespacePath(context,use);
            int n=namespacePath(tok,decl);
            if (n<0 || n>depth || n<nearest) continue;
            int k=0;
            while (k<n && same(use[k],decl[k])) ++k;
            if (k!=n) continue;
            duplicate=n==nearest;
            nearest=n;
            best=tok;
        }
        if (duplicate) fail("ambiguous constant");
        return best;
    }
    // Evaluate only referenced declarations. Resolve each dependency where
    // its initialiser was declared, independent of the kernel's local names.
    __device__ __noinline__ int constantExpr(unsigned context, int minPrec, unsigned depth, unsigned& budget) {
        if (depth>24 || !budget) { fail("constant expression too complex"); return 0; }
        --budget;
        long long x=0;
        if (take(TK_LPAREN)) {
            x=constantExpr(context,0,depth+1,budget);
            require(TK_RPAREN,"expected ')' in constant expression");
        } else if (kind()==TK_PLUS || kind()==TK_MINUS) {
            bool neg=kind()==TK_MINUS;
            ++pos;
            x=constantExpr(context,9,depth+1,budget);
            if (neg) x=-x;
        } else if (kind()==TK_INT) {
            bool single=pos==context+2 && pos+1<end && ts.d_kind[pos+1]==TK_SEMI;
            if (ts.d_val[pos]>INT32_MAX || (!single && (ts.d_flags[pos]&(TF_LONG|TF_LLONG|TF_UNSIGNED)))) {
                fail("expected signed int in constant expression"); return 0;
            }
            x=ts.d_val[pos++];
        } else if (kind()==TK_IDENT) {
            if (context==fn->name) {
                for (unsigned i=scopeBase;i<nvars;++i)
                    if (same(vars[i].decl.name,pos)) { fail("nonconstant array size"); return 0; }
            }
            unsigned tok=namedConstant(pos,context);
            if (!tok || same(context,pos)) { fail("unknown constant in initialiser"); return 0; }
            unsigned resume=pos+1;
            pos=tok+2;
            x=constantExpr(tok,0,depth+1,budget);
            require(TK_SEMI,"unsupported constant initialiser");
            pos=resume;
        } else { fail("unsupported constant initialiser"); return 0; }
        while (ok()) {
            if (x<INT32_MIN || x>INT32_MAX) { fail("constant expression overflow"); return 0; }
            unsigned op=kind();
            int prec=op==TK_PIPE?1:op==TK_AMP?2:op==TK_SHL || op==TK_SHR?3:
                     op==TK_PLUS || op==TK_MINUS?4:op==TK_STAR || op==TK_SLASH || op==TK_PERCENT?5:-1;
            if (prec<minPrec) break;
            ++pos;
            int y=constantExpr(context,prec+1,depth+1,budget);
            if (!ok()) return 0;
            if (op==TK_SLASH || op==TK_PERCENT) {
                if (!y) { fail("constant division by zero"); return 0; }
                if (x==INT32_MIN && y==-1) { fail("constant expression overflow"); return 0; }
                x=op==TK_SLASH?x/y:x%y;
            } else if (op==TK_SHL || op==TK_SHR) {
                if (y<0 || y>=32 || x<0) { fail("invalid constant shift"); return 0; }
                x=op==TK_SHL?x<<y:x>>y;
            } else if (op==TK_PLUS) x+=y;
            else if (op==TK_MINUS) x-=y;
            else if (op==TK_STAR) x*=y;
            else if (op==TK_AMP) x&=y;
            else x|=y;
        }
        return int(x);
    }
    __device__ __noinline__ Value constantValue(unsigned tok) {
        unsigned saved=pos, budget=256;
        pos=tok+2;
        int x=constantExpr(tok,0,0,budget);
        require(TK_SEMI,"unsupported constant initialiser");
        pos=saved;
        if (!ok()) return {};
        unsigned r=fresh();
        write("mov.b32 "); reg(r); write(", "); number(unsigned(x)); finish();
        return {Int,r};
    }
    // A cast changes only this access. Keep the original binding intact
    // for subsequent uses, including other expressions in the same store.
    __device__ Variable dereference() {
        bool cast=take(TK_LPAREN);
        bool readonly=false, isVolatile=false;
        Type target=Void;
        if (cast) {
            qualifiers(readonly,isVolatile);
            target=type();
            qualifiers(readonly,isVolatile);
            require(TK_STAR,"expected pointer cast");
            require(TK_RPAREN,"expected ')' after pointer cast");
        }
        unsigned id=identifier();
        if (!ok()) return {};
        auto* ptr=lookup(id);
        if (!ptr || ptr->decl.space!=Global) { fail("expected a pointer to dereference"); return {}; }
        Variable access=*ptr;
        if (cast) {
            if (target!=access.decl.type || (access.decl.readonly && !readonly) ||
                (access.decl.isVolatile && !isVolatile))
                fail("pointer cast must preserve element type and qualifiers");
            access.decl.readonly=readonly;
            access.decl.isVolatile=isVolatile;
        }
        return access;
    }
    __device__ Value primary(unsigned depth) {
        if (fn->role!=Launcher && take(TK_STAR)) {
            Variable ptr=dereference();
            if (!ok()) return {};
            return load_element(&ptr,ptr.reg);
        }
        if (take(TK_LPAREN)) {
            if (fn->role!=Launcher && match("int8_t")) {
                require(TK_RPAREN,"expected end of int8_t cast");
                Value a=expression(9,depth+1);
                if (floating(a.type) || a.type>=U8) { fail("expected integer for int8_t cast"); return {}; }
                a=convert(a,Int);
                unsigned r=fresh();
                // Extract and sign-extend the low byte before integer promotion.
                write("bfe.s32 "); reg(r); comma(a.reg); write(", 0, 8"); finish();
                return {Int,r};
            }
            if (fn->role!=Launcher && (kind()==TK_LONG || kind()==TK_INT_KW ||
                                       kind()==TK_UNSIGNED || kind()==TK_FLOAT_KW || kind()==TK_DOUBLE || word(pos,"std") || word(pos,"size_t") ||
                                       word(pos,"int64_t") || word(pos,"uint64_t") || word(pos,"int32_t") || word(pos,"uint32_t") || word(pos,"uint16_t"))) {
                Type target=type();
                require(TK_RPAREN,"expected end of cast");
                return convert(expression(9,depth+1),target);
            }
            Value a=expression(0,depth+1);
            require(TK_RPAREN,"expected ')'");
            return a;
        }
        if (fn->role==Launcher && take(TK_SIZEOF)) {
            require(TK_LPAREN,"expected sizeof(type)");
            Type t=type();
            if (t==Void || t>=U8) fail("unsupported sizeof operand");
            require(TK_RPAREN,"expected ')' after type");
            unsigned r=fresh();
            hostLet(r); number(width(t)); return hostEnd(r);
        }
        if (take(TK_MINUS)) {
            Value a=expression(9,depth+1);
            unsigned r=fresh();
            if (fn->role==Launcher) {
                hostLet(r); ch('-'); temp(a.reg); return hostEnd(r);
            }
            write(a.type==Double?"neg.f64 ":wide(a.type)?"neg.s64 ":a.type==Float ? "neg.f32 " : "neg.s32 "); reg(r,bank(a.type)); comma(a.reg,a.type); finish();
            return {a.type,r};
        }
        if (fn->role!=Launcher && take(TK_TILDE)) {
            Value a=expression(9,depth+1);
            if (floating(a.type) || a.type>=U8) { fail("bitwise not requires integer"); return {}; }
            unsigned r=fresh();
            write(wide(a.type)?"not.b64 ":"not.b32 "); reg(r,bank(a.type)); comma(a.reg,a.type); finish();
            return {a.type,r};
        }
        if (fn->role!=Launcher && take(TK_BANG)) {
            Value a=expression(9,depth+1);
            if (a.type>=U8) { fail("logical not requires scalar"); return {}; }
            unsigned r=fresh(), p=fresh();
            write("setp.eq"); write(suffix(a.type)); ch(' '); reg(p,'p'); comma(a.reg,a.type);
            write(floating(a.type)?", 0.0;\n":", 0;\n");
            write("selp.u32 "); reg(r); write(", 1, 0, "); reg(p,'p'); finish();
            return {Int,r};
        }
        if (kind()==TK_FLOAT || kind()==TK_INT) return literal();
        if (fn->role!=Launcher && (kind()==TK_INT_KW || kind()==TK_UNSIGNED ||
                                   kind()==TK_FLOAT_KW || kind()==TK_DOUBLE)) {
            Type target=type();
            require(TK_LPAREN,"expected '(' in scalar conversion");
            Value a=convert(expression(0,depth+1),target);
            require(TK_RPAREN,"expected ')' in scalar conversion");
            return a;
        }
        unsigned id=identifier();
        if (!ok()) return {};
        if (fn->role==Launcher && take(TK_DOT)) {
            auto* v=lookup(id);
            if (!v || v->decl.type!=Dim) { fail("expected a dim3 value"); return {}; }
            unsigned axis=identifier(), r=fresh();
            if (!(word(axis,"x") || word(axis,"y") || word(axis,"z"))) {
                fail("expected dim3 component x, y or z");
                return {};
            }
            hostLet(r); ch('a'); number(v->reg); ch('.'); name(axis);
            return hostEnd(r);
        }
        if (fn->role==Launcher && (kind()==TK_LPAREN || kind()==TK_LBRACK)) {
            fail("expected scalar launch expression");
            return {};
        }
        if (word(id,"std") && pos+2<end && kind()==TK_COLON && ts.d_kind[pos+1]==TK_COLON &&
            (word(pos+2,"min") || word(pos+2,"max") || word(pos+2,"clamp"))) {
            pos+=2;
            unsigned op=identifier();
            bool clamp=word(op,"clamp");
            require(TK_LPAREN,"expected '(' after standard algorithm");
            Value a=expression(0,depth+1);
            require(TK_COMMA,"expected second algorithm argument");
            Value b=expression(0,depth+1), c{};
            if (clamp) {
                require(TK_COMMA,"expected clamp upper bound");
                c=expression(0,depth+1);
            }
            require(TK_RPAREN,"expected end of standard algorithm");
            if (!ok()) return {};
            if (a.type!=b.type || (clamp && a.type!=c.type) ||
                !(a.type==Int || a.type==UInt || floating(a.type) || a.type==I64 || a.type==U64)) {
                fail("standard algorithm requires matching scalar types"); return {};
            }
            Value result=orderedChoice(a,b,word(op,"min"));
            if (clamp) result=orderedChoice(result,c,true);
            if (floating(a.type)) {
                // A fused min/max sequence may canonicalise NaNs. Select
                // the original bits explicitly for an unordered first input.
                unsigned p=fresh();
                write("setp.nan"); write(suffix(a.type)); ch(' ');
                reg(p,'p'); comma(a.reg,a.type); comma(a.reg,a.type); finish();
                write(wide(a.type)?"selp.b64 ":"selp.b32 ");
                reg(result.reg,bank(a.type)); comma(a.reg,a.type); comma(result.reg,a.type);
                write(", "); reg(p,'p'); finish();
            }
            return result;
        }
        if (word(id,"static_cast")) {
            require(TK_LT,"expected cast type");
            Type t=type();
            if (t==Void || t>=U8) fail("unsupported static_cast target");
            require(TK_GT,"expected end of cast type");
            require(TK_LPAREN,"expected cast argument");
            Value value=convert(expression(0,depth+1),t);
            require(TK_RPAREN,"expected end of cast");
            return value;
        }
        if (word(id,"std") || word(id,"size_t")) {
            pos=id;
            Type target=type();
            require(TK_LPAREN,"expected size_t conversion");
            Value value=convert(expression(0,depth+1),target);
            require(TK_RPAREN,"expected end of size_t conversion");
            return value;
        }
        if (fn->templateParam && same(id,fn->templateParam)) {
            unsigned r=fresh();
            write("mov.u32 "); reg(r); write(", "); number(fn->templateArg); finish();
            return {Int,r};
        }
        if (take(TK_DOT)) {
            for (unsigned j=scopeBase;j<nvars;++j) {
                const Variable& v=vars[j];
                if (v.decl.space!=Scalar || !vectorN(v.decl.type) || !same(id,v.decl.name)) continue;
                unsigned maxL=vecLanes(v.decl.type);
                unsigned lane=match("x")?0:match("y")?1:match("z")?2:match("w")?3:4;
                if (lane>=maxL) fail(maxL==2?"expected vector component x or y":"expected vector component x, y, z or w");
                return {component(v.decl.type),v.reg+lane};
            }
            return special(id);
        }
        if (take(TK_LPAREN)) return call(id,depth);
        if (module->nconstants) {
            bool local=false;
            for (unsigned i=scopeBase;i<nvars;++i)
                if (same(vars[i].decl.name,id)) local=true;
            unsigned tok=local?0:namedConstant(id,fn->name);
            if (!ok()) return {};
            if (tok) return constantValue(tok);
        }
        auto* v=lookup(id);
        if (!v) return {};
        if (fn->role==Launcher) {
            if (v->decl.space!=Scalar || (v->decl.type!=Int && v->decl.type!=UInt))
                fail("expected integral launch parameter");
            unsigned r=fresh();
            hostLet(r); ch('a'); number(v->reg); return hostEnd(r);
        }
        if (v->decl.space==Scalar && vectorN(v->decl.type)) { fail("expected scalar expression"); return {}; }
        if (v->decl.space==WordPair || v->decl.space==PackedHalves) { fail("expected packed component"); return {}; }
        if (v->decl.space==Scalar) return {v->decl.type==U16 || v->decl.type==U8?Int:v->decl.type,v->reg};
        if (v->decl.space==SharedScalar) return load_element(v,v->reg);
        if (v->decl.space==Global && kind()==TK_QUEST) return {U64,v->reg};
        return load_element(v,address(*v,depth));
    }
    __device__ void memory_op(const Decl& d, bool store) {
        write(store?"st":"ld");
        if (d.isVolatile) write(".volatile");
        // Helper parameters carry generic addresses, including shared pointers.
        if (d.space==Local) write(".local");
        else if (d.space==Shared || d.space==SharedScalar) write(".shared");
        else if (fn->role!=Helper) write(".global");
        if (vector4(d.type)) write(".v4.b32 ");
        else if (vector2(d.type)) write(".v2.b32 ");
        else if (d.space==Global && d.type>=U8) write(d.type==I8?".s8 ":d.type==U8?".u8 ":".u16 ");
        else write(wide(d.type)?".b64 ":".b32 ");
    }
    __device__ Value load_element(const Variable* v, unsigned ptr) {
        if (vectorN(v->decl.type)) { fail("expected scalar expression"); return {}; }
        unsigned r=fresh();
        memory_op(v->decl,false);
        reg(r,bank(v->decl.type)); write(", ["); reg(ptr,'d'); write("];\n");
        return {v->decl.type==U8 || v->decl.type==I8 || v->decl.type==U16?Int:v->decl.type,r};
    }
    __device__ int precedence(unsigned op) {
        if (op==TK_STAR || op==TK_SLASH || op==TK_PERCENT) return 9;
        if (op==TK_PLUS || op==TK_MINUS) return 8;
        // The lexer represents a launch terminator as TK_SHR followed by TK_GT.
        if (op==TK_SHR || op==TK_SHL) return fn->role==Launcher ? -1 : 7;
        if (op>=TK_LT && op<=TK_GE) return 6;
        if (op==TK_EQ || op==TK_NE) return 5;
        if (op==TK_AMP) return 4;
        if (fn->role!=Launcher && op==TK_CARET) return 3;
        if (fn->role!=Launcher && op==TK_PIPE) return 2;
        if (fn->role!=Launcher && op==TK_LAND) return 1;
        if (fn->role!=Launcher && op==TK_LOR) return 0;
        return -1;
    }
    __device__ Type arithmetic_type(Type a,Type b) {
        return a==Double || b==Double ? Double :
               a==Float || b==Float ? Float :
               a==U64 || b==U64 ? U64 : a==I64 || b==I64 ? I64 : a==UInt || b==UInt ? UInt : Int;
    }
    __device__ Value binary(unsigned op, Value a, Value b) {
        bool shift=op==TK_SHL || op==TK_SHR;
        if ((shift || op==TK_AMP || op==TK_CARET || op==TK_PIPE) && (fn->role==Launcher || floating(a.type) || floating(b.type))) {
            fail("bit operations require device integers");
            return {};
        }
        if (fn->role==Launcher) {
            unsigned r=fresh();
            if (op==TK_SLASH || op==TK_PERCENT) {
                write("    if (!"); temp(b.reg); write(") return CUDA_ERROR_INVALID_VALUE;\n");
            }
            hostLet(r); temp(a.reg);
            write(op==TK_PLUS ? "+" : op==TK_MINUS ? "-" : op==TK_STAR ? "*" :
                  op==TK_SLASH ? "/" : op==TK_PERCENT ? "%" : op==TK_LT ? "<" :
                  op==TK_LE ? "<=" : op==TK_GT ? ">" : op==TK_GE ? ">=" : op==TK_EQ ? "==" : "!=");
            temp(b.reg); return hostEnd(r);
        }
        Type t=shift?a.type:arithmetic_type(a.type,b.type);
        a=convert(a,t); b=convert(b,shift?UInt:t);
        unsigned r=fresh();
        bool compare=precedence(op)==5 || precedence(op)==6;
        unsigned begin=used;
        if (compare) {
            write("setp.");
            write(op==TK_LT ? "lt" : op==TK_LE ? "le" : op==TK_GT ? "gt" :
                  op==TK_GE ? "ge" : op==TK_EQ ? "eq" : floating(t) ? "neu" : "ne");
        } else {
            if (op==TK_PERCENT && floating(t)) fail("floating point remainder is unsupported");
            write(op==TK_PIPE?"or":op==TK_CARET?"xor":op==TK_AMP?"and":op==TK_SHL?"shl":op==TK_SHR?"shr":
                  op==TK_PLUS ? (floating(t) ? "add.rn" : "add") :
                  op==TK_MINUS ? (floating(t) ? "sub.rn" : "sub") :
                  op==TK_STAR ? (floating(t) ? "mul.rn" : "mul.lo") :
                  op==TK_SLASH ? (floating(t) ? "div.rn" : "div") : "rem");
        }
        write(op==TK_SHL || op==TK_AMP || op==TK_CARET || op==TK_PIPE ? (wide(t)?".b64":".b32") : suffix(t));
        ch(' '); reg(r,compare?'p':bank(t)); comma(a.reg,a.type); comma(b.reg,b.type); finish();
        if (op==TK_STAR && floating(t)) product={r,a.reg,b.reg,begin,used};
        if (compare) {
            write("selp.u32 "); reg(r); write(", 1, 0, "); reg(r,'p'); finish();
        }
        return {compare?Int:t,r};
    }
    __device__ __noinline__ Value expression(int minPrec, unsigned depth) {
        if (depth>24) fail("expression nesting exceeds 24");
        if (!ok()) return {};
        Value a{};
        // Keep a named pointer out of integer arithmetic. Only consume
        // these three tokens together at equality precedence.
        if (fn->role!=Launcher && pos+2<end && minPrec<=5 &&
            (ts.d_kind[pos+1]==TK_EQ || ts.d_kind[pos+1]==TK_NE) &&
            (word(pos,"nullptr") || word(pos+2,"nullptr"))) {
            unsigned id=word(pos,"nullptr")?pos+2:pos;
            auto* ptr=lookup(id);
            if (!ptr || ptr->decl.space!=Global) { fail("nullptr comparison requires a pointer"); return {}; }
            unsigned op=ts.d_kind[pos+1], r=fresh();
            pos+=3;
            if (precedence(kind())>5) { fail("expected simple pointer comparison"); return {}; }
            write(op==TK_EQ?"setp.eq.u64 ":"setp.ne.u64 "); reg(r,'p'); comma(ptr->reg,U64); write(", 0;\n");
            write("selp.u32 "); reg(r); write(", 1, 0, "); reg(r,'p'); finish();
            a={Int,r};
        } else a=primary(depth);
        while (ok() && precedence(kind())>=minPrec) {
            unsigned op=kind(); ++pos;
            if (op==TK_LAND || op==TK_LOR) {
                // Do not speculate a guarded memory load on the skipped arm.
                if (floating(a.type) || a.type>=U8) { fail("expected integer logical operand"); return {}; }
                unsigned done=label++, r=fresh(), p=fresh();
                write("mov.u32 "); reg(r); write(op==TK_LAND?", 0;\n":", 1;\n");
                write(op==TK_LAND?"setp.eq":"setp.ne"); write(suffix(a.type)); ch(' ');
                reg(p,'p'); comma(a.reg,a.type); write(", 0;\n@"); reg(p,'p');
                write(" bra L"); number(done); finish();
                ++guardedDepth;
                Value rhs=expression(precedence(op)+1,depth+1);
                --guardedDepth;
                if (floating(rhs.type) || rhs.type>=U8) { fail("expected integer logical operand"); return {}; }
                write("setp.ne"); write(suffix(rhs.type)); ch(' '); reg(p,'p'); comma(rhs.reg,rhs.type); write(", 0;\n");
                write("selp.u32 "); reg(r); write(", 1, 0, "); reg(p,'p'); finish();
                mark(done);
                a={Int,r};
                continue;
            }
            Value b=expression(precedence(op)+1,depth+1);
            if (ok()) a=binary(op,a,b);
        }
        if (ok() && minPrec==0 && fn->role!=Launcher && take(TK_QUEST)) {
            // Evaluate exactly one arm. Emit the true conversion after both
            // types are known, without evaluating either expression twice.
            if (a.type>=U8) { fail("expected scalar condition"); return {}; }
            unsigned otherwise=label++, assignTrue=label++, done=label++, p=fresh(), r=fresh();
            write("setp.eq"); write(suffix(a.type)); ch(' '); reg(p,'p'); comma(a.reg,a.type);
            write(", 0;\n@"); reg(p,'p'); write(" bra L"); number(otherwise); finish();
            ++guardedDepth;
            Value yes=expression(0,depth+1);
            require(TK_COLON,"expected ':' after conditional arm");
            jump(assignTrue);
            mark(otherwise);
            Value no=expression(0,depth+1);
            --guardedDepth;
            if (!ok()) return {};
            if (yes.type>=U8 || no.type>=U8) { fail("unsupported conditional type"); return {}; }
            Type t=arithmetic_type(yes.type,no.type);
            move(r,convert(no,t));
            jump(done);
            mark(assignTrue);
            move(r,convert(yes,t));
            mark(done);
            a={t,r};
        }
        return a;
    }
    __device__ uint64_t arrayExtent() {
        if (kind()==TK_INT && pos+1<end && ts.d_kind[pos+1]==TK_RBRACK)
            return ts.d_val[pos++];
        unsigned budget=256;
        int n=constantExpr(fn->name,0,0,budget);
        return n>0?unsigned(n):0;
    }
    __device__ void local_array(unsigned r,Type t,unsigned depth) {
        uint64_t extent=arrayExtent();
        if (!extent || extent>4096/width(t)) {
            fail("invalid local array size"); return;
        }
        unsigned n=unsigned(extent);
        require(TK_RBRACK,"expected ']' after local size");
        write(wide(t)?".local .align 8 .b64 local":".local .align 4 .b32 local");
        number(r); ch('['); number(n); write("];\nmov.u64 "); reg(r,'d');
        write(", local"); number(r); finish();
        if (!take(TK_ASSIGN)) return;
        require(TK_LBRACE,"expected local array initializer");
        unsigned i=0;
        while (ok() && kind()!=TK_RBRACE) {
            if (i==n) { fail("too many local array initializers"); return; }
            Value value=convert(expression(0,depth+1),t);
            write(wide(t)?"st.local.b64 [":"st.local.b32 [");
            reg(r,'d'); ch('+'); number(width(t)*i++); ch(']'); comma(value.reg,t); finish();
            if (!take(TK_COMMA)) break;
        }
        require(TK_RBRACE,"expected end of local array initializer");
        // C++ aggregate initialisation zeroes every omitted element.
        if (ok() && i<n) {
            unsigned ptr=fresh(), left=fresh(), loop=label++, p=fresh();
            write("add.u64 "); reg(ptr,'d'); comma(r,U64); write(", "); number(i*width(t)); finish();
            write("mov.u32 "); reg(left); write(", "); number(n-i); finish();
            mark(loop);
            write(wide(t)?"st.local.b64 [":"st.local.b32 ["); reg(ptr,'d'); write("], 0;\n");
            write("add.u64 "); reg(ptr,'d'); comma(ptr,U64); write(", "); number(width(t)); finish();
            write("sub.u32 "); reg(left); comma(left); write(", 1;\nsetp.ne.u32 ");
            reg(p,'p'); comma(left); write(", 0;\n@"); reg(p,'p'); write(" bra L"); number(loop); finish();
        }
    }
    __device__ void packed_declaration(unsigned depth) {
        bool words=word(pos,"uint2");
        ++pos;
        unsigned id=identifier();
        require(TK_ASSIGN,"expected packed initializer");
        require(TK_STAR,"expected packed load");
        if (!match("reinterpret_cast")) fail("expected packed reinterpret_cast");
        require(TK_LT,"expected packed type"); require(TK_CONST,"expected const packed pointer");
        if (!match(words?"uint2":"__half2")) fail("packed type mismatch");
        require(TK_STAR,"expected packed pointer"); require(TK_GT,"expected end of cast");
        require(TK_LPAREN,"expected packed source");
        if (!words) require(TK_AMP,"expected component address");
        unsigned src=identifier();
        if (!ok()) return;
        auto* v=lookup(src);
        if (!v) return;
        unsigned r=v->reg;
        if (words) {
            if (v->decl.space!=Global || v->decl.type!=U16 || v->decl.isVolatile) {
                fail("expected nonvolatile uint16_t pointer"); return;
            }
            unsigned ptr=v->reg;
            if (take(TK_PLUS)) ptr=offset(*v,expression(0,depth+1));
            r=fresh(); fresh();
            write("ld.global.v2.b32 {"); reg(r); comma(r+1); write("}, ["); reg(ptr,'d'); write("];\n");
        } else {
            if (v->decl.space!=WordPair) { fail("expected uint2 component"); return; }
            require(TK_DOT,"expected word component");
            if (match("y")) ++r;
            else if (!match("x")) fail("expected word component x or y");
        }
        require(TK_RPAREN,"expected end of packed load"); require(TK_SEMI,"expected ';'");
        if (ok()) bind({id,UInt,words?WordPair:PackedHalves,true},r);
    }
    __device__ void declaration(unsigned depth) {
        bool dynamic=take(TK_EXTERN);
        bool shared=match("__shared__");
        if (dynamic && (!shared || fn->role!=Kernel)) {
            fail("expected extern __shared__ in kernel");
            return;
        }
        bool readonly=false, isVolatile=false;
        qualifiers(readonly,isVolatile);
        if (!shared && readonly && !isVolatile &&
            (word(pos,"__half2") || (word(pos,"uint2") && pos+3<end && ts.d_kind[pos+2]==TK_ASSIGN && ts.d_kind[pos+3]==TK_STAR))) {
            packed_declaration(depth); return;
        }
        Type t=match("int8_t")?I8:type();
        qualifiers(readonly,isVolatile);
        bool pointer=take(TK_STAR);
        if (isVolatile && !pointer) { fail("volatile requires a global pointer"); return; }
        if (t==Void || (shared && (pointer || t>=U8)) || (t>=U8 && t!=U16 && !pointer && !vectorN(t) && !(t==U8 && readonly)))
            fail("unsupported variable type");
        unsigned id=identifier();
        if (!ok()) return;
        if (vectorN(t) && !pointer) {
            require(TK_ASSIGN,"vector declaration requires initialization");
            unsigned value=vector_source(t,depth);
            require(TK_SEMI,"expected ';' after vector declaration");
            if (ok()) bind({id,t,Scalar,readonly},value);
            return;
        }
        unsigned r=fresh();
        // A full-width memcpy immediately after a scalar declaration
        // initialises the value from its object representation.
        if (!pointer && !shared && !readonly && (t==UInt || t==Float) && take(TK_SEMI)) {
            if (!match("std")) { fail("expected std::memcpy initialisation"); return; }
            require(TK_COLON,"expected std::memcpy"); require(TK_COLON,"expected std::memcpy");
            if (!match("memcpy")) { fail("expected std::memcpy"); return; }
            require(TK_LPAREN,"expected '('"); require(TK_AMP,"expected destination address");
            unsigned dest=identifier();
            if (!ok() || !same(dest,id)) { fail("wrong memcpy destination"); return; }
            require(TK_COMMA,"expected source"); require(TK_AMP,"expected source address");
            unsigned src=identifier();
            if (!ok()) return;
            Variable* v=lookup(src);
            if (!v || v->decl.space!=Scalar || width(v->decl.type)!=4) { fail("expected 32-bit memcpy source"); return; }
            require(TK_COMMA,"expected size");
            if (kind()!=TK_INT || ts.d_val[pos]!=4) { fail("expected four-byte memcpy"); return; }
            ++pos;
            require(TK_RPAREN,"expected ')'"); require(TK_SEMI,"expected ';'");
            move(r,{t,v->reg});
            bind({id,t,Scalar,false},r);
            return;
        }
        bool uniform=false;
        if (pointer) {
            require(TK_ASSIGN,"pointer alias requires initialization");
            bool signedView=t==I8;
            if (signedView) {
                if (!readonly || !match("reinterpret_cast")) fail("expected read-only signed byte view");
                require(TK_LT,"expected byte type"); require(TK_CONST,"expected const byte pointer");
                if (!match("int8_t")) fail("expected int8_t");
                require(TK_STAR,"expected byte pointer"); require(TK_GT,"expected end of byte type");
                require(TK_LPAREN,"expected byte source");
            }
            unsigned base=identifier();
            if (!ok()) return;
            auto* v=lookup(base);
            if (!v || v->decl.space!=Global || v->decl.type!=(signedView?U8:t) || (v->decl.readonly && !readonly) ||
                (v->decl.isVolatile && !isVolatile)) {
                fail("incompatible global pointer alias");
                return;
            }
            if (take(TK_PLUS)) r=offset(*v,expression(0,depth+1));
            else move(r,{U64,v->reg});
            if (signedView) require(TK_RPAREN,"expected end of signed byte view");
        } else if (!shared && take(TK_LBRACK)) {
            local_array(r,t,depth);
            bind({id,t,Local,readonly},r);
            require(TK_SEMI,"expected ';' after local array");
            return;
        } else if (dynamic) {
            require(TK_LBRACK,"expected unsized dynamic shared array");
            require(TK_RBRACK,"expected unsized dynamic shared array");
            write("mov.u64 "); reg(r,'d'); write(", $gpucc_dynamic;\n");
        } else if (shared) {
            bool array=take(TK_LBRACK);
            uint64_t n=array?arrayExtent():1;
            unsigned size=width(t);
            sharedBytes=(sharedBytes+size-1)&~(size-1);
            if (!n || n>(49152-sharedBytes)/size) { fail("invalid static shared memory size"); return; }
            sharedBytes+=unsigned(n*size);
            if (array) require(TK_RBRACK,"expected ']'");
            write(wide(t)?".shared .align 8 .b64 tile":".shared .align 4 .b32 tile"); number(r); ch('['); number(unsigned(n)); write("];\n");
            write("mov.u64 "); reg(r,'d'); write(", tile"); number(r); finish();
            if (!array) {
                require(TK_SEMI,"expected ';' after shared scalar");
                bind({id,t,SharedScalar,readonly},r);
                return;
            }
        } else {
            require(TK_ASSIGN,"scalar declaration requires initialization");
            uniform=readonly && pos+3<end && word(pos,"blockIdx") && ts.d_kind[pos+1]==TK_DOT &&
                    ts.d_kind[pos+3]==TK_SEMI;
            Value a=convert(expression(0,depth+1),t);
            move(r,a);
        }
        bind({id,t,pointer?Global:shared?Shared:Scalar,readonly,isVolatile},r);
        if (ok()) vars[nvars-1].uniform=uniform;
        while (ok() && !pointer && !shared && take(TK_COMMA)) {
            id=identifier();
            require(TK_ASSIGN,"scalar declaration requires initialization");
            r=fresh();
            move(r,convert(expression(0,depth+1),t));
            bind({id,t,Scalar,readonly},r);
        }
        require(TK_SEMI,"expected ';' after declaration");
    }
    __device__ Type component(Type t) { return (t==Float4 || t==Float2)?Float:(t==Int4 || t==Int2)?Int:UInt; }
    __device__ void vector_regs(unsigned r, unsigned lanes=4) {
        ch('{'); reg(r);
        for (unsigned i=1;i<lanes;++i) comma(r+i);
        ch('}');
    }
    // Allocate the entire result before evaluating indices or components.
    // This preserves the old lanes in v = make_float4(v.w,...,v.x).
    __device__ unsigned vector_source(Type t,unsigned depth) {
        unsigned lanes=vecLanes(t);
        unsigned r=fresh();
        for (unsigned i=1;i<lanes;++i) fresh();
        const char* ctorName =
            t==Float4?"make_float4":t==Int4?"make_int4":t==UInt4?"make_uint4":
            t==Float2?"make_float2":t==Int2?"make_int2":"make_uint2";
        if (match(ctorName)) {
            require(TK_LPAREN,"expected vector constructor");
            for (unsigned i=0;i<lanes && ok();++i) {
                if (i) require(TK_COMMA,lanes==4?"expected four vector components":"expected two vector components");
                move(r+i,convert(expression(0,depth+1),component(t)));
            }
            require(TK_RPAREN,"expected end of vector constructor");
            return r;
        }
        bool cast=match("const_cast"), readonly=false, isVolatile=false;
        if (cast) {
            require(TK_LT,"expected vector pointer type");
            qualifiers(readonly,isVolatile);
            if (type()!=t) fail("const_cast cannot change vector element type");
            qualifiers(readonly,isVolatile);
            require(TK_STAR,"expected vector pointer");
            require(TK_GT,"expected end of vector pointer type");
            require(TK_LPAREN,"expected pointer operand");
        }
        unsigned id=identifier();
        if (!ok()) return r;
        auto* v=lookup(id);
        if (!v || v->decl.type!=t) { fail("incompatible vector source"); return r; }
        if (!cast && v->decl.space==Scalar) {
            for (unsigned i=0;i<lanes;++i) move(r+i,{component(t),v->reg+i});
            return r;
        }
        if (v->decl.space!=Global) { fail("expected global vector pointer"); return r; }
        Decl access=v->decl;
        if (cast) {
            require(TK_RPAREN,"expected end of pointer operand");
            access.isVolatile=isVolatile;
        }
        unsigned ptr=address(*v,depth);
        memory_op(access,false); vector_regs(r,lanes); write(", ["); reg(ptr,'d'); write("];\n");
        return r;
    }
    __device__ void assignment(unsigned depth) {
        bool deref=take(TK_STAR);
        Variable access{};
        if (deref) access=dereference();
        unsigned id=deref?access.decl.name:identifier();
        if (!ok()) return;
        if (!deref && take(TK_COLON)) {
            require(TK_COLON,"expected qualified device call");
            unsigned name=identifier(), target=0;
            if (!ok()) return;
            for (unsigned j=0;j<module->nintrinsics;++j) {
                unsigned tok=module->intrinsics[j];
                if (!same(name,tok)) continue;
                if (target) fail("ambiguous device intrinsic");
                target=tok;
            }
            if (!target || module->sm<90) { fail("unknown or unsupported device intrinsic"); return; }
            require(TK_LPAREN,"expected intrinsic call");
            require(TK_RPAREN,"expected no arguments");
            require(TK_SEMI,"expected ';'");
            write(word(target+7,"\"griddepcontrol.wait;\"")?"griddepcontrol.wait;\n":"griddepcontrol.launch_dependents;\n");
            return;
        }
        if (!deref && kind()==TK_LPAREN) {
            if (auto op=atomicOp(id)) {
                ++pos;
                atomicCall(id,op,depth);
                require(TK_SEMI,"expected ';' after atomic call");
                return;
            }
        }
        if (!deref && (word(id,"__threadfence") || word(id,"__threadfence_system") || word(id,"__threadfence_block"))) {
            require(TK_LPAREN,"expected '('"); require(TK_RPAREN,"expected ')'");
            require(TK_SEMI,"expected ';'");
            write(word(id,"__threadfence_system")?"membar.sys;\n":
                  word(id,"__threadfence_block")?"membar.cta;\n":"membar.gl;\n");
            return;
        }
        if (!deref && word(id,"__syncthreads")) {
            if (divergentDepth || kernelExit || (fn->role==Helper && depth))
                fail("barrier requires block-uniform control flow");
            require(TK_LPAREN,"expected '('"); require(TK_RPAREN,"expected ')'");
            require(TK_SEMI,"expected ';'"); write("bar.sync 0;\n");
            return;
        }
        if (!deref && take(TK_LPAREN)) {
            if (word(id,"__nanosleep")) {
                if (module->sm<70) { fail("__nanosleep requires sm_70 or newer"); return; }
                Value ns=convert(expression(0,depth+1),UInt);
                require(TK_RPAREN,"expected one nanosleep argument");
                write("nanosleep.u32 "); reg(ns.reg); finish();
            } else if (word(id,"__gpucc_mma_m16n8k16_f16") || word(id,"__gpucc_mma_m16n8k16_f32") ||
                       word(id,"__gpucc_mma_m16n8k16_bf16") || word(id,"__gpucc_mma_m16n8k8_tf32")) {
                // Warp-synchronous Tensor Core MMA (SM 80+ / SM 86 / SM 120).
                // On Ampere RTX 30 series (SM 86), FP16 accumulate unlocks full 2x Tensor Core throughput.
                if (module->sm<80) { fail("Tensor Core mma.sync requires sm_80 or newer"); return; }
                bool isF16=word(id,"__gpucc_mma_m16n8k16_f16");
                bool isBF16=word(id,"__gpucc_mma_m16n8k16_bf16");
                bool isTF32=word(id,"__gpucc_mma_m16n8k8_tf32");
                unsigned dstId=identifier();
                if (!ok()) return;
                Variable* dst=lookup(dstId);
                if (!dst || (dst->decl.space!=Local && dst->decl.space!=Global && dst->decl.space!=Shared) ||
                    dst->decl.readonly || dst->decl.type!=(isF16?UInt:Float)) {
                    fail("mma destination must be writable uint32_t or float array/pointer"); return;
                }
                unsigned a[4], b[2], c[4];
                for (unsigned i=0;i<4;++i) {
                    require(TK_COMMA,"expected mma A operand");
                    a[i]=convert(expression(0,depth+1),isTF32?Float:UInt).reg;
                }
                for (unsigned i=0;i<2;++i) {
                    require(TK_COMMA,"expected mma B operand");
                    b[i]=convert(expression(0,depth+1),isTF32?Float:UInt).reg;
                }
                unsigned nc=isF16?2u:4u;
                for (unsigned i=0;i<nc;++i) {
                    require(TK_COMMA,"expected mma C operand");
                    c[i]=convert(expression(0,depth+1),isF16?UInt:Float).reg;
                }
                require(TK_RPAREN,"expected ')' after mma arguments");
                unsigned d[4];
                for (unsigned i=0;i<nc;++i) d[i]=fresh();
                write(isF16  ? "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {"
                    : isBF16 ? "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {"
                    : isTF32 ? "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {"
                             : "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {");
                for (unsigned i=0;i<nc;++i) { if (i) write(", "); reg(d[i]); }
                write("}, {");
                for (unsigned i=0;i<4;++i) { if (i) write(", "); reg(a[i]); }
                write("}, {"); reg(b[0]); write(", "); reg(b[1]);
                write("}, {");
                for (unsigned i=0;i<nc;++i) { if (i) write(", "); reg(c[i]); }
                write("};\n");
                for (unsigned i=0;i<nc;++i) {
                    unsigned addr=fresh();
                    if (i==0) {
                        write("mov.u64 "); reg(addr,'d'); write(", "); reg(dst->reg,'d'); finish();
                    } else {
                        write("add.u64 "); reg(addr,'d'); write(", "); reg(dst->reg,'d'); write(", "); number(i*4); finish();
                    }
                    memory_op(dst->decl,true); ch('['); reg(addr,'d'); write("]"); comma(d[i]); finish();
                }
            } else {
                helper_call(id,depth,true);
            }
            require(TK_SEMI,"expected ';' after device call");
            return;
        }
        auto* v=deref?&access:lookup(id);
        if (!v) return;
        v->uniform=false;
        if (!deref && v->decl.space==Global && take(TK_ADD_ASSIGN)) {
            if (fn->role==Kernel)
                for (unsigned j=0;j<fn->argc;++j)
                    if (same(id,fn->args[j].name)) changedPointers|=1u<<j;
            unsigned shifted=offset(*v,expression(0,depth+1));
            require(TK_SEMI,"expected ';' after pointer increment");
            move(v->reg,{U64,shifted});
            return;
        }
        if (v->decl.readonly) fail("assignment through a const-qualified name");
        unsigned ptr=v->decl.space==Scalar ? 0 : (deref || v->decl.space==SharedScalar)?v->reg:address(*v,depth);
        if (vectorN(v->decl.type)) {
            unsigned lanes=vecLanes(v->decl.type);
            require(TK_ASSIGN,"expected vector assignment");
            unsigned src=vector_source(v->decl.type,depth);
            require(TK_SEMI,"expected ';' after vector assignment");
            if (v->decl.space==Scalar) {
                for (unsigned i=0;i<lanes;++i) move(v->reg+i,{component(v->decl.type),src+i});
            } else {
                memory_op(v->decl,true); ch('['); reg(ptr,'d'); write("], "); vector_regs(src,lanes); finish();
            }
            return;
        }
        unsigned compound=take(TK_ADD_ASSIGN)?TK_PLUS:take(TK_SUB_ASSIGN)?TK_MINUS:
                          take(TK_OR_ASSIGN)?TK_PIPE:take(TK_AND_ASSIGN)?TK_AMP:
                          take(TK_XOR_ASSIGN)?TK_CARET:take(TK_SHL_ASSIGN)?TK_SHL:
                          take(TK_SHR_ASSIGN)?TK_SHR:take(TK_MUL_ASSIGN)?TK_STAR:take(TK_DIV_ASSIGN)?TK_SLASH:0;
        Value lhs{};
        if (compound) {
            // Reuse the address so a subscript is evaluated only once.
            lhs=v->decl.space==Scalar ? Value{v->decl.type,v->reg} : load_element(v,ptr);
        } else require(TK_ASSIGN,"expected '='");
        Value a=expression(0,depth+1);
        // Match CUDA's default contraction for acc += x * y. Only the
        // immediately preceding temporary may be folded. An intervening
        // store, conversion or explicit intermediate retains its rounding.
        if (compound==TK_PLUS && module->contract && floating(a.type) && v->decl.type==a.type && product.end &&
            product.reg==a.reg && product.end==used && ok()) {
            used=product.begin;
            write("fma.rn"); write(suffix(a.type)); ch(' '); reg(a.reg,bank(a.type)); comma(product.left,a.type);
            comma(product.right,a.type); comma(lhs.reg,a.type); finish();
            product.end=0;
        } else if (compound) a=binary(compound,lhs,a);
        a=convert(a,v->decl.type==U8 || (v->decl.type==U16 && v->decl.space!=Scalar)?UInt:v->decl.type);
        if (v->decl.type>=Half && a.type!=v->decl.type) fail("expected matching half store");
        require(TK_SEMI,"expected ';' after assignment");
        if (v->decl.space==Scalar) {
            move(v->reg,a); return;
        } else {
            memory_op(v->decl,true); ch('[');
            reg(ptr,'d'); ch(']');
        }
        comma(a.reg,a.type); finish();
    }
    __device__ void branch_if_zero(unsigned l) {
        Value test{};
        Variable* ptr=nullptr;
        if (kind()==TK_IDENT && pos+1<end && ts.d_kind[pos+1]==TK_RPAREN)
            for (unsigned j=scopeBase;j<nvars;++j)
                if (vars[j].decl.space==Global && same(pos,vars[j].decl.name)) ptr=&vars[j];
        if (ptr) { test={U64,ptr->reg}; ++pos; }
        else test=expression(0,0);
        if (floating(test.type)) fail("expected an integral condition");
        unsigned p=fresh();
        write(wide(test.type)?"setp.eq.u64 ":"setp.eq.u32 "); reg(p,'p'); comma(test.reg,test.type); write(", 0;\n@");
        reg(p,'p'); write(" bra L"); number(l); finish();
    }
    __device__ void mark(unsigned l) { write("L"); number(l); write(":\n"); }
    __device__ void jump(unsigned l) { write("bra L"); number(l); finish(); }

    // Place the update before the body in PTX so parsing stays single-pass.
    // The initial branch bypasses the update on the first iteration.
    __device__ void for_loop(unsigned depth) {
        unsigned saved=nvars;
        require(TK_LPAREN,"expected '(' after for");
        if (kind()!=TK_LONG && kind()!=TK_INT_KW && kind()!=TK_UNSIGNED &&
            !word(pos,"int64_t") && !word(pos,"uint64_t") && !word(pos,"std") && !word(pos,"int32_t") && !word(pos,"uint32_t") && !word(pos,"size_t")) {
            fail("for requires an initialized integer iterator");
            return;
        }
        declaration(0);
        if (!ok()) return;
        const Variable& iterator=vars[saved];
        Type t=iterator.decl.type;
        if (iterator.decl.space!=Scalar) { fail("expected scalar iterator"); return; }
        unsigned test=label++, update=label++, done=label++;
        mark(test);
        branch_if_zero(done);
        require(TK_SEMI,"expected ';' after for condition");
        unsigned body=label++;
        jump(body);
        mark(update);
        bool prefix=take(TK_INC);
        unsigned id=identifier();
        if (!ok() || !same(iterator.decl.name,id)) {
            fail("for update must modify its iterator");
            return;
        }
        if (prefix || take(TK_INC)) {
            write(wide(t)?"add.s64 ":"add.u32 "); reg(iterator.reg,bank(t)); comma(iterator.reg,t); write(", 1;\n");
        } else {
            bool shift=take(TK_SHR_ASSIGN);
            if (!shift) require(TK_ADD_ASSIGN,"expected ++, += or >>= in for update");
            Value stride=expression(0,0);
            if (floating(stride.type)) fail("expected integral stride");
            move(iterator.reg,binary(shift?TK_SHR:TK_PLUS,{t,iterator.reg},stride));
        }
        require(TK_RPAREN,"expected ')' after for update");
        jump(test);
        mark(body);
        if (breakDepth>=8 || continueDepth>=8) { fail("loop nesting exceeds 8"); return; }
        breakStack[breakDepth++]=done;
        continueStack[continueDepth++]=update;
        statement(depth+1);
        --breakDepth; --continueDepth;
        jump(update);
        mark(done);
        nvars=saved;
    }

    __device__ void discard_branch() {
        if (kind()==TK_LBRACE) {
            unsigned close=ts.d_match[pos];
            if (close<=pos || close>=end) fail("invalid discarded block");
            else pos=close+1;
            return;
        }
        // Require braces around nested control flow to avoid consuming a dangling else.
        while (ok() && pos<end) {
            if (take(TK_SEMI)) return;
            if (kind()==TK_IF || kind()==TK_FOR || kind()==TK_ELSE ||
                kind()==TK_LBRACE || kind()==TK_RBRACE) break;
            ++pos;
        }
        fail("expected simple statement or block in discarded branch");
    }
    // An unchanged kernel pointer argument is uniform across a block.
    // The value stored at that address need not be uniform.
    __device__ bool uniform_pointer_guard() {
        if (fn->role!=Kernel || divergentDepth || kernelExit) return false;
        unsigned i=pos;
        while (i+3<end) {
            if (ts.d_kind[i+1]!=TK_EQ && ts.d_kind[i+1]!=TK_NE) return false;
            bool reversed=word(i,"nullptr");
            if (!reversed && !word(i+2,"nullptr")) return false;
            unsigned id=reversed?i+2:i;
            bool uniform=false;
            for (unsigned j=0;j<fn->argc;++j) {
                if (fn->args[j].space==Global && same(id,fn->args[j].name) &&
                    !(changedPointers&(1u<<j))) uniform=true;
            }
            if (!uniform) return false;
            i+=3;
            if (ts.d_kind[i]==TK_RPAREN) return true;
            if (ts.d_kind[i]!=TK_LAND && ts.d_kind[i]!=TK_LOR) return false;
            ++i;
        }
        return false;
    }
    __device__ bool uniform_scalar(unsigned id) {
        if (ts.d_kind[id]!=TK_IDENT) return false;
        for (unsigned i=nvars;i>scopeBase;--i)
            if (same(vars[i-1].decl.name,id)) return vars[i-1].uniform;
        return false;
    }
    // Prove the trip count from the header. Reject any use of the
    // iterator as an assignment target in the body, including nested loops.
    __device__ bool uniform_reduction() {
        unsigned i=pos+1;
        const auto* k=ts.d_kind;
        if (fn->role!=Kernel || i+15>=end || k[i]!=TK_LPAREN || k[i+1]!=TK_INT_KW ||
            k[i+2]!=TK_IDENT || k[i+3]!=TK_ASSIGN || !uniform_scalar(i+4) ||
            k[i+6]!=TK_INT || !((k[i+5]==TK_SLASH && ts.d_val[i+6]==2) ||
                                (k[i+5]==TK_SHR && ts.d_val[i+6]==1)) || k[i+7]!=TK_SEMI ||
            !same(i+2,i+8) || k[i+9]!=TK_GT || k[i+10]!=TK_INT || ts.d_val[i+10]!=0 ||
            k[i+11]!=TK_SEMI || !same(i+2,i+12) || k[i+13]!=TK_SHR_ASSIGN ||
            k[i+14]!=TK_INT || ts.d_val[i+14]!=1 || k[i+15]!=TK_RPAREN) return false;
        unsigned open=i+16;
        if (open>=end || k[open]!=TK_LBRACE || !ts.d_match) return false;
        unsigned close=ts.d_match[open];
        if (close<=open || close>=end) return false;
        for (unsigned j=open+1;j<close;++j) {
            if (k[j]==TK_RETURN || k[j]==TK_BREAK || k[j]==TK_CONTINUE) return false;
            if (k[j]!=TK_IDENT || !same(i+2,j)) continue;
            if (k[j-1]==TK_INC || k[j-1]==TK_DEC || k[j+1]==TK_INC || k[j+1]==TK_DEC ||
                (k[j+1]>=TK_ASSIGN && k[j+1]<=TK_OR_ASSIGN)) return false;
        }
        return true;
    }
    __device__ __noinline__ void statement(unsigned depth) {
        if (depth>8) fail("block nesting exceeds 8");
        if (!ok()) return;
        // Loop headers can diverge after the first iteration, even at depth zero.
        bool loop=kind()==TK_FOR || kind()==TK_WHILE || kind()==TK_DO;
        bool guarded=depth || loop || kind()==TK_SWITCH;
        bool divergentLoop=(loop && !(kind()==TK_FOR && uniform_reduction())) || kind()==TK_SWITCH;
        divergentDepth+=divergentLoop;
        guardedDepth+=guarded;
        statementBody(depth);
        guardedDepth-=guarded;
        divergentDepth-=divergentLoop;
    }
    __device__ __forceinline__ void statementBody(unsigned depth) {
        if (take(TK_SEMI)) return;
        if (kind()==TK_LPAREN && pos+2<end && ts.d_kind[pos+1]==TK_VOID &&
            ts.d_kind[pos+2]==TK_RPAREN) {
            pos+=3;
            expression(0,depth+1);
            require(TK_SEMI,"expected ';' after discarded expression");
            return;
        }
        if (take(TK_LBRACE)) {
            unsigned saved=nvars;
            while (pos<end && ok() && kind()!=TK_RBRACE) statement(depth+1);
            require(TK_RBRACE,"expected '}'");
            nvars=saved;
        } else if (take(TK_WHILE)) {
            unsigned test=label++, done=label++, saved=nvars;
            require(TK_LPAREN,"expected while condition");
            mark(test);
            branch_if_zero(done);
            require(TK_RPAREN,"expected end of while condition");
            if (breakDepth>=8 || continueDepth>=8) { fail("loop nesting exceeds 8"); return; }
            breakStack[breakDepth++]=done;
            continueStack[continueDepth++]=test;
            statement(depth+1);
            --breakDepth; --continueDepth;
            jump(test);
            mark(done);
            nvars=saved;
        } else if (take(TK_DO)) {
            unsigned body=label++, test=label++, done=label++, saved=nvars;
            if (breakDepth>=8 || continueDepth>=8) { fail("loop nesting exceeds 8"); return; }
            breakStack[breakDepth++]=done;
            continueStack[continueDepth++]=test;
            mark(body);
            statement(depth+1);
            --breakDepth; --continueDepth;
            mark(test);
            require(TK_WHILE,"expected while after do body");
            require(TK_LPAREN,"expected '(' after while");
            branch_if_zero(done);
            require(TK_RPAREN,"expected ')' after do-while condition");
            require(TK_SEMI,"expected ';' after do-while");
            jump(body);
            mark(done);
            nvars=saved;
        } else if (take(TK_BREAK)) {
            if (!breakDepth) { fail("break outside loop or switch"); return; }
            require(TK_SEMI,"expected ';' after break");
            jump(breakStack[breakDepth-1]);
        } else if (take(TK_CONTINUE)) {
            if (!continueDepth) { fail("continue outside loop"); return; }
            require(TK_SEMI,"expected ';' after continue");
            jump(continueStack[continueDepth-1]);
        } else if (take(TK_SWITCH)) {
            require(TK_LPAREN,"expected '(' after switch");
            Value sel=expression(0,depth+1);
            if (floating(sel.type) || sel.type>=U8) { fail("switch requires integer expression"); return; }
            require(TK_RPAREN,"expected ')' after switch");
            require(TK_LBRACE,"expected '{' after switch");
            if (breakDepth>=8) { fail("switch nesting exceeds 8"); return; }
            unsigned done=label++, curTest=label++, defaultLabel=0, saved=nvars;
            bool hasCase=false;
            breakStack[breakDepth++]=done;
            jump(curTest);
            while (pos<end && ok() && kind()!=TK_RBRACE) {
                if (take(TK_CASE)) {
                    bool neg=take(TK_MINUS);
                    if (kind()!=TK_INT) { fail("expected integer case constant"); break; }
                    uint64_t val=ts.d_val[pos++];
                    if (neg) val=0ull-val;
                    require(TK_COLON,"expected ':' after case");
                    unsigned body=label++;
                    if (hasCase) jump(body);
                    hasCase=true;
                    mark(curTest);
                    curTest=label++;
                    unsigned p=fresh();
                    write("setp.ne"); write(suffix(sel.type)); ch(' '); reg(p,'p'); comma(sel.reg,sel.type);
                    write(", ");
                    if (wide(sel.type)) {
                        write("0x");
                        for (int shift=60;shift>=0;shift-=4) ch("0123456789abcdef"[(val>>shift)&15]);
                    } else {
                        if (sel.type==Int && (int)val<0) { ch('-'); number(0u-unsigned(val)); }
                        else number(unsigned(val));
                    }
                    write(";\n@"); reg(p,'p'); write(" bra L"); number(curTest); finish();
                    mark(body);
                } else if (take(TK_DEFAULT)) {
                    require(TK_COLON,"expected ':' after default");
                    if (defaultLabel) { fail("duplicate default label"); break; }
                    defaultLabel=label++;
                    if (hasCase) jump(defaultLabel);
                    hasCase=true;
                    mark(defaultLabel);
                } else {
                    statement(depth+1);
                }
            }
            require(TK_RBRACE,"expected '}' after switch");
            --breakDepth;
            jump(done);
            mark(curTest);
            if (defaultLabel) jump(defaultLabel);
            mark(done);
            nvars=saved;
        } else if (kind()==TK_INC || kind()==TK_DEC) {
            bool inc=kind()==TK_INC;
            ++pos;
            unsigned id=identifier();
            if (!ok()) return;
            Variable* v=lookup(id);
            if (!v || v->decl.space!=Scalar || v->decl.readonly || floating(v->decl.type) || vectorN(v->decl.type)) {
                fail("expected writable integer"); return;
            }
            require(TK_SEMI,"expected ';'");
            Type t=v->decl.type;
            v->uniform=false;
            write(inc?"add":"sub"); write(suffix(t)); ch(' '); reg(v->reg,bank(t)); comma(v->reg,t); write(", 1;\n");
            if (t==U16) move(v->reg,convert({Int,v->reg},U16));
        } else if (take(TK_FOR)) {
            for_loop(depth);
        } else if (take(TK_IF)) {
            if (match("constexpr")) {
                require(TK_LPAREN,"expected '(' after if constexpr");
                unsigned param=identifier();
                if (!ok() || !fn->templateParam || !same(param,fn->templateParam)) {
                    fail("expected kernel template parameter in if constexpr");
                    return;
                }
                require(TK_RPAREN,"expected ')' after template parameter");
                unsigned saved=nvars;
                if (fn->templateArg) statement(depth+1); else discard_branch();
                nvars=saved;
                if (ok() && take(TK_ELSE)) {
                    if (fn->templateArg) discard_branch(); else statement(depth+1);
                    nvars=saved;
                }
                return;
            }
            require(TK_LPAREN,"expected '('");
            unsigned l=label++, saved=nvars;
            bool uniformRange=pos+3<end && ts.d_kind[pos+1]==TK_GE && ts.d_kind[pos+3]==TK_RPAREN &&
                              uniform_scalar(pos) && uniform_scalar(pos+2);
            bool divergent=!(uniformRange || uniform_pointer_guard());
            branch_if_zero(l);
            require(TK_RPAREN,"expected ')'");
            divergentDepth+=divergent;
            statement(depth+1);
            nvars=saved;
            if (take(TK_ELSE)) {
                unsigned after=label++;
                jump(after);
                mark(l);
                statement(depth+1);
                nvars=saved;
                l=after;
            }
            divergentDepth-=divergent;
            mark(l);
        } else if (take(TK_RETURN)) {
            if (fn->role==Kernel && divergentDepth) kernelExit=true;
            if (fn->role==Helper && fn->result!=Void) {
                Value a=convert(expression(0,0),fn->result);
                if (inlineDepth) move(returnReg,a);
                else { write(wide(a.type)?"mov.b64 retval":"mov.b32 retval"); comma(a.reg,a.type); finish(); }
            }
            require(TK_SEMI,"expected ';' after return");
            if (inlineDepth) jump(returnLabel);
            else write("ret;\n");
        } else if (kind()==TK_CONST || kind()==TK_VOLATILE || kind()==TK_INT_KW || kind()==TK_FLOAT_KW || kind()==TK_DOUBLE ||
                   kind()==TK_LONG || word(pos,"int32_t") || word(pos,"std") || word(pos,"size_t") || word(pos,"int64_t") || word(pos,"uint64_t") || word(pos,"uint32_t") ||
                   word(pos,"float4") || word(pos,"int4") || word(pos,"uint4") ||
                   word(pos,"float2") || word(pos,"int2") || word(pos,"uint2") ||
                   word(pos,"uint8_t") || word(pos,"uint16_t") || kind()==TK_EXTERN || kind()==TK_UNSIGNED || word(pos,"__shared__")) declaration(depth);
        else assignment(depth);
    }
    __device__ void deviceSymbol() {
        name(fn->name);
        if (fn->templateParam) { ch('$'); number(fn->templateArg); }
    }
    __device__ void hostSignature(bool kernel) {
        write("inline CUresult "); write(kernel ? (fn->templateParam ? "specialize_" : "invoke_") : "launch_");
        name(fn->name);
        if (fn->templateParam) { ch('_'); number(fn->templateArg); }
        write("(CUmodule module");
        if (kernel) write(", Shape grid, Shape block, long long bytes, CUstream stream");
        for (unsigned i=0;i<fn->argc;++i) {
            const Decl& d=fn->args[i];
            write(d.space==Global ? ", CUdeviceptr" : d.type==Double ? ", double" : d.type==Float ? ", float" :
                  d.type==I64 ? ", long long" : d.type==U64 ? ", unsigned long long" :
                  d.type==Dim ? ", Shape" : d.type==Stream ? ", CUstream" : d.type==UInt ? ", unsigned" : ", int");
            write(" a"); number(i);
            if (d.defaultZero) write(" = 0");
        }
        write(") {\n");
    }
    __device__ void invoke() {
        hostSignature(true);
        write("  if (!module || bytes<"); number(fn->dynamic);
        write(") return CUDA_ERROR_INVALID_VALUE;\n"
              "  CUfunction kernel;\n  CUresult status=cuModuleGetFunction(&kernel,module,\"");
        deviceSymbol(); write("\");\n  if (status!=CUDA_SUCCESS) return status;\n");
        if (fn->argc) {
            write("  void* args[]={");
            for (unsigned i=0;i<fn->argc;++i) { if (i) ch(','); write("&a"); number(i); }
            write("};\n");
        }
        write("  return dispatch(kernel,grid,block,bytes,stream,");
        write(fn->argc ? "args" : "nullptr"); write(");\n}\n");
    }
    // Local shapes use the same numbered names as parameters. Reserve two
    // extra names in each launch scope for inline grid and block expressions.
    __device__ void shape(unsigned index, bool local=false) {
        bool ctor=local || match("dim3");
        if (ctor) require(TK_LPAREN,"expected '(' for dim3");
        // A qualified scalar expression starts with a namespace, not a shape.
        if (!ctor && kind()==TK_IDENT && (pos+1>=end || ts.d_kind[pos+1]!=TK_COLON)) {
            auto* v=lookup(pos);
            if (!v) return;
            if (v->decl.type==Dim && (pos+1>=end || ts.d_kind[pos+1]!=TK_DOT)) {
                ++pos;
                write("    Shape a"); number(index); write(" = a"); number(v->reg); finish();
                return;
            }
        }
        unsigned axis[3], count=0;
        do {
            unsigned first=pos;
            axis[count]=expression(0,0).reg;
            if (!ok()) return;
            if (pos==first+1 && ts.d_kind[first]==TK_INT) {
                uint64_t n=ts.d_val[first];
                unsigned maxAxis=local ? INT32_MAX : index==MaxVars ?
                    (count ? 65535u : INT32_MAX) : (count==2 ? 64u : 1024u);
                if (!n || n>maxAxis) fail("invalid launch dimension");
            }
            ++count;
        } while (ctor && count<3 && take(TK_COMMA));
        if (ctor) require(TK_RPAREN,"expected one to three dim3 components");
        write("    Shape a"); number(index); ch('(');
        for (unsigned i=0;i<count;++i) { if (i) ch(','); temp(axis[i]); }
        write(");\n");
    }
    __device__ void localShape() {
        unsigned before=used;
        unsigned id=identifier();
        if (!ok()) return;
        shape(nvars,true);
        require(TK_SEMI,"expected ';' after dim3");
        bind({id,Dim,Scalar,true},nvars);
        if (!emitHost) used=before;
    }
    __device__ void launch() {
        unsigned start=pos, before=used;
        unsigned id=identifier();
        if (!ok()) return;
        const auto* kernel=find(id,Kernel);
        if (!kernel) return;
        require(TK_SHL,"expected '<<<'"); require(TK_LT,"expected '<<<'");
        unsigned outerReg=nextReg;
        nextReg=0;
        write("  {\n");
        unsigned byteReg=0, stream=MaxArgs;
        shape(MaxVars);
        require(TK_COMMA,"expected grid and block sizes");
        if (ok()) shape(MaxVars+1);
        bool bytes=take(TK_COMMA);
        if (bytes) {
            unsigned first=pos;
            byteReg=expression(0,0).reg;
            if (pos==first+1 && ts.d_kind[first]==TK_INT &&
                (ts.d_val[first]>INT32_MAX || ts.d_val[first]<kernel->dynamic))
                fail("invalid dynamic shared memory size");
            if (take(TK_COMMA)) {
                if (kind()==TK_INT && ts.d_val[pos]==0) ++pos;
                else if (!match("nullptr")) {
                    auto* v=lookup(identifier());
                    if (!v || v->decl.type!=Stream) fail("expected stream handle");
                    else stream=v->reg;
                }
            }
        } else if (kernel->dynamic) fail("missing dynamic shared memory size");
        require(TK_SHR,"expected '>>>'"); require(TK_GT,"expected '>>>'");
        require(TK_LPAREN,"expected launch arguments");
        write("    CUresult status=invoke_"); name(id); write("(module,");
        ch('a'); number(MaxVars); write(",a"); number(MaxVars+1); ch(',');
        if (bytes) temp(byteReg); else ch('0');
        if (stream==MaxArgs) write(",nullptr"); else { write(",a"); number(stream); }
        for (unsigned i=0;i<kernel->argc && ok();++i) {
            const Decl& d=kernel->args[i];
            if (kind()==TK_RPAREN && d.defaultZero) break;
            if (i) require(TK_COMMA,"missing kernel argument");
            if (d.space==Global && match("nullptr")) { write(",0"); continue; }
            auto* v=lookup(identifier());
            if (!v || v->decl.space!=d.space || v->decl.type!=d.type ||
                (d.space==Global && ((!d.readonly && v->decl.readonly) || (!d.isVolatile && v->decl.isVolatile))))
                fail("kernel argument type mismatch");
            else { write(",a"); number(v->reg); }
        }
        require(TK_RPAREN,"wrong kernel argument count");
        require(TK_SEMI,"expected ';' after launch");
        write(");\n    if (status!=CUDA_SUCCESS) return status;\n  }\n");
        nextReg=outerReg;
        if (!emitHost && ok()) {
            used=before;
            write("// host launch (metadata only): ");
            for (unsigned i=start;i<pos;++i) name(i);
            ch('\n');
        }
    }
    __device__ void emit() {
        pos=fn->begin; end=fn->end;
        if (fn->role==Launcher) {
            if (emitHost) hostSignature(false);
            for (unsigned i=0;i<fn->argc;++i) bind(fn->args[i],i);
            bool launched=false;
            while (pos<end && ok()) {
                bool qualified=take(TK_CONST);
                if (match("dim3")) localShape();
                else if (qualified) fail("expected const dim3");
                else { launch(); launched=true; }
            }
            if (!launched) fail("empty host wrapper");
            if (emitHost) write("  return CUDA_SUCCESS;\n}\n");
            return;
        }
        bool kernel=fn->role==Kernel;
        write(kernel ? ".visible .entry " : fn->result==Void ? ".func " :
              wide(fn->result) ? ".func (.reg .b64 retval) " : ".func (.reg .b32 retval) ");
        deviceSymbol();
        ch('(');
        for (unsigned i=0;i<fn->argc;++i) {
            if (i) write(", ");
            bool pointer=fn->args[i].space!=Scalar || wide(fn->args[i].type);
            write(kernel ? (pointer ? ".param .u64 " : ".param .b32 ") : pointer ? ".reg .b64 " : ".reg .b32 ");
            write("arg"); number(i);
        }
        ch(')');
        if (fn->threads) { write("\n.maxntid "); number(fn->threads); write(", 1, 1"); }
        write("\n{\n.reg .b32 %r<"); number(MaxRegisters);
        write(">;\n.reg .b64 %d<"); number(MaxRegisters);
        write(">;\n.reg .b16 %h0;\n.reg .pred %p<"); number(MaxRegisters); write(">;\n");
        for (unsigned i=0;i<fn->argc;++i) {
            bool pointer=fn->args[i].space!=Scalar || wide(fn->args[i].type);
            unsigned r=fresh();
            write(!kernel ? (pointer?"mov.b64 ":"mov.b32 ") : pointer ? "ld.param.u64 " : "ld.param.b32 ");
            reg(r,pointer?'d':'r'); write(kernel ? ", [arg" : ", arg"); number(i);
            if (kernel) ch(']');
            finish();
            bind(fn->args[i],r);
            if (ok() && kernel && fn->args[i].space==Scalar) vars[nvars-1].uniform=true;
        }
        bool returned=false;
        while (pos<end && ok()) {
            returned=kind()==TK_RETURN;
            statement(0);
        }
        if (fn->result!=Void && !returned) fail("device helper requires a final return");
        if (!returned) write("ret;\n");
        write("}\n\n");
    }
};

static __global__ void emit_functions(TokenStreamSoA ts, const Module* module, const Job* jobs,
                                       Slice* slices, char* out, unsigned* cursor, unsigned count, bool emitHost) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    module+=jobs[i].tu;
    Emitter e{};
    e.ts=ts;
    e.error=&slices[i].error;
    e.module=module;
    e.fn=&module->functions[jobs[i].fn];
    e.text=out+size_t(i)*SliceBytes;
    e.emitHost=emitHost;
    e.emit();
    slices[i].imports=e.imports;
    slices[i].ptxBytes=emitHost && e.fn->role==Launcher ? 0 : e.used;
    if (emitHost && e.fn->role==Kernel && e.ok()) e.invoke();
    slices[i].size=e.used;
    slices[i].offset=atomicAdd(cursor,e.used);
}

// Compact sparse 64 KiB slices before the one bulk transfer. The order of
// reservation is immaterial because host assembly follows the job table.
static __global__ void pack_slices(const Slice* slices,const char* text,char* packed) {
    unsigned i=blockIdx.x;
    const Slice& slice=slices[i];
    for (unsigned j=blockIdx.y*blockDim.x+threadIdx.x;j<slice.size;j+=blockDim.x*gridDim.y)
        packed[slice.offset+j]=text[size_t(i)*SliceBytes+j];
}
} // namespace gpucc_ptx
