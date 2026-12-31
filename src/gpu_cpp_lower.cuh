#pragma once
#include "common.cuh"

// A single translation unit owns a bounded device arena. Declarations are
// visible in source order. The ordinary parallel C pipeline consumes the result.
namespace gpucc_cpp {
constexpr unsigned Args=8, Functions=256, Locals=64, Records=32, Fields=16, Bases=8;
constexpr unsigned Nodes=4096, MaxDepth=16;
// All integral types below Int promote to Int. Keep Int..Double contiguous
// for the parallel template workers.
enum : unsigned { Void, Bool, Char, SChar, UChar, Short, UShort, Int, UInt, Float, Double, LongLong, ULongLong, Record, TypeIdentity=61, Designator=62, Null=63, Ptr=64, Callback=256, Vector=320 };
static_assert(Record+Records<=TypeIdentity);
enum Helper : unsigned {
    Make=1, Storage=2, Checked=4, Sort=8, Reverse=16, Fill=32, Iota=64,
    Find=128, Copy=256, Minimum=512, Maximum=1024, Swap=2048, Sum=4096, Transform=8192,
    Count=16384, Lower=32768, Upper=65536, Search=131072, MinIt=262144, MaxIt=524288,
    AllOf=1u<<20, AnyOf=1u<<21, NoneOf=1u<<22, CountIf=1u<<23, FindIf=1u<<24,
    RemoveIf=1u<<25, Unique=1u<<26, Remove=1u<<27, Edit=1u<<28,
    Allocate, Malloc, Calloc, Free, Realloc,
    Size, Empty, Data, End, Front, Back, At, ArrayFill, Capacity, Push, Pop, Clear, Reserve, Resize, Append, Insert, Erase, CheckedIndex
};
struct Signature { unsigned result, count, args[Args]; };
// Candidates are keyed by source position. An overflowing wave falls back
// as a whole so atomic reservation order never affects code generation.
constexpr unsigned ScalarTypes=Double-Int+1, TemplateLimit=Functions/ScalarTypes;
// Each row has four workers, one per first argument. Unary templates
// reserve one row, binary templates reserve one row per second argument.
struct TemplateRow { unsigned token, second; };
struct TemplateBatch { TemplateRow rows[TemplateLimit]; };
struct Result { unsigned size, body, at, reused; char error[112]; };
enum Lifetime { Ordinary, Elements, HeapElements, PendingObject, CatchOwner, Message, TailStorage, Relocating };
struct Var { unsigned name, type; bool ref, readonly; unsigned extent=0; bool deduced=false; bool fixed=false; Lifetime lifetime=Ordinary; unsigned guard=0; bool rvalue=false; };
// Intern derived types. A nonzero width denotes a pointer to an array row.
struct Pointer { unsigned base, width; bool readonly; };
struct Aggregate { unsigned ns, name, count; Var fields[Fields]; bool constructed; unsigned destructor, copyCtor, moveCtor;
    unsigned defaults[Fields], defaultCount;
    unsigned bases, virtuals, parent[Bases], bytes, alignment, arguments, callOperator;
    unsigned castTargets;
    bool castUsed, poly, abstractType, virtualDelete, deleteUsed, sealed, classKey;
    unsigned char route[Records], embedded[Records];
};
struct Function {
    unsigned ns, owner, name, type, specialization, count, body;
    bool cLink, constant, readonly, ctor, dtor, escaping, noThrow, dynamic, pure;
    bool prototype, exported, internal, returnsRef;
    Var params[Args];
};
struct Constant { unsigned ns,name,type; uint64_t value; };
enum Op { DynamicCast, Identity, Self, ImplicitCopy, LiveIndex, BaseObject, CurrentElement, Temporary, StringLiteral, Library, FunctionName, FunctionAddress, LambdaRef, Invoke, Literal, Global, Local, Member, Call, Convert, Address, Deref, Index, Prefix, Postfix, Negate, Not, Complement, Binary, Conditional };
struct Node {
    Op op;
    unsigned type, left, right, args[Args];
    uint64_t value;
    bool lvalue, readonly, moved;
    unsigned extent;
};

struct Parser {
    Result result;
    const Parser* prepared;
    const TemplateBatch* batch;
    unsigned preparedCount, preparedBase, bodyStart, bodyOffset, signaturePointers;

    TokenStreamSoA ts;
    const unsigned* templateIds;
    // Single-component scopes retain their token ID. Nested scopes intern
    // the pair (parent, identifier) so reopening a namespace preserves identity.
    enum : unsigned { Nested=0x80000000u, ScopeLimit=64 };
    unsigned scopeParent[ScopeLimit], scopePart[ScopeLimit], scopeStack[MaxDepth];
    unsigned scopeCount, namespaceDepth;
    unsigned pos, ns, owner, paramName, paramSecond, specialization;
    unsigned nfunc, nlocal, nrecord, nconstant, nnodes, budget;
    unsigned loops, switches, ncase, cases[128], scopeBase, breaks;
    bool integerOnly, msvcExport, msvcFreeFunctions;
    unsigned nptr;
    Pointer pointers[128];
    Signature signatures[32];
    static constexpr unsigned AliasLimit=64;
    struct TypeAlias { unsigned name, type, scope; };
    TypeAlias aliases[AliasLimit];
    // Keep scoped enums distinct from records and from their storage types.
    static constexpr unsigned EnumBase=Record+Records;
    struct EnumInfo { unsigned base, name, scope; };
    EnumInfo enums[TypeIdentity-EnumBase];
    unsigned nenum;
    __device__ bool scoped(unsigned t) { return t>=EnumBase && t<EnumBase+nenum; }
    __device__ unsigned storage(unsigned t) { return scoped(t)?enums[t-EnumBase].base:t; }
    __device__ void enumSymbol(unsigned t) {
        const auto& e=enums[t-EnumBase];
        if (e.scope) { ch('N'); namespaceName(e.scope); }
        ch('E'); name(e.name,true);
    }
    struct LambdaDef {
        unsigned bodyStart, bodyEnd, retType, count, ns;
        Var params[Args];
    };
    static constexpr unsigned LambdaLimit=16;
    LambdaDef lambdas[LambdaLimit];
    unsigned nlambda;
    unsigned ncb, nalias, helpers[Record], sums[Record];
    unsigned loopBase[MaxDepth+1], jumpBase[MaxDepth+1];
    bool heap, pairs, objectHeap, staticGuards;
    unsigned baseReady;
    Function funcs[Functions];
    // The lexer already hashes identifiers in parallel. Candidate bits
    // preserve source order. Always check exact names and signatures too.
    static constexpr unsigned NameBuckets=64, NameWords=(Functions+31)/32;
    unsigned byName[NameBuckets][NameWords];
    __device__ unsigned nameBucket(unsigned id) const {
        return id && id<=ts.total_tokens && ts.d_kind[id-1]==TK_IDENT
            ? unsigned(ts.d_val[id-1]) & (NameBuckets-1) : 0;
    }
    __device__ void finishFunction() {
        byName[nameBucket(funcs[nfunc].name)][nfunc/32] |= 1u<<(nfunc%32);
        ++nfunc;
    }
    __device__ void discardFunctions(unsigned keep) {
        while (nfunc>keep) {
            --nfunc;
            byName[nameBucket(funcs[nfunc].name)][nfunc/32] &= ~(1u<<(nfunc%32));
        }
    }
    __device__ unsigned candidate(unsigned id,unsigned start=0) const {
        if (start>=nfunc) return nfunc;
        const unsigned* bits=byName[nameBucket(id)];
        unsigned w=start/32, mask=bits[w] & (~0u<<(start%32));
        while (!mask) {
            if (++w*32>=nfunc) return nfunc;
            mask=bits[w];
        }
        return w*32+__ffs(mask)-1;
    }
    Var locals[Locals], globals[Locals];
    unsigned nglobal, scopes[Locals];
    Aggregate records[Records];
    Constant constants[Locals];
    Node nodes[Nodes];
    char out[262144];

#include "gpu_cpp_classes.inl"
#include "gpu_cpp_dispatch.inl"
#include "gpu_cpp_templates.inl"
#include "gpu_cpp_msvc.inl"
#include "gpu_cpp_vector.inl"
#include "gpu_cpp_objects.inl"
#include "gpu_cpp_lifetime.inl"
#include "gpu_cpp_library.inl"
#include "gpu_cpp_runtime.inl"

    __device__ bool ok() const { return !result.error[0]; }
    __device__ void fail(const char* msg) {
        if (!ok()) return;
        result.at=pos;
        for (unsigned j=0;j+1<sizeof(result.error) && msg[j];++j) result.error[j]=msg[j];
    }
    __device__ unsigned kind() const {
        return ok() && pos<ts.total_tokens ? ts.d_kind[pos] : unsigned(TK_EOF);
    }
    __device__ bool take(unsigned k) {
        if (kind()!=k) return false;
        ++pos;
        return true;
    }
    __device__ void need(unsigned k,const char* why) { if (!take(k)) fail(why); }
    // Names are token indices plus one, leaving zero for global scope.
    __device__ bool word(unsigned id,const char* s) const {
        if (!id || id>ts.total_tokens) return false;
        unsigned n=ts.d_len[id-1];
        const char* p=ts.d_src+ts.d_off[id-1];
        for (unsigned i=0;i<n;++i) if (!s[i] || s[i]!=p[i]) return false;
        return !s[n];
    }
    __device__ bool match(const char* s) {
        if (!ok() || !word(pos+1,s)) return false;
        ++pos;
        return true;
    }
    __device__ bool same(unsigned a,unsigned b) const {
        if (a==b) return true;
        if (!a || !b || ((a|b)&Nested)) return false;
        if (ts.d_len[a-1]!=ts.d_len[b-1]) return false;
        for (unsigned i=0;i<ts.d_len[a-1];++i)
            if (ts.d_src[ts.d_off[a-1]+i]!=ts.d_src[ts.d_off[b-1]+i]) return false;
        return true;
    }
    __device__ unsigned subScope(unsigned parent,unsigned id) {
        if (!parent || !ok()) return id;
        for (unsigned i=0;i<scopeCount;++i)
            if (same(parent,scopeParent[i]) && same(id,scopePart[i])) return Nested|i;
        if (scopeCount==ScopeLimit) { fail("namespace table exhausted"); return 0; }
        scopeParent[scopeCount]=parent;
        scopePart[scopeCount]=id;
        return Nested|scopeCount++;
    }
    __device__ bool separator() {
        if (kind()!=TK_COLON || pos+1>=ts.total_tokens || ts.d_kind[pos+1]!=TK_COLON) return false;
        pos+=2;
        return true;
    }
    __device__ void qualify(unsigned& scope,unsigned& id) {
        scope=id; id=ident();
        while (separator()) { scope=subScope(scope,id); id=ident(); }
    }
    __device__ void namespaceName(unsigned scope,bool msvc=false) {
        unsigned parts[MaxDepth], n=0;
        while (scope&Nested) {
            if (n==MaxDepth-1) { fail("namespace nesting limit"); return; }
            unsigned i=scope&~Nested;
            parts[n++]=scopePart[i];
            scope=scopeParent[i];
        }
        parts[n++]=scope;
        for (unsigned i=0;i<n;++i) {
            name(parts[msvc?i:n-1-i],!msvc);
            if (msvc) ch('@');
        }
    }
    __device__ unsigned ident() {
        if (!take(TK_IDENT)) { fail("expected identifier"); return 0; }
        if (ts.d_len[pos-1]>48) fail("identifier exceeds 48 bytes");
        return pos;
    }
    __device__ void ch(char c) {
        if (result.size>=sizeof(out)) { fail("lowered source exceeds 256 KiB"); return; }
        out[result.size++]=c;
    }
    __device__ void text(const char* s) { while (*s) ch(*s++); }
    __device__ void num(unsigned x) {
        char digits[10]; unsigned i=0;
        do { digits[i++]=char('0'+x%10); x/=10; } while(x);
        while (i) ch(digits[--i]);
    }
    __device__ void num64(uint64_t x) {
        char digits[20]; unsigned i=0;
        do { digits[i++]=char('0'+unsigned(x%10)); x/=10; } while(x);
        while (i) ch(digits[--i]);
    }
    __device__ void name(unsigned id,bool length=false) {
        if (!id || !ok()) return;
        if (length) num(ts.d_len[id-1]);
        for (unsigned i=0;i<ts.d_len[id-1];++i) ch(ts.d_src[ts.d_off[id-1]+i]);
    }
    // The low and high bytes identify the first and second type arguments.
    __device__ void templateSuffix(unsigned args) {
        if (!args) return;
        ch('T');
        if (args&(IntArg|BoolArg)) {
            unsigned value=args&ValueMask;
            if (args&MixedArg) {
                ch('m'); templateSuffix(args&255); value>>=8;
            }
            ch(args&IntArg?'i':'b'); num(value); ch('_'); return;
        }
        while (args) {
            unsigned t=args&255;
            if (record(t)) { ch('S'); name(records[t-Record].name,true); }
            else if (scoped(t)) enumSymbol(t);
            else if (t==Bool) ch('b');
            else ch(typeCode(t));
            args>>=8;
        }
    }
    __device__ void symbol(const Function& f) {
        if (f.cLink) { name(f.name); return; }
        text("gcpp_");
        if (f.ns) { ch('N'); namespaceName(f.ns); }
        if (f.owner) { ch('M'); name(records[f.owner-Record].name,true); templateSuffix(records[f.owner-Record].arguments); }
        ch(f.ctor?'C':f.dtor?'D':'F'); name(f.name,true); ch('_');
        if (!f.owner) templateSuffix(f.specialization);
        for (unsigned i=0;i<f.count;++i) {
            const Var& v=f.params[i];
            if (v.ref) ch(v.rvalue?'O':v.readonly?'K':'R');
            unsigned t=v.type;
            while (pointer(t)) {
                Pointer p=info(t);
                ch(p.readonly?'Q':'P');
                if (p.width) { ch('A'); num(p.width); ch('_'); }
                t=p.base;
            }
            if (callback(t)) {
                ch('C'); num(t-Callback); ch('_');
            } else if (record(t)) {
                const Aggregate& r=records[t-Record];
                if (r.ns) { ch('N'); namespaceName(r.ns); }
                ch('S'); name(r.name,true); templateSuffix(r.arguments);
            } else if (scoped(t)) enumSymbol(t);
            else ch(typeCode(t));
        }
    }
    __device__ char typeCode(unsigned t) {
        if (t==SChar || t==UChar) return t==SChar?'a':'h';
        if (t==Short || t==UShort) return t==Short?'s':'t';
        if (t==LongLong || t==ULongLong) return t==LongLong?'x':'y';
        return t==Char?'c':t==Bool?'b':t==Int?'i':t==UInt?'j':t==Float?'f':'d';
    }
    __device__ bool numeric(unsigned t) { return t>Void && t<Record; }
    __device__ bool floating(unsigned t) { return t==Float || t==Double; }
    __device__ bool record(unsigned t) { return t>=Record && t<Record+nrecord; }
    __device__ bool pointer(unsigned t) { return t>=Ptr && t<Ptr+nptr; }
    __device__ bool integral(unsigned t) { return (t>=Bool && t<=UInt) || t==LongLong || t==ULongLong; }
    __device__ bool scalarValue(unsigned t) { return numeric(t) || pointer(t) || callback(t) || t==Null; }
    __device__ Pointer info(unsigned t) { return pointers[t-Ptr]; }
    __device__ unsigned ptr(unsigned base,bool ro,unsigned width=0) {
        for (unsigned i=0;i<nptr;++i) {
            Pointer p=pointers[i];
            if (p.base==base && p.readonly==ro && p.width==width) return Ptr+i;
        }
        if (nptr==128) { fail("pointer type limit"); return Void; }
        pointers[nptr]={base,width,ro};
        return Ptr+nptr++;
    }
    __device__ unsigned stars(unsigned t,bool& ro) {
        if (take(TK_CONST)) ro=true;
        unsigned depth=0;
        while (take(TK_STAR)) {
            if (++depth>4) { fail("pointer depth limit"); return Void; }
            t=ptr(t,ro); ro=take(TK_CONST);
        }
        return t;
    }
    __device__ bool nullValue(const Node& a) {
        return a.type==Null || (a.op==Literal && integral(a.type) && !a.value);
    }
    // Smaller ranks win. A promotion beats a general conversion. Adding
    // const is viable, but cannot beat an unqualified exact match.
    __device__ unsigned rank(unsigned dst,const Node& a) {
        if (dst==a.type) return 0;
        if (derives(a.type,dst)) return 2;
        if (numeric(dst) && numeric(a.type))
            return (dst==Double && a.type==Float) || (dst==Int && a.type<Int) ? 2 : 3;
        if (dst==Bool && (pointer(a.type) || callback(a.type))) return 4;
        if (callback(dst)) {
            if (nullValue(a)) return 3;
            if (a.op==FunctionName && target(dst,a)!=Functions) return 0;
        }
        if (pointer(dst)) {
            if (nullValue(a)) return 3;
            if (pointer(a.type)) {
                Pointer d=info(dst), p=info(a.type);
                if (d.base==p.base && d.width==p.width && d.readonly) return 1;
                if (!d.width && !p.width && (!p.readonly || d.readonly) && derives(p.base,d.base)) return 2;
                if (d.base==Void && (!p.readonly || d.readonly)) return 3;
            }
        }
        return 99;
    }
    __device__ unsigned convert(unsigned dst,unsigned x) {
        if (!ok() || nodes[x].type==dst) return x;
        if (rank(dst,nodes[x])==99) { fail("invalid implicit conversion"); return 0; }
        if (record(dst) && derives(nodes[x].type,dst)) {
            return adjust(nodes[x].type,x,dst);
        }
        if (callback(dst) && nodes[x].op==FunctionName)
            return node(FunctionAddress,dst,target(dst,nodes[x]));
        return node(Convert,dst,0,x);
    }
    __device__ unsigned common(unsigned a,unsigned b) {
        unsigned l=nodes[a].type, r=nodes[b].type;
        if (numeric(l) && numeric(r)) {
            if (l==Double || r==Double) return Double;
            if (l==Float || r==Float) return Float;
            if (l==ULongLong || r==ULongLong) return ULongLong;
            if (l==LongLong || r==LongLong) return LongLong;
            if (l==UInt || r==UInt) return UInt;
            return Int;
        }
        if ((callback(l) || pointer(l)) && rank(l,nodes[b])!=99) return l;
        if ((callback(r) || pointer(r)) && rank(r,nodes[a])!=99) return r;
        fail("incompatible operands"); return Void;
    }
    // The extra floating specializations must not invalidate a previously
    // valid integer template just because its body needs integer operations.
    __device__ void requireInteger(const char* why) {
        if (!owner && !(specialization&(IntArg|BoolArg)) && (floating(specialization&255) || floating(specialization>>8))) integerOnly=true;
        else fail(why);
    }
    __device__ unsigned lookupAlias() {
        if (!nalias || kind()!=TK_IDENT) return Void;
        unsigned saved=pos, scope=ns, id=++pos;
        const bool qualified=separator();
        if (qualified) qualify(scope,id);
        for (;;) {
            for (unsigned i=0;i<nalias;++i) {
                const auto& a=aliases[i];
                if (same(scope,a.scope) && same(id,a.name)) return a.type;
            }
            if (qualified || !scope) break;
            scope=(scope&Nested)?scopeParent[scope&~Nested]:0;
        }
        pos=saved;
        return Void;
    }
    __device__ unsigned scalar() {
        if (unsigned t=lookupAlias()) return t;
        if (take(TK_CHAR_KW)) return Char;
        if (match("bool")) return Bool;
        if (take(TK_FLOAT_KW)) return Float;
        if (take(TK_DOUBLE)) return Double;
        if (take(TK_INT_KW)) return Int;
        if (kind()==TK_SIGNED || kind()==TK_UNSIGNED || kind()==TK_SHORT || kind()==TK_LONG) {
            bool small=take(TK_SHORT);
            unsigned longs=0;
            while (!small && take(TK_LONG)) ++longs;
            bool uns=take(TK_UNSIGNED);
            if (!uns) take(TK_SIGNED);
            if (!small && !longs && take(TK_CHAR_KW)) return uns?UChar:SChar;
            if (!small && !longs) small=take(TK_SHORT);
            while (!small && take(TK_LONG)) ++longs;
            take(TK_INT_KW);
            if (longs>=2) return uns?ULongLong:LongLong;
            return small?(uns?UShort:Short):(uns?UInt:Int);
        }
        if (paramName && kind()==TK_IDENT && same(pos+1,paramName)) { ++pos; return specialization&255; }
        if (paramSecond && kind()==TK_IDENT && same(pos+1,paramSecond)) { ++pos; return specialization>>8; }
        return Void;
    }
    __device__ void typeText(unsigned t) {
        unsigned stars=0;
        while (pointer(t)) {
            if (info(t).width) { fail("unsupported pointer-to-row declaration"); return; }
            ++stars; t=info(t).base;
        }
        t=storage(t);
        if (callback(t)) { text("gcpp_cb"); num(t-Callback); ch(' '); }
        else if (record(t)) { text("struct rec"); num(t); ch(' '); }
        else if (t==SChar || t==UChar) text(t==SChar?"signed char ":"unsigned char ");
        else if (t==Short || t==UShort) text(t==Short?"short ":"unsigned short ");
        else if (t==LongLong || t==ULongLong) text(t==LongLong?"long long ":"unsigned long long ");
        else text(t==Char?"char ":t==Bool?"_Bool ":t==Int?"int ":t==UInt?"unsigned ":t==Float?"float ":t==Double?"double ":"void ");
        while (stars--) ch('*');
    }
    __device__ unsigned typeArguments() {
        need(TK_LT,"expected template arguments");
        unsigned a=argumentType(), b=0;
        if (!a) fail("expected template argument");
        if (take(TK_COMMA)) {
            if (kind()==TK_INT || word(pos+1,"true") || word(pos+1,"false")) {
                unsigned pair=mixedArgument(a,literalArgument());
                need(TK_GT,"expected end of template arguments");
                return pair;
            }
            b=argumentType();
            if (!b) fail("expected second template argument");
        }
        need(TK_GT,"expected end of template arguments");
        return a|(b<<8);
    }
    __device__ unsigned lookupRecord() {
        unsigned saved=pos, scope=ns;
        if (kind()!=TK_IDENT) return 0;
        unsigned id=ident();
        if (separator()) qualify(scope,id);
        unsigned args=0;
        if (owner && same(records[owner-Record].name,id) && same(scope,ns) && kind()!=TK_LT) return owner;
        for (unsigned i=0;i<nrecord;++i) {
            const Aggregate& r=records[i];
            if (!same(r.ns,scope) || !same(r.name,id)) continue;
            if (r.arguments && !args) args=typeArguments();
            if (r.arguments==args) return Record+i;
        }
        if (args) fail("no matching class template specialization");
        pos=saved;
        return 0;
    }
    __device__ void bind(Var v) {
        if (nlocal==Locals) { fail("too many locals"); return; }
        for (unsigned i=scopeBase;i<nlocal;++i) if (same(locals[i].name,v.name)) fail("duplicate local");
        locals[nlocal++]=v;
    }
    __device__ unsigned node(Op op,unsigned t,uint64_t value=0,unsigned a=0,unsigned b=0) {
        if (nnodes+1>=Nodes || !ok()) { fail("expression arena exhausted"); return 0; }
        Node& n=nodes[++nnodes];
        n=Node{};
        n.op=op; n.type=t; n.value=value; n.left=a; n.right=b;
        return nnodes;
    }
    __device__ unsigned member(unsigned rec,unsigned id,unsigned object) {
        unsigned p=declaring(rec,id,false);
        object=adjust(rec,object,p);
        rec=p;
        if (ok()) {
            const Aggregate& r=records[rec-Record];
            for (unsigned i=0;i<r.count;++i) if (r.name?same(r.fields[i].name,id):word(id,i?"second":"first")) {
                unsigned x=node(Member,r.fields[i].type,i,object);
                nodes[x].lvalue=true;
                nodes[x].readonly=r.fields[i].readonly || (object ? nodes[object].readonly : funcs[nfunc].readonly);
                return x;
            }
        }
        fail("unknown member");
        return 0;
    }
    __device__ unsigned call(unsigned scope,unsigned id,unsigned object,unsigned spec,unsigned depth,unsigned close=0,unsigned supplied=0) {
        if (object && !close && record(nodes[object].type)) {
            unsigned rec=nodes[object].type, p=declaring(rec,id,true);
            object=adjust(rec,object,p);
            scope=records[p-Record].ns;
        }
        unsigned x=node(Call,Void,0,object);
        Node& n=nodes[x];
        unsigned argc=0;
        if (supplied) n.args[argc++]=supplied;
        else if (close!=TK_SEMI && !take(close?close:TK_RPAREN)) {
            do {
                if (argc==Args) { fail("too many arguments"); return 0; }
                n.args[argc++]=expression(0,depth+1);
            } while (take(TK_COMMA));
            need(close?close:TK_RPAREN,"expected end of arguments");
        }
        unsigned best=Functions;
        // A viable candidate must dominate every other candidate per argument.
        // Recheck the provisional winner so an earlier tie cannot be lost.
        for (unsigned pass=0;pass<2;++pass) {
            for (unsigned i=candidate(id);i<nfunc && ok();i=candidate(id,i+1)) {
                const Function& f=funcs[i];
                if (f.dtor || f.ctor!=bool(close) || !same(scope,f.ns) || !same(id,f.name) || f.owner!=nodes[object].type ||
                    f.count!=argc || (spec && f.specialization!=spec) ||
                    (!f.owner && !spec && (f.specialization&(IntArg|BoolArg))) ||
                    (object && nodes[object].readonly && !f.readonly) || i==best) continue;
                bool viable=true, better=false, worse=false;
                for (unsigned j=0;j<argc;++j) {
                    const Node& a=nodes[n.args[j]];
                    Var p=f.params[j];
                    unsigned score=rank(p.type,a);
                    if (score==99 || (!spec && p.deduced && score>1) ||
                        (p.rvalue && !a.moved) ||
                        (p.ref && !p.rvalue && !p.readonly && a.moved) ||
                        (p.ref && !p.readonly && ((score && !derives(a.type,p.type)) || !a.lvalue || a.readonly))) {
                        viable=false; break;
                    }
                    if (best!=Functions) {
                        Var q=funcs[best].params[j];
                        unsigned prior=rank(q.type,a);
                        if (p.ref && q.ref && !a.readonly) { score+=p.readonly; prior+=q.readonly; }
                        better|=score<prior; worse|=score>prior;
                    }
                }
                if (!viable) continue;
                if (best==Functions) { best=i; continue; }
                if (!better && !worse) {
                    better=!f.specialization && funcs[best].specialization;
                    worse=f.specialization && !funcs[best].specialization;
                }
                if (pass && (!worse || better)) fail("ambiguous overload");
                if (!pass && better && !worse) best=i;
            }
        }
        if (best==Functions && close && argc==1 && ok() && record(nodes[object].type)) {
            unsigned t=nodes[object].type;
            const Aggregate& r=records[t-Record];
            if (nodes[n.args[0]].type==t && !r.moveCtor && !r.copyCtor && !r.bases && !r.poly) {
                n.op=ImplicitCopy;
                return x;
            }
        }
        if (best==Functions) { fail("no viable overload or invalid reference binding"); return 0; }
        n.value=best; n.type=funcs[best].type;
        for (unsigned j=0;j<argc;++j) n.args[j]=convert(funcs[best].params[j].type,n.args[j]);
        if (funcs[best].returnsRef) return indirect(x);
        return x;
    }
    __device__ unsigned indirect(unsigned a,unsigned index=0) {
        unsigned t=nodes[a].type;
        if (!pointer(t) || !info(t).base) { fail("expected typed pointer"); return 0; }
        Pointer p=info(t);
        unsigned type=p.width?ptr(p.base,p.readonly):p.base;
        unsigned x=node(index?Index:Deref,type,0,a,index);
        nodes[x].extent=p.width;
        nodes[x].lvalue=!p.width;
        nodes[x].readonly=p.readonly;
        return x;
    }
    __device__ unsigned scalarSize(unsigned t) {
        t=storage(t);
        if (pointer(t) || callback(t) || t==Double || t==LongLong || t==ULongLong) return 8;
        return t<=UChar ? 1 : t<Int ? 2 : 4;
    }
    __device__ unsigned byteSize(unsigned t) {
        if (pointer(t) || callback(t) || numeric(t) || scoped(t)) return scalarSize(t);
        if (record(t)) {
            const Aggregate& r=records[t-Record];
            if (r.name) return r.bytes;
            unsigned bytes=0, align=1;
            for (unsigned i=0;i<r.count;++i) {
                unsigned ft=r.fields[i].type;
                unsigned size=scalarSize(ft);
                align=align<size?size:align;
                bytes=((bytes+size-1)/size+1)*size;
            }
            return (bytes+align-1)/align*align;
        }
        fail("sizeof requires a complete type");
        return 0;
    }
    __device__ unsigned increment(unsigned x,unsigned op,bool prefix) {
        const Node& a=nodes[x];
        if (!a.lvalue || a.readonly) fail("not a writable scalar");
        if (!(numeric(a.type) && a.type!=Bool) && !(pointer(a.type) && info(a.type).base))
            fail("invalid scalar update");
        return node(prefix?Prefix:Postfix,a.type,op,x);
    }
    __device__ unsigned primary(unsigned depth) {
        if (kind()==TK_LBRACK) return lambda(depth);
        if (kind()==TK_INC || kind()==TK_DEC) {
            unsigned op=++pos;
            return increment(expression(UnaryPrec,depth+1),op,true);
        }
        if (take(TK_STR)) {
            if (ts.d_flags[pos-1]&TF_WIDE) fail("expected narrow string");
            return node(StringLiteral,ptr(Char,true),pos);
        }
        if (take(TK_CHAR)) {
            if ((ts.d_flags[pos-1]&TF_WIDE) || ts.d_val[pos-1]>127) fail("expected ASCII character");
            return node(Literal,Char,ts.d_val[pos-1]);
        }
        if (match("new")) return allocation(depth);
        if (match("dynamic_cast")) return dynamicCast(depth);
        if (match("typeid")) return typeIdentity(depth);
        if (match("static_cast")) {
            need(TK_LT,"expected '<' in static_cast");
            bool ro=take(TK_CONST);
            unsigned t=take(TK_VOID)?Void:scalar();
            t=stars(t,ro);
            need(TK_GT,"expected '>' in static_cast");
            need(TK_LPAREN,"expected '(' in static_cast");
            unsigned a=expression(0,depth+1);
            need(TK_RPAREN,"expected ')' in static_cast");
            unsigned from=nodes[a].type;
            if (scoped(from) && numeric(t)) return node(Convert,t,0,a);
            if (scoped(t) && (integral(from) || scoped(from))) {
                unsigned raw=node(Convert,storage(t),0,a);
                return node(Convert,t,0,raw);
            }
            if (pointer(from) && !info(from).base && pointer(t) && (!info(from).readonly || info(t).readonly))
                return node(Convert,t,0,a);
            return convert(t,a);
        }
        if (match("nullptr")) return node(Literal,Null);
        if (match("true")) return node(Literal,Bool,1);
        if (match("false")) return node(Literal,Bool,0);
        if (take(TK_SIZEOF)) {
            bool paren=take(TK_LPAREN);
            unsigned t=paren ? scalar() : Void;
            unsigned size;
            if (t) {
                bool ro=false;
                size=byteSize(stars(t,ro));
            } else {
                unsigned x=expression(paren?0:6,depth+1);
                const Node& v=nodes[x];
                if (v.extent && pointer(v.type)) {
                    Pointer p=info(v.type);
                    size=byteSize(p.base)*v.extent*(p.width?p.width:1);
                } else size=byteSize(v.type);
            }
            if (paren) need(TK_RPAREN,"expected ')' after sizeof");
            return node(Literal,UInt,size);
        }
        if (take(TK_STAR)) {
            unsigned x=expression(UnaryPrec,depth+1);
            return callback(nodes[x].type)?x:indirect(x);
        }
        if (take(TK_AMP)) {
            unsigned a=expression(UnaryPrec,depth+1);
            if (nodes[a].op==FunctionName) return a;
            if (!nodes[a].lvalue) fail("address requires an lvalue");
            return node(Address,ptr(nodes[a].type,nodes[a].readonly),0,a);
        }
        if (take(TK_LPAREN)) {
            unsigned x=expression(0,depth+1);
            need(TK_RPAREN,"expected ')'");
            return x;
        }
        if (take(TK_TILDE)) {
            unsigned x=expression(UnaryPrec,depth+1);
            if (!integral(nodes[x].type)) requireInteger("expected integral operand");
            if (nodes[x].type<Int) x=convert(Int,x);
            return node(Complement,nodes[x].type,0,x);
        }
        if (take(TK_BANG)) {
            unsigned x=expression(UnaryPrec,depth+1);
            if (!scalarValue(nodes[x].type)) fail("expected scalar operand");
            return node(Not,Bool,0,x);
        }
        if (take(TK_FLOAT)) {
            if (ts.d_flags[pos-1]&TF_LDOUBLE) fail("long double unsupported");
            unsigned t=ts.d_flags[pos-1]&TF_FLOAT32 ? Float : Double;
            return node(Literal,t,fpBits(t,__longlong_as_double(ts.d_val[pos-1])));
        }
        if (take(TK_MINUS)) {
            unsigned x=expression(UnaryPrec,depth+1);
            if (!numeric(nodes[x].type)) fail("expected numeric scalar");
            if (nodes[x].type<Int) x=convert(Int,x);
            return node(Negate,nodes[x].type,0,x);
        }
        if (take(TK_INT)) {
            uint64_t val=ts.d_val[pos-1];
            unsigned fl=ts.d_flags[pos-1];
            bool u=(fl&TF_UNSIGNED)!=0;
            bool ll=(fl&TF_LLONG)!=0;
            if (ll || val>(u?UINT32_MAX:INT32_MAX)) {
                if (u || val>(uint64_t)INT64_MAX) return node(Literal,ULongLong,val);
                return node(Literal,LongLong,val);
            }
            return node(Literal,u?UInt:Int,unsigned(val));
        }
        unsigned id=ident(), scope=ns;
        if (!ok()) return 0;
        bool qualified=separator();
        if (qualified) qualify(scope,id);
        if (qualified && nenum) {
            // E::value can refer to an enum in the enclosing namespace or an alias.
            unsigned parent=(scope&Nested)?scopeParent[scope&~Nested]:ns;
            unsigned last=(scope&Nested)?scopePart[scope&~Nested]:scope;
            for (;;) {
                bool found=false;
                for (unsigned i=0;i<nalias;++i) {
                    const auto& a=aliases[i];
                    if (!same(a.scope,parent) || !same(last,a.name)) continue;
                    if (scoped(a.type)) {
                        const auto& e=enums[a.type-EnumBase];
                        scope=subScope(e.scope,e.name);
                    }
                    found=true; break;
                }
                if (found || !parent || (scope&Nested)) break;
                parent=(parent&Nested)?scopeParent[parent&~Nested]:0;
            }
        }
        if (qualified && word(scope,"std") && word(id,"move")) {
            need(TK_LPAREN,"expected std::move argument");
            unsigned a=expression(0,depth+1);
            need(TK_RPAREN,"expected end of std::move");
            if (!record(nodes[a].type) || !nodes[a].lvalue) fail("expected object in std::move");
            nodes[a].moved=true;
            return a;
        }
        if (!qualified) for (unsigned j=nlocal;j>0;--j) if (same(id,locals[j-1].name)) {
            unsigned i=j-1;
            Var v=locals[i];
            if (v.lifetime==Message) {
                need(TK_DOT,"expected exception member");
                if (!match("what")) fail("expected what()");
                need(TK_LPAREN,"expected what()"); need(TK_RPAREN,"expected what()");
                return node(Local,v.type,i);
            }
            if (v.fixed || vectorType(v.type)) return containerExpr(i,depth);
            unsigned x=node(Local,v.type,i);
            nodes[x].lvalue=!v.extent; nodes[x].readonly=v.readonly;
            nodes[x].extent=v.extent;
            return x;
        }
        for (unsigned i=0;i<nglobal;++i) {
            Var v=globals[i];
            if (!same(scopes[i],scope) || !same(v.name,id)) continue;
            unsigned x=node(Global,v.type,i);
            nodes[x].extent=v.extent;
            nodes[x].readonly=true;
            return x;
        }
        for (unsigned cs=scope;;cs=(cs&Nested)?scopeParent[cs&~Nested]:0) {
            for (unsigned i=nconstant;i>0;--i) {
                Constant k=constants[i-1];
                if (same(k.name,id) && same(k.ns,cs)) return node(Literal,k.type,k.value);
            }
            if (qualified || !cs) break;
        }
        unsigned spec=0;
        if (valueId(pos)) {
            ++pos; spec=literalArgument(); need(TK_GT,"expected end of value argument");
        } else if (kind()==TK_LT && pos+1<ts.total_tokens &&
            (ts.d_kind[pos+1]==TK_INT_KW || ts.d_kind[pos+1]==TK_UNSIGNED ||
             ts.d_kind[pos+1]==TK_FLOAT_KW || ts.d_kind[pos+1]==TK_DOUBLE ||
             (paramName && same(pos+2,paramName)) || (paramSecond && same(pos+2,paramSecond)))) {
            spec=typeArguments();
        }
        if (take(TK_LPAREN)) {
            if (word(scope,"std")) for (unsigned i=candidate(id);i<nfunc;i=candidate(id,i+1))
                if (!funcs[i].owner && same(scope,funcs[i].ns) && same(id,funcs[i].name))
                    return call(scope,id,0,spec,depth);
            if (word(scope,"std") || (!qualified && (word(id,"malloc") || word(id,"free") ||
                word(id,"calloc") || word(id,"realloc")))) return builtin(id,depth);
            if (!qualified && owner) {
                unsigned p=declaring(owner,id,true);
                for (unsigned i=candidate(id);i<nfunc;i=candidate(id,i+1)) if (funcs[i].owner==p && same(id,funcs[i].name)) {
                    unsigned self=node(Self,owner,0);
                    nodes[self].readonly=funcs[nfunc].readonly;
                    nodes[self].lvalue=true;
                    return call(scope,id,self,spec,depth);
                }
            }
            unsigned callScope=scope;
            if (!qualified && callScope) {
                for (unsigned cs=callScope;;cs=(cs&Nested)?scopeParent[cs&~Nested]:0) {
                    bool any=false;
                    for (unsigned i=candidate(id);i<nfunc;i=candidate(id,i+1))
                        if (!funcs[i].owner && same(cs,funcs[i].ns) && same(id,funcs[i].name)) { any=true; break; }
                    if (any) { callScope=cs; break; }
                    if (!cs) break;
                }
            }
            return call(callScope,id,0,spec,depth);
        }
        for (unsigned i=candidate(id);i<nfunc;i=candidate(id,i+1))
            if (!funcs[i].owner && same(funcs[i].ns,scope) && same(funcs[i].name,id))
                return node(FunctionName,Designator,id,scope);
        if (owner && !qualified) return member(owner,id,0);
        fail("unknown name");
        return 0;
    }
    enum { ShiftPrec=7, AddPrec=8, UnaryPrec=10 };
    __device__ int precedence(unsigned op) {
        if (op==TK_STAR || op==TK_SLASH || op==TK_PERCENT) return 9;
        if (op==TK_PLUS || op==TK_MINUS) return AddPrec;
        if (op==TK_SHL || op==TK_SHR) return ShiftPrec;
        if (op>=TK_LT && op<=TK_GE) return 6;
        if (op==TK_EQ || op==TK_NE) return 5;
        if (op==TK_AMP) return 4;
        if (op==TK_CARET) return 3;
        if (op==TK_PIPE) return 2;
        if (op==TK_LAND) return 1;
        if (op==TK_LOR) return 0;
        return -1;
    }
    __device__ __noinline__ unsigned expression(int minPrec=0,unsigned depth=0) {
        if (depth>=MaxDepth || !ok()) { fail("expression nesting limit"); return 0; }
        unsigned x=primary(depth);
        while (ok()) {
            if (take(TK_LPAREN)) {
                unsigned t=nodes[x].type;
                if (record(t) && records[t-Record].callOperator)
                    x=call(records[t-Record].ns,records[t-Record].callOperator,x,0,depth);
                else x=indirectCall(x,depth);
            }
            else if (take(TK_LBRACK)) {
                unsigned index=expression(0,depth+1);
                need(TK_RBRACK,"expected ']'");
                if (!integral(nodes[index].type)) fail("array index must be integral");
                x=indirect(x,index);
            } else if (kind()==TK_INC || kind()==TK_DEC) {
                unsigned op=++pos;
                x=increment(x,op,false);
            } else if (kind()==TK_DOT || kind()==TK_ARROW) {
                if (take(TK_ARROW)) x=indirect(x);
                else ++pos;
                unsigned t=nodes[x].type;
                if (!record(t)) { fail("expected object"); return 0; }
                unsigned field=ident();
                bool direct=false;
                if (kind()==TK_COLON && pos+1<ts.total_tokens && ts.d_kind[pos+1]==TK_COLON) {
                    pos+=2;
                    unsigned p=Record;
                    while (p<Record+nrecord && !same(records[p-Record].name,field)) ++p;
                    if (!record(p)) { fail("unknown base qualifier"); return 0; }
                    x=adjust(t,x,p); t=p; field=ident(); direct=true;
                }
                if (take(TK_LPAREN)) {
                    x=call(records[t-Record].ns,field,x,0,depth);
                    if (ok() && direct) {
                        nodes[x].right=1;
                        if (funcs[nodes[x].value].pure) fail("qualified pure virtual call");
                    }
                }
                else x=member(t,field,x);
            } else break;
        }
        while (ok() && precedence(kind())>=minPrec) {
            unsigned op=kind(), tok=++pos;
            unsigned y=expression(precedence(op)+1,depth+1);
            unsigned l=nodes[x].type, r=nodes[y].type, t=Bool;
            if (scoped(l) || scoped(r)) {
                if (l!=r || !(op==TK_EQ || op==TK_NE || op==TK_LT || op==TK_GT || op==TK_LE || op==TK_GE))
                    fail("invalid scoped enum operands");
            } else if (l==TypeIdentity || r==TypeIdentity) {
                if (l!=r || (op!=TK_EQ && op!=TK_NE)) fail("expected typeid equality comparison");
            } else if (op==TK_LAND || op==TK_LOR) {
                if (!scalarValue(l) || !scalarValue(r)) fail("expected scalar operands");
            } else if (op==TK_SHL || op==TK_SHR) {
                if (!integral(l) || !integral(r)) requireInteger("expected integral shift operands");
                t=(l==LongLong || l==ULongLong || l==UInt)?l:Int;
                x=convert(t,x);
                y=convert((r==LongLong || r==ULongLong || r==UInt)?r:Int,y);
            } else if ((op==TK_PLUS || op==TK_MINUS) && pointer(l) && integral(r)) {
                if (!info(l).base) fail("void pointer arithmetic");
                t=l;
            } else if (op==TK_PLUS && integral(l) && pointer(r)) {
                if (!info(r).base) fail("void pointer arithmetic");
                t=r;
            } else if (op==TK_MINUS && pointer(l) && pointer(r)) {
                unsigned p=common(x,y);
                if (!pointer(p) || !info(p).base || info(l).base!=info(r).base)
                    fail("incompatible pointer difference");
                t=Int;
            } else {
                unsigned target=common(x,y);
                if (precedence(op)>=AddPrec && !numeric(target)) fail("invalid pointer arithmetic");
                if (op==TK_PERCENT && floating(target)) requireInteger("floating remainder unsupported");
                if (!pointer(target) || !info(target).width) {
                    x=convert(target,x); y=convert(target,y);
                }
                if (op==TK_AMP || op==TK_PIPE || op==TK_CARET) {
                    if (!integral(target)) requireInteger("expected integral bitwise operands");
                    t=target;
                } else if (precedence(op)>=AddPrec) t=target;
            }
            x=node(Binary,t,tok,x,y);
        }
        if (minPrec==0 && take(TK_QUEST)) {
            unsigned yes=expression(0,depth+1);
            need(TK_COLON,"expected ':' in conditional");
            unsigned no=expression(0,depth+1);
            if (!scalarValue(nodes[x].type)) fail("expected scalar condition");
            unsigned t=nodes[yes].type==nodes[no].type ? nodes[yes].type : common(yes,no);
            if (!scalarValue(t) && !scoped(t)) fail("invalid conditional operands");
            x=node(Conditional,t,x,convert(t,yes),convert(t,no));
        }
        return x;
    }
    // Normalize single precision at each operation. Hexadecimal output
    // preserves the computed significand through the second lexer pass.
    __device__ uint64_t fpBits(unsigned t,double v) {
        if (t==Float) v=double(float(v));
        if (!isfinite(v)) fail("non-finite floating constant");
        return __double_as_longlong(v);
    }
    __device__ double numberValue(unsigned type,uint64_t bits) {
        type=storage(type);
        if (floating(type)) return __longlong_as_double(bits);
        if (type==Char || type==SChar) return double((signed char)bits);
        if (type==Short) return double((short)bits);
        if (type==LongLong) return double((int64_t)bits);
        if (type==ULongLong) return double(bits);
        return type==Int ? double(int(bits)) : double(unsigned(bits));
    }
    __device__ void fpLiteral(unsigned t,uint64_t bits) {
        if (bits>>63) text(t==Float ? "(-1.0f * " : "(-1.0 * ");
        int exp=int((bits>>52)&2047);
        text(exp?"0x1.":"0x0.");
        for (int shift=48;shift>=0;shift-=4) ch("0123456789abcdef"[(bits>>shift)&15]);
        ch('p');
        exp=exp?exp-1023:-1022;
        if (exp<0) { ch('-'); exp=-exp; }
        num(exp);
        if (t==Float) ch('f');
        if (bits>>63) ch(')');
    }
    // A scalar compound literal supplies block lifetime for a converted
    // const reference. An exact lvalue binding keeps the original address.
    __device__ void reference(unsigned x,unsigned depth) {
        ch('&');
        if (nodes[x].lvalue) emit(x,depth);
        else {
            ch('('); typeText(nodes[x].type); text("){");
            emit(x,depth); ch('}');
        }
    }
    __device__ __noinline__ void emit(unsigned x,unsigned depth=0) {
        if (!ok() || depth>=MaxDepth) { fail("expression tree too deep"); return; }
        const Node& n=nodes[x];
        switch (n.op) {
        case DynamicCast:
            text("(("); typeText(n.type); text(")gcpp_cast"); num(info(nodes[n.left].type).base);
            ch('('); emit(n.left,depth+1); ch(','); num(n.value); text("))");
            break;
        case Identity:
            if (n.left) { ch('('); emit(n.left,depth+1); text(").gcpp_tag"); }
            else num(n.value);
            break;
        case Self: text("(*self)"); break;
        case ImplicitCopy: emit(n.left,depth+1); ch('='); emit(n.args[0],depth+1); break;
        case LiveIndex: live(n.value); break;
        case BaseObject:
            if (n.right) text("(*");
            if (n.left) { emit(n.left,depth+1); text(".b"); }
            else text("self->b");
            num(n.value);
            if (n.right) ch(')');
            break;
        case CurrentElement: tempName(n.value); ch('['); live(n.value); ch(']'); break;
        case Temporary: text("gcpp_ret"); num(n.value); break;
        case StringLiteral: name(unsigned(n.value)); break;
        case Library: emitLibrary(n,depth); break;
        case FunctionName: fail("function needs a target signature"); break;
        case FunctionAddress: symbol(funcs[n.value]); break;
        case LambdaRef: text("gcpp_L"); num(n.value); break;
        case Invoke:
            ch('('); emit(n.left,depth+1); text(")(");
            for (unsigned i=0;i<n.value;++i) {
                if (i) ch(',');
                emit(n.args[i],depth+1);
            }
            ch(')');
            break;
        case Prefix: case Postfix:
            ch('(');
            if (n.op==Prefix) name(n.value);
            emit(n.left,depth+1);
            if (n.op==Postfix) name(n.value);
            ch(')');
            break;
        case Address: case Deref:
            text(n.op==Address?"(&":"(*"); emit(n.left,depth+1); ch(')');
            break;
        case Index:
            ch('('); emit(n.left,depth+1); text(")["); emit(n.right,depth+1); ch(']');
            break;
        case Convert:
            if (pointer(n.type) && pointer(nodes[n.left].type) && derives(info(nodes[n.left].type).base,info(n.type).base)) {
                upName(info(nodes[n.left].type).base,info(n.type).base);
                ch('('); emit(n.left,depth+1); ch(')');
            } else if (pointer(n.type) && info(n.type).width) emit(n.left,depth+1);
            else {
                text("(("); typeText(n.type); ch(')'); emit(n.left,depth+1); ch(')');
            }
            break;
        case Literal: {
            unsigned raw=storage(n.type);
            if (n.type==Null) text("((void*)0)");
            else if (floating(n.type)) fpLiteral(n.type,n.value);
            else if (raw==ULongLong) { num64(n.value); text("ull"); }
            else if (raw==LongLong) {
                if ((int64_t)n.value<0) {
                    if (n.value==0x8000000000000000ull) text("(-9223372036854775807ll-1)");
                    else { text("(-"); num64(0ull-n.value); text("ll)"); }
                } else { num64(n.value); text("ll"); }
            }
            else if ((raw==Int || raw==SChar || raw==Short) && n.value>INT32_MAX) {
                if (n.value==0x80000000u) text("(-2147483647-1)");
                else { text("(-"); num(0u-n.value); ch(')'); }
            } else { num(n.value); if (raw==UInt) ch('u'); }
            break;
        }
        case Global:
            text("gcpp_A"); num(n.value);
            break;
        case Local:
            if (locals[n.value].ref) text("(*");
            ch('v'); num(n.value);
            if (locals[n.value].ref) ch(')');
            break;
        case Member:
            if (n.left) { emit(n.left,depth+1); ch('.'); }
            else text("self->");
            ch('f'); num(n.value);
            break;
        case Call: {
            const Function& f=funcs[n.value];
            if (f.escaping && x!=checkedCall) { fail("throwing call requires a whole expression"); break; }
            if (f.dynamic && !n.right) dispatchName(n.value);
            else symbol(f);
            ch('(');
            if (n.left) { ch('&'); emit(n.left,depth+1); }
            if (f.ctor && records[f.owner-Record].virtuals) text(nodes[n.left].op==BaseObject?",0":",1");
            for (unsigned i=0;i<f.count;++i) {
                if (i || n.left) ch(',');
                if (f.params[i].ref) reference(n.args[i],depth+1);
                else emit(n.args[i],depth+1);
            }
            if (f.escaping) {
                if (n.left || f.count) ch(',');
                ch('&'); payload(serial);
            }
            ch(')');
            break;
        }
        case Complement:
            text("(~"); emit(n.left,depth+1); ch(')');
            break;
        case Not:
            text("(!"); emit(n.left,depth+1); ch(')');
            break;
        case Negate:
            // The C backend lowers unary minus as 0-x, losing negative zero.
            // Multiplication by -1 preserves the sign of a zero operand.
            text(n.type==Float?"(-1.0f * ":n.type==Double?"(-1.0 * ":"(- ");
            emit(n.left,depth+1); ch(')');
            break;
        case Conditional:
            ch('('); emit(n.value,depth+1); text(" ? "); emit(n.left,depth+1);
            text(" : "); emit(n.right,depth+1); ch(')');
            break;
        case Binary:
            ch('('); emit(n.left,depth+1); ch(' '); name(n.value); ch(' ');
            emit(n.right,depth+1); ch(')');
            break;
        }
    }

    // constexpr functions in this subset consist of one return expression.
    // Keep their trees so calls can be evaluated with a fresh parameter frame.
    __device__ __noinline__ uint64_t evaluate(unsigned x,const uint64_t* env=nullptr,unsigned depth=0) {
        if (!ok() || depth>=MaxDepth || ++budget>4096) { fail("constexpr evaluation limit"); return 0; }
        const Node& n=nodes[x];
        if (n.op==Literal) return n.value;
        if (n.op==Convert) {
            unsigned src=storage(nodes[n.left].type);
            if (scoped(n.type) && src==storage(n.type)) return evaluate(n.left,env,depth+1);
            if (!numeric(src) || !numeric(n.type)) { fail("pointer constant unsupported"); return 0; }
            double v=numberValue(src,evaluate(n.left,env,depth+1));
            if (n.type==Bool) return v!=0;
            if (n.type==Char) {
                if (v<0 || v>127) fail("constexpr character outside ASCII");
                return unsigned(v);
            }
            if (floating(n.type)) return fpBits(n.type,v);
            if (n.type>=SChar && n.type<=UShort) {
                const bool sign=n.type==SChar || n.type==Short;
                const unsigned range=1u<<(8*scalarSize(n.type));
                if (floating(src)) {
                    v=trunc(v);
                    const double low=sign?-double(range/2):0.0;
                    if (!(v>=low && v<low+range)) {
                        fail("constexpr conversion out of range"); return 0;
                    }
                }
                unsigned bits=unsigned((long long)v)&(range-1);
                return sign && bits>=range/2 ? bits-range : bits;
            }
            if (n.type==LongLong || n.type==ULongLong) {
                if (floating(src)) {
                    v=trunc(v);
                    if (n.type==ULongLong ? (v<0 || v>=18446744073709551616.0) : (v<-9223372036854775808.0 || v>=9223372036854775808.0)) {
                        fail("constexpr conversion out of range"); return 0;
                    }
                    return n.type==ULongLong ? (uint64_t)v : (uint64_t)(int64_t)v;
                }
                uint64_t raw=evaluate(n.left,env,depth+1);
                if (src==LongLong || src==ULongLong) return raw;
                if (src==Int) return (uint64_t)(int64_t)(int)raw;
                if (src==Short) return (uint64_t)(int64_t)(short)raw;
                if (src==SChar || src==Char) return (uint64_t)(int64_t)(signed char)raw;
                return (uint64_t)unsigned(raw);
            }
            if (floating(src)) {
                v=trunc(v);
                if (n.type==UInt ? (v<0 || v>UINT32_MAX) : (v<INT32_MIN || v>INT32_MAX)) {
                    fail("constexpr conversion out of range"); return 0;
                }
            }
            return unsigned((long long)v);
        }
        if (n.op==Local && env && n.value<Args) return env[n.value];
        if (n.op==Call && funcs[n.value].constant) {
            const Function& f=funcs[n.value];
            uint64_t values[Args];
            for (unsigned i=0;i<f.count;++i) values[i]=evaluate(n.args[i],env,depth+1);
            return evaluate(f.body,values,depth+1);
        }
        if (n.op==Conditional) {
            unsigned branch=numberValue(nodes[n.value].type,evaluate(n.value,env,depth+1))!=0 ? n.left : n.right;
            return evaluate(branch,env,depth+1);
        }
        if (n.op!=Binary && n.op!=Negate && n.op!=Complement && n.op!=Not) { fail("not a constant expression"); return 0; }
        uint64_t lhs=evaluate(n.left,env,depth+1);
        unsigned lt=nodes[n.left].type, rt=nodes[n.right].type;
        double left=numberValue(lt,lhs);
        if (n.op==Not) return left==0;
        if (n.op==Complement) return (lt==LongLong || lt==ULongLong) ? ~lhs : ~unsigned(lhs);
        if (n.op==Negate) {
            if (floating(lt)) return fpBits(lt,-left);
            if (lt==LongLong) {
                if (lhs==0x8000000000000000ull) fail("constexpr overflow");
                return 0ull-lhs;
            }
            if (lt==ULongLong) return 0ull-lhs;
            if (lt==Int && lhs==0x80000000u) fail("constexpr overflow");
            return 0u-unsigned(lhs);
        }
        unsigned op=ts.d_kind[n.value-1];
        if (op==TK_LAND && left==0) return 0;
        if (op==TK_LOR && left!=0) return 1;
        uint64_t rhs=evaluate(n.right,env,depth+1);
        if (op==TK_LAND || op==TK_LOR) return numberValue(rt,rhs)!=0;
        if (floating(lt) || floating(rt)) {
            double right=numberValue(rt,rhs);
            if (lt!=Double && rt!=Double) { left=float(left); right=float(right); }
            if (op==TK_SLASH && right==0) { fail("invalid constexpr division"); return 0; }
            if (n.type==Bool) return op==TK_LT?left<right:op==TK_LE?left<=right:op==TK_GT?left>right:
                op==TK_GE?left>=right:op==TK_EQ?left==right:left!=right;
            return fpBits(n.type,op==TK_PLUS?left+right:op==TK_MINUS?left-right:
                          op==TK_STAR?left*right:left/right);
        }
        if (storage(lt)==LongLong || storage(lt)==ULongLong) {
            bool u64=storage(lt)==ULongLong;
            if (op==TK_AMP) return lhs&rhs;
            if (op==TK_PIPE) return lhs|rhs;
            if (op==TK_CARET) return lhs^rhs;
            if (op==TK_SHL || op==TK_SHR) {
                if (rhs>=64) { fail("invalid constexpr shift count"); return 0; }
                if (op==TK_SHL) return lhs<<rhs;
                return u64?(lhs>>rhs):(uint64_t)((int64_t)lhs>>rhs);
            }
            if ((op==TK_SLASH || op==TK_PERCENT) && (!rhs || (!u64 && lhs==0x8000000000000000ull && rhs==UINT64_MAX))) {
                fail("invalid constexpr division"); return 0;
            }
            if (u64) {
                return op==TK_PLUS?lhs+rhs:op==TK_MINUS?lhs-rhs:op==TK_STAR?lhs*rhs:
                       op==TK_SLASH?lhs/rhs:op==TK_PERCENT?lhs%rhs:op==TK_LT?lhs<rhs:
                       op==TK_LE?lhs<=rhs:op==TK_GT?lhs>rhs:op==TK_GE?lhs>=rhs:
                       op==TK_EQ?lhs==rhs:lhs!=rhs;
            }
            int64_t a64=(int64_t)lhs, b64=(int64_t)rhs;
            return op==TK_PLUS?(uint64_t)(a64+b64):op==TK_MINUS?(uint64_t)(a64-b64):
                   op==TK_STAR?(uint64_t)(a64*b64):op==TK_SLASH?(uint64_t)(a64/b64):
                   op==TK_PERCENT?(uint64_t)(a64%b64):op==TK_LT?(a64<b64):
                   op==TK_LE?(a64<=b64):op==TK_GT?(a64>b64):op==TK_GE?(a64>=b64):
                   op==TK_EQ?(a64==b64):(a64!=b64);
        }
        unsigned l=unsigned(lhs), r=unsigned(rhs);
        bool u=storage(lt)==UInt;
        if (op==TK_AMP) return l&r;
        if (op==TK_PIPE) return l|r;
        if (op==TK_CARET) return l^r;
        if (op==TK_SHL || op==TK_SHR) {
            if (r>=32) { fail("invalid constexpr shift count"); return 0; }
            if (op==TK_SHL) return l<<r;
            return u?l>>r:unsigned(int(l)>>r);
        }
        if ((op==TK_SLASH || op==TK_PERCENT) && (!r || (!u && l==0x80000000u && r==UINT32_MAX))) {
            fail("invalid constexpr division"); return 0;
        }
        if (u && op==TK_STAR) return l*r;
        long long a=u?(long long)l:int(l), b=u?(long long)r:int(r);
        long long v=op==TK_PLUS?a+b:op==TK_MINUS?a-b:op==TK_STAR?a*b:op==TK_SLASH?a/b:
            op==TK_PERCENT?a%b:op==TK_LT?a<b:op==TK_LE?a<=b:op==TK_GT?a>b:
            op==TK_GE?a>=b:op==TK_EQ?a==b:a!=b;
        if (!u && (v<INT32_MIN || v>INT32_MAX)) fail("constexpr overflow");
        return unsigned(v);
    }
    __device__ void constant(unsigned type,unsigned id) {
        if (nconstant==Locals || !type || (type>=Record && !scoped(type))) { fail("invalid constexpr declaration"); return; }
        for (unsigned i=0;i<nlocal;++i)
            if (same(locals[i].name,id)) fail("duplicate local");
        for (unsigned i=0;i<nconstant;++i)
            if (same(constants[i].name,id) && same(constants[i].ns,ns)) fail("duplicate constant");
        need(TK_ASSIGN,"expected constexpr initializer");
        unsigned x=expression();
        need(TK_SEMI,"expected ';'");
        x=convert(type,x);
        budget=0;
        uint64_t value=evaluate(x);
        constants[nconstant++]={ns,id,type,value};
    }
    __device__ unsigned bound(bool optional) {
        if (optional && take(TK_RBRACK)) return 0;
        unsigned x=expression();
        if (!integral(nodes[x].type)) fail("expected integral array bound");
        budget=0;
        uint64_t n=evaluate(x);
        if (!n || n>65536) fail("array bound out of range");
        need(TK_RBRACK,"expected ']' after array bound");
        return unsigned(n);
    }
    __device__ void initializer(unsigned t,bool global) {
        unsigned x=convert(t,expression());
        if (global) {
            budget=0;
            uint64_t bits=evaluate(x);
            x=node(Literal,t,bits);
        }
        emit(x);
    }
    __device__ __noinline__ void aggregateInit(unsigned t,bool global,unsigned depth=0) {
        if (depth>=MaxDepth) { fail("aggregate nesting limit"); return; }
        if (record(t) && records[t-Record].constructed) { fail("nontrivial array elements unsupported"); return; }
        need(TK_LBRACE,"expected aggregate initializer");
        ch('{');
        const Aggregate& r=records[t-Record];
        unsigned i=0;
        while (ok() && kind()!=TK_RBRACE) {
            if (i==r.bases+r.count) { fail("too many field initializers"); return; }
            if (i) ch(',');
            if (i<r.bases) aggregateInit(r.parent[i],global,depth+1);
            else initializer(r.fields[i-r.bases].type,global);
            ++i;
            if (!take(TK_COMMA)) break;
        }
        if (r.defaultCount) fieldDefaults(r,i);
        else if (!i) ch('0');
        need(TK_RBRACE,"expected end of aggregate initializer"); ch('}');
    }
    __device__ void fieldDefaults(const Aggregate& r,unsigned first) {
        for (unsigned i=first;i<r.count;++i) {
            if (i) ch(',');
            if (r.defaults[i]) emit(r.defaults[i]);
            else ch('0');
        }
    }
    __device__ unsigned elements(unsigned type,unsigned limit,bool global) {
        need(TK_LBRACE,"expected array initializer list");
        ch('{');
        unsigned n=0;
        while (ok() && kind()!=TK_RBRACE) {
            if (n==limit) { fail("too many array elements"); break; }
            if (n++) ch(',');
            if (record(type)) aggregateInit(type,global);
            else initializer(type,global);
            if (!take(TK_COMMA)) break;
        }
        need(TK_RBRACE,"expected end of array initializer");
        if (!n) ch('0');
        ch('}');
        return n;
    }
    __device__ void array(unsigned t,unsigned id,bool ro,bool global=false) {
        if (record(t) && records[t-Record].defaultCount) {
            fail("array of records with default member initializers unsupported"); return;
        }
        unsigned count=bound(true);
        unsigned width=take(TK_LBRACK)?bound(false):0;
        unsigned limit=65536u/(width?width:1);
        if (count>limit) { fail("array exceeds element limit"); return; }
        // Backpatch an inferred outer bound after the list has been parsed.
        ch('['); unsigned patch=result.size; text("     ]");
        if (width) { ch('['); num(width); ch(']'); }
        bool init=take(TK_ASSIGN);
        if (init || kind()==TK_LBRACE) {
            ch('=');
            unsigned actual=0;
            if (!width) actual=elements(t,count?count:limit,global);
            else {
                need(TK_LBRACE,"expected matrix initializer");
                ch('{');
                while (ok() && kind()!=TK_RBRACE) {
                    if (actual==(count?count:limit)) { fail("too many array rows"); return; }
                    if (actual++) ch(',');
                    elements(t,width,global);
                    if (!take(TK_COMMA)) break;
                }
                need(TK_RBRACE,"expected end of matrix initializer");
                if (!actual) text("{0}");
                ch('}');
            }
            if (!count) count=actual;
        } else if (ro) fail("const array requires initialization");
        if (!count || !ok()) { fail("cannot infer array bound"); return; }
        unsigned end=result.size;
        result.size=patch; num(count); result.size=end;
        Var v{id,ptr(t,ro,width),false,true,count};
        if (global) {
            scopes[nglobal]=ns;
            globals[nglobal++]=v;
        } else bind(v);
    }
#ifdef _WIN32
    // Use the CRT's lock even for subsequent calls. An unsynchronised read
    // of the guard would race with publication on a different thread.
    __device__ __noinline__ void staticScalar() {
        bool ro=take(TK_CONST);
        unsigned t=scalar();
        if (!ro || (!numeric(t) && !scoped(t))) { fail("expected static const scalar"); return; }
        unsigned id=ident();
        need(TK_ASSIGN,"expected static initializer");
        unsigned before=nnodes;
        unsigned x=convert(t,expression());
        need(TK_SEMI,"expected ';' after static initializer");
        for (unsigned i=before+1;i<=nnodes && ok();++i) {
            const auto& n=nodes[i];
            if (n.op==Invoke || (n.op==Call && !funcs[n.value].noThrow)) {
                fail("static initializer requires noexcept calls"); return;
            }
        }
        if (!ok()) return;
        staticGuards=true;
        text("static int gcpp_guard"); num(id); text("=0;static ");
        typeText(t); ch('v'); num(nlocal); text("=0;\n");
        text("_Init_thread_header(&gcpp_guard"); num(id); text(");if(gcpp_guard");
        num(id); text("==-1){v"); num(nlocal); ch('='); emit(x);
        text(";_Init_thread_footer(&gcpp_guard"); num(id); text(");}\n");
        bind({id,t,false,true});
    }
#endif
    __device__ void simple(bool forInit=false) {
#ifdef _WIN32
        if (!forInit && take(TK_STATIC)) { staticScalar(); return; }
#endif
        unsigned startStatement=forInit?~0u:result.size;
        bool ce=match("constexpr"), ro=take(TK_CONST);
        if (take(TK_AUTO)) {
            if (ce) fail("constexpr auto unsupported");
            autoLocal(ro,forInit);
            return;
        }
        unsigned saved=pos;
        if (stdPrefix()) {
            if (match("pair")) {
                if (forInit || ce) { fail("expected block-scope pair"); return; }
                need(TK_LT,"expected pair types");
                unsigned a=scalar(); need(TK_COMMA,"expected pair separator");
                unsigned b=scalar(); need(TK_GT,"expected end of pair types");
                if (!numeric(a) || !numeric(b)) { fail("expected numeric pair"); return; }
                pairLocal(ident(),ro,a,b); return;
            }
            if (match("string")) {
                if (forInit || ce) fail("expected block-scope string");
                stringLocal(ro); return;
            }
            bool fixed=match("array");
            if (fixed || match("vector")) {
                if (forInit || ce) { fail("expected block-scope container"); return; }
                container(fixed,ro);
                return;
            }
            pos=saved;
        }
        unsigned t=scalar();
        bool isVoid=!t && take(TK_VOID);
        if (!t && !isVoid) t=lookupRecord();
        if (t || isVoid) t=stars(t,ro);
        unsigned id=0;
        if ((t || isVoid) && startsCallback()) t=callbackType(t,id,true);
        if (t) {
            bool ref=!id && take(TK_AMP);
            if (!id) id=ident();
            if (ce && !ref) { constant(t,id); ch(';'); return; }
            if (ce || (ref && !numeric(t) && !record(t) && !scoped(t))) { fail("unsupported reference type"); return; }
            typeText(t); if (ref) ch('*');
            ch('v'); num(nlocal);
            if (take(TK_LBRACK)) {
                if (ref) { fail("array of references"); return; }
                if (managed(t)) {
                    if (forInit) { fail("object array requires block scope"); return; }
                    unsigned count=bound(false);
                    if (kind()==TK_LBRACK) { fail("nontrivial multidimensional array"); return; }
                    objectArray(t,id,ro,count,false);
                    return;
                }
                array(t,id,ro);
                need(TK_SEMI,"expected ';' after array"); text(";\n");
                return;
            }
            if (record(t) && !ref) {
                if (managed(t)) {
                    if (forInit) { fail("object requires block scope"); return; }
                    construct(t);
                } else if (kind()!=TK_SEMI) {
                    take(TK_ASSIGN);
                    ch('='); aggregateInit(t,false);
                } else if (records[t-Record].defaultCount) {
                    text("={"); fieldDefaults(records[t-Record],0); ch('}');
                }
            } else {
                need(TK_ASSIGN,"expected initializer");
                unsigned a=expression();
                if (ref && !ro && ((nodes[a].type!=t && !derives(nodes[a].type,t)) || !nodes[a].lvalue || nodes[a].readonly || nodes[a].moved))
                    fail("invalid reference binding");
                a=convert(t,a);
                prepare(a,startStatement);
                ch('=');
                if (ref) reference(a,0); else emit(a);
            }
            bind({id,t,ref,ro});
        } else {
            if (ce || ro) { fail("expected declaration"); return; }
            update(startStatement);
        }
        need(TK_SEMI,"expected ';' after statement"); text(";\n");
    }
    __device__ void update(unsigned startStatement=~0u) {
        unsigned a=expression();
        const Node& lhs=nodes[a];
        unsigned op=kind();
        if ((lhs.op==Call || lhs.op==Library || lhs.op==Invoke || lhs.op==Prefix || lhs.op==Postfix) &&
            (op==TK_SEMI || op==TK_RPAREN)) { if (!prepare(a,startStatement)) emit(a); return; }
        if (!lhs.lvalue || lhs.readonly || (!numeric(lhs.type) && !pointer(lhs.type) && !callback(lhs.type))) {
            fail("not a writable scalar"); return;
        }
        if (op!=TK_ASSIGN && (callback(lhs.type) || lhs.type==Bool || (pointer(lhs.type) && !info(lhs.type).base))) {
            fail("invalid scalar update"); return;
        }
        if (lhs.op==Library && lhs.value==At) prepare(a,startStatement);
        emit(a);
        if (op<TK_ASSIGN || op>TK_SUB_ASSIGN) { fail("expected assignment or update"); return; }
        name(++pos);
        unsigned b=expression();
        if (op==TK_ASSIGN) b=convert(lhs.type,b);
        else if (pointer(lhs.type)) {
            if ((op!=TK_ADD_ASSIGN && op!=TK_SUB_ASSIGN) || !integral(nodes[b].type))
                fail("invalid pointer update");
        } else if (!numeric(nodes[b].type)) fail("assignment type mismatch");
        else if (op==TK_MOD_ASSIGN && (floating(lhs.type) || floating(nodes[b].type)))
            requireInteger("floating remainder unsupported");
        prepare(b,startStatement);
        emit(b);
    }
    __device__ void condition() {
        unsigned x=expression();
        if (!scalarValue(nodes[x].type)) fail("expected scalar condition");
        emit(x);
    }
    __device__ void test() {
        need(TK_LPAREN,"expected '(' before condition");
        ch('('); condition(); ch(')');
        need(TK_RPAREN,"expected ')' after condition");
    }
    __device__ void returnValue() {
        Function& f=funcs[nfunc];
        unsigned startReturn=result.size;
        bool cleanupNeeded=ownsStorage();
        if (cleanupNeeded) {
            text("{ ");
            if (f.type) { typeText(f.type); text("gcpp_result="); }
        } else text("return ");
        if (f.type) {
            f.body=expression();
            f.body=convert(f.type,f.body);
            prepare(f.body,startReturn);
            emit(f.body);
        }
        need(TK_SEMI,"expected ';' after return"); text(";\n");
        if (cleanupNeeded) {
            cleanup(0);
            text(f.type?"return gcpp_result;}\n":"return;}\n");
        }
    }
    // Give unbraced control bodies their own scope as well. Explicit braces
    // in the output also preserve the association of a dangling else.
    __device__ __noinline__ bool body(unsigned depth) {
        unsigned saved=nlocal, constantsBefore=nconstant, base=scopeBase;
        scopeBase=nlocal;
        text("{\n");
        bool returns=false;
        if (take(TK_LBRACE)) {
            while (ok() && kind()!=TK_RBRACE && kind()!=TK_EOF)
                returns=statement(depth+1) || returns;
            need(TK_RBRACE,"expected end of block");
        } else returns=statement(depth+1);
        cleanup(saved);
        text("}\n");
        nlocal=saved; nconstant=constantsBefore; scopeBase=base;
        return returns;
    }
    __device__ bool selection(unsigned depth) {
        need(TK_LPAREN,"expected '(' after switch");
        unsigned x=expression();
        if (!integral(nodes[x].type) && !scoped(nodes[x].type)) requireInteger("switch requires integer");
        text("switch("); emit(x); text("){\n");
        need(TK_RPAREN,"expected ')' after switch");
        need(TK_LBRACE,"expected switch body");
        unsigned start=ncase;
        bool fallback=false, label=false, returns=false;
        unsigned priorBreaks=breaks;
        ++switches;
        jumpBase[loops+switches]=nlocal;
        while (ok() && kind()!=TK_RBRACE && kind()!=TK_EOF) {
            if (take(TK_CASE)) {
                unsigned key=expression();
                if (nodes[key].type!=nodes[x].type && !integerOnly) fail("case type mismatch");
                budget=0;
                unsigned value=unsigned(evaluate(key));
                if (ncase>=128) { fail("case limit"); break; }
                for (unsigned i=start;i<ncase;++i) if (cases[i]==value) fail("duplicate case");
                cases[ncase++]=value;
                text("case "); emit(node(Literal,nodes[x].type,value)); text(":\n");
            } else if (take(TK_DEFAULT)) {
                if (fallback) fail("duplicate default");
                fallback=true; text("default:\n");
            } else {
                if (!label) { fail("expected case or default"); break; }
                unsigned saved=nlocal, before=nconstant;
                returns=statement(depth+1) || returns;
                if (saved!=nlocal || before!=nconstant) fail("use braces around case declarations");
                continue;
            }
            returns=false; label=true; need(TK_COLON,"expected ':' after label");
        }
        need(TK_RBRACE,"expected end of switch"); text("}\n");
        --switches; ncase=start;
        // Without a break, earlier labels either return or fall through.
        return fallback && returns && breaks==priorBreaks;
    }
    __device__ __noinline__ bool statement(unsigned depth) {
        if (!ok() || depth>=MaxDepth) { fail("statement nesting limit"); return false; }
        if (take(TK_SEMI)) { ch(';'); return false; }
        if (kind()==TK_LBRACE) return body(depth);
        if (objectVectorStatement()) return false;
        if (match("try")) return tryBlock(depth);
        if (match("throw")) { raiseException(); return true; }
        if (take(TK_RETURN)) {
            if (funcs[nfunc].dtor && records[owner-Record].bases) fail("early return from derived destructor");
            returnValue();
            return true;
        }
        if (kind()==TK_IDENT && pos+1<ts.total_tokens && ts.d_kind[pos+1]==TK_ADD_ASSIGN) {
            for (unsigned i=nlocal;i>0;--i) if (same(locals[i-1].name,pos+1)) {
                if (locals[i-1].type!=Vector+Char) break;
                if (locals[i-1].readonly) fail("cannot mutate const string");
                pos+=2;
                unsigned a=expression();
                appendString(i-1,a);
                need(TK_SEMI,"expected ';' after append");
                return false;
            }
        }
        if (match("delete")) { release(); return false; }
        if (take(TK_IF)) {
            text("if"); test();
            bool yes=body(depth);
            if (!take(TK_ELSE)) return false;
            text("else ");
            return body(depth) && yes;
        }
        if (take(TK_FOR)) {
            unsigned saved=nlocal, constantsBefore=nconstant, base=scopeBase;
            scopeBase=nlocal;
            need(TK_LPAREN,"expected '(' after for");
            if (rangeFor(depth)) {
                nlocal=saved; nconstant=constantsBefore; scopeBase=base;
                return false;
            }
            text("for(");
            if (take(TK_SEMI)) ch(';'); else simple(true);
            if (kind()!=TK_SEMI) condition();
            need(TK_SEMI,"expected ';' after for condition"); ch(';');
            if (kind()!=TK_RPAREN) update();
            need(TK_RPAREN,"expected ')' after for update"); ch(')');
            loopBody(depth);
            nlocal=saved; nconstant=constantsBefore; scopeBase=base;
        } else if (take(TK_WHILE)) {
            text("while"); test();
            loopBody(depth);
        } else if (take(TK_DO)) {
            text("do ");
            loopBody(depth);
            need(TK_WHILE,"expected while after do"); text("while"); test();
            need(TK_SEMI,"expected ';' after do-while"); text(";\n");
        } else if (take(TK_SWITCH)) return selection(depth);
        else if (kind()==TK_BREAK || kind()==TK_CONTINUE) {
            if (kind()==TK_BREAK) ++breaks;
            if (!loops && (kind()==TK_CONTINUE || !switches)) fail("invalid jump outside loop or switch");
            if (!ok()) return false;
            cleanup(kind()==TK_BREAK ? jumpBase[loops+switches] : loopBase[loops-1]);
            name(++pos); need(TK_SEMI,"expected ';' after jump"); text(";\n");
        } else simple();
        return false;
    }
    // Keep signature checks, pointer interning and overload registration in
    // lexical order. Only a self-contained scalar body may be copied.
    __device__ bool reuseBody() {
        unsigned first=specialization&255, second=specialization>>8;
        if (!preparedCount || first<Int || first>Double || !paramName ||
            (paramSecond ? second<Int || second>Double : second!=0) ||
            owner || nrecord || nconstant || nalias || nglobal || ncb || nlambda ||
            nnodes || exceptions || heap || pairs) return false;
        unsigned i=preparedBase+(first-Int)+(second ? (second-Int)*ScalarTypes : 0);
        if (i>=preparedCount) return false;
        const Parser& p=prepared[i];
        if (p.bodyStart!=pos || p.paramName!=paramName || p.paramSecond!=paramSecond ||
            p.specialization!=specialization || !p.ok() || p.nfunc!=1 ||
            p.nptr!=p.signaturePointers || p.integerOnly || p.ncb || p.nrecord ||
            p.serial || p.heap || p.exceptions || p.pairs || p.staticGuards || p.funcs[0].escaping) return false;
        for (unsigned t=0;t<Record;++t) if (p.helpers[t] || p.sums[t]) return false;
        unsigned bytes=p.result.size-p.bodyOffset;
        if (bytes>sizeof(out)-result.size) return false;
        memcpy(out+result.size,p.out+p.bodyOffset,bytes);
        result.size+=bytes;
        pos=p.pos;
        ++result.reused;
        return true;
    }
    __device__ void function(unsigned type,unsigned id,bool ce,bool cLink,bool ctor=false,bool dtor=false,bool virt=false,bool internal=false,bool returnsRef=false) {
        if (nfunc>=Functions) { fail("too many definitions"); return; }
        const unsigned savedNodes=nnodes;
        Function& f=funcs[nfunc];
        f.ctor=ctor; f.dtor=dtor;
        f.ns=ns; f.owner=owner; f.type=type; f.name=id; f.constant=ce;
        f.specialization=specialization;
        bool mainFn=!ns && !owner && word(id,"main");
        f.cLink=cLink || mainFn;
        f.exported=msvcExport;
        f.internal=internal;
        f.returnsRef=returnsRef;
        if ((ce && (!type || owner)) || (f.cLink && (owner || specialization))) fail("invalid function qualifiers");
        unsigned saved=nconstant;
        nlocal=0;
        if (kind()==TK_VOID && pos+1<ts.total_tokens && ts.d_kind[pos+1]==TK_RPAREN) pos+=2;
        else if (!take(TK_RPAREN)) {
            do {
                if (f.count==Args) { fail("too many parameters"); return; }
                bool ro=take(TK_CONST);
                bool deduced=!owner && paramName && kind()==TK_IDENT &&
                    (same(pos+1,paramName) || (paramSecond && same(pos+1,paramSecond)));
                unsigned t=scalar();
                bool isVoid=!t && take(TK_VOID);
                if (!t && !isVoid) t=lookupRecord();
                if (!t && !isVoid) { fail("expected parameter type"); return; }
                t=stars(t,ro);
                unsigned nameId=0;
                // Both callbacks and pointers to fixed-width rows start
                // with (*name). Inspect the suffix before parsing either.
                bool row=false;
                if (startsCallback()) {
                    unsigned close=pos+2;
                    if (close<ts.total_tokens && ts.d_kind[close]==TK_IDENT) ++close;
                    row=close+1<ts.total_tokens && ts.d_kind[close]==TK_RPAREN &&
                        ts.d_kind[close+1]==TK_LBRACK;
                    if (row) {
                        if (!numeric(t)) { fail("expected scalar row element"); return; }
                        pos+=2;
                        if (kind()==TK_IDENT) nameId=ident();
                        pos+=2;
                        t=ptr(t,ro,bound(false));
                        ro=false;
                    } else t=callbackType(t,nameId,true);
                }
                bool move=!nameId && take(TK_LAND);
                bool ref=move || (!nameId && take(TK_AMP));
                if (!nameId && kind()!=TK_COMMA && kind()!=TK_RPAREN && kind()!=TK_LBRACK) nameId=ident();
                if (!row && take(TK_LBRACK)) {
                    bound(true);
                    unsigned width=take(TK_LBRACK)?bound(false):0;
                    t=ptr(t,ro,width); ro=false;
                }
                if (!t || (record(t) && !ref) || (move && (!record(t) || ro)) || (ref && (ce || (pointer(t) && info(t).width))) || (ce && pointer(t))) {
                    fail("unsupported parameter type"); return;
                }
                Var v{nameId,t,ref,ro,0,deduced};
                v.rvalue=move;
                f.params[f.count++]=v;
                if (nameId) bind(v);
                else locals[nlocal++]=v; // Unnamed parameters still occupy ABI slots.
            } while (take(TK_COMMA));
            need(TK_RPAREN,"expected ')' after parameters");
        }
        if (cLink && id && ts.d_len[id-1]>=5) {
            const char* p=ts.d_src+ts.d_off[id-1];
            if (p[0]=='g' && p[1]=='c' && p[2]=='p' && p[3]=='p' && p[4]=='_')
                fail("reserved C linkage prefix");
        }
        if (mainFn) {
            bool args=f.count==2 && f.params[0].type==Int && !f.params[0].ref &&
                      !f.params[1].ref && f.params[1].type==ptr(ptr(Char,false),false);
            if (type!=Int || (f.count && !args)) fail("expected int main() or int main(int,char**)");
        }
        f.readonly=owner && take(TK_CONST);
        f.noThrow=match("noexcept");
        if (owner && !ctor && !dtor) virtualMethod(f,virt);
        if (dtor) {
            Aggregate& r=records[owner-Record];
            if (match("override") && !r.virtualDelete) fail("destructor does not override");
            r.virtualDelete|=virt;
        }
        bool defaultDtor=dtor && take(TK_ASSIGN);
        if (defaultDtor) {
            if (!match("default")) fail("expected default destructor");
            need(TK_SEMI,"expected ';' after default destructor");
        }
        if (ctor && f.count==1 && f.params[0].type==owner && f.params[0].ref) {
            Aggregate& r=records[owner-Record];
            if (f.params[0].rvalue) r.moveCtor=nfunc+1;
            else if (f.params[0].readonly) r.copyCtor=nfunc+1;
        }
        f.prototype=!owner && !specialization && !mainFn && !ce && kind()==TK_SEMI;
        if (returnsRef && (!f.prototype || cLink)) {
            fail("reference return requires a C++ prototype"); return;
        }
        unsigned prior=nfunc;
        for (unsigned i=candidate(id);i<nfunc;i=candidate(id,i+1)) {
            const Function& g=funcs[i];
            if (g.ctor!=ctor || g.dtor!=dtor || !same(g.name,id)) continue;
            const bool bothC=g.cLink && f.cLink;
            if (!same(g.ns,ns) || g.owner!=owner || g.specialization!=specialization || f.count!=g.count) {
                if (bothC) fail("duplicate C linkage name");
                continue;
            }
            bool duplicate=true;
            for (unsigned j=0;j<f.count;++j) {
                Var a=f.params[j], b=g.params[j];
                if (a.type!=b.type || a.ref!=b.ref || a.rvalue!=b.rvalue || (a.ref && a.readonly!=b.readonly)) duplicate=false;
            }
            if (!duplicate) {
                if (bothC) fail("duplicate C linkage name");
                continue;
            }
            if (!g.prototype && !f.prototype) {
                fail(bothC?"duplicate C linkage name":"duplicate overload");
                return;
            }
            if (g.type!=f.type || g.returnsRef!=f.returnsRef || g.noThrow!=f.noThrow || g.cLink!=f.cLink ||
                g.exported!=f.exported || g.internal!=f.internal || g.constant!=f.constant || g.escaping) {
                fail("conflicting function declaration");
                return;
            }
            prior=i;
            break;
        }
        if (prior<nfunc && f.prototype) {
            ++pos;
            f=Function{};
            nlocal=0; nconstant=saved;
            return;
        }
        if ((ctor || dtor) && f.readonly) fail("invalid const special member");
        if (dtor && f.count) fail("destructor takes no arguments");
        if (f.dynamic) { dispatchSignature(nfunc); text(";\n"); }
        if (f.pure) { finishFunction(); nlocal=0; nconstant=saved; return; }
        if (internal || (ns && word(ns,"std") && specialization)) text("static ");
        unsigned signatureStart=result.size;
        typeText(type); specialSignature(f);
        for (unsigned i=0;i<f.count;++i) {
            if (i || owner) ch(',');
            unsigned t=locals[i].type;
            unsigned width=pointer(t)?info(t).width:0;
            typeText(width?info(t).base:t);
            if (locals[i].ref) ch('*');
            ch('v'); num(i);
            if (width) { text("[]["); num(width); ch(']'); }
        }
        unsigned signatureEnd=result.size;
        if (!owner && !f.count) text("void");
        // Imports must retain their exact external names for COFF relocations.
        // Register the signature for overload resolution without emitting a body.
        bool imported=f.prototype && take(TK_SEMI);
        if (msvcExport && prior==nfunc) exportPrototype(f,signatureStart,!imported);
        if (imported) {
            if (!msvcExport) text(");\n");
            finishFunction(); nlocal=0; nconstant=saved;
            return;
        }
        text("){\n");
        baseReady=false;
        if (ctor) initializers(take(TK_COLON));
        if (dtor) activate();
        if (!defaultDtor) need(TK_LBRACE,"expected function body");
        if (ok() && !ce && !owner && specialization) {
            bodyStart=pos;
            bodyOffset=result.size;
            signaturePointers=nptr;
            if (reuseBody()) {
                f.body=0;
                finishFunction(); nlocal=0; nconstant=saved;
                return;
            }
        }
        if (ce) {
            need(TK_RETURN,"constexpr function requires a single return");
            if (ok()) returnValue();
        } else {
            bool returns=false;
            while (!defaultDtor && ok() && kind()!=TK_RBRACE && kind()!=TK_EOF)
                returns=statement(0) || returns;
            if (type && !returns) fail("missing return on a control path");
        }
        cleanup(0);
        if (dtor) destroyBase();
        if (msvcExport && f.escaping) fail("MSVC export cannot propagate GPU exceptions");
        if (prior<nfunc && f.escaping) fail("forward declaration cannot propagate GPU exceptions");
        if (f.dynamic && f.escaping) fail("throwing virtual method unsupported");
        if (f.noThrow && f.escaping) fail("exception escapes noexcept function");
        baseReady=false;
        if (!defaultDtor) need(TK_RBRACE,"expected end of function");
        text("}\n");
        completeDestructor(f);
        if (ok() && f.escaping) errorParameter(signatureEnd,owner || f.count);
        // Only constexpr bodies are evaluated by later definitions.
        if (!ce) {
            f.body=0;
            nnodes=savedNodes;
        }
        if (prior<nfunc) {
            // Keep the original overload slot so earlier calls stay valid.
            funcs[prior]=f;
            f=Function{};
        } else finishFunction();
        nlocal=0; nconstant=saved;
    }
    __device__ void aggregate(bool isClass) {
        if (nrecord==Records) { fail("too many aggregate types"); return; }
        unsigned id=ident();
        for (unsigned i=0;i<nrecord;++i)
            if (same(ns,records[i].ns) && same(id,records[i].name) &&
                (!specialization || !records[i].arguments || records[i].arguments==specialization))
                fail("duplicate aggregate");
        owner=Record+nrecord;
        Aggregate& r=records[nrecord++];
        r.classKey=isClass;
        r.ns=ns; r.name=id; r.arguments=specialization;
        r.sealed=match("final");
        parseBases(r,isClass);
        if (!ok()) return;
        need(TK_LBRACE,"expected '{' after aggregate name");
        if (isClass && !word(pos+1,"public")) fail("only public aggregates are supported");
        typeText(owner); text("{\n");
        inspectVirtuals(r);
        baseLayout(r);
        bool methods=false;
        while (ok() && !take(TK_RBRACE)) {
            if (match("public")) { need(TK_COLON,"expected public:"); continue; }
            bool virt=match("virtual");
            bool dtor=take(TK_TILDE);
            if (dtor || (kind()==TK_IDENT && same(pos+1,id))) {
                if (!same(ident(),id)) { fail("wrong special member name"); return; }
                if (!methods && ok()) finishLayout(r);
                methods=true;
                need(TK_LPAREN,"expected special member parameters");
                if (dtor) r.destructor=nfunc+1;
                else r.constructed=true;
                if (virt && !dtor) fail("virtual constructor");
                function(Void,id,false,false,!dtor,dtor,virt);
                continue;
            }
            bool ro=take(TK_CONST);
            bool isVoid=take(TK_VOID);
            unsigned t=isVoid?Void:scalar();
            if (!isVoid && !t) { fail("expected field or method"); return; }
            t=stars(t,ro);
            if (record(t)) { fail("record members require pointer storage"); return; }
            unsigned field=ident();
            if (word(field,"operator")) {
                need(TK_LPAREN,"only call operator supported");
                need(TK_RPAREN,"expected operator()");
                r.callOperator=field;
            }
            if (take(TK_LPAREN)) {
                if (!methods && ok()) finishLayout(r);
                methods=true;
                function(t,field,false,false,false,false,virt);
            } else {
                if (virt || methods || !t || r.count==Fields) { fail("expected scalar fields before methods"); return; }
                for (unsigned i=0;i<r.count;++i)
                    if (same(r.fields[i].name,field)) fail("duplicate field");
                if (take(TK_ASSIGN)) {
                    if (r.bases || r.poly || (!numeric(t) && !scoped(t))) {
                        fail("expected scalar default in plain record"); return;
                    }
                    unsigned x=convert(t,expression());
                    budget=0;
                    uint64_t bits=evaluate(x);
                    r.defaults[r.count]=node(Literal,t,bits);
                    ++r.defaultCount;
                }
                need(TK_SEMI,"expected ';' after field");
                typeText(t); ch('f'); num(r.count); text(";\n");
                r.fields[r.count++]={field,t,false,ro};
            }
        }
        if (!methods && ok()) finishLayout(r);
        if (ok() && (r.bases || r.poly)) inheritedSpecials(r);
        if (ok()) checkAbstract(r);
        if (ok()) {
            vectorName(owner); text("{"); typeText(owner);
            text("*data;unsigned n;unsigned capacity;};\n");
        }
        need(TK_SEMI,"expected ';' after aggregate");
        owner=0;
    }
    __device__ __noinline__ void scopedEnum() {
        bool isScoped = match("class") || take(TK_STRUCT);
        unsigned id = (isScoped || kind()==TK_IDENT) ? ident() : 0;
        unsigned base = take(TK_COLON) ? scalar() : Int;
        if (!integral(base) || base==Bool || base==Char) { fail("unsupported enum base"); return; }
        unsigned t = base, first = nconstant, parent = ns;
        if (isScoped) {
            if (nalias==AliasLimit || EnumBase+nenum==TypeIdentity) { fail("enum type limit"); return; }
            for (unsigned i=0;i<nalias;++i)
                if (same(ns,aliases[i].scope) && same(id,aliases[i].name)) { fail("duplicate enum"); return; }
            t=EnumBase+nenum;
            enums[nenum++]={base,id,ns};
            aliases[nalias++]={id,t,ns};
            ns=subScope(parent,id);
        } else if (id) {
            if (nalias==AliasLimit) { fail("enum type limit"); return; }
            for (unsigned i=0;i<nalias;++i)
                if (same(ns,aliases[i].scope) && same(id,aliases[i].name)) { fail("duplicate enum"); return; }
            aliases[nalias++]={id,base,ns};
        }
        need(TK_LBRACE,"expected enum body");
        const unsigned bits=8*scalarSize(base);
        const bool sign=base==Int || base==Short || base==SChar || base==LongLong;
        const bool is64=(base==LongLong || base==ULongLong);
        const long long low=is64?(sign?INT64_MIN:0):(sign?-(1LL<<(bits-1)):0);
        const unsigned long long uhigh=is64?(sign?(unsigned long long)INT64_MAX:UINT64_MAX):((1ULL<<(bits-sign))-1);
        long long next=0;
        unsigned long long unext=0;
        while (ok() && kind()!=TK_RBRACE) {
            if (nconstant==Locals) { fail("too many enumerators"); break; }
            unsigned key=ident();
            for (unsigned i=first;i<nconstant;++i)
                if (same(constants[i].name,key)) fail("duplicate enumerator");
            if (take(TK_ASSIGN)) {
                unsigned x=expression();
                if (!integral(nodes[x].type)) { fail("expected integral enumerator"); break; }
                budget=0;
                uint64_t ev=evaluate(x);
                if (!sign) { unext=ev; next=(long long)ev; }
                else if (nodes[x].type==LongLong) { next=(int64_t)ev; unext=ev; }
                else { next=(long long)numberValue(nodes[x].type,ev); unext=(unsigned long long)next; }
            }
            if (sign) {
                if (next<low || (unsigned long long)next>uhigh && next>=0) { fail("enumerator out of range"); break; }
                if (!is64 && next>(long long)uhigh) { fail("enumerator out of range"); break; }
                constants[nconstant++]={ns,key,base,is64?(uint64_t)next:(uint64_t)unsigned(next)};
                ++next;
            } else {
                if (unext>uhigh) { fail("enumerator out of range"); break; }
                constants[nconstant++]={ns,key,base,is64?unext:(uint64_t)unsigned(unext)};
                ++unext;
            }
            if (!take(TK_COMMA)) break;
        }
        ns=parent;
        if (isScoped) {
            for (unsigned i=first;i<nconstant;++i) constants[i].type=t;
        }
        need(TK_RBRACE,"expected end of enum");
        need(TK_SEMI,"expected ';' after enum");
    }
    __device__ void definition(bool cLink) {
        bool internal=take(TK_STATIC);
        bool inlined=take(TK_INLINE);
        bool ce=match("constexpr");
        if (msvcExport && (inlined || ce || internal)) fail("expected external MSVC definition");
        bool ro=take(TK_CONST);
        bool isVoid=take(TK_VOID);
        unsigned t=isVoid?Void:scalar();
        if (!t && !isVoid) t=lookupRecord();
        if (!t && !isVoid) { fail("expected return type"); return; }
        t=stars(t,ro);
        bool returnsRef=take(TK_AMP);
        if (returnsRef) {
            if (!record(t) && !numeric(t) && !scoped(t)) { fail("invalid reference return"); return; }
            t=ptr(t,ro);
        }
        unsigned id=ident();
        if (returnsRef && kind()!=TK_LPAREN) { fail("expected reference-returning function"); return; }
        if (take(TK_LBRACK)) {
            if (msvcExport || inlined || nglobal==Locals || !t || managed(t) || pointer(t) || cLink || specialization) {
                fail("unsupported file-scope array"); return;
            }
            for (unsigned i=0;i<nglobal;++i)
                if (same(scopes[i],ns) && same(globals[i].name,id)) fail("duplicate array");
            text("static "); typeText(t); text("gcpp_A"); num(nglobal);
            array(t,id,ce || ro,true);
            need(TK_SEMI,"expected ';' after array"); text(";\n");
        } else if (record(t) || (ce && pointer(t)) || (internal && (cLink || kind()!=TK_LPAREN)))
            fail("unsupported return type");
        else if (take(TK_LPAREN)) {
            if (msvcFreeFunctions && !internal && !inlined && !ce && !specialization &&
                !cLink && (ns || !word(id,"main"))) msvcExport=true;
            function(t,id,ce,cLink,false,false,false,internal || (inlined && !specialization),returnsRef);
        }
        else if (ce && !cLink && !specialization) constant(t,id);
        else fail("expected function definition");
    }
    __device__ __noinline__ unsigned lambda(unsigned depth) {
        need(TK_LBRACK,"expected '['");
        if (!take(TK_RBRACK)) { fail("only non-capturing lambdas [] are supported"); return 0; }
        if (nlambda>=LambdaLimit) { fail("lambda limit exceeded"); return 0; }
        LambdaDef L{};
        L.ns=ns;
        if (take(TK_LPAREN)) {
            if (!take(TK_RPAREN)) {
                do {
                    if (L.count==Args) { fail("too many lambda parameters"); return 0; }
                    bool ro=take(TK_CONST);
                    unsigned t=scalar();
                    if (!t) t=lookupRecord();
                    t=stars(t,ro);
                    if (!numeric(t) && !scoped(t) && !pointer(t)) { fail("unsupported lambda parameter type"); return 0; }
                    unsigned pname=ident();
                    L.params[L.count++]={pname,t,false,ro};
                } while (take(TK_COMMA));
                need(TK_RPAREN,"expected ')' after lambda parameters");
            }
        }
        bool hasExplicitRet=false;
        if (take(TK_ARROW)) {
            hasExplicitRet=true;
            bool ro=take(TK_CONST);
            unsigned rt=take(TK_VOID)?Void:scalar();
            rt=stars(rt,ro);
            if (!rt && !word(pos,"void")) { fail("unsupported lambda return type"); return 0; }
            L.retType=rt;
        }
        if (kind()!=TK_LBRACE) { fail("expected '{' for lambda body"); return 0; }
        unsigned open=pos;
        unsigned close=(ts.d_match && open<ts.total_tokens) ? ts.d_match[open] : 0;
        if (close<=open || close>=ts.total_tokens) { fail("unterminated lambda body"); return 0; }
        L.bodyStart=open;
        L.bodyEnd=close;
        if (!hasExplicitRet) {
            // Infer return type from first return statement in lambda body.
            unsigned retTok=0;
            for (unsigned j=open+1;j<close;++j) {
                if (ts.d_kind[j]==TK_RETURN) { retTok=j; break; }
            }
            if (!retTok || retTok+1>=close || ts.d_kind[retTok+1]==TK_SEMI) {
                L.retType=Void;
            } else {
                unsigned savedPos=pos, savedLocal=nlocal, savedNodes=nnodes, savedBase=scopeBase;
                pos=retTok+1;
                nlocal=0; scopeBase=0;
                for (unsigned i=0;i<L.count;++i) locals[nlocal++]=L.params[i];
                unsigned rx=expression(0,depth+1);
                L.retType=ok()?nodes[rx].type:Void;
                pos=savedPos; nlocal=savedLocal; nnodes=savedNodes; scopeBase=savedBase;
            }
        }
        pos=close+1;
        Signature sig{};
        sig.result=L.retType;
        sig.count=L.count;
        for (unsigned i=0;i<L.count;++i) sig.args[i]=L.params[i].type;
        unsigned cbType=intern(sig);
        unsigned lid=nlambda++;
        lambdas[lid]=L;
        return node(LambdaRef,cbType,lid);
    }
    __device__ __noinline__ void emitLambdas() {
        for (unsigned i=0;i<nlambda && ok();++i) {
            const LambdaDef& L=lambdas[i];
            if (nfunc>=Functions) { fail("function table exhausted by lambda"); return; }
            Function& f=funcs[nfunc];
            f=Function{};
            f.type=L.retType;
            f.count=L.count;
            f.noThrow=true;
            f.internal=true;
            for (unsigned j=0;j<L.count;++j) f.params[j]=L.params[j];
            text("static "); typeText(L.retType); text("gcpp_L"); num(i); ch('(');
            if (!L.count) text("void");
            for (unsigned j=0;j<L.count;++j) {
                if (j) ch(',');
                typeText(L.params[j].type); ch('v'); num(j);
            }
            text("){\n");
            unsigned savedNs=ns, savedOwner=owner, savedLocal=nlocal, savedNodes=nnodes, savedBase=scopeBase;
            ns=L.ns; owner=0; nlocal=0; nnodes=0; scopeBase=0;
            for (unsigned j=0;j<L.count;++j) locals[nlocal++]=L.params[j];
            pos=L.bodyStart+1;
            while (ok() && pos<L.bodyEnd) statement(0);
            text("}\n");
            ns=savedNs; owner=savedOwner; nlocal=savedLocal; nnodes=savedNodes; scopeBase=savedBase;
        }
    }
    __device__ void run() {
        while (ok() && kind()!=TK_EOF) {
            if (take(TK_SEMI)) continue;
            if (take(TK_ENUM)) scopedEnum();
            else if (match("using")) alias(true);
            else if (take(TK_TYPEDEF)) alias(false);
            else if (match("namespace")) {
                if (namespaceDepth==MaxDepth) { fail("namespace nesting limit"); break; }
                scopeStack[namespaceDepth++]=ns;
                ns=subScope(ns,ident());
                while (separator()) ns=subScope(ns,ident());
                need(TK_LBRACE,"expected namespace body");
            } else if (namespaceDepth && take(TK_RBRACE)) ns=scopeStack[--namespaceDepth];
            else if (take(TK_STRUCT)) aggregate(false);
            else if (match("class")) aggregate(true);
            else if (match("template")) templateDefinition();
            else {
                bool cLink=take(TK_EXTERN);
#ifdef _WIN32
                if (cLink && match("\"C++\"")) { msvcExport=true; cLink=false; }
#endif
                if (cLink && !match("\"C\"")) fail("expected extern C linkage");
                definition(cLink);
                msvcExport=false;
            }
        }
        if (ns) fail("unterminated namespace");
        if (!nfunc) fail("expected function definitions");
        if (ok()) emitCasts();
        if (ok()) emitDispatch();
        if (ok()) emitLambdas();
        if (ok() && exceptions) exceptionCleanup();
        // Keep the TU separator at the end of the body after prefix rotation.
        ch('\0');
        result.body=result.size;
        if (ok()) runtime();
    }
};

// Every warp filters 32 possible template-id starts. Keep candidates in
// lexical order so lookup stays deterministic across different GPU models.
struct Range { unsigned start, count; };
struct FunctionRanges { Range ranges[Functions]; };
struct Worker { unsigned tu, part, slot; };
struct OutputSpan { unsigned slot, offset, size, tu, length; };
static __global__ void index_template_ids(TokenStreamSoA ts,unsigned* masks,TemplateBatch* batch,unsigned* candidates) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    bool valid=i<ts.total_tokens;
    bool candidate=i+1<ts.total_tokens && ts.d_kind[i]==TK_IDENT && ts.d_kind[i+1]==TK_LT;
    if (candidate && ts.d_len[i]==8 && i+5<ts.total_tokens &&
        ts.d_kind[i+3]==TK_IDENT && dev_streq_cstr(ts.d_src+ts.d_off[i],8,"template")) {
        auto keyword=[&](unsigned j,const char* name) {
            return ts.d_kind[j]==TK_IDENT && dev_streq_cstr(ts.d_src+ts.d_off[j],ts.d_len[j],name);
        };
        bool pair=i+8<ts.total_tokens && ts.d_kind[i+4]==TK_COMMA &&
            (keyword(i+5,"class") || keyword(i+5,"typename")) &&
            ts.d_kind[i+6]==TK_IDENT && ts.d_kind[i+7]==TK_GT;
        unsigned start=i+(pair?8:5);
        if ((pair || ts.d_kind[i+4]==TK_GT) && (keyword(i+2,"class") || keyword(i+2,"typename")) &&
            ts.d_kind[start]!=TK_STRUCT && !keyword(start,"class") && !keyword(start,"constexpr")) {
            unsigned rows=pair?ScalarTypes:1;
            unsigned base=atomicAdd(candidates,rows);
            if (base+rows<=TemplateLimit)
                for (unsigned j=0;j<rows;++j) batch->rows[base+j]={i,pair?Int+j:0u};
        }
    }
    unsigned mask=__ballot_sync(0xffffffffu,candidate);
    bool boundary=valid && ts.d_kind[i]==TK_RBRACE && ts.d_depth[i]==1;
    unsigned ends=__ballot_sync(0xffffffffu,boundary);
    bool ordered=valid && ts.d_depth[i]==0 && (ts.d_kind[i]==TK_SEMI || ts.d_kind[i]==TK_LT);
    unsigned serial=__ballot_sync(0xffffffffu,ordered);
    if (!(i&31) && valid) {
        unsigned words=(ts.total_tokens+31)>>5;
        masks[i>>5]=mask;
        masks[words+(i>>5)]=ends;
        masks[2*words+(i>>5)]=serial;
    }
}

// Adjacent TUs can share a mask word. Mask both edges before checking
// ordered declarations, otherwise a template can serialise its neighbour.
static __global__ void split_functions(TokenStreamSoA ts,const TuDesc* tus,const unsigned* masks,
                                       FunctionRanges* split,unsigned* counts) {
    unsigned u=blockIdx.x;
    const auto& tu=tus[u];
    counts[u]=1;
    if (tu.tok_count<64) return;
    unsigned words=(ts.total_tokens+31)>>5, start=tu.tok_start, count=0;
    unsigned limit=start+tu.tok_count;
    for (unsigned w=start>>5;w*32<limit;++w) {
        unsigned valid=~0u;
        if (w*32<tu.tok_start) valid<<=(tu.tok_start&31);
        if (limit-w*32<32) valid&=(1u<<(limit-w*32))-1;
        if (masks[2*words+w]&valid) return;
        unsigned bits=masks[words+w]&valid;
        while (bits) {
            unsigned end=32*w+__ffs(bits);
            if (count==Functions || ts.d_match[end-1]<start || ts.d_match[end-1]>=end-1) return;
            split[u].ranges[count++]={start,end-start};
            start=end;
            bits&=bits-1;
        }
    }
    if (count>=2 && start+1==limit && ts.d_kind[start]==TK_EOF) counts[u]=count;
}

static __global__ void lower(TokenStreamSoA ts,const TuDesc* tus,Parser* parsers,Result* results,
                             const unsigned* masks,const Worker* jobs,const FunctionRanges* split,
                             const TemplateBatch* batch,Parser* prepared,unsigned preparedCount,
                             unsigned jobCount,bool msvcFreeFunctions) {
    // Pack 4 independent warp-level workers per block (128 threads/block) so SM warp
    // slots are saturated without intra-warp divergence or block-per-SM bottlenecks.
    if (blockDim.x>=32 && (threadIdx.x&31)) return;
    unsigned wid = blockDim.x>=32 ? (blockIdx.x*(blockDim.x/32)+(threadIdx.x/32)) : blockIdx.x;
    if (wid>=jobCount) return;
    if (!jobs) {
        // Each specialization gets an independent warp. Reject dependencies
        // before parsing so a worker cannot resolve a call against a partial TU.
        unsigned slot=wid;
        TemplateRow row=batch->rows[slot/ScalarTypes];
        unsigned start=row.token, signature=start+(row.second?8:5);
        Parser& p=prepared[slot];
        p.ts=ts;
        p.templateIds=masks;
        unsigned brace=signature;
        while (brace<ts.total_tokens && ts.d_kind[brace]!=TK_LBRACE) {
            if (ts.d_kind[brace]==TK_EOF || ts.d_kind[brace]==TK_SEMI || brace-start>128) return;
            ++brace;
        }
        if (brace>=ts.total_tokens || ts.d_kind[brace-1]!=TK_RPAREN) return;
        unsigned end=ts.d_match[brace];
        if (end<=brace || end>=ts.total_tokens || ts.d_kind[end]!=TK_RBRACE) return;
        for (unsigned j=brace+1;j<end;++j) {
            if (ts.d_kind[j]==TK_EOF || ts.d_kind[j]==TK_COLON) return;
            if (ts.d_kind[j+1]!=TK_LPAREN) continue;
            if (ts.d_kind[j]==TK_IDENT) return;
            // A scalar static_cast<T>(x) needs no lookup in the enclosing TU.
            if (ts.d_kind[j]==TK_GT && !(j>=brace+4 && ts.d_kind[j-2]==TK_LT &&
                                         p.word(j-2,"static_cast"))) return;
        }
        p.ts.total_tokens=end+1;
        p.paramName=start+4;
        p.paramSecond=row.second?start+7:0;
        p.pos=signature;
        p.specialization=(Int+slot%ScalarTypes)|(row.second<<8);
        p.definition(false);
        if (p.pos!=end+1) p.bodyStart=0;
        return;
    }
    const Worker job=jobs[wid];
    const auto& tu=tus[job.tu];
    Range r{tu.tok_start,tu.tok_count};
    if (job.part!=Functions) r=split[job.tu].ranges[job.part];
    ts.total_tokens=r.start+r.count;
    Parser& parser=parsers[job.slot];
    parser.batch=batch;
    parser.msvcFreeFunctions=msvcFreeFunctions;
    parser.prepared=prepared;
    parser.preparedCount=preparedCount;
    parser.ts=ts;
    parser.templateIds=masks;
    parser.pos=r.start;
    parser.run();
    results[job.slot]=parser.result;
}

// A speculative result is usable only for independent free functions.
// Calls needing another declaration, shared helpers and overload sets are
// resolved by the ordered GPU parser before anything reaches the C backend.
static __global__ void validate_split(const Parser* parsers,const Worker* jobs,unsigned* invalid) {
    unsigned i=blockIdx.x;
    Worker job=jobs[i];
    if (job.part==Functions) return;
    const Parser& p=parsers[i];
    if (p.result.error[0] || p.nfunc!=1 || p.nrecord || p.nglobal || p.nconstant ||
        p.nalias || p.ncb || p.nlambda || p.scopeCount || p.funcs[0].ns || p.funcs[0].specialization ||
        p.result.size!=p.result.body || !p.result.size || p.pos!=p.ts.total_tokens) {
        if (!threadIdx.x) atomicExch(invalid+job.tu,1u);
        return;
    }
    for (unsigned j=i-job.part+threadIdx.x;j<i;j+=blockDim.x)
        if (!parsers[j].result.error[0] && p.same(p.funcs[0].name,parsers[j].funcs[0].name))
            atomicExch(invalid+job.tu,1u);
}

// Rotate helper definitions ahead of their uses while packing every TU in
// parallel. The lexer expects the body terminator to remain the last byte.
static __global__ void pack_cpp(const Parser* parsers,TuDesc* tus,char* out,const OutputSpan* spans) {
    const OutputSpan span=spans[blockIdx.y];
    const Parser& p=parsers[span.slot];
    unsigned prefix=p.result.size-p.result.body;
    if (!blockIdx.x && !threadIdx.x && span.length) {
        tus[span.tu].pp_off=span.offset;
        tus[span.tu].pp_len=span.length;
        tus[span.tu].tok_start=tus[span.tu].tok_count=0;
    }
    for (unsigned j=blockIdx.x*blockDim.x+threadIdx.x;j<span.size;j+=gridDim.x*blockDim.x)
        out[span.offset+j]=p.out[j<prefix?p.result.body+j:j-prefix];
}
} // namespace gpucc_cpp
