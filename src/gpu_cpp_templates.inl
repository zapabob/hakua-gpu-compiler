// Discover concrete type-ids in the token stream before emitting any callers.
// Keep specializations in source order so their layouts precede every use.
    __device__ unsigned nextTemplateId(unsigned start) const {
        if (start>=ts.total_tokens) return ts.total_tokens;
        unsigned wordIndex=start>>5;
        unsigned bits=templateIds[wordIndex] & (~0u<<(start&31));
        while (!bits && ++wordIndex<((ts.total_tokens+31)>>5)) bits=templateIds[wordIndex];
        if (!bits) return ts.total_tokens;
        unsigned i=(wordIndex<<5)+unsigned(__ffs(bits)-1);
        return i<ts.total_tokens?i:ts.total_tokens;
    }

    __device__ unsigned argumentType() {
        unsigned t=scalar();
        if (t) return t;
        if (kind()==TK_IDENT) for (unsigned i=0;i<nrecord;++i) {
            const Aggregate& r=records[i];
            if (!r.arguments && same(r.name,pos+1) && (!r.ns || same(r.ns,ns))) {
                ++pos; return Record+i;
            }
        }
        return 0;
    }
    __device__ void classInstances(bool cls,unsigned start,unsigned key=0,bool boolean=false) {
        unsigned id=ident(), body=pos;
        while (ok() && kind()!=TK_LBRACE && kind()!=TK_EOF && kind()!=TK_SEMI) ++pos;
        need(TK_LBRACE,"expected class template body");
        unsigned depth=1;
        while (ok() && depth && kind()!=TK_EOF) {
            if (take(TK_LBRACE)) ++depth;
            else if (take(TK_RBRACE)) --depth;
            else ++pos;
        }
        if (depth || pos==body) { fail("unterminated class template"); return; }
        need(TK_SEMI,"expected ';' after class template");
        unsigned end=pos, initial=nrecord;
        for (unsigned i=nextTemplateId(end);i+3<ts.total_tokens && ok();i=nextTemplateId(i+1)) {
            if (!same(i+1,id)) continue;
            pos=i+2;
            specialization=0;
            unsigned a=argumentType(), b=0;
            if (!a) continue;
            if (key) {
                need(TK_COMMA,"expected integral template argument");
                specialization=mixedArgument(a,literalArgument());
                if (boolean!=bool(specialization&BoolArg)) { fail("template argument kind mismatch"); return; }
            } else {
                if (take(TK_COMMA)) { b=argumentType(); if (!b) continue; }
                if (bool(paramSecond)!=bool(b)) { fail("class template arity mismatch"); return; }
                specialization=a|(b<<8);
            }
            if (kind()!=TK_GT) continue;
            bool seen=false;
            for (unsigned j=initial;j<nrecord;++j) if (records[j].arguments==specialization) seen=true;
            if (!seen) {
                if (key && !bindValue(key,specialization)) return;
                pos=start;
                aggregate(cls);
                if (key) --nconstant;
            }
        }
        pos=end;
    }
    // Reserve the upper bits outside the two packed type IDs.
    enum : unsigned { MixedArg=1u<<31, IntArg=1u<<30, BoolArg=1u<<29, ValueMask=BoolArg-1 };
    // For a mixed pair the low byte stays available to scalar() for T.
    __device__ unsigned mixedArgument(unsigned t,unsigned arg) {
        unsigned value=arg&ValueMask;
        if (!t || t>255 || value>(ValueMask>>8)) {
            fail("mixed template argument out of range");
            return 0;
        }
        return MixedArg|(arg&(IntArg|BoolArg))|(value<<8)|t;
    }
    __device__ bool bindValue(unsigned key,unsigned arg) {
        if (nconstant==Locals) { fail("too many constants"); return false; }
        unsigned value=arg&ValueMask;
        if (arg&MixedArg) value>>=8;
        constants[nconstant++]={ns,key,(arg&BoolArg)?Bool:Int,value};
        return true;
    }
    __device__ unsigned literalArgument() {
        if (match("true")) return BoolArg|1;
        if (match("false")) return BoolArg;
        if (kind()!=TK_INT || ts.d_val[pos]>ValueMask) { fail("expected small integral template argument"); return 0; }
        return IntArg|unsigned(ts.d_val[pos++]);
    }
    __device__ bool valueId(unsigned i) const {
        return i+3<ts.total_tokens && ts.d_kind[i]==TK_LT &&
            (ts.d_kind[i+1]==TK_INT || word(i+2,"true") || word(i+2,"false")) &&
            ts.d_kind[i+2]==TK_GT && ts.d_kind[i+3]==TK_LPAREN;
    }
    __device__ void valueFunction(bool boolean) {
        unsigned key=ident();
        if (paramName && same(paramName,key)) { fail("duplicate template parameter"); return; }
        need(TK_GT,"expected one integral template parameter");
        bool structure=take(TK_STRUCT), cls=!structure && match("class");
        if (structure || cls) {
            if (!paramName) { fail("class template requires a type parameter"); return; }
            classInstances(cls,pos,key,boolean);
            specialization=0;
            return;
        }
        unsigned start=pos;
        while (ok() && kind()!=TK_LPAREN && kind()!=TK_EOF && kind()!=TK_SEMI) ++pos;
        unsigned id=pos;
        if (id<=start || !take(TK_LPAREN)) { fail("expected function template"); return; }
        while (ok() && kind()!=TK_LBRACE && kind()!=TK_EOF && kind()!=TK_SEMI) ++pos;
        need(TK_LBRACE,"expected function template body");
        unsigned depth=1;
        while (ok() && depth && kind()!=TK_EOF) {
            if (take(TK_LBRACE)) ++depth;
            else if (take(TK_RBRACE)) --depth;
            else ++pos;
        }
        if (depth) { fail("unterminated function template"); return; }
        unsigned end=pos, first=nfunc;
        for (unsigned i=nextTemplateId(end);i+4<ts.total_tokens && ok();i=nextTemplateId(i+1)) {
            if (!same(id,i+1)) continue;
            pos=i+1;
            unsigned arg;
            if (paramName) {
                ++pos;
                unsigned t=argumentType();
                if (!t || !take(TK_COMMA)) continue;
                arg=mixedArgument(t,literalArgument());
                if (!take(TK_GT) || kind()!=TK_LPAREN) continue;
            } else {
                if (!valueId(pos)) continue;
                ++pos;
                arg=literalArgument();
            }
            if (boolean!=bool(arg&BoolArg)) { fail("template argument kind mismatch"); return; }
            bool seen=false;
            for (unsigned j=first;j<nfunc;++j) if (funcs[j].specialization==arg) seen=true;
            if (seen) continue;
            if (!bindValue(key,arg)) return;
            pos=start;
            specialization=arg;
            definition(false);
            --nconstant;
            specialization=0;
        }
        pos=end;
    }
    __device__ void templateDefinition() {
        need(TK_LT,"expected template parameter");
        if (take(TK_INT_KW)) { valueFunction(false); return; }
        if (match("bool")) { valueFunction(true); return; }
        if (!match("typename") && !match("class")) { fail("expected type parameter"); return; }
        paramName=ident();
        if (take(TK_COMMA)) {
            bool integer=take(TK_INT_KW);
            if (integer || match("bool")) {
                valueFunction(!integer);
                paramName=0;
                return;
            }
            if (!match("typename") && !match("class")) { fail("expected second type parameter"); return; }
            paramSecond=ident();
            if (same(paramName,paramSecond)) fail("duplicate template parameter");
        }
        need(TK_GT,"expected end of template parameters");
        bool structure=take(TK_STRUCT), cls=!structure && match("class");
        unsigned start=pos;
        // Find this declaration once, then address its specialisations directly.
        preparedBase=preparedCount;
        for (unsigned i=0;i<preparedCount;i+=ScalarTypes) {
            if (batch->rows[i/ScalarTypes].token+4==paramName) {
                preparedBase=i;
                break;
            }
        }
        if (structure || cls) classInstances(cls,start);
        else for (unsigned a=Int;a<=Double && ok();++a) {
            for (unsigned b=paramSecond?Int:0;b<=(paramSecond?Double:0) && ok();++b) {
                unsigned before=result.size, count=nfunc;
                integerOnly=false;
                pos=start; specialization=a|(b<<8);
                definition(false);
                if (integerOnly && ok()) {
                    result.size=before;
                    discardFunctions(count);
                    funcs[count]=Function{};
                }
                integerOnly=false;
            }
        }
        paramName=paramSecond=specialization=0;
    }
