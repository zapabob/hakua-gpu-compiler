// Win64 free-function exports. Use the existing C asm-name path so the
// COFF symbol and every relocation continue to share one symbol record.
    // Name back-references share one dictionary across the whole signature.
    // Parameter type back-references below have their own numbering.
    unsigned msvcNames[10], msvcCount;
    __device__ void msvcPart(unsigned id) {
        for (unsigned i=0;i<msvcCount;++i)
            if (same(id,msvcNames[i])) { num(i); return; }
        if (msvcCount<10) msvcNames[msvcCount++]=id;
        name(id); ch('@');
    }
    __device__ void msvcScope(unsigned scope) {
        while (scope&Nested) {
            unsigned i=scope&~Nested;
            msvcPart(scopePart[i]);
            scope=scopeParent[i];
        }
        if (scope) msvcPart(scope);
        ch('@');
    }
    __device__ void msvcType(unsigned t,bool ref=false,bool ro=false,bool recordResult=false) {
        if (ref) text(ro?"AEB":"AEA");
        while (pointer(t)) {
            const Pointer& p=info(t);
            if (ref) { fail("unsupported MSVC pointer declarator"); return; }
            if (p.width) {
                if (!numeric(p.base)) { fail("unsupported MSVC row element"); return; }
                text("PEAY0");
                // MSVC uses width-1 for small bounds, otherwise A..P hex.
                if (p.width<=10) ch('0'+p.width-1);
                else {
                    unsigned shift=28;
                    while (shift && !(p.width>>shift)) shift-=4;
                    for (;;) {
                        ch('A'+((p.width>>shift)&15));
                        if (!shift) break;
                        shift-=4;
                    }
                    ch('@');
                }
                if (p.readonly) text("$$CB");
                t=p.base;
                break;
            }
            text(p.readonly?"PEB":"PEA");
            t=p.base;
        }
        if (scoped(t)) {
            const auto& e=enums[t-EnumBase];
            text("W4"); msvcPart(e.name); msvcScope(e.scope);
        }
        else if (record(t)) {
            if (!recordResult) { fail("MSVC export requires a primitive signature"); return; }
            const auto& r=records[t-Record];
            if (!r.name || r.arguments) { fail("unsupported MSVC record specialization"); return; }
            ch(r.classKey?'V':'U'); msvcPart(r.name); msvcScope(r.ns);
        }
        else if (t==Bool) text("_N");
        else if (t==Void) ch('X');
        else if (t==Char) ch('D');
        else if (t==SChar) ch('C');
        else if (t==UChar) ch('E');
        else if (t==Short) ch('F');
        else if (t==UShort) ch('G');
        else if (t==Int) ch('H');
        else if (t==UInt) ch('I');
        else if (t==LongLong) text("_J");
        else if (t==ULongLong) text("_K");
        else if (t==Float) ch('M');
        else if (t==Double) ch('N');
        else fail("MSVC export requires a primitive signature");
    }
    __device__ void exportPrototype(const Function& f,unsigned start,bool definition) {
        unsigned end=result.size;
        text(") __asm__(\"?");
        msvcCount=0; msvcPart(f.name); msvcScope(f.ns);
        text("YA");
        if (scoped(f.type)) text("?A");
        if (f.returnsRef) msvcType(info(f.type).base,true,info(f.type).readonly,true);
        else msvcType(f.type);
        if (!f.count) ch('X');
        unsigned slots[Args], count=0;
        for (unsigned j=0;j<f.count && ok();++j) {
            const Var& v=f.params[j];
            if (v.ref || pointer(v.type) || v.type==Bool || v.type==LongLong || v.type==ULongLong || scoped(v.type)) {
                unsigned k=0;
                for (;k<count;++k) {
                    const Var& p=f.params[slots[k]];
                    if (p.type==v.type && p.ref==v.ref && (!v.ref || p.readonly==v.readonly)) break;
                }
                if (k<count) { num(k); continue; }
                slots[count++]=j;
            }
            msvcType(v.type,v.ref,v.readonly);
        }
        if (f.count) ch('@');
        text("Z\");\n");
        if (definition) for (unsigned i=start;i<end && ok();++i) ch(out[i]);
    }
