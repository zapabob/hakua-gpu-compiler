// Win64 free-function exports. Use the existing C asm-name path so the
// COFF symbol and every relocation continue to share one symbol record.
    __device__ void msvcType(unsigned t,bool ref=false,bool ro=false) {
        if (ref) text(ro?"AEB":"AEA");
        if (pointer(t)) {
            const Pointer& p=info(t);
            if (ref || p.width || pointer(p.base)) { fail("unsupported MSVC pointer declarator"); return; }
            text(p.readonly?"PEB":"PEA");
            t=p.base;
        }
        if (t==Bool) text("_N");
        else if (t==Void) ch('X');
        else if (t==Char) ch('D');
        else if (t==Int) ch('H');
        else if (t==UInt) ch('I');
        else if (t==Float) ch('M');
        else if (t==Double) ch('N');
        else fail("MSVC export requires a primitive signature");
    }
    __device__ void exportPrototype(const Function& f,unsigned start,bool definition) {
        unsigned end=result.size;
        text(") __asm__(\"?"); name(f.name); ch('@');
        if (f.ns) namespaceName(f.ns,true);
        text("@YA"); msvcType(f.type);
        if (!f.count) ch('X');
        unsigned slots[Args], count=0;
        for (unsigned j=0;j<f.count && ok();++j) {
            const Var& v=f.params[j];
            if (v.ref || pointer(v.type) || v.type==Bool) {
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
