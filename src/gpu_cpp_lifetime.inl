// Inline public special members and exception handling for the bounded C++ pass.
    __device__ bool managed(unsigned t) {
        return record(t) && (records[t-Record].constructed || records[t-Record].destructor);
    }
    __device__ void initializers(bool list) {
        unsigned values[Fields]={};
        const Aggregate& r=records[owner-Record];
        unsigned calls[Bases]={}, mask=0;
        if (list) do {
            unsigned id=ident(), i=0;
            unsigned j=0;
            while (j<r.bases && !same(id,records[r.parent[j]-Record].name)) ++j;
            if (j<r.bases) {
                if (mask&(1u<<j)) { fail("duplicate base initializer"); return; }
                mask|=1u<<j;
                unsigned close=ctorClose();
                if (close==TK_SEMI) { fail("expected base initializer"); return; }
                calls[j]=baseCtor(j,close);
                continue;
            }
            while (i<r.count && !same(id,r.fields[i].name)) ++i;
            if (i==r.count || values[i]) { fail("unknown or duplicate initializer"); return; }
            bool brace=take(TK_LBRACE);
            if (!brace) need(TK_LPAREN,"expected member initializer");
            unsigned end=brace?TK_RBRACE:TK_RPAREN;
            unsigned t=r.fields[i].type;
            if (take(end)) values[i]=node(Literal,t,0);
            else {
                values[i]=convert(t,expression());
                need(end,"expected end of initializer");
            }
        } while (take(TK_COMMA));
        if (ok() && r.bases) startBases(calls,mask);
        activate();
        // C++ initializes members in declaration order.
        for (unsigned i=0;i<r.count;++i) {
            unsigned x=values[i]?values[i]:r.defaults[i];
            if (x) { text("self->f"); num(i); ch('='); emit(x); text(";\n"); }
        }
    }
    __device__ void construct(unsigned t) {
        if (records[t-Record].abstractType) { fail("abstract class construction"); return; }
        const Aggregate& r=records[t-Record];
        if (!r.constructed) {
            take(TK_ASSIGN);
            if (kind()==TK_LBRACE) { ch('='); aggregateInit(t,false); }
            return;
        }
        unsigned supplied=take(TK_ASSIGN)?expression():0;
        unsigned close=supplied?TK_SEMI:ctorClose();
        if (nlocal==Locals) { fail("too many locals"); return; }
        locals[nlocal]=Var{};
        unsigned obj=node(Local,t,nlocal);
        unsigned x=call(r.ns,r.name,obj,0,0,close,supplied);
        text(";\n"); if (!prepare(x,result.size)) emit(x);
    }

    // A handler owns a payload and a lexical clean-up boundary. A double
    // represents every supported 32-bit integer and floating scalar exactly.
    struct Handler { unsigned id, base; };
    Handler handler;
    unsigned caught, serial, checkedCall;
    bool exceptions;
    __device__ void payload(unsigned id) { text("gcpp_ex"); num(id); }
    __device__ void propagate(unsigned src) {
        if (handler.id) {
            if (handler.id!=src) {
                payload(handler.id); text(".tag="); payload(src); text(".tag;");
                payload(handler.id); text(".value="); payload(src); text(".value;");
                payload(handler.id); text(".object="); payload(src); text(".object;");
                payload(src); text(".object=0;");
            }
            cleanup(handler.base);
            text("goto gcpp_catch"); num(handler.id); text(";\n");
        } else {
            Function& f=funcs[nfunc];
            if (!f.cLink && !f.dtor) {
                f.escaping=true;
                text("gcpp_err->tag="); payload(src); text(".tag;");
                text("gcpp_err->value="); payload(src); text(".value;");
                text("gcpp_err->object="); payload(src); text(".object;");
                payload(src); text(".object=0;");
            }
            cleanup(0);
            if (f.ctor && baseReady) destroyBase(baseReady);
            if (f.cLink || f.dtor) text("abort();\n");
            text(f.type?"return 0;\n":"return;\n");
        }
    }
    __device__ unsigned newPayload() {
        exceptions=heap=true;
        unsigned id=++serial;
        text("struct gcpp_exception "); payload(id); text("={0};\n");
        return id;
    }
    enum { StdException=40, RuntimeError, LogicError, InvalidArgument, OutOfRange,
           LengthError, DomainError, OverflowError, UnderflowError, RangeError };
    __device__ unsigned exceptionType() {
        unsigned saved=pos;
        if (!stdPrefix()) return lookupRecord();
        unsigned t=match("exception")?StdException:match("runtime_error")?RuntimeError:
            match("logic_error")?LogicError:match("invalid_argument")?InvalidArgument:
            match("out_of_range")?OutOfRange:match("length_error")?LengthError:
            match("domain_error")?DomainError:match("overflow_error")?OverflowError:
            match("underflow_error")?UnderflowError:match("range_error")?RangeError:0;
        if (!t) pos=saved;
        return t;
    }
    __device__ void exceptionCleanup() {
        text("static void gcpp_drop(struct gcpp_exception* e){if(e->object){\n");
        for (unsigned i=0;i<nrecord;++i) if (records[i].destructor) {
            text("if(e->tag=="); num(Record+i); text(")");
            symbol(funcs[records[i].destructor-1]); text("(("); typeText(Record+i); text("*)e->object);\n");
        }
        text("free(e->object);e->object=0;}}\n");
    }
    __device__ void throwRecord(unsigned t,unsigned id,unsigned source) {
        if (nlocal==Locals) { fail("too many locals"); return; }
        unsigned obj=++serial;
        typeText(t); ch('*'); tempName(obj); text("=("); typeText(t);
        text("*)gcpp_alloc(1,"); num(byteSize(t)); text(",1,0);\n");
        const Aggregate& r=records[t-Record];
        if (source && (r.copyCtor || r.moveCtor)) {
            if (nodes[source].op==Local && !locals[nodes[source].value].ref) nodes[source].moved=true;
            unsigned x=call(r.ns,r.name,node(CurrentElement,t,obj),0,0,TK_SEMI,source);
            text("unsigned "); live(obj); text("=0;\n");
            locals[nlocal++]={0,Void,false,false,0,false,false,PendingObject,obj};
            if (!prepare(x,result.size)) { emit(x); text(";\n"); }
            --nlocal;
        } else if (source) {
            if (r.bases || r.poly) { fail("expected explicit derived copy or move constructor"); return; }
            if (!nodes[source].lvalue) { fail("expected named exception object"); return; }
            // A subscript such as items[i++] must be evaluated just once.
            typeText(t); text("*gcpp_source"); num(obj); text("=&("); emit(source); text(");\n");
            for (unsigned j=0;j<records[t-Record].count;++j) {
                tempName(obj); text("->f"); num(j); text("=gcpp_source"); num(obj);
                text("->f"); num(j); text(";\n");
            }
        } else if (records[t-Record].constructed) {
            unsigned close=ctorClose();
            if (close==TK_SEMI) { fail("expected exception constructor"); return; }
            unsigned x=elementCtor(t,obj,close);
            text("unsigned "); live(obj); text("=0;\n");
            locals[nlocal++]={0,Void,false,false,0,false,false,PendingObject,obj};
            if (!prepare(x,result.size)) { emit(x); text(";\n"); }
            --nlocal;
        } else {
            need(TK_LBRACE,"expected exception initializer");
            unsigned i=0;
            while (ok() && kind()!=TK_RBRACE) {
                if (i>=records[t-Record].count) { fail("too many exception fields"); return; }
                tempName(obj); text("->f"); num(i); ch('=');
                initializer(records[t-Record].fields[i++].type,false); text(";\n");
                if (!take(TK_COMMA)) break;
            }
            need(TK_RBRACE,"expected end of exception initializer");
        }
        payload(id); text(".object="); tempName(obj); text(";\n");
    }
    __device__ void raiseException() {
        if (take(TK_SEMI)) {
            if (!caught) { fail("rethrow outside catch"); return; }
            propagate(caught); return;
        }
        unsigned id=handler.id?handler.id:newPayload();
        unsigned t=exceptionType();
        if (t>=StdException) {
            unsigned close=ctorClose();
            if (close==TK_SEMI) { fail("expected exception constructor"); return; }
            payload(id); text(".object=gcpp_message(");
            if (t==StdException) text("\"std::exception\"");
            else emit(convert(ptr(Char,true),expression()));
            need(close,"expected end of exception message"); text(");\n");
        } else if (record(t)) throwRecord(t,id,0);
        else {
            unsigned x=expression();
            t=nodes[x].type;
            if (record(t)) throwRecord(t,id,x);
            else if (numeric(t)) {
                payload(id); text(".value=(double)("); emit(x); text(");");
            } else { fail("expected numeric or class exception"); return; }
        }
        need(TK_SEMI,"expected ';' after throw");
        payload(id); text(".tag="); num(t); text(";\n");
        propagate(id);
    }
    __device__ void matchException(unsigned id,unsigned t) {
        text("if("); payload(id); text(".tag");
        if (t==StdException) { text(">="); num(t); }
        else {
            text("=="); num(t);
            if (record(t)) for (unsigned i=0;i<nrecord;++i) if (derives(Record+i,t)) {
                text("||"); payload(id); text(".tag=="); num(Record+i);
            }
            if (t==LogicError || t==RuntimeError) {
                text("||("); payload(id); text(".tag>="); num(t==LogicError?InvalidArgument:OverflowError);
                text("&&"); payload(id); text(".tag<="); num(t==LogicError?DomainError:RangeError); ch(')');
            }
        }
        text("){\n");
    }
    __device__ void catchParameter(unsigned id,unsigned t,bool ref,bool ro) {
        unsigned nameId=ident();
        if (t>=StdException) {
            text("const char* "); localName(nlocal); text("=(const char*)"); payload(id); text(".object;\n");
            bind({nameId,ptr(Char,true),false,true,0,false,false,Message});
        } else if (record(t)) {
            typeText(t); text("*gcpp_caught"); num(id); ch('=');
            for (unsigned p=Record;p<Record+nrecord;++p) if (derives(p,t)) {
                payload(id); text(".tag=="); num(p); ch('?'); upName(p,t);
                text("(("); typeText(p); text("*)"); payload(id); text(".object):");
            }
            ch('('); typeText(t); text("*)"); payload(id); text(".object;\n");
            typeText(t); if (ref) ch('*'); localName(nlocal);
            if (ref) { text("=gcpp_caught"); num(id); text(";\n"); }
            else {
                text(";\n");
                const Aggregate& r=records[t-Record];
                if (r.copyCtor) {
                    const Function& copy=funcs[r.copyCtor-1];
                    if (copy.escaping) { fail("throwing exception parameter copy unsupported"); return; }
                    symbol(copy); text("(&"); localName(nlocal);
                    text(r.virtuals?",1,gcpp_caught":",gcpp_caught"); num(id); text(");\n");
                } else if (r.moveCtor || r.bases || r.poly) fail("expected copyable exception parameter");
                else for (unsigned j=0;j<r.count;++j) {
                    localName(nlocal); text(".f"); num(j); text("=gcpp_caught"); num(id);
                    text("->f"); num(j); text(";\n");
                }
            }
            bind({nameId,t,ref,ro});
        } else {
            typeText(t); localName(nlocal); text("=("); typeText(t); ch(')');
            payload(id); text(".value;\n"); bind({nameId,t,false,ro});
        }
    }
    __device__ __noinline__ bool tryBlock(unsigned depth) {
        Handler outer=handler;
        unsigned saved=caught;
        text("{\n");
        unsigned id=newPayload();
        handler={id,nlocal};
        if (kind()!=TK_LBRACE) { fail("expected try block"); return false; }
        bool returns=body(depth);
        handler=outer;
        text("goto gcpp_done"); num(id); text(";\ngcpp_catch"); num(id); text(":;\n");
        if (!word(pos+1,"catch")) { fail("expected catch"); return false; }
        bool all=false;
        uint64_t seen=0;
        while (ok() && match("catch")) {
            if (all) { fail("catch-all must be last"); return false; }
            need(TK_LPAREN,"expected catch parameter");
            unsigned base=scopeBase, before=nlocal;
            scopeBase=nlocal;
            all=take(TK_ELLIPSIS);
            bind({0,Void,false,false,0,false,false,CatchOwner,id});
            if (!all) {
                bool ro=take(TK_CONST);
                unsigned t=scalar();
                if (!t) t=exceptionType();
                if (!t || t>RangeError || (seen&(1ull<<t))) { fail("invalid or duplicate catch type"); return false; }
                seen|=1ull<<t;
                bool ref=take(TK_AMP);
                if (ref && !ro && !record(t)) { fail("only const catch references supported"); return false; }
                matchException(id,t);
                if (kind()==TK_IDENT) catchParameter(id,t,ref,ro);
            } else text("{\n");
            need(TK_RPAREN,"expected ')' after catch");
            if (kind()!=TK_LBRACE) { fail("expected catch block"); return false; }
            caught=id;
            returns=body(depth) && returns;
            caught=saved;
            cleanup(before);
            nlocal=before; scopeBase=base;
            text("goto gcpp_done"); num(id); text(";}\n");
        }
        if (!all) propagate(id);
        text("gcpp_done"); num(id); text(":;}\n");
        return returns;
    }
    // Insert a private trailing error parameter only if an exception can
    // escape. Public C entry points keep their original calling convention.
    __device__ void errorParameter(unsigned at,bool hasArgs) {
        const char* p=hasArgs?",struct gcpp_exception* gcpp_err":"struct gcpp_exception* gcpp_err";
        unsigned n=0;
        while (p[n]) ++n;
        unsigned old=hasArgs?0:4;
        if (result.size+n>=sizeof(out)) { fail("exception signature overflow"); return; }
        for (unsigned i=result.size;i>at+old;--i) out[i-1+n-old]=out[i-1];
        for (unsigned i=0;i<n;++i) out[at+i]=p[i];
        result.size+=n-old;
    }

    __device__ void reverseOutput(unsigned a,unsigned b) {
        while (a<b) {
            char c=out[a]; out[a++]=out[--b]; out[b]=c;
        }
    }
    // Check a direct at() before committing a result. Save the index, not
    // the element, so reference binding and assignments keep their lvalue.
    __device__ void checkedIndex(Node& n,unsigned start) {
        unsigned middle=result.size, ix=++serial;
        text("long long "); tempName(ix); ch('='); emit(n.args[0]); text(";\nif(");
        tempName(ix); text("<0 || "); tempName(ix); text(">="); sizeExpr(n.left); text("){\n");
        unsigned id=newPayload();
        payload(id); text(".tag="); num(OutOfRange); ch(';');
        payload(id); text(".object=gcpp_message(\"at\");\n");
        propagate(id);
        text("}\n");
        reverseOutput(start,middle);
        reverseOutput(middle,result.size);
        reverseOutput(start,result.size);
        n.args[0]=node(Temporary,Int,ix);
        n.value=CheckedIndex;
    }
    // Evaluate a throwing call before committing the initializer, assignment
    // or return. Restrict this to whole expressions to preserve short circuits.
    __device__ bool prepare(unsigned x,unsigned start) {
        while (nodes[x].op==Convert) x=nodes[x].left;
        Node& n=nodes[x];
        if (ok() && start!=~0u && n.op==Library && n.value==At) {
            checkedIndex(n,start);
            return false;
        }
        if (ok() && n.op==Library && n.value==Allocate && managed(n.right)) {
            if (start==~0u) { fail("object new in loop header"); return false; }
            unsigned middle=result.size;
            heapObjects(n);
            reverseOutput(start,middle);
            reverseOutput(middle,result.size);
            reverseOutput(start,result.size);
            return true;
        }
        if (!ok() || n.op!=Call || !funcs[n.value].escaping) return false;
        if (start==~0u) { fail("throwing call in loop header"); return false; }
        unsigned middle=result.size, id=newPayload();
        if (n.type) { typeText(n.type); text("gcpp_ret"); num(id); ch('='); }
        checkedCall=x;
        emit(x);
        checkedCall=0;
        text(";\nif("); payload(id); text(".tag){\n");
        propagate(id);
        text("}\n");
        reverseOutput(start,middle);
        reverseOutput(middle,result.size);
        reverseOutput(start,result.size);
        n.op=Temporary; n.value=id;
        return true;
    }
