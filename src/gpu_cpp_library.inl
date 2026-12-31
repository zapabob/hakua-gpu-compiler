// Methods of gpucc_cpp::Parser. Function pointer types are structural, so
// separate aliases with the same signature share a generated C typedef.
    __device__ bool callback(unsigned t) { return t>=Callback && t<Callback+ncb; }
    __device__ bool vectorType(unsigned t) { return t>Vector && t<Vector+Record+nrecord; }
    __device__ bool startsCallback() {
        return kind()==TK_LPAREN && pos+1<ts.total_tokens && ts.d_kind[pos+1]==TK_STAR;
    }
    __device__ unsigned callbackType(unsigned resultType,unsigned& id,bool named) {
        need(TK_LPAREN,"expected function pointer declarator");
        need(TK_STAR,"expected '*'");
        if (named) id=ident();
        need(TK_RPAREN,"expected ')' in function pointer");
        need(TK_LPAREN,"expected function pointer parameters");
        Signature sig{};
        sig.result=resultType;
        if (kind()==TK_VOID && pos+1<ts.total_tokens && ts.d_kind[pos+1]==TK_RPAREN) pos+=2;
        else if (!take(TK_RPAREN)) {
            do {
                if (sig.count==Args) { fail("too many callback parameters"); return Void; }
                bool ro=take(TK_CONST);
                unsigned t=take(TK_VOID)?Void:scalar();
                t=stars(t,ro);
                if (!numeric(t) && !pointer(t)) { fail("expected scalar or pointer parameter"); return Void; }
                sig.args[sig.count++]=t;
                if (kind()==TK_IDENT) ident();
            } while (take(TK_COMMA));
            need(TK_RPAREN,"expected ')' after callback parameters");
        }
        return intern(sig);
    }
    __device__ unsigned intern(const Signature& sig) {
        for (unsigned i=0;i<ncb;++i) {
            const Signature& other=signatures[i];
            if (other.result!=sig.result || other.count!=sig.count) continue;
            unsigned j=0;
            while (j<sig.count && sig.args[j]==other.args[j]) ++j;
            if (j==sig.count) return Callback+i;
        }
        if (ncb==32) { fail("callback signature limit"); return Void; }
        signatures[ncb]=sig;
        return Callback+ncb++;
    }
    __device__ void alias(bool usingForm) {
        if (nalias==AliasLimit) { fail("type alias table exhausted"); return; }
        unsigned id=0;
        if (usingForm) { id=ident(); need(TK_ASSIGN,"expected '=' in alias"); }
        bool ro=take(TK_CONST);
        bool isVoid=take(TK_VOID);
        unsigned t=isVoid?Void:scalar();
        if (!isVoid && !t) { fail("expected alias type"); return; }
        t=stars(t,ro);
        if (ro) { fail("top-level const alias unsupported"); return; }
        if (startsCallback()) t=callbackType(t,id,!usingForm);
        else {
            if (!t) { fail("void alias unsupported"); return; }
            if (!usingForm) id=ident();
        }
        need(TK_SEMI,"expected ';' after alias");
        for (unsigned i=0;i<nalias;++i) {
            const auto& a=aliases[i];
            if (!same(ns,a.scope) || !same(id,a.name)) continue;
            if (a.type!=t) fail("conflicting type alias");
            return;
        }
        aliases[nalias++]={id,t,ns};
    }
    __device__ unsigned target(unsigned t,const Node& n) {
        const Signature& sig=signatures[t-Callback];
        for (unsigned i=0;i<nfunc;++i) {
            const Function& f=funcs[i];
            if (f.escaping || f.returnsRef || f.owner || f.specialization || !same(f.ns,n.left) || !same(f.name,n.value) ||
                f.type!=sig.result || f.count!=sig.count) continue;
            unsigned j=0;
            while (j<f.count && !f.params[j].ref && f.params[j].type==sig.args[j]) ++j;
            if (j==f.count) return i;
        }
        return Functions;
    }
    __device__ unsigned indirectCall(unsigned callee,unsigned depth) {
        unsigned t=nodes[callee].type;
        if (!callback(t)) { fail("expected function pointer"); return 0; }
        const Signature& sig=signatures[t-Callback];
        unsigned x=node(Invoke,sig.result,sig.count,callee);
        for (unsigned j=0;j<sig.count && ok();++j) {
            if (j) need(TK_COMMA,"missing callback argument");
            nodes[x].args[j]=convert(sig.args[j],expression(0,depth+1));
        }
        need(TK_RPAREN,"wrong callback argument count");
        return x;
    }
    __device__ bool stdPrefix() {
        if (!word(pos+1,"std") || pos+2>=ts.total_tokens ||
            ts.d_kind[pos+1]!=TK_COLON || ts.d_kind[pos+2]!=TK_COLON) return false;
        pos+=3;
        return true;
    }
    __device__ bool elementType(unsigned t) { return t>=Int && t<=Double; }
    __device__ unsigned libraryNode(unsigned op,unsigned type,unsigned t=0,unsigned local=0) {
        return node(Library,type,op,local,t);
    }
    __device__ unsigned allocation(unsigned depth) {
        heap=true;
        bool optional=take(TK_LPAREN);
        if (optional) {
            if (!stdPrefix() || !match("nothrow")) fail("only std::nothrow placement supported");
            need(TK_RPAREN,"expected ')' after nothrow");
        }
        unsigned t=scalar();
        if (!t) t=lookupRecord();
        if (!elementType(t) && !record(t)) { fail("expected scalar or aggregate after new"); return 0; }
        bool array=take(TK_LBRACK);
        unsigned count=array?expression(0,depth+1):node(Literal,Int,1);
        if (array) need(TK_RBRACK,"expected ']' after allocation count");
        if (!integral(nodes[count].type)) fail("expected integer allocation count");
        unsigned x=libraryNode(Allocate,ptr(t,false),t);
        Node& n=nodes[x];
        n.args[0]=count; n.args[1]=optional;
        if (managed(t)) {
            n.args[3]=++serial;
            n.args[4]=array;
            if (array) {
                if (take(TK_LPAREN)) need(TK_RPAREN,"expected empty array initializer");
                else if (take(TK_LBRACE)) need(TK_RBRACE,"expected empty array initializer");
            }
            n.args[5]=elementCtor(t,n.args[3],array?TK_SEMI:ctorClose());
            return x;
        }
        if (kind()==TK_LPAREN || kind()==TK_LBRACE) {
            unsigned end=take(TK_LPAREN)?TK_RPAREN:TK_RBRACE;
            if (end==TK_RBRACE) ++pos;
            if (take(end)) n.args[2]=1;
            else {
                if (array || record(t)) { fail("expected empty value initializer"); return 0; }
                n.value=Make; helpers[t]|=Make;
                n.args[0]=convert(t,expression(0,depth+1));
                need(end,"expected end of new initializer");
            }
        }
        return x;
    }
    __device__ void release() {
        bool array=take(TK_LBRACK);
        if (array) need(TK_RBRACK,"expected delete[]");
        unsigned x=expression(UnaryPrec,0);
        unsigned t=nodes[x].type;

        if (t!=Null && (!pointer(t) || !info(t).base || nodes[x].extent))
            fail("delete requires an object pointer");
        heap=true;
        if (pointer(t) && managed(info(t).base)) deleteObjects(x,info(t).base,array);
        else { text("free("); emit(x); text(");\n"); }
        need(TK_SEMI,"expected ';' after delete");
    }
    __device__ unsigned arguments(unsigned* args,unsigned depth) {
        unsigned count=0;
        if (take(TK_RPAREN)) return 0;
        do {
            if (count==4) { fail("too many library arguments"); return 0; }
            args[count++]=expression(0,depth+1);
        } while (take(TK_COMMA));
        need(TK_RPAREN,"expected ')' after library arguments");
        return count;
    }
    __device__ unsigned builtin(unsigned id,unsigned depth) {
        unsigned op=word(id,"all_of")?AllOf:word(id,"any_of")?AnyOf:word(id,"none_of")?NoneOf:
            word(id,"count_if")?CountIf:word(id,"find_if")?FindIf:word(id,"remove_if")?RemoveIf:
            word(id,"unique")?Unique:word(id,"remove")?Remove:word(id,"count")?Count:word(id,"lower_bound")?Lower:word(id,"upper_bound")?Upper:
            word(id,"binary_search")?Search:word(id,"min_element")?MinIt:word(id,"max_element")?MaxIt:
            word(id,"transform")?Transform:word(id,"sort")?Sort:word(id,"reverse")?Reverse:word(id,"fill")?Fill:
            word(id,"find")?Find:word(id,"copy")?Copy:word(id,"iota")?Iota:
            word(id,"accumulate")?Sum:word(id,"min")?Minimum:word(id,"max")?Maximum:
            word(id,"swap")?Swap:word(id,"malloc")?Malloc:word(id,"free")?Free:
            word(id,"calloc")?Calloc:word(id,"realloc")?Realloc:0;
        if (!op) { fail("unsupported standard library function"); return 0; }
        unsigned x=libraryNode(op,Void);
        Node& n=nodes[x];
        unsigned count=arguments(n.args,depth);
        unsigned expected=op==Malloc || op==Free?1:op==Fill || op==Copy || op==Find ||
                          op==Iota || op==Sum?3:2;
        if (op==Count || op==Lower || op==Upper || op==Search) expected=3;
        bool predicate=op>=AllOf && op<=RemoveIf;
        if (predicate || op==Remove) expected=3;
        if (op==Transform) expected=4;
        if (op==Sort && count==3) expected=3;
        if (!ok() || count!=expected) { fail("wrong library argument count"); return 0; }
        n.left=count;
        Node& a=nodes[n.args[0]];
        Node& b=nodes[n.args[1]];
        Node& c=nodes[n.args[2]];
        if (op==Malloc || op==Calloc || op==Free || op==Realloc) {
            heap=true;
            if (op==Free || op==Realloc) n.args[0]=convert(ptr(Void,false),n.args[0]);
            else if (!integral(a.type)) fail("expected byte count");
            if (count==2 && !integral(b.type)) fail("expected allocation size");
            if (op!=Free) n.type=ptr(Void,false);
            return x;
        }
        unsigned t=a.type;
        if (op==Minimum || op==Maximum || op==Swap) {
            if (t!=b.type || !elementType(t)) fail("expected matching scalar types");
            if (op!=Swap) n.type=t;
            else if (!a.lvalue || !b.lvalue || a.readonly || b.readonly) fail("swap requires writable operands");
        } else {
            if (!pointer(t) || t!=b.type || !elementType(info(t).base) || info(t).width) {
                fail("expected matching scalar iterators"); return 0;
            }
            if (info(t).readonly && (op==Remove || op==RemoveIf || op==Unique || op==Sort || op==Fill || op==Reverse || op==Iota)) fail("algorithm requires mutable range");
            t=info(t).base;
            if (predicate || op==Transform || (op==Sort && count==3)) {
                Signature sig{};
                sig.count=op==Sort?2:1;
                sig.result=op==Transform?t:Bool;
                sig.args[0]=sig.args[1]=t;
                unsigned slot=count-1;
                n.args[slot]=convert(intern(sig),n.args[slot]);
            }
            if (predicate) n.type=op==CountIf?Int:op==FindIf || op==RemoveIf?a.type:Bool;
            else if (op==Remove) { n.type=a.type; n.args[2]=convert(t,n.args[2]); }
            else if (op==MinIt || op==MaxIt || op==Unique) n.type=a.type;
            else if (op==Count || op==Lower || op==Upper || op==Search) {
                n.type=op==Count?Int:op==Search?Bool:a.type;
                n.args[2]=convert(t,n.args[2]);
            } else if (op==Sum) {
                if (!elementType(c.type)) { fail("expected scalar accumulator"); return 0; }
                n.type=c.type; sums[t]|=1u<<c.type;
            } else if (op==Copy || op==Transform) {
                if (c.type!=ptr(t,false)) fail("copy requires writable destination");
                n.type=c.type;
            } else if (op==Fill || op==Iota || op==Find) {
                if (op==Find) n.type=a.type;
                n.args[2]=convert(t,n.args[2]);
            }
        }
        if (ok()) { n.right=t; helpers[t]|=op; }
        return x;
    }
    __device__ void localName(unsigned i) { ch('v'); num(i); }
    __device__ void helper(const char* s,unsigned t) { text("gcpp_"); text(s); ch(typeCode(t)); }
    __device__ void appendString(unsigned i,unsigned a) {
        if (nodes[a].type==Char) text("gcpp_pushc(&");
        else {
            a=convert(ptr(Char,true),a);
            text("gcpp_appendc(&");
        }
        localName(i); ch(','); emit(a); text(");\n");
    }
    __device__ void stringLocal(bool ro) {
        unsigned id=ident(), i=nlocal;
        if (!ok() || i==Locals) { fail("too many locals"); return; }
        helpers[Char]|=Storage;
        heap=true;
        text("struct gcpp_vecc "); localName(i); text("={0}; gcpp_reservec(&");
        localName(i); text(",0);\n");
        bool assign=take(TK_ASSIGN);
        unsigned close=take(TK_LPAREN)?TK_RPAREN:take(TK_LBRACE)?TK_RBRACE:0;
        if (assign || close) {
            if (!close || kind()!=close) appendString(i,expression());
            if (close) need(close,"expected end of string initializer");
        }
        need(TK_SEMI,"expected ';' after string");
        bind({id,Vector+Char,false,ro});
    }
    __device__ void container(bool fixed,bool ro) {
        need(TK_LT,"expected '<' for container");
        unsigned t=scalar();
        if (!t) t=lookupRecord();
        if (!elementType(t) && !record(t)) { fail("expected numeric container element"); return; }
        unsigned count=0;
        if (fixed) {
            need(TK_COMMA,"expected std::array extent");
            unsigned a=expression(ShiftPrec);
            budget=0;
            if (!integral(nodes[a].type)) fail("array extent must be integral");
            count=unsigned(evaluate(a));
            if (!count || count>65536) fail("invalid std::array extent");
        }
        need(TK_GT,"expected '>' for container");
        unsigned id=ident(), i=nlocal;
        if (!ok() || i==Locals) { fail("too many locals"); return; }
        if (record(t) && !fixed) { objectVector(t,id,ro); return; }
        if (managed(t)) {
            typeText(t); localName(i); objectArray(t,id,ro,count,true); return;
        }
        bool init=take(TK_ASSIGN);
        if (fixed) {
            typeText(t); localName(i); ch('['); num(count); ch(']');
            if (init || kind()==TK_LBRACE) {
                bool nested=kind()==TK_LBRACE && pos+1<ts.total_tokens && ts.d_kind[pos+1]==TK_LBRACE;
                if (nested) ++pos;
                ch('='); elements(t,count,false);
                if (nested) need(TK_RBRACE,"expected outer array brace");
            }
            else if (ro) fail("const array requires initialization");
            bind({id,ptr(t,ro),false,ro,count});
            locals[i].fixed=true;
        } else {
            helpers[t]|=Storage; heap=true;
            text("struct "); helper("vec",t); ch(' '); localName(i); text("={0};\n");
            if (take(TK_LPAREN)) {
                unsigned n=expression();
                if (!integral(nodes[n].type)) fail("expected vector size");
                unsigned val=take(TK_COMMA)?convert(t,expression()):node(Literal,t,0);
                need(TK_RPAREN,"expected ')' after vector size");
                helper("resize",t); text("(&"); localName(i); ch(','); emit(n); ch(','); emit(val); text(");");
            } else if (take(TK_LBRACE)) {
                while (ok() && kind()!=TK_RBRACE) {
                    unsigned val=convert(t,expression());
                    helper("push",t); text("(&"); localName(i); ch(','); emit(val); text(");");
                    if (!take(TK_COMMA)) break;
                }
                need(TK_RBRACE,"expected '}' after vector initializer");
            } else if (init) fail("expected vector initializer list");
            bind({id,Vector+t,false,ro});
        }
        need(TK_SEMI,"expected ';' after container"); text(";\n");
    }
    __device__ unsigned containerExpr(unsigned i,unsigned depth) {
        Var v=locals[i];
        unsigned t=v.fixed?info(v.type).base:v.type-Vector;
        unsigned p=ptr(t,v.readonly);
        if (kind()==TK_LBRACK) return libraryNode(Data,p,t,i);
        need(TK_DOT,"expected container member or subscript");
        unsigned id=ident();
        need(TK_LPAREN,"expected container method");
        unsigned op=v.fixed && word(id,"fill")?ArrayFill:word(id,"size")?Size:word(id,"empty")?Empty:word(id,"data") || word(id,"begin") || word(id,"cbegin")?Data:
            word(id,"end") || word(id,"cend")?End:word(id,"front")?Front:word(id,"back")?Back:word(id,"at")?At:
            word(id,"push_back")?Push:word(id,"pop_back")?Pop:word(id,"clear")?Clear:
            word(id,"reserve")?Reserve:word(id,"resize")?Resize:word(id,"capacity")?Capacity:0;
        if (word(id,"cbegin") || word(id,"cend")) p=ptr(t,true);
        if (elementType(t) && word(id,"insert")) op=Insert;
        if (elementType(t) && word(id,"erase")) op=Erase;
        if (t==Char && word(id,"length")) op=Size;
        if (t==Char && word(id,"c_str")) { op=Data; p=ptr(Char,true); }
        if (t==Char && word(id,"append")) op=Append;
        if (record(t) && (op==ArrayFill || op>Capacity)) { fail("unsupported object container expression"); return 0; }
        if (!op || (v.fixed && op>=Capacity)) { fail("unsupported container member"); return 0; }
        if (v.readonly && (op>Capacity || op==ArrayFill)) fail("cannot mutate const container");
        unsigned x=libraryNode(op,Void,t,i);
        Node& n=nodes[x];
        if (op==Data || op==End) n.type=p;
        if (op==Size || op==Capacity || op==Empty) n.type=op==Empty?Bool:UInt;
        if (op==Front || op==Back || op==At) {
            n.type=t; n.lvalue=true; n.readonly=v.readonly; heap=true; if (!record(t)) helpers[t]|=Checked;
        }
        if (op==Insert || op==Erase) {
            helpers[t]|=Edit; n.type=p;
            unsigned it=ptr(t,true);
            n.args[0]=convert(it,expression(0,depth+1));
            if (op==Insert) {
                need(TK_COMMA,"expected insertion value");
                n.args[1]=convert(t,expression(0,depth+1));
            } else if (take(TK_COMMA)) n.args[1]=convert(it,expression(0,depth+1));
        }
        if (op==Append) n.args[0]=convert(ptr(Char,true),expression(0,depth+1));
        if (op==ArrayFill) {
            n.args[0]=convert(t,expression(0,depth+1));
            helpers[t]|=Fill;
        }
        if (op==Push || op==At || op==Reserve || op==Resize) {
            n.args[0]=expression(0,depth+1);
            if (op==Push) n.args[0]=convert(t,n.args[0]);
            else if (!integral(nodes[n.args[0]].type)) fail("expected integral size or index");
            if (op==Resize) n.args[1]=take(TK_COMMA)?convert(t,expression(0,depth+1)):node(Literal,t,0);
        }
        need(TK_RPAREN,"wrong container argument count");
        return x;
    }
    __device__ void data(unsigned i) {
        localName(i);
        if (!locals[i].fixed) text(".data");
    }
    __device__ void sizeExpr(unsigned i) {
        if (locals[i].fixed) num(locals[i].extent);
        else { localName(i); text(".n"); }
    }
    __device__ void emitLibrary(const Node& n,unsigned depth) {
        unsigned op=unsigned(n.value), t=n.right, i=n.left;
        if (op==Allocate && managed(t)) { fail("object new requires a whole expression"); return; }
        if (op==Allocate) {
            text("(("); typeText(n.type); text(")gcpp_alloc("); emit(n.args[0],depth+1);
            ch(','); num(byteSize(t)); ch(','); num(n.args[2]); ch(','); num(n.args[1]); text("))");
        } else if (op==Make) {
            helper("new",t); ch('('); emit(n.args[0],depth+1); ch(','); num(n.args[1]); ch(')');
        } else if (op==CheckedIndex) {
            data(i); ch('['); emit(n.args[0],depth+1); ch(']');
        } else if (op==Data) data(i);
        else if (op==Size) sizeExpr(i);
        else if (op==End) {
            ch('('); data(i); ch('+'); sizeExpr(i); ch(')');
        } else if (op==Capacity) { localName(i); text(".capacity"); }
        else if (op==Empty) { text("(!"); sizeExpr(i); ch(')'); }
        else if (record(t) && (op==Front || op==Back)) {
            data(i); ch('[');
            if (op==Front) ch('0'); else { sizeExpr(i); text("-1"); }
            ch(']');
        } else if (record(t) && op==At) {
            data(i); text("[gcpp_index("); sizeExpr(i); ch(','); emit(n.args[0],depth+1); text(")]");
        } else if (op==At || op==Front || op==Back) {
            text("(*"); helper("at",t); ch('('); data(i); ch(','); sizeExpr(i); ch(',');
            if (op==At) emit(n.args[0],depth+1);
            else if (op==Front) ch('0');
            else { sizeExpr(i); text("-1"); }
            text("))");
        } else if (op==ArrayFill) {
            helper("fill",t); ch('('); data(i); ch(','); data(i); ch('+'); sizeExpr(i);
            ch(','); emit(n.args[0],depth+1); ch(')');
        } else if (op==Insert || op==Erase) {
            helper(op==Insert?"insert":"erase",t); text("(&"); localName(i);
            ch(','); emit(n.args[0],depth+1); ch(',');
            if (n.args[1]) emit(n.args[1],depth+1); else ch('0');
            if (op==Erase) text(n.args[1]?",0":",1");
            ch(')');
        } else if (op==Append) {
            text("gcpp_appendc(&"); localName(i); ch(','); emit(n.args[0],depth+1); ch(')');
        } else if (op==Clear && t==Char) {
            text("gcpp_resizec(&"); localName(i); text(",0,0)");
        } else if (op==Clear) { localName(i); text(".n=0"); }
        else if (op==Push || op==Pop || op==Reserve || op==Resize) {
            helper(op==Push?"push":op==Pop?"pop":op==Reserve?"reserve":"resize",t);
            text("(&"); localName(i);
            if (op!=Pop) { ch(','); emit(n.args[0],depth+1); }
            if (op==Resize) { ch(','); emit(n.args[1],depth+1); }
            ch(')');
        } else {
            if (op>=Malloc && op<=Realloc)
                text(op==Malloc?"malloc":op==Calloc?"calloc":op==Free?"free":"realloc");
            else {
                helper(op==AllOf?"all":op==AnyOf?"any":op==NoneOf?"none":op==CountIf?"countif":
                       op==FindIf?"findif":op==RemoveIf?"removeif":op==Remove?"remove":op==Unique?"unique":
                       op==Count?"count":op==Lower?"lower":op==Upper?"upper":op==Search?"search":
                       op==MinIt?"minit":op==MaxIt?"maxit":op==Transform?"transform":op==Sort?"sort":op==Reverse?"reverse":op==Find?"find":op==Copy?"copy":
                       op==Fill?"fill":op==Iota?"iota":op==Minimum?"min":op==Maximum?"max":
                       op==Swap?"swap":"sum",t);
                if (op==Sum) ch(typeCode(n.type));
            }
            ch('(');
            for (unsigned j=0;j<i;++j) {
                if (j) ch(',');
                if (op==Swap) ch('&');
                emit(n.args[j],depth+1);
            }
            if (op==Sort && i==2) text(",0");
            ch(')');
        }
    }
    __device__ bool ownsStorage() {
        for (unsigned i=0;i<nlocal;++i) if (locals[i].lifetime!=Ordinary || vectorType(locals[i].type) || managed(locals[i].type)) return true;
        return false;
    }
    __device__ void cleanup(unsigned base) {
        for (unsigned i=nlocal;i>base;--i) {
            Var v=locals[i-1];
            unsigned t=v.type;
            if (v.lifetime==TailStorage || v.lifetime==Relocating) {
                rollbackVector(v);
            } else if (v.lifetime==CatchOwner) {
                text("gcpp_drop(&"); payload(v.guard); text(");\n");
            } else if (v.lifetime==PendingObject) {
                text("free("); tempName(v.guard); text(");\n");
            } else if (v.lifetime==Elements || v.lifetime==HeapElements) {
                destroyElements(info(t).base,v.guard,v.lifetime==HeapElements);
            } else if (v.ref) continue;
            else if (vectorType(t)) {
                if (record(t-Vector)) shrinkVector(i-1,t-Vector,0);
                text("free("); data(i-1); text(");\n");
            } else if (record(t) && records[t-Record].destructor) {
                symbol(funcs[records[t-Record].destructor-1]);
                text("(&"); localName(i-1); text(");\n");
            }
        }
    }
    __device__ void loopBody(unsigned depth) {
        loopBase[loops++]=nlocal;
        jumpBase[loops+switches]=nlocal;
        body(depth);
        --loops;
    }

    // A local pair is a two-field record. Keep the actual field types for
    // member access instead of converting the pair to a common scalar type.
    __device__ void pairLocal(unsigned id,bool ro,unsigned a=0,unsigned b=0) {
        unsigned x=0,y=0;
        bool deduce=!a;
        if (!deduce) {
            bool assign=take(TK_ASSIGN);
            if (assign && kind()!=TK_LBRACE) {
                if (!stdPrefix() || !match("make_pair")) { fail("expected std::make_pair"); return; }
            }
        }
        bool braces=!deduce && take(TK_LBRACE);
        if (braces || take(TK_LPAREN)) {
            unsigned end=braces?TK_RBRACE:TK_RPAREN;
            if (deduce || !take(end)) {
                x=expression(); need(TK_COMMA,"expected pair separator");
                y=expression(); need(end,"expected end of pair");
            }
        } else if (deduce) { fail("expected make_pair arguments"); return; }
        if (deduce) { a=nodes[x].type; b=nodes[y].type; }
        if (!numeric(a) || !numeric(b)) { fail("expected numeric pair"); return; }
        unsigned i=0;
        while (i<nrecord && (records[i].name || records[i].fields[0].type!=a ||
                              records[i].fields[1].type!=b)) ++i;
        if (i==nrecord) {
            if (i==Records) { fail("too many aggregate types"); return; }
            Aggregate& r=records[nrecord++];
            r.count=2; r.fields[0].type=a; r.fields[1].type=b;
            pairs=true;
        }
        typeText(Record+i); localName(nlocal); text("={");
        if (x) { emit(convert(a,x)); ch(','); emit(convert(b,y)); }
        else ch('0');
        text("};\n");
        need(TK_SEMI,"expected ';' after pair");
        bind({id,Record+i,false,ro});
    }
    __device__ void autoLocal(bool ro,bool forInit) {
        bool star=take(TK_STAR);
        bool ref=!star && take(TK_AMP);
        unsigned id=ident();
        need(TK_ASSIGN,"expected auto initializer");
        unsigned saved=pos;
        if (!ref && !star && !forInit && stdPrefix() && match("make_pair")) {
            pairLocal(id,ro); return;
        }
        pos=saved;
        unsigned x=expression();
        unsigned t=nodes[x].type;
        if (nodes[x].op==FunctionName) {
            unsigned match=Functions;
            for (unsigned i=0;i<nfunc;++i) {
                const Function& f=funcs[i];
                if (f.escaping || f.returnsRef || f.owner || f.specialization || !same(f.name,nodes[x].value) || !same(f.ns,nodes[x].left)) continue;
                if (match!=Functions) fail("auto requires a unique function");
                match=i;
            }
            if (match==Functions || !ok()) { fail("expected non-template function"); return; }
            const Function& f=funcs[match];
            Signature sig{};
            sig.result=f.type; sig.count=f.count;
            for (unsigned j=0;j<f.count;++j) sig.args[j]=f.params[j].type;
            t=intern(sig); x=convert(t,x);
        }
        if ((!numeric(t) && !scoped(t) && !pointer(t) && !callback(t)) || (star && !pointer(t) && !callback(t)) ||
            (ref && ((!numeric(t) && !scoped(t)) || (!ro && !nodes[x].lvalue)))) {
            fail("unsupported auto initializer"); return;
        }
        if (star && ro && pointer(t)) {
            Pointer p=info(t); t=ptr(p.base,true,p.width); ro=false;
        }
        if (ref) ro|=nodes[x].readonly;
        prepare(x,forInit?~0u:result.size);
        typeText(t); if (ref) ch('*'); localName(nlocal); ch('=');
        if (ref) reference(x,0); else emit(x);
        need(TK_SEMI,"expected ';' after auto"); text(";\n");
        bind({id,t,ref,ro});
    }
    __device__ bool rangeFor(unsigned depth) {
        unsigned saved=pos;
        bool ro=take(TK_CONST), deduce=take(TK_AUTO);
        unsigned t=deduce?Void:scalar();
        if (!deduce && !t) t=lookupRecord();
        if (!deduce && !t) { pos=saved; return false; }
        bool ref=take(TK_AMP);
        if (kind()!=TK_IDENT || pos+1>=ts.total_tokens || ts.d_kind[pos+1]!=TK_COLON) {
            pos=saved; return false;
        }
        unsigned id=ident(); ++pos;
        unsigned source=ident(), i=nlocal;
        need(TK_RPAREN,"expected a named local range");
        while (i && !same(locals[i-1].name,source)) --i;
        if (!i) { fail("unknown range"); return true; }
        --i;
        Var v=locals[i];
        bool vec=vectorType(v.type);
        if (!vec && (!v.extent || !pointer(v.type) || info(v.type).width)) {
            fail("expected one-dimensional array or vector"); return true;
        }
        unsigned element=vec?v.type-Vector:info(v.type).base;
        bool immutable=vec?v.readonly:info(v.type).readonly;
        if (deduce) { t=element; if (ref) ro|=immutable; }
        if ((!elementType(element) && element!=Char && !(record(element) && ref)) || (ref && (t!=element || (immutable && !ro)))) {
            fail("invalid range reference"); return true;
        }
        text("for(unsigned gcpp_i"); num(depth); text("=0;gcpp_i"); num(depth); ch('<');
        if (vec) sizeExpr(i); else num(v.extent);
        text(";++gcpp_i"); num(depth); text("){\n");
        typeText(t); if (ref) ch('*'); localName(nlocal); ch('=');
        if (ref) ch('&');
        if (vec) data(i); else localName(i);
        text("[gcpp_i"); num(depth); text("];\n");
        bind({id,t,ref,ro});
        loopBody(depth);
        text("}\n");
        return true;
    }
