// Virtual slots precede embedded nonvirtual bases in construction order.
// The layout is private to gpucc. Only the complete object owns live storage.
    __device__ bool derives(unsigned t,unsigned p) {
        return record(t) && record(p) && records[t-Record].bases && records[t-Record].route[p-Record]<Bases;
    }
    __device__ unsigned slot(const Aggregate& r,unsigned t) {
        for (unsigned i=0;i<r.bases;++i) if (r.parent[i]==t) return i;
        return Bases;
    }
    __device__ void virtualSlot(Aggregate& r,unsigned t) {
        if (slot(r,t)!=Bases) return;
        if (r.bases==Bases) { fail("too many base subobjects"); return; }
        r.parent[r.bases++]=t;
        ++r.virtuals;
    }
    __device__ void parseBases(Aggregate& r,bool isClass) {
        unsigned direct[Bases]={}, count=0, mask=0;
        if (take(TK_COLON)) do {
            bool v=match("virtual");
            if (!match("public") && isClass) { fail("expected public base"); return; }
            if (!v) v=match("virtual");
            unsigned p=lookupRecord();
            if (!p || p>=owner || count==Bases) { fail("expected defined public base within limit"); return; }
            for (unsigned j=0;j<count;++j) if (p==direct[j]) { fail("duplicate direct base"); return; }
            const Aggregate& b=records[p-Record];
            if (b.sealed) { fail("cannot derive from final class"); return; }
            for (unsigned j=0;j<b.virtuals;++j) virtualSlot(r,b.parent[j]);
            if (v) { virtualSlot(r,p); mask|=1u<<count; }
            direct[count++]=p;
        } while (ok() && take(TK_COMMA));
        for (unsigned j=0;j<count && ok();++j) if (!(mask&(1u<<j))) {
            if (r.bases==Bases || slot(r,direct[j])!=Bases) { fail("unsupported overlapping base layout"); return; }
            r.parent[r.bases++]=direct[j];
        }
        // Count physical paths, visiting each shared virtual subtree just once.
        for (unsigned k=0;k<Records;++k) {
            unsigned path=Bases;
            for (unsigned i=r.bases;i--;) {
                if (i+1==r.virtuals) r.embedded[k]=path;
                const Aggregate& b=records[r.parent[i]-Record];
                unsigned child=b.embedded[k];
                if (r.parent[i]==Record+k || child!=Bases)
                    path=(path!=Bases || child>Bases)?Bases+1:i;
            }
            if (!r.virtuals) r.embedded[k]=path;
            r.route[k]=path;
        }
    }
    __device__ void baseLayout(const Aggregate& r) {
        for (unsigned i=0;i<r.bases;++i) {
            typeText(r.parent[i]);
            if (i<r.virtuals) { text("store"); num(i); text(";\n"); typeText(r.parent[i]); ch('*'); }
            ch('b'); num(i); text(";\n");
        }
    }
    __device__ void bindPart(const Aggregate& r,unsigned i) {
        const Aggregate& b=records[r.parent[i]-Record];
        if (!b.virtuals) return;
        text("gcpp_bind"); num(r.parent[i]); text("(&self->"); text(i<r.virtuals?"store":"b"); num(i);
        for (unsigned j=0;j<b.virtuals;++j) { text(",self->b"); num(slot(r,b.parent[j])); }
        text(");\n");
    }
    __device__ void upName(unsigned t,unsigned p) { text("gcpp_up"); num(t); ch('_'); num(p); }
    __device__ void finishLayout(Aggregate& r) {
        bool empty=!r.poly && !r.bases && !r.count;
        if (empty) text("char gcpp_empty;\n");
        text("};\n");
        unsigned size=r.poly?16:empty?1:0, align=r.poly?8:1;
        for (unsigned i=0;i<r.bases+r.count;++i) {
            unsigned t=i<r.bases?r.parent[i]:r.fields[i-r.bases].type;
            unsigned bytes=byteSize(t), a=record(t)?records[t-Record].alignment:bytes;
            if (!a || bytes>1048576) { fail("invalid or excessive record layout"); return; }
            size=(size+a-1)/a*a+bytes;
            if (i<r.virtuals) { size=(size+7)/8*8+8; a=8; }
            if (align<a) align=a;
        }
        r.alignment=align;
        r.bytes=(size+align-1)/align*align;
        if (r.bytes>1048576) { fail("excessive record layout"); return; }
        if (r.poly) { castSignature(owner); text(";\n"); }
        if (r.virtuals) {
            text("static void gcpp_bind"); num(owner); ch('('); typeText(owner); text("*self");
            for (unsigned i=0;i<r.virtuals;++i) { ch(','); typeText(r.parent[i]); text("*p"); num(i); }
            text("){\n");
            for (unsigned i=0;i<r.virtuals;++i) { text("self->b"); num(i); text("=p"); num(i); text(";\n"); }
            for (unsigned i=r.virtuals;i<r.bases;++i) bindPart(r,i);
            text("}\n");
        }
        for (unsigned p=Record;p<owner;++p) if (derives(owner,p)) {
            text("static "); typeText(p); ch('*'); upName(owner,p); ch('('); typeText(owner); text("*p){if(!p)return 0;return ");
            unsigned i=r.route[p-Record], child=r.parent[i];
            if (child!=p) { upName(child,p); ch('('); }
            if (i>=r.virtuals) ch('&');
            text("p->b"); num(i);
            if (child!=p) ch(')');
            text(";}\n");
        }
    }
    __device__ unsigned baseObject(unsigned t,unsigned object,unsigned i) {
        const Aggregate& r=records[t-Record];
        unsigned x=node(BaseObject,r.parent[i],i,object,i<r.virtuals);
        nodes[x].lvalue=true;
        nodes[x].readonly=object?nodes[object].readonly:funcs[nfunc].readonly;
        nodes[x].moved=object && nodes[object].moved;
        return x;
    }
    __device__ unsigned adjust(unsigned t,unsigned object,unsigned p) {
        while (t!=p && ok()) {
            if (!derives(t,p)) { fail("ambiguous or inaccessible base"); return 0; }
            object=baseObject(t,object,records[t-Record].route[p-Record]);
            t=nodes[object].type;
        }
        return object;
    }
    __device__ unsigned declaring(unsigned t,unsigned id,bool method) {
        if (!records[t-Record].bases) return t;
        unsigned found=0;
        for (unsigned p=t;p>=Record;--p) {
            if (p!=t && records[t-Record].route[p-Record]==Bases) continue;
            const Aggregate& b=records[p-Record];
            bool has=false;
            if (method) {
                for (unsigned i=0;i<nfunc;++i) if (funcs[i].owner==p && same(id,funcs[i].name)) has=true;
            } else for (unsigned i=0;i<b.count;++i)
                if (b.name?same(b.fields[i].name,id):word(id,i?"second":"first")) has=true;
            if (!has) continue;
            if (p==t) return t;
            if (found && derives(found,p)) continue;
            if (found || !derives(t,p)) { fail("ambiguous inherited member"); return t; }
            found=p;
        }
        return found?found:t;
    }
    __device__ unsigned baseCtor(unsigned i,unsigned close) {
        unsigned parent=records[owner-Record].parent[i];
        const Aggregate& b=records[parent-Record];
        if (!b.constructed) {
            if (close!=TK_SEMI) need(close,"expected empty base initializer");
            return 0;
        }
        return call(b.ns,b.name,baseObject(owner,0,i),0,0,close);
    }
    __device__ void startBases(unsigned* calls,unsigned mask) {
        const Aggregate& r=records[owner-Record];
        if (r.virtuals) {
            text("if(gcpp_most){\ngcpp_bind"); num(owner); text("(self");
            for (unsigned i=0;i<r.virtuals;++i) { text(",&self->store"); num(i); }
            text(");\n");
            for (unsigned i=0;i<r.virtuals;++i) bindPart(r,i);
        }
        for (unsigned i=0;i<r.bases && ok();++i) {
            unsigned ctor=mask&(1u<<i)?calls[i]:baseCtor(i,TK_SEMI);
            if (ctor && !prepare(ctor,result.size)) { emit(ctor); text(";\n"); }
            ++baseReady;
            if (i+1==r.virtuals) text("}\n");
        }
    }
    __device__ void destroyBase(unsigned count=Bases) {
        const Aggregate& r=records[owner-Record];
        if (count>r.bases) count=r.bases;
        while (count) {
            unsigned i=--count;
            const Aggregate& b=records[r.parent[i]-Record];
            if (!b.destructor) continue;
            if (i<r.virtuals) text("if(gcpp_most)");
            symbol(funcs[b.destructor-1]); if (b.virtuals) text("_part");
            text(i<r.virtuals?"(self->b":"(&self->b"); num(i);
            text(b.virtuals?",0);\n":");\n");
        }
    }
    __device__ void specialSignature(const Function& f) {
        bool v=(f.ctor || f.dtor) && records[owner-Record].virtuals;
        symbol(f);
        if (v && f.dtor) text("_part");
        ch('(');
        if (owner) { typeText(owner); text("*self"); }
        if (v) text(",int gcpp_most");
    }
    __device__ void completeDestructor(const Function& f) {
        if (!f.dtor || !records[owner-Record].virtuals) return;
        text("void "); symbol(f); ch('('); typeText(owner); text("*self){");
        symbol(f); text("_part(self,1);}\n");
    }
    __device__ void inheritedSpecials(Aggregate& r) {
        bool ctor=r.poly || r.virtuals!=0, dtor=false;
        for (unsigned i=0;i<r.bases;++i) {
            const Aggregate& b=records[r.parent[i]-Record];
            ctor|=b.constructed; dtor|=b.destructor!=0;
        }
        for (unsigned d=0;d<2 && ok();++d) {
            if (d ? (r.destructor || !dtor) : (r.constructed || !ctor)) continue;
            if (nfunc==Functions) { fail("too many definitions"); return; }
            Function& f=funcs[nfunc];
            f.owner=owner; f.name=r.name; f.ns=ns; f.dtor=d; f.ctor=!d;
            text("void "); specialSignature(f);
            unsigned at=result.size;
            text("){\n");
            if (d) { r.destructor=nfunc+1; activate(); destroyBase(); }
            else {
                r.constructed=true;
                startBases(nullptr,0);
                activate();
                baseReady=0;
            }
            text("}\n");
            completeDestructor(f);
            if (ok() && f.escaping) errorParameter(at,true);
            finishFunction();
        }
    }
