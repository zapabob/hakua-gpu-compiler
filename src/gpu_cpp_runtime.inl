// Device-side C source templates. Only the selected element types and
// operations are emitted. '@' denotes a scalar type and '$' its symbol code.
    __device__ void instantiate(unsigned t,const char* src) {
        for (;*src && ok();++src) {
            if (*src=='@') typeText(t);
            else if (*src=='$') ch(typeCode(t));
            else ch(*src);
        }
    }
    __device__ void runtime() {
        if (staticGuards)
            text("void _Init_thread_header(int*);void _Init_thread_footer(int*);\n");
        if (pairs) for (unsigned i=0;i<nrecord;++i) if (!records[i].name) {
            typeText(Record+i); text("{ ");
            typeText(records[i].fields[0].type); text("f0; ");
            typeText(records[i].fields[1].type); text("f1; };\n");
        }
        if (exceptions) text("struct gcpp_exception { int tag; double value; void* object; };\nstatic void gcpp_drop(struct gcpp_exception* e);\n");
        for (unsigned i=0;i<ncb;++i) {
            const Signature& s=signatures[i];
            text("typedef "); typeText(s.result); text("(*gcpp_cb"); num(i); text(")(");
            if (!s.count) text("void");
            for (unsigned j=0;j<s.count;++j) { if (j) ch(','); typeText(s.args[j]); }
            text(");\n");
        }
        for (unsigned i=0;i<nlambda;++i) {
            const LambdaDef& L=lambdas[i];
            text("static "); typeText(L.retType); text("gcpp_L"); num(i); ch('(');
            if (!L.count) text("void");
            for (unsigned j=0;j<L.count;++j) { if (j) ch(','); typeText(L.params[j].type); }
            text(");\n");
        }
        if (heap) text(R"c(
void* malloc(unsigned long long);
void* memset(void*,int,unsigned long long);
void* calloc(unsigned long long,unsigned long long);
void* realloc(void*,unsigned long long);
void free(void*);
void abort(void);
static unsigned gcpp_index(unsigned n,long long i) {
    if (i<0 || i>=n) abort();
    return (unsigned)i;
}
static void* gcpp_alloc(long long n, unsigned size, int zero, int optional) {
    void* p = 0;
    if (n >= 0 && n <= 2147483647) {
        unsigned long long bytes = (unsigned long long)(n ? n : 1) * size;
        p = zero ? calloc(1,bytes) : malloc(bytes);
    }
    if (!p && !optional) abort();
    return p;
}
)c");
        if (exceptions) text(R"c(
static char* gcpp_message(const char* s) {
    unsigned n=0;
    while (s[n]) { if (n==2147483646) abort(); ++n; }
    char* p=(char*)gcpp_alloc(n+1,1,0,0);
    for (unsigned i=0;i<=n;++i) p[i]=s[i];
    return p;
}
)c");
        if (objectHeap) text(R"c(
// The count prefix preserves 8-byte alignment for all supported records.
static void* gcpp_objects(long long count,unsigned size,int optional) {
    unsigned long long* p=0;
    if (count>=0 && count<=2147483647)
        p=(unsigned long long*)calloc(1,8+(unsigned long long)count*size);
    if (!p) { if (!optional) abort(); return 0; }
    *p=(unsigned long long)count;
    return p+1;
}
)c");
        if (helpers[Char]&Storage) text(R"c(
struct gcpp_vecc { char* data; unsigned n; unsigned capacity; };
static void gcpp_reservec(struct gcpp_vecc* v,long long n) {
    if (n<0 || n>2147483647) abort();
    if (v->data && n<=v->capacity) return;
    char* p=(char*)realloc(v->data,n+1);
    if (!p) abort();
    v->data=p;
    v->capacity=(unsigned)n;
    p[v->n]=0;
}
static void gcpp_appendc(struct gcpp_vecc* v,const char* s) {
    unsigned n=0;
    while (s[n]) {
        if (n==2147483647-v->n) abort();
        ++n;
    }
    unsigned total=n+v->n;
    char* p=v->data;
    if (total>v->capacity) {
        p=(char*)malloc((unsigned long long)total+1);
        if (!p) abort();
        for (unsigned i=0;i<v->n;++i) p[i]=v->data[i];
    }
    for (unsigned i=0;i<n;++i) p[v->n+i]=s[i];
    p[total]=0;
    if (p!=v->data) {
        free(v->data);
        v->data=p;
        v->capacity=total;
    }
    v->n=total;
}
static void gcpp_pushc(struct gcpp_vecc* v,char c) {
    if (v->capacity==v->n) gcpp_reservec(v,(long long)v->n+1);
    v->data[v->n]=c;
    ++v->n;
    v->data[v->n]=0;
}
static void gcpp_resizec(struct gcpp_vecc* v,long long n,char c) {
    gcpp_reservec(v,n);
    for (unsigned i=v->n;i<(unsigned)n;++i) v->data[i]=c;
    v->n=(unsigned)n;
    v->data[v->n]=0;
}
static void gcpp_popc(struct gcpp_vecc* v) {
    if (!v->n) abort();
    --v->n;
    v->data[v->n]=0;
}
static char* gcpp_atc(char* p,unsigned n,long long i) {
    if (i<0 || i>=n) abort();
    return p+i;
}
)c");
        for (unsigned t=Int;t<=Double;++t) {
            unsigned mask=helpers[t];
            if (mask & Make) instantiate(t,R"c(
static @* gcpp_new$( @x,int optional) {
    @* p = (@*)gcpp_alloc(1,sizeof(@),0,optional);
    if (p) *p=x;
    return p;
}
)c");
            if (mask & Storage) instantiate(t,R"c(
struct gcpp_vec$ { @* data; unsigned n; unsigned capacity; };
static void gcpp_reserve$(struct gcpp_vec$* v,long long n) {
    if (n<0 || n>2147483647) abort();
    if (n<=v->capacity) return;
    @* p=(@*)realloc(v->data,(unsigned long long)n*sizeof(@));
    if (!p) abort();
    v->data=p;
    v->capacity=(unsigned)n;
}
static void gcpp_push$(struct gcpp_vec$* v,@x) {
    if (v->n==v->capacity) {
        long long next=v->n ? 2LL*v->n : 1;
        gcpp_reserve$(v,next>2147483647 ? 2147483647 : next);
        if (v->n==v->capacity) abort();
    }
    v->data[v->n]=x;
    v->n++;
}
static void gcpp_resize$(struct gcpp_vec$* v,long long n,@x) {
    gcpp_reserve$(v,n);
    for (unsigned i=v->n;i<(unsigned)n;++i) v->data[i]=x;
    v->n=(unsigned)n;
}
static void gcpp_pop$(struct gcpp_vec$* v) {
    if (!v->n) abort();
    v->n--;
}
)c");
            if (mask & Edit) instantiate(t,R"c(
static @* gcpp_insert$(struct gcpp_vec$* v,@* at,@x) {
    unsigned i=at==v->data?0:(unsigned)(at-v->data);
    if (i>v->n) abort();
    gcpp_push$(v,x);
    for (unsigned j=v->n-1;j>i;--j) v->data[j]=v->data[j-1];
    v->data[i]=x;
    return v->data+i;
}
static @* gcpp_erase$(struct gcpp_vec$* v,@* first,@* last,int single) {
    if (!single && first==last) return first;
    unsigned i=(unsigned)(first-v->data);
    unsigned j=single?i+1:(unsigned)(last-v->data);
    if (i>j || j>v->n) abort();
    unsigned n=v->n-j;
    for (unsigned k=0;k<n;++k) v->data[i+k]=v->data[j+k];
    v->n=i+n;
    return first;
}
)c");
            if (mask & (AllOf|AnyOf|NoneOf|CountIf|FindIf|RemoveIf))
                instantiate(t,"typedef _Bool (*gcpp_pred$)(@);\n");
            if (mask & AllOf) instantiate(t,"static int gcpp_all$(@* p,@* e,gcpp_pred$ f){while(p!=e){if(!f(*p))return 0;++p;}return 1;}\n");
            if (mask & AnyOf) instantiate(t,"static int gcpp_any$(@* p,@* e,gcpp_pred$ f){while(p!=e){if(f(*p))return 1;++p;}return 0;}\n");
            if (mask & NoneOf) instantiate(t,"static int gcpp_none$(@* p,@* e,gcpp_pred$ f){while(p!=e){if(f(*p))return 0;++p;}return 1;}\n");
            if (mask & CountIf) instantiate(t,"static int gcpp_countif$(@* p,@* e,gcpp_pred$ f){int n=0;while(p!=e){if(f(*p))++n;++p;}return n;}\n");
            if (mask & FindIf) instantiate(t,"static @* gcpp_findif$(@* p,@* e,gcpp_pred$ f){while(p!=e && !f(*p))++p;return p;}\n");
            if (mask & RemoveIf) instantiate(t,"static @* gcpp_removeif$(@* p,@* e,gcpp_pred$ f){@* d=p;while(p!=e){if(!f(*p)){*d=*p;++d;}++p;}return d;}\n");
            if (mask & Remove) instantiate(t,"static @* gcpp_remove$(@* p,@* e,@x){@* d=p;while(p!=e){if(*p!=x){*d=*p;++d;}++p;}return d;}\n");
            if (mask & Unique) instantiate(t,R"c(
static @* gcpp_unique$(@* p,@* e) {
    if (p==e) return p;
    @* d=p;
    ++p;
    while (p!=e) {
        if (*p!=*d) { ++d; *d=*p; }
        ++p;
    }
    return d+1;
}
)c");
            if (mask & Checked) instantiate(t,R"c(
static @* gcpp_at$(@* p,unsigned n,long long index) {
    if (index<0 || index>=n) abort();
    return p+index;
}
)c");
            if (mask & Sort) instantiate(t,R"c(
typedef _Bool (*gcpp_cmp$)(@,@);
static int gcpp_less$(@a,@b,gcpp_cmp$ cmp) {
    if (cmp) return cmp(a,b);
    return a<b;
}
static void gcpp_sift$(@* p,long long root,long long n,gcpp_cmp$ cmp) {
    while (2*root+1<n) {
        long long child=2*root+1;
        if (child+1<n && gcpp_less$(p[child],p[child+1],cmp)) ++child;
        if (!gcpp_less$(p[root],p[child],cmp)) break;
        @x=p[root]; p[root]=p[child]; p[child]=x; root=child;
    }
}
static void gcpp_sort$(@* p,@* last,gcpp_cmp$ cmp) {
    if (p==last) return;
    long long n=last-p;
    for (long long i=n/2;i>0;--i) gcpp_sift$(p,i-1,n,cmp);
    while (n>1) {
        --n;
        @x=p[0]; p[0]=p[n]; p[n]=x;
        gcpp_sift$(p,0,n,cmp);
    }
}
)c");
            if (mask & Count) instantiate(t,"static int gcpp_count$(@* p,@* e,@x){int n=0;while(p!=e){if(*p==x)++n;++p;}return n;}\n");
            if (mask & (Lower|Search)) instantiate(t,R"c(
static @* gcpp_lower$(@* p,@* e,@x) {
    while (p!=e) {
        @* m=p+(e-p)/2;
        if (*m<x) p=m+1; else e=m;
    }
    return p;
}
)c");
            if (mask & Upper) instantiate(t,R"c(
static @* gcpp_upper$(@* p,@* e,@x) {
    while (p!=e) {
        @* m=p+(e-p)/2;
        if (x<*m) e=m; else p=m+1;
    }
    return p;
}
)c");
            if (mask & Search) instantiate(t,"static int gcpp_search$(@* p,@* e,@x){p=gcpp_lower$(p,e,x);return p!=e && !(x<*p);}\n");
            if (mask & MinIt) instantiate(t,"static @* gcpp_minit$(@* p,@* e){@* r=p;while(p!=e){if(*p<*r)r=p;++p;}return r;}\n");
            if (mask & MaxIt) instantiate(t,"static @* gcpp_maxit$(@* p,@* e){@* r=p;while(p!=e){if(*r<*p)r=p;++p;}return r;}\n");
            if (mask & Transform) instantiate(t,"typedef @(*gcpp_map$)(@);\nstatic @* gcpp_transform$(@* p,@* e,@* d,gcpp_map$ fn){while(p!=e){*d=fn(*p);++d;++p;}return d;}\n");
            if (mask & Reverse) instantiate(t,"static void gcpp_reverse$(@* p,@* e){while(p!=e){--e;if(p==e)break;@x=*p;*p=*e;*e=x;++p;}}\n");
            if (mask & Fill) instantiate(t,"static void gcpp_fill$(@* p,@* e,@x){while(p!=e){*p=x;++p;}}\n");
            if (mask & Iota) instantiate(t,"static void gcpp_iota$(@* p,@* e,@x){while(p!=e){*p=x;++p;++x;}}\n");
            if (mask & Find) instantiate(t,"static @* gcpp_find$(@* p,@* e,@x){while(p!=e && *p!=x)++p;return p;}\n");
            if (mask & Copy) instantiate(t,"static @* gcpp_copy$(@* p,@* e,@* d){while(p!=e){*d=*p;++d;++p;}return d;}\n");
            if (mask & Minimum) instantiate(t,"static @gcpp_min$(@a,@b){return b<a?b:a;}\n");
            if (mask & Maximum) instantiate(t,"static @gcpp_max$(@a,@b){return a<b?b:a;}\n");
            if (mask & Swap) instantiate(t,"static void gcpp_swap$(@* a,@* b){@x=*a;*a=*b;*b=x;}\n");
            for (unsigned u=Int;u<=Double;++u) if (sums[t]&(1u<<u)) {
                text("static "); typeText(u); text("gcpp_sum"); ch(typeCode(t)); ch(typeCode(u));
                instantiate(t,"(@* p,@* e,"); typeText(u);
                text("x){while(p!=e){x+=*p;++p;}return x;}\n");
            }
        }
    }
