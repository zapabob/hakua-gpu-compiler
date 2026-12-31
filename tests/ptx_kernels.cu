__global__ void ordered_ranges(const float* a, const float* b, float* out, int* blocks) {
    int i=threadIdx.x;
    out[i]=std::min(a[i],b[i]);
    out[i+4]=std::max(a[i],b[i]);
    out[i+8]=std::clamp(a[i],-1.0f,1.0f);
    blocks[i]=std::min(8,std::max(1,(i*16384+4095)/4096));
}

__global__ void optional_barrier(int* out, const int* first, const int* second) {
    __shared__ int tile[64];
    unsigned lane=threadIdx.x;
    tile[lane]=lane+1;
    if (first!=nullptr || nullptr!=second) {
        __syncthreads();
        out[lane]=tile[63-lane];
    } else {
        __syncthreads();
        out[lane]=tile[(lane+32)%64];
    }
}

__global__ void shared_choice(int* out, const int* src=nullptr, int add=0) {
    __shared__ int choice;
    if (threadIdx.x==0) {
        choice=blockIdx.x;
        if (nullptr!=src) choice+=src[blockIdx.x];
        if (src==nullptr) choice+=17;
        choice+=add;
    }
    __syncthreads();
    out[blockIdx.x*blockDim.x+threadIdx.x]=choice;
}
void default_choice(int* out) {
    shared_choice<<<2,32>>>(out);
}

__global__ void vector_moves(const float4* x, float4* out, int4* signed_words, uint4* masks) {
    unsigned i=threadIdx.x;
    float4 v=x[i];
    const float4 saved=v;
    v=make_float4(v.w,v.z,v.y,v.x);
    out[i]=v;
    out[i+8]=saved;
    signed_words[i]=make_int4(-1,i,0,-2);
    masks[i]=make_uint4(0xffffffffu,0x80000000u,i,1);
}

__device__ __forceinline__ void pause_step(volatile int* slot, unsigned delay) {
    if (*slot>=3) return;
    __nanosleep(delay);
    *slot+=1;
}

__device__ void bounded_poll(volatile int* slot) {
    int attempts=0;
    while (attempts<5) {
        pause_step(slot,100u);
        attempts+=1;
    }
    if (*slot!=3) return;
    *slot+=7;
}

__global__ void test_void_calls(volatile int* out) {
    unsigned i=threadIdx.x;
    volatile int* slot=out+i;
    *slot=i;
    bounded_poll(slot);
    *slot+=1;
}

__device__ int read_signal(int const volatile* signal) {
    return *signal;
}

__global__ void publish_values(volatile int* out) {
    unsigned i=threadIdx.x;
    int volatile* slot=out+i;
    *slot=i+3;
    __threadfence_block();
    int value=read_signal(slot);
    *slot+=7;
    __threadfence();
    out[i+32]=value+*(const volatile int*)slot;
    __threadfence_system();
}

__global__ void bit_views(unsigned* words, unsigned long long* pairs) {
    unsigned i=threadIdx.x;
    float x=__uint_as_float(words[i]);
    words[i+7]=__float_as_uint(__int_as_float(__float_as_int(x)));
    pairs[i+7]=__double_as_longlong(__longlong_as_double(pairs[i]));
}

__global__ void block_votes(int* out) {
    __shared__ int values[96];
    unsigned i=threadIdx.x;
    unsigned base=blockIdx.x*128;
    values[i]=i+1;
    int votes=__syncthreads_count(i%3==0);
    out[base+i]=values[(i+32)%96]+votes;
    int any=__syncthreads_or(i==65 && blockIdx.x==0);
    int all=__syncthreads_and(i!=33 || blockIdx.x!=0);
    int negative=__syncthreads_count(-7);
    if (__syncthreads_or(i==95)) {
        if (i==0) {
            out[base+96]=any;
            out[base+97]=all;
            out[base+98]=negative;
        }
    }
}

__global__ void warp_votes(unsigned* out, unsigned mask) {
    unsigned lane=threadIdx.x;
    unsigned key=lane & 3u;
    unsigned long long wideKey=((unsigned long long)key << 32) | 7ull;
    out[lane]=__activemask();
    out[32+lane]=__ballot_sync(mask, lane & 1u);
    out[64+lane]=__any_sync(mask, lane==17);
    out[96+lane]=__all_sync(mask, lane<16);
    out[128+lane]=__match_any_sync(mask, key);
    out[160+lane]=__match_any_sync(mask, wideKey);
    out[192+lane]=__all_sync(mask, -1);
    out[224+lane]=__ballot_sync(mask, lane>=16);
}

#define WIDTH 64

__global__ void warp_rank(unsigned* out) {
    unsigned lane=threadIdx.x;
    unsigned group=__match_any_sync(0xffffffffu, lane & 3u);
    unsigned lower=(1u<<lane)-1u;
    unsigned bit=lane==0 ? 0u : 1u<<lane;
    unsigned long long high=((unsigned long long)bit)<<32;
    out[lane]=__ffs(group)-1;
    out[32+lane]=__popc(group & lower);
    out[64+lane]=__ffs(bit);
    out[96+lane]=__clz(bit);
    out[128+lane]=__brev(bit);
    out[160+lane]=__ffsll(high);
    out[192+lane]=__clzll(high);
    out[224+lane]=__popcll(high | lower) + (unsigned)__brevll(high);
}

__device__ float scale_add(float a, float b, float gain) {
    return a * gain + b;
}

extern "C" __global__ void saxpy(const float* x, const float* y, float* out, float gain, int n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = scale_add(x[i], y[i], gain);
}

__global__ void reverse_blocks(const int* input, int* output) {
    __shared__ int tile[WIDTH];
    unsigned lane = threadIdx.x;
    int i = blockIdx.x * WIDTH + lane;
    tile[lane] = input[i];
    __syncthreads();
    output[i] = tile[WIDTH - 1 - lane];
}

__global__ void coordinates(unsigned* output) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned width = gridDim.x * blockDim.x;
    output[y * width + x] = y * 100 + x + __CUDA_ARCH__;
}

__global__ void stride(float* out, const float* input, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        if (input[i] < 0.0f) out[i] = -input[i];
        else out[i] = input[i] + 1.5f;
    }
}

void launch(const float* x, const float* y, float* out, float gain, int n) {
    saxpy<<<std::max(1, (n + WIDTH - 1) / WIDTH), WIDTH>>>(x, y, out, gain, n);
}

__global__ void dynamic_reverse(const int* input, int* output) {
    extern __shared__ int tile[];
    extern __shared__ int alias[];
    unsigned lane = threadIdx.x;
    unsigned i = blockIdx.x * blockDim.x + lane;
    tile[lane] = input[i];
    __syncthreads();
    output[i] = alias[blockDim.x - 1 - lane];
}

void reverse_async(int* output, const int* input, int n, int width, cudaStream_t stream) {
    dynamic_reverse<<<n / width, width, width * sizeof(int), stream>>>(input, output);
}

void round_trip(int* data, int* scratch, int bytes) {
    dynamic_reverse<<<4, WIDTH, bytes>>>(data, scratch);
    reverse_blocks<<<4, WIDTH>>>(scratch, data);
}

void plane(unsigned* output, int width) {
    const dim3 block(width, 4);
    dim3 grid((16 + block.x - 1) / block.x, 16 / block.y);
    coordinates<<<grid, block>>>(output);
}

__global__ void volume(unsigned* output) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned z = blockIdx.z * blockDim.z + threadIdx.z;
    unsigned width = gridDim.x * blockDim.x;
    unsigned height = gridDim.y * blockDim.y;
    output[(z * height + y) * width + x] = z * 10000 + y * 100 + x;
}

void cube(unsigned* output, dim3 grid) {
    volume<<<grid, dim3(4, 4, 2)>>>(output);
}

__global__ void large_tile(int* out, int words) {
    __shared__ int fixed[64];
    extern __shared__ int tile[];
    int lane = threadIdx.x;
    fixed[lane] = lane + 10;
    tile[words - 64 + lane] = lane * 3;
    __syncthreads();
    out[lane] = fixed[63 - lane] + tile[words - 1 - lane];
}

void large(int* out, int words) {
    large_tile<<<1, 64, 65536>>>(out, words);
}

__device__ __forceinline__ float clamp_product(float v) {
    return fmaxf(-12.0f, fminf(37.0f, fmaf(v, 2.0f, 1.0f)));
}
__global__ void warp_pairs(const float* input, float* output) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float peer = __shfl_xor_sync(0xffffffffu, input[i], 1, 16);
    float distant = __shfl_xor_sync(0xffffffffu, input[i], 16);
    output[i] = clamp_product(peer) + distant;
}

__global__ void reverse64(double* out, double offset) {
    extern __shared__ double work[];
    int i=threadIdx.x;
    work[i]=offset+i;
    __syncthreads();
    out[i]=work[63-i];
}

void reverse_double(double* out, double offset) {
    reverse64<<<1,64,64*sizeof(double)>>>(out,offset);
}

__global__ void conditional_local(double* output, const float* absent) {
    int i=threadIdx.x;
    double values[4]={i+0.5, i+1.5};
    float parts[2];
    parts[0]=__fsub_rn(3.0f,1.0f);
    parts[1]=__fdiv_rn(8.0f,2.0f);
    float extra=__fmaf_rn(parts[0],parts[1],__fmul_rn(2.0f,1.0f));
    values[3]=__fadd_rn(extra,0.5f);
    output[i]=i<64 ? (i==0 ? extra : values[i & 3]) : absent[i];
}

__device__ float pointer_load(const float* values, int i) {
    return values[i];
}

__device__ __forceinline__ float pointer_exchange(float* values, int i) {
    float v=pointer_load(values,i);
    values[i]=v+2.0f;
    if (i==0) return 1.0f;
    return v;
}

__global__ void pointer_spaces(float* output) {
    __shared__ float tile[64];
    int i=threadIdx.x;
    float values[2]={3.0f,7.0f};
    float v=pointer_exchange(values,1);
    tile[i]=v+i;
    __syncthreads();
    float previous=pointer_exchange(tile,i);
    __syncthreads();
    output[i]=pointer_load(tile,63-i)+previous+values[1];
    float before=pointer_exchange(output,i);
    output[i]=output[i]+before;
}

__global__ void subgroup_exchange(double* output) {
    int i=threadIdx.x;
    double x=(i+1)*1.00000000023283064365386962890625;
    double left=__shfl_up_sync(0xffffffffu,x,1,8);
    double right=__shfl_down_sync(0xffffffffu,x,1,8);
    double selected=__shfl_sync(0xffffffffu,x,3,8);
    double partner=__shfl_xor_sync(0xffffffffu,x,2,8);
    output[i]=left+right*128.0+selected*16384.0+partner*2097152.0;
}

__global__ void tickets(unsigned* out, float* sum, double* total) {
    __shared__ unsigned issued[1];
    if (threadIdx.x==0) issued[0]=0u;
    __syncthreads();
    unsigned slot=atomicAdd(&issued[0],1u);
    atomicAdd(out+slot,1u);
    atomicAdd(sum,0.5f);
    atomicAdd(total,0.25);
    __syncthreads();
    if (threadIdx.x==0) atomicAdd(&out[64],issued[0]);
}

__global__ void atomic_values(int* data) {
    int a=atomicExch(data,7);
    int b=atomicCAS(&data[0],7,-8);
    int c=atomicCAS(data,99,11);
    int d=atomicMin(data,-12);
    int e=atomicMax(data,15);
    int f=atomicSub(data,2);
    int g=atomicAnd(data,7);
    int h=atomicOr(data,8);
    int j=atomicXor(data,1);
    data[1]=a;
    data[2]=b;
    data[3]=c;
    data[4]=d;
    data[5]=e;
    data[6]=f;
    data[7]=g;
    data[8]=h;
    data[9]=j;
    data[10]=min(d,max(c,e));
}

__device__ unsigned long long reserve_ticket(unsigned long long* p) {
    return atomicAdd(p,1ull);
}
__device__ __forceinline__ uint64_t forward_ticket(uint64_t* p) {
    return reserve_ticket(p);
}
__global__ void wide_tickets(uint64_t* out, unsigned long long* count) {
    __shared__ unsigned long long total[1];
    if (threadIdx.x==0) total[0]=0xffffffffull;
    __syncthreads();
    const uint64_t old=forward_ticket(total);
    const uint64_t ticket=forward_ticket(count);
    out[ticket-0xffffffffull]=old;
    __syncthreads();
    if (threadIdx.x==0) out[64]=total[0];
}
__global__ void wide_values(uint64_t* out, long long* s) {
    out[1]=atomicCAS(out,0x10000003full,0x8000000000000000ull);
    out[2]=atomicMax(out,1ull);
    out[3]=atomicMin(out,5ull);
    out[4]=atomicOr(out,1ull<<48);
    out[5]=atomicAnd(out,0x1000000000001ull);
    out[6]=atomicXor(out,1ull);
    out[7]=atomicExch(out,0ull);
    s[1]=atomicMin(s,-4294967297ll);
    s[2]=atomicMax(s,4294967296ll);
}
