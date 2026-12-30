extern "C" __global__ void fp_ops(const float* a, const float* b, const float* c, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x=a[i];
    float y=b[i];
    float z=c[i];
    int j=7*i;
    out[j]=x+y;
    out[j+1]=x-y;
    out[j+2]=x*y;
    out[j+3]=x/y;
    out[j+4]=sqrtf(x);
    z+=x*y;
    out[j+5]=z;
    out[j+6]=fmaf(x,y,c[i]);
}

__device__ double fp_add(double a, double b) {
    return a+b;
}

extern "C" __global__ void fp_ops64(const double* a, const double* b, const double* c, double* out, double scale) {
    __shared__ double tile[128];
    extern __shared__ double scratch[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    tile[threadIdx.x]=a[i];
    scratch[threadIdx.x]=b[i];
    __syncthreads();
    double x=tile[threadIdx.x];
    double y=scratch[threadIdx.x];
    double z=c[i];
    int j=9*i;
    out[j]=fp_add(x,y);
    out[j+1]=x-y;
    out[j+2]=x*y;
    out[j+3]=x/y;
    out[j+4]=sqrt(x);
    z+=x*y;
    out[j+5]=z;
    out[j+6]=fma(x,y,c[i]);
    out[j+7]=(double)(float)x;
    out[j+8]=scale*(i+0.5);
}

extern "C" __global__ void fp_literals(double* out) {
    out[0]=4.9406564584124654e-324;
    out[1]=2.2250738585072014e-308;
    out[2]=1.7976931348623157e308;
    out[3]=1.00000000000000011102230246251565404236316680908203125;
    out[4]=1.00000000000000011102230246251565404236316680908203126;
    out[5]=1.000000059604644775390625f;
    out[6]=1.000000059604644775390626f;
    out[7]=-0.0;
    out[8]=0x1.000000000000180000p0;
    out[9]=0x1.0000010000000001p0f;
}
