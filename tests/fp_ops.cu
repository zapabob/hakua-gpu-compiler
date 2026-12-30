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
