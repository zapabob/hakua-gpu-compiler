template<int N>
__global__ void choose(int* out, int64_t a, size_t b) {
    if (a < 0 && (b >> 32) == 7) out[0] = N;
}
void host(int* out) {
    choose<4><<<1,1>>>(out,0,0);
    choose<8><<<1,1>>>(out,0,0);
}
