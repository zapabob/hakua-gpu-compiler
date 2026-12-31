constexpr int Lanes = 1 << 5;
constexpr int Offset = (Lanes * 3 - 1) / 3 + 1;
constexpr int Tag = (Lanes - 1) & (3 | 4);
__device__ int narrow_byte(uint16_t bits) {
    return bits + (int8_t)bits;
}
template<int N>
__global__ void choose(int* out, int64_t a, size_t b) {
    if (narrow_byte(65536 + 255) != 254 || narrow_byte(128) != 0) return;
    __shared__ int tile[Lanes * 2];
    int scratch[(Tag + 1) >> 1];
    scratch[3] = N;
    tile[63] = scratch[3];
    if (a < 0 && (b >> Offset) == Tag) out[0] = tile[63];
}
void host(int* out) {
    choose<4><<<1,1>>>(out,0,0);
    choose<8><<<1,1>>>(out,0,0);
}
