#ifndef _GPUCC_WIN64_MATH_H
#define _GPUCC_WIN64_MATH_H
#include <stddef.h>
double sqrt(double);
double fabs(double);
double pow(double, double);
double floor(double);
double ceil(double);
double exp(double);
double fmax(double, double);
float floorf(float);
float ceilf(float);
float fmaxf(float, float);
float fminf(float, float);
float nextafterf(float, float);

// The Windows static CRT expects the compiler to supply these operations.
static inline float fabsf(float x) {
    union { float f; unsigned int bits; } u;
    u.f = x;
    u.bits &= 0x7fffffffu;
    return u.f;
}
static inline int gpucc_isfinite(double x) {
    union { double d; unsigned long long bits; } u;
    u.d = x;
    return ((u.bits >> 52) & 2047) != 2047;
}
#define isfinite(x) gpucc_isfinite(x)
static inline float gpucc_math_float(unsigned int bits) {
    union { float f; unsigned int bits; } u;
    u.bits = bits;
    return u.f;
}
#define INFINITY (gpucc_math_float(0x7f800000u))
#define NAN (gpucc_math_float(0x7fc00000u))
// The sign bit distinguishes negative zero as required by C99.
static inline int gpucc_signbit(double x) {
    union { double d; unsigned long long bits; } u;
    u.d = x;
    return (int)(u.bits >> 63);
}
#define signbit(x) gpucc_signbit(x)
#endif
