#include <math.h>
#include <float.h>

int main(void) {
    float values[] = {-0.0f, -1.0f};
    int n = 0;
    if (!isfinite(values[n++]) || n != 1 || !isfinite(DBL_MAX)) return 1;
    if (isfinite(NAN) || isfinite(INFINITY) || isfinite(-INFINITY)) return 2;
    if (signbit(fabsf(values[0])) || fabsf(values[1]) != 1.0f) return 3;
    if (fminf(1.25f, 1.75f) != 1.25f || fmaxf(1.25f, 1.75f) != 1.75f) return 4;
    if (floorf(-1.5f) != -2.0f || ceilf(-1.5f) != -1.0f) return 5;
    if (!(nextafterf(1.0f, -INFINITY) < 1.0f)) return 6;
    if (fmax(-1.0, exp(0.0)) != 1.0) return 7;
    int m = 0;
    if (isfinite(values[m++]) && m == 1 && isfinite(DBL_MAX)) return 0;
    return 8;
}
