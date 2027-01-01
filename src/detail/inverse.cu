#include "inverse.cuh"
#ifdef READ_ONLY
template <unsigned W, unsigned H> __device__ __forceinline__ float2 loadFast(unsigned t, const InvState &s) {
    constexpr unsigned P = W * H;
    unsigned k = t % P, ch = t / P, y = k / W, x = k % W, nx = x ? W - x : 0;
    unsigned j = (ch & 1) ? y * W + nx : k;
    if constexpr (W == H) {
        if ((s.diag >> (ch >> 2)) & 1u)
            j = (ch & 1 ? x : nx) * W + (y ? W - y : 0);
    }
    float2 z = s.img[k], a = s.spec[ch >> 2][j];
    float gain = (ch & 2) ? a.y : a.x;
    return {z.x * gain, z.y * gain};
}
#define PLAN(w, h)                                                                                           \
    __device__ float2 read##w##x##h(void *, unsigned long long pos, void *info, void *) {                    \
        return loadFast<w, h>(unsigned(pos), *static_cast<const InvState *>(info));                          \
    }
#else
template <unsigned W, unsigned H>
__device__ __forceinline__ void saveFast(unsigned t, float2 v, const InvState &s) {
    constexpr unsigned P = W * H;
    const unsigned x = t % W - 15, y = (t / W) % H - 15, ch = t / P;
    if (x >= s.vw || y >= s.vh)
        return;
    const unsigned pos = s.to[ch] + y * s.width + x;
    float2 z = {v.x * (1.f / P) + s.bias[ch], v.y * (1.f / P)};
    s.maps[pos] = sqrtf(z.x * z.x + z.y * z.y);
    if (s.sign)
        s.sign[pos] = z;
}
#define PLAN(w, h)                                                                                           \
    __device__ void write##w##x##h(void *, unsigned long long pos, float2 v, void *info, void *) {           \
        saveFast<w, h>(unsigned(pos), v, *static_cast<const InvState *>(info));                              \
    }
#endif
// Only the six fixed Orin Nano grids use these callbacks.
PLAN(560, 560)
PLAN(1056, 560)
PLAN(1320, 392)
PLAN(1000, 392)
PLAN(1056, 720)
PLAN(1320, 512)
