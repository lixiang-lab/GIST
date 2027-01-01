#pragma once
#include "gabor.cuh"
#include <cufft.h>
#include <memory>
#include <string>
namespace gx {
__device__ inline float anchor(const uint8_t *p) { return .5f * (int(p[0]) + int(p[1])); }

inline void fc(cufftResult e) {
    if (e == CUFFT_ALLOC_FAILED)
        throw AllocationError("cuFFT allocation failed");
    if (e != CUFFT_SUCCESS)
        throw std::runtime_error("cuFFT " + std::to_string(int(e)));
}
inline int smooth(int x) {
    for (; x < INT_MAX; ++x) {
        int n = x;
        for (int f : {2, 3, 5})
            while (n % f == 0)
                n /= f;
        if (n == 1)
            return x;
    }
    throw std::length_error("FFT extent");
}
struct Transform {
    cufftHandle h{};
    size_t work = 0;
    void create(int H, int W, int n) {
        int dims[] = {H, W};
        fc(cufftPlanMany(&h, 2, dims, nullptr, 1, W * H, nullptr, 1, W * H, CUFFT_C2C, n));
        fc(cufftGetSize(h, &work));
    }
    ~Transform() {
        if (h)
            cufftDestroy(h);
    }
};
static __global__ void pack(const uint8_t *p, float2 *a, int W, int H, int pitch, int rows) {
    int t = blockIdx.x * 256 + threadIdx.x;
    if (t < W * H)
        a[t] = {t % W < pitch && t / W < rows ? float(p[t / W * pitch + t % W]) - anchor(p) : 0.f, 0};
}
static __global__ void embed(const float2 *f, float2 *a, int W, int H, int kw, int kh) {
    int t = blockIdx.x * 256 + threadIdx.x;
    if (t >= kw * kh)
        return;
    int x = (kw - 1) / 2 - t % kw, y = (kh - 1) / 2 - t / kw;
    a[(y < 0 ? y + H : y) * W + (x < 0 ? x + W : x)] = f[t];
}
namespace small {
static __global__ void combine(const float2 *f, float2 *g, int W, int H, int kw, int kh) {
    int t = blockIdx.x * 256 + threadIdx.x, d = blockIdx.y;
    if (t >= kw * kh)
        return;
    int x = (kw - 1) / 2 - t % kw, y = (kh - 1) / 2 - t / kw;
    if (x < 0)
        x += W;
    if (y < 0)
        y += H;
    auto a = f[d * kw * kh + t], b = f[(d + gridDim.y) * kw * kh + t];
    g[(d * H + y) * W + x] = {a.x - b.y, a.y + b.x};
}

} // namespace small
} // namespace gx
