#pragma once
#include "gabor.cuh"
#include <cufft.h>
#include <memory>
#include <string>
namespace gx {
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
// Full: all angles. Axial: only 6 obliques per scale. Mirror: 3 stored, 6 evaluated.
// Real: odd sizes only. With the origin at the centre the DFT is real by Hermitian symmetry.
enum Route { Full, Axial, Mirror, Real, Packed, PackedReal };
static __global__ void embed(const float2 *f, float2 *g, int W, int H, int w, int h) {
    int t = blockIdx.x * 256 + threadIdx.x, d = blockIdx.y;
    if (t >= w * h)
        return;
    int x = (w - 1) / 2 - t % w, y = (h - 1) / 2 - t / w;
    if (x < 0)
        x += W;
    if (y < 0)
        y += H;
    g[(d * H + y) * W + x] = f[d * h * w + t];
}
static __global__ void pack(const uint8_t *p, float2 *a, int W, int H, int pitch, int rows) {
    int t = blockIdx.x * 256 + threadIdx.x;
    if (t < W * H)
        a[t] = {t % W < pitch && t / W < rows ? float(p[t / W * pitch + t % W]) : 0.f, 0};
}
static __global__ void onlyReal(float2 *f, float *g, int n) {
    int t = blockIdx.x * 256 + threadIdx.x;
    if (t < n)
        g[t] = f[t].x;
}
__device__ inline float2 mul(float2 a, float2 b) { return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
template <Route kind>
__global__ void product(const float2 *a, const float2 *f, const float *r, float2 *out, int W, int P) {
    int t = blockIdx.x * 256 + threadIdx.x, d = blockIdx.y;
    if (t >= P)
        return;
    float2 v = a[t];
    int i = d * P + t;
    if constexpr (kind == Full || kind == Axial)
        out[i] = mul(v, f[i]);
    else if constexpr (kind >= Packed) {
        // Five stored angles (0..4) give the eight complex outputs of one scale.
        int u = d % 5, base = d / 5 * 8, q = (base + u) * P + t;
        if constexpr (kind == Packed)
            out[q] = mul(v, f[i]);
        else
            out[q] = {v.x * r[i], v.y * r[i]};
        if (u > 0 && u < 4) {
            int x = t % W, j = x ? i - x + (W - x) : i, b = (base + 8 - u) * P + t;
            if constexpr (kind == Packed) {
                auto z = f[j];
                out[b] = mul(v, {z.x, -z.y});
            } else
                out[b] = {v.x * r[j], v.y * r[j]};
        }
    } else {
        int x = t % W, j = x ? i - x + (W - x) : i;
        int q = (d / 3 * 6 + d % 3) * P + t;
        if constexpr (kind == Mirror) {
            out[q] = mul(v, f[i]);
            auto z = f[j];
            out[q + 3 * P] = mul(v, {z.x, -z.y});
        } else {
            float u = r[i], b = r[j];
            out[q] = {v.x * u, v.y * u};
            out[q + 3 * P] = {v.x * b, v.y * b};
        }
    }
}
template <Route kind>
__global__ void extract(const float2 *a, float *m, float2 *sign, int W, int P, Config c) {
    int t = blockIdx.x * 256 + threadIdx.x, d = blockIdx.y;
    if (t >= c.w * c.h)
        return;
    int i = d, off = (c.kh - 1) / 2;
    if constexpr (kind == Axial)
        i = d / 6 * 8 + 1 + d % 6 + (d % 6 >= 3);
    if constexpr (kind >= Packed) {
        if (d % 8 > 4)
            off = c.kh / 2;
    } else if constexpr (kind >= Mirror) {
        i = d / 6 * 8 + (d % 6 < 3 ? 1 + d % 6 : 7 - d % 3);
        // For even heights the two mirrored filters use complementary integer origins.
        if (d % 6 >= 3)
            off = c.kh / 2;
    }
    float2 z = a[d * P + (t / c.w + off) * W + t % c.w + (c.kw - 1) / 2];
    float scale = 1.f / P;
    emit(m, sign, i * c.w * c.h + t, {z.x * scale, z.y * scale});
}
struct Frequency {
    Config c;
    Route route;
    int W, H, P, stored, batch;
    Memory<float2> input, spectra, output;
    Memory<float> real;
    Transform forward, inverse;
    std::unique_ptr<Axes> axis;
    size_t bytes, work, peakSetup;
    Frequency(Config c, Route mode, int width = 0, int height = 0) : c(c), route(mode) {
        c.validate();
        bool scalar = mode == Real || mode == PackedReal;
        if (scalar && (!(c.kw & 1) || !(c.kh & 1)))
            throw std::invalid_argument("real spectrum requires odd dimensions");
        W = width ? width : smooth(c.w + c.kw - 1);
        H = height ? height : smooth(c.h + c.kh - 1);
        batch = c.s * (mode == Full || mode >= Packed ? 8 : 6);
        stored = mode >= Packed ? 5 * c.s : mode >= Mirror ? 3 * c.s : batch;
        if (W < c.w + c.kw - 1 || H < c.h + c.kh - 1 || size_t(W) * H > (INT_MAX - 256) / size_t(batch))
            throw std::length_error("FFT workspace index");
        P = W * H;
        if (mode != Full && mode < Packed)
            axis.reset(new Axes(c));
        input.alloc(P);
        output.alloc(size_t(P) * batch);
        forward.create(H, W, 1);
        inverse.create(H, W, batch);
        int n = stored * P;
        if (scalar)
            real.alloc(n);
        else
            spectra.alloc(n);
        bytes = (size_t(batch) + 1) * P * 8 + size_t(n) * (scalar ? 4 : 8) +
                (axis ? (std::max(1, (c.kw / 2 + c.kh / 2) * c.s) * 16 + 8 * c.s) : 0);
        work = forward.work + inverse.work;
        std::vector<float2> f(c.area() * stored);
        for (int d = 0; d < stored; d++) {
            int ch = mode >= Packed  ? d / 5 * 8 + d % 5
                     : mode == Full  ? d
                     : mode == Axial ? d / 6 * 8 + 1 + d % 6 + (d % 6 >= 3)
                                     : d / 3 * 8 + 1 + d % 3;
            for (int y = 0; y < c.kh; y++)
                for (int x = 0; x < c.kw; x++) {
                    auto g = kernel(c, ch, x, y);
                    f[(size_t(d) * c.kh + y) * c.kw + x] = {float(g.x), float(g.y)};
                }
        }
        Memory<float2> weights;
        weights.upload(f);
        float2 *buf = scalar ? output.p : spectra.p;
        ck(cudaMemset(buf, 0, size_t(n) * 8));
        embed<<<dim3((c.area() + 255) / 256, stored), 256>>>(weights.p, buf, W, H, c.kw, c.kh);
        Transform temp;
        if (stored != batch)
            temp.create(H, W, stored);
        fc(cufftExecC2C(stored == batch ? inverse.h : temp.h, buf, buf, CUFFT_FORWARD));
        if (scalar)
            onlyReal<<<(n + 255) / 256, 256>>>(buf, real.p, n);
        ck(cudaDeviceSynchronize());
        peakSetup = bytes + work + temp.work + f.size() * 8;
    }
    template <Route mode> void eval(const uint8_t *p, float *m, float2 *sign) const {
        pack<<<(P + 255) / 256, 256>>>(p, input.p, W, H, c.w + c.kw - 1, c.h + c.kh - 1);
        fc(cufftExecC2C(forward.h, input.p, input.p, CUFFT_FORWARD));
        product<mode><<<dim3((P + 255) / 256, stored), 256>>>(input.p, spectra.p, real.p, output.p, W, P);
        fc(cufftExecC2C(inverse.h, output.p, output.p, CUFFT_INVERSE));
        extract<mode><<<dim3((c.pixels() + 255) / 256, batch), 256>>>(output.p, m, sign, W, P, c);
        if (axis)
            axis->run(p, m, sign);
        ck(cudaGetLastError());
    }
    void filter(const uint8_t *p, float *m, float2 *sign = nullptr) const {
        switch (route) {
        case Full:
            eval<Full>(p, m, sign);
            break;
        case Axial:
            eval<Axial>(p, m, sign);
            break;
        case Mirror:
            eval<Mirror>(p, m, sign);
            break;
        case Packed:
            eval<Packed>(p, m, sign);
            break;
        case PackedReal:
            eval<PackedReal>(p, m, sign);
            break;
        case Real:
            eval<Real>(p, m, sign);
            break;
        }
    }
};
} // namespace gx
