#pragma once
#include "frequency.cuh"
// Fixed 31x31 bank. Mixed channels use four inverse transforms per packed
// filter. A retained bank stores six packed spectra and reuses the same scratch
// across images. Otherwise every filter is transformed on each run.
namespace gx {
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

enum RouteId { Plain, Mixed, Retained };
static __global__ void unpack(const float2 *a, const float2 *f, float2 *v, int W, int P) {
    int t = blockIdx.x * 256 + threadIdx.x;
    if (t >= P)
        return;
    int x = t % W, i = blockIdx.y * P + t, j = x ? i - x + (W - x) : i;
    auto b = f[i], r = f[j], z = a[t];
#pragma unroll
    for (int k = 0; k < 2; k++) {

        float u = k ? b.y : b.x, s = k ? r.y : r.x;

        int offset = blockIdx.y * 4 + k * 2;
        v[offset * P + t] = {u * z.x, u * z.y};
        v[(offset + 1) * P + t] = {s * z.x, s * z.y};
    }
}
static __global__ void scatter(const float2 *v, float *m, int W, int P, int first, Config c) {
    int t = blockIdx.x * 256 + threadIdx.x, id = blockIdx.y;
    if (t >= c.w * c.h)
        return;
    int d = first * 2 + id / 2;
    int theta = d % 3 + 1;

    int ch = d / 3 * 8 + (id % 2 ? 8 - theta : theta);
    float2 z = v[id * P + (t / c.w + c.kh / 2) * W + t % c.w + c.kw / 2];
    float norm = 1.f / P;
    emit(m, nullptr, ch * c.w * c.h + t, {norm * z.x, norm * z.y});
}
struct Compact {
    Config c;
    int W, H, P, groups, slices, outputs, nf, ni;
    RouteId route;
    Memory<float2> input, bank, out, coeff;
    Transform image, forward, inverse;
    std::unique_ptr<Axes> axis;

    Compact(Config c, int W, int H, RouteId r, int count) : c(c), W(W), H(H), P(0), slices(count), route(r) {
        c.validate();
        if (c.s != 4 || c.kh != 31 || c.kw != 31 || W < c.w + 30 || H < c.h + 30 ||
            size_t(W) * H > INT_MAX / 32)
            throw std::invalid_argument("compact shape");

        P = W * H;
        nf = r == Plain ? 32 : 6;
        ni = r == Plain ? 32 : 24;
        if (count < 1 || nf % count)
            throw std::invalid_argument("group");
        groups = nf / count;
        outputs = count * (r == Plain ? 1 : 4);
        input.alloc(P);
        out.alloc(outputs * P);
        image.create(H, W, 1);
        if (outputs != 1)
            inverse.create(H, W, outputs);
        if (r != Plain) {
            bank.alloc((r == Retained ? nf : slices) * P);
            if (slices != 1)
                forward.create(H, W, slices);
            axis.reset(new Axes(c));
        }
        int stored = r == Plain ? 32 : 12;
        std::vector<float2> a(stored * c.area());
        for (int d = 0; d < stored; d++) {
            int ch = r == Plain ? d : d / 3 * 8 + 1 + d % 3;
            // Store each group's two halves in the order expected by combine().
            int j = r == Plain ? d : d / (2 * slices) * 2 * slices + d % 2 * slices + (d % (2 * slices)) / 2;
            for (int y = 0; y < c.kh; y++)
                for (int x = 0; x < c.kw; x++) {
                    auto v = kernel(c, ch, x, y);
                    a[(size_t(j) * c.kh + y) * c.kw + x] = {float(v.x), float(v.y)};
                }
        }
        coeff.upload(a);
        if (route == Retained) {
            for (int g = 0; g < groups; ++g)
                transform(g * slices, bank.p + g * slices * P);
        }
    }
    void transform(int first, float2 *buf) {
        auto fwd = slices == 1 ? image.h : (route == Plain ? inverse.h : forward.h);
        dim3 grid((c.area() + 255) / 256, slices);
        ck(cudaMemsetAsync(buf, 0, size_t(P) * slices * sizeof(float2)));
        if (route == Plain)
            embed<<<grid, 256>>>(coeff.p + first * c.area(), buf, W, H, 31, 31);
        else
            combine<<<grid, 256>>>(coeff.p + first * c.area() * 2, buf, W, H, 31, 31);
        ck(cudaGetLastError());
        fc(cufftExecC2C(fwd, buf, buf, CUFFT_FORWARD));
    }
    void run(const uint8_t *p, float *q) {
        pack<<<(P + 255) / 256, 256>>>(p, input.p, W, H, c.w + 30, c.h + 30);
        fc(cufftExecC2C(image.h, input.p, input.p, CUFFT_FORWARD));
        auto *buf = route == Plain ? out.p : bank.p;
        auto inv = outputs == 1 ? image.h : inverse.h;
        dim3 b((P + 255) / 256, slices), d((c.pixels() + 255) / 256, outputs);
        for (int g = 0; g < groups; g++) {
            int first = g * slices;
            if (route == Retained)
                buf = bank.p + first * P;
            else
                transform(first, buf);
            if (route == Plain)
                product<Full><<<b, 256>>>(input.p, buf, nullptr, out.p, W, P);
            else
                unpack<<<b, 256>>>(input.p, buf, out.p, W, P);
            fc(cufftExecC2C(inv, out.p, out.p, CUFFT_INVERSE));
            if (route == Plain)
                extract<Full><<<d, 256>>>(out.p, q + first * c.pixels(), nullptr, W, P, c);
            else
                scatter<<<d, 256>>>(out.p, q, W, P, first, c);
        }
        if (axis)
            axis->run(p, q);
        ck(cudaGetLastError());
    }
};
} // namespace small
} // namespace gx
