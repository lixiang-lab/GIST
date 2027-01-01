#pragma once
#include "prep.cuh"
#include "../image_plan.h"
#include "inverse.cuh"
#ifdef GIST_LTO
#include <cufftXt.h>
#include "FASTREAD.h"
#include "FASTWRITE.h"
#endif
namespace gx::sym {
// One warp updates the callback arguments in the execution stream. The bias
// depends on the current input, even when the plan survives across images.
__global__ void update(InvState *out, InvState src, const uint8_t *p) {
    int i = threadIdx.x;
    for (int b = i; b < offsetof(InvState, bias); b += 32)
        reinterpret_cast<unsigned char *>(out)[b] = reinterpret_cast<const unsigned char *>(&src)[b];
    if (i < 24)
        out->bias[i] = anchor(p) * src.bias[i];
}

inline __device__ int neg(int x, int w) { return x ? w - x : 0; }
inline __device__ float2 times(float2 z, float f) { return {z.x * f, z.y * f}; }
__global__ void packTile(const uint8_t *p, float2 *out, int W, int H, int pitch, int lines, int x0, int y0) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < W)
        for (int v = blockIdx.y; v < H; v += gridDim.y) {
            int x = x0 + u, y = y0 + v;
            float a = x < pitch && y < lines ? float(p[y * pitch + x]) - anchor(p) : 0.f;
            out[v * W + u] = {a, 0.f};
        }
}
struct Four {
    int a, b, c, d;
};
template <int V>
__global__ void mapChannels(const float2 *__restrict__ v, float *__restrict__ m, float2 *sig, int W, int P,
                            Four ids, Config c, const uint8_t *image, float4 gains, int x0, int y0, int valid,
                            float factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
    if (x >= valid)
        return;
    int off = (y + c.kh / 2) * W + x + c.kw / 2;
    const float origin = anchor(image);
    float2 z[V];
#pragma unroll
    for (int u = 0; u < V; u++)
        z[u] = v[(blockIdx.z * V + u) * P + off];
#pragma unroll
    for (int u = 0; u < V; u++) {
        int i = blockIdx.z * V + u;
        int ch = i == 0 ? ids.a : i == 1 ? ids.b : i == 2 ? ids.c : ids.d;
        float gain = i == 0 ? gains.x : i == 1 ? gains.y : i == 2 ? gains.z : gains.w;
        emit(m, sig, size_t(ch) * c.w * c.h + (y0 + y) * c.w + x0 + x,
             {z[u].x * factor + origin * gain, z[u].y * factor});
    }
}
// Two scales are the real and imaginary planes of a single transform.
// Each thread loads the image once, then forms the two angles at both scales.
template <int N>
__global__ void directions(const float2 *__restrict__ image, const float2 *__restrict__ bank,
                           float2 *__restrict__ temp, int W, int P) {
    int x = blockIdx.x * blockDim.x * N + threadIdx.x, y = blockIdx.y;
    float2 z[N], a[N], b[N];
#pragma unroll
    for (int i = 0; i < N; i++) {
        int u = x + i * blockDim.x;
        if (u < W) {
            z[i] = image[y * W + u];
            a[i] = bank[y * W + u];
            b[i] = bank[y * W + neg(u, W)];
        }
    }
#pragma unroll
    for (int i = 0; i < N; i++) {
        int u = x + i * blockDim.x;
        if (u < W) {
            int k = y * W + u;
            temp[k] = times(z[i], a[i].x);
            temp[k + P] = times(z[i], b[i].x);
            temp[k + 2 * P] = times(z[i], a[i].y);
            temp[k + 3 * P] = times(z[i], b[i].y);
        }
    }
}
// Transposition is valid only when BOTH frequency axes use the same sampling grid.
// F3(y,x) = F1(-x,-y) and F5(y,x) = F1(x,-y) in row/column bin order.
__global__ void diagonal(const float2 *__restrict__ image, const float2 *__restrict__ bank,
                         float2 *__restrict__ temp, int W, int P) {
    __shared__ float2 plus[32][33], minus[32][33];
    int tx = threadIdx.x, ty = threadIdx.y, x0 = blockIdx.x * 32, y0 = blockIdx.y * 32;
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int y = y0 + tx, x = x0 + ty + j;
        if (x < W && y < W) {
            int v = neg(y, W);
            plus[ty + j][tx] = bank[neg(x, W) * W + v];
            minus[ty + j][tx] = bank[x * W + v];
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int x = x0 + tx, y = y0 + ty + j;
        if (x < W && y < W) {
            int k = y * W + x;
            auto z = image[k], a = plus[tx][ty + j], b = minus[tx][ty + j];
            temp[k] = times(z, a.x);
            temp[k + P] = times(z, b.x);
            temp[k + 2 * P] = times(z, a.y);
            temp[k + 3 * P] = times(z, b.y);
        }
    }
}

// Rectangular and even kernels can have complex spectra. Mirroring the
// horizontal frequency and conjugating recovers the complementary channel.
__global__ void mirrorProduct(const float2 *image, const float2 *bank, float2 *out, int W, int P) {
    int k = blockIdx.x * 256 + threadIdx.x;
    if (k >= P)
        return;
    const int x = k % W;
    auto a = image[k], b = bank[k], d = bank[k - x + neg(x, W)];
    out[k] = {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
    out[k + P] = {a.x * d.x + a.y * d.y, a.y * d.x - a.x * d.y};
}
__global__ void mirrorStore(const float2 *v, float *m, float2 *sign, const uint8_t *image, Config c, int W,
                            int P, int x0, int y0, int w, int h, int ch, float gain) {
    int k = blockIdx.x * 256 + threadIdx.x;
    if (k >= w * h)
        return;
    int x = k % w, y = k / w;
    int d = blockIdx.y;
    // The paired filters have complementary integer origins for even heights.
    int offsetY = d ? c.kh / 2 : (c.kh - 1) / 2;
    float2 z = v[d * P + (y + offsetY) * W + x + (c.kw - 1) / 2];
    size_t plane = d ? ch + 8 - 2 * (ch % 8) : ch;
    emit(m, sign, (plane * c.h + y0 + y) * c.w + x0 + x,
         {z.x * (1.f / P) + anchor(image) * gain, z.y * (1.f / P)});
}
struct Bank {
    Config c;
    int W, H, P, nf;
    int x0 = 0, y0 = 0;
    // Only odd kernels on a centered grid have real spectra that can share a complex plane.
    bool tiled, packed, retain, ready = false;
    bool transpose;
    Memory<float2> taps, spectra, img, temp;
    std::vector<float> dc;
    Memory<InvState> info;
    int batch = 4;
    bool fused = false;
    Transform single, inverse;
    void configure(bool nano, int preferred, gist::Inverse policy) {
        if (!packed) {
            batch = 2;
            temp.alloc(2 * P);
            spectra.alloc(size_t(tiled || retain ? nf : 1) * P);
            inverse.create(H, W, 2);
            return;
        }
#ifdef GIST_LTO
        fused = nano && preferred > 4 && policy != gist::Inverse::Standard;
#endif
        batch = nano && !fused ? 4 : preferred;
        if (policy == gist::Inverse::Fused && !fused)
            throw std::invalid_argument("Fused inverse is unavailable for this build, device or shape");
        if (batch > 4) {
            try {
                // Commit all buffers and the handle together after successful planning.
                Memory<float2> buf(size_t(batch) * P), bank(size_t(nf) * P);
                Memory<InvState> state;
                Transform candidate;
#ifdef GIST_LTO
                if (fused) {
                    state.alloc(1);
                    void *ptr = state.p;
                    fc(cufftCreate(&candidate.h));
                    std::string shape = std::to_string(W) + "x" + std::to_string(H);
                    std::string load = "read" + shape, store = "write" + shape;
                    fc(cufftXtSetJITCallback(candidate.h, load.c_str(), FASTREAD_bin, sizeof(FASTREAD_bin),
                                             CUFFT_CB_LD_COMPLEX, &ptr));
                    fc(cufftXtSetJITCallback(candidate.h, store.c_str(), FASTWRITE_bin, sizeof(FASTWRITE_bin),
                                             CUFFT_CB_ST_COMPLEX, &ptr));
                    int dims[2] = {H, W};
                    fc(cufftMakePlanMany(candidate.h, 2, dims, nullptr, 1, P, nullptr, 1, P, CUFFT_C2C, batch,
                                         &candidate.work));
                    ck(cudaMemset(buf.p, 0, sizeof(float2) * P * batch));
                } else
#endif
                    candidate.create(H, W, batch);
                std::swap(info.p, state.p);
                std::swap(temp.p, buf.p);
                std::swap(spectra.p, bank.p);
                std::swap(inverse.h, candidate.h);
                inverse.work = candidate.work;
                return;
            } catch (const std::runtime_error &) {
                // Retry only at plan creation, before any image is submitted.
                auto status = cudaGetLastError();
                if (status != cudaSuccess && status != cudaErrorMemoryAllocation)
                    throw;
                if (policy == gist::Inverse::Fused)
                    throw;
                batch = 4;
                fused = false;
            }
        }
        temp.alloc(4 * P);
        spectra.alloc((tiled || retain ? nf : 1) * P);
        inverse.create(H, W, 4);
    }

    const int threads, directionThreads;
    Bank(Config cfg, int w, int h, gist::Profile device, bool reuse, gist::Inverse policy, int preferred)
        : c(cfg), W(w), H(h), tiled(W < c.w + c.kw - 1 || H < c.h + c.kh - 1),
          packed((c.kw & c.kh & 1) && c.s == 4 && H <= 65535), retain(reuse),
          transpose(packed && W == H && c.kw == c.kh), threads(device == gist::Profile::OrinNano ? 128 : 256),
          directionThreads(device == gist::Profile::OrinNano || c.w <= 1024 ? 128 : 256) {
        c.validate();
        if (W < c.kw || H < c.kh || size_t(W) * H > INT_MAX / 32)
            throw std::length_error("FFT workspace exceeds the grid index range");
        const bool tuned = packed && c.kw == 31 && c.kh == 31;
        if (policy == gist::Inverse::Fused && !tuned)
            throw std::invalid_argument("Fused inverse requires 31x31 filters and four scales");
        P = W * H;
        nf = packed ? (transpose ? 4 : 6) : 3 * c.s;
        img.alloc(P);
        single.create(H, W, 1);
        configure(device == gist::Profile::OrinNano, preferred, policy);
        dc.resize(8 * c.s);
        const int area = int(c.area());
        std::vector<float2> f(size_t(nf) * area * (packed ? 2 : 1));
        for (int j = 0; j < nf; ++j)
            for (int d = 0; d < (packed ? 2 : 1); ++d) {
                int ch = packed ? 8 * (2 * (j % 2) + d) + 1 + j / 2 : 8 * (j / 3) + 1 + j % 3;
                double sum = 0;
                auto *dst = f.data() + size_t(packed ? 2 * j + d : j) * area;
                for (int i = 0; i < area; ++i) {
                    auto t = kernel(c, ch, i % c.kw, i / c.kw);
                    dst[i] = {float(t.x), float(t.y)};
                    sum += t.x;
                }
                dc[ch] = dc[ch + 8 - 2 * (ch % 8)] = float(sum);
                if (transpose && ch % 8 == 1)
                    dc[ch + 2] = dc[ch + 4] = float(sum);
            }
        taps.upload(f);
    }
    void transform(int j, float2 *target) {
        ck(cudaMemsetAsync(target, 0, sizeof(float2) * P));
        const auto n = c.area();
        if (packed)
            small::combine<<<(n + 255) / 256, 256>>>(taps.p + 2 * j * n, target, W, H, c.kw, c.kh);
        else
            embed<<<(n + 255) / 256, 256>>>(taps.p + j * n, target, W, H, c.kw, c.kh);
        ck(cudaGetLastError());
        fc(cufftExecC2C(single.h, target, target, CUFFT_FORWARD));
    }
    void pairs(const uint8_t *p, float *q, float2 *sign) {
        int w = std::min(W - c.kw + 1, c.w - x0), h = std::min(H - c.kh + 1, c.h - y0);
        for (int j = 0; j < nf; ++j) {
            auto *f = spectra.p + ((tiled || retain) ? size_t(j) * P : 0);
            if (!tiled && !retain)
                transform(j, f);
            mirrorProduct<<<(P + 255) / 256, 256>>>(img.p, f, temp.p, W, P);
            fc(cufftExecC2C(inverse.h, temp.p, temp.p, CUFFT_INVERSE));
            int ch = 8 * (j / 3) + 1 + j % 3;
            mirrorStore<<<dim3((w * h + 255) / 256, 2), 256>>>(temp.p, q, sign, p, c, W, P, x0, y0, w, h, ch,
                                                               dc[ch]);
        }
    }
    void scatter(float2 *result, Four channels, const uint8_t *p, float *q, float2 *sign) {
        int w = std::min(W - c.kw + 1, c.w - x0), h = std::min(H - c.kh + 1, c.h - y0);
        const float4 gain{dc[channels.a], dc[channels.b], dc[channels.c], dc[channels.d]};
        const float scale = 1.f / P;
        // Four inverse transforms share their input anchor and normalization.
        auto launch = [&](auto fn, int planes) {
            fn<<<dim3((w + threads - 1) / threads, h, 4 / planes), threads>>>(result, q, sign, W, P, channels,
                                                                              c, p, gain, x0, y0, w, scale);
        };
        if (threads == 128)
            launch(mapChannels<4>, 4);
        else
            launch(mapChannels<2>, 2);
    }
    static Four ids(int base, int d) { return {base + d, base + 8 - d, base + 8 + d, base + 16 - d}; }
    void processTile(const uint8_t *p, float *q, float2 *sign) {
        const int group = batch / 4;
        for (int first = 0; first < 6; first += group) {
            InvState s{};
            Four channels[6];
            s.img = img.p;
            s.maps = q;
            s.sign = sign;
            s.width = c.w;
            s.vw = std::min(W - c.kw + 1, c.w - x0);
            s.vh = std::min(H - c.kh + 1, c.h - y0);
            for (int i = 0; i < group; i++) {
                // A square grid reuses spectra 0 and 1 by transposition.
                const int u = first + i, j = transpose ? (u < 4 ? u / 2 : u - 2) : u;
                const bool flip = transpose && u < 4 && (u & 1);
                auto *f = spectra.p + ((tiled || retain || batch > 4) ? j * P : 0);
                if (!tiled && !retain && batch == 4 && !flip)
                    transform(j, f);
                auto z = ids((j % 2) * 16, flip ? 3 : j / 2 + 1);
                channels[i] = z;
                if (fused) {
                    s.spec[i] = f;
                    s.diag |= unsigned(flip) << i;
                    int id[4] = {z.a, z.b, z.c, z.d};
                    for (int k = 0; k < 4; k++) {
                        s.to[4 * i + k] = (id[k] * c.h + y0) * c.w + x0;
                        s.bias[4 * i + k] = dc[id[k]];
                    }
                } else if (flip)
                    diagonal<<<dim3((W + 31) / 32, (W + 31) / 32), dim3(32, 8)>>>(img.p, f,
                                                                                  temp.p + 4 * i * P, W, P);
                else
                    directions<1>
                        <<<dim3((W + directionThreads - 1) / directionThreads, H), directionThreads>>>(
                            img.p, f, temp.p + 4 * i * P, W, P);
            }
            if (fused)
                update<<<1, 32>>>(info.p, s, p);
            fc(cufftExecC2C(inverse.h, temp.p, temp.p, CUFFT_INVERSE));
            if (!fused)
                for (int i = 0; i < group; i++)
                    scatter(temp.p + 4 * i * P, channels[i], p, q, sign);
        }
    }
    void filter(const uint8_t *p, float *q, float2 *sign = nullptr) {
        // Only filter spectra are invariant. Repack the current image and
        // update its DC correction for every invocation, including cache hits.
        if (!ready && (retain || tiled || batch > 4)) {
            for (int j = 0; j < nf; ++j)
                transform(j, spectra.p + size_t(j) * P);
            ready = retain;
        }
        int pitch = c.w + c.kw - 1, lines = c.h + c.kh - 1;
        for (y0 = 0; y0 < c.h; y0 += H - c.kh + 1)
            for (x0 = 0; x0 < c.w; x0 += W - c.kw + 1) {
                if (tiled)
                    packTile<<<dim3((W + 255) / 256, std::min(H, 65535)), 256>>>(p, img.p, W, H, pitch, lines,
                                                                                 x0, y0);
                else
                    pack<<<(P + 255) / 256, 256>>>(p, img.p, W, H, pitch, lines);
                fc(cufftExecC2C(single.h, img.p, img.p, CUFFT_FORWARD));
                if (packed)
                    processTile(p, q, sign);
                else
                    pairs(p, q, sign);
                ck(cudaGetLastError());
            }
    }
};
} // namespace gx::sym
