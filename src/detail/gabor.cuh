#pragma once
#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <cstdint>
#include <climits>
#include <algorithm>
#include <limits>
namespace gx {
struct Config {
    int w, h, kw = 31, kh = 31, s = 4;
    float sigma = 6.28318530718f, gamma = .5f, lambda = 3.14159265359f;
    size_t pixels() const { return size_t(w) * h; }
    size_t area() const { return size_t(kw) * kh; }
    size_t pitch() const { return size_t(w) + kw - 1; }
    size_t padded() const { return pitch() * (size_t(h) + kh - 1); }
    size_t maps() const { return pixels() * 8 * s; }
    void validate() const {
        auto valid = [](float v) { return std::isfinite(v) && v > 0; };
        if (w < 1 || w > INT_MAX / 4 || h < 1 || h > 65535 * 64 || kw < 1 || kh < 1 || s < 1 || s > 12 ||
            !valid(sigma) || !valid(gamma) || !valid(lambda))
            throw std::invalid_argument("invalid Gabor or image dimensions");
        if (pitch() >= INT_MAX || size_t(h) + kh - 1 >= INT_MAX ||
            area() > SIZE_MAX / (sizeof(float2) * 8 * s) || pixels() > SIZE_MAX / (sizeof(float2) * 8 * s))
            throw std::overflow_error("Gabor extent");
    }
};
struct AllocationError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
inline void ck(cudaError_t e) {
    if (e == cudaErrorMemoryAllocation)
        throw AllocationError(cudaGetErrorString(e));
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> struct Memory {
    T *p = nullptr;
    Memory() = default;
    explicit Memory(size_t n) { alloc(n); }
    void alloc(size_t n) {
        if (p || !n || n > SIZE_MAX / sizeof(T))
            throw std::length_error("allocation");
        ck(cudaMalloc(&p, n * sizeof(T)));
    }
    void upload(const std::vector<T> &a) {
        alloc(a.size());
        ck(cudaMemcpy(p, a.data(), a.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Memory() {
        if (p)
            cudaFree(p);
    }
    Memory(const Memory &) = delete;
    Memory &operator=(const Memory &) = delete;
};
constexpr double pi = 3.14159265358979323846;
inline double2 kernel(Config c, int d, int x, int y) {
    double a = pi * (d % 8) / 8, xx = x - .5 * (c.kw - 1), yy = .5 * (c.kh - 1) - y;
    double u = xx * cos(a) + yy * sin(a), v = (yy * cos(a) - xx * sin(a)) * c.gamma;
    double g = exp(-.5 * (u * u + v * v) / (double(c.sigma) * c.sigma));
    double p = 2 * pi * u / (double(c.lambda) * (1 + d / 8));
    return {g * cos(p), g * sin(p)};
}
__device__ inline void emit(float *m, float2 *sign, size_t i, float2 a) {
    m[i] = sqrtf(a.x * a.x + a.y * a.y);
    if (sign)
        sign[i] = a;
}
// Any rectangle. Share coefficients and reverse the input row order for the second output.
// FP64 sums bound error on long rows. Every path removes an anchor value and restores
// anchor * sum(G). The imaginary DC term is exactly zero by central conjugacy.
static __global__ void widePair(const uint8_t *in, const float2 *f, float *m, float2 *sign, Config c,
                                const float *dc) {
    float anchor = c.w > 1 ? .5f * (in[0] + in[1]) : in[0];
    size_t t = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (t >= size_t(c.w) * c.h)
        return;
    int pair = blockIdx.z, dir = pair % 3 + 1, base = pair / 3 * 8;
    size_t pitch = size_t(c.w) + c.kw - 1;
    f += size_t(pair) * c.kw * c.kh;
    in += t / c.w * pitch + t % c.w;
    double ar = 0, ai = 0, br = 0, bi = 0;
    for (int j = 0; j < c.kh; j++) {
        for (int i = 0; i < c.kw; i++) {
            float2 z = f[size_t(j) * c.kw + i];
            double a = in[size_t(j) * pitch + i] - anchor, b = in[size_t(c.kh - 1 - j) * pitch + i] - anchor;
            ar += a * z.x;
            ai += a * z.y;
            br += b * z.x;
            bi -= b * z.y;
        }
    }
    emit(m, sign, size_t(base + dir) * c.w * c.h + t, {float(ar + anchor * dc[pair]), float(ai)});
    emit(m, sign, size_t(base + 8 - dir) * c.w * c.h + t, {float(br + anchor * dc[pair]), float(bi)});
}
__device__ inline float3 horizontal(const uint8_t *p, const float4 *fx, int w, float anchor) {
    float3 a{};
    for (int i = 0; i < w / 2; i++) {
        float u = p[i] - anchor, v = p[w - 1 - i] - anchor;
        auto z = fx[i];
        a.x += (u + v) * z.x;
        a.y += (u - v) * z.y;
        a.z += (u + v) * z.z;
    }
    if (w & 1) {
        a.x += p[w / 2] - anchor;
        a.z += p[w / 2] - anchor;
    }
    return a;
}
// Tall kernels do not fit the shared ring. Compute each horizontal response
// once into one scale of scratch and reuse it across all vertical positions.
static __global__ void rows(const uint8_t *in, const float4 *fx, float3 *tmp, Config c) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < c.w * (c.h + c.kh - 1))
        tmp[i] =
            horizontal(in + size_t(i / c.w) * (c.w + c.kw - 1) + i % c.w, fx, c.kw, .5f * (in[0] + in[1]));
}
template <bool cache>
__global__ void axes(const uint8_t *in, const float4 *coeff, float *m, float2 *sign, Config c,
                     const float *dc, const float3 *tmp, int scale) {
    float anchor = .5f * (in[0] + in[1]);
    int w = c.kw, h = c.kh, x = blockIdx.x * 32 + threadIdx.x, y0 = blockIdx.y * 64;
    if (x >= c.w)
        return;
    extern __shared__ float3 ring[];
    auto at = [&](int i) -> float3 & { return ring[(i < h ? i : i - h) * 32 + threadIdx.x]; };
    scale += blockIdx.z;
    auto fx = coeff + size_t(scale) * (w / 2 + h / 2), fy = fx + w / 2;
    int head = 0, n = min(c.h - y0, 64);
    for (int r = cache ? 1 - h : 0; r < n; r++) {
        if constexpr (cache) {
            at(head) = horizontal(in + size_t(y0 + r + h - 1) * (c.w + w - 1) + x, fx, w, anchor);
            if (++head == h)
                head = 0;
            if (r < 0)
                continue;
        }
        auto read = [&](int j) {
            if constexpr (cache)
                return at(head + j);
            else
                return tmp[(y0 + r + j) * c.w + x];
        };
        float2 a{}, b{};
        for (int j = 0; j < h / 2; j++) {
            auto u = read(j), v = read(h - 1 - j);
            auto z = fy[j];
            a.x += (u.x + v.x) * z.z;
            a.y += (u.y + v.y) * z.z;
            b.x += (u.z + v.z) * z.x;
            b.y += (v.z - u.z) * z.y;
        }
        if (h & 1) {
            auto u = read(h / 2);
            a.x += u.x;
            a.y += u.y;
            b.x += u.z;
        }
        a.x += anchor * dc[2 * scale];
        b.x += anchor * dc[2 * scale + 1];
        size_t idx = (size_t(scale) * 8 * c.h + y0 + r) * c.w + x;
        emit(m, sign, idx, a);
        emit(m, sign, idx + size_t(4) * c.w * c.h, b);
    }
}
static __global__ void mean16(const float *m, float *v, Config c) {
    int i = blockIdx.x % 16, x0 = i % 4 * c.w / 4, x1 = (i % 4 + 1) * c.w / 4, y0 = i / 4 * c.h / 4,
        y1 = (i / 4 + 1) * c.h / 4;
    float a = 0;
    int l = threadIdx.x;
    m += size_t(blockIdx.x / 16) * c.w * c.h;
    for (int y = y0 + threadIdx.y; y < y1; y += 8)
        for (int x = x0 + l; x < x1; x += 32)
            a += m[size_t(y) * c.w + x];
    for (int j = 16; j; j /= 2)
        a += __shfl_down_sync(0xffffffff, a, j);
    __shared__ float groups[8];
    if (l == 0)
        groups[threadIdx.y] = a;
    __syncthreads();
    if (!l && !threadIdx.y) {
        float b = 0;
        for (float t : groups)
            b += t;
        v[blockIdx.x] = b / (float(x1 - x0) * (y1 - y0));
    }
}
inline void pool(const float *m, float *v, Config c, cudaStream_t stream = nullptr) {
    if (!m || !v || m == v || c.w < 4 || c.h < 4)
        throw std::invalid_argument("invalid 4x4 pooling");
    mean16<<<128 * c.s, dim3(32, 8), 0, stream>>>(m, v, c);
    ck(cudaGetLastError());
}
struct Axes {
    Config c;
    Memory<float4> axis;
    Memory<float3> scratch;
    Memory<float> dc;
    explicit Axes(Config c) : c(c) {
        c.validate();
        if (c.kh > 128)
            scratch.alloc(size_t(c.w) * (c.h + c.kh - 1));
        std::vector<float4> f;
        for (int s = 0; s < c.s; s++)
            for (int n : {c.kw, c.kh})
                for (int i = 0; i < n / 2; i++) {
                    double x = i - .5 * (n - 1), u = x / c.sigma, v = u * c.gamma, g = exp(-.5 * u * u),
                           t = 2 * pi * x / (double(c.lambda) * (1 + s));
                    f.push_back({float(g * cos(t)), float(g * sin(t)), float(exp(-.5 * v * v)), 0});
                }
        if (f.empty())
            f.push_back({});
        axis.upload(f);
        std::vector<float> sums;
        for (int s = 0; s < c.s; s++) {
            double h[2] = {}, g[2] = {};
            int t = 0;
            for (int n : {c.kw, c.kh}) {
                for (int i = 0; i < n; i++) {
                    double x = i - .5 * (n - 1), u = x / c.sigma, v = u * c.gamma;
                    h[t] += exp(-.5 * u * u) * cos(2 * pi * x / (double(c.lambda) * (1 + s)));
                    g[t] += exp(-.5 * v * v);
                }
                t++;
            }
            sums.push_back(float(h[0] * g[1]));
            sums.push_back(float(h[1] * g[0]));
        }
        dc.upload(sums);
    }
    void run(const uint8_t *p, float *m, float2 *sign = nullptr, cudaStream_t stream = nullptr) const {
        dim3 grid((c.w + 31) / 32, (c.h + 63) / 64, c.s);
        if (!scratch.p) {
            axes<true>
                <<<grid, 32, c.kh * 32 * sizeof(float3), stream>>>(p, axis.p, m, sign, c, dc.p, nullptr, 0);
        } else {
            grid.z = 1;
            for (int i = 0; i < c.s; ++i) {
                auto *fx = axis.p + size_t(i) * (c.kw / 2 + c.kh / 2);
                rows<<<(c.w * (c.h + c.kh - 1) + 255) / 256, 256, 0, stream>>>(p, fx, scratch.p, c);
                axes<false><<<grid, 32, 0, stream>>>(p, axis.p, m, sign, c, dc.p, scratch.p, i);
            }
        }
        ck(cudaGetLastError());
    }
};

// One subwarp evaluates a column. A lane represents rows j and H-1-j.
// Even and odd x components give z_j = E+O, z_{H-1-j} = conj(E-O).
// Two chains move towards the centre, two return to the endpoints.
template <int K, int L, int R>
__global__ void folded(const uint8_t *in, const float4 *coef, float *m, float2 *sign, Config c,
                       const float *dc) {
    float anchor = c.w > 1 ? .5f * (in[0] + in[1]) : in[0];
    constexpr int G = 32 / L;
    __shared__ float2 pixels[4][R][32];
    int l = threadIdx.x, b = threadIdx.y, g = l / L, j = l % L;
    int x0 = (blockIdx.x * 4 + b) * G, x = x0 + g;
    int w = K ? K : c.kw, h = K ? K : c.kh, M = (w + 1) / 2, N = (h + 1) / 2;
    int y0 = blockIdx.y * 512, n = min(512, c.h - y0);
    int pair = blockIdx.z, a = pair % 3 + 1, base = pair / 3 * 8;
    size_t pitch = size_t(c.w) + w - 1;
    coef += pair * M * N;
    float2 pu{}, qu{}, pd{}, qd{};
    for (int row = 0; row < n + h - 1; row += R) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            float u = 0, v = 0;
            if (x < c.w && j < M && row + r < n + h - 1) {
                auto p = in + size_t(y0 + row + r) * pitch + x;
                u = p[j] - anchor;
                v = p[w - 1 - j] - anchor;
            }
            pixels[b][r][l] = {u + v, u - v};
        }
        __syncwarp();
        float2 e[R] = {}, o[R] = {};
#pragma unroll
        for (int i = 0; i < M; i++) {
            float4 f = coef[i * N + min(j, N - 1)];
#pragma unroll
            for (int r = 0; r < R; r++) {
                float2 p = pixels[b][r][g * L + i];
                e[r].x += f.x * p.x;
                e[r].y += f.y * p.x;
                o[r].x += f.z * p.y;
                o[r].y += f.w * p.y;
            }
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < R; r++) {
            auto up = [](float t) { return __shfl_up_sync(0xffffffff, t, 1, L); };
            auto dn = [](float t) { return __shfl_down_sync(0xffffffff, t, 1, L); };
            float2 u = {e[r].x + o[r].x, e[r].y + o[r].y}, v = {e[r].x - o[r].x, o[r].y - e[r].y};
            float2 pp = {up(pu.x), up(pu.y)}, qq = {up(qu.x), up(qu.y)};
            float2 dp = {dn(pd.x), dn(pd.y)}, dq = {dn(qd.x), dn(qd.y)};
            if (j == N - 1) {
                dp = pu;
                dq = qu;
            }
            if (!j)
                pp = qq = float2{};
            pu = {u.x + pp.x, u.y + pp.y};
            qu = {v.x + qq.x, v.y + qq.y};
            pd = {v.x + dp.x, v.y + dp.y};
            qd = {u.x + dq.x, u.y + dq.y};
            if ((h & 1) && j == N - 1) {
                pd = pu;
                qd = qu;
            }
            int y = row + r - h + 1;
            if (!j && x < c.w && y >= 0 && y < n) {
                size_t idx = size_t(y + y0) * c.w + x, plane = size_t(c.w) * c.h;
                emit(m, sign, idx + (base + a) * plane, {pd.x + anchor * dc[pair], pd.y});
                emit(m, sign, idx + (base + 8 - a) * plane, {qd.x + anchor * dc[pair], -qd.y});
            }
        }
    }
}
struct Oblique {
    Config c;
    Memory<float2> direct;
    Memory<float4> compressed;
    Memory<float> dc;
    explicit Oblique(Config cfg) : c(cfg) {
        c.validate();
        std::vector<double> sums(3 * c.s);
        if (c.kw > 64 || c.kh > 64) {
            std::vector<float2> v(c.area() * 3 * c.s);
            for (int p = 0; p < c.s * 3; p++)
                for (int j = 0; j < c.kh; j++)
                    for (int i = 0; i < c.kw; i++) {
                        auto z = kernel(c, p / 3 * 8 + p % 3 + 1, i, j);
                        sums[p] += z.x;
                        v[(size_t(p) * c.kh + j) * c.kw + i] = {float(z.x), float(z.y)};
                    }
            direct.upload(v);
        } else {
            int M = (c.kw + 1) / 2, N = (c.kh + 1) / 2;
            std::vector<float4> v(3 * c.s * M * N);
            for (int p = 0; p < c.s * 3; p++)
                for (int i = 0; i < M; i++)
                    for (int j = 0; j < N; j++) {
                        int d = p / 3 * 8 + p % 3 + 1;
                        auto u = kernel(c, d, i, j), z = kernel(c, d, c.kw - 1 - i, j);
                        double a = 2 * i == c.kw - 1 ? .25 : .5;
                        sums[p] +=
                            (u.x + z.x) * (2 * i == c.kw - 1 ? .5 : 1.) * (2 * j == c.kh - 1 ? 1. : 2.);
                        v[(p * M + i) * N + j] = {float(a * (u.x + z.x)), float(a * (u.y + z.y)),
                                                  float(a * (u.x - z.x)), float(a * (u.y - z.y))};
                    }
            compressed.upload(v);
        }
        dc.upload(std::vector<float>(sums.begin(), sums.end()));
    }
    template <int K, int L, int R>
    void launch(const uint8_t *p, float *m, float2 *sign, cudaStream_t stream) const {
        constexpr int C = 4 * (32 / L);
        folded<K, L, R><<<dim3((c.w + C - 1) / C, (c.h + 511) / 512, c.s * 3), dim3(32, 4), 0, stream>>>(
            p, compressed.p, m, sign, c, dc.p);
    }
    void oblique(const uint8_t *p, float *m, float2 *sign = nullptr, cudaStream_t stream = nullptr) const {
        if (!p || !m || static_cast<const void *>(p) == m)
            throw std::invalid_argument("invalid buffers");
        int k = c.kw == c.kh ? c.kw : 0;
        if (direct.p) {
            auto blocks = (c.pixels() + 255) / 256;
            if (blocks > INT_MAX)
                throw std::length_error("image exceeds CUDA grid");
            widePair<<<dim3(blocks, 1, c.s * 3), 256, 0, stream>>>(p, direct.p, m, sign, c, dc.p);
        } else if (k == 7)
            launch<7, 4, 4>(p, m, sign, stream);
        else if (k == 15)
            launch<15, 8, 4>(p, m, sign, stream);
        else if (k == 23)
            launch<23, 16, 4>(p, m, sign, stream);
        else if (k == 31)
            launch<31, 16, 4>(p, m, sign, stream);
        else if (k == 33)
            launch<33, 32, 4>(p, m, sign, stream);
        else if (k == 49)
            launch<49, 32, 4>(p, m, sign, stream);
        else if (k == 64)
            launch<64, 32, 4>(p, m, sign, stream);
        else if (std::max(c.kw, c.kh) <= 32)
            launch<0, 16, 4>(p, m, sign, stream);
        else
            launch<0, 32, 4>(p, m, sign, stream);
        ck(cudaGetLastError());
    }
};
} // namespace gx
