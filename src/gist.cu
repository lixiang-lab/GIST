#include "gist.h"
#include <cmath>
#include <vector>
#include <stdexcept>

namespace gist {
namespace {
constexpr unsigned mask = 0xffffffffu;
__host__ __device__ int rows_per_block(Config c) { return c.k <= 5 && c.height <= 65535 * 32 ? 32 : 512; }
__device__ void plus(float2 &a, float2 b) {
    a.x += b.x;
    a.y += b.y;
}
__device__ float norm2(float2 v) { return sqrtf(v.x * v.x + v.y * v.y); }

template <bool wide>
__global__ void paired(const uint8_t *__restrict__ p, const float2 *__restrict__ w, float *__restrict__ out,
                       Config c) {
    constexpr int columns = wide ? 64 : 32, batch = wide ? 16 : 32, ring = wide ? 80 : 64;
    constexpr int R = batch / 4;
    __shared__ float data[batch][columns];
    // A filter row is shared by the two mirrored diagonals. Keep k-1 old rows plus a batch.
    __shared__ float2 fifo[ring][columns + 1];
    const int k = c.k, pitch = c.width + k - 1;
    int groups = columns / k, lane = threadIdx.x, group = lane / k, j = lane % k;
    const int panel = rows_per_block(c);
    int x0 = blockIdx.x * groups, y0 = blockIdx.y * panel;
    int first = blockIdx.z / 3 * 8, angle = 1 + blockIdx.z % 3;
    w += blockIdx.z * k * k;
    const size_t plane = size_t(c.width) * c.height;
    int last = min(c.height - y0, panel);
    int cursor = 0;
    for (int row = 0; row < last + k - 1; row += batch) {
        int start = threadIdx.y * R;
#pragma unroll
        for (int r = 0; r < R; r++) {
            int y = y0 + row + start + r;
            data[start + r][lane] =
                y < c.height + k - 1 && x0 + lane < pitch ? p[size_t(y) * pitch + x0 + lane] : 0;
        }
        __syncthreads();
        float2 val[R] = {};
        if (group < groups) {
            for (int i = 0; i < k; i++) {
                float2 coeff = w[i * k + j];
#pragma unroll
                for (int r = 0; r < R; r++) {
                    float a = data[start + r][group + i];
                    val[r].x += a * coeff.x;
                    val[r].y += a * coeff.y;
                }
            }
#pragma unroll
            for (int r = 0; r < R; r++)
                fifo[cursor + start + r][lane] = val[r];
        }
        __syncthreads();
        int pos = threadIdx.y * columns + lane;
        for (int t = pos; t < groups * batch; t += columns * (batch / R)) {
            int g = t / batch, ry = t % batch, y = row + ry - k + 1;
            if (y < 0 || y >= last || x0 + g >= c.width)
                continue;
            int base = cursor + ry + ring - k + 1;
            float2 a{}, b{};
            for (int i = 0; i < k; i++) {
                int q = base + i;
                if (q >= ring)
                    q -= ring;
                plus(a, fifo[q][g * k + i]);
                plus(b, fifo[q][g * k + k - 1 - i]);
            }
            size_t index = size_t(y0 + y) * c.width + x0 + g;
            out[index + (first + angle) * plane] = norm2(a);
            out[index + (first + 8 - angle) * plane] = norm2(b);
        }
        __syncthreads();
        cursor += batch;
        if (cursor == ring)
            cursor = 0;
    }
}
template <int fixed = 0>
__global__ void separable(const uint8_t *p, const float4 *coeff, float *out, Config c) {
    const int k = fixed ? fixed : c.k, pitch = c.width + k - 1;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y0 = blockIdx.y * 64;
    if (x >= c.width)
        return;
    // Per column, retain the modulated real and imaginary sums and the Gaussian sum.
    extern __shared__ float3 window[];
    auto at = [&](int i) -> float3 & { return window[(i < k ? i : i - k) * blockDim.x + threadIdx.x]; };
    coeff += blockIdx.z * (k / 2);
    int slot = 0;
    int end = min(c.height - y0, 64) + k - 1;
    for (int y = 0; y < end; ++y) {
        float3 h{};
        const uint8_t *row = p + size_t(y0 + y) * pitch + x;
        for (int i = 0; i < k / 2; ++i) {
            float4 f = coeff[i];
            float a = row[i], b = row[k - 1 - i];
            h.x += (a + b) * f.x;
            h.y += (a - b) * f.y;
            h.z += (a + b) * f.z;
        }
        if (k & 1) {
            h.x += row[k / 2];
            h.z += row[k / 2];
        }
        at(slot) = h;
        if (++slot == k)
            slot = 0;
        if (y < k - 1)
            continue;
        float2 a{}, b{};
        for (int j = 0; j < k / 2; ++j) {
            float3 u = at(slot + j), v = at(slot + k - 1 - j);
            float4 f = coeff[j];
            a.x += (u.x + v.x) * f.z;
            a.y += (u.y + v.y) * f.z;
            b.x += (u.z + v.z) * f.x;
            b.y += (v.z - u.z) * f.y;
        }
        if (k & 1) {
            float3 m = at(slot + k / 2);
            plus(a, {m.x, m.y});
            b.x += m.z;
        }
        size_t index = (size_t(blockIdx.z) * 8 * c.height + y0 + y - (k - 1)) * c.width + x;
        out[index] = norm2(a);
        out[index + size_t(4) * c.width * c.height] = norm2(b);
    }
}
__global__ void reduce(const float *in, float *out, Config c) {
    int tx = threadIdx.x, tile = blockIdx.x % 16;
    int y0 = tile / 4 * c.height / 4, y1 = (tile / 4 + 1) * c.height / 4;
    int x0 = tile % 4 * c.width / 4, x1 = (tile % 4 + 1) * c.width / 4;
    in += size_t(blockIdx.x / 16) * c.width * c.height;
    float sum = 0;
    for (int y = y0 + threadIdx.y; y < y1; y += blockDim.y)
        for (int x = x0 + tx; x < x1; x += 32)
            sum += in[size_t(y) * c.width + x];
    for (int i = 16; i; i >>= 1)
        sum += __shfl_down_sync(mask, sum, i);
    __shared__ float part[8];
    if (!tx)
        part[threadIdx.y] = sum;
    __syncthreads();
    if (!tx && !threadIdx.y) {
        float s = 0;
        for (float a : part)
            s += a;
        out[blockIdx.x] = s / (float(x1 - x0) * (y1 - y0));
    }
}
} // namespace
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
Plan::Plan(Config cfg) : c(cfg), weights(nullptr), axes(nullptr) {
    int k = c.k;
    auto valid = [](double x) { return std::isfinite(x) && x > 0; };
    if (c.width < 1 || c.height < 1 || c.width > 0x1fffffff || c.height > 65535 * 64 || k < 3 || k > 64 ||
        c.scales < 1 || c.scales > 12 || !valid(c.gamma) || !valid(c.wavelength) || !valid(c.sigma))
        throw std::invalid_argument("Invalid dimensions or Gabor parameters");
    std::vector<float2> filters(c.scales * 3 * k * k);
    std::vector<float4> axis(c.scales * (k / 2));
    constexpr double pi = 3.141592653589793;
    for (int s = 0; s < c.scales; s++) {
        double omega = 2 * pi / (double(c.wavelength) * (s + 1));
        auto env = [&](double u) { return std::exp(-0.5 * (u / c.sigma) * (u / c.sigma)); };
        for (int i = 0; i < k; i++) {
            double x = i - 0.5 * (k - 1);
            if (i < k / 2)
                axis[s * (k / 2) + i] = {float(env(x) * cos(x * omega)), float(env(x) * sin(x * omega)),
                                         float(env(x * c.gamma)), 0};
            for (int r = 1; r <= 3; ++r) {
                double a = pi * r / 8;
                for (int j = 0; j < k; j++) {
                    double y = 0.5 * (k - 1) - j;
                    double u = x * cos(a) + y * sin(a), v = y * cos(a) - x * sin(a);
                    double g = env(u) * env(c.gamma * v);
                    filters[((s * 3 + r - 1) * k + i) * k + j] = {float(g * cos(omega * u)),
                                                                  float(g * sin(omega * u))};
                }
            }
        }
    }
    try {
        check(cudaMalloc(&weights, filters.size() * sizeof(float2)));
        check(cudaMalloc(&axes, axis.size() * sizeof(float4)));
        check(cudaMemcpy(weights, filters.data(), filters.size() * sizeof(float2), cudaMemcpyHostToDevice));
        check(cudaMemcpy(axes, axis.data(), axis.size() * sizeof(float4), cudaMemcpyHostToDevice));
    } catch (...) {
        cudaFree(weights);
        cudaFree(axes);
        throw;
    }
}
Plan::~Plan() {
    cudaFree(axes);
    cudaFree(weights);
}
void Plan::oblique(const uint8_t *p, float *q, cudaStream_t stream) const {
    if (!p || !q || static_cast<const void *>(p) == q)
        throw std::invalid_argument("Null buffer");
    int n = c.k > 32 ? 64 : 32;
    const int panel = rows_per_block(c);
    dim3 grid(1 + (c.width - 1) / (n / c.k), (c.height + panel - 1) / panel, 3 * c.scales);
    dim3 block(n, 4);
    if (c.k > 32)
        paired<true><<<grid, block, 0, stream>>>(p, weights, q, c);
    else
        paired<false><<<grid, block, 0, stream>>>(p, weights, q, c);
    check(cudaGetLastError());
}
void Plan::orthogonal(const uint8_t *p, float *q, cudaStream_t stream) const {
    if (!p || !q || static_cast<const void *>(p) == q)
        throw std::invalid_argument("Null buffer");
    dim3 grid((c.width + 31) / 32, (c.height + 63) / 64, c.scales);
    auto kernel = c.k == 31 ? separable<31> : separable<>;
    kernel<<<grid, 32, 32 * c.k * sizeof(float3), stream>>>(p, axes, q, c);
    check(cudaGetLastError());
}
void Plan::pool(const float *maps, float *descriptor, cudaStream_t stream) const {
    if (!maps || !descriptor || maps == descriptor || c.width < 4 || c.height < 4)
        throw std::invalid_argument("Invalid 4x4 pooling");
    reduce<<<c.scales * 128, dim3(32, 8), 0, stream>>>(maps, descriptor, c);
    check(cudaGetLastError());
}
} // namespace gist
