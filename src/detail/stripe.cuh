#pragma once
#include "kernels.cuh"
namespace rowtable {
// Store four neighboring pixels in one word so the next batch can be prefetched in two loads.
__global__ void interleave(const uint8_t *__restrict__ p, uint8_t *__restrict__ dst, int w, int h,
                           int pitch) {
    __shared__ unsigned tile[32][33];
    int u = blockIdx.x * 32 + threadIdx.x, v = blockIdx.y * 32 + threadIdx.y;
#pragma unroll
    for (int j = 0; j < 32; j += 8) {
        unsigned val = 0;
        if (u * 4 < w && v + j < h) {
            const auto *src = p + (v + j) * w;
#pragma unroll
            for (int i = 0; i < 4; i++)
                val |= unsigned(src[min(u * 4 + i, w - 1)]) << (8 * i);
        }
        tile[threadIdx.y + j][threadIdx.x] = val;
    }
    __syncthreads();
    int x = blockIdx.y * 32 + threadIdx.x, y = blockIdx.x * 32 + threadIdx.y;
#pragma unroll
    for (int j = 0; j < 32; j += 8)
        if (x < h && (y + j) * 4 < w)
            reinterpret_cast<unsigned *>(dst)[(y + j) * pitch + x] = tile[threadIdx.x][threadIdx.y + j];
}
template <int DELTA, int S, int P>
__global__ void __launch_bounds__(128, 4)
    stripe(const uint8_t *__restrict__ in, const float4 *__restrict__ weights, float *__restrict__ m,
           float2 *sign, gx::Config c, const float *__restrict__ dc) {
    constexpr int R = 4, batch = 32, ring = 64;
    __shared__ float2 pixels[batch][16];
    __shared__ float2 table[ring][S];
    int x = blockIdx.x, j = threadIdx.x & 15, pair = blockIdx.z;
    int y0 = blockIdx.y * P, len = min(P, c.h - y0);
    int oi = pair / 3 * 8 + 3 - pair % 3, oj = pair / 3 * 8 + 5 + pair % 3;
    int t = threadIdx.y * 32 + threadIdx.x, begin = (t >> 4) * R;
    int center = in[0] + in[4];
    float anchor = .5f * center, bias = dc[pair] * anchor;
    auto bank = weights + pair * 256 + j;
    int cursor = 0;
    const int pitch = c.w + 30 + DELTA;
    auto load = [&](int row) {
        int safe = min((row + begin) >> 2, (len + 29) >> 2);
        const auto *s = reinterpret_cast<const unsigned *>(in) + size_t((y0 >> 2) + safe) * pitch + x;
        return uint2{s[j], s[30 - j]};
    };
    uint2 cache = load(0);
    for (int row = 0; row < len + 30; row += batch) {
        uint2 current = cache;
#pragma unroll
        for (int r = 0; r < R; r++) {
            int l = (current.x >> (8 * r)) & 255, h = (current.y >> (8 * r)) & 255;
            pixels[begin + r][j] = {float(l + h - center), float(l - h)};
        }
        __syncwarp();
        float4 res[R] = {};
#pragma unroll
        for (int i = 0; i < 16; i++) {
            float4 w = bank[i * 16];
#pragma unroll
            for (int r = 0; r < R; r++) {
                float2 a = pixels[begin + r][i];
                res[r].x += w.x * a.x;
                res[r].y += w.y * a.x;
                if (i < 15) {
                    res[r].z += w.z * a.y;
                    res[r].w += w.w * a.y;
                }
            }
        }
        cache = load(row + 32);
        // The previous diagonal reduction must finish before the ring is overwritten.
        __syncthreads();
#pragma unroll
        for (int r = 0; r < R; r++) {
            float4 z = res[r];
            table[cursor + begin + r][j] = {z.x + z.z, z.y + z.w};
            if (j != 15)
                table[cursor + begin + r][30 - j] = {z.x - z.z, z.w - z.y};
        }
        __syncthreads();
        int y = row + t - 30;
        if (t < batch && unsigned(y) < unsigned(len)) {
            // Output y starts 30 rows behind the batch cursor. Add 64 before wrapping
            // so the six-bit index stays nonnegative, including the first batch.
            float2 a{}, b{};
#pragma unroll
            for (int i = 0; i < 31; i++) {
                int u = (cursor + t + 34 + i) & 63;
                auto l = table[u][i], h = table[u][30 - i];
                a.x += l.x;
                a.y += l.y;
                b.x += h.x;
                b.y += h.y;
            }
            size_t off = x * c.h + y0 + y, n = size_t(c.w) * c.h;
            emit(m, sign, off + oi * n, {a.x + bias, -a.y});
            emit(m, sign, off + oj * n, {b.x + bias, -b.y});
        }

        cursor += batch;
        if (cursor == ring)
            cursor = 0;
    }
}

} // namespace rowtable
