#pragma once
#include "gabor.cuh"
#include "../gist.h"
namespace rowtable {
using gx::emit;
}
namespace gist {
namespace tuned {
__device__ __forceinline__ void emit31(float *m, float2 *s, size_t p, float2 v) {
    if (s)
        s[p] = v;
    else
        m[p] = sqrtf(v.x * v.x + v.y * v.y);
}
template <int B, int H, int U = 1>
__global__ void axis31(const uint8_t *__restrict__ p, const float4 *__restrict__ coeff,
                       float *__restrict__ out, float2 *sign, Config c) {
    int x = blockIdx.x * B + threadIdx.x, y0 = blockIdx.y * H;
    if (x >= c.width)
        return;
    coeff += blockIdx.z * 30;
    float3 line[31] = {};
    int len = min(c.height - y0, H);
#pragma unroll U
    for (int y = 0; y < len + 30; ++y) {
        auto row = p + size_t(y0 + y) * (c.width + 30) + x;
        float3 h{};
#pragma unroll
        for (int i = 0; i < 15; i++) {
            float4 f = coeff[i];
            float a = row[i], b = row[30 - i];
            h.x += (a + b) * f.x;
            h.y += (a - b) * f.y;
            h.z += (a + b) * f.z;
        }
        h.x += row[15];
        h.z += row[15];
#pragma unroll
        for (int i = 0; i < 30; i++)
            line[i] = line[i + 1];
        line[30] = h;
        if (y < 30)
            continue;
        float2 a{}, b{};
#pragma unroll
        for (int j = 0; j < 15; j++) {
            auto u = line[j], v = line[30 - j];
            float4 f = coeff[j];
            a.x += (u.x + v.x) * f.z;
            a.y += (u.y + v.y) * f.z;
            b.x += (u.z + v.z) * f.x;
            b.y += (v.z - u.z) * f.y;
        }
        a.x += line[15].x;
        a.y += line[15].y;
        b.x += line[15].z;
        size_t idx = (size_t(blockIdx.z) * 8 * c.height + y0 + y - 30) * c.width + x;
        emit31(out, sign, idx, a);
        emit31(out, sign, idx + size_t(4) * c.width * c.height, b);
    }
}
} // namespace tuned
} // namespace gist
