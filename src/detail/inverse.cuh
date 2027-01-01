#pragma once
#include <cuda_runtime.h>
// The per-batch view passed to cuFFT. Both callbacks use the same device pointer.
struct InvState {
    const float2 *img, *spec[6];
    float *maps;
    float2 *sign;
    unsigned width, vw, vh, diag;
    unsigned to[24];
    float bias[24];
};
