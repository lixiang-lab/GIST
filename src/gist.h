#pragma once
#include <cuda_runtime.h>
#include <cstdint>
namespace gist {
struct Config {
    int width, height, k = 31, scales = 4;
    float sigma = 6.28318530718f, gamma = 0.5f, wavelength = 3.14159265359f;
};
void check(cudaError_t);
class Plan {
    Config c;
    float2 *weights;
    float4 *axes;

  public:
    explicit Plan(Config);
    ~Plan();
    Plan(const Plan &) = delete;
    Plan &operator=(const Plan &) = delete;
    void oblique(const uint8_t *input, float *maps, cudaStream_t stream = nullptr) const;
    void orthogonal(const uint8_t *input, float *maps, cudaStream_t stream = nullptr) const;
    void pool(const float *maps, float *descriptor, cudaStream_t stream = nullptr) const;
};
} // namespace gist
