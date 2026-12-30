#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace gist {
enum class Method { Auto, Spatial, Hybrid, Grouped, Streamed, Cached, Packed, Full, Plain, Plain8 };
inline constexpr const char *methodNames[] = {"auto",   "spatial", "hybrid", "grouped", "streamed",
                                              "cached", "packed",  "full",   "plain",   "plain8"};
inline const char *methodName(Method method) { return methodNames[static_cast<int>(method)]; }

struct Settings {
    int width, height;
    int kw = 31, kh = 31, scales = 4;
    Method method = Method::Auto;
    std::size_t frames = 1; // Expected use count for automatic selection only
    float sigma = 6.28318530718f, gamma = 0.5f, wavelength = 3.14159265359f;
};

// One CUDA device, default stream, sequential use. Reuse for equal shapes and filters.
class ImagePlan {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    explicit ImagePlan(Settings settings);
    ~ImagePlan();
    ImagePlan(const ImagePlan &) = delete;
    ImagePlan &operator=(const ImagePlan &) = delete;
    Method method() const;
    // Device buffers, contiguous W*H grayscale bytes in, 128*scales floats out.
    // Synchronize before reading the result or destroying the input.
    void run(const std::uint8_t *image, float *descriptor);
    // Borrowed device pointer to [scale][angle][y][x], overwritten on each run.
    const float *maps() const;
};
} // namespace gist
