#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace gist {
enum class Method { Auto, Spatial, Hybrid };
inline constexpr const char *methodNames[] = {"auto", "spatial", "hybrid"};
inline const char *methodName(Method m) { return methodNames[static_cast<int>(m)]; }

enum class Profile { Portable, RTX4090, OrinNano };
enum class Inverse { Auto, Standard, Fused };

struct Settings {
    int width, height;
    int kw = 31, kh = 31, scales = 4;
    Method method = Method::Auto;
    std::size_t frames = 1; // Expected calls per shape, used for dispatch only.
    float sigma = 6.28318530718f, gamma = 0.5f, wavelength = 3.14159265359f;
    bool reuseSpectra = true;
    Inverse inverse = Inverse::Auto;
    bool portable = false; // Ignore measured device profiles.
};

struct PlanInfo {
    Method method;
    Profile profile;
    int fftWidth, fftHeight, inverseBatch; // Zero for Spatial.
    bool fused, reuseSpectra;
};

// One CUDA device, default stream, sequential use. All pointers are device pointers.
class ImagePlan {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    explicit ImagePlan(Settings);
    ~ImagePlan();
    Method method() const;
    PlanInfo info() const;
    // Grayscale bytes in, 128*scales floats out. No allocations in run().
    void run(const std::uint8_t *image, float *descriptor);
    // Contiguous frames in input order. Input and output must be disjoint.
    void runBatch(const std::uint8_t *images, float *descriptors, std::size_t count);
    // Borrowed [scale][angle][y][x] magnitudes from the last call.
    const float *maps() const;
};

// Sequential, bounded least-recently-used cache. All shapes share filter settings.
// References returned by get() are invalidated on eviction or destruction.
class ImageSeries {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    explicit ImageSeries(Settings settings, std::size_t capacity = 6);
    ~ImageSeries();
    ImagePlan &get(int width, int height);
    std::size_t size() const;
};
} // namespace gist
