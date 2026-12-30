#include "image_plan.h"
#include <string_view>
#include "detail/compact.cuh"

namespace gist {
namespace {
__device__ int reflect101(int i, int n) {
    int t = i % (2 * n - 2);
    if (t < 0)
        t += 2 * n - 2;
    return min(t, 2 * n - 2 - t);
}
__global__ void border(const uint8_t *raw, uint8_t *p, gx::Config c) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int pitch = c.w + c.kw - 1;
    if (i < pitch * (c.h + c.kh - 1)) {
        int x = reflect101(i % pitch - (c.kw - 1) / 2, c.w);
        int y = reflect101(i / pitch - (c.kh - 1) / 2, c.h);
        p[i] = raw[y * c.w + x];
    }
}
Method choose(const Settings &s) {
    if (s.method != Method::Auto)
        return s.method;
    if (s.kw != 31 || s.kh != 31 || s.scales != 4)
        return Method::Spatial;
    int device;
    cudaDeviceProp prop{};
    gx::ck(cudaGetDevice(&device));
    gx::ck(cudaGetDeviceProperties(&prop, device));
    std::string_view name(prop.name);
    auto contains = [&](std::string_view tag) { return name.find(tag) != name.npos; };
    // Conservative use counts from measured batches of 1, 2, 5 and 10 images.
    const bool small = s.width == 512 && s.height == 512;
    const bool hd = s.width == 1920 && s.height == 1080;
    Method selected = Method::Spatial;
    if (prop.integrated && contains("Orin"))
        selected = s.frames >= 5 ? Method::Streamed : Method::Hybrid;
    else if (contains("RTX PRO 6000") && contains("Blackwell")) {
        if (small && s.frames >= 10)
            selected = Method::Cached;
        if (!small && s.frames >= (hd ? 2 : 5))
            selected = Method::Streamed;
    } else if (contains("RTX 4090") && s.frames >= (small ? 5 : 10))
        selected = Method::Streamed;
    if (selected != Method::Spatial) {
        // Estimate FFT data in addition to the common buffers. Leave plan headroom.
        size_t n = size_t(gx::smooth(s.width + 30)) * (hd ? 1152 : gx::smooth(s.height + 30));
        // Querying free memory can synchronize the device. Use the physical
        // limit here and handle an actual allocation failure in the constructor.
        size_t common =
            size_t(s.width) * s.height * 32 * sizeof(float) + size_t(s.width + 30) * (s.height + 30);
        size_t planes = selected == Method::Hybrid ? 6 : selected == Method::Streamed ? 11 : 31;
        if (n > INT_MAX / 32 || prop.totalGlobalMem < common + n * planes * 8 + (64u << 20))
            return Method::Spatial;
    }
    return selected;
}
} // namespace

struct ImagePlan::Impl {
    gx::Config c;
    Method method;
    gx::Memory<uint8_t> padded;
    gx::Memory<float> maps;
    std::unique_ptr<gx::Plan> spatial;
    std::unique_ptr<gx::small::Compact> compact;
    std::unique_ptr<gx::Frequency> freq;

    explicit Impl(Settings s) : c{s.width, s.height, s.kw, s.kh, s.scales, s.sigma, s.gamma, s.wavelength} {
        c.validate();
        if (c.h < 4 || c.w < 4 || !s.frames)
            throw std::invalid_argument("require images >= 4x4 and positive frame count");
        if (c.padded() > INT_MAX - 256)
            throw std::length_error("padded image exceeds 32-bit indexing");
        padded.alloc(c.padded());
        maps.alloc(c.maps());
        method = choose(s);
        try {
            initialize();
        } catch (const gx::AllocationError &) {
            if (s.method != Method::Auto || method == Method::Spatial)
                throw;
            // Only the additional frequency workspace failed. Keep maps and padding.
            cudaGetLastError();
            method = Method::Spatial;
            initialize();
        }
    }
    void initialize() {
        if (method == Method::Spatial) {
            spatial = std::make_unique<gx::Plan>(c);
            return;
        }
        int w = gx::smooth(c.w + c.kw - 1);
        int h = gx::smooth(c.h + c.kh - 1);
        if (c.w == 1920 && c.h == 1080 && c.kw == 31 && c.kh == 31)
            h = 1152;
        bool odd = (c.kw & c.kh & 1);
        switch (method) {
        case Method::Hybrid:
        case Method::Grouped:
        case Method::Streamed:
        case Method::Plain:
        case Method::Plain8:
            compact = std::make_unique<gx::small::Compact>(
                c, w, h,
                (method == Method::Plain || method == Method::Plain8) ? gx::small::Plain
                : method == Method::Streamed                          ? gx::small::Retained
                                                                      : gx::small::Mixed,
                method == Method::Grouped  ? 3
                : method == Method::Plain8 ? 8
                                           : 1);
            break;
        case Method::Cached:
            freq = std::make_unique<gx::Frequency>(c, odd ? gx::Real : gx::Mirror, w, h);
            break;
        case Method::Packed:
            freq = std::make_unique<gx::Frequency>(c, odd ? gx::PackedReal : gx::Packed, w, h);
            break;
        case Method::Full:
            freq = std::make_unique<gx::Frequency>(c, gx::Full, w, h);
            break;
        default:
            throw std::invalid_argument("invalid method");
        }
    }
    void run(const uint8_t *input, float *desc) {
        if (!input || !desc || static_cast<const void *>(input) == desc)
            throw std::invalid_argument("invalid buffers");
        border<<<(c.padded() + 255) / 256, 256>>>(input, padded.p, c);
        gx::ck(cudaGetLastError());
        if (spatial) {
            spatial->run(padded.p, maps.p, desc);
            return;
        }
        if (compact)
            compact->run(padded.p, maps.p);
        else
            freq->filter(padded.p, maps.p);
        gx::pool(maps.p, desc, c);
    }
};
ImagePlan::ImagePlan(Settings s) : impl(std::make_unique<Impl>(s)) {}
ImagePlan::~ImagePlan() = default;
Method ImagePlan::method() const { return impl->method; }
void ImagePlan::run(const uint8_t *image, float *descriptor) { impl->run(image, descriptor); }
const float *ImagePlan::maps() const { return impl->maps.p; }
} // namespace gist
