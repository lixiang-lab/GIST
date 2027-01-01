#include "image_plan.h"
#include <string_view>
#include "detail/stripe.cuh"
#include "detail/sym.cuh"
#include <list>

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

Profile profile(bool portable) {
    if (portable)
        return Profile::Portable;
    int device;
    cudaDeviceProp d{};
    gx::ck(cudaGetDevice(&device));
    gx::ck(cudaGetDeviceProperties(&d, device));
    const std::string_view name(d.name);
    if (d.major == 8 && d.minor == 9 && d.multiProcessorCount == 128 && !d.integrated &&
        name == "NVIDIA GeForce RTX 4090")
        return Profile::RTX4090;
    if (d.major == 8 && d.minor == 7 && d.multiProcessorCount == 8 && d.integrated && name == "Orin")
        return Profile::OrinNano;
    return Profile::Portable;
}
void validate(gx::Config c) {
    c.validate();
    if (c.w < 4 || c.h < 4)
        throw std::invalid_argument("image must be at least 4x4");
    if (c.padded() > INT_MAX - 256 || c.maps() > SIZE_MAX / sizeof(float))
        throw std::length_error("image exceeds index range");
}
bool special(gx::Config c) {
    return c.kw == 31 && c.kh == 31 && c.s == 4 && c.pixels() <= INT_MAX / 32 && c.h <= 65535 * 32 - 30 &&
           (size_t(c.w) + 33) * (c.h + 48) <= INT_MAX;
}
// Per-device settings are applied only on an exact device AND shape match.
// hybridAt and fuseAt are conservative call-count hints, not guaranteed crossovers.
struct Schedule {
    int width, height, batch;
    size_t hybridAt, fuseAt;
};
Schedule selectSchedule(gx::Config c, Profile d) {
    if (special(c) && d != Profile::Portable) {
        struct Entry {
            int w, h;
            Schedule nano, rtx;
        };
        static constexpr Entry measured[] = {{512, 512, {560, 560, 24, 2, 1024}, {560, 560, 12, 16, 0}},
                                             {1024, 1024, {1056, 560, 12, 1, 384}, {1056, 544, 4, 16, 0}},
                                             {1280, 720, {1320, 392, 12, 1, 384}, {672, 750, 8, 4, 0}},
                                             {1920, 1080, {1000, 392, 12, 1, 128}, {1960, 392, 4, 2, 0}},
                                             {2048, 2048, {1056, 720, 24, 1, 112}, {1056, 720, 4, 8, 0}},
                                             {2560, 1440, {1320, 512, 12, 1, 112}, {1320, 512, 4, 8, 0}}};
        for (const auto &v : measured)
            if (c.w == v.w && c.h == v.h)
                return d == Profile::OrinNano ? v.nano : v.rtx;
    }
    // Tile the image to limit frequency workspace. No device-specific callback.
    const int span = d == Profile::RTX4090 ? 1024 : 512;
    size_t at = 0;
    if (c.kw > 64 || c.kh > 64)
        at = 1;
    else if (c.pixels() >= 65536) {
        if (special(c))
            at = d == Profile::OrinNano ? 4 : 16;
        else if (c.area() >= 1024)
            at = d == Profile::RTX4090 && !(c.kw & c.kh & 1) && c.pixels() < 1024 * 1024 ? 2 : 1;
        else if (c.area() >= 529)
            at = d == Profile::OrinNano ? 2 : 4;
    }
    return {gx::smooth(std::min(c.w, span) + c.kw - 1), gx::smooth(std::min(c.h, span) + c.kh - 1), 4, at, 0};
}
struct Spatial {
    gx::Oblique ob;
    gx::Memory<uint8_t> scratch;
    explicit Spatial(gx::Config c) : ob(c) {
        if (special(c))
            scratch.alloc(size_t((c.w + 33) / 4 * 4) * (c.h + 48));
    }
    void run(const uint8_t *input, float *maps, cudaStream_t stream = nullptr, float2 *response = nullptr) {
        if (!scratch.p) {
            ob.oblique(input, maps, response, stream);
            return;
        }
        auto c = ob.c;
        rowtable::interleave<<<dim3((c.w + 157) / 128, (c.h + 61) / 32), dim3(32, 8), 0, stream>>>(
            input, scratch.p, c.w + 30, c.h + 30, c.h + 48);
        gx::ck(cudaGetLastError());
        std::swap(c.w, c.h);
        rowtable::stripe<18, 31, 4096><<<dim3(c.w, (c.h + 4095) / 4096, 12), dim3(32, 4), 0, stream>>>(
            scratch.p, ob.compressed.p, maps, response, c, ob.dc.p);
        gx::ck(cudaGetLastError());
    }
};
void axial(gx::Axes &axis, Profile profile, const uint8_t *input, float *maps, cudaStream_t stream = nullptr,
           float2 *response = nullptr) {
    auto g = axis.c;
    if (!special(g)) {
        axis.run(input, maps, response, stream);
        return;
    }
    Config c{g.w, g.h, 31, 4, g.sigma, g.gamma, g.lambda};
    auto ax = [&](auto fn, int b, int h) {
        fn<<<dim3((c.width + b - 1) / b, (c.height + h - 1) / h, 4), b, 0, stream>>>(input, axis.axis.p, maps,
                                                                                     response, c);
    };

    if (profile == Profile::Portable)
        ax(tuned::axis31<32, 128, 4>, 32, 128);
    else if (profile == Profile::OrinNano) {
        if (c.width == 512 && c.height == 512)
            ax(tuned::axis31<64, 172, 2>, 64, 172);
        else if (c.width == 1024 && c.height == 1024)
            ax(tuned::axis31<128, 342, 2>, 128, 342);
        else if (c.width == 1280 && c.height == 720)
            ax(tuned::axis31<128, 240, 2>, 128, 240);
        else if (c.width == 1920 && c.height == 1080)
            ax(tuned::axis31<128, 540, 2>, 128, 540);
        else if (c.height == 1080)
            ax(tuned::axis31<128, 256, 2>, 128, 256);
        else
            ax(tuned::axis31<128, 512, 2>, 128, 512);
    } else if (c.width == 512 && c.height == 512)
        ax(tuned::axis31<32, 32, 6>, 32, 32);
    else if (c.width == 1920 && c.height == 1080)
        ax(tuned::axis31<32, 180, 5>, 32, 180);
    else if (c.width == 2560 && c.height == 1440)
        ax(tuned::axis31<32, 160, 5>, 32, 160);
    else if ((c.width == 1024 && c.height == 1024) || (c.width == 1280 && c.height == 720))
        ax(tuned::axis31<32, 128, 6>, 32, 128);
    else if (c.width == 2048 && c.height == 2048)
        ax(tuned::axis31<32, 128, 5>, 32, 128);
    else if (c.width <= 512)
        ax(tuned::axis31<32, 64, 4>, 32, 64);
    else if (c.width <= 1280)
        ax(tuned::axis31<32, 128, 4>, 32, 128);
    else if (c.width <= 1920)
        ax(tuned::axis31<32, 64, 2>, 32, 64);
    else
        ax(tuned::axis31<32, 128, 2>, 32, 128);

    gx::ck(cudaGetLastError());
}
} // namespace
void check(cudaError_t err) { gx::ck(err); }

// Compatibility interface for callers that provide their own padded device buffers.
struct Plan::Impl {
    Spatial spatial;
    gx::Axes axes;
    Profile device;
    explicit Impl(gx::Config c) : spatial(c), axes(c), device(profile(false)) {}
};
Plan::Plan(Config s) {
    gx::Config c{s.width, s.height, s.k, s.k, s.scales, s.sigma, s.gamma, s.wavelength};
    validate(c);
    impl = std::make_unique<Impl>(c);
}
Plan::~Plan() = default;
void Plan::oblique(const uint8_t *p, float *m, cudaStream_t stream) const {
    if (!p || !m || static_cast<const void *>(p) == m)
        throw std::invalid_argument("invalid buffers");
    impl->spatial.run(p, m, stream);
}
void Plan::orthogonal(const uint8_t *p, float *m, cudaStream_t stream) const {
    if (!p || !m || static_cast<const void *>(p) == m)
        throw std::invalid_argument("invalid buffers");
    axial(impl->axes, impl->device, p, m, stream);
}
void Plan::pool(const float *m, float *v, cudaStream_t stream) const { gx::pool(m, v, impl->axes.c, stream); }

struct ImagePlan::Impl {
    gx::Config c;
    Profile device;
    gx::Memory<uint8_t> padded;
    gx::Memory<float> maps;
    std::unique_ptr<gx::Axes> axes;
    std::unique_ptr<Spatial> spatial;
    std::unique_ptr<gx::sym::Bank> bank;
    explicit Impl(Settings s)
        : c{s.width, s.height, s.kw, s.kh, s.scales, s.sigma, s.gamma, s.wavelength},
          device(profile(s.portable)) {
        validate(c);
        if (!s.frames || s.method < Method::Auto || s.method > Method::Hybrid || s.inverse < Inverse::Auto ||
            s.inverse > Inverse::Fused || (s.method == Method::Spatial && s.inverse == Inverse::Fused))
            throw std::invalid_argument("invalid settings");
        padded.alloc(c.padded());
        maps.alloc(c.maps());
        axes = std::make_unique<gx::Axes>(c);
        const auto grid = selectSchedule(c, device);
        const bool useHybrid = s.method == Method::Hybrid || s.inverse == Inverse::Fused ||
                               (s.method == Method::Auto && grid.hybridAt && s.frames >= grid.hybridAt);
        if (useHybrid) {
            try {
                auto policy = s.inverse;
                if (policy == Inverse::Auto && (!grid.fuseAt || s.frames < grid.fuseAt))
                    policy = Inverse::Standard;
                bank = std::make_unique<gx::sym::Bank>(c, grid.width, grid.height, device, s.reuseSpectra,
                                                       policy, grid.batch);
            } catch (const gx::AllocationError &) {
                if (s.method != Method::Auto || s.inverse == Inverse::Fused)
                    throw;
                cudaGetLastError();
            } catch (const std::length_error &) {
                if (s.method != Method::Auto || s.inverse == Inverse::Fused)
                    throw;
            }
        }
        if (!bank)
            spatial = std::make_unique<Spatial>(c);
    }
    void run(const uint8_t *input, float *desc) {
        border<<<(c.padded() + 255) / 256, 256>>>(input, padded.p, c);
        gx::ck(cudaGetLastError());
        if (bank)
            bank->filter(padded.p, maps.p);
        else
            spatial->run(padded.p, maps.p);
        axial(*axes, device, padded.p, maps.p);
        gx::pool(maps.p, desc, c);
    }
};
ImagePlan::ImagePlan(Settings s) : impl(std::make_unique<Impl>(s)) {}
ImagePlan::~ImagePlan() = default;
Method ImagePlan::method() const { return impl->bank ? Method::Hybrid : Method::Spatial; }
PlanInfo ImagePlan::info() const {
    auto *b = impl->bank.get();
    return {method(),         impl->device,  b ? b->W : 0,  b ? b->H : 0,
            b ? b->batch : 0, b && b->fused, b && b->retain};
}
const float *ImagePlan::maps() const { return impl->maps.p; }
void ImagePlan::run(const uint8_t *input, float *out) { runBatch(input, out, 1); }
void ImagePlan::runBatch(const uint8_t *in, float *out, std::size_t count) {
    const auto step = impl->c.pixels(), length = size_t(128) * impl->c.s;
    if (!in || !out || static_cast<const void *>(in) == out || !count || count > SIZE_MAX / step ||
        count > SIZE_MAX / length / sizeof(float))
        throw std::invalid_argument("invalid input or batch");
    for (size_t i = 0; i < count; ++i)
        impl->run(in + i * step, out + i * length);
}

struct ImageSeries::Impl {
    struct Entry {
        int w, h;
        std::unique_ptr<ImagePlan> plan;
    };
    Settings config;
    size_t limit;
    std::list<Entry> cache;
    Impl(Settings s, size_t n) : config(s), limit(n) {
        if (!n)
            throw std::invalid_argument("zero cache capacity");
    }
};
ImageSeries::ImageSeries(Settings s, size_t n) : impl(std::make_unique<Impl>(s, n)) {}
ImageSeries::~ImageSeries() = default;
std::size_t ImageSeries::size() const { return impl->cache.size(); }
ImagePlan &ImageSeries::get(int w, int h) {
    auto &cache = impl->cache;
    for (auto i = cache.begin(); i != cache.end(); ++i)
        if (i->w == w && i->h == h) {
            cache.splice(cache.begin(), cache, i);
            return *cache.front().plan;
        }
    auto s = impl->config;
    s.width = w;
    s.height = h;
    if (cache.size() == impl->limit)
        cache.pop_back();
    for (;;) {
        try {
            auto v = std::make_unique<ImagePlan>(s);
            cache.push_front({w, h, std::move(v)});
            return *cache.front().plan;
        } catch (const gx::AllocationError &) {
            if (cache.empty())
                throw;
            cudaGetLastError();
            cache.pop_back();
        }
    }
}
} // namespace gist
