// State can only be reused across matching shapes. Change the pixels and their
// DC level, switch plans, force eviction, and compare with independent runs.
#include "image_plan.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace gist;
void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
template <typename T> struct Device {
    T *p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device &) = delete;
};
void test(Settings cfg) {
    const int w = cfg.width, h = cfg.height;
    constexpr size_t count = 3;
    size_t n = size_t(w) * h, stride = 128 * cfg.scales;
    std::mt19937 rand(984);
    Device<uint8_t> input(count * n);
    Device<float> results(count * stride);
    std::vector<uint8_t> host(count * n);
    for (size_t i = 0; i < n; ++i) {
        host[i] = rand() % 256;
        host[i + n] = 227;
        host[i + 2 * n] = host[i];
    }
    check(cudaMemcpy(input.p, host.data(), host.size(), cudaMemcpyHostToDevice));
    auto output = [&]() {
        std::vector<float> v(stride * count);
        check(cudaMemcpy(v.data(), results.p, v.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return v;
    };
    ImageSeries series(cfg, 2);
    auto &a = series.get(w, h);
    a.runBatch(input.p, results.p, count);
    auto batch = output();
    if (!std::equal(batch.begin(), batch.begin() + stride, batch.begin() + 2 * stride) ||
        std::equal(batch.begin(), batch.begin() + stride, batch.begin() + stride))
        throw std::runtime_error("stale output");
    for (size_t i = 0; i < count; ++i)
        a.run(input.p + i * n, results.p + i * stride);
    if (output() != batch)
        throw std::runtime_error("batch order");
    auto &b = series.get(17, 23);
    b.run(input.p, results.p);
    if (&series.get(w, h) != &a)
        throw std::runtime_error("lost cached plan");
    series.get(19, 25).run(input.p, results.p);
    if (series.size() != 2 || &series.get(w, h) != &a)
        throw std::runtime_error("LRU order");
    series.get(17, 23).run(input.p, results.p);
    series.get(19, 25).run(input.p, results.p);
    series.get(w, h).runBatch(input.p, results.p, count);
    if (output() != batch)
        throw std::runtime_error("recreated plan");
    // Compare cached and rebuilt descriptors to the other algorithm.
    cfg.method = cfg.method == Method::Spatial ? Method::Hybrid : Method::Spatial;
    cfg.reuseSpectra = false;
    cfg.inverse = Inverse::Standard;
    ImagePlan other(cfg);
    other.runBatch(input.p, results.p, count);
    auto v = output();
    double peak = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        double e = std::abs(double(v[i]) - batch[i]);
        if (!std::isfinite(e) || e > .1)
            throw std::runtime_error("reference mismatch");
        peak = std::max(peak, e);
    }
    auto info = series.get(w, h).info();
    std::printf("%dx%d filter %dx%d profile %d batch %d fused %d max %.8g\n", w, h, cfg.kw, cfg.kh,
                int(info.profile), info.inverseBatch, int(info.fused), peak);
}
int main() {
    test({512, 512, 31, 31, 4, Method::Hybrid, 10000});
    test({521, 39, 16, 12, 2, Method::Hybrid});
    test({57, 35, 7, 13, 2, Method::Spatial});
    Settings portable{537, 79, 31, 31, 4, Method::Hybrid};
    portable.portable = true;
    test(portable);
    if (ImagePlan(portable).info().profile != Profile::Portable)
        throw std::runtime_error("portable override");
}
