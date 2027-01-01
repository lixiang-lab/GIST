// Warm CUDA context. Each trial creates its own plan and includes filter transforms.
#include "image_plan.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace gist;
using Clock = std::chrono::steady_clock;
void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> struct Buffer {
    T *p;
    explicit Buffer(size_t size) { check(cudaMalloc(&p, size * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer &) = delete;
};
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
int number(const char *s) {
    size_t end;
    int n = std::stoi(s, &end);
    if (s[end] || n <= 0)
        throw std::invalid_argument("expected positive integer");
    return n;
}
} // namespace

int main(int argc, char **argv) try {
    if (argc < 4 || argc > 7)
        throw std::invalid_argument("usage: gist_bench WIDTH HEIGHT FRAMES [GRAY.u8|- [KW [KH]]]");
    int w = number(argv[1]), h = number(argv[2]);
    size_t frames = number(argv[3]), n = size_t(w) * h;
    if (w < 4 || h < 4 || n > INT32_MAX || frames > SIZE_MAX / n || frames > SIZE_MAX / 2048)
        throw std::invalid_argument("invalid dimensions");
    const int kw = argc >= 6 ? number(argv[5]) : 31, kh = argc == 7 ? number(argv[6]) : kw;
    const size_t inputs = std::min<size_t>(2, frames);
    Buffer<uint8_t> in(n * inputs);
    Buffer<float> out(frames * 512);
    std::vector<float> reference(frames * 512), actual(reference.size());
    std::vector<uint8_t> image(n);
    if (argc >= 5 && std::string(argv[4]) != "-") {
        std::ifstream f(argv[4], std::ios::binary);
        if (!f.read(reinterpret_cast<char *>(image.data()), n) || f.peek() != EOF)
            throw std::runtime_error("expected a single raw W*H-byte image");
    } else {
        std::mt19937 random(1230);
        for (auto &u : image)
            u = random() % 256;
    }
    for (size_t i = 0; i < inputs; ++i) {
        check(cudaMemcpy(in.p + i * n, image.data(), n, cudaMemcpyHostToDevice));
        std::rotate(image.begin(), image.begin() + size_t(w), image.end());
    }
    std::vector<Method> methods{Method::Spatial, Method::Hybrid, Method::Auto};
    puts("width,height,kw,kh,frames,trial,requested,selected,batch,fused,setup_ms,total_ms,ms_per_image,max_"
         "abs,rel_l2");
    for (int trial = 0; trial <= 10; trial++) {
        // Vary both the starting position and the preceding method. A cyclic
        // shift alone preserves most adjacent pairs and can bias setup cost.
        // The first n measured rows use the Williams order (alternating ends).
        // For an odd n the next block uses the reverse order.
        const int options = int(methods.size());
        for (int position = 0; position < options; ++position) {
            int row = std::max(0, trial - 1);
            int j = (row / options) % 2 ? options - 1 - position : position;
            int offset = j % 2 ? (j + 1) / 2 : -j / 2;
            Method m = methods[trial ? (row + offset + options) % options : position];
            check(cudaDeviceSynchronize());
            auto start = Clock::now();
            ImagePlan plan({w, h, kw, kh, 4, m, frames});
            check(cudaDeviceSynchronize());
            double setup = ms(start);
            for (size_t i = 0; i < frames; ++i)
                plan.run(in.p + (i % inputs) * n, out.p + 512 * i);
            check(cudaDeviceSynchronize());
            double total = ms(start);
            check(cudaMemcpy(actual.data(), out.p, actual.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (!trial && m == Method::Spatial)
                reference = actual;
            double peak = 0, a = 0, b = 0;
            for (size_t i = 0; i < actual.size(); ++i) {
                double diff = std::abs(double(actual[i]) - reference[i]);
                if (!std::isfinite(diff))
                    throw std::runtime_error("nonfinite output");
                peak = std::max(peak, diff);
                a += diff * diff;
                b += double(reference[i]) * reference[i];
            }
            double rel = std::sqrt(a / std::max(1., b));
            printf("%d,%d,%d,%d,%zu,%d,%s,%s,%d,%d,%.7f,%.7f,%.7f,%.9g,%.9g\n", w, h, kw, kh, frames, trial,
                   methodName(m), methodName(plan.method()), plan.info().inverseBatch, int(plan.info().fused),
                   setup, total, total / frames, peak, rel);
            fflush(stdout);
            if (peak > .1 || rel > 1e-5)
                throw std::runtime_error("descriptor differs from spatial reference");
        }
    }
} catch (const std::exception &e) {
    fprintf(stderr, "gist_bench: %s\n", e.what());
    return 1;
}
