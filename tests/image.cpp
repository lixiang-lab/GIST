#include "image_plan.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <random>
using namespace gist;

static int reflect(int i, int n) {
    while (i < 0 || i >= n)
        i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}
static void check(cudaError_t err) {
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}
static void run(Settings c) {
    const int kw = c.kw, kh = c.kh, w = c.width, h = c.height, channels = c.scales * 8;
    size_t area = size_t(w) * h;
    std::mt19937 rnd(1221);
    std::vector<uint8_t> image(area);
    std::vector<float> maps(area * channels), desc(16 * channels);
    ImagePlan plan(c);
    uint8_t *p;
    float *q;
    check(cudaMalloc(&p, area));
    check(cudaMalloc(&q, desc.size() * sizeof(float)));
    for (int pattern = 0; pattern < 3; ++pattern) {
        for (auto &v : image)
            v = pattern == 0 ? rnd() % 256 : pattern == 1 ? 211 : 0;
        if (pattern == 2)
            image[0] = 255;
        check(cudaMemcpy(p, image.data(), area, cudaMemcpyHostToDevice));
        plan.run(p, q);
        check(cudaMemcpy(maps.data(), plan.maps(), maps.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(desc.data(), q, desc.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double maxerr = 0, poolerr = 0, sq = 0, total = 0;
        constexpr double pi = 3.141592653589793;
        for (int f = 0; f < channels; ++f) {
            double a = pi * (f % 8) / 8;
            std::vector<double> re(kw * kh), im(kw * kh);
            for (int i = 0; i < kw * kh; i++) {
                double x = i % kw - (kw - 1) * 0.5, y = (kh - 1) * 0.5 - i / kw;
                double u = cos(a) * x + sin(a) * y, v = -sin(a) * x + cos(a) * y;
                double env = exp(-(u * u + v * v * c.gamma * c.gamma) / (2. * c.sigma * c.sigma));
                double angle = 2 * pi * u / (double(c.wavelength) * (f / 8 + 1));
                re[i] = env * cos(angle);
                im[i] = env * sin(angle);
            }
            for (int t = 0; t < 16; t++) {
                double sum = 0;
                int count = 0;
                for (int y = t / 4 * h / 4; y < (t / 4 + 1) * h / 4; y++)
                    for (int x = t % 4 * w / 4; x < (t % 4 + 1) * w / 4; x++) {
                        double r = 0, b = 0;
                        for (int j = 0; j < kh; ++j)
                            for (int i = 0; i < kw; ++i) {
                                double a = image[reflect(y + j - (kh - 1) / 2, h) * w +
                                                 reflect(x + i - (kw - 1) / 2, w)];
                                r += a * re[j * kw + i];
                                b += a * im[j * kw + i];
                            }
                        double ref = std::hypot(r, b);
                        double value = maps[f * area + y * w + x];
                        if (!std::isfinite(value) || value < 0)
                            throw std::runtime_error("Invalid magnitude");
                        double err = std::abs(value - ref);
                        maxerr = std::max(maxerr, err);
                        sq += err * err;
                        total += ref * ref;
                        sum += ref;
                        ++count;
                    }
                double err = std::abs(sum / count - desc[f * 16 + t]);
                if (!std::isfinite(err))
                    throw std::runtime_error("Invalid descriptor");
                poolerr = std::max(poolerr, err);
            }
        }
        double rel = sqrt(sq / std::max(total, 1.));
        printf("%d,%d,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g\n", w, h, kw, kh, c.scales, int(plan.method()), pattern,
               maxerr, poolerr, rel);
        if (maxerr > .1 || poolerr > .1 || rel > 1e-5)
            throw std::runtime_error("FP64 mismatch");
    }
    check(cudaFree(p));
    check(cudaFree(q));
}
int main() {
    puts("w,h,kw,kh,scales,method,pattern,map_max_abs,pool_max_abs,map_rel_l2");
    for (auto m : {Method::Spatial, Method::Hybrid, Method::Auto}) {
        run({19, 13, 31, 31, 4, m, 10});
        run({8, 9, 16, 12, 2, m});
        run({5, 7, 65, 8, 1, m});
        run({13, 11, 7, 10, 2, m, 1, 3.4f, .9f, 6.2f});
        run({11, 8, 1, 1, 1, m});
        run({4, 6, 5, 129, 1, m});
        run({5, 519, 7, 5, 1, m});
        run({9, 5, 64, 65, 2, m});
        run({6, 8, 2, 1, 1, m});
        run({24, 17, 15, 11, 4, m});
        run({16, 8, 33, 33, 4, m});
        run({4, 6, 3, 129, 4, m});
        run({5, 7, 129, 1, 4, m});
        run({4, 5, 1, 1, 4, m});
        run({7, 9, 1, 4, 3, m});
    }
    for (auto c : {Settings{3, 5}, Settings{7, 9, 0}, Settings{4, 8, 5, 5, 1, Method::Hybrid, 0},
                   Settings{4, 5, 4, 4, 13}}) {
        try {
            ImagePlan p(c);
        } catch (const std::invalid_argument &) {
            continue;
        }
        throw std::runtime_error("invalid parameters accepted");
    }
}
