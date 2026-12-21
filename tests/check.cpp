#include "gist.h"
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <random>
using namespace gist;

void run(Config c, int pattern) {
    int k = c.k, w = c.width, h = c.height, channels = c.scales * 8, pitch = w + k - 1;
    size_t area = w * h;
    std::mt19937 rnd(1221);
    std::vector<uint8_t> pad((h + k - 1) * pitch);
    for (auto &value : pad)
        value = pattern == 1 ? 211 : pattern == 2 ? 0 : rnd() % 256;
    if (pattern == 2)
        pad[(h + k - 1) / 2 * pitch + pitch / 2] = 255;
    Plan plan(c);
    uint8_t *p;
    float *q;
    std::vector<float> maps(area * channels), desc(16 * channels);
    check(cudaMalloc(&p, pad.size()));
    check(cudaMalloc(&q, (maps.size() + desc.size()) * 4));
    check(cudaMemcpy(p, pad.data(), pad.size(), cudaMemcpyHostToDevice));
    check(cudaMemset(q, 0xff, (maps.size() + desc.size()) * 4));
    plan.oblique(p, q);
    plan.orthogonal(p, q);
    plan.pool(q, q + maps.size());
    check(cudaMemcpy(maps.data(), q, maps.size() * 4, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(desc.data(), q + maps.size(), desc.size() * 4, cudaMemcpyDeviceToHost));
    check(cudaFree(q));
    check(cudaFree(p));
    double maxerr = 0, poolerr = 0, sq = 0, total = 0;
    constexpr double pi = 3.141592653589793;
    for (int f = 0; f < channels; ++f) {
        double a = pi * (f % 8) / 8;
        std::vector<double> re(k * k), im(k * k);
        for (int i = 0; i < k * k; i++) {
            double x = i % k - (k - 1) * 0.5, y = (k - 1) * 0.5 - i / k;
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
                    for (int j = 0; j < k; ++j)
                        for (int i = 0; i < k; ++i) {
                            double a = pad[(y + j) * pitch + x + i];
                            r += a * re[j * k + i];
                            b += a * im[j * k + i];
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
    printf("%d,%d,%d,%d,%d,%.9g,%.9g,%.9g\n", w, h, k, c.scales, pattern, maxerr, poolerr, rel);
    if (maxerr > .1 || poolerr > .1 || rel > 1e-5)
        throw std::runtime_error("FP64 mismatch");
}
int main(int argc, char **) {
    puts("w,h,k,scales,pattern,map_max_abs,pool_max_abs,map_rel_l2");
    if (argc == 1)
        for (int k = 3; k <= 64; ++k)
            run({11, 7, k, 1}, 0);
    for (int k : {3, 9, 15, 16, 17, 30, 31, 32, 33, 48, 49, 63, 64})
        run({35, 17, k, 4}, 0);
    run({17, 139, 31, 4}, 0);
    run({5, 135, 64, 1}, 0);
    run({41, 71, 7, 12}, 2);
    run({9, 11, 33, 4}, 1);
    run({67, 13, 25, 2, 3.4f, 0.9f, 6.2f}, 0);
}
