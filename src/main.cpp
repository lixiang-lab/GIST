#include "gist.h"
#include <opencv2/imgcodecs.hpp>
#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>
using namespace gist;
namespace {
int number(std::string_view text) {
    int v;
    auto end = text.data() + text.size();
    auto r = std::from_chars(text.data(), end, v);
    if (r.ec != std::errc{} || r.ptr != end)
        throw std::invalid_argument("Expected an integer");
    return v;
}
template <class T> struct Buffer {
    T *ptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer &) = delete;
};
void save(const char *path, const float *p, size_t n) {
    std::vector<float> data(n);
    check(cudaMemcpy(data.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    std::ofstream output;
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.open(path, std::ios::binary);
    output.write(reinterpret_cast<char *>(data.data()), n * sizeof(float));
    output.close();
}
} // namespace
int main(int argc, char **argv) try {
    if (argc < 3 || argc > 6)
        throw std::invalid_argument("Usage: gist IMAGE VECTOR.f32 [K [SCALES [MAPS.f32]]]");
    auto image = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
    if (image.cols < 4 || image.rows < 4)
        throw std::invalid_argument("Expected a readable image of at least 4x4");
    Config cfg{image.cols, image.rows};
    if (argc > 3)
        cfg.k = number(argv[3]);
    if (argc > 4)
        cfg.scales = number(argv[4]);
    Plan plan(cfg);
    int a = (cfg.k - 1) / 2, b = cfg.k / 2;
    cv::Mat padded;
    cv::copyMakeBorder(image, padded, a, b, a, b, cv::BORDER_REFLECT_101);
    size_t n = image.total() * 8 * cfg.scales, d = 128 * cfg.scales;
    Buffer<uint8_t> input(padded.total());
    Buffer<float> output(n + d);
    check(cudaMemcpy(input.ptr, padded.data, padded.total(), cudaMemcpyHostToDevice));
    plan.oblique(input.ptr, output.ptr);
    plan.orthogonal(input.ptr, output.ptr);
    plan.pool(output.ptr, output.ptr + n);
    save(argv[2], output.ptr + n, d);
    if (argc == 6)
        save(argv[5], output.ptr, n);
} catch (const std::exception &e) {
    std::cerr << "gist: " << e.what() << '\n';
    return 1;
}
