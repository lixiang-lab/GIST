#include "image_plan.h"
#include <cuda_runtime.h>
#include <opencv2/imgcodecs.hpp>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace gist;
namespace fs = std::filesystem;
constexpr auto usage = R"(Usage:
  gist [OPTIONS] IMAGE VECTOR.f32 [K|KWxKH [SCALES [MAPS.f32]]]
  gist [OPTIONS] --batch VECTORS.f32 IMAGE1 IMAGE2 ...
Options before the file arguments:
  --method auto|spatial|hybrid|grouped|streamed|cached|packed|full|plain|plain8
  --kernel K|KWxKH   --scales S
)";
Method parse(std::string_view name) {
    for (int i = 0; i < int(std::size(methodNames)); ++i)
        if (name == methodNames[i])
            return static_cast<Method>(i);
    throw std::invalid_argument("unknown method");
}
int number(std::string_view text) {
    int v;
    auto end = text.data() + text.size();
    auto r = std::from_chars(text.data(), end, v);
    if (r.ec != std::errc{} || r.ptr != end || v <= 0)
        throw std::invalid_argument("expected a positive integer");
    return v;
}
void kernel(Settings &s, std::string_view arg) {
    auto pos = arg.find('x');
    s.kw = number(arg.substr(0, pos));
    s.kh = pos == arg.npos ? s.kw : number(arg.substr(pos + 1));
}
void check(cudaError_t err) {
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}
template <class T> struct Buffer {
    T *ptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer &) = delete;
};
void save(const char *path, const std::vector<float> &data) {
    std::ofstream output;
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.open(path, std::ios::binary);
    output.write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(float));
    output.close();
}
void distinct(const char *a, const char *b) {
    if (fs::weakly_canonical(fs::absolute(a)) == fs::weakly_canonical(fs::absolute(b)) ||
        (fs::exists(a) && fs::exists(b) && fs::equivalent(a, b)))
        throw std::invalid_argument("input and output paths must be distinct");
}
} // namespace

int main(int argc, char **argv) try {
    Settings s{};
    int arg = 1;
    bool batch = false;
    while (arg < argc && std::string_view(argv[arg]).substr(0, 2) == "--") {
        std::string_view key = argv[arg++];
        if (key == "--help") {
            std::cout << usage;
            return 0;
        }
        if (key == "--batch") {
            batch = true;
            break;
        }
        if (key == "--")
            break;
        if (arg == argc)
            throw std::invalid_argument(usage);
        if (key == "--method")
            s.method = parse(argv[arg++]);
        else if (key == "--kernel")
            kernel(s, argv[arg++]);
        else if (key == "--scales")
            s.scales = number(argv[arg++]);
        else
            throw std::invalid_argument(usage);
    }
    int count = argc - arg;
    if (count < 2 || (!batch && count > 5))
        throw std::invalid_argument(usage);
    const char *vectors = argv[arg + !batch];
    const char *maps = nullptr;
    if (!batch) {
        if (count > 2)
            kernel(s, argv[arg + 2]);
        if (count > 3)
            s.scales = number(argv[arg + 3]);
        if (count > 4) {
            maps = argv[arg + 4];
            distinct(vectors, maps);
        }
    }
    s.frames = batch ? count - 1 : 1;
    auto files = argv + arg + batch;
    for (size_t i = 0; i < s.frames; ++i) {
        distinct(files[i], vectors);
        if (maps)
            distinct(files[i], maps);
    }
    auto load = [](const char *path) {
        auto im = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (im.empty())
            throw std::runtime_error(std::string("cannot read ") + path);
        return im.isContinuous() ? im : im.clone();
    };
    auto image = load(files[0]);
    s.width = image.cols;
    s.height = image.rows;
    ImagePlan plan(s);
    std::cerr << methodName(plan.method()) << " " << s.width << "x" << s.height << " frames=" << s.frames
              << "\n";
    size_t length = 128 * s.scales;
    Buffer<uint8_t> input(image.total());
    Buffer<float> output(length);
    std::vector<float> descriptors(s.frames * length);
    for (size_t i = 0; i < s.frames; ++i) {
        if (i)
            image = load(files[i]);
        if (image.cols != s.width || image.rows != s.height)
            throw std::invalid_argument("batch images must all have the same dimensions");
        check(cudaMemcpy(input.ptr, image.data, image.total(), cudaMemcpyHostToDevice));
        plan.run(input.ptr, output.ptr);
        check(cudaMemcpy(descriptors.data() + i * length, output.ptr, length * sizeof(float),
                         cudaMemcpyDeviceToHost));
    }
    if (maps) {
        std::vector<float> data(image.total() * 8 * s.scales);
        check(cudaMemcpy(data.data(), plan.maps(), data.size() * sizeof(float), cudaMemcpyDeviceToHost));
        save(maps, data);
    }
    save(vectors, descriptors);
} catch (const std::exception &e) {
    std::cerr << "gist: " << e.what() << '\n';
    return 1;
}
