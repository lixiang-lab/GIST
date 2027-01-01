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
#include <memory>

namespace {
using namespace gist;
namespace fs = std::filesystem;
constexpr auto usage = R"(Usage:
  gist [OPTIONS] IMAGE VECTOR.f32 [K|KWxKH [SCALES [MAPS.f32]]]
  gist [OPTIONS] --batch VECTORS.f32 IMAGE1 IMAGE2 ...
Options before the file arguments:
  --method auto|spatial|hybrid
  --inverse auto|standard|fused
  --cache-size N     --uses N
  --rebuild          --portable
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
    size_t capacity = 6, uses = 0;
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
        if (key == "--portable") {
            s.portable = true;
            continue;
        }
        if (key == "--rebuild") {
            s.reuseSpectra = false;
            continue;
        }
        if (key == "--")
            break;
        if (arg == argc)
            throw std::invalid_argument(usage);
        if (key == "--method")
            s.method = parse(argv[arg++]);
        else if (key == "--inverse") {
            std::string_view v = argv[arg++];
            if (v == "standard")
                s.inverse = Inverse::Standard;
            else if (v == "fused")
                s.inverse = Inverse::Fused;
            else if (v != "auto")
                throw std::invalid_argument("invalid inverse policy");
        } else if (key == "--cache-size")
            capacity = number(argv[arg++]);
        else if (key == "--uses")
            uses = number(argv[arg++]);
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
    const size_t frames = batch ? count - 1 : 1;
    s.frames = uses ? uses : frames;
    if (s.scales > 12)
        throw std::invalid_argument("scales must be in [1,12]");
    auto files = argv + arg + batch;
    for (size_t i = 0; i < frames; ++i) {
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
    ImageSeries series(s, capacity);
    const size_t length = 128 * s.scales;
    std::unique_ptr<Buffer<uint8_t>> input;
    size_t bytes = 0;
    Buffer<float> output(frames * length);
    std::vector<float> descriptors(frames * length);
    int lastW = 0, lastH = 0;
    for (size_t i = 0; i < frames; ++i) {
        auto image = load(files[i]);
        if (image.total() > bytes) {
            input.reset();
            bytes = image.total();
            input = std::make_unique<Buffer<uint8_t>>(bytes);
        }
        auto &plan = series.get(image.cols, image.rows);
        if (lastW != image.cols || lastH != image.rows) {
            auto info = plan.info();
            std::cerr << methodName(info.method) << " " << image.cols << "x" << image.rows
                      << " batch=" << info.inverseBatch << " fused=" << info.fused
                      << " reuse=" << info.reuseSpectra << "\n";
            lastW = image.cols;
            lastH = image.rows;
        }
        check(cudaMemcpy(input->ptr, image.data, image.total(), cudaMemcpyHostToDevice));
        plan.run(input->ptr, output.ptr + i * length);
        if (maps) {
            std::vector<float> data(image.total() * 8 * s.scales);
            check(cudaMemcpy(data.data(), plan.maps(), data.size() * sizeof(float), cudaMemcpyDeviceToHost));
            save(maps, data);
        }
    }
    check(cudaMemcpy(descriptors.data(), output.ptr, descriptors.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    save(vectors, descriptors);
} catch (const std::exception &e) {
    std::cerr << "gist: " << e.what() << '\n';
    return 1;
}
