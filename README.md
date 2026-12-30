# GPU GIST descriptor

Extract a descriptor from one grayscale image or reuse a CUDA plan across equal-sized images. The default bank has four scales and eight orientations. It produces 32 magnitude maps and 512 single-precision values per image.

[An Optimized GPU Implementation for GIST Descriptor](https://doi.org/10.1145/3689339)<br>
Xiang Li, Qiong Chang, Aolong Zha, Shijie Chang, Yun Li, Jun Miyazaki<br>
*ACM Transactions on Architecture and Code Optimization (TACO), 21(4), Article 78, 2024*

The paper describes row sharing between complementary orientations and separable axial filtering. The folded spatial kernel, packed spectra, batch interface and selection rules are later extensions. The [original library interface](src/gist.h) remains available.

## Build

Use a CUDA GPU, the CUDA Toolkit including cuFFT, a C++17 compiler and CMake 3.24 or newer. With CMake 3.22 or 3.23, specify the CUDA architecture explicitly, e.g. `-DCMAKE_CUDA_ARCHITECTURES=87` for Jetson Orin. The CLI requires OpenCV 4 with core and imgcodecs. Add `-DGIST_CLI=OFF` to build the libraries, tests and benchmark without OpenCV.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Which command should I use?

```sh
# One image
./build/gist photo.jpg descriptor.f32

# One plan for a sequence. File order becomes row order.
./build/gist --batch descriptors.f32 frame01.jpg frame02.jpg frame03.jpg

# Keep the magnitude maps too
./build/gist photo.jpg descriptor.f32 31 4 maps.f32

# Rectangular filter, three scales
./build/gist --kernel 23x16 --scales 3 --batch vectors.f32 a.png b.png
```

The program prints its selected method on stderr. Use separate paths for the input and output files. Existing output files are replaced. All batch images must have the same dimensions. Split a mixed collection by size. Changing the filter bank also requires a new plan.

For the default 31×31, four-scale bank, use `auto` as a starting point. The table describes the selection rules. The thresholds are conservative choices from measurements at 1, 2, 5 and 10 images. Other resolutions and batch sizes are estimates.

| Device family | Single or short sequence | When the plan changes |
|---|---|---|
| Jetson Orin | `hybrid` | `streamed` from 5 images |
| RTX 4090 | `spatial` | `streamed` from 10 images, or 5 for 512×512 |
| RTX PRO 6000 Blackwell | `spatial` | `streamed` from 5 images, or 2 for 1920×1080. At 512×512, `cached` from 10 images |
| Other GPU or filter shape | `spatial` | Benchmark explicit choices on the target hardware |

The selection was tested on an Orin Nano Super, a GeForce RTX 4090 and an RTX PRO 6000 Blackwell Max-Q. Timing can vary with clock speed, available memory and preceding work. For a new deployment, measure the intended image size and batch length. For example, force the low-scratch spatial path with `./build/gist --method spatial photo.jpg v.f32` or force a retained bank with `./build/gist --method streamed --batch rows.f32 a.png b.png`.

| Method | What runs |
|---|---|
| `spatial` | Folded row responses for kernels up to 64×64, direct paired oblique filtering beyond that range. The axial directions use separable filters. |
| `hybrid` / `grouped` | Pack pairs of oblique filters and reconstruct their mirrors. Recompute six packed transforms per image, using one or three pairs per group. |
| `streamed` | Retain six packed spectra in the plan. Reuse scratch for four inverse transforms at a time. |
| `cached` | Retain three oblique spectra per scale, batch all oblique inverse transforms, compute axes in space. |
| `packed` / `full` | Cache five or eight filter spectra per scale and recover all directions with cuFFT. |
| `plain` / `plain8` | Ordinary cuFFT with one or eight filters per group. Transform every filter on each call. |

`hybrid`, `grouped`, `streamed`, `plain` and `plain8` require 31×31 and four scales. The other explicit methods accept positive rectangular sizes within memory and indexing limits. For large kernels compare `cached` and `packed` with `spatial`. A plan never reuses a previous image's transform. The single-image frequency routes include every required filter transform.

## Output and conventions

Read the headerless, native-endian files with NumPy.

```python
import numpy as np
descriptors = np.fromfile("descriptors.f32", np.float32).reshape(-1, 4, 8, 4, 4)
# For an optional maps file use shape (scales, 8, height, width).
```

The second dimension is the scale count. The last two descriptor dimensions are the row and column of a pooling cell. Images are at least 4×4. The CLI uses OpenCV grayscale decoding. The device input is contiguous uint8. Each channel uses zero phase, angle `rπ/8`, wavelength `(s+1)π`, σ = 2π and γ = 0.5 with zero-based indices. The y axis points up in the kernel. Reflect-101 padding excludes the endpoint. Even extents use a half-pixel centre with `floor((K-1)/2)` samples before the image. The 4×4 grid uses integer boundaries `floor(i*length/4)`. Outputs are raw mean magnitudes without display scaling, whitening or normalization.

For a 1920×1080 sequence of ten images on the RTX 4090, the mean times of the spatial and streamed methods were close. Each was faster in five of ten paired trials. Prefer `spatial` there if device memory is scarce. The streamed implementation won all ten paired trials against spatial on the other two tested devices.

## Device API

```cpp
#include "image_plan.h"
#include <cuda_runtime.h>
#include <stdexcept>

// Input images and output rows are already allocated on the same GPU.
void extract(const std::uint8_t *images, float *rows, int w, int h, std::size_t n) {
    gist::Settings s{w, h};
    s.frames = n;
    gist::ImagePlan plan(s);
    for (std::size_t i = 0; i < n; ++i)
        plan.run(images + i*w*h, rows + i*512);
    auto status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
```

Link against `gist_engine`. Use one plan sequentially on its original device. `frames` guides selection and does not limit reuse. `plan.maps()` returns a borrowed device pointer valid until destruction, with contents overwritten on the next call. At four scales, maps alone require `128*width*height` bytes. At 1080p the FFT grid is 2000×1152. In addition to maps, `hybrid` uses six complex grid planes and `streamed` eleven, plus weights, padding and cuFFT work areas. Automatic selection can fall back to `spatial` if extra FFT allocations fail. Explicit methods report the failure.

The earlier `gist_core` API takes already padded images and separate output buffers. Its CLI is built with `cmake --build build --target gist_legacy`.

## Check performance

```sh
./build/gist_bench 1920 1080 1 > single.csv
./build/gist_bench 1920 1080 10 > batch.csv
# Optional fourth argument is a single raw W*H byte grayscale file
./build/gist_bench 1024 1024 10 input.u8 > repeat.csv
```

The benchmark uses a deterministic image if no raw input is supplied. Successive inputs are circular shifts by 13 rows. Trial 0 warms each method. Average `total_ms` over trials 1–10 for each requested method. Each trial creates a plan, allocates internal buffers, prepares filters, pads inputs, computes every magnitude map, pools and synchronizes. The context and common device I/O buffers are ready. Decoding, transfers, validation and destruction are outside the timer. Compare `requested` methods separately. The `auto` row shows the selected backend and is a separate observation.

[CPU reference tests](tests/image.cpp) compute both complex components directly in double precision before checking every magnitude and pooling cell. They cover repeated calls with different images, even and odd rectangles, large supports, constant inputs and impulses. The benchmark also checks each descriptor against the spatial implementation.
