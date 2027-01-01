# GPU GIST descriptor

CUDA Gabor filtering and 4×4 mean pooling for grayscale images. Four scales and eight orientations produce 32 magnitude maps and a 512-element descriptor by default.

## Paper and implementation

[An Optimized GPU Implementation for GIST Descriptor](https://doi.org/10.1145/3689339)<br>
Xiang Li, Qiong Chang, Aolong Zha, Shijie Chang, Yun Li, Jun Miyazaki<br>
*ACM Transactions on Architecture and Code Optimization*, 21(4), Article 78, 2024.

- **Spatial** follows the paper's reuse of row responses between complementary orientations. The 31×31, four-scale kernel uses a shared 64×31 ring, folded weights, packed input and register prefetch. Other small filters use paired, folded sums. The two axial orientations use separable filtering.
- **Hybrid** extends the same symmetry to the frequency domain for six oblique orientations per scale. It mirrors spectra and uses transposition only on square filters with square transform grids. Odd filters with four scales can pack two kernel spectra per complex transform. The two axial orientations stay in the spatial domain.
- **Auto** chooses between these implementations using device, shape and expected use count. This is a heuristic. Select an explicit method for reproducible comparisons.

## Build and test

Use C++17, CMake 3.22 or later, a CUDA-capable NVIDIA GPU and a CUDA Toolkit with cuFFT. OpenCV 4 is only needed for the CLI. With Python 3 available, CTest also tests file handling and image order.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Use `-DGIST_CLI=OFF` for a library-only deployment without OpenCV. For explicit CUDA code generation set `-DCMAKE_CUDA_ARCHITECTURES=89` on RTX 4090 or `87` on Orin Nano. The tested AArch64 build with CUDA 13.2 and SM87 enables cuFFT LTO callbacks by default. It needs bin2c at build time and matching NVRTC and nvJitLink libraries at runtime. Use `-DGIST_LTO=OFF` for ordinary cuFFT plans.

## File interface

```sh
./build/gist image.jpg descriptor.f32
./build/gist --method spatial image.jpg descriptor.f32 31 4 maps.f32
./build/gist --method hybrid --kernel 16x13 --scales 3 image.jpg descriptor.f32
./build/gist --batch output.f32 first.jpg second.jpg third.jpg
./build/gist --method hybrid --rebuild --inverse standard image.jpg descriptor.f32
```

Batch files may contain different image sizes. Descriptors are written in argument order. Options precede `--batch`. The CLI estimates reuse from the total number of images. Pass `--uses N` for the expected number per shape and `--cache-size N` to change the limit of six resident plans.

Both outputs are headerless native float32. Each descriptor has layout `[scale][orientation][4][4]`, each optional map file `[scale][orientation][height][width]`. An orientation index r denotes rπ/8 in a coordinate system with y increasing upwards. Image dimensions must be at least 4×4. The filter accepts positive odd, even and rectangular extents, including filters larger than the image, and 1–12 scales. Reflection excludes the boundary pixel. The upper and left padding use floor((extent − 1)/2), including for even kernels.

## Device API

Link `gist_engine` and include [image_plan.h](src/image_plan.h). Set the current CUDA device before construction and keep it current. A plan owns its buffers and runs sequentially on the default stream. Use a separate plan per concurrent caller. Inputs and outputs must be disjoint contiguous device allocations. The caller synchronizes before reading or releasing the buffers.

```cpp
#include "image_plan.h"
#include <cuda_runtime.h>

// The caller owns pixels (count * w * h bytes) and output (count * 512 floats).
cudaError_t extract(const uint8_t* pixels, float* output, int w, int h, size_t count) {
    gist::Settings cfg{w, h};
    cfg.frames = count;
    gist::ImagePlan plan(cfg);
    plan.runBatch(pixels, output, count);
    return cudaStreamSynchronize(nullptr);
}
```

For a live stream, keep the object outside the loop and call `plan.run(frame, descriptor)` for each frame. The same pointer may receive new pixels between calls. `plan.maps()` borrows the last frame's magnitude maps until the next run. `plan.info()` reports the selected method, hardware profile, grid, inverse batch, callback and spectrum reuse status.

```cpp
gist::Settings cfg{};
cfg.frames = 1000;                  // Expected uses of each resolution
gist::ImageSeries series(cfg, 3);   // Up to three resolutions
// Inside the loop, with device buffers for the current image
series.get(width, height).run(frame, descriptor);
```

The series evicts the least recently used plan at capacity. Do not retain a reference after eviction. Use a new series when changing filter settings. Every run uses the current image and its own DC correction. Only fixed kernel spectra are cached. Use `cfg.reuseSpectra = false` or `--rebuild` to recompute those spectra for every image. The low-level [Plan](src/gist.h) still accepts pre-padded square-filter inputs.

## Hardware profiles and measurement

Tested profiles are the desktop RTX 4090 (SM89, 128 SMs, CUDA 13.1) and Jetson Orin Nano (SM87, 8 SMs, CUDA 13.2). Other devices use portable dispatch. Use `--portable` or `cfg.portable = true` to exercise that path on a profiled device. [selectSchedule](src/image_plan.cu) contains the grid and batch choices for 31×31 filters with four scales. The table lists FFT width × height and the number of channels per inverse call.

| Image | RTX 4090 | Orin Nano with fusion |
|---|---|---|
| 512×512 | 560×560 / 12 | 560×560 / 24 |
| 1024×1024 | 1056×544 / 4 | 1056×560 / 12 |
| 1280×720 | 672×750 / 8 | 1320×392 / 12 |
| 1920×1080 | 1960×392 / 4 | 1000×392 / 12 |
| 2048×2048 | 1056×720 / 4 | 1056×720 / 24 |
| 2560×1440 | 1320×512 / 4 | 1320×512 / 12 |

Nano uses four channels per call without fusion. The optional callbacks combine spectrum multiplication with the inverse input and handle cropping, scaling, DC compensation and magnitude at output. JIT plan creation can dominate short runs. `--inverse auto` uses conservative reuse thresholds. Select `standard` to avoid JIT or `fused` to require callbacks on a supported Nano configuration. Automatic dispatch can fall back to smaller batches or spatial filtering when memory is limited.

```sh
./build/gist_bench 1024 1024 1
./build/gist_bench 1024 1024 16
./build/gist_bench 640 480 4 - 15 21
```

The benchmark accepts width, height, frames, optional raw grayscale file (or `-` for seeded data) and optional kernel width and height. Trial zero warms up. Each subsequent trial creates a new plan and processes resident frames. CSV times include plan construction, padding, filtering and pooling, and exclude file I/O and host transfers. Test the actual target and workload before changing dispatch thresholds.

Memory and index limits apply. Magnitude maps require 32 × scales × width × height bytes per resident plan. The padded image must fit 32-bit indexing. An FFT tile is limited to floor(INT_MAX / 32) samples. The explicit spatial fallback for filter extents above 64 uses double accumulation for long oblique sums. The tuned 31×31 filtering paths operate in FP32.

## Migration

Use `auto`, `spatial` or `hybrid`. Earlier experimental method names and the separate legacy executable have been retired. For the previous interfaces see commit `6f3d404`. Rebuild downstream C++ callers after upgrading.


## Citation

```bibtex
@article{li2024gist,
  author    = {Li, Xiang and Chang, Qiong and Zha, Aolong and Chang, Shijie and Li, Yun and Miyazaki, Jun},
  title     = {An Optimized {GPU} Implementation for {GIST} Descriptor},
  journal   = {ACM Transactions on Architecture and Code Optimization},
  year      = {2024},
  volume    = {21},
  number    = {4},
  articleno = {78},
  numpages  = {24},
  doi       = {10.1145/3689339}
}
```
