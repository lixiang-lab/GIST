# GPU GIST Descriptor

A CUDA implementation of the GIST descriptor. The default configuration uses four scales and eight orientations to produce a 512-dimensional vector per image.

## Publication

[An Optimized GPU Implementation for GIST Descriptor](https://doi.org/10.1145/3689339)<br>
Xiang Li, Qiong Chang, Aolong Zha, Shijie Chang, Yun Li, Jun Miyazaki<br>
*ACM Transactions on Architecture and Code Optimization (TACO)*, 21(4), Article 78, 2024.

## Requirements

- NVIDIA GPU and CUDA Toolkit with cuFFT
- C++17 compiler and CMake 3.22 or later
- OpenCV 4 for the command-line tool

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

## Usage

Single image

```sh
./build/gist image.jpg descriptor.f32
```

Batch of images with the same dimensions

```sh
./build/gist --batch descriptors.f32 image1.jpg image2.jpg image3.jpg
```

The output is a headerless binary file. By default, each image contributes 512 consecutive `float32` values in input order.

## CUDA API

Link against `gist_engine`. Both buffers reside on the GPU.

```cpp
#include "image_plan.h"
#include <cuda_runtime.h>

// The input holds width × height grayscale bytes and the output holds 512 floats.
cudaError_t extract(const std::uint8_t* image, float* descriptor, int width, int height) {
    gist::ImagePlan plan({width, height});
    plan.run(image, descriptor);
    return cudaStreamSynchronize(nullptr);
}
```

## Benchmark

```sh
./build/gist_bench 1920 1080 1 > single.csv
./build/gist_bench 1920 1080 10 > batch.csv
```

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
