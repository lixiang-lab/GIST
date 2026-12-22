### GIST

Compute a GIST descriptor from an image on the GPU. With the default four scales, the [command-line tool](src/main.cpp) writes 512 single-precision values to a binary file.

[An Optimized GPU Implementation for GIST Descriptor](https://doi.org/10.1145/3689339)<br>
Xiang Li, Qiong Chang, Aolong Zha, Shijie Chang, Yun Li, Jun Miyazaki<br>
*ACM Transactions on Architecture and Code Optimization (TACO), 21(4), Article 78, 2024*

#### Build and test

Use CMake 3.24 or later, the CUDA Toolkit and a CUDA-capable NVIDIA GPU. The command-line tool also requires OpenCV 4. To build without it, add `-DGIST_CLI=OFF` to the configuration command.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

#### Extract a descriptor

```sh
./build/gist image.png descriptor.f32
```
