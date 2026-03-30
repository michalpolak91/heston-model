# Build Instructions

## Prerequisites

- **C++17 compiler**: MSVC 2019+, GCC 9+, or Clang 10+
- **CMake** 3.16+
- **Python** 3.8+ with `numpy` and `scipy` (for the wrapper and examples)

No external C++ libraries are required (no QuantLib, no Boost).

## Windows (MSVC)

```powershell
cd cpp
mkdir build
cd build
cmake ..
cmake --build . --config Release
```

Copy the DLL to the `python/` directory:

```powershell
copy cpp\build\bin\Release\heston_calibrator_v2.dll python\
```

## Linux / macOS (GCC / Clang)

```bash
cd cpp && mkdir build && cd build
cmake .. && make -j$(nproc)
```

Copy the shared library to `python/`:

```bash
# Linux
cp cpp/build/lib/libheston_calibrator_v2.so python/

# macOS
cp cpp/build/lib/libheston_calibrator_v2.dylib python/
```

## Verify the build

```bash
# Generate synthetic data
cd data && python generate_synthetic_options.py

# Run the calibration example
cd ../examples && python example_calibration.py
```

Expected output: calibrated parameters with RMSE(IV) < 0.01 on synthetic data.

## Compiler flags

| Compiler   | Flags                                    |
|------------|------------------------------------------|
| MSVC       | `/O2 /arch:AVX2 /openmp /fp:fast`        |
| GCC/Clang  | `-O3 -march=native -ffast-math -fopenmp` |

Remove `/arch:AVX2` or `-march=native` in `cpp/CMakeLists.txt` if your CPU
does not support AVX2.

## Troubleshooting

**DLL not found**: Ensure the `.dll` / `.so` / `.dylib` is in `python/`
(the same directory as `heston_cpp_wrapper.py`).

**OpenMP not available**: On macOS, install `libomp` via Homebrew:
`brew install libomp`.  On Linux, install `libgomp` (usually bundled with GCC).
