cmake_minimum_required(VERSION 3.16)
project(heston_calibrator LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Shared library ────────────────────────────────────────────────────────
add_library(heston_calibrator_v2 SHARED
    heston_calibrator_v2.cpp
    heston_calibrator_v2.h
)

set_target_properties(heston_calibrator_v2 PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# ── Platform-specific optimisation flags ──────────────────────────────────
if(MSVC)
    target_compile_options(heston_calibrator_v2 PRIVATE
        /O2 /arch:AVX2 /openmp /fp:fast
    )
else()
    target_compile_options(heston_calibrator_v2 PRIVATE
        -O3 -march=native -ffast-math -fopenmp
    )
    target_link_libraries(heston_calibrator_v2 PRIVATE -fopenmp)
endif()

# No external dependencies — pure C++17 + <cmath>
message(STATUS "heston_calibrator_v2: C++17, no dependencies")
