cmake_minimum_required(VERSION 3.20)
project(px_autoframer_ml LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(PX_BUILD_PYTHON_BINDING "Build the pybind11 ball interpolator module" ON)

find_package(Torch REQUIRED)
add_subdirectory(ball_correction/runtime/cpp)
