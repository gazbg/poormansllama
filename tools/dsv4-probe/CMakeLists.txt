# Stand-alone project for the DeepSeek-V4 probes: builds the vendored llama.cpp (CPU only by default) and route-trace.
#   cmake -S tools/dsv4-probe -B build/dsv4-probe/cpu -DGGML_CUDA=OFF
#   cmake --build build/dsv4-probe/cpu --config Release --target route-trace -j
cmake_minimum_required(VERSION 3.20)
project(dsv4_probe C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# the vendored tree is a sub-project here, so its LLAMA_BUILD_* options default to OFF; keep it that way
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../../third_party/llama.cpp llama.cpp)

add_executable(route-trace route-trace.cpp)
target_link_libraries(route-trace PRIVATE llama ggml)
