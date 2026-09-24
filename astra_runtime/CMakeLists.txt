cmake_minimum_required(VERSION 3.24)
project(ASTRA_Runtime LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES 86)
find_package(CUDAToolkit REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(Threads REQUIRED)
option(ASTRA_WITH_TORCH "Build LibTorch bridge when Torch_DIR is available" OFF)
add_library(astra STATIC
 src/tensor_parser.cpp src/tensor_registry.cpp src/operator_graph.cpp
 src/cuda_memory.cu src/cuda_dispatch.cu src/attention.cu src/mlp.cu
 src/normalization.cu src/vectorization.cu src/pruning.cpp src/cublas_backend.cu
 src/cublaslt_backend.cu src/neural_runtime.cpp src/validation.cpp
 src/resource_discovery.cpp src/provenance.cpp src/cudaq_bridge.cpp)
target_include_directories(astra PUBLIC include)
target_link_libraries(astra PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt OpenSSL::Crypto Threads::Threads)
set_target_properties(astra PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
add_executable(astra_runtime src/main.cpp)
target_link_libraries(astra_runtime PRIVATE astra)
add_executable(tensor_parser_test tests/tensor_parser_test.cpp)
target_link_libraries(tensor_parser_test PRIVATE astra)
add_executable(graph_test tests/graph_test.cpp)
target_link_libraries(graph_test PRIVATE astra)
add_executable(cublas_test tests/cublas_test.cu)
target_link_libraries(cublas_test PRIVATE astra)
