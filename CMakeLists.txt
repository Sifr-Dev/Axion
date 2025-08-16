cmake_minimum_required(VERSION 3.20)
project(Axion VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(AXION_CUDA "Build the hand-written CUDA backend (requires nvcc)" OFF)
option(AXION_BUILD_TESTS "Build the test suite" ON)
set(AXION_CUDA_ARCH "89" CACHE STRING "CUDA architectures (sm_XX list)")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

add_library(axion_core STATIC
  src/tensor.cpp
  src/quant.cpp
  src/model.cpp
  src/kernels_cpu.cpp
  src/backend.cpp
  src/backend_cpu.cpp
  src/engine.cpp
)
target_include_directories(axion_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(axion_core PRIVATE -Wall -Wextra -Wpedantic)

if(AXION_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_ARCHITECTURES ${AXION_CUDA_ARCH})
  add_library(axion_cuda STATIC
    src/cuda/kernels.cu
    src/cuda/backend_cuda.cu
  )
  target_include_directories(axion_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(axion_cuda PUBLIC CUDA::cudart)
  target_compile_definitions(axion_cuda PUBLIC AXION_CUDA=1)
  # --ptxas-options=-v is noisy in CI logs; keep it opt-in.
  target_compile_options(axion_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  target_link_libraries(axion_core PUBLIC axion_cuda)
  target_compile_definitions(axion_core PUBLIC AXION_CUDA=1)
else()
  target_sources(axion_core PRIVATE src/backend_stub.cpp)
endif()

foreach(tool axion_run axion_quality axion_bench axion_parity)
  add_executable(${tool} tools/${tool}.cpp)
  target_link_libraries(${tool} PRIVATE axion_core)
  target_compile_options(${tool} PRIVATE -Wall -Wextra)
endforeach()

if(AXION_BUILD_TESTS)
  enable_testing()
  add_executable(axion_tests tests/test_axion.cpp)
  target_link_libraries(axion_tests PRIVATE axion_core)
  target_compile_options(axion_tests PRIVATE -Wall -Wextra)

  foreach(name kernels quant model e2e)
    add_test(NAME ${name} COMMAND axion_tests ${name})
    set_tests_properties(${name} PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endforeach()
  if(AXION_CUDA)
    add_test(NAME cuda COMMAND axion_tests cuda)
    set_tests_properties(cuda PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  set_tests_properties(e2e PROPERTIES TIMEOUT 120)
  if(AXION_CUDA)
    set_tests_properties(cuda PROPERTIES TIMEOUT 180)
  endif()
endif()
