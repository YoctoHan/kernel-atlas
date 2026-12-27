cmake_minimum_required(VERSION 3.20)
option(SGEMM_HOST_ONLY "只构建 CPU 模拟测试，不需要 CUDA" OFF)
option(SGEMM_BUILD_TUNER "构建 K9/K10 调参程序（模板实例多，编译较慢）" OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80)
endif()

project(sgemm_lab LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
enable_testing()

include(cmake/forbid_fast_math.cmake)
string(TOUPPER "${CMAKE_BUILD_TYPE}" CONFIG_UPPER)
if(NOT SGEMM_HOST_ONLY)
  # 启用 CUDA 前先查，CUDAFLAGS 会成为 CMAKE_CUDA_FLAGS 的初值。
  forbid_fast_math("${CMAKE_CUDA_FLAGS} ${CMAKE_CUDA_FLAGS_${CONFIG_UPPER}} $ENV{CUDAFLAGS} $ENV{NVCC_APPEND_FLAGS} $ENV{NVCC_PREPEND_FLAGS}")
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # 显式固定优化级别，不启用 fast math。编译参数会原样写进评测元数据。
  set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -DNDEBUG")
  find_package(CUDAToolkit REQUIRED)

  # 每次构建都重新读取提交号，避免 CSV 记录过期的 SHA。
  set(GEN ${CMAKE_CURRENT_BINARY_DIR}/generated)
  add_custom_target(build_info ALL
    COMMAND ${CMAKE_COMMAND} -DOUT=${GEN}/build_info.hpp -DSRC=${CMAKE_CURRENT_SOURCE_DIR}
            "-DFLAGS=${CMAKE_CUDA_FLAGS} ${CMAKE_CUDA_FLAGS_${CONFIG_UPPER}} -std=c++17 sm_${CMAKE_CUDA_ARCHITECTURES}"
            -DNVCC=${CMAKE_CUDA_COMPILER_VERSION} -DBUILD=${CMAKE_BUILD_TYPE}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tools/build_info.cmake
    BYPRODUCTS ${GEN}/build_info.hpp VERBATIM)

  add_library(sgemm_kernels OBJECT src/registry.cu)
  function(sgemm_program name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE ${GEN})
    target_link_libraries(${name} PRIVATE CUDA::cublas)
    add_dependencies(${name} build_info)
  endfunction()
  sgemm_program(sgemm_test src/test_main.cu $<TARGET_OBJECTS:sgemm_kernels>)
  sgemm_program(sgemm_bench src/bench_main.cu $<TARGET_OBJECTS:sgemm_kernels>)
  add_test(NAME gpu_correctness_quick COMMAND sgemm_test --suite quick)
  set_tests_properties(gpu_correctness_quick PROPERTIES ENVIRONMENT "NVIDIA_TF32_OVERRIDE=0" LABELS gpu)

  if(SGEMM_BUILD_TUNER)
    file(GLOB TUNE_SHARDS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/tune/shard_*.cu)
    sgemm_program(sgemm_tune src/bench_main.cu src/tune/tune_registry.cu ${TUNE_SHARDS})
  endif()
endif()

# CPU 模拟：同一份内核与测试源码按普通 C++ 编译。
set(HOSTSIM_SRC ${CMAKE_CURRENT_BINARY_DIR}/hostsim)
foreach(f registry test_main)
  file(WRITE ${HOSTSIM_SRC}/${f}.cpp "#include \"${CMAKE_CURRENT_SOURCE_DIR}/src/${f}.cu\"\n")
endforeach()
add_executable(hostsim_test ${HOSTSIM_SRC}/registry.cpp ${HOSTSIM_SRC}/test_main.cpp)
target_compile_definitions(hostsim_test PRIVATE SGEMM_HOSTSIM)
target_include_directories(hostsim_test BEFORE PRIVATE tests/hostsim)
target_compile_options(hostsim_test PRIVATE -O2 -g -Wall -Wextra -fno-strict-aliasing
  -fsanitize=undefined,bounds -fno-sanitize-recover=all)
target_link_options(hostsim_test PRIVATE -fsanitize=undefined)
# 按变体分组、正反两种线程顺序各跑一遍，ctest -j 可并行。
set(SIM_a k01,k02,k03,k04,k05)
set(SIM_b k06_none,k06_t,k06_v,k06_tv,k06,k07,k08)
set(SIM_c k09,k09_a6000,k10,k10_a6000,k11)
set(SIM_d k10_sw1,k10_sw2,k10_sw4,k10_sw8,k10_split2,k10_split4,k10_split8)
foreach(g a b c d)
  foreach(order 0 1)
    add_test(NAME hostsim_${g}_reverse${order} COMMAND hostsim_test --variants ${SIM_${g}})
    set_tests_properties(hostsim_${g}_reverse${order} PROPERTIES LABELS host ENVIRONMENT HOSTSIM_REVERSE=${order})
  endforeach()
endforeach()

add_executable(host_unit tests/host_unit.cpp)
target_compile_definitions(host_unit PRIVATE SGEMM_HOSTSIM)
target_include_directories(host_unit BEFORE PRIVATE tests/hostsim)
add_test(NAME host_unit COMMAND host_unit)
set_tests_properties(host_unit PROPERTIES LABELS host)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME tools_unit COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tools.py)
  set_tests_properties(tools_unit PROPERTIES LABELS host)
endif()
