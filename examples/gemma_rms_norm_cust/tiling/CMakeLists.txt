# gemma_rms_norm_cust — tiling host UT 独立构建
#
# Phase 5 重做版：原单一 test_tiling.cpp 拆分为 9 份独立 main，每份覆盖
# 一个 host 自由函数 / 端到端流程。完整列表见 verify/ 目录下 test_*.cpp。
#
# 用法：
#   mkdir -p build && cd build
#   cmake -DCMAKE_BUILD_TYPE=Debug ..
#   cmake --build . -j
#   ctest --output-on-failure
#
# 等价直跑：cd build && ./test_tiling_e2e  (任一 test_*)

cmake_minimum_required(VERSION 3.14)
project(gemma_rms_norm_cust_tiling_ut CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "Build type" FORCE)
endif()

add_compile_options(-Wall -Wextra -Wno-unused-parameter -Wno-unused-variable -fno-omit-frame-pointer)

# tiling 静态库：纯 host 代码，无 CANN 依赖
add_library(gemma_rms_norm_cust_tiling_host STATIC
    gemma_rms_norm_cust_tiling.cpp
)
target_include_directories(gemma_rms_norm_cust_tiling_host
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
)

# verify/ 下 9 份独立 main：每份单独编一个 executable
set(VERIFY_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../verify)
set(TEST_BINARIES
    test_pad_and_squeeze
    test_find_split_axis
    test_multicore_split
    test_precompute_input_strides
    test_drop_size_one_axes
    test_fuse_consecutive
    test_pad_leading_a
    test_pad_ara_if_pure_a
    test_tiling_e2e
)

enable_testing()
foreach(tname IN LISTS TEST_BINARIES)
    add_executable(${tname} ${VERIFY_DIR}/${tname}.cpp)
    target_link_libraries(${tname} PRIVATE gemma_rms_norm_cust_tiling_host)
    target_include_directories(${tname} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${VERIFY_DIR}
    )
    add_test(NAME ${tname} COMMAND ${tname})
endforeach()
