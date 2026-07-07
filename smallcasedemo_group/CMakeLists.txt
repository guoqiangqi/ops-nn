cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(conv2d_small LANGUAGES ASC CXX)

add_executable(conv2d_small
    conv2d_small.asc
    op_host/conv2d_tiling.cpp
)

target_include_directories(conv2d_small PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    /usr/local/Ascend/cann-9.1.0/x86_64-linux/asc/include/basic_api
    /usr/local/Ascend/cann-9.1.0/x86_64-linux/asc/include
)

target_link_directories(conv2d_small PRIVATE
    /usr/local/Ascend/cann-9.1.0/x86_64-linux/lib64
    /usr/local/Ascend/driver/lib64
    /usr/local/Ascend/driver/lib64/driver
    /usr/local/Ascend/driver/lib64/common
)

target_link_libraries(conv2d_small PRIVATE
    ascendc_runtime
    ascendcl
    tiling_api
    register
    platform
    unified_dlog
    c_sec
    mmpa
    profapi
    runtime
    m
)

target_compile_options(conv2d_small PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
