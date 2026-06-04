cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(conv2d_baseline LANGUAGES ASC CXX)

add_executable(conv2d_baseline
    conv2d.asc
    op_host/conv2d_tiling.cpp
)

target_include_directories(conv2d_baseline PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    /home/hanrui/workspaces/cann-9.0.0/x86_64-linux/asc/include/basic_api
    /home/hanrui/workspaces/cann-9.0.0/x86_64-linux/asc/include
)

target_link_libraries(conv2d_baseline PRIVATE
    intf_pub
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

target_compile_options(conv2d_baseline PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
