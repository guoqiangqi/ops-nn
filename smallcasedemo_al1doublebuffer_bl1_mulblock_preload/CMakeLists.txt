cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(conv2d_small_al1db_bl1mb_preload LANGUAGES ASC CXX)

add_executable(conv2d_small_al1db_bl1mb_preload
    conv2d_small.asc
    op_host/conv2d_tiling.cpp
)

target_include_directories(conv2d_small_al1db_bl1mb_preload PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    /home/hanrui/workspaces/cann-9.0.0/x86_64-linux/asc/include/basic_api
    /home/hanrui/workspaces/cann-9.0.0/x86_64-linux/asc/include
)

target_link_libraries(conv2d_small_al1db_bl1mb_preload PRIVATE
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

target_link_directories(conv2d_small_al1db_bl1mb_preload PRIVATE
    /home/hanrui/workspaces/cann-9.0.0/lib64
)

target_link_options(conv2d_small_al1db_bl1mb_preload PRIVATE
    -Wl,--allow-shlib-undefined
)

target_compile_options(conv2d_small_al1db_bl1mb_preload PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
