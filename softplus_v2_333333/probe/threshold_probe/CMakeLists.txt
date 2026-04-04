cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(softplus_v2_threshold_probe LANGUAGES ASC CXX)

add_executable(softplus_v2_threshold_probe softplus_v2_threshold.asc)

target_link_libraries(softplus_v2_threshold_probe PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

target_include_directories(softplus_v2_threshold_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_options(softplus_v2_threshold_probe PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)
