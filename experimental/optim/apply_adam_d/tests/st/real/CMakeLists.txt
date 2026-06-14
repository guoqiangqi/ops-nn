# Copyright (c) 2026 Huawei Technologies Co., Ltd. CANN Open Software License 2.0.
# ApplyAdamD 真实 NPU ST runner (kernel 直调, ASC/bisheng, --npu-arch=dav-2201 = ascend910b)。
cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(aad_st_real LANGUAGES ASC CXX)
set(CMAKE_CXX_STANDARD 17)

set(ACL_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include")
set(KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../op_kernel")

add_executable(aad_st_real st_real_runner.asc)

target_include_directories(aad_st_real PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${KERNEL_DIR}
    ${ACL_INCLUDE_DIR}
)

target_link_libraries(aad_st_real PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
    ascendcl
)

target_compile_options(aad_st_real PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)
