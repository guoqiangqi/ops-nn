# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

# Conv3Dv2Probe: conv3dv2 通路拆解探针工程(AscendC <<<>>> 直调, 无 aclnn/libopapi 依赖)
# 模板来源: AicStlPort/demo_addop(已在 950PR 验证) + examples/fast_kernel_launch_example(case7 tiling 先例)

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)
project(Conv3Dv2Probe LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 架构目录探测(与 demo_addop 一致)
if(EXISTS "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
    set(ARCH_DIR "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
else()
    set(ARCH_DIR "$ENV{ASCEND_HOME_PATH}/x86_64-linux")
endif()

# 仓库根(case7 需要仓库内 conv 头与 tiling 引擎源; 本工程位于仓内 Conv3Dv2Probe/)
set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")

# opbase 定位(log/log.h、error_util.h 等来自 ops-base 仓; 优先用整包构建时已下载的 third_party/opbase)
if(DEFINED ENV{OPBASE_DIR})
    set(OPBASE_PATH "$ENV{OPBASE_DIR}")
elseif(EXISTS "${REPO_ROOT}/third_party/opbase/pkg_inc")
    set(OPBASE_PATH "${REPO_ROOT}/third_party/opbase")
elseif(EXISTS "${REPO_ROOT}/../ops-base/pkg_inc")
    set(OPBASE_PATH "${REPO_ROOT}/../ops-base")
else()
    message(FATAL_ERROR
        "opbase not found: case7 的 tiling 引擎源依赖 log/log.h(位于 ops-base 仓).\n"
        "请满足其一:\n"
        "  1) 用整包构建时已下载的 ${REPO_ROOT}/third_party/opbase(整包编过即存在);\n"
        "  2) 克隆 https://gitcode.com/cann/opbase.git 并 checkout 67c9a43c 后设 OPBASE_DIR 环境变量;\n"
        "  3) 或临时移走 op_host/conv3dv2_direct.asc 与 op_host/conv3dv2_st_direct.asc 并从 "
        "add_executable 删除之 + 删除本条(仅放弃 case7/9/10/11).")
endif()
message(STATUS "Conv3Dv2Probe use opbase: ${OPBASE_PATH}")

# case7/case9-11 kernel 头依赖 CANN 安装包自带的 conv3d_v2 impl 树(fast_kernel 先例), 缺失则明确报错
if(NOT EXISTS "$ENV{ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/conv3d_v2/arch35")
    message(FATAL_ERROR
        "CANN builtin conv3d_v2 impl dir not found: "
        "$ENV{ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/conv3d_v2/arch35\n"
        "case7/9/10/11 的 kernel 头解析依赖该目录(仓库 op_kernel 布局下相对 include 不成立).\n"
        "请确认 CANN 为完整 toolkit 安装(含 opp/built-in); 或放弃 case7/9/10/11: 删除 "
        "op_host/conv3dv2_direct.asc 与 op_host/conv3dv2_st_direct.asc\n"
        "并从 add_executable 中去掉它们与 CONV3D_TILING_SOURCES.")
endif()

# case7 tiling 引擎源(9 个, 逐字照抄 fast_kernel_launch_example/ascend950/CMakeLists.txt:11-24)
# case9/10/11(conv3dv2_st_direct.asc) 与 case7 共用同一套 tiling 引擎源与 include 路径
set(CONV3D_TILING_DIR "${REPO_ROOT}/conv/conv3d_v2/op_host/op_tiling/arch35")
set(COMMON_TILING_DIR "${REPO_ROOT}/conv/common/op_host/op_tiling/arch35")
set(CONV3D_TILING_SOURCES
    "${CONV3D_TILING_DIR}/conv3d_v2_api_tiling.cpp"
    "${CONV3D_TILING_DIR}/conv3d_v2_base_tiling_template_tilingkey.cpp"
    "${COMMON_TILING_DIR}/conv_api_tiling_algorithm_base.cpp"
    "${COMMON_TILING_DIR}/conv_api_tiling_algorithm_BBmode.cpp"
    "${COMMON_TILING_DIR}/conv_api_tiling_algorithm_HWmode.cpp"
    "${COMMON_TILING_DIR}/conv_api_tiling_algorithm_Mmode.cpp"
    "${COMMON_TILING_DIR}/conv_api_tiling_base.cpp"
    "${COMMON_TILING_DIR}/conv_api_tiling_util.cpp"
    "${COMMON_TILING_DIR}/conv_base_numblocks_decision.cpp"
)
# tiling 源为 host C++, 但须由 ASC(bisheng --npu-arch) 编译(fast_kernel 先例的 add_sources 同款做法)
set_source_files_properties(${CONV3D_TILING_SOURCES} PROPERTIES LANGUAGE ASC)

add_executable(conv3dprobe
    op_host/probe_main.asc
    op_host/conv3dv2_direct.asc
    op_host/conv3dv2_st_direct.asc
    ${CONV3D_TILING_SOURCES}
)

target_include_directories(conv3dprobe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ARCH_DIR}/include
    $ENV{ASCEND_HOME_PATH}/include          # host 侧 platform_ascendc.h 等
    $ENV{ASCEND_HOME_PATH}/asc/include      # conv kernel 头(kernel_common.h 等)
    # ---- case7: conv kernel 头必须用 CANN 安装包自带的 conv3d_v2 impl 树(布局自洽:
    #      arch35/conv3d_v2.h 的 "../../common/arch35/..." 相对 include 只在安装布局下成立,
    #      fast_kernel 先例同款; 仓库 op_kernel 目录不可用于 kernel 头解析) ----
    "$ENV{ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/conv3d_v2"
    "$ENV{ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/conv3d_v2/arch35"
    $ENV{ASCEND_HOME_PATH}/asc/include          # asc_devkit_version.h / kernel_common.h 等
    ${ARCH_DIR}/include/version                 # asc_devkit_version.h(fast_kernel 先例同款解析位置)
    # ---- case7: tiling 引擎源(仓库侧) ----
    ${REPO_ROOT}
    ${REPO_ROOT}/conv                       # "common/op_host/..." 以 conv/ 为解析基准(ascend.cmake:69 同款)
    ${REPO_ROOT}/conv/common/op_kernel/arch35
    ${REPO_ROOT}/conv/common/op_host/op_tiling/arch35
    ${REPO_ROOT}/conv/conv3d_v2/op_host/op_tiling/arch35
    ${REPO_ROOT}/common/inc
    ${REPO_ROOT}/common/inc/op_host
    ${REPO_ROOT}/common/inc/op_host/bank_mgr
    ${OPBASE_PATH}/include
    ${OPBASE_PATH}/include/op_common
    ${OPBASE_PATH}/include/op_common/op_host
    ${OPBASE_PATH}/include/op_common/op_graph
    ${OPBASE_PATH}/pkg_inc
    ${OPBASE_PATH}/pkg_inc/op_common
    ${OPBASE_PATH}/pkg_inc/op_common/op_host
    ${OPBASE_PATH}/pkg_inc/op_common/op_graph
    $ENV{ASCEND_HOME_PATH}/include/op_common
)

target_link_directories(conv3dprobe PRIVATE
    ${ARCH_DIR}/lib64
    $ENV{ASCEND_HOME_PATH}/lib64
)

target_link_libraries(conv3dprobe PRIVATE
    ascendcl tiling_api register platform unified_dlog runtime dl m graph_base c_sec
)

# Ascend950 (DAV_3510) 目标架构; CXX 侧与 CANN 预编译库 ABI 对齐
target_compile_options(conv3dprobe PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
    $<$<COMPILE_LANGUAGE:CXX>:-D_GLIBCXX_USE_CXX11_ABI=0>
)

# 使用旧式 DT_RPATH(优先级高于环境变量 LD_LIBRARY_PATH), 防止运行时被环境中其他版本 CANN 的库路径抢占
target_link_options(conv3dprobe PRIVATE "-Wl,--disable-new-dtags")

# 将编译时确定的库路径烧进 rpath, 保证可执行文件与编译所用版本严格一致
set_target_properties(conv3dprobe PROPERTIES
    BUILD_RPATH "$ENV{ASCEND_HOME_PATH}/lib64"
    INSTALL_RPATH "$ENV{ASCEND_HOME_PATH}/lib64")
