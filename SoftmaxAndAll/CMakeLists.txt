# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.
# You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
project(SoftmaxAndAll CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CANN 路径来源(不含任何硬编码默认值):
#   优先级: -DCANN_HOME=/path/to/cann > 环境变量 ASCEND_TOOLKIT_HOME(source /path/to/cann/set_env.sh 后自动设置)
if(NOT DEFINED CANN_HOME)
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME} AND NOT "$ENV{ASCEND_TOOLKIT_HOME}" STREQUAL "")
        set(CANN_HOME "$ENV{ASCEND_TOOLKIT_HOME}")
    endif()
endif()
if(NOT DEFINED CANN_HOME)
    message(FATAL_ERROR
        "CANN path not detected. Please run `source /path/to/cann/set_env.sh` first, "
        "or pass -DCANN_HOME=/path/to/cann explicitly.")
endif()
message(STATUS "SoftmaxAndAll use CANN: ${CANN_HOME}")

set(CANN_INCLUDE_DIR "${CANN_HOME}/include")
set(CANN_LIB_DIR "${CANN_HOME}/lib64")

foreach(HDR aclnnop/aclnn_softmax.h aclnnop/aclnn_all.h)
    if(NOT EXISTS "${CANN_INCLUDE_DIR}/${HDR}")
        message(FATAL_ERROR "${HDR} not found under ${CANN_INCLUDE_DIR}, check CANN_HOME")
    endif()
endforeach()

add_executable(softmax_and_all src/main.cpp)
target_include_directories(softmax_and_all PRIVATE
    "${CANN_INCLUDE_DIR}"
    "${CANN_INCLUDE_DIR}/aclnn") # bfloat16.h/hifloat8.h 内部以 "opdev/xxx.h" 引用同级头文件
target_link_directories(softmax_and_all PRIVATE "${CANN_LIB_DIR}")
target_link_libraries(softmax_and_all PRIVATE ascendcl opapi nnopbase c_sec)  # c_sec: CANN 头文件 inline 代码引用 memcpy_s(libc_sec.so 提供)
# 使用旧式 DT_RPATH(优先级高于环境变量 LD_LIBRARY_PATH), 防止运行时被环境中其他版本 CANN 的库路径抢占
target_link_options(softmax_and_all PRIVATE "-Wl,--disable-new-dtags")

# 将编译时确定的 CANN 库路径烧进 rpath, 保证可执行文件与编译所用 CANN 版本严格一致
set_target_properties(softmax_and_all PROPERTIES
    BUILD_RPATH "${CANN_LIB_DIR}"
    INSTALL_RPATH "${CANN_LIB_DIR}")
