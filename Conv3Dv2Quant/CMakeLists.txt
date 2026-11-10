# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
project(Conv3Dv2Quant CXX)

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
message(STATUS "Conv3Dv2Quant use CANN: ${CANN_HOME}")

set(CANN_INCLUDE_DIR "${CANN_HOME}/include")
set(CANN_LIB_DIR "${CANN_HOME}/lib64")

# ---------------- 可选: 自定义算子(host opapi)库模式 ----------------
# 背景: 整包不便搬运、编译机资源有限时, 可只编译 host 侧的 libcust_opapi.so
# (含 NDHWC 放开的 aclnnQuantConvolution 实现), 完全跳过 kernel 编译:
#   cd /path/to/ops-nn && mkdir -p build && cd build
#   cmake -DENABLE_CCACHE=TRUE -DENABLE_OP_KERNEL=FALSE -DPREPROCESS_ONLY=ON ..
#   python3 ../scripts/util/dependency_parser.py --ops convolution_forward -p "$(pwd)"
#   cmake -DENABLE_CUSTOM=TRUE -DVENDOR_NAME=ndhwc -DASCEND_OP_NAME=convolution_forward \
#         -DENABLE_BINARY=FALSE -DENABLE_PACKAGE=FALSE -DENABLE_GEN_ACLNN=ON -DPREPROCESS_ONLY=OFF ..
#   cmake -DENABLE_CUSTOM=TRUE -DVENDOR_NAME=ndhwc -DASCEND_OP_NAME=convolution_forward \
#         -DENABLE_BINARY=FALSE -DENABLE_PACKAGE=FALSE -DENABLE_GEN_ACLNN=OFF -DPREPROCESS_ONLY=OFF ..
#   cmake --build . --target cust_opapi -j     # 产物: libcust_opapi.so, 无任何 kernel 编译
# 消费方式(两种, 二选一):
#   模式A(随包携带, 推荐): -DCUST_OPP_LIB_DIR=<含 libcust_opapi.so 的目录>
#     libcust_opapi.so 与 conv3dquant_test 放同一目录(rpath 含 $ORIGIN), 目标机零安装;
#   模式B(vendor 安装): -DCUST_OPP_ROOT=<CANN>/opp/vendors/<name>_nn 或缺省自动探测
#     ${CANN_HOME}/opp/vendors/*_nn 下含 libcust_opapi.so 的目录(需在编译机安装 .run).
# 两种模式下 cust_opapi 均排在 opapi 之前: aclnnQuantConvolution/aclnnQuantConvolutionWeightNz
# 等符号优先绑定 vendor 库实现; opapi 仍保留(l0op/aclnnNpuFormatCastCalculateSizeAndFormat 等运行时符号).
if(NOT DEFINED CUST_OPP_LIB_DIR)
    set(CUST_OPP_LIB_DIR "")
endif()
if(NOT DEFINED CUST_OPP_ROOT)
    set(CUST_OPP_ROOT "")
endif()
if("${CUST_OPP_LIB_DIR}" STREQUAL "" AND "${CUST_OPP_ROOT}" STREQUAL "")
    file(GLOB _cust_dirs "${CANN_HOME}/opp/vendors/*_nn")
    foreach(_d ${_cust_dirs})
        if(EXISTS "${_d}/op_api/lib/libcust_opapi.so")
            set(CUST_OPP_ROOT "${_d}")
            break()
        endif()
    endforeach()
endif()

add_executable(conv3dquant_test src/main.cpp)
target_include_directories(conv3dquant_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/inc"
    "${CANN_INCLUDE_DIR}"
    "${CANN_INCLUDE_DIR}/aclnn"       # bfloat16.h/common_types.h 等头文件内部以 "opdev/xxx.h" 引用同级头文件
    "${CANN_INCLUDE_DIR}/aclnnop") # aclnn_util.h 位于 CANN 的 aclnnop 目录下
target_link_directories(conv3dquant_test PRIVATE "${CANN_LIB_DIR}")

if(NOT "${CUST_OPP_LIB_DIR}" STREQUAL "")
    message(STATUS "Conv3Dv2Quant use custom opapi lib: ${CUST_OPP_LIB_DIR}/libcust_opapi.so (随包携带, rpath=\$ORIGIN)")
    target_link_directories(conv3dquant_test PRIVATE "${CUST_OPP_LIB_DIR}")
    target_link_libraries(conv3dquant_test PRIVATE cust_opapi opapi opapi_math ascendcl nnopbase c_sec)
    set(_rpath_dirs "$ORIGIN:${CANN_LIB_DIR}")
elseif(NOT "${CUST_OPP_ROOT}" STREQUAL "")
    message(STATUS "Conv3Dv2Quant use custom opapi lib: ${CUST_OPP_ROOT}/op_api/lib/libcust_opapi.so (vendor 安装)")
    target_include_directories(conv3dquant_test PRIVATE "${CUST_OPP_ROOT}/op_api/include")
    target_link_directories(conv3dquant_test PRIVATE "${CUST_OPP_ROOT}/op_api/lib")
    target_link_libraries(conv3dquant_test PRIVATE cust_opapi opapi opapi_math ascendcl nnopbase c_sec)
    set(_rpath_dirs "${CUST_OPP_ROOT}/op_api/lib:${CANN_LIB_DIR}")
else()
    message(STATUS "Conv3Dv2Quant use built-in opapi(libopapi.so, 需 CANN 已含 NDHWC 放开能力)")
    target_link_libraries(conv3dquant_test PRIVATE ascendcl opapi nnopbase c_sec)  # c_sec: memcpy_s(libc_sec.so)
    set(_rpath_dirs "${CANN_LIB_DIR}")
endif()

# 使用旧式 DT_RPATH(优先级高于环境变量 LD_LIBRARY_PATH), 防止运行时被环境中其他版本 CANN 的库路径抢占
target_link_options(conv3dquant_test PRIVATE "-Wl,--disable-new-dtags")

# 将编译时确定的库路径烧进 rpath, 保证可执行文件与编译所用版本严格一致
# (模式A: $ORIGIN 保证 libcust_opapi.so 随包放置即可被加载, 不依赖目标机目录结构)
set_target_properties(conv3dquant_test PROPERTIES
    BUILD_RPATH "${_rpath_dirs}"
    INSTALL_RPATH "${_rpath_dirs}")
