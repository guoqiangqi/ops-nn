# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)

if(UT_TEST_ALL OR OP_HOST_UT)
    # tiling 实现只在算子声明的 COMPUTE_UNIT 下编译（见算子根目录 CMakeLists.txt 的
    # COMPUTE_UNIT/TILING_DIR 配对），其他芯片上 opbuild 不会注册 tiling 接口，
    # 若仍编入 tiling 用例会在运行期调用到空函数指针，因此按当前芯片过滤。
    set(SWIGLU_HI_F4_QUANT_TILING_SOCS "ascend960dt" "ascend960pr")
    if("${ASCEND_COMPUTE_UNIT}" IN_LIST SWIGLU_HI_F4_QUANT_TILING_SOCS)
        add_modules_ut_sources(HOSTNAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    else()
        message(STATUS "swiglu_hi_f4_quant: skip tiling ut for soc [${ASCEND_COMPUTE_UNIT}]")
    endif()
    add_modules_ut_sources(HOSTNAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
endif()
