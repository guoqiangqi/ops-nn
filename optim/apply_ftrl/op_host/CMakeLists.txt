# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
message(STATUS "=== Debug: start ops.optim.apply_ftrl.op_host.CMakeLists.txt ")

# adv_api/math/power_tiling.h 所在路径（OP_TILING_INCLUDE 默认未包含）。
# 该头文件提供 AscendC::GetPowerTmpBufferFactorSize，供 tiling 动态计算融合
# Power 的 sharedTmpBuffer 预留字节（apply_ftrl_tiling.cpp ComputeUbSplit）。
set(APPLY_FTRL_ASC_INCLUDE ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc/include)
list(APPEND OP_TILING_INCLUDE ${APPLY_FTRL_ASC_INCLUDE})

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE apply_ftrl ACLNNTYPE aclnn_inner)

# add_tiling_modules 只在 tiling target 首次创建时设 OP_TILING_INCLUDE（func.cmake），
# 若该 target 已被其他算子先创建则跳过，导致本算子 tiling 源码找不到 adv_api 头文件。
# 此处无条件补设（target 已存在时 target_include_directories 追加，不报错）。
if(TARGET ${OPHOST_NAME}_tiling_obj)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${APPLY_FTRL_ASC_INCLUDE})
endif()
