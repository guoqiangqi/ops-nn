# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# 算子输出 y/scale 为 HIFLOAT4/HIFLOAT4_SCALE，只有 CANN >= 9.3.0 的 opbuild 支持生成对应 aclnn；
# 低版本工具链上改用 aclnn_exclude（不生成 aclnn，仅生成算子原型），避免 opbuild 报
# "Dtype of y of op SwigluHiF4Quant is not support."。
set(SWIGLU_HI_F4_QUANT_MIN_CANN_VERSION "9.3.0")
set(SWIGLU_HI_F4_QUANT_ACLNN_TYPE "aclnn")
if(EXISTS "${ASCEND_DIR}/compiler/version.info")
    file(READ "${ASCEND_DIR}/compiler/version.info" SWIGLU_HI_F4_QUANT_VERSION_INFO)
    string(REGEX MATCH "Version=([0-9]+\\.[0-9]+\\.[0-9]+)" SWIGLU_HI_F4_QUANT_VERSION_MATCH
           "${SWIGLU_HI_F4_QUANT_VERSION_INFO}")
    if(SWIGLU_HI_F4_QUANT_VERSION_MATCH AND
       CMAKE_MATCH_1 VERSION_LESS SWIGLU_HI_F4_QUANT_MIN_CANN_VERSION)
        set(SWIGLU_HI_F4_QUANT_ACLNN_TYPE "aclnn_exclude")
        message(STATUS "swiglu_hi_f4_quant: CANN ${CMAKE_MATCH_1} < ${SWIGLU_HI_F4_QUANT_MIN_CANN_VERSION}, "
                       "use aclnn_exclude and skip aclnn generation.")
    endif()
else()
    message(WARNING "swiglu_hi_f4_quant: ${ASCEND_DIR}/compiler/version.info not found, keep aclnn generation.")
endif()

# 设置算子定义时支持的芯片类型
set(SUPPORT_COMPUTE_UNIT "ascend960dt" "ascend960pr")
# 设置每种芯片类型对应的tiling文件目录，即采用op_host目录下哪个文件夹下的tiling文件编译
set(SUPPORT_TILING_DIR "arch35" "arch35")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE swiglu_hi_f4_quant
                    ACLNNTYPE ${SWIGLU_HI_F4_QUANT_ACLNN_TYPE} COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
                    TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE)
