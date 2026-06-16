/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file minicpm_scaled_add_rms_norm.cpp
 * \brief
 */
#include "minicpm_scaled_add_rms_norm.h"
#include "minicpm_scaled_add_rms_norm_split_d.h"
#include "minicpm_scaled_add_rms_norm_merge_n.h"
#include "minicpm_scaled_add_rms_norm_multi_n.h"
#include "minicpm_scaled_add_rms_norm_single_n.h"

using namespace AscendC;

#define GENERAL_OP_IMPL(templateClass, ...)              \
    do {                                                 \
        templateClass<__VA_ARGS__> op(&pipe);            \
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData); \
        op.Process();                                    \
    } while (0)

extern "C" __global__ __aicore__ void minicpm_scaled_add_rms_norm(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, GM_ADDR x, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(10)) {
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNorm, half);
    } else if (TILING_KEY_IS(20)) {
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNorm, float);
    } else if (TILING_KEY_IS(30)) {
#if !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003)
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNorm, bfloat16_t);
#endif
    } else if (TILING_KEY_IS(11)) {
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNormSplitD, half);
    } else if (TILING_KEY_IS(21)) {
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNormSplitD, float);
    } else if (TILING_KEY_IS(31)) {
#if !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003)
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNormSplitD, bfloat16_t);
#endif
    } else if (TILING_KEY_IS(12)) {
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNormMergeN, half);
    } else if (TILING_KEY_IS(22)) {
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNormMergeN, float);
    } else if (TILING_KEY_IS(32)) {
#if !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003)
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNormMergeN, bfloat16_t);
#endif
    } else if (TILING_KEY_IS(13)) {
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNormSingleN, half);
    } else if (TILING_KEY_IS(23)) {
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNormSingleN, float);
    } else if (TILING_KEY_IS(33)) {
#if !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003)
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNormSingleN, bfloat16_t);
#endif
    } else if (TILING_KEY_IS(14)) {
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNormMultiN, half);
    } else if (TILING_KEY_IS(34)) {
        GENERAL_OP_IMPL(KernelMinicpmScaledAddRmsNormMultiN, bfloat16_t);
    }
}