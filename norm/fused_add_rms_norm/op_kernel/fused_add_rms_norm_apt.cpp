/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_add_rms_norm.cpp
 * \brief
 */
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#include "arch35/fused_add_rms_norm_regbase.h"
#include "arch35/fused_add_rms_norm_regbase_split_d.h"
#else
#include "fused_add_rms_norm.h"
#include "fused_add_rms_norm_split_d.h"
#include "fused_add_rms_norm_merge_n.h"
#include "fused_add_rms_norm_multi_n.h"
#include "fused_add_rms_norm_single_n.h"
#endif

using namespace AscendC;

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
#define REGBASE_OP_IMPL(templateClass, dataType)               \
    do {                                                       \
        FusedAddRmsNorm::templateClass<dataType> op(&pipe);    \
        op.Init(x1, x2, gamma, y, rstd, x, &tilingDataIn);     \
        op.Process();                                          \
    } while (0)

__aicore__ inline void RunRegbaseKernel(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, GM_ADDR x, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GET_TILING_DATA_WITH_STRUCT(FusedAddRMSNormRegbaseTilingData, tilingDataIn, tiling);
    if (TILING_KEY_IS(1)) {
        REGBASE_OP_IMPL(KernelFusedAddRmsNormRegBase, half);
    } else if (TILING_KEY_IS(2)) {
        REGBASE_OP_IMPL(KernelFusedAddRmsNormRegBase, float);
    } else if (TILING_KEY_IS(3)) {
        REGBASE_OP_IMPL(KernelFusedAddRmsNormRegBase, bfloat16_t);
    } else if (TILING_KEY_IS(1001)) {
        REGBASE_OP_IMPL(KernelFusedAddRmsNormRegBaseSplitD, half);
    } else if (TILING_KEY_IS(1002)) {
        REGBASE_OP_IMPL(KernelFusedAddRmsNormRegBaseSplitD, float);
    } else if (TILING_KEY_IS(1003)) {
        REGBASE_OP_IMPL(KernelFusedAddRmsNormRegBaseSplitD, bfloat16_t);
    }
}
#else
#define GENERAL_OP_IMPL(templateClass, dataType)              \
    do {                                                      \
        templateClass<dataType> op(&pipe);                    \
        op.Init(x1, x2, gamma, y, rstd, x, &tilingData);      \
        op.Process();                                         \
    } while (0)

__aicore__ inline void RunGeneralKernel(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, GM_ADDR x, GM_ADDR tiling)
{
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(10)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNorm, half);
    } else if (TILING_KEY_IS(20)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNorm, float);
    } else if (TILING_KEY_IS(30)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNorm, bfloat16_t);
    } else if (TILING_KEY_IS(11)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNormSplitD, half);
    } else if (TILING_KEY_IS(21)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNormSplitD, float);
    } else if (TILING_KEY_IS(31)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNormSplitD, bfloat16_t);
    } else if (TILING_KEY_IS(12)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNormMergeN, half);
    } else if (TILING_KEY_IS(22)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNormMergeN, float);
    } else if (TILING_KEY_IS(32)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNormMergeN, bfloat16_t);
    } else if (TILING_KEY_IS(13)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNormSingleN, half);
    } else if (TILING_KEY_IS(23)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNormSingleN, float);
    } else if (TILING_KEY_IS(33)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNormSingleN, bfloat16_t);
    } else if (TILING_KEY_IS(14)) {
        GENERAL_OP_IMPL(KernelFusedAddRmsNormMultiN, half);
    }
}
#endif

extern "C" __global__ __aicore__ void fused_add_rms_norm(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, GM_ADDR x, GM_ADDR workspace, GM_ADDR tiling)
{
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
    RunRegbaseKernel(x1, x2, gamma, y, rstd, x, tiling);
#else
    RunGeneralKernel(x1, x2, gamma, y, rstd, x, tiling);
#endif
}
