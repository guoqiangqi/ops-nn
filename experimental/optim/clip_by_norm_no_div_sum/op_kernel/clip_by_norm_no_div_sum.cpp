/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file clip_by_norm_no_div_sum.cpp
 * \brief ClipByNormNoDivSum kernel entry (arch22 / arch35).
 *
 * Template parameters map to ASCENDC_TPL_ARGS_DECL in
 * clip_by_norm_no_div_sum_tiling_key.h:
 *   - D_T_X:    input dtype (C_DT_FLOAT or C_DT_FLOAT16)
 *   - SCH_MODE: schedule-mode placeholder (iteration-1 only uses DEFAULT)
 *
 * Empty-input fast path: the tiling function sets blockDim=1 with
 * totalElems=0; the kernel returns early without touching any buffer.
 */
#include "clip_by_norm_no_div_sum.h"

template <typename D_T_X, uint32_t SCH_MODE>
__global__ __aicore__ void clip_by_norm_no_div_sum(
    GM_ADDR x, GM_ADDR greater_zeros, GM_ADDR select_ones, GM_ADDR maximum_ones,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ClipByNormNoDivSumTilingData);
    GET_TILING_DATA_WITH_STRUCT(ClipByNormNoDivSumTilingData, tilingData, tiling);

    if (tilingData.totalElems == 0U) {
        return;
    }

    if constexpr (SCH_MODE == CLIP_BY_NORM_NO_DIV_SUM_SCH_MODE_DEFAULT) {
        NsClipByNormNoDivSum::KernelClipByNormNoDivSum<D_T_X> op;
        op.Init(x, greater_zeros, select_ones, maximum_ones, y, &tilingData);
        op.Process();
    }
}
