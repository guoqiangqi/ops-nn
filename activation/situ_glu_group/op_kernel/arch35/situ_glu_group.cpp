/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file arch35/situ_glu_group.cpp
 * \brief Kernel entry for SituGluGroup Arch35 (Ascend 950)
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "situ_glu_group_kernel.h"

using namespace AscendC;
#define SITU_GLU_GROUP_TILING_KEY 1000

extern "C" __global__ __aicore__ void situ_glu_group(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y,
                                                     GM_ADDR workspace, GM_ADDR tiling)
{
    if (TILING_KEY_IS(SITU_GLU_GROUP_TILING_KEY)) {
        GET_TILING_DATA_WITH_STRUCT(SituGluGroupTilingData, tilingDataIn, tiling);
        const SituGluGroupTilingData* __restrict__ tilingData = &tilingDataIn;
        TPipe pipe;
        SituGluGroupOp::SituGluGroupKernel<DTYPE_X> op;
        op.Init(x, weight, groupIndex, y, tilingData, &pipe);
        op.Process();
    }
}
