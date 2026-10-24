/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "situ_glu_group_grad.hpp"

using namespace AscendC;
// SituGluGroupGrad is an ascend950-only op; weight / group_index may be nullptr when not provided,
// grad_weight is always a valid (possibly empty when weight is absent) output buffer.
extern "C" __global__ __aicore__ void situ_glu_group_grad(GM_ADDR gradYGM, GM_ADDR xGM, GM_ADDR weightGM,
                                                          GM_ADDR groupIndexGM, GM_ADDR gradXGM, GM_ADDR gradWeightGM,
                                                          GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    GM_ADDR userspace = GetUserWorkspace(workspace);
    if (userspace == nullptr) {
        return;
    }
    TPipe pipe;
#if (ORIG_DTYPE_X == DT_FLOAT)
    if (TILING_KEY_IS(1)) {
        GET_TILING_DATA_WITH_STRUCT(SituGluGroupGradTilingData, tilingDataIn, tiling);
        const SituGluGroupGradTilingData* __restrict__ tilingData = &tilingDataIn;
        SituGluGroupGradOps::SituGluGroupGradBase<float> op(&pipe);
        op.Init(gradYGM, xGM, weightGM, groupIndexGM, gradXGM, gradWeightGM, tilingData);
        op.Process();
    }
#elif (ORIG_DTYPE_X == DT_FLOAT16)
    if (TILING_KEY_IS(1)) {
        GET_TILING_DATA_WITH_STRUCT(SituGluGroupGradTilingData, tilingDataIn, tiling);
        const SituGluGroupGradTilingData* __restrict__ tilingData = &tilingDataIn;
        SituGluGroupGradOps::SituGluGroupGradBase<half> op(&pipe);
        op.Init(gradYGM, xGM, weightGM, groupIndexGM, gradXGM, gradWeightGM, tilingData);
        op.Process();
    }
#elif (ORIG_DTYPE_X == DT_BF16)
    if (TILING_KEY_IS(1)) {
        GET_TILING_DATA_WITH_STRUCT(SituGluGroupGradTilingData, tilingDataIn, tiling);
        const SituGluGroupGradTilingData* __restrict__ tilingData = &tilingDataIn;
        SituGluGroupGradOps::SituGluGroupGradBase<bfloat16_t> op(&pipe);
        op.Init(gradYGM, xGM, weightGM, groupIndexGM, gradXGM, gradWeightGM, tilingData);
        op.Process();
    }
#endif
}
