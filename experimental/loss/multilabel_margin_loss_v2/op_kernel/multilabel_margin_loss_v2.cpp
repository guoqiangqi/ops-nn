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

/**
 * \file multilabel_margin_loss_v2.cpp
 * \brief MultilabelMarginLoss kernel entry. Dispatches per-dtype template
 *        instantiations selected via tiling key (schMode).
 */

#include "multilabel_margin_loss_v2.h"

template <uint32_t schMode>
__global__ __aicore__ void multilabel_margin_loss_v2(GM_ADDR self_input, GM_ADDR target_input,
                                                      GM_ADDR out, GM_ADDR is_target,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MultilabelMarginLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(MultilabelMarginLossTilingData, tilingData, tiling);

    if constexpr (schMode == MML_TPL_SCH_MODE_FP32) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::MultilabelMarginLoss<float> op;
        op.Init(self_input, target_input, out, is_target, workspace, &tilingData, &pipe);
        op.Process();
    }
    if constexpr (schMode == MML_TPL_SCH_MODE_FP16) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::MultilabelMarginLoss<half> op;
        op.Init(self_input, target_input, out, is_target, workspace, &tilingData, &pipe);
        op.Process();
    }
    if constexpr (schMode == MML_TPL_SCH_MODE_BF16) {
        AscendC::TPipe pipe;
        NsMultilabelMarginLoss::MultilabelMarginLoss<bfloat16_t> op;
        op.Init(self_input, target_input, out, is_target, workspace, &tilingData, &pipe);
        op.Process();
    }
}
