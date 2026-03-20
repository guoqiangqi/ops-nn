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
 * \file margin_ranking_loss_custom.cpp
 * \brief
 */

#include "arch35/margin_ranking_loss_custom.h"

template <uint32_t schMode>
__global__ __aicore__ void margin_ranking_loss_custom(GM_ADDR input1, GM_ADDR input2, GM_ADDR target, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MarginRankingLossCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(MarginRankingLossCustomTilingData, tilingData, tiling);

    // 场景1
    if constexpr (schMode == static_cast<uint32_t>(ELEMENTWISE_TPL_SCH_MODE_0)) {
        // Required when using additional workspace memory.
        // userWS serves as the user workspace passed to the kernel.
        AscendC::SetSysWorkspace(workspace);
        GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);
        if (userWS == nullptr) {
            return;
        }
        
        NsMarginRankingLossCustom::MarginRankingLossCustom op;
        op.Init(input1, input2, target, y, userWS, &tilingData);
        op.Process();
    }
}
