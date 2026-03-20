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
 * \file l1_loss_custom.cpp
 * \brief
 */

#include "kernel_operator.h"
#include "./arch35/l1_loss_custom_tiling_data.h"
#include "./arch35/l1_loss_custom_tiling_key.h"
#include "./arch35/l1_loss_custom.h"

template <uint32_t schMode>
__global__ __aicore__ void l1_loss_custom(GM_ADDR input, GM_ADDR target, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(L1LossCustomTilingData);
    GET_TILING_DATA_WITH_STRUCT(L1LossCustomTilingData, tilingData, tiling);
    
    // Required when using additional workspace memory.
    // userWS serves as the user workspace passed to the kernel.
    AscendC::SetSysWorkspace(workspace);
    GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    
    if constexpr (schMode == static_cast<uint32_t>(ELEMENTWISE_TPL_SCH_MODE_0)) {
        NsL1LossCustom::L1LossCustom op;
        op.Init(input, target, y, userWS, &tilingData);
        op.Process();
    }
}
