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
 * \file nll_loss.cpp
 * \brief NLLLoss kernel entry (ascend910b)
 */
#include "nll_loss.h"

template <uint32_t schMode>
__global__ __aicore__ void nll_loss(GM_ADDR x, GM_ADDR target, GM_ADDR weight, GM_ADDR y, GM_ADDR total_weight,
                                    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(NLLLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(NLLLossTilingData, tilingData, tiling);
    NsNLLLoss::NLLLoss<DTYPE_X, DTYPE_TARGET, schMode> op;
    op.Init(x, target, weight, y, total_weight, workspace, &tilingData);
    op.Process();
}
