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
 * \file lars_v2_update.cpp
 * \brief LarsV2Update kernel entry (arch35 / Ascend950).
 *
 * Signature follows registry-invoke convention:
 *   inputs (6) -> output (1) -> workspace -> tiling
 *
 * Iteration-1 ships a single binary keyed by D_T_VAR = C_DT_FLOAT.
 */

#include "lars_v2_update.h"

template <typename D_T_VAR>
__global__ __aicore__ void lars_v2_update(
    GM_ADDR w, GM_ADDR g,
    GM_ADDR w_square_sum, GM_ADDR g_square_sum,
    GM_ADDR weight_decay, GM_ADDR learning_rate,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    REGISTER_TILING_DEFAULT(LarsV2UpdateTilingData);
    GET_TILING_DATA_WITH_STRUCT(LarsV2UpdateTilingData, tilingData, tiling);

    NsLarsV2Update::LarsV2Update<D_T_VAR> op;
    op.Init(w, g, w_square_sum, g_square_sum, weight_decay, learning_rate, y,
            &tilingData);
    op.Process();
}
