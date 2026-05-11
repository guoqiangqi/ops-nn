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
#include "wts_arq.h"
#include "wts_arq_tiling_data.h"
#include "wts_arq_tiling_key.h"

template <typename D_T_X, int SCH_MODE>
__global__ __aicore__ void wts_arq(GM_ADDR w, GM_ADDR w_min, GM_ADDR w_max, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(WtsARQTilingData);
    GET_TILING_DATA_WITH_STRUCT(WtsARQTilingData, tilingData, tiling);

    if constexpr (SCH_MODE == WTS_ARQ_SCH_MODE_DEFAULT) {
        NsWtsARQ::KernelWtsARQ<D_T_X> op;
        op.Init(w, w_min, w_max, y, &tilingData);
        op.Process();
    }
}
