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


#include "arch35/bnll_tiling_key.h"
#include "arch35/bnll_tiling_data.h"
#include "arch35/bnll.h"

template <typename D_T_X, int BUFFER_MODE>
__global__ __aicore__ void bnll(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(BnllTilingData);
    GET_TILING_DATA_WITH_STRUCT(BnllTilingData, tilingData, tiling);

    // All paths compute in float (fp32) for precision
    // D_T_X is the input type: float, half, or bfloat16_t
    NsBnll::KernelBnll<D_T_X, float, BUFFER_MODE> op;
    op.Init(x, y, &tilingData);
    op.Process();
}
