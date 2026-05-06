/**
 * This file is a part of the CANN Open Software.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "arch35/hard_swish_v2.h"

template <uint32_t schMode>
__global__ __aicore__ void hard_swish_v2(GM_ADDR x, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(HardSwishV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(HardSwishV2TilingData, tilingData, tiling);
    NsHardSwishV2::HardSwishV2<DTYPE_X> op;
    op.Init(x, z, &tilingData);
    op.Process();
}
