/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */ 
 
/*!
 * \file hard_sigmoid.cpp
 * \brief HardSigmoid 算子 kernel 入口
 *
 * 模板参数说明：
 *   - schMode: 调度模式（0=单缓冲, 1=双缓冲）
 */

#include "hard_sigmoid.h"

template <uint32_t schMode>
__global__ __aicore__ void hard_sigmoid(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(HardSigmoidTilingData);
    GET_TILING_DATA_WITH_STRUCT(HardSigmoidTilingData, tilingData, tiling);
    NsHardSigmoid::HardSigmoid<DTYPE_X> op;
    op.Init(x, y, &tilingData);
    op.Process();
}
