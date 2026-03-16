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
 * \file sigmoid_cross_entropy_with_logits.cpp
 * \brief
 */
#include "sigmoid_cross_entropy_with_logits.h"

#ifndef DTYPE_LOGITS
#define DTYPE_LOGITS float
#endif


template <uint32_t schMode>
__global__ __aicore__ void sigmoid_cross_entropy_with_logits(
    GM_ADDR logits, GM_ADDR labels, GM_ADDR loss, GM_ADDR workspace, GM_ADDR tiling) 
{
    REGISTER_TILING_DEFAULT(SigmoidCrossEntropyWithLogitsTilingData);
    GET_TILING_DATA_WITH_STRUCT(SigmoidCrossEntropyWithLogitsTilingData, tilingData, tiling);
    NsSigmoidCrossEntropyWithLogits::SigmoidCrossEntropyWithLogits<DTYPE_LOGITS> op;
    op.Init(logits, labels, loss, &tilingData);
    op.Process();
    
}