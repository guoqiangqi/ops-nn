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
 * \file masked_scatter_v2_base.h
 * \brief tiling data struct
 */

#ifndef __MASKED_SCATTER_V2_BASE_H__
#define __MASKED_SCATTER_V2_BASE_H__

#include "kernel_operator.h"
namespace MaskedScatterV2NS {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
__aicore__ inline T CeilDiv(T a, T b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

template <typename T>
__aicore__ inline T CeilAlign(T a, T b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b * b;
}

template <typename T>
__aicore__ inline void CommonCopyIn(
    TQue<QuePosition::VECIN, BUFFER_NUM>& inQueueData, GlobalTensor<T>& selfGm, int64_t offset, int64_t tileLength)
{
    LocalTensor<T> xLocal = inQueueData.AllocTensor<T>();

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(tileLength * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<bool> padParams{false, 0, 0, 0};
    DataCopyPad(xLocal, selfGm[offset], copyParams, padParams);
    inQueueData.EnQue(xLocal);
}

}   
#endif