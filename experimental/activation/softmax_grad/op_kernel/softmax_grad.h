/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * either express or implied, including but not limited to non-infringement, merchantability,
 * or fitness for a particular purpose.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file softmax_grad.h
 * \brief SoftmaxGrad aicore kernel head file
 */

#ifndef SOFTMAX_GRAD_H
#define SOFTMAX_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include <type_traits>

namespace SoftmaxGrad {

using namespace AscendC;

#include "softmax_grad_tiling_data.h"

constexpr int32_t MAX_UB_SIZE    = 192 * 1024;
constexpr int32_t MAX_TILE_ELEM  = 1024;

template <typename T>
class SoftmaxGradND
{
public:
    TPipe pipe;
    __aicore__ inline SoftmaxGradND() {}

    __aicore__ inline void Init(GM_ADDR gradSoftmax,
                                GM_ADDR softmax,
                                GM_ADDR gradX,
                                GM_ADDR workspace,
                                const SoftmaxGradTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessRow(int64_t rowIndex);

private:
    // UB
    TBuf<QuePosition::VECCALC> ubTBuf;
    LocalTensor<uint8_t> tmpU8;

    // Local buffers
    LocalTensor<T>      dyT;
    LocalTensor<T>      yT;
    LocalTensor<float>  dyF;
    LocalTensor<float>  yF;

    // GM
    GlobalTensor<T> gradSoftmaxGm;
    GlobalTensor<T> softmaxGm;
    GlobalTensor<T> gradXGm;

    // tiling
    int64_t  batchSize = 0;
    int64_t  lastDimSize = 0;
    uint32_t needCoreNumber = 1;
    int32_t  tileSize = MAX_TILE_ELEM;

    // offsets
    int32_t elemTBytes = 0;
    int32_t elemFBytes = 0;

    int32_t blockIdx = 0;
};

template <typename T>
__aicore__ inline void SoftmaxGradND<T>::Init(GM_ADDR gradSoftmax,
                                             GM_ADDR softmax,
                                             GM_ADDR gradX,
                                             GM_ADDR workspace,
                                             const SoftmaxGradTilingData* tilingData)
{
    (void)workspace;

    gradSoftmaxGm.SetGlobalBuffer((__gm__ T*)gradSoftmax);
    softmaxGm.SetGlobalBuffer((__gm__ T*)softmax);
    gradXGm.SetGlobalBuffer((__gm__ T*)gradX);

    batchSize      = tilingData->batchSize;
    lastDimSize    = tilingData->lastDimSize;
    needCoreNumber = tilingData->needCoreNum;

    tileSize = static_cast<int32_t>(tilingData->tileSize);
    if (tileSize <= 0) tileSize = MAX_TILE_ELEM;
    if (tileSize > MAX_TILE_ELEM) tileSize = MAX_TILE_ELEM;

    blockIdx = GetBlockIdx();

    pipe.InitBuffer(ubTBuf, MAX_UB_SIZE);
    tmpU8 = ubTBuf.Get<uint8_t>();

    elemTBytes = MAX_TILE_ELEM * static_cast<int32_t>(sizeof(T));
    elemFBytes = MAX_TILE_ELEM * static_cast<int32_t>(sizeof(float));

    // Layout:
    // [0, elemTBytes)                 dyT
    // [elemTBytes, 2*elemTBytes)      yT
    // [2*elemTBytes, 2*elemTBytes+elemFBytes)        dyF
    // [2*elemTBytes+elemFBytes, 2*elemTBytes+2*elemFBytes) yF
    dyT = tmpU8[0].ReinterpretCast<T>();
    yT  = tmpU8[elemTBytes].ReinterpretCast<T>();
    dyF = tmpU8[2 * elemTBytes].ReinterpretCast<float>();
    yF  = tmpU8[2 * elemTBytes + elemFBytes].ReinterpretCast<float>();
}

template <typename T>
__aicore__ inline void SoftmaxGradND<T>::Process()
{
    if (blockIdx >= static_cast<int32_t>(needCoreNumber)) {
        return;
    }

    int64_t rowsPerCore =
        (batchSize + static_cast<int64_t>(needCoreNumber) - 1) / static_cast<int64_t>(needCoreNumber);

    int64_t rowBegin = rowsPerCore * blockIdx;
    int64_t rowEnd   = rowBegin + rowsPerCore;
    if (rowBegin >= batchSize) return;
    if (rowEnd > batchSize) rowEnd = batchSize;

    for (int64_t row = rowBegin; row < rowEnd; ++row) {
        ProcessRow(row);
    }
}

template <typename T>
__aicore__ inline void SoftmaxGradND<T>::ProcessRow(int64_t rowIndex)
{
    const int64_t baseOffset = rowIndex * lastDimSize;

    // 1) s = sum(dy * y)
    float s = 0.0f;
    int64_t remaining = lastDimSize;
    int64_t offset = 0;

    while (remaining > 0) {
        const int32_t count = static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);

        if constexpr (std::is_same_v<T, float>) {
            // GM -> UB (float)
            DataCopy(dyF, gradSoftmaxGm[baseOffset + offset], static_cast<uint32_t>(count));
            DataCopy(yF,  softmaxGm[baseOffset + offset],     static_cast<uint32_t>(count));
            PipeBarrier<PIPE_MTE2>();
        } else {
            // GM -> UB (T)
            DataCopy(dyT, gradSoftmaxGm[baseOffset + offset], static_cast<uint32_t>(count));
            DataCopy(yT,  softmaxGm[baseOffset + offset],     static_cast<uint32_t>(count));
            PipeBarrier<PIPE_MTE2>();

            Cast(dyF, dyT, RoundMode::CAST_NONE, count);
            Cast(yF,  yT,  RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        }

        Mul(dyF, dyF, yF, count);
        PipeBarrier<PIPE_V>();

        for (int32_t i = 0; i < count; ++i) {
            s += dyF.GetValue(i);
        }

        offset += count;
        remaining -= count;
    }

    // 2) dx = y * (dy - s)
    remaining = lastDimSize;
    offset = 0;

    while (remaining > 0) {
        const int32_t count = static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);

        if constexpr (std::is_same_v<T, float>) {
            DataCopy(dyF, gradSoftmaxGm[baseOffset + offset], static_cast<uint32_t>(count));
            DataCopy(yF,  softmaxGm[baseOffset + offset],     static_cast<uint32_t>(count));
            PipeBarrier<PIPE_MTE2>();
        } else {
            DataCopy(dyT, gradSoftmaxGm[baseOffset + offset], static_cast<uint32_t>(count));
            DataCopy(yT,  softmaxGm[baseOffset + offset],     static_cast<uint32_t>(count));
            PipeBarrier<PIPE_MTE2>();

            Cast(dyF, dyT, RoundMode::CAST_NONE, count);
            Cast(yF,  yT,  RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
        }

        // dyF = dyF - s
        for (int32_t i = 0; i < count; ++i) {
            float v = dyF.GetValue(i);
            dyF.SetValue(i, v - s);
        }
        PipeBarrier<PIPE_V>();

        // dyF = yF * (dyF - s)
        Mul(dyF, yF, dyF, count);
        PipeBarrier<PIPE_V>();

        if constexpr (std::is_same_v<T, float>) {
            // UB(float) -> GM(float)
            DataCopy(gradXGm[baseOffset + offset], dyF, static_cast<uint32_t>(count));
            PipeBarrier<PIPE_MTE2>();
        } else {
            // Cast back to T, then store
            if constexpr (std::is_same_v<T, bfloat16_t>) {
                Cast(dyT, dyF, RoundMode::CAST_RINT, count);
            } else {
                Cast(dyT, dyF, RoundMode::CAST_NONE, count);
            }
            PipeBarrier<PIPE_V>();

            DataCopy(gradXGm[baseOffset + offset], dyT, static_cast<uint32_t>(count));
            PipeBarrier<PIPE_MTE2>();
        }

        offset += count;
        remaining -= count;
    }
}

} // namespace SoftmaxGrad
#endif // SOFTMAX_GRAD_H
