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
constexpr int32_t PP_ELEMENT_NUM = 1024;
constexpr int32_t ONE_BLOCK_SIZE = 32;

__aicore__ inline int32_t AlignUpToBlock(int32_t value, int32_t elemSize)
{
    int32_t oneBlockNum = ONE_BLOCK_SIZE / elemSize;
    return (value + oneBlockNum - 1) / oneBlockNum * oneBlockNum;
}

#if defined(__clang__)
#define SOFTMAXGRAD_NOINLINE __attribute__((noinline))
#else
#define SOFTMAXGRAD_NOINLINE
#endif

template <typename T>
class SoftmaxGradND
{
public:
    TPipe pipe;
    __aicore__ inline SoftmaxGradND() = default;

    __aicore__ inline void Init(
        GM_ADDR gradSoftmax,
        GM_ADDR softmax,
        GM_ADDR gradX,
        GM_ADDR workspace,
        const SoftmaxGradTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ SOFTMAXGRAD_NOINLINE void ProcessRow(int64_t rowIndex);
    __aicore__ SOFTMAXGRAD_NOINLINE void ComputeSumS(int64_t baseOffset, float &s);
    __aicore__ SOFTMAXGRAD_NOINLINE void ComputeDx(int64_t baseOffset, float s);

    __aicore__ inline void SetTileUbTensor();

private:
    // UB
    TBuf<QuePosition::VECCALC> ubTBuf;
    LocalTensor<uint8_t> tmpTensor;

    LocalTensor<T>     dyTmp;
    LocalTensor<T>     yTmp;
    LocalTensor<float> dyFp32;
    LocalTensor<float> yFp32;

    // GM
    GlobalTensor<T> gradSoftmaxGm;
    GlobalTensor<T> softmaxGm;
    GlobalTensor<T> gradXGm;

    // tiling
    int64_t  batchSize       = 0;
    int64_t  lastDimSize     = 0;
    uint32_t needCoreNumber  = 0;
    int32_t  tileSize        = 0;

    // UB layout
    int32_t elemTBytes = 0;
    int32_t elemFBytes = 0;

    int32_t blockIdx = 0;
};

template <typename T>
__aicore__ inline void SoftmaxGradND<T>::Init(
    GM_ADDR gradSoftmax,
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
    if (tileSize <= 0 || tileSize > PP_ELEMENT_NUM) {
        tileSize = PP_ELEMENT_NUM;
    }

    // UB 容量兜底：2*T + 2*fp32
    int32_t bytesPerElem = 2 * static_cast<int32_t>(sizeof(T)) + 2 * static_cast<int32_t>(sizeof(float));
    int32_t maxTileByUb  = MAX_UB_SIZE / bytesPerElem;
    if (tileSize > maxTileByUb) {
        tileSize = maxTileByUb;
    }
    if (tileSize <= 0) {
        tileSize = 1;
    }

    blockIdx = GetBlockIdx();

    pipe.InitBuffer(ubTBuf, MAX_UB_SIZE);
    tmpTensor = ubTBuf.Get<uint8_t>();

    elemTBytes = tileSize * static_cast<int32_t>(sizeof(T));
    elemFBytes = tileSize * static_cast<int32_t>(sizeof(float));
}

template <typename T>
__aicore__ inline void SoftmaxGradND<T>::SetTileUbTensor()
{
    // layout (single-buffer):
    // [0, elemTBytes)               -> dyTmp (T)
    // [elemTBytes, 2*elemTBytes)    -> yTmp  (T)
    // [2*elemTBytes, 2*elemTBytes+elemFBytes) -> dyFp32
    // [2*elemTBytes+elemFBytes, 2*elemTBytes+2*elemFBytes) -> yFp32
    dyTmp  = tmpTensor[0].ReinterpretCast<T>();
    yTmp   = tmpTensor[elemTBytes].ReinterpretCast<T>();
    dyFp32 = tmpTensor[2 * elemTBytes].ReinterpretCast<float>();
    yFp32  = tmpTensor[2 * elemTBytes + elemFBytes].ReinterpretCast<float>();
}

template <typename T>
__aicore__ inline void SoftmaxGradND<T>::Process()
{
    if (needCoreNumber == 0 || batchSize <= 0 || lastDimSize <= 0) {
        return;
    }
    if (blockIdx >= static_cast<int32_t>(needCoreNumber)) {
        return;
    }

    SetTileUbTensor();

    int64_t rowsPerCore =
        (batchSize + static_cast<int64_t>(needCoreNumber) - 1) / static_cast<int64_t>(needCoreNumber);

    int64_t rowBegin = rowsPerCore * blockIdx;
    int64_t rowEnd   = rowBegin + rowsPerCore;
    if (rowBegin >= batchSize) {
        return;
    }
    if (rowEnd > batchSize) {
        rowEnd = batchSize;
    }

    for (int64_t row = rowBegin; row < rowEnd; ++row) {
        ProcessRow(row);
    }
}

template <typename T>
__aicore__ SOFTMAXGRAD_NOINLINE void SoftmaxGradND<T>::ProcessRow(int64_t rowIndex)
{
    int64_t baseOffset = rowIndex * lastDimSize;

    float s = 0.0f;
    ComputeSumS(baseOffset, s);
    ComputeDx(baseOffset, s);
}

template <typename T>
__aicore__ SOFTMAXGRAD_NOINLINE void SoftmaxGradND<T>::ComputeSumS(int64_t baseOffset, float &s)
{
    int64_t remaining = lastDimSize;
    int64_t offset    = 0;
    s = 0.0f;

    while (remaining > 0) {
        int32_t count = static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);

        DataCopyExtParams copyParam{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParam{false, 0, 0, 0};

        DataCopyPad(dyTmp, gradSoftmaxGm[baseOffset + offset], copyParam, padParam);
        DataCopyPad(yTmp,  softmaxGm[baseOffset + offset],     copyParam, padParam);
        PipeBarrier<PIPE_MTE2>();

        Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, count);
        Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();

        Mul(dyFp32, dyFp32, yFp32, count);
        PipeBarrier<PIPE_V>();

        // scalar reduce (功能优先；后续可换 ReduceSum 类接口进一步瘦身/提速)
        int32_t alignedCount = AlignUpToBlock(count, static_cast<int32_t>(sizeof(float)));
        for (int32_t i = 0; i < alignedCount; ++i) {
            if (i < count) {
                s += dyFp32.GetValue(i);
            }
        }

        offset    += count;
        remaining -= count;
    }
}

template <typename T>
__aicore__ SOFTMAXGRAD_NOINLINE void SoftmaxGradND<T>::ComputeDx(int64_t baseOffset, float s)
{
    int64_t remaining = lastDimSize;
    int64_t offset    = 0;

    while (remaining > 0) {
        int32_t count = static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);

        DataCopyExtParams copyParam{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParam{false, 0, 0, 0};

        DataCopyPad(dyTmp, gradSoftmaxGm[baseOffset + offset], copyParam, padParam);
        DataCopyPad(yTmp,  softmaxGm[baseOffset + offset],     copyParam, padParam);
        PipeBarrier<PIPE_MTE2>();

        Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, count);
        Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();

        // dyFp32 = dyFp32 - s (scalar loop，功能优先)
        int32_t alignedCount = AlignUpToBlock(count, static_cast<int32_t>(sizeof(float)));
        for (int32_t i = 0; i < alignedCount; ++i) {
            if (i < count) {
                float v = dyFp32.GetValue(i);
                dyFp32.SetValue(i, v - s);
            }
        }
        PipeBarrier<PIPE_V>();

        Mul(dyFp32, yFp32, dyFp32, count);
        PipeBarrier<PIPE_V>();

        if constexpr (std::is_same_v<T, bfloat16_t>) {
            Cast(dyTmp, dyFp32, RoundMode::CAST_RINT, count);
        } else {
            Cast(dyTmp, dyFp32, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();

        // UB -> GM：用 DataCopy（避免 GlobalTensor 方向的 DataCopyPad 形参不匹配/膨胀）
        DataCopy(gradXGm[baseOffset + offset], dyTmp, copyParam);
        PipeBarrier<PIPE_MTE3>();

        offset    += count;
        remaining -= count;
    }
}

} // namespace SoftmaxGrad

#endif // SOFTMAX_GRAD_H
