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
#include "softmax_grad_tiling_data.h"
#include <type_traits>

namespace SoftmaxGrad {

using namespace AscendC;

// UB / tile 配置
constexpr int32_t MAX_UB_SIZE    = 192 * 1024;
constexpr int32_t PP_ELEMENT_NUM = 1024;

template <typename T>
class SoftmaxGradND
{
public:
    TPipe pipe;
    __aicore__ inline SoftmaxGradND() {}

    __aicore__ inline void Init(
        GM_ADDR gradSoftmax,
        GM_ADDR softmax,
        GM_ADDR gradX,
        GM_ADDR workspace,
        const SoftmaxGradTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessRow(int64_t rowIndex);

private:
    // UB buffer
    TBuf<QuePosition::VECCALC> ubTBuf;
    LocalTensor<uint8_t> tmpTensor;

    LocalTensor<T>     dyTmp;   // grad_softmax (T)
    LocalTensor<T>     yTmp;    // softmax (T)
    LocalTensor<float> dyFp32;  // grad_softmax (fp32)
    LocalTensor<float> yFp32;   // softmax (fp32)

    // GM
    GlobalTensor<T> gradSoftmaxGm;
    GlobalTensor<T> softmaxGm;
    GlobalTensor<T> gradXGm;

    // tiling
    int64_t  batchSize      = 0;   // N
    int64_t  lastDimSize    = 0;   // D
    uint32_t needCoreNumber = 1;   // 核数
    int32_t  tileSize       = PP_ELEMENT_NUM; // 单 tile 处理元素数
};

// ===================== 模板实现 =====================

template <typename T>
__aicore__ inline void SoftmaxGradND<T>::Init(
    GM_ADDR gradSoftmax,
    GM_ADDR softmax,
    GM_ADDR gradX,
    GM_ADDR workspace,
    const SoftmaxGradTilingData* tilingData)
{
    (void)workspace; // 当前不使用 workspace

    gradSoftmaxGm.SetGlobalBuffer((__gm__ T*)gradSoftmax);
    softmaxGm.SetGlobalBuffer((__gm__ T*)softmax);
    gradXGm.SetGlobalBuffer((__gm__ T*)gradX);

    batchSize      = tilingData->batchSize;
    lastDimSize    = tilingData->lastDimSize;
    needCoreNumber = tilingData->needCoreNum;
    tileSize       = static_cast<int32_t>(tilingData->tileSize);

    // 安全兜底
    if (tileSize <= 0 || tileSize > PP_ELEMENT_NUM) {
        tileSize = PP_ELEMENT_NUM;
    }
    if (tileSize > static_cast<int32_t>(lastDimSize)) {
        tileSize = static_cast<int32_t>(lastDimSize);
    }

    // 申请一整块 UB，按「dy / y / dy_fp32 / y_fp32」四段划分
    pipe.InitBuffer(ubTBuf, MAX_UB_SIZE);
    tmpTensor = ubTBuf.Get<uint8_t>();

    int32_t elemTBytes = PP_ELEMENT_NUM * static_cast<int32_t>(sizeof(T));
    int32_t elemFBytes = PP_ELEMENT_NUM * static_cast<int32_t>(sizeof(float));

    dyTmp  = tmpTensor.ReinterpretCast<T>();
    yTmp   = tmpTensor[elemTBytes].ReinterpretCast<T>();
    dyFp32 = tmpTensor[2 * elemTBytes].ReinterpretCast<float>();
    yFp32  = tmpTensor[2 * elemTBytes + elemFBytes].ReinterpretCast<float>();
}

template <typename T>
__aicore__ inline void SoftmaxGradND<T>::Process()
{
    int32_t blockIdx = GetBlockIdx();
    if (blockIdx < 0) {
        return;
    }

    int32_t coreNum = static_cast<int32_t>(needCoreNumber);
    if (coreNum <= 0) {
        coreNum = 1;
    }

    if (blockIdx >= coreNum) {
        return;
    }

    // 按 batch 维均分到各个 AICore
    int64_t rowsPerCore =
        (batchSize + static_cast<int64_t>(coreNum) - 1) /
        static_cast<int64_t>(coreNum);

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
__aicore__ inline void SoftmaxGradND<T>::ProcessRow(int64_t rowIndex)
{
    const int64_t baseOffset = rowIndex * lastDimSize;

    // ================== 第一遍: 计算 s = sum(dy * y) ==================
    float s = 0.0f;

    int64_t remaining = lastDimSize;
    int64_t offset    = 0;

    while (remaining > 0) {
        int32_t count =
            static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);

        // GM -> UB
        DataCopy(dyTmp, gradSoftmaxGm[baseOffset + offset], count);
        DataCopy(yTmp,  softmaxGm[baseOffset + offset],     count);
        PipeBarrier<PIPE_MTE2>();

        // Cast 到 fp32
        Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, count);
        Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();

        // tmp = dy * y
        Mul(dyFp32, dyFp32, yFp32, count);
        PipeBarrier<PIPE_V>();

        // 标量累加
        for (int32_t i = 0; i < count; ++i) {
            s += dyFp32.GetValue(i);
        }

        offset    += count;
        remaining -= count;
    }

    // ================== 第二遍: dx = y * (dy - s) ==================
    remaining = lastDimSize;
    offset    = 0;

    while (remaining > 0) {
        int32_t count =
            static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);

        // GM -> UB
        DataCopy(dyTmp, gradSoftmaxGm[baseOffset + offset], count);
        DataCopy(yTmp,  softmaxGm[baseOffset + offset],     count);
        PipeBarrier<PIPE_MTE2>();

        // Cast 到 fp32
        Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, count);
        Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();

        // dyFp32 = dy - s
        for (int32_t i = 0; i < count; ++i) {
            float v = dyFp32.GetValue(i) - s;
            dyFp32.SetValue(i, v);
        }
        PipeBarrier<PIPE_V>();

        // dx = y * (dy - s)
        Mul(dyFp32, yFp32, dyFp32, count);
        PipeBarrier<PIPE_V>();

        // Cast 回 T
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            Cast(dyTmp, dyFp32, RoundMode::CAST_RINT, count);
        } else {
            Cast(dyTmp, dyFp32, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();

        // UB -> GM
        DataCopy(gradXGm[baseOffset + offset], dyTmp, count);
        PipeBarrier<PIPE_MTE2>();

        offset    += count;
        remaining -= count;
    }
}

} // namespace SoftmaxGrad

#endif // SOFTMAX_GRAD_H
