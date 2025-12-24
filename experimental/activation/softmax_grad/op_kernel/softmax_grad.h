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

// 和 Host 对齐的 tiling 结构（Host 负责填充）
#include "softmax_grad_tiling_data.h"

// UB 配置
constexpr int32_t MAX_UB_SIZE    = 192 * 1024;
constexpr int32_t PP_ELEMENT_NUM = 1024;   // 单 tile 最大元素数（D 方向）

template <typename T>
class SoftmaxGradND
{
public:
    TPipe pipe;
    __aicore__ SoftmaxGradND() {}

    __aicore__ void Init(GM_ADDR softmax,
                         GM_ADDR gradSoftmax,
                         GM_ADDR gradX,
                         GM_ADDR workspace,
                         const SoftmaxGradTilingData* tilingData);

    __aicore__ void Process();

private:
    __aicore__ void ProcessRow(int64_t rowIndex);
    __aicore__ void SetUbTensor();

private:
    // UB 总 buffer
    TBuf<QuePosition::VECCALC> ubTBuf;
    LocalTensor<uint8_t> tmpTensor;

    // UB 内部切分
    LocalTensor<T>     yTmp;      // softmax (T)
    LocalTensor<T>     dyTmp;     // grad_softmax (T)
    LocalTensor<float> yFp32;     // softmax (fp32)
    LocalTensor<float> dyFp32;    // grad_softmax / dx (fp32)

    // GM
    GlobalTensor<T> softmaxGm;
    GlobalTensor<T> gradSoftmaxGm;
    GlobalTensor<T> gradXGm;

    // tiling
    int64_t  batchSize       = 0;   // N
    int64_t  lastDimSize     = 0;   // D
    uint32_t needCoreNumber  = 1;
    int32_t  tileSize        = PP_ELEMENT_NUM;

    // UB 布局参数
    int32_t elemTBytes = 0; // PP_ELEMENT_NUM * sizeof(T)
    int32_t elemFBytes = 0; // PP_ELEMENT_NUM * sizeof(float)

    int32_t blockIdx = 0;
};

// ===================== 模板实现 =====================

template <typename T>
__aicore__ void SoftmaxGradND<T>::Init(GM_ADDR softmax,
                                      GM_ADDR gradSoftmax,
                                      GM_ADDR gradX,
                                      GM_ADDR workspace,
                                      const SoftmaxGradTilingData* tilingData)
{
    (void)workspace; // 当前 kernel 不使用 workspace（但 host 侧仍应正确设置 sys workspace）

    softmaxGm.SetGlobalBuffer((__gm__ T*)softmax);
    gradSoftmaxGm.SetGlobalBuffer((__gm__ T*)gradSoftmax);
    gradXGm.SetGlobalBuffer((__gm__ T*)gradX);

    batchSize      = tilingData->batchSize;
    lastDimSize    = tilingData->lastDimSize;
    needCoreNumber = tilingData->needCoreNum;

    tileSize = static_cast<int32_t>(tilingData->tileSize);
    if (tileSize <= 0 || tileSize > PP_ELEMENT_NUM) {
        tileSize = PP_ELEMENT_NUM;
    }

    blockIdx = GetBlockIdx();

    pipe.InitBuffer(ubTBuf, MAX_UB_SIZE);
    tmpTensor = ubTBuf.Get<uint8_t>();

    elemTBytes = PP_ELEMENT_NUM * static_cast<int32_t>(sizeof(T));
    elemFBytes = PP_ELEMENT_NUM * static_cast<int32_t>(sizeof(float));

    SetUbTensor();
}

template <typename T>
__aicore__ void SoftmaxGradND<T>::SetUbTensor()
{
    // 布局（单缓冲，减少代码体积）：
    // [0, elemTBytes)                 -> yTmp
    // [elemTBytes, 2*elemTBytes)      -> dyTmp
    // [2*elemTBytes, 2*elemTBytes+elemFBytes) -> yFp32
    // [2*elemTBytes+elemFBytes, 2*elemTBytes+2*elemFBytes) -> dyFp32
    yTmp   = tmpTensor.ReinterpretCast<T>();
    dyTmp  = tmpTensor[elemTBytes].ReinterpretCast<T>();
    yFp32  = tmpTensor[2 * elemTBytes].ReinterpretCast<float>();
    dyFp32 = tmpTensor[2 * elemTBytes + elemFBytes].ReinterpretCast<float>();
}

template <typename T>
__aicore__ void SoftmaxGradND<T>::Process()
{
    if (blockIdx >= static_cast<int32_t>(needCoreNumber)) {
        return;
    }

    // 按 row 均分到各核
    int64_t rowsPerCore =
        (batchSize + static_cast<int64_t>(needCoreNumber) - 1) /
        static_cast<int64_t>(needCoreNumber);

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
__aicore__ void SoftmaxGradND<T>::ProcessRow(int64_t rowIndex)
{
    int64_t baseOffset = rowIndex * lastDimSize;

    // ================== 第一遍: s = sum(dy * y) ==================
    float s = 0.0f;

    int64_t remaining = lastDimSize;
    int64_t offset    = 0;

    while (remaining > 0) {
        int32_t count = static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);

        // GM -> UB: y / dy (T)
        DataCopyExtParams copyParam{
            1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0
        };
        DataCopyPadExtParams<T> padParam{false, 0, 0, 0};

        DataCopyPad(yTmp,  softmaxGm[baseOffset + offset],     copyParam, padParam);
        DataCopyPad(dyTmp, gradSoftmaxGm[baseOffset + offset], copyParam, padParam);
        pipe_barrier(PIPE_ALL);

        // Cast 到 fp32
        Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, count);
        Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, count);
        pipe_barrier(PIPE_ALL);

        // dyFp32 = dy * y
        Mul(dyFp32, dyFp32, yFp32, count);
        pipe_barrier(PIPE_ALL);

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
        int32_t count = static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);

        DataCopyExtParams copyParam{
            1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0
        };
        DataCopyPadExtParams<T> padParam{false, 0, 0, 0};

        // GM -> UB
        DataCopyPad(yTmp,  softmaxGm[baseOffset + offset],     copyParam, padParam);
        DataCopyPad(dyTmp, gradSoftmaxGm[baseOffset + offset], copyParam, padParam);
        pipe_barrier(PIPE_ALL);

        // Cast 到 fp32
        Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, count);
        Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, count);
        pipe_barrier(PIPE_ALL);

        // dyFp32 = dy - s（标量操作，保证兼容）
        for (int32_t i = 0; i < count; ++i) {
            dyFp32.SetValue(i, dyFp32.GetValue(i) - s);
        }
        pipe_barrier(PIPE_ALL);

        // dyFp32 = y * (dy - s)
        Mul(dyFp32, yFp32, dyFp32, count);
        pipe_barrier(PIPE_ALL);

        // Cast 回 T 到 dyTmp
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            Cast(dyTmp, dyFp32, RoundMode::CAST_RINT, count);
        } else {
            Cast(dyTmp, dyFp32, RoundMode::CAST_NONE, count);
        }
        pipe_barrier(PIPE_ALL);

        // UB -> GM：这里必须用 DataCopy(count)，不能用 DataCopyExtParams
        DataCopy(gradXGm[baseOffset + offset], dyTmp, static_cast<uint32_t>(count));
        pipe_barrier(PIPE_ALL);

        offset    += count;
        remaining -= count;
    }
}

} // namespace SoftmaxGrad

#endif // SOFTMAX_GRAD_H
