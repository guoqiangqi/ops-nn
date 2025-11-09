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
struct SoftmaxGradTilingData {
    int64_t batchSize;    // N: 行数 = ∏(非归约维)
    int64_t lastDimSize;  // D: 每行长度 = ∏(归约维)
    uint32_t needCoreNum; // 使用的 AICORE 核数
    uint32_t tileSize;    // D 方向每次处理的最大元素数（可由 Host 预估）
};

// UB / tile 相关配置（参考 heaviside/fatrelu_mul）
constexpr int32_t MAX_UB_SIZE         = 192 * 1024;
constexpr int32_t PP_ELEMENT_NUM      = 1024;    // 单 tile 最大元素数（D 方向）
constexpr int32_t ONE_BLOCK_SIZE      = 32;

// 简单帮助函数：向上按 block 对齐
__aicore__ inline int32_t AlignUpToBlock(int32_t value, int32_t elemSize)
{
    int32_t oneBlockNum = ONE_BLOCK_SIZE / elemSize;
    return (value + oneBlockNum - 1) / oneBlockNum * oneBlockNum;
}

template <typename T>
class SoftmaxGradND
{
public:
    TPipe pipe;
    __aicore__ inline SoftmaxGradND() {};

    __aicore__ inline void Init(
        GM_ADDR gradSoftmax,
        GM_ADDR softmax,
        GM_ADDR gradX,
        GM_ADDR workspace,
        const SoftmaxGradTilingData* tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessRow(int64_t rowIndex);

    __aicore__ inline void SetTileUbTensor(); // 根据 pingPongFlag 选择当前 tile 的 UB 段

private:
    // UB 总 buffer
    TBuf<QuePosition::VECCALC> ubTBuf;
    LocalTensor<uint8_t> tmpTensor;

    // 每个 tile 使用的局部 buffer（指向 tmpTensor 的不同位置）
    LocalTensor<T> dyTmp;         // grad_softmax (T)
    LocalTensor<T> yTmp;          // softmax (T)
    LocalTensor<float> dyFp32;    // grad_softmax (fp32)
    LocalTensor<float> yFp32;     // softmax (fp32)

    // GM
    GlobalTensor<T> gradSoftmaxGm;
    GlobalTensor<T> softmaxGm;
    GlobalTensor<T> gradXGm;

    // tiling
    int64_t batchSize;        // N
    int64_t lastDimSize;      // D
    uint32_t needCoreNumber;  // 核数
    int32_t tileSize;         // 单 tile 实际处理元素数 (<= PP_ELEMENT_NUM)

    // tile 布局参数
    int32_t elemTBytes;       // PP_ELEMENT_NUM * sizeof(T)
    int32_t elemFBytes;       // PP_ELEMENT_NUM * sizeof(float)
    int32_t halfBytes;        // 每个 ping-pong 半区占用的总字节数

    int32_t blockIdx;
    event_t eventId = EVENT_ID0;
    int32_t pingPongFlag = 0;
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
    (void)workspace; // 当前不使用 workspace，可后续扩展

    gradSoftmaxGm.SetGlobalBuffer((__gm__ T*)gradSoftmax);
    softmaxGm.SetGlobalBuffer((__gm__ T*)softmax);
    gradXGm.SetGlobalBuffer((__gm__ T*)gradX);

    batchSize       = tilingData->batchSize;
    lastDimSize     = tilingData->lastDimSize;
    needCoreNumber  = tilingData->needCoreNum;

    // Host 给了 tileSize 就用 Host 的；否则按 PP_ELEMENT_NUM 限制
    tileSize = static_cast<int32_t>(tilingData->tileSize);
    if (tileSize <= 0 || tileSize > PP_ELEMENT_NUM) {
        tileSize = PP_ELEMENT_NUM;
    }

    blockIdx = GetBlockIdx();

    pipe.InitBuffer(ubTBuf, MAX_UB_SIZE);
    tmpTensor = ubTBuf.Get<uint8_t>();

    // 按 ping-pong 将 UB 划成两半，每半含：
    //   dyTmp(T) + yTmp(T) + dyFp32(float) + yFp32(float)
    elemTBytes = PP_ELEMENT_NUM * static_cast<int32_t>(sizeof(T));
    elemFBytes = PP_ELEMENT_NUM * static_cast<int32_t>(sizeof(float));
    halfBytes  = 2 * elemTBytes + 2 * elemFBytes;
}

template <typename T>
__aicore__ inline void SoftmaxGradND<T>::SetTileUbTensor()
{
    // 每个 ping-pong 半区的起始偏移
    int32_t base = pingPongFlag ? halfBytes : 0;

    // 布局：
    //   [0, elemTBytes)          -> dyTmp (T)
    //   [elemTBytes, 2*elemTBytes) -> yTmp (T)
    //   [2*elemTBytes, 2*elemTBytes + elemFBytes) -> dyFp32
    //   [2*elemTBytes + elemFBytes, 2*elemTBytes + 2*elemFBytes) -> yFp32
    dyTmp   = tmpTensor[base].ReinterpretCast<T>();
    yTmp    = tmpTensor[base + elemTBytes].ReinterpretCast<T>();
    dyFp32  = tmpTensor[base + 2 * elemTBytes].ReinterpretCast<float>();
    yFp32   = tmpTensor[base + 2 * elemTBytes + elemFBytes].ReinterpretCast<float>();
}

template <typename T>
__aicore__ inline void SoftmaxGradND<T>::Process()
{
    if (blockIdx >= static_cast<int32_t>(needCoreNumber)) {
        return;
    }

    // 简单按行均分到各核
    int64_t rowsPerCore = (batchSize + static_cast<int64_t>(needCoreNumber) - 1) /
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
__aicore__ inline void SoftmaxGradND<T>::ProcessRow(int64_t rowIndex)
{
    int64_t baseOffset = rowIndex * lastDimSize;

    // ================== 第一遍: 计算 s = sum(dy * y) ==================
    float s = 0.0f;

    int64_t remaining = lastDimSize;
    int64_t offset    = 0;

    pingPongFlag = 0;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    while (remaining > 0) {
        int32_t count = static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);

        eventId = pingPongFlag ? EVENT_ID1 : EVENT_ID0;
        SetTileUbTensor();

        // 等待上一轮 MTE3->MTE2 完成
        WaitFlag<HardEvent::MTE3_MTE2>(eventId);

        DataCopyExtParams copyParam{
            1,
            static_cast<uint32_t>(count * sizeof(T)),
            0, 0, 0};
        DataCopyPadExtParams<T> padParam{false, 0, 0, 0};

        // GM -> UB: dy / y (T)
        DataCopyPad(dyTmp, gradSoftmaxGm[baseOffset + offset], copyParam, padParam);
        DataCopyPad(yTmp,  softmaxGm[baseOffset + offset],     copyParam, padParam);
        PipeBarrier<PIPE_MTE2>();

        // Cast 到 fp32
        Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, count);
        Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();

        // 向量乘：tmp = dy * y
        Mul(dyFp32, dyFp32, yFp32, count);
        PipeBarrier<PIPE_V>();

        // 标量累加本 tile 的和
        int32_t alignedCount =
            AlignUpToBlock(count, static_cast<int32_t>(sizeof(float)));
        for (int32_t i = 0; i < alignedCount; ++i) {
            if (i < count) {
                s += dyFp32.GetValue(i);
            }
        }

        // 通知本 ping-pong 半区的 MTE3_MTE2 流水结束
        SetFlag<HardEvent::MTE3_MTE2>(eventId);

        offset    += count;
        remaining -= count;
        pingPongFlag = 1 - pingPongFlag;
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    // ================== 第二遍: dx = y * (dy - s) ==================
    remaining = lastDimSize;
    offset    = 0;

    pingPongFlag = 0;
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

    while (remaining > 0) {
        int32_t count = static_cast<int32_t>((remaining > tileSize) ? tileSize : remaining);

        eventId = pingPongFlag ? EVENT_ID1 : EVENT_ID0;
        SetTileUbTensor();

        WaitFlag<HardEvent::MTE3_MTE2>(eventId);

        DataCopyExtParams copyParam{
            1,
            static_cast<uint32_t>(count * sizeof(T)),
            0, 0, 0};
        DataCopyPadExtParams<T> padParam{false, 0, 0, 0};

        // GM -> UB: dy / y (T)
        DataCopyPad(dyTmp, gradSoftmaxGm[baseOffset + offset], copyParam, padParam);
        DataCopyPad(yTmp,  softmaxGm[baseOffset + offset],     copyParam, padParam);
        PipeBarrier<PIPE_MTE2>();

        // Cast 到 fp32
        Cast(dyFp32, dyTmp, RoundMode::CAST_NONE, count);
        Cast(yFp32,  yTmp,  RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();

        // dyFp32 = dy - s（逐元素减标量，循环搞一下）
        int32_t alignedCount =
            AlignUpToBlock(count, static_cast<int32_t>(sizeof(float)));
        for (int32_t i = 0; i < alignedCount; ++i) {
            if (i < count) {
                float v = dyFp32.GetValue(i);
                dyFp32.SetValue(i, v - s);
            }
        }
        PipeBarrier<PIPE_V>();

        // 向量乘：dx = y * (dy - s)，结果仍放在 dyFp32 中
        Mul(dyFp32, yFp32, dyFp32, count);
        PipeBarrier<PIPE_V>();

        // Cast 回 T
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            Cast(dyTmp, dyFp32, RoundMode::CAST_RINT, count);
        } else {
            Cast(dyTmp, dyFp32, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();

        // UB(T) -> GM(T)
        DataCopyPad(gradXGm[baseOffset + offset], dyTmp, copyParam, padParam);
        PipeBarrier<PIPE_MTE2>();

        SetFlag<HardEvent::MTE3_MTE2>(eventId);

        offset    += count;
        remaining -= count;
        pingPongFlag = 1 - pingPongFlag;
    }

    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

} // namespace SoftmaxGrad

#endif // SOFTMAX_GRAD_H
