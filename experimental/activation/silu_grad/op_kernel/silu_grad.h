/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file silu_grad.h
 */
#ifndef SILU_GRAD_H
#define SILU_GRAD_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "silu_grad_tiling_data.h"
#include "silu_grad_tiling_key.h"

namespace NsSiluGrad {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class KernelSiluGrad {
public:
    __aicore__ inline KernelSiluGrad() {}

    __aicore__ inline void Init(
        GM_ADDR dy, GM_ADDR x, GM_ADDR dx,
        const SiluGradTilingData* tilingData)
    {
        uint32_t coreIdx = GetBlockIdx();
        uint32_t launchedCoreNum = GetBlockNum();

        startOffset_ = coreIdx * tilingData->coreSize;
        processLength_ = (coreIdx == launchedCoreNum - 1U) ?
                         (tilingData->coreSize + tilingData->coreRemain) :
                         tilingData->coreSize;
        tileLength_ = tilingData->tilingSize;

        dyGm_.SetGlobalBuffer((__gm__ T*)dy + startOffset_, processLength_);
        xGm_.SetGlobalBuffer((__gm__ T*)x + startOffset_, processLength_);
        dxGm_.SetGlobalBuffer((__gm__ T*)dx + startOffset_, processLength_);

        pipe_.InitBuffer(inQueueDY_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe_.InitBuffer(outQueueDX_, BUFFER_NUM, tileLength_ * sizeof(T));

        // 中间计算缓冲区 - 2个，dxLocal 复用做常量 buffer
        pipe_.InitBuffer(tmpBuf1_, tileLength_ * sizeof(float));
        pipe_.InitBuffer(tmpBuf2_, tileLength_ * sizeof(float));

        // 类型转换缓冲区 - 3个
        if constexpr (!std::is_same_v<T, float>) {
            pipe_.InitBuffer(castDYBuf_, tileLength_ * sizeof(float));
            pipe_.InitBuffer(castXBuf_, tileLength_ * sizeof(float));
            pipe_.InitBuffer(castDXBuf_, tileLength_ * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        uint32_t loopCount = processLength_ / tileLength_;
        uint32_t lastLength = processLength_ % tileLength_;

        // 预热：先搬运第0个tile
        if (loopCount > 0) {
            CopyIn(0, tileLength_);
        }

        // 主循环：Compute当前 + CopyOut当前 + CopyIn下一个，形成三级流水
        for (uint32_t i = 0; i < loopCount; ++i) {
            Compute(tileLength_);
            CopyOut(i * tileLength_, tileLength_);
            if (i < loopCount - 1) {
                CopyIn((i + 1) * tileLength_, tileLength_);
            }
        }

        // 处理尾巴
        if (lastLength > 0U) {
            CopyIn(loopCount * tileLength_, lastLength);
            Compute(lastLength);
            CopyOut(loopCount * tileLength_, lastLength);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t offset, uint32_t length)
    {
        LocalTensor<T> dyLocal = inQueueDY_.AllocTensor<T>();
        LocalTensor<T> xLocal = inQueueX_.AllocTensor<T>();

        if (length == tileLength_) {
            DataCopy(dyLocal, dyGm_[offset], length);
            DataCopy(xLocal, xGm_[offset], length);
        } else {
            AscendC::DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = length * sizeof(T);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            AscendC::DataCopyPad(dyLocal, dyGm_[offset], copyParams, {false, 0, 0, 0});
            AscendC::DataCopyPad(xLocal, xGm_[offset], copyParams, {false, 0, 0, 0});
        }

        inQueueDY_.EnQue(dyLocal);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline LocalTensor<float> PreDeQueCastDY(uint32_t length)
    {
        if constexpr (std::is_same_v<T, float>) {
            return inQueueDY_.DeQue<float>();
        } else {
            LocalTensor<float> dyCalc = castDYBuf_.Get<float>();
            LocalTensor<T> dyRaw = inQueueDY_.DeQue<T>();
            Cast(dyCalc, dyRaw, RoundMode::CAST_NONE, length);
            inQueueDY_.FreeTensor(dyRaw);
            return dyCalc;
        }
    }

    __aicore__ inline LocalTensor<float> PreDeQueCastX(uint32_t length)
    {
        if constexpr (std::is_same_v<T, float>) {
            return inQueueX_.DeQue<float>();
        } else {
            LocalTensor<float> xCalc = castXBuf_.Get<float>();
            LocalTensor<T> xRaw = inQueueX_.DeQue<T>();
            Cast(xCalc, xRaw, RoundMode::CAST_NONE, length);
            inQueueX_.FreeTensor(xRaw);
            return xCalc;
        }
    }

    __aicore__ inline LocalTensor<float> PreAllocateDX()
    {
        if constexpr (std::is_same_v<T, float>) {
            return outQueueDX_.AllocTensor<float>();
        } else {
            return castDXBuf_.Get<float>();
        }
    }

    __aicore__ inline void PostReleaseCastEnQue(LocalTensor<float>& dxCalc, uint32_t length)
    {
        if constexpr (std::is_same_v<T, float>) {
            outQueueDX_.EnQue(dxCalc);
        } else {
            LocalTensor<T> dxLocal = outQueueDX_.AllocTensor<T>();
            Cast(dxLocal, dxCalc, RoundMode::CAST_ROUND, length);
            outQueueDX_.EnQue(dxLocal);
        }
    }

    __aicore__ inline void Compute(uint32_t length)
    {
        LocalTensor<float> dyLocal = PreDeQueCastDY(length);
        LocalTensor<float> xLocal = PreDeQueCastX(length);
        LocalTensor<float> dxLocal = PreAllocateDX();

        LocalTensor<float> tmp1 = tmpBuf1_.Get<float>();
        LocalTensor<float> tmp2 = tmpBuf2_.Get<float>();

        // SiLU 梯度公式: dx = dy * sigmoid(x) * (1 + x * (1 - sigmoid(x)))
        // 步骤1: tmp1 = 1 + exp(-x)
        Muls(tmp1, xLocal, -1.0f, length);
        Exp(tmp1, tmp1, length);
        Adds(tmp1, tmp1, 1.0f, length);

        // 步骤2: tmp2 = sigmoid(x) = 1 / tmp1，dxLocal 暂存 1.0f
        Duplicate(dxLocal, 1.0f, length);
        Div(tmp2, dxLocal, tmp1, length);

        // 步骤3: tmp1 = 1 - sigmoid(x) → x * (1 - sigmoid(x)) → 1 + x * (1 - sigmoid(x)) → sigmoid * (1 + x * (1 - sigmoid(x)))
        // 复用 tmp1: 1 - sigmoid，dxLocal 再次暂存 1.0f
        Duplicate(dxLocal, 1.0f, length);
        Sub(tmp1, dxLocal, tmp2, length);
        // tmp1 = x * (1 - sigmoid)
        Mul(tmp1, xLocal, tmp1, length);
        // tmp1 = 1 + x * (1 - sigmoid)
        Adds(tmp1, tmp1, 1.0f, length);
        // tmp1 = sigmoid * (1 + x * (1 - sigmoid))
        Mul(tmp1, tmp2, tmp1, length);

        // 步骤4: dx = dy * tmp1
        Mul(dxLocal, dyLocal, tmp1, length);

        PostReleaseCastEnQue(dxLocal, length);

        // FP32 路径下 DeQue 后必须释放 inQueue 槽位，否则 BUFFER_NUM=2 的队列第 3 次循环会耗尽
        if constexpr (std::is_same_v<T, float>) {
            inQueueDY_.FreeTensor(dyLocal);
            inQueueX_.FreeTensor(xLocal);
        }
    }

    __aicore__ inline void CopyOut(uint32_t offset, uint32_t length)
    {
        LocalTensor<T> dxLocal = outQueueDX_.DeQue<T>();
        if (length == tileLength_) {
            DataCopy(dxGm_[offset], dxLocal, length);
        } else {
            AscendC::DataCopyParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = length * sizeof(T);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            AscendC::DataCopyPad(dxGm_[offset], dxLocal, copyParams);
        }
        outQueueDX_.FreeTensor(dxLocal);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueDY_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueDX_;

    // 中间计算缓冲区 - 2个（dxLocal 复用做常量 buffer）
    TBuf<QuePosition::VECCALC> tmpBuf1_;
    TBuf<QuePosition::VECCALC> tmpBuf2_;

    // 类型转换缓冲区 - 3个（仅非float32路径）
    TBuf<QuePosition::VECCALC> castDYBuf_;
    TBuf<QuePosition::VECCALC> castXBuf_;
    TBuf<QuePosition::VECCALC> castDXBuf_;

    GlobalTensor<T> dyGm_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> dxGm_;

    uint32_t startOffset_ = 0;
    uint32_t processLength_ = 0;
    uint32_t tileLength_ = 0;
};

} // namespace NsSiluGrad

#endif // SILU_GRAD_H