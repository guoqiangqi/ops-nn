/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#ifndef POOLING_H_
#define POOLING_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "pooling_tiling_data.h"
#include <type_traits>

namespace NsPooling {

using namespace AscendC;

template <typename T>
class KernelPooling {
public:
    __aicore__ inline KernelPooling() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const PoolingTilingData* tilingData, TPipe* pipePtr)
    {
        pipe = pipePtr;
        batch = tilingData->batch;
        height = tilingData->height;
        width = tilingData->width;
        channels = tilingData->channels;
        outH = tilingData->outH;
        outW = tilingData->outW;
        mode = tilingData->mode;
        globalPooling = tilingData->globalPooling;
        windowH = tilingData->windowH;
        windowW = tilingData->windowW;
        strideH = tilingData->strideH;
        strideW = tilingData->strideW;
        padLeft = tilingData->padLeft;
        padRight = tilingData->padRight;
        padTop = tilingData->padTop;
        padBottom = tilingData->padBottom;
        ceilMode = tilingData->ceilMode;
        tileC = tilingData->tileC;
        baseTasks = tilingData->baseTasks;
        pivot = tilingData->pivot;
        windowRecip = tilingData->windowRecip;

        const uint32_t blockId = GetBlockIdx();
        if (blockId < pivot) {
            myTasks = baseTasks + 1U;
            taskStart = blockId * (baseTasks + 1U);
        } else {
            myTasks = baseTasks;
            taskStart = pivot * (baseTasks + 1U) + (blockId - pivot) * baseTasks;
        }
        taskEnd = taskStart + myTasks;

        const uint64_t inputSize = static_cast<uint64_t>(batch) * height * width * channels;
        const uint64_t outputSize = static_cast<uint64_t>(batch) * outH * outW * channels;
        xGm.SetGlobalBuffer((__gm__ T*)x, inputSize);
        yGm.SetGlobalBuffer((__gm__ T*)y, outputSize);

        const uint32_t qBytes = tileC * sizeof(T);
        pipe->InitBuffer(xQueue, BUFFER_NUM, qBytes);
        pipe->InitBuffer(yQueue, 1, qBytes);
        pipe->InitBuffer(xFloatBuf, tileC * sizeof(float));
        pipe->InitBuffer(poolBuf, tileC * sizeof(float));
        pipe->InitBuffer(halfTmpBuf, tileC * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t taskId = taskStart; taskId < taskEnd; ++taskId) {
            const uint32_t b = taskId / (outH * outW);
            const uint32_t tmp = taskId % (outH * outW);
            const uint32_t oh = tmp / outW;
            const uint32_t ow = tmp % outW;
            for (uint32_t cBase = 0; cBase < channels; cBase += tileC) {
                uint32_t curC = channels - cBase;
                if (curC > tileC) {
                    curC = tileC;
                }
                ProcessOne(b, oh, ow, cBase, curC);
            }
        }
    }

private:
    static constexpr uint32_t BUFFER_NUM = 2;

    __aicore__ inline void GetWindow(uint32_t oh, uint32_t ow,
        uint32_t& hStart, uint32_t& hEnd, uint32_t& wStart, uint32_t& wEnd) const
    {
        if (globalPooling != 0U) {
            hStart = 0;
            wStart = 0;
            hEnd = height;
            wEnd = width;
            return;
        }

        int32_t h0 = static_cast<int32_t>(oh * strideH) - static_cast<int32_t>(padTop);
        int32_t w0 = static_cast<int32_t>(ow * strideW) - static_cast<int32_t>(padLeft);
        int32_t h1 = h0 + static_cast<int32_t>(windowH);
        int32_t w1 = w0 + static_cast<int32_t>(windowW);
        const int32_t heightI = static_cast<int32_t>(height);
        const int32_t widthI = static_cast<int32_t>(width);

        hStart = (h0 < 0) ? 0U : static_cast<uint32_t>(h0);
        wStart = (w0 < 0) ? 0U : static_cast<uint32_t>(w0);
        hEnd = (h1 > heightI) ? height : ((h1 < 0) ? 0U : static_cast<uint32_t>(h1));
        wEnd = (w1 > widthI) ? width : ((w1 < 0) ? 0U : static_cast<uint32_t>(w1));
    }

    __aicore__ inline void CopyIn(LocalTensor<T>& xLocal, uint64_t inputOffset, uint32_t curC)
    {
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = curC * sizeof(T);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(xLocal, xGm[inputOffset], copyParams, {false, 0, 0, 0});
    }

    __aicore__ inline void CopyOut(uint64_t outputOffset, LocalTensor<T>& yLocal, uint32_t curC)
    {
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = curC * sizeof(T);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(yGm[outputOffset], yLocal, copyParams);
    }

    __aicore__ inline void Accumulate(LocalTensor<float>& poolLocal, LocalTensor<T>& xLocal)
    {
        if constexpr (std::is_same<T, float>::value) {
            if (mode == 0U) {
                Max(poolLocal, poolLocal, xLocal, tileC);
            } else {
                Add(poolLocal, poolLocal, xLocal, tileC);
            }
        } else if constexpr (std::is_same<T, half>::value) {
            LocalTensor<float> xFloat = xFloatBuf.Get<float>();
            Cast(xFloat, xLocal, RoundMode::CAST_NONE, tileC);
            if (mode == 0U) {
                Max(poolLocal, poolLocal, xFloat, tileC);
            } else {
                Add(poolLocal, poolLocal, xFloat, tileC);
            }
        } else {
            LocalTensor<half> halfTmp = halfTmpBuf.Get<half>();
            LocalTensor<float> xFloat = xFloatBuf.Get<float>();
            Cast(halfTmp, xLocal, RoundMode::CAST_NONE, tileC);
            Cast(xFloat, halfTmp, RoundMode::CAST_NONE, tileC);
            if (mode == 0U) {
                Max(poolLocal, poolLocal, xFloat, tileC);
            } else {
                Add(poolLocal, poolLocal, xFloat, tileC);
            }
        }
    }

    __aicore__ inline void StoreResult(uint64_t outputOffset, LocalTensor<float>& poolLocal, uint32_t curC)
    {
        LocalTensor<T> yOut = yQueue.template AllocTensor<T>();
        if constexpr (std::is_same<T, float>::value) {
            Adds(yOut, poolLocal, 0.0f, tileC);
        } else if constexpr (std::is_same<T, half>::value) {
            Cast(yOut, poolLocal, RoundMode::CAST_ROUND, tileC);
        } else {
            LocalTensor<half> halfTmp = halfTmpBuf.Get<half>();
            Cast(halfTmp, poolLocal, RoundMode::CAST_ROUND, tileC);
            Cast(yOut, halfTmp, RoundMode::CAST_RINT, tileC);
        }
        yQueue.EnQue(yOut);
        LocalTensor<T> yDeq = yQueue.template DeQue<T>();
        CopyOut(outputOffset, yDeq, curC);
        yQueue.FreeTensor(yDeq);
    }

    __aicore__ inline void ProcessOne(uint32_t b, uint32_t oh, uint32_t ow, uint32_t cBase, uint32_t curC)
    {
        LocalTensor<float> poolLocal = poolBuf.Get<float>();
        if (mode == 0U) {
            Duplicate(poolLocal, -65504.0f, tileC);
        } else {
            Duplicate(poolLocal, 0.0f, tileC);
        }

        uint32_t hStart;
        uint32_t hEnd;
        uint32_t wStart;
        uint32_t wEnd;
        GetWindow(oh, ow, hStart, hEnd, wStart, wEnd);

        for (uint32_t ih = hStart; ih < hEnd; ++ih) {
            for (uint32_t iw = wStart; iw < wEnd; ++iw) {
                const uint64_t inputOffset = ((static_cast<uint64_t>(b) * height + ih) * width + iw) * channels + cBase;
                LocalTensor<T> xIn = xQueue.template AllocTensor<T>();
                CopyIn(xIn, inputOffset, curC);
                xQueue.EnQue(xIn);
                LocalTensor<T> xDeq = xQueue.template DeQue<T>();
                Accumulate(poolLocal, xDeq);
                xQueue.FreeTensor(xDeq);
            }
        }

        if (mode == 1U) {
            Muls(poolLocal, poolLocal, windowRecip, tileC);
        }

        const uint64_t outputOffset = ((static_cast<uint64_t>(b) * outH + oh) * outW + ow) * channels + cBase;
        StoreResult(outputOffset, poolLocal, curC);
    }

private:
    TPipe* pipe = nullptr;
    TQue<TPosition::VECIN, BUFFER_NUM> xQueue;
    TQue<TPosition::VECOUT, 1> yQueue;
    TBuf<TPosition::VECCALC> xFloatBuf;
    TBuf<TPosition::VECCALC> poolBuf;
    TBuf<TPosition::VECCALC> halfTmpBuf;
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;

    uint32_t batch = 0;
    uint32_t height = 0;
    uint32_t width = 0;
    uint32_t channels = 0;
    uint32_t outH = 0;
    uint32_t outW = 0;
    uint32_t mode = 0;
    uint32_t globalPooling = 0;
    uint32_t windowH = 0;
    uint32_t windowW = 0;
    uint32_t strideH = 0;
    uint32_t strideW = 0;
    uint32_t padLeft = 0;
    uint32_t padRight = 0;
    uint32_t padTop = 0;
    uint32_t padBottom = 0;
    uint32_t ceilMode = 0;
    uint32_t tileC = 0;
    uint32_t baseTasks = 0;
    uint32_t pivot = 0;
    float windowRecip = 0.0f;
    uint32_t myTasks = 0;
    uint32_t taskStart = 0;
    uint32_t taskEnd = 0;
};

}  // namespace NsPooling

#endif  // POOLING_H_
