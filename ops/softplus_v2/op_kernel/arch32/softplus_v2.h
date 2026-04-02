/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file softplus_v2.h
 * \brief SoftplusV2 kernel implementation (arch32)
 *
 * Iteration 1: FP32 direct compute path (TilingKey_0)
 *   - 5 buffers + cmpMask, tileLength=9728
 *   - Compute chain: Muls(beta*x) -> Compare(<=threshold) -> Exp -> Adds(+1) -> Log -> Muls(invBeta) -> Select
 *   - Double Buffer pipeline (inQueue/outQueue depth=2)
 *   - tmpBuf uses TBuf<VECCALC>
 *   - cmpMask independently allocated, ceil(tileLength/8) aligned 256B
 *
 * FP16/BF16 paths are skeleton stubs for iteration 2.
 */

#ifndef SOFTPLUS_V2_H
#define SOFTPLUS_V2_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softplus_v2_tiling_data.h"
#include "softplus_v2_tiling_key.h"

namespace NsSoftplusV2 {

using namespace AscendC;

template <typename T>
class SoftplusV2 {
    static constexpr int32_t BUFFER_NUM = 2; // Double Buffer

public:
    __aicore__ inline SoftplusV2() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SoftplusV2TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

    // FP32 direct compute
    __aicore__ inline void ComputeFp32(AscendC::LocalTensor<float>& xLocal,
                                       AscendC::LocalTensor<float>& yLocal,
                                       int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> cmpMaskBuf;

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;

    int64_t blockLength_ = 0;
    int64_t tileLength_ = 0;
    float beta_ = 1.0f;
    float threshold_ = 20.0f;
    float invBeta_ = 1.0f;
};

template <typename T>
__aicore__ inline void SoftplusV2<T>::Init(GM_ADDR x, GM_ADDR y, const SoftplusV2TilingData* tilingData)
{
    int64_t blockIdx = AscendC::GetBlockIdx();
    int64_t remainderLength = tilingData->totalLength - tilingData->blockFactor * blockIdx;
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    tileLength_ = tilingData->tileLength;
    beta_ = tilingData->beta;
    threshold_ = tilingData->threshold;
    invBeta_ = tilingData->invBeta;

    xGm.SetGlobalBuffer((__gm__ T*)x + tilingData->blockFactor * blockIdx, blockLength_);
    yGm.SetGlobalBuffer((__gm__ T*)y + tilingData->blockFactor * blockIdx, blockLength_);

    // Init buffers based on data type
    if constexpr (std::is_same_v<T, float>) {
        // FP32: inQueue(2*tile*4) + outQueue(2*tile*4) + tmpBuf(tile*4) + cmpMask
        pipe.InitBuffer(inQueue, BUFFER_NUM, tileLength_ * sizeof(float));
        pipe.InitBuffer(outQueue, BUFFER_NUM, tileLength_ * sizeof(float));
        pipe.InitBuffer(tmpBuf, tileLength_ * sizeof(float));
        // cmpMask: ceil(tileLength/8) aligned to 256 bytes
        uint32_t cmpMaskBytes = static_cast<uint32_t>(((tileLength_ / 8 + 255) / 256) * 256);
        pipe.InitBuffer(cmpMaskBuf, cmpMaskBytes);
    } else {
        // FP16/BF16 skeleton - will be implemented in iteration 2
        // For now, allocate with same pattern as FP32 to allow compilation
        pipe.InitBuffer(inQueue, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe.InitBuffer(outQueue, BUFFER_NUM, tileLength_ * sizeof(T));
        pipe.InitBuffer(tmpBuf, tileLength_ * sizeof(float));
        uint32_t cmpMaskBytes = static_cast<uint32_t>(((tileLength_ / 8 + 255) / 256) * 256);
        pipe.InitBuffer(cmpMaskBuf, cmpMaskBytes);
    }
}

template <typename T>
__aicore__ inline void SoftplusV2<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inQueue.template AllocTensor<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(xLocal, xGm[progress * tileLength_], copyParams, {false, 0, 0, 0});
    inQueue.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void SoftplusV2<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> yLocal = outQueue.template DeQue<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(yGm[progress * tileLength_], yLocal, copyParams);
    outQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void SoftplusV2<T>::ComputeFp32(AscendC::LocalTensor<float>& xLocal,
                                                   AscendC::LocalTensor<float>& yLocal,
                                                   int64_t currentNum)
{
    // Get tmp buffer for intermediate results
    AscendC::LocalTensor<float> tmp = tmpBuf.Get<float>();
    // Get cmpMask buffer
    AscendC::LocalTensor<uint8_t> cmpMask = cmpMaskBuf.Get<uint8_t>();

    // Align count to 64 elements for Compare 256B alignment
    int64_t alignedCount = ((currentNum + 63) / 64) * 64;
    // Use tileLength_ which is already aligned
    uint32_t computeCount = static_cast<uint32_t>(
        (alignedCount > tileLength_) ? tileLength_ : alignedCount);

    // Step 1: tmp = beta * x
    AscendC::Muls<float>(tmp, xLocal, beta_, computeCount);

    // Step 2: Compare(cmpMask, tmp, thresholdTensor, LE) -- beta*x <= threshold
    // Compare API requires two tensors; use yLocal temporarily to hold threshold scalar
    AscendC::Duplicate<float>(yLocal, threshold_, computeCount);
    AscendC::Compare<float>(cmpMask, tmp, yLocal, AscendC::CMPMODE::LE, computeCount);

    // Step 3: tmp = exp(beta * x)
    AscendC::Exp<float>(tmp, tmp, computeCount);

    // Step 4: tmp = 1 + exp(beta * x)
    AscendC::Adds<float>(tmp, tmp, 1.0f, computeCount);

    // Step 5: tmp = ln(1 + exp(beta * x))
    AscendC::Log<float>(tmp, tmp, computeCount);

    // Step 6: tmp = (1/beta) * ln(1 + exp(beta * x))
    AscendC::Muls<float>(tmp, tmp, invBeta_, computeCount);

    // Step 7: y = Select(cmpMask ? tmp : x)
    // selMask bit=1 -> src0(tmp, softplus result), bit=0 -> src1(xLocal, passthrough)
    // Compare LE: bit=1 when beta*x <= threshold -> select softplus
    //             bit=0 when beta*x >  threshold -> select x
    AscendC::Select<float>(yLocal, cmpMask, tmp, xLocal,
                           AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE,
                           computeCount);
}

template <typename T>
__aicore__ inline void SoftplusV2<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> xLocal = inQueue.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outQueue.template AllocTensor<T>();

    if constexpr (std::is_same_v<T, float>) {
        ComputeFp32(xLocal, yLocal, currentNum);
    } else {
        // FP16/BF16 skeleton stub - will be implemented in iteration 2
        // For now, just copy input to output to allow compilation
        AscendC::DataCopy<T>(yLocal, xLocal, static_cast<uint32_t>(tileLength_));
    }

    outQueue.template EnQue<T>(yLocal);
    inQueue.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void SoftplusV2<T>::Process()
{
    int64_t loopCount = (blockLength_ + tileLength_ - 1) / tileLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - tileLength_ * i) : tileLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsSoftplusV2

#endif // SOFTPLUS_V2_H
