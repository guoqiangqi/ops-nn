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
 * \file softmax_grad.h
 * \brief SoftmaxGrad Kernel Implementation
 *
 * This file implements the core computation logic for SoftmaxGrad operator.
 * Algorithm: grad_x = grad_softmax * softmax - sum(grad_softmax * softmax, axis=-1) * softmax
 */

#ifndef SOFTMAX_GRAD_H
#define SOFTMAX_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_grad_tiling_data.h"
#include "softmax_grad_tiling_key.h"

namespace NsSoftmaxGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_X>
class KernelSoftmaxGrad {
public:
    __aicore__ inline KernelSoftmaxGrad() {}

    /**
     * @brief Initialize kernel with tiling parameters
     * @param softmax GM address of softmax input
     * @param grad_softmax GM address of grad_softmax input
     * @param grad_x GM address of grad_x output
     * @param tilingData Pointer to tiling parameters
     */
    __aicore__ inline void Init(
        GM_ADDR x,
        GM_ADDR grad_softmax,
        GM_ADDR y,
        SoftmaxGradTilingData* tilingData);

    /**
     * @brief Main processing loop
     */
    __aicore__ inline void Process();

private:
    /**
     * @brief Copy input data from GM to UB
     * @param progress Current tile index
     */
    __aicore__ inline void CopyIn(int32_t progress);

    /**
     * @brief Perform computation on UB data
     * @param progress Current tile index
     */
    __aicore__ inline void Compute(int32_t progress);

    /**
     * @brief Copy output data from UB to GM
     * @param progress Current tile index
     */
    __aicore__ inline void CopyOut(int32_t progress);

private:
    // Pipeline and Queues
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQSoftmax;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQGradSoftmax;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQY;

    // Temporary Buffers for computation
    TBuf<QuePosition::VECCALC> tmpMul;          // grad_softmax * softmax
    TBuf<QuePosition::VECCALC> tmpSumBroadcast; // broadcast sum result

    // For float16/bfloat16 precision improvement (Phase 2)
    TBuf<QuePosition::VECCALC> tmpSoftmaxF32;
    TBuf<QuePosition::VECCALC> tmpGradF32;

    // Global Memory references
    GlobalTensor<TYPE_X> xGm;
    GlobalTensor<TYPE_X> gradSoftmaxGm;
    GlobalTensor<TYPE_X> yGm;

    // Tiling parameters
    uint64_t blockIdx;           // Current core ID
    uint64_t coreDataNum;        // Data elements for this core
    uint64_t tileNum;            // Number of full tiles
    uint64_t tileDataNum;        // Elements per tile
    uint64_t tailDataNum;        // Elements in tail tile
    uint64_t axisSize;           // Size of reduction axis
    uint64_t processDataNum;     // Current processing data count
};

//==============================================================================
// Init Implementation
//==============================================================================
template <typename TYPE_X>
__aicore__ inline void KernelSoftmaxGrad<TYPE_X>::Init(
    GM_ADDR x,
    GM_ADDR grad_softmax,
    GM_ADDR y,
    SoftmaxGradTilingData* tilingData)
{
    ASSERT(GetBlockNum() != 0 && "block dim cannot be zero!");

    // Get current core ID
    blockIdx = GetBlockIdx();

    // Extract tiling parameters
    this->tileDataNum = tilingData->tileDataNum;
    this->axisSize = tilingData->axisSize;

    // Determine this core's data range
    uint64_t bigCoreNum = tilingData->bigCoreNum;
    uint64_t globalBufferOffset;

    if (blockIdx < bigCoreNum) {
        // Big core
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->bigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
        globalBufferOffset = blockIdx * tilingData->bigCoreDataNum;
    } else {
        // Small core
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->smallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalBufferOffset = bigCoreNum * tilingData->bigCoreDataNum +
                            (blockIdx - bigCoreNum) * tilingData->smallCoreDataNum;
    }

    // Set Global Memory buffers with offset
    xGm.SetGlobalBuffer((__gm__ TYPE_X*)x + globalBufferOffset, this->coreDataNum);
    gradSoftmaxGm.SetGlobalBuffer((__gm__ TYPE_X*)grad_softmax + globalBufferOffset, this->coreDataNum);
    yGm.SetGlobalBuffer((__gm__ TYPE_X*)y + globalBufferOffset, this->coreDataNum);

    // Initialize input/output queues (double buffering)
    pipe.InitBuffer(inQSoftmax, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(inQGradSoftmax, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(outQY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));

    // Initialize temporary buffers based on data type
    if constexpr (std::is_same_v<TYPE_X, float>) {
        // float32: direct computation
        // Buffers: tmpMul + tmpSumBroadcast = 2 TBuf
        pipe.InitBuffer(tmpMul, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpSumBroadcast, this->tileDataNum * sizeof(float));
    } else {
        // float16/bfloat16: need float32 conversion for precision
        // Buffers: tmpSoftmaxF32 + tmpGradF32 + tmpMul + tmpSumBroadcast = 4 TBuf
        pipe.InitBuffer(tmpSoftmaxF32, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpGradF32, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpMul, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpSumBroadcast, this->tileDataNum * sizeof(float));
    }
}

//==============================================================================
// Process Implementation
//==============================================================================
template <typename TYPE_X>
__aicore__ inline void KernelSoftmaxGrad<TYPE_X>::Process()
{
    // Calculate total loop count (full tiles + tail tile)
    int32_t loopCount = this->tileNum;
    if (this->tailDataNum > 0) {
        loopCount += 1;
    }

    // Pipeline processing
    for (int32_t i = 0; i < loopCount; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

//==============================================================================
// CopyIn Implementation
//==============================================================================
template <typename TYPE_X>
__aicore__ inline void KernelSoftmaxGrad<TYPE_X>::CopyIn(int32_t progress)
{
    // Determine current tile size
    if (progress < this->tileNum) {
        this->processDataNum = this->tileDataNum;
    } else {
        this->processDataNum = this->tailDataNum;
    }

    // Allocate local tensors from queues
    LocalTensor<TYPE_X> softmaxLocal = inQSoftmax.AllocTensor<TYPE_X>();
    LocalTensor<TYPE_X> gradSoftmaxLocal = inQGradSoftmax.AllocTensor<TYPE_X>();

    // Copy from GM to UB
    DataCopy(softmaxLocal, xGm[progress * this->tileDataNum], this->processDataNum);
    DataCopy(gradSoftmaxLocal, gradSoftmaxGm[progress * this->tileDataNum], this->processDataNum);

    // Enqueue for computation
    inQSoftmax.EnQue(softmaxLocal);
    inQGradSoftmax.EnQue(gradSoftmaxLocal);
}

//==============================================================================
// CopyOut Implementation
//==============================================================================
template <typename TYPE_X>
__aicore__ inline void KernelSoftmaxGrad<TYPE_X>::CopyOut(int32_t progress)
{
    // Dequeue computed result
    LocalTensor<TYPE_X> gradXLocal = outQY.DeQue<TYPE_X>();

    // Copy from UB to GM
    DataCopy(yGm[progress * this->tileDataNum], gradXLocal, this->processDataNum);

    // Free tensor
    outQY.FreeTensor(gradXLocal);
}

//==============================================================================
// Compute Implementation
//==============================================================================
template <typename TYPE_X>
__aicore__ inline void KernelSoftmaxGrad<TYPE_X>::Compute(int32_t progress)
{
    // Dequeue inputs
    LocalTensor<TYPE_X> softmaxLocal = inQSoftmax.DeQue<TYPE_X>();
    LocalTensor<TYPE_X> gradSoftmaxLocal = inQGradSoftmax.DeQue<TYPE_X>();
    LocalTensor<TYPE_X> gradXLocal = outQY.AllocTensor<TYPE_X>();

    if constexpr (std::is_same_v<TYPE_X, float>) {
        //======================================================================
        // float32 direct computation
        //======================================================================
        LocalTensor<float> mulLocal = tmpMul.Get<float>();
        LocalTensor<float> sumBroadcastLocal = tmpSumBroadcast.Get<float>();

        // Step 1: tmp = grad_softmax * softmax
        Mul(mulLocal, gradSoftmaxLocal, softmaxLocal, this->processDataNum);

        // Special case: axisSize == 1 (degenerate case)
        // When softmax is over a single element, softmax = 1.0 and grad_x = 0.0
        if (this->axisSize == 1) {
            Duplicate(gradXLocal, static_cast<float>(0.0f), this->processDataNum);
        } else {
            // Process row by row for robustness
            uint64_t outerSize = this->processDataNum / this->axisSize;

            for (uint64_t row = 0; row < outerSize; row++) {
                uint64_t rowOffset = row * this->axisSize;

                // Step 2: Compute sum for this row
                LocalTensor<float> sumBroadcastRowSlice = sumBroadcastLocal[rowOffset];

                // Sum the row elements
                float sumValue = 0.0f;
                for (uint64_t j = 0; j < this->axisSize; j++) {
                    sumValue += mulLocal.GetValue(rowOffset + j);
                }

                // Step 3: Broadcast sum value to entire row: sumBroadcast[row,:] = sumValue
                Duplicate(sumBroadcastRowSlice, sumValue, this->axisSize);
            }

            // Step 4: Compute sum * softmax
            Mul(sumBroadcastLocal, sumBroadcastLocal, softmaxLocal, this->processDataNum);

            // Step 5: Compute final gradient
            // grad_x = grad_softmax * softmax - sum * softmax = mul - sum_broadcast
            Sub(gradXLocal, mulLocal, sumBroadcastLocal, this->processDataNum);
        }

    } else {
        //======================================================================
        // float16/bfloat16 with precision improvement
        //======================================================================
        LocalTensor<float> softmaxF32 = tmpSoftmaxF32.Get<float>();
        LocalTensor<float> gradF32 = tmpGradF32.Get<float>();
        LocalTensor<float> mulLocal = tmpMul.Get<float>();
        LocalTensor<float> sumBroadcastLocal = tmpSumBroadcast.Get<float>();

        // Convert to float32 for higher precision
        Cast(softmaxF32, softmaxLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(gradF32, gradSoftmaxLocal, RoundMode::CAST_NONE, this->processDataNum);

        // Special case: axisSize == 1 (degenerate case)
        // When softmax is over a single element, softmax = 1.0 and grad_x = 0.0
        if (this->axisSize == 1) {
            Duplicate(gradXLocal, static_cast<TYPE_X>(0.0f), this->processDataNum);
        } else {
            // Step 1: tmp = grad_softmax * softmax (in float32)
            Mul(mulLocal, gradF32, softmaxF32, this->processDataNum);

            // Process row by row for robustness
            uint64_t outerSize = this->processDataNum / this->axisSize;

            for (uint64_t row = 0; row < outerSize; row++) {
                uint64_t rowOffset = row * this->axisSize;

                // Step 2: Compute sum for this row
                LocalTensor<float> sumBroadcastRowSlice = sumBroadcastLocal[rowOffset];

                // Sum the row elements
                float sumValue = 0.0f;
                for (uint64_t j = 0; j < this->axisSize; j++) {
                    sumValue += mulLocal.GetValue(rowOffset + j);
                }

                // Step 3: Broadcast sum value to entire row
                Duplicate(sumBroadcastRowSlice, sumValue, this->axisSize);
            }

            // Step 4: Compute sum * softmax (in float32)
            Mul(sumBroadcastLocal, sumBroadcastLocal, softmaxF32, this->processDataNum);

            // Step 5: Compute final gradient in float32
            // grad_x_f32 = grad_softmax * softmax - sum * softmax = mul - sum_broadcast
            LocalTensor<float> gradXF32 = tmpSoftmaxF32.Get<float>();  // Reuse tmpSoftmaxF32
            Sub(gradXF32, mulLocal, sumBroadcastLocal, this->processDataNum);

            // Convert back to original type
            Cast(gradXLocal, gradXF32, RoundMode::CAST_ROUND, this->processDataNum);
        }
    }

    // Enqueue output and free inputs
    outQY.EnQue(gradXLocal);
    inQSoftmax.FreeTensor(softmaxLocal);
    inQGradSoftmax.FreeTensor(gradSoftmaxLocal);
}

} // namespace NsSoftmaxGrad

#endif // SOFTMAX_GRAD_H
