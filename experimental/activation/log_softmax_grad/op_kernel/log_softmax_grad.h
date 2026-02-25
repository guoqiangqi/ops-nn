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
 * \file log_softmax_grad.h
 * \brief LogSoftmaxGrad Kernel Implementation
 *
 * This file implements the core computation logic for LogSoftmaxGrad operator.
 * Algorithm: grad_x = grad - exp(x) * sum(grad)
 * Where:
 *   - grad: upstream gradient (dL/dy)
 *   - x: logsoftmax output (y = logsoftmax(input))
 *   - grad_x: gradient w.r.t. input (dL/dx)
 */

#ifndef LOG_SOFTMAX_GRAD_H
#define LOG_SOFTMAX_GRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "log_softmax_grad_tiling_data.h"
#include "log_softmax_grad_tiling_key.h"

namespace NsLogSoftmaxGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_X>
class KernelLogSoftmaxGrad {
public:
    __aicore__ inline KernelLogSoftmaxGrad() {}

    /**
     * @brief Initialize kernel with tiling parameters
     * @param grad GM address of grad input (upstream gradient)
     * @param x GM address of x input (logsoftmax output)
     * @param y GM address of y output
     * @param tilingData Pointer to tiling parameters
     */
    __aicore__ inline void Init(
        GM_ADDR grad,
        GM_ADDR x,
        GM_ADDR y,
        optiling::LogSoftmaxGradTilingData* tilingData);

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
    TQue<QuePosition::VECIN, BUFFER_NUM> inQGrad;      // Input queue for grad
    TQue<QuePosition::VECIN, BUFFER_NUM> inQX;         // Input queue for x (logsoftmax output)
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQY;       // Output queue

    // Temporary Buffers for computation
    TBuf<QuePosition::VECCALC> tmpExp;          // exp(x)
    TBuf<QuePosition::VECCALC> tmpSumBroadcast; // broadcast sum result

    // For float16/bfloat16 precision improvement
    TBuf<QuePosition::VECCALC> tmpGradF32;      // grad in float32
    TBuf<QuePosition::VECCALC> tmpXF32;         // x in float32

    // Global Memory references
    GlobalTensor<TYPE_X> gradGm;
    GlobalTensor<TYPE_X> xGm;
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
__aicore__ inline void KernelLogSoftmaxGrad<TYPE_X>::Init(
    GM_ADDR grad,
    GM_ADDR x,
    GM_ADDR y,
    optiling::LogSoftmaxGradTilingData* tilingData)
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
    gradGm.SetGlobalBuffer((__gm__ TYPE_X*)grad + globalBufferOffset, this->coreDataNum);
    xGm.SetGlobalBuffer((__gm__ TYPE_X*)x + globalBufferOffset, this->coreDataNum);
    yGm.SetGlobalBuffer((__gm__ TYPE_X*)y + globalBufferOffset, this->coreDataNum);

    // Initialize input/output queues (double buffering)
    pipe.InitBuffer(inQGrad, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(inQX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(outQY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));

    // Initialize temporary buffers based on data type
    if constexpr (std::is_same_v<TYPE_X, float>) {
        // float32: direct computation
        // Buffers: tmpExp + tmpSumBroadcast = 2 TBuf
        pipe.InitBuffer(tmpExp, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpSumBroadcast, this->tileDataNum * sizeof(float));
    } else {
        // float16/bfloat16: need float32 conversion for precision
        // Buffers: tmpGradF32 + tmpXF32 + tmpExp + tmpSumBroadcast = 4 TBuf
        pipe.InitBuffer(tmpGradF32, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpXF32, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpExp, this->tileDataNum * sizeof(float));
        pipe.InitBuffer(tmpSumBroadcast, this->tileDataNum * sizeof(float));
    }
}

//==============================================================================
// Process Implementation
//==============================================================================
template <typename TYPE_X>
__aicore__ inline void KernelLogSoftmaxGrad<TYPE_X>::Process()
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
__aicore__ inline void KernelLogSoftmaxGrad<TYPE_X>::CopyIn(int32_t progress)
{
    // Determine current tile size
    if (progress < static_cast<int32_t>(this->tileNum)) {
        this->processDataNum = this->tileDataNum;
    } else {
        this->processDataNum = this->tailDataNum;
    }

    // Allocate local tensors from queues
    LocalTensor<TYPE_X> gradLocal = inQGrad.AllocTensor<TYPE_X>();
    LocalTensor<TYPE_X> xLocal = inQX.AllocTensor<TYPE_X>();

    // Copy from GM to UB
    DataCopy(gradLocal, gradGm[progress * this->tileDataNum], this->processDataNum);
    DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);

    // Enqueue for computation
    inQGrad.EnQue(gradLocal);
    inQX.EnQue(xLocal);
}

//==============================================================================
// CopyOut Implementation
//==============================================================================
template <typename TYPE_X>
__aicore__ inline void KernelLogSoftmaxGrad<TYPE_X>::CopyOut(int32_t progress)
{
    // Dequeue computed result
    LocalTensor<TYPE_X> yLocal = outQY.DeQue<TYPE_X>();

    // Copy from UB to GM
    DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);

    // Free tensor
    outQY.FreeTensor(yLocal);
}

//==============================================================================
// Compute Implementation
//==============================================================================
template <typename TYPE_X>
__aicore__ inline void KernelLogSoftmaxGrad<TYPE_X>::Compute(int32_t progress)
{
    // Dequeue inputs
    LocalTensor<TYPE_X> gradLocal = inQGrad.DeQue<TYPE_X>();
    LocalTensor<TYPE_X> xLocal = inQX.DeQue<TYPE_X>();
    LocalTensor<TYPE_X> yLocal = outQY.AllocTensor<TYPE_X>();

    if constexpr (std::is_same_v<TYPE_X, float>) {
        //======================================================================
        // float32 direct computation
        // Algorithm: grad_x = grad - exp(x) * sum(grad)
        //======================================================================
        LocalTensor<float> expLocal = tmpExp.Get<float>();
        LocalTensor<float> sumBroadcastLocal = tmpSumBroadcast.Get<float>();

        // Step 1: Compute exp(x) where x is logsoftmax output
        // exp(logsoftmax(input)) = softmax(input)
        Exp(expLocal, xLocal, this->processDataNum);

        // Special case: axisSize == 1
        // When reducing over a single element, grad_x = grad - exp(x) * grad = grad * (1 - exp(x))
        if (this->axisSize == 1) {
            // sum(grad) = grad (single element)
            // grad_x = grad - exp(x) * grad = grad * (1 - exp(x))
            // For logsoftmax over single element: exp(logsoftmax) = 1, so grad_x = 0
            Duplicate(yLocal, static_cast<float>(0.0f), this->processDataNum);
        } else {
            // Process row by row for robustness
            uint64_t outerSize = this->processDataNum / this->axisSize;

            for (uint64_t row = 0; row < outerSize; row++) {
                uint64_t rowOffset = row * this->axisSize;

                // Step 2: Compute sum(grad) for this row
                LocalTensor<float> sumBroadcastRowSlice = sumBroadcastLocal[rowOffset];

                // Sum the grad elements in this row
                float sumValue = 0.0f;
                for (uint64_t j = 0; j < this->axisSize; j++) {
                    sumValue += gradLocal.GetValue(rowOffset + j);
                }

                // Step 3: Broadcast sum value to entire row
                Duplicate(sumBroadcastRowSlice, sumValue, this->axisSize);
            }

            // Step 4: Compute exp(x) * sum(grad)
            Mul(sumBroadcastLocal, expLocal, sumBroadcastLocal, this->processDataNum);

            // Step 5: Compute final gradient: grad_x = grad - exp(x) * sum(grad)
            Sub(yLocal, gradLocal, sumBroadcastLocal, this->processDataNum);
        }

    } else {
        //======================================================================
        // float16/bfloat16 with precision improvement
        // Algorithm: grad_x = grad - exp(x) * sum(grad)
        //======================================================================
        LocalTensor<float> gradF32 = tmpGradF32.Get<float>();
        LocalTensor<float> xF32 = tmpXF32.Get<float>();
        LocalTensor<float> expLocal = tmpExp.Get<float>();
        LocalTensor<float> sumBroadcastLocal = tmpSumBroadcast.Get<float>();

        // Convert to float32 for higher precision
        Cast(gradF32, gradLocal, RoundMode::CAST_NONE, this->processDataNum);
        Cast(xF32, xLocal, RoundMode::CAST_NONE, this->processDataNum);

        // Step 1: Compute exp(x) in float32
        Exp(expLocal, xF32, this->processDataNum);

        // Special case: axisSize == 1
        if (this->axisSize == 1) {
            Duplicate(yLocal, static_cast<TYPE_X>(0.0f), this->processDataNum);
        } else {
            // Process row by row for robustness
            uint64_t outerSize = this->processDataNum / this->axisSize;

            for (uint64_t row = 0; row < outerSize; row++) {
                uint64_t rowOffset = row * this->axisSize;

                // Step 2: Compute sum(grad) for this row
                LocalTensor<float> sumBroadcastRowSlice = sumBroadcastLocal[rowOffset];

                // Sum the grad elements in this row
                float sumValue = 0.0f;
                for (uint64_t j = 0; j < this->axisSize; j++) {
                    sumValue += gradF32.GetValue(rowOffset + j);
                }

                // Step 3: Broadcast sum value to entire row
                Duplicate(sumBroadcastRowSlice, sumValue, this->axisSize);
            }

            // Step 4: Compute exp(x) * sum(grad) in float32
            Mul(sumBroadcastLocal, expLocal, sumBroadcastLocal, this->processDataNum);

            // Step 5: Compute final gradient in float32
            // grad_x_f32 = grad - exp(x) * sum(grad)
            LocalTensor<float> gradXF32 = tmpXF32.Get<float>();  // Reuse tmpXF32
            Sub(gradXF32, gradF32, sumBroadcastLocal, this->processDataNum);

            // Convert back to original type
            Cast(yLocal, gradXF32, RoundMode::CAST_ROUND, this->processDataNum);
        }
    }

    // Enqueue output and free inputs
    outQY.EnQue(yLocal);
    inQGrad.FreeTensor(gradLocal);
    inQX.FreeTensor(xLocal);
}

} // namespace NsLogSoftmaxGrad

#endif // LOG_SOFTMAX_GRAD_H
