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


/**
 * \file soft_margin_loss.h
 * \brief SoftMarginLoss kernel class definition (arch32 - Ascend910B)
 *
 * Computes SoftMarginLoss: L[i] = max(0, -t*x) + log(1 + exp(-|t*x|))
 * where x = self[i], t = target[i]
 *
 * Iteration 1: float32 + reduction='none' (elementwise output)
 * Iteration 2: float32 + reduction='mean'/'sum' (workspace cross-core reduction)
 * Skeleton pre-embedded for: float16+none, float16+reduce
 *
 * Uses double buffering (depth=2) for pipeline parallelism:
 * - CopyIn:  GM -> UB (self and target data transfer)
 * - Compute: UB vector computation (softmarginloss formula)
 * - CopyOut: UB -> GM (output data transfer)
 *
 * Reduce path (Iteration 2) uses two-phase reduction:
 * - Phase 1: Each core computes elementwise loss, then ReduceSum for local partial sum
 * - Phase 2: Core 0 reads all partial sums from workspace, aggregates, writes scalar output
 */
#ifndef SOFT_MARGIN_LOSS_H
#define SOFT_MARGIN_LOSS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "soft_margin_loss_tiling_data.h"
#include "soft_margin_loss_tiling_key.h"

namespace NsSoftMarginLoss {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

// ============================================================================
// SoftMarginLossNone - Elementwise path (reduction='none')
// Float32 implementation for Iteration 1
// ============================================================================
class SoftMarginLossNone {
public:
    __aicore__ inline SoftMarginLossNone() {}

    __aicore__ inline void Init(GM_ADDR selfGm, GM_ADDR targetGm, GM_ADDR outputGm,
                                 const SoftMarginLossTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> selfQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> targetQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    TBuf<QuePosition::VECCALC> tmpBuf1;  // tx, abs_tx, exp, log
    TBuf<QuePosition::VECCALC> tmpBuf2;  // neg_tx, max_val

    GlobalTensor<float> selfGM;
    GlobalTensor<float> targetGM;
    GlobalTensor<float> outputGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// ============================================================================
// Init - Initialize GM pointers and allocate UB buffers
// ============================================================================
__aicore__ inline void SoftMarginLossNone::Init(GM_ADDR selfGm, GM_ADDR targetGm, GM_ADDR outputGm,
                                                  const SoftMarginLossTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;

    // Guard: empty tensor or idle core - skip buffer allocation
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    int64_t coreOffset = tilingData->blockFactor * AscendC::GetBlockIdx();
    selfGM.SetGlobalBuffer((__gm__ float*)selfGm + coreOffset, blockLength_);
    targetGM.SetGlobalBuffer((__gm__ float*)targetGm + coreOffset, blockLength_);
    outputGM.SetGlobalBuffer((__gm__ float*)outputGm + coreOffset, blockLength_);

    pipe.InitBuffer(selfQueue, BUFFER_NUM, ubLength_ * sizeof(float));
    pipe.InitBuffer(targetQueue, BUFFER_NUM, ubLength_ * sizeof(float));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf2, ubLength_ * sizeof(float));
}

// ============================================================================
// CopyIn - Transfer self and target data from GM to UB
// ============================================================================
__aicore__ inline void SoftMarginLossNone::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<float> selfLocal = selfQueue.AllocTensor<float>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(selfLocal, selfGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    selfQueue.EnQue(selfLocal);

    AscendC::LocalTensor<float> targetLocal = targetQueue.AllocTensor<float>();
    AscendC::DataCopyPad(targetLocal, targetGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    targetQueue.EnQue(targetLocal);
}

// ============================================================================
// Compute - SoftMarginLoss formula: L = max(0, -tx) + log(1 + exp(-|tx|))
// where tx = target * self
// ============================================================================
__aicore__ inline void SoftMarginLossNone::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<float> selfLocal = selfQueue.DeQue<float>();
    AscendC::LocalTensor<float> targetLocal = targetQueue.DeQue<float>();
    AscendC::LocalTensor<float> outputLocal = outputQueue.AllocTensor<float>();
    AscendC::LocalTensor<float> txLocal = tmpBuf1.Get<float>();      // reused: tx -> abs -> exp -> log
    AscendC::LocalTensor<float> negTxLocal = tmpBuf2.Get<float>();   // reused: neg_tx -> max_val

    // Step 1: tx = target * self
    AscendC::Mul(txLocal, targetLocal, selfLocal, currentNum);

    // Step 2: neg_tx = -tx
    AscendC::Muls(negTxLocal, txLocal, static_cast<float>(-1.0f), currentNum);

    // Step 3: abs_tx = |tx| (reuse txLocal)
    AscendC::Abs(txLocal, txLocal, currentNum);

    // Step 4: -|tx| (reuse txLocal)
    AscendC::Muls(txLocal, txLocal, static_cast<float>(-1.0f), currentNum);

    // Step 5: exp(-|tx|) (reuse txLocal)
    AscendC::Exp(txLocal, txLocal, currentNum);

    // Step 6: 1 + exp(-|tx|) (reuse txLocal)
    AscendC::Adds(txLocal, txLocal, static_cast<float>(1.0f), currentNum);

    // Step 7: log(1 + exp(-|tx|)) (reuse txLocal)
    AscendC::Log(txLocal, txLocal, currentNum);

    // Step 8: max(0, neg_tx) (reuse negTxLocal)
    AscendC::Maxs(negTxLocal, negTxLocal, static_cast<float>(0.0f), currentNum);

    // Step 9: L = max(0, -tx) + log(1 + exp(-|tx|))
    AscendC::Add(outputLocal, negTxLocal, txLocal, currentNum);

    outputQueue.EnQue<float>(outputLocal);
    selfQueue.FreeTensor(selfLocal);
    targetQueue.FreeTensor(targetLocal);
}

// ============================================================================
// CopyOut - Transfer output data from UB to GM
// ============================================================================
__aicore__ inline void SoftMarginLossNone::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<float> outputLocal = outputQueue.DeQue<float>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(outputGM[progress * ubLength_], outputLocal, copyParams);
    outputQueue.FreeTensor(outputLocal);
}

// ============================================================================
// Process - Main loop: iterate over tiles
// ============================================================================
__aicore__ inline void SoftMarginLossNone::Process()
{
    // Guard: empty tensor or idle core - nothing to process
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

// ============================================================================
// SoftMarginLossReduce - Reduction path (reduction='mean'/'sum')
// Float32 implementation for Iteration 2
//
// Two-phase cross-core reduction:
//   Phase 1: Each core computes elementwise loss + local ReduceSum -> partialSum
//            Writes partialSum to workspace[coreIdx * 8] (32-byte aligned)
//   Phase 2: After SyncAll, core 0 reads all partial sums, aggregates,
//            applies mean division if needed, writes scalar output
// ============================================================================
class SoftMarginLossReduce {
public:
    __aicore__ inline SoftMarginLossReduce() {}

    __aicore__ inline void Init(GM_ADDR selfGm, GM_ADDR targetGm, GM_ADDR outputGm,
                                 GM_ADDR workspaceGm, const SoftMarginLossTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void ComputeAndReduce(int64_t currentNum, float& localSum);
    __aicore__ inline void WritePartialSum(float localSum);
    __aicore__ inline void CrossCoreReduce();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> selfQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> targetQueue;
    TBuf<QuePosition::VECCALC> tmpBuf1;       // tx, abs_tx, exp, log
    TBuf<QuePosition::VECCALC> tmpBuf2;       // neg_tx, max_val
    TBuf<QuePosition::VECCALC> tmpBuf3;       // loss result (for ReduceSum input)
    TBuf<QuePosition::VECCALC> reduceTmpBuf;  // ReduceSum temporary buffer
    TBuf<QuePosition::VECCALC> resultBuf;     // small buffer for partial sum / final result

    GlobalTensor<float> selfGM;
    GlobalTensor<float> targetGM;
    GlobalTensor<float> outputGM;
    GlobalTensor<float> workspaceGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int32_t reductionMode_ = 0;
    float invNumel_ = 0.0f;
    int64_t usedCoreNum_ = 0;
};

// ============================================================================
// Init - Initialize GM pointers and allocate UB buffers for reduce path
// ============================================================================
__aicore__ inline void SoftMarginLossReduce::Init(GM_ADDR selfGm, GM_ADDR targetGm, GM_ADDR outputGm,
                                                    GM_ADDR workspaceGm,
                                                    const SoftMarginLossTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;
    reductionMode_ = tilingData->reductionMode;
    invNumel_ = tilingData->invNumel;
    usedCoreNum_ = tilingData->usedCoreNum;

    int64_t coreOffset = tilingData->blockFactor * AscendC::GetBlockIdx();
    selfGM.SetGlobalBuffer((__gm__ float*)selfGm + coreOffset, (blockLength_ > 0) ? blockLength_ : 1);
    targetGM.SetGlobalBuffer((__gm__ float*)targetGm + coreOffset, (blockLength_ > 0) ? blockLength_ : 1);
    outputGM.SetGlobalBuffer((__gm__ float*)outputGm, 1);
    // Workspace layout: each core gets 32 bytes (8 floats), only index 0 is used for the partial sum
    workspaceGM.SetGlobalBuffer((__gm__ float*)workspaceGm, usedCoreNum_ * 8);

    if (ubLength_ > 0) {
        pipe.InitBuffer(selfQueue, BUFFER_NUM, ubLength_ * sizeof(float));
        pipe.InitBuffer(targetQueue, BUFFER_NUM, ubLength_ * sizeof(float));
        pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(float));
        pipe.InitBuffer(tmpBuf2, ubLength_ * sizeof(float));
        pipe.InitBuffer(tmpBuf3, ubLength_ * sizeof(float));
        pipe.InitBuffer(reduceTmpBuf, ubLength_ * sizeof(float));
    }
    // resultBuf: 32 bytes minimum for storing partial sum scalar and cross-core aggregation
    // For cross-core reduce on core 0, we need usedCoreNum_ floats aligned to 32 bytes
    int64_t resultBufSize = (usedCoreNum_ * sizeof(float) + 31) & ~31;
    if (resultBufSize < 32) {
        resultBufSize = 32;
    }
    pipe.InitBuffer(resultBuf, resultBufSize);
}

// ============================================================================
// CopyIn - Transfer self and target data from GM to UB
// ============================================================================
__aicore__ inline void SoftMarginLossReduce::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<float> selfLocal = selfQueue.AllocTensor<float>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(float);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(selfLocal, selfGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    selfQueue.EnQue(selfLocal);

    AscendC::LocalTensor<float> targetLocal = targetQueue.AllocTensor<float>();
    AscendC::DataCopyPad(targetLocal, targetGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    targetQueue.EnQue(targetLocal);
}

// ============================================================================
// ComputeAndReduce - Compute elementwise loss, then ReduceSum for this tile
// Accumulates into localSum (scalar, passed by reference)
// ============================================================================
__aicore__ inline void SoftMarginLossReduce::ComputeAndReduce(int64_t currentNum, float& localSum)
{
    AscendC::LocalTensor<float> selfLocal = selfQueue.DeQue<float>();
    AscendC::LocalTensor<float> targetLocal = targetQueue.DeQue<float>();
    AscendC::LocalTensor<float> txLocal = tmpBuf1.Get<float>();
    AscendC::LocalTensor<float> negTxLocal = tmpBuf2.Get<float>();
    AscendC::LocalTensor<float> lossLocal = tmpBuf3.Get<float>();
    AscendC::LocalTensor<float> reduceTmp = reduceTmpBuf.Get<float>();

    // Step 1: tx = target * self
    AscendC::Mul(txLocal, targetLocal, selfLocal, currentNum);

    // Step 2: neg_tx = -tx
    AscendC::Muls(negTxLocal, txLocal, static_cast<float>(-1.0f), currentNum);

    // Step 3: abs_tx = |tx| (reuse txLocal)
    AscendC::Abs(txLocal, txLocal, currentNum);

    // Step 4: -|tx| (reuse txLocal)
    AscendC::Muls(txLocal, txLocal, static_cast<float>(-1.0f), currentNum);

    // Step 5: exp(-|tx|) (reuse txLocal)
    AscendC::Exp(txLocal, txLocal, currentNum);

    // Step 6: 1 + exp(-|tx|) (reuse txLocal)
    AscendC::Adds(txLocal, txLocal, static_cast<float>(1.0f), currentNum);

    // Step 7: log(1 + exp(-|tx|)) (reuse txLocal)
    AscendC::Log(txLocal, txLocal, currentNum);

    // Step 8: max(0, neg_tx) (reuse negTxLocal)
    AscendC::Maxs(negTxLocal, negTxLocal, static_cast<float>(0.0f), currentNum);

    // Step 9: L = max(0, -tx) + log(1 + exp(-|tx|))
    AscendC::Add(lossLocal, negTxLocal, txLocal, currentNum);

    // Step 10: ReduceSum over this tile's loss values
    // ReduceSum<float>(dst, src, tmp, count) -- simplified form, last-dim reduce
    AscendC::ReduceSum<float>(lossLocal, lossLocal, reduceTmp, currentNum);

    // Step 11: Accumulate tile sum into localSum (scalar)
    // lossLocal[0] now contains the tile sum
    localSum += lossLocal.GetValue(0);

    selfQueue.FreeTensor(selfLocal);
    targetQueue.FreeTensor(targetLocal);
}

// ============================================================================
// WritePartialSum - Write this core's local sum to workspace
// Each core writes to workspace[coreIdx * 8] (32-byte aligned stride)
// Note: DataCopyPad requires blockLen >= 32 bytes (one block) for GM transfers
// ============================================================================
__aicore__ inline void SoftMarginLossReduce::WritePartialSum(float localSum)
{
    AscendC::LocalTensor<float> resultLocal = resultBuf.Get<float>();
    resultLocal.SetValue(0, localSum);

    // Write 32 bytes (one block) to workspace at 32-byte aligned offset
    // coreIdx * 8 floats = coreIdx * 32 bytes
    // Only index 0 contains the partial sum; indices 1-7 are padding
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = 32;  // minimum 32 bytes (one block) for GM DMA
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(workspaceGM[AscendC::GetBlockIdx() * 8], resultLocal, copyParams);
}

// ============================================================================
// CrossCoreReduce - Core 0 reads all partial sums, aggregates, writes output
// Called after SyncAll ensures all cores have written their partial sums
// Note: DataCopyPad requires blockLen >= 32 bytes (one block) for GM transfers
// ============================================================================
__aicore__ inline void SoftMarginLossReduce::CrossCoreReduce()
{
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }

    AscendC::LocalTensor<float> resultLocal = resultBuf.Get<float>();

    // Read all partial sums from workspace into UB
    // Each core's partial sum is at workspace[i * 8], stride = 8 floats = 32 bytes
    // We read them one by one and accumulate
    float globalSum = 0.0f;
    for (int64_t i = 0; i < usedCoreNum_; i++) {
        // Read 32 bytes (one block) from workspace[i * 8]
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = 32;  // minimum 32 bytes (one block) for GM DMA
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        AscendC::DataCopyPad(resultLocal, workspaceGM[i * 8], copyParams, {false, 0, 0, 0});
        // Need to sync the DMA before reading
        AscendC::PipeBarrier<PIPE_ALL>();
        globalSum += resultLocal.GetValue(0);
    }

    // Apply mean if needed: globalSum *= invNumel (= 1.0 / totalNum)
    if (reductionMode_ == 1) {
        globalSum *= invNumel_;
    }

    // Write scalar result to output GM
    resultLocal.SetValue(0, globalSum);
    AscendC::DataCopyParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen = 32;  // minimum 32 bytes (one block) for GM DMA
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    AscendC::DataCopyPad(outputGM[0], resultLocal, outParams);
}

// ============================================================================
// Process - Main entry: Phase 1 (local compute+reduce) -> Phase 2 (cross-core)
// ============================================================================
__aicore__ inline void SoftMarginLossReduce::Process()
{
    // Phase 1: Each core computes elementwise loss and accumulates local sum
    float localSum = 0.0f;

    if (blockLength_ > 0 && ubLength_ > 0) {
        int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
        for (int64_t i = 0; i < loopCount; i++) {
            int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
            CopyIn(i, currentNum);
            ComputeAndReduce(currentNum, localSum);
        }
    }

    if (usedCoreNum_ == 1) {
        // Single core: skip workspace and SyncAll, write directly to output
        if (reductionMode_ == 1) {
            localSum *= invNumel_;
        }
        AscendC::LocalTensor<float> resultLocal = resultBuf.Get<float>();
        resultLocal.SetValue(0, localSum);
        AscendC::DataCopyParams outParams;
        outParams.blockCount = 1;
        outParams.blockLen = 32;
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        AscendC::DataCopyPad(outputGM[0], resultLocal, outParams);
    } else {
        // Multi-core: use workspace cross-core reduction
        // Write local partial sum to workspace
        WritePartialSum(localSum);

        // Synchronize all cores - wait for all partial sums to be written
        AscendC::SyncAll();

        // Phase 2: Core 0 aggregates all partial sums and writes final scalar output
        CrossCoreReduce();
    }
}

// ============================================================================
// SoftMarginLossNoneFp16 - Elementwise path (reduction='none')
// Float16 implementation for Iteration 3
//
// half input -> Cast to float -> softplus compute -> Cast back to half -> output
// Buffer layout (per ubFactor elements in float32 units):
//   selfQueue(x2, half)   = 2 * ubFactor * sizeof(half) = 2 * ubFactor * 2
//   targetQueue(x2, half) = 2 * ubFactor * sizeof(half) = 2 * ubFactor * 2
//   outputQueue(x2, half) = 2 * ubFactor * sizeof(half) = 2 * ubFactor * 2
//   tmpBuf1(float)        = ubFactor * sizeof(float)     = ubFactor * 4
//   tmpBuf2(float)        = ubFactor * sizeof(float)     = ubFactor * 4
//   castBuf(float)        = ubFactor * sizeof(float)     = ubFactor * 4
// Total = 6 * ubFactor * 2 + 3 * ubFactor * 4 = 24 * ubFactor
// In float-equiv buffers: 3 half-queues(x2) count as 3 float-equiv + 3 float = 6 float-equiv
// ============================================================================
class SoftMarginLossNoneFp16 {
public:
    __aicore__ inline SoftMarginLossNoneFp16() {}

    __aicore__ inline void Init(GM_ADDR selfGm, GM_ADDR targetGm, GM_ADDR outputGm,
                                 const SoftMarginLossTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> selfQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> targetQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueue;
    TBuf<QuePosition::VECCALC> tmpBuf1;   // float: tx, abs_tx, exp, log
    TBuf<QuePosition::VECCALC> tmpBuf2;   // float: neg_tx, max_val
    TBuf<QuePosition::VECCALC> castBuf;   // float: Cast workspace

    GlobalTensor<half> selfGM;
    GlobalTensor<half> targetGM;
    GlobalTensor<half> outputGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// ============================================================================
// SoftMarginLossNoneFp16::Init
// ============================================================================
__aicore__ inline void SoftMarginLossNoneFp16::Init(GM_ADDR selfGm, GM_ADDR targetGm, GM_ADDR outputGm,
                                                      const SoftMarginLossTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;

    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    int64_t coreOffset = tilingData->blockFactor * AscendC::GetBlockIdx();
    selfGM.SetGlobalBuffer((__gm__ half*)selfGm + coreOffset, blockLength_);
    targetGM.SetGlobalBuffer((__gm__ half*)targetGm + coreOffset, blockLength_);
    outputGM.SetGlobalBuffer((__gm__ half*)outputGm + coreOffset, blockLength_);

    // half queues sized in half; float compute buffers sized in float
    pipe.InitBuffer(selfQueue, BUFFER_NUM, ubLength_ * sizeof(half));
    pipe.InitBuffer(targetQueue, BUFFER_NUM, ubLength_ * sizeof(half));
    pipe.InitBuffer(outputQueue, BUFFER_NUM, ubLength_ * sizeof(half));
    pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(float));
    pipe.InitBuffer(tmpBuf2, ubLength_ * sizeof(float));
    pipe.InitBuffer(castBuf, ubLength_ * sizeof(float));
}

// ============================================================================
// SoftMarginLossNoneFp16::CopyIn
// ============================================================================
__aicore__ inline void SoftMarginLossNoneFp16::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<half> selfLocal = selfQueue.AllocTensor<half>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(half);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(selfLocal, selfGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    selfQueue.EnQue(selfLocal);

    AscendC::LocalTensor<half> targetLocal = targetQueue.AllocTensor<half>();
    AscendC::DataCopyPad(targetLocal, targetGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    targetQueue.EnQue(targetLocal);
}

// ============================================================================
// SoftMarginLossNoneFp16::Compute
// half input -> Cast to float -> softplus -> Cast back to half -> output
// ============================================================================
__aicore__ inline void SoftMarginLossNoneFp16::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<half> selfLocal = selfQueue.DeQue<half>();
    AscendC::LocalTensor<half> targetLocal = targetQueue.DeQue<half>();
    AscendC::LocalTensor<half> outputLocal = outputQueue.AllocTensor<half>();
    AscendC::LocalTensor<float> txLocal = tmpBuf1.Get<float>();
    AscendC::LocalTensor<float> negTxLocal = tmpBuf2.Get<float>();
    AscendC::LocalTensor<float> castLocal = castBuf.Get<float>();

    // Cast self (half -> float) into castLocal
    AscendC::Cast(castLocal, selfLocal, AscendC::RoundMode::CAST_NONE, currentNum);

    // Cast target (half -> float) into txLocal (temporary reuse)
    AscendC::Cast(txLocal, targetLocal, AscendC::RoundMode::CAST_NONE, currentNum);

    // Step 1: tx = target_f32 * self_f32  (txLocal = txLocal * castLocal)
    AscendC::Mul(txLocal, txLocal, castLocal, currentNum);

    // Step 2: neg_tx = -tx
    AscendC::Muls(negTxLocal, txLocal, static_cast<float>(-1.0f), currentNum);

    // Step 3: abs_tx = |tx| (reuse txLocal)
    AscendC::Abs(txLocal, txLocal, currentNum);

    // Step 4: -|tx| (reuse txLocal)
    AscendC::Muls(txLocal, txLocal, static_cast<float>(-1.0f), currentNum);

    // Step 5: exp(-|tx|) (reuse txLocal)
    AscendC::Exp(txLocal, txLocal, currentNum);

    // Step 6: 1 + exp(-|tx|) (reuse txLocal)
    AscendC::Adds(txLocal, txLocal, static_cast<float>(1.0f), currentNum);

    // Step 7: log(1 + exp(-|tx|)) (reuse txLocal)
    AscendC::Log(txLocal, txLocal, currentNum);

    // Step 8: max(0, neg_tx) (reuse negTxLocal)
    AscendC::Maxs(negTxLocal, negTxLocal, static_cast<float>(0.0f), currentNum);

    // Step 9: L = max(0, -tx) + log(1 + exp(-|tx|))  (float result in negTxLocal)
    AscendC::Add(negTxLocal, negTxLocal, txLocal, currentNum);

    // Step 10: Cast result back to half (float -> half, CAST_ROUND)
    AscendC::Cast(outputLocal, negTxLocal, AscendC::RoundMode::CAST_ROUND, currentNum);

    outputQueue.EnQue<half>(outputLocal);
    selfQueue.FreeTensor(selfLocal);
    targetQueue.FreeTensor(targetLocal);
}

// ============================================================================
// SoftMarginLossNoneFp16::CopyOut
// ============================================================================
__aicore__ inline void SoftMarginLossNoneFp16::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<half> outputLocal = outputQueue.DeQue<half>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(half);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(outputGM[progress * ubLength_], outputLocal, copyParams);
    outputQueue.FreeTensor(outputLocal);
}

// ============================================================================
// SoftMarginLossNoneFp16::Process
// ============================================================================
__aicore__ inline void SoftMarginLossNoneFp16::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

// ============================================================================
// SoftMarginLossReduceFp16 - Reduction path (reduction='mean'/'sum')
// Float16 implementation for Iteration 3
//
// half input -> Cast to float -> softplus + ReduceSum -> Cast back to half -> scalar output
// Buffer layout (per ubFactor in float32 units):
//   selfQueue(x2, half)      = 2 * ubFactor * 2
//   targetQueue(x2, half)    = 2 * ubFactor * 2
//   tmpBuf1(float)           = ubFactor * 4
//   tmpBuf2(float)           = ubFactor * 4
//   tmpBuf3(float, loss)     = ubFactor * 4
//   castBuf(float)           = ubFactor * 4
//   reduceTmpBuf(float)      = ubFactor * 4
//   resultBuf(float)         = small (32+ bytes)
// In float-equiv: 2 half-queues(x2) = 2 float-equiv + 5 float = 7 float-equiv
// ============================================================================
class SoftMarginLossReduceFp16 {
public:
    __aicore__ inline SoftMarginLossReduceFp16() {}

    __aicore__ inline void Init(GM_ADDR selfGm, GM_ADDR targetGm, GM_ADDR outputGm,
                                 GM_ADDR workspaceGm, const SoftMarginLossTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void ComputeAndReduce(int64_t currentNum, float& localSum);
    __aicore__ inline void WritePartialSum(float localSum);
    __aicore__ inline void CrossCoreReduce();

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> selfQueue;
    TQue<QuePosition::VECIN, BUFFER_NUM> targetQueue;
    TBuf<QuePosition::VECCALC> tmpBuf1;       // float: tx, abs_tx, exp, log
    TBuf<QuePosition::VECCALC> tmpBuf2;       // float: neg_tx, max_val
    TBuf<QuePosition::VECCALC> tmpBuf3;       // float: loss result (ReduceSum input)
    TBuf<QuePosition::VECCALC> castBuf;       // float: Cast workspace for half->float
    TBuf<QuePosition::VECCALC> reduceTmpBuf;  // float: ReduceSum temporary buffer
    TBuf<QuePosition::VECCALC> resultBuf;     // small buffer for partial sum / final result

    GlobalTensor<half> selfGM;
    GlobalTensor<half> targetGM;
    GlobalTensor<half> outputGM;      // output is half scalar
    GlobalTensor<float> workspaceGM;  // workspace is float (internal accumulation)

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
    int32_t reductionMode_ = 0;
    float invNumel_ = 0.0f;
    int64_t usedCoreNum_ = 0;
};

// ============================================================================
// SoftMarginLossReduceFp16::Init
// ============================================================================
__aicore__ inline void SoftMarginLossReduceFp16::Init(GM_ADDR selfGm, GM_ADDR targetGm, GM_ADDR outputGm,
                                                        GM_ADDR workspaceGm,
                                                        const SoftMarginLossTilingData* tilingData)
{
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    if (blockLength_ < 0) {
        blockLength_ = 0;
    }
    ubLength_ = tilingData->ubFactor;
    reductionMode_ = tilingData->reductionMode;
    invNumel_ = tilingData->invNumel;
    usedCoreNum_ = tilingData->usedCoreNum;

    int64_t coreOffset = tilingData->blockFactor * AscendC::GetBlockIdx();
    selfGM.SetGlobalBuffer((__gm__ half*)selfGm + coreOffset, (blockLength_ > 0) ? blockLength_ : 1);
    targetGM.SetGlobalBuffer((__gm__ half*)targetGm + coreOffset, (blockLength_ > 0) ? blockLength_ : 1);
    outputGM.SetGlobalBuffer((__gm__ half*)outputGm, 1);
    workspaceGM.SetGlobalBuffer((__gm__ float*)workspaceGm, usedCoreNum_ * 8);

    if (ubLength_ > 0) {
        pipe.InitBuffer(selfQueue, BUFFER_NUM, ubLength_ * sizeof(half));
        pipe.InitBuffer(targetQueue, BUFFER_NUM, ubLength_ * sizeof(half));
        pipe.InitBuffer(tmpBuf1, ubLength_ * sizeof(float));
        pipe.InitBuffer(tmpBuf2, ubLength_ * sizeof(float));
        pipe.InitBuffer(tmpBuf3, ubLength_ * sizeof(float));
        pipe.InitBuffer(castBuf, ubLength_ * sizeof(float));
        pipe.InitBuffer(reduceTmpBuf, ubLength_ * sizeof(float));
    }
    int64_t resultBufSize = (usedCoreNum_ * sizeof(float) + 31) & ~31;
    if (resultBufSize < 32) {
        resultBufSize = 32;
    }
    pipe.InitBuffer(resultBuf, resultBufSize);
}

// ============================================================================
// SoftMarginLossReduceFp16::CopyIn
// ============================================================================
__aicore__ inline void SoftMarginLossReduceFp16::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<half> selfLocal = selfQueue.AllocTensor<half>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(half);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(selfLocal, selfGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    selfQueue.EnQue(selfLocal);

    AscendC::LocalTensor<half> targetLocal = targetQueue.AllocTensor<half>();
    AscendC::DataCopyPad(targetLocal, targetGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    targetQueue.EnQue(targetLocal);
}

// ============================================================================
// SoftMarginLossReduceFp16::ComputeAndReduce
// half input -> Cast to float -> softplus -> ReduceSum -> accumulate
// ============================================================================
__aicore__ inline void SoftMarginLossReduceFp16::ComputeAndReduce(int64_t currentNum, float& localSum)
{
    AscendC::LocalTensor<half> selfLocal = selfQueue.DeQue<half>();
    AscendC::LocalTensor<half> targetLocal = targetQueue.DeQue<half>();
    AscendC::LocalTensor<float> txLocal = tmpBuf1.Get<float>();
    AscendC::LocalTensor<float> negTxLocal = tmpBuf2.Get<float>();
    AscendC::LocalTensor<float> lossLocal = tmpBuf3.Get<float>();
    AscendC::LocalTensor<float> castLocal = castBuf.Get<float>();
    AscendC::LocalTensor<float> reduceTmp = reduceTmpBuf.Get<float>();

    // Cast self (half -> float) into castLocal
    AscendC::Cast(castLocal, selfLocal, AscendC::RoundMode::CAST_NONE, currentNum);

    // Cast target (half -> float) into txLocal (temporary reuse)
    AscendC::Cast(txLocal, targetLocal, AscendC::RoundMode::CAST_NONE, currentNum);

    // Step 1: tx = target_f32 * self_f32
    AscendC::Mul(txLocal, txLocal, castLocal, currentNum);

    // Step 2: neg_tx = -tx
    AscendC::Muls(negTxLocal, txLocal, static_cast<float>(-1.0f), currentNum);

    // Step 3: abs_tx = |tx| (reuse txLocal)
    AscendC::Abs(txLocal, txLocal, currentNum);

    // Step 4: -|tx| (reuse txLocal)
    AscendC::Muls(txLocal, txLocal, static_cast<float>(-1.0f), currentNum);

    // Step 5: exp(-|tx|) (reuse txLocal)
    AscendC::Exp(txLocal, txLocal, currentNum);

    // Step 6: 1 + exp(-|tx|) (reuse txLocal)
    AscendC::Adds(txLocal, txLocal, static_cast<float>(1.0f), currentNum);

    // Step 7: log(1 + exp(-|tx|)) (reuse txLocal)
    AscendC::Log(txLocal, txLocal, currentNum);

    // Step 8: max(0, neg_tx) (reuse negTxLocal)
    AscendC::Maxs(negTxLocal, negTxLocal, static_cast<float>(0.0f), currentNum);

    // Step 9: L = max(0, -tx) + log(1 + exp(-|tx|))
    AscendC::Add(lossLocal, negTxLocal, txLocal, currentNum);

    // Step 10: ReduceSum over this tile
    AscendC::ReduceSum<float>(lossLocal, lossLocal, reduceTmp, currentNum);

    // Step 11: Accumulate tile sum into localSum
    localSum += lossLocal.GetValue(0);

    selfQueue.FreeTensor(selfLocal);
    targetQueue.FreeTensor(targetLocal);
}

// ============================================================================
// SoftMarginLossReduceFp16::WritePartialSum
// ============================================================================
__aicore__ inline void SoftMarginLossReduceFp16::WritePartialSum(float localSum)
{
    AscendC::LocalTensor<float> resultLocal = resultBuf.Get<float>();
    resultLocal.SetValue(0, localSum);

    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = 32;
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(workspaceGM[AscendC::GetBlockIdx() * 8], resultLocal, copyParams);
}

// ============================================================================
// SoftMarginLossReduceFp16::CrossCoreReduce
// Core 0 aggregates partial sums, applies mean if needed, casts to half, writes output
// ============================================================================
__aicore__ inline void SoftMarginLossReduceFp16::CrossCoreReduce()
{
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }

    AscendC::LocalTensor<float> resultLocal = resultBuf.Get<float>();

    float globalSum = 0.0f;
    for (int64_t i = 0; i < usedCoreNum_; i++) {
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = 32;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        AscendC::DataCopyPad(resultLocal, workspaceGM[i * 8], copyParams, {false, 0, 0, 0});
        AscendC::PipeBarrier<PIPE_ALL>();
        globalSum += resultLocal.GetValue(0);
    }

    if (reductionMode_ == 1) {
        globalSum *= invNumel_;
    }

    // Cast float scalar to half and write to output
    // Use resultLocal[0] as float, then cast the whole buffer segment to half
    resultLocal.SetValue(0, globalSum);
    // Cast float -> half in-place using castBuf if available, but castBuf may not be initialized
    // for the single-element case. We use a simpler approach: SetValue on half output GM
    // via a small local half buffer reinterpreted from resultBuf.
    // Since resultBuf is at least 32 bytes, we can use the second half of it for the half value.
    // Actually, we need to do a proper Cast. Use tmpBuf1 which is only allocated if ubLength_>0.
    // For simplicity, write float to GM workspace[0], then... No, let's just cast directly.
    // resultLocal has float at index 0. We need half at index 0 of a half tensor.
    // We can reinterpret the buffer: resultLocal is float buffer; we can get a half view.
    AscendC::LocalTensor<half> halfResult = resultLocal.ReinterpretCast<half>();
    half halfVal = static_cast<half>(globalSum);
    halfResult.SetValue(0, halfVal);

    AscendC::DataCopyParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen = 32;
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    AscendC::DataCopyPad(outputGM[0], halfResult, outParams);
}

// ============================================================================
// SoftMarginLossReduceFp16::Process
// ============================================================================
__aicore__ inline void SoftMarginLossReduceFp16::Process()
{
    float localSum = 0.0f;

    if (blockLength_ > 0 && ubLength_ > 0) {
        int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
        for (int64_t i = 0; i < loopCount; i++) {
            int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
            CopyIn(i, currentNum);
            ComputeAndReduce(currentNum, localSum);
        }
    }

    if (usedCoreNum_ == 1) {
        if (reductionMode_ == 1) {
            localSum *= invNumel_;
        }
        AscendC::LocalTensor<float> resultLocal = resultBuf.Get<float>();
        AscendC::LocalTensor<half> halfResult = resultLocal.ReinterpretCast<half>();
        half halfVal = static_cast<half>(localSum);
        halfResult.SetValue(0, halfVal);
        AscendC::DataCopyParams outParams;
        outParams.blockCount = 1;
        outParams.blockLen = 32;
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        AscendC::DataCopyPad(outputGM[0], halfResult, outParams);
    } else {
        WritePartialSum(localSum);
        AscendC::SyncAll();
        CrossCoreReduce();
    }
}

} // namespace NsSoftMarginLoss
#endif // SOFT_MARGIN_LOSS_H
