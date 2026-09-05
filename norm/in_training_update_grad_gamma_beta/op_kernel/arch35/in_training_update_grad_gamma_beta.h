/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file in_training_update_grad_gamma_beta.h
 * \brief Ascend950 (arch35) RegBase kernel for the two axis-0 reductions.
 *
 * Problem shape after ND flattening: (N, M) with N = reduceCount, M = outputElements.
 * Multi-core split is along the kept axis (M-split): each core owns a contiguous column range
 * [coreOffset, coreOffset + coreElements) and scans the full N serially, so no cross-core
 * partial-sum merge (and no SyncAll / atomic accumulation) is needed - the reduction order is
 * uniquely determined by the tiling (bitwise reproducible).
 *
 * In-core loop structure per channel (gamma first, then beta; the two outputs are independent):
 *   for each column tile of width T' (<= tileElements):
 *     zero acc/comp
 *     for each row batch of r' rows (<= rowsPerBatch):
 *       DataCopyPad row-batch gather  (blockCount = r', blockLen = T'*4B, srcStride = (M-T')*4B)
 *       per-row Kahan vertical accumulation (AccumulateFloatBuffer)
 *     V->MTE3 sync, one DataCopyPad writeback of acc, MTE3->V sync
 *
 * The input queue is double buffered and driven as a software pipeline: the first two row-batch
 * copies are issued back to back, then the loop computes batch i while the copy of batch i+2 is
 * only issued after batch i is freed (TQue buffer events order the V->MTE2 buffer reuse).
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_H_
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_H_

#include "kernel_operator.h"
#include "in_training_update_grad_gamma_beta_common.h"
#include "in_training_update_grad_gamma_beta_tiling_data.h"
// The TPL dispatch declaration must be visible to the kernel translation unit: the build tool
// pre-processes this file with -DASCENDC_TPL_PRE to collect the @@ASCENDC_TPL_*@@ selector lists
// and instantiates the templated entry via TypeFromId<...> (bnll / celu arch35 precedent).
#include "in_training_update_grad_gamma_beta_tiling_key.h"

namespace INTrainingUpdateGradGammaBeta {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2U;

__aicore__ inline uint64_t CeilDivU64(uint64_t a, uint64_t b) { return (b == 0ULL) ? 0ULL : (a + b - 1ULL) / b; }

template <typename D_T>
class KernelINTrainingUpdateGradGammaBeta {
public:
    __aicore__ inline KernelINTrainingUpdateGradGammaBeta() = default;

    __aicore__ inline void Init(GM_ADDR resGamma, GM_ADDR resBeta, GM_ADDR pdGamma, GM_ADDR pdBeta,
                                const INTrainingUpdateGradGammaBetaTilingData* tilingData, TPipe* pipe)
    {
        pipe_ = pipe;
        reduceCount_ = tilingData->reduceCount;       // N
        outputElements_ = tilingData->outputElements; // M
        blockFactor_ = tilingData->blockFactor;
        tileElements_ = tilingData->tileElements;
        rowsPerBatch_ = tilingData->rowsPerBatch;
        usedCoreNum_ = tilingData->usedCoreNum;

        // Core id / count are queried dynamically (no hardcoded core count); usedCoreNum_ from the
        // tiling equals the launch blockDim (SetBlockDim) and defines the M-split.
        blockIndex_ = static_cast<uint32_t>(GetBlockIdx());
        coreOffset_ = static_cast<uint64_t>(blockIndex_) * blockFactor_;
        coreElements_ = 0;
        if (blockIndex_ < usedCoreNum_ && coreOffset_ < outputElements_) {
            const uint64_t remaining = outputElements_ - coreOffset_;
            coreElements_ = (remaining < blockFactor_) ? remaining : blockFactor_;
        }

        const uint64_t inputElements = reduceCount_ * outputElements_;
        resGammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(resGamma), inputElements);
        resBetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(resBeta), inputElements);
        pdGammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(pdGamma), outputElements_);
        pdBetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ D_T*>(pdBeta), outputElements_);

        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        if (coreElements_ == 0) {
            return; // M == 0 (empty output passthrough) or idle tail core
        }
        // Two independent channels, processed serially and sharing the single input queue.
        ProcessChannel(resGammaGm_, pdGammaGm_, gammaAccBuffer_, gammaCompBuffer_);
        ProcessChannel(resBetaGm_, pdBetaGm_, betaAccBuffer_, betaCompBuffer_);
    }

private:
    __aicore__ inline void InitBuffers()
    {
        // In-UB row stride (fp32 elements) of the widest row-batch tile: DataCopyPad (Normal)
        // right-pads each block to the 32B boundary, so consecutive rows are CeilDiv(T, 8) * 8
        // elements apart (no padding when tileElements is a multiple of 8).
        rowStrideElements_ = CeilDivU32(tileElements_, FP32_PER_UB_BLOCK) * FP32_PER_UB_BLOCK;
        // 6-buffer model: double-buffered VECIN queue for the row-batch tiles plus four VECCALC
        // TBufs (gamma/beta acc + comp). Every buffer is read through full 256B register loads,
        // so each carries +VECTOR_REG_WIDTH slack (sibling full_load.h precedent). Total UB usage:
        // 2 * (rowsPerBatch * rowStride * 4B + 256) + 4 * (tileElements * 4B + 256) <= 6 * tileCapacity * 4B <= UB.
        const uint32_t rowBatchBytes = rowsPerBatch_ * rowStrideElements_ * static_cast<uint32_t>(sizeof(D_T)) +
                                       VECTOR_REG_WIDTH;
        const uint32_t accBytes = tileElements_ * static_cast<uint32_t>(sizeof(D_T)) + VECTOR_REG_WIDTH;
        pipe_->InitBuffer(inputQueue_, BUFFER_NUM, rowBatchBytes);
        pipe_->InitBuffer(gammaAccBuffer_, accBytes);
        pipe_->InitBuffer(gammaCompBuffer_, accBytes);
        pipe_->InitBuffer(betaAccBuffer_, accBytes);
        pipe_->InitBuffer(betaCompBuffer_, accBytes);
    }

    // Issue one row-batch gather (r' rows x tileLen columns) from GM into a fresh queue buffer.
    // blockCount = r' (<= rowsPerBatch <= 32, within the DataCopyPad limits incl. the DAV_3510
    // strided hardware cap), blockLen = tileLen * sizeof(float) (any multiple of sizeof(float)),
    // srcStride = (M - tileLen) * 4B (GM-side gap between consecutive rows, int64 on arch35),
    // dstStride = 0 (rows land back to back, each right-padded to 32B in UB).
    __aicore__ inline void IssueRowBatch(const GlobalTensor<D_T>& inputGm, uint64_t gmBase, uint32_t rows,
                                         uint32_t tileLen)
    {
        LocalTensor<D_T> tile = inputQueue_.AllocTensor<D_T>();
        DataCopyExtParams copyParams;
        copyParams.blockCount = static_cast<uint16_t>(rows);
        copyParams.blockLen = tileLen * static_cast<uint32_t>(sizeof(D_T));
        copyParams.srcStride = static_cast<int64_t>(outputElements_ - tileLen) * static_cast<int64_t>(sizeof(D_T));
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        DataCopyPadExtParams<D_T> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;
        padParams.paddingValue = 0;
        DataCopyPad<D_T, PaddingMode::Normal>(tile, inputGm[gmBase], copyParams, padParams);
        inputQueue_.EnQue(tile);
    }

    __aicore__ inline void ProcessChannel(const GlobalTensor<D_T>& inputGm, GlobalTensor<D_T>& outputGm,
                                          TBuf<TPosition::VECCALC>& accBuffer, TBuf<TPosition::VECCALC>& compBuffer)
    {
        LocalTensor<D_T> acc = accBuffer.Get<D_T>();
        LocalTensor<D_T> comp = compBuffer.Get<D_T>();
        __local_mem__ float* accAddr = reinterpret_cast<__local_mem__ float*>(acc.GetPhyAddr());
        __local_mem__ float* compAddr = reinterpret_cast<__local_mem__ float*>(comp.GetPhyAddr());

        for (uint64_t colTile = 0; colTile < coreElements_; colTile += tileElements_) {
            const uint64_t remaining = coreElements_ - colTile;
            const uint32_t tileLen = static_cast<uint32_t>((remaining < tileElements_) ? remaining : tileElements_);
            const uint64_t outOffset = coreOffset_ + colTile;
            // Row stride of THIS tile (tail tiles are narrower than tileElements).
            const uint32_t rowStride = CeilDivU32(tileLen, FP32_PER_UB_BLOCK) * FP32_PER_UB_BLOCK;

            // Empty-sum baseline: acc/comp restart from 0 for every column tile.
            ZeroFloatBuffer(accAddr, tileLen);
            ZeroFloatBuffer(compAddr, tileLen);

            // Row-batch software pipeline: prime two copies, then compute-free-alloc-copy.
            const uint64_t batchCount = (rowsPerBatch_ == 0U) ? 0ULL : CeilDivU64(reduceCount_, rowsPerBatch_);
            if (batchCount > 0) {
                const uint64_t gmBase0 = 0 * rowsPerBatch_ * outputElements_ + outOffset;
                const uint32_t rows0 = static_cast<uint32_t>((rowsPerBatch_ < reduceCount_) ? rowsPerBatch_ :
                                                                                              reduceCount_);
                IssueRowBatch(inputGm, gmBase0, rows0, tileLen);
            }
            if (batchCount > 1) {
                const uint64_t gmBase1 = 1ULL * rowsPerBatch_ * outputElements_ + outOffset;
                const uint64_t rowsLeft1 = reduceCount_ - rowsPerBatch_;
                const uint32_t rows1 = static_cast<uint32_t>(
                    (static_cast<uint64_t>(rowsPerBatch_) < rowsLeft1) ? rowsPerBatch_ : rowsLeft1);
                IssueRowBatch(inputGm, gmBase1, rows1, tileLen);
            }
            for (uint64_t batch = 0; batch < batchCount; ++batch) {
                LocalTensor<D_T> tile = inputQueue_.template DeQue<D_T>();
                __local_mem__ float* tileAddr = reinterpret_cast<__local_mem__ float*>(tile.GetPhyAddr());
                const uint64_t rowBegin = batch * rowsPerBatch_;
                const uint64_t rowsLeft = reduceCount_ - rowBegin;
                const uint32_t rows = static_cast<uint32_t>(
                    (static_cast<uint64_t>(rowsPerBatch_) < rowsLeft) ? rowsPerBatch_ : rowsLeft);
                for (uint32_t row = 0; row < rows; ++row) {
                    // Only the first tileLen elements of each row are valid; the 32B row padding
                    // produced by DataCopyPad is never read by the accumulation chain.
                    AccumulateFloatBuffer(tileAddr + row * rowStride, accAddr, compAddr, tileLen);
                }
                inputQueue_.FreeTensor(tile);
                if (batch + 2 < batchCount) {
                    const uint64_t gmBase = (batch + 2) * rowsPerBatch_ * outputElements_ + outOffset;
                    const uint64_t rowBeginNext = (batch + 2) * rowsPerBatch_;
                    const uint64_t rowsLeftNext = reduceCount_ - rowBeginNext;
                    const uint32_t rowsNext = static_cast<uint32_t>(
                        (static_cast<uint64_t>(rowsPerBatch_) < rowsLeftNext) ? rowsPerBatch_ : rowsLeftNext);
                    IssueRowBatch(inputGm, gmBase, rowsNext, tileLen);
                }
            }

            // acc TBuf is read by MTE3 directly: order the vector work before the copy-out and
            // protect the accumulator reuse for the next column tile.
            SyncVectorToMte3();
            DataCopyExtParams copyOutParams;
            copyOutParams.blockCount = 1;
            copyOutParams.blockLen = tileLen * static_cast<uint32_t>(sizeof(D_T));
            copyOutParams.srcStride = 0;
            copyOutParams.dstStride = 0;
            copyOutParams.rsv = 0;
            DataCopyPad(outputGm[outOffset], acc, copyOutParams);
            SyncMte3ToVector();
        }
    }

    __aicore__ inline void SyncVectorToMte3()
    {
        const TEventID eventId = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
    }

    __aicore__ inline void SyncMte3ToVector()
    {
        const TEventID eventId = GetTPipePtr()->FetchEventID(HardEvent::MTE3_V);
        SetFlag<HardEvent::MTE3_V>(eventId);
        WaitFlag<HardEvent::MTE3_V>(eventId);
    }

private:
    TPipe* pipe_{nullptr};
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueue_;
    TBuf<TPosition::VECCALC> gammaAccBuffer_;
    TBuf<TPosition::VECCALC> gammaCompBuffer_;
    TBuf<TPosition::VECCALC> betaAccBuffer_;
    TBuf<TPosition::VECCALC> betaCompBuffer_;

    GlobalTensor<D_T> resGammaGm_;
    GlobalTensor<D_T> resBetaGm_;
    GlobalTensor<D_T> pdGammaGm_;
    GlobalTensor<D_T> pdBetaGm_;

    uint64_t reduceCount_{0};
    uint64_t outputElements_{0};
    uint64_t blockFactor_{0};
    uint64_t coreOffset_{0};
    uint64_t coreElements_{0};
    uint32_t tileElements_{0};
    uint32_t rowsPerBatch_{0};
    uint32_t usedCoreNum_{0};
    uint32_t blockIndex_{0};
    uint32_t rowStrideElements_{0};
};
} // namespace INTrainingUpdateGradGammaBeta

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_H_
