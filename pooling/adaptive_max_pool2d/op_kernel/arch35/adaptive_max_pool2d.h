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
 * \file adaptive_max_pool2d.h
 * \brief AdaptiveMaxPool2dBase - parent class (framework: Init/Process/CopyIn/CopyOut)
 *
 * Template parameters:
 *   T_X:   value type (float / half / bfloat16_t)
 *   T_IDX: index type (int32_t / int64_t)
 *
 * Iteration 2 changes:
 *   - Fix 3: FetchEventID(HardEvent::XXX) + SetFlag/WaitFlag (no PipeBarrier<PIPE_ALL>)
 *   - Added SPLIT_W path
 *   - Added tmpValBuf_/tmpIdxBuf_ for VF function scratch space
 *   - fp16 support (half + int16 internal index)
 */
#ifndef ADAPTIVE_MAX_POOL2D_H
#define ADAPTIVE_MAX_POOL2D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_max_pool2d_tiling_data.h"
#include "adaptive_max_pool2d_tiling_key.h"
#include "adaptive_max_pool2d_compute.h"

namespace NsAdaptiveMaxPool2d {

using namespace AscendC;

template <typename T_X, typename T_IDX>
class AdaptiveMaxPool2dBase : public AdaptiveMaxPool2dCompute<T_X, T_IDX> {
public:
    using U = typename ComputeTraits<T_X>::ValueType;
    using UINDEX = typename ComputeTraits<T_X>::IndexType;
    static constexpr uint32_t ALIGN_BYTES_VAL = 32;

    __aicore__ inline AdaptiveMaxPool2dBase() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices,
                                GM_ADDR workspace, const AdaptiveMaxPool2dTilingData* tilingPtr);
    __aicore__ inline void Process();

protected:
    // Window bounds for one output point
    struct WindowBounds {
        uint32_t hStart;
        uint32_t hEnd;
        uint32_t wStart;
        uint32_t wEnd;
    };

    __aicore__ inline void DecodeOutputIdx(uint64_t globalIdx,
                                           uint32_t& nc, uint32_t& oh, uint32_t& ow);
    __aicore__ inline WindowBounds CalcWindowBounds(uint32_t oh, uint32_t ow);
    __aicore__ inline void CopyInWindow(uint32_t nc, uint32_t hStart, uint32_t wStart,
                                        uint32_t curKH, uint32_t curKW,
                                        LocalTensor<T_X>& inputLocal);
    __aicore__ inline void CopyInContiguous(uint32_t nc, uint32_t hStart, uint32_t wStart,
                                            uint32_t count,
                                            LocalTensor<T_X>& inputLocal);
    __aicore__ inline void FlushOutput();

    __aicore__ inline uint32_t AlignUpVal(uint32_t val, uint32_t align) {
        return (val + align - 1) / align * align;
    }

protected:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> inputQue_;

    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_;
    GlobalTensor<T_IDX> idxGm_;

    AdaptiveMaxPool2dTilingData tiling_;

    // Output accumulation buffers (allocated from pipe)
    TBuf<QuePosition::VECCALC> outValTBuf_;
    TBuf<QuePosition::VECCALC> outIdxTBuf_;
    LocalTensor<T_X> outputValBuf_;
    LocalTensor<T_IDX> outputIdxBuf_;

    // Temporary scratch buffers for VF functions (single element result)
    TBuf<QuePosition::VECCALC> tmpValTBuf_;
    TBuf<QuePosition::VECCALC> tmpIdxTBuf_;

    uint32_t outCount_ = 0;       // Current count in output batch
    uint64_t gmOutOffset_ = 0;    // GM write offset for output batch
    uint64_t beginIdx_ = 0;
    uint64_t endIdx_ = 0;
};

// ============================================================================
// Init
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dBase<T_X, T_IDX>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR indices,
    GM_ADDR workspace, const AdaptiveMaxPool2dTilingData* tilingPtr)
{
    tiling_ = *tilingPtr;

    // Compute core-local range
    uint32_t blockIdx = AscendC::GetBlockIdx();
    if (blockIdx < tiling_.blockTail) {
        beginIdx_ = static_cast<uint64_t>(blockIdx) * (tiling_.blockFactor + 1);
        endIdx_ = beginIdx_ + tiling_.blockFactor + 1;
    } else {
        beginIdx_ = static_cast<uint64_t>(blockIdx) * tiling_.blockFactor + tiling_.blockTail;
        endIdx_ = beginIdx_ + tiling_.blockFactor;
    }

    if (endIdx_ > tiling_.totalOutputIdx) {
        endIdx_ = tiling_.totalOutputIdx;
    }

    // Set GM pointers
    uint64_t totalInput = static_cast<uint64_t>(tiling_.ncDim) * tiling_.hInDim * tiling_.wInDim;
    uint64_t totalOutput = endIdx_ - beginIdx_;
    xGm_.SetGlobalBuffer((__gm__ T_X*)x, totalInput);
    yGm_.SetGlobalBuffer((__gm__ T_X*)y + beginIdx_, totalOutput);
    idxGm_.SetGlobalBuffer((__gm__ T_IDX*)indices + beginIdx_, totalOutput);

    // Initialize input queue with double buffer
    pipe_.InitBuffer(inputQue_, 2, tiling_.maxCount * sizeof(T_X));

    // Initialize output accumulation buffers
    uint32_t outValBytes = tiling_.outBatchSize * sizeof(T_X);
    uint32_t outIdxBytes = tiling_.outBatchSize * sizeof(T_IDX);
    pipe_.InitBuffer(outValTBuf_, outValBytes);
    pipe_.InitBuffer(outIdxTBuf_, outIdxBytes);
    outputValBuf_ = outValTBuf_.template Get<T_X>();
    outputIdxBuf_ = outIdxTBuf_.template Get<T_IDX>();

    // Initialize temporary scratch buffers for VF function results (32 bytes each, aligned)
    pipe_.InitBuffer(tmpValTBuf_, ALIGN_BYTES_VAL);
    pipe_.InitBuffer(tmpIdxTBuf_, ALIGN_BYTES_VAL);

    outCount_ = 0;
    gmOutOffset_ = 0;
}

// ============================================================================
// DecodeOutputIdx: globalIdx -> (nc, oh, ow)
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dBase<T_X, T_IDX>::DecodeOutputIdx(
    uint64_t globalIdx, uint32_t& nc, uint32_t& oh, uint32_t& ow)
{
    uint32_t hwOut = tiling_.hOutDim * tiling_.wOutDim;
    nc = static_cast<uint32_t>(globalIdx / hwOut);
    uint32_t rem = static_cast<uint32_t>(globalIdx % hwOut);
    oh = rem / tiling_.wOutDim;
    ow = rem % tiling_.wOutDim;
}

// ============================================================================
// CalcWindowBounds
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline typename AdaptiveMaxPool2dBase<T_X, T_IDX>::WindowBounds
AdaptiveMaxPool2dBase<T_X, T_IDX>::CalcWindowBounds(uint32_t oh, uint32_t ow)
{
    WindowBounds wb;
    wb.hStart = static_cast<uint32_t>((static_cast<uint64_t>(oh) * tiling_.hInDim) / tiling_.hOutDim);
    wb.hEnd = static_cast<uint32_t>(((static_cast<uint64_t>(oh) + 1) * tiling_.hInDim + tiling_.hOutDim - 1) / tiling_.hOutDim);
    wb.wStart = static_cast<uint32_t>((static_cast<uint64_t>(ow) * tiling_.wInDim) / tiling_.wOutDim);
    wb.wEnd = static_cast<uint32_t>(((static_cast<uint64_t>(ow) + 1) * tiling_.wInDim + tiling_.wOutDim - 1) / tiling_.wOutDim);
    return wb;
}

// ============================================================================
// CopyInWindow: NdDma 2D copy for window data (curKH rows x curKW cols)
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dBase<T_X, T_IDX>::CopyInWindow(
    uint32_t nc, uint32_t hStart, uint32_t wStart,
    uint32_t curKH, uint32_t curKW,
    LocalTensor<T_X>& inputLocal)
{
    uint64_t gmOffset = static_cast<uint64_t>(nc) * tiling_.hInDim * tiling_.wInDim
                        + hStart * tiling_.wInDim + wStart;

    NdDmaLoopInfo<2> loopInfo;
    loopInfo.loopSize[0] = curKW;
    loopInfo.loopSrcStride[0] = 1;
    loopInfo.loopDstStride[0] = 1;
    loopInfo.loopSize[1] = curKH;
    loopInfo.loopSrcStride[1] = tiling_.wInDim;
    loopInfo.loopDstStride[1] = curKW;

    NdDmaParams<T_X, 2> params{loopInfo, static_cast<T_X>(0)};
    DataCopy<T_X, 2>(inputLocal, xGm_[gmOffset], params);
}

// ============================================================================
// CopyInContiguous: For SPLIT_W, copy a contiguous segment of W elements
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dBase<T_X, T_IDX>::CopyInContiguous(
    uint32_t nc, uint32_t hStart, uint32_t wStart,
    uint32_t count,
    LocalTensor<T_X>& inputLocal)
{
    uint64_t gmOffset = static_cast<uint64_t>(nc) * tiling_.hInDim * tiling_.wInDim
                        + static_cast<uint64_t>(hStart) * tiling_.wInDim + wStart;

    // For SPLIT_W within a single row, use 1D NdDma
    NdDmaLoopInfo<1> loopInfo;
    loopInfo.loopSize[0] = count;
    loopInfo.loopSrcStride[0] = 1;
    loopInfo.loopDstStride[0] = 1;

    NdDmaParams<T_X, 1> params{loopInfo, static_cast<T_X>(0)};
    DataCopy<T_X, 1>(inputLocal, xGm_[gmOffset], params);
}

// ============================================================================
// FlushOutput: batch copy accumulated results from UB to GM
// Uses FetchEventID for fine-grained synchronization
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dBase<T_X, T_IDX>::FlushOutput()
{
    if (outCount_ == 0) {
        return;
    }

    // Wait for vector computation to finish before MTE3 transfer
    event_t evtV2MTE3 = static_cast<event_t>(
        GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(evtV2MTE3);
    WaitFlag<HardEvent::V_MTE3>(evtV2MTE3);

    DataCopyParams valCopyParams;
    valCopyParams.blockCount = 1;
    valCopyParams.blockLen = static_cast<uint16_t>(outCount_ * sizeof(T_X));
    valCopyParams.srcStride = 0;
    valCopyParams.dstStride = 0;
    DataCopyPad(yGm_[gmOutOffset_], outputValBuf_, valCopyParams);

    DataCopyParams idxCopyParams;
    idxCopyParams.blockCount = 1;
    idxCopyParams.blockLen = static_cast<uint16_t>(outCount_ * sizeof(T_IDX));
    idxCopyParams.srcStride = 0;
    idxCopyParams.dstStride = 0;
    DataCopyPad(idxGm_[gmOutOffset_], outputIdxBuf_, idxCopyParams);

    // Wait for MTE3 to complete before next iteration modifies UB
    event_t evtMTE3 = static_cast<event_t>(
        GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(evtMTE3);
    WaitFlag<HardEvent::MTE3_MTE2>(evtMTE3);

    gmOutOffset_ += outCount_;
    outCount_ = 0;
}

// ============================================================================
// Process: main loop over assigned output points
// Supports NO_SPLIT, SPLIT_H, and SPLIT_W
// ============================================================================
template <typename T_X, typename T_IDX>
__aicore__ inline void AdaptiveMaxPool2dBase<T_X, T_IDX>::Process()
{
    uint32_t alignGranularity = ALIGN_BYTES_VAL / sizeof(T_X);

    for (uint64_t globalIdx = beginIdx_; globalIdx < endIdx_; globalIdx++) {
        uint32_t nc, oh, ow;
        DecodeOutputIdx(globalIdx, nc, oh, ow);

        WindowBounds wb = CalcWindowBounds(oh, ow);
        uint32_t curKH = wb.hEnd - wb.hStart;
        uint32_t curKW = wb.wEnd - wb.wStart;
        uint64_t windowSize64 = static_cast<uint64_t>(curKH) * curKW;
        uint32_t windowSize = static_cast<uint32_t>(windowSize64);

        // Determine split mode: check aligned row width first
        uint32_t alignedKW = AlignUpVal(curKW, alignGranularity);
        uint64_t alignedWindowSize64 = static_cast<uint64_t>(curKH) * alignedKW;
        uint32_t alignedWindowSize = static_cast<uint32_t>(alignedWindowSize64);

        if (alignedWindowSize <= tiling_.maxCount) {
            // =============================================================
            // NO_SPLIT: entire window fits in UB
            // =============================================================
            LocalTensor<T_X> inputLocal = inputQue_.template AllocTensor<T_X>();
            CopyInWindow(nc, wb.hStart, wb.wStart, curKH, curKW, inputLocal);
            inputQue_.EnQue(inputLocal);
            LocalTensor<T_X> inputCompute = inputQue_.template DeQue<T_X>();

            this->ComputeMaxNoSplit(inputCompute, windowSize, curKH, curKW,
                                    wb.hStart, wb.wStart,
                                    outputValBuf_, outputIdxBuf_, outCount_,
                                    tiling_.wInDim,
                                    tmpValTBuf_, tmpIdxTBuf_);

            inputQue_.FreeTensor(inputCompute);
        } else if (alignedKW <= tiling_.maxCount) {
            // =============================================================
            // SPLIT_H: split along H axis
            // =============================================================
            this->InitOutputSlot(outputValBuf_, outputIdxBuf_, outCount_);

            uint32_t rowsPerChunk = tiling_.maxCount / alignedKW;
            if (rowsPerChunk == 0) rowsPerChunk = 1;

            for (uint32_t hOff = 0; hOff < curKH; hOff += rowsPerChunk) {
                uint32_t chunkH = (hOff + rowsPerChunk <= curKH) ? rowsPerChunk : (curKH - hOff);
                uint32_t chunkSize = chunkH * curKW;

                LocalTensor<T_X> inputLocal = inputQue_.template AllocTensor<T_X>();
                CopyInWindow(nc, wb.hStart + hOff, wb.wStart, chunkH, curKW, inputLocal);
                inputQue_.EnQue(inputLocal);
                LocalTensor<T_X> inputCompute = inputQue_.template DeQue<T_X>();

                this->ComputeMaxSplitH(inputCompute, chunkSize, chunkH, curKW,
                                       wb.hStart + hOff, wb.wStart,
                                       outputValBuf_, outputIdxBuf_, outCount_,
                                       tiling_.wInDim,
                                       tmpValTBuf_, tmpIdxTBuf_);

                inputQue_.FreeTensor(inputCompute);
            }
        } else {
            // =============================================================
            // SPLIT_W: split along H*W (extreme large window)
            // Process row by row, each row potentially split into W-chunks
            // =============================================================
            this->InitOutputSlot(outputValBuf_, outputIdxBuf_, outCount_);

            for (uint32_t h = 0; h < curKH; h++) {
                uint32_t wRemaining = curKW;
                uint32_t wOff = 0;

                while (wRemaining > 0) {
                    uint32_t chunkW = (wRemaining <= tiling_.maxCount) ? wRemaining : tiling_.maxCount;

                    LocalTensor<T_X> inputLocal = inputQue_.template AllocTensor<T_X>();
                    CopyInContiguous(nc, wb.hStart + h, wb.wStart + wOff, chunkW, inputLocal);
                    inputQue_.EnQue(inputLocal);
                    LocalTensor<T_X> inputCompute = inputQue_.template DeQue<T_X>();

                    uint32_t curOffset = static_cast<uint32_t>(
                        static_cast<uint64_t>(wb.hStart + h) * tiling_.wInDim + wb.wStart + wOff);
                    this->ComputeMaxSplitW(inputCompute, chunkW,
                                           curOffset,
                                           outputValBuf_, outputIdxBuf_, outCount_,
                                           tmpValTBuf_, tmpIdxTBuf_);

                    inputQue_.FreeTensor(inputCompute);

                    wOff += chunkW;
                    wRemaining -= chunkW;
                }
            }
        }

        outCount_++;

        // Flush when batch is full
        if (outCount_ >= tiling_.outBatchSize) {
            FlushOutput();
        }
    }

    // Flush remaining outputs
    FlushOutput();
}

} // namespace NsAdaptiveMaxPool2d
#endif // ADAPTIVE_MAX_POOL2D_H
