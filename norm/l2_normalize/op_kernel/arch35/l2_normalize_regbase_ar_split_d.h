/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file l2_normalize_regbase_ar_split_d.h
 * \brief L2Normalize AR split-D template (partition B, MODE_AR_SPLIT_D).
 *
 * Integrated from the successful probe_ar_split_d direct-invoke result
 * (probe/probe_ar_split_d/, cannsim 4/4 PASS incl. the eps=1e6 formula-order
 * numerical discrimination; PROBE_SUMMARY.md "iteration-2 integration" item).
 *
 * Single R segment on the tail axis with rSize beyond the UB full-load threshold
 * (host priority 4): two passes per row, the reduced axis walked in column chunks
 * (ubFactorN == 1). Rows are split across cores (row-independent, deterministic
 * per-row on-core accumulation, spec determinism.stable_in_axis).
 *
 * Pass 1 (per row, chunk loop):
 *   CopyIn chunk (DataCopyPad, blockLen = valid bytes, tail chunk uses its valid
 *   length) -> VF LoadAndCast (fp16 -> fp32) -> Mul -> store sq chunk to sqBuf
 *   (fp32) -> Level 2 ReduceSum<float>(chunkResult, sq, tmpBuf, count = valid
 *   length) -> V_S event sync -> GetValue(0) -> rowAcc += value (one fp32 scalar
 *   row accumulator per row, initialized to 0 - ReduceSum split-merge rule).
 * Pass 2 (per row, chunk loop):
 *   re-read x chunk -> VF: DIST_BRC_B32 broadcast rowAcc -> Maxs(., eps) ->
 *   Sqrt (RED LINE order) -> Div -> Cast -> store -> CopyOut y chunk.
 *
 * Structural equivalence deviation (recorded, kept - probe_ar_split_d/RESULT.md
 * "key findings"): DESIGN.md §3.5(3) describes "rowAcc written to tmpSumBuf at the
 * end of Pass 1, then Maxs -> Sqrt written back to the slot"; the integrated
 * implementation instead computes Maxs -> Sqrt from the broadcast rowAcc inside
 * each Pass 2 chunk VF scope (sibling-grad on-board structure, identical formula
 * order and identical numerics per row).
 *
 * UB plan (DESIGN §3.9 AR_SPLIT_D row): inQueueX/outQueueY 2 x chunkCols x es
 * (DB=2, +VREG_SLACK_BYTES per instance - chunkCols is 8- but not always
 * 64-aligned, and the full-register tail vlds of the last partial repeat must not
 * read past the buffer end); sqBuf chunkCols x 4 (fp32); chunkResultBuf 32B;
 * tmpSumBuf 32B; tmpBuf = ComputeReduceBufSize(chunkCols) (Level 2 ReduceSum
 * sharedTmpBuffer, UB LocalTensor, kernel-side derived - host budget floor 4096
 * covers it across the feasible chunkCols range).
 */

#ifndef L2_NORMALIZE_REGBASE_AR_SPLIT_D_H
#define L2_NORMALIZE_REGBASE_AR_SPLIT_D_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_regbase_common.h"

namespace L2Normalize {
using namespace AscendC;

template <typename T_X>
class ArSplitD {
public:
    __aicore__ inline ArSplitD() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const L2NormalizeReductionTilingData* tilingData)
    {
        tiling_ = tilingData;
        usedCoreNum_ = static_cast<uint32_t>(tiling_->usedCoreNum);
        rows_ = static_cast<int64_t>(tiling_->a1Size); // AR path: a0Size == 1, tilesTotal == a1Size
        cols_ = static_cast<int64_t>(tiling_->rSize);
        blockFactor_ = static_cast<int64_t>(tiling_->blockFactor);
        chunkCols_ = static_cast<int64_t>(tiling_->chunkCols);
        numChunks_ = static_cast<int64_t>(tiling_->numChunks);
        lastChunkSize_ = static_cast<int64_t>(tiling_->lastChunkSize);
        eps_ = tiling_->eps;

        coreIdx_ = GetBlockIdx();
        if (coreIdx_ >= usedCoreNum_) {
            return; // core crop: out-of-range cores touch no GM/UB data
        }
        valid_ = true;

        xGm_.SetGlobalBuffer((__gm__ T_X*)x + static_cast<int64_t>(coreIdx_) * blockFactor_ * cols_);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y + static_cast<int64_t>(coreIdx_) * blockFactor_ * cols_);

        // ---------------- UB buffer plan (DESIGN §3.9 AR_SPLIT_D row) ----------------
        // inQueueX / outQueueY : 2 x (chunkCols*es + slack)  (DB=2; Pass 1/2 reused)
        // sqBuf                : chunkCols x 4               (fp32; Level 2 ReduceSum src)
        // chunkResultBuf       : 32B                         (Level 2 reduce result, 1 fp32)
        // tmpSumBuf            : 32B                         (row accumulator slot, 1 fp32)
        // tmpBuf               : ComputeReduceBufSize(chunkCols) (Level 2 sharedTmpBuffer)
        pipe_.InitBuffer(inQueueX_, DB_NUM, chunkCols_ * sizeof(T_X) + VREG_SLACK_BYTES);
        pipe_.InitBuffer(outQueueY_, DB_NUM, chunkCols_ * sizeof(T_X) + VREG_SLACK_BYTES);
        pipe_.InitBuffer(sqBuf_, chunkCols_ * sizeof(float));
        pipe_.InitBuffer(chunkResultBuf_, CHUNK_RESULT_BYTES);
        pipe_.InitBuffer(tmpSumBuf_, TMP_SUM_BYTES);
        pipe_.InitBuffer(tmpBuf_, static_cast<int64_t>(ComputeReduceBufSize(static_cast<uint64_t>(chunkCols_))));
    }

    __aicore__ inline void Process()
    {
        if (!valid_) {
            return;
        }
        // Tail-core row count (rows evenly split; rows independent).
        const int64_t blockTail = rows_ - (static_cast<int64_t>(usedCoreNum_) - 1) * blockFactor_;
        const int64_t calcRowNum = (coreIdx_ == usedCoreNum_ - 1) ? blockTail : blockFactor_;
        for (int64_t rowIdx = 0; rowIdx < calcRowNum; rowIdx++) {
            Pass1ComputeDenominator(rowIdx); // two-pass scan 1: cross-chunk partials -> row accumulator
            Pass2NormalizeWrite(rowIdx);     // two-pass scan 2: re-read x, divide by the full denominator
        }
    }

private:
    // Pass 1: per-row chunked x^2 accumulation into the fp32 scalar row accumulator.
    __aicore__ inline void Pass1ComputeDenominator(int64_t rowIdx)
    {
        LocalTensor<float> sqLocal = sqBuf_.Get<float>();
        LocalTensor<float> chunkResultLocal = chunkResultBuf_.Get<float>();
        LocalTensor<float> tmpLocal = tmpBuf_.Get<float>();
        LocalTensor<float> tmpSumLocal = tmpSumBuf_.Get<float>();

        float rowAcc = 0.0f; // one fp32 row accumulator per row (init 0 - ReduceSum split-merge rule)
        int64_t colIdx = 0;
        for (int64_t chunkIdx = 0; chunkIdx < numChunks_; chunkIdx++, colIdx += chunkCols_) {
            // Tail chunk uses its valid length; other chunks are chunkCols-sized.
            const int64_t cnt = (chunkIdx == numChunks_ - 1) ? lastChunkSize_ : chunkCols_;

            CopyInChunk(rowIdx, colIdx, cnt);
            LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();

            // Reduce-source pre-zero: non-VL-aligned tail lanes never pollute the sum.
            Duplicate(sqLocal, 0.0f, static_cast<int32_t>(chunkCols_));

            // VF: LoadAndCast (fp16 -> fp32) -> Mul -> store sq chunk to sqBuf (fp32 materialized).
            const uint32_t oneRepeat = V_LENGTH;
            const uint16_t repeatCount = static_cast<uint16_t>((cnt + oneRepeat - 1) / oneRepeat);
            __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
            __local_mem__ float* sqAddr = (__ubuf__ float*)sqLocal.GetPhyAddr();
            __VEC_SCOPE__
            {
                RegTensor<float> xReg, sqReg;
                uint32_t sreg = static_cast<uint32_t>(cnt); // UpdateMask sliding mask (POST_UPDATE)
                MaskReg maskReg;
                for (uint16_t i = 0; i < repeatCount; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    LoadAndCast(xReg, xAddr, maskReg, i * oneRepeat);
                    Mul(sqReg, xReg, xReg, maskReg);
                    DataCopy(sqAddr + i * oneRepeat, sqReg, maskReg);
                }
            }
            inQueueX_.FreeTensor(xLocal);

            // In-chunk 1D sum: Level 2 ReduceSum (count = valid length - the rLength rule).
            AscendC::ReduceSum<float>(chunkResultLocal, sqLocal, tmpLocal, static_cast<int32_t>(cnt));

            // VF write -> scalar read requires the V_S event sync (sibling-grad precedent).
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            rowAcc += chunkResultLocal.GetValue(0);
        }

        // Row accumulator into the tmpSumBuf[0] slot; S_V sync before the Pass 2
        // DIST_BRC_B32 broadcast read.
        tmpSumLocal.SetValue(0, rowAcc);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    // Pass 2: re-read the row chunks, broadcast the row denominator, divide, write y.
    __aicore__ inline void Pass2NormalizeWrite(int64_t rowIdx)
    {
        LocalTensor<float> tmpSumLocal = tmpSumBuf_.Get<float>();
        __local_mem__ float* rowAccAddr = (__ubuf__ float*)tmpSumLocal.GetPhyAddr();

        int64_t colIdx = 0;
        for (int64_t chunkIdx = 0; chunkIdx < numChunks_; chunkIdx++, colIdx += chunkCols_) {
            const int64_t cnt = (chunkIdx == numChunks_ - 1) ? lastChunkSize_ : chunkCols_;

            CopyInChunk(rowIdx, colIdx, cnt); // two-pass scan: re-read x
            LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
            LocalTensor<T_X> yLocal = outQueueY_.AllocTensor<T_X>();

            const uint32_t oneRepeat = V_LENGTH;
            const uint16_t repeatCount = static_cast<uint16_t>((cnt + oneRepeat - 1) / oneRepeat);
            __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
            __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
            __VEC_SCOPE__
            {
                RegTensor<float> rowAccReg, denReg, xReg, yReg;
                MaskReg maskAll = CreateMask<float, MaskPattern::ALL>();
                // Row denominator (RED LINE order): Maxs(rowAcc, eps) FIRST - eps floors
                // the square sum INSIDE the sqrt; Sqrt second. NEVER copy the sibling
                // grad's Sqrt -> Maxs order.
                DataCopy<float, LoadDist::DIST_BRC_B32>(rowAccReg, rowAccAddr);
                Maxs(denReg, rowAccReg, eps_, maskAll);
                Sqrt(denReg, denReg, maskAll);

                uint32_t sreg = static_cast<uint32_t>(cnt);
                MaskReg maskReg;
                for (uint16_t i = 0; i < repeatCount; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    LoadAndCast(xReg, xAddr, maskReg, i * oneRepeat);
                    Div(yReg, xReg, denReg, maskReg);
                    StoreY(yAddr, i * oneRepeat, yReg, maskReg);
                }
            }
            inQueueX_.FreeTensor(xLocal);
            outQueueY_.EnQue(yLocal);
            CopyOutChunk(rowIdx, colIdx, cnt);
        }
    }

    // GM -> UB (blockLen = valid bytes; rightPadding=true zero-fill avoids VEC_ERROR).
    __aicore__ inline void CopyInChunk(int64_t rowIdx, int64_t colIdx, int64_t cnt)
    {
        LocalTensor<T_X> local = inQueueX_.AllocTensor<T_X>();
        DataCopyExtParams copyParams{
            1,                                        // blockCount
            static_cast<uint32_t>(cnt * sizeof(T_X)), // blockLen (valid bytes)
            0,                                        // srcStride
            0,                                        // dstStride
            0                                         // rsv
        };
        DataCopyPad(local, xGm_[rowIdx * cols_ + colIdx], copyParams, {true, 0, 0, 0});
        inQueueX_.EnQue(local);
    }

    // UB -> GM (blockLen = valid bytes).
    __aicore__ inline void CopyOutChunk(int64_t rowIdx, int64_t colIdx, int64_t cnt)
    {
        LocalTensor<T_X> yLocal = outQueueY_.DeQue<T_X>();
        DataCopyExtParams copyParams{
            1,                                        // blockCount
            static_cast<uint32_t>(cnt * sizeof(T_X)), // blockLen (valid bytes)
            0,                                        // srcStride
            0,                                        // dstStride
            0                                         // rsv
        };
        DataCopyPad(yGm_[rowIdx * cols_ + colIdx], yLocal, copyParams);
        outQueueY_.FreeTensor(yLocal);
    }

private:
    TPipe pipe_;
    const L2NormalizeReductionTilingData* tiling_ = nullptr;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_;
    TQue<QuePosition::VECIN, DB_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, DB_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> sqBuf_;
    TBuf<TPosition::VECCALC> chunkResultBuf_;
    TBuf<TPosition::VECCALC> tmpSumBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;

    bool valid_ = false;
    uint32_t coreIdx_ = 0;
    uint32_t usedCoreNum_ = 0;
    int64_t rows_ = 0;
    int64_t cols_ = 0;
    int64_t blockFactor_ = 0;
    int64_t chunkCols_ = 0;
    int64_t numChunks_ = 0;
    int64_t lastChunkSize_ = 0;
    float eps_ = 0.0f;
};
} // namespace L2Normalize
#endif // L2_NORMALIZE_REGBASE_AR_SPLIT_D_H
