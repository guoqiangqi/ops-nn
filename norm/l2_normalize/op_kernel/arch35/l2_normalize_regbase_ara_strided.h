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
 * \file l2_normalize_regbase_ara_strided.h
 * \brief L2Normalize ARA strided template (partition B, MODE_ARA_STRIDED).
 *
 * Integrated from the successful probe_ara_strided direct-invoke result
 * (probe/probe_ara_strided/, cannsim 5/5 PASS incl. the row-split cross-batch Add
 * merge and the fp16 overflow boundary; PROBE_SUMMARY.md "iteration-2
 * integration" item).
 *
 * Single R segment that is NOT the tail axis ([A1, R, A0], host priority 5/6):
 * R rows are stride-distributed. Work unit = one [A1, A0-tile] pair; tiles are
 * split across cores by tilesTotal = a1Size * a0Outer (blockFactor per core).
 *
 * Per tile, in rChunk row batches (rChunk == rSize: full-load form, single batch;
 * rChunk < rSize: row-split form with cross-batch Add merges - one TilingKey, the
 * rChunk field is the explicit form trace):
 *   CopyIn  : DataCopyPad {rChunk rows, tileCols valid bytes, srcStride spanning
 *             A0, dstStride 0} -> UB [rChunk, tileAligned] (rows land at the
 *             dtype 32B-block-aligned stride).
 *   Pass A  : VF LoadAndCast + Mul materialize sq [rCount, tileAligned] (fp32) ->
 *             ReduceSum<float, Pattern::Reduce::RA>(den, sq, tmp, srcShape =
 *             {rCount, tileAligned}) column reduce -> [1, tileAligned] square-sum
 *             vector (srcShape[1] MUST be the 32B-aligned width - DESIGN §3.5(4));
 *             row-split batches merge by element-wise Add into the Duplicate-zeroed
 *             accumulator vector (ara-rowsplit cross-chunk merge rule).
 *   Den     : Maxs(denSq, eps) -> Sqrt (RED LINE order: eps inside the sqrt) on
 *             the vector, in registers.
 *   Pass B  : denominator vector stays resident in a VF register and is reused per
 *             row (equivalent of the repeat form src1RepStride=0 row broadcast,
 *             zero-materialization broadcast) -> per-row Div -> Cast -> store.
 *   CopyOut : DataCopyPad {rChunk rows, valid bytes, srcStride 0, dstStride
 *             spanning A0} -> GM y tile. Full-load form keeps the Pass A x tile in
 *             UB (no second copy-in).
 *
 * UB plan (DESIGN §3.9 ARA_STRIDED row): inQueueX/outQueueY 2 x (rChunk*C + VL) x
 * es (DB=2; the +VL slack keeps the unmasked full-register tail loads of the last
 * row inside the buffer - sibling-grad dx_strided precedent); sqBuf (rChunk*C +
 * VL) x 4; denBuf (C + VL) x 4; tmpBuf = ComputeReduceBufSize(rChunk * C) (RA
 * sharedTmpBuffer, UB LocalTensor, kernel-side derived). All vector loads/stores
 * touch addresses at VL-multiples (32B-safe, issue multi-seg-acc-alignment item 3).
 */

#ifndef L2_NORMALIZE_REGBASE_ARA_STRIDED_H
#define L2_NORMALIZE_REGBASE_ARA_STRIDED_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_regbase_common.h"

namespace L2Normalize {
using namespace AscendC;

template <typename T_X>
class AraStrided {
public:
    __aicore__ inline AraStrided() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const L2NormalizeReductionTilingData* tilingData)
    {
        tiling_ = tilingData;
        usedCoreNum_ = static_cast<uint32_t>(tiling_->usedCoreNum);
        tilesPerCore_ = static_cast<int64_t>(tiling_->blockFactor); // ARA: one work unit per tile
        tilesTotal_ = static_cast<int64_t>(tiling_->tilesTotal);
        a1Size_ = static_cast<int64_t>(tiling_->a1Size);
        rSize_ = static_cast<int64_t>(tiling_->rSize);
        a0Size_ = static_cast<int64_t>(tiling_->a0Size);
        tileA0Len_ = (tiling_->tileA0Len > 0) ? static_cast<int64_t>(tiling_->tileA0Len) : 1;
        a0Outer_ = static_cast<int64_t>(tiling_->a0Outer);
        rChunk_ = (tiling_->rChunk > 0) ? static_cast<int64_t>(tiling_->rChunk) : 1;
        eps_ = tiling_->eps;

        coreIdx_ = GetBlockIdx();
        if (coreIdx_ >= usedCoreNum_) {
            return; // core crop: out-of-range cores touch no GM/UB data
        }
        valid_ = true;

        xGm_.SetGlobalBuffer((__gm__ T_X*)x);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y);

        // Max aligned tile width: rows land at the dtype 32B-block stride in UB
        // (fp32 8 / fp16 16 elements), satisfying both the native-dtype row packing
        // and the fp32 sq row alignment.
        const int64_t numBlock = IsSameType<T_X, float>::value ? static_cast<int64_t>(FLOAT_NUM_BLOCK) :
                                                                 static_cast<int64_t>(HALF_NUM_BLOCK);
        alignedColsMax_ = AlignUpT(tileA0Len_, numBlock);

        // ---------------- UB buffer plan (DESIGN §3.9 ARA_STRIDED row) ----------------
        // +VL slack: the last row's full-register unmasked loads never pass the end.
        const int64_t tileElems = rChunk_ * alignedColsMax_ + V_LENGTH;
        pipe_.InitBuffer(inQueueX_, DB_NUM, tileElems * sizeof(T_X));
        pipe_.InitBuffer(outQueueY_, DB_NUM, tileElems * sizeof(T_X));
        pipe_.InitBuffer(sqBuf_, tileElems * sizeof(float)); // fp32
        pipe_.InitBuffer(denBuf_, (alignedColsMax_ + V_LENGTH) * sizeof(float));
        pipe_.InitBuffer(tmpBuf_,
                         static_cast<int64_t>(ComputeReduceBufSize(static_cast<uint64_t>(rChunk_ * alignedColsMax_))));
    }

    __aicore__ inline void Process()
    {
        if (!valid_) {
            return;
        }
        const int64_t tileBegin = static_cast<int64_t>(coreIdx_) * tilesPerCore_;
        const int64_t tileEnd = Min(tileBegin + tilesPerCore_, tilesTotal_);
        for (int64_t t = tileBegin; t < tileEnd; t++) {
            const int64_t a1Idx = t / a0Outer_;
            const int64_t a0TileIdx = t % a0Outer_;
            ProcessTile(a1Idx, a0TileIdx);
        }
    }

private:
    // One tile: [rChunk batches, tileCols columns] reduction + normalization.
    __aicore__ inline void ProcessTile(int64_t a1Idx, int64_t a0TileIdx)
    {
        const int64_t colStart = a0TileIdx * tileA0Len_;
        const int64_t tileCols = Min(tileA0Len_, a0Size_ - colStart); // tail-tile valid columns
        const int64_t numBlock = IsSameType<T_X, float>::value ? static_cast<int64_t>(FLOAT_NUM_BLOCK) :
                                                                 static_cast<int64_t>(HALF_NUM_BLOCK);
        const int64_t tileAligned = AlignUpT(tileCols, numBlock); // 32B-aligned row width (RA srcShape[1])
        const uint32_t repeatCount = static_cast<uint32_t>((tileCols + V_LENGTH - 1) / V_LENGTH);
        const uint32_t denRepeat = static_cast<uint32_t>((tileAligned + V_LENGTH - 1) / V_LENGTH);
        const int64_t numBatches = (rSize_ + rChunk_ - 1) / rChunk_;
        // VF loop induction variables are uint16_t (cce vector-loop rule);
        // rCount <= rChunk <= 255 and the column chunk counts stay far below 65535.
        const uint16_t repCnt = static_cast<uint16_t>(repeatCount);
        const uint16_t denRep = static_cast<uint16_t>(denRepeat);

        LocalTensor<float> sqLocal = sqBuf_.Get<float>();
        LocalTensor<float> denLocal = denBuf_.Get<float>();
        LocalTensor<uint8_t> tmpLocal = tmpBuf_.Get<uint8_t>();
        __ubuf__ float* sqAddr = (__ubuf__ float*)sqLocal.GetPhyAddr();
        __ubuf__ float* denAddr = (__ubuf__ float*)denLocal.GetPhyAddr();

        // Denominator square-sum accumulator zeroed (Duplicate; covers the slack lanes).
        Duplicate(denLocal, 0.0f, static_cast<int32_t>(alignedColsMax_ + V_LENGTH));

        // ================= Pass A: square-sum vector (column R reduce) =================
        LocalTensor<T_X> xKeep; // full-load form (single batch): keep the Pass A x tile for Pass B
        for (int64_t b = 0; b < numBatches; b++) {
            const int64_t rBase = b * rChunk_;
            const int64_t rCount = Min(rChunk_, rSize_ - rBase);

            CopyIn(a1Idx, colStart, rBase, rCount, tileCols);
            LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
            __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
            const uint16_t rCnt = static_cast<uint16_t>(rCount);

            // Materialize sq [rCount, tileAligned] (fp32); pre-zeroed so the tail
            // tile's non-aligned columns never pollute the reduction.
            Duplicate(sqLocal, 0.0f, static_cast<int32_t>(rCount * tileAligned));
            __VEC_SCOPE__
            {
                RegTensor<float> xReg, sqReg;
                for (uint16_t d = 0; d < rCnt; d++) {
                    for (uint16_t i = 0; i < repCnt; i++) {
                        uint32_t sregCnt = static_cast<uint32_t>(tileCols - i * V_LENGTH);
                        MaskReg maskReg = UpdateMask<float>(sregCnt);
                        LoadAndCast(xReg, xAddr, maskReg, static_cast<uint32_t>(d * tileAligned + i * V_LENGTH));
                        Mul(sqReg, xReg, xReg, maskReg);
                        DataCopy(sqAddr + d * tileAligned + i * V_LENGTH, sqReg, maskReg);
                    }
                }
            }

            // Column reduce [rCount, tileAligned] -> [1, tileAligned] (Pattern::Reduce::RA).
            // srcShape[1] MUST be the 32B-aligned width (DESIGN §3.5(4) red-marked rule).
            uint32_t srcShape[2] = {static_cast<uint32_t>(rCount), static_cast<uint32_t>(tileAligned)};
            if (b == 0) {
                // First batch: the RA result lands directly in denBuf (isReuseSource=true,
                // sq is dead after the reduce; the x rows stay alive in inQueueX for Pass B).
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(denLocal, sqLocal, tmpLocal, srcShape,
                                                                              false);
            } else {
                // Row-split form: this batch's result lands at the sq head (dst aliases the
                // src head - with isReuseSource=true the tree reduction's final result
                // already sits at the src head, the single dst write-back is self-writing),
                // then merges element-wise into the accumulator vector by VF Add.
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(sqLocal, sqLocal, tmpLocal, srcShape,
                                                                              false);
                __VEC_SCOPE__
                {
                    RegTensor<float> accReg, batchReg;
                    for (uint16_t i = 0; i < denRep; i++) {
                        uint32_t sregCnt = static_cast<uint32_t>(tileAligned - i * V_LENGTH);
                        MaskReg maskReg = UpdateMask<float>(sregCnt);
                        DataCopy(accReg, denAddr + i * V_LENGTH);
                        DataCopy(batchReg, sqAddr + i * V_LENGTH);
                        Add(accReg, accReg, batchReg, maskReg);
                        DataCopy(denAddr + i * V_LENGTH, accReg, maskReg);
                    }
                }
            }

            if (numBatches == 1) {
                xKeep = xLocal; // full-load form: keep the x tile, Pass B reuses it (no re-copy)
            } else {
                inQueueX_.FreeTensor(xLocal);
            }
        }

        // Denominator vector: den = sqrt(max(den, eps)).
        // RED LINE (DESIGN §3.1/§8): Maxs(square_sum, eps) BEFORE Sqrt - eps sits
        // inside the sqrt; the sibling grad's Sqrt -> Maxs order must NOT be copied.
        __VEC_SCOPE__
        {
            RegTensor<float> sumReg, flooredReg, denReg;
            for (uint16_t i = 0; i < denRep; i++) {
                uint32_t sregCnt = static_cast<uint32_t>(tileAligned - i * V_LENGTH);
                MaskReg maskReg = UpdateMask<float>(sregCnt);
                DataCopy(sumReg, denAddr + i * V_LENGTH);
                Maxs(flooredReg, sumReg, eps_, maskReg);
                Sqrt(denReg, flooredReg, maskReg);
                DataCopy(denAddr + i * V_LENGTH, denReg, maskReg);
            }
        }

        // ================= Pass B: y = x / den, per-row register-resident broadcast =================
        for (int64_t b = 0; b < numBatches; b++) {
            const int64_t rBase = b * rChunk_;
            const int64_t rCount = Min(rChunk_, rSize_ - rBase);

            LocalTensor<T_X> xLocal;
            if (numBatches == 1) {
                xLocal = xKeep; // reuse the Pass A x tile (the inQueue instance is still valid)
            } else {
                CopyIn(a1Idx, colStart, rBase, rCount, tileCols); // row-split form: re-read this batch
                xLocal = inQueueX_.DeQue<T_X>();
            }
            __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
            const uint16_t rCnt = static_cast<uint16_t>(rCount);

            LocalTensor<T_X> yLocal = outQueueY_.AllocTensor<T_X>();
            __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();

            // Denominator vector stays resident in the VF register, reused per row
            // (equivalent of the repeat form src1RepStride=0 row broadcast,
            // zero-materialization broadcast - DESIGN §3.5(4)).
            __VEC_SCOPE__
            {
                RegTensor<float> xReg, yReg, denReg;
                for (uint16_t i = 0; i < repCnt; i++) {
                    uint32_t sregCnt = static_cast<uint32_t>(tileCols - i * V_LENGTH);
                    MaskReg maskReg = UpdateMask<float>(sregCnt);
                    DataCopy(denReg, denAddr + i * V_LENGTH);
                    for (uint16_t d = 0; d < rCnt; d++) {
                        LoadAndCast(xReg, xAddr, maskReg, static_cast<uint32_t>(d * tileAligned + i * V_LENGTH));
                        Div(yReg, xReg, denReg, maskReg);
                        StoreY(yAddr, static_cast<uint32_t>(d * tileAligned + i * V_LENGTH), yReg, maskReg);
                    }
                }
            }

            inQueueX_.FreeTensor(xLocal);
            outQueueY_.EnQue<T_X>(yLocal);
            CopyOut(a1Idx, colStart, rBase, rCount, tileCols);
        }
    }

    // [rCount, tileCols] block copy-in: blockCount = rCount rows, srcStride spans A0,
    // dstStride = 0 (dst rows land at the 32B-block-aligned stride = tileAligned).
    // rightPadding=true: row tails zero-filled to 32B, avoiding VEC_ERROR.
    __aicore__ inline void CopyIn(int64_t a1Idx, int64_t colStart, int64_t rBase, int64_t rCount, int64_t tileCols)
    {
        LocalTensor<T_X> local = inQueueX_.AllocTensor<T_X>();
        const int64_t base = (a1Idx * rSize_ + rBase) * a0Size_ + colStart;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(rCount),                             // blockCount: R rows
            static_cast<uint32_t>(tileCols * sizeof(T_X)),             // blockLen: valid bytes
            static_cast<uint32_t>((a0Size_ - tileCols) * sizeof(T_X)), // srcStride: span the remaining A0 cols
            0,                                                         // dstStride: rows land block-aligned
            0};
        DataCopyPad(local, xGm_[base], copyParams, {true, 0, 0, 0});
        inQueueX_.EnQue<T_X>(local);
    }

    // [rCount, tileCols] block write-back: blockLen = valid bytes; srcStride = 0 (UB
    // rows at the block-aligned stride), dstStride = GM row gap (span the remaining A0).
    __aicore__ inline void CopyOut(int64_t a1Idx, int64_t colStart, int64_t rBase, int64_t rCount, int64_t tileCols)
    {
        LocalTensor<T_X> yLocal = outQueueY_.DeQue<T_X>();
        const int64_t base = (a1Idx * rSize_ + rBase) * a0Size_ + colStart;
        DataCopyExtParams copyParams{static_cast<uint16_t>(rCount),
                                     static_cast<uint32_t>(tileCols * sizeof(T_X)), // blockLen: valid bytes
                                     0,                                             // srcStride: UB block-aligned rows
                                     static_cast<uint32_t>((a0Size_ - tileCols) * sizeof(T_X)), // dstStride: GM row gap
                                     0};
        DataCopyPad(yGm_[base], yLocal, copyParams);
        outQueueY_.FreeTensor(yLocal);
    }

private:
    template <typename T>
    __aicore__ inline static T AlignUpT(T value, T align)
    {
        return (value + align - 1) / align * align;
    }

    TPipe pipe_;
    const L2NormalizeReductionTilingData* tiling_ = nullptr;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_;
    TQue<QuePosition::VECIN, DB_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, DB_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> sqBuf_;
    TBuf<TPosition::VECCALC> denBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;

    bool valid_ = false;
    uint32_t coreIdx_ = 0;
    uint32_t usedCoreNum_ = 0;
    int64_t tilesPerCore_ = 0;
    int64_t tilesTotal_ = 0;
    int64_t a1Size_ = 0;
    int64_t rSize_ = 0;
    int64_t a0Size_ = 0;
    int64_t tileA0Len_ = 0;
    int64_t a0Outer_ = 0;
    int64_t rChunk_ = 0;
    int64_t alignedColsMax_ = 0;
    float eps_ = 0.0f;
};
} // namespace L2Normalize
#endif // L2_NORMALIZE_REGBASE_ARA_STRIDED_H
