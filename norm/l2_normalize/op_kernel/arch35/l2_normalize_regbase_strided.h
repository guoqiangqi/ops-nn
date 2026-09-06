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
 * \file l2_normalize_regbase_strided.h
 * \brief L2Normalize strided kernel - the general reduction path.
 *
 * Covers everything the contiguous templates do not: the reduce axes are not the innermost ones
 * (inner > 1), and/or the reduce axes are split apart by kept axes (runNum > 1, e.g. rank-3 with
 * axis = {0, 2}).
 *
 * The reduction is turned into a per-column vector accumulation: for one outer group and one tile of
 * `inner` columns, every VL lane is an independent reduction group, so summing over the reduced index
 * needs no cross-lane reduce. A [dTile, colTile] sub-block of the innermost reduce segment is
 * contiguous-with-stride in GM and loads with a single DataCopyPad; the remaining reduce segments
 * contribute `runNum` extra base offsets that accumulate into the same lanes.
 *
 * Two shapes of the same algorithm:
 *  - fused   (runNum == 1 && D <= dFactor): the whole [D, colTile] tile lives in UB, both passes reuse
 *            it and x is read from GM exactly once.
 *  - streamed(otherwise): pass 1 streams every (run, d-chunk) tile accumulating into a UB accumulator,
 *            pass 2 re-streams them to divide and write back.
 */
#ifndef L2_NORMALIZE_REGBASE_STRIDED_H
#define L2_NORMALIZE_REGBASE_STRIDED_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_regbase_common.h"

namespace L2Normalize {
using namespace AscendC;

// Partial accumulators used when summing squares along the reduce axis (accuracy + ILP, see
// AccumSquaresOverD).
constexpr uint16_t UNROLL_D = 4;

template <typename T_X>
class RegbaseStrided {
public:
    __aicore__ inline RegbaseStrided(TPipe* pipe, const L2NormalizeTilingData* tilingData)
        : Ppipe_(pipe), tiling_(tilingData)
    {}

    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y)
    {
        usedCoreNum_ = tiling_->usedCoreNum;
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        dimLen_ = tiling_->dimLen;
        inner_ = tiling_->inner;
        runNum_ = tiling_->runNum;
        blockFactor_ = tiling_->blockFactor;
        blockRemainder_ = tiling_->blockRemainder;
        colFactor_ = tiling_->colFactor;
        colTileNum_ = tiling_->colTileNum;
        dFactor_ = tiling_->dFactor;
        eps_ = tiling_->eps;
        outerSegNum_ = tiling_->outerSegNum;
        runSegNum_ = tiling_->runSegNum;
        GetCoreRange(blockFactor_, blockRemainder_, coreIdx, coreWorkStart_, coreWorkNum_);
        for (int64_t i = 0; i < L2N_MAX_SEG; i++) {
            outerLen_[i] = tiling_->outerLen[i];
            outerStride_[i] = tiling_->outerStride[i];
            runLen_[i] = tiling_->runLen[i];
            runStride_[i] = tiling_->runStride[i];
        }

        const int64_t colFactorAlign = AlignUp(colFactor_, NumPerBlock<T_X>());
        // +V_LENGTH slack so the last d row's full-VL load never reads past the buffer (masked anyway).
        const int64_t tileElems = dFactor_ * colFactorAlign + V_LENGTH;
        const int64_t colFactorAlignVL = AlignUp(colFactor_, static_cast<int64_t>(V_LENGTH));

        xGm_.SetGlobalBuffer((__gm__ T_X*)x);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y);

        Ppipe_->InitBuffer(inQueueX_, DB_NUM, tileElems * sizeof(float));
        Ppipe_->InitBuffer(outQueueY_, DB_NUM, tileElems * sizeof(float));
        Ppipe_->InitBuffer(accBuf_, colFactorAlignVL * sizeof(float));
        Ppipe_->InitBuffer(normBuf_, colFactorAlignVL * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        const bool fused = (runNum_ == 1 && dimLen_ <= dFactor_);
        for (int64_t localWorkIdx = 0; localWorkIdx < coreWorkNum_; localWorkIdx++) {
            const int64_t workIdx = coreWorkStart_ + localWorkIdx;
            const int64_t outerIdx = workIdx / colTileNum_;
            const int64_t colStart = (workIdx % colTileNum_) * colFactor_;
            const int64_t colTile = Min(colFactor_, inner_ - colStart);
            const int64_t baseOff = SegOffset(outerLen_, outerStride_, outerSegNum_, outerIdx) + colStart;
            if (fused) {
                SubProcessFused(baseOff, colTile);
            } else {
                SubProcessStreamed(baseOff, colTile);
            }
        }
    }

    // acc = sum over the tile's d rows of x*x, for one VL chunk of inner columns.
    //
    // Four independent partial accumulators, combined pairwise at the end. This shortens the
    // dependency chain (and therefore the fp32 accumulation error) by 4x versus a single running
    // sum, and lets the four FMAs issue back to back. It matters: the contiguous templates reduce
    // through ReduceSum (a tree, error ~ log D), while this template accumulates along d, so a
    // naive running sum over a long reduce axis drifts far enough from a pairwise-summing baseline
    // to trip the cross_check ratio even though the absolute error stays tiny.
    __aicore__ inline void AccumSquaresOverD(__ubuf__ T_X* xAddr, int64_t rowStride, uint16_t dLoop, uint32_t colOff,
                                             MaskReg& maskReg, RegTensor<float>& accOut)
    {
        RegTensor<float> acc0, acc1, acc2, acc3, x0, x1, x2, x3;
        Duplicate(acc0, 0.0f, maskReg);
        Duplicate(acc1, 0.0f, maskReg);
        Duplicate(acc2, 0.0f, maskReg);
        Duplicate(acc3, 0.0f, maskReg);
        uint16_t d = 0;
        for (; d + UNROLL_D <= dLoop; d += UNROLL_D) {
            uint32_t base = static_cast<uint32_t>(d * rowStride) + colOff;
            uint32_t stride = static_cast<uint32_t>(rowStride);
            LoadAndCast(x0, xAddr, maskReg, base);
            LoadAndCast(x1, xAddr, maskReg, base + stride);
            LoadAndCast(x2, xAddr, maskReg, base + stride + stride);
            LoadAndCast(x3, xAddr, maskReg, base + stride + stride + stride);
            MulAddDst(acc0, x0, x0, maskReg);
            MulAddDst(acc1, x1, x1, maskReg);
            MulAddDst(acc2, x2, x2, maskReg);
            MulAddDst(acc3, x3, x3, maskReg);
        }
        for (; d < dLoop; d++) {
            LoadAndCast(x0, xAddr, maskReg, static_cast<uint32_t>(d * rowStride) + colOff);
            MulAddDst(acc0, x0, x0, maskReg);
        }
        Add(acc0, acc0, acc1, maskReg);
        Add(acc2, acc2, acc3, maskReg);
        Add(accOut, acc0, acc2, maskReg);
    }

    // Decomposes a linear index over the segment list (outermost first) into a GM element offset.
    __aicore__ inline int64_t SegOffset(const int64_t* len, const int64_t* stride, int64_t segNum, int64_t idx)
    {
        int64_t off = 0;
        for (int64_t i = segNum - 1; i >= 0; i--) {
            off += (idx % len[i]) * stride[i];
            idx /= len[i];
        }
        return off;
    }

    // Whole [D, colTile] tile fits UB and there is a single reduce segment: load once, two passes on UB.
    __aicore__ inline void SubProcessFused(int64_t gmOffset, int64_t colTile)
    {
        CopyInTile(gmOffset, dimLen_, colTile);
        LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
        LocalTensor<float> yLocal = outQueueY_.AllocTensor<float>();

        constexpr uint32_t oneRepeat = V_LENGTH;
        uint16_t repeatCount = static_cast<uint16_t>(DivCeil(colTile, static_cast<int64_t>(oneRepeat)));
        // DataCopyPad (dstStride = 0) lays each d row 32B-block aligned, so the UB row stride is
        // AlignUp(colTile, block) for THIS tile (colTile may be < colFactor_ on the last tile).
        int64_t rowStride = AlignUp(colTile, NumPerBlock<T_X>());
        uint16_t dLoop = static_cast<uint16_t>(dimLen_);
        __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __ubuf__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            RegTensor<float> xReg, accReg, nReg, yReg;
            uint32_t sreg = static_cast<uint32_t>(colTile);
            for (uint16_t i = 0; i < repeatCount; i++) {
                MaskReg maskReg = UpdateMask<float>(sreg);
                AccumSquaresOverD(xAddr, rowStride, dLoop, i * oneRepeat, maskReg, accReg);
                SumSqToNorm(nReg, accReg, eps_, maskReg);
                for (uint16_t d = 0; d < dLoop; d++) {
                    uint32_t off = static_cast<uint32_t>(d * rowStride + i * oneRepeat);
                    LoadAndCast(xReg, xAddr, maskReg, off);
                    Div(yReg, xReg, nReg, maskReg);
                    StoreOut<T_X>(yAddr, off, yReg, maskReg);
                }
            }
        }

        inQueueX_.FreeTensor(xLocal);
        outQueueY_.EnQue(yLocal);
        CopyOutTile(gmOffset, dimLen_, colTile);
    }

    // General case: accumulate over every (run, d-chunk) tile into a UB accumulator, then re-stream.
    __aicore__ inline void SubProcessStreamed(int64_t gmOffset, int64_t colTile)
    {
        LocalTensor<float> accLocal = accBuf_.Get<float>();
        LocalTensor<float> normLocal = normBuf_.Get<float>();
        int64_t colTileAlignVL = AlignUp(colTile, static_cast<int64_t>(V_LENGTH));
        Duplicate(accLocal, 0.0f, static_cast<int32_t>(colTileAlignVL));
        __ubuf__ float* accAddr = (__ubuf__ float*)accLocal.GetPhyAddr();
        __ubuf__ float* normAddr = (__ubuf__ float*)normLocal.GetPhyAddr();

        constexpr uint32_t oneRepeat = V_LENGTH;
        uint16_t repeatCount = static_cast<uint16_t>(DivCeil(colTile, static_cast<int64_t>(oneRepeat)));
        int64_t rowStride = AlignUp(colTile, NumPerBlock<T_X>());
        AccumulateStreamed(gmOffset, colTile, rowStride, repeatCount, accAddr);
        BuildStreamedNorm(colTile, repeatCount, accAddr, normAddr);
        WriteStreamed(gmOffset, colTile, rowStride, repeatCount, normAddr);
    }

    __aicore__ inline void AccumulateStreamed(int64_t gmOffset, int64_t colTile, int64_t rowStride,
                                              uint16_t repeatCount, __ubuf__ float* accAddr)
    {
        constexpr uint32_t oneRepeat = V_LENGTH;
        for (int64_t m = 0; m < runNum_; m++) {
            int64_t runOff = SegOffset(runLen_, runStride_, runSegNum_, m);
            for (int64_t dStart = 0; dStart < dimLen_;) {
                int64_t dTile = Min(dFactor_, dimLen_ - dStart);
                CopyInTile(gmOffset + runOff + dStart * inner_, dTile, colTile);
                LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
                __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
                uint16_t dLoop = static_cast<uint16_t>(dTile);
                // Each tile sums into a fresh register accumulator and only its total is folded into
                // the UB accumulator, so the fp32 dependency chain is per-tile, not per reduce axis.
                __VEC_SCOPE__
                {
                    RegTensor<float> tileAcc, accReg;
                    uint32_t sreg = static_cast<uint32_t>(colTile);
                    for (uint16_t i = 0; i < repeatCount; i++) {
                        MaskReg maskReg = UpdateMask<float>(sreg);
                        AccumSquaresOverD(xAddr, rowStride, dLoop, i * oneRepeat, maskReg, tileAcc);
                        LoadAlign(accReg, accAddr + i * oneRepeat);
                        Add(accReg, accReg, tileAcc, maskReg);
                        StoreAlign(accAddr + i * oneRepeat, accReg, maskReg);
                    }
                }
                inQueueX_.FreeTensor(xLocal);
                // Advance by the actual tail size so dimLen_ == INT64_MAX cannot overflow on the final step.
                dStart += dTile;
            }
        }
    }

    __aicore__ inline void BuildStreamedNorm(int64_t colTile, uint16_t repeatCount, __ubuf__ float* accAddr,
                                             __ubuf__ float* normAddr)
    {
        constexpr uint32_t oneRepeat = V_LENGTH;
        __VEC_SCOPE__
        {
            RegTensor<float> accReg, nReg;
            uint32_t sreg = static_cast<uint32_t>(colTile);
            for (uint16_t i = 0; i < repeatCount; i++) {
                MaskReg maskReg = UpdateMask<float>(sreg);
                LoadAlign(accReg, accAddr + i * oneRepeat);
                SumSqToNorm(nReg, accReg, eps_, maskReg);
                StoreAlign(normAddr + i * oneRepeat, nReg, maskReg);
            }
        }
    }

    __aicore__ inline void WriteStreamed(int64_t gmOffset, int64_t colTile, int64_t rowStride, uint16_t repeatCount,
                                         __ubuf__ float* normAddr)
    {
        constexpr uint32_t oneRepeat = V_LENGTH;
        for (int64_t m = 0; m < runNum_; m++) {
            int64_t runOff = SegOffset(runLen_, runStride_, runSegNum_, m);
            for (int64_t dStart = 0; dStart < dimLen_;) {
                int64_t dTile = Min(dFactor_, dimLen_ - dStart);
                int64_t tileOffset = gmOffset + runOff + dStart * inner_;
                CopyInTile(tileOffset, dTile, colTile);
                LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
                LocalTensor<float> yLocal = outQueueY_.AllocTensor<float>();
                __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
                __ubuf__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
                uint16_t dLoop = static_cast<uint16_t>(dTile);
                __VEC_SCOPE__
                {
                    RegTensor<float> xReg, nReg, yReg;
                    uint32_t sreg = static_cast<uint32_t>(colTile);
                    for (uint16_t i = 0; i < repeatCount; i++) {
                        MaskReg maskReg = UpdateMask<float>(sreg);
                        LoadAlign(nReg, normAddr + i * oneRepeat);
                        for (uint16_t d = 0; d < dLoop; d++) {
                            uint32_t off = static_cast<uint32_t>(d * rowStride + i * oneRepeat);
                            LoadAndCast(xReg, xAddr, maskReg, off);
                            Div(yReg, xReg, nReg, maskReg);
                            StoreOut<T_X>(yAddr, off, yReg, maskReg);
                        }
                    }
                }
                inQueueX_.FreeTensor(xLocal);
                outQueueY_.EnQue(yLocal);
                CopyOutTile(tileOffset, dTile, colTile);
                // Advance by the actual tail size so dimLen_ == INT64_MAX cannot overflow on the final step.
                dStart += dTile;
            }
        }
    }

    // Load a [dTile, colTile] sub-block: dTile rows of colTile inner columns, strided by inner_.
    __aicore__ inline void CopyInTile(int64_t gmOffset, int64_t dTile, int64_t colTile)
    {
        LocalTensor<T_X> local = inQueueX_.AllocTensor<T_X>();
        // Host forces dFactor == 1 when the GM row gap cannot be encoded by the 40-bit stride field.
        // The field is irrelevant for a single block, but the API still range-checks its value, so pass 0.
        const int64_t srcStride = (dTile == 1) ? 0 : static_cast<int64_t>((inner_ - colTile) * sizeof(T_X));
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(dTile),                 // blockCount (d rows)
            static_cast<uint32_t>(colTile * sizeof(T_X)), // blockLen (bytes)
            srcStride,                                    // srcStride (gap between d rows)
            0,                                            // dstStride
            0                                             // rsv
        };
        DataCopyPad(local, xGm_[gmOffset], copyParams, {true, 0, 0, 0});
        inQueueX_.EnQue(local);
    }

    __aicore__ inline void CopyOutTile(int64_t gmOffset, int64_t dTile, int64_t colTile)
    {
        LocalTensor<T_X> yLocal = outQueueY_.DeQue<T_X>();
        // See CopyInTile: a single-block fallback must carry a legal, ignored GM stride value.
        const int64_t dstStride = (dTile == 1) ? 0 : static_cast<int64_t>((inner_ - colTile) * sizeof(T_X));
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(dTile),                 // blockCount
            static_cast<uint32_t>(colTile * sizeof(T_X)), // blockLen (bytes)
            0,                                            // srcStride
            dstStride,                                    // dstStride (gap between d rows)
            0                                             // rsv
        };
        DataCopyPad(yGm_[gmOffset], yLocal, copyParams);
        outQueueY_.FreeTensor(yLocal);
    }

private:
    TPipe* Ppipe_;
    const L2NormalizeTilingData* tiling_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueX_;
    TQue<QuePosition::VECOUT, DEPTH_TWO> outQueueY_;
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> normBuf_;

    uint32_t usedCoreNum_;
    int64_t dimLen_;
    int64_t inner_;
    int64_t runNum_;
    int64_t blockFactor_;
    int64_t blockRemainder_;
    int64_t colFactor_;
    int64_t colTileNum_;
    int64_t dFactor_;
    int64_t coreWorkStart_;
    int64_t coreWorkNum_;
    int64_t outerSegNum_;
    int64_t runSegNum_;
    int64_t outerLen_[L2N_MAX_SEG];
    int64_t outerStride_[L2N_MAX_SEG];
    int64_t runLen_[L2N_MAX_SEG];
    int64_t runStride_[L2N_MAX_SEG];
    float eps_;
};
} // namespace L2Normalize
#endif // L2_NORMALIZE_REGBASE_STRIDED_H
