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
 * \file l2_normalize_regbase_ar_full_load.h
 * \brief L2Normalize AR full-load template (partition B, MODE_AR_FULLLOAD).
 *
 * Applies when the collapsed sequence is a single R segment that is the tail axis
 * (a0Size == 1) and rSize fits the UB full-load threshold derived by the host
 * tiling. The tensor is viewed as [A1, R]: each reduced group is one contiguous
 * row of R elements, rows are split across cores (deterministic per-row
 * accumulation, spec determinism.stable_in_axis).
 *
 * Compute chain per batch of ubFactorN rows (DESIGN.md §3.5(2)):
 *   1. CopyIn  : DataCopyPad {batch, rSize*es}, rightPadding=true -> rows land at a
 *                32B-block-aligned stride in UB with zero tails (sibling-grad usage,
 *                the DESIGN-sanctioned alternative to dstStride padding).
 *   2. VF sq   : LoadAndCast (fp16 -> fp32 in registers) -> Mul -> materialize sq to
 *                sqBuf with row stride colsAlign2VL (fp32; padding lanes stay zero via
 *                the Duplicate pre-zero + masked stores).
 *   3. Reduce  : ReduceSum<float, Pattern::Reduce::AR, true>(tmpSum, sq, tmpBuf,
 *                srcShape={batch, colsAlign2VL}, false) - the explicit sharedTmpBuffer
 *                overload (reduce.h:232-244); tmpBuf is a UB LocalTensor.
 *   4. Divide  : per row, broadcast the row sum with
 *                DataCopy<float, LoadDist::DIST_BRC_B32>, then
 *                *** Maxs(sum, eps) -> Sqrt ***  (RED LINE: eps floors the square sum
 *                INSIDE the sqrt; the sibling grad does Sqrt -> Maxs which is WRONG
 *                here and must not be copied), then Div(x, den), Cast back to fp16,
 *                store to outQueueY.
 *   5. CopyOut : DataCopyPad {batch, rSize*es} (valid bytes only).
 *
 * x rows stay resident in inQueueX across steps 2-4, so the normalization pass
 * re-reads them from UB without a second GM fetch.
 */

#ifndef L2_NORMALIZE_REGBASE_AR_FULL_LOAD_H
#define L2_NORMALIZE_REGBASE_AR_FULL_LOAD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_regbase_common.h"

namespace L2Normalize {
using namespace AscendC;

template <typename T_X>
class ArFullLoad {
public:
    __aicore__ inline ArFullLoad() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const L2NormalizeReductionTilingData* tilingData)
    {
        tiling_ = tilingData;
        coreIdx_ = GetBlockIdx();
        usedCoreNum_ = static_cast<uint32_t>(tiling_->usedCoreNum);
        if (coreIdx_ >= usedCoreNum_) {
            return; // core crop: out-of-range cores touch no data
        }
        rSize_ = static_cast<int64_t>(tiling_->rSize);
        rows_ = static_cast<int64_t>(tiling_->a1Size); // AR path: a0Size == 1, tilesTotal == a1Size
        blockFactor_ = static_cast<int64_t>(tiling_->blockFactor);
        ubFactorN_ = static_cast<int64_t>(tiling_->ubFactorN);
        eps_ = tiling_->eps;
        colsAlign2VL_ = static_cast<int64_t>(tiling_->colsAlign2VL);
        // Row stride of the native-dtype rows inside inQueueX/outQueueY (32B block align).
        colsAlignBlock_ = IsSameType<T_X, float>::value ? AlignUp(rSize_, static_cast<int64_t>(FLOAT_NUM_BLOCK)) :
                                                          AlignUp(rSize_, static_cast<int64_t>(HALF_NUM_BLOCK));
        repeatCount_ = static_cast<uint16_t>(DivCeil(rSize_, static_cast<int64_t>(V_LENGTH)));

        // inner == 1 -> GM row stride is exactly rSize_.
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + coreIdx_ * blockFactor_ * rSize_);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y + coreIdx_ * blockFactor_ * rSize_);

        // UB budget per DESIGN.md §3.9/§3.10: (2*es + 2*es + 4) * U * B + AlignUp(U, VL)*4
        // + max(ComputeReduceBufSize(U*B), 4096) <= ubSize - UB_RESERVED. Queue instances
        // carry a one-register slack (VREG_SLACK_BYTES) for full-register tail loads,
        // which the host already reserves inside UB_RESERVED.
        int64_t rowBatchBytes = ubFactorN_ * colsAlign2VL_ * static_cast<int64_t>(sizeof(T_X));
        pipe_.InitBuffer(inQueueX_, DB_NUM, rowBatchBytes + VREG_SLACK_BYTES);
        pipe_.InitBuffer(outQueueY_, DB_NUM, rowBatchBytes + VREG_SLACK_BYTES);
        pipe_.InitBuffer(sqBuf_, ubFactorN_ * colsAlign2VL_ * static_cast<int64_t>(sizeof(float)));
        pipe_.InitBuffer(tmpSumBuf_, AlignUp(ubFactorN_, static_cast<int64_t>(V_LENGTH)) * sizeof(float));
        pipe_.InitBuffer(tmpBuf_,
                         static_cast<int64_t>(ComputeReduceBufSize(static_cast<uint64_t>(ubFactorN_ * colsAlign2VL_))));
    }

    __aicore__ inline void Process()
    {
        if (coreIdx_ >= usedCoreNum_) {
            return;
        }
        int64_t blockTail = rows_ - static_cast<int64_t>(usedCoreNum_ - 1) * blockFactor_;
        int64_t calcRowNum = (coreIdx_ == usedCoreNum_ - 1) ? blockTail : blockFactor_;
        int64_t remain = calcRowNum;
        for (int64_t rowIdx = 0; rowIdx < calcRowNum; rowIdx += ubFactorN_) {
            int64_t batch = Min(ubFactorN_, remain);
            SubProcess(rowIdx, batch);
            remain -= ubFactorN_;
        }
    }

private:
    __aicore__ inline void SubProcess(int64_t rowIdx, int64_t batch)
    {
        CopyIn(rowIdx, batch);
        LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
        LocalTensor<float> sqLocal = sqBuf_.Get<float>();
        LocalTensor<float> tmpSumLocal = tmpSumBuf_.Get<float>();
        LocalTensor<uint8_t> tmpLocal = tmpBuf_.Get<uint8_t>();

        // Pre-zero the reduce source so the [rSize, colsAlign2VL) row tails (and the
        // masked-off lanes of the last partial repeat) never pollute the row sums.
        Duplicate(sqLocal, 0.0f, static_cast<int32_t>(batch * colsAlign2VL_));

        __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ float* sqAddr = (__ubuf__ float*)sqLocal.GetPhyAddr();

        // VF vector-loop induction variables must be uint16_t (cce vector-loop rule).
        const uint16_t loopRow = static_cast<uint16_t>(batch);

        // Pass 1: sq = x * x (fp32, register-cast up for fp16), row stride colsAlign2VL.
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, sqReg;
            for (uint16_t r = 0; r < loopRow; r++) {
                uint32_t sreg = static_cast<uint32_t>(rSize_);
                MaskReg maskReg;
                for (uint16_t i = 0; i < repeatCount_; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    LoadAndCast(xReg, xAddr, maskReg, static_cast<uint32_t>(r * colsAlignBlock_ + i * V_LENGTH));
                    Mul(sqReg, xReg, xReg, maskReg);
                    DataCopy(sqAddr + static_cast<uint32_t>(r * colsAlign2VL_ + i * V_LENGTH), sqReg, maskReg);
                }
            }
        }

        // Batched row reduction: one FP32 square sum per row (explicit sharedTmpBuffer
        // overload; isReuseSource=true - sq is dead after the reduce while the x rows
        // stay alive in inQueueX for the division pass).
        uint32_t srcShape[2] = {static_cast<uint32_t>(batch), static_cast<uint32_t>(colsAlign2VL_)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(tmpSumLocal, sqLocal, tmpLocal, srcShape, false);

        // Pass 2: y = x / sqrt(max(rowSum, eps)) - RED LINE order: Maxs FIRST, then Sqrt.
        LocalTensor<T_X> yLocal = outQueueY_.AllocTensor<T_X>();
        __local_mem__ float* sumAddr = (__ubuf__ float*)tmpSumLocal.GetPhyAddr();
        __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> sumReg, flooredReg, denReg, xReg, yReg;
            for (uint16_t r = 0; r < loopRow; r++) {
                MaskReg maskAll = CreateMask<float, MaskPattern::ALL>();
                DataCopy<float, LoadDist::DIST_BRC_B32>(sumReg, sumAddr + static_cast<uint32_t>(r));
                Maxs(flooredReg, sumReg, eps_, maskAll); // (1) max(square_sum, eps), eps inside sqrt
                Sqrt(denReg, flooredReg, maskAll);       // (2) sqrt after the floor
                uint32_t sreg = static_cast<uint32_t>(rSize_);
                MaskReg maskReg;
                for (uint16_t i = 0; i < repeatCount_; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    LoadAndCast(xReg, xAddr, maskReg, static_cast<uint32_t>(r * colsAlignBlock_ + i * V_LENGTH));
                    Div(yReg, xReg, denReg, maskReg);
                    StoreY(yAddr, static_cast<uint32_t>(r * colsAlignBlock_ + i * V_LENGTH), yReg, maskReg);
                }
            }
        }

        inQueueX_.FreeTensor(xLocal);
        outQueueY_.EnQue(yLocal);
        CopyOut(rowIdx, batch);
    }

    __aicore__ inline void CopyIn(int64_t rowIdx, int64_t batch)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(batch),                // blockCount
            static_cast<uint32_t>(rSize_ * sizeof(T_X)), // blockLen (valid bytes)
            0,                                           // srcStride
            0,                                           // dstStride
            0                                            // rsv
        };
        // rightPadding=true -> each row is zero-padded to 32B block alignment (avoids
        // VEC_ERROR on non-aligned rSize; DESIGN §3.5(2) sanctioned sibling usage).
        DataCopyPad(xLocal, xGm_[rowIdx * rSize_], copyParams, {true, 0, 0, 0});
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void CopyOut(int64_t rowIdx, int64_t batch)
    {
        LocalTensor<T_X> yLocal = outQueueY_.DeQue<T_X>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(batch),                // blockCount
            static_cast<uint32_t>(rSize_ * sizeof(T_X)), // blockLen (valid bytes)
            0,                                           // srcStride
            0,                                           // dstStride
            0                                            // rsv
        };
        DataCopyPad(yGm_[rowIdx * rSize_], yLocal, copyParams);
        outQueueY_.FreeTensor(yLocal);
    }

private:
    TPipe pipe_;
    const L2NormalizeReductionTilingData* tiling_ = nullptr;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueX_;
    TQue<QuePosition::VECOUT, DEPTH_TWO> outQueueY_;
    TBuf<TPosition::VECCALC> sqBuf_;
    TBuf<TPosition::VECCALC> tmpSumBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;

    uint32_t coreIdx_ = 0;
    uint32_t usedCoreNum_ = 0;
    int64_t rows_ = 0;
    int64_t rSize_ = 0;
    int64_t colsAlign2VL_ = 0;
    int64_t colsAlignBlock_ = 0;
    int64_t blockFactor_ = 0;
    int64_t ubFactorN_ = 0;
    uint16_t repeatCount_ = 0;
    float eps_ = 0.0f;
};
} // namespace L2Normalize
#endif // L2_NORMALIZE_REGBASE_AR_FULL_LOAD_H
