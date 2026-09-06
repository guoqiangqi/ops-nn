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
 * \file l2_normalize_regbase_split_d.h
 * \brief L2Normalize split-D kernel.
 *
 * Applies when the reduce axes collapse to a single innermost segment (inner == 1, runNum == 1) but D
 * exceeds UB. The row is streamed in chunks of UB_FACTOR_SPLIT_D. Pass 1 (FormerProcess) reduces each
 * chunk into a per-chunk accumulator, then reduces the accumulators to the row scalar sq. Pass 2
 * (LatterProcess) re-streams the row and writes y = x / sqrt(max(sq, eps)).
 */
#ifndef L2_NORMALIZE_REGBASE_SPLIT_D_H
#define L2_NORMALIZE_REGBASE_SPLIT_D_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_regbase_common.h"

namespace L2Normalize {
using namespace AscendC;

template <typename T_X>
class RegbaseSplitD {
public:
    __aicore__ inline RegbaseSplitD(TPipe* pipe, const L2NormalizeTilingData* tilingData)
        : Ppipe_(pipe), tiling_(tilingData)
    {}

    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y)
    {
        usedCoreNum_ = tiling_->usedCoreNum;
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        rows_ = tiling_->outer;
        cols_ = tiling_->dimLen; // D
        blockFactor_ = tiling_->blockFactor;
        blockRemainder_ = tiling_->blockRemainder;
        eps_ = tiling_->eps;
        ubFactorD_ = UB_FACTOR_SPLIT_D; // 2VL aligned chunk size
        numChunks_ = DivCeil(cols_, ubFactorD_);
        valid_ = numChunks_ <= L2N_SPLIT_D_MAX_CHUNKS;
        if (!valid_) {
            return;
        }
        GetCoreRange(blockFactor_, blockRemainder_, coreIdx, coreStart_, calcRowNum_);

        xGm_.SetGlobalBuffer((__gm__ T_X*)x + coreStart_ * cols_);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y + coreStart_ * cols_);

        Ppipe_->InitBuffer(inQueueX_, DB_NUM, ubFactorD_ * sizeof(float));
        Ppipe_->InitBuffer(outQueueY_, DB_NUM, ubFactorD_ * sizeof(float));
        Ppipe_->InitBuffer(reduceBufSq_, ubFactorD_ * sizeof(float));
        Ppipe_->InitBuffer(accumBufSq_, L2N_SPLIT_D_MAX_CHUNKS * sizeof(float));
        Ppipe_->InitBuffer(tmpSumSqBuf_, V_LENGTH * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_ || !valid_) {
            return;
        }
        for (int64_t rowIdx = 0; rowIdx < calcRowNum_; rowIdx++) {
            FormerProcess(rowIdx);
            LatterProcess(rowIdx);
        }
    }

    // Reduce the whole row into the row scalar sq (sum of x*x).
    __aicore__ inline void FormerProcess(int64_t rowIdx)
    {
        LocalTensor<float> accumSqLocal = accumBufSq_.Get<float>();
        int64_t accumAlign = AlignUp(numChunks_, static_cast<int64_t>(FLOAT_NUM_2VL));
        Duplicate(accumSqLocal, 0.0f, static_cast<int32_t>(accumAlign));

        int64_t chunkIdx = 0;
        for (int64_t colIdx = 0; colIdx < cols_; colIdx += ubFactorD_, chunkIdx++) {
            int64_t cnt = Min(ubFactorD_, cols_ - colIdx);
            ReduceChunk(rowIdx, colIdx, cnt, accumSqLocal, chunkIdx);
        }

        LocalTensor<float> tmpSumSqLocal = tmpSumSqBuf_.Get<float>();
        uint32_t accShape[2] = {1U, static_cast<uint32_t>(accumAlign)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(tmpSumSqLocal, accumSqLocal, accShape, false);
    }

    // Load one chunk, compute sum(x*x) over it, store into accum[chunkIdx].
    __aicore__ inline void ReduceChunk(int64_t rowIdx, int64_t colIdx, int64_t cnt, LocalTensor<float>& accumSqLocal,
                                       int64_t chunkIdx)
    {
        CopyIn(rowIdx, colIdx, cnt);
        LocalTensor<float> xLocal = inQueueX_.DeQue<float>();

        LocalTensor<float> reduceSqLocal = reduceBufSq_.Get<float>();
        int64_t cntAlign2VL = AlignUp(cnt, static_cast<int64_t>(FLOAT_NUM_2VL));
        Duplicate(reduceSqLocal, 0.0f, static_cast<int32_t>(cntAlign2VL));

        constexpr uint32_t oneRepeat = V_LENGTH;
        uint16_t repeatCount = static_cast<uint16_t>(DivCeil(cnt, static_cast<int64_t>(oneRepeat)));
        __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __ubuf__ float* reduceSqAddr = (__ubuf__ float*)reduceSqLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, sqReg;
            uint32_t sreg = static_cast<uint32_t>(cnt);
            MaskReg maskReg;
            for (uint16_t i = 0; i < repeatCount; i++) {
                maskReg = UpdateMask<float>(sreg);
                LoadAndCast(xReg, xAddr, maskReg, i * oneRepeat);
                Mul(sqReg, xReg, xReg, maskReg);
                StoreAlign(reduceSqAddr + static_cast<uint32_t>(i * oneRepeat), sqReg, maskReg);
            }
        }
        inQueueX_.FreeTensor(xLocal);

        LocalTensor<float> tmpSumSqLocal = tmpSumSqBuf_.Get<float>();
        uint32_t chunkShape[2] = {1U, static_cast<uint32_t>(cntAlign2VL)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(tmpSumSqLocal, reduceSqLocal, chunkShape, false);

        __ubuf__ float* chunkSumAddr = (__ubuf__ float*)tmpSumSqLocal.GetPhyAddr();
        __ubuf__ float* accumAddr = (__ubuf__ float*)accumSqLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> chunkSumReg;
            MaskReg firstElementMask = CreateMask<float, MaskPattern::VL1>();
            LoadAlign<float, LoadDist::DIST_BRC_B32>(chunkSumReg, chunkSumAddr);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(accumAddr + chunkIdx, chunkSumReg, firstElementMask);
        }
    }

    // Re-stream the row and write y = x / sqrt(max(sq, eps)).
    __aicore__ inline void LatterProcess(int64_t rowIdx)
    {
        LocalTensor<float> tmpSumSqLocal = tmpSumSqBuf_.Get<float>();
        __ubuf__ float* sqSumAddr = (__ubuf__ float*)tmpSumSqLocal.GetPhyAddr();

        for (int64_t colIdx = 0; colIdx < cols_; colIdx += ubFactorD_) {
            int64_t cnt = Min(ubFactorD_, cols_ - colIdx);
            CopyIn(rowIdx, colIdx, cnt);
            LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
            LocalTensor<float> yLocal = outQueueY_.AllocTensor<float>();

            constexpr uint32_t oneRepeat = V_LENGTH;
            uint16_t repeatCount = static_cast<uint16_t>(DivCeil(cnt, static_cast<int64_t>(oneRepeat)));
            __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
            __ubuf__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
            __VEC_SCOPE__
            {
                RegTensor<float> xReg, sqReg, nReg, yReg;
                MaskReg maskAll = CreateMask<float, MaskPattern::ALL>();
                LoadAlign<float, LoadDist::DIST_BRC_B32>(sqReg, sqSumAddr);
                SumSqToNorm(nReg, sqReg, eps_, maskAll);
                uint32_t sreg = static_cast<uint32_t>(cnt);
                MaskReg maskReg;
                for (uint16_t i = 0; i < repeatCount; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    LoadAndCast(xReg, xAddr, maskReg, i * oneRepeat);
                    Div(yReg, xReg, nReg, maskReg);
                    StoreOut<T_X>(yAddr, static_cast<uint32_t>(i * oneRepeat), yReg, maskReg);
                }
            }
            inQueueX_.FreeTensor(xLocal);
            outQueueY_.EnQue(yLocal);
            CopyOut(rowIdx, colIdx, cnt);
        }
    }

    __aicore__ inline void CopyIn(int64_t rowIdx, int64_t colIdx, int64_t cnt)
    {
        LocalTensor<T_X> local = inQueueX_.AllocTensor<T_X>();
        DataCopyExtParams copyParams{
            1,                                        // blockCount
            static_cast<uint32_t>(cnt * sizeof(T_X)), // blockLen (bytes)
            0,                                        // srcStride
            0,                                        // dstStride
            0                                         // rsv
        };
        DataCopyPad(local, xGm_[rowIdx * cols_ + colIdx], copyParams, {true, 0, 0, 0});
        inQueueX_.EnQue(local);
    }

    __aicore__ inline void CopyOut(int64_t rowIdx, int64_t colIdx, int64_t cnt)
    {
        LocalTensor<T_X> yLocal = outQueueY_.DeQue<T_X>();
        DataCopyExtParams copyParams{
            1,                                        // blockCount
            static_cast<uint32_t>(cnt * sizeof(T_X)), // blockLen (bytes)
            0,                                        // srcStride
            0,                                        // dstStride
            0                                         // rsv
        };
        DataCopyPad(yGm_[rowIdx * cols_ + colIdx], yLocal, copyParams);
        outQueueY_.FreeTensor(yLocal);
    }

private:
    TPipe* Ppipe_;
    const L2NormalizeTilingData* tiling_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueX_;
    TQue<QuePosition::VECOUT, DEPTH_TWO> outQueueY_;
    TBuf<TPosition::VECCALC> reduceBufSq_;
    TBuf<TPosition::VECCALC> accumBufSq_;
    TBuf<TPosition::VECCALC> tmpSumSqBuf_;

    uint32_t usedCoreNum_;
    int64_t rows_;
    int64_t cols_;
    int64_t blockFactor_;
    int64_t blockRemainder_;
    int64_t coreStart_;
    int64_t calcRowNum_;
    int64_t ubFactorD_;
    int64_t numChunks_;
    bool valid_;
    float eps_;
};
} // namespace L2Normalize
#endif // L2_NORMALIZE_REGBASE_SPLIT_D_H
