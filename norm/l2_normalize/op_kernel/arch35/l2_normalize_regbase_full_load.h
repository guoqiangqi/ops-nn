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
 * \file l2_normalize_regbase_full_load.h
 * \brief L2Normalize full-load kernel.
 *
 * Applies when the reduce axes collapse to a single innermost segment (inner == 1, runNum == 1) and D
 * (= reduced length) fits UB. Each reduction group is one contiguous row of D elements; groups are
 * split across cores. One reduction per row:
 *   sq = sum(x*x)  ->  n = sqrt(max(sq, eps))  ->  y = x / n   (n broadcast back over the row)
 * x is loaded once and reused by both passes.
 */
#ifndef L2_NORMALIZE_REGBASE_FULL_LOAD_H
#define L2_NORMALIZE_REGBASE_FULL_LOAD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_regbase_common.h"

namespace L2Normalize {
using namespace AscendC;

template <typename T_X>
class RegbaseFullLoad {
public:
    __aicore__ inline RegbaseFullLoad(TPipe* pipe, const L2NormalizeTilingData* tilingData)
        : Ppipe_(pipe), tiling_(tilingData)
    {}

    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y)
    {
        uint32_t coreIdx = GetBlockIdx();
        usedCoreNum_ = tiling_->usedCoreNum;
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        cols_ = tiling_->dimLen; // D (reduced-axis length)
        rows_ = tiling_->outer;  // number of reduction groups
        blockFactor_ = tiling_->blockFactor;
        blockRemainder_ = tiling_->blockRemainder;
        eps_ = tiling_->eps;
        GetCoreRange(blockFactor_, blockRemainder_, coreIdx, coreStart_, calcRowNum_);

        colsAlignBlock_ = AlignUp(cols_, NumPerBlock<T_X>());
        colsAlign2VL_ = AlignUp(cols_, static_cast<int64_t>(FLOAT_NUM_2VL));

        ubFactor_ = UB_FACTOR_FULL_LOAD;
        ubFactorN_ = ubFactor_ / colsAlign2VL_; // rows per UB batch (>= 1, guaranteed by tiling)

        // inner == 1 -> the GM row stride is exactly cols_.
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + coreStart_ * cols_);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y + coreStart_ * cols_);

        Ppipe_->InitBuffer(inQueueX_, DB_NUM, ubFactor_ * sizeof(float));
        Ppipe_->InitBuffer(outQueueY_, DB_NUM, ubFactor_ * sizeof(float));
        Ppipe_->InitBuffer(reduceBufSq_, ubFactorN_ * colsAlign2VL_ * sizeof(float));
        Ppipe_->InitBuffer(tmpSumSqBuf_, AlignUp(ubFactorN_, static_cast<int64_t>(V_LENGTH)) * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        int64_t calcRowNumRemain = calcRowNum_;
        for (int64_t rowIdx = 0; rowIdx < calcRowNum_; rowIdx += ubFactorN_) {
            int64_t calcRowNumSub = Min(ubFactorN_, calcRowNumRemain);
            SubProcess(rowIdx, calcRowNumSub);
            calcRowNumRemain -= ubFactorN_;
        }
    }

    __aicore__ inline void SubProcess(int64_t rowIdx, int64_t calcRowNumSub)
    {
        CopyIn(rowIdx, calcRowNumSub);
        LocalTensor<float> xLocal = inQueueX_.DeQue<float>();

        LocalTensor<float> reduceSqLocal = reduceBufSq_.Get<float>();
        LocalTensor<float> tmpSumSqLocal = tmpSumSqBuf_.Get<float>();

        // Zero the reduce buffer so the masked stores below leave a clean [D, colsAlign2VL) tail
        // (correct ReduceSum for arbitrary, non-VL-aligned D).
        Duplicate(reduceSqLocal, 0.0f, static_cast<int32_t>(calcRowNumSub * colsAlign2VL_));

        uint16_t loopRow = static_cast<uint16_t>(calcRowNumSub);
        constexpr uint32_t oneRepeat = V_LENGTH;
        int64_t colsBlk = colsAlignBlock_;
        uint16_t repeatCount = static_cast<uint16_t>(DivCeil(cols_, static_cast<int64_t>(oneRepeat)));

        __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __ubuf__ float* reduceSqAddr = (__ubuf__ float*)reduceSqLocal.GetPhyAddr();
        SquareRows(xAddr, reduceSqAddr, loopRow, repeatCount, colsBlk);

        uint32_t srcShape[2] = {static_cast<uint32_t>(calcRowNumSub), static_cast<uint32_t>(colsAlign2VL_)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(tmpSumSqLocal, reduceSqLocal, srcShape, false);

        LocalTensor<float> yLocal = outQueueY_.AllocTensor<float>();
        __ubuf__ float* sqSumAddr = (__ubuf__ float*)tmpSumSqLocal.GetPhyAddr();
        __ubuf__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        NormalizeRows(xAddr, sqSumAddr, yAddr, loopRow, repeatCount, colsBlk);

        inQueueX_.FreeTensor(xLocal);
        outQueueY_.EnQue(yLocal);
        CopyOut(rowIdx, calcRowNumSub);
    }

    // Pass 1: square. Masked (ZEROING) so the last partial VL only touches valid lanes.
    __aicore__ inline void SquareRows(__ubuf__ T_X* xAddr, __ubuf__ float* reduceSqAddr, uint16_t loopRow,
                                      uint16_t repeatCount, int64_t colsBlk)
    {
        constexpr uint32_t oneRepeat = V_LENGTH;
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, sqReg;
            for (uint16_t r = 0; r < loopRow; r++) {
                uint32_t sreg = static_cast<uint32_t>(cols_);
                MaskReg maskReg;
                for (uint16_t i = 0; i < repeatCount; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    LoadAndCast(xReg, xAddr, maskReg, r * colsBlk + i * oneRepeat);
                    Mul(sqReg, xReg, xReg, maskReg);
                    StoreAlign(reduceSqAddr + static_cast<uint32_t>(r * colsAlign2VL_ + i * oneRepeat), sqReg, maskReg);
                }
            }
        }
    }

    // Pass 2: y = x / sqrt(max(sq, eps)), broadcasting the per-row scalar.
    __aicore__ inline void NormalizeRows(__ubuf__ T_X* xAddr, __ubuf__ float* sqSumAddr, __ubuf__ T_X* yAddr,
                                         uint16_t loopRow, uint16_t repeatCount, int64_t colsBlk)
    {
        constexpr uint32_t oneRepeat = V_LENGTH;
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, sqReg, nReg, yReg;
            for (uint16_t r = 0; r < loopRow; r++) {
                MaskReg maskAll = CreateMask<float, MaskPattern::ALL>();
                LoadAlign<float, LoadDist::DIST_BRC_B32>(sqReg, sqSumAddr + static_cast<uint32_t>(r));
                SumSqToNorm(nReg, sqReg, eps_, maskAll);
                uint32_t sreg = static_cast<uint32_t>(cols_);
                for (uint16_t i = 0; i < repeatCount; i++) {
                    MaskReg maskReg = UpdateMask<float>(sreg);
                    LoadAndCast(xReg, xAddr, maskReg, r * colsBlk + i * oneRepeat);
                    Div(yReg, xReg, nReg, maskReg);
                    StoreOut<T_X>(yAddr, static_cast<uint32_t>(r * colsBlk + i * oneRepeat), yReg, maskReg);
                }
            }
        }
    }

    __aicore__ inline void CopyIn(int64_t rowIdx, int64_t calcRow)
    {
        LocalTensor<T_X> local = inQueueX_.AllocTensor<T_X>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(calcRow),             // blockCount
            static_cast<uint32_t>(cols_ * sizeof(T_X)), // blockLen (bytes)
            0,                                          // srcStride
            0,                                          // dstStride
            0                                           // rsv
        };
        // rightPadding true -> pad each row to 32B block alignment with zeros (avoids VEC_ERROR on odd D).
        DataCopyPad(local, xGm_[rowIdx * cols_], copyParams, {true, 0, 0, 0});
        inQueueX_.EnQue(local);
    }

    __aicore__ inline void CopyOut(int64_t rowIdx, int64_t calcRow)
    {
        LocalTensor<T_X> yLocal = outQueueY_.DeQue<T_X>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(calcRow),             // blockCount
            static_cast<uint32_t>(cols_ * sizeof(T_X)), // blockLen (bytes)
            0,                                          // srcStride
            0,                                          // dstStride
            0                                           // rsv
        };
        DataCopyPad(yGm_[rowIdx * cols_], yLocal, copyParams);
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
    TBuf<TPosition::VECCALC> tmpSumSqBuf_;

    uint32_t usedCoreNum_;
    int64_t rows_;
    int64_t cols_;
    int64_t colsAlignBlock_;
    int64_t colsAlign2VL_;
    int64_t blockFactor_;
    int64_t blockRemainder_;
    int64_t coreStart_;
    int64_t calcRowNum_;
    int64_t ubFactor_;
    int64_t ubFactorN_;
    float eps_;
};
} // namespace L2Normalize
#endif // L2_NORMALIZE_REGBASE_FULL_LOAD_H
