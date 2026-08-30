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
 * \file in_training_update_v2_nhwc.h
 * \brief NHWC [N,R,C] channel-tile RegBase implementation.
 */

#ifndef IN_TRAINING_UPDATE_V2_NHWC_H
#define IN_TRAINING_UPDATE_V2_NHWC_H

#include "in_training_update_v2_common.h"

namespace INTrainingUpdateV2Ops {

template <typename T, bool HAS_AFFINE, bool HAS_RUNNING>
class INTrainingUpdateV2Nhwc : public INTrainingUpdateV2Base<T, HAS_AFFINE, HAS_RUNNING> {
    using Base = INTrainingUpdateV2Base<T, HAS_AFFINE, HAS_RUNNING>;

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum, GM_ADDR gamma, GM_ADDR beta, GM_ADDR mean,
                                GM_ADDR variance, GM_ADDR y, GM_ADDR batchMean, GM_ADDR batchVariance,
                                const INTrainingUpdateV2TilingData* tilingData, TPipe* pipe)
    {
        Base::InitCommon(x, sum, squareSum, gamma, beta, mean, variance, y, batchMean, batchVariance, tilingData, pipe);
        channelUnits_ = tilingData->c / CHANNEL_TILE + ((tilingData->c % CHANNEL_TILE != 0) ? 1 : 0);
        const int64_t blockIndex = static_cast<int64_t>(GetBlockIdx());
        const int64_t unitBlock = blockIndex / tilingData->rCores;
        rIndex_ = blockIndex % tilingData->rCores;
        if (unitBlock < tilingData->formerBlockNum) {
            unitCount_ = tilingData->formerUnits;
            unitStart_ = unitBlock * tilingData->formerUnits;
        } else {
            unitCount_ = tilingData->latterUnits;
            unitStart_ = tilingData->formerBlockNum * tilingData->formerUnits +
                         (unitBlock - tilingData->formerBlockNum) * tilingData->latterUnits;
        }
        const int64_t baseR = tilingData->r / tilingData->rCores;
        const int64_t extraR = tilingData->r % tilingData->rCores;
        rStart_ = rIndex_ * baseR + ((rIndex_ < extraR) ? rIndex_ : extraR);
        myR_ = baseR + ((rIndex_ < extraR) ? 1 : 0);
    }

    __aicore__ inline void Process()
    {
        const int64_t end = unitStart_ + unitCount_;
        for (int64_t unit = unitStart_; unit < end; ++unit) {
            const int64_t n = unit / channelUnits_;
            const int64_t channelIndex = unit % channelUnits_;
            const int64_t baseC = this->tiling_->c / channelUnits_;
            const int64_t extraC = this->tiling_->c % channelUnits_;
            const int64_t cStart = channelIndex * baseC + ((channelIndex < extraC) ? channelIndex : extraC);
            const int64_t currentC = baseC + ((channelIndex < extraC) ? 1 : 0);
            const int64_t statOffset = n * this->tiling_->c + cStart;
            const int64_t gammaOffset = n * this->tiling_->gammaBatchStride + cStart;
            const int64_t betaOffset = n * this->tiling_->betaBatchStride + cStart;
            this->PrepareStats(statOffset, gammaOffset, betaOffset, currentC);
            ProcessChannelTile(n, cStart, currentC);
            if (rIndex_ == 0) {
                this->WriteStats(statOffset, currentC);
            }
        }
    }

private:
    __aicore__ inline void ProcessChannelTile(int64_t n, int64_t cStart, int64_t currentC)
    {
        const int64_t rowBytes = currentC * static_cast<int64_t>(sizeof(T));
        const int64_t rowStrideBytes = ((rowBytes + DMA_BLOCK_BYTES - 1) / DMA_BLOCK_BYTES) * DMA_BLOCK_BYTES;
        const int64_t rowStrideElems = rowStrideBytes / static_cast<int64_t>(sizeof(T));
        for (int64_t offset = 0; offset < myR_; offset += this->tiling_->rTile) {
            const int64_t rows = (myR_ - offset < this->tiling_->rTile) ? myR_ - offset : this->tiling_->rTile;
            const int64_t gmOffset = (n * this->tiling_->r + rStart_ + offset) * this->tiling_->c + cStart;
            LocalTensor<T> xLocal = this->xQue_.template AllocTensor<T>();
            DataCopyExtParams copyIn;
            copyIn.blockCount = static_cast<uint16_t>(rows);
            copyIn.blockLen = static_cast<uint32_t>(rowBytes);
            copyIn.srcStride = (this->tiling_->c - currentC) * static_cast<int64_t>(sizeof(T));
            copyIn.dstStride = 0;
            DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad<T, PaddingMode::Normal>(xLocal, this->xGm_[gmOffset], copyIn, pad);
            this->xQue_.EnQue(xLocal);
            xLocal = this->xQue_.template DeQue<T>();

            LocalTensor<T> yLocal = this->yQue_.template AllocTensor<T>();
            ComputeRows((__ubuf__ T*)xLocal.GetPhyAddr(), (__ubuf__ T*)yLocal.GetPhyAddr(), rows, currentC,
                        rowStrideElems);
            this->yQue_.EnQue(yLocal);
            yLocal = this->yQue_.template DeQue<T>();
            DataCopyExtParams copyOut;
            copyOut.blockCount = static_cast<uint16_t>(rows);
            copyOut.blockLen = static_cast<uint32_t>(rowBytes);
            copyOut.srcStride = 0;
            copyOut.dstStride = (this->tiling_->c - currentC) * static_cast<int64_t>(sizeof(T));
            DataCopyPad<T, PaddingMode::Normal>(this->yGm_[gmOffset], yLocal, copyOut);
            this->yQue_.FreeTensor(yLocal);
            this->xQue_.FreeTensor(xLocal);
        }
    }

    __aicore__ inline void ComputeRows(__ubuf__ T* x, __ubuf__ T* y, int64_t rows, int64_t currentC,
                                       int64_t rowStrideElems)
    {
        __ubuf__ float* sum = this->BiasAddr();
        __ubuf__ float* scale = this->ScaleAddr();
        __ubuf__ float* bias = this->BiasAddr();
        const float negativeInvR = -this->tiling_->invR;
        const uint16_t rowLoops = static_cast<uint16_t>(rows);
        __VEC_SCOPE__
        {
            RegTensor<float> sumReg;
            RegTensor<float> scaleReg;
            RegTensor<float> biasReg;
            RegTensor<float> xReg;
            RegTensor<float> yReg;
            uint32_t validCount = static_cast<uint32_t>(currentC);
            MaskReg validMask = UpdateMask<float>(validCount);
            Reg::LoadAlign<float, LoadDist::DIST_NORM>(scaleReg, scale);
            if constexpr (HAS_AFFINE) {
                Reg::LoadAlign<float, LoadDist::DIST_NORM>(biasReg, bias);
            } else {
                Reg::LoadAlign<float, LoadDist::DIST_NORM>(sumReg, sum);
            }
            for (uint16_t row = 0; row < rowLoops; ++row) {
                const uint32_t offset = static_cast<uint32_t>(row * rowStrideElems);
                if constexpr (HAS_AFFINE) {
                    LoadXToFp32(x, xReg, validMask, offset);
                    Reg::Mul(yReg, xReg, scaleReg, validMask);
                    Reg::Add(yReg, yReg, biasReg, validMask);
                } else {
                    LoadXToFp32(x, yReg, validMask, offset);
                    Reg::Axpy(yReg, sumReg, negativeInvR, validMask);
                    Reg::Div(yReg, yReg, scaleReg, validMask);
                }
                StoreFp32ToY(y, yReg, validMask, offset);
            }
        }
    }

    int64_t channelUnits_ = 0;
    int64_t rIndex_ = 0;
    int64_t unitStart_ = 0;
    int64_t unitCount_ = 0;
    int64_t rStart_ = 0;
    int64_t myR_ = 0;
};

} // namespace INTrainingUpdateV2Ops

#endif // IN_TRAINING_UPDATE_V2_NHWC_H
