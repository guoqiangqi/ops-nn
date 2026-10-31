/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file layer_norm_v4_split_r.h
 * \brief
 */
#ifndef LAYER_NORM_V4_SPLIT_R_H
#define LAYER_NORM_V4_SPLIT_R_H

#include "layer_norm_v4_split_r_common.h"

namespace LayerNormV4 {
template <typename T, typename U, typename M>
class LayerNormV4RegbaseSplitR : public LayerNormV4WelfordBase<T, U, M, LayerNormV4TilingDataSplitR> {
    using Base = LayerNormV4WelfordBase<T, U, M, LayerNormV4TilingDataSplitR>;

public:
    __aicore__ inline LayerNormV4RegbaseSplitR(const LayerNormV4TilingDataSplitR* tilingData, TPipe* pipeIn)
        : Base(tilingData, pipeIn)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
                                GM_ADDR workspace)
    {
        row_ = GetBlockIdx() / this->td_->splitR;
        split_ = GetBlockIdx() % this->td_->splitR;
        segmentStart_ = SegmentStart(split_);
        segmentCount_ = SegmentCount(split_);
        this->xGm.SetGlobalBuffer((__gm__ T*)x + row_ * this->td_->N + segmentStart_, segmentCount_);
        this->yGm.SetGlobalBuffer((__gm__ T*)y + row_ * this->td_->N + segmentStart_, segmentCount_);
        this->meanGm.SetGlobalBuffer((__gm__ M*)mean + row_, 1);
        this->rstdGm.SetGlobalBuffer((__gm__ M*)rstd + row_, 1);
        partialGm_.SetGlobalBuffer((__gm__ float*)workspace);
        partialPlaneSize_ = this->td_->M * this->td_->splitR * PARTIAL_FLOATS;
        this->pipe_->InitBuffer(partialOut_, 1, 2 * PARTIAL_FLOATS * sizeof(float));
        this->pipe_->InitBuffer(partialIn_, 1, 2 * this->td_->splitR * VECTOR_FLOATS * sizeof(float));
        this->pipe_->InitBuffer(mergeTemp_, this->td_->splitR * VECTOR_FLOATS * sizeof(float));
        this->pipe_->InitBuffer(countBuffer_, VECTOR_FLOATS * sizeof(float));
        this->InitCommon(gamma, beta);
        InitFinalizeParams();
    }

    __aicore__ inline void Process()
    {
        this->ResetCache();
        this->mean_ = this->welfordTempBuffer.template Get<float>();
        this->variance_ = this->mean_[this->td_->tileLength];
        this->varianceTensor = this->variance_[this->td_->tileLength];
        this->shared_ = this->apiTempBuffer.template Get<uint8_t>();
        this->WelfordInitialize(this->mean_, this->variance_, this->td_->tileLength);
        int64_t loops = segmentCount_ / this->td_->tileLength;
        int64_t tail = segmentCount_ % this->td_->tileLength;
        for (int64_t i = 0; i < loops; ++i) {
            this->ProcessWelfordUpdate(i * this->td_->tileLength, this->td_->tileLength);
        }
        if (tail > 0) {
            this->ProcessWelfordUpdate(loops * this->td_->tileLength, tail);
        }
        WelfordFinalizePara para;
        para.rnLength = this->welfordCount;
        para.abLength = this->td_->tileLength;
        para.headCount = this->welfordCount;
        para.headCountLength = tail;
        para.tailCount = this->welfordCount - (tail > 0);
        para.tailCountLength = this->td_->tileLength - tail;
        para.abRec = 1.0f / static_cast<float>(this->td_->tileLength);
        para.rRec = 1.0f / static_cast<float>(segmentCount_);
        WelfordFinalize<true>(this->meanTensor, this->varianceTensor, this->mean_, this->variance_, this->shared_,
                              para);

        auto vToS = this->pipe_->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(vToS);
        WaitFlag<HardEvent::V_S>(vToS);
        auto partial = partialOut_.template AllocTensor<float>();
        for (int64_t i = 0; i < 2 * PARTIAL_FLOATS; ++i) {
            partial.SetValue(i, 0.0f);
        }
        partial.SetValue(0, this->meanTensor.GetValue(0));
        // BatchNormV3 LastFinalizeVF consumes population variance, not M2.
        partial.SetValue(PARTIAL_FLOATS, this->varianceTensor.GetValue(0));
        auto sToMte3 = this->pipe_->FetchEventID(HardEvent::S_MTE3);
        SetFlag<HardEvent::S_MTE3>(sToMte3);
        WaitFlag<HardEvent::S_MTE3>(sToMte3);
        // GM-participating copies on A5/A6 must use DataCopyPad with explicit
        // byte lengths; the count form rounds to 32B and is forbidden here.
        DataCopyExtParams partialCopyParams;
        partialCopyParams.blockCount = 1;
        partialCopyParams.blockLen = static_cast<uint32_t>(PARTIAL_FLOATS * sizeof(float));
        partialCopyParams.srcStride = 0;
        partialCopyParams.dstStride = 0;
        DataCopyPad(partialGm_[GetBlockIdx() * PARTIAL_FLOATS], partial, partialCopyParams);
        DataCopyPad(partialGm_[partialPlaneSize_ + GetBlockIdx() * PARTIAL_FLOATS], partial[PARTIAL_FLOATS],
                    partialCopyParams);
        auto mte3ToS = this->pipe_->FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::MTE3_S>(mte3ToS);
        WaitFlag<HardEvent::MTE3_S>(mte3ToS);
        partialOut_.FreeTensor(partial);
        SyncAll();

        auto all = partialIn_.template AllocTensor<float>();
        auto allVariance = all[this->td_->splitR * VECTOR_FLOATS];
        DataCopyExtParams allCopyParams;
        allCopyParams.blockCount = static_cast<uint16_t>(this->td_->splitR);
        allCopyParams.blockLen = static_cast<uint32_t>(PARTIAL_FLOATS * sizeof(float));
        allCopyParams.srcStride = 0;
        // GM records are 32B; UB rows use a complete vector. For GM -> UB,
        // dstStride is measured in 32B blocks, while blockLen is in bytes.
        allCopyParams.dstStride = (VECTOR_FLOATS - PARTIAL_FLOATS) * sizeof(float) / BLOCK_SIZE;
        DataCopyPadExtParams<float> allPadParams{false, 0, 0, 0};
        int64_t rowOffset = row_ * this->td_->splitR * PARTIAL_FLOATS;
        DataCopyPad(all, partialGm_[rowOffset], allCopyParams, allPadParams);
        DataCopyPad(allVariance, partialGm_[partialPlaneSize_ + rowOffset], allCopyParams, allPadParams);
        partialIn_.EnQue(all);
        all = partialIn_.template DeQue<float>();
        allVariance = all[this->td_->splitR * VECTOR_FLOATS];
        auto count = countBuffer_.template Get<float>();
        auto tmp = mergeTemp_.template Get<float>();
        auto sToV = this->pipe_->FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(sToV);
        WaitFlag<HardEvent::S_V>(sToV);
        SplitR::LastFinalizeVF<true>(this->meanTensor, this->varianceTensor, all, allVariance, count, tmp,
                                     VECTOR_FLOATS, VECTOR_FLOATS, 1, this->td_->splitR, binaryAddQuotient_,
                                     binaryAddK_, binaryAddLast_, nFactor_, nCorrection_);
        partialIn_.FreeTensor(all);
        for (int64_t offset = 0; offset < segmentCount_; offset += this->td_->tileLength) {
            int64_t length = segmentCount_ - offset;
            length = length < this->td_->tileLength ? length : this->td_->tileLength;
            this->ProcessNormalize(offset, segmentStart_ + offset, length);
        }
        if (split_ == 0) {
            this->cacheCount = 1;
            this->paramAddr = 0;
            this->RefreshCache();
        } else {
            this->outQueueMean.FreeTensor(this->meanTensor);
            this->outQueueRstd.FreeTensor(this->rstdTensor);
        }
    }

private:
    __aicore__ inline void InitFinalizeParams()
    {
        auto count = countBuffer_.template Get<float>();
        for (int64_t i = 0; i < this->td_->splitR; ++i) {
            count.SetValue(i, static_cast<float>(SegmentCount(i)));
        }
        // Same quotient and four-way grouping as BatchNormV3 SplitR tiling.
        while (binaryAddQuotient_ * 2 <= this->td_->splitR) {
            binaryAddQuotient_ *= 2;
        }
        uint16_t current = 1;
        while (current < binaryAddQuotient_) {
            ++binaryAddK_;
            current *= 4;
        }
        if (current == binaryAddQuotient_ * 2) {
            --binaryAddK_;
            binaryAddLast_ = 1;
        }
        // BatchNormV3FindCofFactor: round N up to a power of two. Retain its
        // power-of-two scaling before BinaryAddVF and N correction afterward.
        uint32_t nPowerOfTwo = static_cast<uint32_t>(this->td_->N) - 1;
        nPowerOfTwo |= nPowerOfTwo >> 1;
        nPowerOfTwo |= nPowerOfTwo >> 2;
        nPowerOfTwo |= nPowerOfTwo >> 4;
        nPowerOfTwo |= nPowerOfTwo >> 8;
        nPowerOfTwo |= nPowerOfTwo >> 16;
        ++nPowerOfTwo;
        nFactor_ = 1.0f / static_cast<float>(nPowerOfTwo);
        nCorrection_ = static_cast<float>(nPowerOfTwo) / static_cast<float>(this->td_->N);
    }

    __aicore__ inline int64_t SegmentStart(int64_t split) const
    {
        int64_t units = (this->td_->N + SPLIT_ALIGNMENT - 1) / SPLIT_ALIGNMENT;
        int64_t quotient = units / this->td_->splitR;
        int64_t remainder = units % this->td_->splitR;
        return (split * quotient + (split < remainder ? split : remainder)) * SPLIT_ALIGNMENT;
    }

    __aicore__ inline int64_t SegmentCount(int64_t split) const
    {
        int64_t end = SegmentStart(split + 1);
        end = end < this->td_->N ? end : this->td_->N;
        return end - SegmentStart(split);
    }

    static constexpr int64_t SPLIT_ALIGNMENT = 16;
    static constexpr int64_t PARTIAL_FLOATS = 8;
    static constexpr uint32_t VECTOR_FLOATS = LayerNormV4Regbase::GetVRegSize() / sizeof(float);
    int64_t row_ = 0;
    int64_t split_ = 0;
    int64_t segmentStart_ = 0;
    int64_t segmentCount_ = 0;
    int64_t partialPlaneSize_ = 0;
    uint16_t binaryAddQuotient_ = 1;
    uint16_t binaryAddK_ = 0;
    uint16_t binaryAddLast_ = 0;
    float nFactor_ = 1.0f;
    float nCorrection_ = 1.0f;
    GlobalTensor<float> partialGm_;
    TBuf<QuePosition::VECCALC> mergeTemp_;
    TBuf<QuePosition::VECCALC> countBuffer_;
    TQue<QuePosition::VECOUT, 1> partialOut_;
    TQue<QuePosition::VECIN, 1> partialIn_;
};

} // namespace LayerNormV4

#endif // LAYER_NORM_V4_SPLIT_R_H
