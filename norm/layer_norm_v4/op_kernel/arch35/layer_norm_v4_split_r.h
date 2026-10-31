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

#include "layer_norm_v4_welford_base.h"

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
        this->pipe_->InitBuffer(partialOut_, 1, PARTIAL_FLOATS * sizeof(float));
        this->pipe_->InitBuffer(partialIn_, 1, this->td_->splitR * PARTIAL_FLOATS * sizeof(float));
        this->InitCommon(gamma, beta);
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
        for (int64_t i = 0; i < PARTIAL_FLOATS; ++i) {
            partial.SetValue(i, 0.0f);
        }
        partial.SetValue(0, this->meanTensor.GetValue(0));
        // Finalize produces population variance; the workspace protocol stores M2.
        partial.SetValue(1, this->varianceTensor.GetValue(0) * static_cast<float>(segmentCount_));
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
        auto mte3ToS = this->pipe_->FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::MTE3_S>(mte3ToS);
        WaitFlag<HardEvent::MTE3_S>(mte3ToS);
        partialOut_.FreeTensor(partial);
        SyncAll();

        auto all = partialIn_.template AllocTensor<float>();
        DataCopyExtParams allCopyParams;
        allCopyParams.blockCount = 1;
        allCopyParams.blockLen = static_cast<uint32_t>(this->td_->splitR * PARTIAL_FLOATS * sizeof(float));
        allCopyParams.srcStride = 0;
        allCopyParams.dstStride = 0;
        DataCopyPadExtParams<float> allPadParams{false, 0, 0, 0};
        DataCopyPad(all, partialGm_[row_ * this->td_->splitR * PARTIAL_FLOATS], allCopyParams, allPadParams);
        auto mte2ToS = this->pipe_->FetchEventID(HardEvent::MTE2_S);
        SetFlag<HardEvent::MTE2_S>(mte2ToS);
        WaitFlag<HardEvent::MTE2_S>(mte2ToS);
        // Repack the existing mean/M2 records for the SDK counts overload.
        // Its reduction length is 32B aligned; padded entries contribute zero.
        uint32_t mergeLength = (this->td_->splitR + PARTIAL_FLOATS - 1) / PARTIAL_FLOATS * PARTIAL_FLOATS;
        // Normalize produces rstd after this merge, so its buffer is free for counts.
        auto counts = this->rstdTensor.template ReinterpretCast<int32_t>();
        for (uint32_t i = 0; i < this->td_->splitR; ++i) {
            this->mean_.SetValue(i, all.GetValue(i * PARTIAL_FLOATS));
            this->variance_.SetValue(i, all.GetValue(i * PARTIAL_FLOATS + 1));
            counts.SetValue(i, static_cast<int32_t>(SegmentCount(i)));
        }
        for (uint32_t i = this->td_->splitR; i < mergeLength; ++i) {
            this->mean_.SetValue(i, all.GetValue(0));
            this->variance_.SetValue(i, 0.0f);
            counts.SetValue(i, 0);
        }
        partialIn_.FreeTensor(all);
        auto sToV = this->pipe_->FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(sToV);
        WaitFlag<HardEvent::S_V>(sToV);
        WelfordFinalizePara mergePara = {1,
                                         mergeLength,
                                         1,
                                         mergeLength,
                                         1,
                                         0,
                                         1.0f / static_cast<float>(mergeLength),
                                         1.0f / static_cast<float>(this->td_->N)};
        WelfordFinalize<false>(this->meanTensor, this->varianceTensor, this->mean_, this->variance_, counts,
                               this->shared_, mergePara);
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
    int64_t row_ = 0;
    int64_t split_ = 0;
    int64_t segmentStart_ = 0;
    int64_t segmentCount_ = 0;
    GlobalTensor<float> partialGm_;
    TQue<QuePosition::VECOUT, 1> partialOut_;
    TQue<QuePosition::VECIN, 1> partialIn_;
};

} // namespace LayerNormV4

#endif // LAYER_NORM_V4_SPLIT_R_H
