/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CROSS_ENTROPY_LOSS_LSE_H
#define CROSS_ENTROPY_LOSS_LSE_H

#include "cross_entropy_loss_tiling_data.h"
#include "cross_entropy_loss_ar_big_c.h"

namespace CrossEntropyLoss {
// Reuse the original max and pairwise sum reductions. The legacy instantiation is unchanged.
template <typename T, typename Id, bool WriteLogProb, bool WriteLse>
class CrossEntropyLossLseKernel : protected CrossEntropyLossBigC<T, Id, 0, 0, 0, 0> {
    using Base = CrossEntropyLossBigC<T, Id, 0, 0, 0, 0>;

public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR target, GM_ADDR loss, GM_ADDR logProb, GM_ADDR lse,
                                const CrossEntropyLossRegBaseTilingData* tiling, TPipe* pipe)
    {
        Base::Init(input, target, nullptr, loss, WriteLogProb ? logProb : input, nullptr, nullptr, nullptr, tiling,
                   pipe);
        lossOut_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(loss));
        if constexpr (WriteLse) {
            lseOut_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse));
        }
        pipe->InitBuffer(targetBuf_, 32);
        pipe->InitBuffer(resultBuf_, 64);
    }

    __aicore__ inline void Process()
    {
        if (this->blockIdx_ >= this->realCoreNum_ ||
            this->realCoreNum_ * this->tilingData_->frontCoreNSize + this->tilingData_->frontCoreNum == 0) {
            return;
        }
        auto maxUb = this->maxUb_.template Get<float>();
        auto sumUb = this->sumUb_.template Get<float>();
        auto tmpUb = this->tmpUb_.template Get<float>();
        for (int32_t i = 0; i < this->nLoopNum_; ++i) {
            const int32_t count = i == this->nLoopNum_ - 1 && this->nOnceCoreTail_ != 0 ? this->nOnceCoreTail_ :
                                                                                          this->nOnceCore_;
            const int64_t rowOffset = this->nOffsetStart_ + static_cast<int64_t>(i) * this->nOnceCore_;
            auto labels = this->targetInQueue_.template AllocTensor<Id>();
            this->DataCopyTarget(count, rowOffset, labels);
            this->targetInQueue_.EnQue(labels);
            labels = this->targetInQueue_.template DeQue<Id>();
            auto scalarEvent = static_cast<event_t>(this->pipe_->FetchEventID(HardEvent::MTE2_S));
            SetFlag<HardEvent::MTE2_S>(scalarEvent);
            WaitFlag<HardEvent::MTE2_S>(scalarEvent);
            for (int32_t j = 0; j < count; ++j) {
                CleanMaxUb(maxUb);
                this->ComputeMax(rowOffset, j, maxUb);
                this->ComputeReduceTail(rowOffset, j, maxUb, tmpUb, sumUb);
                this->ComputeReduceAfter(rowOffset, j, maxUb, tmpUb, sumUb);
                PipeBarrier<PIPE_V>();
                FinishRow(rowOffset + j, static_cast<int64_t>(labels.GetValue(j)), maxUb);
                if constexpr (WriteLogProb) {
                    WriteLogProbability(rowOffset + j, maxUb, tmpUb);
                }
            }
            this->targetInQueue_.FreeTensor(labels);
        }
    }

private:
    __aicore__ inline void FinishRow(int64_t row, int64_t label, LocalTensor<float>& maxUb)
    {
        const bool ignored = label == this->tilingData_->ignoreIndex;
        const bool valid = label >= 0 && label < this->c_;
        auto selected = targetBuf_.template Get<T>();
        if (valid && !ignored) {
            DataCopyPad(selected, this->inputGm_[row * this->c_ + label], DataCopyExtParams{1, sizeof(T), 0, 0, 0},
                        DataCopyPadExtParams<T>{false, 0, 0, 0});
            auto eventId = static_cast<event_t>(this->pipe_->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(eventId);
            WaitFlag<HardEvent::MTE2_V>(eventId);
        }
        auto cache = this->cacheUb_.template Get<float>();
        auto result = resultBuf_.template Get<float>();
        auto maxPtr = reinterpret_cast<__ubuf__ float*>(maxUb.GetPhyAddr());
        auto sumPtr = reinterpret_cast<__ubuf__ float*>(cache.GetPhyAddr()) + this->cacheStart_ * ONE_BLOCK_NUM_B32;
        auto targetPtr = reinterpret_cast<__ubuf__ T*>(selected.GetPhyAddr());
        auto resultPtr = reinterpret_cast<__ubuf__ float*>(result.GetPhyAddr());
        __VEC_SCOPE__
        {
            RegTensor<float> maximum, total, lseValue, targetValue, lossValue;
            RegTensor<T> packed;
            MaskReg one = CreateMask<float, MaskPattern::VL1>();
            AscendC::Reg::LoadAlign(maximum, maxPtr);
            AscendC::Reg::LoadAlign(total, sumPtr);
            AscendC::Reg::Log(total, total, one);
            AscendC::Reg::Add(lseValue, maximum, total, one);
            if (ignored) {
                AscendC::Reg::Duplicate(lossValue, 0.0f);
            } else if (!valid) {
                AscendC::Reg::Duplicate(lossValue, __builtin_nanf(""));
            } else {
                if constexpr (sizeof(T) == sizeof(float)) {
                    AscendC::Reg::LoadAlign(targetValue, targetPtr);
                } else {
                    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packed, targetPtr);
                    AscendC::Reg::Cast<float, T, castB16ToB32>(targetValue, packed, one);
                }
                AscendC::Reg::Sub(lossValue, lseValue, targetValue, one);
            }
            AscendC::Reg::StoreAlign(resultPtr, lossValue, one);
            if constexpr (WriteLse) {
                AscendC::Reg::StoreAlign(resultPtr + 8, lseValue, one);
            }
        }
        VToMte3();
        DataCopyPad(lossOut_[row], result, DataCopyExtParams{1, sizeof(float), 0, 0, 0});
        if constexpr (WriteLse) {
            DataCopyPad(lseOut_[row], result[8], DataCopyExtParams{1, sizeof(float), 0, 0, 0});
        }
        auto outEvent = static_cast<event_t>(this->pipe_->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(outEvent);
        WaitFlag<HardEvent::MTE3_V>(outEvent);
        auto inEvent = static_cast<event_t>(this->pipe_->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(inEvent);
        WaitFlag<HardEvent::V_MTE2>(inEvent);
    }

    __aicore__ inline void WriteLogProbability(int64_t row, LocalTensor<float>& maxUb, LocalTensor<float>& tmpUb)
    {
        auto cache = this->cacheUb_.template Get<float>();
        for (int32_t part = 0; part < this->cLoopTimes_; ++part) {
            const int32_t count = part == this->cLoopTimes_ - 1 && this->cTail_ != 0 ? this->cTail_ : this->onceC_;
            const int64_t offset = row * this->c_ + static_cast<int64_t>(part) * this->onceC_;
            auto input = this->inputQueue_.template AllocTensor<T>();
            this->DataCopyInputx(count, offset, input);
            this->inputQueue_.EnQue(input);
            input = this->inputQueue_.template DeQue<T>();
            this->ComputeSubLast(input, tmpUb, maxUb, cache, count);
            this->inputQueue_.FreeTensor(input);
            auto output = this->outQueue_.template AllocTensor<T>();
            if constexpr (sizeof(T) == sizeof(float)) {
                AscendC::Copy(output, tmpUb, count);
            } else {
                AscendC::Cast(output, tmpUb, RoundMode::CAST_RINT, count);
            }
            this->outQueue_.EnQue(output);
            output = this->outQueue_.template DeQue<T>();
            this->DataCopyOut1(count, offset, output);
            this->outQueue_.FreeTensor(output);
        }
    }

    GlobalTensor<float> lossOut_, lseOut_;
    TBuf<TPosition::VECCALC> targetBuf_, resultBuf_;
};
} // namespace CrossEntropyLoss
#endif
