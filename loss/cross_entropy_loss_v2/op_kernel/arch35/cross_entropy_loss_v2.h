/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CROSS_ENTROPY_LOSS_V2_H
#define CROSS_ENTROPY_LOSS_V2_H
#include "kernel_operator.h"
// Expose the original full-load header's unqualified Reg operation to both compilers.
namespace CrossEntropyLoss {
using AscendC::Reg::StoreAlign;
}
#if __has_include("../../cross_entropy_loss/arch35/cross_entropy_loss_ar_big_c.h")
#include "../../cross_entropy_loss/arch35/cross_entropy_loss_tiling_data.h"
#include "../../cross_entropy_loss/arch35/cross_entropy_loss_ar_big_c.h"
#include "../../cross_entropy_loss/arch35/cross_entropy_loss_full_load.h"
#else
#include "../../../cross_entropy_loss/op_kernel/arch35/cross_entropy_loss_tiling_data.h"
#include "../../../cross_entropy_loss/op_kernel/arch35/cross_entropy_loss_ar_big_c.h"
#include "../../../cross_entropy_loss/op_kernel/arch35/cross_entropy_loss_full_load.h"
#endif
namespace CrossEntropyLoss {
// Large-C path reuses the original maximum and binary-tree sum, with the SAME tiling.
// Only the target log-probability is formed, preserving (x-max)-log(sum) evaluation order.
template <typename T, typename Id>
class CrossEntropyLossV2BigC : protected CrossEntropyLossBigC<T, Id, 0, 0, 0, 0> {
    using Base = CrossEntropyLossBigC<T, Id, 0, 0, 0, 0>;

public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR target, GM_ADDR loss, GM_ADDR lse,
                                const CrossEntropyLossRegBaseTilingData* data, TPipe* pipe)
    {
        Base::Init(input, target, nullptr, loss, nullptr, nullptr, nullptr, nullptr, data, pipe);
        loss_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(loss));
        lse_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse));
    }
    __aicore__ inline void Process()
    {
        if (this->blockIdx_ >= this->realCoreNum_)
            return;
        auto max = this->maxUb_.template Get<float>();
        auto sum = this->sumUb_.template Get<float>();
        auto tmp = this->tmpUb_.template Get<float>();
        for (int32_t i = 0; i < this->nLoopNum_; ++i) {
            int32_t count = i == this->nLoopNum_ - 1 && this->nOnceCoreTail_ != 0 ? this->nOnceCoreTail_ :
                                                                                    this->nOnceCore_;
            const int64_t row = this->nOffsetStart_ + static_cast<int64_t>(i) * this->nOnceCore_;
            auto labels = this->targetInQueue_.template AllocTensor<Id>();
            this->DataCopyTarget(count, row, labels);
            this->targetInQueue_.EnQue(labels);
            labels = this->targetInQueue_.template DeQue<Id>();
            for (int32_t j = 0; j < count; ++j) {
                CleanMaxUb(max);
                this->ComputeMax(row, j, max);
                this->ComputeReduceTail(row, j, max, tmp, sum);
                this->ComputeReduceAfter(row, j, max, tmp, sum);
                VToS();
                FinishRow(row + j, static_cast<int64_t>(labels.GetValue(j)), max, sum, tmp);
            }
            this->targetInQueue_.FreeTensor(labels);
        }
    }

private:
    __aicore__ inline void FinishRow(int64_t row, int64_t label, LocalTensor<float>& max, LocalTensor<float>& sum,
                                     LocalTensor<float>& tmp)
    {
        auto cache = this->cacheUb_.template Get<float>();
        auto selected = this->inputQueue_.template AllocTensor<T>();
        const bool ignored = label == this->tilingData_->ignoreIndex;
        const bool valid = label >= 0 && label < this->c_;
        if (valid && !ignored) {
            DataCopyPad(selected, this->inputGm_[row * this->c_ + label], DataCopyExtParams{1, sizeof(T), 0, 0, 0},
                        DataCopyPadExtParams<T>{false, 0, 0, 0});
            this->inputQueue_.EnQue(selected);
            selected = this->inputQueue_.template DeQue<T>();
            this->ComputeSubLast(selected, tmp, max, cache, 1);
            AscendC::Muls(tmp, tmp, -1.0f, 1);
        } else {
            AscendC::Duplicate(tmp, ignored ? 0.0f : __builtin_nanf(""), 1);
        }
        this->inputQueue_.FreeTensor(selected);
        LocalTensor<T> output;
        if constexpr (sizeof(T) == 2) {
            output = this->outQueue_.template AllocTensor<T>();
            AscendC::Cast(output, tmp, RoundMode::CAST_RINT, 1);
            this->outQueue_.EnQue(output);
            output = this->outQueue_.template DeQue<T>();
        } else {
            output = tmp.template ReinterpretCast<T>();
        }
        PipeBarrier<PIPE_V>();
        AscendC::Ln(sum, cache[this->cacheStart_ * ONE_BLOCK_NUM_B32], 1);
        AscendC::Add(sum, max, sum, 1);
        VToMte3();
        DataCopyPad(loss_[row], output, DataCopyExtParams{1, sizeof(T), 0, 0, 0});
        DataCopyPad(lse_[row], sum, DataCopyExtParams{1, sizeof(float), 0, 0, 0});
        auto event = static_cast<event_t>(this->pipe_->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(event);
        WaitFlag<HardEvent::MTE3_V>(event);
        if constexpr (sizeof(T) == 2) {
            this->outQueue_.FreeTensor(output);
        }
    }
    GlobalTensor<T> loss_;
    GlobalTensor<float> lse_;
};
// Full-row path shares all original reduction and pointwise routines. Its row log-probabilities
// remain bounded UB scratch; no [N,C] tensor is allocated or written in global memory.
template <typename T, typename Id>
class CrossEntropyLossV2Full : protected CrossEntropyLossFullLoad<T, Id, 0, 0, 0, 0> {
    using Base = CrossEntropyLossFullLoad<T, Id, 0, 0, 0, 0>;

public:
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR target, GM_ADDR loss, GM_ADDR lse,
                                const CrossEntropyLossRegBaseTilingData* data, TPipe* pipe)
    {
        Base::Init(input, target, nullptr, loss, nullptr, nullptr, nullptr, nullptr, data, pipe);
        loss_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(loss));
        lse_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lse));
    }
    __aicore__ inline void Process()
    {
        auto t = this->tilingData_;
        if (this->blockIdx_ >= t->realCoreNum)
            return;
        const bool front = this->blockIdx_ < t->frontCoreNum;
        const int64_t start = front ? (t->frontCoreNSize + 1) * this->blockIdx_ :
                                      t->frontCoreNSize * this->blockIdx_ + t->frontCoreNum;
        const int64_t loops = front ? t->nLoopTimesB : t->nLoopTimesT;
        const int64_t tail = front ? t->nTailNumB : t->nTailNumT;
        for (int64_t i = 0; i < loops; ++i)
            Compute(t->onceNSize, start + i * t->onceNSize);
        if (tail > 0)
            Compute(tail, start + loops * t->onceNSize);
    }

private:
    __aicore__ inline void Compute(int32_t rows, int64_t offset)
    {
        const auto t = this->tilingData_;
        this->CopyInInput(rows, offset * t->C);
        auto input = this->inputQueue_.template DeQue<T>();
        auto max = this->maxUb_.template Get<float>();
        auto sum = this->sumUb_.template Get<float>();
        auto sub = this->subUb_.template Get<float>();
        auto temp = this->tempUb_.template Get<float>();
        this->VfReduceMax(rows, t->C, t->cOnceNum, max, input);
        this->VfSubExp(rows, t->C, t->cOnceNum, max, input, sub, temp);
        uint32_t shape[2] = {static_cast<uint32_t>(rows), static_cast<uint32_t>(t->cOnceNum)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(sum, temp, shape, false);
        this->VfComputeLogSub(rows, t->C, t->cOnceNum, sum, sub, temp);
        this->inputQueue_.FreeTensor(input);
        this->CopyInTarget(rows, offset);
        auto labels = this->targetInQueue_.template DeQue<Id>();
        auto loss = this->lossOutUb_.template Get<float>();
        auto scratch = this->smoothLossUb_.template Get<float>();
        auto weight = this->weightYnUb_.template Get<float>();
        // Scalar gather uses the same FP32 log-probability as the original vector gather.
        // Check ignored/invalid labels before indexing, including 64-bit labels.
        this->VToS();
        for (int32_t i = 0; i < rows; ++i) {
            const int64_t label = static_cast<int64_t>(labels.GetValue(i));
            const float value = label == t->ignoreIndex    ? 0.0f :
                                label < 0 || label >= t->C ? __builtin_nanf("") :
                                                             temp.GetValue(i * t->cOnceNum + label);
            loss.SetValue(i, value);
        }
        this->SToV();
        this->targetInQueue_.FreeTensor(labels);
        this->VfComputeLossOut(rows, t->C, t->cOnceNum, loss, weight);
        this->VfComputeNone(rows, loss, scratch);
        LocalTensor<T> output;
        if constexpr (sizeof(T) == 2) {
            output = this->lossQueue_.template AllocTensor<T>();
            AscendC::Cast(output, loss, RoundMode::CAST_RINT, rows);
            this->lossQueue_.EnQue(output);
            output = this->lossQueue_.template DeQue<T>();
        } else {
            output = loss.template ReinterpretCast<T>();
        }
        AscendC::Ln(sum, sum, rows);
        AscendC::Add(max, max, sum, rows);
        this->VToMTE3();
        DataCopyPad(loss_[offset], output, DataCopyExtParams{1, static_cast<uint32_t>(rows * sizeof(T)), 0, 0, 0});
        DataCopyPad(lse_[offset], max, DataCopyExtParams{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
        auto event = static_cast<event_t>(this->pipe_->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(event);
        WaitFlag<HardEvent::MTE3_V>(event);
        if constexpr (sizeof(T) == 2) {
            this->lossQueue_.FreeTensor(output);
        }
    }
    GlobalTensor<T> loss_;
    GlobalTensor<float> lse_;
};
} // namespace CrossEntropyLoss
#endif
