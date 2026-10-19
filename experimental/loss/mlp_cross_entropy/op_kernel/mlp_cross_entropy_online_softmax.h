/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _MLP_CROSS_ENTROPY_OS_H_
#define _MLP_CROSS_ENTROPY_OS_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/mlp_chunk_output_layer_utils.h"

using namespace mlp_utils;

template <typename T>
class CrossEntropyOnlineCompute {
public:
    __aicore__ CrossEntropyOnlineCompute() {};
    __aicore__ inline void Init(GM_ADDR logits, GM_ADDR target, GM_ADDR loss, GM_ADDR grad, GM_ADDR workspace,
                                const MlpCrossEntropyTilingData& tiling, AscendC::TPipe* pipe)
    {
        this->pipe_ = pipe;
        this->tiling_ = tiling;

        // logits.shape = (chunk_num, bs, vocab_split_num), logits.stride() = (bs * vocab_split_num, vocab_split_num, 1)
        this->logitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(logits));
        // target.shape = (bs,)
        this->targetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(target));
        this->lossGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(loss));
        // grad.shape = (chunk_num, bs, vocab_split_size)
        this->gradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(grad));

        // Number of element for reduce operation in one loop
        this->redCount_ = tiling_.redCountPerLoop;
        this->redTailCount_ = tiling_.redCountTailLoop;
        this->innerLoop_ = tiling_.innerLoop;
        this->outerLoop_ = tiling_.outerLoop;
        this->vocabSize_ = outerLoop_ * tiling_.vocabSplitSize;

        // Init TQue
        pipe_->InitBuffer(this->logitsInQ_, 1, redCount_ * sizeof(T));
        pipe_->InitBuffer(this->logitsOutQ_, 1, redCount_ * sizeof(T));

        // Tbuf used by reduceSum and reduceMax
        pipe_->InitBuffer(this->workLocalBuf_, tiling_.redTmpSize);
        // cast bfloat16->float, reduceMax and reduceSum only support fp16 and fp32
        pipe_->InitBuffer(this->castBuf_, redCount_ * sizeof(float));

        // Init tmp buffer
        pipe_->InitBuffer(this->maxBuf_, 32U);     // current max value
        pipe_->InitBuffer(this->maxLastBuf_, 32U); // last max value
        pipe_->InitBuffer(this->sumBuf_, 32U);     // current sumexp value
        pipe_->InitBuffer(this->sumLastBuf_, 32U); // last sumexp value
        pipe_->InitBuffer(this->simpleSoftmaxBuf_,
                          round_up(tiling_.softmaxWorkspaceSize, 32U)); // used by softmax worklocal
        pipe_->InitBuffer(this->lossBuf_, 32U);                         // used by loss
    }

    __aicore__ inline void Process()
    {
        int32_t core_idx = AscendC::GetBlockIdx();
        int32_t core_num = AscendC::GetBlockNum();

        // 2-pass Online Softmax
        for (int bs_id = core_idx; bs_id < tiling_.bsSize; bs_id += core_num) {
            uint32_t vocab_index = this->targetGm_.GetValue(bs_id);
            vocab_index = vocab_index >= 0 ? vocab_index : (vocabSize_ + vocab_index);
            // Init reduce dimension max and sumexp value
            this->ValueInit();

            // 1-phase : Get max and sumexp value
            // Loop chunk_num dimension
            for (int outer_id = 0; outer_id < outerLoop_; ++outer_id) {
                // Loop vocab_split_num dimension
                for (int inner_id = 0; inner_id < innerLoop_; ++inner_id) {
                    uint32_t count = (inner_id == innerLoop_ - 1) ? redTailCount_ : redCount_;
                    this->CopyIn(bs_id, outer_id, inner_id, count);
                    this->UpdateMaxAndSumExpValue(inner_id, count);
                }
            }

            // 2-phase : Calculate softmax and save grad output
            for (int outer_id = 0; outer_id < outerLoop_; ++outer_id) {
                // Loop vocab_split_num dimension
                for (int inner_id = 0; inner_id < innerLoop_; ++inner_id) {
                    uint32_t count = (inner_id == innerLoop_ - 1) ? redTailCount_ : redCount_;
                    this->CopyIn(bs_id, outer_id, inner_id, count);
                    this->UpdateSoftMaxLogits(bs_id, outer_id, inner_id, vocab_index, count);
                    this->SaveGrad(bs_id, outer_id, inner_id, count);
                }
            }
        }
    }

private:
    __aicore__ inline void ValueInit()
    {
        const float VAL_MAX = FLOAT_MAX;
        AscendC::LocalTensor<float> maxLocal = maxLastBuf_.Get<float>();
        AscendC::LocalTensor<float> sumLocal = sumLastBuf_.Get<float>();

        uint32_t localSize = maxLocal.GetSize();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(maxLocal, -VAL_MAX, localSize);
        AscendC::Duplicate(sumLocal, static_cast<float>(0), localSize);
    }

    __aicore__ inline void CopyIn(int32_t bs_idx, int32_t outer_idx, int32_t inner_idx, uint32_t copy_count)
    {
        AscendC::LocalTensor<T> logitsLocal = logitsInQ_.AllocTensor<T>();
        uint32_t outer_offset = tiling_.bsSize * tiling_.vocabSplitSize * outer_idx;
        uint32_t inner_offset = bs_idx * tiling_.vocabSplitSize + inner_idx * redCount_;
        uint32_t offset = outer_offset + inner_offset;
        AscendC::GlobalTensor<T> copyTensor;
        copyTensor.SetGlobalBuffer(logitsGm_.GetPhyAddr(offset));
        DataCopyG2U(/*dst=*/logitsLocal, /*src=*/copyTensor, copy_count);
        logitsInQ_.EnQue<T>(logitsLocal);
    }

    /**
     * Online softmax, update max and sumexp
     * Update m_new : m_new = max(m_last, reduceMax(x_i)) -> m_last
     * Update sumExp : sumExp = sumExp_pre + sumExp_post = sumExp_last * expScale + reduceSum(exp(x_i - m_new)) ->
     * sumExp_last
     */
    __aicore__ inline void UpdateMaxAndSumExpValue(uint32_t inner_id, uint32_t count)
    {
        AscendC::LocalTensor<T> logits = logitsInQ_.DeQue<T>();
        // Cast bf16 -> fp32
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            this->redTensor_ = castBuf_.Get<float>();
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(redTensor_, logits, AscendC::RoundMode::CAST_NONE, count);
        } else {
            this->redTensor_ = logits;
        }

        // Get current loop max value
        AscendC::LocalTensor<float> maxValueTensor = maxBuf_.Get<float>();
        AscendC::LocalTensor<float> workLocal = workLocalBuf_.Get<float>();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax<float>(maxValueTensor, redTensor_, workLocal, /*count=*/count, /*calIndex=*/false);
        float red_max = maxValueTensor.GetValue(0);

        // Get current max value, m_new = max(m_last, red_max)
        AscendC::LocalTensor<float> lastMaxValueTensor = maxLastBuf_.Get<float>();
        float m_last = lastMaxValueTensor.GetValue(0);
        float m_new = m_last > red_max ? m_last : red_max;
        // Update m_last = m_new
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(lastMaxValueTensor, m_new, lastMaxValueTensor.GetSize());

        // Get expScale = exp(m_last - m_new)
        float subMax = m_last - m_new;
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(maxValueTensor, subMax, maxValueTensor.GetSize()); // reuse max value buffer
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(maxValueTensor, maxValueTensor, maxValueTensor.GetSize());
        float expScale = maxValueTensor.GetValue(0);

        // Get sumExp_pre = sumExpLast * expScale
        AscendC::LocalTensor<float> sumExpLastTensor = sumLastBuf_.Get<float>();
        float sumExpLast = sumExpLastTensor.GetValue(0);
        float sumExpPre = sumExpLast * expScale;

        // Get sumExp_post = ReduceSum(e^(x_i - m_new))
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(redTensor_, redTensor_, -m_new, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(redTensor_, redTensor_, count);
        AscendC::LocalTensor<float> sumExpTensor = sumBuf_.Get<float>();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceSum<float>(sumExpTensor, redTensor_, workLocal, count);
        PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);
        float sumExpPost = sumExpTensor.GetValue(0);

        // Get sumExp
        float sumExp = sumExpPre + sumExpPost;
        // Update sumExp -> sumExpLast
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(sumExpLastTensor, sumExp, sumExpLastTensor.GetSize());

        logitsInQ_.FreeTensor(logits);
    }

    __aicore__ inline void UpdateSoftMaxLogits(uint32_t bs_idx, uint32_t outer_idx, uint32_t inner_idx,
                                               uint32_t target_idx, uint32_t count)
    {
        uint32_t range_begin = outer_idx * tiling_.vocabSplitSize + inner_idx * redCount_;
        uint32_t range_end = range_begin + count - 1;
        AscendC::LocalTensor<float> maxValueTensor = maxLastBuf_.Get<float>();
        AscendC::LocalTensor<float> sumValueTensor = sumLastBuf_.Get<float>();

        AscendC::LocalTensor<T> logitsIn = logitsInQ_.DeQue<T>();
        AscendC::LocalTensor<T> logitsOut = logitsOutQ_.AllocTensor<T>();
        AscendC::LocalTensor<uint8_t> sharedTmpBuffer = simpleSoftmaxBuf_.Get<uint8_t>();
        AscendC::SoftMaxShapeInfo srcShape = {1, count, 1, count};

        AscendC::LocalTensor<float> softmaxInTensor;
        AscendC::LocalTensor<float> softmaxOutTensor;
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            softmaxInTensor = castBuf_.Get<float>();
            softmaxOutTensor = softmaxInTensor;
            // bf16 -> fp32
            AscendC::Cast(softmaxInTensor, logitsIn, AscendC::RoundMode::CAST_NONE, count);
        } else {
            softmaxInTensor = logitsIn;
            softmaxOutTensor = logitsOut;
        }

        AscendC::SimpleSoftMax<float>(/*dst=*/softmaxOutTensor, /*sumExp=*/sumValueTensor, /*max=*/maxValueTensor,
                                      /*src=*/softmaxInTensor, sharedTmpBuffer, tiling_.softmaxTilingData, srcShape);

        if (target_idx >= range_begin && target_idx <= range_end) {
            uint32_t local_idx = target_idx - range_begin;
            PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);
            float logits = softmaxOutTensor.GetValue(local_idx);
            float loss = 0;
            AscendC::LocalTensor<float> lossTensor = lossBuf_.Get<float>();
            if (logits == 0) {
                // Loss = log(sumexp) - x + max
                AscendC::Log(lossTensor, sumValueTensor, sumValueTensor.GetSize());
                AscendC::PipeBarrier<PIPE_V>();
                PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);
                float x = 0.0;
                if constexpr (std::is_same_v<T, bfloat16_t>) {
                    x = AscendC::ToFloat(logitsIn.GetValue(local_idx));
                } else {
                    x = logitsIn.GetValue(local_idx);
                }
                float x_max = maxValueTensor.GetValue(0);
                loss = lossTensor.GetValue(0) - x + x_max;
            } else {
                AscendC::Duplicate(lossTensor, logits, lossTensor.GetSize());
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Log(lossTensor, lossTensor, lossTensor.GetSize());
                AscendC::PipeBarrier<PIPE_V>();
                PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);
                loss = -lossTensor.GetValue(0);
            }
            AscendC::LocalTensor<T> resTensor = lossBuf_.Get<T>();
            if constexpr (std::is_same_v<T, bfloat16_t>) {
                resTensor.SetValue(0, AscendC::ToBfloat16(loss));
            } else {
                resTensor.SetValue(0, loss);
            }
            // Save loss logits to temporay gm
            PIPE_SYNC_EVENT(AscendC::HardEvent::S_MTE3);
            DataCopyU2G(/*dst=*/lossGm_[bs_idx], /*src=*/resTensor, 1);
            PIPE_SYNC_EVENT(AscendC::HardEvent::MTE3_S);

            // Get index logits for logits_grad
            float logits_grad = logits - 1;
            softmaxOutTensor.SetValue(local_idx, logits_grad);
        }

        if constexpr (std::is_same_v<T, bfloat16_t>) {
            // float buffer -> bf 16 buffer
            AscendC::Cast(logitsOut, softmaxOutTensor, AscendC::RoundMode::CAST_RINT, count);
        }

        logitsOutQ_.EnQue<T>(logitsOut);
        logitsInQ_.FreeTensor(logitsIn);
    }

    // Save grad
    __aicore__ inline void SaveGrad(int32_t bs_idx, int32_t outer_idx, int32_t inner_idx, uint32_t count)
    {
        AscendC::LocalTensor<T> gradUbTensor = logitsOutQ_.DeQue<T>();
        uint32_t outer_offset = tiling_.bsSize * tiling_.vocabSplitSize * outer_idx;
        uint32_t inner_offset = bs_idx * tiling_.vocabSplitSize + inner_idx * redCount_;
        uint32_t offset = outer_offset + inner_offset;
        AscendC::GlobalTensor<T> gradGmTensor;
        gradGmTensor.SetGlobalBuffer(gradGm_.GetPhyAddr(offset));
        DataCopyU2G(/*dst=*/gradGmTensor, /*src=*/gradUbTensor, count);
        logitsOutQ_.FreeTensor(gradUbTensor);
    }

private:
    AscendC::TPipe* pipe_;
    AscendC::GlobalTensor<T> logitsGm_;
    AscendC::GlobalTensor<uint32_t> targetGm_;
    AscendC::GlobalTensor<T> lossGm_;
    AscendC::GlobalTensor<T> gradGm_;

    AscendC::TQue<AscendC::QuePosition::VECIN, 1> logitsInQ_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> logitsOutQ_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxBuf_, sumBuf_, workLocalBuf_, castBuf_, simpleSoftmaxBuf_, lossBuf_;

    // Recursive last result,  m_last and d_last
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxLastBuf_, sumLastBuf_;
    AscendC::LocalTensor<float> redTensor_;

    MlpCrossEntropyTilingData tiling_;

    uint32_t redCount_;
    uint32_t redTailCount_;
    uint32_t innerLoop_;
    uint32_t outerLoop_;
    uint32_t vocabSize_;
};

#endif // _MLP_CROSS_ENTROPY_OS_H_
