/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _MLP_CROSS_ENTROPY_H_
#define _MLP_CROSS_ENTROPY_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/mlp_chunk_output_layer_utils.h"

using namespace mlp_utils;

template <typename T_IN, typename T_OUT>
class CrossEntropyCompute {
public:
    __aicore__ CrossEntropyCompute() {};
    __aicore__ inline void Init(GM_ADDR logits, GM_ADDR target, GM_ADDR loss, GM_ADDR grad, GM_ADDR workspace,
                                const MlpCrossEntropyTilingData& tiling, AscendC::TPipe* pipe)
    {
        this->pipe_ = pipe;
        this->tiling_ = tiling;

        // logits.shape = (chunk_num, bs, vocab_split_num), logits.stride() = (bs * vocab_split_num, vocab_split_num, 1)
        this->logitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T_IN*>(logits));
        // target.shape = (bs,)
        this->targetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(target));
        this->lossGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T_IN*>(loss));
        this->gradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T_OUT*>(grad));

        // Number of element for reduce operation in one loop
        this->redCount_ = tiling_.redCountPerLoop;
        this->redTailCount_ = tiling_.redCountTailLoop;
        this->innerLoop_ = tiling_.innerLoop;
        this->outerLoop_ = tiling_.outerLoop;
        this->totalLoop_ = innerLoop_ * outerLoop_;
        this->vocabSize_ = outerLoop_ * tiling_.vocabSplitSize;

        // Init TQue
        pipe_->InitBuffer(this->logitsInQ_, 1, redCount_ * sizeof(T_IN));
        pipe_->InitBuffer(this->logitsOutQ_, 1, redCount_ * sizeof(T_OUT));

        // Tbuf used by reduceSum and reduceMax
        pipe_->InitBuffer(this->workLocalBuf_, tiling_.redTmpSize);
        // cast bfloat16->float, reduceMax and reduceSum only support fp16 and fp32
        pipe_->InitBuffer(this->castBuf_, redCount_ * sizeof(float));
        // reduce buffer
        pipe_->InitBuffer(this->redBuf_, round_up(totalLoop_ * sizeof(float), 32UL));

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

        // 3-pass Softmax
        for (int bs_id = core_idx; bs_id < tiling_.bsSize; bs_id += core_num) {
            uint32_t vocab_index = this->targetGm_.GetValue(bs_id);
            vocab_index = vocab_index >= 0 ? vocab_index : (vocabSize_ + vocab_index);
            // Init reduce dimension max and sumexp value
            this->ValueInit();

            // 1-phase: Get max value
            for (int outer_id = 0; outer_id < outerLoop_; ++outer_id) {
                // Loop vocab_split_num dimension
                for (int inner_id = 0; inner_id < innerLoop_; ++inner_id) {
                    uint32_t count = (inner_id == innerLoop_ - 1) ? redTailCount_ : redCount_;
                    this->CopyIn(bs_id, outer_id, inner_id, count);
                    this->UpdateMaxValue(innerLoop_ * outer_id + inner_id, count);
                }
            }

            AscendC::LocalTensor<float> maxValueTensor = maxLastBuf_.Get<float>();
            AscendC::LocalTensor<float> redMaxTensor = redBuf_.Get<float>();
            ReduceValue(maxValueTensor, redMaxTensor, totalLoop_, true);

            // 2-phase : Get sumexp
            // Loop chunk_num dimension
            for (int outer_id = 0; outer_id < outerLoop_; ++outer_id) {
                // Loop vocab_split_num dimension
                for (int inner_id = 0; inner_id < innerLoop_; ++inner_id) {
                    uint32_t count = (inner_id == innerLoop_ - 1) ? redTailCount_ : redCount_;
                    this->CopyIn(bs_id, outer_id, inner_id, count);
                    this->UpdateSumExpValue(innerLoop_ * outer_id + inner_id, count);
                }
            }

            AscendC::LocalTensor<float> sumExpTensor = sumLastBuf_.Get<float>();
            AscendC::LocalTensor<float> redSumExpTensor = redBuf_.Get<float>();
            ReduceValue(sumExpTensor, redSumExpTensor, totalLoop_, false);

            // 3-phase : Calculate softmax and save grad output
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
        AscendC::LocalTensor<T_IN> logitsLocal = logitsInQ_.AllocTensor<T_IN>();
        uint32_t outer_offset = tiling_.bsSize * tiling_.vocabSplitSize * outer_idx;
        uint32_t inner_offset = bs_idx * tiling_.vocabSplitSize + inner_idx * redCount_;
        uint32_t offset = outer_offset + inner_offset;
        AscendC::GlobalTensor<T_IN> copyTensor;
        copyTensor.SetGlobalBuffer(logitsGm_.GetPhyAddr(offset));
        DataCopyG2U(/*dst=*/logitsLocal, /*src=*/copyTensor, copy_count);
        logitsInQ_.EnQue<T_IN>(logitsLocal);
    }

    __aicore__ inline void UpdateMaxValue(uint32_t index_id, uint32_t count)
    {
        AscendC::LocalTensor<T_IN> logits = logitsInQ_.DeQue<T_IN>();
        // Cast bf16 -> fp32
        if constexpr (std::is_same_v<T_IN, bfloat16_t>) {
            this->redTensor_ = castBuf_.Get<float>();
            AscendC::Cast(redTensor_, logits, AscendC::RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            this->redTensor_ = logits;
        }

        AscendC::LocalTensor<float> maxValueTensor = maxBuf_.Get<float>();
        AscendC::LocalTensor<float> workLocal = workLocalBuf_.Get<float>();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax<float>(maxValueTensor, redTensor_, workLocal, /*count=*/count, /*calIndex=*/false);
        PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);
        float red_max = maxValueTensor.GetValue(0);
        AscendC::LocalTensor<float> redMaxTensor = redBuf_.Get<float>();
        redMaxTensor.SetValue(index_id, red_max);
        logitsInQ_.FreeTensor(logits);
    }

    __aicore__ inline void UpdateSumExpValue(uint32_t index_id, uint32_t count)
    {
        AscendC::LocalTensor<T_IN> logits = logitsInQ_.DeQue<T_IN>();
        // Cast bf16 -> fp32
        if constexpr (std::is_same_v<T_IN, bfloat16_t>) {
            this->redTensor_ = castBuf_.Get<float>();
            AscendC::Cast(redTensor_, logits, AscendC::RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            this->redTensor_ = logits;
        }
        AscendC::LocalTensor<float> workLocal = workLocalBuf_.Get<float>();
        AscendC::LocalTensor<float> maxValueTensor = maxLastBuf_.Get<float>();
        float m_max = maxValueTensor.GetValue(0);

        AscendC::LocalTensor<float> sumExpTensor = sumBuf_.Get<float>();

        // exp(x - m_max)
        PIPE_SYNC_EVENT(AscendC::HardEvent::S_V);
        AscendC::Adds(redTensor_, redTensor_, -m_max, count);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(redTensor_, redTensor_, count);
        AscendC::PipeBarrier<PIPE_V>();

        this->CustomReduceSum<float>(sumExpTensor, redTensor_, workLocal, count);
        AscendC::PipeBarrier<PIPE_V>();
        float newSumExp = sumExpTensor.GetValue(0);

        AscendC::LocalTensor<float> redSumTensor = redBuf_.Get<float>();
        redSumTensor.SetValue(index_id, newSumExp);
        logitsInQ_.FreeTensor(logits);
    }

    template <typename _T>
    __aicore__ inline void CustomReduceSum(AscendC::LocalTensor<_T>& resultTensor,
                                           const AscendC::LocalTensor<_T>& redTensor,
                                           const AscendC::LocalTensor<_T>& workLocal, uint32_t count)
    {
        constexpr uint32_t MASK_COUNT = 256 / sizeof(_T);
        float result = 0;
        uint32_t reduceSize = count * sizeof(_T);
        uint32_t repeat = reduceSize / 256; // datablocks * 8
        uint32_t mask = repeat == 0 ? count : MASK_COUNT;
        repeat = (repeat == 0 && mask > 0) ? 1 : repeat;
        uint32_t tailMask = count - repeat * mask;
        AscendC::ReduceSum<_T>(resultTensor, redTensor, workLocal, mask, repeat, 8);
        PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);
        result = resultTensor.GetValue(0);
        if (tailMask) {
            AscendC::ReduceSum<_T>(resultTensor, redTensor[repeat * mask], workLocal, tailMask, 1, 0);
            PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);
            result = resultTensor.GetValue(0) + result;
        }
        PIPE_SYNC_EVENT(AscendC::HardEvent::S_V);
        AscendC::Duplicate(resultTensor, result, resultTensor.GetSize());
    }

    __aicore__ inline void ReduceValue(AscendC::LocalTensor<float>& result, AscendC::LocalTensor<float>& redTensor,
                                       uint32_t count, bool redMax)
    {
        // pipe_barrier(PIPE_ALL);
        AscendC::LocalTensor<float> workLocal = workLocalBuf_.Get<float>();
        if (redMax) {
            AscendC::ReduceMax<float>(result, redTensor, workLocal, count, false);
        } else {
            this->CustomReduceSum<float>(result, redTensor, workLocal, count);
        }
        AscendC::PipeBarrier<PIPE_V>();
        PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);
        float redVal = result.GetValue(0);
        PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);
        AscendC::Duplicate(result, redVal, result.GetSize());
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void UpdateSoftMaxLogits(uint32_t bs_idx, uint32_t outer_idx, uint32_t inner_idx,
                                               uint32_t target_idx, uint32_t count)
    {
        uint32_t range_begin = outer_idx * tiling_.vocabSplitSize + inner_idx * redCount_;
        uint32_t range_end = range_begin + count - 1;
        AscendC::LocalTensor<float> maxValueTensor = maxLastBuf_.Get<float>();
        AscendC::LocalTensor<float> sumValueTensor = sumLastBuf_.Get<float>();

        AscendC::LocalTensor<T_IN> logitsIn = logitsInQ_.DeQue<T_IN>();
        AscendC::LocalTensor<T_OUT> logitsOut = logitsOutQ_.AllocTensor<T_OUT>();
        AscendC::LocalTensor<uint8_t> sharedTmpBuffer = simpleSoftmaxBuf_.Get<uint8_t>();
        AscendC::SoftMaxShapeInfo srcShape = {1, count, 1, count};

        AscendC::LocalTensor<float> softmaxInTensor;
        AscendC::LocalTensor<float> softmaxOutTensor;
        // softmax always runs on fp32. Input side buffer selection.
        if constexpr (std::is_same_v<T_IN, bfloat16_t>) {
            softmaxInTensor = castBuf_.Get<float>();
            AscendC::PipeBarrier<PIPE_V>();
            // bf16 -> fp32
            AscendC::Cast(softmaxInTensor, logitsIn, AscendC::RoundMode::CAST_NONE, count);
        } else {
            softmaxInTensor = logitsIn;
        }
        // Output side buffer selection (bf16 out uses fp32 temp in castBuf_).
        if constexpr (std::is_same_v<T_OUT, bfloat16_t>) {
            softmaxOutTensor = castBuf_.Get<float>();
        } else {
            softmaxOutTensor = logitsOut;
        }

        AscendC::PipeBarrier<PIPE_V>();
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
                if constexpr (std::is_same_v<T_IN, bfloat16_t>) {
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
            AscendC::LocalTensor<T_IN> resTensor = lossBuf_.Get<T_IN>();
            if constexpr (std::is_same_v<T_IN, bfloat16_t>) {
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

        if constexpr (std::is_same_v<T_OUT, bfloat16_t>) {
            // float buffer -> bf 16 buffer
            AscendC::Cast(logitsOut, softmaxOutTensor, AscendC::RoundMode::CAST_RINT, count);
        }

        logitsOutQ_.EnQue<T_OUT>(logitsOut);
        logitsInQ_.FreeTensor(logitsIn);
    }

    // Save grad
    __aicore__ inline void SaveGrad(int32_t bs_idx, int32_t outer_idx, int32_t inner_idx, uint32_t count)
    {
        AscendC::LocalTensor<T_OUT> gradUbTensor = logitsOutQ_.DeQue<T_OUT>();
        uint32_t outer_offset = tiling_.bsSize * tiling_.vocabSplitSize * outer_idx;
        uint32_t inner_offset = bs_idx * tiling_.vocabSplitSize + inner_idx * redCount_;
        uint32_t offset = outer_offset + inner_offset;
        AscendC::GlobalTensor<T_OUT> gradGmTensor;
        gradGmTensor.SetGlobalBuffer(gradGm_.GetPhyAddr(offset));
        DataCopyU2G(/*dst=*/gradGmTensor, /*src=*/gradUbTensor, count);
        logitsOutQ_.FreeTensor(gradUbTensor);
    }

private:
    AscendC::TPipe* pipe_;
    AscendC::GlobalTensor<T_IN> logitsGm_;
    AscendC::GlobalTensor<uint32_t> targetGm_;
    AscendC::GlobalTensor<T_IN> lossGm_;
    AscendC::GlobalTensor<T_OUT> gradGm_;

    AscendC::TQue<AscendC::QuePosition::VECIN, 1> logitsInQ_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> logitsOutQ_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxBuf_, sumBuf_, workLocalBuf_, castBuf_, simpleSoftmaxBuf_, lossBuf_;

    // Recursive last result,  m_last and d_last
    AscendC::TBuf<AscendC::TPosition::VECCALC> maxLastBuf_, sumLastBuf_, redBuf_;
    AscendC::LocalTensor<float> redTensor_;

    MlpCrossEntropyTilingData tiling_;

    uint32_t redCount_;
    uint32_t redTailCount_;
    uint32_t innerLoop_;
    uint32_t outerLoop_;
    uint32_t totalLoop_;
    uint32_t vocabSize_;
};

#endif // _MLP_CROSS_ENTROPY_H_
