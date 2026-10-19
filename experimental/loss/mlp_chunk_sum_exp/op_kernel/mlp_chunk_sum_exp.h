/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef _MLP_CHUNK_SUM_EXP_H_
#define _MLP_CHUNK_SUM_EXP_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/mlp_chunk_output_layer_utils.h"

using namespace mlp_utils;

template <typename T>
class LocalSumExpCompute {
public:
    __aicore__ LocalSumExpCompute() {};

    __aicore__ inline void Init(GM_ADDR logits, GM_ADDR global_max, GM_ADDR local_sum_exp, GM_ADDR logits_submax,
                                GM_ADDR exp_logits, GM_ADDR workspace, const MlpChunkSumExpTilingData& tiling,
                                AscendC::TPipe* pipe)
    {
        this->pipe_ = pipe;
        this->tiling_ = tiling;

        // input
        this->logitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(logits));
        this->globalMaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(global_max));

        // 3 output
        this->localSumExpGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(local_sum_exp));
        this->logitsSubmaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(logits_submax));
        this->expLogitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(exp_logits));

        // tiling data
        this->batchSeqLen_ = tiling_.batchSeqLen;     // batch * seq_len
        this->vocabSize_ = tiling_.vocabSize;         // 完整vocab大小
        this->chunkNum_ = tiling_.chunkNum;           // chunk数量
        this->vocabPerChunk_ = tiling_.vocabSplitNum; // 每个chunk的vocab大小 reuse

        // loop
        this->redCount_ = tiling_.redCountPerLoop; // 每次处理的vocab元素数
        this->redTailCount_ = tiling_.redCountTailLoop;
        this->innerLoop_ = tiling_.innerLoop; // 每个chunk内的循环次数 tmp unuse

        // Init TQue
        pipe_->InitBuffer(this->logitsInQ_, 1, redCount_ * sizeof(T));

        // Tbuf used by reduceSum
        pipe_->InitBuffer(this->workLocalBuf_, tiling_.redTmpSize);
        // cast bfloat16->float if needed
        pipe_->InitBuffer(this->castBuf_, redCount_ * sizeof(float));
        // reduce buffer for storing intermediate sum results across all chunks
        pipe_->InitBuffer(this->redBuf_, round_up(chunkNum_ * innerLoop_ * sizeof(float), 32UL));

        // Init tmp buffer
        pipe_->InitBuffer(this->globalMaxBuf_, 32U); // global max value
        pipe_->InitBuffer(this->sumBuf_, 32U);       // current sumexp value
        pipe_->InitBuffer(this->sumLastBuf_, 32U);   // final sumexp value
        pipe_->InitBuffer(this->resultBuf_, 32U);    // final result

        // 新增输出buffer
        pipe_->InitBuffer(this->submaxOutBuf_, redCount_ * sizeof(T)); // logits_submax输出buffer
        pipe_->InitBuffer(this->expOutBuf_, redCount_ * sizeof(T));    // exp_logits输出buffer

        // pipe_->InitBuffer(this->submaxCalcBuf_, redCount_ * sizeof(float));  // submax计算buffer
        // pipe_->InitBuffer(this->expCalcBuf_, redCount_ * sizeof(float));     // exp计算buffer
    }

    __aicore__ inline void Process()
    {
        int32_t core_idx = AscendC::GetBlockIdx();
        int32_t core_num = AscendC::GetBlockNum();

        // 每个core处理不同的batch*seq_len维度
        for (int bs_idx = core_idx; bs_idx < batchSeqLen_; bs_idx += core_num) {
            // Load global max value for this batch*seq position
            this->LoadGlobalMax(bs_idx);

            // Init local sum for this batch*seq position
            this->ValueInit();

            // 遍历所有chunk
            for (int chunk_idx = 0; chunk_idx < chunkNum_; ++chunk_idx) {
                // 遍历当前chunk内的vocab维度
                for (int inner_idx = 0; inner_idx < innerLoop_; ++inner_idx) {
                    uint32_t count = (inner_idx == innerLoop_ - 1) ? redTailCount_ : redCount_;
                    this->CopyIn(chunk_idx, bs_idx, inner_idx, count);
                    // this->UpdateLocalSumExpValue(chunk_idx * innerLoop_ + inner_idx, count);
                    this->UpdateLocalSumExpValue(chunk_idx * innerLoop_ + inner_idx, count, chunk_idx, bs_idx,
                                                 inner_idx);
                }
            }

            // Reduce sumexp values across all chunks and vocab dimensions
            uint32_t totalVocabLoop = chunkNum_ * innerLoop_;
            AscendC::LocalTensor<float> sumExpTensor = sumLastBuf_.Get<float>();
            AscendC::LocalTensor<float> redSumExpTensor = redBuf_.Get<float>();
            this->ReduceLocalSum(sumExpTensor, redSumExpTensor, totalVocabLoop);

            // Save local sum exp result for this batch*seq position
            this->SaveLocalSumExp(bs_idx);
        }
    }

private:
    __aicore__ inline void LoadGlobalMax(int32_t bs_idx)
    {
        AscendC::LocalTensor<T> globalMaxLocal = globalMaxBuf_.Get<T>();
        DataCopyG2U(/*dst=*/globalMaxLocal, /*src=*/globalMaxGm_[bs_idx], 1);
        pipe_barrier(PIPE_ALL);
    }

    __aicore__ inline void ValueInit()
    {
        AscendC::LocalTensor<float> sumLocal = sumLastBuf_.Get<float>();
        uint32_t localSize = sumLocal.GetSize();
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Duplicate(sumLocal, static_cast<float>(0), localSize);
    }

    __aicore__ inline void CopyIn(int32_t chunk_idx, int32_t bs_idx, int32_t inner_idx, uint32_t copy_count)
    {
        AscendC::LocalTensor<T> logitsLocal = logitsInQ_.AllocTensor<T>();

        // 新的数据访问模式：logits[bs_idx, chunk_start + inner_offset : chunk_start + inner_offset + copy_count]
        uint32_t bs_offset = bs_idx * vocabSize_;                // batch*seq_len维度偏移
        uint32_t chunk_vocab_start = chunk_idx * vocabPerChunk_; // 当前chunk在vocab维度的起始位置
        uint32_t inner_vocab_offset = inner_idx * redCount_;     // 当前inner loop在chunk内的偏移
        uint32_t total_offset = bs_offset + chunk_vocab_start + inner_vocab_offset;

        // 边界检查
        uint32_t chunk_vocab_end = chunk_vocab_start + vocabPerChunk_;
        uint32_t current_vocab_end = chunk_vocab_start + inner_vocab_offset + copy_count;
        if (current_vocab_end > chunk_vocab_end) {
            copy_count = chunk_vocab_end - (chunk_vocab_start + inner_vocab_offset);
        }

        AscendC::GlobalTensor<T> copyTensor;
        copyTensor.SetGlobalBuffer(logitsGm_.GetPhyAddr(total_offset));
        DataCopyG2U(/*dst=*/logitsLocal, /*src=*/copyTensor, copy_count);
        logitsInQ_.EnQue<T>(logitsLocal);
    }

    //***** 02 *****//
    __aicore__ inline void UpdateLocalSumExpValue(uint32_t index_id, uint32_t count, int32_t chunk_idx, int32_t bs_idx,
                                                  int32_t inner_idx)
    {
        AscendC::LocalTensor<T> logits = logitsInQ_.DeQue<T>();

        // Cast bf16 -> fp32 if needed
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            this->redTensor_ = castBuf_.Get<float>();
            AscendC::Cast(redTensor_, logits, AscendC::RoundMode::CAST_NONE, count);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            this->redTensor_ = logits;
        }

        // Get global max value
        AscendC::LocalTensor<T> globalMaxLocal = globalMaxBuf_.Get<T>();
        float global_max = 0.0f;
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            global_max = AscendC::ToFloat(globalMaxLocal.GetValue(0));
        } else {
            global_max = static_cast<float>(globalMaxLocal.GetValue(0));
        }

        // Compute logits - global_max (logits_submax)
        AscendC::LocalTensor<float> submaxTensor = castBuf_.Get<float>(); // reuse castBuf
        PIPE_SYNC_EVENT(AscendC::HardEvent::S_V);
        AscendC::Adds(submaxTensor, redTensor_, -global_max, count);
        AscendC::PipeBarrier<PIPE_V>();

        // save logits_submax
        this->SaveLogitsSubmax(submaxTensor, chunk_idx, bs_idx, inner_idx, count);

        // Compute exp(logits - global_max) (exp_logits)
        AscendC::LocalTensor<float> expTensor = redTensor_; // 复用redTensor_
        AscendC::Exp(expTensor, submaxTensor, count);
        AscendC::PipeBarrier<PIPE_V>();

        // save exp_logits
        this->SaveExpLogits(expTensor, chunk_idx, bs_idx, inner_idx, count);

        // Sum the exp values
        AscendC::LocalTensor<float> workLocal = workLocalBuf_.Get<float>();
        AscendC::LocalTensor<float> sumExpTensor = sumBuf_.Get<float>();
        this->CustomReduceSum<float>(sumExpTensor, expTensor, workLocal, count);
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
        uint32_t repeat = reduceSize / 256;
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

    __aicore__ inline void ReduceLocalSum(AscendC::LocalTensor<float>& result, AscendC::LocalTensor<float>& redTensor,
                                          uint32_t count)
    {
        AscendC::LocalTensor<float> workLocal = workLocalBuf_.Get<float>();
        this->CustomReduceSum<float>(result, redTensor, workLocal, count);
        AscendC::PipeBarrier<PIPE_V>();
        PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);
        float redVal = result.GetValue(0);
        PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);
        AscendC::Duplicate(result, redVal, result.GetSize());
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void SaveLocalSumExp(int32_t bs_idx)
    {
        AscendC::LocalTensor<float> sumExpTensor = sumLastBuf_.Get<float>();
        AscendC::LocalTensor<T> resultTensor = resultBuf_.Get<T>();

        PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);
        float localSumExpValue = sumExpTensor.GetValue(0);

        // Convert back to original type if needed
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            resultTensor.SetValue(0, AscendC::ToBfloat16(localSumExpValue));
        } else {
            resultTensor.SetValue(0, static_cast<T>(localSumExpValue));
        }

        // Save local sum exp result to global memory
        PIPE_SYNC_EVENT(AscendC::HardEvent::S_MTE3);
        DataCopyU2G(/*dst=*/localSumExpGm_[bs_idx], /*src=*/resultTensor, 1);
        PIPE_SYNC_EVENT(AscendC::HardEvent::MTE3_S);
    }

    __aicore__ inline void SaveLogitsSubmax(const AscendC::LocalTensor<float>& submaxTensor, int32_t chunk_idx,
                                            int32_t bs_idx, int32_t inner_idx, uint32_t count)
    {
        AscendC::LocalTensor<T> submaxOut = submaxOutBuf_.Get<T>();

        // cast
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            AscendC::Cast(submaxOut, submaxTensor, AscendC::RoundMode::CAST_RINT, count);
            // AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::DataCopy(submaxOut, submaxTensor, count);
        }
        // AscendC::PipeBarrier<PIPE_V>();  //
        PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);

        // compute out offset
        uint32_t bs_offset = bs_idx * vocabSize_;
        uint32_t chunk_vocab_start = chunk_idx * vocabPerChunk_;
        uint32_t inner_vocab_offset = inner_idx * redCount_;
        uint32_t total_offset = bs_offset + chunk_vocab_start + inner_vocab_offset;

        // save to global memory
        AscendC::GlobalTensor<T> outputTensor;
        outputTensor.SetGlobalBuffer(logitsSubmaxGm_.GetPhyAddr(total_offset));
        PIPE_SYNC_EVENT(AscendC::HardEvent::S_MTE3);
        DataCopyU2G(outputTensor, submaxOut, count);
        PIPE_SYNC_EVENT(AscendC::HardEvent::MTE3_S);
    }

    __aicore__ inline void SaveExpLogits(const AscendC::LocalTensor<float>& expTensor, int32_t chunk_idx,
                                         int32_t bs_idx, int32_t inner_idx, uint32_t count)
    {
        AscendC::LocalTensor<T> expOut = expOutBuf_.Get<T>();

        // cast
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            AscendC::Cast(expOut, expTensor, AscendC::RoundMode::CAST_RINT, count);
            // AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::DataCopy(expOut, expTensor, count);
        }
        // AscendC::PipeBarrier<PIPE_V>();
        PIPE_SYNC_EVENT(AscendC::HardEvent::V_S);

        // compute out offset
        uint32_t bs_offset = bs_idx * vocabSize_;
        uint32_t chunk_vocab_start = chunk_idx * vocabPerChunk_;
        uint32_t inner_vocab_offset = inner_idx * redCount_;
        uint32_t total_offset = bs_offset + chunk_vocab_start + inner_vocab_offset;

        // save to global memory
        AscendC::GlobalTensor<T> outputTensor;
        outputTensor.SetGlobalBuffer(expLogitsGm_.GetPhyAddr(total_offset));
        PIPE_SYNC_EVENT(AscendC::HardEvent::S_MTE3);
        DataCopyU2G(outputTensor, expOut, count);
        PIPE_SYNC_EVENT(AscendC::HardEvent::MTE3_S);
    }

private:
    AscendC::TPipe* pipe_;
    AscendC::GlobalTensor<T> logitsGm_;
    AscendC::GlobalTensor<T> globalMaxGm_;   // [batch*seq_len]
    AscendC::GlobalTensor<T> localSumExpGm_; // [batch*seq_len]

    // 新增输出GlobalTensor
    AscendC::GlobalTensor<T> logitsSubmaxGm_; // [batch*seq_len, vocab_tp_size]
    AscendC::GlobalTensor<T> expLogitsGm_;    // [batch*seq_len, vocab_tp_size]

    AscendC::TQue<AscendC::QuePosition::VECIN, 1> logitsInQ_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> globalMaxBuf_, sumBuf_, workLocalBuf_, castBuf_, resultBuf_;
    // new out buffer
    AscendC::TBuf<AscendC::TPosition::VECCALC> submaxOutBuf_, expOutBuf_;

    // Buffers for local results
    AscendC::TBuf<AscendC::TPosition::VECCALC> sumLastBuf_, redBuf_;

    // AscendC::TBuf<AscendC::TPosition::VECCALC> submaxCalcBuf_, expCalcBuf_;

    AscendC::LocalTensor<float> redTensor_;

    MlpChunkSumExpTilingData tiling_;

    uint32_t batchSeqLen_;   // batch * seq_len
    uint32_t vocabSize_;     // 完整vocab大小
    uint32_t chunkNum_;      // chunk数量
    uint32_t vocabPerChunk_; // 每个chunk的vocab大小

    uint32_t redCount_;     // 每次处理的元素数
    uint32_t redTailCount_; // 尾部处理的元素数
    uint32_t innerLoop_;    // 每个chunk内的循环次数
};

#endif // _MLP_CHUNK_SUM_EXP_H_
