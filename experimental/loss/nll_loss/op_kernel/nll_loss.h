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
 * \file nll_loss.h
 * \brief NLLLoss kernel implementation (ascend910b / DAV_2201 / Ascend C MemBase)
 *
 * Algorithm (per sample n): t = target[n]
 *   t == ignore_index -> loss_n = 0, w_n = 0
 *   else              -> w_n = isWeightPresent ? weight[t] : 1 ; loss_n = -w_n * x[n, t]
 * reduction:
 *   none -> y[n] = loss_n ; total_weight = sum_n w_n
 *   sum  -> y = sum_n loss_n ; total_weight = sum_n w_n
 *   mean -> y = (sum_n w_n == 0) ? 0 : sum_n loss_n / sum_n w_n ; total_weight = sum_n w_n
 * Split dimension is N (samples). Gather x[n, t] via GM scalar read.
 */
#ifndef NLL_LOSS_H
#define NLL_LOSS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "nll_loss_tiling_data.h"
#include "nll_loss_tiling_key.h"

namespace NsNLLLoss {

using namespace AscendC;

constexpr uint32_t NLL_REDUCTION_NONE = 0;
constexpr uint32_t NLL_REDUCTION_MEAN = 1;
constexpr uint32_t NLL_REDUCTION_SUM = 2;
// One cache line worth of float slots; slot 0 = loss sum, slot 1 = weight sum.
constexpr int32_t NLL_SLOT_STRIDE = 16;

// bfloat16 -> float32 is an exact widening: fp32 keeps the bf16 pattern in its high 16 bits.
// Doing the conversion with integer ops avoids scalar bf16 cast instructions, which the
// DAV_2201 backend does not support in the scalar unit.
__aicore__ inline float Bf16BitsToFloat(uint16_t bits)
{
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = static_cast<uint32_t>(bits) << 16;
    return cvt.f;
}

template <typename T, typename TIdx, uint32_t schMode>
class NLLLoss {
public:
    __aicore__ inline NLLLoss(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR weight, GM_ADDR y, GM_ADDR totalWeight,
                                GM_ADDR workspace, const NLLLossTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputeSample(uint64_t n, float& loss, float& w);
    __aicore__ inline void ProcessNone(float& lossSum, float& twSum);
    __aicore__ inline void ProcessReduce(float& lossSum, float& twSum);
    __aicore__ inline void Finalize(float lossSum, float twSum);
    __aicore__ inline void WriteScalarOutputs(float gLoss, float gTw);
    __aicore__ inline void WriteScalarToGm(const GlobalTensor<T>& gm, float val);

private:
    TPipe pipe;

    // T == float: read x/weight directly. T == bf16: read raw uint16 bits then widen to float.
    GlobalTensor<T> xGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<uint16_t> xBitsGm;
    GlobalTensor<uint16_t> weightBitsGm;
    GlobalTensor<TIdx> targetGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> twGm;
    GlobalTensor<float> workGm;

    // reduction==none only: float staging buffer + T cast buffer for the y tile
    TBuf<TPosition::VECCALC> yFloatBuf;
    TBuf<TPosition::VECCALC> yCastBuf;
    // scalar staging (cross-core atomic add tmp + scalar output write)
    TBuf<TPosition::VECCALC> scalarBuf;
    TBuf<TPosition::VECCALC> scalarCastBuf;

    uint32_t blockIdx_{0};
    uint64_t sampleNum_{0};
    uint64_t classNum_{0};
    uint32_t reduction_{0};
    uint32_t isWeightPresent_{0};
    int64_t ignoreIndex_{0};
    uint64_t nStart_{0};
    uint64_t coreSampleNum_{0};
    uint32_t tileSampleNum_{0};
};

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::Init(GM_ADDR x, GM_ADDR target, GM_ADDR weight, GM_ADDR y,
                                                       GM_ADDR totalWeight, GM_ADDR workspace,
                                                       const NLLLossTilingData* tilingData)
{
    this->blockIdx_ = AscendC::GetBlockIdx();
    this->sampleNum_ = tilingData->sampleNum;
    this->classNum_ = tilingData->classNum;
    this->reduction_ = tilingData->reduction;
    this->isWeightPresent_ = tilingData->isWeightPresent;
    this->ignoreIndex_ = tilingData->ignoreIndex;
    this->tileSampleNum_ = tilingData->tileSampleNum;

    uint32_t bigCoreNum = tilingData->bigCoreNum;
    uint64_t bigCoreSampleNum = tilingData->bigCoreSampleNum;
    uint64_t smallCoreSampleNum = tilingData->smallCoreSampleNum;
    if (this->blockIdx_ < bigCoreNum) {
        this->coreSampleNum_ = bigCoreSampleNum;
        this->nStart_ = static_cast<uint64_t>(this->blockIdx_) * bigCoreSampleNum;
    } else {
        this->coreSampleNum_ = smallCoreSampleNum;
        this->nStart_ = static_cast<uint64_t>(bigCoreNum) * bigCoreSampleNum +
                        static_cast<uint64_t>(this->blockIdx_ - bigCoreNum) * smallCoreSampleNum;
    }
    // Guard against out-of-range cores (should not happen because coreNum <= N).
    if (this->nStart_ >= this->sampleNum_) {
        this->coreSampleNum_ = 0;
    } else if (this->nStart_ + this->coreSampleNum_ > this->sampleNum_) {
        this->coreSampleNum_ = this->sampleNum_ - this->nStart_;
    }

    if constexpr (std::is_same_v<T, float>) {
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        if (this->isWeightPresent_ != 0) {
            weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight));
        }
    } else {
        xBitsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(x));
        if (this->isWeightPresent_ != 0) {
            weightBitsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(weight));
        }
    }
    targetGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIdx*>(target));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    twGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(totalWeight));

    if constexpr (schMode == NLL_LOSS_TPL_SCH_MODE_1) {
        workGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace), NLL_SLOT_STRIDE);
        if (this->blockIdx_ == 0) {
            AscendC::InitGlobalMemory(workGm, static_cast<uint32_t>(NLL_SLOT_STRIDE), 0.0f);
        }
        AscendC::SyncAll<true>();
    }

    if (this->reduction_ == NLL_REDUCTION_NONE) {
        pipe.InitBuffer(yFloatBuf, this->tileSampleNum_ * sizeof(float));
        pipe.InitBuffer(yCastBuf, this->tileSampleNum_ * sizeof(T));
    }
    pipe.InitBuffer(scalarBuf, NLL_SLOT_STRIDE * sizeof(float));
    pipe.InitBuffer(scalarCastBuf, NLL_SLOT_STRIDE * sizeof(T));
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::ComputeSample(uint64_t n, float& loss, float& w)
{
    int64_t t = static_cast<int64_t>(targetGm.GetValue(n));
    if (t == this->ignoreIndex_) {
        loss = 0.0f;
        w = 0.0f;
        return;
    }
    uint64_t xIdx = n * this->classNum_ + static_cast<uint64_t>(t);
    float wv = 1.0f;
    float xv = 0.0f;
    if constexpr (std::is_same_v<T, float>) {
        if (this->isWeightPresent_ != 0) {
            wv = weightGm.GetValue(static_cast<uint64_t>(t));
        }
        xv = xGm.GetValue(xIdx);
    } else {
        if (this->isWeightPresent_ != 0) {
            wv = Bf16BitsToFloat(weightBitsGm.GetValue(static_cast<uint64_t>(t)));
        }
        xv = Bf16BitsToFloat(xBitsGm.GetValue(xIdx));
    }
    w = wv;
    loss = -wv * xv;
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::ProcessNone(float& lossSum, float& twSum)
{
    uint64_t remaining = this->coreSampleNum_;
    uint64_t off = 0;
    while (remaining > 0) {
        uint32_t curLen = (remaining < this->tileSampleNum_) ? static_cast<uint32_t>(remaining) : this->tileSampleNum_;
        LocalTensor<float> yF = yFloatBuf.Get<float>();
        for (uint32_t i = 0; i < curLen; ++i) {
            float loss = 0.0f;
            float w = 0.0f;
            ComputeSample(this->nStart_ + off + i, loss, w);
            yF.SetValue(i, loss);
            lossSum += loss;
            twSum += w;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
        if constexpr (std::is_same_v<T, float>) {
            AscendC::DataCopyPad(yGm[this->nStart_ + off], yF, copyParams);
        } else {
            LocalTensor<T> yT = yCastBuf.Get<T>();
            AscendC::Cast(yT, yF, AscendC::RoundMode::CAST_ROUND, curLen);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(yGm[this->nStart_ + off], yT, copyParams);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        off += curLen;
        remaining -= curLen;
    }
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::ProcessReduce(float& lossSum, float& twSum)
{
    for (uint64_t i = 0; i < this->coreSampleNum_; ++i) {
        float loss = 0.0f;
        float w = 0.0f;
        ComputeSample(this->nStart_ + i, loss, w);
        lossSum += loss;
        twSum += w;
    }
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::WriteScalarToGm(const GlobalTensor<T>& gm, float val)
{
    LocalTensor<float> b = scalarBuf.Get<float>();
    AscendC::Duplicate(b, 0.0f, NLL_SLOT_STRIDE);
    b.SetValue(0, val);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    if constexpr (std::is_same_v<T, float>) {
        AscendC::DataCopyPad(gm, b, copyParams);
    } else {
        LocalTensor<T> bt = scalarCastBuf.Get<T>();
        AscendC::Cast(bt, b, AscendC::RoundMode::CAST_ROUND, NLL_SLOT_STRIDE);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(gm, bt, copyParams);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::WriteScalarOutputs(float gLoss, float gTw)
{
    // torch's nll_loss_forward returns total_weight == 0 for reduction=none (it is not consumed
    // in that mode); for sum/mean it is the sum of the participating weights.
    float twToWrite = gTw;
    if (this->reduction_ != NLL_REDUCTION_NONE) {
        float yval = 0.0f;
        if (this->reduction_ == NLL_REDUCTION_MEAN) {
            yval = (gTw == 0.0f) ? 0.0f : (gLoss / gTw);
        } else { // SUM
            yval = gLoss;
        }
        WriteScalarToGm(yGm, yval);
    } else {
        twToWrite = 0.0f;
    }
    WriteScalarToGm(twGm, twToWrite);
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::Finalize(float lossSum, float twSum)
{
    if constexpr (schMode == NLL_LOSS_TPL_SCH_MODE_0) {
        WriteScalarOutputs(lossSum, twSum);
    } else {
        LocalTensor<float> tmp = scalarBuf.Get<float>();
        AscendC::Duplicate(tmp, 0.0f, NLL_SLOT_STRIDE);
        tmp.SetValue(0, lossSum);
        tmp.SetValue(1, twSum);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetAtomicAdd<float>();
        AscendC::DataCopy(workGm, tmp, NLL_SLOT_STRIDE);
        AscendC::SetAtomicNone();
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(workGm[0]);
        AscendC::SyncAll<true>();
        if (this->blockIdx_ == 0) {
            float gLoss = workGm.GetValue(0);
            float gTw = workGm.GetValue(1);
            WriteScalarOutputs(gLoss, gTw);
        }
    }
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::Process()
{
    float lossSum = 0.0f;
    float twSum = 0.0f;
    if (this->reduction_ == NLL_REDUCTION_NONE) {
        ProcessNone(lossSum, twSum);
    } else {
        ProcessReduce(lossSum, twSum);
    }
    Finalize(lossSum, twSum);
}

} // namespace NsNLLLoss
#endif // NLL_LOSS_H
