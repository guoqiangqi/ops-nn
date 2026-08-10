/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ATTENTION_RESIDUALS_PHASE1_H
#define ATTENTION_RESIDUALS_PHASE1_H

#include "kernel_operator.h"
#include "attention_residuals_phase1_tiling_data.h"

namespace AttentionResidualsPhase1 {
using namespace AscendC;

constexpr uint32_t MAX_HISTORY_BLOCKS = 8;
constexpr uint32_t VECTOR_ALIGN_ELEMS = 64;
constexpr uint32_t REDUCE_RESULT_ELEMS = 8;
constexpr uint32_t STATS_TILE_ELEMS = 64;

class PureAivKernel {
public:
    __aicore__ inline PureAivKernel(TPipe& pipe, const AttentionResidualsPhase1TilingData& tiling)
        : pipe_(pipe), tiling_(tiling)
    {}

    __aicore__ inline void Init(GM_ADDR blockResidual, GM_ADDR effectiveQuery, GM_ADDR validBlocks, GM_ADDR m,
                                GM_ADDR o, GM_ADDR l);
    __aicore__ inline void Process();

private:
    __aicore__ inline void GetCoreWorkRange(uint64_t& workStart, uint64_t& workCount) const;
    __aicore__ inline void CopyIn(LocalTensor<float>& dst, const GlobalTensor<float>& src, uint64_t offset,
                                  uint32_t count) const;
    __aicore__ inline float ReduceProduct(const LocalTensor<float>& lhs, const LocalTensor<float>& rhs,
                                          uint32_t count);
    __aicore__ inline float VectorSqrt(float value);
    __aicore__ inline float VectorExp(float value);
    __aicore__ inline void SyncMte2ToV() const;
    __aicore__ inline void SyncVToMte2() const;
    __aicore__ inline void SyncSToV() const;
    __aicore__ inline void SyncVToS() const;
    __aicore__ inline void SyncVToMte3() const;
    __aicore__ inline void SyncMte3ToV() const;
    __aicore__ inline void SyncSToMte3() const;
    __aicore__ inline void SyncMte3ToS() const;
    __aicore__ inline void ComputeStatistics(uint64_t tokenIndex, uint64_t slotIndex, int32_t validN,
                                             float (&sumSquares)[MAX_HISTORY_BLOCKS],
                                             float (&dots)[MAX_HISTORY_BLOCKS]);
    __aicore__ inline void ComputeSoftmax(int32_t validN, const float (&sumSquares)[MAX_HISTORY_BLOCKS],
                                         const float (&dots)[MAX_HISTORY_BLOCKS],
                                         float (&weights)[MAX_HISTORY_BLOCKS], float& maxLogit, float& expSum);
    __aicore__ inline void ComputeOutput(uint64_t tokenIndex, uint64_t slotIndex, int32_t validN,
                                        const float (&weights)[MAX_HISTORY_BLOCKS]);
    __aicore__ inline void ProcessWork(uint64_t workIndex, int32_t validN, float& maxLogit, float& expSum);

    TPipe& pipe_;
    const AttentionResidualsPhase1TilingData& tiling_;
    GlobalTensor<float> blockResidualGm_;
    GlobalTensor<float> effectiveQueryGm_;
    GlobalTensor<int32_t> validBlocksGm_;
    GlobalTensor<float> mGm_;
    GlobalTensor<float> oGm_;
    GlobalTensor<float> lGm_;
    TBuf<TPosition::VECCALC> qBuf_;
    TBuf<TPosition::VECCALC> vBuf_;
    TBuf<TPosition::VECCALC> productBuf_;
    TBuf<TPosition::VECCALC> reduceWorkBuf_;
    TBuf<TPosition::VECCALC> outputBuf_;
    TBuf<TPosition::VECCALC> reduceResultBuf_;
    TBuf<TPosition::VECCALC> statsMBuf_;
    TBuf<TPosition::VECCALC> statsLBuf_;
};

__aicore__ inline void PureAivKernel::Init(GM_ADDR blockResidual, GM_ADDR effectiveQuery, GM_ADDR validBlocks,
                                           GM_ADDR m, GM_ADDR o, GM_ADDR l)
{
    blockResidualGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(blockResidual));
    effectiveQueryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(effectiveQuery));
    validBlocksGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(validBlocks));
    mGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(m));
    oGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(o));
    lGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(l));

    const uint32_t allocD = (tiling_.baseD + VECTOR_ALIGN_ELEMS - 1U) / VECTOR_ALIGN_ELEMS * VECTOR_ALIGN_ELEMS;
    pipe_.InitBuffer(qBuf_, allocD * sizeof(float));
    pipe_.InitBuffer(vBuf_, allocD * sizeof(float));
    pipe_.InitBuffer(productBuf_, allocD * sizeof(float));
    pipe_.InitBuffer(reduceWorkBuf_, allocD * sizeof(float));
    pipe_.InitBuffer(outputBuf_, allocD * sizeof(float));
    pipe_.InitBuffer(reduceResultBuf_, REDUCE_RESULT_ELEMS * sizeof(float));
    pipe_.InitBuffer(statsMBuf_, STATS_TILE_ELEMS * sizeof(float));
    pipe_.InitBuffer(statsLBuf_, STATS_TILE_ELEMS * sizeof(float));
}

__aicore__ inline void PureAivKernel::GetCoreWorkRange(uint64_t& workStart, uint64_t& workCount) const
{
    const uint64_t blockIndex = static_cast<uint64_t>(GetBlockIdx());
    workStart = blockIndex * tiling_.workUnitsPerCore;
    workCount = blockIndex + 1U == tiling_.usedCoreNum ? tiling_.lastCoreWorkUnits : tiling_.workUnitsPerCore;
}

__aicore__ inline void PureAivKernel::CopyIn(LocalTensor<float>& dst, const GlobalTensor<float>& src, uint64_t offset,
                                             uint32_t count) const
{
    SyncVToMte2();
    DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{true, 0, 0, 0.0F};
    DataCopyPad(dst, src[offset], params, padParams);
    SyncMte2ToV();
}

__aicore__ inline void PureAivKernel::SyncMte2ToV() const
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);
}

__aicore__ inline void PureAivKernel::SyncVToMte2() const
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventId);
    WaitFlag<HardEvent::V_MTE2>(eventId);
}

__aicore__ inline void PureAivKernel::SyncSToV() const
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventId);
    WaitFlag<HardEvent::S_V>(eventId);
}

__aicore__ inline void PureAivKernel::SyncVToS() const
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventId);
    WaitFlag<HardEvent::V_S>(eventId);
}

__aicore__ inline void PureAivKernel::SyncVToMte3() const
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
}

__aicore__ inline void PureAivKernel::SyncMte3ToV() const
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventId);
    WaitFlag<HardEvent::MTE3_V>(eventId);
}

__aicore__ inline void PureAivKernel::SyncSToMte3() const
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(eventId);
    WaitFlag<HardEvent::S_MTE3>(eventId);
}

__aicore__ inline void PureAivKernel::SyncMte3ToS() const
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(eventId);
    WaitFlag<HardEvent::MTE3_S>(eventId);
}

__aicore__ inline float PureAivKernel::ReduceProduct(const LocalTensor<float>& lhs, const LocalTensor<float>& rhs,
                                                     uint32_t count)
{
    LocalTensor<float> product = productBuf_.Get<float>();
    LocalTensor<float> reduceWork = reduceWorkBuf_.Get<float>();
    LocalTensor<float> result = reduceResultBuf_.Get<float>();
    Mul(product, lhs, rhs, count);
    PipeBarrier<PIPE_V>();
    ReduceSum(result, product, reduceWork, count);
    SyncVToS();
    return result.GetValue(0);
}

__aicore__ inline float PureAivKernel::VectorSqrt(float value)
{
    LocalTensor<float> scalar = reduceResultBuf_.Get<float>();
    scalar.SetValue(0, value);
    SyncSToV();
    Sqrt(scalar, scalar, 1);
    SyncVToS();
    return scalar.GetValue(0);
}

__aicore__ inline float PureAivKernel::VectorExp(float value)
{
    LocalTensor<float> scalar = reduceResultBuf_.Get<float>();
    scalar.SetValue(0, value);
    SyncSToV();
    Exp(scalar, scalar, 1);
    SyncVToS();
    return scalar.GetValue(0);
}

__aicore__ inline void PureAivKernel::ComputeStatistics(uint64_t tokenIndex, uint64_t slotIndex, int32_t validN,
                                                        float (&sumSquares)[MAX_HISTORY_BLOCKS],
                                                        float (&dots)[MAX_HISTORY_BLOCKS])
{
    LocalTensor<float> q = qBuf_.Get<float>();
    LocalTensor<float> v = vBuf_.Get<float>();
    for (int32_t n = 0; n < validN; ++n) {
        sumSquares[n] = 0.0F;
        dots[n] = 0.0F;
    }
    for (uint64_t dOffset = 0; dOffset < tiling_.totalD; dOffset += tiling_.baseD) {
        const uint32_t curD = static_cast<uint32_t>(
            tiling_.totalD - dOffset < tiling_.baseD ? tiling_.totalD - dOffset : tiling_.baseD);
        CopyIn(q, effectiveQueryGm_, slotIndex * tiling_.totalD + dOffset, curD);
        for (int32_t n = 0; n < validN; ++n) {
            const uint64_t vOffset =
                (tokenIndex * tiling_.totalN + static_cast<uint64_t>(n)) * tiling_.totalD + dOffset;
            CopyIn(v, blockResidualGm_, vOffset, curD);
            sumSquares[n] += ReduceProduct(v, v, curD);
            dots[n] += ReduceProduct(q, v, curD);
        }
    }
}

__aicore__ inline void PureAivKernel::ComputeSoftmax(int32_t validN,
                                                     const float (&sumSquares)[MAX_HISTORY_BLOCKS],
                                                     const float (&dots)[MAX_HISTORY_BLOCKS],
                                                     float (&weights)[MAX_HISTORY_BLOCKS], float& maxLogit,
                                                     float& expSum)
{
    float logits[MAX_HISTORY_BLOCKS];
    maxLogit = -3.402823466e+38F;
    const float inverseD = 1.0F / static_cast<float>(tiling_.totalD);
    for (int32_t n = 0; n < validN; ++n) {
        const float invRms = 1.0F / VectorSqrt(sumSquares[n] * inverseD + tiling_.epsilon);
        logits[n] = dots[n] * invRms;
        maxLogit = logits[n] > maxLogit ? logits[n] : maxLogit;
    }
    if (validN == 1) {
        weights[0] = 1.0F;
        expSum = 1.0F;
        return;
    }
    expSum = 0.0F;
    for (int32_t n = 0; n < validN; ++n) {
        weights[n] = VectorExp(logits[n] - maxLogit);
        expSum += weights[n];
    }
}

__aicore__ inline void PureAivKernel::ComputeOutput(uint64_t tokenIndex, uint64_t slotIndex, int32_t validN,
                                                    const float (&weights)[MAX_HISTORY_BLOCKS])
{
    LocalTensor<float> v = vBuf_.Get<float>();
    LocalTensor<float> output = outputBuf_.Get<float>();
    for (uint64_t dOffset = 0; dOffset < tiling_.totalD; dOffset += tiling_.baseD) {
        const uint32_t curD = static_cast<uint32_t>(
            tiling_.totalD - dOffset < tiling_.baseD ? tiling_.totalD - dOffset : tiling_.baseD);
        Duplicate(output, 0.0F, curD);
        PipeBarrier<PIPE_V>();
        for (int32_t n = 0; n < validN; ++n) {
            const uint64_t vOffset =
                (tokenIndex * tiling_.totalN + static_cast<uint64_t>(n)) * tiling_.totalD + dOffset;
            CopyIn(v, blockResidualGm_, vOffset, curD);
            Axpy(output, v, weights[n], curD);
            PipeBarrier<PIPE_V>();
        }
        const uint64_t outOffset = (slotIndex * tiling_.totalT + tokenIndex) * tiling_.totalD + dOffset;
        DataCopyExtParams outParams{1, static_cast<uint32_t>(curD * sizeof(float)), 0, 0, 0};
        SyncVToMte3();
        DataCopyPad(oGm_[outOffset], output, outParams);
        SyncMte3ToV();
    }
}

__aicore__ inline void PureAivKernel::ProcessWork(uint64_t workIndex, int32_t validN, float& maxLogit, float& expSum)
{
    const uint64_t slotIndex = workIndex / tiling_.totalT;
    const uint64_t tokenIndex = workIndex % tiling_.totalT;
    float sumSquares[MAX_HISTORY_BLOCKS];
    float dots[MAX_HISTORY_BLOCKS];
    float weights[MAX_HISTORY_BLOCKS];
    ComputeStatistics(tokenIndex, slotIndex, validN, sumSquares, dots);
    maxLogit = 0.0F;
    expSum = 0.0F;
    ComputeSoftmax(validN, sumSquares, dots, weights, maxLogit, expSum);
    ComputeOutput(tokenIndex, slotIndex, validN, weights);
}

__aicore__ inline void PureAivKernel::Process()
{
    int32_t validN = validBlocksGm_.GetValue(0);
    // The API requires 1 <= validN <= N. Clamp defensively because a device-side
    // scalar cannot be validated by host tiling and must never produce an OOB read.
    validN = validN < 1 ? 1 : validN;
    validN = validN > static_cast<int32_t>(tiling_.totalN) ? static_cast<int32_t>(tiling_.totalN) : validN;
    uint64_t workStart = 0;
    uint64_t workCount = 0;
    GetCoreWorkRange(workStart, workCount);
    LocalTensor<float> statsM = statsMBuf_.Get<float>();
    LocalTensor<float> statsL = statsLBuf_.Get<float>();
    for (uint64_t workOffset = 0; workOffset < workCount; workOffset += STATS_TILE_ELEMS) {
        const uint32_t currentCount = static_cast<uint32_t>(
            workCount - workOffset < STATS_TILE_ELEMS ? workCount - workOffset : STATS_TILE_ELEMS);
        for (uint32_t index = 0; index < currentCount; ++index) {
            float maxLogit = 0.0F;
            float expSum = 0.0F;
            ProcessWork(workStart + workOffset + index, validN, maxLogit, expSum);
            statsM.SetValue(index, maxLogit);
            statsL.SetValue(index, expSum);
        }
        SyncSToMte3();
        DataCopyExtParams params{1, static_cast<uint32_t>(currentCount * sizeof(float)), 0, 0, 0};
        DataCopyPad(mGm_[workStart + workOffset], statsM, params);
        DataCopyPad(lGm_[workStart + workOffset], statsL, params);
        SyncMte3ToS();
    }
}
} // namespace AttentionResidualsPhase1

#endif // ATTENTION_RESIDUALS_PHASE1_H
