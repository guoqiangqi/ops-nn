/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_NORM_GROUP_NORM_KERNEL_IMPL_H_
#define OPS_NN_NORM_GROUP_NORM_KERNEL_IMPL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "group_norm_tiling_data.h"
#include "group_norm_tiling_key.h"

namespace GroupNormKernel {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;
// Keep the reduction order that passed the full A2 accuracy suite.
constexpr uint32_t REDUCE_LANES = 4096;
// Unsplit compatibility kernels use the validated reduction tree while using
// the larger raw tile selected by the host.
constexpr uint32_t FP32_LEGACY_REDUCE_LANES = 128;
constexpr uint32_t SCALAR_LANES = 8;
constexpr uint32_t GAMMA_BETA_SLICE_MARGIN = 8;
constexpr uint32_t FP32_ALIGN_ELEMS = 8;
constexpr uint32_t FP32_RAW_STREAM_PATH = 1;
constexpr uint32_t FP32_INPLACE_PATH = 2;
constexpr uint32_t FP32_SPLIT_GROUP_PATH = 3;
constexpr uint32_t FP32_PIPELINED_STREAM_PATH = 4;
constexpr uint32_t FP32_VECTOR_REDUCE_PATH = 5;
constexpr uint32_t FP32_SPLIT_VECTOR_REDUCE_PATH = 6;
constexpr uint32_t FP32_COMPAT_PATH = 7;
constexpr uint32_t FP32_TILE_REDUCE_PATH = 8;
constexpr uint32_t WORKSPACE_SCALAR_STRIDE = 8;
constexpr uint32_t WHOLE_REDUCE_MASK = 64;
constexpr uint32_t WHOLE_REDUCE_MAX_ROWS = REDUCE_LANES / WHOLE_REDUCE_MASK;

template <typename T, uint32_t schMode>
class GroupNorm {
public:
    __aicore__ inline GroupNorm() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
                                GM_ADDR workspace, GroupNormTilingData* tiling);
    __aicore__ inline void Process();

private:
    // Split compatibility uses the wider reduction lanes while retaining the
    // compatibility affine order; unsplit compatibility keeps its validated
    // reduction tree.
    static constexpr uint32_t kReduceLanes =
        schMode == GROUP_NORM_SCH_FP32_SPLIT_COMPAT ? REDUCE_LANES :
        ((schMode == GROUP_NORM_SCH_FP32_COMPAT || schMode == GROUP_NORM_SCH_FP32_CPG4) ?
         FP32_LEGACY_REDUCE_LANES : REDUCE_LANES);
    static constexpr uint32_t kReduceWorkLanes =
        schMode == GROUP_NORM_SCH_FP32_TILE_REDUCE ? REDUCE_LANES : kReduceLanes;
    __aicore__ inline void ProcessSingleElementGroups();
    __aicore__ inline void ProcessOneGroupSinglePass(uint32_t groupIndex);
    __aicore__ inline void ProcessOneGroupTwoPass(uint32_t groupIndex);
    __aicore__ inline void ProcessOneGroupInPlaceFloat(uint32_t groupIndex);
    __aicore__ inline void ProcessSplitGroupFloat();
    __aicore__ inline void AccumulateFloatRaw(uint64_t groupOffset, uint32_t elements, uint32_t tileLen);
    __aicore__ inline void AccumulateFloatTileReduce(uint64_t groupOffset, uint32_t elements, uint32_t tileLen);
    __aicore__ inline void AccumulateFloatPipelined(uint64_t groupOffset, uint32_t elements, uint32_t tileLen);
    __aicore__ inline void NormalizeFloatRaw(uint64_t groupOffset, uint32_t elements, uint32_t tileLen,
                                             float meanVal, float rstdVal, const LocalTensor<float>& gammaRead,
                                             const LocalTensor<float>& betaRead);
    __aicore__ inline void NormalizeFloatRawSegment(uint64_t groupOffset, uint32_t segmentOffset,
                                                    uint32_t elements, uint32_t tileLen, float meanVal,
                                                    float rstdVal, const LocalTensor<float>& gammaRead,
                                                    const LocalTensor<float>& betaRead);
    __aicore__ inline void NormalizeFloatPipelined(uint64_t groupOffset, uint32_t elements, uint32_t tileLen,
                                                   float meanVal, float rstdVal,
                                                   const LocalTensor<float>& gammaRead,
                                                   const LocalTensor<float>& betaRead);
    __aicore__ inline void AccumulateSumAndSquare(const LocalTensor<float>& src, uint32_t count);
    __aicore__ inline void AccumulateSumAndSquareWholeReduce(const LocalTensor<float>& src, uint32_t count);
    __aicore__ inline void FinalizeMeanVarianceAndRstd(float& meanVal, float& varianceVal, float& rstdVal);
    __aicore__ inline float ReadLocalSum(const LocalTensor<float>& src, uint32_t count);
    __aicore__ inline void NormalizeTile(LocalTensor<float>& dstBuf, const LocalTensor<float>& srcBuf,
                                         uint32_t channelBase, uint32_t offset, uint32_t count, float meanVal,
                                         float rstdVal);
    __aicore__ inline void NormalizeTileCached(LocalTensor<float>& dstBuf, const LocalTensor<float>& srcBuf,
                                               uint32_t offset, uint32_t count, float meanVal, float rstdVal,
                                               const LocalTensor<float>& gammaRead,
                                               const LocalTensor<float>& betaRead);
    __aicore__ inline void NormalizeSegments(LocalTensor<float>& dstBuf, const LocalTensor<float>& srcBuf,
                                              uint32_t offset, uint32_t count, float meanVal, float rstdVal,
                                              const LocalTensor<float>& gammaRead, const LocalTensor<float>& betaRead,
                                              bool gammaOn, bool betaOn, uint32_t parameterBase);
    __aicore__ inline void ScalarNormalize(LocalTensor<float>& dstBuf, const LocalTensor<float>& srcBuf,
                                           uint32_t index, uint32_t count, float meanVal, float scaleVal,
                                           float betaVal);
    __aicore__ inline float LoadScalarAsFloat(GlobalTensor<T>& gm, uint32_t index);
    __aicore__ inline void StoreScalar(GlobalTensor<T>& gm, uint32_t index, float value);
    __aicore__ inline void StoreWorkspaceScalar(uint32_t index, float value);
    __aicore__ inline void StoreWorkspacePair(uint32_t index, float first, float second);
    __aicore__ inline float LoadWorkspaceScalar(uint32_t index);
    __aicore__ inline void LoadWorkspacePair(uint32_t index, float& first, float& second);
    __aicore__ inline void LoadWorkspacePartialPairs(uint32_t index, uint32_t pairCount, float& sum,
                                                     float& squareSum);
    __aicore__ inline void CopyInPad(LocalTensor<T>& dstLocal, uint64_t gmOffset, uint32_t count);
    __aicore__ inline void CopyOutPad(GlobalTensor<T>& gm, uint64_t gmOffset, LocalTensor<T>& srcLocal, uint32_t count);
    __aicore__ inline uint64_t GetGroupOffset(uint32_t groupIndex) const;
    __aicore__ inline uint32_t GetChannelBase(uint32_t groupIndex) const;

private:
    GlobalTensor<T> xGm;
    GlobalTensor<T> gammaGm;
    GlobalTensor<T> betaGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> meanGm;
    GlobalTensor<T> rstdGm;
    GlobalTensor<float> workspaceGm;

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TQue<QuePosition::VECIN, 1> gammaQueue;
    TQue<QuePosition::VECIN, 1> betaQueue;
    TBuf<TPosition::VECCALC> gammaF32Buf;
    TBuf<TPosition::VECCALC> betaF32Buf;
    TBuf<TPosition::VECCALC> xFloatBuf;
    TBuf<TPosition::VECCALC> yFloatBuf;
    TBuf<TPosition::VECIN> xRawBuf;
    TBuf<TPosition::VECOUT> yRawBuf;
    TBuf<TPosition::VECIN> xRawBufAlt;
    TBuf<TPosition::VECOUT> yRawBufAlt;
    TBuf<TPosition::VECCALC> sumAccBuf;
    TBuf<TPosition::VECCALC> sqrAccBuf;
    TBuf<TPosition::VECCALC> redTmpBuf;
    TBuf<TPosition::VECCALC> tileReduceBuf;
    TBuf<TPosition::VECCALC> scalarBuf;

    GroupNormTilingData tilingData;
    uint32_t startGroup{0};
    uint32_t groupCount{0};
};

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean,
                                                   GM_ADDR rstd, GM_ADDR workspace, GroupNormTilingData* tiling)
{
    tilingData = *tiling;

    uint32_t blockIdx = GetBlockIdx();
    groupCount = tilingData.groupPerCore + (blockIdx < tilingData.groupTailCore ? 1 : 0);
    startGroup = blockIdx * tilingData.groupPerCore +
                 (blockIdx < tilingData.groupTailCore ? blockIdx : tilingData.groupTailCore);

    uint64_t totalNum = static_cast<uint64_t>(tilingData.n) * tilingData.c * tilingData.hxw;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum);
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gamma), tilingData.c);
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(beta), tilingData.c);
    meanGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(mean), tilingData.groupNum);
    rstdGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rstd), tilingData.groupNum);
    if (tilingData.reserved == FP32_SPLIT_GROUP_PATH ||
        tilingData.reserved == FP32_SPLIT_VECTOR_REDUCE_PATH) {
        const uint32_t partialCount = tilingData.groupNum * tilingData.splitFactor * WORKSPACE_SCALAR_STRIDE;
        const uint32_t statsCount = tilingData.groupNum * WORKSPACE_SCALAR_STRIDE;
        workspaceGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(GetUserWorkspace(workspace)),
                                    partialCount + statsCount);
    }

    constexpr bool singlePassMode = (schMode == GROUP_NORM_SCH_SMALL_GROUP);
    const uint32_t tileLen = singlePassMode ? tilingData.elementsPerGroup : tilingData.tileLength;
    if constexpr (IsSameType<T, float>::value) {
        if (!singlePassMode && tilingData.reserved != 0) {
            const bool splitStats = tilingData.reserved == FP32_SPLIT_GROUP_PATH ||
                                    tilingData.reserved == FP32_SPLIT_VECTOR_REDUCE_PATH;
            const uint32_t scalarQueueBytes = splitStats ?
                tilingData.splitFactor * WORKSPACE_SCALAR_STRIDE * sizeof(float) : 32U;
            pipe.InitBuffer(inQueue, BUFFER_NUM, scalarQueueBytes);
            pipe.InitBuffer(outQueue, BUFFER_NUM, 32);
            pipe.InitBuffer(xRawBuf, tileLen * sizeof(float));
            if (tilingData.reserved != FP32_INPLACE_PATH && tilingData.reserved != FP32_VECTOR_REDUCE_PATH) {
                pipe.InitBuffer(yRawBuf, tileLen * sizeof(float));
            }
            if (tilingData.reserved == FP32_PIPELINED_STREAM_PATH) {
                pipe.InitBuffer(xRawBufAlt, tileLen * sizeof(float));
                pipe.InitBuffer(yRawBufAlt, tileLen * sizeof(float));
            }
        } else {
            pipe.InitBuffer(inQueue, BUFFER_NUM, tileLen * sizeof(T));
            pipe.InitBuffer(outQueue, BUFFER_NUM, tileLen * sizeof(T));
        }
    } else {
        pipe.InitBuffer(inQueue, BUFFER_NUM, tileLen * sizeof(T));
        pipe.InitBuffer(outQueue, BUFFER_NUM, tileLen * sizeof(T));
    }
    if constexpr (!IsSameType<T, float>::value) {
        pipe.InitBuffer(xFloatBuf, tileLen * sizeof(float));
        if (!singlePassMode && tilingData.elementsPerGroup == 1) {
            pipe.InitBuffer(yFloatBuf, tileLen * sizeof(float));
        }
    }
    pipe.InitBuffer(sumAccBuf, kReduceLanes * sizeof(float));
    pipe.InitBuffer(sqrAccBuf, kReduceLanes * sizeof(float));
    pipe.InitBuffer(redTmpBuf, kReduceWorkLanes * sizeof(float));
    if constexpr (schMode == GROUP_NORM_SCH_FP32_TILE_REDUCE) {
        pipe.InitBuffer(tileReduceBuf, 32);
    }
    pipe.InitBuffer(scalarBuf, 32);
    // A tile never spans more than one group's channel range.  Allocate the
    // parameter queues for that range rather than for the whole data tile.
    // This preserves the original per-tile parameter loads while releasing UB
    // for a larger data tile.
    const uint32_t sliceElems = tilingData.channelsPerGroup + GAMMA_BETA_SLICE_MARGIN;
    uint32_t sliceBytes = sliceElems * sizeof(T);
    sliceBytes = sliceBytes < 32 ? 32 : sliceBytes;
    pipe.InitBuffer(gammaQueue, 1, sliceBytes);
    pipe.InitBuffer(betaQueue, 1, sliceBytes);
    // A2后端不支持bf16/fp16标量直接转float, 需先经向量Cast转到fp32 buffer再标量读取
    if constexpr (!IsSameType<T, float>::value) {
        const uint32_t sliceF32Bytes = sliceElems * sizeof(float);
        pipe.InitBuffer(gammaF32Buf, sliceF32Bytes);
        pipe.InitBuffer(betaF32Buf, sliceF32Bytes);
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::Process()
{
    if (tilingData.elementsPerGroup == 1) {
        ProcessSingleElementGroups();
        return;
    }
    if constexpr (schMode == GROUP_NORM_SCH_SMALL_GROUP) {
        for (uint32_t i = 0; i < groupCount; ++i) {
            ProcessOneGroupSinglePass(startGroup + i);
        }
    } else {
        if constexpr (IsSameType<T, float>::value) {
            if (tilingData.reserved == FP32_SPLIT_GROUP_PATH ||
                tilingData.reserved == FP32_SPLIT_VECTOR_REDUCE_PATH) {
                ProcessSplitGroupFloat();
                return;
            }
        }
        for (uint32_t i = 0; i < groupCount; ++i) {
            ProcessOneGroupTwoPass(startGroup + i);
        }
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::ProcessSingleElementGroups()
{
    const uint32_t start = startGroup;
    const uint32_t end = startGroup + groupCount;
    const uint32_t tileLen = tilingData.tileLength;
    const float rstdVal = 1.0f / sqrt(tilingData.eps);
    const float betaVal0 = tilingData.hasBeta == 0 ? 0.0f : LoadScalarAsFloat(betaGm, 0);
    for (uint32_t offset = start; offset < end; offset += tileLen) {
        uint32_t currentCount = tileLen;
        if (offset + currentCount > end) {
            currentCount = end - offset;
        }
        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        CopyInPad(xLocal, offset, currentCount);
        inQueue.EnQue(xLocal);
        xLocal = inQueue.DeQue<T>();
        CopyOutPad(meanGm, offset, xLocal, currentCount);
        inQueue.FreeTensor(xLocal);

        LocalTensor<T> rstdLocal = outQueue.AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            Duplicate(rstdLocal, rstdVal, currentCount);
        } else {
            LocalTensor<float> rstdFloat = yFloatBuf.Get<float>();
            Duplicate(rstdFloat, rstdVal, currentCount);
            PipeBarrier<PIPE_V>();
            Cast(rstdLocal, rstdFloat, RoundMode::CAST_ROUND, currentCount);
            PipeBarrier<PIPE_V>();
        }
        outQueue.EnQue(rstdLocal);
        rstdLocal = outQueue.DeQue<T>();
        CopyOutPad(rstdGm, offset, rstdLocal, currentCount);
        outQueue.FreeTensor(rstdLocal);

        LocalTensor<T> yLocal = outQueue.AllocTensor<T>();
        if (tilingData.c == 1 || tilingData.hasBeta == 0) {
            if constexpr (IsSameType<T, float>::value) {
                Duplicate(yLocal, betaVal0, currentCount);
            } else {
                LocalTensor<float> yFloat = yFloatBuf.Get<float>();
                Duplicate(yFloat, betaVal0, currentCount);
                PipeBarrier<PIPE_V>();
                Cast(yLocal, yFloat, RoundMode::CAST_ROUND, currentCount);
                PipeBarrier<PIPE_V>();
            }
        } else {
            if constexpr (IsSameType<T, float>::value) {
                for (uint32_t i = 0; i < currentCount; ++i) {
                    const uint32_t channel = (offset + i) % tilingData.c;
                    yLocal.SetValue(i, LoadScalarAsFloat(betaGm, channel));
                }
                event_t eventSMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
                SetFlag<HardEvent::S_MTE3>(eventSMte3);
                WaitFlag<HardEvent::S_MTE3>(eventSMte3);
            } else {
                LocalTensor<float> yFloat = yFloatBuf.Get<float>();
                event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
                SetFlag<HardEvent::V_S>(eventVS);
                WaitFlag<HardEvent::V_S>(eventVS);
                for (uint32_t i = 0; i < currentCount; ++i) {
                    const uint32_t channel = (offset + i) % tilingData.c;
                    yFloat.SetValue(i, LoadScalarAsFloat(betaGm, channel));
                }
                event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
                SetFlag<HardEvent::S_V>(eventSV);
                WaitFlag<HardEvent::S_V>(eventSV);
                Cast(yLocal, yFloat, RoundMode::CAST_ROUND, currentCount);
                PipeBarrier<PIPE_V>();
            }
        }
        outQueue.EnQue(yLocal);
        yLocal = outQueue.DeQue<T>();
        CopyOutPad(yGm, offset, yLocal, currentCount);
        outQueue.FreeTensor(yLocal);
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline uint64_t GroupNorm<T, schMode>::GetGroupOffset(uint32_t groupIndex) const
{
    uint32_t nIndex = groupIndex / tilingData.numGroups;
    uint32_t gIndex = groupIndex % tilingData.numGroups;
    return static_cast<uint64_t>(nIndex) * tilingData.c * tilingData.hxw +
           static_cast<uint64_t>(gIndex) * tilingData.channelsPerGroup * tilingData.hxw;
}

template <typename T, uint32_t schMode>
__aicore__ inline uint32_t GroupNorm<T, schMode>::GetChannelBase(uint32_t groupIndex) const
{
    return (groupIndex % tilingData.numGroups) * tilingData.channelsPerGroup;
}

template <typename T, uint32_t schMode>
__aicore__ inline float GroupNorm<T, schMode>::LoadScalarAsFloat(GlobalTensor<T>& gm, uint32_t index)
{
    LocalTensor<T> scalarLocal = inQueue.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(scalarLocal, gm[index], copyParams, padParams);
    inQueue.EnQue(scalarLocal);
    scalarLocal = inQueue.DeQue<T>();
    float value = 0.0f;
    if constexpr (IsSameType<T, float>::value) {
        value = scalarLocal.GetValue(0);
    } else {
        LocalTensor<float> scalarFloat = scalarBuf.Get<float>();
        Cast(scalarFloat, scalarLocal, RoundMode::CAST_NONE, 1);
        PipeBarrier<PIPE_V>();
        value = ReadLocalSum(scalarFloat, 1);
    }
    inQueue.FreeTensor(scalarLocal);
    return value;
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::StoreScalar(GlobalTensor<T>& gm, uint32_t index, float value)
{
    LocalTensor<T> scalarLocal = outQueue.AllocTensor<T>();
    if constexpr (IsSameType<T, float>::value) {
        Duplicate(scalarLocal, value, 1);
    } else {
        LocalTensor<float> scalarFloat = scalarBuf.Get<float>();
        scalarFloat.SetValue(0, value);
        event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventSV);
        WaitFlag<HardEvent::S_V>(eventSV);
        Cast(scalarLocal, scalarFloat, RoundMode::CAST_ROUND, 1);
        PipeBarrier<PIPE_V>();
    }
    outQueue.EnQue(scalarLocal);
    scalarLocal = outQueue.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPad(gm[index], scalarLocal, copyParams);
    outQueue.FreeTensor(scalarLocal);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::StoreWorkspaceScalar(uint32_t index, float value)
{
    LocalTensor<float> scalarLocal = outQueue.AllocTensor<float>();
    Duplicate(scalarLocal, value, 1);
    outQueue.EnQue(scalarLocal);
    scalarLocal = outQueue.DeQue<float>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPad(workspaceGm[index], scalarLocal, copyParams);
    outQueue.FreeTensor(scalarLocal);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::StoreWorkspacePair(uint32_t index, float first, float second)
{
    LocalTensor<float> pairLocal = outQueue.AllocTensor<float>();
    pairLocal.SetValue(0, first);
    pairLocal.SetValue(1, second);
    event_t scalarReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(scalarReady);
    WaitFlag<HardEvent::S_MTE3>(scalarReady);
    outQueue.EnQue(pairLocal);
    pairLocal = outQueue.DeQue<float>();
    DataCopy(workspaceGm[index], pairLocal, WORKSPACE_SCALAR_STRIDE);
    outQueue.FreeTensor(pairLocal);
}

template <typename T, uint32_t schMode>
__aicore__ inline float GroupNorm<T, schMode>::LoadWorkspaceScalar(uint32_t index)
{
    LocalTensor<float> scalarLocal = inQueue.AllocTensor<float>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    DataCopyPad(scalarLocal, workspaceGm[index], copyParams, padParams);
    inQueue.EnQue(scalarLocal);
    scalarLocal = inQueue.DeQue<float>();
    const float value = scalarLocal.GetValue(0);
    inQueue.FreeTensor(scalarLocal);
    return value;
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::LoadWorkspacePair(uint32_t index, float& first, float& second)
{
    LocalTensor<float> pairLocal = inQueue.AllocTensor<float>();
    DataCopy(pairLocal, workspaceGm[index], WORKSPACE_SCALAR_STRIDE);
    inQueue.EnQue(pairLocal);
    pairLocal = inQueue.DeQue<float>();
    first = pairLocal.GetValue(0);
    second = pairLocal.GetValue(1);
    inQueue.FreeTensor(pairLocal);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::LoadWorkspacePartialPairs(uint32_t index, uint32_t pairCount,
                                                                         float& sum, float& squareSum)
{
    LocalTensor<float> partialsLocal = inQueue.AllocTensor<float>();
    DataCopy(partialsLocal, workspaceGm[index], pairCount * WORKSPACE_SCALAR_STRIDE);
    inQueue.EnQue(partialsLocal);
    partialsLocal = inQueue.DeQue<float>();
    sum = 0.0f;
    squareSum = 0.0f;
    for (uint32_t i = 0; i < pairCount; ++i) {
        sum += partialsLocal.GetValue(i * WORKSPACE_SCALAR_STRIDE);
        squareSum += partialsLocal.GetValue(i * WORKSPACE_SCALAR_STRIDE + 1);
    }
    inQueue.FreeTensor(partialsLocal);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::CopyInPad(LocalTensor<T>& dstLocal, uint64_t gmOffset, uint32_t count)
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(dstLocal, xGm[gmOffset], copyParams, padParams);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::CopyOutPad(GlobalTensor<T>& gm, uint64_t gmOffset,
                                                         LocalTensor<T>& srcLocal, uint32_t count)
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(gm[gmOffset], srcLocal, copyParams);
}

template <typename T, uint32_t schMode>
__aicore__ inline float GroupNorm<T, schMode>::ReadLocalSum(const LocalTensor<float>& src, uint32_t count)
{
    event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventVS);
    WaitFlag<HardEvent::V_S>(eventVS);
    float sum = 0.0f;
    for (uint32_t k = 0; k < count; ++k) {
        sum += src.GetValue(k);
    }
    event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventSV);
    WaitFlag<HardEvent::S_V>(eventSV);
    return sum;
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::AccumulateSumAndSquare(const LocalTensor<float>& src, uint32_t count)
{
    LocalTensor<float> sumAcc = sumAccBuf.Get<float>();
    LocalTensor<float> sqrAcc = sqrAccBuf.Get<float>();
    LocalTensor<float> tmp = redTmpBuf.Get<float>();
    uint32_t offset = 0;
    while (offset < count) {
        uint32_t n = count - offset;
        n = n < kReduceLanes ? n : kReduceLanes;
        Add(sumAcc, sumAcc, src[offset], n);
        Mul(tmp, src[offset], src[offset], n);
        PipeBarrier<PIPE_V>();
        Add(sqrAcc, sqrAcc, tmp, n);
        PipeBarrier<PIPE_V>();
        offset += n;
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::FinalizeMeanVarianceAndRstd(float& meanVal, float& varianceVal,
                                                                          float& rstdVal)
{
    LocalTensor<float> sumAcc = sumAccBuf.Get<float>();
    LocalTensor<float> sqrAcc = sqrAccBuf.Get<float>();
    if constexpr (schMode == GROUP_NORM_SCH_FP32_TILE_REDUCE) {
        const float sum = ReadLocalSum(sumAcc, 1);
        const float squareSum = ReadLocalSum(sqrAcc, 1);
        meanVal = sum * tilingData.invElementsPerGroup;
        varianceVal = squareSum * tilingData.invElementsPerGroup - meanVal * meanVal;
        varianceVal = varianceVal < 0.0f ? 0.0f : varianceVal;
        rstdVal = 1.0f / sqrt(varianceVal + tilingData.eps);
        return;
    }
    uint32_t lanes = kReduceLanes;
    while (lanes > SCALAR_LANES) {
        lanes >>= 1;
        Add(sumAcc, sumAcc, sumAcc[lanes], lanes);
        Add(sqrAcc, sqrAcc, sqrAcc[lanes], lanes);
        PipeBarrier<PIPE_V>();
    }
    const float sum = ReadLocalSum(sumAcc, SCALAR_LANES);
    const float squareSum = ReadLocalSum(sqrAcc, SCALAR_LANES);
    meanVal = sum * tilingData.invElementsPerGroup;
    varianceVal = squareSum * tilingData.invElementsPerGroup - meanVal * meanVal;
    varianceVal = varianceVal < 0.0f ? 0.0f : varianceVal;
    rstdVal = 1.0f / sqrt(varianceVal + tilingData.eps);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::ScalarNormalize(LocalTensor<float>& dstBuf,
                                                              const LocalTensor<float>& srcBuf, uint32_t index,
                                                              uint32_t count, float meanVal, float scaleVal,
                                                              float betaVal)
{
    event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventVS);
    WaitFlag<HardEvent::V_S>(eventVS);
    for (uint32_t k = 0; k < count; ++k) {
        const float v = srcBuf.GetValue(index + k);
        dstBuf.SetValue(index + k, (v - meanVal) * scaleVal + betaVal);
    }
    event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventSV);
    WaitFlag<HardEvent::S_V>(eventSV);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::NormalizeSegments(LocalTensor<float>& dstBuf,
                                                                const LocalTensor<float>& srcBuf, uint32_t offset,
                                                                uint32_t count, float meanVal, float rstdVal,
                                                                const LocalTensor<float>& gammaRead,
                                                                const LocalTensor<float>& betaRead, bool gammaOn,
                                                                bool betaOn, uint32_t parameterBase)
{
    const uint32_t hxw = tilingData.hxw;
    const bool rowAligned = (hxw % FP32_ALIGN_ELEMS) == 0;
    uint32_t i = 0;
    while (i < count) {
        const uint32_t channelInGroup = (offset + i) / hxw;
        const uint32_t nextRow = (channelInGroup + 1) * hxw;
        const uint32_t segEnd = (nextRow - offset < count) ? (nextRow - offset) : count;
        const float gammaVal = gammaOn ? gammaRead.GetValue(channelInGroup - parameterBase) : 1.0f;
        const float betaVal = betaOn ? betaRead.GetValue(channelInGroup - parameterBase) : 0.0f;
        const float scaleVal = rstdVal * gammaVal;
        const float biasVal = betaVal - meanVal * scaleVal;
        uint32_t vecStart = i;
        if (!rowAligned) {
            while (vecStart < segEnd && (((offset + vecStart) & (FP32_ALIGN_ELEMS - 1U)) != 0)) {
                vecStart++;
            }
            if (vecStart > i) {
                ScalarNormalize(dstBuf, srcBuf, i, vecStart - i, meanVal, scaleVal, betaVal);
            }
        }
        if (vecStart < segEnd) {
            if constexpr (schMode == GROUP_NORM_SCH_FP32_COMPAT || schMode == GROUP_NORM_SCH_FP32_CPG4 ||
                          schMode == GROUP_NORM_SCH_FP32_SPLIT_COMPAT ||
                          schMode == GROUP_NORM_SCH_FP32_TILE_REDUCE) {
                Adds(dstBuf[vecStart], srcBuf[vecStart], -meanVal, segEnd - vecStart);
                PipeBarrier<PIPE_V>();
                Muls(dstBuf[vecStart], dstBuf[vecStart], scaleVal, segEnd - vecStart);
                PipeBarrier<PIPE_V>();
                Adds(dstBuf[vecStart], dstBuf[vecStart], betaVal, segEnd - vecStart);
            } else if (tilingData.reserved == FP32_COMPAT_PATH) {
                // Keep a runtime fallback for old cached tiling records.
                Adds(dstBuf[vecStart], srcBuf[vecStart], -meanVal, segEnd - vecStart);
                PipeBarrier<PIPE_V>();
                Muls(dstBuf[vecStart], dstBuf[vecStart], scaleVal, segEnd - vecStart);
                PipeBarrier<PIPE_V>();
                Adds(dstBuf[vecStart], dstBuf[vecStart], betaVal, segEnd - vecStart);
            } else {
                Muls(dstBuf[vecStart], srcBuf[vecStart], scaleVal, segEnd - vecStart);
                PipeBarrier<PIPE_V>();
                Adds(dstBuf[vecStart], dstBuf[vecStart], biasVal, segEnd - vecStart);
            }
        }
        i = segEnd;
        // The completion event issued by the caller orders the final vector
        // segment before MTE3. Keep the barrier only between channel rows.
        if (i < count && schMode != GROUP_NORM_SCH_FP32_INPLACE) {
            PipeBarrier<PIPE_V>();
        }
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::NormalizeTile(LocalTensor<float>& dstBuf,
                                                            const LocalTensor<float>& srcBuf, uint32_t channelBase,
                                                            uint32_t offset, uint32_t count, float meanVal,
                                                            float rstdVal)
{
    const uint32_t hxw = tilingData.hxw;
    const bool gammaOn = tilingData.hasGamma != 0;
    const bool betaOn = tilingData.hasBeta != 0;
    const uint32_t chStart = offset / hxw;
    const uint32_t chEnd = (offset + count - 1) / hxw;
    const uint32_t sliceCount = chEnd - chStart + 1;

    LocalTensor<T> gammaLocal = gammaQueue.AllocTensor<T>();
    LocalTensor<T> betaLocal = betaQueue.AllocTensor<T>();
    DataCopyExtParams copyParams{1, sliceCount * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    if (gammaOn) {
        DataCopyPad(gammaLocal, gammaGm[channelBase + chStart], copyParams, padParams);
    }
    if (betaOn) {
        DataCopyPad(betaLocal, betaGm[channelBase + chStart], copyParams, padParams);
    }
    gammaQueue.EnQue(gammaLocal);
    betaQueue.EnQue(betaLocal);
    gammaLocal = gammaQueue.DeQue<T>();
    betaLocal = betaQueue.DeQue<T>();

    if constexpr (IsSameType<T, float>::value) {
        NormalizeSegments(dstBuf, srcBuf, offset, count, meanVal, rstdVal, gammaLocal, betaLocal, gammaOn, betaOn,
                          chStart);
    } else {
        LocalTensor<float> gammaF32 = gammaF32Buf.Get<float>();
        LocalTensor<float> betaF32 = betaF32Buf.Get<float>();
        if (gammaOn) {
            Cast(gammaF32, gammaLocal, RoundMode::CAST_NONE, sliceCount);
        }
        if (betaOn) {
            Cast(betaF32, betaLocal, RoundMode::CAST_NONE, sliceCount);
        }
        PipeBarrier<PIPE_V>();
        event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventVS);
        WaitFlag<HardEvent::V_S>(eventVS);
        NormalizeSegments(dstBuf, srcBuf, offset, count, meanVal, rstdVal, gammaF32, betaF32, gammaOn, betaOn,
                          chStart);
        event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventSV);
        WaitFlag<HardEvent::S_V>(eventSV);
    }

    gammaQueue.FreeTensor(gammaLocal);
    betaQueue.FreeTensor(betaLocal);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::NormalizeTileCached(LocalTensor<float>& dstBuf,
                                                                  const LocalTensor<float>& srcBuf, uint32_t offset,
                                                                  uint32_t count, float meanVal, float rstdVal,
                                                                  const LocalTensor<float>& gammaRead,
                                                                  const LocalTensor<float>& betaRead)
{
    NormalizeSegments(dstBuf, srcBuf, offset, count, meanVal, rstdVal, gammaRead, betaRead,
                      tilingData.hasGamma != 0, tilingData.hasBeta != 0, 0);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::ProcessOneGroupSinglePass(uint32_t groupIndex)
{
    const uint32_t elements = tilingData.elementsPerGroup;
    const uint32_t channelBase = GetChannelBase(groupIndex);
    const uint64_t groupOffset = GetGroupOffset(groupIndex);
    LocalTensor<float> sumAcc = sumAccBuf.Get<float>();
    LocalTensor<float> sqrAcc = sqrAccBuf.Get<float>();
    Duplicate(sumAcc, 0.0f, kReduceLanes);
    PipeBarrier<PIPE_V>();
    Duplicate(sqrAcc, 0.0f, kReduceLanes);
    PipeBarrier<PIPE_V>();

    LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
    CopyInPad(xLocal, groupOffset, elements);
    inQueue.EnQue(xLocal);
    xLocal = inQueue.DeQue<T>();

    float meanVal = 0.0f;
    float varianceVal = 0.0f;
    float rstdVal = 0.0f;
    if constexpr (IsSameType<T, float>::value) {
        AccumulateSumAndSquare(xLocal, elements);
        FinalizeMeanVarianceAndRstd(meanVal, varianceVal, rstdVal);
        StoreScalar(meanGm, groupIndex, meanVal);
        StoreScalar(rstdGm, groupIndex, rstdVal);
        LocalTensor<float> yLocal = outQueue.AllocTensor<float>();
        NormalizeTile(yLocal, xLocal, channelBase, 0, elements, meanVal, rstdVal);
        outQueue.EnQue(yLocal);
        yLocal = outQueue.DeQue<float>();
        CopyOutPad(yGm, groupOffset, yLocal, elements);
        outQueue.FreeTensor(yLocal);
        inQueue.FreeTensor(xLocal);
    } else {
        LocalTensor<float> xFloat = xFloatBuf.Get<float>();
        Cast(xFloat, xLocal, RoundMode::CAST_NONE, elements);
        PipeBarrier<PIPE_V>();
        inQueue.FreeTensor(xLocal);
        AccumulateSumAndSquare(xFloat, elements);
        FinalizeMeanVarianceAndRstd(meanVal, varianceVal, rstdVal);
        StoreScalar(meanGm, groupIndex, meanVal);
        StoreScalar(rstdGm, groupIndex, rstdVal);
        LocalTensor<T> yLocal = outQueue.AllocTensor<T>();
        NormalizeTile(xFloat, xFloat, channelBase, 0, elements, meanVal, rstdVal);
        Cast(yLocal, xFloat, RoundMode::CAST_ROUND, elements);
        PipeBarrier<PIPE_V>();
        outQueue.EnQue(yLocal);
        yLocal = outQueue.DeQue<T>();
        CopyOutPad(yGm, groupOffset, yLocal, elements);
        outQueue.FreeTensor(yLocal);
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::AccumulateSumAndSquareWholeReduce(
    const LocalTensor<float>& src, uint32_t count)
{
    AccumulateSumAndSquare(src, count);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::AccumulateFloatRaw(uint64_t groupOffset, uint32_t elements,
                                                                 uint32_t tileLen)
{
    if constexpr (schMode == GROUP_NORM_SCH_FP32_TILE_REDUCE) {
        AccumulateFloatTileReduce(groupOffset, elements, tileLen);
        return;
    }
    LocalTensor<float> xLocal = xRawBuf.Get<float>();
    const event_t copyReady = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
    const event_t bufferFree = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
    const uint32_t tileCount = (elements + tileLen - 1) / tileLen;
    for (uint32_t tileIndex = 0; tileIndex < tileCount; ++tileIndex) {
        uint32_t count = tileLen;
        const uint64_t offset = static_cast<uint64_t>(tileIndex) * tileLen;
        if (offset + count > elements) {
            count = static_cast<uint32_t>(elements - offset);
        }
        if (tileIndex != 0) {
            WaitFlag<HardEvent::V_MTE2>(bufferFree);
        }
        const uint64_t gmOffset = groupOffset + offset;
        if ((gmOffset & (FP32_ALIGN_ELEMS - 1U)) == 0 && (count & (FP32_ALIGN_ELEMS - 1U)) == 0) {
            DataCopy(xLocal, xGm[gmOffset], count);
        } else {
            CopyInPad(xLocal, gmOffset, count);
        }
        SetFlag<HardEvent::MTE2_V>(copyReady);
        WaitFlag<HardEvent::MTE2_V>(copyReady);
        if (tilingData.reserved == FP32_SPLIT_VECTOR_REDUCE_PATH) {
            AccumulateSumAndSquareWholeReduce(xLocal, count);
        } else {
            AccumulateSumAndSquare(xLocal, count);
        }
        SetFlag<HardEvent::V_MTE2>(bufferFree);
    }
    WaitFlag<HardEvent::V_MTE2>(bufferFree);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(copyReady);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(bufferFree);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::AccumulateFloatTileReduce(uint64_t groupOffset, uint32_t elements,
                                                                         uint32_t tileLen)
{
    LocalTensor<float> xLocal = xRawBuf.Get<float>();
    LocalTensor<float> squareLocal = yRawBuf.Get<float>();
    LocalTensor<float> tileSum = tileReduceBuf.Get<float>();
    LocalTensor<float> reduceWork = redTmpBuf.Get<float>();
    LocalTensor<float> sumAcc = sumAccBuf.Get<float>();
    LocalTensor<float> sqrAcc = sqrAccBuf.Get<float>();
    const event_t copyReady = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
    const event_t bufferFree = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
    const uint32_t tileCount = (elements + tileLen - 1) / tileLen;
    for (uint32_t tileIndex = 0; tileIndex < tileCount; ++tileIndex) {
        uint32_t count = tileLen;
        const uint64_t offset = static_cast<uint64_t>(tileIndex) * tileLen;
        if (offset + count > elements) {
            count = static_cast<uint32_t>(elements - offset);
        }
        if (tileIndex != 0) {
            WaitFlag<HardEvent::V_MTE2>(bufferFree);
        }
        const uint64_t gmOffset = groupOffset + offset;
        if ((gmOffset & (FP32_ALIGN_ELEMS - 1U)) == 0 && (count & (FP32_ALIGN_ELEMS - 1U)) == 0) {
            DataCopy(xLocal, xGm[gmOffset], count);
        } else {
            CopyInPad(xLocal, gmOffset, count);
        }
        SetFlag<HardEvent::MTE2_V>(copyReady);
        WaitFlag<HardEvent::MTE2_V>(copyReady);

        // Reduce the input and its square to one scalar per tile.  The
        // compatibility templates still use the same raw GM tile order; only
        // the vector reduction primitive changes.
        ReduceSum(tileSum, xLocal, reduceWork, count);
        PipeBarrier<PIPE_V>();
        Add(sumAcc, sumAcc, tileSum, 1);
        PipeBarrier<PIPE_V>();
        Mul(squareLocal, xLocal, xLocal, count);
        PipeBarrier<PIPE_V>();
        ReduceSum(tileSum, squareLocal, reduceWork, count);
        PipeBarrier<PIPE_V>();
        Add(sqrAcc, sqrAcc, tileSum, 1);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(bufferFree);
    }
    WaitFlag<HardEvent::V_MTE2>(bufferFree);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(copyReady);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(bufferFree);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::AccumulateFloatPipelined(uint64_t groupOffset, uint32_t elements,
                                                                        uint32_t tileLen)
{
    LocalTensor<float> x0 = xRawBuf.Get<float>();
    LocalTensor<float> x1 = yRawBuf.Get<float>();
    const event_t ready0 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
    const event_t ready1 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
    const event_t free0 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
    const event_t free1 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
    const uint32_t tileCount = (elements + tileLen - 1) / tileLen;

    uint32_t firstCount = tileLen < elements ? tileLen : elements;
    if ((groupOffset & (FP32_ALIGN_ELEMS - 1U)) == 0 && (firstCount & (FP32_ALIGN_ELEMS - 1U)) == 0) {
        DataCopy(x0, xGm[groupOffset], firstCount);
    } else {
        CopyInPad(x0, groupOffset, firstCount);
    }
    SetFlag<HardEvent::MTE2_V>(ready0);
    for (uint32_t tileIndex = 0; tileIndex < tileCount; ++tileIndex) {
        const uint64_t offset = static_cast<uint64_t>(tileIndex) * tileLen;
        const uint32_t count = offset + tileLen > elements ? static_cast<uint32_t>(elements - offset) : tileLen;
        const bool firstBuffer = (tileIndex & 1U) == 0;
        if (firstBuffer) {
            WaitFlag<HardEvent::MTE2_V>(ready0);
        } else {
            WaitFlag<HardEvent::MTE2_V>(ready1);
        }

        if (tileIndex + 1 < tileCount) {
            const uint32_t nextIndex = tileIndex + 1;
            const uint64_t nextOffset = static_cast<uint64_t>(nextIndex) * tileLen;
            const uint32_t nextCount = nextOffset + tileLen > elements ?
                                           static_cast<uint32_t>(elements - nextOffset) : tileLen;
            if ((nextIndex & 1U) == 0) {
                if (nextIndex >= 2) {
                    WaitFlag<HardEvent::V_MTE2>(free0);
                }
                const uint64_t gmOffset = groupOffset + nextOffset;
                if ((gmOffset & (FP32_ALIGN_ELEMS - 1U)) == 0 &&
                    (nextCount & (FP32_ALIGN_ELEMS - 1U)) == 0) {
                    DataCopy(x0, xGm[gmOffset], nextCount);
                } else {
                    CopyInPad(x0, gmOffset, nextCount);
                }
                SetFlag<HardEvent::MTE2_V>(ready0);
            } else {
                if (nextIndex >= 2) {
                    WaitFlag<HardEvent::V_MTE2>(free1);
                }
                const uint64_t gmOffset = groupOffset + nextOffset;
                if ((gmOffset & (FP32_ALIGN_ELEMS - 1U)) == 0 &&
                    (nextCount & (FP32_ALIGN_ELEMS - 1U)) == 0) {
                    DataCopy(x1, xGm[gmOffset], nextCount);
                } else {
                    CopyInPad(x1, gmOffset, nextCount);
                }
                SetFlag<HardEvent::MTE2_V>(ready1);
            }
        }

        if (firstBuffer) {
            AccumulateSumAndSquare(x0, count);
            SetFlag<HardEvent::V_MTE2>(free0);
        } else {
            AccumulateSumAndSquare(x1, count);
            SetFlag<HardEvent::V_MTE2>(free1);
        }
    }
    if ((tileCount & 1U) == 0) {
        WaitFlag<HardEvent::V_MTE2>(free1);
    } else {
        WaitFlag<HardEvent::V_MTE2>(free0);
    }
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(ready0);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(ready1);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(free0);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(free1);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::NormalizeFloatRaw(
    uint64_t groupOffset, uint32_t elements, uint32_t tileLen, float meanVal, float rstdVal,
    const LocalTensor<float>& gammaRead, const LocalTensor<float>& betaRead)
{
    NormalizeFloatRawSegment(groupOffset, 0, elements, tileLen, meanVal, rstdVal, gammaRead, betaRead);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::NormalizeFloatRawSegment(
    uint64_t groupOffset, uint32_t segmentOffset, uint32_t elements, uint32_t tileLen, float meanVal,
    float rstdVal, const LocalTensor<float>& gammaRead, const LocalTensor<float>& betaRead)
{
    LocalTensor<float> xLocal = xRawBuf.Get<float>();
    LocalTensor<float> yLocal = yRawBuf.Get<float>();
    const event_t copyReady = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
    const event_t xBufferFree = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
    const event_t vectorDone = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
    const event_t yBufferFree = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
    const uint32_t tileCount = (elements + tileLen - 1) / tileLen;
    for (uint32_t tileIndex = 0; tileIndex < tileCount; ++tileIndex) {
        uint32_t count = tileLen;
        const uint64_t offset = static_cast<uint64_t>(tileIndex) * tileLen;
        if (offset + count > elements) {
            count = static_cast<uint32_t>(elements - offset);
        }
        if (tileIndex != 0) {
            WaitFlag<HardEvent::V_MTE2>(xBufferFree);
            WaitFlag<HardEvent::MTE3_MTE2>(yBufferFree);
        }
        const uint64_t gmOffset = groupOffset + segmentOffset + offset;
        if ((gmOffset & (FP32_ALIGN_ELEMS - 1U)) == 0 && (count & (FP32_ALIGN_ELEMS - 1U)) == 0) {
            DataCopy(xLocal, xGm[gmOffset], count);
        } else {
            CopyInPad(xLocal, gmOffset, count);
        }
        SetFlag<HardEvent::MTE2_V>(copyReady);
        WaitFlag<HardEvent::MTE2_V>(copyReady);
        NormalizeTileCached(yLocal, xLocal, segmentOffset + static_cast<uint32_t>(offset), count, meanVal, rstdVal,
                            gammaRead, betaRead);
        SetFlag<HardEvent::V_MTE3>(vectorDone);
        WaitFlag<HardEvent::V_MTE3>(vectorDone);
        if ((gmOffset & (FP32_ALIGN_ELEMS - 1U)) == 0 && (count & (FP32_ALIGN_ELEMS - 1U)) == 0) {
            DataCopy(yGm[gmOffset], yLocal, count);
        } else {
            CopyOutPad(yGm, gmOffset, yLocal, count);
        }
        SetFlag<HardEvent::V_MTE2>(xBufferFree);
        SetFlag<HardEvent::MTE3_MTE2>(yBufferFree);
    }
    WaitFlag<HardEvent::V_MTE2>(xBufferFree);
    WaitFlag<HardEvent::MTE3_MTE2>(yBufferFree);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(copyReady);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(xBufferFree);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(vectorDone);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(yBufferFree);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::NormalizeFloatPipelined(
    uint64_t groupOffset, uint32_t elements, uint32_t tileLen, float meanVal, float rstdVal,
    const LocalTensor<float>& gammaRead, const LocalTensor<float>& betaRead)
{
    LocalTensor<float> x0 = xRawBuf.Get<float>();
    LocalTensor<float> x1 = xRawBufAlt.Get<float>();
    LocalTensor<float> y0 = yRawBuf.Get<float>();
    LocalTensor<float> y1 = yRawBufAlt.Get<float>();
    const event_t xReady0 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
    const event_t xReady1 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
    const event_t xFree0 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
    const event_t xFree1 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
    const event_t yReady0 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
    const event_t yReady1 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
    const event_t yFree0 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
    const event_t yFree1 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
    const uint32_t tileCount = (elements + tileLen - 1) / tileLen;

    const uint32_t firstCount = tileLen < elements ? tileLen : elements;
    CopyInPad(x0, groupOffset, firstCount);
    SetFlag<HardEvent::MTE2_V>(xReady0);
    for (uint32_t tileIndex = 0; tileIndex < tileCount; ++tileIndex) {
        const uint64_t offset = static_cast<uint64_t>(tileIndex) * tileLen;
        const uint32_t count = offset + tileLen > elements ? static_cast<uint32_t>(elements - offset) : tileLen;
        const bool firstBuffer = (tileIndex & 1U) == 0;
        if (firstBuffer) {
            WaitFlag<HardEvent::MTE2_V>(xReady0);
        } else {
            WaitFlag<HardEvent::MTE2_V>(xReady1);
        }

        if (tileIndex + 1 < tileCount) {
            const uint32_t nextIndex = tileIndex + 1;
            const uint64_t nextOffset = static_cast<uint64_t>(nextIndex) * tileLen;
            const uint32_t nextCount = nextOffset + tileLen > elements ?
                                           static_cast<uint32_t>(elements - nextOffset) : tileLen;
            if ((nextIndex & 1U) == 0) {
                if (nextIndex >= 2) {
                    WaitFlag<HardEvent::V_MTE2>(xFree0);
                }
                CopyInPad(x0, groupOffset + nextOffset, nextCount);
                SetFlag<HardEvent::MTE2_V>(xReady0);
            } else {
                if (nextIndex >= 2) {
                    WaitFlag<HardEvent::V_MTE2>(xFree1);
                }
                CopyInPad(x1, groupOffset + nextOffset, nextCount);
                SetFlag<HardEvent::MTE2_V>(xReady1);
            }
        }

        if (tileIndex != 0) {
            const uint32_t previousIndex = tileIndex - 1;
            const uint64_t previousOffset = static_cast<uint64_t>(previousIndex) * tileLen;
            const uint32_t previousCount = previousOffset + tileLen > elements ?
                                               static_cast<uint32_t>(elements - previousOffset) : tileLen;
            if ((previousIndex & 1U) == 0) {
                WaitFlag<HardEvent::V_MTE3>(yReady0);
                CopyOutPad(yGm, groupOffset + previousOffset, y0, previousCount);
                SetFlag<HardEvent::MTE3_MTE2>(yFree0);
            } else {
                WaitFlag<HardEvent::V_MTE3>(yReady1);
                CopyOutPad(yGm, groupOffset + previousOffset, y1, previousCount);
                SetFlag<HardEvent::MTE3_MTE2>(yFree1);
            }
        }
        if (tileIndex >= 2) {
            if (firstBuffer) {
                WaitFlag<HardEvent::MTE3_MTE2>(yFree0);
            } else {
                WaitFlag<HardEvent::MTE3_MTE2>(yFree1);
            }
        }

        if (firstBuffer) {
            NormalizeTileCached(y0, x0, static_cast<uint32_t>(offset), count, meanVal, rstdVal, gammaRead,
                                betaRead);
            SetFlag<HardEvent::V_MTE2>(xFree0);
            SetFlag<HardEvent::V_MTE3>(yReady0);
        } else {
            NormalizeTileCached(y1, x1, static_cast<uint32_t>(offset), count, meanVal, rstdVal, gammaRead,
                                betaRead);
            SetFlag<HardEvent::V_MTE2>(xFree1);
            SetFlag<HardEvent::V_MTE3>(yReady1);
        }
    }
    const uint32_t lastIndex = tileCount - 1;
    const uint64_t lastOffset = static_cast<uint64_t>(lastIndex) * tileLen;
    const uint32_t lastCount = lastOffset + tileLen > elements ? static_cast<uint32_t>(elements - lastOffset) : tileLen;
    if ((lastIndex & 1U) == 0) {
        WaitFlag<HardEvent::V_MTE3>(yReady0);
        CopyOutPad(yGm, groupOffset + lastOffset, y0, lastCount);
        SetFlag<HardEvent::MTE3_MTE2>(yFree0);
        WaitFlag<HardEvent::MTE3_MTE2>(yFree0);
    } else {
        WaitFlag<HardEvent::V_MTE3>(yReady1);
        CopyOutPad(yGm, groupOffset + lastOffset, y1, lastCount);
        SetFlag<HardEvent::MTE3_MTE2>(yFree1);
        WaitFlag<HardEvent::MTE3_MTE2>(yFree1);
    }
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(xReady0);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(xReady1);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(xFree0);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(xFree1);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(yReady0);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(yReady1);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(yFree0);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(yFree1);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::ProcessSplitGroupFloat()
{
    const uint32_t split = tilingData.splitFactor;
    const uint32_t outputSplit = tilingData.outputSplitFactor;
    const uint32_t blockIdx = GetBlockIdx();
    const uint32_t statsBlockNum = tilingData.groupNum * split;
    // Extra cores wait through the statistics barriers, then join the output pass.
    const bool isStatsWorker = blockIdx < statsBlockNum;
    if (isStatsWorker) {
        const uint32_t groupIndex = blockIdx / split;
        const uint32_t splitIndex = blockIdx % split;
        const uint32_t channelStart = tilingData.channelsPerGroup * splitIndex / split;
        const uint32_t channelEnd = tilingData.channelsPerGroup * (splitIndex + 1) / split;
        const uint32_t segmentOffset = channelStart * tilingData.hxw;
        const uint32_t segmentElements = (channelEnd - channelStart) * tilingData.hxw;
        const uint64_t groupOffset = GetGroupOffset(groupIndex);
        const uint32_t partialBase = (groupIndex * split + splitIndex) * WORKSPACE_SCALAR_STRIDE;
        LocalTensor<float> sumAcc = sumAccBuf.Get<float>();
        LocalTensor<float> sqrAcc = sqrAccBuf.Get<float>();
        Duplicate(sumAcc, 0.0f, kReduceLanes);
        PipeBarrier<PIPE_V>();
        Duplicate(sqrAcc, 0.0f, kReduceLanes);
        PipeBarrier<PIPE_V>();
        AccumulateFloatRaw(groupOffset + segmentOffset, segmentElements, tilingData.tileLength);

        uint32_t lanes = kReduceLanes;
        while (lanes > SCALAR_LANES) {
            lanes >>= 1;
            Add(sumAcc, sumAcc, sumAcc[lanes], lanes);
            Add(sqrAcc, sqrAcc, sqrAcc[lanes], lanes);
            PipeBarrier<PIPE_V>();
        }
        const float partialSum = ReadLocalSum(sumAcc, SCALAR_LANES);
        const float partialSquareSum = ReadLocalSum(sqrAcc, SCALAR_LANES);
        StoreWorkspacePair(partialBase, partialSum, partialSquareSum);
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    PipeBarrier<PIPE_ALL>();

    const uint32_t groupIndex = blockIdx / outputSplit;
    const uint32_t outputSplitIndex = blockIdx % outputSplit;
    const uint32_t segmentOffset = static_cast<uint32_t>(
        static_cast<uint64_t>(tilingData.elementsPerGroup) * outputSplitIndex / outputSplit);
    const uint32_t segmentEnd = static_cast<uint32_t>(
        static_cast<uint64_t>(tilingData.elementsPerGroup) * (outputSplitIndex + 1) / outputSplit);
    const uint32_t segmentElements = segmentEnd - segmentOffset;
    const uint64_t groupOffset = GetGroupOffset(groupIndex);
    const uint32_t partialBase = groupIndex * split * WORKSPACE_SCALAR_STRIDE;
    float sum = 0.0f;
    float squareSum = 0.0f;
    LoadWorkspacePartialPairs(partialBase, split, sum, squareSum);
    const float meanVal = sum * tilingData.invElementsPerGroup;
    float varianceVal = squareSum * tilingData.invElementsPerGroup - meanVal * meanVal;
    varianceVal = varianceVal < 0.0f ? 0.0f : varianceVal;
    const float rstdVal = 1.0f / sqrt(varianceVal + tilingData.eps);
    if (outputSplitIndex == 0) {
        StoreScalar(meanGm, groupIndex, meanVal);
        StoreScalar(rstdGm, groupIndex, rstdVal);
    }
    const uint32_t channelBase = GetChannelBase(groupIndex);
    LocalTensor<float> gammaLocal = gammaQueue.AllocTensor<float>();
    LocalTensor<float> betaLocal = betaQueue.AllocTensor<float>();
    DataCopyExtParams paramCopy{1, tilingData.channelsPerGroup * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    if (tilingData.hasGamma != 0) {
        DataCopyPad(gammaLocal, gammaGm[channelBase], paramCopy, padParams);
    }
    if (tilingData.hasBeta != 0) {
        DataCopyPad(betaLocal, betaGm[channelBase], paramCopy, padParams);
    }
    gammaQueue.EnQue(gammaLocal);
    betaQueue.EnQue(betaLocal);
    gammaLocal = gammaQueue.DeQue<float>();
    betaLocal = betaQueue.DeQue<float>();
    event_t paramReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(paramReady);
    WaitFlag<HardEvent::MTE2_V>(paramReady);
    NormalizeFloatRawSegment(groupOffset, segmentOffset, segmentElements, tilingData.tileLength, meanVal, rstdVal,
                             gammaLocal, betaLocal);
    gammaQueue.FreeTensor(gammaLocal);
    betaQueue.FreeTensor(betaLocal);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::ProcessOneGroupTwoPass(uint32_t groupIndex)
{
    if constexpr (IsSameType<T, float>::value) {
        if (tilingData.reserved == FP32_INPLACE_PATH ||
            tilingData.reserved == FP32_VECTOR_REDUCE_PATH) {
            ProcessOneGroupInPlaceFloat(groupIndex);
            return;
        }
    }

    const uint32_t elements = tilingData.elementsPerGroup;
    const uint32_t tileLen = tilingData.tileLength;
    const uint32_t channelBase = GetChannelBase(groupIndex);
    const uint64_t groupOffset = GetGroupOffset(groupIndex);
    LocalTensor<float> sumAcc = sumAccBuf.Get<float>();
    LocalTensor<float> sqrAcc = sqrAccBuf.Get<float>();
    Duplicate(sumAcc, 0.0f, kReduceLanes);
    PipeBarrier<PIPE_V>();
    Duplicate(sqrAcc, 0.0f, kReduceLanes);
    PipeBarrier<PIPE_V>();

    if constexpr (IsSameType<T, float>::value) {
        if (tilingData.reserved != 0) {
            if (tilingData.reserved == FP32_PIPELINED_STREAM_PATH) {
                AccumulateFloatPipelined(groupOffset, elements, tileLen);
            } else {
                // The regular raw path intentionally uses one buffer.  Its
                // event chain has no cross-buffer cycle, which is important
                // for short tails and avoids a deadlock on A2.
                AccumulateFloatRaw(groupOffset, elements, tileLen);
            }
        } else {
            for (uint64_t offset = 0; offset < elements; offset += tileLen) {
                uint32_t count = tileLen;
                if (offset + count > elements) {
                    count = static_cast<uint32_t>(elements - offset);
                }
                LocalTensor<float> xLocal = inQueue.AllocTensor<float>();
                CopyInPad(xLocal, groupOffset + offset, count);
                inQueue.EnQue(xLocal);
                xLocal = inQueue.DeQue<float>();
                AccumulateSumAndSquare(xLocal, count);
                inQueue.FreeTensor(xLocal);
            }
        }
    } else {
        for (uint64_t offset = 0; offset < elements; offset += tileLen) {
            uint32_t count = tileLen;
            if (offset + count > elements) {
                count = static_cast<uint32_t>(elements - offset);
            }
            LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
            CopyInPad(xLocal, groupOffset + offset, count);
            inQueue.EnQue(xLocal);
            xLocal = inQueue.DeQue<T>();
            LocalTensor<float> xFloat = xFloatBuf.Get<float>();
            Cast(xFloat, xLocal, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            inQueue.FreeTensor(xLocal);
            AccumulateSumAndSquare(xFloat, count);
        }
    }

    float meanVal = 0.0f;
    float varianceVal = 0.0f;
    float rstdVal = 0.0f;
    FinalizeMeanVarianceAndRstd(meanVal, varianceVal, rstdVal);
    StoreScalar(meanGm, groupIndex, meanVal);
    StoreScalar(rstdGm, groupIndex, rstdVal);

    if constexpr (IsSameType<T, float>::value) {
        if (tilingData.reserved != 0) {
            const uint32_t channels = tilingData.channelsPerGroup;
            LocalTensor<float> gammaLocal = gammaQueue.AllocTensor<float>();
            LocalTensor<float> betaLocal = betaQueue.AllocTensor<float>();
            DataCopyExtParams paramCopy{1, channels * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
            if (tilingData.hasGamma != 0) {
                DataCopyPad(gammaLocal, gammaGm[channelBase], paramCopy, padParams);
            }
            if (tilingData.hasBeta != 0) {
                DataCopyPad(betaLocal, betaGm[channelBase], paramCopy, padParams);
            }
            gammaQueue.EnQue(gammaLocal);
            betaQueue.EnQue(betaLocal);
            gammaLocal = gammaQueue.DeQue<float>();
            betaLocal = betaQueue.DeQue<float>();
            // The parameter queues use MTE2 -> V synchronization.  Without an
            // explicit wait, the first tile can observe stale UB contents when
            // the preceding statistics pass leaves the MTE pipeline busy.
            event_t eventMte2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(eventMte2V);
            WaitFlag<HardEvent::MTE2_V>(eventMte2V);

            if (tilingData.reserved == FP32_PIPELINED_STREAM_PATH) {
                NormalizeFloatPipelined(groupOffset, elements, tileLen, meanVal, rstdVal, gammaLocal, betaLocal);
            } else {
                NormalizeFloatRaw(groupOffset, elements, tileLen, meanVal, rstdVal, gammaLocal, betaLocal);
            }
            gammaQueue.FreeTensor(gammaLocal);
            betaQueue.FreeTensor(betaLocal);
            return;
        }
    }

    for (uint64_t offset = 0; offset < elements; offset += tileLen) {
        uint32_t count = tileLen;
        if (offset + count > elements) {
            count = static_cast<uint32_t>(elements - offset);
        }
        const uint32_t localOffset = static_cast<uint32_t>(offset);
        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        CopyInPad(xLocal, groupOffset + offset, count);
        inQueue.EnQue(xLocal);
        xLocal = inQueue.DeQue<T>();
        if constexpr (IsSameType<T, float>::value) {
            LocalTensor<float> yLocal = outQueue.AllocTensor<float>();
            NormalizeTile(yLocal, xLocal, channelBase, localOffset, count, meanVal, rstdVal);
            outQueue.EnQue(yLocal);
            yLocal = outQueue.DeQue<float>();
            CopyOutPad(yGm, groupOffset + offset, yLocal, count);
            outQueue.FreeTensor(yLocal);
            inQueue.FreeTensor(xLocal);
        } else {
            LocalTensor<float> xFloat = xFloatBuf.Get<float>();
            Cast(xFloat, xLocal, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            inQueue.FreeTensor(xLocal);
            LocalTensor<T> yLocal = outQueue.AllocTensor<T>();
            NormalizeTile(xFloat, xFloat, channelBase, localOffset, count, meanVal, rstdVal);
            Cast(yLocal, xFloat, RoundMode::CAST_ROUND, count);
            PipeBarrier<PIPE_V>();
            outQueue.EnQue(yLocal);
            yLocal = outQueue.DeQue<T>();
            CopyOutPad(yGm, groupOffset + offset, yLocal, count);
            outQueue.FreeTensor(yLocal);
        }
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::ProcessOneGroupInPlaceFloat(uint32_t groupIndex)
{
    const uint32_t elements = tilingData.elementsPerGroup;
    const uint32_t channels = tilingData.channelsPerGroup;
    const uint32_t channelBase = GetChannelBase(groupIndex);
    const uint64_t groupOffset = GetGroupOffset(groupIndex);
    LocalTensor<float> sumAcc = sumAccBuf.Get<float>();
    LocalTensor<float> sqrAcc = sqrAccBuf.Get<float>();
    LocalTensor<float> xLocal = xRawBuf.Get<float>();
    Duplicate(sumAcc, 0.0f, kReduceLanes);
    PipeBarrier<PIPE_V>();
    Duplicate(sqrAcc, 0.0f, kReduceLanes);
    PipeBarrier<PIPE_V>();

    const event_t copyReady = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
    const event_t vectorDone = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
    const event_t copyOutDone = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
    // Resident groups are selected only when the complete FP32 group is
    // available in UB.  The common A2 shapes are 32-byte aligned, so use the
    // plain DMA form and keep the padded form only for a genuine tail.
    if ((groupOffset & (FP32_ALIGN_ELEMS - 1U)) == 0 &&
        (elements & (FP32_ALIGN_ELEMS - 1U)) == 0) {
        DataCopy(xLocal, xGm[groupOffset], elements);
    } else {
        CopyInPad(xLocal, groupOffset, elements);
    }
    SetFlag<HardEvent::MTE2_V>(copyReady);
    WaitFlag<HardEvent::MTE2_V>(copyReady);
            if (tilingData.reserved == FP32_VECTOR_REDUCE_PATH) {
                AccumulateSumAndSquareWholeReduce(xLocal, elements);
            } else {
                AccumulateSumAndSquare(xLocal, elements);
            }

    float meanVal = 0.0f;
    float varianceVal = 0.0f;
    float rstdVal = 0.0f;
    FinalizeMeanVarianceAndRstd(meanVal, varianceVal, rstdVal);
    StoreScalar(meanGm, groupIndex, meanVal);
    StoreScalar(rstdGm, groupIndex, rstdVal);

    LocalTensor<float> gammaLocal = gammaQueue.AllocTensor<float>();
    LocalTensor<float> betaLocal = betaQueue.AllocTensor<float>();
    DataCopyExtParams paramCopy{1, channels * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    if (tilingData.hasGamma != 0) {
        DataCopyPad(gammaLocal, gammaGm[channelBase], paramCopy, padParams);
    }
    if (tilingData.hasBeta != 0) {
        DataCopyPad(betaLocal, betaGm[channelBase], paramCopy, padParams);
    }
    gammaQueue.EnQue(gammaLocal);
    betaQueue.EnQue(betaLocal);
    gammaLocal = gammaQueue.DeQue<float>();
    betaLocal = betaQueue.DeQue<float>();
    event_t paramReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(paramReady);
    WaitFlag<HardEvent::MTE2_V>(paramReady);

    NormalizeTileCached(xLocal, xLocal, 0, elements, meanVal, rstdVal, gammaLocal, betaLocal);
    SetFlag<HardEvent::V_MTE3>(vectorDone);
    WaitFlag<HardEvent::V_MTE3>(vectorDone);
    if ((groupOffset & (FP32_ALIGN_ELEMS - 1U)) == 0 &&
        (elements & (FP32_ALIGN_ELEMS - 1U)) == 0) {
        DataCopy(yGm[groupOffset], xLocal, elements);
    } else {
        CopyOutPad(yGm, groupOffset, xLocal, elements);
    }
    SetFlag<HardEvent::MTE3_MTE2>(copyOutDone);
    WaitFlag<HardEvent::MTE3_MTE2>(copyOutDone);
    gammaQueue.FreeTensor(gammaLocal);
    betaQueue.FreeTensor(betaLocal);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(copyReady);
    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(vectorDone);
    GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(copyOutDone);
}

} // namespace GroupNormKernel

#endif // OPS_NN_NORM_GROUP_NORM_KERNEL_IMPL_H_
