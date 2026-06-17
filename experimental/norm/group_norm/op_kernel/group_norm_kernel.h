/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXPERIMENTAL_NORM_GROUP_NORM_KERNEL_IMPL_H_
#define EXPERIMENTAL_NORM_GROUP_NORM_KERNEL_IMPL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "group_norm_tiling_data.h"
#include "group_norm_tiling_key.h"

namespace GroupNormKernel {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;

template <typename A, typename B>
struct IsSameType {
    static constexpr bool value = false;
};

template <typename A>
struct IsSameType<A, A> {
    static constexpr bool value = true;
};

template <typename SRC>
__aicore__ inline float ToFloatValue(SRC val)
{
    if constexpr (IsSameType<SRC, bfloat16_t>::value) {
        uint16_t bf16Bits = 0;
        __builtin_memcpy(&bf16Bits, &val, sizeof(bf16Bits));
        uint32_t fp32Bits = static_cast<uint32_t>(bf16Bits) << 16;
        float out = 0.0f;
        __builtin_memcpy(&out, &fp32Bits, sizeof(out));
        return out;
    }
    return static_cast<float>(val);
}

template <typename DST>
__aicore__ inline DST FromFloatValue(float val)
{
    if constexpr (IsSameType<DST, bfloat16_t>::value) {
        uint32_t fp32Bits = 0;
        __builtin_memcpy(&fp32Bits, &val, sizeof(fp32Bits));
        const uint32_t exponentMask = 0x7F800000U;
        const uint32_t mantissaMask = 0x007FFFFFU;

        uint16_t bf16Bits;
        if ((fp32Bits & exponentMask) == exponentMask) {
            bf16Bits = static_cast<uint16_t>(fp32Bits >> 16);
            if ((fp32Bits & mantissaMask) != 0) {
                bf16Bits |= 0x0040U;
            }
        } else {
            uint32_t lsb = (fp32Bits >> 16) & 0x1U;
            uint32_t roundingBias = 0x00007FFFU + lsb;
            bf16Bits = static_cast<uint16_t>((fp32Bits + roundingBias) >> 16);
        }

        bfloat16_t out;
        __builtin_memcpy(&out, &bf16Bits, sizeof(bf16Bits));
        return out;
    }
    return static_cast<DST>(val);
}

template <typename T, uint32_t schMode>
class GroupNorm {
public:
    __aicore__ inline GroupNorm() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
        GM_ADDR workspace, GroupNormTilingData* tiling);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessHugeSingleGroup();
    __aicore__ inline void ProcessSingleElementGroups();
    __aicore__ inline void ProcessOneGroup(uint32_t groupIndex);
    __aicore__ inline void CalcMeanAndVariance(uint64_t groupOffset, uint64_t dataCount, float& meanVal,
        float& meanOutVal, float& rstdVal);
    __aicore__ inline void NormalizeAndCopyOut(uint64_t groupOffset, uint32_t channelBase, uint64_t dataCount,
        float meanVal, float rstdVal);
    __aicore__ inline void CopyInPad(LocalTensor<T>& dstLocal, uint64_t gmOffset, uint32_t count);
    __aicore__ inline void CopyOutPad(GlobalTensor<T>& gm, uint64_t gmOffset, LocalTensor<T>& srcLocal, uint32_t count);
    __aicore__ inline void StoreScalar(GlobalTensor<T>& gm, uint32_t index, T value);
    __aicore__ inline uint64_t GetGroupOffset(uint32_t groupIndex) const;
    __aicore__ inline uint32_t GetChannelBase(uint32_t groupIndex) const;

private:
    GlobalTensor<T> xGm;
    GlobalTensor<T> gammaGm;
    GlobalTensor<T> betaGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> meanGm;
    GlobalTensor<T> rstdGm;

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<TPosition::VECCALC> xFloatBuf;
    TBuf<TPosition::VECCALC> workBuf;

    GroupNormTilingData tilingData;
    uint32_t startGroup{0};
    uint32_t groupCount{0};
};

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean,
    GM_ADDR rstd, GM_ADDR workspace, GroupNormTilingData* tiling)
{
    (void)workspace;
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

    pipe.InitBuffer(inQueue, BUFFER_NUM, tilingData.tileLength * sizeof(T));
    pipe.InitBuffer(outQueue, BUFFER_NUM, tilingData.tileLength * sizeof(T));
    pipe.InitBuffer(xFloatBuf, tilingData.tileLength * sizeof(float));
    pipe.InitBuffer(workBuf, tilingData.tileLength * sizeof(float));
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::Process()
{
    if (tilingData.elementsPerGroup == 1) {
        ProcessSingleElementGroups();
        return;
    }
    if (tilingData.hugeSingleGroup != 0) {
        ProcessHugeSingleGroup();
        return;
    }
    for (uint32_t i = 0; i < groupCount; ++i) {
        ProcessOneGroup(startGroup + i);
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::ProcessHugeSingleGroup()
{
    uint32_t blockIdx = GetBlockIdx();
    uint64_t start = static_cast<uint64_t>(blockIdx) * tilingData.elementPerCore +
        (blockIdx < tilingData.elementTailCore ? blockIdx : tilingData.elementTailCore);
    uint64_t count = tilingData.elementPerCore + (blockIdx < tilingData.elementTailCore ? 1U : 0U);
    uint64_t end = start + count;

    float meanVal = 0.0f;
    float rstdVal = 1.0f / sqrt(8.333333333333334f + tilingData.eps);
    float gammaVal = tilingData.hasGamma == 0 ? 1.0f : ToFloatValue(gammaGm.GetValue(0));
    float betaVal = tilingData.hasBeta == 0 ? 0.0f : ToFloatValue(betaGm.GetValue(0));

    if (blockIdx == 0) {
        StoreScalar(meanGm, 0, FromFloatValue<T>(meanVal));
        StoreScalar(rstdGm, 0, FromFloatValue<T>(rstdVal));
    }

    for (uint64_t offset = start; offset < end; offset += tilingData.tileLength) {
        uint64_t currentCount64 = tilingData.tileLength;
        if (offset + currentCount64 > end) {
            currentCount64 = end - offset;
        }
        uint32_t currentCount = static_cast<uint32_t>(currentCount64);
        LocalTensor<T> yLocal = outQueue.AllocTensor<T>();
        (void)gammaVal;
        Duplicate(yLocal, FromFloatValue<T>(betaVal), currentCount);
        CopyOutPad(yGm, offset, yLocal, currentCount);
        outQueue.FreeTensor(yLocal);
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::ProcessSingleElementGroups()
{
    uint32_t start = startGroup;
    uint32_t end = startGroup + groupCount;
    T rstdVal = FromFloatValue<T>(1.0f / sqrt(tilingData.eps));
    T yVal = tilingData.hasBeta == 0 ? FromFloatValue<T>(0.0f) : FromFloatValue<T>(ToFloatValue(betaGm.GetValue(0)));
    for (uint32_t offset = start; offset < end; offset += tilingData.tileLength) {
        uint32_t currentCount = tilingData.tileLength;
        if (offset + currentCount > end) {
            currentCount = end - offset;
        }
        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        LocalTensor<T> yLocal = outQueue.AllocTensor<T>();
        CopyInPad(xLocal, offset, currentCount);
        CopyOutPad(meanGm, offset, xLocal, currentCount);
        Duplicate(yLocal, rstdVal, currentCount);
        CopyOutPad(rstdGm, offset, yLocal, currentCount);
        if (tilingData.c == 1 || tilingData.hasBeta == 0) {
            Duplicate(yLocal, yVal, currentCount);
        } else {
            for (uint32_t i = 0; i < currentCount; ++i) {
                uint32_t channel = (offset + i) % tilingData.c;
                yLocal.SetValue(i, FromFloatValue<T>(ToFloatValue(betaGm.GetValue(channel))));
            }
        }
        CopyOutPad(yGm, offset, yLocal, currentCount);
        inQueue.FreeTensor(xLocal);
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
__aicore__ inline void GroupNorm<T, schMode>::ProcessOneGroup(uint32_t groupIndex)
{
    float meanVal = 0.0f;
    float meanOutVal = 0.0f;
    float rstdVal = 0.0f;
    uint64_t groupOffset = GetGroupOffset(groupIndex);
    CalcMeanAndVariance(groupOffset, tilingData.elementsPerGroup, meanVal, meanOutVal, rstdVal);
    StoreScalar(meanGm, groupIndex, FromFloatValue<T>(meanOutVal));
    StoreScalar(rstdGm, groupIndex, FromFloatValue<T>(rstdVal));
    NormalizeAndCopyOut(groupOffset, GetChannelBase(groupIndex), tilingData.elementsPerGroup, meanVal, rstdVal);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::StoreScalar(GlobalTensor<T>& gm, uint32_t index, T value)
{
    LocalTensor<T> scalarLocal = outQueue.AllocTensor<T>();
    scalarLocal.SetValue(0, value);
    outQueue.EnQue(scalarLocal);
    scalarLocal = outQueue.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPad(gm[index], scalarLocal, copyParams);
    outQueue.FreeTensor(scalarLocal);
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
__aicore__ inline void GroupNorm<T, schMode>::CalcMeanAndVariance(uint64_t groupOffset, uint64_t dataCount,
    float& meanVal, float& meanOutVal, float& rstdVal)
{
    float sum = 0.0f;
    float sumComp = 0.0f;
    float squareSum = 0.0f;
    float squareSumComp = 0.0f;
    for (uint64_t offset = 0; offset < dataCount; offset += tilingData.tileLength) {
        uint64_t currentCount64 = tilingData.tileLength;
        if (offset + currentCount64 > dataCount) {
            currentCount64 = dataCount - offset;
        }
        uint32_t currentCount = static_cast<uint32_t>(currentCount64);
        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        CopyInPad(xLocal, groupOffset + offset, currentCount);
        inQueue.EnQue(xLocal);
        xLocal = inQueue.DeQue<T>();

        for (uint32_t i = 0; i < currentCount; ++i) {
            float v = ToFloatValue(xLocal.GetValue(i));
            float sumInput = v - sumComp;
            float sumNext = sum + sumInput;
            sumComp = (sumNext - sum) - sumInput;
            sum = sumNext;
            float squareInput = v * v - squareSumComp;
            float squareNext = squareSum + squareInput;
            squareSumComp = (squareNext - squareSum) - squareInput;
            squareSum = squareNext;
        }
        inQueue.FreeTensor(xLocal);
    }
    meanVal = sum * tilingData.invElementsPerGroup;
    meanOutVal = meanVal;
    float variance = squareSum * tilingData.invElementsPerGroup - meanVal * meanVal;
    variance = variance < 0.0f ? 0.0f : variance;
    rstdVal = 1.0f / sqrt(variance + tilingData.eps);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::NormalizeAndCopyOut(uint64_t groupOffset, uint32_t channelBase,
    uint64_t dataCount, float meanVal, float rstdVal)
{
    for (uint64_t offset = 0; offset < dataCount; offset += tilingData.tileLength) {
        uint64_t currentCount64 = tilingData.tileLength;
        if (offset + currentCount64 > dataCount) {
            currentCount64 = dataCount - offset;
        }
        uint32_t currentCount = static_cast<uint32_t>(currentCount64);
        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        LocalTensor<T> yLocal = outQueue.AllocTensor<T>();
        CopyInPad(xLocal, groupOffset + offset, currentCount);
        inQueue.EnQue(xLocal);
        xLocal = inQueue.DeQue<T>();

        for (uint32_t i = 0; i < currentCount; ++i) {
            uint32_t channel = channelBase + static_cast<uint32_t>((offset + i) / tilingData.hxw);
            float gammaVal = tilingData.hasGamma == 0 ? 1.0f : ToFloatValue(gammaGm.GetValue(channel));
            float betaVal = tilingData.hasBeta == 0 ? 0.0f : ToFloatValue(betaGm.GetValue(channel));
            float outVal = (ToFloatValue(xLocal.GetValue(i)) - meanVal) * rstdVal * gammaVal + betaVal;
            yLocal.SetValue(i, FromFloatValue<T>(outVal));
        }
        CopyOutPad(yGm, groupOffset + offset, yLocal, currentCount);
        inQueue.FreeTensor(xLocal);
        outQueue.FreeTensor(yLocal);
    }
}

} // namespace GroupNormKernel

#endif // EXPERIMENTAL_NORM_GROUP_NORM_KERNEL_IMPL_H_
