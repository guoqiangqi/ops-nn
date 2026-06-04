/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef UNSORTED_SEGMENT_PROD_H
#define UNSORTED_SEGMENT_PROD_H

#include "kernel_operator.h"
#include "../inc/platform.h"

namespace UnsortedSegmentProd {
using namespace AscendC;
using namespace platform;

constexpr uint64_t MAX_INT32_NUM = 2147483647;
constexpr uint64_t GM_ALIGN = 512;
constexpr uint64_t MIN_FACTOR = 2 * 1024;

#ifdef __DAV_FPGA__
constexpr int64_t SIMT_THREAD_DIM_LAUNCH_BOUND = 512;
#else
constexpr int64_t SIMT_THREAD_DIM_LAUNCH_BOUND = 2048;
#endif

// ======================== Identity value: 1 for prod ========================
template <typename T>
__aicore__ inline constexpr T GetIdentityOne()
{
    if constexpr (IsSameType<T, int32_t>::value) {
        return static_cast<T>(1);
    } else if constexpr (IsSameType<T, int64_t>::value) {
        return static_cast<T>(1);
    } else if constexpr (IsSameType<T, uint32_t>::value) {
        return static_cast<T>(1);
    } else if constexpr (IsSameType<T, uint64_t>::value) {
        return static_cast<T>(1);
    } else if constexpr (IsSameType<T, half>::value) {
        return static_cast<half>(1.0f);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        return static_cast<bfloat16_t>(1.0f);
    } else if constexpr (IsSameType<T, float>::value) {
        return 1.0f;
    }
    return static_cast<T>(1);
}

// ======================== GM Init: fill output with 1 ========================
template <typename T>
struct InitGmOneValue {
    __aicore__ inline InitGmOneValue()
    {}
    __aicore__ inline void operator()(GlobalTensor<T> yGmInit, uint64_t initCoreReal)
    {
        InitGlobalMemory(yGmInit, initCoreReal, GetIdentityOne<T>());
    }
};

template <typename T>
__aicore__ inline T AlignedVal(T value, T alignment)
{
    if (alignment == 0) {
        return value;
    }
    return (value + alignment - 1) / alignment * alignment;
}

template <typename T, typename GmInitFunc>
__aicore__ inline void InitGmProd(GM_ADDR output, uint64_t totalNum)
{
    uint64_t initPerCore = (totalNum + GetBlockNum() - 1) / GetBlockNum();
    initPerCore = AlignedVal(initPerCore, GM_ALIGN / sizeof(T));
    uint64_t minFactorNum = MIN_FACTOR / sizeof(T);
    initPerCore = minFactorNum > initPerCore ? minFactorNum : initPerCore;
    uint64_t coreNum = (totalNum + initPerCore - 1) / initPerCore;
    uint64_t initLastCore = totalNum - (coreNum - 1) * initPerCore;
    uint64_t initCoreReal = GetBlockIdx() == (coreNum - 1) ? initLastCore : initPerCore;

    AscendC::GlobalTensor<T> yGmInit;
    yGmInit.SetGlobalBuffer((__gm__ T*)output + GetBlockIdx() * initPerCore);
    if (GetBlockIdx() < coreNum) {
        GmInitFunc()(yGmInit, initCoreReal);
    }
    SyncAll();
}

// ======================== AtomCas Prod for int32/int64/uint32/uint64/float ========================
template <typename TX, typename Index, typename COM_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_DIM_LAUNCH_BOUND) inline void SimtComputeSegmentProdNormal(
    __gm__ TX* xGm, __gm__ Index* segmentIdsGm, __gm__ TX* outputGm, const uint32_t blockNums,
    const COM_T inputLength, const COM_T innerDimSize, const uint64_t outputOuterDimSize,
    const COM_T magic, const COM_T shift)
{
    for (COM_T inputIndex = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx();
         inputIndex < inputLength;
         inputIndex = inputIndex + blockNums * Simt::GetThreadNum()) {
        COM_T inputSegmentIndex = Simt::UintDiv(inputIndex, magic, shift);
        COM_T segmentOffset = inputIndex - inputSegmentIndex * innerDimSize;
        const Index outputSegmentIndex = segmentIdsGm[inputSegmentIndex];
        if (outputSegmentIndex < 0 || outputSegmentIndex >= static_cast<Index>(outputOuterDimSize)) {
            continue;
        }
        const uint64_t outputIndex = outputSegmentIndex * innerDimSize + segmentOffset;
        TX curGmValue = xGm[inputIndex];
        // atomCas loop for multiply
        while (true) {
            TX oldVal = outputGm[outputIndex];
            TX newVal = oldVal * curGmValue;
            TX cas = Simt::AtomicCas(outputGm + outputIndex, oldVal, newVal);
            if (cas == oldVal) {
                break;
            }
        }
    }
}

// ======================== Ordered serial prod for half/bfloat16 ========================
template <typename TX, typename Index, typename COM_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_DIM_LAUNCH_BOUND) inline void SimtComputeSegmentProdOrdered(
    __gm__ TX* xGm, __gm__ Index* segmentIdsGm, __gm__ TX* outputGm, const uint32_t blockNums,
    const COM_T totalOutputSize, const COM_T innerDimSize, const COM_T inputOuterDim,
    const COM_T magic, const COM_T shift)
{
    for (COM_T outIdx = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx();
         outIdx < totalOutputSize;
         outIdx = outIdx + blockNums * Simt::GetThreadNum()) {
        COM_T outSeg = Simt::UintDiv(outIdx, magic, shift);
        COM_T segmentOffset = outIdx - outSeg * innerDimSize;
        TX acc = GetIdentityOne<TX>();
        for (COM_T inRow = 0; inRow < inputOuterDim; ++inRow) {
            const Index outputSegmentIndex = segmentIdsGm[inRow];
            if (outputSegmentIndex < 0 || static_cast<COM_T>(outputSegmentIndex) != outSeg) {
                continue;
            }
            TX curVal = xGm[inRow * innerDimSize + segmentOffset];
            float prodF = static_cast<float>(acc) * static_cast<float>(curVal);
            acc = Simt::Cast<TX, float, RoundMode::CAST_EVEN, Simt::SatMode::NO_SAT>(prodF);
        }
        outputGm[outIdx] = acc;
    }
}

// ======================== Kernel class ========================
template <typename T, typename Index>
class KernelUnsortedSegmentProd
{
public:
    __aicore__ inline KernelUnsortedSegmentProd(
        const UnsortedSegment::UnsortedSegmentSimtTilingData* tiling, TPipe* pipe)
        : td_(tiling), pipe_(pipe) {};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR segmentIds, GM_ADDR output)
    {
        InitGmProd<T, InitGmOneValue<T>>(output, td_->outputOuterDim * td_->innerDim);

        xGm.SetGlobalBuffer((__gm__ T*)(x));
        segmentIdsGm.SetGlobalBuffer((__gm__ Index*)(segmentIds));
        outputGm.SetGlobalBuffer((__gm__ T*)(output));
    }

    template <typename COM_T>
    __aicore__ inline void SimtShellNormal(COM_T inputLength)
    {
        __gm__ T* input = (__gm__ T*)xGm.GetPhyAddr();
        __gm__ Index* segmentIds = (__gm__ Index*)segmentIdsGm.GetPhyAddr();
        __gm__ T* output = (__gm__ T*)outputGm.GetPhyAddr();

        uint32_t blockNums = GetBlockNum();
        COM_T innerDimSizeTmp = td_->innerDim;
        COM_T magic = 1;
        COM_T shift = 1;
        GetUintDivMagicAndShift(magic, shift, static_cast<COM_T>(innerDimSizeTmp));
        AscendC::Simt::VF_CALL<SimtComputeSegmentProdNormal<T, Index, COM_T>>(
            Simt::Dim3(static_cast<uint32_t>(td_->maxThread)), input, segmentIds, output,
            blockNums, inputLength, innerDimSizeTmp, td_->outputOuterDim, magic, shift);
    }

    template <typename COM_T>
    __aicore__ inline void SimtShellOrdered()
    {
        __gm__ T* input = (__gm__ T*)xGm.GetPhyAddr();
        __gm__ Index* segmentIds = (__gm__ Index*)segmentIdsGm.GetPhyAddr();
        __gm__ T* output = (__gm__ T*)outputGm.GetPhyAddr();

        uint32_t blockNums = GetBlockNum();
        COM_T innerDimSizeTmp = static_cast<COM_T>(td_->innerDim);
        COM_T inputOuterDimTmp = static_cast<COM_T>(td_->inputOuterDim);
        COM_T totalOutputSize = static_cast<COM_T>(td_->outputOuterDim * td_->innerDim);
        COM_T magic = 1;
        COM_T shift = 1;
        GetUintDivMagicAndShift(magic, shift, static_cast<COM_T>(innerDimSizeTmp));
        AscendC::Simt::VF_CALL<SimtComputeSegmentProdOrdered<T, Index, COM_T>>(
            Simt::Dim3(static_cast<uint32_t>(td_->maxThread)), input, segmentIds, output,
            blockNums, totalOutputSize, innerDimSizeTmp, inputOuterDimTmp, magic, shift);
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() >= GetBlockNum()) {
            return;
        }

        uint64_t inputLength = td_->inputOuterDim * td_->innerDim;
        uint64_t totalOutput = td_->outputOuterDim * td_->innerDim;

        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            if (inputLength > MAX_INT32_NUM || totalOutput > MAX_INT32_NUM) {
                SimtShellOrdered<uint64_t>();
            } else {
                SimtShellOrdered<uint32_t>();
            }
        } else {
            if (inputLength > MAX_INT32_NUM) {
                SimtShellNormal<uint64_t>(inputLength);
            } else {
                SimtShellNormal<uint32_t>(inputLength);
            }
        }
    }

private:
    TPipe* pipe_ = nullptr;
    const UnsortedSegment::UnsortedSegmentSimtTilingData* td_;
    AscendC::GlobalTensor<T> xGm, outputGm;
    AscendC::GlobalTensor<Index> segmentIdsGm;
};

} // namespace UnsortedSegmentProd

#endif // UNSORTED_SEGMENT_PROD_H
