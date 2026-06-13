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
 * \file adaptive_avg_pool3d_reduce.h
 * \brief Kernel implementation for the adaptive_avg_pool3d reduce template (TPL_MODE_3).
 *
 * Applicable when output W dimension is 1 (NCDHW format). In this case, all data
 * to be reduced is contiguous in memory:
 *   - REDUCE_W  (wOut==1):          reduce wIn contiguous elements per (n,c,d,h)
 *   - REDUCE_HW (hOut==wOut==1):    reduce hIn*wIn elements per (n,c,d)
 *   - REDUCE_DHW (all==1):          reduce dIn*hIn*wIn elements per (n,c)
 *
 * The kernel is uniform across sub-cases; differentiation is in tiling data
 * (totalTask, reduceLen, dOut, hOut).
 */

#ifndef ADAPTIVE_AVG_POOL3D_REDUCE_H_
#define ADAPTIVE_AVG_POOL3D_REDUCE_H_

#include <type_traits>
#include "kernel_operator.h"
#include "adaptive_pool3d_tiling_struct.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"

namespace AdaptivePool3d {
using namespace AscendC;

// Size of the scalar accumulator buffer in bytes.
// Sufficient for one float32 element, aligned to 32 bytes for safety.
constexpr int32_t REDUCE_STORE_BUF_BYTES = 256;
// Number of input queue slots (double buffering).
constexpr int32_t REDUCE_INPUT_BUF_NUM = 2;
// Alignment size in bytes.
constexpr int32_t REDUCE_ALIGN_BYTES = 32;

// Cast traits reused from the big kernel patterns.
constexpr MicroAPI::CastTrait REDUCE_CASTB4TOB2 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait REDUCE_CASTB2TOB4 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

//------------------------------------------------------------------------------
// Utility: load one float32 scalar from local memory at given element offset.
//------------------------------------------------------------------------------
template <typename U>
__aicore__ inline void ReduceLoadOneValue(const __local_mem__ void* srcAddr,
                                          MicroAPI::RegTensor<U>& dstReg,
                                          MicroAPI::MaskReg& preg,
                                          int32_t offset)
{
    auto addr = (__local_mem__ U*)srcAddr + offset;
    if constexpr (sizeof(U) == 4) {
        MicroAPI::DataCopy<U, MicroAPI::LoadDist::DIST_BRC_B32>(dstReg, addr);
    } else {
        MicroAPI::UnalignReg ureg;
        MicroAPI::DataCopyUnAlignPre(ureg, addr);
        MicroAPI::DataCopyUnAlign(dstReg, ureg, addr, 1);
    }
}

//------------------------------------------------------------------------------
// Utility: store one float32 scalar to local memory (with T-type conversion).
//------------------------------------------------------------------------------
template <typename T, typename U>
__aicore__ inline void ReduceStoreOneValue(const __local_mem__ void* dstAddr,
                                           MicroAPI::RegTensor<U>& srcReg,
                                           MicroAPI::MaskReg& maskReg,
                                           int32_t offset)
{
    auto addr = (__local_mem__ T*)dstAddr + offset;
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> regFp16;
        MicroAPI::Cast<half, float, REDUCE_CASTB4TOB2>(regFp16, srcReg, maskReg);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(addr, regFp16, maskReg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> regBf16;
        MicroAPI::Cast<bfloat16_t, float, REDUCE_CASTB4TOB2>(regBf16, srcReg, maskReg);
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(addr, regBf16, maskReg);
    } else {
        MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(
            addr, (MicroAPI::RegTensor<T>&)srcReg, maskReg);
    }
}

//------------------------------------------------------------------------------
// Utility: load T-type elements from local memory into a float32 register tile,
// casting as needed for fp16/bf16.
//------------------------------------------------------------------------------
template <typename T, typename U>
__aicore__ inline void ReduceLoadLocalToReg(const __local_mem__ void* srcAddr,
                                            MicroAPI::RegTensor<U>& dstReg,
                                            MicroAPI::MaskReg& preg,
                                            MicroAPI::AddrReg& offset)
{
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> regFp16;
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            regFp16, (__local_mem__ half*)srcAddr, offset);
        MicroAPI::Cast<float, half, REDUCE_CASTB2TOB4>(dstReg, regFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> regBf16;
        MicroAPI::DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(
            regBf16, (__local_mem__ bfloat16_t*)srcAddr, offset);
        MicroAPI::Cast<float, bfloat16_t, REDUCE_CASTB2TOB4>(dstReg, regBf16, preg);
    } else {
        MicroAPI::DataCopy(dstReg, (__local_mem__ float*)srcAddr, offset);
    }
}

//------------------------------------------------------------------------------
// Utility: accumulate an existing partial sum from local memory into a register.
//------------------------------------------------------------------------------
template <typename U>
__aicore__ inline void ReduceUpdateSum(MicroAPI::RegTensor<U>& res,
                                       const __local_mem__ U* storeLocalAddr,
                                       int32_t offset)
{
    MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<U, MicroAPI::MaskPattern::VL1>();
    MicroAPI::RegTensor<U> prevRes;
    ReduceLoadOneValue<U>(storeLocalAddr, prevRes, pregOne, offset);
    MicroAPI::Add(res, res, prevRes, pregOne);
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
}

//------------------------------------------------------------------------------
// Main kernel class.
//------------------------------------------------------------------------------
template <typename T>
class AdaptiveAvgPool3dReduce {
public:
    __aicore__ inline AdaptiveAvgPool3dReduce(
        const AdaptivePool3DTiling::AdaptiveAvgPool3dReduceTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    // Data copy: load 'count' contiguous T-type elements from xGm_[offset].
    // Uses DataCopyPad to handle non-32-byte-aligned lengths.
    __aicore__ inline void CopyInContiguous(int64_t offset, int64_t count);

    // Compute ReduceSum over a loaded local tensor of 'count' T-type elements.
    // If isFirst==true, initialises the accumulator; otherwise adds to it.
    __aicore__ inline void ComputePartialSum(LocalTensor<T> xLocal, int64_t count, bool isFirst);

    // Divide accumulator by reduceLen, cast to T, write to yGm_[taskIdx].
    __aicore__ inline void ComputeAvgAndStore(int64_t taskIdx);

    // Process a single output task.
    __aicore__ inline void ProcessOneTask(int64_t taskIdx);

    TPipe pipe_;
    TQue<QuePosition::VECIN, REDUCE_INPUT_BUF_NUM> inputQue_;
    TBuf<QuePosition::VECCALC> sumBuf_;   // scalar accumulator
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    const AdaptivePool3DTiling::AdaptiveAvgPool3dReduceTilingData tilingData_;
};

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dReduce<T>::Init(GM_ADDR x, GM_ADDR y)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    pipe_.InitBuffer(inputQue_, REDUCE_INPUT_BUF_NUM,
                     static_cast<uint32_t>(tilingData_.maxCount) * sizeof(T));
    pipe_.InitBuffer(sumBuf_, REDUCE_STORE_BUF_BYTES);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dReduce<T>::CopyInContiguous(int64_t offset, int64_t count)
{
    LocalTensor<T> xLocal = inputQue_.AllocTensor<T>();

    // Align count up to 32-byte boundary.
    int64_t alignCount =
        ops::CeilAlign(count, static_cast<int64_t>(REDUCE_ALIGN_BYTES / sizeof(T)));

    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = static_cast<uint32_t>(count * sizeof(T));
    extParams.srcStride = 0;
    extParams.dstStride = 0;

    // Pad trailing elements with 0 so ReduceSum is unaffected.
    DataCopyPadExtParams<T> padParams(
        true, 0, static_cast<uint8_t>(alignCount - count), static_cast<T>(0));

    DataCopyPad(xLocal, xGm_[offset], extParams, padParams);
    inputQue_.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dReduce<T>::ComputePartialSum(
    LocalTensor<T> xLocal, int64_t count, bool isFirst)
{
    LocalTensor<float> sumLocal = sumBuf_.Get<float>();
    __local_mem__ T* xLocalAddr = (__local_mem__ T*)xLocal.GetPhyAddr();
    __local_mem__ float* sumLocalAddr = (__local_mem__ float*)sumLocal.GetPhyAddr();

    // Number of T-type elements per VReg tile (float register width / sizeof(float)).
    uint32_t tileSize = platform::GetVRegSize() / sizeof(float);
    // Ceiling-divide count by tileSize to get repeat count.
    uint16_t repeatTimes =
        ops::CeilDiv(static_cast<uint32_t>(count), tileSize);
    uint32_t remaining = static_cast<uint32_t>(count);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vd0;
        MicroAPI::RegTensor<float> vd1;
        MicroAPI::RegTensor<float> res;
        MicroAPI::MaskReg sumMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
        MicroAPI::Duplicate(res, static_cast<float>(0));

        for (uint16_t i = 0; i < repeatTimes; i++) {
            MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<float>(remaining);
            MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<T>(i, tileSize);
            ReduceLoadLocalToReg<T, float>(xLocalAddr, vd0, p0, offsetReg);
            MicroAPI::ReduceSum(vd1, vd0, p0);
            MicroAPI::Add(res, res, vd1, sumMask);
            if (remaining >= tileSize) {
                remaining -= tileSize;
            }
        }

        // If not the first chunk, add the previously accumulated partial sum.
        if (!isFirst) {
            ReduceUpdateSum<float>(res, sumLocalAddr, 0);
        }

        // Store the updated sum.
        MicroAPI::MaskReg oneMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
        ReduceStoreOneValue<float, float>(sumLocalAddr, res, oneMask, 0);
    }
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dReduce<T>::ComputeAvgAndStore(int64_t taskIdx)
{
    LocalTensor<float> sumLocal = sumBuf_.Get<float>();
    __local_mem__ float* sumLocalAddr = (__local_mem__ float*)sumLocal.GetPhyAddr();
    __local_mem__ T* yLocalAddr = (__local_mem__ T*)sumLocalAddr; // reuse buffer for output cast

    float divNum = static_cast<float>(tilingData_.reduceLen);

    __VEC_SCOPE__
    {
        MicroAPI::MaskReg oneMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
        MicroAPI::RegTensor<float> divisor;
        MicroAPI::RegTensor<float> sumReg;

        MicroAPI::Duplicate(divisor, divNum);
        ReduceLoadOneValue<float>(sumLocalAddr, sumReg, oneMask, 0);
        MicroAPI::Div(sumReg, sumReg, divisor, oneMask);

        // Convert float average to output type T and write to GM.
        ReduceStoreOneValue<T, float>(sumLocalAddr, sumReg, oneMask, 0);
    }

    // Scalar store: write one T-type element from local memory to global memory.
    event_t evtVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(evtVtoMTE3);
    WaitFlag<HardEvent::V_MTE3>(evtVtoMTE3);

    LocalTensor<T> tmpOut = sumBuf_.Get<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad(yGm_[taskIdx], tmpOut, extParams);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dReduce<T>::ProcessOneTask(int64_t taskIdx)
{
    int64_t inputOffset = taskIdx * tilingData_.reduceLen;
    int64_t remaining = tilingData_.reduceLen;
    bool isFirst = true;

    while (remaining > 0) {
        int64_t chunkCount =
            remaining <= tilingData_.maxCount ? remaining : tilingData_.maxCount;

        CopyInContiguous(inputOffset, chunkCount);
        LocalTensor<T> xLocal = inputQue_.DeQue<T>();
        ComputePartialSum(xLocal, chunkCount, isFirst);
        inputQue_.FreeTensor(xLocal);

        inputOffset += chunkCount;
        remaining -= chunkCount;
        isFirst = false;
    }

    ComputeAvgAndStore(taskIdx);
}

template <typename T>
__aicore__ inline void AdaptiveAvgPool3dReduce<T>::Process()
{
    int64_t blockIdx = GetBlockIdx();

    // Compute the [beginTask, endTask) range for this core.
    int64_t beginTask, endTask;
    if (blockIdx < tilingData_.blockTail) {
        beginTask = blockIdx * (tilingData_.blockFactor + 1);
        endTask = beginTask + tilingData_.blockFactor + 1;
    } else {
        beginTask = blockIdx * tilingData_.blockFactor + tilingData_.blockTail;
        endTask = beginTask + tilingData_.blockFactor;
    }

    for (int64_t taskIdx = beginTask; taskIdx < endTask; taskIdx++) {
        ProcessOneTask(taskIdx);
    }
}

} // namespace AdaptivePool3d
#endif // ADAPTIVE_AVG_POOL3D_REDUCE_H_