/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file max_pool_with_argmax_simt.h
 * \brief Shared arch35 SIMT maxpool-with-argmax kernel for MaxPool3DWithArgmaxV2(3D) and
 *        MaxPoolWithArgmaxV3(2D). 2D is a compile-time degenerated case of 3D (NDIM=2).
 */

#ifndef MAX_POOL_WITH_ARGMAX_SIMT_H
#define MAX_POOL_WITH_ARGMAX_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"

#ifdef __CCE_KT_TEST__
#define LAUNCH_BOUND(threads)
#endif

namespace MaxPoolWithArgmaxSimtNameSpace {
using namespace AscendC;

constexpr uint32_t DEFAULT_THREAD_DIM = 256;
constexpr uint32_t DIM_W = 0;
constexpr uint32_t DIM_H = 1;
constexpr uint32_t DIM_D = 2;
constexpr int32_t NCHW_FORMAT = 0;
constexpr int32_t NHWC_FORMAT = 1;

struct MaxPoolWithArgmaxSimtParams {
    int64_t nDim = 0;
    int64_t cDim = 0;
    int64_t dInDim = 1;
    int64_t hInDim = 0;
    int64_t wInDim = 0;
    int64_t dOutDim = 1;
    int64_t hOutDim = 0;
    int64_t wOutDim = 0;
    int64_t kSizeD = 1;
    int64_t kSizeH = 0;
    int64_t kSizeW = 0;
    int64_t stridesD = 1;
    int64_t stridesH = 0;
    int64_t stridesW = 0;
    int64_t padD = 0;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t dilationD = 1;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
};

template <typename VALUE_T, typename PROCESS_T>
__simt_callee__ __aicore__ inline static void CycleUpdate(VALUE_T val, PROCESS_T idxOffset, VALUE_T* maxVal,
                                                          PROCESS_T* maxIdx)
{
    if ((static_cast<VALUE_T>(val) > *maxVal) || isnan(static_cast<float>(val))) {
        *maxIdx = idxOffset;
        *maxVal = val;
    }
}

// 除法策略与各自原版实现保持一致：
//  - NDIM==3（MaxPool3DWithArgmaxV2）：32/64 位都用 Simt::UintDiv 魔数快除法
//  - NDIM==2（MaxPoolWithArgmaxV3）  ：32/64 位都用普通除法（原有实现）
template <typename T, int NDIM>
__simt_callee__ __aicore__ inline static T FastOrPlainDiv(T val, T magic, T shift, T divisor)
{
    if constexpr (NDIM == 3) {
        return Simt::UintDiv(val, magic, shift);
    } else {
        return val / divisor;
    }
}

template <typename VAL_T, typename IDX_T, typename PROCESS_T, typename FASTDIV_T, uint32_t threadDim, int NDIM>
__simt_vf__ __aicore__ LAUNCH_BOUND(threadDim) inline void MaxPoolWithArgmaxForwardFloorDim(
    const int64_t count, const __gm__ VAL_T* bottomData, const int64_t height, const int64_t width,
    const int32_t outputHeight, const int32_t outputWidth, const int32_t kernelH, const int32_t kernelW,
    const int32_t strideH, const int32_t strideW, const int32_t padH, const int32_t padW, const int32_t dilationH,
    const int32_t dilationW, __gm__ VAL_T* topData, __gm__ IDX_T* topMask, int32_t blockIdx, int32_t blockNum,
    FASTDIV_T m0, FASTDIV_T shift0, FASTDIV_T m1, FASTDIV_T shift1)
{
    for (FASTDIV_T index = blockIdx * blockDim.x + threadIdx.x; index < count; index = index + blockNum * blockDim.x) {
        FASTDIV_T dim0Idx = FastOrPlainDiv<FASTDIV_T, NDIM>(index, m0, shift0, static_cast<FASTDIV_T>(outputWidth));
        FASTDIV_T pw = index - dim0Idx * outputWidth;
        FASTDIV_T dim1Idx = FastOrPlainDiv<FASTDIV_T, NDIM>(dim0Idx, m1, shift1, static_cast<FASTDIV_T>(outputHeight));
        FASTDIV_T ph = dim0Idx - dim1Idx * outputHeight;
        PROCESS_T hStart = ph * strideH - padH;
        PROCESS_T wStart = pw * strideW - padW;
        PROCESS_T hEnd = (hStart + (kernelH - 1) * dilationH + 1) < height ? (hStart + (kernelH - 1) * dilationH + 1) :
                                                                              height;
        PROCESS_T wEnd = (wStart + (kernelW - 1) * dilationW + 1) < width ? (wStart + (kernelW - 1) * dilationW + 1) :
                                                                             width;
        while (hStart < 0) {
            hStart += dilationH;
        }
        while (wStart < 0) {
            wStart += dilationW;
        }
        VAL_T maxVal = AscendC::NumericLimits<VAL_T>::NegativeInfinity();
        PROCESS_T maxIdx = hStart * width + wStart;
        auto btmData = bottomData + dim1Idx * height * width;
        for (PROCESS_T h = hStart; h < hEnd; h += dilationH) {
            for (PROCESS_T w = wStart; w < wEnd; w += dilationW) {
                PROCESS_T idxOffset = h * width + w;
                VAL_T val = static_cast<VAL_T>(btmData[idxOffset]);
                CycleUpdate<VAL_T, PROCESS_T>(val, idxOffset, &maxVal, &maxIdx);
            }
        }
        topData[index] = static_cast<VAL_T>(maxVal);
        topMask[index] = static_cast<IDX_T>(maxIdx);
    }
}

template <typename VAL_T, typename IDX_T, typename PROCESS_T, typename FASTDIV_T, uint32_t threadDim, int NDIM>
__simt_vf__ __aicore__ LAUNCH_BOUND(threadDim) inline void MaxPoolWithArgmaxForwardDepthDim(
    const int64_t count, const __gm__ VAL_T* bottomData, const int64_t dSize, const int64_t height, const int64_t width,
    const int32_t outputDi, const int32_t outputHeight, const int32_t outputWidth, const int32_t kernelD,
    const int32_t kernelH, const int32_t kernelW, const int32_t strideD, const int32_t strideH, const int32_t strideW,
    const int32_t padD, const int32_t padH, const int32_t padW, const int32_t dilationD, const int32_t dilationH,
    const int32_t dilationW, __gm__ VAL_T* topData, __gm__ IDX_T* topMask, int32_t blockIdx, int32_t blockNum,
    FASTDIV_T m0, FASTDIV_T shift0, FASTDIV_T m1, FASTDIV_T shift1, FASTDIV_T m2, FASTDIV_T shift2)
{
    for (FASTDIV_T index = blockIdx * blockDim.x + threadIdx.x; index < count; index = index + blockNum * blockDim.x) {
        FASTDIV_T dim0Idx = FastOrPlainDiv<FASTDIV_T, NDIM>(index, m0, shift0, static_cast<FASTDIV_T>(outputWidth));
        FASTDIV_T pw = index - dim0Idx * outputWidth;
        FASTDIV_T dim1Idx = FastOrPlainDiv<FASTDIV_T, NDIM>(dim0Idx, m1, shift1, static_cast<FASTDIV_T>(outputHeight));
        FASTDIV_T ph = dim0Idx - dim1Idx * outputHeight;
        FASTDIV_T nxc = FastOrPlainDiv<FASTDIV_T, NDIM>(dim1Idx, m2, shift2, static_cast<FASTDIV_T>(outputDi));
        FASTDIV_T pd = dim1Idx - nxc * outputDi;
        PROCESS_T dStart = pd * strideD - padD;
        PROCESS_T hStart = ph * strideH - padH;
        PROCESS_T wStart = pw * strideW - padW;
        PROCESS_T dEnd = (dStart + (kernelD - 1) * dilationD + 1) < dSize ? (dStart + (kernelD - 1) * dilationD + 1) :
                                                                            dSize;
        PROCESS_T hEnd = (hStart + (kernelH - 1) * dilationH + 1) < height ? (hStart + (kernelH - 1) * dilationH + 1) :
                                                                              height;
        PROCESS_T wEnd = (wStart + (kernelW - 1) * dilationW + 1) < width ? (wStart + (kernelW - 1) * dilationW + 1) :
                                                                             width;
        while (dStart < 0) {
            dStart += dilationD;
        }
        while (hStart < 0) {
            hStart += dilationH;
        }
        while (wStart < 0) {
            wStart += dilationW;
        }

        VAL_T maxVal = AscendC::NumericLimits<VAL_T>::NegativeInfinity();
        PROCESS_T maxIdx = dStart * height * width + hStart * width + wStart;
        auto firData = bottomData + nxc * dSize * height * width;
        for (PROCESS_T d = dStart; d < dEnd; d += dilationD) {
            for (PROCESS_T h = hStart; h < hEnd; h += dilationH) {
                for (PROCESS_T w = wStart; w < wEnd; w += dilationW) {
                    PROCESS_T idxOffset = d * height * width + h * width + w;
                    VAL_T val = static_cast<VAL_T>(firData[idxOffset]);
                    CycleUpdate<VAL_T, PROCESS_T>(val, idxOffset, &maxVal, &maxIdx);
                }
            }
        }
        topData[index] = static_cast<VAL_T>(maxVal);
        topMask[index] = static_cast<IDX_T>(maxIdx);
    }
}

template <typename VAL_T, typename IDX_T, typename PROCESS_T, typename FASTDIV_T, uint32_t threadDim, int NDIM>
__simt_vf__ __aicore__ LAUNCH_BOUND(threadDim) inline void MaxPoolWithArgmaxForwardNhwcFloorDim(
    const int64_t count, const __gm__ VAL_T* bottomData, const int64_t channels, const int64_t height,
    const int64_t width, const int32_t outputHeight, const int32_t outputWidth, const int32_t kernelH,
    const int32_t kernelW, const int32_t strideH, const int32_t strideW, const int32_t padH, const int32_t padW,
    const int32_t dilationH, const int32_t dilationW, __gm__ VAL_T* topData, __gm__ IDX_T* topMask, int32_t blockIdx,
    int32_t blockNum, FASTDIV_T m0, FASTDIV_T shift0, FASTDIV_T m1, FASTDIV_T shift1, FASTDIV_T m2, FASTDIV_T shift2)
{
    for (FASTDIV_T index = blockIdx * blockDim.x + threadIdx.x; index < count; index = index + blockNum * blockDim.x) {
        FASTDIV_T dim0Idx = FastOrPlainDiv<FASTDIV_T, NDIM>(index, m0, shift0, static_cast<FASTDIV_T>(channels));
        FASTDIV_T c = index - dim0Idx * channels;
        FASTDIV_T dim1Idx = FastOrPlainDiv<FASTDIV_T, NDIM>(dim0Idx, m1, shift1, static_cast<FASTDIV_T>(outputWidth));
        FASTDIV_T pw = dim0Idx - dim1Idx * outputWidth;
        FASTDIV_T dim2Idx = FastOrPlainDiv<FASTDIV_T, NDIM>(dim1Idx, m2, shift2, static_cast<FASTDIV_T>(outputHeight));
        FASTDIV_T ph = dim1Idx - dim2Idx * outputHeight;
        PROCESS_T hStart = ph * strideH - padH;
        PROCESS_T wStart = pw * strideW - padW;
        PROCESS_T hEnd = (hStart + (kernelH - 1) * dilationH + 1) < height ? (hStart + (kernelH - 1) * dilationH + 1) :
                                                                              height;
        PROCESS_T wEnd = (wStart + (kernelW - 1) * dilationW + 1) < width ? (wStart + (kernelW - 1) * dilationW + 1) :
                                                                             width;
        while (hStart < 0) {
            hStart += dilationH;
        }
        while (wStart < 0) {
            wStart += dilationW;
        }
        VAL_T maxVal = AscendC::NumericLimits<VAL_T>::NegativeInfinity();
        PROCESS_T maxIdx = hStart * width + wStart;
        auto btmData = bottomData + (dim2Idx * height * width * channels) + c;
        for (PROCESS_T h = hStart; h < hEnd; h += dilationH) {
            for (PROCESS_T w = wStart; w < wEnd; w += dilationW) {
                PROCESS_T idxOffset = h * width + w;
                VAL_T val = static_cast<VAL_T>(btmData[idxOffset * channels]);
                CycleUpdate<VAL_T, PROCESS_T>(val, idxOffset, &maxVal, &maxIdx);
            }
        }
        topData[index] = static_cast<VAL_T>(maxVal);
        topMask[index] = static_cast<IDX_T>(maxIdx);
    }
}

template <typename VAL_T, typename IDX_T, typename PROCESS_T, typename FASTDIV_T, uint32_t threadDim, int NDIM>
__simt_vf__ __aicore__ LAUNCH_BOUND(threadDim) inline void MaxPoolWithArgmaxForwardNdhwc(
    const int64_t count, const __gm__ VAL_T* bottomData, const int64_t channels, const int64_t dSize,
    const int64_t height, const int64_t width, const int32_t outputDi, const int32_t outputHeight,
    const int32_t outputWidth, const int32_t kernelD, const int32_t kernelH, const int32_t kernelW,
    const int32_t strideD, const int32_t strideH, const int32_t strideW, const int32_t padD, const int32_t padH,
    const int32_t padW, const int32_t dilationD, const int32_t dilationH, const int32_t dilationW,
    __gm__ VAL_T* topData, __gm__ IDX_T* topMask, int32_t blockIdx, int32_t blockNum, FASTDIV_T m0, FASTDIV_T shift0,
    FASTDIV_T m1, FASTDIV_T shift1, FASTDIV_T m2, FASTDIV_T shift2, FASTDIV_T m3, FASTDIV_T shift3)
{
    for (FASTDIV_T index = blockIdx * blockDim.x + threadIdx.x; index < count; index = index + blockNum * blockDim.x) {
        FASTDIV_T dim0Idx = FastOrPlainDiv<FASTDIV_T, NDIM>(index, m0, shift0, static_cast<FASTDIV_T>(channels));
        FASTDIV_T c = index - dim0Idx * channels;
        FASTDIV_T dim1Idx = FastOrPlainDiv<FASTDIV_T, NDIM>(dim0Idx, m1, shift1, static_cast<FASTDIV_T>(outputWidth));
        FASTDIV_T pw = dim0Idx - dim1Idx * outputWidth;
        FASTDIV_T dim2Idx = FastOrPlainDiv<FASTDIV_T, NDIM>(dim1Idx, m2, shift2, static_cast<FASTDIV_T>(outputHeight));
        FASTDIV_T ph = dim1Idx - dim2Idx * outputHeight;
        FASTDIV_T n = FastOrPlainDiv<FASTDIV_T, NDIM>(dim2Idx, m3, shift3, static_cast<FASTDIV_T>(outputDi));
        FASTDIV_T pd = dim2Idx - n * outputDi;
        PROCESS_T dStart = pd * strideD - padD;
        PROCESS_T hStart = ph * strideH - padH;
        PROCESS_T wStart = pw * strideW - padW;
        PROCESS_T dEnd = (dStart + (kernelD - 1) * dilationD + 1) < dSize ? (dStart + (kernelD - 1) * dilationD + 1) :
                                                                            dSize;
        PROCESS_T hEnd = (hStart + (kernelH - 1) * dilationH + 1) < height ? (hStart + (kernelH - 1) * dilationH + 1) :
                                                                              height;
        PROCESS_T wEnd = (wStart + (kernelW - 1) * dilationW + 1) < width ? (wStart + (kernelW - 1) * dilationW + 1) :
                                                                             width;
        while (dStart < 0) {
            dStart += dilationD;
        }
        while (hStart < 0) {
            hStart += dilationH;
        }
        while (wStart < 0) {
            wStart += dilationW;
        }
        VAL_T maxVal = AscendC::NumericLimits<VAL_T>::NegativeInfinity();
        PROCESS_T maxIdx = dStart * height * width + hStart * width + wStart;
        auto firData = bottomData + (n * dSize * height * width * channels) + c;
        for (PROCESS_T d = dStart; d < dEnd; d += dilationD) {
            for (PROCESS_T h = hStart; h < hEnd; h += dilationH) {
                for (PROCESS_T w = wStart; w < wEnd; w += dilationW) {
                    PROCESS_T idxOffset = d * height * width + h * width + w;
                    VAL_T val = static_cast<VAL_T>(firData[idxOffset * channels]);
                    CycleUpdate<VAL_T, PROCESS_T>(val, idxOffset, &maxVal, &maxIdx);
                }
            }
        }
        topData[index] = static_cast<VAL_T>(maxVal);
        topMask[index] = static_cast<IDX_T>(maxIdx);
    }
}

template <typename VALUE_T, typename INDICES_T, int NDIM, int Format_T, bool useINT64Index,
          uint32_t threadDim = DEFAULT_THREAD_DIM>
class MaxPoolWithArgmaxSimt {
public:
    __aicore__ inline MaxPoolWithArgmaxSimt(const MaxPoolWithArgmaxSimtParams& params)
        : params_(params), blockIdx_(GetBlockIdx()), blockNum_(GetBlockNum())
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR indices);
    __aicore__ inline void Process();
    __aicore__ inline void Compute() const;

private:
    AscendC::GlobalTensor<VALUE_T> x_;
    AscendC::GlobalTensor<VALUE_T> y_;
    AscendC::GlobalTensor<INDICES_T> indices_;
    const MaxPoolWithArgmaxSimtParams params_;
    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 1;
};

template <typename VALUE_T, typename INDICES_T, int NDIM, int Format_T, bool useINT64Index, uint32_t threadDim>
__aicore__ inline void MaxPoolWithArgmaxSimt<VALUE_T, INDICES_T, NDIM, Format_T, useINT64Index, threadDim>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR indices)
{
    x_.SetGlobalBuffer((__gm__ VALUE_T*)(x));
    y_.SetGlobalBuffer((__gm__ VALUE_T*)(y));
    indices_.SetGlobalBuffer((__gm__ INDICES_T*)(indices));
}

template <typename VALUE_T, typename INDICES_T, int NDIM, int Format_T, bool useINT64Index, uint32_t threadDim>
__aicore__ inline void MaxPoolWithArgmaxSimt<VALUE_T, INDICES_T, NDIM, Format_T, useINT64Index, threadDim>::Process()
{
    Compute();
}

template <typename VALUE_T, typename INDICES_T, int NDIM, int Format_T, bool useINT64Index, uint32_t threadDim>
__aicore__ inline void MaxPoolWithArgmaxSimt<VALUE_T, INDICES_T, NDIM, Format_T, useINT64Index, threadDim>::Compute()
    const
{
    const int64_t nbatch = params_.nDim;
    const int64_t inputChannel = params_.cDim;
    const int64_t inputDepth = params_.dInDim;
    const int64_t inputHeight = params_.hInDim;
    const int64_t inputWidth = params_.wInDim;
    const int64_t outputDepth = params_.dOutDim;
    const int64_t outputHeight = params_.hOutDim;
    const int64_t outputWidth = params_.wOutDim;
    const int32_t kD = static_cast<int32_t>(params_.kSizeD);
    const int32_t kH = static_cast<int32_t>(params_.kSizeH);
    const int32_t kW = static_cast<int32_t>(params_.kSizeW);
    const int32_t sD = static_cast<int32_t>(params_.stridesD);
    const int32_t sH = static_cast<int32_t>(params_.stridesH);
    const int32_t sW = static_cast<int32_t>(params_.stridesW);
    const int32_t padD = static_cast<int32_t>(params_.padD);
    const int32_t padH = static_cast<int32_t>(params_.padH);
    const int32_t padW = static_cast<int32_t>(params_.padW);
    const int32_t dilationD = static_cast<int32_t>(params_.dilationD);
    const int32_t dilationH = static_cast<int32_t>(params_.dilationH);
    const int32_t dilationW = static_cast<int32_t>(params_.dilationW);

    auto inputData = (__gm__ VALUE_T*)x_.GetPhyAddr();
    auto outputData = (__gm__ VALUE_T*)y_.GetPhyAddr();
    auto indicesData = (__gm__ INDICES_T*)indices_.GetPhyAddr();
    if constexpr (NDIM == 2) {
        int64_t totalSize = nbatch * inputChannel * outputHeight * outputWidth;
        if constexpr (Format_T == 0 && !useINT64Index) {
            uint32_t m_[2] = {1, 1};
            uint32_t shift_[2] = {1, 1};
            GetUintDivMagicAndShift(m_[DIM_W], shift_[DIM_W], static_cast<uint32_t>(outputWidth));
            GetUintDivMagicAndShift(m_[DIM_H], shift_[DIM_H], static_cast<uint32_t>(outputHeight));
            asc_vf_call<MaxPoolWithArgmaxForwardFloorDim<VALUE_T, INDICES_T, int32_t, uint32_t, threadDim, NDIM>>(
                dim3(threadDim), totalSize, inputData, inputHeight, inputWidth, outputHeight, outputWidth, kH, kW, sH,
                sW, padH, padW, dilationH, dilationW, outputData, indicesData, blockIdx_, blockNum_, m_[DIM_W],
                shift_[DIM_W], m_[DIM_H], shift_[DIM_H]);
        } else if constexpr (Format_T == 1 && !useINT64Index) {
            uint32_t m_[3] = {1, 1, 1};
            uint32_t shift_[3] = {1, 1, 1};
            GetUintDivMagicAndShift(m_[DIM_W], shift_[DIM_W], static_cast<uint32_t>(inputChannel));
            GetUintDivMagicAndShift(m_[DIM_H], shift_[DIM_H], static_cast<uint32_t>(outputWidth));
            GetUintDivMagicAndShift(m_[DIM_D], shift_[DIM_D], static_cast<uint32_t>(outputHeight));
            asc_vf_call<MaxPoolWithArgmaxForwardNhwcFloorDim<VALUE_T, INDICES_T, int32_t, uint32_t, threadDim, NDIM>>(
                dim3(threadDim), totalSize, inputData, inputChannel, inputHeight, inputWidth, outputHeight, outputWidth,
                kH, kW, sH, sW, padH, padW, dilationH, dilationW, outputData, indicesData, blockIdx_, blockNum_,
                m_[DIM_W], shift_[DIM_W], m_[DIM_H], shift_[DIM_H], m_[DIM_D], shift_[DIM_D]);
        } else if constexpr (Format_T == 0 && useINT64Index) {
            uint64_t m_[2] = {1, 1};
            uint64_t shift_[2] = {1, 1};
            GetUintDivMagicAndShift(m_[DIM_W], shift_[DIM_W], static_cast<uint64_t>(outputWidth));
            GetUintDivMagicAndShift(m_[DIM_H], shift_[DIM_H], static_cast<uint64_t>(outputHeight));
            asc_vf_call<MaxPoolWithArgmaxForwardFloorDim<VALUE_T, INDICES_T, int64_t, uint64_t, threadDim, NDIM>>(
                dim3(threadDim), totalSize, inputData, inputHeight, inputWidth, outputHeight, outputWidth, kH, kW, sH,
                sW, padH, padW, dilationH, dilationW, outputData, indicesData, blockIdx_, blockNum_, m_[DIM_W],
                shift_[DIM_W], m_[DIM_H], shift_[DIM_H]);
        } else if constexpr (Format_T == 1 && useINT64Index) {
            uint64_t m_[3] = {1, 1, 1};
            uint64_t shift_[3] = {1, 1, 1};
            GetUintDivMagicAndShift(m_[DIM_W], shift_[DIM_W], static_cast<uint64_t>(inputChannel));
            GetUintDivMagicAndShift(m_[DIM_H], shift_[DIM_H], static_cast<uint64_t>(outputWidth));
            GetUintDivMagicAndShift(m_[DIM_D], shift_[DIM_D], static_cast<uint64_t>(outputHeight));
            asc_vf_call<MaxPoolWithArgmaxForwardNhwcFloorDim<VALUE_T, INDICES_T, int64_t, uint64_t, threadDim, NDIM>>(
                dim3(threadDim), totalSize, inputData, inputChannel, inputHeight, inputWidth, outputHeight, outputWidth,
                kH, kW, sH, sW, padH, padW, dilationH, dilationW, outputData, indicesData, blockIdx_, blockNum_,
                m_[DIM_W], shift_[DIM_W], m_[DIM_H], shift_[DIM_H], m_[DIM_D], shift_[DIM_D]);
        }
    } else {
        int64_t totalSize = nbatch * inputChannel * outputDepth * outputHeight * outputWidth;
        if constexpr (Format_T == 0 && !useINT64Index) {
            uint32_t m_[3] = {1, 1, 1};
            uint32_t shift_[3] = {1, 1, 1};
            GetUintDivMagicAndShift(m_[DIM_W], shift_[DIM_W], static_cast<uint32_t>(outputWidth));
            GetUintDivMagicAndShift(m_[DIM_H], shift_[DIM_H], static_cast<uint32_t>(outputHeight));
            GetUintDivMagicAndShift(m_[DIM_D], shift_[DIM_D], static_cast<uint32_t>(outputDepth));
            asc_vf_call<MaxPoolWithArgmaxForwardDepthDim<VALUE_T, INDICES_T, int32_t, uint32_t, threadDim, NDIM>>(
                dim3(threadDim), totalSize, inputData, inputDepth, inputHeight, inputWidth, outputDepth, outputHeight,
                outputWidth, kD, kH, kW, sD, sH, sW, padD, padH, padW, dilationD, dilationH, dilationW, outputData,
                indicesData, blockIdx_, blockNum_, m_[DIM_W], shift_[DIM_W], m_[DIM_H], shift_[DIM_H], m_[DIM_D],
                shift_[DIM_D]);
        } else if constexpr (Format_T == 1 && !useINT64Index) {
            uint32_t m_[4] = {1, 1, 1, 1};
            uint32_t shift_[4] = {1, 1, 1, 1};
            GetUintDivMagicAndShift(m_[DIM_W], shift_[DIM_W], static_cast<uint32_t>(inputChannel));
            GetUintDivMagicAndShift(m_[DIM_H], shift_[DIM_H], static_cast<uint32_t>(outputWidth));
            GetUintDivMagicAndShift(m_[DIM_D], shift_[DIM_D], static_cast<uint32_t>(outputHeight));
            uint32_t m2D, shift2D;
            GetUintDivMagicAndShift(m2D, shift2D, static_cast<uint32_t>(outputDepth));
            asc_vf_call<MaxPoolWithArgmaxForwardNdhwc<VALUE_T, INDICES_T, int32_t, uint32_t, threadDim, NDIM>>(
                dim3(threadDim), totalSize, inputData, inputChannel, inputDepth, inputHeight, inputWidth, outputDepth,
                outputHeight, outputWidth, kD, kH, kW, sD, sH, sW, padD, padH, padW, dilationD, dilationH, dilationW,
                outputData, indicesData, blockIdx_, blockNum_, m_[DIM_W], shift_[DIM_W], m_[DIM_H], shift_[DIM_H],
                m_[DIM_D], shift_[DIM_D], m2D, shift2D);
        } else if constexpr (Format_T == 0 && useINT64Index) {
            uint64_t m_[3] = {1, 1, 1};
            uint64_t shift_[3] = {1, 1, 1};
            GetUintDivMagicAndShift(m_[DIM_W], shift_[DIM_W], static_cast<uint64_t>(outputWidth));
            GetUintDivMagicAndShift(m_[DIM_H], shift_[DIM_H], static_cast<uint64_t>(outputHeight));
            GetUintDivMagicAndShift(m_[DIM_D], shift_[DIM_D], static_cast<uint64_t>(outputDepth));
            asc_vf_call<MaxPoolWithArgmaxForwardDepthDim<VALUE_T, INDICES_T, int64_t, uint64_t, threadDim, NDIM>>(
                dim3(threadDim), totalSize, inputData, inputDepth, inputHeight, inputWidth, outputDepth, outputHeight,
                outputWidth, kD, kH, kW, sD, sH, sW, padD, padH, padW, dilationD, dilationH, dilationW, outputData,
                indicesData, blockIdx_, blockNum_, m_[DIM_W], shift_[DIM_W], m_[DIM_H], shift_[DIM_H], m_[DIM_D],
                shift_[DIM_D]);
        } else if constexpr (Format_T == 1 && useINT64Index) {
            uint64_t m_[4] = {1, 1, 1, 1};
            uint64_t shift_[4] = {1, 1, 1, 1};
            GetUintDivMagicAndShift(m_[DIM_W], shift_[DIM_W], static_cast<uint64_t>(inputChannel));
            GetUintDivMagicAndShift(m_[DIM_H], shift_[DIM_H], static_cast<uint64_t>(outputWidth));
            GetUintDivMagicAndShift(m_[DIM_D], shift_[DIM_D], static_cast<uint64_t>(outputHeight));
            uint64_t m2D, shift2D;
            GetUintDivMagicAndShift(m2D, shift2D, static_cast<uint64_t>(outputDepth));
            asc_vf_call<MaxPoolWithArgmaxForwardNdhwc<VALUE_T, INDICES_T, int64_t, uint64_t, threadDim, NDIM>>(
                dim3(threadDim), totalSize, inputData, inputChannel, inputDepth, inputHeight, inputWidth, outputDepth,
                outputHeight, outputWidth, kD, kH, kW, sD, sH, sW, padD, padH, padW, dilationD, dilationH, dilationW,
                outputData, indicesData, blockIdx_, blockNum_, m_[DIM_W], shift_[DIM_W], m_[DIM_H], shift_[DIM_H],
                m_[DIM_D], shift_[DIM_D], m2D, shift2D);
        }
    }
}
} // namespace MaxPoolWithArgmaxSimtNameSpace

#endif // MAX_POOL_WITH_ARGMAX_SIMT_H