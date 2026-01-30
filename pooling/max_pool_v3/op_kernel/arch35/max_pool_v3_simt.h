/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file max_pool_simt_v3.h
 * \brief max_pool_v3 implied by simt
 */

#ifndef CANN_MAX_POOL_V3_SIMT_H
#define CANN_MAX_POOL_V3_SIMT_H
#include "max_pool_v3_common.h"
namespace MaxPoolV3 {
#ifdef __CCE_KT_TEST__
#define LAUNCH_BOUND(threads)
#endif

using namespace AscendC;
constexpr int NCHW_FORMAT = 0;
constexpr int NHWC_FORMAT = 1;

namespace SimtProcV3 {
constexpr static uint32_t THREAD_DIM = 1024;

__aicore__ inline static void CycleUpdate(float val, float* maxval)
{
    if ((static_cast<float>(val) > *maxval) || Simt::IsNan(val)) {
        *maxval = val;
    }
}
} // namespace SimtProcV3

// Add IDX_T as third template parameter for index type (int32_t / int64_t)
template <typename VALUE_T, int Format_T, typename IDX_T>
class MaxPoolV3Simt {
public:
    __aicore__ inline MaxPoolV3Simt(TPipe* pipe, const MaxPoolV3SIMTTilingData* __restrict tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();
    __aicore__ inline void Compute() const;

private:
    AscendC::GlobalTensor<VALUE_T> x_;
    AscendC::GlobalTensor<VALUE_T> y_;
    const MaxPoolV3SIMTTilingData* tilingData_;
    TPipe* pipe_;
    uint32_t coreIdx_ = 0;
    uint32_t coreNum_ = 1;
    const uint32_t F32_NEG_INF = 0xff800000;
};

template <typename VALUE_T, int Format_T, typename IDX_T>
__aicore__ inline void MaxPoolV3Simt<VALUE_T, Format_T, IDX_T>::Init(GM_ADDR x, GM_ADDR y)
{
    x_.SetGlobalBuffer((__gm__ VALUE_T*)(x));
    y_.SetGlobalBuffer((__gm__ VALUE_T*)(y));
}

template <typename VALUE_T, int Format_T, typename IDX_T>
__aicore__ inline void MaxPoolV3Simt<VALUE_T, Format_T, IDX_T>::Process()
{
    Compute();
}

template <typename scalar_t, typename idx_t>
__simt_vf__ __aicore__ LAUNCH_BOUND(SimtProcV3::THREAD_DIM) inline void MaxPoolForwardNchw(
    const idx_t count,
    const __gm__ scalar_t* bottomData,
    const idx_t height,
    const idx_t width,
    const idx_t outputHeight,
    const idx_t outputWidth,
    const idx_t kernelH,
    const idx_t kernelW,
    const idx_t strideH,
    const idx_t strideW,
    const idx_t padT,
    const idx_t padL,
    __gm__ scalar_t* topData,
    int coreIdx,
    int coreNum)
{
    for (idx_t index = coreIdx * SimtProcV3::THREAD_DIM + Simt::GetThreadIdx();
         index < count;
         index += coreNum * SimtProcV3::THREAD_DIM) {

        idx_t pw = index % outputWidth;
        idx_t ph = (index / outputWidth) % outputHeight;
        idx_t nxc = index / (outputHeight * outputWidth);

        idx_t hstart = ph * strideH - padT;
        idx_t wstart = pw * strideW - padL;
        idx_t hend = hstart + kernelH;
        idx_t wend = wstart + kernelW;

        if (hend > height) hend = height;
        if (wend > width) wend = width;

        while (hstart < 0) hstart++;
        while (wstart < 0) wstart++;

        float maxval = *reinterpret_cast<const float*>(&F32_NEG_INF);
        auto btmData = bottomData + nxc * height * width;

        for (idx_t h = hstart; h < hend; h++) {
            for (idx_t w = wstart; w < wend; w++) {
                float val = static_cast<float>(btmData[h * width + w]);
                SimtProcV3::CycleUpdate(val, &maxval);
            }
        }

        topData[index] = static_cast<scalar_t>(maxval);
    }
}

template <typename scalar_t, typename idx_t>
__simt_vf__ __aicore__ LAUNCH_BOUND(SimtProcV3::THREAD_DIM) inline void MaxPoolForwardNhwc(
    const idx_t count,
    const __gm__ scalar_t* bottomData,
    const idx_t channels,
    const idx_t height,
    const idx_t width,
    const idx_t outputHeight,
    const idx_t outputWidth,
    const idx_t kernelH,
    const idx_t kernelW,
    const idx_t strideH,
    const idx_t strideW,
    const idx_t padT,
    const idx_t padL,
    __gm__ scalar_t* topData,
    int coreIdx,
    int coreNum)
{
    for (idx_t index = coreIdx * SimtProcV3::THREAD_DIM + Simt::GetThreadIdx();
         index < count;
         index += coreNum * SimtProcV3::THREAD_DIM) {

        idx_t c = index % channels;
        idx_t pw = (index / channels) % outputWidth;
        idx_t ph = (index / channels / outputWidth) % outputHeight;
        idx_t n = index / (channels * outputHeight * outputWidth);

        idx_t hstart = ph * strideH - padT;
        idx_t wstart = pw * strideW - padL;
        idx_t hend = hstart + kernelH;
        idx_t wend = wstart + kernelW;

        if (hend > height) hend = height;
        if (wend > width) wend = width;

        while (hstart < 0) hstart++;
        while (wstart < 0) wstart++;

        float maxval = *reinterpret_cast<const float*>(&F32_NEG_INF);
        auto btmData = bottomData + n * height * width * channels;

        for (idx_t h = hstart; h < hend; h++) {
            for (idx_t w = wstart; w < wend; w++) {
                float val = static_cast<float>(btmData[(h * width + w) * channels + c]);
                SimtProcV3::CycleUpdate(val, &maxval);
            }
        }

        topData[index] = static_cast<scalar_t>(maxval);
    }
}

template <typename VALUE_T, int Format_T, typename IDX_T>
__aicore__ inline void MaxPoolV3Simt<VALUE_T, Format_T, IDX_T>::Compute() const
{
    const IDX_T kH = static_cast<IDX_T>(tilingData_->kH);
    const IDX_T kW = static_cast<IDX_T>(tilingData_->kW);
    const IDX_T sH = static_cast<IDX_T>(tilingData_->sH);
    const IDX_T sW = static_cast<IDX_T>(tilingData_->sW);
    const IDX_T padT = static_cast<IDX_T>(tilingData_->tPad);
    const IDX_T padL = static_cast<IDX_T>(tilingData_->lPad);
    const IDX_T nbatch = static_cast<IDX_T>(tilingData_->batches);
    const IDX_T inputChannel = static_cast<IDX_T>(tilingData_->channel);
    const IDX_T inputHeight = static_cast<IDX_T>(tilingData_->hInDim);
    const IDX_T inputWidth = static_cast<IDX_T>(tilingData_->wInDim);
    const IDX_T outputHeight = static_cast<IDX_T>(tilingData_->hOutDim);
    const IDX_T outputWidth = static_cast<IDX_T>(tilingData_->wOutDim);

    auto inputData = (__gm__ VALUE_T*)x_.GetPhyAddr();
    auto outputData = (__gm__ VALUE_T*)y_.GetPhyAddr();

    IDX_T totalCount = nbatch * inputChannel * outputHeight * outputWidth;

    if constexpr (Format_T == NCHW_FORMAT) {
        Simt::VF_CALL<MaxPoolForwardNchw<VALUE_T, IDX_T>>(
            Simt::Dim3(SimtProcV3::THREAD_DIM),
            totalCount,
            inputData, inputHeight, inputWidth,
            outputHeight, outputWidth,
            kH, kW, sH, sW, padT, padL,
            outputData, coreIdx_, coreNum_);
    } else {
        Simt::VF_CALL<MaxPoolForwardNhwc<VALUE_T, IDX_T>>(
            Simt::Dim3(SimtProcV3::THREAD_DIM),
            totalCount,
            inputData, inputChannel, inputHeight, inputWidth,
            outputHeight, outputWidth,
            kH, kW, sH, sW, padT, padL,
            outputData, coreIdx_, coreNum_);
    }
}
} // namespace MaxPoolV3
#endif // CANN_MAX_POOL_V3_SIMT_H