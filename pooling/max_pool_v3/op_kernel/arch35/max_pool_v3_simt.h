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
 * \brief MaxPoolV3 implemented using SIMT programming model.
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

    __aicore__ inline static void CycleUpdate(float val, float* maxval) {
        if ((static_cast<float>(val) > *maxval) || Simt::IsNan(val)) {
            *maxval = val;
        }
    }
} // namespace SimtProcV3

template <typename VALUE_T, int Format_T, typename IDX_T, typename DIV_T>
class MaxPoolV3Simt {
public:
    __aicore__ inline MaxPoolV3Simt(TPipe* pipe, const MaxPoolV3SIMTTilingData* __restrict tilingData)
        : pipe_(pipe), tilingData_(tilingData) {}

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

template <typename VALUE_T, int Format_T, typename IDX_T, typename DIV_T>
__aicore__ inline void MaxPoolV3Simt<VALUE_T, Format_T, IDX_T, DIV_T>::Init(GM_ADDR x, GM_ADDR y) {
    x_.SetGlobalBuffer((__gm__ VALUE_T*)(x));
    y_.SetGlobalBuffer((__gm__ VALUE_T*)(y));
}

template <typename VALUE_T, int Format_T, typename IDX_T, typename DIV_T>
__aicore__ inline void MaxPoolV3Simt<VALUE_T, Format_T, IDX_T, DIV_T>::Process() {
    Compute();
}

template <typename scalar_t, typename IDX_T, typename DIV_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SimtProcV3::THREAD_DIM) inline void MaxPoolForwardNchw(
    const IDX_T count,
    const __gm__ scalar_t* bottomData,
    const IDX_T height,
    const IDX_T width,
    const IDX_T outputHeight,
    const IDX_T outputWidth,
    const IDX_T kernelH,
    const IDX_T kernelW,
    const IDX_T strideH,
    const IDX_T strideW,
    const IDX_T padT,
    const IDX_T padL,
    __gm__ scalar_t* topData,
    int coreIdx,
    int coreNum,
    const DIV_T magic_output_width,
    const DIV_T shift_output_width,
    const DIV_T magic_output_height,
    const DIV_T shift_output_height)
{
    for (IDX_T index = coreIdx * SimtProcV3::THREAD_DIM + Simt::GetThreadIdx();
         index < count;
         index += coreNum * SimtProcV3::THREAD_DIM) {

        const DIV_T uindex = static_cast<DIV_T>(index);
        const DIV_T u_output_width = static_cast<DIV_T>(outputWidth);
        const DIV_T u_output_height = static_cast<DIV_T>(outputHeight);

        // pw = index % outputWidth
        const DIV_T q_w = Simt::UintDiv(uindex, magic_output_width, shift_output_width);
        const IDX_T pw = static_cast<IDX_T>(uindex - q_w * u_output_width);

        // ph = (index / outputWidth) % outputHeight
        const DIV_T q_h = Simt::UintDiv(q_w, magic_output_height, shift_output_height);
        const IDX_T ph = static_cast<IDX_T>(q_w - q_h * u_output_height);

        // nxc = index / (outputHeight * outputWidth)
        const IDX_T nxc = static_cast<IDX_T>(q_h);

        IDX_T hstart = ph * strideH - padT;
        IDX_T wstart = pw * strideW - padL;
        IDX_T hend = hstart + kernelH;
        IDX_T wend = wstart + kernelW;

        if (hend > height) hend = height;
        if (wend > width) wend = width;
        while (hstart < 0) hstart++;
        while (wstart < 0) wstart++;

        float maxval = *reinterpret_cast<const float*>(&F32_NEG_INF);
        const __gm__ scalar_t* btmData = bottomData + static_cast<size_t>(nxc) * height * width;

        for (IDX_T h = hstart; h < hend; ++h) {
            for (IDX_T w = wstart; w < wend; ++w) {
                float val = static_cast<float>(btmData[static_cast<size_t>(h) * width + w]);
                SimtProcV3::CycleUpdate(val, &maxval);
            }
        }

        topData[index] = static_cast<scalar_t>(maxval);
    }
}

template <typename scalar_t, typename IDX_T, typename DIV_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SimtProcV3::THREAD_DIM) inline void MaxPoolForwardNhwc(
    const IDX_T count,
    const __gm__ scalar_t* bottomData,
    const IDX_T channels,
    const IDX_T height,
    const IDX_T width,
    const IDX_T outputHeight,
    const IDX_T outputWidth,
    const IDX_T kernelH,
    const IDX_T kernelW,
    const IDX_T strideH,
    const IDX_T strideW,
    const IDX_T padT,
    const IDX_T padL,
    __gm__ scalar_t* topData,
    int coreIdx,
    int coreNum,
    const DIV_T magic_channels,
    const DIV_T shift_channels,
    const DIV_T magic_output_height,
    const DIV_T shift_output_height,
    const DIV_T magic_output_width,
    const DIV_T shift_output_width)
{
    for (IDX_T index = coreIdx * SimtProcV3::THREAD_DIM + Simt::GetThreadIdx();
         index < count;
         index += coreNum * SimtProcV3::THREAD_DIM) {

        const DIV_T uindex = static_cast<DIV_T>(index);
        const DIV_T u_channels = static_cast<DIV_T>(channels);
        const DIV_T u_output_width = static_cast<DIV_T>(outputWidth);
        const DIV_T u_output_height = static_cast<DIV_T>(outputHeight);

        // c = index % channels
        const DIV_T q_c = Simt::UintDiv(uindex, magic_channels, shift_channels);
        const IDX_T c = static_cast<IDX_T>(uindex - q_c * u_channels);

        // pw = (index / channels) % outputWidth
        const DIV_T q_w = Simt::UintDiv(q_c, magic_output_width, shift_output_width);
        const IDX_T pw = static_cast<IDX_T>(q_c - q_w * u_output_width);

        // ph = (index / channels / outputWidth) % outputHeight
        const DIV_T q_h = Simt::UintDiv(q_w, magic_output_height, shift_output_height);
        const IDX_T ph = static_cast<IDX_T>(q_w - q_h * u_output_height);

        // n = index / (channels * outputHeight * outputWidth)
        const IDX_T n = static_cast<IDX_T>(q_h);

        IDX_T hstart = ph * strideH - padT;
        IDX_T wstart = pw * strideW - padL;
        IDX_T hend = hstart + kernelH;
        IDX_T wend = wstart + kernelW;

        if (hend > height) hend = height;
        if (wend > width) wend = width;
        while (hstart < 0) hstart++;
        while (wstart < 0) wstart++;

        float maxval = *reinterpret_cast<const float*>(&F32_NEG_INF);
        const __gm__ scalar_t* btmData = bottomData + static_cast<size_t>(n) * height * width * channels;

        for (IDX_T h = hstart; h < hend; ++h) {
            for (IDX_T w = wstart; w < wend; ++w) {
                float val = static_cast<float>(
                    btmData[(static_cast<size_t>(h) * width + w) * channels + c]
                );
                SimtProcV3::CycleUpdate(val, &maxval);
            }
        }

        topData[index] = static_cast<scalar_t>(maxval);
    }
}

template <typename VALUE_T, int Format_T, typename IDX_T, typename DIV_T>
__aicore__ inline void MaxPoolV3Simt<VALUE_T, Format_T, IDX_T, DIV_T>::Compute() const {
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

    const IDX_T totalCount = nbatch * inputChannel * outputHeight * outputWidth;

    DIV_T magicC = 0, shiftC = 0;
    DIV_T magicH = 0, shiftH = 0;
    DIV_T magicW = 0, shiftW = 0;

    GetUintDivMagicAndShift<DIV_T>(magicC, shiftC, static_cast<DIV_T>(inputChannel));
    GetUintDivMagicAndShift<DIV_T>(magicH, shiftH, static_cast<DIV_T>(outputHeight));
    GetUintDivMagicAndShift<DIV_T>(magicW, shiftW, static_cast<DIV_T>(outputWidth));

    if constexpr (Format_T == NCHW_FORMAT) {
        Simt::VF_CALL<MaxPoolForwardNchw<VALUE_T, IDX_T, DIV_T>>(
            Simt::Dim3(SimtProcV3::THREAD_DIM),
            totalCount,
            inputData, inputHeight, inputWidth,
            outputHeight, outputWidth,
            kH, kW, sH, sW, padT, padL,
            outputData, coreIdx_, coreNum_,
            magicW, shiftW,
            magicH, shiftH);
    } else {
        Simt::VF_CALL<MaxPoolForwardNhwc<VALUE_T, IDX_T, DIV_T>>(
            Simt::Dim3(SimtProcV3::THREAD_DIM),
            totalCount,
            inputData, inputChannel, inputHeight, inputWidth,
            outputHeight, outputWidth,
            kH, kW, sH, sW, padT, padL,
            outputData, coreIdx_, coreNum_,
            magicC, shiftC,
            magicH, shiftH,
            magicW, shiftW);
    }
}

} // namespace MaxPoolV3

#endif // CANN_MAX_POOL_V3_SIMT_H