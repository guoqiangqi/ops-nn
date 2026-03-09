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
 * \file adaptive_avg_pool3d_grad_simt.h
 * \brief adaptive_avg_pool3d_grad implied by simt
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_SIMT_H
#define ADAPTIVE_AVG_POOL3D_GRAD_SIMT_H

#include "kernel_operator.h"
#include "../inc/load_store_utils.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "adaptive_avg_pool3d_grad_struct.h"

using namespace AscendC;

namespace AdaptiveAvgPool3dGradOp {
constexpr static uint32_t THREAD_DIM = 512;
constexpr static uint32_t SIMT_PARAMS_NUM = 32;
constexpr static uint32_t MAGIC_C_IDX = 0;
constexpr static uint32_t MAGIC_IN_D_IDX = 2;
constexpr static uint32_t MAGIC_IN_H_IDX = 4;
constexpr static uint32_t MAGIC_IN_W_IDX = 6;
constexpr static uint32_t MAGIC_ISIZE_D_IDX = 8;
constexpr static uint32_t MAGIC_ISIZE_H_IDX = 10;
constexpr static uint32_t MAGIC_ISIZE_W_IDX = 12;
constexpr static uint32_t MAGIC_OSIZE_D_IDX = 14;
constexpr static uint32_t MAGIC_OSIZE_H_IDX = 16;
constexpr static uint32_t MAGIC_OSIZE_W_IDX = 18;

template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST>
class AdaptiveAvgPool3dGradSimt {
public:
    __aicore__ inline AdaptiveAvgPool3dGradSimt(
        TPipe *pipe, const AdaptiveAvgPool3dGradTilingDataV35 *__restrict__ tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {
    }

    __aicore__ inline void Init(GM_ADDR yGrad, GM_ADDR x, GM_ADDR xGrad);
    __aicore__ inline void Process();

private:
    TPipe *pipe_;
    AscendC::GlobalTensor<VALUE_T> yGrad_;
    AscendC::GlobalTensor<VALUE_T> xGrad_;
    const AdaptiveAvgPool3dGradTilingDataV35 *tilingData_;
    TBuf<TPosition::VECCALC> paramBuf_;
};

template <typename OFFSET_T>
__aicore__ inline static OFFSET_T FloorDivMul(
    OFFSET_T numerator, OFFSET_T mulFactor, OFFSET_T divisorMagic, OFFSET_T divisorShift)
{
    using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
    DIV_T wideNumerator = static_cast<DIV_T>(numerator) * static_cast<DIV_T>(mulFactor);
    DIV_T quotient =
        Simt::UintDiv<DIV_T>(wideNumerator, static_cast<DIV_T>(divisorMagic), static_cast<DIV_T>(divisorShift));
    return static_cast<OFFSET_T>(quotient);
}

template <typename OFFSET_T>
__aicore__ inline static OFFSET_T CeilDivMul(
    OFFSET_T numerator, OFFSET_T mulFactor, OFFSET_T ceilAddend, OFFSET_T divisorMagic, OFFSET_T divisorShift)
{
    using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
    DIV_T wideNumerator =
        static_cast<DIV_T>(numerator) * static_cast<DIV_T>(mulFactor) + static_cast<DIV_T>(ceilAddend);
    DIV_T quotient =
        Simt::UintDiv<DIV_T>(wideNumerator, static_cast<DIV_T>(divisorMagic), static_cast<DIV_T>(divisorShift));
    return static_cast<OFFSET_T>(quotient);
}

template <typename OFFSET_T>
__aicore__ inline static OFFSET_T StartIndexIn2Out(
    OFFSET_T inIdx, OFFSET_T osize, OFFSET_T magicIsize, OFFSET_T shiftIsize)
{
    return FloorDivMul<OFFSET_T>(inIdx, osize, magicIsize, shiftIsize);
}

template <typename OFFSET_T>
__aicore__ inline static OFFSET_T EndIndexIn2Out(
    OFFSET_T inIdx, OFFSET_T isize, OFFSET_T osize, OFFSET_T magicIsize, OFFSET_T shiftIsize)
{
    return CeilDivMul<OFFSET_T>(inIdx + 1, osize, isize - 1, magicIsize, shiftIsize);
}

template <typename OFFSET_T>
__aicore__ inline static OFFSET_T StartIndexOut2In(
    OFFSET_T outIdx, OFFSET_T isize, OFFSET_T magicOsize, OFFSET_T shiftOsize)
{
    return FloorDivMul<OFFSET_T>(outIdx, isize, magicOsize, shiftOsize);
}

template <typename OFFSET_T>
__aicore__ inline static OFFSET_T EndIndexOut2In(
    OFFSET_T outIdx, OFFSET_T osize, OFFSET_T isize, OFFSET_T magicOsize, OFFSET_T shiftOsize)
{
    return CeilDivMul<OFFSET_T>(outIdx + 1, isize, osize - 1, magicOsize, shiftOsize);
}

template <typename VALUE_T, typename OFFSET_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void AdaptiveAvgPool3dGradNcdhw(
    __ubuf__ OFFSET_T* simtParams,
    const __gm__ VALUE_T* gradY,
    const OFFSET_T nDims,
    const OFFSET_T cDims,
    const OFFSET_T inD,
    const OFFSET_T inH,
    const OFFSET_T inW,
    const OFFSET_T outD,
    const OFFSET_T outH,
    const OFFSET_T outW,
    __gm__ VALUE_T* gradX)
{
    OFFSET_T magicC = simtParams[MAGIC_C_IDX];
    OFFSET_T shiftC = simtParams[MAGIC_C_IDX + 1];
    OFFSET_T magicInD = simtParams[MAGIC_IN_D_IDX];
    OFFSET_T shiftInD = simtParams[MAGIC_IN_D_IDX + 1];
    OFFSET_T magicInH = simtParams[MAGIC_IN_H_IDX];
    OFFSET_T shiftInH = simtParams[MAGIC_IN_H_IDX + 1];
    OFFSET_T magicInW = simtParams[MAGIC_IN_W_IDX];
    OFFSET_T shiftInW = simtParams[MAGIC_IN_W_IDX + 1];

    OFFSET_T magicIsizeD = simtParams[MAGIC_ISIZE_D_IDX];
    OFFSET_T shiftIsizeD = simtParams[MAGIC_ISIZE_D_IDX + 1];
    OFFSET_T magicIsizeH = simtParams[MAGIC_ISIZE_H_IDX];
    OFFSET_T shiftIsizeH = simtParams[MAGIC_ISIZE_H_IDX + 1];
    OFFSET_T magicIsizeW = simtParams[MAGIC_ISIZE_W_IDX];
    OFFSET_T shiftIsizeW = simtParams[MAGIC_ISIZE_W_IDX + 1];

    OFFSET_T magicOsizeD = simtParams[MAGIC_OSIZE_D_IDX];
    OFFSET_T shiftOsizeD = simtParams[MAGIC_OSIZE_D_IDX + 1];
    OFFSET_T magicOsizeH = simtParams[MAGIC_OSIZE_H_IDX];
    OFFSET_T shiftOsizeH = simtParams[MAGIC_OSIZE_H_IDX + 1];
    OFFSET_T magicOsizeW = simtParams[MAGIC_OSIZE_W_IDX];
    OFFSET_T shiftOsizeW = simtParams[MAGIC_OSIZE_W_IDX + 1];

    using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;

    DIV_T count = nDims * cDims * inD * inH * inW;
    for (DIV_T index = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx(); index < count;
         index += Simt::GetBlockNum() * Simt::GetThreadNum()) {
        DIV_T temp1 = Simt::UintDiv(index, static_cast<DIV_T>(magicInW), static_cast<DIV_T>(shiftInW));
        DIV_T w = index - temp1 * static_cast<DIV_T>(inW);
        DIV_T temp2 = Simt::UintDiv(temp1, static_cast<DIV_T>(magicInH), static_cast<DIV_T>(shiftInH));
        DIV_T h = temp1 - temp2 * static_cast<DIV_T>(inH);
        DIV_T temp3 = Simt::UintDiv(temp2, static_cast<DIV_T>(magicInD), static_cast<DIV_T>(shiftInD));
        DIV_T d = temp2 - temp3 * static_cast<DIV_T>(inD);
        DIV_T n = Simt::UintDiv(temp3, static_cast<DIV_T>(magicC), static_cast<DIV_T>(shiftC));
        DIV_T c = temp3 - n * static_cast<DIV_T>(cDims);

        OFFSET_T odStarts = StartIndexIn2Out<OFFSET_T>(d, outD, magicIsizeD, shiftIsizeD);
        OFFSET_T odEnds = EndIndexIn2Out<OFFSET_T>(d, inD, outD, magicIsizeD, shiftIsizeD);
        OFFSET_T ohStarts = StartIndexIn2Out<OFFSET_T>(h, outH, magicIsizeH, shiftIsizeH);
        OFFSET_T ohEnds = EndIndexIn2Out<OFFSET_T>(h, inH, outH, magicIsizeH, shiftIsizeH);
        OFFSET_T owStarts = StartIndexIn2Out<OFFSET_T>(w, outW, magicIsizeW, shiftIsizeW);
        OFFSET_T owEnds = EndIndexIn2Out<OFFSET_T>(w, inW, outW, magicIsizeW, shiftIsizeW);

        float gradient = 0.0f;
        for (OFFSET_T od = odStarts; od < odEnds; ++od) {
            OFFSET_T id0 = StartIndexOut2In<OFFSET_T>(od, inD, magicOsizeD, shiftOsizeD);
            OFFSET_T id1 = EndIndexOut2In<OFFSET_T>(od, outD, inD, magicOsizeD, shiftOsizeD);
            OFFSET_T kD = id1 - id0;
            for (OFFSET_T oh = ohStarts; oh < ohEnds; ++oh) {
                OFFSET_T ih0 = StartIndexOut2In<OFFSET_T>(oh, inH, magicOsizeH, shiftOsizeH);
                OFFSET_T ih1 = EndIndexOut2In<OFFSET_T>(oh, outH, inH, magicOsizeH, shiftOsizeH);
                OFFSET_T kH = ih1 - ih0;
                for (OFFSET_T ow = owStarts; ow < owEnds; ++ow) {
                    OFFSET_T iw0 = StartIndexOut2In<OFFSET_T>(ow, inW, magicOsizeW, shiftOsizeW);
                    OFFSET_T iw1 = EndIndexOut2In<OFFSET_T>(ow, outW, inW, magicOsizeW, shiftOsizeW);
                    OFFSET_T kW = iw1 - iw0;
                    OFFSET_T div = kD * kH * kW;

                    DIV_T outputIdx = n * cDims * outD * outH * outW + c * outD * outH * outW +
                                      od * outH * outW + oh * outW + ow;

                    gradient += static_cast<float>(gradY[outputIdx]) / static_cast<float>(div);
                }
            }
        }
        gradX[index] = static_cast<VALUE_T>(gradient);
    }
}

template <typename VALUE_T, typename OFFSET_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void AdaptiveAvgPool3dGradNdhwc(
    __ubuf__ OFFSET_T* simtParams,
    const __gm__ VALUE_T* gradY,
    const OFFSET_T nDims,
    const OFFSET_T cDims,
    const OFFSET_T inD,
    const OFFSET_T inH,
    const OFFSET_T inW,
    const OFFSET_T outD,
    const OFFSET_T outH,
    const OFFSET_T outW,
    __gm__ VALUE_T* gradX)
{
    OFFSET_T magicC = simtParams[MAGIC_C_IDX];
    OFFSET_T shiftC = simtParams[MAGIC_C_IDX + 1];
    OFFSET_T magicInD = simtParams[MAGIC_IN_D_IDX];
    OFFSET_T shiftInD = simtParams[MAGIC_IN_D_IDX + 1];
    OFFSET_T magicInH = simtParams[MAGIC_IN_H_IDX];
    OFFSET_T shiftInH = simtParams[MAGIC_IN_H_IDX + 1];
    OFFSET_T magicInW = simtParams[MAGIC_IN_W_IDX];
    OFFSET_T shiftInW = simtParams[MAGIC_IN_W_IDX + 1];

    OFFSET_T magicIsizeD = simtParams[MAGIC_ISIZE_D_IDX];
    OFFSET_T shiftIsizeD = simtParams[MAGIC_ISIZE_D_IDX + 1];
    OFFSET_T magicIsizeH = simtParams[MAGIC_ISIZE_H_IDX];
    OFFSET_T shiftIsizeH = simtParams[MAGIC_ISIZE_H_IDX + 1];
    OFFSET_T magicIsizeW = simtParams[MAGIC_ISIZE_W_IDX];
    OFFSET_T shiftIsizeW = simtParams[MAGIC_ISIZE_W_IDX + 1];

    OFFSET_T magicOsizeD = simtParams[MAGIC_OSIZE_D_IDX];
    OFFSET_T shiftOsizeD = simtParams[MAGIC_OSIZE_D_IDX + 1];
    OFFSET_T magicOsizeH = simtParams[MAGIC_OSIZE_H_IDX];
    OFFSET_T shiftOsizeH = simtParams[MAGIC_OSIZE_H_IDX + 1];
    OFFSET_T magicOsizeW = simtParams[MAGIC_OSIZE_W_IDX];
    OFFSET_T shiftOsizeW = simtParams[MAGIC_OSIZE_W_IDX + 1];

    using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
    DIV_T count = nDims * inD * inH * inW * cDims;

    for (DIV_T index = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx(); index < count;
         index += Simt::GetBlockNum() * Simt::GetThreadNum()) {
        DIV_T temp1 = Simt::UintDiv(index, static_cast<DIV_T>(magicC), static_cast<DIV_T>(shiftC));
        DIV_T c = index - temp1 * static_cast<DIV_T>(cDims);
        DIV_T temp2 = Simt::UintDiv(temp1, static_cast<DIV_T>(magicInW), static_cast<DIV_T>(shiftInW));
        DIV_T w = temp1 - temp2 * static_cast<DIV_T>(inW);
        DIV_T temp3 = Simt::UintDiv(temp2, static_cast<DIV_T>(magicInH), static_cast<DIV_T>(shiftInH));
        DIV_T h = temp2 - temp3 * static_cast<DIV_T>(inH);
        DIV_T n = Simt::UintDiv(temp3, static_cast<DIV_T>(magicInD), static_cast<DIV_T>(shiftInD));
        DIV_T d = temp3 - n * static_cast<DIV_T>(inD);

        OFFSET_T odStarts = StartIndexIn2Out<OFFSET_T>(d, outD, magicIsizeD, shiftIsizeD);
        OFFSET_T odEnds = EndIndexIn2Out<OFFSET_T>(d, inD, outD, magicIsizeD, shiftIsizeD);
        OFFSET_T ohStarts = StartIndexIn2Out<OFFSET_T>(h, outH, magicIsizeH, shiftIsizeH);
        OFFSET_T ohEnds = EndIndexIn2Out<OFFSET_T>(h, inH, outH, magicIsizeH, shiftIsizeH);
        OFFSET_T owStarts = StartIndexIn2Out<OFFSET_T>(w, outW, magicIsizeW, shiftIsizeW);
        OFFSET_T owEnds = EndIndexIn2Out<OFFSET_T>(w, inW, outW, magicIsizeW, shiftIsizeW);

        float gradient = 0.0f;
        for (OFFSET_T od = odStarts; od < odEnds; ++od) {
            OFFSET_T id0 = StartIndexOut2In<OFFSET_T>(od, inD, magicOsizeD, shiftOsizeD);
            OFFSET_T id1 = EndIndexOut2In<OFFSET_T>(od, outD, inD, magicOsizeD, shiftOsizeD);
            OFFSET_T kD = id1 - id0;
            for (OFFSET_T oh = ohStarts; oh < ohEnds; ++oh) {
                OFFSET_T ih0 = StartIndexOut2In<OFFSET_T>(oh, inH, magicOsizeH, shiftOsizeH);
                OFFSET_T ih1 = EndIndexOut2In<OFFSET_T>(oh, outH, inH, magicOsizeH, shiftOsizeH);
                OFFSET_T kH = ih1 - ih0;
                for (OFFSET_T ow = owStarts; ow < owEnds; ++ow) {
                    OFFSET_T iw0 = StartIndexOut2In<OFFSET_T>(ow, inW, magicOsizeW, shiftOsizeW);
                    OFFSET_T iw1 = EndIndexOut2In<OFFSET_T>(ow, outW, inW, magicOsizeW, shiftOsizeW);
                    OFFSET_T kW = iw1 - iw0;
                    OFFSET_T div = kD * kH * kW;

                    DIV_T outputIdx = n * outD * outH * outW * cDims + od * outH * outW * cDims +
                                      oh * outW * cDims + ow * cDims + c;
                    gradient += static_cast<float>(gradY[outputIdx]) / static_cast<float>(div);
                }
            }
        }
        gradX[index] = static_cast<VALUE_T>(gradient);
    }
}

template <int64_t CHANNEL_LAST, typename VALUE_T, typename OFFSET_T>
__aicore__ inline void LaunchAdaptiveAvgPool3dGradSimtKernel(
    __ubuf__ OFFSET_T* simtParams,
    const __gm__ VALUE_T* gradY,
    OFFSET_T nDims,
    OFFSET_T cDims,
    OFFSET_T inD,
    OFFSET_T inH,
    OFFSET_T inW,
    OFFSET_T outD,
    OFFSET_T outH,
    OFFSET_T outW,
    __gm__ VALUE_T* gradX)
{
    if constexpr (CHANNEL_LAST == 1) {
        Simt::VF_CALL<AdaptiveAvgPool3dGradNdhwc<VALUE_T, OFFSET_T>>(
            Simt::Dim3(THREAD_DIM), simtParams, gradY, nDims, cDims, inD, inH, inW, outD, outH, outW, gradX);
    } else {
        Simt::VF_CALL<AdaptiveAvgPool3dGradNcdhw<VALUE_T, OFFSET_T>>(
            Simt::Dim3(THREAD_DIM), simtParams, gradY, nDims, cDims, inD, inH, inW, outD, outH, outW, gradX);
    }
}

template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradSimt<VALUE_T, OFFSET_T, CHANNEL_LAST>::Init(
    GM_ADDR yGrad, GM_ADDR x, GM_ADDR xGrad)
{
    (void)x;
    yGrad_.SetGlobalBuffer((__gm__ VALUE_T *)(yGrad));
    xGrad_.SetGlobalBuffer((__gm__ VALUE_T *)(xGrad));
    pipe_->InitBuffer(paramBuf_, SIMT_PARAMS_NUM * sizeof(OFFSET_T));
}

template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradSimt<VALUE_T, OFFSET_T, CHANNEL_LAST>::Process()
{
    LocalTensor<OFFSET_T> simtParam = paramBuf_.Get<OFFSET_T>();
    const int64_t *tilingPtr = reinterpret_cast<const int64_t *>(tilingData_);

    using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;

    const DIV_T nDims = static_cast<DIV_T>(tilingPtr[0]);
    const DIV_T cDims = static_cast<DIV_T>(tilingPtr[1]);
    const DIV_T inD = static_cast<DIV_T>(tilingPtr[2]);
    const DIV_T inH = static_cast<DIV_T>(tilingPtr[3]);
    const DIV_T inW = static_cast<DIV_T>(tilingPtr[4]);
    const DIV_T outD = static_cast<DIV_T>(tilingPtr[5]);
    const DIV_T outH = static_cast<DIV_T>(tilingPtr[6]);
    const DIV_T outW = static_cast<DIV_T>(tilingPtr[7]);

    DIV_T magicC = 0;
    DIV_T shiftC = 0;

    DIV_T magicInD = 0;
    DIV_T shiftInD = 0;
    DIV_T magicInH = 0;
    DIV_T shiftInH = 0;
    DIV_T magicInW = 0;
    DIV_T shiftInW = 0;

    DIV_T magicOsizeD = 0;
    DIV_T shiftOsizeD = 0;
    DIV_T magicOsizeH = 0;
    DIV_T shiftOsizeH = 0;
    DIV_T magicOsizeW = 0;
    DIV_T shiftOsizeW = 0;

    GetUintDivMagicAndShift<DIV_T>(magicC, shiftC, cDims);
    GetUintDivMagicAndShift<DIV_T>(magicInD, shiftInD, inD);
    GetUintDivMagicAndShift<DIV_T>(magicInH, shiftInH, inH);
    GetUintDivMagicAndShift<DIV_T>(magicInW, shiftInW, inW);
    GetUintDivMagicAndShift<DIV_T>(magicOsizeD, shiftOsizeD, outD);
    GetUintDivMagicAndShift<DIV_T>(magicOsizeH, shiftOsizeH, outH);
    GetUintDivMagicAndShift<DIV_T>(magicOsizeW, shiftOsizeW, outW);

    simtParam.SetValue(MAGIC_C_IDX, static_cast<OFFSET_T>(magicC));
    simtParam.SetValue(MAGIC_C_IDX + 1, static_cast<OFFSET_T>(shiftC));

    simtParam.SetValue(MAGIC_IN_D_IDX, static_cast<OFFSET_T>(magicInD));
    simtParam.SetValue(MAGIC_IN_D_IDX + 1, static_cast<OFFSET_T>(shiftInD));
    simtParam.SetValue(MAGIC_IN_H_IDX, static_cast<OFFSET_T>(magicInH));
    simtParam.SetValue(MAGIC_IN_H_IDX + 1, static_cast<OFFSET_T>(shiftInH));
    simtParam.SetValue(MAGIC_IN_W_IDX, static_cast<OFFSET_T>(magicInW));
    simtParam.SetValue(MAGIC_IN_W_IDX + 1, static_cast<OFFSET_T>(shiftInW));

    simtParam.SetValue(MAGIC_ISIZE_D_IDX, static_cast<OFFSET_T>(magicInD));
    simtParam.SetValue(MAGIC_ISIZE_D_IDX + 1, static_cast<OFFSET_T>(shiftInD));
    simtParam.SetValue(MAGIC_ISIZE_H_IDX, static_cast<OFFSET_T>(magicInH));
    simtParam.SetValue(MAGIC_ISIZE_H_IDX + 1, static_cast<OFFSET_T>(shiftInH));
    simtParam.SetValue(MAGIC_ISIZE_W_IDX, static_cast<OFFSET_T>(magicInW));
    simtParam.SetValue(MAGIC_ISIZE_W_IDX + 1, static_cast<OFFSET_T>(shiftInW));

    simtParam.SetValue(MAGIC_OSIZE_D_IDX, static_cast<OFFSET_T>(magicOsizeD));
    simtParam.SetValue(MAGIC_OSIZE_D_IDX + 1, static_cast<OFFSET_T>(shiftOsizeD));
    simtParam.SetValue(MAGIC_OSIZE_H_IDX, static_cast<OFFSET_T>(magicOsizeH));
    simtParam.SetValue(MAGIC_OSIZE_H_IDX + 1, static_cast<OFFSET_T>(shiftOsizeH));
    simtParam.SetValue(MAGIC_OSIZE_W_IDX, static_cast<OFFSET_T>(magicOsizeW));
    simtParam.SetValue(MAGIC_OSIZE_W_IDX + 1, static_cast<OFFSET_T>(shiftOsizeW));

    DataSyncBarrier<MemDsbT::UB>();

    auto gradData = (__gm__ VALUE_T *)yGrad_.GetPhyAddr();
    auto outputData = (__gm__ VALUE_T *)xGrad_.GetPhyAddr();

    LaunchAdaptiveAvgPool3dGradSimtKernel<CHANNEL_LAST, VALUE_T, OFFSET_T>(
        (__ubuf__ OFFSET_T *)simtParam.GetPhyAddr(),
        gradData,
        static_cast<OFFSET_T>(nDims),
        static_cast<OFFSET_T>(cDims),
        static_cast<OFFSET_T>(inD),
        static_cast<OFFSET_T>(inH),
        static_cast<OFFSET_T>(inW),
        static_cast<OFFSET_T>(outD),
        static_cast<OFFSET_T>(outH),
        static_cast<OFFSET_T>(outW),
        outputData);
}

} // namespace AdaptiveAvgPool3dGradOp

#endif  // ADAPTIVE_AVG_POOL3D_GRAD_SIMT_H