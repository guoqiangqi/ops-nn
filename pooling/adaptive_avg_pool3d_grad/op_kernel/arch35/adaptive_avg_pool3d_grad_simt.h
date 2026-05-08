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
constexpr static uint32_t SIMT_PARAMS_NUM = 20;
constexpr static uint32_t MAGIC_C_IDX = 0;
constexpr static uint32_t MAGIC_IN_D_IDX = 2;
constexpr static uint32_t MAGIC_IN_H_IDX = 4;
constexpr static uint32_t MAGIC_IN_W_IDX = 6;
constexpr static uint32_t MAGIC_OSIZE_D_IDX = 8;
constexpr static uint32_t MAGIC_OSIZE_H_IDX = 10;
constexpr static uint32_t MAGIC_OSIZE_W_IDX = 12;

constexpr static uint32_t AXIS_D = 0;
constexpr static uint32_t AXIS_H = 1;
constexpr static uint32_t AXIS_W = 2;

template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST>
class AdaptiveAvgPool3dGradSimt {
public:
    __aicore__ inline AdaptiveAvgPool3dGradSimt(
        TPipe *pipe, const AdaptiveAvgPool3dGradTilingDataV35 *__restrict__ tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {
    }

    __aicore__ inline void Init(GM_ADDR yGrad, GM_ADDR xGrad);
    __aicore__ inline void Process();

private:
    TPipe *pipe_;
    AscendC::GlobalTensor<VALUE_T> yGrad_;
    AscendC::GlobalTensor<VALUE_T> xGrad_;
    const AdaptiveAvgPool3dGradTilingDataV35 *tilingData_;
    TBuf<TPosition::VECCALC> paramBuf_;
};

template <typename OFFSET_T>
using SimtDivT = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T FloorDivMul(
    DIV_T numerator, DIV_T mulFactor, DIV_T divisorMagic, DIV_T divisorShift)
{
    DIV_T wideNumerator = numerator * mulFactor;
    DIV_T quotient = Simt::UintDiv<DIV_T>(wideNumerator, divisorMagic, divisorShift);
    return quotient;
}

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T CeilDivMul(
    DIV_T numerator, DIV_T mulFactor, DIV_T ceilAddend, DIV_T divisorMagic, DIV_T divisorShift)
{
    DIV_T wideNumerator = numerator * mulFactor + ceilAddend;
    DIV_T quotient = Simt::UintDiv<DIV_T>(wideNumerator, divisorMagic, divisorShift);
    return quotient;
}

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T FastDiv(DIV_T numerator, DIV_T divisorMagic, DIV_T divisorShift)
{
    return Simt::UintDiv<DIV_T>(numerator, divisorMagic, divisorShift);
}

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T FastDivRem(
    DIV_T numerator, DIV_T divisor, DIV_T divisorMagic, DIV_T divisorShift, DIV_T &remainder)
{
    DIV_T quotient = FastDiv<DIV_T>(numerator, divisorMagic, divisorShift);
    remainder = numerator - quotient * divisor;
    return quotient;
}

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T StartIndexIn2Out(
    DIV_T inIdx, DIV_T osize, DIV_T magicIsize, DIV_T shiftIsize)
{
    return FloorDivMul<DIV_T>(inIdx, osize, magicIsize, shiftIsize);
}

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T EndIndexIn2Out(
    DIV_T inIdx, DIV_T isize, DIV_T osize, DIV_T magicIsize, DIV_T shiftIsize)
{
    return CeilDivMul<DIV_T>(inIdx + 1, osize, isize - 1, magicIsize, shiftIsize);
}

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T StartIndexOut2In(
    DIV_T outIdx, DIV_T isize, DIV_T magicOsize, DIV_T shiftOsize)
{
    return FloorDivMul<DIV_T>(outIdx, isize, magicOsize, shiftOsize);
}

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T EndIndexOut2In(
    DIV_T outIdx, DIV_T osize, DIV_T isize, DIV_T magicOsize, DIV_T shiftOsize)
{
    return CeilDivMul<DIV_T>(outIdx + 1, isize, osize - 1, magicOsize, shiftOsize);
}

template <typename VALUE_T, typename OFFSET_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void AdaptiveAvgPool3dGradNcdhw(
    __ubuf__ OFFSET_T* simtParams,
    const __gm__ VALUE_T* gradY,
    const SimtDivT<OFFSET_T> nDims,
    const SimtDivT<OFFSET_T> cDims,
    const SimtDivT<OFFSET_T> inD,
    const SimtDivT<OFFSET_T> inH,
    const SimtDivT<OFFSET_T> inW,
    const SimtDivT<OFFSET_T> outD,
    const SimtDivT<OFFSET_T> outH,
    const SimtDivT<OFFSET_T> outW,
    __gm__ VALUE_T* gradX)
{
    using DIV_T = SimtDivT<OFFSET_T>;
    using INDEX_T = uint64_t;

    const DIV_T magicC = static_cast<DIV_T>(simtParams[MAGIC_C_IDX]);
    const DIV_T shiftC = static_cast<DIV_T>(simtParams[MAGIC_C_IDX + 1]);
    const DIV_T magicInD = static_cast<DIV_T>(simtParams[MAGIC_IN_D_IDX]);
    const DIV_T shiftInD = static_cast<DIV_T>(simtParams[MAGIC_IN_D_IDX + 1]);
    const DIV_T magicInH = static_cast<DIV_T>(simtParams[MAGIC_IN_H_IDX]);
    const DIV_T shiftInH = static_cast<DIV_T>(simtParams[MAGIC_IN_H_IDX + 1]);
    const DIV_T magicInW = static_cast<DIV_T>(simtParams[MAGIC_IN_W_IDX]);
    const DIV_T shiftInW = static_cast<DIV_T>(simtParams[MAGIC_IN_W_IDX + 1]);

    const DIV_T magicOsizeD = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_D_IDX]);
    const DIV_T shiftOsizeD = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_D_IDX + 1]);
    const DIV_T magicOsizeH = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_H_IDX]);
    const DIV_T shiftOsizeH = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_H_IDX + 1]);
    const DIV_T magicOsizeW = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_W_IDX]);
    const DIV_T shiftOsizeW = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_W_IDX + 1]);

    const INDEX_T inW64 = static_cast<INDEX_T>(inW);
    const INDEX_T inH64 = static_cast<INDEX_T>(inH);
    const INDEX_T inD64 = static_cast<INDEX_T>(inD);
    const INDEX_T cDims64 = static_cast<INDEX_T>(cDims);
    const INDEX_T outW64 = static_cast<INDEX_T>(outW);
    const INDEX_T outH64 = static_cast<INDEX_T>(outH);
    const INDEX_T outD64 = static_cast<INDEX_T>(outD);

    const INDEX_T outHW = outH64 * outW64;
    const INDEX_T outDHW = outD64 * outHW;

    const INDEX_T count =
        static_cast<INDEX_T>(nDims) *
        cDims64 *
        inD64 *
        inH64 *
        inW64;

    const INDEX_T threadStart =
        static_cast<INDEX_T>(Simt::GetBlockIdx()) * static_cast<INDEX_T>(Simt::GetThreadNum()) +
        static_cast<INDEX_T>(Simt::GetThreadIdx());
    const INDEX_T threadStride =
        static_cast<INDEX_T>(Simt::GetBlockNum()) * static_cast<INDEX_T>(Simt::GetThreadNum());

    for (INDEX_T index = threadStart; index < count; index += threadStride) {
        const DIV_T linearIdx = static_cast<DIV_T>(index);

        DIV_T w = 0;
        const DIV_T temp1 = FastDivRem<DIV_T>(linearIdx, inW, magicInW, shiftInW, w);

        DIV_T h = 0;
        const DIV_T temp2 = FastDivRem<DIV_T>(temp1, inH, magicInH, shiftInH, h);

        DIV_T d = 0;
        const DIV_T temp3 = FastDivRem<DIV_T>(temp2, inD, magicInD, shiftInD, d);

        DIV_T c = 0;
        const DIV_T n = FastDivRem<DIV_T>(temp3, cDims, magicC, shiftC, c);

        const DIV_T odStarts = StartIndexIn2Out<DIV_T>(d, outD, magicInD, shiftInD);
        const DIV_T odEnds = EndIndexIn2Out<DIV_T>(d, inD, outD, magicInD, shiftInD);
        const DIV_T ohStarts = StartIndexIn2Out<DIV_T>(h, outH, magicInH, shiftInH);
        const DIV_T ohEnds = EndIndexIn2Out<DIV_T>(h, inH, outH, magicInH, shiftInH);
        const DIV_T owStarts = StartIndexIn2Out<DIV_T>(w, outW, magicInW, shiftInW);
        const DIV_T owEnds = EndIndexIn2Out<DIV_T>(w, inW, outW, magicInW, shiftInW);

        const INDEX_T ncBase =
            static_cast<INDEX_T>(n) * cDims64 * outDHW +
            static_cast<INDEX_T>(c) * outDHW;

        float gradient = 0.0f;
        for (DIV_T od = odStarts; od < odEnds; ++od) {
            const DIV_T id0 = StartIndexOut2In<DIV_T>(od, inD, magicOsizeD, shiftOsizeD);
            const DIV_T id1 = EndIndexOut2In<DIV_T>(od, outD, inD, magicOsizeD, shiftOsizeD);
            const DIV_T kD = id1 - id0;
            const INDEX_T odBase = ncBase + static_cast<INDEX_T>(od) * outHW;

            for (DIV_T oh = ohStarts; oh < ohEnds; ++oh) {
                const DIV_T ih0 = StartIndexOut2In<DIV_T>(oh, inH, magicOsizeH, shiftOsizeH);
                const DIV_T ih1 = EndIndexOut2In<DIV_T>(oh, outH, inH, magicOsizeH, shiftOsizeH);
                const DIV_T kH = ih1 - ih0;
                const INDEX_T ohBase = odBase + static_cast<INDEX_T>(oh) * outW64;

                for (DIV_T ow = owStarts; ow < owEnds; ++ow) {
                    const DIV_T iw0 = StartIndexOut2In<DIV_T>(ow, inW, magicOsizeW, shiftOsizeW);
                    const DIV_T iw1 = EndIndexOut2In<DIV_T>(ow, outW, inW, magicOsizeW, shiftOsizeW);
                    const DIV_T kW = iw1 - iw0;
                    const DIV_T div = kD * kH * kW;
                    const float divFp = static_cast<float>(div);

                    const INDEX_T outputIdx = ohBase + static_cast<INDEX_T>(ow);
                    gradient += static_cast<float>(gradY[outputIdx]) / divFp;
                }
            }
        }
        gradX[index] = static_cast<VALUE_T>(gradient);
    }
}

template <typename VALUE_T, typename OFFSET_T, uint32_t ACTIVE_AXIS>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void AdaptiveAvgPool3dGradNcdhwTwoDimsOne(
    __ubuf__ OFFSET_T* simtParams,
    const __gm__ VALUE_T* gradY,
    const SimtDivT<OFFSET_T> nDims,
    const SimtDivT<OFFSET_T> cDims,
    const SimtDivT<OFFSET_T> inD,
    const SimtDivT<OFFSET_T> inH,
    const SimtDivT<OFFSET_T> inW,
    const SimtDivT<OFFSET_T> outD,
    const SimtDivT<OFFSET_T> outH,
    const SimtDivT<OFFSET_T> outW,
    __gm__ VALUE_T* gradX)
{
    using DIV_T = SimtDivT<OFFSET_T>;
    using INDEX_T = uint64_t;

    DIV_T activeIn = inW;
    DIV_T activeOut = outW;
    DIV_T magicInActive = static_cast<DIV_T>(simtParams[MAGIC_IN_W_IDX]);
    DIV_T shiftInActive = static_cast<DIV_T>(simtParams[MAGIC_IN_W_IDX + 1]);
    DIV_T magicOutActive = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_W_IDX]);
    DIV_T shiftOutActive = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_W_IDX + 1]);

    const INDEX_T outW64 = static_cast<INDEX_T>(outW);
    const INDEX_T outH64 = static_cast<INDEX_T>(outH);
    const INDEX_T outD64 = static_cast<INDEX_T>(outD);
    const INDEX_T outHW = outH64 * outW64;
    const INDEX_T outDHW = outD64 * outHW;

    INDEX_T outerNum = outD64 * outH64;
    INDEX_T innerNum = 1;
    INDEX_T outerStride = outW64;
    INDEX_T activeStride = 1;

    if constexpr (ACTIVE_AXIS == AXIS_D) {
        activeIn = inD;
        activeOut = outD;
        magicInActive = static_cast<DIV_T>(simtParams[MAGIC_IN_D_IDX]);
        shiftInActive = static_cast<DIV_T>(simtParams[MAGIC_IN_D_IDX + 1]);
        magicOutActive = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_D_IDX]);
        shiftOutActive = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_D_IDX + 1]);

        outerNum = 1;
        innerNum = outHW;
        outerStride = 0;
        activeStride = outHW;
    } else if constexpr (ACTIVE_AXIS == AXIS_H) {
        activeIn = inH;
        activeOut = outH;
        magicInActive = static_cast<DIV_T>(simtParams[MAGIC_IN_H_IDX]);
        shiftInActive = static_cast<DIV_T>(simtParams[MAGIC_IN_H_IDX + 1]);
        magicOutActive = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_H_IDX]);
        shiftOutActive = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_H_IDX + 1]);

        outerNum = outD64;
        innerNum = outW64;
        outerStride = outHW;
        activeStride = outW64;
    }

    const INDEX_T count =
        static_cast<INDEX_T>(nDims) *
        static_cast<INDEX_T>(cDims) *
        static_cast<INDEX_T>(inD) *
        static_cast<INDEX_T>(inH) *
        static_cast<INDEX_T>(inW);

    const bool activeInOne = (activeIn == static_cast<DIV_T>(1));
    const bool activeSame = (activeOut == activeIn);
    const bool activeDoublePlusOne = (activeOut == activeIn + activeIn + static_cast<DIV_T>(1));
    const bool activeDoubleMinusOne =
        (activeIn > static_cast<DIV_T>(1)) &&
        (activeOut == activeIn + activeIn - static_cast<DIV_T>(1));

    const INDEX_T threadStart =
        static_cast<INDEX_T>(Simt::GetBlockIdx()) * static_cast<INDEX_T>(Simt::GetThreadNum()) +
        static_cast<INDEX_T>(Simt::GetThreadIdx());
    const INDEX_T threadStride =
        static_cast<INDEX_T>(Simt::GetBlockNum()) * static_cast<INDEX_T>(Simt::GetThreadNum());

    for (INDEX_T index = threadStart; index < count; index += threadStride) {
        DIV_T activeIdx = 0;
        const DIV_T ncLinear = FastDivRem<DIV_T>(
            static_cast<DIV_T>(index), activeIn, magicInActive, shiftInActive, activeIdx);

        const INDEX_T ncBase = static_cast<INDEX_T>(ncLinear) * outDHW;
        float gradient = 0.0f;

        if (activeInOne) {
            for (INDEX_T i = 0; i < outDHW; ++i) {
                gradient += static_cast<float>(gradY[ncBase + i]);
            }
            gradX[index] = static_cast<VALUE_T>(gradient);
            continue;
        }

        if (activeSame) {
            const INDEX_T activeOffset = static_cast<INDEX_T>(activeIdx) * activeStride;
            for (INDEX_T outer = 0; outer < outerNum; ++outer) {
                const INDEX_T base = ncBase + outer * outerStride + activeOffset;
                for (INDEX_T inner = 0; inner < innerNum; ++inner) {
                    gradient += static_cast<float>(gradY[base + inner]);
                }
            }
            gradX[index] = static_cast<VALUE_T>(gradient);
            continue;
        }

        if (activeDoublePlusOne) {
            const INDEX_T firstOut = static_cast<INDEX_T>(activeIdx + activeIdx);
            const float leftWeight = (activeIdx == static_cast<DIV_T>(0)) ? 1.0f : 0.5f;
            const float rightWeight =
                (activeIdx + static_cast<DIV_T>(1) == activeIn) ? 1.0f : 0.5f;

            const INDEX_T offset0 = firstOut * activeStride;
            const INDEX_T offset1 = offset0 + activeStride;
            const INDEX_T offset2 = offset1 + activeStride;

            for (INDEX_T outer = 0; outer < outerNum; ++outer) {
                const INDEX_T base = ncBase + outer * outerStride;
                for (INDEX_T inner = 0; inner < innerNum; ++inner) {
                    gradient += static_cast<float>(gradY[base + offset0 + inner]) * leftWeight;
                    gradient += static_cast<float>(gradY[base + offset1 + inner]);
                    gradient += static_cast<float>(gradY[base + offset2 + inner]) * rightWeight;
                }
            }
            gradX[index] = static_cast<VALUE_T>(gradient);
            continue;
        }

        if (activeDoubleMinusOne) {
            const bool isFirst = (activeIdx == static_cast<DIV_T>(0));
            const bool isLast = (activeIdx + static_cast<DIV_T>(1) == activeIn);
            const INDEX_T firstOut =
                isFirst ? 0 : static_cast<INDEX_T>(activeIdx + activeIdx - static_cast<DIV_T>(1));

            const INDEX_T offset0 = firstOut * activeStride;
            const INDEX_T offset1 = offset0 + activeStride;
            const INDEX_T offset2 = offset1 + activeStride;

            for (INDEX_T outer = 0; outer < outerNum; ++outer) {
                const INDEX_T base = ncBase + outer * outerStride;
                for (INDEX_T inner = 0; inner < innerNum; ++inner) {
                    if (isFirst) {
                        gradient += static_cast<float>(gradY[base + offset0 + inner]);
                        gradient += static_cast<float>(gradY[base + offset1 + inner]) * 0.5f;
                    } else if (isLast) {
                        gradient += static_cast<float>(gradY[base + offset0 + inner]) * 0.5f;
                        gradient += static_cast<float>(gradY[base + offset1 + inner]);
                    } else {
                        gradient += static_cast<float>(gradY[base + offset0 + inner]) * 0.5f;
                        gradient += static_cast<float>(gradY[base + offset1 + inner]);
                        gradient += static_cast<float>(gradY[base + offset2 + inner]) * 0.5f;
                    }
                }
            }
            gradX[index] = static_cast<VALUE_T>(gradient);
            continue;
        }

        const DIV_T activeStart =
            StartIndexIn2Out<DIV_T>(activeIdx, activeOut, magicInActive, shiftInActive);
        const DIV_T activeEnd =
            EndIndexIn2Out<DIV_T>(activeIdx, activeIn, activeOut, magicInActive, shiftInActive);

        for (DIV_T activeOutIdx = activeStart; activeOutIdx < activeEnd; ++activeOutIdx) {
            const DIV_T inStart =
                StartIndexOut2In<DIV_T>(activeOutIdx, activeIn, magicOutActive, shiftOutActive);
            const DIV_T inEnd =
                EndIndexOut2In<DIV_T>(activeOutIdx, activeOut, activeIn, magicOutActive, shiftOutActive);
            const float invDiv = 1.0f / static_cast<float>(inEnd - inStart);
            const INDEX_T activeOffset = static_cast<INDEX_T>(activeOutIdx) * activeStride;

            for (INDEX_T outer = 0; outer < outerNum; ++outer) {
                const INDEX_T base = ncBase + outer * outerStride + activeOffset;
                for (INDEX_T inner = 0; inner < innerNum; ++inner) {
                    gradient += static_cast<float>(gradY[base + inner]) * invDiv;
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
    const SimtDivT<OFFSET_T> nDims,
    const SimtDivT<OFFSET_T> cDims,
    const SimtDivT<OFFSET_T> inD,
    const SimtDivT<OFFSET_T> inH,
    const SimtDivT<OFFSET_T> inW,
    const SimtDivT<OFFSET_T> outD,
    const SimtDivT<OFFSET_T> outH,
    const SimtDivT<OFFSET_T> outW,
    __gm__ VALUE_T* gradX)
{
    using DIV_T = SimtDivT<OFFSET_T>;
    using INDEX_T = uint64_t;

    const DIV_T magicC = static_cast<DIV_T>(simtParams[MAGIC_C_IDX]);
    const DIV_T shiftC = static_cast<DIV_T>(simtParams[MAGIC_C_IDX + 1]);
    const DIV_T magicInD = static_cast<DIV_T>(simtParams[MAGIC_IN_D_IDX]);
    const DIV_T shiftInD = static_cast<DIV_T>(simtParams[MAGIC_IN_D_IDX + 1]);
    const DIV_T magicInH = static_cast<DIV_T>(simtParams[MAGIC_IN_H_IDX]);
    const DIV_T shiftInH = static_cast<DIV_T>(simtParams[MAGIC_IN_H_IDX + 1]);
    const DIV_T magicInW = static_cast<DIV_T>(simtParams[MAGIC_IN_W_IDX]);
    const DIV_T shiftInW = static_cast<DIV_T>(simtParams[MAGIC_IN_W_IDX + 1]);

    const DIV_T magicOsizeD = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_D_IDX]);
    const DIV_T shiftOsizeD = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_D_IDX + 1]);
    const DIV_T magicOsizeH = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_H_IDX]);
    const DIV_T shiftOsizeH = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_H_IDX + 1]);
    const DIV_T magicOsizeW = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_W_IDX]);
    const DIV_T shiftOsizeW = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_W_IDX + 1]);

    const INDEX_T inW64 = static_cast<INDEX_T>(inW);
    const INDEX_T inH64 = static_cast<INDEX_T>(inH);
    const INDEX_T inD64 = static_cast<INDEX_T>(inD);
    const INDEX_T cDims64 = static_cast<INDEX_T>(cDims);
    const INDEX_T outW64 = static_cast<INDEX_T>(outW);
    const INDEX_T outH64 = static_cast<INDEX_T>(outH);
    const INDEX_T outD64 = static_cast<INDEX_T>(outD);

    const INDEX_T outWC = outW64 * cDims64;
    const INDEX_T outHWC = outH64 * outWC;
    const INDEX_T outDHWC = outD64 * outHWC;

    const INDEX_T count =
        static_cast<INDEX_T>(nDims) *
        inD64 *
        inH64 *
        inW64 *
        cDims64;

    const INDEX_T threadStart =
        static_cast<INDEX_T>(Simt::GetBlockIdx()) * static_cast<INDEX_T>(Simt::GetThreadNum()) +
        static_cast<INDEX_T>(Simt::GetThreadIdx());
    const INDEX_T threadStride =
        static_cast<INDEX_T>(Simt::GetBlockNum()) * static_cast<INDEX_T>(Simt::GetThreadNum());

    for (INDEX_T index = threadStart; index < count; index += threadStride) {
        const DIV_T linearIdx = static_cast<DIV_T>(index);

        DIV_T c = 0;
        const DIV_T temp1 = FastDivRem<DIV_T>(linearIdx, cDims, magicC, shiftC, c);

        DIV_T w = 0;
        const DIV_T temp2 = FastDivRem<DIV_T>(temp1, inW, magicInW, shiftInW, w);

        DIV_T h = 0;
        const DIV_T temp3 = FastDivRem<DIV_T>(temp2, inH, magicInH, shiftInH, h);

        DIV_T d = 0;
        const DIV_T n = FastDivRem<DIV_T>(temp3, inD, magicInD, shiftInD, d);

        const DIV_T odStarts = StartIndexIn2Out<DIV_T>(d, outD, magicInD, shiftInD);
        const DIV_T odEnds = EndIndexIn2Out<DIV_T>(d, inD, outD, magicInD, shiftInD);
        const DIV_T ohStarts = StartIndexIn2Out<DIV_T>(h, outH, magicInH, shiftInH);
        const DIV_T ohEnds = EndIndexIn2Out<DIV_T>(h, inH, outH, magicInH, shiftInH);
        const DIV_T owStarts = StartIndexIn2Out<DIV_T>(w, outW, magicInW, shiftInW);
        const DIV_T owEnds = EndIndexIn2Out<DIV_T>(w, inW, outW, magicInW, shiftInW);

        const INDEX_T nBase = static_cast<INDEX_T>(n) * outDHWC;
        const INDEX_T cBase = static_cast<INDEX_T>(c);

        float gradient = 0.0f;
        for (DIV_T od = odStarts; od < odEnds; ++od) {
            const DIV_T id0 = StartIndexOut2In<DIV_T>(od, inD, magicOsizeD, shiftOsizeD);
            const DIV_T id1 = EndIndexOut2In<DIV_T>(od, outD, inD, magicOsizeD, shiftOsizeD);
            const DIV_T kD = id1 - id0;
            const INDEX_T odBase = nBase + static_cast<INDEX_T>(od) * outHWC;

            for (DIV_T oh = ohStarts; oh < ohEnds; ++oh) {
                const DIV_T ih0 = StartIndexOut2In<DIV_T>(oh, inH, magicOsizeH, shiftOsizeH);
                const DIV_T ih1 = EndIndexOut2In<DIV_T>(oh, outH, inH, magicOsizeH, shiftOsizeH);
                const DIV_T kH = ih1 - ih0;
                const INDEX_T ohBase = odBase + static_cast<INDEX_T>(oh) * outWC;

                for (DIV_T ow = owStarts; ow < owEnds; ++ow) {
                    const DIV_T iw0 = StartIndexOut2In<DIV_T>(ow, inW, magicOsizeW, shiftOsizeW);
                    const DIV_T iw1 = EndIndexOut2In<DIV_T>(ow, outW, inW, magicOsizeW, shiftOsizeW);
                    const DIV_T kW = iw1 - iw0;
                    const DIV_T div = kD * kH * kW;
                    const float divFp = static_cast<float>(div);

                    const INDEX_T outputIdx =
                        ohBase + static_cast<INDEX_T>(ow) * cDims64 + cBase;
                    gradient += static_cast<float>(gradY[outputIdx]) / divFp;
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
    SimtDivT<OFFSET_T> nDims,
    SimtDivT<OFFSET_T> cDims,
    SimtDivT<OFFSET_T> inD,
    SimtDivT<OFFSET_T> inH,
    SimtDivT<OFFSET_T> inW,
    SimtDivT<OFFSET_T> outD,
    SimtDivT<OFFSET_T> outH,
    SimtDivT<OFFSET_T> outW,
    __gm__ VALUE_T* gradX)
{
    using DIV_T = SimtDivT<OFFSET_T>;

    if constexpr (CHANNEL_LAST == 1) {
        Simt::VF_CALL<AdaptiveAvgPool3dGradNdhwc<VALUE_T, OFFSET_T>>(
            Simt::Dim3(THREAD_DIM), simtParams, gradY, nDims, cDims, inD, inH, inW, outD, outH, outW, gradX);
    } else {
        const bool isD1 = (inD == static_cast<DIV_T>(1));
        const bool isH1 = (inH == static_cast<DIV_T>(1));
        const bool isW1 = (inW == static_cast<DIV_T>(1));
        const uint32_t oneDimCount =
            static_cast<uint32_t>(isD1) + static_cast<uint32_t>(isH1) + static_cast<uint32_t>(isW1);

        if (oneDimCount >= 2) {
            if (!isD1) {
                Simt::VF_CALL<AdaptiveAvgPool3dGradNcdhwTwoDimsOne<VALUE_T, OFFSET_T, AXIS_D>>(
                    Simt::Dim3(THREAD_DIM), simtParams, gradY,
                    nDims, cDims, inD, inH, inW, outD, outH, outW, gradX);
            } else if (!isH1) {
                Simt::VF_CALL<AdaptiveAvgPool3dGradNcdhwTwoDimsOne<VALUE_T, OFFSET_T, AXIS_H>>(
                    Simt::Dim3(THREAD_DIM), simtParams, gradY,
                    nDims, cDims, inD, inH, inW, outD, outH, outW, gradX);
            } else {
                Simt::VF_CALL<AdaptiveAvgPool3dGradNcdhwTwoDimsOne<VALUE_T, OFFSET_T, AXIS_W>>(
                    Simt::Dim3(THREAD_DIM), simtParams, gradY,
                    nDims, cDims, inD, inH, inW, outD, outH, outW, gradX);
            }
        } else {
            Simt::VF_CALL<AdaptiveAvgPool3dGradNcdhw<VALUE_T, OFFSET_T>>(
                Simt::Dim3(THREAD_DIM), simtParams, gradY,
                nDims, cDims, inD, inH, inW, outD, outH, outW, gradX);
        }
    }
}

template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradSimt<VALUE_T, OFFSET_T, CHANNEL_LAST>::Init(
    GM_ADDR yGrad, GM_ADDR xGrad)
{
    yGrad_.SetGlobalBuffer((__gm__ VALUE_T *)(yGrad));
    xGrad_.SetGlobalBuffer((__gm__ VALUE_T *)(xGrad));
    pipe_->InitBuffer(paramBuf_, SIMT_PARAMS_NUM * sizeof(OFFSET_T));
}

template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradSimt<VALUE_T, OFFSET_T, CHANNEL_LAST>::Process()
{
    using DIV_T = SimtDivT<OFFSET_T>;

    LocalTensor<OFFSET_T> simtParam = paramBuf_.Get<OFFSET_T>();
    const int64_t *tilingPtr = reinterpret_cast<const int64_t *>(tilingData_);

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
        nDims,
        cDims,
        inD,
        inH,
        inW,
        outD,
        outH,
        outW,
        outputData);
}

} // namespace AdaptiveAvgPool3dGradOp

#endif  // ADAPTIVE_AVG_POOL3D_GRAD_SIMT_H