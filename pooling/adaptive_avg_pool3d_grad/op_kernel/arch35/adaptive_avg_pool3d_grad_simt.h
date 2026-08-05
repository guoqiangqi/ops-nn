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
#include "simt_api/asc_simt.h"
#include "../inc/load_store_utils.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "adaptive_avg_pool3d_grad_struct.h"

using namespace AscendC;

namespace AdaptiveAvgPool3dGradOp {
constexpr static uint32_t THREAD_DIM = 1024;
constexpr static uint32_t SIMT_PARAMS_NUM = 16;
constexpr static uint32_t MAGIC_C_IDX = 0;
constexpr static uint32_t MAGIC_IN_D_IDX = 2;
constexpr static uint32_t MAGIC_IN_H_IDX = 4;
constexpr static uint32_t MAGIC_IN_W_IDX = 6;
constexpr static uint32_t MAGIC_OSIZE_D_IDX = 8;
constexpr static uint32_t MAGIC_OSIZE_H_IDX = 10;
constexpr static uint32_t MAGIC_OSIZE_W_IDX = 12;

template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST>
class AdaptiveAvgPool3dGradSimt {
public:
    __aicore__ inline AdaptiveAvgPool3dGradSimt(TPipe* pipe,
                                                const AdaptiveAvgPool3dGradTilingDataV35* __restrict__ tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR yGrad, GM_ADDR xGrad);
    __aicore__ inline void Process();

private:
    TPipe* pipe_;
    AscendC::GlobalTensor<VALUE_T> yGrad_;
    AscendC::GlobalTensor<VALUE_T> xGrad_;
    const AdaptiveAvgPool3dGradTilingDataV35* tilingData_;
    TBuf<TPosition::VECCALC> paramBuf_;
};

template <typename OFFSET_T>
using SimtDivT = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T FloorDivMul(DIV_T numerator, DIV_T mulFactor, DIV_T divisorMagic,
                                                           DIV_T divisorShift)
{
    DIV_T wideNumerator = numerator * mulFactor;
    DIV_T quotient = Simt::UintDiv<DIV_T>(wideNumerator, divisorMagic, divisorShift);
    return quotient;
}

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T CeilDivMul(DIV_T numerator, DIV_T mulFactor, DIV_T ceilAddend,
                                                          DIV_T divisorMagic, DIV_T divisorShift)
{
    DIV_T wideNumerator = numerator * mulFactor + ceilAddend;
    DIV_T quotient = Simt::UintDiv<DIV_T>(wideNumerator, divisorMagic, divisorShift);
    return quotient;
}

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T StartIndexIn2Out(DIV_T inIdx, DIV_T osize, DIV_T magicIsize,
                                                                DIV_T shiftIsize)
{
    return FloorDivMul<DIV_T>(inIdx, osize, magicIsize, shiftIsize);
}

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T EndIndexIn2Out(DIV_T inIdx, DIV_T isize, DIV_T osize, DIV_T magicIsize,
                                                              DIV_T shiftIsize)
{
    return CeilDivMul<DIV_T>(inIdx + 1, osize, isize - 1, magicIsize, shiftIsize);
}

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T StartIndexOut2In(DIV_T outIdx, DIV_T isize, DIV_T magicOsize,
                                                                DIV_T shiftOsize)
{
    return FloorDivMul<DIV_T>(outIdx, isize, magicOsize, shiftOsize);
}

template <typename DIV_T>
__simt_callee__ __aicore__ inline static DIV_T EndIndexOut2In(DIV_T outIdx, DIV_T osize, DIV_T isize, DIV_T magicOsize,
                                                              DIV_T shiftOsize)
{
    return CeilDivMul<DIV_T>(outIdx + 1, isize, osize - 1, magicOsize, shiftOsize);
}

template <typename VALUE_T, typename OFFSET_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void AdaptiveAvgPool3dGradNcdhw(
    __ubuf__ OFFSET_T* simtParams, const __gm__ VALUE_T* gradY, const SimtDivT<OFFSET_T> nDims,
    const SimtDivT<OFFSET_T> cDims, const SimtDivT<OFFSET_T> inD, const SimtDivT<OFFSET_T> inH,
    const SimtDivT<OFFSET_T> inW, const SimtDivT<OFFSET_T> outD, const SimtDivT<OFFSET_T> outH,
    const SimtDivT<OFFSET_T> outW, __gm__ VALUE_T* gradX)
{
    using DIV_T = SimtDivT<OFFSET_T>;
    using INDEX_T = uint64_t;

    DIV_T magicInD = static_cast<DIV_T>(simtParams[MAGIC_IN_D_IDX]);
    DIV_T shiftInD = static_cast<DIV_T>(simtParams[MAGIC_IN_D_IDX + 1]);
    DIV_T magicInH = static_cast<DIV_T>(simtParams[MAGIC_IN_H_IDX]);
    DIV_T shiftInH = static_cast<DIV_T>(simtParams[MAGIC_IN_H_IDX + 1]);
    DIV_T magicInW = static_cast<DIV_T>(simtParams[MAGIC_IN_W_IDX]);
    DIV_T shiftInW = static_cast<DIV_T>(simtParams[MAGIC_IN_W_IDX + 1]);

    DIV_T magicOsizeD = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_D_IDX]);
    DIV_T shiftOsizeD = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_D_IDX + 1]);
    DIV_T magicOsizeH = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_H_IDX]);
    DIV_T shiftOsizeH = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_H_IDX + 1]);
    DIV_T magicOsizeW = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_W_IDX]);
    DIV_T shiftOsizeW = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_W_IDX + 1]);

    const DIV_T count = static_cast<DIV_T>(nDims) * static_cast<DIV_T>(cDims) * static_cast<DIV_T>(inD) *
                        static_cast<DIV_T>(inH) * static_cast<DIV_T>(inW);
    const DIV_T outDHW = static_cast<DIV_T>(outD) * static_cast<DIV_T>(outH) * static_cast<DIV_T>(outW);
    const DIV_T outHW = static_cast<DIV_T>(outH) * static_cast<DIV_T>(outW);

    const DIV_T threadStart = static_cast<DIV_T>(blockIdx.x) * static_cast<DIV_T>(blockDim.x) +
                              static_cast<DIV_T>(threadIdx.x);
    const DIV_T threadStride = static_cast<DIV_T>(gridDim.x) * static_cast<DIV_T>(blockDim.x);

    for (DIV_T index = threadStart; index < count; index += threadStride) {
        const DIV_T t1 = Simt::UintDiv<DIV_T>(index, magicInW, shiftInW);
        const DIV_T w = index - t1 * static_cast<DIV_T>(inW);
        const DIV_T t2 = Simt::UintDiv<DIV_T>(t1, magicInH, shiftInH);
        const DIV_T h = t1 - t2 * static_cast<DIV_T>(inH);
        const DIV_T nc = Simt::UintDiv<DIV_T>(t2, magicInD, shiftInD);
        const DIV_T d = t2 - nc * static_cast<DIV_T>(inD);

        DIV_T odStarts = StartIndexIn2Out<DIV_T>(d, outD, magicInD, shiftInD);
        DIV_T odEnds = EndIndexIn2Out<DIV_T>(d, inD, outD, magicInD, shiftInD);
        DIV_T ohStarts = StartIndexIn2Out<DIV_T>(h, outH, magicInH, shiftInH);
        DIV_T ohEnds = EndIndexIn2Out<DIV_T>(h, inH, outH, magicInH, shiftInH);
        DIV_T owStarts = StartIndexIn2Out<DIV_T>(w, outW, magicInW, shiftInW);
        DIV_T owEnds = EndIndexIn2Out<DIV_T>(w, inW, outW, magicInW, shiftInW);

        float gradient = 0.0f;
        const INDEX_T ncBase = static_cast<INDEX_T>(nc) * static_cast<INDEX_T>(outDHW);
        for (DIV_T od = odStarts; od < odEnds; ++od) {
            DIV_T id0 = StartIndexOut2In<DIV_T>(od, inD, magicOsizeD, shiftOsizeD);
            DIV_T id1 = EndIndexOut2In<DIV_T>(od, outD, inD, magicOsizeD, shiftOsizeD);
            DIV_T kD = id1 - id0;
            for (DIV_T oh = ohStarts; oh < ohEnds; ++oh) {
                DIV_T ih0 = StartIndexOut2In<DIV_T>(oh, inH, magicOsizeH, shiftOsizeH);
                DIV_T ih1 = EndIndexOut2In<DIV_T>(oh, outH, inH, magicOsizeH, shiftOsizeH);
                DIV_T kH = ih1 - ih0;
                float invKDH = 1.0f / static_cast<float>(kD * kH);
                const INDEX_T ohBase = ncBase + static_cast<INDEX_T>(od) * static_cast<INDEX_T>(outHW) +
                                       static_cast<INDEX_T>(oh) * static_cast<INDEX_T>(outW);
                for (DIV_T ow = owStarts; ow < owEnds; ++ow) {
                    DIV_T iw0 = StartIndexOut2In<DIV_T>(ow, inW, magicOsizeW, shiftOsizeW);
                    DIV_T iw1 = EndIndexOut2In<DIV_T>(ow, outW, inW, magicOsizeW, shiftOsizeW);
                    DIV_T kW = iw1 - iw0;
                    gradient += static_cast<float>(gradY[ohBase + static_cast<INDEX_T>(ow)]) * invKDH /
                                static_cast<float>(kW);
                }
            }
        }
        gradX[index] = static_cast<VALUE_T>(gradient);
    }
}

template <typename VALUE_T, typename OFFSET_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void AdaptiveAvgPool3dGradNdhwc(
    __ubuf__ OFFSET_T* simtParams, const __gm__ VALUE_T* gradY, const SimtDivT<OFFSET_T> nDims,
    const SimtDivT<OFFSET_T> cDims, const SimtDivT<OFFSET_T> inD, const SimtDivT<OFFSET_T> inH,
    const SimtDivT<OFFSET_T> inW, const SimtDivT<OFFSET_T> outD, const SimtDivT<OFFSET_T> outH,
    const SimtDivT<OFFSET_T> outW, __gm__ VALUE_T* gradX)
{
    using DIV_T = SimtDivT<OFFSET_T>;
    using INDEX_T = uint64_t;

    DIV_T magicC = static_cast<DIV_T>(simtParams[MAGIC_C_IDX]);
    DIV_T shiftC = static_cast<DIV_T>(simtParams[MAGIC_C_IDX + 1]);
    DIV_T magicInD = static_cast<DIV_T>(simtParams[MAGIC_IN_D_IDX]);
    DIV_T shiftInD = static_cast<DIV_T>(simtParams[MAGIC_IN_D_IDX + 1]);
    DIV_T magicInH = static_cast<DIV_T>(simtParams[MAGIC_IN_H_IDX]);
    DIV_T shiftInH = static_cast<DIV_T>(simtParams[MAGIC_IN_H_IDX + 1]);
    DIV_T magicInW = static_cast<DIV_T>(simtParams[MAGIC_IN_W_IDX]);
    DIV_T shiftInW = static_cast<DIV_T>(simtParams[MAGIC_IN_W_IDX + 1]);

    DIV_T magicOsizeD = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_D_IDX]);
    DIV_T shiftOsizeD = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_D_IDX + 1]);
    DIV_T magicOsizeH = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_H_IDX]);
    DIV_T shiftOsizeH = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_H_IDX + 1]);
    DIV_T magicOsizeW = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_W_IDX]);
    DIV_T shiftOsizeW = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_W_IDX + 1]);

    const DIV_T count = static_cast<DIV_T>(nDims) * static_cast<DIV_T>(inD) * static_cast<DIV_T>(inH) *
                        static_cast<DIV_T>(inW) * static_cast<DIV_T>(cDims);
    const DIV_T outDHWc = static_cast<DIV_T>(outD) * static_cast<DIV_T>(outH) * static_cast<DIV_T>(outW) *
                          static_cast<DIV_T>(cDims);
    const DIV_T outHWc = static_cast<DIV_T>(outH) * static_cast<DIV_T>(outW) * static_cast<DIV_T>(cDims);
    const DIV_T outWc = static_cast<DIV_T>(outW) * static_cast<DIV_T>(cDims);

    const DIV_T threadStart = static_cast<DIV_T>(blockIdx.x) * static_cast<DIV_T>(blockDim.x) +
                              static_cast<DIV_T>(threadIdx.x);
    const DIV_T threadStride = static_cast<DIV_T>(gridDim.x) * static_cast<DIV_T>(blockDim.x);

    for (DIV_T index = threadStart; index < count; index += threadStride) {
        const DIV_T t1 = Simt::UintDiv<DIV_T>(index, magicC, shiftC);
        const DIV_T c = index - t1 * static_cast<DIV_T>(cDims);
        const DIV_T t2 = Simt::UintDiv<DIV_T>(t1, magicInW, shiftInW);
        const DIV_T w = t1 - t2 * static_cast<DIV_T>(inW);
        const DIV_T t3 = Simt::UintDiv<DIV_T>(t2, magicInH, shiftInH);
        const DIV_T h = t2 - t3 * static_cast<DIV_T>(inH);
        const DIV_T n = Simt::UintDiv<DIV_T>(t3, magicInD, shiftInD);
        const DIV_T d = t3 - n * static_cast<DIV_T>(inD);

        DIV_T odStarts = StartIndexIn2Out<DIV_T>(d, outD, magicInD, shiftInD);
        DIV_T odEnds = EndIndexIn2Out<DIV_T>(d, inD, outD, magicInD, shiftInD);
        DIV_T ohStarts = StartIndexIn2Out<DIV_T>(h, outH, magicInH, shiftInH);
        DIV_T ohEnds = EndIndexIn2Out<DIV_T>(h, inH, outH, magicInH, shiftInH);
        DIV_T owStarts = StartIndexIn2Out<DIV_T>(w, outW, magicInW, shiftInW);
        DIV_T owEnds = EndIndexIn2Out<DIV_T>(w, inW, outW, magicInW, shiftInW);

        float gradient = 0.0f;
        const INDEX_T nBase = static_cast<INDEX_T>(n) * static_cast<INDEX_T>(outDHWc) +
                              static_cast<INDEX_T>(c);
        for (DIV_T od = odStarts; od < odEnds; ++od) {
            DIV_T id0 = StartIndexOut2In<DIV_T>(od, inD, magicOsizeD, shiftOsizeD);
            DIV_T id1 = EndIndexOut2In<DIV_T>(od, outD, inD, magicOsizeD, shiftOsizeD);
            DIV_T kD = id1 - id0;
            for (DIV_T oh = ohStarts; oh < ohEnds; ++oh) {
                DIV_T ih0 = StartIndexOut2In<DIV_T>(oh, inH, magicOsizeH, shiftOsizeH);
                DIV_T ih1 = EndIndexOut2In<DIV_T>(oh, outH, inH, magicOsizeH, shiftOsizeH);
                DIV_T kH = ih1 - ih0;
                float invKDH = 1.0f / static_cast<float>(kD * kH);
                const INDEX_T ohBase = nBase + static_cast<INDEX_T>(od) * static_cast<INDEX_T>(outHWc) +
                                       static_cast<INDEX_T>(oh) * static_cast<INDEX_T>(outWc);
                for (DIV_T ow = owStarts; ow < owEnds; ++ow) {
                    DIV_T iw0 = StartIndexOut2In<DIV_T>(ow, inW, magicOsizeW, shiftOsizeW);
                    DIV_T iw1 = EndIndexOut2In<DIV_T>(ow, outW, inW, magicOsizeW, shiftOsizeW);
                    DIV_T kW = iw1 - iw0;
                    gradient += static_cast<float>(gradY[ohBase + static_cast<INDEX_T>(ow) * static_cast<INDEX_T>(cDims)]) *
                                invKDH / static_cast<float>(kW);
                }
            }
        }
        gradX[index] = static_cast<VALUE_T>(gradient);
    }
}

// Specialized kernels for the case where only one output dimension is > 1.
// AXIS: 0 = D varies (outH == 1 && outW == 1), 1 = H varies (outD == 1 && outW == 1),
//       2 = W varies (outD == 1 && outH == 1).
// The two degenerate axes have a single output point, so their receptive-field
// spans are computed once per thread instead of once per inner-loop iteration.
template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST, uint32_t AXIS>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void AdaptiveAvgPool3dGradSingleAxis(
    __ubuf__ OFFSET_T* simtParams, const __gm__ VALUE_T* gradY, const SimtDivT<OFFSET_T> nDims,
    const SimtDivT<OFFSET_T> cDims, const SimtDivT<OFFSET_T> inD, const SimtDivT<OFFSET_T> inH,
    const SimtDivT<OFFSET_T> inW, const SimtDivT<OFFSET_T> outD, const SimtDivT<OFFSET_T> outH,
    const SimtDivT<OFFSET_T> outW, __gm__ VALUE_T* gradX)
{
    using DIV_T = SimtDivT<OFFSET_T>;
    using INDEX_T = uint64_t;

    DIV_T magicC = static_cast<DIV_T>(simtParams[MAGIC_C_IDX]);
    DIV_T shiftC = static_cast<DIV_T>(simtParams[MAGIC_C_IDX + 1]);
    DIV_T magicInD = static_cast<DIV_T>(simtParams[MAGIC_IN_D_IDX]);
    DIV_T shiftInD = static_cast<DIV_T>(simtParams[MAGIC_IN_D_IDX + 1]);
    DIV_T magicInH = static_cast<DIV_T>(simtParams[MAGIC_IN_H_IDX]);
    DIV_T shiftInH = static_cast<DIV_T>(simtParams[MAGIC_IN_H_IDX + 1]);
    DIV_T magicInW = static_cast<DIV_T>(simtParams[MAGIC_IN_W_IDX]);
    DIV_T shiftInW = static_cast<DIV_T>(simtParams[MAGIC_IN_W_IDX + 1]);

    DIV_T magicOsize = 0;
    DIV_T shiftOsize = 0;
    if constexpr (AXIS == 0) {
        magicOsize = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_D_IDX]);
        shiftOsize = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_D_IDX + 1]);
    } else if constexpr (AXIS == 1) {
        magicOsize = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_H_IDX]);
        shiftOsize = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_H_IDX + 1]);
    } else {
        magicOsize = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_W_IDX]);
        shiftOsize = static_cast<DIV_T>(simtParams[MAGIC_OSIZE_W_IDX + 1]);
    }

    const DIV_T count = static_cast<DIV_T>(nDims) * static_cast<DIV_T>(cDims) * static_cast<DIV_T>(inD) *
                        static_cast<DIV_T>(inH) * static_cast<DIV_T>(inW);

    const DIV_T threadStart = static_cast<DIV_T>(blockIdx.x) * static_cast<DIV_T>(blockDim.x) +
                              static_cast<DIV_T>(threadIdx.x);
    const DIV_T threadStride = static_cast<DIV_T>(gridDim.x) * static_cast<DIV_T>(blockDim.x);

    // The two degenerate output axes (extent 1) each have a single output point
    // spanning the whole input axis, so their receptive-field counts are the full
    // input extents. Their product is loop-invariant across the whole kernel.
    float invConst = 1.0f;
    if constexpr (AXIS == 0) {
        invConst = 1.0f / static_cast<float>(static_cast<DIV_T>(inH) * static_cast<DIV_T>(inW));
    } else if constexpr (AXIS == 1) {
        invConst = 1.0f / static_cast<float>(static_cast<DIV_T>(inD) * static_cast<DIV_T>(inW));
    } else {
        invConst = 1.0f / static_cast<float>(static_cast<DIV_T>(inD) * static_cast<DIV_T>(inH));
    }

    // Only one output axis has extent > 1, so the stride between consecutive
    // output points on that axis is 1 (NCDHW) or cDims (NDHWC), regardless of AXIS.
    const DIV_T outAxis = (AXIS == 0) ? outD : ((AXIS == 1) ? outH : outW);
    const DIV_T outStride = (CHANNEL_LAST == 1) ? static_cast<DIV_T>(cDims) : static_cast<DIV_T>(1);
    const DIV_T outBatch = outAxis * outStride;

    for (DIV_T index = threadStart; index < count; index += threadStride) {
        DIV_T d = 0;
        DIV_T h = 0;
        DIV_T w = 0;
        INDEX_T base = 0;
        if constexpr (CHANNEL_LAST == 1) {
            const DIV_T t1 = Simt::UintDiv<DIV_T>(index, magicC, shiftC);
            const DIV_T c = index - t1 * static_cast<DIV_T>(cDims);
            const DIV_T t2 = Simt::UintDiv<DIV_T>(t1, magicInW, shiftInW);
            w = t1 - t2 * static_cast<DIV_T>(inW);
            const DIV_T t3 = Simt::UintDiv<DIV_T>(t2, magicInH, shiftInH);
            h = t2 - t3 * static_cast<DIV_T>(inH);
            const DIV_T n = Simt::UintDiv<DIV_T>(t3, magicInD, shiftInD);
            d = t3 - n * static_cast<DIV_T>(inD);
            base = static_cast<INDEX_T>(n) * static_cast<INDEX_T>(outBatch) + static_cast<INDEX_T>(c);
        } else {
            const DIV_T t1 = Simt::UintDiv<DIV_T>(index, magicInW, shiftInW);
            w = index - t1 * static_cast<DIV_T>(inW);
            const DIV_T t2 = Simt::UintDiv<DIV_T>(t1, magicInH, shiftInH);
            h = t1 - t2 * static_cast<DIV_T>(inH);
            const DIV_T nc = Simt::UintDiv<DIV_T>(t2, magicInD, shiftInD);
            d = t2 - nc * static_cast<DIV_T>(inD);
            base = static_cast<INDEX_T>(nc) * static_cast<INDEX_T>(outBatch);
        }

        DIV_T idx0 = 0;
        DIV_T idx1 = 0;
        DIV_T inAxis = 0;
        if constexpr (AXIS == 0) {
            idx0 = StartIndexIn2Out<DIV_T>(d, outD, magicInD, shiftInD);
            idx1 = EndIndexIn2Out<DIV_T>(d, inD, outD, magicInD, shiftInD);
            inAxis = inD;
        } else if constexpr (AXIS == 1) {
            idx0 = StartIndexIn2Out<DIV_T>(h, outH, magicInH, shiftInH);
            idx1 = EndIndexIn2Out<DIV_T>(h, inH, outH, magicInH, shiftInH);
            inAxis = inH;
        } else {
            idx0 = StartIndexIn2Out<DIV_T>(w, outW, magicInW, shiftInW);
            idx1 = EndIndexIn2Out<DIV_T>(w, inW, outW, magicInW, shiftInW);
            inAxis = inW;
        }

        float gradient = 0.0f;
        if (inAxis <= outAxis) {
            // Upsampling along the varying axis. The window bounds advance by a fixed
            // step, so track floor(oi*inAxis/outAxis) as a quotient/remainder pair and
            // carry it forward: r gains inAxis each step and borrows at most once,
            // because inAxis <= outAxis. That replaces the two magic divisions per
            // iteration with an add and a compare, which is what these shapes spend
            // their time on -- their inner trip counts run into the hundreds.
            DIV_T prod = idx0 * inAxis;
            DIV_T q = Simt::UintDiv<DIV_T>(prod, magicOsize, shiftOsize);
            DIV_T r = prod - q * outAxis;
            for (DIV_T oi = idx0; oi < idx1; ++oi) {
                const DIV_T i0 = q;
                r += inAxis;
                if (r >= outAxis) {
                    ++q;
                    r -= outAxis;
                }
                const DIV_T i1 = q + (r != 0 ? 1 : 0);
                const INDEX_T outIdx = base + static_cast<INDEX_T>(oi) * static_cast<INDEX_T>(outStride);
                gradient += static_cast<float>(gradY[outIdx]) * invConst / static_cast<float>(i1 - i0);
            }
        } else {
            // Downsampling: the remainder would borrow an unbounded number of times, so
            // the magic divisions stay.
            for (DIV_T oi = idx0; oi < idx1; ++oi) {
                const DIV_T i0 = StartIndexOut2In<DIV_T>(oi, inAxis, magicOsize, shiftOsize);
                const DIV_T i1 = EndIndexOut2In<DIV_T>(oi, outAxis, inAxis, magicOsize, shiftOsize);
                const INDEX_T outIdx = base + static_cast<INDEX_T>(oi) * static_cast<INDEX_T>(outStride);
                gradient += static_cast<float>(gradY[outIdx]) * invConst / static_cast<float>(i1 - i0);
            }
        }
        gradX[index] = static_cast<VALUE_T>(gradient);
    }
}

template <int64_t CHANNEL_LAST, typename VALUE_T, typename OFFSET_T>
__aicore__ inline void LaunchAdaptiveAvgPool3dGradSimtKernel(__ubuf__ OFFSET_T* simtParams, const __gm__ VALUE_T* gradY,
                                                             SimtDivT<OFFSET_T> nDims, SimtDivT<OFFSET_T> cDims,
                                                             SimtDivT<OFFSET_T> inD, SimtDivT<OFFSET_T> inH,
                                                             SimtDivT<OFFSET_T> inW, SimtDivT<OFFSET_T> outD,
                                                             SimtDivT<OFFSET_T> outH, SimtDivT<OFFSET_T> outW,
                                                             __gm__ VALUE_T* gradX)
{
    if (outH == 1 && outW == 1) {
        asc_vf_call<AdaptiveAvgPool3dGradSingleAxis<VALUE_T, OFFSET_T, CHANNEL_LAST, 0>>(
            dim3(THREAD_DIM), simtParams, gradY, nDims, cDims, inD, inH, inW, outD, outH, outW, gradX);
    } else if (outD == 1 && outW == 1) {
        asc_vf_call<AdaptiveAvgPool3dGradSingleAxis<VALUE_T, OFFSET_T, CHANNEL_LAST, 1>>(
            dim3(THREAD_DIM), simtParams, gradY, nDims, cDims, inD, inH, inW, outD, outH, outW, gradX);
    } else if (outD == 1 && outH == 1) {
        asc_vf_call<AdaptiveAvgPool3dGradSingleAxis<VALUE_T, OFFSET_T, CHANNEL_LAST, 2>>(
            dim3(THREAD_DIM), simtParams, gradY, nDims, cDims, inD, inH, inW, outD, outH, outW, gradX);
    } else if constexpr (CHANNEL_LAST == 1) {
        asc_vf_call<AdaptiveAvgPool3dGradNdhwc<VALUE_T, OFFSET_T>>(dim3(THREAD_DIM), simtParams, gradY, nDims, cDims,
                                                                   inD, inH, inW, outD, outH, outW, gradX);
    } else {
        asc_vf_call<AdaptiveAvgPool3dGradNcdhw<VALUE_T, OFFSET_T>>(dim3(THREAD_DIM), simtParams, gradY, nDims, cDims,
                                                                   inD, inH, inW, outD, outH, outW, gradX);
    }
}

template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradSimt<VALUE_T, OFFSET_T, CHANNEL_LAST>::Init(GM_ADDR yGrad, GM_ADDR xGrad)
{
    yGrad_.SetGlobalBuffer((__gm__ VALUE_T*)(yGrad));
    xGrad_.SetGlobalBuffer((__gm__ VALUE_T*)(xGrad));
    pipe_->InitBuffer(paramBuf_, SIMT_PARAMS_NUM * sizeof(OFFSET_T));
}

template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradSimt<VALUE_T, OFFSET_T, CHANNEL_LAST>::Process()
{
    using DIV_T = SimtDivT<OFFSET_T>;

    LocalTensor<OFFSET_T> simtParam = paramBuf_.Get<OFFSET_T>();
    const int64_t* tilingPtr = reinterpret_cast<const int64_t*>(tilingData_);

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

    auto gradData = (__gm__ VALUE_T*)yGrad_.GetPhyAddr();
    auto outputData = (__gm__ VALUE_T*)xGrad_.GetPhyAddr();

    LaunchAdaptiveAvgPool3dGradSimtKernel<CHANNEL_LAST, VALUE_T, OFFSET_T>((__ubuf__ OFFSET_T*)simtParam.GetPhyAddr(),
                                                                           gradData, nDims, cDims, inD, inH, inW, outD,
                                                                           outH, outW, outputData);
}

} // namespace AdaptiveAvgPool3dGradOp

#endif // ADAPTIVE_AVG_POOL3D_GRAD_SIMT_H
