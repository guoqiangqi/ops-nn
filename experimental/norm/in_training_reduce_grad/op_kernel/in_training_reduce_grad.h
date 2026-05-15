/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file in_training_reduce_grad.h
 * \brief InTrainingReduceGrad InstanceNorm 反向 Stage 2 Kernel 类
 *
 * 算法（per dynamic TBE，EPSLON = 1e-6）：
 *   data_sqrt   = sqrt(variance + 1e-6)                  // per (n,c)
 *   multiplier  = (-res_gamma / HW) / data_sqrt
 *   addend      = (mean / data_sqrt) * (res_gamma / HW)
 *                 + (-res_beta / HW)
 *   mul_scale   = gamma / data_sqrt
 *   pd_x[n,c,h,w] = (dy[n,c,h,w] + multiplier*x[n,c,h,w] + addend) * mul_scale
 *
 * 数值策略：
 *   - fp32 路径走 factored 形式 pd_x = scaleDy*dy + coefX*(x - mean) + bias，
 *     避免 tight_var_fp32 处 coef × 1014 ULP 放大。
 *   - fp16 路径走 baseline TBE 形式（保留对齐 case 精度，规避 (x_fp16-mean_fp32)
 *     中间量在 fp16 输入上引入的量化噪声）。
 */

#ifndef IN_TRAINING_REDUCE_GRAD_H
#define IN_TRAINING_REDUCE_GRAD_H

#include <type_traits>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "in_training_reduce_grad_tiling_data.h"
#include "in_training_reduce_grad_tiling_key.h"

namespace NsInTrainingReduceGrad {

using AscendC::TPipe;
using AscendC::TQue;
using AscendC::TBuf;
using AscendC::QuePosition;
using AscendC::TPosition;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::DataCopy;
using AscendC::DataCopyPad;
using AscendC::DataCopyParams;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPadExtParams;
using AscendC::Cast;
using AscendC::Muls;
using AscendC::Adds;
using AscendC::Add;
using AscendC::RoundMode;

template <typename T>
class KernelInTrainingReduceGrad {
public:
    __aicore__ inline KernelInTrainingReduceGrad() {}

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR variance,
                                GM_ADDR mean, GM_ADDR res_gamma, GM_ADDR res_beta,
                                GM_ADDR gamma, GM_ADDR pd_x,
                                const InTrainingReduceGradTilingData* tilingData)
    {
        this->totalRows  = tilingData->totalRows;
        this->rowSize    = tilingData->rowSize;
        this->baseRows   = tilingData->baseRows;
        this->pivot      = tilingData->pivot;
        this->tileSize   = tilingData->tileSize;
        this->innerLoops = tilingData->innerLoops;
        this->nUsed      = tilingData->nUsed;
        this->invHW      = tilingData->invHW;
        this->blockId    = AscendC::GetBlockIdx();

        this->myRows = this->baseRows + (this->blockId < this->pivot ? 1U : 0U);
        this->myRowStart = this->blockId * this->baseRows +
                           (this->blockId < this->pivot ? this->blockId : this->pivot);

        const uint64_t totalElems = static_cast<uint64_t>(this->totalRows) *
                                    static_cast<uint64_t>(this->rowSize);
        dyGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dy),    totalElems);
        xGm.SetGlobalBuffer (reinterpret_cast<__gm__ T*>(x),     totalElems);
        pdxGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pd_x), totalElems);

        varianceGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(variance), this->totalRows);
        meanGm.SetGlobalBuffer    (reinterpret_cast<__gm__ float*>(mean),     this->totalRows);
        resGammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(res_gamma),this->totalRows);
        resBetaGm.SetGlobalBuffer (reinterpret_cast<__gm__ float*>(res_beta), this->totalRows);
        gammaGm.SetGlobalBuffer   (reinterpret_cast<__gm__ float*>(gamma),    this->totalRows);

        const uint32_t qInBytes = this->tileSize * sizeof(T);
        const uint32_t fBytes   = this->tileSize * sizeof(float);

        pipe.InitBuffer(dyQueue,     1, qInBytes);
        pipe.InitBuffer(xQueue,      1, qInBytes);
        pipe.InitBuffer(pdxOutQueue, 1, qInBytes);

        pipe.InitBuffer(dyFloatBuf,  fBytes);
        pipe.InitBuffer(xFloatBuf,   fBytes);
        pipe.InitBuffer(coefBuf,     fBytes);
        pipe.InitBuffer(coefMulBuf,  fBytes);
        pipe.InitBuffer(auxScalarBuf, 32U);
    }

    __aicore__ inline void Process()
    {
        if (this->myRows == 0U) {
            return;
        }
        const float invHWLocal = this->invHW;

        for (uint32_t r = 0; r < this->myRows; ++r) {
            const uint32_t rowIdx = this->myRowStart + r;

            const float varVal  = LoadAuxScalar(varianceGm, rowIdx);
            const float meanVal = LoadAuxScalar(meanGm, rowIdx);
            const float rgVal   = LoadAuxScalar(resGammaGm, rowIdx);
            const float rbVal   = LoadAuxScalar(resBetaGm, rowIdx);
            const float gVal    = LoadAuxScalar(gammaGm, rowIdx);

            const float varEps   = varVal + 1e-6f;
            const float dataSqrt = sqrt(varEps);
            const float invStd   = 1.0f / dataSqrt;

            float scaleDy = 0.0f, coefX = 0.0f, bias = 0.0f, negMean = 0.0f;
            float multiplier = 0.0f, addend = 0.0f, mulScale = 0.0f;
            if constexpr (std::is_same<T, float>::value) {
                scaleDy = gVal * invStd;
                coefX   = -invStd * scaleDy * rgVal * invHWLocal;
                bias    = -scaleDy * rbVal * invHWLocal;
                negMean = -meanVal;
            } else {
                const float scaleInv    = rgVal * invHWLocal;
                const float scaleInvNeg = -scaleInv;
                const float offsetNeg   = -(rbVal * invHWLocal);
                multiplier = scaleInvNeg / dataSqrt;
                const float addendDiv = meanVal / dataSqrt;
                addend     = addendDiv * scaleInv + offsetNeg;
                mulScale   = gVal / dataSqrt;
            }

            for (uint32_t i = 0; i < this->innerLoops; ++i) {
                const uint32_t colStart = i * this->tileSize;
                if (colStart >= this->rowSize) {
                    break;
                }
                const uint32_t cnt = (colStart + this->tileSize <= this->rowSize)
                                       ? this->tileSize
                                       : (this->rowSize - colStart);
                CopyInTile(rowIdx, colStart, cnt);
                if constexpr (std::is_same<T, float>::value) {
                    ComputeTileFactored(cnt, scaleDy, coefX, bias, negMean);
                } else {
                    ComputeTileBaseline(cnt, multiplier, addend, mulScale);
                }
                CopyOutTile(rowIdx, colStart, cnt);
            }
        }
    }

private:
    __aicore__ inline float LoadAuxScalar(GlobalTensor<float>& gm, uint32_t index)
    {
        LocalTensor<float> auxLocal = auxScalarBuf.Get<float>();

        DataCopyExtParams copyParams{1U, sizeof(float), 0U, 0U, 0U};
        DataCopyPadExtParams<float> padParams{true, static_cast<uint8_t>(0U),
                                              static_cast<uint8_t>(7U), 0.0f};
        DataCopyPad(auxLocal, gm[index], copyParams, padParams);
        AscendC::PipeBarrier<PIPE_ALL>();
        return auxLocal.GetValue(0);
    }

    __aicore__ inline void CopyInTile(uint32_t rowIdx, uint32_t colStart, uint32_t cnt)
    {
        LocalTensor<T> dyLocal = dyQueue.template AllocTensor<T>();
        LocalTensor<T> xLocal  = xQueue.template AllocTensor<T>();

        const uint32_t blockLen  = cnt * sizeof(T);
        const uint32_t paddedLen = ((blockLen + 31U) / 32U) * 32U;
        const uint8_t  rightPad  = static_cast<uint8_t>((paddedLen - blockLen) / sizeof(T));
        const uint64_t gmOffset  = static_cast<uint64_t>(rowIdx) * this->rowSize + colStart;

        DataCopyExtParams copyParams{1U, blockLen, 0U, 0U, 0U};
        DataCopyPadExtParams<T> padParams{true, static_cast<uint8_t>(0U), rightPad,
                                          static_cast<T>(0)};

        DataCopyPad(dyLocal, dyGm[gmOffset], copyParams, padParams);
        DataCopyPad(xLocal,  xGm[gmOffset],  copyParams, padParams);

        dyQueue.EnQue(dyLocal);
        xQueue.EnQue(xLocal);
    }

    __aicore__ inline void ComputeTileFactored(uint32_t cnt,
                                                float scaleDy, float coefX,
                                                float bias, float negMean)
    {
        LocalTensor<T> dyLocal  = dyQueue.template DeQue<T>();
        LocalTensor<T> xLocal   = xQueue.template DeQue<T>();
        LocalTensor<T> outLocal = pdxOutQueue.template AllocTensor<T>();

        constexpr uint32_t kBlockElemsT   = 32U / sizeof(T);
        constexpr uint32_t kBlockElemsF32 = 32U / sizeof(float);
        constexpr uint32_t kBlockElems    = (kBlockElemsT > kBlockElemsF32)
                                              ? kBlockElemsT : kBlockElemsF32;
        const uint32_t padCnt = ((cnt + kBlockElems - 1U) / kBlockElems) * kBlockElems;

        LocalTensor<float> dyFloat = ToFloatView(dyLocal, dyFloatBuf, padCnt);
        LocalTensor<float> xFloat  = ToFloatView(xLocal,  xFloatBuf,  padCnt);

        LocalTensor<float> coef       = coefBuf.Get<float>();
        LocalTensor<float> xMinusMean = coefMulBuf.Get<float>();

        Adds(xMinusMean, xFloat, negMean, padCnt);
        Muls(xMinusMean, xMinusMean, coefX, padCnt);
        Muls(coef, dyFloat, scaleDy, padCnt);
        Add(coef, coef, xMinusMean, padCnt);
        Adds(coef, coef, bias, padCnt);

        FromFloatView(outLocal, coef, padCnt);

        dyQueue.FreeTensor(dyLocal);
        xQueue.FreeTensor(xLocal);
        pdxOutQueue.EnQue(outLocal);
    }

    __aicore__ inline void ComputeTileBaseline(uint32_t cnt,
                                                float multiplier, float addend,
                                                float mulScale)
    {
        LocalTensor<T> dyLocal  = dyQueue.template DeQue<T>();
        LocalTensor<T> xLocal   = xQueue.template DeQue<T>();
        LocalTensor<T> outLocal = pdxOutQueue.template AllocTensor<T>();

        constexpr uint32_t kBlockElemsT   = 32U / sizeof(T);
        constexpr uint32_t kBlockElemsF32 = 32U / sizeof(float);
        constexpr uint32_t kBlockElems    = (kBlockElemsT > kBlockElemsF32)
                                              ? kBlockElemsT : kBlockElemsF32;
        const uint32_t padCnt = ((cnt + kBlockElems - 1U) / kBlockElems) * kBlockElems;

        LocalTensor<float> dyFloat = ToFloatView(dyLocal, dyFloatBuf, padCnt);
        LocalTensor<float> xFloat  = ToFloatView(xLocal,  xFloatBuf,  padCnt);

        LocalTensor<float> coef    = coefBuf.Get<float>();
        LocalTensor<float> coefMul = coefMulBuf.Get<float>();

        Muls(coefMul, xFloat, multiplier, padCnt);
        Add(coef, dyFloat, coefMul, padCnt);
        Adds(coef, coef, addend, padCnt);
        Muls(coef, coef, mulScale, padCnt);

        FromFloatView(outLocal, coef, padCnt);

        dyQueue.FreeTensor(dyLocal);
        xQueue.FreeTensor(xLocal);
        pdxOutQueue.EnQue(outLocal);
    }

    __aicore__ inline void CopyOutTile(uint32_t rowIdx, uint32_t colStart, uint32_t cnt)
    {
        LocalTensor<T> outLocal = pdxOutQueue.template DeQue<T>();

        const uint32_t blockLen = cnt * sizeof(T);
        const uint64_t gmOffset = static_cast<uint64_t>(rowIdx) * this->rowSize + colStart;

        DataCopyExtParams copyParams{1U, blockLen, 0U, 0U, 0U};
        DataCopyPad(pdxGm[gmOffset], outLocal, copyParams);

        pdxOutQueue.FreeTensor(outLocal);
    }

    __aicore__ inline LocalTensor<float> ToFloatView(LocalTensor<T>& srcLocal,
                                                      TBuf<TPosition::VECCALC>& scratchBuf,
                                                      uint32_t cnt)
    {
        if constexpr (std::is_same<T, float>::value) {
            (void)scratchBuf; (void)cnt;
            return srcLocal;
        } else {
            LocalTensor<float> dst = scratchBuf.Get<float>();
            Cast(dst, srcLocal, RoundMode::CAST_NONE, cnt);
            return dst;
        }
    }

    __aicore__ inline void FromFloatView(LocalTensor<T>& dst,
                                          LocalTensor<float>& src,
                                          uint32_t cnt)
    {
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(dst, src, cnt);
        } else {
            Cast(dst, src, RoundMode::CAST_NONE, cnt);
        }
    }

private:
    TPipe pipe;

    TQue<QuePosition::VECIN,  1> dyQueue;
    TQue<QuePosition::VECIN,  1> xQueue;
    TQue<QuePosition::VECOUT, 1> pdxOutQueue;

    TBuf<TPosition::VECCALC> dyFloatBuf;
    TBuf<TPosition::VECCALC> xFloatBuf;
    TBuf<TPosition::VECCALC> coefBuf;
    TBuf<TPosition::VECCALC> coefMulBuf;
    TBuf<TPosition::VECCALC> auxScalarBuf;

    GlobalTensor<T>     dyGm;
    GlobalTensor<T>     xGm;
    GlobalTensor<float> varianceGm;
    GlobalTensor<float> meanGm;
    GlobalTensor<float> resGammaGm;
    GlobalTensor<float> resBetaGm;
    GlobalTensor<float> gammaGm;
    GlobalTensor<T>     pdxGm;

    uint32_t totalRows  = 0U;
    uint32_t rowSize    = 0U;
    uint32_t baseRows   = 0U;
    uint32_t pivot      = 0U;
    uint32_t tileSize   = 0U;
    uint32_t innerLoops = 0U;
    uint32_t nUsed      = 0U;
    float    invHW      = 0.0f;

    uint32_t blockId    = 0U;
    uint32_t myRows     = 0U;
    uint32_t myRowStart = 0U;
};

}  // namespace NsInTrainingReduceGrad

#endif  // IN_TRAINING_REDUCE_GRAD_H
