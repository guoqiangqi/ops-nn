/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file layer_norm_v4_welford.h
 * \brief Welford algorithm implementation for LayerNormV4 on ascend910b (membase)
 *        Adapted from arch35 implementation with alignment-safe tensor access
 */

#ifndef LAYER_NORM_V4_WELFORD_H
#define LAYER_NORM_V4_WELFORD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace LayerNormV4 {
using namespace AscendC;

template <typename T>
__aicore__ inline void CopyIn(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, const int64_t rowSize)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(T);
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

template <typename T>
__aicore__ inline void CopyOut(const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, const int64_t rowSize)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(T);
    DataCopyPad(dstTensor, srcTensor, params);
}

template <typename T, typename U, typename M>
class LayerNormV4Welford {
public:
    __aicore__ inline LayerNormV4Welford(const LayerNormV4TilingDataWelford* tilingData, TPipe* pipeIn)
    {
        pipe_ = pipeIn;
        td_ = tilingData;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd)
    {
        if (GetBlockIdx() >= td_->numBlocks) {
            return;
        }

        currentBlockFactor = (GetBlockIdx() == td_->mainBlockCount) ? td_->tailBlockFactor : td_->mainBlockFactor;
        int64_t fmOffset = GetBlockIdx() * td_->mainBlockFactor * td_->N;
        int64_t paramOffset = GetBlockIdx() * td_->mainBlockFactor;
        int64_t fmSize = currentBlockFactor * td_->N;
        int64_t paramSize = currentBlockFactor;

        xGm.SetGlobalBuffer((__gm__ T*)x + fmOffset, fmSize);
        yGm.SetGlobalBuffer((__gm__ T*)y + fmOffset, fmSize);
        meanGm.SetGlobalBuffer((__gm__ M*)mean + paramOffset, paramSize);
        rstdGm.SetGlobalBuffer((__gm__ M*)rstd + paramOffset, paramSize);
        if (td_->nullptrGamma == 0) {
            gammaGm.SetGlobalBuffer((__gm__ U*)gamma, td_->N);
        }
        if (td_->nullptrBeta == 0) {
            betaGm.SetGlobalBuffer((__gm__ U*)beta, td_->N);
        }

        pipe_->InitBuffer(inQueueX, DOUBLE_BUFFER, td_->tileLength * sizeof(T));
        pipe_->InitBuffer(outQueueY, DOUBLE_BUFFER, td_->tileLength * sizeof(T));
        pipe_->InitBuffer(outQueueMean, DOUBLE_BUFFER, AGGREGATION_COUNT * sizeof(float));
        pipe_->InitBuffer(outQueueRstd, DOUBLE_BUFFER, AGGREGATION_COUNT * sizeof(float));
        // Welford中间结果buffer - 使用独立对齐buffer
        pipe_->InitBuffer(welfordMeanBuffer, DOUBLE_BUFFER * td_->tileLength * sizeof(float));
        pipe_->InitBuffer(welfordVarianceBuffer, td_->tileLength * sizeof(float));
        pipe_->InitBuffer(welfordVarianceTensorBuffer, AGGREGATION_COUNT * sizeof(float));
        // 用于WelfordFinalize输出的对齐buffer (shape [8]要求)
        pipe_->InitBuffer(welfordOutBuffer, 16 * sizeof(float));
        if (td_->nullptrGamma == 0) {
            pipe_->InitBuffer(inQueueGamma, DOUBLE_BUFFER, td_->tileLength * sizeof(U));
        }
        if (td_->nullptrBeta == 0) {
            pipe_->InitBuffer(inQueueBeta, DOUBLE_BUFFER, td_->tileLength * sizeof(U));
        }
        pipe_->InitBuffer(apiTempBuffer, td_->apiTempBufferSize);
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() >= td_->numBlocks) {
            return;
        }

        ResetCache();
        paramAddr = 0;
        mean_ = welfordMeanBuffer.Get<float>();
        variance_ = welfordVarianceBuffer.Get<float>();
        varianceTensor = welfordVarianceTensorBuffer.Get<float>();
        shared_ = apiTempBuffer.Get<uint8_t>();
        welfordOutMean = welfordOutBuffer.Get<float>();
        welfordOutRstd = welfordOutMean[8];

        for (int64_t i = 0; i < currentBlockFactor; ++i) {
            WelfordInitialize(mean_, variance_, td_->tileLength);
            for (int64_t welfordUpdateCount = 0; welfordUpdateCount < td_->welfordUpdateTimes; welfordUpdateCount++) {
                int64_t offset = i * td_->N + welfordUpdateCount * td_->tileLength;
                ProcessWelfordUpdate(offset, td_->tileLength);
            }
            if (td_->welfordUpdateTail > 0) {
                int64_t offset = i * td_->N + td_->welfordUpdateTimes * td_->tileLength;
                ProcessWelfordUpdate(offset, td_->welfordUpdateTail);
            }

            WelfordFinalizePara para;
            para.rnLength = welfordCount;
            para.abLength = td_->tileLength;
            para.headCount = welfordCount;
            para.headCountLength = td_->welfordUpdateTail;
            para.tailCount = welfordCount - (td_->welfordUpdateTail > 0);
            para.tailCountLength = td_->tileLength - td_->welfordUpdateTail;
            para.abRec = 1.0f / static_cast<float>(td_->tileLength);
            para.rRec = 1.0f / static_cast<float>(td_->N);
            
            // 使用对齐buffer接收WelfordFinalize输出
            WelfordFinalize<true>(welfordOutMean, welfordOutRstd, mean_, variance_, shared_, para);
            
            // 将结果逐个元素存储到meanTensor/varianceTensor (避免不对齐的slice访问)
            uint32_t resultIdx = static_cast<uint32_t>(paramAddr + cacheCount);
            meanTensor.SetValue(resultIdx, welfordOutMean.GetValue(0));
            varianceTensor.SetValue(resultIdx, welfordOutRstd.GetValue(0));

            for (int64_t welfordUpdateCount = 0; welfordUpdateCount < td_->welfordUpdateTimes; welfordUpdateCount++) {
                int64_t fmOffset = i * td_->N + welfordUpdateCount * td_->tileLength;
                int64_t paramOffset = welfordUpdateCount * td_->tileLength;
                ProcessNormalize(fmOffset, paramOffset, td_->tileLength);
            }
            if (td_->welfordUpdateTail > 0) {
                int64_t fmOffset = i * td_->N + td_->welfordUpdateTimes * td_->tileLength;
                int64_t paramOffset = td_->welfordUpdateTimes * td_->tileLength;
                ProcessNormalize(fmOffset, paramOffset, td_->welfordUpdateTail);
            }

            if (cacheCount >= AGGREGATION_COUNT) {
                RefreshCache();
                ResetCache();
            } else {
                cacheCount++;
            }
        }

        if (cacheCount > 0) {
            RefreshCache();
        }
    }

private:
    __aicore__ inline void ResetCache()
    {
        cacheCount = 0;
        meanTensor = outQueueMean.template AllocTensor<float>();
        rstdTensor = outQueueRstd.template AllocTensor<float>();
    }

    __aicore__ inline void CastBatchMeanRstd(uint64_t currentANum)
    {
        if constexpr (!IsSameType<M, float>::value) {
            LocalTensor<M> meanCast = meanTensor.ReinterpretCast<M>();
            LocalTensor<M> rstdCast = rstdTensor.ReinterpretCast<M>();
            Cast(meanCast, meanTensor, RoundMode::CAST_ROUND, currentANum);
            Cast(rstdCast, rstdTensor, RoundMode::CAST_ROUND, currentANum);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void RefreshCache()
    {
        if constexpr (!IsSameType<M, float>::value) {
            CastBatchMeanRstd(cacheCount);
            outQueueMean.EnQue(meanTensor);
            outQueueRstd.EnQue(rstdTensor);
            meanTensor = outQueueMean.template DeQue<float>();
            rstdTensor = outQueueRstd.template DeQue<float>();

            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = cacheCount * sizeof(M);
            LocalTensor<M> meanCast = meanTensor.ReinterpretCast<M>();
            LocalTensor<M> rstdCast = rstdTensor.ReinterpretCast<M>();
            DataCopyPad(meanGm[paramAddr], meanCast, copyParams);
            DataCopyPad(rstdGm[paramAddr], rstdCast, copyParams);

            outQueueMean.FreeTensor(meanTensor);
            outQueueRstd.FreeTensor(rstdTensor);
        } else {
            outQueueMean.EnQue(meanTensor);
            meanTensor = outQueueMean.template DeQue<float>();
            CopyOut(meanGm[paramAddr], meanTensor, cacheCount);
            outQueueMean.FreeTensor(meanTensor);

            outQueueRstd.EnQue(rstdTensor);
            rstdTensor = outQueueRstd.template DeQue<float>();
            CopyOut(rstdGm[paramAddr], rstdTensor, cacheCount);
            outQueueRstd.FreeTensor(rstdTensor);
        }
        paramAddr += cacheCount;
    }

    __aicore__ inline void WelfordInitialize(
        const LocalTensor<float>& mean, const LocalTensor<float>& variance, const int64_t elemCnt)
    {
        welfordCount = 0;
        Duplicate(mean, (float)0.0f, (uint32_t)elemCnt);
        Duplicate(variance, (float)0.0f, (uint32_t)elemCnt);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessWelfordUpdate(const int64_t offset, const int64_t elemCnt)
    {
        welfordCount++;
        xTensor = inQueueX.template AllocTensor<T>();
        CopyIn(xTensor, xGm[offset], elemCnt);
        inQueueX.EnQue(xTensor);
        xTensor = inQueueX.template DeQue<T>();

        WelfordUpdateParam para;
        para.rnLength = 1;
        para.abLength = td_->tileLength;
        para.abComputeLength = elemCnt;
        para.nRec = 1.0f / static_cast<float>(welfordCount);
        WelfordUpdate<T, float, false>(mean_, variance_, mean_, variance_, xTensor, shared_, para);

        inQueueX.FreeTensor(xTensor);
    }

    __aicore__ inline void ProcessNormalize(const int64_t fmOffset, const int64_t paramOffset, const int64_t elemCnt)
    {
        xTensor = inQueueX.template AllocTensor<T>();
        CopyIn(xTensor, xGm[fmOffset], elemCnt);
        inQueueX.EnQue(xTensor);
        xTensor = inQueueX.template DeQue<T>();

        if (td_->nullptrGamma == 0) {
            gammaTensor = inQueueGamma.template AllocTensor<U>();
            CopyIn(gammaTensor, gammaGm[paramOffset], elemCnt);
            inQueueGamma.EnQue(gammaTensor);
            gammaTensor = inQueueGamma.template DeQue<U>();
        }
        if (td_->nullptrBeta == 0) {
            betaTensor = inQueueBeta.template AllocTensor<U>();
            CopyIn(betaTensor, betaGm[paramOffset], elemCnt);
            inQueueBeta.EnQue(betaTensor);
            betaTensor = inQueueBeta.template DeQue<U>();
        }

        yTensor = outQueueY.template AllocTensor<T>();

        uint32_t resultIdx = static_cast<uint32_t>(paramAddr + cacheCount);
        
        // 获取当前row的mean和variance值
        float meanValue = meanTensor.GetValue(resultIdx);
        float varianceValue = varianceTensor.GetValue(resultIdx);
        
        // 计算rstd = 1 / sqrt(variance + epsilon)
        float rstdValue = 1.0f / sqrt(varianceValue + td_->epsilon);
        
        // 存储rstd结果
        rstdTensor.SetValue(resultIdx, rstdValue);
        
        // 手动实现normalization: y = (x - mean) * rstd * gamma + beta
        LocalTensor<float> xFloat = xTensor.template ReinterpretCast<float>();
        LocalTensor<float> yFloat = yTensor.template ReinterpretCast<float>();
        
        // Sub: (x - mean) - 使用Duplicate创建mean scalar tensor
        LocalTensor<float> meanTensorScalar = shared_.template ReinterpretCast<float>();
        Duplicate(meanTensorScalar, meanValue, (uint32_t)elemCnt);
        PipeBarrier<PIPE_V>();
        
        Sub(xFloat, xFloat, meanTensorScalar, elemCnt);
        PipeBarrier<PIPE_V>();
        
        // Mul: (x - mean) * rstd - 使用Duplicate创建rstd scalar tensor
        LocalTensor<float> rstdTensorScalar = meanTensorScalar;  // reuse buffer
        Duplicate(rstdTensorScalar, rstdValue, (uint32_t)elemCnt);
        PipeBarrier<PIPE_V>();
        
        Mul(xFloat, xFloat, rstdTensorScalar, elemCnt);
        PipeBarrier<PIPE_V>();
        
        // Apply gamma and beta
        if (td_->nullptrGamma == 0 && td_->nullptrBeta == 0) {
            // y = normalized * gamma + beta
            LocalTensor<float> gammaFloat = gammaTensor.template ReinterpretCast<float>();
            LocalTensor<float> betaFloat = betaTensor.template ReinterpretCast<float>();
            Mul(yFloat, xFloat, gammaFloat, elemCnt);
            PipeBarrier<PIPE_V>();
            Add(yFloat, yFloat, betaFloat, elemCnt);
        } else if (td_->nullptrGamma == 0) {
            // y = normalized * gamma
            LocalTensor<float> gammaFloat = gammaTensor.template ReinterpretCast<float>();
            Mul(yFloat, xFloat, gammaFloat, elemCnt);
        } else if (td_->nullptrBeta == 0) {
            // y = normalized + beta
            LocalTensor<float> betaFloat = betaTensor.template ReinterpretCast<float>();
            Add(yFloat, xFloat, betaFloat, elemCnt);
        } else {
            // y = normalized (no gamma/beta)
            DataCopy(yFloat, xFloat, elemCnt);
        }
        PipeBarrier<PIPE_V>();

        // Cast back to T if needed
        if constexpr (!IsSameType<T, float>::value) {
            Cast(yTensor, yFloat, RoundMode::CAST_ROUND, elemCnt);
            PipeBarrier<PIPE_V>();
        }

        inQueueX.FreeTensor(xTensor);
        if (td_->nullptrGamma == 0) {
            inQueueGamma.FreeTensor(gammaTensor);
        }
        if (td_->nullptrBeta == 0) {
            inQueueBeta.FreeTensor(betaTensor);
        }

        outQueueY.EnQue(yTensor);
        yTensor = outQueueY.template DeQue<T>();
        CopyOut(yGm[fmOffset], yTensor, elemCnt);
        outQueueY.FreeTensor(yTensor);
    }

private:
    TPipe* pipe_;
    const LayerNormV4TilingDataWelford* __restrict td_;

    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t AGGREGATION_COUNT = 256;

    TQue<QuePosition::VECIN, 1> inQueueX;
    TQue<QuePosition::VECIN, 1> inQueueGamma;
    TQue<QuePosition::VECIN, 1> inQueueBeta;

    TQue<QuePosition::VECOUT, 1> outQueueY;
    TQue<QuePosition::VECOUT, 1> outQueueMean;
    TQue<QuePosition::VECOUT, 1> outQueueRstd;

    TBuf<TPosition::VECCALC> welfordMeanBuffer;
    TBuf<TPosition::VECCALC> welfordVarianceBuffer;
    TBuf<TPosition::VECCALC> welfordVarianceTensorBuffer;
    TBuf<TPosition::VECCALC> welfordOutBuffer;
    TBuf<TPosition::VECCALC> apiTempBuffer;

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    GlobalTensor<M> meanGm;
    GlobalTensor<M> rstdGm;
    GlobalTensor<U> gammaGm;
    GlobalTensor<U> betaGm;

    LocalTensor<T> xTensor;
    LocalTensor<T> yTensor;
    LocalTensor<U> gammaTensor;
    LocalTensor<U> betaTensor;
    LocalTensor<float> meanTensor;
    LocalTensor<float> rstdTensor;
    LocalTensor<float> varianceTensor;
    LocalTensor<float> mean_;
    LocalTensor<float> variance_;
    LocalTensor<float> welfordOutMean;
    LocalTensor<float> welfordOutRstd;
    LocalTensor<uint8_t> shared_;

    int64_t currentBlockFactor = 0;
    int64_t cacheCount = 0;
    int64_t paramAddr = 0;
    int64_t welfordCount = 0;
};

} // namespace LayerNormV4

#endif // LAYER_NORM_V4_WELFORD_H