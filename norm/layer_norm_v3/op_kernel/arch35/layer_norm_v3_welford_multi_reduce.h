/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file layer_norm_v3_welford_multi_reduce.h
 * \brief
 */

#ifndef LAYER_NORM_V3_WELFORD_MULTI_REDUCE_H
#define LAYER_NORM_V3_WELFORD_MULTI_REDUCE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "layer_norm_v3_common.h"
#include "../../inc/platform.h"

namespace LayerNormV3 {
using namespace AscendC;

template <typename T, typename U, typename M, bool IsOutRstd>
class LayerNormV3WelfordMultiReduce {
public:
    __aicore__ inline LayerNormV3WelfordMultiReduce(
        const LayerNormV3TilingDataWelfordMultiReduce* tilingData, TPipe* pipeIn)
    {
        pipe_ = pipeIn;
        td_ = tilingData;
    }

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR lastout)
    {
        if (GetBlockIdx() >= td_->numBlocks) {
            return;
        }

        currentBlockFactor_ = (GetBlockIdx() == td_->mainBlockCount) ?
            td_->tailBlockFactor : td_->mainBlockFactor;
        int64_t fmOffset = GetBlockIdx() * td_->mainBlockFactor * td_->n;
        int64_t paramOffset = GetBlockIdx() * td_->mainBlockFactor;

        xGm_.SetGlobalBuffer((__gm__ T*)x + fmOffset, currentBlockFactor_ * td_->n);
        yGm_.SetGlobalBuffer((__gm__ T*)y + fmOffset, currentBlockFactor_ * td_->n);
        meanGm_.SetGlobalBuffer((__gm__ M*)mean + paramOffset, currentBlockFactor_);
        lastoutGm_.SetGlobalBuffer((__gm__ M*)lastout + paramOffset, currentBlockFactor_);
        if (td_->nullptrGamma == 0) {
            gammaGm_.SetGlobalBuffer((__gm__ U*)gamma, td_->r0);
        }
        if (td_->nullptrBeta == 0) {
            betaGm_.SetGlobalBuffer((__gm__ U*)beta, td_->r0);
        }

        pipe_->InitBuffer(inQueueX_, BUFFER_NUM, td_->tileLength * sizeof(T));
        pipe_->InitBuffer(outQueueY_, BUFFER_NUM, td_->tileLength * sizeof(T));
        pipe_->InitBuffer(outQueueMean_, BUFFER_NUM, AGGREGATION_COUNT * sizeof(float));
        pipe_->InitBuffer(outQueueLastout_, BUFFER_NUM, AGGREGATION_COUNT * sizeof(float));
        pipe_->InitBuffer(welfordTempBuffer_, td_->welfordTempSize);
        pipe_->InitBuffer(apiTempBuffer_, td_->apiTempBufferSize);

        if (td_->cutR1OrR0 == 1) {
            // cutR1: gamma/beta TBuf resident
            if (td_->nullptrGamma == 0) {
                pipe_->InitBuffer(gammaTBuf_, td_->r0 * sizeof(U));
            }
            if (td_->nullptrBeta == 0) {
                pipe_->InitBuffer(betaTBuf_, td_->r0 * sizeof(U));
            }
        } else {
            // cutR0: gamma/beta double buffer queue
            if (td_->nullptrGamma == 0) {
                pipe_->InitBuffer(inQueueGamma_, BUFFER_NUM, td_->tileLength * sizeof(U));
            }
            if (td_->nullptrBeta == 0) {
                pipe_->InitBuffer(inQueueBeta_, BUFFER_NUM, td_->tileLength * sizeof(U));
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() >= td_->numBlocks) {
            return;
        }

        ResetCache();
        paramAddr_ = 0;
        mean_ = welfordTempBuffer_.Get<float>();
        variance_ = mean_[td_->tileLength];
        if constexpr (IsOutRstd) {
            varianceTensor_ = variance_[td_->tileLength];
        } else {
            rstdTensor_ = variance_[td_->tileLength];
        }
        shared_ = apiTempBuffer_.Get<uint8_t>();

        // Preload gamma/beta for cutR1 mode
        if (td_->cutR1OrR0 == 1) {
            if (td_->nullptrGamma == 0) {
                gammaResident_ = gammaTBuf_.Get<U>();
                DataCopyExtParams cpParams;
                cpParams.blockCount = 1;
                cpParams.blockLen = td_->r0 * sizeof(U);
                DataCopyPadExtParams<U> padParams;
                padParams.isPad = false;
                DataCopyPad(gammaResident_, gammaGm_, cpParams, padParams);
            }
            if (td_->nullptrBeta == 0) {
                betaResident_ = betaTBuf_.Get<U>();
                DataCopyExtParams cpParams2;
                cpParams2.blockCount = 1;
                cpParams2.blockLen = td_->r0 * sizeof(U);
                DataCopyPadExtParams<U> padParams2;
                padParams2.isPad = false;
                DataCopyPad(betaResident_, betaGm_, cpParams2, padParams2);
            }
        }

        for (int64_t i = 0; i < currentBlockFactor_; ++i) {
            // Phase 1: Welford
            welfordCount_ = 0;
            WelfordInitialize(mean_, variance_, td_->tileLength);
            for (int64_t k = 0; k < td_->welfordUpdateTimes; k++) {
                int64_t offset = i * td_->n + k * td_->tileLength;
                ProcessWelfordUpdate(inQueueX_, xGm_, offset, td_->tileLength,
                    td_->tileLength, welfordCount_, mean_, variance_, shared_);
            }
            if (td_->welfordUpdateTail > 0) {
                int64_t offset = i * td_->n + td_->welfordUpdateTimes * td_->tileLength;
                ProcessWelfordUpdate(inQueueX_, xGm_, offset, td_->welfordUpdateTail,
                    td_->tileLength, welfordCount_, mean_, variance_, shared_);
            }

            WelfordFinalizePara para;
            para.rnLength = welfordCount_;
            para.abLength = td_->tileLength;
            para.headCount = welfordCount_;
            para.headCountLength = td_->welfordUpdateTail;
            para.tailCount = welfordCount_ - (td_->welfordUpdateTail > 0);
            para.tailCountLength = td_->tileLength - td_->welfordUpdateTail;
            para.abRec = 1.0f / static_cast<float>(td_->tileLength);
            para.rRec = 1.0f / static_cast<float>(td_->n);
            if constexpr (IsOutRstd) {
                WelfordFinalize<true>(
                    meanTensor_[paramAddr_ + cacheCount_],
                    varianceTensor_[paramAddr_ + cacheCount_],
                    mean_, variance_, shared_, para);
            } else {
                WelfordFinalize<true>(
                    meanTensor_[paramAddr_ + cacheCount_],
                    lastoutTensor_[paramAddr_ + cacheCount_],
                    mean_, variance_, shared_, para);
            }

            // Phase 2: Normalize
            if (td_->cutR1OrR0 == 1) {
                NormalizeCutR1(i);
            } else {
                NormalizeCutR0(i);
            }

            if (cacheCount_ >= AGGREGATION_COUNT) {
                RefreshCache<M>(cacheCount_, paramAddr_, meanTensor_, lastoutTensor_,
                    outQueueMean_, outQueueLastout_, meanGm_, lastoutGm_);
                ResetCache();
            } else {
                cacheCount_++;
            }
        }

        if (cacheCount_ > 0) {
            RefreshCache<M>(cacheCount_, paramAddr_, meanTensor_, lastoutTensor_,
                outQueueMean_, outQueueLastout_, meanGm_, lastoutGm_);
        }
    }

private:
    __aicore__ inline void ResetCache()
    {
        cacheCount_ = 0;
        meanTensor_ = outQueueMean_.template AllocTensor<float>();
        lastoutTensor_ = outQueueLastout_.template AllocTensor<float>();
    }

    __aicore__ inline void NormalizeCutR1(const int64_t rowIdx)
    {
        // gamma/beta already preloaded in gammaResident_/betaResident_
        for (int64_t r1Loop = 0; r1Loop < td_->loopR1outer; r1Loop++) {
            int64_t r1Start = r1Loop * td_->r1Factor;
            int64_t curR1 = td_->r1Factor;
            if (r1Start + curR1 > td_->r1) {
                curR1 = td_->r1 - r1Start;
            }
            for (int64_t r1Inner = 0; r1Inner < curR1; r1Inner++) {
                int64_t fmOffset = rowIdx * td_->n + (r1Start + r1Inner) * td_->r0;
                ProcessNormalizeTile(fmOffset, 0, td_->r0, true);
            }
        }
    }

    __aicore__ inline void NormalizeCutR0(const int64_t rowIdx)
    {
        // gamma/beta loaded per segment from GM
        for (int64_t r1Idx = 0; r1Idx < td_->r1; r1Idx++) {
            for (int64_t r0Loop = 0; r0Loop < td_->loopR2outer; r0Loop++) {
                int64_t r0Offset = r0Loop * td_->r2Factor;
                int64_t r0Len = td_->r2Factor;
                if (r0Offset + r0Len > td_->r0) {
                    r0Len = td_->r0 - r0Offset;
                }
                int64_t fmOffset = rowIdx * td_->n + r1Idx * td_->r0 + r0Offset;
                ProcessNormalizeTile(fmOffset, r0Offset, r0Len, false);
            }
        }
    }

    __aicore__ inline void ProcessNormalizeTile(
        const int64_t fmOffset, const int64_t gammaOffset, const int64_t elemCnt, bool useResident)
    {
        LocalTensor<T> xTensor = inQueueX_.template AllocTensor<T>();
        CopyIn(xTensor, xGm_[fmOffset], elemCnt);
        inQueueX_.EnQue(xTensor);
        xTensor = inQueueX_.template DeQue<T>();

        LocalTensor<U> gammaTensor;
        LocalTensor<U> betaTensor;

        if (useResident) {
            gammaTensor = gammaResident_;
            betaTensor = betaResident_;
        } else {
            if (td_->nullptrGamma == 0) {
                gammaTensor = inQueueGamma_.template AllocTensor<U>();
                CopyIn(gammaTensor, gammaGm_[gammaOffset], elemCnt);
                inQueueGamma_.EnQue(gammaTensor);
                gammaTensor = inQueueGamma_.template DeQue<U>();
            }
            if (td_->nullptrBeta == 0) {
                betaTensor = inQueueBeta_.template AllocTensor<U>();
                CopyIn(betaTensor, betaGm_[gammaOffset], elemCnt);
                inQueueBeta_.EnQue(betaTensor);
                betaTensor = inQueueBeta_.template DeQue<U>();
            }
        }

        LocalTensor<T> yTensor = outQueueY_.template AllocTensor<T>();

        NormalizePara normPara;
        normPara.aLength = 1;
        normPara.rLength = elemCnt;
        normPara.rLengthWithPadding = elemCnt;
        if constexpr (IsOutRstd) {
            Normalize<U, T, false>(
                yTensor, lastoutTensor_[paramAddr_ + cacheCount_],
                meanTensor_[paramAddr_ + cacheCount_],
                varianceTensor_[paramAddr_ + cacheCount_],
                xTensor, gammaTensor, betaTensor, shared_, td_->epsilon, normPara);
        } else {
            Normalize<U, T, false>(
                yTensor, rstdTensor_[paramAddr_ + cacheCount_],
                meanTensor_[paramAddr_ + cacheCount_],
                lastoutTensor_[paramAddr_ + cacheCount_],
                xTensor, gammaTensor, betaTensor, shared_, td_->epsilon, normPara);
        }

        inQueueX_.FreeTensor(xTensor);
        if (!useResident) {
            if (td_->nullptrGamma == 0) {
                inQueueGamma_.FreeTensor(gammaTensor);
            }
            if (td_->nullptrBeta == 0) {
                inQueueBeta_.FreeTensor(betaTensor);
            }
        }

        outQueueY_.EnQue(yTensor);
        yTensor = outQueueY_.template DeQue<T>();
        CopyOut(yGm_[fmOffset], yTensor, elemCnt);
        outQueueY_.FreeTensor(yTensor);
    }

private:
    TPipe* pipe_;
    const LayerNormV3TilingDataWelfordMultiReduce* __restrict td_;

    // Constants
    constexpr static int64_t BUFFER_NUM = 2;
    constexpr static int64_t AGGREGATION_COUNT = 256;

    // TQue
    TQue<QuePosition::VECIN, 1> inQueueX_;
    TQue<QuePosition::VECIN, 1> inQueueGamma_;
    TQue<QuePosition::VECIN, 1> inQueueBeta_;

    TQue<QuePosition::VECOUT, 1> outQueueY_;
    TQue<QuePosition::VECOUT, 1> outQueueMean_;
    TQue<QuePosition::VECOUT, 1> outQueueLastout_;

    // TBuf
    TBuf<TPosition::VECCALC> welfordTempBuffer_;
    TBuf<TPosition::VECCALC> apiTempBuffer_;
    TBuf<TPosition::VECCALC> gammaTBuf_;
    TBuf<TPosition::VECCALC> betaTBuf_;

    // Global Tensor
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<M> meanGm_;
    GlobalTensor<M> lastoutGm_;
    GlobalTensor<U> gammaGm_;
    GlobalTensor<U> betaGm_;

    // Local Tensor
    LocalTensor<float> meanTensor_;
    LocalTensor<float> lastoutTensor_;
    LocalTensor<float> varianceTensor_;
    LocalTensor<float> rstdTensor_;
    LocalTensor<float> mean_;
    LocalTensor<float> variance_;
    LocalTensor<uint8_t> shared_;
    LocalTensor<U> gammaResident_;
    LocalTensor<U> betaResident_;

    // Params
    int64_t currentBlockFactor_ = 0;
    int64_t cacheCount_ = 0;
    int64_t paramAddr_ = 0;
    int64_t welfordCount_ = 0;
};

} // namespace LayerNormV3

#endif // LAYER_NORM_V3_WELFORD_MULTI_REDUCE_H