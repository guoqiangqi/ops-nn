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
 * \file layer_norm_v3_norm_not_equal_params.h
 * \brief
 */

#ifndef LAYER_NORM_V3_NORM_NOT_EQUAL_PARAMS_H
#define LAYER_NORM_V3_NORM_NOT_EQUAL_PARAMS_H

#include "layer_norm_v3_common.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace LayerNormV3 {
using namespace AscendC;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::LocalMemBar;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::MemType;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;
using NormCommon::NormCommonRegbase::LoadRegForDtype;
using NormCommon::NormCommonRegbase::StoreRegForDtype;

template <typename T, typename U, typename M, bool IsOutRstd>
class LayerNormV3RegbaseNormNotEqualParams {
public:
    __aicore__ inline LayerNormV3RegbaseNormNotEqualParams(
        const LayerNormV3TilingDataRegBaseNormNotEqualParams* tilingData, TPipe* pipe)
    {
        pipe_ = pipe;
        tl_ = tilingData;
        hasGamma_ = (tilingData->nullptrGamma == 0);
        hasBeta_ = (tilingData->nullptrBeta == 0);
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd)
    {
        int64_t meanBlockOffset = GetBlockIdx() * tl_->blockFactor;
        int64_t xBlockOffset = meanBlockOffset * tl_->r;
        xGm_.SetGlobalBuffer((__gm__ T*)x + xBlockOffset);
        yGm_.SetGlobalBuffer((__gm__ T*)y + xBlockOffset);
        meanGm_.SetGlobalBuffer((__gm__ M*)mean + meanBlockOffset);
        rstdGm_.SetGlobalBuffer((__gm__ M*)rstd + meanBlockOffset);

        if (hasGamma_) {
            gammaGm_.SetGlobalBuffer((__gm__ U*)gamma);
        }
        if (hasBeta_) {
            betaGm_.SetGlobalBuffer((__gm__ U*)beta);
        }

        if (tl_->r1 != 1) {
            // r1 != 1: broadcast gamma[R2] to [R=R1*R2], single buffer
            pipe_->InitBuffer(gammaBetaQueue_, 1, tl_->rAlign * NUM_TWO * sizeof(U));
        } else if (tl_->isFullB) {
            // isFullB: load gamma[B, R] all at once, single buffer
            pipe_->InitBuffer(gammaBetaQueue_, 1, tl_->b * tl_->rAlign * NUM_TWO * sizeof(U));
        } else {
            // !isFullB: load gamma per UB loop, double buffer
            pipe_->InitBuffer(gammaBetaQueue_, DOUBLE_BUFFER, tl_->rAxisCount * tl_->rAlign * NUM_TWO * sizeof(U));
        }

        elemNum_ = tl_->ubFactor * tl_->rAlign;
        pipe_->InitBuffer(meanQueue_, DOUBLE_BUFFER, tl_->ubFactorAlignB32 * sizeof(float));
        pipe_->InitBuffer(rstdQueue_, DOUBLE_BUFFER, tl_->ubFactorAlignB32 * sizeof(float));
        pipe_->InitBuffer(xQueue_, DOUBLE_BUFFER, elemNum_ * sizeof(T));
        pipe_->InitBuffer(yQueue_, DOUBLE_BUFFER, elemNum_ * sizeof(T));
        pipe_->InitBuffer(tmpBuf, elemNum_ * sizeof(float) + NUM_TWO * GetVecLen() * NUM_TWO);
        pipe_->InitBuffer(rstdTmpBuf_, tl_->ubFactorAlignB32 * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t ubLoopNum = GetBlockIdx() == GetBlockNum() - 1 ?
            tl_->tailBlockUbLoops : tl_->formerBlockUbLoops;
        int64_t tailA =
            GetBlockIdx() == GetBlockNum() - 1 ?
                tl_->a - tl_->blockFactor * (GetBlockNum() - 1) -
                    (tl_->tailBlockUbLoops - 1) * tl_->ubFactor :
                tl_->blockFactor - (tl_->formerBlockUbLoops - 1) * tl_->ubFactor;

        if (tl_->r1 != 1) {
            ProcessR1NotOne(ubLoopNum, tailA);
        } else if (tl_->isFullB) {
            ProcessFullB(ubLoopNum, tailA);
        } else {
            ProcessNotFullB(ubLoopNum, tailA);
        }
    }

private:
    __aicore__ inline void ProcessR1NotOne(int64_t ubLoopNum, int64_t tailA)
    {
        CopyInGammaBetaNddma();
        gammaBetaInUb_ = gammaBetaQueue_.template DeQue<U>();

        for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoopNum; ubLoopIdx++) {
            int64_t currentA = ubLoopIdx == ubLoopNum - 1 ? tailA : tl_->ubFactor;
            int64_t aOffset = ubLoopIdx * tl_->ubFactor;
            int64_t offset = aOffset * tl_->r;
            CopyInX<T>(xQueue_, xGm_, offset, currentA, tl_->r, tl_->rAlign);
            Caculate(aOffset, currentA);
            CopyOutY<T>(yQueue_, yGm_, offset, currentA, tl_->r);
            CopyOutMeanRstd<M>(meanQueue_, rstdQueue_, meanGm_, rstdGm_, meanOutUb_, rstdOutUb_, aOffset, currentA);
        }

        gammaBetaQueue_.FreeTensor(gammaBetaInUb_);
    }

    __aicore__ inline void ProcessFullB(int64_t ubLoopNum, int64_t tailA)
    {
        CopyInGammaBetaFull();
        gammaBetaInUb_ = gammaBetaQueue_.template DeQue<U>();

        for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoopNum; ubLoopIdx++) {
            int64_t currentA = ubLoopIdx == ubLoopNum - 1 ? tailA : tl_->ubFactor;
            int64_t aOffset = ubLoopIdx * tl_->ubFactor;
            int64_t offset = aOffset * tl_->r;
            CopyInX<T>(xQueue_, xGm_, offset, currentA, tl_->r, tl_->rAlign);
            CaculateWithBOffset(currentA, aOffset);
            CopyOutY<T>(yQueue_, yGm_, offset, currentA, tl_->r);
            CopyOutMeanRstd<M>(meanQueue_, rstdQueue_, meanGm_, rstdGm_, meanOutUb_, rstdOutUb_, aOffset, currentA);
        }

        gammaBetaQueue_.FreeTensor(gammaBetaInUb_);
    }

    __aicore__ inline void ProcessNotFullB(int64_t ubLoopNum, int64_t tailA)
    {
        for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoopNum; ubLoopIdx++) {
            int64_t currentA = ubLoopIdx == ubLoopNum - 1 ? tailA : tl_->ubFactor;
            int64_t aOffset = ubLoopIdx * tl_->ubFactor;
            int64_t offset = aOffset * tl_->r;
            int64_t globalRowStart = GetBlockIdx() * tl_->blockFactor + aOffset;

            CopyInGammaBetaPartial(currentA, globalRowStart);
            gammaBetaInUb_ = gammaBetaQueue_.template DeQue<U>();

            CopyInX<T>(xQueue_, xGm_, offset, currentA, tl_->r, tl_->rAlign);
            CaculateWithBOffsetPartial(currentA, aOffset);
            CopyOutY<T>(yQueue_, yGm_, offset, currentA, tl_->r);
            CopyOutMeanRstd<M>(meanQueue_, rstdQueue_, meanGm_, rstdGm_, meanOutUb_, rstdOutUb_, aOffset, currentA);

            gammaBetaQueue_.FreeTensor(gammaBetaInUb_);
        }
    }

    __aicore__ inline void CopyInGammaBetaNddma()
    {
        gammaBetaInUb_ = gammaBetaQueue_.template AllocTensor<U>();
        int64_t r2 = tl_->r / tl_->r1;
        int64_t r1 = tl_->r1;

        static constexpr AscendC::MultiCopyConfig copyConfig = {false, 0, 0, false};
        constexpr int64_t MULTI_COPY_DIM = 2;
        MultiCopyLoopInfo<MULTI_COPY_DIM> multiCopyParams;
        multiCopyParams.loopSrcStride[0] = 1;
        multiCopyParams.loopSrcStride[1] = 0;

        multiCopyParams.loopDstStride[0] = 1;
        multiCopyParams.loopDstStride[1] = r2;

        multiCopyParams.loopSize[0] = r2;
        multiCopyParams.loopSize[1] = r1;

        U constValue = 0;
        AscendC::MultiCopyParams<U, MULTI_COPY_DIM> copyParams = {multiCopyParams, constValue};

        if (hasGamma_) {
            AscendC::DataCopy<U, MULTI_COPY_DIM, copyConfig>(gammaBetaInUb_, gammaGm_, copyParams);
        }
        if (hasBeta_) {
            AscendC::DataCopy<U, MULTI_COPY_DIM, copyConfig>(
                gammaBetaInUb_[tl_->rAlign], betaGm_, copyParams);
        }
        gammaBetaQueue_.EnQue(gammaBetaInUb_);
    }

    __aicore__ inline void CopyInGammaBetaFull()
    {
        gammaBetaInUb_ = gammaBetaQueue_.template AllocTensor<U>();
        DataCopyExtParams copyParams;
        DataCopyPadExtParams<U> padParams;
        padParams.isPad = false;

        if (hasGamma_) {
            copyParams.blockCount = tl_->b;
            copyParams.blockLen = tl_->r * sizeof(U);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(gammaBetaInUb_, gammaGm_, copyParams, padParams);
        }
        if (hasBeta_) {
            copyParams.blockCount = tl_->b;
            copyParams.blockLen = tl_->r * sizeof(U);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(gammaBetaInUb_[tl_->b * tl_->rAlign], betaGm_, copyParams, padParams);
        }
        gammaBetaQueue_.EnQue(gammaBetaInUb_);
    }
    __aicore__ inline void CopyInGammaBetaPartial(int64_t currentA, int64_t globalRowStart)
    {
        gammaBetaInUb_ = gammaBetaQueue_.template AllocTensor<U>();
        DataCopyExtParams copyParams;
        DataCopyPadExtParams<U> padParams;
        padParams.isPad = false;

        int64_t startB = globalRowStart % tl_->b;
        int64_t copyRows = currentA < tl_->rAxisCount ? currentA : tl_->rAxisCount;
        int64_t firstPart = tl_->b - startB;
        if (firstPart >= copyRows) {
            firstPart = copyRows;
        }
        int64_t secondPart = copyRows - firstPart;

        if (hasGamma_) {
            copyParams.blockCount = firstPart;
            copyParams.blockLen = tl_->r * sizeof(U);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(gammaBetaInUb_, gammaGm_[startB * tl_->r], copyParams, padParams);
            if (secondPart > 0) {
                copyParams.blockCount = secondPart;
                DataCopyPad(gammaBetaInUb_[firstPart * tl_->gammaBetaRAlign], gammaGm_, copyParams, padParams);
            }
        }
        if (hasBeta_) {
            int64_t betaBase = tl_->rAxisCount * tl_->rAlign;
            copyParams.blockCount = firstPart;
            copyParams.blockLen = tl_->r * sizeof(U);
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(gammaBetaInUb_[betaBase], betaGm_[startB * tl_->r], copyParams, padParams);
            if (secondPart > 0) {
                copyParams.blockCount = secondPart;
                DataCopyPad(gammaBetaInUb_[betaBase + firstPart * tl_->gammaBetaRAlign], betaGm_, copyParams, padParams);
            }
        }
        gammaBetaQueue_.EnQue(gammaBetaInUb_);
    }

    // for r1 != 1, gamma is broadcast to full R, shared across all rows
    __aicore__ inline void Caculate(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T> xInUb = xQueue_.template DeQue<T>();
        meanOutUb_ = meanQueue_.AllocTensor<float>();
        rstdOutUb_ = rstdQueue_.AllocTensor<float>();
        LocalTensor<float> tmpTensor = tmpBuf.Get<float>();

        __local_mem__ T* xInUbAddr = (__local_mem__ T*)xInUb.GetPhyAddr();
        __local_mem__ float* meanOutUbAddr = (__local_mem__ float*)meanOutUb_.GetPhyAddr();
        __local_mem__ float* rstdOutUbAddr = (__local_mem__ float*)rstdOutUb_.GetPhyAddr();
        __local_mem__ float* xSubMeanUbAddr = (__local_mem__ float*)tmpTensor.GetPhyAddr();
        __local_mem__ float* tmpUbAddr = (__local_mem__ float*)tmpTensor.GetPhyAddr() + elemNum_;

        if (tl_->rAlign <= VL_B32) {
            CalculateMeanVarRLessThanVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum,
                tl_->r, tl_->powerOfTwoForR, tl_->rAlign);
        } else if (tl_->rAlign <= VL_B32 + VL_B32) {
            CalculateMeanVarRLessThanTwoVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum,
                tl_->r, tl_->powerOfTwoForR, tl_->rAlign);
        } else if (tl_->rAlign <= VL_B32 * VL_B32 * NUM_TWO) {
            CalculateMeanVarRCommon<T, 1>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr,
                currentANum, tl_->r, tl_->powerOfTwoForR, tl_->rAlign);
        } else {
            CalculateMeanVarRCommon<T, NUM_TWO>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr,
                currentANum, tl_->r, tl_->powerOfTwoForR, tl_->rAlign);
        }

        LocalTensor<float> rstdTmpTensor = rstdTmpBuf_.Get<float>();
        __local_mem__ float* rstdTmpUbAddr = (__local_mem__ float*)rstdTmpTensor.GetPhyAddr();
        CalculateRstdVF(rstdOutUbAddr, rstdTmpUbAddr, currentANum);
        __local_mem__ float* rstdForNorm;
        if constexpr (IsOutRstd) {
            rstdForNorm = rstdOutUbAddr;
        } else {
            rstdForNorm = rstdTmpUbAddr;
        }

        LocalTensor<T> yOutUb = yQueue_.AllocTensor<T>();
        __local_mem__ U* gammaInUbAddr = (__local_mem__ U*)gammaBetaInUb_.GetPhyAddr();
        __local_mem__ U* betaInUbAddr = (__local_mem__ U*)gammaBetaInUb_.GetPhyAddr() + tl_->rAlign;
        __local_mem__ T* yOutUbAddr = (__local_mem__ T*)yOutUb.GetPhyAddr();
        if (hasGamma_ && hasBeta_) {
            CalculateNormalizeVF<T, U, true, true>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr,
                rstdForNorm, currentANum, tl_->r, tl_->rAlign);
        } else if (!hasGamma_ && hasBeta_) {
            CalculateNormalizeVF<T, U, false, true>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr,
                rstdForNorm, currentANum, tl_->r, tl_->rAlign);
        } else if (hasGamma_ && !hasBeta_) {
            CalculateNormalizeVF<T, U, true, false>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr,
                rstdForNorm, currentANum, tl_->r, tl_->rAlign);
        } else {
            CalculateNormalizeVF<T, U, false, false>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr,
                rstdForNorm, currentANum, tl_->r, tl_->rAlign);
        }
        xQueue_.FreeTensor(xInUb);
        yQueue_.EnQue(yOutUb);
    }

    // for isFullB, gamma[B, R] fully loaded
    __aicore__ inline void CaculateWithBOffset(int64_t currentANum, int64_t aOffset)
    {
        LocalTensor<T> xInUb = xQueue_.template DeQue<T>();
        meanOutUb_ = meanQueue_.AllocTensor<float>();
        rstdOutUb_ = rstdQueue_.AllocTensor<float>();
        LocalTensor<float> tmpTensor = tmpBuf.Get<float>();

        __local_mem__ T* xInUbAddr = (__local_mem__ T*)xInUb.GetPhyAddr();
        __local_mem__ float* meanOutUbAddr = (__local_mem__ float*)meanOutUb_.GetPhyAddr();
        __local_mem__ float* rstdOutUbAddr = (__local_mem__ float*)rstdOutUb_.GetPhyAddr();
        __local_mem__ float* xSubMeanUbAddr = (__local_mem__ float*)tmpTensor.GetPhyAddr();
        __local_mem__ float* tmpUbAddr = (__local_mem__ float*)tmpTensor.GetPhyAddr() + elemNum_;

        if (tl_->rAlign <= VL_B32) {
            CalculateMeanVarRLessThanVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum,
                tl_->r, tl_->powerOfTwoForR, tl_->rAlign);
        } else if (tl_->rAlign <= VL_B32 + VL_B32) {
            CalculateMeanVarRLessThanTwoVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum,
                tl_->r, tl_->powerOfTwoForR, tl_->rAlign);
        } else if (tl_->rAlign <= VL_B32 * VL_B32 * NUM_TWO) {
            CalculateMeanVarRCommon<T, 1>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr,
                currentANum, tl_->r, tl_->powerOfTwoForR, tl_->rAlign);
        } else {
            CalculateMeanVarRCommon<T, NUM_TWO>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr,
                currentANum, tl_->r, tl_->powerOfTwoForR, tl_->rAlign);
        }

        LocalTensor<float> rstdTmpTensor = rstdTmpBuf_.Get<float>();
        __local_mem__ float* rstdTmpUbAddr = (__local_mem__ float*)rstdTmpTensor.GetPhyAddr();
        CalculateRstdVF(rstdOutUbAddr, rstdTmpUbAddr, currentANum);
        __local_mem__ float* rstdForNorm;
        if constexpr (IsOutRstd) {
            rstdForNorm = rstdOutUbAddr;
        } else {
            rstdForNorm = rstdTmpUbAddr;
        }

        LocalTensor<T> yOutUb = yQueue_.AllocTensor<T>();
        __local_mem__ T* yOutUbAddr = (__local_mem__ T*)yOutUb.GetPhyAddr();
        __local_mem__ U* gammaBaseAddr = (__local_mem__ U*)gammaBetaInUb_.GetPhyAddr();
        __local_mem__ U* betaBaseAddr = (__local_mem__ U*)gammaBetaInUb_.GetPhyAddr() + tl_->b * tl_->rAlign;
        if (hasGamma_ && hasBeta_) {
            CalculateNormalizeVFFullB<true, true>(
                xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr, rstdForNorm, currentANum, aOffset);
        } else if (!hasGamma_ && hasBeta_) {
            CalculateNormalizeVFFullB<false, true>(
                xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr, rstdForNorm, currentANum, aOffset);
        } else if (hasGamma_ && !hasBeta_) {
            CalculateNormalizeVFFullB<true, false>(
                xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr, rstdForNorm, currentANum, aOffset);
        } else {
            CalculateNormalizeVFFullB<false, false>(
                xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr, rstdForNorm, currentANum, aOffset);
        }
        xQueue_.FreeTensor(xInUb);
        yQueue_.EnQue(yOutUb);
    }

    // for !isFullB, gamma loaded per UB loop
    __aicore__ inline void CaculateWithBOffsetPartial(int64_t currentANum, int64_t aOffset)
    {
        LocalTensor<T> xInUb = xQueue_.template DeQue<T>();
        meanOutUb_ = meanQueue_.AllocTensor<float>();
        rstdOutUb_ = rstdQueue_.AllocTensor<float>();
        LocalTensor<float> tmpTensor = tmpBuf.Get<float>();

        __local_mem__ T* xInUbAddr = (__local_mem__ T*)xInUb.GetPhyAddr();
        __local_mem__ float* meanOutUbAddr = (__local_mem__ float*)meanOutUb_.GetPhyAddr();
        __local_mem__ float* rstdOutUbAddr = (__local_mem__ float*)rstdOutUb_.GetPhyAddr();
        __local_mem__ float* xSubMeanUbAddr = (__local_mem__ float*)tmpTensor.GetPhyAddr();
        __local_mem__ float* tmpUbAddr = (__local_mem__ float*)tmpTensor.GetPhyAddr() + elemNum_;

        if (tl_->rAlign <= VL_B32) {
            CalculateMeanVarRLessThanVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum,
                tl_->r, tl_->powerOfTwoForR, tl_->rAlign);
        } else if (tl_->rAlign <= VL_B32 + VL_B32) {
            CalculateMeanVarRLessThanTwoVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum,
                tl_->r, tl_->powerOfTwoForR, tl_->rAlign);
        } else if (tl_->rAlign <= VL_B32 * VL_B32 * NUM_TWO) {
            CalculateMeanVarRCommon<T, 1>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr,
                currentANum, tl_->r, tl_->powerOfTwoForR, tl_->rAlign);
        } else {
            CalculateMeanVarRCommon<T, NUM_TWO>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr,
                currentANum, tl_->r, tl_->powerOfTwoForR, tl_->rAlign);
        }

        LocalTensor<float> rstdTmpTensor = rstdTmpBuf_.Get<float>();
        __local_mem__ float* rstdTmpUbAddr = (__local_mem__ float*)rstdTmpTensor.GetPhyAddr();
        CalculateRstdVF(rstdOutUbAddr, rstdTmpUbAddr, currentANum);
        __local_mem__ float* rstdForNorm;
        if constexpr (IsOutRstd) {
            rstdForNorm = rstdOutUbAddr;
        } else {
            rstdForNorm = rstdTmpUbAddr;
        }

        LocalTensor<T> yOutUb = yQueue_.AllocTensor<T>();
        __local_mem__ T* yOutUbAddr = (__local_mem__ T*)yOutUb.GetPhyAddr();
        __local_mem__ U* gammaBaseAddr = (__local_mem__ U*)gammaBetaInUb_.GetPhyAddr();
        __local_mem__ U* betaBaseAddr = (__local_mem__ U*)gammaBetaInUb_.GetPhyAddr() + tl_->rAxisCount * tl_->rAlign;
        if (hasGamma_ && hasBeta_) {
            CalculateNormalizeVFNotFullB<true, true>(
                xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr, rstdForNorm, currentANum);
        } else if (!hasGamma_ && hasBeta_) {
            CalculateNormalizeVFNotFullB<false, true>(
                xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr, rstdForNorm, currentANum);
        } else if (hasGamma_ && !hasBeta_) {
            CalculateNormalizeVFNotFullB<true, false>(
                xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr, rstdForNorm, currentANum);
        } else {
            CalculateNormalizeVFNotFullB<false, false>(
                xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr, rstdForNorm, currentANum);
        }
        xQueue_.FreeTensor(xInUb);
        yQueue_.EnQue(yOutUb);
    }

    __aicore__ inline void CalculateRstdVF(
        __local_mem__ float* rstdOutUb, __local_mem__ float* tmpUb, uint16_t currentANum)
    {
        float epsilonLocal = tl_->epsilon;
        uint16_t aLoop = static_cast<uint16_t>((currentANum + VL_B32 - 1) / VL_B32);
        uint32_t sreg = static_cast<uint32_t>(currentANum);
        __VEC_SCOPE__
        {
            RegTensor<float> varReg;
            RegTensor<float> rstdReg;
            MaskReg pregLoop;

            for (uint16_t a = 0; a < aLoop; a++) {
                DataCopy<float, LoadDist::DIST_NORM>(varReg, rstdOutUb + a * VL_B32);
                pregLoop = UpdateMask<float>(sreg);
                NormCommon::ComputeRstdNewtonRaphsonReg<false>(varReg, rstdReg, pregLoop, epsilonLocal);
                if constexpr (!IsOutRstd) {
                    // variance stays in rstdOutUb for output, compute rstd to tmpUb
                    DataCopy<float, StoreDist::DIST_NORM>(tmpUb + a * VL_B32, rstdReg, pregLoop);
                } else {
                    // compute rstd in-place to rstdOutUb for output
                    DataCopy<float, StoreDist::DIST_NORM>(rstdOutUb + a * VL_B32, rstdReg, pregLoop);
                }
            }
        }
    }

    template <bool hasGammaFlag, bool hasBetaFlag>
    __aicore__ inline void CalculateNormalizeVFFullB(
        __local_mem__ float* xSubMeanUb, __local_mem__ U* betaInUb, __local_mem__ U* gammaInUb, __local_mem__ T* yOutUb,
        __local_mem__ float* rstdOutUb, uint16_t currentANum, int64_t aOffset)
    {
        uint32_t reduceNum = tl_->r;
        uint32_t aStride = tl_->rAlign;
        uint32_t gammaBetaStride = tl_->gammaBetaRAlign;
        uint32_t b = tl_->b;
        uint16_t loopCount = (reduceNum + VL_B32 - 1) / VL_B32;

        uint32_t baseOffset = GetBlockIdx() * tl_->blockFactor + aOffset;
        uint32_t firstStart = baseOffset % b;
        uint32_t firstEnd = b - firstStart < currentANum ? b - firstStart : currentANum;
        uint32_t firstRemainderA = firstEnd / NUM_TWO * NUM_TWO;
        uint16_t firstRemainderLoop = firstEnd - firstRemainderA;
        uint16_t secondLoopNum = (currentANum - firstEnd) / b;
        uint32_t secondRemainderA = b / NUM_TWO * NUM_TWO;
        uint16_t secondRemainderLoop = b - secondRemainderA;
        uint32_t thirdEnd = (currentANum - firstEnd) % b;
        uint32_t thirdRemainderA = thirdEnd / NUM_TWO * NUM_TWO;
        uint16_t thirdRemainderLoop = thirdEnd - thirdRemainderA;

        __local_mem__ float* rstdOutUbPair = rstdOutUb + 1;
        __local_mem__ float* rstdOutUbRemainder = rstdOutUb + firstRemainderA;
        __local_mem__ float* rstdOutUbSecondRemainder = rstdOutUb + firstEnd;
        __local_mem__ float* rstdOutUbThirdRemainder = rstdOutUb + firstEnd + b * secondLoopNum + thirdRemainderA;


        __VEC_SCOPE__
        {
            RegTensor<float> beta1;
            RegTensor<float> gamma1;
            RegTensor<float> beta2;
            RegTensor<float> gamma2;

            RegTensor<float> x1;
            RegTensor<float> y1;
            RegTensor<float> rsqrt1;
            RegTensor<float> x2;
            RegTensor<float> y2;
            RegTensor<float> rsqrt2;
            RegTensor<float> xRemainder;
            RegTensor<float> yRemainder;
            RegTensor<float> gammaRemainder;
            RegTensor<float> betaRemainder;
            RegTensor<float> rsqrtRemainder;

            MaskReg pregLoop;

            for (uint16_t a = 0; a < static_cast<uint16_t>(firstEnd / static_cast<uint16_t>(NUM_TWO)); a++) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrt1, rstdOutUb + a * NUM_TWO);
                DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrt2, rstdOutUbPair + a * NUM_TWO);
                uint32_t sreg0 = reduceNum;
                for (uint16_t r = 0; r < loopCount; r++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadRegForDtype(xSubMeanUb, x1, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                    LoadRegForDtype(xSubMeanUb + aStride, x2, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                    Mul(y1, x1, rsqrt1, pregLoop);
                    Mul(y2, x2, rsqrt2, pregLoop);
                    if constexpr (hasGammaFlag) {
                        LoadRegForDtype(gammaInUb, gamma1, pregLoop, (r * VL_B32 + (firstStart + a * NUM_TWO) * gammaBetaStride));
                        LoadRegForDtype(gammaInUb, gamma2, pregLoop, (r * VL_B32 + (firstStart + a * NUM_TWO + 1) * gammaBetaStride));
                    }
                    if constexpr (hasBetaFlag) {
                        LoadRegForDtype(betaInUb, beta1, pregLoop, (r * VL_B32 + (firstStart + a * NUM_TWO) * gammaBetaStride));
                        LoadRegForDtype(betaInUb, beta2, pregLoop, (r * VL_B32 + (firstStart + a * NUM_TWO + 1) * gammaBetaStride));
                    }
                    if constexpr (hasGammaFlag && hasBetaFlag) {
                        FusedMulDstAdd(y1, gamma1, beta1, pregLoop);
                        FusedMulDstAdd(y2, gamma2, beta2, pregLoop);
                    } else {
                        if constexpr (hasGammaFlag) {
                            Mul(y1, y1, gamma1, pregLoop);
                            Mul(y2, y2, gamma2, pregLoop);
                        }
                        if constexpr (hasBetaFlag) {
                            Add(y1, y1, beta1, pregLoop);
                            Add(y2, y2, beta2, pregLoop);
                        }
                    }
                    StoreRegForDtype(yOutUb, y1, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                    StoreRegForDtype(yOutUb + aStride, y2, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                }
            }
            for (uint16_t a = 0; a < firstRemainderLoop; a++) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbRemainder);
                uint32_t sreg0 = reduceNum;
                for (uint16_t r = 0; r < loopCount; r++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadRegForDtype(xSubMeanUb + firstRemainderA * aStride, xRemainder, pregLoop, (r * VL_B32));
                    Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
                    if constexpr (hasGammaFlag) {
                        LoadRegForDtype(gammaInUb, gammaRemainder, pregLoop, (r * VL_B32 + (firstStart + firstRemainderA) * gammaBetaStride));
                    }
                    if constexpr (hasBetaFlag) {
                        LoadRegForDtype(betaInUb, betaRemainder, pregLoop, (r * VL_B32 + (firstStart + firstRemainderA) * gammaBetaStride));
                    }
                    if constexpr (hasGammaFlag && hasBetaFlag) {
                        FusedMulDstAdd(yRemainder, gammaRemainder, betaRemainder, pregLoop);
                    } else {
                        if constexpr (hasGammaFlag) {
                            Mul(yRemainder, yRemainder, gammaRemainder, pregLoop);
                        }
                        if constexpr (hasBetaFlag) {
                            Add(yRemainder, yRemainder, betaRemainder, pregLoop);
                        }
                    }
                    StoreRegForDtype(yOutUb + aStride * firstRemainderA, yRemainder, pregLoop, (r * VL_B32));
                }
            }
        }

        __VEC_SCOPE__
        {
            RegTensor<float> beta1;
            RegTensor<float> gamma1;
            RegTensor<float> beta2;
            RegTensor<float> gamma2;

            RegTensor<float> x1;
            RegTensor<float> y1;
            RegTensor<float> rsqrt1;
            RegTensor<float> x2;
            RegTensor<float> y2;
            RegTensor<float> rsqrt2;
            RegTensor<float> xRemainder;
            RegTensor<float> yRemainder;
            RegTensor<float> gammaRemainder;
            RegTensor<float> betaRemainder;
            RegTensor<float> rsqrtRemainder;

            MaskReg pregLoop;

            for (uint16_t loop = 0; loop < secondLoopNum; loop++) {
                for (uint16_t a = 0; a < static_cast<uint16_t>(b / static_cast<uint16_t>(NUM_TWO)); a++) {
                    DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrt1, rstdOutUb + firstEnd + b * loop + a * NUM_TWO);
                    DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrt2, rstdOutUbPair + firstEnd + b * loop + a * NUM_TWO);
                    uint32_t sreg0 = reduceNum;
                    for (uint16_t r = 0; r < loopCount; r++) {
                        pregLoop = UpdateMask<float>(sreg0);
                        LoadRegForDtype(xSubMeanUb, x1, pregLoop, (r * VL_B32 + (firstEnd + b * loop + a * NUM_TWO) * aStride));
                        LoadRegForDtype(xSubMeanUb + aStride, x2, pregLoop, (r * VL_B32 + (firstEnd + b * loop + a * NUM_TWO) * aStride));
                        Mul(y1, x1, rsqrt1, pregLoop);
                        Mul(y2, x2, rsqrt2, pregLoop);
                        if constexpr (hasGammaFlag) {
                            LoadRegForDtype(gammaInUb, gamma1, pregLoop, (r * VL_B32 + a * NUM_TWO * gammaBetaStride));
                            LoadRegForDtype(gammaInUb, gamma2, pregLoop, (r * VL_B32 + (a * NUM_TWO + 1) * gammaBetaStride));
                        }
                        if constexpr (hasBetaFlag) {
                            LoadRegForDtype(betaInUb, beta1, pregLoop, (r * VL_B32 + a * NUM_TWO * gammaBetaStride));
                            LoadRegForDtype(betaInUb, beta2, pregLoop, (r * VL_B32 + (a * NUM_TWO + 1) * gammaBetaStride));
                        }
                        if constexpr (hasGammaFlag && hasBetaFlag) {
                            FusedMulDstAdd(y1, gamma1, beta1, pregLoop);
                            FusedMulDstAdd(y2, gamma2, beta2, pregLoop);
                        } else {
                            if constexpr (hasGammaFlag) {
                                Mul(y1, y1, gamma1, pregLoop);
                                Mul(y2, y2, gamma2, pregLoop);
                            }
                            if constexpr (hasBetaFlag) {
                                Add(y1, y1, beta1, pregLoop);
                                Add(y2, y2, beta2, pregLoop);
                            }
                        }
                        StoreRegForDtype(yOutUb, y1, pregLoop, (r * VL_B32 + (firstEnd + b * loop + a * NUM_TWO) * aStride));
                        StoreRegForDtype(yOutUb + aStride, y2, pregLoop, (r * VL_B32 + (firstEnd + b * loop + a * NUM_TWO) * aStride));
                    }
                }
                for (uint16_t a = 0; a < secondRemainderLoop; a++) {
                    DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbSecondRemainder + b * loop + secondRemainderA);
                    uint32_t sreg0 = reduceNum;
                    for (uint16_t r = 0; r < loopCount; r++) {
                        pregLoop = UpdateMask<float>(sreg0);
                        LoadRegForDtype(xSubMeanUb + (firstEnd + b * loop + secondRemainderA) * aStride, xRemainder, pregLoop, (r * VL_B32));
                        Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
                        if constexpr (hasGammaFlag) {
                            LoadRegForDtype(gammaInUb, gammaRemainder, pregLoop, (r * VL_B32 + secondRemainderA * gammaBetaStride));
                        }
                        if constexpr (hasBetaFlag) {
                            LoadRegForDtype(betaInUb, betaRemainder, pregLoop, (r * VL_B32 + secondRemainderA * gammaBetaStride));
                        }
                        if constexpr (hasGammaFlag && hasBetaFlag) {
                            FusedMulDstAdd(yRemainder, gammaRemainder, betaRemainder, pregLoop);
                        } else {
                            if constexpr (hasGammaFlag) {
                                Mul(yRemainder, yRemainder, gammaRemainder, pregLoop);
                            }
                            if constexpr (hasBetaFlag) {
                                Add(yRemainder, yRemainder, betaRemainder, pregLoop);
                            }
                        }
                        StoreRegForDtype(yOutUb + (firstEnd + b * loop + secondRemainderA) * aStride, yRemainder, pregLoop, (r * VL_B32));
                    }
                }   
            }
        }


        __VEC_SCOPE__
        {
            RegTensor<float> beta1;
            RegTensor<float> gamma1;
            RegTensor<float> beta2;
            RegTensor<float> gamma2;

            RegTensor<float> x1;
            RegTensor<float> y1;
            RegTensor<float> rsqrt1;
            RegTensor<float> x2;
            RegTensor<float> y2;
            RegTensor<float> rsqrt2;
            RegTensor<float> xRemainder;
            RegTensor<float> yRemainder;
            RegTensor<float> gammaRemainder;
            RegTensor<float> betaRemainder;
            RegTensor<float> rsqrtRemainder;

            MaskReg pregLoop;

            for (uint16_t a = 0; a < static_cast<uint16_t>(thirdEnd / static_cast<uint16_t>(NUM_TWO)); a++) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrt1, rstdOutUb + firstEnd + b * secondLoopNum + a * NUM_TWO);
                DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrt2, rstdOutUbPair + firstEnd + b * secondLoopNum + a * NUM_TWO);
                uint32_t sreg0 = reduceNum;
                for (uint16_t r = 0; r < loopCount; r++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadRegForDtype(xSubMeanUb, x1, pregLoop, (r * VL_B32 + (firstEnd + b * secondLoopNum + a * NUM_TWO) * aStride));
                    LoadRegForDtype(xSubMeanUb + aStride, x2, pregLoop, (r * VL_B32 + (firstEnd + b * secondLoopNum + a * NUM_TWO) * aStride));
                    Mul(y1, x1, rsqrt1, pregLoop);
                    Mul(y2, x2, rsqrt2, pregLoop);
                    if constexpr (hasGammaFlag) {
                        LoadRegForDtype(gammaInUb, gamma1, pregLoop, (r * VL_B32 + a * NUM_TWO * gammaBetaStride));
                        LoadRegForDtype(gammaInUb, gamma2, pregLoop, (r * VL_B32 + (a * NUM_TWO + 1) * gammaBetaStride));
                    }
                    if constexpr (hasBetaFlag) {
                        LoadRegForDtype(betaInUb, beta1, pregLoop, (r * VL_B32 + a * NUM_TWO * gammaBetaStride));
                        LoadRegForDtype(betaInUb, beta2, pregLoop, (r * VL_B32 + (a * NUM_TWO + 1) * gammaBetaStride));
                    }
                    if constexpr (hasGammaFlag && hasBetaFlag) {
                        FusedMulDstAdd(y1, gamma1, beta1, pregLoop);
                        FusedMulDstAdd(y2, gamma2, beta2, pregLoop);
                    } else {
                        if constexpr (hasGammaFlag) {
                            Mul(y1, y1, gamma1, pregLoop);
                            Mul(y2, y2, gamma2, pregLoop);
                        }
                        if constexpr (hasBetaFlag) {
                            Add(y1, y1, beta1, pregLoop);
                            Add(y2, y2, beta2, pregLoop);
                        }
                    }
                    StoreRegForDtype(yOutUb, y1, pregLoop, (r * VL_B32 + (firstEnd + b * secondLoopNum + a * NUM_TWO) * aStride));
                    StoreRegForDtype(yOutUb + aStride, y2, pregLoop, (r * VL_B32 + (firstEnd + b * secondLoopNum + a * NUM_TWO) * aStride));
                }
            }
            for (uint16_t a = 0; a < thirdRemainderLoop; a++) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbThirdRemainder);
                uint32_t sreg0 = reduceNum;
                for (uint16_t r = 0; r < loopCount; r++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadRegForDtype(xSubMeanUb + (firstEnd + b * secondLoopNum + thirdRemainderA) * aStride, xRemainder, pregLoop, (r * VL_B32));
                    Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
                    if constexpr (hasGammaFlag) {
                        LoadRegForDtype(gammaInUb, gammaRemainder, pregLoop, (r * VL_B32 + thirdRemainderA * gammaBetaStride));
                    }
                    if constexpr (hasBetaFlag) {
                        LoadRegForDtype(betaInUb, betaRemainder, pregLoop, (r * VL_B32 + thirdRemainderA * gammaBetaStride));
                    }
                    if constexpr (hasGammaFlag && hasBetaFlag) {
                        FusedMulDstAdd(yRemainder, gammaRemainder, betaRemainder, pregLoop);
                    } else {
                        if constexpr (hasGammaFlag) {
                            Mul(yRemainder, yRemainder, gammaRemainder, pregLoop);
                        }
                        if constexpr (hasBetaFlag) {
                            Add(yRemainder, yRemainder, betaRemainder, pregLoop);
                        }
                    }
                    StoreRegForDtype(yOutUb + (firstEnd + b * secondLoopNum + thirdRemainderA) * aStride, yRemainder, pregLoop, (r * VL_B32));
                }
            }
        }
    }

    template <bool hasGammaFlag, bool hasBetaFlag>
    __aicore__ inline void CalculateNormalizeVFNotFullB(
        __local_mem__ float* xSubMeanUb, __local_mem__ U* betaInUb, __local_mem__ U* gammaInUb, __local_mem__ T* yOutUb,
        __local_mem__ float* rstdOutUb, uint16_t currentANum)
    {
        uint32_t reduceNum = tl_->r;
        uint32_t aStride = tl_->rAlign;
        uint32_t gammaBetaStride = tl_->gammaBetaRAlign;
        uint32_t b = tl_->b;
        uint16_t loopCount = (reduceNum + VL_B32 - 1) / VL_B32;
        uint32_t remainderA = currentANum / NUM_TWO * NUM_TWO;
        uint16_t remainderLoop = currentANum - remainderA;
        __local_mem__ float* rstdOutUbPair = rstdOutUb + 1;
        __local_mem__ float* rstdOutUbRemainder = rstdOutUb + remainderA;
        

        __VEC_SCOPE__
        {
            RegTensor<float> beta1;
            RegTensor<float> gamma1;
            RegTensor<float> beta2;
            RegTensor<float> gamma2;

            RegTensor<float> x1;
            RegTensor<float> y1;
            RegTensor<float> rsqrt1;
            RegTensor<float> x2;
            RegTensor<float> y2;
            RegTensor<float> rsqrt2;
            RegTensor<float> xRemainder;
            RegTensor<float> yRemainder;
            RegTensor<float> gammaRemainder;
            RegTensor<float> betaRemainder;
            RegTensor<float> rsqrtRemainder;

            MaskReg pregLoop;

            for (uint16_t a = 0; a < static_cast<uint16_t>(currentANum / static_cast<uint16_t>(NUM_TWO)); a++) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrt1, rstdOutUb + a * NUM_TWO);
                DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrt2, rstdOutUbPair + a * NUM_TWO);
                uint32_t sreg0 = reduceNum;
                for (uint16_t r = 0; r < loopCount; r++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadRegForDtype(xSubMeanUb, x1, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                    LoadRegForDtype(xSubMeanUb + aStride, x2, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                    Mul(y1, x1, rsqrt1, pregLoop);
                    Mul(y2, x2, rsqrt2, pregLoop);
                    if constexpr (hasGammaFlag) {
                        LoadRegForDtype(gammaInUb, gamma1, pregLoop, (r * VL_B32 + (a * NUM_TWO) * gammaBetaStride));
                        LoadRegForDtype(gammaInUb, gamma2, pregLoop, (r * VL_B32 + (a * NUM_TWO + 1) * gammaBetaStride));
                    }
                    if constexpr (hasBetaFlag) {
                        LoadRegForDtype(betaInUb, beta1, pregLoop, (r * VL_B32 + (a * NUM_TWO) * gammaBetaStride));
                        LoadRegForDtype(betaInUb, beta2, pregLoop, (r * VL_B32 + (a * NUM_TWO + 1) * gammaBetaStride));
                    }
                    if constexpr (hasGammaFlag && hasBetaFlag) {
                        FusedMulDstAdd(y1, gamma1, beta1, pregLoop);
                        FusedMulDstAdd(y2, gamma2, beta2, pregLoop);
                    } else {
                        if constexpr (hasGammaFlag) {
                            Mul(y1, y1, gamma1, pregLoop);
                            Mul(y2, y2, gamma2, pregLoop);
                        }
                        if constexpr (hasBetaFlag) {
                            Add(y1, y1, beta1, pregLoop);
                            Add(y2, y2, beta2, pregLoop);
                        }
                    }
                    StoreRegForDtype(yOutUb, y1, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                    StoreRegForDtype(yOutUb + aStride, y2, pregLoop, (r * VL_B32 + a * NUM_TWO * aStride));
                }
            }
            for (uint16_t a = 0; a < remainderLoop; a++) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(rsqrtRemainder, rstdOutUbRemainder);
                uint32_t sreg0 = reduceNum;
                for (uint16_t r = 0; r < loopCount; r++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadRegForDtype(xSubMeanUb + remainderA * aStride, xRemainder, pregLoop, (r * VL_B32));
                    Mul(yRemainder, xRemainder, rsqrtRemainder, pregLoop);
                    if constexpr (hasGammaFlag) {
                        LoadRegForDtype(gammaInUb, gammaRemainder, pregLoop, (r * VL_B32 + remainderA * gammaBetaStride));
                    }
                    if constexpr (hasBetaFlag) {
                        LoadRegForDtype(betaInUb, betaRemainder, pregLoop, (r * VL_B32 + remainderA * gammaBetaStride));
                    }
                    if constexpr (hasGammaFlag && hasBetaFlag) {
                        FusedMulDstAdd(yRemainder, gammaRemainder, betaRemainder, pregLoop);
                    } else {
                        if constexpr (hasGammaFlag) {
                            Mul(yRemainder, yRemainder, gammaRemainder, pregLoop);
                        }
                        if constexpr (hasBetaFlag) {
                            Add(yRemainder, yRemainder, betaRemainder, pregLoop);
                        }
                    }
                    StoreRegForDtype(yOutUb + aStride * remainderA, yRemainder, pregLoop, (r * VL_B32));
                }
            }
        }
    }

    /* global memory address */
    GlobalTensor<T> xGm_;
    GlobalTensor<U> betaGm_;
    GlobalTensor<U> gammaGm_;

    GlobalTensor<T> yGm_;
    GlobalTensor<M> meanGm_;
    GlobalTensor<M> rstdGm_;

    /* variable */
    bool hasGamma_ = true;
    bool hasBeta_ = true;
    int64_t elemNum_ = -1;

    /* ascendc variable */
    TPipe* pipe_ = nullptr;
    const LayerNormV3TilingDataRegBaseNormNotEqualParams* tl_ = nullptr;

    TQue<QuePosition::VECIN, 1> xQueue_;
    TQue<QuePosition::VECIN, 1> gammaBetaQueue_;

    TQue<QuePosition::VECOUT, 1> yQueue_;
    TQue<QuePosition::VECOUT, 1> meanQueue_;
    TQue<QuePosition::VECOUT, 1> rstdQueue_;

    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> rstdTmpBuf_;

    LocalTensor<U> gammaBetaInUb_;
    LocalTensor<float> meanOutUb_;
    LocalTensor<float> rstdOutUb_;
};
} // namespace LayerNormV3

#endif // LAYER_NORM_V3_NORM_NOT_EQUAL_PARAMS_H
