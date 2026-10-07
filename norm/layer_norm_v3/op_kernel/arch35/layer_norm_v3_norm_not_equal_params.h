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
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::Reduce;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;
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
        int64_t ubLoopNum = GetBlockIdx() == GetBlockNum() - 1 ? tl_->tailBlockUbLoops : tl_->formerBlockUbLoops;
        int64_t tailA = GetBlockIdx() == GetBlockNum() - 1 ?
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
            CopyInX(offset, currentA);
            Caculate(aOffset, currentA);
            CopyOutY(offset, currentA);
            CopyOutMeanRstd(aOffset, currentA);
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
            CopyInX(offset, currentA);
            CaculateWithBOffset(currentA, aOffset);
            CopyOutY(offset, currentA);
            CopyOutMeanRstd(aOffset, currentA);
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

            CopyInX(offset, currentA);
            CaculateWithBOffsetPartial(currentA, aOffset);
            CopyOutY(offset, currentA);
            CopyOutMeanRstd(aOffset, currentA);

            gammaBetaQueue_.FreeTensor(gammaBetaInUb_);
        }
    }

    __aicore__ inline void CopyInGammaBetaNddma()
    {
        gammaBetaInUb_ = gammaBetaQueue_.template AllocTensor<U>();
        int64_t r2 = tl_->r / tl_->r1;
        int64_t r1 = tl_->r1;

        static constexpr AscendC::NdDmaConfig copyConfig = {false, 0, 0, false};
        constexpr int64_t MULTI_COPY_DIM = 2;
        NdDmaLoopInfo<MULTI_COPY_DIM> multiCopyParams;
        multiCopyParams.loopSrcStride[0] = 1;
        multiCopyParams.loopSrcStride[1] = 0;

        multiCopyParams.loopDstStride[0] = 1;
        multiCopyParams.loopDstStride[1] = r2;

        multiCopyParams.loopSize[0] = r2;
        multiCopyParams.loopSize[1] = r1;

        U constValue = 0;
        AscendC::NdDmaParams<U, MULTI_COPY_DIM> copyParams = {multiCopyParams, constValue};

        if (hasGamma_) {
            AscendC::DataCopy<U, MULTI_COPY_DIM, copyConfig>(gammaBetaInUb_, gammaGm_, copyParams);
        }
        if (hasBeta_) {
            AscendC::DataCopy<U, MULTI_COPY_DIM, copyConfig>(gammaBetaInUb_[tl_->rAlign], betaGm_, copyParams);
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
                DataCopyPad(gammaBetaInUb_[betaBase + firstPart * tl_->gammaBetaRAlign], betaGm_, copyParams,
                            padParams);
            }
        }
        gammaBetaQueue_.EnQue(gammaBetaInUb_);
    }

    __aicore__ inline void CopyInX(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T> xInUb = xQueue_.AllocTensor<T>();
        DataCopyPadExtParams<T> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = (tl_->r != tl_->rAlign);
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = currentANum;
        copyInParams.blockLen = tl_->r * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(xInUb, xGm_[offset], copyInParams, dataCopyPadExtParams);
        xQueue_.EnQue(xInUb);
    }

    __aicore__ inline void CopyOutY(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T> yOutUb = yQueue_.template DeQue<T>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = currentANum;
        copyInParams.blockLen = tl_->r * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(yGm_[offset], yOutUb, copyInParams);
        yQueue_.FreeTensor(yOutUb);
    }

    __aicore__ inline void CopyOutMeanRstd(int64_t offset, int64_t currentANum)
    {
        if constexpr (!IsSameType<M, float>::value) {
            __ubuf__ float* meanInAddr = (__ubuf__ float*)meanOutUb_.GetPhyAddr();
            __ubuf__ float* rstdInAddr = (__ubuf__ float*)rstdOutUb_.GetPhyAddr();
            __ubuf__ M* meanOutAddr = (__ubuf__ M*)meanOutUb_.GetPhyAddr();
            __ubuf__ M* rstdOutAddr = (__ubuf__ M*)rstdOutUb_.GetPhyAddr();

            asc_vf_call<LayerNormV3CastMeanRstdVF<M>>(meanInAddr, rstdInAddr, meanOutAddr, rstdOutAddr, currentANum);
            meanQueue_.EnQue(meanOutUb_);
            rstdQueue_.EnQue(rstdOutUb_);
            LocalTensor<M> meanInUb = meanQueue_.template DeQue<M>();
            LocalTensor<M> rstdInUb = rstdQueue_.template DeQue<M>();

            uint32_t castDmaCount = static_cast<uint32_t>(currentANum);
            uint32_t castDmaLoops = static_cast<uint32_t>(castDmaCount / VL_B32);
            if (castDmaLoops > 0) {
                DataCopyExtParams copyInParams;
                copyInParams.blockCount = castDmaLoops;
                copyInParams.blockLen = VL_B32 * sizeof(M);
                copyInParams.srcStride = (VECTOR_REG_WIDTH - VL_B32 * sizeof(M)) / BLOCK_SIZE;
                copyInParams.dstStride = 0;
                DataCopyPad(meanGm_[offset], meanInUb, copyInParams);
                DataCopyPad(rstdGm_[offset], rstdInUb, copyInParams);
            }
            uint32_t tailSize = static_cast<uint32_t>(castDmaCount % VL_B32);
            if (tailSize > 0) {
                DataCopyExtParams copyInParamsTail;
                copyInParamsTail.blockCount = 1;
                copyInParamsTail.blockLen = tailSize * sizeof(M);
                copyInParamsTail.srcStride = 0;
                copyInParamsTail.dstStride = 0;
                DataCopyPad(meanGm_[offset + castDmaLoops * VL_B32], meanInUb[castDmaLoops * VL_B16], copyInParamsTail);
                DataCopyPad(rstdGm_[offset + castDmaLoops * VL_B32], rstdInUb[castDmaLoops * VL_B16], copyInParamsTail);
            }
            meanQueue_.FreeTensor(meanInUb);
            rstdQueue_.FreeTensor(rstdInUb);
        } else {
            meanQueue_.EnQue(meanOutUb_);
            rstdQueue_.EnQue(rstdOutUb_);
            LocalTensor<float> meanInUb = meanQueue_.template DeQue<float>();
            LocalTensor<float> rstdInUb = rstdQueue_.template DeQue<float>();
            DataCopyExtParams copyInParams;
            copyInParams.blockCount = 1;
            copyInParams.blockLen = currentANum * sizeof(float);
            copyInParams.srcStride = 0;
            copyInParams.dstStride = 0;
            DataCopyPad(meanGm_[offset], meanInUb, copyInParams);
            DataCopyPad(rstdGm_[offset], rstdInUb, copyInParams);
            meanQueue_.FreeTensor(meanInUb);
            rstdQueue_.FreeTensor(rstdInUb);
        }
    }

    // for r1 != 1, gamma is broadcast to full R, shared across all rows
    __aicore__ inline void Caculate(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T> xInUb = xQueue_.template DeQue<T>();
        meanOutUb_ = meanQueue_.AllocTensor<float>();
        rstdOutUb_ = rstdQueue_.AllocTensor<float>();
        LocalTensor<float> tmpTensor = tmpBuf.Get<float>();

        __ubuf__ T* xInUbAddr = (__ubuf__ T*)xInUb.GetPhyAddr();
        __ubuf__ float* meanOutUbAddr = (__ubuf__ float*)meanOutUb_.GetPhyAddr();
        __ubuf__ float* rstdOutUbAddr = (__ubuf__ float*)rstdOutUb_.GetPhyAddr();
        __ubuf__ float* xSubMeanUbAddr = (__ubuf__ float*)tmpTensor.GetPhyAddr();
        __ubuf__ float* tmpUbAddr = (__ubuf__ float*)tmpTensor.GetPhyAddr() + elemNum_;

        if (tl_->rAlign <= VL_B32) {
            CalculateMeanVarRLessThanVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum);
        } else if (tl_->rAlign <= VL_B32 + VL_B32) {
            CalculateMeanVarRLessThanTwoVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum);
        } else if (tl_->rAlign <= VL_B32 * VL_B32 * NUM_TWO) {
            CalculateMeanVarRCommon<1>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr, currentANum);
        } else {
            CalculateMeanVarRCommon<NUM_TWO>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr,
                                             currentANum);
        }

        LocalTensor<float> rstdTmpTensor = rstdTmpBuf_.Get<float>();
        __ubuf__ float* rstdTmpUbAddr = (__ubuf__ float*)rstdTmpTensor.GetPhyAddr();
        CalculateRstdVF(rstdOutUbAddr, rstdTmpUbAddr, currentANum);
        __ubuf__ float* rstdForNorm;
        if constexpr (IsOutRstd) {
            rstdForNorm = rstdOutUbAddr;
        } else {
            rstdForNorm = rstdTmpUbAddr;
        }

        LocalTensor<T> yOutUb = yQueue_.AllocTensor<T>();
        __ubuf__ U* gammaInUbAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr();
        __ubuf__ U* betaInUbAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr() + tl_->rAlign;
        __ubuf__ T* yOutUbAddr = (__ubuf__ T*)yOutUb.GetPhyAddr();
        if (hasGamma_ && hasBeta_) {
            CalculateNormalizeVF<true, true>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, rstdForNorm,
                                             currentANum);
        } else if (!hasGamma_ && hasBeta_) {
            CalculateNormalizeVF<false, true>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, rstdForNorm,
                                              currentANum);
        } else if (hasGamma_ && !hasBeta_) {
            CalculateNormalizeVF<true, false>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, rstdForNorm,
                                              currentANum);
        } else {
            CalculateNormalizeVF<false, false>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, rstdForNorm,
                                               currentANum);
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

        __ubuf__ T* xInUbAddr = (__ubuf__ T*)xInUb.GetPhyAddr();
        __ubuf__ float* meanOutUbAddr = (__ubuf__ float*)meanOutUb_.GetPhyAddr();
        __ubuf__ float* rstdOutUbAddr = (__ubuf__ float*)rstdOutUb_.GetPhyAddr();
        __ubuf__ float* xSubMeanUbAddr = (__ubuf__ float*)tmpTensor.GetPhyAddr();
        __ubuf__ float* tmpUbAddr = (__ubuf__ float*)tmpTensor.GetPhyAddr() + elemNum_;

        if (tl_->rAlign <= VL_B32) {
            CalculateMeanVarRLessThanVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum);
        } else if (tl_->rAlign <= VL_B32 + VL_B32) {
            CalculateMeanVarRLessThanTwoVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum);
        } else if (tl_->rAlign <= VL_B32 * VL_B32 * NUM_TWO) {
            CalculateMeanVarRCommon<1>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr, currentANum);
        } else {
            CalculateMeanVarRCommon<NUM_TWO>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr,
                                             currentANum);
        }

        LocalTensor<float> rstdTmpTensor = rstdTmpBuf_.Get<float>();
        __ubuf__ float* rstdTmpUbAddr = (__ubuf__ float*)rstdTmpTensor.GetPhyAddr();
        CalculateRstdVF(rstdOutUbAddr, rstdTmpUbAddr, currentANum);
        __ubuf__ float* rstdForNorm;
        if constexpr (IsOutRstd) {
            rstdForNorm = rstdOutUbAddr;
        } else {
            rstdForNorm = rstdTmpUbAddr;
        }

        LocalTensor<T> yOutUb = yQueue_.AllocTensor<T>();
        __ubuf__ T* yOutUbAddr = (__ubuf__ T*)yOutUb.GetPhyAddr();
        __ubuf__ U* gammaBaseAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr();
        __ubuf__ U* betaBaseAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr() + tl_->b * tl_->rAlign;
        if (hasGamma_ && hasBeta_) {
            CalculateNormalizeVFFullB<true, true>(xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr, rstdForNorm,
                                                  currentANum, aOffset);
        } else if (!hasGamma_ && hasBeta_) {
            CalculateNormalizeVFFullB<false, true>(xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr, rstdForNorm,
                                                   currentANum, aOffset);
        } else if (hasGamma_ && !hasBeta_) {
            CalculateNormalizeVFFullB<true, false>(xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr, rstdForNorm,
                                                   currentANum, aOffset);
        } else {
            CalculateNormalizeVFFullB<false, false>(xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr,
                                                    rstdForNorm, currentANum, aOffset);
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

        __ubuf__ T* xInUbAddr = (__ubuf__ T*)xInUb.GetPhyAddr();
        __ubuf__ float* meanOutUbAddr = (__ubuf__ float*)meanOutUb_.GetPhyAddr();
        __ubuf__ float* rstdOutUbAddr = (__ubuf__ float*)rstdOutUb_.GetPhyAddr();
        __ubuf__ float* xSubMeanUbAddr = (__ubuf__ float*)tmpTensor.GetPhyAddr();
        __ubuf__ float* tmpUbAddr = (__ubuf__ float*)tmpTensor.GetPhyAddr() + elemNum_;

        if (tl_->rAlign <= VL_B32) {
            CalculateMeanVarRLessThanVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum);
        } else if (tl_->rAlign <= VL_B32 + VL_B32) {
            CalculateMeanVarRLessThanTwoVL(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, currentANum);
        } else if (tl_->rAlign <= VL_B32 * VL_B32 * NUM_TWO) {
            CalculateMeanVarRCommon<1>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr, currentANum);
        } else {
            CalculateMeanVarRCommon<NUM_TWO>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr,
                                             currentANum);
        }

        LocalTensor<float> rstdTmpTensor = rstdTmpBuf_.Get<float>();
        __ubuf__ float* rstdTmpUbAddr = (__ubuf__ float*)rstdTmpTensor.GetPhyAddr();
        CalculateRstdVF(rstdOutUbAddr, rstdTmpUbAddr, currentANum);
        __ubuf__ float* rstdForNorm;
        if constexpr (IsOutRstd) {
            rstdForNorm = rstdOutUbAddr;
        } else {
            rstdForNorm = rstdTmpUbAddr;
        }

        LocalTensor<T> yOutUb = yQueue_.AllocTensor<T>();
        __ubuf__ T* yOutUbAddr = (__ubuf__ T*)yOutUb.GetPhyAddr();
        __ubuf__ U* gammaBaseAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr();
        __ubuf__ U* betaBaseAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr() + tl_->rAxisCount * tl_->rAlign;
        if (hasGamma_ && hasBeta_) {
            CalculateNormalizeVFNotFullB<true, true>(xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr,
                                                     rstdForNorm, currentANum);
        } else if (!hasGamma_ && hasBeta_) {
            CalculateNormalizeVFNotFullB<false, true>(xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr,
                                                      rstdForNorm, currentANum);
        } else if (hasGamma_ && !hasBeta_) {
            CalculateNormalizeVFNotFullB<true, false>(xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr,
                                                      rstdForNorm, currentANum);
        } else {
            CalculateNormalizeVFNotFullB<false, false>(xSubMeanUbAddr, betaBaseAddr, gammaBaseAddr, yOutUbAddr,
                                                       rstdForNorm, currentANum);
        }
        xQueue_.FreeTensor(xInUb);
        yQueue_.EnQue(yOutUb);
    }

    __aicore__ inline void CalculateMeanVarRLessThanVL(__ubuf__ T* xInUb, __ubuf__ float* meanInUb,
                                                       __ubuf__ float* rstdInUb, __ubuf__ float* xSubMeanUb,
                                                       uint16_t currentANum)
    {
        uint32_t reduceNum = static_cast<uint32_t>(tl_->r);
        float n = static_cast<float>(1.0) / static_cast<float>(tl_->powerOfTwoForR);
        float nCorrectionFactor = static_cast<float>(tl_->powerOfTwoForR) / static_cast<float>(reduceNum);
        uint32_t aStride = tl_->rAlign;
        asc_vf_call<LayerNormV3CalculateMeanVarRLessThanVLVF<T>>(xInUb, meanInUb, rstdInUb, xSubMeanUb, currentANum,
                                                                 reduceNum, n, nCorrectionFactor, aStride);
    }
    __aicore__ inline void CalculateMeanVarRLessThanTwoVL(__ubuf__ T* xInUb, __ubuf__ float* meanInUb,
                                                          __ubuf__ float* rstdInUb, __ubuf__ float* xSubMeanUb,
                                                          uint16_t currentANum)
    {
        uint32_t reduceNum = static_cast<uint32_t>(tl_->r);
        float n = static_cast<float>(1.0) / static_cast<float>(tl_->powerOfTwoForR);
        float nCorrectionFactor = static_cast<float>(tl_->powerOfTwoForR) / static_cast<float>(reduceNum);
        uint32_t aStride = tl_->rAlign;
        asc_vf_call<LayerNormV3CalculateMeanVarRLessThanTwoVLVF<T>>(xInUb, meanInUb, rstdInUb, xSubMeanUb, currentANum,
                                                                    reduceNum, n, nCorrectionFactor, aStride);
    }
    template <int32_t LAST_LOOP_NUMS>
    __aicore__ inline void CalculateMeanVarRCommon(__ubuf__ T* xInUb, __ubuf__ float* meanInUb,
                                                   __ubuf__ float* rstdInUb, __ubuf__ float* xSubMeanUb,
                                                   __ubuf__ float* tmpUb, uint16_t currentANum)
    {
        uint32_t reduceNum = static_cast<uint32_t>(tl_->r);
        float n = static_cast<float>(1.0) / static_cast<float>(tl_->powerOfTwoForR);
        float nCorrectionFactor = static_cast<float>(tl_->powerOfTwoForR) / static_cast<float>(reduceNum);
        uint32_t aStride = tl_->rAlign;

        uint32_t binaryAddQuotient = tl_->powerOfTwoForR >= tl_->r ? tl_->powerOfTwoForR / NUM_TWO :
                                                                     tl_->powerOfTwoForR;
        uint16_t binaryAddQuotientLoop = (binaryAddQuotient + VL_B32 - 1) / VL_B32;

        uint32_t lastBinaryAddNum = binaryAddQuotient / VL_B32;
        uint32_t lastBinaryAddNumTmp = lastBinaryAddNum;
        uint32_t lastBinaryAddNumAlign = (binaryAddQuotient / VL_B32 + BLK_B32 - 1) / BLK_B32 * BLK_B32;

        uint32_t binaryAddRemainder = reduceNum - binaryAddQuotient;
        uint16_t binaryAddRemainderCeilLoop = (binaryAddRemainder + VL_B32 - 1) / VL_B32;
        uint16_t binaryAddRemainderFloorLoop = binaryAddRemainder / VL_B32;

        asc_vf_call<LayerNormV3CalculateMeanVarRCommonVF<T, LAST_LOOP_NUMS>>(
            xInUb, meanInUb, rstdInUb, xSubMeanUb, tmpUb, currentANum, reduceNum, n, nCorrectionFactor, aStride,
            binaryAddQuotient, binaryAddQuotientLoop, lastBinaryAddNum, lastBinaryAddNumTmp, lastBinaryAddNumAlign,
            binaryAddRemainder, binaryAddRemainderCeilLoop, binaryAddRemainderFloorLoop);
    }

    __aicore__ inline void CalculateRstdVF(__ubuf__ float* rstdOutUb, __ubuf__ float* tmpUb, uint16_t currentANum)
    {
        float epsilonLocal = tl_->epsilon;
        asc_vf_call<LayerNormV3NormNotEqualCalculateRstdVF<IsOutRstd>>(rstdOutUb, tmpUb, currentANum, epsilonLocal);
    }

    template <bool hasGammaFlag, bool hasBetaFlag>
    __aicore__ inline void CalculateNormalizeVF(__ubuf__ float* xSubMeanUb, __ubuf__ U* betaInUb, __ubuf__ U* gammaInUb,
                                                __ubuf__ T* yOutUb, __ubuf__ float* rstdOutUb, uint16_t currentANum)
    {
        uint32_t reduceNum = tl_->r;
        uint32_t aStride = tl_->rAlign;
        asc_vf_call<LayerNormV3CalculateNormalizeVF<T, U, hasGammaFlag, hasBetaFlag>>(
            xSubMeanUb, betaInUb, gammaInUb, yOutUb, rstdOutUb, currentANum, reduceNum, aStride);
    }

    template <bool hasGammaFlag, bool hasBetaFlag>
    __aicore__ inline void CalculateNormalizeVFFullB(__ubuf__ float* xSubMeanUb, __ubuf__ U* betaInUb,
                                                     __ubuf__ U* gammaInUb, __ubuf__ T* yOutUb,
                                                     __ubuf__ float* rstdOutUb, uint16_t currentANum, int64_t aOffset)
    {
        uint32_t reduceNum = tl_->r;
        uint32_t aStride = tl_->rAlign;
        uint32_t gammaBetaStride = tl_->gammaBetaRAlign;
        uint32_t b = tl_->b;

        uint32_t baseOffset = GetBlockIdx() * tl_->blockFactor + aOffset;

        asc_vf_call<LayerNormV3CalculateNormalizeVFFullBVF<T, U, hasGammaFlag, hasBetaFlag>>(
            xSubMeanUb, betaInUb, gammaInUb, yOutUb, rstdOutUb, currentANum, aOffset, reduceNum, aStride,
            gammaBetaStride, b, baseOffset);
    }

    template <bool hasGammaFlag, bool hasBetaFlag>
    __aicore__ inline void CalculateNormalizeVFNotFullB(__ubuf__ float* xSubMeanUb, __ubuf__ U* betaInUb,
                                                        __ubuf__ U* gammaInUb, __ubuf__ T* yOutUb,
                                                        __ubuf__ float* rstdOutUb, uint16_t currentANum)
    {
        uint32_t reduceNum = tl_->r;
        uint32_t aStride = tl_->rAlign;
        uint32_t gammaBetaStride = tl_->gammaBetaRAlign;
        uint32_t b = tl_->b;
        asc_vf_call<LayerNormV3CalculateNormalizeVFNotFullBVF<T, U, hasGammaFlag, hasBetaFlag>>(
            xSubMeanUb, betaInUb, gammaInUb, yOutUb, rstdOutUb, currentANum, reduceNum, aStride, gammaBetaStride);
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
