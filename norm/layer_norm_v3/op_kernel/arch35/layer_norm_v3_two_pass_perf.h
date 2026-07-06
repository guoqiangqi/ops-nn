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
 * \file layer_norm_v3_two_pass_perf.h
 * \brief
 */

#ifndef LAYER_NORM_V3_TWO_PASS_PERF_H
#define LAYER_NORM_V3_TWO_PASS_PERF_H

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

template <typename T, typename U, typename M>
class LayerNormV3RegbaseTwoPassPerf {
public:
    __aicore__ inline LayerNormV3RegbaseTwoPassPerf(
        const LayerNormV3TilingDataRegBaseTwoPassPerf* tilingData, TPipe* pipe)
    {
        pipe_ = pipe;
        tl_ = tilingData;
        hasGamma_ = (tilingData->nullptrGamma == 0);
        hasBeta_ = (tilingData->nullptrBeta == 0);
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd)
    {
        // copy in gamma and beta
        gammaGm_.SetGlobalBuffer((__gm__ U*)gamma);
        betaGm_.SetGlobalBuffer((__gm__ U*)beta);
        pipe_->InitBuffer(gammaBetaQueue_, 1, tl_->rAlign * NUM_TWO * sizeof(U));

        int64_t meanBlockOffset = GetBlockIdx() * tl_->aBlockFactor;
        int64_t xBlockOffset = meanBlockOffset * tl_->r;
        xGm_.SetGlobalBuffer((__gm__ T*)x + xBlockOffset);
        yGm_.SetGlobalBuffer((__gm__ T*)y + xBlockOffset);
        meanGm_.SetGlobalBuffer((__gm__ M*)mean + meanBlockOffset);
        rstdGm_.SetGlobalBuffer((__gm__ M*)rstd + meanBlockOffset);

        pipe_->InitBuffer(meanQueue_, DOUBLE_BUFFER, tl_->aUbFactorAlignB32 * sizeof(float));
        pipe_->InitBuffer(rstdQueue_, DOUBLE_BUFFER, tl_->aUbFactorAlignB32 * sizeof(float));

        elemNum_ = tl_->aUbFactor * tl_->rAlign;
        pipe_->InitBuffer(xQueue_, DOUBLE_BUFFER, elemNum_ * sizeof(T));
        pipe_->InitBuffer(yQueue_, DOUBLE_BUFFER, elemNum_ * sizeof(T));
        pipe_->InitBuffer(tmpBuf, elemNum_ * sizeof(float) + NUM_TWO * GetVecLen() * NUM_TWO);
    }

    __aicore__ inline void Process()
    {
        CopyInGammaBeta();
        gammaBetaInUb_ = gammaBetaQueue_.template DeQue<U>();
        int64_t ubLoopNum = GetBlockIdx() == GetBlockNum() - 1 ? tl_->tailBlockUbLoops : tl_->formerBlockUbLoops;
        int64_t tailA =
            GetBlockIdx() == GetBlockNum() - 1 ?
                tl_->a - tl_->aBlockFactor * (GetBlockNum() - 1) - (tl_->tailBlockUbLoops - 1) * tl_->aUbFactor :
                tl_->aBlockFactor - (tl_->formerBlockUbLoops - 1) * tl_->aUbFactor;
        for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoopNum; ubLoopIdx++) {
            int64_t currentA = ubLoopIdx == ubLoopNum - 1 ? tailA : tl_->aUbFactor;
            int64_t aOffset = ubLoopIdx * tl_->aUbFactor;
            int64_t offset = aOffset * tl_->r;
            CopyInX<T>(xQueue_, xGm_, offset, currentA, tl_->r, tl_->rAlign);
            Caculate(currentA);
            CopyOutY<T>(yQueue_, yGm_, offset, currentA, tl_->r);
            CopyOutMeanRstd<M>(meanQueue_, rstdQueue_, meanGm_, rstdGm_, meanOutUb_, rstdOutUb_, aOffset, currentA);
        }

        gammaBetaQueue_.FreeTensor(gammaBetaInUb_);
    }

private:
    __aicore__ inline void CopyInGammaBeta()
    {
        DataCopyPadExtParams<U> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = tl_->r * sizeof(U);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        gammaBetaInUb_ = gammaBetaQueue_.AllocTensor<U>();
        if (hasGamma_) {
            DataCopyPad(gammaBetaInUb_, gammaGm_, copyInParams, dataCopyPadExtParams);
        }
        if (hasBeta_) {
            DataCopyPad(gammaBetaInUb_[tl_->rAlign], betaGm_, copyInParams, dataCopyPadExtParams);
        }
        gammaBetaQueue_.EnQue(gammaBetaInUb_);
    }

    __aicore__ inline void Caculate(int64_t currentANum)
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
        CalculateRstdVF(rstdOutUbAddr, currentANum);

        LocalTensor<T> yOutUb = yQueue_.AllocTensor<T>();
        __local_mem__ U* gammaInUbAddr = (__local_mem__ U*)gammaBetaInUb_.GetPhyAddr();
        __local_mem__ U* betaInUbAddr = (__local_mem__ U*)gammaBetaInUb_.GetPhyAddr() + tl_->rAlign;
        __local_mem__ T* yOutUbAddr = (__local_mem__ T*)yOutUb.GetPhyAddr();
        if (hasGamma_ && hasBeta_) {
            CalculateNormalizeVF<T, U, true, true>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr,
                rstdOutUbAddr, currentANum, tl_->r, tl_->rAlign);
        } else if (!hasGamma_ && hasBeta_) {
            CalculateNormalizeVF<T, U, false, true>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr,
                rstdOutUbAddr, currentANum, tl_->r, tl_->rAlign);
        } else if (hasGamma_ && !hasBeta_) {
            CalculateNormalizeVF<T, U, true, false>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr,
                rstdOutUbAddr, currentANum, tl_->r, tl_->rAlign);
        } else {
            CalculateNormalizeVF<T, U, false, false>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr,
                rstdOutUbAddr, currentANum, tl_->r, tl_->rAlign);
        }
        xQueue_.FreeTensor(xInUb);
        yQueue_.EnQue(yOutUb);
    }

    __aicore__ inline void CalculateRstdVF(__local_mem__ float* rstdOutUb, uint16_t currentANum)
    {
        float epsilonLocal = tl_->epsilon;
        NormCommon::ComputeRstdNewtonRaphson<false>(
            rstdOutUb, rstdOutUb, static_cast<uint32_t>(currentANum), epsilonLocal, 1.0f, VL_B32);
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
    const LayerNormV3TilingDataRegBaseTwoPassPerf* tl_ = nullptr;

    TQue<QuePosition::VECIN, 1> xQueue_;
    TQue<QuePosition::VECIN, 1> gammaBetaQueue_;

    TQue<QuePosition::VECOUT, 1> yQueue_;
    TQue<QuePosition::VECOUT, 1> meanQueue_;
    TQue<QuePosition::VECOUT, 1> rstdQueue_;

    TBuf<TPosition::VECCALC> tmpBuf;

    LocalTensor<U> gammaBetaInUb_;
    LocalTensor<float> meanOutUb_;
    LocalTensor<float> rstdOutUb_;
};
} // namespace LayerNormV3

#endif // LAYER_NORM_V3_TWO_PASS_PERF_H