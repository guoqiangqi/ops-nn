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
 * \file layer_norm_v3_no_reduce.h
 * \brief
 */

#ifndef LAYER_NORM_V3_NO_REDUCE_H
#define LAYER_NORM_V3_NO_REDUCE_H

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
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;
using NormCommon::NormCommonRegbase::LoadRegForDtype;
using NormCommon::NormCommonRegbase::StoreRegForDtype;
template <typename T, typename M>
__simd_vf__ inline void LayerNormV3NoReduceCalculateMeanVarVF(__ubuf__ T* xInUb, __ubuf__ M* meanInUb,
                                                              __ubuf__ float* tmpUb, uint64_t currentANum)
{
    uint16_t aLoop = static_cast<uint16_t>((currentANum + VL_B32 - 1) / VL_B32);
    uint32_t sreg = static_cast<uint32_t>(currentANum);
    RegTensor<float> xReg;
    RegTensor<float> subReg;
    RegTensor<float> varReg;
    for (uint16_t a = 0; a < aLoop; a++) {
        MaskReg pregLoop = UpdateMask<float>(sreg);
        NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(xInUb, xReg, pregLoop,
                                                           AscendC::Reg::CreateAddrReg<T>(a, VL_B32))
            NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(
                meanInUb, xReg, pregLoop, AscendC::Reg::CreateAddrReg<T>(a, VL_B32)) Sub(subReg, xReg, xReg, pregLoop);
        Mul(varReg, subReg, subReg, pregLoop);
        NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(tmpUb, varReg, pregLoop,
                                                            AscendC::Reg::CreateAddrReg<T>(a, VL_B32))
    }
}
template <typename M, bool IS_OUT_RSTD>
__simd_vf__ inline void LayerNormV3NoReduceCalculateRstdVF(__ubuf__ M* rstdOutUb, __ubuf__ float* tmpUb,
                                                           int64_t currentANum, float epsilon)
{
    uint16_t aLoop = static_cast<uint16_t>((currentANum + VL_B32 - 1) / VL_B32);
    uint32_t sreg = static_cast<uint32_t>(currentANum);
    RegTensor<float> varReg;
    RegTensor<float> rstdReg;
    MaskReg pregLoop = UpdateMask<float>(sreg);
    for (uint16_t a = 0; a < aLoop; a++) {
        NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
            tmpUb, varReg, pregLoop, AscendC::Reg::CreateAddrReg<T>(a, VL_B32)) if constexpr (!IS_OUT_RSTD){
            NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(
                rstdOutUb, varReg, pregLoop, AscendC::Reg::CreateAddrReg<T>(a, VL_B32))} AscendC::Reg::MaskReg
            pregRstdAll1 = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        NormCommon::ComputeRstdNewtonRaphsonRegCallee(varReg, rstdReg, pregRstdAll1, epsilon);
        if constexpr (IS_OUT_RSTD) {
            NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(rstdOutUb, rstdReg, pregLoop,
                                                                AscendC::Reg::CreateAddrReg<T>(a, VL_B32))
        }
        NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(tmpUb, rstdReg, pregLoop,
                                                            AscendC::Reg::CreateAddrReg<T>(a, VL_B32))
    }
}
template <typename T, typename U, bool HAS_GAMMA_FLAG, bool HAS_BETA_FLAG>
__simd_vf__ inline void LayerNormV3NoReduceCalculateYVF(__ubuf__ T* xInUb, __ubuf__ U* betaInUb, __ubuf__ U* gammaInUb,
                                                        __ubuf__ T* yOutUb, __ubuf__ float* tmpUb, int64_t currentANum)
{
    uint16_t aLoop = static_cast<uint16_t>((currentANum + VL_B32 - 1) / VL_B32);
    uint32_t sreg = static_cast<uint32_t>(currentANum);
    RegTensor<float> xReg;
    RegTensor<float> yReg;
    RegTensor<float> rstdReg;
    RegTensor<float> gammaReg;
    RegTensor<float> betaReg;
    RegTensor<float> subReg;
    MaskReg pregMask = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    if constexpr (HAS_GAMMA_FLAG) {
        LoadsTensorForDtypeT<U>(gammaInUb, gammaReg, pregMask, 1);
    }
    if constexpr (HAS_BETA_FLAG) {
        LoadsTensorForDtypeT<U>(betaInUb, betaReg, pregMask, 1);
    }
    MaskReg pregLoop = UpdateMask<float>(sreg);
    for (uint16_t a = 0; a < aLoop; a++) {
        NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
            xInUb, xReg, pregLoop, AscendC::Reg::CreateAddrReg<T>(a, VL_B32)) Sub(subReg, xReg, xReg, pregLoop);
        NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
            tmpUb, rstdReg, pregLoop, AscendC::Reg::CreateAddrReg<T>(a, VL_B32)) Mul(yReg, subReg, rstdReg, pregLoop);
        if constexpr (HAS_GAMMA_FLAG && HAS_BETA_FLAG) {
            MulDstAdd(yReg, gammaReg, betaReg, pregLoop);
        } else {
            if constexpr (HAS_GAMMA_FLAG) {
                Mul(yReg, yReg, gammaReg, pregLoop);
            }
            if constexpr (HAS_BETA_FLAG) {
                Add(yReg, yReg, betaReg, pregLoop);
            }
        }
        NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(yOutUb, yReg, pregLoop,
                                                            AscendC::Reg::CreateAddrReg<T>(a, VL_B32))
    }
}

template <typename T, typename U, typename M, bool IsOutRstd>
class LayerNormV3RegbaseNoReduce {
public:
    __aicore__ inline LayerNormV3RegbaseNoReduce(const LayerNormV3TilingDataRegBaseNoReduce* tilingData, TPipe* pipe)
    {
        pipe_ = pipe;
        tl_ = tilingData;
        hasGamma_ = (tilingData->nullptrGamma == 0);
        hasBeta_ = (tilingData->nullptrBeta == 0);
    }
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd)
    {
        elemNum_ = tl_->aUbFactor;
        pipe_->InitBuffer(xQueue_, DOUBLE_BUFFER, elemNum_ * sizeof(T));
        pipe_->InitBuffer(yQueue_, DOUBLE_BUFFER, elemNum_ * sizeof(T));
        pipe_->InitBuffer(gammaBetaQueue_, 1, NUM_TWO * BLOCK_SIZE);
        pipe_->InitBuffer(meanQueue_, DOUBLE_BUFFER, elemNum_ * sizeof(M));
        pipe_->InitBuffer(rstdQueue_, DOUBLE_BUFFER, elemNum_ * sizeof(M));
        pipe_->InitBuffer(tmpBuf, elemNum_ * sizeof(float));

        gammaGm_.SetGlobalBuffer((__gm__ U*)gamma);
        betaGm_.SetGlobalBuffer((__gm__ U*)beta);
        int64_t meanBlockOffset = GetBlockIdx() * tl_->aBlockFactor;
        int64_t xBlockOffset = meanBlockOffset;
        xGm_.SetGlobalBuffer((__gm__ T*)x + xBlockOffset);
        yGm_.SetGlobalBuffer((__gm__ T*)y + xBlockOffset);
        meanGm_.SetGlobalBuffer((__gm__ M*)mean + meanBlockOffset);
        rstdGm_.SetGlobalBuffer((__gm__ M*)rstd + meanBlockOffset);
    }
    __aicore__ inline void Process()
    {
        CopyInGammaBeta();
        gammaBetaInUb_ = gammaBetaQueue_.template DeQue<U>();
        int64_t ubLoopNum = GetBlockIdx() == GetBlockNum() - 1 ? tl_->tailBlockUbLoops : tl_->formerBlockUbLoops;
        int64_t tailA = GetBlockIdx() == GetBlockNum() - 1 ?
                            tl_->a - tl_->aBlockFactor * (GetBlockNum() - 1) -
                                (tl_->tailBlockUbLoops - 1) * tl_->aUbFactor :
                            tl_->aBlockFactor - (tl_->formerBlockUbLoops - 1) * tl_->aUbFactor;
        // ub循环
        for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoopNum; ubLoopIdx++) {
            int64_t currentA = ubLoopIdx == ubLoopNum - 1 ? tailA : tl_->aUbFactor;
            int64_t offset = ubLoopIdx * tl_->aUbFactor;
            CopyInX(offset, currentA);
            Calculate(currentA);
            CopyOutY(offset, currentA);
            CopyOutMeanRstd(offset, currentA);
        }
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
        copyInParams.blockLen = sizeof(U);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        gammaBetaInUb_ = gammaBetaQueue_.AllocTensor<U>();
        if (hasGamma_) {
            DataCopyPad(gammaBetaInUb_, gammaGm_, copyInParams, dataCopyPadExtParams);
        }
        if (hasBeta_) {
            DataCopyPad(gammaBetaInUb_[BLOCK_SIZE / sizeof(U)], betaGm_, copyInParams, dataCopyPadExtParams);
        }
        gammaBetaQueue_.EnQue(gammaBetaInUb_);
    }

    __aicore__ inline void CopyInX(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T> xInUb = xQueue_.AllocTensor<T>();
        DataCopyPadExtParams<T> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(xInUb, xGm_[offset], copyInParams, dataCopyPadExtParams);
        xQueue_.EnQue(xInUb);
    }
    __aicore__ inline void Calculate(int64_t currentANum)
    {
        LocalTensor<T> xInUb = xQueue_.template DeQue<T>();
        meanOutUb_ = meanQueue_.AllocTensor<M>();
        rstdOutUb_ = rstdQueue_.AllocTensor<M>();
        LocalTensor<float> tmpTensor = tmpBuf.Get<float>();

        __ubuf__ T* xInUbAddr = (__ubuf__ T*)xInUb.GetPhyAddr();
        __ubuf__ M* meanOutUbAddr = (__ubuf__ M*)meanOutUb_.GetPhyAddr();
        __ubuf__ M* rstdOutUbAddr = (__ubuf__ M*)rstdOutUb_.GetPhyAddr();
        __ubuf__ float* tmpUbAddr = (__ubuf__ float*)tmpTensor.GetPhyAddr();
        asc_vf_call<LayerNormV3NoReduceCalculateMeanVarVF<T, M>>(xInUbAddr, meanOutUbAddr, tmpUbAddr, currentANum);
        float epsilon = tl_->epsilon;
        asc_vf_call<LayerNormV3NoReduceCalculateRstdVF<M, IsOutRstd>>(rstdOutUbAddr, tmpUbAddr, currentANum, epsilon);

        LocalTensor<T> yOutUb = yQueue_.AllocTensor<T>();
        __ubuf__ U* gammaInUbAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr();
        __ubuf__ U* betaInUbAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr() + BLOCK_SIZE / sizeof(U);
        __ubuf__ T* yOutUbAddr = (__ubuf__ T*)yOutUb.GetPhyAddr();

        if (hasGamma_ && hasBeta_) {
            CalculateY<true, true>(xInUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, tmpUbAddr, currentANum);
        } else if (!hasGamma_ && hasBeta_) {
            CalculateY<false, true>(xInUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, tmpUbAddr, currentANum);
        } else if (hasGamma_ && !hasBeta_) {
            CalculateY<true, false>(xInUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, tmpUbAddr, currentANum);
        } else {
            CalculateY<false, false>(xInUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, tmpUbAddr, currentANum);
        }
        xQueue_.FreeTensor(xInUb);
        yQueue_.EnQue(yOutUb);
    }

    __aicore__ inline void CopyOutMeanRstd(int64_t offset, int64_t currentANum)
    {
        meanQueue_.EnQue(meanOutUb_);
        rstdQueue_.EnQue(rstdOutUb_);
        LocalTensor<M> meanInUb = meanQueue_.template DeQue<M>();
        LocalTensor<M> rstdInUb = rstdQueue_.template DeQue<M>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(M);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(meanGm_[offset], meanInUb, copyInParams);
        DataCopyPad(rstdGm_[offset], rstdInUb, copyInParams);
        meanQueue_.FreeTensor(meanInUb);
        rstdQueue_.FreeTensor(rstdInUb);
    }
    template <bool hasGammaFlag, bool hasBetaFlag>
    __aicore__ inline void CalculateY(__ubuf__ T* xInUb, __ubuf__ U* betaInUb, __ubuf__ U* gammaInUb,
                                      __ubuf__ T* yOutUb, __ubuf__ float* tmpUb, int64_t currentANum)
    {
        asc_vf_call<LayerNormV3NoReduceCalculateYVF<T, U, hasGammaFlag, hasBetaFlag>>(xInUb, betaInUb, gammaInUb,
                                                                                      yOutUb, tmpUb, currentANum);
    }
    __aicore__ inline void CopyOutY(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T> yOutUb = yQueue_.template DeQue<T>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(yGm_[offset], yOutUb, copyInParams);
        yQueue_.FreeTensor(yOutUb);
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

    const LayerNormV3TilingDataRegBaseNoReduce* tl_ = nullptr;

    TQue<QuePosition::VECIN, 1> xQueue_;
    TQue<QuePosition::VECIN, 1> gammaBetaQueue_;

    TQue<QuePosition::VECOUT, 1> yQueue_;
    TQue<QuePosition::VECOUT, 1> meanQueue_;
    TQue<QuePosition::VECOUT, 1> rstdQueue_;

    TBuf<TPosition::VECCALC> tmpBuf;
    LocalTensor<U> gammaBetaInUb_;
    LocalTensor<M> meanOutUb_;
    LocalTensor<M> rstdOutUb_;
};
} // namespace LayerNormV3

#endif // LAYER_NORM_V3_NO_REDUCE_H
