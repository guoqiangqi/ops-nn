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
using AscendC::Reg::Add;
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

template <typename T, typename U, typename M>
class LayerNormV3RegbaseTwoPassPerf {
public:
    __aicore__ inline LayerNormV3RegbaseTwoPassPerf(const LayerNormV3TilingDataRegBaseTwoPassPerf* tilingData,
                                                    TPipe* pipe)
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
        int64_t tailA = GetBlockIdx() == GetBlockNum() - 1 ?
                            tl_->a - tl_->aBlockFactor * (GetBlockNum() - 1) -
                                (tl_->tailBlockUbLoops - 1) * tl_->aUbFactor :
                            tl_->aBlockFactor - (tl_->formerBlockUbLoops - 1) * tl_->aUbFactor;
        for (int64_t ubLoopIdx = 0; ubLoopIdx < ubLoopNum; ubLoopIdx++) {
            int64_t currentA = ubLoopIdx == ubLoopNum - 1 ? tailA : tl_->aUbFactor;
            int64_t aOffset = ubLoopIdx * tl_->aUbFactor;
            int64_t offset = aOffset * tl_->r;
            CopyInX(offset, currentA);
            Caculate(currentA);
            CopyOutY(offset, currentA);
            CopyOutMeanRstd(aOffset, currentA);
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

    __aicore__ inline void Caculate(int64_t currentANum)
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
            uint32_t reduceNum = static_cast<uint32_t>(tl_->r);
            float n = static_cast<float>(1.0) / static_cast<float>(tl_->powerOfTwoForR);
            float nCorrectionFactor = static_cast<float>(tl_->powerOfTwoForR) / static_cast<float>(reduceNum);
            uint32_t aStride = tl_->rAlign;
            asc_vf_call<LayerNormV3CalculateMeanVarRLessThanVLVF<T>>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr,
                                                                     xSubMeanUbAddr, currentANum, reduceNum, n,
                                                                     nCorrectionFactor, aStride);
        } else if (tl_->rAlign <= VL_B32 + VL_B32) {
            uint32_t reduceNum = static_cast<uint32_t>(tl_->r);
            float n = static_cast<float>(1.0) / static_cast<float>(tl_->powerOfTwoForR);
            float nCorrectionFactor = static_cast<float>(tl_->powerOfTwoForR) / static_cast<float>(reduceNum);
            uint32_t aStride = tl_->rAlign;
            asc_vf_call<LayerNormV3CalculateMeanVarRLessThanTwoVLVF<T>>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr,
                                                                        xSubMeanUbAddr, currentANum, reduceNum, n,
                                                                        nCorrectionFactor, aStride);
        } else if (tl_->rAlign <= VL_B32 * VL_B32 * NUM_TWO) {
            CalculateMeanVarRCommon<1>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr, currentANum);
        } else {
            CalculateMeanVarRCommon<NUM_TWO>(xInUbAddr, meanOutUbAddr, rstdOutUbAddr, xSubMeanUbAddr, tmpUbAddr,
                                             currentANum);
        }
        CalculateRstdVF(rstdOutUbAddr, currentANum);

        LocalTensor<T> yOutUb = yQueue_.AllocTensor<T>();
        __ubuf__ U* gammaInUbAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr();
        __ubuf__ U* betaInUbAddr = (__ubuf__ U*)gammaBetaInUb_.GetPhyAddr() + tl_->rAlign;
        __ubuf__ T* yOutUbAddr = (__ubuf__ T*)yOutUb.GetPhyAddr();
        if (hasGamma_ && hasBeta_) {
            CalculateNormalizeVF<true, true>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, rstdOutUbAddr,
                                             currentANum);
        } else if (!hasGamma_ && hasBeta_) {
            CalculateNormalizeVF<false, true>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, rstdOutUbAddr,
                                              currentANum);
        } else if (hasGamma_ && !hasBeta_) {
            CalculateNormalizeVF<true, false>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, rstdOutUbAddr,
                                              currentANum);
        } else {
            CalculateNormalizeVF<false, false>(xSubMeanUbAddr, betaInUbAddr, gammaInUbAddr, yOutUbAddr, rstdOutUbAddr,
                                               currentANum);
        }
        xQueue_.FreeTensor(xInUb);
        yQueue_.EnQue(yOutUb);
    }

    template <int32_t LAST_LOOP_NUMS>
    static __simd_vf__ inline void LayerNormV3TwoPassMeanRCommonVF(
        float n, float nCorrectionFactor, uint32_t aStride, uint32_t binaryAddQuotient, uint16_t binaryAddQuotientLoop,
        uint32_t lastBinaryAddNum, uint32_t lastBinaryAddNumAlign, uint32_t binaryAddRemainder,
        uint16_t binaryAddRemainderCeilLoop, uint16_t binaryAddRemainderFloorLoop, __ubuf__ T* xInUb,
        __ubuf__ float* meanInUb, __ubuf__ float* tmpUb, uint16_t currentANum)
    {
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> meanSum;
        RegTensor<float> mean;

        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        for (uint16_t a = 0; a < currentANum; a++) {
            uint32_t sregRemainder = binaryAddRemainder;
            for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
                    xInUb, x1, pregFull, AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride))
                    NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
                        xInUb + binaryAddQuotient, x2, pregFull, AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride))
                        Muls(x1, x1, n, pregFull);
                Muls(x2, x2, n, pregFull);
                Add(meanSum, x1, x2, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + r), mean, pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop);
                 r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
                    xInUb + binaryAddRemainderFloorLoop * VL_B32, x1, pregFull,
                    AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride))
                    NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
                        xInUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, x2, pregLoop,
                        AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride)) Muls(x1, x1, n, pregFull);
                Muls(x2, x2, n, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(x1, x1, x2, pregLoop);
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, x1, pregFull);
#else
                Add(meanSum, x1, x2, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, meanSum, pregFull);
#endif
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), mean,
                    pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop); r++) {
                NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
                    xInUb + binaryAddRemainderCeilLoop * VL_B32, x1, pregFull,
                    AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride)) Muls(x1, x1, n, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, x1, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r), mean,
                    pregOne);
            }
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        if constexpr (LAST_LOOP_NUMS == 1) {
            MaskReg pregLast = UpdateMask<float>(lastBinaryAddNum);
            for (uint16_t a = 0; a < currentANum; a++) {
                LoadAlign(x1, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign));
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, x1, pregLast);
                Muls(mean, mean, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);
            }
        } else if constexpr (LAST_LOOP_NUMS == 2) {
            uint32_t lastTailNum = lastBinaryAddNum - VL_B32;
            MaskReg pregLast = UpdateMask<float>(lastTailNum);
            RegTensor<float> shlReg;
            for (uint16_t a = 0; a < currentANum; a++) {
                LoadAlign(x1, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign));
                LoadAlign(x2, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + VL_B32));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(x1, x1, x2, pregLast);
#else
                ShiftLefts((RegTensor<uint32_t>&)shlReg, (RegTensor<uint32_t>&)x2, static_cast<int16_t>(0), pregLast);
                Add(x1, x1, shlReg, pregFull);
#endif
                Reduce<AscendC::Reg::ReduceType::SUM>(mean, x1, pregFull);
                Muls(mean, mean, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanInUb + a, mean, pregOne);
            }
        }
    }

    template <int32_t LAST_LOOP_NUMS>
    static __simd_vf__ inline void LayerNormV3TwoPassVarRCommonVF(
        float n, float nCorrectionFactor, uint32_t aStride, uint32_t binaryAddQuotient, uint16_t binaryAddQuotientLoop,
        uint32_t lastBinaryAddNum, uint32_t lastBinaryAddNumTmp, uint32_t lastBinaryAddNumAlign,
        uint32_t binaryAddRemainder, uint16_t binaryAddRemainderCeilLoop, uint16_t binaryAddRemainderFloorLoop,
        __ubuf__ T* xInUb, __ubuf__ float* meanInUb, __ubuf__ float* rstdInUb, __ubuf__ float* xSubMeanUb,
        __ubuf__ float* tmpUb, uint16_t currentANum)
    {
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> mean;
        RegTensor<float> xMeanSub1;
        RegTensor<float> xMeanSub2;
        RegTensor<float> square1;
        RegTensor<float> square2;
        RegTensor<float> varSum;
        RegTensor<float> var;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        for (uint16_t a = 0; a < currentANum; a++) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, meanInUb + a);
            uint32_t sregRemainder = binaryAddRemainder;
            for (uint16_t r = 0; r < binaryAddRemainderFloorLoop; r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
                    xInUb, x1, pregFull, AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride))
                    NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
                        xInUb + binaryAddQuotient, x2, pregFull, AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride))
                        Sub(xMeanSub1, x1, mean, pregFull);
                Sub(xMeanSub2, x2, mean, pregFull);
                NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(
                    xSubMeanUb, xMeanSub1, pregFull, AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride))
                    NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(
                        xSubMeanUb + binaryAddQuotient, xMeanSub2, pregFull,
                        AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride))
                        Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Mul(square2, xMeanSub2, xMeanSub2, pregFull);
                Muls(square1, square1, n, pregFull);
                Muls(square2, square2, n, pregFull);
                Add(varSum, square1, square2, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(var, varSum, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + r), var, pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddRemainderCeilLoop - binaryAddRemainderFloorLoop);
                 r++) {
                pregLoop = UpdateMask<float>(sregRemainder);
                NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
                    xInUb + binaryAddRemainderFloorLoop * VL_B32, x1, pregFull,
                    AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride))
                    NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
                        xInUb + binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, x2, pregLoop,
                        AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride)) Sub(xMeanSub1, x1, mean, pregFull);
                Sub(xMeanSub2, x2, mean, pregLoop);
                NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(
                    xSubMeanUb + binaryAddRemainderFloorLoop * VL_B32, xMeanSub1, pregFull,
                    AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride))
                    NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(
                        xSubMeanUb + +binaryAddRemainderFloorLoop * VL_B32 + binaryAddQuotient, xMeanSub2, pregLoop,
                        AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride))
                        Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Mul(square2, xMeanSub2, xMeanSub2, pregLoop);
                Muls(square1, square1, n, pregFull);
                Muls(square2, square2, n, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(square1, square1, square2, pregLoop);
                Reduce<AscendC::Reg::ReduceType::SUM>(var, square1, pregFull);
#else
                Add(varSum, square1, square2, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(var, varSum, pregFull);
#endif
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderFloorLoop), var,
                    pregOne);
            }
            for (uint16_t r = 0; r < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderCeilLoop); r++) {
                NormCommonRegbase::LoadRegForDtypeAddrRegCallee<T>(
                    xInUb + binaryAddRemainderCeilLoop * VL_B32, x1, pregFull,
                    AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride)) Sub(xMeanSub1, x1, mean, pregFull);
                NormCommonRegbase::StoreRegForDtypeAddrRegCallee<T>(
                    xSubMeanUb + binaryAddRemainderCeilLoop * VL_B32, xMeanSub1, pregFull,
                    AscendC::Reg::CreateAddrReg<T>(r, VL_B32, a, aStride)) Mul(square1, xMeanSub1, xMeanSub1, pregFull);
                Muls(square1, square1, n, pregFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(var, square1, pregFull);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + binaryAddRemainderCeilLoop + r), var,
                    pregOne);
            }
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        if constexpr (LAST_LOOP_NUMS == 1) {
            MaskReg pregLast = UpdateMask<float>(lastBinaryAddNumTmp);
            for (uint16_t a = 0; a < currentANum; a++) {
                LoadAlign(x1, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign));
                Reduce<AscendC::Reg::ReduceType::SUM>(var, x1, pregLast);
                Muls(var, var, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
            }
        } else if constexpr (LAST_LOOP_NUMS == 2) {
            uint32_t lastTailNum = lastBinaryAddNum - VL_B32;
            MaskReg pregLast = UpdateMask<float>(lastTailNum);
            RegTensor<float> shlReg;
            for (uint16_t a = 0; a < currentANum; a++) {
                LoadAlign(x1, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign));
                LoadAlign(x2, tmpUb + static_cast<uint32_t>(a * lastBinaryAddNumAlign + VL_B32));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(x1, x1, x2, pregLast);
#else
                ShiftLefts((RegTensor<uint32_t>&)shlReg, (RegTensor<uint32_t>&)x2, static_cast<int16_t>(0), pregLast);
                Add(x1, x1, shlReg, pregFull);
#endif
                Reduce<AscendC::Reg::ReduceType::SUM>(var, x1, pregFull);
                Muls(var, var, nCorrectionFactor, pregOne);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdInUb + a, var, pregOne);
            }
        }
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

        asc_vf_call<LayerNormV3TwoPassMeanRCommonVF<LAST_LOOP_NUMS>>(
            n, nCorrectionFactor, aStride, binaryAddQuotient, binaryAddQuotientLoop, lastBinaryAddNum,
            lastBinaryAddNumAlign, binaryAddRemainder, binaryAddRemainderCeilLoop, binaryAddRemainderFloorLoop, xInUb,
            meanInUb, tmpUb, currentANum);
        asc_vf_call<LayerNormV3TwoPassVarRCommonVF<LAST_LOOP_NUMS>>(
            n, nCorrectionFactor, aStride, binaryAddQuotient, binaryAddQuotientLoop, lastBinaryAddNum,
            lastBinaryAddNumTmp, lastBinaryAddNumAlign, binaryAddRemainder, binaryAddRemainderCeilLoop,
            binaryAddRemainderFloorLoop, xInUb, meanInUb, rstdInUb, xSubMeanUb, tmpUb, currentANum);
    }

    __aicore__ inline void CalculateRstdVF(__ubuf__ float* rstdOutUb, uint16_t currentANum)
    {
        float epsilonLocal = tl_->epsilon;
        NormCommonRegbase::ComputeRstdNewtonRaphson<false>(rstdOutUb, rstdOutUb, static_cast<uint32_t>(currentANum),
                                                           epsilonLocal, 1.0f, VL_B32);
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

    __aicore__ inline void CopyOutMeanRstd(int64_t offset, int64_t currentANum)
    {
        if constexpr (!IsSameType<M, float>::value) {
            // float to bfloat16 or float16, input continue and output each repeat have only half value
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
            // tail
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
