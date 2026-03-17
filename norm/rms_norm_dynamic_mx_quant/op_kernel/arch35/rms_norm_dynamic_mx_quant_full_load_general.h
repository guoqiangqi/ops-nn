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
 * \file rms_norm_dynamic_mx_quant_full_load_general.h
 * \brief RmsNormDynamicMxQuant full load general template (TilingKey=1000)
 */

#ifndef RMS_NORM_DYNAMIC_MX_QUANT_FULL_LOAD_GENERAL_H
#define RMS_NORM_DYNAMIC_MX_QUANT_FULL_LOAD_GENERAL_H

#include "rms_norm_dynamic_mx_quant_common.h"

namespace RmsNormDynamicMxQuantNs {

using namespace AscendC;
using namespace AscendC::MicroAPI;

template <typename T_X, typename T_GAMMA, typename T_Y>
class KernelRmsNormDynamicMxQuantFullLoadGeneral {
    static constexpr int64_t DOUBLE_BUFFER = 2;
    static constexpr int64_t FP32_UB_BLOCK_ALIGN = 8;

public:
    __aicore__ inline KernelRmsNormDynamicMxQuantFullLoadGeneral(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mxScale, GM_ADDR rstd, GM_ADDR workspace,
        const RmsNormDynamicMxQuantFullLoadGeneralTilingData* tilingData)
    {
        tilingData_ = tilingData;
        blockIdx_ = GetBlockIdx();

#if (__NPU_ARCH__ == 3510)
        // Init中获取原始SPR配置，避免循环内反复获取
        oriOverflowMode_ = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
#endif

        // set gm
        gammaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)gamma);
        if (tilingData_->hasInputBeta) {
            betaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)beta);
        }
        if (tilingData_->hasOutputRstd) {
            rstdGm_.SetGlobalBuffer((__gm__ float*)rstd);
        }

        xGm_.SetGlobalBuffer((__gm__ T_X*)x);
        yGm_.SetGlobalBuffer((__gm__ uint8_t*)y);
        mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale);

        mUbFactor_ = tilingData_->mUbFactor;
        // rms norm
        int64_t gammaAlignedSize = CeilAlign(tilingData_->numN * sizeof(T_GAMMA), UB_BLOCK_SIZE);
        pipe_->InitBuffer(gammaInQueue_, 1, gammaAlignedSize);
        if (tilingData_->hasInputBeta) {
            pipe_->InitBuffer(betaInQueue_, 1, gammaAlignedSize);
        }

        int64_t mUbFactorAlignedSize = CeilAlign(mUbFactor_ * sizeof(float), UB_BLOCK_SIZE);
        pipe_->InitBuffer(rstdOutQueue_, DOUBLE_BUFFER, mUbFactorAlignedSize);
        pipe_->InitBuffer(xReduceSumBuffer_, mUbFactorAlignedSize);

        int64_t xMxBlockAligned =
            CeilAlign(mUbFactor_ * tilingData_->totalNMxBlockAligned, UB_BLOCK_SIZE / sizeof(T_X));
        pipe_->InitBuffer(xInQueue_, DOUBLE_BUFFER, xMxBlockAligned * sizeof(T_X));
        pipe_->InitBuffer(xSquareBuffer_, xMxBlockAligned * sizeof(float));
        // 只需要存储一个 chunk 的 Y 结果 (Mx_BLOCK_NUM_PROC_ONCE * mxBlockSize)
        int64_t yChunkSize =
            CeilAlign(mUbFactor_ * Mx_BLOCK_NUM_PROC_ONCE * tilingData_->mxBlockSize, UB_BLOCK_SIZE / sizeof(T_X));
        pipe_->InitBuffer(yChunkBuffer_, yChunkSize * sizeof(T_X));

        // dynamic mx quant
        int64_t mUbFactorAlignedFour = CeilAlign(mUbFactor_, DIGIT_FOUR);
        int64_t yOutBufSize =
            CeilAlign(mUbFactorAlignedFour * tilingData_->nNumsProcOnce * sizeof(uint8_t), UB_BLOCK_SIZE);
        pipe_->InitBuffer(yOutQueue_, DOUBLE_BUFFER, yOutBufSize);

        int64_t scalePadBufSize = CeilAlign(mUbFactor_ * Mx_BLOCK_NUM_PROC_ONCE * sizeof(T_X), UB_BLOCK_SIZE);

        if (tilingData_->needPadScale) {
            pipe_->InitBuffer(mxScaleOutTmpBuffer_, scalePadBufSize);
        }
        pipe_->InitBuffer(mxScaleOutQueue_, DOUBLE_BUFFER, scalePadBufSize);
        pipe_->InitBuffer(maxExpBuffer_, scalePadBufSize);
        pipe_->InitBuffer(maxhalfScaleBuffer_, scalePadBufSize);

        if (tilingData_->needPadN) {
            int64_t yOutTmpBufSize =
                CeilAlign(mUbFactor_ * tilingData_->nNumsProcOnce * sizeof(uint8_t), UB_BLOCK_SIZE);
            pipe_->InitBuffer(yOutTmpBuffer_, yOutTmpBufSize);
        }

        if constexpr (IsSame<T_Y, fp8_e4m3fn_t>::value) {
            f8Emax_ = FP8_E4M3_MAX_EXP;
            dtypeMax = FP8_E4M3_MAX;
        } else {
            f8Emax_ = FP8_E5M2_MAX_EXP;
            dtypeMax = FP8_E5M2_MAX;
        }

        elementAfterReduce_ = Ops::Base::GetVRegSize() / UB_BLOCK_SIZE;
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= tilingData_->usedCoreNum) {
            return;
        }

        CopyInGammaBeta();

        gammaLocal_ = gammaInQueue_.DeQue<T_GAMMA>();

        if (tilingData_->hasInputBeta) {
            betaLocal_ = betaInQueue_.DeQue<T_GAMMA>();
        }

        int64_t usedTailCores = blockIdx_ < tilingData_->mTailCores ? blockIdx_ : tilingData_->mTailCores;

        int64_t xGmOffset = (blockIdx_ * tilingData_->mPerCore + usedTailCores) * tilingData_->numN;
        int64_t rstdGmOffset = blockIdx_ * tilingData_->mPerCore + usedTailCores;
        int64_t mxScaleGmOffset =
            (blockIdx_ * tilingData_->mPerCore + usedTailCores) * tilingData_->totalNMxBlockNumAlignedTwo;

        int64_t curM = tilingData_->mPerCore;
        curM = blockIdx_ < tilingData_->mTailCores ? (curM + 1) : curM;

        int64_t curMLoop = CeilDiv(curM, mUbFactor_);
        int64_t mUbTail = curM - (curMLoop - 1) * mUbFactor_;

        for (int64_t i = 0; i < curMLoop; i++) {
            int64_t curMUb = (i == (curMLoop - 1)) ? mUbTail : mUbFactor_;
            int64_t xOffset = xGmOffset + i * mUbFactor_ * tilingData_->numN;
            int64_t rstdOffset = rstdGmOffset + i * mUbFactor_;
            int64_t mxScaleOffset = mxScaleGmOffset + i * tilingData_->totalNMxBlockNumAlignedTwo;
            CopyInX(xOffset, curMUb);

            // 融合 RMSNorm 计算和量化
            ComputeRmsNormAndQuant(curMUb, rstdOffset, xOffset, mxScaleOffset);
        }

        gammaInQueue_.FreeTensor(gammaLocal_);
        if (tilingData_->hasInputBeta) {
            betaInQueue_.FreeTensor(betaLocal_);
        }
    }

    __aicore__ inline void CopyInGammaBeta()
    {
        DataCopyPadExtParams<T_GAMMA> padParams;
        padParams.isPad = false;
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = tilingData_->numN * sizeof(T_GAMMA);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        LocalTensor<T_GAMMA> gammaLocal = gammaInQueue_.AllocTensor<T_GAMMA>();
        DataCopyPad(gammaLocal, gammaGm_, copyParams, padParams);
        gammaInQueue_.EnQue(gammaLocal);

        if (tilingData_->hasInputBeta) {
            LocalTensor<T_GAMMA> betaLocal = betaInQueue_.AllocTensor<T_GAMMA>();
            DataCopyPad(betaLocal, betaGm_, copyParams, padParams);
            betaInQueue_.EnQue(betaLocal);
        }
    }

    __aicore__ inline void CopyInX(int64_t offset, int64_t curMUb)
    {
        DataCopyPadExtParams<T_X> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;
        padParams.paddingValue = 0;

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = curMUb * tilingData_->numN * sizeof(T_X);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        LocalTensor<T_X> xLocal = xInQueue_.AllocTensor<T_X>();
        DataCopyPad(xLocal, xGm_[offset], copyParams, padParams);
        xInQueue_.EnQue(xLocal);
    }

    __aicore__ inline void ComputeRmsNormAndQuant(
        int64_t curMUb, int64_t rstdOffset, int64_t xOffset, int64_t mxScaleOffset)
    {
        LocalTensor<T_X> xLocal = xInQueue_.DeQue<T_X>();
        LocalTensor<float> rstdLocal;

        rstdLocal = rstdOutQueue_.AllocTensor<float>();

        LocalTensor<float> xSquareTmpLocal = xSquareBuffer_.Get<float>();
        LocalTensor<float> xReduceSumTmpLocal = xReduceSumBuffer_.Get<float>();

        ComputeSquare(xSquareTmpLocal, xLocal, curMUb);
        uint32_t srcShape[2] = {uint32_t(curMUb), uint32_t(tilingData_->numN)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
            xReduceSumTmpLocal, xSquareTmpLocal, srcShape, false);

        ComputeRstd(xReduceSumTmpLocal, rstdLocal, curMUb, tilingData_->epsilon, tilingData_->avgFactor);
        rstdOutQueue_.EnQue(rstdLocal);
        rstdLocal = rstdOutQueue_.DeQue<float>();
        if (tilingData_->hasOutputRstd) {
            DataCopyExtParams copyOutParamsRstd;
            copyOutParamsRstd.blockCount = 1;
            copyOutParamsRstd.blockLen = curMUb * sizeof(float);
            copyOutParamsRstd.srcStride = 0;
            copyOutParamsRstd.dstStride = 0;
            DataCopyPad(rstdGm_[rstdOffset], rstdLocal, copyOutParamsRstd);
        }

        // 融合量化：边计算 Y chunk 边量化
        ComputeYAndQuant<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
            xLocal, gammaLocal_, betaLocal_, rstdLocal, curMUb, xOffset, mxScaleOffset);

        xInQueue_.FreeTensor(xLocal);
        rstdOutQueue_.FreeTensor(rstdLocal);
    }

    __aicore__ inline void ComputeSquare(LocalTensor<float> xSquareTmpLocal, LocalTensor<T_X> xLocal, int64_t curMUb)
    {
        __local_mem__ T_X* xLocalAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ float* xTmpLocalUbAddr = (__local_mem__ float*)xSquareTmpLocal.GetPhyAddr();

        uint32_t nNum = static_cast<uint32_t>(curMUb * tilingData_->numN);
        uint16_t loops = static_cast<uint16_t>(CeilDiv(nNum, VL_FP32));
        uint32_t vl_fp32 = static_cast<uint32_t>(VL_FP32);

        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> squareReg;
            MaskReg pregMask;
            uint32_t sreg = nNum;
            for (uint16_t k = 0; k < loops; k++) {
                uint32_t offset = k * vl_fp32;
                pregMask = UpdateMask<float>(sreg);
                LoadTensorForDtypeT<T_X>(xLocalAddr, xReg, pregMask, offset);

                Mul(squareReg, xReg, xReg, pregMask);

                DataCopy(((__local_mem__ float*)xTmpLocalUbAddr) + offset, squareReg, pregMask);
            }
        }
    }

    template <bool hasInputBeta = false>
    __aicore__ inline void ComputeY(
        LocalTensor<T_X> xLocal, LocalTensor<T_GAMMA> gammaLocal, LocalTensor<T_GAMMA> betaLocal,
        LocalTensor<float> rstdLocal, LocalTensor<T_X> yLocal, int64_t gammaOffset, int64_t curM, int64_t curN,
        int64_t curNStride)
    {
        __local_mem__ T_X* xLocalAddr = (__local_mem__ T_X*)xLocal[gammaOffset].GetPhyAddr();
        __local_mem__ T_GAMMA* gammaLocalUbAddr = (__local_mem__ T_GAMMA*)gammaLocal[gammaOffset].GetPhyAddr();
        __local_mem__ T_GAMMA* betaLocalUbAddr;
        if constexpr (hasInputBeta) {
            betaLocalUbAddr = (__local_mem__ T_GAMMA*)betaLocal[gammaOffset].GetPhyAddr();
        }

        __local_mem__ float* rstdLocalUbAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_X* yLocalUbAddr = (__local_mem__ T_X*)yLocal.GetPhyAddr();

        uint32_t vl_fp32 = static_cast<uint32_t>(VL_FP32);
        uint32_t nNum = static_cast<uint32_t>(curN);
        uint16_t mloops = static_cast<uint16_t>(curM);
        uint16_t nloops = static_cast<uint16_t>(CeilDiv(nNum, vl_fp32));
        uint32_t xInputStride = static_cast<uint32_t>(tilingData_->numN);
        uint32_t yOutputStride = static_cast<uint32_t>(curNStride);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> RstdReg;
            RegTensor<float> gammaReg;
            RegTensor<float> betaReg;

            RegTensor<float> yReg;

            MaskReg pregMask;
            for (uint16_t i = 0; i < mloops; i++) {
                uint32_t sreg = nNum;
                DataCopy<float, LoadDist::DIST_BRC_B32>(RstdReg, rstdLocalUbAddr + i);
                for (uint16_t j = 0; j < nloops; j++) {
                    pregMask = UpdateMask<float>(sreg);
                    uint32_t gammaElemOffset = j * vl_fp32;
                    uint32_t xElemOffset = i * xInputStride + gammaElemOffset;
                    uint32_t yElemOffset = i * yOutputStride + gammaElemOffset;
                    LoadTensorForDtypeT<T_X>(xLocalAddr, xReg, pregMask, xElemOffset);

                    Mul(yReg, xReg, RstdReg, pregMask);
                    LoadTensorForDtypeT<T_GAMMA>(gammaLocalUbAddr, gammaReg, pregMask, gammaElemOffset);
                    Mul(yReg, yReg, gammaReg, pregMask);
                    if constexpr (hasInputBeta) {
                        LoadTensorForDtypeT<T_GAMMA>(betaLocalUbAddr, betaReg, pregMask, gammaElemOffset);
                        Add(yReg, yReg, betaReg, pregMask);
                    }

                    StoreTensorForDtypeT(yLocalUbAddr, yReg, pregMask, yElemOffset);
                }
            }
        }
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeYAndQuant(
        LocalTensor<T_X> xLocal, LocalTensor<T_GAMMA> gammaLocal, LocalTensor<T_GAMMA> betaLocal,
        LocalTensor<float> rstdLocal, int64_t curM, int64_t xOffset, int64_t mxScaleOffset)
    {
        // 分配 chunk 临时缓冲区
        LocalTensor<T_X> yChunkLocal = yChunkBuffer_.Get<T_X>();

        // 处理完整块（边计算Y边量化）
        for (int64_t i = 0; i < tilingData_->nNumsRepeateTimes - 1; i++) {
            int64_t gammaOffset = i * tilingData_->nNumsProcOnce;
            // 1. 计算当前 chunk 的 Y
            if (tilingData_->hasInputBeta) {
                ComputeY<true>(
                    xLocal, gammaLocal, betaLocal, rstdLocal, yChunkLocal, gammaOffset, curM,
                    tilingData_->nNumsProcOnce, tilingData_->nNumsProcOnce);
            } else {
                ComputeY<false>(
                    xLocal, gammaLocal, betaLocal, rstdLocal, yChunkLocal, gammaOffset, curM,
                    tilingData_->nNumsProcOnce, tilingData_->nNumsProcOnce);
            }

            // 2. 立即量化当前 chunk
            int64_t yOutOffset = xOffset + i * Mx_BLOCK_NUM_PROC_ONCE * tilingData_->mxBlockSize;
            int64_t scaleOutOffset = mxScaleOffset + i * Mx_BLOCK_NUM_PROC_ONCE;
            int64_t yOutBurstLen = Mx_BLOCK_NUM_PROC_ONCE * tilingData_->mxBlockSize;

#if (__NPU_ARCH__ == 3510)
            AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
            ComputeMxQuantAndOutput<toBf16RoundMode, roundMode>(
                yChunkLocal, curM, Mx_BLOCK_NUM_PROC_ONCE, 0, 0, yOutBurstLen, yOutOffset, scaleOutOffset,
                Mx_BLOCK_NUM_PROC_ONCE);
#if (__NPU_ARCH__ == 3510)
            AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode_);
#endif
        }

        // 处理尾块
        if (tilingData_->nNumsRepeateTimes > 0) {
            int64_t yOutTailStride =
                tilingData_->totalNMxBlockAligned - (tilingData_->nNumsRepeateTimes - 1) * tilingData_->nNumsProcOnce;
            int64_t dim1Tail =
                tilingData_->totalNMxBlockNum - (tilingData_->nNumsRepeateTimes - 1) * Mx_BLOCK_NUM_PROC_ONCE;
            int64_t yChunkTailLen = tilingData_->numN - (tilingData_->nNumsRepeateTimes - 1) * Mx_BLOCK_NUM_PROC_ONCE *
                                                            tilingData_->mxBlockSize;

            int64_t i = tilingData_->nNumsRepeateTimes - 1;
            int64_t gammaOffset = i * tilingData_->nNumsProcOnce;
            // 计算尾块 Y
            Duplicate(yChunkLocal[0], static_cast<T_X>(0), curM * yOutTailStride);
            if (tilingData_->hasInputBeta) {
                ComputeY<true>(
                    xLocal, gammaLocal, betaLocal, rstdLocal, yChunkLocal, gammaOffset, curM,
                    tilingData_->nNumsProcTail, yOutTailStride);
            } else {
                ComputeY<false>(
                    xLocal, gammaLocal, betaLocal, rstdLocal, yChunkLocal, gammaOffset, curM,
                    tilingData_->nNumsProcTail, yOutTailStride);
            }

            // 量化尾块
            int64_t yOutOffset = xOffset + i * Mx_BLOCK_NUM_PROC_ONCE * tilingData_->mxBlockSize;
            int64_t scaleOutOffset = mxScaleOffset + i * Mx_BLOCK_NUM_PROC_ONCE;
            int64_t scaleOutBurstLen = tilingData_->needPadScale == 0 ? dim1Tail : (dim1Tail + 1);

#if (__NPU_ARCH__ == 3510)
            AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
            ComputeMxQuantAndOutput<toBf16RoundMode, roundMode>(
                yChunkLocal, curM, dim1Tail, tilingData_->needPadN, tilingData_->needPadScale, yChunkTailLen,
                yOutOffset, scaleOutOffset, scaleOutBurstLen);
#if (__NPU_ARCH__ == 3510)
            AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode_);
#endif
        }
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeMxQuantAndOutput(
        LocalTensor<T_X> yChunkLocal, int64_t curMUb, int64_t realUbFactorDim1, int64_t needPadN, int64_t needPadScale,
        int64_t yOutBurstLen, int64_t yOutOffset, int64_t scaleOutOffset, int64_t scaleOutBurstLen)
    {
        LocalTensor<uint16_t> maxExpLocal = maxExpBuffer_.Get<uint16_t>();
        uint32_t totalScaleInUB = curMUb * realUbFactorDim1;
        uint32_t totalCountInUB = curMUb * realUbFactorDim1 * tilingData_->mxBlockSize;
        uint16_t loopNum = (totalCountInUB + VL_B16 * DIGIT_TWO - 1) / (VL_B16 * DIGIT_TWO);
        uint16_t loopNumScale = (totalScaleInUB + VL_B16 - 1) / VL_B16;
        uint16_t loopNumScale4NV = (totalScaleInUB + VL_FP32 - 1) / VL_FP32;

        auto srcAddr = reinterpret_cast<__ubuf__ T_X*>(yChunkLocal.GetPhyAddr());
        auto maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());

        LocalTensor<uint16_t> mxScaleLocal = mxScaleOutQueue_.AllocTensor<uint16_t>();
        auto mxScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(mxScaleLocal.GetPhyAddr());

        LocalTensor<uint16_t> padMxScaleLocal = mxScaleLocal;
        if (needPadScale) {
            padMxScaleLocal = mxScaleOutTmpBuffer_.Get<uint16_t>();
        }
        auto padMxScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(padMxScaleLocal.GetPhyAddr());

        LocalTensor<uint16_t> halfScaleLocal = maxhalfScaleBuffer_.Get<uint16_t>();
        auto halfScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(halfScaleLocal.GetPhyAddr());

        LocalTensor<int8_t> outLocal = yOutQueue_.AllocTensor<int8_t>();
        auto outLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outLocal.GetPhyAddr());

        if (tilingData_->scaleAlg == 0) {
            ComputeMaxExpOCP(srcAddr, maxExpAddr, totalCountInUB, loopNum);
            ComputeScaleOCP(maxExpAddr, padMxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale);
        } else {
            ComputeMaxExpcuBLAS(srcAddr, maxExpAddr, totalCountInUB, loopNum);
            ComputeScalecuBLAS(maxExpAddr, padMxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale4NV);
        }

        if (needPadScale) {
            auto tmpLocal = reinterpret_cast<__ubuf__ int8_t*>(padMxScaleLocal.GetPhyAddr());
            auto dstLocal = reinterpret_cast<__ubuf__ int8_t*>(mxScaleLocal.GetPhyAddr());
            PadScaleData(dstLocal, tmpLocal, curMUb, realUbFactorDim1);
            PipeBarrier<PIPE_V>();
        }

        srcAddr = reinterpret_cast<__ubuf__ T_X*>(yChunkLocal.GetPhyAddr());
        halfScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(halfScaleLocal.GetPhyAddr());

        if (needPadN) {
            LocalTensor<int8_t> outBufferLocal = yOutTmpBuffer_.Get<int8_t>();
            auto outBufferLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufferLocal.GetPhyAddr());
            ComputeData<toBf16RoundMode, roundMode>(
                srcAddr, halfScaleLocalAddr, outBufferLocalAddr, totalCountInUB, loopNum);
            uint32_t inputUpdateStride = realUbFactorDim1 * tilingData_->mxBlockSize;
            uint32_t outputUpdateStride = yOutBurstLen;
            outBufferLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufferLocal.GetPhyAddr());
            DeletePadData(outLocalAddr, outBufferLocalAddr, curMUb, inputUpdateStride, outputUpdateStride);
        } else {
            ComputeData<toBf16RoundMode, roundMode>(srcAddr, halfScaleLocalAddr, outLocalAddr, totalCountInUB, loopNum);
        }

        yOutQueue_.EnQue(outLocal);
        mxScaleOutQueue_.EnQue(mxScaleLocal);

        // 立即输出
        CopyOutScaleAndY(yOutOffset, scaleOutOffset, curMUb, yOutBurstLen, scaleOutBurstLen);
    }

    __aicore__ inline void CopyOutScaleAndY(
        int64_t yOutOffset, int64_t scaleOutOffset, int64_t curMUb, int64_t yOutBurstLen, int64_t scaleOutBurstLen)
    {
        LocalTensor<uint8_t> outLocal = yOutQueue_.DeQue<uint8_t>();
        DataCopyExtParams copyOutParamData = {0, 0, 0, 0, 0};
        copyOutParamData.blockCount = curMUb;
        copyOutParamData.blockLen = yOutBurstLen;

        copyOutParamData.srcStride = 0;
        copyOutParamData.dstStride = tilingData_->numN - copyOutParamData.blockLen;

        DataCopyPad<uint8_t, PaddingMode::Compact>(yGm_[yOutOffset], outLocal, copyOutParamData);
        yOutQueue_.FreeTensor(outLocal);

        LocalTensor<uint8_t> mxScaleLocal = mxScaleOutQueue_.DeQue<uint8_t>();
        DataCopyExtParams copyOutParamScale = {0, 0, 0, 0, 0};
        copyOutParamScale.blockCount = curMUb;
        copyOutParamScale.blockLen = scaleOutBurstLen;
        copyOutParamScale.srcStride = 0;
        copyOutParamScale.dstStride = tilingData_->totalNMxBlockNumAlignedTwo - copyOutParamScale.blockLen;

        DataCopyPad<uint8_t, PaddingMode::Compact>(mxScaleGm_[scaleOutOffset], mxScaleLocal, copyOutParamScale);
        mxScaleOutQueue_.FreeTensor(mxScaleLocal);
    }

private:
    TPipe* pipe_;
    const RmsNormDynamicMxQuantFullLoadGeneralTilingData* tilingData_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_GAMMA> gammaGm_;
    GlobalTensor<T_GAMMA> betaGm_;
    GlobalTensor<float> rstdGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> mxScaleGm_;
    GlobalTensor<uint8_t> workspaceGm_;

    LocalTensor<T_GAMMA> gammaLocal_;
    LocalTensor<T_GAMMA> betaLocal_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> gammaInQueue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> betaInQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> rstdOutQueue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> xInQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> yOutQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> mxScaleOutQueue_;

    TBuf<QuePosition::VECCALC> xSquareBuffer_;
    TBuf<QuePosition::VECCALC> xReduceSumBuffer_;
    TBuf<QuePosition::VECCALC> yChunkBuffer_; // 临时存储单个 chunk 的 Y 结果

    TBuf<QuePosition::VECCALC> maxExpBuffer_;
    TBuf<QuePosition::VECCALC> maxhalfScaleBuffer_;
    TBuf<QuePosition::VECCALC> yOutTmpBuffer_;
    TBuf<QuePosition::VECCALC> mxScaleOutTmpBuffer_;

    int64_t blockIdx_ = 0;
    uint16_t f8Emax_ = 0;
    uint32_t dtypeMax = 0;
    uint16_t elementAfterReduce_ = 0;
    uint32_t zeroForAll = 0x00000000;
    uint32_t Exp254 = 0x000000fe;
    uint32_t halfForMan = 0x00400000;
#if (__NPU_ARCH__ == 3510)
    int64_t oriOverflowMode_ = 0; // 存储原始SPR配置
#endif
    int64_t mUbFactor_ = 0;
};
} // namespace RmsNormDynamicMxQuantNs

#endif // RMS_NORM_DYNAMIC_MX_QUANT_FULL_LOAD_GENERAL_H
