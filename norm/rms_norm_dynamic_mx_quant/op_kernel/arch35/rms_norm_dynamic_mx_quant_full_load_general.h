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

// struct LoopParamsFP8 {
//     int64_t runningBlockFactorDim0{0};
//     int64_t runningBlockFactorDim1{0};
//     int64_t runningUbFactorDim0{0};
//     int64_t runningUbFactorDim1{0};
//     int64_t runningTailUbFactorDim0{0};
//     int64_t runningTailUbFactorDim1{0};
//     int64_t isPad{0};
// };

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

        // ParseTilingData(tilingData);
        // inputRowBytes_ = inputShapeDim1_ * sizeof(T_X);
        // outputDataRowBytes_ = inputShapeDim1_ * sizeof(uint8_t);
        // tilingData_->numNMxBlockAligned = (inputShapeDim1_ + tilingData_->mxBlockSize - 1) /
        // tilingData_->mxBlockSize; coreDim0RowCount_ = ubFactorDim0_ * blockFactorDim0_; ubFactorDim0Four_ =
        // (ubFactorDim0_ + DIGIT_FOUR - 1) / DIGIT_FOUR * DIGIT_FOUR;

        // oneBlockCount_ = UB_BLOCK_SIZE / sizeof(T_X);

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

        // xGm_.SetGlobalBuffer((__gm__ T_X*)x + blockIdx_ * coreDim0RowCount_ * (inputRowBytes_ / sizeof(T_X)));
        // yGm_.SetGlobalBuffer((__gm__ uint8_t*)y + blockIdx_ * coreDim0RowCount_ * outputDataRowBytes_);
        // mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale + blockIdx_ * coreDim0RowCount_ *
        // tilingData_->numNMxBlockAligned); workspaceGm_.SetGlobalBuffer((__gm__ uint8_t*)workspace + blockIdx_ *
        // coreDim0RowCount_ * tilingData_->numNMxBlockAligned);

        // buffer
        int64_t gammaAlignedSize = CeilAlign(tilingData_->numN * sizeof(T_GAMMA), UB_BLOCK_SIZE);
        pipe_->InitBuffer(inGammaQueue_, 1, gammaAlignedSize);

        if (tilingData_->hasInputBeta) {
            pipe_->InitBuffer(inBetaQueue_, 1, gammaAlignedSize);
        }

        // if (tilingData_->hasOutputRstd) {
        int64_t rstdAlignedSize = CeilAlign(tilingData_->mUbFactor * sizeof(float), UB_BLOCK_SIZE);
        pipe_->InitBuffer(outRstdQueue_, 2, rstdAlignedSize);
        // }

        int64_t xUbBlockAligned = CeilAlign(tilingData_->mUbFactor * tilingData_->numN, UB_BLOCK_SIZE / sizeof(T_X));
        pipe_->InitBuffer(inXQueue_, DOUBLE_BUFFER, xUbBlockAligned * sizeof(T_X));

        pipe_->InitBuffer(rmsNormXSquareBuffer_, xUbBlockAligned * sizeof(float));
        int64_t mUbFactorAlignedSize = CeilAlign(tilingData_->mUbFactor * sizeof(float), UB_BLOCK_SIZE);
        pipe_->InitBuffer(rmsNormXReduceSumBuffer_, mUbFactorAlignedSize);

        // tilingData_->numNMxBlockAligned = CeilAlign(tilingData_->numN, tilingData_->mxBlockSize);

        // tilingData_->numNMxBlockNum = tilingData_->numNMxBlockAligned / tilingData_->mxBlockSize;

        // tilingData_->hasPad = tilingData_->numNMxBlockAligned == tilingData_->numN ? 0 : 1;

        int64_t rmsOutBufSize =
            CeilAlign(tilingData_->mUbFactor * tilingData_->numNMxBlockAligned * sizeof(T_X), UB_BLOCK_SIZE);
        pipe_->InitBuffer(rmsNormOutBuffer_, rmsOutBufSize);

        // pipe_->InitBuffer(
        //     inXQueue_, DOUBLE_BUFFER,
        //     (ubFactorDim0_ * ubFactorDim1_ * tilingData_->mxBlockSize * sizeof(T_X) + UB_BLOCK_SIZE - 1) /
        //     UB_BLOCK_SIZE *
        //         UB_BLOCK_SIZE);

        int64_t mUbFactorAlignedFour = CeilAlign(tilingData_->mUbFactor, DIGIT_FOUR);

        int64_t yOutBufSize =
            CeilAlign(mUbFactorAlignedFour * tilingData_->numNMxBlockAligned * sizeof(uint8_t), UB_BLOCK_SIZE);
        pipe_->InitBuffer(outYQueue_, DOUBLE_BUFFER, yOutBufSize);
        // (ubFactorDim0Four_ * ubFactorDim1_ * tilingData_->mxBlockSize + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE *
        // UB_BLOCK_SIZE); pipe_->InitBuffer(
        //     outMxScaleQueue_, DOUBLE_BUFFER,
        //     (ubFactorDim0_ * ubFactorDim1_ * sizeof(T_X) + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE);

        int64_t mxScaleBufSize =
            CeilAlign(tilingData_->mUbFactor * tilingData_->numNMxBlockNumAlignedTwo * sizeof(T_X), UB_BLOCK_SIZE);
        if (tilingData_->needPadScale) {
            int64_t scalePadBufSize =
                CeilAlign(tilingData_->mUbFactor * tilingData_->numNMxBlockNumAlignedTwo * sizeof(T_X), UB_BLOCK_SIZE);
            pipe_->InitBuffer(scalePadBuffer_, scalePadBufSize);
        }

        pipe_->InitBuffer(outMxScaleQueue_, DOUBLE_BUFFER, maxBufSize);

        int64_t maxBufSize =
            CeilAlign(tilingData_->mUbFactor * tilingData_->numNMxBlockNum * sizeof(T_X), UB_BLOCK_SIZE);

        pipe_->InitBuffer(maxExpBuffer_, maxBufSize);
        // (ubFactorDim0_ * ubFactorDim1_ * sizeof(T_X) + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE);
        pipe_->InitBuffer(maxhalfScaleBuffer_, maxBufSize);
        // (ubFactorDim0_ * ubFactorDim1_ * sizeof(T_X) + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE * UB_BLOCK_SIZE);
        int64_t outBufSize =
            CeilAlign(tilingData_->mUbFactor * tilingData_->numNMxBlockAligned * sizeof(uint8_t), UB_BLOCK_SIZE);
        pipe_->InitBuffer(outBuffer_, outBufSize);
        // (ubFactorDim0_ * ubFactorDim1_ * tilingData_->mxBlockSize + UB_BLOCK_SIZE - 1) / UB_BLOCK_SIZE *
        // UB_BLOCK_SIZE);

        // currentBlockFactorDim0_ = blockFactorDim0_;

        // if (blockIdx_ >= tailDim0StartCoreIdx_) {
        //     currentBlockFactorDim0_ = blockFactorDim0Tail_ - 1; // 尾核的尾loop单独处理
        // }

        if constexpr (IsSame<T_Y, fp8_e4m3fn_t>::value) {
            f8Emax_ = FP8_E4M3_MAX_EXP;
            dtypeMax = FP8_E4M3_MAX;
        } else {
            f8Emax_ = FP8_E5M2_MAX_EXP;
            dtypeMax = FP8_E5M2_MAX;
        }

        elementAfterReduce_ = Ops::Base::GetVRegSize() / UB_BLOCK_SIZE;
    }

    // __aicore__ inline void ParseTilingData(const RmsNormDynamicMxQuantFullLoadGeneralTilingData* tilingData) //
    // {
    //     totalCoreNum_ = tilingData->totalCoreNum;
    //     tilingData_->usedCoreNum = tilingData->usedCoreNum;
    //     roundMode_ = tilingData->roundMode;
    //     tilingData_->mxBlockSize = tilingData->blockSize;
    //     dstType_ = tilingData->dstType;
    //     tilingData_->scaleAlg = tilingData->scaleAlg;

    //     ubFactorDim0_ = tilingData->ubFactorDim0TailAxis;
    //     ubFactorDim1_ = tilingData->ubFactorDim1TailAxis;
    //     blockFactorDim0_ = tilingData->blockFactorDim0TailAxis;
    //     blockFactorDim1_ = tilingData->blockFactorDim1TailAxis;
    //     blockFactorDim0Tail_ = tilingData->tailBlockFactorDim0TailAxis;
    //     ubFactorDim0Tail_ = tilingData->tailUbFactorDim0TailAxis;

    //     tailCoreDim1NotSplitDim1_ = tilingData->tailBlockCountDim1TailAxis;
    //     tailDim0StartCoreIdx_ = tilingData->tailCoreStartIdxDim0TailAxis;
    //     // isSplitDim1_ = tilingData->isSplitDim1TailAxis;

    //     blockFactorDim1ForSplitDim1_ = tilingData->blockFactorDim1TailAxis;
    //     tailBlockFactorDim1ForSplitDim1_ = tilingData->tailBlockFactorDim1ForSplitDim1;

    //     blockCountDim1EachCoreForSplitDim1_ = tilingData->dim1EachCoreForSplitDim1;

    //     tailLoopBlockDim1ForSplitDim1_ = tilingData->tailBlockCountDim1TailAxis;
    //     tailLoopBlockTailCoreDim1ForSplitDim1_ = tilingData->tailLoopBlockTailCoreDim1ForSplitDim1;

    //     cutNumberForDim1_ = tilingData->cutNumberForDim1TailAxis;
    //     inputShapeDim1_ = tilingData->inputShapeDim1TailAxis;
    //     tilingData_->hasPad = tilingData->isPad;
    //     tailDataCountNotAlign_ = tilingData->tailBlockSize;
    //     return;
    // }

    __aicore__ inline void Process()
    {
#if (__NPU_ARCH__ == 3510)
        int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
#endif

        if (blockIdx_ >= tilingData_->usedCoreNum) {
            return;
        }

        CopyInGammaBeta();

        gammaLocal_ = inGammaQueue_.DeQue<T_GAMMA>();

        if (tilingData_->hasInputBeta) {
            betaLocal_ = inBetaQueue_.DeQue<T_GAMMA>();
        }
        int64_t xGmOffset = blockIdx_ * tilingData_->mPerCore * tilingData_->numN;
        int64_t rstdGmOffset = blockIdx_ * tilingData_->mPerCore;
        int64_t mxScaleGmOffset =
            blockIdx_ * tilingData_->mPerCore * tilingData_->numNMxBlockAligned / tilingData_->mxBlockSize;

        int64_t curM = tilingData_->mPerCore;
        if (blockIdx_ == tilingData_->usedCoreNum - 1) {
            curM = tilingData_->mLastCore;
        }

        int64_t curMLoop = CeilDiv(curM, tilingData_->mUbFactor);
        int64_t mUbTail = curM - (curMLoop - 1) * tilingData_->mUbFactor;

        for (int64_t i = 0; i < curMLoop; i++) {
            int64_t curMUb = (i == (curMLoop - 1)) ? tilingData_->mUbFactor : mUbTail;
            int64_t xOffset = xGmOffset + i * tilingData_->mUbFactor * tilingData_->numN;
            int64_t rstdOffset = rstdGmOffset + i * tilingData_->mUbFactor;
            int64_t mxScaleOffset = mxScaleGmOffset + i * tilingData_->numNMxBlockAligned / tilingData_->mxBlockSize;
            CopyInX(xOffset, curMUb);
            ComputeRmsNorm(curMUb, rstdOffset);

#if (__NPU_ARCH__ == 3510)
            AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif

            // __aicore__ inline void ProcessDim1SplitTailCore()
            // {
            //     LoopParamsFP8 runningParams;
            //     runningParams.runningBlockFactorDim0 = currentBlockFactorDim0_;
            //     runningParams.runningBlockFactorDim1 = tailBlockFactorDim1ForSplitDim1_;
            //     runningParams.runningUbFactorDim0 = ubFactorDim0_;
            //     runningParams.runningUbFactorDim1 = ubFactorDim1_;
            //     runningParams.runningTailUbFactorDim0 = ubFactorDim0Tail_;
            //     runningParams.runningTailUbFactorDim1 = tailLoopBlockTailCoreDim1ForSplitDim1_;
            //     runningParams.isPad = tilingData_->hasPad;
            //     CommonFlowProcess<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(runningParams);

            ComputeDynamicMxQuant<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(curMUb, xOffset, mxScaleOffset);
#if (__NPU_ARCH__ == 3510)
            AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
#endif
        }

        // if (isSplitDim1_ == 1) {
        //     ProcessDim1Split();
        // } else {
        // ProcessDim1NotSplit();
        // }

        inGammaQueue_.FreeTensor(gammaLocal_);
        if (tilingData_->hasInputBeta) {
            inBetaQueue_.FreeTensor(betaLocal_);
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

        LocalTensor<T_GAMMA> gammaLocal = inGammaQueue_.AllocTensor<T_GAMMA>();
        DataCopyPad(gammaLocal, gammaGm_, copyParams, padParams);
        inGammaQueue_.EnQue(gammaLocal);

        if (tilingData_->hasInputBeta) {
            LocalTensor<T_GAMMA> betaLocal = inBetaQueue_.AllocTensor<T_GAMMA>();
            DataCopyPad(betaLocal, betaGm_, copyParams, padParams);
            inBetaQueue_.EnQue(betaLocal);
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
        copyParams.dstStride = 0; //(tilingData_->numNMxBlockAligned - tilingData_->numN)*sizeof(T_X)/UB_BLOCK_SIZE;

        LocalTensor<T_X> xLocal = inXQueue_.AllocTensor<T_X>();
        DataCopyPad(xLocal, xGm_, copyParams, padParams);
        inXQueue_.EnQue(xLocal);
    }

    __aicore__ inline void ComputeRmsNorm(int64_t curMUb, int64_t rstdOffset)
    {
        LocalTensor<T_X> xLocal = inXQueue_.DeQue<T_X>();
        LocalTensor<float> rstdLocal;
        // if (tilingData_->hasOutputRstd) {
        rstdLocal = outRstdQueue_.AllocTensor<float>();
        // }

        LocalTensor<float> xSquareTmpLocal = rmsNormXSquareBuffer_.Get<float>();
        LocalTensor<float> xReduceSumTmpLocal = rmsNormXReduceSumBuffer_.Get<float>();

        rmsNormOutLocal_ = rmsNormOutBuffer_.Get<T_X>();

        ComputeSquare(xSquareTmpLocal, xLocal, curMUb);
        uint32_t srcShape[2] = {uint32_t(curMUb), uint32_t(tilingData_->numN)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
            xReduceSumTmpLocal, xSquareTmpLocal, srcShape, false);

        ComputeRstd(xReduceSumTmpLocal, rstdLocal, curMUb, tilingData_->epsilon, tilingData_->avgFactor);
        outRstdQueue_.EnQue(rstdLocal);
        rstdLocal = outRstdQueue_.DeQue<float>();
        if (tilingData_->hasOutputRstd) {
            DataCopyExtParams copyOutParamsRstd;
            copyOutParamsRstd.blockCount = 1;
            copyOutParamsRstd.blockLen = curMUb * sizeof(float);
            copyOutParamsRstd.srcStride = 0;
            copyOutParamsRstd.dstStride = 0;
            DataCopyPad(rstdGm_[rstdOffset], rstdLocal, copyOutParamsRstd);
        }

        // y
        Duplicate(rmsNormOutLocal_, static_cast<T_X>(0), tilingData_->mUbFactor * tilingData_->numNMxBlockAligned);
        if (tilingData_->hasInputBeta) {
            ComputeY<true>(xLocal, gammaLocal_, betaLocal_, rstdLocal, rmsNormOutLocal_, curMUb);
        } else {
            ComputeY<false>(xLocal, gammaLocal_, betaLocal_, rstdLocal, rmsNormOutLocal_, curMUb);
        }
        inXQueue_.FreeTensor(xLocal);
        outRstdQueue_.FreeTensor(rstdLocal);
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

    __aicore__ inline void ComputeRstd(
        LocalTensor<float> xReduceTmpLocal, LocalTensor<float> rstdLocal, uint64_t curUbFactor, float epsilon,
        float avgFactor)
    {
        __local_mem__ float* rstdLocalUbAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ float* xReduceTmpLocalUbAddr = (__local_mem__ float*)xReduceTmpLocal.GetPhyAddr();
        uint16_t aLoop = static_cast<uint16_t>(CeilDiv(curUbFactor, VL_FP32));

        __VEC_SCOPE__
        {
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> var;
            RegTensor<float> one;
            RegTensor<float> r;
            RegTensor<float> y;
            RegTensor<float> s;
            RegTensor<float> t;
            RegTensor<float> scalar1;
            RegTensor<float> scalarInf;
            RegTensor<float> scalarZero;
            RegTensor<float> t1;
            RegTensor<float> t2;
            RegTensor<float> t3;
            RegTensor<float> t4;
            RegTensor<float> rstd;

            MaskReg cmpRegZero;
            MaskReg cmpRegInf;
            MaskReg pregLoop;

            Duplicate(one, 1.0, pregMain);
            uint32_t sreg0 = static_cast<uint32_t>(curUbFactor);
            for (uint16_t a = 0; a < aLoop; a++) {
                pregLoop = UpdateMask<float>(sreg0);
                Duplicate(scalar1, float(0.5), pregLoop);
                Duplicate(scalarInf, RMS_POS_INF, pregLoop);
                Duplicate(scalarZero, RMS_ZERO, pregLoop);
                Duplicate(t1, float(1.5), pregLoop);
                Duplicate(s, float(1.0), pregLoop);

                // rstd
                DataCopy(var, xReduceTmpLocalUbAddr + a * VL_FP32);
                Muls(var, var, avgFactor, pregLoop);
                Adds(var, var, epsilon, pregLoop);
                Div(r, one, var, pregLoop);
                Sqrt(y, r, pregLoop);
                Muls(t, var, float(-0.5), pregLoop);
                Mul(t, t, y, pregLoop);                // -0.5 * x * y
                Mula(t1, t, y, pregLoop);              // 1.5 + (-0.5 * x * y) * y
                Mul(rstd, y, t1, pregLoop);            // y = y * (1.5 - 0.5 * x * y)
                Muls(t3, var, float(-1.0), pregLoop);  // -1 * x
                Mula(s, t3, r, pregLoop);              // 1 + (-1) * x * r
                Muls(t4, rstd, float(-1.0), pregLoop); // (-1) * y
                Mula(r, t4, rstd, pregLoop);           // r + (-1) * y * y
                Mula(s, var, r, pregLoop);             // s + x * t
                Mul(s, s, rstd, pregLoop);             // e * y
                Mula(rstd, s, scalar1, pregLoop);      // y + y * e * 0.5
                CompareScalar(cmpRegZero, var, RMS_POS_INF, pregLoop);
                Select(rstd, scalarZero, rstd, cmpRegZero);
                CompareScalar(cmpRegInf, var, RMS_ZERO, pregLoop);
                Select(rstd, scalarInf, rstd, cmpRegInf);
                DataCopy(rstdLocalUbAddr + a * VL_FP32, rstd, pregLoop);
            }
        }
    }

    template <bool hasInputBeta = false>
    __aicore__ inline void ComputeY(
        LocalTensor<T_X> xLocal, LocalTensor<T_GAMMA> gammaLocal, LocalTensor<T_GAMMA> betaLocal,
        LocalTensor<float> rstdLocal, LocalTensor<T_X> yLocal, int64_t curUbFactor)
    {
        __local_mem__ T_X* xLocalAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaLocalUbAddr = (__local_mem__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* betaLocalUbAddr;
        if constexpr (hasInputBeta) {
            betaLocalUbAddr = (__local_mem__ T_GAMMA*)betaLocal.GetPhyAddr();
        }

        __local_mem__ float* rstdLocalUbAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_X* yLocalUbAddr = (__local_mem__ T_X*)yLocal.GetPhyAddr();

        uint32_t vl_fp32 = static_cast<uint32_t>(VL_FP32);
        uint32_t nNum = static_cast<uint32_t>(tilingData_->numN);
        uint16_t mloops = static_cast<uint16_t>(curUbFactor);
        uint16_t nloops = static_cast<uint16_t>(CeilDiv(nNum, vl_fp32));
        uint32_t nNumStride = static_cast<uint32_t>(tilingData_->numNMxBlockAligned);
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
                    uint32_t gammOffset = j * vl_fp32;
                    uint32_t xOffset = i * nNum + gammOffset;
                    uint32_t yOffset = i * nNumStride + gammOffset;
                    LoadTensorForDtypeT<T_X>(xLocalAddr, xReg, pregMask, xOffset);

                    Mul(yReg, xReg, RstdReg, pregMask);
                    LoadTensorForDtypeT<T_GAMMA>(gammaLocalUbAddr, gammaReg, pregMask, gammOffset);
                    Mul(yReg, yReg, gammaReg, pregMask);
                    if constexpr (hasInputBeta) {
                        LoadTensorForDtypeT<T_GAMMA>(betaLocalUbAddr, betaReg, pregMask, gammOffset);
                        Add(yReg, yReg, betaReg, pregMask);
                    }

                    StoreTensorForDtypeT(yLocalUbAddr, yReg, pregMask, yOffset);
                }
            }
        }
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeDynamicMxQuant(int64_t curMUb, int64_t xOffset, int64_t mxScaleOffset)
    {
        // CopyIn(
        //     dim0LoopIdx, runningParams.runningBlockFactorDim1 - 1, runningParams.runningUbFactorDim0,
        //     runningParams.runningTailUbFactorDim1, runningParams.isPad);

        // rmsNormOutBuffer_   curMUb * tilingData_->numNMxBlockAligned    tilingData_->numNMxBlockAligned =
        // n*mxBlockSize

        // int64_t tilingData_->numNMxBlockNum = tilingData_->numNMxBlockAligned / tilingData_->mxBlockSize;

        Compute<toBf16RoundMode, roundMode>(curMUb, tilingData_->numNMxBlockNum, tilingData_->hasPad);

        // CopyOut(
        //     dim0LoopIdx, runningParams.runningBlockFactorDim1 - 1, runningParams.runningUbFactorDim0,
        //     runningParams.runningTailUbFactorDim1, tilingData_->hasPad);
        CopyOutScaleAndY(xOffset, curMUb, mxScaleOffset);
        // int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t usedFactorDim0, tilingData_->numNMxBlockNum, int64_t
        // isContainPad);
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void Compute(int64_t realUbFactorDim0, int64_t realUbFactorDim1, int64_t isContainPad) //
    {
        // LocalTensor<T_X> inLocal = inXQueue_.DeQue<T_X>();
        LocalTensor<T_X> inLocal = rmsNormOutLocal_;
        LocalTensor<uint16_t> maxExpLocal = maxExpBuffer_.Get<uint16_t>();

        uint32_t totalScaleInUB = realUbFactorDim0 * realUbFactorDim1;
        uint32_t totalCountInUB = realUbFactorDim0 * realUbFactorDim1 * tilingData_->mxBlockSize;

        uint16_t loopNum = (totalCountInUB + VL_B16 * DIGIT_TWO - 1) / (VL_B16 * DIGIT_TWO);
        uint16_t loopNumScale = (totalScaleInUB + VL_B16 - 1) / VL_B16;
        uint16_t loopNumScale4NV = (totalScaleInUB + VL_FP32 - 1) / VL_FP32;

        auto srcAddr = reinterpret_cast<__ubuf__ T_X*>(inLocal.GetPhyAddr());
        auto maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());

        LocalTensor<uint16_t> mxScaleLocal = outMxScaleQueue_.AllocTensor<uint16_t>();
        auto mxScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(mxScaleLocal.GetPhyAddr());

        LocalTensor<uint16_t> padMxScaleLocal = mxScaleLocal;
        if (tilingData_->needPadScale) {
            padMxScaleLocal = scalePadBuffer_.Get<uint16_t>();
        }
        auto padMxScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(padMxScaleLocal.GetPhyAddr());

        LocalTensor<uint16_t> halfScaleLocal = maxhalfScaleBuffer_.Get<uint16_t>();
        auto halfScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(halfScaleLocal.GetPhyAddr());

        LocalTensor<int8_t> outLocal = outYQueue_.AllocTensor<int8_t>();
        auto outLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outLocal.GetPhyAddr());
        maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
        if (tilingData_->scaleAlg == 0) {
            ComputeMaxExpOCP(srcAddr, maxExpAddr, totalCountInUB, loopNum);
            ComputeScaleOCP(maxExpAddr, padMxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale);
        } else {
            ComputeMaxExpcuBLAS(srcAddr, maxExpAddr, totalCountInUB, loopNum);
            ComputeScalecuBLAS(maxExpAddr, padMxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale4NV);
        }

        if (tilingData_->needPadScale) {
            PadScaleData(mxScaleLocalAddr, padMxScaleLocalAddr, realUbFactorDim0, realUbFactorDim1);
            PipeBarrier<PIPE_V>();
        }

        srcAddr = reinterpret_cast<__ubuf__ T_X*>(inLocal.GetPhyAddr());
        halfScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(halfScaleLocal.GetPhyAddr());
        LocalTensor<int8_t> outBufferLocal = outBuffer_.Get<int8_t>();
        auto outBufferLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufferLocal.GetPhyAddr());

        if (tilingData_->hasPad) {
            ComputeData<toBf16RoundMode, roundMode>(
                srcAddr, halfScaleLocalAddr, outBufferLocalAddr, totalCountInUB, loopNum);
            uint32_t inputUpdateStride = realUbFactorDim1 * tilingData_->mxBlockSize;
            uint32_t outputUpdateStride =
                tilingData_->numN; //((realUbFactorDim1 - 1) * tilingData_->mxBlockSize + tailDataCountNotAlign_);
            outBufferLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufferLocal.GetPhyAddr());
            DeletePadData(outLocalAddr, outBufferLocalAddr, realUbFactorDim0, inputUpdateStride, outputUpdateStride);
        } else {
            ComputeData<toBf16RoundMode, roundMode>(srcAddr, halfScaleLocalAddr, outLocalAddr, totalCountInUB, loopNum);
        }

        // inXQueue_.FreeTensor(inLocal);
        outYQueue_.EnQue(outLocal);
        outMxScaleQueue_.EnQue(mxScaleLocal);
        // return;
    }

    __aicore__ inline void CopyOutScaleAndY(int64_t xOffset, int64_t curMUb, int64_t mxScaleOffset)
    {
        LocalTensor<uint8_t> outLocal = outYQueue_.DeQue<uint8_t>();
        DataCopyExtParams copyOutParamData = {0, 0, 0, 0, 0};
        copyOutParamData.blockCount = curMUb;
        copyOutParamData.blockLen = tilingData_->numN;

        // copyOutParamData.blockLen = usedFactorDim1 * tilingData_->mxBlockSize;
        // if (isContainPad == 1) {
        //     copyOutParamData.blockLen = ((usedFactorDim1 - 1) * tilingData_->mxBlockSize + tailDataCountNotAlign_);
        // }
        copyOutParamData.srcStride = 0;
        copyOutParamData.dstStride = 0; // outputDataRowBytes_ - copyOutParamData.blockLen;

        DataCopyPad<uint8_t, PaddingMode::Compact>(yGm_[xOffset], outLocal, copyOutParamData);
        outYQueue_.FreeTensor(outLocal);

        // DataCopyPad<uint8_t, PaddingMode::Compact>(
        //     yGm_[dim0LoopIdx * ubFactorDim0_ * outputDataRowBytes_ + dim1LoopIdx * ubFactorDim1_ *
        //     tilingData_->mxBlockSize], outLocal, copyOutParamData);
        LocalTensor<uint8_t> mxScaleLocal = outMxScaleQueue_.DeQue<uint8_t>();
        DataCopyExtParams copyOutParamScale = {0, 0, 0, 0, 0};
        copyOutParamScale.blockCount = 1; // curMUb;
        copyOutParamScale.blockLen = curMUb * tilingData_->numNMxBlockNumAlignedTwo;
        copyOutParamScale.srcStride = 0;
        copyOutParamScale.dstStride = 0; // tilingData_->numNMxBlockNum - copyOutParamScale.blockLen;
        // PipeBarrier<PIPE_ALL>();
        // DataCopyPad<uint8_t, PaddingMode::Compact>(
        //     workspaceGm_[dim0LoopIdx * ubFactorDim0_ * tilingData_->numNMxBlockAligned + dim1LoopIdx *
        //     ubFactorDim1_], mxScaleLocal, copyOutParamScale);

        DataCopyPad<uint8_t, PaddingMode::Compact>(mxScaleGm_[mxScaleOffset], mxScaleLocal, copyOutParamScale);
        outMxScaleQueue_.FreeTensor(mxScaleLocal);
        // return;
    }

    // template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    // __aicore__ inline void CommonFlowProcess(const LoopParamsFP8& runningParams) //
    // {
    //     for (int64_t dim0LoopIdx = 0; dim0LoopIdx < runningParams.runningBlockFactorDim0; dim0LoopIdx++) {
    //         for (int64_t dim1LoopIdx = 0; dim1LoopIdx < runningParams.runningBlockFactorDim1 - 1; dim1LoopIdx++) {
    //             CopyIn(
    //                 dim0LoopIdx, dim1LoopIdx, runningParams.runningUbFactorDim0, runningParams.runningUbFactorDim1,
    //                 0);
    //             Compute<toBf16RoundMode, roundMode>(
    //                 runningParams.runningUbFactorDim0, runningParams.runningUbFactorDim1, 0);
    //             CopyOut(
    //                 dim0LoopIdx, dim1LoopIdx, runningParams.runningUbFactorDim0, runningParams.runningUbFactorDim1,
    //                 0);
    //         }

    //         CopyIn(
    //             dim0LoopIdx, runningParams.runningBlockFactorDim1 - 1, runningParams.runningUbFactorDim0,
    //             runningParams.runningTailUbFactorDim1, runningParams.isPad);

    //         Compute<toBf16RoundMode, roundMode>(
    //             runningParams.runningUbFactorDim0, runningParams.runningTailUbFactorDim1, runningParams.isPad);

    //         CopyOut(
    //             dim0LoopIdx, runningParams.runningBlockFactorDim1 - 1, runningParams.runningUbFactorDim0,
    //             runningParams.runningTailUbFactorDim1, runningParams.isPad);
    //     }
    //     if (blockIdx_ >= tailDim0StartCoreIdx_) {
    //         for (int64_t dim1LoopIdx = 0; dim1LoopIdx < runningParams.runningBlockFactorDim1 - 1; dim1LoopIdx++) {
    //             CopyIn(
    //                 runningParams.runningBlockFactorDim0, dim1LoopIdx, runningParams.runningTailUbFactorDim0,
    //                 runningParams.runningUbFactorDim1, 0);
    //             Compute<toBf16RoundMode, roundMode>(
    //                 runningParams.runningTailUbFactorDim0, runningParams.runningUbFactorDim1, 0);
    //             CopyOut(
    //                 runningParams.runningBlockFactorDim0, dim1LoopIdx, runningParams.runningTailUbFactorDim0,
    //                 runningParams.runningUbFactorDim1, 0);
    //         }

    //         CopyIn(
    //             runningParams.runningBlockFactorDim0, runningParams.runningBlockFactorDim1 - 1,
    //             runningParams.runningTailUbFactorDim0, runningParams.runningTailUbFactorDim1, runningParams.isPad);
    //         Compute<toBf16RoundMode, roundMode>(
    //             runningParams.runningTailUbFactorDim0, runningParams.runningTailUbFactorDim1, runningParams.isPad);
    //         CopyOut(
    //             runningParams.runningBlockFactorDim0, runningParams.runningBlockFactorDim1 - 1,
    //             runningParams.runningTailUbFactorDim0, runningParams.runningTailUbFactorDim1, runningParams.isPad);
    //     }
    //     return;
    // }

    // __aicore__ inline void ProcessDim1NotSplit() //
    // {
    //     LoopParamsFP8 runningParams;
    //     runningParams.runningBlockFactorDim0 = currentBlockFactorDim0_;
    //     runningParams.runningBlockFactorDim1 = blockFactorDim1_;
    //     runningParams.runningUbFactorDim0 = ubFactorDim0_;
    //     runningParams.runningUbFactorDim1 = ubFactorDim1_;
    //     runningParams.runningTailUbFactorDim0 = ubFactorDim0Tail_;
    //     runningParams.runningTailUbFactorDim1 = tailCoreDim1NotSplitDim1_;
    //     runningParams.isPad = tilingData_->hasPad;
    //     CommonFlowProcess<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(runningParams);
    //     return;
    // }

    // __aicore__ inline void CopyIn(
    //     int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t usedFactorDim0, int64_t usedFactorDim1, int64_t
    //     isContainPad)
    // {
    //     LocalTensor<T_X> inLocal = inXQueue_.AllocTensor<T_X>();
    //     DataCopyExtParams copyInParam = {0, 0, 0, 0, 0};
    //     DataCopyPadExtParams<T_X> padParams = {false, 0, 0, 0};
    //     copyInParam.blockCount = usedFactorDim0;
    //     copyInParam.blockLen = usedFactorDim1 * tilingData_->mxBlockSize * sizeof(T_X);
    //     if (isContainPad == 1) {
    //         copyInParam.blockLen =
    //             (usedFactorDim1 - 1) * tilingData_->mxBlockSize * sizeof(T_X) + tailDataCountNotAlign_ * sizeof(T_X);
    //         padParams.isPad = true;
    //         padParams.leftPadding = 0;
    //         if (tailDataCountNotAlign_ > oneBlockCount_) {
    //             padParams.rightPadding = oneBlockCount_ - (tailDataCountNotAlign_ - oneBlockCount_);
    //         } else {
    //             padParams.rightPadding = oneBlockCount_;
    //         }
    //         padParams.paddingValue = 0;
    //     }
    //     copyInParam.srcStride = inputRowBytes_ - copyInParam.blockLen;
    //     copyInParam.dstStride = 0;

    //     DataCopyPad(
    //         inLocal,
    //         xGm_
    //             [dim0LoopIdx * ubFactorDim0_ * (inputRowBytes_ / sizeof(T_X)) +
    //              dim1LoopIdx * ubFactorDim1_ * tilingData_->mxBlockSize],
    //         copyInParam, padParams);

    //     inXQueue_.EnQue(inLocal);
    //     return;
    // }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeData( //
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr, __ubuf__ int8_t* outLocalAddr,
        uint32_t totalCountInUB, uint16_t loopNum)
    {
        uint32_t totalCountInUB2 = totalCountInUB * DIGIT_TWO;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::MaskReg dataMask1;
            AscendC::MicroAPI::MaskReg dataMask2;
            AscendC::MicroAPI::MaskReg dataMask3;
            AscendC::MicroAPI::MaskReg dataMask4;
            AscendC::MicroAPI::MaskReg dataMask5;
            AscendC::MicroAPI::MaskReg maskAll =
                AscendC::MicroAPI::CreateMask<uint16_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
            AscendC::MicroAPI::RegTensor<float> floatScaleForMul;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0Convert;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1Convert;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1BF16;
            AscendC::MicroAPI::RegTensor<float> vdExp0FP32Zero;
            AscendC::MicroAPI::RegTensor<float> vdExp0FP32One;
            AscendC::MicroAPI::RegTensor<float> vdExp1FP32Zero;
            AscendC::MicroAPI::RegTensor<float> vdExp1FP32One;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp0FP8Zero;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp0FP8One;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp1FP8Zero;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp1FP8One;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp0FP4;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp1FP4;
            static constexpr AscendC::MicroAPI::CastTrait castTrait = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
                AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, toBf16RoundMode};
            static constexpr AscendC::MicroAPI::CastTrait castTraitZero = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr AscendC::MicroAPI::CastTrait castTraitOne = {
                AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            static constexpr AscendC::MicroAPI::CastTrait castTrait32to8 = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr AscendC::MicroAPI::CastTrait castTrait32to80 = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr AscendC::MicroAPI::CastTrait castTrait32to81 = {
                AscendC::MicroAPI::RegLayout::ONE, AscendC::MicroAPI::SatMode::SAT,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr AscendC::MicroAPI::CastTrait castTrait32to82 = {
                AscendC::MicroAPI::RegLayout::TWO, AscendC::MicroAPI::SatMode::SAT,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            static constexpr AscendC::MicroAPI::CastTrait castTrait32to83 = {
                AscendC::MicroAPI::RegLayout::THREE, AscendC::MicroAPI::SatMode::SAT,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
            dataMask1 = AscendC::MicroAPI::CreateMask<T_X>();
            dataMask2 = AscendC::MicroAPI::CreateMask<T_X>();
            dataMask3 = AscendC::MicroAPI::CreateMask<T_X>();
            dataMask4 = AscendC::MicroAPI::CreateMask<T_X>();
            dataMask5 = AscendC::MicroAPI::CreateMask<T_Y>();
            for (uint16_t i = 0; i < loopNum; i++) {
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                    halfScaleForMul, halfScaleLocalAddr, elementAfterReduce_);
                if constexpr (IsSame<T_X, half>::value) {
                    AscendC::MicroAPI::Cast<float, T_X, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<float, bfloat16_t, castTraitZero>(
                        floatScaleForMul, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, maskAll);
                    AscendC::MicroAPI::Mul(vdExp0FP32Zero, vdExp0FP32Zero, floatScaleForMul, dataMask3);
                    AscendC::MicroAPI::Mul(vdExp0FP32One, vdExp0FP32One, floatScaleForMul, dataMask4);

                    AscendC::MicroAPI::Cast<float, T_X, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask1);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitOne>(vdExp1FP32One, vdExp1, dataMask1);
                    AscendC::MicroAPI::Mul(vdExp1FP32Zero, vdExp1FP32Zero, floatScaleForMul, dataMask3);
                    AscendC::MicroAPI::Mul(vdExp1FP32One, vdExp1FP32One, floatScaleForMul, dataMask4);

                } else {
                    AscendC::MicroAPI::Mul(
                        vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);

                    AscendC::MicroAPI::Cast<float, T_X, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask2);
                    AscendC::MicroAPI::Cast<float, T_X, castTraitOne>(vdExp1FP32One, vdExp1, dataMask2);
                }
                AscendC::MicroAPI::Cast<T_Y, float, castTrait32to80>(vdExp0FP8Zero, vdExp0FP32Zero, dataMask3);
                AscendC::MicroAPI::Cast<T_Y, float, castTrait32to82>(vdExp0FP8One, vdExp0FP32One, dataMask3);
                AscendC::MicroAPI::Cast<T_Y, float, castTrait32to81>(vdExp1FP8Zero, vdExp1FP32Zero, dataMask4);
                AscendC::MicroAPI::Cast<T_Y, float, castTrait32to83>(vdExp1FP8One, vdExp1FP32One, dataMask4);

                AscendC::MicroAPI::Add(
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8One, dataMask5);
                AscendC::MicroAPI::Add(
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp1FP8Zero, dataMask5);
                AscendC::MicroAPI::Add(
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp0FP8Zero,
                    (AscendC::MicroAPI::RegTensor<uint8_t>&)vdExp1FP8One, dataMask5);

                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_NORM_B8>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP8Zero, OUT_ALL, dataMask5);
            }
        }
        return;
    }

    __aicore__ inline void ComputeMaxExpOCP( //
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* maxExpAddr, uint32_t totalCountInUB, uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1BF16;
            AscendC::MicroAPI::RegTensor<uint16_t> vdExpSelect0;
            AscendC::MicroAPI::RegTensor<uint16_t> vdExpSelect1;
            AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract0;
            AscendC::MicroAPI::RegTensor<uint16_t> vdExpExtract1;

            AscendC::MicroAPI::RegTensor<uint16_t> expMaskBF16;
            AscendC::MicroAPI::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);

            AscendC::MicroAPI::RegTensor<uint16_t> invalidMaskFP16;
            AscendC::MicroAPI::Duplicate(invalidMaskFP16, INVALID_FLOAT16);
            AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
            AscendC::MicroAPI::MaskReg scaleMask1;
            AscendC::MicroAPI::MaskReg scaleMask2;
            AscendC::MicroAPI::MaskReg invalidDataMask0;
            AscendC::MicroAPI::MaskReg invalidDataMask1;
            AscendC::MicroAPI::UnalignReg u1;
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
                AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
            for (uint16_t i = 0; i < loopNum; i++) {
                scaleMask1 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                scaleMask2 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
                if constexpr (IsSame<T_X, half>::value) {
                    AscendC::MicroAPI::And(
                        vdExpSelect0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, invalidMaskFP16, scaleMask1);
                    AscendC::MicroAPI::And(
                        vdExpSelect1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, invalidMaskFP16, scaleMask1);
                    AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(
                        invalidDataMask0, vdExpSelect0, invalidMaskFP16, scaleMask1);
                    AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(
                        invalidDataMask1, vdExpSelect1, invalidMaskFP16, scaleMask1);
                    AscendC::MicroAPI::Cast<bfloat16_t, T_X, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, scaleMask1);
                    AscendC::MicroAPI::Cast<bfloat16_t, T_X, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, scaleMask1);
                    AscendC::MicroAPI::And(
                        vdExpExtract0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0BF16, expMaskBF16, scaleMask1);
                    AscendC::MicroAPI::And(
                        vdExpExtract1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1BF16, expMaskBF16, scaleMask1);
                    AscendC::MicroAPI::Select<uint16_t>(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
                    AscendC::MicroAPI::Select<uint16_t>(vdExpExtract1, vdExpExtract1, expMaskBF16, invalidDataMask1);
                } else {
                    AscendC::MicroAPI::And(
                        vdExpExtract0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, expMaskBF16, scaleMask1);
                    AscendC::MicroAPI::And(
                        vdExpExtract1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, expMaskBF16, scaleMask1);
                }

                AscendC::MicroAPI::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, scaleMask1);
                AscendC::MicroAPI::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, scaleMask1);

                AscendC::MicroAPI::DataCopyUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    maxExpAddr, vdMaxExp, u1, elementAfterReduce_);
            }
            AscendC::MicroAPI::DataCopyUnAlignPost(maxExpAddr, u1, 0);
        }
        return;
    }

    __aicore__ inline void ComputeMaxExpcuBLAS( //
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* maxExpAddr, uint32_t totalCountInUB, uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<uint16_t> absMask16Bit;
            AscendC::MicroAPI::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
            AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;
            AscendC::MicroAPI::MaskReg scaleMask1;
            AscendC::MicroAPI::UnalignReg u1;
            for (uint16_t i = 0; i < loopNum; i++) {
                scaleMask1 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
                AscendC::MicroAPI::And(
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0,
                    absMask16Bit, scaleMask1);
                AscendC::MicroAPI::And(
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1,
                    absMask16Bit, scaleMask1);
                AscendC::MicroAPI::Max(
                    vdMaxExp, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0,
                    (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, scaleMask1);
                AscendC::MicroAPI::ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, scaleMask1);
                AscendC::MicroAPI::DataCopyUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    maxExpAddr, vdMaxExp, u1, elementAfterReduce_);
            }
            AscendC::MicroAPI::DataCopyUnAlignPost(maxExpAddr, u1, 0);
        }
        return;
    }

    __aicore__ inline void ComputeScaleOCP( //
        __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
        uint32_t totalScaleInUB, uint16_t loopNumScale)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<uint16_t> expMask;
            AscendC::MicroAPI::Duplicate(expMask, MAX_EXP_FOR_BF16);
            AscendC::MicroAPI::RegTensor<uint16_t> vdMaxExp;

            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;

            AscendC::MicroAPI::MaskReg cmpResult;
            AscendC::MicroAPI::MaskReg zeroMask;
            AscendC::MicroAPI::MaskReg cmpResultSub;
            AscendC::MicroAPI::MaskReg preMaskScale;
            AscendC::MicroAPI::RegTensor<uint16_t> maxExpValue;
            AscendC::MicroAPI::Duplicate(maxExpValue, f8Emax_);
            AscendC::MicroAPI::RegTensor<uint16_t> sharedExp;
            AscendC::MicroAPI::RegTensor<uint16_t> scaleValue;
            AscendC::MicroAPI::RegTensor<uint16_t> scaleBias;
            AscendC::MicroAPI::Duplicate(scaleBias, BF16_EXP_BIAS);
            AscendC::MicroAPI::RegTensor<uint16_t> halfScale;
            AscendC::MicroAPI::RegTensor<uint16_t> fp8NanRegTensor;
            AscendC::MicroAPI::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
            AscendC::MicroAPI::RegTensor<uint16_t> zeroRegTensor;
            AscendC::MicroAPI::Duplicate(zeroRegTensor, 0);
            AscendC::MicroAPI::RegTensor<uint16_t> nanRegTensor;
            AscendC::MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
            AscendC::MicroAPI::MaskReg invalidDataMask;
            AscendC::MicroAPI::MaskReg specialDataMask;
            AscendC::MicroAPI::RegTensor<uint16_t> specialExpRegTensor;
            AscendC::MicroAPI::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);
            for (uint16_t i = 0; i < loopNumScale; i++) {
                preMaskScale = AscendC::MicroAPI::UpdateMask<uint16_t>(totalScaleInUB);
                AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    vdMaxExp, maxExpAddr, VL_B16);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(
                    cmpResult, vdMaxExp, expMask, preMaskScale); // INF/NAN
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

                AscendC::MicroAPI::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);

                AscendC::MicroAPI::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
                AscendC::MicroAPI::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);

                AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
                AscendC::MicroAPI::Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(
                    mxScaleLocalAddr, scaleValue, VL_B16 / DIGIT_TWO, preMaskScale);

                AscendC::MicroAPI::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
                AscendC::MicroAPI::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
                AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
                AscendC::MicroAPI::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
                AscendC::MicroAPI::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

                AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    halfScaleLocalAddr, halfScale, VL_B16, preMaskScale);
            }
        }
        return;
    }

    __aicore__ inline void ComputeScalecuBLAS( //
        __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
        uint32_t totalScaleInUB, uint16_t loopNumScale4NV)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<uint16_t> max16;
            AscendC::MicroAPI::RegTensor<uint32_t> max32;
            AscendC::MicroAPI::RegTensor<uint32_t> exp32;
            AscendC::MicroAPI::RegTensor<uint32_t> man32;
            AscendC::MicroAPI::RegTensor<uint32_t> normalExp32;
            AscendC::MicroAPI::RegTensor<uint32_t> expAddOne32;
            AscendC::MicroAPI::RegTensor<uint32_t> extractExp;
            AscendC::MicroAPI::RegTensor<uint16_t> expOut;
            AscendC::MicroAPI::RegTensor<uint32_t> halfScale;
            AscendC::MicroAPI::RegTensor<uint16_t> recExpOut;

            AscendC::MicroAPI::RegTensor<uint32_t> invMax;
            AscendC::MicroAPI::Duplicate(invMax, dtypeMax);
            AscendC::MicroAPI::RegTensor<uint32_t> manMaskFP32;
            AscendC::MicroAPI::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
            AscendC::MicroAPI::RegTensor<uint32_t> expMask;
            AscendC::MicroAPI::Duplicate(expMask, MAX_EXP_FOR_FP32);
            AscendC::MicroAPI::RegTensor<uint32_t> zeroRegTensor32;
            AscendC::MicroAPI::Duplicate(zeroRegTensor32, 0);
            AscendC::MicroAPI::RegTensor<uint32_t> scaleBias;
            AscendC::MicroAPI::Duplicate(scaleBias, FP32_EXP_BIAS_CUBLAS);
            AscendC::MicroAPI::RegTensor<uint32_t> nanRegTensor;
            AscendC::MicroAPI::Duplicate(nanRegTensor, NAN_CUSTOMIZATION_PACK);
            AscendC::MicroAPI::RegTensor<uint32_t> fp8NanRegTensor;
            AscendC::MicroAPI::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8_IN_FP32);

            AscendC::MicroAPI::MaskReg cmpResult;
            AscendC::MicroAPI::MaskReg zeroMask;
            AscendC::MicroAPI::MaskReg p0;
            AscendC::MicroAPI::MaskReg p1;
            AscendC::MicroAPI::MaskReg p2;
            AscendC::MicroAPI::MaskReg preMaskScale;
            AscendC::MicroAPI::MaskReg maskHalf;
            preMaskScale = AscendC::MicroAPI::CreateMask<uint32_t>();
            maskHalf = AscendC::MicroAPI::CreateMask<uint16_t>();
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Float = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
            for (uint16_t i = 0; i < loopNumScale4NV; i++) {
                // preMaskScale = AscendC::MicroAPI::UpdateMask<uint16_t>(totalScaleInUB);
                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(max16, maxExpAddr, VL_FP32);

                AscendC::MicroAPI::Cast<float, T_X, castTraitHalf2Float>(
                    (AscendC::MicroAPI::RegTensor<float>&)max32, (AscendC::MicroAPI::RegTensor<T_X>&)max16,
                    preMaskScale);
                AscendC::MicroAPI::Compare<uint32_t, CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
                AscendC::MicroAPI::Compare<uint32_t, CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);

                AscendC::MicroAPI::Mul(
                    (AscendC::MicroAPI::RegTensor<float>&)max32, (AscendC::MicroAPI::RegTensor<float>&)max32,
                    (AscendC::MicroAPI::RegTensor<float>&)invMax, preMaskScale);
                AscendC::MicroAPI::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
                AscendC::MicroAPI::And(man32, max32, manMaskFP32, preMaskScale);

                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p0, exp32, zeroForAll, preMaskScale);
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::LT>(p1, exp32, Exp254, preMaskScale);
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p2, man32, zeroForAll, preMaskScale);
                AscendC::MicroAPI::MaskAnd(p0, p0, p1, preMaskScale);
                AscendC::MicroAPI::MaskAnd(p0, p0, p2, preMaskScale);

                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(p1, exp32, zeroForAll, preMaskScale);
                AscendC::MicroAPI::CompareScalar<uint32_t, CMPMODE::GT>(p2, man32, halfForMan, preMaskScale);
                AscendC::MicroAPI::MaskAnd(p1, p1, p2, preMaskScale);
                AscendC::MicroAPI::MaskOr(p0, p0, p1, preMaskScale);

                AscendC::MicroAPI::Adds(expAddOne32, exp32, 1, preMaskScale);
                AscendC::MicroAPI::Select(extractExp, expAddOne32, exp32, p0);
                AscendC::MicroAPI::Select<uint32_t>(extractExp, extractExp, fp8NanRegTensor, cmpResult);
                AscendC::MicroAPI::Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
                AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(expOut, extractExp);

                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK_B16>(
                    mxScaleLocalAddr, expOut, VL_FP32 / DIGIT_TWO, maskHalf);

                AscendC::MicroAPI::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);
                AscendC::MicroAPI::Sub(halfScale, scaleBias, extractExp, preMaskScale);
                AscendC::MicroAPI::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
                AscendC::MicroAPI::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);
                AscendC::MicroAPI::Pack<uint16_t, uint32_t, AscendC::MicroAPI::HighLowPart::LOWEST>(
                    recExpOut, halfScale);

                AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    halfScaleLocalAddr, recExpOut, VL_FP32, maskHalf);
            }
        }
        return;
    }

    __aicore__ inline void DeletePadData( //
        __ubuf__ int8_t* outLocalAddr, __ubuf__ int8_t* outBufferLocalAddr, uint16_t loopNum,
        uint32_t inputUpdateStride, uint32_t outputUpdateStride)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::UnalignReg uIn;
            AscendC::MicroAPI::UnalignReg uOut;
            AscendC::MicroAPI::RegTensor<int8_t> inputRegTensor;
            for (uint16_t i = 0; i < loopNum; i++) {
                AscendC::MicroAPI::DataCopyUnAlignPre(uIn, outBufferLocalAddr);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    inputRegTensor, uIn, outBufferLocalAddr, inputUpdateStride);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    outLocalAddr, inputRegTensor, uOut, outputUpdateStride);
                AscendC::MicroAPI::DataCopyUnAlignPost(outLocalAddr, uOut, 0);
            }
        }
        return;
    }

    __aicore__ inline void PadScaleData(
        __ubuf__ int8_t* scaleOutLocalAddr, __ubuf__ int8_t* scaleTmpBufLocalAddr, uint16_t loopNum,
        uint32_t inputUpdateStride)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::UnalignReg uIn;
            AscendC::MicroAPI::UnalignReg uOut;
            AscendC::MicroAPI::RegTensor<int8_t> inputRegTensor;
            uint32_t outputUpdateStride = inputUpdateStride + 1;

            for (uint16_t i = 0; i < loopNum; i++) {
                AscendC::MicroAPI::DataCopyUnAlignPre(uIn, scaleTmpBufLocalAddr);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    inputRegTensor, uIn, scaleTmpBufLocalAddr, inputUpdateStride);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    scaleOutLocalAddr, inputRegTensor, uOut, outputUpdateStride);
                AscendC::MicroAPI::DataCopyUnAlignPost(scaleOutLocalAddr, uOut, 0);
            }
        }
        return;
    }

    // __aicore__ inline void CopyOut(
    //     int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t usedFactorDim0, int64_t usedFactorDim1, int64_t
    //     isContainPad)
    // {
    //     LocalTensor<uint8_t> mxScaleLocal = outMxScaleQueue_.DeQue<uint8_t>();
    //     LocalTensor<uint8_t> outLocal = outYQueue_.DeQue<uint8_t>();
    //     DataCopyExtParams copyOutParamData = {0, 0, 0, 0, 0};
    //     copyOutParamData.blockCount = usedFactorDim0;
    //     copyOutParamData.blockLen = usedFactorDim1 * tilingData_->mxBlockSize;
    //     if (isContainPad == 1) {
    //         copyOutParamData.blockLen = ((usedFactorDim1 - 1) * tilingData_->mxBlockSize + tailDataCountNotAlign_);
    //     }
    //     copyOutParamData.srcStride = 0;
    //     copyOutParamData.dstStride = outputDataRowBytes_ - copyOutParamData.blockLen;

    //     DataCopyPad<uint8_t, PaddingMode::Compact>(
    //         yGm_[dim0LoopIdx * ubFactorDim0_ * outputDataRowBytes_ + dim1LoopIdx * ubFactorDim1_ *
    //         tilingData_->mxBlockSize], outLocal, copyOutParamData);

    //     DataCopyExtParams copyOutParamScale = {0, 0, 0, 0, 0};
    //     copyOutParamScale.blockCount = usedFactorDim0;
    //     copyOutParamScale.blockLen = usedFactorDim1;
    //     copyOutParamScale.srcStride = 0;
    //     copyOutParamScale.dstStride = tilingData_->numNMxBlockAligned - copyOutParamScale.blockLen;
    //     // PipeBarrier<PIPE_ALL>();
    //     DataCopyPad<uint8_t, PaddingMode::Compact>(
    //         workspaceGm_[dim0LoopIdx * ubFactorDim0_ * tilingData_->numNMxBlockAligned + dim1LoopIdx *
    //         ubFactorDim1_], mxScaleLocal, copyOutParamScale);

    //     outYQueue_.FreeTensor(outLocal);
    //     outMxScaleQueue_.FreeTensor(mxScaleLocal);
    //     return;
    // }

    // __aicore__ inline void ProcessDim1SplitNormalCore()
    // {
    //     LoopParamsFP8 runningParams;
    //     runningParams.runningBlockFactorDim0 = currentBlockFactorDim0_;
    //     runningParams.runningBlockFactorDim1 = blockFactorDim1ForSplitDim1_;
    //     runningParams.runningUbFactorDim1 = ubFactorDim1_;
    //     runningParams.runningUbFactorDim0 = ubFactorDim0_;
    //     runningParams.runningTailUbFactorDim1 = tailLoopBlockDim1ForSplitDim1_;
    //     runningParams.runningTailUbFactorDim0 = ubFactorDim0Tail_;
    //     runningParams.isPad = 0;
    //     CommonFlowProcess<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(runningParams);
    //     return;
    // }

    // __aicore__ inline void ProcessDim1SplitTailCore()
    // {
    //     LoopParamsFP8 runningParams;
    //     runningParams.runningBlockFactorDim0 = currentBlockFactorDim0_;
    //     runningParams.runningBlockFactorDim1 = tailBlockFactorDim1ForSplitDim1_;
    //     runningParams.runningUbFactorDim0 = ubFactorDim0_;
    //     runningParams.runningUbFactorDim1 = ubFactorDim1_;
    //     runningParams.runningTailUbFactorDim0 = ubFactorDim0Tail_;
    //     runningParams.runningTailUbFactorDim1 = tailLoopBlockTailCoreDim1ForSplitDim1_;
    //     runningParams.isPad = tilingData_->hasPad;
    //     CommonFlowProcess<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(runningParams);
    //     return;
    // }

    // __aicore__ inline void ProcessDim1Split()
    // {
    //     // 处理列方向切分尾块部分核
    //     if (((blockIdx_ + 1) % cutNumberForDim1_) == 0) {
    //         ProcessDim1SplitTailCore();
    //         return;
    //     }
    //     ProcessDim1SplitNormalCore();
    //     return;
    // }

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
    LocalTensor<T_X> rmsNormOutLocal_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inGammaQueue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inBetaQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outRstdQueue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inXQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outYQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outMxScaleQueue_;

    TBuf<QuePosition::VECCALC> rmsNormXSquareBuffer_;
    TBuf<QuePosition::VECCALC> rmsNormXReduceSumBuffer_;
    TBuf<QuePosition::VECCALC> rmsNormOutBuffer_; // y

    TBuf<QuePosition::VECCALC> maxExpBuffer_;
    TBuf<QuePosition::VECCALC> maxhalfScaleBuffer_;
    TBuf<QuePosition::VECCALC> outBuffer_;
    TBuf<QuePosition::VECCALC> scalePadBuffer_;

    // rms norm
    // int64_t tilingData_->numNMxBlockAligned = 0;
    // int64_t tilingData_->hasPad = 0;
    // int64_t tilingData_->numNMxBlockNum = 0;

    // mx quant
    // int64_t roundMode_ = 0;
    // int64_t tilingData_->mxBlockSize = 0;
    // int64_t dstType_ = 0;
    // int64_t tilingData_->scaleAlg = 0;

    // int64_t ubFactorDim0_ = 0; // ub最大处理的行数
    // int64_t ubFactorDim1_ = 0; // ub最大处理的列方向BLOCK数
    // int64_t ubFactorDim0Four_ = 0;

    // int64_t blockFactorDim0_ = 0; // 每个核的dim0方向循环次数
    // int64_t blockFactorDim1_ = 0; // 每个核的dim1列方向循环次数

    // int64_t blockFactorDim0Tail_ = 0; // 行方向尾部核数循环次数
    // int64_t ubFactorDim0Tail_ = 0;    // 行方向尾核尾循环行数

    int64_t blockIdx_ = 0;
    // int64_t totalCoreNum_ = 0;
    // int64_t tilingData_->usedCoreNum = 0;

    // int64_t coreDim0RowCount_ = 0;         // 每个核处理总行数
    // int64_t tailCoreDim1NotSplitDim1_ = 0; // 列方向尾块block数

    // int64_t currentBlockFactorDim0_ = 0;

    // int64_t tailDim0StartCoreIdx_ = 0;
    // int64_t inputRowBytes_ = 0; // 每行的字节数，用于计算srcStride
    // int64_t outputDataRowBytes_ = 0;
    // int64_t tilingData_->numNMxBlockAligned = 0;

    // int64_t isSplitDim1_ = 0; // 分核是否切分1轴

    // int64_t blockFactorDim1ForSplitDim1_ = 0;           // 切分dim1后非尾核循环次数
    // int64_t tailBlockFactorDim1ForSplitDim1_ = 0;       // 切分dim1后尾核循环次数
    // int64_t blockCountDim1EachCoreForSplitDim1_ = 0;    // 切分dim1后非尾核处理的总block数
    // int64_t tailLoopBlockDim1ForSplitDim1_ = 0;         // 切分dim1后非尾核尾循环block数
    // int64_t tailLoopBlockTailCoreDim1ForSplitDim1_ = 0; // 切分dim1后尾核尾循环block数

    // int64_t cutNumberForDim1_ = 0; // Dim1切成的份数
    // int64_t inputShapeDim1_ = 0;   // 尾轴shape大小
    uint16_t f8Emax_ = 0;
    uint32_t dtypeMax = 0;
    uint16_t elementAfterReduce_ = 0;

    // int64_t tailDataCountNotAlign_ = 0;
    // int64_t oneBlockCount_ = 0;
    uint32_t zeroForAll = 0x00000000;
    uint32_t Exp254 = 0x000000fe;
    uint32_t halfForMan = 0x00400000;
};
} // namespace RmsNormDynamicMxQuantNs

#endif // RMS_NORM_DYNAMIC_MX_QUANT_FULL_LOAD_GENERAL_H
