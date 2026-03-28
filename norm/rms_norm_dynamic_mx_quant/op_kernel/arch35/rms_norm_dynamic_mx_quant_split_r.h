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
 * \file rms_norm_dynamic_mx_quant_split_r.h
 * \brief RmsNorm dynamic mx quant split r template
 */
#ifndef RMS_NORM_DYNAMIC_MX_QUANT_SPLIT_R_H
#define RMS_NORM_DYNAMIC_MX_QUANT_SPLIT_R_H
#include "rms_norm_dynamic_mx_quant_common.h"

namespace RmsNormDynamicMxQuantNs {
using namespace AscendC;

template <typename T_X, typename T_GAMMA, typename T_Y, bool isOptimizeMode>
class RmsNormDynamicMxQuantSplitRGeneral {
public:
    __aicore__ inline RmsNormDynamicMxQuantSplitRGeneral(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mxScale, GM_ADDR rstd, GM_ADDR workspace,
        const RmsNormDynamicMxQuantSplitRTilingData* tilingData)
    {
        tilingData_ = tilingData;
        blockIdx_ = GetBlockIdx();

        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

        xGm_.SetGlobalBuffer((__gm__ T_X*)x);
        gammaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)gamma);
        betaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)beta);
        yGm_.SetGlobalBuffer((__gm__ uint8_t*)y);
        mxScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale);
        rstdGm_.SetGlobalBuffer((__gm__ float*)rstd);

        pipe_->InitBuffer(inQueueX_, DOUBLE_BUFFER_NUM, tilingData_->nFactor * sizeof(T_X));
        pipe_->InitBuffer(inQueueGamma_, DOUBLE_BUFFER_NUM, tilingData_->nFactor * sizeof(T_GAMMA));
        pipe_->InitBuffer(inQueueBeta_, DOUBLE_BUFFER_NUM, tilingData_->nFactor * sizeof(T_GAMMA));
        pipe_->InitBuffer(outQueueRstd_, DOUBLE_BUFFER_NUM, tilingData_->mFactor * sizeof(float));

        pipe_->InitBuffer(yBuffer_, tilingData_->nFactor * sizeof(T_X));
        pipe_->InitBuffer(xFp32Buf_, tilingData_->nFactor * sizeof(float));
        pipe_->InitBuffer(workLocalBuf_, NormCommon::ONCE_VECTOR_SIZE * sizeof(float));
        pipe_->InitBuffer(level1Buf_, NormCommon::ONCE_VECTOR_SIZE * sizeof(float));
        pipe_->InitBuffer(level2Buf_, NormCommon::ONCE_VECTOR_SIZE * sizeof(float));
        pipe_->InitBuffer(level3Buf_, NormCommon::ONCE_VECTOR_SIZE * sizeof(float));
        pipe_->InitBuffer(tempBuf_, V_LENGTH * sizeof(float));

        // quant
        pipe_->InitBuffer(normOutBuf_, tilingData_->nFactor * sizeof(T_X)); // tilingData_->nFactor 32 block对齐

        int64_t yOutBufSize = CeilAlign(tilingData_->mFactor, DIGIT_FOUR) * tilingData_->nFactor * sizeof(uint8_t);
        pipe_->InitBuffer(outQueueY_, DOUBLE_BUFFER, yOutBufSize);

        int64_t scaleBufSize = CeilAlign(tilingData_->mFactor * tilingData_->nFactor / 32 * sizeof(T_X), UB_BLOCK_SIZE);

        if (tilingData_->needPadScale) {
            pipe_->InitBuffer(mxScaleOutTmpBuffer_, scaleBufSize);
        }
        pipe_->InitBuffer(mxScaleOutQueue_, DOUBLE_BUFFER, scaleBufSize);
        pipe_->InitBuffer(maxExpBuffer_, scaleBufSize);
        pipe_->InitBuffer(maxhalfScaleBuffer_, scaleBufSize);

        if (tilingData_->needPadN) {
            int64_t yOutTmpBufSize = tilingData_->mFactor * tilingData_->nFactor * sizeof(uint8_t);
            pipe_->InitBuffer(yOutTmpBuffer_, yOutTmpBufSize);
        }

        if constexpr (IsSame<T_Y, fp8_e4m3fn_t>::value) {
            yDtypeEmax_ = FP8_E4M3_MAX_EXP;
            dtypeMax = FP8_E4M3_MAX;
        } else if constexpr (IsSame<T_Y, fp8_e5m2_t>::value) {
            yDtypeEmax_ = FP8_E5M2_MAX_EXP;
            dtypeMax = FP8_E5M2_MAX;
        } else if constexpr (IsSame<T_Y, fp4x2_e2m1_t>::value) {
            yDtypeEmax_ = FP4_E2M1_BF16_MAX_EXP;
        } else {
            yDtypeEmax_ = FP4_E1M2_MAX_EXP;
        }

        elementAfterReduce_ = Ops::Base::GetVRegSize() / UB_BLOCK_SIZE;
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= tilingData_->usedCoreNum) {
            return;
        }

        int64_t usedTailCores = blockIdx_ < tilingData_->mTailCores ? blockIdx_ : tilingData_->mTailCores;

        int64_t xGmOffset = (blockIdx_ * tilingData_->mPerCore + usedTailCores) * tilingData_->numN;
        int64_t rstdGmOffset = blockIdx_ * tilingData_->mPerCore + usedTailCores;
        int64_t mxScaleGmOffset =
            (blockIdx_ * tilingData_->mPerCore + usedTailCores) * tilingData_->nMxblockNumAlignedTwo;

        int64_t curM = tilingData_->mPerCore;
        curM = blockIdx_ < tilingData_->mTailCores ? (curM + 1) : curM;

        int64_t curMLoop = CeilDiv(curM, tilingData_->mFactor);
        int64_t mUbTail = curM - (curMLoop - 1) * tilingData_->mFactor;

        for (int64_t i = 0; i < curMLoop; i++) {
            int64_t curM = (i == (curMLoop - 1)) ? mUbTail : tilingData_->mFactor;
            int64_t xOffset = xGmOffset + i * tilingData_->mFactor * tilingData_->numN;
            int64_t rstdOffset = rstdGmOffset + i * tilingData_->mFactor;
            int64_t mxScaleOffset = mxScaleGmOffset + i * tilingData_->mFactor * tilingData_->nMxblockNumAlignedTwo;

            ComputeRmsNormAndQuant(curM, rstdOffset, xOffset, mxScaleOffset);
        }
    }

    __aicore__ inline void ComputeRmsNormAndQuant(
        int64_t curM, int64_t rstdOffset, int64_t xOffset, int64_t scaleOffset)
    {
        uint32_t colRepeats = CeilDiv(tilingData_->numN, (int64_t)tilingData_->nFactor);

        LocalTensor<float> rstdLocal = outQueueRstd_.AllocTensor<float>();
        Duplicate(rstdLocal, (float)0.0, tilingData_->mFactor);

        for (uint32_t row = 0; row < curM; row++) {
            uint32_t split = tilingData_->nLoop * tilingData_->nFactor;
            uint32_t colTail = tilingData_->numN - split;
            uint32_t tail = colTail % tilingData_->nFactor;
            uint32_t tailLoop = colTail / tilingData_->nFactor;
            uint32_t masterLoop = tail != 0 ? 1 : 0;
            masterLoop = tilingData_->nLoop - tailLoop - masterLoop;
            uint64_t offsets = xOffset + row * tilingData_->numN;
            ComputeFormer(offsets, rstdLocal, row, masterLoop, tailLoop, tail);
        }

        ComputeRstd(rstdLocal, tilingData_->epsilon, tilingData_->avgFactor, curM);

        for (uint32_t repeat = 0; repeat < colRepeats; repeat++) {
            uint32_t remain = tilingData_->numN - repeat * tilingData_->nFactor;
            uint32_t calColNum = Min(remain, tilingData_->nFactor);

            int64_t offsetX = xOffset + repeat * tilingData_->nFactor;
            int64_t offsetScale = scaleOffset + repeat * tilingData_->nFactor / 32;

            ComputeLatter(offsetX, offsetScale, curM, repeat, rstdLocal, calColNum);
        }

        outQueueRstd_.EnQue<float>(rstdLocal);
        CopyOutRstd(rstdOffset, curM);
    }

    /*!
     * rstd = 1 / sqrt(mean / n + epsilon)
     * @param rstdLocal store mean value Tensor
     * @param epsilon RmsNorm's attr
     * @param count The num of mean
     * @return void
     */
    __aicore__ inline void ComputeRstd(LocalTensor<float>& rstdLocal, float epsilon, float avgFactor, uint32_t count)
    {
        __local_mem__ float* rstdLocalAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();

        uint32_t calCount = count;
        uint32_t sreg = (uint32_t)calCount;
        uint16_t repeatTimes = CeilDivision(calCount, V_LENGTH);
        __VEC_SCOPE__
        {
            RegTensor<float> vReg, srcReg, dstReg;
            MaskReg maskReg;
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
                maskReg = UpdateMask<float>(sreg);
                DataCopy(srcReg, rstdLocalAddr + i * V_LENGTH);
                Muls(srcReg, srcReg, avgFactor, maskReg);
                Adds(dstReg, srcReg, epsilon, maskReg);
                Sqrt(vReg, dstReg, maskReg);
                Duplicate(srcReg, float(1.0), maskReg);
                Div(dstReg, srcReg, vReg, maskReg);
                DataCopy(rstdLocalAddr + i * V_LENGTH, dstReg, maskReg);
            }
        }
    }

private:
    __aicore__ inline void CopyInX(uint64_t offset, uint32_t count, uint32_t left = 0, uint32_t right = 0)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        DataCopyPadExtParams<T_X> padParams{
            true,                        // isPad
            static_cast<uint8_t>(left),  // leftPadding
            static_cast<uint8_t>(right), // rightPadding
            static_cast<T_X>(0.0)        // paddingValue
        };
        DataCopyImpl<T_X>(xLocal, xGm_[offset], 1, count, 0, 0, padParams);
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void ComputeFormerHandle(
        LocalTensor<float>& dstLocal, uint64_t srcOffset, uint64_t dstOffset, uint32_t count, uint32_t power)
    {
        uint32_t calCount = CeilAlign((uint64_t)(count * sizeof(T_X)), ALIGN_32_FACTOR) / sizeof(T_X);
        CopyInX(srcOffset, count, 0, calCount - count);
        LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
        LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
        LocalTensor<float> workLocal = workLocalBuf_.Get<float>();
        uint32_t calNum = CeilAlign((uint64_t)(count * sizeof(T_X)), ALIGN_512_FACTOR) / sizeof(T_X);
        if (calNum - calCount > 0) {
            Duplicate(xLocal[calCount], (T_X)0.0, calNum - calCount);
        }
        ComputeFormerImplV2(dstLocal, xLocal, workLocal, dstOffset, calNum, power);
        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void ComputeFormer(
        uint64_t xOffset, LocalTensor<float> dstLocal, uint32_t position, uint32_t masterLoop, uint32_t tailLoop,
        uint32_t tail)
    {
        uint64_t offset{xOffset};
        uint32_t loop = 0;
        uint32_t level1{0};
        uint32_t level2{0};
        uint32_t level3{0};
        LocalTensor<float> level1Local = level1Buf_.Get<float>();
        LocalTensor<float> level2Local = level2Buf_.Get<float>();
        LocalTensor<float> level3Local = level3Buf_.Get<float>();
        LocalTensor<float> tempLocal = tempBuf_.Get<float>();
        Duplicate(level1Local, (float)0.0, NormCommon::ONCE_VECTOR_SIZE);
        Duplicate(level2Local, (float)0.0, NormCommon::ONCE_VECTOR_SIZE);
        Duplicate(level3Local, (float)0.0, NormCommon::ONCE_VECTOR_SIZE);
        // stage1: 处理整尾块逻辑
        for (uint32_t repeat = 0; repeat < tailLoop; repeat++) {
            ComputeFormerHandle(tempLocal, offset, 0, tilingData_->nFactor, tilingData_->nFactor);
            offset += tilingData_->nFactor;

            ComputeFormerHandle(tempLocal, offset, 1, tilingData_->nFactor, tilingData_->nFactor);
            offset += tilingData_->nFactor;

            ComputeSum(level1Local, tempLocal, level1, SUM_COUNT);
            level1 += 1;
            ComputeMultiLevelReduce(level1Local, level2Local, level3Local, level1, level2, level3);
            loop += 1;
        }
        // stage2: 处理非整尾块逻辑
        if (tail > 0 && tail <= tilingData_->nFactor / CONST_FACTOR_2) {
            ComputeFormerHandle(
                tempLocal, offset, 0, tilingData_->nFactor / CONST_FACTOR_2 + tail,
                tilingData_->nFactor / CONST_FACTOR_2);
            offset += tilingData_->nFactor / CONST_FACTOR_2 + tail;

            ComputeFormerHandle(
                tempLocal, offset, 1, tilingData_->nFactor / CONST_FACTOR_2, tilingData_->nFactor / CONST_FACTOR_2);
            offset += tilingData_->nFactor / CONST_FACTOR_2;

            ComputeSum(level1Local, tempLocal, level1, SUM_COUNT);
        } else if (tail > tilingData_->nFactor / CONST_FACTOR_2) {
            ComputeFormerHandle(tempLocal, offset, 0, tilingData_->nFactor, tilingData_->nFactor);
            offset += tilingData_->nFactor;

            ComputeFormerHandle(tempLocal, offset, 1, tail, tilingData_->nFactor / CONST_FACTOR_2);
            offset += tail;

            ComputeSum(level1Local, tempLocal, level1, SUM_COUNT);
        }
        level1 += 1;
        ComputeMultiLevelReduce(level1Local, level2Local, level3Local, level1, level2, level3);
        loop += 1;
        // stage3: 处理主块逻辑
        for (uint32_t repeat = 0; repeat < masterLoop; repeat++) {
            ComputeFormerHandle(level1Local, offset, level1, tilingData_->nFactor, tilingData_->nFactor);
            offset += tilingData_->nFactor;
            level1 += 1;
            ComputeMultiLevelReduce(level1Local, level2Local, level3Local, level1, level2, level3);
            loop += 1;
        }
        ComputeMultiLevelRstd<false>(dstLocal, position, level1Local, level2Local, level3Local, level1, level2, level3);
    }

    __aicore__ inline void CopyInGammaBeta(uint32_t colRepeat, uint32_t calColNum)
    {
        DataCopyPadExtParams<T_GAMMA> padParams;
        padParams.isPad = false;
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = calColNum * sizeof(T_GAMMA);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        int64_t gammaOffset = colRepeat * tilingData_->nFactor;

        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma_.AllocTensor<T_GAMMA>();
        DataCopyPad(gammaLocal, gammaGm_[gammaOffset], copyParams, padParams);
        inQueueGamma_.EnQue(gammaLocal);

        if (tilingData_->hasInputBeta) {
            LocalTensor<T_GAMMA> betaLocal = inQueueBeta_.AllocTensor<T_GAMMA>();
            DataCopyPad(betaLocal, betaGm_[gammaOffset], copyParams, padParams);
            inQueueBeta_.EnQue(betaLocal);
        }
    }

    __aicore__ inline void ComputeLatter(
        int64_t offsetX, int64_t offsetScale, uint32_t calRowNum, uint32_t colRepeat, LocalTensor<float>& rstdLocal,
        uint32_t calColNum)
    {
        CopyInGammaBeta(colRepeat, calColNum);
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma_.DeQue<T_GAMMA>();
        LocalTensor<T_GAMMA> betaLocal;
        if (tilingData_->hasInputBeta) {
            betaLocal = inQueueBeta_.DeQue<T_GAMMA>();
        }

        bool isColTail = calColNum != tilingData_->nFactor;
        bool needPadScale = isColTail && tilingData_->needPadScale;
        bool needPadN = isColTail && tilingData_->needPadN;

        int64_t curNMxblockNum = (calColNum + tilingData_->mxBlockSize) / tilingData_->mxBlockSize;

        for (uint32_t row = 0; row < calRowNum; row++) {
            int64_t xOffset = offsetX + row * tilingData_->numN + colRepeat * tilingData_->nFactor;
            int64_t scaleOffset =
                offsetScale + row * tilingData_->nMxblockNumAlignedTwo + colRepeat * tilingData_->nFactor / 32;
            CopyInX(xOffset, calColNum);
            LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
            // LocalTensor<T_X> yLocal = outQueueY_.AllocTensor<T_X>();
            LocalTensor<T_X> normOutLocal = normOutBuf_.Get<T_X>();

            uint32_t calCount = CeilAlign((uint64_t)(calColNum * sizeof(T_X)), ALIGN_512_FACTOR) / sizeof(T_X);
            // ComputeLatterY<T_X, T_GAMMA>(xLocal, gammaLocal, normOutLocal, rstdLocal, row, calCount);

            if (tilingData_->needPadN && isColTail) {
                if (tilingData_->hasInputBeta) {
                    ComputeYWithPad<true>(xLocal, gammaLocal, betaLocal, rstdLocal, normOutLocal, 1, calColNum);
                } else {
                    ComputeYWithPad<false>(xLocal, gammaLocal, betaLocal, rstdLocal, normOutLocal, 1, calColNum);
                }
            } else {
                if (tilingData_->hasInputBeta) {
                    ComputeY<true>(xLocal, gammaLocal, betaLocal, rstdLocal, normOutLocal, 1);
                } else {
                    ComputeY<false>(xLocal, gammaLocal, betaLocal, rstdLocal, normOutLocal, 1);
                }
            }

            inQueueX_.FreeTensor(xLocal);
            // outQueueY_.EnQue<T_X>(normOutLocal);
            // CopyOutY(rowRepeat * tilingData_->mFactor + row, colRepeat, calColNum);

            // quant
#if (__NPU_ARCH__ == 3510)
            AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif

            if (tilingData_->roundMode == MODE_RINT) {
                ComputeMxQuantAndOutput<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
                    normOutLocal, 1, calColNum, curNMxblockNum, xOffset, scaleOffset, needPadScale, needPadN);
            } else if (tilingData_->roundMode == MODE_ROUND) {
                ComputeMxQuantAndOutput<RoundMode::CAST_TRUNC, RoundMode::CAST_ROUND>(
                    normOutLocal, 1, calColNum, curNMxblockNum, xOffset, scaleOffset, needPadScale, needPadN);
            } else if (tilingData_->roundMode == MODE_FLOOR) {
                ComputeMxQuantAndOutput<RoundMode::CAST_FLOOR, RoundMode::CAST_FLOOR>(
                    normOutLocal, 1, calColNum, curNMxblockNum, xOffset, scaleOffset, needPadScale, needPadN);
            }

#if (__NPU_ARCH__ == 3510)
            AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode_);
#endif
        }

        inQueueGamma_.FreeTensor(gammaLocal);
        if (tilingData_->hasInputBeta) {
            inQueueBeta_.FreeTensor(betaLocal);
        }
    }

    template <bool hasInputBeta = false>
    __aicore__ inline void ComputeY(
        LocalTensor<T_X> xLocal, LocalTensor<T_GAMMA> gammaLocal, LocalTensor<T_GAMMA> betaLocal,
        LocalTensor<float> rstdLocal, LocalTensor<T_X> yLocal, int64_t curM)
    {
        __local_mem__ T_X* xLocalAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaLocalUbAddr = (__local_mem__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* betaLocalUbAddr;
        if constexpr (hasInputBeta) {
            betaLocalUbAddr = (__local_mem__ T_GAMMA*)betaLocal.GetPhyAddr();
        }

        __local_mem__ float* rstdLocalUbAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_X* yLocalUbAddr = (__local_mem__ T_X*)yLocal.GetPhyAddr();
        uint32_t vl_fp32 = static_cast<uint16_t>(VL_FP32);
        uint32_t nNum = static_cast<uint32_t>(tilingData_->nfactor);
        uint16_t mloops = static_cast<uint16_t>(curM);
        uint16_t nloops = static_cast<uint16_t>(CeilDiv(nNum, VL_FP32));
        uint32_t xInputStride = static_cast<uint32_t>(tilingData_->nfactor);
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
                    LoadTensorForDtypeT<T_X>(xLocalAddr, xReg, pregMask, xElemOffset);

                    Mul(yReg, xReg, RstdReg, pregMask);
                    LoadTensorForDtypeT<T_GAMMA>(gammaLocalUbAddr, gammaReg, pregMask, gammaElemOffset);
                    Mul(yReg, yReg, gammaReg, pregMask);
                    if constexpr (hasInputBeta) {
                        LoadTensorForDtypeT<T_GAMMA>(betaLocalUbAddr, betaReg, pregMask, gammaElemOffset);
                        Add(yReg, yReg, betaReg, pregMask);
                    }

                    StoreTensorForDtypeT(yLocalUbAddr, yReg, pregMask, xElemOffset);
                }
            }
        }
    }

    template <bool hasInputBeta = false>
    __aicore__ inline void ComputeYWithPad(
        LocalTensor<T_X> xLocal, LocalTensor<T_GAMMA> gammaLocal, LocalTensor<T_GAMMA> betaLocal,
        LocalTensor<float> rstdLocal, LocalTensor<T_X> yLocal, int64_t curM, int64_t curN)
    {
        __local_mem__ T_X* xLocalAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaLocalUbAddr = (__local_mem__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* betaLocalUbAddr;
        if constexpr (hasInputBeta) {
            betaLocalUbAddr = (__local_mem__ T_GAMMA*)betaLocal.GetPhyAddr();
        }

        __local_mem__ float* rstdLocalUbAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_X* yLocalUbAddr = (__local_mem__ T_X*)yLocal.GetPhyAddr();
        uint32_t vl_fp32 = static_cast<uint16_t>(VL_FP32);
        uint32_t nNum = static_cast<uint32_t>(curN);
        uint16_t mloops = static_cast<uint16_t>(curM);
        uint16_t nloops = static_cast<uint16_t>(nNum / VL_FP32);
        uint32_t nTail = nNum - nloops * VL_FP32;
        uint32_t padNum = tilingData_->totalNMxBlockAligned - tilingData_->numN;
        uint32_t lastLoopN = nTail + padNum; // <= 32
        uint32_t xInputStride = static_cast<uint32_t>(tilingData_->nFactor);
        uint32_t yOutputStride = static_cast<uint32_t>(tilingData_->nTailMxblockAligned);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> RstdReg;
            RegTensor<float> gammaReg;
            RegTensor<float> betaReg;
            RegTensor<float> yReg;

            MaskReg pregMask;

            RegTensor<float> xRegLast;
            RegTensor<float> gammaRegLast;
            RegTensor<float> betaRegLast;
            RegTensor<float> yRegLast;
            RegTensor<float> zeroReg;
            MaskReg pregLastLoopMask;
            MaskReg pregTailMask;
            for (uint16_t i = 0; i < mloops; i++) {
                uint32_t sreg = nNum;
                uint32_t sregTail = nTail;
                uint32_t sregLastLoop = lastLoopN;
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

                // last loop
                pregLastLoopMask = UpdateMask<float>(sregLastLoop);
                pregTailMask = UpdateMask<float>(sregTail);

                uint32_t gammaLastOffset = nloops * vl_fp32;
                uint32_t xLastOffset = i * xInputStride + gammaLastOffset;
                uint32_t yLastOffset = i * yOutputStride + gammaLastOffset;
                LoadTensorForDtypeT<T_X>(xLocalAddr, xRegLast, pregTailMask, xLastOffset);
                Mul(yRegLast, xRegLast, RstdReg, pregTailMask);
                LoadTensorForDtypeT<T_GAMMA>(gammaLocalUbAddr, gammaRegLast, pregTailMask, gammaLastOffset);
                Mul<float, MaskMergeMode::ZEROING>(yRegLast, yRegLast, gammaRegLast, pregTailMask);
                if constexpr (hasInputBeta) {
                    LoadTensorForDtypeT<T_GAMMA>(betaLocalUbAddr, betaRegLast, pregTailMask, gammaLastOffset);
                    Add<float, MaskMergeMode::ZEROING>(yRegLast, yRegLast, betaRegLast, pregTailMask);
                }

                StoreTensorForDtypeT(yLocalUbAddr, yRegLast, pregLastLoopMask, yLastOffset);
            }
        }
    }

    // __aicore__ inline void CopyOutY(uint32_t curRow, uint32_t curCol, uint32_t calColNum)
    // {
    //     LocalTensor<T_X> yLocal = outQueueY_.DeQue<T_X>();
    //     DataCopyImpl<T_X>(yGm_[curRow * tilingData_->numN + curCol * tilingData_->nFactor], yLocal, 1, calColNum, 0,
    //     0); outQueueY_.FreeTensor(yLocal);
    // }

    __aicore__ inline void CopyOutRstd(uint32_t rstdOffset, uint32_t calRowNum)
    {
        LocalTensor<float> rstdLocal = outQueueRstd_.DeQue<float>();
        DataCopyImpl<float>(rstdGm_[rstdOffset], rstdLocal, 1, calRowNum, 0, 0);
        outQueueRstd_.FreeTensor(rstdLocal);
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeMxQuantAndOutput(
        LocalTensor<T_X> yLocal, int64_t curM, int64_t curN, int64_t curNMxblockNum, int64_t xOffset,
        int64_t scaleOutOffset, bool needPadScale, bool needPadN)
    {
        LocalTensor<uint16_t> maxExpLocal = maxExpBuffer_.Get<uint16_t>();
        uint32_t totalScaleInUB = curM * curNMxblockNum;
        uint32_t totalCountInUB = curM * curNMxblockNum * tilingData_->mxBlockSize;
        uint16_t loopNum = (totalCountInUB + VL_B16 * DIGIT_TWO - 1) / (VL_B16 * DIGIT_TWO);
        uint16_t loopNumScale = (totalScaleInUB + VL_B16 - 1) / VL_B16;
        uint16_t loopNumScale4NV = (totalScaleInUB + VL_FP32 - 1) / VL_FP32;

        auto srcAddr = reinterpret_cast<__ubuf__ T_X*>(yLocal.GetPhyAddr());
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

        if constexpr (IsSame<T_Y, fp4x2_e2m1_t>::value || IsSame<T_Y, fp4x2_e1m2_t>::value) {
            ComputeMaxExpOCP(srcAddr, maxExpAddr, totalCountInUB, loopNum);
            ComputeScaleOCP(maxExpAddr, padMxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale);
        } else {
            if (tilingData_->scaleAlg == 0) {
                ComputeMaxExpOCP(srcAddr, maxExpAddr, totalCountInUB, loopNum);
                ComputeScaleOCP(maxExpAddr, padMxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale);
            } else {
                ComputeMaxExpcuBLAS(srcAddr, maxExpAddr, totalCountInUB, loopNum);
                ComputeScalecuBLAS(
                    maxExpAddr, padMxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale4NV);
            }
        }

        if (needPadScale) {
            auto tmpLocal = reinterpret_cast<__ubuf__ int8_t*>(padMxScaleLocal.GetPhyAddr());
            auto dstLocal = reinterpret_cast<__ubuf__ int8_t*>(mxScaleLocal.GetPhyAddr());
            PadScaleData(dstLocal, tmpLocal, curM);
            PipeBarrier<PIPE_V>();
        }

        srcAddr = reinterpret_cast<__ubuf__ T_X*>(yLocal.GetPhyAddr());
        halfScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(halfScaleLocal.GetPhyAddr());

        if constexpr (IsSame<T_Y, fp4x2_e2m1_t>::value || IsSame<T_Y, fp4x2_e1m2_t>::value) {
            if (needPadN) {
                LocalTensor<int8_t> outBufferLocal = yOutTmpBuffer_.Get<int8_t>();
                auto outBufferLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufferLocal.GetPhyAddr());
                if constexpr (isOptimizeMode) {
                    ComputeDataMxfp4Optimize<toBf16RoundMode, roundMode>(
                        srcAddr, halfScaleLocalAddr, outBufferLocalAddr, totalCountInUB, loopNum);
                } else {
                    ComputeDataMxfp4General<toBf16RoundMode, roundMode>(
                        srcAddr, halfScaleLocalAddr, outBufferLocalAddr, totalCountInUB, loopNum);
                }

                outBufferLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufferLocal.GetPhyAddr());
                DeletePadData(outLocalAddr, outBufferLocalAddr, curM);
            } else {
                if constexpr (isOptimizeMode) {
                    ComputeDataMxfp4Optimize<toBf16RoundMode, roundMode>(
                        srcAddr, halfScaleLocalAddr, outLocalAddr, totalCountInUB, loopNum);
                } else {
                    ComputeDataMxfp4General<toBf16RoundMode, roundMode>(
                        srcAddr, halfScaleLocalAddr, outLocalAddr, totalCountInUB, loopNum);
                }
            }
        } else {
            if (needPadN) {
                LocalTensor<int8_t> outBufferLocal = yOutTmpBuffer_.Get<int8_t>();
                auto outBufferLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufferLocal.GetPhyAddr());
                ComputeData<toBf16RoundMode, roundMode>(
                    srcAddr, halfScaleLocalAddr, outBufferLocalAddr, totalCountInUB, loopNum);

                outBufferLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outBufferLocal.GetPhyAddr());
                DeletePadData(outLocalAddr, outBufferLocalAddr, curM);
            } else {
                ComputeData<toBf16RoundMode, roundMode>(
                    srcAddr, halfScaleLocalAddr, outLocalAddr, totalCountInUB, loopNum);
            }
        }

        yOutQueue_.EnQue(outLocal);
        mxScaleOutQueue_.EnQue(mxScaleLocal);

        int64_t nMxblockNum = curNMxblockNum;
        if (needPadScale) {
            nMxblockNum = nMxblockNum + 1;
        }
        CopyOutScaleAndY(xOffset, scaleOutOffset, curM, curN, nMxblockNum);
    }

    __aicore__ inline void CopyOutScaleAndY(
        int64_t xOffset, int64_t scaleOutOffset, int64_t curM, int64_t curN, int64_t curNMxblockNum)
    {
        LocalTensor<uint8_t> outLocal = yOutQueue_.DeQue<uint8_t>();
        DataCopyExtParams copyOutParamData = {0, 0, 0, 0, 0};
        copyOutParamData.blockCount = curM;
        if constexpr (IsSame<T_Y, fp4x2_e2m1_t>::value || IsSame<T_Y, fp4x2_e1m2_t>::value) {
            copyOutParamData.blockLen = curN / 2;
        } else {
            copyOutParamData.blockLen = curN;
        }

        copyOutParamData.srcStride = 0;
        if constexpr (IsSame<T_Y, fp4x2_e2m1_t>::value || IsSame<T_Y, fp4x2_e1m2_t>::value) {
            copyOutParamData.dstStride = tilingData_->numN / 2 - copyOutParamData.blockLen;
        } else {
            copyOutParamData.dstStride = tilingData_->numN - copyOutParamData.blockLen;
        }

        if constexpr (IsSame<T_Y, fp4x2_e2m1_t>::value || IsSame<T_Y, fp4x2_e1m2_t>::value) {
            DataCopyPad<uint8_t, PaddingMode::Compact>(yGm_[xOffset / 2], outLocal, copyOutParamData);
        } else {
            DataCopyPad<uint8_t, PaddingMode::Compact>(yGm_[xOffset], outLocal, copyOutParamData);
        }
        yOutQueue_.FreeTensor(outLocal);

        LocalTensor<uint8_t> mxScaleLocal = mxScaleOutQueue_.DeQue<uint8_t>();
        DataCopyExtParams copyOutParamScale = {0, 0, 0, 0, 0};
        copyOutParamScale.blockCount = curM;
        copyOutParamScale.blockLen = curNMxblockNum;
        copyOutParamScale.srcStride = 0;
        copyOutParamScale.dstStride = tilingData_->nMxblockNumAlignedTwo - copyOutParamScale.blockLen;

        DataCopyPad<uint8_t, PaddingMode::Compact>(mxScaleGm_[scaleOutOffset], mxScaleLocal, copyOutParamScale);
        mxScaleOutQueue_.FreeTensor(mxScaleLocal);
    }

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

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeDataMxfp4Optimize(
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr, __ubuf__ int8_t* outLocalAddr,
        uint32_t totalCountInUB, uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::MaskReg dataMask1;
            AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0Convert;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1Convert;
            MicroAPI::RegTensor<float> halfScaleForMulFP32;
            MicroAPI::RegTensor<float> vdExp0ZeroFP32;
            MicroAPI::RegTensor<float> vdExp0OneFP32;
            MicroAPI::RegTensor<float> vdExp1ZeroFP32;
            MicroAPI::RegTensor<float> vdExp1OneFP32;
            MicroAPI::RegTensor<bfloat16_t> vdExp0ZeroBF16;
            MicroAPI::RegTensor<bfloat16_t> vdExp0OneBF16;
            MicroAPI::RegTensor<bfloat16_t> vdExp1ZeroBF16;
            MicroAPI::RegTensor<bfloat16_t> vdExp1OneBF16;

            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1BF16;

            AscendC::MicroAPI::RegTensor<T_Y> vdExp0FP4;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp1FP4;

            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp0FP4;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp1FP4;

            MicroAPI::MaskReg dataMaskB16 = MicroAPI::CreateMask<half>();
            MicroAPI::MaskReg dataMaskB32 = MicroAPI::CreateMask<float>();

            static constexpr AscendC::MicroAPI::CastTrait castTrait = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
                AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, toBf16RoundMode};
            static constexpr MicroAPI::CastTrait castTraitF16toFp32Zero = {
                MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
                RoundMode::UNKNOWN};
            static constexpr MicroAPI::CastTrait castTraitF16toFp32One = {
                MicroAPI::RegLayout::ONE, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING,
                RoundMode::UNKNOWN};
            static constexpr MicroAPI::CastTrait castTraitFp32toBF16 = {
                MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING, roundMode};
            for (uint16_t i = 0; i < loopNum; i++) {
                dataMask1 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                    halfScaleForMul, halfScaleLocalAddr, elementAfterReduce_);

                if constexpr (IsSameType<T_X, half>::value) {
                    MicroAPI::Cast<float, bfloat16_t, castTraitF16toFp32Zero>(
                        halfScaleForMulFP32, (MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMaskB16);

                    // vdExp0
                    MicroAPI::Cast<float, T_X, castTraitF16toFp32Zero>(vdExp0ZeroFP32, vdExp0, dataMaskB16);
                    MicroAPI::Cast<float, T_X, castTraitF16toFp32One>(vdExp0OneFP32, vdExp0, dataMaskB16);

                    MicroAPI::Mul(vdExp0ZeroFP32, vdExp0ZeroFP32, halfScaleForMulFP32, dataMaskB32);
                    MicroAPI::Mul(vdExp0OneFP32, vdExp0OneFP32, halfScaleForMulFP32, dataMaskB32);
                    ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp0ZeroFP32);
                    ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp0OneFP32);
                    AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        vdExp0ZeroBF16, vdExp0ZeroFP32, dataMaskB32);
                    AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        vdExp0OneBF16, vdExp0OneFP32, dataMaskB32);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)vdExp0ZeroBF16, (MicroAPI::RegTensor<uint32_t>&)vdExp0ZeroBF16);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)vdExp0OneBF16, (MicroAPI::RegTensor<uint32_t>&)vdExp0OneBF16);
                    MicroAPI::Interleave(vdExp0ZeroBF16, vdExp0OneBF16, vdExp0ZeroBF16, vdExp0OneBF16);

                    // vdExp1
                    MicroAPI::Cast<float, T_X, castTraitF16toFp32Zero>(vdExp1ZeroFP32, vdExp1, dataMaskB16);
                    MicroAPI::Cast<float, T_X, castTraitF16toFp32One>(vdExp1OneFP32, vdExp1, dataMaskB16);

                    MicroAPI::Mul(vdExp1ZeroFP32, vdExp1ZeroFP32, halfScaleForMulFP32, dataMaskB32);
                    MicroAPI::Mul(vdExp1OneFP32, vdExp1OneFP32, halfScaleForMulFP32, dataMaskB32);
                    ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp1ZeroFP32);
                    ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp1OneFP32);
                    AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        vdExp1ZeroBF16, vdExp1ZeroFP32, dataMaskB32);
                    AscendC::MicroAPI::Cast<bfloat16_t, float, castTraitFp32toBF16>(
                        vdExp1OneBF16, vdExp1OneFP32, dataMaskB32);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)vdExp1ZeroBF16, (MicroAPI::RegTensor<uint32_t>&)vdExp1ZeroBF16);
                    MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                        (MicroAPI::RegTensor<uint16_t>&)vdExp1OneBF16, (MicroAPI::RegTensor<uint32_t>&)vdExp1OneBF16);
                    MicroAPI::Interleave(vdExp1ZeroBF16, vdExp1OneBF16, vdExp1ZeroBF16, vdExp1OneBF16);

                    AscendC::MicroAPI::Interleave(vdExp0ZeroBF16, vdExp1ZeroBF16, vdExp0ZeroBF16, vdExp1ZeroBF16);
                    AscendC::MicroAPI::Cast<T_Y, bfloat16_t, castTrait>(vdExp0FP4, vdExp0ZeroBF16, dataMask1);
                    AscendC::MicroAPI::Cast<T_Y, bfloat16_t, castTrait>(vdExp1FP4, vdExp1ZeroBF16, dataMask1);
                } else {
                    AscendC::MicroAPI::Mul(
                        vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
                    AscendC::MicroAPI::Cast<T_Y, T_X, castTrait>(vdExp0FP4, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<T_Y, T_X, castTrait>(vdExp1FP4, vdExp1, dataMask1);
                }

                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
            }
        }
        return;
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeDataMxfp4General(
        __ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr, __ubuf__ int8_t* outLocalAddr,
        uint32_t totalCountInUB, uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::MaskReg dataMask1;
            AscendC::MicroAPI::RegTensor<uint16_t> halfScaleForMul;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1;
            AscendC::MicroAPI::RegTensor<T_X> vdExp0Convert;
            AscendC::MicroAPI::RegTensor<T_X> vdExp1Convert;

            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp0BF16;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdExp1BF16;

            AscendC::MicroAPI::RegTensor<T_Y> vdExp0FP4;
            AscendC::MicroAPI::RegTensor<T_Y> vdExp1FP4;

            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp0FP4;
            AscendC::MicroAPI::RegTensor<bfloat16_t> vdBF16Exp1FP4;
            static constexpr AscendC::MicroAPI::CastTrait castTrait = {
                AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, roundMode};
            static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
                AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
                AscendC::MicroAPI::MaskMergeMode::ZEROING, toBf16RoundMode};
            for (uint16_t i = 0; i < loopNum; i++) {
                dataMask1 = AscendC::MicroAPI::UpdateMask<T_X>(totalCountInUB);
                AscendC::MicroAPI::DataCopy<
                    T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
                AscendC::MicroAPI::DataCopy<
                    uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::LoadDist::DIST_E2B_B16>(
                    halfScaleForMul, halfScaleLocalAddr, elementAfterReduce_);

                if constexpr (IsSameType<T_X, half>::value) {
                    if constexpr (roundMode == RoundMode::CAST_RINT) {
                        FP16Convert<T_Y>(vdExp0, vdExp0, dataMask1);
                        FP16Convert<T_Y>(vdExp1, vdExp1, dataMask1);
                    }
                    AscendC::MicroAPI::Cast<bfloat16_t, T_X, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<bfloat16_t, T_X, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp0BF16, vdExp0BF16, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp1BF16, vdExp1BF16, (AscendC::MicroAPI::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Interleave(vdExp0BF16, vdExp1BF16, vdExp0BF16, vdExp1BF16);
                    AscendC::MicroAPI::Cast<T_Y, bfloat16_t, castTrait>(vdExp0FP4, vdExp0BF16, dataMask1);
                    AscendC::MicroAPI::Cast<T_Y, bfloat16_t, castTrait>(vdExp1FP4, vdExp1BF16, dataMask1);

                } else {
                    AscendC::MicroAPI::Mul(
                        vdExp0, vdExp0, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Mul(
                        vdExp1, vdExp1, (AscendC::MicroAPI::RegTensor<T_X>&)halfScaleForMul, dataMask1);
                    AscendC::MicroAPI::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
                    AscendC::MicroAPI::Cast<T_Y, T_X, castTrait>(vdExp0FP4, vdExp0, dataMask1);
                    AscendC::MicroAPI::Cast<T_Y, T_X, castTrait>(vdExp1FP4, vdExp1, dataMask1);
                }

                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
                AscendC::MicroAPI::DataCopy<
                    int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                    AscendC::MicroAPI::StoreDist::DIST_PACK4_B32>(
                    outLocalAddr, (AscendC::MicroAPI::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
            }
        }
        return;
    }

    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeFP4FromHalf(MicroAPI::RegTensor<float>& Reg)
    {
        MicroAPI::MaskReg pregAll32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg zeroMask;
        MicroAPI::MaskReg specialMask;
        MicroAPI::MaskReg negInfMask;

        MicroAPI::RegTensor<int32_t> negZero;
        MicroAPI::RegTensor<int32_t> maxExpFP32;
        MicroAPI::RegTensor<int32_t> exp0FP32;
        MicroAPI::RegTensor<int32_t> exp1FP32;

        MicroAPI::Duplicate(negZero, NEG_ZERO);
        MicroAPI::Compare<int32_t, CMPMODE::EQ>(negInfMask, (MicroAPI::RegTensor<int32_t>&)Reg, negZero, pregAll32);
        if constexpr (IsSameType<T_Y, fp4x2_e1m2_t>::value) {
            MicroAPI::Muls(Reg, Reg, FOUR, pregAll32);
            MicroAPI::CompareScalar<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
            MicroAPI::Truncate<float, roundMode>(Reg, Reg, pregAll32);
            MicroAPI::Muls(Reg, Reg, ONE_FOURTH, pregAll32);
        } else {
            MicroAPI::Duplicate(maxExpFP32, MAX_EXP_FOR_FP32);
            MicroAPI::And(exp0FP32, (MicroAPI::RegTensor<int32_t>&)Reg, maxExpFP32, pregAll32);
            MicroAPI::ShiftRights(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
            MicroAPI::Adds(exp0FP32, exp0FP32, FP32_BIAS_NEG, pregAll32);
            MicroAPI::Maxs(exp0FP32, exp0FP32, 0, pregAll32);
            MicroAPI::Adds(exp0FP32, exp0FP32, NEG_ONE, pregAll32);
            MicroAPI::Muls(exp1FP32, exp0FP32, NEG_ONE, pregAll32);
            MicroAPI::Adds(exp1FP32, exp1FP32, FP32_BIAS, pregAll32);
            MicroAPI::ShiftLefts(exp1FP32, exp1FP32, SHR_NUM_FOR_FP32, pregAll32);

            MicroAPI::Mul(Reg, Reg, (MicroAPI::RegTensor<float>&)exp1FP32, pregAll32);
            MicroAPI::Adds(exp0FP32, exp0FP32, FP32_BIAS, pregAll32);
            MicroAPI::ShiftLefts(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
            MicroAPI::CompareScalar<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
            MicroAPI::Truncate<float, roundMode>(Reg, Reg, pregAll32);
            MicroAPI::Mul(Reg, Reg, (MicroAPI::RegTensor<float>&)exp0FP32, pregAll32);
        }
        MicroAPI::CompareScalar<float, CMPMODE::EQ>(zeroMask, Reg, 0, pregAll32);
        MicroAPI::MaskAnd(zeroMask, specialMask, zeroMask, pregAll32);
        MicroAPI::MaskOr(zeroMask, negInfMask, zeroMask, pregAll32);
        MicroAPI::Select<int32_t>(
            (MicroAPI::RegTensor<int32_t>&)Reg, negZero, (MicroAPI::RegTensor<int32_t>&)Reg, zeroMask);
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
            AscendC::MicroAPI::Duplicate(maxExpValue, yDtypeEmax_);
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

    __aicore__ inline void DeletePadData(__ubuf__ int8_t* outLocalAddr, __ubuf__ int8_t* inLocalAddr, uint16_t curM)
    {
        uint16_t mloops = static_cast<uint16_t>(curM);
        uint32_t vl_b8 = static_cast<uint32_t>(VECTOR_LENGTH);
        uint32_t nNum = static_cast<uint32_t>(tilingData_->numN);
        uint32_t inStride = static_cast<uint32_t>(tilingData_->totalNMxBlockNum * tilingData_->mxBlockSize);
        if constexpr (IsSame<T_Y, fp4x2_e2m1_t>::value || IsSame<T_Y, fp4x2_e1m2_t>::value) {
            nNum = nNum / 2;
            inStride = inStride / 2;
        }
        uint16_t nloops = static_cast<uint16_t>(CeilDiv(nNum, vl_b8));
        uint32_t remain = nNum - (nloops - 1) * vl_b8;

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::UnalignReg uIn;
            AscendC::MicroAPI::UnalignReg uOut;
            AscendC::MicroAPI::RegTensor<int8_t> inputRegTensor;

            for (uint16_t i = 0; i < mloops; i++) {
                __ubuf__ int8_t* currInAddr = inLocalAddr + i * inStride;
                __ubuf__ int8_t* currOutAddr = outLocalAddr + i * nNum;
                for (uint16_t j = 0; j < static_cast<uint16_t>(nloops - 1); j++) {
                    AscendC::MicroAPI::DataCopyUnAlignPre(uIn, currInAddr);
                    AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                        inputRegTensor, uIn, currInAddr, vl_b8);
                    AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                        currOutAddr, inputRegTensor, uOut, vl_b8);
                    AscendC::MicroAPI::DataCopyUnAlignPost(currOutAddr, uOut, 0);
                }

                AscendC::MicroAPI::DataCopyUnAlignPre(uIn, currInAddr);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    inputRegTensor, uIn, currInAddr, remain);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    currOutAddr, inputRegTensor, uOut, remain);
                AscendC::MicroAPI::DataCopyUnAlignPost(currOutAddr, uOut, 0);
            }
        }
        return;
    }

    __aicore__ inline void PadScaleData(__ubuf__ int8_t* outLocalAddr, __ubuf__ int8_t* inLocalAddr, uint16_t curM)
    {
        uint16_t mloops = static_cast<uint16_t>(curM);
        uint32_t vl_b8 = static_cast<uint32_t>(VECTOR_LENGTH);
        uint32_t nNum = static_cast<uint32_t>(tilingData_->totalNMxBlockNum);
        uint16_t nloops = static_cast<uint16_t>(CeilDiv(nNum, vl_b8));
        uint32_t outStride = static_cast<uint32_t>(nNum + 1);
        uint32_t remain = nNum - (nloops - 1) * vl_b8;

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::UnalignReg uIn;
            AscendC::MicroAPI::UnalignReg uOut;
            AscendC::MicroAPI::RegTensor<int8_t> inputRegTensor;
            AscendC::MicroAPI::RegTensor<int8_t> zeroRegTensor;
            AscendC::MicroAPI::Duplicate<int8_t>(zeroRegTensor, 0);
            for (uint16_t i = 0; i < mloops; i++) {
                __ubuf__ int8_t* currInAddr = inLocalAddr + i * nNum;
                __ubuf__ int8_t* currOutAddr = outLocalAddr + i * outStride;
                for (uint16_t j = 0; j < static_cast<uint16_t>(nloops - 1); j++) {
                    AscendC::MicroAPI::DataCopyUnAlignPre(uIn, currInAddr);
                    AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                        inputRegTensor, uIn, currInAddr, vl_b8);
                    AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                        currOutAddr, inputRegTensor, uOut, vl_b8);
                    AscendC::MicroAPI::DataCopyUnAlignPost(currOutAddr, uOut, 0);
                }

                AscendC::MicroAPI::DataCopyUnAlignPre(uIn, currInAddr);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    inputRegTensor, uIn, currInAddr, remain);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    currOutAddr, inputRegTensor, uOut, remain);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    currOutAddr, zeroRegTensor, uOut, 1);
                AscendC::MicroAPI::DataCopyUnAlignPost(currOutAddr, uOut, 0);
            }
        }
        return;
    }

private:
    TPipe* pipe_;
    const RmsNormDynamicMxQuantSplitRTilingData* tilingData_;

    // norm
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueGamma_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueBeta_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueueRstd_;
    TBuf<TPosition::VECCALC> xFp32Buf_;
    TBuf<TPosition::VECCALC> workLocalBuf_;
    TBuf<TPosition::VECCALC> level1Buf_;
    TBuf<TPosition::VECCALC> level2Buf_;
    TBuf<TPosition::VECCALC> level3Buf_;
    TBuf<TPosition::VECCALC> tempBuf_;
    TBuf<TPosition::VECCALC> normOutBuf_;

    // quant
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueueY_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> mxScaleOutQueue_;
    TBuf<QuePosition::VECCALC> maxExpBuffer_;
    TBuf<QuePosition::VECCALC> maxhalfScaleBuffer_;
    TBuf<QuePosition::VECCALC> yOutTmpBuffer_;
    TBuf<QuePosition::VECCALC> mxScaleOutTmpBuffer_;

    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_GAMMA> gammaGm_;
    GlobalTensor<T_GAMMA> betaGm_;
    GlobalTensor<float> rstdGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> mxScaleGm_;

    int64_t blockIdx_ = 0;
    uint16_t yDtypeEmax_ = 0;
    uint32_t dtypeMax = 0;
    uint16_t elementAfterReduce_ = 0;
    uint32_t zeroForAll = 0x00000000;
    uint32_t Exp254 = 0x000000fe;
    uint32_t halfForMan = 0x00400000;
#if (__NPU_ARCH__ == 3510)
    int64_t oriOverflowMode_ = 0; // 存储原始SPR配置
#endif
};
} // namespace RmsNormDynamicMxQuantNs
#endif // OPS_BUILT_IN_TBE_IMPL_ASCENDC_RMS_NORM_REGBASE_SPLIT_D_H