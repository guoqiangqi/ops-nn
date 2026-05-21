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
 * \file add_rms_norm_dynamic_quant_regbase_single_row.h
 * \brief SingleRow kernel for Ascend950. Uses 910B-style UB layout and buffer reuse,
 *        with Regbase VEC_SCOPE compute. Replaces the NORMAL template (TILING_KEY=100).
 */

#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SINGLE_ROW_H_
#define ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SINGLE_ROW_H_

#include "add_rms_norm_dynamic_quant_regbase_common.h"

namespace AddRmsNormDynamicQuant {

template <typename T_X, typename T_Y>
class KernelAddRmsNormDynamicQuantRegbaseSingleRow {
using T_SMOOTH_SCALE = T_X;

public:
    __aicore__ inline KernelAddRmsNormDynamicQuantRegbaseSingleRow(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR smooathScale1, GM_ADDR smooathScale2, GM_ADDR beta,
        GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR scale1, GM_ADDR scale2,
        const AddRmsNormDynamicQuantRegbaseTilingData* tilingData)
    {
        numN_ = tilingData->numN;
        mPerCore_ = tilingData->mPerCore;
        mLastCore_ = tilingData->mLastCore;
        epsilon_ = tilingData->epsilon;
        avgFactor_ = tilingData->avgFactor;
        hasSmoothScale1_ = tilingData->hasSmoothScale1;
        hasSmoothScale2_ = tilingData->hasSmoothScale2;
        hasBeta_ = tilingData->hasBeta;
        hasY2Scale2_ = hasSmoothScale2_;
        numLastDimAligned_ = CeilAlign(numN_, BLOCK_SIZE / sizeof(T_Y));

        blockNum_ = GetBlockNum();
        blockIdx_ = GetBlockIdx();
        blockIdxLast_ = blockNum_ - 1;
        oriOverflowMode_ = GetOverflowMode<T_Y>();

        mCore_ = (blockIdx_ == blockIdxLast_) ? mLastCore_ : mPerCore_;
        outLoopCount_ = mCore_ / ROW_FACTOR;
        outLoopTail_ = mCore_ % ROW_FACTOR;

        InitBuffer(x1, x2, gamma, smooathScale1, smooathScale2, beta, y1, y2, x, scale1, scale2);
    }

    __aicore__ inline void InitBuffer(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR smooathScale1, GM_ADDR smooathScale2, GM_ADDR beta,
        GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR scale1, GM_ADDR scale2)
    {
        uint64_t gmOffset = blockIdx_ * mPerCore_ * numN_;
        uint64_t gmLen = mCore_ * numN_;
        uint64_t scalesGmOffset = blockIdx_ * mPerCore_;

        x1Gm_.SetGlobalBuffer((__gm__ T_X*)x1 + gmOffset, gmLen);
        x2Gm_.SetGlobalBuffer((__gm__ T_X*)x2 + gmOffset, gmLen);
        gammaGm_.SetGlobalBuffer((__gm__ T_X*)gamma, numN_);
        y1Gm_.SetGlobalBuffer((__gm__ T_Y*)y1 + gmOffset, gmLen);
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + gmOffset, gmLen);
        scale1Gm_.SetGlobalBuffer((__gm__ float*)scale1 + scalesGmOffset, mCore_);

        if (hasSmoothScale1_) {
            smoothScale1Gm_.SetGlobalBuffer((__gm__ T_SMOOTH_SCALE*)smooathScale1, numN_);
        }
        if (hasSmoothScale2_) {
            smoothScale2Gm_.SetGlobalBuffer((__gm__ T_SMOOTH_SCALE*)smooathScale2, numN_);
        }
        if (hasY2Scale2_) {
            y2Gm_.SetGlobalBuffer((__gm__ T_Y*)y2 + gmOffset, gmLen);
            scale2Gm_.SetGlobalBuffer((__gm__ float*)scale2 + scalesGmOffset, mCore_);
        }
        if (hasBeta_) {
            betaGm_.SetGlobalBuffer((__gm__ T_X*)beta, numN_);
        }

        /*
         * UB layout (same as 910B SingleRow):
         *   inRowsQue:  2 * D_aligned * sizeof(T_X)     // 4D bytes (fp16: 4D)
         *   yQue:       D_aligned * sizeof(T_X)         // 2D bytes (fp16: 2D)
         *   xBufFp32:   D_aligned * sizeof(float)       // 4D bytes
         *   yBufFp32:   D_aligned * sizeof(float)       // 4D bytes
         *   smoothBuf:  D_aligned * sizeof(T_X)         // 2D bytes
         *   scalesQue:  2 * ROW_FACTOR * sizeof(float)  // 1024 bytes
         *   Total: 16 * D_aligned + 1024 bytes
         */
        pipe_->InitBuffer(inRowsQue_, BUFFER_NUM, 2 * numLastDimAligned_ * sizeof(T_X));
        pipe_->InitBuffer(yQue_, BUFFER_NUM, numLastDimAligned_ * sizeof(T_X));
        pipe_->InitBuffer(xBufFp32_, numLastDimAligned_ * sizeof(float));
        pipe_->InitBuffer(yBufFp32_, numLastDimAligned_ * sizeof(float));
        pipe_->InitBuffer(smoothBuf_, numLastDimAligned_ * sizeof(T_X));
        pipe_->InitBuffer(scalesQue_, BUFFER_NUM, 2 * ROW_FACTOR * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (hasSmoothScale1_) {
            LocalTensor<T_SMOOTH_SCALE> smooth1Local = smoothBuf_.template Get<T_SMOOTH_SCALE>();
            RmsNorm::DataCopyImpl<T_SMOOTH_SCALE>(smooth1Local, smoothScale1Gm_, 1, numN_);
        }

        SetOverflowMode<T_Y>(0);

        for (int32_t loopIdx = 0; loopIdx < (int32_t)outLoopCount_; ++loopIdx) {
            LocalTensor<float> scalesLocalOut = scalesQue_.template AllocTensor<float>();
            uint32_t gmRowOffset = loopIdx * ROW_FACTOR * numN_;
            uint32_t gmScaleOffset = loopIdx * ROW_FACTOR;

            for (int32_t innerIdx = 0; innerIdx < ROW_FACTOR; ++innerIdx) {
                uint32_t rowOffset = gmRowOffset + innerIdx * numN_;
                CopyInX1X2(rowOffset);
                AddSingleRow(rowOffset);
                CopyInGamma();
                ComputeRmsNorm();
                CopyInSmooth2();
                ComputeDynamicQuant(innerIdx, scalesLocalOut);
                CopyOutY(rowOffset);
            }
            scalesQue_.EnQue(scalesLocalOut);
            CopyOutScale(gmScaleOffset, ROW_FACTOR);
        }
        {
            LocalTensor<float> scalesLocalOut = scalesQue_.template AllocTensor<float>();
            uint32_t gmRowOffset = (int32_t)outLoopCount_ * ROW_FACTOR * numN_;
            uint32_t gmScaleOffset = (int32_t)outLoopCount_ * ROW_FACTOR;

            for (int32_t innerIdx = 0; innerIdx < (int32_t)outLoopTail_; ++innerIdx) {
                uint32_t rowOffset = gmRowOffset + innerIdx * numN_;
                CopyInX1X2(rowOffset);
                AddSingleRow(rowOffset);
                CopyInGamma();
                ComputeRmsNorm();
                CopyInSmooth2();
                ComputeDynamicQuant(innerIdx, scalesLocalOut);
                CopyOutY(rowOffset);
            }
            scalesQue_.EnQue(scalesLocalOut);
            CopyOutScale(gmScaleOffset, (int32_t)outLoopTail_);
        }

        SetOverflowMode<T_Y>(oriOverflowMode_);
    }

private:
    // ---- Copy helpers ----

    __aicore__ inline void CopyInX1X2(uint32_t gmOffset)
    {
        LocalTensor<T_X> x1x2Local = inRowsQue_.template AllocTensor<T_X>();
        RmsNorm::DataCopyImpl<T_X>(x1x2Local[0], x1Gm_[gmOffset], 1, numN_);
        RmsNorm::DataCopyImpl<T_X>(x1x2Local[numLastDimAligned_], x2Gm_[gmOffset], 1, numN_);
        inRowsQue_.EnQue(x1x2Local);
    }

    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T_X> gammaLocal = inRowsQue_.template AllocTensor<T_X>();
        RmsNorm::DataCopyImpl<T_X>(gammaLocal, gammaGm_, 1, numN_);
        inRowsQue_.EnQue(gammaLocal);
    }

    __aicore__ inline void CopyInSmooth2()
    {
        if (hasSmoothScale2_) {
            LocalTensor<T_SMOOTH_SCALE> smooth2Local = inRowsQue_.template AllocTensor<T_SMOOTH_SCALE>();
            RmsNorm::DataCopyImpl<T_SMOOTH_SCALE>(smooth2Local, smoothScale2Gm_, 1, numN_);
            inRowsQue_.EnQue(smooth2Local);
        }
    }

    __aicore__ inline void CopyInBeta()
    {
        LocalTensor<T_X> betaLocal = inRowsQue_.template AllocTensor<T_X>();
        RmsNorm::DataCopyImpl<T_X>(betaLocal, betaGm_, 1, numN_);
        inRowsQue_.EnQue(betaLocal);
    }

    __aicore__ inline void CopyOutY(uint32_t gmOffset)
    {
        LocalTensor<T_Y> res12 = yQue_.template DeQue<T_Y>();
        // y1 output is gated by hasSmoothScale1_: tiling guarantees hasSmoothScale2_ => hasSmoothScale1_,
        // so hasSmoothScale1_ is equivalent to "has any quantized output".
        if (hasSmoothScale1_) {
            RmsNorm::YCopyOutImpl<T_Y>(y1Gm_[gmOffset], res12[0], 1, numN_);
        }
        if (hasY2Scale2_) {
            RmsNorm::YCopyOutImpl<T_Y>(y2Gm_[gmOffset], res12[numLastDimAligned_], 1, numN_);
        }
        yQue_.FreeTensor(res12);
    }

    __aicore__ inline void CopyOutScale(uint32_t gmOffset, int32_t copyInNums)
    {
        LocalTensor<float> outScalesLocal = scalesQue_.template DeQue<float>();
        if (hasSmoothScale1_) {
            RmsNorm::DataCopyImpl<float>(scale1Gm_[gmOffset], outScalesLocal[0], 1, copyInNums);
        }
        if (hasY2Scale2_) {
            RmsNorm::DataCopyImpl<float>(scale2Gm_[gmOffset], outScalesLocal[ROW_FACTOR], 1, copyInNums);
        }
        scalesQue_.FreeTensor(outScalesLocal);
    }

    // ---- Compute helpers ----

    __aicore__ inline void AddSingleRow(uint32_t gmOffset)
    {
        LocalTensor<T_X> x1x2Local = inRowsQue_.template DeQue<T_X>();
        LocalTensor<T_X> xOutLocal = yQue_.template AllocTensor<T_X>();

        // Zero-pad the uninitialized tail (numN_ .. numLastDimAligned_-1) in both x1 and x2 halves.
        // xFp32Addr tail lanes are masked out by UpdateMask in the vector loop, so they remain
        // uninitialized — this is safe because downstream ComputeRmsNorm also masks them.
        uint32_t dupLen = numLastDimAligned_ - numN_;
        if (dupLen > 0) {
            Duplicate(x1x2Local[numN_], (T_X)0.0, dupLen);
            Duplicate(x1x2Local[numLastDimAligned_ + numN_], (T_X)0.0, dupLen);
        }

        __local_mem__ T_X* x1Addr = (__local_mem__ T_X*)x1x2Local[0].GetPhyAddr();
        __local_mem__ T_X* x2Addr = (__local_mem__ T_X*)x1x2Local[numLastDimAligned_].GetPhyAddr();
        __local_mem__ T_X* xOutAddr = (__local_mem__ T_X*)xOutLocal.GetPhyAddr();
        __local_mem__ float* xFp32Addr = (__local_mem__ float*)xBufFp32_.Get<float>().GetPhyAddr();

        uint32_t elmCount = numN_;
        uint16_t loopCount = (uint16_t)CeilDivision(numLastDimAligned_, V_LENGTH);

        __VEC_SCOPE__
        {
            RegTensor<float> x1Reg, x2Reg, xSumReg;
            MaskReg maskReg;

            for (uint16_t idx = 0; idx < loopCount; idx++) {
                maskReg = UpdateMask<float>(elmCount);
                NormCommon::LoadCastRegVF(x1Reg, x1Addr, idx, maskReg);
                NormCommon::LoadCastRegVF(x2Reg, x2Addr, idx, maskReg);
                Add(xSumReg, x1Reg, x2Reg, maskReg);
                StoreTensorForDtypeTOut<T_X>(xOutAddr, xSumReg, maskReg, idx * V_LENGTH);
                DataCopy<float, StoreDist::DIST_NORM_B32>(xFp32Addr + idx * V_LENGTH, xSumReg, maskReg);
            }
        }
        PipeBarrier<PIPE_V>();

        inRowsQue_.FreeTensor(x1x2Local);
        // EnQue + DeQue to ensure yQue is consumed before next Alloc (BUFFER_NUM=1).
        // Pattern matches 910B SingleRow: Cast→EnQue→Barrier→DeQue→DataCopy→Free
        yQue_.EnQue(xOutLocal);
        PipeBarrier<PIPE_V>();
        LocalTensor<T_X> xTmp = yQue_.template DeQue<T_X>();
        DataCopy(xGm_[gmOffset], xTmp, numN_);
        yQue_.FreeTensor(xTmp);
    }

    __aicore__ inline void ComputeRmsNorm()
    {
        __local_mem__ float* xFp32Addr = (__local_mem__ float*)xBufFp32_.Get<float>().GetPhyAddr();
        __local_mem__ float* yTmpAddr = (__local_mem__ float*)yBufFp32_.Get<float>().GetPhyAddr();

        LocalTensor<T_X> gammaLocal = inRowsQue_.template DeQue<T_X>();
        __local_mem__ T_X* gammaAddr = (__local_mem__ T_X*)gammaLocal.GetPhyAddr();

        // Square + reduce sum
        float squareSum = 0.0f;
        uint16_t loopCount = (uint16_t)CeilDivision(numLastDimAligned_, V_LENGTH);
        uint32_t elmCount = numN_;

        __VEC_SCOPE__
        {
            RegTensor<float> xReg, sqReg, sumReg;
            MaskReg maskReg;
            MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();

            Duplicate(sumReg, 0.0f, maskRegOne);

            for (uint16_t idx = 0; idx < loopCount; idx++) {
                maskReg = UpdateMask<float>(elmCount);
                DataCopy<float>(xReg, xFp32Addr + idx * V_LENGTH);
                Mul(sqReg, xReg, xReg, maskReg);
                ReduceSum(sumReg, sqReg, maskReg);
            }
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(yTmpAddr, sumReg, maskRegOne);
        }
        PipeBarrier<PIPE_V>();
        squareSum = *yTmpAddr;

        // rstd via 1/sqrt (matches 910B SingleRow)
        float rstdVal = 1.0f / sqrt(squareSum * avgFactor_ + epsilon_);

        // x = x * rstd * gamma
        {
            uint32_t elmCount2 = numN_;
            __VEC_SCOPE__
            {
                RegTensor<float> xReg, gammaReg, rstdReg;
                MaskReg maskReg;
                MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();

                Duplicate(rstdReg, rstdVal, maskRegOne);

                for (uint16_t idx = 0; idx < loopCount; idx++) {
                    maskReg = UpdateMask<float>(elmCount2);
                    DataCopy<float>(xReg, xFp32Addr + idx * V_LENGTH);
                    NormCommon::LoadCastRegVF(gammaReg, gammaAddr, idx, maskReg);
                    Mul(xReg, xReg, rstdReg, maskReg);
                    Mul(xReg, xReg, gammaReg, maskReg);
                    DataCopy<float, StoreDist::DIST_NORM_B32>(xFp32Addr + idx * V_LENGTH, xReg, maskReg);
                }
            }
        }
        PipeBarrier<PIPE_V>();

        inRowsQue_.FreeTensor(gammaLocal);

        if (hasBeta_) {
            CopyInBeta();
            LocalTensor<T_X> betaLocal = inRowsQue_.template DeQue<T_X>();
            __local_mem__ T_X* betaAddr = (__local_mem__ T_X*)betaLocal.GetPhyAddr();

            uint32_t elmCount3 = numN_;
            __VEC_SCOPE__
            {
                RegTensor<float> xReg, betaReg;
                MaskReg maskReg;

                for (uint16_t idx = 0; idx < loopCount; idx++) {
                    maskReg = UpdateMask<float>(elmCount3);
                    DataCopy<float>(xReg, xFp32Addr + idx * V_LENGTH);
                    NormCommon::LoadCastRegVF(betaReg, betaAddr, idx, maskReg);
                    Add(xReg, xReg, betaReg, maskReg);
                    DataCopy<float, StoreDist::DIST_NORM_B32>(xFp32Addr + idx * V_LENGTH, xReg, maskReg);
                }
            }
            PipeBarrier<PIPE_V>();
            inRowsQue_.FreeTensor(betaLocal);
        }
    }

    __aicore__ inline void ComputeDynamicQuant(
        int32_t rowIdx, LocalTensor<float>& scalesLocalOut)
    {
        __local_mem__ float* xFp32Addr = (__local_mem__ float*)xBufFp32_.Get<float>().GetPhyAddr();
        __local_mem__ float* yTmpAddr = (__local_mem__ float*)yBufFp32_.Get<float>().GetPhyAddr();
        __local_mem__ float* scaleAddr = (__local_mem__ float*)scalesLocalOut.GetPhyAddr();

        LocalTensor<T_Y> yLocal = yQue_.template AllocTensor<T_Y>();
        __local_mem__ T_Y* yAddr = (__local_mem__ T_Y*)yLocal.GetPhyAddr();

        if (hasSmoothScale2_) {
            LocalTensor<T_SMOOTH_SCALE> smooth2Local = inRowsQue_.template DeQue<T_SMOOTH_SCALE>();
            __local_mem__ T_SMOOTH_SCALE* smooth2Addr =
                (__local_mem__ T_SMOOTH_SCALE*)smooth2Local.GetPhyAddr();

            ComputeOneQuant<T_SMOOTH_SCALE>(
                yAddr + numLastDimAligned_, xFp32Addr, yTmpAddr, smooth2Addr,
                scaleAddr + ROW_FACTOR + rowIdx, numN_);

            inRowsQue_.FreeTensor(smooth2Local);
        }

        if (hasSmoothScale1_) {
            __local_mem__ T_SMOOTH_SCALE* smooth1Addr =
                (__local_mem__ T_SMOOTH_SCALE*)smoothBuf_.template Get<T_SMOOTH_SCALE>().GetPhyAddr();

            ComputeOneQuant<T_SMOOTH_SCALE>(
                yAddr, xFp32Addr, yTmpAddr, smooth1Addr,
                scaleAddr + rowIdx, numN_);
        }

        yQue_.EnQue(yLocal);
    }

    template <typename T_SMOOTH>
    __aicore__ inline void ComputeOneQuant(
        __local_mem__ T_Y* yAddr, __local_mem__ float* xFp32Addr, __local_mem__ float* yTmpAddr,
        __local_mem__ T_SMOOTH* smoothAddr, __local_mem__ float* scaleSlot, uint32_t calCount)
    {
        uint16_t repeatTimes = (uint16_t)CeilDivision(calCount, V_LENGTH);

        {
            uint32_t maskCount = calCount;
            __VEC_SCOPE__
            {
                // VF0: compute scale = max(abs(x * smooth)) * DIV_FACTOR
                RegTensor<float> xReg, yReg, scaleReg;
                MaskReg maskRegFull = CreateMask<float, MaskPattern::ALL>();
                MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();
                MaskReg maskReg;

                Duplicate(scaleReg, static_cast<float>(-INFINITY), maskRegFull);

                for (uint16_t idx = 0; idx < repeatTimes; idx++) {
                    maskReg = UpdateMask<float>(maskCount);
                    DataCopy<float>(xReg, xFp32Addr + idx * V_LENGTH);
                    NormCommon::LoadCastRegVF(yReg, smoothAddr, idx, maskReg);
                    Mul(yReg, xReg, yReg, maskReg);
                    DataCopy<float>(yTmpAddr + idx * V_LENGTH, yReg, maskReg);  // store yTmp for VF1
                    Abs(yReg, yReg, maskReg);
                    // Full mask used: zero-masked lanes from Abs (zeroing mode) are 0.
                    // Since scaleReg starts at -INF, Max(-INF, 0) = 0 for masked lanes.
                    // If all valid elements are 0, final scale=0 and downstream Div produces INF.
                    Max(scaleReg, scaleReg, yReg, maskRegFull);
                }
                ReduceMax(scaleReg, scaleReg, maskRegFull);

                if constexpr (IsSameType<T_Y, int8_t>::value) {
                    Muls(scaleReg, scaleReg, DIV_FACTOR_INT8, maskRegOne);
                } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value) {
                    Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E4M3FN, maskRegOne);
                } else if constexpr (IsSameType<T_Y, fp8_e5m2_t>::value) {
                    Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E5M2, maskRegOne);
                } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
                    Muls(scaleReg, scaleReg, DIV_FACTOR_HIFP8, maskRegOne);
                }
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleSlot, scaleReg, maskRegOne);
            }
        }
        PipeBarrier<PIPE_V>();

        {
            uint32_t maskCount = calCount;
            __VEC_SCOPE__
            {
                // VF1: y = yTmp / scale → cast to T_Y
                RegTensor<float> yRegFp32, yRegFp32Tmp, scaleReg;
                RegTensor<half> yRegFp16;
                RegTensor<T_Y> yReg;
                MaskReg maskReg;
                MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();

                DataCopy<float, LoadDist::DIST_BRC_B32>(scaleReg, scaleSlot);
                for (uint16_t idx = 0; idx < repeatTimes; idx++) {
                    maskReg = UpdateMask<float>(maskCount);
                    DataCopy<float>(yRegFp32, yTmpAddr + idx * V_LENGTH);
                    Div(yRegFp32, yRegFp32, scaleReg, maskReg);

                    if constexpr (IsSameType<T_Y, int8_t>::value) {
                        Truncate<float, RoundMode::CAST_RINT>(yRegFp32Tmp, yRegFp32, maskReg);
                        Cast<half, float, castTraitFp322Fp16>(yRegFp16, yRegFp32Tmp, maskReg);
                        Cast<T_Y, half, castTraitFp162Int8>(yReg, yRegFp16, maskReg);
                    } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value ||
                                         IsSameType<T_Y, fp8_e5m2_t>::value) {
                        Cast<T_Y, float, castTraitFp322Fp8>(yReg, yRegFp32, maskReg);
                    } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
                        Cast<T_Y, float, castTraitFp322Hifp8>(yReg, yRegFp32, maskReg);
                    }
                    DataCopy<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + idx * V_LENGTH, yReg, maskReg);
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    template <typename T_OUT>
    __aicore__ inline void StoreTensorForDtypeTOut(
        __local_mem__ T_OUT* dst, RegTensor<float>& src, MaskReg& preg, uint32_t offset)
    {
        if constexpr (IsSameType<T_OUT, float>::value) {
            DataCopy<T_OUT, StoreDist::DIST_NORM>(dst + offset, src, preg);
        } else {
            RegTensor<T_OUT> xOut;
            Cast<T_OUT, float, castTraitB322B16>(xOut, src, preg);
            DataCopy<T_OUT, StoreDist::DIST_PACK_B32>(dst + offset, xOut, preg);
        }
    }

private:
    TPipe* pipe_ = nullptr;

    // GM
    GlobalTensor<T_X> x1Gm_;
    GlobalTensor<T_X> x2Gm_;
    GlobalTensor<T_X> gammaGm_;
    GlobalTensor<T_SMOOTH_SCALE> smoothScale1Gm_;
    GlobalTensor<T_SMOOTH_SCALE> smoothScale2Gm_;
    GlobalTensor<T_X> betaGm_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_Y> y1Gm_;
    GlobalTensor<T_Y> y2Gm_;
    GlobalTensor<float> scale1Gm_;
    GlobalTensor<float> scale2Gm_;

    static constexpr int32_t ROW_FACTOR = 128;
    static constexpr uint32_t BUFFER_NUM = 1;

    // UB
    TQue<QuePosition::VECIN, BUFFER_NUM> inRowsQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> scalesQue_;
    TBuf<TPosition::VECCALC> xBufFp32_;
    TBuf<TPosition::VECCALC> yBufFp32_;
    TBuf<TPosition::VECCALC> smoothBuf_;

    // Tiling
    uint64_t numN_{0};
    uint64_t mPerCore_{0};
    uint64_t mLastCore_{0};
    float epsilon_{0};
    float avgFactor_{0};
    bool hasSmoothScale1_{false};
    bool hasSmoothScale2_{false};
    bool hasBeta_{false};
    bool hasY2Scale2_{false};

    // Derived
    uint64_t numLastDimAligned_{0};
    uint64_t blockNum_{0};
    uint64_t blockIdx_{0};
    uint64_t blockIdxLast_{0};
    uint64_t mCore_{0};
    uint64_t outLoopCount_{0};
    uint64_t outLoopTail_{0};

    int64_t oriOverflowMode_{0};
};

} // namespace AddRmsNormDynamicQuant

#endif // ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SINGLE_ROW_H_
