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
 * \brief SingleRow kernel for Arch35. Uses 910B-style LocalTensor compute (Cast/Mul/Add/Muls/Abs
 *        + ReduceSumHalfInterval + ReduceMaxInplace) with RegbaseTilingData.
 *        UB layout and buffer reuse follow 910B SingleRow; tiling data from
 *        AddRmsNormDynamicQuantRegbaseTilingData.
 */

#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SINGLE_ROW_H_
#define ADD_RMS_NORM_DYNAMIC_QUANT_REGBASE_SINGLE_ROW_H_

#include "add_rms_norm_dynamic_quant_regbase_common.h"
#include "../reduce_common.h"
#include "../add_rms_norm_dynamic_quant_helper.h"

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
    // ---- Copy helpers (910B-style DataCopyEx/DataCopyImpl) ----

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
        auto res1 = res12[0];
        auto res2 = res12[numLastDimAligned_];
        if (hasSmoothScale1_) {
            RmsNorm::DataCopyImpl<T_Y>(y1Gm_[gmOffset], res1, 1, numN_);
        }
        if (hasY2Scale2_) {
            RmsNorm::DataCopyImpl<T_Y>(y2Gm_[gmOffset], res2, 1, numN_);
        }
        yQue_.FreeTensor(res12);
    }

    __aicore__ inline void CopyOutScale(uint32_t gmOffset, int32_t copyInNums)
    {
        LocalTensor<float> outScalesLocal = scalesQue_.template DeQue<float>();
        auto outScales1Local = outScalesLocal[0];
        auto outScales2Local = outScalesLocal[ROW_FACTOR];
        if (hasSmoothScale1_) {
            RmsNorm::DataCopyImpl<float>(scale1Gm_[gmOffset], outScales1Local, 1, copyInNums);
        }
        if (hasY2Scale2_) {
            RmsNorm::DataCopyImpl<float>(scale2Gm_[gmOffset], outScales2Local, 1, copyInNums);
        }
        scalesQue_.FreeTensor(outScalesLocal);
    }

    // ---- Compute helpers (910B-style LocalTensor Cast/Mul/Add/Muls/Abs) ----

    __aicore__ inline void AddSingleRow(uint32_t gmOffset)
    {
        auto x1x2Local = inRowsQue_.template DeQue<T_X>();
        auto x1Local = x1x2Local[0];
        auto x2Local = x1x2Local[numLastDimAligned_];

        auto xBufLocal = xBufFp32_.template Get<float>();
        auto yBufLocal = yBufFp32_.template Get<float>();

        uint32_t dupLen = numLastDimAligned_ - numN_;
        if (dupLen > 0) {
            Duplicate(x1Local[numN_], (T_X)0.0, dupLen);
            Duplicate(x2Local[numN_], (T_X)0.0, dupLen);
        }

        Cast(xBufLocal, x1Local, RoundMode::CAST_NONE, numLastDimAligned_);
        Cast(yBufLocal, x2Local, RoundMode::CAST_NONE, numLastDimAligned_);
        inRowsQue_.FreeTensor(x1x2Local);
        PipeBarrier<PIPE_V>();
        Add(xBufLocal, xBufLocal, yBufLocal, numLastDimAligned_);
        PipeBarrier<PIPE_V>();

        auto xLocal = yQue_.template AllocTensor<T_X>();
        Cast(xLocal, xBufLocal, RoundMode::CAST_RINT, numN_);
        yQue_.template EnQue<T_X>(xLocal);

        PipeBarrier<PIPE_V>();
        auto xTmp = yQue_.template DeQue<T_X>();
        RmsNorm::DataCopyImpl<T_X>(xGm_[gmOffset], xTmp, 1, numN_);
        yQue_.FreeTensor(xTmp);
    }

    __aicore__ inline void ComputeRmsNorm()
    {
        LocalTensor<float> xLocalFp32 = xBufFp32_.Get<float>();
        LocalTensor<float> yLocalFp32 = yBufFp32_.Get<float>();

        // Square + reduce sum
        Mul(yLocalFp32, xLocalFp32, xLocalFp32, numN_);
        PipeBarrier<PIPE_V>();

        float squareSum = ReduceSumHalfInterval(yLocalFp32, numN_);
        float rstdVal = 1.0f / sqrt(squareSum * avgFactor_ + epsilon_);

        event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventSV);
        WaitFlag<HardEvent::S_V>(eventSV);

        // x = x * rstd
        Muls(xLocalFp32, xLocalFp32, rstdVal, numN_);
        PipeBarrier<PIPE_V>();

        // x = x * gamma
        LocalTensor<T_X> gammaLocal = inRowsQue_.template DeQue<T_X>();
        Cast(yLocalFp32, gammaLocal, RoundMode::CAST_NONE, numN_);
        inRowsQue_.FreeTensor(gammaLocal);
        Mul(xLocalFp32, xLocalFp32, yLocalFp32, numN_);
        PipeBarrier<PIPE_V>();

        // x = x + beta
        if (hasBeta_) {
            CopyInBeta();
            LocalTensor<T_X> betaLocal = inRowsQue_.template DeQue<T_X>();
            Cast(yLocalFp32, betaLocal, RoundMode::CAST_NONE, numN_);
            inRowsQue_.FreeTensor(betaLocal);
            PipeBarrier<PIPE_V>();
            Add(xLocalFp32, xLocalFp32, yLocalFp32, numN_);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ComputeDynamicQuant(
        int32_t rowIdx, LocalTensor<float>& scalesLocalOut)
    {
        LocalTensor<float> xLocalFp32 = xBufFp32_.Get<float>();
        LocalTensor<float> yLocalFp32 = yBufFp32_.Get<float>();
        LocalTensor<T_Y> yLocal = yQue_.template AllocTensor<T_Y>();

        auto y1Local = yLocal[0];
        auto y2Local = yLocal[numLastDimAligned_];

        // --- y2: x * smooth2 → quantize ---
        if (hasSmoothScale2_) {
            LocalTensor<T_SMOOTH_SCALE> smooth2Local = inRowsQue_.template DeQue<T_SMOOTH_SCALE>();

            Cast(yLocalFp32, smooth2Local, RoundMode::CAST_NONE, numN_);
            Mul(yLocalFp32, xLocalFp32, yLocalFp32, numN_);
            PipeBarrier<PIPE_V>();

            // Reinterpret smooth2 (now consumed) as fp32 temp for Abs in ScaleAndQuantize
            LocalTensor<float> tmpFp32 = smooth2Local.template ReinterpretCast<float>();
            ScaleAndQuantize(y2Local, yLocalFp32, tmpFp32, scalesLocalOut, rowIdx + ROW_FACTOR);
            inRowsQue_.FreeTensor(smooth2Local);
        }

        // --- y1: x * smooth1 → quantize ---
        if (hasSmoothScale1_) {
            LocalTensor<T_SMOOTH_SCALE> smooth1Local = smoothBuf_.template Get<T_SMOOTH_SCALE>();

            Cast(yLocalFp32, smooth1Local, RoundMode::CAST_NONE, numN_);
            Mul(yLocalFp32, xLocalFp32, yLocalFp32, numN_);
            PipeBarrier<PIPE_V>();

            // xBufFp32 consumed as tmp for y1's Abs (last use, safe to overwrite)
            ScaleAndQuantize(y1Local, yLocalFp32, xLocalFp32, scalesLocalOut, rowIdx);
        }

        PipeBarrier<PIPE_V>();
        yQue_.EnQue(yLocal);
    }

    template <typename T_OUT>
    __aicore__ inline void ScaleAndQuantize(
        LocalTensor<T_OUT>& dstQuant, LocalTensor<float>& srcFp32, LocalTensor<float>& tmpFp32,
        LocalTensor<float>& scalesOut, int32_t scaleIdx)
    {
        Abs(tmpFp32, srcFp32, numN_);
        PipeBarrier<PIPE_V>();
        ReduceMaxInplace(tmpFp32, numN_);

        event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventVS);
        WaitFlag<HardEvent::V_S>(eventVS);
        float maxVal = tmpFp32.GetValue(0);

        float scaleVal;
        if constexpr (IsSameType<T_Y, int8_t>::value) {
            scaleVal = 127.0f / maxVal;
        } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value) {
            scaleVal = 448.0f / maxVal;
        } else if constexpr (IsSameType<T_Y, fp8_e5m2_t>::value) {
            scaleVal = 57344.0f / maxVal;
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            scaleVal = 32768.0f / maxVal;
        }

        scalesOut.SetValue(scaleIdx, 1.0f / scaleVal);

        event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventSV);
        WaitFlag<HardEvent::S_V>(eventSV);

        Muls(srcFp32, srcFp32, scaleVal, numN_);
        PipeBarrier<PIPE_V>();

        if constexpr (IsSameType<T_Y, int8_t>::value) {
            RoundFloat2IntQuant(dstQuant, srcFp32, numN_);
        } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value ||
                             IsSameType<T_Y, fp8_e5m2_t>::value) {
            __local_mem__ float* srcAddr = (__ubuf__ float*)srcFp32.GetPhyAddr();
            __local_mem__ T_Y* dstAddr = (__ubuf__ T_Y*)dstQuant.GetPhyAddr();
            uint16_t repeatTimes = (uint16_t)CeilDivision(numN_, V_LENGTH);
            __VEC_SCOPE__
            {
                RegTensor<float> srcReg;
                RegTensor<T_Y> dstReg;
                MaskReg maskReg;
                uint32_t sreg = numN_;
                for (uint16_t idx = 0; idx < repeatTimes; idx++) {
                    maskReg = UpdateMask<float>(sreg);
                    DataCopy<float>(srcReg, srcAddr + idx * V_LENGTH);
                    Cast<T_Y, float, castTraitFp322Fp8>(dstReg, srcReg, maskReg);
                    DataCopy<T_Y, StoreDist::DIST_PACK4_B32>(dstAddr + idx * V_LENGTH, dstReg, maskReg);
                }
            }
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            __local_mem__ float* srcAddr = (__ubuf__ float*)srcFp32.GetPhyAddr();
            __local_mem__ T_Y* dstAddr = (__ubuf__ T_Y*)dstQuant.GetPhyAddr();
            uint16_t repeatTimes = (uint16_t)CeilDivision(numN_, V_LENGTH);
            __VEC_SCOPE__
            {
                RegTensor<float> srcReg;
                RegTensor<T_Y> dstReg;
                MaskReg maskReg;
                uint32_t sreg = numN_;
                for (uint16_t idx = 0; idx < repeatTimes; idx++) {
                    maskReg = UpdateMask<float>(sreg);
                    DataCopy<float>(srcReg, srcAddr + idx * V_LENGTH);
                    Cast<T_Y, float, castTraitFp322Hifp8>(dstReg, srcReg, maskReg);
                    DataCopy<T_Y, StoreDist::DIST_PACK4_B32>(dstAddr + idx * V_LENGTH, dstReg, maskReg);
                }
            }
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
