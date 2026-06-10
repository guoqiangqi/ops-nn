/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_quant_v2_regbase.h
 * \brief V2 Normal template for arch35 regbase kernel (extends V1 with res_out support)
 */
#ifndef ADD_RMS_NORM_QUANT_V2_REGBASE_H_
#define ADD_RMS_NORM_QUANT_V2_REGBASE_H_

#include "add_rms_norm_quant_v2_regbase_common.h"

namespace AddRmsNormQuantV2 {

template <typename T_X, typename T_Y, typename T_SCALES, typename T_ZEROPOINTS, uint64_t TILING_KEY>
class KernelAddRmsNormQuantV2Regbase {
#define HAS_BETA (((TILING_KEY % 1000)/100) == 1)
#define HAS_RES_OUT ((TILING_KEY / 1000) >= 2)
#define INPUT_KEY ((TILING_KEY % 100) / 10)
#define HAS_ZEROPOINTS1 ((INPUT_KEY >> 2) % 2 == 1)
#define HAS_SCALE2 ((INPUT_KEY >> 1) % 2 == 1)
#define HAS_ZEROPOINTS2 (INPUT_KEY % 2 == 1)
#define HAS_Y2 (HAS_SCALE2 || HAS_ZEROPOINTS2)
public:
    __aicore__ inline KernelAddRmsNormQuantV2Regbase(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    __aicore__ inline void Init(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR scales1, GM_ADDR scales2, GM_ADDR zeroPoints1,
        GM_ADDR zeroPoints2, GM_ADDR beta, GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR res_out,
        const AddRmsNormQuantRegbaseTilingData* tilingData)
    {
        numM_ = tilingData->numM;
        numN_ = tilingData->numN;
        baseM_ = tilingData->baseM;
        baseN_ = tilingData->baseN;
        baseNDtypeAlign_ = tilingData->baseNDtypeAlign;
        baseNReduceAlign_ = tilingData->baseNReduceAlign;
        powerSplit_ = tilingData->powerSplit;
        mPerCore_ = tilingData->mPerCore;
        mLastCore_ = tilingData->mLastCore;
        epsilon_ = tilingData->epsilon;
        avgFactor_ = tilingData->avgFactor;
        divMode_ = tilingData->divMode;

        blockNum_ = GetBlockNum();
        blockIdx_ = GetBlockIdx();
        oriOverflowMode_ = GetOverflowMode<T_Y>();

        CalBlockTail();
        InitBuffer(x1, x2, gamma, scales1, scales2, zeroPoints1, zeroPoints2, beta, y1, y2, x, res_out);
    }

    __aicore__ inline void CalBlockTail()
    {
        mCore_ = blockIdx_ == (blockNum_ - 1) ? mLastCore_ : mPerCore_;
        mCnt_ = CeilDiv(mCore_, baseM_);
        tailM_ = mCore_ - (mCnt_ - 1) * baseM_;

        baseNB8Align_ = CeilAlign(baseN_, B8_BLOCK_NUM);
        uint64_t reduceBufLen = baseNReduceAlign_ / (2 * V_LENGTH);
        reduceBufAlign_ = CeilAlign(reduceBufLen, B32_BLOCK_NUM);
    }

    __aicore__ inline void InitBuffer(
        GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR scales1, GM_ADDR scales2, GM_ADDR zeroPoints1,
        GM_ADDR zeroPoints2, GM_ADDR beta, GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR res_out)
    {
        // Reuse V1 SetQuantGlobalBuffers for all standard buffers
        uint64_t gmOffset = blockIdx_ * mPerCore_ * numN_;
        uint64_t gmLen = mCore_ * numN_;
        x1Gm_.SetGlobalBuffer((__gm__ T_X*)x1 + gmOffset, gmLen);
        x2Gm_.SetGlobalBuffer((__gm__ T_X*)x2 + gmOffset, gmLen);
        gammaGm_.SetGlobalBuffer((__gm__ T_X*)gamma, numN_);
        if constexpr (HAS_BETA) {
            betaGm_.SetGlobalBuffer((__gm__ T_X*)beta, numN_);
        }
        scales1Gm_.SetGlobalBuffer((__gm__ T_SCALES*)scales1, numN_);
        y1Gm_.SetGlobalBuffer((__gm__ T_Y*)y1 + gmOffset, gmLen);
        y2Gm_.SetGlobalBuffer((__gm__ T_Y*)y2 + gmOffset, gmLen);
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + gmOffset, gmLen);
        if constexpr (HAS_SCALE2) {
            scales2Gm_.SetGlobalBuffer((__gm__ T_SCALES*)scales2, numN_);
        }
        if constexpr (HAS_ZEROPOINTS1) {
            zeroPoints1Gm_.SetGlobalBuffer((__gm__ T_ZEROPOINTS*)zeroPoints1, numN_);
        }
        if constexpr (HAS_ZEROPOINTS2) {
            zeroPoints2Gm_.SetGlobalBuffer((__gm__ T_ZEROPOINTS*)zeroPoints2, numN_);
        }
        // V2: res_out GM buffer
        if constexpr (HAS_RES_OUT) {
            resOutGm_.SetGlobalBuffer((__gm__ T_X*)res_out + gmOffset, gmLen);
        }

        // Reuse V1 InitQuantPipeBuffers for standard buffers
        uint64_t ubFactorRstd = CeilAlign(baseM_, B32_BLOCK_NUM);
        AddRmsNormQuant::InitQuantPipeBuffers<T_X, T_Y, T_SCALES, T_ZEROPOINTS, TILING_KEY>(
            pipe_, inQueueX1_, inQueueX2_, outQueueX_, inQueueGamma_, inQueueBeta_, inQueueScales1_,
            inQueueScales2_, inQueueZeroPoints1_, inQueueZeroPoints2_, outQueueY1_, outQueueY2_,
            rstdBuf_, reduceBuf_, baseNReduceAlign_, baseNDtypeAlign_, baseNB8Align_, numN_, reduceBufAlign_);

        // V2: res_out UB buffer (single buffer, conditional on HAS_RES_OUT)
        if constexpr (HAS_RES_OUT) {
            pipe_->InitBuffer(outQueueResOut_, 1, baseNDtypeAlign_ * sizeof(T_X));
        }
    }

    __aicore__ inline void Process()
    {
        CopyInGamma();
        LocalTensor<T_X> betaLocal;
        if constexpr (HAS_BETA) {
            CopyInBeta();
            betaLocal = inQueueBeta_.DeQue<T_X>();
        }
        CopyInQuant();
        LocalTensor<T_X> gammaLocal = inQueueGamma_.DeQue<T_X>();
        LocalTensor<T_SCALES> scales1Local = inQueueScales1_.DeQue<T_SCALES>();
        LocalTensor<T_SCALES> scales2Local;
        LocalTensor<T_ZEROPOINTS> zeroPoints1Local, zeroPoints2Local;
        if constexpr (HAS_SCALE2) {
            scales2Local = inQueueScales2_.DeQue<T_SCALES>();
        }
        if constexpr (HAS_ZEROPOINTS1) {
            zeroPoints1Local = inQueueZeroPoints1_.DeQue<T_ZEROPOINTS>();
        }
        if constexpr (HAS_ZEROPOINTS2) {
            zeroPoints2Local = inQueueZeroPoints2_.DeQue<T_ZEROPOINTS>();
        }
        for (uint64_t mOuterIdx = 0; mOuterIdx < mCnt_; mOuterIdx++) {
            uint64_t realM = mOuterIdx == (mCnt_ - 1) ? tailM_ : baseM_;

            for (uint64_t mInnerIdx = 0; mInnerIdx < realM; mInnerIdx++) {
                uint64_t gmOffset = (mOuterIdx * baseM_ + mInnerIdx) * numN_;

                CopyInX(inQueueX1_, x1Gm_, gmOffset, numN_, 0, baseNDtypeAlign_ - numN_);
                CopyInX(inQueueX2_, x2Gm_, gmOffset, numN_, 0, baseNDtypeAlign_ - numN_);
                Compute(
                    mInnerIdx, gmOffset, gammaLocal, betaLocal, scales1Local, zeroPoints1Local, scales2Local, zeroPoints2Local);
                CopyOutY(y1Gm_, outQueueY1_, gmOffset, numN_);
                if constexpr (HAS_Y2) {
                    CopyOutY(y2Gm_, outQueueY2_, gmOffset, numN_);
                }
            }
        }
        inQueueGamma_.FreeTensor(gammaLocal);
        if constexpr (HAS_BETA) {
            inQueueBeta_.FreeTensor(betaLocal);
        }
        inQueueScales1_.FreeTensor(scales1Local);
        if constexpr (HAS_SCALE2) {
            inQueueScales2_.FreeTensor(scales2Local);
        }
        if constexpr (HAS_ZEROPOINTS1) {
            inQueueZeroPoints1_.FreeTensor(zeroPoints1Local);
        }
        if constexpr (HAS_ZEROPOINTS2) {
            inQueueZeroPoints2_.FreeTensor(zeroPoints2Local);
        }
    }

private:
    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T_X> gammaLocal = inQueueGamma_.AllocTensor<T_X>();
        RmsNorm::DataCopyImpl<T_X>(gammaLocal, gammaGm_, 1, numN_);
        inQueueGamma_.EnQue(gammaLocal);
    }

    __aicore__ inline void CopyInBeta()
    {
        LocalTensor<T_X> betaLocal = inQueueBeta_.AllocTensor<T_X>();
        RmsNorm::DataCopyImpl<T_X>(betaLocal, betaGm_, 1, numN_);
        inQueueBeta_.EnQue(betaLocal);
    }

    __aicore__ inline void CopyInQuant()
    {
        LocalTensor<T_SCALES> scales1Local = inQueueScales1_.AllocTensor<T_SCALES>();
        RmsNorm::DataCopyImpl<T_SCALES>(scales1Local, scales1Gm_, 1, numN_);
        inQueueScales1_.EnQue(scales1Local);
        if constexpr (HAS_SCALE2) {
            LocalTensor<T_SCALES> scales2Local = inQueueScales2_.AllocTensor<T_SCALES>();
            RmsNorm::DataCopyImpl<T_SCALES>(scales2Local, scales2Gm_, 1, numN_);
            inQueueScales2_.EnQue(scales2Local);
        }
        if constexpr (HAS_ZEROPOINTS1) {
            LocalTensor<T_ZEROPOINTS> zeroPoints1Local = inQueueZeroPoints1_.AllocTensor<T_ZEROPOINTS>();
            RmsNorm::DataCopyImpl<T_ZEROPOINTS>(zeroPoints1Local, zeroPoints1Gm_, 1, numN_);
            inQueueZeroPoints1_.EnQue(zeroPoints1Local);
        }
        if constexpr (HAS_ZEROPOINTS2) {
            LocalTensor<T_ZEROPOINTS> zeroPoints2Local = inQueueZeroPoints2_.AllocTensor<T_ZEROPOINTS>();
            RmsNorm::DataCopyImpl<T_ZEROPOINTS>(zeroPoints2Local, zeroPoints2Gm_, 1, numN_);
            inQueueZeroPoints2_.EnQue(zeroPoints2Local);
        }
    }

    __aicore__ inline void Compute(
        uint64_t mInnerIdx, uint64_t gmOffset, LocalTensor<T_X>& gammaLocal, LocalTensor<T_X>& betaLocal,
        LocalTensor<T_SCALES>& scales1Local, LocalTensor<T_ZEROPOINTS>& zeroPoints1Local,
        LocalTensor<T_SCALES>& scales2Local, LocalTensor<T_ZEROPOINTS>& zeroPoints2Local)
    {
        LocalTensor<T_X> x1Local = inQueueX1_.DeQue<T_X>();
        LocalTensor<T_X> x2Local = inQueueX2_.DeQue<T_X>();
        LocalTensor<float> reduceLocal = reduceBuf_.Get<float>();
        LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
        uint64_t dupLen = baseNReduceAlign_ - baseNDtypeAlign_;
        if (dupLen > 0) {
            Duplicate(x1Local[baseNDtypeAlign_], (T_X)0.0, dupLen);
            Duplicate(x2Local[baseNDtypeAlign_], (T_X)0.0, dupLen);
        }
        Duplicate(reduceLocal, (float)0.0, reduceBufAlign_);
        PipeBarrier<PIPE_V>();

        LocalTensor<T_X> xOutLocal = outQueueX_.AllocTensor<T_X>();
        NormCommon::ReduceSumRstd<T_X, true, false, true>(
            rstdLocal, xOutLocal, reduceLocal, x1Local, x2Local, reduceLocal, mInnerIdx, baseNReduceAlign_, powerSplit_,
            avgFactor_, epsilon_);
        inQueueX1_.FreeTensor(x1Local);
        inQueueX2_.FreeTensor(x2Local);
        outQueueX_.EnQue<T_X>(xOutLocal);

        // V2: Compute and output res_out BEFORE beta addition
        if constexpr (HAS_RES_OUT) {
            LocalTensor<T_X> resOutLocal = outQueueResOut_.AllocTensor<T_X>();
            ComputeResOut<T_X>(resOutLocal, xOutLocal, rstdLocal, gammaLocal, mInnerIdx, baseNDtypeAlign_);
            outQueueResOut_.EnQue<T_X>(resOutLocal);
        }

        LocalTensor<T_Y> y1Local = outQueueY1_.AllocTensor<T_Y>();
        LocalTensor<T_Y> y2Local;
        if constexpr (HAS_Y2) {
            y2Local = outQueueY2_.AllocTensor<T_Y>();
        }

        SetOverflowMode<T_Y>(0);
        if (divMode_) {
            ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, HAS_ZEROPOINTS1, HAS_BETA, true>(
                y1Local, xOutLocal, rstdLocal, gammaLocal, betaLocal, scales1Local, zeroPoints1Local, mInnerIdx, baseNDtypeAlign_);
            if constexpr (HAS_Y2) {
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, HAS_SCALE2, HAS_ZEROPOINTS2, HAS_BETA, true>(
                    y2Local, xOutLocal, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, mInnerIdx, baseNDtypeAlign_);
            }
        } else {
            ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, true, HAS_ZEROPOINTS1, HAS_BETA, false>(
                y1Local, xOutLocal, rstdLocal, gammaLocal, betaLocal, scales1Local, zeroPoints1Local, mInnerIdx, baseNDtypeAlign_);
            if constexpr (HAS_Y2) {
                ComputeY<T_X, T_Y, T_SCALES, T_ZEROPOINTS, HAS_SCALE2, HAS_ZEROPOINTS2, HAS_BETA, false>(
                    y2Local, xOutLocal, rstdLocal, gammaLocal, betaLocal, scales2Local, zeroPoints2Local, mInnerIdx, baseNDtypeAlign_);
            }
        }
        SetOverflowMode<T_Y>(oriOverflowMode_);

        // CopyOut x (HAS_BETA controls whether xOut GM is valid)
        if constexpr (HAS_BETA) {
            CopyOutX(xGm_, outQueueX_, gmOffset, numN_);
        } else {
            // DeQue and free xOutLocal even when not copying out (ReduceSumRstd needs outQueueX_)
            LocalTensor<T_X> xTmp = outQueueX_.DeQue<T_X>();
            outQueueX_.FreeTensor(xTmp);
        }

        // V2: CopyOut res_out
        if constexpr (HAS_RES_OUT) {
            CopyOutResOut<T_X>(resOutGm_, outQueueResOut_, gmOffset, numN_);
        }

        outQueueY1_.EnQue<T_Y>(y1Local);
        if constexpr (HAS_Y2) {
            outQueueY2_.EnQue<T_Y>(y2Local);
        }
    }

    /**
     * @brief Compute res_out = x * rstd * gamma (without beta), cast to T_X
     * Reuses the fp32 computation path from V1 ComputeY but stops before beta addition
     */
    __aicore__ inline void ComputeResOut(
        LocalTensor<T_X>& resOutLocal, LocalTensor<T_X>& xLocal, LocalTensor<float>& rstdLocal,
        LocalTensor<T_X>& gammaLocal, uint32_t rstdOffset, uint32_t count)
    {
        uint32_t sreg = (uint32_t)count;
        uint16_t repeatTimes = CeilDivision(count, V_LENGTH);

        __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        __local_mem__ T_X* gammaAddr = (__ubuf__ T_X*)gammaLocal.GetPhyAddr();
        __local_mem__ T_X* resOutAddr = (__ubuf__ T_X*)resOutLocal.GetPhyAddr();

        if constexpr (IsSameType<T_X, float>::value) {
            __VEC_SCOPE__
            {
                RegTensor<float> xReg, rstdReg, gammaReg;
                RegTensor<float> resReg;
                MaskReg maskReg;
                DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
                for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    DataCopy(xReg, xAddr + i * V_LENGTH);
                    DataCopy(gammaReg, gammaAddr + i * V_LENGTH);
                    Mul(xReg, xReg, rstdReg, maskReg);
                    Mul(xReg, xReg, gammaReg, maskReg);
                    DataCopy<float, StoreDist::DIST_NORM>(resOutAddr + i * V_LENGTH, xReg, maskReg);
                }
            }
        } else {
            __VEC_SCOPE__
            {
                RegTensor<T_X> xReg, gammaReg;
                RegTensor<float> rstdReg;
                RegTensor<float> xRegFp32, gammaRegFp32;
                RegTensor<T_X> resReg;
                MaskReg maskReg;
                DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
                for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    DataCopy<T_X, LoadDist::DIST_UNPACK_B16>(xReg, xAddr + i * V_LENGTH);
                    DataCopy<T_X, LoadDist::DIST_UNPACK_B16>(gammaReg, gammaAddr + i * V_LENGTH);
                    Cast<float, T_X, NormCommon::castTraitB162B32>(xRegFp32, xReg, maskReg);
                    Cast<float, T_X, NormCommon::castTraitB162B32>(gammaRegFp32, gammaReg, maskReg);
                    Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
                    Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
                    Cast<T_X, float, NormCommon::castTraitB322B16>(resReg, xRegFp32, maskReg);
                    DataCopy<T_X, StoreDist::DIST_PACK_B32>(resOutAddr + i * V_LENGTH, resReg, maskReg);
                }
            }
        }
    }

private:
    TPipe* pipe_ = nullptr;
    // GM Buffer
    GlobalTensor<T_X> x1Gm_;
    GlobalTensor<T_X> x2Gm_;
    GlobalTensor<T_X> gammaGm_;
    GlobalTensor<T_X> betaGm_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> resOutGm_;  // V2: res_out GM
    GlobalTensor<T_SCALES> scales1Gm_, scales2Gm_;
    GlobalTensor<T_ZEROPOINTS> zeroPoints1Gm_, zeroPoints2Gm_;
    GlobalTensor<T_Y> y1Gm_;
    GlobalTensor<T_Y> y2Gm_;
    // UB Buffer
    TQue<QuePosition::VECIN, 1> inQueueX1_, inQueueX2_, inQueueGamma_;
    TQue<QuePosition::VECIN, 1> inQueueBeta_;
    TQue<QuePosition::VECIN, 1> inQueueScales1_, inQueueScales2_, inQueueZeroPoints1_, inQueueZeroPoints2_;
    TQue<QuePosition::VECOUT, 1> outQueueY1_, outQueueY2_, outQueueX_;
    TQue<QuePosition::VECOUT, 1> outQueueResOut_;  // V2: res_out UB queue
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> reduceBuf_;

    // Tiling data
    uint64_t numN_{0};
    uint64_t numM_{0};
    uint64_t baseM_{0};
    uint64_t baseN_{0};
    uint32_t divMode_{0};
    uint64_t baseNDtypeAlign_{0};
    uint64_t baseNReduceAlign_{0};
    uint64_t reduceBufAlign_{0};
    uint64_t powerSplit_{0};
    uint64_t mPerCore_{0};
    uint64_t mLastCore_{0};
    float epsilon_{0};
    float avgFactor_{0};
    // Platform
    int64_t blockIdx_{0};
    int64_t blockNum_{0};
    // Cal params
    uint64_t mCore_;
    uint64_t mCnt_;
    uint64_t tailM_;
    uint64_t baseNB8Align_;
    int64_t oriOverflowMode_{0};
};
} // namespace AddRmsNormQuantV2
#endif // ADD_RMS_NORM_QUANT_V2_REGBASE_H_
