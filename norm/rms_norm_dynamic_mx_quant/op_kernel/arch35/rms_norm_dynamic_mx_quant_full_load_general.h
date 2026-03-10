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
    static constexpr int64_t BLOCK_ALIGN = 8;

public:
    __aicore__ inline KernelRmsNormDynamicMxQuantFullLoadGeneral()
    {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mxscale, GM_ADDR rstd,
        const RmsNormDynamicMxQuantFullLoadGeneralTilingData* tiling)
    {
#if (__NPU_ARCH__ == 3510)
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif

        numM_ = tiling->numM;
        numN_ = tiling->numN;
        mPerCore_ = tiling->mPerCore;
        mLastCore_ = tiling->mLastCore;
        epsilon_ = tiling->epsilon;
        isOutputRstd_ = tiling->isOutputRstd;
        dstType_ = tiling->dstType;
        roundMode_ = tiling->roundMode;

        curBlockIdx_ = GetBlockIdx();
        curM_ = (curBlockIdx_ < tiling->usedCoreNum - 1) ? mPerCore_ : mLastCore_;
        mOffset_ = curBlockIdx_ * mPerCore_;

        numNAlign_ = (numN_ + VF_LEN_FP32 - 1) / VF_LEN_FP32 * VF_LEN_FP32;
        numBlocks_ = (numN_ + BLOCK_SIZE - 1) / BLOCK_SIZE;

        if constexpr (std::is_same<T_Y, fp8_e4m3fn_t>::value) {
            f8Emax_ = FP8_E4M3_MAX_EXP;
            dtypeMax = FP8_E4M3_MAX;
        } else {
            f8Emax_ = FP8_E5M2_MAX_EXP;
            dtypeMax = FP8_E5M2_MAX;
        }

        // TPipe pipe_;
        // TQue<QuePosition::VECIN, 1> inQueueX_;
        // TQue<QuePosition::VECIN, 1> inQueueGamma_;
        // TQue<QuePosition::VECIN, 1> inQueueBeta_;
        // TQue<QuePosition::VECOUT, 1> outQueueY_;
        // TQue<QuePosition::VECOUT, 1> outQueueRstd_;
        // TQue<QuePosition::VECOUT, 1> outQueueMxscale_;
        // TBuf<TPosition::VECCALC> xNormBuf_;
        // TBuf<TPosition::VECCALC> rstdBuf_;
        // TBuf<TPosition::VECCALC> tmpBuf_;

        xGm_.SetGlobalBuffer((__gm__ T_X*)x + mOffset_ * numN_, curM_ * numN_);
        gammaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)gamma, numN_);
        if (beta != nullptr) {
            betaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)beta, numN_);
            hasBeta_ = true;
        }

        yGm_.SetGlobalBuffer((__gm__ uint8_t*)y + mOffset_ * numN_, curM_ * numN_);
        mxscaleGm_.SetGlobalBuffer((__gm__ uint8_t*)mxscale + mOffset_ * numBlocks_, curM_ * numBlocks_);

        if (isOutputRstd_ && rstd != nullptr) {
            rstdGm_.SetGlobalBuffer((__gm__ float*)rstd + mOffset_, curM_);
            hasRstdOutput_ = true;
        }

        int64_t xUbSize = numNAlign_ * sizeof(T_X) * DOUBLE_BUFFER;
        int64_t gammaUbSize = numNAlign_ * sizeof(T_GAMMA);
        int64_t xNormUbSize = numNAlign_ * sizeof(float);
        int64_t rstdUbSize = BLOCK_ALIGN * sizeof(float);
        int64_t yUbSize = numNAlign_ * sizeof(uint8_t);
        int64_t mxscaleUbSize = numBlocks_ * sizeof(uint8_t);
        int64_t tmpBufSize = numNAlign_ * sizeof(float);

        pipe_.InitBuffer(inQueueX_, DOUBLE_BUFFER, xUbSize);
        pipe_.InitBuffer(inQueueGamma_, 1, gammaUbSize);
        pipe_.InitBuffer(outQueueY_, DOUBLE_BUFFER, yUbSize);
        pipe_.InitBuffer(outQueueMxscale_, DOUBLE_BUFFER, mxscaleUbSize);


        pipe_.InitBuffer(xNormBuf_, xNormUbSize);
        pipe_.InitBuffer(rstdBuf_, rstdUbSize);
        if (hasBeta_) {
            pipe_.InitBuffer(inQueueBeta_, 1, gammaUbSize);
        }
        pipe_.InitBuffer(tmpBuf_, tmpBufSize);
    }

    __aicore__ inline void Process()
    {
        CopyInGamma();
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma_.DeQue<T_GAMMA>();
        LocalTensor<T_GAMMA> betaLocal;
        if (hasBeta) {
            betaLocal = inQueueBeta_.DeQue<T_GAMMA>();
        }

        // for (int64_t row = 0; row < curM_; row++) {
        //     ProcessRow(row, gammaLocal, betaLocal);
        // }

        inQueueGamma_.FreeTensor(gammaLocal);
        if (hasBeta_) {
            inQueueBeta_.FreeTensor(betaLocal);
        }
    }

private:
    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma_.AllocTensor<T_GAMMA>();
        DataCopy(gammaLocal, gammaGm_, numN_);
        inQueueGamma_.EnQue(gammaLocal);

        if (hasBeta_) {
            LocalTensor<T_GAMMA> betaLocal = inQueueBeta_.AllocTensor<T_GAMMA>();
            DataCopy(betaLocal, betaGm_, numN_);
            inQueueBeta_.EnQue(betaLocal);
        }
    }

    // __aicore__ inline void ProcessRow(int64_t row, LocalTensor<T_GAMMA>& gammaLocal, LocalTensor<T_GAMMA>&
    // betaLocal)
    // {
    //     LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
    //     DataCopy(xLocal, xGm_[row * numN_], numN_);
    //     inQueueX_.EnQue(xLocal);
    //     inQueueX_.DeQue<T_X>();

    //     LocalTensor<float> xNormLocal = xNormBuf_.Get<float>();
    //     LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();
    //     LocalTensor<float> tmpLocal = tmpBuf_.Get<float>();

    //     ComputeRmsNormRow(xLocal, gammaLocal, betaLocal, xNormLocal, rstdLocal, tmpLocal);

    //     if (hasRstdOutput_) {
    //         DataCopy(rstdGm_[row], rstdLocal, 1);
    //     }

    //     LocalTensor<uint8_t> yLocal = outQueueY_.AllocTensor<uint8_t>();
    //     LocalTensor<uint8_t> mxscaleLocal = outQueueMxscale_.AllocTensor<uint8_t>();

    //     ComputeMxQuantRow(xNormLocal, yLocal, mxscaleLocal);

    //     // DataCopy(yGm_[row * numN_], yLocal, numN_);
    //     // DataCopy(mxscaleGm_[row * numBlocks_], mxscaleLocal, numBlocks_);

    //     inQueueX_.FreeTensor(xLocal);
    //     outQueueY_.FreeTensor(yLocal);
    //     outQueueMxscale_.FreeTensor(mxscaleLocal);
    // }

    // __aicore__ inline void ComputeRmsNormRow(
    //     LocalTensor<T_X>& xLocal, LocalTensor<T_GAMMA>& gammaLocal, LocalTensor<T_GAMMA>& betaLocal,
    //     LocalTensor<float>& xNormLocal, LocalTensor<float>& rstdLocal, LocalTensor<float>& tmpLocal)
    // {
    //     __local_mem__ T_X* xAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();
    //     __local_mem__ T_GAMMA* gammaAddr = (__local_mem__ T_GAMMA*)gammaLocal.GetPhyAddr();
    //     __local_mem__ T_GAMMA* betaAddr = hasBeta_ ? (__local_mem__ T_GAMMA*)betaLocal.GetPhyAddr() : nullptr;
    //     __local_mem__ float* xNormAddr = (__local_mem__ float*)xNormLocal.GetPhyAddr();
    //     __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();

    //     uint16_t loops = (numN_ + VF_LEN_FP32 - 1) / VF_LEN_FP32;

    //     __VEC_SCOPE__
    //     {
    //         RegTensor<T_X> xReg;
    //         RegTensor<T_GAMMA> gammaReg, betaReg;
    //         RegTensor<float> xFp32Reg, gammaFp32Reg, betaFp32Reg;
    //         RegTensor<float> xSqReg, sumSqReg, rstdReg, xNormReg, tmpReg;
    //         MaskReg maskReg;
    //         MaskReg allMask = CreateMask<float, MaskPattern::ALL>();
    //         MaskReg vl1Mask = CreateMask<float, MaskPattern::VL1>();

    //         Duplicate(sumSqReg, 0.0f);
    //         int64_t sreg = numN_;

    //         for (uint16_t i = 0; i < loops; ++i) {
    //             maskReg = UpdateMask<float>(sreg);

    //             if constexpr (!IsSameType<T_X, float>::value) {
    //                 DataCopy<T_X, LoadDist::DIST_UNPACK_B16>(xReg, xAddr + i * VF_LEN_FP32);
    //                 Cast<float, T_X, CAST_B16_TO_B32>(xFp32Reg, xReg, maskReg);
    //             } else {
    //                 DataCopy(xFp32Reg, xAddr + i * VF_LEN_FP32);
    //             }

    //             Mul(xSqReg, xFp32Reg, xFp32Reg, maskReg);
    //             Add(sumSqReg, sumSqReg, xSqReg, maskReg);

    //             sreg = sreg > VF_LEN_FP32 ? sreg - VF_LEN_FP32 : 0;
    //         }

    //         ReduceSum(tmpReg, sumSqReg, allMask);
    //         DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr, tmpReg, vl1Mask);

    //         DataCopy(tmpReg, rstdAddr);
    //         Muls(tmpReg, tmpReg, 1.0f / static_cast<float>(numN_), vl1Mask);
    //         Adds(tmpReg, tmpReg, epsilon_, vl1Mask);
    //         Sqrt(rstdReg, tmpReg, vl1Mask);
    //         DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr, rstdReg, vl1Mask);

    //         Duplicate(tmpReg, 1.0f);
    //         Div(rstdReg, tmpReg, rstdReg, vl1Mask);

    //         sreg = numN_;
    //         for (uint16_t i = 0; i < loops; ++i) {
    //             maskReg = UpdateMask<float>(sreg);

    //             if constexpr (!IsSameType<T_X, float>::value) {
    //                 DataCopy<T_X, LoadDist::DIST_UNPACK_B16>(xReg, xAddr + i * VF_LEN_FP32);
    //                 DataCopy<T_GAMMA, LoadDist::DIST_UNPACK_B16>(gammaReg, gammaAddr + i * VF_LEN_FP32);
    //                 Cast<float, T_X, CAST_B16_TO_B32>(xFp32Reg, xReg, maskReg);
    //                 Cast<float, T_GAMMA, CAST_B16_TO_B32>(gammaFp32Reg, gammaReg, maskReg);
    //             } else {
    //                 DataCopy(xFp32Reg, xAddr + i * VF_LEN_FP32);
    //                 DataCopy(gammaFp32Reg, gammaAddr + i * VF_LEN_FP32);
    //             }

    //             Mul(xNormReg, xFp32Reg, rstdReg, maskReg);
    //             Mul(xNormReg, xNormReg, gammaFp32Reg, maskReg);

    //             if (hasBeta_) {
    //                 if constexpr (!IsSameType<T_GAMMA, float>::value) {
    //                     DataCopy<T_GAMMA, LoadDist::DIST_UNPACK_B16>(betaReg, betaAddr + i * VF_LEN_FP32);
    //                     Cast<float, T_GAMMA, CAST_B16_TO_B32>(betaFp32Reg, betaReg, maskReg);
    //                 } else {
    //                     DataCopy(betaFp32Reg, betaAddr + i * VF_LEN_FP32);
    //                 }
    //                 Add(xNormReg, xNormReg, betaFp32Reg, maskReg);
    //             }

    //             DataCopy(xNormAddr + i * VF_LEN_FP32, xNormReg, maskReg);

    //             sreg = sreg > VF_LEN_FP32 ? sreg - VF_LEN_FP32 : 0;
    //         }
    //     }
    // }

    // __aicore__ inline void ComputeMxQuantRow(
    //     LocalTensor<float>& xNormLocal, LocalTensor<uint8_t>& yLocal, LocalTensor<uint8_t>& mxscaleLocal)
    // {
    //     __local_mem__ float* xNormAddr = (__local_mem__ float*)xNormLocal.GetPhyAddr();
    //     __local_mem__ uint8_t* yAddr = (__local_mem__ uint8_t*)yLocal.GetPhyAddr();
    //     __local_mem__ uint8_t* mxscaleAddr = (__local_mem__ uint8_t*)mxscaleLocal.GetPhyAddr();

    //     if (roundMode_ == MODE_RINT) {
    //         ComputeMxQuantByDstType<RoundMode::CAST_RINT>(xNormAddr, yAddr, mxscaleAddr);
    //     } else if (roundMode_ == MODE_ROUND) {
    //         ComputeMxQuantByDstType<RoundMode::CAST_ROUND>(xNormAddr, yAddr, mxscaleAddr);
    //     } else {
    //         ComputeMxQuantByDstType<RoundMode::CAST_FLOOR>(xNormAddr, yAddr, mxscaleAddr);
    //     }
    // }

    // template <AscendC::RoundMode roundModeEnum>
    // __aicore__ inline void ComputeMxQuantByDstType(
    //     __local_mem__ float* xNormAddr, __local_mem__ uint8_t* yAddr, __local_mem__ uint8_t* mxscaleAddr)
    // {
    //     if (dstType_ == DST_TYPE_FP4_E2M1) {
    //         ComputeMxQuantVectorized<roundModeEnum, fp4x2_e2m1_t>(xNormAddr, yAddr, mxscaleAddr, numN_);
    //     } else if (dstType_ == DST_TYPE_FP4_E1M2) {
    //         ComputeMxQuantVectorized<roundModeEnum, fp4x2_e1m2_t>(xNormAddr, yAddr, mxscaleAddr, numN_);
    //     } else if (dstType_ == DST_TYPE_FP8_E4M3) {
    //         ComputeMxQuantVectorized<roundModeEnum, fp8_e4m3fn_t>(xNormAddr, yAddr, mxscaleAddr, numN_);
    //     } else {
    //         ComputeMxQuantVectorized<roundModeEnum, fp8_e5m2_t>(xNormAddr, yAddr, mxscaleAddr, numN_);
    //     }
    // }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inQueueX_;
    TQue<QuePosition::VECIN, 1> inQueueGamma_;
    TQue<QuePosition::VECIN, 1> inQueueBeta_;
    TQue<QuePosition::VECOUT, 1> outQueueY_;
    TQue<QuePosition::VECOUT, 1> outQueueRstd_;
    TQue<QuePosition::VECOUT, 1> outQueueMxscale_;
    TBuf<TPosition::VECCALC> xNormBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;

    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_GAMMA> gammaGm_;
    GlobalTensor<T_GAMMA> betaGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<uint8_t> mxscaleGm_;
    GlobalTensor<float> rstdGm_;

    int64_t numM_;
    int64_t numN_;
    int64_t numNAlign_;
    int64_t numBlocks_;
    int64_t mPerCore_;
    int64_t mLastCore_;
    int64_t curM_;
    int64_t mOffset_;
    int64_t curBlockIdx_;

    int64_t isOutputRstd_;
    int64_t dstType_;
    int64_t roundMode_;
    float epsilon_;
    bool hasBeta_ = false;
    bool hasRstdOutput_ = false;


    uint16_t f8Emax_ = 0;
    uint32_t dtypeMax = 0;

};

} // namespace RmsNormDynamicMxQuantNs

#endif // RMS_NORM_DYNAMIC_MX_QUANT_FULL_LOAD_GENERAL_H
