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

#include "kernel_operator.h"
#include "../rms_norm_dynamic_mx_quant_struct.h"
#include "rms_norm_dynamic_mx_quant_common.h"

namespace RmsNormDynamicMxQuantNs {

using namespace AscendC;
using namespace AscendC::MicroAPI;

template <typename T_X, typename T_GAMMA, typename T_Y>
class KernelRmsNormDynamicMxQuantFullLoadGeneral {
    static constexpr uint32_t DOUBLE_BUFFER = 2;
    static constexpr uint32_t BLOCK_ALIGN = 8;

public:
    __aicore__ inline KernelRmsNormDynamicMxQuantFullLoadGeneral() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mxscale, GM_ADDR rstd,
        const RmsNormDynamicMxQuantTilingData* tiling)
    {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        
        numM = tiling->numM;
        numN = tiling->numN;
        blockDim = tiling->blockDim;
        mPerCore = tiling->mPerCore;
        mLastCore = tiling->mLastCore;
        epsilon = tiling->epsilon;
        isOutputRstd = tiling->isOutputRstd;
        dstType = tiling->dstType;
        roundMode = tiling->roundMode;
        
        curBlockIdx = GetBlockIdx();
        curM = (curBlockIdx < blockDim - 1) ? mPerCore : mLastCore;
        mOffset = curBlockIdx * mPerCore;
        
        numNAlign = (numN + VF_LEN_FP32 - 1) / VF_LEN_FP32 * VF_LEN_FP32;
        numBlocks = (numN + BLOCK_SIZE - 1) / BLOCK_SIZE;
        
        xGm.SetGlobalBuffer((__gm__ T_X*)x + mOffset * numN, curM * numN);
        gammaGm.SetGlobalBuffer((__gm__ T_GAMMA*)gamma, numN);
        yGm.SetGlobalBuffer((__gm__ T_Y*)y + mOffset * numN, curM * numN);
        mxscaleGm.SetGlobalBuffer((__gm__ uint8_t*)mxscale + mOffset * numBlocks, curM * numBlocks);
        
        if (isOutputRstd && rstd != nullptr) {
            rstdGm.SetGlobalBuffer((__gm__ float*)rstd + mOffset, curM);
            hasRstdOutput = true;
        }
        
        if (beta != nullptr) {
            betaGm.SetGlobalBuffer((__gm__ T_GAMMA*)beta, numN);
            hasBeta = true;
        }
        
        uint64_t xUbSize = numNAlign * sizeof(T_X) * DOUBLE_BUFFER;
        uint64_t gammaUbSize = numNAlign * sizeof(T_GAMMA);
        uint64_t xNormUbSize = numNAlign * sizeof(float);
        uint64_t rstdUbSize = BLOCK_ALIGN * sizeof(float);
        uint64_t yUbSize = numNAlign * sizeof(uint8_t);
        uint64_t mxscaleUbSize = numBlocks * sizeof(uint8_t);
        uint64_t tmpBufSize = numNAlign * sizeof(float);
        
        pipe.InitBuffer(inQueueX, DOUBLE_BUFFER, xUbSize);
        pipe.InitBuffer(inQueueGamma, 1, gammaUbSize);
        pipe.InitBuffer(outQueueY, DOUBLE_BUFFER, yUbSize);
        pipe.InitBuffer(outQueueMxscale, DOUBLE_BUFFER, mxscaleUbSize);
        pipe.InitBuffer(xNormBuf, xNormUbSize);
        pipe.InitBuffer(rstdBuf, rstdUbSize);
        if (hasBeta) {
            pipe.InitBuffer(inQueueBeta, 1, gammaUbSize);
        }
        pipe.InitBuffer(tmpBuf, tmpBufSize);
    }

    __aicore__ inline void Process()
    {
        CopyInGamma();
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma.DeQue<T_GAMMA>();
        LocalTensor<T_GAMMA> betaLocal;
        if (hasBeta) {
            betaLocal = inQueueBeta.DeQue<T_GAMMA>();
        }
        
        for (uint64_t row = 0; row < curM; row++) {
            ProcessRow(row, gammaLocal, betaLocal);
        }
        
        inQueueGamma.FreeTensor(gammaLocal);
        if (hasBeta) {
            inQueueBeta.FreeTensor(betaLocal);
        }
    }

private:
    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma.AllocTensor<T_GAMMA>();
        DataCopy(gammaLocal, gammaGm, numN);
        inQueueGamma.EnQue(gammaLocal);
        
        if (hasBeta) {
            LocalTensor<T_GAMMA> betaLocal = inQueueBeta.AllocTensor<T_GAMMA>();
            DataCopy(betaLocal, betaGm, numN);
            inQueueBeta.EnQue(betaLocal);
        }
    }

    __aicore__ inline void ProcessRow(uint64_t row, LocalTensor<T_GAMMA>& gammaLocal, LocalTensor<T_GAMMA>& betaLocal)
    {
        LocalTensor<T_X> xLocal = inQueueX.AllocTensor<T_X>();
        DataCopy(xLocal, xGm[row * numN], numN);
        inQueueX.EnQue(xLocal);
        inQueueX.DeQue<T_X>();
        
        LocalTensor<float> xNormLocal = xNormBuf.Get<float>();
        LocalTensor<float> rstdLocal = rstdBuf.Get<float>();
        LocalTensor<float> tmpLocal = tmpBuf.Get<float>();
        
        ComputeRmsNormRow(xLocal, gammaLocal, betaLocal, xNormLocal, rstdLocal, tmpLocal);
        
        if (hasRstdOutput) {
            DataCopy(rstdGm[row], rstdLocal, 1);
        }
        
        LocalTensor<uint8_t> yLocal = outQueueY.AllocTensor<uint8_t>();
        LocalTensor<uint8_t> mxscaleLocal = outQueueMxscale.AllocTensor<uint8_t>();
        
        ComputeMxQuantRow(xNormLocal, yLocal, mxscaleLocal);
        
        DataCopy(yGm[row * numN], yLocal, numN);
        DataCopy(mxscaleGm[row * numBlocks], mxscaleLocal, numBlocks);
        
        inQueueX.FreeTensor(xLocal);
        outQueueY.FreeTensor(yLocal);
        outQueueMxscale.FreeTensor(mxscaleLocal);
    }

    __aicore__ inline void ComputeRmsNormRow(
        LocalTensor<T_X>& xLocal,
        LocalTensor<T_GAMMA>& gammaLocal,
        LocalTensor<T_GAMMA>& betaLocal,
        LocalTensor<float>& xNormLocal,
        LocalTensor<float>& rstdLocal,
        LocalTensor<float>& tmpLocal)
    {
        __local_mem__ T_X* xAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaAddr = (__local_mem__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* betaAddr = hasBeta ? (__local_mem__ T_GAMMA*)betaLocal.GetPhyAddr() : nullptr;
        __local_mem__ float* xNormAddr = (__local_mem__ float*)xNormLocal.GetPhyAddr();
        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdLocal.GetPhyAddr();
        
        uint32_t loops = (numN + VF_LEN_FP32 - 1) / VF_LEN_FP32;
        
        __VEC_SCOPE__ {
            RegTensor<T_X> xReg;
            RegTensor<T_GAMMA> gammaReg, betaReg;
            RegTensor<float> xFp32Reg, gammaFp32Reg, betaFp32Reg;
            RegTensor<float> xSqReg, sumSqReg, rstdReg, xNormReg, tmpReg;
            MaskReg maskReg;
            MaskReg allMask = CreateMask<float, MaskPattern::ALL>();
            MaskReg vl1Mask = CreateMask<float, MaskPattern::VL1>();
            
            Duplicate(sumSqReg, 0.0f);
            uint32_t sreg = numN;
            
            for (uint16_t i = 0; i < loops; ++i) {
                maskReg = UpdateMask<float>(sreg);
                
                if constexpr (!IsSameType<T_X, float>::value) {
                    DataCopy<T_X, LoadDist::DIST_UNPACK_B16>(xReg, xAddr + i * VF_LEN_FP32);
                    Cast<float, T_X, CAST_B16_TO_B32>(xFp32Reg, xReg, maskReg);
                } else {
                    DataCopy(xFp32Reg, xAddr + i * VF_LEN_FP32);
                }
                
                Mul(xSqReg, xFp32Reg, xFp32Reg, maskReg);
                Add(sumSqReg, sumSqReg, xSqReg, maskReg);
                
                sreg = sreg > VF_LEN_FP32 ? sreg - VF_LEN_FP32 : 0;
            }
            
            ReduceSum(tmpReg, sumSqReg, allMask);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr, tmpReg, vl1Mask);
            
            DataCopy(tmpReg, rstdAddr);
            Muls(tmpReg, tmpReg, 1.0f / static_cast<float>(numN), vl1Mask);
            Adds(tmpReg, tmpReg, epsilon, vl1Mask);
            Sqrt(rstdReg, tmpReg, vl1Mask);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdAddr, rstdReg, vl1Mask);
            
            Duplicate(tmpReg, 1.0f);
            Div(rstdReg, tmpReg, rstdReg, vl1Mask);
            
            sreg = numN;
            for (uint16_t i = 0; i < loops; ++i) {
                maskReg = UpdateMask<float>(sreg);
                
                if constexpr (!IsSameType<T_X, float>::value) {
                    DataCopy<T_X, LoadDist::DIST_UNPACK_B16>(xReg, xAddr + i * VF_LEN_FP32);
                    DataCopy<T_GAMMA, LoadDist::DIST_UNPACK_B16>(gammaReg, gammaAddr + i * VF_LEN_FP32);
                    Cast<float, T_X, CAST_B16_TO_B32>(xFp32Reg, xReg, maskReg);
                    Cast<float, T_GAMMA, CAST_B16_TO_B32>(gammaFp32Reg, gammaReg, maskReg);
                } else {
                    DataCopy(xFp32Reg, xAddr + i * VF_LEN_FP32);
                    DataCopy(gammaFp32Reg, gammaAddr + i * VF_LEN_FP32);
                }
                
                Mul(xNormReg, xFp32Reg, rstdReg, maskReg);
                Mul(xNormReg, xNormReg, gammaFp32Reg, maskReg);
                
                if (hasBeta) {
                    if constexpr (!IsSameType<T_GAMMA, float>::value) {
                        DataCopy<T_GAMMA, LoadDist::DIST_UNPACK_B16>(betaReg, betaAddr + i * VF_LEN_FP32);
                        Cast<float, T_GAMMA, CAST_B16_TO_B32>(betaFp32Reg, betaReg, maskReg);
                    } else {
                        DataCopy(betaFp32Reg, betaAddr + i * VF_LEN_FP32);
                    }
                    Add(xNormReg, xNormReg, betaFp32Reg, maskReg);
                }
                
                DataCopy(xNormAddr + i * VF_LEN_FP32, xNormReg, maskReg);
                
                sreg = sreg > VF_LEN_FP32 ? sreg - VF_LEN_FP32 : 0;
            }
        }
    }

    __aicore__ inline void ComputeMxQuantRow(
        LocalTensor<float>& xNormLocal,
        LocalTensor<uint8_t>& yLocal,
        LocalTensor<uint8_t>& mxscaleLocal)
    {
        __local_mem__ float* xNormAddr = (__local_mem__ float*)xNormLocal.GetPhyAddr();
        __local_mem__ uint8_t* yAddr = (__local_mem__ uint8_t*)yLocal.GetPhyAddr();
        __local_mem__ uint8_t* mxscaleAddr = (__local_mem__ uint8_t*)mxscaleLocal.GetPhyAddr();
        
        if (roundMode == MODE_RINT) {
            ComputeMxQuantByDstType<RoundMode::CAST_RINT>(xNormAddr, yAddr, mxscaleAddr);
        } else if (roundMode == MODE_ROUND) {
            ComputeMxQuantByDstType<RoundMode::CAST_ROUND>(xNormAddr, yAddr, mxscaleAddr);
        } else {
            ComputeMxQuantByDstType<RoundMode::CAST_FLOOR>(xNormAddr, yAddr, mxscaleAddr);
        }
    }

    template <AscendC::RoundMode roundModeEnum>
    __aicore__ inline void ComputeMxQuantByDstType(
        __local_mem__ float* xNormAddr,
        __local_mem__ uint8_t* yAddr,
        __local_mem__ uint8_t* mxscaleAddr)
    {
        if (dstType == DST_TYPE_FP4_E2M1) {
            ComputeMxQuantVectorized<roundModeEnum, fp4x2_e2m1_t>(
                xNormAddr, yAddr, mxscaleAddr, numN);
        } else if (dstType == DST_TYPE_FP4_E1M2) {
            ComputeMxQuantVectorized<roundModeEnum, fp4x2_e1m2_t>(
                xNormAddr, yAddr, mxscaleAddr, numN);
        } else if (dstType == DST_TYPE_FP8_E4M3) {
            ComputeMxQuantVectorized<roundModeEnum, fp8_e4m3fn_t>(
                xNormAddr, yAddr, mxscaleAddr, numN);
        } else {
            ComputeMxQuantVectorized<roundModeEnum, fp8_e5m2_t>(
                xNormAddr, yAddr, mxscaleAddr, numN);
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueX;
    TQue<QuePosition::VECIN, 1> inQueueGamma;
    TQue<QuePosition::VECIN, 1> inQueueBeta;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueY;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueMxscale;
    TBuf<TPosition::VECCALC> xNormBuf;
    TBuf<TPosition::VECCALC> rstdBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    
    GlobalTensor<T_X> xGm;
    GlobalTensor<T_GAMMA> gammaGm;
    GlobalTensor<T_GAMMA> betaGm;
    GlobalTensor<T_Y> yGm;
    GlobalTensor<uint8_t> mxscaleGm;
    GlobalTensor<float> rstdGm;
    
    uint64_t numM;
    uint64_t numN;
    uint64_t numNAlign;
    uint64_t numBlocks;
    uint64_t blockDim;
    uint64_t mPerCore;
    uint64_t mLastCore;
    uint64_t curM;
    uint64_t mOffset;
    uint32_t curBlockIdx;
    float epsilon;
    uint32_t isOutputRstd;
    uint32_t dstType;
    uint32_t roundMode;
    bool hasBeta = false;
    bool hasRstdOutput = false;
};

}  // namespace RmsNormDynamicMxQuantNs

#endif  // RMS_NORM_DYNAMIC_MX_QUANT_FULL_LOAD_GENERAL_H
