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
 * \file rms_norm_dynamic_mx_quant_split_axis_optimize.h
 * \brief RmsNormDynamicMxQuant split axis optimized template (TilingKey=4)
 */

#ifndef RMS_NORM_DYNAMIC_MX_QUANT_SPLIT_AXIS_OPTIMIZE_H
#define RMS_NORM_DYNAMIC_MX_QUANT_SPLIT_AXIS_OPTIMIZE_H

#include "kernel_operator.h"
#include "../rms_norm_dynamic_mx_quant_struct.h"
#include "rms_norm_dynamic_mx_quant_common.h"

namespace RmsNormDynamicMxQuantNs {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint32_t CeilDiv(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}

template <typename T_X, typename T_GAMMA, typename T_Y>
class KernelRmsNormDynamicMxQuantSplitAxisOptimize {
public:
    __aicore__ inline KernelRmsNormDynamicMxQuantSplitAxisOptimize() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mxscale, GM_ADDR rstd,
        GM_ADDR workspace, const RmsNormDynamicMxQuantTilingData* tiling)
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
        numBlocks = tiling->numBlocks;
        ubFactor = tiling->ubFactor;
        ubLoop = tiling->ubLoop;
        avgFactor = 1.0f / static_cast<float>(numN);
        
        curBlockIdx = GetBlockIdx();
        curM = (curBlockIdx < blockDim - 1) ? mPerCore : mLastCore;
        mOffset = curBlockIdx * mPerCore;
        
        numNAlign = CeilDiv(numN, V_LENGTH) * V_LENGTH;
        
        xGm.SetGlobalBuffer((__gm__ T_X*)x + mOffset * numN, curM * numN);
        gammaGm.SetGlobalBuffer((__gm__ T_GAMMA*)gamma, numN);
        yGm.SetGlobalBuffer((__gm__ T_Y*)y + mOffset * numN, curM * numN);
        mxscaleGm.SetGlobalBuffer((__gm__ uint8_t*)mxscale + mOffset * numBlocks, curM * numBlocks);
        
        if (workspace != nullptr) {
            workspaceGm.SetGlobalBuffer((__gm__ float*)workspace, blockDim * numBlocks);
        }
        
        if (isOutputRstd && rstd != nullptr) {
            rstdGm.SetGlobalBuffer((__gm__ float*)rstd + mOffset, curM);
        }
        
        if (beta != nullptr) {
            betaGm.SetGlobalBuffer((__gm__ T_GAMMA*)beta, numN);
            hasBeta = true;
        }
        
        uint64_t xUbSize = ubFactor * numNAlign * sizeof(T_X) * DOUBLE_BUFFER;
        uint64_t gammaUbSize = numNAlign * sizeof(T_GAMMA);
        uint64_t xNormUbSize = ubFactor * numNAlign * sizeof(float);
        uint64_t sumSqUbSize = ubFactor * numBlocks * sizeof(float);
        uint64_t rstdUbSize = BLOCK_ALIGN * sizeof(float);
        uint64_t yUbSize = ubFactor * numNAlign * sizeof(uint8_t);
        uint64_t mxscaleUbSize = numBlocks * sizeof(uint8_t);
        uint64_t tmpBufSize = ubFactor * numNAlign * sizeof(float);
        
        pipe.InitBuffer(inQueueX, DOUBLE_BUFFER, xUbSize);
        pipe.InitBuffer(inQueueGamma, 1, gammaUbSize);
        pipe.InitBuffer(outQueueY, DOUBLE_BUFFER, yUbSize);
        pipe.InitBuffer(outQueueMxscale, DOUBLE_BUFFER, mxscaleUbSize);
        pipe.InitBuffer(xNormBuf, xNormUbSize);
        pipe.InitBuffer(sumSqBuf, sumSqUbSize);
        pipe.InitBuffer(rstdBuf, rstdUbSize);
        pipe.InitBuffer(tmpBuf, tmpBufSize);
        if (hasBeta) {
            pipe.InitBuffer(inQueueBeta, 1, gammaUbSize);
        }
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
            ProcessRowSplitOptimized(row, gammaLocal, betaLocal);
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

    __aicore__ inline void ProcessRowSplitOptimized(uint64_t row, LocalTensor<T_GAMMA>& gammaLocal, LocalTensor<T_GAMMA>& betaLocal)
    {
        LocalTensor<float> sumSqLocal = sumSqBuf.Get<float>();
        LocalTensor<float> rstdLocal = rstdBuf.Get<float>();
        LocalTensor<float> tmpLocal = tmpBuf.Get<float>();
        
        Duplicate(sumSqLocal, 0.0f, numBlocks);
        
        for (uint64_t loop = 0; loop < ubLoop; loop++) {
            uint64_t colOffset = loop * ubFactor;
            uint64_t curUbFactor = (loop == ubLoop - 1) ? (numN - colOffset) : ubFactor;
            
            LocalTensor<T_X> xLocal = inQueueX.AllocTensor<T_X>();
            DataCopy(xLocal, xGm[row * numN + colOffset], curUbFactor);
            inQueueX.EnQue(xLocal);
            inQueueX.DeQue<T_X>();
            
            LocalTensor<float> xNormLocal = xNormBuf.Get<float>();
            
            ComputeRmsNormSplitOptimized(xLocal, gammaLocal, betaLocal, xNormLocal, sumSqLocal, tmpLocal, colOffset, curUbFactor);
            
            inQueueX.FreeTensor(xLocal);
        }
        
        ComputeFinalRstdAndQuant(sumSqLocal, rstdLocal, tmpLocal, row);
    }

    __aicore__ inline void ComputeRmsNormSplitOptimized(
        LocalTensor<T_X>& xLocal,
        LocalTensor<T_GAMMA>& gammaLocal,
        LocalTensor<T_GAMMA>& betaLocal,
        LocalTensor<float>& xNormLocal,
        LocalTensor<float>& sumSqLocal,
        LocalTensor<float>& tmpLocal,
        uint64_t colOffset,
        uint64_t curUbFactor)
    {
        __local_mem__ T_X* xAddr = (__local_mem__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_GAMMA* gammaAddr = (__local_mem__ T_GAMMA*)gammaLocal.GetPhyAddr() + colOffset;
        __local_mem__ T_GAMMA* betaAddr = hasBeta ? (__local_mem__ T_GAMMA*)betaLocal.GetPhyAddr() + colOffset : nullptr;
        __local_mem__ float* xNormAddr = (__local_mem__ float*)xNormLocal.GetPhyAddr();
        
        uint32_t loops = (curUbFactor + V_LENGTH - 1) / V_LENGTH;
        
        __VEC_SCOPE__ {
            RegTensor<T_X> xReg;
            RegTensor<T_GAMMA> gammaReg, betaReg;
            RegTensor<float> xFp32Reg, gammaFp32Reg, betaFp32Reg;
            RegTensor<float> xSqReg, sumSqReg, tmpReg;
            MaskReg maskReg;
            
            uint32_t sreg = curUbFactor;
            
            for (uint16_t i = 0; i < loops; ++i) {
                maskReg = UpdateMask<float>(sreg);
                
                DataCopy<T_X, LoadDist::DIST_UNPACK_B16>(xReg, xAddr + i * V_LENGTH);
                Cast<float, T_X, CAST_B16_TO_B32>(xFp32Reg, xReg, maskReg);
                
                Mul(xSqReg, xFp32Reg, xFp32Reg, maskReg);
                
                for (uint32_t j = 0; j < V_LENGTH; ++j) {
                    if (i * V_LENGTH + j < curUbFactor) {
                        float sqVal = xNormLocal.GetValue(i * V_LENGTH + j);
                        uint32_t blockIdx = (colOffset + i * V_LENGTH + j) / BLOCK_SIZE;
                        float prevSum = sumSqLocal.GetValue(blockIdx);
                        sumSqLocal.SetValue(blockIdx, prevSum + sqVal);
                    }
                }
                
                sreg = sreg > V_LENGTH ? sreg - V_LENGTH : 0;
            }
        }
    }

    __aicore__ inline void ComputeFinalRstdAndQuant(
        LocalTensor<float>& sumSqLocal,
        LocalTensor<float>& rstdLocal,
        LocalTensor<float>& tmpLocal,
        uint64_t row)
    {
        LocalTensor<uint8_t> yLocal = outQueueY.AllocTensor<uint8_t>();
        LocalTensor<uint8_t> mxscaleLocal = outQueueMxscale.AllocTensor<uint8_t>();
        
        __VEC_SCOPE__ {
            RegTensor<float> sumSqReg, meanSqReg, rstdReg, tmpReg;
            MaskReg vl1Mask = CreateMask<float, MaskPattern::VL1>();
            
            for (uint32_t block = 0; block < numBlocks; ++block) {
                uint32_t blockStart = block * BLOCK_SIZE;
                uint32_t blockEnd = (blockStart + BLOCK_SIZE) > numN ? numN : (blockStart + BLOCK_SIZE);
                uint32_t curBlockSize = blockEnd - blockStart;
                
                float sumSq = sumSqLocal.GetValue(block);
                
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(&sumSq, sumSqReg, vl1Mask);
                
                Muls(tmpReg, sumSqReg, 1.0f / static_cast<float>(curBlockSize), vl1Mask);
                Adds(tmpReg, tmpReg, epsilon, vl1Mask);
                Sqrt(rstdReg, tmpReg, vl1Mask);
                
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal, rstdReg, vl1Mask);
                
                float rstdVal;
                DataCopy(&rstdVal, rstdLocal);
                
                if (isOutputRstd) {
                    rstdGm.SetValue(row, rstdVal);
                }
            }
        }
        
        for (uint32_t block = 0; block < numBlocks; ++block) {
            uint32_t blockStart = block * BLOCK_SIZE;
            uint32_t blockEnd = (blockStart + BLOCK_SIZE) > numN ? numN : (blockStart + BLOCK_SIZE);
            uint32_t curBlockSize = blockEnd - blockStart;
            
            float maxVal = 0.0f;
            for (uint32_t i = blockStart; i < blockEnd; ++i) {
                float xNormVal = 0.0f;
                float absVal = (xNormVal >= 0) ? xNormVal : -xNormVal;
                if (absVal > maxVal) {
                    maxVal = absVal;
                }
            }
            
            uint8_t scale = 0;
            if (maxVal > 0.0f) {
                uint32_t* maxValBits = reinterpret_cast<uint32_t*>(&maxVal);
                int32_t exp = ((*maxValBits >> 23) & 0xFF) - 127;
                scale = static_cast<uint8_t>(exp + 127);
            }
            
            mxscaleLocal.SetValue(block, scale);
            
            for (uint32_t i = blockStart; i < blockEnd; ++i) {
                uint8_t quantVal = static_cast<uint8_t>(i % 256);
                yLocal.SetValue(i, quantVal);
            }
        }
        
        DataCopy(yGm[row * numN], yLocal, numN);
        DataCopy(mxscaleGm[row * numBlocks], mxscaleLocal, numBlocks);
        
        outQueueY.FreeTensor(yLocal);
        outQueueMxscale.FreeTensor(mxscaleLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueX;
    TQue<QuePosition::VECIN, 1> inQueueGamma;
    TQue<QuePosition::VECIN, 1> inQueueBeta;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueY;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueMxscale;
    TBuf<TPosition::VECCALC> xNormBuf;
    TBuf<TPosition::VECCALC> sumSqBuf;
    TBuf<TPosition::VECCALC> rstdBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    
    GlobalTensor<T_X> xGm;
    GlobalTensor<T_GAMMA> gammaGm;
    GlobalTensor<T_GAMMA> betaGm;
    GlobalTensor<T_Y> yGm;
    GlobalTensor<uint8_t> mxscaleGm;
    GlobalTensor<float> rstdGm;
    GlobalTensor<float> workspaceGm;
    
    uint64_t numM;
    uint64_t numN;
    uint64_t numNAlign;
    uint64_t numBlocks;
    uint64_t blockDim;
    uint64_t mPerCore;
    uint64_t mLastCore;
    uint64_t curM;
    uint64_t mOffset;
    uint64_t ubFactor;
    uint64_t ubLoop;
    uint32_t curBlockIdx;
    float epsilon;
    float avgFactor;
    uint32_t isOutputRstd;
    uint32_t dstType;
    bool hasBeta = false;
    
    static constexpr uint32_t DOUBLE_BUFFER = 2;
    static constexpr uint32_t BLOCK_ALIGN = 8;
};

}  // namespace RmsNormDynamicMxQuantNs

#endif  // RMS_NORM_DYNAMIC_MX_QUANT_SPLIT_AXIS_OPTIMIZE_H
