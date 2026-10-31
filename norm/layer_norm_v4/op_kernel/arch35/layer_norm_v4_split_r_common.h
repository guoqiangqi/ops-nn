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
 * \file layer_norm_v4_split_r_common.h
 * \brief BatchNormV3 cross-core mean/variance finalization for SplitR.
 */
#ifndef LAYER_NORM_V4_SPLIT_R_COMMON_H
#define LAYER_NORM_V4_SPLIT_R_COMMON_H

#include "layer_norm_v4_welford_base.h"

namespace LayerNormV4 {
namespace SplitR {
using namespace AscendC::Reg;
constexpr uint32_t ROW_TWO_OFFSET = 2;
constexpr uint32_t ROW_THREE_OFFSET = 3;
constexpr uint32_t ROW_FOUR_OFFSET = 4;

// Ported from batch_norm_v3/op_kernel/arch35/batch_norm_v3_regbase_common.h:
// BinaryAddVF and LastFinalizeVF. Keep the weighted mean, variance correction,
// remainder pairing and four-way binary-add order identical to BatchNormV3.
// A LayerNorm row has currentA == 1; its partial rows still occupy a complete
// vector because LoadAlign reads all lanes even when only lane 0 is active.
// USE_ADDR_REG=true retains the three loop indices aIndex/i/j of BatchNormV3.
template <bool USE_ADDR_REG = false>
__aicore__ inline void BinaryAddVF(__ubuf__ float* binaryAddTmpAddr, uint32_t rLoopStride, uint16_t binaryAddKLoop,
                                   uint16_t binaryAddInnerLoop, uint16_t binaryAddLastLoop, MaskReg& pregLoop,
                                   uint32_t offset, RegTensor<float>& x1, RegTensor<float>& x2, RegTensor<float>& x3,
                                   RegTensor<float>& x4, uint16_t aIndex = 0, uint32_t aStride = 0)
{
    uint16_t curBinaryAddInnerLoop = binaryAddInnerLoop;
    for (uint16_t i = 0; i < binaryAddKLoop; i++) {
        curBinaryAddInnerLoop = curBinaryAddInnerLoop / ROW_FOUR_OFFSET;
        for (uint16_t j = 0; j < curBinaryAddInnerLoop; j++) {
            if constexpr (USE_ADDR_REG) {
                AscendC::Reg::AddrReg rdAddr = AscendC::Reg::CreateAddrReg<float>(aIndex, aStride, i, 0, j,
                                                                                  ROW_FOUR_OFFSET * rLoopStride);
                AscendC::Reg::AddrReg wrAddr = AscendC::Reg::CreateAddrReg<float>(aIndex, aStride, i, 0, j,
                                                                                  rLoopStride);
                AscendC::Reg::LoadAlign(x1, (__ubuf__ float*)binaryAddTmpAddr, rdAddr);
                AscendC::Reg::LoadAlign(x2, (__ubuf__ float*)(binaryAddTmpAddr + rLoopStride), rdAddr);
                Add(x1, x1, x2, pregLoop);
                AscendC::Reg::LoadAlign(x3, (__ubuf__ float*)(binaryAddTmpAddr + ROW_TWO_OFFSET * rLoopStride), rdAddr);
                AscendC::Reg::LoadAlign(x4, (__ubuf__ float*)(binaryAddTmpAddr + ROW_THREE_OFFSET * rLoopStride),
                                        rdAddr);
                Add(x3, x3, x4, pregLoop);
                Add(x1, x1, x3, pregLoop);
                AscendC::Reg::StoreAlign((__ubuf__ float*)binaryAddTmpAddr, x1, wrAddr, pregLoop);
                continue;
            }
            LoadAlign(x1, ((__ubuf__ float*)binaryAddTmpAddr + (j * ROW_FOUR_OFFSET) * rLoopStride + offset));
            LoadAlign(x2, ((__ubuf__ float*)binaryAddTmpAddr + (j * ROW_FOUR_OFFSET + 1) * rLoopStride + offset));
            Add(x1, x1, x2, pregLoop);
            LoadAlign(x3, ((__ubuf__ float*)binaryAddTmpAddr + (j * ROW_FOUR_OFFSET + ROW_TWO_OFFSET) * rLoopStride +
                           offset));
            LoadAlign(x4, ((__ubuf__ float*)binaryAddTmpAddr + (j * ROW_FOUR_OFFSET + ROW_THREE_OFFSET) * rLoopStride +
                           offset));
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            StoreAlign(((__ubuf__ float*)binaryAddTmpAddr + j * rLoopStride + offset), x1, pregLoop);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    for (uint16_t i = 0; i < binaryAddLastLoop; i++) {
        LoadAlign(x1, ((__ubuf__ float*)binaryAddTmpAddr + offset));
        LoadAlign(x2, ((__ubuf__ float*)binaryAddTmpAddr + rLoopStride + offset));
        Add(x1, x1, x2, pregLoop);
        StoreAlign(((__ubuf__ float*)binaryAddTmpAddr + offset), x1, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
}

template <bool USE_ADDR_REG = false>
__aicore__ inline void LastFinalizeVF(LocalTensor<float>& batchMeanTensor, LocalTensor<float>& batchRstdTensor,
                                      LocalTensor<float>& meanTensor, LocalTensor<float>& varTensor,
                                      LocalTensor<float>& countTensor, LocalTensor<float>& tmpTensor,
                                      uint32_t currentAAlign, uint32_t vectorLen, uint16_t currentA,
                                      uint16_t usedCoreNum, uint16_t lastBinaryAddQuotient, uint16_t lastBinaryAddK,
                                      uint16_t lastBinaryAddLast, float lastNFactor, float lastNCorrectionFactor)
{
    __ubuf__ float* tmpMeanLocal = (__ubuf__ float*)meanTensor.GetPhyAddr();
    __ubuf__ float* tmpCountLocal = (__ubuf__ float*)countTensor.GetPhyAddr();
    __ubuf__ float* tmpVarLocal = (__ubuf__ float*)varTensor.GetPhyAddr();
    __ubuf__ float* batchMeanTensorAddr = (__ubuf__ float*)batchMeanTensor.GetPhyAddr();
    __ubuf__ float* tmpUbAddr = (__ubuf__ float*)tmpTensor.GetPhyAddr();
    __ubuf__ float* batchRstdTensorAddr = (__ubuf__ float*)batchRstdTensor.GetPhyAddr();
    uint32_t rLoopStride = currentAAlign;
    vectorLen = (vectorLen == 0) ? (LayerNormV4Regbase::GetVRegSize() / sizeof(float)) : vectorLen;
    uint16_t aLoopCount = ((currentA + vectorLen - 1) / vectorLen);
    uint16_t remainderLoopCount = usedCoreNum - lastBinaryAddQuotient;
    uint16_t quotientLoopCount = lastBinaryAddQuotient - remainderLoopCount;
    uint32_t baseLineOffset = rLoopStride;
    uint32_t remainderCountOffset = lastBinaryAddQuotient;
    uint32_t remainderOffset = lastBinaryAddQuotient * rLoopStride;
    uint16_t binaryAddKLoop = lastBinaryAddK;
    uint16_t binaryAddLastLoop = lastBinaryAddLast;
    uint16_t binaryAddInnerLoop = lastBinaryAddQuotient;
    float numScale = lastNFactor;
    float scaleCorrection = lastNCorrectionFactor;
    __VEC_SCOPE__
    {
        RegTensor<float> quot;
        RegTensor<float> rem;
        RegTensor<float> remCount;
        RegTensor<float> quotCount;
        RegTensor<float> oriQuotMean;
        RegTensor<float> resMean;
        RegTensor<float> oriRemMean;
        RegTensor<float> resVar;

        uint32_t sreg0 = currentA;
        MaskReg pregLoop;
        for (uint16_t aIndex = 0; aIndex < aLoopCount; aIndex++) {
            uint32_t aLoopOffset = aIndex * vectorLen;
            pregLoop = UpdateMask<float>(sreg0);
            for (uint16_t i = 0; i < remainderLoopCount; i++) {
                uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
                uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
                uint32_t quotCountOffset = i;
                uint32_t remCountOffset = i + remainderCountOffset;
                LoadAlign(quot, ((__ubuf__ float*)(tmpMeanLocal) + (quotOffset)));
                LoadAlign(rem, ((__ubuf__ float*)(tmpMeanLocal) + (remOffset)));
                LoadAlign<float, LoadDist::DIST_BRC_B32>(quotCount,
                                                         ((__ubuf__ float*)(tmpCountLocal) + quotCountOffset));
                LoadAlign<float, LoadDist::DIST_BRC_B32>(remCount, ((__ubuf__ float*)(tmpCountLocal) + remCountOffset));
                Mul(quot, quot, quotCount, pregLoop);
                Mul(rem, rem, remCount, pregLoop);
                Muls(quot, quot, numScale, pregLoop);
                Muls(rem, rem, numScale, pregLoop);
                Add(quot, quot, rem, pregLoop);
                StoreAlign(((__ubuf__ float*)tmpUbAddr + i * rLoopStride + aLoopOffset), quot, pregLoop);
            }
            for (uint16_t i = 0; i < quotientLoopCount; i++) {
                uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
                uint32_t baseCountOffset = remainderLoopCount + i;
                LoadAlign(quot, ((__ubuf__ float*)(tmpMeanLocal) + (baseOffset)));
                LoadAlign<float, LoadDist::DIST_BRC_B32>(quotCount,
                                                         ((__ubuf__ float*)(tmpCountLocal) + baseCountOffset));
                Mul(quot, quot, quotCount, pregLoop);
                Muls(quot, quot, numScale, pregLoop);
                StoreAlign(((__ubuf__ float*)tmpUbAddr + (remainderLoopCount + i) * rLoopStride + aLoopOffset), quot,
                           pregLoop);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            BinaryAddVF<USE_ADDR_REG>(tmpUbAddr, rLoopStride, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop,
                                      pregLoop, aLoopOffset, quot, rem, quotCount, remCount, aIndex, vectorLen);
            LoadAlign(resMean, ((__ubuf__ float*)tmpUbAddr + aLoopOffset));
            Muls(resMean, resMean, scaleCorrection, pregLoop);
            StoreAlign(((__ubuf__ float*)batchMeanTensorAddr + aLoopOffset), resMean, pregLoop);
            for (uint16_t i = 0; i < remainderLoopCount; i++) {
                uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
                uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
                uint32_t quotCountOffset = i;
                uint32_t remCountOffset = i + remainderCountOffset;
                LoadAlign(quot, ((__ubuf__ float*)(tmpVarLocal) + (quotOffset)));
                LoadAlign(rem, ((__ubuf__ float*)(tmpVarLocal) + (remOffset)));
                LoadAlign(oriQuotMean, ((__ubuf__ float*)(tmpMeanLocal) + (quotOffset)));
                LoadAlign(oriRemMean, ((__ubuf__ float*)(tmpMeanLocal) + (remOffset)));
                LoadAlign<float, LoadDist::DIST_BRC_B32>(quotCount,
                                                         ((__ubuf__ float*)(tmpCountLocal) + quotCountOffset));
                LoadAlign<float, LoadDist::DIST_BRC_B32>(remCount, ((__ubuf__ float*)(tmpCountLocal) + remCountOffset));
                Sub(oriQuotMean, oriQuotMean, resMean, pregLoop);
                Sub(oriRemMean, oriRemMean, resMean, pregLoop);
                Mul(oriQuotMean, oriQuotMean, oriQuotMean, pregLoop);
                Mul(oriRemMean, oriRemMean, oriRemMean, pregLoop);
                Mul(oriQuotMean, oriQuotMean, quotCount, pregLoop);
                Mul(oriRemMean, oriRemMean, remCount, pregLoop);
                Mul(quot, quot, quotCount, pregLoop);
                Mul(rem, rem, remCount, pregLoop);
                Add(quot, quot, oriQuotMean, pregLoop);
                Add(rem, rem, oriRemMean, pregLoop);
                Muls(quot, quot, numScale, pregLoop);
                Muls(rem, rem, numScale, pregLoop);
                Add(quot, quot, rem, pregLoop);
                StoreAlign(((__ubuf__ float*)tmpUbAddr + i * rLoopStride + aLoopOffset), quot, pregLoop);
            }
            for (uint16_t i = 0; i < quotientLoopCount; i++) {
                uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
                uint32_t baseCountOffset = remainderLoopCount + i;
                LoadAlign(quot, ((__ubuf__ float*)(tmpVarLocal) + (baseOffset)));
                LoadAlign(oriQuotMean, ((__ubuf__ float*)(tmpMeanLocal) + (baseOffset)));
                LoadAlign<float, LoadDist::DIST_BRC_B32>(quotCount,
                                                         ((__ubuf__ float*)(tmpCountLocal) + baseCountOffset));
                Sub(oriQuotMean, oriQuotMean, resMean, pregLoop);
                Mul(oriQuotMean, oriQuotMean, oriQuotMean, pregLoop);
                Mul(oriQuotMean, oriQuotMean, quotCount, pregLoop);
                Mul(quot, quot, quotCount, pregLoop);
                Add(quot, quot, oriQuotMean, pregLoop);
                Muls(quot, quot, numScale, pregLoop);
                StoreAlign(((__ubuf__ float*)tmpUbAddr + (remainderLoopCount + i) * rLoopStride + aLoopOffset), quot,
                           pregLoop);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            BinaryAddVF<USE_ADDR_REG>(tmpUbAddr, rLoopStride, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop,
                                      pregLoop, aLoopOffset, quot, rem, quotCount, remCount, aIndex, vectorLen);
            LoadAlign(resVar, ((__ubuf__ float*)tmpUbAddr + aLoopOffset));
            Muls(resVar, resVar, scaleCorrection, pregLoop);
            StoreAlign(((__ubuf__ float*)batchRstdTensorAddr + aLoopOffset), resVar, pregLoop);
        }
    }
}

} // namespace SplitR
} // namespace LayerNormV4

#endif // LAYER_NORM_V4_SPLIT_R_COMMON_H
