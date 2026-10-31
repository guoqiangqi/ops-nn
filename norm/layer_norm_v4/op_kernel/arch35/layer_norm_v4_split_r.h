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
 * \file layer_norm_v4_split_r.h
 * \brief
 */
#ifndef LAYER_NORM_V4_SPLIT_R_H
#define LAYER_NORM_V4_SPLIT_R_H

#include "layer_norm_v4_welford_base.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace LayerNormV4 {
// Common SplitR merge helpers migrated from BatchNormV3 for local review.
// Reference: norm/batch_norm_v3/op_kernel/arch35/batch_norm_v3_regbase_common.h
// Revision: 521ed271868f49d402af5adf21be155c0f6a5690.
// Keep the original masks, memory barriers and reduction tree.
// Scale counts before weighting statistics to avoid overflowing finite variances.
class LayerNormV4SplitRCommon {
    template <typename T>
    using RegTensor = AscendC::Reg::RegTensor<T>;
    using MaskReg = AscendC::Reg::MaskReg;

public:
    // Source: BatchNormV3Ops::BatchNormV3FindCofFactor (reference header lines 217-232).
    __aicore__ inline static uint32_t FindCofFactor(uint32_t n)
    {
        if (n == 0) {
            return 0;
        }
        if ((n & (n - 1)) == 0) {
            return n;
        }
        uint32_t temp = n - 1;
        temp |= temp >> INDEX_ONE;
        temp |= temp >> INDEX_TWO;
        temp |= temp >> INDEX_FOUR;
        temp |= temp >> INDEX_EIGHT;
        temp |= temp >> INDEX_SIXTEEN;
        return (temp + 1);
    }

    // Source: BatchNormV3Ops::CopyInAllMeanVarPad (reference header lines 444-460).
    __aicore__ inline static void CopyInAllMeanVarPad(LocalTensor<float>& allMeanTensor,
                                                      LocalTensor<float>& allVarTensor,
                                                      GlobalTensor<float>& workspaceGm, int64_t meanOffset,
                                                      int64_t varOffset, uint32_t usedCoreNum, uint32_t currentAAlign,
                                                      uint32_t patternAAlign)
    {
        DataCopyPadExtParams<float> meanVarPadParams;
        meanVarPadParams.isPad = false;
        meanVarPadParams.leftPadding = 0;
        meanVarPadParams.rightPadding = 0;
        meanVarPadParams.paddingValue = 0;
        DataCopyExtParams copyInMeanVarParams;
        copyInMeanVarParams.blockCount = usedCoreNum;
        copyInMeanVarParams.dstStride = 0;
        copyInMeanVarParams.blockLen = currentAAlign * sizeof(float);
        copyInMeanVarParams.srcStride = (patternAAlign - currentAAlign) * sizeof(float);
        DataCopyPad(allMeanTensor, workspaceGm[meanOffset], copyInMeanVarParams, meanVarPadParams);
        DataCopyPad(allVarTensor, workspaceGm[varOffset], copyInMeanVarParams, meanVarPadParams);
    }

    // Source: BatchNormV3Ops::FillCountBlock (reference header lines 584-593).
    __aicore__ inline static void FillCountBlock(__ubuf__ float* dst, RegTensor<float>& tmpCount, MaskReg& pregMain,
                                                 MaskReg& pregLoop, float addCount, uint32_t num, uint16_t loopCount,
                                                 uint32_t vl)
    {
        uint32_t sreg = num;
        Duplicate(tmpCount, addCount, pregMain);
        for (uint16_t i = 0; i < loopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg);
            StoreAlign(dst + i * vl, tmpCount, pregLoop);
        }
    }

    // The second output is population variance; epsilon/rsqrt remain in ProcessNormalize.
    // Source: BatchNormV3Ops::LastFinalizeVF (reference header lines 813-940).
    template <bool USE_ADDR_REG = false>
    __aicore__ inline static void LastFinalizeVF(LocalTensor<float>& batchMeanTensor,
                                                 LocalTensor<float>& batchRstdTensor, LocalTensor<float>& meanTensor,
                                                 LocalTensor<float>& varTensor, LocalTensor<float>& countTensor,
                                                 LocalTensor<float>& tmpTensor, uint32_t currentAAlign,
                                                 uint32_t vectorLen, uint16_t currentA, uint16_t usedCoreNum,
                                                 uint16_t lastBinaryAddQuotient, uint16_t lastBinaryAddK,
                                                 uint16_t lastBinaryAddLast, float lastNFactor,
                                                 float lastNCorrectionFactor)
    {
        __ubuf__ float* tmpMeanLocal = (__ubuf__ float*)meanTensor.GetPhyAddr();
        __ubuf__ float* tmpCountLocal = (__ubuf__ float*)countTensor.GetPhyAddr();
        __ubuf__ float* tmpVarLocal = (__ubuf__ float*)varTensor.GetPhyAddr();
        __ubuf__ float* batchMeanTensorAddr = (__ubuf__ float*)batchMeanTensor.GetPhyAddr();
        __ubuf__ float* tmpUbAddr = (__ubuf__ float*)tmpTensor.GetPhyAddr();
        __ubuf__ float* batchRstdTensorAddr = (__ubuf__ float*)batchRstdTensor.GetPhyAddr();
        uint32_t rLoopStride = currentAAlign;
        vectorLen = (vectorLen == 0) ? (NormCommon::NormCommonRegbase::GetVRegSize() / sizeof(float)) : vectorLen;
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
                pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
                for (uint16_t i = 0; i < remainderLoopCount; i++) {
                    uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
                    uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
                    uint32_t quotCountOffset = i;
                    uint32_t remCountOffset = i + remainderCountOffset;
                    LoadAlign(quot, ((__ubuf__ float*)(tmpMeanLocal) + (quotOffset)));
                    LoadAlign(rem, ((__ubuf__ float*)(tmpMeanLocal) + (remOffset)));
                    LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                        quotCount, ((__ubuf__ float*)(tmpCountLocal) + quotCountOffset));
                    Muls(quotCount, quotCount, numScale, pregLoop);
                    LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                        remCount, ((__ubuf__ float*)(tmpCountLocal) + remCountOffset));
                    Muls(remCount, remCount, numScale, pregLoop);
                    Mul(quot, quot, quotCount, pregLoop);
                    Mul(rem, rem, remCount, pregLoop);
                    Add(quot, quot, rem, pregLoop);
                    StoreAlign(((__ubuf__ float*)tmpUbAddr + i * rLoopStride + aLoopOffset), quot, pregLoop);
                }
                for (uint16_t i = 0; i < quotientLoopCount; i++) {
                    uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
                    uint32_t baseCountOffset = remainderLoopCount + i;
                    LoadAlign(quot, ((__ubuf__ float*)(tmpMeanLocal) + (baseOffset)));
                    LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                        quotCount, ((__ubuf__ float*)(tmpCountLocal) + baseCountOffset));
                    Muls(quotCount, quotCount, numScale, pregLoop);
                    Mul(quot, quot, quotCount, pregLoop);
                    StoreAlign(((__ubuf__ float*)tmpUbAddr + (remainderLoopCount + i) * rLoopStride + aLoopOffset),
                               quot, pregLoop);
                }
                AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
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
                    LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                        quotCount, ((__ubuf__ float*)(tmpCountLocal) + quotCountOffset));
                    Muls(quotCount, quotCount, numScale, pregLoop);
                    LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                        remCount, ((__ubuf__ float*)(tmpCountLocal) + remCountOffset));
                    Muls(remCount, remCount, numScale, pregLoop);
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
                    Add(quot, quot, rem, pregLoop);
                    StoreAlign(((__ubuf__ float*)tmpUbAddr + i * rLoopStride + aLoopOffset), quot, pregLoop);
                }
                for (uint16_t i = 0; i < quotientLoopCount; i++) {
                    uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
                    uint32_t baseCountOffset = remainderLoopCount + i;
                    LoadAlign(quot, ((__ubuf__ float*)(tmpVarLocal) + (baseOffset)));
                    LoadAlign(oriQuotMean, ((__ubuf__ float*)(tmpMeanLocal) + (baseOffset)));
                    LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(
                        quotCount, ((__ubuf__ float*)(tmpCountLocal) + baseCountOffset));
                    Muls(quotCount, quotCount, numScale, pregLoop);
                    Sub(oriQuotMean, oriQuotMean, resMean, pregLoop);
                    Mul(oriQuotMean, oriQuotMean, oriQuotMean, pregLoop);
                    Mul(oriQuotMean, oriQuotMean, quotCount, pregLoop);
                    Mul(quot, quot, quotCount, pregLoop);
                    Add(quot, quot, oriQuotMean, pregLoop);
                    StoreAlign(((__ubuf__ float*)tmpUbAddr + (remainderLoopCount + i) * rLoopStride + aLoopOffset),
                               quot, pregLoop);
                }
                AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
                BinaryAddVF<USE_ADDR_REG>(tmpUbAddr, rLoopStride, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop,
                                          pregLoop, aLoopOffset, quot, rem, quotCount, remCount, aIndex, vectorLen);
                LoadAlign(resVar, ((__ubuf__ float*)tmpUbAddr + aLoopOffset));
                Muls(resVar, resVar, scaleCorrection, pregLoop);
                StoreAlign(((__ubuf__ float*)batchRstdTensorAddr + aLoopOffset), resVar, pregLoop);
            }
        }
    }

private:
    // Source: BatchNormV3Ops::BinaryAddVF (reference header lines 533-582).
    template <bool USE_ADDR_REG = false>
    __aicore__ inline static void BinaryAddVF(__ubuf__ float* binaryAddTmpAddr, uint32_t rLoopStride,
                                              uint16_t binaryAddKLoop, uint16_t binaryAddInnerLoop,
                                              uint16_t binaryAddLastLoop, MaskReg& pregLoop, uint32_t offset,
                                              RegTensor<float>& x1, RegTensor<float>& x2, RegTensor<float>& x3,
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
                    AscendC::Reg::LoadAlign(x3, (__ubuf__ float*)(binaryAddTmpAddr + ROW_TWO_OFFSET * rLoopStride),
                                            rdAddr);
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
                LoadAlign(x3, ((__ubuf__ float*)binaryAddTmpAddr +
                               (j * ROW_FOUR_OFFSET + ROW_TWO_OFFSET) * rLoopStride + offset));
                LoadAlign(x4, ((__ubuf__ float*)binaryAddTmpAddr +
                               (j * ROW_FOUR_OFFSET + ROW_THREE_OFFSET) * rLoopStride + offset));
                Add(x3, x3, x4, pregLoop);
                Add(x1, x1, x3, pregLoop);
                StoreAlign(((__ubuf__ float*)binaryAddTmpAddr + j * rLoopStride + offset), x1, pregLoop);
            }
            AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
        }
        for (uint16_t i = 0; i < binaryAddLastLoop; i++) {
            LoadAlign(x1, ((__ubuf__ float*)binaryAddTmpAddr + offset));
            LoadAlign(x2, ((__ubuf__ float*)binaryAddTmpAddr + rLoopStride + offset));
            Add(x1, x1, x2, pregLoop);
            StoreAlign(((__ubuf__ float*)binaryAddTmpAddr + offset), x1, pregLoop);
            AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
        }
    }

    static constexpr uint32_t ROW_TWO_OFFSET = 2;
    static constexpr uint32_t ROW_THREE_OFFSET = 3;
    static constexpr uint32_t ROW_FOUR_OFFSET = 4;
    static constexpr uint32_t INDEX_ONE = 1;
    static constexpr uint32_t INDEX_TWO = 2;
    static constexpr uint32_t INDEX_FOUR = 4;
    static constexpr uint32_t INDEX_EIGHT = 8;
    static constexpr uint32_t INDEX_SIXTEEN = 16;
};

template <typename T, typename U, typename M>
class LayerNormV4RegbaseSplitR : public LayerNormV4WelfordBase<T, U, M, LayerNormV4TilingDataSplitR> {
    using Base = LayerNormV4WelfordBase<T, U, M, LayerNormV4TilingDataSplitR>;

public:
    __aicore__ inline LayerNormV4RegbaseSplitR(const LayerNormV4TilingDataSplitR* tilingData, TPipe* pipeIn)
        : Base(tilingData, pipeIn)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
                                GM_ADDR workspace)
    {
        row_ = GetBlockIdx() / this->td_->splitR;
        split_ = GetBlockIdx() % this->td_->splitR;
        segmentStart_ = SegmentStart(split_);
        segmentCount_ = SegmentCount(split_);
        this->xGm.SetGlobalBuffer((__gm__ T*)x + row_ * this->td_->N + segmentStart_, segmentCount_);
        this->yGm.SetGlobalBuffer((__gm__ T*)y + row_ * this->td_->N + segmentStart_, segmentCount_);
        this->meanGm.SetGlobalBuffer((__gm__ M*)mean + row_, 1);
        this->rstdGm.SetGlobalBuffer((__gm__ M*)rstd + row_, 1);
        partialGm_.SetGlobalBuffer((__gm__ float*)workspace);
        // Each split is one 32B row, with lane 0 holding the statistic. Leave
        // a full vector load available at the last row of each UB plane.
        partialHalf_ = (this->td_->splitR - 1) * PARTIAL_FLOATS + VECTOR_FLOATS;
        this->pipe_->InitBuffer(partialIn_, 1, 2 * partialHalf_ * sizeof(float));
        this->InitCommon(gamma, beta);
    }

    __aicore__ inline void Process()
    {
        this->ResetCache();
        this->mean_ = this->welfordTempBuffer.template Get<float>();
        this->variance_ = this->mean_[this->td_->tileLength];
        this->varianceTensor = this->variance_[this->td_->tileLength];
        this->shared_ = this->apiTempBuffer.template Get<uint8_t>();
        this->WelfordInitialize(this->mean_, this->variance_, this->td_->tileLength);
        int64_t loops = segmentCount_ / this->td_->tileLength;
        int64_t tail = segmentCount_ % this->td_->tileLength;
        for (int64_t i = 0; i < loops; ++i) {
            this->ProcessWelfordUpdate(i * this->td_->tileLength, this->td_->tileLength);
        }
        if (tail > 0) {
            this->ProcessWelfordUpdate(loops * this->td_->tileLength, tail);
        }
        WelfordFinalizePara para;
        para.rnLength = this->welfordCount;
        para.abLength = this->td_->tileLength;
        para.headCount = this->welfordCount;
        para.headCountLength = tail;
        para.tailCount = this->welfordCount - (tail > 0);
        para.tailCountLength = this->td_->tileLength - tail;
        para.abRec = 1.0f / static_cast<float>(this->td_->tileLength);
        para.rRec = 1.0f / static_cast<float>(segmentCount_);
        WelfordFinalize<true>(this->meanTensor, this->varianceTensor, this->mean_, this->variance_, this->shared_,
                              para);

        // Match BatchNormV3: publish mean and population variance in separate
        // planes. LastFinalizeVF applies the count weights during the merge.
        auto vToMte3 = this->pipe_->FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(vToMte3);
        WaitFlag<HardEvent::V_MTE3>(vToMte3);
        int64_t planeLength = this->td_->M * this->td_->splitR * PARTIAL_FLOATS;
        DataCopyExtParams partialCopyParams{1, PARTIAL_FLOATS * sizeof(float), 0, 0, 0};
        DataCopyPad(partialGm_[GetBlockIdx() * PARTIAL_FLOATS], this->meanTensor, partialCopyParams);
        DataCopyPad(partialGm_[planeLength + GetBlockIdx() * PARTIAL_FLOATS], this->varianceTensor, partialCopyParams);
        auto mte3ToS = this->pipe_->FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::MTE3_S>(mte3ToS);
        WaitFlag<HardEvent::MTE3_S>(mte3ToS);
        SyncAll();

        auto all = partialIn_.template AllocTensor<float>();
        auto allMean = all;
        auto allVar = all[partialHalf_];
        int64_t rowOffset = row_ * this->td_->splitR * PARTIAL_FLOATS;
        LayerNormV4SplitRCommon::CopyInAllMeanVarPad(allMean, allVar, partialGm_, rowOffset, planeLength + rowOffset,
                                                     this->td_->splitR, PARTIAL_FLOATS, PARTIAL_FLOATS);
        partialIn_.EnQue(all);
        all = partialIn_.template DeQue<float>();
        allMean = all;
        allVar = all[partialHalf_];
        // The local Welford state is dead. Reuse mean_ for float counts, and
        // the 256-float rstd output buffer for the binary reduction scratch.
        FillMergeCounts();
        uint16_t quotient = LayerNormV4SplitRCommon::FindCofFactor(this->td_->splitR);
        quotient = quotient > this->td_->splitR ? quotient / 2 : quotient;
        uint16_t binaryLevels = 0;
        for (uint16_t n = quotient; n > 1; n /= 2) {
            ++binaryLevels;
        }
        float scale = static_cast<float>(LayerNormV4SplitRCommon::FindCofFactor(this->td_->N));
        // SplitR admits M <= coreNum / 4, so the inherited row factor is 1.
        // Keep the row extent in tiling, as in BN's finalization VF.
        uint16_t currentA = static_cast<uint16_t>(this->td_->mainBlockFactor);
        LayerNormV4SplitRCommon::LastFinalizeVF<false>(
            this->meanTensor, this->varianceTensor, allMean, allVar, this->mean_, this->rstdTensor, PARTIAL_FLOATS,
            VECTOR_FLOATS, currentA, this->td_->splitR, quotient, binaryLevels / 2, binaryLevels % 2, 1.0f / scale,
            scale / static_cast<float>(this->td_->N));
        partialIn_.FreeTensor(all);
        for (int64_t offset = 0; offset < segmentCount_; offset += this->td_->tileLength) {
            int64_t length = segmentCount_ - offset;
            length = length < this->td_->tileLength ? length : this->td_->tileLength;
            this->ProcessNormalize(offset, segmentStart_ + offset, length);
        }
        if (split_ == 0) {
            this->cacheCount = 1;
            this->paramAddr = 0;
            this->RefreshCache();
        } else {
            this->outQueueMean.FreeTensor(this->meanTensor);
            this->outQueueRstd.FreeTensor(this->rstdTensor);
        }
    }

private:
    __aicore__ inline void FillMergeCounts()
    {
        int64_t units = (this->td_->N + SPLIT_ALIGNMENT - 1) / SPLIT_ALIGNMENT;
        float baseCount = static_cast<float>(units / this->td_->splitR * SPLIT_ALIGNMENT);
        float lastCount = static_cast<float>(SegmentCount(this->td_->splitR - 1));
        uint32_t longCount = units % this->td_->splitR;
        uint32_t splitCount = this->td_->splitR;
        uint16_t firstLoopCount = (splitCount + VECTOR_FLOATS - 1) / VECTOR_FLOATS;
        uint16_t secondLoopCount = (splitCount - 1 + VECTOR_FLOATS - 1) / VECTOR_FLOATS;
        uint16_t thirdLoopCount = (longCount + VECTOR_FLOATS - 1) / VECTOR_FLOATS;
        auto* counts = (__ubuf__ float*)this->mean_.GetPhyAddr();
        // Same prefix-overwrite scheme as BatchNormV3::CaculateCountBuf:
        // last segment, ordinary segments, then the longer leading segments.
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> value;
            auto mask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
            AscendC::Reg::MaskReg active;
            LayerNormV4SplitRCommon::FillCountBlock(counts, value, mask, active, lastCount, splitCount, firstLoopCount,
                                                    VECTOR_FLOATS);
            LayerNormV4SplitRCommon::FillCountBlock(counts, value, mask, active, baseCount, splitCount - 1,
                                                    secondLoopCount, VECTOR_FLOATS);
            LayerNormV4SplitRCommon::FillCountBlock(counts, value, mask, active, baseCount + SPLIT_ALIGNMENT, longCount,
                                                    thirdLoopCount, VECTOR_FLOATS);
        }
    }

    __aicore__ inline int64_t SegmentStart(int64_t split) const
    {
        int64_t units = (this->td_->N + SPLIT_ALIGNMENT - 1) / SPLIT_ALIGNMENT;
        int64_t quotient = units / this->td_->splitR;
        int64_t remainder = units % this->td_->splitR;
        return (split * quotient + (split < remainder ? split : remainder)) * SPLIT_ALIGNMENT;
    }

    __aicore__ inline int64_t SegmentCount(int64_t split) const
    {
        int64_t end = SegmentStart(split + 1);
        end = end < this->td_->N ? end : this->td_->N;
        return end - SegmentStart(split);
    }

    static constexpr int64_t SPLIT_ALIGNMENT = 16;
    static constexpr int64_t PARTIAL_FLOATS = 8;
    static constexpr int64_t VECTOR_FLOATS = 64;
    int64_t partialHalf_ = 0;
    int64_t row_ = 0;
    int64_t split_ = 0;
    int64_t segmentStart_ = 0;
    int64_t segmentCount_ = 0;
    GlobalTensor<float> partialGm_;
    TQue<QuePosition::VECIN, 1> partialIn_;
};

} // namespace LayerNormV4

#endif // LAYER_NORM_V4_SPLIT_R_H
