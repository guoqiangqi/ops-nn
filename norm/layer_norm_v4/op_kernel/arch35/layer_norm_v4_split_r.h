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
        partialPlaneSize_ = this->td_->M * this->td_->splitR * PARTIAL_FLOATS;
        this->pipe_->InitBuffer(partialOut_, 1, 2 * PARTIAL_FLOATS * sizeof(float));
        this->pipe_->InitBuffer(partialIn_, 1, 2 * this->td_->splitR * VECTOR_FLOATS * sizeof(float));
        this->pipe_->InitBuffer(mergeTemp_, this->td_->splitR * VECTOR_FLOATS * sizeof(float));
        this->pipe_->InitBuffer(countBuffer_, VECTOR_FLOATS * sizeof(float));
        this->InitCommon(gamma, beta);
        InitFinalizeParams();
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

        auto vToS = this->pipe_->FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(vToS);
        WaitFlag<HardEvent::V_S>(vToS);
        auto partial = partialOut_.template AllocTensor<float>();
        for (int64_t i = 0; i < 2 * PARTIAL_FLOATS; ++i) {
            partial.SetValue(i, 0.0f);
        }
        partial.SetValue(0, this->meanTensor.GetValue(0));
        // BatchNormV3 LastFinalizeVF consumes population variance, not M2.
        partial.SetValue(PARTIAL_FLOATS, this->varianceTensor.GetValue(0));
        auto sToMte3 = this->pipe_->FetchEventID(HardEvent::S_MTE3);
        SetFlag<HardEvent::S_MTE3>(sToMte3);
        WaitFlag<HardEvent::S_MTE3>(sToMte3);
        // GM-participating copies on A5/A6 must use DataCopyPad with explicit
        // byte lengths; the count form rounds to 32B and is forbidden here.
        DataCopyExtParams partialCopyParams;
        partialCopyParams.blockCount = 1;
        partialCopyParams.blockLen = static_cast<uint32_t>(PARTIAL_FLOATS * sizeof(float));
        partialCopyParams.srcStride = 0;
        partialCopyParams.dstStride = 0;
        DataCopyPad(partialGm_[GetBlockIdx() * PARTIAL_FLOATS], partial, partialCopyParams);
        DataCopyPad(partialGm_[partialPlaneSize_ + GetBlockIdx() * PARTIAL_FLOATS], partial[PARTIAL_FLOATS],
                    partialCopyParams);
        auto mte3ToS = this->pipe_->FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::MTE3_S>(mte3ToS);
        WaitFlag<HardEvent::MTE3_S>(mte3ToS);
        partialOut_.FreeTensor(partial);
        SyncAll();

        auto all = partialIn_.template AllocTensor<float>();
        auto allVariance = all[this->td_->splitR * VECTOR_FLOATS];
        DataCopyExtParams allCopyParams;
        allCopyParams.blockCount = static_cast<uint16_t>(this->td_->splitR);
        allCopyParams.blockLen = static_cast<uint32_t>(PARTIAL_FLOATS * sizeof(float));
        allCopyParams.srcStride = 0;
        // GM records are 32B; UB rows use a complete vector. For GM -> UB,
        // dstStride is measured in 32B blocks, while blockLen is in bytes.
        allCopyParams.dstStride = (VECTOR_FLOATS - PARTIAL_FLOATS) * sizeof(float) / BLOCK_SIZE;
        DataCopyPadExtParams<float> allPadParams{false, 0, 0, 0};
        int64_t rowOffset = row_ * this->td_->splitR * PARTIAL_FLOATS;
        DataCopyPad(all, partialGm_[rowOffset], allCopyParams, allPadParams);
        DataCopyPad(allVariance, partialGm_[partialPlaneSize_ + rowOffset], allCopyParams, allPadParams);
        partialIn_.EnQue(all);
        all = partialIn_.template DeQue<float>();
        allVariance = all[this->td_->splitR * VECTOR_FLOATS];
        auto count = countBuffer_.template Get<float>();
        auto tmp = mergeTemp_.template Get<float>();
        auto sToV = this->pipe_->FetchEventID(HardEvent::S_V);
        SetFlag<HardEvent::S_V>(sToV);
        WaitFlag<HardEvent::S_V>(sToV);
        SplitR::LastFinalizeVF<true>(this->meanTensor, this->varianceTensor, all, allVariance, count, tmp,
                                     VECTOR_FLOATS, VECTOR_FLOATS, 1, this->td_->splitR, binaryAddQuotient_,
                                     binaryAddK_, binaryAddLast_, nFactor_, nCorrection_);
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
    __aicore__ inline void InitFinalizeParams()
    {
        auto count = countBuffer_.template Get<float>();
        for (int64_t i = 0; i < this->td_->splitR; ++i) {
            count.SetValue(i, static_cast<float>(SegmentCount(i)));
        }
        // Same quotient and four-way grouping as BatchNormV3 SplitR tiling.
        while (binaryAddQuotient_ * 2 <= this->td_->splitR) {
            binaryAddQuotient_ *= 2;
        }
        uint16_t current = 1;
        while (current < binaryAddQuotient_) {
            ++binaryAddK_;
            current *= 4;
        }
        if (current == binaryAddQuotient_ * 2) {
            --binaryAddK_;
            binaryAddLast_ = 1;
        }
        // BatchNormV3FindCofFactor: round N up to a power of two. Retain its
        // power-of-two scaling before BinaryAddVF and N correction afterward.
        uint32_t nPowerOfTwo = static_cast<uint32_t>(this->td_->N) - 1;
        nPowerOfTwo |= nPowerOfTwo >> 1;
        nPowerOfTwo |= nPowerOfTwo >> 2;
        nPowerOfTwo |= nPowerOfTwo >> 4;
        nPowerOfTwo |= nPowerOfTwo >> 8;
        nPowerOfTwo |= nPowerOfTwo >> 16;
        ++nPowerOfTwo;
        nFactor_ = 1.0f / static_cast<float>(nPowerOfTwo);
        nCorrection_ = static_cast<float>(nPowerOfTwo) / static_cast<float>(this->td_->N);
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
    static constexpr uint32_t VECTOR_FLOATS = LayerNormV4Regbase::GetVRegSize() / sizeof(float);
    int64_t row_ = 0;
    int64_t split_ = 0;
    int64_t segmentStart_ = 0;
    int64_t segmentCount_ = 0;
    int64_t partialPlaneSize_ = 0;
    uint16_t binaryAddQuotient_ = 1;
    uint16_t binaryAddK_ = 0;
    uint16_t binaryAddLast_ = 0;
    float nFactor_ = 1.0f;
    float nCorrection_ = 1.0f;
    GlobalTensor<float> partialGm_;
    TBuf<QuePosition::VECCALC> mergeTemp_;
    TBuf<QuePosition::VECCALC> countBuffer_;
    TQue<QuePosition::VECOUT, 1> partialOut_;
    TQue<QuePosition::VECIN, 1> partialIn_;
};

} // namespace LayerNormV4

#endif // LAYER_NORM_V4_SPLIT_R_H
