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
 * \file conv_bp_input_sub_func_polyphase_pipeline.h
 * \brief Polyphase shared staged pipeline
 */

#ifndef CONV3D_BP_INPUT_SUB_FUNC_POLYPHASE_PIPELINE_H
#define CONV3D_BP_INPUT_SUB_FUNC_POLYPHASE_PIPELINE_H

// Schedule and memory layout
__aicore__ inline static uint32_t MinU32(uint32_t left, uint32_t right) { return left < right ? left : right; }

__aicore__ inline uint32_t GetAlignedCout() const { return IsDenseNzIngress() ? tiling_->cout : POLYPHASE_C0; }

__aicore__ inline bool IsDenseNzIngress() const { return (tiling_->reserved[3] & POLYPHASE_DENSE_FLAG) != 0U; }

__aicore__ inline bool IsCoarseFilterMode() const { return (tiling_->reserved[3] & POLYPHASE_COARSE_FLAG) != 0U; }

__aicore__ inline uint32_t GetKCompact() const { return static_cast<uint32_t>(tiling_->kValueSegment); }

__aicore__ inline uint32_t GetPhaseB1Elements() const
{
    return IsCoarseFilterMode() ? static_cast<uint32_t>(memoryLayout_.phaseB1Bytes / sizeof(T)) :
                                  tiling_->baseN * GetKCompact();
}

__aicore__ inline uint32_t GetA1Elements() const
{
    return static_cast<uint32_t>(memoryLayout_.a1Bytes / sizeof(T));
}

__aicore__ inline uint32_t GetB1OffsetBytes() const { return static_cast<uint32_t>(memoryLayout_.a1Bytes); }

__aicore__ inline uint32_t GetB1BankElements() const
{
    return static_cast<uint32_t>(memoryLayout_.b1BankBytes / sizeof(T));
}

__aicore__ inline uint64_t GetRounds(uint64_t blockIdx) const
{
    const uint64_t items = static_cast<uint64_t>(tiling_->batch) * tiling_->nDim * tiling_->mDim;
    if (items == 0U || tiling_->coreNum == 0U || tiling_->coreNum > items || blockIdx >= tiling_->coreNum) {
        return 0U;
    }
    return items / tiling_->coreNum + static_cast<uint64_t>(blockIdx < items % tiling_->coreNum);
}

__aicore__ inline void DecodeGeometry(uint64_t basic, PolyphaseWorkGeometry& geometry) const
{
    const uint64_t perBatch = static_cast<uint64_t>(tiling_->nDim) * tiling_->mDim;
    const uint64_t remainder = basic % perBatch;
    geometry.batchIdx = static_cast<uint32_t>(basic / perBatch);
    geometry.nStart = static_cast<uint32_t>(remainder / tiling_->mDim) * tiling_->baseN;
    geometry.curN = MinU32(tiling_->baseN, tiling_->cin - geometry.nStart);
    geometry.uStart = remainder % tiling_->mDim * tiling_->singleCoreM;
    const uint64_t j = static_cast<uint64_t>(tiling_->wo) + tiling_->stepKa - 1U;
    geometry.curJ = MinU32(static_cast<uint32_t>(tiling_->singleCoreM), static_cast<uint32_t>(j - geometry.uStart));
    geometry.localA1W = Ops::Base::CeilAlign<uint32_t>(geometry.curJ, POLYPHASE_C0) + tiling_->stepKa - 1U;
    const uint64_t halo = tiling_->stepKa - 1U;
    geometry.xStart = geometry.uStart >= halo ? static_cast<int64_t>(geometry.uStart - halo) :
                                               -static_cast<int64_t>(halo - geometry.uStart);
}

__aicore__ inline void DeriveInnerGeometry(const PolyphaseWorkGeometry& bundle, uint32_t inner,
                                           PolyphaseWorkGeometry& tile) const
{
    tile.batchIdx = bundle.batchIdx;
    tile.nStart = bundle.nStart;
    tile.curN = bundle.curN;
    tile.uStart = bundle.uStart + inner;
    tile.curJ = MinU32(tiling_->baseM, bundle.curJ - inner);
    // 尾块仍使用固定 baseM pitch。
    tile.localA1W = tiling_->baseM + tiling_->stepKa - 1U;
    const uint64_t halo = tiling_->stepKa - 1U;
    tile.xStart = tile.uStart >= halo ? static_cast<int64_t>(tile.uStart - halo) :
                                       -static_cast<int64_t>(halo - tile.uStart);
}

__aicore__ inline bool HasBias() const { return (tiling_->reserved[3] & POLYPHASE_BIAS_FLAG) != 0U; }

__aicore__ inline void PrepareMemoryLayout(bool dense, bool coarse)
{
    memoryLayout_ = {};
    const uint64_t stride = tiling_->stepKb;
    const uint64_t q = tiling_->stepKa;
    const uint64_t baseM = tiling_->baseM;
    const uint64_t stripe = PolyphaseAlignUp(tiling_->singleCoreM, POLYPHASE_C0);
    const uint64_t channels = PolyphaseAlignUp(dense ? tiling_->cout : POLYPHASE_C0, POLYPHASE_C0);
    memoryLayout_.a1Bytes = PolyphaseAlignUp(channels * (stripe + q - 1U) * sizeof(T),
                                            POLYPHASE_DATA_BLOCK_BYTES);
    if (coarse) {
        PrepareCoarseLayout();
        return;
    }
    const uint64_t compact = channels * q;
    const uint64_t resident = tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1 ? stride : 1U;
    memoryLayout_.phaseB1Bytes =
        PolyphaseAlignUp(POLYPHASE_C0 * compact * sizeof(T), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.b1BankBytes = memoryLayout_.phaseB1Bytes * resident;
    const uint64_t outputM =
        tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1 ? baseM : stripe;
    const uint64_t phaseElements = stride * POLYPHASE_C0 * outputM;
    const uint64_t outputElements =
        stride == 2U ? stride * outputM : PolyphaseAlignUp(stride * outputM, POLYPHASE_VECTOR_BF16);
    uint64_t cursor = PolyphaseAlignUp(phaseElements * (dense ? sizeof(float) : sizeof(T)),
                                       POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.phaseBf16OffsetBytes = dense ? cursor : 0U;
    if (dense) {
        cursor += PolyphaseAlignUp(phaseElements * sizeof(T), POLYPHASE_DATA_BLOCK_BYTES);
    }
    memoryLayout_.outputOffsetBytes = cursor;
    cursor += PolyphaseAlignUp(POLYPHASE_C0 * outputElements * sizeof(T), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.biasOffsetBytes = cursor;
    cursor += dense ? POLYPHASE_C0 * sizeof(float) : 0U;
    memoryLayout_.indexOffsetBytes = cursor;
    if (stride != 2U) {
        cursor += PolyphaseAlignUp(outputElements * sizeof(uint16_t), POLYPHASE_DATA_BLOCK_BYTES);
    }
    memoryLayout_.outputBankPitchBytes = PolyphaseAlignUp(cursor, POLYPHASE_DATA_BLOCK_BYTES);
}

__aicore__ inline void PrepareCoarseLayout()
{
    const uint64_t stride = tiling_->stepKb;
    const uint64_t channelTile = tiling_->baseK / tiling_->stepKa;
    memoryLayout_.phaseB1Bytes = PolyphaseAlignUp(channelTile * tiling_->wk * 32U * sizeof(T),
                                                  POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.b1BankBytes = memoryLayout_.phaseB1Bytes;
    const uint64_t phaseElements = stride * 32U * tiling_->baseM;
    const uint64_t outputElements = PolyphaseAlignUp(stride * tiling_->baseM, POLYPHASE_VECTOR_BF16);
    uint64_t cursor = PolyphaseAlignUp(phaseElements * sizeof(float), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.phaseBf16OffsetBytes = cursor;
    cursor += PolyphaseAlignUp(phaseElements * sizeof(T), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.outputOffsetBytes = cursor;
    cursor += PolyphaseAlignUp(32U * outputElements * sizeof(T), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.biasOffsetBytes = cursor;
    cursor += 32U * sizeof(float);
    memoryLayout_.indexOffsetBytes = cursor;
    cursor += PolyphaseAlignUp(outputElements * sizeof(uint16_t), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.outputBankPitchBytes = PolyphaseAlignUp(cursor, POLYPHASE_DATA_BLOCK_BYTES);
}

__aicore__ inline GeneralDwPhase GetGeneralDwPhase(uint64_t phase) const
{
    GeneralDwPhase result{};
    const uint64_t z = phase + tiling_->padLeft;
    if (z % dwLayout_.gcd != 0U) {
        return result;
    }
    uint64_t value = z / dwLayout_.gcd * dwLayout_.inverse;
    result.first = dwLayout_.step == 1U ? 0U : value % dwLayout_.step;
    if (result.first >= tiling_->wk) {
        return result;
    }
    result.count = (tiling_->wk - 1U - result.first) / dwLayout_.step + 1U;
    const uint64_t last = result.first + (result.count - 1U) * dwLayout_.step;
    value = last * tiling_->dilationW;
    const int64_t numerator = static_cast<int64_t>(z) - static_cast<int64_t>(value);
    result.alpha = numerator / static_cast<int64_t>(tiling_->strideW);
    return result;
}

__aicore__ inline void PrepareGeneralDwLayout()
{
    dwLayout_ = {};
    const uint64_t stride = tiling_->strideW;
    const uint64_t dilation = tiling_->dilationW;
    const uint64_t outputWidth = tiling_->wi;
    const uint64_t stripe = tiling_->singleCoreM;
    const bool bias = HasBias();
    dwLayout_.gcd = stride;
    uint64_t divisor = dilation;
    while (divisor != 0U) {
        const uint64_t remainder = dwLayout_.gcd % divisor;
        dwLayout_.gcd = divisor;
        divisor = remainder;
    }
    dwLayout_.step = stride / dwLayout_.gcd;
    const uint64_t delta = dilation / dwLayout_.gcd;
    dwLayout_.qmax = tiling_->wk / dwLayout_.step + static_cast<uint64_t>(tiling_->wk % dwLayout_.step != 0U);
    dwLayout_.phases = stride < outputWidth ? stride : outputWidth;
    dwLayout_.deltaHw = dwLayout_.qmax == 1U ? 1U : delta;
    if (dwLayout_.step > 1U) {
        int64_t oldCoefficient = 0;
        int64_t coefficient = 1;
        int64_t oldRemainder = static_cast<int64_t>(dwLayout_.step);
        int64_t remainder = static_cast<int64_t>(delta % dwLayout_.step);
        while (remainder != 0) {
            const int64_t quotient = oldRemainder / remainder;
            const int64_t nextCoefficient = oldCoefficient - quotient * coefficient;
            const int64_t nextRemainder = oldRemainder - quotient * remainder;
            oldCoefficient = coefficient;
            coefficient = nextCoefficient;
            oldRemainder = remainder;
            remainder = nextRemainder;
        }
        if (oldCoefficient < 0) {
            oldCoefficient += static_cast<int64_t>(dwLayout_.step);
        }
        dwLayout_.inverse = static_cast<uint64_t>(oldCoefficient);
    }
    bool found = false;
    int64_t alphaMax = 0;
    for (uint64_t phase = 0U; phase < dwLayout_.phases; ++phase) {
        const GeneralDwPhase geometry = GetGeneralDwPhase(phase);
        if (geometry.count != 0U) {
            if (!found) {
                dwLayout_.alphaMin = geometry.alpha;
                alphaMax = geometry.alpha;
                found = true;
            } else {
                dwLayout_.alphaMin = geometry.alpha < dwLayout_.alphaMin ? geometry.alpha : dwLayout_.alphaMin;
                alphaMax = geometry.alpha > alphaMax ? geometry.alpha : alphaMax;
            }
        }
    }
    const uint64_t span = static_cast<uint64_t>(alphaMax - dwLayout_.alphaMin);
    dwLayout_.H = stripe + span + (dwLayout_.qmax - 1U) * dwLayout_.deltaHw;
    dwLayout_.Jtotal = outputWidth / stride + static_cast<uint64_t>(outputWidth % stride != 0U);
    dwLayout_.mDim = dwLayout_.Jtotal / stripe + static_cast<uint64_t>(dwLayout_.Jtotal % stripe != 0U);
    dwLayout_.tasks = dwLayout_.mDim *
                      (tiling_->cin / POLYPHASE_C0 + static_cast<uint64_t>(tiling_->cin % POLYPHASE_C0 != 0U));
    dwLayout_.A1Bytes = 32U * dwLayout_.H;
    dwLayout_.phaseB1Bytes = 512U * dwLayout_.qmax;
    dwLayout_.b1BankBytes =
        dwLayout_.phaseB1Bytes * (tiling_->enableFullLoad == 0U ? dwLayout_.phases : 1U);
    dwLayout_.a2BankBytes = PolyphaseAlignUp(2U * tiling_->baseM * tiling_->baseK, 512U);
    dwLayout_.b2BankBytes = PolyphaseAlignUp(32U * tiling_->baseK, 512U);
    dwLayout_.outputM = tiling_->enableFullLoad == 0U ? tiling_->baseM : stripe;
    dwLayout_.rowElements =
        PolyphaseAlignUp(stride * dwLayout_.outputM, stride == 2U ? 16U : 128U);
    dwLayout_.phaseElements = dwLayout_.phases * 16U * dwLayout_.outputM;
    uint64_t cursor = dwLayout_.phaseElements * (bias ? 4U : 2U);
    dwLayout_.phaseBf16OffsetBytes = bias ? cursor : 0U;
    if (bias) {
        cursor += 2U * dwLayout_.phaseElements;
    }
    dwLayout_.outputOffsetBytes = cursor;
    cursor += 32U * dwLayout_.rowElements;
    dwLayout_.biasOffsetBytes = cursor;
    if (bias) {
        cursor += 64U;
    }
    dwLayout_.indexOffsetBytes = cursor;
    if (stride != 2U) {
        cursor += PolyphaseAlignUp(2U * dwLayout_.rowElements, 32U);
    }
    dwLayout_.outputBankPitchBytes = PolyphaseAlignUp(cursor, 32U);
}

// GM to L1
__aicore__ inline void LoadA1(const PolyphaseWorkGeometry& geometry, LocalTensor<T>& a1) const
{
    Convolution3DBackpropFunc::PolyphaseZeroL1(a1);
    const int64_t end = geometry.xStart + static_cast<int64_t>(geometry.localA1W) - 1;
    const int64_t validStart = geometry.xStart > 0 ? geometry.xStart : 0;
    const int64_t sourceLast = static_cast<int64_t>(tiling_->wo) - 1;
    const int64_t validEnd = end < sourceLast ? end : sourceLast;
    if (validStart <= validEnd) {
        const uint32_t srcCols = static_cast<uint32_t>(validEnd - validStart + 1);
        const uint32_t dstCol = static_cast<uint32_t>(validStart - geometry.xStart);
        const uint32_t channelStart = IsDenseNzIngress() ? 0U : geometry.nStart;
        const uint32_t channelCount = IsDenseNzIngress() ? tiling_->cout : geometry.curN;
        const uint64_t srcOffset =
            (static_cast<uint64_t>(geometry.batchIdx) * tiling_->cout + channelStart) * tiling_->wo + validStart;
        Dn2NzParams params;
        params.dnNum = 1;
        params.nValue = static_cast<uint16_t>(srcCols);
        params.dValue = channelCount;
        params.srcDnMatrixStride = tiling_->wo;
        params.srcDValue = tiling_->wo;
        params.dstNzMatrixStride = geometry.localA1W * POLYPHASE_C0;
        params.dstNzC0Stride = static_cast<uint16_t>(geometry.localA1W);
        params.dstNzNStride = 1;
        DataCopy(a1[dstCol * POLYPHASE_C0], dedyGm_[srcOffset], params);
    }
    PipeBarrier<PIPE_MTE2>();
}

__aicore__ inline void SetFilterGatherIndex(LocalTensor<uint16_t>& index, uint32_t q, uint32_t kCompact) const
{
    // B1 的 16x16 分形内存序是 N-lane 在外、K-lane 在内。
    // 一个 VReg 先收集前 8 个 N lane 的完整 16 个 K lane；第二个 VReg
    // 复用相同索引并把 raw 基址推进 8*Kcompact。
    for (uint32_t n = 0; n < 8U; ++n) {
        for (uint32_t cout = 0; cout < POLYPHASE_C0; ++cout) {
            index.SetValue(n * POLYPHASE_C0 + cout, static_cast<uint16_t>(n * kCompact + cout * q));
        }
    }
    const event_t event = static_cast<event_t>(0);
    SetFlag<HardEvent::S_V>(event);
    WaitFlag<HardEvent::S_V>(event);
}

__aicore__ inline void PackFilterPhase(const PolyphaseWorkGeometry& geometry, uint32_t phase,
                                       uint32_t bOffsetBytes) const
{
    const uint32_t rawElements = GetPhaseB1Elements();
    const uint32_t rawBytes = rawElements * sizeof(T);
    LocalTensor<T> raw(TPosition::VECIN, 0, rawElements);
    LocalTensor<T> nz(TPosition::VECIN, rawBytes, rawElements);
    LocalTensor<uint16_t> index(TPosition::VECIN, 2U * rawBytes, POLYPHASE_VECTOR_BF16);
    Duplicate<T>(raw, static_cast<T>(0), rawElements);
    event_t event = static_cast<event_t>(0);
    SetFlag<HardEvent::V_MTE2>(event);
    WaitFlag<HardEvent::V_MTE2>(event);
    NdDmaParams<T, 2> params;
    params.loopInfo.loopSize[0] = tiling_->stepKa;
    params.loopInfo.loopSrcStride[0] = tiling_->stepKb;
    params.loopInfo.loopDstStride[0] = 1;
    params.loopInfo.loopSize[1] = geometry.curN;
    params.loopInfo.loopSrcStride[1] = tiling_->wk;
    params.loopInfo.loopDstStride[1] = (POLYPHASE_C0 + 1U) * tiling_->stepKa;
    const uint64_t srcOffset = static_cast<uint64_t>(geometry.nStart) * tiling_->wk + phase;
    DataCopy<T, 2, POLYPHASE_NDDMA_CONFIG>(raw, filterGm_[srcOffset], params);
    event = static_cast<event_t>(0);
    SetFlag<HardEvent::MTE2_V>(event);
    WaitFlag<HardEvent::MTE2_V>(event);
    Convolution3DBackpropFunc::PolyphaseFilterDn2Nz(
        reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()), reinterpret_cast<__ubuf__ T*>(raw.GetPhyAddr()),
        reinterpret_cast<__ubuf__ T*>(nz.GetPhyAddr()), static_cast<uint16_t>(GetAlignedCout() / POLYPHASE_C0),
        static_cast<uint16_t>(tiling_->stepKa), static_cast<uint16_t>(GetKCompact()));
    event = static_cast<event_t>(0);
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);
    LocalTensor<T> b1(TPosition::B1, bOffsetBytes, GetPhaseB1Elements());
    DataCopy(b1, nz, GetPhaseB1Elements());
    // 下一相位会复用同一 raw/nz UB，必须等本次 MTE3 完成后再让 V 覆写。
    event = static_cast<event_t>(0);
    SetFlag<HardEvent::MTE3_V>(event);
    WaitFlag<HardEvent::MTE3_V>(event);
}
// Dense direct-NZ loads and bias ingress.
__aicore__ inline void PackDenseFilterPhaseDirectNz(const PolyphaseWorkGeometry& geometry, uint32_t phase,
                                                    uint32_t bOffsetBytes) const
{
    const uint32_t q = tiling_->stepKa;
    const uint32_t nFracPitch = tiling_->baseN / POLYPHASE_C0;
    const uint32_t fullNBlocks = geometry.curN / POLYPHASE_C0;
    const uint32_t nTail = geometry.curN % POLYPHASE_C0;
    const uint32_t coutBlocks = tiling_->cout / POLYPHASE_C0;
    LocalTensor<T> nz(TPosition::VECIN, 0, GetPhaseB1Elements());
    Duplicate<T>(nz, static_cast<T>(0), GetPhaseB1Elements());
    const event_t event = static_cast<event_t>(0);
    SetFlag<HardEvent::V_MTE2>(event);
    WaitFlag<HardEvent::V_MTE2>(event);
    for (uint32_t h = 0U; h < q; ++h) {
        const uint32_t originalTap = phase + tiling_->stepKb * (q - 1U - h);
        const uint32_t hDstOffset = h * coutBlocks * nFracPitch * POLYPHASE_C0 * POLYPHASE_C0;
        if (fullNBlocks != 0U) {
            NdDmaParams<T, 4> params;
            params.constantValue = static_cast<T>(0);
            params.loopInfo.loopSize[0] = POLYPHASE_C0;
            params.loopInfo.loopSrcStride[0] = static_cast<uint64_t>(tiling_->cin) * tiling_->wk;
            params.loopInfo.loopDstStride[0] = 1;
            params.loopInfo.loopSize[1] = POLYPHASE_C0;
            params.loopInfo.loopSrcStride[1] = tiling_->wk;
            params.loopInfo.loopDstStride[1] = POLYPHASE_C0;
            params.loopInfo.loopSize[2] = fullNBlocks;
            params.loopInfo.loopSrcStride[2] = static_cast<uint64_t>(POLYPHASE_C0) * tiling_->wk;
            params.loopInfo.loopDstStride[2] = POLYPHASE_C0 * POLYPHASE_C0;
            params.loopInfo.loopSize[3] = coutBlocks;
            params.loopInfo.loopSrcStride[3] = static_cast<uint64_t>(POLYPHASE_C0) * tiling_->cin * tiling_->wk;
            params.loopInfo.loopDstStride[3] = nFracPitch * POLYPHASE_C0 * POLYPHASE_C0;
            const uint64_t srcOffset = static_cast<uint64_t>(geometry.nStart) * tiling_->wk + originalTap;
            DataCopy<T, 4, POLYPHASE_NDDMA_CONFIG>(nz[hDstOffset], filterGm_[srcOffset], params);
        }
        if (nTail != 0U) {
            NdDmaParams<T, 3> tail;
            tail.constantValue = static_cast<T>(0);
            tail.loopInfo.loopSize[0] = POLYPHASE_C0;
            tail.loopInfo.loopSrcStride[0] = static_cast<uint64_t>(tiling_->cin) * tiling_->wk;
            tail.loopInfo.loopDstStride[0] = 1;
            tail.loopInfo.loopSize[1] = nTail;
            tail.loopInfo.loopSrcStride[1] = tiling_->wk;
            tail.loopInfo.loopDstStride[1] = POLYPHASE_C0;
            tail.loopInfo.loopSize[2] = coutBlocks;
            tail.loopInfo.loopSrcStride[2] = static_cast<uint64_t>(POLYPHASE_C0) * tiling_->cin * tiling_->wk;
            tail.loopInfo.loopDstStride[2] = nFracPitch * POLYPHASE_C0 * POLYPHASE_C0;
            const uint64_t srcOffset = static_cast<uint64_t>(geometry.nStart + fullNBlocks * POLYPHASE_C0) *
                                           tiling_->wk +
                                       originalTap;
            const uint32_t dstOffset = hDstOffset + fullNBlocks * POLYPHASE_C0 * POLYPHASE_C0;
            DataCopy<T, 3, POLYPHASE_NDDMA_CONFIG>(nz[dstOffset], filterGm_[srcOffset], tail);
        }
    }
    SetFlag<HardEvent::MTE2_MTE3>(event);
    WaitFlag<HardEvent::MTE2_MTE3>(event);
    LocalTensor<T> b1(TPosition::B1, bOffsetBytes, GetPhaseB1Elements());
    DataCopy(b1, nz, GetPhaseB1Elements());
    SetFlag<HardEvent::MTE3_V>(event);
    WaitFlag<HardEvent::MTE3_V>(event);
}

__aicore__ inline void LoadBiasToBank(const PolyphaseWorkGeometry& geometry, uint32_t outputBank, uint32_t mAlign) const
{
    const uint32_t bankBase = outputBank * GetOutputBankBytes(mAlign);
    const uint32_t biasOffset = bankBase + static_cast<uint32_t>(memoryLayout_.biasOffsetBytes);
    const uint32_t biasElements = static_cast<uint32_t>(
        (memoryLayout_.indexOffsetBytes - memoryLayout_.biasOffsetBytes) / sizeof(float));
    LocalTensor<float> bias(TPosition::VECIN, biasOffset, biasElements);
    Duplicate<float>(bias, 0.0F, biasElements);
    event_t event = static_cast<event_t>(0);
    SetFlag<HardEvent::V_MTE2>(event);
    WaitFlag<HardEvent::V_MTE2>(event);
    DataCopyExtParams copy;
    copy.blockCount = 1U;
    copy.blockLen = geometry.curN * sizeof(float);
    copy.srcStride = 0U;
    copy.dstStride = 0U;
    const uint32_t blockElements = POLYPHASE_DATA_BLOCK_BYTES / sizeof(float);
    const uint8_t rightPadding = static_cast<uint8_t>((blockElements - geometry.curN % blockElements) % blockElements);
    DataCopyPadExtParams<float> pad{true, 0U, rightPadding, 0.0F};
    DataCopyPad<float>(bias, biasGm_[geometry.nStart], copy, pad);
    event = static_cast<event_t>(0);
    SetFlag<HardEvent::MTE2_V>(event);
    WaitFlag<HardEvent::MTE2_V>(event);
}
// Coarse channel-chunk loads.
__aicore__ inline void LoadCoarseFilterChunk(const PolyphaseWorkGeometry& geometry, uint32_t channelStart,
                                             uint32_t curChannel, LocalTensor<T>& b1) const
{
    const uint32_t channelBlocks = curChannel / POLYPHASE_C0;
    const uint32_t nFrac = tiling_->baseN / POLYPHASE_C0;
    Dn2NzParams params;
    params.dnNum = geometry.curN;
    params.nValue = static_cast<uint16_t>(tiling_->wk);
    params.dValue = curChannel;
    params.srcDnMatrixStride = tiling_->wk;
    params.srcDValue = tiling_->cin * tiling_->wk;
    params.dstNzMatrixStride = POLYPHASE_C0;
    // Put all channel fractals of one tap next to each other.  The old
    // channel-major layout forced one L1->L0B command per 16 channels for
    // every MMAD.  Tap-major B1 lets LoadData consume the complete K tile
    // with a single multi-kStep command.
    params.dstNzC0Stride = nFrac * POLYPHASE_C0;
    params.dstNzNStride = channelBlocks * nFrac * POLYPHASE_C0;
    const uint64_t srcOffset = (static_cast<uint64_t>(channelStart) * tiling_->cin + geometry.nStart) * tiling_->wk;
    DataCopy(b1, filterGm_[srcOffset], params);
}

// L1 to L0
template <bool tapwise>
__aicore__ inline void LoadA1ToA2(const PolyphaseWorkGeometry& geometry, uint32_t innerStart, uint32_t mAlign,
                                  uint32_t channelOffset, uint32_t curK, uint32_t tap, LocalTensor<T>& a1,
                                  LocalTensor<T>& a2) const
{
    LoadData3DParamsV2<T> params;
    params.filterH = 1;
    params.filterW = static_cast<uint8_t>(tapwise ? 1U : tiling_->stepKa);
    params.filterSizeH = false;
    params.filterSizeW = false;
    params.dilationFilterH = 1;
    params.dilationFilterW = 1;
    params.channelSize = static_cast<uint16_t>(GetAlignedCout());
    params.l1H = 1;
    params.l1W = static_cast<uint16_t>(geometry.localA1W);
    params.padList[0] = 0;
    params.padList[1] = 0;
    params.padList[2] = 0;
    params.padList[3] = 255;
    params.strideH = 1;
    params.strideW = 1;
    params.mStartPt = static_cast<uint16_t>(innerStart + (tapwise ? tap : 0U));
    params.mExtension = static_cast<uint16_t>(mAlign);
    params.kStartPt = static_cast<uint16_t>(channelOffset);
    params.kExtension = static_cast<uint16_t>(curK);
    params.enTranspose = false;
    params.enSmallK = false;
    params.fMatrixCtrl = false;
    LoadDataRepeatParamWithStride repeat;
    repeat.repeatStride = 0;
    repeat.repeatTime = 1;
    repeat.repeatMode = 0;
    repeat.dstStride = static_cast<uint16_t>(Ops::Base::CeilDiv<uint64_t>(mAlign, POLYPHASE_C0));
    SetLoadDataRepeatWithStride(repeat);
    LoadDataWithStride(a2, a1, params);
}

template <bool tapwise>
__aicore__ inline void LoadB1ToB2(uint32_t channelOffset, uint32_t curK, uint32_t curN, uint32_t tap,
                                  LocalTensor<T>& b1, LocalTensor<T>& b2) const
{
    const uint32_t step = tapwise ? 1U : tiling_->stepKa;
    const uint32_t firstBlock = channelOffset / (step * POLYPHASE_C0);
    const uint32_t blocks = curK / (step * POLYPHASE_C0);
    const uint32_t nFracPitch = tiling_->baseN / POLYPHASE_C0;
    const uint32_t nFracCur = static_cast<uint32_t>(Ops::Base::CeilDiv<uint64_t>(curN, POLYPHASE_C0));
    const uint32_t tapOffset =
        tapwise ? tap * (GetAlignedCout() / POLYPHASE_C0) * POLYPHASE_C0 * POLYPHASE_C0 : 0U;
    LoadData2DParamsV2 params;
    params.ifTranspose = false;
    params.srcStride = static_cast<uint16_t>(nFracPitch);
    params.mStep = static_cast<uint16_t>(nFracCur);
    params.dstStride = static_cast<uint16_t>(nFracCur);
    params.mStartPosition = 0;
    params.kStep = static_cast<uint16_t>(step);
    for (uint32_t block = 0; block < blocks; ++block) {
        params.kStartPosition = static_cast<uint16_t>((firstBlock + block) * step);
        LoadData(b2[block * step * nFracCur * POLYPHASE_C0 * POLYPHASE_C0], b1[tapOffset], params);
    }
}

__aicore__ inline void LoadCoarseB1ToB2Tap(uint32_t curChannel, uint32_t curN, uint32_t originalTap, LocalTensor<T>& b1,
                                           LocalTensor<T>& b2) const
{
    const uint32_t channelBlocks = curChannel / POLYPHASE_C0;
    const uint32_t nFrac = tiling_->baseN / POLYPHASE_C0;
    const uint32_t nFracCur = static_cast<uint32_t>(Ops::Base::CeilDiv<uint64_t>(curN, POLYPHASE_C0));
    LoadData2DParamsV2 params;
    params.ifTranspose = false;
    params.srcStride = static_cast<int32_t>(nFrac);
    params.mStep = static_cast<uint16_t>(nFracCur);
    params.dstStride = static_cast<uint16_t>(nFracCur);
    params.mStartPosition = 0;
    params.kStep = static_cast<uint16_t>(channelBlocks);
    params.kStartPosition = 0;
    const uint32_t srcOffset = originalTap * channelBlocks * nFrac * POLYPHASE_C0 * POLYPHASE_C0;
    LoadData(b2, b1[srcOffset], params);
}

// L0C conversion and output
__aicore__ inline uint32_t GetOutputRowAlign(uint32_t mAlign) const
{
    // s=2 的 Interleave 产物是紧凑 [N, 2M]；s=3/4/5 的逐行 Gather 才需向量补齐。
    return tiling_->stepKb == 2U ? tiling_->stepKb * mAlign :
                                   Ops::Base::CeilAlign<uint32_t>(tiling_->stepKb * mAlign, POLYPHASE_VECTOR_BF16);
}

__aicore__ inline uint32_t GetOutputBankBytes(uint32_t mAlign) const
{
    if (IsDenseNzIngress()) {
        return static_cast<uint32_t>(memoryLayout_.outputBankPitchBytes);
    }
    const uint32_t outputRowAlign = GetOutputRowAlign(mAlign);
    const uint32_t indexElements = tiling_->stepKb == 2U ? 0U : outputRowAlign;
    return (tiling_->stepKb * tiling_->baseN * mAlign + tiling_->baseN * outputRowAlign + indexElements) * sizeof(T);
}

__aicore__ inline void SetOutputGatherIndex(LocalTensor<uint16_t>& index, uint32_t mAlign,
                                            uint32_t outputRowAlign) const
{
    const uint32_t slotElements = tiling_->baseN * mAlign;
    const uint32_t valid = tiling_->stepKb * mAlign;
    for (uint32_t w = 0; w < outputRowAlign; ++w) {
        const uint32_t src = w < valid ? (w % tiling_->stepKb) * slotElements + w / tiling_->stepKb : 0U;
        index.SetValue(w, static_cast<uint16_t>(src));
    }
    const event_t event = static_cast<event_t>(0);
    SetFlag<HardEvent::S_V>(event);
    WaitFlag<HardEvent::S_V>(event);
}

__aicore__ inline void TransformAndStore(const PolyphaseWorkGeometry& geometry, uint32_t innerStart, uint32_t curM,
                                         uint32_t mAlign, uint32_t outputBank, bool loadBias) const
{
    const uint32_t slotElements = tiling_->baseN * mAlign;
    const uint32_t outputRowAlign = GetOutputRowAlign(mAlign);
    const bool dense = IsDenseNzIngress();
    const uint32_t bankBase = outputBank * GetOutputBankBytes(mAlign);
    if (dense) {
        LocalTensor<float> source(TPosition::VECIN, bankBase, tiling_->stepKb * slotElements);
        LocalTensor<float> bias(TPosition::VECIN, bankBase + static_cast<uint32_t>(memoryLayout_.biasOffsetBytes),
                                tiling_->baseN);
        LocalTensor<T> phase(TPosition::VECIN, bankBase + static_cast<uint32_t>(memoryLayout_.phaseBf16OffsetBytes),
                             tiling_->stepKb * slotElements);
        if (tiling_->isBiasFullLoad != 0U) {
            if (loadBias) {
                LoadBiasToBank(geometry, outputBank, mAlign);
            }
            Convolution3DBackpropFunc::PolyphaseAddBiasCast(reinterpret_cast<__ubuf__ float*>(source.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ T*>(phase.GetPhyAddr()),
                                 static_cast<uint16_t>(tiling_->stepKb), static_cast<uint16_t>(geometry.curN),
                                 static_cast<uint16_t>(tiling_->baseN), static_cast<uint16_t>(mAlign));
        } else {
            Convolution3DBackpropFunc::PolyphaseCastNoBias(reinterpret_cast<__ubuf__ float*>(source.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ T*>(phase.GetPhyAddr()),
                                static_cast<uint16_t>(tiling_->stepKb), static_cast<uint16_t>(geometry.curN),
                                static_cast<uint16_t>(tiling_->baseN), static_cast<uint16_t>(mAlign));
        }
    }
    const uint32_t srcOffsetBytes =
        bankBase + (dense ? static_cast<uint32_t>(memoryLayout_.phaseBf16OffsetBytes) : 0U);
    const uint32_t dstOffsetBytes = dense ? bankBase + static_cast<uint32_t>(memoryLayout_.outputOffsetBytes) :
                                            bankBase + tiling_->stepKb * slotElements * sizeof(T);
    LocalTensor<T> dst(TPosition::VECIN, dstOffsetBytes, tiling_->baseN * outputRowAlign);
    LocalTensor<T> src(TPosition::VECIN, srcOffsetBytes, tiling_->stepKb * slotElements);
    if (tiling_->stepKb == 2U) {
        const uint32_t vfLen = POLYPHASE_VECTOR_BF16;
        const uint16_t repeats = static_cast<uint16_t>(Ops::Base::CeilDiv<uint64_t>(slotElements, vfLen));
        Convolution3DBackpropFunc::InterleaveKernelSplitNormal<T>(reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                                                          reinterpret_cast<__ubuf__ T*>(src[slotElements].GetPhyAddr()),
                                                          reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()),
                                                          reinterpret_cast<__ubuf__ T*>(dst[vfLen].GetPhyAddr()), vfLen,
                                                          vfLen * 2U, repeats);
    } else {
        const uint32_t indexOffsetBytes = dense ? bankBase + static_cast<uint32_t>(memoryLayout_.indexOffsetBytes) :
                                                  dstOffsetBytes + tiling_->baseN * outputRowAlign * sizeof(T);
        LocalTensor<uint16_t> index(TPosition::VECIN, indexOffsetBytes, outputRowAlign);
        SetOutputGatherIndex(index, mAlign, outputRowAlign);
        switch (tiling_->stepKb) {
            case 3U:
                Convolution3DBackpropFunc::GatherPhaseMajorToW<3>(
                    reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), static_cast<uint16_t>(geometry.curN),
                    static_cast<uint16_t>(mAlign), static_cast<uint16_t>(outputRowAlign));
                break;
            case 4U:
                Convolution3DBackpropFunc::GatherPhaseMajorToW<4>(
                    reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), static_cast<uint16_t>(geometry.curN),
                    static_cast<uint16_t>(mAlign), static_cast<uint16_t>(outputRowAlign));
                break;
            case 5U:
                Convolution3DBackpropFunc::GatherPhaseMajorToW<5>(
                    reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), static_cast<uint16_t>(geometry.curN),
                    static_cast<uint16_t>(mAlign), static_cast<uint16_t>(outputRowAlign));
                break;
            default:
                return;
        }
    }
    const event_t event = static_cast<event_t>(0);
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);
    const uint32_t validW = tiling_->stepKb * curM;
    const uint64_t outputPosition = tiling_->stepKb * (geometry.uStart + innerStart);
    if (dense) {
        DataCopyExtParams copy;
        copy.blockCount = 1U;
        copy.blockLen = validW * sizeof(T);
        copy.srcStride = 0U;
        copy.dstStride = 0U;
        for (uint32_t n = 0U; n < geometry.curN; ++n) {
            const uint64_t gmOffset =
                (static_cast<uint64_t>(geometry.batchIdx) * tiling_->cin + geometry.nStart + n) * tiling_->wi +
                outputPosition;
            DataCopyPad<T>(yGm_[gmOffset], dst[n * outputRowAlign], copy);
        }
        return;
    }
    DataCopyExtParams copy;
    copy.blockCount = static_cast<uint16_t>(geometry.curN);
    copy.blockLen = validW * sizeof(T);
    copy.srcStride = (outputRowAlign - validW) * sizeof(T) / POLYPHASE_DATA_BLOCK_BYTES;
    copy.dstStride = (tiling_->wi - validW) * sizeof(T);
    const uint64_t gmOffset =
        (static_cast<uint64_t>(geometry.batchIdx) * tiling_->cin + geometry.nStart) * tiling_->wi + outputPosition;
    DataCopyPad<T>(yGm_[gmOffset], dst, copy);
}

// Cube computation
template <bool persistL0>
__aicore__ inline void ComputePhaseTileToUb(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                            uint32_t curM, uint32_t mAlign, uint32_t outputStride,
                                            uint32_t outputBank, uint32_t phase, uint32_t outputInnerOffset,
                                            LocalTensor<T>& a1, LocalTensor<T>& b1, uint32_t& globalKOrdinal) const
{
    const uint32_t slotElements = tiling_->baseN * mAlign;
    const uint32_t bankBytes = GetOutputBankBytes(mAlign);
    if constexpr (!persistL0) {
        if (IsDenseNzIngress()) {
            const uint32_t offsetBytes = outputBank * bankBytes +
                                         (phase * slotElements + outputInnerOffset) * sizeof(float);
            LocalTensor<float> phaseOut(TPosition::VECIN, offsetBytes, slotElements);
            ComputeDensePhaseTile(geometry, innerStart, curM, outputStride, a1, b1, phaseOut);
            return;
        }
    }
    const uint32_t phaseBytes = slotElements * sizeof(T);
    const uint32_t offsetBytes = outputBank * bankBytes + phase * phaseBytes + outputInnerOffset * sizeof(T);
    LocalTensor<T> phaseOut(TPosition::VECIN, offsetBytes, slotElements);
    ComputePhaseTile<persistL0>(geometry, innerStart, curM, outputStride, a1, b1, phaseOut, globalKOrdinal);
}

template <bool persistL0>
__aicore__ inline void ComputePhaseTile(const PolyphaseWorkGeometry& geometry, uint32_t innerStart, uint32_t curM,
                                        uint32_t outputStride, LocalTensor<T>& a1, LocalTensor<T>& b1,
                                        LocalTensor<T>& phaseOut, uint32_t& globalKOrdinal) const
{
    const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(curM, POLYPHASE_C0);
    LocalTensor<L0cT> c0(TPosition::CO1, 0, tiling_->baseM * tiling_->baseN);
    const uint32_t a2BankElements = tiling_->baseM * tiling_->baseK;
    const uint32_t b2BankElements = tiling_->baseN * tiling_->baseK;
    // 单 bank 连续覆写会让后一 K 步与前一 MMAD 的 L0A 消费形成硬件风险。
    // 与官方 small-kernel 一致，A2/B2 使用双缓冲并为每个 bank 保留独立事件。
    if constexpr (!persistL0) {
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    }
    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    bool firstK = true;
    uint32_t localKOrdinal = 0U;
    for (uint32_t kOffset = 0; kOffset < GetKCompact(); kOffset += tiling_->baseK) {
        const uint32_t curK = MinU32(tiling_->baseK, GetKCompact() - kOffset);
        uint32_t bank = 0U;
        if constexpr (persistL0) {
            bank = globalKOrdinal++ & 1U;
        } else {
            bank = localKOrdinal++ & 1U;
        }
        const event_t event = static_cast<event_t>(bank);
        LocalTensor<T> a2(TPosition::A2, bank * a2BankElements * sizeof(T), a2BankElements);
        LocalTensor<T> b2(TPosition::B2, bank * b2BankElements * sizeof(T), b2BankElements);
        WaitFlag<HardEvent::M_MTE1>(event);
        LoadA1ToA2<false>(geometry, innerStart, mAlign, kOffset, curK, 0U, a1, a2);
        LoadB1ToB2<false>(kOffset, curK, geometry.curN, 0U, b1, b2);
        SetFlag<HardEvent::MTE1_M>(event);
        WaitFlag<HardEvent::MTE1_M>(event);
        MmadParams mm;
        mm.m = static_cast<uint16_t>(mAlign);
        mm.n = static_cast<uint16_t>(Ops::Base::CeilDiv<uint64_t>(geometry.curN, POLYPHASE_C0) * POLYPHASE_C0);
        mm.k = static_cast<uint16_t>(curK);
        mm.cmatrixInitVal = firstK;
        mm.cmatrixSource = false;
        mm.isBias = false;
        Mmad(c0, a2, b2, mm);
        // 必须等待本次 MMAD 完整消费 L0A/L0B 后再置 M_MTE1；否则第三个 K
        // 段复用双缓冲 bank 时会覆盖仍在读取的数据，表现为非确定性分相位误差。
        PipeBarrier<PIPE_M>();
        firstK = false;
        SetFlag<HardEvent::M_MTE1>(event);
    }
    if constexpr (!persistL0) {
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    }
    SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));

    Convolution3DBackpropFunc::PolyphaseFixpipeToUb(
        phaseOut, c0, mAlign, POLYPHASE_C0, mAlign, outputStride, QuantMode_t::F322BF16);
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
}

__aicore__ inline void ComputeDensePhaseTile(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                             uint32_t curM, uint32_t outputStride, LocalTensor<T>& a1,
                                             LocalTensor<T>& b1, LocalTensor<float>& phaseOut) const
{
    const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(curM, POLYPHASE_C0);
    const uint32_t channelTile = tiling_->baseK / tiling_->stepKa;
    const uint32_t a2BankElements = tiling_->baseM * channelTile;
    const uint32_t b2BankElements = tiling_->baseN * channelTile;
    LocalTensor<L0cT> c0(TPosition::CO1, 0, tiling_->baseM * tiling_->baseN);
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    bool firstK = true;
    uint32_t ordinal = 0U;
    // B1 的 tap 轴逆序，倒序读取即可保持物理 tap 的升序累加。
    for (uint32_t tapDown = tiling_->stepKa; tapDown > 0U; --tapDown) {
        const uint32_t tap = tapDown - 1U;
        for (uint32_t channel = 0U; channel < GetAlignedCout(); channel += channelTile, ++ordinal) {
            const uint32_t curK = MinU32(channelTile, GetAlignedCout() - channel);
            const uint32_t bank = ordinal & 1U;
            const event_t event = static_cast<event_t>(bank);
            LocalTensor<T> a2(TPosition::A2, bank * a2BankElements * sizeof(T), a2BankElements);
            LocalTensor<T> b2(TPosition::B2, bank * b2BankElements * sizeof(T), b2BankElements);
            WaitFlag<HardEvent::M_MTE1>(event);
            LoadA1ToA2<true>(geometry, innerStart, mAlign, channel, curK, tap, a1, a2);
            LoadB1ToB2<true>(channel, curK, geometry.curN, tap, b1, b2);
            SetFlag<HardEvent::MTE1_M>(event);
            WaitFlag<HardEvent::MTE1_M>(event);
            MmadParams mm;
            mm.m = static_cast<uint16_t>(mAlign);
            mm.n = static_cast<uint16_t>(POLYPHASE_C0);
            mm.k = static_cast<uint16_t>(curK);
            mm.cmatrixInitVal = firstK;
            mm.cmatrixSource = false;
            mm.isBias = false;
            Mmad(c0, a2, b2, mm);
            PipeBarrier<PIPE_M>();
            firstK = false;
            SetFlag<HardEvent::M_MTE1>(event);
        }
    }
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    Convolution3DBackpropFunc::PolyphaseFixpipeToUb(
        phaseOut, c0, mAlign, POLYPHASE_C0, mAlign, outputStride, QuantMode_t::NoQuant);
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
}

// Pipeline orchestration
template <bool persistL0>
__aicore__ inline void ProcessPhased()
{
    if constexpr (persistL0) {
        PrepareMemoryLayout(false, false);
    } else {
        PrepareMemoryLayout(IsDenseNzIngress(), IsCoarseFilterMode());
    }
    const uint64_t blockIdx = GetAicBlockIdx();
    if (blockIdx >= tiling_->coreNum) {
        return;
    }
    if (GetRounds(blockIdx) == 0U) {
        return;
    }
    if ASCEND_IS_AIC_SCALAR {
        ProcessAic<persistL0>(blockIdx);
    }
    if ASCEND_IS_AIV_SCALAR {
        if (GetSubBlockIdx() == 0U) {
            ProcessAiv0(blockIdx);
        } else {
            ProcessAiv1(blockIdx);
        }
    }
}

__aicore__ inline void SeedAicProtocol() const
{
    // B-free: AIC flag 16+b 映射到 AIV1 flag b。
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX);
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + 1U);
}

__aicore__ inline void DrainAicProtocol() const
{
    // 等待 AIV0 对两个输出 bank 的最终释放。
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(0);
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(1);
}

template <bool persistL0>
__aicore__ inline void ProcessAicAllPhase(uint64_t blockIdx) const
{
    uint32_t globalKOrdinal = 0U;
    if constexpr (persistL0) {
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    }
    const uint64_t rounds = GetRounds(blockIdx);
    uint64_t basic = blockIdx;
    uint32_t outputOrdinal = 0;
    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    SeedAicProtocol();
    for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        DecodeGeometry(basic, geometry);
        const uint32_t workBank = static_cast<uint32_t>(round & 1U);
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
        LoadA1(geometry, a1);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + workBank);
        for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
            const uint32_t curM = MinU32(tiling_->baseM, geometry.curJ - inner);
            const uint32_t outputBank = outputOrdinal & 1U;
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
            for (uint32_t phase = 0; phase < tiling_->stepKb; ++phase) {
                const uint32_t bOffset = GetB1OffsetBytes() +
                                         (workBank * GetB1BankElements() + phase * GetPhaseB1Elements()) *
                                             sizeof(T);
                LocalTensor<T> b1(TPosition::B1, bOffset, GetPhaseB1Elements());
                ComputePhaseTileToUb<persistL0>(geometry, inner, curM,
                                             Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0),
                                             Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0),
                                             outputBank, phase, 0U, a1, b1, globalKOrdinal);
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
            ++outputOrdinal;
        }
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + workBank);
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    }
    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    if constexpr (persistL0) {
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    }
    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    DrainAicProtocol();
}

template <bool persistL0>
__aicore__ inline void ProcessAicOnePhase(uint64_t blockIdx) const
{
    uint32_t globalKOrdinal = 0U;
    if constexpr (persistL0) {
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    }
    const uint64_t rounds = GetRounds(blockIdx);
    uint64_t basic = blockIdx;
    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    SeedAicProtocol();
    for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        DecodeGeometry(basic, geometry);
        const uint32_t outputBank = static_cast<uint32_t>(round & 1U);
        const uint32_t stripeAlign = Ops::Base::CeilAlign<uint32_t>(static_cast<uint32_t>(tiling_->singleCoreM),
                                                                    POLYPHASE_C0);
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
        LoadA1(geometry, a1);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
        uint32_t phaseOrdinal = static_cast<uint32_t>(round * tiling_->stepKb);
        for (uint32_t phase = 0; phase < tiling_->stepKb; ++phase, ++phaseOrdinal) {
            const uint32_t bBank = phaseOrdinal & 1U;
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bBank);
            const uint32_t bOffset = GetB1OffsetBytes() + bBank * GetB1BankElements() * sizeof(T);
            LocalTensor<T> b1(TPosition::B1, bOffset, GetPhaseB1Elements());
            for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
                const uint32_t curM = MinU32(tiling_->baseM, geometry.curJ - inner);
                ComputePhaseTileToUb<persistL0>(geometry, inner, curM, stripeAlign, stripeAlign, outputBank, phase,
                                             inner, a1, b1, globalKOrdinal);
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bBank);
        }
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    }
    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    if constexpr (persistL0) {
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    }
    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    DrainAicProtocol();
}

template <bool persistL0>
__aicore__ inline void ProcessAic(uint64_t blockIdx) const
{
    if constexpr (!persistL0) {
        if (IsCoarseFilterMode()) {
            ProcessAicCoarse(blockIdx);
            return;
        }
    }
    if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
        ProcessAicAllPhase<persistL0>(blockIdx);
    } else {
        ProcessAicOnePhase<persistL0>(blockIdx);
    }
}

__aicore__ inline void ProcessAiv1(uint64_t blockIdx) const
{
    if (IsCoarseFilterMode()) {
        return;
    }
    const uint64_t rounds = GetRounds(blockIdx);
    uint64_t basic = blockIdx;
    if (!IsDenseNzIngress()) {
        LocalTensor<uint16_t> index(TPosition::VECIN, 2U * GetPhaseB1Elements() * sizeof(T), POLYPHASE_VECTOR_BF16);
        SetFilterGatherIndex(index, tiling_->stepKa, GetKCompact());
    }
    NdDmaDci();
    uint32_t phaseOrdinal = 0;
    for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        DecodeGeometry(basic, geometry);
        if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
            const uint32_t bank = static_cast<uint32_t>(round & 1U);
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            for (uint32_t phase = 0; phase < tiling_->stepKb; ++phase) {
                const uint32_t bOffset = GetB1OffsetBytes() +
                                         (bank * GetB1BankElements() + phase * GetPhaseB1Elements()) * sizeof(T);
                if (IsDenseNzIngress()) {
                    PackDenseFilterPhaseDirectNz(geometry, phase, bOffset);
                } else {
                    PackFilterPhase(geometry, phase, bOffset);
                }
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
        } else {
            for (uint32_t phase = 0; phase < tiling_->stepKb; ++phase, ++phaseOrdinal) {
                const uint32_t bank = phaseOrdinal & 1U;
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                const uint32_t bOffset = GetB1OffsetBytes() + bank * GetB1BankElements() * sizeof(T);
                if (IsDenseNzIngress()) {
                    PackDenseFilterPhaseDirectNz(geometry, phase, bOffset);
                } else {
                    PackFilterPhase(geometry, phase, bOffset);
                }
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            }
        }
    }
    // 两个 bank 都必须由 AIC 最终消费后才允许 kernel 退出。
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
}

__aicore__ inline void ProcessAiv0(uint64_t blockIdx) const
{
    const uint64_t rounds = GetRounds(blockIdx);
    uint64_t basic = blockIdx;
    uint32_t outputOrdinal = 0;
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
    for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        DecodeGeometry(basic, geometry);
        if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
            const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0);
            bool biasReady[2] = {false, false};
            for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
                const uint32_t curM = MinU32(tiling_->baseM, geometry.curJ - inner);
                const uint32_t bank = outputOrdinal & 1U;
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
                TransformAndStore(geometry, inner, curM, mAlign, bank, !biasReady[bank]);
                biasReady[bank] = true;
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                ++outputOrdinal;
            }
        } else {
            const uint32_t bank = IsCoarseFilterMode() ? 0U : static_cast<uint32_t>(round & 1U);
            if (IsCoarseFilterMode()) {
                const uint32_t mAlign = tiling_->baseM;
                for (uint32_t inner = 0U; inner < geometry.curJ; inner += tiling_->baseM) {
                    PolyphaseWorkGeometry tile;
                    DeriveInnerGeometry(geometry, inner, tile);
                    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
                    TransformAndStore(tile, 0, tile.curJ, mAlign, bank, true);
                    if (tiling_->singleCoreM != tiling_->baseM || round + 1U < rounds) {
                        PipeBarrier<PIPE_ALL>();
                    }
                    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                }
            } else {
                const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(static_cast<uint32_t>(tiling_->singleCoreM),
                                                                       POLYPHASE_C0);
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
                TransformAndStore(geometry, 0, geometry.curJ, mAlign, bank, IsDenseNzIngress());
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            }
        }
    }
    // AIC drain 会消费最终两次 free，此处无需额外全核屏障。
}
// Scenario-specific computation and scheduling stay with the DX kernel.
// depthwise computation
__aicore__ inline void ProcessAicCoarse(uint64_t blockIdx) const
{
    const uint64_t rounds = GetRounds(blockIdx);
    uint64_t basic = blockIdx;
    const uint32_t channelTile = tiling_->baseK / tiling_->stepKa;
    const uint32_t a2BankElements = static_cast<uint32_t>(
        PolyphaseAlignUp(tiling_->baseM * channelTile * sizeof(T), 512U) / sizeof(T));
    const uint32_t b2BankElements = static_cast<uint32_t>(
        PolyphaseAlignUp(32U * channelTile * sizeof(T), 512U) / sizeof(T));
    const uint32_t phaseCBytes = static_cast<uint32_t>(
        PolyphaseAlignUp(tiling_->baseM * 32U * sizeof(float), 1024U));
    const uint32_t phaseCElements = phaseCBytes / sizeof(L0cT);
    const uint32_t slotElements = tiling_->baseN * tiling_->baseM;

    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    LocalTensor<T> a1(TPosition::A1, 0U, GetA1Elements());
    uint32_t cachedBatch = tiling_->batch;
    for (uint64_t round = 0U; round < rounds; ++round, basic += tiling_->coreNum) {
        PolyphaseWorkGeometry bundle;
        DecodeGeometry(basic, bundle);
        for (uint32_t inner = 0U; inner < bundle.curJ; inner += tiling_->baseM) {
            PolyphaseWorkGeometry geometry;
            DeriveInnerGeometry(bundle, inner, geometry);
            // Reuse A1 only when every task on a core has the same width window.
            if (tiling_->mDim != 1U || tiling_->singleCoreM != tiling_->baseM ||
                geometry.batchIdx != cachedBatch) {
                LoadA1(geometry, a1);
                cachedBatch = geometry.batchIdx;
            }
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(0U);

            uint32_t chunkOrdinal = 0U;
            // Prime bank 0. After each bank becomes readable by MTE1,
            // issue the next GM->B1 transfer into the other bank before
            // consuming this bank in the tap loop.
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
            LocalTensor<T> firstB1(TPosition::B1, GetB1OffsetBytes(), GetB1BankElements());
            LoadCoarseFilterChunk(geometry, 0U, MinU32(channelTile, tiling_->cout), firstB1);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            for (uint32_t channelStart = 0U; channelStart < tiling_->cout;
                 channelStart += channelTile, ++chunkOrdinal) {
                const uint32_t curChannel = MinU32(channelTile, tiling_->cout - channelStart);
                const uint32_t b1Bank = chunkOrdinal & 1U;
                const event_t b1Event = static_cast<event_t>(b1Bank);
                LocalTensor<T> b1(TPosition::B1, GetB1OffsetBytes() + b1Bank * GetB1BankElements() * sizeof(T),
                                  GetB1BankElements());
                WaitFlag<HardEvent::MTE2_MTE1>(b1Event);
                const uint32_t nextStart = channelStart + curChannel;
                if (nextStart < tiling_->cout) {
                    const uint32_t nextBank = b1Bank ^ 1U;
                    const event_t nextEvent = static_cast<event_t>(nextBank);
                    WaitFlag<HardEvent::MTE1_MTE2>(nextEvent);
                    LocalTensor<T> nextB1(TPosition::B1,
                                          GetB1OffsetBytes() + nextBank * GetB1BankElements() * sizeof(T),
                                          GetB1BankElements());
                    LoadCoarseFilterChunk(geometry, nextStart, MinU32(channelTile, tiling_->cout - nextStart),
                                          nextB1);
                    SetFlag<HardEvent::MTE2_MTE1>(nextEvent);
                }

                for (uint32_t phase = 0U; phase < tiling_->stepKb; ++phase) {
                    LocalTensor<L0cT> c0(TPosition::CO1, phase * phaseCBytes, phaseCElements);
                    for (uint32_t logicalTap = 0U; logicalTap < tiling_->stepKa; ++logicalTap) {
                        const uint32_t originalTap = phase + tiling_->stepKb * (tiling_->stepKa - 1U - logicalTap);
                        const event_t l0Event = static_cast<event_t>(0);
                        LocalTensor<T> a2(TPosition::A2, 0U, a2BankElements);
                        LocalTensor<T> b2(TPosition::B2, 0U, b2BankElements);
                        WaitFlag<HardEvent::M_MTE1>(l0Event);
                        LoadA1ToA2<true>(geometry, 0U, tiling_->baseM, channelStart, curChannel, logicalTap, a1,
                                        a2);
                        LoadCoarseB1ToB2Tap(curChannel, geometry.curN, originalTap, b1, b2);
                        SetFlag<HardEvent::MTE1_M>(l0Event);
                        WaitFlag<HardEvent::MTE1_M>(l0Event);
                        MmadParams mm;
                        mm.m = static_cast<uint16_t>(tiling_->baseM);
                        mm.n = static_cast<uint16_t>(geometry.curN);
                        mm.k = static_cast<uint16_t>(curChannel);
                        mm.cmatrixInitVal = channelStart == 0U && logicalTap == 0U;
                        mm.cmatrixSource = false;
                        mm.isBias = false;
                        Mmad(c0, a2, b2, mm);
                        PipeBarrier<PIPE_M>();
                        SetFlag<HardEvent::M_MTE1>(l0Event);
                    }
                }
                SetFlag<HardEvent::MTE1_MTE2>(b1Event);
            }

            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
            WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
            for (uint32_t phase = 0U; phase < tiling_->stepKb; ++phase) {
                const uint32_t outputOffset = phase * slotElements * sizeof(float);
                LocalTensor<float> phaseOut(TPosition::VECIN, outputOffset, slotElements);
                LocalTensor<L0cT> c0(TPosition::CO1, phase * phaseCBytes, phaseCElements);
                Convolution3DBackpropFunc::PolyphaseFixpipeToUb(
                    phaseOut, c0, tiling_->baseM, geometry.curN, tiling_->baseM, tiling_->baseM,
                    QuantMode_t::NoQuant);
            }
            SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
            if (tiling_->singleCoreM != tiling_->baseM || round + 1U < rounds) {
                PipeBarrier<PIPE_ALL>();
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(0U);
        }
    }
    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    DrainAicProtocol();
}

#endif // CONV3D_BP_INPUT_SUB_FUNC_POLYPHASE_PIPELINE_H
