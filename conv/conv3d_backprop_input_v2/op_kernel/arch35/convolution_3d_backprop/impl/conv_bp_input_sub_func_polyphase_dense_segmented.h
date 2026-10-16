/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV_BP_INPUT_SUB_FUNC_POLYPHASE_DENSE_SEGMENTED_H
#define CONV_BP_INPUT_SUB_FUNC_POLYPHASE_DENSE_SEGMENTED_H

struct DenseSegmentedPhaseRange {
    int64_t first = 0;
    int64_t end = 0;
    int64_t delta = 0;
    uint32_t k0 = 0U;
};

struct DenseSegmentedOutputGeometry {
    uint32_t begin = 0U;
    uint32_t width = 0U;
    uint32_t fullRows = 0U;
    uint32_t tailWidth = 0U;
};

__aicore__ inline bool DenseSegmentedProductFits(uint64_t left, uint32_t right, uint64_t limit) const
{
    const uint64_t high = (left >> 32U) * right;
    const uint64_t low = (left & 0xffffffffU) * right;
    return high <= (limit >> 32U) && low <= limit - (high << 32U);
}

__aicore__ inline bool DenseSegmentedInitValid() const
{
    const uint64_t m = tiling_->baseM;
    const uint64_t cap = tiling_->stepKa;
    const uint64_t stride = tiling_->stepKb;
    const uint64_t channels = tiling_->singleCoreCout;
    const uint64_t p = tiling_->singleCoreGroup;
    const uint64_t k = tiling_->baseK;
    if ((m != 32U && m != 16U) || cap == 0U || cap > 64U || stride == 0U || stride > 63U || tiling_->baseN != 16U ||
        tiling_->singleCoreCin != 16U || tiling_->singleCoreM != m || tiling_->cout == 0U || tiling_->cout > 768U ||
        tiling_->cin == 0U || tiling_->cin > 768U || tiling_->oriGroup != 1U ||
        (tiling_->cout == 1U && tiling_->cin == 1U) || channels != PolyphaseAlignUp(tiling_->cout, 16U) ||
        p != MinU32(stride, 8U) || k == 0U || k > 4095U || k % (16U * cap) != 0U || k > channels * cap ||
        tiling_->kValueSegment != channels * cap || tiling_->kSegment != (channels * cap + k - 1U) / k ||
        tiling_->kSegmentTail != channels * cap - (tiling_->kSegment - 1U) * k || tiling_->strideW != stride ||
        tiling_->dilationW != 1U || tiling_->batch == 0U || tiling_->wo == 0U || tiling_->wi == 0U ||
        tiling_->wk == 0U || tiling_->wk % stride != 0U || cap > tiling_->wk / stride || tiling_->padLeft < 0 ||
        tiling_->padRight < 0 || tiling_->kwDilation != cap || tiling_->dkHkWk != cap || tiling_->hkWk != cap ||
        tiling_->al1Pbuffer != 1U || tiling_->bl1Pbuffer != 2U || tiling_->al0Pbuffer != 2U ||
        tiling_->bl0Pbuffer != 2U || tiling_->cl0Pbuffer != 1U) {
        return false;
    }
    const int64_t extent = (int64_t(tiling_->wo) - 1) * int64_t(stride) + tiling_->wk;
    if (tiling_->padLeft >= extent || tiling_->padRight >= extent - tiling_->padLeft ||
        extent - tiling_->padLeft - tiling_->padRight != tiling_->wi) {
        return false;
    }
    const uint64_t j = (uint64_t(tiling_->wi) + stride - 1U) / stride;
    const uint64_t md = (j + m - 1U) / m;
    const uint64_t nd = (uint64_t(tiling_->cin) + 15U) / 16U;
    const uint64_t dd = (MinU32(stride, tiling_->wi) + p - 1U) / p;
    const uint64_t perBatch = md * nd * dd;
    if (tiling_->mDim != md || tiling_->nDim != nd || tiling_->dDim != dd ||
        !DenseSegmentedProductFits(perBatch, tiling_->batch, UINT64_MAX) || tiling_->coreNum == 0U ||
        tiling_->coreNum > perBatch * tiling_->batch ||
        !DenseSegmentedProductFits(uint64_t(tiling_->batch) * tiling_->cout, tiling_->wo, uint64_t(INT64_MAX) / 2U) ||
        !DenseSegmentedProductFits(uint64_t(tiling_->batch) * tiling_->cin, tiling_->wi, uint64_t(INT64_MAX) / 2U) ||
        !DenseSegmentedProductFits(uint64_t(tiling_->cout) * tiling_->cin, tiling_->wk, uint64_t(INT64_MAX) / 2U)) {
        return false;
    }
    const uint64_t a1 = PolyphaseAlignUp(2U * channels * (m + cap - 1U), 32U);
    const uint64_t b1 = 32U * channels * cap;
    const uint64_t bank = PolyphaseAlignUp(6U * p * 16U * m + 32U * m * 16U + 64U, 32U);
    return a1 + 2U * b1 <= 524288U && 4U * m * k <= 65536U && 64U * k <= 65536U && 64U * m <= 262144U &&
           b1 <= 221184U && 2U * bank + 32U * m <= 221184U;
}

__aicore__ inline void DenseSegmentedPrepareMemory()
{
    const uint64_t m = tiling_->baseM;
    const uint64_t phases = tiling_->singleCoreGroup * 16U * m;
    memoryLayout_.a1Bytes = PolyphaseAlignUp(2U * tiling_->singleCoreCout * (m + tiling_->stepKa - 1U), 32U);
    memoryLayout_.phaseB1Bytes = 32U * tiling_->singleCoreCout * tiling_->stepKa;
    memoryLayout_.b1BankBytes = memoryLayout_.phaseB1Bytes;
    memoryLayout_.phaseBf16OffsetBytes = phases * sizeof(float);
    memoryLayout_.outputOffsetBytes = phases * (sizeof(float) + sizeof(T));
    memoryLayout_.biasOffsetBytes = memoryLayout_.outputOffsetBytes + 32U * m * 16U;
    memoryLayout_.outputBankPitchBytes = PolyphaseAlignUp(memoryLayout_.biasOffsetBytes + 64U, 32U);
    memoryLayout_.indexOffsetBytes = 2U * memoryLayout_.outputBankPitchBytes;
}

__aicore__ inline uint64_t DenseSegmentedTasks() const
{
    return uint64_t(tiling_->batch) * tiling_->nDim * tiling_->mDim * tiling_->dDim;
}

__aicore__ inline uint64_t DenseSegmentedRounds(uint64_t block) const
{
    const uint64_t tasks = DenseSegmentedTasks();
    return block >= tasks ? 0U : 1U + (tasks - 1U - block) / tiling_->coreNum;
}

__aicore__ inline void DenseSegmentedDecode(uint64_t task, PolyphaseWorkGeometry& geometry) const
{
    const uint64_t basic = task / tiling_->dDim;
    const uint64_t perBatch = uint64_t(tiling_->nDim) * tiling_->mDim;
    const uint64_t remainder = basic % perBatch;
    geometry.batchIdx = static_cast<uint32_t>(basic / perBatch);
    geometry.nStart = static_cast<uint32_t>(remainder / tiling_->mDim) * 16U;
    geometry.curN = MinU32(16U, tiling_->cin - geometry.nStart);
    geometry.uStart = remainder % tiling_->mDim * tiling_->baseM;
    const uint64_t j = (uint64_t(tiling_->wi) + tiling_->stepKb - 1U) / tiling_->stepKb;
    geometry.curJ = MinU32(tiling_->baseM, static_cast<uint32_t>(j - geometry.uStart));
    geometry.localA1W = tiling_->baseM + tiling_->stepKa - 1U;
}

__aicore__ inline DenseSegmentedOutputGeometry DenseSegmentedOutput(const PolyphaseWorkGeometry& geometry,
                                                                    uint32_t group) const
{
    DenseSegmentedOutputGeometry output;
    output.begin = group * tiling_->singleCoreGroup;
    output.width = MinU32(tiling_->singleCoreGroup, tiling_->stepKb - output.begin);
    output.width = MinU32(output.width, tiling_->wi - output.begin);
    const uint64_t first = geometry.uStart * tiling_->stepKb + output.begin;
    if (first >= tiling_->wi) {
        return output;
    }
    const uint64_t remaining = uint64_t(tiling_->wi) - first;
    if (remaining >= output.width) {
        output.fullRows = MinU32(geometry.curJ,
                                 static_cast<uint32_t>(1U + (remaining - output.width) / tiling_->stepKb));
    }
    if (output.fullRows < geometry.curJ && remaining > uint64_t(output.fullRows) * tiling_->stepKb) {
        output.tailWidth = MinU32(output.width,
                                  static_cast<uint32_t>(remaining - uint64_t(output.fullRows) * tiling_->stepKb));
    }
    return output;
}

__aicore__ inline DenseSegmentedPhaseRange DenseSegmentedRange(const PolyphaseWorkGeometry& geometry,
                                                               uint32_t phase) const
{
    DenseSegmentedPhaseRange range;
    const int64_t stride = tiling_->stepKb;
    range.delta = (int64_t(phase) + tiling_->padLeft) / stride;
    range.k0 = static_cast<uint32_t>((int64_t(phase) + tiling_->padLeft) % stride);
    if (phase >= tiling_->wi) {
        return range;
    }
    const int64_t rows = (int64_t(tiling_->wi) - 1 - phase) / stride + 1;
    if (int64_t(geometry.uStart) >= rows) {
        return range;
    }
    const int64_t live = MinU32(tiling_->baseM, static_cast<uint32_t>(rows - geometry.uStart));
    const int64_t first = int64_t(geometry.uStart) + range.delta - int64_t(tiling_->wo) + 1;
    const int64_t end = int64_t(geometry.uStart) + live + range.delta;
    const int64_t q = tiling_->wk / stride;
    range.first = first > 0 ? first : 0;
    range.end = end < q ? end : q;
    return range;
}

__aicore__ inline void DenseSegmentedLoadA1(const PolyphaseWorkGeometry& geometry, LocalTensor<T>& a1) const
{
    Convolution3DBackpropFunc::PolyphaseZeroL1(a1);
    const int64_t last = geometry.xStart + geometry.localA1W - 1;
    const int64_t first = geometry.xStart > 0 ? geometry.xStart : 0;
    const int64_t end = last < int64_t(tiling_->wo) - 1 ? last : int64_t(tiling_->wo) - 1;
    if (first <= end) {
        Dn2NzParams params;
        params.dnNum = 1;
        params.nValue = static_cast<uint16_t>(end - first + 1);
        params.dValue = tiling_->cout;
        params.srcDnMatrixStride = tiling_->wo;
        params.srcDValue = tiling_->wo;
        params.dstNzMatrixStride = geometry.localA1W * 16U;
        params.dstNzC0Stride = static_cast<uint16_t>(geometry.localA1W);
        params.dstNzNStride = 1;
        const uint64_t gm = uint64_t(geometry.batchIdx) * tiling_->cout * tiling_->wo + uint64_t(first);
        const uint32_t dst = static_cast<uint32_t>(first - geometry.xStart) * 16U;
        DataCopy(a1[dst], dedyGm_[gm], params);
    }
    PipeBarrier<PIPE_MTE2>();
}

__aicore__ inline bool DenseSegmentedBulkPackEligible(const PolyphaseWorkGeometry& geometry,
                                                      const DenseSegmentedPhaseRange& range, int64_t first,
                                                      uint32_t& liveTap) const
{
    if (range.end <= first) {
        return false;
    }
    const uint64_t span = static_cast<uint64_t>(range.end - first);
    const uint64_t cap = tiling_->stepKa;
    liveTap = static_cast<uint32_t>(span < cap ? span : cap);
    const uint64_t bytes = memoryLayout_.phaseB1Bytes;
    const uint64_t limit = 1ULL << 40U;
    const uint64_t stride = tiling_->stepKb;
    const uint64_t kernel = tiling_->wk;
    const uint64_t channelStride = uint64_t(tiling_->cin) * kernel;
    if (liveTap < 16U || 2U * bytes > 221184U || bytes / sizeof(T) > 65536U || stride >= limit || kernel >= limit ||
        channelStride >= limit) {
        return false;
    }
    const uint64_t sourceSpan = (uint64_t(tiling_->cout) - 1U) * channelStride +
                                (uint64_t(geometry.curN) - 1U) * kernel + (uint64_t(liveTap) - 1U) * stride + 1U;
    return sizeof(T) * sourceSpan <= limit;
}

__simd_vf__ inline static void DenseSegmentedReversePackVF(__ubuf__ bfloat16_t* raw, __ubuf__ bfloat16_t* nz,
                                                           uint32_t channels, uint32_t cap)
{
    Reg::RegTensor<uint32_t> lane, n, c0, product, index;
    Reg::RegTensor<uint16_t> packed, indices, zero;
    Reg::RegTensor<bfloat16_t> values;
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    auto all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    uint32_t count = 64U;
    auto half = Reg::UpdateMask<uint16_t>(count);
    Reg::Duplicate(zero, static_cast<uint16_t>(0), all16);
    for (uint32_t c1 = 0U; c1 < channels / 16U; ++c1) {
        for (uint32_t h = 0U; h < cap; ++h) {
            for (uint32_t offset = 0U; offset < 256U; offset += 64U) {
                Reg::Arange<int32_t>((Reg::RegTensor<int32_t>&)lane, static_cast<int32_t>(offset));
                Reg::ShiftRights(n, lane, static_cast<int16_t>(4), all);
                Reg::Muls(product, n, 16U, all);
                Reg::Sub(c0, lane, product, all);
                Reg::Muls(index, c0, 16U, all);
                Reg::Adds(index, index, c1 * 256U, all);
                Reg::Add(index, index, n, all);
                Reg::Muls(index, index, cap, all);
                Reg::Adds(index, index, cap - 1U - h, all);
                // The two-region UB guard proves index<=55295 before narrowing.
                // All inactive Gather indices explicitly address raw element zero.
                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(packed, index);
                Reg::Select(indices, packed, zero, half);
                Reg::Gather(values, raw, indices, half);
                Reg::StoreAlign(nz + (c1 * cap + h) * 256U + offset, values, half);
            }
        }
    }
}

__aicore__ inline void DenseSegmentedPackBBulk(const PolyphaseWorkGeometry& geometry,
                                               const DenseSegmentedPhaseRange& range, int64_t first, uint32_t bank,
                                               uint32_t liveTap) const
{
    const uint32_t cap = tiling_->stepKa;
    const uint32_t elements = static_cast<uint32_t>(memoryLayout_.phaseB1Bytes / sizeof(T));
    LocalTensor<T> nz(TPosition::VECIN, 0, elements);
    LocalTensor<T> raw(TPosition::VECIN, memoryLayout_.phaseB1Bytes, elements);
    Duplicate<T>(raw, static_cast<T>(0), elements);
    const event_t event = static_cast<event_t>(0);
    SetFlag<HardEvent::V_MTE2>(event);
    WaitFlag<HardEvent::V_MTE2>(event);
    NdDmaParams<T, 3> params;
    params.constantValue = static_cast<T>(0);
    params.loopInfo.loopSize[0] = liveTap;
    params.loopInfo.loopSrcStride[0] = tiling_->stepKb;
    params.loopInfo.loopDstStride[0] = 1U;
    params.loopInfo.loopSize[1] = geometry.curN;
    params.loopInfo.loopSrcStride[1] = tiling_->wk;
    params.loopInfo.loopDstStride[1] = cap;
    params.loopInfo.loopSize[2] = tiling_->cout;
    params.loopInfo.loopSrcStride[2] = uint64_t(tiling_->cin) * tiling_->wk;
    params.loopInfo.loopDstStride[2] = 16U * cap;
    const uint64_t gm = uint64_t(geometry.nStart) * tiling_->wk + range.k0 + uint64_t(first) * tiling_->stepKb;
    DataCopy<T, 3, POLYPHASE_NDDMA_CONFIG>(raw, filterGm_[gm], params);
    SetFlag<HardEvent::MTE2_V>(event);
    WaitFlag<HardEvent::MTE2_V>(event);
    DenseSegmentedReversePackVF(reinterpret_cast<__ubuf__ bfloat16_t*>(raw.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ bfloat16_t*>(nz.GetPhyAddr()), tiling_->singleCoreCout, cap);
    SetFlag<HardEvent::V_MTE3>(event);
    WaitFlag<HardEvent::V_MTE3>(event);
    LocalTensor<T> b1(TPosition::B1, memoryLayout_.a1Bytes + bank * memoryLayout_.phaseB1Bytes, elements);
    DataCopy(b1, nz, elements);
    SetFlag<HardEvent::MTE3_V>(event);
    WaitFlag<HardEvent::MTE3_V>(event);
}

__aicore__ inline void DenseSegmentedPackB(const PolyphaseWorkGeometry& geometry, const DenseSegmentedPhaseRange& range,
                                           int64_t first, uint32_t bank) const
{
    const uint32_t cap = tiling_->stepKa;
    uint32_t liveTap = 0U;
    if (DenseSegmentedBulkPackEligible(geometry, range, first, liveTap)) {
        DenseSegmentedPackBBulk(geometry, range, first, bank, liveTap);
        return;
    }
    const uint32_t elements = static_cast<uint32_t>(memoryLayout_.phaseB1Bytes / sizeof(T));
    LocalTensor<T> nz(TPosition::VECIN, 0, elements);
    Duplicate<T>(nz, static_cast<T>(0), elements);
    const event_t event = static_cast<event_t>(0);
    SetFlag<HardEvent::V_MTE2>(event);
    WaitFlag<HardEvent::V_MTE2>(event);
    const uint32_t full = tiling_->cout / 16U;
    const uint32_t tail = tiling_->cout % 16U;
    for (uint32_t h = 0U; h < cap; ++h) {
        const int64_t tap = first + cap - 1U - h;
        if (tap >= range.end) {
            continue;
        }
        const uint64_t k = range.k0 + uint64_t(tap) * tiling_->stepKb;
        const uint64_t gm = uint64_t(geometry.nStart) * tiling_->wk + k;
        NdDmaParams<T, 3> params;
        params.constantValue = static_cast<T>(0);
        params.loopInfo.loopSize[0] = 16U;
        params.loopInfo.loopSrcStride[0] = uint64_t(tiling_->cin) * tiling_->wk;
        params.loopInfo.loopDstStride[0] = 1U;
        params.loopInfo.loopSize[1] = geometry.curN;
        params.loopInfo.loopSrcStride[1] = tiling_->wk;
        params.loopInfo.loopDstStride[1] = 16U;
        params.loopInfo.loopSize[2] = full;
        params.loopInfo.loopSrcStride[2] = 16U * uint64_t(tiling_->cin) * tiling_->wk;
        params.loopInfo.loopDstStride[2] = cap * 256U;
        if (full != 0U) {
            DataCopy<T, 3, POLYPHASE_NDDMA_CONFIG>(nz[h * 256U], filterGm_[gm], params);
        }
        if (tail != 0U) {
            params.loopInfo.loopSize[0] = tail;
            params.loopInfo.loopSize[2] = 1U;
            DataCopy<T, 3, POLYPHASE_NDDMA_CONFIG>(
                nz[(full * cap + h) * 256U], filterGm_[gm + uint64_t(full) * 16U * tiling_->cin * tiling_->wk], params);
        }
    }
    SetFlag<HardEvent::MTE2_MTE3>(event);
    WaitFlag<HardEvent::MTE2_MTE3>(event);
    LocalTensor<T> b1(TPosition::B1, memoryLayout_.a1Bytes + bank * memoryLayout_.phaseB1Bytes, elements);
    DataCopy(b1, nz, elements);
    SetFlag<HardEvent::MTE3_V>(event);
    WaitFlag<HardEvent::MTE3_V>(event);
}

__aicore__ inline void DenseSegmentedLoadL0(const PolyphaseWorkGeometry& geometry, uint32_t channel,
                                            uint32_t curChannels, LocalTensor<T>& a1, LocalTensor<T>& b1,
                                            LocalTensor<T>& a2, LocalTensor<T>& b2) const
{
    LoadData3DParamsV2<T> a;
    a.filterH = 1;
    a.filterW = static_cast<uint8_t>(tiling_->stepKa);
    a.filterSizeH = false;
    a.filterSizeW = false;
    a.dilationFilterH = 1;
    a.dilationFilterW = 1;
    a.channelSize = static_cast<uint16_t>(tiling_->singleCoreCout);
    a.l1H = 1;
    a.l1W = static_cast<uint16_t>(geometry.localA1W);
    a.padList[0] = 0;
    a.padList[1] = 0;
    a.padList[2] = 0;
    a.padList[3] = 255;
    a.strideH = 1;
    a.strideW = 1;
    a.mStartPt = 0;
    a.mExtension = static_cast<uint16_t>(tiling_->baseM);
    a.kStartPt = static_cast<uint16_t>(channel * tiling_->stepKa);
    a.kExtension = static_cast<uint16_t>(curChannels * tiling_->stepKa);
    a.enTranspose = false;
    a.enSmallK = false;
    a.fMatrixCtrl = false;
    LoadDataRepeatParamWithStride repeat;
    repeat.repeatStride = 0;
    repeat.repeatTime = 1;
    repeat.repeatMode = 0;
    repeat.dstStride = static_cast<uint16_t>(tiling_->baseM / 16U);
    SetLoadDataRepeatWithStride(repeat);
    LoadDataWithStride(a2, a1, a);
    LoadData2DParamsV2 b;
    b.ifTranspose = false;
    b.srcStride = 1;
    b.mStep = 1;
    b.dstStride = 1;
    b.mStartPosition = 0;
    b.kStep = static_cast<uint16_t>(curChannels * tiling_->stepKa / 16U);
    b.kStartPosition = static_cast<uint16_t>(channel * tiling_->stepKa / 16U);
    LoadData(b2, b1, b);
}

__aicore__ inline void DenseSegmentedComputePhase(PolyphaseWorkGeometry geometry, const DenseSegmentedPhaseRange& range,
                                                  uint32_t phase, uint32_t outputBank, uint64_t& bOrdinal,
                                                  uint64_t& kOrdinal) const
{
    const uint32_t m = tiling_->baseM;
    const uint32_t cap = tiling_->stepKa;
    const uint32_t channelTile = tiling_->baseK / cap;
    const uint32_t a2Elements = m * tiling_->baseK;
    const uint32_t b2Elements = 16U * tiling_->baseK;
    LocalTensor<T> a1(TPosition::A1, 0, memoryLayout_.a1Bytes / sizeof(T));
    LocalTensor<float> c0(TPosition::CO1, 0, m * 16U);
    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    bool firstK = true;
    for (int64_t first = range.first; first < range.end; first += cap) {
        const uint32_t bBank = static_cast<uint32_t>(bOrdinal++ & 1U);
        geometry.xStart = int64_t(geometry.uStart) + range.delta - (first + cap - 1U);
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        DenseSegmentedLoadA1(geometry, a1);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bBank);
        LocalTensor<T> b1(TPosition::B1, memoryLayout_.a1Bytes + bBank * memoryLayout_.phaseB1Bytes,
                          memoryLayout_.phaseB1Bytes / sizeof(T));
        for (uint32_t channel = 0U; channel < tiling_->singleCoreCout; channel += channelTile) {
            const uint32_t cur = MinU32(channelTile, tiling_->singleCoreCout - channel);
            const uint32_t bank = static_cast<uint32_t>(kOrdinal++ & 1U);
            const event_t event = static_cast<event_t>(bank);
            WaitFlag<HardEvent::M_MTE1>(event);
            LocalTensor<T> a2(TPosition::A2, bank * a2Elements * sizeof(T), a2Elements);
            LocalTensor<T> b2(TPosition::B2, bank * b2Elements * sizeof(T), b2Elements);
            DenseSegmentedLoadL0(geometry, channel, cur, a1, b1, a2, b2);
            SetFlag<HardEvent::MTE1_M>(event);
            WaitFlag<HardEvent::MTE1_M>(event);
            MmadParams mm;
            mm.m = static_cast<uint16_t>(m);
            mm.n = 16U;
            mm.k = static_cast<uint16_t>(cur * cap);
            mm.cmatrixInitVal = firstK;
            mm.cmatrixSource = false;
            mm.isBias = false;
            Mmad(c0, a2, b2, mm);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(event);
            firstK = false;
        }
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bBank);
    }
    SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    LocalTensor<float> phaseOut(
        TPosition::VECIN, outputBank * memoryLayout_.outputBankPitchBytes + phase * 16U * m * sizeof(float), 16U * m);
    Convolution3DBackpropFunc::PolyphaseFixpipeToUb(phaseOut, c0, m, 16U, m, m, QuantMode_t::NoQuant);
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
}

__aicore__ inline void DenseSegmentedAic(uint64_t block) const
{
    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    SeedAicProtocol();
    uint64_t bOrdinal = 0U;
    uint64_t kOrdinal = 0U;
    const uint64_t rounds = DenseSegmentedRounds(block);
    for (uint64_t round = 0U, task = block; round < rounds; ++round, task += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        DenseSegmentedDecode(task, geometry);
        const auto output = DenseSegmentedOutput(geometry, static_cast<uint32_t>(task % tiling_->dDim));
        const uint32_t bank = static_cast<uint32_t>(round & 1U);
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(bank);
        for (uint32_t p = 0U; p < output.width; ++p) {
            const auto range = DenseSegmentedRange(geometry, output.begin + p);
            if (range.first < range.end) {
                DenseSegmentedComputePhase(geometry, range, p, bank, bOrdinal, kOrdinal);
            }
        }
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(bank);
    }
    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    DrainAicProtocol();
}

__aicore__ inline void DenseSegmentedAiv1(uint64_t block) const
{
    uint64_t ordinal = 0U;
    const uint64_t rounds = DenseSegmentedRounds(block);
    NdDmaDci();
    for (uint64_t round = 0U, task = block; round < rounds; ++round, task += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        DenseSegmentedDecode(task, geometry);
        const auto output = DenseSegmentedOutput(geometry, static_cast<uint32_t>(task % tiling_->dDim));
        for (uint32_t p = 0U; p < output.width; ++p) {
            const auto range = DenseSegmentedRange(geometry, output.begin + p);
            for (int64_t first = range.first; first < range.end; first += tiling_->stepKa) {
                const uint32_t bank = static_cast<uint32_t>(ordinal++ & 1U);
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                DenseSegmentedPackB(geometry, range, first, bank);
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            }
        }
    }
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
}

__simd_vf__ inline static void DenseSegmentedOutputIndex(__ubuf__ uint16_t* index, uint32_t m, uint32_t width)
{
    Reg::RegTensor<uint32_t> lane, u, phase, product, result, zero;
    Reg::RegTensor<uint16_t> packed;
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    uint32_t count = 64U;
    auto half = Reg::UpdateMask<uint16_t>(count);
    Reg::Duplicate(zero, 0U, all);
    for (uint32_t offset = 0U; offset < m * 16U; offset += 64U) {
        Reg::Arange<int32_t>((Reg::RegTensor<int32_t>&)lane, static_cast<int32_t>(offset));
        Reg::ShiftRights(u, lane, static_cast<int16_t>(4), all);
        Reg::Muls(product, u, 16U, all);
        Reg::Sub(phase, lane, product, all);
        Reg::Muls(result, phase, 16U * m, all);
        Reg::Add(result, result, u, all);
        Reg::MaskReg valid;
        Reg::Compares<uint32_t, CMPMODE::LT>(valid, phase, width, all);
        Reg::Select(result, result, zero, valid);
        // InitValid proves P<=8, M<=32: the complete phase/channel index is <=4095.
        // Padding lanes are index zero before the uint32 -> uint16 narrowing.
        Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(packed, result);
        Reg::StoreAlign(index + offset, packed, half);
    }
}

__simd_vf__ inline static void DenseSegmentedGather(__ubuf__ uint16_t* index, __ubuf__ bfloat16_t* source,
                                                    __ubuf__ bfloat16_t* destination, uint32_t channels, uint32_t m)
{
    Reg::RegTensor<uint16_t> indices;
    Reg::RegTensor<bfloat16_t> values;
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    for (uint32_t offset = 0U; offset < m * 16U; offset += 128U) {
        Reg::LoadAlign(indices, index + offset);
        for (uint32_t c = 0U; c < channels; ++c) {
            Reg::Gather(values, source + c * m, indices, all);
            Reg::StoreAlign(destination + c * m * 16U + offset, values, all);
        }
    }
}

__aicore__ inline void DenseSegmentedLoadBias(const PolyphaseWorkGeometry& geometry, uint32_t bank) const
{
    LocalTensor<float> bias(TPosition::VECIN, bank * memoryLayout_.outputBankPitchBytes + memoryLayout_.biasOffsetBytes,
                            16U);
    Duplicate<float>(bias, 0.0F, 16U);
    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(0));
    DataCopyExtParams copy;
    copy.blockCount = 1U;
    copy.blockLen = geometry.curN * sizeof(float);
    copy.srcStride = 0U;
    copy.dstStride = 0U;
    const uint8_t right = static_cast<uint8_t>((8U - geometry.curN % 8U) % 8U);
    DataCopyPadExtParams<float> pad{true, 0U, right, 0.0F};
    DataCopyPad<float>(bias, biasGm_[geometry.nStart], copy, pad);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
}

__aicore__ inline void DenseSegmentedStore(const PolyphaseWorkGeometry& geometry,
                                           const DenseSegmentedOutputGeometry& output, uint32_t bank) const
{
    if (output.fullRows == 0U && output.tailWidth == 0U) {
        return;
    }
    const uint32_t m = tiling_->baseM;
    const uint32_t phases = tiling_->singleCoreGroup;
    const uint32_t row = m * 16U;
    const uint32_t offset = bank * memoryLayout_.outputBankPitchBytes;
    LocalTensor<float> fp32(TPosition::VECIN, offset, phases * 16U * m);
    LocalTensor<T> bf16(TPosition::VECIN, offset + memoryLayout_.phaseBf16OffsetBytes, phases * 16U * m);
    LocalTensor<float> bias(TPosition::VECIN, offset + memoryLayout_.biasOffsetBytes, 16U);
    LocalTensor<T> dst(TPosition::VECIN, offset + memoryLayout_.outputOffsetBytes, 16U * row);
    LocalTensor<uint16_t> index(TPosition::VECIN, memoryLayout_.indexOffsetBytes, row);
    for (uint32_t p = 0U; p < phases; ++p) {
        const auto range = DenseSegmentedRange(geometry, output.begin + p);
        if (p >= output.width || range.first >= range.end) {
            Duplicate<float>(fp32[p * 16U * m], 0.0F, 16U * m);
        }
    }
    DenseSegmentedLoadBias(geometry, bank);
    PipeBarrier<PIPE_V>();
    Convolution3DBackpropFunc::PolyphaseAddBiasCast(
        reinterpret_cast<__ubuf__ float*>(fp32.GetPhyAddr()), reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr()),
        reinterpret_cast<__ubuf__ bfloat16_t*>(bf16.GetPhyAddr()), static_cast<uint16_t>(phases),
        static_cast<uint16_t>(geometry.curN), 16U, static_cast<uint16_t>(m));
    DenseSegmentedOutputIndex(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()), m, output.width);
    PipeBarrier<PIPE_V>();
    DenseSegmentedGather(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ bfloat16_t*>(bf16.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ bfloat16_t*>(dst.GetPhyAddr()), geometry.curN, m);
    SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
    for (uint32_t c = 0U; c < geometry.curN; ++c) {
        const uint64_t gm = (uint64_t(geometry.batchIdx) * tiling_->cin + geometry.nStart + c) * tiling_->wi +
                            geometry.uStart * tiling_->stepKb + output.begin;
        if (output.fullRows != 0U) {
            DataCopyExtParams copy;
            copy.blockCount = static_cast<uint16_t>(output.fullRows);
            copy.blockLen = output.width * sizeof(T);
            copy.srcStride = 0U;
            copy.dstStride = (tiling_->stepKb - output.width) * sizeof(T);
            DataCopyPad<T, PaddingMode::Normal>(yGm_[gm], dst[c * row], copy);
        }
        if (output.tailWidth != 0U) {
            DataCopyExtParams tail;
            tail.blockCount = 1U;
            tail.blockLen = output.tailWidth * sizeof(T);
            tail.srcStride = 0U;
            tail.dstStride = 0U;
            DataCopyPad<T, PaddingMode::Normal>(yGm_[gm + uint64_t(output.fullRows) * tiling_->stepKb],
                                                dst[c * row + output.fullRows * 16U], tail);
        }
    }
    SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
}

__aicore__ inline void DenseSegmentedAiv0(uint64_t block) const
{
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
    const uint64_t rounds = DenseSegmentedRounds(block);
    for (uint64_t round = 0U, task = block; round < rounds; ++round, task += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        DenseSegmentedDecode(task, geometry);
        const auto output = DenseSegmentedOutput(geometry, static_cast<uint32_t>(task % tiling_->dDim));
        const uint32_t bank = static_cast<uint32_t>(round & 1U);
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
        DenseSegmentedStore(geometry, output, bank);
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
    }
}

__aicore__ inline void ProcessDenseSegmented()
{
    DenseSegmentedPrepareMemory();
    const uint64_t block = GetAicBlockIdx();
    if (block >= tiling_->coreNum || DenseSegmentedRounds(block) == 0U) {
        return;
    }
    if ASCEND_IS_AIC_SCALAR {
        DenseSegmentedAic(block);
    }
    if ASCEND_IS_AIV_SCALAR {
        if (GetSubBlockIdx() == 0U) {
            DenseSegmentedAiv0(block);
        } else {
            DenseSegmentedAiv1(block);
        }
    }
}

#endif // CONV_BP_INPUT_SUB_FUNC_POLYPHASE_DENSE_SEGMENTED_H
