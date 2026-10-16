/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV_BP_INPUT_SUB_FUNC_POLYPHASE_DEPTHWISE_SEGMENTED_H
#define CONV_BP_INPUT_SUB_FUNC_POLYPHASE_DEPTHWISE_SEGMENTED_H

struct SegmentedPhaseRange {
    uint64_t first = 0U;
    uint64_t end = 0U;
    uint32_t k0 = 0U;
    int64_t inputShift = 0;
};

struct SegmentedOutputGeometry {
    uint64_t firstW;
    uint32_t validW;
    uint32_t phases;
    bool allZero;
};

struct SegmentedPhaseIterator {
    uint32_t current;
    uint32_t end;
    uint32_t next;
    uint32_t nextEnd;
};

__aicore__ inline SegmentedOutputGeometry SegmentedOutput(const PolyphaseWorkGeometry& geometry) const
{
    SegmentedOutputGeometry output;
    const uint64_t stride = tiling_->stepKb;
    output.firstW = geometry.uStart * stride;
    const uint64_t extent = stride * geometry.curJ;
    const uint64_t remaining = uint64_t(tiling_->wi) - output.firstW;
    // InitValid and Decode prove 0 < validW <= S*M <= 4096 before this narrowing.
    output.validW = static_cast<uint32_t>(extent < remaining ? extent : remaining);
    output.phases = MinU32(tiling_->stepKb, output.validW);
    const uint64_t left = output.firstW + uint64_t(tiling_->padLeft);
    const uint64_t right = left + output.validW - 1U;
    const uint64_t lastTap = uint64_t(tiling_->wk) - 1U;
    const uint64_t firstInput = left <= lastTap ? 0U : (left - lastTap + stride - 1U) / stride;
    const uint64_t lastInput = right / stride < uint64_t(tiling_->wo) - 1U ? right / stride :
                                                                             uint64_t(tiling_->wo) - 1U;
    output.allZero = firstInput > lastInput;
    return output;
}

__aicore__ inline SegmentedPhaseIterator SegmentedPhases(uint32_t phases) const
{
    const uint32_t stride = tiling_->stepKb;
    const uint32_t length = MinU32(tiling_->wk, stride);
    if (length == stride) {
        return {0U, phases, 0U, 0U};
    }
    const uint32_t residue = static_cast<uint32_t>(uint64_t(tiling_->padLeft) % stride);
    const uint32_t first = (stride - residue) % stride;
    const uint32_t end = first + length;
    if (end > stride) {
        return {0U, MinU32(end - stride, phases), MinU32(first, phases), phases};
    }
    return {MinU32(first, phases), MinU32(end, phases), 0U, 0U};
}

__aicore__ inline static bool SegmentedNextPhase(SegmentedPhaseIterator& iterator, uint32_t& phase)
{
    if (iterator.current >= iterator.end) {
        iterator.current = iterator.next;
        iterator.end = iterator.nextEnd;
        iterator.next = iterator.nextEnd;
    }
    if (iterator.current >= iterator.end) {
        return false;
    }
    phase = iterator.current++;
    return true;
}

__simd_vf__ inline static void SegmentedOutputIndex(__ubuf__ uint16_t* index, uint16_t m, uint16_t stride, uint16_t row)
{
    Reg::RegTensor<uint16_t> w, u, r, product, result, divisor, zero;
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::Duplicate(divisor, stride, all);
    Reg::Duplicate(zero, uint16_t(0), all);
    const uint16_t width = static_cast<uint16_t>(uint32_t(stride) * m);
    const uint16_t phasePitch = static_cast<uint16_t>(16U * m);
    for (uint32_t offset = 0U; offset < row; offset += 128U) {
        Reg::Arange<int16_t>((Reg::RegTensor<int16_t>&)w, static_cast<int16_t>(offset));
        Reg::MaskReg valid;
        Reg::Compares<uint16_t, CMPMODE::LT>(valid, w, width, all);
        Reg::Select(w, w, zero, valid);
        Reg::Div(u, w, divisor, all);
        Reg::Muls(product, u, stride, all);
        Reg::Sub(r, w, product, all);
        Reg::Muls(result, r, phasePitch, all);
        Reg::Add(result, result, u, all);
        Reg::StoreAlign(index + offset, result, all);
    }
}

__simd_vf__ inline static void SegmentedGatherOutput(__ubuf__ uint16_t* index, __ubuf__ bfloat16_t* src,
                                                     __ubuf__ bfloat16_t* dst, uint16_t channels, uint16_t m,
                                                     uint16_t row, uint16_t validW)
{
    Reg::RegTensor<uint16_t> indices, zeroIndex;
    Reg::RegTensor<bfloat16_t> values, zero;
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::Duplicate(zeroIndex, uint16_t(0), all);
    Reg::Duplicate(zero, bfloat16_t(0), all);
    for (uint16_t c = 0U; c < channels; ++c) {
        uint32_t remaining = validW;
        for (uint32_t offset = 0U; offset < row; offset += 128U) {
            auto valid = Reg::UpdateMask<bfloat16_t>(remaining);
            Reg::LoadAlign(indices, index + offset);
            // Inactive lanes also address initialized phase0; safety does not rely on masked no-access.
            Reg::Select(indices, indices, zeroIndex, valid);
            Reg::Gather(values, src + uint32_t(c) * m, indices, valid);
            Reg::Select(values, values, zero, valid);
            Reg::StoreAlign(dst + uint32_t(c) * row + offset, values, all);
        }
    }
}

__aicore__ inline void SegmentedClearZeroRuns(const PolyphaseWorkGeometry& geometry,
                                              const SegmentedOutputGeometry& output,
                                              const LocalTensor<T>& phaseOut) const
{
    const uint32_t plane = 16U * tiling_->baseM;
    uint32_t zeroStart = 0U;
    auto iterator = SegmentedPhases(output.phases);
    for (uint32_t phase; SegmentedNextPhase(iterator, phase);) {
        const SegmentedPhaseRange range = SegmentedRange(geometry, phase);
        if (range.end > range.first) {
            if (phase > zeroStart) {
                Duplicate<T>(phaseOut[zeroStart * plane], static_cast<T>(0), (phase - zeroStart) * plane);
            }
            zeroStart = phase + 1U;
        }
    }
    if (zeroStart < output.phases) {
        Duplicate<T>(phaseOut[zeroStart * plane], static_cast<T>(0), (output.phases - zeroStart) * plane);
    }
}

__aicore__ inline bool SegmentedProductFits(uint64_t left, uint32_t right, uint64_t limit) const
{
    // Keep the device overflow check in 32 x 32 bit products; a widened multiply
    // would require the unsupported scalar runtime helper __multi3.
    const uint64_t high = (left >> 32U) * right;
    const uint64_t low = (left & 0xffffffffU) * right;
    return high <= (limit >> 32U) && low <= limit - (high << 32U);
}

__aicore__ inline bool SegmentedInitValid() const
{
    const uint64_t m = tiling_->baseM;
    const uint64_t cap = tiling_->stepKa;
    const uint64_t stride = tiling_->stepKb;
    if (m < 16U || m > 256U || m % 16U != 0U || cap == 0U || cap > 64U || stride == 0U || stride > 63U ||
        tiling_->baseN != 16U || tiling_->baseK != 16U * cap || tiling_->singleCoreM != m ||
        tiling_->kValueSegment != 16U * cap || tiling_->kSegment != 1U || tiling_->kSegmentTail != 16U * cap ||
        tiling_->strideW != stride || tiling_->dilationW != 1U || tiling_->batch == 0U || tiling_->wo == 0U ||
        tiling_->wi == 0U || tiling_->wk == 0U || tiling_->cin == 0U || tiling_->cin != tiling_->cout ||
        tiling_->oriGroup != tiling_->cin || tiling_->padLeft < 0 || tiling_->padRight < 0) {
        return false;
    }
    const int64_t extent = (int64_t(tiling_->wo) - 1) * int64_t(stride) + tiling_->wk;
    if (tiling_->padLeft >= extent || tiling_->padRight >= extent - tiling_->padLeft ||
        extent - tiling_->padLeft - tiling_->padRight != tiling_->wi) {
        return false;
    }
    const uint64_t j = (uint64_t(tiling_->wi) + stride - 1U) / stride;
    const uint64_t mDim = (j + m - 1U) / m;
    const uint64_t nDim = (uint64_t(tiling_->cin) + 15U) / 16U;
    const uint64_t perBatch = mDim * nDim;
    const uint64_t nc = uint64_t(tiling_->batch) * tiling_->cin;
    if (tiling_->mDim != mDim || tiling_->nDim != nDim || perBatch == 0U ||
        !SegmentedProductFits(perBatch, tiling_->batch, UINT64_MAX) || tiling_->coreNum == 0U ||
        tiling_->coreNum > uint64_t(tiling_->batch) * perBatch ||
        !SegmentedProductFits(nc, tiling_->wo, uint64_t(INT64_MAX) / 2U) ||
        !SegmentedProductFits(nc, tiling_->wi, uint64_t(INT64_MAX) / 2U) ||
        !SegmentedProductFits(tiling_->cin, tiling_->wk, uint64_t(INT64_MAX) / 2U)) {
        return false;
    }
    const uint64_t row = PolyphaseAlignUp(stride * m, 128U);
    return stride * 16U * m <= 65536U && 2U * (32U * stride * m + 34U * row) <= 221184U &&
           1024U * cap + 256U <= 221184U;
}

__aicore__ inline void SegmentedPrepareMemory()
{
    const uint64_t m = tiling_->baseM;
    const uint64_t cap = tiling_->stepKa;
    const uint64_t row = PolyphaseAlignUp(uint64_t(tiling_->stepKb) * m, 128U);
    memoryLayout_.a1Bytes = 32U * (m + cap - 1U);
    memoryLayout_.phaseB1Bytes = 512U * cap;
    memoryLayout_.b1BankBytes = memoryLayout_.phaseB1Bytes;
    memoryLayout_.outputOffsetBytes = 32U * tiling_->stepKb * m;
    memoryLayout_.indexOffsetBytes = memoryLayout_.outputOffsetBytes + 32U * row;
    memoryLayout_.outputBankPitchBytes = memoryLayout_.indexOffsetBytes + 2U * row;
}

__aicore__ inline void SegmentedDecode(uint64_t task, PolyphaseWorkGeometry& geometry) const
{
    const uint64_t perBatch = uint64_t(tiling_->nDim) * tiling_->mDim;
    const uint64_t remainder = task % perBatch;
    geometry.batchIdx = static_cast<uint32_t>(task / perBatch);
    geometry.nStart = static_cast<uint32_t>(remainder / tiling_->mDim) * 16U;
    geometry.curN = MinU32(16U, tiling_->cin - geometry.nStart);
    geometry.uStart = remainder % tiling_->mDim * tiling_->baseM;
    const uint64_t j = (uint64_t(tiling_->wi) + tiling_->stepKb - 1U) / tiling_->stepKb;
    geometry.curJ = MinU32(tiling_->baseM, static_cast<uint32_t>(j - geometry.uStart));
    geometry.localA1W = tiling_->baseM + tiling_->stepKa - 1U;
}

__aicore__ inline SegmentedPhaseRange SegmentedRange(const PolyphaseWorkGeometry& geometry, uint32_t phase) const
{
    SegmentedPhaseRange range;
    const uint32_t stride = tiling_->stepKb;
    const uint64_t residue = phase + uint64_t(tiling_->padLeft) % stride;
    range.k0 = static_cast<uint32_t>(residue % stride);
    range.inputShift = int64_t(tiling_->padLeft) / stride + residue / stride;
    if (phase >= tiling_->wi || range.k0 >= tiling_->wk) {
        return range;
    }
    const uint64_t jr = 1U + (uint64_t(tiling_->wi) - 1U - phase) / stride;
    if (geometry.uStart >= jr) {
        return range;
    }
    const uint64_t mr = MinU32(tiling_->baseM, static_cast<uint32_t>(jr - geometry.uStart));
    const uint64_t q = 1U + (uint64_t(tiling_->wk) - 1U - range.k0) / stride;
    const int64_t lo = int64_t(geometry.uStart) + range.inputShift - (int64_t(tiling_->wo) - 1);
    const int64_t hi = int64_t(geometry.uStart + mr) + range.inputShift;
    range.first = lo > 0 ? static_cast<uint64_t>(lo) : 0U;
    range.end = uint64_t(hi) < q ? uint64_t(hi) : q;
    return range;
}

__aicore__ inline void SegmentedPackFilter(const PolyphaseWorkGeometry& geometry, const SegmentedPhaseRange& range,
                                           uint64_t first, uint32_t length, uint32_t bank) const
{
    const uint32_t elements = 256U * tiling_->stepKa;
    const uint32_t bytes = elements * sizeof(T);
    LocalTensor<T> raw(TPosition::VECIN, 0, elements);
    LocalTensor<T> nz(TPosition::VECIN, bytes, elements);
    LocalTensor<uint16_t> index(TPosition::VECIN, 2U * bytes, POLYPHASE_VECTOR_BF16);
    Duplicate<T>(raw, static_cast<T>(0), elements);
    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(0));
    NdDmaParams<T, 2> params;
    params.loopInfo.loopSize[0] = length;
    params.loopInfo.loopSrcStride[0] = tiling_->stepKb;
    params.loopInfo.loopDstStride[0] = 1U;
    params.loopInfo.loopSize[1] = geometry.curN;
    params.loopInfo.loopSrcStride[1] = tiling_->wk;
    params.loopInfo.loopDstStride[1] = 17U * tiling_->stepKa;
    const uint64_t offset = uint64_t(geometry.nStart) * tiling_->wk + range.k0 + first * tiling_->stepKb;
    DataCopy<T, 2, POLYPHASE_NDDMA_CONFIG>(raw, filterGm_[offset], params);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(0));
    // The protected VF reverses capacity, so the short final segment occupies h in [cap-length, cap).
    Convolution3DBackpropFunc::PolyphaseFilterDn2Nz(
        reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()), reinterpret_cast<__ubuf__ T*>(raw.GetPhyAddr()),
        reinterpret_cast<__ubuf__ T*>(nz.GetPhyAddr()), 1U, static_cast<uint16_t>(tiling_->stepKa),
        static_cast<uint16_t>(tiling_->baseK));
    SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
    LocalTensor<T> b1(TPosition::B1, GetB1OffsetBytes() + bank * bytes, elements);
    DataCopy(b1, nz, elements);
    SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
}

__aicore__ inline void SegmentedComputePhase(PolyphaseWorkGeometry geometry, const SegmentedPhaseRange& range,
                                             uint32_t phase, uint32_t outputBank, uint64_t& ordinal) const
{
    if (range.end <= range.first) {
        return;
    }
    const uint32_t m = tiling_->baseM;
    const uint32_t cap = tiling_->stepKa;
    const uint32_t a2Elements = m * tiling_->baseK;
    const uint32_t b2Elements = 16U * tiling_->baseK;
    LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
    LocalTensor<L0cT> c0(TPosition::CO1, 0, m * 16U);
    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    for (uint64_t first = range.first; first < range.end; first += cap) {
        const uint32_t bank = static_cast<uint32_t>(ordinal++ & 1U);
        const event_t event = static_cast<event_t>(bank);
        geometry.xStart = int64_t(geometry.uStart) + range.inputShift - int64_t(first + cap - 1U);
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        LoadA1(geometry, a1);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bank);
        WaitFlag<HardEvent::M_MTE1>(event);
        LocalTensor<T> a2(TPosition::A2, bank * a2Elements * sizeof(T), a2Elements);
        LocalTensor<T> b2(TPosition::B2, bank * b2Elements * sizeof(T), b2Elements);
        LocalTensor<T> b1(TPosition::B1, GetB1OffsetBytes() + bank * memoryLayout_.phaseB1Bytes, GetPhaseB1Elements());
        LoadA1ToA2<false>(geometry, 0U, m, 0U, tiling_->baseK, 0U, a1, a2);
        LoadB1ToB2<false>(0U, tiling_->baseK, geometry.curN, 0U, b1, b2);
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bank);
        SetFlag<HardEvent::MTE1_M>(event);
        WaitFlag<HardEvent::MTE1_M>(event);
        MmadParams mm;
        mm.m = static_cast<uint16_t>(m);
        mm.n = 16U;
        mm.k = static_cast<uint16_t>(tiling_->baseK);
        mm.cmatrixInitVal = first == range.first;
        mm.cmatrixSource = false;
        mm.isBias = false;
        Mmad(c0, a2, b2, mm);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(event);
    }
    SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    LocalTensor<T> phaseOut(TPosition::VECIN,
                            outputBank * memoryLayout_.outputBankPitchBytes + phase * 16U * m * sizeof(T), 16U * m);
    Convolution3DBackpropFunc::PolyphaseFixpipeToUb(phaseOut, c0, m, 16U, m, m, QuantMode_t::F322BF16);
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
}

__aicore__ inline void SegmentedAic(uint64_t block) const
{
    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    SeedAicProtocol();
    uint64_t ordinal = 0U;
    const uint64_t rounds = GetRounds(block);
    for (uint64_t round = 0U, task = block; round < rounds; ++round, task += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        SegmentedDecode(task, geometry);
        const uint32_t bank = static_cast<uint32_t>(round & 1U);
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(bank);
        const auto output = SegmentedOutput(geometry);
        if (!output.allZero) {
            auto iterator = SegmentedPhases(output.phases);
            for (uint32_t phase; SegmentedNextPhase(iterator, phase);) {
                const SegmentedPhaseRange range = SegmentedRange(geometry, phase);
                if (range.end > range.first) {
                    SegmentedComputePhase(geometry, range, phase, bank, ordinal);
                }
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

__aicore__ inline void SegmentedAiv1(uint64_t block) const
{
    LocalTensor<uint16_t> index(TPosition::VECIN, 2U * memoryLayout_.phaseB1Bytes, POLYPHASE_VECTOR_BF16);
    bool initialized = false;
    uint64_t ordinal = 0U;
    const uint64_t rounds = GetRounds(block);
    for (uint64_t round = 0U, task = block; round < rounds; ++round, task += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        SegmentedDecode(task, geometry);
        const auto output = SegmentedOutput(geometry);
        if (output.allZero) {
            continue;
        }
        auto iterator = SegmentedPhases(output.phases);
        for (uint32_t phase; SegmentedNextPhase(iterator, phase);) {
            const SegmentedPhaseRange range = SegmentedRange(geometry, phase);
            for (uint64_t first = range.first; first < range.end; first += tiling_->stepKa) {
                const uint32_t bank = static_cast<uint32_t>(ordinal++ & 1U);
                const uint32_t length = MinU32(tiling_->stepKa, static_cast<uint32_t>(range.end - first));
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                if (!initialized) {
                    SetFilterGatherIndex(index, tiling_->stepKa, tiling_->baseK);
                    NdDmaDci();
                    initialized = true;
                }
                SegmentedPackFilter(geometry, range, first, length, bank);
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            }
        }
    }
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
}

__aicore__ inline void SegmentedStore(const PolyphaseWorkGeometry& geometry, const SegmentedOutputGeometry& output,
                                      uint32_t bank) const
{
    const uint32_t m = tiling_->baseM;
    const uint32_t stride = tiling_->stepKb;
    const uint32_t row = static_cast<uint32_t>(PolyphaseAlignUp(stride * m, 128U));
    const uint32_t offset = bank * memoryLayout_.outputBankPitchBytes;
    LocalTensor<T> phaseOut(TPosition::VECIN, offset, stride * 16U * m);
    LocalTensor<T> dst(TPosition::VECIN, offset + memoryLayout_.outputOffsetBytes, 16U * row);
    LocalTensor<uint16_t> index(TPosition::VECIN, memoryLayout_.indexOffsetBytes, row);
    const uint32_t rowPitch = static_cast<uint32_t>(PolyphaseAlignUp(output.validW, 128U));
    if (output.allZero) {
        // One immutable aligned row serves every real channel; no phase or index is read.
        Duplicate<T>(dst, static_cast<T>(0), static_cast<uint32_t>(PolyphaseAlignUp(output.validW, 16U)));
    } else {
        // Output-ready makes all Fixpipe writes visible before empty phase runs are initialized.
        SegmentedClearZeroRuns(geometry, output, phaseOut);
        PipeBarrier<PIPE_V>();
        SegmentedGatherOutput(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ bfloat16_t*>(phaseOut.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ bfloat16_t*>(dst.GetPhyAddr()),
                              static_cast<uint16_t>(geometry.curN), static_cast<uint16_t>(m),
                              static_cast<uint16_t>(rowPitch), static_cast<uint16_t>(output.validW));
    }
    SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
    DataCopyExtParams copy;
    copy.blockCount = 1U;
    copy.blockLen = output.validW * sizeof(T);
    copy.srcStride = 0U;
    copy.dstStride = 0U;
    for (uint32_t c = 0U; c < geometry.curN; ++c) {
        const uint64_t gm = (uint64_t(geometry.batchIdx) * tiling_->cin + geometry.nStart + c) * tiling_->wi +
                            output.firstW;
        DataCopyPad<T>(yGm_[gm], dst[output.allZero ? 0U : c * rowPitch], copy);
    }
    SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
}

__aicore__ inline void SegmentedAiv0(uint64_t block) const
{
    const uint32_t m = tiling_->baseM;
    const uint32_t stride = tiling_->stepKb;
    const uint32_t row = static_cast<uint32_t>(PolyphaseAlignUp(stride * m, 128U));
    LocalTensor<uint16_t> index(TPosition::VECIN, memoryLayout_.indexOffsetBytes, row);
    bool initialized = false;
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
    const uint64_t rounds = GetRounds(block);
    for (uint64_t round = 0U, task = block; round < rounds; ++round, task += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        SegmentedDecode(task, geometry);
        const uint32_t bank = static_cast<uint32_t>(round & 1U);
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
        const auto output = SegmentedOutput(geometry);
        if (!output.allZero && !initialized) {
            SegmentedOutputIndex(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()), static_cast<uint16_t>(m),
                                 static_cast<uint16_t>(stride), static_cast<uint16_t>(row));
            PipeBarrier<PIPE_V>();
            initialized = true;
        }
        SegmentedStore(geometry, output, bank);
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
    }
}

__aicore__ inline void ProcessSegmentedDepthwise()
{
    SegmentedPrepareMemory();
    const uint64_t block = GetAicBlockIdx();
    if (block >= tiling_->coreNum || GetRounds(block) == 0U) {
        return;
    }
    if ASCEND_IS_AIC_SCALAR {
        SegmentedAic(block);
    }
    if ASCEND_IS_AIV_SCALAR {
        if (GetSubBlockIdx() == 0U) {
            SegmentedAiv0(block);
        } else {
            SegmentedAiv1(block);
        }
    }
}

// The original segmented implementation above remains the exact 0x20 path.
// These helpers are used only by the separately validated 0x60 phase-parallel path.
struct SegmentedParallelOutputGeometry {
    uint32_t begin;
    uint32_t end;
    uint32_t width;
    uint32_t phases;
    uint32_t fullRows;
    uint32_t tailWidth;
    bool allZero;
};

struct SegmentedParallelA1Cache {
    bool valid = false;
    int64_t xStart = 0;
};

__aicore__ inline uint32_t SegmentedParallelBoundary(uint32_t group) const
{
    const uint32_t stride = tiling_->stepKb;
    const uint32_t groups = tiling_->dDim;
    if (group == 0U) {
        return 0U;
    }
    if (group == groups) {
        return stride;
    }
    const uint32_t active = MinU32(tiling_->wk, stride);
    const uint32_t ordinal = (group * active + groups - 1U) / groups;
    if (active == stride) {
        return ordinal;
    }
    const uint32_t first = (stride - uint64_t(tiling_->padLeft) % stride) % stride;
    const uint32_t wrapped = first + active > stride ? first + active - stride : 0U;
    return ordinal < wrapped ? ordinal : first + ordinal - wrapped;
}

__aicore__ inline bool SegmentedParallelInitValid() const
{
    const uint64_t m = tiling_->baseM;
    const uint64_t cap = tiling_->stepKa;
    const uint64_t stride = tiling_->stepKb;
    const uint32_t groups = tiling_->dDim;
    if (m < 16U || m > 256U || m % 16U != 0U || cap == 0U || cap > 64U || stride == 0U || stride > 63U ||
        tiling_->baseN != 16U || tiling_->baseK != 16U * cap || tiling_->singleCoreM != m ||
        tiling_->kValueSegment != 16U * cap || tiling_->kSegment != 1U || tiling_->kSegmentTail != 16U * cap ||
        tiling_->strideW != stride || tiling_->dilationW != 1U || tiling_->batch == 0U || tiling_->wo == 0U ||
        tiling_->wi <= stride || tiling_->wk == 0U || tiling_->cin == 0U || tiling_->cin != tiling_->cout ||
        tiling_->oriGroup != tiling_->cin || tiling_->padLeft < 0 || tiling_->padRight < 0 ||
        MinU32(tiling_->wk, stride) < 8U || groups < 2U || groups > MinU32(tiling_->wk, stride)) {
        return false;
    }
    const int64_t extent = (int64_t(tiling_->wo) - 1) * int64_t(stride) + tiling_->wk;
    if (tiling_->padLeft >= extent || tiling_->padRight >= extent - tiling_->padLeft ||
        extent - tiling_->padLeft - tiling_->padRight != tiling_->wi) {
        return false;
    }
    const uint64_t j = (uint64_t(tiling_->wi) + stride - 1U) / stride;
    const uint64_t mDim = (j + m - 1U) / m;
    const uint64_t nDim = (uint64_t(tiling_->cin) + 15U) / 16U;
    const uint64_t perBatch = mDim * nDim;
    const uint64_t nc = uint64_t(tiling_->batch) * tiling_->cin;
    if (tiling_->mDim != mDim || tiling_->nDim != nDim || perBatch == 0U ||
        !SegmentedProductFits(perBatch, tiling_->batch, UINT32_MAX / groups) ||
        tiling_->coreNum != perBatch * tiling_->batch * groups ||
        !SegmentedProductFits(nc, tiling_->wo, uint64_t(INT64_MAX) / 2U) ||
        !SegmentedProductFits(nc, tiling_->wi, uint64_t(INT64_MAX) / 2U) ||
        !SegmentedProductFits(tiling_->cin, tiling_->wk, uint64_t(INT64_MAX) / 2U)) {
        return false;
    }
    uint32_t maxWidth = 0U;
    uint32_t begin = 0U;
    for (uint32_t group = 0U; group < groups; ++group) {
        const uint32_t end = SegmentedParallelBoundary(group + 1U);
        if (end <= begin || end > stride) {
            return false;
        }
        maxWidth = maxWidth < end - begin ? end - begin : maxWidth;
        begin = end;
    }
    const uint64_t oldRow = PolyphaseAlignUp(stride * m, 128U);
    const uint64_t q = PolyphaseAlignUp(maxWidth, 16U);
    const uint64_t row = PolyphaseAlignUp(m * q, 128U);
    return tiling_->singleCoreGroup == maxWidth && begin == stride && stride * 16U * m <= 65536U &&
           2U * (32U * stride * m + 34U * oldRow) <= 221184U && 1024U * cap + 256U <= 221184U &&
           maxWidth * 16U * m <= 65536U && 2U * (32U * maxWidth * m + 34U * row) <= 221184U;
}

__aicore__ inline void SegmentedParallelPrepareMemory()
{
    const uint64_t m = tiling_->baseM;
    const uint64_t cap = tiling_->stepKa;
    const uint64_t width = tiling_->singleCoreGroup;
    const uint64_t row = PolyphaseAlignUp(m * PolyphaseAlignUp(width, 16U), 128U);
    memoryLayout_.a1Bytes = 32U * (m + cap - 1U);
    memoryLayout_.phaseB1Bytes = 512U * cap;
    memoryLayout_.b1BankBytes = memoryLayout_.phaseB1Bytes;
    memoryLayout_.outputOffsetBytes = 32U * width * m;
    memoryLayout_.indexOffsetBytes = memoryLayout_.outputOffsetBytes + 32U * row;
    memoryLayout_.outputBankPitchBytes = memoryLayout_.indexOffsetBytes + 2U * row;
}

__aicore__ inline uint64_t SegmentedParallelRounds(uint64_t block) const
{
    const uint64_t tasks = uint64_t(tiling_->batch) * tiling_->mDim * tiling_->nDim * tiling_->dDim;
    return block >= tasks ? 0U : 1U + (tasks - 1U - block) / tiling_->coreNum;
}

__aicore__ inline SegmentedPhaseIterator SegmentedParallelPhases(const SegmentedParallelOutputGeometry& output) const
{
    auto iterator = SegmentedPhases(output.phases);
    iterator.current = iterator.current < output.begin ? output.begin : iterator.current;
    iterator.end = MinU32(iterator.end, output.end);
    iterator.next = iterator.next < output.begin ? output.begin : iterator.next;
    iterator.nextEnd = MinU32(iterator.nextEnd, output.end);
    return iterator;
}

__aicore__ inline SegmentedParallelOutputGeometry SegmentedParallelOutput(const PolyphaseWorkGeometry& geometry,
                                                                          uint32_t group) const
{
    SegmentedParallelOutputGeometry output;
    output.begin = SegmentedParallelBoundary(group);
    output.end = SegmentedParallelBoundary(group + 1U);
    output.width = output.end - output.begin;
    const uint64_t firstRow = geometry.uStart * tiling_->stepKb;
    output.phases = MinU32(output.end, static_cast<uint32_t>(uint64_t(tiling_->wi) - firstRow));
    output.fullRows = 0U;
    output.tailWidth = 0U;
    output.allZero = true;
    const uint64_t first = firstRow + output.begin;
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
    auto iterator = SegmentedParallelPhases(output);
    for (uint32_t phase; SegmentedNextPhase(iterator, phase);) {
        const auto range = SegmentedRange(geometry, phase);
        if (range.end > range.first) {
            output.allZero = false;
            break;
        }
    }
    return output;
}

__simd_vf__ inline static void SegmentedParallelOutputIndex(__ubuf__ uint16_t* index, uint16_t m, uint16_t q,
                                                            uint16_t width, uint16_t row)
{
    Reg::RegTensor<uint16_t> lane, u, v, product, result, divisor, zero;
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::Duplicate(divisor, q, all);
    Reg::Duplicate(zero, uint16_t(0), all);
    // InitValid proves row<=16384, 16*m<=4096, and width*16*m<=65536.
    // Clamp padded v before multiplication, so every intermediate fits uint16.
    const uint16_t phasePitch = static_cast<uint16_t>(16U * uint32_t(m));
    for (uint32_t offset = 0U; offset < row; offset += 128U) {
        Reg::Arange<int16_t>((Reg::RegTensor<int16_t>&)lane, static_cast<int16_t>(offset));
        Reg::Div(u, lane, divisor, all);
        Reg::Muls(product, u, q, all);
        Reg::Sub(v, lane, product, all);
        Reg::MaskReg valid;
        Reg::Compares<uint16_t, CMPMODE::LT>(valid, v, width, all);
        Reg::Select(v, v, zero, valid);
        Reg::Muls(result, v, phasePitch, all);
        Reg::Add(result, result, u, all);
        Reg::StoreAlign(index + offset, result, all);
    }
}

__simd_vf__ inline static void SegmentedParallelGatherOutput(__ubuf__ uint16_t* index, __ubuf__ bfloat16_t* src,
                                                             __ubuf__ bfloat16_t* dst, uint16_t channels, uint16_t m,
                                                             uint16_t q, uint16_t row, uint16_t curJ, uint16_t width,
                                                             uint16_t stride, uint16_t validSpan)
{
    Reg::RegTensor<uint16_t> lane, u, v, product, globalOffset, divisor, indices, zeroIndex;
    Reg::RegTensor<bfloat16_t> values, zero;
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::Duplicate(divisor, q, all);
    Reg::Duplicate(zeroIndex, uint16_t(0), all);
    Reg::Duplicate(zero, bfloat16_t(0), all);
    for (uint32_t offset = 0U; offset < row; offset += 128U) {
        Reg::Arange<int16_t>((Reg::RegTensor<int16_t>&)lane, static_cast<int16_t>(offset));
        Reg::Div(u, lane, divisor, all);
        Reg::Muls(product, u, q, all);
        Reg::Sub(v, lane, product, all);
        Reg::Muls(globalOffset, u, stride, all);
        Reg::Add(globalOffset, globalOffset, v, all);
        Reg::MaskReg validU, validV, validW, valid;
        Reg::Compares<uint16_t, CMPMODE::LT>(validU, u, curJ, all);
        Reg::Compares<uint16_t, CMPMODE::LT>(validV, v, width, all);
        Reg::Compares<uint16_t, CMPMODE::LT>(validW, globalOffset, validSpan, all);
        Reg::And(valid, validU, validV, all);
        Reg::And(valid, valid, validW, all);
        Reg::LoadAlign(indices, index + offset);
        // Even inactive lanes address initialized phase0, never padded phase storage.
        Reg::Select(indices, indices, zeroIndex, valid);
        for (uint16_t c = 0U; c < channels; ++c) {
            Reg::Gather(values, src + uint32_t(c) * m, indices, valid);
            Reg::Select(values, values, zero, valid);
            Reg::StoreAlign(dst + uint32_t(c) * row + offset, values, all);
        }
    }
}

__aicore__ inline void SegmentedParallelClearZeroRuns(const PolyphaseWorkGeometry& geometry,
                                                      const SegmentedParallelOutputGeometry& output,
                                                      const LocalTensor<T>& phaseOut) const
{
    const uint32_t plane = 16U * tiling_->baseM;
    uint32_t zeroStart = output.begin;
    auto iterator = SegmentedParallelPhases(output);
    for (uint32_t phase; SegmentedNextPhase(iterator, phase);) {
        const auto range = SegmentedRange(geometry, phase);
        if (range.end > range.first) {
            if (phase > zeroStart) {
                Duplicate<T>(phaseOut[(zeroStart - output.begin) * plane], static_cast<T>(0),
                             (phase - zeroStart) * plane);
            }
            zeroStart = phase + 1U;
        }
    }
    if (zeroStart < output.end) {
        Duplicate<T>(phaseOut[(zeroStart - output.begin) * plane], static_cast<T>(0), (output.end - zeroStart) * plane);
    }
}

__aicore__ inline void SegmentedParallelComputePhase(PolyphaseWorkGeometry geometry, const SegmentedPhaseRange& range,
                                                     uint32_t localPhase, uint32_t outputBank, uint64_t& ordinal,
                                                     SegmentedParallelA1Cache& cache) const
{
    if (range.end <= range.first) {
        return;
    }
    const uint32_t m = tiling_->baseM;
    const uint32_t cap = tiling_->stepKa;
    const uint32_t a2Elements = m * tiling_->baseK;
    const uint32_t b2Elements = 16U * tiling_->baseK;
    LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
    LocalTensor<L0cT> c0(TPosition::CO1, 0, m * 16U);
    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    for (uint64_t first = range.first; first < range.end; first += cap) {
        const uint32_t bank = static_cast<uint32_t>(ordinal++ & 1U);
        const event_t event = static_cast<event_t>(bank);
        geometry.xStart = int64_t(geometry.uStart) + range.inputShift - int64_t(first + cap - 1U);
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        if (!cache.valid || cache.xStart != geometry.xStart) {
            LoadA1(geometry, a1);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            cache.xStart = geometry.xStart;
            cache.valid = true;
        }
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bank);
        WaitFlag<HardEvent::M_MTE1>(event);
        LocalTensor<T> a2(TPosition::A2, bank * a2Elements * sizeof(T), a2Elements);
        LocalTensor<T> b2(TPosition::B2, bank * b2Elements * sizeof(T), b2Elements);
        LocalTensor<T> b1(TPosition::B1, GetB1OffsetBytes() + bank * memoryLayout_.phaseB1Bytes, GetPhaseB1Elements());
        LoadA1ToA2<false>(geometry, 0U, m, 0U, tiling_->baseK, 0U, a1, a2);
        LoadB1ToB2<false>(0U, tiling_->baseK, geometry.curN, 0U, b1, b2);
        // Cache hits still consume and return A1 ownership for every real segment.
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_FLAG_ID_MAX + bank);
        SetFlag<HardEvent::MTE1_M>(event);
        WaitFlag<HardEvent::MTE1_M>(event);
        MmadParams mm;
        mm.m = static_cast<uint16_t>(m);
        mm.n = 16U;
        mm.k = static_cast<uint16_t>(tiling_->baseK);
        mm.cmatrixInitVal = first == range.first;
        mm.cmatrixSource = false;
        mm.isBias = false;
        Mmad(c0, a2, b2, mm);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(event);
    }
    SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    LocalTensor<T> phaseOut(
        TPosition::VECIN, outputBank * memoryLayout_.outputBankPitchBytes + localPhase * 16U * m * sizeof(T), 16U * m);
    Convolution3DBackpropFunc::PolyphaseFixpipeToUb(phaseOut, c0, m, 16U, m, m, QuantMode_t::F322BF16);
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
}

__aicore__ inline void SegmentedParallelAic(uint64_t block) const
{
    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    SeedAicProtocol();
    uint64_t ordinal = 0U;
    const uint64_t rounds = SegmentedParallelRounds(block);
    for (uint64_t round = 0U, task = block; round < rounds; ++round, task += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        SegmentedDecode(task / tiling_->dDim, geometry);
        const uint32_t bank = static_cast<uint32_t>(round & 1U);
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(bank);
        const auto output = SegmentedParallelOutput(geometry, static_cast<uint32_t>(task % tiling_->dDim));
        // The remaining cache identity is constant only within this output task.
        SegmentedParallelA1Cache cache;
        if (!output.allZero) {
            auto iterator = SegmentedParallelPhases(output);
            for (uint32_t phase; SegmentedNextPhase(iterator, phase);) {
                const auto range = SegmentedRange(geometry, phase);
                if (range.end > range.first) {
                    SegmentedParallelComputePhase(geometry, range, phase - output.begin, bank, ordinal, cache);
                }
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

__aicore__ inline void SegmentedParallelAiv1(uint64_t block) const
{
    LocalTensor<uint16_t> index(TPosition::VECIN, 2U * memoryLayout_.phaseB1Bytes, POLYPHASE_VECTOR_BF16);
    bool initialized = false;
    uint64_t ordinal = 0U;
    const uint64_t rounds = SegmentedParallelRounds(block);
    for (uint64_t round = 0U, task = block; round < rounds; ++round, task += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        SegmentedDecode(task / tiling_->dDim, geometry);
        const auto output = SegmentedParallelOutput(geometry, static_cast<uint32_t>(task % tiling_->dDim));
        if (output.allZero) {
            continue;
        }
        auto iterator = SegmentedParallelPhases(output);
        for (uint32_t phase; SegmentedNextPhase(iterator, phase);) {
            const auto range = SegmentedRange(geometry, phase);
            for (uint64_t first = range.first; first < range.end; first += tiling_->stepKa) {
                const uint32_t bank = static_cast<uint32_t>(ordinal++ & 1U);
                const uint32_t length = MinU32(tiling_->stepKa, static_cast<uint32_t>(range.end - first));
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                if (!initialized) {
                    SetFilterGatherIndex(index, tiling_->stepKa, tiling_->baseK);
                    NdDmaDci();
                    initialized = true;
                }
                SegmentedPackFilter(geometry, range, first, length, bank);
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            }
        }
    }
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
}

__aicore__ inline void SegmentedParallelStore(const PolyphaseWorkGeometry& geometry,
                                              const SegmentedParallelOutputGeometry& output, uint32_t bank) const
{
    if (output.fullRows == 0U && output.tailWidth == 0U) {
        return;
    }
    const uint32_t m = tiling_->baseM;
    const uint32_t stride = tiling_->stepKb;
    const uint32_t q = static_cast<uint32_t>(PolyphaseAlignUp(tiling_->singleCoreGroup, 16U));
    const uint32_t row = static_cast<uint32_t>(PolyphaseAlignUp(m * q, 128U));
    const uint32_t offset = bank * memoryLayout_.outputBankPitchBytes;
    LocalTensor<T> phaseOut(TPosition::VECIN, offset, tiling_->singleCoreGroup * 16U * m);
    LocalTensor<T> dst(TPosition::VECIN, offset + memoryLayout_.outputOffsetBytes, 16U * row);
    LocalTensor<uint16_t> index(TPosition::VECIN, memoryLayout_.indexOffsetBytes, row);
    if (output.allZero) {
        // Reuse one immutable zero row sequence for each real channel; no Gather.
        Duplicate<T>(dst, static_cast<T>(0), row);
    } else {
        SegmentedParallelClearZeroRuns(geometry, output, phaseOut);
        PipeBarrier<PIPE_V>();
        const uint64_t first = geometry.uStart * stride + output.begin;
        const uint32_t validSpan = MinU32(geometry.curJ * stride, static_cast<uint32_t>(uint64_t(tiling_->wi) - first));
        SegmentedParallelGatherOutput(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ bfloat16_t*>(phaseOut.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ bfloat16_t*>(dst.GetPhyAddr()),
                                      static_cast<uint16_t>(geometry.curN), static_cast<uint16_t>(m),
                                      static_cast<uint16_t>(q), static_cast<uint16_t>(row),
                                      static_cast<uint16_t>(geometry.curJ), static_cast<uint16_t>(output.width),
                                      static_cast<uint16_t>(stride), static_cast<uint16_t>(validSpan));
    }
    SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
    WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(0));
    for (uint32_t c = 0U; c < geometry.curN; ++c) {
        const uint64_t gm = (uint64_t(geometry.batchIdx) * tiling_->cin + geometry.nStart + c) * tiling_->wi +
                            geometry.uStart * stride + output.begin;
        const uint32_t ub = output.allZero ? 0U : c * row;
        if (output.fullRows != 0U) {
            DataCopyExtParams copy;
            copy.blockCount = static_cast<uint16_t>(output.fullRows);
            copy.blockLen = output.width * sizeof(T);
            copy.srcStride = (q - static_cast<uint32_t>(PolyphaseAlignUp(output.width, 16U))) / 16U;
            copy.dstStride = (stride - output.width) * sizeof(T);
            DataCopyPad<T, PaddingMode::Normal>(yGm_[gm], dst[ub], copy);
        }
        if (output.tailWidth != 0U) {
            DataCopyExtParams tail;
            tail.blockCount = 1U;
            tail.blockLen = output.tailWidth * sizeof(T);
            tail.srcStride = 0U;
            tail.dstStride = 0U;
            DataCopyPad<T, PaddingMode::Normal>(yGm_[gm + uint64_t(output.fullRows) * stride],
                                                dst[ub + output.fullRows * q], tail);
        }
    }
    SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(0));
}

__aicore__ inline void SegmentedParallelAiv0(uint64_t block) const
{
    const uint32_t m = tiling_->baseM;
    const uint32_t width = tiling_->singleCoreGroup;
    const uint32_t q = static_cast<uint32_t>(PolyphaseAlignUp(width, 16U));
    const uint32_t row = static_cast<uint32_t>(PolyphaseAlignUp(m * q, 128U));
    LocalTensor<uint16_t> index(TPosition::VECIN, memoryLayout_.indexOffsetBytes, row);
    bool initialized = false;
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
    const uint64_t rounds = SegmentedParallelRounds(block);
    for (uint64_t round = 0U, task = block; round < rounds; ++round, task += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        SegmentedDecode(task / tiling_->dDim, geometry);
        const uint32_t bank = static_cast<uint32_t>(round & 1U);
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
        const auto output = SegmentedParallelOutput(geometry, static_cast<uint32_t>(task % tiling_->dDim));
        if (!output.allZero && !initialized) {
            SegmentedParallelOutputIndex(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                                         static_cast<uint16_t>(m), static_cast<uint16_t>(q),
                                         static_cast<uint16_t>(width), static_cast<uint16_t>(row));
            PipeBarrier<PIPE_V>();
            initialized = true;
        }
        SegmentedParallelStore(geometry, output, bank);
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
    }
}

__aicore__ inline void ProcessSegmentedParallel()
{
    SegmentedParallelPrepareMemory();
    const uint64_t block = GetAicBlockIdx();
    if (block >= tiling_->coreNum || SegmentedParallelRounds(block) == 0U) {
        return;
    }
    if ASCEND_IS_AIC_SCALAR {
        SegmentedParallelAic(block);
    }
    if ASCEND_IS_AIV_SCALAR {
        if (GetSubBlockIdx() == 0U) {
            SegmentedParallelAiv0(block);
        } else {
            SegmentedParallelAiv1(block);
        }
    }
}

#endif // CONV_BP_INPUT_SUB_FUNC_POLYPHASE_DEPTHWISE_SEGMENTED_H
