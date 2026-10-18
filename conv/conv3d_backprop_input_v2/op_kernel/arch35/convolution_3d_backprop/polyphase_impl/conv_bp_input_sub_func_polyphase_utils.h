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
 * \file conv_bp_input_sub_func_polyphase_utils.h
 * \brief Polyphase geometry, memory planning and segmented output writes.
 */

#ifndef CONV_BP_INPUT_SUB_FUNC_POLYPHASE_UTILS_H
#define CONV_BP_INPUT_SUB_FUNC_POLYPHASE_UTILS_H

// Schedule and memory layout
__aicore__ inline static uint32_t MinU32(uint32_t left, uint32_t right) { return left < right ? left : right; }

__aicore__ inline static bool ProductFits(uint64_t left, uint32_t right, uint64_t limit)
{
    // Keep the device overflow check in 32-bit products; a widened
    // multiply would require the unsupported scalar runtime helper __multi3.
    const uint64_t high = (left >> POLYPHASE_WORD_BITS) * right;
    const uint64_t low = (left & UINT32_MAX) * right;
    return high <= (limit >> POLYPHASE_WORD_BITS) && low <= limit - (high << POLYPHASE_WORD_BITS);
}

__aicore__ inline uint32_t GetAlignedCout() const { return IsDenseNzIngress() ? tiling_->cout : POLYPHASE_C0; }

__aicore__ inline bool IsDenseNzIngress() const
{
    return (tiling_->reserved[POLYPHASE_FLAGS_INDEX] & POLYPHASE_DENSE_FLAG) != 0U;
}

__aicore__ inline bool IsCoarseFilterMode() const
{
    return (tiling_->reserved[POLYPHASE_FLAGS_INDEX] & POLYPHASE_COARSE_FLAG) != 0U;
}

__aicore__ inline uint32_t GetKCompact() const { return static_cast<uint32_t>(tiling_->kValueSegment); }

__aicore__ inline uint32_t GetPhaseB1Elements() const
{
    return IsCoarseFilterMode() ? static_cast<uint32_t>(memoryLayout_.phaseB1Bytes / sizeof(T)) :
                                  tiling_->baseN * GetKCompact();
}

__aicore__ inline uint32_t GetA1Elements() const { return static_cast<uint32_t>(memoryLayout_.a1Bytes / sizeof(T)); }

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
    // Tail tiles retain the fixed baseM pitch.
    tile.localA1W = tiling_->baseM + tiling_->stepKa - 1U;
    const uint64_t halo = tiling_->stepKa - 1U;
    tile.xStart = tile.uStart >= halo ? static_cast<int64_t>(tile.uStart - halo) :
                                        -static_cast<int64_t>(halo - tile.uStart);
}

__aicore__ inline bool HasBias() const
{
    return (tiling_->reserved[POLYPHASE_FLAGS_INDEX] & POLYPHASE_BIAS_FLAG) != 0U;
}

__aicore__ inline void PrepareMemoryLayout(bool dense, bool coarse)
{
    memoryLayout_ = {};
    const uint64_t stride = tiling_->stepKb;
    const uint64_t q = tiling_->stepKa;
    const uint64_t baseM = tiling_->baseM;
    const uint64_t stripe = PolyphaseAlignUp(tiling_->singleCoreM, POLYPHASE_C0);
    const uint64_t channels = PolyphaseAlignUp(dense ? tiling_->cout : POLYPHASE_C0, POLYPHASE_C0);
    memoryLayout_.a1Bytes = PolyphaseAlignUp(channels * (stripe + q - 1U) * sizeof(T), POLYPHASE_DATA_BLOCK_BYTES);
    if (coarse) {
        PrepareCoarseLayout();
        return;
    }
    const uint64_t compact = channels * q;
    const uint64_t resident = tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1 ? stride : 1U;
    memoryLayout_.phaseB1Bytes = PolyphaseAlignUp(POLYPHASE_C0 * compact * sizeof(T), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.b1BankBytes = memoryLayout_.phaseB1Bytes * resident;
    const uint64_t outputM = tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1 ? baseM : stripe;
    const uint64_t phaseElements = stride * POLYPHASE_C0 * outputM;
    const uint64_t outputElements = stride == POLYPHASE_INTERLEAVE_STRIDE ?
                                        stride * outputM :
                                        PolyphaseAlignUp(stride * outputM, POLYPHASE_VECTOR_BF16);
    uint64_t cursor = PolyphaseAlignUp(phaseElements * (dense ? sizeof(float) : sizeof(T)), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.phaseBf16OffsetBytes = dense ? cursor : 0U;
    if (dense) {
        cursor += PolyphaseAlignUp(phaseElements * sizeof(T), POLYPHASE_DATA_BLOCK_BYTES);
    }
    memoryLayout_.outputOffsetBytes = cursor;
    cursor += PolyphaseAlignUp(POLYPHASE_C0 * outputElements * sizeof(T), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.biasOffsetBytes = cursor;
    cursor += dense ? POLYPHASE_C0 * sizeof(float) : 0U;
    memoryLayout_.indexOffsetBytes = cursor;
    if (stride != POLYPHASE_INTERLEAVE_STRIDE) {
        cursor += PolyphaseAlignUp(outputElements * sizeof(uint16_t), POLYPHASE_DATA_BLOCK_BYTES);
    }
    memoryLayout_.outputBankPitchBytes = PolyphaseAlignUp(cursor, POLYPHASE_DATA_BLOCK_BYTES);
}

__aicore__ inline void PrepareCoarseLayout()
{
    const uint64_t stride = tiling_->stepKb;
    const uint64_t channelTile = tiling_->baseK / tiling_->stepKa;
    memoryLayout_.phaseB1Bytes = PolyphaseAlignUp(channelTile * tiling_->wk * POLYPHASE_COARSE_CHANNELS * sizeof(T),
                                                  POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.b1BankBytes = memoryLayout_.phaseB1Bytes;
    const uint64_t phaseElements = stride * POLYPHASE_COARSE_CHANNELS * tiling_->baseM;
    const uint64_t outputElements = PolyphaseAlignUp(stride * tiling_->baseM, POLYPHASE_VECTOR_BF16);
    uint64_t cursor = PolyphaseAlignUp(phaseElements * sizeof(float), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.phaseBf16OffsetBytes = cursor;
    cursor += PolyphaseAlignUp(phaseElements * sizeof(T), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.outputOffsetBytes = cursor;
    cursor += PolyphaseAlignUp(POLYPHASE_COARSE_CHANNELS * outputElements * sizeof(T), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.biasOffsetBytes = cursor;
    cursor += POLYPHASE_COARSE_CHANNELS * sizeof(float);
    memoryLayout_.indexOffsetBytes = cursor;
    cursor += PolyphaseAlignUp(outputElements * sizeof(uint16_t), POLYPHASE_DATA_BLOCK_BYTES);
    memoryLayout_.outputBankPitchBytes = PolyphaseAlignUp(cursor, POLYPHASE_DATA_BLOCK_BYTES);
}

__aicore__ inline void ComputeMatmul(LocalTensor<L0cT>& acc, const LocalTensor<T>& a, const LocalTensor<T>& b,
                                     uint32_t m, uint32_t n, uint32_t k, bool firstK) const
{
    MmadParams params;
    params.m = static_cast<uint16_t>(m);
    params.n = static_cast<uint16_t>(n);
    params.k = static_cast<uint16_t>(k);
    params.cmatrixInitVal = firstK;
    params.cmatrixSource = false;
    params.isBias = false;
    Mmad(acc, a, b, params);
}

__aicore__ inline bool DirectDenseGroupsValid() const
{
    if (tiling_->enlarge == 1U) {
        return true;
    }
    // Host enforces the actual platform resources. Check the packed wire before any flags.
    if (tiling_->cout > POLYPHASE_MAX_CHANNELS || tiling_->cin > POLYPHASE_MAX_CHANNELS ||
        tiling_->oriGroup > POLYPHASE_MAX_CHANNELS || tiling_->strideW > POLYPHASE_MAX_DIRECT_STRIDE ||
        tiling_->dilationW != 1U) {
        return false;
    }
    const uint64_t ci = tiling_->cout / tiling_->oriGroup;
    const uint64_t co = tiling_->cin / tiling_->oriGroup;
    const uint64_t c = tiling_->enlarge * co;
    const uint64_t k = DirectDenseAlign(tiling_->enlarge * ci);
    const uint64_t n = tiling_->baseN;
    const uint64_t m = tiling_->baseM;
    const uint64_t w = tiling_->singleCoreM;
    const uint64_t k0 = tiling_->baseK;
    if (c * tiling_->wk > POLYPHASE_MAX_DIRECT_N || n != DirectDenseAlign(c * tiling_->wk) ||
        tiling_->singleCoreCin != c || tiling_->kValueSegment != k || tiling_->singleCoreCout != k ||
        tiling_->nDim != 1U || tiling_->reserved[POLYPHASE_RESIDENCY_INDEX] != POLYPHASE_AB_FULL ||
        tiling_->al1Pbuffer != 1U || tiling_->bl1Pbuffer != 1U || k0 == 0U || k0 % POLYPHASE_C0 != 0U || k % k0 != 0U ||
        static_cast<uint64_t>(tiling_->stepKa) * k0 != k || static_cast<uint64_t>(tiling_->stepKb) * k0 != k ||
        m == 0U || m > POLYPHASE_MAX_DIRECT_M || m % POLYPHASE_C0 != 0U || w > POLYPHASE_MAX_DIRECT_WIDTH ||
        k * n > UINT16_MAX || n * (POLYPHASE_C0 - 1U) + (POLYPHASE_GATHER_COLUMNS - 1U) > UINT16_MAX ||
        tiling_->group != tiling_->groupDim || tiling_->cinG != c || tiling_->coutG != tiling_->enlarge * ci ||
        tiling_->cin1G != (c + (POLYPHASE_C0 - 1U)) / POLYPHASE_C0 ||
        tiling_->cout1G != (tiling_->enlarge * ci + (POLYPHASE_C0 - 1U)) / POLYPHASE_C0 ||
        tiling_->singleCoreGroup != 1U || ci * n + co * tiling_->wk >= (1U << POLYPHASE_NDDMA_UB_STRIDE_BITS)) {
        return false;
    }
    const uint64_t ub = POLYPHASE_DOUBLE_BUFFER *
                            DirectDenseAlign(POLYPHASE_FP32_BYTES * m * n, POLYPHASE_DATA_BLOCK_BYTES) +
                        POLYPHASE_DOUBLE_BUFFER * DirectDenseAlign(POLYPHASE_BF16_BYTES * c * DirectDenseAlign(w),
                                                                   POLYPHASE_DATA_BLOCK_BYTES) +
                        DirectDenseAlign(POLYPHASE_FP32_BYTES * c, POLYPHASE_DATA_BLOCK_BYTES) +
                        POLYPHASE_FILTER_PACK_BUFFERS *
                            DirectDenseAlign(POLYPHASE_BF16_BYTES * k * n, POLYPHASE_DATA_BLOCK_BYTES) +
                        POLYPHASE_VECTOR_BYTES;
    return ub <= POLYPHASE_DIRECT_UB_BYTES && POLYPHASE_BF16_BYTES * (m + n) * k <= POLYPHASE_L1_BYTES &&
           POLYPHASE_BUFFERED_BF16_BYTES * m * k0 <= POLYPHASE_L0_AB_BYTES &&
           POLYPHASE_BUFFERED_BF16_BYTES * n * k0 <= POLYPHASE_L0_AB_BYTES &&
           POLYPHASE_FP32_BYTES * m * n <= POLYPHASE_L0_C_BYTES;
}

__aicore__ inline bool IsDirectDenseTaskValid(uint32_t block, uint64_t tasks) const
{
    if (!tasks || !tiling_->coreNum || block >= tiling_->coreNum || block >= tasks || !tiling_->oriGroup ||
        !tiling_->enlarge || tiling_->enlarge > MinU32(POLYPHASE_C0, tiling_->oriGroup) ||
        tiling_->groupDim != (static_cast<uint64_t>(tiling_->oriGroup) + tiling_->enlarge - 1U) / tiling_->enlarge ||
        tiling_->cout % tiling_->oriGroup != 0U || tiling_->cin % tiling_->oriGroup != 0U || !tiling_->singleCoreCin ||
        !tiling_->singleCoreM || !tiling_->cout || !tiling_->cin || !tiling_->wo || !tiling_->wi || !tiling_->wk ||
        !tiling_->strideW || !tiling_->dilationW) {
        return false;
    }
    const uint64_t co = static_cast<uint64_t>(tiling_->cin / tiling_->oriGroup) * tiling_->enlarge;
    if (tiling_->mDim != (static_cast<uint64_t>(tiling_->wi) + tiling_->singleCoreM - 1U) / tiling_->singleCoreM ||
        tiling_->nDim != (co + tiling_->singleCoreCin - 1U) / tiling_->singleCoreCin || !DirectDenseGroupsValid()) {
        return false;
    }
    return true;
}

__aicore__ inline bool IsDepthwiseSegmentedShapeValid(uint64_t m, uint64_t cap, uint64_t stride) const
{
    if (m < POLYPHASE_C0 || m > POLYPHASE_MAX_BASE_M || m % POLYPHASE_C0 != 0U || cap == 0U ||
        cap > POLYPHASE_MAX_SEGMENT_TAPS || stride == 0U || stride > POLYPHASE_MAX_PHASE_STRIDE ||
        tiling_->baseN != POLYPHASE_C0 || tiling_->baseK != POLYPHASE_C0 * cap || tiling_->singleCoreM != m ||
        tiling_->kValueSegment != POLYPHASE_C0 * cap || tiling_->kSegment != 1U ||
        tiling_->kSegmentTail != POLYPHASE_C0 * cap || tiling_->strideW != stride || tiling_->dilationW != 1U ||
        tiling_->batch == 0U || tiling_->wo == 0U || tiling_->wi == 0U || tiling_->wk == 0U || tiling_->cin == 0U ||
        tiling_->cin != tiling_->cout || tiling_->oriGroup != tiling_->cin || tiling_->padLeft < 0 ||
        tiling_->padRight < 0) {
        return false;
    }
    const int64_t extent = (static_cast<int64_t>(tiling_->wo) - 1) * static_cast<int64_t>(stride) + tiling_->wk;
    if (tiling_->padLeft >= extent || tiling_->padRight >= extent - tiling_->padLeft ||
        extent - tiling_->padLeft - tiling_->padRight != tiling_->wi) {
        return false;
    }
    return true;
}

__aicore__ inline bool IsDepthwiseParallelLayoutValid(uint64_t m, uint64_t stride, bool fullPhaseFits) const
{
    const uint32_t phaseGroups = tiling_->dDim;
    uint32_t maxWidth = 0U;
    uint32_t begin = 0U;
    for (uint32_t phaseGroup = 0U; phaseGroup < phaseGroups; ++phaseGroup) {
        const uint32_t end = SegmentedParallelBoundary(phaseGroup + 1U);
        if (end <= begin || end > stride) {
            return false;
        }
        maxWidth = maxWidth < end - begin ? end - begin : maxWidth;
        begin = end;
    }
    const uint64_t groupRow = PolyphaseAlignUp(m * PolyphaseAlignUp(maxWidth, POLYPHASE_C0), POLYPHASE_VECTOR_BF16);
    return fullPhaseFits && tiling_->singleCoreGroup == maxWidth && begin == stride &&
           maxWidth * POLYPHASE_C0 * m <= POLYPHASE_GATHER_INDEX_LIMIT &&
           POLYPHASE_DOUBLE_BUFFER * (POLYPHASE_BF16_ROW_BYTES * maxWidth * m + POLYPHASE_DW_ROW_BYTES * groupRow) <=
               POLYPHASE_SEGMENTED_UB_BYTES;
}

__aicore__ inline bool IsDepthwiseFullPhaseMemoryValid(uint64_t m, uint64_t cap, uint64_t stride) const
{
    const uint64_t row = PolyphaseAlignUp(stride * m, POLYPHASE_VECTOR_BF16);
    return stride * POLYPHASE_C0 * m <= POLYPHASE_GATHER_INDEX_LIMIT &&
           POLYPHASE_DOUBLE_BUFFER * (POLYPHASE_BF16_ROW_BYTES * stride * m + POLYPHASE_DW_ROW_BYTES * row) <=
               POLYPHASE_SEGMENTED_UB_BYTES &&
           (POLYPHASE_FILTER_PACK_BUFFERS * POLYPHASE_FRACTAL_BYTES) * cap + POLYPHASE_VECTOR_BYTES <=
               POLYPHASE_SEGMENTED_UB_BYTES;
}

template <bool phaseParallel>
__aicore__ inline bool IsDepthwiseSegmentedTilingValid() const
{
    const uint64_t m = tiling_->baseM;
    const uint64_t cap = tiling_->stepKa;
    const uint64_t stride = tiling_->stepKb;
    if (!IsDepthwiseSegmentedShapeValid(m, cap, stride)) {
        return false;
    }
    const uint32_t phaseGroups = tiling_->dDim;
    if constexpr (phaseParallel) {
        const uint32_t activePhases = MinU32(tiling_->wk, stride);
        if (tiling_->wi <= stride || activePhases < POLYPHASE_MIN_PARALLEL_PHASES ||
            phaseGroups < POLYPHASE_MIN_PHASE_GROUPS || phaseGroups > activePhases) {
            return false;
        }
    }
    const uint64_t j = (static_cast<uint64_t>(tiling_->wi) + stride - 1U) / stride;
    const uint64_t mDim = (j + m - 1U) / m;
    const uint64_t nDim = (static_cast<uint64_t>(tiling_->cin) + (POLYPHASE_C0 - 1U)) / POLYPHASE_C0;
    const uint64_t perBatch = mDim * nDim;
    const uint64_t nc = static_cast<uint64_t>(tiling_->batch) * tiling_->cin;
    if (tiling_->mDim != mDim || tiling_->nDim != nDim || perBatch == 0U ||
        !ProductFits(nc, tiling_->wo, static_cast<uint64_t>(INT64_MAX) / POLYPHASE_BF16_BYTES) ||
        !ProductFits(nc, tiling_->wi, static_cast<uint64_t>(INT64_MAX) / POLYPHASE_BF16_BYTES) ||
        !ProductFits(tiling_->cin, tiling_->wk, static_cast<uint64_t>(INT64_MAX) / POLYPHASE_BF16_BYTES)) {
        return false;
    }
    if constexpr (phaseParallel) {
        if (!ProductFits(perBatch, tiling_->batch, UINT32_MAX / phaseGroups) ||
            tiling_->coreNum != perBatch * tiling_->batch * phaseGroups) {
            return false;
        }
    } else {
        if (!ProductFits(perBatch, tiling_->batch, UINT64_MAX) || tiling_->coreNum == 0U ||
            tiling_->coreNum > static_cast<uint64_t>(tiling_->batch) * perBatch) {
            return false;
        }
    }
    const bool fullPhaseFits = IsDepthwiseFullPhaseMemoryValid(m, cap, stride);
    if constexpr (phaseParallel) {
        return IsDepthwiseParallelLayoutValid(m, stride, fullPhaseFits);
    }
    return fullPhaseFits;
}

__aicore__ inline bool IsDenseSegmentedShapeValid() const
{
    const uint64_t m = tiling_->baseM;
    const uint64_t cap = tiling_->stepKa;
    const uint64_t stride = tiling_->stepKb;
    const uint64_t channels = tiling_->singleCoreCout;
    const uint64_t p = tiling_->singleCoreGroup;
    const uint64_t k = tiling_->baseK;
    if ((m != POLYPHASE_DENSE_TILE_M && m != POLYPHASE_C0) || cap == 0U || cap > POLYPHASE_MAX_SEGMENT_TAPS ||
        stride == 0U || stride > POLYPHASE_MAX_PHASE_STRIDE || tiling_->baseN != POLYPHASE_C0 ||
        tiling_->singleCoreCin != POLYPHASE_C0 || tiling_->singleCoreM != m || tiling_->cout == 0U ||
        tiling_->cout > POLYPHASE_MAX_CHANNELS || tiling_->cin == 0U || tiling_->cin > POLYPHASE_MAX_CHANNELS ||
        tiling_->oriGroup != 1U || (tiling_->cout == 1U && tiling_->cin == 1U) ||
        channels != PolyphaseAlignUp(tiling_->cout, POLYPHASE_C0) || p != MinU32(stride, POLYPHASE_DENSE_PHASE_GROUP) ||
        k == 0U || k > POLYPHASE_MAX_MMAD_K || k % (POLYPHASE_C0 * cap) != 0U || k > channels * cap ||
        tiling_->kValueSegment != channels * cap || tiling_->kSegment != (channels * cap + k - 1U) / k ||
        tiling_->kSegmentTail != channels * cap - (tiling_->kSegment - 1U) * k || tiling_->strideW != stride ||
        tiling_->dilationW != 1U || tiling_->batch == 0U || tiling_->wo == 0U || tiling_->wi == 0U ||
        tiling_->wk == 0U || tiling_->wk % stride != 0U || cap > tiling_->wk / stride || tiling_->padLeft < 0 ||
        tiling_->padRight < 0 || tiling_->kwDilation != cap || tiling_->dkHkWk != cap || tiling_->hkWk != cap ||
        tiling_->al1Pbuffer != 1U || tiling_->bl1Pbuffer != POLYPHASE_DOUBLE_BUFFER ||
        tiling_->al0Pbuffer != POLYPHASE_DOUBLE_BUFFER || tiling_->bl0Pbuffer != POLYPHASE_DOUBLE_BUFFER ||
        tiling_->cl0Pbuffer != 1U) {
        return false;
    }
    const int64_t extent = (static_cast<int64_t>(tiling_->wo) - 1) * static_cast<int64_t>(stride) + tiling_->wk;
    if (tiling_->padLeft >= extent || tiling_->padRight >= extent - tiling_->padLeft ||
        extent - tiling_->padLeft - tiling_->padRight != tiling_->wi) {
        return false;
    }
    return true;
}

__aicore__ inline bool IsDenseSegmentedTilingValid() const
{
    const uint64_t m = tiling_->baseM;
    const uint64_t cap = tiling_->stepKa;
    const uint64_t stride = tiling_->stepKb;
    const uint64_t channels = tiling_->singleCoreCout;
    const uint64_t p = tiling_->singleCoreGroup;
    const uint64_t k = tiling_->baseK;
    if (!IsDenseSegmentedShapeValid()) {
        return false;
    }
    const uint64_t j = (static_cast<uint64_t>(tiling_->wi) + stride - 1U) / stride;
    const uint64_t md = (j + m - 1U) / m;
    const uint64_t nd = (static_cast<uint64_t>(tiling_->cin) + (POLYPHASE_C0 - 1U)) / POLYPHASE_C0;
    const uint64_t dd = (MinU32(stride, tiling_->wi) + p - 1U) / p;
    const uint64_t perBatch = md * nd * dd;
    if (tiling_->mDim != md || tiling_->nDim != nd || tiling_->dDim != dd ||
        !ProductFits(perBatch, tiling_->batch, UINT64_MAX) || tiling_->coreNum == 0U ||
        tiling_->coreNum > perBatch * tiling_->batch ||
        !ProductFits(static_cast<uint64_t>(tiling_->batch) * tiling_->cout, tiling_->wo,
                     static_cast<uint64_t>(INT64_MAX) / POLYPHASE_BF16_BYTES) ||
        !ProductFits(static_cast<uint64_t>(tiling_->batch) * tiling_->cin, tiling_->wi,
                     static_cast<uint64_t>(INT64_MAX) / POLYPHASE_BF16_BYTES) ||
        !ProductFits(static_cast<uint64_t>(tiling_->cout) * tiling_->cin, tiling_->wk,
                     static_cast<uint64_t>(INT64_MAX) / POLYPHASE_BF16_BYTES)) {
        return false;
    }
    const uint64_t a1 = PolyphaseAlignUp(POLYPHASE_BF16_BYTES * channels * (m + cap - 1U), POLYPHASE_DATA_BLOCK_BYTES);
    const uint64_t b1 = POLYPHASE_BF16_ROW_BYTES * channels * cap;
    const uint64_t bank = PolyphaseAlignUp(POLYPHASE_PHASE_BYTES * p * POLYPHASE_C0 * m +
                                               POLYPHASE_BF16_ROW_BYTES * m * POLYPHASE_C0 + POLYPHASE_FP32_ROW_BYTES,
                                           POLYPHASE_DATA_BLOCK_BYTES);
    return a1 + POLYPHASE_DOUBLE_BUFFER * b1 <= POLYPHASE_L1_BYTES &&
           POLYPHASE_BUFFERED_BF16_BYTES * m * k <= POLYPHASE_L0_AB_BYTES &&
           POLYPHASE_C0 * POLYPHASE_BUFFERED_BF16_BYTES * k <= POLYPHASE_L0_AB_BYTES &&
           POLYPHASE_FP32_ROW_BYTES * m <= POLYPHASE_L0_C_BYTES && b1 <= POLYPHASE_SEGMENTED_UB_BYTES &&
           POLYPHASE_DOUBLE_BUFFER * bank + POLYPHASE_BF16_ROW_BYTES * m <= POLYPHASE_SEGMENTED_UB_BYTES;
}

__aicore__ inline bool IsTilingProtocolValid(bool hasBiasInput) const
{
    const auto& tilingData = *tiling_;
    const uint8_t version = tilingData.reserved[POLYPHASE_VERSION_INDEX];
    const uint8_t mode = tilingData.reserved[POLYPHASE_MODE_INDEX];
    const uint8_t residency = tilingData.reserved[POLYPHASE_RESIDENCY_INDEX];
    const uint8_t flags = tilingData.reserved[POLYPHASE_FLAGS_INDEX];
    const bool hasBias = (flags & POLYPHASE_BIAS_FLAG) != 0U;
    const bool dense = (flags & POLYPHASE_DENSE_FLAG) != 0U;
    const bool coarse = (flags & POLYPHASE_COARSE_FLAG) != 0U;
    const bool persistL0 = (flags & POLYPHASE_PERSIST_L0_FLAG) != 0U;
    const bool dualAiv = (flags & POLYPHASE_DUAL_AIV_FLAG) != 0U;
    const bool segmentedDepthwise = (flags & POLYPHASE_SEGMENTED_DEPTHWISE_FLAG) != 0U;
    const bool parallelDepthwise = (flags & POLYPHASE_SEGMENTED_PARALLEL_FLAG) != 0U;
    const bool segmentedDense = (flags & POLYPHASE_SEGMENTED_DENSE_FLAG) != 0U;
    const bool commonValid = version == POLYPHASE_VERSION && hasBias == hasBiasInput &&
                             tilingData.isBiasFullLoad == static_cast<uint32_t>(hasBias) &&
                             tilingData.enableFullLoad == residency;
    const bool fullTapValid = mode == POLYPHASE_MODE_PHASED && !dualAiv && !segmentedDepthwise && !parallelDepthwise &&
                              !segmentedDense &&
                              (residency == POLYPHASE_ALL_PHASE_B1 || residency == POLYPHASE_ONE_PHASE_B1) &&
                              (!coarse || dense) &&
                              (!persistL0 || (!dense && !coarse && !hasBias && residency == POLYPHASE_ALL_PHASE_B1));
    const bool directDenseValid = mode == POLYPHASE_MODE_DIRECT_DENSE && dense && !coarse && !persistL0 &&
                                  !segmentedDepthwise && !parallelDepthwise && !segmentedDense &&
                                  residency <= POLYPHASE_AB_FULL;
    const bool depthwiseSegmentedValid = segmentedDepthwise && mode == POLYPHASE_MODE_PHASED &&
                                         flags == POLYPHASE_SEGMENTED_DEPTHWISE_FLAG &&
                                         residency == POLYPHASE_ONE_PHASE_B1 &&
                                         IsDepthwiseSegmentedTilingValid<false>();
    const bool parallelDepthwiseValid = parallelDepthwise && mode == POLYPHASE_MODE_PHASED &&
                                        flags ==
                                            (POLYPHASE_SEGMENTED_DEPTHWISE_FLAG | POLYPHASE_SEGMENTED_PARALLEL_FLAG) &&
                                        residency == POLYPHASE_ONE_PHASE_B1 && IsDepthwiseSegmentedTilingValid<true>();
    const bool denseSegmentedValid = segmentedDense && mode == POLYPHASE_MODE_PHASED &&
                                     flags == (POLYPHASE_SEGMENTED_DENSE_FLAG | POLYPHASE_BIAS_FLAG |
                                               POLYPHASE_DENSE_FLAG) &&
                                     residency == POLYPHASE_ONE_PHASE_B1 && IsDenseSegmentedTilingValid();
    return commonValid && (fullTapValid || directDenseValid || depthwiseSegmentedValid || parallelDepthwiseValid ||
                           denseSegmentedValid);
}

__aicore__ inline static uint32_t DirectDenseAlign(uint32_t value, uint32_t alignment = POLYPHASE_C0)
{
    return (value + alignment - 1U) / alignment * alignment;
}

__aicore__ inline static int64_t DirectDenseFloorDiv(int64_t value, int64_t divisor)
{
    return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}

__aicore__ inline static int64_t DirectDenseCeilDiv(int64_t value, int64_t divisor)
{
    return -DirectDenseFloorDiv(-value, divisor);
}

#endif // CONV_BP_INPUT_SUB_FUNC_POLYPHASE_UTILS_H
