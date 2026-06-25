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
 * \file scatter_reduce_common_simt.h
 * \brief Dispatcher + SIMT-atomic fallback for the non-nd scatter-reduce ops (Mul/Div/Max/Min). For each
 *        index entry m: var[indices[m]] (slice of sliceSize elems) = reduce(var[...], updates[m]).
 *        This file holds the ScatterReduceSimt class (Init + Process dispatch) and the genuine SIMT atomic
 *        reducer (SimtComputeReduce, used by Div/Max/Min and any oversized Mul; Max/Min map to hardware
 *        atomics). The two fast MUL paths live in sibling files, dispatched from Process():
 *          - scatter_reduce_common_sort.h   : sort + count-balanced multi-core split + sl column-tiling
 *          - scatter_reduce_common_scalar.h : single-core scalar reduction for sliceSize==1
 */
#ifndef SCATTER_REDUCE_COMMON_SIMT_H
#define SCATTER_REDUCE_COMMON_SIMT_H

#include "scatter_reduce_common_struct.h"
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace ScatterReduceCommon {
using namespace AscendC;

constexpr uint32_t THREAD_NUM = 512;  // threads per AIV core (one VF block); matches other SIMT ops
constexpr SortConfig scatterSortConfig{SortType::RADIX_SORT, false};  // radix sort of int32 index keys

// Reduce two values in their accumulator (compute) type.
template <typename ACC, uint8_t Mode>
__simt_callee__ inline ACC ReduceAcc(ACC a, ACC b)
{
    if constexpr (Mode == MODE_MAX) {
        return a > b ? a : b;
    } else if constexpr (Mode == MODE_MIN) {
        return a < b ? a : b;
    } else if constexpr (Mode == MODE_MUL) {
        return a * b;
    } else {
        return a / b;  // MODE_DIV
    }
}

// 32-bit element (float / int32): direct CAS on __gm__ T* (asc_atomic_cas has float*/int32_t*
// overloads). The retry loop converges regardless of initial read freshness; mul/max/min over a
// row are order-independent, div matches TF's order-undefined semantics for duplicate indices.
template <typename T, uint8_t Mode>
__simt_callee__ inline void AtomicReduce32(__gm__ T* addr, T val)
{
    if constexpr (Mode == MODE_MAX) {
        asc_atomic_max(addr, val);  // hardware atomic max (float/int32): single op, no CAS-retry storm
    } else if constexpr (Mode == MODE_MIN) {
        asc_atomic_min(addr, val);  // hardware atomic min
    } else {
        // MODE_MUL / MODE_DIV: no hardware atomic -> software CAS retry (order-independent for mul).
        // Loop terminates on a BIT match (not value): float NaN makes `cur != prev` always true, which
        // would spin forever on var/update NaN; comparing the 32-bit pattern fixes that.
        T cur = *addr;
        T prev;
        do {
            prev = cur;
            cur = asc_atomic_cas(addr, prev, static_cast<T>(ReduceAcc<T, Mode>(prev, val)));
        } while (*reinterpret_cast<uint32_t*>(&cur) != *reinterpret_cast<uint32_t*>(&prev));
    }
}

// Sub-32-bit element (fp16 / int8 / uint8): asc_atomic_cas has no overload for these, so CAS on the
// enclosing 32-bit word. The element is promoted to float (fp16) or int32 (int8/uint8) for the
// reduce and cast back — so A5 covers the same dtypes as the A2/A3 (TBE) implementation. The CAS
// preserves the other sub-elements of the word via keepMask. base must be 4-byte aligned (GM
// tensors are >=32-byte aligned, so the enclosing word is always within the allocation).
template <typename T, uint8_t Mode>
__simt_callee__ inline void AtomicReduceSubWord(__gm__ uint32_t* base, uint64_t elemIdx, T val)
{
    using ACC = typename Conditional<AscendC::IsSameType<T, half>::value, float, int32_t>::type;
    constexpr uint32_t SUBMASK = (sizeof(T) == 1) ? 0xFFU : 0xFFFFU;
    uint64_t byteOff = elemIdx * sizeof(T);
    __gm__ uint32_t* wordAddr = base + (byteOff >> 2);
    uint32_t shift = (static_cast<uint32_t>(byteOff) & 3U) * 8U;
    uint32_t keepMask = ~(SUBMASK << shift);
    ACC valAcc = static_cast<ACC>(val);
    uint32_t cur = *wordAddr;
    uint32_t prev;
    do {
        prev = cur;
        uint32_t subBits = (prev >> shift) & SUBMASK;
        T curVal;
        if constexpr (AscendC::IsSameType<T, half>::value) {
            uint16_t hb = static_cast<uint16_t>(subBits);
            curVal = *reinterpret_cast<half*>(&hb);
        } else if constexpr (AscendC::IsSameType<T, int8_t>::value) {
            curVal = static_cast<int8_t>(subBits);
        } else {
            curVal = static_cast<uint8_t>(subBits);
        }
        T newVal = static_cast<T>(ReduceAcc<ACC, Mode>(static_cast<ACC>(curVal), valAcc));
        uint32_t newBits;
        if constexpr (AscendC::IsSameType<T, half>::value) {
            newBits = static_cast<uint32_t>(*reinterpret_cast<uint16_t*>(&newVal));
        } else {
            newBits = static_cast<uint32_t>(static_cast<uint8_t>(newVal));
        }
        uint32_t newWord = (prev & keepMask) | ((newBits & SUBMASK) << shift);
        cur = asc_atomic_cas(wordAddr, prev, newWord);
    } while (cur != prev);
}

// SIMT VF: each thread reduces this core's update elements into var atomically. updates and indices
// are read DIRECTLY from GM (no UB staging) so the per-core element count is unbounded — same shape
// as other SIMT ops (e.g. foreach_acos). [blockBegin, blockBegin+blockElems) is this core's range.
template <typename INDICES_T, typename PARAMS_T, typename ADDR_T, uint8_t Mode>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtComputeReduce(
    __gm__ INDICES_T* idxGmAddr, __gm__ PARAMS_T* xGmAddr, __gm__ PARAMS_T* outputGmAddr,
    const ADDR_T blockBegin, const ADDR_T blockElems, const ADDR_T sliceSize, const ADDR_T varFirstDim)
{
    for (ADDR_T index = static_cast<ADDR_T>(threadIdx.x); index < blockElems;
         index += static_cast<ADDR_T>(blockDim.x)) {
        ADDR_T globalIdx = blockBegin + index;         // global update-element position
        ADDR_T m = globalIdx / sliceSize;              // which index entry
        ADDR_T sliceOff = globalIdx - m * sliceSize;   // offset within the slice
        INDICES_T idxVal = idxGmAddr[m];
        if (idxVal < 0 || static_cast<ADDR_T>(idxVal) >= varFirstDim) {
            continue;                                  // out-of-bound index: skip
        }
        ADDR_T dstIndex = static_cast<ADDR_T>(idxVal) * sliceSize + sliceOff;
        if constexpr (sizeof(PARAMS_T) == 4) {
            AtomicReduce32<PARAMS_T, Mode>(outputGmAddr + dstIndex, xGmAddr[globalIdx]);
        } else {
            AtomicReduceSubWord<PARAMS_T, Mode>(
                reinterpret_cast<__gm__ uint32_t*>(outputGmAddr), static_cast<uint64_t>(dstIndex),
                xGmAddr[globalIdx]);
        }
    }
}


// Subword (int8/uint8) <-> int32 conversion via MicroAPI. High-level Cast<int32,int8> is broken on
// dav_3510 (produces garbage for signed int8); the established ops-nn pattern is UNPACK4_B8 (widen,
// sign-correct by the RegTensor<T> type) and PACK4_B32 (narrow, low-byte/wrapping). Mirrors
// scatter_add_common.h CastToInt32 / CastToOrigin.
template <typename T>
__aicore__ inline void SubwordWidenToI32(const LocalTensor<int32_t>& dst, const LocalTensor<T>& src, uint32_t n)
{
    constexpr uint32_t VL_B32 = GetVecLen() / sizeof(uint32_t);
    __local_mem__ T* srcAddr = (__local_mem__ T*)src.GetPhyAddr();
    __local_mem__ int32_t* dstAddr = (__local_mem__ int32_t*)dst.GetPhyAddr();
    uint16_t loopTimes = (n + VL_B32 - 1) / VL_B32;
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T> srcValue;
        MicroAPI::MaskReg preg;
        uint32_t sregMask = n;
        for (uint16_t i = 0; i < loopTimes; i++) {
            auto dstReg = MicroAPI::CreateAddrReg<int32_t>(i, static_cast<uint16_t>(VL_B32));
            auto srcReg = MicroAPI::CreateAddrReg<T>(i, static_cast<uint16_t>(VL_B32));
            preg = MicroAPI::UpdateMask<int32_t>(sregMask);
            MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK4_B8>(srcValue, srcAddr, srcReg);
            MicroAPI::DataCopy<int32_t, MicroAPI::StoreDist::DIST_NORM>(
                dstAddr, (MicroAPI::RegTensor<int32_t>&)srcValue, dstReg, preg);
        }
    }
}

template <typename T>
__aicore__ inline void SubwordNarrowFromI32(const LocalTensor<T>& dst, const LocalTensor<int32_t>& src, uint32_t n)
{
    constexpr uint32_t VL_B32 = GetVecLen() / sizeof(uint32_t);
    __local_mem__ int32_t* srcAddr = (__local_mem__ int32_t*)src.GetPhyAddr();
    __local_mem__ T* dstAddr = (__local_mem__ T*)dst.GetPhyAddr();
    uint16_t loopTimes = (n + VL_B32 - 1) / VL_B32;
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int32_t> srcValue;
        MicroAPI::MaskReg preg;
        uint32_t sregMask = n;
        for (uint16_t i = 0; i < loopTimes; i++) {
            auto srcReg = MicroAPI::CreateAddrReg<int32_t>(i, static_cast<uint16_t>(VL_B32));
            auto dstReg = MicroAPI::CreateAddrReg<T>(i, static_cast<uint16_t>(VL_B32));
            preg = MicroAPI::UpdateMask<int32_t>(sregMask);
            MicroAPI::DataCopy<int32_t, MicroAPI::LoadDist::DIST_NORM>(srcValue, srcAddr, srcReg);
            MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK4_B32>(
                dstAddr, (MicroAPI::RegTensor<T>&)srcValue, dstReg, preg);
        }
    }
}

// sliceSize==1 fast path lives in its own file (crisp, distinct class -- single-core scalar reduction). Pulled
// in here, after the subword widen/narrow helpers it reuses, so the dispatcher can route to it.
#include "scatter_reduce_common_scalar.h"

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
class ScatterReduceSimt {
public:
    __aicore__ inline ScatterReduceSimt(const ScatterReduceSimtTilingData& tilingData, TPipe& pipe)
        : tiling_(tilingData), pipe_(pipe)
    {}
    // workspace defaults to nullptr: only the MUL sort path consumes it; DIV/MAX/MIN call Init(var,idx,upd).
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR workspace = nullptr);
    __aicore__ inline void Process();
    // ACC: float for fp16, native for fp32/int32, int32 for int8/uint8 (forced by hardware -- vmul has no
    // 8-bit form). Used by the sort-based product and the cross-core partial-combine. Declared before the
    // sort-phase helper declarations below, which take LocalTensor<AccT>& parameters.
    using AccT = typename Conditional<sizeof(PARAMS_T) == 4, PARAMS_T,
        typename Conditional<AscendC::IsSameType<PARAMS_T, half>::value, float, int32_t>::type>::type;
    // sort-based POSITION-split reducer for MUL/MAX/MIN (defined in scatter_reduce_common_sort.h): core 0
    // globally sorts indices into workspace, SyncAll, then every core reduces a count-balanced range of sorted
    // segments (each segment = one var row) with sliceSize column-tiling and a cross-core partial combine
    // (MUL: product; MAX/MIN: max/min -- all associative+commutative, so splittable & combinable). No atomics.
    __aicore__ inline void SortReduceProcess(ADDR_T M, ADDR_T sliceSize, ADDR_T varFirstDim);
    // SortReduceProcess per-chunk sub-phases (pure code-motion split; same execution order + sync pairing):
    //   SortPhase3aFold     : in-range fold for columns [c0,c0+chunkW). Whole segments -> var; a segment that
    //                         spans this core's right boundary -> in-range partial to partialGm_[core] and the
    //                         owner-split (row,end) is returned for 3b. Runs before SyncAll #2.
    //   SortPhase3bCombine  : owner folds the covering cores' partials (after SyncAll #2) + var, then stores.
    __aicore__ inline void SortPhase3aFold(ADDR_T posBegin, ADDR_T posEnd, ADDR_T M, ADDR_T sliceSize,
        ADDR_T varFirstDim, ADDR_T c0, ADDR_T chunkW, ADDR_T sAlign, LocalTensor<AccT>& accUb,
        LocalTensor<PARAMS_T>& varUb, LocalTensor<AccT>& rowAccUb, LocalTensor<int32_t>& tmp,
        TQue<QuePosition::VECIN, 8>& updQue, event_t evMV0, event_t evVM3, event_t evM3M2,
        const DataCopyExtParams& cp, const DataCopyExtParams& cpAcc,
        const DataCopyPadExtParams<PARAMS_T>& pad, int32_t& ownerSplitRow, ADDR_T& ownerSplitEnd);
    __aicore__ inline void SortPhase3bCombine(ADDR_T M, ADDR_T sliceSize, ADDR_T c0, ADDR_T chunkW,
        ADDR_T sAlign, int32_t ownerSplitRow, ADDR_T ownerSplitEnd, LocalTensor<AccT>& accUb,
        LocalTensor<PARAMS_T>& varUb, LocalTensor<AccT>& rowAccUb, LocalTensor<int32_t>& tmp, event_t evMV0,
        event_t evVM3, event_t evM3M2, event_t evVM2, const DataCopyExtParams& cp,
        const DataCopyExtParams& cpAcc, const DataCopyPadExtParams<PARAMS_T>& pad,
        const DataCopyPadExtParams<AccT>& padAcc);
    // sort-based ROW-split reducer for DIV (defined in scatter_reduce_common_sort.h): same global sort, but
    // every core owns the segments whose START is in its count-balanced position range and divides those whole
    // rows IN PLACE across the full slice -- a divide chain cannot be split across cores (the divisor product
    // overflows), so each row is owned by one core, no combine. Each core walks only O(M/P) positions (the
    // column-split's O(M) walk blew up at large M). Shares Phase 1 via SortIndices.
    __aicore__ inline void SortDivRowProcess(ADDR_T M, ADDR_T sliceSize, ADDR_T varFirstDim);
    // Phase 1 of both sort reducers: core 0 sorts indices into sortedIdx/originPos workspace, then SyncAll.
    __aicore__ inline void SortIndices(ADDR_T M);
    // SortIndices sub-phases (pure code-motion split of SortIndices; same execution order, same sync pairing):
    //   SortIndicesSmallM  : M<=SORT_TILE fast path -- core 0 single AscendC::Sort + collective DCCI + SyncAll.
    //   SortLocalRuns      : large-M phase 2 -- each core sorts its runLen0-wide chunks (pad tail with SENT),
    //                        writes them into the curSel buffer, then the collective DCCI + SyncAll.
    //   SortMergeTree      : large-M merge tree -- each round each core emits its merge-path slice; flips curSel.
    __aicore__ inline void SortIndicesSmallM(ADDR_T M);
    __aicore__ inline void SortLocalRuns(ADDR_T M, ADDR_T P2, ADDR_T runLen0, int curSel);
    __aicore__ inline void SortMergeTree(ADDR_T M, ADDR_T P2, ADDR_T runLen0, ADDR_T nRounds, int curSel);
    // CHUNK_MAX = widest phase-3 column chunk that fits its UB budget; sliceSize is tiled into CHUNK_MAX columns.
    // (Phase-1 sort UB is bounded by SORT_TILE, not M -- the tiled merge-sort means there is no M gate at all.)
    static constexpr uint32_t P3_COL_BYTES = 2u * sizeof(AccT) + (8u + 1u) * sizeof(PARAMS_T);
    static constexpr ADDR_T CHUNK_MAX = static_cast<ADDR_T>(((176u * 1024u) / P3_COL_BYTES) / 32u * 32u);
    // Shared deep-prefetch fold skeleton for MUL and MAX/MIN (defined in scatter_reduce_common_sort.h): primes
    // the scattered loads, keeps AHEAD in flight, and applies the Mode-selected fold (MUL product / MAX/MIN
    // max-min) per row with each path's exact PipeBarrier rhythm. MulRangeIntoAcc / MaxMinRangeIntoAcc are thin
    // wrappers over it; `tmp` is read only by the MAX/MIN int8 sign-extend (may be empty on the MUL path).
    __aicore__ inline void FoldRangeIntoAcc(LocalTensor<AccT>& accUb, LocalTensor<AccT>& rowAccUb,
        LocalTensor<int32_t>& tmp, TQue<QuePosition::VECIN, 8>& updQue, ADDR_T startJ, ADDR_T endJ,
        ADDR_T rowStride, ADDR_T colOff, ADDR_T width, const DataCopyExtParams& cp,
        const DataCopyPadExtParams<PARAMS_T>& pad);
    // Deep-prefetch LOAD-MANAGEMENT shared by the fold (FoldRangeIntoAcc) and the divide (DivRangeIntoVar)
    // skeletons (defined in scatter_reduce_common_sort.h). These do ONLY the scattered-load queue management
    // (originPos GetValue -> AllocTensor -> DataCopyPad -> EnQue); the DeQue + per-row consume + FreeTensor stay
    // in each caller so each path keeps its own barrier rhythm untouched.
    //   PrimePrefetch  : prime the first `primed` (= min(cnt, AHEAD)) scattered loads before the consume loop.
    //   PrefetchAhead  : inside the consume loop, prefetch the row AHEAD ahead of `j` while it is still in range.
    __aicore__ inline void PrimePrefetch(TQue<QuePosition::VECIN, 8>& updQue, ADDR_T startJ, ADDR_T primed,
        ADDR_T rowStride, ADDR_T colOff, const DataCopyExtParams& cp,
        const DataCopyPadExtParams<PARAMS_T>& pad);
    __aicore__ inline void PrefetchAhead(TQue<QuePosition::VECIN, 8>& updQue, ADDR_T startJ, ADDR_T j,
        ADDR_T cnt, ADDR_T AHEAD, ADDR_T rowStride, ADDR_T colOff, const DataCopyExtParams& cp,
        const DataCopyPadExtParams<PARAMS_T>& pad);
    // Deep-prefetch multiply of updates[originPos[startJ..endJ)] columns [colOff,colOff+width) INTO accUb
    // (already initialised by caller). rowStride is the full row width (updates rows are rowStride apart).
    __aicore__ inline void MulRangeIntoAcc(LocalTensor<AccT>& accUb, LocalTensor<AccT>& rowAccUb,
        LocalTensor<int32_t>& tmp, TQue<QuePosition::VECIN, 8>& updQue, ADDR_T startJ, ADDR_T endJ,
        ADDR_T rowStride, ADDR_T colOff, ADDR_T width, const DataCopyExtParams& cp,
        const DataCopyPadExtParams<PARAMS_T>& pad);
    // DivRangeIntoVar divides accUb (= var[row], in the ACC type) by the segment's updates in place. INTEGER
    // uses the exact int32 vector Div with 0-divisors replaced by 1 (so /0 keeps var, matching the reference,
    // and integer division stays order-independent); FLOAT divides in fp32 (/0 -> inf). updAcc holds the
    // widened update, tmp is the int 0->1 scratch.
    __aicore__ inline void DivRangeIntoVar(LocalTensor<AccT>& accUb, LocalTensor<AccT>& updAcc,
        LocalTensor<int32_t>& tmp, TQue<QuePosition::VECIN, 8>& updQue,
        ADDR_T startJ, ADDR_T endJ, ADDR_T rowStride, ADDR_T colOff, ADDR_T width,
        const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad);
    // MaxMinRangeIntoAcc folds the segment's updates into accUb (already seeded) by Mode's max/min -- the
    // MAX/MIN counterpart of MulRangeIntoAcc for the position-split reducer. Widens like MUL/DIV (int8/uint8
    // -> int32 with int8 sign-extended via tmp so the compare is signed-correct; fp16 -> float). rowAccUb is
    // the per-update widen scratch; tmp the int8 sign-extend scratch. max/min combine across cores, so this is
    // used for both whole segments and per-core partials.
    __aicore__ inline void MaxMinRangeIntoAcc(LocalTensor<AccT>& accUb, LocalTensor<AccT>& rowAccUb,
        LocalTensor<int32_t>& tmp, TQue<QuePosition::VECIN, 8>& updQue, ADDR_T startJ, ADDR_T endJ,
        ADDR_T rowStride, ADDR_T colOff, ADDR_T width,
        const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad);
    // load srcGm[off..] (PARAMS_T) into accUb, widening subword/fp16 to the ACC type.
    __aicore__ inline void LoadWiden(LocalTensor<AccT>& accUb, LocalTensor<PARAMS_T>& varUb,
        const GlobalTensor<PARAMS_T>& srcGm, ADDR_T off, ADDR_T sliceSize, event_t evMV,
        const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad);
    // narrow accUb to PARAMS_T and store to dstGm[off..].
    __aicore__ inline void NarrowStore(LocalTensor<AccT>& accUb, LocalTensor<PARAMS_T>& varUb,
        const GlobalTensor<PARAMS_T>& dstGm, ADDR_T off, ADDR_T sliceSize, event_t evVM3,
        const DataCopyExtParams& cp);

private:
    const ScatterReduceSimtTilingData& tiling_;
    TPipe& pipe_;
    GlobalTensor<INDICES_T> idxGm_;
    GlobalTensor<PARAMS_T> xGm_;       // updates
    GlobalTensor<PARAMS_T> outputGm_;  // var (in-place reduce target)
    GlobalTensor<int32_t> sortedIdxGm_;   // workspace: sorted index values [M]
    GlobalTensor<uint32_t> originPosGm_;  // workspace: original update position per sorted slot [M]
    GlobalTensor<int32_t> scratchKeysGm_;   // workspace: K pre-merge sorted index runs [M] (tiled merge-sort)
    GlobalTensor<uint32_t> scratchPosGm_;   // workspace: K pre-merge sorted position runs [M] (tiled merge-sort)
    // split-combine scratch: when one var row's segment spans several cores, each covering core writes its
    // in-range partial product to partialGm_[core] (one CHUNK-wide slot); the row's owner reads back the
    // consecutive covering cores' partials and combines (4 bytes per elem, reinterpreted to the ACC type).
    GlobalTensor<int32_t> partialGm_;     // workspace: per-core partial product [blockNum * chunk]
    uint32_t blockIdx_{0};
    ADDR_T xBlockOffSet_{0};
    ADDR_T currBlockTilingSize_{0};
    ADDR_T totalIdxn_{0};
};


template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::Init(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR workspace)
{
    if (tiling_.sliceSize == 0) {
        return;
    }
    blockIdx_ = GetBlockIdx();
    xBlockOffSet_ = static_cast<ADDR_T>(tiling_.blockTilingSize) * blockIdx_;
    currBlockTilingSize_ = (blockIdx_ == tiling_.blockNum - 1) ? static_cast<ADDR_T>(tiling_.tailBlockTilingSize)
                                                               : static_cast<ADDR_T>(tiling_.blockTilingSize);
    idxGm_.SetGlobalBuffer((__gm__ INDICES_T*)indices);
    xGm_.SetGlobalBuffer((__gm__ PARAMS_T*)updates);
    outputGm_.SetGlobalBuffer((__gm__ PARAMS_T*)var);
    // total index entries across all cores (front cores carry blockTilingSize, last carries the tail)
    totalIdxn_ = (static_cast<ADDR_T>(tiling_.blockTilingSize) * (static_cast<ADDR_T>(tiling_.blockNum) - 1) +
                  static_cast<ADDR_T>(tiling_.tailBlockTilingSize)) / static_cast<ADDR_T>(tiling_.sliceSize);
    // user workspace scratch (all sort paths -- MUL/DIV/MAX/MIN): sortedIdx[M] (int32) then originPos[M]
    // (uint32), each 32B-aligned, then per-core partials (MUL only; DIV/MAX/MIN column-split need none). The
    // host tiling sizes the workspace unconditionally, so MAX/MIN reuse the same region as DIV.
    if constexpr (Mode == MODE_MUL || Mode == MODE_DIV || Mode == MODE_MAX || Mode == MODE_MIN) {
        GM_ADDR userWs = GetUserWorkspace(workspace);
        if (userWs == nullptr) {
            // workspace not provisioned (no kernel entry hits this today -- host sizes it unconditionally):
            // the sort-scratch GlobalTensors below stay unbound. Force blockIdx_ past blockNum so Process's
            // `blockIdx_ >= blockNum` guard returns BEFORE any sort path dereferences them, instead of
            // deferring the null-deref into SortReduceProcess/SortDivRowProcess.
            blockIdx_ = static_cast<uint32_t>(tiling_.blockNum);
            return;
        }
        // +128 margin: the parallel merge-sort pads M up to padM = P2*ceil(M/P2) (< M + P2 <= M + coreNum),
        // so each region must hold padM, not just M -- otherwise the padded tail overflows into the next region.
        const ADDR_T mAlign = (totalIdxn_ + 7) / 8 * 8 + 128;  // 32B align (8 x 4B) + padding headroom
        // layout: sortedIdx[M] | originPos[M] | scratchKeys[M] | scratchPos[M] | per-core partials.
        // scratchKeys/scratchPos hold the K pre-merge sorted runs that the tiled merge-sort folds into
        // sortedIdx/originPos (they are free during phase 3, where only partials are used).
        sortedIdxGm_.SetGlobalBuffer((__gm__ int32_t*)userWs);
        originPosGm_.SetGlobalBuffer((__gm__ uint32_t*)(userWs + mAlign * sizeof(int32_t)));
        scratchKeysGm_.SetGlobalBuffer((__gm__ int32_t*)(userWs + 2 * mAlign * sizeof(int32_t)));
        scratchPosGm_.SetGlobalBuffer((__gm__ uint32_t*)(userWs + 3 * mAlign * sizeof(int32_t)));
        partialGm_.SetGlobalBuffer((__gm__ int32_t*)(userWs + 4 * mAlign * sizeof(int32_t)));
    }
}

// Sort-based MUL path (global sort + count-balanced split + sl column-tiling) lives in its own file --
// it is not SIMT. Defines ScatterReduceSimt::SortReduceProcess and its helpers.
#include "scatter_reduce_common_sort.h"


template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::Process()
{
    if (tiling_.sliceSize == 0 || blockIdx_ >= tiling_.blockNum) {
        return;
    }
    const ADDR_T sliceSize = static_cast<ADDR_T>(tiling_.sliceSize);
    const ADDR_T varFirstDim = static_cast<ADDR_T>(tiling_.varFirstDim);
    if constexpr (Mode == MODE_MUL) {
        // The product is order-independent (associative), so MUL uses ONE path: global sort (core 0) +
        // count-balanced segment split (all cores), no atomics. Its only ceiling is fitting core 0's UB --
        // the M-index sort plus a single column chunk of the per-segment product -- both derived from the
        // buffer layout and UB size (no magic thresholds). sliceSize is column-tiled so it never limits; M
        // is bounded only by the single-core sort capacity.
        // sliceSize==1 + small M: a 1D scalar histogram-product. Distinct, crisply-bounded class -- vectorized
        // binning crashes at width 1 and the multi-core overhead dwarfs the tiny work. One core does it with
        // scalar UB ops. Bounded to small M so the single-core scan beats the multi-core paths (above ~256 the
        // sort/VF paths amortise and are already fast, so they keep those).
        if (sliceSize == 1 && totalIdxn_ > 0 && totalIdxn_ <= 256 && varFirstDim > 0) {
            if (blockIdx_ == 0) {
                ScalarReduce1D<MODE_MUL, PARAMS_T, INDICES_T, ADDR_T>(pipe_, idxGm_, xGm_, outputGm_,
                                                            totalIdxn_, varFirstDim);
            }
            return;  // single core owns the whole 1D reduction (separate file: scatter_reduce_common_scalar.h)
        }
        // sliceSize column-tiled (CHUNK_MAX) so it never limits; M handled by the tiled merge-sort (any M, no
        // gate). Sort path is for sliceSize>=2 ONLY: at sliceSize==1 the fold tiles to a width-1 column and the
        // vector Mul there crashes at width 1 (see scalar.h). sliceSize==1 && M>256 therefore falls through to
        // the SIMT-atomic fallback below (software CAS, order-independent), as the dispatch summary at the
        // bottom of Process already states ("any oversized/sliceSize==1 MUL ... -> SIMT atomic").
        if (sliceSize >= 2 && totalIdxn_ > 0 && varFirstDim > 0) {
            SortReduceProcess(totalIdxn_, sliceSize, varFirstDim);
            return;
        }
    }
    if constexpr (Mode == MODE_DIV) {
        // DIV has no hardware atomic (any dtype), so the SIMT software CAS livelocks under repeated indices
        // exactly like MUL did. var/u1/.../uk == var/(prod u) is order-independent, so the same sort groups
        // a row's updates; but the combine divides var IN PLACE (sequential), never forming the product
        // (which would overflow). sliceSize==1 (vector Div crashes at width 1) and oversized M fall through
        // to the SIMT path -- rare for DIV and bounded, so the CAS cost there is acceptable.
        // sliceSize==1: a 1D scalar divide -- vector Div crashes at width 1, and one core's scalar scan is
        // both contention-free and reference-exact (see ScalarDiv1D). Separate file: scatter_reduce_common_scalar.h.
        if (sliceSize == 1 && totalIdxn_ > 0 && varFirstDim > 0) {
            if (blockIdx_ == 0) {
                ScalarDiv1D<PARAMS_T, INDICES_T, ADDR_T>(pipe_, idxGm_, xGm_, outputGm_,
                                                         totalIdxn_, varFirstDim);
            }
            return;
        }
        // sliceSize>=2 -> tiled merge-sort + row-split (any M, no gate); sliceSize==1 handled above.
        if (sliceSize >= 2 && totalIdxn_ > 0 && varFirstDim > 0) {
            SortDivRowProcess(totalIdxn_, sliceSize, varFirstDim);
            return;
        }
    }
    if constexpr (Mode == MODE_MAX || Mode == MODE_MIN) {
        // var[row] = max/min(var[row], updates...) is associative+commutative, so the sort groups a row's
        // updates and the position-split reducer folds them contention-free (no atomics, no SIMT serialisation).
        // The sort fold is sliceSize>=2 ONLY: at sliceSize==1 its column tile is width 1 and the vector Max/Min
        // there crashes at width 1 (see scalar.h). So sliceSize==1 routes by M: M<=512 to the single-core
        // scalar scan below; M>512 falls through to the SIMT-atomic fallback (MAX/MIN map to hardware atomics
        // for fp32/int32; fp16/int8 subword pay CAS retries -- correct, slightly slower on hot rows, but the
        // width-1 sort fold would crash). This matches the dispatch summary at the bottom of Process.
        // sliceSize==1 && M<=512: single-core scalar max/min (mirrors MUL's ScalarReduce1D). The SIMT atomic
        // grid-stride launch is pure overhead for tiny M -- one core's scalar scan beats it. Caller -> blockIdx 0.
        if (sliceSize == 1 && totalIdxn_ > 0 && totalIdxn_ <= 512 && varFirstDim > 0) {
            if (blockIdx_ == 0) {
                ScalarReduce1D<Mode, PARAMS_T, INDICES_T, ADDR_T>(pipe_, idxGm_, xGm_, outputGm_,
                                                                  totalIdxn_, varFirstDim);
            }
            return;
        }
        if (sliceSize >= 2 && totalIdxn_ > 0 && varFirstDim > 0) {
            SortReduceProcess(totalIdxn_, sliceSize, varFirstDim);
            return;
        }
    }
    // MAX/MIN (and any oversized/sliceSize==1 MUL or DIV) -> SIMT atomic: MAX/MIN map to hardware atomics,
    // MUL/DIV to the software CAS. One grid-stride launch with direct GM reads handles any size, no UB tile.
    asc_vf_call<SimtComputeReduce<INDICES_T, PARAMS_T, ADDR_T, Mode>>(
        dim3(THREAD_NUM), (__gm__ INDICES_T*)idxGm_.GetPhyAddr(), (__gm__ PARAMS_T*)xGm_.GetPhyAddr(),
        (__gm__ PARAMS_T*)outputGm_.GetPhyAddr(), xBlockOffSet_, currBlockTilingSize_,
        sliceSize, varFirstDim);
}
}  // namespace ScatterReduceCommon

#endif  // SCATTER_REDUCE_COMMON_SIMT_H
