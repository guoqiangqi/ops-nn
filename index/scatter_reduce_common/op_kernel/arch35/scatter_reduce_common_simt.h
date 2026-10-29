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
 * \brief Dispatcher for the non-nd scatter-reduce ops (Mul/Div/Max/Min). For each index entry m:
 *        var[indices[m]] (slice of sliceSize elems) = reduce(var[...], updates[m]). This file holds the
 *        ScatterReduceSimt class (Init + Process dispatch). All compute paths live in sibling files,
 *        dispatched from Process():
 *          - scatter_reduce_common_sort.h   : sort + count-balanced multi-core split; sliceSize>=2 column
 *                                             tiling, sliceSize==1 large-M scalar row-fold (all modes)
 *          - scatter_reduce_common_scalar.h : single-core scalar reduction for small sliceSize==1
 *          - scatter_reduce_common_atomic.h : sliceSize==1 MAX/MIN 走硬件原子归约, 跳过全局排序
 */
#ifndef SCATTER_REDUCE_COMMON_SIMT_H
#define SCATTER_REDUCE_COMMON_SIMT_H

#include "scatter_reduce_common_struct.h"
#include "kernel_operator.h"
// GetVRegSize(): 向量寄存器宽度, 供原子路径的向量化筛选算每轮元素数。
// 相对路径按构建树解析(memory: dag-header-compiled-in-two-trees), 写法同 index/arg_max_grad。
#include "../inc/platform.h"

namespace ScatterReduceCommon {
using namespace AscendC;

// sliceSize==1 scalar-path cap: M + varFirstDim must fit the single-core UB staging (idx+upd+var+acc). Above
// this, the sort + scalar row-fold path takes over (no UB limit). 分片阈值不写死, 由 host 按 UB 反解下发 (test
// set maxes at M=4096, varFirstDim=1000) with margin and stays UB-safe even for int64 indices.
constexpr SortConfig scatterSortConfig{SortType::RADIX_SORT, false}; // radix sort of int32 index keys

// Subword (int8/uint8) <-> int32 conversion via Reg. High-level Cast<int32,int8> is broken on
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
        Reg::RegTensor<T> srcValue;
        Reg::MaskReg preg;
        uint32_t sregMask = n;
        for (uint16_t i = 0; i < loopTimes; i++) {
            auto dstReg = Reg::CreateAddrReg<int32_t>(i, static_cast<uint16_t>(VL_B32));
            auto srcReg = Reg::CreateAddrReg<T>(i, static_cast<uint16_t>(VL_B32));
            preg = Reg::UpdateMask<int32_t>(sregMask);
            Reg::DataCopy<T, Reg::LoadDist::DIST_UNPACK4_B8>(srcValue, srcAddr, srcReg);
            Reg::DataCopy<int32_t, Reg::StoreDist::DIST_NORM>(dstAddr, (Reg::RegTensor<int32_t>&)srcValue, dstReg,
                                                              preg);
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
        Reg::RegTensor<int32_t> srcValue;
        Reg::MaskReg preg;
        uint32_t sregMask = n;
        for (uint16_t i = 0; i < loopTimes; i++) {
            auto srcReg = Reg::CreateAddrReg<int32_t>(i, static_cast<uint16_t>(VL_B32));
            auto dstReg = Reg::CreateAddrReg<T>(i, static_cast<uint16_t>(VL_B32));
            preg = Reg::UpdateMask<int32_t>(sregMask);
            Reg::DataCopy<int32_t, Reg::LoadDist::DIST_NORM>(srcValue, srcAddr, srcReg);
            Reg::DataCopy<T, Reg::StoreDist::DIST_PACK4_B32>(dstAddr, (Reg::RegTensor<T>&)srcValue, dstReg, preg);
        }
    }
}

// sliceSize==1 fast path lives in its own file (crisp, distinct class -- single-core scalar reduction). Pulled
// in here, after the subword widen/narrow helpers it reuses, so the dispatcher can route to it.
#include "scatter_reduce_common_scalar.h"

// sliceSize==1 的 MAX/MIN 硬件原子路径(同款 FRAGMENT 约定)。放在 scalar.h 之后, 供 Process() 在
// 落到 sort 行折叠之前优先路由。
#include "scatter_reduce_common_atomic.h"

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
    using AccT = typename Conditional<
        sizeof(PARAMS_T) == 4, PARAMS_T,
        typename Conditional<AscendC::IsSameType<PARAMS_T, half>::value, float, int32_t>::type>::type;
    // 更新行的深预取深度: 散列搬入是延迟受限的, 多留几笔在途。AHEAD 少一笔, 留给正在折叠的那行。
    // UB_BLOCK_BYTES 定义在 struct.h(host/kernel 共用, 不便引 AscendC 命名空间), 在此绑定校验。
    static_assert(ScatterReduceCommon::UB_BLOCK_BYTES == AscendC::ONE_BLK_SIZE,
                  "UB_BLOCK_BYTES 必须与 AscendC::ONE_BLK_SIZE 一致");
    static constexpr int32_t PREFETCH_DEPTH = 8;
    static constexpr int32_t PREFETCH_AHEAD = PREFETCH_DEPTH - 1;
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
                                           ADDR_T varFirstDim, ADDR_T c0, ADDR_T chunkW, ADDR_T sAlign,
                                           LocalTensor<AccT>& accUb, LocalTensor<PARAMS_T>& varUb,
                                           LocalTensor<AccT>& rowAccUb, LocalTensor<int32_t>& tmp,
                                           TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, event_t evMV0,
                                           event_t evVM3, event_t evM3M2, const DataCopyExtParams& cp,
                                           const DataCopyExtParams& cpAcc, const DataCopyPadExtParams<PARAMS_T>& pad,
                                           ADDR_T& ownerSplitRow, ADDR_T& ownerSplitEnd);
    __aicore__ inline void SortPhase3bCombine(ADDR_T M, ADDR_T sliceSize, ADDR_T c0, ADDR_T chunkW, ADDR_T sAlign,
                                              ADDR_T ownerSplitRow, ADDR_T ownerSplitEnd, LocalTensor<AccT>& accUb,
                                              LocalTensor<PARAMS_T>& varUb, LocalTensor<AccT>& rowAccUb,
                                              LocalTensor<int32_t>& tmp, event_t evMV0, event_t evVM3, event_t evM3M2,
                                              event_t evVM2, const DataCopyExtParams& cp,
                                              const DataCopyExtParams& cpAcc, const DataCopyPadExtParams<PARAMS_T>& pad,
                                              const DataCopyPadExtParams<AccT>& padAcc);
    // sort-based ROW-split reducer for DIV (defined in scatter_reduce_common_sort.h): same global sort, but
    // every core owns the segments whose START is in its count-balanced position range and divides those whole
    // rows IN PLACE across the full slice -- a divide chain cannot be split across cores (the divisor product
    // overflows), so each row is owned by one core, no combine. Each core walks only O(M/P) positions (the
    // column-split's O(M) walk blew up at large M). Shares Phase 1 via SortIndices.
    __aicore__ inline void SortDivRowProcess(ADDR_T M, ADDR_T sliceSize, ADDR_T varFirstDim);
    // sliceSize==1 for M (or varFirstDim) beyond the scalar UB cap, ALL modes (MUL/DIV/MAX/MIN): reuse Phase-1
    // SortIndices, then fold each var row's updates with a SCALAR op (no width-1 vector, so sort CAN do
    // sliceSize==1). Row-ownership split (each core owns segments STARTING in its range, whole, no combine, no
    // barrier); DataCopyPad coherent write. AccT intermediate -> correct (no fp16 overflow) for every dtype.
    __aicore__ inline void SortScalarSliceSize1(ADDR_T M, ADDR_T varFirstDim);
    // Phase 1 of both sort reducers: core 0 sorts indices into sortedIdx/originPos workspace, then SyncAll.
    __aicore__ inline void SortIndices(ADDR_T M);
    // 取排序槽 k 对应的**完整**行号。窄档直接读 sortedIdx(它就是完整 index); 宽档 sortedIdx 只存
    // lo(低 30 位), 完整值由 originPos 回读原始 int64 索引得到 —— 这样消费者无需桶边界表, 也天然
    // 避免"跨桶 lo 相同被误判为同一行"的坑。
    __aicore__ inline ADDR_T RowOf(ADDR_T k);
    // SortIndices sub-phases (pure code-motion split of SortIndices; same execution order, same sync pairing):
    //   SortIndicesSmallM  : M<=tiling_.sortTile fast path -- core 0 single AscendC::Sort + collective DCCI + SyncAll.
    //   SortLocalRuns      : large-M phase 2 -- each core sorts its runLen0-wide chunks (pad tail with SENT),
    //                        writes them into the curSel buffer, then the collective DCCI + SyncAll.
    //   SortMergeTree      : large-M merge tree -- each round each core emits its merge-path slice; flips curSel.
    __aicore__ inline void SortIndicesSmallM(ADDR_T M);
    __aicore__ inline void SortLocalRuns(ADDR_T M, ADDR_T P2, ADDR_T runLen0, int curSel);
    __aicore__ inline void SortMergeTree(ADDR_T M, ADDR_T P2, ADDR_T runLen0, ADDR_T nRounds, int curSel);
    // 左边缘段的折叠(定义在 scatter_reduce_common_sort.h): 只算范围内部分, 落 partial 供 3b 合并。
    __aicore__ inline void FoldSpilledLeftEdge(
        ADDR_T& k, ADDR_T posEnd, ADDR_T varFirstDim, ADDR_T sliceSize, ADDR_T c0, ADDR_T chunkW, ADDR_T sAlign,
        LocalTensor<AccT>& accUb, LocalTensor<PARAMS_T>& varUb, LocalTensor<AccT>& rowAccUb, LocalTensor<int32_t>& tmp,
        TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, event_t evMV0, event_t evVM3, event_t evM3M2,
        const DataCopyExtParams& cp, const DataCopyExtParams& cpAcc, const DataCopyPadExtParams<PARAMS_T>& pad);
    // 跳过归前一个核的左边缘段(定义在 scatter_reduce_common_sort.h)。
    __aicore__ inline ADDR_T SkipSpilledLeftEdge(ADDR_T k, ADDR_T M);
    // 本核是否整体接管该段(定义在 scatter_reduce_common_sort.h)。
    __aicore__ inline bool TakeSegmentWhole(ADDR_T segEnd, ADDR_T posEnd);
    // 取较小值。
    __aicore__ inline ADDR_T MinAddr(ADDR_T a, ADDR_T b);
    // phase-3 的列切分上限不在 kernel 侧定死: host 用 GetCoreMemSize 取到 UB 实测容量, 按类型折算
    // 每列存活开销(accUb+rowAccUb+varUb+updQue深度8+tmp)后反解, 经 tiling 的 ubChunkMax 下发。
    // sliceSize 只是被切成若干个这样的 chunk, 不构成上限, 故任一轴再大也不会不支持。
    // Shared deep-prefetch fold skeleton for MUL and MAX/MIN (defined in scatter_reduce_common_sort.h): primes
    // the scattered loads, keeps AHEAD in flight, and applies the Mode-selected fold (MUL product / MAX/MIN
    // max-min) per row with each path's exact PipeBarrier rhythm. MulRangeIntoAcc / MaxMinRangeIntoAcc are thin
    // wrappers over it; `tmp` is read only by the MAX/MIN int8 sign-extend (may be empty on the MUL path).
    __aicore__ inline void FoldRangeIntoAcc(LocalTensor<AccT>& accUb, LocalTensor<AccT>& rowAccUb,
                                            LocalTensor<int32_t>& tmp, TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue,
                                            ADDR_T startJ, ADDR_T endJ, ADDR_T rowStride, ADDR_T colOff, ADDR_T width,
                                            const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad);
    // Deep-prefetch LOAD-MANAGEMENT shared by the fold (FoldRangeIntoAcc) and the divide (DivRangeIntoVar)
    // skeletons (defined in scatter_reduce_common_sort.h). These do ONLY the scattered-load queue management
    // (originPos GetValue -> AllocTensor -> DataCopyPad -> EnQue); the DeQue + per-row consume + FreeTensor stay
    // in each caller so each path keeps its own barrier rhythm untouched.
    //   PrimePrefetch  : prime the first `primed` (= min(cnt, AHEAD)) scattered loads before the consume loop.
    //   PrefetchAhead  : inside the consume loop, prefetch the row AHEAD ahead of `j` while it is still in range.
    __aicore__ inline void PrimePrefetch(TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, ADDR_T startJ, ADDR_T primed,
                                         ADDR_T rowStride, ADDR_T colOff, const DataCopyExtParams& cp,
                                         const DataCopyPadExtParams<PARAMS_T>& pad);
    __aicore__ inline void PrefetchAhead(TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, ADDR_T startJ, ADDR_T j,
                                         ADDR_T cnt, ADDR_T AHEAD, ADDR_T rowStride, ADDR_T colOff,
                                         const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad);
    // Deep-prefetch multiply of updates[originPos[startJ..endJ)] columns [colOff,colOff+width) INTO accUb
    // (already initialised by caller). rowStride is the full row width (updates rows are rowStride apart).
    __aicore__ inline void MulRangeIntoAcc(LocalTensor<AccT>& accUb, LocalTensor<AccT>& rowAccUb,
                                           LocalTensor<int32_t>& tmp, TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue,
                                           ADDR_T startJ, ADDR_T endJ, ADDR_T rowStride, ADDR_T colOff, ADDR_T width,
                                           const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad);
    // DivRangeIntoVar divides accUb (= var[row], in the ACC type) by the segment's updates in place. INTEGER
    // uses the exact int32 vector Div with 0-divisors replaced by 1 (so /0 keeps var, matching the reference,
    // and integer division stays order-independent); FLOAT divides in fp32 (/0 -> inf). updAcc holds the
    // widened update, tmp is the int 0->1 scratch.
    __aicore__ inline void DivRangeIntoVar(LocalTensor<AccT>& accUb, LocalTensor<AccT>& updAcc,
                                           LocalTensor<int32_t>& tmp, TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue,
                                           ADDR_T startJ, ADDR_T endJ, ADDR_T rowStride, ADDR_T colOff, ADDR_T width,
                                           const DataCopyExtParams& cp, const DataCopyPadExtParams<PARAMS_T>& pad);
    // MaxMinRangeIntoAcc folds the segment's updates into accUb (already seeded) by Mode's max/min -- the
    // MAX/MIN counterpart of MulRangeIntoAcc for the position-split reducer. Widens like MUL/DIV (int8/uint8
    // -> int32 with int8 sign-extended via tmp so the compare is signed-correct; fp16 -> float). rowAccUb is
    // the per-update widen scratch; tmp the int8 sign-extend scratch. max/min combine across cores, so this is
    // used for both whole segments and per-core partials.
    __aicore__ inline void MaxMinRangeIntoAcc(LocalTensor<AccT>& accUb, LocalTensor<AccT>& rowAccUb,
                                              LocalTensor<int32_t>& tmp,
                                              TQue<QuePosition::VECIN, PREFETCH_DEPTH>& updQue, ADDR_T startJ,
                                              ADDR_T endJ, ADDR_T rowStride, ADDR_T colOff, ADDR_T width,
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
    GlobalTensor<PARAMS_T> xGm_;            // updates
    GlobalTensor<PARAMS_T> outputGm_;       // var (in-place reduce target)
    GlobalTensor<INDICES_T> sortedIdxGm_;   // workspace: sorted index values [M] (key = 索引真值)
    GlobalTensor<int64_t> originPosGm_;     // workspace: original update position per sorted slot [M]
    GlobalTensor<INDICES_T> scratchKeysGm_; // workspace: K pre-merge sorted index runs [M] (tiled merge-sort)
    GlobalTensor<int64_t> scratchPosGm_;    // workspace: K pre-merge sorted position runs [M] (tiled merge-sort)
    // split-combine scratch: when one var row's segment spans several cores, each covering core writes its
    // in-range partial product to partialGm_[core] (one CHUNK-wide slot); the row's owner reads back the
    // consecutive covering cores' partials and combines (4 bytes per elem, reinterpreted to the ACC type).
    GlobalTensor<int32_t> partialGm_; // workspace: per-core partial product [blockNum * chunk]
    // 分桶路径复用整块排序 scratch(分桶不排序, 该区全程空闲), 需要知道它有多大。mAlign 只在 Init
    // 里算一次并在此留存 —— 不在第二处重算 padM: 两处算出不同 padM 会让各子区基址错位(见 Init 内
    // "分片阈值必须与 SortIndices 同源"那段), 这是同一个坑。
    ADDR_T wsUserBytes_{0};
    GM_ADDR userWsBase_{nullptr};
    uint32_t blockIdx_{0};
    ADDR_T xBlockOffSet_{0};
    ADDR_T currBlockTilingSize_{0};
    ADDR_T totalIdxn_{0};
};

template <typename PARAMS_T, typename INDICES_T, typename ADDR_T, uint8_t Mode>
__aicore__ inline void ScatterReduceSimt<PARAMS_T, INDICES_T, ADDR_T, Mode>::Init(GM_ADDR var, GM_ADDR indices,
                                                                                  GM_ADDR updates, GM_ADDR workspace)
{
    if (tiling_.sliceSize == 0) {
        return;
    }
    blockIdx_ = GetBlockIdx();
    xBlockOffSet_ = static_cast<ADDR_T>(tiling_.blockTilingSize) * blockIdx_;
    currBlockTilingSize_ = (blockIdx_ == tiling_.blockNum - 1) ? static_cast<ADDR_T>(tiling_.tailBlockTilingSize) :
                                                                 static_cast<ADDR_T>(tiling_.blockTilingSize);
    idxGm_.SetGlobalBuffer((__gm__ INDICES_T*)indices);
    xGm_.SetGlobalBuffer((__gm__ PARAMS_T*)updates);
    outputGm_.SetGlobalBuffer((__gm__ PARAMS_T*)var);
    // total index entries across all cores (front cores carry blockTilingSize, last carries the tail)
    totalIdxn_ = (static_cast<ADDR_T>(tiling_.blockTilingSize) * (static_cast<ADDR_T>(tiling_.blockNum) - 1) +
                  static_cast<ADDR_T>(tiling_.tailBlockTilingSize)) /
                 static_cast<ADDR_T>(tiling_.sliceSize);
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
        // The parallel merge-sort (SortIndices) pads M up to padM = P2*runLen0, where P2 is raised PAST
        // blockNum until runLen0 = ceil(M/P2) <= tiling_.sortTile. padM - M can reach ~P2 (thousands for M > ~1M),
        // so each region MUST be padM wide. The old "+128" margin assumed padM - M <= coreNum, which is FALSE
        // once P2 grows past coreNum -- the sort then wrote into the next region -> VEC_ERROR / wrong output on
        // large-index cases. Compute the exact padM here (mirrors SortIndices and the host tiling).
        // 分片阈值必须与 SortIndices 同源: 都读 host 下发的 tiling_.sortTile(host 按 UB 实测容量反解)。
        // 写死常量会与 SortIndices 算出不同的 padM(阈值越小 -> P2 越大 -> padM 越大), 差值可达 P2 量级,
        // 远超下面 +128 的余量, 于是各子区基址错位、排序写出区间重叠 -> 越界写/静默错值。
        const ADDR_T sortTile = static_cast<ADDR_T>(tiling_.sortTile);
        ADDR_T padM = totalIdxn_;
        if (totalIdxn_ > sortTile) {
            ADDR_T p2 = 1;
            while (p2 * 2 <= static_cast<ADDR_T>(tiling_.blockNum)) {
                p2 *= 2;
            }
            while ((totalIdxn_ + p2 - 1) / p2 > sortTile) {
                p2 *= 2;
            }
            padM = p2 * ((totalIdxn_ + p2 - 1) / p2);
        }
        const ADDR_T mAlign = (padM + 7) / 8 * 8 + 128; // 32B align (8 x 4B) on top of the true padM
        // layout: sortedIdx[M] | originPos[M] | scratchKeys[M] | scratchPos[M] | per-core partials.
        // scratchKeys/scratchPos hold the K pre-merge sorted runs that the tiled merge-sort folds into
        // sortedIdx/originPos (they are free during phase 3, where only partials are used).
        // layout: sortedIdx[mAlign x sizeof(INDICES_T)] | originPos[mAlign x 4]
        //       | scratchKeys[mAlign x sizeof(INDICES_T)] | scratchPos[mAlign x 4] | partials
        // key 是索引真值, 故两个 key 区按索引类型宽度计; host 的 workspace 公式必须同源。
        constexpr ADDR_T KEY_SZ = static_cast<ADDR_T>(sizeof(INDICES_T));
        constexpr ADDR_T POS_SZ = static_cast<ADDR_T>(sizeof(int64_t));
        sortedIdxGm_.SetGlobalBuffer((__gm__ INDICES_T*)userWs);
        originPosGm_.SetGlobalBuffer((__gm__ int64_t*)(userWs + mAlign * KEY_SZ));
        scratchKeysGm_.SetGlobalBuffer((__gm__ INDICES_T*)(userWs + mAlign * (KEY_SZ + POS_SZ)));
        scratchPosGm_.SetGlobalBuffer((__gm__ int64_t*)(userWs + mAlign * (2 * KEY_SZ + POS_SZ)));
        partialGm_.SetGlobalBuffer((__gm__ int32_t*)(userWs + mAlign * 2 * (KEY_SZ + POS_SZ)));
        // 分桶路径要整块复用这片 scratch。容量按 host 的 workspace 公式同源取:
        // 四个排序子区(sortedIdx/originPos/scratchKeys/scratchPos) + per-core partials。
        // partials 段按 host 公式是 blockNum * sliceAlign * 4, 这里保守只认前四段, 不把余量算进来。
        userWsBase_ = userWs;
        wsUserBytes_ = mAlign * 2 * (KEY_SZ + POS_SZ);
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
    if constexpr (Mode == MODE_MUL || Mode == MODE_MAX || Mode == MODE_MIN) {
        // Product/max/min are order-independent (assoc.+comm.), so MUL/MAX/MIN share ONE path: global sort (core 0) +
        // count-balanced segment split (all cores), no atomics. Its only ceiling is fitting core 0's UB --
        // the M-index sort plus a single column chunk of the per-segment product -- both derived from the
        // buffer layout and UB size (no magic thresholds). sliceSize is column-tiled so it never limits; M
        // is bounded only by the single-core sort capacity.
        // sliceSize==1, small (M + varFirstDim fit single-core UB): 1D scalar reduce (product/max/min). One core
        // stages it all in UB and scalar-folds in fp32 -- crisply bounded, beats the multi-core sort's setup for
        // the tiny work. Cap is UB capacity (not a magic 256), so all realistic 1-D cases land here.
        if (sliceSize == 1 && totalIdxn_ > 0 && varFirstDim > 0 && tiling_.scalarPath != 0) {
            if (blockIdx_ == 0) {
                ScalarReduce1D<Mode, PARAMS_T, INDICES_T, ADDR_T>(pipe_, idxGm_, xGm_, outputGm_, totalIdxn_,
                                                                  varFirstDim);
            }
            return; // single core owns the whole 1D reduction (separate file: scatter_reduce_common_scalar.h)
        }
        // 🔴 本块必须排在所有其它路径**之前**(含 ss>=2 的原子切片与排序): 它是最快的一条,
        // 且入口是纯容量判定, 装不下自然回落。曾把它放在 ss>=2 分支之后, 结果 ss>=2
        // 永远到不了这里(ss>=2 的排序分支无条件 return)。
        // MAX/MIN + dtype 有硬件原子(或 uint8 走 workspace 合并) + **触达行区间装得进 UB**: 每核持私有 UB 副本,
        // 命中全部在 UB 内折叠, 收尾只做一次整份 var 的原子写。每命中成本从 42.8ns(一次 32B GM
        // 原子事务)降到约 2~4ns(UB 内一次标量比较)。入口是纯容量判定, 装不下返回 false 回落下面
        // 的逐命中原子写, 不拒收。详见 atomic.h 中 UbResidentReduceRow1D 的头注(含为何这条路成立
        // 而分桶/每核重扫不成立: 不多扫一趟 M、不落盘、搬运不乘核数、无集合性 SyncAll)。
        // uint8 无硬件原子, 但本路径的跨核合并有 workspace 变体(不需要 x^0x80 变换), 故判据用
        // UsableRow1D 把 uint8 一并纳入 —— 实测 uint8 的 4 例(L1_337/L1_291/L1_187/L1_233)
        // 在 v1 只接硬件原子时是 1.0x 未生效, 接上 workspace 合并后才能吃到这条路。
        if constexpr ((Mode == MODE_MAX || Mode == MODE_MIN) && IsAtomicMaxMinUsableRow1D<PARAMS_T>()) {
            if (totalIdxn_ > 0 && varFirstDim > 0 && sliceSize > 0) {
                const uint32_t tileU = (tiling_.atomicTile < ATOMIC_TILE_MAX) ?
                                           static_cast<uint32_t>(tiling_.atomicTile) :
                                           ATOMIC_TILE_MAX;
                if (UbResidentReduceRow1D<Mode, PARAMS_T, INDICES_T, ADDR_T>(
                        pipe_, idxGm_, xGm_, outputGm_, totalIdxn_, varFirstDim, sliceSize,
                        static_cast<ADDR_T>(blockIdx_), static_cast<ADDR_T>(tiling_.blockNum),
                        (tileU == 0U) ? 1U : tileU, static_cast<ADDR_T>(tiling_.ubUsable), userWsBase_, wsUserBytes_)) {
                    return;
                }
            }
        }
        // 🔴 分桶路径第二次实测否决(2026-10-28), 调用已摘除, bucket.h 保留不 include。
        //   第一次否决后定位到"桶号用 64 位整除"并改成移位, 实测**只快 0.2%**(L1_332
        //   3517704->3509850us) —— 那个假设是错的, 除法不是瓶颈。
        //   修正接线位置(放到 UB 驻留之后 + 限定 ss==1)后分桶确实有净收益: B 类 1.23~1.62x,
        //   每命中 27~35ns(折叠本身只 0.81ns, 其余全在分区的逐命中标量操作)。但仍不够:
        //   B 类预算是 26.3ns/命中(中位), L1_332 做到 G/N=0.091 仍差判据 0.1 的 10%。
        //   而且 93 例全范围实测显示它是**净负面**: 达标 16->18(+2) 但 13/32 例变慢,
        //   L1_171 直接掉出达标(G/N 1.244->0.068), 稀疏档 L0_001/L1_135 仍慢 26x。
        //   根因: 入口只有 M 规模门(pipeFloor), **没有命中密度门** —— 稀疏档照样全额付
        //   分区的固定开销。要再接必须先有运行期命中密度估计(抽样), 并把分区的逐命中标量
        //   操作降到 ~5ns 以下(AscendC 有 Scatter 向量散射 API 可用于阶段3暂存,
        //   见 asc/include/basic_api/kernel_operator_vec_scatter_intf.h —— 设计稿说
        //   "没查到 scatter API"那句是错的)。
        // MAX/MIN 任意 sliceSize、任意 dtype: 先试按行归属分桶。把"同一 var 行窗口的所有命中"聚到一个桶,
        // 由单核顺序折叠后整段写回, 取代"每命中一次 32B 原子写"(实测 42.8ns 固定事务开销, 与载荷字节
        // 无关 ⇒ 写次数就是天花板)。折叠是普通写而非原子写, uint8/int64 等无硬件原子的 dtype 也能走。
        // 入口是纯容量判定(桶数/暂存深度/tile/workspace 都要装得下), 装不下返回 false 回落老路, 不拒收。
        //
        // 为什么分桶优先于原子与排序(2026-10-28 实测依据):
        //   不达标集 202 例里 69 例未过, **全部是写主导**; 其带宽地板合计仅 47.6ms 而实测 108147ms,
        //   即 2274x 余量, 而判据只要中位 1.8x。原子与排序互选只能拿到中位 1.235x(用纯排序版
        //   out_substd_max_base.csv 实测比对), 且两者差距 1.1~1.9x 而 c_sort 模型误差达 ±2.5x
        //   ⇒ **按代价模型在两条老路之间仲裁是抛硬币, 已否决**。分桶直接消掉写事务数这个天花板。
        //
        // ⚠️ 仅在"每核至少拿到一个完整 tile"时才走分桶。这是结构条件而非经验阈值: 三阶段之间有 4 次
        //    集合性 SyncAll 与一次 counts/lcnt 清零, 若每核连一个 tile 都填不满, 这些固定开销无从摊薄,
        //    反而会把本已达标的小用例拖慢。tile 上限 BUCKET_TILE_MAX, 故门槛 = blockNum * 该上限。
        // 🔴 分桶接线已实测否决(2026-10-28), 调用已摘除, bucket.h 保留但不 include。
        //   L0 证伪集 5 例实测(分桶/原子): L0_001 0.039x、L1_135 0.038x、L1_086 0.408x、
        //   L1_263 1.065x、L1_332 1.215x —— 最好只 1.215x(判据需中位 1.8x), 且把主靶子
        //   L1_086 拖慢 2.45x、零命中的稀疏档拖慢 26x。
        //   设计稿"命中为 0 时开销退化成扫描一遍, 与原子路径等价"这句**是错的**: 分桶要对 M
        //   走两趟(计数 + 落 (row,value) 对), 外加 counts/lcnt 清零与 4 次集合性 SyncAll,
        //   而原子路径只走一趟向量化筛选。零命中时前者全额付费、后者几乎免费。
        //   接线本身没问题(本次 .o 指纹变更已证实 bucket.h 之前从未被编译进去), 问题在
        //   阶段3 把 M*(4+rowBytes) 字节落 GM 再读回这笔开销没有被收益抵掉。要再试必须先
        //   消掉"两趟扫 M"和"中间落盘"这两项, 不是调参能解决的。
        // sliceSize>=2 + MAX/MIN + dtype 有硬件原子: 先试原子切片写回(每命中搬 sliceSize 个连续元素,
        // DMA 粒度比 ss==1 更大更划算)。切片过宽装不下槽缓冲时返回 false, 回落下面的排序路径, 不拒收。
        // uint8 经 x^0x80 借 int8 原子, XFORM 现已在 SliceN 里接完整, 故 ss>=2 同样用 UsableRow1D 判据。
        if constexpr ((Mode == MODE_MAX || Mode == MODE_MIN) && IsAtomicMaxMinUsableRow1D<PARAMS_T>()) {
            if (sliceSize >= 2 && totalIdxn_ > 0 && varFirstDim > 0) {
                // 规格与 ss==1 同源: host 按实测 UB 反解(含 uint8 XFORM 的额外缓冲)后下发。
                const uint32_t tileSn = static_cast<uint32_t>(tiling_.atomicTile);
                const uint32_t slotsSn = static_cast<uint32_t>(tiling_.atomicSlots);
                if (AtomicReduceSliceN<Mode, PARAMS_T, INDICES_T, ADDR_T>(
                        pipe_, idxGm_, xGm_, outputGm_, totalIdxn_, varFirstDim, sliceSize,
                        static_cast<ADDR_T>(blockIdx_), static_cast<ADDR_T>(tiling_.blockNum), tileSn, slotsSn)) {
                    return;
                }
            }
        }
        // sliceSize>=2 -> sort with the column-tiled VECTOR fold (any M).
        if (sliceSize >= 2 && totalIdxn_ > 0 && varFirstDim > 0) {
            SortReduceProcess(totalIdxn_, sliceSize, varFirstDim);
            return;
        }
        // 🔴 分桶路径最终否决(2026-10-28, 三轮实测 + 逐阶段截断定位)。bucket.h 保留不 include。
        //   逐阶段耗时(L1_332, 完整 2641370us): 阶段1 2.6% / 阶段2+3 5.2% / **阶段4 92.1%**,
        //   而阶段4 里 DMA 只占 0.1%, 92% 全在标量折叠循环体。
        //   真因: 该例索引数据范围是 (0,1) —— 9782 万个索引全指向第 0/1 行, 全部命中落进
        //   **1 个桶**(共 280 个), 那个桶归 1 个核 ⇒ 1 核串行折叠 9782 万命中, 55 核空转。
        //   实测单核 24.9ns/命中, 比 A 类的 45ns/命中/核 还快 —— 折叠本身没问题, 是并行度坍塌。
        //   **分桶按行分并行, 而不达标集全是热点行分布, 所以它结构性不适用。**
        //   正解是 UbResidentReduceRow1D 的按 M 分并行 + 把判据放宽到"触达行区间装得下"
        //   (44/44 例的触达区间只有 1~101 行)。被否决的尝试留痕见 git 历史与本会话记录:
        //   桶号整除改移位(0.2%)、阶段4 整桶连续读(1.00x)、桶窗口压 32KB(未生效)。
        // sliceSize==1 + MAX/MIN + dtype 有硬件原子: 按 M 均分各核原子写回, 跳过全局排序。
        // 排序存在的理由是"把同一行的更新聚到一起再折叠", 而硬件原子归约在写回时就完成了这件事,
        // 于是 54MB 排序 workspace 与多趟归并一并省掉。MAX/MIN 可结合可交换且结果恒为某个输入
        // (scalar.h: "MAX/MIN never overflow"), 所以乱序归约与参考实现一致, 不引入不确定性。
        // 不支持原子的 dtype(uint8/int64)照旧落到下面的 sort 行折叠。
        // uint8 经 x^0x80 保序映射借 int8 原子(XFORM, 仅 Row1D 接完整), 故此处用 UsableRow1D 判据。
        if constexpr ((Mode == MODE_MAX || Mode == MODE_MIN) && IsAtomicMaxMinUsableRow1D<PARAMS_T>()) {
            if (sliceSize == 1 && totalIdxn_ > 0 && varFirstDim > 0) {
                // 规格取 min(tiling 下发值, 编译期上限): 下发值来自 host 按实测 UB 的反解,
                // 上限只因批内元数据数组开在标量栈上、尺寸必须是编译期常量。
                const uint32_t tileN = (tiling_.atomicTile < ATOMIC_TILE_MAX) ?
                                           static_cast<uint32_t>(tiling_.atomicTile) :
                                           ATOMIC_TILE_MAX;
                const uint32_t slotsN = (tiling_.atomicSlots < SLOT_NUM_MAX) ?
                                            static_cast<uint32_t>(tiling_.atomicSlots) :
                                            SLOT_NUM_MAX;
                AtomicReduceRow1D<Mode, PARAMS_T, INDICES_T, ADDR_T>(
                    pipe_, idxGm_, xGm_, outputGm_, totalIdxn_, varFirstDim, static_cast<ADDR_T>(blockIdx_),
                    static_cast<ADDR_T>(tiling_.blockNum), (tileN == 0U) ? 1U : tileN, (slotsN == 0U) ? 1U : slotsN);
                return;
            }
        }
        // sliceSize==1 too big for the scalar UB cap -> sort + SCALAR row-fold. The vector fold crashes at
        // width 1, but a scalar product per sorted row segment does not -- so sort handles sliceSize==1 here,
        // no UB limit and no SIMT atomic CAS storm. Replaces the old fp16-overflowing SIMT-atomic fallback.
        if (sliceSize == 1 && totalIdxn_ > 0 && varFirstDim > 0) {
            SortScalarSliceSize1(totalIdxn_, varFirstDim);
            return;
        }
    }
    if constexpr (Mode == MODE_DIV) {
        // sliceSize==1 small -> single-core scalar sequential divide (ScalarDiv1D: /0 keeps var for int, ->inf
        // for float, reference-exact). Large -> sort + scalar row-fold (sequential divide, same /0 rule).
        if (sliceSize == 1 && totalIdxn_ > 0 && varFirstDim > 0 && tiling_.scalarPath != 0) {
            if (blockIdx_ == 0) {
                ScalarDiv1D<PARAMS_T, INDICES_T, ADDR_T>(pipe_, idxGm_, xGm_, outputGm_, totalIdxn_, varFirstDim);
            }
            return;
        }
        if (sliceSize >= 2 && totalIdxn_ > 0 && varFirstDim > 0) {
            SortDivRowProcess(totalIdxn_, sliceSize, varFirstDim); // sliceSize>=2: row-split in-place divide
            return;
        }
        if (sliceSize == 1 && totalIdxn_ > 0 && varFirstDim > 0) {
            SortScalarSliceSize1(totalIdxn_, varFirstDim); // sliceSize==1 large: sort + scalar divide
            return;
        }
    }
    // Empty (M==0 or varFirstDim==0): nothing to reduce -> fall through and return (no-op). No SIMT path remains.
}
} // namespace ScatterReduceCommon

#endif // SCATTER_REDUCE_COMMON_SIMT_H
