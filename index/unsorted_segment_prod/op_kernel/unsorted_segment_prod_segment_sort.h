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
 * \file unsorted_segment_prod_segment_sort.h
 * \brief v13-B: segment 排序归约模板(全局并行归并排序 + 每核连续段累乘, 零 CAS)
 */

#ifndef UNSORTED_SEGMENT_PROD_SEGMENT_SORT_H
#define UNSORTED_SEGMENT_PROD_SEGMENT_SORT_H

#include "../unsorted_segment_common/arch35/unsorted_segment_base.h"

namespace UnsortedSegmentProd {
using namespace AscendC;

// 单次 AscendC::Sort 的容量上限(32 对齐)。超过则走并行归并排序。
constexpr uint32_t SEG_SORT_TILE = 8192;
// 排序 key 为 int32, 用 INT32_MAX 作 padding 哨兵: 排在所有合法 segment_id 之后。
constexpr int32_t SEG_SORT_SENTINEL = 2147483647;
// 深度预取: 散射行加载是延迟受限的, 保持多笔 DMA 在飞行中以隐藏延迟。
constexpr int32_t SEG_PREFETCH_DEPTH = 8;
constexpr uint32_t SEG_SORT_PAD = 2 * 32;
constexpr SortConfig segSortConfig{SortType::RADIX_SORT, false};

/**
 * segment 排序归约 kernel。
 * X_T   : x/output 的元素类型(限 4 字节: fp32/int32/uint32)
 * IDS_T : segment_ids 的类型(int32/int64)
 * ADDR_T: 地址/计数类型(int64_t)
 */
template <typename X_T, typename IDS_T, typename ADDR_T>
class KernelProdSegmentSort {
public:
    __aicore__ inline KernelProdSegmentSort(const UnsortedSegment::UnsortedSegmentProdSegmentSortTilingData& tiling,
                                            TPipe& pipe)
        : td_(tiling), pipe_(pipe)
    {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR segmentIds, GM_ADDR output, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    // ---- Phase1: 全局排序 ----
    __aicore__ inline void SortSegmentIds(ADDR_T rowNum);
    __aicore__ inline void SortSingleCore(ADDR_T rowNum);
    __aicore__ inline void SortLocalRuns(ADDR_T rowNum, ADDR_T runCnt, ADDR_T runLen, int32_t curSel);
    __aicore__ inline void SortMergeTree(ADDR_T runCnt, ADDR_T runLen, ADDR_T roundNum, int32_t curSel);
    // ---- Phase2: 每核连续段累乘 ----
    __aicore__ inline void ReduceSegments(ADDR_T rowNum);
    __aicore__ inline void FoldOwnedSegments(ADDR_T posBegin, ADDR_T posEnd, ADDR_T rowNum, ADDR_T colOffset,
                                             ADDR_T colWidth, ADDR_T partialStride, LocalTensor<X_T>& accUb,
                                             TQue<QuePosition::VECIN, SEG_PREFETCH_DEPTH>& rowQue, event_t evMte2ToV,
                                             event_t evVToMte3, event_t evMte3ToMte2, const DataCopyExtParams& copyCol,
                                             const DataCopyPadExtParams<X_T>& padCol, int32_t& splitSeg,
                                             ADDR_T& splitSegEnd);
    __aicore__ inline void CombineSplitSegment(ADDR_T rowNum, ADDR_T colOffset, ADDR_T colWidth, ADDR_T partialStride,
                                               int32_t splitSeg, ADDR_T splitSegEnd, LocalTensor<X_T>& accUb,
                                               LocalTensor<X_T>& tmpUb, event_t evMte2ToV, event_t evVToMte3,
                                               event_t evMte3ToMte2, event_t evVToMte2,
                                               const DataCopyExtParams& copyCol,
                                               const DataCopyPadExtParams<X_T>& padCol);
    // ---- 累乘辅助 ----
    __aicore__ inline void PrimeRowPrefetch(TQue<QuePosition::VECIN, SEG_PREFETCH_DEPTH>& rowQue, ADDR_T posStart,
                                            ADDR_T primeCnt, ADDR_T colOffset, const DataCopyExtParams& copyCol,
                                            const DataCopyPadExtParams<X_T>& padCol);
    __aicore__ inline void PrefetchNextRow(TQue<QuePosition::VECIN, SEG_PREFETCH_DEPTH>& rowQue, ADDR_T posStart,
                                           ADDR_T cur, ADDR_T cnt, ADDR_T ahead, ADDR_T colOffset,
                                           const DataCopyExtParams& copyCol, const DataCopyPadExtParams<X_T>& padCol);
    __aicore__ inline void MulRowsIntoAcc(LocalTensor<X_T>& accUb, TQue<QuePosition::VECIN, SEG_PREFETCH_DEPTH>& rowQue,
                                          ADDR_T posStart, ADDR_T posEnd, ADDR_T colOffset, ADDR_T colWidth,
                                          const DataCopyExtParams& copyCol, const DataCopyPadExtParams<X_T>& padCol);
    __aicore__ inline void LoadCols(LocalTensor<X_T>& dstUb, const GlobalTensor<X_T>& srcGm, ADDR_T offset,
                                    event_t evMte2ToV, const DataCopyExtParams& copyCol,
                                    const DataCopyPadExtParams<X_T>& padCol);
    __aicore__ inline void StoreCols(LocalTensor<X_T>& srcUb, const GlobalTensor<X_T>& dstGm, ADDR_T offset,
                                     event_t evVToMte3, const DataCopyExtParams& copyCol);

    const UnsortedSegment::UnsortedSegmentProdSegmentSortTilingData& td_;
    TPipe& pipe_;
    GlobalTensor<IDS_T> idsGm_;
    GlobalTensor<X_T> xGm_;
    GlobalTensor<X_T> outputGm_;
    GlobalTensor<int32_t> sortedIdsGm_;   // workspace: 排序后的 segment_id[M]
    GlobalTensor<uint32_t> originPosGm_;  // workspace: 每个排序位置对应的原始行号[M]
    GlobalTensor<int32_t> scratchIdsGm_;  // workspace: 归并排序的 ping-pong 缓冲(key)
    GlobalTensor<uint32_t> scratchPosGm_; // workspace: 归并排序的 ping-pong 缓冲(pos)
    GlobalTensor<int32_t> partialGm_;     // workspace: 跨核边界 segment 的每核部分积
    uint32_t blockIdx_{0};
    ADDR_T rowNum_{0}; // 总 input 行数 M

    // Phase2 单次处理的列宽上限: 由 UB 预算推导(acc + 预取双缓冲), 使 innerDim 不受限制。
    static constexpr uint32_t SEG_COL_BYTES = sizeof(X_T) + (SEG_PREFETCH_DEPTH + 1u) * sizeof(X_T);
    static constexpr ADDR_T SEG_COL_MAX = static_cast<ADDR_T>(((176u * 1024u) / SEG_COL_BYTES) / 32u * 32u);
};

template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::Init(GM_ADDR x, GM_ADDR segmentIds, GM_ADDR output,
                                                                       GM_ADDR workspace)
{
    if (td_.innerDim == 0 || td_.blockNum == 0) {
        return;
    }
    blockIdx_ = GetBlockIdx();
    idsGm_.SetGlobalBuffer((__gm__ IDS_T*)segmentIds);
    xGm_.SetGlobalBuffer((__gm__ X_T*)x);
    outputGm_.SetGlobalBuffer((__gm__ X_T*)output);

    // 总 input 行数: 前置核各 blockTilingSize 元素, 末核 tailBlockTilingSize 元素, 除以行宽
    rowNum_ = (static_cast<ADDR_T>(td_.blockTilingSize) * (static_cast<ADDR_T>(td_.blockNum) - 1) +
               static_cast<ADDR_T>(td_.tailBlockTilingSize)) /
              static_cast<ADDR_T>(td_.innerDim);

    // workspace 前段是系统预留区(SyncAll 等同步原语使用), 必须用 GetUserWorkspace 跳过。
    GM_ADDR userWs = GetUserWorkspace(workspace);
    if (userWs == nullptr) {
        // 未提供 workspace: 把 blockIdx_ 推到 blockNum 之外, 使 Process 在解引用任何 workspace 张量前返回。
        blockIdx_ = static_cast<uint32_t>(td_.blockNum);
        return;
    }
    // 并行归并排序会把 M 补齐到 padM = runCnt × runLen(runCnt 抬升到 runLen <= SEG_SORT_TILE),
    // 故每个区必须按 padM 宽度分配, 否则排序会写到下一个区 -> 数据踩踏。此处与 host tiling 用同一算法。
    ADDR_T padM = rowNum_;
    if (rowNum_ > static_cast<ADDR_T>(SEG_SORT_TILE)) {
        ADDR_T runCnt = 1;
        while (runCnt * 2 <= static_cast<ADDR_T>(td_.blockNum)) {
            runCnt *= 2;
        }
        while ((rowNum_ + runCnt - 1) / runCnt > static_cast<ADDR_T>(SEG_SORT_TILE)) {
            runCnt *= 2;
        }
        padM = runCnt * ((rowNum_ + runCnt - 1) / runCnt);
    }
    const ADDR_T mAlign = (padM + 7) / 8 * 8 + 128; // 32B(8×4B) 对齐 + 余量
    // 布局: sortedIds[mAlign] | originPos[mAlign] | scratchIds[mAlign] | scratchPos[mAlign] | partials[blockNum][*]
    sortedIdsGm_.SetGlobalBuffer((__gm__ int32_t*)userWs);
    originPosGm_.SetGlobalBuffer((__gm__ uint32_t*)(userWs + mAlign * sizeof(int32_t)));
    scratchIdsGm_.SetGlobalBuffer((__gm__ int32_t*)(userWs + 2 * mAlign * sizeof(int32_t)));
    scratchPosGm_.SetGlobalBuffer((__gm__ uint32_t*)(userWs + 3 * mAlign * sizeof(int32_t)));
    partialGm_.SetGlobalBuffer((__gm__ int32_t*)(userWs + 4 * mAlign * sizeof(int32_t)));
}

// ======================== Phase1: 全局排序 ========================

// M <= SEG_SORT_TILE 的快路径: 核 0 做一次 AscendC::Sort, 写回 sortedIds/originPos,
// 然后 DCCI + SyncAll -- Phase2 中每个核都会用 scalar GetValue 读这两个数组,
// 不刷新核 0 的写入并让其它核的旧缓存行失效, 那些读可能取到过期数据。
template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::SortSingleCore(ADDR_T rowNum)
{
    constexpr int32_t shiftOff = 32 / sizeof(int32_t);
    constexpr uint32_t tilePad = (SEG_SORT_TILE + 31) / 32 * 32;
    if (blockIdx_ == 0) {
        TBuf<TPosition::VECCALC> rawBuf, keyBuf, sortedBuf, posBuf;
        pipe_.InitBuffer(rawBuf, tilePad * sizeof(IDS_T) + SEG_SORT_PAD);
        pipe_.InitBuffer(keyBuf, tilePad * sizeof(int32_t) + SEG_SORT_PAD);
        pipe_.InitBuffer(sortedBuf, (tilePad + shiftOff) * sizeof(int32_t) + SEG_SORT_PAD);
        pipe_.InitBuffer(posBuf, tilePad * sizeof(uint32_t) + SEG_SORT_PAD);
        LocalTensor<IDS_T> rawUb = rawBuf.Get<IDS_T>();
        LocalTensor<int32_t> keyUb = keyBuf.Get<int32_t>();
        LocalTensor<uint32_t> posUb = posBuf.Get<uint32_t>();
        LocalTensor<int32_t> sortedUb = sortedBuf.Get<int32_t>()[shiftOff];
        DataCopyPadExtParams<IDS_T> padIds{false, 0, 0, 0};
        const event_t evMte2ToV = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
        const event_t evVToMte3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
        DataCopyExtParams copyIds{1, static_cast<uint32_t>(rowNum * sizeof(IDS_T)), 0, 0, 0};
        if constexpr (sizeof(IDS_T) == 8) {
            // int64 segment_id: 先搬入再 Cast 成 int32 排序 key(合法 id < outputOuterDim <= INT32_MAX)
            DataCopyPad(rawUb, idsGm_, copyIds, padIds);
            SetFlag<HardEvent::MTE2_V>(evMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(evMte2ToV);
            Cast(keyUb, rawUb, RoundMode::CAST_NONE, static_cast<int32_t>(rowNum));
            PipeBarrier<PIPE_V>();
        } else {
            DataCopyPad(keyUb, idsGm_, copyIds, padIds);
            SetFlag<HardEvent::MTE2_V>(evMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(evMte2ToV);
        }
        AscendC::Sort<int32_t, true, segSortConfig>(sortedUb, posUb, keyUb, static_cast<uint32_t>(rowNum));
        DataCopyExtParams copyOut{1, static_cast<uint32_t>(rowNum * sizeof(int32_t)), 0, 0, 0};
        SetFlag<HardEvent::V_MTE3>(evVToMte3);
        WaitFlag<HardEvent::V_MTE3>(evVToMte3);
        DataCopyPad(sortedIdsGm_, sortedUb, copyOut);
        DataCopyPad(originPosGm_, posUb, copyOut);
    }
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(
        sortedIdsGm_);
    AscendC::SyncAll();
}

// 并行归并排序第一步: 每核排序自己负责的若干等长 run(run r = blockIdx_, blockIdx_+blockNum, ...),
// 每个 run 的尾部用哨兵补齐到 runLen(使所有 run 等长, 一个核的切片不会跨越多个归并对)。
template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::SortLocalRuns(ADDR_T rowNum, ADDR_T runCnt,
                                                                                ADDR_T runLen, int32_t curSel)
{
    constexpr int32_t shiftOff = 32 / sizeof(int32_t);
    constexpr uint32_t tilePad = (SEG_SORT_TILE + 31) / 32 * 32;
    const ADDR_T blockNum = static_cast<ADDR_T>(td_.blockNum);
    {
        TBuf<TPosition::VECCALC> rawBuf, keyBuf, sortedBuf, posBuf;
        pipe_.InitBuffer(rawBuf, tilePad * sizeof(IDS_T) + SEG_SORT_PAD);
        pipe_.InitBuffer(keyBuf, tilePad * sizeof(int32_t) + SEG_SORT_PAD);
        pipe_.InitBuffer(sortedBuf, (tilePad + shiftOff) * sizeof(int32_t) + SEG_SORT_PAD);
        pipe_.InitBuffer(posBuf, tilePad * sizeof(uint32_t) + SEG_SORT_PAD);
        LocalTensor<IDS_T> rawUb = rawBuf.Get<IDS_T>();
        LocalTensor<int32_t> keyUb = keyBuf.Get<int32_t>();
        LocalTensor<uint32_t> posUb = posBuf.Get<uint32_t>();
        LocalTensor<int32_t> sortedUb = sortedBuf.Get<int32_t>()[shiftOff];
        DataCopyPadExtParams<IDS_T> padIds{false, 0, 0, 0};
        const event_t evMte2ToV = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
        const event_t evVToS = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
        const event_t evSToMte3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_MTE3));
        const event_t evMte3ToMte2 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_MTE2));
        for (ADDR_T r = static_cast<ADDR_T>(blockIdx_); r < runCnt; r += blockNum) {
            const ADDR_T runStart = r * runLen;
            const ADDR_T realLen = (runStart >= rowNum) ? 0 :
                                                          ((rowNum - runStart < runLen) ? (rowNum - runStart) : runLen);
            if (realLen > 0) {
                DataCopyExtParams copyIds{1, static_cast<uint32_t>(realLen * sizeof(IDS_T)), 0, 0, 0};
                if constexpr (sizeof(IDS_T) == 8) {
                    DataCopyPad(rawUb, idsGm_[runStart], copyIds, padIds);
                    SetFlag<HardEvent::MTE2_V>(evMte2ToV);
                    WaitFlag<HardEvent::MTE2_V>(evMte2ToV);
                    Cast(keyUb, rawUb, RoundMode::CAST_NONE, static_cast<int32_t>(realLen));
                    PipeBarrier<PIPE_V>();
                } else {
                    DataCopyPad(keyUb, idsGm_[runStart], copyIds, padIds);
                    SetFlag<HardEvent::MTE2_V>(evMte2ToV);
                    WaitFlag<HardEvent::MTE2_V>(evMte2ToV);
                }
                AscendC::Sort<int32_t, true, segSortConfig>(sortedUb, posUb, keyUb, static_cast<uint32_t>(realLen));
                // Sort 返回的是 run 内的相对位置, 加上 run 起点还原为全局原始行号
                Adds(posUb.template ReinterpretCast<int32_t>(), posUb.template ReinterpretCast<int32_t>(),
                     static_cast<int32_t>(runStart), static_cast<int32_t>(realLen));
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_S>(evVToS);
            WaitFlag<HardEvent::V_S>(evVToS);
            for (ADDR_T p = realLen; p < runLen; p++) {
                sortedUb.SetValue(p, SEG_SORT_SENTINEL);
                posUb.SetValue(p, 0u);
            }
            DataCopyExtParams copyOut{1, static_cast<uint32_t>(runLen * sizeof(int32_t)), 0, 0, 0};
            SetFlag<HardEvent::S_MTE3>(evSToMte3);
            WaitFlag<HardEvent::S_MTE3>(evSToMte3);
            if (curSel == 1) {
                DataCopyPad(sortedIdsGm_[runStart], sortedUb, copyOut);
                DataCopyPad(originPosGm_[runStart], posUb, copyOut);
            } else {
                DataCopyPad(scratchIdsGm_[runStart], sortedUb, copyOut);
                DataCopyPad(scratchPosGm_[runStart], posUb, copyOut);
            }
            SetFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2);
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2);
        }
    }
    // 把本核的 run 刷到 GM 并让其它核的旧缓存行失效, 供下一轮归并的跨核 scalar 读取
    AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(
        sortedIdsGm_);
    AscendC::SyncAll();
}

// 并行归并排序第二步: 二分归并树。每一轮, 每个核用 merge-path co-rank 直接算出自己那段
// [s*runLen, (s+1)*runLen) 输出所对应的两个输入 run 的起点, 从而独立产出自己的切片 --
// 归并同样跑在所有核上, 而不是只由核 0 串行完成。每轮结束翻转 ping-pong 缓冲。
template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::SortMergeTree(ADDR_T runCnt, ADDR_T runLen,
                                                                                ADDR_T roundNum, int32_t curSel)
{
    constexpr uint32_t tilePad = (SEG_SORT_TILE + 31) / 32 * 32;
    const ADDR_T blockNum = static_cast<ADDR_T>(td_.blockNum);
    TBuf<TPosition::VECCALC> outIdsBuf, outPosBuf;
    pipe_.InitBuffer(outIdsBuf, tilePad * sizeof(int32_t) + SEG_SORT_PAD);
    pipe_.InitBuffer(outPosBuf, tilePad * sizeof(uint32_t) + SEG_SORT_PAD);
    LocalTensor<int32_t> outIdsUb = outIdsBuf.Get<int32_t>();
    LocalTensor<uint32_t> outPosUb = outPosBuf.Get<uint32_t>();
    const event_t evSToMte3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::S_MTE3));
    const event_t evMte3ToS = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_S));
    for (ADDR_T round = 0; round < roundNum; round++) {
        const ADDR_T curRunLen = runLen << round; // 本轮输入 run 的长度
        const ADDR_T pairLen = curRunLen * 2;     // 一对 run 归并后的长度
        GlobalTensor<int32_t> curIds = (curSel == 1) ? sortedIdsGm_ : scratchIdsGm_;
        GlobalTensor<uint32_t> curPos = (curSel == 1) ? originPosGm_ : scratchPosGm_;
        for (ADDR_T s = static_cast<ADDR_T>(blockIdx_); s < runCnt; s += blockNum) {
            const ADDR_T outBase = s * runLen;
            const ADDR_T pairBase = (outBase / pairLen) * pairLen;
            const ADDR_T leftBase = pairBase;
            const ADDR_T rightBase = pairBase + curRunLen;
            const ADDR_T localLo = outBase - pairBase; // 本切片在这一对 run 的归并输出中的偏移
            // merge-path co-rank: 找最大的 i, 使 left[i-1] <= right[localLo-i]
            ADDR_T lo = (localLo > curRunLen) ? (localLo - curRunLen) : 0;
            ADDR_T hi = (localLo < curRunLen) ? localLo : curRunLen;
            while (lo < hi) {
                const ADDR_T mid = (lo + hi + 1) / 2;
                const int32_t leftVal = curIds.GetValue(leftBase + mid - 1);
                const ADDR_T rj = localLo - mid;
                const int32_t rightVal = (rj >= curRunLen) ? SEG_SORT_SENTINEL : curIds.GetValue(rightBase + rj);
                if (leftVal <= rightVal) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            ADDR_T li = leftBase + lo;
            ADDR_T ri = rightBase + (localLo - lo);
            const ADDR_T lEnd = leftBase + curRunLen;
            const ADDR_T rEnd = rightBase + curRunLen;
            for (ADDR_T o = 0; o < runLen; o++) {
                bool takeLeft;
                if (li >= lEnd) {
                    takeLeft = false;
                } else if (ri >= rEnd) {
                    takeLeft = true;
                } else {
                    takeLeft = (curIds.GetValue(li) <= curIds.GetValue(ri));
                }
                if (takeLeft) {
                    outIdsUb.SetValue(o, curIds.GetValue(li));
                    outPosUb.SetValue(o, curPos.GetValue(li));
                    li++;
                } else {
                    outIdsUb.SetValue(o, curIds.GetValue(ri));
                    outPosUb.SetValue(o, curPos.GetValue(ri));
                    ri++;
                }
            }
            DataCopyExtParams copySlice{1, static_cast<uint32_t>(runLen * sizeof(int32_t)), 0, 0, 0};
            SetFlag<HardEvent::S_MTE3>(evSToMte3);
            WaitFlag<HardEvent::S_MTE3>(evSToMte3);
            if (curSel == 1) { // 输出写到另一块缓冲
                DataCopyPad(scratchIdsGm_[outBase], outIdsUb, copySlice);
                DataCopyPad(scratchPosGm_[outBase], outPosUb, copySlice);
            } else {
                DataCopyPad(sortedIdsGm_[outBase], outIdsUb, copySlice);
                DataCopyPad(originPosGm_[outBase], outPosUb, copySlice);
            }
            SetFlag<HardEvent::MTE3_S>(evMte3ToS);
            WaitFlag<HardEvent::MTE3_S>(evMte3ToS);
        }
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(sortedIdsGm_);
        curSel ^= 1;
        AscendC::SyncAll();
    }
}

// Phase1 入口: 产出 sortedIds[M](升序) + originPos[M](每个排序位置的原始行号), 末尾 SyncAll。
template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::SortSegmentIds(ADDR_T rowNum)
{
    if (rowNum <= static_cast<ADDR_T>(SEG_SORT_TILE)) {
        SortSingleCore(rowNum);
        return;
    }
    const ADDR_T blockNum = static_cast<ADDR_T>(td_.blockNum);
    ADDR_T runCnt = 1; // run 数取 <= blockNum 的最大 2 的幂 ...
    while (runCnt * 2 <= blockNum) {
        runCnt *= 2;
    }
    while ((rowNum + runCnt - 1) / runCnt > static_cast<ADDR_T>(SEG_SORT_TILE)) {
        runCnt *= 2;
    } // ... 再抬升到每个 run 能被单次 Sort 处理
    const ADDR_T runLen = (rowNum + runCnt - 1) / runCnt;
    ADDR_T roundNum = 0;
    {
        ADDR_T q = runCnt;
        while (q > 1) {
            q /= 2;
            roundNum++;
        }
    }
    // ping-pong: sel 0 = scratch, sel 1 = sortedIds/originPos。选择起始 sel 使最后一轮正好落在 sortedIds。
    const int32_t startSel = ((roundNum & 1) == 0) ? 1 : 0;
    SortLocalRuns(rowNum, runCnt, runLen, startSel);
    SortMergeTree(runCnt, runLen, roundNum, startSel);
}

// ======================== Phase2: 每核连续段累乘 ========================

// 预取起始若干笔散射行加载(originPos 决定行号, 因此是散射访问, 靠深度预取隐藏延迟)
template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::PrimeRowPrefetch(
    TQue<QuePosition::VECIN, SEG_PREFETCH_DEPTH>& rowQue, ADDR_T posStart, ADDR_T primeCnt, ADDR_T colOffset,
    const DataCopyExtParams& copyCol, const DataCopyPadExtParams<X_T>& padCol)
{
    for (ADDR_T p = 0; p < primeCnt; p++) {
        uint32_t row = originPosGm_.GetValue(posStart + p);
        LocalTensor<X_T> buf = rowQue.template AllocTensor<X_T>();
        DataCopyPad(buf, xGm_[static_cast<ADDR_T>(row) * static_cast<ADDR_T>(td_.innerDim) + colOffset], copyCol,
                    padCol);
        rowQue.EnQue(buf);
    }
}

// 消费循环内: 提前 ahead 笔发起下一行的加载, 保持流水
template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::PrefetchNextRow(
    TQue<QuePosition::VECIN, SEG_PREFETCH_DEPTH>& rowQue, ADDR_T posStart, ADDR_T cur, ADDR_T cnt, ADDR_T ahead,
    ADDR_T colOffset, const DataCopyExtParams& copyCol, const DataCopyPadExtParams<X_T>& padCol)
{
    if (cur + ahead < cnt) {
        uint32_t row = originPosGm_.GetValue(posStart + cur + ahead);
        LocalTensor<X_T> buf = rowQue.template AllocTensor<X_T>();
        DataCopyPad(buf, xGm_[static_cast<ADDR_T>(row) * static_cast<ADDR_T>(td_.innerDim) + colOffset], copyCol,
                    padCol);
        rowQue.EnQue(buf);
    }
}

// accUb *= 排序位置 [posStart, posEnd) 对应的各 input 行(列区间 [colOffset, colOffset+colWidth))。
// accUb 由调用方预置(output 当前值 或 该段第一行)。X_T 限 4 字节, 故 Mul 原生, 无需 Cast。
template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::MulRowsIntoAcc(
    LocalTensor<X_T>& accUb, TQue<QuePosition::VECIN, SEG_PREFETCH_DEPTH>& rowQue, ADDR_T posStart, ADDR_T posEnd,
    ADDR_T colOffset, ADDR_T colWidth, const DataCopyExtParams& copyCol, const DataCopyPadExtParams<X_T>& padCol)
{
    if (posStart >= posEnd) {
        return;
    }
    constexpr ADDR_T AHEAD = SEG_PREFETCH_DEPTH - 1; // 留一个缓冲给正在累乘的那一行
    const ADDR_T cnt = posEnd - posStart;
    const ADDR_T primeCnt = (cnt < AHEAD) ? cnt : AHEAD;
    PrimeRowPrefetch(rowQue, posStart, primeCnt, colOffset, copyCol, padCol);
    for (ADDR_T j = 0; j < cnt; j++) {
        LocalTensor<X_T> rowUb = rowQue.template DeQue<X_T>();
        PrefetchNextRow(rowQue, posStart, j, cnt, AHEAD, colOffset, copyCol, padCol);
        Mul(accUb, accUb, rowUb, static_cast<int32_t>(colWidth));
        rowQue.FreeTensor(rowUb);
    }
}

template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::LoadCols(LocalTensor<X_T>& dstUb,
                                                                           const GlobalTensor<X_T>& srcGm,
                                                                           ADDR_T offset, event_t evMte2ToV,
                                                                           const DataCopyExtParams& copyCol,
                                                                           const DataCopyPadExtParams<X_T>& padCol)
{
    DataCopyPad(dstUb, srcGm[offset], copyCol, padCol);
    SetFlag<HardEvent::MTE2_V>(evMte2ToV);
    WaitFlag<HardEvent::MTE2_V>(evMte2ToV);
}

template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::StoreCols(LocalTensor<X_T>& srcUb,
                                                                            const GlobalTensor<X_T>& dstGm,
                                                                            ADDR_T offset, event_t evVToMte3,
                                                                            const DataCopyExtParams& copyCol)
{
    SetFlag<HardEvent::V_MTE3>(evVToMte3);
    WaitFlag<HardEvent::V_MTE3>(evVToMte3);
    DataCopyPad(dstGm[offset], srcUb, copyCol);
}

// Phase2a: 折叠本核区间内【起始】的 segment。
//   - 完整落在区间内的 segment: 以 output 当前值起算, 连乘该段所有行, 直接写回 output(独占写, 无竞争)。
//   - 跨越本核右边界的 segment: 本核是它的 owner, 先写一个"纯 in-range 部分积"到 partialGm_[本核],
//     并返回 (segment, 段尾) 供 Phase2b 合并。
//   - 从左边界溢入的 segment(起点在本核之前): 属于前一个核, 本核只写自己那部分的部分积。
template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::FoldOwnedSegments(
    ADDR_T posBegin, ADDR_T posEnd, ADDR_T rowNum, ADDR_T colOffset, ADDR_T colWidth, ADDR_T partialStride,
    LocalTensor<X_T>& accUb, TQue<QuePosition::VECIN, SEG_PREFETCH_DEPTH>& rowQue, event_t evMte2ToV, event_t evVToMte3,
    event_t evMte3ToMte2, const DataCopyExtParams& copyCol, const DataCopyPadExtParams<X_T>& padCol, int32_t& splitSeg,
    ADDR_T& splitSegEnd)
{
    const ADDR_T innerDim = static_cast<ADDR_T>(td_.innerDim);
    const ADDR_T outputOuterDim = static_cast<ADDR_T>(td_.outputOuterDim);
    ADDR_T k = posBegin;
    // 左边界: 若本核起点与前一位置同属一个 segment, 说明该 segment 从前一个核溢入 -- 它归前核所有,
    // 本核只把自己覆盖的这部分行乘成部分积交出去。
    if (k > 0 && sortedIdsGm_.GetValue(k) == sortedIdsGm_.GetValue(k - 1)) {
        int32_t seg = sortedIdsGm_.GetValue(k);
        ADDR_T segStart = k;
        while (k < posEnd && sortedIdsGm_.GetValue(k) == seg) {
            k++;
        }
        if (seg >= 0 && static_cast<ADDR_T>(seg) < outputOuterDim) {
            // 纯部分积: 以本段第一行为起点(不含 output 初值, 避免把 output 重复计入)
            uint32_t firstRow = originPosGm_.GetValue(segStart);
            LoadCols(accUb, xGm_, static_cast<ADDR_T>(firstRow) * innerDim + colOffset, evMte2ToV, copyCol, padCol);
            MulRowsIntoAcc(accUb, rowQue, segStart + 1, k, colOffset, colWidth, copyCol, padCol);
            SetFlag<HardEvent::V_MTE3>(evVToMte3);
            WaitFlag<HardEvent::V_MTE3>(evVToMte3);
            DataCopyPad(partialGm_[static_cast<ADDR_T>(blockIdx_) * partialStride].template ReinterpretCast<X_T>(),
                        accUb, copyCol);
            SetFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2);
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2);
        }
    }
    while (k < posEnd && k < rowNum) {
        int32_t seg = sortedIdsGm_.GetValue(k);
        ADDR_T segStart = k;
        while (k < rowNum && sortedIdsGm_.GetValue(k) == seg) {
            k++;
        }
        ADDR_T segEnd = k;
        if (seg < 0 || static_cast<ADDR_T>(seg) >= outputOuterDim) {
            // 越界 segment_id: 按 prod 语义丢弃(与 SplitCol/Simt 一致)
            if (segEnd > posEnd) {
                break;
            }
            continue;
        }
        const ADDR_T outOffset = static_cast<ADDR_T>(seg) * innerDim + colOffset;
        if (segEnd <= posEnd) { // 完整落在本核区间: 以 output 当前值起算并写回
            LoadCols(accUb, outputGm_, outOffset, evMte2ToV, copyCol, padCol);
            MulRowsIntoAcc(accUb, rowQue, segStart, segEnd, colOffset, colWidth, copyCol, padCol);
            StoreCols(accUb, outputGm_, outOffset, evVToMte3, copyCol);
            // 写(MTE3)读的是 accUb, 下一个 segment 的加载(MTE2)会复用它 -> 等待写完成
            SetFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2);
            WaitFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2);
        } else { // 跨右边界: 本核是 owner, 先出纯部分积, 交由 Phase2b 合并
            uint32_t firstRow = originPosGm_.GetValue(segStart);
            LoadCols(accUb, xGm_, static_cast<ADDR_T>(firstRow) * innerDim + colOffset, evMte2ToV, copyCol, padCol);
            MulRowsIntoAcc(accUb, rowQue, segStart + 1, posEnd, colOffset, colWidth, copyCol, padCol);
            splitSeg = seg;
            splitSegEnd = segEnd;
            break;
        }
    }
}

// Phase2b: 跨核 segment 的 owner 核, 把后续覆盖核写下的部分积逐个乘进来, 再乘上 output 当前值, 写回 output。
// 本核没有跨界 segment 时是空操作。
template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::CombineSplitSegment(
    ADDR_T rowNum, ADDR_T colOffset, ADDR_T colWidth, ADDR_T partialStride, int32_t splitSeg, ADDR_T splitSegEnd,
    LocalTensor<X_T>& accUb, LocalTensor<X_T>& tmpUb, event_t evMte2ToV, event_t evVToMte3, event_t evMte3ToMte2,
    event_t evVToMte2, const DataCopyExtParams& copyCol, const DataCopyPadExtParams<X_T>& padCol)
{
    if (splitSeg < 0) {
        return;
    }
    const ADDR_T innerDim = static_cast<ADDR_T>(td_.innerDim);
    const ADDR_T outOffset = static_cast<ADDR_T>(splitSeg) * innerDim + colOffset;
    const ADDR_T blockNum = static_cast<ADDR_T>(td_.blockNum);
    // 覆盖核 = 位置区间起点仍落在该 segment 内的后续核(直接判定; 用 segEnd*P/M 反推会在下取整边界差一)
    for (ADDR_T c = static_cast<ADDR_T>(blockIdx_) + 1; c < blockNum && c * rowNum / blockNum < splitSegEnd; c++) {
        LoadCols(tmpUb, partialGm_.template ReinterpretCast<X_T>(), c * partialStride, evMte2ToV, copyCol, padCol);
        Mul(accUb, accUb, tmpUb, static_cast<int32_t>(colWidth));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(evVToMte2);
        WaitFlag<HardEvent::V_MTE2>(evVToMte2); // 乘法读完 tmpUb 才能被下一次加载覆盖
    }
    LoadCols(tmpUb, outputGm_, outOffset, evMte2ToV, copyCol, padCol); // 乘上 output 当前值
    Mul(accUb, accUb, tmpUb, static_cast<int32_t>(colWidth));
    PipeBarrier<PIPE_V>();
    StoreCols(accUb, outputGm_, outOffset, evVToMte3, copyCol);
    SetFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2);
    WaitFlag<HardEvent::MTE3_MTE2>(evMte3ToMte2);
}

// Phase2 入口: count-balanced 位置切分 + 列分块。
// 每核负责 [blockIdx*M/P, (blockIdx+1)*M/P) -- 按【排序位置】而非 segment 数均分, 这样即使某个
// segment 行数极多(all-to-one), 它也会被摊到多个核上, 而不是压垮单核。
template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::ReduceSegments(ADDR_T rowNum)
{
    const ADDR_T blockNum = static_cast<ADDR_T>(td_.blockNum);
    const ADDR_T innerDim = static_cast<ADDR_T>(td_.innerDim);
    const ADDR_T posBegin = static_cast<ADDR_T>(blockIdx_) * rowNum / blockNum;
    const ADDR_T posEnd = (static_cast<ADDR_T>(blockIdx_) + 1) * rowNum / blockNum;
    // 注意: 不能在这里对空区间提前 return -- 下面每个列块都有集合性的 SyncAll,
    // 提前退出的核会让其余核永久等待。用 ownsRange 把它挡在折叠之外, 但仍留在屏障之内。
    const bool ownsRange = posBegin < posEnd;

    const ADDR_T colChunk = (innerDim < SEG_COL_MAX) ? innerDim : SEG_COL_MAX;
    const uint32_t colPad = (static_cast<uint32_t>(colChunk) + 31) / 32 * 32;
    const ADDR_T partialStride = (colChunk + 7) / 8 * 8; // 每核部分积槽位跨度(一个列块宽)

    TBuf<TPosition::VECCALC> accBuf, tmpBuf;
    TQue<QuePosition::VECIN, SEG_PREFETCH_DEPTH> rowQue;
    pipe_.InitBuffer(accBuf, colPad * sizeof(X_T));
    pipe_.InitBuffer(tmpBuf, colPad * sizeof(X_T));
    pipe_.InitBuffer(rowQue, SEG_PREFETCH_DEPTH, colPad * sizeof(X_T));
    LocalTensor<X_T> accUb = accBuf.Get<X_T>();
    LocalTensor<X_T> tmpUb = tmpBuf.Get<X_T>();
    const event_t evMte2ToV = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE2_V));
    const event_t evVToMte3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
    const event_t evMte3ToMte2 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_MTE2));
    const event_t evVToMte2 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE2));
    DataCopyPadExtParams<X_T> padCol{false, 0, 0, static_cast<X_T>(0)};

    // 所有核的列块数一致(由 innerDim/colChunk 决定), 故每块之后的 SyncAll 始终是集合性的
    for (ADDR_T c0 = 0; c0 < innerDim; c0 += colChunk) {
        const ADDR_T colWidth = (innerDim - c0 < colChunk) ? (innerDim - c0) : colChunk;
        DataCopyExtParams copyCol{1, static_cast<uint32_t>(colWidth * sizeof(X_T)), 0, 0, 0};
        int32_t splitSeg = -1;
        ADDR_T splitSegEnd = 0;
        if (ownsRange) {
            FoldOwnedSegments(posBegin, posEnd, rowNum, c0, colWidth, partialStride, accUb, rowQue, evMte2ToV,
                              evVToMte3, evMte3ToMte2, copyCol, padCol, splitSeg, splitSegEnd);
        }
        // 屏障前把本核的部分积刷到 GM 并失效旧缓存行, 使 owner 核在 Phase2b 读到最新数据
        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE,
                                          AscendC::DcciDst::CACHELINE_OUT>(partialGm_);
        AscendC::SyncAll();
        CombineSplitSegment(rowNum, c0, colWidth, partialStride, splitSeg, splitSegEnd, accUb, tmpUb, evMte2ToV,
                            evVToMte3, evMte3ToMte2, evVToMte2, copyCol, padCol);
        // 下一个列块会复用 partial 槽位: 本块的读必须先于下一块的写。最后一块无后继, 省掉这次屏障。
        if (c0 + colChunk < innerDim) {
            AscendC::SyncAll();
        }
    }
}

template <typename X_T, typename IDS_T, typename ADDR_T>
__aicore__ inline void KernelProdSegmentSort<X_T, IDS_T, ADDR_T>::Process()
{
    // 仅 4 字节原生类型: 2 字节类型需 Cast 到更宽累加类型, 而 Cast<int32_t, bfloat16_t> 本平台不支持。
    // tiling IsCapable 已限定 dataTypeBytes_==4, 此处是编译期二次保险。
    if constexpr (sizeof(X_T) == 4) {
        if (td_.innerDim == 0 || td_.outputOuterDim == 0 || rowNum_ == 0 ||
            blockIdx_ >= static_cast<uint32_t>(td_.blockNum)) {
            return;
        }
        SortSegmentIds(rowNum_);
        pipe_.Reset(); // 释放排序阶段的 UB, 否则与 Phase2 的缓冲共存会超 UB
        ReduceSegments(rowNum_);
    }
}

} // namespace UnsortedSegmentProd
#endif // UNSORTED_SEGMENT_PROD_SEGMENT_SORT_H
