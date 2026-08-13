/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef UNSORTED_SEGMENT_SORT_SIMT_H
#define UNSORTED_SEGMENT_SORT_SIMT_H

#include "unsorted_segment_base.h"

namespace UnsortedSegment {
constexpr int64_t DOUBLE = 2;
constexpr int64_t MAX_INDEX_NUM = 1024;
constexpr uint32_t ONE_BYTE_BIT_NUM = 8;  // v6：比较掩码按 bit 存放，用于估算 maskBuf_ 大小
using namespace AscendC;

template <typename TX, typename Index, typename SimtGatherFunc, typename SimtAtomicFunc, typename InitValueType,
          typename GmInitFunc>
class KernelUnsortedSegmentSortSimt {
public:
    // v6：排序 key 类型。Index 为 int64 时窄化为 int32（radix passes 8→4）；
    // 其余情况保持 Index 原样，int32 用例行为完全不变。
    // 实际是否窄化还需 tiling 下发的 narrowSortKey 为 1（outputOuterDim 未超 int32 上限）。
    using KEY_T = typename std::conditional<IsSameType<Index, int64_t>::value, int32_t, Index>::type;
    static constexpr bool CAN_NARROW = !IsSameType<KEY_T, Index>::value;

    __aicore__ inline KernelUnsortedSegmentSortSimt(const UnsortedSegmentSortSimtTilingData* tiling, TPipe* pipe)
        : tilingData_(tiling), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR segmentIds, GM_ADDR output);
    __aicore__ inline void Process();
    __aicore__ inline void CopyInX(int64_t baseCoreOffset, int64_t loopIdx, int64_t stride, int64_t length);
    __aicore__ inline void CopyInIndex(int64_t baseCoreOffset, int64_t loopIdx, int64_t stride, int64_t length);
    template <typename KT>
    __aicore__ inline int32_t GetUniqueCount(LocalTensor<uint32_t>& cumSumLocal, LocalTensor<KT>& sortedSegmentLocal);
    __aicore__ inline void ProcessEachLoop(uint32_t maxIndexNum);
    __aicore__ inline void NarrowSortKey(LocalTensor<Index>& idsLocal, LocalTensor<KEY_T>& keyLocal, uint32_t count);
    template <typename KT>
    static __simd_vf__ inline void GetUniqueCountVf(__ubuf__ KT* sortedSengmentAddr, __ubuf__ int32_t* cumSumAddr,
                                                    uint32_t vl, uint16_t loopCnt, uint32_t maskCount, uint32_t offset);

private:
    TPipe* pipe_;
    const UnsortedSegmentSortSimtTilingData* tilingData_;
    TQue<QuePosition::VECIN, DOUBLE> inQueueX_;
    TQue<QuePosition::VECIN, DOUBLE> inQueueIndex_;
    GlobalTensor<TX> xGm_;
    GlobalTensor<TX> outputGm_;
    GlobalTensor<Index> segmentIdsGm_;
    TBuf<TPosition::VECCALC> sortedIndexBuf_;
    TBuf<TPosition::VECCALC> sortedSengmentIdsBuf_;
    TBuf<TPosition::VECCALC> sortTmpBuf_;
    TBuf<TPosition::VECCALC> narrowKeyBuf_;  // v6：窄化后的排序 key 暂存（仅 narrowSortKey 时分配）
    TBuf<TPosition::VECCALC> maskBuf_;       // v6：钳位用的比较掩码（仅 narrowSortKey 时分配）
    uint32_t shiftOffset_ = 0;
    bool narrow_ = false;                    // 本次是否真正启用窄化
};
template <typename TX, typename Index, typename SimtGatherFunc, typename SimtAtomicFunc, typename InitValueType,
          typename GmInitFunc>
__aicore__ inline void KernelUnsortedSegmentSortSimt<TX, Index, SimtGatherFunc, SimtAtomicFunc, InitValueType,
                                                     GmInitFunc>::Init(GM_ADDR x, GM_ADDR segmentIds, GM_ADDR output)
{
    InitGm<TX, GmInitFunc>(output, tilingData_->outputOuterDim * tilingData_->innerDim);

    xGm_.SetGlobalBuffer((__gm__ TX*)(x));
    segmentIdsGm_.SetGlobalBuffer((__gm__ Index*)(segmentIds));
    outputGm_.SetGlobalBuffer((__gm__ TX*)(output));
    uint32_t ubBlockSize = ONE_BLOCK_SIZE;
    narrow_ = CAN_NARROW && (tilingData_->narrowSortKey == 1UL);
    // 排序 key 的实际字节宽：窄化时为 sizeof(KEY_T)，否则为 sizeof(Index)
    uint32_t sortKeyBytes = narrow_ ? static_cast<uint32_t>(sizeof(KEY_T)) : static_cast<uint32_t>(sizeof(Index));
    shiftOffset_ = ubBlockSize / sortKeyBytes;
    uint32_t inputOutputSize = ops::CeilAlign(
        static_cast<uint32_t>(tilingData_->innerDim * tilingData_->maxIndexNum * sizeof(TX)), ubBlockSize);
    uint32_t alignIndexSize = ops::CeilAlign(static_cast<uint32_t>(tilingData_->maxIndexNum * sizeof(Index)),
                                             ubBlockSize);
    uint32_t alignKeySize = ops::CeilAlign(static_cast<uint32_t>(tilingData_->maxIndexNum * sortKeyBytes),
                                           ubBlockSize);
    uint32_t sortedIndexSize = ops::CeilAlign(static_cast<uint32_t>(tilingData_->maxIndexNum * sizeof(uint32_t)),
                                              ubBlockSize);
    pipe_->InitBuffer(inQueueX_, DOUBLE, inputOutputSize);
    pipe_->InitBuffer(inQueueIndex_, DOUBLE, alignIndexSize);
    pipe_->InitBuffer(sortedIndexBuf_, sortedIndexSize);
    pipe_->InitBuffer(sortedSengmentIdsBuf_, alignKeySize + DOUBLE * ubBlockSize);
    pipe_->InitBuffer(sortTmpBuf_, tilingData_->sortTmpSize);
    if (narrow_) {
        pipe_->InitBuffer(narrowKeyBuf_, alignKeySize);  // 与 tiling 的 UB 预算严格对应
        // 比较掩码：每元素 1 bit，按 32B 对齐；额外留 1 个 block 余量
        pipe_->InitBuffer(maskBuf_,
                          ops::CeilAlign(static_cast<uint32_t>(tilingData_->maxIndexNum / ONE_BYTE_BIT_NUM + 1),
                                         ubBlockSize) + ubBlockSize);
    }
    return;
}
template <typename TX, typename Index, typename SimtGatherFunc, typename SimtAtomicFunc, typename InitValueType,
          typename GmInitFunc>
__aicore__ inline void KernelUnsortedSegmentSortSimt<TX, Index, SimtGatherFunc, SimtAtomicFunc, InitValueType,
                                                     GmInitFunc>::CopyInX(int64_t baseCoreOffset, int64_t loopIdx,
                                                                          int64_t stride, int64_t length)
{
    LocalTensor<TX> xLocal = inQueueX_.AllocTensor<TX>();
    int64_t offset = baseCoreOffset + loopIdx * stride;
    DataCopyPadExtParams<TX> dataCopyPadExtParams = {false, 0, 0, 0};
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = 1;
    dataCoptExtParams.blockLen = length * sizeof(TX);
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;

    DataCopyPad(xLocal, xGm_[offset], dataCoptExtParams, dataCopyPadExtParams);
    inQueueX_.EnQue(xLocal);
    return;
}
template <typename TX, typename Index, typename SimtGatherFunc, typename SimtAtomicFunc, typename InitValueType,
          typename GmInitFunc>
__aicore__ inline void KernelUnsortedSegmentSortSimt<TX, Index, SimtGatherFunc, SimtAtomicFunc, InitValueType,
                                                     GmInitFunc>::CopyInIndex(int64_t baseCoreOffset, int64_t loopIdx,
                                                                              int64_t stride, int64_t length)
{
    LocalTensor<Index> indexLocal = inQueueIndex_.AllocTensor<Index>();
    int64_t offset = baseCoreOffset + loopIdx * stride;
    DataCopyPadExtParams<Index> dataCopyPadExtParams = {false, 0, 0, 0};
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = 1;
    dataCoptExtParams.blockLen = length * sizeof(Index);
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;

    DataCopyPad(indexLocal, segmentIdsGm_[offset], dataCoptExtParams, dataCopyPadExtParams);
    inQueueIndex_.EnQue(indexLocal);
    return;
}
template <typename TX, typename Index, typename SimtGatherFunc, typename SimtAtomicFunc, typename InitValueType,
          typename GmInitFunc>
template <typename KT>
__simd_vf__ inline void KernelUnsortedSegmentSortSimt<TX, Index, SimtGatherFunc, SimtAtomicFunc, InitValueType,
                                                      GmInitFunc>::GetUniqueCountVf(__ubuf__ KT* sortedSengmentAddr,
                                                                                    __ubuf__ int32_t* cumSumAddr,
                                                                                    uint32_t vl, uint16_t loopCnt,
                                                                                    uint32_t maskCount, uint32_t offset)
{
    AscendC::MicroAPI::RegTensor<int32_t> orderReg;
    AscendC::MicroAPI::RegTensor<int32_t> selReg;
    AscendC::MicroAPI::RegTensor<KT> indicesReg;
    AscendC::MicroAPI::RegTensor<KT> indicesShiftOneReg;
    AscendC::MicroAPI::MaskReg cmpMask;
    AscendC::MicroAPI::MaskReg maskRegUpdate;
    AscendC::MicroAPI::UnalignReg u0;
    MicroAPI::UnalignReg ureg;
    AscendC::MicroAPI::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    int32_t vciStart = 0;
    for (uint16_t i = 0; i < loopCnt; ++i) {
        vciStart = i * vl;
        auto sortedIndicesAddrUpdate = sortedSengmentAddr + offset + i * vl;
        AscendC::MicroAPI::Arange(orderReg, vciStart);
        maskRegUpdate = AscendC::MicroAPI::UpdateMask<KT>(maskCount);
        AscendC::MicroAPI::DataCopy(indicesReg, sortedIndicesAddrUpdate);
        AscendC::MicroAPI::DataCopyUnAlignPre(u0, sortedIndicesAddrUpdate - 1);
        AscendC::MicroAPI::DataCopyUnAlign<KT>(indicesShiftOneReg, u0, sortedIndicesAddrUpdate - 1);
        AscendC::MicroAPI::Compare<KT, CMPMODE::NE>(cmpMask, indicesReg, indicesShiftOneReg, maskRegUpdate);

        if constexpr (IsSameType<KT, int64_t>::value) {
            AscendC::MicroAPI::MaskReg maskHalf;
            AscendC::MicroAPI::MaskPack<AscendC::MicroAPI::HighLowPart::LOWEST>(maskHalf, cmpMask);
            AscendC::MicroAPI::GatherMask<int32_t, AscendC::MicroAPI::GatherMaskMode::STORE_REG>(selReg, orderReg,
                                                                                                 maskHalf);
        } else {
            AscendC::MicroAPI::GatherMask<int32_t, AscendC::MicroAPI::GatherMaskMode::STORE_REG>(selReg, orderReg,
                                                                                                 cmpMask);
        }
        AscendC::MicroAPI::DataCopyUnAlign<int32_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(cumSumAddr,
                                                                                                      selReg, ureg);
    }
    AscendC::MicroAPI::DataCopyUnAlignPost(cumSumAddr, ureg);
}

template <typename TX, typename Index, typename SimtGatherFunc, typename SimtAtomicFunc, typename InitValueType,
          typename GmInitFunc>
template <typename KT>
__aicore__ inline int32_t
KernelUnsortedSegmentSortSimt<TX, Index, SimtGatherFunc, SimtAtomicFunc, InitValueType, GmInitFunc>::GetUniqueCount(
    LocalTensor<uint32_t>& cumSumLocal, LocalTensor<KT>& sortedSegmentLocal)
{
    __ubuf__ KT* sortedSengmentAddr = (__ubuf__ KT*)sortedSegmentLocal.GetPhyAddr();
    __ubuf__ int32_t* cumSumAddr = (__ubuf__ int32_t*)cumSumLocal.GetPhyAddr();
    uint32_t vl = platform::GetVRegSize() / sizeof(KT);
    uint16_t loopCnt = (uint16_t)(ops::CeilDiv(static_cast<uint32_t>(tilingData_->maxIndexNum + 1), vl));
    uint32_t maskCount = tilingData_->maxIndexNum + 1;
    uint32_t offset = shiftOffset_;
    GetUniqueCountVf<KT>(sortedSengmentAddr, cumSumAddr, vl, loopCnt, maskCount, offset);
    return ((AscendC::MicroAPI::GetSpr<AscendC::SpecialPurposeReg::AR>()) / sizeof(int32_t)) - 1;
}
template <typename TX, typename Index, typename SimtGatherFunc, typename SimtAtomicFunc, typename InitValueType,
          typename GmInitFunc>
__aicore__ inline void
KernelUnsortedSegmentSortSimt<TX, Index, SimtGatherFunc, SimtAtomicFunc, InitValueType,
                              GmInitFunc>::NarrowSortKey(LocalTensor<Index>& idsLocal, LocalTensor<KEY_T>& keyLocal,
                                                         uint32_t count)
{
    // v6：把 int64 segment id 钳位到 [-1, outputOuterDim) 后窄化为 int32 作排序 key。
    //
    // 为什么必须先钳位：直接 Cast 会做低 32 位截断，越界值可能被"折叠"成合法值
    // （如 v = 2^32 + 5 -> (int32)v = 5），导致本应丢弃的行被计入，破坏精度。
    // 钳位后所有越界值统一为 -1，下游 SegmentReduceSortSimt 的 `<0` 判定仍将其丢弃。
    //
    // 为什么钳位后 Cast 无损：合法值满足 0 <= v < outputOuterDim <= INT32_MAX，
    // 落在 int32 可表示范围内；哨兵 -1 亦可精确表示。故窄化与未窄化路径**语义完全等价**。
    //
    // 排序序也等价：合法 id 之间的相对序不变；所有越界 id 归并为同一 key(-1) 且排在最前，
    // 它们对应的 unique 段整体被丢弃，不影响任何合法 segment 的归约结果。
    // 在 VF 寄存器中完成 int64 的范围判断与钳位，避免 CompareScalar/Select 的非 VF int64 路径。
    // 只有钳位后的值才进入已验证可用的 int64 -> int32 Cast，避免越界值发生低位折叠。
    __local_mem__ Index* idsAddr = (__local_mem__ Index*)idsLocal.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t remain = count;
        uint32_t vl = platform::GetVRegSize() / sizeof(Index);
        MicroAPI::RegTensor<Index> idsReg;
        MicroAPI::RegTensor<Index> zeroReg;
        MicroAPI::RegTensor<Index> upperReg;
        MicroAPI::RegTensor<Index> invalidReg;
        uint16_t loopCount = static_cast<uint16_t>((count + vl - 1U) / vl);
        for (uint16_t i = 0; i < loopCount; ++i) {
            MicroAPI::MaskReg active = MicroAPI::UpdateMask<Index>(remain);
            MicroAPI::DataCopy(idsReg, idsAddr + i * vl);
            MicroAPI::Duplicate(zeroReg, static_cast<Index>(0), active);
            MicroAPI::Duplicate(upperReg, static_cast<Index>(tilingData_->outputOuterDim), active);
            MicroAPI::Duplicate(invalidReg, static_cast<Index>(-1), active);
            MicroAPI::MaskReg geZero;
            MicroAPI::MaskReg ltUpper;
            MicroAPI::MaskReg valid;
            MicroAPI::Compare<Index, CMPMODE::GE>(geZero, idsReg, zeroReg, active);
            MicroAPI::Compare<Index, CMPMODE::LT>(ltUpper, idsReg, upperReg, active);
            MicroAPI::MaskAnd(valid, geZero, ltUpper, active);
            // valid=1 保留原 id，valid=0 替换为 -1。
            MicroAPI::Select(idsReg, idsReg, invalidReg, valid);
            MicroAPI::DataCopy(idsAddr + i * vl, idsReg, active);
            remain = (remain > vl) ? (remain - vl) : 0U;
        }
    }
    Cast<KEY_T, Index>(keyLocal, idsLocal, RoundMode::CAST_NONE, count);
}

template <typename TX, typename Index, typename SimtGatherFunc, typename SimtAtomicFunc, typename InitValueType,
          typename GmInitFunc>
__aicore__ inline void KernelUnsortedSegmentSortSimt<TX, Index, SimtGatherFunc, SimtAtomicFunc, InitValueType,
                                                     GmInitFunc>::ProcessEachLoop(uint32_t maxIndexNum)
{
    LocalTensor<Index> indexLocal = inQueueIndex_.DeQue<Index>();
    LocalTensor<TX> xLocal = inQueueX_.DeQue<TX>();
    LocalTensor<uint32_t> sortedIndexLocal = sortedIndexBuf_.Get<uint32_t>();
    LocalTensor<uint8_t> shareTmpBufferLocal = sortTmpBuf_.Get<uint8_t>();
    static constexpr SortConfig config{SortType::RADIX_SORT, false};
    int32_t uniqueIndexNum = 0;
    uint32_t currentMaxThread = (tilingData_->maxThread) >= SORT_THREAD_DIM_LAUNCH_BOUND ?
                                    SORT_THREAD_DIM_LAUNCH_BOUND :
                                    tilingData_->maxThread;
    int32_t threadBlock = 0;
    __ubuf__ uint32_t* sortedIndexAddr = (__ubuf__ uint32_t*)sortedIndexLocal.GetPhyAddr();
    __ubuf__ TX* inputAddr = (__ubuf__ TX*)xLocal.GetPhyAddr();
    __gm__ TX* outputGm = (__gm__ TX*)outputGm_.GetPhyAddr();

    if constexpr (CAN_NARROW) {
        if (narrow_) {
            // v6：先把 int64 ids 钳位到 [-1, outputOuterDim)，再窄化为 int32 作排序 key。
            // 钳位是精度必需：直接截断会让 v=2^32+5 这类越界值变成合法值 5（截断折叠），
            // 从而被错误计入。钳位后越界值统一为 -1，下游 SegmentReduceSortSimt 的 <0 判定仍丢弃，
            // 语义与未窄化路径完全等价。合法值 v < outputOuterDim <= INT32_MAX，转换无损。
            LocalTensor<KEY_T> narrowKeyLocal = narrowKeyBuf_.Get<KEY_T>();
            LocalTensor<KEY_T> sortedSegmentLocal = sortedSengmentIdsBuf_.Get<KEY_T>();
            LocalTensor<KEY_T> dstSortedResult = sortedSegmentLocal[shiftOffset_];

            Duplicate(sortedSegmentLocal, static_cast<KEY_T>(-1),
                      shiftOffset_ * DOUBLE + tilingData_->maxIndexNum);
            NarrowSortKey(indexLocal, narrowKeyLocal, maxIndexNum);
            PipeBarrier<PIPE_V>();
            AscendC::Sort<KEY_T, false, config>(dstSortedResult, sortedIndexLocal, narrowKeyLocal,
                                                shareTmpBufferLocal, maxIndexNum);
            LocalTensor<uint32_t> cumSumLocal = sortTmpBuf_.Get<uint32_t>();
            uniqueIndexNum = GetUniqueCount<KEY_T>(cumSumLocal, sortedSegmentLocal);
            threadBlock = currentMaxThread / tilingData_->innerDim;
            threadBlock = threadBlock < uniqueIndexNum ? threadBlock : uniqueIndexNum;
            asc_vf_call<SegmentReduceSortSimt<TX, KEY_T, SimtGatherFunc, SimtAtomicFunc, InitValueType>>(
                dim3({static_cast<uint32_t>(tilingData_->innerDim), static_cast<uint32_t>(threadBlock)}), inputAddr,
                sortedIndexAddr, (__ubuf__ KEY_T*)dstSortedResult.GetPhyAddr(),
                (__ubuf__ uint32_t*)cumSumLocal.GetPhyAddr(), outputGm, uniqueIndexNum, tilingData_->innerDim,
                tilingData_->outputOuterDim);
            inQueueIndex_.FreeTensor(indexLocal);
            inQueueX_.FreeTensor(xLocal);
            return;
        }
    }

    LocalTensor<Index> sortedSegmentLocal = sortedSengmentIdsBuf_.Get<Index>();
    LocalTensor<Index> dstSortedResult = sortedSegmentLocal[shiftOffset_];

    Duplicate(sortedSegmentLocal, static_cast<Index>(-1), shiftOffset_ * DOUBLE + tilingData_->maxIndexNum);
    AscendC::Sort<Index, false, config>(dstSortedResult, sortedIndexLocal, indexLocal, shareTmpBufferLocal,
                                        maxIndexNum);
    LocalTensor<uint32_t> cumSumLocal = sortTmpBuf_.Get<uint32_t>();
    uniqueIndexNum = GetUniqueCount<Index>(cumSumLocal, sortedSegmentLocal);

    threadBlock = currentMaxThread / tilingData_->innerDim;
    threadBlock = threadBlock < uniqueIndexNum ? threadBlock : uniqueIndexNum;
    __ubuf__ Index* sortedSengmentAddr = (__ubuf__ Index*)dstSortedResult.GetPhyAddr();
    __ubuf__ uint32_t* cumSumAddr = (__ubuf__ uint32_t*)cumSumLocal.GetPhyAddr();

    asc_vf_call<SegmentReduceSortSimt<TX, Index, SimtGatherFunc, SimtAtomicFunc, InitValueType>>(
        dim3({static_cast<uint32_t>(tilingData_->innerDim), static_cast<uint32_t>(threadBlock)}), inputAddr,
        sortedIndexAddr, sortedSengmentAddr, cumSumAddr, outputGm, uniqueIndexNum, tilingData_->innerDim,
        tilingData_->outputOuterDim);

    inQueueIndex_.FreeTensor(indexLocal);
    inQueueX_.FreeTensor(xLocal);
    return;
}
template <typename TX, typename Index, typename SimtGatherFunc, typename SimtAtomicFunc, typename InitValueType,
          typename GmInitFunc>
__aicore__ inline void
KernelUnsortedSegmentSortSimt<TX, Index, SimtGatherFunc, SimtAtomicFunc, InitValueType, GmInitFunc>::Process()
{
    int64_t block_idx = GetBlockIdx();
    if (block_idx >= tilingData_->usedCoreNum) {
        return;
    }

    int64_t currLoopTimes = (block_idx == tilingData_->usedCoreNum - 1) ? tilingData_->tailCoreUbLoopTimes :
                                                                          tilingData_->oneCoreUbLoopTimes;
    int64_t baseCoreOffset = block_idx * tilingData_->oneCoreUbLoopTimes * tilingData_->maxIndexNum *
                             tilingData_->innerDim;
    int64_t baseCoreOffsetIndex = block_idx * tilingData_->oneCoreUbLoopTimes * tilingData_->maxIndexNum;
    int64_t length = tilingData_->maxIndexNum * tilingData_->innerDim;
    uint32_t tailSize = (block_idx == tilingData_->usedCoreNum - 1) ? tilingData_->tailIndexNum :
                                                                      tilingData_->maxIndexNum;
    for (int64_t i = 0; i < currLoopTimes - 1; i++) {
        CopyInX(baseCoreOffset, i, length, length);
        CopyInIndex(baseCoreOffsetIndex, i, tilingData_->maxIndexNum, tilingData_->maxIndexNum);
        ProcessEachLoop(static_cast<uint32_t>(tilingData_->maxIndexNum));
    }
    CopyInX(baseCoreOffset, currLoopTimes - 1, length, tailSize * tilingData_->innerDim);
    CopyInIndex(baseCoreOffsetIndex, currLoopTimes - 1, tilingData_->maxIndexNum, tailSize);
    ProcessEachLoop(tailSize);
    return;
}
} // namespace UnsortedSegment
#endif