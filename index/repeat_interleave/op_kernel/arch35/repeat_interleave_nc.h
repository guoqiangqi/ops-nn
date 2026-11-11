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
 * \file repeat_interleave_nc.h
 * \brief RepeatInterleave 非连续输入 kernel: NDDMA 直读 + VF 展开 + 写回。
 *
 * 数据流(每个 UB 填充):
 *   NDDMA(GM -> UB, 网格=矩形)  ->  VF(UB 内复制 repeatTimes 份)  ->  DataCopy(UB -> GM)
 * tiling 保证每次填充不跨内层块边界, 因此单次填充恒为 1 条 NDDMA。
 */

#ifndef REPEAT_INTERLEAVE_NC_H
#define REPEAT_INTERLEAVE_NC_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "repeat_interleave.h"
#include "repeat_interleave_nc_reader.h"
#include "repeat_interleave_small.h"

namespace RepeatInterleave {
using namespace AscendC;

constexpr int64_t NC_MAX_COPIES_PER_LOOP = 65535;
// int64 向量寄存器 lane 数(256B / 8B), 用于前缀和的标量提取循环
constexpr uint32_t NC_I64_VEC_LEN = 32;

// 边界前缀和的向量化求和直接复用 repeat_interleave_small.h 的 CustomReduceSumVf
// (LoadData cast -> Reduce<SUM> -> Add 累加, 随 201/202 路径编译验证过 int64 实例化)。

template <typename T, typename U>
class RepeatInterleaveNcImpl {
public:
    __aicore__ inline RepeatInterleaveNcImpl(const RepeatInterleaveTilingKernelDataNc& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace);

    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadRepeatsChunk(int64_t chunkStart);
    __aicore__ inline int64_t GetRepeatValue(int64_t rowIdx);
    __aicore__ inline int64_t SumRepeatsBefore(int64_t rowLimitIdx);
    __aicore__ inline void ProcessRow(int64_t rowIdx, int64_t colTileStart, int64_t tileElemCount, int64_t repeatTimes,
                                      int64_t outElemBase);
    __aicore__ inline void ProcessFill(int64_t rowIdx, int64_t colStart, int64_t copyElemCount, int64_t repeatTimes,
                                       int64_t outElemBase);
    __aicore__ inline void ExpandToOut(const LocalTensor<T>& xInLocal, const LocalTensor<T>& xOutLocal,
                                       int64_t copyElemCount, int64_t repeatCopies);
    __aicore__ inline void WriteOut(const LocalTensor<T>& xOutLocal, int64_t repeatCopies, int64_t copyElemCount,
                                    int64_t dstElemOffset);

    TPipe& pipe_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<U> repeatsGm_;
    AscendC::GlobalTensor<T> yGm_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> xInQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> xOutQueue_;
    TQue<QuePosition::VECIN, 1> repeatsQueue_;
    TBuf<QuePosition::VECCALC> sumBuf_;

    const RepeatInterleaveTilingKernelDataNc& tilingData_;
    NcRowReader<T> reader_;

    bool repeatChunkValid_{false};
    int64_t repeatChunkHead_{0};
    int64_t repeatChunkTail_{0};
    LocalTensor<U> repeatChunkLocal_;
};

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace)
{
    (void)workspace;
    // 视图基址: viewOffset 已由框架折入传入的 GM 指针
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    repeatsGm_.SetGlobalBuffer((__gm__ U*)repeats);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    reader_.Init(xGm_, tilingData_.rowStride, tilingData_.tailDimNum, tilingData_.tailDimSize,
                 tilingData_.tailDimStride, tilingData_.dmaLevel);

    pipe_.InitBuffer(repeatsQueue_, 1, tilingData_.ubFactor * sizeof(U));
    pipe_.InitBuffer(xInQueue_, DOUBLE_BUFFER, tilingData_.ubFactor * sizeof(T));
    pipe_.InitBuffer(xOutQueue_, DOUBLE_BUFFER, tilingData_.ubFactor * sizeof(T));
    pipe_.InitBuffer(sumBuf_, NC_I64_VEC_LEN * sizeof(int64_t));
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::LoadRepeatsChunk(int64_t chunkStart)
{
    if (repeatChunkValid_) {
        repeatsQueue_.FreeTensor(repeatChunkLocal_);
        repeatChunkValid_ = false;
    }
    int64_t chunkElemCount = min(tilingData_.ubFactor, tilingData_.rowCount - chunkStart);
    DataCopyExtParams inParams = {1, static_cast<uint32_t>(chunkElemCount * sizeof(U)), 0, 0, 0};
    DataCopyPadExtParams<U> padParams = {false, 0, 0, 0};
    LocalTensor<U> repeatChunkTensor = repeatsQueue_.AllocTensor<U>();
    DataCopyPad(repeatChunkTensor, repeatsGm_[chunkStart], inParams, padParams);
    repeatsQueue_.EnQue(repeatChunkTensor);
    repeatChunkLocal_ = repeatsQueue_.DeQue<U>();
    event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    repeatChunkHead_ = chunkStart;
    repeatChunkTail_ = chunkStart + chunkElemCount;
    repeatChunkValid_ = true;
}

template <typename T, typename U>
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U>::GetRepeatValue(int64_t rowIdx)
{
    if (tilingData_.repeatScalarValue > -1) {
        return tilingData_.repeatScalarValue;
    }
    if (!repeatChunkValid_ || rowIdx < repeatChunkHead_ || rowIdx >= repeatChunkTail_) {
        LoadRepeatsChunk(rowIdx);
    }
    return static_cast<int64_t>(repeatChunkLocal_.GetValue(static_cast<uint32_t>(rowIdx - repeatChunkHead_)));
}

template <typename T, typename U>
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U>::SumRepeatsBefore(int64_t rowLimitIdx)
{
    if (tilingData_.repeatScalarValue > -1) {
        /* scalar repeats: 每行重复次数相同 */
        return rowLimitIdx * tilingData_.repeatScalarValue;
    }
    // 方案B: 向量化求和(每核独立计算, 无需同步)。标量操作从 O(rowLimit) 降为 O(1):
    // 复用 repeat_interleave_small.h 的 CustomReduceSumVf(LoadData cast -> Reduce<SUM> -> Add 累加),
    // 一次调用处理整块, 仅 1 次标量 lane 提取。
    int64_t repeatSum = 0;
    LocalTensor<int64_t> accOut = sumBuf_.Get<int64_t>();
    int64_t done = 0;
    uint16_t vfLen = static_cast<uint16_t>(Ops::Base::GetVRegSize() / sizeof(int64_t));
    while (done < rowLimitIdx) {
        int64_t n = min(tilingData_.ubFactor, rowLimitIdx - done);
        LocalTensor<U> repLocal = repeatsQueue_.AllocTensor<U>();
        DataCopyExtParams inParams = {1, static_cast<uint32_t>(n * sizeof(U)), 0, 0, 0};
        DataCopyPadExtParams<U> padParams = {false, 0, 0, 0};
        DataCopyPad(repLocal, repeatsGm_[done], inParams, padParams);
        repeatsQueue_.EnQue(repLocal);
        repLocal = repeatsQueue_.DeQue<U>();

        event_t evtMte2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(evtMte2S);
        WaitFlag<HardEvent::MTE2_S>(evtMte2S);

        CustomReduceSumVf<U, int64_t>((__ubuf__ U*)repLocal.GetPhyAddr(), (__ubuf__ int64_t*)accOut.GetPhyAddr(), vfLen,
                                      static_cast<uint16_t>((n + vfLen - 1) / vfLen), static_cast<uint32_t>(n));

        event_t evtVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(evtVS);
        WaitFlag<HardEvent::V_S>(evtVS);

        repeatSum += accOut.GetValue(0);
        repeatsQueue_.FreeTensor(repLocal);
        done += n;
    }
    return repeatSum;
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::Process()
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= tilingData_.usedCoreNum) {
        return;
    }
    // blockIdx 行优先: 连续 colTileNum 个核属于同一行组
    const int64_t colTileNumPerRow = tilingData_.colTileNum;
    const int64_t rowStartIdx = (blockIdx / colTileNumPerRow) * tilingData_.rowsPerCore;
    const int64_t rowEndIdx = min(rowStartIdx + tilingData_.rowsPerCore, tilingData_.rowCount); // 最后一组可能不足
    const int64_t colTileIdx = blockIdx % colTileNumPerRow;
    const int64_t colTileStart = colTileIdx * tilingData_.colTileElemCount;
    if (colTileStart >= tilingData_.rowElemCount) {
        return;
    }
    // 最后一个 tile 可能不足
    const int64_t tileElemCount = min(tilingData_.colTileElemCount, tilingData_.rowElemCount - colTileStart);

    // 行轴有前缀依赖: 输出起点 = 前面所有行的 repeats 之和 × rowElemCount
    int64_t outElemCursor = rowStartIdx > 0 ? SumRepeatsBefore(rowStartIdx) * tilingData_.rowElemCount : 0;
    for (int64_t rowIdx = rowStartIdx; rowIdx < rowEndIdx; ++rowIdx) {
        int64_t repeatTimes = GetRepeatValue(rowIdx);
        if (repeatTimes > 0) {
            ProcessRow(rowIdx, colTileStart, tileElemCount, repeatTimes, outElemCursor);
        }
        outElemCursor += repeatTimes * tilingData_.rowElemCount;
    }
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::ProcessRow(int64_t rowIdx, int64_t colTileStart,
                                                                int64_t tileElemCount, int64_t repeatTimes,
                                                                int64_t outElemBase)
{
    const int64_t colTileEnd = colTileStart + tileElemCount;
    if (tilingData_.alignUnitSize <= tilingData_.ubFactor) {
        /* 对齐粒度可容纳: 填充为 copyBlockSize 的整数倍 */
        const int64_t copyBlockSize = tilingData_.copyBlockSize;
        for (int64_t colStart = colTileStart; colStart < colTileEnd; colStart += copyBlockSize) {
            int64_t copyElemCount = min(copyBlockSize, colTileEnd - colStart);
            ProcessFill(rowIdx, colStart, copyElemCount, repeatTimes, outElemBase);
        }
        return;
    }
    /* 最内层维超过 UB: 逐最内层行切块 */
    const int64_t innermostDimSize = tilingData_.innermostDimSize;
    const int64_t copyBlockSize = tilingData_.copyBlockSize;
    for (int64_t innerDimStart = colTileStart; innerDimStart < colTileEnd; innerDimStart += innermostDimSize) {
        int64_t innerDimEnd = min(innerDimStart + innermostDimSize, colTileEnd);
        for (int64_t colStart = innerDimStart; colStart < innerDimEnd; colStart += copyBlockSize) {
            int64_t copyElemCount = min(copyBlockSize, innerDimEnd - colStart);
            ProcessFill(rowIdx, colStart, copyElemCount, repeatTimes, outElemBase);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::ProcessFill(int64_t rowIdx, int64_t colStart,
                                                                 int64_t copyElemCount, int64_t repeatTimes,
                                                                 int64_t outElemBase)
{
    LocalTensor<T> xInAlloc = xInQueue_.AllocTensor<T>();
    reader_.Load(xInAlloc, rowIdx, colStart, copyElemCount);
    xInQueue_.EnQue(xInAlloc);
    LocalTensor<T> xInLocal = xInQueue_.DeQue<T>();

    if (copyElemCount != tilingData_.rowElemCount) {
        // 部分行: 逐份 DataCopyPad 写回(源恒为 xIn 基址, 32B 对齐)。
        // 禁用"紧凑展开 + loop-mode 写回": loop-mode 的 UB 源步进为
        // copyElemCount*sizeof(T), 非 32B 对齐时会触发 VECTOR_CORE_EXCEPTION
        // (列切分后首次走到该分支, 950 实测 task_id=0 即崩)。
        for (int64_t t = 0; t < repeatTimes; ++t) {
            DataCopyExtParams outParams = {1, static_cast<uint32_t>(copyElemCount * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outElemBase + t * tilingData_.rowElemCount + colStart], xInLocal, outParams);
        }
        xInQueue_.FreeTensor(xInLocal);
        return;
    }

    // 整行: 紧凑展开 + 一次连续写(blockLen 受 maxCopiesPerLoop 约束)
    int64_t maxCopiesPerLoop = tilingData_.ubFactor / copyElemCount;
    if (maxCopiesPerLoop < 1) {
        maxCopiesPerLoop = 1;
    }
    if (maxCopiesPerLoop > NC_MAX_COPIES_PER_LOOP) {
        maxCopiesPerLoop = NC_MAX_COPIES_PER_LOOP;
    }
    // 分批复用同一份 xIn: 展开 -> 写回, 直到 repeats 份全部写完
    int64_t copiesRemaining = repeatTimes;
    int64_t copiesDone = 0;
    while (copiesRemaining > 0) {
        int64_t repeatCopies = min(copiesRemaining, maxCopiesPerLoop);
        LocalTensor<T> xOutAlloc = xOutQueue_.AllocTensor<T>();
        ExpandToOut(xInLocal, xOutAlloc, copyElemCount, repeatCopies);
        xOutQueue_.EnQue(xOutAlloc);
        LocalTensor<T> xOutLocal = xOutQueue_.DeQue<T>();
        WriteOut(xOutLocal, repeatCopies, copyElemCount,
                 outElemBase + copiesDone * tilingData_.rowElemCount + colStart);
        xOutQueue_.FreeTensor(xOutLocal);
        copiesRemaining -= repeatCopies;
        copiesDone += repeatCopies;
    }
    xInQueue_.FreeTensor(xInLocal);
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::ExpandToOut(const LocalTensor<T>& xInLocal,
                                                                 const LocalTensor<T>& xOutLocal, int64_t copyElemCount,
                                                                 int64_t repeatCopies)
{
    __ubuf__ T* inPtr = (__ubuf__ T*)xInLocal.GetPhyAddr();
    __ubuf__ T* outPtr = (__ubuf__ T*)xOutLocal.GetPhyAddr();
    uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(T);
    uint32_t vfLoops = static_cast<uint32_t>((copyElemCount + vfLen - 1) / vfLen);
    uint32_t tailVfCount = static_cast<uint32_t>(copyElemCount - static_cast<int64_t>(vfLen) * (vfLoops - 1));
    if (copyElemCount <= static_cast<int64_t>(vfLen)) {
        CopyOneCpToRepeatOutVf<T>(inPtr, outPtr, copyElemCount, static_cast<uint16_t>(repeatCopies));
    } else {
        CopyOneCpToRepeatOutVfLoop<T>(inPtr, outPtr, copyElemCount, static_cast<uint16_t>(repeatCopies), vfLen, vfLoops,
                                      tailVfCount);
    }
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::WriteOut(const LocalTensor<T>& xOutLocal, int64_t repeatCopies,
                                                              int64_t copyElemCount, int64_t dstElemOffset)
{
    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    if (copyElemCount == tilingData_.rowElemCount) {
        /* 整行: repeatCopies 份在输出中连续 */
        outParams.blockLen = static_cast<uint32_t>(repeatCopies * copyElemCount * sizeof(T));
        DataCopyPad(yGm_[dstElemOffset], xOutLocal, outParams);
        return;
    }
    /* 部分行: 每份 copyElemCount 个元素; 源上按 copyElemCount 步进, 输出上按 rowElemCount 步进 */
    LoopModeParams loopParams;
    loopParams.loop1Size = static_cast<uint32_t>(repeatCopies);
    loopParams.loop2Size = 1;
    loopParams.loop1SrcStride = static_cast<uint64_t>(copyElemCount * sizeof(T));
    loopParams.loop2SrcStride = 0;
    loopParams.loop1DstStride = static_cast<uint64_t>(tilingData_.rowElemCount * sizeof(T));
    loopParams.loop2DstStride = 0;
    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
    outParams.blockLen = static_cast<uint32_t>(copyElemCount * sizeof(T));
    DataCopyPad<T, PaddingMode::Compact>(yGm_[dstElemOffset], xOutLocal, outParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
}
} // namespace RepeatInterleave
#endif // REPEAT_INTERLEAVE_NC_H
