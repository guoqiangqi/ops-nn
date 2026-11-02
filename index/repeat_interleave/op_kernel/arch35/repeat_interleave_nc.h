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

namespace RepeatInterleave {
using namespace AscendC;

constexpr int64_t NC_MAX_COPIES_PER_LOOP = 65535;

template <typename T, typename U>
class RepeatInterleaveNcImpl {
public:
    __aicore__ inline RepeatInterleaveNcImpl(const RepeatInterleaveTilingKernelDataNc& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace);

    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadRepeatsChunk(int64_t start);
    __aicore__ inline int64_t GetRepeatValue(int64_t idx);
    __aicore__ inline int64_t SumRepeatsBefore(int64_t end);
    __aicore__ inline void ProcessRow(int64_t d, int64_t tileStart, int64_t tileLen, int64_t repeatTimes,
                                      int64_t outBase);
    __aicore__ inline void ProcessFill(int64_t d, int64_t c0, int64_t count, int64_t repeatTimes, int64_t outBase);
    __aicore__ inline void ExpandToOut(const LocalTensor<T>& in, const LocalTensor<T>& out, int64_t count,
                                       int64_t copies);
    __aicore__ inline void WriteOut(const LocalTensor<T>& out, int64_t copies, int64_t count, int64_t dstOffset);

    TPipe& pipe_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<U> repeatsGm_;
    AscendC::GlobalTensor<T> yGm_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> xInQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> xOutQueue_;
    TQue<QuePosition::VECIN, 1> repeatsQueue_;

    const RepeatInterleaveTilingKernelDataNc& tilingData_;
    NcRowReader<T> reader_;

    bool repeatCacheValid_{false};
    int64_t repeatHead_{0};
    int64_t repeatTail_{0};
    LocalTensor<U> repeatLocal_;
};

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace)
{
    (void)workspace;
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    repeatsGm_.SetGlobalBuffer((__gm__ U*)repeats);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    reader_.Init(xGm_, tilingData_.strideD, tilingData_.keptNum, tilingData_.keptSize, tilingData_.keptStride,
                 tilingData_.level);

    pipe_.InitBuffer(repeatsQueue_, 1, tilingData_.ubFactor * sizeof(U));
    pipe_.InitBuffer(xInQueue_, DOUBLE_BUFFER, tilingData_.ubFactor * sizeof(T));
    pipe_.InitBuffer(xOutQueue_, DOUBLE_BUFFER, tilingData_.ubFactor * sizeof(T));
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::LoadRepeatsChunk(int64_t start)
{
    if (repeatCacheValid_) {
        repeatsQueue_.FreeTensor(repeatLocal_);
        repeatCacheValid_ = false;
    }
    int64_t len = min(tilingData_.ubFactor, tilingData_.dimD - start);
    DataCopyExtParams inParams = {1, static_cast<uint32_t>(len * sizeof(U)), 0, 0, 0};
    DataCopyPadExtParams<U> padParams = {false, 0, 0, 0};
    LocalTensor<U> local = repeatsQueue_.AllocTensor<U>();
    DataCopyPad(local, repeatsGm_[start], inParams, padParams);
    repeatsQueue_.EnQue(local);
    repeatLocal_ = repeatsQueue_.DeQue<U>();
    event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    repeatHead_ = start;
    repeatTail_ = start + len;
    repeatCacheValid_ = true;
}

template <typename T, typename U>
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U>::GetRepeatValue(int64_t idx)
{
    if (tilingData_.repeatsCount > -1) {
        return tilingData_.repeatsCount;
    }
    if (!repeatCacheValid_ || idx < repeatHead_ || idx >= repeatTail_) {
        LoadRepeatsChunk(idx);
    }
    return static_cast<int64_t>(repeatLocal_.GetValue(static_cast<uint32_t>(idx - repeatHead_)));
}

template <typename T, typename U>
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U>::SumRepeatsBefore(int64_t end)
{
    if (tilingData_.repeatsCount > -1) {
        /* scalar repeats: 每行重复次数相同 */
        return end * tilingData_.repeatsCount;
    }
    int64_t sum = 0;
    int64_t start = 0;
    while (start < end) {
        LoadRepeatsChunk(start);
        int64_t limit = min(repeatTail_, end);
        for (int64_t i = repeatHead_; i < limit; ++i) {
            sum += static_cast<int64_t>(repeatLocal_.GetValue(static_cast<uint32_t>(i - repeatHead_)));
        }
        start = repeatTail_;
    }
    return sum;
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::Process()
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= tilingData_.usedCoreNum) {
        return;
    }
    const int64_t cpSlice = tilingData_.cpSlice;
    const int64_t rowStart = (blockIdx / cpSlice) * tilingData_.eachCoreRowCount;
    const int64_t rowEnd = min(rowStart + tilingData_.eachCoreRowCount, tilingData_.dimD);
    const int64_t tileIdx = blockIdx % cpSlice;
    const int64_t tileStart = tileIdx * tilingData_.cpTileSize;
    if (tileStart >= tilingData_.rowLen) {
        return;
    }
    const int64_t tileLen = min(tilingData_.cpTileSize, tilingData_.rowLen - tileStart);

    int64_t outCursor = rowStart > 0 ? SumRepeatsBefore(rowStart) * tilingData_.rowLen : 0;
    for (int64_t d = rowStart; d < rowEnd; ++d) {
        int64_t repeatTimes = GetRepeatValue(d);
        if (repeatTimes > 0) {
            ProcessRow(d, tileStart, tileLen, repeatTimes, outCursor);
        }
        outCursor += repeatTimes * tilingData_.rowLen;
    }
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::ProcessRow(int64_t d, int64_t tileStart, int64_t tileLen,
                                                                int64_t repeatTimes, int64_t outBase)
{
    const int64_t tileEnd = tileStart + tileLen;
    if (tilingData_.unitSize <= tilingData_.ubFactor) {
        /* 对齐粒度可容纳: 填充为 chunkSize 的整数倍 */
        const int64_t chunk = tilingData_.chunkSize;
        for (int64_t c0 = tileStart; c0 < tileEnd; c0 += chunk) {
            int64_t count = min(chunk, tileEnd - c0);
            ProcessFill(d, c0, count, repeatTimes, outBase);
        }
        return;
    }
    /* 最内层维超过 UB: 逐最内层行切块 */
    const int64_t innermost = tilingData_.innermostSize;
    const int64_t chunk = tilingData_.chunkSize;
    for (int64_t base = tileStart; base < tileEnd; base += innermost) {
        int64_t innerEnd = min(base + innermost, tileEnd);
        for (int64_t c0 = base; c0 < innerEnd; c0 += chunk) {
            int64_t count = min(chunk, innerEnd - c0);
            ProcessFill(d, c0, count, repeatTimes, outBase);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::ProcessFill(int64_t d, int64_t c0, int64_t count,
                                                                 int64_t repeatTimes, int64_t outBase)
{
    LocalTensor<T> xIn = xInQueue_.AllocTensor<T>();
    reader_.Load(xIn, d, c0, count);
    xInQueue_.EnQue(xIn);
    LocalTensor<T> in = xInQueue_.DeQue<T>();

    int64_t maxCopies = tilingData_.ubFactor / count;
    if (maxCopies < 1) {
        maxCopies = 1;
    }
    if (maxCopies > NC_MAX_COPIES_PER_LOOP) {
        maxCopies = NC_MAX_COPIES_PER_LOOP;
    }
    int64_t remaining = repeatTimes;
    int64_t done = 0;
    while (remaining > 0) {
        int64_t copies = min(remaining, maxCopies);
        LocalTensor<T> xOut = xOutQueue_.AllocTensor<T>();
        ExpandToOut(in, xOut, count, copies);
        xOutQueue_.EnQue(xOut);
        LocalTensor<T> out = xOutQueue_.DeQue<T>();
        WriteOut(out, copies, count, outBase + done * tilingData_.rowLen + c0);
        xOutQueue_.FreeTensor(out);
        remaining -= copies;
        done += copies;
    }
    xInQueue_.FreeTensor(in);
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::ExpandToOut(const LocalTensor<T>& in, const LocalTensor<T>& out,
                                                                 int64_t count, int64_t copies)
{
    __ubuf__ T* inPtr = (__ubuf__ T*)in.GetPhyAddr();
    __ubuf__ T* outPtr = (__ubuf__ T*)out.GetPhyAddr();
    uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(T);
    uint32_t vfLoops = static_cast<uint32_t>((count + vfLen - 1) / vfLen);
    uint32_t tailVfCount = static_cast<uint32_t>(count - static_cast<int64_t>(vfLen) * (vfLoops - 1));
    if (count <= static_cast<int64_t>(vfLen)) {
        CopyOneCpToRepeatOutVf<T>(inPtr, outPtr, count, static_cast<uint16_t>(copies));
    } else {
        CopyOneCpToRepeatOutVfLoop<T>(inPtr, outPtr, count, static_cast<uint16_t>(copies), vfLen, vfLoops, tailVfCount);
    }
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::WriteOut(const LocalTensor<T>& out, int64_t copies, int64_t count,
                                                              int64_t dstOffset)
{
    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    if (count == tilingData_.rowLen) {
        /* 整行: copies 份在输出中连续 */
        outParams.blockLen = static_cast<uint32_t>(copies * count * sizeof(T));
        DataCopyPad(yGm_[dstOffset], out, outParams);
        return;
    }
    /* 部分行: 每份 count 个元素, 行间隔 rowLen */
    LoopModeParams loopParams;
    loopParams.loop1Size = static_cast<uint32_t>(copies);
    loopParams.loop2Size = 1;
    loopParams.loop1SrcStride = static_cast<uint64_t>(count * sizeof(T));
    loopParams.loop2SrcStride = 0;
    loopParams.loop1DstStride = static_cast<uint64_t>(tilingData_.rowLen * sizeof(T));
    loopParams.loop2DstStride = 0;
    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
    outParams.blockLen = static_cast<uint32_t>(count * sizeof(T));
    DataCopyPad<T, PaddingMode::Compact>(yGm_[dstOffset], out, outParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
}
} // namespace RepeatInterleave
#endif // REPEAT_INTERLEAVE_NC_H
