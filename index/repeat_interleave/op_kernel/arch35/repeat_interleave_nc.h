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
 * 视图按 repeat 轴切成 (outer, K, inner), 总行数 = outerCount * K; repeat 轴可在任意维。
 * 每行基址 = outer 坐标的 stride 累加 + k * axisStride, 行内由 NDDMA 按 inner 维读取。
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
#include "repeat_interleave_small.h"

namespace RepeatInterleave {
using namespace AscendC;

constexpr int64_t NC_MAX_COPIES_PER_LOOP = 65535;
// int64 向量寄存器 lane 数(256B / 8B), 用于边界前缀和的标量提取
constexpr uint32_t NC_I64_VEC_LEN = 32;

// 非连续视图行读取(原 repeat_interleave_nc_reader.h 并入): NDDMA 多维搬运(GM->UB)。
// 视图按 repeat 轴切成 (outer, K, inner); 调用方给出当前行 (o..., k) 的 GM 元素偏移 rowBase,
// reader 只负责行内 H 维寻址: addr(rowBase, i) = rowBase + Σ innerCoord_d * tailDimStride[d]。
// rowBase 由 kernel 通过 outer 坐标 + k*axisStride 计算, 因此 repeat 轴可在任意维。
//
// tiling 保证每次填充 [colStart, colStart+copyElemCount) 落在内层块边界上:
//   最内 innerFullElemCount 个内层维被整块覆盖, 再外一层只覆盖一部分 -> 一次 NDDMA 即可表达。
// dmaLevel=1: 填充落在最内层维内部(部分), 单层等差;
// dmaLevel=2: 最内层维整块 + 次内层维部分;
// dmaLevel=3: 最内两层整块 + 最外层维部分。
//
// 约束: stride 非负且 < 2^40; loopSize/loopDstStride < 2^20(由 xIn 缓冲容量保证);
//       每次 DataCopy 前调用 NdDmaDci() 刷新 NDDMA DataCache。

constexpr int64_t NC_READER_MAX_DIM = 3;

template <typename T>
class NcRowReader {
public:
    __aicore__ inline NcRowReader() {}

    __aicore__ inline void Init(const AscendC::GlobalTensor<T>& xGm, int64_t tailDimNum, const int64_t* tailDimSize,
                                const int64_t* tailDimStride, int64_t dmaLevel)
    {
        xGm_ = xGm;
        tailDimNum_ = tailDimNum;
        for (int64_t i = 0; i < NC_READER_MAX_DIM; ++i) {
            tailDimSize_[i] = tailDimSize[i];
            tailDimStride_[i] = tailDimStride[i];
        }
        dmaLevel_ = dmaLevel;
    }

    /* 读取基址为 rowBase 的行 [colStart, colStart+copyElemCount) 到 dst(紧凑布局) */
    __aicore__ inline void Load(const AscendC::LocalTensor<T>& dst, int64_t rowBase, int64_t colStart,
                                int64_t copyElemCount)
    {
        if (tailDimNum_ == 0) {
            /* 每行仅 1 个元素 */
            NdDmaDci();
            static constexpr NdDmaConfig nddmaCfg = {};
            NdDmaLoopInfo<1> li{};
            li.loopSize[0] = 1;
            li.loopSrcStride[0] = 0;
            li.loopDstStride[0] = 1;
            NdDmaParams<T, 1> param{li, (T)0};
            DataCopy<T, 1, nddmaCfg>(dst, xGm_[rowBase], param);
            return;
        }

        /* innerDimProd[i] = prod_{j>i} size[j] */
        int64_t innerDimProd[NC_READER_MAX_DIM] = {1, 1, 1};
        for (int64_t i = tailDimNum_ - 2; i >= 0; --i) {
            innerDimProd[i] = innerDimProd[i + 1] * tailDimSize_[i + 1];
        }

        // dmaLevel(tiling 内部计算, 恒 ∈ [1, tailDimNum_]); partialDimIdx 是本次只覆盖一段的那一维
        const int64_t partialDimIdx = tailDimNum_ - dmaLevel_;
        // innerFullElemCount: 部分维之下所有满维的元素数; partialElemCount: 部分维覆盖的块数
        const int64_t innerFullElemCount = innerDimProd[partialDimIdx];
        const int64_t partialElemCount = copyElemCount / innerFullElemCount;

        /* 基址: 行基址(由调用方给出) + 固定维坐标 + 部分维起始坐标 */
        int64_t gmElemOffset = rowBase;
        for (int64_t i = 0; i < partialDimIdx; ++i) {
            gmElemOffset += ((colStart / innerDimProd[i]) % tailDimSize_[i]) * tailDimStride_[i];
        }
        gmElemOffset += ((colStart / innerDimProd[partialDimIdx]) % tailDimSize_[partialDimIdx]) *
                        tailDimStride_[partialDimIdx];

        // 按层数生成 1/2/3 层 NDDMA 描述符: 满维整块(dst 步长逐层递增) + 部分维
        NdDmaDci();
        if (dmaLevel_ == 1) {
            EmitNddma1Layer(dst, gmElemOffset, partialDimIdx, partialElemCount);
        } else if (dmaLevel_ == 2) {
            EmitNddma2Layer(dst, gmElemOffset, partialDimIdx, partialElemCount);
        } else {
            EmitNddma3Layer(dst, gmElemOffset, partialDimIdx, partialElemCount);
        }
    }

private:
    __aicore__ inline void EmitNddma1Layer(const AscendC::LocalTensor<T>& dst, int64_t gmElemOffset,
                                           int64_t partialDimIdx, int64_t partialElemCount)
    {
        static constexpr NdDmaConfig nddmaCfg = {};
        NdDmaLoopInfo<1> li{};
        li.loopSize[0] = static_cast<uint32_t>(partialElemCount);
        li.loopSrcStride[0] = static_cast<uint64_t>(tailDimStride_[partialDimIdx]);
        li.loopDstStride[0] = 1;
        NdDmaParams<T, 1> param{li, (T)0};
        DataCopy<T, 1, nddmaCfg>(dst, xGm_[gmElemOffset], param);
    }

    __aicore__ inline void EmitNddma2Layer(const AscendC::LocalTensor<T>& dst, int64_t gmElemOffset,
                                           int64_t partialDimIdx, int64_t partialElemCount)
    {
        static constexpr NdDmaConfig nddmaCfg = {};
        NdDmaLoopInfo<2> li{};
        li.loopSize[0] = static_cast<uint32_t>(tailDimSize_[tailDimNum_ - 1]);
        li.loopSrcStride[0] = static_cast<uint64_t>(tailDimStride_[tailDimNum_ - 1]);
        li.loopDstStride[0] = 1;
        li.loopSize[1] = static_cast<uint32_t>(partialElemCount);
        li.loopSrcStride[1] = static_cast<uint64_t>(tailDimStride_[partialDimIdx]);
        li.loopDstStride[1] = static_cast<uint32_t>(tailDimSize_[tailDimNum_ - 1]);
        NdDmaParams<T, 2> param{li, (T)0};
        DataCopy<T, 2, nddmaCfg>(dst, xGm_[gmElemOffset], param);
    }

    __aicore__ inline void EmitNddma3Layer(const AscendC::LocalTensor<T>& dst, int64_t gmElemOffset,
                                           int64_t partialDimIdx, int64_t partialElemCount)
    {
        static constexpr NdDmaConfig nddmaCfg = {};
        NdDmaLoopInfo<3> li{};
        li.loopSize[0] = static_cast<uint32_t>(tailDimSize_[tailDimNum_ - 1]);
        li.loopSrcStride[0] = static_cast<uint64_t>(tailDimStride_[tailDimNum_ - 1]);
        li.loopDstStride[0] = 1;
        li.loopSize[1] = static_cast<uint32_t>(tailDimSize_[tailDimNum_ - 2]);
        li.loopSrcStride[1] = static_cast<uint64_t>(tailDimStride_[tailDimNum_ - 2]);
        li.loopDstStride[1] = static_cast<uint32_t>(tailDimSize_[tailDimNum_ - 1]);
        li.loopSize[2] = static_cast<uint32_t>(partialElemCount);
        li.loopSrcStride[2] = static_cast<uint64_t>(tailDimStride_[partialDimIdx]);
        li.loopDstStride[2] = static_cast<uint32_t>(tailDimSize_[tailDimNum_ - 1] * tailDimSize_[tailDimNum_ - 2]);
        NdDmaParams<T, 3> param{li, (T)0};
        DataCopy<T, 3, nddmaCfg>(dst, xGm_[gmElemOffset], param);
    }

private:
    AscendC::GlobalTensor<T> xGm_;
    int64_t tailDimNum_{0};
    int64_t tailDimSize_[NC_READER_MAX_DIM] = {0, 0, 0};
    int64_t tailDimStride_[NC_READER_MAX_DIM] = {0, 0, 0};
    int64_t dmaLevel_{1};
};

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
    __aicore__ inline int64_t GetRepeatValue(int64_t axisIdx);
    __aicore__ inline int64_t SumRepeatsBefore(int64_t axisLimitIdx);
    __aicore__ inline int64_t GetOuterBase(int64_t outerIdx);
    __aicore__ inline void ProcessRow(int64_t gmRowBase, int64_t colTileStart, int64_t tileElemCount,
                                      int64_t repeatTimes, int64_t outElemBase);
    __aicore__ inline void ProcessFill(int64_t gmRowBase, int64_t colStart, int64_t copyElemCount, int64_t repeatTimes,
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
    // 部分维整块元素数: 一次填充不能跨该边界(NDDMA 描述符按统一步长表达)
    int64_t partialDimSpan_{1};
};

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace)
{
    (void)workspace;
    // 视图基址: viewOffset 已由框架折入传入的 GM 指针
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    repeatsGm_.SetGlobalBuffer((__gm__ U*)repeats);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    reader_.Init(xGm_, tilingData_.tailDimNum, tilingData_.tailDimSize, tilingData_.tailDimStride,
                 tilingData_.dmaLevel);

    // partialDimSpan = 部分维及其内层所有满维的元素数(与 reader 的 partialDimIdx 对应)
    partialDimSpan_ = 1;
    if (tilingData_.tailDimNum > 0) {
        for (int64_t i = tilingData_.tailDimNum - tilingData_.dmaLevel; i < tilingData_.tailDimNum; ++i) {
            partialDimSpan_ *= tilingData_.tailDimSize[i];
        }
    }

    pipe_.InitBuffer(repeatsQueue_, 1, tilingData_.repeatCapacity * sizeof(U));
    pipe_.InitBuffer(sumBuf_, NC_I64_VEC_LEN * sizeof(int64_t));
    pipe_.InitBuffer(xInQueue_, DOUBLE_BUFFER, tilingData_.xInCapacity * sizeof(T));
    pipe_.InitBuffer(xOutQueue_, DOUBLE_BUFFER, tilingData_.xOutCapacity * sizeof(T));
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::LoadRepeatsChunk(int64_t chunkStart)
{
    if (repeatChunkValid_) {
        repeatsQueue_.FreeTensor(repeatChunkLocal_);
        repeatChunkValid_ = false;
    }
    // repeats 只按 repeat 轴索引, 分块上限是 axisLen 而不是总行数
    int64_t chunkElemCount = min(tilingData_.repeatCapacity, tilingData_.axisLen - chunkStart);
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
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U>::GetRepeatValue(int64_t axisIdx)
{
    if (tilingData_.repeatScalarValue > -1) {
        return tilingData_.repeatScalarValue;
    }
    if (!repeatChunkValid_ || axisIdx < repeatChunkHead_ || axisIdx >= repeatChunkTail_) {
        LoadRepeatsChunk(axisIdx);
    }
    return static_cast<int64_t>(repeatChunkLocal_.GetValue(static_cast<uint32_t>(axisIdx - repeatChunkHead_)));
}

template <typename T, typename U>
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U>::SumRepeatsBefore(int64_t axisLimitIdx)
{
    if (tilingData_.repeatScalarValue > -1) {
        /* scalar repeats: 每行重复次数相同 */
        return axisLimitIdx * tilingData_.repeatScalarValue;
    }
    // 向量化求和(每核独立计算, 无需同步): 标量操作从 O(axisLimitIdx) 降为 O(1)。
    // 复用 repeat_interleave_small.h 的 CustomReduceSumVf(LoadData cast -> Reduce<SUM> -> Add 累加),
    // 一次调用处理整块, 仅 1 次标量 lane 提取。
    int64_t repeatSum = 0;
    LocalTensor<int64_t> accOut = sumBuf_.Get<int64_t>();
    int64_t done = 0;
    uint16_t vfLen = static_cast<uint16_t>(Ops::Base::GetVRegSize() / sizeof(int64_t));
    while (done < axisLimitIdx) {
        int64_t n = min(tilingData_.repeatCapacity, axisLimitIdx - done);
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
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U>::GetOuterBase(int64_t outerIdx)
{
    // outer 坐标的混合进制分解: base = Σ coord_d * stride_d
    int64_t base = 0;
    int64_t rem = outerIdx;
    for (int64_t i = tilingData_.outerDimNum - 1; i >= 0; --i) {
        int64_t dimSize = tilingData_.outerDimSize[i];
        base += (rem % dimSize) * tilingData_.outerDimStride[i];
        rem /= dimSize;
    }
    return base;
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

    // 行 = (outerIdx, axisIdx); 每行输入基址 = outer 坐标累加 + axisIdx * axisStride.
    // 行轴有前缀依赖: 输出起点 = outerIdx * totalOutAxis * rowElemCount
    //                            + Σ_{k < axisIdx} repeats[k] * rowElemCount
    int64_t outerIdx = rowStartIdx / tilingData_.axisLen;
    int64_t axisIdx = rowStartIdx - outerIdx * tilingData_.axisLen;
    int64_t gmOuterBase = GetOuterBase(outerIdx);
    int64_t outElemCursor = outerIdx * tilingData_.totalOutAxis * tilingData_.rowElemCount +
                            SumRepeatsBefore(axisIdx) * tilingData_.rowElemCount;
    for (int64_t rowIdx = rowStartIdx; rowIdx < rowEndIdx; ++rowIdx) {
        int64_t repeatTimes = GetRepeatValue(axisIdx);
        if (repeatTimes > 0) {
            ProcessRow(gmOuterBase + axisIdx * tilingData_.axisStride, colTileStart, tileElemCount, repeatTimes,
                       outElemCursor);
        }
        outElemCursor += repeatTimes * tilingData_.rowElemCount;
        ++axisIdx;
        if (axisIdx == tilingData_.axisLen) {
            axisIdx = 0;
            ++outerIdx;
            if (rowIdx + 1 < rowEndIdx) {
                gmOuterBase = GetOuterBase(outerIdx);
            }
        }
    }
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::ProcessRow(int64_t gmRowBase, int64_t colTileStart,
                                                                int64_t tileElemCount, int64_t repeatTimes,
                                                                int64_t outElemBase)
{
    // 一次填充不能跨"部分维"边界: NDDMA 描述符按统一步长表达, 跨维处地址会跳变.
    // 因此先按部分维整块分段, 段内再按 copyBlockSize 切填充; 段末尾的填充自动截断.
    const int64_t colTileEnd = colTileStart + tileElemCount;
    const int64_t copyBlockSize = tilingData_.copyBlockSize;
    int64_t colStart = colTileStart;
    while (colStart < colTileEnd) {
        int64_t segEnd = colStart + (partialDimSpan_ - colStart % partialDimSpan_);
        if (segEnd > colTileEnd) {
            segEnd = colTileEnd;
        }
        for (int64_t fillStart = colStart; fillStart < segEnd; fillStart += copyBlockSize) {
            int64_t copyElemCount = min(copyBlockSize, segEnd - fillStart);
            ProcessFill(gmRowBase, fillStart, copyElemCount, repeatTimes, outElemBase);
        }
        colStart = segEnd;
    }
}

template <typename T, typename U>
__aicore__ inline void RepeatInterleaveNcImpl<T, U>::ProcessFill(int64_t gmRowBase, int64_t colStart,
                                                                 int64_t copyElemCount, int64_t repeatTimes,
                                                                 int64_t outElemBase)
{
    LocalTensor<T> xInAlloc = xInQueue_.AllocTensor<T>();
    reader_.Load(xInAlloc, gmRowBase, colStart, copyElemCount);
    xInQueue_.EnQue(xInAlloc);
    LocalTensor<T> xInLocal = xInQueue_.DeQue<T>();

    // 每次最多展开的份数: 受 xOut 容量(xOutCapacity/copyElemCount)与 uint16 上限约束
    int64_t maxCopiesPerLoop = tilingData_.xOutCapacity / copyElemCount;
    if (maxCopiesPerLoop > NC_MAX_COPIES_PER_LOOP) {
        // VF 的 repeatCopies 为 uint16 形参, 防 tiling 侧 maxUseful 截断删除后的大份量溢出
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
