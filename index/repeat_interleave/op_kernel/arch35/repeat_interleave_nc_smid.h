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
 * \file repeat_interleave_nc_smid.h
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
#include "cum_sum_exclusive.h" // UB 表档扫描复用 ComputeSingleLoopPrefixSumVf

namespace RepeatInterleave {
using namespace AscendC;

// 前缀三档 = 三个 tiling key(与 apt.cpp 宏、host tiling 常量一致), apt 按 key 选择模板参:
// 103 = GM 相位(多核 CumSumExclusive + prefixGm 查表) / 104 = 现扫档(<512B, 每核标量现扫)
// / 105 = UB 表档([512B,8KB): 每核 VF 扫描成表驻 UB, 核间零依赖, 免相位免 SyncAll)
constexpr int64_t SMID_PREFIX_KEY_SCAN = 104;
constexpr int64_t SMID_PREFIX_KEY_UB_TABLE = 105;

// LoopMode 硬件对齐要求(字节); DataCopyPad 单块允许非对齐, LoopMode blockLen/步长必须整除
constexpr int64_t NC_MTE_ALIGN_BYTES = 32;
// 队列缓冲粒度(元素), 与 host tiling 的 UB_ALIGN 一致: xIn 容量 = copyBlockSize 按此上取整
constexpr int64_t UB_ALIGN_ELEMS = 32;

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

template <typename T, typename U, int64_t kPrefixKey>
class RepeatInterleaveNcImpl {
public:
    __aicore__ inline RepeatInterleaveNcImpl(const RepeatInterleaveTilingKernelDataNc& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace);

    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadRow(const AscendC::LocalTensor<T>& dst, int64_t rowBase, int64_t colStart,
                                   int64_t copyElemCount);
    __aicore__ inline void EmitNddma1Layer(const AscendC::LocalTensor<T>& dst, int64_t gmElemOffset,
                                           int64_t partialDimIdx, int64_t partialElemCount);
    __aicore__ inline void EmitNddma2Layer(const AscendC::LocalTensor<T>& dst, int64_t gmElemOffset,
                                           int64_t partialDimIdx, int64_t partialElemCount);
    __aicore__ inline void EmitNddma3Layer(const AscendC::LocalTensor<T>& dst, int64_t gmElemOffset,
                                           int64_t partialDimIdx, int64_t partialElemCount);
    __aicore__ inline void LoadRepeatsChunk(int64_t chunkStart);
    __aicore__ inline int64_t GetRepeatValue(int64_t axisIdx);
    __aicore__ inline void ScanPrefixUb();
    __aicore__ inline int64_t GetInclPrefix(int64_t axisIdx);
    __aicore__ inline int64_t GetOuterBase(int64_t outerIdx);
    __aicore__ inline void ProcessRow(int64_t gmRowBase, int64_t colTileStart, int64_t tileElemCount,
                                      int64_t repeatTimes, int64_t outElemBase);
    __aicore__ inline void ProcessFill(int64_t gmRowBase, int64_t colStart, int64_t copyElemCount, int64_t repeatTimes,
                                       int64_t outElemBase);
    __aicore__ inline void WriteOut(const LocalTensor<T>& xInLocal, int64_t repeatCopies, int64_t copyElemCount,
                                    int64_t dstElemOffset);

    TPipe& pipe_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<U> repeatsGm_;
    AscendC::GlobalTensor<T> yGm_;
    AscendC::GlobalTensor<int64_t> prefixGm_;

    // 直通队列: MTE2 装载视图行 -> MTE3 LoopMode 零步进广播直写 GM, 免 xOut 物化
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DOUBLE_BUFFER> dataQueue_;
    TQue<QuePosition::VECIN, 1> repeatsQueue_;

    const RepeatInterleaveTilingKernelDataNc& tilingData_;

    bool repeatChunkValid_{false};
    int64_t repeatChunkHead_{0};
    int64_t repeatChunkTail_{0};
    LocalTensor<U> repeatChunkLocal_;
    // UB 表档(key 105)扫描缓冲: 矩阵双扫描暂存 + U=int32 时的 int64 前缀缓冲(U=int64 原位扫描免)
    AscendC::TBuf<TPosition::VECCALC> prefixScanTmpBuf_;
    AscendC::TBuf<TPosition::VECCALC> prefixCastBuf_;
    // 部分维整块元素数: 一次填充不能跨该边界(NDDMA 描述符按统一步长表达)
    int64_t partialDimSpan_{1};
    // 每行(inner)元素数 = ∏ tailDimSize(Init 派生, 原为下发字段)
    int64_t rowElemCount_{1};
};

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y,
                                                                      GM_ADDR workspace)
{
    // 视图基址: viewOffset 已由框架折入传入的 GM 指针;
    // tensor repeats 时 workspace 头部为 apt 相位 CumSumExclusive 产出的前缀和表(prefix[k] = Σ_{i<k} repeats[i])
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    repeatsGm_.SetGlobalBuffer((__gm__ U*)repeats);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    prefixGm_.SetGlobalBuffer((__gm__ int64_t*)workspace);

    // partialDimSpan = 部分维及其内层所有满维的元素数(与 reader 的 partialDimIdx 对应)
    partialDimSpan_ = 1;
    if (tilingData_.tailDimNum > 0) {
        for (int64_t i = tilingData_.tailDimNum - tilingData_.dmaLevel; i < tilingData_.tailDimNum; ++i) {
            partialDimSpan_ *= tilingData_.tailDimSize[i];
        }
    }

    // rowElemCount = 每行元素数 = ∏ tailDimSize(size==1 维不入数组, 乘积恒等)
    rowElemCount_ = 1;
    for (int64_t i = 0; i < tilingData_.tailDimNum; ++i) {
        rowElemCount_ *= tilingData_.tailDimSize[i];
    }

    pipe_.InitBuffer(repeatsQueue_, 1, tilingData_.repeatCapacity * sizeof(U));
    // xIn 单缓冲容量 = copyBlockSize 按 32 元素粒度上取整(与 host 定容恒等, 上限恒不触发)
    const int64_t xInCapacity = Ops::Base::CeilDiv(tilingData_.copyBlockSize, UB_ALIGN_ELEMS) * UB_ALIGN_ELEMS;
    pipe_.InitBuffer(dataQueue_, DOUBLE_BUFFER, xInCapacity * sizeof(T));

    if constexpr (kPrefixKey == SMID_PREFIX_KEY_UB_TABLE) {
        // 表档 axisLen*repeatElemBytes < 8KB, repeatCapacity 单块覆盖全轴;
        // 扫描缓冲字节与 host GetMaxInputElement 预算口径一致(ceil32 + 32 块)
        const int64_t scanBytes = Ops::Base::CeilDiv(tilingData_.axisLen * static_cast<int64_t>(sizeof(int64_t)),
                                                     NC_MTE_ALIGN_BYTES) *
                                      NC_MTE_ALIGN_BYTES +
                                  NC_MTE_ALIGN_BYTES;
        pipe_.InitBuffer(prefixScanTmpBuf_, static_cast<uint32_t>(scanBytes));
        if constexpr (!std::is_same_v<U, int64_t>) { // int32 repeats: 前缀表扩宽到 int64 独立缓冲
            pipe_.InitBuffer(prefixCastBuf_, static_cast<uint32_t>(scanBytes));
        }
    }
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::LoadRepeatsChunk(int64_t chunkStart)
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

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U, kPrefixKey>::GetRepeatValue(int64_t axisIdx)
{
    if (tilingData_.repeatScalarValue > -1) {
        return tilingData_.repeatScalarValue;
    }
    if constexpr (kPrefixKey == SMID_PREFIX_KEY_UB_TABLE && std::is_same_v<U, int64_t>) {
        // 表档 U=int64: 原位扫描后 chunk 即包容式前缀表, 区间宽度 = incl[i] - incl[i-1]
        // (表档全轴单块, 无块缺失可能; 该分支须在块缺失检查前返回, 防止误装载覆盖表)
        int64_t cur = repeatChunkLocal_.GetValue(static_cast<uint32_t>(axisIdx));
        int64_t prev = (axisIdx == 0) ? 0 : repeatChunkLocal_.GetValue(static_cast<uint32_t>(axisIdx - 1));
        return cur - prev;
    }
    if (!repeatChunkValid_ || axisIdx < repeatChunkHead_ || axisIdx >= repeatChunkTail_) {
        LoadRepeatsChunk(axisIdx);
    }
    return static_cast<int64_t>(repeatChunkLocal_.GetValue(static_cast<uint32_t>(axisIdx - repeatChunkHead_)));
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::ScanPrefixUb()
{
    // UB 表档(key 105): 每核冗余扫描(核间零依赖), 复用 apt 相位的 ComputeSingleLoopPrefixSumVf
    // 原位矩阵双扫描, 包容式前缀驻留 UB; U=int64 原位(chunk 变身前缀表), U=int32 先扩宽独立缓冲
    LoadRepeatsChunk(0);
    // 装载 -> V 管道可见性: 相位/SIMT 样板同款 MTE2_V 事件(LoadRepeatsChunk 内建的是 MTE2_S)
    auto vWaitMteEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(vWaitMteEventID);
    WaitFlag<HardEvent::MTE2_V>(vWaitMteEventID);
    __ubuf__ U* repeatsAddr = (__ubuf__ U*)repeatChunkLocal_.GetPhyAddr();
    __ubuf__ int64_t* prefixAddr = nullptr;
    if constexpr (std::is_same_v<U, int64_t>) {
        prefixAddr = reinterpret_cast<__ubuf__ int64_t*>(repeatsAddr);
    } else {
        prefixAddr = (__ubuf__ int64_t*)prefixCastBuf_.Get<int64_t>().GetPhyAddr();
    }
    __ubuf__ int64_t* tmpAddr = (__ubuf__ int64_t*)prefixScanTmpBuf_.Get<int64_t>().GetPhyAddr();

    // 矩阵双扫描布局(与 SIMT ScanPrefixUb 同参): M 排成 rows×cols, 列扫逐列部分和 + 行扫传播进位
    uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(int32_t);
    uint32_t vfLenB64 = Ops::Base::GetVRegSize() / sizeof(int64_t);
    uint32_t dataLen = static_cast<uint32_t>(tilingData_.axisLen);
    uint32_t rows = vfLen;
    uint32_t cols = (dataLen + vfLen - 1) / vfLen;
    uint16_t loopB64 = static_cast<uint16_t>((dataLen + vfLenB64 - 1) / vfLenB64);
    uint16_t size0 = static_cast<uint16_t>(cols);
    uint16_t size1 = static_cast<uint16_t>(cols / vfLen);
    uint16_t tailSize1 = static_cast<uint16_t>(cols - size1 * vfLen);
    if (tailSize1 == 0) { // 整除时尾块并入末趟
        size1--;
        tailSize1 = static_cast<uint16_t>(vfLen);
    }
    ComputeSingleLoopPrefixSumVf<U, int64_t>(repeatsAddr, prefixAddr, tmpAddr, vfLen, rows, cols, size0, size1,
                                             tailSize1, vfLenB64, loopB64);
    // 扫描 -> 标量消费: 相位样板同款 V_S 事件(SIMT 的 DataSyncBarrier 是 V->V 形态, 不对位)
    auto sWaitVEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(sWaitVEventID);
    WaitFlag<HardEvent::V_S>(sWaitVEventID);
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U, kPrefixKey>::GetInclPrefix(int64_t axisIdx)
{
    // 包容式前缀 incl[i] = Σ_{k<=i} repeats[k]; 排他前缀 prefixBefore(axisIdx) = incl[axisIdx-1]
    if constexpr (std::is_same_v<U, int64_t>) {
        return repeatChunkLocal_.GetValue(static_cast<uint32_t>(axisIdx)); // 原位表
    } else {
        return prefixCastBuf_.Get<int64_t>().GetValue(static_cast<uint32_t>(axisIdx));
    }
}

// 非连续视图行读取: NDDMA 多维搬运(GM->UB)。
// 视图按 repeat 轴切成 (outer, K, inner); 调用方给出当前行 (o..., k) 的 GM 元素偏移 rowBase,
// 只负责行内 H 维寻址: addr(rowBase, i) = rowBase + Σ innerCoord_d * tailDimStride[d]。
// tiling 保证每次填充 [colStart, colStart+copyElemCount) 落在内层块边界上:
//   dmaLevel=1: 填充落在最内层维内部(部分), 单层等差;
//   dmaLevel=2/3: 内层维整块 + 外层维部分, 一次 NDDMA 即可表达。
// 约束: stride 非负且 < 2^40; 每次 DataCopy 前调用 NdDmaDci() 刷新 NDDMA DataCache。
template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::LoadRow(const AscendC::LocalTensor<T>& dst,
                                                                         int64_t rowBase, int64_t colStart,
                                                                         int64_t copyElemCount)
{
    /* innerDimProd[i] = prod_{j>i} size[j] */
    int64_t innerDimProd[NC_READER_MAX_DIM] = {1, 1, 1};
    for (int64_t i = tilingData_.tailDimNum - 2; i >= 0; --i) {
        innerDimProd[i] = innerDimProd[i + 1] * tilingData_.tailDimSize[i + 1];
    }

    // dmaLevel(tiling 内部计算, 恒 ∈ [1, tilingData_.tailDimNum]); partialDimIdx 是本次只覆盖一段的那一维
    const int64_t partialDimIdx = tilingData_.tailDimNum - tilingData_.dmaLevel;
    // innerFullElemCount: 部分维之下所有满维的元素数; partialElemCount: 部分维覆盖的块数
    const int64_t innerFullElemCount = innerDimProd[partialDimIdx];
    const int64_t partialElemCount = copyElemCount / innerFullElemCount;

    /* 先按混合进制分解出行内各维坐标: c_i = (colStart / W_i) % size_i
     * (W_i = innerDimProd[i]; 覆盖固定维与部分维 [0, partialDimIdx], 满维不参与基址) */
    int64_t coord[NC_READER_MAX_DIM] = {0, 0, 0};
    for (int64_t i = 0; i <= partialDimIdx; ++i) {
        coord[i] = (colStart / innerDimProd[i]) % tilingData_.tailDimSize[i];
    }
    /* 基址: 行基址(由调用方给出) + 固定维坐标 + 部分维起始坐标 × 各维 stride */
    int64_t gmElemOffset = rowBase;
    for (int64_t i = 0; i <= partialDimIdx; ++i) {
        gmElemOffset += coord[i] * tilingData_.tailDimStride[i];
    }
    // 按层数生成 1/2/3 层 NDDMA 描述符: 满维整块(dst 步长逐层递增) + 部分维
    NdDmaDci();
    if (tilingData_.dmaLevel == 1) {
        EmitNddma1Layer(dst, gmElemOffset, partialDimIdx, partialElemCount);
    } else if (tilingData_.dmaLevel == 2) {
        EmitNddma2Layer(dst, gmElemOffset, partialDimIdx, partialElemCount);
    } else {
        EmitNddma3Layer(dst, gmElemOffset, partialDimIdx, partialElemCount);
    }
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U, kPrefixKey>::GetOuterBase(int64_t outerIdx)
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

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::Process()
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= tilingData_.usedCoreNum) {
        return;
    }
    // rowCount = 总行数 = axisLen * ∏ outerDimSize(与 host ComputeRowDims 恒等)
    int64_t rowCount = tilingData_.axisLen;
    for (int64_t i = 0; i < tilingData_.outerDimNum; ++i) {
        rowCount *= tilingData_.outerDimSize[i];
    }
    // blockIdx 行优先: 连续 colTileNum 个核属于同一行组
    // colTileNum = CeilDiv(rowElemCount, colTileElemCount)(与 host FinalizeColTile 恒等)
    const int64_t colTileNumPerRow = Ops::Base::CeilDiv(rowElemCount_, tilingData_.colTileElemCount);
    const int64_t rowStartIdx = (blockIdx / colTileNumPerRow) * tilingData_.rowsPerCore;
    const int64_t rowEndIdx = min(rowStartIdx + tilingData_.rowsPerCore, rowCount); // 最后一组可能不足
    const int64_t colTileIdx = blockIdx % colTileNumPerRow;
    const int64_t colTileStart = colTileIdx * tilingData_.colTileElemCount;
    if (colTileStart >= rowElemCount_) {
        return;
    }
    // 最后一个 tile 可能不足
    const int64_t tileElemCount = min(tilingData_.colTileElemCount, rowElemCount_ - colTileStart);

    // 行 = (outerIdx, axisIdx); 每行输入基址 = outer 坐标累加 + axisIdx * axisStride.
    // 行轴有前缀依赖: 输出起点 = outerIdx * totalOutAxis * rowElemCount
    //                            + Σ_{k < axisIdx} repeats[k] * rowElemCount
    int64_t outerIdx = rowStartIdx / tilingData_.axisLen;
    int64_t axisIdx = rowStartIdx - outerIdx * tilingData_.axisLen;
    int64_t gmOuterBase = GetOuterBase(outerIdx);
    int64_t prefixBefore = 0;
    if (tilingData_.repeatScalarValue > -1) {
        prefixBefore = axisIdx * tilingData_.repeatScalarValue;
    } else if constexpr (kPrefixKey == SMID_PREFIX_KEY_SCAN) {
        // 现扫档(key 104, <512B): 小 repeats 单块覆盖全轴, 本核标量现扫, 免相位免 SyncAll
        LoadRepeatsChunk(0);
        prefixBefore = 0;
        for (int64_t k = 0; k < axisIdx; ++k) {
            prefixBefore += GetRepeatValue(k);
        }
    } else if constexpr (kPrefixKey == SMID_PREFIX_KEY_UB_TABLE) {
        // UB 表档(key 105, [512B,8KB)): 本核 VF 扫描成表驻 UB(核间零依赖), O(1) 查表
        ScanPrefixUb();
        prefixBefore = (axisIdx == 0) ? 0 : GetInclPrefix(axisIdx - 1);
    } else {
        // GM 档(key 103): apt 相位 CumSumExclusive 已算好前缀和, 主核直接查表
        prefixBefore = prefixGm_.GetValue(axisIdx);
    }
    int64_t outElemCursor = outerIdx * tilingData_.totalOutAxis * rowElemCount_ + prefixBefore * rowElemCount_;
    for (int64_t rowIdx = rowStartIdx; rowIdx < rowEndIdx; ++rowIdx) {
        int64_t repeatTimes = GetRepeatValue(axisIdx);
        if (repeatTimes > 0) {
            ProcessRow(gmOuterBase + axisIdx * tilingData_.axisStride, colTileStart, tileElemCount, repeatTimes,
                       outElemCursor);
        }
        outElemCursor += repeatTimes * rowElemCount_;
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

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::ProcessRow(int64_t gmRowBase, int64_t colTileStart,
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

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::ProcessFill(int64_t gmRowBase, int64_t colStart,
                                                                             int64_t copyElemCount, int64_t repeatTimes,
                                                                             int64_t outElemBase)
{
    LocalTensor<T> xInAlloc = dataQueue_.AllocTensor<T>();
    LoadRow(xInAlloc, gmRowBase, colStart, copyElemCount);
    dataQueue_.EnQue(xInAlloc);
    LocalTensor<T> xInLocal = dataQueue_.DeQue<T>();
    /* 广播批量不受 UB 容量约束, 仅受 LoopMode 循数上限(loop1Size < 2^21, dav assert)约束 */
    constexpr int64_t loop1SizeLimit = (1LL << 21) - 1;
    // 分发回: LoopMode 源零步进广播, 直到 repeats 份全部写完
    int64_t copiesRemaining = repeatTimes;
    int64_t copiesDone = 0;
    while (copiesRemaining > 0) {
        int64_t repeatCopies = min(copiesRemaining, loop1SizeLimit);
        WriteOut(xInLocal, repeatCopies, copyElemCount, outElemBase + copiesDone * rowElemCount_ + colStart);
        copiesRemaining -= repeatCopies;
        copiesDone += repeatCopies;
    }
    dataQueue_.FreeTensor(xInLocal);
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::WriteOut(const LocalTensor<T>& xInLocal,
                                                                          int64_t repeatCopies, int64_t copyElemCount,
                                                                          int64_t dstElemOffset)
{
    /* LoopMode 单条 MTE3 整批广播:
     * 源零步进(loop1SrcStride=0, 每份读同一物化份, 天然满足 UB 侧 32B 步进约束),
     * 目的按行宽步进(字节粒度域, 非对齐行宽合法), blockLen 字节粒度携带有效块长 */
    LoopModeParams loopParams;
    loopParams.loop1Size = static_cast<uint32_t>(repeatCopies);
    loopParams.loop2Size = 1;
    loopParams.loop1SrcStride = 0;
    loopParams.loop2SrcStride = 0;
    loopParams.loop1DstStride = static_cast<uint64_t>(rowElemCount_ * sizeof(T));
    loopParams.loop2DstStride = 0;
    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen = static_cast<uint32_t>(copyElemCount * sizeof(T));
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    DataCopyPad<T, PaddingMode::Compact>(yGm_[dstElemOffset], xInLocal, outParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
}
template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::EmitNddma1Layer(const AscendC::LocalTensor<T>& dst,
                                                                                 int64_t gmElemOffset,
                                                                                 int64_t partialDimIdx,
                                                                                 int64_t partialElemCount)
{
    static constexpr NdDmaConfig nddmaCfg = {};
    NdDmaLoopInfo<1> li{};
    li.loopSize[0] = static_cast<uint32_t>(partialElemCount);
    li.loopSrcStride[0] = static_cast<uint64_t>(tilingData_.tailDimStride[partialDimIdx]);
    li.loopDstStride[0] = 1;
    NdDmaParams<T, 1> param{li, (T)0};
    DataCopy<T, 1, nddmaCfg>(dst, xGm_[gmElemOffset], param);
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::EmitNddma2Layer(const AscendC::LocalTensor<T>& dst,
                                                                                 int64_t gmElemOffset,
                                                                                 int64_t partialDimIdx,
                                                                                 int64_t partialElemCount)
{
    static constexpr NdDmaConfig nddmaCfg = {};
    NdDmaLoopInfo<2> li{};
    li.loopSize[0] = static_cast<uint32_t>(tilingData_.tailDimSize[tilingData_.tailDimNum - 1]);
    li.loopSrcStride[0] = static_cast<uint64_t>(tilingData_.tailDimStride[tilingData_.tailDimNum - 1]);
    li.loopDstStride[0] = 1;
    li.loopSize[1] = static_cast<uint32_t>(partialElemCount);
    li.loopSrcStride[1] = static_cast<uint64_t>(tilingData_.tailDimStride[partialDimIdx]);
    li.loopDstStride[1] = static_cast<uint32_t>(tilingData_.tailDimSize[tilingData_.tailDimNum - 1]);
    NdDmaParams<T, 2> param{li, (T)0};
    DataCopy<T, 2, nddmaCfg>(dst, xGm_[gmElemOffset], param);
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::EmitNddma3Layer(const AscendC::LocalTensor<T>& dst,
                                                                                 int64_t gmElemOffset,
                                                                                 int64_t partialDimIdx,
                                                                                 int64_t partialElemCount)
{
    static constexpr NdDmaConfig nddmaCfg = {};
    NdDmaLoopInfo<3> li{};
    li.loopSize[0] = static_cast<uint32_t>(tilingData_.tailDimSize[tilingData_.tailDimNum - 1]);
    li.loopSrcStride[0] = static_cast<uint64_t>(tilingData_.tailDimStride[tilingData_.tailDimNum - 1]);
    li.loopDstStride[0] = 1;
    li.loopSize[1] = static_cast<uint32_t>(tilingData_.tailDimSize[tilingData_.tailDimNum - 2]);
    li.loopSrcStride[1] = static_cast<uint64_t>(tilingData_.tailDimStride[tilingData_.tailDimNum - 2]);
    li.loopDstStride[1] = static_cast<uint32_t>(tilingData_.tailDimSize[tilingData_.tailDimNum - 1]);
    li.loopSize[2] = static_cast<uint32_t>(partialElemCount);
    li.loopSrcStride[2] = static_cast<uint64_t>(tilingData_.tailDimStride[partialDimIdx]);
    li.loopDstStride[2] = static_cast<uint32_t>(tilingData_.tailDimSize[tilingData_.tailDimNum - 1] *
                                                tilingData_.tailDimSize[tilingData_.tailDimNum - 2]);
    NdDmaParams<T, 3> param{li, (T)0};
    DataCopy<T, 3, nddmaCfg>(dst, xGm_[gmElemOffset], param);
}

} // namespace RepeatInterleave
#endif // REPEAT_INTERLEAVE_NC_H
