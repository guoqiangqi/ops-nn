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
 * \file unsorted_segment_prod_input_partition.h
 * \brief v10: SplitCol input 行分核 (整数专用, bit-exact)
 *
 * 动机: v9 SplitCol 按 inner 列分核, usedCore = CeilDiv(inner, 32B/dtype)。inner=1 时
 * usedCore=1(单核)且 vector 通道浪费 (cols=1 但 colsAlign=8)。27 例不达标中 11 例是
 * usedCore=1 的 SplitCol(41%)。本 kernel 改按 input 行分核, 满核并行。
 *
 * 算法:
 *   stage1: 各核分 input 行 -> 各自算完整 output 的部分积 -> CopyOut 到 workspace[blockId]
 *   sync  : SyncAll()
 *   stage2: 按 output 元素分给各核并行 merge -> CopyIn 各核部分积 -> vector Mul -> CopyOut
 *
 * 与 v3-b DynSort 的本质区别: 本 kernel 全程 MTE(DataCopy)/V(Mul), 不存在
 * "SIMT 读 V 写的 UB" —— 那是 v3-b 在 David 架构上的死因。merge 亦为多核并行, 非 core0 串行。
 *
 * 精度: 仅整数(int32/uint32)启用。模 2^32 乘法满足结合律与交换律, 分核前后
 * (a*b)*(c*d) === a*b*c*d (mod 2^32), 即使中间溢出 wrap 行为亦一致 -> bit-exact。
 * 浮点禁止走本路径(tiling IsCapable 已排除), 归约顺序改变会使 prod 连乘误差指数放大。
 */

#ifndef UNSORTED_SEGMENT_PROD_INPUT_PARTITION_H
#define UNSORTED_SEGMENT_PROD_INPUT_PARTITION_H

#include "../unsorted_segment_common/arch35/unsorted_segment_base.h"

namespace UnsortedSegmentProd {
using namespace AscendC;

constexpr uint32_t IP_DB_BUF = 2;

// v10 input 行分核 kernel。X_T 限整数(tiling 保证), InitValueType 提供 identity=1,
// VectorComputeFunc 为 ComputeProd(AscendC::Mul), 与 v9 SplitCol 共用同一 functor。
template <typename X_T, typename IDS_T, typename InitValueType, typename VectorComputeFunc>
class KernelProdInputPartition {
public:
    __aicore__ inline KernelProdInputPartition(
        const UnsortedSegment::UnsortedSegmentProdInputPartTilingData* tiling, TPipe* pipe)
        : td_(tiling), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR segmentIds, GM_ADDR output, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputePartial();
    __aicore__ inline void MergePartial();

    AscendC::GlobalTensor<X_T> xGm_;
    AscendC::GlobalTensor<X_T> yGm_;
    AscendC::GlobalTensor<X_T> wsGm_;
    AscendC::GlobalTensor<IDS_T> idsGm_;
    TQue<QuePosition::VECIN, IP_DB_BUF> xQue_;
    TQue<QuePosition::VECIN, IP_DB_BUF> idsQue_;
    TQue<QuePosition::VECOUT, 1> yQue_;
    TQue<QuePosition::VECIN, IP_DB_BUF> mergeQue_;
    TQue<QuePosition::VECOUT, 1> mergeOutQue_;
    TPipe* pipe_ = nullptr;
    const UnsortedSegment::UnsortedSegmentProdInputPartTilingData* td_;

    uint64_t innerAlign_ = 0; // inner 向上 32B 对齐后的元素数
    uint64_t ySize_ = 0;      // 单核部分积元素数 = outputOuterDim * innerAlign_
};

template <typename X_T, typename IDS_T, typename InitValueType, typename VectorComputeFunc>
__aicore__ inline void KernelProdInputPartition<X_T, IDS_T, InitValueType, VectorComputeFunc>::Init(
    GM_ADDR x, GM_ADDR segmentIds, GM_ADDR output, GM_ADDR workspace)
{
    xGm_.SetGlobalBuffer((__gm__ X_T*)(x));
    idsGm_.SetGlobalBuffer((__gm__ IDS_T*)(segmentIds));
    yGm_.SetGlobalBuffer((__gm__ X_T*)(output));
    wsGm_.SetGlobalBuffer((__gm__ X_T*)(workspace));

    // 不需要 InitGmProd(output 置 1): stage2 merge 对每个 output 元素都是
    // "CopyIn 核0部分积 -> 累乘其余核 -> CopyOut", 全量覆写 output, 无读旧值。
    // 各核部分积在 UB 内以 identity=1 起算(Duplicate), 未命中的 segment 自然保持 1。
    // 若日后改为增量写, 须在此补 InitGmProd 并注意其内含 SyncAll。
    // innerAlign_ 恒为 32B 的整数倍元素数 -> 后续 InitBuffer 与 Duplicate/Mul 长度一致,
    // 消除 common split_col.h 中 InitBuffer(baseA) vs Duplicate(colsAlign) 的隐式假设。
    innerAlign_ = UnsortedSegment::Aligned(td_->innerDim * sizeof(X_T),
                                           static_cast<uint64_t>(UnsortedSegment::ONE_BLOCK_SIZE)) / sizeof(X_T);
    ySize_ = td_->outputOuterDim * innerAlign_;

    // stage1 buffers: x 一次 baseS 行, ids 一次 baseS 个, y 为完整 output 部分积
    pipe_->InitBuffer(xQue_, IP_DB_BUF, td_->baseS * innerAlign_ * sizeof(X_T));
    pipe_->InitBuffer(idsQue_, IP_DB_BUF,
                      UnsortedSegment::Aligned(td_->baseS * sizeof(IDS_T),
                                               static_cast<uint64_t>(UnsortedSegment::ONE_BLOCK_SIZE)));
    pipe_->InitBuffer(yQue_, 1, ySize_ * sizeof(X_T));
    // stage2 buffers: 每次 merge 一个 chunk, 逐核累乘
    pipe_->InitBuffer(mergeQue_, IP_DB_BUF, td_->mergeChunk * sizeof(X_T));
    pipe_->InitBuffer(mergeOutQue_, 1, td_->mergeChunk * sizeof(X_T));
}

// stage1: 本核负责的 input 行 -> 完整 output 部分积 -> workspace[blockId * ySize_]
template <typename X_T, typename IDS_T, typename InitValueType, typename VectorComputeFunc>
__aicore__ inline void KernelProdInputPartition<X_T, IDS_T, InitValueType, VectorComputeFunc>::ComputePartial()
{
    uint64_t blockId = GetBlockIdx();
    uint64_t rowStart = blockId * td_->normRowNum;
    if (rowStart >= td_->inputOuterDim) {
        // 本核无 input 行, 仍需把部分积置 identity=1 写入 workspace, 否则 merge 读到脏数据
        LocalTensor<X_T> yInit = yQue_.AllocTensor<X_T>();
        Duplicate(yInit, InitValueType::Get(), ySize_);
        yQue_.EnQue<X_T>(yInit);
        yInit = yQue_.DeQue<X_T>();
        UnsortedSegment::CopyOut(wsGm_, yInit, blockId * ySize_, 1, ySize_, 0, 0);
        yQue_.FreeTensor(yInit);
        return;
    }
    uint64_t rowEnd = rowStart + td_->normRowNum;
    if (rowEnd > td_->inputOuterDim) {
        rowEnd = td_->inputOuterDim;
    }
    uint64_t myRows = rowEnd - rowStart; // 恒 > 0

    LocalTensor<X_T> yLocal = yQue_.AllocTensor<X_T>();
    Duplicate(yLocal, InitValueType::Get(), ySize_);
    yQue_.EnQue<X_T>(yLocal);
    yLocal = yQue_.DeQue<X_T>();

    uint64_t sLoopNum = Ops::Base::CeilDiv(myRows, td_->baseS);
    for (uint64_t sLoop = 0; sLoop < sLoopNum; sLoop++) {
        uint64_t rowOff = sLoop * td_->baseS;
        uint64_t rows = (rowOff + td_->baseS > myRows) ? (myRows - rowOff) : td_->baseS;

        LocalTensor<IDS_T> idsLocal = idsQue_.AllocTensor<IDS_T>();
        UnsortedSegment::CopyIn(idsLocal, idsGm_, rowStart + rowOff, 1, rows, 0);
        idsQue_.EnQue<IDS_T>(idsLocal);
        event_t eventIDMTE2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);

        LocalTensor<X_T> xLocal = xQue_.AllocTensor<X_T>();
        // UB 内每行按 innerAlign_ 排布(32B 对齐), GM 内每行紧密 innerDim。
        // 注意: base.h 的 CopyIn 会把 dstStride 再乘 sizeof(T), 而 DataCopyExtParams
        // 的 dstStride 单位是 32B block —— 单位不一致, 故此处不使用 dstStride:
        // innerAlign_ == innerDim 时整块搬(最常见, inner 已对齐);
        // 否则逐行搬, 每行独立 offset, 完全避开 stride 语义歧义。
        if (innerAlign_ == td_->innerDim) {
            UnsortedSegment::CopyIn(xLocal, xGm_, (rowStart + rowOff) * td_->innerDim, 1, rows * td_->innerDim, 0, 0);
        } else {
            for (uint64_t r = 0; r < rows; r++) {
                UnsortedSegment::CopyIn(xLocal[r * innerAlign_], xGm_, (rowStart + rowOff + r) * td_->innerDim, 1,
                                        td_->innerDim, 0, 0);
            }
        }
        xQue_.EnQue<X_T>(xLocal);

        idsLocal = idsQue_.DeQue<IDS_T>();
        xLocal = xQue_.DeQue<X_T>();
        for (uint64_t i = 0; i < rows; i++) {
            int64_t dstIdx = static_cast<int64_t>(idsLocal.GetValue(i));
            if (dstIdx < 0 || dstIdx >= static_cast<int64_t>(td_->outputOuterDim)) {
                continue;
            }
            uint64_t dstOffset = static_cast<uint64_t>(dstIdx) * innerAlign_;
            // 行内顺序与 v9 SplitCol 完全一致(按 input 行序累乘), 整数下 bit-exact
            VectorComputeFunc()(yLocal, xLocal, dstOffset, i * innerAlign_, td_->innerDim);
        }
        xQue_.FreeTensor(xLocal);
        idsQue_.FreeTensor(idsLocal);
    }

    yQue_.EnQue<X_T>(yLocal);
    yLocal = yQue_.DeQue<X_T>();
    UnsortedSegment::CopyOut(wsGm_, yLocal, blockId * ySize_, 1, ySize_, 0, 0);
    yQue_.FreeTensor(yLocal);
}

// stage2: 按 output 元素分给各核并行 merge(非 core0 串行)。
// 本核负责 [mergeStart, mergeEnd) 区间, 逐核累乘 partCoreNum 份部分积。
template <typename X_T, typename IDS_T, typename InitValueType, typename VectorComputeFunc>
__aicore__ inline void KernelProdInputPartition<X_T, IDS_T, InitValueType, VectorComputeFunc>::MergePartial()
{
    uint64_t blockId = GetBlockIdx();
    uint64_t mergeStart = blockId * td_->mergeNormNum;
    if (mergeStart >= ySize_) {
        return;
    }
    uint64_t mergeEnd = mergeStart + td_->mergeNormNum;
    if (mergeEnd > ySize_) {
        mergeEnd = ySize_;
    }

    for (uint64_t off = mergeStart; off < mergeEnd; off += td_->mergeChunk) {
        uint64_t len = (off + td_->mergeChunk > mergeEnd) ? (mergeEnd - off) : td_->mergeChunk;

        // 以核 0 的部分积为起点, 依次乘上其余核的部分积
        LocalTensor<X_T> acc = mergeOutQue_.AllocTensor<X_T>();
        UnsortedSegment::CopyIn(acc, wsGm_, off, 1, len, 0, 0);
        mergeOutQue_.EnQue<X_T>(acc);
        acc = mergeOutQue_.DeQue<X_T>();

        for (uint64_t c = 1; c < td_->partCoreNum; c++) {
            LocalTensor<X_T> part = mergeQue_.AllocTensor<X_T>();
            UnsortedSegment::CopyIn(part, wsGm_, c * ySize_ + off, 1, len, 0, 0);
            mergeQue_.EnQue<X_T>(part);
            part = mergeQue_.DeQue<X_T>();
            VectorComputeFunc()(acc, part, static_cast<uint64_t>(0), static_cast<uint64_t>(0), len);
            mergeQue_.FreeTensor(part);
        }

        mergeOutQue_.EnQue<X_T>(acc);
        acc = mergeOutQue_.DeQue<X_T>();
        // workspace 按 innerAlign_ 排布, output 按 innerDim 紧密排布。
        // innerAlign_ == innerDim 时整块搬; 否则逐行搬(不用 srcStride, 单位语义见 CopyIn 处注释)。
        if (innerAlign_ == td_->innerDim) {
            UnsortedSegment::CopyOut(yGm_, acc, off, 1, len, 0, 0);
        } else {
            uint64_t rowBegin = off / innerAlign_;
            uint64_t rowCnt = len / innerAlign_;
            for (uint64_t r = 0; r < rowCnt; r++) {
                UnsortedSegment::CopyOut(yGm_, acc[r * innerAlign_], (rowBegin + r) * td_->innerDim, 1,
                                         td_->innerDim, 0, 0);
            }
        }
        mergeOutQue_.FreeTensor(acc);
    }
}

template <typename X_T, typename IDS_T, typename InitValueType, typename VectorComputeFunc>
__aicore__ inline void KernelProdInputPartition<X_T, IDS_T, InitValueType, VectorComputeFunc>::Process()
{
    // 注意: 不可在 SyncAll() 之前 early-return —— SyncAll 要求所有 launch 的核都到达,
    // 任一核提前返回会使其余核永久等待(kernel 卡死)。故两阶段内部各自判越界,
    // Process 层不做 GetBlockIdx()>=GetBlockNum() 的提前返回。
    // (同 base.h InitGm 的范式: 条件判断包住工作, SyncAll 在条件之外。)
    ComputePartial();
    SyncAll();
    MergePartial();
}

} // namespace UnsortedSegmentProd

#endif // UNSORTED_SEGMENT_PROD_INPUT_PARTITION_H
