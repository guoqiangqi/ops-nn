/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rnn_gen_mask_v2.h
 * \brief RnnGenMaskV2 kernel实现（ascend950/arch35 regbase范式）
 *
 * seq_mask[t, b, :] = (t < seq_length[b]) ? 1 : 0，输出按行（r = t*B + b，每行H个元素）组织：
 * - SCH_DUP（通用）：按行切核。行值通过GM标量读取seq_length比较（L2缓存命中，规避
 *   MTE2搬运与标量读之间的流水同步问题），等值游程合并后Duplicate填充
 *   （相邻同值行合并为一次Duplicate），H非32B对齐时退化为逐元素标量填充，任意H/B/T均正确；
 * - SCH_BRCB（H按32B块对齐且较小、B为8的倍数）：按时间步切核。行值通过Subs/Maxs/Mins
 *   向量化比较得到（B为8的倍数保证scratch写地址按块对齐），再用Brcb将每行值广播成H个
 *   连续元素（k=H/blockElems次调用覆盖整个tile），指令数最少。
 * 两种策略输出tile均为整块连续内存，配合输出队列双缓冲，VEC填充与MTE3搬出流水重叠。
 */

#ifndef __RNN_GEN_MASK_V2_H__
#define __RNN_GEN_MASK_V2_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "rnn_gen_mask_v2_tiling_data.h"
#ifndef __CCE_KT_TEST__
#include "rnn_gen_mask_v2_tiling_key.h"
#endif

namespace NsRnnGenMaskV2 {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2; // 输出队列双缓冲（流水约定，非硬件约束）
constexpr int32_t SEQ_LEN_BUFFER_NUM = 1;
/* ---- 常量分类说明 ----
 * BLOCK_BYTES=32：架构常量，Ascend C向量指令一个block为32B（dst地址必须按其对齐），
 *                 与tiling侧GetUbBlockSize语义一致，新平台若变更需同步修改；
 * BRCB_GROUP=8：架构常量，Brcb指令单次repeat取8个源值并各自广播成8*32B的dst区。 */
constexpr int64_t BLOCK_BYTES = 32;
constexpr int64_t BRCB_GROUP = 8;

template <typename T, uint32_t SCH_MODE>
class RnnGenMaskV2Kernel {
public:
    __aicore__ inline RnnGenMaskV2Kernel() {}

    __aicore__ inline void Init(GM_ADDR seqLength, GM_ADDR seqMask, const RnnGenMaskV2TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessDup();
    __aicore__ inline void ProcessBrcb();
    __aicore__ inline void LoadSeqLength();
    __aicore__ inline void CopyOutTile(const LocalTensor<T>& outLocal, int64_t rowOffset, int64_t rowNum);

private:
    TPipe pipe_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue_;
    TQue<QuePosition::VECIN, SEQ_LEN_BUFFER_NUM> seqLenQueue_;

    TBuf<TPosition::VECCALC> seqLenFloatBuf_; // BRCB: seq_length转float
    TBuf<TPosition::VECCALC> valBufA_;        // BRCB: ping缓冲
    TBuf<TPosition::VECCALC> valBufB_;        // BRCB: pong缓冲
    TBuf<TPosition::VECCALC> scratchBuf_;     // BRCB: 行值(float)
    TBuf<TPosition::VECCALC> scratchHalfBuf_; // BRCB: 行值(half)，仅fp16输出

    GlobalTensor<int32_t> seqLenGm_;
    GlobalTensor<T> outGm_;

    LocalTensor<int32_t> seqLenUb_;

    int64_t totalRows_ = 0;
    int64_t batch_ = 0;
    int64_t hidden_ = 0;
    int64_t blockFactor_ = 0;
    int64_t tileFactor_ = 0;
};

template <typename T, uint32_t SCH_MODE>
__aicore__ inline void RnnGenMaskV2Kernel<T, SCH_MODE>::Init(GM_ADDR seqLength, GM_ADDR seqMask,
                                                             const RnnGenMaskV2TilingData* tilingData)
{
    totalRows_ = tilingData->totalRows;
    batch_ = tilingData->batchSize;
    hidden_ = tilingData->hiddenSize;
    blockFactor_ = tilingData->blockFactor;
    tileFactor_ = tilingData->tileFactor;
    if (totalRows_ <= 0 || batch_ <= 0 || hidden_ <= 0) {
        return;
    }

    // tiling保证B==len(seq_length)；标量seq_length场景（B=1）长度为1
    seqLenGm_.SetGlobalBuffer((__gm__ int32_t*)seqLength, batch_);
    outGm_.SetGlobalBuffer((__gm__ T*)seqMask, totalRows_ * hidden_);

    if constexpr (SCH_MODE == RNN_GEN_MASK_V2_SCH_DUP) {
        int64_t tileRows = tileFactor_;
        pipe_.InitBuffer(outQueue_, BUFFER_NUM, tileRows * hidden_ * static_cast<int64_t>(sizeof(T)));
    } else {
        int64_t tileTs = tileFactor_;
        int64_t rows = tileTs * batch_;
        pipe_.InitBuffer(outQueue_, BUFFER_NUM, rows * hidden_ * static_cast<int64_t>(sizeof(T)));
        pipe_.InitBuffer(seqLenQueue_, SEQ_LEN_BUFFER_NUM, batch_ * static_cast<int64_t>(sizeof(int32_t)));
        pipe_.InitBuffer(seqLenFloatBuf_, batch_ * static_cast<int64_t>(sizeof(float)));
        pipe_.InitBuffer(valBufA_, batch_ * static_cast<int64_t>(sizeof(float)));
        pipe_.InitBuffer(valBufB_, batch_ * static_cast<int64_t>(sizeof(float)));
        pipe_.InitBuffer(scratchBuf_, rows * static_cast<int64_t>(sizeof(float)));
        if constexpr (sizeof(T) == 2) {
            pipe_.InitBuffer(scratchHalfBuf_, rows * static_cast<int64_t>(sizeof(T)));
        }
    }
}

// 整体加载seq_length[B]到UB（GM基址与UB基址均天然对齐，长度任意由DataCopyPad处理）
template <typename T, uint32_t SCH_MODE>
__aicore__ inline void RnnGenMaskV2Kernel<T, SCH_MODE>::LoadSeqLength()
{
    LocalTensor<int32_t> seqLenLocal = seqLenQueue_.template AllocTensor<int32_t>();
    DataCopyExtParams loadParams;
    loadParams.blockCount = 1;
    loadParams.blockLen = static_cast<uint32_t>(batch_ * static_cast<int64_t>(sizeof(int32_t)));
    loadParams.srcStride = 0;
    loadParams.dstStride = 0;
    DataCopyPadExtParams<int32_t> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;
    DataCopyPad(seqLenLocal, seqLenGm_, loadParams, padParams);
    seqLenQueue_.EnQue(seqLenLocal);
    seqLenUb_ = seqLenQueue_.template DeQue<int32_t>();
}

template <typename T, uint32_t SCH_MODE>
__aicore__ inline void RnnGenMaskV2Kernel<T, SCH_MODE>::CopyOutTile(const LocalTensor<T>& outLocal, int64_t rowOffset,
                                                                    int64_t rowNum)
{
    outQueue_.EnQue(outLocal);
    LocalTensor<T> outReady = outQueue_.template DeQue<T>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(rowNum * hidden_ * static_cast<int64_t>(sizeof(T)));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(outGm_[rowOffset * hidden_], outReady, copyParams);
    outQueue_.FreeTensor(outReady);
}

template <typename T, uint32_t SCH_MODE>
__aicore__ inline void RnnGenMaskV2Kernel<T, SCH_MODE>::ProcessDup()
{
    int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    int64_t rowStart = blockIdx * blockFactor_;
    if (rowStart >= totalRows_) {
        return;
    }
    int64_t rowEnd = rowStart + blockFactor_;
    if (rowEnd > totalRows_) {
        rowEnd = totalRows_;
    }
    int64_t tileRows = tileFactor_;
    // H*sz为32B整数倍时行首按块对齐，可使用Duplicate批量填充
    bool rowAligned = (hidden_ * static_cast<int64_t>(sizeof(T))) % BLOCK_BYTES == 0;

    // 注：seq_length通过GM标量读取（L2缓存命中），避免MTE2搬运与标量读之间的流水同步问题
    for (int64_t r0 = rowStart; r0 < rowEnd; r0 += tileRows) {
        int64_t r1 = r0 + tileRows;
        if (r1 > rowEnd) {
            r1 = rowEnd;
        }
        LocalTensor<T> outLocal = outQueue_.template AllocTensor<T>();
        // 按时间步分段处理（段内b连续）
        int64_t seg = r0;
        while (seg < r1) {
            int64_t t = seg / batch_;
            int64_t segEnd = (t + 1) * batch_;
            if (segEnd > r1) {
                segEnd = r1;
            }
            int64_t b0 = seg - t * batch_;
            int64_t cnt = segEnd - seg;
            int64_t outBase = seg - r0;

            if (rowAligned) {
                // 行值游程合并：相邻同值行一次Duplicate填充
                int32_t curVal = (t < static_cast<int64_t>(seqLenGm_.GetValue(b0))) ? 1 : 0;
                int64_t runStart = 0;
                for (int64_t i = 1; i <= cnt; i++) {
                    int32_t nextVal;
                    if (i < cnt) {
                        nextVal = (t < static_cast<int64_t>(seqLenGm_.GetValue(b0 + i))) ? 1 : 0;
                    } else {
                        nextVal = 1 - curVal; // 触发末尾游程写回
                    }
                    if (nextVal != curVal) {
                        Duplicate(outLocal[(outBase + runStart) * hidden_], static_cast<T>(curVal),
                                  static_cast<int32_t>((i - runStart) * hidden_));
                        curVal = nextVal;
                        runStart = i;
                    }
                }
            } else {
                // H非32B对齐的兜底路径：逐元素标量填充（正确性优先）
                for (int64_t i = 0; i < cnt; i++) {
                    T val = (t < static_cast<int64_t>(seqLenGm_.GetValue(b0 + i))) ? static_cast<T>(1) :
                                                                                     static_cast<T>(0);
                    int64_t rowBase = (outBase + i) * hidden_;
                    for (int64_t h = 0; h < hidden_; h++) {
                        outLocal.SetValue(rowBase + h, val);
                    }
                }
            }
            seg = segEnd;
        }
        CopyOutTile(outLocal, r0, r1 - r0);
    }
}

template <typename T, uint32_t SCH_MODE>
__aicore__ inline void RnnGenMaskV2Kernel<T, SCH_MODE>::ProcessBrcb()
{
    int64_t blockIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
    int64_t timeStep = totalRows_ / batch_;
    int64_t tStart = blockIdx * blockFactor_;
    if (tStart >= timeStep) {
        return;
    }
    int64_t tEnd = tStart + blockFactor_;
    if (tEnd > timeStep) {
        tEnd = timeStep;
    }
    int64_t tileTs = tileFactor_;

    LoadSeqLength();
    // seq_length转float（整数在fp32下精确表示，比较无精度损失）
    LocalTensor<float> seqLenFloat = seqLenFloatBuf_.Get<float>();
    Cast(seqLenFloat, seqLenUb_, RoundMode::CAST_NONE, static_cast<int32_t>(batch_));

    LocalTensor<float> valA = valBufA_.Get<float>();
    LocalTensor<float> valB = valBufB_.Get<float>();
    LocalTensor<float> scratch = scratchBuf_.Get<float>();
    LocalTensor<T> scratchHalf;
    if constexpr (sizeof(T) == 2) {
        scratchHalf = scratchHalfBuf_.Get<T>();
    }

    int64_t blockElems = BLOCK_BYTES / static_cast<int64_t>(sizeof(T)); // 8: fp32, 16: fp16
    int64_t blocksPerRow = hidden_ / blockElems;                        // k，Brcb调用次数

    for (int64_t tt = tStart; tt < tEnd; tt += tileTs) {
        int64_t te = tt + tileTs;
        if (te > tEnd) {
            te = tEnd;
        }
        int64_t rows = (te - tt) * batch_;
        LocalTensor<T> outLocal = outQueue_.template AllocTensor<T>();

        // 1. 行值向量化比较：clamp(seqLen - t, 0, 1) -> 0/1
        //    B为8的倍数，scratch各时间步写首地址均按32B对齐
        for (int64_t t = tt; t < te; t++) {
            int64_t off = (t - tt) * batch_;
            Subs(valA, seqLenFloat, static_cast<float>(t), static_cast<int32_t>(batch_));
            Maxs(valB, valA, 0.0f, static_cast<int32_t>(batch_));
            Mins(scratch[off], valB, 1.0f, static_cast<int32_t>(batch_));
        }
        if constexpr (sizeof(T) == 2) {
            // fp16输出：整个tile一次性转half（整块转换保证dst按块对齐）
            Cast(scratchHalf, scratch, RoundMode::CAST_RINT, static_cast<int32_t>(rows));
        }

        // 2. Brcb广播扩展：值v广播到[v*H, (v+1)*H)，共k次调用覆盖所有行
        //    rows为8的倍数（B为8的倍数），无尾部行
        uint8_t repeatTime = static_cast<uint8_t>(rows / BRCB_GROUP);
        BrcbRepeatParams params(static_cast<uint16_t>(blocksPerRow), static_cast<uint16_t>(BRCB_GROUP * blocksPerRow));
        for (int64_t c = 0; c < blocksPerRow; c++) {
            if constexpr (sizeof(T) == 2) {
                Brcb(outLocal[c * blockElems], scratchHalf, repeatTime, params);
            } else {
                Brcb(outLocal[c * blockElems], scratch, repeatTime, params);
            }
        }
        PipeBarrier<PIPE_V>();

        CopyOutTile(outLocal, tt * batch_, rows);
    }
}

template <typename T, uint32_t SCH_MODE>
__aicore__ inline void RnnGenMaskV2Kernel<T, SCH_MODE>::Process()
{
    if (totalRows_ <= 0 || batch_ <= 0 || hidden_ <= 0) {
        return;
    }
    if constexpr (SCH_MODE == RNN_GEN_MASK_V2_SCH_BRCB) {
        ProcessBrcb();
    } else {
        ProcessDup();
    }
}

} // namespace NsRnnGenMaskV2
#endif // __RNN_GEN_MASK_V2_H__
