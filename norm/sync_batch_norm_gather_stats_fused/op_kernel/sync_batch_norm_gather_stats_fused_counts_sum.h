/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file sync_batch_norm_gather_stats_fused_counts_sum.h
 * \brief
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_COUNTS_SUM
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_COUNTS_SUM

#include "kernel_operator.h"

namespace SyncBatchNormGatherStatsFused {
using namespace AscendC;
static constexpr int64_t DOUBLE_BUFFER = 2;
// static constexpr int64_t ROW_TEMPLATE = 180;
static constexpr int64_t COL_TEMPLATE = 64; // 因为Add mask的原因不太好调整
static constexpr int64_t UB_SIZE = 180 * 1024 + 2 * DOUBLE_BUFFER * COL_TEMPLATE * sizeof(float);
static constexpr int64_t FLOAT_ALIGN = 8;
static constexpr int64_t HALF_ALIGN = 16;

template <typename T>
class SyncBatchNormGatherStatsFusedCountsSum {
public:
    __aicore__ inline SyncBatchNormGatherStatsFusedCountsSum(){};
    __aicore__ inline void initBuffer(TPipe& pipe, GlobalTensor<T>& counts, GlobalTensor<float>& reduceresultworkspace)
    {
        pipe_ = pipe;
        pipe_.InitBuffer(queueIn_, DOUBLE_BUFFER, COL_TEMPLATE * sizeof(float));
        pipe_.InitBuffer(queueOut_, DOUBLE_BUFFER, sizeof(float));
        countsGM_ = counts;
        workspaceGM_ = reduceresultworkspace;
    }

    __aicore__ inline void FinalComputeProcess(int64_t tcolAlignV, int64_t tcol, float& conutsSum) //
    {
        colAlignV_ = tcolAlignV;
        col_ = tcol;

        buffer1_ = queueIn_.AllocTensor<float>();
        buffer2_ = queueOut_.AllocTensor<float>();

        int64_t colcycleCount = (colAlignV_ + COL_TEMPLATE - 1) / COL_TEMPLATE;
        int64_t colcyclePerBlockCount = (colcycleCount + GetBlockNum() - 1) / GetBlockNum();
        int64_t colSize = COL_TEMPLATE;
        int64_t taskId = 0;
        for (int64_t blocktaskId = 0; blocktaskId < colcyclePerBlockCount; blocktaskId++) {
            taskId = blocktaskId * GetBlockNum() + GetBlockIdx();
            if (taskId < colcycleCount) {
                if (taskId == colcycleCount - 1) {
                    colSize = col_ - COL_TEMPLATE * taskId;
                }
                copyIn(taskId, colSize);
                compute(colSize);
                copyOut();
            } else {
                break;
            }
        }
        queueIn_.FreeTensor(buffer1_);
        queueOut_.FreeTensor(buffer2_);
        SyncAll();

        buffer1_ = queueIn_.AllocTensor<float>();
        buffer2_ = queueOut_.AllocTensor<float>();

        finalReduce(GetBlockNum(), conutsSum);

        queueIn_.FreeTensor(buffer1_);
        queueOut_.FreeTensor(buffer2_);
    }

    __aicore__ inline void finalReduce(int64_t colSize, float& countsSum)
    {
        uint8_t rightPad = 0;
        bool isPad = false;
        int64_t remainder = colSize % FLOAT_ALIGN;
        if (remainder != 0) {
            rightPad = alignment - remainder;
            isPad = true;
        }
        DataCopyPadExtParams<float> padParams{isPad, 0, rightPad, 0};
        DataCopyExtParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = colSize * sizeof(float);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;

        DataCopyPad(buffer1_, workspaceGM_, intriParamMean, padParams);

        uint64_t mask = colSize;
        event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);

        WholeReduceSum(buffer2_, buffer1_, mask, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        countsSum = buffer2.GetValue(0);
    }

    __aicore__ inline void copyIn(int64_t colIndex, int64_t colSize)
    {
        uint8_t rightPad = 0;
        bool isPad = false;

        int64_t alignment = IsSameType<T, float>::value ? FLOAT_ALIGN : HALF_ALIGN;
        int64_t remainder = colSize % alignment;
        if (remainder != 0) {
            rightPad = alignment - remainder;
            isPad = true;
        }
        DataCopyPadExtParams<float> padParams{isPad, 0, rightPad, 0};
        DataCopyExtParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = colSize * sizeof(T);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;

        event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(event);
        WaitFlag<HardEvent::MTE3_MTE2>(event);

        event_t event1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(event1);
        WaitFlag<HardEvent::V_MTE2>(event1);

        int64_t offset = colIndex * COL_TEMPLATE;

        if constexpr (IsSameType<T, float>::value) {
            DataCopyPad(buffer1_.ReinterpretCast<T>(), countsGM_[offset], intriParamMean, padParams);
        } else {
            DataCopyPad(buffer1_.ReinterpretCast<T>()[colSize + rightPad], countsGM_[offset], intriParamMean, padParams);
        }

        if constexpr (!IsSameType<T, float>::value) {
            event_t event2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(event2);
            WaitFlag<HardEvent::MTE2_V>(event2);
            Cast(buffer1_, buffer1_.ReinterpretCast<T>()[colSize + rightPad], RoundMode::CAST_NONE, colSize + rightPad);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void compute(int64_t colSize)
    {
        int64_t colSizeMod = colSize % FLOAT_ALIGN;
        int64_t colSizeAlign = colSize;
        // 尾核补齐对齐
        if (colSizeMod != 0) {
            colSizeAlign += FLOAT_ALIGN - colSizeMod;
        }
        event_t event1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(event1);
        WaitFlag<HardEvent::MTE3_V>(event1);

        event_t event2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(event2);
        WaitFlag<HardEvent::MTE2_V>(event2);
        uint64_t mask = colSize;
        WholeReduceSum(buffer2_, buffer1_, mask, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void copyOut()
    {
        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = sizeof(T);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;

        event_t event0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(event0);
        WaitFlag<HardEvent::V_MTE3>(event0);
        int64_t offset = GetBlockIdx();
        SetAtomicAdd<float>();
        DataCopyPad(workspaceGM_[offset], buffer2_, intriParams);
        SetAtomicNone();
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> queueIn_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> queueOut_;

    LocalTensor<float> buffer1_;
    LocalTensor<float> buffer2_;

    GlobalTensor<T> countsGM_;
    GlobalTensor<float> workspaceGM_;

    int64_t colAlignV_;
    int64_t col_;
};
} // namespace SyncBatchNormGatherStatsFused
#endif