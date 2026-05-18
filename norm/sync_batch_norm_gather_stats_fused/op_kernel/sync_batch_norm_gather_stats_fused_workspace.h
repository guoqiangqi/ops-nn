/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file without the compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_WORKSPACE_H
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_WORKSPACE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace SyncBatchNormGatherStatsFused {
using namespace AscendC;

template <typename T>
class SyncBatchNormGatherStatsFusedWorkspace {
public:
    __aicore__ inline SyncBatchNormGatherStatsFusedWorkspace(){};

    __aicore__ inline void Init(
        GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningVar, GM_ADDR countsSum, GM_ADDR meanAllOut,
        GM_ADDR invstdAllOut, GM_ADDR runningVarOut, GM_ADDR workspace,
        const SyncBatchNormGatherStatsFusedTilingDataWorkspace* tilingData, TPipe& pipeIn)
    {
        pipe = pipeIn;
        nLength = tilingData->nLength;
        cLength = tilingData->cLength;
        blockNum = tilingData->blockNum;
        momentum = tilingData->momentum;
        eps = tilingData->eps;

        if (GetBlockIdx() < tilingData->blockNum) {
            blockCStart = GetBlockIdx() * tilingData->blockFormer;
            curCLength = GetBlockIdx() == (blockNum - 1) ? tilingData->blockTail : tilingData->blockFormer;
            ubFormer = GetBlockIdx() == (blockNum - 1) ? tilingData->ubFormerOfTail : tilingData->ubFormerOfFormer;
            ubLoop = GetBlockIdx() == (blockNum - 1) ? tilingData->ubLoopOfTail : tilingData->ubLoopOfFormer;
            ubTail = GetBlockIdx() == (blockNum - 1) ? tilingData->ubTailOfTail : tilingData->ubTailOfFormer;

            meanGm.SetGlobalBuffer((__gm__ T*)mean, nLength * cLength);
            invstdGm.SetGlobalBuffer((__gm__ T*)invstd, nLength * cLength);
            countsGm.SetGlobalBuffer((__gm__ float*)counts, nLength);
            runningVarGm.SetGlobalBuffer((__gm__ T*)runningVar, cLength);
            countsSumGm.SetGlobalBuffer((__gm__ float*)countsSum, 1);
            meanAllOutGm.SetGlobalBuffer((__gm__ T*)meanAllOut, cLength);
            invstdAllOutGm.SetGlobalBuffer((__gm__ T*)invstdAllOut, cLength);
            runningVarOutGm.SetGlobalBuffer((__gm__ T*)runningVarOut, cLength);

            ////大小待确定，数量待确定

            int64_t bufferSize = ubFormer * sizeof(float);
            pipe.InitBuffer(queue0_, 1, bufferSize);
            pipe.InitBuffer(queue1_, 1, bufferSize);
            pipe.InitBuffer(queue2_, 1, bufferSize);
            pipe.InitBuffer(queue3_, 1, bufferSize);
            countsSumScalar = static_cast<float>(countsSumGm.GetValue(0));
            unbiasCountsSum = static_cast<float>(countsSumGm.GetValue(0)) - 1;
            // printf("countSum: %x\n", countsSumScalar);

            CrossCoreSetFlag<0x0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL);
        } else {
            CrossCoreSetFlag<0x0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL);
        }
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() < blockNum) {
            for (int64_t ubIdx = 0; ubIdx < ubLoop; ubIdx++) {
                buffer2_ = queue2_.AllocTensor<float>();
                Duplicate(buffer2_, static_cast<float>(0.0f), ubFormer);
                buffer3_ = queue3_.AllocTensor<float>();
                Duplicate(buffer3_, static_cast<float>(0.0f), ubFormer);

                int64_t curColNum = (ubIdx == ubLoop - 1) ? ubTail : ubFormer;
                for (int64_t rowIdx = 0; rowIdx < nLength; rowIdx++) {
                    ComputeGlobalMean(rowIdx, ubIdx, curColNum);
                }

                for (int64_t rowIdx = 0; rowIdx < nLength; rowIdx++) {
                    ComputeGlobalVar(rowIdx, ubIdx, curColNum);
                }
                meanAllCopyOut(ubIdx, curColNum);
                ComputeGlobalInvstdWithRunningVar(ubIdx, curColNum);
                ResultCoyOut(ubIdx, curColNum);
            }

            CrossCoreWaitFlag(SYNC_AIV_ONLY_ALL);
        } else {
            CrossCoreWaitFlag(SYNC_AIV_ONLY_ALL);
        }
    }

    __aicore__ inline void CopyMean(const int64_t rowIdx, const int64_t ubIdx, const int64_t curColNum)
    {
        // printf("strat copy mean");
        buffer0_ = queue0_.AllocTensor<float>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams intriParams;
        intriParams.blockCount = 1;
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;
        intriParams.blockLen = curColNum * sizeof(T);

        int64_t offset = rowIdx * cLength + blockCStart + ubIdx * ubFormer;

        if constexpr (IsSameType<T, float>::value) {
            DataCopyPad(buffer0_.ReinterpretCast<T>(), meanGm[offset], intriParams, padParams);
        } else {
            DataCopyPad(buffer0_.ReinterpretCast<T>()[ubFormer], meanGm[offset], intriParams, padParams);
        }

        queue0_.EnQue(buffer0_);
        buffer0_ = queue0_.DeQue<float>();
        if constexpr (!IsSameType<T, float>::value) {
            Cast(buffer0_, buffer0_.ReinterpretCast<T>()[ubFormer], RoundMode::CAST_NONE, ubFormer);
            PipeBarrier<PIPE_V>();
        }
        // printf("end copy mean");
    }

    __aicore__ inline void CopyInvstd(const int64_t rowIdx, const int64_t ubIdx, const int64_t curColNum)
    {
        buffer1_ = queue1_.AllocTensor<float>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams intriParams;
        intriParams.blockCount = 1;
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;
        intriParams.blockLen = curColNum * sizeof(T);
        int64_t offset = rowIdx * cLength + blockCStart + ubIdx * ubFormer;

        if constexpr (IsSameType<T, float>::value) {
            DataCopyPad(buffer1_.ReinterpretCast<T>(), invstdGm[offset], intriParams, padParams);
        } else {
            DataCopyPad(buffer1_.ReinterpretCast<T>()[ubFormer], invstdGm[offset], intriParams, padParams);
        }

        queue1_.EnQue(buffer1_);
        buffer1_ = queue1_.DeQue<float>();
        if constexpr (!IsSameType<T, float>::value) {
            Cast(buffer1_, buffer1_.ReinterpretCast<T>()[ubFormer], RoundMode::CAST_NONE, ubFormer);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ComputeGlobalMean(const int64_t rowIdx, const int64_t ubIdx, const int64_t curColNum)
    {
        CopyMean(rowIdx, ubIdx, curColNum);
        float countValue = countsGm.GetValue(rowIdx);
        // if ((blockCStart + ubIdx * ubFormer) <= 83908 && (blockCStart + ubIdx * ubFormer + curColNum) >= 83908) {
        //     int64_t index = 83908 - blockCStart + ubIdx * ubFormer;
        //     printf("value:%x\n", buffer0_.GetValue(index));
        // }
        Muls(buffer0_, buffer0_, countValue, curColNum);
        PipeBarrier<PIPE_V>();
        // if ((blockCStart + ubIdx * ubFormer) <= 83908 && (blockCStart + ubIdx * ubFormer + curColNum) >= 83908) {
        //     int64_t index = 83908 - blockCStart + ubIdx * ubFormer;
        //     printf("value:%x, count: %x\n", buffer0_.GetValue(index), countValue);
        // }

        buffer1_ = queue1_.AllocTensor<float>();
        Duplicate(buffer1_, countsSumScalar, curColNum);
        PipeBarrier<PIPE_V>();

        Div(buffer0_, buffer0_, buffer1_, curColNum);
        PipeBarrier<PIPE_V>();
        // if ((blockCStart + ubIdx * ubFormer) <= 83908 && (blockCStart + ubIdx * ubFormer + curColNum) >= 83908) {
        //     int64_t index = 83908 - blockCStart + ubIdx * ubFormer;
        //     printf("value:%x\n", buffer0_.GetValue(index));
        //     printf("buffer1_ value:%f\n", buffer1_.GetValue(index));     
        // }

        Add(buffer2_, buffer2_, buffer0_, curColNum);
        // if ((blockCStart + ubIdx * ubFormer) <= 83908 && (blockCStart + ubIdx * ubFormer + curColNum) >= 83908) {
        //     int64_t index = 83908 - blockCStart + ubIdx * ubFormer;
        //     printf("value:%f, 16进制%x\n", buffer2_.GetValue(index), buffer2_.GetValue(index));
        // }
        PipeBarrier<PIPE_V>();

        queue0_.FreeTensor(buffer0_);
        queue1_.FreeTensor(buffer1_);
    }

    __aicore__ inline void ComputeGlobalVar(const int64_t rowIdx, const int64_t ubIdx, const int64_t curColNum)
    {
        
        CopyInvstd(rowIdx, ubIdx, curColNum);
        float countValue = countsGm.GetValue(rowIdx);

        buffer0_ = queue0_.AllocTensor<float>();
        Duplicate(buffer0_, static_cast<float>(1.0f), curColNum);
        PipeBarrier<PIPE_V>();

        Div(buffer1_, buffer0_, buffer1_, curColNum);
        PipeBarrier<PIPE_V>();
        queue0_.FreeTensor(buffer0_);

        CopyMean(rowIdx, ubIdx, curColNum);

        Mul(buffer1_, buffer1_, buffer1_, curColNum);
        PipeBarrier<PIPE_V>();

        Adds(buffer1_, buffer1_, -eps, curColNum);
        PipeBarrier<PIPE_V>();

        Sub(buffer0_, buffer0_, buffer2_, curColNum);
        PipeBarrier<PIPE_V>();

        Mul(buffer0_, buffer0_, buffer0_, curColNum);
        PipeBarrier<PIPE_V>();

        Add(buffer0_, buffer0_, buffer1_, curColNum);
        PipeBarrier<PIPE_V>();

        Muls(buffer0_, buffer0_, countValue, curColNum);
        PipeBarrier<PIPE_V>();

        Add(buffer3_, buffer3_, buffer0_, curColNum);
        PipeBarrier<PIPE_V>();
        queue0_.FreeTensor(buffer0_);
        queue1_.FreeTensor(buffer1_);
    }

    __aicore__ inline void CopyRunningVar(const int64_t ubIdx, const int64_t curColNum)

    {
        buffer0_ = queue0_.AllocTensor<float>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = curColNum * sizeof(T);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;

        int64_t offset = blockCStart + ubIdx * ubFormer;
        if constexpr (IsSameType<T, float>::value) {
            DataCopyPad(buffer0_.ReinterpretCast<T>(), runningVarGm[offset], intriParams, padParams);
        } else {
            DataCopyPad(buffer0_.ReinterpretCast<T>()[ubFormer], runningVarGm[offset], intriParams, padParams);
        }

        queue0_.EnQue(buffer0_);
        buffer0_ = queue0_.DeQue<float>();
        if constexpr (!IsSameType<T, float>::value) {
            Cast(buffer0_, buffer0_.ReinterpretCast<T>()[ubFormer], RoundMode::CAST_NONE, curColNum);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void meanAllCopyOut(const int64_t ubIdx, const int64_t curColNum)
    {
        if constexpr (!IsSameType<T, float>::value) {
            Cast(buffer2_.ReinterpretCast<T>(), buffer2_, RoundMode::CAST_RINT, curColNum);
            PipeBarrier<PIPE_V>();
        }
        event_t event0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(event0);
        WaitFlag<HardEvent::V_MTE3>(event0);

        DataCopyExtParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = curColNum * sizeof(T);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;

        DataCopyPad(meanAllOutGm[blockCStart + ubIdx * ubFormer], buffer2_.ReinterpretCast<T>(), intriParams);

        queue2_.FreeTensor(buffer2_);
    }

    __aicore__ inline void ComputeGlobalInvstdWithRunningVar(const int64_t ubIdx, const int64_t curColNum)
    {
        buffer1_ = queue1_.AllocTensor<float>();

        CopyRunningVar(ubIdx, curColNum);

        Muls(buffer0_, buffer0_, 1.0f - momentum, curColNum);
        PipeBarrier<PIPE_V>();

        Duplicate(buffer1_, unbiasCountsSum, curColNum);
        PipeBarrier<PIPE_V>();

        Div(buffer1_, buffer3_, buffer1_, curColNum);
        PipeBarrier<PIPE_V>();

        Muls(buffer1_, buffer1_, momentum, curColNum);
        PipeBarrier<PIPE_V>();

        event_t event0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(event0);
        WaitFlag<HardEvent::MTE3_V>(event0);

        buffer2_ = queue2_.AllocTensor<float>();
        Add(buffer2_, buffer1_, buffer0_, curColNum); // runningVarOut
        PipeBarrier<PIPE_V>();

        Duplicate(buffer1_, countsSumScalar, curColNum);
        PipeBarrier<PIPE_V>();

        Div(buffer3_, buffer3_, buffer1_, curColNum);
        PipeBarrier<PIPE_V>();

        Adds(buffer3_, buffer3_, eps, curColNum);
        PipeBarrier<PIPE_V>();

        Sqrt(buffer3_, buffer3_, curColNum); // invastdAll
        PipeBarrier<PIPE_V>();

        Duplicate(buffer1_, static_cast<float>(1.0), curColNum);
        PipeBarrier<PIPE_V>();

        Div(buffer3_, buffer1_, buffer3_, curColNum);
        PipeBarrier<PIPE_V>();
        queue0_.FreeTensor(buffer0_);
        queue1_.FreeTensor(buffer1_);
    }

    __aicore__ inline void ResultCoyOut(const int64_t ubIdx, const int64_t curColNum) // 补齐Cast
    {
        if constexpr (!IsSameType<T, float>::value) {
            Cast(buffer2_.ReinterpretCast<T>(), buffer2_, RoundMode::CAST_RINT, curColNum);
            PipeBarrier<PIPE_V>();
            Cast(buffer3_.ReinterpretCast<T>(), buffer3_, RoundMode::CAST_RINT, curColNum);
            PipeBarrier<PIPE_V>();
        }
        event_t event0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(event0);
        WaitFlag<HardEvent::V_MTE3>(event0);

        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = curColNum * sizeof(T);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;

        int64_t offset = blockCStart + ubIdx * ubFormer;
        DataCopyPad(runningVarOutGm[offset], buffer2_.ReinterpretCast<T>(), intriParams);
        DataCopyPad(invstdAllOutGm[offset], buffer3_.ReinterpretCast<T>(), intriParams);

        queue3_.FreeTensor(buffer2_);
        queue3_.FreeTensor(buffer3_);
    }

private:
    TPipe pipe;
    constexpr static uint16_t SYNC_AIV_ONLY_ALL = 14;
    int64_t nLength;
    int64_t cLength;
    int64_t blockNum;
    int64_t ubFormer;
    int64_t ubLoop;
    int64_t ubTail;
    int64_t curCLength;
    float momentum;
    float countsSumScalar;
    float eps;
    float unbiasCountsSum;
    int64_t blockCStart;

    GlobalTensor<T> meanGm;
    GlobalTensor<T> invstdGm;
    GlobalTensor<float> countsGm;
    GlobalTensor<T> runningVarGm;
    GlobalTensor<float> countsSumGm;
    GlobalTensor<T> meanAllOutGm;
    GlobalTensor<T> invstdAllOutGm;
    GlobalTensor<T> runningVarOutGm;

    LocalTensor<float> buffer0_;
    LocalTensor<float> buffer1_;
    LocalTensor<float> buffer2_;
    LocalTensor<float> buffer3_;

    TQue<QuePosition::VECIN, 1> queue0_;
    TQue<QuePosition::VECIN, 1> queue1_;
    TQue<QuePosition::VECOUT, 1> queue2_;
    TQue<QuePosition::VECOUT, 1> queue3_;
};
} // namespace SyncBatchNormGatherStatsFused
#endif // SYNC_BATCH_NORM_GATHER_STATS_FUSED_WORKSPACE_H