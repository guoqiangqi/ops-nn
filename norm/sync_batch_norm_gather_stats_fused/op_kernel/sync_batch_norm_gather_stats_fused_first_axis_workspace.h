/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file without the compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_FIRST_AXIS_WORKSPACE_H
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_FIRST_AXIS_WORKSPACE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "sync_batch_norm_gather_stats_fused_deterministic.h"
#include "sync_batch_norm_gather_stats_fused_compute.h"

namespace SyncBatchNormGatherStatsFused {
using namespace AscendC;

template <typename T>
class SyncBatchNormGatherStatsFusedFirstAxisWorkspace {
public:
    __aicore__ inline SyncBatchNormGatherStatsFusedFirstAxisWorkspace(){};

    __aicore__ inline void Init(
        GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningVar, GM_ADDR countsSum, GM_ADDR meanAllOut,
        GM_ADDR invstdAllOut, GM_ADDR runningVarOut, GM_ADDR workspace,
        const SyncBatchNormGatherStatsFusedTilingDataFirstAxisWorkspace* tilingData, TPipe& pipeIn)
    {
        pipe = pipeIn;
        nLength = tilingData->nLength;
        cLength = tilingData->cLength;
        blockNum = tilingData->blockNum;
        momentum = tilingData->momentum;
        eps = tilingData->eps;
        cAlign = tilingData->cAlignV;

        invstdAllOutGm.SetGlobalBuffer((__gm__ T*)invstdAllOut, cLength);
        runningVarOutGm.SetGlobalBuffer((__gm__ T*)runningVarOut, cLength);
        meanAllOutGm.SetGlobalBuffer((__gm__ T*)meanAllOut, cLength);
        runningVarGm.SetGlobalBuffer((__gm__ T*)runningVar, cLength);
        countsSumGm.SetGlobalBuffer((__gm__ float*)countsSum, 1);

        int64_t wsLenPerBlock = cAlign * WORKSPACE_NUM;
        meanAllResultworkspaceGM.SetGlobalBuffer((__gm__ float*)workspace, cAlign);
        varAllResultworkspaceGM.SetGlobalBuffer((__gm__ float*)workspace + cAlign, cAlign);
        workspaceGMOri.SetGlobalBuffer((__gm__ float*)workspace + 2 * cAlign, wsLenPerBlock * blockNum);

        if (GetBlockIdx() < tilingData->blockNum) {
            blockNStart = GetBlockIdx() * tilingData->blockFormer;
            curNLength = GetBlockIdx() == (blockNum - 1) ? tilingData->blockTail : tilingData->blockFormer;
            ubFormer = tilingData->ubFormer;
            ubLoop = tilingData->ubLoop;
            ubTail = tilingData->ubTail;

            meanGm.SetGlobalBuffer((__gm__ T*)mean, nLength * cLength);
            invstdGm.SetGlobalBuffer((__gm__ T*)invstd, nLength * cLength);
            countsGm.SetGlobalBuffer((__gm__ float*)counts, nLength);
            
            reduceWorkspaceGM.SetGlobalBuffer((__gm__ float*)workspace + (2 + GetBlockIdx()) * cAlign, cAlign);
            InitOutput<float>(reduceWorkspaceGM, cAlign, 0.0f);
            initBuffer();

            ////大小待确定，数量待确定

            // printf("countSum: %x\n", countsSumScalar);
        }
        countsSumScalar = static_cast<float>(countsSumGm.GetValue(0));
        unbiasCountsSum = static_cast<float>(countsSumGm.GetValue(0)) - 1;
    }

    __aicore__ inline void initBuffer()
    {
        int64_t bufferSize = ubFormer * sizeof(float);
        pipe.InitBuffer(queue0_, 1, bufferSize);
        pipe.InitBuffer(queue1_, 1, bufferSize);
        pipe.InitBuffer(queue2_, 1, bufferSize);
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() < blockNum) {
            for (int64_t ubIdx = 0; ubIdx < ubLoop; ubIdx++) {
                int64_t curColNum = (ubIdx == ubLoop - 1) ? ubTail : ubFormer;
                for (int64_t rowIdx = 0; rowIdx < curNLength; rowIdx++) {
                    ComputeGlobalMean(rowIdx, ubIdx, curColNum);
                }
            }
        }
        SyncAll();
        pipe.Reset();

        ComputeGlobalMeanDterministic();
        SyncAll();
        pipe.Reset();
        if (GetBlockIdx() < blockNum) {
            initBuffer();
            InitOutput<float>(reduceWorkspaceGM, cAlign, 0.0f);
            for (int64_t ubIdx = 0; ubIdx < ubLoop; ubIdx++) {
                int64_t curColNum = (ubIdx == ubLoop - 1) ? ubTail : ubFormer;
                CopyReduceWorkspaceResult(ubIdx, curColNum);
                for (int64_t rowIdx = 0; rowIdx < curNLength; rowIdx++) {
                    ComputeGlobalVar(rowIdx, ubIdx, curColNum);
                }
                queue2_.FreeTensor(buffer2_);
            }
        }
        SyncAll();
        pipe.Reset();
        ComputeGlobalVarDterministic();
        SyncAll();
        pipe.Reset();
        ComputeGlobalInvstdWithRunningVar();
    }

    __aicore__ inline void CopyReduceWorkspaceResult(const int64_t ubIdx, const int64_t curColNum)
    {
        buffer2_ = queue2_.AllocTensor<float>();
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        DataCopyExtParams intriParams;
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;
        intriParams.blockCount = 1;
        intriParams.blockLen = curColNum * sizeof(float);

        DataCopyPad(buffer2_, meanAllResultworkspaceGM[ubIdx * ubFormer], intriParams, padParams);

        queue2_.EnQue(buffer2_);
        buffer2_ = queue2_.DeQue<float>();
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

        int64_t offset = (blockNStart + rowIdx) * cLength + ubIdx * ubFormer;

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
        int64_t offset = (blockNStart + rowIdx) * cLength + ubIdx * ubFormer;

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
        float countValue = countsGm.GetValue(blockNStart + rowIdx);
        DataCopyExtParams intriParams = {1, static_cast<uint32_t>(curColNum * sizeof(float)), 0, 0, 0};

        event_t event0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(event0);
        WaitFlag<HardEvent::MTE2_V>(event0);

        Muls(buffer0_, buffer0_, countValue, curColNum);
        PipeBarrier<PIPE_V>();

        buffer1_ = queue1_.AllocTensor<float>();
        Duplicate(buffer1_, countsSumScalar, curColNum);
        PipeBarrier<PIPE_V>();

        Div(buffer0_, buffer0_, buffer1_, curColNum);
        PipeBarrier<PIPE_V>();

        event_t event1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(event1);
        WaitFlag<HardEvent::V_MTE3>(event1);

        SetAtomicAdd<float>();
        DataCopyPad(reduceWorkspaceGM[ubIdx * ubFormer], buffer0_, intriParams); // workspace part sum meanAll
        SetAtomicNone();
        // printf("offset: %d\n", ubIdx * ubFormer);
        // DumpTensor(reduceWorkspaceGM, 111, 1);
        // DumpTensor(buffer0_, 222, 2);

        queue0_.FreeTensor(buffer0_);
        queue1_.FreeTensor(buffer1_);
    }

    __aicore__ inline void ComputeGlobalVar(const int64_t rowIdx, const int64_t ubIdx, const int64_t curColNum)
    {
        CopyInvstd(rowIdx, ubIdx, curColNum);
        float countValue = countsGm.GetValue(blockNStart + rowIdx);
        DataCopyExtParams intriParams = {1, static_cast<uint32_t>(cAlign * sizeof(float)), 0, 0, 0};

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

        event_t event0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(event0);
        WaitFlag<HardEvent::MTE2_V>(event0);

        Sub(buffer0_, buffer0_, buffer2_, curColNum);
        PipeBarrier<PIPE_V>();

        Mul(buffer0_, buffer0_, buffer0_, curColNum);
        PipeBarrier<PIPE_V>();

        Add(buffer0_, buffer0_, buffer1_, curColNum);
        PipeBarrier<PIPE_V>();

        Muls(buffer0_, buffer0_, countValue, curColNum);
        PipeBarrier<PIPE_V>();

        event_t event1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(event1);
        WaitFlag<HardEvent::V_MTE3>(event1);
        SetAtomicAdd<float>();
        DataCopyPad(reduceWorkspaceGM[ubIdx * ubFormer], buffer0_, intriParams);
        SetAtomicNone();
        queue0_.FreeTensor(buffer0_);
        queue1_.FreeTensor(buffer1_);
    }

    __aicore__ inline void ComputeGlobalMeanDterministic()
    {
        SyncBatchNormGatherStatsFusedDeterminsticCompute<T> op;
        op.initBuffer(pipe, meanAllResultworkspaceGM, meanAllOutGm, workspaceGMOri, WORKSPACE_NUM, true);
        op.FinalProcessDeterministic(cAlign, blockNum, cLength);
    }

    __aicore__ inline void ComputeGlobalVarDterministic()
    {
        SyncBatchNormGatherStatsFusedDeterminsticCompute<T> op;
        op.initBuffer(pipe, varAllResultworkspaceGM, invstdAllOutGm, workspaceGMOri, WORKSPACE_NUM, false);
        op.FinalProcessDeterministic(cAlign, blockNum, cLength);
    }

    __aicore__ inline void ComputeGlobalInvstdWithRunningVar()
    {
        SyncBatchNormGatherStatsFusedRunningCompute<T> op;
        op.initBuffer(
            pipe, runningVarOutGm, invstdAllOutGm, runningVarGm, varAllResultworkspaceGM, countsSumScalar, momentum,
            eps, 1);
        op.FinalComputeProcess(cAlign, 1, cLength);
    }

private:
    TPipe pipe;
    constexpr static uint16_t SYNC_AIV_ONLY_ALL = 14;
    constexpr static uint16_t WORKSPACE_NUM = 1;
    int64_t nLength;
    int64_t cLength;
    int64_t blockNum;
    int64_t ubFormer;
    int64_t ubLoop;
    int64_t ubTail;
    int64_t curNLength;
    float momentum;
    float countsSumScalar;
    float eps;
    float unbiasCountsSum;
    int64_t blockNStart;
    int64_t cAlign;

    GlobalTensor<T> meanGm;
    GlobalTensor<T> invstdGm;
    GlobalTensor<float> countsGm;
    GlobalTensor<T> runningVarGm;
    GlobalTensor<float> countsSumGm;
    GlobalTensor<T> meanAllOutGm;
    GlobalTensor<T> invstdAllOutGm;
    GlobalTensor<T> runningVarOutGm;
    GlobalTensor<float> workspaceGMOri;
    GlobalTensor<float> meanAllResultworkspaceGM;
    GlobalTensor<float> varAllResultworkspaceGM;
    GlobalTensor<float> reduceWorkspaceGM;

    LocalTensor<float> buffer0_;
    LocalTensor<float> buffer1_;
    LocalTensor<float> buffer2_;

    TQue<QuePosition::VECIN, 1> queue0_;
    TQue<QuePosition::VECIN, 1> queue1_;
    TQue<QuePosition::VECIN, 1> queue2_;
};
} // namespace SyncBatchNormGatherStatsFused
#endif // SYNC_BATCH_NORM_GATHER_STATS_FUSED_FIRST_AXIS_WORKSPACE_H