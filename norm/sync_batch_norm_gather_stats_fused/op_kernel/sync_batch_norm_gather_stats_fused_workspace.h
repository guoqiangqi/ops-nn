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
            ubFormer = GetBlockIdx() == (blockNum - 1) ? tilingData->ubFormerOfTail : tilingData->ubFormerOfFormer;
            ubLoop = GetBlockIdx() == (blockNum - 1) ? tilingData->ubLoopOfTail : tilingData->ubLoopOfFormer;
            ubTail = GetBlockIdx() == (blockNum - 1) ? tilingData->ubTailOfTail : tilingData->ubTailOfFormer;

            meanGm.SetGlobalBuffer((__gm__ T*)mean, nLength * cLength);
            invstdGm.SetGlobalBuffer((__gm__ T*)invstd, nLength * cLength);
            countsGm.SetGlobalBuffer((__gm__ T*)counts, nLength);
            runningVarGm.SetGlobalBuffer((__gm__ T*)runningVar, cLength);
            countsSumGm.SetGlobalBuffer((__gm__ float*)countsSum, 1);
            meanAllOutGm.SetGlobalBuffer((__gm__ T*)meanAllOut, cLength);
            invstdAllOutGm.SetGlobalBuffer((__gm__ T*)invstdAllOut, cLength);
            runningVarOutGm.SetGlobalBuffer((__gm__ T*)runningVarOut, cLength);

            ////大小待确定，数量待确定

            pipe.InitBuffer(queue0_, 1, ubFormer);
            pipe.InitBuffer(queue1_, 1, ubFormer);
            pipe.InitBuffer(queue2_, 1, ubFormer);
            pipe.InitBuffer(queue3_, 1, ubFormer);
            countsSumScalar = static_cast<float>(1.0) / static_cast<float>(countsSumGm.GetValue(0));
            unbiasCountsSum = static_cast<float>(1.0) / (static_cast<float>(countsSumGm.GetValue(0)) - 1);

            // === 调试打印 ===
            // printf("Init: blockIdx=%d, blockNum=%ld\n", GetBlockIdx(), blockNum);
            // printf("Init: nLength=%ld, cLength=%ld\n", nLength, cLength);
            // printf("Init: blockFormer=%ld, blockTail=%ld\n", tilingData->blockFormer, tilingData->blockTail);
            // printf(
            //     "Init: cFormerAlignV_=%ld, cTailAlignV_=%ld\n", tilingData->cFormerAlignV_,
            //     tilingData->cTailAlignV_);
            // printf(
            //     "Init: cFormerAlignM_=%ld, cTailAlignM_=%ld\n", tilingData->cFormerAlignM_,
            //     tilingData->cTailAlignM_);
            // printf("Init: curCLength=%ld, blockCStart=%ld\n", curCLength, blockCStart);
            // printf("Init: curColNum=%ld, curColNumM=%ld\n", curColNum, curColNumM);
            // printf("Init: ubFormer=%ld\n", ubFormer);
            // printf(
            //     "Init: wholeBufferByteSize=%ld, nBufferByteSize=%ld\n", tilingData->wholeBufferByteSize,
            //     tilingData->nBufferByteSize);
            // printf(
            //     "Init: cBufferByteSize=%ld, nBrcbBufferByteSize=%ld\n", ubFormer,
            //     tilingData->nBrcbBufferByteSize);
            // printf(
            //     "Init: ubFormer=%ld, ubLoop=%ld, ubTail=%ld\n", tilingData->ubFormer, tilingData->ubLoop,
            //     tilingData->ubTail);
            // printf("Init: momentum=%f, eps=%f\n", momentum, eps);
            // === 调试打印结束 ===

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
                Duplicate(buffer2_, static_cast<float>(0.0), ubFormer);
                buffer3_ = queue3_.AllocTensor<float>();
                Duplicate(buffer3_, static_cast<float>(0.0), ubFormer);

                int64_t curColNum = ubIdx == ubLoop - 1 ? ubTail : ubFormer;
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
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams intriParams;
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
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams intriParams;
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
        float countValue = static_cast<float>(countsGm.GetValue(rowIdx));

        Muls(buffer0_, buffer0_, countValue, curColNum);
        PipeBarrier<PIPE_V>();

        AscendC::Muls(buffer0_, buffer0_, countsSumScalar, curColNum);
        PipeBarrier<PIPE_V>();

        Add(buffer2_, buffer2_, buffer0_, curColNum);
        PipeBarrier<PIPE_V>();

        queue0_.FreeTensor(buffer0_);
    }

    __aicore__ inline void ComputeGlobalVar(const int64_t rowIdx, const int64_t ubIdx, const int64_t curColNum)
    {
        CopyMean(rowIdx, ubIdx, curColNum);
        CopyInvstd(rowIdx, ubIdx, curColNum);
        float countValue = static_cast<float>(countsGm.GetValue(rowIdx));

        Reciprocal(buffer1_, buffer1_, curColNum);
        PipeBarrier<PIPE_V>();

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
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyParams intriParams;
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

        DataCopyParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = curColNum * sizeof(T);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;

        DataCopyPad(meanAllOutGm[blockCStart + ubIdx * ubFormer], buffer3_.ReinterpretCast<T>(), intriParams);

        queue2_.FreeTensor(buffer2_);
    }

    __aicore__ inline void ComputeGlobalInvstdWithRunningVar(const int64_t ubIdx, const int64_t curColNum)
    {
        buffer1_ = queue1_.AllocTensor<float>();

        CopyRunningVar(ubIdx, curColNum);

        Muls(buffer0_, buffer0_, 1.0f - momentum, curColNum);
        PipeBarrier<PIPE_V>();

        AscendC::Muls(buffer1_, buffer3_, unbiasCountsSum, curColNum);
        PipeBarrier<PIPE_V>();

        Muls(buffer1_, buffer1_, momentum, curColNum);
        PipeBarrier<PIPE_V>();

        event_t event0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(event0);
        WaitFlag<HardEvent::MTE3_V>(event0);

        buffer2_ = queue2_.AllocTensor<float>();
        Add(buffer2_, buffer1_, buffer0_, curColNum); // runningVarOut
        PipeBarrier<PIPE_V>();

        AscendC::Muls(buffer3_, buffer3_, countsSumScalar, curColNum);
        PipeBarrier<PIPE_V>();

        Adds(buffer3_, buffer3_, eps, curColNum);
        PipeBarrier<PIPE_V>();

        Sqrt(buffer3_, buffer3_, curColNum); // invastdAll
        PipeBarrier<PIPE_V>();

        Reciprocal(buffer3_, buffer3_, curColNum);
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
    float momentum;
    float countsSumScalar;
    float eps;
    float unbiasCountsSum;
    int64_t blockCStart;

    GlobalTensor<T> meanGm;
    GlobalTensor<T> invstdGm;
    GlobalTensor<T> countsGm;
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