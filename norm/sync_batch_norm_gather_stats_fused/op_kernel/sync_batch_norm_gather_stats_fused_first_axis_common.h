/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file without the compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_FIRST_AXIS_COMMON_H
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_FIRST_AXIS_COMMON_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "sync_batch_norm_gather_stats_fused_deterministic.h"
#include "sync_batch_norm_gather_stats_fused_compute.h"

namespace SyncBatchNormGatherStatsFused {
using namespace AscendC;

constexpr int32_t FA_COMMON_B32_BLOCK_SIZE = 8;
constexpr int32_t FA_COMMON_B16_BLOCK_SIZE = 16;
constexpr int32_t FA_COMMON_B32_REPEAT_SIZE = 64;
constexpr int32_t FA_COMMON_CONSTANT_EIGHT = 8;
constexpr int32_t FA_COMMON_MAX_REPEAT = 255;
constexpr int32_t FA_COMMON_VC_MAX_REPEAT = 248;

template <typename T>
class SyncBatchNormGatherStatsFusedFirstAxisCommon {
public:
    __aicore__ inline SyncBatchNormGatherStatsFusedFirstAxisCommon(){};

    __aicore__ inline void Init(
        GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningVar, GM_ADDR countsSum, GM_ADDR meanAllOut,
        GM_ADDR invstdAllOut, GM_ADDR runningVarOut, GM_ADDR workspace,
        const SyncBatchNormGatherStatsFusedTilingDataFirstAxisCommon* tilingData, TPipe& pipeIn)
    {
        pipe = pipeIn;
        nLength = tilingData->nLength;
        cLength = tilingData->cLength;
        blockNum = tilingData->blockNum;
        momentum = tilingData->momentum;
        eps = tilingData->eps;
        cAlign = tilingData->cAlignM;
        blockNStart = GetBlockIdx() * tilingData->blockFormer;
        curNLength = (GetBlockIdx() == blockNum - 1) ? tilingData->blockTail : tilingData->blockFormer;
        wholeBufferElemNums = tilingData->wholeBufferElemNums;

        meanAllOutGm.SetGlobalBuffer((__gm__ T*)meanAllOut, cLength);
        invstdAllOutGm.SetGlobalBuffer((__gm__ T*)invstdAllOut, cLength);
        runningVarOutGm.SetGlobalBuffer((__gm__ T*)runningVarOut, cLength);
        runningVarGm.SetGlobalBuffer((__gm__ T*)runningVar, cLength);
        countsSumGm.SetGlobalBuffer((__gm__ float*)countsSum, 1);

        int64_t wsLenPerBlock = cAlign * WORKSPACE_NUM;
        meanAllResultworkspaceGM.SetGlobalBuffer((__gm__ float*)workspace, cAlign);
        varAllResultworkspaceGM.SetGlobalBuffer((__gm__ float*)workspace + cAlign, cAlign);
        workspaceGMOri.SetGlobalBuffer((__gm__ float*)workspace + 2 * cAlign, wsLenPerBlock * blockNum);

        if (GetBlockIdx() < tilingData->blockNum) {
            ubFormer = tilingData->ubFormer;
            ubLoop = (GetBlockIdx() == blockNum - 1) ? tilingData->ubLoopOfTailBlock : tilingData->ubLoopOfFormerBlock;
            ubTail = (GetBlockIdx() == blockNum - 1) ? tilingData->ubTailOfTailBlock : tilingData->ubTailOfFormerBlock;
            meanGm.SetGlobalBuffer((__gm__ T*)mean, nLength * cLength);
            invstdGm.SetGlobalBuffer((__gm__ T*)invstd, nLength * cLength);
            countsGm.SetGlobalBuffer((__gm__ float*)counts, nLength);

            reduceWorkspaceGM.SetGlobalBuffer((__gm__ float*)workspace + (2 + GetBlockIdx()) * cAlign, cAlign);
            InitOutput<float>(reduceWorkspaceGM, cAlign, 0.0f);
            ////大小待确定，数量待确定

            initBuffer(tilingData);
        }
        countsSumScalar = static_cast<float>(countsSumGm.GetValue(0));
        unbiasCountsSum = static_cast<float>(countsSumGm.GetValue(0)) - 1.0f;
    }

    __aicore__ inline void initBuffer(const SyncBatchNormGatherStatsFusedTilingDataFirstAxisCommon* tilingData)
    {
        pipe.InitBuffer(queue0_, 1, tilingData->wholeBufferByteSize);
        pipe.InitBuffer(queue1_, 1, tilingData->wholeBufferByteSize);
        pipe.InitBuffer(queue2_, 1, tilingData->nBufferByteSize);
        pipe.InitBuffer(queue3_, 1, tilingData->cBufferByteSize);
        pipe.InitBuffer(queue4_, 1, tilingData->cBufferByteSize);
        pipe.InitBuffer(tmpTensor0_, tilingData->nBrcbBufferByteSize);
    }

    __aicore__ inline void Process(const SyncBatchNormGatherStatsFusedTilingDataFirstAxisCommon* tilingData)
    {
        if (GetBlockIdx() < blockNum) {
            buffer3_ = queue3_.AllocTensor<float>();
            Duplicate(buffer3_, static_cast<float>(0.0), cAlign);
            buffer5_ = tmpTensor0_.Get<float>();
            // printf("ubLoop: %d", ubLoop);
            for (int64_t ubIdx = 0; ubIdx < ubLoop; ubIdx++) {
                int64_t curRowNum = ubIdx == ubLoop - 1 ? ubTail : ubFormer;
                ComputeGlobalMean(ubIdx, curRowNum);
            }
        }
        // printf("111");
        SyncAll();
        pipe.Reset();
        // printf("222");
        ComputeGlobalMeanDterministic();
        SyncAll();
        pipe.Reset();
        // printf("333");
        if (GetBlockIdx() < blockNum) {
            initBuffer(tilingData);

            buffer4_ = queue4_.AllocTensor<float>();
            Duplicate(buffer4_, static_cast<float>(0.0), cAlign);
            buffer5_ = tmpTensor0_.Get<float>();

            CopyReduceWorkspaceResult();
            InitOutput<float>(reduceWorkspaceGM, cAlign, 0.0f);
            for (int64_t ubIdx = 0; ubIdx < ubLoop; ubIdx++) {
                int64_t curRowNum = ubIdx == ubLoop - 1 ? ubTail : ubFormer;
                ComputeGlobalVar(ubIdx, curRowNum);
            }
        }
        // printf("444");
        SyncAll();
        pipe.Reset();
        // printf("555");
        ComputeGlobalVarDterministic();
        SyncAll();
        pipe.Reset();
        // printf("666");
        ComputeGlobalInvstdWithRunningVar();
    }

    __aicore__ inline void CopyReduceWorkspaceResult()
    {
        buffer3_ = queue3_.AllocTensor<float>();
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        DataCopyExtParams intriParams;

        intriParams.srcStride = 0;
        intriParams.dstStride = 0;
        intriParams.blockCount = 1;
        intriParams.blockLen = cAlign * sizeof(float);

        DataCopyPad(buffer3_, meanAllResultworkspaceGM, intriParams, padParams);
        // if (GetBlockIdx() == 0)
        //     DumpTensor(meanAllResultworkspaceGM, 101, 1);
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer3_, 101, 1);

        queue3_.EnQue(buffer3_);
        buffer3_ = queue3_.DeQue<float>();
    }

    __aicore__ inline void CopyMean(const int64_t ubIdx, const int64_t curRowNum)
    {
        buffer0_ = queue0_.AllocTensor<float>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams intriParams;

        intriParams.srcStride = 0;
        intriParams.dstStride = 0;

        if (likely(cAlign == cLength)) {
            intriParams.blockCount = 1;
            intriParams.blockLen = curRowNum * cLength * sizeof(T);
        } else {
            intriParams.blockCount = curRowNum;
            intriParams.blockLen = cLength * sizeof(T);
            padParams.isPad = true;
            padParams.rightPadding = cAlign - cLength; // 默认十六对齐
        }

        int64_t offset = (blockNStart + ubIdx * ubFormer) * cLength;

        if constexpr (IsSameType<T, float>::value) {
            DataCopyPad(buffer0_.ReinterpretCast<T>(), meanGm[offset], intriParams, padParams);
        } else {
            DataCopyPad(buffer0_.ReinterpretCast<T>()[wholeBufferElemNums], meanGm[offset], intriParams, padParams);
        }

        queue0_.EnQue(buffer0_);
        buffer0_ = queue0_.DeQue<float>();

        if constexpr (!IsSameType<T, float>::value) {
            Cast(
                buffer0_, buffer0_.ReinterpretCast<T>()[wholeBufferElemNums], RoundMode::CAST_NONE,
                wholeBufferElemNums);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CopyInvstd(const int64_t ubIdx, const int64_t curRowNum)
    {
        // printf("strat copy invstd");
        buffer1_ = queue1_.AllocTensor<float>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams intriParams;

        intriParams.srcStride = 0;
        intriParams.dstStride = 0;

        if (likely(cAlign == cLength)) {
            intriParams.blockCount = 1;
            intriParams.blockLen = curRowNum * cLength * sizeof(T);
        } else {
            intriParams.blockCount = curRowNum;
            intriParams.blockLen = cLength * sizeof(T);
            padParams.isPad = true;
            padParams.rightPadding = cAlign - cLength; // 默认十六对齐
        }
        int64_t offset = (blockNStart + ubIdx * ubFormer) * cLength;

        if constexpr (IsSameType<T, float>::value) {
            DataCopyPad(buffer1_.ReinterpretCast<T>(), invstdGm[offset], intriParams, padParams);
        } else {
            DataCopyPad(buffer1_.ReinterpretCast<T>()[wholeBufferElemNums], invstdGm[offset], intriParams, padParams);
        }
        // if (GetBlockIdx() == 0)
        //     DumpTensor(invstdGm, 1111, 1);

        queue1_.EnQue(buffer1_);
        buffer1_ = queue1_.DeQue<float>();
        if constexpr (!IsSameType<T, float>::value) {
            Cast(
                buffer1_, buffer1_.ReinterpretCast<T>()[wholeBufferElemNums], RoundMode::CAST_NONE,
                wholeBufferElemNums);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CopyCount(const int64_t ubIdx, const int64_t curRowNum)
    {
        buffer2_ = queue2_.AllocTensor<float>();
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        DataCopyExtParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = curRowNum * sizeof(float);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;

        DataCopyPad(buffer2_, countsGm[blockNStart + ubIdx * ubFormer], intriParams, padParams);
        // if (GetBlockIdx() == 0) {
        //     printf("offset: %d\n", blockNStart + ubIdx * ubFormer);
        //     DumpTensor(countsGm, 12, nLength);
        // }
        queue2_.EnQue(buffer2_);
        buffer2_ = queue2_.DeQue<float>();
    }

    __aicore__ inline void ComputeGlobalMean(const int64_t ubIdx, const int64_t curRowNum)
    {
        CopyMean(ubIdx, curRowNum);

        CopyCount(ubIdx, curRowNum);
        BlockBroadcast<float>(buffer5_, buffer2_, curRowNum);
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer2_, 12, 1);

        PipeBarrier<PIPE_V>();
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer0_, 1, 1);
        BinElemWithInlinedLastBrcFP32(buffer0_, buffer0_, buffer5_, curRowNum, Mul);
        PipeBarrier<PIPE_V>();
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer0_, 2, 1);
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer5_, 3, 1);

        buffer1_ = queue1_.AllocTensor<float>();
        Duplicate(buffer1_, countsSumScalar, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();

        Div(buffer0_, buffer0_, buffer1_, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer0_, 4, 1);

        NlastReduceSum(buffer3_, buffer0_, curRowNum);
        PipeBarrier<PIPE_V>();
        queue0_.FreeTensor(buffer0_);
        queue1_.FreeTensor(buffer1_);
        queue2_.FreeTensor(buffer2_);
        if (ubIdx == ubLoop - 1) {
            DataCopyExtParams intriParams = {1, static_cast<uint32_t>(cAlign * sizeof(float)), 0, 0, 0};
            queue3_.EnQue(buffer3_);
            buffer3_ = queue3_.DeQue<float>();
            event_t event1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(event1);
            WaitFlag<HardEvent::V_MTE3>(event1);
            SetAtomicAdd<float>();
            DataCopyPad(reduceWorkspaceGM, buffer3_, intriParams); // workspace meanall
            SetAtomicNone();

            // if (GetBlockIdx() == 0)
            //     DumpTensor(reduceWorkspaceGM, 232, 1);
            // if (GetBlockIdx() == 0)
            //     DumpTensor(buffer3_, 777, 1);
            // printf("part sum:%f\n", reduceWorkspaceGM.GetValue(0));
            queue3_.FreeTensor(buffer3_);
        }
    }

    __aicore__ inline void ComputeGlobalVar(const int64_t ubIdx, const int64_t curRowNum)
    {
        CopyCount(ubIdx, curRowNum);
        CopyInvstd(ubIdx, curRowNum);

        buffer0_ = queue0_.AllocTensor<float>();
        Duplicate(buffer0_, static_cast<float>(1.0f), curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer1_, 1, 1);
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer0_, 2, 1);

        Div(buffer1_, buffer0_, buffer1_, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer1_, 3, 1);

        queue0_.FreeTensor(buffer0_);
        CopyMean(ubIdx, curRowNum);

        Mul(buffer1_, buffer1_, buffer1_, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer1_, 3, 1);

        Adds(buffer1_, buffer1_, -eps, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer1_, 4, 1);
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer0_, 5, 1);
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer3_, 5, 1);

        BinElemWithInlinedNLastBrcFP32(buffer0_, buffer0_, buffer3_, curRowNum, Sub);
        PipeBarrier<PIPE_V>();
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer0_, 5, 1);

        Mul(buffer0_, buffer0_, buffer0_, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer0_, 6, 1);

        Add(buffer0_, buffer0_, buffer1_, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer0_, 7, 1);

        BlockBroadcast<float>(buffer5_, buffer2_, curRowNum);
        PipeBarrier<PIPE_V>();

        BinElemWithInlinedLastBrcFP32(
            buffer0_, buffer0_, buffer5_, curRowNum, Mul); //((1/invstd^2 - eps) + (mean - meanAll)^2) * counts
        PipeBarrier<PIPE_V>();
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer2_, 8, 1);
        // if (GetBlockIdx() == 0)
        //     DumpTensor(buffer5_, 9, 1);

        NlastReduceSum(buffer4_, buffer0_, curRowNum);
        PipeBarrier<PIPE_V>();

        // if(GetBlockIdx() == 4) {DumpTensor(buffer5_, 9, 1); printf("   value: %x\n", buffer5_.GetValue(0));}
        queue0_.FreeTensor(buffer0_);
        queue1_.FreeTensor(buffer1_);
        queue2_.FreeTensor(buffer2_);
        if (ubIdx == ubLoop - 1) {
            DataCopyExtParams intriParams = {1, static_cast<uint32_t>(cAlign * sizeof(float)), 0, 0, 0};
            queue4_.EnQue(buffer4_);
            buffer4_ = queue4_.DeQue<float>();

            // if (GetBlockIdx() == 0)
            //     DumpTensor(buffer4_, 9999, 1);
            // if (GetBlockIdx() == 0)
            //     DumpTensor(reduceWorkspaceGM, 9999, 1);
            event_t event1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(event1);
            WaitFlag<HardEvent::V_MTE3>(event1);
            SetAtomicAdd<float>();
            DataCopyPad(reduceWorkspaceGM, buffer4_, intriParams); // workspace meanall
            SetAtomicNone();
            // if (GetBlockIdx() == 0)
            //     DumpTensor(reduceWorkspaceGM, 89999, 1);
            queue3_.FreeTensor(buffer3_);
            queue4_.FreeTensor(buffer4_);
        }
    }

    __aicore__ inline void ComputeGlobalMeanDterministic()
    {
        // DumpTensor(workspaceGMOri, 888, cAlign * blockNum);
        SyncBatchNormGatherStatsFusedDeterminsticCompute<T> op;
        op.initBuffer(pipe, meanAllResultworkspaceGM, meanAllOutGm, workspaceGMOri, WORKSPACE_NUM, true);
        op.FinalProcessDeterministic(cAlign, blockNum, cLength);
        // DumpTensor(meanAllResultworkspaceGM, 555, cAlign);
        // printf("meanAllResultworkspaceGM: %x\n", meanAllResultworkspaceGM.GetValue(0));
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ComputeGlobalVarDterministic()
    {
        // DumpTensor(workspaceGMOri, 888, cAlign * blockNum);
        SyncBatchNormGatherStatsFusedDeterminsticCompute<T> op;
        op.initBuffer(pipe, varAllResultworkspaceGM, invstdAllOutGm, workspaceGMOri, WORKSPACE_NUM, false);
        op.FinalProcessDeterministic(cAlign, blockNum, cLength);

        // DumpTensor(varAllResultworkspaceGM, 666, cAlign);
        // PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ComputeGlobalInvstdWithRunningVar()
    {
        SyncBatchNormGatherStatsFusedRunningCompute<T> op;
        op.initBuffer(
            pipe, runningVarOutGm, invstdAllOutGm, runningVarGm, varAllResultworkspaceGM, countsSumScalar, momentum,
            eps, 1);
        op.FinalComputeProcess(cAlign, 1, cLength);
        // PipeBarrier<PIPE_ALL>();
    }

    template <typename dType>
    __aicore__ inline void BlockBroadcast(
        const LocalTensor<dType>& dst, const LocalTensor<dType>& src, const int64_t curRowsNum)
    {
        constexpr int64_t MAX_REPEAT = 255;
        constexpr int64_t BLOCK_SIZE = FA_COMMON_CONSTANT_EIGHT; // 通常是8

        int64_t totalBlocks = (curRowsNum + BLOCK_SIZE - 1) / BLOCK_SIZE;
        int64_t processedBlocks = 0;

        while (processedBlocks < totalBlocks) {
            int64_t remainingBlocks = totalBlocks - processedBlocks;
            int64_t curRepeat = (remainingBlocks < MAX_REPEAT) ? remainingBlocks : MAX_REPEAT;

            int64_t srcOffset = processedBlocks * BLOCK_SIZE;

            // 执行广播操作
            Brcb(dst[srcOffset * BLOCK_SIZE], src[srcOffset], curRepeat, {1, BLOCK_SIZE});

            processedBlocks += curRepeat;
        }
    }

    __aicore__ inline void BinElemNLastBrcLargeStride(
        const LocalTensor<float>& dst, const LocalTensor<float>& src0, const LocalTensor<float>& src1,
        const int64_t curRowsNum,
        void (*func)(
            const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, uint8_t,
            const BinaryRepeatParams&))
    {
        BinaryRepeatParams paramsOne;
        paramsOne.dstRepStride = 0;
        paramsOne.src0RepStride = 0;
        paramsOne.src1RepStride = 0;
        paramsOne.dstBlkStride = 1;
        paramsOne.src0BlkStride = 1;
        paramsOne.src1BlkStride = 1;

        int64_t formerColLoops = cAlign / FA_COMMON_B32_REPEAT_SIZE;
        int64_t remainderCol = cAlign % FA_COMMON_B32_REPEAT_SIZE;

        for (int64_t i = 0; i < curRowsNum; i++) {
            int64_t rowOffset = i * cAlign;

            for (int64_t j = 0; j < formerColLoops; j++) {
                int64_t colOffset = j * FA_COMMON_B32_REPEAT_SIZE;
                func(
                    dst[rowOffset + colOffset], src0[rowOffset + colOffset], src1[colOffset], FA_COMMON_B32_REPEAT_SIZE,
                    1, paramsOne);
            }

            if (remainderCol != 0) {
                int64_t colOffset = formerColLoops * FA_COMMON_B32_REPEAT_SIZE;
                func(
                    dst[rowOffset + colOffset], src0[rowOffset + colOffset], src1[colOffset], remainderCol, 1,
                    paramsOne);
            }
        }
    }

    __aicore__ inline void BinElemWithInlinedNLastBrcFP32(
        const LocalTensor<float>& dst, const LocalTensor<float>& src0, const LocalTensor<float>& src1,
        const int64_t curRowsNum,
        void (*func)(
            const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, uint8_t,
            const BinaryRepeatParams&))
    {
        if (unlikely(cAlign / FA_COMMON_CONSTANT_EIGHT > 255)) {
            BinElemNLastBrcLargeStride(dst, src0, src1, curRowsNum, func);
        } else {
            int64_t formerColLoops = cAlign / FA_COMMON_B32_REPEAT_SIZE;
            int64_t remainderCol = cAlign - formerColLoops * FA_COMMON_B32_REPEAT_SIZE;
            int64_t repeatLoops = curRowsNum / FA_COMMON_MAX_REPEAT;
            int64_t remainderRepeat = curRowsNum - repeatLoops * FA_COMMON_MAX_REPEAT;

            BinaryRepeatParams intriParams;
            intriParams.dstBlkStride = 1;
            intriParams.src0BlkStride = 1;
            intriParams.src1BlkStride = 1;
            intriParams.dstRepStride = cAlign / FA_COMMON_CONSTANT_EIGHT;
            intriParams.src0RepStride = cAlign / FA_COMMON_CONSTANT_EIGHT;
            intriParams.src1RepStride = 0;

            for (int64_t i = 0; i < repeatLoops; i++) {
                int64_t repeatOffset = i * FA_COMMON_MAX_REPEAT * cAlign;
                for (int64_t j = 0; j < formerColLoops; j++) {
                    int64_t colOffset = j * FA_COMMON_B32_REPEAT_SIZE;
                    func(
                        dst[repeatOffset + colOffset], src0[repeatOffset + colOffset], src1[colOffset],
                        FA_COMMON_B32_REPEAT_SIZE, FA_COMMON_MAX_REPEAT, intriParams);
                }
                if (likely(remainderCol != 0)) {
                    int64_t colOffset = formerColLoops * FA_COMMON_B32_REPEAT_SIZE;
                    func(
                        dst[repeatOffset + colOffset], src0[repeatOffset + colOffset], src1[colOffset], remainderCol,
                        FA_COMMON_MAX_REPEAT, intriParams);
                }
            }

            if (likely(remainderRepeat != 0)) {
                int64_t repeatOffset = repeatLoops * FA_COMMON_MAX_REPEAT * cAlign;
                for (int64_t j = 0; j < formerColLoops; j++) {
                    int64_t colOffset = j * FA_COMMON_B32_REPEAT_SIZE;
                    func(
                        dst[repeatOffset + colOffset], src0[repeatOffset + colOffset], src1[colOffset],
                        FA_COMMON_B32_REPEAT_SIZE, remainderRepeat, intriParams);
                }
                if (likely(remainderCol != 0)) {
                    int64_t colOffset = formerColLoops * FA_COMMON_B32_REPEAT_SIZE;
                    func(
                        dst[repeatOffset + colOffset], src0[repeatOffset + colOffset], src1[colOffset], remainderCol,
                        remainderRepeat, intriParams);
                }
            }
        }
    }

    __aicore__ inline void LastBrcFP32LargeStride(
        const LocalTensor<float>& output, const LocalTensor<float>& input0, const LocalTensor<float>& input1,
        const int64_t curRowsNum,
        void (*func)(
            const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, uint8_t,
            const BinaryRepeatParams&))
    {
        BinaryRepeatParams paramsOneRow;
        paramsOneRow.dstBlkStride = 1;
        paramsOneRow.src0BlkStride = 1;
        paramsOneRow.src1BlkStride = 0;
        paramsOneRow.dstRepStride = 0;
        paramsOneRow.src0RepStride = 0;
        paramsOneRow.src1RepStride = 0;

        int64_t colMain = cAlign / FA_COMMON_B32_REPEAT_SIZE;
        int64_t colRemain = cAlign % FA_COMMON_B32_REPEAT_SIZE;

        for (int64_t i = 0; i < curRowsNum; i++) {
            int64_t src1Offset = i * 8;
            int64_t rowOffset = i * cAlign;

            for (int64_t j = 0; j < colMain; j++) {
                int64_t colOffset = j * FA_COMMON_B32_REPEAT_SIZE;
                func(
                    output[rowOffset + colOffset], input0[rowOffset + colOffset], input1[src1Offset],
                    FA_COMMON_B32_REPEAT_SIZE, 1, paramsOneRow);
            }
            if (colRemain != 0) {
                int64_t colOffset = colMain * FA_COMMON_B32_REPEAT_SIZE;
                //  printf("before row: %d, result: %x, value: %x\n", i, input0.GetValue(rowOffset + colOffset),
                //  input1.GetValue(src1Offset));
                func(
                    output[rowOffset + colOffset], input0[rowOffset + colOffset], input1[src1Offset], colRemain, 1,
                    paramsOneRow);
                // printf("row: %d, result: %x, value: %x\n", i, input0.GetValue(rowOffset + colOffset),
                // input1.GetValue(src1Offset));
            }
        }
    }

    __aicore__ inline void BinElemWithInlinedLastBrcFP32(
        const LocalTensor<float>& output, const LocalTensor<float>& input0, const LocalTensor<float>& input1,
        const int64_t rows,
        void (*func)(
            const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, uint8_t,
            const BinaryRepeatParams&))
    {
        int64_t rowMain = rows / FA_COMMON_MAX_REPEAT;
        int64_t rowRemain = rows - rowMain * FA_COMMON_MAX_REPEAT;
        int64_t colMain = cAlign / FA_COMMON_B32_REPEAT_SIZE;
        int64_t colRemain = cAlign - colMain * FA_COMMON_B32_REPEAT_SIZE;

        if (true) {
            LastBrcFP32LargeStride(output, input0, input1, rows, func);
        } else {
            BinaryRepeatParams params;
            params.src0BlkStride = 1;
            params.src1BlkStride = 0;
            params.dstBlkStride = 1;
            params.src0RepStride = cAlign / FA_COMMON_CONSTANT_EIGHT;
            params.src1RepStride = 1;
            params.dstRepStride = cAlign / FA_COMMON_CONSTANT_EIGHT;

            for (int64_t i = 0; i < rowMain; i++) {
                int64_t repeatOffset = i * FA_COMMON_MAX_REPEAT * cAlign;
                for (int64_t j = 0; j < colMain; j++) {
                    int64_t colOffset = j * FA_COMMON_B32_REPEAT_SIZE;
                    func(
                        output[repeatOffset + colOffset], input0[repeatOffset + colOffset],
                        input1[i * FA_COMMON_MAX_REPEAT * FA_COMMON_B32_BLOCK_SIZE], FA_COMMON_B32_REPEAT_SIZE,
                        FA_COMMON_MAX_REPEAT, params);
                }
                if (likely(colRemain != 0)) {
                    int64_t colOffset = colMain * FA_COMMON_B32_REPEAT_SIZE;
                    func(
                        output[repeatOffset + colOffset], input0[repeatOffset + colOffset],
                        input1[i * FA_COMMON_MAX_REPEAT * FA_COMMON_B32_BLOCK_SIZE], colRemain, FA_COMMON_MAX_REPEAT,
                        params);
                }
            }

            if (likely(rowRemain != 0)) {
                int64_t repeatOffset = rowMain * FA_COMMON_MAX_REPEAT * cAlign;
                for (int64_t j = 0; j < colMain; j++) {
                    int64_t colOffset = j * FA_COMMON_B32_REPEAT_SIZE;
                    func(
                        output[repeatOffset + colOffset], input0[repeatOffset + colOffset],
                        input1[rowMain * FA_COMMON_MAX_REPEAT * FA_COMMON_B32_BLOCK_SIZE], FA_COMMON_B32_REPEAT_SIZE,
                        rowRemain, params);
                }
                if (likely(colRemain != 0)) {
                    int64_t colOffset = colMain * FA_COMMON_B32_REPEAT_SIZE;
                    func(
                        output[repeatOffset + colOffset], input0[repeatOffset + colOffset],
                        input1[rowMain * FA_COMMON_MAX_REPEAT * FA_COMMON_B32_BLOCK_SIZE], colRemain, rowRemain,
                        params);
                }
            }
        }
    }

    __aicore__ inline void NlastReduceSumLargeStride(
        const LocalTensor<float>& dst, const LocalTensor<float>& src, const int64_t curRowsNum)
    {
        BinaryRepeatParams paramsOne;
        paramsOne.dstBlkStride = 1;
        paramsOne.src0BlkStride = 1;
        paramsOne.src1BlkStride = 1;
        paramsOne.dstRepStride = 0;
        paramsOne.src0RepStride = 0;
        paramsOne.src1RepStride = 0;

        int64_t formerColLoops = cAlign / FA_COMMON_B32_REPEAT_SIZE;
        int64_t remainderCol = cAlign % FA_COMMON_B32_REPEAT_SIZE;

        for (int64_t i = 0; i < curRowsNum; i++) {
            int64_t srcRowOffset = i * cAlign;

            for (int64_t j = 0; j < formerColLoops; j++) {
                int64_t colOffset = j * FA_COMMON_B32_REPEAT_SIZE;
                Add(dst[colOffset], src[srcRowOffset + colOffset], dst[colOffset], FA_COMMON_B32_REPEAT_SIZE, 1,
                    paramsOne);
                // if (GetBlockIdx() == 0) printf("row: %d, result: %x, value: %x\n", i, dst.GetValue(0),
                // src.GetValue(srcRowOffset));
            }

            if (remainderCol != 0) {
                int64_t colOffset = formerColLoops * FA_COMMON_B32_REPEAT_SIZE;
                Add(dst[colOffset], src[srcRowOffset + colOffset], dst[colOffset], remainderCol, 1, paramsOne);
                // if (GetBlockIdx() == 0) printf("row: %d, result: %x, value: %x\n", i, dst.GetValue(0),
                // src.GetValue(srcRowOffset));
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void NlastReduceSum(
        const LocalTensor<float>& dst, const LocalTensor<float>& src, const int64_t curRowsNum)
    {
        if (true) {
            NlastReduceSumLargeStride(dst, src, curRowsNum);
        } else {
            int64_t formerColLoops = cAlign / FA_COMMON_B32_REPEAT_SIZE;
            int64_t remainderCol = cAlign - formerColLoops * FA_COMMON_B32_REPEAT_SIZE;
            int64_t repeatLoops = curRowsNum / FA_COMMON_MAX_REPEAT;
            int64_t remainderRepeat = curRowsNum - repeatLoops * FA_COMMON_MAX_REPEAT;

            BinaryRepeatParams intriParams;
            intriParams.dstBlkStride = 1;
            intriParams.src0BlkStride = 1;
            intriParams.src1BlkStride = 1;
            intriParams.dstRepStride = 0;
            intriParams.src0RepStride = cAlign / FA_COMMON_CONSTANT_EIGHT;
            intriParams.src1RepStride = 0;

            for (int64_t i = 0; i < repeatLoops; i++) {
                int64_t repeatOffset = i * FA_COMMON_MAX_REPEAT * cAlign;
                for (int64_t j = 0; j < formerColLoops; j++) {
                    int64_t colOffset = j * FA_COMMON_B32_REPEAT_SIZE;
                    Add(dst[colOffset], src[repeatOffset + colOffset], dst[colOffset], FA_COMMON_B32_REPEAT_SIZE,
                        FA_COMMON_MAX_REPEAT, intriParams);
                }
                if (likely(remainderCol != 0)) {
                    int64_t colOffset = formerColLoops * FA_COMMON_B32_REPEAT_SIZE;
                    Add(dst[colOffset], src[repeatOffset + colOffset], dst[colOffset], remainderCol,
                        FA_COMMON_MAX_REPEAT, intriParams);
                }
                PipeBarrier<PIPE_V>();
            }

            if (likely(remainderRepeat != 0)) {
                int64_t repeatOffset = repeatLoops * FA_COMMON_MAX_REPEAT * cAlign;
                for (int64_t j = 0; j < formerColLoops; j++) {
                    int64_t colOffset = j * FA_COMMON_B32_REPEAT_SIZE;
                    Add(dst[colOffset], src[repeatOffset + colOffset], dst[colOffset], FA_COMMON_B32_REPEAT_SIZE,
                        remainderRepeat, intriParams);
                }
                if (likely(remainderCol != 0)) {
                    int64_t colOffset = formerColLoops * FA_COMMON_B32_REPEAT_SIZE;
                    Add(dst[colOffset], src[repeatOffset + colOffset], dst[colOffset], remainderCol, remainderRepeat,
                        intriParams);
                }
            }
        }
    }

    __aicore__ inline void LastReduceSumLargeStride(
        const LocalTensor<float>& tmp, const LocalTensor<float>& src, const int64_t curRowsNum, const int64_t curColNum)
    {
        BinaryRepeatParams intriParamsOne;
        intriParamsOne.dstRepStride = 0;
        intriParamsOne.src0RepStride = 0;
        intriParamsOne.src1RepStride = 0;
        intriParamsOne.dstBlkStride = 1;
        intriParamsOne.src0BlkStride = 1;
        intriParamsOne.src1BlkStride = 1;

        int64_t formerColLoops = curColNum / FA_COMMON_B32_REPEAT_SIZE;
        int64_t remainderCol = curColNum % FA_COMMON_B32_REPEAT_SIZE;

        for (int64_t i = 0; i < curRowsNum; i++) {
            int64_t srcOffset = i * curColNum;
            int64_t tmpOffset = i * FA_COMMON_CONSTANT_EIGHT * 8;

            for (int64_t j = 1; j < formerColLoops; j++) {
                int64_t colOffset = j * FA_COMMON_B32_REPEAT_SIZE;
                Add(tmp[tmpOffset], tmp[tmpOffset], src[srcOffset + colOffset], FA_COMMON_B32_REPEAT_SIZE, 1,
                    intriParamsOne);
            }

            if (likely(remainderCol != 0)) {
                int64_t colOffset = formerColLoops * FA_COMMON_B32_REPEAT_SIZE;
                Add(tmp[tmpOffset], tmp[tmpOffset], src[srcOffset + colOffset], remainderCol, 1, intriParamsOne);
            }
        }
    }

    __aicore__ inline void LastReduceSum(
        const LocalTensor<float>& dst, const LocalTensor<float>& src, const LocalTensor<float>& tmp,
        const int64_t curRowsNum, const int64_t curColNum)
    {
        if (curColNum <= FA_COMMON_B32_REPEAT_SIZE) {
            int64_t repLoops = curRowsNum / FA_COMMON_VC_MAX_REPEAT;
            int64_t remainderRepeat = curRowsNum - repLoops * FA_COMMON_VC_MAX_REPEAT;

            for (int64_t i = 0; i < repLoops; i++) {
                WholeReduceSum(
                    dst[i * FA_COMMON_VC_MAX_REPEAT], src[i * FA_COMMON_VC_MAX_REPEAT * curColNum], curColNum,
                    FA_COMMON_VC_MAX_REPEAT, 1, 1, curColNum / FA_COMMON_CONSTANT_EIGHT);
            }

            if (likely(remainderRepeat != 0)) {
                WholeReduceSum(
                    dst[repLoops * FA_COMMON_VC_MAX_REPEAT], src[repLoops * FA_COMMON_VC_MAX_REPEAT * curColNum],
                    curColNum, remainderRepeat, 1, 1, curColNum / FA_COMMON_CONSTANT_EIGHT);
            }
        } else {
            DataCopyParams copyIntriParams;
            copyIntriParams.blockCount = curRowsNum;
            copyIntriParams.blockLen = FA_COMMON_CONSTANT_EIGHT;
            copyIntriParams.dstStride = 0;
            copyIntriParams.srcStride = curColNum / FA_COMMON_CONSTANT_EIGHT - FA_COMMON_CONSTANT_EIGHT;

            DataCopy(tmp, src, copyIntriParams);
            PipeBarrier<PIPE_V>();

            int64_t formerColLoops = curColNum / FA_COMMON_B32_REPEAT_SIZE;
            int64_t remainderCol = curColNum - formerColLoops * FA_COMMON_B32_REPEAT_SIZE;
            if (curColNum / FA_COMMON_CONSTANT_EIGHT > 255) {
                LastReduceSumLargeStride(tmp, src, curRowsNum, curColNum);
            } else {
                BinaryRepeatParams computeParams;
                computeParams.dstBlkStride = 1;
                computeParams.src0BlkStride = 1;
                computeParams.src1BlkStride = 1;
                computeParams.dstRepStride = FA_COMMON_CONSTANT_EIGHT;
                computeParams.src0RepStride = FA_COMMON_CONSTANT_EIGHT;
                computeParams.src1RepStride = curColNum / FA_COMMON_CONSTANT_EIGHT;

                for (int64_t i = 1; i < formerColLoops; i++) {
                    Add(tmp, tmp, src[i * FA_COMMON_B32_REPEAT_SIZE], FA_COMMON_B32_REPEAT_SIZE, curRowsNum,
                        computeParams);
                    PipeBarrier<PIPE_V>();
                }
                if (likely(remainderCol != 0)) {
                    Add(tmp, tmp, src[formerColLoops * FA_COMMON_B32_REPEAT_SIZE], remainderCol, curRowsNum,
                        computeParams);
                }
            }
            PipeBarrier<PIPE_V>();

            WholeReduceSum(dst, tmp, FA_COMMON_B32_REPEAT_SIZE, curRowsNum, 1, 1, FA_COMMON_CONSTANT_EIGHT);
        }
    }

private:
    TPipe pipe;
    constexpr static uint16_t SYNC_AIV_ONLY_ALL = 14;
    constexpr static int64_t WORKSPACE_NUM = 1;
    int64_t nLength;
    int64_t cLength;
    int64_t cAlign;
    int64_t blockNum;
    int64_t ubFormer;
    int64_t ubLoop;
    int64_t ubTail;
    int64_t wholeBufferElemNums;
    float momentum;
    float countsSumScalar;
    float eps;
    float unbiasCountsSum;
    int64_t blockNStart;
    int64_t curNLength;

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
    LocalTensor<float> buffer3_;
    LocalTensor<float> buffer4_;
    LocalTensor<float> buffer5_;

    TQue<QuePosition::VECIN, 1> queue0_;
    TQue<QuePosition::VECIN, 1> queue1_;
    TQue<QuePosition::VECIN, 1> queue2_;
    TQue<QuePosition::VECOUT, 1> queue3_;
    TQue<QuePosition::VECOUT, 1> queue4_;
    TBuf<> tmpTensor0_;
};
} // namespace SyncBatchNormGatherStatsFused
#endif // SYNC_BATCH_NORM_GATHER_STATS_FUSED_COMMON_H