/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file without the compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_FUSED_COMMON_H
#define SYNC_BATCH_NORM_GATHER_STATS_FUSED_COMMON_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace SyncBatchNormGatherStatsFused {
using namespace AscendC;

constexpr int32_t COMMON_B32_BLOCK_SIZE = 8;
constexpr int32_t COMMON_B16_BLOCK_SIZE = 16;
constexpr int32_t COMMON_B32_REPEAT_SIZE = 64;
constexpr int32_t COMMON_CONSTANT_EIGHT = 8;
constexpr int32_t COMMON_MAX_REPEAT = 255;
constexpr int32_t COMMON_VC_MAX_REPEAT = 248;

template <typename T>
class SyncBatchNormGatherStatsFusedCommon {
public:
    __aicore__ inline SyncBatchNormGatherStatsFusedCommon(){};

    __aicore__ inline void Init(
        GM_ADDR mean, GM_ADDR invstd, GM_ADDR counts, GM_ADDR runningVar, GM_ADDR countsSum, GM_ADDR meanAllOut,
        GM_ADDR invstdAllOut, GM_ADDR runningVarOut, GM_ADDR workspace,
        const SyncBatchNormGatherStatsFusedTilingDataCommon* tilingData, TPipe& pipeIn)
    {
        pipe = pipeIn;
        nLength = tilingData->nLength;
        cLength = tilingData->cLength;
        blockNum = tilingData->blockNum;
        momentum = tilingData->momentum;
        eps = tilingData->eps;
        cAlign = (GetBlockIdx() == blockNum - 1) ? tilingData->cTailAlignM_ : tilingData->cFormerAlignM_;
        cAlignM = (GetBlockIdx() == blockNum - 1) ? tilingData->cTailAlignM_ : tilingData->cFormerAlignM_;
        curCLength = (GetBlockIdx() == blockNum - 1) ? tilingData->blockTail : tilingData->blockFormer;
        wholeBufferElemNums = tilingData->wholeBufferElemNums;

        if (GetBlockIdx() < tilingData->blockNum) {
            blockCStart = GetBlockIdx() * tilingData->blockFormer;
            ubFormer = tilingData->ubFormer;
            ubLoop = tilingData->ubLoop;
            ubTail = tilingData->ubTail;

            meanGm.SetGlobalBuffer((__gm__ T*)mean, nLength * cLength);
            invstdGm.SetGlobalBuffer((__gm__ T*)invstd, nLength * cLength);
            countsGm.SetGlobalBuffer((__gm__ float*)counts, nLength);
            runningVarGm.SetGlobalBuffer((__gm__ T*)runningVar, cLength);
            countsSumGm.SetGlobalBuffer((__gm__ float*)countsSum, 1);
            meanAllOutGm.SetGlobalBuffer((__gm__ T*)meanAllOut, cLength);
            invstdAllOutGm.SetGlobalBuffer((__gm__ T*)invstdAllOut, cLength);
            runningVarOutGm.SetGlobalBuffer((__gm__ T*)runningVarOut, cLength);

            ////大小待确定，数量待确定

            pipe.InitBuffer(queue0_, 1, tilingData->wholeBufferByteSize);
            pipe.InitBuffer(queue1_, 1, tilingData->wholeBufferByteSize);
            pipe.InitBuffer(queue2_, 1, tilingData->nBufferByteSize);
            pipe.InitBuffer(queue3_, 1, tilingData->cBufferByteSize);
            pipe.InitBuffer(queue4_, 1, tilingData->cBufferByteSize);
            pipe.InitBuffer(queue5_, 1, tilingData->cBufferByteSize);
            pipe.InitBuffer(tmpTensor0_, tilingData->nBrcbBufferByteSize); // 用于[N, C] * [N]
            countsSumScalar = static_cast<float>(countsSumGm.GetValue(0));
            unbiasCountsSum = static_cast<float>(countsSumGm.GetValue(0)) - 1.0f;
            // printf("countSum: %x\n", countsSumScalar);
            // printf(
            //     "countsSum: %f, ubFormer: %d, ubTail: %d, nLength: %d, cLength: %d\n", countsSumScalar, ubFormer,
            //     ubTail, nLength, cLength);

            CrossCoreSetFlag<0x0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL);
        } else {
            CrossCoreSetFlag<0x0, PIPE_MTE3>(SYNC_AIV_ONLY_ALL);
        }
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() < blockNum) {
            buffer3_ = queue3_.AllocTensor<float>();
            Duplicate(buffer3_, static_cast<float>(0.0), cAlign);
            buffer4_ = queue4_.AllocTensor<float>();
            Duplicate(buffer4_, static_cast<float>(0.0), cAlign);
            buffer5_ = queue5_.AllocTensor<float>();
            Duplicate(buffer5_, static_cast<float>(0.0), cAlign);
            buffer6_ = tmpTensor0_.Get<float>();

            for (int64_t ubIdx = 0; ubIdx < ubLoop; ubIdx++) {
                int64_t curRowNum = ubIdx == ubLoop - 1 ? ubTail : ubFormer;
                ComputeGlobalMean(ubIdx, curRowNum);
            }

            for (int64_t ubIdx = 0; ubIdx < ubLoop; ubIdx++) {
                int64_t curRowNum = ubIdx == ubLoop - 1 ? ubTail : ubFormer;
                ComputeGlobalVar(ubIdx, curRowNum);
            }
            ComputeGlobalInvstdWithRunningVar();
            ResultCoyOut();
            CrossCoreWaitFlag(SYNC_AIV_ONLY_ALL);
        } else {
            CrossCoreWaitFlag(SYNC_AIV_ONLY_ALL);
        }
    }

    __aicore__ inline void CopyMean(const int64_t ubIdx, const int64_t curRowNum)
    {
        buffer0_ = queue0_.AllocTensor<float>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams intriParams;
        intriParams.blockCount = curRowNum;
        intriParams.srcStride = (cLength - curCLength) * sizeof(T);
        intriParams.dstStride = 0;

        if (likely(cAlign == curCLength)) {
            intriParams.blockLen = cAlign * sizeof(T);
        } else {
            intriParams.blockLen = curCLength * sizeof(T);
            padParams.isPad = true;
            padParams.rightPadding = cAlignM - curCLength; // 默认十六对齐
        }
        int64_t offset = blockCStart + ubIdx * ubFormer * cLength;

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
        intriParams.blockCount = curRowNum;
        intriParams.srcStride = (cLength - curCLength) * sizeof(T);
        intriParams.dstStride = 0;

        if (likely(cAlign == curCLength)) {
            intriParams.blockLen = cAlign * sizeof(T);
        } else {
            intriParams.blockLen = curCLength * sizeof(T);
            padParams.isPad = true;
            padParams.rightPadding = cAlignM - curCLength; // 默认十六对齐
        }
        int64_t offset = blockCStart + ubIdx * ubFormer * cLength;
        if constexpr (IsSameType<T, float>::value) {
            DataCopyPad(buffer1_.ReinterpretCast<T>(), invstdGm[offset], intriParams, padParams);
        } else {
            DataCopyPad(buffer1_.ReinterpretCast<T>()[wholeBufferElemNums], invstdGm[offset], intriParams, padParams);
        }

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

        DataCopyPad(buffer2_, countsGm[ubIdx * ubFormer], intriParams, padParams);

        queue2_.EnQue(buffer2_);
        buffer2_ = queue2_.DeQue<float>();
    }

    __aicore__ inline void ComputeGlobalMean(const int64_t ubIdx, const int64_t curRowNum)
    {
        CopyMean(ubIdx, curRowNum);
        // if (nLength == 1) {
        //     NlastReduceSum(buffer3_, buffer0_, curRowNum);
        //     queue0_.FreeTensor(buffer0_);
        // } else {
        CopyCount(ubIdx, curRowNum);
        BlockBroadcast<float>(buffer6_, buffer2_, curRowNum);
        PipeBarrier<PIPE_V>();

        // if (ubIdx * ubFormer <= 1574 && (ubIdx * ubFormer + curRowNum) >= 1574) {
        //     int64_t index = ubIdx * ubFormer + curRowNum - 1574;
        //     // DumpTensor(buffer0_, 2222, 1);
        //         printf("   value: %x\n", buffer0_.GetValue(index * cAlign));}
        // for (int64_t i = 0; i < curRowNum; ++i)
        //     printf("   index: %d, value1: %x\n",i,  buffer0_.GetValue(i * cAlign));

        BinElemWithInlinedLastBrcFP32(buffer0_, buffer0_, buffer6_, curRowNum, Mul);
        PipeBarrier<PIPE_V>();

        // if (ubIdx * ubFormer <= 1574 && (ubIdx * ubFormer + curRowNum) >= 1574) {
        //     int64_t index = ubIdx * ubFormer + curRowNum - 1574;
        // for (int64_t i = 0; i < curRowNum; ++i)
            // printf("   index: %d, value2: %x, count: %x\n", i, buffer0_.GetValue(i * cAlign), buffer6_.GetValue(i * 8));
        // }

        buffer1_ = queue1_.AllocTensor<float>();
        Duplicate(buffer1_, countsSumScalar, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        // if (ubIdx * ubFormer <= 1574 && (ubIdx * ubFormer + curRowNum) >= 1574) {
        //     int64_t index = ubIdx * ubFormer + curRowNum - 1574;
        //         printf("   value: %x\n", buffer1_.GetValue(index * cAlign));
        // }

        Div(buffer0_, buffer0_, buffer1_, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        // for (int64_t i = 0; i < curRowNum; ++i)
        //     printf("   index: %d, value3: %x, countsum: %x\n",i,  buffer0_.GetValue(i * cAlign), buffer1_.GetValue(i
        //     * cAlign));

        // if (ubIdx * ubFormer <= 1574 && (ubIdx * ubFormer + curRowNum) >= 1574) {
        //     int64_t index = ubIdx * ubFormer + curRowNum - 1574;
        //     // for (int64_t i = 0; i < curRowNum; ++i)
        //         printf("   value: %x\n", buffer0_.GetValue(index * cAlign));
        // }
        NlastReduceSum(buffer3_, buffer0_, curRowNum);
        // if (ubIdx * ubFormer <= 1574 && (ubIdx * ubFormer + curRowNum) >= 1574) {
        // printf("   value: %x\n", buffer3_.GetValue(0));
        // }
        PipeBarrier<PIPE_V>();
        queue0_.FreeTensor(buffer0_);
        queue1_.FreeTensor(buffer1_);
        queue2_.FreeTensor(buffer2_);
        // }
    }

    __aicore__ inline void ComputeGlobalVar(const int64_t ubIdx, const int64_t curRowNum)
    {
        CopyCount(ubIdx, curRowNum);
        CopyInvstd(ubIdx, curRowNum);

        buffer0_ = queue0_.AllocTensor<float>();
        Duplicate(buffer0_, static_cast<float>(1.0), curRowNum * cAlign);
        PipeBarrier<PIPE_V>();

        Div(buffer1_, buffer0_, buffer1_, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        

        queue0_.FreeTensor(buffer0_);
        CopyMean(ubIdx, curRowNum);

        Mul(buffer1_, buffer1_, buffer1_, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
       

        Adds(buffer1_, buffer1_, -eps, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        

        BinElemWithInlinedNLastBrcFP32(buffer0_, buffer0_, buffer3_, curRowNum, Sub);
        PipeBarrier<PIPE_V>();

        Mul(buffer0_, buffer0_, buffer0_, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        
        Add(buffer0_, buffer0_, buffer1_, curRowNum * cAlign);
        PipeBarrier<PIPE_V>();
        

        BlockBroadcast<float>(buffer6_, buffer2_, curRowNum);
        PipeBarrier<PIPE_V>();

        BinElemWithInlinedLastBrcFP32(
            buffer0_, buffer0_, buffer6_, curRowNum, Mul); //((1/invstd^2 - eps) + (mean - meanAll)^2) * counts
        PipeBarrier<PIPE_V>();

        // if(GetBlockIdx() == 4) {DumpTensor(buffer0_, 8, 1); printf("   value: %x\n", buffer0_.GetValue(0));}

        NlastReduceSum(buffer4_, buffer0_, curRowNum);
        PipeBarrier<PIPE_V>();
        // if(GetBlockIdx() == 4) {DumpTensor(buffer4_, 9, 1); printf("   value: %x\n", buffer4_.GetValue(0));}
        queue0_.FreeTensor(buffer0_);
        queue1_.FreeTensor(buffer1_);
        queue2_.FreeTensor(buffer2_);
    }

    __aicore__ inline void CopyRunningVar()

    {
        // printf("start copy runningvar");
        buffer0_ = queue0_.AllocTensor<float>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams intriParams;
        intriParams.blockCount = 1;
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;

        if (likely(cAlignM == curCLength)) {
            intriParams.blockLen = cAlign * sizeof(T);
        } else {
            intriParams.blockLen = curCLength * sizeof(T);
            padParams.isPad = true;
            padParams.rightPadding = cAlignM - curCLength; // 默认十六对齐
        }

        if constexpr (IsSameType<T, float>::value) {
            DataCopyPad(buffer0_.ReinterpretCast<T>(), runningVarGm[blockCStart], intriParams, padParams);
        } else {
            DataCopyPad(buffer0_.ReinterpretCast<T>()[cAlignM], runningVarGm[blockCStart], intriParams, padParams);
        }

        queue0_.EnQue(buffer0_);
        buffer0_ = queue0_.DeQue<float>();
        if constexpr (!IsSameType<T, float>::value) {
            Cast(buffer0_, buffer0_.ReinterpretCast<T>()[cAlignM], RoundMode::CAST_NONE, cAlign);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ComputeGlobalInvstdWithRunningVar()
    {
        CopyRunningVar();

        Muls(buffer0_, buffer0_, 1.0f - momentum, cAlign);
        PipeBarrier<PIPE_V>();

        buffer1_ = queue1_.AllocTensor<float>();
        Duplicate(buffer1_, unbiasCountsSum, cAlign);
        PipeBarrier<PIPE_V>();

        Div(buffer5_, buffer4_, buffer1_, cAlign);
        PipeBarrier<PIPE_V>();

        Muls(buffer5_, buffer5_, momentum, cAlign);
        PipeBarrier<PIPE_V>();

        Add(buffer5_, buffer5_, buffer0_, cAlign); // runningVarOut
        PipeBarrier<PIPE_V>();
        // DumpTensor(buffer5_, 1010, 8);

        Duplicate(buffer0_, countsSumScalar, cAlign);
        PipeBarrier<PIPE_V>();

        Div(buffer4_, buffer4_, buffer0_, cAlign);
        PipeBarrier<PIPE_V>();

        // if(GetBlockIdx() == 4) {DumpTensor(buffer4_, 10, 1); printf("   value: %x\n", buffer4_.GetValue(0));}

        Adds(buffer4_, buffer4_, eps, cAlign);
        PipeBarrier<PIPE_V>();
        // if(GetBlockIdx() == 4) {DumpTensor(buffer4_, 11, 1); printf("   value: %x\n", buffer4_.GetValue(0));}

        Sqrt(buffer4_, buffer4_, cAlign); // invastdAll
        PipeBarrier<PIPE_V>();
        // if(GetBlockIdx() == 4) {DumpTensor(buffer4_, 12, 1); printf("   value: %x\n", buffer4_.GetValue(0));}

        Duplicate(buffer0_, static_cast<float>(1.0), cAlign);
        PipeBarrier<PIPE_V>();

        Div(buffer4_, buffer0_, buffer4_, cAlign);
        PipeBarrier<PIPE_V>();
        // if(GetBlockIdx() == 4) {DumpTensor(buffer4_, 13, 1); printf("   value: %x\n", buffer4_.GetValue(0));}

        queue0_.FreeTensor(buffer0_);
        queue1_.FreeTensor(buffer1_);
    }

    __aicore__ inline void ResultCoyOut() // 补齐Cast
    {
        if constexpr (!IsSameType<T, float>::value) {
            Cast(buffer3_.ReinterpretCast<T>(), buffer3_, RoundMode::CAST_RINT, cAlign);
            PipeBarrier<PIPE_V>();
            // DumpTensor(buffer4_, 555, 8);
            Cast(buffer4_.ReinterpretCast<T>(), buffer4_, RoundMode::CAST_RINT, cAlign);
            // DumpTensor(buffer4_.ReinterpretCast<T>(), 666, 8);
            PipeBarrier<PIPE_V>();
            Cast(buffer5_.ReinterpretCast<T>(), buffer5_, RoundMode::CAST_RINT, cAlign);
            PipeBarrier<PIPE_V>();
        }
        event_t event0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(event0);
        WaitFlag<HardEvent::V_MTE3>(event0);

        DataCopyExtParams intriParams;
        intriParams.blockCount = 1;
        intriParams.blockLen = curCLength * sizeof(T);
        intriParams.srcStride = 0;
        intriParams.dstStride = 0;
        TEventID eventID = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
        SetFlag<HardEvent::V_MTE3>(eventID);
        WaitFlag<HardEvent::V_MTE3>(eventID);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(eventID);

        DataCopyPad(meanAllOutGm[blockCStart], buffer3_.ReinterpretCast<T>(), intriParams);
        DataCopyPad(invstdAllOutGm[blockCStart], buffer4_.ReinterpretCast<T>(), intriParams);
        DataCopyPad(runningVarOutGm[blockCStart], buffer5_.ReinterpretCast<T>(), intriParams);
        queue3_.FreeTensor(buffer3_);
        queue4_.FreeTensor(buffer4_);
        queue4_.FreeTensor(buffer5_);
    }

    template <typename dType>
    __aicore__ inline void BlockBroadcast(
        const LocalTensor<dType>& dst, const LocalTensor<dType>& src, const int64_t curRowsNum)
    {
        constexpr int64_t MAX_REPEAT = 255;
        constexpr int64_t BLOCK_SIZE = COMMON_CONSTANT_EIGHT; // 通常是8

        int64_t totalBlocks = (curRowsNum + BLOCK_SIZE - 1) / BLOCK_SIZE ;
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

        int64_t formerColLoops = cAlign / COMMON_B32_REPEAT_SIZE;
        int64_t remainderCol = cAlign % COMMON_B32_REPEAT_SIZE;

        for (int64_t i = 0; i < curRowsNum; i++) {
            int64_t rowOffset = i * cAlign;

            for (int64_t j = 0; j < formerColLoops; j++) {
                int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                func(
                    dst[rowOffset + colOffset], src0[rowOffset + colOffset], src1[colOffset], COMMON_B32_REPEAT_SIZE, 1,
                    paramsOne);
            }

            if (remainderCol != 0) {
                int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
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
        if (unlikely(cAlign / COMMON_CONSTANT_EIGHT > 255)) {
            BinElemNLastBrcLargeStride(dst, src0, src1, curRowsNum, func);
        } else {
            int64_t formerColLoops = cAlign / COMMON_B32_REPEAT_SIZE;
            int64_t remainderCol = cAlign - formerColLoops * COMMON_B32_REPEAT_SIZE;
            int64_t repeatLoops = curRowsNum / COMMON_MAX_REPEAT;
            int64_t remainderRepeat = curRowsNum - repeatLoops * COMMON_MAX_REPEAT;

            BinaryRepeatParams intriParams;
            intriParams.dstBlkStride = 1;
            intriParams.src0BlkStride = 1;
            intriParams.src1BlkStride = 1;
            intriParams.dstRepStride = cAlign / COMMON_CONSTANT_EIGHT;
            intriParams.src0RepStride = cAlign / COMMON_CONSTANT_EIGHT;
            intriParams.src1RepStride = 0;

            for (int64_t i = 0; i < repeatLoops; i++) {
                int64_t repeatOffset = i * COMMON_MAX_REPEAT * cAlign;
                for (int64_t j = 0; j < formerColLoops; j++) {
                    int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                    func(
                        dst[repeatOffset + colOffset], src0[repeatOffset + colOffset], src1[colOffset],
                        COMMON_B32_REPEAT_SIZE, COMMON_MAX_REPEAT, intriParams);
                }
                if (likely(remainderCol != 0)) {
                    int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                    func(
                        dst[repeatOffset + colOffset], src0[repeatOffset + colOffset], src1[colOffset], remainderCol,
                        COMMON_MAX_REPEAT, intriParams);
                }
            }

            if (likely(remainderRepeat != 0)) {
                int64_t repeatOffset = repeatLoops * COMMON_MAX_REPEAT * cAlign;
                for (int64_t j = 0; j < formerColLoops; j++) {
                    int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                    func(
                        dst[repeatOffset + colOffset], src0[repeatOffset + colOffset], src1[colOffset],
                        COMMON_B32_REPEAT_SIZE, remainderRepeat, intriParams);
                }
                if (likely(remainderCol != 0)) {
                    int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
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

        int64_t colMain = cAlign / COMMON_B32_REPEAT_SIZE;
        int64_t colRemain = cAlign % COMMON_B32_REPEAT_SIZE;

        for (int64_t i = 0; i < curRowsNum; i++) {
            int64_t src1Offset = i * 8;
            int64_t rowOffset = i * cAlign;

            for (int64_t j = 0; j < colMain; j++) {
                int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                func(
                    output[rowOffset + colOffset], input0[rowOffset + colOffset], input1[src1Offset],
                    COMMON_B32_REPEAT_SIZE, 1, paramsOneRow);
            }
            if (colRemain != 0) {
                int64_t colOffset = colMain * COMMON_B32_REPEAT_SIZE;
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
        int64_t rowMain = rows / COMMON_MAX_REPEAT;
        int64_t rowRemain = rows - rowMain * COMMON_MAX_REPEAT;
        int64_t colMain = cAlign / COMMON_B32_REPEAT_SIZE;
        int64_t colRemain = cAlign - colMain * COMMON_B32_REPEAT_SIZE;

        if (true) {
            LastBrcFP32LargeStride(output, input0, input1, rows, func);
        } else {
            BinaryRepeatParams params;
            params.src0BlkStride = 1;
            params.src1BlkStride = 0;
            params.dstBlkStride = 1;
            params.src0RepStride = cAlign / COMMON_CONSTANT_EIGHT;
            params.src1RepStride = 1;
            params.dstRepStride = cAlign / COMMON_CONSTANT_EIGHT;

            for (int64_t i = 0; i < rowMain; i++) {
                int64_t repeatOffset = i * COMMON_MAX_REPEAT * cAlign;
                for (int64_t j = 0; j < colMain; j++) {
                    int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                    func(
                        output[repeatOffset + colOffset], input0[repeatOffset + colOffset],
                        input1[i * COMMON_MAX_REPEAT * COMMON_B32_BLOCK_SIZE], COMMON_B32_REPEAT_SIZE,
                        COMMON_MAX_REPEAT, params);
                }
                if (likely(colRemain != 0)) {
                    int64_t colOffset = colMain * COMMON_B32_REPEAT_SIZE;
                    func(
                        output[repeatOffset + colOffset], input0[repeatOffset + colOffset],
                        input1[i * COMMON_MAX_REPEAT * COMMON_B32_BLOCK_SIZE], colRemain, COMMON_MAX_REPEAT, params);
                }
            }

            if (likely(rowRemain != 0)) {
                int64_t repeatOffset = rowMain * COMMON_MAX_REPEAT * cAlign;
                for (int64_t j = 0; j < colMain; j++) {
                    int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                    func(
                        output[repeatOffset + colOffset], input0[repeatOffset + colOffset],
                        input1[rowMain * COMMON_MAX_REPEAT * COMMON_B32_BLOCK_SIZE], COMMON_B32_REPEAT_SIZE, rowRemain,
                        params);
                }
                if (likely(colRemain != 0)) {
                    int64_t colOffset = colMain * COMMON_B32_REPEAT_SIZE;
                    func(
                        output[repeatOffset + colOffset], input0[repeatOffset + colOffset],
                        input1[rowMain * COMMON_MAX_REPEAT * COMMON_B32_BLOCK_SIZE], colRemain, rowRemain, params);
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

        int64_t formerColLoops = cAlign / COMMON_B32_REPEAT_SIZE;
        int64_t remainderCol = cAlign % COMMON_B32_REPEAT_SIZE;

        for (int64_t i = 0; i < curRowsNum; i++) {
            int64_t srcRowOffset = i * cAlign;

            for (int64_t j = 0; j < formerColLoops; j++) {
                int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                Add(dst[colOffset], src[srcRowOffset + colOffset], dst[colOffset], COMMON_B32_REPEAT_SIZE, 1,
                    paramsOne);
                // if (GetBlockIdx() == 0) printf("row: %d, result: %x, value: %x\n", i, dst.GetValue(0),
                // src.GetValue(srcRowOffset));
            }

            if (remainderCol != 0) {
                int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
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
            int64_t formerColLoops = cAlign / COMMON_B32_REPEAT_SIZE;
            int64_t remainderCol = cAlign - formerColLoops * COMMON_B32_REPEAT_SIZE;
            int64_t repeatLoops = curRowsNum / COMMON_MAX_REPEAT;
            int64_t remainderRepeat = curRowsNum - repeatLoops * COMMON_MAX_REPEAT;

            BinaryRepeatParams intriParams;
            intriParams.dstBlkStride = 1;
            intriParams.src0BlkStride = 1;
            intriParams.src1BlkStride = 1;
            intriParams.dstRepStride = 0;
            intriParams.src0RepStride = cAlign / COMMON_CONSTANT_EIGHT;
            intriParams.src1RepStride = 0;

            for (int64_t i = 0; i < repeatLoops; i++) {
                int64_t repeatOffset = i * COMMON_MAX_REPEAT * cAlign;
                for (int64_t j = 0; j < formerColLoops; j++) {
                    int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                    Add(dst[colOffset], src[repeatOffset + colOffset], dst[colOffset], COMMON_B32_REPEAT_SIZE,
                        COMMON_MAX_REPEAT, intriParams);
                }
                if (likely(remainderCol != 0)) {
                    int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                    Add(dst[colOffset], src[repeatOffset + colOffset], dst[colOffset], remainderCol, COMMON_MAX_REPEAT,
                        intriParams);
                }
                PipeBarrier<PIPE_V>();
            }

            if (likely(remainderRepeat != 0)) {
                int64_t repeatOffset = repeatLoops * COMMON_MAX_REPEAT * cAlign;
                for (int64_t j = 0; j < formerColLoops; j++) {
                    int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                    Add(dst[colOffset], src[repeatOffset + colOffset], dst[colOffset], COMMON_B32_REPEAT_SIZE,
                        remainderRepeat, intriParams);
                }
                if (likely(remainderCol != 0)) {
                    int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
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

        int64_t formerColLoops = curColNum / COMMON_B32_REPEAT_SIZE;
        int64_t remainderCol = curColNum % COMMON_B32_REPEAT_SIZE;

        for (int64_t i = 0; i < curRowsNum; i++) {
            int64_t srcOffset = i * curColNum;
            int64_t tmpOffset = i * COMMON_CONSTANT_EIGHT * 8;

            for (int64_t j = 1; j < formerColLoops; j++) {
                int64_t colOffset = j * COMMON_B32_REPEAT_SIZE;
                Add(tmp[tmpOffset], tmp[tmpOffset], src[srcOffset + colOffset], COMMON_B32_REPEAT_SIZE, 1,
                    intriParamsOne);
            }

            if (likely(remainderCol != 0)) {
                int64_t colOffset = formerColLoops * COMMON_B32_REPEAT_SIZE;
                Add(tmp[tmpOffset], tmp[tmpOffset], src[srcOffset + colOffset], remainderCol, 1, intriParamsOne);
            }
        }
    }

    __aicore__ inline void LastReduceSum(
        const LocalTensor<float>& dst, const LocalTensor<float>& src, const LocalTensor<float>& tmp,
        const int64_t curRowsNum, const int64_t curColNum)
    {
        if (curColNum <= COMMON_B32_REPEAT_SIZE) {
            int64_t repLoops = curRowsNum / COMMON_VC_MAX_REPEAT;
            int64_t remainderRepeat = curRowsNum - repLoops * COMMON_VC_MAX_REPEAT;

            for (int64_t i = 0; i < repLoops; i++) {
                WholeReduceSum(
                    dst[i * COMMON_VC_MAX_REPEAT], src[i * COMMON_VC_MAX_REPEAT * curColNum], curColNum,
                    COMMON_VC_MAX_REPEAT, 1, 1, curColNum / COMMON_CONSTANT_EIGHT);
            }

            if (likely(remainderRepeat != 0)) {
                WholeReduceSum(
                    dst[repLoops * COMMON_VC_MAX_REPEAT], src[repLoops * COMMON_VC_MAX_REPEAT * curColNum], curColNum,
                    remainderRepeat, 1, 1, curColNum / COMMON_CONSTANT_EIGHT);
            }
        } else {
            DataCopyParams copyIntriParams;
            copyIntriParams.blockCount = curRowsNum;
            copyIntriParams.blockLen = COMMON_CONSTANT_EIGHT;
            copyIntriParams.dstStride = 0;
            copyIntriParams.srcStride = curColNum / COMMON_CONSTANT_EIGHT - COMMON_CONSTANT_EIGHT;

            DataCopy(tmp, src, copyIntriParams);
            PipeBarrier<PIPE_V>();

            int64_t formerColLoops = curColNum / COMMON_B32_REPEAT_SIZE;
            int64_t remainderCol = curColNum - formerColLoops * COMMON_B32_REPEAT_SIZE;
            if (curColNum / COMMON_CONSTANT_EIGHT > 255) {
                LastReduceSumLargeStride(tmp, src, curRowsNum, curColNum);
            } else {
                BinaryRepeatParams computeParams;
                computeParams.dstBlkStride = 1;
                computeParams.src0BlkStride = 1;
                computeParams.src1BlkStride = 1;
                computeParams.dstRepStride = COMMON_CONSTANT_EIGHT;
                computeParams.src0RepStride = COMMON_CONSTANT_EIGHT;
                computeParams.src1RepStride = curColNum / COMMON_CONSTANT_EIGHT;

                for (int64_t i = 1; i < formerColLoops; i++) {
                    Add(tmp, tmp, src[i * COMMON_B32_REPEAT_SIZE], COMMON_B32_REPEAT_SIZE, curRowsNum, computeParams);
                    PipeBarrier<PIPE_V>();
                }
                if (likely(remainderCol != 0)) {
                    Add(tmp, tmp, src[formerColLoops * COMMON_B32_REPEAT_SIZE], remainderCol, curRowsNum,
                        computeParams);
                }
            }
            PipeBarrier<PIPE_V>();

            WholeReduceSum(dst, tmp, COMMON_B32_REPEAT_SIZE, curRowsNum, 1, 1, COMMON_CONSTANT_EIGHT);
        }
    }

private:
    TPipe pipe;
    constexpr static uint16_t SYNC_AIV_ONLY_ALL = 14;
    int64_t nLength;
    int64_t cLength;
    int64_t cAlign;
    int64_t cAlignM;
    int64_t blockNum;
    int64_t ubFormer;
    int64_t ubLoop;
    int64_t ubTail;
    int64_t wholeBufferElemNums;
    float momentum;
    float countsSumScalar;
    float eps;
    float unbiasCountsSum;
    int64_t blockCStart;
    int64_t curCLength;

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
    LocalTensor<float> buffer4_;
    LocalTensor<float> buffer5_;
    LocalTensor<float> buffer6_;

    TQue<QuePosition::VECIN, 1> queue0_;
    TQue<QuePosition::VECIN, 1> queue1_;
    TQue<QuePosition::VECIN, 1> queue2_;
    TQue<QuePosition::VECOUT, 1> queue3_;
    TQue<QuePosition::VECOUT, 1> queue4_;
    TQue<QuePosition::VECOUT, 1> queue5_;
    TBuf<> tmpTensor0_;
};
} // namespace SyncBatchNormGatherStatsFused
#endif // SYNC_BATCH_NORM_GATHER_STATS_FUSED_COMMON_H