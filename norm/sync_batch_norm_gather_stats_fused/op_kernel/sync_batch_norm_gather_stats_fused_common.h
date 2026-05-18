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
 * \file sync_batch_norm_gather_stats_fused_common.h
 * \brief Common implementation for SyncBatchNormGatherStatsFused (non-first axis)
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

            pipe.InitBuffer(queue0_, 1, tilingData->wholeBufferByteSize);
            pipe.InitBuffer(queue1_, 1, tilingData->wholeBufferByteSize);
            pipe.InitBuffer(queue2_, 1, tilingData->nBufferByteSize);
            pipe.InitBuffer(queue3_, 1, tilingData->cBufferByteSize);
            pipe.InitBuffer(queue4_, 1, tilingData->cBufferByteSize);
            pipe.InitBuffer(queue5_, 1, tilingData->cBufferByteSize);
            pipe.InitBuffer(tmpTensor0_, tilingData->nBrcbBufferByteSize);
            countsSumScalar = static_cast<float>(countsSumGm.GetValue(0));
            unbiasCountsSum = static_cast<float>(countsSumGm.GetValue(0)) - 1.0f;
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
        }
    }

private:
    __aicore__ inline void CopyMean(const int64_t ubIdx, const int64_t curRowNum);
    __aicore__ inline void CopyInvstd(const int64_t ubIdx, const int64_t curRowNum);
    __aicore__ inline void CopyCount(const int64_t ubIdx, const int64_t curRowNum);
    __aicore__ inline void CopyRunningVar();

    __aicore__ inline void ComputeGlobalMean(const int64_t ubIdx, const int64_t curRowNum);
    __aicore__ inline void ComputeGlobalVar(const int64_t ubIdx, const int64_t curRowNum);
    __aicore__ inline void ComputeGlobalInvstdWithRunningVar();

    __aicore__ inline void ResultCoyOut();

    template <typename dType>
    __aicore__ inline void BlockBroadcast(
        const LocalTensor<dType>& dst, const LocalTensor<dType>& src, const int64_t curRowsNum);

    __aicore__ inline void BinElemNLastBrcLargeStride(
        const LocalTensor<float>& dst, const LocalTensor<float>& src0, const LocalTensor<float>& src1,
        const int64_t curRowsNum,
        void (*func)(
            const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, uint8_t,
            const BinaryRepeatParams&));

    __aicore__ inline void BinElemWithInlinedNLastBrcFP32(
        const LocalTensor<float>& dst, const LocalTensor<float>& src0, const LocalTensor<float>& src1,
        const int64_t curRowsNum,
        void (*func)(
            const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, uint8_t,
            const BinaryRepeatParams&));

    __aicore__ inline void LastBrcFP32LargeStride(
        const LocalTensor<float>& output, const LocalTensor<float>& input0, const LocalTensor<float>& input1,
        const int64_t curRowsNum,
        void (*func)(
            const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, uint8_t,
            const BinaryRepeatParams&));

    __aicore__ inline void BinElemWithInlinedLastBrcFP32(
        const LocalTensor<float>& output, const LocalTensor<float>& input0, const LocalTensor<float>& input1,
        const int64_t rows,
        void (*func)(
            const LocalTensor<float>&, const LocalTensor<float>&, const LocalTensor<float>&, uint64_t, uint8_t,
            const BinaryRepeatParams&));

    __aicore__ inline void NlastReduceSumLargeStride(
        const LocalTensor<float>& dst, const LocalTensor<float>& src, const int64_t curRowsNum);

    __aicore__ inline void NlastReduceSum(
        const LocalTensor<float>& dst, const LocalTensor<float>& src, const int64_t curRowsNum);

    __aicore__ inline void LastReduceSumLargeStride(
        const LocalTensor<float>& tmp, const LocalTensor<float>& src, const int64_t curRowsNum, const int64_t curColNum);

    __aicore__ inline void LastReduceSum(
        const LocalTensor<float>& dst, const LocalTensor<float>& src, const LocalTensor<float>& tmp,
        const int64_t curRowsNum, const int64_t curColNum);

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

#include "sync_batch_norm_gather_stats_fused_common.inl"

#endif // SYNC_BATCH_NORM_GATHER_STATS_FUSED_COMMON_H