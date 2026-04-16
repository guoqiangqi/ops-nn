/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file unique_consecutive_multi_core_kernel.h
 * \brief
 */

#ifndef UNIQUE_CONSECUTIVE_MULTI_CORE_KERNEL_H
#define UNIQUE_CONSECUTIVE_MULTI_CORE_KERNEL_H

#include "unique_consecutive_helper.h"

constexpr int64_t MAGIC_GM_PAGE_SIZE = 128;
constexpr int32_t BUFFER_NUM_MULTI = 1;

template <typename T, typename T1, typename DTYPE_COUNT, bool COUNT_OUT, bool ISINT64>
class UniqueConsecutiveMutilCoreKerenl
{
public:
    __aicore__ inline UniqueConsecutiveMutilCoreKerenl(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR idx, GM_ADDR count, GM_ADDR shape_out, GM_ADDR workspace,
        const UniqueConsecutiveTilingData* tilingData)
    {
        coreIdx_ = GetBlockIdx();
        isFinalCore_ = (coreIdx_ == GetBlockNum() - 1);

        coreTileLength_ = (isFinalCore_) ? tilingData->tileLengthTailCore : tilingData->tileLengthPerCore;
        totalSize_ = tilingData->totalSize;
        baseCount_ = 1 + coreIdx_ * tilingData->tileLengthPerCore;
        tileLengthPerCore_ = tilingData->tileLengthPerCore;
        countQueueSize_ = tilingData->countQueueSize;
        adjUbTileLength_ = tilingData->adjUbTileLength;
        ubTileLength_ = adjUbTileLength_ - 1;

        xGm_.SetGlobalBuffer((__gm__ T*)(x));
        yGm_.SetGlobalBuffer((__gm__ T*)(y));
        idxGm_.SetGlobalBuffer((__gm__ int32_t*)(idx));
        countGm_.SetGlobalBuffer((__gm__ int32_t*)(count));

        if (isFinalCore_) {
            shapeGm_.SetGlobalBuffer((__gm__ uint64_t*)shape_out);
        }

        pipe_->InitBuffer(xQueue_, BUFFER_NUM_MULTI, tilingData->valueQueueSize);
        pipe_->InitBuffer(yQueue_, BUFFER_NUM_MULTI, tilingData->valueQueueSize);
        pipe_->InitBuffer(countQueue_, BUFFER_NUM_MULTI, tilingData->countQueueSize);
        pipe_->InitBuffer(idxCopyInQueue_, BUFFER_NUM_MULTI, tilingData->idxCopyInQueueSize);

        pipe_->InitBuffer(collectingCntBuf_, tilingData->collectingCntBufSize);
        pipe_->InitBuffer(offsetCntBuf_, tilingData->offsetCntBufSize);
        pipe_->InitBuffer(prevIdxBuf_, tilingData->prevIdxBufSize);
        pipe_->InitBuffer(shapeBuf_, tilingData->shapeBufSize);

        collectNumGm_.SetGlobalBuffer((__gm__ int64_t*)(workspace));
    }

    __aicore__ inline void Process()
    {
        if (isFinalCore_) {
            LocalTensor<uint64_t> shapeTensor = shapeBuf_.Get<uint64_t>();
            Duplicate(shapeTensor, (uint64_t)1, SHAPE_LEN);
        }

        int64_t coreCollectNums = 0;
        int64_t coreLastIdx = 0;
        ProcessCollecting(coreCollectNums, coreLastIdx);

        PipeBarrier<PIPE_ALL>();
        SyncAll();

        if (coreCollectNums == 0) {
            return;
        }

        int64_t yOffset = 0;
        int64_t prevTailCount = 0;
        FindOffset(yOffset, prevTailCount, coreCollectNums);

        ProcessMerging(yOffset, coreCollectNums, prevTailCount);

        if (isFinalCore_) {
            coreCollectNums += yOffset;
            CopyOutShape(coreCollectNums, coreCollectNums);
        }
    }

    __aicore__ inline void ProcessCollecting(int64_t& coreCollectNums, int64_t& coreLastIdx)
    {
        int64_t copyLength = isFinalCore_ ? coreTileLength_ : coreTileLength_ + 1;

        int64_t ubLoops = CEIL_DIV(copyLength, ubTileLength_) - 1;
        int64_t ubMainLength = ubTileLength_ + 1;
        int64_t ubTailLength = copyLength - ubTileLength_ * ubLoops;

        int64_t offsetXGm = coreIdx_ * tileLengthPerCore_;
        int64_t gatherCnt = 0;
        int64_t innerBaseCount = baseCount_;
        int64_t loopOffset = coreIdx_ * tileLengthPerCore_;

        coreCollectNums = 0;
        coreLastIdx = 0;

        for (int64_t i = 0; i < ubLoops; ++i) {
            CopyInX(offsetXGm, ubMainLength);
            ComputeCollectNumsAndLastIdx<false>(innerBaseCount, ubMainLength, loopOffset, gatherCnt, coreLastIdx);
            offsetXGm += ubTileLength_;
            coreCollectNums += gatherCnt;
            innerBaseCount += ubTileLength_;
            loopOffset += ubTileLength_;
        }

        CopyInX(offsetXGm, ubTailLength);
        if (isFinalCore_) {
            ComputeCollectNumsAndLastIdx<true>(innerBaseCount, ubTailLength, loopOffset, gatherCnt, coreLastIdx);
        } else {
            ComputeCollectNumsAndLastIdx<false>(innerBaseCount, ubTailLength, loopOffset, gatherCnt, coreLastIdx);
        }
        coreCollectNums += gatherCnt;

        CopyOutCntAndLastIdx2Workspace(coreCollectNums, coreLastIdx);
    }

    template <bool TAIL_LOOP>
    __aicore__ inline void ComputeCollectNumsAndLastIdx(
        int64_t innerBaseCount, int64_t nums, int64_t loopOffset, int64_t& gatherCnt, int64_t& lastIdx)
    {
        LocalTensor<T> xLocal = xQueue_.template DeQue<T>();
        LocalTensor<T> outTensor = yQueue_.template AllocTensor<T>();
        uint64_t reduceCntValue = -1;

        CollectPostUniqueValue<T, T1, TAIL_LOOP>(outTensor, xLocal, nums, reduceCntValue);
        yQueue_.EnQue(outTensor);
        gatherCnt = reduceCntValue;

        if constexpr (COUNT_OUT) {
            uint64_t reduceCntIdx = -1;
            if constexpr (ISINT64) {
                LocalTensor<int32_t> countLocal = countQueue_.template AllocTensor<int32_t>();
                uint64_t alignPosition = countQueueSize_ / MIDPOINT_DIVIDER / sizeof(int32_t);
                CollectPostUniqueIdx<T, T1, TAIL_LOOP>(countLocal, xLocal, 1, nums, nums, reduceCntIdx, alignPosition);
                LocalTensor<int64_t> outCount = countLocal.template ReinterpretCast<int64_t>();
                CastAndAddsOffsets(outCount, countLocal, reduceCntIdx, alignPosition, loopOffset);
                countQueue_.EnQue(outCount);
                if (reduceCntIdx > 0) {
                    lastIdx = outCount.GetValue(reduceCntIdx - 1);
                }
                countQueue_.FreeTensor(outCount);
            } else {
                LocalTensor<int32_t> idxLocal = idxCopyInQueue_.template AllocTensor<int32_t>();
                CollectPostUniqueIdx<T, T1, TAIL_LOOP>(
                    idxLocal, xLocal, innerBaseCount, totalSize_, nums, reduceCntIdx, START_POSITION);
                idxCopyInQueue_.EnQue(idxLocal);
                if (reduceCntIdx > 0) {
                    lastIdx = static_cast<int64_t>(idxLocal.GetValue(reduceCntIdx - 1));
                }
                idxCopyInQueue_.FreeTensor(idxLocal);
            }
        }

        xQueue_.FreeTensor(xLocal);
        yQueue_.FreeTensor(outTensor);
    }

    __aicore__ inline void CopyInX(int64_t offset, int64_t copyLen)
    {
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>((copyLen) * sizeof(T)), 0, 0, 0};

        LocalTensor<T> xLocal = xQueue_.template AllocTensor<T>();
        DataCopyPad(xLocal, xGm_[offset], dataCopyParams, padParams);
        xQueue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyOutCntAndLastIdx2Workspace(int64_t coreCollectNums, int64_t coreLastIdx)
    {
        LocalTensor<int64_t> cntLocal = collectingCntBuf_.Get<int64_t>();
        cntLocal.SetValue(0, coreCollectNums);
        if constexpr (COUNT_OUT) {
            cntLocal.SetValue(1, coreLastIdx);
        }
        SimpleNativePipeSync<HardEvent::S_MTE3>();

        int64_t workspaceOffset = (MAGIC_GM_PAGE_SIZE / sizeof(int64_t)) * coreIdx_;
        Copy2GmEx<int64_t>(collectNumGm_[workspaceOffset], cntLocal, 1, COUNT_OUT ? DOUBLE_OFFSET : 1, 0, 0);
    }

    __aicore__ inline void FindOffset(int64_t& yOffset, int64_t& prevTail, int64_t coreCollectNums)
    {
        LocalTensor<int64_t> countLocal = collectingCntBuf_.Get<int64_t>();
        LocalTensor<int64_t> offsetLocal = offsetCntBuf_.Get<int64_t>();

        CopyInCollectNums(countLocal);

        SimpleNativePipeSync<HardEvent::MTE2_V>();
        ReduceSum(offsetLocal, countLocal, offsetLocal, coreIdx_);
        SimpleNativePipeSync<HardEvent::V_S>();
        yOffset = offsetLocal.GetValue(0);

        if constexpr (COUNT_OUT) {
            if (coreIdx_ > 0) {
                LocalTensor<int64_t> prevIdxLocal = prevIdxBuf_.Get<int64_t>();
                int64_t prevWorkspaceOffset = (MAGIC_GM_PAGE_SIZE / sizeof(int64_t)) * (coreIdx_ - 1) + 1;
                DataCopyPadExtParams<int64_t> padParams{false, 0, 0, 0};
                DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
                DataCopyPad(prevIdxLocal, collectNumGm_[prevWorkspaceOffset], dataCopyParams, padParams);
                SimpleNativePipeSync<HardEvent::MTE2_S>();
                prevTail = prevIdxLocal.GetValue(0);
            } else {
                prevTail = 0;
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyInCollectNums(LocalTensor<int64_t>& countLocal)
    {
        DataCopyPadExtParams<int64_t> padParams{false, 0, 0, 0};
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = coreIdx_ + 1;
        dataCopyParams.blockLen = sizeof(int64_t);
        dataCopyParams.srcStride = (MAGIC_GM_PAGE_SIZE / sizeof(int64_t)) - 1;
        dataCopyParams.dstStride = 0;

        DataCopyPad<int64_t, PaddingMode::Compact>(countLocal, collectNumGm_, dataCopyParams, padParams);
    }

    __aicore__ inline void ProcessMerging(int64_t yOffset, int64_t collectNums, int64_t prevTailCount)
    {
        int64_t copyLength = isFinalCore_ ? coreTileLength_ : coreTileLength_ + 1;

        int64_t ubLoops = CEIL_DIV(copyLength, ubTileLength_) - 1;
        int64_t ubMainLength = ubTileLength_ + 1;
        int64_t ubTailLength = copyLength - ubTileLength_ * ubLoops;

        int64_t offsetXGm = coreIdx_ * tileLengthPerCore_;
        int64_t innerBaseCount = baseCount_;
        int64_t loopOffset = coreIdx_ * tileLengthPerCore_;
        int64_t copyOutOffset = yOffset;

        for (int64_t i = 0; i < ubLoops; ++i) {
            CopyInX(offsetXGm, ubMainLength);
            CopyInAndComputeCount(copyOutOffset, innerBaseCount, ubMainLength, loopOffset, prevTailCount, false);
            offsetXGm += ubTileLength_;
            copyOutOffset += ubTileLength_;
            innerBaseCount += ubTileLength_;
            loopOffset += ubTileLength_;
        }

        CopyInX(offsetXGm, ubTailLength);
        CopyInAndComputeCount(copyOutOffset, innerBaseCount, ubTailLength, loopOffset, prevTailCount, isFinalCore_);
    }

    __aicore__ inline void CopyInAndComputeCount(
        int64_t yOffset, int64_t innerBaseCount, int64_t nums, int64_t loopOffset, int64_t& prevTailCount, bool isTail)
    {
        LocalTensor<T> xLocal = xQueue_.template DeQue<T>();
        LocalTensor<T> outTensor = yQueue_.template AllocTensor<T>();
        uint64_t reduceCntValue = -1;
        uint64_t reduceCntIdx = -1;

        CollectUniqueValue(outTensor, xLocal, nums, reduceCntValue, isTail);

        if constexpr (COUNT_OUT) {
            ComputeAndOutputCount(
                yOffset, innerBaseCount, nums, loopOffset, prevTailCount, isTail, xLocal, reduceCntIdx);
        }

        OutputUniqueValue(yOffset, outTensor, xLocal, reduceCntValue);
    }

    __aicore__ inline void CollectUniqueValue(
        LocalTensor<T>& outTensor, LocalTensor<T>& xLocal, int64_t nums, uint64_t& reduceCntValue, bool isTail)
    {
        if (isTail) {
            CollectPostUniqueValue<T, T1, true>(outTensor, xLocal, nums, reduceCntValue);
        } else {
            CollectPostUniqueValue<T, T1, false>(outTensor, xLocal, nums, reduceCntValue);
        }
    }

    __aicore__ inline void ComputeAndOutputCount(
        int64_t yOffset, int64_t innerBaseCount, int64_t nums, int64_t loopOffset, int64_t& prevTailCount, bool isTail,
        LocalTensor<T>& xLocal, uint64_t& reduceCntIdx)
    {
        if constexpr (ISINT64) {
            ComputeAndOutputCountInt64(yOffset, nums, loopOffset, prevTailCount, isTail, xLocal, reduceCntIdx);
        } else {
            ComputeAndOutputCountInt32(yOffset, innerBaseCount, nums, prevTailCount, isTail, xLocal, reduceCntIdx);
        }
    }

    __aicore__ inline void ComputeAndOutputCountInt64(
        int64_t yOffset, int64_t nums, int64_t loopOffset, int64_t& prevTailCount, bool isTail, LocalTensor<T>& xLocal,
        uint64_t& reduceCntIdx)
    {
        LocalTensor<int32_t> countLocal = countQueue_.template AllocTensor<int32_t>();
        uint64_t alignPosition = countQueueSize_ / MIDPOINT_DIVIDER / sizeof(int32_t);
        if (isTail) {
            CollectPostUniqueIdx<T, T1, true>(countLocal, xLocal, 1, nums, nums, reduceCntIdx, alignPosition);
        } else {
            CollectPostUniqueIdx<T, T1, false>(countLocal, xLocal, 1, nums, nums, reduceCntIdx, alignPosition);
        }

        LocalTensor<int64_t> idxLocalInt64 = countLocal.template ReinterpretCast<int64_t>();
        CastAndAddsOffsets(idxLocalInt64, countLocal, reduceCntIdx, alignPosition, loopOffset);
        countQueue_.EnQue(idxLocalInt64);
        countQueue_.FreeTensor(idxLocalInt64);

        LocalTensor<int64_t> idxLocal = countQueue_.template AllocTensor<int64_t>();
        int64_t firstValue = idxLocalInt64.GetValue(0) - prevTailCount;
        prevTailCount = idxLocalInt64.GetValue(reduceCntIdx - 1);
        PostAdjDiff<int64_t>(idxLocal, idxLocalInt64, firstValue, reduceCntIdx, START_POSITION);
        countQueue_.EnQue(idxLocal);

        LocalTensor<int32_t> outCount = countQueue_.template DeQue<int32_t>();
        Copy2GmEx<int32_t>(countGm_[yOffset * DOUBLE_OFFSET], outCount, 1, reduceCntIdx * DOUBLE_OFFSET, 0, 0);
        countQueue_.FreeTensor(outCount);
    }

    __aicore__ inline void ComputeAndOutputCountInt32(
        int64_t yOffset, int64_t innerBaseCount, int64_t nums, int64_t& prevTailCount, bool isTail,
        LocalTensor<T>& xLocal, uint64_t& reduceCntIdx)
    {
        LocalTensor<int32_t> idxLocal = idxCopyInQueue_.template AllocTensor<int32_t>();
        if (isTail) {
            CollectPostUniqueIdx<T, T1, true>(
                idxLocal, xLocal, innerBaseCount, totalSize_, nums, reduceCntIdx, START_POSITION);
        } else {
            CollectPostUniqueIdx<T, T1, false>(
                idxLocal, xLocal, innerBaseCount, totalSize_, nums, reduceCntIdx, START_POSITION);
        }
        idxCopyInQueue_.EnQue(idxLocal);

        LocalTensor<int32_t> countLocal = countQueue_.template AllocTensor<int32_t>();
        int32_t firstValue = idxLocal.GetValue(0) - static_cast<int32_t>(prevTailCount);
        prevTailCount = static_cast<int64_t>(idxLocal.GetValue(reduceCntIdx - 1));
        PostAdjDiff<int32_t>(countLocal, idxLocal, firstValue, reduceCntIdx, START_POSITION);
        countQueue_.EnQue(countLocal);

        LocalTensor<int32_t> outCount = countQueue_.template DeQue<int32_t>();
        Copy2GmEx<int32_t>(countGm_[yOffset], outCount, 1, reduceCntIdx, 0, 0);
        countQueue_.FreeTensor(outCount);
        idxCopyInQueue_.FreeTensor(idxLocal);
    }

    __aicore__ inline void OutputUniqueValue(
        int64_t yOffset, LocalTensor<T>& outTensor, LocalTensor<T>& xLocal, uint64_t reduceCntValue)
    {
        xQueue_.FreeTensor(xLocal);
        yQueue_.EnQue(outTensor);

        SimpleNativePipeSync<HardEvent::V_MTE3>();
        Copy2GmEx<T>(yGm_[yOffset], outTensor, 1, reduceCntValue, 0, 0);
        yQueue_.FreeTensor(outTensor);

        SimpleNativePipeSync<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void CopyOutShape(uint64_t dimNumValue, uint64_t dimNumIdx)
    {
        LocalTensor<uint64_t> shapeTensor = shapeBuf_.Get<uint64_t>();

        shapeTensor.SetValue(SHAPE0_SIZE_IDX, UINT64_SHAPE_DIM_ONE);
        shapeTensor.SetValue(SHAPE0_DIM0_IDX, dimNumValue);

        shapeTensor.SetValue(SHAPE1_SIZE_IDX, 1);
        shapeTensor.SetValue(SHAPE1_DIM0_IDX, 1);

        shapeTensor.SetValue(SHAPE2_SIZE_IDX, 1);
        if constexpr (COUNT_OUT) {
            shapeTensor.SetValue(SHAPE2_DIM0_IDX, dimNumIdx);
        } else {
            shapeTensor.SetValue(SHAPE2_DIM0_IDX, 1);
        }

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = SHAPE_LEN * sizeof(uint64_t);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        SimpleNativePipeSync<HardEvent::S_MTE3>();
        DataCopyPad(shapeGm_, shapeTensor, dataCopyParams);
    }

private:
    TQue<QuePosition::VECIN, BUFFER_NUM_MULTI> xQueue_;
    TQue<QuePosition::VECIN, BUFFER_NUM_MULTI> idxCopyInQueue_;

    TQue<QuePosition::VECOUT, BUFFER_NUM_MULTI> yQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM_MULTI> countQueue_;

    TBuf<TPosition::VECCALC> collectingCntBuf_;
    TBuf<TPosition::VECCALC> offsetCntBuf_;
    TBuf<TPosition::VECCALC> prevIdxBuf_;
    TBuf<TPosition::VECCALC> shapeBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<int32_t> countGm_;
    GlobalTensor<int32_t> idxGm_;
    GlobalTensor<uint64_t> shapeGm_;

    GlobalTensor<int64_t> collectNumGm_; // 核间协调 workspace：存储各核的 collectNums 和 lastIdx

    int64_t ubTileLength_;
    int64_t adjUbTileLength_;
    int64_t coreIdx_;
    bool isFinalCore_;
    int64_t coreTileLength_;
    int64_t totalSize_;
    int64_t baseCount_;

    int64_t tileLengthPerCore_;
    int64_t countQueueSize_;

    TPipe* pipe_ = nullptr;
};
#endif  // UNIQUE_CONSECUTIVE_MULTI_CORE_KERNEL_H