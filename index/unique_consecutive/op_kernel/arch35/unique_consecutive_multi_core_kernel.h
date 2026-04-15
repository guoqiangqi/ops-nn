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

// Per-core metadata layout in collectNumGm_ (each core gets MAGIC_GM_PAGE_SIZE=128 bytes):
//   index 0: count         (int64_t) number of unique values collected by this core
//   index 1: lastChangeIdx (int64_t) global index of the last change-point in this core's last UB block
//                                   used as prevTailCount by the next core for counts adjustment
constexpr int64_t META_COUNT_IDX = 0;
constexpr int64_t META_LAST_CHANGE_IDX = 1;
constexpr int64_t META_FIELD_NUM = 2;

template <typename T, typename T1, typename DTYPE_COUNT, bool COUNT_OUT, bool ISINT64>
class UniqueConsecutiveMutilCoreKerenl
{
public:
    __aicore__ inline UniqueConsecutiveMutilCoreKerenl(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR idx, GM_ADDR count, GM_ADDR shape_out, GM_ADDR workspace,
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

        xGm_.SetGlobalBuffer((__gm__ T*)(x) + tilingData->tileLengthPerCore * coreIdx_);
        yGm_.SetGlobalBuffer((__gm__ T*)(y));

        if (isFinalCore_) {
            shapeGm_.SetGlobalBuffer((__gm__ uint64_t*)shape_out);
        }

        pipe_->InitBuffer(xQueue_, BUFFER_NUM_MULTI, tilingData->valueQueueSize);
        pipe_->InitBuffer(yQueue_, BUFFER_NUM_MULTI, tilingData->valueQueueSize);

        countGm_.SetGlobalBuffer((__gm__ int32_t*)(count));
        pipe_->InitBuffer(countQueue_, BUFFER_NUM_MULTI, tilingData->countQueueSize);

        pipe_->InitBuffer(collectingCntBuf_, tilingData->collectingCntBufSize);
        pipe_->InitBuffer(offsetCntBuf_, tilingData->offsetCntBufSize);
        pipe_->InitBuffer(coreMetaBuf_, tilingData->collectingCntBufSize);
        pipe_->InitBuffer(phase1ValueBuf_, tilingData->valueQueueSize);
        pipe_->InitBuffer(phase2IdxBuf_, tilingData->countQueueSize);
        pipe_->InitBuffer(shapeBuf_, tilingData->shapeBufSize);

        // init workspace: only per-core metadata area (no value/idx workspace)
        collectNumGm_.SetGlobalBuffer((__gm__ int64_t*)(workspace));
    }

    __aicore__ inline void Process()
    {
        if (isFinalCore_) {
            LocalTensor<uint64_t> shapeTensor = shapeBuf_.Get<uint64_t>();
            Duplicate(shapeTensor, (uint64_t)1, SHAPE_LEN);
        }

        int64_t coreCollectNums = 0;
        int64_t lastChangeIdx = -1;
        ProcessCounting(coreCollectNums, lastChangeIdx);

        PipeBarrier<PIPE_ALL>();
        SyncAll();

        if (coreCollectNums == 0) {
            return;
        }

        int64_t yOffset = 0;
        int64_t prevTailCount = 0;
        FindOffset(yOffset, prevTailCount, coreCollectNums);

        ProcessOutput(yOffset, coreCollectNums, prevTailCount);

        if (isFinalCore_) {
            int64_t totalCollectNums = yOffset + coreCollectNums;
            CopyOutShape(totalCollectNums, totalCollectNums);
        }
    }

    // ========== Phase 1: Counting only + lastChangeIdx ==========

    __aicore__ inline void ProcessCounting(int64_t& coreCollectNums, int64_t& lastChangeIdx)
    {
        int64_t ubLoops = CEIL_DIV(coreTileLength_, ubTileLength_) - 1;
        int64_t ubMainLength = ubTileLength_ + 1;
        int64_t ubTailLength = coreTileLength_ - ubTileLength_ * ubLoops;
        ubTailLength = (isFinalCore_) ? ubTailLength : ubTailLength + 1;

        int64_t offsetXGm = 0;
        int64_t gatherCnt = 0;

        for (int64_t i = 0; i < ubLoops; ++i) {
            CopyInX(offsetXGm, ubMainLength);
            CountOnlyUniques<false>(baseCount_ + i * ubTileLength_, ubMainLength, i, gatherCnt, lastChangeIdx);
            offsetXGm += ubTileLength_;
            coreCollectNums += gatherCnt;
        }
        // alg always have tails
        CopyInX(offsetXGm, ubTailLength);
        if (isFinalCore_) {
            CountOnlyUniques<true>(baseCount_ + ubLoops * ubTileLength_, ubTailLength, ubLoops, gatherCnt, lastChangeIdx);
        } else {
            CountOnlyUniques<false>(baseCount_ + ubLoops * ubTileLength_, ubTailLength, ubLoops, gatherCnt, lastChangeIdx);
        }
        coreCollectNums += gatherCnt;

        CopyOutCoreMeta2Workspace(coreCollectNums, lastChangeIdx);
    }

    template <bool TAIL_LOOP>
    __aicore__ inline void CountOnlyUniques(int64_t innerBaseCount, int64_t nums, int64_t blockIdx,
                                             int64_t& gatherCnt, int64_t& lastChangeIdx)
    {
        LocalTensor<T> xLocal = xQueue_.template DeQue<T>();
        // Use TBuf for staging (not TQue), since we only need reduceCntValue, not the values
        LocalTensor<T> outTensor = phase1ValueBuf_.Get<T>();
        uint64_t reduceCntValue = -1;
        CollectPostUniqueValue<T, T1, TAIL_LOOP>(outTensor, xLocal, nums, reduceCntValue);

        if constexpr (COUNT_OUT) {
            // Compute idx to get lastChangeIdx for counts adjustment in Phase 2
            LocalTensor<int32_t> idxBuf = phase2IdxBuf_.Get<int32_t>();
            uint64_t reduceCntIdx = -1;
            if constexpr (ISINT64) {
                uint64_t alignPosition = countQueueSize_ / MIDPOINT_DIVIDER / sizeof(int32_t);
                CollectPostUniqueIdx<T, T1, TAIL_LOOP>(idxBuf, xLocal, 1, nums, nums, reduceCntIdx, alignPosition);
                if (reduceCntIdx > 0) {
                    int64_t blockOffset = coreIdx_ * tileLengthPerCore_ + blockIdx * ubTileLength_;
                    LocalTensor<int64_t> outIdx = idxBuf.template ReinterpretCast<int64_t>();
                    CastAndAddsOffsets(outIdx, idxBuf, reduceCntIdx, alignPosition, blockOffset);
                    lastChangeIdx = outIdx.GetValue(alignPosition + reduceCntIdx - 1);
                }
            } else {
                CollectPostUniqueIdx<T, T1, TAIL_LOOP>(idxBuf, xLocal, innerBaseCount, totalSize_, nums,
                                                       reduceCntIdx, START_POSITION);
                if (reduceCntIdx > 0) {
                    lastChangeIdx = static_cast<int64_t>(idxBuf.GetValue(reduceCntIdx - 1));
                }
            }
        }

        gatherCnt = reduceCntValue;
        xQueue_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOutCoreMeta2Workspace(int64_t coreCollectNums, int64_t lastChangeIdx)
    {
        LocalTensor<int64_t> metaLocal = collectingCntBuf_.Get<int64_t>();
        metaLocal.SetValue(META_COUNT_IDX, coreCollectNums);
        metaLocal.SetValue(META_LAST_CHANGE_IDX, lastChangeIdx);
        SimpleNativePipeSync<HardEvent::S_MTE3>();
        Copy2GmEx<int64_t>(collectNumGm_[(MAGIC_GM_PAGE_SIZE / sizeof(int64_t)) * coreIdx_ + META_COUNT_IDX],
                           metaLocal, 1, META_FIELD_NUM, 0, 0);
    }

    // ========== Phase 2: Find offset and prevTailCount ==========

    __aicore__ inline void FindOffset(int64_t& yOffset, int64_t& prevTailCount, int64_t coreCollectNums)
    {
        LocalTensor<int64_t> metaLocal = coreMetaBuf_.Get<int64_t>();
        LocalTensor<int64_t> countLocal = collectingCntBuf_.Get<int64_t>();
        CopyInCoreMeta(metaLocal, countLocal);

        SimpleNativePipeSync<HardEvent::MTE2_V>();
        LocalTensor<int64_t> offsetLocal = offsetCntBuf_.Get<int64_t>();
        ReduceSum(offsetLocal, countLocal, offsetLocal, coreIdx_);
        SimpleNativePipeSync<HardEvent::V_S>();
        yOffset = offsetLocal.GetValue(0);

        if constexpr (COUNT_OUT) {
            // Find previous non-empty core's lastChangeIdx
            prevTailCount = 0;
            for (int i = coreIdx_ - 1; i >= 0; i--) {
                int64_t prevCount = countLocal.GetValue(i);
                if (prevCount > 0) {
                    prevTailCount = metaLocal.GetValue(i * META_FIELD_NUM + META_LAST_CHANGE_IDX);
                    break;
                }
            }
        }

        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyInCoreMeta(LocalTensor<int64_t>& metaLocal, LocalTensor<int64_t>& countLocal)
    {
        DataCopyPadExtParams<int64_t> padParams{false, 0, 0, 0};
        DataCopyExtParams metaParams;
        metaParams.blockCount = coreIdx_ + 1;
        metaParams.blockLen = META_FIELD_NUM * sizeof(int64_t);
        metaParams.srcStride = MAGIC_GM_PAGE_SIZE - META_FIELD_NUM * sizeof(int64_t);
        metaParams.dstStride = 0;
        DataCopyPad<int64_t, PaddingMode::Compact>(metaLocal, collectNumGm_, metaParams, padParams);

        for (int i = 0; i <= coreIdx_; i++) {
            countLocal.SetValue(i, metaLocal.GetValue(i * META_FIELD_NUM + META_COUNT_IDX));
        }
    }

    // ========== Phase 3: Output (re-read from GM, compute values+counts, write to output) ==========

    __aicore__ inline void ProcessOutput(int64_t yOffset, int64_t collectNums, int64_t prevTailCount)
    {
        int64_t ubLoops = CEIL_DIV(coreTileLength_, ubTileLength_) - 1;
        int64_t ubMainLength = ubTileLength_ + 1;
        int64_t ubTailLength = coreTileLength_ - ubTileLength_ * ubLoops;
        ubTailLength = (isFinalCore_) ? ubTailLength : ubTailLength + 1;

        int64_t offsetXGm = 0;
        int64_t copyOutOffset = yOffset;
        int64_t innerBaseCount = baseCount_;

        for (int64_t i = 0; i < ubLoops; ++i) {
            CopyInX(offsetXGm, ubMainLength);
            CollectAndCopyOut<false>(innerBaseCount, ubMainLength, copyOutOffset,
                                     i, prevTailCount);
            offsetXGm += ubTileLength_;
            innerBaseCount += ubTileLength_;
        }
        // tail process
        CopyInX(offsetXGm, ubTailLength);
        if (isFinalCore_) {
            CollectAndCopyOut<true>(innerBaseCount, ubTailLength, copyOutOffset,
                                    ubLoops, prevTailCount);
        } else {
            CollectAndCopyOut<false>(innerBaseCount, ubTailLength, copyOutOffset,
                                     ubLoops, prevTailCount);
        }
    }

    template <bool TAIL_LOOP>
    __aicore__ inline void CollectAndCopyOut(int64_t innerBaseCount, int64_t nums,
                                             int64_t& copyOutOffset, int64_t blockIdx,
                                             int64_t& prevTailCount)
    {
        LocalTensor<T> xLocal = xQueue_.template DeQue<T>();
        LocalTensor<T> outTensor = yQueue_.template AllocTensor<T>();
        uint64_t reduceCntValue = -1;
        CollectPostUniqueValue<T, T1, TAIL_LOOP>(outTensor, xLocal, nums, reduceCntValue);
        yQueue_.EnQue(outTensor);

        if constexpr (COUNT_OUT) {
            if constexpr (ISINT64) {
                // Step 1: CollectPostUniqueIdx → int32 local indices in phase2IdxBuf_
                LocalTensor<int32_t> idxBuf = phase2IdxBuf_.Get<int32_t>();
                uint64_t reduceCntIdx = -1;
                uint64_t alignPosition = countQueueSize_ / MIDPOINT_DIVIDER / sizeof(int32_t);
                CollectPostUniqueIdx<T, T1, TAIL_LOOP>(idxBuf, xLocal, 1, nums, nums, reduceCntIdx, alignPosition);
                // Step 2: CastAndAddsOffsets → global int64 indices (in-place via ReinterpretCast)
                int64_t blockOffset = coreIdx_ * tileLengthPerCore_ + blockIdx * ubTileLength_;
                LocalTensor<int64_t> outIdx = idxBuf.template ReinterpretCast<int64_t>();
                CastAndAddsOffsets(outIdx, idxBuf, reduceCntIdx, alignPosition, blockOffset);
                // Step 3: PostAdjDiff → counts with cross-core boundary adjustment
                LocalTensor<int64_t> outCount = countQueue_.template AllocTensor<int64_t>();
                int64_t firstValue = outIdx.GetValue(alignPosition) - prevTailCount;
                prevTailCount = outIdx.GetValue(alignPosition + reduceCntIdx - 1);
                PostAdjDiff<int64_t>(outCount, outIdx, firstValue, reduceCntIdx, START_POSITION);
                countQueue_.EnQue(outCount);
            } else {
                if constexpr (sizeof(DTYPE_COUNT) == sizeof(int64_t)) {
                    // CollectPostUniqueIdx → global int32 indices
                    LocalTensor<int32_t> idxBuf = phase2IdxBuf_.Get<int32_t>();
                    uint64_t reduceCntIdx = -1;
                    CollectPostUniqueIdx<T, T1, TAIL_LOOP>(idxBuf, xLocal, innerBaseCount, totalSize_, nums,
                                                       reduceCntIdx, START_POSITION);
                    // PostAdjDiff → int32 counts, then Cast to int64
                    LocalTensor<int32_t> countLocal = countQueue_.template AllocTensor<int32_t>();
                    int32_t firstValue = idxBuf.GetValue(0) - static_cast<int32_t>(prevTailCount);
                    prevTailCount = static_cast<int64_t>(idxBuf.GetValue(reduceCntIdx - 1));
                    uint64_t alignPosition = countQueueSize_ / MIDPOINT_DIVIDER / sizeof(int32_t);
                    PostAdjDiff<int32_t>(countLocal, idxBuf, firstValue, reduceCntIdx, alignPosition);
                    LocalTensor<int64_t> outCount = countLocal.template ReinterpretCast<int64_t>();
                    Cast(outCount, countLocal[alignPosition], RoundMode::CAST_NONE, reduceCntIdx);
                    countQueue_.EnQue(outCount);
                } else {
                    // CollectPostUniqueIdx → global int32 indices
                    LocalTensor<int32_t> idxBuf = phase2IdxBuf_.Get<int32_t>();
                    uint64_t reduceCntIdx = -1;
                    CollectPostUniqueIdx<T, T1, TAIL_LOOP>(idxBuf, xLocal, innerBaseCount, totalSize_, nums,
                                                       reduceCntIdx, START_POSITION);
                    // PostAdjDiff → int32 counts
                    LocalTensor<int32_t> outCount = countQueue_.template AllocTensor<int32_t>();
                    int32_t firstValue = idxBuf.GetValue(0) - static_cast<int32_t>(prevTailCount);
                    prevTailCount = static_cast<int64_t>(idxBuf.GetValue(reduceCntIdx - 1));
                    PostAdjDiff<int32_t>(outCount, idxBuf, firstValue, reduceCntIdx, START_POSITION);
                    countQueue_.EnQue(outCount);
                }
            }
        }

        int64_t writeLen = reduceCntValue;

        // Write values to output GM
        {
            LocalTensor<T> yLocal = yQueue_.template DeQue<T>();
            if (writeLen > 0) {
                SimpleNativePipeSync<HardEvent::MTE2_MTE3>();
                Copy2GmEx<T>(yGm_[copyOutOffset], yLocal, 1, writeLen, 0, 0);
                SimpleNativePipeSync<HardEvent::MTE3_MTE2>();
            }
            yQueue_.FreeTensor(yLocal);
        }

        // Write counts to output GM
        if constexpr (COUNT_OUT) {
            if constexpr (sizeof(DTYPE_COUNT) == sizeof(int64_t)) {
                LocalTensor<int32_t> outCount = countQueue_.template DeQue<int32_t>();
                if (writeLen > 0) {
                    Copy2GmEx<int32_t>(countGm_[copyOutOffset * DOUBLE_OFFSET], outCount, 1,
                                       writeLen * DOUBLE_OFFSET, 0, 0);
                }
                countQueue_.FreeTensor(outCount);
            } else {
                LocalTensor<int32_t> outCount = countQueue_.template DeQue<int32_t>();
                if (writeLen > 0) {
                    Copy2GmEx<int32_t>(countGm_[copyOutOffset], outCount, 1, writeLen, 0, 0);
                }
                countQueue_.FreeTensor(outCount);
            }
        }

        copyOutOffset += writeLen;
        xQueue_.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyInX(int64_t offset, int64_t copyLen)
    {
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>((copyLen) * sizeof(T)), 0, 0, 0};

        LocalTensor<T> xLocal = xQueue_.template AllocTensor<T>();
        DataCopyPad(xLocal, xGm_[offset], dataCopyParams, padParams);
        xQueue_.EnQue(xLocal);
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

    TQue<QuePosition::VECOUT, BUFFER_NUM_MULTI> yQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM_MULTI> countQueue_;

    TBuf<TPosition::VECCALC> collectingCntBuf_;
    TBuf<TPosition::VECCALC> offsetCntBuf_;
    TBuf<TPosition::VECCALC> coreMetaBuf_;
    TBuf<TPosition::VECCALC> phase1ValueBuf_;
    TBuf<TPosition::VECCALC> phase2IdxBuf_;
    TBuf<TPosition::VECCALC> shapeBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<int32_t> countGm_;
    GlobalTensor<uint64_t> shapeGm_;

    GlobalTensor<int64_t> collectNumGm_;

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
