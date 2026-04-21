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
 * \brief 多核优化方案：Phase2只计算去重个数，Phase4重新读取GM数据去重，节省workspace内存
 */

#ifndef UNIQUE_CONSECUTIVE_MULTI_CORE_KERNEL_H
#define UNIQUE_CONSECUTIVE_MULTI_CORE_KERNEL_H

#include "unique_consecutive_helper.h"

constexpr int64_t MAGIC_GM_PAGE_SIZE = 128;
constexpr int32_t BUFFER_NUM_MULTI = 1;

/**
 * @brief 多核优化的连续去重算子类
 * 多核优化方案：Phase2只计算去重个数，Phase4重新读取GM数据去重，节省workspace内存
 * @tparam T 数据类型
 * @tparam T1 比较时使用的类型
 * @tparam DTYPE_COUNT 计数输出类型
 * @tparam COUNT_OUT 是否输出计数
 * @tparam ISINT64 是否为int64类型
 */
template <typename T, typename T1, typename DTYPE_COUNT, bool COUNT_OUT, bool ISINT64>
class UniqueConsecutiveMutilCoreKerenl {
public:
    /**
     * @brief 构造函数
     * @param pipe 流水线指针
     */
    __aicore__ inline UniqueConsecutiveMutilCoreKerenl(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    /**
     * @brief 初始化函数，设置全局内存地址和流水线缓冲区
     * @param x 输入数据全局内存地址
     * @param y 输出数据全局内存地址
     * @param idx 输出索引全局内存地址
     * @param count 输出计数全局内存地址
     * @param shape_out 输出形状全局内存地址
     * @param workspace 工作空间全局内存地址
     * @param tilingData Tiling数据指针
     */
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

    /**
     * @brief 主处理流程
     * 分为收集阶段和合并阶段，最终输出去重后的数据和形状信息
     */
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

    /**
     * @brief 收集阶段处理
     * 分块读取输入数据，计算每个核的去重数量和最后一个索引
     * @param coreCollectNums 输出：当前核收集的元素个数
     * @param coreLastIdx 输出：当前核的最后一个索引
     */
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

    /**
     * @brief 计算收集数量和最后索引
     * 对输入数据进行连续去重，只统计去重后的元素个数和最后一个索引，不进行数据收集
     * @tparam TAIL_LOOP 是否为尾部循环
     * @param innerBaseCount 内部基础计数
     * @param nums 元素个数
     * @param loopOffset 循环偏移
     * @param gatherCnt 输出：收集的数量
     * @param lastIdx 输出：最后的索引
     */
    template <bool TAIL_LOOP>
    __aicore__ inline void ComputeCollectNumsAndLastIdx(
        int64_t innerBaseCount, int64_t nums, int64_t loopOffset, int64_t& gatherCnt, int64_t& lastIdx)
    {
        LocalTensor<T> xLocal = xQueue_.template DeQue<T>();
        uint64_t reduceCntValue = 0;

        if constexpr (COUNT_OUT) {
            uint64_t reduceCntIdx = 0;
            if constexpr (ISINT64) {
                LocalTensor<int32_t> countLocal = countQueue_.template AllocTensor<int32_t>();
                uint64_t alignPosition = countQueueSize_ / MIDPOINT_DIVIDER / sizeof(int32_t);
                CollectPostUniqueIdx<T, T1, TAIL_LOOP>(countLocal, xLocal, 1, nums, nums, reduceCntIdx, alignPosition);
                LocalTensor<int64_t> outCount = countLocal.template ReinterpretCast<int64_t>();
                CastAndAddsOffsets(outCount, countLocal, reduceCntIdx, alignPosition, loopOffset);
                countQueue_.EnQue(outCount);
                gatherCnt = reduceCntIdx;
                if (reduceCntIdx > 0) {
                    lastIdx = outCount.GetValue(reduceCntIdx - 1);
                }
                countQueue_.FreeTensor(outCount);
            } else {
                LocalTensor<int32_t> idxLocal = idxCopyInQueue_.template AllocTensor<int32_t>();
                CollectPostUniqueIdx<T, T1, TAIL_LOOP>(
                    idxLocal, xLocal, innerBaseCount, totalSize_, nums, reduceCntIdx, START_POSITION);
                idxCopyInQueue_.EnQue(idxLocal);
                gatherCnt = reduceCntIdx;
                if (reduceCntIdx > 0) {
                    lastIdx = static_cast<int64_t>(idxLocal.GetValue(reduceCntIdx - 1));
                }
                idxCopyInQueue_.FreeTensor(idxLocal);
            }
        } else {
            CountUniqueOnly<T, T1, TAIL_LOOP>(xLocal, nums, reduceCntValue);
            gatherCnt = reduceCntValue;
        }

        xQueue_.FreeTensor(xLocal);
    }

    /**
     * @brief 从全局内存拷贝输入数据到本地内存
     * @param offset 输入数据的偏移量
     * @param copyLen 拷贝长度
     */
    __aicore__ inline void CopyInX(int64_t offset, int64_t copyLen)
    {
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams dataCopyParams{1, static_cast<uint32_t>((copyLen) * sizeof(T)), 0, 0, 0};

        LocalTensor<T> xLocal = xQueue_.template AllocTensor<T>();
        DataCopyPad(xLocal, xGm_[offset], dataCopyParams, padParams);
        xQueue_.EnQue(xLocal);
    }

    /**
     * @brief 将收集数量和最后索引拷贝到工作空间
     * @param coreCollectNums 当前核收集的元素个数
     * @param coreLastIdx 当前核的最后一个索引
     */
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

    /**
     * @brief 计算输出偏移量和前一个核的尾部计数
     * 通过规约所有核的收集数量来计算当前核的输出偏移
     * @param yOffset 输出：当前核的输出偏移量
     * @param prevTail 输出：前一个核的尾部计数值
     * @param coreCollectNums 当前核收集的元素个数
     */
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
    }

    /**
     * @brief 从工作空间拷贝所有核的收集数量
     * @param countLocal 本地计数张量，用于存储读取的数据
     */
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

    /**
     * @brief 合并阶段处理
     * 重新读取输入数据，根据之前计算的偏移量输出去重后的数据
     * @param yOffset 输出偏移量
     * @param collectNums 收集的元素个数
     * @param prevTailCount 前一个核的尾部计数
     */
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

    /**
     * @brief 拷入数据并计算计数
     * 从队列获取输入数据，进行去重操作并输出
     * @param yOffset 输出偏移量
     * @param innerBaseCount 内部基础计数
     * @param nums 元素个数
     * @param loopOffset 循环偏移
     * @param prevTailCount 前一个核的尾部计数
     * @param isTail 是否为尾部
     */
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

    /**
     * @brief 收集唯一值
     * 对输入数据进行连续去重，收集唯一值
     * @param outTensor 输出张量
     * @param xLocal 输入张量
     * @param nums 元素个数
     * @param reduceCntValue 输出：去重后的元素个数
     * @param isTail 是否为尾部处理
     */
    __aicore__ inline void CollectUniqueValue(
        LocalTensor<T>& outTensor, LocalTensor<T>& xLocal, int64_t nums, uint64_t& reduceCntValue, bool isTail)
    {
        if (isTail) {
            CollectPostUniqueValue<T, T1, true>(outTensor, xLocal, nums, reduceCntValue);
        } else {
            CollectPostUniqueValue<T, T1, false>(outTensor, xLocal, nums, reduceCntValue);
        }
    }

    /**
     * @brief 计算并输出计数信息
     * 根据数据类型分别处理int64和int32类型的计数输出
     * @param yOffset 输出偏移量
     * @param innerBaseCount 内部基础计数
     * @param nums 元素个数
     * @param loopOffset 循环偏移
     * @param prevTailCount 前一个核的尾部计数
     * @param isTail 是否为尾部处理
     * @param xLocal 输入张量
     * @param reduceCntIdx 输出：去重后的索引个数
     */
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

    /**
     * @brief 计算并输出int64类型的计数信息
     * 收集唯一索引，转换为int64类型并计算差分作为计数输出
     * @param yOffset 输出偏移量
     * @param nums 元素个数
     * @param loopOffset 循环偏移
     * @param prevTailCount 前一个核的尾部计数
     * @param isTail 是否为尾部处理
     * @param xLocal 输入张量
     * @param reduceCntIdx 输出：去重后的索引个数
     */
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

    /**
     * @brief 计算并输出int32类型的计数信息
     * 收集唯一索引，计算差分作为计数输出
     * @param yOffset 输出偏移量
     * @param innerBaseCount 内部基础计数
     * @param nums 元素个数
     * @param prevTailCount 前一个核的尾部计数
     * @param isTail 是否为尾部处理
     * @param xLocal 输入张量
     * @param reduceCntIdx 输出：去重后的索引个数
     */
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

    /**
     * @brief 输出唯一值到全局内存
     * 将去重后的数据从本地内存拷贝到全局内存
     * @param yOffset 输出偏移量
     * @param outTensor 输出张量
     * @param xLocal 输入张量
     * @param reduceCntValue 去重后的元素个数
     */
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

    /**
     * @brief 输出形状信息到全局内存
     * 将最终结果的维度信息写入输出形状张量
     * @param dimNumValue 值张量的维度大小
     * @param dimNumIdx 索引张量的维度大小
     */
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
#endif // UNIQUE_CONSECUTIVE_MULTI_CORE_KERNEL_H