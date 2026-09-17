/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_elements_cache.h
 * \brief 支持x尾轴长度<40000的尾轴场景的scatterElements操作。支持int32/int64索引，并且支持负数索引。
 *        当x的dtype为fp16/bf16且是累加场景时，会升精度运算。其他场景均按原dtype运算。
 */

#ifndef SCATTER_ELEMENTS_CACHE_H
#define SCATTER_ELEMENTS_CACHE_H
#include "common.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
using namespace std;

/**
 * \brief ScatterElementsCacheOp
 * \tparam T: dtype of x
 * \tparam U: dtype of indices
 * \tparam V: dtype of x in ub
 * \tparam MODE: scatter_elements mode, 1: none/set, 2: add, 3: mul, 4: min, 5: max, 6: mean
 * \tparam IsScalar: whether updates is scalar
 *  MODE = 2/3/4/5/6
 *  T: half/bfloat16 V: float
 *  other cases: T = V
 */
template <typename T, typename U, typename V, const bool IsScalar>
class ScatterElementsCacheOp {
public:
    __aicore__ inline ScatterElementsCacheOp() {}

    __aicore__ inline void Init(GlobalTensor<T>& x, GlobalTensor<U>& indices, GlobalTensor<T>& updates,
                                LocalTensor<uint8_t>& allUbLocal, GM_ADDR workspace)
    {
        this->xGm = x;
        this->indicesGm = indices;
        this->updatesGm = updates;
        this->workspace = workspace;
        uint64_t xBytes = X_LOCAL_LENGTH * sizeof(V);
        if (NeedHitCount()) {
            uint64_t tailBytes = INDICES_LOCAL_LENGTH * sizeof(int64_t) + INDICES_LOCAL_LENGTH * sizeof(V) +
                                 AGG_INDICES_NUM * sizeof(int32_t) + AGG_INDICES_NUM * sizeof(uint32_t);
            this->xLocalLength = (ALL_UB_SIZE - tailBytes) / (sizeof(V) + sizeof(int32_t));
            xBytes = this->xLocalLength * sizeof(V);
            this->hitCountLocal = allUbLocal[xBytes].template ReinterpretCast<int32_t>();
            xBytes += this->xLocalLength * sizeof(int32_t);
        }

        this->xLocalTensor = allUbLocal.ReinterpretCast<V>();
        this->indicesLocalTensor = allUbLocal[xBytes].ReinterpretCast<U>();
        this->updatesLocalTensor = allUbLocal[xBytes + INDICES_LOCAL_LENGTH * sizeof(int64_t)].ReinterpretCast<V>();
        this->aggIndicesOffset = allUbLocal[xBytes + INDICES_LOCAL_LENGTH * sizeof(int64_t) +
                                            INDICES_LOCAL_LENGTH * sizeof(V)]
                                     .template ReinterpretCast<int32_t>();
        this->aggUpdatesOffset = allUbLocal[xBytes + INDICES_LOCAL_LENGTH * sizeof(int64_t) +
                                            INDICES_LOCAL_LENGTH * sizeof(V) + AGG_INDICES_NUM * sizeof(int32_t)]
                                     .template ReinterpretCast<uint32_t>();
    }

    __aicore__ inline void SetXInfo(uint64_t xDim0, uint64_t xDim1)
    {
        this->xDim0 = xDim0;
        this->xDim1 = xDim1;
    }

    __aicore__ inline void SetIndicesInfo(uint64_t indicesDim0, uint64_t indicesDim1)
    {
        this->indicesDim0 = indicesDim0;
        this->indicesDim1 = indicesDim1;
    }

    __aicore__ inline void SetUpdatesInfo(uint64_t updatesDim0, uint64_t updatesDim1)
    {
        this->updatesDim0 = updatesDim0;
        this->updatesDim1 = updatesDim1;
    }

    __aicore__ inline void SetCoreNums(int32_t coreNums) { this->coreNums = coreNums; }

    __aicore__ inline void SetExecutionPlan(uint64_t executionPlan) { this->executionPlan = executionPlan; }

    __aicore__ inline void SetModeInfo(uint64_t mode, uint64_t includeSelf)
    {
        this->mode = mode;
        this->includeSelf = includeSelf;
    }

    __aicore__ inline void Process()
    {
        if (this->UseZeroBaseWorkspaceGather()) {
            if (this->executionPlan == 2) {
                this->ProcessZeroBaseWorkspaceGather<4, 1>();
            } else {
                this->ProcessZeroBaseWorkspaceGather<4, 2>();
            }
            return;
        }
        if (this->UseZeroBaseOutputBuckets()) {
            this->ProcessZeroBaseOutputBucket();
            return;
        }
        if (this->UseZeroBaseByteDirectGm()) {
            this->ProcessZeroBaseByteDirectGm();
            return;
        }
        if (this->UseZeroBaseDirectGm()) {
            this->ProcessZeroBaseDirectGm();
            return;
        }
        if (this->indicesDim1 <= BLOCK_SIZE) {
            this->ReadAggIndicesOffset();
        }
        if constexpr (IsScalar) {
            this->ReadUpdatesValue();
        } else {
            if (this->indicesDim1 <= BLOCK_SIZE && this->updatesDim1 != this->indicesDim1) {
                this->ReadAggUpdatesOffset();
            }
        }
        this->GetCoreTasks();
        this->DoRowsScatterElements();
    }

private:
    // The workspace plan partitions source positions and output destinations
    // independently. Stage one records the final source position in each
    // source chunk; stage two takes a vector max over chunks and gathers the
    // corresponding updates. A larger source position is exactly the required
    // last-write winner, so no cross-core scatter race is introduced.
    __aicore__ inline bool UseZeroBaseWorkspaceGather() const
    {
        if constexpr (!std::is_same<U, int32_t>::value || !std::is_same<T, V>::value || IsScalar ||
                      !(std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value)) {
            return false;
        }
        const bool fourByTwo = this->executionPlan == 1 && this->coreNums == this->xDim0 * 8;
        const bool fourByOne = this->executionPlan == 2 && this->coreNums == this->xDim0 * 4;
        return (fourByTwo || fourByOne) && this->mode == SCATTER_MODE_NONE && this->includeSelf == 0 &&
               this->indicesDim1 == this->updatesDim1;
    }

    template <uint64_t kSourceChunks, uint64_t kDestinationIntervals>
    __aicore__ inline uint64_t WorkspacePositionOffset(uint64_t row, uint64_t destinationInterval, uint64_t sourceChunk,
                                                       uint64_t intervalStride) const
    {
        return ((row * kDestinationIntervals + destinationInterval) * kSourceChunks + sourceChunk) * intervalStride;
    }

    template <uint64_t kSourceChunks, uint64_t kDestinationIntervals>
    __aicore__ inline void ProcessZeroBaseWorkspaceGather()
    {
        if constexpr (!std::is_same<U, int32_t>::value || !std::is_same<T, V>::value || IsScalar ||
                      !(std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value)) {
            return;
        } else {
            constexpr uint64_t kStageOneCoresPerRow = kSourceChunks * kDestinationIntervals;
            const uint64_t intervalWidth = (this->xDim1 + kDestinationIntervals - 1) / kDestinationIntervals;
            // Workspace tables are transferred by DMA. Keep every table start
            // 32-byte aligned even when a logical destination interval is not.
            const uint64_t intervalStride = (intervalWidth + 7) / 8 * 8;
            const uint64_t sourceChunkWidth = (this->indicesDim1 + kSourceChunks - 1) / kSourceChunks;
            const uint64_t blockIdx = GetBlockIdx();
            const uint64_t row = blockIdx / kStageOneCoresPerRow;
            const uint64_t rowWorker = blockIdx - row * kStageOneCoresPerRow;
            const uint64_t destinationInterval = rowWorker / kSourceChunks;
            const uint64_t sourceChunk = rowWorker - destinationInterval * kSourceChunks;
            const uint64_t destinationStart = destinationInterval * intervalWidth;

            LocalTensor<int32_t> positionLocal = this->xLocalTensor.template ReinterpretCast<int32_t>();
            Duplicate(positionLocal, static_cast<int32_t>(-1), intervalWidth);
            PIPE_V_S();

            const uint64_t sourceStart = sourceChunk * sourceChunkWidth;
            const uint64_t sourceEnd = (sourceStart + sourceChunkWidth < this->indicesDim1) ?
                                           sourceStart + sourceChunkWidth :
                                           this->indicesDim1;
            if (sourceStart < sourceEnd) {
                this->CopyInIndices(row * this->indicesDim1 + sourceStart, sourceEnd - sourceStart);
                auto indexAddress = reinterpret_cast<__ubuf__ int32_t*>(this->indicesLocalTensor.GetPhyAddr());
                auto positionAddress = reinterpret_cast<__ubuf__ int32_t*>(positionLocal.GetPhyAddr());
                const int32_t destinationBegin = static_cast<int32_t>(destinationStart);
                const int32_t destinationEnd = static_cast<int32_t>(destinationStart + intervalWidth);
                for (uint64_t i = 0; i < sourceEnd - sourceStart; ++i) {
                    const int32_t index = indexAddress[i];
                    if (index >= destinationBegin && index < destinationEnd) {
                        positionAddress[index - destinationBegin] = static_cast<int32_t>(sourceStart + i);
                    }
                }
            }

            GlobalTensor<int32_t> workspacePositions;
            workspacePositions.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(this->workspace));
            const uint64_t workspaceOffset = this->WorkspacePositionOffset<kSourceChunks, kDestinationIntervals>(
                row, destinationInterval, sourceChunk, intervalStride);
            DataCopyExtParams positionCopy{1, static_cast<uint32_t>(intervalWidth * sizeof(int32_t)), 0, 0, 0};
            PIPE_S_MTE3();
            DataCopyPad(workspacePositions[workspaceOffset], positionLocal, positionCopy);
            PIPE_MTE3_S();
            SyncAll();

            const uint64_t outputOwners = this->xDim0 * kDestinationIntervals;
            if (blockIdx >= outputOwners) {
                return;
            }

            const uint64_t outputRow = blockIdx / kDestinationIntervals;
            const uint64_t outputInterval = blockIdx - outputRow * kDestinationIntervals;
            const uint64_t outputStart = outputInterval * intervalWidth;
            const uint64_t outputLength = (outputStart + intervalWidth <= this->xDim1) ? intervalWidth :
                                                                                         this->xDim1 - outputStart;
            for (uint64_t chunk = 0; chunk < kSourceChunks; ++chunk) {
                const uint64_t offset = this->WorkspacePositionOffset<kSourceChunks, kDestinationIntervals>(
                    outputRow, outputInterval, chunk, intervalStride);
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(intervalWidth * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(positionLocal[chunk * intervalStride], workspacePositions[offset], copyParams,
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            }
            PIPE_MTE2_S();
            for (uint64_t chunk = 1; chunk < kSourceChunks; ++chunk) {
                Max(positionLocal, positionLocal, positionLocal[chunk * intervalStride], intervalWidth);
                PipeBarrier<PIPE_V>();
            }

            constexpr uint64_t kUpdateSourceOffset = BLOCK_SIZE / sizeof(T);
            // -1 maps to the preceding aligned zero sentinel. Valid source
            // positions map to the aligned update payload without a Select.
            Adds(positionLocal, positionLocal, static_cast<int32_t>(kUpdateSourceOffset), intervalWidth);
            PipeBarrier<PIPE_V>();
            Muls(positionLocal, positionLocal, static_cast<int32_t>(sizeof(T)), intervalWidth);
            PipeBarrier<PIPE_V>();

            LocalTensor<T> updatesSource = this->updatesLocalTensor.template ReinterpretCast<T>();
            DataCopyExtParams updatesCopy{1, static_cast<uint32_t>(this->updatesDim1 * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> updatesPad{true, 0, 0, 0};
            DataCopyPad(updatesSource[kUpdateSourceOffset], this->updatesGm[outputRow * this->updatesDim1], updatesCopy,
                        updatesPad);
            PIPE_MTE2_S();
            auto updatesAddress = reinterpret_cast<__ubuf__ V*>(this->updatesLocalTensor.GetPhyAddr());
            updatesAddress[kUpdateSourceOffset - 1] = static_cast<V>(0);

            const uint64_t positionBytes = kSourceChunks * intervalStride * sizeof(int32_t);
            const uint64_t outputOffsetBytes = ((positionBytes + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
            LocalTensor<V> outputLocal = this->xLocalTensor.template ReinterpretCast<uint8_t>()[outputOffsetBytes]
                                             .template ReinterpretCast<V>();
            PIPE_S_V();
            Gather(outputLocal, this->updatesLocalTensor, positionLocal.template ReinterpretCast<uint32_t>(), 0,
                   outputLength);
            PIPE_V_S();
            DataCopyExtParams outputCopy{1, static_cast<uint32_t>(outputLength * sizeof(T)), 0, 0, 0};
            PIPE_S_MTE3();
            DataCopyPad(this->xGm[outputRow * this->xDim1 + outputStart], outputLocal, outputCopy);
            PIPE_MTE3_S();
        }
    }

    __aicore__ inline void ReadAggIndicesOffset()
    {
        GlobalTensor<int32_t> offsetGmTensor;
        offsetGmTensor.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(this->workspace));

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(AGG_INDICES_NUM * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padParams{true, 0, 0, 0};
        DataCopyPad(this->aggIndicesOffset, offsetGmTensor, copyParams, padParams);
        PIPE_MTE2_S();
    }

    __aicore__ inline void ReadAggUpdatesOffset()
    {
        GlobalTensor<uint32_t> offsetGmTensor;
        offsetGmTensor.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint32_t*>(this->workspace + AGG_INDICES_NUM * sizeof(int32_t)));

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(AGG_INDICES_NUM * sizeof(uint32_t)), 0, 0, 0};
        DataCopyPadExtParams<uint32_t> padParams{true, 0, 0, 0};
        DataCopyPad(this->aggUpdatesOffset, offsetGmTensor, copyParams, padParams);
        PIPE_MTE2_S();
    }

    __aicore__ inline void ReadUpdatesValue()
    {
        LocalTensor<T> srcLocal = this->xLocalTensor.template ReinterpretCast<T>();
        LocalTensor<V> dstLocal = this->xLocalTensor[BLOCK_SIZE].template ReinterpretCast<V>();

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        DataCopyPad(srcLocal[0], this->updatesGm[0], copyParams, padParams);
        PIPE_MTE2_S();
        if constexpr (std::is_same<T, V>::value) {
            this->updatesValue = srcLocal.GetValue(0);
        } else {
            Cast(dstLocal[0], srcLocal[0], RoundMode::CAST_NONE, 1);
            PIPE_V_S();
            this->updatesValue = dstLocal.GetValue(0);
        }
    }
    /*
     * \brief 按索引行数分核，最终计算出每个核分到的任务数和起始任务
     */
    __aicore__ inline void GetCoreTasks()
    {
        uint32_t tasks = this->indicesDim0;
        uint32_t baseTaskNum = tasks / this->coreNums;
        uint32_t remainder = tasks % this->coreNums;
        uint32_t blockIdx = GetBlockIdx();
        if (blockIdx < remainder) {
            this->coreTasks = baseTaskNum + 1;
            this->coreStartTask = blockIdx * (baseTaskNum + 1);
        } else {
            this->coreTasks = baseTaskNum;
            this->coreStartTask = remainder * (baseTaskNum + 1) + (blockIdx - remainder) * baseTaskNum;
        }
    }

    __aicore__ inline bool UseZeroBaseOutputBuckets() const
    {
        if constexpr (!std::is_same<T, V>::value || IsScalar) {
            return false;
        }
        return this->mode == SCATTER_MODE_NONE && this->includeSelf == 0 && this->coreNums > this->xDim0 &&
               this->xDim0 != 0 && this->indicesDim1 == this->updatesDim1 && this->indicesDim1 <= INDICES_LOCAL_LENGTH;
    }

    // Direct GM stores are worthwhile only when a core owns whole rows. The
    // output is zero-based, so each row can be initialized once in GM and
    // updated in source order without reading or materializing an output UB
    // tile. This keeps duplicate-index last-write semantics intact.
    __aicore__ inline bool UseZeroBaseDirectGm() const
    {
        if constexpr (!std::is_same<T, V>::value || !std::is_same<U, int32_t>::value || IsScalar ||
                      !(std::is_same<T, int16_t>::value || std::is_same<T, uint16_t>::value ||
                        std::is_same<T, int32_t>::value || std::is_same<T, uint32_t>::value ||
                        std::is_same<T, float>::value)) {
            return false;
        }
        return this->mode == SCATTER_MODE_NONE && this->includeSelf == 0 && this->xDim0 != 0 &&
               this->coreNums <= this->xDim0 && this->indicesDim1 == this->updatesDim1 &&
               this->indicesDim1 <= INDICES_LOCAL_LENGTH && (this->xDim1 <= 64 || this->indicesDim1 * 2 >= this->xDim1);
    }

    // 910B does not support GlobalTensor Fill for int8/uint8. For small,
    // dense, whole-row overwrite tasks, build the zero base in UB and issue
    // one contiguous writeback instead. Keeping the original int64 indices in
    // UB also avoids the generic int64-to-int32 normalization pipeline; the
    // source-ordered scalar stores retain duplicate-index last-write semantics.
    __aicore__ inline bool UseZeroBaseByteDirectGm() const
    {
        if constexpr (!std::is_same<T, V>::value || !std::is_same<U, int64_t>::value || IsScalar ||
                      !(std::is_same<T, int8_t>::value || std::is_same<T, uint8_t>::value)) {
            return false;
        }
        return this->mode == SCATTER_MODE_NONE && this->includeSelf == 0 && this->xDim0 != 0 &&
               this->xDim0 <= this->coreNums && this->indicesDim1 == this->updatesDim1 &&
               this->indicesDim1 <= INDICES_LOCAL_LENGTH && this->xDim1 <= 256 && this->indicesDim1 * 2 >= this->xDim1;
    }

    __aicore__ inline void ProcessZeroBaseByteDirectGm()
    {
        if constexpr (!std::is_same<T, V>::value || !std::is_same<U, int64_t>::value || IsScalar ||
                      !(std::is_same<T, int8_t>::value || std::is_same<T, uint8_t>::value)) {
            return;
        } else {
            this->GetCoreTasks();
            for (uint64_t task = 0; task < this->coreTasks; ++task) {
                const uint64_t row = this->coreStartTask + task;
                this->ZeroFillByteOutputRow(row);

                DataCopyExtParams indexCopy{1, static_cast<uint32_t>(this->indicesDim1 * sizeof(U)), 0, 0, 0};
                DataCopyPadExtParams<U> indexPad{true, 0, 0, 0};
                DataCopyPad(this->indicesLocalTensor, this->indicesGm[row * this->indicesDim1], indexCopy, indexPad);
                this->CopyInupdates(row * this->updatesDim1, this->updatesDim1);

                auto indicesAddress = reinterpret_cast<__ubuf__ U*>(this->indicesLocalTensor.GetPhyAddr());
                auto updatesAddress = reinterpret_cast<__ubuf__ V*>(this->updatesLocalTensor.GetPhyAddr());
                auto outputAddress = reinterpret_cast<__gm__ T*>(this->xGm.GetPhyAddr(row * this->xDim1));
                for (uint64_t i = 0; i < this->indicesDim1; ++i) {
                    int64_t index = static_cast<int64_t>(indicesAddress[i]);
                    index = index < 0 ? index + static_cast<int64_t>(this->xDim1) : index;
                    outputAddress[index] = updatesAddress[i];
                }
            }
        }
    }

    __aicore__ inline void ZeroFillByteOutputRow(uint64_t row)
    {
        if constexpr (std::is_same<T, int8_t>::value || std::is_same<T, uint8_t>::value) {
            // Fill supports uint16_t on 910B. Pairing bytes avoids the UB
            // staging copy for even-width rows while keeping odd tails on the
            // conservative path to avoid touching the next row.
            if ((this->xDim1 & 1U) == 0) {
                GlobalTensor<uint16_t> outputPairs;
                outputPairs.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(this->xGm.GetPhyAddr(row * this->xDim1)),
                                            this->xDim1 / 2);
                AscendC::Fill(outputPairs, this->xDim1 / 2, static_cast<uint16_t>(0));
                PIPE_MTE3_S();
                return;
            }
        }
        this->ZeroFillX(this->xDim1);
        PIPE_V_S();
        DataCopyExtParams zeroCopy{1, static_cast<uint32_t>(this->xDim1 * sizeof(T)), 0, 0, 0};
        DataCopyPad(this->xGm[row * this->xDim1], this->xLocalTensor, zeroCopy);
        PIPE_MTE3_S();
    }

    __aicore__ inline void ProcessZeroBaseDirectGm()
    {
        if constexpr (!std::is_same<T, V>::value || !std::is_same<U, int32_t>::value || IsScalar ||
                      !(std::is_same<T, int16_t>::value || std::is_same<T, uint16_t>::value ||
                        std::is_same<T, int32_t>::value || std::is_same<T, uint32_t>::value ||
                        std::is_same<T, float>::value)) {
            return;
        } else {
            this->GetCoreTasks();
            for (uint64_t task = 0; task < this->coreTasks; ++task) {
                const uint64_t row = this->coreStartTask + task;
                GlobalTensor<T> outputRow;
                outputRow.SetGlobalBuffer(this->xGm.GetPhyAddr(row * this->xDim1), this->xDim1);
                AscendC::Fill(outputRow, this->xDim1, static_cast<T>(0));
                PIPE_MTE3_S();
            }

            for (uint64_t task = 0; task < this->coreTasks; ++task) {
                const uint64_t row = this->coreStartTask + task;
                this->CopyInIndices(row * this->indicesDim1, this->indicesDim1);
                this->CopyInupdates(row * this->updatesDim1, this->updatesDim1);

                auto indicesAddress = reinterpret_cast<__ubuf__ int32_t*>(this->indicesLocalTensor.GetPhyAddr());
                auto updatesAddress = reinterpret_cast<__ubuf__ V*>(this->updatesLocalTensor.GetPhyAddr());
                auto outputAddress = reinterpret_cast<__gm__ T*>(this->xGm.GetPhyAddr(row * this->xDim1));
                for (uint64_t i = 0; i < this->indicesDim1; ++i) {
                    outputAddress[indicesAddress[i]] = updatesAddress[i];
                }
            }
        }
    }

    // A bucket owns a contiguous output interval. It scans the complete source
    // row in order, so duplicate-index overwrite semantics remain unchanged
    // while independent output buckets can execute on separate AIV cores.
    __aicore__ inline void ProcessZeroBaseOutputBucket()
    {
        if constexpr (!std::is_same<T, V>::value || IsScalar) {
            return;
        } else {
            const uint64_t bucketsPerRow = this->coreNums / this->xDim0;
            const uint64_t blockIdx = GetBlockIdx();
            const uint64_t row = blockIdx / bucketsPerRow;
            const uint64_t bucket = blockIdx - row * bucketsPerRow;
            const uint64_t alignElements = BLOCK_SIZE / sizeof(V);
            const uint64_t rawBucketWidth = (this->xDim1 + bucketsPerRow - 1) / bucketsPerRow;
            const uint64_t bucketWidth = ((rawBucketWidth + alignElements - 1) / alignElements) * alignElements;
            const uint64_t bucketStart = bucket * bucketWidth;
            if (row >= this->xDim0 || bucketStart >= this->xDim1) {
                return;
            }
            const uint64_t bucketLength = (bucketStart + bucketWidth <= this->xDim1) ? bucketWidth :
                                                                                       this->xDim1 - bucketStart;

            this->ZeroFillX(bucketLength);
            PIPE_V_S();
            this->CopyInIndices(row * this->indicesDim1, this->indicesDim1);
            this->CopyInupdates(row * this->updatesDim1, this->updatesDim1);

            auto indicesAddress = reinterpret_cast<__ubuf__ int32_t*>(this->indicesLocalTensor.GetPhyAddr());
            auto updatesAddress = reinterpret_cast<__ubuf__ V*>(this->updatesLocalTensor.GetPhyAddr());
            auto outputAddress = reinterpret_cast<__ubuf__ V*>(this->xLocalTensor.GetPhyAddr());
            const int32_t begin = static_cast<int32_t>(bucketStart);
            const int32_t end = static_cast<int32_t>(bucketStart + bucketLength);
            for (uint64_t i = 0; i < this->indicesDim1; ++i) {
                const int32_t index = *(indicesAddress + i);
                if (index >= begin && index < end) {
                    *(outputAddress + index - begin) = *(updatesAddress + i);
                }
            }

            DataCopyExtParams copyParams{1, static_cast<uint32_t>(bucketLength * sizeof(T)), 0, 0, 0};
            PIPE_S_MTE3();
            DataCopyPad(this->xGm[row * this->xDim1 + bucketStart], this->xLocalTensor, copyParams);
            PIPE_MTE3_S();
        }
    }

    __aicore__ inline void CopyInupdatesRows(uint64_t mteStart, uint64_t nums, uint64_t rowMteMode)
    {
        LocalTensor<T> dstUbLocal;
        if constexpr (std::is_same<T, V>::value) {
            dstUbLocal = this->updatesLocalTensor;
        } else {
            dstUbLocal = this->updatesLocalTensor[INDICES_LOCAL_LENGTH / BUFFER_NUM].template ReinterpretCast<T>();
        }

        if (rowMteMode == 1) {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(this->indicesDim1 * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
            uint64_t aligned = BLOCK_SIZE / sizeof(T);
            uint64_t indicesDim1Aligned = ((this->indicesDim1 + aligned - 1) / aligned) * aligned;
            for (uint64_t i = 0; i < nums; i++) {
                DataCopyPad(dstUbLocal[i * indicesDim1Aligned], this->updatesGm[mteStart + i * this->updatesDim1],
                            copyParams, padParams);
            }
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(nums * this->updatesDim1 * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
            DataCopyPad(dstUbLocal, this->updatesGm[mteStart], copyParams, padParams);
        }

        PIPE_MTE2_S();
        if constexpr (!std::is_same<T, V>::value) {
            if (rowMteMode == 1) {
                uint64_t aligned = BLOCK_SIZE / sizeof(T);
                uint64_t indicesDim1Aligned = ((this->indicesDim1 + aligned - 1) / aligned) * aligned;
                Cast(this->updatesLocalTensor, dstUbLocal, RoundMode::CAST_NONE, nums * indicesDim1Aligned);
            } else {
                Cast(this->updatesLocalTensor, dstUbLocal, RoundMode::CAST_NONE, nums * this->updatesDim1);
            }
            PIPE_V_S();
        }
    }

    __aicore__ inline void ZeroFillX(uint64_t elements)
    {
        if constexpr (std::is_same<V, half>::value || std::is_same<V, bfloat16_t>::value ||
                      std::is_same<V, int16_t>::value || std::is_same<V, uint16_t>::value ||
                      std::is_same<V, int32_t>::value || std::is_same<V, uint32_t>::value ||
                      std::is_same<V, float>::value) {
            Duplicate(this->xLocalTensor, static_cast<V>(0), elements);
        } else if constexpr (std::is_same<V, int8_t>::value || std::is_same<V, uint8_t>::value) {
            auto xU16 = this->xLocalTensor.template ReinterpretCast<uint16_t>();
            Duplicate(xU16, static_cast<uint16_t>(0), (elements + 1) / 2);
        } else {
            auto xU32 = this->xLocalTensor.template ReinterpretCast<uint32_t>();
            Duplicate(xU32, static_cast<uint32_t>(0), elements * 2);
        }
    }

    __aicore__ inline void CopyInXRows(uint64_t startTask, uint64_t tasks)
    {
        const uint64_t elements = tasks * this->xDim1;
        if (this->mode == SCATTER_MODE_NONE && this->includeSelf == 0) {
            // include_self=false has no old-output dependency. Build the
            // zero base in UB rather than reading a row which is discarded.
            this->ZeroFillX(elements);
            PIPE_V_S();
            return;
        }
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(tasks * this->xDim1 * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        uint64_t src = startTask * this->xDim1;
        LocalTensor<T> dstUbLocal;
        if constexpr (std::is_same<T, V>::value) {
            dstUbLocal = this->xLocalTensor;
        } else {
            dstUbLocal = this->xLocalTensor[this->xLocalLength / 2].template ReinterpretCast<T>();
        }
        DataCopyPad(dstUbLocal, this->xGm[src], copyParams, padParams);
        PIPE_MTE2_S();
        if constexpr (!std::is_same<T, V>::value) {
            Cast(this->xLocalTensor, dstUbLocal, RoundMode::CAST_NONE, elements);
            PIPE_V_S();
        }
        this->InitHitCount(elements);
    }

    __aicore__ inline void CopyOutXRows(uint64_t startTask, uint64_t tasks)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(tasks * this->xDim1 * sizeof(T)), 0, 0, 0};
        uint64_t dst = startTask * this->xDim1;
        LocalTensor<T> srcUbLocal;
        if constexpr (std::is_same<T, V>::value) {
            srcUbLocal = this->xLocalTensor;
        } else {
            srcUbLocal = this->xLocalTensor.template ReinterpretCast<T>();
            Cast(srcUbLocal, this->xLocalTensor, RoundMode::CAST_RINT, tasks * this->xDim1);
            PIPE_V_S();
        }

        DataCopyPad(this->xGm[dst], srcUbLocal, copyParams);
        PIPE_MTE3_S();
    }

    __aicore__ inline void CopyInIndices(uint64_t mteStart, uint64_t mteNums)
    { // 入参单位都是元素
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(mteNums * sizeof(U)), 0, 0, 0};
        DataCopyPadExtParams<U> padParams{true, 0, 0, 0};
        DataCopyPad(this->indicesLocalTensor, this->indicesGm[mteStart], copyParams, padParams);
        // linear indices
        PIPE_MTE2_S();
        LocalTensor<int32_t> indicesInt32;
        if constexpr (std::is_same<U, int64_t>::value) {
            // int32类型索引放在后半部分
            Cast(this->indicesLocalTensor.template ReinterpretCast<int32_t>(), this->indicesLocalTensor,
                 RoundMode::CAST_NONE, mteNums);
            PipeBarrier<PIPE_V>();
            indicesInt32 = this->indicesLocalTensor.template ReinterpretCast<int32_t>()[INDICES_LOCAL_LENGTH];
            auto aligned = BLOCK_SIZE / sizeof(int32_t);
            auto mteNumsAligned = ((mteNums + aligned - 1) / aligned) * aligned;
            DataCopy(indicesInt32, this->indicesLocalTensor.template ReinterpretCast<int32_t>(),
                     mteNumsAligned); // 接口仅支持元素个数对齐
            PipeBarrier<PIPE_V>();
        } else {
            // int32类型索引放在前半部分
            indicesInt32 = this->indicesLocalTensor;
        }
        // 以下代码用于负数索引转正数
        LocalTensor<int32_t> indicesTemp;
        if constexpr (std::is_same<U, int32_t>::value) {
            // temp放在后半部分
            indicesTemp = this->indicesLocalTensor[INDICES_LOCAL_LENGTH];
        } else {
            // temp放在前半部分
            indicesTemp = this->indicesLocalTensor.template ReinterpretCast<int32_t>();
        }
        // 右移31位，负数索引结果为-1，正数索引结果为0
        ShiftRight(indicesTemp, indicesInt32, 31, static_cast<int>(mteNums));
        PipeBarrier<PIPE_V>();
        // 乘以边界值
        Muls(indicesTemp, indicesTemp, static_cast<int>(this->xDim1), static_cast<int>(mteNums));
        PipeBarrier<PIPE_V>();
        // 负数索引加上边界值
        Sub(indicesInt32, indicesInt32, indicesTemp, static_cast<int>(mteNums));
        PipeBarrier<PIPE_V>();
        if constexpr (std::is_same<U, int64_t>::value) {
            Cast(this->indicesLocalTensor, indicesInt32, RoundMode::CAST_NONE, mteNums);
        }
        PIPE_V_S();
    }

    __aicore__ inline void CopyInupdates(uint64_t mteStart, uint16_t mteNums)
    { // 入参单位都是元素
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(mteNums * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        LocalTensor<T> updatesUbLocal;
        if constexpr (std::is_same<T, V>::value) {
            updatesUbLocal = this->updatesLocalTensor;
        } else {
            updatesUbLocal = this->updatesLocalTensor[INDICES_LOCAL_LENGTH / 2].template ReinterpretCast<T>();
        }

        DataCopyPad(updatesUbLocal, this->updatesGm[mteStart], copyParams, padParams);
        PIPE_MTE2_S();
        if constexpr (!std::is_same<T, V>::value) {
            Cast(this->updatesLocalTensor, updatesUbLocal, RoundMode::CAST_NONE, mteNums);
            PIPE_V_S();
        }
    }

    __aicore__ inline void GetRowsIndicesAggParams(uint64_t& mteNums, uint64_t& rowMteMode)
    {
        if (this->indicesDim1 == this->updatesDim1) {
            // 都批量搬运
            mteNums = INDICES_LOCAL_LENGTH / this->indicesDim1;
        } else {
            if (this->updatesDim1 > BLOCK_SIZE) {
                // updates循环搬运，每次搬indicesDim1长, 在ub上是对齐的indicesDim1Aligned
                uint64_t aligned = BLOCK_SIZE / sizeof(T);
                uint64_t indicesDim1Aligned = ((this->indicesDim1 + aligned - 1) / aligned) * aligned;
                mteNums = INDICES_LOCAL_LENGTH / indicesDim1Aligned;
                rowMteMode = 1;
            } else {
                // updates批量搬运
                mteNums = INDICES_LOCAL_LENGTH / this->updatesDim1;
                rowMteMode = MTE_UPDATES_MODE;
            }
        }
    }

    __aicore__ inline void DoRowsScatterElements()
    {
        this->aggTasks = this->xLocalLength / this->xDim1;
        if (this->aggTasks == 0) {
            return;
        }
        this->aggTimes = this->coreTasks / this->aggTasks;
        this->aggLeftTasks = this->coreTasks - this->aggTimes * this->aggTasks;

        for (uint64_t i = 0; i <= this->aggTimes; i++) {
            if (i == this->aggTimes && this->aggLeftTasks == 0) {
                break;
            }
            uint64_t tasks = (i == this->aggTimes ? this->aggLeftTasks : this->aggTasks);
            uint64_t startTask = this->coreStartTask + i * this->aggTasks;
            this->CopyInXRows(startTask, tasks);
            if (this->indicesDim1 > INDICES_LOCAL_LENGTH) {
                this->DoRowsScatterElementsSliceIndices(startTask, tasks);
            } else {
                this->DoRowsScatterElementsAggIndices(startTask, tasks);
            }
            PIPE_V_S();
            PIPE_S_MTE3();
            PIPE_S_V();
            this->CalcMeanValue(tasks * this->xDim1);
            this->CopyOutXRows(startTask, tasks);
        }
        PIPE_MTE3_S();
    }

    __aicore__ inline void DoRowsScatterElementsSliceIndices(uint64_t startTask, uint64_t tasks)
    {
        // 行内切块
        uint64_t sliceBlockNums = this->indicesDim1 / INDICES_LOCAL_LENGTH;
        uint64_t leftIndicesNums = this->indicesDim1 - sliceBlockNums * INDICES_LOCAL_LENGTH;
        for (uint64_t i = 0; i <= sliceBlockNums; i++) {
            if (i == sliceBlockNums && leftIndicesNums == 0) {
                break;
            }
            uint64_t indicesNums = (i == sliceBlockNums ? leftIndicesNums : INDICES_LOCAL_LENGTH);
            // 处理tasks
            for (uint64_t j = 0; j < tasks; j++) {
                uint64_t mteStart = (startTask + j) * this->indicesDim1 + i * INDICES_LOCAL_LENGTH;
                this->CopyInIndices(mteStart, indicesNums);
                mteStart = (startTask + j) * this->updatesDim1 + i * INDICES_LOCAL_LENGTH;
                if constexpr (!IsScalar) {
                    this->CopyInupdates(mteStart, indicesNums);
                }
                PIPE_MTE2_S();
                // 处理每个索引
                this->DoScatterElementsOneByOne(0, indicesNums, 0, j * this->xDim1);
                PIPE_S_MTE2();
            }
        }
    }

    template <typename DataType>
    __aicore__ inline void LoadCache8(__ubuf__ DataType* ubAddress, uint64_t baseOffset, DataType* cache)
    {
        uint32_t idx = 0, off = 0;
        cache[idx++] = *(ubAddress + baseOffset + off++);
        cache[idx++] = *(ubAddress + baseOffset + off++);
        cache[idx++] = *(ubAddress + baseOffset + off++);
        cache[idx++] = *(ubAddress + baseOffset + off++);
        cache[idx++] = *(ubAddress + baseOffset + off++);
        cache[idx++] = *(ubAddress + baseOffset + off++);
        cache[idx++] = *(ubAddress + baseOffset + off++);
        cache[idx++] = *(ubAddress + baseOffset + off++);
    }

    __aicore__ inline void InitHitCount(uint64_t count)
    {
        if (NeedHitCount()) {
            for (uint64_t i = 0; i < count; i++) {
                this->hitCountLocal.SetValue(i, 0);
            }
        }
    }

    __aicore__ inline void CalcMeanValue(uint64_t count)
    {
        if constexpr (!(std::is_same<V, half>::value || std::is_same<V, bfloat16_t>::value ||
                        std::is_same<V, double>::value)) {
            if (this->mode == SCATTER_MODE_MEAN) {
                for (uint64_t i = 0; i < count; i++) {
                    int32_t hitCount = this->hitCountLocal.GetValue(i);
                    if (hitCount == 0) {
                        continue;
                    }
                    int32_t divisor = this->includeSelf != 0 ? hitCount + 1 : hitCount;
                    this->xLocalTensor.SetValue(i, MeanDivideValue<V>(this->xLocalTensor.GetValue(i), divisor));
                }
            }
        }
    }

    __aicore__ inline void ScatterSetValue(__ubuf__ V* xUbAddress, __ubuf__ int32_t* hitCountAddress,
                                           int32_t indexValue, V value)
    {
        if constexpr (std::is_same<V, double>::value) {
            *(xUbAddress + indexValue) = value;
        } else {
            if (this->mode == SCATTER_MODE_NONE) {
                *(xUbAddress + indexValue) = value;
            } else {
                if constexpr (std::is_same<V, half>::value || std::is_same<V, bfloat16_t>::value) {
                    return;
                } else {
                    int32_t hitCount = *(hitCountAddress + indexValue);
                    *(hitCountAddress + indexValue) = hitCount + 1;
                    bool useUpdateOnly = this->includeSelf == 0 && hitCount == 0;
                    V inputValue = *(xUbAddress + indexValue);
                    if (useUpdateOnly) {
                        *(xUbAddress + indexValue) = value;
                    } else if (this->mode == SCATTER_MODE_ADD || this->mode == SCATTER_MODE_MEAN) {
                        *(xUbAddress + indexValue) = static_cast<V>(inputValue + value);
                    } else if (this->mode == SCATTER_MODE_MUL) {
                        *(xUbAddress + indexValue) = static_cast<V>(inputValue * value);
                    } else if (this->mode == SCATTER_MODE_MIN) {
                        *(xUbAddress + indexValue) = inputValue < value ? inputValue : value;
                    } else if (this->mode == SCATTER_MODE_MAX) {
                        *(xUbAddress + indexValue) = inputValue > value ? inputValue : value;
                    }
                }
            }
        }
    }

    __aicore__ inline void DoScatterElementsOneByOne(uint64_t indicesStart, uint64_t indicesNums, uint64_t updatesStart,
                                                     uint64_t xStart)
    {
        auto indicesUbAddress = reinterpret_cast<__ubuf__ U*>(this->indicesLocalTensor.GetPhyAddr(indicesStart));
        auto updatesUbAddress = reinterpret_cast<__ubuf__ V*>(this->updatesLocalTensor.GetPhyAddr(updatesStart));
        auto xUbAddress = reinterpret_cast<__ubuf__ V*>(this->xLocalTensor.GetPhyAddr(xStart));
        __ubuf__ int32_t* hitCountAddress = nullptr;
        if (NeedHitCount()) {
            hitCountAddress = reinterpret_cast<__ubuf__ int32_t*>(this->hitCountLocal.GetPhyAddr(xStart));
        }
        U indicesCache[LOOP_UNROLL_SIZE];
        V updatesCache[LOOP_UNROLL_SIZE];
        uint64_t staticTimes = indicesNums / LOOP_UNROLL_SIZE;
        for (uint64_t i = 0; i < staticTimes; i++) {
            uint64_t baseOffset = i * LOOP_UNROLL_SIZE;
            this->LoadCache8(indicesUbAddress, baseOffset, indicesCache);
            if constexpr (!IsScalar) {
                this->LoadCache8(updatesUbAddress, baseOffset, updatesCache);
            }
            for (uint64_t k = 0; k < LOOP_UNROLL_SIZE; k++) {
                int32_t indexValue = indicesCache[k];
                V value = this->updatesValue;
                if constexpr (!IsScalar) {
                    value = updatesCache[k];
                }
                this->ScatterSetValue(xUbAddress, hitCountAddress, indexValue, value);
            }
        }

        for (uint64_t i = staticTimes * LOOP_UNROLL_SIZE; i < indicesNums; i++) {
            int32_t indexValue = *(indicesUbAddress + i);
            V value = this->updatesValue;
            if constexpr (!IsScalar) {
                value = *(updatesUbAddress + i);
            }
            this->ScatterSetValue(xUbAddress, hitCountAddress, indexValue, value);
        }
    }

    __aicore__ inline void DoRowsScatterElementsAggIndices(uint64_t startTask, uint64_t tasks)
    {
        uint64_t mteNums = 0; // 一次搬入多少行
        uint64_t rowMteMode = 0;
        this->GetRowsIndicesAggParams(mteNums, rowMteMode);

        // 对tasks做分块，一次搬入mteNums行。
        uint64_t mteTimes = tasks / mteNums;
        uint64_t leftNums = tasks - mteTimes * mteNums;
        for (uint64_t i = 0; i <= mteTimes; i++) {
            if (i == mteTimes && leftNums == 0) {
                break;
            }
            uint64_t nums = (i == mteTimes ? leftNums : mteNums);
            uint64_t mteStart = (startTask + i * mteNums) * this->indicesDim1;
            this->CopyInIndices(mteStart, nums * this->indicesDim1);
            mteStart = (startTask + i * mteNums) * this->updatesDim1;
            if constexpr (!IsScalar) {
                this->CopyInupdatesRows(mteStart, nums, rowMteMode);
            }
            PIPE_MTE2_S();
            this->ScatterElementsRowsInUb(nums, rowMteMode, i * mteNums);
            PIPE_S_MTE2();
        }
    }

    __aicore__ inline void AggregateIndices(uint64_t indicesStart, uint64_t aggRowNums)
    {
        if constexpr (std::is_same<U, int32_t>::value) {
            Add(this->indicesLocalTensor[indicesStart], this->indicesLocalTensor[indicesStart], this->aggIndicesOffset,
                aggRowNums * this->indicesDim1);
        } else {
            auto indicesLocalInt32 = this->indicesLocalTensor[indicesStart].template ReinterpretCast<int32_t>();
            Cast(indicesLocalInt32, this->indicesLocalTensor[indicesStart], RoundMode::CAST_NONE,
                 aggRowNums * this->indicesDim1);
            PipeBarrier<PIPE_V>();
            auto
                indicesLocalInt32Left = this->indicesLocalTensor[indicesStart + HALF_BYTE_ALIGNMENT * this->indicesDim1]
                                            .template ReinterpretCast<int32_t>();
            DataCopy(indicesLocalInt32Left, indicesLocalInt32, aggRowNums * this->indicesDim1);
            PipeBarrier<PIPE_V>();
            Add(indicesLocalInt32Left, indicesLocalInt32Left, this->aggIndicesOffset, aggRowNums * this->indicesDim1);
            PipeBarrier<PIPE_V>();
            Cast(this->indicesLocalTensor[indicesStart], indicesLocalInt32Left, RoundMode::CAST_NONE,
                 aggRowNums * this->indicesDim1);
        }
        PIPE_V_S();
    }

    __aicore__ inline void ProcessAggRows(uint64_t rowNums, uint64_t xStartRow, uint64_t updatesStride)
    {
        constexpr uint64_t aggRowNums = BLOCK_SIZE;
        uint32_t aggTimes = rowNums / aggRowNums;
        for (uint32_t i = 0; i < aggTimes; i++) {
            uint64_t indicesStart = i * aggRowNums * this->indicesDim1;
            this->AggregateIndices(indicesStart, aggRowNums);

            if constexpr (!IsScalar) {
                if (this->indicesDim1 != this->updatesDim1) {
                    uint64_t updatesStart = i * aggRowNums * updatesStride;
                    Gather(this->updatesLocalTensor[updatesStart], this->updatesLocalTensor[updatesStart],
                           this->aggUpdatesOffset, 0, aggRowNums * this->indicesDim1);
                    PIPE_V_S();
                }
            }
            this->DoScatterElementsOneByOne(indicesStart, aggRowNums * this->indicesDim1,
                                            i * aggRowNums * updatesStride, (xStartRow + i * aggRowNums) * this->xDim1);
        }

        uint32_t aggLeft = rowNums % aggRowNums;
        for (uint64_t i = 0; i < aggLeft; i++) {
            this->DoScatterElementsOneByOne((aggTimes * aggRowNums + i) * this->indicesDim1, this->indicesDim1,
                                            (aggTimes * aggRowNums + i) * updatesStride,
                                            (xStartRow + aggTimes * aggRowNums + i) * this->xDim1);
        }
    }

    __aicore__ inline void ProcessSimpleRows(uint64_t rowNums, uint64_t xStartRow, uint64_t updatesStride)
    {
        for (uint64_t i = 0; i < rowNums; i++) {
            this->DoScatterElementsOneByOne(i * this->indicesDim1, this->indicesDim1, i * updatesStride,
                                            (xStartRow + i) * this->xDim1);
        }
    }

    __aicore__ inline void ScatterElementsRowsInUb(uint64_t rowNums, uint64_t rowMteMode, uint64_t xStartRow)
    {
        if (rowMteMode == 0 || rowMteMode == MTE_UPDATES_MODE) {
            if constexpr (std::is_same<T, float>::value || std::is_same<T, int32_t>::value ||
                          std::is_same<T, bfloat16_t>::value || std::is_same<T, half>::value) {
                if (this->indicesDim1 <= BLOCK_SIZE) {
                    this->ProcessAggRows(rowNums, xStartRow, this->updatesDim1);
                    return;
                }
            }
            this->ProcessSimpleRows(rowNums, xStartRow, this->updatesDim1);
        } else if (rowMteMode == 1) {
            uint64_t aligned = BLOCK_SIZE / sizeof(T);
            uint64_t updatesUbSize = ((this->indicesDim1 + aligned - 1) / aligned) * aligned;

            if constexpr (std::is_same<T, float>::value || std::is_same<T, int32_t>::value ||
                          std::is_same<T, bfloat16_t>::value || std::is_same<T, half>::value) {
                if (this->indicesDim1 <= BLOCK_SIZE) {
                    this->ProcessAggRows(rowNums, xStartRow, updatesUbSize);
                    return;
                }
            }
            this->ProcessSimpleRows(rowNums, xStartRow, updatesUbSize);
        }
    }

    __aicore__ inline bool NeedHitCount() const
    {
        return this->mode >= SCATTER_MODE_REDUCTION_BEGIN && this->mode <= SCATTER_MODE_REDUCTION_END;
    }

private:
    LocalTensor<U> indicesLocalTensor;
    LocalTensor<V> updatesLocalTensor, xLocalTensor;
    LocalTensor<int32_t> hitCountLocal, aggIndicesOffset;
    LocalTensor<uint32_t> aggUpdatesOffset;

    GlobalTensor<U> indicesGm;
    GlobalTensor<T> updatesGm, xGm;
    GM_ADDR workspace;

    int32_t coreNums = 0; // 传入的可用核数
    uint64_t xDim0 = 0, xDim1 = 0;
    uint64_t indicesDim0 = 0, indicesDim1 = 0;
    uint64_t updatesDim0 = 0, updatesDim1 = 0;
    uint64_t coreStartTask = 0, coreTasks = 0;
    uint64_t aggTasks = 0, aggTimes = 0, aggLeftTasks = 0;
    uint64_t mode = 1;
    uint64_t includeSelf = 1;
    uint64_t executionPlan = 0;

    V updatesValue = 0;
    uint64_t xLocalLength = X_LOCAL_LENGTH;
};
} // namespace ScatterElementsV2NS
#endif
