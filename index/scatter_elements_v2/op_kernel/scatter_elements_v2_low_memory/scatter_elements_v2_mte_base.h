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
 * \file scatter_elements_v2_mte_base.h
 * \brief tasks超多，走这个。dim上x大走直接搬出（因为原本性能差）。（漏tasks少，dim上x小，但dim上indices大）
 */

#ifndef SCATTER_ELEMENTS_MTE_BASE_H
#define SCATTER_ELEMENTS_MTE_BASE_H
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
constexpr uint64_t INDICES_LOCAL_LENGTH = 4096;

template <typename T, typename U>
class ScatterElementsMteBase {
public:
    __aicore__ inline ScatterElementsMteBase() {}

    __aicore__ inline void Init(GlobalTensor<T>& x, GlobalTensor<U>& indices,
                                GlobalTensor<T>& updates, LocalTensor<uint8_t>& allUbLocal) {
        this->xGm = x;
        this->indicesGm = indices;
        this->updatesGm = updates;
        // ub内存分配
        this->indicesLocalTensor = allUbLocal.ReinterpretCast<int32_t>();
        this->updatesLocalTensor = allUbLocal[INDICES_LOCAL_LENGTH * sizeof(U)].ReinterpretCast<T>();
    }

    __aicore__ inline void SetXInfo(uint64_t xDim0, uint64_t xDim1) {
        this->xDim0 = xDim0;
        this->xDim1 = xDim1;
    }

    __aicore__ inline void SetIndicesInfo(uint64_t indicesDim0, uint64_t indicesDim1) {
        this->indicesDim0 = indicesDim0;
        this->indicesDim1 = indicesDim1;
    }

    __aicore__ inline void SetUpdatesInfo(uint64_t updatesDim0, uint64_t updatesDim1) {
        this->updatesDim0 = updatesDim0;
        this->updatesDim1 = updatesDim1;
    }

    __aicore__ inline void SetCoreNums(int32_t coreNums) {
        this->coreNums = coreNums;
    }

    __aicore__ inline void Process() {
        this->GetTaskInfo();
        for (uint64_t i = 0; i <= this->tasksBlocks; i++) {
            // 一个循环处理taskBlockSize行索引。
            if (i == this->tasksBlocks && this->tasksLeft == 0) {
                break;
            }
            uint64_t tasks = (i == this->tasksBlocks ? this->tasksLeft : this->tasksBlockSize);
            uint64_t startTask = this->coreStartTask + i * this->tasksBlockSize;
            this->ProcessTasksBlock(tasks, startTask);
        }
    }

    __aicore__ inline void ProcessTasksBlock(uint64_t tasks, uint64_t startTask) {
        for (uint64_t i = 0; i <= this->rowBlocks; i++) {
            if (i == this->rowBlocks && this->rowLeft == 0) {
                break;
            }
            uint64_t blockSize = (i == this->rowBlocks ? this->rowLeft : this->rowBlockSize);
            uint64_t startBlock = i * this->rowBlockSize; 
            this->CopyInIndices(tasks, startTask, blockSize, startBlock);
            this->PIPE_MTE2_S();
            this->PretreatIndices(blockSize, ((tasks + 8 - 1) / 8) * 8); // rows * cols -> cols * rows
            this->PIPE_V_S();
            this->CopyInUpdates(tasks, startTask, blockSize, startBlock);
            this->PIPE_MTE2_S();
            
            this->CopyOutUpdates(tasks, startTask, blockSize, startBlock);
            this->PIPE_MTE3_S();
        }
    }

    __aicore__ inline void CopyOutUpdates(uint64_t rows, uint64_t startRow, uint64_t cols, uint64_t startCol) {
        // todo: 合行先不做
        uint64_t aligned = 32 / sizeof(int32_t);
        uint64_t indicesStride = ((cols + aligned - 1) / aligned) * aligned;
        aligned = 32 / sizeof(T);
        uint64_t updatesStride = cols * aligned;
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)),0, 0, 0};
        if (rows == 16) {
            for (uint64_t i = 0; i < cols; i++) {
                int32_t indicesCache [8];
                auto indicesUbAddress = reinterpret_cast<__ubuf__ int32_t *>(this->indicesLocalTensor.GetPhyAddr(0));
                auto xGmAddress = reinterpret_cast<__gm__ T*>(this->xGm.GetPhyAddr(0));
                indicesCache[0] = *(indicesUbAddress + (i * rows + 0));
                indicesCache[1] = *(indicesUbAddress + (i * rows + 1));
                indicesCache[2] = *(indicesUbAddress + (i * rows + 2));
                indicesCache[3] = *(indicesUbAddress + (i * rows + 3));
                indicesCache[4] = *(indicesUbAddress + (i * rows + 4));
                indicesCache[5] = *(indicesUbAddress + (i * rows + 5));
                indicesCache[6] = *(indicesUbAddress + (i * rows + 6));
                indicesCache[7] = *(indicesUbAddress + (i * rows + 7));
                for (uint64_t j = 0; j < 8; j++) {
                    uint64_t indexValue = indicesCache[j];
                    uint64_t src = j * updatesStride + i * aligned;
                    uint64_t xRowId = startRow + j;
                    uint64_t dst = xRowId * this->xDim1 + indexValue;
                    DataCopyPad(this->xGm[dst], this->updatesLocalTensor[src], copyParams);
                }
                indicesCache[0] = *(indicesUbAddress + (i * rows + 8));
                indicesCache[1] = *(indicesUbAddress + (i * rows + 9));
                indicesCache[2] = *(indicesUbAddress + (i * rows + 10));
                indicesCache[3] = *(indicesUbAddress + (i * rows + 11));
                indicesCache[4] = *(indicesUbAddress + (i * rows + 12));
                indicesCache[5] = *(indicesUbAddress + (i * rows + 13));
                indicesCache[6] = *(indicesUbAddress + (i * rows + 14));
                indicesCache[7] = *(indicesUbAddress + (i * rows + 15));
                for (uint64_t j = 8; j < 16; j++) {
                    uint64_t indexValue = indicesCache[j - 8];
                    uint64_t src = j * updatesStride + i * aligned;
                    uint64_t xRowId = startRow + j;
                    uint64_t dst = xRowId * this->xDim1 + indexValue;
                    DataCopyPad(this->xGm[dst], this->updatesLocalTensor[src], copyParams);
                }
                PipeBarrier<PIPE_MTE3>();
            }
        } else {
            uint64_t rowsAligned = ((rows + 8 - 1) / 8) * 8;
            for (uint64_t i = 0; i < cols; i++) {
                auto indicesUbAddress = reinterpret_cast<__ubuf__ int32_t *>(this->indicesLocalTensor.GetPhyAddr(0));
                for (uint64_t j = 0; j < rows; j++) {
                    uint64_t indexValue = *(indicesUbAddress + (i * rowsAligned + j));
                    uint64_t src = j * updatesStride + i * aligned;
                    uint64_t xRowId = startRow + j;
                    uint64_t dst = xRowId * this->xDim1 + indexValue;
                    DataCopyPad(this->xGm[dst], this->updatesLocalTensor[src], copyParams);
                }
                PipeBarrier<PIPE_MTE3>();
            }
        }
    }

    __aicore__ inline void CopyInUpdates(uint64_t rows, uint64_t startRow, uint64_t cols, uint64_t startCol) {
        DataCopyExtParams copyParams{static_cast<uint16_t>(cols), static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        uint64_t aligned = 32 / sizeof(T);
        uint64_t stride = cols * aligned;
        for (uint64_t i =0; i < rows; i++) {
            uint64_t updatesRowId = startRow + i;
            auto dst = i * stride;
            auto src = updatesRowId * this->updatesDim1 + startCol;
            DataCopyPad(this->updatesLocalTensor[dst], this->updatesGm[src], copyParams, padParams);
        }
    }

    __aicore__ inline void CopyInIndices(uint64_t rows, uint64_t startRow, uint64_t cols, uint64_t startCol) {
        DataCopyExtParams copyParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(U)),
                                    static_cast<uint32_t>(this->indicesDim1 * sizeof(U) - cols * sizeof(U)), 0, 0};
        DataCopyPadExtParams<U> padParams{true, 0, 0, 0};
        uint64_t dst = 0;
        uint64_t src = startRow * this->indicesDim1 + startCol;
        auto indicesLocalTensorU = this->indicesLocalTensor.template ReinterpretCast<U>();
        DataCopyPad(indicesLocalTensorU[dst], this->indicesGm[src], copyParams, padParams);
        if constexpr (std::is_same<U, int64_t>::value) {
            this->PIPE_MTE2_S();
            for (uint64_t i = 0; i < rows; i++) {
                uint64_t aligned = 32 / sizeof(U);
                uint64_t colAligned = (cols + aliged - 1) / aliged * aliged;
                uint64_t dst = i * colAligned;
                uint64_t src = i * ((colAligned * sizeof(U) + 32 - 1) / 32 * 32) / sizeof(int32_t);
                DataCopyPad(indicesLocalTensorU[dst], indicesLocalTensorU[src], copyParams, padParams); s
            }
            Cast(this->indicesLocalTensor, indicesLocalTensorU, RoundMode::CAST_NONE, INDICES_LOCAL_LENGTH);
            this->PIPE_V_S();
        }
    }

    __aicore__ inline void PretreatIndices(uint64_t cols, uint64_t rows) { // rows已对齐
        uint64_t aligned = 32 / sizeof(int32_t);
        uint64_t colsAligned = ((cols + aligned - 1) / aligned) * aligned;
        auto dstLocal = this->updatesLocalTensor.template ReinterpretCast<int32_t>();
        auto offsetLocal = this->updatesLocalTensor.template ReinterpretCast<int32_t>()[rows * colsAligned];
        Duplicate(offsetLocal, 0, rows * colsAligned);
        PipeBarrier<PIPE_V>();
        CreateVecIndex(offsetLocal, 0, rows);
        PipeBarrier<PIPE_V>();
        Muls(offsetLocal, offsetLocal, (int32_t)(colsAligned * sizeof(int32_t)), rows);
        PipeBarrier<PIPE_V>();
        for (uint64_t i = 1; i < cols; i++) {
            Add(offsetLocal[i * rows], offsetLocal[i * rows], offsetLocal, rows);
            PipeBarrier<PIPE_V>();
            Adds(offsetLocal[i * rows], offsetLocal[i * rows], (int32_t)(i * sizeof(int32_t)), rows);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_V>();
        auto offsetLocalUint32 = offsetLocal.template ReinterpretCast<uint32_t>();
        Gather(dstLocal, this->indicesLocalTensor, offsetLocalUint32, 0, rows * cols);
        PipeBarrier<PIPE_V>();
        Duplicate(this->indicesLocalTensor, 0, rows * cols);
        PipeBarrier<PIPE_V>();
        Add(this->indicesLocalTensor, this->indicesLocalTensor, dstLocal, (uint32_t)(rows * cols));
    }

    __aicore__ inline void GetTaskInfo() {
        uint64_t indicesRows = this->indicesDim0;
        this->GetCoreTasks(indicesRows);
        // 第一层 一次处理N行索引:
        this->tasksBlockSize = 16; // xDim1 > 512
        this->tasksBlocks = this->coreTasks / this->tasksBlockSize;
        this->tasksLeft = this->coreTasks - tasksBlocks * this->tasksBlockSize;
        // 第二层 索引行切块
        uint64_t aligned = 32 / sizeof(U);
        this->rowBlockSize = INDICES_LOCAL_LENGTH / this->tasksBlockSize; // 用空间除以行数，得到一次可以搬入多长的索引块。
        this->rowBlockSize = ((this->rowBlockSize + aligned - 1) / aligned) * aligned;
        this->rowBlocks = this->indicesDim1 / this->rowBlockSize;
        this->rowLeft = this->indicesDim1 - rowBlocks * this->rowBlockSize;
    }

    __aicore__ inline void GetCoreTasks(uint64_t tasks) {
        uint32_t frontCoreNum = 0;
        uint32_t tailCoreNum = 0;
        uint32_t frontCoreTaskNum = 0;
        uint32_t tailCoreTaskNum = 0;
        tailCoreTaskNum = tasks / this->coreNums;

        if (tailCoreTaskNum == 0) {
            frontCoreTaskNum = 1;
            frontCoreNum = tasks;
            tailCoreNum = 0;
        } else if (tasks % this->coreNums == 0) {
            frontCoreTaskNum = tailCoreTaskNum;
            frontCoreNum = this->coreNums;
            tailCoreTaskNum = 0;
            tailCoreNum = 0;
        } else {
            frontCoreTaskNum = tailCoreTaskNum + 1;
            frontCoreNum = tasks - tailCoreTaskNum * this->coreNums;
            tailCoreNum = this->coreNums - frontCoreNum;
        }

        if (GetBlockIdx() < frontCoreNum) {
            this->coreTasks = frontCoreTaskNum;
            this->coreStartTask = GetBlockIdx() * frontCoreTaskNum;
        } else {
            this->coreTasks = tailCoreTaskNum;
            this->coreStartTask = frontCoreNum * frontCoreTaskNum + (GetBlockIdx() - frontCoreNum) * tailCoreTaskNum;
        }
    }

    __aicore__ inline void PIPE_V_S() {
        event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIDVToS);
        WaitFlag<HardEvent::V_S>(eventIDVToS);
    }

    __aicore__ inline void PIPE_MTE2_S() {
        event_t eventIDMTE2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
    }

    __aicore__ inline void PIPE_MTE3_S() {
        event_t eventIDMTE3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
        SetFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
        WaitFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
    }

protected:
    GlobalTensor<U> indicesGm;
    GlobalTensor<T> updatesGm;
    GlobalTensor<T> xGm;
    int32_t coreNums = 0;
    uint64_t xDim0 = 0; // x.shape[0]
    uint64_t xDim1 = 0; // x.shape[1]
    uint64_t indicesDim0 = 0; // indices.shape[0]
    uint64_t indicesDim1 = 0; // indices.shape[1]
    uint64_t updatesDim0 = 0; // updates.shape[0]
    uint64_t updatesDim1 = 0; // updates.shape[1]

    uint64_t coreTasks = 0;
    uint64_t coreStartTask = 0;

    uint64_t tasksBlockSize = 0;
    uint64_t tasksBlocks = 0;
    uint64_t tasksLeft = 0;
    uint64_t rowBlockSize = 0;
    uint64_t rowBlocks = 0;
    uint64_t rowLeft = 0;

    LocalTensor<int32_t> indicesLocalTensor;
    LocalTensor<T> updatesLocalTensor;

};
}
#endif