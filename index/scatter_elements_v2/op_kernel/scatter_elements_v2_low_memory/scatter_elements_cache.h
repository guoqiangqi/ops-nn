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
 * \brief
 */

#ifndef SCATTER_ELEMENTS_CACHE_H
#define SCATTER_ELEMENTS_CACHE_H
#include "scatter_elements_v2_cache_base.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
using namespace std;

/**
 * \brief ScatterElementsCacheOp
 * \tparam T: dtype of x
 * \tparam U: dtype of indices
 * \tparam V: dtype of x in ub
 * \tparam MODE: scatter_elements mode, 0: scatter_elements, 1: scatter_add_elements
 * \tparam IsScalar: whether updates is scalar
 *  T: half/bfloat16 V: float
 *  T: float32/int32/uint8/int8/bool V: T
 */
template <typename T, typename U, typename V, const uint32_t MODE, const bool IsScalar>
class ScatterElementsCacheOp {
public:
    __aicore__ inline void Init(GlobalTensor<T>& x, GlobalTensor<U>& indices,
                                GlobalTensor<T>& updates, LocalTensor<uint8_t>& allUbLocal) {
        this->xGm = x;
        this->indicesGm = indices;
        this->updatesGm = updates;
        // ub内存分配
        this->xLocalTensor = allUbLocal.ReinterpretCast<V>();
        this->indicesLocalTensor = allUbLocal[X_LOCAL_LENGTH * sizeof(V)].ReinterpretCast<U>();
        this->updatesLocalTensor = allUbLocal[X_LOCAL_LENGTH * sizeof(V) + INDICES_LOCAL_LENGTH * sizeof(U)].ReinterpretCast<V>();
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
        if constexpr (IsScalar) {
            
        }
        this->GetCoreTasks();
        this->DoRowsScatterElements();
    }

private:
    /*
     * \brief 按索引行数分核，最终计算出每个核分到的任务数和起始任务
     */
    __aicore__ inline void GetCoreTasks() {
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

    __aicore__ inline void CopyInupdatesRows(uint64_t mteStart, uint64_t nums, uint64_t rowMteMode) {
        LocalTensor<T> dstUbLocal;
        if constexpr (std::is_same<T, V>) {
            dstUbLocal = this->updatesLocalTensor;
        } else {
            dstUbLocal = this->updatesLocalTensor.template ReinterpretCast<T>()[INDICES_LOCAL_LENGTH / 2];
        }

        if (rowMteMode == 1) {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(this->indicesDim1 * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
            uint64_t aligned = BLOCK_SIZE / sizeof(T);
            uint64_t indicesDim1Aligned = ((this->indicesDim1 + aligned - 1) / aligned) * aligned;
            for (uint64_t i = 0; i < nums; i++) {
                DataCopyPad(dstUbLocal[i * indicesDim1Aligned], this->updatesGm[mteStart + i * this->updatesDim1], copyParams, padParams);
            }
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(nums * this->updatesDim1 * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
            DataCopyPad(dstUbLocal, this->updatesGm[mteStart], copyParams, padParams);
        }

        PIPE_MTE2_S();
        if constexpr (!std::is_same<T, V>) {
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

    __aicore__ inline void CopyInXRows(uint64_t startTask, uint64_t tasks) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(tasks * this->xDim1 * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        uint64_t src = startTask * this->xDim1;
        LocalTensor<T> dstUbLocal;
        if constexpr (std::is_same<T, V>) {
            dstUbLocal = this->xLocalTensor;
        } else {
            dstUbLocal = this->xLocalTensor.template ReinterpretCast<T>()[X_LOCAL_LENGTH / 2];
        }
        DataCopyPad(dstUbLocal, this->xGm[src], copyParams, padParams);
        PIPE_MTE2_S();
        if constexpr (!std::is_same<T, V>) {
            Cast(this->xLocalTensor, dstUbLocal, RoundMode::CAST_NONE, tasks * this->xDim1);
            PIPE_V_S();
        }
    }

    __aicore__ inline void CopyOutXRows(uint64_t startTask, uint64_t tasks) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(tasks * this->xDim1 * sizeof(T)), 0, 0, 0};
        uint64_t dst = startTask * this->xDim1;
        LocalTensor<T> srcUbLocal;
        if constexpr (std::is_same<T, V>) {
            srcUbLocal = this->xLocalTensor;
        } else {
            srcUbLocal = this->xLocalTensor.template ReinterpretCast<T>();
            Cast(srcUbLocal, this->xLocalTensor, RoundMode::CAST_RINT, tasks * this->xDim1);
            PIPE_V_S();
        }

        DataCopyPad(this->xGm[dst], srcUbLocal, copyParams);
        PIPE_MTE3_S();
    }

    __aicore__ inline void CopyInIndices(uint64_t mteStart, uint64_t mteNums) { // 入参单位都是元素
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(mteNums * sizeof(U)), 0, 0, 0};
        DataCopyPadExtParams<U> padParams{true, 0, 0, 0};
        DataCopyPad(this->indicesLocalTensor, this->indicesGm[mteStart], copyParams, padParams);
    }

    __aicore__ inline void CopyInupdates(uint64_t mteStart, uint16_t mteNums) { // 入参单位都是元素
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(mteNums * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        LocalTensor<T> updatesUbLocal;
        if constexpr (std::is_same<T, V>) {
            updatesUbLocal = this->updatesLocalTensor;
        } else {
            updatesUbLocal = this->updatesLocalTensor.template ReinterpretCast<T>()[INDICES_LOCAL_LENGTH / 2];
        }

        DataCopyPad(updatesUbLocal, this->updatesGm[mteStart], copyParams, padParams);
        PIPE_MTE2_S();
        if constexpr (!std::is_same<T, V>) {
            Cast(this->updatesLocalTensor, updatesUbLocal, RoundMode::CAST_NONE, mteNums);
            PIPE_V_S();
        }
    }

    __aicore__ inline void GetRowsIndicesAggParams(uint64_t& mteNums, uint64_t& rowMteMode) {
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

    __aicore__ inline void DoRowsScatterElements() {
        this->aggTasks = X_LOCAL_LENGTH / this->xDim1;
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
            this->CopyOutXRows(startTask, tasks);
        }
        PIPE_MTE3_S();
    }

    __aicore__ inline void DoRowsScatterElementsSliceIndices(uint64_t startTask, uint64_t tasks) {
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
                this->DoRowsScatterElementsSliceOneByOne(indicesNums, j);
                PIPE_S_MTE2();
            }
        }
    }

    __aicore__ inline void DoRowsScatterElementsSliceOneByOne(uint64_t indicesNums, uint64_t taskId) {
        auto indicesUbAddress = reinterpret_cast<__ubuf__ U *>(this->indicesLocalTensor.GetPhyAddr(0));
        auto updatesUbAddress = reinterpret_cast<__ubuf__ V *>(this->updatesLocalTensor.GetPhyAddr(0));
        auto xUbAddress = reinterpret_cast<__ubuf__ V *>(this->xLocalTensor.GetPhyAddr(0));
        U indicesCache[8];
        V updatesCache[8];
        uint64_t staticTimes = indicesNums / 8;
        // 处理8的倍数部分（向量化处理）
        for (uint64_t i = 0; i < staticTimes; i++) {
            uint64_t baseOffset = i * 8;
            indicesCache[0] = *(indicesUbAddress + baseOffset + 0);
            indicesCache[1] = *(indicesUbAddress + baseOffset + 1);
            indicesCache[2] = *(indicesUbAddress + baseOffset + 2);
            indicesCache[3] = *(indicesUbAddress + baseOffset + 3);
            indicesCache[4] = *(indicesUbAddress + baseOffset + 4);
            indicesCache[5] = *(indicesUbAddress + baseOffset + 5);
            indicesCache[6] = *(indicesUbAddress + baseOffset + 6);
            indicesCache[7] = *(indicesUbAddress + baseOffset + 7);
            if constexpr (!IsScalar) {
                updatesCache[0] = *(updatesUbAddress + baseOffset + 0);
                updatesCache[1] = *(updatesUbAddress + baseOffset + 1);
                updatesCache[2] = *(updatesUbAddress + baseOffset + 2);
                updatesCache[3] = *(updatesUbAddress + baseOffset + 3);
                updatesCache[4] = *(updatesUbAddress + baseOffset + 4);
                updatesCache[5] = *(updatesUbAddress + baseOffset + 5);
                updatesCache[6] = *(updatesUbAddress + baseOffset + 6);
                updatesCache[7] = *(updatesUbAddress + baseOffset + 7);
            }
            // ub上做scatterElements
            for (uint64_t k = 0; k < 8; k++) {
                int32_t indexValue = indicesCache[k];
                T value = this->updatesValue;
                if constexpr (!IsScalar) {
                    value = updatesCache[k];
                }
                uint32_t dst = taskId * this->xDim1 + indexValue;
                if constexpr (MODE == 0) {
                    *(xUbAddress + dst) = value;
                } else {
                    *(xUbAddress + dst) += value;
                }
            }
        }
        
        // 处理剩余部分（少于8个元素）
        for (uint64_t i = staticTimes * 8; i < indicesNums; i++) {
            int32_t indexValue = *(indicesUbAddress + i);
            T value = this->updatesValue;
            if constexpr (!IsScalar) {
                value = *(updatesUbAddress + i);
            }
            uint32_t dst = taskId * this->xDim1 + indexValue;
            if constexpr (MODE == 0) {
                *(xUbAddress + dst) = value;
            } else {
                *(xUbAddress + dst) += value;
            }
        }
    }

    __aicore__ inline void DoRowsScatterElementsAggIndices(uint64_t startTask, uint64_t tasks) {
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
            this->CopyInupdatesRows(mteStart, nums, rowMteMode);
            PIPE_MTE2_S();
            // 处理搬入的索引行
            this->ScatterElementsRowsInUb(nums, rowMteMode, i * mteNums);
            PIPE_S_MTE2();
        }
    }

    __aicore__ inline void ScatterElementsRowsInUb(uint64_t rowNums, uint64_t rowMteMode, uint64_t xStartRow) {
        if (rowMteMode == 0 || rowMteMode == MTE_UPDATES_MODE) {
            // indices updates one to one
            this->DoRowsScatterElementsAggOneByOne(rowNums, this->updatesDim1, xStartRow);
        } else if (rowMteMode == 1) {
            // updates是循环搬运上来的，中间有气泡
            uint64_t aligned = 32 / sizeof(T); // todo: 对齐到32字节，之前是按照8字节对齐，bool有个精度问题，需要验证下是否已经解决
            uint64_t indicesDim1Aligned = ((this->indicesDim1 + aligned - 1) / aligned) * aligned;
            this->DoRowsScatterElementsAggOneByOne(rowNums, indicesDim1Aligned, xStartRow);
        }
    }

    __aicore__ inline void DoRowsScatterElementsAggOneByOne(uint64_t rowNums, uint64_t updatesBlockLengh, uint64_t xStartRow) {
        auto indicesUbAddress = reinterpret_cast<__ubuf__ U *>(this->indicesLocalTensor.GetPhyAddr(0));
        auto updatesUbAddress = reinterpret_cast<__ubuf__ V *>(this->updatesLocalTensor.GetPhyAddr(0));
        auto xUbAddress = reinterpret_cast<__ubuf__ V *>(this->xLocalTensor.GetPhyAddr(0));
        U indicesCache[8];
        V updatesCache[8];
        for (uint64_t i = 0; i < rowNums; i++) {
            for (uint64_t j = 0; j < this->indicesDim1; j++) {
                uint64_t staticTimes = this->indicesDim1 / 8;
                uint64_t offsetIndices = i * this->indicesDim1;
                uint64_t offsetUpdates = i * updatesBlockLengh;
                // 处理8的倍数部分（向量化处理）
                for (uint64_t i = 0; i < staticTimes; i++) {
                    offsetIndices += i * 8;
                    indicesCache[0] = *(indicesUbAddress + offsetIndices + 0);
                    indicesCache[1] = *(indicesUbAddress + offsetIndices + 1);
                    indicesCache[2] = *(indicesUbAddress + offsetIndices + 2);
                    indicesCache[3] = *(indicesUbAddress + offsetIndices + 3);
                    indicesCache[4] = *(indicesUbAddress + offsetIndices + 4);
                    indicesCache[5] = *(indicesUbAddress + offsetIndices + 5);
                    indicesCache[6] = *(indicesUbAddress + offsetIndices + 6);
                    indicesCache[7] = *(indicesUbAddress + offsetIndices + 7);
                    if constexpr (!IsScalar) {
                        offsetUpdates += i * 8;
                        updatesCache[0] = *(updatesUbAddress + offsetUpdates + 0);
                        updatesCache[1] = *(updatesUbAddress + offsetUpdates + 1);
                        updatesCache[2] = *(updatesUbAddress + offsetUpdates + 2);
                        updatesCache[3] = *(updatesUbAddress + offsetUpdates + 3);
                        updatesCache[4] = *(updatesUbAddress + offsetUpdates + 4);
                        updatesCache[5] = *(updatesUbAddress + offsetUpdates + 5);
                        updatesCache[6] = *(updatesUbAddress + offsetUpdates + 6);
                        updatesCache[7] = *(updatesUbAddress + offsetUpdates + 7);
                    }
                    // ub上做scatterElements
                    for (uint64_t k = 0; k < 8; k++) {
                        int32_t indexValue = indicesCache[k];
                        T value = this->updatesValue;
                        if constexpr (!IsScalar) {
                            value = updatesCache[k];
                        }
                        uint32_t dst = (xStartRow + i) * this->xDim1 + indexValue;
                        if constexpr (MODE == 0) {
                            *(xUbAddress + dst) = value;
                        } else {
                            *(xUbAddress + dst) += value;
                        }
                    }
                }
                // 处理剩余部分（少于8个元素）
                for (uint64_t i = staticTimes * 8; i < this->indicesDim1; i++) {
                    int32_t indexValue = *(indicesUbAddress + offsetIndices + i);
                    T value = this->updatesValue;
                    if constexpr (!IsScalar) {
                        value = *(updatesUbAddress + offsetUpdates + i);
                    }
                    uint32_t dst = (xStartRow + i) * this->xDim1 + indexValue;
                    if constexpr (MODE == 0) {
                        *(xUbAddress + dst) = value;
                    } else {
                        *(xUbAddress + dst) += value;
                    }
                }
            }
        }
    }
private:
    LocalTensor<U> indicesLocalTensor;
    LocalTensor<V> updatesLocalTensor;
    LocalTensor<V> xLocalTensor;

    GlobalTensor<U> indicesGm;
    GlobalTensor<T> updatesGm;
    GlobalTensor<T> xGm;

    int32_t coreNums = 0; // 传入的可用核数
    uint64_t xDim0 = 0; // x.shape[0]
    uint64_t xDim1 = 0; // x.shape[1]
    uint64_t indicesDim0 = 0; // indices.shape[0]
    uint64_t indicesDim1 = 0; // indices.shape[1]
    uint64_t updatesDim0 = 0; // updates.shape[0]
    uint64_t updatesDim1 = 0; // updates.shape[1]
    uint64_t coreStartTask = 0; // 核分到的起始任务，每个任务为1行或1列
    uint64_t coreTasks = 0; // 核分到的行数
    // 索引多行一起搬入时的参数:
    uint64_t aggTasks = 0; // 一次搬入的任务
    uint64_t aggTimes = 0; // coreTasks行，需要聚集多少次
    uint64_t aggLeftTasks = 0; // 剩余的任务行

    V updatesValue = 0;
};
}
#endif