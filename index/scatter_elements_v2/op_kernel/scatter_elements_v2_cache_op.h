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
 * \file scatter_elements_v2_cache_op.h
 * \brief
 */

#ifndef SCATTER_ELEMENTS_CACHE_OP_H
#define SCATTER_ELEMENTS_CACHE_OP_H
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
constexpr uint64_t X_LOCAL_LENGTH = 40000;
constexpr uint64_t INDICES_LOCAL_LENGTH = 2048;

template <typename T, typename U>
class CacheXScatterAddBase {
public:
    __aicore__ inline CacheXScatterAddBase() {}

    __aicore__ inline void Init(GlobalTensor<T>& x, GlobalTensor<U>& indices,
                                GlobalTensor<T>& updates, LocalTensor<uint8_t>& allUbLocal) {
        this->xGm = x;
        this->indicesGm = indices;
        this->updatesGm = updates;
        // ub内存分配
        this->xLocalTensor = allUbLocal.ReinterpretCast<T>();
        this->indicesLocalTensor = allUbLocal[X_LOCAL_LENGTH * sizeof(T)].ReinterpretCast<U>();
        this->updatesLocalTensor = allUbLocal[X_LOCAL_LENGTH * sizeof(T) + INDICES_LOCAL_LENGTH * sizeof(U)].ReinterpretCast<T>();
    }

    __aicore__ inline void SetXInfo(uint64_t xDim0, uint64_t xDim1) {
        this->xDim0 = xDim0;
        this->xDim1 = xDim1;
    }

    __aicore__ inline void SetIndicesInfo(uint64_t indicesDim0, uint64_t indicesDim1) {
        this->indicesDim0 = indicesDim0;
        this->indicesDim1 = indicesDim1;
    }

    __aicore__ inline void SetupdatesInfo(uint64_t updatesDim0, uint64_t updatesDim1) {
        this->updatesDim0 = updatesDim0;
        this->updatesDim1 = updatesDim1;
    }

    __aicore__ inline void SetCoreNums(int32_t coreNums) {
        this->coreNums = coreNums;
    }

    __aicore__ inline void SetTranspose(bool needTranspose) {
        this->needTranspose = needTranspose;
    }

protected:
    __aicore__ inline void GetCoreTasks() {
        uint32_t frontCoreNum = 0;
        uint32_t tailCoreNum = 0;
        uint32_t frontCoreTaskNum = 0;
        uint32_t tailCoreTaskNum = 0;
        uint32_t tasks = this->needTranspose ? this->indicesDim1 : this->indicesDim0; // 需要transpose时任务数为列数。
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

    __aicore__ inline void CopyInupdatesRows(uint64_t mteStart, uint64_t nums, uint64_t rowMteMode) {
        if (rowMteMode == 0) {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(nums * this->updatesDim1 * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
            DataCopyPad(this->updatesLocalTensor, this->updatesGm[mteStart], copyParams, padParams);
        } else if (rowMteMode == 1) {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(this->indicesDim1 * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
            uint64_t aligned = 32 / sizeof(T);
            uint64_t indicesDim1Aligned = ((this->indicesDim1 + aligned - 1) / aligned) * aligned;
            for (uint64_t i = 0; i < nums; i++) {
                DataCopyPad(this->updatesLocalTensor[i * indicesDim1Aligned], this->updatesGm[mteStart + i * this->updatesDim1], copyParams, padParams);
            }
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(nums * this->updatesDim1 * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
            DataCopyPad(this->updatesLocalTensor, this->updatesGm[mteStart], copyParams, padParams);
        }
    }

    __aicore__ inline void CopyInXCols(uint64_t startTask, uint64_t tasks) {
        if (this->xDim1 * sizeof(T) < 4294967295 && this->xDim0 < 65535) { // 可跳搬
            DataCopyExtParams copyParams{static_cast<uint16_t>(this->xDim0), static_cast<uint32_t>(tasks * sizeof(T)),
                                        static_cast<uint32_t>(this->xDim1 * sizeof(T) - tasks * sizeof(T)), 0, 0};
            DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
            DataCopyPad(this->xLocalTensor, this->xGm[startTask], copyParams, padParams);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(tasks * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
            uint64_t aligned = 32 / sizeof(T);
            uint64_t tasksAligned = ((tasks + aligned - 1) / aligned) * aligned;
            if (tasks == this->aggTasks) {
                tasksAligned = tasks;
            }

            for (uint64_t i = 0; i < this->xDim0; i++) {
                uint64_t src = i * this->xDim1 + startTask;
                uint64_t dst = i * tasksAligned;
                DataCopyPad(this->xLocalTensor[dst], this->xGm[src], copyParams, padParams);
            }
        }
        this->PIPE_MTE2_S();
    }

    __aicore__ inline void CopyInXRows(uint64_t startTask, uint64_t tasks) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(tasks * this->xDim1 * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        uint64_t src = startTask * this->xDim1;
        DataCopyPad(this->xLocalTensor, this->xGm[src], copyParams, padParams);
        this->PIPE_MTE2_S();
    }

    __aicore__ inline void CopyOutXCols(uint64_t startTask, uint64_t tasks) {
        if (this->xDim1 * sizeof(T) < 4294967295 && this->xDim0 < 65535) { // 可跳搬
            DataCopyExtParams copyParams{static_cast<uint16_t>(this->xDim0), static_cast<uint32_t>(tasks * sizeof(T)),
                                        0, static_cast<uint32_t>(this->xDim1 * sizeof(T) - tasks * sizeof(T)), 0};
            DataCopyPad(this->xGm[startTask], this->xLocalTensor, copyParams);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(tasks * sizeof(T)), 0, 0, 0};
            uint64_t aligned = 32 / sizeof(T);
            uint64_t tasksAligned = ((tasks + aligned - 1) / aligned) * aligned;
            if (tasks == this->aggTasks) {
                tasksAligned = tasks;
            }

            for (uint64_t i = 0; i < this->xDim0; i++) {
                uint64_t dst = i * this->xDim1 + startTask;
                uint64_t src = i * tasksAligned;
                DataCopyPad(this->xGm[dst], this->xLocalTensor[src], copyParams);
            }
        }
        this->PIPE_MTE3_S();
    }

    __aicore__ inline void CopyOutXRows(uint64_t startTask, uint64_t tasks) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(tasks * this->xDim1 * sizeof(T)), 0, 0, 0};
        uint64_t dst = startTask * this->xDim1;
        DataCopyPad(this->xGm[dst], this->xLocalTensor, copyParams);
        this->PIPE_MTE3_S();
    }

    __aicore__ inline void CopyInIndices(uint64_t mteStart, uint64_t mteNums, uint64_t indicesBufferId=0) { // 入参单位都是元素
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(mteNums * sizeof(U)), 0, 0, 0};
        DataCopyPadExtParams<U> padParams{true, 0, 0, 0};
        DataCopyPad(this->indicesLocalTensor[indicesBufferId * INDICES_LOCAL_LENGTH / 2], this->indicesGm[mteStart], copyParams, padParams);
    }

    __aicore__ inline void CopyInupdates(uint64_t mteStart, uint16_t mteNums, uint64_t updatesBufferId=0) { // 入参单位都是元素
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(mteNums * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        DataCopyPad(this->updatesLocalTensor[updatesBufferId * INDICES_LOCAL_LENGTH / 2], this->updatesGm[mteStart], copyParams, padParams);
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

    __aicore__ inline void PIPE_S_MTE3() {
        event_t eventIDSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(eventIDSToMTE3);
        WaitFlag<HardEvent::S_MTE3>(eventIDSToMTE3);
    }

    __aicore__ inline void PIPE_S_MTE2() {
        event_t eventIDSToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
        SetFlag<HardEvent::S_MTE2>(eventIDSToMTE2);
        WaitFlag<HardEvent::S_MTE2>(eventIDSToMTE2);
    }

    __aicore__ inline void GetColsXAggParams() {
        // 由xDim0，决定一次处理多少任务。任务数由索引决定。
        uint64_t aligned = 32 / sizeof(T);
        this->aggTasks = ((X_LOCAL_LENGTH / this->xDim0) / aligned) * aligned; // task要向下对齐，因为要作为1块搬进来。向上对齐会超X_LOCAL_LENGTH
        this->aggTasks = (this->aggTasks > INDICES_LOCAL_LENGTH ? INDICES_LOCAL_LENGTH : this->aggTasks);
        this->aggTimes = this->coreTasks / this->aggTasks;
        this->aggLeftTasks = this->coreTasks - this->aggTimes * this->aggTasks; // left搬入的时候可以向上对齐
    }

    __aicore__ inline void GetRowsXAggParams() {
        this->aggTasks = X_LOCAL_LENGTH / this->xDim1;
        this->aggTimes = this->coreTasks / this->aggTasks;
        this->aggLeftTasks = this->coreTasks - this->aggTimes * this->aggTasks;
    }

    __aicore__ inline void GetRowsIndicesAggParams(uint64_t& mteNums, uint64_t& rowMteMode) {
        if (this->indicesDim1 == this->updatesDim1) {
            // 都批量搬运
            mteNums = INDICES_LOCAL_LENGTH / this->indicesDim1;
        } else {
            if (this->updatesDim1 > 32) {
                // updates循环搬运，每次搬indicesDim1长, 在ub上是对齐的indicesDim1Aligned
                uint64_t aligned = 32 / sizeof(T);
                uint64_t indicesDim1Aligned = ((this->indicesDim1 + aligned - 1) / aligned) * aligned;
                mteNums = INDICES_LOCAL_LENGTH / indicesDim1Aligned;
                rowMteMode = 1;
        } else {
            // updates批量搬运
            mteNums = INDICES_LOCAL_LENGTH / this->updatesDim1;
            rowMteMode = 2;
        }
        }
    }
protected:
    LocalTensor<U> indicesLocalTensor;
    LocalTensor<T> updatesLocalTensor;
    LocalTensor<T> xLocalTensor;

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
    int32_t needTranspose = 0;
    // 索引多行一起搬入时的参数:
    uint64_t aggTasks = 0; // 一次搬入的任务
    uint64_t aggTimes = 0; // coreTasks行，需要聚集多少次
    uint64_t aggLeftTasks = 0; // 剩余的任务行
};

template <typename T, typename U>
class CacheXScatterAdd : public CacheXScatterAddBase<T, U> {
public:
    __aicore__ inline void Process() {
        this->DoScatterAdd();
    }

private:
    __aicore__ inline void DoScatterAdd() {
        this->GetCoreTasks();
        if (this->needTranspose) {
            this->DoColsScatterAdd();
        } else {
            this->DoRowsScatterAdd();
        }
    }

    __aicore__ inline void DoColsScatterAdd() {
        this->GetColsXAggParams();
        for (uint64_t i = 0; i <= this->aggTimes; i++) {
            if (i == this->aggTimes && this->aggLeftTasks == 0) {
                break;
            }
            uint64_t tasks = (i == this->aggTimes ? this->aggLeftTasks : this->aggTasks);
            uint64_t startTask = this->coreStartTask + i * this->aggTasks;
            this->CopyInXCols(startTask, tasks);
            // 索引直接一行一行搬运即可。因为xDim0不大，tasks就不会很小。完全可以一行一行搬运。
            for (uint64_t j = 0; j < this->indicesDim0; j++) {
                // 搬入一行indices及其对应的updates
                uint64_t mteStart = j * this->indicesDim1 + startTask;
                this->CopyInIndices(mteStart, tasks);
                mteStart = j * this->updatesDim1 + startTask;
                this->CopyInupdates(mteStart, tasks);
                this->PIPE_MTE2_S();
                this->ColsScatterAddOneByOne(tasks);
                this->PIPE_V_S();
                this->PIPE_S_MTE2();
            }
            this->PIPE_V_S();
            this->PIPE_S_MTE3();
            this->CopyOutXCols(startTask, tasks);
        }
    }

    __aicore__ inline void ColsScatterAddOneByOne(uint64_t tasks) {
        uint64_t aligned = 32 / sizeof(T);
        uint64_t strides = ((tasks + aligned - 1) / aligned) * aligned;
        if constexpr (is_same<T, float>::value || is_same<T, int32_t>::value) {
            uint64_t mask[1];
            for (uint64_t i = 0; i < tasks; i++) {
                int32_t indexValue = this->indicesLocalTensor.GetValue(i);
                indexValue = indexValue < 0 ? indexValue + this->xDim0 : indexValue;
                T value = this->updatesLocalTensor.GetValue(i);
                int32_t dst = indexValue * strides + i;
                int32_t dstAligned = (dst / aligned) * aligned;
                mask[0] = 0b1 << (dst - dstAligned);
                pipe_barrier(PIPE_V);
                Adds(this->xLocalTensor[dstAligned], this->xLocalTensor[dstAligned], value, mask, 1, {1,1,8,8}); // 不支持bool
                pipe_barrier(PIPE_V);
            }
        } else {
            for (uint64_t i = 0; i < tasks; i++) {
                int32_t indexValue = this->indicesLocalTensor.GetValue(i);
                indexValue = indexValue < 0 ? indexValue + this->xDim0 : indexValue;
                T value = this->updatesLocalTensor.GetValue(i);
                int32_t dst = indexValue * strides + i;
                value += this->xLocalTensor.GetValue(dst);
                this->xLocalTensor.SetValue(dst, value);
            }
        }
    }

    __aicore__ inline void DoRowsScatterAdd() {
        this->GetRowsXAggParams();
        for (uint64_t i = 0; i <= this->aggTimes; i++) {
            if (i == this->aggTimes && this->aggLeftTasks == 0) {
                break;
            }
            uint64_t tasks = (i == this->aggTimes ? this->aggLeftTasks : this->aggTasks);
            uint64_t startTask = this->coreStartTask + i * this->aggTasks;
            this->CopyInXRows(startTask, tasks);
            if (this->indicesDim1 > INDICES_LOCAL_LENGTH) {
                this->DoRowsScatterAddSliceIndices(startTask, tasks);
            } else {
                this->DoRowsScatterAddAggIndices(startTask, tasks);
            }
            this->PIPE_V_S();
            this->PIPE_S_MTE3();
            this->CopyOutXRows(startTask, tasks);
        }
    }

    __aicore__ inline void DoRowsScatterAddSliceIndices(uint64_t startTask, uint64_t tasks) {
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
                this->CopyInupdates(mteStart, indicesNums);
                this->PIPE_MTE2_S();
                // 处理每个索引
                this->DoRowsScatterAddSliceOneByOne(indicesNums, j);
                this->PIPE_S_MTE2();
            }
        }
    }

    __aicore__ inline void DoRowsScatterAddSliceOneByOne(uint64_t indicesNums, uint64_t taskId) {
        if constexpr (is_same<T, float>::value || is_same<T, int32_t>::value) {
            uint64_t mask[1];
            uint64_t aligned = 32 / sizeof(T);
            for (uint64_t i = 0; i < indicesNums; i++) {
                int32_t indexValue = this->indicesLocalTensor.GetValue(i);
                indexValue = indexValue < 0 ? indexValue + this->xDim1 : indexValue;
                T value = this->updatesLocalTensor.GetValue(i);
                uint32_t dst = taskId * this->xDim1 + indexValue;
                int32_t dstAligned = (dst / aligned) * aligned;
                mask[0] = 0b1 << (dst - dstAligned);
                pipe_barrier(PIPE_V);
                Adds(this->xLocalTensor[dstAligned], this->xLocalTensor[dstAligned], value, mask, 1, {1,1,8,8});
                pipe_barrier(PIPE_V);
            }
        } else {
            for (uint64_t i = 0; i < indicesNums; i++) {
                int32_t indexValue = this->indicesLocalTensor.GetValue(i);
                indexValue = indexValue < 0 ? indexValue + this->xDim1 : indexValue;
                T value = this->updatesLocalTensor.GetValue(i);
                uint32_t dst = taskId * this->xDim1 + indexValue;
                value += this->xLocalTensor.GetValue(dst);
                this->xLocalTensor.SetValue(dst, value);
            }
        }
    }

    __aicore__ inline void DoRowsScatterAddAggIndices(uint64_t startTask, uint64_t tasks) {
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
            this->PIPE_MTE2_S();
            // 处理搬入的索引行
            this->ScatterAddRowsInUb(nums, rowMteMode, i * mteNums);
            this->PIPE_S_MTE2();
        }

    }

    __aicore__ inline void ScatterAddRowsInUb(uint64_t rowNums, uint64_t rowMteMode, uint64_t xStartRow) {
        if (rowMteMode == 0 || rowMteMode == 2) {
            // indices updates one to one
            this->DoRowsScatterAddAggOneByOne(rowNums, this->updatesDim1, xStartRow);
        } else if (rowMteMode == 1) {
            // updates是循环搬运上来的，中间有气泡
            uint64_t indicesDim1Aligned = ((this->indicesDim1 + 8 - 1) / 8) * 8;
            this->DoRowsScatterAddAggOneByOne(rowNums, indicesDim1Aligned, xStartRow);
        }
    }

    __aicore__ inline void DoRowsScatterAddAggOneByOne(uint64_t rowNums, uint64_t updatesBlockLengh, uint64_t xStartRow) {
        if constexpr (is_same<T, float>::value || is_same<T, int32_t>::value) {
            uint64_t mask[1];
            uint64_t aligned = 32 / sizeof(T);
            for (uint64_t i = 0; i < rowNums; i++) {
                for (uint64_t j = 0; j < this->indicesDim1; j++) {
                    int32_t indexValue = this->indicesLocalTensor.GetValue(i * this->indicesDim1 + j);
                    indexValue = indexValue < 0 ? indexValue + this->xDim1 : indexValue;
                    T value = this->updatesLocalTensor.GetValue(i * updatesBlockLengh + j);
                    uint32_t dst = (xStartRow + i) * this->xDim1 + indexValue;
                    int32_t dstAligned = (dst / aligned) * aligned;
                    mask[0] = 0b1 << (dst - dstAligned);
                    pipe_barrier(PIPE_V);
                    Adds(this->xLocalTensor[dstAligned], this->xLocalTensor[dstAligned], value, mask, 1, {1,1,8,8});
                    pipe_barrier(PIPE_V);
                }
            }
        } else {
            for (uint64_t i = 0; i < rowNums; i++) {
                for (uint64_t j = 0; j < this->indicesDim1; j++) {
                    int32_t indexValue = this->indicesLocalTensor.GetValue(i * this->indicesDim1 + j);
                    indexValue = indexValue < 0 ? indexValue + this->xDim1 : indexValue;
                    T value = this->updatesLocalTensor.GetValue(i * updatesBlockLengh + j);
                    uint32_t dst = (xStartRow + i) * this->xDim1 + indexValue;
                    value += this->xLocalTensor.GetValue(dst);
                    this->xLocalTensor.SetValue(dst, value);
                }
            }
        }
    }
};

template <typename T, typename U>
class CacheXScatter : public CacheXScatterAddBase<T, U> {
public:
    __aicore__ inline void Process() {
        this->DoScatter();
    }

private:
    __aicore__ inline void DoScatter() {
        this->GetCoreTasks();
        if (this->needTranspose) {
            this->DoColsScatter();
        } else {
            this->DoRowsScatter();
        }
    }

    __aicore__ inline void DoColsScatter() {
        this->GetColsXAggParams();
        for (uint64_t i = 0; i <= this->aggTimes; i++) {
            if (i == this->aggTimes && this->aggLeftTasks == 0) {
                break;
            }
            uint64_t nowTasks = (i == this->aggTimes ? this->aggLeftTasks : this->aggTasks);
            uint64_t startTask = this->coreStartTask + i * this->aggTasks;
            this->CopyInXCols(startTask, nowTasks);
            for (uint64_t j = 0; j < this->indicesDim0; j++) {
                // 搬入一行indices及其对应的updates
                uint64_t mte2Start = j * this->indicesDim1 + startTask;
                this->CopyInIndices(mte2Start, nowTasks);
                mte2Start = j * this->updatesDim1 + startTask;
                this->CopyInupdates(mte2Start, nowTasks);
                this->PIPE_MTE2_S();
                this->ColsScatterOneByOne(nowTasks);
                this->PIPE_S_MTE2(); // 搬运等待SetValue
            }
            this->PIPE_S_MTE3();
            this->CopyOutXCols(startTask, nowTasks);
        }
    }

    __aicore__ inline void ColsScatterOneByOne(uint64_t tasks, uint64_t bufferId=0, uint64_t startTask=0) {
        uint64_t aligned = 32 / sizeof(T);
        uint64_t strides = ((tasks + aligned - 1) / aligned) * aligned;
        uint64_t offset = bufferId * INDICES_LOCAL_LENGTH / 2;
        for (uint64_t i = 0; i < tasks; i++) {
            int32_t indexValue = this->indicesLocalTensor[offset].GetValue(i);
            indexValue = indexValue < 0 ? indexValue + this->xDim0 : indexValue;
            T value = this->updatesLocalTensor[offset].GetValue(i);
            int32_t dst = indexValue * strides + i;
            this->xLocalTensor.SetValue(dst, value);
        }
    }

    __aicore__ inline void DoRowsScatter() {
        this->GetRowsXAggParams();
        for (uint64_t i = 0; i <= this->aggTimes; i++) {
            if (i == this->aggTimes && this->aggLeftTasks == 0) {
                break;
            }
            uint64_t tasks = (i == this->aggTimes ? this->aggLeftTasks : this->aggTasks);
            uint64_t startTask = this->coreStartTask + i * this->aggTasks;
            this->CopyInXRows(startTask, tasks);
            if (this->indicesDim1 > INDICES_LOCAL_LENGTH) {
                this->DoRowsScatterSliceIndices(startTask, tasks);
            } else {
                this->DoRowsScatterAggIndices(startTask, tasks);
            }
            this->PIPE_S_MTE3();
            this->CopyOutXRows(startTask, tasks);
        }
    }

    __aicore__ inline void DoRowsScatterSliceIndices(uint64_t startTask, uint64_t tasks) {
        // 行内切块
        uint64_t sliceBlockNums = this->indicesDim1 / INDICES_LOCAL_LENGTH;
        uint64_t leftIndicesNums = this->indicesDim1 - sliceBlockNums * INDICES_LOCAL_LENGTH;
        for (uint64_t i = 0; i <= sliceBlockNums; i++) {
            if (i == sliceBlockNums && leftIndicesNums == 0) {
                break;
            }
            uint64_t nums = (i == sliceBlockNums ? leftIndicesNums : INDICES_LOCAL_LENGTH);
            // 处理tasks
            for (uint64_t j = 0; j < tasks; j++) {
                uint64_t mteStart = (startTask + j) * this->indicesDim1 + i * INDICES_LOCAL_LENGTH;
                this->CopyInIndices(mteStart, nums);
                mteStart = (startTask + j) * this->updatesDim1 + i * INDICES_LOCAL_LENGTH;
                this->CopyInupdates(mteStart, nums);
                this->PIPE_MTE2_S();
                // 处理每个索引
                this->DoRowsScatterSliceOneByOne(nums, j);
                this->PIPE_S_MTE2();
            }
        }
    }

    __aicore__ inline void DoRowsScatterSliceOneByOne(uint64_t indicesNums, uint64_t taskId) {
        for (uint64_t i = 0; i < indicesNums; i++) {
            int32_t indexValue = this->indicesLocalTensor.GetValue(i);
            indexValue = indexValue < 0 ? indexValue + this->xDim1 : indexValue;
            T value = this->updatesLocalTensor.GetValue(i);
            uint32_t dst = taskId * this->xDim1 + indexValue;
            this->xLocalTensor.SetValue(dst, value);
        }
    }

    __aicore__ inline void DoRowsScatterAggIndices(uint64_t startTask, uint64_t tasks) {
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
            uint64_t taskNums = (i == mteTimes ? leftNums : mteNums);
            uint64_t mteStart = (startTask + i * mteNums) * this->indicesDim1;
            this->CopyInIndices(mteStart, taskNums * this->indicesDim1);
            mteStart = (startTask + i * mteNums) * this->updatesDim1;
            this->CopyInupdatesRows(mteStart, taskNums, rowMteMode);
            this->PIPE_MTE2_S();
            // 处理搬入的索引行
            this->ScatterRowsInUb(taskNums, rowMteMode, i * mteNums);
            this->PIPE_S_MTE2();
        }
    }

    __aicore__ inline void ScatterRowsInUb(uint64_t rowNums, uint64_t rowMteMode, uint64_t xStartRow) {
        if (rowMteMode == 0 || rowMteMode == 2) {
            // indices updates one to one
            this->DoRowsScatterAggOneByOne(rowNums, this->updatesDim1, xStartRow);
        } else if (rowMteMode == 1) {
            // updates是循环搬运上来的，中间有气泡
            uint64_t indicesDim1Aligned = ((this->indicesDim1 + 8 - 1) / 8) * 8;
            this->DoRowsScatterAggOneByOne(rowNums, indicesDim1Aligned, xStartRow);
        }
    }

    __aicore__ inline void DoRowsScatterAggOneByOne(uint64_t rowNums, uint64_t updatesBlockLengh, uint64_t xStartRow) {
        for (uint64_t i = 0; i < rowNums; i++) {
            for (uint64_t j = 0; j < this->indicesDim1; j++) {
                int32_t indexValue = this->indicesLocalTensor.GetValue(i * this->indicesDim1 + j);
                indexValue = indexValue < 0 ? indexValue + this->xDim1 : indexValue;
                T value = this->updatesLocalTensor.GetValue(i * updatesBlockLengh + j);
                uint32_t dst = (xStartRow + i) * this->xDim1 + indexValue;
                this->xLocalTensor.SetValue(dst, value);
            }
        }
    }
};

template <typename T, typename U>
class CacheXScatterAddValue : public CacheXScatterAddBase<T, U> {
public:
    __aicore__ inline void Process() {
        this->DoScatterAddValue();
    }

private:
    __aicore__ inline void DoScatterAddValue() {
        this->updatesValue = this->updatesGm.GetValue(0);
        this->GetCoreTasks();
        if (this->needTranspose) {
            this->DoColsScatterAddValue();
        } else {
            this->DoRowsScatterAddValue();
        }
    }

    __aicore__ inline void DoColsScatterAddValue() {
        this->GetColsXAggParams();
        for (uint64_t i = 0; i <= this->aggTimes; i++) {
            if (i == this->aggTimes && this->aggLeftTasks == 0) {
                break;
            }
            uint64_t trueTasks = (i == this->aggTimes ? this->aggLeftTasks : this->aggTasks);
            uint64_t startTask = this->coreStartTask + i * this->aggTasks;
            this->CopyInXCols(startTask, trueTasks);
            // 索引直接一行一行搬运即可。因为xDim0不大，tasks就不会很小。完全可以一行一行搬运。
            for (uint64_t j = 0; j < this->indicesDim0; j++) {
                // 搬入一行indices及其对应的updates
                uint64_t mteStart = j * this->indicesDim1 + startTask;
                this->CopyInIndices(mteStart, trueTasks);
                this->PIPE_MTE2_S();
                this->ColsScatterAddValueOneByOne(trueTasks);
                this->PIPE_V_S();
                this->PIPE_S_MTE2();
            }
            this->PIPE_V_S();
            this->PIPE_S_MTE3();
            this->CopyOutXCols(startTask, trueTasks);
        }
    }

    __aicore__ inline void ColsScatterAddValueOneByOne(uint64_t tasks) {
        uint64_t aligned = 32 / sizeof(T);
        uint64_t strides = ((tasks + aligned - 1) / aligned) * aligned;
        if constexpr (is_same<T, float>::value || is_same<T, int32_t>::value) {
            uint64_t mask[1];
            for (uint64_t i = 0; i < tasks; i++) {
                int32_t indexValue = this->indicesLocalTensor.GetValue(i);
                indexValue = indexValue < 0 ? indexValue + this->xDim0 : indexValue;
                int32_t dst = indexValue * strides + i;
                int32_t dstAligned = (dst / aligned) * aligned;
                mask[0] = 0b1 << (dst - dstAligned);
                pipe_barrier(PIPE_V);
                Adds(this->xLocalTensor[dstAligned], this->xLocalTensor[dstAligned], this->updatesValue, mask, 1, {1,1,8,8}); // 不支持bool
                pipe_barrier(PIPE_V);
            }
        } else {
            for (uint64_t i = 0; i < tasks; i++) {
                int32_t indexValue = this->indicesLocalTensor.GetValue(i);
                indexValue = indexValue < 0 ? indexValue + this->xDim0 : indexValue;
                int32_t dst = indexValue * strides + i;
                T value = this->xLocalTensor.GetValue(dst) + this->updatesValue;
                this->xLocalTensor.SetValue(dst, value);
            }
        }
    }

    __aicore__ inline void DoRowsScatterAddValue() {
        this->GetRowsXAggParams();
        for (uint64_t i = 0; i <= this->aggTimes; i++) {
            if (i == this->aggTimes && this->aggLeftTasks == 0) {
                break;
            }
            uint64_t tasks = (i == this->aggTimes ? this->aggLeftTasks : this->aggTasks);
            uint64_t startTask = this->coreStartTask + i * this->aggTasks;
            this->CopyInXRows(startTask, tasks);
            if (this->indicesDim1 > INDICES_LOCAL_LENGTH) {
                this->DoRowsScatterAddValueSliceIndices(startTask, tasks);
            } else {
                this->DoRowsScatterAddValueAggIndices(startTask, tasks);
            }
            this->PIPE_V_S();
            this->PIPE_S_MTE3();
            this->CopyOutXRows(startTask, tasks);
        }
    }

    __aicore__ inline void DoRowsScatterAddValueSliceIndices(uint64_t startTask, uint64_t tasks) {
        // 行内切块
        uint64_t sliceBlockNums = this->indicesDim1 / INDICES_LOCAL_LENGTH;
        uint64_t leftIndicesNums = this->indicesDim1 - sliceBlockNums * INDICES_LOCAL_LENGTH;
        for (uint64_t i = 0; i <= sliceBlockNums; i++) {
            if (i == sliceBlockNums && leftIndicesNums == 0) {
                break;
            }
            uint64_t tasksNums = (i == sliceBlockNums ? leftIndicesNums : INDICES_LOCAL_LENGTH);
            // 处理tasks
            for (uint64_t j = 0; j < tasks; j++) {
                uint64_t mteStart = (startTask + j) * this->indicesDim1 + i * INDICES_LOCAL_LENGTH;
                this->CopyInIndices(mteStart, tasksNums);
                this->PIPE_MTE2_S();
                // 处理每个索引
                this->DoRowsScatterAddValueSliceOneByOne(tasksNums, j);
                this->PIPE_S_MTE2();
            }
        }
    }

    __aicore__ inline void DoRowsScatterAddValueSliceOneByOne(uint64_t indicesNums, uint64_t taskId) {
        if constexpr (is_same<T, float>::value || is_same<T, int32_t>::value) {
            uint64_t mask[1];
            uint64_t aligned = 32 / sizeof(T);
            for (uint64_t i = 0; i < indicesNums; i++) {
                int32_t indexValue = this->indicesLocalTensor.GetValue(i);
                indexValue = indexValue < 0 ? indexValue + this->xDim1 : indexValue;
                uint32_t dst = taskId * this->xDim1 + indexValue;
                int32_t dstAligned = (dst / aligned) * aligned;
                mask[0] = 0b1 << (dst - dstAligned);
                pipe_barrier(PIPE_V);
                Adds(this->xLocalTensor[dstAligned], this->xLocalTensor[dstAligned], this->updatesValue, mask, 1, {1,1,8,8});
                pipe_barrier(PIPE_V);
            }
        } else {
            for (uint64_t i = 0; i < indicesNums; i++) {
                int32_t indexValue = this->indicesLocalTensor.GetValue(i);
                indexValue = indexValue < 0 ? indexValue + this->xDim1 : indexValue;
                uint32_t dst = taskId * this->xDim1 + indexValue;
                T value = this->xLocalTensor.GetValue(dst) + this->updatesValue;
                this->xLocalTensor.SetValue(dst, value);
            }
        }
    }

    __aicore__ inline void DoRowsScatterAddValueAggIndices(uint64_t startTask, uint64_t tasks) {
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
            uint64_t nowNums = (i == mteTimes ? leftNums : mteNums);
            uint64_t mteStart = (startTask + i * mteNums) * this->indicesDim1;
            this->CopyInIndices(mteStart, nowNums * this->indicesDim1);
            this->PIPE_MTE2_S();
            // 处理搬入的索引行
            this->ScatterAddValueRowsInUb(nowNums, rowMteMode, i * mteNums);
            this->PIPE_S_MTE2();
        }

    }

    __aicore__ inline void ScatterAddValueRowsInUb(uint64_t rowNums, uint64_t rowMteMode, uint64_t xStartRow) {
        if (rowMteMode == 0 || rowMteMode == 2) {
            // indices updates one to one
            this->DoRowsScatterAddAggOneByOne(rowNums, this->updatesDim1, xStartRow);
        } else if (rowMteMode == 1) {
            // updates是循环搬运上来的，中间有气泡
            uint64_t indicesDim1Aligned = ((this->indicesDim1 + 8 - 1) / 8) * 8;
            this->DoRowsScatterAddAggOneByOne(rowNums, indicesDim1Aligned, xStartRow);
        }
    }

    __aicore__ inline void DoRowsScatterAddAggOneByOne(uint64_t rowNums, uint64_t updatesBlockLengh, uint64_t xStartRow) {
        if constexpr (is_same<T, float>::value || is_same<T, int32_t>::value) {
            uint64_t mask[1];
            uint64_t aligned = 32 / sizeof(T);
            for (uint64_t i = 0; i < rowNums; i++) {
                for (uint64_t j = 0; j < this->indicesDim1; j++) {
                    int32_t indexValue = this->indicesLocalTensor.GetValue(i * this->indicesDim1 + j);
                    indexValue = indexValue < 0 ? indexValue + this->xDim1 : indexValue;
                    uint32_t dst = (xStartRow + i) * this->xDim1 + indexValue;
                    int32_t dstAligned = (dst / aligned) * aligned;
                    mask[0] = 0b1 << (dst - dstAligned);
                    pipe_barrier(PIPE_V);
                    Adds(this->xLocalTensor[dstAligned], this->xLocalTensor[dstAligned], this->updatesValue, mask, 1, {1,1,8,8});
                    pipe_barrier(PIPE_V);
                }
            }
        } else {
            for (uint64_t i = 0; i < rowNums; i++) {
                for (uint64_t j = 0; j < this->indicesDim1; j++) {
                    int32_t indexValue = this->indicesLocalTensor.GetValue(i * this->indicesDim1 + j);
                    indexValue = indexValue < 0 ? indexValue + this->xDim1 : indexValue;
                    uint32_t dst = (xStartRow + i) * this->xDim1 + indexValue;
                    T value = this->xLocalTensor.GetValue(dst) + this->updatesValue;
                    this->xLocalTensor.SetValue(dst, value);
                }
            }
        }
    }
private:
    T updatesValue = 0;
};


template <typename T, typename U>
class CacheXScatterValue : public CacheXScatterAddBase<T, U> {
public:
    __aicore__ inline void Process() {
        this->DoScatterValue();
    }

private:
    __aicore__ inline void DoScatterValue() {
        this->updatesValue = this->updatesGm.GetValue(0);
        this->GetCoreTasks();
        if (this->needTranspose) {
            this->DoColsScatterValue();
        } else {
            this->DoRowsScatterValue();
        }
    }

    __aicore__ inline void DoColsScatterValue() {
        this->GetColsXAggParams();
        for (uint64_t i = 0; i <= this->aggTimes; i++) {
            if (i == this->aggTimes && this->aggLeftTasks == 0) {
                break;
            }
            uint64_t taskNums = (i == this->aggTimes ? this->aggLeftTasks : this->aggTasks);
            uint64_t startTask = this->coreStartTask + i * this->aggTasks;
            this->CopyInXCols(startTask, taskNums);
            for (uint64_t j = 0; j < this->indicesDim0; j++) {
                // 搬入一行indices及其对应的updates
                uint64_t mteStart = j * this->indicesDim1 + startTask;
                this->CopyInIndices(mteStart, taskNums);
                this->PIPE_MTE2_S();
                this->ColsScatterOneByOne(taskNums);
                this->PIPE_S_MTE2(); // 搬运等待SetValue
            }
            this->PIPE_S_MTE3();
            this->CopyOutXCols(startTask, taskNums);
        }
    }

    __aicore__ inline void ColsScatterOneByOne(uint64_t tasks, uint64_t bufferId=0, uint64_t startTask=0) {
        uint64_t aligned = 32 / sizeof(T);
        uint64_t strides = ((tasks + aligned - 1) / aligned) * aligned;
        uint64_t offset = bufferId * INDICES_LOCAL_LENGTH / 2;
        for (uint64_t i = 0; i < tasks; i++) {
            int32_t indexValue = this->indicesLocalTensor[offset].GetValue(i);
            indexValue = indexValue < 0 ? indexValue + this->xDim0 : indexValue;
            int32_t dst = indexValue * strides + i;
            this->xLocalTensor.SetValue(dst, this->updatesValue);
        }
    }

    __aicore__ inline void DoRowsScatterValue() {
        this->GetRowsXAggParams();
        for (uint64_t i = 0; i <= this->aggTimes; i++) {
            if (i == this->aggTimes && this->aggLeftTasks == 0) {
                break;
            }
            uint64_t tasks = (i == this->aggTimes ? this->aggLeftTasks : this->aggTasks);
            uint64_t startTask = this->coreStartTask + i * this->aggTasks;
            this->CopyInXRows(startTask, tasks);
            if (this->indicesDim1 > INDICES_LOCAL_LENGTH) {
                this->DoRowsScatterValueSliceIndices(startTask, tasks);
            } else {
                this->DoRowsScatterValueAggIndices(startTask, tasks);
            }
            this->PIPE_S_MTE3();
            this->CopyOutXRows(startTask, tasks);
        }
    }

    __aicore__ inline void DoRowsScatterValueSliceIndices(uint64_t startTask, uint64_t tasks) {
        // 行内切块
        uint64_t sliceBlockNums = this->indicesDim1 / INDICES_LOCAL_LENGTH;
        uint64_t leftIndicesNums = this->indicesDim1 - sliceBlockNums * INDICES_LOCAL_LENGTH;
        for (uint64_t i = 0; i <= sliceBlockNums; i++) {
            if (i == sliceBlockNums && leftIndicesNums == 0) {
                break;
            }
            uint64_t nowNums = (i == sliceBlockNums ? leftIndicesNums : INDICES_LOCAL_LENGTH);
            // 处理tasks
            for (uint64_t j = 0; j < tasks; j++) {
                uint64_t mteStart = (startTask + j) * this->indicesDim1 + i * INDICES_LOCAL_LENGTH;
                this->CopyInIndices(mteStart, nowNums);
                this->PIPE_MTE2_S();
                // 处理每个索引
                this->DoRowsScatterSliceOneByOne(nowNums, j);
                this->PIPE_S_MTE2();
            }
        }
    }

    __aicore__ inline void DoRowsScatterSliceOneByOne(uint64_t indicesNums, uint64_t taskId) {
        for (uint64_t i = 0; i < indicesNums; i++) {
            int32_t indexValue = this->indicesLocalTensor.GetValue(i);
            indexValue = indexValue < 0 ? indexValue + this->xDim1 : indexValue;
            uint32_t dst = taskId * this->xDim1 + indexValue;
            this->xLocalTensor.SetValue(dst, this->updatesValue);
        }
    }

    __aicore__ inline void DoRowsScatterValueAggIndices(uint64_t startTask, uint64_t tasks) {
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
            uint64_t trueNums = (i == mteTimes ? leftNums : mteNums);
            uint64_t mteStart = (startTask + i * mteNums) * this->indicesDim1;
            this->CopyInIndices(mteStart, trueNums * this->indicesDim1);
            this->PIPE_MTE2_S();
            // 处理搬入的索引行
            this->ScatterRowsInUb(trueNums, rowMteMode, i * mteNums);
            this->PIPE_S_MTE2();
        }
    }

    __aicore__ inline void ScatterRowsInUb(uint64_t rowNums, uint64_t rowMteMode, uint64_t xStartRow) {
        if (rowMteMode == 0 || rowMteMode == 2) {
            // indices updates one to one
            this->DoRowsScatterAggOneByOne(rowNums, this->updatesDim1, xStartRow);
        } else if (rowMteMode == 1) {
            // updates是循环搬运上来的，中间有气泡
            uint64_t indicesDim1Aligned = ((this->indicesDim1 + 8 - 1) / 8) * 8;
            this->DoRowsScatterAggOneByOne(rowNums, indicesDim1Aligned, xStartRow);
        }
    }

    __aicore__ inline void DoRowsScatterAggOneByOne(uint64_t rowNums, uint64_t updatesBlockLengh, uint64_t xStartRow) {
        for (uint64_t i = 0; i < rowNums; i++) {
            for (uint64_t j = 0; j < this->indicesDim1; j++) {
                int32_t indexValue = this->indicesLocalTensor.GetValue(i * this->indicesDim1 + j);
                indexValue = indexValue < 0 ? indexValue + this->xDim1 : indexValue;
                uint32_t dst = (xStartRow + i) * this->xDim1 + indexValue;
                this->xLocalTensor.SetValue(dst, this->updatesValue);
            }
        }
    }
private:
    T updatesValue = 0;
};

template <typename T, typename U>
class ScatterElementsTwoDims {
public:
    __aicore__ inline ScatterElementsTwoDims() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR updates,
                                const ScatterElementsV2TilingData* tilingData, TPipe* tPipe) {
        this->needTranspose = tilingData->needTranspose;
        this->mode = tilingData->mode;
        this->coreNums = tilingData->coreNums;
        this->updatesIsScalar = tilingData->updatesIsScalar;
        this->xDim0 = tilingData->xDim0;
        this->xDim1 = tilingData->xDim1;
        this->indicesDim0 = tilingData->indicesDim0;
        this->indicesDim1 = tilingData->indicesDim1;
        this->updatesDim0 = tilingData->updatesDim0;
        this->updatesDim1 = tilingData->updatesDim1;

        this->xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        this->updatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(updates));
        this->indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(indices));

        TPipe* pipe = tPipe;
        TBuf<TPosition::VECCALC> allUbBuf;
        pipe->InitBuffer(allUbBuf, 49000 * 4);
        this->allUbLocal = allUbBuf.Get<uint8_t>();
    }

    __aicore__ inline void Process() {
        this->DoScatterElements();
    }
private:
    __aicore__ inline void DoScatterElements() {
        if (this->mode == 0 && this->updatesIsScalar) {
            CacheXScatterValue<T, U> op;
            op.Init(this->xGm, this->indicesGm, this->updatesGm, this->allUbLocal);
            op.SetXInfo(this->xDim0, this->xDim1);
            op.SetIndicesInfo(this->indicesDim0, this->indicesDim1);
            op.SetupdatesInfo(this->updatesDim0, this->updatesDim1);
            op.SetCoreNums(this->coreNums);
            op.SetTranspose(this->needTranspose);
            op.Process();
        }
        if (this->mode == 1 && this->updatesIsScalar) {
            CacheXScatterAddValue<T, U> op;
            op.Init(this->xGm, this->indicesGm, this->updatesGm, this->allUbLocal);
            op.SetXInfo(this->xDim0, this->xDim1);
            op.SetIndicesInfo(this->indicesDim0, this->indicesDim1);
            op.SetupdatesInfo(this->updatesDim0, this->updatesDim1);
            op.SetCoreNums(this->coreNums);
            op.SetTranspose(this->needTranspose);
            op.Process();
        }
        if (this->mode == 0 && !this->updatesIsScalar) {
            CacheXScatter<T, U> op;
            op.Init(this->xGm, this->indicesGm, this->updatesGm, this->allUbLocal);
            op.SetXInfo(this->xDim0, this->xDim1);
            op.SetIndicesInfo(this->indicesDim0, this->indicesDim1);
            op.SetupdatesInfo(this->updatesDim0, this->updatesDim1);
            op.SetCoreNums(this->coreNums);
            op.SetTranspose(this->needTranspose);
            op.Process();
        }
        if (this->mode == 1 && !this->updatesIsScalar) {
            CacheXScatterAdd<T, U> op;
            op.Init(this->xGm, this->indicesGm, this->updatesGm, this->allUbLocal);
            op.SetXInfo(this->xDim0, this->xDim1);
            op.SetIndicesInfo(this->indicesDim0, this->indicesDim1);
            op.SetupdatesInfo(this->updatesDim0, this->updatesDim1);
            op.SetCoreNums(this->coreNums);
            op.SetTranspose(this->needTranspose);
            op.Process();
        }
    }

private:
    LocalTensor<uint8_t> allUbLocal;
    GlobalTensor<U> indicesGm;
    GlobalTensor<T> updatesGm;
    GlobalTensor<T> xGm;
    bool needTranspose = false;
    int32_t mode = 0;
    int32_t coreNums = 0;
    bool updatesIsScalar = false;
    uint64_t xDim0 = 0;
    uint64_t xDim1 = 0;
    uint64_t indicesDim0 = 0;
    uint64_t indicesDim1 = 0;
    uint64_t updatesDim0 = 0;
    uint64_t updatesDim1 = 0;
};
}
#endif

