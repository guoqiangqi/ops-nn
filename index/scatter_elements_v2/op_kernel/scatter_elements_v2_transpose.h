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
 * \file scatter_elements_v2_transpose.h
 * \brief
 */

#ifndef SCATTER_ELEMENTS_TRANSPOSE_H
#define SCATTER_ELEMENTS_TRANSPOSE_H
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
constexpr uint32_t CACHE_CAPACITY = 16384;
constexpr uint32_t BYTE_ALIGNMENT = 32;
constexpr uint32_t BASE_TILE_SIZE = 128;

template <typename T, typename U>
class ScatterElementsTranspose {
public:
    __aicore__ inline ScatterElementsTranspose() {}

    __aicore__ inline void Init(GlobalTensor<T>& srcGm, GlobalTensor<U>& dstGm, LocalTensor<uint8_t>& allUbLocal) {
        this->srcGm = srcGm;
        this->dstGm = dstGm;
        this->allUbLocal = allUbLocal;
        // 分配ub空间
        this->srcUbLocal = this->allUbLocal.template ReinterpretCast<T>(); // 类型为T，但给其分配U的空间，以在有需要时原地cast
        this->dstUbLocal = this->allUbLocal[CACHE_CAPACITY * sizeof(U)].template ReinterpretCast<U>();
        this->gatherIndices = this->allUbLocal[CACHE_CAPACITY * sizeof(U) + CACHE_CAPACITY * sizeof(U)].template ReinterpretCast<uint32_t>();
    }

    __aicore__ inline void SetShape(uint32_t batchSize, uint32_t rows, uint32_t cols) {
        this->batchSize = batchSize;
        this->rows = rows;
        this->cols = cols;
    }

    __aicore__ inline void SetCoreNums(uint32_t coreNums) {
        this->coreNums = coreNums;
    }

    __aicore__ inline void Process() {
        this->InitGatherIndices();
        this->PIPE_V_S();
        uint64_t batchCores = this->coreNums / this->batchSize; // 每个batch可用的核数
        batchCores = batchCores > 0 ? batchCores : 1;
        if (this->cols >= this->rows) {
            // 按列分核
            uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
            uint32_t baseCols = this->cols / batchCores; // batch上的core需要处理的列数
            uint32_t extraCols = this->cols % batchCores; // batch上的core需要处理的额外列数
            // 重新划分，以让整块列数对齐
            baseCols = ((baseCols + aliged - 1) / aliged) * aliged;
            batchCores = this->cols / baseCols;
            extraCols = this->cols - batchCores * baseCols;
            uint32_t coreId = -1;
            // 处理每个batch
            for (uint32_t i = 0; i < this->batchSize; i++) {
                // 处理每个batch的每个列块
                uint32_t batchSrcGm = i * this->rows * this->cols; // 每个batch的起始地址
                uint32_t batchDstGm = i * this->cols * this->rows; // 每个batch的起始地址
                for (uint32_t j = 0; j <= batchCores; j++) {
                    if (j == batchCores && extraCols == 0) {
                        break;
                    }
                    uint64_t transposeCols = j == batchCores ? extraCols : baseCols; // 要处理的列数
                    uint64_t transposeStartCol = j * baseCols; // 要处理的起始列
                    this->GetFreeCore(coreId); // 获取空闲核，用于处理当前块
                    if (GetBlockIdx() != coreId) {
                        continue;
                    }
                    // 当前核处理当前块
                    this->ProcessTask(transposeStartCol, transposeCols, batchSrcGm, batchDstGm, this->rows);

                }
            }
        } else {
            // 按行分核
            uint32_t baseRows = this->rows / batchCores;
            uint32_t extraRows = this->rows % batchCores;
        }

    }

private:
    __aicore__ inline void InitGatherIndices() {
        uint32_t taskRows = BASE_TILE_SIZE;
        uint32_t taskCols = BASE_TILE_SIZE;
        auto offsetLocal = this->gatherIndices.template ReinterpretCast<int32_t>();
        Duplicate(offsetLocal, 0, taskRows * taskCols);
        PipeBarrier<PIPE_V>();
        CreateVecIndex(offsetLocal, 0, taskRows);
        PipeBarrier<PIPE_V>();
        Muls(offsetLocal, offsetLocal, (int32_t)(taskCols * sizeof(int32_t)), taskRows);
        PipeBarrier<PIPE_V>();
        
        constexpr uint32_t BATCH_SIZE = 8;
        uint32_t batches = taskCols / BATCH_SIZE;
        uint32_t remainder = taskCols % BATCH_SIZE;
        
        for (uint32_t batchIdx = 0; batchIdx < batches; ++batchIdx) {
            uint32_t startCol = batchIdx * BATCH_SIZE + 1;
            for (uint32_t i = 0; i < BATCH_SIZE; ++i) {
                uint32_t colIdx = startCol + i;
                Add(offsetLocal[colIdx * taskRows], offsetLocal[colIdx * taskRows], offsetLocal, taskRows);
                PipeBarrier<PIPE_V>();
                Adds(offsetLocal[colIdx * taskRows], offsetLocal[colIdx * taskRows], (int32_t)(colIdx * sizeof(int32_t)), taskRows);
                PipeBarrier<PIPE_V>();
            }
        }
        
        if (remainder > 0) {
            uint32_t startCol = batches * BATCH_SIZE + 1;
            for (uint32_t i = 0; i < remainder; ++i) {
                uint32_t colIdx = startCol + i;
                Add (offsetLocal[colIdx * taskRows], offsetLocal[colIdx * taskRows], offsetLocal, taskRows);
                PipeBarrier<PIPE_V>();
                Adds(offsetLocal[colIdx * taskRows], offsetLocal[colIdx * taskRows], (int32_t)(colIdx * sizeof(int32_t)), taskRows);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void GetFreeCore(uint32_t& coreId) {
        coreId += 1;
        if (coreId == this->coreNums) {
            coreId = 0;
        }
    }

    __aicore__ inline void ProcessTask(uint32_t startCol, uint32_t taskCols, uint32_t batchSrcGm, uint32_t batchDstGm,
                                       uint32_t taskRows) {
        // 对rows和cols都按BASE_TILE_SIZE分核，方便双重for循环处理每一块。
        // 对taskCols按BASE_TILE_SIZE分核
        uint32_t colBlocks = taskCols / BASE_TILE_SIZE;
        uint32_t colLeft = taskCols % BASE_TILE_SIZE;
        // 对taskRows按BASE_TILE_SIZE分核
        uint32_t rowBlocks = taskRows / BASE_TILE_SIZE;
        uint32_t rowLeft = taskRows % BASE_TILE_SIZE;
        
        // 双重for循环处理每一块
        for (uint32_t rowBlockIdx = 0; rowBlockIdx <= rowBlocks; rowBlockIdx++) {
            if (rowBlockIdx == rowBlocks && rowLeft == 0) {
                break;
            }
            uint32_t rowSize = (rowBlockIdx == rowBlocks ? rowLeft : BASE_TILE_SIZE); 
            for (uint32_t colBlockIdx = 0; colBlockIdx <= colBlocks; colBlockIdx++) {
                if (colBlockIdx == colBlocks && colLeft == 0) {
                    break;
                }
                uint32_t colSize = (colBlockIdx == colBlocks ? colLeft : BASE_TILE_SIZE); 
                // 计算当前块的起始地址
                uint32_t srcOffset = (batchSrcGm + rowBlockIdx * BASE_TILE_SIZE * this->cols + startCol + colBlockIdx * BASE_TILE_SIZE);
                uint32_t dstOffset = (batchDstGm + (startCol + colBlockIdx * BASE_TILE_SIZE) * this->rows + rowBlockIdx * BASE_TILE_SIZE);
                // 从全局内存加载当前块到ub
                this->LoadDataToUb(srcOffset, rowSize, colSize);
                this->PIPE_MTE2_S();
                this->DoTranspose(CACHE_CAPACITY);
                this->PIPE_V_S();
                // 存储当前块到全局内存
                this->StoreDataToGm(dstOffset, rowSize, colSize);
            }
        }
    }

    __aicore__ inline void LoadDataToUb(uint32_t srcOffset, uint32_t rowSize, uint32_t colSize) {
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        uint32_t colSizeAligned = (colSize + aliged - 1) / aliged * aliged;
        uint32_t dstStride = (BASE_TILE_SIZE - colSizeAligned) / aliged;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowSize),
            static_cast<uint32_t>(colSize * sizeof(T)),
            static_cast<uint32_t>(this->cols * sizeof(T) - colSize * sizeof(T)), // 源数据上前一块数据的尾，到下一块数据的头的字节数
            dstStride, // 目的数据前一块数据的尾，到下一块数据的头的距离，单位为32字节
            0
        };
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        DataCopyPad(this->srcUbLocal[0], this->srcGm[srcOffset], copyParams, padParams);
    }

    __aicore__ inline void DoTranspose(uint32_t cacheCapacity) {
        uint32_t halfNums = cacheCapacity / 2;
        Gather(this->dstUbLocal, this->srcUbLocal, this->gatherIndices, 0, halfNums);
        PipeBarrier<PIPE_V>();
        Gather(this->dstUbLocal[halfNums], this->srcUbLocal[halfNums], this->gatherIndices[halfNums], 0, halfNums);
        this->PIPE_V_S();
    }

    __aicore__ inline void StoreDataToGm(uint32_t dstOffset, uint32_t rowSize, uint32_t colSize) {
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(U);
        uint32_t rowSizeAligned = (rowSize + aliged - 1) / aliged * aliged;
        uint32_t srcStride = (BASE_TILE_SIZE - rowSizeAligned) / aliged;
        DataCopyExtParams dstCopyParams{
            static_cast<uint16_t>(colSize),
            static_cast<uint32_t>(rowSize * sizeof(U)),
            srcStride, // 源数据前一块数据的尾，到下一块数据的头的距离，单位为32字节
            static_cast<uint32_t>(this->rows * sizeof(U) - rowSize * sizeof(U)), // 目的数据前一块数据的尾，到下一块数据的头的距离，单位为字节
            0
        };
        DataCopyPad(this->dstGm[dstOffset], this->dstUbLocal[0], dstCopyParams);
        this->PIPE_MTE3_S();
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
private:
    GlobalTensor<T> srcGm;
    GlobalTensor<U> dstGm;
    LocalTensor<uint8_t> allUbLocal;
    uint32_t batchSize;
    uint32_t rows;
    uint32_t cols; 
    uint32_t coreNums;
    
    LocalTensor<T> srcUbLocal;
    LocalTensor<U> dstUbLocal;
    LocalTensor<uint32_t> gatherIndices;
};
}
#endif