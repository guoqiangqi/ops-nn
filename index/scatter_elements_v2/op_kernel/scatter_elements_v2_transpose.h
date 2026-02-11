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

template <typename T, typename U>
class ScatterElementsTranspose {
public:
    __aicore__ inline ScatterElementsTranspose() {}

    __aicore__ inline void Init(GlobalTensor<T>& srcGm, GlobalTensor<U>& dstGm, LocalTensor<uint8_t>& allUbLocal) {
        this->srcGm = srcGm;
        this->dstGm = dstGm;
        this->allUbLocal = allUbLocal;
    }

    __aicore__ inline void SetShape(uint32_t rows, uint32_t cols) {
        this->rows = rows;
        this->cols = cols;
    }

    __aicore__ inline void SetCoreNums(uint32_t coreNums) {
        this->coreNums = coreNums;
    }

    __aicore__ inline void Process() {
        uint32_t coreId = GetBlockIdx();
        uint32_t startCol = 0;
        uint32_t taskCols = 0;
        this->CalculateTaskRange(coreId, startCol, taskCols);
        this->ProcessTask(startCol, taskCols);
    }

private:
    __aicore__ inline void CalculateTaskRange(uint32_t coreId, uint32_t& startCol, uint32_t& taskCols) {
        uint32_t baseCols = this->cols / this->coreNums;
        uint32_t extraCols = this->cols % this->coreNums;
        
        if (coreId < extraCols) {
            startCol = coreId * (baseCols + 1);
            taskCols = baseCols + 1;
        } else {
            startCol = extraCols * (baseCols + 1) + (coreId - extraCols) * baseCols;
            taskCols = baseCols;
        }
    }

    __aicore__ inline void ProcessTask(uint32_t startCol, uint32_t taskCols) {
        constexpr uint32_t MAX_TILE_SIZE = 256;
        constexpr uint32_t UB_CAPACITY = 12800;
        constexpr uint32_t BYTE_ALIGNMENT = 32;
        constexpr uint32_t MAX_ALLOC_SIZE = 512;
        
        uint32_t alignmentUnit = BYTE_ALIGNMENT / sizeof(T);
        this->tileSizeAligned = ((MAX_ALLOC_SIZE + alignmentUnit - 1) / alignmentUnit) * alignmentUnit;
        
        uint32_t baseRows = UB_CAPACITY / this->tileSizeAligned;
        uint32_t rowAlignmentUnit = BYTE_ALIGNMENT / sizeof(U);
        this->rowsPerIteration = (baseRows / rowAlignmentUnit) * rowAlignmentUnit;
        
        uint64_t maxSrcSize = this->rowsPerIteration * this->tileSizeAligned * sizeof(T);
        uint64_t maxCastSize = this->rowsPerIteration * this->tileSizeAligned * sizeof(U);
        uint64_t maxDstSize = this->tileSizeAligned * this->rowsPerIteration * sizeof(U);
        uint64_t maxGatherIndicesSize = this->tileSizeAligned * this->rowsPerIteration * sizeof(uint32_t);
        
        this->srcUbLocal = this->allUbLocal.ReinterpretCast<T>();
        this->castUbLocal = this->allUbLocal[maxSrcSize].ReinterpretCast<U>();
        this->dstUbLocal = this->allUbLocal[maxSrcSize + maxCastSize].ReinterpretCast<U>();
        this->gatherIndices = this->allUbLocal[maxSrcSize + maxCastSize + maxDstSize].ReinterpretCast<uint32_t>();
        
        this->ProcessColumnChunks(startCol, taskCols, MAX_TILE_SIZE);
    }

    __aicore__ inline void ProcessColumnChunks(uint32_t startCol, uint32_t taskCols, uint32_t maxTileSize) {
        uint32_t alignmentUnit = 32 / sizeof(T);
        uint32_t fullChunks = taskCols / maxTileSize;
        uint32_t remainder = taskCols % maxTileSize;
        
        for (uint32_t colChunkIdx = 0; colChunkIdx < fullChunks; ++colChunkIdx) {
            this->colOffset = colChunkIdx * maxTileSize;
            
            if (colChunkIdx == fullChunks - 1 && remainder > 0) {
                this->currentCols = maxTileSize + remainder;
            } else {
                this->currentCols = maxTileSize;
            }
            
            this->currentColsAligned = ((this->currentCols + alignmentUnit - 1) / alignmentUnit) * alignmentUnit;
            
            this->ProcessRowChunks(startCol);
        }
        
        if (fullChunks == 0 && remainder > 0) {
            this->colOffset = 0;
            this->currentCols = remainder;
            this->currentColsAligned = ((this->currentCols + alignmentUnit - 1) / alignmentUnit) * alignmentUnit;
            this->ProcessRowChunks(startCol);
        }
    }

    __aicore__ inline void ProcessRowChunks(uint32_t startCol) {
        uint32_t totalRowChunks = (this->rows + this->rowsPerIteration - 1) / this->rowsPerIteration;
        
        for (uint32_t rowChunkIdx = 0; rowChunkIdx < totalRowChunks; ++rowChunkIdx) {
            this->rowOffset = rowChunkIdx * this->rowsPerIteration;
            this->currentRows = this->rows - this->rowOffset;
            if (this->currentRows > this->rowsPerIteration) {
                this->currentRows = this->rowsPerIteration;
            }
            
            this->ProcessTile(startCol);
        }
    }

    __aicore__ inline void ProcessTile(uint32_t startCol) {
        this->LoadDataToUb(startCol);
        this->CastAndTranspose();
        this->PIPE_V_S(); // 等待transpose的完成
        this->StoreDataToGm(startCol);
    }

    __aicore__ inline void LoadDataToUb(uint32_t startCol) {
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(this->currentRows),
            static_cast<uint32_t>(this->currentCols * sizeof(T)),
            static_cast<uint32_t>(this->cols * sizeof(T) - this->currentCols * sizeof(T)), // 源数据上前一块数据的尾，到下一块数据的头的字节数
            0,
            0
        };
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        
        uint64_t srcOffset = this->rowOffset * this->cols + (startCol + this->colOffset);
        DataCopyPad(this->srcUbLocal[0], this->srcGm[srcOffset], copyParams, padParams);
        this->PIPE_MTE2_S();
    }

    __aicore__ inline void CastAndTranspose() {
        constexpr uint32_t BYTE_ALIGNMENT = 32;
        uint32_t rowAlignmentUnit = BYTE_ALIGNMENT / sizeof(U);
        
        Cast(this->castUbLocal, this->srcUbLocal, RoundMode::CAST_NONE, this->currentRows * this->currentColsAligned);
        this->PIPE_V_S();
        
        this->currentRowsAligned = ((this->currentRows + rowAlignmentUnit - 1) / rowAlignmentUnit) * rowAlignmentUnit;
        this->CreateTransposeIndices();
        this->PerformGatherTranspose();
    }

    __aicore__ inline void CreateTransposeIndices() {
        Duplicate(this->gatherIndices.template ReinterpretCast<int32_t>(), 0, this->currentCols * this->currentRowsAligned);
        PipeBarrier<PIPE_V>();
        
        auto gatherIndicesInt32 = this->gatherIndices.template ReinterpretCast<int32_t>();
        CreateVecIndex(gatherIndicesInt32, 0, this->currentRows);
        PipeBarrier<PIPE_V>();
        Muls(gatherIndicesInt32, gatherIndicesInt32, (int32_t)(this->currentColsAligned * sizeof(U)), this->currentRows);
        PipeBarrier<PIPE_V>();
        
        for (uint32_t i = 1; i < this->currentCols; i++) {
            Add(gatherIndicesInt32[i * this->currentRowsAligned], gatherIndicesInt32[i * this->currentRowsAligned], gatherIndicesInt32, this->currentRows);
            PipeBarrier<PIPE_V>();
            Adds(gatherIndicesInt32[i * this->currentRowsAligned], gatherIndicesInt32[i * this->currentRowsAligned], (int32_t)(i * sizeof(U)), this->currentRows);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PerformGatherTranspose() {
        Gather(this->dstUbLocal, this->castUbLocal, this->gatherIndices, 0, this->currentCols * this->currentRowsAligned);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void StoreDataToGm(uint32_t startCol) {
        DataCopyExtParams dstCopyParams{
            static_cast<uint16_t>(this->currentCols),
            static_cast<uint32_t>(this->currentRows * sizeof(U)),
            0,
            static_cast<uint32_t>(this->rows * sizeof(U) - this->currentRows * sizeof(U)),
            0
        };
        DataCopyPadExtParams<U> dstPadParams{true, 0, 0, 0};
        
        uint64_t dstOffset = (startCol + this->colOffset) * this->rows + this->rowOffset;
        DataCopyPad(this->dstGm[dstOffset], this->dstUbLocal[0], dstCopyParams, dstPadParams);
        this->PIPE_V2G_S();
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
    uint32_t rows;
    uint32_t cols; 
    uint32_t coreNums;
    
    uint32_t tileSize;
    uint32_t tileSizeAligned;
    uint32_t rowsPerIteration;
    LocalTensor<T> srcUbLocal;
    LocalTensor<U> castUbLocal;
    LocalTensor<U> dstUbLocal;
    LocalTensor<uint32_t> gatherIndices;
    uint32_t colOffset;
    uint32_t currentCols;
    uint32_t currentColsAligned;
    uint32_t rowOffset;
    uint32_t currentRows;
    uint32_t currentRowsAligned;
};
}
#endif