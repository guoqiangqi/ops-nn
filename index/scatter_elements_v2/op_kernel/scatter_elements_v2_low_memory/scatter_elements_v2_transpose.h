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
 * \brief 完成transpose与cast功能，当T为bool时反向transpose时会将非0值归一
 * 正向transpose时:MODE=0
 * T: float U: float
 * T: int32_t U: int32_t
 * T: half U: float
 * T: bf16 U: float
 * T: uint8 U: half
 * T: int8 U: half
 * T: bool U: half
 * T: int64 U: int32
 * 反向transpose时:MODE=1
 * T: float U: float
 * T: int32_t U: int32_t
 * T: half U: float
 * T: bf16 U: float
 * T: uint8 U: half
 * T: int8 U: half
 * T: bool U: half
 * todo: 未考虑rows是这块的rows。行与行之间有间隔。
 */

#ifndef SCATTER_ELEMENTS_TRANSPOSE_H
#define SCATTER_ELEMENTS_TRANSPOSE_H
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
using namespace std;
constexpr uint32_t CACHE_CAPACITY = 16384;
constexpr uint32_t BYTE_ALIGNMENT = 32;
constexpr uint32_t BASE_TILE_SIZE = 128;

template <typename T, typename U, const uint32_t MODE>
class ScatterElementsBatchTranspose {
public:
    __aicore__ inline ScatterElementsBatchTranspose() {}

    __aicore__ inline void Init(GlobalTensor<T>& srcGm, GlobalTensor<U>& dstGm, LocalTensor<uint8_t>& allUbLocal) {
        this->srcGm = srcGm;
        this->dstGm = dstGm;
        this->allUbLocal = allUbLocal;
        // 分配ub空间
        this->srcUbLocal = this->allUbLocal.template ReinterpretCast<U>(); // 在有需要时原地cast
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
        // todo1: rows < 64 或者 cols < 64 时，按照64 * 64切分，省出一些空间调整数据布局，搬入搬出都可以整块，大幅提升性能。
        // todo2：rows * cols < 16384时，单核单次可以处理多个batch，大幅提升性能。
        this->InitGatherIndices();
        this->PIPE_V_S();
        if (this->cols >= this->rows) {
            this->ProcessByColumns();
        } else {
            this->ProcessByRows();
        }
    }

private:
    __aicore__ inline void ProcessByColumns() {
        uint64_t batchCores = this->coreNums / this->batchSize; // 每个batch可用的核数
        batchCores = batchCores > 0 ? batchCores : 1;
        
        // 按列分核
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T); // todo: 可能向32对齐性能更好。
        uint32_t baseCols = this->cols / batchCores; // batch上的core需要处理的列数
        uint32_t extraCols = this->cols % batchCores; // batch上的core需要处理的额外列数
        // 重新划分，以让整块列数对齐
        baseCols = ((baseCols + aliged - 1) / aliged) * aliged;
        batchCores = this->cols / baseCols;
        extraCols = this->cols - batchCores * baseCols;
        uint32_t coreId = 0;
        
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
                this->GetNextCore(coreId); // 获取下一个核，用于处理当前块
                if (GetBlockIdx() != coreId) {
                    continue;
                }
                // 当前核处理当前块
                this->ProcessTask(transposeStartCol, transposeCols, batchSrcGm, batchDstGm, 0, this->rows);
            }
        }
    }

    __aicore__ inline void ProcessByRows() {
        uint64_t batchCores = this->coreNums / this->batchSize; // 每个batch可用的核数
        batchCores = batchCores > 0 ? batchCores : 1;
        
        // 按行分核，以复用this->ProcessTask为主要设计思路
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        uint32_t baseRows = this->rows / batchCores;
        uint32_t extraRows = this->rows % batchCores;
        // 重新划分，以让整块行数对齐
        baseRows = ((baseRows + aliged - 1) / aliged) * aliged;
        batchCores = this->rows / baseRows;
        extraRows = this->rows - batchCores * baseRows;
        uint32_t coreId = 0;
        
        // 处理每个batch
        for (uint32_t i = 0; i < this->batchSize; i++) {
            // 处理每个batch的每个行块
            uint32_t batchSrcGm = i * this->rows * this->cols; // 每个batch的起始地址
            uint32_t batchDstGm = i * this->cols * this->rows; // 每个batch的起始地址
            for (uint32_t j = 0; j <= batchCores; j++) {
                if (j == batchCores && extraRows == 0) {
                    break;
                }
                uint64_t transposeRows = j == batchCores ? extraRows : baseRows; // 要处理的行数
                uint64_t transposeStartRow = j * baseRows; // 要处理的起始行
                uint64_t transposeCols = this->cols; // 要处理的列数
                uint64_t transposeStartCol = 0; // 要处理的起始列
                this->GetNextCore(coreId); // 获取下一个核，用于处理当前块
                if (GetBlockIdx() != coreId) {
                    continue;
                }
                // 当前核处理当前块
                this->ProcessTask(transposeStartCol, transposeCols, batchSrcGm, batchDstGm, transposeStartRow, transposeRows);
            }
        }
    }

private:
    __aicore__ inline void InitGatherIndices() {
        // rows = 128, cols = 128
        uint32_t taskRows = BASE_TILE_SIZE;
        uint32_t taskCols = BASE_TILE_SIZE;
        auto offsetLocal = this->gatherIndices.template ReinterpretCast<int32_t>();
        Duplicate(offsetLocal, 0, taskRows * taskCols);
        PipeBarrier<PIPE_V>();
        CreateVecIndex(offsetLocal, 0, taskRows);
        PipeBarrier<PIPE_V>();
        Muls(offsetLocal, offsetLocal, (int32_t)(taskCols * sizeof(U)), taskRows);
        PipeBarrier<PIPE_V>();
        for (uint64_t i = 1; i < taskCols; i++) {
            Add(offsetLocal[i * taskRows], offsetLocal[i * taskRows], offsetLocal, taskRows);
            PipeBarrier<PIPE_V>();
            Adds(offsetLocal[i * taskRows], offsetLocal[i * taskRows], (int32_t)(i * sizeof(U)), taskRows);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void GetNextCore(uint32_t& coreId) {
        coreId += 1;
        if (coreId == this->coreNums) {
            coreId = 0;
        }
    }

    __aicore__ inline void ProcessTask(uint32_t startCol, uint32_t taskCols, uint32_t batchSrcGm, uint32_t batchDstGm,
                                       uint32_t startRow, uint32_t taskRows) {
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
                uint32_t srcOffset = (batchSrcGm + (startRow + rowBlockIdx * BASE_TILE_SIZE) * this->cols + startCol + colBlockIdx * BASE_TILE_SIZE);
                uint32_t dstOffset = (batchDstGm + (startCol + colBlockIdx * BASE_TILE_SIZE) * this->rows + rowBlockIdx * BASE_TILE_SIZE + startRow);
                // 从全局内存加载当前块到ub
                this->LoadDataToUb(srcOffset, rowSize, colSize);
                this->PIPE_MTE2_S();
                this->DoTranspose(BASE_TILE_SIZE); // 无论有多少数据，都是做128 * 128的转置
                this->PIPE_V_S();
                // 存储当前块到全局内存
                this->StoreDataToGm(dstOffset, rowSize, colSize);
                this->PIPE_MTE3_S();
            }
        }
    }

    __aicore__ inline void LoadDataToUb(uint32_t srcOffset, uint32_t rowSize, uint32_t colSize) {
        if constexpr (MODE == 0) {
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
            if constexpr (is_same<T, float>::value || is_same<T, int32_t>::value) {
                // T与U相同
                DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
                DataCopyPad(this->srcUbLocal[0], this->srcGm[srcOffset], copyParams, padParams);
            }
            if constexpr (is_same<T, half>::value || is_same<T, bfloat16_t>::value ||
                        is_same<T, uint8_t>::value || is_same<T, int8_t>::value) {
                // T->U
                DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
                auto srcUbLocalT = this->srcUbLocal.template ReinterpretCast<T>()[CACHE_CAPACITY];
                DataCopyPad(srcUbLocalT, this->srcGm[srcOffset], copyParams, padParams);
                this->PIPE_MTE2_S();
                Cast(this->srcUbLocal, srcUbLocalT, RoundMode::CAST_NONE, CACHE_CAPACITY);
                this->PIPE_V_S();
            }
            if constexpr (is_same<T, bool>::value) {
                // T->uint8->U
                DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
                auto srcUbLocalT = this->srcUbLocal.template ReinterpretCast<T>()[CACHE_CAPACITY];
                DataCopyPad(srcUbLocalT, this->srcGm[srcOffset], copyParams, padParams);
                this->PIPE_MTE2_S();
                Cast(this->srcUbLocal, srcUbLocalT.template ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, CACHE_CAPACITY);
                this->PIPE_V_S();
            }
            if constexpr (is_same<T, int64_t>::value) {
                // T->U
                DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
                auto srcUbLocalT = this->srcUbLocal.template ReinterpretCast<T>();
                DataCopyPad(srcUbLocalT, this->srcGm[srcOffset], copyParams, padParams);
                this->PIPE_MTE2_S();
                Cast(this->srcUbLocal, srcUbLocalT, RoundMode::CAST_NONE, CACHE_CAPACITY);
                this->PIPE_V_S();
            }
        } else {
            uint32_t aliged = BYTE_ALIGNMENT / sizeof(U);
            uint32_t colSizeAligned = (colSize + aliged - 1) / aliged * aliged;
            uint32_t dstStride = (BASE_TILE_SIZE - colSizeAligned) / aliged;
            DataCopyExtParams copyParams{
                static_cast<uint16_t>(rowSize),
                static_cast<uint32_t>(colSize * sizeof(U)),
                static_cast<uint32_t>(this->cols * sizeof(U) - colSize * sizeof(U)), // 源数据上前一块数据的尾，到下一块数据的头的字节数
                dstStride, // 目的数据前一块数据的尾，到下一块数据的头的距离，单位为32字节
                0
            };
            DataCopyPadExtParams<U> padParams{true, 0, 0, 0};
            DataCopyPad(this->srcUbLocal[0], this->dstGm[srcOffset], copyParams, padParams);
        }
    }

    __aicore__ inline void DoTranspose(uint32_t rowSize) {
        uint32_t leftRows = rowSize / 2;
        uint32_t rightRows = rowSize - leftRows;
        if (leftRows > 0) {
            Gather(this->dstUbLocal, this->srcUbLocal, this->gatherIndices, 0, leftRows * BASE_TILE_SIZE);
            PipeBarrier<PIPE_V>();
        }
        if (rightRows > 0) {
            auto start = leftRows * BASE_TILE_SIZE;
            auto nums = rightRows * BASE_TILE_SIZE;
            Gather(this->dstUbLocal[start], this->srcUbLocal, this->gatherIndices[start], 0, nums);
        }
    }

    __aicore__ inline void StoreDataToGm(uint32_t dstOffset, uint32_t rowSize, uint32_t colSize) {
        if constexpr (MODE == 0) {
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
        } else {
            auto dstUbLocalT = this->dstUbLocal.template ReinterpretCast<T>();
            if constexpr (is_same<T, half>::value || is_same<T, bfloat16_t>::value ||
                        is_same<T, uint8_t>::value || is_same<T, int8_t>::value) {
                Cast(dstUbLocalT, this->dstUbLocal, RoundMode::CAST_NONE, CACHE_CAPACITY);
                this->PIPE_V_S();
            }
            if constexpr (is_same<T, bool>::value) {
                // 非0值需要先归1
                // 1. dstUbLocal与0比较大小，结果存入maskLocal
                // 2. dstUbLocal置1
                // 3. dstUbLocal根据maskLocal赋值为0
                // 4. dstUbLocal转为bool类型
                auto compareMaskLocal = this->srcUbLocal.template ReinterpretCast<uint8_t>();
                CompareScalar(compareMaskLocal, this->dstUbLocal, static_cast<half>(1), CMPMODE::LT, CACHE_CAPACITY);
                PipeBarrier<PIPE_V>();
                Duplicate(this->dstUbLocal, static_cast<half>(0), CACHE_CAPACITY);
                PipeBarrier<PIPE_V>();
                Select(this->dstUbLocal, compareMaskLocal, this->dstUbLocal, static_cast<half>(1), SELMODE::VSEL_TENSOR_SCALAR_MODE, CACHE_CAPACITY);
                PipeBarrier<PIPE_V>();
                Cast(this->dstUbLocal.template ReinterpretCast<uint8_t>(), this->dstUbLocal, RoundMode::CAST_NONE, CACHE_CAPACITY);
                this->PIPE_V_S();
            }

            uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
            uint32_t rowSizeAligned = (rowSize + aliged - 1) / aliged * aliged;
            uint32_t srcStride = (BASE_TILE_SIZE - rowSizeAligned) / aliged;
            DataCopyExtParams dstCopyParams{
                static_cast<uint16_t>(colSize),
                static_cast<uint32_t>(rowSize * sizeof(T)),
                srcStride, // 源数据前一块数据的尾，到下一块数据的头的距离，单位为32字节
                static_cast<uint32_t>(this->rows * sizeof(T) - rowSize * sizeof(T)), // 目的数据前一块数据的尾，到下一块数据的头的距离，单位为字节
                0
            };
            DataCopyPad(this->srcGm[dstOffset], dstUbLocalT, dstCopyParams);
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
private:
    GlobalTensor<T> srcGm;
    GlobalTensor<U> dstGm;
    LocalTensor<uint8_t> allUbLocal;
    uint32_t batchSize;
    uint32_t rows;
    uint32_t cols;
    uint32_t coreNums;
    
    LocalTensor<U> srcUbLocal;
    LocalTensor<U> dstUbLocal;
    LocalTensor<uint32_t> gatherIndices;
};

template <typename T, typename U, const uint32_t MODE>
class ScatterElementsTileTranspose: public ScatterElementsBatchTranspose<T, U, MODE> {
public:
    __aicore__ inline void SetTileInfo(uint32_t tileStartCol, uint32_t allCols) {
        this->tileStartCol = tileStartCol;
        this->allCols = allCols;
    }

    __aicore__ inline void Process() {
        // 对单batch的每个tile进行transpose
        this->InitGatherIndices();
        this->PIPE_V_S();
        if (this->cols >= this->rows) {
            this->TileByColumns();
        } else {
            this->TileByRows();
        }
    }
private:
        __aicore__ inline void TileByColumns() {
        uint64_t usedCores = this->coreNums;
        // 按列分核
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        uint32_t baseCols = this->cols / usedCores;
        uint32_t extraCols = this->cols % usedCores;
        // 重新划分，以让整块列数对齐
        baseCols = ((baseCols + aliged - 1) / aliged) * aliged;
        usedCores = this->cols / baseCols;
        extraCols = this->cols - usedCores * baseCols;
        uint32_t coreId = 0;

        for (uint32_t j = 0; j <= usedCores; j++) {
            if (j == usedCores && extraCols == 0) {
                break;
            }
            uint64_t transposeCols = j == usedCores ? extraCols : baseCols; // 要处理的列数
            uint64_t transposeStartCol = j * baseCols; // 要处理的起始列
            this->GetNextCore(coreId); // 获取下一个核，用于处理当前块
            if (GetBlockIdx() != coreId) {
                continue;
            }
            // 当前核处理当前块
            this->ProcessTask(transposeStartCol, transposeCols, 0, this->rows);
        }
    }

    __aicore__ inline void ProcessTask(uint32_t startCol, uint32_t taskCols, uint32_t startRow, uint32_t taskRows) {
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
                uint32_t srcOffset = ((startRow + rowBlockIdx * BASE_TILE_SIZE) * this->allCols + this->tileStartCol + startCol + colBlockIdx * BASE_TILE_SIZE); // 先定位到第几行，再定位到第几列
                uint32_t dstOffset = ((startCol + colBlockIdx * BASE_TILE_SIZE) * this->rows + rowBlockIdx * BASE_TILE_SIZE + startRow); // tileStartCol不参与计算
                // 从全局内存加载当前块到ub
                this->LoadDataToUb(srcOffset, rowSize, colSize, this->allCols);
                this->PIPE_MTE2_S();
                this->DoTranspose(BASE_TILE_SIZE); // 无论有多少数据，都是做128 * 128的转置
                this->PIPE_V_S();
                // 存储当前块到全局内存
                this->StoreDataToGm(dstOffset, rowSize, colSize);
                this->PIPE_MTE3_S();
            }
        }
    }

    __aicore__ inline void LoadDataToUb(uint32_t srcOffset, uint32_t rowSize, uint32_t colSize, uint32_t rowLength) {
        if constexpr (MODE == 0) { // 正向 input->workspace
            uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
            uint32_t colSizeAligned = (colSize + aliged - 1) / aliged * aliged;
            uint32_t dstStride = (BASE_TILE_SIZE - colSizeAligned) / aliged;
            DataCopyExtParams copyParams{
                static_cast<uint16_t>(rowSize),
                static_cast<uint32_t>(colSize * sizeof(T)),
                static_cast<uint32_t>(rowLength * sizeof(T) - colSize * sizeof(T)), // 源数据上前一块数据的尾，到下一块数据的头的字节数。 todo：与父类的唯一区别
                dstStride, // 目的数据前一块数据的尾，到下一块数据的头的距离，单位为32字节
                0
            };
            if constexpr (is_same<T, float>::value || is_same<T, int32_t>::value) {
                // T与U相同
                DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
                DataCopyPad(this->srcUbLocal[0], this->srcGm[srcOffset], copyParams, padParams);
            }
            if constexpr (is_same<T, half>::value || is_same<T, bfloat16_t>::value ||
                        is_same<T, uint8_t>::value || is_same<T, int8_t>::value) {
                // T->U
                DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
                auto srcUbLocalT = this->srcUbLocal.template ReinterpretCast<T>()[CACHE_CAPACITY];
                DataCopyPad(srcUbLocalT, this->srcGm[srcOffset], copyParams, padParams);
                this->PIPE_MTE2_S();
                Cast(this->srcUbLocal, srcUbLocalT, RoundMode::CAST_NONE, CACHE_CAPACITY);
                this->PIPE_V_S();
            }
            if constexpr (is_same<T, bool>::value) {
                // T->uint8->U
                DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
                auto srcUbLocalT = this->srcUbLocal.template ReinterpretCast<T>()[CACHE_CAPACITY];
                DataCopyPad(srcUbLocalT, this->srcGm[srcOffset], copyParams, padParams);
                this->PIPE_MTE2_S();
                Cast(this->srcUbLocal, srcUbLocalT.template ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, CACHE_CAPACITY);
                this->PIPE_V_S();
            }
            if constexpr (is_same<T, int64_t>::value) {
                // T->U
                DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
                auto srcUbLocalT = this->srcUbLocal.template ReinterpretCast<T>();
                DataCopyPad(srcUbLocalT, this->srcGm[srcOffset], copyParams, padParams);
                this->PIPE_MTE2_S();
                Cast(this->srcUbLocal, srcUbLocalT, RoundMode::CAST_NONE, CACHE_CAPACITY);
                this->PIPE_V_S();
            }
        } else {
            uint32_t aliged = BYTE_ALIGNMENT / sizeof(U);
            uint32_t colSizeAligned = (colSize + aliged - 1) / aliged * aliged;
            uint32_t dstStride = (BASE_TILE_SIZE - colSizeAligned) / aliged;
            DataCopyExtParams copyParams{
                static_cast<uint16_t>(rowSize),
                static_cast<uint32_t>(colSize * sizeof(U)),
                static_cast<uint32_t>(this->cols * sizeof(U) - colSize * sizeof(U)), // 源数据上前一块数据的尾，到下一块数据的头的字节数
                dstStride, // 目的数据前一块数据的尾，到下一块数据的头的距离，单位为32字节
                0
            };
            DataCopyPadExtParams<U> padParams{true, 0, 0, 0};
            DataCopyPad(this->srcUbLocal[0], this->dstGm[srcOffset], copyParams, padParams);
        }
    }

    __aicore__ inline void StoreDataToGm(uint32_t dstOffset, uint32_t rowSize, uint32_t colSize, uint32_t rowLength) {
        if constexpr (MODE == 0) {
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
        } else {
            auto dstUbLocalT = this->dstUbLocal.template ReinterpretCast<T>();
            if constexpr (is_same<T, half>::value || is_same<T, bfloat16_t>::value ||
                        is_same<T, uint8_t>::value || is_same<T, int8_t>::value) {
                Cast(dstUbLocalT, this->dstUbLocal, RoundMode::CAST_NONE, CACHE_CAPACITY);
                this->PIPE_V_S();
            }
            if constexpr (is_same<T, bool>::value) {
                // 非0值需要先归1
                // 1. dstUbLocal与0比较大小，结果存入maskLocal
                // 2. dstUbLocal置1
                // 3. dstUbLocal根据maskLocal赋值为0
                // 4. dstUbLocal转为bool类型
                auto compareMaskLocal = this->srcUbLocal.template ReinterpretCast<uint8_t>();
                CompareScalar(compareMaskLocal, this->dstUbLocal, static_cast<half>(1), CMPMODE::LT, CACHE_CAPACITY);
                PipeBarrier<PIPE_V>();
                Duplicate(this->dstUbLocal, static_cast<half>(0), CACHE_CAPACITY);
                PipeBarrier<PIPE_V>();
                Select(this->dstUbLocal, compareMaskLocal, this->dstUbLocal, static_cast<half>(1), SELMODE::VSEL_TENSOR_SCALAR_MODE, CACHE_CAPACITY);
                PipeBarrier<PIPE_V>();
                Cast(this->dstUbLocal.template ReinterpretCast<uint8_t>(), this->dstUbLocal, RoundMode::CAST_NONE, CACHE_CAPACITY);
                this->PIPE_V_S();
            }

            uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
            uint32_t rowSizeAligned = (rowSize + aliged - 1) / aliged * aliged;
            uint32_t srcStride = (BASE_TILE_SIZE - rowSizeAligned) / aliged;
            DataCopyExtParams dstCopyParams{
                static_cast<uint16_t>(colSize),
                static_cast<uint32_t>(rowSize * sizeof(T)),
                srcStride, // 源数据前一块数据的尾，到下一块数据的头的距离，单位为32字节
                static_cast<uint32_t>(this->rows * sizeof(T) - rowSize * sizeof(T)), // 目的数据前一块数据的尾，到下一块数据的头的距离，单位为字节
                0
            };
            DataCopyPad(this->srcGm[dstOffset], dstUbLocalT, dstCopyParams);
        }
    }

private:
    uint32_t tileStartCol;
    uint32_t allCols;
};

}
#endif