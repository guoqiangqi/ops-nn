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
 * \file transpose_tile_backward.h
 * \brief 完成workspace向var/indices/updates的转置，并在转置过程中进行cast操作
 *      T是srcGm即workspace的类型。U是dstGm即var/indices/updates的类型。
 *      U: float T: float
 *      U: int32_t T: int32_t
 *      U: half T: float
 *      U: bf16 T: float
 *      U: uint8 T: half
 *      U: int8 T: half
 *      U: bool T: half
 */

#ifndef TRANSPOSE_TILE_BACKWARD_H
#define TRANSPOSE_TILE_BACKWARD_H
#include "common.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
using namespace std;

// T的类型字节宽度高于U
template <typename T, typename U, typename Q>
class TransposeTileBackward {
public:
    __aicore__ inline TransposeTileBackward() {}

    /**
     * @brief 初始化transpose_tile_backward类
     * @param srcGm 指向workspace
     * @param dstGm 指向var/indices/updates
     * @param allUbLocal 所有的ub内存空间
     */
    __aicore__ inline void Init(GlobalTensor<T>& srcGm, GlobalTensor<Q>& dstGm, 
                                LocalTensor<uint8_t>& allUbLocal) {
        this->srcGm = srcGm;
        this->dstGm = dstGm;
        this->allUbLocal = allUbLocal;
        // 分配ub空间
        this->srcUbLocal = this->allUbLocal.template ReinterpretCast<U>(); // 在有需要时原地cast
        auto tempUbLoal = this->allUbLocal[CACHE_CAPACITY * sizeof(U)];
        this->dstUbLocal = tempUbLoal.template ReinterpretCast<U>();
    }
    
    /**
     * @brief 设置transpose_tile_backward类的参数
     * @param rows workspace的行数
     * @param cols workspace的列数
     * @param tileStartCol 该块transpose后，在var/indices/updates上的起始列
     * @param tensorCols 原始tensor var/indices/updates的列数
     */
    __aicore__ inline void SetShape(uint32_t rows, uint32_t cols, uint32_t tileStartCol,uint32_t tensorCols) {
        this->rows = rows;
        this->cols = cols;
        this->tileStartCol = tileStartCol;
        this->tensorCols = tensorCols;
    }

    __aicore__ inline void SetCoreNums(uint32_t coreNums) {
        this->coreNums = coreNums;
    }

    __aicore__ inline void SetCoreId(uint32_t* coreId) {
        this->coreId = coreId;
    }

    __aicore__ inline void Process() {
        if (this->cols >= this->rows) { 
            // workspace上的列数超过行数，按列分核
            this->CoreSplitByColumns(this->cols);
        } else {
            this->CoreSplitByRows(this->cols);
        }
    }

private:
    __aicore__ inline void GetNextCore(uint32_t* coreId) {
        *coreId += 1;
        if (*coreId == this->coreNums) {
            *coreId = 0;
        }
    }

    __aicore__ inline void CoreSplitByRows(uint32_t taskCols) {
        uint64_t usedCores = this->coreNums;

        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        uint32_t baseRows = this->rows / usedCores;
        uint32_t extraRows = this->rows % usedCores;
        if (baseRows > 0) {
            baseRows = ((baseRows + aliged - 1) / aliged) * aliged;
            usedCores = this->rows / baseRows;
            extraRows = this->rows - usedCores * baseRows;
        }
        
        for (uint32_t j = 0; j <= usedCores; j++) {
            if (j == usedCores && extraRows == 0) {
                break;
            }
            uint64_t transposeStartRow = j * baseRows; // 要处理的起始行
            uint64_t transposeRows = j == usedCores ? extraRows : baseRows; // 要处理的行数
            uint64_t transposeCols = taskCols; // 要处理的列数
            uint64_t transposeStartCol = 0;
            this->GetNextCore(this->coreId); // 获取下一个核，用于处理当前块
            if (GetBlockIdx() != *this->coreId) {
                continue;
            }
            // 当前核处理当前块
            this->DoTileTranspose(transposeStartCol, transposeCols, transposeStartRow, transposeRows);
        }
        
    }

    __aicore__ inline void CoreSplitByColumns(uint32_t taskCols) {
        uint64_t usedCores = this->coreNums;
        // 按列分核
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        uint32_t baseCols = taskCols / usedCores;
        uint32_t extraCols = taskCols % usedCores;
        if (baseCols > 0) {
            baseCols = ((baseCols + aliged - 1) / aliged) * aliged;
            usedCores = taskCols / baseCols;
            extraCols = taskCols - usedCores * baseCols;
        }

        for (uint32_t j = 0; j <= usedCores; j++) {
            if (j == usedCores && extraCols == 0) {
                break;
            }
            uint64_t transposeCols = j == usedCores ? extraCols : baseCols; // 要处理的列数
            uint64_t transposeColStart = j * baseCols; // 要处理的起始列
            this->GetNextCore(this->coreId); // 获取下一个核，用于处理当前块
            if (GetBlockIdx() != *this->coreId) {
                continue;
            }
            // 当前核处理当前块
            this->DoTileTranspose(transposeColStart, transposeCols, 0, this->rows);
        }
    }

    __aicore__ inline void DoTileTranspose(uint32_t startCol, uint32_t taskCols, uint32_t startRow, uint32_t taskRows) {
        // 对rows和cols都按BASE_TILE_SIZE分核，方便双重for循环处理每一块。
        // 对taskCols按BASE_TILE_SIZE分核
        uint32_t colBlocks = taskCols / BASE_TILE_SIZE;
        uint32_t colLeft = taskCols % BASE_TILE_SIZE;
        // 对taskRows按BASE_TILE_SIZE分核
        uint32_t rowBlocks = taskRows / BASE_TILE_SIZE;
        uint32_t rowsLeft = taskRows % BASE_TILE_SIZE;
        
        // 双重for循环处理每一块
        for (uint32_t rowBlockIdx = 0; rowBlockIdx <= rowBlocks; rowBlockIdx++) {
            if (rowBlockIdx == rowBlocks && rowsLeft == 0) {
                break;
            }
            uint32_t rowNums = (rowBlockIdx == rowBlocks ? rowsLeft : BASE_TILE_SIZE); 
            for (uint32_t colBlockIdx = 0; colBlockIdx <= colBlocks; colBlockIdx++) {
                if (colBlockIdx == colBlocks && colLeft == 0) {
                    break;
                }
                uint32_t colSize = (colBlockIdx == colBlocks ? colLeft : BASE_TILE_SIZE); 
                // 计算当前块的起始地址
                uint32_t srcOffset = (startRow + rowBlockIdx * BASE_TILE_SIZE) * this->cols +
                                      startCol + colBlockIdx * BASE_TILE_SIZE;
                // 先定位到原始tensor的行号，再定位到列号
                uint32_t dstOffset = (startCol + colBlockIdx * BASE_TILE_SIZE) * this->tensorCols +
                                      this->tileStartCol + startRow + rowBlockIdx * BASE_TILE_SIZE;

                // 从全局内存加载当前块到ub
                this->LoadDataToUb(srcOffset, rowNums, colSize, this->cols);
                PIPE_MTE2_S();
                this->DoTranspose();
                PIPE_V_S();
                // 存储当前块到全局内存
                this->StoreDataToGm(dstOffset, rowNums, colSize, this->tensorCols);
                PIPE_MTE3_S();
            }
        }
    }

    /**
     * @brief 从全局内存加载一块rowSize * colSize的数据块到ub
     * @param srcOffset 全局内存中要加载数据的起始地址，单位为元素
     * @param rowSize 要加载的行数
     * @param colSize 要加载的列数
     * @param rowLength 输入Tensor一行的元素数，单位为元素，等于this->cols
     */
    __aicore__ inline void LoadDataToUb(uint32_t srcOffset, uint32_t rowSize, uint32_t colSize, uint32_t rowLength) {
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        uint32_t colSizeAligned = (colSize + aliged - 1) / aliged * aliged;
        uint32_t dstStride = (BASE_TILE_SIZE - colSizeAligned) / aliged;
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowSize),
            static_cast<uint32_t>(colSize * sizeof(T)),
            static_cast<uint32_t>(rowLength * sizeof(T) - colSize * sizeof(T)),
            dstStride,
            0
        };
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        if constexpr (std::is_same<T, U>::value) {
            DataCopyPad(this->srcUbLocal[0], this->srcGm[srcOffset], copyParams, padParams);
        } else {
            auto srcUbLocalT = std::is_same<T, int64_t>::value ? 
                this->srcUbLocal.template ReinterpretCast<T>() : // int64->int32时需要借用this->dstUbLocal的空间
                this->srcUbLocal.template ReinterpretCast<T>()[CACHE_CAPACITY];
            DataCopyPad(srcUbLocalT, this->srcGm[srcOffset], copyParams, padParams);
            PIPE_MTE2_S();
            if constexpr (std::is_same<T, bool>::value) {
                Cast(this->srcUbLocal, srcUbLocalT.template ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, CACHE_CAPACITY);
            } else {
                Cast(this->srcUbLocal, srcUbLocalT, RoundMode::CAST_NONE, CACHE_CAPACITY);
            }
            PIPE_V_S();
        }
    }

    /**
     * @brief 将dstUbLocal中colSize * rowSize（中间有气泡）的数据块搬运到全局内存
     * @param dstOffset 全局内存中要存储数据的起始地址，单位为元素
     * @param rowSize 128中有rowSize个元素有效
     * @param colSize colSize块128
     */
    __aicore__ inline void StoreDataToGm(uint32_t dstOffset, uint32_t rowSize, uint32_t colSize, uint32_t rowLength) {
        LocalTensor<Q> srcLocalQ;
        if constexpr (!std::is_same<U, Q>::value) {
            auto srcLocalU = this->srcUbLocal.template ReinterpretCast<U>();
            DataCopy(srcLocalU, this->dstUbLocal, colSize * BASE_TILE_SIZE);
            PIPE_V_S();
            srcLocalQ = this->dstUbLocal.template ReinterpretCast<Q>();
            // srcLocalU -> srcLocalQ: fp32->fp16/bf16、int32->int64、half->int8/uint8/bool
            if constexpr (!std::is_same<Q, bool>::value) {
                Cast(srcLocalQ, srcLocalU, RoundMode::CAST_RINT, colSize * BASE_TILE_SIZE);
            } else {
                Cast(srcLocalQ.template ReinterpretCast<uint8_t>(), srcLocalU, RoundMode::CAST_RINT, colSize * BASE_TILE_SIZE);
            }
            PIPE_V_S();
        } else {
            srcLocalQ = this->dstUbLocal;
        }

        uint32_t aliged = BYTE_ALIGNMENT / sizeof(Q);
        uint32_t rowSizeAligned = (rowSize + aliged - 1) / aliged * aliged;
        uint32_t srcUbStride = (BASE_TILE_SIZE - rowSizeAligned) / aliged;
        DataCopyExtParams dstCopyParams{
            static_cast<uint16_t>(colSize),
            static_cast<uint32_t>(rowSize * sizeof(Q)),
            srcUbStride, // 源数据前一块数据的尾，到下一块数据的头的距离，单位为32字节
            static_cast<uint32_t>(rowLength * sizeof(Q) - rowSize * sizeof(Q)), // 目的数据前一块数据的尾，到下一块数据的头的距离，单位为字节
            0
        };
        DataCopyPad(this->dstGm[dstOffset], srcLocalQ, dstCopyParams);
    }

    /**
     * @brief 对128 * 128的srcUbLocal中的数据做转置，结果存储到dstUbLocal中
     * @param colSize 转置后的行数。gather到colSize * BASE_TILE_SIZE个元素
     */
    __aicore__ inline void DoTranspose() {
        if constexpr (std::is_same<U, float>::value || std::is_same<U, int32_t>::value) {
            LocalTensor<float> dstUbLocal = this->dstUbLocal.template ReinterpretCast<float>();
            LocalTensor<float> srcUbLocal = this->srcUbLocal.template ReinterpretCast<float>();
            TransposeFloat(dstUbLocal, srcUbLocal, BASE_TILE_SIZE, BASE_TILE_SIZE);
        } else if constexpr (std::is_same<U, half>::value || std::is_same<U, bfloat16_t>::value) {
            LocalTensor<half> dstUbLocal = this->dstUbLocal.template ReinterpretCast<half>();
            LocalTensor<half> srcUbLocal = this->srcUbLocal.template ReinterpretCast<half>();
            TransposeHalf(dstUbLocal, srcUbLocal, BASE_TILE_SIZE, BASE_TILE_SIZE);
        }
    }

private:
    GlobalTensor<T> srcGm;
    GlobalTensor<Q> dstGm;
    LocalTensor<uint8_t> allUbLocal;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t tensorCols = 0;
    uint32_t coreNums = 0;
    uint32_t* coreId = nullptr;
    uint32_t tileStartCol = 0;
    
    LocalTensor<U> srcUbLocal;
    LocalTensor<U> dstUbLocal;
};
}

# endif