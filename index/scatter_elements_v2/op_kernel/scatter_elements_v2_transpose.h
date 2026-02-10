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
/* 提示词：
   你现在需要完成AscendC程序开发。
   功能：用户调用Init函数初始化srcGm和dstGm，allUbLocal为全局片上内存，用于计算使用。用户调用SetShape函数设置输入张量的形状，用户调用Process函数进行处理，将srcGm的转置结果写入dstGm。
   输入：srcGm为输入张量，dstGm为输出张量，rows为输入张量的行数，cols为输入张量的列数。
   输出：dstGm为输出张量，形状是(cols, rows)。
   coreNums为核心数，用于并行计算。
   在process中你需要完成如下计算：
   1. 任务分核：根据coreNums将cols列数据分给coreNums个核并行计算，当不能整分时，前面的核心比后面的核心多计算1列数据。因此需要计算出每个核的startCol,和taskColss
   2. 并行计算：每个核心根据startCol和taskCols, 确定所属的srcGm和dstGm范围，预备进行转置。
   3. 单核计算：
    3.1 按taskCols切块，如果taskCols大于512，那么每次使用dataCopyPad函数搬入12800 / 512行数据，每行长度是512，对于taskCols不能整除512的部分，按实际长度搬入。
        如果taskCols小于等于512，那么每次使用dataCopyPad函数搬入((12800 / taskCols + 32 - 1)/32)*32行数据，每行长度是taskCols。
        注意要多次搬入，以处理完成rows行数据
    3.2 每次搬入UB后，首先使用Cast将T类型转为U类型，然后使用Gather接口重排UB中的数据（即转置），最后使用dataCopyPad函数将转置后的数据写入dstGm。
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
        // 获取当前核ID
        uint32_t coreId = GetBlockIdx();
        
        // 1. 任务分核：根据coreNums将cols列数据分给coreNums个核并行计算
        // 当不能整分时，前面的核心比后面的核心多计算1列数据
        uint32_t baseCols = cols / coreNums;
        uint32_t extraCols = cols % coreNums;
        
        // 计算当前核的startCol和taskCols
        uint32_t startCol = 0;
        uint32_t taskCols = 0;
        
        if (coreId < extraCols) {
            startCol = coreId * (baseCols + 1);
            taskCols = baseCols + 1;
        } else {
            startCol = extraCols * (baseCols + 1) + (coreId - extraCols) * baseCols;
            taskCols = baseCols;
        }
        
        // 2. 并行计算：每个核心根据startCol和taskCols确定所属的srcGm和dstGm范围
        // srcGm范围：从第startCol列到第startCol+taskCols列的所有行
        // dstGm范围：从第startCol行到第startCol+taskCols行的所有列（转置后）
        
        // 3. 单核计算
        // 3.1 按taskCols切块
        // 定义常量
        constexpr uint32_t MAX_TILE_SIZE = 512;
        constexpr uint32_t UB_CAPACITY = 12800;  // UB容量限制
        constexpr uint32_t BYTE_ALIGNMENT = 32;  // 字节对齐要求
        
        uint32_t tileSize = 0;
        uint32_t rowsPerIteration = 0;
        
        // 计算tileSize（列切块大小）
        if (taskCols > MAX_TILE_SIZE) {
            tileSize = MAX_TILE_SIZE;
        } else {
            tileSize = taskCols;
        }
        
        // 计算对齐后的tileSize（确保每个数据块的起始位置对齐）
        uint32_t alignmentUnit = BYTE_ALIGNMENT / sizeof(T);
        uint32_t tileSizeAligned = ((tileSize + alignmentUnit - 1) / alignmentUnit) * alignmentUnit;
        
        // 计算每次迭代能处理的行数（基于对齐后的tileSize）
        uint32_t baseRows = UB_CAPACITY / tileSizeAligned;
        
        // rowsPerIteration需要对齐（按U类型计算，因为转置后是U类型）
        uint32_t rowAlignmentUnit = BYTE_ALIGNMENT / sizeof(U);
        rowsPerIteration = (baseRows / rowAlignmentUnit) * rowAlignmentUnit;  // 向下对齐
        
        // 计算最大所需UB内存（按照tileSizeAligned计算，最大512）
        uint64_t maxSrcSize = rowsPerIteration * tileSizeAligned * sizeof(T);
        uint64_t maxCastSize = rowsPerIteration * tileSizeAligned * sizeof(U);
        uint64_t maxDstSize = tileSizeAligned * rowsPerIteration * sizeof(U);
        uint64_t maxGatherIndicesSize = tileSizeAligned * rowsPerIteration * sizeof(uint32_t);
        
        // 从allUbLocal分配UB本地张量（一次性分配）
        LocalTensor<T> srcUbLocal = allUbLocal.ReinterpretCast<T>();
        LocalTensor<U> castUbLocal = allUbLocal[maxSrcSize].ReinterpretCast<U>();
        LocalTensor<U> dstUbLocal = allUbLocal[maxSrcSize + maxCastSize].ReinterpretCast<U>();
        LocalTensor<uint32_t> gatherIndices = allUbLocal[maxSrcSize + maxCastSize + maxDstSize].ReinterpretCast<uint32_t>();
        Duplicate(gatherIndices.template ReinterpretCast<int32_t>(), 0, tileSizeAligned * rowsPerIteration);
        // 3.2 双重循环处理：先按列切块，再按行切块
        // 计算列切块数
        uint32_t totalColChunks = (taskCols + tileSize - 1) / tileSize;
        
        for (uint32_t colChunkIdx = 0; colChunkIdx < totalColChunks; ++colChunkIdx) {
            // 计算当前列切块的起始列和列数
            uint32_t colOffset = colChunkIdx * tileSize;
            uint32_t currentCols = taskCols - colOffset;
            if (currentCols > tileSize) {
                currentCols = tileSize;
            }
            
            // 计算当前列切块的对齐后列数
            uint32_t currentColsAligned = ((currentCols + alignmentUnit - 1) / alignmentUnit) * alignmentUnit;
            
            // 计算行切块数
            uint32_t totalRowChunks = (rows + rowsPerIteration - 1) / rowsPerIteration;
            
            for (uint32_t rowChunkIdx = 0; rowChunkIdx < totalRowChunks; ++rowChunkIdx) {
                // 计算当前行切块的起始行和行数
                uint32_t rowOffset = rowChunkIdx * rowsPerIteration;
                uint32_t currentRows = rows - rowOffset;
                if (currentRows > rowsPerIteration) {
                    currentRows = rowsPerIteration;
                }
                
                // 3.3 处理当前行列切块
                
                // 从srcGm搬入当前切块数据到UB
                // 计算DataCopy参数
                DataCopyExtParams copyParams{
                    static_cast<uint16_t>(currentRows),  // 行数
                    static_cast<uint32_t>(currentCols * sizeof(T)),  // 每行字节数
                    static_cast<uint32_t>(cols * sizeof(T) - currentCols * sizeof(T)),  // 源行间步长（字节）
                    0,  // 目的行间步长（字节）- 使用默认值
                    0   // 保留字段
                };
                DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
                
                // 计算源地址偏移
                uint64_t srcOffset = rowOffset * cols + (startCol + colOffset);
                
                // 执行DataCopy
                DataCopyPad(srcUbLocal[0], srcGm[srcOffset], copyParams, padParams);
                PIPE_MTE2_S();
                
                // 使用Cast将T类型转为U类型
                Cast(castUbLocal, srcUbLocal, RoundMode::CAST_NONE,rowsPerIteration * tileSizeAligned);
                PIPE_V_S();
                
                // 使用Gather接口重排UB中的数据（转置）
                // 计算currentRowsAligned（按U类型对齐）
                uint32_t rowAlignmentUnit = BYTE_ALIGNMENT / sizeof(U);
                uint32_t currentRowsAligned = ((currentRows + rowAlignmentUnit - 1) / rowAlignmentUnit) * rowAlignmentUnit;
                
                // 创建转置索引
                // 源数据形状：currentRows × currentColsAligned
                // 目标数据形状：currentCols × currentRowsAligned
                for (uint32_t i = 0; i < currentCols; i++) {
                    for (uint32_t j = 0; j < currentRows; j++) {
                        // 源数据索引：j * currentColsAligned + i
                        // 目标数据索引：i * currentRowsAligned + j
                        gatherIndices[i][j] = j * currentColsAligned + i;
                    }
                }
                PipeBarrier<PIPE_V>();
                
                // 执行Gather操作进行转置
                // 源数据：castUbLocal，形状为currentRows × currentColsAligned
                // 目标数据：dstUbLocal，形状为currentCols × currentRowsAligned
                Gather(dstUbLocal, 
                      castUbLocal.Reshape({currentRows * currentColsAligned}),
                      gatherIndices.Reshape({currentCols * currentRows}), 
                      0, 
                      currentCols * currentRows);
                PipeBarrier<PIPE_V>();
                
                // 将转置后的数据写入dstGm（转置后：currentCols行，currentRows列）
                // 计算DataCopy参数
                DataCopyExtParams dstCopyParams{
                    static_cast<uint16_t>(currentCols),  // 行数（转置后）
                    static_cast<uint32_t>(currentRows * sizeof(U)),  // 每行字节数（转置后）
                    static_cast<uint32_t>(rows * sizeof(U) - currentRows * sizeof(U)),  // 目的行间步长（字节）
                    0,  // 源行间步长（字节）- 使用默认值
                    0   // 保留字段
                };
                DataCopyPadExtParams<U> dstPadParams{true, 0, 0, 0};
                
                // 计算目的地址偏移（转置后：列变行，行变列）
                uint64_t dstOffset = (startCol + colOffset) * rows + rowOffset;
                
                // 执行DataCopy
                // 源数据：dstUbLocal，形状为currentCols × currentRowsAligned
                // 目标数据：dstGm，形状为currentCols × currentRows
                DataCopyPad(dstGm[dstOffset], dstUbLocal[0], dstCopyParams, dstPadParams);
                PipeBarrier<PIPE_V2G>();
            }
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
    uint32_t rows;
    uint32_t cols; 
    uint32_t coreNums;
};
}
#endif