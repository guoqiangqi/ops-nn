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
 * \file transpose_tile_forward.h
 * \brief 完成var/indices/updates向workspace的转置，并在转置过程中进行cast操作
 *      T: float U: float
 *      T: int32_t U: int32_t
 *      T: half U: float
 *      T: bf16 U: float
 *      T: uint8 U: half
 *      T: int8 U: half
 *      T: bool U: half
 *      T: int64 U: int32
 */

#ifndef TRANSPOSE_TILE_FORWARD_H
#define TRANSPOSE_TILE_FORWARD_H
#include "common.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
using namespace std;

template <typename T, typename U, typename Q>
class TransposeTileBase {
public:
    __aicore__ inline TransposeTileBase() {}

    __aicore__ inline void Init(GlobalTensor<T>& srcGm, GlobalTensor<Q>& dstGm, 
                                LocalTensor<uint8_t>& allUbLocal) {
        this->srcGm = srcGm;
        this->dstGm = dstGm;
        this->allUbLocal = allUbLocal;
        this->srcUbLocal = this->allUbLocal.template ReinterpretCast<U>();
        auto tempUbLoal = this->allUbLocal[CACHE_CAPACITY * sizeof(U)];
        this->dstUbLocal = tempUbLoal.template ReinterpretCast<U>();
    }
    
    __aicore__ inline void SetCoreNums(uint32_t coreNums) {
        this->coreNums = coreNums;
    }

    __aicore__ inline void SetCoreId(uint32_t* coreId) {
        this->coreId = coreId;
    }

    __aicore__ inline void SetGatherIndicesId(int32_t gatherUbLocalId) {
        this->gatherUbLocalId = gatherUbLocalId;
    }

protected:
    __aicore__ inline void GetNextCore(uint32_t* coreId) {
        *coreId += 1;
        if (*coreId == this->coreNums) {
            *coreId = 0;
        }
    }

    __aicore__ inline void CalcSplitParams(uint32_t totalSize, uint32_t& baseSize, uint32_t& extraSize, uint64_t& usedCores) {
        usedCores = this->coreNums;
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        baseSize = totalSize / usedCores;
        extraSize = totalSize % usedCores;
        if (baseSize > 0) {
            baseSize = ((baseSize + aliged - 1) / aliged) * aliged;
            usedCores = totalSize / baseSize;
            extraSize = totalSize - usedCores * baseSize;
        }
    }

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
                this->srcUbLocal.template ReinterpretCast<T>() :
                this->srcUbLocal.template ReinterpretCast<T>()[CACHE_CAPACITY];
            DataCopyPad(srcUbLocalT, this->srcGm[srcOffset], copyParams, padParams);
            PIPE_MTE2_S();
            if constexpr (std::is_same<T, bool>::value) {
                Cast(this->srcUbLocal, srcUbLocalT.template ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, rowSize * BASE_TILE_SIZE);
            } else {
                Cast(this->srcUbLocal, srcUbLocalT, RoundMode::CAST_NONE, rowSize * BASE_TILE_SIZE);
            }
            PIPE_V_S();
        }
    }

    __aicore__ inline void DoTranspose() {
        if constexpr (std::is_same<U, float>::value || std::is_same<U, int32_t>::value) {
            LocalTensor<float> dstLocal = this->dstUbLocal.template ReinterpretCast<float>();
            LocalTensor<float> srcLocal = this->srcUbLocal.template ReinterpretCast<float>();
            TransposeFloat(dstLocal, srcLocal, BASE_TILE_SIZE, BASE_TILE_SIZE);
        } else if constexpr (std::is_same<U, half>::value || std::is_same<U, bfloat16_t>::value) {
            LocalTensor<half> dstLocal = this->dstUbLocal.template ReinterpretCast<half>();
            LocalTensor<half> srcLocal = this->srcUbLocal.template ReinterpretCast<half>();
            TransposeHalf(dstLocal, srcLocal, BASE_TILE_SIZE, BASE_TILE_SIZE);
        }
    }

    __aicore__ inline void StoreDataToGmContinuous(uint32_t dstOffset, uint32_t rowSize, uint32_t colSize, uint32_t rowLength) {
        int32_t blockNums = 32;

        auto tasks = colSize / blockNums;
        auto leftTasks = colSize % blockNums;
        for (int32_t i = 0; i <= tasks; i++) {
            if (i == tasks && leftTasks == 0) {
                break;
            }
            auto taskSize = (i == tasks ? leftTasks : blockNums);

            auto dataNums = taskSize * rowSize;
            auto start = i * blockNums * BASE_TILE_SIZE;

            Gather(this->srcUbLocal[start], this->dstUbLocal[start], this->gatherIndicesLocal, 0, dataNums);
            PIPE_V_S();
            LocalTensor<Q> srcLocalQ;
            if constexpr (!std::is_same<U, Q>::value) {
                auto srcLocalU = this->srcUbLocal[start].template ReinterpretCast<U>();
                srcLocalQ = this->dstUbLocal[start].template ReinterpretCast<Q>();
                if constexpr (!std::is_same<Q, bool>::value) {
                    Cast(srcLocalQ, srcLocalU, RoundMode::CAST_RINT, dataNums);
                } else {
                    Cast(srcLocalQ.template ReinterpretCast<uint8_t>(), srcLocalU, RoundMode::CAST_RINT, dataNums);
                }
                PIPE_V_S();
            } else {
                srcLocalQ = this->srcUbLocal[start];
            }

            DataCopyExtParams dstCopyParams{1, static_cast<uint32_t>(dataNums * sizeof(Q)), 0, 0, 0};
            DataCopyPad(this->dstGm[dstOffset + i * blockNums * rowSize], srcLocalQ, dstCopyParams);
        }
    }

    __aicore__ inline void StoreDataToGm(uint32_t dstOffset, uint32_t rowSize, uint32_t colSize, uint32_t rowLength) {
        if (rowLength == rowSize && this->gatherUbLocalId != -1) {
            // this->StoreDataToGmContinuous(dstOffset, rowSize, colSize, rowLength);
            return;
        }

        LocalTensor<Q> srcLocalQ;
        if constexpr (!std::is_same<U, Q>::value) {
            auto srcLocalU = this->srcUbLocal.template ReinterpretCast<U>();
            DataCopy(srcLocalU, this->dstUbLocal, colSize * BASE_TILE_SIZE);
            PIPE_V_S();
            srcLocalQ = this->dstUbLocal.template ReinterpretCast<Q>();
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
            srcUbStride,
            static_cast<uint32_t>(rowLength * sizeof(Q) - rowSize * sizeof(Q)),
            0
        };
        DataCopyPad(this->dstGm[dstOffset], srcLocalQ, dstCopyParams);
    }

    __aicore__ inline void InitGatherIndices() {
        int32_t blockNums = 32;
        auto gatherLocalStart = CACHE_CAPACITY * sizeof(int32_t) * 2 + blockNums * BASE_TILE_SIZE * this->gatherUbLocalId;
        this->gatherIndicesLocal = this->allUbLocal[gatherLocalStart].template ReinterpretCast<uint32_t>();
        // // gather 32 * BASE_TILE_SIZE
        // int32_t blockNums = 32;
        // auto  srcAndDstLength = CACHE_CAPACITY * sizeof(int32_t) * 2;
        // auto gatherIndicesNums = BASE_TILE_SIZE * blockNums;
        // auto baseInitStart = (blockNums - 1) * BASE_TILE_SIZE;

        // this->gatherIndicesLocal = this->allUbLocal[srcAndDstLength].template ReinterpretCast<uint32_t>();
        // auto gatherIndices = this->gatherIndicesLocal.template ReinterpretCast<int32_t>();
        // CreateVecIndex(gatherIndices, 0, gatherIndicesNums);
        // PipeBarrier<PIPE_V>();
        // Muls(gatherIndices, gatherIndices, (int32_t)(sizeof(U)), gatherIndicesNums);
        // auto dataLocal = this->allUbLocal[srcAndDstLength + gatherIndicesNums * sizeof(uint32_t)].template ReinterpretCast<float>();
        // Duplicate(dataLocal, (float)0, blockNums * BASE_TILE_SIZE);
        // PIPE_V_S();
        // CreateVecIndex(dataLocal[baseInitStart], (float)(-127), this->rows);
        // PipeBarrier<PIPE_V>();
        // Muls(dataLocal[baseInitStart], dataLocal[baseInitStart], (float)(-1), this->rows);
        // PipeBarrier<PIPE_V>();
        // for (int32_t i = 0; i < (blockNums - 1); i++) {
        //     Adds(dataLocal[i * BASE_TILE_SIZE], dataLocal[baseInitStart], static_cast<float>(((blockNums - 1) - i) * 128), this->rows);
        //     PipeBarrier<PIPE_V>();
        // }
        // PIPE_V_S();
        // auto sortDstLocal = this->allUbLocal[srcAndDstLength + gatherIndicesNums * sizeof(uint32_t) * 2].template ReinterpretCast<float>();
        // auto sortTempLocal = this->srcUbLocal.template ReinterpretCast<float>();
        // uint32_t repeatTimes = gatherIndicesNums / 32;
        // Sort<float, true>(sortDstLocal, dataLocal, this->gatherIndicesLocal, sortTempLocal, static_cast<int32_t>(repeatTimes));
        // PIPE_V_S();
        // Extract(dataLocal, this->gatherIndicesLocal, sortDstLocal, static_cast<int32_t>(repeatTimes));
        // PIPE_V_S();
    }

protected:
    GlobalTensor<T> srcGm;
    GlobalTensor<Q> dstGm;
    LocalTensor<uint8_t> allUbLocal;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t coreNums = 0;
    uint32_t* coreId = nullptr;
    uint32_t tileStartCol = 0;
    int32_t gatherUbLocalId = -1;
    LocalTensor<U> srcUbLocal;
    LocalTensor<U> dstUbLocal;
    LocalTensor<uint32_t> gatherIndicesLocal;
};

template <typename T, typename U, typename Q>
class TransposeTileForward : public TransposeTileBase<T, U, Q> {
public:
    __aicore__ inline void SetShape(uint32_t rows, uint32_t cols, uint32_t tileStartCol, uint32_t tileCols) {
        this->rows = rows;
        this->cols = cols;
        this->tileStartCol = tileStartCol;
        this->tileCols = tileCols;
    }

    __aicore__ inline void Process() {
        if (this->tileCols >= this->rows) {
            if (this->rows <= 128 && this->gatherUbLocalId != -1) { // 搬出时可以合并后连续搬出。
                this->InitGatherIndices();
            }
            this->CoreSplitByColumns(this->tileCols);
        } else {
            this->CoreSplitByRows(this->tileCols);
        }
    }

private:
    __aicore__ inline void CoreSplitByColumns(uint32_t taskCols) {
        uint32_t baseCols, extraCols;
        uint64_t usedCores;
        this->CalcSplitParams(taskCols, baseCols, extraCols, usedCores);

        for (uint32_t j = 0; j <= usedCores; j++) {
            if (j == usedCores && extraCols == 0) {
                break;
            }
            uint64_t transposeCols = j == usedCores ? extraCols : baseCols;
            uint64_t transposeStartCol = j * baseCols;
            this->GetNextCore(this->coreId);
            if (GetBlockIdx() != *this->coreId) {
                continue;
            }
            this->DoTileTranspose(transposeStartCol, transposeCols, 0, this->rows);
        }
    }

    __aicore__ inline void CoreSplitByRows(uint32_t taskCols) {
        uint32_t baseRows, extraRows;
        uint64_t usedCores;
        this->CalcSplitParams(this->rows, baseRows, extraRows, usedCores);
        
        for (uint32_t j = 0; j <= usedCores; j++) {
            if (j == usedCores && extraRows == 0) {
                break;
            }
            uint64_t transposeRows = j == usedCores ? extraRows : baseRows;
            uint64_t transposeStartRow = j * baseRows;
            uint64_t transposeCols = taskCols;
            uint64_t transposeStartCol = 0;
            this->GetNextCore(this->coreId);
            if (GetBlockIdx() != *this->coreId) {
                continue;
            }
            this->DoTileTranspose(transposeStartCol, transposeCols, transposeStartRow, transposeRows);
        }
    }

    __aicore__ inline void DoTileTranspose(uint32_t startCol, uint32_t taskCols, uint32_t startRow, uint32_t taskRows) {
        uint32_t colBlocks = taskCols / BASE_TILE_SIZE;
        uint32_t colLeft = taskCols % BASE_TILE_SIZE;
        uint32_t rowBlocks = taskRows / BASE_TILE_SIZE;
        uint32_t rowLeft = taskRows % BASE_TILE_SIZE;
        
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
                uint32_t srcOffset = ((startRow + rowBlockIdx * BASE_TILE_SIZE) * this->cols + this->tileStartCol + startCol + colBlockIdx * BASE_TILE_SIZE);
                uint32_t dstOffset = ((startCol + colBlockIdx * BASE_TILE_SIZE) * this->rows + rowBlockIdx * BASE_TILE_SIZE + startRow);
                this->LoadDataToUb(srcOffset, rowSize, colSize, this->cols);
                PIPE_MTE2_S();
                this->DoTranspose();
                PIPE_V_S();
                this->StoreDataToGm(dstOffset, rowSize, colSize, this->rows);
                PIPE_MTE3_S();
            }
        }
    }

private:
    uint32_t tileCols = 0;
};
}

# endif