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
 * \file transpose_batch_forward.h
 * \brief 完成transpose与cast功能
 * T: float U: float Q: float
 * T: int32_t U: int32_t Q: int32_t
 * T: half U: half Q: half/float
 * T: bf16 U: float Q: bf16/float
 * T: uint8 U: half Q: uint8
 * T: int8 U: half Q: int8
 * T: bool U: half Q: bool
 * T: int64 U: int32 Q: int32
 */

#ifndef TRANSPOSE_BATCH_FORWARD_H
#define TRANSPOSE_BATCH_FORWARD_H
#include "common.h"

namespace ScatterElementsV2NS {
using namespace AscendC;
using namespace std;

template <typename T, typename U, typename Q>
class TransposeBatchForward {
public:
    __aicore__ inline TransposeBatchForward() {}

    __aicore__ inline void Init(GlobalTensor<T>& srcGm, GlobalTensor<Q>& dstGm,
                                LocalTensor<uint8_t>& allUbLocal) {
        this->srcGm = srcGm;
        this->dstGm = dstGm;
        this->allUbLocal = allUbLocal;
        // 分配ub空间
        this->srcUbLocal = this->allUbLocal.template ReinterpretCast<U>(); // 在有需要时原地cast
        auto dstUbLocalStart = this->allUbLocal[CACHE_CAPACITY * sizeof(U)];
        this->dstUbLocal = dstUbLocalStart.template ReinterpretCast<U>();
    }

    __aicore__ inline void SetShape(uint32_t batchSize, uint32_t rows, uint32_t cols) {
        this->batchSize = batchSize;
        this->rows = rows;
        this->cols = cols;
    }

    __aicore__ inline void SetCoreId(uint32_t* coreId) {
        this->coreId = coreId;
    }

    __aicore__ inline void SetCoreNums(uint32_t coreNums) {
        this->coreNums = coreNums;
    }

    __aicore__ inline void SetTransposeOffset(GlobalTensor<int32_t>& transposeOffsetGm) {
        this->transposeOffsetGm = transposeOffsetGm;
    }

    __aicore__ inline void Process() {
        if (this->rows <= 128) {
            this->ReadTransposeOffset();
            this->isRowSmall = true;

            if (GetBlockIdx() == 0) {
                PRINTF("============== isRowSetSmall ============\n");
            }
        } else if (this->cols <= 128) {
            this->ReadTransposeOffset();
            this->isColSmall = true;
        }

        if (this->cols >= this->rows) {
            this->ProcessByColumns();
        } else {
            this->ProcessByRows();
        }
    }

private:
    __aicore__ inline void ProcessTask(uint32_t startCol, uint32_t taskCols, uint32_t batchSrcGm, 
                                       uint32_t batchDstGm, uint32_t startRow, uint32_t taskRows) {
        uint32_t colTileSize = BASE_TILE_SIZE;
        uint32_t rowTileSize = BASE_TILE_SIZE;
        if (this->rows <= 128) {
            auto rowsAlign = ((this->rows + 32 - 1) / 32) * 32;
            auto multiple = BASE_TILE_SIZE / rowsAlign;
            rowTileSize = BASE_TILE_SIZE / multiple;
            colTileSize = colTileSize * multiple;
        } else if (this->cols <= 128) {
            auto colsAlign = ((this->cols + 32 - 1) / 32) * 32;
            auto multiple = BASE_TILE_SIZE / colsAlign;
            colTileSize = BASE_TILE_SIZE / multiple;
            rowTileSize = rowTileSize * multiple;
        }
        
        uint32_t colBlocks = taskCols / colTileSize;
        uint32_t colLeft = taskCols % colTileSize;
        uint32_t rowBlocks = taskRows / rowTileSize;
        uint32_t rowLeft = taskRows % rowTileSize;
        for (uint32_t rowBlockIdx = 0; rowBlockIdx <= rowBlocks; rowBlockIdx++) {
            if (rowBlockIdx == rowBlocks && rowLeft == 0) {
                break;
            }
            uint32_t rowSize = (rowBlockIdx == rowBlocks ? rowLeft : rowTileSize);
            for (uint32_t colBlockIdx = 0; colBlockIdx <= colBlocks; colBlockIdx++) {
                if (colBlockIdx == colBlocks && colLeft == 0) {
                    break;
                }
                uint32_t colSize = (colBlockIdx == colBlocks ? colLeft : colTileSize);
                uint32_t srcOffset = (batchSrcGm + (startRow + rowBlockIdx * rowTileSize) * this->cols + 
                                      startCol + colBlockIdx * colTileSize);
                uint32_t dstOffset = (batchDstGm + (startCol + colBlockIdx * colTileSize) * this->rows + 
                                      rowBlockIdx * rowTileSize + startRow);
                this->LoadDataToUb(srcOffset, rowSize, colSize);
                PIPE_MTE2_S();
                this->DoTranspose(rowSize, colSize);
                PIPE_V_S();
                this->StoreDataToGm(dstOffset, rowSize, colSize);
                PIPE_MTE3_S();
            }
        }
    }

    __aicore__ inline void GetNextCore(uint32_t* coreId) {
        *coreId += 1;
        if (*coreId == this->coreNums) {
            *coreId = 0;
        }
    }

    __aicore__ inline void ProcessByRows() {
        uint64_t batchCores = this->coreNums / this->batchSize;
        batchCores = batchCores > 0 ? batchCores : 1;
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);

        // 向整块对齐，方便使用gather
        if (this->cols <= 128) {
            auto colsAlign = ((this->cols + 32 - 1) / 32) * 32;
            auto multiple = BASE_TILE_SIZE / colsAlign;
            aliged = BASE_TILE_SIZE * multiple;
        }

        uint32_t baseRows = this->rows / batchCores;
        uint32_t extraRows = this->rows % batchCores;
        if (baseRows > 0) {
            baseRows = ((baseRows + aliged - 1) / aliged) * aliged;
            batchCores = this->rows / baseRows;
            extraRows = this->rows - batchCores * baseRows;
        }
        for (uint32_t i = 0; i < this->batchSize; i++) {
            uint32_t batchSrcGm = i * this->rows * this->cols;
            uint32_t batchDstGm = i * this->cols * this->rows;
            for (uint32_t j = 0; j <= batchCores; j++) {
                if (j == batchCores && extraRows == 0) {
                    break;
                }
                uint64_t transposeRows = j == batchCores ? extraRows : baseRows;
                uint64_t transposeStartRow = j * baseRows;
                uint64_t transposeCols = this->cols;
                uint64_t transposeStartCol = 0;
                this->GetNextCore(this->coreId);
                if (GetBlockIdx() != *this->coreId) {
                    continue;
                }
                this->ProcessTask(transposeStartCol, transposeCols, batchSrcGm, batchDstGm,
                                  transposeStartRow, transposeRows);
            }
        }
    }

    __aicore__ inline void ProcessByColumns() {
        uint64_t batchCores = this->coreNums / this->batchSize;
        batchCores = batchCores > 0 ? batchCores : 1;
        uint32_t aliged = BYTE_ALIGNMENT / sizeof(T);
        // 向整块对齐，方便使用gather
        if (this->rows <= 128) {
            auto rowsAlign = ((this->rows + 32 - 1) / 32) * 32;
            auto multiple = BASE_TILE_SIZE / rowsAlign;
            aliged = BASE_TILE_SIZE * multiple;
        }


        uint32_t baseCols = this->cols / batchCores;
        uint32_t extraCols = this->cols % batchCores;
        if (baseCols > 0) {
            baseCols = ((baseCols + aliged - 1) / aliged) * aliged;
            batchCores = this->cols / baseCols;
            extraCols = this->cols - batchCores * baseCols;
        }
        for (uint32_t i = 0; i < this->batchSize; i++) {
            uint32_t batchSrcGm = i * this->rows * this->cols;
            uint32_t batchDstGm = i * this->cols * this->rows;
            for (uint32_t j = 0; j <= batchCores; j++) {
                if (j == batchCores && extraCols == 0) {
                    break;
                }
                uint64_t transposeCols = j == batchCores ? extraCols : baseCols;
                uint64_t transposeStartCol = j * baseCols;
                this->GetNextCore(this->coreId);
                if (GetBlockIdx() != *this->coreId) {
                    continue;
                }
                this->ProcessTask(transposeStartCol, transposeCols, batchSrcGm, batchDstGm, 0, this->rows);
            }
        }
    }

    __aicore__ inline void LoadDataToUb(uint32_t srcOffset, uint32_t rowSize, uint32_t colSize) {
        if (this->isRowSmall) {
            auto rowSizeAligned = (rowSize + 32 - 1) / 32 * 32;
            auto multiple = BASE_TILE_SIZE / rowSizeAligned;
            if (colSize == BASE_TILE_SIZE * multiple) {
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(rowSize * colSize * sizeof(T)), 0, 0, 0};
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
                        Cast(this->srcUbLocal, srcUbLocalT.template ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, rowSize * colSize);
                    } else {
                        Cast(this->srcUbLocal, srcUbLocalT, RoundMode::CAST_NONE, rowSize * colSize);
                    }
                    PIPE_V_S();
                }
                return;
            }
        }

        // if (this->isColSmall) {
        //     auto colSizeAligned = (colSize + 32 - 1) / 32 * 32;
        //     auto multiple = BASE_TILE_SIZE / colSizeAligned;
        //     if (rowSize == BASE_TILE_SIZE * multiple) {
        //         DataCopyExtParams copyParams{1, static_cast<uint32_t>(rowSize * colSize * sizeof(T)), 0, 0, 0};
        //         DataCopyPadExtParams<T> padParams{true, 0, 0, 0};

        //         if constexpr (std::is_same<T, U>::value) {
        //             DataCopyPad(this->srcUbLocal[0], this->srcGm[srcOffset], copyParams, padParams);
        //         } else {
        //             auto srcUbLocalT = std::is_same<T, int64_t>::value ? 
        //                 this->srcUbLocal.template ReinterpretCast<T>() : // int64->int32时需要借用this->dstUbLocal的空间
        //                 this->srcUbLocal.template ReinterpretCast<T>()[CACHE_CAPACITY];
        //             DataCopyPad(srcUbLocalT, this->srcGm[srcOffset], copyParams, padParams);
        //             PIPE_MTE2_S();
        //             if constexpr (std::is_same<T, bool>::value) {
        //                 Cast(this->srcUbLocal, srcUbLocalT.template ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, rowSize * colSize);
        //             } else {
        //                 Cast(this->srcUbLocal, srcUbLocalT, RoundMode::CAST_NONE, rowSize * colSize);
        //             }
        //             PIPE_V_S();
        //         }
        //         return;
        //     }
        // }


        auto colSizeAligned = (colSize + 32 - 1) / 32 * 32;
        uint32_t dstStride = (colSizeAligned - colSize);
        uint32_t aligned = 32 / sizeof(T);
        dstStride = dstStride / aligned;

        DataCopyExtParams copyParams{
            static_cast<uint16_t>(rowSize),
            static_cast<uint32_t>(colSize * sizeof(T)),
            static_cast<uint32_t>(this->cols * sizeof(T) - colSize * sizeof(T)), // 源数据上前一块数据的尾，到下一块数据的头的字节数
            dstStride, // 目的数据前一块数据的尾，到下一块数据的头的距离，单位为32字节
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
                Cast(this->srcUbLocal, srcUbLocalT.template ReinterpretCast<uint8_t>(), RoundMode::CAST_NONE, rowSize * colSizeAligned);
            } else {
                Cast(this->srcUbLocal, srcUbLocalT, RoundMode::CAST_NONE, rowSize * colSizeAligned);
            }
            PIPE_V_S();
        }
    }

    __aicore__ inline void StoreDataToGm(uint32_t dstOffset, uint32_t rowSize, uint32_t colSize) {
        if (this->isRowSmall) {
            auto rowSizeAligned = (rowSize + 32 - 1) / 32 * 32;
            auto multiple = BASE_TILE_SIZE / rowSizeAligned;
            if (colSize == BASE_TILE_SIZE * multiple) {
                LocalTensor<Q> srcLocalQ;
                if constexpr (!std::is_same<U, Q>::value) {
                    auto srcLocalU = this->srcUbLocal.template ReinterpretCast<U>();
                    DataCopy(srcLocalU, this->dstUbLocal, colSize * rowSize); // todo: 好像有点多余
                    PIPE_V_S();
                    srcLocalQ = this->dstUbLocal.template ReinterpretCast<Q>();
                    // srcLocalU -> srcLocalQ: fp32->fp16/bf16、int32->int64、half->int8/uint8/bool
                    if constexpr (!std::is_same<Q, bool>::value) {
                        Cast(srcLocalQ, srcLocalU, RoundMode::CAST_RINT, colSize * rowSize);
                    } else {
                        Cast(srcLocalQ.template ReinterpretCast<uint8_t>(), srcLocalU, RoundMode::CAST_RINT, colSize * rowSize);
                    }
                    PIPE_V_S();
                } else {
                    srcLocalQ = this->dstUbLocal;
                }
                DataCopyExtParams dstCopyParams{1, static_cast<uint32_t>(rowSize * colSize * sizeof(Q)), 0, 0, 0};
                DataCopyPad(this->dstGm[dstOffset], srcLocalQ, dstCopyParams);
                return;
            }
        }

        // if (this->isColSmall) {
        //     auto colSizeAligned = (colSize + 32 - 1) / 32 * 32;
        //     auto multiple = BASE_TILE_SIZE / colSizeAligned;
        //     if (rowSize == BASE_TILE_SIZE * multiple) {
        //         LocalTensor<Q> srcLocalQ;
        //         if constexpr (!std::is_same<U, Q>::value) {
        //             auto srcLocalU = this->srcUbLocal.template ReinterpretCast<U>();
        //             DataCopy(srcLocalU, this->dstUbLocal, colSize * rowSize); // todo: 好像有点多余
        //             PIPE_V_S();
        //             srcLocalQ = this->dstUbLocal.template ReinterpretCast<Q>();
        //             // srcLocalU -> srcLocalQ: fp32->fp16/bf16、int32->int64、half->int8/uint8/bool
        //             if constexpr (!std::is_same<Q, bool>::value) {
        //                 Cast(srcLocalQ, srcLocalU, RoundMode::CAST_RINT, colSize * rowSize);
        //             } else {
        //                 Cast(srcLocalQ.template ReinterpretCast<uint8_t>(), srcLocalU, RoundMode::CAST_RINT, colSize * rowSize);
        //             }
        //             PIPE_V_S();
        //         } else {
        //             srcLocalQ = this->dstUbLocal;
        //         }
        //         DataCopyExtParams dstCopyParams{1, static_cast<uint32_t>(rowSize * colSize * sizeof(Q)), 0, 0, 0};
        //         DataCopyPad(this->dstGm[dstOffset], srcLocalQ, dstCopyParams);
        //         return;
        //     }
        // }


        uint32_t rowSizeAligned = (rowSize + 32 - 1) / 32 * 32;
        LocalTensor<Q> srcLocalQ;
        if constexpr (!std::is_same<U, Q>::value) {
            auto srcLocalU = this->srcUbLocal.template ReinterpretCast<U>();
            DataCopy(srcLocalU, this->dstUbLocal, colSize * rowSizeAligned);
            PIPE_V_S();
            srcLocalQ = this->dstUbLocal.template ReinterpretCast<Q>();
            // srcLocalU -> srcLocalQ: fp32->fp16/bf16、int32->int64、half->int8/uint8/bool
            if constexpr (!std::is_same<Q, bool>::value) {
                Cast(srcLocalQ, srcLocalU, RoundMode::CAST_RINT, colSize * rowSizeAligned);
            } else {
                Cast(srcLocalQ.template ReinterpretCast<uint8_t>(), srcLocalU, RoundMode::CAST_RINT, colSize * rowSizeAligned);
            }
            PIPE_V_S();
        } else {
            srcLocalQ = this->dstUbLocal;
        }

        uint32_t srcUbStride = rowSizeAligned - rowSize;
        uint32_t aliged = 32 / sizeof(Q);
        srcUbStride = srcUbStride / aliged;
        DataCopyExtParams dstCopyParams{
            static_cast<uint16_t>(colSize),
            static_cast<uint32_t>(rowSize * sizeof(Q)),
            srcUbStride, // 源数据前一块数据的尾，到下一块数据的头的距离，单位为32字节
            static_cast<uint32_t>(this->rows * sizeof(Q) - rowSize * sizeof(Q)), // 目的数据前一块数据的尾，到下一块数据的头的距离，单位为字节
            0
        };
        DataCopyPad(this->dstGm[dstOffset], srcLocalQ, dstCopyParams);
    }

    __aicore__ inline void DoTranspose(uint32_t rowSize, uint32_t colSize) {
        if (this->isRowSmall) {
            auto rowSizeAligned = (rowSize + 32 - 1) / 32 * 32;
            auto multiple = BASE_TILE_SIZE / rowSizeAligned;
            if (colSize == BASE_TILE_SIZE * multiple) {
                
                if (GetBlockIdx() == 0) {
                    PRINTF("============== before ============\n");
                    for (uint32_t i = 0; i < rowSize; i++) {
                        for (uint32_t j = 0; j < colSize; j++) {
                            PRINTF("%f ", this->srcUbLocal.GetValue(i * colSize + j));
                        }
                        PRINTF("\n");
                    }
                }

                Gather(this->dstUbLocal, this->srcUbLocal, this->gatherIndicesLocal, 0, rowSize * colSize / 2);
                PipeBarrier<PIPE_V>();
                Gather(this->dstUbLocal[rowSize * colSize / 2], this->srcUbLocal, this->gatherIndicesLocal[rowSize * colSize / 2], 0, rowSize * colSize / 2);

                PIPE_V_S();

                if (GetBlockIdx() == 0) {
                    PRINTF("============== after ============\n");
                    for (uint32_t i = 0; i < colSize; i++) {
                        for (uint32_t j = 0; j < rowSize; j++) {
                            PRINTF("%f ", this->dstUbLocal.GetValue(i * rowSize + j));
                        }
                        PRINTF("\n");
                    }
                }

                return;
            } else {
                PRINTF("========== colsSize 非整块 ============\n");
                PRINTF("rowSize: %u, colSize: %u, rowSizeAligned: %u, multiple: %u\n", rowSize, colSize, rowSizeAligned, multiple);
            }
        }
        // if (this->isColSmall) {
        //     auto colSizeAligned = (colSize + 32 - 1) / 32 * 32;
        //     auto multiple = BASE_TILE_SIZE / colSizeAligned;
        //     if (rowSize == BASE_TILE_SIZE * multiple) {
        //         Gather(this->dstUbLocal, this->srcUbLocal, this->gatherIndicesLocal, 0, rowSize * colSize / 2);
        //         PipeBarrier<PIPE_V>();
        //         Gather(this->dstUbLocal[rowSize * colSize / 2], this->srcUbLocal, this->gatherIndicesLocal[rowSize * colSize / 2], 0, rowSize * colSize / 2);
        //         return;
        //     }
        // }


        auto rowSizeAligned = (rowSize + 32 - 1) / 32 * 32;
        auto colSizeAligned = (colSize + 32 - 1) / 32 * 32;
        if constexpr (std::is_same<U, float>::value || std::is_same<U, int32_t>::value) {
            LocalTensor<float> dstUbLocal = this->dstUbLocal.template ReinterpretCast<float>();
            LocalTensor<float> srcUbLocal = this->srcUbLocal.template ReinterpretCast<float>();
            TransposeFloat(dstUbLocal, srcUbLocal, rowSizeAligned, colSizeAligned);
        } else if constexpr (std::is_same<U, half>::value || std::is_same<U, bfloat16_t>::value) {
            LocalTensor<half> dstUbLocal = this->dstUbLocal.template ReinterpretCast<half>();
            LocalTensor<half> srcUbLocal = this->srcUbLocal.template ReinterpretCast<half>();
            TransposeHalf(dstUbLocal, srcUbLocal, rowSizeAligned, colSizeAligned);
        }
    }

    __aicore__ inline void ReadTransposeOffset() {
        auto gatherLocalStart = CACHE_CAPACITY * sizeof(int32_t) * 2;
        auto offsetLocal = this->allUbLocal[gatherLocalStart].template ReinterpretCast<int32_t>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(128 *  128 * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> padParams{true, 0, 0, 0};
        DataCopyPad(offsetLocal, this->transposeOffsetGm, copyParams, padParams);
        PIPE_MTE2_S();
        this->gatherIndicesLocal = offsetLocal.template ReinterpretCast<uint32_t>();
    }

private:
    bool isRowSmall = false;
    bool isColSmall = false;
    LocalTensor<U> srcUbLocal;
    LocalTensor<U> dstUbLocal;
    LocalTensor<uint32_t> gatherIndicesLocal;
    GlobalTensor<T> srcGm;
    GlobalTensor<Q> dstGm;
    LocalTensor<uint8_t> allUbLocal;
    uint32_t batchSize;
    uint32_t rows;
    uint32_t cols;
    uint32_t coreNums;
    uint32_t* coreId;
    GlobalTensor<int32_t> transposeOffsetGm;
};
}
#endif
