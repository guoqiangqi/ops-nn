/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CATLASS_GEMM_BLOCK_BLOCK_SCHEDULER_SYRK_H
#define CATLASS_GEMM_BLOCK_BLOCK_SCHEDULER_SYRK_H

#include "../../gemm_coord.hpp"
#include "../../matrix_coord.hpp"

namespace Catlass::Gemm::Block {

/// Visit lower-triangle tiles column by column. Even columns run from the
/// diagonal downward; odd columns run from the bottom upward, so the next
/// column still hits the X1 row panels left in L2. A whole column reuses one
/// X2 panel. The tail round still cuts only rows.
///
/// When coreNum is the number of launched AIC cores and the triangle does not
/// divide evenly, the last round's tiles are cut into 16-row bands until every
/// core has one tail piece.
struct SyrkBlockScheduler {
    static constexpr uint32_t kRowAlign = 16;

    GemmCoord problemShape;
    MatrixCoord tileMN;
    static constexpr uint32_t kMaxCores = 128;

    uint32_t triangleTasks{0};
    uint32_t tasksPerBatch{0};
    uint32_t coreNum{0};
    uint32_t mainTasks{0};
    uint32_t tailTiles{0};
    uint32_t tailPieces{0};
    uint32_t tailParts[kMaxCores]{};

    CATLASS_HOST_DEVICE
    SyrkBlockScheduler(GemmCoord const& problemShape_, MatrixCoord const& tileMN_, uint32_t coreNum_ = 0)
        : problemShape(problemShape_), tileMN(tileMN_), coreNum(coreNum_)
    {
        uint32_t tileCount = CeilDiv(problemShape.m(), tileMN.row());
        triangleTasks = tileCount * (tileCount + 1) / 2;
        mainTasks = triangleTasks;
        tailPieces = 0;
        // The last round used to keep whole tiles, so coreNum - (tasks % coreNum) cores sat idle
        // whenever that remainder could not be divided evenly. Split only as many rows as it
        // takes to hand every core one tail piece. Pieces stay 16-row aligned.
        if (coreNum > 1 && coreNum <= kMaxCores && triangleTasks > coreNum) {
            tailTiles = triangleTasks % coreNum;
            mainTasks = triangleTasks - tailTiles;
            if (tailTiles > 0) {
                uint32_t cap[kMaxCores];
                uint32_t parts[kMaxCores];
                uint32_t sumCap = 0;
                for (uint32_t i = 0; i < tailTiles; ++i) {
                    uint32_t tileRow = 0;
                    uint32_t tileCol = 0;
                    Locate(mainTasks + i, tileRow, tileCol);
                    uint32_t quanta = TileRows(tileRow) / kRowAlign;
                    cap[i] = quanta == 0 ? 1 : quanta;
                    parts[i] = 1;
                    sumCap += cap[i];
                }
                uint32_t target = Min(coreNum, sumCap);
                uint32_t sum = tailTiles;
                while (sum < target) {
                    int best = -1;
                    for (uint32_t i = 0; i < tailTiles; ++i) {
                        if (parts[i] >= cap[i]) {
                            continue;
                        }
                        if (best < 0 || cap[i] - parts[i] > cap[best] - parts[best]) {
                            best = static_cast<int>(i);
                        }
                    }
                    if (best < 0) {
                        break;
                    }
                    parts[best] += 1;
                    sum += 1;
                }
                if (sum > tailTiles) {
                    tailPieces = sum;
                    for (uint32_t i = 0; i < tailTiles; ++i) {
                        tailParts[i] = parts[i];
                    }
                } else {
                    mainTasks = triangleTasks;
                    tailTiles = 0;
                }
            }
        }
        tasksPerBatch = mainTasks + tailPieces;
    }

    CATLASS_HOST_DEVICE
    uint32_t GetCoreLoops() const
    {
        return tasksPerBatch;
    }

    CATLASS_HOST_DEVICE
    uint32_t GetBatchIdx(uint32_t taskIdx) const
    {
        return tasksPerBatch == 0 ? 0 : taskIdx / tasksPerBatch;
    }

    CATLASS_HOST_DEVICE
    GemmCoord GetBlockCoord(uint32_t taskIdx) const
    {
        uint32_t tileRow = 0;
        uint32_t tileCol = 0;
        uint32_t rowInTile = 0;
        uint32_t rows = 0;
        Decode(taskIdx % tasksPerBatch, tileRow, tileCol, rowInTile, rows);
        return GemmCoord{tileRow, tileCol, 0};
    }

    CATLASS_HOST_DEVICE
    GemmCoord GetActualBlockShape(GemmCoord const& blockCoord) const
    {
        return GemmCoord{TileRows(blockCoord.m()), TileCols(blockCoord.n()), problemShape.k()};
    }

    /// Shape of one scheduled piece. A tail piece is a row band of its parent tile.
    CATLASS_HOST_DEVICE
    GemmCoord GetTaskShape(uint32_t taskIdx) const
    {
        uint32_t tileRow = 0;
        uint32_t tileCol = 0;
        uint32_t rowInTile = 0;
        uint32_t rows = 0;
        Decode(taskIdx % tasksPerBatch, tileRow, tileCol, rowInTile, rows);
        return GemmCoord{rows, TileCols(tileCol), problemShape.k()};
    }

    CATLASS_HOST_DEVICE
    MatrixCoord GetElementOffset(uint32_t taskIdx) const
    {
        uint32_t tileRow = 0;
        uint32_t tileCol = 0;
        uint32_t rowInTile = 0;
        uint32_t rows = 0;
        Decode(taskIdx % tasksPerBatch, tileRow, tileCol, rowInTile, rows);
        return MatrixCoord{tileRow * tileMN.row() + rowInTile, tileCol * tileMN.column()};
    }

    CATLASS_HOST_DEVICE
    uint32_t TileRows(uint32_t tileRow) const
    {
        uint32_t start = tileRow * tileMN.row();
        return start >= problemShape.m() ? 0 : Min(tileMN.row(), problemShape.m() - start);
    }

    CATLASS_HOST_DEVICE
    uint32_t TileCols(uint32_t tileCol) const
    {
        uint32_t start = tileCol * tileMN.column();
        return start >= problemShape.n() ? 0 : Min(tileMN.column(), problemShape.n() - start);
    }

    CATLASS_HOST_DEVICE
    uint32_t TileCount() const
    {
        return CeilDiv(problemShape.m(), tileMN.row());
    }

    CATLASS_HOST_DEVICE
    void Locate(uint32_t triangleIdx, uint32_t& tileRow, uint32_t& tileCol) const
    {
        uint32_t tileCount = TileCount();
        uint32_t remaining = triangleIdx;
        for (uint32_t col = 0; col < tileCount; ++col) {
            uint32_t length = tileCount - col;
            if (remaining < length) {
                tileCol = col;
                tileRow = (col % 2 == 0) ? (col + remaining) : (tileCount - 1 - remaining);
                return;
            }
            remaining -= length;
        }
        tileRow = 0;
        tileCol = 0;
    }

    CATLASS_HOST_DEVICE
    void Decode(uint32_t index, uint32_t& tileRow, uint32_t& tileCol, uint32_t& rowInTile, uint32_t& rows) const
    {
        uint32_t triangleIdx = index;
        uint32_t part = 0;
        uint32_t parts = 1;
        if (tailPieces > 0 && index >= mainTasks) {
            uint32_t tailIndex = index - mainTasks;
            uint32_t acc = 0;
            uint32_t ordinal = 0;
            for (; ordinal < tailTiles; ++ordinal) {
                parts = tailParts[ordinal];
                if (tailIndex < acc + parts) {
                    part = tailIndex - acc;
                    break;
                }
                acc += parts;
            }
            triangleIdx = mainTasks + ordinal;
        }
        Locate(triangleIdx, tileRow, tileCol);
        uint32_t tileRows = TileRows(tileRow);
        if (tailPieces > 0 && index >= mainTasks && parts > 1) {
            SplitRows(tileRows, parts, part, rowInTile, rows);
        } else {
            rowInTile = 0;
            rows = tileRows;
        }
    }

    CATLASS_HOST_DEVICE
    static void SplitRows(uint32_t length, uint32_t parts, uint32_t part, uint32_t& offset, uint32_t& size)
    {
        uint32_t quanta = length / kRowAlign;
        uint32_t leftover = length % kRowAlign;
        uint32_t base = quanta / parts;
        uint32_t extra = quanta % parts;
        uint32_t mine = base + (part < extra ? 1u : 0u);
        uint32_t before = part * base + (part < extra ? part : extra);
        offset = before * kRowAlign;
        size = mine * kRowAlign;
        if (part + 1 == parts) {
            size += leftover;
        }
    }
};

} // namespace Catlass::Gemm::Block

#endif // CATLASS_GEMM_BLOCK_BLOCK_SCHEDULER_SYRK_H
