/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_KERNEL_H
#define OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_KERNEL_H

#include "../../swiglu_group_quant/arch35/swiglu_group_quant_base.h"
#include "swiglu_group_quant_with_dual_axis_axis2.h"
#include "swiglu_group_quant_with_dual_axis_prepare.h"

namespace SwigluGroupQuantWithDualAxisKernel {
using namespace AscendC;
using namespace SwigluGroupQuantWithAttrs;
constexpr int64_t kDualAxisRows = 64;
constexpr uint32_t kOutputOriginFlag = 1U << 3;

template <typename T0, typename T1, bool outputOrigin>
class SwigluGroupQuantWithDualAxis {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y1, GM_ADDR scale1, GM_ADDR y2,
                                GM_ADDR scale2, GM_ADDR yOrigin, const SwigluGroupQuantWithDualAxisTilingData* tiling,
                                TPipe* pipe)
    {
        tiling_ = tiling;
        pipe_ = pipe;
        xGm_.SetGlobalBuffer((__gm__ T0*)x);
        y1Gm_.SetGlobalBuffer((__gm__ T1*)y1);
        scale1Gm_.SetGlobalBuffer((__gm__ uint8_t*)scale1);
        y2Gm_.SetGlobalBuffer((__gm__ T1*)y2);
        scale2Gm_.SetGlobalBuffer((__gm__ uint8_t*)scale2);
        scale2PairGm_.SetGlobalBuffer((__gm__ int16_t*)scale2);
        if constexpr (outputOrigin) {
            yOriginGm_.SetGlobalBuffer((__gm__ T0*)yOrigin);
        }
        hasWeight_ = (tiling_->flags & (1U << 0)) != 0;
        hasGroup_ = (tiling_->flags & (1U << 1)) != 0;
        hasClamp_ = (tiling_->flags & (1U << 2)) != 0;
        if (hasWeight_) {
            weightGm_.SetGlobalBuffer((__gm__ uint8_t*)weight);
        }
        if (hasGroup_) {
            groupGm_.SetGlobalBuffer((__gm__ int64_t*)groupIndex);
        }

        const int64_t rows = kDualAxisRows;
        const int64_t cols = tiling_->tileCols;
        pipe_->InitBuffer(aQue_, 2, rows * SwigluGroupQuant::RoundUp<T0>(cols) * sizeof(T0));
        pipe_->InitBuffer(bQue_, 2, rows * SwigluGroupQuant::RoundUp<T0>(cols) * sizeof(T0));
        if (hasWeight_) {
            pipe_->InitBuffer(weightQue_, 1, SwigluGroupQuant::RoundUp<uint8_t>(rows * sizeof(float)));
        }
        pipe_->InitBuffer(y1Que_, 1, rows * SwigluGroupQuant::RoundUp<T1>(cols));
        if constexpr (outputOrigin) {
            pipe_->InitBuffer(y2Que_, 2, rows * SwigluGroupQuant::RoundUp<T1>(cols));
        } else {
            pipe_->InitBuffer(y2Que_, 1, rows * SwigluGroupQuant::RoundUp<T1>(cols));
        }
        pipe_->InitBuffer(scale1Que_, 1, SwigluGroupQuant::CeilDiv(rows * ((cols + 31) / 32 + 1), 64L) * 256);
        if constexpr (outputOrigin) {
            pipe_->InitBuffer(scale2Que_, 2, SwigluGroupQuant::RoundUp<uint8_t>(2 * cols));
        } else {
            pipe_->InitBuffer(scale2Que_, 1, SwigluGroupQuant::RoundUp<uint8_t>(2 * cols));
        }
        if constexpr (outputOrigin) {
            pipe_->InitBuffer(activationQue_, 1, rows * SwigluGroupQuant::RoundUp<T0>(cols) * sizeof(T0));
        } else {
            pipe_->InitBuffer(uBuf_, rows * SwigluGroupQuant::RoundUp<float>(cols) * sizeof(float));
        }
        pipe_->InitBuffer(invScale1Buf_, rows * SwigluGroupQuant::RoundUp<float>((cols + 7) / 8) * sizeof(float));
        pipe_->InitBuffer(axis2MaxBuf_, 2 * SwigluGroupQuant::RoundUp<float>(cols) * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (tiling_->version != 2 || GetBlockIdx() >= tiling_->usedCoreCount) {
            return;
        }
        const int64_t core = GetBlockIdx();
        const int64_t cores = tiling_->usedCoreCount;
        SanitizeGroupsAndClearScale2Padding(core, cores);
        if (hasGroup_) {
            if (groupsAligned32_) {
                ProcessAlignedGroups(core, cores);
            } else {
                ProcessPackedGroups(core, cores);
            }
            return;
        }
        const int64_t colTiles = SwigluGroupQuant::CeilDiv(tiling_->h, tiling_->tileCols);
        int64_t groupStart = 0;
        int64_t rotate = 0;
        const int64_t groups = 1;
        for (int64_t group = 0; group < groups; ++group) {
            const int64_t groupEnd = tiling_->t;
            const int64_t count = groupEnd - groupStart;
            const int64_t rowPairs = SwigluGroupQuant::CeilDiv(count, kDualAxisRows);
            const int64_t work = rowPairs * colTiles;
            // Preserve task ownership and order without scanning other cores' tasks.
            const int64_t firstTask = colTiles < cores ? (core + cores - rotate) % cores : core;
            if (firstTask < work) {
                PrefetchTask(firstTask, colTiles, groupStart, count);
            }
            for (int64_t task = firstTask; task < work; task += cores) {
                const int64_t nextTask = task + cores;
                const bool hasNextTask = nextTask < work;
                if (hasNextTask) {
                    PrefetchTask(nextTask, colTiles, groupStart, count);
                }
                const int64_t rowPair = task / colTiles;
                const int64_t colTile = task % colTiles;
                const int64_t rowStart = groupStart + rowPair * kDualAxisRows;
                const int64_t colStart = colTile * tiling_->tileCols;
                const int64_t remainingRows = count - rowPair * kDualAxisRows;
                const int64_t remainingCols = tiling_->h - colStart;
                const int64_t realRows = remainingRows < kDualAxisRows ? remainingRows : kDualAxisRows;
                const int64_t realCols = remainingCols < tiling_->tileCols ? remainingCols : tiling_->tileCols;
                const int64_t scale2Pair = groupStart / kDualAxisRows + group + rowPair;
                ProcessTile(rowStart, colStart, realRows, realCols, scale2Pair);
            }
            if (colTiles < cores) {
                rotate = (rotate + work) % cores;
            }
            groupStart = groupEnd;
        }
        if constexpr (outputOrigin) {
            DrainPendingRoute2();
        }
    }

private:
    // The documented contract requires group_index to be non-decreasing with
    // group_index[G-1] == T. The standalone grouped quant kernel does not check
    // the values, it only skips non-positive groups, so malformed input degrades
    // there instead of aborting. Mirror that tolerance: clamp every endpoint into
    // [0, T] and force the final endpoint to T, which keeps every row mapped to
    // some group and makes the accumulation below terminate safely.
    __aicore__ inline int64_t GroupEndpoint(int64_t group)
    {
        if (!hasGroup_) {
            return tiling_->t;
        }
        int64_t endpoint = groupGm_.GetValue(group);
        if (endpoint < 0) {
            endpoint = 0;
        } else if (endpoint > tiling_->t) {
            endpoint = tiling_->t;
        }
        if (group + 1 >= tiling_->groupCount) {
            endpoint = tiling_->t;
        }
        return endpoint;
    }

    __aicore__ inline void ClearScale2Rows(int64_t rowBegin, int64_t rowEnd, int64_t& taskBase,
                                           int64_t core, int64_t cores, const LocalTensor<uint8_t>& zero)
    {
        if (rowBegin >= rowEnd) {
            return;
        }
        const int64_t colTiles = SwigluGroupQuant::CeilDiv(tiling_->h, tiling_->tileCols);
        const int64_t work = (rowEnd - rowBegin) * colTiles;
        const int64_t rotation = taskBase % cores;
        const int64_t firstTask = core >= rotation ? core - rotation : core + cores - rotation;
        for (int64_t task = firstTask; task < work; task += cores) {
            const int64_t row = rowBegin + task / colTiles;
            const int64_t tile = task % colTiles;
            const int64_t colStart = tile * tiling_->tileCols;
            const int64_t cols = tiling_->h - colStart < tiling_->tileCols ? tiling_->h - colStart :
                                                                             tiling_->tileCols;
            SwigluGroupQuant::CopyOut(zero, scale2Gm_[row * tiling_->h * 2 + colStart * 2], 1, cols * 2);
        }
        taskBase += work;
    }

    __aicore__ inline void SanitizeGroupsAndClearScale2Padding(int64_t core, int64_t cores)
    {
        if (!hasGroup_) {
            // The non-group output has ceil(T / 64) rows, matching
            // SwigluMxQuantWithDualAxis.  A short final pair writes its
            // missing slot as zero in the route-2 VF; no extra public row is
            // reserved or cleared for an exact 64-row multiple.
            return;
        }
        LocalTensor<uint8_t> zero = scale2Que_.template AllocTensor<uint8_t>();
        Duplicate<uint8_t>(zero, static_cast<uint8_t>(0), 2 * tiling_->tileCols);
        scale2Que_.EnQue(zero);
        zero = scale2Que_.template DeQue<uint8_t>();
        int64_t taskBase = 0;
        groupsAligned32_ = true;
        for (int64_t group = 0; group < tiling_->groupCount; ++group) {
            const int64_t groupEnd = GroupEndpoint(group);
            groupsAligned32_ = groupsAligned32_ && (groupEnd % 32 == 0);
        }
        ClearScale2Rows(0, tiling_->t / kDualAxisRows + tiling_->groupCount,
                        taskBase, core, cores, zero);
        scale2Que_.FreeTensor(zero);
        SyncAll();
    }

    __aicore__ inline void CopyOutScale2(const LocalTensor<uint8_t>& scale, int64_t pair, int64_t colStart,
                                          int64_t cols, bool slotOnly, bool secondSlot)
    {
        if (!slotOnly) {
            SwigluGroupQuant::CopyOut(scale, scale2Gm_[pair * tiling_->h * 2 + colStart * 2], 1, cols * 2,
                                      (tiling_->h - cols) * 2);
            return;
        }
        SetAtomicAdd<int16_t>();
        SwigluGroupQuant::CopyOut(scale.template ReinterpretCast<int16_t>(),
                                  scale2PairGm_[pair * tiling_->h + colStart], 1, cols,
                                  tiling_->h - cols);
        DisableDmaAtomic();
    }

    __aicore__ inline void PrefetchTile(int64_t rowStart, int64_t colStart, int64_t rows, int64_t cols)
    {
        auto a = aQue_.template AllocTensor<T0>();
        auto b = bQue_.template AllocTensor<T0>();
        const int64_t inputRowStride = 2 * tiling_->h;
        CopyInPaddedRows(xGm_[rowStart * inputRowStride + colStart], a, inputRowStride, rows, cols,
                         tiling_->tileCols);
        CopyInPaddedRows(xGm_[rowStart * inputRowStride + tiling_->h + colStart], b, inputRowStride, rows, cols,
                         tiling_->tileCols);
        aQue_.EnQue(a);
        bQue_.EnQue(b);
    }

    __aicore__ inline void ProcessAlignedGroups(int64_t core, int64_t cores)
    {
        const int64_t colTiles = SwigluGroupQuant::CeilDiv(tiling_->h, tiling_->tileCols);
        const int64_t rowPairs = SwigluGroupQuant::CeilDiv(tiling_->t, kDualAxisRows);
        const int64_t work = rowPairs * colTiles;
        if (core < work) {
            PrefetchTask(core, colTiles, 0, tiling_->t);
        }
        int64_t group = 0;
        int64_t groupStart = 0;
        int64_t groupEnd = GroupEndpoint(0);
        for (int64_t task = core; task < work; task += cores) {
            const int64_t nextTask = task + cores;
            if (nextTask < work) {
                PrefetchTask(nextTask, colTiles, 0, tiling_->t);
            }
            const int64_t rowPair = task / colTiles;
            const int64_t colTile = task % colTiles;
            const int64_t rowStart = rowPair * kDualAxisRows;
            const int64_t colStart = colTile * tiling_->tileCols;
            const int64_t remainingRows = tiling_->t - rowStart;
            const int64_t remainingCols = tiling_->h - colStart;
            const int64_t rows = remainingRows < kDualAxisRows ? remainingRows : kDualAxisRows;
            const int64_t cols = remainingCols < tiling_->tileCols ? remainingCols : tiling_->tileCols;
            while (groupEnd <= rowStart && group + 1 < tiling_->groupCount) {
                groupStart = groupEnd;
                groupEnd = GroupEndpoint(++group);
            }
            const int64_t firstRows = groupEnd - rowStart < rows ? groupEnd - rowStart : rows;
            const int64_t firstBlock = (rowStart - groupStart) / 32;
            const int64_t firstPair = groupStart / kDualAxisRows + group + firstBlock / 2;
            const bool firstSecondSlot = (firstBlock & 1) != 0;
            if (firstRows == rows) {
                if (firstSecondSlot && rows > 32) {
                    // A tile starting in slot 1 spans two scale pairs, even within one group.
                    // Reuse the split route2 path: current pair/slot 1, then next pair/slot 0.
                    ProcessTile(rowStart, colStart, rows, cols, firstPair, 32, true, firstPair + 1);
                } else {
                    ProcessTile(rowStart, colStart, rows, cols, firstPair, rows, firstSecondSlot, -1);
                }
                continue;
            }
            int64_t secondGroup = group + 1;
            int64_t secondGroupStart = groupEnd;
            int64_t secondGroupEnd = GroupEndpoint(secondGroup);
            while (secondGroupEnd == secondGroupStart && secondGroup + 1 < tiling_->groupCount) {
                secondGroupEnd = GroupEndpoint(++secondGroup);
            }
            const int64_t secondPair = secondGroupStart / kDualAxisRows + secondGroup;
            ProcessTile(rowStart, colStart, rows, cols, firstPair, firstRows, firstSecondSlot, secondPair);
        }
        if constexpr (outputOrigin) {
            DrainPendingRoute2();
        }
    }

    __aicore__ inline void ProcessPackedBlockPair(
        int64_t core, int64_t cores, int64_t colTiles, int64_t& taskBase,
        int64_t rowStart, int64_t firstRows, int64_t firstPair, bool firstSecondSlot,
        int64_t secondRows, int64_t secondPair)
    {
        const int64_t rows = firstRows + secondRows;
        const int64_t rotation = taskBase % cores;
        int64_t colTask = core >= rotation ? core - rotation : core + cores - rotation;
        if (colTask < colTiles) {
            const int64_t colStart = colTask * tiling_->tileCols;
            const int64_t cols = tiling_->h - colStart < tiling_->tileCols ?
                                     tiling_->h - colStart : tiling_->tileCols;
            PrefetchTile(rowStart, colStart, rows, cols);
        }
        for (; colTask < colTiles; colTask += cores) {
            const int64_t nextColTask = colTask + cores;
            if (nextColTask < colTiles) {
                const int64_t nextColStart = nextColTask * tiling_->tileCols;
                const int64_t nextCols = tiling_->h - nextColStart < tiling_->tileCols ?
                                             tiling_->h - nextColStart : tiling_->tileCols;
                PrefetchTile(rowStart, nextColStart, rows, nextCols);
            }
            const int64_t colStart = colTask * tiling_->tileCols;
            const int64_t cols = tiling_->h - colStart < tiling_->tileCols ?
                                     tiling_->h - colStart : tiling_->tileCols;
            if (secondRows == 0) {
                ProcessTile(rowStart, colStart, rows, cols, firstPair, firstRows, firstSecondSlot, -1);
            } else if (firstPair == secondPair && !firstSecondSlot) {
                ProcessTile(rowStart, colStart, rows, cols, firstPair);
            } else {
                ProcessTile(rowStart, colStart, rows, cols, firstPair, firstRows,
                            firstSecondSlot, secondPair);
            }
        }
        taskBase += colTiles;
    }

    __aicore__ inline void ProcessPackedGroups(int64_t core, int64_t cores)
    {
        const int64_t colTiles = SwigluGroupQuant::CeilDiv(tiling_->h, tiling_->tileCols);
        int64_t taskBase = 0;
        int64_t groupStart = 0;
        bool hasPending = false;
        int64_t pendingRowStart = 0;
        int64_t pendingRows = 0;
        int64_t pendingPair = 0;
        bool pendingSecondSlot = false;
        for (int64_t group = 0; group < tiling_->groupCount; ++group) {
            const int64_t groupEnd = GroupEndpoint(group);
            const int64_t blockCount = SwigluGroupQuant::CeilDiv(groupEnd - groupStart, 32L);
            for (int64_t block = 0; block < blockCount; ++block) {
                const int64_t rowStart = groupStart + block * 32;
                const int64_t rows = groupEnd - rowStart < 32 ? groupEnd - rowStart : 32;
                const int64_t pair = groupStart / kDualAxisRows + group + block / 2;
                const bool secondSlot = (block & 1) != 0;
                if (!hasPending) {
                    pendingRowStart = rowStart;
                    pendingRows = rows;
                    pendingPair = pair;
                    pendingSecondSlot = secondSlot;
                    hasPending = true;
                    continue;
                }
                ProcessPackedBlockPair(core, cores, colTiles, taskBase,
                                       pendingRowStart, pendingRows, pendingPair, pendingSecondSlot,
                                       rows, pair);
                hasPending = false;
            }
            groupStart = groupEnd;
        }
        if (hasPending) {
            ProcessPackedBlockPair(core, cores, colTiles, taskBase,
                                   pendingRowStart, pendingRows, pendingPair, pendingSecondSlot,
                                   0, -1);
        }
        if constexpr (outputOrigin) {
            DrainPendingRoute2();
        }
    }

    __aicore__ inline void PrefetchTask(int64_t task, int64_t colTiles, int64_t groupStart, int64_t count)
    {
        const int64_t rowOffset = (task / colTiles) * kDualAxisRows;
        const int64_t rowStart = groupStart + rowOffset;
        const int64_t colStart = (task % colTiles) * tiling_->tileCols;
        const int64_t rows = count - rowOffset < kDualAxisRows ? count - rowOffset : kDualAxisRows;
        const int64_t cols = tiling_->h - colStart < tiling_->tileCols ? tiling_->h - colStart : tiling_->tileCols;
        PrefetchTile(rowStart, colStart, rows, cols);
    }

    __aicore__ inline void ProcessTile(int64_t rowStart, int64_t colStart, int64_t rows, int64_t cols,
                                       int64_t scale2Pair, int64_t firstRoute2Rows = -1,
                                       bool firstSecondSlot = false, int64_t secondScale2Pair = -1)
    {
        if constexpr (!outputOrigin) {
            ProcessTileFromU(rowStart, colStart, rows, cols, scale2Pair, firstRoute2Rows,
                             firstSecondSlot, secondScale2Pair);
            return;
        }
        if constexpr (outputOrigin) {
            DrainPendingRoute2();
        }
        LocalTensor<T0> a = aQue_.template DeQue<T0>();
        LocalTensor<T0> b = bQue_.template DeQue<T0>();
        LocalTensor<uint8_t> weight;
        if (hasWeight_) {
            const uint32_t weightBytes = tiling_->weightType == 2 ? sizeof(float) : sizeof(uint16_t);
            weight = weightQue_.template AllocTensor<uint8_t>();
            SwigluGroupQuant::CopyIn(weightGm_[rowStart * weightBytes], weight, 1, rows * weightBytes);
            weightQue_.EnQue(weight);
            weight = weightQue_.template DeQue<uint8_t>();
        }

        LocalTensor<float> invScale1 = invScale1Buf_.template Get<float>();
        LocalTensor<float> axis2Max = axis2MaxBuf_.template Get<float>();
        LocalTensor<T0> activation = activationQue_.template AllocTensor<T0>();
        LocalTensor<uint8_t> scale1 = scale1Que_.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> scale2 = scale2Que_.template AllocTensor<uint8_t>();

        PrepareActivationDispatch(activation, scale1, invScale1, a, b, weight, rows, cols);
        aQue_.FreeTensor(a);
        bQue_.FreeTensor(b);
        activationQue_.EnQue(activation);
        activation = activationQue_.template DeQue<T0>();
        if constexpr (outputOrigin) {
            CopyOutStridedRows(activation, yOriginGm_[rowStart * tiling_->h + colStart], rows, cols,
                               tiling_->tileCols, tiling_->h);
        }
        LocalTensor<T1> y1 = y1Que_.template AllocTensor<T1>();
        const uint16_t route2SplitRows = secondScale2Pair >= 0 ? firstRoute2Rows : (rows < 32 ? rows : 32);
        QuantizeRoute1Dispatch(y1, activation, invScale1, axis2Max, weight, rows, route2SplitRows);
        // Both routes reconstruct the same x-dtype weighted activation from F. Start route1's MTE3 transfers before
        // computing route2.
        y1Que_.EnQue(y1);
        scale1Que_.EnQue(scale1);
        y1 = y1Que_.template DeQue<T1>();
        CopyOutStridedRows(y1, y1Gm_[rowStart * tiling_->h + colStart], rows, cols, tiling_->tileCols, tiling_->h);
        y1Que_.FreeTensor(y1);
        scale1 = scale1Que_.template DeQue<uint8_t>();
        int64_t scaleCols = SwigluGroupQuant::CeilDiv(cols, 32);
        if (colStart + cols == tiling_->h && (SwigluGroupQuant::CeilDiv(tiling_->h, 32) & 1) != 0) {
            ++scaleCols;
        }
        SwigluGroupQuant::CopyOut<uint8_t, PaddingMode::Compact>(
            scale1, scale1Gm_[rowStart * tiling_->scale1RowBytes + colStart / 32], rows, scaleCols,
            tiling_->scale1RowBytes - scaleCols);
        scale1Que_.FreeTensor(scale1);

        LocalTensor<T1> y2 = y2Que_.template AllocTensor<T1>();
        const int64_t route2Rows = firstRoute2Rows < 0 ? rows : firstRoute2Rows;
        const bool selectiveScaleWrite = firstRoute2Rows >= 0 && route2Rows <= 32;
        QuantizeRoute2Dispatch(activation, y2, scale2, axis2Max, weight, route2Rows, firstSecondSlot);
        if (secondScale2Pair >= 0) {
            scale2Que_.EnQue(scale2);
            scale2 = scale2Que_.template DeQue<uint8_t>();
            CopyOutScale2(scale2, scale2Pair, colStart, cols, selectiveScaleWrite, firstSecondSlot);
            scale2Que_.FreeTensor(scale2);
            scale2 = scale2Que_.template AllocTensor<uint8_t>();
            const int64_t activationStride = SwigluGroupQuant::RoundUp<T0>(tiling_->tileCols);
            const int64_t yStride = SwigluGroupQuant::RoundUp<T1>(tiling_->tileCols);
            const uint32_t weightBytes = tiling_->weightType == 2 ? sizeof(float) : sizeof(uint16_t);
            LocalTensor<uint8_t> secondWeight = hasWeight_ ? weight[route2Rows * weightBytes] : weight;
            QuantizeRoute2Dispatch(activation[route2Rows * activationStride], y2[route2Rows * yStride], scale2,
                                   axis2Max[activationStride], secondWeight, rows - route2Rows, false);
        }
        activationQue_.FreeTensor(activation);
        if (hasWeight_) {
            weightQue_.FreeTensor(weight);
        }
        y2Que_.EnQue(y2);
        scale2Que_.EnQue(scale2);
        if constexpr (outputOrigin) {
            pendingRoute2_ = true;
            pendingRowStart_ = rowStart;
            pendingColStart_ = colStart;
            pendingRows_ = rows;
            pendingCols_ = cols;
            pendingScale2Pair_ = secondScale2Pair >= 0 ? secondScale2Pair : scale2Pair;
            pendingScale2SlotOnly_ = secondScale2Pair >= 0 || selectiveScaleWrite;
            pendingScale2SecondSlot_ = secondScale2Pair >= 0 ? false : firstSecondSlot;
        } else {
            y2 = y2Que_.template DeQue<T1>();
            CopyOutStridedRows(y2, y2Gm_[rowStart * tiling_->h + colStart], rows, cols, tiling_->tileCols,
                               tiling_->h);
            y2Que_.FreeTensor(y2);
            scale2 = scale2Que_.template DeQue<uint8_t>();
            SwigluGroupQuant::CopyOut(scale2, scale2Gm_[scale2Pair * tiling_->h * 2 + colStart * 2], 1, cols * 2,
                                      (tiling_->h - cols) * 2);
            scale2Que_.FreeTensor(scale2);
        }
    }

    __aicore__ inline void ProcessTileFromU(int64_t rowStart, int64_t colStart, int64_t rows, int64_t cols,
                                             int64_t scale2Pair, int64_t firstRoute2Rows,
                                             bool firstSecondSlot, int64_t secondScale2Pair)
    {
        LocalTensor<T0> a = aQue_.template DeQue<T0>();
        LocalTensor<T0> b = bQue_.template DeQue<T0>();
        LocalTensor<uint8_t> weight;
        if (hasWeight_) {
            const uint32_t weightBytes = tiling_->weightType == 2 ? sizeof(float) : sizeof(uint16_t);
            weight = weightQue_.template AllocTensor<uint8_t>();
            SwigluGroupQuant::CopyIn(weightGm_[rowStart * weightBytes], weight, 1, rows * weightBytes);
            weightQue_.EnQue(weight);
            weight = weightQue_.template DeQue<uint8_t>();
        }

        LocalTensor<float> quantInput = uBuf_.template Get<float>();
        LocalTensor<float> invScale1 = invScale1Buf_.template Get<float>();
        LocalTensor<float> axis2Max = axis2MaxBuf_.template Get<float>();
        LocalTensor<T1> y1 = y1Que_.template AllocTensor<T1>();
        LocalTensor<T1> y2 = y2Que_.template AllocTensor<T1>();
        LocalTensor<uint8_t> scale1 = scale1Que_.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> scale2 = scale2Que_.template AllocTensor<uint8_t>();

        PrepareUDispatch(quantInput, scale1, invScale1, a, b, weight, rows, cols);
        aQue_.FreeTensor(a);
        bQue_.FreeTensor(b);
        QuantizeRoute1AndCollectAxis2Max<float, T1, float, false>(
            y1, quantInput, invScale1, axis2Max, weight.template ReinterpretCast<float>(), rows, tiling_->tileCols,
            secondScale2Pair >= 0 ? firstRoute2Rows : (rows < 32 ? rows : 32));
        y1Que_.EnQue(y1);
        scale1Que_.EnQue(scale1);
        y1 = y1Que_.template DeQue<T1>();
        CopyOutStridedRows(y1, y1Gm_[rowStart * tiling_->h + colStart], rows, cols, tiling_->tileCols, tiling_->h);
        y1Que_.FreeTensor(y1);
        scale1 = scale1Que_.template DeQue<uint8_t>();
        int64_t scaleCols = SwigluGroupQuant::CeilDiv(cols, 32);
        if (colStart + cols == tiling_->h && (SwigluGroupQuant::CeilDiv(tiling_->h, 32) & 1) != 0) {
            ++scaleCols;
        }
        SwigluGroupQuant::CopyOut<uint8_t, PaddingMode::Compact>(
            scale1, scale1Gm_[rowStart * tiling_->scale1RowBytes + colStart / 32], rows, scaleCols,
            tiling_->scale1RowBytes - scaleCols);
        scale1Que_.FreeTensor(scale1);

        PrepareScale2FromMaxAndQuantize<float, T1, float, false>(
            quantInput, y2, scale2, axis2Max, weight.template ReinterpretCast<float>(),
            firstRoute2Rows < 0 ? rows : firstRoute2Rows, tiling_->tileCols, firstSecondSlot);
        const int64_t route2Rows = firstRoute2Rows < 0 ? rows : firstRoute2Rows;
        const bool selectiveScaleWrite = firstRoute2Rows >= 0 && route2Rows <= 32;
        if (secondScale2Pair >= 0) {
            scale2Que_.EnQue(scale2);
            scale2 = scale2Que_.template DeQue<uint8_t>();
            CopyOutScale2(scale2, scale2Pair, colStart, cols, selectiveScaleWrite, firstSecondSlot);
            scale2Que_.FreeTensor(scale2);
            scale2 = scale2Que_.template AllocTensor<uint8_t>();
            const int64_t activationStride = SwigluGroupQuant::RoundUp<float>(tiling_->tileCols);
            const int64_t yStride = SwigluGroupQuant::RoundUp<T1>(tiling_->tileCols);
            PrepareScale2FromMaxAndQuantize<float, T1, float, false>(
                quantInput[route2Rows * activationStride], y2[route2Rows * yStride], scale2,
                axis2Max[activationStride], weight.template ReinterpretCast<float>(), rows - route2Rows,
                tiling_->tileCols, false);
        }
        if (hasWeight_) {
            weightQue_.FreeTensor(weight);
        }
        y2Que_.EnQue(y2);
        scale2Que_.EnQue(scale2);
        y2 = y2Que_.template DeQue<T1>();
        CopyOutStridedRows(y2, y2Gm_[rowStart * tiling_->h + colStart], rows, cols, tiling_->tileCols, tiling_->h);
        y2Que_.FreeTensor(y2);
        scale2 = scale2Que_.template DeQue<uint8_t>();
        const int64_t outputScale2Pair = secondScale2Pair >= 0 ? secondScale2Pair : scale2Pair;
        CopyOutScale2(scale2, outputScale2Pair, colStart, cols,
                      secondScale2Pair >= 0 || selectiveScaleWrite,
                      secondScale2Pair >= 0 ? false : firstSecondSlot);
        scale2Que_.FreeTensor(scale2);
    }

    __aicore__ inline void DrainPendingRoute2()
    {
        if (!pendingRoute2_) {
            return;
        }
        LocalTensor<T1> y2 = y2Que_.template DeQue<T1>();
        CopyOutStridedRows(y2, y2Gm_[pendingRowStart_ * tiling_->h + pendingColStart_], pendingRows_, pendingCols_,
                           tiling_->tileCols, tiling_->h);
        y2Que_.FreeTensor(y2);
        LocalTensor<uint8_t> scale2 = scale2Que_.template DeQue<uint8_t>();
        CopyOutScale2(scale2, pendingScale2Pair_, pendingColStart_, pendingCols_,
                      pendingScale2SlotOnly_, pendingScale2SecondSlot_);
        scale2Que_.FreeTensor(scale2);
        pendingRoute2_ = false;
    }

    const SwigluGroupQuantWithDualAxisTilingData* tiling_ = nullptr;
    TPipe* pipe_ = nullptr;
    GlobalTensor<T0> xGm_;
    __aicore__ inline void PrepareUDispatch(
        const LocalTensor<float>& u, const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
        const LocalTensor<T0>& a, const LocalTensor<T0>& b, const LocalTensor<uint8_t>& weight, uint16_t rows,
        uint32_t cols)
    {
        if (hasClamp_) {
            if (hasWeight_) {
                PrepareU<true, true>(u, scale, invScale, a, b, weight, rows, cols);
            } else {
                PrepareU<true, false>(u, scale, invScale, a, b, weight, rows, cols);
            }
        } else if (hasWeight_) {
            PrepareU<false, true>(u, scale, invScale, a, b, weight, rows, cols);
        } else {
            PrepareU<false, false>(u, scale, invScale, a, b, weight, rows, cols);
        }
    }

    template <bool hasClamp, bool hasWeight>
    __aicore__ inline void PrepareU(
        const LocalTensor<float>& u, const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
        const LocalTensor<T0>& a, const LocalTensor<T0>& b, const LocalTensor<uint8_t>& weight, uint16_t rows,
        uint32_t cols)
    {
        if constexpr (!hasWeight) {
            PrepareUAndScale1<T0, T1, float, hasClamp, false, true, false, true>(
                u, scale, invScale, a, b, weight.template ReinterpretCast<float>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols);
        } else if (tiling_->weightType == 0) {
            PrepareUAndScale1<T0, T1, half, hasClamp, true, true, false, true>(
                u, scale, invScale, a, b, weight.template ReinterpretCast<half>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols);
        } else if (tiling_->weightType == 1) {
            PrepareUAndScale1<T0, T1, bfloat16_t, hasClamp, true, true, false, true>(
                u, scale, invScale, a, b, weight.template ReinterpretCast<bfloat16_t>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols);
        } else {
            PrepareUAndScale1<T0, T1, float, hasClamp, true, true, false, true>(
                u, scale, invScale, a, b, weight.template ReinterpretCast<float>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols);
        }
    }

    __aicore__ inline void PrepareActivationDispatch(
        const LocalTensor<T0>& activation, const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
        const LocalTensor<T0>& a, const LocalTensor<T0>& b, const LocalTensor<uint8_t>& weight, uint16_t rows,
        uint32_t cols)
    {
        if (hasClamp_) {
            if (hasWeight_) {
                PrepareActivation<true, true>(activation, scale, invScale, a, b, weight, rows, cols);
            } else {
                PrepareActivation<true, false>(activation, scale, invScale, a, b, weight, rows, cols);
            }
        } else if (hasWeight_) {
            PrepareActivation<false, true>(activation, scale, invScale, a, b, weight, rows, cols);
        } else {
            PrepareActivation<false, false>(activation, scale, invScale, a, b, weight, rows, cols);
        }
    }

    __aicore__ inline void PrepareQuantInputDispatch(
        const LocalTensor<T0>& quantInput, const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
        const LocalTensor<T0>& a, const LocalTensor<T0>& b, const LocalTensor<uint8_t>& weight, uint16_t rows,
        uint32_t cols)
    {
        if (hasClamp_) {
            if (hasWeight_) {
                PrepareQuantInput<true, true>(quantInput, scale, invScale, a, b, weight, rows, cols);
            } else {
                PrepareQuantInput<true, false>(quantInput, scale, invScale, a, b, weight, rows, cols);
            }
        } else if (hasWeight_) {
            PrepareQuantInput<false, true>(quantInput, scale, invScale, a, b, weight, rows, cols);
        } else {
            PrepareQuantInput<false, false>(quantInput, scale, invScale, a, b, weight, rows, cols);
        }
    }

    template <bool hasClamp, bool hasWeight>
    __aicore__ inline void PrepareQuantInput(
        const LocalTensor<T0>& quantInput, const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
        const LocalTensor<T0>& a, const LocalTensor<T0>& b, const LocalTensor<uint8_t>& weight, uint16_t rows,
        uint32_t cols)
    {
        if constexpr (!hasWeight) {
            PrepareActivationAndScale1<T0, T1, float, hasClamp, false, true>(
                quantInput, scale, invScale, a, b, weight.template ReinterpretCast<float>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols);
        } else if (tiling_->weightType == 0) {
            PrepareActivationAndScale1<T0, T1, half, hasClamp, true, true>(
                quantInput, scale, invScale, a, b, weight.template ReinterpretCast<half>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols);
        } else if (tiling_->weightType == 1) {
            PrepareActivationAndScale1<T0, T1, bfloat16_t, hasClamp, true, true>(
                quantInput, scale, invScale, a, b, weight.template ReinterpretCast<bfloat16_t>(),
                tiling_->clampLimit, tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols);
        } else {
            PrepareActivationAndScale1<T0, T1, float, hasClamp, true, true>(
                quantInput, scale, invScale, a, b, weight.template ReinterpretCast<float>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols);
        }
    }

    template <bool hasClamp, bool hasWeight>
    __aicore__ inline void PrepareActivation(
        const LocalTensor<T0>& activation, const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
        const LocalTensor<T0>& a, const LocalTensor<T0>& b, const LocalTensor<uint8_t>& weight, uint16_t rows,
        uint32_t cols)
    {
        if constexpr (!hasWeight) {
            PrepareActivationAndScale1<T0, T1, float, hasClamp, false>(
                activation, scale, invScale, a, b, weight.template ReinterpretCast<float>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols);
        } else if (tiling_->weightType == 0) {
            PrepareActivationAndScale1<T0, T1, half, hasClamp, true>(
                activation, scale, invScale, a, b, weight.template ReinterpretCast<half>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols);
        } else if (tiling_->weightType == 1) {
            PrepareActivationAndScale1<T0, T1, bfloat16_t, hasClamp, true>(
                activation, scale, invScale, a, b, weight.template ReinterpretCast<bfloat16_t>(),
                tiling_->clampLimit, tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols);
        } else {
            PrepareActivationAndScale1<T0, T1, float, hasClamp, true>(
                activation, scale, invScale, a, b, weight.template ReinterpretCast<float>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols);
        }
    }

    __aicore__ inline void QuantizeRoute1Dispatch(
        const LocalTensor<T1>& y, const LocalTensor<T0>& activation, const LocalTensor<float>& invScale,
        const LocalTensor<float>& axis2Max, const LocalTensor<uint8_t>& weight, uint16_t rows,
        uint16_t firstRoute2Rows)
    {
        if (!hasWeight_) {
            QuantizeRoute1AndCollectAxis2Max<T0, T1, float, false>(
                y, activation, invScale, axis2Max, weight.template ReinterpretCast<float>(), rows,
                tiling_->tileCols, firstRoute2Rows);
        } else if (tiling_->weightType == 0) {
            QuantizeRoute1AndCollectAxis2Max<T0, T1, half, true>(
                y, activation, invScale, axis2Max, weight.template ReinterpretCast<half>(), rows,
                tiling_->tileCols, firstRoute2Rows);
        } else if (tiling_->weightType == 1) {
            QuantizeRoute1AndCollectAxis2Max<T0, T1, bfloat16_t, true>(
                y, activation, invScale, axis2Max, weight.template ReinterpretCast<bfloat16_t>(), rows,
                tiling_->tileCols, firstRoute2Rows);
        } else {
            QuantizeRoute1AndCollectAxis2Max<T0, T1, float, true>(
                y, activation, invScale, axis2Max, weight.template ReinterpretCast<float>(), rows,
                tiling_->tileCols, firstRoute2Rows);
        }
    }

    __aicore__ inline void MaterializeRoute2InputDispatch(
        const LocalTensor<T0>& activation, const LocalTensor<uint8_t>& weight, uint16_t rows)
    {
        if (!hasWeight_) {
            return;
        }
        if (tiling_->weightType == 0) {
            MaterializeRoute2Input<T0, T0, half, true>(
                activation, activation, weight.template ReinterpretCast<half>(), rows, tiling_->tileCols);
        } else if (tiling_->weightType == 1) {
            MaterializeRoute2Input<T0, T0, bfloat16_t, true>(
                activation, activation, weight.template ReinterpretCast<bfloat16_t>(), rows, tiling_->tileCols);
        } else {
            MaterializeRoute2Input<T0, T0, float, true>(
                activation, activation, weight.template ReinterpretCast<float>(), rows, tiling_->tileCols);
        }
    }

    __aicore__ inline void QuantizeRoute2Dispatch(
        const LocalTensor<T0>& activation, const LocalTensor<T1>& y, const LocalTensor<uint8_t>& scale,
        const LocalTensor<float>& axis2Max, const LocalTensor<uint8_t>& weight, uint16_t rows,
        bool secondSlot = false)
    {
        if (!hasWeight_) {
            PrepareScale2FromMaxAndQuantize<T0, T1, float, false>(
                activation, y, scale, axis2Max, weight.template ReinterpretCast<float>(), rows, tiling_->tileCols,
                secondSlot);
        } else if (tiling_->weightType == 0) {
            PrepareScale2FromMaxAndQuantize<T0, T1, half, true>(
                activation, y, scale, axis2Max, weight.template ReinterpretCast<half>(), rows, tiling_->tileCols,
                secondSlot);
        } else if (tiling_->weightType == 1) {
            PrepareScale2FromMaxAndQuantize<T0, T1, bfloat16_t, true>(
                activation, y, scale, axis2Max, weight.template ReinterpretCast<bfloat16_t>(), rows,
                tiling_->tileCols, secondSlot);
        } else {
            PrepareScale2FromMaxAndQuantize<T0, T1, float, true>(
                activation, y, scale, axis2Max, weight.template ReinterpretCast<float>(), rows, tiling_->tileCols,
                secondSlot);
        }
    }

    GlobalTensor<uint8_t> weightGm_;
    GlobalTensor<int64_t> groupGm_;
    GlobalTensor<T1> y1Gm_;
    GlobalTensor<uint8_t> scale1Gm_;
    GlobalTensor<T1> y2Gm_;
    GlobalTensor<uint8_t> scale2Gm_;
    GlobalTensor<int16_t> scale2PairGm_;
    GlobalTensor<T0> yOriginGm_;
    TQue<QuePosition::VECIN, 2> aQue_;
    TQue<QuePosition::VECIN, 2> bQue_;
    TQue<QuePosition::VECIN, 1> weightQue_;
    TQue<QuePosition::VECOUT, 1> y1Que_;
    TQue<QuePosition::VECOUT, 1> y2Que_;
    TQue<QuePosition::VECOUT, 1> scale1Que_;
    TQue<QuePosition::VECOUT, 1> scale2Que_;
    TQue<QuePosition::VECOUT, 1> activationQue_;
    TBuf<QuePosition::VECCALC> uBuf_;
    TBuf<QuePosition::VECCALC> invScale1Buf_;
    TBuf<QuePosition::VECCALC> axis2MaxBuf_;
    bool hasWeight_ = false;
    bool hasGroup_ = false;
    bool hasClamp_ = false;
    bool groupsAligned32_ = false;
    bool pendingRoute2_ = false;
    int64_t pendingRowStart_ = 0;
    int64_t pendingColStart_ = 0;
    int64_t pendingRows_ = 0;
    int64_t pendingCols_ = 0;
    int64_t pendingScale2Pair_ = 0;
    bool pendingScale2SlotOnly_ = false;
    bool pendingScale2SecondSlot_ = false;
};
} // namespace SwigluGroupQuantWithDualAxisKernel

#endif
