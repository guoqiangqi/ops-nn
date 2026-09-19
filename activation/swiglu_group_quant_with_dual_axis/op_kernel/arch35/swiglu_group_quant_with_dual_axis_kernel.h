/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_group_quant_with_dual_axis_kernel.h
 * \brief Kernel scheduling and tile processing for the dual-axis ClippedSwiGLU MX quant.
 */

#ifndef OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_KERNEL_H
#define OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_KERNEL_H

#include "swiglu_group_quant_with_dual_axis_common.h"
#include "swiglu_group_quant_with_dual_axis_axis2.h"
#include "swiglu_group_quant_with_dual_axis_prepare.h"

namespace SwigluGroupQuantWithDualAxisKernel {
using namespace AscendC;
using namespace SwigluGroupQuantWithAttrs;
constexpr int64_t kDualAxisRows = 64;

__simd_vf__ inline void SaveScaleHalfVf(__ubuf__ uint8_t* dst, __ubuf__ uint8_t* src)
{
    AscendC::Reg::RegTensor<uint8_t> value;
    auto mask = AscendC::Reg::CreateMask<uint8_t, AscendC::Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < 2; ++i) {
        AscendC::Reg::LoadAlign(value, src + i * 256);
        AscendC::Reg::StoreAlign(dst + i * 256, value, mask);
    }
}
__simd_vf__ inline void MergeScaleHalvesVf(__ubuf__ uint32_t* saved, __ubuf__ uint32_t* current,
                                          __ubuf__ uint32_t* out, uint16_t rows)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> a, b, ae, ao, be, bo, even, odd, discard, lo, hi;
    auto mask = CreateMask<uint32_t, MaskPattern::ALL>();
    // Each 256-byte input holds 32 rows of 8-byte scales. Zip pairs of words
    // into 32 contiguous 16-byte output rows. Only rows*16 bytes leave UB.
    for (uint16_t chunk = 0; chunk < 2; ++chunk) {
        LoadAlign(a, saved + chunk * 64);
        LoadAlign(b, current + chunk * 64);
        DeInterleave(ae, ao, a, a);
        DeInterleave(be, bo, b, b);
        Interleave(even, discard, ae, be);
        Interleave(odd, discard, ao, bo);
        Interleave(lo, hi, even, odd);
        StoreAlign(out + chunk * 128, lo, mask);
        StoreAlign(out + chunk * 128 + 64, hi, mask);
    }
}


template<uint16_t C>
__simd_vf__ inline void MergeWideScalesVf(__ubuf__ uint32_t* src, __ubuf__ uint32_t* out)
{
    using namespace AscendC::Reg;
    RegTensor<uint32_t> lane, tile, row, half, index, shifted, value, maskTile, maskHalf;
    auto mask = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<int32_t> signedLane;
    Arange(signedLane, 0);
    lane = (RegTensor<uint32_t>&)signedLane;
    Duplicate(maskTile, uint32_t(2 * C - 2), mask);
    Duplicate(maskHalf, uint32_t(1), mask);
    And(tile, lane, maskTile, mask);
    ShiftLefts(tile, tile, int16_t(6), mask);
    ShiftRights(row, lane, int16_t(C == 4 ? 3 : 4), mask);
    ShiftLefts(row, row, int16_t(1), mask);
    And(half, lane, maskHalf, mask);
    Add(index, tile, row, mask);
    Add(index, index, half, mask);
    for (uint16_t i = 0; i < 2 * C; ++i) {
        Adds(shifted, index, uint32_t(i * (64 / C)), mask);
        Gather(value, src, shifted, mask);
        StoreAlign(out + i * 64, value, mask);
    }
}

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
        mergeScale1_ = !hasGroup_ && !hasWeight_ && tiling_->h == 512 &&
                       tiling_->t >= 10240 && tiling_->batchRows == tiling_->t;
        mergeWideScale1_ = outputOrigin && !hasGroup_ && !hasWeight_ && (tiling_->h == 1024 || tiling_->h == 2048) &&
                           tiling_->t >= 40960 && tiling_->batchRows == tiling_->t;
        if (mergeScale1_) pipe_->InitBuffer(scaleMergeQue_, 1, 1536);
        if (mergeWideScale1_) pipe_->InitBuffer(scaleMergeQue_, 1, tiling_->h * 4);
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
        if (hasGroup_) {
            const int64_t colTiles = SwigluGroupQuant::CeilDiv(tiling_->h, tiling_->tileCols);
            const int64_t groupColLanes = tiling_->groupCount * colTiles;
            if (!hasWeight_ && tiling_->h <= 3072 && groupColLanes >= cores) {
                if (tiling_->groupCount >= cores) {
                    ProcessGroupOwnedAllCols(core, cores, colTiles);
                } else {
                    ProcessGroupOwnedTasks(core, cores, colTiles);
                }
                return;
            }
            SanitizeGroupsAndClearScale2Padding(core, cores);
            if (groupsAligned32_) {
                ProcessAlignedGroups(core, cores);
            } else {
                ProcessPackedGroups(core, cores);
            }
            return;
        }
        if (mergeWideScale1_) {
            ProcessWideScaleTasks(core, cores);
            return;
        }
        if (mergeScale1_) {
            ProcessMergedScaleTasks(core, cores);
            return;
        }
        const int64_t colTiles = SwigluGroupQuant::CeilDiv(tiling_->h, tiling_->tileCols);
        const int64_t rowPairs = SwigluGroupQuant::CeilDiv(tiling_->batchRows, kDualAxisRows);
        const int64_t tasksPerBatch = rowPairs * colTiles;
        const int64_t work = (tiling_->t / tiling_->batchRows) * tasksPerBatch;
        // Uniform batch boundaries permit direct global task assignment. Each
        // core visits only its own tiles, including prefetch across batches.
        if (core < work) {
            PrefetchBatchTask(core, colTiles, tasksPerBatch);
        }
        for (int64_t task = core; task < work; task += cores) {
            if (task + cores < work) {
                PrefetchBatchTask(task + cores, colTiles, tasksPerBatch);
            }
            const int64_t batch = task / tasksPerBatch;
            const int64_t batchTask = task % tasksPerBatch;
            const int64_t rowPair = batchTask / colTiles;
            const int64_t colStart = (batchTask % colTiles) * tiling_->tileCols;
            const int64_t rowStart = batch * tiling_->batchRows + rowPair * kDualAxisRows;
            const int64_t remainingRows = tiling_->batchRows - rowPair * kDualAxisRows;
            const int64_t remainingCols = tiling_->h - colStart;
            const int64_t rows = remainingRows < kDualAxisRows ? remainingRows : kDualAxisRows;
            const int64_t cols = remainingCols < tiling_->tileCols ? remainingCols : tiling_->tileCols;
            ProcessTile(rowStart, colStart, rows, cols, batch * rowPairs + rowPair);
        }
        if constexpr (outputOrigin) {
            DrainPendingRoute2();
        }
    }

private:
    __aicore__ inline void ProcessWideScaleTasks(int64_t core, int64_t cores)
    {
        const int64_t cols = tiling_->h / 256;
        const int64_t pairs = SwigluGroupQuant::CeilDiv(tiling_->t, kDualAxisRows);
        if (core < pairs) PrefetchBatchTask(core * cols, cols, pairs * cols);
        for (int64_t pair = core; pair < pairs; pair += cores) {
            const int64_t rowStart = pair * kDualAxisRows;
            const int64_t rows = tiling_->t - rowStart < kDualAxisRows ? tiling_->t - rowStart : kDualAxisRows;
            for (int64_t col = 0; col < cols; ++col) {
                if (col + 1 < cols) PrefetchBatchTask(pair * cols + col + 1, cols, pairs * cols);
                else if (pair + cores < pairs) PrefetchBatchTask((pair + cores) * cols, cols, pairs * cols);
                ProcessTile(rowStart, col * 256, rows, 256, pair);
            }
        }
        if constexpr (outputOrigin) DrainPendingRoute2();
    }

    __aicore__ inline void ProcessMergedScaleTask(int64_t task, int64_t rowPairs)
    {
        const int64_t batch = task / (rowPairs * 2);
        const int64_t rowPair = (task % (rowPairs * 2)) / 2;
        const int64_t rowOffset = rowPair * kDualAxisRows;
        const int64_t rows = tiling_->batchRows - rowOffset < kDualAxisRows ?
                             tiling_->batchRows - rowOffset : kDualAxisRows;
        ProcessTile(batch * tiling_->batchRows + rowOffset, (task % 2) * 256, rows, 256,
                    batch * rowPairs + rowPair);
    }
    __aicore__ inline void ProcessMergedScaleTasks(int64_t core, int64_t cores)
    {
        const int64_t rowPairs = SwigluGroupQuant::CeilDiv(tiling_->batchRows, kDualAxisRows);
        const int64_t pairs = (tiling_->t / tiling_->batchRows) * rowPairs;
        if (core < pairs) PrefetchBatchTask(core * 2, 2, rowPairs * 2);
        for (int64_t pair = core; pair < pairs; pair += cores) {
            PrefetchBatchTask(pair * 2 + 1, 2, rowPairs * 2);
            ProcessMergedScaleTask(pair * 2, rowPairs);
            if (pair + cores < pairs) PrefetchBatchTask((pair + cores) * 2, 2, rowPairs * 2);
            ProcessMergedScaleTask(pair * 2 + 1, rowPairs);
        }
        if constexpr (outputOrigin) DrainPendingRoute2();
    }
    __aicore__ inline void WriteScale1(const LocalTensor<uint8_t>& scale, int64_t rowStart,
                                      int64_t colStart, int64_t rows, int64_t scaleCols)
    {
        if (mergeWideScale1_) {
            const int64_t planeBytes = tiling_->h * 2;
            if (colStart == 0) mergedScale_ = scaleMergeQue_.template AllocTensor<uint8_t>();
            AscendC::VF_CALL<SaveScaleHalfVf>((__ubuf__ uint8_t*)mergedScale_[colStart * 2].GetPhyAddr(),
                                           (__ubuf__ uint8_t*)scale.GetPhyAddr());
            if (colStart + 256 == tiling_->h) {
                if (tiling_->h == 1024) {
                    AscendC::VF_CALL<MergeWideScalesVf<4>>((__ubuf__ uint32_t*)mergedScale_.GetPhyAddr(),
                        (__ubuf__ uint32_t*)mergedScale_[planeBytes].GetPhyAddr());
                } else {
                    AscendC::VF_CALL<MergeWideScalesVf<8>>((__ubuf__ uint32_t*)mergedScale_.GetPhyAddr(),
                        (__ubuf__ uint32_t*)mergedScale_[planeBytes].GetPhyAddr());
                }
                scaleMergeQue_.EnQue(mergedScale_);
                auto merged = scaleMergeQue_.template DeQue<uint8_t>();
                SwigluGroupQuant::CopyOut(merged[planeBytes], scale1Gm_[rowStart * tiling_->scale1RowBytes],
                                        1, rows * tiling_->scale1RowBytes);
                scaleMergeQue_.FreeTensor(merged);
            }
            return;
        }
        if (!mergeScale1_) {
            SwigluGroupQuant::CopyOut<uint8_t, PaddingMode::Compact>(
                scale, scale1Gm_[rowStart * tiling_->scale1RowBytes + colStart / 32], rows, scaleCols,
                tiling_->scale1RowBytes - scaleCols);
            return;
        }
        if (colStart == 0) {
            mergedScale_ = scaleMergeQue_.template AllocTensor<uint8_t>();
            AscendC::VF_CALL<SaveScaleHalfVf>((__ubuf__ uint8_t*)mergedScale_.GetPhyAddr(),
                                           (__ubuf__ uint8_t*)scale.GetPhyAddr());
        } else {
            AscendC::VF_CALL<MergeScaleHalvesVf>((__ubuf__ uint32_t*)mergedScale_.GetPhyAddr(),
                (__ubuf__ uint32_t*)scale.GetPhyAddr(),
                (__ubuf__ uint32_t*)(mergedScale_[512].GetPhyAddr()), rows);
            scaleMergeQue_.EnQue(mergedScale_);
            auto merged = scaleMergeQue_.template DeQue<uint8_t>();
            SwigluGroupQuant::CopyOut(merged[512], scale1Gm_[rowStart * 16], 1, rows * 16);
            scaleMergeQue_.FreeTensor(merged);
        }
    }
    bool mergeScale1_ = false;
    bool mergeWideScale1_ = false;
    TQue<QuePosition::VECOUT, 1> scaleMergeQue_;
    LocalTensor<uint8_t> mergedScale_;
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
                         SwigluGroupQuant::CeilDiv(cols, 128L) * 128);
        CopyInPaddedRows(xGm_[rowStart * inputRowStride + tiling_->h + colStart], b, inputRowStride, rows, cols,
                         SwigluGroupQuant::CeilDiv(cols, 128L) * 128);
        aQue_.EnQue(a);
        bQue_.EnQue(b);
    }

    __aicore__ inline void ClearOwnedScale2Padding(int64_t rowBegin, int64_t rowEnd,
                                                    int64_t colStart, int64_t cols)
    {
        if (rowBegin >= rowEnd) {
            return;
        }
        LocalTensor<uint8_t> zero = scale2Que_.template AllocTensor<uint8_t>();
        Duplicate<uint8_t>(zero, static_cast<uint8_t>(0), 2 * tiling_->tileCols);
        scale2Que_.EnQue(zero);
        zero = scale2Que_.template DeQue<uint8_t>();
        for (int64_t row = rowBegin; row < rowEnd; ++row) {
            SwigluGroupQuant::CopyOut(zero, scale2Gm_[row * tiling_->h * 2 + colStart * 2], 1, cols * 2);
        }
        scale2Que_.FreeTensor(zero);
    }

    __aicore__ inline void ProcessGroupOwnedTasks(int64_t core, int64_t cores, int64_t colTiles)
    {
        const int64_t lanes = tiling_->groupCount * colTiles;
        for (int64_t lane = core; lane < lanes; lane += cores) {
            const int64_t group = lane / colTiles;
            const int64_t colStart = (lane % colTiles) * tiling_->tileCols;
            const int64_t cols = tiling_->h - colStart < tiling_->tileCols ?
                                     tiling_->h - colStart : tiling_->tileCols;
            const int64_t groupStart = group == 0 ? 0 : GroupEndpoint(group - 1);
            const int64_t groupEnd = GroupEndpoint(group);
            const int64_t groupRows = groupEnd > groupStart ? groupEnd - groupStart : 0;
            const int64_t pairCount = SwigluGroupQuant::CeilDiv(groupRows, kDualAxisRows);
            const int64_t pairBase = groupStart / kDualAxisRows + group;

            if (pairCount > 0) {
                const int64_t firstRows = groupRows < kDualAxisRows ? groupRows : kDualAxisRows;
                PrefetchTile(groupStart, colStart, firstRows, cols);
            }
            for (int64_t pair = 0; pair < pairCount; ++pair) {
                const int64_t rowStart = groupStart + pair * kDualAxisRows;
                const int64_t rows = groupEnd - rowStart < kDualAxisRows ?
                                         groupEnd - rowStart : kDualAxisRows;
                if (pair + 1 < pairCount) {
                    const int64_t nextRowStart = rowStart + kDualAxisRows;
                    const int64_t nextRows = groupEnd - nextRowStart < kDualAxisRows ?
                                                 groupEnd - nextRowStart : kDualAxisRows;
                    PrefetchTile(nextRowStart, colStart, nextRows, cols);
                }
                ProcessTile(rowStart, colStart, rows, cols, pairBase + pair);
            }
            if constexpr (outputOrigin) {
                DrainPendingRoute2();
            }

            // The public grouped scale shape reserves sparse padding rows between
            // groups.  The group/column owner writes only those rows instead of
            // clearing the complete scale2 output and synchronizing all cores.
            const int64_t usedPairEnd = pairBase + pairCount;
            const int64_t nextPairBase = groupEnd / kDualAxisRows + group + 1;
            ClearOwnedScale2Padding(usedPairEnd, nextPairBase, colStart, cols);
        }
        if constexpr (outputOrigin) {
            DrainPendingRoute2();
        }
    }

    __aicore__ inline void ProcessGroupOwnedAllCols(int64_t core, int64_t cores, int64_t colTiles)
    {
        for (int64_t group = core; group < tiling_->groupCount; group += cores) {
            const int64_t groupStart = group == 0 ? 0 : GroupEndpoint(group - 1);
            const int64_t groupEnd = GroupEndpoint(group);
            const int64_t groupRows = groupEnd > groupStart ? groupEnd - groupStart : 0;
            const int64_t pairCount = SwigluGroupQuant::CeilDiv(groupRows, kDualAxisRows);
            const int64_t pairBase = groupStart / kDualAxisRows + group;
            for (int64_t colTile = 0; colTile < colTiles; ++colTile) {
                const int64_t colStart = colTile * tiling_->tileCols;
                const int64_t cols = tiling_->h - colStart < tiling_->tileCols ?
                                         tiling_->h - colStart : tiling_->tileCols;
                if (pairCount > 0) {
                    const int64_t firstRows = groupRows < kDualAxisRows ? groupRows : kDualAxisRows;
                    PrefetchTile(groupStart, colStart, firstRows, cols);
                }
                for (int64_t pair = 0; pair < pairCount; ++pair) {
                    const int64_t rowStart = groupStart + pair * kDualAxisRows;
                    const int64_t rows = groupEnd - rowStart < kDualAxisRows ?
                                             groupEnd - rowStart : kDualAxisRows;
                    if (pair + 1 < pairCount) {
                        const int64_t nextRowStart = rowStart + kDualAxisRows;
                        const int64_t nextRows = groupEnd - nextRowStart < kDualAxisRows ?
                                                     groupEnd - nextRowStart : kDualAxisRows;
                        PrefetchTile(nextRowStart, colStart, nextRows, cols);
                    }
                    ProcessTile(rowStart, colStart, rows, cols, pairBase + pair);
                }
                if constexpr (outputOrigin) {
                    DrainPendingRoute2();
                }
                const int64_t usedPairEnd = pairBase + pairCount;
                const int64_t nextPairBase = groupEnd / kDualAxisRows + group + 1;
                ClearOwnedScale2Padding(usedPairEnd, nextPairBase, colStart, cols);
            }
        }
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

    __aicore__ inline void PrefetchBatchTask(int64_t task, int64_t colTiles, int64_t tasksPerBatch)
    {
        const int64_t batch = task / tasksPerBatch;
        PrefetchTask(task % tasksPerBatch, colTiles, batch * tiling_->batchRows, tiling_->batchRows);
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
        // Drain the previous tile before changing its local row stride.
        if constexpr (outputOrigin) {
            DrainPendingRoute2();
        }
        // Keep task ownership unchanged, but pack a 128-column tail in UB.
        // This makes its scale preparation use the full-tile batch path.
        activeCols_ = SwigluGroupQuant::CeilDiv(cols, 128L) * 128;
        if constexpr (!outputOrigin) {
            ProcessTileFromU(rowStart, colStart, rows, cols, scale2Pair, firstRoute2Rows,
                             firstSecondSlot, secondScale2Pair);
            return;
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

        PrepareDispatch<PrepareTarget::kActivation>(activation, scale1, invScale1, a, b, weight, rows, cols);
        aQue_.FreeTensor(a);
        bQue_.FreeTensor(b);
        activationQue_.EnQue(activation);
        activation = activationQue_.template DeQue<T0>();
        if constexpr (outputOrigin) {
            CopyOutStridedRows(activation, yOriginGm_[rowStart * tiling_->h + colStart], rows, cols,
                               activeCols_, tiling_->h);
        }
        LocalTensor<T1> y1 = y1Que_.template AllocTensor<T1>();
        const uint16_t route2SplitRows = secondScale2Pair >= 0 ? firstRoute2Rows : (rows < 32 ? rows : 32);
        QuantizeRoute1Dispatch(y1, activation, invScale1, axis2Max, weight, rows, route2SplitRows);
        // Both routes reconstruct the same x-dtype weighted activation from F. Start route1's MTE3 transfers before
        // computing route2.
        y1Que_.EnQue(y1);
        scale1Que_.EnQue(scale1);
        y1 = y1Que_.template DeQue<T1>();
        CopyOutStridedRows(y1, y1Gm_[rowStart * tiling_->h + colStart], rows, cols, activeCols_, tiling_->h);
        y1Que_.FreeTensor(y1);
        scale1 = scale1Que_.template DeQue<uint8_t>();
        int64_t scaleCols = SwigluGroupQuant::CeilDiv(cols, 32);
        if (colStart + cols == tiling_->h && (SwigluGroupQuant::CeilDiv(tiling_->h, 32) & 1) != 0) {
            ++scaleCols;
        }
        WriteScale1(scale1, rowStart, colStart, rows, scaleCols);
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
            const int64_t activationStride = SwigluGroupQuant::RoundUp<T0>(activeCols_);
            const int64_t yStride = SwigluGroupQuant::RoundUp<T1>(activeCols_);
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
            CopyOutStridedRows(y2, y2Gm_[rowStart * tiling_->h + colStart], rows, cols, activeCols_,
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

        PrepareDispatch<PrepareTarget::kFp32U>(quantInput, scale1, invScale1, a, b, weight, rows, cols);
        aQue_.FreeTensor(a);
        bQue_.FreeTensor(b);
        QuantizeRoute1AndCollectAxis2Max<float, T1, float, false>(
            y1, quantInput, invScale1, axis2Max, weight.template ReinterpretCast<float>(), rows, activeCols_,
            secondScale2Pair >= 0 ? firstRoute2Rows : (rows < 32 ? rows : 32));
        y1Que_.EnQue(y1);
        scale1Que_.EnQue(scale1);
        y1 = y1Que_.template DeQue<T1>();
        CopyOutStridedRows(y1, y1Gm_[rowStart * tiling_->h + colStart], rows, cols, activeCols_, tiling_->h);
        y1Que_.FreeTensor(y1);
        scale1 = scale1Que_.template DeQue<uint8_t>();
        int64_t scaleCols = SwigluGroupQuant::CeilDiv(cols, 32);
        if (colStart + cols == tiling_->h && (SwigluGroupQuant::CeilDiv(tiling_->h, 32) & 1) != 0) {
            ++scaleCols;
        }
        WriteScale1(scale1, rowStart, colStart, rows, scaleCols);
        scale1Que_.FreeTensor(scale1);

        PrepareScale2FromMaxAndQuantize<float, T1, float, false>(
            quantInput, y2, scale2, axis2Max, weight.template ReinterpretCast<float>(),
            firstRoute2Rows < 0 ? rows : firstRoute2Rows, activeCols_, firstSecondSlot);
        const int64_t route2Rows = firstRoute2Rows < 0 ? rows : firstRoute2Rows;
        const bool selectiveScaleWrite = firstRoute2Rows >= 0 && route2Rows <= 32;
        if (secondScale2Pair >= 0) {
            scale2Que_.EnQue(scale2);
            scale2 = scale2Que_.template DeQue<uint8_t>();
            CopyOutScale2(scale2, scale2Pair, colStart, cols, selectiveScaleWrite, firstSecondSlot);
            scale2Que_.FreeTensor(scale2);
            scale2 = scale2Que_.template AllocTensor<uint8_t>();
            const int64_t activationStride = SwigluGroupQuant::RoundUp<float>(activeCols_);
            const int64_t yStride = SwigluGroupQuant::RoundUp<T1>(activeCols_);
            PrepareScale2FromMaxAndQuantize<float, T1, float, false>(
                quantInput[route2Rows * activationStride], y2[route2Rows * yStride], scale2,
                axis2Max[activationStride], weight.template ReinterpretCast<float>(), rows - route2Rows,
                activeCols_, false);
        }
        if (hasWeight_) {
            weightQue_.FreeTensor(weight);
        }
        y2Que_.EnQue(y2);
        scale2Que_.EnQue(scale2);
        y2 = y2Que_.template DeQue<T1>();
        CopyOutStridedRows(y2, y2Gm_[rowStart * tiling_->h + colStart], rows, cols, activeCols_, tiling_->h);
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
                           activeCols_, tiling_->h);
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
    // Preparing the FP32 U tile and preparing the x-dtype activation differ only
    // in their destination and in whether the FP32 U tile is kept.  Both runtime
    // switches are therefore resolved here once: hasClamp_/hasWeight_ select the
    // template arguments, and weightType selects the weight dtype.  Call sites
    // only name a target.
    enum class PrepareTarget { kFp32U, kActivation };

    template <PrepareTarget target, typename TDst>
    __aicore__ inline void PrepareDispatch(
        const LocalTensor<TDst>& dst, const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
        const LocalTensor<T0>& a, const LocalTensor<T0>& b, const LocalTensor<uint8_t>& weight, uint16_t rows,
        uint32_t cols)
    {
        if (hasClamp_) {
            if (hasWeight_) {
                Prepare<target, true, true>(dst, scale, invScale, a, b, weight, rows, cols);
            } else {
                Prepare<target, true, false>(dst, scale, invScale, a, b, weight, rows, cols);
            }
        } else if (hasWeight_) {
            Prepare<target, false, true>(dst, scale, invScale, a, b, weight, rows, cols);
        } else {
            Prepare<target, false, false>(dst, scale, invScale, a, b, weight, rows, cols);
        }
    }

    template <PrepareTarget target, bool hasClamp, bool hasWeight, typename TDst>
    __aicore__ inline void Prepare(
        const LocalTensor<TDst>& dst, const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
        const LocalTensor<T0>& a, const LocalTensor<T0>& b, const LocalTensor<uint8_t>& weight, uint16_t rows,
        uint32_t cols)
    {
        if constexpr (!hasWeight) {
            PrepareAndScale1<target, hasClamp, false, float>(dst, scale, invScale, a, b, weight, rows, cols);
        } else if (tiling_->weightType == 0) {
            PrepareAndScale1<target, hasClamp, true, half>(dst, scale, invScale, a, b, weight, rows, cols);
        } else if (tiling_->weightType == 1) {
            PrepareAndScale1<target, hasClamp, true, bfloat16_t>(dst, scale, invScale, a, b, weight, rows, cols);
        } else {
            PrepareAndScale1<target, hasClamp, true, float>(dst, scale, invScale, a, b, weight, rows, cols);
        }
    }

    template <PrepareTarget target, bool hasClamp, bool hasWeight, typename TW, typename TDst>
    __aicore__ inline void PrepareAndScale1(
        const LocalTensor<TDst>& dst, const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
        const LocalTensor<T0>& a, const LocalTensor<T0>& b, const LocalTensor<uint8_t>& weight, uint16_t rows,
        uint32_t cols)
    {
        if constexpr (target == PrepareTarget::kFp32U) {
            SwigluGroupQuantAxis1::PrepareUAndScale<T0, T1, TW, hasClamp, hasWeight, false>(
                dst, scale, invScale, a, b, weight.template ReinterpretCast<TW>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, activeCols_, cols);
        } else {
            PrepareActivationAndScale1<T0, T1, TW, hasClamp, hasWeight>(
                dst, scale, invScale, a, b, weight.template ReinterpretCast<TW>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, activeCols_, cols);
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
                activeCols_, firstRoute2Rows);
        } else if (tiling_->weightType == 0) {
            QuantizeRoute1AndCollectAxis2Max<T0, T1, half, true>(
                y, activation, invScale, axis2Max, weight.template ReinterpretCast<half>(), rows,
                activeCols_, firstRoute2Rows);
        } else if (tiling_->weightType == 1) {
            QuantizeRoute1AndCollectAxis2Max<T0, T1, bfloat16_t, true>(
                y, activation, invScale, axis2Max, weight.template ReinterpretCast<bfloat16_t>(), rows,
                activeCols_, firstRoute2Rows);
        } else {
            QuantizeRoute1AndCollectAxis2Max<T0, T1, float, true>(
                y, activation, invScale, axis2Max, weight.template ReinterpretCast<float>(), rows,
                activeCols_, firstRoute2Rows);
        }
    }

    __aicore__ inline void QuantizeRoute2Dispatch(
        const LocalTensor<T0>& activation, const LocalTensor<T1>& y, const LocalTensor<uint8_t>& scale,
        const LocalTensor<float>& axis2Max, const LocalTensor<uint8_t>& weight, uint16_t rows,
        bool secondSlot = false)
    {
        if (!hasWeight_) {
            PrepareScale2FromMaxAndQuantize<T0, T1, float, false>(
                activation, y, scale, axis2Max, weight.template ReinterpretCast<float>(), rows, activeCols_,
                secondSlot);
        } else if (tiling_->weightType == 0) {
            PrepareScale2FromMaxAndQuantize<T0, T1, half, true>(
                activation, y, scale, axis2Max, weight.template ReinterpretCast<half>(), rows, activeCols_,
                secondSlot);
        } else if (tiling_->weightType == 1) {
            PrepareScale2FromMaxAndQuantize<T0, T1, bfloat16_t, true>(
                activation, y, scale, axis2Max, weight.template ReinterpretCast<bfloat16_t>(), rows,
                activeCols_, secondSlot);
        } else {
            PrepareScale2FromMaxAndQuantize<T0, T1, float, true>(
                activation, y, scale, axis2Max, weight.template ReinterpretCast<float>(), rows, activeCols_,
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
    int64_t activeCols_ = 0;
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
