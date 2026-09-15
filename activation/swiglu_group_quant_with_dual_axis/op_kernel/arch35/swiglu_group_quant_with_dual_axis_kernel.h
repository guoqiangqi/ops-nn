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
        pipe_->InitBuffer(bQue_, outputOrigin ? 1 : 2, rows * SwigluGroupQuant::RoundUp<T0>(cols) * sizeof(T0));
        if (hasWeight_) {
            pipe_->InitBuffer(weightQue_, 1, SwigluGroupQuant::RoundUp<uint8_t>(rows * sizeof(float)));
        }
        pipe_->InitBuffer(y1Que_, 1, rows * SwigluGroupQuant::RoundUp<T1>(cols));
        pipe_->InitBuffer(y2Que_, 1, rows * SwigluGroupQuant::RoundUp<T1>(cols));
        pipe_->InitBuffer(scale1Que_, 1, SwigluGroupQuant::CeilDiv(rows * ((cols + 31) / 32 + 1), 64L) * 256);
        pipe_->InitBuffer(scale2Que_, 1, SwigluGroupQuant::RoundUp<uint8_t>(2 * cols));
        if constexpr (outputOrigin) {
            pipe_->InitBuffer(originQue_, 1, rows * SwigluGroupQuant::RoundUp<T0>(cols) * sizeof(T0));
        }
        pipe_->InitBuffer(uBuf_, rows * SwigluGroupQuant::RoundUp<float>(cols) * sizeof(float));
        pipe_->InitBuffer(invScale1Buf_, rows * SwigluGroupQuant::RoundUp<float>((cols + 7) / 8) * sizeof(float));
        pipe_->InitBuffer(axis2MaxBuf_, 2 * SwigluGroupQuant::RoundUp<float>(cols) * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (tiling_->version != 2 || GetBlockIdx() >= tiling_->usedCoreCount) {
            return;
        }
        if (!ValidateGroups()) {
            Trap();
            return;
        }
        if (GetBlockIdx() == 0) {
            ClearScale2Padding();
        }
        const int64_t core = GetBlockIdx();
        const int64_t cores = tiling_->usedCoreCount;
        const int64_t colTiles = SwigluGroupQuant::CeilDiv(tiling_->h, tiling_->tileCols);
        int64_t groupStart = 0;
        int64_t rotate = 0;
        const int64_t groups = hasGroup_ ? tiling_->groupCount : 1;
        for (int64_t group = 0; group < groups; ++group) {
            const int64_t groupEnd = hasGroup_ ? groupGm_.GetValue(group) : tiling_->t;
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
                    if constexpr (outputOrigin) {
                        PrefetchATask(nextTask, colTiles, groupStart, count);
                    } else {
                        PrefetchTask(nextTask, colTiles, groupStart, count);
                    }
                }
                const int64_t rowPair = task / colTiles;
                const int64_t colTile = task % colTiles;
                const int64_t rowStart = groupStart + rowPair * kDualAxisRows;
                const int64_t colStart = colTile * tiling_->tileCols;
                const int64_t remainingRows = count - rowPair * kDualAxisRows;
                const int64_t remainingCols = tiling_->h - colStart;
                const int64_t realRows = remainingRows < kDualAxisRows ? remainingRows : kDualAxisRows;
                const int64_t realCols = remainingCols < tiling_->tileCols ? remainingCols : tiling_->tileCols;
                ProcessTile(group, groupStart, rowPair, rowStart, colStart, realRows, realCols, hasNextTask,
                            nextTask, colTiles, count);
            }
            if (colTiles < cores) {
                rotate = (rotate + work) % cores;
            }
            groupStart = groupEnd;
        }
    }

private:
    __aicore__ inline bool ValidateGroups() const
    {
        if (!hasGroup_) {
            return tiling_->keep == tiling_->t;
        }
        int64_t previous = 0;
        for (int64_t group = 0; group < tiling_->groupCount; ++group) {
            const int64_t endpoint = groupGm_.GetValue(group);
            if (endpoint < previous || endpoint > tiling_->t) {
                return false;
            }
            previous = endpoint;
        }
        return previous == tiling_->t;
    }

    __aicore__ inline void ClearScale2Rows(int64_t rowBegin, int64_t rowEnd)
    {
        if (rowBegin >= rowEnd) {
            return;
        }
        LocalTensor<uint8_t> zero = scale2Que_.template AllocTensor<uint8_t>();
        Duplicate<uint8_t>(zero, static_cast<uint8_t>(0), 2 * tiling_->tileCols);
        scale2Que_.EnQue(zero);
        zero = scale2Que_.template DeQue<uint8_t>();
        const int64_t colTiles = SwigluGroupQuant::CeilDiv(tiling_->h, tiling_->tileCols);
        for (int64_t row = rowBegin; row < rowEnd; ++row) {
            for (int64_t tile = 0; tile < colTiles; ++tile) {
                const int64_t colStart = tile * tiling_->tileCols;
                const int64_t cols = tiling_->h - colStart < tiling_->tileCols ? tiling_->h - colStart :
                                                                                 tiling_->tileCols;
                SwigluGroupQuant::CopyOut(zero, scale2Gm_[row * tiling_->h * 2 + colStart * 2], 1, cols * 2);
            }
        }
        scale2Que_.FreeTensor(zero);
    }

    __aicore__ inline void ClearScale2Padding()
    {
        if (!hasGroup_) {
            if (tiling_->t % kDualAxisRows == 0) {
                ClearScale2Rows(tiling_->t / kDualAxisRows, tiling_->t / kDualAxisRows + 1);
            }
            return;
        }
        int64_t groupStart = 0;
        for (int64_t group = 0; group < tiling_->groupCount; ++group) {
            const int64_t groupEnd = groupGm_.GetValue(group);
            const int64_t firstRow = groupStart / kDualAxisRows + group;
            const int64_t usedRows = SwigluGroupQuant::CeilDiv(groupEnd - groupStart, kDualAxisRows);
            const int64_t nextRow = groupEnd / kDualAxisRows + group + 1;
            ClearScale2Rows(firstRow + usedRows, nextRow);
            groupStart = groupEnd;
        }
    }

    __aicore__ inline void PrefetchTask(int64_t task, int64_t colTiles, int64_t groupStart, int64_t count)
    {
        const int64_t rowOffset = (task / colTiles) * kDualAxisRows;
        const int64_t rowStart = groupStart + rowOffset;
        const int64_t colStart = (task % colTiles) * tiling_->tileCols;
        const int64_t rows = count - rowOffset < kDualAxisRows ? count - rowOffset : kDualAxisRows;
        const int64_t cols = tiling_->h - colStart < tiling_->tileCols ? tiling_->h - colStart : tiling_->tileCols;
        auto a = aQue_.template AllocTensor<T0>();
        auto b = bQue_.template AllocTensor<T0>();
        const int64_t inputRowStride = 2 * tiling_->h;
        CopyInPaddedRows(xGm_[rowStart * inputRowStride + colStart], a, inputRowStride, rows, cols, tiling_->tileCols);
        CopyInPaddedRows(xGm_[rowStart * inputRowStride + tiling_->h + colStart], b, inputRowStride, rows, cols,
                         tiling_->tileCols);
        aQue_.EnQue(a);
        bQue_.EnQue(b);
    }

    __aicore__ inline void PrefetchATask(int64_t task, int64_t colTiles, int64_t groupStart, int64_t count)
    {
        const int64_t rowOffset = (task / colTiles) * kDualAxisRows;
        const int64_t rowStart = groupStart + rowOffset;
        const int64_t colStart = (task % colTiles) * tiling_->tileCols;
        const int64_t rows = count - rowOffset < kDualAxisRows ? count - rowOffset : kDualAxisRows;
        const int64_t cols = tiling_->h - colStart < tiling_->tileCols ? tiling_->h - colStart : tiling_->tileCols;
        auto a = aQue_.template AllocTensor<T0>();
        const int64_t inputRowStride = 2 * tiling_->h;
        CopyInPaddedRows(xGm_[rowStart * inputRowStride + colStart], a, inputRowStride, rows, cols, tiling_->tileCols);
        aQue_.EnQue(a);
    }

    __aicore__ inline void PrefetchBTask(int64_t task, int64_t colTiles, int64_t groupStart, int64_t count)
    {
        const int64_t rowOffset = (task / colTiles) * kDualAxisRows;
        const int64_t rowStart = groupStart + rowOffset;
        const int64_t colStart = (task % colTiles) * tiling_->tileCols;
        const int64_t rows = count - rowOffset < kDualAxisRows ? count - rowOffset : kDualAxisRows;
        const int64_t cols = tiling_->h - colStart < tiling_->tileCols ? tiling_->h - colStart : tiling_->tileCols;
        auto b = bQue_.template AllocTensor<T0>();
        const int64_t inputRowStride = 2 * tiling_->h;
        CopyInPaddedRows(xGm_[rowStart * inputRowStride + tiling_->h + colStart], b, inputRowStride, rows, cols,
                         tiling_->tileCols);
        bQue_.EnQue(b);
    }

    __aicore__ inline void ProcessTile(int64_t group, int64_t groupStart, int64_t rowPair, int64_t rowStart,
                                       int64_t colStart, int64_t rows, int64_t cols, bool hasNextTask,
                                       int64_t nextTask, int64_t colTiles, int64_t groupRows)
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

        LocalTensor<float> u = uBuf_.template Get<float>();
        LocalTensor<float> invScale1 = invScale1Buf_.template Get<float>();
        LocalTensor<float> axis2Max = axis2MaxBuf_.template Get<float>();
        LocalTensor<T1> y1 = y1Que_.template AllocTensor<T1>();
        LocalTensor<T1> y2 = y2Que_.template AllocTensor<T1>();
        LocalTensor<uint8_t> scale1 = scale1Que_.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> scale2 = scale2Que_.template AllocTensor<uint8_t>();
        LocalTensor<T0> origin;
        if constexpr (outputOrigin) {
            origin = originQue_.template AllocTensor<T0>();
        }

        if (hasClamp_) {
            if (hasWeight_) {
                Prepare<true, true>(u, scale1, invScale1, a, b, weight, origin, rows, cols);
            } else {
                Prepare<true, false>(u, scale1, invScale1, a, b, weight, origin, rows, cols);
            }
        } else if (hasWeight_) {
            Prepare<false, true>(u, scale1, invScale1, a, b, weight, origin, rows, cols);
        } else {
            Prepare<false, false>(u, scale1, invScale1, a, b, weight, origin, rows, cols);
        }
        aQue_.FreeTensor(a);
        bQue_.FreeTensor(b);
        if constexpr (outputOrigin) {
            originQue_.EnQue(origin);
            origin = originQue_.template DeQue<T0>();
            CopyOutStridedRows(origin, yOriginGm_[rowStart * tiling_->h + colStart], rows, cols, tiling_->tileCols,
                               tiling_->h);
            originQue_.FreeTensor(origin);
        }
        if constexpr (outputOrigin) {
            if (hasNextTask) {
                PrefetchBTask(nextTask, colTiles, groupStart, groupRows);
            }
        }
        QuantizeRoute1AndCollectAxis2Max<T1>(y1, u, invScale1, axis2Max, rows, tiling_->tileCols);
        // The second route consumes U, not y1/scale1. Start their MTE3
        // transfers before computing the second route on the vector pipe.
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

        PrepareScale2FromMaxAndQuantize<T1>(u, y2, scale2, axis2Max, rows, tiling_->tileCols);
        if (hasWeight_) {
            weightQue_.FreeTensor(weight);
        }
        y2Que_.EnQue(y2);
        scale2Que_.EnQue(scale2);
        y2 = y2Que_.template DeQue<T1>();
        CopyOutStridedRows(y2, y2Gm_[rowStart * tiling_->h + colStart], rows, cols, tiling_->tileCols, tiling_->h);
        y2Que_.FreeTensor(y2);
        scale2 = scale2Que_.template DeQue<uint8_t>();
        const int64_t pair = groupStart / 64 + group + rowPair;
        SwigluGroupQuant::CopyOut(scale2, scale2Gm_[pair * tiling_->h * 2 + colStart * 2], 1, cols * 2,
                                  (tiling_->h - cols) * 2);
        scale2Que_.FreeTensor(scale2);
    }

    const SwigluGroupQuantWithDualAxisTilingData* tiling_ = nullptr;
    TPipe* pipe_ = nullptr;
    GlobalTensor<T0> xGm_;
    template <bool hasClamp, bool hasWeight>
    __aicore__ inline void Prepare(const LocalTensor<float>& u, const LocalTensor<uint8_t>& scale,
                                   const LocalTensor<float>& invScale, const LocalTensor<T0>& a,
                                   const LocalTensor<T0>& b, const LocalTensor<uint8_t>& weight,
                                   const LocalTensor<T0>& origin, uint16_t rows, uint32_t cols)
    {
        __ubuf__ T0* originAddr = nullptr;
        if constexpr (outputOrigin) {
            originAddr = (__ubuf__ T0*)origin.GetPhyAddr();
        }
        if constexpr (!hasWeight) {
            PrepareUAndScale1<T0, T1, float, hasClamp, false, true, outputOrigin>(
                u, scale, invScale, a, b, weight.template ReinterpretCast<float>(), tiling_->clampLimit, tiling_->alpha,
                tiling_->bias, rows, tiling_->tileCols, cols, originAddr);
        } else if (tiling_->weightType == 0) {
            PrepareUAndScale1<T0, T1, half, hasClamp, true, true, outputOrigin>(
                u, scale, invScale, a, b, weight.template ReinterpretCast<half>(), tiling_->clampLimit, tiling_->alpha,
                tiling_->bias, rows, tiling_->tileCols, cols, originAddr);
        } else if (tiling_->weightType == 1) {
            PrepareUAndScale1<T0, T1, bfloat16_t, hasClamp, true, true, outputOrigin>(
                u, scale, invScale, a, b, weight.template ReinterpretCast<bfloat16_t>(), tiling_->clampLimit,
                tiling_->alpha, tiling_->bias, rows, tiling_->tileCols, cols, originAddr);
        } else {
            PrepareUAndScale1<T0, T1, float, hasClamp, true, true, outputOrigin>(
                u, scale, invScale, a, b, weight.template ReinterpretCast<float>(), tiling_->clampLimit, tiling_->alpha,
                tiling_->bias, rows, tiling_->tileCols, cols, originAddr);
        }
    }

    GlobalTensor<uint8_t> weightGm_;
    GlobalTensor<int64_t> groupGm_;
    GlobalTensor<T1> y1Gm_;
    GlobalTensor<uint8_t> scale1Gm_;
    GlobalTensor<T1> y2Gm_;
    GlobalTensor<uint8_t> scale2Gm_;
    GlobalTensor<T0> yOriginGm_;
    TQue<QuePosition::VECIN, 2> aQue_;
    TQue<QuePosition::VECIN, 2> bQue_;
    TQue<QuePosition::VECIN, 1> weightQue_;
    TQue<QuePosition::VECOUT, 1> y1Que_;
    TQue<QuePosition::VECOUT, 1> y2Que_;
    TQue<QuePosition::VECOUT, 1> scale1Que_;
    TQue<QuePosition::VECOUT, 1> scale2Que_;
    TQue<QuePosition::VECOUT, 1> originQue_;
    TBuf<QuePosition::VECCALC> uBuf_;
    TBuf<QuePosition::VECCALC> invScale1Buf_;
    TBuf<QuePosition::VECCALC> axis2MaxBuf_;
    bool hasWeight_ = false;
    bool hasGroup_ = false;
    bool hasClamp_ = false;
};
} // namespace SwigluGroupQuantWithDualAxisKernel

#endif
