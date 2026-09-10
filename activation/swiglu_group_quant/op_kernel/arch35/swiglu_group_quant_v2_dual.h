/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NN_SWIGLU_GROUP_QUANT_V2_DUAL_H
#define OPS_NN_SWIGLU_GROUP_QUANT_V2_DUAL_H

#include "swiglu_group_quant_v2_common.h"

namespace SwigluGroupQuantV2Kernel {
using namespace AscendC;
constexpr int64_t kV2DualRows = 64;

template <typename T0>
class DualAxisV2 {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y1, GM_ADDR scale1, GM_ADDR y2,
                                GM_ADDR scale2, const SwigluGroupQuantV2TilingData* tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        pipe_ = pipe;
        xGm_.SetGlobalBuffer((__gm__ T0*)x);
        y1Gm_.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)y1);
        scale1Gm_.SetGlobalBuffer((__gm__ uint8_t*)scale1);
        y2Gm_.SetGlobalBuffer((__gm__ fp8_e4m3fn_t*)y2);
        scale2Gm_.SetGlobalBuffer((__gm__ uint8_t*)scale2);
        hasWeight_ = (tiling_->flags & (1U << 0)) != 0;
        hasGroup_ = (tiling_->flags & (1U << 1)) != 0;
        hasClamp_ = (tiling_->flags & (1U << 2)) != 0;
        interleaved_ = (tiling_->flags & (1U << 3)) != 0;
        if (hasWeight_) {
            weightGm_.SetGlobalBuffer((__gm__ float*)weight);
        }
        if (hasGroup_) {
            groupGm_.SetGlobalBuffer((__gm__ int64_t*)groupIndex);
        }

        const int64_t rows = kV2DualRows;
        const int64_t cols = tiling_->tileCols;
        // A dual-axis task consumes one complete 64-row slab before advancing;
        // unlike the row-streaming legacy loop it cannot overlap two slabs.
        // Single-buffering these task-local queues is therefore both sufficient
        // and material to keeping the worst-case interleaved plan inside UB.
        pipe_->InitBuffer(aQue_, 1, rows * SwigluGroupQuant::RoundUp<T0>(cols) * sizeof(T0));
        pipe_->InitBuffer(bQue_, 1, rows * SwigluGroupQuant::RoundUp<T0>(cols) * sizeof(T0));
        if (interleaved_) {
            pipe_->InitBuffer(rawQue_, 1, rows * SwigluGroupQuant::RoundUp<T0>(2 * cols) * sizeof(T0));
        }
        if (hasWeight_) {
            pipe_->InitBuffer(weightQue_, 1, SwigluGroupQuant::RoundUp<float>(rows) * sizeof(float));
        }
        pipe_->InitBuffer(y1Que_, 1, rows * SwigluGroupQuant::RoundUp<fp8_e4m3fn_t>(cols));
        pipe_->InitBuffer(y2Que_, 1, rows * SwigluGroupQuant::RoundUp<fp8_e4m3fn_t>(cols));
        pipe_->InitBuffer(scale1Que_, 1, SwigluGroupQuant::RoundUp<uint8_t>(rows * ((cols + 31) / 32 + 1)));
        pipe_->InitBuffer(scale2Que_, 1, SwigluGroupQuant::RoundUp<uint8_t>(2 * cols));
        pipe_->InitBuffer(uBuf_, rows * SwigluGroupQuant::RoundUp<float>(cols) * sizeof(float));
        pipe_->InitBuffer(invScale1Buf_, rows * SwigluGroupQuant::RoundUp<float>((cols + 7) / 8) * sizeof(float));
        pipe_->InitBuffer(invScale2Buf_, 2 * SwigluGroupQuant::RoundUp<float>(cols) * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (tiling_->version != 2 || GetBlockIdx() >= tiling_->usedCoreCount || !ValidateGroups()) {
            return;
        }
        const int64_t core = GetBlockIdx();
        const int64_t cores = tiling_->usedCoreCount;
        const int64_t colTiles = SwigluGroupQuant::CeilDiv(tiling_->h, tiling_->tileCols);
        int64_t groupStart = 0;
        int64_t rotate = 0;
        const int64_t groups = hasGroup_ ? tiling_->groupCount : 1;
        for (int64_t group = 0; group < groups; ++group) {
            const int64_t count = hasGroup_ ? groupGm_.GetValue(group) : tiling_->keep;
            const int64_t rowPairs = SwigluGroupQuant::CeilDiv(count, kV2DualRows);
            const int64_t work = rowPairs * colTiles;
            for (int64_t task = 0; task < work; ++task) {
                const int64_t owner = colTiles < cores ? (task + rotate) % cores : task % cores;
                if (owner != core) {
                    continue;
                }
                const int64_t rowPair = task / colTiles;
                const int64_t colTile = task % colTiles;
                const int64_t rowStart = groupStart + rowPair * kV2DualRows;
                const int64_t colStart = colTile * tiling_->tileCols;
                const int64_t remainingRows = count - rowPair * kV2DualRows;
                const int64_t remainingCols = tiling_->h - colStart;
                const int64_t realRows = remainingRows < kV2DualRows ? remainingRows : kV2DualRows;
                const int64_t realCols = remainingCols < tiling_->tileCols ? remainingCols : tiling_->tileCols;
                ProcessTile(group, groupStart, rowPair, rowStart, colStart, realRows, realCols);
            }
            if (colTiles < cores) {
                rotate = (rotate + work) % cores;
            }
            ClearOwnedPadding(group, groupStart, count, colTiles, core, cores);
            groupStart += count;
        }
    }

private:
    __aicore__ inline bool ValidateGroups() const
    {
        if (!hasGroup_) {
            return tiling_->keep == tiling_->t;
        }
        int64_t prefix = 0;
        for (int64_t group = 0; group < tiling_->groupCount; ++group) {
            const int64_t count = groupGm_.GetValue(group);
            if (count < 0 || count > tiling_->keep - prefix) {
                return false;
            }
            prefix += count;
        }
        return prefix == tiling_->keep;
    }

    __aicore__ inline void LoadTile(int64_t rowStart, int64_t colStart, int64_t rows, int64_t cols, LocalTensor<T0>& a,
                                    LocalTensor<T0>& b)
    {
        a = aQue_.template AllocTensor<T0>();
        b = bQue_.template AllocTensor<T0>();
        if (interleaved_) {
            LocalTensor<T0> raw = rawQue_.template AllocTensor<T0>();
            CopyInPaddedRows(xGm_[rowStart * tiling_->inputRowStride + 2 * colStart], raw, tiling_->inputRowStride,
                             rows, 2 * cols, 2 * tiling_->tileCols);
            rawQue_.EnQue(raw);
            raw = rawQue_.template DeQue<T0>();
            Deinterleave(raw, a, b, rows, tiling_->tileCols);
            rawQue_.FreeTensor(raw);
        } else {
            CopyInPaddedRows(xGm_[rowStart * tiling_->inputRowStride + colStart], a, tiling_->inputRowStride, rows,
                             cols, tiling_->tileCols);
            CopyInPaddedRows(xGm_[rowStart * tiling_->inputRowStride + tiling_->h + colStart], b,
                             tiling_->inputRowStride, rows, cols, tiling_->tileCols);
        }
        aQue_.EnQue(a);
        bQue_.EnQue(b);
        a = aQue_.template DeQue<T0>();
        b = bQue_.template DeQue<T0>();
    }

    __aicore__ inline void ProcessTile(int64_t group, int64_t groupStart, int64_t rowPair, int64_t rowStart,
                                       int64_t colStart, int64_t rows, int64_t cols)
    {
        LocalTensor<T0> a;
        LocalTensor<T0> b;
        LoadTile(rowStart, colStart, rows, cols, a, b);
        LocalTensor<float> weight;
        if (hasWeight_) {
            weight = weightQue_.template AllocTensor<float>();
            SwigluGroupQuant::CopyIn(weightGm_[rowStart], weight, 1, rows);
            weightQue_.EnQue(weight);
            weight = weightQue_.template DeQue<float>();
        }

        LocalTensor<float> u = uBuf_.template Get<float>();
        LocalTensor<float> invScale1 = invScale1Buf_.template Get<float>();
        LocalTensor<float> invScale2 = invScale2Buf_.template Get<float>();
        LocalTensor<fp8_e4m3fn_t> y1 = y1Que_.template AllocTensor<fp8_e4m3fn_t>();
        LocalTensor<fp8_e4m3fn_t> y2 = y2Que_.template AllocTensor<fp8_e4m3fn_t>();
        LocalTensor<uint8_t> scale1 = scale1Que_.template AllocTensor<uint8_t>();
        LocalTensor<uint8_t> scale2 = scale2Que_.template AllocTensor<uint8_t>();
        LocalTensor<T0> noOrigin;

        if (hasClamp_) {
            if (hasWeight_) {
                PrepareUAndScale1<T0, fp8_e4m3fn_t, true, true>(u, scale1, invScale1, a, b, weight, tiling_->clampLimit,
                                                                tiling_->alpha, tiling_->bias, rows, tiling_->tileCols,
                                                                cols);
            } else {
                PrepareUAndScale1<T0, fp8_e4m3fn_t, true, false>(u, scale1, invScale1, a, b, weight,
                                                                 tiling_->clampLimit, tiling_->alpha, tiling_->bias,
                                                                 rows, tiling_->tileCols, cols);
            }
        } else if (hasWeight_) {
            PrepareUAndScale1<T0, fp8_e4m3fn_t, false, true>(u, scale1, invScale1, a, b, weight, tiling_->clampLimit,
                                                             tiling_->alpha, tiling_->bias, rows, tiling_->tileCols,
                                                             cols);
        } else {
            PrepareUAndScale1<T0, fp8_e4m3fn_t, false, false>(u, scale1, invScale1, a, b, weight, tiling_->clampLimit,
                                                              tiling_->alpha, tiling_->bias, rows, tiling_->tileCols,
                                                              cols);
        }
        SwigluGroupQuant::VFProcessSwigluMxFp8Quant<fp8_e4m3fn_t>(y1, u, invScale1, rows, tiling_->tileCols);
        PrepareScale2AndQuantize(u, y2, scale2, invScale2, rows, tiling_->tileCols);
        const event_t outputReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(outputReady);
        WaitFlag<HardEvent::V_MTE3>(outputReady);

        aQue_.FreeTensor(a);
        bQue_.FreeTensor(b);
        if (hasWeight_) {
            weightQue_.FreeTensor(weight);
        }
        y1Que_.EnQue(y1);
        y2Que_.EnQue(y2);
        scale1Que_.EnQue(scale1);
        scale2Que_.EnQue(scale2);

        y1 = y1Que_.template DeQue<fp8_e4m3fn_t>();
        y2 = y2Que_.template DeQue<fp8_e4m3fn_t>();
        CopyOutStridedRows(y1, y1Gm_[rowStart * tiling_->h + colStart], rows, cols, tiling_->tileCols, tiling_->h);
        CopyOutStridedRows(y2, y2Gm_[rowStart * tiling_->h + colStart], rows, cols, tiling_->tileCols, tiling_->h);
        y1Que_.FreeTensor(y1);
        y2Que_.FreeTensor(y2);

        scale1 = scale1Que_.template DeQue<uint8_t>();
        int64_t scaleCols = SwigluGroupQuant::CeilDiv(cols, 32);
        if (colStart + cols == tiling_->h && (SwigluGroupQuant::CeilDiv(tiling_->h, 32) & 1) != 0) {
            ++scaleCols;
        }
        SwigluGroupQuant::CopyOut<uint8_t, PaddingMode::Compact>(
            scale1, scale1Gm_[rowStart * tiling_->scale1RowBytes + colStart / 32], rows, scaleCols,
            tiling_->scale1RowBytes - scaleCols);
        scale1Que_.FreeTensor(scale1);

        scale2 = scale2Que_.template DeQue<uint8_t>();
        const int64_t pair = groupStart / 64 + group + rowPair;
        SwigluGroupQuant::CopyOut(scale2, scale2Gm_[pair * tiling_->h * 2 + colStart * 2], 1, cols * 2,
                                  (tiling_->h - cols) * 2);
        scale2Que_.FreeTensor(scale2);
    }

    __aicore__ inline void ClearOwnedPadding(int64_t group, int64_t groupStart, int64_t count, int64_t colTiles,
                                             int64_t core, int64_t cores)
    {
        const int64_t base = groupStart / 64 + group;
        const int64_t usedEnd = base + SwigluGroupQuant::CeilDiv(count, 64);
        const int64_t nextStart = groupStart + count;
        const int64_t ownerEnd = group + 1 == tiling_->groupCount ? tiling_->scale2PairRows :
                                                                    nextStart / 64 + group + 1;
        for (int64_t pair = usedEnd; pair < ownerEnd; ++pair) {
            for (int64_t colTile = 0; colTile < colTiles; ++colTile) {
                if ((pair * colTiles + colTile) % cores != core) {
                    continue;
                }
                const int64_t colStart = colTile * tiling_->tileCols;
                const int64_t remainingCols = tiling_->h - colStart;
                const int64_t cols = remainingCols < tiling_->tileCols ? remainingCols : tiling_->tileCols;
                InitOutput<uint8_t>(scale2Gm_[pair * tiling_->h * 2 + colStart * 2], cols * 2, 0);
            }
        }
    }

    const SwigluGroupQuantV2TilingData* tiling_ = nullptr;
    TPipe* pipe_ = nullptr;
    GlobalTensor<T0> xGm_;
    GlobalTensor<float> weightGm_;
    GlobalTensor<int64_t> groupGm_;
    GlobalTensor<fp8_e4m3fn_t> y1Gm_;
    GlobalTensor<uint8_t> scale1Gm_;
    GlobalTensor<fp8_e4m3fn_t> y2Gm_;
    GlobalTensor<uint8_t> scale2Gm_;
    TQue<QuePosition::VECIN, 1> aQue_;
    TQue<QuePosition::VECIN, 1> bQue_;
    TQue<QuePosition::VECIN, 1> rawQue_;
    TQue<QuePosition::VECIN, 1> weightQue_;
    TQue<QuePosition::VECOUT, 1> y1Que_;
    TQue<QuePosition::VECOUT, 1> y2Que_;
    TQue<QuePosition::VECOUT, 1> scale1Que_;
    TQue<QuePosition::VECOUT, 1> scale2Que_;
    TBuf<QuePosition::VECCALC> uBuf_;
    TBuf<QuePosition::VECCALC> invScale1Buf_;
    TBuf<QuePosition::VECCALC> invScale2Buf_;
    bool hasWeight_ = false;
    bool hasGroup_ = false;
    bool hasClamp_ = false;
    bool interleaved_ = false;
};
} // namespace SwigluGroupQuantV2Kernel

#endif
