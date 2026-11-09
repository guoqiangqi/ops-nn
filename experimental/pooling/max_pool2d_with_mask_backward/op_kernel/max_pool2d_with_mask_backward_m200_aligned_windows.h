/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#pragma once
#include "kernel_operator.h"
#include "max_pool2d_with_mask_backward_tiling_data.h"
using namespace AscendC;

// Complete disjoint windows may scatter beyond the owned GM interval into UB
// halo storage. A translated destination base makes the owned UB slice aligned.
class MaxPoolBackwardM200AlignedWindows {
    static constexpr uint32_t ROWS = 64, CAP = 8272, STATE = 33472;
    static constexpr uint32_t UB_BYTES = STATE * 4 + CAP * 10;
    static_assert(UB_BYTES <= 248 * 1024, "Reserve M200 internal scratch");
    static_assert(CAP <= 255 * 64, "Scatter repeat count must fit uint8");
public:
    __aicore__ inline void Run(GM_ADDR gradient, GM_ADDR indices, GM_ADDR output,
        const MaxPool2dWithMaskBackwardTilingData& t)
    {
        GlobalTensor<half> go, gi;
        GlobalTensor<int32_t> ix;
        go.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gradient));
        ix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        gi.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output));
        pipe.InitBuffer(stateBuf, STATE * 4);
        pipe.InitBuffer(rawGradBuf, CAP * 2);
        pipe.InitBuffer(ioBuf, CAP * 8);
        const int64_t tiles = (t.outputHeight + ROWS - 1) / ROWS;
        const int64_t rowSpan = 2 * t.inputWidth;
        const int64_t qTotal = t.planes * t.outputSpatial;
        for (int64_t task = GetBlockIdx(); task < t.planes * tiles; task += GetBlockNum()) {
            const int64_t plane = task / tiles;
            const int64_t row = task % tiles * ROWS;
            const int64_t lo = row * rowSpan;
            const int64_t mainRows = Min(ROWS, t.outputHeight - row);
            const int64_t logicalEnd = Min(t.inputSpatial, (row + mainRows) * rowSpan);
            const int64_t planeStart = plane * t.inputSpatial;
            const int64_t start = Align32(planeStart + lo);
            const uint32_t count = Align32(planeStart + logicalEnd) - start;
            const uint32_t delta = start - (planeStart + lo);
            const int64_t q = plane * t.outputSpatial + row * t.outputWidth;
            const uint32_t mainCount = mainRows * t.outputWidth;
            const uint32_t extra = Min(16, qTotal - q - mainCount);
            const uint32_t sourceCount = mainCount + extra;
            auto state = stateBuf.Get<float>();
            auto rawGrad = rawGradBuf.Get<half>();
            auto offsets = ioBuf.Get<int32_t>();
            auto grad = ioBuf.Get<float>()[CAP];
            Sync<HardEvent::V_MTE2>();
            DataCopy(rawGrad, go[q], sourceCount);
            DataCopy(offsets, ix[q], sourceCount);
            Sync<HardEvent::MTE2_V>();
            // No source is invalid: all halo destinations are private UB data.
            Duplicate(state, 0.0f, STATE);
            Adds(offsets, offsets, -static_cast<int32_t>(lo), sourceCount);
            PipeBarrier<PIPE_V>();
            if (extra && row + mainRows == t.outputHeight) {
                Adds(offsets[mainCount], offsets[mainCount],
                    static_cast<int32_t>(t.inputSpatial), extra);
                PipeBarrier<PIPE_V>();
            }
            Add(offsets, offsets, offsets, sourceCount);
            PipeBarrier<PIPE_V>();
            Add(offsets, offsets, offsets, sourceCount);
            Cast(grad, rawGrad, RoundMode::CAST_NONE, sourceCount);
            PipeBarrier<PIPE_V>();
            Adds(grad, grad, 0.0f, sourceCount);
            PipeBarrier<PIPE_V>();
            Scatter(state, grad, offsets.ReinterpretCast<uint32_t>(), 4 * (32 - delta), sourceCount);
            PipeBarrier<PIPE_V>();
            // ioBuf is dead after Scatter. It holds the independent narrowing
            // destination; state[32] is aligned regardless of the GM plane phase.
            auto result = ioBuf.Get<half>();
            Cast(result, state[32], RoundMode::CAST_NONE, count);
            Sync<HardEvent::V_MTE3>();
            DataCopy(gi[start], result, count);
            Sync<HardEvent::MTE3_V>();
        }
    }
private:
    __aicore__ inline int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }
    __aicore__ inline int64_t Align32(int64_t n) { return (n + 31) / 32 * 32; }
    template<HardEvent E> __aicore__ inline void Sync() {
        const auto id = static_cast<event_t>(pipe.FetchEventID(E));
        SetFlag<E>(id); WaitFlag<E>(id);
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> stateBuf, rawGradBuf, ioBuf;
};
