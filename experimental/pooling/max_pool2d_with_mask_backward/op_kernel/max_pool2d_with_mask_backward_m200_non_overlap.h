/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#pragma once
#include "kernel_operator.h"
#include "max_pool2d_with_mask_backward_tiling_data.h"
using namespace AscendC;

// Complete disjoint windows give each destination at most one contribution.
// A tile owns whole window rows, so its vector scatter cannot conflict or escape.
template<class T> class MaxPoolBackwardM200NonOverlap {
    static constexpr uint32_t TILE = 18432, CACHE = 4096;
public:
    __aicore__ inline void Run(GM_ADDR gradOutput, GM_ADDR indices, GM_ADDR gradInput,
        const MaxPool2dWithMaskBackwardTilingData& t)
    {
        GlobalTensor<T> go, gi;
        GlobalTensor<int32_t> index;
        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradOutput));
        gi.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradInput));
        index.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        pipe.InitBuffer(rawGradBuf, CACHE * sizeof(T));
        pipe.InitBuffer(rawIndexBuf, CACHE * sizeof(int32_t));
        pipe.InitBuffer(floatGradBuf, CACHE * sizeof(float));
        pipe.InitBuffer(accBuf, TILE * sizeof(float));
        pipe.InitBuffer(outBuf, TILE * sizeof(T));
        const int64_t rowBlock = t.strideH * t.inputWidth;
        const int64_t tileElements = t.tileElements;
        const int64_t tiles = (t.inputSpatial + tileElements - 1) / tileElements;
        for (int64_t task = GetBlockIdx(); task < t.planes * tiles; task += GetBlockNum()) {
            const int64_t plane = task / tiles;
            const int64_t lo = task % tiles * tileElements;
            const uint32_t count = Min(tileElements, t.inputSpatial - lo);
            const uint32_t sourceCount = count / rowBlock * t.outputWidth;
            const int64_t source = plane * t.outputSpatial + lo / rowBlock * t.outputWidth;
            auto rawGrad = rawGradBuf.Get<T>();
            auto rawIndex = rawIndexBuf.Get<int32_t>();
            auto fGrad = floatGradBuf.Get<float>();
            auto acc = accBuf.Get<float>();
            Sync<HardEvent::V_MTE2>();
            DataCopy(rawGrad, go[source], sourceCount);
            DataCopy(rawIndex, index[source], sourceCount);
            Sync<HardEvent::MTE2_V>();
            Duplicate(acc, 0.0f, count);
            Adds(rawIndex, rawIndex, -static_cast<int32_t>(lo), sourceCount);
            PipeBarrier<PIPE_V>();
            // Scatter offsets are byte addresses; two exact additions multiply by four.
            Add(rawIndex, rawIndex, rawIndex, sourceCount);
            PipeBarrier<PIPE_V>();
            Add(rawIndex, rawIndex, rawIndex, sourceCount);
            if constexpr (sizeof(T) == 2) {
                Cast(fGrad, rawGrad, RoundMode::CAST_NONE, sourceCount);
            } else {
                fGrad = rawGrad.template ReinterpretCast<float>();
            }
            PipeBarrier<PIPE_V>();
            // Match the reference's first +0 addition, including signed zero.
            Adds(fGrad, fGrad, 0.0f, sourceCount);
            PipeBarrier<PIPE_V>();
            Scatter(acc, fGrad, rawIndex.template ReinterpretCast<uint32_t>(), 0, sourceCount);
            PipeBarrier<PIPE_V>();
            auto out = outBuf.Get<T>();
            if constexpr (sizeof(T) == 2) {
                Cast(out, acc, RoundMode::CAST_NONE, count);
            } else {
                out = acc.template ReinterpretCast<T>();
            }
            Sync<HardEvent::V_MTE3>();
            DataCopy(gi[plane * t.inputSpatial + lo], out, count);
            Sync<HardEvent::MTE3_V>();
        }
    }
private:
    __aicore__ inline int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }
    template<HardEvent E> __aicore__ inline void Sync()
    {
        auto id = static_cast<event_t>(pipe.FetchEventID(E));
        SetFlag<E>(id); WaitFlag<E>(id);
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> rawGradBuf, rawIndexBuf, floatGradBuf, accBuf, outBuf;
};
