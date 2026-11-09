/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#pragma once
#include "kernel_operator.h"
#include "max_pool2d_with_mask_backward_tiling_data.h"
using namespace AscendC;
// Scatter each q into its rank among the destination's candidate windows.
// Each (rank, destination) has one writer; contiguous rank states retain q order.
template<class T> class MaxPoolBackwardM200PlaneGroups {
public:
    __aicore__ inline void Run(GM_ADDR gradient, GM_ADDR indices, GM_ADDR output,
        const MaxPool2dWithMaskBackwardTilingData& data)
    {
        d = data;
        const uint32_t p = d.inputSpatial, q = (d.outputSpatial + 63) / 64 * 64;
        const uint32_t groups = d.candidateRows * d.candidateCols;
        const uint32_t stateSize = groups * p + q;
        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradient));
        gi.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        ix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        pipe.InitBuffer(stateBuf, stateSize * 4);
        pipe.InitBuffer(mapBuf, p * 4);
        pipe.InitBuffer(accBuf, p * 4);
        pipe.InitBuffer(candidateBuf, p * 4);
        pipe.InitBuffer(scratchBuf, p * 4);
        pipe.InitBuffer(rawG, q * sizeof(T));
        pipe.InitBuffer(rawI, p * 4);
        pipe.InitBuffer(gradBuf, q * 4);
        pipe.InitBuffer(indexBuf, q * 4);
        pipe.InitBuffer(offsetBuf, q * 4);
        pipe.InitBuffer(colorBuf, q * 4);
        pipe.InitBuffer(sentinelBuf, q * 4);
        pipe.InitBuffer(outBuf, p * sizeof(T));
        pipe.InitBuffer(maskBuf, 2 * ((q + 255) / 256 * 32));
        InitMaps(p, q, groups);
        for (int64_t plane = GetBlockIdx(); plane < d.planes; plane += GetBlockNum()) {
            auto state = stateBuf.Get<float>();
            auto rg = rawG.Get<T>(); auto ri = rawI.Get<int32_t>();
            auto f = gradBuf.Get<float>(); auto idx = indexBuf.Get<float>();
            auto off = offsetBuf.Get<float>(); auto mask = maskBuf.Get<uint8_t>();
            Duplicate(state, 0.0f, stateSize);
            Duplicate(ri, int32_t(-1), q);
            Duplicate(rg.template ReinterpretCast<uint16_t>(), uint16_t(0), q * sizeof(T) / 2);
            Sync<HardEvent::V_MTE2>();
            DataCopy(ri, ix[plane * d.outputSpatial], d.outputSpatial);
            DataCopy(rg, go[plane * d.outputSpatial], d.outputSpatial);
            Sync<HardEvent::MTE2_V>();
            Cast(idx, ri, RoundMode::CAST_NONE, q);
            if constexpr (sizeof(T) == 2) Cast(f, rg, RoundMode::CAST_NONE, q);
            else f = rg.template ReinterpretCast<float>();
            PipeBarrier<PIPE_V>();
            auto validUpper = mask[(q + 255) / 256 * 32];
            CompareScalar(mask, idx, 0.0f, CMPMODE::GE, q);
            CompareScalar(validUpper, idx, F(p), CMPMODE::LT, q);
            PipeBarrier<PIPE_V>();
            Select(off, mask, idx, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, q);
            PipeBarrier<PIPE_V>();
            Select(off, validUpper, off, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, q);
            PipeBarrier<PIPE_V>();
            Muls(off, off, 4.0f, q);
            PipeBarrier<PIPE_V>();
            Cast(ri, off, RoundMode::CAST_FLOOR, q);
            PipeBarrier<PIPE_V>();
            auto base = scratchBuf.Get<float>();
            Gather(base, mapBuf.Get<float>(), ri.template ReinterpretCast<uint32_t>(), 0, q);
            PipeBarrier<PIPE_V>();
            Sub(off, colorBuf.Get<float>(), base, q);
            PipeBarrier<PIPE_V>();
            Muls(off, off, F(p * 4), q);
            Muls(base, idx, 4.0f, q);
            PipeBarrier<PIPE_V>();
            Add(off, off, base, q);
            PipeBarrier<PIPE_V>();
            Select(off, mask, off, sentinelBuf.Get<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, q);
            PipeBarrier<PIPE_V>();
            Select(off, validUpper, off, sentinelBuf.Get<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, q);
            PipeBarrier<PIPE_V>();
            // Plane-range validation alone does not imply a valid candidate
            // rank. Never let an inconsistent argmax address another UB slot.
            CompareScalar(mask, off, 0.0f, CMPMODE::GE, q);
            CompareScalar(validUpper, off, F(groups * p * 4), CMPMODE::LT, q);
            PipeBarrier<PIPE_V>();
            Select(off, mask, off, sentinelBuf.Get<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, q);
            PipeBarrier<PIPE_V>();
            Select(off, validUpper, off, sentinelBuf.Get<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, q);
            PipeBarrier<PIPE_V>();
            Cast(ri, off, RoundMode::CAST_FLOOR, q);
            PipeBarrier<PIPE_V>();
            Scatter(state, f, ri.template ReinterpretCast<uint32_t>(), 0, q);
            PipeBarrier<PIPE_V>();
            auto acc = accBuf.Get<float>();
            Duplicate(acc, 0.0f, p);
            PipeBarrier<PIPE_V>();
            for (uint32_t group = 0; group < groups; ++group) {
                Add(acc, acc, state[group * p], p);
                PipeBarrier<PIPE_V>();
            }
            auto dst = outBuf.Get<T>();
            if constexpr (sizeof(T) == 2) Cast(dst, acc, RoundMode::CAST_NONE, p);
            else dst = acc.template ReinterpretCast<T>();
            Sync<HardEvent::V_MTE3>();
            DataCopy(gi[plane * d.inputSpatial], dst, p);
            Sync<HardEvent::MTE3_V>();
        }
    }
private:
    __aicore__ inline float F(int64_t x) { return float(static_cast<int32_t>(x)); }
    __aicore__ inline int64_t FloorDiv(int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
    __aicore__ inline int64_t Mod(int64_t a, int64_t b) { const int64_t r = a % b; return r < 0 ? r + b : r; }
    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }
    template<HardEvent E> __aicore__ inline void Sync() {
        auto id = static_cast<event_t>(pipe.FetchEventID(E)); SetFlag<E>(id); WaitFlag<E>(id);
    }
    __aicore__ inline void Floor(LocalTensor<float> x, uint32_t count) {
        Cast(rawI.Get<int32_t>(), x, RoundMode::CAST_FLOOR, count);
        PipeBarrier<PIPE_V>();
        Cast(x, rawI.Get<int32_t>(), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void InitMaps(uint32_t p, uint32_t q, uint32_t groups) {
        auto position = accBuf.Get<float>();
        for (int32_t j = 0; j < 64; ++j) position.SetValue(j, float(j));
        Sync<HardEvent::S_V>();
        for (uint32_t n = 64; n < p; n *= 2) {
            Adds(position[n], position, F(n), Min(n, p - n));
            PipeBarrier<PIPE_V>();
        }
        auto row = scratchBuf.Get<float>(); auto col = candidateBuf.Get<float>();
        auto base = mapBuf.Get<float>();
        Adds(row, position, 0.5f, p); PipeBarrier<PIPE_V>();
        Muls(row, row, 1.0f / F(d.inputWidth), p); PipeBarrier<PIPE_V>();
        Floor(row, p);
        Muls(base, row, F(d.inputWidth), p); PipeBarrier<PIPE_V>();
        Sub(col, position, base, p); PipeBarrier<PIPE_V>();
        Adds(row, row, F(d.padH) + 0.5f, p); PipeBarrier<PIPE_V>();
        Muls(row, row, 1.0f / F(d.strideH), p); PipeBarrier<PIPE_V>();
        Floor(row, p);
        Adds(row, row, F(1 - d.candidateRows), p);
        Adds(col, col, F(d.padW) + 0.5f, p); PipeBarrier<PIPE_V>();
        Muls(col, col, 1.0f / F(d.strideW), p); PipeBarrier<PIPE_V>();
        Floor(col, p);
        Adds(col, col, F(1 - d.candidateCols), p);
        Muls(row, row, F(d.candidateCols), p); PipeBarrier<PIPE_V>();
        Add(base, row, col, p); PipeBarrier<PIPE_V>();
        // Source coordinates are reused for every channel plane.
        auto tmp = sentinelBuf.Get<float>();
        Adds(row, position, 0.5f, q); PipeBarrier<PIPE_V>();
        Muls(row, row, 1.0f / F(d.outputWidth), q); PipeBarrier<PIPE_V>();
        Floor(row, q);
        Muls(tmp, row, F(d.outputWidth), q); PipeBarrier<PIPE_V>();
        Sub(col, position, tmp, q);
        Muls(row, row, F(d.candidateCols), q); PipeBarrier<PIPE_V>();
        Add(colorBuf.Get<float>(), row, col, q);
        Adds(tmp, position, F(groups * p), q); PipeBarrier<PIPE_V>();
        Muls(tmp, tmp, 4.0f, q); PipeBarrier<PIPE_V>();
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> stateBuf, mapBuf, accBuf, candidateBuf, scratchBuf;
    TBuf<TPosition::VECCALC> rawG, rawI, gradBuf, indexBuf, offsetBuf, colorBuf, sentinelBuf, outBuf, maskBuf;
    GlobalTensor<T> go, gi;
    GlobalTensor<int32_t> ix;
    MaxPool2dWithMaskBackwardTilingData d;
};
