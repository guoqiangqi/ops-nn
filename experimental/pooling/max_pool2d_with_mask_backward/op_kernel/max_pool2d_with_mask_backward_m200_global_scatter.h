/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#pragma once
#include "kernel_operator.h"
#include "max_pool2d_with_mask_backward_tiling_data.h"
using namespace AscendC;

// Disjoint pooling windows give each input position at most one contribution.
// Global output blocks retain exclusive cache-line ownership across planes.
template<class T> class MaxPoolBackwardM200GlobalScatter {
    static constexpr uint32_t TILE = sizeof(T) == 2 ? 27648 : 18432;
    static constexpr uint32_t CAP = sizeof(T) == 2 ? 7424 : 6144;
    static constexpr uint32_t MASK_BYTES = (CAP + 2047) / 2048 * 256;
    static constexpr uint32_t USER_UB_BYTES = (TILE + CAP) * 4 + CAP * sizeof(T) +
        3 * CAP * 4 + 4 * MASK_BYTES;
    static_assert(USER_UB_BYTES <= 248 * 1024, "M200 internal scratch must remain reserved");
    static_assert(sizeof(T) != 2 || TILE * sizeof(T) <= CAP * 8, "Output must fit the dead input workspace");
public:
    __aicore__ inline void Run(GM_ADDR gradient, GM_ADDR indices, GM_ADDR output,
        const MaxPool2dWithMaskBackwardTilingData& t)
    {
        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradient));
        ix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        gi.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        pipe.InitBuffer(stateBuf, (TILE + CAP) * 4);
        pipe.InitBuffer(rawGBuf, CAP * sizeof(T));
        pipe.InitBuffer(ioBuf, CAP * 8);
        pipe.InitBuffer(positionBuf, CAP * 4);
        pipe.InitBuffer(mask0Buf, MASK_BYTES);
        pipe.InitBuffer(mask1Buf, MASK_BYTES);
        pipe.InitBuffer(mask2Buf, MASK_BYTES);
        pipe.InitBuffer(mask3Buf, MASK_BYTES);
        Duplicate(mask0Buf.Get<uint16_t>(), uint16_t(0), MASK_BYTES / 2);
        Duplicate(mask1Buf.Get<uint16_t>(), uint16_t(0), MASK_BYTES / 2);
        Duplicate(mask2Buf.Get<uint16_t>(), uint16_t(0), MASK_BYTES / 2);
        Duplicate(mask3Buf.Get<uint16_t>(), uint16_t(0), MASK_BYTES / 2);
        PipeBarrier<PIPE_V>();
        auto p = positionBuf.Get<float>();
        for (uint32_t j = 0; j < 64; ++j) p.SetValue(j, F(TILE + j));
        Sync<HardEvent::S_V>();
        for (uint32_t n = 64; n < CAP; n *= 2) {
            Adds(p[n], p, F(n), Min(n, CAP - n));
            PipeBarrier<PIPE_V>();
        }
        const auto outputEvent = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
        bool outputPending = false;
        const int64_t total = t.planes * t.inputSpatial;
        const int64_t tasks = (total + TILE - 1) / TILE;
        const int64_t qTotal = t.planes * t.outputSpatial;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t start = task * TILE;
            const uint32_t count = Min(TILE, total - start);
            const uint32_t vc = (count + 63) / 64 * 64;
            auto state = stateBuf.Get<float>();
            auto acc = state;
            Duplicate(state, 0.0f, TILE);
            for (int64_t plane = start / t.inputSpatial;
                plane <= (start + count - 1) / t.inputSpatial; ++plane) {
            const int64_t lo = start - plane * t.inputSpatial;
            const int64_t validFirst = Max(0, lo);
            const int64_t validLast = Min(t.inputSpatial, lo + count);
            const int64_t firstOh = Max(0,
                FloorDiv(validFirst / t.inputWidth + t.padH - t.kernelH, t.strideH) + 1);
            const int64_t lastOh = Min(t.outputHeight - 1,
                ((validLast - 1) / t.inputWidth + t.padH) / t.strideH);
            if (lastOh >= firstOh) {
                const int64_t q = plane * t.outputSpatial + firstOh * t.outputWidth;
                const int64_t base = q / 16 * 16;
                const uint32_t shift = q - base;
                const uint32_t sourceCount = (lastOh - firstOh + 1) * t.outputWidth;
                const uint32_t cache = (shift + sourceCount + 63) / 64 * 64;
                const uint32_t available = Min(cache, qTotal - base);
                auto rg = rawGBuf.Get<T>(); auto ri = ioBuf.Get<int32_t>();
                auto idx = ioBuf.Get<float>()[CAP];
                auto m0 = mask0Buf.Get<uint8_t>(); auto m1 = mask1Buf.Get<uint8_t>();
                // FP16 output lives in ioBuf, separate from the newly cleared
                // state. Drain its prior store only before reusing that buffer.
                if constexpr (sizeof(T) == 2) {
                    if (outputPending) {
                        WaitFlag<HardEvent::MTE3_V>(outputEvent);
                        outputPending = false;
                    }
                }
                if (available < cache) {
                    Duplicate(ri, int32_t(-1), cache);
                    Duplicate(rg.template ReinterpretCast<uint16_t>(), uint16_t(0), cache * sizeof(T) / 2);
                }
                Sync<HardEvent::V_MTE2>();
                Load(ri, ix, base, available);
                Load(rg, go, base, available);
                Sync<HardEvent::MTE2_V>();
                if (available % (32 / sizeof(T)) || available % 8) Sync<HardEvent::S_V>();
                Cast(idx, ri, RoundMode::CAST_NONE, cache);
                PipeBarrier<PIPE_V>();
                Adds(idx, idx, -F(lo), cache);
                PipeBarrier<PIPE_V>();
                const uint32_t maskWords = (cache + 2047) / 2048 * 128;
                const bool lowerBound = validFirst > 0 || t.padH != 0 || t.padW != 0;
                const bool upperBound = validLast < t.inputSpatial;
                // A legal forward index is below the plane size; with no
                // padding every emitted window is nonempty and its index is
                // nonnegative. Only bounds cutting the plane need comparison.
                if (lowerBound) {
                    CompareScalar(m0, idx, F(validFirst - lo), CMPMODE::GE, cache);
                    if (upperBound) {
                        CompareScalar(m1, idx, F(validLast - lo), CMPMODE::LT, cache);
                        PipeBarrier<PIPE_V>();
                        And(mask0Buf.Get<uint16_t>(), mask0Buf.Get<uint16_t>(), mask1Buf.Get<uint16_t>(), maskWords);
                    }
                } else if (upperBound) {
                    CompareScalar(m0, idx, F(validLast - lo), CMPMODE::LT, cache);
                } else Duplicate(mask0Buf.Get<uint16_t>(), uint16_t(0xffff), maskWords);
                PipeBarrier<PIPE_V>();
                // Extra complete source rows in this plane cannot reach the
                // destination interval: firstOh/lastOh bound every intersecting
                // input row. Only alignment crossing a plane needs source masks.
                if (base < plane * t.outputSpatial) {
                    CompareScalar(mask2Buf.Get<uint8_t>(), p, F(TILE + plane * t.outputSpatial - base), CMPMODE::GE, cache);
                    PipeBarrier<PIPE_V>();
                    And(mask0Buf.Get<uint16_t>(), mask0Buf.Get<uint16_t>(), mask2Buf.Get<uint16_t>(), maskWords);
                    PipeBarrier<PIPE_V>();
                }
                if (base + cache > (plane + 1) * t.outputSpatial) {
                    CompareScalar(mask3Buf.Get<uint8_t>(), p, F(TILE + (plane + 1) * t.outputSpatial - base), CMPMODE::LT, cache);
                    PipeBarrier<PIPE_V>();
                    And(mask0Buf.Get<uint16_t>(), mask0Buf.Get<uint16_t>(), mask3Buf.Get<uint16_t>(), maskWords);
                    PipeBarrier<PIPE_V>();
                }
                Select(idx, m0, idx, p, SELMODE::VSEL_TENSOR_TENSOR_MODE, cache);
                PipeBarrier<PIPE_V>();
                Muls(idx, idx, 4.0f, cache);
                PipeBarrier<PIPE_V>();
                Cast(ri, idx, RoundMode::CAST_FLOOR, cache);
                PipeBarrier<PIPE_V>();
                auto f = idx;
                if constexpr (sizeof(T) == 2) Cast(f, rg, RoundMode::CAST_NONE, cache);
                else Adds(f, rg.template ReinterpretCast<float>(), 0.0f, cache);
                PipeBarrier<PIPE_V>();
                if constexpr (sizeof(T) == 2) {
                    Adds(f, f, 0.0f, cache);
                    PipeBarrier<PIPE_V>();
                }
                Scatter(state, f, ri.template ReinterpretCast<uint32_t>(), 0, cache);
                PipeBarrier<PIPE_V>();
            }
            }
            // All source planes have completed Scatter. The integer offsets
            // and float index workspace are dead; output has separate storage
            // from the FP32 state, so this is not an overlapping narrowing Cast.
            auto out = ioBuf.Get<T>();
            if constexpr (sizeof(T) == 2) {
                // A tile with no source windows still writes the output buffer.
                if (outputPending) {
                    WaitFlag<HardEvent::MTE3_V>(outputEvent);
                    outputPending = false;
                }
                PipeBarrier<PIPE_V>();
                Cast(out, acc, RoundMode::CAST_NONE, vc);
            } else out = acc.template ReinterpretCast<T>();
            Sync<HardEvent::V_MTE3>();
            const uint32_t aligned = count / (64 / sizeof(T)) * (64 / sizeof(T));
            if (aligned) DataCopy(gi[start], out, aligned);
            if (aligned < count) {
                Sync<HardEvent::MTE3_S>(); Sync<HardEvent::V_S>();
                for (uint32_t j = aligned; j < count; ++j) gi.SetValue(start + j, out.GetValue(j));
            }
            if constexpr (sizeof(T) == 2) {
                SetFlag<HardEvent::MTE3_V>(outputEvent);
                outputPending = true;
            } else Sync<HardEvent::MTE3_V>();
        }
        if constexpr (sizeof(T) == 2) {
            if (outputPending) WaitFlag<HardEvent::MTE3_V>(outputEvent);
        }
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE>(gi);
    }
private:
    __aicore__ inline float F(int64_t value) { return float(static_cast<int32_t>(value)); }
    __aicore__ inline int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }
    __aicore__ inline int64_t Max(int64_t a, int64_t b) { return a > b ? a : b; }
    __aicore__ inline int64_t FloorDiv(int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
    template<HardEvent E> __aicore__ inline void Sync() {
        auto id = static_cast<event_t>(pipe.FetchEventID(E)); SetFlag<E>(id); WaitFlag<E>(id);
    }
    template<class U> __aicore__ inline void Load(LocalTensor<U> dst, GlobalTensor<U> src,
        int64_t base, uint32_t count) {
        const uint32_t aligned = count / (32 / sizeof(U)) * (32 / sizeof(U));
        if (aligned) DataCopy(dst, src[base], aligned);
        if (aligned < count) {
            Sync<HardEvent::MTE2_S>();
            for (uint32_t j = aligned; j < count; ++j) dst.SetValue(j, src.GetValue(base + j));
        }
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> stateBuf, rawGBuf, ioBuf, positionBuf,
         mask0Buf, mask1Buf, mask2Buf, mask3Buf;
    GlobalTensor<T> go, gi;
    GlobalTensor<int32_t> ix;
};
