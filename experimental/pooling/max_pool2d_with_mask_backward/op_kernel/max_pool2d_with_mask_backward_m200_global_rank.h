/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#pragma once
#include "kernel_operator.h"
#include "max_pool2d_with_mask_backward_tiling_data.h"
using namespace AscendC;

// Each source stores its contribution at its destination candidate rank.
// For K <= 2*S there are at most four ranks; recovery is ordered FP32 addition.
template<class T> class MaxPoolBackwardM200GlobalRank {
    static constexpr uint32_t TILE = 6976, CAP = sizeof(T) == 4 ? 2624 : 2560, WORDS = 96;
    // CANN M200 reserves UB [248KiB,256KiB) for internal temporary buffers.
    static constexpr uint32_t UB_BYTES = (4 * TILE + CAP) * 4 + CAP * sizeof(T) +
        6 * CAP * 4 + TILE * 4 + (CAP + 64) * 4 + 8 * WORDS * 4 +
        (sizeof(T) == 2 ? TILE * sizeof(T) : 32) + 4 * 512;
    static_assert(UB_BYTES <= 248 * 1024, "M200 user buffers exceed the usable UB region");
public:
    __aicore__ inline void Run(GM_ADDR gradient, GM_ADDR indices, GM_ADDR output,
        const MaxPool2dWithMaskBackwardTilingData& t)
    {
        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradient));
        ix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        gi.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        pipe.InitBuffer(stateBuf, (4 * TILE + CAP) * 4);
        pipe.InitBuffer(rawGBuf, CAP * sizeof(T));
        pipe.InitBuffer(rawIBuf, CAP * 4);
        pipe.InitBuffer(offsetBuf, CAP * 4);
        pipe.InitBuffer(indexBuf, CAP * 4);
        pipe.InitBuffer(positionBuf, CAP * 4);
        pipe.InitBuffer(temporaryBuf, CAP * 4);
        pipe.InitBuffer(gatherBuf, CAP * 4);
        pipe.InitBuffer(accBuf, TILE * 4);
        pipe.InitBuffer(originBuf, (CAP + 64) * 4);
        pipe.InitBuffer(rangeMaskBuf, 8 * WORDS * 4);
        pipe.InitBuffer(outBuf, sizeof(T) == 2 ? TILE * sizeof(T) : 32);
        pipe.InitBuffer(mask0Buf, 512);
        pipe.InitBuffer(mask1Buf, 512);
        pipe.InitBuffer(mask2Buf, 512);
        pipe.InitBuffer(mask3Buf, 512);
        Duplicate(mask0Buf.Get<uint16_t>(), uint16_t(0), 256);
        Duplicate(mask1Buf.Get<uint16_t>(), uint16_t(0), 256);
        Duplicate(mask2Buf.Get<uint16_t>(), uint16_t(0), 256);
        Duplicate(mask3Buf.Get<uint16_t>(), uint16_t(0), 256);
        PipeBarrier<PIPE_V>();
        auto rangeMask = rangeMaskBuf.Get<uint32_t>();
        Duplicate(rangeMask, uint32_t(0xffffffff), 8 * WORDS);
        Sync<HardEvent::V_S>();
        for (uint32_t shift = 0; shift < 8; ++shift)
            rangeMask.SetValue(shift * WORDS, uint32_t(0xffffffff) << shift);
        auto p = positionBuf.Get<float>();
        for (uint32_t j = 0; j < 64; ++j) p.SetValue(j, F(j));
        Sync<HardEvent::S_V>();
        for (uint32_t n = 64; n < CAP; n *= 2) {
            Adds(p[n], p, F(n), Min(n, CAP - n));
            PipeBarrier<PIPE_V>();
        }
        const float inverseWidth = 1.0f / F(t.inputWidth);
        const float inverseOutputWidth = 1.0f / F(t.outputWidth);
        const bool nonOverlap = t.kernelH <= t.strideH && t.kernelW <= t.strideW;
        if (!nonOverlap) BuildOrigin(t, inverseOutputWidth);
        const int64_t total = t.planes * t.inputSpatial;
        const int64_t tasks = (total + TILE - 1) / TILE;
        const int64_t qTotal = t.planes * t.outputSpatial;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t start = task * TILE;
            const uint32_t count = Min(TILE, total - start);
            const uint32_t vc = (count + 63) / 64 * 64;
            auto state = stateBuf.Get<float>();
            auto acc = accBuf.Get<float>();
            Duplicate(state, 0.0f, (nonOverlap ? 1 : 4) * TILE);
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
                auto rg = rawGBuf.Get<T>(); auto ri = rawIBuf.Get<int32_t>();
                auto idx = indexBuf.Get<float>();
                // Metadata no longer reads idx when gradients are converted.
                auto f = idx;
                auto off = offsetBuf.Get<float>(); auto tmp = temporaryBuf.Get<float>();
                auto candidate = gatherBuf.Get<float>();
                auto m0 = mask0Buf.Get<uint8_t>(); auto m1 = mask1Buf.Get<uint8_t>();
                Duplicate(ri, int32_t(-1), cache);
                Duplicate(rg.template ReinterpretCast<uint16_t>(), uint16_t(0), cache * sizeof(T) / 2);
                Sync<HardEvent::V_MTE2>();
                Load(ri, ix, base, available);
                Load(rg, go, base, available);
                Sync<HardEvent::MTE2_V>();
                if (available % (32 / sizeof(T)) || available % 8) Sync<HardEvent::S_V>();
                Cast(idx, ri, RoundMode::CAST_NONE, cache);
                PipeBarrier<PIPE_V>();
                if (!nonOverlap) {
                // The origin template covers q-relative positions [-16,CAP+47].
                // GM alignment changes only the starting position, never its formula.
                const uint32_t first = 16 - shift, prefix = first % 8;
                const float origin = F(firstOh * t.strideH * t.inputWidth -
                    t.padH * t.inputWidth - t.padW);
                if (prefix) {
                    uint64_t retained = 0;
                    GatherMask(candidate, originBuf.Get<float>()[first - prefix],
                        rangeMaskBuf.Get<uint32_t>()[prefix * WORDS],
                        true, cache + prefix, {1, 1, 8, 1}, retained);
                    PipeBarrier<PIPE_V>();
                    Adds(candidate, candidate, origin, cache);
                } else Adds(candidate, originBuf.Get<float>()[first], origin, cache);
                PipeBarrier<PIPE_V>();
                Sub(candidate, idx, candidate, cache);
                PipeBarrier<PIPE_V>();
                Adds(off, candidate, 0.5f, cache);
                PipeBarrier<PIPE_V>();
                Muls(off, off, inverseWidth, cache);
                PipeBarrier<PIPE_V>();
                Cast(ri, off, RoundMode::CAST_FLOOR, cache);
                PipeBarrier<PIPE_V>();
                Cast(off, ri, RoundMode::CAST_NONE, cache);
                PipeBarrier<PIPE_V>();
                Muls(tmp, off, F(t.inputWidth), cache);
                PipeBarrier<PIPE_V>();
                Sub(candidate, candidate, tmp, cache);
                CompareScalar(mask2Buf.Get<uint8_t>(), off, F(t.kernelH - t.strideH), CMPMODE::LT, cache);
                PipeBarrier<PIPE_V>();
                CompareScalar(mask3Buf.Get<uint8_t>(), candidate, F(t.kernelW - t.strideW), CMPMODE::LT, cache);
                Duplicate(off, F(2 * TILE), cache);
                Duplicate(tmp, F(TILE), cache);
                PipeBarrier<PIPE_V>();
                Select(off, mask2Buf.Get<uint8_t>(), off, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, cache);
                Select(tmp, mask3Buf.Get<uint8_t>(), tmp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, cache);
                PipeBarrier<PIPE_V>();
                Add(off, off, tmp, cache);
                } else Duplicate(off, 0.0f, cache);
                Adds(idx, idx, -F(lo), cache);
                PipeBarrier<PIPE_V>();
                CompareScalar(m0, idx, F(validFirst - lo), CMPMODE::GE, cache);
                CompareScalar(m1, idx, F(validLast - lo), CMPMODE::LT, cache);
                CompareScalar(mask2Buf.Get<uint8_t>(), p, F(shift), CMPMODE::GE, cache);
                CompareScalar(mask3Buf.Get<uint8_t>(), p, F(shift + sourceCount), CMPMODE::LT, cache);
                PipeBarrier<PIPE_V>();
                Add(off, off, idx, cache);
                Adds(tmp, p, F(4 * TILE), cache);
                And(mask0Buf.Get<uint16_t>(), mask0Buf.Get<uint16_t>(), mask1Buf.Get<uint16_t>(), 256);
                PipeBarrier<PIPE_V>();
                Muls(off, off, 4.0f, cache);
                Muls(tmp, tmp, 4.0f, cache);
                And(mask0Buf.Get<uint16_t>(), mask0Buf.Get<uint16_t>(), mask2Buf.Get<uint16_t>(), 256);
                PipeBarrier<PIPE_V>();
                And(mask0Buf.Get<uint16_t>(), mask0Buf.Get<uint16_t>(), mask3Buf.Get<uint16_t>(), 256);
                PipeBarrier<PIPE_V>();
                Select(off, m0, off, tmp, SELMODE::VSEL_TENSOR_TENSOR_MODE, cache);
                PipeBarrier<PIPE_V>();
                Cast(ri, off, RoundMode::CAST_FLOOR, cache);
                if constexpr (sizeof(T) == 2) Cast(f, rg, RoundMode::CAST_NONE, cache);
                else f = rg.template ReinterpretCast<float>();
                PipeBarrier<PIPE_V>();
                Scatter(state, f, ri.template ReinterpretCast<uint32_t>(), 0, cache);
                PipeBarrier<PIPE_V>();
            }
            }
            Adds(acc, state, 0.0f, vc);
            PipeBarrier<PIPE_V>();
            for (uint32_t rank = 1; rank < (nonOverlap ? 1 : 4); ++rank) {
                Add(acc, acc, state[rank * TILE], vc);
                PipeBarrier<PIPE_V>();
            }
            auto out = outBuf.Get<T>();
            if constexpr (sizeof(T) == 2) Cast(out, acc, RoundMode::CAST_NONE, vc);
            else out = acc.template ReinterpretCast<T>();
            Sync<HardEvent::V_MTE3>();
            const uint32_t aligned = count / (64 / sizeof(T)) * (64 / sizeof(T));
            if (aligned) DataCopy(gi[start], out, aligned);
            if (aligned < count) {
                Sync<HardEvent::MTE3_S>(); Sync<HardEvent::V_S>();
                for (uint32_t j = aligned; j < count; ++j) gi.SetValue(start + j, out.GetValue(j));
            }
            Sync<HardEvent::MTE3_V>();
        }
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE>(gi);
    }
private:
    __aicore__ inline void BuildOrigin(const MaxPool2dWithMaskBackwardTilingData& t,
        float inverseOutputWidth) {
        auto p = positionBuf.Get<float>();
        auto q = temporaryBuf.Get<float>();
        auto row = offsetBuf.Get<float>();
        auto ints = rawIBuf.Get<int32_t>();
        for (uint32_t start = 0; start < CAP + 64; start += CAP) {
            const uint32_t count = Min(CAP, CAP + 64 - start);
            Adds(q, p, F(start) - 16.0f, count); PipeBarrier<PIPE_V>();
            Adds(row, q, 0.5f, count); PipeBarrier<PIPE_V>();
            Muls(row, row, inverseOutputWidth, count); PipeBarrier<PIPE_V>();
            Cast(ints, row, RoundMode::CAST_FLOOR, count); PipeBarrier<PIPE_V>();
            Cast(row, ints, RoundMode::CAST_NONE, count); PipeBarrier<PIPE_V>();
            Muls(row, row, F(t.strideH * t.inputWidth - t.strideW * t.outputWidth), count);
            Muls(q, q, F(t.strideW), count); PipeBarrier<PIPE_V>();
            Add(originBuf.Get<float>()[start], row, q, count); PipeBarrier<PIPE_V>();
        }
    }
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
    TBuf<TPosition::VECCALC> stateBuf, rawGBuf, rawIBuf, offsetBuf, indexBuf,
        positionBuf, temporaryBuf, gatherBuf, accBuf, originBuf, rangeMaskBuf, outBuf, mask0Buf, mask1Buf, mask2Buf, mask3Buf;
    GlobalTensor<T> go, gi;
    GlobalTensor<int32_t> ix;
};
