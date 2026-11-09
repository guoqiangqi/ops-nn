/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#pragma once
#include "kernel_operator.h"
#include "max_pool2d_with_mask_backward_tiling_data.h"
using namespace AscendC;
// Each global output tile has one owner even when channel boundaries are
// unaligned. Vector lanes are independent input positions, never partial sums.
template<class T> class MaxPoolBackwardM200Periodic {
    static constexpr uint32_t CAP = 4096, TILE = 4096, TEMPLATE = 4608, WORDS = 576;
    // M200 vector APIs reserve UB starting at 248 KiB for internal scratch.
    static constexpr uint32_t USER_UB_BYTES = (CAP + TILE) * sizeof(T) +
        (2 * CAP + TILE + 7 * TEMPLATE) * 4 + TILE / 8 + 8 * WORDS * 4;
    static_assert(USER_UB_BYTES <= 248 * 1024, "M200 internal scratch must remain reserved");
public:
    __aicore__ inline void Run(GM_ADDR gradient, GM_ADDR indices, GM_ADDR output,
        const MaxPool2dWithMaskBackwardTilingData& data)
    {
        d = data;
        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradient));
        gi.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        ix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        pipe.InitBuffer(rawG, CAP * sizeof(T));
        pipe.InitBuffer(rawI, TEMPLATE * 4);
        pipe.InitBuffer(grad, CAP * 4);
        pipe.InitBuffer(index, CAP * 4);
        pipe.InitBuffer(acc, TILE * 4);
        pipe.InitBuffer(pos, TEMPLATE * 4);
        pipe.InitBuffer(currentPos, TEMPLATE * 4);
        pipe.InitBuffer(offsets, TEMPLATE * 4);
        pipe.InitBuffer(candidateG, TEMPLATE * 4);
        pipe.InitBuffer(candidateI, TEMPLATE * 4);
        pipe.InitBuffer(out, TILE * sizeof(T));
        pipe.InitBuffer(mask, TILE / 8);
        pipe.InitBuffer(mapping, TEMPLATE * 4);
        pipe.InitBuffer(rangeMask, 8 * WORDS * 4);
        auto rm = rangeMask.Get<uint32_t>();
        Duplicate(rm, uint32_t(0xffffffff), 8 * WORDS);
        Sync<HardEvent::V_S>();
        for (uint32_t j = 0; j < 8; ++j) rm.SetValue(j * WORDS, uint32_t(0xffffffff) << j);
        auto p = pos.Get<float>();
        for (int32_t j = 0; j < 64; ++j) p.SetValue(j, float(j));
        Sync<HardEvent::S_V>();
        for (uint32_t n = 64; n < TEMPLATE; n *= 2) {
            Adds(p[n], p, float(static_cast<int32_t>(n)), Min(n, TEMPLATE - n));
            PipeBarrier<PIPE_V>();
        }
        // Materialize one exact periodic inverse-window map per core. Subsequent
        // tiles consume shifted intervals instead of repeating vector divisions.
        BuildMapping(TEMPLATE);
        const int64_t total = d.planes * d.inputSpatial;
        const int64_t tile = d.tileElements;
        const int64_t tasks = (total + tile - 1) / tile;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t start = task * tile;
            const uint32_t count = Min(tile, total - start);
            const uint32_t outputVc = (count + 63) / 64 * 64;
            auto a = acc.Get<float>();
            Duplicate(a, 0.0f, outputVc);
            for (int64_t plane = start / d.inputSpatial;
                 plane <= (start + count - 1) / d.inputSpatial; ++plane) {
                // Restrict work to the channel intersection. Only the two
                // rounded boundary groups may contain irrelevant lanes.
                const int64_t begin = Max(0, plane * d.inputSpatial - start) / 64 * 64;
                const int64_t endLane = Min(count, (plane + 1) * d.inputSpatial - start);
                const uint32_t vc = (endLane + 63) / 64 * 64 - begin;
                auto a = acc.Get<float>()[begin];
                const int64_t lo = start + begin - plane * d.inputSpatial;
                const int64_t row0 = FloorDiv(lo, d.inputWidth);
                const int64_t row1 = FloorDiv(lo + vc - 1, d.inputWidth);
                const int64_t oh0 = FloorDiv(row0 + d.padH, d.strideH);
                const int64_t oh1 = FloorDiv(row1 + d.padH, d.strideH);
                const int64_t rawBase = plane * d.outputSpatial +
                    (oh0 - d.candidateRows + 1) * d.outputWidth - d.candidateCols;
                const int64_t base = FloorDiv(rawBase, 16) * 16;
                const int64_t end = plane * d.outputSpatial + (oh1 + 1) * d.outputWidth + d.candidateCols;
                const uint32_t cache = (end - base + 63) / 64 * 64;
                auto rg = rawG.Get<T>(); auto ri = rawI.Get<int32_t>();
                auto f = grad.Get<float>(); auto idx = index.Get<float>();
                auto ci = candidateI.Get<float>(); auto cg = candidateG.Get<float>();
                auto cp = currentPos.Get<float>(); auto m = mask.Get<uint8_t>();
                MakeOffsets(lo, row0, base - plane * d.outputSpatial, vc);
                Duplicate(ri, int32_t(-1), cache);
                Duplicate(rg.template ReinterpretCast<uint16_t>(), uint16_t(0), cache * sizeof(T) / 2);
                // Read complete DMA blocks across channel boundaries, but never
                // outside either tensor's real data. Mask other channels below.
                const int64_t qLo = Max(base, 0);
                const int64_t qHi = Min(base + cache, d.planes * d.outputSpatial);
                const bool scalarTail = qHi % (32 / sizeof(T)) != 0;
                if (scalarTail) Sync<HardEvent::V_S>();
                Sync<HardEvent::V_MTE2>();
                Load(ri, ix, base, qLo, qHi);
                Load(rg, go, base, qLo, qHi);
                Sync<HardEvent::MTE2_V>();
                if (scalarTail) Sync<HardEvent::S_V>();
                Cast(idx, ri, RoundMode::CAST_NONE, cache);
                if constexpr (sizeof(T) == 2) Cast(f, rg, RoundMode::CAST_NONE, cache);
                else f = rg.template ReinterpretCast<float>();
                PipeBarrier<PIPE_V>();
                Adds(ci, pos.Get<float>(), float(static_cast<int32_t>(base - plane * d.outputSpatial)), cache);
                PipeBarrier<PIPE_V>();
                CompareScalar(m, ci, 0.0f, CMPMODE::GE, cache);
                PipeBarrier<PIPE_V>();
                Select(idx, m, idx, -2147483648.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, cache);
                PipeBarrier<PIPE_V>();
                CompareScalar(m, ci, float(static_cast<int32_t>(d.outputSpatial)), CMPMODE::LT, cache);
                PipeBarrier<PIPE_V>();
                Select(idx, m, idx, -2147483648.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, cache);
                PipeBarrier<PIPE_V>();
                // Rounded intersections may include p=-1. Other-channel indices
                // use INT32_MIN so their nonzero gradients cannot match those lanes.
                for (int64_t kh = 0; kh < d.candidateRows; ++kh) {
                    for (int64_t kw = 0; kw < d.candidateCols; ++kw) {
                        const uint32_t bias = (kh * d.outputWidth + kw) * 4;
                        Gather(ci, idx, offsets.Get<uint32_t>(), bias, vc);
                        Gather(cg, f, offsets.Get<uint32_t>(), bias, vc);
                        PipeBarrier<PIPE_V>();
                        Compare(m, ci, cp, CMPMODE::EQ, vc);
                        PipeBarrier<PIPE_V>();
                        Select(cg, m, cg, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vc);
                        PipeBarrier<PIPE_V>();
                        Add(a, a, cg, vc);
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
            auto dst = out.Get<T>();
            if constexpr (sizeof(T) == 2) Cast(dst, a, RoundMode::CAST_NONE, outputVc);
            else dst = a.template ReinterpretCast<T>();
            Sync<HardEvent::V_MTE3>();
            // A scalar tail uses an entirely separate 64-byte cache line.
            const uint32_t aligned = count / (64 / sizeof(T)) * (64 / sizeof(T));
            if (aligned) DataCopy(gi[start], dst, aligned);
            Sync<HardEvent::MTE3_S>();
            Sync<HardEvent::V_S>();
            for (uint32_t j = aligned; j < count; ++j) gi.SetValue(start + j, dst.GetValue(j));
            Sync<HardEvent::MTE3_V>();
        }
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE>(gi);
    }
private:
    __aicore__ inline int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }
    __aicore__ inline int64_t Max(int64_t a, int64_t b) { return a > b ? a : b; }
    __aicore__ inline int64_t FloorDiv(int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
    template<HardEvent E> __aicore__ inline void Sync() {
        auto id = static_cast<event_t>(pipe.FetchEventID(E)); SetFlag<E>(id); WaitFlag<E>(id);
    }
    __aicore__ inline void Floor(LocalTensor<float> x, uint32_t count) {
        Cast(offsets.Get<int32_t>(), x, RoundMode::CAST_FLOOR, count);
        PipeBarrier<PIPE_V>();
        Cast(x, offsets.Get<int32_t>(), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void BuildMapping(uint32_t count) {
        auto p = pos.Get<float>(); auto cp = currentPos.Get<float>();
        auto row = candidateI.Get<float>(); auto col = candidateG.Get<float>();
        auto tmp = rawI.Get<float>();
        Adds(cp, p, 0.0f, count);
        Adds(col, p, 0.0f, count);
        PipeBarrier<PIPE_V>();
        Adds(row, col, 0.5f, count); PipeBarrier<PIPE_V>();
        Muls(row, row, 1.0f / float(static_cast<int32_t>(d.inputWidth)), count); PipeBarrier<PIPE_V>();
        Floor(row, count);
        Muls(tmp, row, float(static_cast<int32_t>(d.inputWidth)), count); PipeBarrier<PIPE_V>();
        Sub(col, col, tmp, count);
        Adds(row, row, float(static_cast<int32_t>(d.padH)) + 0.5f, count); PipeBarrier<PIPE_V>();
        Muls(row, row, 1.0f / float(static_cast<int32_t>(d.strideH)), count); PipeBarrier<PIPE_V>();
        Floor(row, count);
        Adds(col, col, float(static_cast<int32_t>(d.padW)) + 0.5f, count); PipeBarrier<PIPE_V>();
        Muls(col, col, 1.0f / float(static_cast<int32_t>(d.strideW)), count); PipeBarrier<PIPE_V>();
        Floor(col, count);
        Muls(row, row, float(static_cast<int32_t>(d.outputWidth)), count); PipeBarrier<PIPE_V>();
        Add(col, col, row, count); PipeBarrier<PIPE_V>();
        Muls(mapping.Get<float>(), col, 4.0f, count);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void MakeOffsets(int64_t lo, int64_t row0, int64_t base, uint32_t count) {
        (void)row0;
        const int64_t period = d.inputWidth * d.strideH;
        const int64_t block = FloorDiv(lo, period);
        const uint32_t phase = lo - block * period;
        const uint32_t shift = phase % 8;
        auto cp = currentPos.Get<float>();
        auto tmp = candidateG.Get<float>();
        const int64_t bias = block * d.outputWidth - base -
            (d.candidateRows - 1) * d.outputWidth - d.candidateCols + 1;
        if (shift == 0) {
            Adds(tmp, mapping.Get<float>()[phase], float(static_cast<int32_t>(bias * 4)), count);
        } else {
            uint64_t retained = 0;
            GatherMask(tmp, mapping.Get<float>()[phase - shift],
                rangeMask.Get<uint32_t>()[shift * WORDS], true, count + shift, {1, 1, 8, 1}, retained);
            PipeBarrier<PIPE_V>();
            Adds(tmp, tmp, float(static_cast<int32_t>(bias * 4)), count);
        }
        Adds(cp, pos.Get<float>(), float(static_cast<int32_t>(lo)), count);
        PipeBarrier<PIPE_V>();
        Cast(offsets.Get<int32_t>(), tmp, RoundMode::CAST_FLOOR, count);
        PipeBarrier<PIPE_V>();
    }
    template<class U> __aicore__ inline void Load(LocalTensor<U> dst, GlobalTensor<U> src,
        int64_t base, int64_t lo, int64_t hi) {
        if (hi <= lo) return;
        constexpr int64_t align = 32 / sizeof(U);
        const int64_t first = Min(hi, (lo + align - 1) / align * align);
        const int64_t last = Max(first, hi / align * align);
        for (int64_t q = lo; q < first; ++q) dst.SetValue(q - base, src.GetValue(q));
        if (last > first) DataCopy(dst[first - base], src[first], last - first);
        for (int64_t q = last; q < hi; ++q) dst.SetValue(q - base, src.GetValue(q));
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> rawG, rawI, grad, index, acc, pos, currentPos, offsets, candidateG, candidateI, out, mask, mapping, rangeMask;
    GlobalTensor<T> go, gi;
    GlobalTensor<int32_t> ix;
    MaxPool2dWithMaskBackwardTilingData d;
};
