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
template<class T, bool UNIT_STRIDE = false> class MaxPoolBackwardM200General {
    static constexpr uint32_t CAP = UNIT_STRIDE ? 8320 : 8192, TILE = UNIT_STRIDE ? 4096 : 2048, WORDS = 576;
public:
    __aicore__ inline void Run(GM_ADDR gradient, GM_ADDR indices, GM_ADDR output,
        const MaxPool2dWithMaskBackwardTilingData& data)
    {
        d = data;
        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradient));
        gi.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        ix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        pipe.InitBuffer(rawG, CAP * sizeof(T));
        pipe.InitBuffer(rawI, CAP * 4);
        pipe.InitBuffer(grad, CAP * 4);
        pipe.InitBuffer(index, CAP * 4);
        pipe.InitBuffer(acc, TILE * 4);
        pipe.InitBuffer(pos, TILE * 4);
        if constexpr (!UNIT_STRIDE) {
            pipe.InitBuffer(currentPos, TILE * 4);
            pipe.InitBuffer(offsets, TILE * 4);
        } else {
            pipe.InitBuffer(rangeMask, 8 * WORDS * 4);
            auto rm = rangeMask.Get<uint32_t>();
            Duplicate(rm, uint32_t(0xffffffff), 8 * WORDS);
            Sync<HardEvent::V_S>();
            for (uint32_t shift = 0; shift < 8; ++shift)
                rm.SetValue(shift * WORDS, uint32_t(0xffffffff) << shift);
        }
        pipe.InitBuffer(candidateG, TILE * 4);
        pipe.InitBuffer(candidateI, (TILE + 64) * 4);
        pipe.InitBuffer(out, TILE * sizeof(T));
        pipe.InitBuffer(mask, (TILE + 64) / 8);
        auto p = pos.Get<float>();
        for (int32_t j = 0; j < 64; ++j) p.SetValue(j, float(j));
        Sync<HardEvent::S_V>();
        for (uint32_t n = 64; n < TILE; n *= 2) {
            Adds(p[n], p, float(static_cast<int32_t>(n)), n);
            PipeBarrier<PIPE_V>();
        }
        const int64_t total = d.planes * d.inputSpatial;
        const int64_t tasks = (total + TILE - 1) / TILE;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t start = task * TILE;
            const uint32_t count = Min(TILE, total - start);
            const uint32_t vc = (count + 63) / 64 * 64;
            auto a = acc.Get<float>();
            Duplicate(a, 0.0f, vc);
            for (int64_t plane = start / d.inputSpatial;
                 plane <= (start + count - 1) / d.inputSpatial; ++plane) {
                const int64_t lo = start - plane * d.inputSpatial;
                const int64_t row0 = FloorDiv(lo, d.inputWidth);
                const int64_t row1 = FloorDiv(lo + vc - 1, d.inputWidth);
                const int64_t oh0 = FloorDiv(row0 + d.padH, d.strideH);
                const int64_t oh1 = FloorDiv(row1 + d.padH, d.strideH);
                const int64_t halo = d.padH * d.inputWidth + d.padW;
                const int64_t rawBase = UNIT_STRIDE ? start - halo : plane * d.outputSpatial +
                    (oh0 - d.candidateRows + 1) * d.outputWidth - d.candidateCols;
                const int64_t base = FloorDiv(rawBase, 16) * 16;
                const int64_t end = UNIT_STRIDE ? start + vc + halo :
                    plane * d.outputSpatial + (oh1 + 1) * d.outputWidth + d.candidateCols;
                const uint32_t cache = (end - base + 63) / 64 * 64 + (UNIT_STRIDE ? 64 : 0);
                auto rg = rawG.Get<T>(); auto ri = rawI.Get<int32_t>();
                auto f = grad.Get<float>(); auto idx = index.Get<float>();
                auto ci = candidateI.Get<float>(); auto cg = candidateG.Get<float>();
                auto m = mask.Get<uint8_t>();
                if constexpr (!UNIT_STRIDE) MakeOffsets(lo, row0, base - plane * d.outputSpatial, vc);
                Duplicate(ri, int32_t(-1), cache);
                Duplicate(rg.template ReinterpretCast<uint16_t>(), uint16_t(0), cache * sizeof(T) / 2);
                Sync<HardEvent::V_S>();
                Sync<HardEvent::V_MTE2>();
                const int64_t qLo = Max(base, plane * d.outputSpatial);
                const int64_t qHi = Min(end, (plane + 1) * d.outputSpatial);
                Load(ri, ix, base, qLo, qHi);
                Load(rg, go, base, qLo, qHi);
                Sync<HardEvent::MTE2_V>();
                Sync<HardEvent::S_V>();
                Cast(idx, ri, RoundMode::CAST_NONE, cache);
                if constexpr (sizeof(T) == 2) Cast(f, rg, RoundMode::CAST_NONE, cache);
                else f = rg.template ReinterpretCast<float>();
                PipeBarrier<PIPE_V>();
                if constexpr (UNIT_STRIDE) {
                    auto qp = rawI.Get<float>();
                    const int64_t qBase = base - plane * d.outputSpatial;
                    for (uint32_t off = 0; off < cache; off += TILE) {
                        Adds(qp[off], p, float(static_cast<int32_t>(qBase + off)), Min(TILE, cache - off));
                    }
                    PipeBarrier<PIPE_V>();
                    Sub(idx, idx, qp, cache);
                    PipeBarrier<PIPE_V>();
                    for (int64_t kh = 0; kh < d.kernelH; ++kh) {
                        for (int64_t kw = 0; kw < d.kernelW; ++kw) {
                            const uint32_t off = lo - halo - qBase + kh * d.outputWidth + kw;
                            const uint32_t shift = off % 8, first = off - shift;
                            const float delta = float(static_cast<int32_t>(halo - kh * d.outputWidth - kw));
                            const uint32_t compareCount = (vc + shift + 63) / 64 * 64;
                            CompareScalar(m, idx[first], delta, CMPMODE::EQ, compareCount);
                            PipeBarrier<PIPE_V>();
                            Select(ci, m, f[first], 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, compareCount);
                            PipeBarrier<PIPE_V>();
                            if (shift) {
                                uint64_t retained = 0;
                                GatherMask(cg, ci, rangeMask.Get<uint32_t>()[shift * WORDS],
                                    true, vc + shift, {1, 1, 8, 1}, retained);
                                PipeBarrier<PIPE_V>();
                                Add(a, a, cg, vc);
                            } else Add(a, a, ci, vc);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                } else {
                    auto cp = currentPos.Get<float>();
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
            }
            auto dst = out.Get<T>();
            if constexpr (sizeof(T) == 2) Cast(dst, a, RoundMode::CAST_NONE, vc);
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
    __aicore__ inline void MakeOffsets(int64_t lo, int64_t row0, int64_t base, uint32_t count) {
        auto p = pos.Get<float>(); auto cp = currentPos.Get<float>();
        auto row = candidateI.Get<float>(); auto col = candidateG.Get<float>();
        auto tmp = rawI.Get<float>();
        Adds(cp, p, float(static_cast<int32_t>(lo)), count);
        Adds(col, p, float(static_cast<int32_t>(lo - row0 * d.inputWidth)), count);
        PipeBarrier<PIPE_V>();
        Adds(row, col, 0.5f, count); PipeBarrier<PIPE_V>();
        Muls(row, row, 1.0f / float(static_cast<int32_t>(d.inputWidth)), count); PipeBarrier<PIPE_V>();
        Floor(row, count);
        Muls(tmp, row, float(static_cast<int32_t>(d.inputWidth)), count); PipeBarrier<PIPE_V>();
        Sub(col, col, tmp, count);
        Adds(row, row, float(static_cast<int32_t>(row0 + d.padH)) + 0.5f, count); PipeBarrier<PIPE_V>();
        Muls(row, row, 1.0f / float(static_cast<int32_t>(d.strideH)), count); PipeBarrier<PIPE_V>();
        Floor(row, count);
        Adds(col, col, float(static_cast<int32_t>(d.padW)) + 0.5f, count); PipeBarrier<PIPE_V>();
        Muls(col, col, 1.0f / float(static_cast<int32_t>(d.strideW)), count); PipeBarrier<PIPE_V>();
        Floor(col, count);
        Muls(row, row, float(static_cast<int32_t>(d.outputWidth)), count); PipeBarrier<PIPE_V>();
        Add(col, col, row, count); PipeBarrier<PIPE_V>();
        Adds(col, col, float(static_cast<int32_t>(-base - (d.candidateRows - 1) * d.outputWidth - d.candidateCols + 1)), count); PipeBarrier<PIPE_V>();
        Muls(col, col, 4.0f, count); PipeBarrier<PIPE_V>();
        Cast(offsets.Get<int32_t>(), col, RoundMode::CAST_FLOOR, count); PipeBarrier<PIPE_V>();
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
    TBuf<TPosition::VECCALC> rawG, rawI, grad, index, acc, pos, currentPos, offsets, candidateG, candidateI, out, mask, rangeMask;
    GlobalTensor<T> go, gi;
    GlobalTensor<int32_t> ix;
    MaxPool2dWithMaskBackwardTilingData d;
};
