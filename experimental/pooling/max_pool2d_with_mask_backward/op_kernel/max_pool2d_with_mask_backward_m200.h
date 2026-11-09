/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#pragma once
#include "kernel_operator.h"
#include "max_pool2d_with_mask_backward_tiling_data.h"
using namespace AscendC;
// A spatial tile owns independent destinations. Candidate offsets are consumed
// in increasing q order; vectorization never reassociates a destination sum.
template<class T> class MaxPoolBackwardM200 {
    static constexpr uint32_t CAP = 8320, TILE = 4096, WORDS = 576;
public:
    __aicore__ inline void Run(GM_ADDR gradient, GM_ADDR indices, GM_ADDR output,
        const MaxPool2dWithMaskBackwardTilingData& d)
    {
        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradient));
        gi.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        ix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        pipe.InitBuffer(rawG, CAP * sizeof(T));
        pipe.InitBuffer(rawI, CAP * 4);
        pipe.InitBuffer(grad, CAP * 4);
        pipe.InitBuffer(index, CAP * 4);
        pipe.InitBuffer(acc, TILE * 4);
        pipe.InitBuffer(pos, TILE * 4);
        pipe.InitBuffer(candidateG, TILE * 4);
        pipe.InitBuffer(candidateI, (TILE + 64) * 4);
        pipe.InitBuffer(out, TILE * sizeof(T));
        pipe.InitBuffer(mask, (TILE + 64) / 8);
        pipe.InitBuffer(rangeMask, 8 * WORDS * 4);
        auto rm = rangeMask.Get<uint32_t>();
        Duplicate(rm, uint32_t(0xffffffff), 8 * WORDS);
        Sync<HardEvent::V_S>();
        for (uint32_t s = 0; s < 8; ++s) rm.SetValue(s * WORDS, uint32_t(0xffffffff) << s);
        // M200 has no vector ArithProgression primitive. Initialize the tile
        // coordinate once per core; Adds supplies each tile's spatial origin.
        auto p = pos.Get<float>();
        for (int32_t j = 0; j < 64; ++j) p.SetValue(j, float(j));
        Sync<HardEvent::S_V>();
        for (uint32_t n = 64; n < TILE; n *= 2) {
            Adds(p[n], p, float(static_cast<int32_t>(n)), n);
            PipeBarrier<PIPE_V>();
        }
        const int64_t tiles = (d.inputSpatial + TILE - 1) / TILE;
        const int64_t halo = d.padH * d.inputWidth + d.padW;
        for (int64_t task = GetBlockIdx(); task < d.planes * tiles; task += GetBlockNum()) {
            const int64_t plane = task / tiles, lo = task % tiles * TILE;
            const uint32_t count = Min(TILE, d.inputSpatial - lo);
            const uint32_t vc = (count + 63) / 64 * 64;
            const int64_t qBase = (lo - halo + 16 * CAP) / 16 * 16 - 16 * CAP;
            const int64_t qEnd = lo + vc + halo;
            const uint32_t cache = (qEnd - qBase + 63) / 64 * 64 + 64;
            const int64_t qLo = qBase < 0 ? 0 : qBase;
            const int64_t qHi = Min(d.outputSpatial, (qEnd + 15) / 16 * 16);
            auto rg = rawG.Get<T>(); auto ri = rawI.Get<int32_t>();
            auto f = grad.Get<float>(); auto idx = index.Get<float>();
            auto a = acc.Get<float>(); auto ci = candidateI.Get<float>();
            auto cg = candidateG.Get<float>(); auto m = mask.Get<uint8_t>();
            Duplicate(ri, int32_t(-1), cache);
            Duplicate(rg.template ReinterpretCast<uint16_t>(), uint16_t(0), cache * sizeof(T) / 2);
            Duplicate(a, 0.0f, vc);
            Sync<HardEvent::V_MTE2>();
            DataCopy(ri[qLo - qBase], ix[plane * d.outputSpatial + qLo], qHi - qLo);
            DataCopy(rg[qLo - qBase], go[plane * d.outputSpatial + qLo], qHi - qLo);
            Sync<HardEvent::MTE2_V>();
            Cast(idx, ri, RoundMode::CAST_NONE, cache);
            if constexpr (sizeof(T) == 2) Cast(f, rg, RoundMode::CAST_NONE, cache);
            else f = rg.template ReinterpretCast<float>();
            // index-q is exact for valid q and indices below 2^24. Move the
            // index predicate before the shift, so only gradients are gathered.
            PipeBarrier<PIPE_V>();
            auto qPos = rawI.Get<float>();
            for (uint32_t off = 0; off < cache; off += TILE)
                Adds(qPos[off], p, float(static_cast<int32_t>(qBase + off)), Min(TILE, cache - off));
            PipeBarrier<PIPE_V>();
            Sub(idx, idx, qPos, cache);
            PipeBarrier<PIPE_V>();
            for (int64_t kh = 0; kh < d.kernelH; ++kh) {
                for (int64_t kw = 0; kw < d.kernelW; ++kw) {
                    const uint32_t offset = lo - halo - qBase + kh * d.outputWidth + kw;
                    const uint32_t shift = offset % 8;
                    const uint32_t first = offset - shift;
                    const float delta = float(static_cast<int32_t>(halo - kh * d.outputWidth - kw));
                    const uint32_t compareCount = (vc + shift + 63) / 64 * 64;
                    CompareScalar(m, idx[first], delta, CMPMODE::EQ, compareCount);
                    PipeBarrier<PIPE_V>();
                    Select(ci, m, f[first], 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, compareCount);
                    PipeBarrier<PIPE_V>();
                    if (shift) {
                        CopyRange(cg, ci, shift, vc);
                        PipeBarrier<PIPE_V>();
                        Add(a, a, cg, vc);
                    } else {
                        Add(a, a, ci, vc);
                    }
                    PipeBarrier<PIPE_V>();
                }
            }
            auto dst = out.Get<T>();
            if constexpr (sizeof(T) == 2) Cast(dst, a, RoundMode::CAST_NONE, vc);
            else dst = a.template ReinterpretCast<T>();
            Sync<HardEvent::V_MTE3>();
            DataCopy(gi[plane * d.inputSpatial + lo], dst, count);
            Sync<HardEvent::MTE3_V>();
        }
    }
private:
    __aicore__ inline int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }
    template<HardEvent E> __aicore__ inline void Sync() {
        auto id = static_cast<event_t>(pipe.FetchEventID(E)); SetFlag<E>(id); WaitFlag<E>(id);
    }
    __aicore__ inline void CopyRange(LocalTensor<float> dst, LocalTensor<float> src,
        uint32_t offset, uint32_t count) {
        const uint32_t shift = offset % 8; uint64_t retained = 0;
        GatherMask(dst, src[offset - shift], rangeMask.Get<uint32_t>()[shift * WORDS],
            true, count + shift, {1, 1, 8, 1}, retained);
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> rawG, rawI, grad, index, acc, pos, candidateG, candidateI, out, mask, rangeMask;
    GlobalTensor<T> go, gi;
    GlobalTensor<int32_t> ix;
};
