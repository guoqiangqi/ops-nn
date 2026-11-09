/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#pragma once
#include "kernel_operator.h"
#include "max_pool2d_with_mask_backward_tiling_data.h"
using namespace AscendC;

template<class T, bool UNIT_STRIDE = true, uint32_t TILE_SIZE = 2048> class MaxPoolBackwardVector {
    static constexpr uint32_t CAPACITY = 8192;
    static constexpr uint32_t TILE = TILE_SIZE;
    static constexpr uint32_t RANGE_WORDS = TILE > 2048 ? (TILE + 7 + 255) / 256 * 8 : 80;
public:
    __aicore__ inline void Run(GM_ADDR gradOutput, GM_ADDR indices, GM_ADDR gradInput,
        const MaxPool2dWithMaskBackwardTilingData& data)
    {
        t = data;
        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradOutput));
        gi.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradInput));
        index.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        pipe.InitBuffer(goBuf, CAPACITY * sizeof(T));
        pipe.InitBuffer(floatBuf, CAPACITY * sizeof(float));
        pipe.InitBuffer(indexBuf, CAPACITY * sizeof(int32_t));
        pipe.InitBuffer(accBuf, TILE * sizeof(float));
        pipe.InitBuffer(outBuf, TILE * sizeof(T));
        pipe.InitBuffer(posBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(offsetBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(candidateIndexBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(candidateGradBuf, TILE * sizeof(float));
        pipe.InitBuffer(maskBuf, TILE / 8);
        pipe.InitBuffer(rangeMaskBuf, 8 * RANGE_WORDS * sizeof(uint32_t));
        auto rangeMask = rangeMaskBuf.Get<uint32_t>();
        Duplicate(rangeMask, uint32_t(0xffffffff), 8 * RANGE_WORDS);
        Sync<HardEvent::V_S>();
        for (uint32_t shift = 0; shift < 8; ++shift) {
            rangeMask.SetValue(shift * RANGE_WORDS, uint32_t(0xffffffff) << shift);
        }
        Sync<HardEvent::S_V>();
        if constexpr (!UNIT_STRIDE) {
            mapPeriod = t.strideH <= (CAPACITY - TILE - 64) / t.inputWidth ?
                t.inputWidth * t.strideH : 0;
            useMap = mapPeriod > 0 &&
                t.planes * t.inputSpatial / (t.tileElements * GetBlockNum()) >= 4;
            if (useMap) {
                pipe.InitBuffer(mapBuf, CAPACITY * sizeof(int32_t));
                BuildMap();
            }
        }
        auto offsets = offsetBuf.Get<int32_t>();
        if constexpr (UNIT_STRIDE) {
            ArithProgression(offsets, int32_t(0), int32_t(4), TILE);
            PipeBarrier<PIPE_V>();
        }
        const int64_t total = t.planes * t.inputSpatial;
        const int64_t tasks = (total + t.tileElements - 1) / t.tileElements;
        const int64_t halo = t.padH * t.inputWidth + t.padW;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t start = task * t.tileElements;
            const int64_t end = Min(total, start + t.tileElements);
            // Channel segments stay within a globally aligned tile owned by one core.
            for (int64_t begin = start; begin < end;) {
                const int64_t plane = begin / t.inputSpatial;
                const int64_t lo = begin % t.inputSpatial;
                const int64_t hi = Min(t.inputSpatial, end - plane * t.inputSpatial);
                const uint32_t count = hi - lo;
                const uint32_t vectorCount = (count + 63) / 64 * 64;
                int64_t qBase, qEnd;
                if constexpr (UNIT_STRIDE) {
                    qBase = lo - halo;
                    qEnd = lo + vectorCount + halo;
                } else {
                    const int64_t firstOh = (lo / t.inputWidth + t.padH) / t.strideH;
                    const int64_t lastOh = ((lo + vectorCount - 1) / t.inputWidth + t.padH) / t.strideH;
                    qBase = (firstOh - t.candidateRows + 1) * t.outputWidth - t.candidateCols + 1;
                    qEnd = (lastOh + 1) * t.outputWidth + t.candidateCols;
                    MakeOffsets(lo, firstOh, vectorCount);
                }
                const uint32_t cacheCount = (qEnd - qBase + 63) / 64 * 64;
                const int64_t qLo = qBase < 0 ? 0 : qBase;
                const int64_t qHi = Min(t.outputSpatial, qEnd);
                auto g = goBuf.Get<T>();
                auto f = floatBuf.Get<float>();
                auto idx = indexBuf.Get<int32_t>();
                auto acc = accBuf.Get<float>();
                auto pos = posBuf.Get<int32_t>();
                auto ci = candidateIndexBuf.Get<int32_t>();
                auto cg = candidateGradBuf.Get<float>();
                auto mask = maskBuf.Get<uint8_t>();
                Duplicate(idx, int32_t(-1), cacheCount);
                Duplicate(g.template ReinterpretCast<uint16_t>(), uint16_t(0), cacheCount * sizeof(T) / 2);
                Duplicate(acc, 0.0f, vectorCount);
                ArithProgression(pos, static_cast<int32_t>(lo), int32_t(1), vectorCount);
                Sync<HardEvent::V_MTE2>();
                if (qHi > qLo) {
                    CopyInput(idx, index, plane * t.outputSpatial + qLo, qLo - qBase, qHi - qLo, int32_t(-1));
                    CopyInput(g, go, plane * t.outputSpatial + qLo, qLo - qBase, qHi - qLo, static_cast<T>(0));
                }
                Sync<HardEvent::MTE2_V>();
                if constexpr (sizeof(T) == 2) {
                    Cast(f, g, RoundMode::CAST_NONE, cacheCount);
                    PipeBarrier<PIPE_V>();
                } else {
                    f = g.template ReinterpretCast<float>();
                }
                // Increasing kh/kw visits contributing q in increasing flattened order.
                const int64_t rows = UNIT_STRIDE ? t.kernelH : t.candidateRows;
                const int64_t cols = UNIT_STRIDE ? t.kernelW : t.candidateCols;
                for (int64_t kh = 0; kh < rows; ++kh) {
                    for (int64_t kw = 0; kw < cols; ++kw) {
                        const uint32_t baseBytes = (kh * t.outputWidth + kw) * sizeof(float);
                        if constexpr (UNIT_STRIDE) {
                            CopyRange(ci, idx, baseBytes / sizeof(float), vectorCount);
                            CopyRange(cg, f, baseBytes / sizeof(float), vectorCount);
                        } else {
                            Gather(ci, idx, offsets.template ReinterpretCast<uint32_t>(), baseBytes, vectorCount);
                            Gather(cg, f, offsets.template ReinterpretCast<uint32_t>(), baseBytes, vectorCount);
                        }
                        PipeBarrier<PIPE_V>();
                        Compare(mask, ci, pos, CMPMODE::EQ, vectorCount);
                        PipeBarrier<PIPE_V>();
                        Select(cg, mask, cg, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vectorCount);
                        PipeBarrier<PIPE_V>();
                        Add(acc, acc, cg, vectorCount);
                        PipeBarrier<PIPE_V>();
                    }
                }
                auto output = outBuf.Get<T>();
                if constexpr (sizeof(T) == 2) {
                    Cast(output, acc, RoundMode::CAST_RINT, vectorCount);
                } else {
                    output = acc.template ReinterpretCast<T>();
                }
                Sync<HardEvent::V_MTE3>();
                DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
                DataCopyPad(gi[begin], output, cp);
                Sync<HardEvent::MTE3_V>();
                begin = plane * t.inputSpatial + hi;
            }
        }
    }
private:
    __aicore__ inline int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }
    template<HardEvent E> __aicore__ inline void Sync()
    {
        auto id = static_cast<event_t>(pipe.FetchEventID(E));
        SetFlag<E>(id); WaitFlag<E>(id);
    }
    // Inputs to this operation are non-negative integers below 2^16. Adding
    // 0.5 before division keeps the exact quotient away from integer boundaries
    // by much more than the two FP32 rounding errors, including at multiples.
    __aicore__ inline void FloorDivide(LocalTensor<int32_t> values, LocalTensor<float> scratch,
        int64_t divisor, uint32_t count)
    {
        Cast(scratch, values, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Adds(scratch, scratch, 0.5f, count);
        PipeBarrier<PIPE_V>();
        Muls(scratch, scratch, 1.0f / static_cast<float>(divisor), count);
        PipeBarrier<PIPE_V>();
        Cast(values, scratch, RoundMode::CAST_FLOOR, count);
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void MakeOffsets(int64_t lo, int64_t firstOh, uint32_t count)
    {
        if (useMap) {
            const uint32_t phase = (lo + t.padH * t.inputWidth) % mapPeriod;
            CopyRange(offsetBuf.Get<int32_t>(), mapBuf.Get<int32_t>(), phase, count);
            PipeBarrier<PIPE_V>();
            return;
        }
        auto col = offsetBuf.Get<int32_t>();
        auto row = candidateIndexBuf.Get<int32_t>();
        auto scratch = candidateGradBuf.Get<float>();
        auto tmp = accBuf.Get<int32_t>();
        ArithProgression(col, static_cast<int32_t>(lo % t.inputWidth), int32_t(1), count);
        PipeBarrier<PIPE_V>();
        Adds(row, col, int32_t(0), count);
        PipeBarrier<PIPE_V>();
        FloorDivide(row, scratch, t.inputWidth, count);
        Muls(tmp, row, static_cast<int32_t>(t.inputWidth), count);
        PipeBarrier<PIPE_V>();
        Sub(col, col, tmp, count);
        Adds(row, row, static_cast<int32_t>(lo / t.inputWidth + t.padH), count);
        PipeBarrier<PIPE_V>();
        Adds(col, col, static_cast<int32_t>(t.padW), count);
        PipeBarrier<PIPE_V>();
        FloorDivide(row, scratch, t.strideH, count);
        FloorDivide(col, scratch, t.strideW, count);
        Adds(row, row, -static_cast<int32_t>(firstOh), count);
        PipeBarrier<PIPE_V>();
        Muls(row, row, static_cast<int32_t>(t.outputWidth), count);
        PipeBarrier<PIPE_V>();
        Add(col, col, row, count);
        PipeBarrier<PIPE_V>();
        Muls(col, col, int32_t(4), count);
        PipeBarrier<PIPE_V>();
    }
    // GatherMask compacts a contiguous range after skipping at most seven
    // leading elements. Both tensor addresses remain 32-byte aligned, and
    // the counter includes the skipped prefix so exactly count values remain.
    template<class U> __aicore__ inline void CopyRange(LocalTensor<U> dst,
        LocalTensor<U> src, uint32_t offset, uint32_t count)
    {
        const uint32_t shift = offset % 8;
        uint64_t retained = 0;
        GatherMask(dst, src[offset - shift], rangeMaskBuf.Get<uint32_t>()[shift * RANGE_WORDS],
            true, count + shift, {1, 1, 8, 0}, retained);
    }
    // The inverse-window map repeats every strideH input rows. Store one
    // period plus a tile so every phase can be gathered contiguously. This
    // table depends only on geometry and is reused by all tiles on this core.
    __aicore__ inline void BuildMap()
    {
        const uint32_t length = (mapPeriod + TILE + 63) / 64 * 64;
        auto row = candidateIndexBuf.Get<int32_t>();
        auto scratch = candidateGradBuf.Get<float>();
        auto tmp = accBuf.Get<int32_t>();
        for (uint32_t start = 0; start < length; start += TILE) {
            const uint32_t count = Min(TILE, length - start);
            auto col = mapBuf.Get<int32_t>()[start];
            ArithProgression(col, static_cast<int32_t>(start), int32_t(1), count);
            PipeBarrier<PIPE_V>();
            Adds(row, col, int32_t(0), count);
            PipeBarrier<PIPE_V>();
            FloorDivide(row, scratch, t.inputWidth, count);
            Muls(tmp, row, static_cast<int32_t>(t.inputWidth), count);
            PipeBarrier<PIPE_V>();
            Sub(col, col, tmp, count);
            PipeBarrier<PIPE_V>();
            Adds(col, col, static_cast<int32_t>(t.padW), count);
            PipeBarrier<PIPE_V>();
            FloorDivide(row, scratch, t.strideH, count);
            FloorDivide(col, scratch, t.strideW, count);
            Muls(row, row, static_cast<int32_t>(t.outputWidth), count);
            PipeBarrier<PIPE_V>();
            Add(col, col, row, count);
            PipeBarrier<PIPE_V>();
            Muls(col, col, int32_t(4), count);
            PipeBarrier<PIPE_V>();
        }
    }
    template<class U> __aicore__ inline void CopyInput(LocalTensor<U> dst, GlobalTensor<U> src,
        int64_t srcOffset, uint32_t dstOffset, uint32_t count, U padValue)
    {
        constexpr uint32_t align = 32 / sizeof(U);
        const uint32_t aligned = dstOffset / align * align;
        DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(U)), 0, 0, 0};
        DataCopyPadExtParams<U> pad{true, static_cast<uint8_t>(dstOffset - aligned),
            static_cast<uint8_t>((align - (dstOffset - aligned + count) % align) % align), padValue};
        DataCopyPad(dst[aligned], src[srcOffset], cp, pad);
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> goBuf, floatBuf, indexBuf, accBuf, outBuf, posBuf, offsetBuf;
    TBuf<TPosition::VECCALC> candidateIndexBuf, candidateGradBuf, maskBuf;
    TBuf<TPosition::VECCALC> mapBuf;
    TBuf<TPosition::VECCALC> rangeMaskBuf;
    int64_t mapPeriod = 0;
    bool useMap = false;
    GlobalTensor<T> go, gi;
    GlobalTensor<int32_t> index;
    MaxPool2dWithMaskBackwardTilingData t;
};
