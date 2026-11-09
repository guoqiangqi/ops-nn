/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#pragma once
#include "kernel_operator.h"
#include "max_pool2d_with_mask_backward_tiling_data.h"
using namespace AscendC;

// Independent A2 specialization: lanes are consecutive spatial positions,
// not padded channels. Each input belongs to at most two rows and two columns
// of pooling windows. One core owns every contribution to its output block.
template<class T> class MaxPoolBackwardNarrowTall {
    static constexpr uint32_t TILE = 2048;
    static constexpr uint32_t CAPACITY = 2048;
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
        const int64_t tileRows = t.tileElements / t.inputWidth;
        const int64_t blocksPerPlane = (t.inputHeight + tileRows - 1) / tileRows;
        const int64_t tasks = t.planes * blocksPerPlane;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t plane = task / blocksPerPlane;
            const int64_t firstRow = task % blocksPerPlane * tileRows;
            const int64_t lo = firstRow * t.inputWidth;
            const uint32_t count = Min(t.tileElements, t.inputSpatial - lo);
            const uint32_t vectorCount = (count + 63) / 64 * 64;
            const int64_t firstOh = (firstRow + t.padH) / t.strideH;
            const int64_t lastOh = ((lo + vectorCount - 1) / t.inputWidth + t.padH) / t.strideH;
            // One padded column on either side makes all Gather offsets safe.
            const int64_t qBase = (firstOh - 1) * t.outputWidth - 1;
            const int64_t qEnd = (lastOh + 1) * t.outputWidth + 2;
            const uint32_t cacheCount = (qEnd - qBase + 63) / 64 * 64;
            const int64_t qLo = qBase < 0 ? 0 : qBase;
            const int64_t qHi = Min(t.outputSpatial, qEnd);
            MakeOffsets(lo, firstOh, vectorCount);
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
            // Four contributions in increasing q order preserve FP32 rounding.
            // Width >= kernelW ensures a wrapped column cannot select this
            // input column when the supplied argmax belongs to its window.
            for (uint32_t row = 0; row < 2; ++row) {
                for (uint32_t col = 0; col < 2; ++col) {
                    const uint32_t baseBytes = (row * t.outputWidth + col) * 4;
                    Gather(ci, idx, offsetBuf.Get<uint32_t>(), baseBytes, vectorCount);
                    Gather(cg, f, offsetBuf.Get<uint32_t>(), baseBytes, vectorCount);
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
            if constexpr (sizeof(T) == 2) Cast(output, acc, RoundMode::CAST_RINT, vectorCount);
            else output = acc.template ReinterpretCast<T>();
            Sync<HardEvent::V_MTE3>();
            DataCopyExtParams cp{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(gi[plane * t.inputSpatial + lo], output, cp);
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
    // Arguments are non-negative integers below 2^16. The half-unit bias
    // separates the quotient from integer boundaries before CAST_FLOOR.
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
    GlobalTensor<T> go, gi;
    GlobalTensor<int32_t> index;
    MaxPool2dWithMaskBackwardTilingData t;
};
