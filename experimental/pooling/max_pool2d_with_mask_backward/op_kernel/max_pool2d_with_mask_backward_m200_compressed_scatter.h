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
template<class T> class MaxPoolBackwardM200CompressedScatter {
    static constexpr uint32_t TILE = 16384;
    static constexpr uint32_t UPPER = 6016;
    static constexpr uint32_t CAP = 2176;
    static constexpr uint32_t MASK_WORDS = 72;
    static constexpr uint32_t STATES = 2 * (TILE + UPPER);
    static constexpr uint32_t UB_BYTES = (STATES + CAP) * 4 + CAP * 4 +
        4 * CAP * 4 + 2 * (CAP + 64) * 4 + 8 * MASK_WORDS * 4 + 32 + 2048;
    static_assert(UB_BYTES <= 248 * 1024, "Reserve the M200 internal temporary region");
public:
    __aicore__ inline void Run(GM_ADDR gradient, GM_ADDR indices, GM_ADDR output,
        const MaxPool2dWithMaskBackwardTilingData& t)
    {
        const int32_t planes = static_cast<int32_t>(t.planes);
        const int32_t inputSpatial = static_cast<int32_t>(t.inputSpatial);
        const int32_t outputSpatial = static_cast<int32_t>(t.outputSpatial);
        const int32_t inputHeight = static_cast<int32_t>(t.inputHeight);
        const int32_t inputWidth = static_cast<int32_t>(t.inputWidth);
        const int32_t outputHeight = static_cast<int32_t>(t.outputHeight);
        const int32_t outputWidth = static_cast<int32_t>(t.outputWidth);
        const int32_t kernelH = static_cast<int32_t>(t.kernelH);
        const int32_t kernelW = static_cast<int32_t>(t.kernelW);
        const int32_t strideH = static_cast<int32_t>(t.strideH);
        const int32_t strideW = static_cast<int32_t>(t.strideW);
        const int32_t padH = static_cast<int32_t>(t.padH);
        const int32_t padW = static_cast<int32_t>(t.padW);
        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradient));
        ix.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        gi.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        pipe.InitBuffer(stateBuf, (STATES + CAP) * 4);
        pipe.InitBuffer(rawGBuf, CAP * sizeof(T));
        pipe.InitBuffer(rawIBuf, CAP * 4);
        pipe.InitBuffer(offsetBuf, CAP * 4);
        pipe.InitBuffer(positionBuf, CAP * 4);
        pipe.InitBuffer(temporaryBuf, CAP * 4);
        pipe.InitBuffer(originBuf, (CAP + 64) * 4);
        pipe.InitBuffer(rowCorrectionBuf, (CAP + 64) * 4);
        pipe.InitBuffer(rangeMaskBuf, 8 * MASK_WORDS * 4);
        pipe.InitBuffer(outBuf, 32);
        pipe.InitBuffer(mask0Buf, 512);
        pipe.InitBuffer(mask1Buf, 512);
        pipe.InitBuffer(mask2Buf, 512);
        pipe.InitBuffer(mask3Buf, 512);
        Duplicate(rangeMaskBuf.Get<int32_t>(), int32_t(-1), 8 * MASK_WORDS);
        Sync<HardEvent::V_S>();
        for (uint32_t shift = 0; shift < 8; ++shift)
            rangeMaskBuf.Get<int32_t>().SetValue(shift * MASK_WORDS, static_cast<int32_t>(uint32_t(0xffffffff) << shift));
        auto p = positionBuf.Get<float>();
        for (uint32_t j = 0; j < 64; ++j) p.SetValue(j, F(j));
        Sync<HardEvent::S_V>();
        for (uint32_t n = 64; n < CAP; n *= 2) {
            Adds(p[n], p, F(n), Min(n, CAP - n));
            PipeBarrier<PIPE_V>();
        }
        Duplicate(mask0Buf.Get<uint16_t>(), uint16_t(0), 256);
        Duplicate(mask1Buf.Get<uint16_t>(), uint16_t(0), 256);
        Duplicate(mask2Buf.Get<uint16_t>(), uint16_t(0), 256);
        Duplicate(mask3Buf.Get<uint16_t>(), uint16_t(0), 256);
        PipeBarrier<PIPE_V>();
        BuildOrigin(t);
        // The persistent position vector directly denotes unique dummy slots.
        Adds(p, p, F(STATES), CAP);
        PipeBarrier<PIPE_V>();
        const int32_t tile = static_cast<int32_t>(t.tileElements);
        const int32_t tiles = (inputSpatial + tile - 1) / tile;
        const int32_t qTotal = planes * outputSpatial;
        for (int32_t task = GetBlockIdx(); task < planes * tiles; task += GetBlockNum()) {
            const int32_t plane = task / tiles, lo = task % tiles * tile;
            const uint32_t count = Min(tile, inputSpatial - lo);
            const int32_t row0 = lo / inputWidth;
            const int32_t rows = count / inputWidth;
            const int32_t firstOh = Max(0, FloorDiv(row0 + padH - kernelH, strideH) + 1);
            const int32_t lastOh = Min(outputHeight - 1, (row0 + rows - 1 + padH) / strideH);
            auto state = stateBuf.Get<float>();
            auto acc = state;
            const int32_t firstRankRow = (strideH - (row0 + padH) % strideH) % strideH;
            // Physical order is rank0, rank2, rank1, rank3. The upper
            // row ranks contain only the rows with a second candidate.
            Duplicate(state, 0.0f, STATES);
            if (lastOh >= firstOh) {
                const int32_t q = plane * outputSpatial + firstOh * outputWidth;
                const int32_t base = q / 16 * 16;
                const uint32_t shift = q - base;
                const uint32_t sourceCount = (lastOh - firstOh + 1) * outputWidth;
                const uint32_t cache = (shift + sourceCount + 63) / 64 * 64;
                const uint32_t available = Min(cache, qTotal - base);
                auto rg = rawGBuf.Get<T>(); auto ri = rawIBuf.Get<int32_t>();
                auto f = rawIBuf.Get<float>(); auto idx = rawIBuf.Get<float>();
                auto off = offsetBuf.Get<float>(); auto tmp = temporaryBuf.Get<float>();
                auto candidate = temporaryBuf.Get<float>();
                auto m0 = mask0Buf.Get<uint8_t>(); auto m1 = mask1Buf.Get<uint8_t>();
                if (available < cache) {
                    Duplicate(ri, int32_t(-1), cache);
                    Duplicate(rg.template ReinterpretCast<uint16_t>(), uint16_t(0), cache * sizeof(T) / 2);
                }
                Sync<HardEvent::V_MTE2>();
                Load(ri, ix, base, available);
                Load(rg, go, base, available);
                Sync<HardEvent::MTE2_V>();
                if (available % (32 / sizeof(T)) != 0 || available % 8 != 0) Sync<HardEvent::S_V>();
                Cast(idx, ri, RoundMode::CAST_NONE, cache);
                PipeBarrier<PIPE_V>();
                // Decode the argmax displacement within its forward window.
                // For K <= 2*S, rank is 1 precisely when displacement < K-S.
                const uint32_t first = 16 - shift, prefix = first % 8;
                const float origin = F(firstOh * strideH * inputWidth - padH * inputWidth - padW);
                if (prefix) {
                    uint64_t retained = 0;
                    GatherMask(candidate, originBuf.Get<float>()[first - prefix], rangeMaskBuf.Get<uint32_t>()[prefix * MASK_WORDS],
                        true, cache + prefix, {1, 1, 8, 1}, retained);
                    PipeBarrier<PIPE_V>();
                    Adds(candidate, candidate, origin, cache);
                } else Adds(candidate, originBuf.Get<float>()[first], origin, cache);
                PipeBarrier<PIPE_V>();
                Sub(candidate, idx, candidate, cache);
                PipeBarrier<PIPE_V>();
                const int32_t widthFactor = inputWidth & -inputWidth;
                if (kernelW == strideW + 1 && kernelH <= 4 && widthFactor > kernelW) {
                    CompareScalar(mask2Buf.Get<uint8_t>(), candidate,
                        F((kernelH - strideH) * inputWidth), CMPMODE::LT, cache);
                    PipeBarrier<PIPE_V>();
                    auto deltaInt = candidate.template ReinterpretCast<int32_t>();
                    Cast(deltaInt, candidate, RoundMode::CAST_FLOOR, cache);
                    Duplicate(off.template ReinterpretCast<int32_t>(), widthFactor - 1, cache);
                    PipeBarrier<PIPE_V>();
                    And(deltaInt.template ReinterpretCast<uint16_t>(), deltaInt.template ReinterpretCast<uint16_t>(),
                        off.template ReinterpretCast<uint16_t>(), 2 * cache);
                    PipeBarrier<PIPE_V>();
                    Cast(candidate, deltaInt, RoundMode::CAST_NONE, cache);
                    PipeBarrier<PIPE_V>();
                    CompareScalar(mask3Buf.Get<uint8_t>(), candidate, 0.0f, CMPMODE::EQ, cache);
                } else if (kernelW == strideW + 1 && kernelH <= 4) {
                    // Integer window offsets select the first column by equality.
                    // This removes a quotient and both conversion instructions.
                    CompareScalar(mask2Buf.Get<uint8_t>(), candidate,
                        F((kernelH - strideH) * inputWidth), CMPMODE::LT, cache);
                    CompareScalar(mask3Buf.Get<uint8_t>(), candidate, 0.0f, CMPMODE::EQ, cache);
                    PipeBarrier<PIPE_V>();
                    for (int32_t r = 1; r < kernelH; ++r) {
                        CompareScalar(m1, candidate, F(r * inputWidth), CMPMODE::EQ, cache);
                        PipeBarrier<PIPE_V>();
                        Or(mask3Buf.Get<uint16_t>(), mask3Buf.Get<uint16_t>(), mask1Buf.Get<uint16_t>(), 256);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                Adds(off, candidate, 0.5f, cache);
                PipeBarrier<PIPE_V>();
                Muls(off, off, 1.0f / F(inputWidth), cache);
                PipeBarrier<PIPE_V>();
                Cast(off.template ReinterpretCast<int32_t>(), off, RoundMode::CAST_FLOOR, cache);
                PipeBarrier<PIPE_V>();
                Cast(off, off.template ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, cache);
                PipeBarrier<PIPE_V>();
                CompareScalar(mask2Buf.Get<uint8_t>(), off, F(kernelH - strideH), CMPMODE::LT, cache);
                PipeBarrier<PIPE_V>();
                Muls(off, off, F(inputWidth), cache);
                PipeBarrier<PIPE_V>();
                Sub(candidate, candidate, off, cache);
                PipeBarrier<PIPE_V>();
                CompareScalar(mask3Buf.Get<uint8_t>(), candidate, F(kernelW - strideW), CMPMODE::LT, cache);
                }
                PipeBarrier<PIPE_V>();
                const int32_t firstActiveOh = (row0 + firstRankRow + padH) / strideH;
                const float rowBias = F(TILE - firstRankRow * inputWidth +
                    (strideH - 1) * (firstActiveOh - firstOh) * inputWidth);
                if (prefix) {
                    uint64_t retained = 0;
                    GatherMask(off, rowCorrectionBuf.Get<float>()[first - prefix],
                        rangeMaskBuf.Get<uint32_t>()[prefix * MASK_WORDS], true, cache + prefix,
                        {1, 1, 8, 1}, retained);
                    PipeBarrier<PIPE_V>();
                    Adds(off, off, rowBias, cache);
                } else Adds(off, rowCorrectionBuf.Get<float>()[first], rowBias, cache);
                Duplicate(tmp, F(TILE + UPPER), cache);
                PipeBarrier<PIPE_V>();
                Select(off, mask2Buf.Get<uint8_t>(), off, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, cache);
                Select(tmp, mask3Buf.Get<uint8_t>(), tmp, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, cache);
                Adds(idx, idx, -F(lo), cache);
                PipeBarrier<PIPE_V>();
                Add(off, off, tmp, cache);
                CompareScalar(m0, idx, 0.0f, CMPMODE::GE, cache);
                CompareScalar(m1, idx, F(count), CMPMODE::LT, cache);
                CompareScalar(mask2Buf.Get<uint8_t>(), p, F(STATES + shift), CMPMODE::GE, cache);
                CompareScalar(mask3Buf.Get<uint8_t>(), p, F(STATES + shift + sourceCount), CMPMODE::LT, cache);
                PipeBarrier<PIPE_V>();
                Add(off, off, idx, cache);
                Muls(tmp, p, 4.0f, cache);
                And(mask0Buf.Get<uint16_t>(), mask0Buf.Get<uint16_t>(), mask1Buf.Get<uint16_t>(), 256);
                PipeBarrier<PIPE_V>();
                Muls(off, off, 4.0f, cache);
                And(mask0Buf.Get<uint16_t>(), mask0Buf.Get<uint16_t>(), mask2Buf.Get<uint16_t>(), 256);
                PipeBarrier<PIPE_V>();
                And(mask0Buf.Get<uint16_t>(), mask0Buf.Get<uint16_t>(), mask3Buf.Get<uint16_t>(), 256);
                PipeBarrier<PIPE_V>();
                Select(off, m0, off, tmp, SELMODE::VSEL_TENSOR_TENSOR_MODE, cache);
                PipeBarrier<PIPE_V>();
                ri = off.template ReinterpretCast<int32_t>();
                Cast(ri, off, RoundMode::CAST_FLOOR, cache);
                if constexpr (sizeof(T) == 2) Cast(f, rg, RoundMode::CAST_NONE, cache);
                else f = rg.template ReinterpretCast<float>();
                PipeBarrier<PIPE_V>();
                Adds(f, f, 0.0f, cache);
                PipeBarrier<PIPE_V>();
                Scatter(state, f, ri.template ReinterpretCast<uint32_t>(), 0, cache);
                PipeBarrier<PIPE_V>();
            } else {
                // A final input-row tile may have no contributing windows.
                PipeBarrier<PIPE_V>();
            }
            // Restore ascending logical rank, independently of physical layout.
            Add(acc, acc, state[TILE + UPPER], count);
            PipeBarrier<PIPE_V>();
            for (uint32_t rank = 2; rank < 4; ++rank) {
                const int32_t rankStart = rank == 2 ? TILE : 2 * TILE + UPPER;
                int32_t compressedRow = 0;
                for (int32_t row = firstRankRow; row < rows; row += strideH, ++compressedRow) {
                    const int32_t start = row * inputWidth;
                    Add(acc[start], acc[start], state[rankStart + compressedRow * inputWidth], inputWidth);
                }
                PipeBarrier<PIPE_V>();
            }
            auto out = outBuf.Get<T>();
            if constexpr (sizeof(T) == 2) Cast(out, acc, RoundMode::CAST_NONE, count);
            else out = acc.template ReinterpretCast<T>();
            Sync<HardEvent::V_MTE3>();
            DataCopy(gi[plane * inputSpatial + lo], out, count);
            Sync<HardEvent::MTE3_V>();
        }
    }
private:
    __aicore__ inline void BuildOrigin(const MaxPool2dWithMaskBackwardTilingData& t) {
        auto p = positionBuf.Get<float>();
        auto q = temporaryBuf.Get<float>();
        auto row = offsetBuf.Get<float>();
        auto ints = rawIBuf.Get<int32_t>();
        for (uint32_t start = 0; start < CAP + 64; start += CAP) {
            const uint32_t count = Min(CAP, CAP + 64 - start);
            Adds(q, p, F(start) - 16.0f, count); PipeBarrier<PIPE_V>();
            Adds(row, q, 0.5f, count); PipeBarrier<PIPE_V>();
            Muls(row, row, 1.0f / F(t.outputWidth), count); PipeBarrier<PIPE_V>();
            Cast(ints, row, RoundMode::CAST_FLOOR, count); PipeBarrier<PIPE_V>();
            Cast(row, ints, RoundMode::CAST_NONE, count); PipeBarrier<PIPE_V>();
            Muls(rowCorrectionBuf.Get<float>()[start], row,
                -F((t.strideH - 1) * t.inputWidth), count);
            PipeBarrier<PIPE_V>();
            Muls(row, row, F(t.strideH * t.inputWidth - t.strideW * t.outputWidth), count);
            Muls(q, q, F(t.strideW), count); PipeBarrier<PIPE_V>();
            Add(originBuf.Get<float>()[start], row, q, count); PipeBarrier<PIPE_V>();
        }
    }
    __aicore__ inline float F(int32_t value) { return float(static_cast<int32_t>(value)); }
    __aicore__ inline int32_t Min(int32_t a, int32_t b) { return a < b ? a : b; }
    __aicore__ inline int32_t Max(int32_t a, int32_t b) { return a > b ? a : b; }
    __aicore__ inline int32_t FloorDiv(int32_t a, int32_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
    template<HardEvent E> __aicore__ inline void Sync() {
        auto id = static_cast<event_t>(pipe.FetchEventID(E)); SetFlag<E>(id); WaitFlag<E>(id);
    }
    template<class U> __aicore__ inline void Load(LocalTensor<U> dst, GlobalTensor<U> src,
        int32_t base, uint32_t count) {
        const uint32_t aligned = count / (32 / sizeof(U)) * (32 / sizeof(U));
        if (aligned) DataCopy(dst, src[base], aligned);
        if (aligned < count) {
            Sync<HardEvent::MTE2_S>();
            for (uint32_t j = aligned; j < count; ++j) dst.SetValue(j, src.GetValue(base + j));
        }
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> stateBuf, rawGBuf, rawIBuf, offsetBuf,
        positionBuf, temporaryBuf, originBuf, rowCorrectionBuf, rangeMaskBuf, outBuf, mask0Buf, mask1Buf, mask2Buf, mask3Buf;
    GlobalTensor<T> go, gi;
    GlobalTensor<int32_t> ix;
};
