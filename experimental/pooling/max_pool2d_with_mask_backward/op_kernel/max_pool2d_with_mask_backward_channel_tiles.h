/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#pragma once
#include "kernel_operator.h"
#include "max_pool2d_with_mask_backward_tiling_data.h"
using namespace AscendC;

// The 32-bit TransDataTo5HD address arrangement follows the upstream
// pooling/max_pool3d_grad_with_argmax implementation (Huawei, CANN OSL 2.0).
// Each core owns input row segments, including all their contributions.
// Only the output columns whose windows intersect a segment are cached.
template<class T> class MaxPoolBackwardChannelTiles {
    static constexpr uint32_t NC = 16;
    static constexpr uint32_t SPATIAL = 512;
public:
    __aicore__ inline void Run(GM_ADDR gradOutput, GM_ADDR indices, GM_ADDR gradInput,
        const MaxPool2dWithMaskBackwardTilingData& data)
    {
        t = data;
        go.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradOutput));
        gi.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gradInput));
        index.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));
        pipe.InitBuffer(rawBuf, NC * SPATIAL * 4);
        pipe.InitBuffer(indexBuf, NC * SPATIAL * 4);
        pipe.InitBuffer(gradBuf, NC * SPATIAL * 4);
        pipe.InitBuffer(accBuf, NC * SPATIAL * 4);
        pipe.InitBuffer(posBuf, NC * 256 * 4);
        pipe.InitBuffer(tmpBuf, NC * 256 * 4);
        pipe.InitBuffer(baseBuf, NC * 256 * 4);
        pipe.InitBuffer(maskBuf, NC * 256 / 8);
        auto base = baseBuf.Get<int32_t>();
        Duplicate(base, int32_t(0), NC * 256);
        PipeBarrier<PIPE_V>();
        const int64_t groups = (t.planes + NC - 1) / NC;
        const int64_t widthTiles = (t.inputWidth + t.tileElements - 1) / t.tileElements;
        // Equal task counts do not balance a full-width tile and a small tail.
        // Distribute aligned width units before dividing row tasks among cores.
        const int64_t widthUnits = (t.inputWidth + 15) / 16;
        const int64_t unitsPerTile = widthUnits / widthTiles;
        const int64_t extraUnits = widthUnits % widthTiles;
        const int64_t tasks = groups * widthTiles * t.inputHeight;
        const int64_t tasksPerCore = tasks / GetBlockNum();
        const int64_t extra = tasks % GetBlockNum();
        const int64_t taskBegin = GetBlockIdx() * tasksPerCore + Min(GetBlockIdx(), extra);
        const int64_t taskEnd = taskBegin + tasksPerCore + (GetBlockIdx() < extra);
        int64_t cachedTile = -1, cachedFirst = -1, cachedLast = -1;
        for (int64_t task = taskBegin; task < taskEnd; ++task) {
            const int64_t tile = task / t.inputHeight;
            const int64_t plane = tile / widthTiles * NC;
            const int64_t horizontalTile = tile % widthTiles;
            const int64_t w0 = (horizontalTile * unitsPerTile + Min(horizontalTile, extraUnits)) * 16;
            const int64_t tileWidth = (unitsPerTile + (horizontalTile < extraUnits)) * 16;
            const uint32_t width = Min(tileWidth, t.inputWidth - w0);
            const uint32_t alignedWidth = (width + 15) / 16 * 16;
            const uint32_t alignedBytes = (width * sizeof(T) + 31) / 32 * 32;
            const uint32_t localGap = (alignedWidth * sizeof(T) - alignedBytes) / 32;
            const int64_t ih = task % t.inputHeight;
            const uint32_t nc = Min(NC, t.planes - plane);
            int64_t qFirst = (ih + t.padH) / t.strideH - t.candidateRows + 1;
            const int64_t qLast = Min(t.outputHeight - 1, (ih + t.padH) / t.strideH);
            qFirst = qFirst < 0 ? 0 : qFirst;
            int64_t colFirst = CeilDiv(w0 + t.padW - t.kernelW + 1, t.strideW);
            colFirst = colFirst < 0 ? 0 : colFirst;
            const int64_t colLast = Min(t.outputWidth - 1, (w0 + width - 1 + t.padW) / t.strideW);
            auto acc = accBuf.Get<float>();
            Duplicate(acc, 0.0f, alignedWidth * NC);
            PipeBarrier<PIPE_V>();
            if (qLast >= qFirst && colLast >= colFirst) {
                const uint32_t columns = colLast - colFirst + 1;
                const uint32_t rowPitch = (columns + 15) / 16 * 16;
                auto idx = indexBuf.Get<int32_t>();
                auto grad = gradBuf.Get<float>();
                // Adjacent input rows often use the same output interval.
                // Preserve its transposed representation until the key changes.
                if (tile != cachedTile || qFirst != cachedFirst || qLast != cachedLast) {
                    const uint32_t rows = qLast - qFirst + 1;
                    const uint32_t pitch = rows * rowPitch;
                    auto raw = rawBuf.Get<int32_t>();
                    Duplicate(raw, int32_t(-1), pitch * NC);
                    Sync<HardEvent::V_MTE2>();
                    CopyTile(raw, index, plane, qFirst, colFirst, columns, rows, rowPitch, nc);
                    Sync<HardEvent::MTE2_V>();
                    Transpose(idx, raw, pitch, false);
                    auto gRaw = gradBuf.Get<T>();
                    const uint32_t gPitch = pitch;
                    Duplicate(gRaw.template ReinterpretCast<uint16_t>(), uint16_t(0), gPitch * NC * sizeof(T) / 2);
                    Sync<HardEvent::V_MTE2>();
                    CopyTile(gRaw, go, plane, qFirst, colFirst, columns, rows, rowPitch, nc);
                    Sync<HardEvent::MTE2_V>();
                    auto fRaw = rawBuf.Get<float>();
                    if constexpr (sizeof(T) == 2) Cast(fRaw, gRaw, RoundMode::CAST_NONE, gPitch * NC);
                    else Adds(fRaw, gRaw.template ReinterpretCast<float>(), 0.0f, gPitch * NC);
                    PipeBarrier<PIPE_V>();
                    Transpose(grad, fRaw, gPitch, false);
                    Duplicate(base, static_cast<int32_t>(colFirst * t.strideW - t.padW), NC);
                    PipeBarrier<PIPE_V>();
                    for (uint32_t n = 1; n < columns; n *= 2) {
                        const uint32_t count = Min(n, columns - n);
                        Adds(base[n * NC], base, static_cast<int32_t>(n * t.strideW), count * NC);
                        PipeBarrier<PIPE_V>();
                    }
                    cachedTile = tile;
                    cachedFirst = qFirst;
                    cachedLast = qLast;
                }
                auto pos = posBuf.Get<int32_t>();
                auto tmp = tmpBuf.Get<float>();
                auto mask = maskBuf.Get<uint8_t>();
                // Compare and Select cover whole 64-lane vectors, including
                // the final partial spatial group. Only valid q are stored.
                uint32_t vectorCount = (columns * NC + 63) / 64 * 64;
                // Increasing output rows and descending kernel columns preserve
                // the increasing q order for each input element.
                for (int64_t oh = qFirst; oh <= qLast; ++oh) {
                    const int64_t kh = ih + t.padH - oh * t.strideH;
                    if (kh < 0 || kh >= t.kernelH) continue;
                    const uint32_t row = (oh - qFirst) * rowPitch * NC;
                    for (int64_t kw = t.kernelW - 1; kw >= 0; --kw) {
                        Adds(pos, base, static_cast<int32_t>(ih * t.inputWidth + kw), vectorCount);
                        PipeBarrier<PIPE_V>();
                        Compare(mask, idx[row], pos, CMPMODE::EQ, vectorCount);
                        PipeBarrier<PIPE_V>();
                        Select(tmp, mask, grad[row], 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vectorCount);
                        PipeBarrier<PIPE_V>();
                        int64_t left = CeilDiv(w0 + t.padW - kw, t.strideW) - colFirst;
                        left = left < 0 ? 0 : left;
                        const int64_t right = Min(columns,
                            CeilDiv(w0 + width + t.padW - kw, t.strideW) - colFirst);
                        for (int64_t q = left; q < right; q += 255) {
                            uint8_t repeats = Min(255, right - q);
                            uint32_t dst = ((q + colFirst) * t.strideW - t.padW + kw - w0) * NC;
                            uint8_t stride = t.strideW * NC / 8;
                            Add(acc[dst], acc[dst], tmp[q * NC], NC, repeats, {1, 1, 1, stride, stride, 2});
                        }
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
            auto rawOut = rawBuf.Get<float>();
            Transpose(rawOut, acc, alignedWidth, true);
            // tmpBuf is dead after Select/Add and holds all two-byte output
            // elements. Keep gradBuf intact for the next input row.
            auto out = tmpBuf.Get<T>();
            if constexpr (sizeof(T) == 2) {
                Cast(out, rawOut, RoundMode::CAST_RINT, alignedWidth * NC);
                PipeBarrier<PIPE_V>();
            } else out = rawOut.template ReinterpretCast<T>();
            Sync<HardEvent::V_MTE3>();
            // UB rows stay aligned; only valid bytes are written to compact GM.
            DataCopyExtParams cp{static_cast<uint16_t>(nc), static_cast<uint32_t>(width * sizeof(T)),
                localGap, static_cast<uint32_t>((t.inputSpatial - width) * sizeof(T)), 0};
            DataCopyPad(gi[plane * t.inputSpatial + ih * t.inputWidth + w0], out, cp);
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
    // C++ division truncates toward zero, which is ceiling for a negative
    // numerator and a positive divisor. Positive numerators need adjustment.
    __aicore__ inline int64_t CeilDiv(int64_t value, int64_t divisor)
    {
        return value >= 0 ? (value + divisor - 1) / divisor : value / divisor;
    }
    template<class U> __aicore__ inline void CopyTile(LocalTensor<U> dst, GlobalTensor<U> src,
        int64_t plane, int64_t firstRow, int64_t firstColumn, uint32_t columns,
        uint32_t rows, uint32_t rowPitch, uint32_t nc)
    {
        const uint32_t pitch = rows * rowPitch;
        // Explicit padding may occupy at most 32 bytes. Leave any additional
        // row padding initialized in UB and include it in the destination gap.
        const uint32_t copyPitch = (columns * sizeof(U) + 31) / 32 * (32 / sizeof(U));
        DataCopyExtParams cp{static_cast<uint16_t>(nc), static_cast<uint32_t>(columns * sizeof(U)),
            static_cast<uint32_t>((t.outputSpatial - columns) * sizeof(U)),
            static_cast<uint32_t>((pitch - copyPitch) * sizeof(U) / 32), 0};
        DataCopyPadExtParams<U> pad{true, 0, static_cast<uint8_t>(copyPitch - columns), static_cast<U>(0)};
        for (uint32_t row = 0; row < rows; ++row) {
            const int64_t offset = plane * t.outputSpatial + (firstRow + row) * t.outputWidth + firstColumn;
            DataCopyPad(dst[row * rowPitch], src[offset], cp, pad);
        }
    }
    template<class U> __aicore__ inline void Transpose(LocalTensor<U> dst, LocalTensor<U> src,
        uint32_t spatial, bool inverse)
    {
        uint64_t dstAddr[16], srcAddr[16];
        for (uint32_t i = 0; i < 16; ++i) {
            if (!inverse) {
                srcAddr[i] = reinterpret_cast<uint64_t>(src[i * spatial].GetPhyAddr());
                dstAddr[i] = reinterpret_cast<uint64_t>(dst[i / 2 * NC + i % 2 * 8].GetPhyAddr());
            } else {
                srcAddr[i] = reinterpret_cast<uint64_t>(src[i % 8 * NC + i / 8 * 8].GetPhyAddr());
                dstAddr[i] = reinterpret_cast<uint64_t>(dst[(i % 2 * 8 + i / 2) * spatial].GetPhyAddr());
            }
        }
        TransDataTo5HDParams cp;
        cp.repeatTimes = spatial / 8;
        cp.srcRepStride = cp.repeatTimes == 1 ? 0 : (inverse ? NC : 1);
        cp.dstRepStride = cp.repeatTimes == 1 ? 0 : (inverse ? 1 : NC);
        TransDataTo5HD<int32_t>(dstAddr, srcAddr, cp);
        PipeBarrier<PIPE_V>();
    }
    TPipe pipe;
    TBuf<TPosition::VECCALC> rawBuf, indexBuf, gradBuf, accBuf, posBuf, tmpBuf, baseBuf, maskBuf;
    GlobalTensor<T> go, gi;
    GlobalTensor<int32_t> index;
    MaxPool2dWithMaskBackwardTilingData t;
};
