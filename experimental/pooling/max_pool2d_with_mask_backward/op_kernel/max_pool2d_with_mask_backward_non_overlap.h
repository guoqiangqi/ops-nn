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
template<class T, bool ROW_BATCH = false> class MaxPoolBackwardNonOverlap {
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
        const int64_t groups = (t.planes + NC - 1) / NC;
        const int64_t widthTiles = (t.inputWidth + SPATIAL - 1) / SPATIAL;
        const int64_t widthUnits = (t.inputWidth + 15) / 16;
        const int64_t unitsPerTile = widthUnits / widthTiles;
        const int64_t extraUnits = widthUnits % widthTiles;
        uint32_t cacheSpatial = SPATIAL;
        uint32_t batchCapacity = 1;
        uint32_t workSpatial = SPATIAL;
        if constexpr (ROW_BATCH) {
            cacheSpatial = (unitsPerTile + (extraUnits > 0)) * 16;
            const int64_t cacheBytes = cacheSpatial * NC * 4;
            const int64_t available = ((180 * 1024 - 3 * cacheBytes - cacheSpatial * NC / 8 - 256) /
                (2 * NC * 4) - 16) / 16 * 16;
            batchCapacity = Min(t.strideH, Min(1008, available) / cacheSpatial);
            // Per-row vector tails may extend beyond the compact batch extent.
            workSpatial = batchCapacity * cacheSpatial + 16;
        }
        pipe.InitBuffer(rawBuf, NC * workSpatial * 4);
        pipe.InitBuffer(indexBuf, NC * cacheSpatial * 4);
        pipe.InitBuffer(gradBuf, NC * cacheSpatial * 4);
        pipe.InitBuffer(accBuf, NC * workSpatial * 4);
        pipe.InitBuffer(baseBuf, NC * cacheSpatial * 4);
        pipe.InitBuffer(maskBuf, NC * cacheSpatial / 8);
        pipe.InitBuffer(zeroBuf, 64 * 4);
        auto zero = zeroBuf.Get<float>();
        Duplicate(zero, 0.0f, 64);
        PipeBarrier<PIPE_V>();
        const int64_t tasks = groups * widthTiles * t.inputHeight;
        const int64_t tasksPerCore = tasks / GetBlockNum();
        const int64_t extra = tasks % GetBlockNum();
        const int64_t taskBegin = GetBlockIdx() * tasksPerCore + Min(GetBlockIdx(), extra);
        const int64_t taskEnd = taskBegin + tasksPerCore + (GetBlockIdx() < extra);
        int64_t cachedTile = -1, cachedRow = -1;
        for (int64_t tile = taskBegin / t.inputHeight; tile * t.inputHeight < taskEnd; ++tile) {
            const int64_t tileBegin = tile * t.inputHeight;
            const int64_t rowBegin = taskBegin > tileBegin ? taskBegin - tileBegin : 0;
            const int64_t rowEnd = Min(t.inputHeight, taskEnd - tileBegin);
            const int64_t plane = tile / widthTiles * NC;
            const int64_t horizontalTile = tile % widthTiles;
            const int64_t w0 = (horizontalTile * unitsPerTile + Min(horizontalTile, extraUnits)) * 16;
            const int64_t tileWidth = (unitsPerTile + (horizontalTile < extraUnits)) * 16;
            const uint32_t width = Min(tileWidth, t.inputWidth - w0);
            const uint32_t alignedWidth = (width + 15) / 16 * 16;
            const uint32_t nc = Min(NC, t.planes - plane);
            int64_t colFirst = CeilDiv(w0 + t.padW - t.kernelW + 1, t.strideW);
            colFirst = colFirst < 0 ? 0 : colFirst;
            const int64_t colLast = Min(t.outputWidth - 1, (w0 + width - 1 + t.padW) / t.strideW);
            for (int64_t ih = rowBegin; ih < rowEnd;) {
                const int64_t oh = (ih + t.padH) / t.strideH;
                const int64_t kh = (ih + t.padH) % t.strideH;
                uint32_t batchRows = 1;
                if constexpr (ROW_BATCH) {
                    batchRows = Min(batchCapacity, Min(rowEnd - ih, t.strideH - kh));
                }
                // Whole rows are compact in GM. Horizontal tiles retain aligned
                // UB row pitches so every row remains a legal DataCopyPad source.
                const uint32_t rowPitch = ROW_BATCH && widthTiles == 1 ? width : alignedWidth;
                const uint32_t outputSpan = ROW_BATCH ? batchRows * rowPitch : width;
                const uint32_t outputPitch = (outputSpan + 15) / 16 * 16;
                auto acc = accBuf.Get<float>();
                auto base = baseBuf.Get<int32_t>();
                if (oh < t.outputHeight && kh < t.kernelH && colLast >= colFirst) {
                    auto idx = indexBuf.Get<int32_t>();
                    auto grad = gradBuf.Get<float>();
                    if (tile != cachedTile || oh != cachedRow) {
                        const uint32_t columns = colLast - colFirst + 1;
                        const uint32_t pitch = (columns + 15) / 16 * 16;
                        auto raw = rawBuf.Get<int32_t>();
                        // Skip initialization only when DMA defines every lane
                        // subsequently read by the transpose.
                        const bool indexFullyCopied = nc == NC && (columns + 7) / 8 * 8 == pitch;
                        if (!indexFullyCopied) Duplicate(raw, int32_t(-1), pitch * NC);
                        auto gRaw = gradBuf.Get<T>();
                        const bool gradFullyCopied = nc == NC &&
                            (columns * sizeof(T) + 31) / 32 * (32 / sizeof(T)) == pitch;
                        if (!gradFullyCopied)
                            Duplicate(gRaw.template ReinterpretCast<uint16_t>(), uint16_t(0), pitch * NC * sizeof(T) / 2);
                        // Independent input buffers share one producer/consumer
                        // wait. Consume the index before reusing rawBuf for FP32.
                        Sync<HardEvent::V_MTE2>();
                        CopyTile(raw, index, plane, oh, colFirst, columns, 1, pitch, nc);
                        CopyTile(gRaw, go, plane, oh, colFirst, columns, 1, pitch, nc);
                        Sync<HardEvent::MTE2_V>();
                        auto transposedIndex = accBuf.Get<int32_t>();
                        Transpose(transposedIndex, raw, pitch, false);
                        const bool fullHorizontalCover = t.kernelW == t.strideW && width == alignedWidth &&
                            colFirst * t.strideW - t.padW <= w0 &&
                            (colLast + 1) * t.strideW - t.padW >= w0 + width;
                        if (!fullHorizontalCover) Duplicate(idx, int32_t(-1), alignedWidth * NC);
                        PipeBarrier<PIPE_V>();
                        Expand(idx, transposedIndex, colFirst, columns, w0, width);
                        auto fRaw = rawBuf.Get<float>();
                        const uint8_t repeats = pitch * NC / 64;
                        // There is at most one contribution per input. Perform its
                        // initial FP32 +0 addition once before reusing the cache.
                        if constexpr (sizeof(T) == 2) {
                            Cast(fRaw, gRaw, RoundMode::CAST_NONE, pitch * NC);
                            PipeBarrier<PIPE_V>();
                            Add(fRaw, zero, fRaw, 64, repeats, {1, 1, 1, 8, 0, 8});
                        } else {
                            Add(fRaw, zero, gRaw.template ReinterpretCast<float>(), 64, repeats, {1, 1, 1, 8, 0, 8});
                        }
                        PipeBarrier<PIPE_V>();
                        Transpose(acc, fRaw, pitch, false);
                        if (!fullHorizontalCover) Duplicate(grad, 0.0f, alignedWidth * NC);
                        PipeBarrier<PIPE_V>();
                        Expand(grad, acc, colFirst, columns, w0, width);
                        if (tile != cachedTile) {
                            Duplicate(base, static_cast<int32_t>(w0), NC);
                            PipeBarrier<PIPE_V>();
                            for (uint32_t n = 1; n < alignedWidth; n *= 2) {
                                const uint32_t count = Min(n, alignedWidth - n);
                                Adds(base[n * NC], base, static_cast<int32_t>(n), count * NC);
                                PipeBarrier<PIPE_V>();
                            }
                        }
                        // idx == ih * inputWidth + column is equivalent to
                        // idx - column == ih * inputWidth. Transform once per
                        // cached output row; negative sentinels remain negative.
                        Sub(idx, idx, base, alignedWidth * NC);
                        PipeBarrier<PIPE_V>();
                        cachedTile = tile;
                        cachedRow = oh;
                    }
                    auto mask = maskBuf.Get<uint8_t>();
                    if constexpr (ROW_BATCH) {
                        // Each row defines its full vector extent. Initialize only
                        // final transpose padding beyond the last row's extent.
                        const uint32_t definedSpan = (batchRows - 1) * rowPitch + alignedWidth;
                        if (definedSpan < outputPitch) {
                            Duplicate(acc[definedSpan * NC], 0.0f, (outputPitch - definedSpan) * NC);
                            PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t row = 0; row < batchRows; ++row) {
                            if (kh + row < t.kernelH) {
                                CompareScalar(mask, idx, static_cast<int32_t>((ih + row) * t.inputWidth),
                                    CMPMODE::EQ, alignedWidth * NC);
                                PipeBarrier<PIPE_V>();
                                Select(acc[row * rowPitch * NC], mask, grad, 0.0f,
                                    SELMODE::VSEL_TENSOR_SCALAR_MODE, alignedWidth * NC);
                            } else {
                                Duplicate(acc[row * rowPitch * NC], 0.0f, alignedWidth * NC);
                            }
                            PipeBarrier<PIPE_V>();
                        }
                    } else {
                        CompareScalar(mask, idx, static_cast<int32_t>(ih * t.inputWidth),
                            CMPMODE::EQ, alignedWidth * NC);
                        PipeBarrier<PIPE_V>();
                        Select(acc, mask, grad, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, alignedWidth * NC);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    Duplicate(acc, 0.0f, outputPitch * NC);
                    PipeBarrier<PIPE_V>();
                }
                auto rawOut = rawBuf.Get<float>();
                Transpose(rawOut, acc, outputPitch, true);
                auto out = accBuf.Get<T>();
                if constexpr (sizeof(T) == 2) {
                    Cast(out, rawOut, RoundMode::CAST_RINT, outputPitch * NC);
                    PipeBarrier<PIPE_V>();
                } else out = rawOut.template ReinterpretCast<T>();
                Sync<HardEvent::V_MTE3>();
                const uint32_t writeWidth = ROW_BATCH && widthTiles == 1 ? batchRows * width : width;
                const uint32_t writeRows = ROW_BATCH && widthTiles > 1 ? batchRows : 1;
                const uint32_t alignedBytes = (writeWidth * sizeof(T) + 31) / 32 * 32;
                const uint32_t localGap = (outputPitch * sizeof(T) - alignedBytes) / 32;
                DataCopyExtParams cp{static_cast<uint16_t>(nc), static_cast<uint32_t>(writeWidth * sizeof(T)),
                    localGap, static_cast<uint32_t>((t.inputSpatial - writeWidth) * sizeof(T)), 0};
                for (uint32_t row = 0; row < writeRows; ++row) {
                    DataCopyPad(gi[plane * t.inputSpatial + (ih + row) * t.inputWidth + w0], out[row * rowPitch], cp);
                }
                Sync<HardEvent::MTE3_V>();
                ih += batchRows;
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
    // Distinct kernel columns occupy distinct residues because kernelW <= strideW.
    // Copy full channel vectors with regular block gaps instead of scalar scatter.
    template<class U> __aicore__ inline void Expand(LocalTensor<U> dst, LocalTensor<U> src,
        int64_t firstColumn, uint32_t columns, int64_t w0, uint32_t width)
    {
        for (int64_t kw = 0; kw < t.kernelW; ++kw) {
            int64_t left = CeilDiv(w0 + t.padW - kw, t.strideW) - firstColumn;
            left = left < 0 ? 0 : left;
            const int64_t right = Min(columns, CeilDiv(w0 + width + t.padW - kw, t.strideW) - firstColumn);
            if (right <= left) continue;
            const uint32_t offset = ((left + firstColumn) * t.strideW - t.padW + kw - w0) * NC;
            DataCopyParams cp{static_cast<uint16_t>(right - left), static_cast<uint16_t>(NC * sizeof(U) / 32),
                0, static_cast<uint16_t>((t.strideW - 1) * NC * sizeof(U) / 32)};
            DataCopy(dst[offset], src[left * NC], cp);
        }
        PipeBarrier<PIPE_V>();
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
    TBuf<TPosition::VECCALC> rawBuf, indexBuf, gradBuf, accBuf, baseBuf, maskBuf, zeroBuf;
    GlobalTensor<T> go, gi;
    GlobalTensor<int32_t> index;
    MaxPool2dWithMaskBackwardTilingData t;
};
