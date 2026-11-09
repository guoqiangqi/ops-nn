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
// Each core owns complete input rows, including all contributions, so no
// global atomic operations or inter-core reductions are needed.
template<class T> class MaxPoolBackwardChannels {
    static constexpr uint32_t NC = 16;
    static constexpr uint32_t SPATIAL = 512;
public:
    __aicore__ inline void Run(GM_ADDR gradOutput, GM_ADDR indices, GM_ADDR gradInput,
        const MaxPool2dWithMaskBackwardTilingData& data)
    {
        t = data;
        const uint32_t alignedWidth = (t.inputWidth + 15) / 16 * 16;
        const uint32_t alignedBytes = (t.inputWidth * sizeof(T) + 31) / 32 * 32;
        const uint32_t localGap = (alignedWidth * sizeof(T) - alignedBytes) / 32;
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
        Duplicate(base, -static_cast<int32_t>(t.padW), NC);
        PipeBarrier<PIPE_V>();
        for (uint32_t width = 1; width < t.outputWidth; width *= 2) {
            uint32_t count = Min(width, t.outputWidth - width);
            Adds(base[width * NC], base, static_cast<int32_t>(width * t.strideW), count * NC);
            PipeBarrier<PIPE_V>();
        }
        const int64_t groups = (t.planes + NC - 1) / NC;
        const int64_t tasks = groups * t.inputHeight;
        const int64_t tasksPerCore = (tasks + GetBlockNum() - 1) / GetBlockNum();
        const int64_t taskBegin = GetBlockIdx() * tasksPerCore;
        const int64_t taskEnd = Min(taskBegin + tasksPerCore, tasks);
        int64_t cachedPlane = -1, cachedFirst = -1, cachedLast = -1;
        for (int64_t task = taskBegin; task < taskEnd; ++task) {
            int64_t plane = task / t.inputHeight * NC;
            int64_t ih = task % t.inputHeight;
            uint32_t nc = Min(NC, t.planes - plane);
            int64_t qFirst = (ih + t.padH) / t.strideH - t.candidateRows + 1;
            int64_t qLast = Min(t.outputHeight - 1, (ih + t.padH) / t.strideH);
            qFirst = qFirst < 0 ? 0 : qFirst;
            auto acc = accBuf.Get<float>();
            Duplicate(acc, 0.0f, alignedWidth * NC);
            PipeBarrier<PIPE_V>();
            if (qLast >= qFirst) {
                auto idx = indexBuf.Get<int32_t>();
                auto grad = gradBuf.Get<float>();
                // Adjacent input rows often use the same output interval.
                // Preserve its transposed representation until the key changes.
                if (plane != cachedPlane || qFirst != cachedFirst || qLast != cachedLast) {
                    uint32_t qCount = (qLast - qFirst + 1) * t.outputWidth;
                    uint32_t pitch = (qCount + 7) / 8 * 8;
                    auto raw = rawBuf.Get<int32_t>();
                    Duplicate(raw, int32_t(-1), pitch * NC);
                    Sync<HardEvent::V_MTE2>();
                    CopyInput(raw, index, plane * t.outputSpatial + qFirst * t.outputWidth, qCount, pitch, nc);
                    Sync<HardEvent::MTE2_V>();
                    Transpose(idx, raw, pitch, false);
                    auto gRaw = gradBuf.Get<T>();
                    uint32_t gPitch = (qCount + 32 / sizeof(T) - 1) / (32 / sizeof(T)) * (32 / sizeof(T));
                    Duplicate(gRaw.template ReinterpretCast<uint16_t>(), uint16_t(0), gPitch * NC * sizeof(T) / 2);
                    Sync<HardEvent::V_MTE2>();
                    CopyInput(gRaw, go, plane * t.outputSpatial + qFirst * t.outputWidth, qCount, gPitch, nc);
                    Sync<HardEvent::MTE2_V>();
                    auto fRaw = rawBuf.Get<float>();
                    if constexpr (sizeof(T) == 2) Cast(fRaw, gRaw, RoundMode::CAST_NONE, gPitch * NC);
                    else Adds(fRaw, gRaw.template ReinterpretCast<float>(), 0.0f, gPitch * NC);
                    PipeBarrier<PIPE_V>();
                    Transpose(grad, fRaw, gPitch, false);
                    cachedPlane = plane;
                    cachedFirst = qFirst;
                    cachedLast = qLast;
                }
                auto pos = posBuf.Get<int32_t>();
                auto tmp = tmpBuf.Get<float>();
                auto mask = maskBuf.Get<uint8_t>();
                // Compare and Select cover whole 64-lane vectors, including
                // the final partial spatial group. Only valid q are stored.
                uint32_t vectorCount = (t.outputWidth * NC + 63) / 64 * 64;
                // Descending kernel offsets yield increasing contributing q
                // for every input coordinate, preserving FP32 accumulation order.
                for (int64_t kh = t.kernelH - 1; kh >= 0; --kh) {
                    int64_t h = ih + t.padH - kh;
                    if (h < 0 || h % t.strideH) continue;
                    int64_t oh = h / t.strideH;
                    if (oh < qFirst || oh > qLast) continue;
                    uint32_t row = (oh - qFirst) * t.outputWidth * NC;
                    for (int64_t kw = t.kernelW - 1; kw >= 0; --kw) {
                        Adds(pos, base, static_cast<int32_t>(ih * t.inputWidth + kw), vectorCount);
                        PipeBarrier<PIPE_V>();
                        Compare(mask, idx[row], pos, CMPMODE::EQ, vectorCount);
                        PipeBarrier<PIPE_V>();
                        Select(tmp, mask, grad[row], 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, vectorCount);
                        PipeBarrier<PIPE_V>();
                        int64_t left = t.padW > kw ? (t.padW - kw + t.strideW - 1) / t.strideW : 0;
                        int64_t right = Min(t.outputWidth, (t.inputWidth + t.padW - kw + t.strideW - 1) / t.strideW);
                        for (int64_t q = left; q < right; q += 255) {
                            uint8_t repeats = Min(255, right - q);
                            uint32_t dst = (q * t.strideW - t.padW + kw) * NC;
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
            DataCopyExtParams cp{static_cast<uint16_t>(nc), static_cast<uint32_t>(t.inputWidth * sizeof(T)),
                localGap, static_cast<uint32_t>((t.inputSpatial - t.inputWidth) * sizeof(T)), 0};
            DataCopyPad(gi[plane * t.inputSpatial + ih * t.inputWidth], out, cp);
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
    template<class U> __aicore__ inline void CopyInput(LocalTensor<U> dst, GlobalTensor<U> src,
        int64_t offset, uint32_t count, uint32_t pitch, uint32_t nc)
    {
        DataCopyExtParams cp{static_cast<uint16_t>(nc), static_cast<uint32_t>(count * sizeof(U)),
            static_cast<uint32_t>((t.outputSpatial - count) * sizeof(U)), 0, 0};
        DataCopyPadExtParams<U> pad{true, 0, static_cast<uint8_t>(pitch - count), static_cast<U>(0)};
        DataCopyPad(dst, src[offset], cp, pad);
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
