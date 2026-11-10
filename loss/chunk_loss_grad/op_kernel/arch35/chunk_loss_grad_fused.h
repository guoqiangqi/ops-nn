/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#pragma once
#include "kernel_operator.h"
#include "chunk_loss_grad_vector.h"
#include "chunk_loss_grad_cube.h"

namespace ChunkLossGradOpt {
using namespace AscendC;
struct Chunk {
    uint64_t v0, n0;
    uint32_t vc, nc, np;
    bool first, final;
};

// The public kernel owns mode2 IDs 2..9. The selected Blaze Basic block uses
// only local mutexes, not cross-core counters. Each event has one ID per slot.
class GroupSync {
public:
    __aicore__ inline void LogitsReady(uint32_t slot) { CrossCoreSetFlag<2, PIPE_FIX>(2 + slot); }
    __aicore__ inline void WaitLogits(uint32_t slot) { CrossCoreWaitFlag<2, PIPE_S>(2 + slot); }
    __aicore__ inline void GradientReady(uint32_t slot) { CrossCoreSetFlag<2, PIPE_MTE3>(4 + slot); }
    __aicore__ inline void WaitGradient(uint32_t slot) { CrossCoreWaitFlag<2, PIPE_S>(4 + slot); }
    __aicore__ inline void PartialReady(uint32_t slot) { CrossCoreSetFlag<2, PIPE_FIX>(6 + slot); }
    __aicore__ inline void WaitPartial(uint32_t slot) { CrossCoreWaitFlag<2, PIPE_S>(6 + slot); }
    // P is reusable once both AIVs finish reading/accumulating it. Output UB is
    // independent of P; final GM output has its own MTE3 drain before exit.
    __aicore__ inline void PartialFree(uint32_t slot) { CrossCoreSetFlag<2, PIPE_V>(8 + slot); }
    __aicore__ inline void WaitFree(uint32_t slot) { CrossCoreWaitFlag<2, PIPE_S>(8 + slot); }
};

template <class T, class Tiling>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR alpha, GM_ADDR maximum,
                                GM_ADDR sum, GM_ADDR grad, GM_ADDR output, GM_ADDR workspace, const Tiling& tiling)
    {
        t = tiling;
        hiddenAddr = hidden;
        weightAddr = weight;
        group = GetBlockIdx();
        lane = 0;
        if ASCEND_IS_AIV {
            group = GetBlockIdx() / 2;
            lane = GetBlockIdx() % 2;
        }
        base = GetUserWorkspace(workspace) + uint64_t(group) * t.coreWorkspaceBytes;
        y.SetGlobalBuffer((__gm__ int64_t*)labels);
        a.SetGlobalBuffer((__gm__ float*)alpha);
        m.SetGlobalBuffer((__gm__ float*)maximum);
        s.SetGlobalBuffer((__gm__ float*)sum);
        upstream.SetGlobalBuffer((__gm__ float*)grad);
        out.SetGlobalBuffer((__gm__ T*)output);
        for (uint32_t slot = 0; slot < t.slotCount; ++slot) {
            logits[slot].SetGlobalBuffer((__gm__ float*)(base + slot * t.logitsBytes), t.logitsBytes / sizeof(float));
            g[slot].SetGlobalBuffer((__gm__ T*)(base + t.slotCount * t.logitsBytes + slot * t.gBytes),
                                    t.gBytes / sizeof(T));
            partial[slot].SetGlobalBuffer(
                (__gm__ float*)(base + t.slotCount * (t.logitsBytes + t.gBytes) + slot * t.partialBytes),
                t.partialBytes / sizeof(float));
        }
        accumGm.SetGlobalBuffer((__gm__ float*)(base + t.slotCount * (t.logitsBytes + t.gBytes + t.partialBytes)));
        nChunks = (t.n + t.tokenTile - 1) / t.tokenTile;
        const uint64_t tasks = (t.v + t.vocabTile - 1) / t.vocabTile;
        chunks = group < tasks ? ((tasks - 1 - group) / t.coreNum + 1) * nChunks : 0;
        if ASCEND_IS_AIV {
            InitVector();
        }
    }

    __aicore__ inline void Process()
    {
        if (chunks == 0) {
            return;
        }
        if (t.scheduleMode == 2 && chunks > 1) {
            ProcessPipeline();
        } else {
            ProcessSerial();
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void InitVector()
    {
        const uint32_t rows = (t.vocabTile + 1) / 2;
        pipe.InitBuffer(logitBuf, rows * t.cacheElements * sizeof(float));
        pipe.InitBuffer(gBuf, rows * t.tokenPitch * sizeof(T));
        pipe.InitBuffer(maxBuf, t.cacheElements * sizeof(float));
        pipe.InitBuffer(sumBuf, t.cacheElements * sizeof(float));
        pipe.InitBuffer(labelBuf, t.cacheElements * sizeof(int64_t));
        pipe.InitBuffer(label32Buf, t.cacheElements * sizeof(int32_t));
        pipe.InitBuffer(partialBuf, (t.vectorChunk + 64) * sizeof(float));
        pipe.InitBuffer(outputBuf, t.vectorChunk * sizeof(T));
        if (t.residentAccum) {
            pipe.InitBuffer(accumBuf, (t.accumElements + 64) * sizeof(float));
        } else if (nChunks > 1) {
            pipe.InitBuffer(accumBuf, (t.vectorChunk + 64) * sizeof(float));
        }
        pipe.InitBuffer(paramBuf, 64);
        Duplicate(logitBuf.template Get<float>(), 0.0f, rows * t.cacheElements);
        Duplicate(maxBuf.template Get<float>(), 0.0f, t.cacheElements);
        Duplicate(sumBuf.template Get<float>(), 1.0f, t.cacheElements);
        Duplicate(labelBuf.template Get<float>(), 0.0f, t.cacheElements * 2);
        Duplicate(label32Buf.template Get<int32_t>(), 0, t.cacheElements);
        Duplicate(partialBuf.template Get<float>(), 0.0f, t.vectorChunk + 64);
        if (t.residentAccum || nChunks > 1) {
            Duplicate(accumBuf.template Get<float>(), 0.0f, (t.residentAccum ? t.accumElements : t.vectorChunk) + 64);
        }
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        auto params = paramBuf.template Get<float>();
        DataCopyExtParams copy{1, sizeof(float), 0, 0, 0};
        DataCopyPad(params, a, copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
        DataCopyPad(params[8], upstream, copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_S>(0);
        WaitFlag<HardEvent::MTE2_S>(0);
        // One-time scalar setup from UB, not per-row GM scalar access.
        alphaValue = params.GetValue(0);
        scaleValue = params.GetValue(8);
        deferred = alphaValue < 1.0f || alphaValue > 65504.0f;
    }
    __aicore__ inline Chunk GetChunk(uint64_t k)
    {
        const uint64_t task = group + (k / nChunks) * t.coreNum;
        const uint64_t v0 = task * t.vocabTile;
        const uint64_t n0 = (k % nChunks) * t.tokenTile;
        const uint32_t vc = t.v - v0 < t.vocabTile ? t.v - v0 : t.vocabTile;
        const uint32_t nc = t.n - n0 < t.tokenTile ? t.n - n0 : t.tokenTile;
        // Keep physical G rows and writer ownership stable across N tails.
        return {v0, n0, vc, nc, t.tokenPitch, n0 == 0, n0 + nc == t.n};
    }
    __aicore__ inline void M0(uint64_t k, uint32_t slot)
    {
        const auto c = GetChunk(k);
        cube0.Compute(weightAddr + c.v0 * t.h * sizeof(T), hiddenAddr + c.n0 * t.h * sizeof(T),
                      (GM_ADDR)logits[slot].GetPhyAddr(), c.vc, c.nc, t.h, t.h, CubeBaseM());
    }
    __aicore__ inline void M1(uint64_t k, uint32_t slot)
    {
        const auto c = GetChunk(k);
        cube1.Compute((GM_ADDR)g[slot].GetPhyAddr(), hiddenAddr + c.n0 * t.h * sizeof(T),
                      (GM_ADDR)partial[slot].GetPhyAddr(), c.vc, t.h, c.nc, c.np, CubeBaseM());
    }
    __aicore__ inline uint32_t CubeBaseM() const
    {
        // The tiny-H batching branch keeps its existing M16 backend. Only
        // the host's large dense partition selects a larger Cube base shape.
        return t.n >= 128 && t.h >= 128 && t.v >= 1024 ? t.vocabTile : 16;
    }
    __aicore__ inline void ProcessSerial()
    {
        for (int64_t k = 0; k < int64_t(chunks); ++k) {
            const uint32_t slot = k % t.slotCount;
            if ASCEND_IS_AIC {
                M0(k, slot);
                sync.LogitsReady(slot);
                sync.WaitGradient(slot);
                M1(k, slot);
                sync.PartialReady(slot);
                sync.WaitFree(slot);
            }
            if ASCEND_IS_AIV {
                sync.WaitLogits(slot);
                MakeG(k, slot);
                sync.GradientReady(slot);
                sync.WaitPartial(slot);
                Reduce(k, slot);
                sync.PartialFree(slot);
            }
        }
    }
    __aicore__ inline void ProcessPipeline()
    {
        if ASCEND_IS_AIC {
            M0(0, 0);
            sync.LogitsReady(0);
            for (int64_t k = 0; k < int64_t(chunks); ++k) {
                if (k + 1 < chunks) {
                    M0(k + 1, (k + 1) % 2);
                    sync.LogitsReady((k + 1) % 2);
                }
                sync.WaitGradient(k % 2);
                if (k >= 2) {
                    sync.WaitFree((k - 2) % 2);
                }
                M1(k, k % 2);
                sync.PartialReady(k % 2);
            }
            for (int64_t k = chunks > 2 ? int64_t(chunks) - 2 : 0; k < int64_t(chunks); ++k) {
                sync.WaitFree(k % 2);
            }
        }
        if ASCEND_IS_AIV {
            for (int64_t k = 0; k < int64_t(chunks); ++k) {
                sync.WaitLogits(k % 2);
                MakeG(k, k % 2);
                sync.GradientReady(k % 2);
                if (k != 0) {
                    sync.WaitPartial((k - 1) % 2);
                    Reduce(k - 1, (k - 1) % 2);
                    sync.PartialFree((k - 1) % 2);
                }
            }
            // Process() has already rejected the empty group.
            const int64_t last = int64_t(chunks) - 1;
            sync.WaitPartial(last % 2);
            Reduce(last, last % 2);
            sync.PartialFree(last % 2);
        }
    }
    __aicore__ inline void MakeG(uint64_t k, uint32_t slot)
    {
        const auto c = GetChunk(k);
        const uint32_t half = (t.vocabTile + 1) / 2;
        const uint32_t first = lane * half;
        const uint32_t rows = first < c.vc ? (c.vc - first < half ? c.vc - first : half) : 0;
        if (rows == 0) {
            return;
        }
        // Reuse of input UB waits for all preceding VF readers. Reuse of g UB
        // separately waits for its previous DMA reader (G slots in GM differ).
        SetFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(0);
        auto values = logitBuf.template Get<float>();
        auto maxima = maxBuf.template Get<float>();
        auto sums = sumBuf.template Get<float>();
        auto labels = labelBuf.template Get<int64_t>();
        auto labels32 = label32Buf.template Get<int32_t>();
        DataCopyExtParams matrix{
            uint16_t(rows), uint32_t(c.nc * sizeof(float)), 0,
            uint32_t((t.cacheElements * sizeof(float) - (c.nc * sizeof(float) + 31) / 32 * 32) / 32), 0};
        DataCopyPad(values, logits[slot][uint64_t(first) * c.nc], matrix, DataCopyPadExtParams<float>{false, 0, 0, 0});
        DataCopyExtParams cache{1, uint32_t(c.nc * sizeof(float)), 0, 0, 0};
        DataCopyPad(maxima, m[c.n0], cache, DataCopyPadExtParams<float>{false, 0, 0, 0});
        DataCopyPad(sums, s[c.n0], cache, DataCopyPadExtParams<float>{false, 0, 0, 0});
        cache.blockLen = c.nc * sizeof(int64_t);
        DataCopyPad(labels, y[c.n0], cache, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        NarrowLabels((__ubuf__ int32_t*)labels32.GetPhyAddr(), (__ubuf__ int64_t*)labels.GetPhyAddr(), c.nc);
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
        auto low = gBuf.template Get<T>();
        const float divisor = deferred ? 1.0f : alphaValue;
        if (IsSameType<T, bfloat16_t>::value) {
            MakeGradientBlock<T, true>((__ubuf__ T*)low.GetPhyAddr(), (__ubuf__ float*)values.GetPhyAddr(),
                                       (__ubuf__ float*)maxima.GetPhyAddr(), (__ubuf__ float*)sums.GetPhyAddr(),
                                       (__ubuf__ int32_t*)labels32.GetPhyAddr(), rows, c.nc, t.cacheElements, c.np,
                                       divisor, c.v0 + first);
        } else {
            MakeGradientBlock<T, false>((__ubuf__ T*)low.GetPhyAddr(), (__ubuf__ float*)values.GetPhyAddr(),
                                        (__ubuf__ float*)maxima.GetPhyAddr(), (__ubuf__ float*)sums.GetPhyAddr(),
                                        (__ubuf__ int32_t*)labels32.GetPhyAddr(), rows, c.nc, t.cacheElements, c.np,
                                        divisor, c.v0 + first);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopyExtParams write{1, uint32_t(rows * c.np * sizeof(T)), 0, 0, 0};
        DataCopyPad(g[slot][uint64_t(first) * c.np], low, write);
    }
    template <bool add, bool final>
    __aicore__ inline void Accumulate(LocalTensor<float> p, LocalTensor<float> acc, LocalTensor<T> low, uint32_t count)
    {
        if (deferred) {
            AccumulateBlock<T, add, final, true>((__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ float*)acc.GetPhyAddr(),
                                                 (__ubuf__ T*)low.GetPhyAddr(), count, scaleValue, alphaValue);
        } else {
            AccumulateBlock<T, add, final, false>((__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ float*)acc.GetPhyAddr(),
                                                  (__ubuf__ T*)low.GetPhyAddr(), count, scaleValue, alphaValue);
        }
    }
    __aicore__ inline void Reduce(uint64_t k, uint32_t slot)
    {
        const auto c = GetChunk(k);
        const uint64_t total = uint64_t(c.vc) * t.h;
        // GM accumulation reuses the same allocation for successive V tasks.
        // A short V tail must not transfer its lower part to the other AIV.
        const uint64_t partition = t.residentAccum ? total : uint64_t(t.vocabTile) * t.h;
        const uint64_t split = ((partition + 1) / 2 + 15) / 16 * 16;
        const uint64_t cut = split < total ? split : total;
        const uint64_t begin = lane == 0 ? 0 : cut;
        const uint64_t end = lane == 0 ? cut : total;
        auto p = partialBuf.template Get<float>();
        // Single-window nonresident route instantiates only <addOld=false,
        // final=true>; the VF never dereferences its accumulator parameter.
        // Alias a valid P buffer instead of allocating unused UB storage.
        auto accumulator = t.residentAccum || nChunks > 1 ? accumBuf.template Get<float>() : p;
        auto low = outputBuf.template Get<T>();
        for (uint64_t offset = begin; offset < end; offset += t.vectorChunk) {
            const uint32_t count = end - offset < t.vectorChunk ? end - offset : t.vectorChunk;
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            if (!t.residentAccum) {
                SetFlag<HardEvent::MTE3_MTE2>(0);
                WaitFlag<HardEvent::MTE3_MTE2>(0);
            }
            DataCopyExtParams read{1, uint32_t(count * sizeof(float)), 0, 0, 0};
            DataCopyPad(p, partial[slot][offset], read, DataCopyPadExtParams<float>{false, 0, 0, 0});
            auto acc = t.residentAccum ? accumulator[offset - begin] : accumulator;
            if (!t.residentAccum && !c.first) {
                DataCopyPad(acc, accumGm[offset], read, DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            if (c.final) {
                if (c.first) {
                    Accumulate<false, true>(p, acc, low, count);
                } else {
                    Accumulate<true, true>(p, acc, low, count);
                }
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
                DataCopyExtParams write{1, uint32_t(count * sizeof(T)), 0, 0, 0};
                DataCopyPad(out[c.v0 * t.h + offset], low, write);
            } else {
                if (c.first) {
                    Accumulate<false, false>(p, acc, low, count);
                } else {
                    Accumulate<true, false>(p, acc, low, count);
                }
                if (!t.residentAccum) {
                    SetFlag<HardEvent::V_MTE3>(0);
                    WaitFlag<HardEvent::V_MTE3>(0);
                    DataCopyPad(accumGm[offset], acc, read);
                }
            }
        }
    }
    Tiling t;
    TPipe pipe;
    GroupSync sync;
    Cube<T, true> cube0;
    Cube<T, false> cube1;
    GM_ADDR hiddenAddr;
    GM_ADDR weightAddr;
    GM_ADDR base;
    uint32_t group, lane;
    uint64_t chunks, nChunks;
    float alphaValue = 1.0f, scaleValue = 1.0f;
    bool deferred = false;
    GlobalTensor<float> logits[2], partial[2], accumGm, a, m, s, upstream;
    GlobalTensor<int64_t> y;
    GlobalTensor<T> g[2], out;
    TBuf<QuePosition::VECCALC> logitBuf, gBuf, maxBuf, sumBuf, labelBuf, label32Buf;
    TBuf<QuePosition::VECCALC> partialBuf, outputBuf, accumBuf, paramBuf;
};
} // namespace ChunkLossGradOpt
