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
#include "lib/matmul_intf.h"
namespace ChunkLossGradBatch {
using namespace ChunkLossGradArch35;
using namespace AscendC;
constexpr uint16_t LOGITS_READY = 4;
constexpr uint16_t G_READY = 5;
constexpr uint16_t PARTIAL_READY = 6;
constexpr uint16_t SLOT_RELEASED = 7;
// Pure-AIC MDL backend; TPipe initializes its synchronization state in the constructor.
constexpr auto MM_CONFIG = GetMDLConfig(false, false, 0, false, false, false, false, true, true, false, false, false);
template <class T>
using LogitsMatmul = matmul::MatmulImpl<matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>,
                                        matmul::MatmulType<TPosition::GM, CubeFormat::ND, T, true>,
                                        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                                        matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>, MM_CONFIG>;
template <class T>
using WeightMatmul = matmul::MatmulImpl<matmul::MatmulType<TPosition::GM, CubeFormat::ND, T, true>,
                                        matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>,
                                        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                                        matmul::MatmulType<TPosition::GM, CubeFormat::ND, T>, MM_CONFIG>;

// Each handshake covers the AIC and both AIVs in one MIX group.
// Wait blocks Scalar issue, so all later dependent DMA/compute instructions follow it.
class GroupSync {
public:
    __aicore__ inline void PublishLogits() { CrossCoreSetFlag<2, PIPE_FIX>(LOGITS_READY); }
    __aicore__ inline void WaitLogits() { CrossCoreWaitFlag<2, PIPE_S>(LOGITS_READY); }
    __aicore__ inline void PublishGradient() { CrossCoreSetFlag<2, PIPE_MTE3>(G_READY); }
    __aicore__ inline void WaitGradient() { CrossCoreWaitFlag<2, PIPE_S>(G_READY); }
    __aicore__ inline void PublishPartial() { CrossCoreSetFlag<2, PIPE_FIX>(PARTIAL_READY); }
    __aicore__ inline void WaitPartial() { CrossCoreWaitFlag<2, PIPE_S>(PARTIAL_READY); }
    __aicore__ inline void ReleaseSlot() { CrossCoreSetFlag<2, PIPE_MTE3>(SLOT_RELEASED); }
    __aicore__ inline void WaitSlot() { CrossCoreWaitFlag<2, PIPE_S>(SLOT_RELEASED); }
};

template <class T, class Tiling>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR alpha, GM_ADDR maximum,
                                GM_ADDR sum, GM_ADDR grad, GM_ADDR output, GM_ADDR workspace, const Tiling& tiling)
    {
        t = tiling;
        group = GetBlockIdx();
        lane = 0;
        if ASCEND_IS_AIV {
            group = GetBlockIdx() / 2;
            lane = GetBlockIdx() % 2;
        }
        h.SetGlobalBuffer((__gm__ T*)hidden);
        w.SetGlobalBuffer((__gm__ T*)weight);
        y.SetGlobalBuffer((__gm__ int64_t*)labels);
        a.SetGlobalBuffer((__gm__ float*)alpha);
        m.SetGlobalBuffer((__gm__ float*)maximum);
        s.SetGlobalBuffer((__gm__ float*)sum);
        upstream.SetGlobalBuffer((__gm__ float*)grad);
        out.SetGlobalBuffer((__gm__ T*)output);
        auto base = GetUserWorkspace(workspace) + uint64_t(group) * t.coreWorkspaceBytes;
        logits.SetGlobalBuffer((__gm__ float*)base);
        g.SetGlobalBuffer((__gm__ T*)(base + t.logitsBytes));
        partial.SetGlobalBuffer((__gm__ float*)(base + t.logitsBytes + t.gBytes));
        accum.SetGlobalBuffer((__gm__ float*)(base + t.logitsBytes + t.gBytes + t.partialBytes));
        if ASCEND_IS_AIC {
            mm0.Init(&t.logitsTiling, &pipe);
            mm1.Init(&t.weightTiling, &pipe);
        }
        if ASCEND_IS_AIV {
            const float alphaValue = a.GetValue(0);
            // Keep g bounded before low-precision Cube input conversion.
            deferredAlpha = (alphaValue < 1.0f || alphaValue > 65504.0f) ? alphaValue : 1.0f;
            pipe.InitBuffer(inputQ, 1, t.vectorChunk * sizeof(float));
            pipe.InitBuffer(accumQ, 1, t.vectorChunk * sizeof(float));
            pipe.InitBuffer(outputQ, 1, t.vectorChunk * sizeof(T));
            pipe.InitBuffer(maximumQ, 1, 64 * sizeof(float));
            pipe.InitBuffer(sumQ, 1, 64 * sizeof(float));
            pipe.InitBuffer(labelQ, 1, 64 * sizeof(int64_t));
        }
    }
    __aicore__ inline void Process()
    {
        for (uint64_t v0 = uint64_t(group) * t.vocabTile; v0 < t.v; v0 += uint64_t(t.coreNum) * t.vocabTile) {
            uint32_t vc = t.v - v0 < t.vocabTile ? t.v - v0 : t.vocabTile;
            uint32_t pitch = (vc + 15) / 16 * 16;
            for (uint64_t n0 = 0; n0 < t.n; n0 += t.tokenTile) {
                uint32_t nc = t.n - n0 < t.tokenTile ? t.n - n0 : t.tokenTile;
                if ASCEND_IS_AIC {
                    ComputeLogits(n0, v0, nc, vc);
                    sync.PublishLogits();
                    sync.WaitGradient();
                    ComputeWeight(n0, nc, vc, pitch);
                    sync.PublishPartial();
                    sync.WaitSlot();
                }
                if ASCEND_IS_AIV {
                    sync.WaitLogits();
                    MakeG(n0, v0, nc, vc, pitch);
                    sync.PublishGradient();
                    sync.WaitPartial();
                    // One output writer per group also avoids unaligned row boundary races.
                    ReduceWeight(n0, v0, nc, vc);
                    sync.ReleaseSlot();
                }
            }
        }
        if ASCEND_IS_AIC {
            // End releases queue events; each object stays live across all token/vocab windows.
            mm0.End();
            mm1.End();
        }
    }

private:
    __aicore__ inline void ComputeLogits(uint64_t n0, uint64_t v0, uint32_t nc, uint32_t vc)
    {
        mm0.SetOrgShape(nc, vc, t.h);
        mm0.SetSingleShape(nc, vc, t.h);
        mm0.SetTensorA(h[n0 * t.h], false);
        mm0.SetTensorB(w[v0 * t.h], true);
        mm0.IterateAll(logits);
    }
    __aicore__ inline void ComputeWeight(uint64_t n0, uint32_t nc, uint32_t vc, uint32_t pitch)
    {
        // Transposed A is physically [nc,pitch]; C is physically [vc,H].
        mm1.SetOrgShape(pitch, t.h, nc);
        mm1.SetSingleShape(vc, t.h, nc);
        mm1.SetTensorA(g, true);
        mm1.SetTensorB(h[n0 * t.h], false);
        mm1.IterateAll(partial);
    }
    __aicore__ inline void MakeG(uint64_t n0, uint64_t v0, uint32_t nc, uint32_t vc, uint32_t pitch)
    {
        const float alphaValue = deferredAlpha == 1.0f ? a.GetValue(0) : 1.0f;
        const uint32_t half = (nc + 1) / 2;
        const uint32_t first = lane * half;
        const uint32_t rows = first < nc ? (nc - first < half ? nc - first : half) : 0;
        if (rows == 0) {
            return;
        }
        const uint32_t inPitch = (vc + 63) / 64 * 64;
        auto values = inputQ.template AllocTensor<float>();
        auto maxima = maximumQ.template AllocTensor<float>();
        auto sums = sumQ.template AllocTensor<float>();
        auto labels = labelQ.template AllocTensor<int64_t>();
        DataCopyExtParams read{uint16_t(rows), uint32_t(vc * sizeof(float)), 0,
                               uint32_t((inPitch * sizeof(float) - (vc * sizeof(float) + 31) / 32 * 32) / 32), 0};
        DataCopyPad(values, logits[uint64_t(first) * vc], read, DataCopyPadExtParams<float>{false, 0, 0, 0});
        DataCopyExtParams cache{1, uint32_t(rows * sizeof(float)), 0, 0, 0};
        DataCopyPad(maxima, m[n0 + first], cache, DataCopyPadExtParams<float>{false, 0, 0, 0});
        DataCopyPad(sums, s[n0 + first], cache, DataCopyPadExtParams<float>{false, 0, 0, 0});
        cache.blockLen = rows * sizeof(int64_t);
        DataCopyPad(labels, y[n0 + first], cache, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        inputQ.EnQue(values);
        values = inputQ.template DeQue<float>();
        maximumQ.EnQue(maxima);
        maxima = maximumQ.template DeQue<float>();
        sumQ.EnQue(sums);
        sums = sumQ.template DeQue<float>();
        labelQ.EnQue(labels);
        labels = labelQ.template DeQue<int64_t>();
        auto low = outputQ.template AllocTensor<T>();
        if (IsSameType<T, bfloat16_t>::value || alphaValue < 1.0f) {
            MakeGradientRowsVF<T, true>((__ubuf__ T*)low.GetPhyAddr(), (__ubuf__ float*)values.GetPhyAddr(),
                                        (__ubuf__ float*)maxima.GetPhyAddr(), (__ubuf__ float*)sums.GetPhyAddr(),
                                        (__ubuf__ int64_t*)labels.GetPhyAddr(), rows, vc, inPitch, pitch, alphaValue,
                                        v0);
        } else {
            MakeGradientRowsVF<T, false>((__ubuf__ T*)low.GetPhyAddr(), (__ubuf__ float*)values.GetPhyAddr(),
                                         (__ubuf__ float*)maxima.GetPhyAddr(), (__ubuf__ float*)sums.GetPhyAddr(),
                                         (__ubuf__ int64_t*)labels.GetPhyAddr(), rows, vc, inPitch, pitch, alphaValue,
                                         v0);
        }
        outputQ.EnQue(low);
        low = outputQ.template DeQue<T>();
        DataCopy(g[uint64_t(first) * pitch], low, rows * pitch);
        outputQ.FreeTensor(low);
        inputQ.FreeTensor(values);
        maximumQ.FreeTensor(maxima);
        sumQ.FreeTensor(sums);
        labelQ.FreeTensor(labels);
    }
    template <bool addOld, bool final>
    __aicore__ inline void Accumulate(LocalTensor<float> p, LocalTensor<float> old, LocalTensor<T> low, uint32_t count,
                                      float scale)
    {
        if (final && deferredAlpha != 1.0f) {
            AccumulateVF<T, addOld, final, true>((__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ float*)old.GetPhyAddr(),
                                                 (__ubuf__ T*)low.GetPhyAddr(), count, scale, deferredAlpha);
        } else {
            AccumulateVF<T, addOld, final, false>((__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ float*)old.GetPhyAddr(),
                                                  (__ubuf__ T*)low.GetPhyAddr(), count, scale, deferredAlpha);
        }
    }
    __aicore__ inline void ReduceWeight(uint64_t n0, uint64_t v0, uint32_t nc, uint32_t vc)
    {
        const bool final = n0 + nc == t.n;
        const float scale = final ? upstream.GetValue(0) : 1.0f;
        const uint64_t total = uint64_t(vc) * t.h;
        const uint64_t split = ((total + 1) / 2 + 15) / 16 * 16;
        const uint64_t begin = lane == 0 ? 0 : (split < total ? split : total);
        const uint64_t end = lane == 0 ? (split < total ? split : total) : total;
        for (uint64_t offset = begin; offset < end; offset += t.vectorChunk) {
            uint32_t count = end - offset < t.vectorChunk ? end - offset : t.vectorChunk;
            DataCopyExtParams copy{1, uint32_t(count * sizeof(float)), 0, 0, 0};
            auto p = inputQ.template AllocTensor<float>();
            DataCopyPad(p, partial[offset], copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
            inputQ.EnQue(p);
            p = inputQ.template DeQue<float>();
            auto old = accumQ.template AllocTensor<float>();
            if (n0 != 0) {
                DataCopyPad(old, accum[offset], copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
                accumQ.EnQue(old);
                old = accumQ.template DeQue<float>();
            }
            auto low = outputQ.template AllocTensor<T>();
            if (final) {
                if (n0 != 0) {
                    Accumulate<true, true>(p, old, low, count, scale);
                } else {
                    Accumulate<false, true>(p, old, low, count, scale);
                }
                outputQ.EnQue(low);
                low = outputQ.template DeQue<T>();
                DataCopyExtParams write{1, uint32_t(count * sizeof(T)), 0, 0, 0};
                DataCopyPad(out[v0 * t.h + offset], low, write);
            } else {
                if (n0 != 0) {
                    Accumulate<true, false>(p, old, low, count, scale);
                } else {
                    Accumulate<false, false>(p, old, low, count, scale);
                }
                auto vm = pipe.FetchEventID<HardEvent::V_MTE3>();
                SetFlag<HardEvent::V_MTE3>(vm);
                WaitFlag<HardEvent::V_MTE3>(vm);
                DataCopyPad(accum[offset], p, copy);
                auto mv = pipe.FetchEventID<HardEvent::MTE3_V>();
                SetFlag<HardEvent::MTE3_V>(mv);
                WaitFlag<HardEvent::MTE3_V>(mv);
            }
            outputQ.FreeTensor(low);
            accumQ.FreeTensor(old);
            inputQ.FreeTensor(p);
        }
    }
    GroupSync sync;
    Tiling t;
    uint32_t group, lane;
    float deferredAlpha = 1.0f;
    TPipe pipe;
    LogitsMatmul<T> mm0;
    WeightMatmul<T> mm1;
    GlobalTensor<T> h, w, g, out;
    GlobalTensor<int64_t> y;
    GlobalTensor<float> a, m, s, upstream, logits, partial, accum;
    TQue<QuePosition::VECIN, 1> inputQ, accumQ;
    TQue<QuePosition::VECOUT, 1> outputQ;
    TQue<QuePosition::VECIN, 1> maximumQ, sumQ, labelQ;
};
} // namespace ChunkLossGradBatch
