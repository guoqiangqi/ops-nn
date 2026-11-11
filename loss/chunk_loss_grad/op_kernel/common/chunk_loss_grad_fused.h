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
#include "lib/matmul_intf.h"
namespace ChunkLossGradNative {
using namespace AscendC;
constexpr uint16_t LOGITS_READY = 8;
constexpr uint16_t G_READY = 9;
constexpr uint16_t PARTIAL_READY = 10;
constexpr uint16_t SLOT_RELEASED = 11;
// A2 ND2NZ srcDValue is uint16_t. Enable the Matmul stride guard so
// H >= UINT16_MAX uses row-wise copies instead of truncating the GM row stride.
// TPipe initializes the pure-AIC MDL backend synchronization state.
constexpr auto MM_CONFIG = GetMDLConfig(true, false, 0, false, false, false, false, true, true, false, false, false);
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

template <class T, class Tiling>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR maximum, GM_ADDR sum,
                                GM_ADDR grad, GM_ADDR output, GM_ADDR workspace, const Tiling& tiling)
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
            pipe.InitBuffer(inputQ, 1, t.vectorChunk * sizeof(float));
            pipe.InitBuffer(accumQ, 1, t.vectorChunk * sizeof(float));
            pipe.InitBuffer(outputQ, 1, t.vectorChunk * sizeof(T));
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
                    CrossCoreSetFlag<2, PIPE_FIX>(LOGITS_READY);
                    CrossCoreWaitFlag(G_READY);
                    ComputeWeight(n0, nc, vc, pitch);
                    CrossCoreSetFlag<2, PIPE_FIX>(PARTIAL_READY);
                    CrossCoreWaitFlag(SLOT_RELEASED);
                }
                if ASCEND_IS_AIV {
                    CrossCoreWaitFlag(LOGITS_READY);
                    MakeG(n0, v0, nc, vc, pitch);
                    CrossCoreSetFlag<2, PIPE_MTE3>(G_READY);
                    CrossCoreWaitFlag(PARTIAL_READY);
                    // One output writer per group also avoids unaligned row boundary races.
                    if (lane == 0) {
                        ReduceWeight(n0, v0, nc, vc);
                    }
                    CrossCoreSetFlag<2, PIPE_MTE3>(SLOT_RELEASED);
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
        const float inverseAlpha = 1.0f / t.alpha;
        for (uint32_t row = lane; row < nc; row += 2) {
            const float maximum = m.GetValue(n0 + row);
            const float inverseSum = 1.0f / s.GetValue(n0 + row);
            const int64_t label = y.GetValue(n0 + row);
            const bool ignored = label == t.ignoreIndex;
            const int64_t target = ignored ? -1 : label - static_cast<int64_t>(v0);
            auto values = inputQ.template AllocTensor<float>();
            DataCopyExtParams read{1, uint32_t(vc * sizeof(float)), 0, 0, 0};
            DataCopyPad(values, logits[uint64_t(row) * vc], read, DataCopyPadExtParams<float>{false, 0, 0, 0});
            inputQ.EnQue(values);
            values = inputQ.template DeQue<float>();
            Adds(values, values, -maximum, vc);
            PipeBarrier<PIPE_V>();
            Exp(values, values, vc);
            PipeBarrier<PIPE_V>();
            Muls(values, values, inverseSum, vc);
            if (target >= 0 && target < vc) {
                auto vs = pipe.FetchEventID<HardEvent::V_S>();
                SetFlag<HardEvent::V_S>(vs);
                WaitFlag<HardEvent::V_S>(vs);
                values.SetValue(target, values.GetValue(target) - 1.0f);
                auto sv = pipe.FetchEventID<HardEvent::S_V>();
                SetFlag<HardEvent::S_V>(sv);
                WaitFlag<HardEvent::S_V>(sv);
            }
            PipeBarrier<PIPE_V>();
            Muls(values, values, inverseAlpha, vc);
            if (ignored) {
                PipeBarrier<PIPE_V>();
                Duplicate(values, 0.0f, vc);
                PipeBarrier<PIPE_V>();
            }
            auto low = outputQ.template AllocTensor<T>();
            Duplicate(low, T(0), pitch);
            PipeBarrier<PIPE_V>();
            Cast(low, values, RoundMode::CAST_RINT, vc);
            outputQ.EnQue(low);
            low = outputQ.template DeQue<T>();
            DataCopy(g[uint64_t(row) * pitch], low, pitch);
            outputQ.FreeTensor(low);
            inputQ.FreeTensor(values);
        }
    }
    __aicore__ inline void ReduceWeight(uint64_t n0, uint64_t v0, uint32_t nc, uint32_t vc)
    {
        const bool final = n0 + nc == t.n;
        const float scale = final ? upstream.GetValue(0) : 1.0f;
        for (uint32_t row = 0; row < vc; ++row) {
            for (uint64_t col = 0; col < t.h; col += t.vectorChunk) {
                uint32_t count = t.h - col < t.vectorChunk ? t.h - col : t.vectorChunk;
                uint64_t offset = uint64_t(row) * t.h + col;
                DataCopyExtParams copy{1, uint32_t(count * sizeof(float)), 0, 0, 0};
                auto p = inputQ.template AllocTensor<float>();
                DataCopyPad(p, partial[offset], copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
                inputQ.EnQue(p);
                p = inputQ.template DeQue<float>();
                if (n0 != 0) {
                    auto old = accumQ.template AllocTensor<float>();
                    DataCopyPad(old, accum[offset], copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
                    accumQ.EnQue(old);
                    old = accumQ.template DeQue<float>();
                    Add(p, p, old, count);
                    accumQ.FreeTensor(old);
                }
                if (final) {
                    PipeBarrier<PIPE_V>();
                    Muls(p, p, scale, count);
                    auto low = outputQ.template AllocTensor<T>();
                    PipeBarrier<PIPE_V>();
                    Cast(low, p, RoundMode::CAST_RINT, count);
                    outputQ.EnQue(low);
                    low = outputQ.template DeQue<T>();
                    DataCopyExtParams write{1, uint32_t(count * sizeof(T)), 0, 0, 0};
                    DataCopyPad(out[(v0 + row) * t.h + col], low, write);
                    outputQ.FreeTensor(low);
                } else {
                    auto vm = pipe.FetchEventID<HardEvent::V_MTE3>();
                    SetFlag<HardEvent::V_MTE3>(vm);
                    WaitFlag<HardEvent::V_MTE3>(vm);
                    DataCopyPad(accum[offset], p, copy);
                    auto mv = pipe.FetchEventID<HardEvent::MTE3_V>();
                    SetFlag<HardEvent::MTE3_V>(mv);
                    WaitFlag<HardEvent::MTE3_V>(mv);
                }
                inputQ.FreeTensor(p);
            }
        }
    }
    Tiling t;
    uint32_t group, lane;
    TPipe pipe;
    LogitsMatmul<T> mm0;
    WeightMatmul<T> mm1;
    GlobalTensor<T> h, w, g, out;
    GlobalTensor<int64_t> y;
    GlobalTensor<float> m, s, upstream, logits, partial, accum;
    TQue<QuePosition::VECIN, 1> inputQ, accumQ;
    TQue<QuePosition::VECOUT, 1> outputQ;
};
} // namespace ChunkLossGradNative
