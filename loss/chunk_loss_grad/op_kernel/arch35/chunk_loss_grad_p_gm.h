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
#include "chunk_loss_grad_direct.h"

namespace ChunkLossGradPGm {
using namespace AscendC;
using ChunkLossGradDirect::DirectBlock;
using ChunkLossGradDirect::MakeGradientNZ;
using ChunkLossGradDirect::MakeGradientNZReuseMetadata;
constexpr uint32_t CV_N = 128;
constexpr uint32_t G_L1_BASE = 256 * 1024;

class DirectSync {
public:
    __aicore__ inline void LReady(uint32_t s) { CrossCoreSetFlag<2, PIPE_FIX>(2 + s); }
    __aicore__ inline void WaitL(uint32_t s) { CrossCoreWaitFlag<2, PIPE_V>(2 + s); }
    __aicore__ inline void LFree(uint32_t s) { CrossCoreSetFlag<2, PIPE_V>(10 + s); }
    __aicore__ inline void WaitLFree(uint32_t s) { CrossCoreWaitFlag<2, PIPE_FIX>(10 + s); }
    __aicore__ inline void GReady(uint32_t s) { CrossCoreSetFlag<2, PIPE_MTE3>(4 + s); }
    __aicore__ inline void WaitG(uint32_t s) { CrossCoreWaitFlag<2, PIPE_MTE1>(4 + s); }
    __aicore__ inline void PReady(uint32_t s) { CrossCoreSetFlag<2, PIPE_FIX>(6 + s); }
    __aicore__ inline void WaitP(uint32_t s) { CrossCoreWaitFlag<2, PIPE_MTE2>(6 + s); }
    __aicore__ inline void PFree(uint32_t s) { CrossCoreSetFlag<2, PIPE_V>(8 + s); }
    __aicore__ inline void WaitPFree(uint32_t s) { CrossCoreWaitFlag<2, PIPE_FIX>(8 + s); }
};

template <class Tiling>
class BlockScheduler {
public:
    __aicore__ inline void Init(const Tiling& data)
    {
        t = data;
        group = GetBlockIdx();
        lane = 0;
        if ASCEND_IS_AIV {
            group = GetBlockIdx() / 2;
            lane = GetBlockIdx() % 2;
        }
        const uint64_t total = (t.v + t.vocabTile - 1) / t.vocabTile;
        tasks = group < total ? (total - 1 - group) / t.coreNum + 1 : 0;
    }
    __aicore__ inline uint64_t V0(uint64_t i) const { return (group + i * t.coreNum) * t.vocabTile; }
    __aicore__ inline uint32_t Rows(uint64_t i) const
    {
        const uint64_t rest = t.v - V0(i);
        return rest < t.vocabTile ? rest : t.vocabTile;
    }
    uint32_t group = 0, lane = 0;
    uint64_t tasks = 0;

private:
    Tiling t;
};

template <class T, class Tiling>
class VectorStage {
    static constexpr uint32_t options = IsSameType<T, bfloat16_t>::value ?
                                            ChunkLossGradOptions::BUILD_MASK :
                                            (ChunkLossGradOptions::BUILD_MASK & ChunkLossGradOptions::REUSE_METADATA);

public:
    __aicore__ inline void Init(GM_ADDR labels, GM_ADDR alpha, GM_ADDR maximum, GM_ADDR sum, GM_ADDR grad,
                                GM_ADDR output, GM_ADDR partialBase, const Tiling& data, uint32_t laneId)
    {
        t = data;
        lane = laneId;
        // This first allocation is identical on AIC and both AIVs. AIC's
        // Fixpipe destination uses this logical UB offset, split along M.
        pipe.InitBuffer(logitBuf, 2 * (t.vocabTile / 2) * CV_N * sizeof(float));
        if ASCEND_IS_AIV {
            y.SetGlobalBuffer((__gm__ int64_t*)labels);
            a.SetGlobalBuffer((__gm__ float*)alpha);
            m.SetGlobalBuffer((__gm__ float*)maximum);
            s.SetGlobalBuffer((__gm__ float*)sum);
            upstream.SetGlobalBuffer((__gm__ float*)grad);
            out.SetGlobalBuffer((__gm__ T*)output);
            pBase = partialBase;
            pipe.InitBuffer(gBuf, (t.vocabTile + 1) * CV_N * sizeof(T));
            pipe.InitBuffer(maxBuf, t.cacheElements * sizeof(float));
            pipe.InitBuffer(sumBuf, t.cacheElements * sizeof(float));
            pipe.InitBuffer(labelBuf, t.cacheElements * sizeof(int64_t));
            pipe.InitBuffer(label32Buf, t.cacheElements * sizeof(int32_t));
            pipe.InitBuffer(partialBuf, (t.vectorChunk + 64) * sizeof(float));
            pipe.InitBuffer(outputBuf, t.vectorChunk * sizeof(T));
            pipe.InitBuffer(paramBuf, 64);
            Duplicate(logitBuf.template Get<float>(), 0.0f, t.vocabTile * CV_N);
            Duplicate(maxBuf.template Get<float>(), 0.0f, t.cacheElements);
            Duplicate(sumBuf.template Get<float>(), 1.0f, t.cacheElements);
            Duplicate(labelBuf.template Get<float>(), 0.0f, 2 * t.cacheElements);
            Duplicate(label32Buf.template Get<int32_t>(), 0, t.cacheElements);
            Duplicate(partialBuf.template Get<float>(), 0.0f, t.vectorChunk + 64);
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            auto params = paramBuf.template Get<float>();
            DataCopyExtParams cp{1, 4, 0, 0, 0};
            DataCopyPad(params, a, cp, DataCopyPadExtParams<float>{false, 0, 0, 0});
            DataCopyPad(params[8], upstream, cp, DataCopyPadExtParams<float>{false, 0, 0, 0});
            // The complete call's immutable metadata fits in UB. Load once
            // per AIV, then all V tasks reuse slices of this cache.
            cp.blockLen = t.n * sizeof(float);
            DataCopyPad(maxBuf.template Get<float>(), m, cp, DataCopyPadExtParams<float>{false, 0, 0, 0});
            DataCopyPad(sumBuf.template Get<float>(), s, cp, DataCopyPadExtParams<float>{false, 0, 0, 0});
            cp.blockLen = t.n * sizeof(int64_t);
            DataCopyPad(labelBuf.template Get<int64_t>(), y, cp, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            ChunkLossGradOpt::NarrowLabels((__ubuf__ int32_t*)label32Buf.template Get<int32_t>().GetPhyAddr(),
                                           (__ubuf__ int64_t*)labelBuf.template Get<int64_t>().GetPhyAddr(), t.n);
            SetFlag<HardEvent::MTE2_S>(0);
            WaitFlag<HardEvent::MTE2_S>(0);
            alphaValue = params.GetValue(0);
            scaleValue = params.GetValue(8);
            deferred = alphaValue < 1.0f || alphaValue > 65504.0f;
            if constexpr (options & ChunkLossGradOptions::HOIST_SUM_RECIPROCAL) {
                // A valid normalized forward cache has sum in [1,V]. Limit
                // the reciprocal candidate to this finite, normal range;
                // arbitrary tiny/large/nonfinite sums retain exact Div.
                sumReciprocalSafe = true;
                auto cachedSum = sumBuf.template Get<float>();
                for (uint32_t i = 0; i < t.n; ++i) {
                    const float denominator = cachedSum.GetValue(i);
                    sumReciprocalSafe = sumReciprocalSafe && denominator >= 1.0f && denominator <= float(t.v);
                }
            }
            sync.LFree(0);
            sync.LFree(1);
        }
    }
    __aicore__ inline uint64_t LogitAddress(uint32_t slot)
    {
        return uint64_t(logitBuf.template Get<float>()[slot * (t.vocabTile / 2) * CV_N].GetPhyAddr());
    }
    __aicore__ inline void MakeFullG(uint64_t task, uint64_t v0, uint32_t vc)
    {
        const uint32_t half = vc / 2;
        const uint32_t first = lane * half;
        const uint32_t storageRows = lane == 0 ? half : t.vocabTile - half;
        const uint64_t gBytes = (uint64_t(t.vocabTile) * t.tokenPitch * sizeof(T) + 511) / 512 * 512;
        for (uint32_t n0 = 0; n0 < t.n; n0 += CV_N) {
            const uint32_t nc = t.n - n0 < CV_N ? t.n - n0 : CV_N;
            const uint32_t np = (nc + 15) / 16 * 16;
            const uint32_t slot = fragment++ % 2;
            sync.WaitL(slot);
            auto maxima = maxBuf.template Get<float>()[n0];
            auto sums = sumBuf.template Get<float>()[n0];
            auto labels32 = label32Buf.template Get<int32_t>()[n0];
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            auto values = logitBuf.template Get<float>()[slot * (t.vocabTile / 2) * CV_N];
            auto nz = gBuf.template Get<T>();
            const float divisor = deferred ? 1.0f : alphaValue;
            if constexpr (options & ChunkLossGradOptions::REUSE_METADATA) {
                if (IsSameType<T, bfloat16_t>::value) {
                    constexpr bool hoistAlpha = (options & ChunkLossGradOptions::HOIST_ALPHA_RECIPROCAL) != 0;
                    if constexpr (options & ChunkLossGradOptions::HOIST_SUM_RECIPROCAL) {
                        if (sumReciprocalSafe) {
                            MakeGradientNZReuseMetadata<T, true, hoistAlpha, true>(
                                (__ubuf__ T*)nz.GetPhyAddr(), (__ubuf__ float*)values.GetPhyAddr(),
                                (__ubuf__ float*)maxima.GetPhyAddr(), (__ubuf__ float*)sums.GetPhyAddr(),
                                (__ubuf__ int32_t*)labels32.GetPhyAddr(), half, storageRows, nc, np, divisor,
                                v0 + first);
                        } else {
                            MakeGradientNZReuseMetadata<T, true, hoistAlpha, false>(
                                (__ubuf__ T*)nz.GetPhyAddr(), (__ubuf__ float*)values.GetPhyAddr(),
                                (__ubuf__ float*)maxima.GetPhyAddr(), (__ubuf__ float*)sums.GetPhyAddr(),
                                (__ubuf__ int32_t*)labels32.GetPhyAddr(), half, storageRows, nc, np, divisor,
                                v0 + first);
                        }
                    } else {
                        MakeGradientNZReuseMetadata<T, true, hoistAlpha, false>(
                            (__ubuf__ T*)nz.GetPhyAddr(), (__ubuf__ float*)values.GetPhyAddr(),
                            (__ubuf__ float*)maxima.GetPhyAddr(), (__ubuf__ float*)sums.GetPhyAddr(),
                            (__ubuf__ int32_t*)labels32.GetPhyAddr(), half, storageRows, nc, np, divisor, v0 + first);
                    }
                } else {
                    MakeGradientNZReuseMetadata<T, false>(
                        (__ubuf__ T*)nz.GetPhyAddr(), (__ubuf__ float*)values.GetPhyAddr(),
                        (__ubuf__ float*)maxima.GetPhyAddr(), (__ubuf__ float*)sums.GetPhyAddr(),
                        (__ubuf__ int32_t*)labels32.GetPhyAddr(), half, storageRows, nc, np, divisor, v0 + first);
                }
            } else if (IsSameType<T, bfloat16_t>::value) {
                MakeGradientNZ<T, true>((__ubuf__ T*)nz.GetPhyAddr(), (__ubuf__ float*)values.GetPhyAddr(),
                                        (__ubuf__ float*)maxima.GetPhyAddr(), (__ubuf__ float*)sums.GetPhyAddr(),
                                        (__ubuf__ int32_t*)labels32.GetPhyAddr(), half, storageRows, nc, np, divisor,
                                        v0 + first);
            } else {
                MakeGradientNZ<T, false>((__ubuf__ T*)nz.GetPhyAddr(), (__ubuf__ float*)values.GetPhyAddr(),
                                         (__ubuf__ float*)maxima.GetPhyAddr(), (__ubuf__ float*)sums.GetPhyAddr(),
                                         (__ubuf__ int32_t*)labels32.GetPhyAddr(), half, storageRows, nc, np, divisor,
                                         v0 + first);
            }
            sync.LFree(slot);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            const uint64_t address = G_L1_BASE + (task % 2) * gBytes + uint64_t(n0) * t.vocabTile * sizeof(T) +
                                     first * 16 * sizeof(T);
            // Same grouped NZ UB->L1 copy as FAG: lengths/gaps are32B blocks.
            asc_copy_ub2l1((__cbuf__ void*)address, (__ubuf__ void*)nz.GetPhyAddr(), uint16_t(np / 16),
                           uint16_t(storageRows), uint16_t(1), uint16_t(t.vocabTile - storageRows));
        }
        sync.GReady(task % 2);
    }
    __aicore__ inline void Reduce(uint64_t task, uint64_t v0, uint32_t vc)
    {
        sync.WaitP(task % 2);
        GlobalTensor<float> pgm;
        pgm.SetGlobalBuffer((__gm__ float*)(pBase + (task % 2) * t.partialBytes), t.partialBytes / 4);
        const uint64_t total = uint64_t(vc) * t.h;
        const uint64_t split = (((uint64_t(t.vocabTile) * t.h + 1) / 2 + 15) / 16) * 16;
        const uint64_t cut = split < total ? split : total;
        const uint64_t begin = lane == 0 ? 0 : cut, end = lane == 0 ? cut : total;
        auto p = partialBuf.template Get<float>();
        auto low = outputBuf.template Get<T>();
        for (uint64_t off = begin; off < end; off += t.vectorChunk) {
            const uint32_t count = end - off < t.vectorChunk ? end - off : t.vectorChunk;
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
            DataCopyExtParams cp{1, count * 4, 0, 0, 0};
            DataCopyPad(p, pgm[off], cp, DataCopyPadExtParams<float>{false, 0, 0, 0});
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            if (deferred) {
                ChunkLossGradOpt::AccumulateBlock<T, false, true, true>(
                    (__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ T*)low.GetPhyAddr(),
                    count, scaleValue, alphaValue);
            } else {
                ChunkLossGradOpt::AccumulateBlock<T, false, true, false>(
                    (__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ T*)low.GetPhyAddr(),
                    count, scaleValue, alphaValue);
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            cp.blockLen = count * sizeof(T);
            DataCopyPad(out[v0 * t.h + off], low, cp);
        }
        sync.PFree(task % 2);
    }

private:
    Tiling t;
    TPipe pipe;
    DirectSync sync;
    uint32_t lane = 0, fragment = 0;
    float alphaValue = 1.0f, scaleValue = 1.0f;
    bool deferred = false;
    bool sumReciprocalSafe = false;
    GM_ADDR pBase;
    GlobalTensor<float> a, m, s, upstream;
    GlobalTensor<int64_t> y;
    GlobalTensor<T> out;
    TBuf<QuePosition::VECCALC> logitBuf, gBuf, maxBuf, sumBuf, labelBuf, label32Buf, partialBuf, outputBuf, paramBuf;
};

// The universal kernel owns the scheduler, Block and Vector epilogue at the
// same lifetime level. All math remains in this single MIX kernel.
template <class T, class Tiling>
class GemmUniversal {
public:
    __aicore__ inline void Init(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR alpha, GM_ADDR maximum,
                                GM_ADDR sum, GM_ADDR grad, GM_ADDR output, GM_ADDR workspace, const Tiling& data)
    {
        t = data;
        hiddenAddr = hidden;
        weightAddr = weight;
        scheduler.Init(t);
        base = GetUserWorkspace(workspace) + uint64_t(scheduler.group) * t.coreWorkspaceBytes;
        vec.Init(labels, alpha, maximum, sum, grad, output, base, t, scheduler.lane);
    }
    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            ProduceG(0);
            for (uint64_t i = 0; i < scheduler.tasks; ++i) {
                if (i + 1 < scheduler.tasks) {
                    ProduceG(i + 1);
                }
                sync.WaitG(i % 2);
                if (i >= 2) {
                    sync.WaitPFree(i % 2);
                }
                Weight(i);
                sync.PReady(i % 2);
            }
            for (uint64_t i = scheduler.tasks > 2 ? scheduler.tasks - 2 : 0; i < scheduler.tasks; ++i) {
                sync.WaitPFree(i % 2);
            }
            sync.WaitLFree(0);
            sync.WaitLFree(1);
            block.Drain();
        }
        if ASCEND_IS_AIV {
            for (uint64_t i = 0; i < scheduler.tasks; ++i) {
                vec.MakeFullG(i, scheduler.V0(i), scheduler.Rows(i));
                if (i) {
                    vec.Reduce(i - 1, scheduler.V0(i - 1), scheduler.Rows(i - 1));
                }
            }
            const uint64_t last = scheduler.tasks - 1;
            vec.Reduce(last, scheduler.V0(last), scheduler.Rows(last));
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void ProduceG(uint64_t task)
    {
        const uint64_t v0 = scheduler.V0(task);
        const uint32_t vc = scheduler.Rows(task);
        auto la = Blaze::Gemm::MakeNDExtLayout<T>(vc, t.h, t.h);
        auto ga = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>((__gm__ T*)(weightAddr + v0 * t.h * sizeof(T))), la);
        for (uint32_t n0 = 0; n0 < t.n; n0 += CV_N) {
            const uint32_t nc = t.n - n0 < CV_N ? t.n - n0 : CV_N;
            const uint32_t slot = fragment++ % 2;
            auto lb = asc::te::frame_layout_format<asc::te::dn_ext_layout_ptn, asc::te::layout_trait_default<T>>{}(t.h,
                                                                                                                   nc);
            auto gb = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::gm>((__gm__ T*)(hiddenAddr + uint64_t(n0) * t.h * sizeof(T))),
                lb);
            auto lc = Blaze::Gemm::MakeNDExtLayout<float>(vc, nc, CV_N);
            auto ub = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::ub>((__ubuf__ float*)vec.LogitAddress(slot)), lc);
            sync.WaitLFree(slot);
            block.template Run<false, true>(ga, gb, ub, vc, nc, t.h);
            sync.LReady(slot);
        }
        block.Drain();
    }
    __aicore__ inline void Weight(uint64_t task)
    {
        const uint32_t vc = scheduler.Rows(task);
        const uint64_t bytes = (uint64_t(t.vocabTile) * t.tokenPitch * sizeof(T) + 511) / 512 * 512;
        auto la = asc::te::frame_layout_format<asc::te::nz_layout_ptn, asc::te::layout_trait_default<T>>{}(
            t.vocabTile, t.tokenPitch);
        auto ga = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::l1, T>(G_L1_BASE + (task % 2) * bytes),
                                       la);
        auto lb = Blaze::Gemm::MakeNDExtLayout<T>(t.n, t.h, t.h);
        auto gb = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>((__gm__ T*)hiddenAddr), lb);
        auto lc = Blaze::Gemm::MakeNDExtLayout<float>(vc, t.h, t.h);
        auto gc = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>((__gm__ float*)(base + (task % 2) * t.partialBytes)), lc);
        for (uint32_t h0 = 0; h0 < t.h; h0 += 256) {
            const uint32_t hc = t.h - h0 < 256 ? t.h - h0 : 256;
            auto b = gb.slice(asc::te::make_coord(0, int64_t(h0)), asc::te::make_shape(int64_t(t.n), int64_t(hc)));
            auto c = gc.slice(asc::te::make_coord(0, int64_t(h0)), asc::te::make_shape(int64_t(vc), int64_t(hc)));
            block.template Run<true, false>(ga, b, c, vc, hc, t.n);
        }
        block.Drain();
    }
    Tiling t;
    BlockScheduler<Tiling> scheduler;
    VectorStage<T, Tiling> vec;
    DirectBlock<T> block;
    DirectSync sync;
    GM_ADDR hiddenAddr;
    GM_ADDR weightAddr;
    GM_ADDR base;
    uint32_t fragment = 0;
};
} // namespace ChunkLossGradPGm
