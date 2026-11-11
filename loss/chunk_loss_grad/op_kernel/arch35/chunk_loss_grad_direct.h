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
#include "chunk_loss_grad_direct_block.h"
#include "chunk_loss_grad_direct_vector.h"
#include "chunk_loss_grad_direct_options.h"

namespace ChunkLossGradDirect {
using namespace AscendC;
constexpr uint32_t CV_N = 128;
constexpr uint32_t P_H = 256;
constexpr uint32_t G_L1_BASE = 256 * 1024;

template <bool separate>
class TransferCounter {
public:
    __aicore__ inline uint32_t Next(bool forP)
    {
        if constexpr (separate) {
            return forP ? p++ % 2 : l++ % 2;
        }
        return shared++ % 2;
    }

private:
    uint32_t shared = 0, l = 0, p = 0;
};

class DirectSync {
public:
    __aicore__ inline void TileReady(uint32_t s) { CrossCoreSetFlag<2, PIPE_FIX>(2 + s); }
    __aicore__ inline void WaitTile(uint32_t s) { CrossCoreWaitFlag<2, PIPE_V>(2 + s); }
    __aicore__ inline void TileFree(uint32_t s) { CrossCoreSetFlag<2, PIPE_V>(10 + s); }
    __aicore__ inline void WaitTileFree(uint32_t s) { CrossCoreWaitFlag<2, PIPE_FIX>(10 + s); }
    __aicore__ inline void GReady(uint32_t s) { CrossCoreSetFlag<2, PIPE_MTE3>(4 + s); }
    __aicore__ inline void WaitG(uint32_t s) { CrossCoreWaitFlag<2, PIPE_MTE1>(4 + s); }
    __aicore__ inline void PReady(uint32_t s) { CrossCoreSetFlag<2, PIPE_FIX>(6 + s); }
    __aicore__ inline void WaitP(uint32_t s) { CrossCoreWaitFlag<2, PIPE_V>(6 + s); }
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
    static constexpr bool separate = (options & ChunkLossGradOptions::SEPARATE_L_P) != 0;
    static constexpr bool doubleOutput = (options & ChunkLossGradOptions::OUTPUT_DOUBLE_BUFFER) != 0;

public:
    __aicore__ inline void Init(GM_ADDR labels, GM_ADDR alpha, GM_ADDR maximum, GM_ADDR sum, GM_ADDR grad,
                                GM_ADDR output, const Tiling& data, uint32_t laneId)
    {
        t = data;
        lane = laneId;
        // This first allocation is identical on AIC and both AIVs. AIC's
        // Fixpipe destination uses this logical UB offset, split along M.
        // L and P use the same two slots, with a common transfer sequence.
        // P needs the larger H256 pitch; M0 keeps its N128 row pitch.
        pipe.InitBuffer(sharedBuf, 2 * (t.vocabTile / 2) * P_H * sizeof(float));
        if constexpr (separate) {
            pipe.InitBuffer(logitBuf, 2 * (t.vocabTile / 2) * CV_N * sizeof(float));
        }
        if ASCEND_IS_AIV {
            y.SetGlobalBuffer((__gm__ int64_t*)labels);
            a.SetGlobalBuffer((__gm__ float*)alpha);
            m.SetGlobalBuffer((__gm__ float*)maximum);
            s.SetGlobalBuffer((__gm__ float*)sum);
            upstream.SetGlobalBuffer((__gm__ float*)grad);
            out.SetGlobalBuffer((__gm__ T*)output);
            pipe.InitBuffer(gBuf, (t.vocabTile + 1) * CV_N * sizeof(T));
            pipe.InitBuffer(maxBuf, t.cacheElements * sizeof(float));
            pipe.InitBuffer(sumBuf, t.cacheElements * sizeof(float));
            pipe.InitBuffer(labelBuf, t.cacheElements * sizeof(int64_t));
            pipe.InitBuffer(label32Buf, t.cacheElements * sizeof(int32_t));
            pipe.InitBuffer(outputBuf, (doubleOutput ? 2 : 1) * t.vectorChunk * sizeof(T));
            pipe.InitBuffer(paramBuf, 64);
            Duplicate(sharedBuf.template Get<float>(), 0.0f, t.vocabTile * P_H);
            if constexpr (separate) {
                Duplicate(logitBuf.template Get<float>(), 0.0f, t.vocabTile * CV_N);
            }
            Duplicate(maxBuf.template Get<float>(), 0.0f, t.cacheElements);
            Duplicate(sumBuf.template Get<float>(), 1.0f, t.cacheElements);
            Duplicate(labelBuf.template Get<float>(), 0.0f, 2 * t.cacheElements);
            Duplicate(label32Buf.template Get<int32_t>(), 0, t.cacheElements);
            Duplicate(outputBuf.template Get<T>(), T(0), (doubleOutput ? 2 : 1) * t.vectorChunk);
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
            sync.TileFree(0);
            sync.TileFree(1);
            if constexpr (separate) {
                sync.PFree(0);
                sync.PFree(1);
            }
            if constexpr (doubleOutput) {
                ReleaseOutput(0);
                ReleaseOutput(1);
                ReleaseOutput(2);
            }
        }
    }
    __aicore__ inline uint64_t TileAddress(uint32_t slot, bool forP = false)
    {
        if (separate && !forP) {
            return uint64_t(logitBuf.template Get<float>()[slot * (t.vocabTile / 2) * CV_N].GetPhyAddr());
        }
        return uint64_t(sharedBuf.template Get<float>()[slot * (t.vocabTile / 2) * P_H].GetPhyAddr());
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
            const uint32_t slot = transfers.Next(false);
            sync.WaitTile(slot);
            auto maxima = maxBuf.template Get<float>()[n0];
            auto sums = sumBuf.template Get<float>()[n0];
            auto labels32 = label32Buf.template Get<int32_t>()[n0];
            if constexpr (doubleOutput) {
                WaitOutput(2);
            } else {
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
            }
            auto values = separate ? logitBuf.template Get<float>()[slot * (t.vocabTile / 2) * CV_N] :
                                     sharedBuf.template Get<float>()[slot * (t.vocabTile / 2) * P_H];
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
            sync.TileFree(slot);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            const uint64_t address = G_L1_BASE + (task % 2) * gBytes + uint64_t(n0) * t.vocabTile * sizeof(T) +
                                     first * 16 * sizeof(T);
            // Same grouped NZ UB->L1 copy as FAG: lengths/gaps are32B blocks.
            asc_copy_ub2l1((__cbuf__ void*)address, (__ubuf__ void*)nz.GetPhyAddr(), uint16_t(np / 16),
                           uint16_t(storageRows), uint16_t(1), uint16_t(t.vocabTile - storageRows));
            if constexpr (doubleOutput) {
                ReleaseOutput(2);
            }
        }
        sync.GReady(task % 2);
    }
    __aicore__ inline void Finalize(uint64_t v0, uint32_t vc)
    {
        const uint32_t rows = vc / 2;
        const uint64_t first = v0 + lane * rows;
        for (uint32_t h0 = 0; h0 < t.h; h0 += P_H) {
            const uint32_t hc = t.h - h0 < P_H ? t.h - h0 : P_H;
            const uint32_t pitch = (hc + 15) / 16 * 16;
            const uint32_t slot = transfers.Next(true);
            if constexpr (separate) {
                sync.WaitP(slot);
            } else {
                sync.WaitTile(slot);
            }
            const uint32_t outputSlot = doubleOutput ? outputSequence++ % 2 : 0;
            if constexpr (doubleOutput) {
                WaitOutput(outputSlot);
            } else {
                SetFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
            }
            auto low = outputBuf.template Get<T>()[outputSlot * t.vectorChunk];
            auto p = sharedBuf.template Get<float>()[slot * (t.vocabTile / 2) * P_H];
            if (hc == P_H) {
                // Full H256 rows are contiguous in both UB tensors. Use
                // the existing flat VF instead of one inner loop per row.
                const uint32_t count = rows * P_H;
                if (deferred) {
                    ChunkLossGradOpt::AccumulateBlock<T, false, true, true>(
                        (__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ T*)low.GetPhyAddr(),
                        count, scaleValue, alphaValue);
                } else {
                    ChunkLossGradOpt::AccumulateBlock<T, false, true, false>(
                        (__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ T*)low.GetPhyAddr(),
                        count, scaleValue, alphaValue);
                }
            } else if (deferred) {
                FinalizeRows<T, true>((__ubuf__ T*)low.GetPhyAddr(), (__ubuf__ float*)p.GetPhyAddr(), rows, hc, pitch,
                                      scaleValue, alphaValue);
            } else {
                FinalizeRows<T, false>((__ubuf__ T*)low.GetPhyAddr(), (__ubuf__ float*)p.GetPhyAddr(), rows, hc, pitch,
                                       scaleValue, alphaValue);
            }
            if constexpr (separate) {
                sync.PFree(slot);
            } else {
                sync.TileFree(slot);
            }
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopyExtParams cp{uint16_t(rows), uint32_t(hc * sizeof(T)), 0, uint32_t((t.h - hc) * sizeof(T)), 0};
            DataCopyPad(out[first * t.h + h0], low, cp);
            if constexpr (doubleOutput) {
                ReleaseOutput(outputSlot);
            }
        }
    }
    __aicore__ inline void Drain()
    {
        if constexpr (doubleOutput) {
            WaitOutput(0);
            WaitOutput(1);
            WaitOutput(2);
        }
    }

private:
    __aicore__ inline void WaitOutput(uint32_t id) { WaitFlag<HardEvent::MTE3_V>(id); }
    __aicore__ inline void ReleaseOutput(uint32_t id) { SetFlag<HardEvent::MTE3_V>(id); }
    Tiling t;
    TPipe pipe;
    DirectSync sync;
    TransferCounter<separate> transfers;
    uint32_t lane = 0, outputSequence = 0;
    bool sumReciprocalSafe = false;
    float alphaValue = 1.0f, scaleValue = 1.0f;
    bool deferred = false;
    GlobalTensor<float> a, m, s, upstream;
    GlobalTensor<int64_t> y;
    GlobalTensor<T> out;
    TBuf<QuePosition::VECCALC> sharedBuf, logitBuf, gBuf, maxBuf, sumBuf, labelBuf, label32Buf, outputBuf, paramBuf;
};

// The universal kernel owns the scheduler, Block and Vector epilogue at the
// same lifetime level. All math remains in this single MIX kernel.
template <class T, class Tiling>
class GemmUniversal {
    static constexpr bool separate = IsSameType<T, bfloat16_t>::value &&
                                     ((ChunkLossGradOptions::BUILD_MASK & ChunkLossGradOptions::SEPARATE_L_P) != 0);

public:
    __aicore__ inline void Init(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR alpha, GM_ADDR maximum,
                                GM_ADDR sum, GM_ADDR grad, GM_ADDR output, GM_ADDR workspace, const Tiling& data)
    {
        t = data;
        hiddenAddr = hidden;
        weightAddr = weight;
        scheduler.Init(t);
        vec.Init(labels, alpha, maximum, sum, grad, output, t, scheduler.lane);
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
                Weight(i);
            }
            sync.WaitTileFree(0);
            sync.WaitTileFree(1);
            if constexpr (separate) {
                sync.WaitPFree(0);
                sync.WaitPFree(1);
            }
            block.Drain();
        }
        if ASCEND_IS_AIV {
            vec.MakeFullG(0, scheduler.V0(0), scheduler.Rows(0));
            for (uint64_t i = 0; i < scheduler.tasks; ++i) {
                if (i + 1 < scheduler.tasks) {
                    vec.MakeFullG(i + 1, scheduler.V0(i + 1), scheduler.Rows(i + 1));
                }
                vec.Finalize(scheduler.V0(i), scheduler.Rows(i));
            }
            vec.Drain();
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    struct LogitsEpilogue {
        GemmUniversal* owner;
        template <class C>
        __aicore__ inline void operator()(C& cc, uint32_t nc)
        {
            const uint32_t slot = owner->transfers.Next(false);
            auto lc = Blaze::Gemm::MakeNDExtLayout<float>(rows, nc, CV_N);
            auto ub = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::ub>((__ubuf__ float*)owner->vec.TileAddress(slot)), lc);
            owner->sync.WaitTileFree(slot);
            auto cp = asc::te::make_copy(asc::te::copy_l0c_to_ub{}, Blaze::Gemm::Tile::CopyL0C2UBTraitSplitM{});
            asc::te::l0c_to_ub_params params{asc::te::unit_flag_mode::enable_update};
            asc::te::copy(cp.with(params), ub, cc);
            owner->sync.TileReady(slot);
        }
        uint32_t rows;
    };
    __aicore__ inline void ProduceG(uint64_t task)
    {
        const uint64_t v0 = scheduler.V0(task);
        const uint32_t vc = scheduler.Rows(task);
        auto la = Blaze::Gemm::MakeNDExtLayout<T>(vc, t.h, t.h);
        auto ga = asc::te::make_tensor(
            asc::te::make_mem_ptr<asc::te::location::gm>((__gm__ T*)(weightAddr + v0 * t.h * sizeof(T))), la);
        if constexpr (ChunkLossGradOptions::BUILD_MASK & ChunkLossGradOptions::REUSE_LOGITS_WEIGHT) {
            if ((t.scheduleMode >> ChunkLossGradOptions::MODE_SHIFT) & ChunkLossGradOptions::REUSE_LOGITS_WEIGHT) {
                auto lb = asc::te::frame_layout_format<asc::te::dn_ext_layout_ptn, asc::te::layout_trait_default<T>>{}(
                    t.h, t.n);
                auto gb = asc::te::make_tensor(asc::te::make_mem_ptr<asc::te::location::gm>((__gm__ T*)hiddenAddr), lb);
                constexpr uint32_t groupN = (ChunkLossGradOptions::BUILD_MASK &
                                             ChunkLossGradOptions::LOGITS_GROUP_TWO) ?
                                                256 :
                                                512;
                LogitsEpilogue epilogue{this, vc};
                for (uint32_t n0 = 0; n0 < t.n; n0 += groupN) {
                    const uint32_t nc = t.n - n0 < groupN ? t.n - n0 : groupN;
                    auto b = gb.slice(asc::te::make_coord(0, int64_t(n0)),
                                      asc::te::make_shape(int64_t(t.h), int64_t(nc)));
                    block.template RunLogitsReuse<(ChunkLossGradOptions::BUILD_MASK &
                                                   ChunkLossGradOptions::REUSE_LOGITS_L0A) != 0>(ga, b, vc, nc, t.h,
                                                                                                 epilogue);
                }
                return;
            }
        }
        for (uint32_t n0 = 0; n0 < t.n; n0 += CV_N) {
            const uint32_t nc = t.n - n0 < CV_N ? t.n - n0 : CV_N;
            const uint32_t slot = transfers.Next(false);
            auto lb = asc::te::frame_layout_format<asc::te::dn_ext_layout_ptn, asc::te::layout_trait_default<T>>{}(t.h,
                                                                                                                   nc);
            auto gb = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::gm>((__gm__ T*)(hiddenAddr + uint64_t(n0) * t.h * sizeof(T))),
                lb);
            auto lc = Blaze::Gemm::MakeNDExtLayout<float>(vc, nc, CV_N);
            auto ub = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::ub>((__ubuf__ float*)vec.TileAddress(slot)), lc);
            sync.WaitTileFree(slot);
            block.template Run<false, true>(ga, gb, ub, vc, nc, t.h);
            sync.TileReady(slot);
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
        for (uint32_t h0 = 0; h0 < t.h; h0 += P_H) {
            const uint32_t hc = t.h - h0 < P_H ? t.h - h0 : P_H;
            const uint32_t slot = transfers.Next(true);
            auto b = gb.slice(asc::te::make_coord(0, int64_t(h0)), asc::te::make_shape(int64_t(t.n), int64_t(hc)));
            auto lc = Blaze::Gemm::MakeNDExtLayout<float>(vc, hc, P_H);
            auto c = asc::te::make_tensor(
                asc::te::make_mem_ptr<asc::te::location::ub>((__ubuf__ float*)vec.TileAddress(slot, true)), lc);
            if constexpr (separate) {
                sync.WaitPFree(slot);
            } else {
                sync.WaitTileFree(slot);
            }
            block.template Run<true, true>(ga, b, c, vc, hc, t.n);
            if constexpr (separate) {
                sync.PReady(slot);
            } else {
                sync.TileReady(slot);
            }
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
    TransferCounter<separate> transfers;
};
} // namespace ChunkLossGradDirect
