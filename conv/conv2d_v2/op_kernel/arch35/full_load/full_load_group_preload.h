/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * GroupPreloadProcessor: single-batch M-mode group-axis L1 double buffer.
 *
 * Event-gated ping-pong over the (group x batch) unit sequence — ported from
 * the ops-nn conv2d_small_kernel.h DB path (commit c3346829d, board-verified):
 *   - fmap ping-pong halves + optional weight halves (single region reloads
 *     under the adjacent drain gate when both halves do not fit)
 *   - bias/scale keep the single-region chained update (GBD / MTE2_FIX)
 *   - the group-tail prefetch rides after the last tile's K loop, between the
 *     MMAD and the Fixpipe: next group's bias 1-deep, +2 fmap/weight behind the
 *     MTE1 drain gate
 *   - the group loop is split into a peeled group 0, a steady segment [1, V-2)
 *     and the last two valid groups, so each segment's prefetch flavor
 *     (PF_STEADY / PF_TAIL1 / PF_NONE) is fixed at its cold entry and the deep
 *     path carries zero boundary branches
 *
 * Multi-batch keeps the FullLoadProcessor serial path (not ported yet).
 */
#ifndef FULL_LOAD_GROUP_PRELOAD_H
#define FULL_LOAD_GROUP_PRELOAD_H

#include "../conv2d_small_kernel_common.h"
#include "../conv2d_small_kernel_block_ctx.h"
#include "../conv2d_small_kernel_tile_ops.h"

namespace small_conv {

// ---- L1-unit ping-pong events (single-batch group preload path only) ----
// EVT_L1_BUF0/1: fmap-half ready (MTE2_MTE1), set after each unit's copy and
// waited by the unit's first tile. Ids 3/4 are free in this path (the legacy
// batch-DB path owning EVT_BATCH_BUF0/1 never runs alongside it).
constexpr event_t EVT_L1_BUF0 = static_cast<event_t>(3);
constexpr event_t EVT_L1_BUF1 = static_cast<event_t>(4);
// EVT_WL1_BUF0/1: weight-half ready (MTE2_MTE1). Ids 0/1 are free in both
// directions (M_MTE1 0/1 carry the L0 ping-pong instead).
constexpr event_t EVT_WL1_BUF0 = static_cast<event_t>(0);
constexpr event_t EVT_WL1_BUF1 = static_cast<event_t>(1);
// Adjacent drain gate (MTE1_MTE2) at each prefetch site: the Set is enqueued
// in MTE1 right after the issuing unit's last L0 loads, so the paired Wait
// lets the copy into the freed half start once those loads retire. Id 2 is
// free on this pair; no initial Set — a stale count would let the first
// prefetch overwrite a half still being read.
constexpr event_t EVT_L1_LOAD_GATE = static_cast<event_t>(2);

// Group-tail prefetch modes: the group loop's peeled/segment structure selects
// the flavor at a cold position, so the deep-path prefetch carries no
// boundary branches.
constexpr uint32_t PF_STEADY = 0; // +1 bias, +2 fmap/weight (groupIter+2 < validGroups)
constexpr uint32_t PF_TAIL1 = 1;  // +1 bias (+1 single-region weight), groupIter+2 == validGroups
constexpr uint32_t PF_NONE = 2;   // last valid group — nothing to prefetch

// Per-group bias L1 load with the single-region GBD handshake: the chained
// copy is gated by EVT_GROUP_BIAS_DONE (consumed at the group head BT / the
// N-split group tail), then posts EVT_BIAS_DONE for the group's own BT wait.
template <typename BlockCtx, typename TilingData>
struct LoadBiasL1GroupTool {
    using BiasT = typename BlockCtx::BiasT;
    __aicore__ inline void operator()(const BlockCtx& bc, const TilingData& tiling, GM_ADDR bias, uint32_t groupIter,
                                      const L1Layout& l1) const
    {
        uint64_t groupCoutOff = (static_cast<uint64_t>(bc.groupIdx) * bc.groupBlockStride + groupIter) *
                                bc.groupCoutStep;
        uint32_t bsOff = static_cast<uint32_t>(groupCoutOff) + bc.nIdx * tiling.singleCoreCo;
        GlobalTensor<BiasT> biasGm;
        biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ BiasT*>(bias) + bsOff);
        if (tiling.hasBias && bc.actualCo > 0) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            LocalTensor<BiasT> biasL1(TPosition::A1, l1.biasL1OffBytes, tiling.singleCoreCo);
            LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], bc.actualCo);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_BIAS_DONE);
        }
    }
};

// Per-group scale/relu L1 load: single region, FIX_MTE2 WAR-gated per table
// (the Fixpipe may still read the previous group's table). Also refreshes the
// GM tensors the Fixpipe needs for the SCALAR modes (GetValue reads).
template <typename BlockCtx, typename TilingData>
struct LoadScaleL1GroupTool {
    __aicore__ inline void operator()(const BlockCtx& bc, const TilingData& tiling, const ExtendParams* ep,
                                      uint32_t groupIter, const L1Layout& l1, GlobalTensor<uint64_t>& scale0Gm,
                                      GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                      GlobalTensor<float>& reluWeight1Gm) const
    {
        uint64_t groupCoutOff = (static_cast<uint64_t>(bc.groupIdx) * bc.groupBlockStride + groupIter) *
                                bc.groupCoutStep;
        uint32_t bsOff = static_cast<uint32_t>(groupCoutOff) + bc.nIdx * tiling.singleCoreCo;
        if (tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
            scale0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0) + bsOff);
            LocalTensor<uint64_t> scale0L1(TPosition::A1, l1.scale0L1OffBytes, tiling.singleCoreCo);
            SetFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
            WaitFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
            LoadChannelWiseL1FullLoad<uint64_t>(scale0L1, scale0Gm[0], bc.actualCo);
        } else if (tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
            scale0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0));
        }
        if (tiling.reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
            reluWeight0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0) + bsOff);
            LocalTensor<float> reluWeight0L1(TPosition::A1, l1.reluWeight0L1OffBytes, tiling.singleCoreCo);
            SetFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
            WaitFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
            LoadChannelWiseL1FullLoad<float>(reluWeight0L1, reluWeight0Gm[0], bc.actualCo);
        } else if (tiling.reluMode0 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
            reluWeight0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0));
        }
        if (tiling.dualOutput) {
            if (tiling.quantMode1 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
                scale1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale1) + bsOff);
                LocalTensor<uint64_t> scale1L1(TPosition::A1, l1.scale1L1OffBytes, tiling.singleCoreCo);
                SetFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
                WaitFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
                LoadChannelWiseL1FullLoad<uint64_t>(scale1L1, scale1Gm[0], bc.actualCo);
            } else if (tiling.quantMode1 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
                scale1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale1));
            }
            if (tiling.reluMode1 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
                reluWeight1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight1) + bsOff);
                LocalTensor<float> reluWeight1L1(TPosition::A1, l1.reluWeight1L1OffBytes, tiling.singleCoreCo);
                SetFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
                WaitFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
                LoadChannelWiseL1FullLoad<float>(reluWeight1L1, reluWeight1Gm[0], bc.actualCo);
            } else if (tiling.reluMode1 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
                reluWeight1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight1));
            }
        }
    }
};

template <typename BlockCtx, typename TilingData>
struct GroupPreloadProcessor {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    static constexpr uint32_t GK0 = BlockCtx::GK0;

    LoadFmapL1Tool<BlockCtx, TilingData> loadFmap_;
    LoadWeightL1Tool<BlockCtx, TilingData> loadWeight_;
    LoadBiasL1GroupTool<BlockCtx, TilingData> loadBias_;
    LoadScaleL1GroupTool<BlockCtx, TilingData> loadScale_;
    LoadBiasToBTTool<BlockCtx, TilingData> loadBiasToBt_;
    SetupLoad3DBaseTool<BlockCtx, TilingData> setupLoad3d_;
    LoadAL0Tool<BlockCtx> loadAl0_;
    LoadBL0Tool<BlockCtx> loadBl0_;
    InitMmadParamsTool<BlockCtx, TilingData> initMmadParams_;
    CopyOutTool<BlockCtx, TilingData> copyOut_;
    CalcActualCoForGroupIterTool<BlockCtx, TilingData> actualCoTool_;

    // Single-batch M-mode group preload pipeline.
    __aicore__ inline void operator()(const BlockCtx& bc, const TilingData& tiling, const FmapRange& r,
                                      const L1Layout& l1, bool wHalved, uint32_t al1ElemPerBuf, uint32_t bl1HalfElems,
                                      GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y, GM_ADDR y1,
                                      const ExtendParams* ep, uint32_t kL0MaxIter, uint64_t hwOut, uint32_t& l0pp) const
    {
        bool needLoadBias = true;
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE); // initial bias-region free
        const uint32_t groupCount = bc.singleGroupIter;
        const bool nsplitBiasRelease = tiling.hasBias && tiling.nL0 < tiling.nBL1;
        // Valid iters form a contiguous prefix (only the last can be invalid).
        uint32_t validGroups = 0;
        if (groupCount > 0) {
            uint32_t curPerGroupCo = bc.perGroupCo;
            if (tiling.groupOpt > 0 && !(bc.isGroupDimTail && bc.enlargeTail != 0)) {
                curPerGroupCo = tiling.coutOpt;
            }
            validGroups = (bc.nIdx * tiling.singleCoreCo < curPerGroupCo) ? groupCount : groupCount - 1;
        }

        GlobalTensor<uint64_t> scale0Gm;
        GlobalTensor<uint64_t> scale1Gm;
        GlobalTensor<float> reluWeight0Gm;
        GlobalTensor<float> reluWeight1Gm;

        // ==== Prologue: unit +0 = (g0, b0) with the bias copy in between the
        // fmap and the next-unit fmap; unit +1's fmap into the other half. Group
        // 1's weight rides along into its fresh half (never occupied before). ====
        if (validGroups > 0) {
            bc.curBatchIdx = bc.batchStart;
            // Bias first: the tiny copy posts the BT-ready signal before the big
            // fmap/weight copies, so the first MMAD never tails on the bias.
            loadBias_(bc, tiling, bias, 0, l1);
            {
                LocalTensor<FmapT> al1Buf0(TPosition::A1, 0, al1ElemPerBuf);
                LoadFmapGroup(bc, tiling, r, al1Buf0, x, 0);
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVT_L1_BUF0);
            LoadWeightGroup(bc, tiling, l1, filter, 0, 0, bl1HalfElems);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_WL1_BUF0);
            loadScale_(bc, tiling, ep, 0, l1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
            SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            if (validGroups > 1) {
                // Unit +1: (g1, b0) — single batch.
                {
                    LocalTensor<FmapT> al1Buf1(TPosition::A1, l1.al1BufBytes, al1ElemPerBuf);
                    LoadFmapGroup(bc, tiling, r, al1Buf1, x, 1);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVT_L1_BUF1);
                if (wHalved) {
                    LoadWeightGroup(bc, tiling, l1, filter, 1, 1, bl1HalfElems);
                    SetFlag<HardEvent::MTE2_MTE1>(EVT_WL1_BUF1);
                }
            }
        }

        // Unit pingpong counter, threaded through the unit bodies and the
        // prefetch.
        uint32_t dbPingpong = 0;
        // The group loop is split into a peeled group 0, a steady segment
        // [1, V-2), and the last two valid groups — each segment's prefetch
        // flavor (PF_*) is fixed at its cold entry, so the unit body and the
        // prefetch carry zero boundary branches.
        if (validGroups > 0) {
            // Group 0 (peeled): the prologue supplied its bias/scale/weight/
            // fmap, so there is no group-head update. The prefetch flavor
            // depends on V only.
            const uint32_t pf0 = validGroups > 2 ? PF_STEADY : (validGroups == 2 ? PF_TAIL1 : PF_NONE);
            bc.actualCo = actualCoTool_(bc, tiling, 0);
            uint32_t groupCoutOff = (bc.groupIdx * bc.groupBlockStride + 0) * bc.groupCoutStep;
            Load3DCtx ctx = setupLoad3d_(bc, tiling, r);
            ProcessUnitOneBatch(bc, tiling, l1, r, al1ElemPerBuf, bl1HalfElems, 0, groupCoutOff, needLoadBias, wHalved,
                                dbPingpong, x, filter, bias, y, y1, kL0MaxIter, hwOut, ctx, l0pp, scale0Gm, scale1Gm,
                                reluWeight0Gm, reluWeight1Gm, pf0);
            dbPingpong++;
            if (nsplitBiasRelease) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            needLoadBias = true;
        }
        // Steady groups [1, V-2): every prefetch target valid — the group head
        // and the unit-tail prefetch are fully branch-free.
        for (uint32_t groupIter = 1; groupIter + 2 < validGroups; groupIter++) {
            bc.actualCo = actualCoTool_(bc, tiling, groupIter);
            uint32_t groupCoutOff = (bc.groupIdx * bc.groupBlockStride + groupIter) * bc.groupCoutStep;
            // Group-head scale/relu update (single region, FIX-drain gated).
            loadScale_(bc, tiling, ep, groupIter, l1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
            SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            Load3DCtx ctx = setupLoad3d_(bc, tiling, r);
            ProcessUnitOneBatch(bc, tiling, l1, r, al1ElemPerBuf, bl1HalfElems, groupIter, groupCoutOff, needLoadBias,
                                wHalved, dbPingpong, x, filter, bias, y, y1, kL0MaxIter, hwOut, ctx, l0pp, scale0Gm,
                                scale1Gm, reluWeight0Gm, reluWeight1Gm, PF_STEADY);
            dbPingpong++;
            if (nsplitBiasRelease) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            needLoadBias = true;
        }
        // Group V-2 (when distinct from group 0): only the +1 bias and the
        // single-region +1 weight remain valid prefetch targets.
        if (validGroups >= 3) {
            const uint32_t groupIter = validGroups - 2;
            bc.actualCo = actualCoTool_(bc, tiling, groupIter);
            uint32_t groupCoutOff = (bc.groupIdx * bc.groupBlockStride + groupIter) * bc.groupCoutStep;
            loadScale_(bc, tiling, ep, groupIter, l1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
            SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            Load3DCtx ctx = setupLoad3d_(bc, tiling, r);
            ProcessUnitOneBatch(bc, tiling, l1, r, al1ElemPerBuf, bl1HalfElems, groupIter, groupCoutOff, needLoadBias,
                                wHalved, dbPingpong, x, filter, bias, y, y1, kL0MaxIter, hwOut, ctx, l0pp, scale0Gm,
                                scale1Gm, reluWeight0Gm, reluWeight1Gm, PF_TAIL1);
            dbPingpong++;
            if (nsplitBiasRelease) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            needLoadBias = true;
        }
        // Last valid group V-1: nothing left to prefetch — PF_NONE compiles
        // the unit-tail call away.
        if (validGroups >= 2) {
            const uint32_t groupIter = validGroups - 1;
            bc.actualCo = actualCoTool_(bc, tiling, groupIter);
            uint32_t groupCoutOff = (bc.groupIdx * bc.groupBlockStride + groupIter) * bc.groupCoutStep;
            loadScale_(bc, tiling, ep, groupIter, l1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
            SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            Load3DCtx ctx = setupLoad3d_(bc, tiling, r);
            ProcessUnitOneBatch(bc, tiling, l1, r, al1ElemPerBuf, bl1HalfElems, groupIter, groupCoutOff, needLoadBias,
                                wHalved, dbPingpong, x, filter, bias, y, y1, kL0MaxIter, hwOut, ctx, l0pp, scale0Gm,
                                scale1Gm, reluWeight0Gm, reluWeight1Gm, PF_NONE);
            dbPingpong++;
            if (nsplitBiasRelease) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            needLoadBias = true;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
    }

private:
    // Light per-group GM setup + fmap copy into the given half.
    __aicore__ inline void LoadFmapGroup(const BlockCtx& bc, const TilingData& tiling, const FmapRange& r,
                                         LocalTensor<FmapT>& al1, GM_ADDR x, uint32_t groupIter) const
    {
        uint64_t groupChanOff = (static_cast<uint64_t>(bc.groupIdx) * bc.groupBlockStride + groupIter) *
                                bc.groupCinStep;
        uint64_t hwIn = static_cast<uint64_t>(tiling.hin) * tiling.win;
        GlobalTensor<FmapT> fmapGm;
        if constexpr (BlockCtx::isNHWCin) {
            uint64_t batchFmapOff = static_cast<uint64_t>(bc.curBatchIdx) * tiling.cin * hwIn;
            fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + batchFmapOff + groupChanOff, tiling.cin * hwIn);
        } else {
            uint64_t batchFmapOff = static_cast<uint64_t>(bc.curBatchIdx) * tiling.cin * hwIn;
            fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + batchFmapOff +
                                       groupChanOff * static_cast<uint64_t>(tiling.hin) * tiling.win,
                                   tiling.cin * hwIn);
        }
        loadFmap_(bc, tiling, r, fmapGm, al1);
    }

    // Light per-group GM setup + weight copy into the given half.
    __aicore__ inline void LoadWeightGroup(const BlockCtx& bc, const TilingData& tiling, const L1Layout& l1,
                                           GM_ADDR filter, uint32_t groupIter, uint32_t bl1Half,
                                           uint32_t bl1HalfElems) const
    {
        GlobalTensor<WeightT> filterGm;
        if constexpr (BlockCtx::weightFmt == ConvFormat::NCHW) {
            uint32_t groupCoutOff = (bc.groupIdx * bc.groupBlockStride + groupIter) * bc.groupCoutStep;
            uint32_t khkw = tiling.kh * tiling.kw;
            uint64_t wtOff = static_cast<uint64_t>(groupCoutOff + bc.nIdxStart) * tiling.singleCoreCi * khkw;
            filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter) + wtOff,
                                     static_cast<uint64_t>(tiling.singleCoreCo) * tiling.singleCoreCi * khkw);
        } else {
            uint32_t n1PerGroup = static_cast<uint32_t>(AlignB(bc.groupCoutStep, GN0)) / GN0;
            uint64_t weightOneIterNz = static_cast<uint64_t>(bc.k1Total) * n1PerGroup * GN0 * BlockCtx::GK0;
            uint64_t weightOffset = (static_cast<uint64_t>(bc.groupIdx) * bc.groupBlockStride + groupIter) *
                                    weightOneIterNz;
            filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter) + weightOffset, weightOneIterNz);
        }
        const uint32_t bl1HalfBytes = bl1HalfElems * sizeof(WeightT);
        LocalTensor<WeightT> bl1(TPosition::B1, l1.bl1OffBytes + bl1Half * bl1HalfBytes, bl1HalfElems);
        loadWeight_(bc, tiling, filterGm, bl1);
    }

    // Group-tail prefetch, steady flavor (groupIter+2 < validGroups): every
    // target exists — zero boundary branches. The next group's bias (1-deep,
    // ahead of the drain gate — its own GBD handshake gates the copy) and the
    // +2 fmap/weight behind the drain gate, overlapping the Fixpipe and the
    // whole next unit.
    __aicore__ inline void PrefetchSteady(const BlockCtx& bc, const TilingData& tiling, const FmapRange& r,
                                          const L1Layout& l1, uint32_t al1ElemPerBuf, uint32_t bl1HalfElems, GM_ADDR x,
                                          GM_ADDR filter, GM_ADDR bias, uint32_t groupIter, bool wHalved,
                                          uint32_t dbPingpong) const
    {
        const uint32_t weightNext = groupIter + (wHalved ? 2 : 1);
        const uint32_t wHalf = wHalved ? (groupIter & 1) : 0; // freed half = groupIter&1
        loadBias_(bc, tiling, bias, groupIter + 1, l1);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_L1_LOAD_GATE);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_L1_LOAD_GATE);
        LocalTensor<FmapT> al1Next(TPosition::A1, (dbPingpong & 1) * l1.al1BufBytes, al1ElemPerBuf);
        LoadFmapGroup(bc, tiling, r, al1Next, x, groupIter + 2);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(EVT_L1_BUF0 + (dbPingpong & 1)));
        LoadWeightGroup(bc, tiling, l1, filter, weightNext, wHalf, bl1HalfElems);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(EVT_WL1_BUF0 + wHalf));
    }

    // Group-tail prefetch, tail flavor (groupIter+2 == validGroups): only the
    // +1 bias (and the single-region +1 weight) remains valid. With weight
    // halves there is no target left at all — no copy, no drain gate.
    __aicore__ inline void PrefetchTail1(const BlockCtx& bc, const TilingData& tiling, const L1Layout& l1,
                                         uint32_t bl1HalfElems, GM_ADDR filter, GM_ADDR bias, uint32_t groupIter,
                                         bool wHalved) const
    {
        loadBias_(bc, tiling, bias, groupIter + 1, l1);
        if (!wHalved) {
            SetFlag<HardEvent::MTE1_MTE2>(EVT_L1_LOAD_GATE);
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_L1_LOAD_GATE);
            LoadWeightGroup(bc, tiling, l1, filter, groupIter + 1, 0, bl1HalfElems);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(EVT_WL1_BUF0));
        }
    }

    // K-loop with the deferred MTE2_FIX drain: the bias/scale copy overlaps
    // the whole chunk of MMAD iterations; the wait sits right before the
    // caller issues this group's first Fixpipe.
    __aicore__ inline void MmadAccumulateTileDB(const BlockCtx& bc, const TilingData& tiling, LocalTensor<FmapT>& al1,
                                                LocalTensor<WeightT>& bl1, LocalTensor<L0cT>& cl0, uint32_t curMAlign,
                                                uint32_t mmadN, uint32_t kL0MaxIter, const Load3DCtx& ctx,
                                                const L1Layout& l1, bool& needLoadBias, uint32_t nOff, uint32_t curN,
                                                uint32_t& l0pp) const
    {
        MmadParams mp;
        initMmadParams_(bc, tiling, mp, curMAlign, mmadN);
        const bool isNSplit = tiling.nL0 < tiling.nBL1;
        const bool fixParamPending = needLoadBias;
        for (uint32_t kl0 = 0; kl0 < kL0MaxIter; kl0++) {
            uint32_t kOff = kl0 * tiling.kL0;
            uint32_t curK = tiling.kL0;
            uint32_t curKAL0 = tiling.kL0;
            if (kl0 == kL0MaxIter - 1) {
                curKAL0 = bc.kTotalFmap % tiling.kL0;
                curKAL0 = (curKAL0 == 0) ? tiling.kL0 : curKAL0;
                curK = static_cast<uint32_t>(AlignB(curKAL0, GK0));
            }
            uint32_t buf = l0pp & 1;
            event_t ev = static_cast<event_t>(buf);
            LocalTensor<FmapT> al0(TPosition::A2, buf * AL0_BUF_BYTES, BlockCtx::AL0_BUF_ELEMS);
            LocalTensor<WeightT> bl0(TPosition::B2, buf * BL0_BUF_BYTES, BlockCtx::BL0_BUF_ELEMS);

            WaitFlag<HardEvent::M_MTE1>(ev);
            loadAl0_(al1, al0, kOff, curKAL0, ctx);
            loadBl0_(bc, bl0, bl1, kOff, curK, nOff, mmadN);
            if (tiling.hasBias) {
                if (needLoadBias) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVT_BIAS_DONE);
                }
                if (kl0 == 0 && (needLoadBias || isNSplit)) {
                    loadBiasToBt_(bc, tiling, l1, nOff, curN);
                    if constexpr (!BlockCtx::isHw) {
                        if (needLoadBias && !isNSplit) {
                            SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                        }
                    }
                }
            }
            needLoadBias = false;
            SetFlag<HardEvent::M_MTE1>(ev);
            WaitFlag<HardEvent::M_MTE1>(ev);

            mp.k = curKAL0;
            mp.unitFlag = (kl0 == kL0MaxIter - 1) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
            Mmad(cl0, al0, bl0, mp);
            mp.cmatrixInitVal = false;
            mp.cmatrixSource = false;
            SetFlag<HardEvent::M_MTE1>(ev);
            l0pp++;
        }
        if (fixParamPending) {
            WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
        }
    }

    // Full-M-section tile: per-M-tile Load3D setup + the peeled N axis (full
    // N tiles branch-free plus the tail-clamped last N tile). No prefetch —
    // the last M tile is peeled out in the unit body.
    __aicore__ inline void ProcessMTileDB(const BlockCtx& bc, const TilingData& tiling, const L1Layout& l1,
                                          LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1, uint32_t kL0MaxIter,
                                          bool& needLoadBias, uint32_t mOff, uint32_t curM, uint64_t hwOut, GM_ADDR y,
                                          GM_ADDR y1, uint32_t groupCoutOff, GlobalTensor<uint64_t>& scale0Gm,
                                          GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                          GlobalTensor<float>& reluWeight1Gm, Load3DCtx& ctx, uint32_t& l0pp) const
    {
        uint32_t curMAlign = static_cast<uint32_t>(AlignB(curM, GM0));
        uint32_t posM = mOff + (bc.mIdxStart % static_cast<uint32_t>(tiling.wout));
        ctx.xmTmp = ((static_cast<uint64_t>(curMAlign) & MASK_16) << MSTEP_OFFSET) |
                    ((static_cast<uint64_t>(posM) & MASK_16) << POSM_OFFSET);
        SetLoadDataRepeatWithStride(LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(curMAlign / GM0)));

        const uint32_t outOff = bc.mIdxStart + mOff;
        uint32_t nOff = 0;
        for (; nOff + tiling.nL0 < bc.actualCo; nOff += tiling.nL0) {
            uint32_t curMmadNTile = static_cast<uint32_t>(AlignB(tiling.nL0, GN0));
            LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
            MmadAccumulateTileDB(bc, tiling, al1, bl1, cl0, curMAlign, curMmadNTile, kL0MaxIter, ctx, l1, needLoadBias,
                                 nOff, tiling.nL0, l0pp);
            copyOut_.template DoCopyOut<OutputT, 0>(bc, tiling, y, cl0, l1, outOff, curM, curMAlign, tiling.nL0, 1,
                                                    static_cast<uint32_t>(hwOut), nOff, groupCoutOff, scale0Gm,
                                                    scale1Gm, reluWeight0Gm, reluWeight1Gm);
            if (tiling.dualOutput) {
                copyOut_.template DoCopyOut<Output1T, 1>(bc, tiling, y1, cl0, l1, outOff, curM, curMAlign, tiling.nL0,
                                                         1, static_cast<uint32_t>(hwOut), nOff, groupCoutOff, scale0Gm,
                                                         scale1Gm, reluWeight0Gm, reluWeight1Gm);
            }
        }
        uint32_t curN = bc.actualCo - nOff;
        uint32_t curMmadNTile = static_cast<uint32_t>(AlignB(curN, GN0));
        LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
        MmadAccumulateTileDB(bc, tiling, al1, bl1, cl0, curMAlign, curMmadNTile, kL0MaxIter, ctx, l1, needLoadBias,
                             nOff, curN, l0pp);
        copyOut_.template DoCopyOut<OutputT, 0>(bc, tiling, y, cl0, l1, outOff, curM, curMAlign, curN, 1,
                                                static_cast<uint32_t>(hwOut), nOff, groupCoutOff, scale0Gm, scale1Gm,
                                                reluWeight0Gm, reluWeight1Gm);
        if (tiling.dualOutput) {
            copyOut_.template DoCopyOut<Output1T, 1>(bc, tiling, y1, cl0, l1, outOff, curM, curMAlign, curN, 1,
                                                     static_cast<uint32_t>(hwOut), nOff, groupCoutOff, scale0Gm,
                                                     scale1Gm, reluWeight0Gm, reluWeight1Gm);
        }
    }

    // Single-batch unit body: one unit per group — the weight-half entry wait
    // is unconditional. After the last tile's K loop the group-tail prefetch
    // selected by pfMode rides between the MMAD and the Fixpipe.
    __aicore__ inline void ProcessUnitOneBatch(const BlockCtx& bc, const TilingData& tiling, const L1Layout& l1,
                                               const FmapRange& r, uint32_t al1ElemPerBuf, uint32_t bl1HalfElems,
                                               uint32_t groupIter, uint32_t groupCoutOff, bool& needLoadBias,
                                               bool wHalved, uint32_t dbPingpong, GM_ADDR x, GM_ADDR filter,
                                               GM_ADDR bias, GM_ADDR y, GM_ADDR y1, uint32_t kL0MaxIter, uint64_t hwOut,
                                               Load3DCtx& ctx, uint32_t& l0pp, GlobalTensor<uint64_t>& scale0Gm,
                                               GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                               GlobalTensor<float>& reluWeight1Gm, uint32_t pfMode) const
    {
        uint32_t curBuf = dbPingpong & 0x1;
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(EVT_L1_BUF0 + curBuf));
        uint32_t wHalf = wHalved ? (groupIter & 1) : 0; // freed half = groupIter&1
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(EVT_WL1_BUF0 + wHalf));
        LocalTensor<FmapT> al1Cur(TPosition::A1, curBuf * l1.al1BufBytes, al1ElemPerBuf);
        const uint32_t bl1HalfBytes = bl1HalfElems * sizeof(WeightT);
        LocalTensor<WeightT> bl1Cur(TPosition::B1, l1.bl1OffBytes + wHalf * bl1HalfBytes, bl1HalfElems);
        // Loop-invariant M-axis bounds: the member reads leave the loop.
        const uint32_t hoL0 = bc.hoL0;
        const uint32_t actualM = bc.actualM;
        uint32_t mOff = 0;
        for (; mOff + hoL0 < actualM; mOff += hoL0) {
            ProcessMTileDB(bc, tiling, l1, al1Cur, bl1Cur, kL0MaxIter, needLoadBias, mOff, hoL0, hwOut, y, y1,
                           groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, ctx, l0pp);
        }
        // Last M tile (clamped curM): its last N tile carries the unit-tail
        // prefetch between the MMAD and the Fixpipe, behind the drain gate.
        uint32_t curM = actualM - mOff;
        uint32_t curMAlign = static_cast<uint32_t>(AlignB(curM, GM0));
        uint32_t posM = mOff + (bc.mIdxStart % static_cast<uint32_t>(tiling.wout));
        ctx.xmTmp = ((static_cast<uint64_t>(curMAlign) & MASK_16) << MSTEP_OFFSET) |
                    ((static_cast<uint64_t>(posM) & MASK_16) << POSM_OFFSET);
        SetLoadDataRepeatWithStride(LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(curMAlign / GM0)));

        const uint32_t outOff = bc.mIdxStart + mOff;
        uint32_t nOff = 0;
        for (; nOff + tiling.nL0 < bc.actualCo; nOff += tiling.nL0) {
            uint32_t curMmadNTile = static_cast<uint32_t>(AlignB(tiling.nL0, GN0));
            LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
            MmadAccumulateTileDB(bc, tiling, al1Cur, bl1Cur, cl0, curMAlign, curMmadNTile, kL0MaxIter, ctx, l1,
                                 needLoadBias, nOff, tiling.nL0, l0pp);
            copyOut_.template DoCopyOut<OutputT, 0>(bc, tiling, y, cl0, l1, outOff, curM, curMAlign, tiling.nL0, 1,
                                                    static_cast<uint32_t>(hwOut), nOff, groupCoutOff, scale0Gm,
                                                    scale1Gm, reluWeight0Gm, reluWeight1Gm);
            if (tiling.dualOutput) {
                copyOut_.template DoCopyOut<Output1T, 1>(bc, tiling, y1, cl0, l1, outOff, curM, curMAlign, tiling.nL0,
                                                         1, static_cast<uint32_t>(hwOut), nOff, groupCoutOff, scale0Gm,
                                                         scale1Gm, reluWeight0Gm, reluWeight1Gm);
            }
        }
        uint32_t curN = bc.actualCo - nOff;
        LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
        MmadAccumulateTileDB(bc, tiling, al1Cur, bl1Cur, cl0, curMAlign, static_cast<uint32_t>(AlignB(curN, GN0)),
                             kL0MaxIter, ctx, l1, needLoadBias, nOff, curN, l0pp);
#ifdef SK_PRELOAD_NO_PF
        // Debug switch: -DSK_PRELOAD_NO_PF disables every group-tail prefetch while
        // keeping the split group-loop structure (each unit waits on its prologue copy).
        (void)pfMode;
#else
        if (pfMode == PF_STEADY) {
            PrefetchSteady(bc, tiling, r, l1, al1ElemPerBuf, bl1HalfElems, x, filter, bias, groupIter, wHalved,
                           dbPingpong);
        } else if (pfMode == PF_TAIL1) {
            PrefetchTail1(bc, tiling, l1, bl1HalfElems, filter, bias, groupIter, wHalved);
        }
#endif
        copyOut_.template DoCopyOut<OutputT, 0>(bc, tiling, y, cl0, l1, outOff, curM, curMAlign, curN, 1,
                                                static_cast<uint32_t>(hwOut), nOff, groupCoutOff, scale0Gm, scale1Gm,
                                                reluWeight0Gm, reluWeight1Gm);
        if (tiling.dualOutput) {
            copyOut_.template DoCopyOut<Output1T, 1>(bc, tiling, y1, cl0, l1, outOff, curM, curMAlign, curN, 1,
                                                     static_cast<uint32_t>(hwOut), nOff, groupCoutOff, scale0Gm,
                                                     scale1Gm, reluWeight0Gm, reluWeight1Gm);
        }
    }
};

} // namespace small_conv

#endif // FULL_LOAD_GROUP_PRELOAD_H
