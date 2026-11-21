/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * FullLoadProcessor: fmap + weight fully resident in L1, scheme-driven chunk
 * loop with L0A/L0B ping-pong and a K-loop per chunk. Keeps the FULL ops-nn
 * feature set: group-axis loop (M-mode), inner-batch double buffering, N-split,
 * dual-output.
 *
 * Mode-agnostic: the M-mode / HW-mode spatial iteration (partition, group
 * loop, chunk loop, fixpipe geometry, block-window Load3D) is delegated to the
 * Scheme module, so this processor composes with either scheme.
 */
#ifndef FULL_LOAD_PROCESSOR_H
#define FULL_LOAD_PROCESSOR_H

#include "../conv2d_small_kernel_common.h"
#include "../conv2d_small_kernel_block_ctx.h"
#include "../conv2d_small_kernel_tile_ops.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData, typename Scheme, int8_t InnerBatchMode = 0,
          typename CopyOutT = CopyOutTool<BlockCtx, TilingData>>
struct FullLoadProcessor {
    // InnerBatchMode is the tiling-key InnerBatch SEL value (defaults to
    // SINGLE): the folded mode's small per-instruction branches live here so
    // the innerbatch processor (a subclass) reuses these functions as-is.
    static constexpr bool isInnerBatchFlag = InnerBatchMode != 0;
    static constexpr bool isKernel1x1Ib = InnerBatchMode == static_cast<int8_t>(ConvInnerBatch::KERNEL_1X1_MULTI_BATCH);

    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    static constexpr uint32_t GK0 = BlockCtx::GK0;
    static constexpr uint32_t GK0Fmap = BlockCtx::GK0Fmap;

    Scheme scheme_;
    ComputeL1LayoutTool<BlockCtx, TilingData> l1Layout_;
    SetupGmTool<BlockCtx, TilingData> setupGm_;
    LoadWeightL1Tool<BlockCtx, TilingData> loadWeight_;
    LoadBiasScaleL1Tool<BlockCtx, TilingData> loadBiasScale_;
    LoadBiasToBTTool<BlockCtx, TilingData> loadBiasToBt_;
    SetupLoad3DBaseTool<BlockCtx, TilingData, InnerBatchMode> setupLoad3d_;
    LoadAL0Tool<BlockCtx> loadAl0_;
    LoadBL0Tool<BlockCtx> loadBl0_;
    InitMmadParamsTool<BlockCtx, TilingData> initMmadParams_;
    CopyOutT copyOut_;

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        if constexpr (AscendC::IsSameType<FmapT, float>::value) {
            if (tiling.hf32Enable) {
                SetHF32Mode(tiling.hf32Enable);
                SetHF32TransMode(tiling.hf32TransMode);
            } else {
                SetHF32Mode(0);
                SetHF32TransMode(0);
            }
        }
        FmapRange blockWindow = scheme_.ResolveBlockWindow(blockCtx, tiling);
        uint32_t al1ElemPerBuf = blockWindow.curHi * blockWindow.orgWin * blockCtx.cinAligned;
        uint32_t bl1ElemCount = blockCtx.k1Total * blockCtx.n1PerCore * GN0 * GK0;

        // enableBatchDoubleBuffer: only when the complete two-buffer layout
        // (fmap x2 + weight + bias/scale/relu tails) fits in L1.
        L1Layout l1Two = l1Layout_(tiling, 2, al1ElemPerBuf, bl1ElemCount);
        bool enableBatchDoubleBuffer = (blockCtx.singleCoreBatch > 1) && (l1Two.endBytes <= TOTAL_L1_SIZE);
        L1Layout l1Layout = enableBatchDoubleBuffer ? l1Two : l1Layout_(tiling, 1, al1ElemPerBuf, bl1ElemCount);

        LocalTensor<FmapT> al1(TPosition::A1, 0, l1Layout.al1ElemCount);
        LocalTensor<WeightT> bl1(TPosition::B1, l1Layout.bl1OffBytes, l1Layout.bl1ElemCount);

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        uint32_t l0pp = 0;

        // Group-axis preload (full DB: fmap halves + weight halves): groups > 1
        // (any batch count), both halved regions must fit L1; otherwise serial.
        if (scheme_.GroupIters(blockCtx) > 1) {
            L1Layout l1Full = l1Layout_(tiling, 2, al1ElemPerBuf, bl1ElemCount * 2);
            if (l1Full.endBytes <= TOTAL_L1_SIZE) {
                ProcessGroupPreload(blockCtx, tiling, blockWindow, l1Full, x, filter, bias, y,
                                    (tiling.dualOutput != 0) ? ep->y1 : y, ep, 0, l0pp);
                WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
                WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
                return;
            }
        }
        Process(blockCtx, tiling, blockWindow, l1Layout, x, filter, bias, y, ep, enableBatchDoubleBuffer, al1, bl1,
                l0pp);

        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    }

protected:
    // Unified group-axis / inner-batch / spatial-chunk / N-tile loop with the
    // full-load L1-residency protocol. EVT_GROUP_L1_DONE serializes the L1
    // buffer reuse across group iterations; the bias handshake degenerates to
    // a single balanced arm/wait for the HW scheme's trivial one-step plan.
    __aicore__ inline void Process(const BlockCtx& blockCtx, const TilingData& tiling, const FmapRange& blockWindow,
                                   const L1Layout& l1Layout, GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                   const ExtendParams* ep, bool enableBatchDoubleBuffer, LocalTensor<FmapT>& al1,
                                   LocalTensor<WeightT>& bl1, uint32_t& l0pp) const
    {
        GM_ADDR y1 = (tiling.dualOutput != 0) ? ep->y1 : y;
        bool needLoadBias = true;
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            GroupPlan groupPlan = scheme_.GroupAt(blockCtx, tiling, groupIter);
            if (!groupPlan.valid) {
                continue;
            }
            // Per-iteration actual co (legacy CalcActualCoForGroupIter side
            // effect): all downstream consumers (N loop bounds, bias/scale
            // loads, fixpipe nSize) must see this iteration's value.
            blockCtx.actualCo = groupPlan.actualCo;
            // Tail merged group: clamp the load extent to the remaining channels.
            uint32_t curGroupCin = blockCtx.groupCinStep;
            if (groupPlan.groupChanOff + blockCtx.groupCinStep > static_cast<uint32_t>(tiling.cin)) {
                curGroupCin = static_cast<uint32_t>(tiling.cin) - groupPlan.groupChanOff;
            }
            // Tail merged group: clamp the Mmad K extent likewise, or the last K blocks Mmad stale A1.
            uint32_t kTotalCur = blockCtx.kTotalFmap;
            if (curGroupCin < blockCtx.groupCinStep) {
                kTotalCur = static_cast<uint32_t>(AlignB(curGroupCin, GK0Fmap)) * tiling.kh * tiling.kw;
            }

            WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
            GlobalTensor<FmapT> fmapGm;
            GlobalTensor<WeightT> filterGm;
            GlobalTensor<BiasT> biasGm;
            GlobalTensor<OutputT> outputGm;
            GlobalTensor<Output1T> output1Gm;
            GlobalTensor<uint64_t> scale0Gm, scale1Gm;
            GlobalTensor<float> reluWeight0Gm, reluWeight1Gm;
            setupGm_(blockCtx, tiling, x, filter, bias, y, ep, groupIter, groupPlan.groupCoutOff,
                     groupPlan.groupChanOff, scheme_.OutBaseOff(blockCtx, tiling), fmapGm, filterGm, biasGm, outputGm,
                     output1Gm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);

            // Bias-L1 handoff wait: only when a bias reload actually happens.
            // The event is armed once at entry and re-armed by the BT load /
            // the iteration end; an unconditional wait would unbalance it for
            // !hasBias and deadlock the M pipe.
            if (tiling.hasBias) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            loadBiasScale_(blockCtx, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, l1Layout);
            SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));

            // Block-level Load3D context: the whole block window stays in L1
            // and the chunk loop selects its window via POSM.
            Load3DCtx ctx = setupLoad3d_(blockCtx, tiling, blockWindow, scheme_.BlockBasePosM(blockCtx, tiling));
            if (blockCtx.singleCoreBatch <= 1) {
                scheme_.LoadFmapWindow(tiling, fmapGm, al1, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi,
                                       blockWindow.wiStart, 0, curGroupCin);
                // Uniform fweight slabs keep the tail-slab padding in-bounds; kTotalCur clamps its use.
                loadWeight_(blockCtx, tiling, filterGm, bl1);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                ProcessChunks(blockCtx, tiling, l1Layout, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kTotalCur,
                              y, y1, groupPlan.groupCoutOff, needLoadBias, al1, bl1, ctx, l0pp);
            } else if (!enableBatchDoubleBuffer) {
                loadWeight_(blockCtx, tiling, filterGm, bl1);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                    blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                    GlobalTensor<FmapT> fmapGmB;
                    setupFmapGmBatch(tiling, x, blockCtx.batchStart + batchIdx, groupPlan.groupChanOff, fmapGmB);
                    scheme_.LoadFmapWindow(tiling, fmapGmB, al1, blockWindow.curHi, blockWindow.hiStart,
                                           blockWindow.curWi, blockWindow.wiStart, 0, curGroupCin);
                    SetFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                    WaitFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                    ProcessChunks(blockCtx, tiling, l1Layout, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                  kTotalCur, y, y1, groupPlan.groupCoutOff, needLoadBias, al1, bl1, ctx, l0pp);
                    if (batchIdx + 1 < blockCtx.singleCoreBatch) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVT_BATCH_BUF0);
                        WaitFlag<HardEvent::MTE1_MTE2>(EVT_BATCH_BUF0);
                    }
                }
            } else {
                loadWeight_(blockCtx, tiling, filterGm, bl1);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                uint32_t al1ElemPerBuf = l1Layout.al1ElemCount / 2;
                {
                    GlobalTensor<FmapT> fmapGm0;
                    setupFmapGmBatch(tiling, x, blockCtx.batchStart, groupPlan.groupChanOff, fmapGm0);
                    LocalTensor<FmapT> al1Buf0(TPosition::A1, 0, al1ElemPerBuf);
                    scheme_.LoadFmapWindow(tiling, fmapGm0, al1Buf0, blockWindow.curHi, blockWindow.hiStart,
                                           blockWindow.curWi, blockWindow.wiStart, 0, curGroupCin);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                    blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                    uint32_t curBuf = batchIdx & 1;
                    uint32_t nextBuf = 1 - curBuf;
                    if (batchIdx + 1 < blockCtx.singleCoreBatch) {
                        GlobalTensor<FmapT> fmapGmN;
                        setupFmapGmBatch(tiling, x, blockCtx.batchStart + batchIdx + 1, groupPlan.groupChanOff,
                                         fmapGmN);
                        if (batchIdx > 0) {
                            WaitFlag<HardEvent::MTE1_MTE2>(nextBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                        }
                        LocalTensor<FmapT> al1Next(TPosition::A1, nextBuf * l1Layout.al1BufBytes, al1ElemPerBuf);
                        scheme_.LoadFmapWindow(tiling, fmapGmN, al1Next, blockWindow.curHi, blockWindow.hiStart,
                                               blockWindow.curWi, blockWindow.wiStart, 0, curGroupCin);
                        SetFlag<HardEvent::MTE2_MTE1>(nextBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(curBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                    LocalTensor<FmapT> al1Cur(TPosition::A1, curBuf * l1Layout.al1BufBytes, al1ElemPerBuf);
                    ProcessChunks(blockCtx, tiling, l1Layout, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                  kTotalCur, y, y1, groupPlan.groupCoutOff, needLoadBias, al1Cur, bl1, ctx, l0pp);
                    if (batchIdx + 2 < blockCtx.singleCoreBatch) {
                        SetFlag<HardEvent::MTE1_MTE2>(curBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                    }
                }
            }
            if (tiling.hasBias && tiling.nL0 < tiling.nBL1) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            needLoadBias = true;
            SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
    }

    // K-loop: accumulates one output chunk over all K0 blocks.
    __aicore__ inline void MmadAccumulateTile(const BlockCtx& blockCtx, const TilingData& tiling,
                                              LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1,
                                              LocalTensor<L0cT>& cl0, uint32_t curM, uint32_t curMAlign, uint32_t mmadN,
                                              uint32_t kTotalCur, const Load3DCtx& ctx, const L1Layout& l1Layout,
                                              bool& needLoadBias, uint32_t nOff, uint32_t curN, uint32_t& l0pp,
                                              bool tailFixWait = false) const
    {
        const uint32_t kL0Chunk = (isKernel1x1Ib && tiling.kL0 > 64u) ? 64u : tiling.kL0;
        uint32_t kL0MaxIter = static_cast<uint32_t>(CeilDiv(kTotalCur, kL0Chunk));
        MmadParams mmadParams;
        const uint32_t innerBatch = isInnerBatchFlag ? blockCtx.curIb : 1;
        initMmadParams_(tiling, mmadParams, isKernel1x1Ib ? curM : curMAlign, mmadN, innerBatch, isKernel1x1Ib);
        if (isInnerBatchFlag) {
            // Legacy parity: the folded flow disables the L0C unit-flag state
            // machine; the M<->FIX handshake in ProcessChunks serializes L0C.
            mmadParams.unitFlag = UNIT_FLAG_DISABLE;
            if (!isKernel1x1Ib) {
                mmadParams.m = curMAlign; // MULTI: per-map m, Mmad loops per map
            }
        }
        const bool fixParamPending = needLoadBias;
        const bool isNSplit = tiling.nL0 < tiling.nBL1;
        for (uint32_t kl0 = 0; kl0 < kL0MaxIter; kl0++) {
            uint32_t kOff = kl0 * kL0Chunk;
            uint32_t curK = kL0Chunk;
            uint32_t curKAL0 = kL0Chunk;
            if (kl0 == kL0MaxIter - 1) {
                curKAL0 = kTotalCur % kL0Chunk;
                curKAL0 = (curKAL0 == 0) ? kL0Chunk : curKAL0;
                curK = static_cast<uint32_t>(AlignB(curKAL0, GK0));
            }
            uint32_t buf = l0pp & 1;
            event_t ev = static_cast<event_t>(buf);
            LocalTensor<FmapT> al0(TPosition::A2, buf * AL0_BUF_BYTES, BlockCtx::AL0_BUF_ELEMS);
            LocalTensor<WeightT> bl0(TPosition::B2, buf * BL0_BUF_BYTES, BlockCtx::BL0_BUF_ELEMS);

            WaitFlag<HardEvent::M_MTE1>(ev);
            if (isInnerBatchFlag && !isKernel1x1Ib) {
                // MULTI: load each map's chunk into its own L0A slice (the
                // host's L0A budget sized the buffer for innerBatch*mL0*kL0).
                uint32_t srcBatchStride = curMAlign * tiling.kL0;
                uint32_t mapAl1Elems = l1Layout.al1ElemCount / static_cast<uint32_t>(tiling.innerBatch);
                for (uint32_t b = 0; b < innerBatch; b++) {
                    loadAl0_(al1[b * mapAl1Elems], al0[b * srcBatchStride], kOff, curKAL0, ctx);
                }
            } else {
                loadAl0_(al1, al0, kOff, curKAL0, ctx);
            }
            loadBl0_(blockCtx, bl0, bl1, kOff, curK, nOff, mmadN);
            if (tiling.hasBias) {
                if (needLoadBias) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVT_BIAS_DONE);
                }
                if (kl0 == 0 && (needLoadBias || isNSplit)) {
                    loadBiasToBt_(tiling, l1Layout, nOff, curN);
                    if (needLoadBias && !isNSplit) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                    }
                }
            }
            needLoadBias = false;
            SetFlag<HardEvent::MTE1_M>(ev);
            WaitFlag<HardEvent::MTE1_M>(ev);

            mmadParams.k = curKAL0;
            if (isInnerBatchFlag) {
                if constexpr (isKernel1x1Ib) {
                    Mmad(cl0, al0, bl0, mmadParams); // one Mmad on the merged matrix
                } else {
                    uint32_t srcBatchStride = curMAlign * tiling.kL0;
                    uint32_t dstBatchStride = curMAlign * mmadParams.n;
                    for (uint32_t b = 0; b < innerBatch; b++) {
                        Mmad(cl0[b * dstBatchStride], al0[b * srcBatchStride], bl0, mmadParams);
                    }
                }
            } else {
                mmadParams.unitFlag = (kl0 == kL0MaxIter - 1) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                Mmad(cl0, al0, bl0, mmadParams);
            }
            mmadParams.cmatrixInitVal = false;
            mmadParams.cmatrixSource = false;
            SetFlag<HardEvent::M_MTE1>(ev);
            l0pp++;
        }
        // Group-preload mode issues this group's scale copy one group ahead and
        // drains its readiness here, right before the caller's first Fixpipe.
        if (fixParamPending && tailFixWait) {
            WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
        }
    }

    // Scheme-driven chunk loop over the resident block window x N-tile loop.
    // ================= Group-axis preload (full DB) =================
    // Events: MTE2_MTE1 ids 6/7 for fmap halves (free: 0-5 are used by
    // cin_split's WBS/FMAP_BUF, the batch path's BATCH_BUF, and BIAS_DONE);
    // ids 0/1 on M->MTE1 belong to the L0 ping-pong. The weight-half reuse is
    // protected by the MTE1 drain gate alone (no separate ready event).
    static constexpr event_t EVT_GP_FMAP0 = static_cast<event_t>(6);
    static constexpr event_t EVT_GP_FMAP1 = static_cast<event_t>(7);
    static constexpr event_t EVT_GP_GATE = static_cast<event_t>(2); // MTE1_MTE2, free

    // Per-unit prefetch plan, computed at cold loop positions.
    struct GroupPfPlan {
        uint32_t batchIdx;
        bool waitFmap;       // wait the fmap-half ready event
        bool hasFmapNext;    // tail copies the next unit's fmap behind the gate
        uint32_t fmapNextGroup;
        uint32_t fmapNextBatch;
        uint32_t fmapNextHalf;
        bool crossWeight;    // tail also copies weight(g+2) behind the gate
        bool crossBiasScale; // bias(+1) before / scale(+1) after the copyout
    };

    __aicore__ inline void GpSetupFmapGm(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x,
                                         uint32_t groupIter, uint32_t batchIdx, GlobalTensor<FmapT>& fmapGm) const
    {
        uint64_t groupChanOff =
            (static_cast<uint64_t>(blockCtx.groupIdx) * blockCtx.groupBlockStride + groupIter) * blockCtx.groupCinStep;
        uint64_t hwIn = static_cast<uint64_t>(tiling.hin) * tiling.win;
        uint64_t batchFmapOff = static_cast<uint64_t>(blockCtx.batchStart + batchIdx) * tiling.cin * hwIn;
        if constexpr (BlockCtx::isNHWCin) {
            fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + batchFmapOff + groupChanOff,
                                   tiling.cin * hwIn);
        } else {
            fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + batchFmapOff +
                                       groupChanOff * static_cast<uint64_t>(tiling.hin) * tiling.win,
                                   tiling.cin * hwIn);
        }
    }

    __aicore__ inline void GpSetupWeightGm(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR filter,
                                           uint32_t groupIter, GlobalTensor<WeightT>& filterGm) const
    {
        if constexpr (BlockCtx::weightFmt == ConvFormat::NCHW) {
            uint32_t groupCoutOff =
                (blockCtx.groupIdx * blockCtx.groupBlockStride + groupIter) * blockCtx.groupCoutStep;
            uint32_t khkw = tiling.kh * tiling.kw;
            uint64_t wtOff = static_cast<uint64_t>(groupCoutOff + blockCtx.nIdxStart) * tiling.singleCoreCi * khkw;
            filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter) + wtOff,
                                     static_cast<uint64_t>(tiling.singleCoreCo) * tiling.singleCoreCi * khkw);
        } else {
            uint32_t n1PerGroup = static_cast<uint32_t>(AlignB(blockCtx.groupCoutStep, GN0)) / GN0;
            uint64_t weightOneIterNz = static_cast<uint64_t>(blockCtx.k1Total) * n1PerGroup * GN0 * GK0;
            uint64_t weightOffset =
                (static_cast<uint64_t>(blockCtx.groupIdx) * blockCtx.groupBlockStride + groupIter) * weightOneIterNz;
            filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter) + weightOffset, weightOneIterNz);
        }
    }

    __aicore__ inline void GpLoadBias(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR bias,
                                      uint32_t groupIter, const L1Layout& l1Layout) const
    {
        uint64_t groupCoutOff =
            (static_cast<uint64_t>(blockCtx.groupIdx) * blockCtx.groupBlockStride + groupIter) *
            blockCtx.groupCoutStep;
        uint32_t bsOff = static_cast<uint32_t>(groupCoutOff) + blockCtx.nIdx * tiling.singleCoreCo;
        GlobalTensor<BiasT> biasGm;
        biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ BiasT*>(bias) + bsOff);
        if (tiling.hasBias && blockCtx.actualCo > 0) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            LocalTensor<BiasT> biasL1(TPosition::A1, l1Layout.biasL1OffBytes, tiling.singleCoreCo);
            LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], blockCtx.actualCo);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_BIAS_DONE);
        }
    }

    __aicore__ inline void GpLoadScale(const BlockCtx& blockCtx, const TilingData& tiling, const ExtendParams* ep,
                                       uint32_t groupIter, const L1Layout& l1Layout, GlobalTensor<uint64_t>& scale0Gm,
                                       GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                       GlobalTensor<float>& reluWeight1Gm) const
    {
        uint64_t groupCoutOff =
            (static_cast<uint64_t>(blockCtx.groupIdx) * blockCtx.groupBlockStride + groupIter) *
            blockCtx.groupCoutStep;
        uint32_t bsOff = static_cast<uint32_t>(groupCoutOff) + blockCtx.nIdx * tiling.singleCoreCo;
        if (tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
            scale0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0) + bsOff);
            LocalTensor<uint64_t> scale0L1(TPosition::A1, l1Layout.scale0L1OffBytes, tiling.singleCoreCo);
            SetFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
            WaitFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
            LoadChannelWiseL1FullLoad<uint64_t>(scale0L1, scale0Gm[0], blockCtx.actualCo);
        } else if (tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
            scale0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0));
        }
        if (tiling.reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
            reluWeight0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0) + bsOff);
            LocalTensor<float> reluWeight0L1(TPosition::A1, l1Layout.reluWeight0L1OffBytes, tiling.singleCoreCo);
            SetFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
            WaitFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
            LoadChannelWiseL1FullLoad<float>(reluWeight0L1, reluWeight0Gm[0], blockCtx.actualCo);
        } else if (tiling.reluMode0 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
            reluWeight0Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0));
        }
        if (tiling.dualOutput) {
            if (tiling.quantMode1 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
                scale1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale1) + bsOff);
                LocalTensor<uint64_t> scale1L1(TPosition::A1, l1Layout.scale1L1OffBytes, tiling.singleCoreCo);
                SetFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
                WaitFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
                LoadChannelWiseL1FullLoad<uint64_t>(scale1L1, scale1Gm[0], blockCtx.actualCo);
            } else if (tiling.quantMode1 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
                scale1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale1));
            }
            if (tiling.reluMode1 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
                reluWeight1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight1) + bsOff);
                LocalTensor<float> reluWeight1L1(TPosition::A1, l1Layout.reluWeight1L1OffBytes, tiling.singleCoreCo);
                SetFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
                WaitFlag<HardEvent::FIX_MTE2>(static_cast<event_t>(0));
                LoadChannelWiseL1FullLoad<float>(reluWeight1L1, reluWeight1Gm[0], blockCtx.actualCo);
            } else if (tiling.reluMode1 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
                reluWeight1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight1));
            }
        }
    }

    // One chunk of the group-preload path: same as ProcessChunks but with
    // tailFixWait=true (deferred scale drain) and the tail transfer block
    // injected between the last K loop and the Fixpipe of the last N tile.
    __aicore__ inline void GpChunks(const BlockCtx& blockCtx, const TilingData& tiling, const L1Layout& l1Layout,
                                    GlobalTensor<uint64_t>& scale0Gm, GlobalTensor<uint64_t>& scale1Gm,
                                    GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
                                    uint32_t kL0MaxIter, GM_ADDR y, GM_ADDR y1, GM_ADDR x, GM_ADDR filter,
                                    GM_ADDR bias, const ExtendParams* ep, uint32_t groupCoutOff, bool& needLoadBias,
                                    LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1, Load3DCtx& ctx,
                                    uint32_t& l0pp, const FmapRange& blockWindow, uint32_t groupIter,
                                    const GroupPfPlan& plan, uint32_t dbPingpong) const
    {
        const uint32_t al1ElemPerBuf = l1Layout.al1ElemCount / 2;
        const uint32_t bl1HalfElems = l1Layout.bl1ElemCount / 2;
        const uint32_t bl1HalfBytes = bl1HalfElems * sizeof(WeightT);
        typename Scheme::ChunkIter chunkIter;
        SpatialChunk chunk;
        for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
             more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
            ctx.xmTmp = ((static_cast<uint64_t>(chunk.curMAlign) & MASK_16) << MSTEP_OFFSET) |
                        ((static_cast<uint64_t>(chunk.blockWinPosM) & MASK_16) << POSM_OFFSET);
            SetLoadDataRepeatWithStride(
                LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(chunk.curMAlign / GM0)));

            // Last chunk: the tail transfer block rides between the last K
            // loop and the Fixpipe of the last N tile.
            bool lastChunk = (chunkIter.mOff + blockCtx.hoL0 >= blockCtx.actualM);
            for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                uint32_t curN = tiling.nL0;
                if (nOff + curN > blockCtx.actualCo)
                    curN = blockCtx.actualCo - nOff;
                uint32_t curMmadN = static_cast<uint32_t>(AlignB(curN, GN0));
                LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
                bool injectTail = lastChunk && (nOff + tiling.nL0 >= blockCtx.actualCo);
                MmadAccumulateTile(blockCtx, tiling, al1, bl1, cl0, chunk.curM, chunk.curMAlign, curMmadN, kL0MaxIter,
                                   ctx, l1Layout, needLoadBias, nOff, curN, l0pp, true);
                if (injectTail) {
                    if (plan.crossBiasScale) {
                        GpLoadBias(blockCtx, tiling, bias, groupIter + 1, l1Layout);
                    }
                    if (plan.hasFmapNext) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVT_GP_GATE);
                        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GP_GATE);
                        GlobalTensor<FmapT> fmapGmNext;
                        GpSetupFmapGm(blockCtx, tiling, x, plan.fmapNextGroup, plan.fmapNextBatch, fmapGmNext);
                        LocalTensor<FmapT> al1Next(TPosition::A1, plan.fmapNextHalf * l1Layout.al1BufBytes,
                                                   al1ElemPerBuf);
                        scheme_.LoadFmapWindow(tiling, fmapGmNext, al1Next, blockWindow.curHi, blockWindow.hiStart,
                                               blockWindow.curWi, blockWindow.wiStart, 0, blockCtx.groupCinStep);
                        SetFlag<HardEvent::MTE2_MTE1>(
                            static_cast<event_t>(plan.fmapNextHalf == 0 ? EVT_GP_FMAP0 : EVT_GP_FMAP1));
                        if (plan.crossWeight) {
                            GlobalTensor<WeightT> filterGmNext;
                            GpSetupWeightGm(blockCtx, tiling, filter, groupIter + 2, filterGmNext);
                            LocalTensor<WeightT> bl1Next(TPosition::B1,
                                                         l1Layout.bl1OffBytes + (groupIter & 1) * bl1HalfBytes,
                                                         bl1HalfElems);
                            loadWeight_(blockCtx, tiling, filterGmNext, bl1Next);
                        }
                    }
                }
                copyOut_.template DoCopyOut<OutputT, 0>(blockCtx, tiling, y, cl0, l1Layout, chunk.outOff, chunk.fpMSize,
                                                        chunk.curMAlign, curN, chunk.fpDnNum, chunk.fpDstDnStride,
                                                        nOff, groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm,
                                                        reluWeight1Gm);
                if (tiling.dualOutput) {
                    copyOut_.template DoCopyOut<Output1T, 1>(blockCtx, tiling, y1, cl0, l1Layout, chunk.outOff,
                                                             chunk.fpMSize, chunk.curMAlign, curN, chunk.fpDnNum,
                                                             chunk.fpDstDnStride, nOff, groupCoutOff, scale0Gm,
                                                             scale1Gm, reluWeight0Gm, reluWeight1Gm);
                }
                if (injectTail && plan.crossBiasScale) {
                    GpLoadScale(blockCtx, tiling, ep, groupIter + 1, l1Layout, scale0Gm, scale1Gm, reluWeight0Gm,
                                reluWeight1Gm);
                    SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
                }
            }
        }
    }

    // Group-axis preload entry: prologue + segmented (group x batch) unit loop.
    __aicore__ inline void ProcessGroupPreload(const BlockCtx& blockCtx, const TilingData& tiling,
                                               const FmapRange& blockWindow, const L1Layout& l1Layout, GM_ADDR x,
                                               GM_ADDR filter, GM_ADDR bias, GM_ADDR y, GM_ADDR y1,
                                               const ExtendParams* ep, uint32_t kL0MaxIter, uint32_t& l0pp) const
    {
        bool needLoadBias = true;
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE); // initial bias-region free
        GlobalTensor<uint64_t> scale0Gm;
        GlobalTensor<uint64_t> scale1Gm;
        GlobalTensor<float> reluWeight0Gm;
        GlobalTensor<float> reluWeight1Gm;

        const uint32_t groupCount = scheme_.GroupIters(blockCtx);
        uint32_t validGroups = 0;
        if (groupCount > 0) {
            GroupPlan lastPlan = scheme_.GroupAt(blockCtx, tiling, groupCount - 1);
            validGroups = lastPlan.valid ? groupCount : groupCount - 1;
        }
        const uint32_t totalUnits = validGroups * blockCtx.singleCoreBatch;
        const uint32_t al1ElemPerBuf = l1Layout.al1ElemCount / 2;
        const uint32_t bl1HalfElems = l1Layout.bl1ElemCount / 2;
        const uint32_t bl1HalfBytes = bl1HalfElems * sizeof(WeightT);
        const bool nsplitBiasRelease = tiling.hasBias && tiling.nL0 < tiling.nBL1;
        Load3DCtx ctx = setupLoad3d_(blockCtx, tiling, blockWindow, scheme_.BlockBasePosM(blockCtx, tiling));

        // Prologue: fmap(u0)/weight(g0) -> bias(g0)/scale(g0) -> fmap(u1)/weight(g1).
        if (validGroups > 0) {
            GlobalTensor<FmapT> fmapGm0;
            GpSetupFmapGm(blockCtx, tiling, x, 0, 0, fmapGm0);
            LocalTensor<FmapT> al1Buf0(TPosition::A1, 0, al1ElemPerBuf);
            scheme_.LoadFmapWindow(tiling, fmapGm0, al1Buf0, blockWindow.curHi, blockWindow.hiStart,
                                   blockWindow.curWi, blockWindow.wiStart, 0, blockCtx.groupCinStep);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_GP_FMAP0);
            GlobalTensor<WeightT> filterGm0;
            GpSetupWeightGm(blockCtx, tiling, filter, 0, filterGm0);
            LocalTensor<WeightT> bl1Half0(TPosition::B1, l1Layout.bl1OffBytes, bl1HalfElems);
            loadWeight_(blockCtx, tiling, filterGm0, bl1Half0);
            GpLoadBias(blockCtx, tiling, bias, 0, l1Layout);
            GpLoadScale(blockCtx, tiling, ep, 0, l1Layout, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
            SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            if (totalUnits > 1) {
                const uint32_t u1Group = blockCtx.singleCoreBatch > 1 ? 0 : 1;
                const uint32_t u1Batch = blockCtx.singleCoreBatch > 1 ? 1 : 0;
                GlobalTensor<FmapT> fmapGm1;
                GpSetupFmapGm(blockCtx, tiling, x, u1Group, u1Batch, fmapGm1);
                LocalTensor<FmapT> al1Buf1(TPosition::A1, l1Layout.al1BufBytes, al1ElemPerBuf);
                scheme_.LoadFmapWindow(tiling, fmapGm1, al1Buf1, blockWindow.curHi, blockWindow.hiStart,
                                       blockWindow.curWi, blockWindow.wiStart, 0, blockCtx.groupCinStep);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_GP_FMAP1);
                // Weight chain is per-GROUP 2-deep regardless of the batch count.
                GlobalTensor<WeightT> filterGm1;
                GpSetupWeightGm(blockCtx, tiling, filter, 1, filterGm1);
                LocalTensor<WeightT> bl1Half1(TPosition::B1, l1Layout.bl1OffBytes + bl1HalfBytes, bl1HalfElems);
                loadWeight_(blockCtx, tiling, filterGm1, bl1Half1);
            }
        }

        uint32_t dbPingpong = 0;
        if (blockCtx.singleCoreBatch == 1) {
            // ---- Single batch: 4 segments, 2-deep group scheme ----
            if (validGroups > 0) {
                GroupPfPlan plan;
                plan.batchIdx = 0;
                plan.waitFmap = false; // group 0's fmap already waited by the first unit's entry
                plan.hasFmapNext = validGroups > 2;
                plan.fmapNextGroup = 2;
                plan.fmapNextBatch = 0;
                plan.fmapNextHalf = 0;
                plan.crossWeight = validGroups > 2;
                plan.crossBiasScale = validGroups > 1;
                GroupPlan gp = scheme_.GroupAt(blockCtx, tiling, 0);
                blockCtx.actualCo = gp.actualCo;
                RunGpUnit(blockCtx, tiling, l1Layout, blockWindow, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                          ctx, kL0MaxIter, x, filter, bias, y, y1, ep, l0pp, needLoadBias, dbPingpong, 0, gp, plan);
                dbPingpong++;
                if (nsplitBiasRelease) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                }
                needLoadBias = true;
            }
            if (validGroups > 2) {
                blockCtx.actualCo = scheme_.GroupAt(blockCtx, tiling, 1).actualCo;
                for (uint32_t groupIter = 1; groupIter + 2 < validGroups; groupIter++) {
                    GroupPfPlan plan;
                    plan.batchIdx = 0;
                    plan.waitFmap = true;
                    plan.hasFmapNext = true;
                    plan.fmapNextGroup = groupIter + 2;
                    plan.fmapNextBatch = 0;
                    plan.fmapNextHalf = dbPingpong & 1;
                    plan.crossWeight = true;
                    plan.crossBiasScale = true;
                    GroupPlan gp = scheme_.GroupAt(blockCtx, tiling, groupIter);
                    RunGpUnit(blockCtx, tiling, l1Layout, blockWindow, scale0Gm, scale1Gm, reluWeight0Gm,
                              reluWeight1Gm, ctx, kL0MaxIter, x, filter, bias, y, y1, ep, l0pp, needLoadBias,
                              dbPingpong, groupIter, gp, plan);
                    dbPingpong++;
                    if (nsplitBiasRelease) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                    }
                    needLoadBias = true;
                }
            }
            if (validGroups >= 3) {
                GroupPfPlan plan;
                plan.batchIdx = 0;
                plan.waitFmap = true;
                plan.hasFmapNext = false;
                plan.fmapNextGroup = 0;
                plan.fmapNextBatch = 0;
                plan.fmapNextHalf = 0;
                plan.crossWeight = false;
                plan.crossBiasScale = true;
                GroupPlan gp = scheme_.GroupAt(blockCtx, tiling, validGroups - 2);
                blockCtx.actualCo = gp.actualCo;
                RunGpUnit(blockCtx, tiling, l1Layout, blockWindow, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                          ctx, kL0MaxIter, x, filter, bias, y, y1, ep, l0pp, needLoadBias, dbPingpong, validGroups - 2,
                          gp, plan);
                dbPingpong++;
                if (nsplitBiasRelease) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                }
                needLoadBias = true;
            }
            if (validGroups >= 2) {
                GroupPfPlan plan;
                plan.batchIdx = 0;
                plan.waitFmap = true;
                plan.hasFmapNext = false;
                plan.fmapNextGroup = 0;
                plan.fmapNextBatch = 0;
                plan.fmapNextHalf = 0;
                plan.crossWeight = false;
                plan.crossBiasScale = false;
                GroupPlan gp = scheme_.GroupAt(blockCtx, tiling, validGroups - 1);
                blockCtx.actualCo = gp.actualCo;
                RunGpUnit(blockCtx, tiling, l1Layout, blockWindow, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                          ctx, kL0MaxIter, x, filter, bias, y, y1, ep, l0pp, needLoadBias, dbPingpong, validGroups - 1,
                          gp, plan);
                dbPingpong++;
                if (nsplitBiasRelease) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                }
                needLoadBias = true;
            }
        } else {
            // ---- Multi batch: flat (group x batch) unit stream, fmap 1-deep ----
            const uint32_t batchCount = blockCtx.singleCoreBatch;
            for (uint32_t groupIter = 0; groupIter < validGroups; groupIter++) {
                GroupPlan gp = scheme_.GroupAt(blockCtx, tiling, groupIter);
                blockCtx.actualCo = gp.actualCo;
                for (uint32_t b = 0; b < batchCount; b++) {
                    GroupPfPlan plan;
                    plan.batchIdx = b;
                    plan.waitFmap = (b > 0) || (groupIter > 0);
                    const uint32_t u = groupIter * batchCount + b;
                    plan.hasFmapNext = (u >= 1) && (u + 1 < totalUnits);
                    if (plan.hasFmapNext) {
                        if (b + 1 < batchCount) {
                            plan.fmapNextGroup = groupIter;
                            plan.fmapNextBatch = b + 1;
                        } else {
                            plan.fmapNextGroup = groupIter + 1;
                            plan.fmapNextBatch = 0;
                        }
                        plan.fmapNextHalf = (dbPingpong + 1) & 1;
                    } else {
                        plan.fmapNextGroup = 0;
                        plan.fmapNextBatch = 0;
                        plan.fmapNextHalf = 0;
                    }
                    const bool groupTail = (b + 1 == batchCount);
                    plan.crossWeight = groupTail && (groupIter + 2 < validGroups);
                    plan.crossBiasScale = groupTail && (groupIter + 1 < validGroups);
                    RunGpUnit(blockCtx, tiling, l1Layout, blockWindow, scale0Gm, scale1Gm, reluWeight0Gm,
                              reluWeight1Gm, ctx, kL0MaxIter, x, filter, bias, y, y1, ep, l0pp, needLoadBias,
                              dbPingpong, groupIter, gp, plan);
                    dbPingpong++;
                    if (groupTail) {
                        if (nsplitBiasRelease) {
                            SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                        }
                        needLoadBias = true;
                    }
                }
            }
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
    }

    // One (group, batch) unit: entry waits + tiles.
    __aicore__ inline void RunGpUnit(const BlockCtx& blockCtx, const TilingData& tiling, const L1Layout& l1Layout,
                                     const FmapRange& blockWindow, GlobalTensor<uint64_t>& scale0Gm,
                                     GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                     GlobalTensor<float>& reluWeight1Gm, Load3DCtx& ctx, uint32_t kL0MaxIter,
                                     GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y, GM_ADDR y1,
                                     const ExtendParams* ep, uint32_t& l0pp, bool& needLoadBias, uint32_t dbPingpong,
                                     uint32_t groupIter, const GroupPlan& gp, const GroupPfPlan& plan) const
    {
        uint32_t curBuf = dbPingpong & 1;
        uint32_t wHalf = groupIter & 1;
        blockCtx.curBatchIdx = blockCtx.batchStart + plan.batchIdx;
        if (plan.waitFmap) {
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(curBuf == 0 ? EVT_GP_FMAP0 : EVT_GP_FMAP1));
        }
        LocalTensor<FmapT> al1Cur(TPosition::A1, curBuf * l1Layout.al1BufBytes, l1Layout.al1ElemCount / 2);
        LocalTensor<WeightT> bl1Cur(TPosition::B1, l1Layout.bl1OffBytes + wHalf * (l1Layout.bl1ElemCount / 2) *
                                                                sizeof(WeightT),
                                    l1Layout.bl1ElemCount / 2);
        GpChunks(blockCtx, tiling, l1Layout, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0MaxIter, y, y1, x,
                 filter, bias, ep, gp.groupCoutOff, needLoadBias, al1Cur, bl1Cur, ctx, l0pp, blockWindow, groupIter,
                 plan, dbPingpong);
    }

    __aicore__ inline void ProcessChunks(const BlockCtx& blockCtx, const TilingData& tiling, const L1Layout& l1Layout,
                                         GlobalTensor<uint64_t>& scale0Gm, GlobalTensor<uint64_t>& scale1Gm,
                                         GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
                                         uint32_t kTotalCur, GM_ADDR y, GM_ADDR y1, uint32_t groupCoutOff,
                                         bool& needLoadBias, LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1,
                                         Load3DCtx& ctx, uint32_t& l0pp) const
    {
        typename Scheme::ChunkIter chunkIter;
        SpatialChunk chunk;
        for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
             more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
            // The block window stays resident in L1; the chunk selects its
            // output range via the block-window-relative POSM. The 1x1 fold
            // mode spans all maps in M with one window.
            if (isKernel1x1Ib) {
                uint32_t mExtension = blockCtx.curIb * chunk.curM;
                ctx.xmTmp = ((static_cast<uint64_t>(AlignB(mExtension, GM0)) & MASK_16) << MSTEP_OFFSET) |
                            ((static_cast<uint64_t>(chunk.blockWinPosM) & MASK_16) << POSM_OFFSET);
                SetLoadDataRepeatWithStride(
                    LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(AlignB(mExtension, GM0) / GM0)));
            } else {
                ctx.xmTmp = ((static_cast<uint64_t>(chunk.curMAlign) & MASK_16) << MSTEP_OFFSET) |
                            ((static_cast<uint64_t>(chunk.blockWinPosM) & MASK_16) << POSM_OFFSET);
                SetLoadDataRepeatWithStride(
                    LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(chunk.curMAlign / GM0)));
            }

            // One fixpipe writes all maps of the fold group; fpDstDnStride:
            // NCHW = hwOut * effectiveCout, NHWC = hwOut.
            uint32_t fpDnNum = chunk.fpDnNum;
            uint32_t fpDstDnStride = chunk.fpDstDnStride;
            if (isInnerBatchFlag) {
                uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
                uint64_t effectiveCout = (tiling.strideWriteDstStride != 0) ? tiling.total_shape_cout : tiling.cout;
                fpDnNum = blockCtx.curIb;
                fpDstDnStride = BlockCtx::isNHWCout ? static_cast<uint32_t>(hwOut) :
                                                      static_cast<uint32_t>(hwOut * effectiveCout);
            }

            if (needLoadBias) {
                SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
                WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            }
            for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                uint32_t curN = tiling.nL0;
                if (nOff + curN > blockCtx.actualCo)
                    curN = blockCtx.actualCo - nOff;
                uint32_t curMmadN = static_cast<uint32_t>(AlignB(curN, GN0));
                LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
                // Fold mode: single L0C buffer serialized by the M<->FIX
                // handshake (the unit-flag state machine is disabled).
                if (isInnerBatchFlag) {
                    WaitFlag<HardEvent::FIX_M>(EVT_CL0_DONE);
                }
                MmadAccumulateTile(blockCtx, tiling, al1, bl1, cl0, chunk.curM, chunk.curMAlign, curMmadN, kTotalCur,
                                   ctx, l1Layout, needLoadBias, nOff, curN, l0pp);
                if (isInnerBatchFlag) {
                    SetFlag<HardEvent::M_FIX>(EVT_CL0_DONE);
                    WaitFlag<HardEvent::M_FIX>(EVT_CL0_DONE);
                }
                copyOut_.template DoCopyOut<OutputT, 0>(blockCtx, tiling, y, cl0, l1Layout, chunk.outOff, chunk.fpMSize,
                                                        chunk.curMAlign, curN, fpDnNum, fpDstDnStride, nOff,
                                                        groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                if (tiling.dualOutput) {
                    copyOut_.template DoCopyOut<Output1T, 1>(
                        blockCtx, tiling, y1, cl0, l1Layout, chunk.outOff, chunk.fpMSize, chunk.curMAlign, curN,
                        fpDnNum, fpDstDnStride, nOff, groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                }
                if (isInnerBatchFlag) {
                    SetFlag<HardEvent::FIX_M>(EVT_CL0_DONE);
                }
            }
        }
    }

    __aicore__ inline void setupFmapGmBatch(const TilingData& tiling, GM_ADDR x, uint32_t curBatch,
                                            uint32_t groupChanOff, GlobalTensor<FmapT>& fmapGm) const
    {
        uint64_t groupFmapOff;
        if constexpr (BlockCtx::isNHWCin) {
            groupFmapOff = groupChanOff;
        } else {
            groupFmapOff = static_cast<uint64_t>(groupChanOff) * tiling.hin * tiling.win;
        }
        uint64_t batchFmapOff = static_cast<uint64_t>(curBatch) * tiling.cin * tiling.hin * tiling.win;
        fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + batchFmapOff + groupFmapOff,
                               tiling.cin * tiling.hin * tiling.win);
    }
};

} // namespace small_conv

#endif // FULL_LOAD_PROCESSOR_H
