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
 * FullLoadProcessor: fmap + weight fully resident in L1, M/HW chunk loop with
 * L0A/L0B ping-pong and a K-loop per chunk. Keeps the FULL ops-nn feature set:
 * group-axis loop (M-mode), inner-batch double buffering, N-split, dual-output.
 */
#ifndef FULL_LOAD_PROCESSOR_H
#define FULL_LOAD_PROCESSOR_H

#include "../conv2d_small_kernel_common.h"
#include "../conv2d_small_kernel_block_ctx.h"
#include "../conv2d_small_kernel_tile_ops.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData>
struct FullLoadProcessor {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    static constexpr uint32_t GK0 = BlockCtx::GK0;

    ResolveFmapRangeTool<BlockCtx, TilingData> resolveRange_;
    ComputeL1LayoutTool<BlockCtx, TilingData> l1Layout_;
    SetupGmTool<BlockCtx, TilingData> setupGm_;
    LoadFmapL1Tool<BlockCtx, TilingData> loadFmap_;
    LoadWeightL1Tool<BlockCtx, TilingData> loadWeight_;
    LoadBiasScaleL1Tool<BlockCtx, TilingData> loadBiasScale_;
    LoadBiasToBTTool<BlockCtx, TilingData> loadBiasToBt_;
    SetupLoad3DBaseTool<BlockCtx, TilingData> setupLoad3d_;
    LoadAL0Tool<BlockCtx> loadAl0_;
    LoadBL0Tool<BlockCtx> loadBl0_;
    InitMmadParamsTool<BlockCtx, TilingData> initMmadParams_;
    CopyOutTool<BlockCtx, TilingData> copyOut_;

    __aicore__ inline void operator()(const BlockCtx& bc, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        uint32_t kL0MaxIter = static_cast<uint32_t>(CeilDiv(bc.kTotalFmap, tiling.kL0));
        uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;

        FmapRange r = resolveRange_(bc, tiling);
        uint32_t al1ElemPerBuf = r.curHi * r.orgWin * bc.cinAligned;
        if constexpr (BlockCtx::isInnerBatch()) {
            // The folded group's AL1 holds innerBatch maps at once (1x1: ONE big
            // merged NZ matrix; MULTI: per-map matrices). Each map is rows *
            // cinAlignedFmap (fmap-k0 aligned, A16W8 parity).
            al1ElemPerBuf = bc.innerBatch * r.curHi * r.orgWin * bc.cinAlignedFmap;
        }
        uint32_t bl1ElemCount = bc.k1Total * bc.n1PerCore * GN0 * GK0;

        // enableBatchDoubleBuffer: only when the complete two-buffer layout
        // (fmap x2 + weight + bias/scale/relu tails) fits in L1.
        L1Layout l1Two = l1Layout_(tiling, 2, al1ElemPerBuf, bl1ElemCount);
        bool enableBatchDoubleBuffer =
            (bc.singleCoreBatch > 1) && !BlockCtx::isInnerBatch() && (l1Two.endBytes <= TOTAL_L1_SIZE);
        L1Layout l1 = enableBatchDoubleBuffer ? l1Two : l1Layout_(tiling, 1, al1ElemPerBuf, bl1ElemCount);

        GlobalTensor<FmapT> fmapGm;
        GlobalTensor<WeightT> filterGm;
        GlobalTensor<BiasT> biasGm;
        GlobalTensor<OutputT> outputGm;
        GlobalTensor<Output1T> output1Gm;
        GlobalTensor<uint64_t> scale0Gm, scale1Gm;
        GlobalTensor<float> reluWeight0Gm, reluWeight1Gm;
        setupGm_(bc, tiling, x, filter, bias, y, ep, 0, 0, 0, fmapGm, filterGm, biasGm, outputGm, output1Gm, scale0Gm,
                 scale1Gm, reluWeight0Gm, reluWeight1Gm);

        LocalTensor<FmapT> al1(TPosition::A1, 0, l1.al1ElemCount);
        LocalTensor<WeightT> bl1(TPosition::B1, l1.bl1OffBytes, l1.bl1ElemCount);

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        uint32_t l0pp = 0;

        if constexpr (BlockCtx::isHw) {
            ProcessHw(bc, tiling, r, l1, fmapGm, filterGm, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                      kL0MaxIter, hwOut, x, y, ep, enableBatchDoubleBuffer, al1, bl1, l0pp);
        } else {
            ProcessM(bc, tiling, r, l1, fmapGm, filterGm, biasGm, outputGm, output1Gm, scale0Gm, scale1Gm,
                     reluWeight0Gm, reluWeight1Gm, kL0MaxIter, hwOut, x, filter, bias, y, ep, enableBatchDoubleBuffer,
                     al1, bl1, l0pp);
        }
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    }

private:
    // K-loop: accumulates one output chunk over all K0 blocks.
    __aicore__ inline void MmadAccumulateTile(const BlockCtx& bc, const TilingData& tiling, LocalTensor<FmapT>& al1,
                                              LocalTensor<WeightT>& bl1, LocalTensor<L0cT>& cl0, uint32_t curM,
                                              uint32_t curMAlign, uint32_t mmadN, uint32_t kL0MaxIter,
                                              const Load3DCtx& ctx, const L1Layout& l1, bool& needLoadBias,
                                              uint32_t nOff, uint32_t curN, uint32_t& l0pp) const
    {
        MmadParams mp;
        const bool ib1x1 = BlockCtx::isInnerBatch() && BlockCtx::isKernel1x1Ib();
        const uint32_t ib = BlockCtx::isInnerBatch() ? bc.curIb : 1;
        // 1x1 merged Mmad: m = ib * curM (unaligned per-map rows — the merged
        // matrix packs maps contiguously, legacy parity); others use curMAlign.
        initMmadParams_(tiling, mp, ib1x1 ? curM : curMAlign, mmadN, ib, ib1x1);
        if (BlockCtx::isInnerBatch() && !ib1x1) {
            mp.m = curMAlign; // MULTI: per-map m, Mmad loops per map
        }
        const bool isNSplit = tiling.nL0 < tiling.nBL1;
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
                    loadBiasToBt_(tiling, l1, nOff, curN);
                    if constexpr (!BlockCtx::isHw) {
                        if (needLoadBias && !isNSplit) {
                            SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                        }
                    }
                }
            }
            needLoadBias = false;
            SetFlag<HardEvent::MTE1_M>(ev);
            WaitFlag<HardEvent::MTE1_M>(ev);

            mp.k = curKAL0;
            const bool lastKl0 = (kl0 == kL0MaxIter - 1);
            if constexpr (BlockCtx::isInnerBatch() && BlockCtx::isKernel1x1Ib()) {
                // 1x1: one Mmad on the merged matrix covers all maps.
                mp.unitFlag = lastKl0 ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                Mmad(cl0, al0, bl0, mp);
            } else if constexpr (BlockCtx::isInnerBatch()) {
                // MULTI: per-map Mmad; only the very last Mmad flips the L0C unit.
                uint32_t srcBatchStride = curMAlign * tiling.kL0;
                uint32_t dstBatchStride = curMAlign * mp.n;
                for (uint32_t b = 0; b < ib; b++) {
                    mp.unitFlag = (lastKl0 && b + 1 == ib) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                    Mmad(cl0[b * dstBatchStride], al0[b * srcBatchStride], bl0, mp);
                }
            } else {
                mp.unitFlag = lastKl0 ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                Mmad(cl0, al0, bl0, mp);
            }
            mp.cmatrixInitVal = false;
            mp.cmatrixSource = false;
            SetFlag<HardEvent::M_MTE1>(ev);
            l0pp++;
        }
    }

    __aicore__ inline void ProcessHw(const BlockCtx& bc, const TilingData& tiling, const FmapRange& r,
                                     const L1Layout& l1, GlobalTensor<FmapT>& fmapGm, GlobalTensor<WeightT>& filterGm,
                                     GlobalTensor<BiasT>& biasGm, GlobalTensor<uint64_t>& scale0Gm,
                                     GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                     GlobalTensor<float>& reluWeight1Gm, uint32_t kL0MaxIter, uint64_t hwOut, GM_ADDR x,
                                     GM_ADDR y, const ExtendParams* ep, bool enableBatchDoubleBuffer,
                                     LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1, uint32_t& l0pp) const
    {
        Load3DCtx ctx = setupLoad3d_(bc, tiling, r);
        GM_ADDR y1 = (tiling.dualOutput != 0) ? ep->y1 : y;
        bool needLoadBias = true;
        loadBiasScale_(bc, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, l1);
        SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
        if (bc.singleCoreBatch <= 1) {
            loadFmap_(bc, tiling, r, fmapGm, al1);
            loadWeight_(bc, tiling, filterGm, bl1);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
            WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
            ProcessHwChunks(bc, tiling, l1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0MaxIter, hwOut, y, y1,
                            0, needLoadBias, al1, bl1, ctx, l0pp);
        } else if (!enableBatchDoubleBuffer) {
            loadWeight_(bc, tiling, filterGm, bl1);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
            WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
            for (uint32_t b = 0; b < bc.singleCoreBatch; b++) {
                bc.curBatchIdx = bc.batchStart + b;
                GlobalTensor<FmapT> fmapGmB;
                setupFmapGmBatch(tiling, x, bc.batchStart + b, 0, fmapGmB);
                loadFmap_(bc, tiling, r, fmapGmB, al1);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                ProcessHwChunks(bc, tiling, l1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0MaxIter, hwOut, y,
                                y1, 0, needLoadBias, al1, bl1, ctx, l0pp);
                if (b + 1 < bc.singleCoreBatch) {
                    SetFlag<HardEvent::MTE1_MTE2>(EVT_BATCH_BUF0);
                    WaitFlag<HardEvent::MTE1_MTE2>(EVT_BATCH_BUF0);
                }
            }
        } else {
            loadWeight_(bc, tiling, filterGm, bl1);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
            WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
            uint32_t al1ElemPerBuf = l1.al1ElemCount / 2;
            {
                GlobalTensor<FmapT> fmapGm0;
                setupFmapGmBatch(tiling, x, bc.batchStart, 0, fmapGm0);
                LocalTensor<FmapT> al1Buf0(TPosition::A1, 0, al1ElemPerBuf);
                loadFmap_(bc, tiling, r, fmapGm0, al1Buf0);
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
            for (uint32_t b = 0; b < bc.singleCoreBatch; b++) {
                bc.curBatchIdx = bc.batchStart + b;
                uint32_t curBuf = b & 1;
                uint32_t nextBuf = 1 - curBuf;
                if (b + 1 < bc.singleCoreBatch) {
                    GlobalTensor<FmapT> fmapGmN;
                    setupFmapGmBatch(tiling, x, bc.batchStart + b + 1, 0, fmapGmN);
                    if (b > 0) {
                        WaitFlag<HardEvent::MTE1_MTE2>(nextBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                    }
                    LocalTensor<FmapT> al1Next(TPosition::A1, nextBuf * l1.al1BufBytes, al1ElemPerBuf);
                    loadFmap_(bc, tiling, r, fmapGmN, al1Next);
                    SetFlag<HardEvent::MTE2_MTE1>(nextBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                }
                WaitFlag<HardEvent::MTE2_MTE1>(curBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                LocalTensor<FmapT> al1Cur(TPosition::A1, curBuf * l1.al1BufBytes, al1ElemPerBuf);
                ProcessHwChunks(bc, tiling, l1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0MaxIter, hwOut, y,
                                y1, 0, needLoadBias, al1Cur, bl1, ctx, l0pp);
                if (b + 2 < bc.singleCoreBatch) {
                    SetFlag<HardEvent::MTE1_MTE2>(curBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                }
            }
        }
    }

    __aicore__ inline void ProcessHwChunks(const BlockCtx& bc, const TilingData& tiling, const L1Layout& l1,
                                           GlobalTensor<uint64_t>& scale0Gm, GlobalTensor<uint64_t>& scale1Gm,
                                           GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
                                           uint32_t kL0MaxIter, uint64_t hwOut, GM_ADDR y, GM_ADDR y1,
                                           uint32_t groupCoutOff, bool& needLoadBias, LocalTensor<FmapT>& al1,
                                           LocalTensor<WeightT>& bl1, Load3DCtx& ctx, uint32_t& l0pp) const
    {
        uint32_t wout = static_cast<uint32_t>(tiling.wout);
        bool needRowSplit = (bc.actualWo < wout);
        for (uint32_t hoOff = 0; hoOff < bc.actualHo; hoOff += bc.hoL0) {
            uint32_t curHo = bc.hoL0;
            if (hoOff + curHo > bc.actualHo)
                curHo = bc.actualHo - hoOff;
            for (uint32_t woOff = 0; woOff < bc.actualWo; woOff += bc.woL0) {
                uint32_t curWo = bc.woL0;
                if (woOff + curWo > bc.actualWo)
                    curWo = bc.actualWo - woOff;
                uint32_t curM = curHo * curWo;
                uint32_t curMAlign = static_cast<uint32_t>(AlignB(curM, GM0));
                uint32_t posM = hoOff * wout + woOff;

                ctx.xmTmp = ((static_cast<uint64_t>(curMAlign) & MASK_16) << MSTEP_OFFSET) |
                            ((static_cast<uint64_t>(posM) & MASK_16) << POSM_OFFSET);
                SetLoadDataRepeatWithStride(
                    LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(curMAlign / GM0)));

                if (needLoadBias) {
                    SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
                    WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
                }
                uint32_t outOff = (bc.hoIdxStart + hoOff) * wout + bc.woIdxStart + woOff;
                uint32_t fpMSize = needRowSplit ? curWo : curM;
                uint32_t fpDnNum = needRowSplit ? curHo : 1;
                uint32_t fpDstDnStride = needRowSplit ? wout : static_cast<uint32_t>(hwOut);
                for (uint32_t nOff = 0; nOff < bc.actualCo; nOff += tiling.nL0) {
                    uint32_t curN = tiling.nL0;
                    if (nOff + curN > bc.actualCo)
                        curN = bc.actualCo - nOff;
                    uint32_t curMmadN = static_cast<uint32_t>(AlignB(curN, GN0));
                    LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
                    MmadAccumulateTile(bc, tiling, al1, bl1, cl0, curM, curMAlign, curMmadN, kL0MaxIter, ctx, l1,
                                       needLoadBias, nOff, curN, l0pp);
                    copyOut_.template DoCopyOut<OutputT, 0>(bc, tiling, y, cl0, l1, outOff, fpMSize, curMAlign, curN,
                                                            fpDnNum, fpDstDnStride, nOff, groupCoutOff, scale0Gm,
                                                            scale1Gm, reluWeight0Gm, reluWeight1Gm);
                    if (tiling.dualOutput) {
                        copyOut_.template DoCopyOut<Output1T, 1>(bc, tiling, y1, cl0, l1, outOff, fpMSize, curMAlign,
                                                                 curN, fpDnNum, fpDstDnStride, nOff, groupCoutOff,
                                                                 scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                    }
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

    __aicore__ inline void ProcessM(const BlockCtx& bc, const TilingData& tiling, const FmapRange& r,
                                    const L1Layout& l1, GlobalTensor<FmapT>& fmapGm, GlobalTensor<WeightT>& filterGm,
                                    GlobalTensor<BiasT>& biasGm, GlobalTensor<OutputT>& outputGm,
                                    GlobalTensor<Output1T>& output1Gm, GlobalTensor<uint64_t>& scale0Gm,
                                    GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                    GlobalTensor<float>& reluWeight1Gm, uint32_t kL0MaxIter, uint64_t hwOut, GM_ADDR x,
                                    GM_ADDR filter, GM_ADDR bias, GM_ADDR y, const ExtendParams* ep,
                                    bool enableBatchDoubleBuffer, LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1,
                                    uint32_t& l0pp) const
    {
        GM_ADDR y1 = (tiling.dualOutput != 0) ? ep->y1 : y;
        bool needLoadBias = true;
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
        CalcActualCoForGroupIterTool<BlockCtx, TilingData> actualCoTool;
        for (uint32_t groupIter = 0; groupIter < bc.singleGroupIter; groupIter++) {
            uint32_t curActualCo = actualCoTool(bc, tiling, groupIter);
            if (curActualCo == INVALID_GROUP_ITER) {
                continue;
            }
            // Per-iteration actual co (legacy CalcActualCoForGroupIter side
            // effect): all downstream consumers (N loop bounds, bias/scale
            // loads, fixpipe nSize) must see this iteration's value.
            bc.actualCo = curActualCo;
            uint32_t groupCoutOff = (bc.groupIdx * bc.groupBlockStride + groupIter) * bc.groupCoutStep;
            uint32_t groupChanOff = (bc.groupIdx * bc.groupBlockStride + groupIter) * bc.groupCinStep;

            WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
            setupGm_(bc, tiling, x, filter, bias, y, ep, groupIter, groupCoutOff, groupChanOff, fmapGm, filterGm,
                     biasGm, outputGm, output1Gm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);

            // Bias-L1 handoff wait: only when a bias reload actually happens.
            // The event is armed once at entry and re-armed by the BT load /
            // the iteration end; an unconditional wait would unbalance it for
            // !hasBias and deadlock the M pipe.
            if (tiling.hasBias) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            loadBiasScale_(bc, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, l1);
            SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            if (bc.singleCoreBatch <= 1) {
                loadFmap_(bc, tiling, r, fmapGm, al1);
                loadWeight_(bc, tiling, filterGm, bl1);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                Load3DCtx ctx = setupLoad3d_(bc, tiling, r);
                ProcessMBatch(bc, tiling, l1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0MaxIter, hwOut, y,
                              y1, groupCoutOff, needLoadBias, al1, bl1, ctx, l0pp);
            } else if constexpr (BlockCtx::isInnerBatch()) {
                // Innerbatch: per group iteration, reload the group's fmap (the
                // merged AL1 only holds ONE group) and recompute the Load3D ctx
                // (tail group has fewer maps), then a single M/N pass per group.
                loadWeight_(bc, tiling, filterGm, bl1);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                for (uint32_t g = 0; g < bc.ddr2l1LoopBatch; g++) {
                    bc.curIb = (g + 1 == bc.ddr2l1LoopBatch) ? bc.innerBatchTail : bc.innerBatch;
                    bc.curBatchIdx = bc.batchStart + g * bc.innerBatch;
                    GlobalTensor<FmapT> fmapGmG;
                    setupFmapGmBatch(tiling, x, bc.curBatchIdx, groupChanOff, fmapGmG);
                    loadFmap_(bc, tiling, r, fmapGmG, al1);
                    SetFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                    WaitFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                    Load3DCtx ctx = setupLoad3d_(bc, tiling, r);
                    ProcessMBatch(bc, tiling, l1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0MaxIter, hwOut,
                                  y, y1, groupCoutOff, needLoadBias, al1, bl1, ctx, l0pp);
                    if (g + 1 < bc.ddr2l1LoopBatch) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVT_BATCH_BUF0);
                        WaitFlag<HardEvent::MTE1_MTE2>(EVT_BATCH_BUF0);
                    }
                }
            } else if (!enableBatchDoubleBuffer) {
                loadWeight_(bc, tiling, filterGm, bl1);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                Load3DCtx ctx = setupLoad3d_(bc, tiling, r);
                for (uint32_t b = 0; b < bc.singleCoreBatch; b++) {
                    bc.curBatchIdx = bc.batchStart + b;
                    GlobalTensor<FmapT> fmapGmB;
                    setupFmapGmBatch(tiling, x, bc.batchStart + b, groupChanOff, fmapGmB);
                    loadFmap_(bc, tiling, r, fmapGmB, al1);
                    SetFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                    WaitFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                    ProcessMBatch(bc, tiling, l1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0MaxIter, hwOut,
                                  y, y1, groupCoutOff, needLoadBias, al1, bl1, ctx, l0pp);
                    if (b + 1 < bc.singleCoreBatch) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVT_BATCH_BUF0);
                        WaitFlag<HardEvent::MTE1_MTE2>(EVT_BATCH_BUF0);
                    }
                }
            } else {
                loadWeight_(bc, tiling, filterGm, bl1);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                Load3DCtx ctx = setupLoad3d_(bc, tiling, r);
                uint32_t al1ElemPerBuf = l1.al1ElemCount / 2;
                {
                    GlobalTensor<FmapT> fmapGm0;
                    setupFmapGmBatch(tiling, x, bc.batchStart, groupChanOff, fmapGm0);
                    LocalTensor<FmapT> al1Buf0(TPosition::A1, 0, al1ElemPerBuf);
                    loadFmap_(bc, tiling, r, fmapGm0, al1Buf0);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                for (uint32_t b = 0; b < bc.singleCoreBatch; b++) {
                    bc.curBatchIdx = bc.batchStart + b;
                    uint32_t curBuf = b & 1;
                    uint32_t nextBuf = 1 - curBuf;
                    if (b + 1 < bc.singleCoreBatch) {
                        GlobalTensor<FmapT> fmapGmN;
                        setupFmapGmBatch(tiling, x, bc.batchStart + b + 1, groupChanOff, fmapGmN);
                        if (b > 0) {
                            WaitFlag<HardEvent::MTE1_MTE2>(nextBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                        }
                        LocalTensor<FmapT> al1Next(TPosition::A1, nextBuf * l1.al1BufBytes, al1ElemPerBuf);
                        loadFmap_(bc, tiling, r, fmapGmN, al1Next);
                        SetFlag<HardEvent::MTE2_MTE1>(nextBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(curBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                    LocalTensor<FmapT> al1Cur(TPosition::A1, curBuf * l1.al1BufBytes, al1ElemPerBuf);
                    ProcessMBatch(bc, tiling, l1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0MaxIter, hwOut,
                                  y, y1, groupCoutOff, needLoadBias, al1Cur, bl1, ctx, l0pp);
                    if (b + 2 < bc.singleCoreBatch) {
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

    __aicore__ inline void ProcessMBatch(const BlockCtx& bc, const TilingData& tiling, const L1Layout& l1,
                                         GlobalTensor<uint64_t>& scale0Gm, GlobalTensor<uint64_t>& scale1Gm,
                                         GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
                                         uint32_t kL0MaxIter, uint64_t hwOut, GM_ADDR y, GM_ADDR y1,
                                         uint32_t groupCoutOff, bool& needLoadBias, LocalTensor<FmapT>& al1,
                                         LocalTensor<WeightT>& bl1, Load3DCtx& ctx, uint32_t& l0pp) const
    {
        uint32_t wout = static_cast<uint32_t>(tiling.wout);
        // Innerbatch CopyOut: one Fixpipe writes all maps (dnNum/ndNum = maps).
        // NCHW: dstDnMatrixStride = fpDstDnStride = hwOut * effectiveCout;
        // NHWC: dstNdStride = fpDstDnStride * effectiveCout with fpDstDnStride = hwOut.
        uint64_t effectiveCout = (tiling.strideWriteDstStride != 0) ? tiling.total_shape_cout : tiling.cout;
        uint32_t ibFpDnNum = BlockCtx::isInnerBatch() ? bc.curIb : 1;
        uint32_t ibFpDstDnStride = BlockCtx::isInnerBatch() ?
                                       (BlockCtx::isNHWCout ? static_cast<uint32_t>(hwOut) :
                                                              static_cast<uint32_t>(hwOut * effectiveCout)) :
                                       static_cast<uint32_t>(hwOut);
        for (uint32_t mOff = 0; mOff < bc.actualM; mOff += bc.hoL0) {
            uint32_t curM = bc.hoL0;
            if (mOff + curM > bc.actualM)
                curM = bc.actualM - mOff;
            uint32_t curMAlign = static_cast<uint32_t>(AlignB(curM, GM0));
            uint32_t posM = mOff + (bc.mIdxStart % wout);

            // Innerbatch 1x1: the merged matrix spans all maps in M — one window
            // from map position 0 (host gates the full-map M, mIdxStart == 0).
            // MULTI: per-map window, the map loop lives in MmadAccumulateTile.
            if constexpr (BlockCtx::isInnerBatch() && BlockCtx::isKernel1x1Ib()) {
                uint32_t mExtension = bc.curIb * curM;
                ctx.xmTmp = ((static_cast<uint64_t>(mExtension) & MASK_16) << MSTEP_OFFSET) |
                            ((static_cast<uint64_t>(posM) & MASK_16) << POSM_OFFSET);
                SetLoadDataRepeatWithStride(
                    LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(AlignB(mExtension, GM0) / GM0)));
            } else {
                ctx.xmTmp = ((static_cast<uint64_t>(curMAlign) & MASK_16) << MSTEP_OFFSET) |
                            ((static_cast<uint64_t>(posM) & MASK_16) << POSM_OFFSET);
                SetLoadDataRepeatWithStride(
                    LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(curMAlign / GM0)));
            }

            for (uint32_t nOff = 0; nOff < bc.actualCo; nOff += tiling.nL0) {
                uint32_t curN = tiling.nL0;
                if (nOff + curN > bc.actualCo)
                    curN = bc.actualCo - nOff;
                uint32_t curMmadN = static_cast<uint32_t>(AlignB(curN, GN0));
                LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
                MmadAccumulateTile(bc, tiling, al1, bl1, cl0, curM, curMAlign, curMmadN, kL0MaxIter, ctx, l1,
                                   needLoadBias, nOff, curN, l0pp);
                copyOut_.template DoCopyOut<OutputT, 0>(bc, tiling, y, cl0, l1, bc.mIdxStart + mOff, curM, curMAlign,
                                                        curN, ibFpDnNum, ibFpDstDnStride, nOff, groupCoutOff, scale0Gm,
                                                        scale1Gm, reluWeight0Gm, reluWeight1Gm);
                if (tiling.dualOutput) {
                    copyOut_.template DoCopyOut<Output1T, 1>(
                        bc, tiling, y1, cl0, l1, bc.mIdxStart + mOff, curM, curMAlign, curN, ibFpDnNum, ibFpDstDnStride,
                        nOff, groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                }
            }
        }
    }
};

} // namespace small_conv

#endif // FULL_LOAD_PROCESSOR_H
