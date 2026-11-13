/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * InnerBatchProcessor: batch-folded variant of the full-load base class
 * (SINGLE maps keep using FullLoadProcessor — this template is selected by the
 * pipeline only when InnerBatchMode != SK_IB_SINGLE).
 *
 * The core's singleCoreBatch maps are folded into ddr2l1LoopBatch groups of
 * innerBatch maps (legacy batchIter semantics). Each group:
 *   - ONE GM->L1 DMA carries the group's curIb maps (LoadFmapIbTool): 1x1
 *     (KERNEL_1X1_MULTI) merges them into one big NZ matrix via the
 *     destination strides; MULTI keeps per-map matrices.
 *   - the Mmad covers the whole group: 1x1 with ONE big m = curIb * curM
 *     (unaligned per-map rows, legacy parity); MULTI loops per map on
 *     m0-aligned L0A/L0C slices.
 *   - ONE fixpipe writes the group's curIb maps (dn/nd dim iterates maps).
 * Group handoff: L0C unit-flag state machine is DISABLED (legacy sets neither
 * the Mmad nor the Fixpipe unitFlag for innerbatch); the single L0C buffer is
 * serialized with the M<->FIX event pair instead. L0A/L0B keep the ping-pong.
 * Between groups the next group's fmap is PREFETCHED into the alternate AL1
 * buffer when the two-buffer layout fits L1 (group double buffering).
 */
#ifndef FULL_LOAD_INNER_BATCH_PROCESSOR_H
#define FULL_LOAD_INNER_BATCH_PROCESSOR_H

#include "../conv2d_small_kernel_common.h"
#include "../conv2d_small_kernel_block_ctx.h"
#include "../conv2d_small_kernel_tile_ops.h"
#include "../conv2d_inner_batch_tile_ops.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData, typename Scheme, int8_t InnerBatchMode>
struct InnerBatchProcessor {
    // Legacy naming: the folded flow's compile-time mode (ConvInnerBatch
    // definitions) — SINGLE maps never instantiate this processor.
    static constexpr bool isInnerBatchFlag = true;
    static constexpr bool isKernel1x1Ib = InnerBatchMode == static_cast<int8_t>(ConvInnerBatch::KERNEL_1X1_MULTI_BATCH);

    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    static constexpr uint32_t GK0 = BlockCtx::GK0;

    Scheme scheme_;
    ComputeL1LayoutTool<BlockCtx, TilingData> l1Layout_;
    SetupGmTool<BlockCtx, TilingData> setupGm_;
    LoadWeightL1Tool<BlockCtx, TilingData> loadWeight_;
    LoadBiasScaleL1Tool<BlockCtx, TilingData> loadBiasScale_;
    LoadBiasToBTTool<BlockCtx, TilingData> loadBiasToBt_;
    SetupLoad3DBaseInnerBatchTool<BlockCtx, TilingData, InnerBatchMode> setupLoad3d_;
    LoadAL0InnerBatchTool<BlockCtx> loadAl0_;
    LoadBL0Tool<BlockCtx> loadBl0_;
    InitMmadParamsInnerBatchTool<BlockCtx, TilingData, InnerBatchMode> initMmadParams_;
    LoadAL1InnerBatchTool<BlockCtx, TilingData, InnerBatchMode> loadFmapIb_;
    CopyOutInnerBatchTool<BlockCtx, TilingData, InnerBatchMode> copyOut_;

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        uint32_t kL0MaxIter = static_cast<uint32_t>(CeilDiv(blockCtx.kTotalFmap, tiling.kL0));

        FmapRange blockWindow = scheme_.ResolveBlockWindow(blockCtx, tiling);
        // One folded group of innerBatch maps; each map is rows *
        // cinAlignedFmap (fmap-k0 aligned, A16W8 parity).
        uint32_t al1ElemPerBuf = blockCtx.innerBatch * blockWindow.curHi * blockWindow.orgWin * blockCtx.cinAlignedFmap;
        uint32_t bl1ElemCount = blockCtx.k1Total * blockCtx.n1PerCore * GN0 * GK0;

        // Group double buffering: prefetch the next group's fmap into the
        // alternate AL1 buffer while the current group computes; only when the
        // complete two-buffer layout (fmap x2 + weight + bias/scale/relu
        // tails) fits in L1 — otherwise groups reload serially.
        L1Layout l1Two = l1Layout_(tiling, 2, al1ElemPerBuf, bl1ElemCount);
        bool enableGroupDoubleBuffer = (blockCtx.ddr2l1LoopBatch > 1) && (l1Two.endBytes <= TOTAL_L1_SIZE);
        L1Layout l1Layout = enableGroupDoubleBuffer ? l1Two : l1Layout_(tiling, 1, al1ElemPerBuf, bl1ElemCount);

        LocalTensor<FmapT> al1(TPosition::A1, 0, l1Layout.al1ElemCount);
        LocalTensor<WeightT> bl1(TPosition::B1, l1Layout.bl1OffBytes, l1Layout.bl1ElemCount);

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        uint32_t l0pp = 0;

        Process(blockCtx, tiling, blockWindow, l1Layout, x, filter, bias, y, ep, enableGroupDoubleBuffer, al1, bl1,
                l0pp, kL0MaxIter);

        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    }

private:
    __aicore__ inline void Process(const BlockCtx& blockCtx, const TilingData& tiling, const FmapRange& blockWindow,
                                   const L1Layout& l1Layout, GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                   const ExtendParams* ep, bool enableGroupDoubleBuffer, LocalTensor<FmapT>& al1,
                                   LocalTensor<WeightT>& bl1, uint32_t& l0pp, uint32_t kL0MaxIter) const
    {
        GM_ADDR y1 = (tiling.dualOutput != 0) ? ep->y1 : y;
        bool needLoadBias = true;
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
        // innerBatch and groups are mutually exclusive (host CalFormulaicInnerBatch
        // bails out on groups>1; the SEL fixes GroupType=NORMAL_CONV; the small
        // kernel's weight-fullload flag rules out groupOpt>1), so this conv-group
        // loop always runs a single iteration — kept for structural symmetry
        // with the base processor.
        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            GroupPlan groupPlan = scheme_.GroupAt(blockCtx, tiling, groupIter);
            if (!groupPlan.valid) {
                continue;
            }
            blockCtx.actualCo = groupPlan.actualCo;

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

            loadWeight_(blockCtx, tiling, filterGm, bl1);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
            WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);

            // The L0C unit-flag state machine is disabled for the folded flow —
            // arm the M<->FIX handshake once so the first tile's Mmad may write
            // L0C immediately.
            SetFlag<HardEvent::FIX_M>(EVT_CL0_DONE);

            if (enableGroupDoubleBuffer) {
                ProcessGroupsDoubleBuffer(blockCtx, tiling, blockWindow, l1Layout, x, y, y1, groupPlan.groupCoutOff,
                                          groupPlan.groupChanOff, biasGm, scale0Gm, scale1Gm, reluWeight0Gm,
                                          reluWeight1Gm, needLoadBias, al1, bl1, l0pp, kL0MaxIter);
            } else {
                ProcessGroupsSerial(blockCtx, tiling, blockWindow, l1Layout, x, y, y1, groupPlan.groupCoutOff,
                                    groupPlan.groupChanOff, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                    needLoadBias, al1, bl1, l0pp, kL0MaxIter);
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

    // Serial group reload: load -> fence -> compute -> fence, one AL1 buffer.
    __aicore__ inline void ProcessGroupsSerial(const BlockCtx& blockCtx, const TilingData& tiling,
                                               const FmapRange& blockWindow, const L1Layout& l1Layout, GM_ADDR x,
                                               GM_ADDR y, GM_ADDR y1, uint32_t groupCoutOff, uint32_t groupChanOff,
                                               GlobalTensor<BiasT>& biasGm, GlobalTensor<uint64_t>& scale0Gm,
                                               GlobalTensor<uint64_t>& scale1Gm,
                                               GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
                                               bool& needLoadBias, LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1,
                                               uint32_t& l0pp, uint32_t kL0MaxIter) const
    {
        for (uint32_t batchGroupIdx = 0; batchGroupIdx < blockCtx.ddr2l1LoopBatch; batchGroupIdx++) {
            blockCtx.curIb = (batchGroupIdx + 1 == blockCtx.ddr2l1LoopBatch) ? blockCtx.innerBatchTail :
                                                                               blockCtx.innerBatch;
            blockCtx.curBatchIdx = blockCtx.batchStart + batchGroupIdx * blockCtx.innerBatch;
            Load3DCtx ctxG = setupLoad3d_(blockCtx, tiling, blockWindow, scheme_.BlockBasePosM(blockCtx, tiling));
            GlobalTensor<FmapT> fmapGmG;
            setupFmapGmBatch(tiling, x, blockCtx.curBatchIdx, groupChanOff, fmapGmG);
            loadFmapIb_(blockCtx, tiling, fmapGmG, al1, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi);
            if (batchGroupIdx == 0) {
                // Bias/scale/relu are per-channel (map independent): load ONCE,
                // queued behind the first (biggest) fmap DMA. A single load is
                // safe because innerbatch and the conv-group axis are mutually
                // exclusive (the outer loop runs a single iteration).
                if (tiling.hasBias) {
                    WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                }
                loadBiasScale_(blockCtx, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, l1Layout);
                SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
                WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
            WaitFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
            ProcessChunks(blockCtx, tiling, l1Layout, y, y1, groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm,
                          reluWeight1Gm, needLoadBias, al1, bl1, ctxG, l0pp, kL0MaxIter);
            if (batchGroupIdx + 1 < blockCtx.ddr2l1LoopBatch) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_BATCH_BUF0);
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_BATCH_BUF0);
            }
        }
    }

    // Group double buffering (mirrors the base class's batch double buffer):
    // group g+1's fmap is prefetched into the alternate AL1 buffer while group
    // g computes; prefetch state (curIb / GM base) is carried by a local
    // BlockCtx copy so the live blockCtx keeps group g's values for the
    // fixpipe's GM addressing.
    __aicore__ inline void ProcessGroupsDoubleBuffer(
        const BlockCtx& blockCtx, const TilingData& tiling, const FmapRange& blockWindow, const L1Layout& l1Layout,
        GM_ADDR x, GM_ADDR y, GM_ADDR y1, uint32_t groupCoutOff, uint32_t groupChanOff, GlobalTensor<BiasT>& biasGm,
        GlobalTensor<uint64_t>& scale0Gm, GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
        GlobalTensor<float>& reluWeight1Gm, bool& needLoadBias, LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1,
        uint32_t& l0pp, uint32_t kL0MaxIter) const
    {
        uint32_t al1ElemPerBuf = l1Layout.al1ElemCount / 2;
        uint32_t lastGroup = blockCtx.ddr2l1LoopBatch - 1;
        // Preload group 0 into buffer 0.
        {
            BlockCtx bcPre = blockCtx;
            bcPre.curIb = (lastGroup == 0) ? blockCtx.innerBatchTail : blockCtx.innerBatch;
            GlobalTensor<FmapT> fmapGm0;
            setupFmapGmBatch(tiling, x, blockCtx.batchStart, groupChanOff, fmapGm0);
            LocalTensor<FmapT> al1Buf0(TPosition::A1, 0, al1ElemPerBuf);
            loadFmapIb_(bcPre, tiling, fmapGm0, al1Buf0, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi);
        }
        SetFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
        for (uint32_t batchGroupIdx = 0; batchGroupIdx < blockCtx.ddr2l1LoopBatch; batchGroupIdx++) {
            blockCtx.curIb = (batchGroupIdx == lastGroup) ? blockCtx.innerBatchTail : blockCtx.innerBatch;
            blockCtx.curBatchIdx = blockCtx.batchStart + batchGroupIdx * blockCtx.innerBatch;
            uint32_t curBuf = batchGroupIdx & 1;
            uint32_t nextBuf = 1 - curBuf;
            if (batchGroupIdx < lastGroup) {
                // Prefetch group batchGroupIdx+1 into the alternate buffer.
                BlockCtx bcNext = blockCtx;
                bcNext.curIb = (batchGroupIdx + 1 == lastGroup) ? blockCtx.innerBatchTail : blockCtx.innerBatch;
                GlobalTensor<FmapT> fmapGmN;
                setupFmapGmBatch(tiling, x, blockCtx.batchStart + (batchGroupIdx + 1) * blockCtx.innerBatch,
                                 groupChanOff, fmapGmN);
                if (batchGroupIdx > 0) {
                    WaitFlag<HardEvent::MTE1_MTE2>(nextBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                }
                LocalTensor<FmapT> al1Next(TPosition::A1, nextBuf * l1Layout.al1BufBytes, al1ElemPerBuf);
                loadFmapIb_(bcNext, tiling, fmapGmN, al1Next, blockWindow.curHi, blockWindow.hiStart,
                            blockWindow.curWi);
                SetFlag<HardEvent::MTE2_MTE1>(nextBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(curBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
            Load3DCtx ctxG = setupLoad3d_(blockCtx, tiling, blockWindow, scheme_.BlockBasePosM(blockCtx, tiling));
            LocalTensor<FmapT> al1Cur(TPosition::A1, curBuf * l1Layout.al1BufBytes, al1ElemPerBuf);
            ProcessChunks(blockCtx, tiling, l1Layout, y, y1, groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm,
                          reluWeight1Gm, needLoadBias, al1Cur, bl1, ctxG, l0pp, kL0MaxIter);
            if (batchGroupIdx + 2 < blockCtx.ddr2l1LoopBatch) {
                SetFlag<HardEvent::MTE1_MTE2>(curBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
            }
        }
    }

    // K-loop: accumulates one output chunk over all K0 blocks.
    // 1x1 issues ONE Mmad on the merged matrix (m = curIb * curM, unaligned
    // per-map rows — the maps pack contiguously, legacy parity); MULTI loops
    // per map on per-map aligned L0A/L0C slices. No unitFlag: the L0C unit
    // state machine is disabled for the whole folded flow (legacy parity).
    __aicore__ inline void MmadAccumulateTile(const BlockCtx& blockCtx, const TilingData& tiling,
                                              LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1,
                                              LocalTensor<L0cT>& cl0, uint32_t curM, uint32_t curMAlign, uint32_t mmadN,
                                              uint32_t kL0MaxIter, const Load3DCtx& ctx, const L1Layout& l1Layout,
                                              bool& needLoadBias, uint32_t nOff, uint32_t curN, uint32_t& l0pp) const
    {
        MmadParams mmadParams;
        const uint32_t ib = blockCtx.curIb;
        initMmadParams_(tiling, mmadParams, isKernel1x1Ib ? curM : curMAlign, mmadN, ib);
        if (!isKernel1x1Ib) {
            mmadParams.m = curMAlign; // MULTI: per-map m, Mmad loops per map
        }
        const bool isNSplit = tiling.nL0 < tiling.nBL1;
        for (uint32_t kl0 = 0; kl0 < kL0MaxIter; kl0++) {
            uint32_t kOff = kl0 * tiling.kL0;
            uint32_t curK = tiling.kL0;
            uint32_t curKAL0 = tiling.kL0;
            if (kl0 == kL0MaxIter - 1) {
                curKAL0 = blockCtx.kTotalFmap % tiling.kL0;
                curKAL0 = (curKAL0 == 0) ? tiling.kL0 : curKAL0;
                curK = static_cast<uint32_t>(AlignB(curKAL0, GK0));
            }
            uint32_t buf = l0pp & 1;
            event_t ev = static_cast<event_t>(buf);
            LocalTensor<FmapT> al0(TPosition::A2, buf * AL0_BUF_BYTES, BlockCtx::AL0_BUF_ELEMS);
            LocalTensor<WeightT> bl0(TPosition::B2, buf * BL0_BUF_BYTES, BlockCtx::BL0_BUF_ELEMS);

            WaitFlag<HardEvent::M_MTE1>(ev);
            if (!isKernel1x1Ib) {
                // MULTI: the maps keep separate AL1 matrices — load each map's
                // chunk window into its own L0A slice (the maps' m0-aligned
                // chunks tile the ping-pong buffer, which the host's L0A budget
                // sized for innerBatch * mL0 * kL0).
                uint32_t srcBatchStride = curMAlign * tiling.kL0;
                uint32_t mapAl1Elems = l1Layout.al1ElemCount / blockCtx.innerBatch;
                for (uint32_t b = 0; b < ib; b++) {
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
            if constexpr (isKernel1x1Ib) {
                // 1x1: one Mmad on the merged matrix covers all maps.
                Mmad(cl0, al0, bl0, mmadParams);
            } else {
                // MULTI: per-map Mmad on per-map L0A/L0C slices.
                uint32_t srcBatchStride = curMAlign * tiling.kL0;
                uint32_t dstBatchStride = curMAlign * mmadParams.n;
                for (uint32_t b = 0; b < ib; b++) {
                    Mmad(cl0[b * dstBatchStride], al0[b * srcBatchStride], bl0, mmadParams);
                }
            }
            mmadParams.cmatrixInitVal = false;
            mmadParams.cmatrixSource = false;
            SetFlag<HardEvent::M_MTE1>(ev);
            l0pp++;
        }
    }

    // Scheme-driven chunk loop over the resident block window x N-tile loop.
    __aicore__ inline void ProcessChunks(const BlockCtx& blockCtx, const TilingData& tiling, const L1Layout& l1Layout,
                                         GM_ADDR y, GM_ADDR y1, uint32_t groupCoutOff, GlobalTensor<uint64_t>& scale0Gm,
                                         GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                         GlobalTensor<float>& reluWeight1Gm, bool& needLoadBias,
                                         LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1, Load3DCtx& ctx,
                                         uint32_t& l0pp, uint32_t kL0MaxIter) const
    {
        typename Scheme::ChunkIter chunkIter;
        SpatialChunk chunk;
        for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
             more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
            // 1x1: the merged matrix spans all maps in M — one window from map
            // position 0 (host guarantees the full-map M). MULTI: per-map
            // windows, the map loop lives in MmadAccumulateTile.
            if constexpr (isKernel1x1Ib) {
                uint32_t mExtension = blockCtx.curIb * chunk.curM;
                ctx.xmTmp = ((static_cast<uint64_t>(mExtension) & MASK_16) << MSTEP_OFFSET) |
                            ((static_cast<uint64_t>(chunk.blockWinPosM) & MASK_16) << POSM_OFFSET);
                SetLoadDataRepeatWithStride(
                    LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(AlignB(mExtension, GM0) / GM0)));
            } else {
                ctx.xmTmp = ((static_cast<uint64_t>(chunk.curMAlign) & MASK_16) << MSTEP_OFFSET) |
                            ((static_cast<uint64_t>(chunk.blockWinPosM) & MASK_16) << POSM_OFFSET);
                SetLoadDataRepeatWithStride(
                    LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(chunk.curMAlign / GM0)));
            }

            // One fixpipe writes all maps of the group (dn/nd dim iterates the
            // maps). NCHW: fpDstDnStride = hwOut * effectiveCout; NHWC:
            // fpDstDnStride = hwOut (dstNdStride = fpDstDnStride * effectiveCout).
            uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
            uint64_t effectiveCout = (tiling.strideWriteDstStride != 0) ? tiling.total_shape_cout : tiling.cout;
            uint32_t fpDnNum = blockCtx.curIb;
            uint32_t fpDstDnStride = BlockCtx::isNHWCout ? static_cast<uint32_t>(hwOut) :
                                                           static_cast<uint32_t>(hwOut * effectiveCout);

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
                // Single L0C buffer, explicit M<->FIX handshake (the unit-flag
                // state machine is disabled): wait the previous fixpipe
                // released L0C, accumulate, hand over to FIX, release after the
                // fixpipe drained. Ping-pong applies to L0A/L0B only.
                WaitFlag<HardEvent::FIX_M>(EVT_CL0_DONE);
                MmadAccumulateTile(blockCtx, tiling, al1, bl1, cl0, chunk.curM, chunk.curMAlign, curMmadN, kL0MaxIter,
                                   ctx, l1Layout, needLoadBias, nOff, curN, l0pp);
                SetFlag<HardEvent::M_FIX>(EVT_CL0_DONE);
                WaitFlag<HardEvent::M_FIX>(EVT_CL0_DONE);
                copyOut_.template DoCopyOut<OutputT, 0>(blockCtx, tiling, y, cl0, l1Layout, chunk.outOff, chunk.fpMSize,
                                                        chunk.curMAlign, curN, fpDnNum, fpDstDnStride, nOff,
                                                        groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                if (tiling.dualOutput) {
                    copyOut_.template DoCopyOut<Output1T, 1>(
                        blockCtx, tiling, y1, cl0, l1Layout, chunk.outOff, chunk.fpMSize, chunk.curMAlign, curN,
                        fpDnNum, fpDstDnStride, nOff, groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                }
                SetFlag<HardEvent::FIX_M>(EVT_CL0_DONE);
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

#endif // FULL_LOAD_INNER_BATCH_PROCESSOR_H
