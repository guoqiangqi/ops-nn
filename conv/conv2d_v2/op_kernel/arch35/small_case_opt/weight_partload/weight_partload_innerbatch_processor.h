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
 * WeightPartloadInnerBatchProcessor: weight-partload fold flow. The batch axis is
 * folded into groups of tiling.innerBatch maps; per group the fmap chunk walk
 * (weight K blocks x fmap Cin chunks) is driven by the base processor's
 * ProcessChunks, which is already fold-aware. This class owns the group / fold
 * loop and the event protocol (the weight K blocks stay partially resident, so
 * the fmap prefetch crosses the fold-group boundary).
 */
#ifndef WEIGHT_PARTLOAD_INNERBATCH_PROCESSOR_H
#define WEIGHT_PARTLOAD_INNERBATCH_PROCESSOR_H

#include "weight_partload_processor.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData, typename Scheme, FmapLoadMode FmMode, bool OneBatch,
          int8_t InnerBatchMode>
struct WeightPartloadInnerBatchProcessor
    : WeightPartloadProcessor<BlockCtx, TilingData, Scheme, FmMode, OneBatch, InnerBatchMode> {
    using Base = WeightPartloadProcessor<BlockCtx, TilingData, Scheme, FmMode, OneBatch, InnerBatchMode>;
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using GroupCtx = WpGroupCtx<BlockCtx>;

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        if (!blockCtx.active || blockCtx.actualCo == 0 || blockCtx.singleCoreBatch == 0) {
            return;
        }
        L1Layout l1 = this->MakeL1(blockCtx, tiling);

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        if (this->FmBufCnt(tiling) == DOUBLE_BUFFER_NUM) {
            SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        }
        SetFlag<HardEvent::MTE1_MTE2>(EVT_WP_W0);
        if (this->WtBufCnt(tiling) == DOUBLE_BUFFER_NUM) {
            SetFlag<HardEvent::MTE1_MTE2>(EVT_WP_W1);
        }

        uint32_t l0pp = 0;
        bool btUsed = false;
        // Folded flow: the L0C unit-flag state machine is disabled, so arm the
        // single-buffer M<->FIX handshake once; each N tile consumes then re-arms.
        SetFlag<HardEvent::FIX_M>(EVT_CL0_DONE);

        Process(blockCtx, tiling, l1, x, filter, bias, y, ep, l0pp, btUsed);

        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        if (this->FmBufCnt(tiling) == DOUBLE_BUFFER_NUM) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_WP_W0);
        if (this->WtBufCnt(tiling) == DOUBLE_BUFFER_NUM) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_WP_W1);
        }
        // Drain the L0C M<->FIX handshake: the last N tile re-arms FIX_M without a
        // consumer, and with no N tile the initial arm also needs draining. This
        // also fences the last folded Fixpipe before exit.
        WaitFlag<HardEvent::FIX_M>(EVT_CL0_DONE);
    }

protected:
    __aicore__ inline void Process(const BlockCtx& blockCtx, const TilingData& tiling, const L1Layout& l1, GM_ADDR x,
                                   GM_ADDR filter, GM_ADDR bias, GM_ADDR y, const ExtendParams* ep, uint32_t& l0pp,
                                   bool& btUsed) const
    {
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        // Group scale/relu reload token (FIX_MTE2): the L1 scale/relu buffers are
        // read by the Fixpipe. Armed here, waited at the deferred bias load site
        // (ProcessTiles), re-armed at each group end, drained at exit.
        SetFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        for (uint32_t groupIter = 0; groupIter < this->scheme_.GroupIters(blockCtx); groupIter++) {
            GroupPlan groupPlan = this->scheme_.GroupAt(blockCtx, tiling, groupIter);
            if (!groupPlan.valid) {
                continue;
            }
            blockCtx.actualCo = groupPlan.actualCo;

            GroupCtx gm;
            gm.y = y;
            gm.y1 = (tiling.dualOutput != 0) ? ep->y1 : y;
            gm.groupCoutOff = groupPlan.groupCoutOff;
            gm.n1Total = static_cast<uint32_t>(AlignB(blockCtx.groupCoutStep, GN0)) / GN0;
            GlobalTensor<OutputT> outputGm;
            GlobalTensor<Output1T> output1Gm;
            this->setupGm_(blockCtx, tiling, x, filter, bias, y, ep, groupIter, groupPlan.groupCoutOff,
                           groupPlan.groupChanOff, this->scheme_.OutBaseOff(blockCtx, tiling), gm.fmapGm, gm.filterGm,
                           gm.biasGm, outputGm, output1Gm, gm.scale0Gm, gm.scale1Gm, gm.reluWeight0Gm,
                           gm.reluWeight1Gm);

            // Wait only when a reload happens, else the token unbalances (!hasBias).
            // The bias/scale L1 copy is deferred to ProcessTiles (after the first
            // fmap/weight DMA is issued), see needLoadBias.
            if (tiling.hasBias) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            bool biasL1Waited = false;
            bool needLoadBias = true;
            bool fixParamPending = false;

            WpFmCache fmCache = {
                {WP_INVALID_IDX, WP_INVALID_IDX}, {false, false}, {{}, {}}, {WP_INVALID_IDX, WP_INVALID_IDX}, 0};
            // Fold the core's maps into groups of tiling.innerBatch (tail-aware curInnerBatch):
            // one folded fmap group load, one folded Mmad/fixpipe per group.
            const uint32_t innerBatchTotal = (static_cast<uint32_t>(tiling.innerBatch) > 1) ?
                                                 static_cast<uint32_t>(tiling.innerBatch) :
                                                 1;
            const uint32_t loopBatch = static_cast<uint32_t>(
                CeilDiv(static_cast<uint32_t>(blockCtx.singleCoreBatch), innerBatchTotal));
            const uint32_t tail = static_cast<uint32_t>(blockCtx.singleCoreBatch) - (loopBatch - 1) * innerBatchTotal;
            for (uint32_t batchGroupIdx = 0; batchGroupIdx < loopBatch; batchGroupIdx++) {
                blockCtx.curInnerBatch = (batchGroupIdx + 1 == loopBatch) ? tail : innerBatchTotal;
                blockCtx.curBatchIdx = blockCtx.batchStart + batchGroupIdx * innerBatchTotal;
                this->setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, gm.fmapGm);
                this->ProcessChunks(blockCtx, tiling, l1, gm, x, groupPlan.groupChanOff, batchGroupIdx, fmCache, l0pp,
                                    btUsed, biasL1Waited, needLoadBias, fixParamPending);
            }
            if (tiling.hasBias) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            // Re-arm for the next group: enqueued on FIX behind this group's Fixpipes.
            SetFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        WaitFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
    }
};

} // namespace small_conv

#endif // WEIGHT_PARTLOAD_INNERBATCH_PROCESSOR_H
