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
 * BlockCtx: per-block partition result carrier (no loop variables), plus the
 * BlockScheduler that fills it. Carries the FULL ops-nn feature set: group
 * axis, inner batch, HW-mode Wo split.
 *
 * Members are intentionally not zero-initialised: the scheduler assigns every
 * member that downstream code reads, which avoids a long chain of scalar stores
 * at construction. Transient values that only live inside the scheduler are
 * plain locals and are not carried in the struct.
 */
#ifndef CONV2D_SMALL_KERNEL_BLOCK_CTX_H
#define CONV2D_SMALL_KERNEL_BLOCK_CTX_H

#include "conv2d_small_kernel_common.h"

namespace small_conv {

template <typename Traits, bool IsNHWCin_, bool IsNHWCout_, ConvFormat WeightFmt_, bool IsHwMode>
struct BlockCtx {
    using FmapT = typename Traits::FmapType;
    using WeightT = typename Traits::WeightType;
    using BiasT = typename Traits::BiasType;
    using OutputT = typename Traits::OutputType;
    using Output1T = typename Traits::Output1Type;
    using L0cT = typename Traits::L0cT;

    static constexpr uint32_t GK0 = Traits::GK0;
    static constexpr uint32_t GK0Fmap = Traits::GK0Fmap;
    static constexpr uint32_t L0C_ELEMS = Traits::L0C_ELEMS;
    static constexpr uint32_t AL0_BUF_ELEMS = Traits::AL0_BUF_ELEMS;
    static constexpr uint32_t BL0_BUF_ELEMS = Traits::BL0_BUF_ELEMS;
    static constexpr bool isHw = IsHwMode;
    static constexpr bool isNHWCin = IsNHWCin_;
    static constexpr bool isNHWCout = IsNHWCout_;
    static constexpr ConvFormat weightFmt = WeightFmt_;

    bool active;

    // Block partition indices (group / N index kept for weight/bias addressing)
    uint32_t groupIdx;
    uint32_t nIdx;

    // N direction
    // Mutable: the scheduler seeds it from group iteration 0; the M-mode
    // processors update it per group iteration (mirrors the legacy
    // CalcActualCoForGroupIter side effect on actualCo_).
    mutable uint32_t actualCo; // valid N for this core (Fixpipe nSize)
    uint32_t nIdxStart;        // N start offset in cout
    uint32_t n1PerCore;        // CeilDiv(actualCo, GN0)

    // K direction
    uint32_t cinAligned;
    uint32_t kTotalFmap;
    uint32_t k1Total;

    // M direction (M-mode: flattened M; HW-mode: Ho rows)
    uint32_t mIdxStart;
    uint32_t actualM;
    uint32_t hoL0;

    // HW-mode columns
    uint32_t hoIdxStart;
    uint32_t woIdxStart;
    uint32_t actualHo;
    uint32_t actualWo;
    uint32_t singleCoreWo;
    uint32_t woL0;

    // fmap / batch
    uint32_t orgWin;
    uint32_t batchStart;
    uint32_t singleCoreBatch;
    mutable uint32_t curBatchIdx; // current batch being processed (updated per inner-batch loop)

    // Group-axis iteration (M-mode only)
    uint32_t singleGroupIter;
    uint32_t groupBlockStride;
    uint32_t groupCinStep;
    uint32_t groupCoutStep;
    bool isGroupDimTail;
    uint32_t enlargeTail;
    uint32_t perGroupCo; // effective co per group/fweight (adjusted for enlarge tail)
};

// Group-axis iteration params (mirrors ops-nn ComputeGroupIterParams).
template <typename BlockCtx, typename TilingData>
struct ComputeGroupIterParamsTool {
    __aicore__ inline void operator()(BlockCtx& bc, const TilingData& tiling) const
    {
        uint32_t groupCin = tiling.cin / tiling.groups;
        uint32_t groupCout = tiling.cout / tiling.groups;
        uint32_t wholeDim = tiling.groupOpt > 0 ? tiling.groupOpt : tiling.groups > 1 ? tiling.groups : 1;

        uint32_t maxDimPerCore = CeilDiv(wholeDim, tiling.groupDim);
        uint32_t realDim = CeilDiv(wholeDim, maxDimPerCore);
        bc.groupBlockStride = maxDimPerCore;
        bc.isGroupDimTail = (bc.groupIdx + 1 == realDim);

        if (bc.groupIdx >= realDim) {
            bc.singleGroupIter = 0;
        } else {
            bc.singleGroupIter = bc.isGroupDimTail ? wholeDim - (realDim - 1) * maxDimPerCore : maxDimPerCore;
        }

        bc.enlargeTail = 0;
        bc.perGroupCo = groupCout;
        if (tiling.groupOpt > 0) {
            bc.groupCinStep = tiling.cinOpt;
            bc.groupCoutStep = tiling.coutOpt;
            bc.perGroupCo = tiling.coutOpt;
            bc.enlargeTail = tiling.groups % tiling.enlarge;
            if (bc.isGroupDimTail && bc.enlargeTail != 0) {
                bc.perGroupCo = bc.enlargeTail * groupCout;
            }
        } else if (tiling.groups > 1) {
            bc.groupCinStep = groupCin;
            bc.groupCoutStep = groupCout;
        } else {
            bc.groupCinStep = tiling.cin;
            bc.groupCoutStep = tiling.cout;
        }
    }
};

// Actual valid N for one group/fweight iteration (mirrors CalcActualCoForGroupIter).
template <typename BlockCtx, typename TilingData>
struct CalcActualCoForGroupIterTool {
    __aicore__ inline uint32_t operator()(const BlockCtx& bc, const TilingData& tiling, uint32_t groupIter) const
    {
        uint32_t curPerGroupCo = bc.perGroupCo;
        if (tiling.groupOpt > 0 && !(bc.isGroupDimTail && bc.enlargeTail != 0 && groupIter + 1 == bc.singleGroupIter)) {
            curPerGroupCo = tiling.coutOpt;
        }
        uint32_t coutStart = bc.nIdx * tiling.singleCoreCo;
        if (coutStart >= curPerGroupCo) {
            return INVALID_GROUP_ITER;
        }
        return (coutStart + tiling.singleCoreCo > curPerGroupCo) ? curPerGroupCo - coutStart : tiling.singleCoreCo;
    }
};

template <typename BlockCtx, typename TilingData>
struct BlockScheduler {
    __aicore__ inline BlockCtx operator()(const TilingData& tiling) const
    {
        BlockCtx bc;
        bc.active = false;

        uint32_t blockIdx = GetBlockIdx();
        constexpr bool isHw = BlockCtx::isHw;

        // Block decomposition indices live only here; only the derived offsets
        // are needed downstream.
        uint32_t blockBatchIdx;
        uint32_t blockGroupIdx;
        uint32_t blockNIdx;
        uint32_t blockMIdx;
        uint32_t blockHoIdx;
        uint32_t blockWoIdx;
        if constexpr (isHw) {
            uint32_t totalBlocks = tiling.batchDim * tiling.nDim * tiling.hoDim * tiling.woDim;
            if (blockIdx >= totalBlocks)
                return bc;
            uint32_t nxhxw = tiling.nDim * tiling.hoDim * tiling.woDim;
            blockBatchIdx = blockIdx / nxhxw;
            uint32_t rem = blockIdx % nxhxw;
            blockNIdx = rem / (tiling.hoDim * tiling.woDim);
            rem = rem % (tiling.hoDim * tiling.woDim);
            blockHoIdx = rem / tiling.woDim;
            blockWoIdx = rem % tiling.woDim;
            blockGroupIdx = 0;
            blockMIdx = 0;
        } else {
            uint32_t totalBlocks = tiling.batchDim * tiling.nDim * tiling.hoDim * tiling.groupDim;
            if (blockIdx >= totalBlocks)
                return bc;
            uint32_t nxm = tiling.nDim * tiling.hoDim;
            blockBatchIdx = blockIdx / (tiling.groupDim * nxm);
            uint32_t rem = blockIdx % (tiling.groupDim * nxm);
            blockGroupIdx = rem / nxm;
            rem = rem % nxm;
            blockNIdx = rem / tiling.hoDim;
            blockMIdx = rem % tiling.hoDim;
            blockHoIdx = 0;
            blockWoIdx = 0;
        }

        uint32_t configured = static_cast<uint32_t>(tiling.singleCoreBatch == 0 ? 1u : tiling.singleCoreBatch);
        bc.batchStart = blockBatchIdx * configured;
        if (bc.batchStart >= tiling.batch) {
            return bc;
        }
        uint32_t remaining = static_cast<uint32_t>(tiling.batch) - bc.batchStart;
        bc.singleCoreBatch = (remaining < configured) ? remaining : configured;
        bc.curBatchIdx = bc.batchStart;
        bc.groupIdx = blockGroupIdx;
        bc.nIdx = blockNIdx;

        bc.cinAligned = static_cast<uint32_t>(AlignB(tiling.singleCoreCi, BlockCtx::GK0));
        bc.orgWin = static_cast<uint32_t>(tiling.win);

        if constexpr (isHw) {
            // HW-mode: groups guaranteed == 1 by caller; no group-axis iteration.
            bc.singleGroupIter = 1;
            bc.groupBlockStride = 0;
            bc.groupCinStep = tiling.cin;
            bc.groupCoutStep = tiling.cout;
            bc.isGroupDimTail = false;
            bc.enlargeTail = 0;
            bc.perGroupCo = tiling.cout;

            // N-tail: last N-partition may have fewer real channels than singleCoreCo.
            uint32_t coutStart = bc.nIdx * tiling.singleCoreCo;
            if (coutStart >= tiling.cout) {
                bc.actualCo = 0;
            } else if (coutStart + tiling.singleCoreCo > tiling.cout) {
                bc.actualCo = tiling.cout - coutStart;
            } else {
                bc.actualCo = tiling.singleCoreCo;
            }
        } else {
            ComputeGroupIterParamsTool<BlockCtx, TilingData> groupParams;
            groupParams(bc, tiling);
            if (bc.singleGroupIter == 0) {
                return bc;
            }
            CalcActualCoForGroupIterTool<BlockCtx, TilingData> actualCo;
            bc.actualCo = actualCo(bc, tiling, 0);
            if (bc.actualCo == INVALID_GROUP_ITER) {
                bc.actualCo = 0;
            }
        }

        bc.nIdxStart = bc.nIdx * tiling.singleCoreCo;

        if constexpr (isHw) {
            bc.hoIdxStart = blockHoIdx * static_cast<uint32_t>(tiling.singleCoreHo);
            if (bc.hoIdxStart >= tiling.hout) {
                return bc;
            }
            bc.actualHo = static_cast<uint32_t>(tiling.singleCoreHo);
            if (bc.hoIdxStart + bc.actualHo > tiling.hout)
                bc.actualHo = tiling.hout - bc.hoIdxStart;

            bc.singleCoreWo = static_cast<uint32_t>(tiling.singleCoreWo);
            bc.woIdxStart = blockWoIdx * bc.singleCoreWo;
            if (bc.woIdxStart >= tiling.wout) {
                return bc;
            }
            bc.actualWo = bc.singleCoreWo;
            if (bc.woIdxStart + bc.actualWo > tiling.wout)
                bc.actualWo = tiling.wout - bc.woIdxStart;

            bc.actualM = bc.actualHo * bc.actualWo;
            bc.hoL0 = tiling.hoL0;
            bc.woL0 = tiling.woL0;
        } else {
            uint32_t totalM = static_cast<uint32_t>(tiling.hout * tiling.wout);
            bc.mIdxStart = blockMIdx * static_cast<uint32_t>(tiling.singleCoreHo);
            if (bc.mIdxStart >= totalM) {
                return bc;
            }
            bc.actualM = static_cast<uint32_t>(tiling.singleCoreHo);
            if (bc.mIdxStart + bc.actualM > totalM)
                bc.actualM = totalM - bc.mIdxStart;
            bc.hoL0 = tiling.hoL0;
        }

        bc.kTotalFmap = static_cast<uint32_t>(AlignB(tiling.singleCoreCi, BlockCtx::GK0Fmap)) * tiling.kh * tiling.kw;
        bc.n1PerCore = static_cast<uint32_t>(CeilDiv(bc.actualCo, GN0));
        bc.k1Total = static_cast<uint32_t>(CeilDiv(bc.cinAligned * tiling.kh * tiling.kw, BlockCtx::GK0));

        bc.active = true;
        return bc;
    }
};

} // namespace small_conv

#endif // CONV2D_SMALL_KERNEL_BLOCK_CTX_H
