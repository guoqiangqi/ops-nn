/**
 * BlockCtx: per-block partition result carrier (no loop variables), plus the
 * BlockScheduler that fills it. Carries the FULL ops-nn feature set: group
 * axis, inner batch, HW-mode Wo split.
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

    bool active = false;

    // Block partition indices
    uint32_t batchIdx = 0;
    uint32_t groupIdx = 0;
    uint32_t nIdx = 0;
    uint32_t mIdx = 0;
    uint32_t hoIdx = 0;
    uint32_t woIdx = 0;

    // N direction
    uint32_t actualCo = 0;    // valid N for this core (Fixpipe nSize)
    uint32_t nIdxStart = 0;   // N start offset in cout
    uint32_t n1PerCore = 0;   // CeilDiv(actualCo, GN0)
    uint32_t coutAligned = 0; // per-core group cout aligned (M-mode group conv)
    uint32_t n1Total = 0;     // per-core group cout / GN0 (M-mode group conv)

    // K direction
    uint32_t cinAligned = 0;
    uint32_t kTotal = 0;
    uint32_t kTotalFmap = 0;
    uint32_t k1Total = 0;

    // M direction (M-mode: flattened M; HW-mode: Ho rows)
    uint32_t mIdxStart = 0;
    uint32_t actualM = 0;
    uint32_t ml0 = 0;         // AlignB(actualM, GM0)
    uint32_t totalM = 0;
    uint32_t hoL0 = 0;

    // HW-mode columns
    uint32_t hoIdxStart = 0;
    uint32_t woIdxStart = 0;
    uint32_t actualHo = 0;
    uint32_t actualWo = 0;
    uint32_t singleCoreWo = 0;
    uint32_t woL0 = 0;

    // fmap / batch
    uint32_t orgWin = 0;
    uint32_t batchStart = 0;
    uint32_t singleCoreBatch = 1;
    mutable uint32_t curBatchIdx = 0;  // current batch being processed (updated per inner-batch loop)
    bool enableBatchDoubleBuffer = false;

    // Group-axis iteration (M-mode only)
    uint32_t singleGroupIter = 0;
    uint32_t groupBlockStride = 0;
    uint32_t groupCinStep = 0;
    uint32_t groupCoutStep = 0;
    bool isGroupDimTail = false;
    uint32_t enlargeTail = 0;
    uint32_t perGroupCo = 0;  // effective co per group/fweight (adjusted for enlarge tail)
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
        uint32_t blockIdx = GetBlockIdx();
        constexpr bool isHw = BlockCtx::isHw;

        if constexpr (isHw) {
            uint32_t totalBlocks = tiling.batchDim * tiling.nDim * tiling.hoDim * tiling.woDim;
            if (blockIdx >= totalBlocks) return bc;
            bc.active = true;
            uint32_t nxhxw = tiling.nDim * tiling.hoDim * tiling.woDim;
            bc.batchIdx = blockIdx / nxhxw;
            uint32_t rem = blockIdx % nxhxw;
            bc.nIdx = rem / (tiling.hoDim * tiling.woDim);
            rem = rem % (tiling.hoDim * tiling.woDim);
            bc.hoIdx = rem / tiling.woDim;
            bc.woIdx = rem % tiling.woDim;
        } else {
            uint32_t totalBlocks = tiling.batchDim * tiling.nDim * tiling.hoDim * tiling.groupDim;
            if (blockIdx >= totalBlocks) return bc;
            bc.active = true;
            uint32_t nxm = tiling.nDim * tiling.hoDim;
            bc.batchIdx = blockIdx / (tiling.groupDim * nxm);
            uint32_t rem = blockIdx % (tiling.groupDim * nxm);
            bc.groupIdx = rem / nxm;
            rem = rem % nxm;
            bc.nIdx = rem / tiling.hoDim;
            bc.mIdx = rem % tiling.hoDim;
        }

        uint32_t configured = static_cast<uint32_t>(tiling.singleCoreBatch == 0 ? 1u : tiling.singleCoreBatch);
        bc.batchStart = bc.batchIdx * configured;
        bc.curBatchIdx = bc.batchStart;
        if (bc.batchStart >= tiling.batch) {
            bc.active = false;
            return bc;
        }
        uint32_t remaining = static_cast<uint32_t>(tiling.batch) - bc.batchStart;
        bc.singleCoreBatch = (remaining < configured) ? remaining : configured;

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
                bc.active = false;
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
            bc.hoIdxStart = bc.hoIdx * static_cast<uint32_t>(tiling.singleCoreHo);
            if (bc.hoIdxStart >= tiling.hout) {
                bc.active = false;
                return bc;
            }
            bc.actualHo = static_cast<uint32_t>(tiling.singleCoreHo);
            if (bc.hoIdxStart + bc.actualHo > tiling.hout) bc.actualHo = tiling.hout - bc.hoIdxStart;

            bc.singleCoreWo = static_cast<uint32_t>(tiling.singleCoreWo);
            bc.woIdxStart = bc.woIdx * bc.singleCoreWo;
            if (bc.woIdxStart >= tiling.wout) {
                bc.active = false;
                return bc;
            }
            bc.actualWo = bc.singleCoreWo;
            if (bc.woIdxStart + bc.actualWo > tiling.wout) bc.actualWo = tiling.wout - bc.woIdxStart;

            bc.totalM = bc.actualHo * bc.actualWo;
            bc.actualM = bc.totalM;
            bc.ml0 = static_cast<uint32_t>(AlignB(bc.actualM, GM0));
            bc.hoL0 = tiling.hoL0;
            bc.woL0 = tiling.woL0;
        } else {
            bc.totalM = static_cast<uint32_t>(tiling.hout * tiling.wout);
            bc.mIdxStart = bc.mIdx * static_cast<uint32_t>(tiling.singleCoreHo);
            if (bc.mIdxStart >= bc.totalM) {
                bc.active = false;
                return bc;
            }
            bc.actualM = static_cast<uint32_t>(tiling.singleCoreHo);
            if (bc.mIdxStart + bc.actualM > bc.totalM) bc.actualM = bc.totalM - bc.mIdxStart;
            bc.ml0 = static_cast<uint32_t>(AlignB(bc.actualM, GM0));
            bc.hoL0 = tiling.hoL0;
        }

        bc.kTotal = bc.cinAligned * tiling.kh * tiling.kw;
        bc.kTotalFmap = static_cast<uint32_t>(AlignB(tiling.singleCoreCi, BlockCtx::GK0Fmap)) * tiling.kh * tiling.kw;
        bc.n1PerCore = static_cast<uint32_t>(CeilDiv(bc.actualCo, GN0));
        bc.k1Total = static_cast<uint32_t>(CeilDiv(bc.kTotal, BlockCtx::GK0));
        return bc;
    }
};

}  // namespace small_conv

#endif  // CONV2D_SMALL_KERNEL_BLOCK_CTX_H
