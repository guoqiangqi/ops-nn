/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * WeightPartloadProcessor: the weight does not fully fit in L1 (kBL1 < full K and/or
 * nBL1 < singleCoreCo), so it is reloaded per (K block x N tile) slice from GM while the
 * K reduction runs.
 *
 * Scope (kept in sync with Conv2dBaseTiling::GetSmallKernelVal):
 *   - dav-35 family only (host gate DAV_3510/DAV_5102, kernel SEL under __DAV_35_FAMILY__);
 *   - NZ weight (FRACTAL_Z) only: the block loader implements the [k1][n1][n0][k0] layout;
 *   - group conv in M mode only (NORMAL_CONV runs a single group iteration; OPT group
 *     advances one packed fweight per iteration, enlarge tail included; ORI group does
 *     not occur on 3510: every group conv arrives as OPT fweights). Multi-batch A16W8 is
 *     allowed.
 *   - fmap/weight same dtype, or A16W8 (fp16 fmap x int8 weight). For A16W8 the tiling k0
 *     follows the weight dtype (32), so kAL1/kBL1/kL0 stay 32-aligned while the kernel
 *     drives the K loop by the fmap-aligned kTotalFmap and ceil-pads every weight copy
 *     to GK0, mirroring the sibling processors' tail-block logic.
 *   - pad <= kernel, no weight-UB-trans, no C04, innerBatch == 1 (enforced by
 *     IsSmallKernelBlocked); bias / vector fixp params stay fully loaded in L1.
 *
 * The fmap load strategy is a compile-time template parameter (FmapLoadMode) so this
 * single processor cross-cuts the three fmap strategies of the sibling pipelines:
 *   FULL          - fmap fully resident per spatial chunk (kAL1 covers the whole K), one
 *                   FM buffer reloaded per spatial chunk (legacy full-load);
 *   SPLIT         - fmap split-loaded in kAL1-sized chunks (kAL1 < full K), ping-pong
 *                   when the tiling reserved an A1 double buffer (pBufferFlag bit3),
 *                   serialized single-buffer preloads otherwise (legacy fm-partload);
 *   FULL_TO_SPLIT - fmap nominally full-load, but proactively split Cin in halves and
 *                   double-buffered so FM loads overlap with MMAD (legacy cin-split).
 *
 * The weight slice is double-buffered when the tiling reserved a BL1 ping-pong
 * (pBufferFlag bit 4), prefetching block k+1 while block k is in MMAD. The K loop advances
 * in "K runs" = intersection of the weight K block and the FM L1 chunk, so kAL1/kBL1 do
 * not need to divide each other; kL0 tiles never straddle a block boundary (tiling gate).
 *
 * Mode-agnostic: the M-mode / HW-mode spatial iteration (partition, group loop, chunk
 * loop, fixpipe geometry) is delegated to the Scheme module, so this processor composes
 * with either scheme.
 */
#ifndef WEIGHT_PARTLOAD_PROCESSOR_H
#define WEIGHT_PARTLOAD_PROCESSOR_H

#include "../conv2d_small_kernel_common.h"
#include "../conv2d_small_kernel_block_ctx.h"
#include "../conv2d_small_kernel_tile_ops.h"

namespace small_conv {

enum class FmapLoadMode : uint8_t {
    FULL,
    SPLIT,
    FULL_TO_SPLIT,
};

// Event ids (all <= 7; flags are per (src,dst) pipe pair, so equal ids on different pairs
// are independent). FM buf 0/1 reuse the EVT_FMAP_BUF0/1 ids of the sibling pipelines.
//   0 / 1 : M_MTE1    L0A/L0B ping-pong (M_MTE1 re-arm, MTE1_M handshake)
//   1 / 2 : MTE2_MTE1 / MTE1_MTE2  FM buffer 0 / 1 loaded / released
//   3 / 4 : MTE2_MTE1 / MTE1_MTE2  weight buffer 0 / 1 loaded / released
//   5     : MTE2_MTE1  bias L1 loaded (EVT_BIAS_DONE, shared with the BT sync below)
//           M_MTE1 id 5 additionally syncs the bias-table overwrite with the previous
//           MMAD inside LoadBiasToBTTool (nL0 < nBL1 only)
//   6     : M_MTE1    BT reuse sync for the weight-partload N split (nBL1 blocks keep
//                     reloading BT even when nL0 >= nBL1, which the tool's own guard
//                     does not cover)
//   7     : MTE1_MTE2 bias L1 ownership token (EVT_GROUP_BIAS_DONE): armed at entry ->
//                     waited before each group's bias reload -> re-armed at each group's
//                     end (fires once every MTE1 read of the group completed)
constexpr event_t EVT_WP_W0 = static_cast<event_t>(3);
constexpr event_t EVT_WP_W1 = static_cast<event_t>(4);
constexpr event_t EVT_WP_BT_SYNC = static_cast<event_t>(6); // M_MTE1 pair only
constexpr uint32_t WP_INVALID_IDX = ~0u;
constexpr uint32_t WP_L1_PB_BL1_BIT = 4; // pBufferFlag bit: BL1 ping-pong reserved

template <typename BlockCtx, typename TilingData>
struct WpState {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;

    GlobalTensor<FmapT> fmapGm;
    GlobalTensor<WeightT> filterGm;
    L1Layout l1;
    Load3DCtx load3dCtx;
    bool active;

    // FM chunk granularity (K elements per chunk = cinL1 * kh * kw).
    uint32_t cinL1;
    uint32_t kStep;
    uint32_t fmBufCnt; // 1 (FULL, or SPLIT without A1 DB) / 2 (SPLIT with DB, FULL_TO_SPLIT)
    uint32_t al1ElemPerBuf;
    uint32_t al1BufBytes;

    // Weight block granularity (FmMode-independent).
    uint32_t k1Blk;        // kBL1 / GK0: k1 rows per K block
    uint32_t kBlkCnt;      // CeilDiv(fullK, kBL1): K blocks
    uint32_t nBlk;         // nBL1: N block length in elements
    uint32_t nTileStep;    // min(nL0, nBL1): max N per L0 tile
    uint32_t n1Tile;       // AlignB(nTileStep, GN0) / GN0: max n1 fractals per tile
    uint32_t bl1ElemCount; // k1Blk * n1Tile * GN0 * GK0 (per weight buffer)
    uint32_t bl1BufBytes;
    uint32_t wtBufCnt; // 1 / 2 (pBufferFlag bit 4)
    uint32_t n1Total;  // per-group n1 row width of the NZ weight block

    // Double-buffer state (per spatial chunk in ProcessTiles; INVALID = free/stale).
    uint32_t fmChunkLoaded[2];
    uint32_t wBlkLoaded[2];
    bool fmPending[2]; // FM load issued, not yet consumed
    bool wPending[2];  // weight load issued, not yet consumed
    bool biasL1Waited; // per group: EVT_BIAS_DONE consumed by the first BT load
    bool btUsed;       // BT written at least once (sync on reuse)
    uint32_t l0pp;
};

// GM -> L1 copy of one (K block x N tile) weight slice. FRACTAL_Z weight is
// [k1][n1Total][GN0][GK0] inside the current group/fweight block; only this tile's N
// range of one K block is copied, dst-gap 0 so BL1 holds the compact [k1Block][n1Tile]
// slice. The tail block is ceil-padded to GK0 (A16W8: curK is fmap-aligned, the copy
// rounds up to the weight k0).
template <typename BlockCtx, typename TilingData>
struct LoadWeightBlockTool {
    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling,
                                      const GlobalTensor<typename BlockCtx::WeightT>& filterGm,
                                      LocalTensor<typename BlockCtx::WeightT>& bl1, uint32_t kOff, uint32_t curK,
                                      uint32_t nOff, uint32_t n1Tile, uint32_t n1Total) const
    {
        using WeightT = typename BlockCtx::WeightT;
        uint32_t k1Block = static_cast<uint32_t>(CeilDiv(curK, BlockCtx::GK0));
        uint32_t k1Start = kOff / BlockCtx::GK0;
        uint32_t n1Start = (blockCtx.nIdx * tiling.singleCoreCo + nOff) / GN0;

        uint64_t srcGmOff = (static_cast<uint64_t>(k1Start) * n1Total + n1Start) * GN0 * BlockCtx::GK0;
        uint32_t tileBytes = GN0 * BlockCtx::GK0 * sizeof(WeightT);
        uint16_t blkLen = static_cast<uint16_t>((n1Tile * tileBytes) / 32);
        uint16_t srcGap = static_cast<uint16_t>(((n1Total - n1Tile) * tileBytes) / 32);
        DataCopyParams cp(static_cast<uint16_t>(k1Block), blkLen, srcGap, 0);
        DataCopy(bl1, filterGm[srcGmOff], cp);
    }
};

// L1 -> L0B slice load. BL1 holds only the current tile's N range, so the addressing is
// relative to the slice (MStartPosition 0, SrcStride = n1Tile) instead of the whole
// core's N range like LoadBL0Tool.
template <typename BlockCtx>
struct LoadBL0BlockTool {
    __aicore__ inline void operator()(LocalTensor<typename BlockCtx::WeightT>& bl0,
                                      LocalTensor<typename BlockCtx::WeightT>& bl1, uint32_t kOff, uint32_t curK,
                                      uint32_t n1Tile) const
    {
        using WeightT = typename BlockCtx::WeightT;
        uint32_t kStep = static_cast<uint32_t>(CeilDiv(curK, BlockCtx::GK0));
        uint32_t mStep = n1Tile;
        Load2DBitModeParam param;
        param.SetMStartPosition(0);
        param.SetKStartPosition(kOff / BlockCtx::GK0);
        param.SetMStep(static_cast<uint16_t>(mStep));
        param.SetKStep(static_cast<uint16_t>(kStep));
        param.SetSrcStride(static_cast<int32_t>(n1Tile));
        param.SetDstStride(static_cast<uint16_t>(mStep));
        param.SetIfTranspose(false);
        LoadData<TPosition::B2, TPosition::B1, WeightT>(bl0, bl1, param);
    }
};

template <typename BlockCtx, typename TilingData, typename Scheme, FmapLoadMode FmMode>
struct WeightPartloadProcessor {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    static constexpr uint32_t GK0 = BlockCtx::GK0;
    static constexpr uint32_t GK0Fmap = BlockCtx::GK0Fmap;
    using State = WpState<BlockCtx, TilingData>;

    Scheme scheme_;
    ComputeL1LayoutTool<BlockCtx, TilingData> l1Layout_;
    SetupGmTool<BlockCtx, TilingData> setupGm_;
    LoadBiasScaleL1Tool<BlockCtx, TilingData> loadBiasScale_;
    LoadBiasToBTTool<BlockCtx, TilingData> loadBiasToBt_;
    LoadAL0Tool<BlockCtx> loadAl0_;
    InitMmadParamsTool<BlockCtx, TilingData> initMmadParams_;
    CopyOutTool<BlockCtx, TilingData> copyOut_;
    LoadWeightBlockTool<BlockCtx, TilingData> loadWeightBlock_;
    LoadBL0BlockTool<BlockCtx> loadBl0Block_;

    // --------------------------------------------------------------- helpers
    static __aicore__ inline event_t FmEv(uint32_t buf) { return buf == 0 ? EVT_FMAP_BUF0 : EVT_FMAP_BUF1; }

    static __aicore__ inline event_t WEv(uint32_t buf) { return buf == 0 ? EVT_WP_W0 : EVT_WP_W1; }

    // FM buffer of a K chunk: the single-buffer fallback (SPLIT without an A1 DB
    // reservation) serializes every chunk through buffer 0.
    static __aicore__ inline uint32_t FmBufOf(const State& state, uint32_t fmChunk)
    {
        return state.fmBufCnt == 1 ? 0 : (fmChunk & 1);
    }

    static __aicore__ inline void CalcFmChunk(const TilingData& tiling, const State& state, uint32_t fmChunk,
                                              uint32_t& cinOff, uint32_t& curCinOri)
    {
        cinOff = fmChunk * state.cinL1;
        curCinOri = state.cinL1;
        if (cinOff + curCinOri > static_cast<uint32_t>(tiling.singleCoreCi)) {
            curCinOri = static_cast<uint32_t>(tiling.singleCoreCi) - cinOff;
        }
    }

    __aicore__ inline void LoadFmapL1Chunk(const TilingData& tiling, State& state, uint32_t bufIdx, uint32_t curHi,
                                           uint32_t hiLoadOff, uint32_t curWi, uint32_t wiLoadOff, uint32_t cinOff,
                                           uint32_t curCin) const
    {
        uint32_t elemCount = curHi * curWi * curCin;
        LocalTensor<FmapT> al1(TPosition::A1, bufIdx * state.al1BufBytes, elemCount);
        scheme_.LoadFmapWindow(tiling, state.fmapGm, al1, curHi, hiLoadOff, curWi, wiLoadOff, cinOff, curCin);
    }

    // Chunk-level Load3D context (mirror of CinSplitProcessor::SetupLoad3DForChunk).
    __aicore__ inline Load3DCtx SetupLoad3DForChunk(const BlockCtx& blockCtx, const TilingData& tiling,
                                                    const SpatialChunk& c, uint32_t curCin) const
    {
        (void)blockCtx;
        uint8_t padList[PAD_LIST_NUM] = {static_cast<uint8_t>(c.l3dPadLeft), static_cast<uint8_t>(c.l3dPadRight),
                                         static_cast<uint8_t>(c.padTop), static_cast<uint8_t>(PAD_BOTTOM_VALUE)};
        Load3DSetFMatrixCal(c.curHi, c.curWi, padList);
        Load3DSetPaddingCal(tiling.offsetx);

        Load3DCtx ctx;
        ctx.xmTmp = ((static_cast<uint64_t>(c.curMAlign) & MASK_16) << MSTEP_OFFSET) |
                    ((static_cast<uint64_t>(c.chunkWinPosM) & MASK_16) << POSM_OFFSET);
        ctx.xtBase = ((static_cast<uint64_t>(tiling.strideW) & MASK_6) << 0) |
                     ((static_cast<uint64_t>(tiling.kw) & MASK_8) << KERNELW_OFFSET) |
                     ((static_cast<uint64_t>(tiling.kh) & MASK_8) << KERNELH_OFFSET) |
                     ((static_cast<uint64_t>(tiling.strideH) & MASK_6) << STRIDEH_OFFSET) |
                     ((static_cast<uint64_t>(tiling.kw) & NINTH_BIT_MASK) << KERNELW_HIGHEST_BIT_OFFSET) |
                     ((static_cast<uint64_t>(tiling.kh) & NINTH_BIT_MASK) << KERNELH_HIGHEST_BIT_OFFSET) |
                     ((static_cast<uint64_t>(tiling.dilationW) & MASK_8) << DILATIONW_OFFSET) |
                     ((static_cast<uint64_t>(tiling.dilationH) & MASK_8) << DILATIONH_OFFSET) |
                     ((static_cast<uint64_t>(curCin) & MASK_16) << CIN_OFFSET);
        SetLoadDataRepeatWithStride(LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(c.curMAlign / GM0)));
        return ctx;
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

    // One FM L1 chunk: stream the chunk's GM window, notify MTE1, and refresh the Load3D
    // context for the chunk's channel count.
    __aicore__ inline void LoadFmChunk(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                       uint32_t fmChunk, const SpatialChunk& chunk) const
    {
        uint32_t cinOff;
        uint32_t curCinOri;
        CalcFmChunk(tiling, state, fmChunk, cinOff, curCinOri);
        uint32_t buf = FmBufOf(state, fmChunk);
        LoadFmapL1Chunk(tiling, state, buf, chunk.curHi, chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff, cinOff,
                        curCinOri);
        SetFlag<HardEvent::MTE2_MTE1>(FmEv(buf));
        state.load3dCtx = SetupLoad3DForChunk(blockCtx, tiling, chunk, AlignB(curCinOri, GK0Fmap));
    }

    // One (K block x N tile) weight slice into buffer wbuf.
    __aicore__ inline void LoadWeightBlockTo(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                             uint32_t kOff, uint32_t curK, uint32_t nOff, uint32_t n1Tile,
                                             uint32_t wbuf) const
    {
        LocalTensor<WeightT> bl1(TPosition::B1, state.l1.bl1OffBytes + wbuf * state.bl1BufBytes, state.bl1ElemCount);
        loadWeightBlock_(blockCtx, tiling, state.filterGm, bl1, kOff, curK, nOff, n1Tile, state.n1Total);
    }

    // --------------------------------------------------------------- Init
    __aicore__ inline void InitState(const BlockCtx& blockCtx, const TilingData& tiling, State& state) const
    {
        state.active = false;
        state.l0pp = 0;
        state.btUsed = false;
        state.biasL1Waited = false;
        state.fmChunkLoaded[0] = WP_INVALID_IDX;
        state.fmChunkLoaded[1] = WP_INVALID_IDX;
        state.fmPending[0] = false;
        state.fmPending[1] = false;
        state.wBlkLoaded[0] = WP_INVALID_IDX;
        state.wBlkLoaded[1] = WP_INVALID_IDX;
        state.wPending[0] = false;
        state.wPending[1] = false;

        uint32_t kernelHxW = tiling.kernelHxkernelW == 0 ? tiling.kh * tiling.kw : tiling.kernelHxkernelW;
        uint32_t fullK = blockCtx.kTotalFmap;
        // Guard the block-size divisions below; the tiling gate guarantees all of them.
        if (fullK == 0 || kernelHxW == 0 || tiling.kBL1 == 0 || tiling.nBL1 == 0 || tiling.nL0 == 0 ||
            tiling.kL0 == 0) {
            return;
        }

        // FM chunk granularity per strategy.
        if constexpr (FmMode == FmapLoadMode::FULL) {
            state.kStep = fullK;
            state.cinL1 = static_cast<uint32_t>(AlignB(tiling.singleCoreCi, GK0Fmap));
        } else if constexpr (FmMode == FmapLoadMode::SPLIT) {
            // SPLIT: tiling itself chunked the fmap (kAL1 < full K). Block length = the
            // smaller of the FM/weight blocks, re-multiplied after the fmap-k0 alignment
            // (the alignment gain stays within one fmap c0, so it never exceeds the
            // tiling's kAL1 reservation).
            uint32_t kStepRaw = tiling.kAL1 < tiling.kBL1 ? static_cast<uint32_t>(tiling.kAL1) :
                                                            static_cast<uint32_t>(tiling.kBL1);
            if (kStepRaw == 0) {
                return;
            }
            state.cinL1 = static_cast<uint32_t>(AlignB(kStepRaw / kernelHxW, GK0Fmap));
            if (state.cinL1 == 0) {
                return;
            }
            state.kStep = state.cinL1 * kernelHxW;
        } else {
            // FULL_TO_SPLIT: fmap is fully resident in the tiling's view (kAL1 >= full K),
            // but the kernel proactively halves Cin and double-buffers so FM loads overlap
            // with MMAD. The half is aligned to the WEIGHT k0 (GK0, mirroring
            // CinSplitProcessor::InitState) so every chunk boundary — and thus every K-run
            // start inside a weight block — stays on a weight-k0 row: for A16W8 GK0 (32) is
            // the fmap k0 (16) doubled, and a 16-only-aligned kStep would make the L0B
            // slice row index fractional.
            uint32_t halfCin = static_cast<uint32_t>(AlignB(blockCtx.cinAligned / CIN_L1_SPLIT_HALF, GK0));
            if (halfCin == 0 || static_cast<uint64_t>(halfCin) * kernelHxW >= fullK) {
                return;
            }
            state.cinL1 = halfCin;
            state.kStep = state.cinL1 * kernelHxW;
        }

        // Weight block granularity (FmMode-independent).
        state.k1Blk = static_cast<uint32_t>(tiling.kBL1) / GK0;
        state.kBlkCnt = static_cast<uint32_t>(CeilDiv(fullK, tiling.kBL1));
        state.nBlk = static_cast<uint32_t>(tiling.nBL1);
        state.nTileStep = tiling.nL0 < state.nBlk ? static_cast<uint32_t>(tiling.nL0) : state.nBlk;
        state.n1Tile = static_cast<uint32_t>(AlignB(state.nTileStep, GN0)) / GN0;
        if (state.k1Blk == 0 || state.kBlkCnt == 0 || state.nTileStep == 0) {
            return;
        }

        // Buffer counts: FM is double-buffered for SPLIT/FULL_TO_SPLIT when the tiling
        // reserved an A1 double buffer (pBufferFlag bit3); FULL_TO_SPLIT's two half
        // buffers always fit the full-load reservation, so it keeps both. Weight: honor
        // the BL1 ping-pong the tiling reserved (bit 4).
        if constexpr (FmMode == FmapLoadMode::FULL) {
            state.fmBufCnt = 1;
        } else if constexpr (FmMode == FmapLoadMode::SPLIT) {
            state.fmBufCnt = (tiling.pBufferFlag & AL1_DB_FLAG) != 0 ? 2 : 1;
        } else {
            state.fmBufCnt = 2;
        }
        state.wtBufCnt = ((static_cast<uint32_t>(tiling.pBufferFlag) >> WP_L1_PB_BL1_BIT) & 1) != 0 ? 2 : 1;

        // FM buffer size: whole block window when fully resident, otherwise the widest
        // chunk window (the block window is the upper bound of any chunk's window).
        FmapRange blockWindow = scheme_.ResolveBlockWindow(blockCtx, tiling);
        if constexpr (FmMode == FmapLoadMode::FULL) {
            state.al1ElemPerBuf = blockWindow.curHi * blockWindow.orgWin * state.cinL1;
        } else {
            uint32_t maxHoRelEnd = scheme_.MaxChunkHoSpan(blockCtx, tiling);
            uint32_t maxHiL1 = maxHoRelEnd * tiling.strideH + tiling.dilationH * (tiling.kh - 1) + tiling.padTop + 1;
            uint32_t hinFull = static_cast<uint32_t>(tiling.hin) + tiling.padTop + tiling.padBottom;
            if (maxHiL1 > hinFull) {
                maxHiL1 = hinFull;
            }
            state.al1ElemPerBuf = maxHiL1 * blockWindow.orgWin * state.cinL1;
        }
        state.al1BufBytes = state.al1ElemPerBuf * sizeof(FmapT);

        state.bl1ElemCount = state.k1Blk * state.n1Tile * GN0 * GK0;
        state.bl1BufBytes = state.bl1ElemCount * sizeof(WeightT);

        state.l1 = l1Layout_(tiling, state.fmBufCnt, state.al1ElemPerBuf, state.bl1ElemCount, state.wtBufCnt);
        if (state.l1.endBytes > TOTAL_L1_SIZE) {
            // The tiling reserved kBL1 * nBL1 with ping-pong; if a single block still
            // does not fit (n1Tile capped it), drop the ping-pong and retry once.
            if (state.wtBufCnt > 1) {
                state.wtBufCnt = 1;
                state.l1 = l1Layout_(tiling, state.fmBufCnt, state.al1ElemPerBuf, state.bl1ElemCount, 1);
                if (state.l1.endBytes > TOTAL_L1_SIZE) {
                    return;
                }
            } else {
                return;
            }
        }
        state.active = true;
    }

    // ---------------------------------------------------------------- entry
    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        if (!blockCtx.active || blockCtx.actualCo == 0 || blockCtx.singleCoreBatch == 0) {
            return;
        }
        State state;
        InitState(blockCtx, tiling, state);
        if (!state.active) {
            return;
        }

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        if constexpr (FmMode != FmapLoadMode::FULL) {
            SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
            if (state.fmBufCnt == 2) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
            }
        }
        SetFlag<HardEvent::MTE1_MTE2>(EVT_WP_W0);
        if (state.wtBufCnt == 2) {
            SetFlag<HardEvent::MTE1_MTE2>(EVT_WP_W1);
        }

        Process(blockCtx, tiling, state, x, filter, bias, y, ep);

        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        if constexpr (FmMode != FmapLoadMode::FULL) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
            if (state.fmBufCnt == 2) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
            }
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_WP_W0);
        if (state.wtBufCnt == 2) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_WP_W1);
        }
    }

private:
    // Unified group-axis / inner-batch / spatial-chunk loop with the bias-L1 ownership
    // token. The HW scheme's group plan degenerates to a single valid step, so the
    // handshake stays balanced for every bias combination:
    //   entry arm -> per-group wait (hasBias) -> group-end re-arm (hasBias) -> exit drain.
    __aicore__ inline void Process(const BlockCtx& blockCtx, const TilingData& tiling, State& state, GM_ADDR x,
                                   GM_ADDR filter, GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        GM_ADDR y1 = (tiling.dualOutput != 0) ? ep->y1 : y;
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            GroupPlan groupPlan = scheme_.GroupAt(blockCtx, tiling, groupIter);
            if (!groupPlan.valid) {
                continue;
            }
            // Per-iteration actual co: all downstream consumers (N loop bounds, bias/scale
            // loads, fixpipe nSize) must see this iteration's value.
            blockCtx.actualCo = groupPlan.actualCo;

            GlobalTensor<BiasT> biasGm;
            GlobalTensor<OutputT> outputGm;
            GlobalTensor<Output1T> output1Gm;
            GlobalTensor<uint64_t> scale0Gm, scale1Gm;
            GlobalTensor<float> reluWeight0Gm, reluWeight1Gm;
            setupGm_(blockCtx, tiling, x, filter, bias, y, ep, groupIter, groupPlan.groupCoutOff,
                     groupPlan.groupChanOff, scheme_.OutBaseOff(blockCtx, tiling), state.fmapGm, state.filterGm, biasGm,
                     outputGm, output1Gm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
            // Per-group n1 row width for the weight slice addressing (SetupGmTool re-based
            // filterGm to this group's block; each fweight only packs groupCoutStep
            // channels, not the whole cout).
            state.n1Total = static_cast<uint32_t>(AlignB(blockCtx.groupCoutStep, GN0)) / GN0;

            // Bias-L1 handoff wait: only when a bias reload actually happens, otherwise
            // the event would unbalance and deadlock for !hasBias.
            if (tiling.hasBias) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            loadBiasScale_(blockCtx, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, state.l1);
            // The Fixpipe reads vector scale/relu from L1 and does not sync on MTE2 by
            // itself: gate every later Fixpipe on the bias/scale copy.
            SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            state.biasL1Waited = false;

            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                setupFmapGmBatch(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, state.fmapGm);
                ProcessOneBatch(blockCtx, tiling, state, y, y1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                groupPlan.groupCoutOff);
            }
            // Release the bias L1 for the next group's reload: this MTE1 flag fires only
            // after every MTE1 read (LoadBiasToBT) of this group has completed. The BT is
            // reloaded per (nBL1 block, N tile) here, so unlike the sibling processors
            // the re-arm cannot be hoisted above the group end.
            if (tiling.hasBias) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
    }

    __aicore__ inline void ProcessOneBatch(const BlockCtx& blockCtx, const TilingData& tiling, State& state, GM_ADDR y,
                                           GM_ADDR y1, GlobalTensor<uint64_t>& scale0Gm,
                                           GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                           GlobalTensor<float>& reluWeight1Gm, uint32_t groupCoutOff) const
    {
        typename Scheme::ChunkIter chunkIter;
        SpatialChunk chunk;
        for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
             more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
            ProcessChunk(blockCtx, tiling, state, chunk, y, y1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                         groupCoutOff);
        }
    }

    // Spatial-chunk FM residency setup, then the N-tile x K-block state machine.
    __aicore__ inline void ProcessChunk(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                        const SpatialChunk& chunk, GM_ADDR y, GM_ADDR y1,
                                        GlobalTensor<uint64_t>& scale0Gm, GlobalTensor<uint64_t>& scale1Gm,
                                        GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
                                        uint32_t groupCoutOff) const
    {
        if constexpr (FmMode == FmapLoadMode::FULL) {
            // Whole chunk window resident: issue the (async) load once per spatial chunk;
            // the first tile consumes it via the FM0 flag. No release flag is needed: the
            // previous chunk's last L0A load has completed before this MTE2 overwrite
            // (Wait<MTE1_M> ordering inside RunKRange).
            LoadFmChunk(blockCtx, tiling, state, 0, chunk);
            state.fmChunkLoaded[0] = 0;
            state.fmPending[0] = true;
        } else {
            // Spatial chunk switch: the FM window changes, cached chunks are stale.
            state.fmChunkLoaded[0] = WP_INVALID_IDX;
            state.fmChunkLoaded[1] = WP_INVALID_IDX;
            state.fmPending[0] = false;
            state.fmPending[1] = false;
        }
        ProcessTiles(blockCtx, tiling, state, chunk, y, y1, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                     groupCoutOff);
    }

    // N-block x N-tile x K-block loop with the weight/FM double-buffer state machine.
    // FM chunks are cached across N tiles of one spatial chunk (chunk order over K is
    // monotonic); the weight cache is invalidated per tile (the slice depends on the N
    // range + group context).
    __aicore__ inline void ProcessTiles(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                        const SpatialChunk& chunk, GM_ADDR y, GM_ADDR y1,
                                        GlobalTensor<uint64_t>& scale0Gm, GlobalTensor<uint64_t>& scale1Gm,
                                        GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
                                        uint32_t groupCoutOff) const
    {
        uint32_t fullK = blockCtx.kTotalFmap;
        uint32_t kBL1 = static_cast<uint32_t>(tiling.kBL1);
        // actualCo changes per group iteration (OPT enlarge tail / N-tail cores), so the
        // N block count is refreshed here instead of being fixed by InitState().
        uint32_t nBlkCnt = static_cast<uint32_t>(CeilDiv(blockCtx.actualCo, state.nBlk));

        for (uint32_t nBlk = 0; nBlk < nBlkCnt; nBlk++) {
            uint32_t nBlkStart = nBlk * state.nBlk;
            uint32_t curNBlk = blockCtx.actualCo - nBlkStart;
            if (curNBlk > state.nBlk) {
                curNBlk = state.nBlk;
            }
            for (uint32_t nTileOff = 0; nTileOff < curNBlk; nTileOff += state.nTileStep) {
                uint32_t curN = curNBlk - nTileOff;
                if (curN > state.nTileStep) {
                    curN = state.nTileStep;
                }
                uint32_t nOff = nBlkStart + nTileOff;
                uint32_t n1Tile = static_cast<uint32_t>(AlignB(curN, GN0)) / GN0;

                LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
                MmadParams mmadParams;
                initMmadParams_(tiling, mmadParams, chunk.curMAlign, n1Tile * GN0);

                // The weight block depends on the N tile, so the cache is invalidated
                // per tile.
                state.wBlkLoaded[0] = WP_INVALID_IDX;
                state.wBlkLoaded[1] = WP_INVALID_IDX;
                state.wPending[0] = false;
                state.wPending[1] = false;

                for (uint32_t kBlk = 0; kBlk < state.kBlkCnt; kBlk++) {
                    uint32_t kBlkOff = kBlk * kBL1;
                    uint32_t curKBlk = fullK - kBlkOff;
                    if (curKBlk > kBL1) {
                        curKBlk = kBL1;
                    }
                    uint32_t wbuf = kBlk % state.wtBufCnt;
                    if (state.wBlkLoaded[wbuf] != kBlk) {
                        WaitFlag<HardEvent::MTE1_MTE2>(WEv(wbuf));
                        LoadWeightBlockTo(blockCtx, tiling, state, kBlkOff, curKBlk, nOff, n1Tile, wbuf);
                        SetFlag<HardEvent::MTE2_MTE1>(WEv(wbuf));
                        state.wBlkLoaded[wbuf] = kBlk;
                        state.wPending[wbuf] = true;
                    }
                    // Prefetch the next weight block into the alternate buffer while
                    // this one is in MMAD (double buffer only).
                    if (state.wtBufCnt == 2 && kBlk + 1 < state.kBlkCnt &&
                        state.wBlkLoaded[(kBlk + 1) & 1] != kBlk + 1) {
                        uint32_t nextOff = (kBlk + 1) * kBL1;
                        uint32_t nextK = fullK - nextOff;
                        if (nextK > kBL1) {
                            nextK = kBL1;
                        }
                        WaitFlag<HardEvent::MTE1_MTE2>(WEv((kBlk + 1) & 1));
                        LoadWeightBlockTo(blockCtx, tiling, state, nextOff, nextK, nOff, n1Tile, (kBlk + 1) & 1);
                        SetFlag<HardEvent::MTE2_MTE1>(WEv((kBlk + 1) & 1));
                        state.wBlkLoaded[(kBlk + 1) & 1] = kBlk + 1;
                        state.wPending[(kBlk + 1) & 1] = true;
                    }

                    uint32_t kCur = kBlkOff;
                    uint32_t kEnd = kBlkOff + curKBlk;
                    while (kCur < kEnd) {
                        // K run = intersection of the weight K block and the FM L1 chunk.
                        uint32_t fmChunk = kCur / state.kStep;
                        uint32_t chunkEnd = (fmChunk + 1) * state.kStep;
                        if (chunkEnd > fullK) {
                            chunkEnd = fullK;
                        }
                        uint32_t runEnd = chunkEnd < kEnd ? chunkEnd : kEnd;
                        uint32_t fbuf = FmBufOf(state, fmChunk);
                        if constexpr (FmMode != FmapLoadMode::FULL) {
                            if (state.fmChunkLoaded[fbuf] != fmChunk) {
                                WaitFlag<HardEvent::MTE1_MTE2>(FmEv(fbuf));
                                LoadFmChunk(blockCtx, tiling, state, fmChunk, chunk);
                                state.fmChunkLoaded[fbuf] = fmChunk;
                                state.fmPending[fbuf] = true;
                            }
                            // Prefetch the next FM chunk of this tile's K range (double
                            // buffer only: the single-buffer fallback serializes loads).
                            if (state.fmBufCnt == 2 && runEnd < fullK) {
                                uint32_t nextChunk = runEnd / state.kStep;
                                uint32_t nextBuf = FmBufOf(state, nextChunk);
                                if (state.fmChunkLoaded[nextBuf] != nextChunk) {
                                    WaitFlag<HardEvent::MTE1_MTE2>(FmEv(nextBuf));
                                    LoadFmChunk(blockCtx, tiling, state, nextChunk, chunk);
                                    state.fmChunkLoaded[nextBuf] = nextChunk;
                                    state.fmPending[nextBuf] = true;
                                }
                            }
                        }
                        // Consume the load-done flag once per (re)load; FULL mode reloads
                        // per spatial chunk and consumes it on the tile's first run.
                        if (state.fmPending[fbuf]) {
                            WaitFlag<HardEvent::MTE2_MTE1>(FmEv(fbuf));
                            state.fmPending[fbuf] = false;
                        }
                        if (state.wPending[wbuf]) {
                            WaitFlag<HardEvent::MTE2_MTE1>(WEv(wbuf));
                            state.wPending[wbuf] = false;
                        }

                        LocalTensor<FmapT> al1(TPosition::A1, fbuf * state.al1BufBytes, state.al1ElemPerBuf);
                        LocalTensor<WeightT> bl1(TPosition::B1, state.l1.bl1OffBytes + wbuf * state.bl1BufBytes,
                                                 state.bl1ElemCount);
                        bool releaseFm = (FmMode != FmapLoadMode::FULL) && (runEnd == chunkEnd);
                        bool releaseW = (runEnd == kEnd);
                        bool isFirstRun = (kBlk == 0) && (kCur == kBlkOff);
                        RunKRange(tiling, state, al1, bl1, cl0, mmadParams, kCur - fmChunk * state.kStep,
                                  kCur - kBlkOff, runEnd - kCur, nOff, curN, n1Tile, isFirstRun, runEnd == fullK);
                        // Releases are safe here: the run's last kl0 iteration already
                        // waited for MTE1_M, so the L0 loads reading these L1 buffers
                        // have completed.
                        if (releaseFm) {
                            SetFlag<HardEvent::MTE1_MTE2>(FmEv(fbuf));
                            state.fmChunkLoaded[fbuf] = WP_INVALID_IDX;
                        }
                        if (releaseW) {
                            SetFlag<HardEvent::MTE1_MTE2>(WEv(wbuf));
                            state.wBlkLoaded[wbuf] = WP_INVALID_IDX;
                        }
                        kCur = runEnd;
                    }
                }

                copyOut_.template DoCopyOut<OutputT, 0>(blockCtx, tiling, y, cl0, state.l1, chunk.outOff, chunk.fpMSize,
                                                        chunk.curMAlign, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff,
                                                        groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                if (tiling.dualOutput) {
                    copyOut_.template DoCopyOut<Output1T, 1>(blockCtx, tiling, y1, cl0, state.l1, chunk.outOff,
                                                             chunk.fpMSize, chunk.curMAlign, curN, chunk.fpDnNum,
                                                             chunk.fpDstDnStride, nOff, groupCoutOff, scale0Gm,
                                                             scale1Gm, reluWeight0Gm, reluWeight1Gm);
                }
            }
        }
    }

    // One K run: kl0-sized L0 tiles with the L0A/L0B ping-pong, accumulating into cl0.
    // relKOff is the run start relative to the resident FM chunk (A side); bRelKOff is
    // the run start relative to the resident weight block (B side) — they differ when a
    // chunk boundary falls inside a weight K block (kStep < kBL1). kLen is the run length.
    __aicore__ inline void RunKRange(const TilingData& tiling, State& state, LocalTensor<FmapT>& al1,
                                     LocalTensor<WeightT>& bl1, LocalTensor<L0cT>& cl0, MmadParams& mmadParams,
                                     uint32_t relKOff, uint32_t bRelKOff, uint32_t kLen, uint32_t nOff, uint32_t curN,
                                     uint32_t n1Tile, bool isFirstRun, bool isLastRun) const
    {
        uint32_t kL0 = static_cast<uint32_t>(tiling.kL0);
        uint32_t kl0Iters = static_cast<uint32_t>(CeilDiv(kLen, kL0));
        for (uint32_t kl0Iter = 0; kl0Iter < kl0Iters; kl0Iter++) {
            uint32_t kOff = kl0Iter * kL0;
            uint32_t curKInner = (kOff + kL0 > kLen) ? (kLen - kOff) : kL0;
            uint32_t curKAL0 = curKInner;
            if (isLastRun && kl0Iter + 1 == kl0Iters) {
                // Tail of the whole K reduction: the fmap side keeps the true remaining
                // length (kTotalFmap is only fmap-k0 aligned, so this tail can be shorter
                // than kL0), the weight side is padded up to the weight k0 (differs for
                // A16W8). Derived from this run's own geometry — unlike the sibling
                // processors' kTotalFmap % kL0 form it stays correct when the run does not
                // start on the kL0 grid (FULL_TO_SPLIT chunk boundaries are only
                // weight-k0 aligned).
                curKAL0 = kLen - kOff;
                curKInner = static_cast<uint32_t>(AlignB(curKAL0, GK0));
            }

            uint32_t buf = state.l0pp % 2;
            event_t ev = static_cast<event_t>(buf);
            LocalTensor<FmapT> al0(TPosition::A2, buf * AL0_BUF_BYTES, BlockCtx::AL0_BUF_ELEMS);
            LocalTensor<WeightT> bl0(TPosition::B2, buf * BL0_BUF_BYTES, BlockCtx::BL0_BUF_ELEMS);

            WaitFlag<HardEvent::M_MTE1>(ev);
            loadAl0_(al1, al0, relKOff + kOff, curKAL0, state.load3dCtx);
            loadBl0Block_(bl0, bl1, bRelKOff + kOff, curKInner, n1Tile);
            if (tiling.hasBias) {
                if (!state.biasL1Waited) {
                    // The group's bias/scale L1 copy must complete before the first BT
                    // read (LoadBiasScaleL1Tool armed EVT_BIAS_DONE per group).
                    WaitFlag<HardEvent::MTE2_MTE1>(EVT_BIAS_DONE);
                    state.biasL1Waited = true;
                }
                if (isFirstRun && kl0Iter == 0) {
                    if (state.btUsed) {
                        // The bias table is shared by all N tiles; wait for the previous
                        // Mmad before overwriting it. LoadBiasToBTTool only syncs when
                        // nL0 < nBL1, which misses the nBL1-blocked N split (nBL1 blocks
                        // reload BT even when nL0 >= nBL1).
                        SetFlag<HardEvent::M_MTE1>(EVT_WP_BT_SYNC);
                        WaitFlag<HardEvent::M_MTE1>(EVT_WP_BT_SYNC);
                    }
                    loadBiasToBt_(tiling, state.l1, nOff, curN);
                    state.btUsed = true;
                }
            }
            SetFlag<HardEvent::MTE1_M>(ev);
            WaitFlag<HardEvent::MTE1_M>(ev);

            mmadParams.k = curKAL0;
            mmadParams.unitFlag = (isLastRun && kl0Iter + 1 == kl0Iters) ? UNIT_FLAG_ENABLE_WITH_FLIP :
                                                                           UNIT_FLAG_ENABLE_ONLY;
            Mmad(cl0, al0, bl0, mmadParams);
            mmadParams.cmatrixInitVal = false;
            mmadParams.cmatrixSource = false;
            SetFlag<HardEvent::M_MTE1>(ev);
            state.l0pp++;
        }
    }
};

} // namespace small_conv

#endif // WEIGHT_PARTLOAD_PROCESSOR_H
