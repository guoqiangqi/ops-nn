/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file chunk_loss_kernel.h
 * \brief ChunkLoss arch35 设备侧 Kernel 主实现
 *
 * Pass1：Cube 计算 Z=X W^T，Vector online LSE；Pass2：BuildDz 与 dH=dZ W（Cube 或 Vector float）。
 */
#ifndef CHUNKLOSS_KERNEL_ARCH35_H_
#define CHUNKLOSS_KERNEL_ARCH35_H_

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <cstdint>
#include "kernel_operator.h"
#include "chunk_loss_common_arch35.h"
#include "cube_op.h"
#include "vector_api/copy_z_dz.h"
#include "vector_api/vf_online_lse.h"
#include "vector_api/vf_build_dz.h"
#include "vector_api/vf_accum_dh.h"

namespace NsChunkLoss {

template <class Element, uint32_t TileM = kTileMDefault, bool kL0cToUb = false, bool kPairedPass2 = false>
class KernelChunkLoss {
public:
    static constexpr uint32_t kHalfM = TileM / 2;
    static constexpr bool kUseL0cToUb = kL0cToUb;
    // Direct L0C-to-UB uses two logit stages. GM staging can use all kStages.
    static constexpr uint32_t kPass1Q = kL0cToUb ? 2u : kStages;
    static constexpr uint32_t kUbLogitStageBytes = kHalfM * kTileN * static_cast<uint32_t>(sizeof(float));
    static constexpr uint32_t kUbLogitBytes = 2u * kUbLogitStageBytes;
    static constexpr bool kDzNz = false;
    // Pass2 H 分块；LoadDhTile 行跨度与 kTileH 一致。
    static constexpr uint32_t kTileHPass2 = kTileH;

    CHUNKLOSS_DEVICE bool UseBatchedDh(bool sharedDh, uint32_t hTiles) const
    {
        return sharedDh && hTiles >= 8u && TileM >= 128u;
    }

    CHUNKLOSS_DEVICE bool UseLocalPass2Pair(const Params& params, uint32_t nSplit, bool sharedDh) const
    {
        return kPairedPass2 && TileM == 128u && !kL0cToUb && sharedDh && nSplit == 7u && params.m == 512u &&
               params.h == 4096u && params.v == 65536u;
    }

    // Append a half tile to shards 4–7, taken from the last V256 tile of shards 0–3.
    CHUNKLOSS_DEVICE uint32_t LocalPairVEnd(uint32_t shard, uint32_t nTiles, uint32_t step) const
    {
        constexpr uint32_t longShards = 4u;
        return shard >= longShards && shard < 2u * longShards ? shard + 18u * step + 1u : nTiles;
    }

    CHUNKLOSS_DEVICE VTail LocalPairVWindow(uint32_t nt, uint32_t shard, uint32_t v) const
    {
        constexpr uint32_t longShards = 4u;
        const uint32_t nTiles = v / kTileN;
        if (nt >= nTiles) {
            // Synthetic tile indices refer to the upper halves transferred from shards 0–3.
            const uint32_t n0 = (nTiles - longShards + (shard - longShards)) * kTileN + kTileN / 2u;
            return {n0, kTileN / 2u, n0, kTileN / 2u, 0u};
        }
        auto vt = MakeVTail(nt, v);
        if (shard < longShards && nt >= nTiles - longShards) {
            vt.actualN = kTileN / 2u;
            vt.nCube = vt.actualN;
        }
        return vt;
    }

    // Each AIV publishes its own rows before MTE2 loads the complete dZ tile.
    CHUNKLOSS_DEVICE void WaitDzReady(uint32_t bank)
    {
        const uint16_t flag = FlagAivFree(bank);
        AscendC::CrossCoreWaitFlag<kSyncModeIntraBlock, PIPE_MTE2>(flag);
        AscendC::CrossCoreWaitFlag<kSyncModeIntraBlock, PIPE_MTE2>(flag + kFlagIdMax);
    }

    CHUNKLOSS_DEVICE void PublishDzReady(uint32_t bank)
    {
        AscendC::CrossCoreSetFlag<kSyncModeIntraBlock, PIPE_MTE3>(FlagAivFree(bank));
    }

    template <pipe_t pipe>
    CHUNKLOSS_DEVICE void ReleaseDz(uint32_t bank)
    {
        const uint16_t flag = FlagTemp(bank);
        AscendC::CrossCoreSetFlag<kSyncModeIntraBlock, pipe>(flag);
        AscendC::CrossCoreSetFlag<kSyncModeIntraBlock, pipe>(flag + kFlagIdMax);
    }

    template <pipe_t pipe = PIPE_S>
    CHUNKLOSS_DEVICE void WaitDzReleased(uint32_t bank)
    {
        AscendC::CrossCoreWaitFlag<kSyncModeIntraBlock, pipe>(FlagTemp(bank));
    }

    CHUNKLOSS_DEVICE KernelChunkLoss() {}

    template <int32_t CORE_TYPE = g_coreType>
    CHUNKLOSS_DEVICE void operator()(Params const& params);

    template <>
    CHUNKLOSS_DEVICE void operator()<AscendC::AIC>(Params const& params)
    {
        AscendC::TPipe pipe;
        CubeOp<Element, TileM, kL0cToUb, kPairedPass2> cube;
        const bool pairedL1 = UseLocalPass2Pair(params, params.nSplit, params.deterministic != 2u);
        cube.Init(&pipe, pairedL1);

        uint32_t nSplit = params.nSplit < 1u ? 1u : params.nSplit;
        // mode2：TempDh workspace；0/1：AtomicAdd+FIX。
        const uint32_t deterministic = params.deterministic;
        const bool pairedDh = kPairedPass2 && deterministic == kPairedDhMode;
        uint32_t mTiles = (params.m + TileM - 1) / TileM;
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint32_t nTiles = (params.v + kTileN - 1) / kTileN;
        uint32_t hTiles = (params.h + kTileHPass2 - 1) / kTileHPass2;
        const bool sharedDh = UseSharedDhAtomic(nSplit, params.h, deterministic, TileM);

        const bool useVecDh = NsChunkLoss::UseVecDh(params.m, params.v, nSplit);
        AscendC::GlobalTensor<Element> gmX, gmW, gmDz;
        AscendC::GlobalTensor<float> gmLogit, gmDhAcc, gmTempDh;
        constexpr uint32_t kElemBytes = static_cast<uint32_t>(sizeof(Element));
        gmX.SetGlobalBuffer((__gm__ Element*)params.hidden);
        gmW.SetGlobalBuffer((__gm__ Element*)params.weight);
        gmLogit.SetGlobalBuffer((__gm__ float*)params.workspace);
        gmDz.SetGlobalBuffer(
            (__gm__ Element*)(params.workspace + DzBytesOffset(params.aicNum, params.h, params.v, kElemBytes, TileM,
                                                               mTiles, nSplit, deterministic)));
        gmDhAcc.SetGlobalBuffer((__gm__ float*)(params.workspace + FloatBaseBytes(params.aicNum, kElemBytes, TileM)) +
                                DhAccOffsetFloats(params.aicNum));
        gmTempDh.SetGlobalBuffer((__gm__ float*)(params.workspace + FloatBaseBytes(params.aicNum, kElemBytes, TileM)) +
                                 TempDhOffsetFloats(params.aicNum, params.h, TileM, mTiles, nSplit, deterministic));

        // L0C→UB: VECCALC on same TPipe as SoftSync Resource.ubBuf (offset 0).
        // AIC/AIV 共用同一 UB 缓冲，不能拆独立 ubPipe。
        AscendC::TBuf<AscendC::TPosition::VECCALC> ubLogitBuf;
        AscendC::LocalTensor<float> ubLogit0;
        AscendC::LocalTensor<float> ubLogit1;
        if constexpr (kL0cToUb) {
            pipe.InitBuffer(ubLogitBuf, kUbSize);
            ubLogit0 = ubLogitBuf.GetWithOffset<float>(kHalfM * kTileN, 0);
            ubLogit1 = ubLogitBuf.GetWithOffset<float>(kHalfM * kTileN, kUbLogitStageBytes);
        }

        uint32_t core = AscendC::GetBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t nPairs = (mTiles >= 2u && (mTiles % 2u) == 0u) ? (mTiles / 2u) : 0u;
        // Pass1 dual-M scheduling is disabled. Its core mapping requires matching LSE reduction groups.
        const bool dualMMode = false;
        const bool pairMode = dualMMode && (!kL0cToUb) && (TileM >= 128u) && (nPairs > 0u) &&
                              (nSplit * nPairs == blockNum) && (hTiles >= 16u);
        uint32_t mtBegin = 0;
        uint32_t mtEnd = mTiles;
        uint32_t mtStep = 1;
        uint32_t ni = 0;
        uint32_t pair = 0;
        if (nSplit > 1u) {
            if (pairMode && dualMMode) {
                if (core >= nPairs * nSplit) {
                    if (sharedDh && !useVecDh) {
                        for (uint32_t mt = 0; mt < (pairMode ? 2u : 1u); ++mt) {
                            AscendC::SyncAll<false>();
                        }
                    }
                    cube.Fini();
                    return;
                }
                pair = core % nPairs;
                ni = core / nPairs;
                mtBegin = pair * 2u;
                mtEnd = mtBegin + 2u;
                mtStep = 1u; // sequential M in pair (Pass2); Pass1 DualM covers both
            } else {
                if (core >= mTiles * nSplit) {
                    if (sharedDh && !useVecDh) {
                        for (uint32_t mt = 0; mt < (pairMode ? 2u : 1u); ++mt) {
                            AscendC::SyncAll<false>();
                        }
                    }
                    cube.Fini();
                    return;
                }
                mtBegin = core % mTiles;
                mtEnd = mTiles;
                mtStep = mTiles;
                ni = core / mTiles;
            }
        } else {
            mtBegin = core;
            mtEnd = mTiles;
            mtStep = blockNum;
            ni = 0;
        }
        // Fat-H: contiguous N for W L2; else stride-nSplit. Same range on AIV.
        uint32_t ntBegin = 0;
        uint32_t ntEnd = nTiles;
        uint32_t ntStep = 1;
        NsChunkLoss::NSplitRange(ni, nSplit < 1u ? 1u : nSplit, nTiles, hTiles, ntBegin, ntEnd, ntStep);

        if (dualMMode) {
            uint32_t m0b = mtBegin * TileM;
            uint32_t actualM0 = m0b + TileM <= params.m ? TileM : params.m - m0b;
            uint32_t m1b = (mtBegin + 1u) * TileM;
            uint32_t actualM1 = m1b + TileM <= params.m ? TileM : params.m - m1b;
            AscendC::GlobalTensor<Element> gmX0 = gmX[static_cast<uint64_t>(m0b) * params.h];
            AscendC::GlobalTensor<Element> gmX1 = gmX[static_cast<uint64_t>(m1b) * params.h];
            uint32_t tileIter = 0;
            uint32_t ntCur = ntBegin;
            uint32_t viIdx = 0u;
            uint32_t nVtCur = 0u;
            VTail vtsCur[2];
            while (true) {
                while (viIdx >= nVtCur) {
                    if (ntCur >= ntEnd)
                        break;
                    nVtCur = CollectVTails(ntCur, params.v, vtsCur);
                    viIdx = 0u;
                    ntCur += ntStep;
                }
                if (viIdx >= nVtCur)
                    break;
                VTail vt = vtsCur[viIdx++];
                uint32_t stage = tileIter % kPass1Q;
                uint64_t slot0 = (static_cast<uint64_t>(core) * kStages + stage) * TileM * kTileN;
                uint64_t slot1 = (static_cast<uint64_t>(core) * kStages + stage + 1u) * TileM * kTileN;
                if (tileIter >= kPass1Q) {
                    AscendC::CrossCoreWaitFlag<2>(FlagAivFree(stage));
                }
                if (vt.padLeft == 0u) {
                    cube.MatmulZWDualMCompute(gmX0, gmX1, gmW, gmLogit[slot0], actualM0, actualM1, vt.nCube, params.h,
                                              vt.n0Cube);
                } else {
                    cube.MatmulZW(gmX0, gmW, gmLogit[slot0], actualM0, vt.nCube, params.h, vt.n0Cube, vt.n0Cube,
                                  vt.nCube, true, false);
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagAicDone);
                    ++tileIter;
                    stage = tileIter % kPass1Q;
                    slot1 = (static_cast<uint64_t>(core) * kStages + stage) * TileM * kTileN;
                    if (tileIter >= kPass1Q) {
                        AscendC::CrossCoreWaitFlag<2>(FlagAivFree(stage));
                    }
                    cube.MatmulZW(gmX1, gmW, gmLogit[slot1], actualM1, vt.nCube, params.h, vt.n0Cube, vt.n0Cube,
                                  vt.nCube, true, false);
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagAicDone);
                    ++tileIter;
                    continue;
                }
                ++tileIter;
                if (tileIter >= kPass1Q) {
                    AscendC::CrossCoreWaitFlag<2>(FlagAivFree(stage + 1u));
                }
                cube.FixpipeZW(gmLogit[slot1], 1u, actualM1, vt.nCube);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagAicDone);
                ++tileIter;
            }
            uint32_t pending = tileIter < kPass1Q ? tileIter : kPass1Q;
            for (uint32_t i = 0; i < pending; ++i) {
                uint32_t stage = (tileIter - pending + i) % kPass1Q;
                AscendC::CrossCoreWaitFlag<2>(FlagAivFree(stage));
            }
            cube.ResetForPass2();
            cube.SetPass2Fence(false);
        }

        for (uint32_t mt = mtBegin; mt < mtEnd; mt += mtStep) {
            uint32_t m0 = mt * TileM;
            uint32_t actualM = m0 + TileM <= params.m ? TileM : params.m - m0;
            // sharedDh: one stripe per m-tile; else per-core private (ordered merge).
            uint64_t dhBase = DhAccBaseFloats(sharedDh ? mt : core, TileM, params.h);
            AscendC::GlobalTensor<Element> gmXRow = gmX[static_cast<uint64_t>(m0) * params.h];

            uint32_t tileIter = 0;
            // Streamed Dual + kPass1Q=4.
            const bool pass1Dual = (!dualMMode) && (!kL0cToUb) && (hTiles >= 16u) && (TileM >= 128u);
            bool needFreshLoad = true; // DualCompute does not leave hasNext prefetch
            if (!dualMMode) {
                uint32_t ntCur = ntBegin;
                uint32_t viIdx = 0u;
                uint32_t nVtCur = 0u;
                VTail vtsCur[2];
                while (true) {
                    while (viIdx >= nVtCur) {
                        if (ntCur >= ntEnd) {
                            break;
                        }
                        nVtCur = CollectVTails(ntCur, params.v, vtsCur);
                        viIdx = 0u;
                        ntCur += ntStep;
                    }
                    if (viIdx >= nVtCur) {
                        break;
                    }
                    VTail vt = vtsCur[viIdx];
                    uint32_t stage = tileIter % kPass1Q;
                    uint32_t peekNt = ntCur;
                    uint32_t peekVi = viIdx + 1u;
                    uint32_t peekNVt = nVtCur;
                    VTail peekVts[2] = {vtsCur[0], vtsCur[1]};
                    bool hasNext = false;
                    VTail vtNext = vt;
                    while (peekVi >= peekNVt) {
                        if (peekNt >= ntEnd) {
                            break;
                        }
                        peekNVt = CollectVTails(peekNt, params.v, peekVts);
                        peekVi = 0u;
                        peekNt += ntStep;
                    }
                    if (peekVi < peekNVt) {
                        hasNext = true;
                        vtNext = peekVts[peekVi];
                    }
                    // Dual only on even stage so slot pair fits in kPass1Q.
                    const bool doDual = pass1Dual && ((stage & 1u) == 0u) && (stage + 1u < kPass1Q) && hasNext &&
                                        (vt.padLeft == 0u) && (vtNext.padLeft == 0u);
                    if (doDual) {
                        uint64_t slot0 = (static_cast<uint64_t>(core) * kStages + stage) * TileM * kTileN;
                        uint64_t slot1 = (static_cast<uint64_t>(core) * kStages + stage + 1u) * TileM * kTileN;
                        if (tileIter >= kPass1Q) {
                            AscendC::CrossCoreWaitFlag<2>(FlagAivFree(stage));
                        }
                        // Streams Fixpipe+Done for N0 internally; N1 remains in L0C[1].
                        cube.MatmulZWDualCompute(gmXRow, gmW, gmLogit[slot0], actualM, vt.nCube, vtNext.nCube, params.h,
                                                 vt.n0Cube, vtNext.n0Cube);
                        ++tileIter;
                        if (tileIter >= kPass1Q) {
                            AscendC::CrossCoreWaitFlag<2>(FlagAivFree(stage + 1u));
                        }
                        cube.FixpipeZW(gmLogit[slot1], 1u, actualM, vtNext.nCube);
                        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagAicDone);
                        ++tileIter;
                        needFreshLoad = true;
                        ++viIdx;
                        while (viIdx >= nVtCur) {
                            if (ntCur >= ntEnd) {
                                break;
                            }
                            nVtCur = CollectVTails(ntCur, params.v, vtsCur);
                            viIdx = 0u;
                            ntCur += ntStep;
                        }
                        if (viIdx < nVtCur) {
                            ++viIdx;
                        }
                        continue;
                    }
                    if (tileIter >= kPass1Q) {
                        uint16_t freeFlag = FlagAivFree(stage);
                        if constexpr (kL0cToUb) {
                            AscendC::CrossCoreWaitFlag<kSyncModeIntraBlock, PIPE_FIX>(freeFlag);
                            AscendC::CrossCoreWaitFlag<kSyncModeIntraBlock, PIPE_FIX>(freeFlag + kFlagIdMax);
                        } else {
                            AscendC::CrossCoreWaitFlag<2>(freeFlag);
                        }
                    }
                    uint64_t slot = (static_cast<uint64_t>(core) * kStages + stage) * TileM * kTileN;
                    if constexpr (kL0cToUb) {
                        cube.SetUbDst(stage == 0 ? ubLogit0 : ubLogit1, kTileN);
                    }
                    const bool isFirst = needFreshLoad || (tileIter == 0u);
                    cube.MatmulZW(gmXRow, gmW, gmLogit[slot], actualM, vt.nCube, params.h, vt.n0Cube, vtNext.n0Cube,
                                  vtNext.nCube, isFirst, hasNext);
                    needFreshLoad = false;
                    if constexpr (kL0cToUb) {
                        AscendC::CrossCoreSetFlag<kSyncModeIntraBlock, PIPE_FIX>(kFlagAicDone);
                        AscendC::CrossCoreSetFlag<kSyncModeIntraBlock, PIPE_FIX>(kFlagAicDone + kFlagIdMax);
                    } else {
                        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagAicDone);
                    }
                    ++tileIter;
                    ++viIdx;
                }
            }
            // This disabled path would issue a W prefetch before the Pass1 logit ring drains.
            constexpr bool kExperimentPrefetchFirstW = false;
            if (kExperimentPrefetchFirstW && !kL0cToUb && !dualMMode && TileM == 128u && params.m == 512u &&
                params.h == 4096u && params.v == 65536u && nSplit == 7u && ntBegin < ntEnd && sharedDh) {
                VTail firstTiles[2];
                if (CollectVTails(ntBegin, params.v, firstTiles) != 0u) {
                    const VTail& first = firstTiles[0];
                    cube.PrefetchDhB(gmW, first.nCube, kTileHPass2, first.n0Cube, 0u, params.h);
                }
            }
            uint32_t pending = tileIter < kPass1Q ? tileIter : kPass1Q;
            for (uint32_t i = 0; i < pending; ++i) {
                uint32_t stage = (tileIter - pending + i) % kPass1Q;
                uint16_t freeFlag = FlagAivFree(stage);
                if constexpr (kL0cToUb) {
                    AscendC::CrossCoreWaitFlag<kSyncModeIntraBlock, PIPE_FIX>(freeFlag);
                    AscendC::CrossCoreWaitFlag<kSyncModeIntraBlock, PIPE_FIX>(freeFlag + kFlagIdMax);
                } else {
                    AscendC::CrossCoreWaitFlag<2>(freeFlag);
                }
            }
            if constexpr (kL0cToUb) {
                cube.ResetForPass2();
            }
            // Fence L0C bank reuse for shorter H schedules. Longer schedules allow FIX to overlap MMAD.
            cube.SetPass2Fence(hTiles < 16u || (pairedDh && pairedL1));
            if (dualMMode && mt > mtBegin) {
                cube.ResetForPass2();
                cube.SetPass2Fence(false);
            }
            // Vector float dH 时跳过 Cube Pass2（无需 AIC↔AIV Pass2 握手）。
            if (!useVecDh) {
                if (sharedDh || (pairedDh && pairedL1)) {
                    // All AIV H shards must finish zeroing dH before any AIC adds to it.
                    AscendC::SyncAll<false>();
                }
                // Pass2 reuses the L0C banks previously written by Pass1.
                AscendC::PipeBarrier<PIPE_M>();
                uint64_t dzCore = static_cast<uint64_t>(core) * kDzBanks * TileM * kTileN;
                uint64_t tempBase = static_cast<uint64_t>(core) * TileM * params.h;
                tileIter = 0;
                // Batch V windows for shared dH when the L0C tile is large enough.
                // The two-window schedule leaves two GM dZ banks available to AIV.
                const bool nBatchDh = UseBatchedDh(sharedDh || pairedDh, hTiles);
                constexpr uint32_t kNBatchMax = 2u;
                if (nBatchDh) {
                    const bool localPair = UseLocalPass2Pair(params, nSplit, sharedDh || pairedDh);
                    AscendC::GlobalTensor<Element> gmPass2Dz = gmDz;
                    const uint32_t pass2Rows = localPair ? 2u * TileM : actualM;
                    const uint32_t pass2VBegin = ntBegin + (localPair ? (mt & 1u) * ntStep : 0u);
                    const uint32_t pass2VStep = localPair ? 2u * ntStep : ntStep;
                    const uint32_t pass2VEnd = localPair ? LocalPairVEnd(pass2VBegin, ntEnd, pass2VStep) : ntEnd;
                    const uint32_t pass2HStep = localPair ? kTileHPass2 / 2u : kTileHPass2;
                    const uint32_t pass2HTiles = localPair ? 2u * hTiles : hTiles;
                    // Stagger the initial H tile by V shard while keeping the same H order for both M pairs.
                    const uint32_t firstH = localPair ? (pass2VBegin * 5u) % pass2HTiles : 0u;
                    const bool packedPair = localPair && pairedDh;
                    const uint32_t pairedStripe = pairedDh ? 2u * core : (mt & ~1u);
                    const uint64_t pass2DhBase = localPair ? DhAccBaseFloats(pairedStripe, TileM, params.h) : dhBase;
                    // The paired path reuses the retired FP32 logit ring for Element-typed M256 dZ tiles.
                    const uint32_t dzSlots = pairedDh ? kPairedDzWindows : kStages;
                    const uint64_t pass2DzBase = localPair ?
                                                     static_cast<uint64_t>(core) * dzSlots * pass2Rows * kTileN :
                                                     dzCore;
                    if constexpr (TileM == 128u && !kL0cToUb) {
                        if (localPair) {
                            if (!pairedDh) {
                                gmPass2Dz.SetGlobalBuffer((__gm__ Element*)params.workspace);
                            }
                            cube.BindPairedDhL1();
                            if (packedPair) {
                                cube.SetPairedDzNz();
                            }
                        }
                    }
                    const uint32_t fullTiles = localPair ? CeilDivU(pass2VEnd - pass2VBegin, pass2VStep) : 0u;
                    if (sharedDh) {
                        AscendC::SetAtomicAdd<float>();
                    }
                    uint32_t ntCur = pass2VBegin;
                    uint32_t viIdx = 0u;
                    uint32_t nVtCur = 0u;
                    VTail vtsCur[2];
                    if (packedPair) {
                        // Reuse two L0C accumulators until all windows of the private shard are consumed.
                        const uint32_t firstPairH = firstH & ~1u;
                        for (uint32_t ht = 0; ht < pass2HTiles; ht += 2u) {
                            const uint32_t realH = (ht + firstPairH) % pass2HTiles;
                            uint32_t index = 0u;
                            for (uint32_t nt = pass2VBegin; nt < pass2VEnd; nt += pass2VStep, ++index) {
                                if (ht == 0u && index == 0u) {
                                    WaitDzReady(index % kDzBanks);
                                }
                                const auto vt = LocalPairVWindow(nt, pass2VBegin, params.v);
                                const uint64_t dz = pass2DzBase + static_cast<uint64_t>(index) * pass2Rows * kTileN;
                                const bool firstV = index == 0u;
                                const bool lastV = index + 1u == fullTiles;
                                // The first full dZ tile stays resident across all H groups.
                                const bool residentDz = firstV && vt.nCube == kTileN;
                                const uint32_t slot = residentDz ? 2u : (index & 1u);
                                for (uint32_t cBank = 0u; cBank < 2u; ++cBank) {
                                    const uint32_t h0 = (realH + cBank) * pass2HStep;
                                    const uint64_t out = pass2DhBase + static_cast<uint64_t>(h0) * pass2Rows;
                                    cube.SelectPass2Accumulator(cBank);
                                    cube.MatmulDHOnce(gmPass2Dz[dz], gmW, gmDhAcc[out], pass2Rows, vt.nCube, pass2HStep,
                                                      h0, vt.n0Cube, params.h, firstV, lastV,
                                                      cBank == 0u && (!residentDz || ht == 0u), cBank == 0u, pass2HStep,
                                                      h0 + pass2HStep, 0u, slot, 0u, 0u, pass2HStep);
                                    if (cBank == 0u && !lastV) {
                                        if (ht == 0u) {
                                            WaitDzReady((index + 1u) % kDzBanks);
                                        }
                                        const auto next = LocalPairVWindow(nt + pass2VStep, pass2VBegin, params.v);
                                        cube.PrefetchDhA(gmPass2Dz[dz + static_cast<uint64_t>(pass2Rows) * kTileN],
                                                         pass2Rows, next.nCube, (index + 1u) & 1u);
                                    }
                                }
                                if (!lastV) {
                                    const auto next = LocalPairVWindow(nt + pass2VStep, pass2VBegin, params.v);
                                    cube.PrefetchDhB(gmW, next.nCube, pass2HStep, next.n0Cube, realH * pass2HStep,
                                                     params.h);
                                }
                            }
                        }
                        cube.ReleaseDhA();
                    } else {
                        while (true) {
                            VTail batchVt[kDzBanks];
                            uint32_t batchBank[kDzBanks];
                            uint64_t batchDz[kDzBanks];
                            uint32_t batch = 0u;
                            // Start 19-window shards with one dZ window, then use six batches of three.
                            // The first batch can run as soon as AIV publishes its first window.
                            const bool firstSingle = localPair && tileIter == 0u && fullTiles == 19u;
                            const uint32_t batchCap = localPair ? (firstSingle ? 1u : 3u) :
                                                                  ((kNBatchMax < kDzBanks) ? kNBatchMax : kDzBanks);
                            for (; batch < batchCap; ++batch) {
                                while (viIdx >= nVtCur) {
                                    if (ntCur >= pass2VEnd) {
                                        break;
                                    }
                                    if (localPair) {
                                        vtsCur[0] = LocalPairVWindow(ntCur, pass2VBegin, params.v);
                                        nVtCur = 1u;
                                    } else {
                                        nVtCur = CollectVTails(ntCur, params.v, vtsCur);
                                    }
                                    viIdx = 0u;
                                    ntCur += pass2VStep;
                                }
                                if (viIdx >= nVtCur) {
                                    break;
                                }
                                batchVt[batch] = vtsCur[viIdx++];
                                uint32_t bank = tileIter % kDzBanks;
                                batchBank[batch] = bank;
                                batchDz[batch] = pass2DzBase + static_cast<uint64_t>(bank) * pass2Rows * kTileN;
                                ++tileIter;
                            }
                            if (batch == 0u) {
                                break;
                            }
                            // The first W tile can be loaded while the Cube waits for dZ.
                            if (localPair && tileIter == batch) {
                                cube.PrefetchDhB(gmW, batchVt[0].nCube, pass2HStep, batchVt[0].n0Cube,
                                                 firstH * pass2HStep, params.h);
                            }
                            WaitDzReady(batchBank[0]);
                            // A batch of up to three dZ windows fits in L1A and can be reused across all H tiles.
                            const bool multiA = (batch <= 3u);
                            for (uint32_t ht = 0; ht < pass2HTiles; ++ht) {
                                const uint32_t hIndex = ht + firstH;
                                const uint32_t realH = hIndex < pass2HTiles ? hIndex : hIndex - pass2HTiles;
                                uint32_t h0 = realH * pass2HStep;
                                uint32_t actualH = h0 + pass2HStep <= params.h ? pass2HStep : params.h - h0;
                                const bool hasNextH = (ht + 1u < pass2HTiles);
                                uint32_t h0Next = 0u;
                                uint32_t actualHNext = 0u;
                                if (hasNextH) {
                                    const uint32_t nextH = realH + 1u;
                                    h0Next = nextH < pass2HTiles ? nextH * pass2HStep : 0u;
                                    actualHNext = h0Next + pass2HStep <= params.h ? pass2HStep : params.h - h0Next;
                                }
                                for (uint32_t b = 0; b < batch; ++b) {
                                    // The first H tile loads each remaining dZ window after its AIV signal.
                                    if (ht == 0u && b > 0u) {
                                        WaitDzReady(batchBank[b]);
                                    }
                                    const bool initC = (b == 0u);
                                    const bool doFix = (b + 1u >= batch);
                                    const bool prefH = (!multiA) && doFix && hasNextH;
                                    const bool loadA = multiA ? (ht == 0u) : true;
                                    const uint32_t aSlot = multiA ? b : 0u;
                                    cube.MatmulDHOnce(gmPass2Dz[batchDz[b]], gmW, gmDhAcc[pass2DhBase + h0], pass2Rows,
                                                      batchVt[b].nCube, actualH, h0, batchVt[b].n0Cube, params.h, initC,
                                                      doFix, loadA, prefH, actualHNext, h0Next, 0u, aSlot);
                                }
                                if (multiA && hasNextH) {
                                    cube.PrefetchDhB(gmW, batchVt[0].nCube, actualHNext, batchVt[0].n0Cube, h0Next,
                                                     params.h);
                                }
                                if (multiA && ht == 0u) {
                                    // The first H tile loads dZ into L1. Later H tiles reuse those copies.
                                    for (uint32_t b = 0; b < batch; ++b) {
                                        ReleaseDz<PIPE_MTE2>(batchBank[b]);
                                    }
                                }
                            }
                            if (!multiA) {
                                for (uint32_t b = 0; b < batch; ++b) {
                                    ReleaseDz<PIPE_MTE2>(batchBank[b]);
                                }
                            }
                            cube.ReleaseDhA();
                            // Prefetch the first W tile of the next batch while AIV prepares its dZ.
                            if (multiA && pass2HTiles >= 8u) {
                                uint32_t peekNt = ntCur;
                                uint32_t peekVi = viIdx;
                                uint32_t peekNVt = nVtCur;
                                VTail peekVts[2] = {vtsCur[0], vtsCur[1]};
                                while (peekVi >= peekNVt) {
                                    if (peekNt >= pass2VEnd) {
                                        break;
                                    }
                                    if (localPair) {
                                        peekVts[0] = LocalPairVWindow(peekNt, pass2VBegin, params.v);
                                        peekNVt = 1u;
                                    } else {
                                        peekNVt = CollectVTails(peekNt, params.v, peekVts);
                                    }
                                    peekVi = 0u;
                                    peekNt += pass2VStep;
                                }
                                if (peekVi < peekNVt) {
                                    VTail nxt = peekVts[peekVi];
                                    uint32_t hFirst = (params.h < pass2HStep) ? params.h : pass2HStep;
                                    cube.PrefetchDhB(gmW, nxt.nCube, hFirst, nxt.n0Cube, firstH * pass2HStep, params.h);
                                }
                            }
                        }
                    }
                    if (localPair) {
                        cube.EndPairedDhL1();
                    }
                    AscendC::SetAtomicNone();
                    // AIV can reuse dZ banks before FIX finishes the last H tile.
                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagDhDone);
                } else {
                    // sharedDh: keep AtomicAdd on for whole Pass2 (siblings share one stripe).
                    if (sharedDh) {
                        AscendC::SetAtomicAdd<float>();
                    }
                    // Walk the V windows in order so the next W tile can be prefetched across a tail.
                    uint32_t ntCur = ntBegin;
                    uint32_t viIdx = 0u;
                    uint32_t nVtCur = 0u;
                    VTail vtsCur[2];
                    while (true) {
                        while (viIdx >= nVtCur) {
                            if (ntCur >= ntEnd) {
                                break;
                            }
                            nVtCur = CollectVTails(ntCur, params.v, vtsCur);
                            viIdx = 0u;
                            ntCur += ntStep;
                        }
                        if (viIdx >= nVtCur) {
                            break;
                        }
                        VTail vt = vtsCur[viIdx++];
                        uint32_t bank = tileIter % kDzBanks;
                        uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * TileM * kTileN;
                        WaitDzReady(bank);
                        // mode2：TempDh RMW（非 shared）；shared/非首 tile：AtomicAdd（FIX→M）。
                        bool needAccum = (tileIter > 0u);
                        bool useTempDh = (deterministic == 2u) && !sharedDh;
                        bool useAtomic = !sharedDh && needAccum && !useTempDh;
                        bool writeTemp = needAccum && useTempDh;
                        if (useAtomic) {
                            AscendC::SetAtomicAdd<float>();
                        }
                        // Peek next N for W prefetch (after early Temp / ReleaseDhA).
                        uint32_t peekNt = ntCur;
                        uint32_t peekVi = viIdx;
                        uint32_t peekNVt = nVtCur;
                        VTail peekVts[2] = {vtsCur[0], vtsCur[1]};
                        bool hasNextN = false;
                        VTail nextVt{};
                        while (peekVi >= peekNVt) {
                            if (peekNt >= ntEnd) {
                                break;
                            }
                            peekNVt = CollectVTails(peekNt, params.v, peekVts);
                            peekVi = 0u;
                            peekNt += ntStep;
                        }
                        if (peekVi < peekNVt) {
                            hasNextN = true;
                            nextVt = peekVts[peekVi];
                        }
                        for (uint32_t ht = 0; ht < hTiles; ++ht) {
                            uint32_t h0 = ht * kTileHPass2;
                            uint32_t actualH = h0 + kTileHPass2 <= params.h ? kTileHPass2 : params.h - h0;
                            const bool loadA = (ht == 0u);
                            const bool hasNextH = (ht + 1u < hTiles);
                            uint32_t h0Next = 0u;
                            uint32_t actualHNext = 0u;
                            if (hasNextH) {
                                h0Next = (ht + 1u) * kTileHPass2;
                                actualHNext = h0Next + kTileHPass2 <= params.h ? kTileHPass2 : params.h - h0Next;
                            }
                            if (writeTemp) {
                                cube.MatmulDH(gmDz[dzSlot], gmW, gmTempDh[tempBase + h0], actualM, vt.nCube, actualH,
                                              h0, vt.n0Cube, params.h, loadA, hasNextH, actualHNext, h0Next);
                            } else {
                                cube.MatmulDH(gmDz[dzSlot], gmW, gmDhAcc[dhBase + h0], actualM, vt.nCube, actualH, h0,
                                              vt.n0Cube, params.h, loadA, hasNextH, actualHNext, h0Next);
                            }
                        }
                        ReleaseDz<PIPE_FIX>(bank);
                        if (useAtomic) {
                            AscendC::SetAtomicNone();
                        }
                        cube.ReleaseDhA();
                        // Prefetch next-N first-H W so MTE2 overlaps AIV BuildDz (not before Wait).
                        if (hasNextN && hTiles > 0u) {
                            uint32_t hFirst = (params.h < kTileHPass2) ? params.h : kTileHPass2;
                            cube.PrefetchDhB(gmW, nextVt.nCube, hFirst, nextVt.n0Cube, 0u, params.h);
                        }
                        ++tileIter;
                    }
                    if (sharedDh) {
                        AscendC::SetAtomicNone();
                    }
                }
            }
        }
        cube.Fini();
    }

    template <>
    CHUNKLOSS_DEVICE void operator()<AscendC::AIV>(Params const& params)
    {
        uint32_t sub = AscendC::GetSubBlockIdx();
        uint32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();

        // CE workspace 从 Resource.ubBuf 划分，与 AIC L0C→UB Fixpipe 偏移一致。
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
        pipe.InitBuffer(ubBuf, kUbSize);
        // Pass2 RMW/cast reuses logits/dzUb; size to max(N, H tile).
        constexpr uint32_t kTileWide = kTileHPass2 > kTileN ? kTileHPass2 : kTileN;
        constexpr uint32_t kLogitRegion = kUseL0cToUb ? kUbLogitBytes :
                                                        (kHalfM * kTileWide * static_cast<uint32_t>(sizeof(float)));
        constexpr uint32_t kOffMax = kLogitRegion;
        constexpr uint32_t kMaxBytes = (kHalfM * kTileN / kDataPerRepeat) * 2u * sizeof(float);
        constexpr uint32_t kOffSum = kOffMax + kMaxBytes;
        constexpr uint32_t kOffBrcb = kOffSum + kMaxBytes;
        // BuildDz 融合 VF：max / scale 各一块 Brcb。
        constexpr uint32_t kBrcbOneBytes = kHalfM * 8u * sizeof(float);
        constexpr uint32_t kBrcbBytes = kBrcbOneBytes * 2u;
        constexpr uint32_t kOffPreMax = kOffBrcb + kBrcbBytes;
        constexpr uint32_t kOffPreSum = kOffPreMax + kHalfM * sizeof(float);
        // DualM: second M-tile LSE (pair-mode interleaved Pass1).
        constexpr uint32_t kOffPreMax1 = kOffPreSum + kHalfM * sizeof(float);
        constexpr uint32_t kOffPreSum1 = kOffPreMax1 + kHalfM * sizeof(float);
        constexpr uint32_t kOffKeep = kOffPreSum1 + kHalfM * sizeof(float);
        constexpr uint32_t kOffScratch = kOffKeep + kHalfM * sizeof(float);
        constexpr uint32_t kOffDz = kOffScratch + 32u * sizeof(float);
        constexpr uint32_t kDzBytes = kHalfM * kTileWide * static_cast<uint32_t>(sizeof(Element));
        // Cube Pass2 dzUb ping-pong: two slots. TempDh must not alias either slot —
        // MTE3 store of dZ overlaps MTE2 LoadDhTile into dhTmp in the same tile.
        constexpr uint32_t kOffDz1 = kOffDz + kDzBytes;
        constexpr uint32_t kOffDhTmp = kOffDz1 + kDzBytes;
        // AtomicAdd path skips dhTmp; TempDh RMW needs a float H-tile.
        constexpr uint32_t kDhTmpBytes = kUseL0cToUb ? 0u :
                                                       (kHalfM * kTileHPass2 * static_cast<uint32_t>(sizeof(float)));
        constexpr uint32_t kOffPeerBrcb = kOffDhTmp + kDhTmpBytes;
        constexpr uint32_t kUbTail = kDzBytes * 2u + kDhTmpBytes + kBrcbBytes;
        static_assert(kOffDz + kUbTail <= kUbSize, "AIV ub map OOB");

        AscendC::LocalTensor<float> logits = ubBuf.GetWithOffset<float>(kHalfM * kTileWide, 0);
        auto maxTensor = ubBuf.GetWithOffset<float>(kMaxBytes / sizeof(float), kOffMax);
        auto sumTensor = ubBuf.GetWithOffset<float>(kMaxBytes / sizeof(float), kOffSum);
        auto brcbMax = ubBuf.GetWithOffset<float>(kBrcbOneBytes / sizeof(float), kOffBrcb);
        auto brcbScale = ubBuf.GetWithOffset<float>(kBrcbOneBytes / sizeof(float), kOffBrcb + kBrcbOneBytes);
        auto peerBrcbMax = ubBuf.GetWithOffset<float>(kBrcbOneBytes / sizeof(float), kOffPeerBrcb);
        auto peerBrcbScale = ubBuf.GetWithOffset<float>(kBrcbOneBytes / sizeof(float), kOffPeerBrcb + kBrcbOneBytes);
        auto preMax = ubBuf.GetWithOffset<float>(kHalfM, kOffPreMax);
        auto preSum = ubBuf.GetWithOffset<float>(kHalfM, kOffPreSum);
        auto preMax1 = ubBuf.GetWithOffset<float>(kHalfM, kOffPreMax1);
        auto preSum1 = ubBuf.GetWithOffset<float>(kHalfM, kOffPreSum1);
        auto keepMax = ubBuf.GetWithOffset<float>(kHalfM, kOffKeep);
        auto scratch = ubBuf.GetWithOffset<float>(32, kOffScratch);
        auto dzUb = ubBuf.GetWithOffset<Element>(kHalfM * kTileWide, kOffDz);
        auto dzUb1 = ubBuf.GetWithOffset<Element>(kHalfM * kTileWide, kOffDz1);
        auto dhTmp = kUseL0cToUb ? ubBuf.GetWithOffset<float>(1, 0) :
                                   ubBuf.GetWithOffset<float>(kHalfM * kTileHPass2, kOffDhTmp);

        AscendC::GlobalTensor<float> gmLogit;
        AscendC::GlobalTensor<float> gmZf;
        AscendC::GlobalTensor<Element> gmZe;
        AscendC::GlobalTensor<Element> gmDz;
        AscendC::GlobalTensor<float> gmDhAcc;
        AscendC::GlobalTensor<float> gmState;
        AscendC::GlobalTensor<int64_t> gmLabel;
        AscendC::GlobalTensor<float> gmPartial;
        AscendC::GlobalTensor<float> gmLoss;
        AscendC::GlobalTensor<float> gmMaxOut;
        AscendC::GlobalTensor<float> gmSumOut;
        AscendC::GlobalTensor<Element> gmDH;
        AscendC::GlobalTensor<Element> gmW;
        constexpr uint32_t kElemBytes = static_cast<uint32_t>(sizeof(Element));
        uint32_t nSplit = params.nSplit < 1u ? 1u : params.nSplit;
        const uint32_t deterministic = params.deterministic;
        const bool pairedDh = kPairedPass2 && deterministic == kPairedDhMode;
        uint32_t mTiles = (params.m + TileM - 1) / TileM;
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint64_t floatBase = FloatBaseBytes(params.aicNum, kElemBytes, TileM);
        gmLogit.SetGlobalBuffer((__gm__ float*)params.workspace);
        const bool useElemZ = NsChunkLoss::UseElemZFull(params.v);
        uint64_t zOff = ZFullBytesOffset(params.aicNum, params.h, kElemBytes, TileM, mTiles, nSplit, deterministic);
        if (useElemZ) {
            gmZe.SetGlobalBuffer((__gm__ Element*)(params.workspace + zOff));
        } else {
            gmZf.SetGlobalBuffer((__gm__ float*)(params.workspace + zOff));
        }
        gmDz.SetGlobalBuffer(
            (__gm__ Element*)(params.workspace + DzBytesOffset(params.aicNum, params.h, params.v, kElemBytes, TileM,
                                                               mTiles, nSplit, deterministic)));
        gmDhAcc.SetGlobalBuffer((__gm__ float*)(params.workspace + floatBase) + DhAccOffsetFloats(params.aicNum));
        AscendC::GlobalTensor<float> gmTempDh;
        gmTempDh.SetGlobalBuffer((__gm__ float*)(params.workspace + floatBase) +
                                 TempDhOffsetFloats(params.aicNum, params.h, TileM, mTiles, nSplit, deterministic));
        gmLabel.SetGlobalBuffer((__gm__ int64_t*)params.labels);
        gmPartial.SetGlobalBuffer((__gm__ float*)(params.workspace + floatBase) +
                                  PartialOffsetFloats(params.aicNum, params.h, TileM, mTiles, nSplit, deterministic));
        gmState.SetGlobalBuffer(
            (__gm__ float*)(params.workspace + floatBase) +
            StatePartialOffsetFloats(params.aicNum, params.h, TileM, mTiles, nSplit, deterministic));
        gmLoss.SetGlobalBuffer((__gm__ float*)params.loss);
        gmMaxOut.SetGlobalBuffer((__gm__ float*)params.maxOut);
        gmSumOut.SetGlobalBuffer((__gm__ float*)params.sumOut);
        gmDH.SetGlobalBuffer((__gm__ Element*)params.dH);
        gmW.SetGlobalBuffer((__gm__ Element*)params.weight);

        uint32_t nTiles = (params.v + kTileN - 1) / kTileN;
        uint32_t hTiles = (params.h + kTileHPass2 - 1) / kTileHPass2;
        const bool sharedDh = UseSharedDhAtomic(nSplit, params.h, deterministic, TileM);
        const bool useVecDh = NsChunkLoss::UseVecDh(params.m, params.v, nSplit);
        float alphaScale = params.alpha; // scale factor: loss/dZ *= alpha
        // Vec: unscaled dZ (+one-hot). Cube: dZ=S*(softmax-oh) with S=min(V,65504) so -S fits half.
        float dzScale = 1.0f;
        if (!useVecDh) {
            constexpr float kFp16Max = 65504.0f;
            float vScale = static_cast<float>(params.v);
            dzScale = (vScale > kFp16Max) ? kFp16Max : ((vScale < 1.0f) ? 1.0f : vScale);
        }
        float dhScale = alphaScale / dzScale;
        float acc = 0.0f;

        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t nPairs = (mTiles >= 2u && (mTiles % 2u) == 0u) ? (mTiles / 2u) : 0u;
        const bool dualMMode = false; // Match the AIC Pass1 schedule.
        const bool pairMode = dualMMode && (!kUseL0cToUb) && (TileM >= 128u) && (nPairs > 0u) &&
                              (nSplit * nPairs == blockNum) && (hTiles >= 16u);
        uint32_t mtBegin = 0;
        uint32_t mtEnd = mTiles;
        uint32_t mtStep = 1;
        uint32_t ni = 0;
        uint32_t pair = 0;
        bool active = true;
        if (nSplit > 1u) {
            if (pairMode && dualMMode) {
                if (core >= nPairs * nSplit) {
                    active = false;
                } else {
                    pair = core % nPairs;
                    ni = core / nPairs;
                    mtBegin = pair * 2u;
                    mtEnd = mtBegin + 2u;
                    mtStep = 1u;
                }
            } else if (core >= mTiles * nSplit) {
                active = false;
            } else {
                mtBegin = core % mTiles;
                mtEnd = mTiles;
                mtStep = mTiles;
                ni = core / mTiles;
            }
        } else {
            mtBegin = core;
            mtEnd = mTiles;
            mtStep = blockNum;
            ni = 0;
        }
        uint32_t ntBegin = 0;
        uint32_t ntEnd = nTiles;
        uint32_t ntStep = 1;
        NsChunkLoss::NSplitRange(ni, nSplit < 1u ? 1u : nSplit, nTiles, hTiles, ntBegin, ntEnd, ntStep);

        // DualM Pass1 stash (filled when dualMMode; consumed by per-mt finalize).
        bool valid0[kHalfM], valid1[kHalfM];
        bool got0[kHalfM], got1[kHalfM];
        float tgt0[kHalfM], tgt1[kHalfM];
        int64_t lab0[kHalfM], lab1[kHalfM];
        float oddM0 = kPadLogit, oddM1 = kPadLogit;
        float oddS0 = 0.0f, oddS1 = 0.0f;
        uint32_t rows0 = 0u, rows1 = 0u;
        uint32_t rowBegin0 = 0u, rowBegin1 = 0u;
        uint32_t rowsEven0 = 0u, rowsEven1 = 0u;
        uint64_t zBase0 = 0ull, zBase1 = 0ull;

        if (active && dualMMode) {
            const uint32_t zVPad = NsChunkLoss::ZFullVPad(params.v);
            // Init LSE + labels for both M tiles in the pair.
            for (uint32_t mi = 0; mi < 2u; ++mi) {
                uint32_t mt = mtBegin + mi;
                uint32_t m0 = mt * TileM;
                uint32_t actualM = m0 + TileM <= params.m ? TileM : params.m - m0;
                uint32_t half = actualM / 2u;
                uint32_t rowBegin = sub == 0 ? 0 : half;
                uint32_t rows = sub == 0 ? half : (actualM > half ? actualM - half : 0u);
                uint32_t rowsEven = rows & ~1u;
                uint64_t zBase = static_cast<uint64_t>(mt) * TileM * zVPad;
                AscendC::LocalTensor<float> pm = (mi == 0u) ? preMax : preMax1;
                AscendC::LocalTensor<float> ps = (mi == 0u) ? preSum : preSum1;
                bool* valid = (mi == 0u) ? valid0 : valid1;
                bool* got = (mi == 0u) ? got0 : got1;
                float* tgt = (mi == 0u) ? tgt0 : tgt1;
                int64_t* lab = (mi == 0u) ? lab0 : lab1;
                for (uint32_t i = 0; i < kHalfM; ++i) {
                    valid[i] = false;
                    got[i] = false;
                    tgt[i] = 0.0f;
                    lab[i] = params.ignoreIndex;
                }
                if (rows > 0) {
                    AscendC::Duplicate(pm.template ReinterpretCast<int32_t>(), kNegInfBits, rows);
                    AscendC::Duplicate(ps, 0.0f, rows);
                    for (uint32_t i = 0; i < rows; ++i) {
                        lab[i] = gmLabel.GetValue(m0 + rowBegin + i);
                        valid[i] = lab[i] != params.ignoreIndex && lab[i] >= 0 &&
                                   lab[i] < static_cast<int64_t>(params.v);
                    }
                }
                if (mi == 0u) {
                    rows0 = rows;
                    rowBegin0 = rowBegin;
                    rowsEven0 = rowsEven;
                    zBase0 = zBase;
                    oddM0 = kPadLogit;
                    oddS0 = 0.0f;
                } else {
                    rows1 = rows;
                    rowBegin1 = rowBegin;
                    rowsEven1 = rowsEven;
                    zBase1 = zBase;
                    oddM1 = kPadLogit;
                    oddS1 = 0.0f;
                }
            }
            // Interleaved Pass1: Wait M0 → process → Free; Wait M1 → process → Free (matches AIC DualM).
            uint32_t tileIter = 0;
            for (uint32_t nt = ntBegin; nt < ntEnd; nt += ntStep) {
                VTail vts[2];
                uint32_t nVt = CollectVTails(nt, params.v, vts);
                for (uint32_t vi = 0; vi < nVt; ++vi) {
                    VTail vt = vts[vi];
                    for (uint32_t mi = 0; mi < 2u; ++mi) {
                        uint32_t stage = tileIter % kPass1Q;
                        AscendC::CrossCoreWaitFlag<2>(kFlagAicDone);
                        uint64_t slot = (static_cast<uint64_t>(core) * kStages + stage) * TileM * kTileN;
                        uint32_t rows = (mi == 0u) ? rows0 : rows1;
                        uint32_t rowBegin = (mi == 0u) ? rowBegin0 : rowBegin1;
                        uint32_t rowsEven = (mi == 0u) ? rowsEven0 : rowsEven1;
                        uint64_t zBase = (mi == 0u) ? zBase0 : zBase1;
                        AscendC::LocalTensor<float> pm = (mi == 0u) ? preMax : preMax1;
                        AscendC::LocalTensor<float> ps = (mi == 0u) ? preSum : preSum1;
                        bool* valid = (mi == 0u) ? valid0 : valid1;
                        bool* got = (mi == 0u) ? got0 : got1;
                        float* tgt = (mi == 0u) ? tgt0 : tgt1;
                        int64_t* lab = (mi == 0u) ? lab0 : lab1;
                        float& oddM = (mi == 0u) ? oddM0 : oddM1;
                        float& oddS = (mi == 0u) ? oddS0 : oddS1;
                        if (rows > 0) {
                            if (tileIter > 0u) {
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                            }
                            NsChunkLoss::CopyLogits(logits, gmLogit[slot + static_cast<uint64_t>(rowBegin) * kTileN],
                                                    rows, vt.nCube);
                            NsChunkLoss::MaskPadLeftLogits(logits, rows, vt.padLeft);
                            if (useElemZ) {
                                AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_RINT, rows * kTileN);
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                NsChunkLoss::StoreDzTile(gmZe, dzUb, zBase, rowBegin, rows, vt.n0, vt.actualN, TileM,
                                                         vt.padLeft);
                            } else {
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                if (vt.padLeft > 0u) {
                                    const bool srcAligned = ((vt.padLeft * sizeof(float)) % 32u) == 0u;
                                    for (uint32_t r = 0; r < rows; ++r) {
                                        if (srcAligned) {
                                            uint32_t nCopy = ((vt.actualN + 7u) / 8u) * 8u;
                                            if (nCopy > 32u) {
                                                nCopy = 32u;
                                            }
                                            AscendC::Adds(scratch, logits[r * kTileN + vt.padLeft], 0.0f, nCopy);
                                        } else {
                                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                                            for (uint32_t c = 0; c < vt.actualN; ++c) {
                                                scratch.SetValue(c, logits.GetValue(r * kTileN + vt.padLeft + c));
                                            }
                                            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                                            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                                        }
                                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                                        const uint64_t dst = NsChunkLoss::ZPackedAddr(zBase, TileM, rowBegin + r,
                                                                                      vt.n0);
                                        AscendC::DataCopyPad(
                                            gmZf[dst], scratch,
                                            {1, static_cast<uint32_t>(vt.actualN * sizeof(float)), 0, 0, 0});
                                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                                    }
                                } else {
                                    NsChunkLoss::StoreDzTile(gmZf, logits, zBase, rowBegin, rows, vt.n0, vt.actualN,
                                                             TileM, 0);
                                }
                            }
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                            int64_t nBegin = static_cast<int64_t>(vt.n0);
                            int64_t nCube0 = static_cast<int64_t>(vt.n0Cube);
                            for (uint32_t i = 0; i < rows; ++i) {
                                if (!valid[i] || got[i]) {
                                    continue;
                                }
                                int64_t y = lab[i];
                                if (y >= nBegin && y < nBegin + static_cast<int64_t>(vt.actualN)) {
                                    tgt[i] = logits.GetValue(i * kTileN + static_cast<uint32_t>(y - nCube0));
                                    got[i] = true;
                                }
                            }
                            if ((rows & 1u) != 0) {
                                NsChunkLoss::UpdateOddRowAt(logits, rows - 1u, vt.nCube, oddM, oddS, scratch);
                            }
                            if (rowsEven > 0) {
                                NsChunkLoss::OnlineMax(logits, maxTensor, pm, rowsEven);
                                AscendC::Adds(keepMax, maxTensor, 0.0f, rowsEven);
                                NsChunkLoss::OnlineSum(logits, sumTensor, brcbMax, pm, ps, maxTensor, rowsEven);
                                AscendC::Adds(pm, keepMax, 0.0f, rowsEven);
                                AscendC::Adds(ps, sumTensor, 0.0f, rowsEven);
                            }
                        }
                        AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(FlagAivFree(stage));
                        ++tileIter;
                    } // mi
                } // vi
            } // nt
            if (tileIter > 0u && (rows0 > 0u || rows1 > 0u)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
        }

        if (active) {
            for (uint32_t mt = mtBegin; mt < mtEnd; mt += mtStep) {
                uint32_t m0 = mt * TileM;
                uint32_t actualM = m0 + TileM <= params.m ? TileM : params.m - m0;
                // L0C→UB SPLIT_M delivers CeilDiv(M,2) rows per AIV (HW); GM path keeps floor half.
                uint32_t half = kUseL0cToUb ? ((actualM + 1u) / 2u) : (actualM / 2u);
                uint32_t rowBegin = sub == 0 ? 0 : half;
                uint32_t rows = sub == 0 ? half : (actualM > half ? actualM - half : 0u);
                uint32_t rowsEven = rows & ~1u;

                bool valid[kHalfM];
                bool got[kHalfM];
                float tgt[kHalfM];
                int64_t lab[kHalfM];
                uint32_t targetRows[kHalfM];
                uint32_t targetCount = 0u;
                uint32_t targetCursor = 0u;
                const bool sparseTargets = pairedDh;
                float oddM = kPadLogit;
                float oddS = 0.0f;
                const uint32_t zVPad = NsChunkLoss::ZFullVPad(params.v);
                uint64_t zBase = (nSplit > 1u) ? static_cast<uint64_t>(mt) * TileM * zVPad :
                                                 static_cast<uint64_t>(core) * TileM * zVPad;
                uint32_t tileIter = 0;
                if (dualMMode) {
                    // Restore LSE + label stash from interleaved Pass1 (mi = mt - mtBegin).
                    const uint32_t mi = mt - mtBegin;
                    rowBegin = (mi == 0u) ? rowBegin0 : rowBegin1;
                    rows = (mi == 0u) ? rows0 : rows1;
                    rowsEven = (mi == 0u) ? rowsEven0 : rowsEven1;
                    zBase = (mi == 0u) ? zBase0 : zBase1;
                    oddM = (mi == 0u) ? oddM0 : oddM1;
                    oddS = (mi == 0u) ? oddS0 : oddS1;
                    bool* vs = (mi == 0u) ? valid0 : valid1;
                    bool* gs = (mi == 0u) ? got0 : got1;
                    float* ts = (mi == 0u) ? tgt0 : tgt1;
                    int64_t* ls = (mi == 0u) ? lab0 : lab1;
                    for (uint32_t i = 0; i < kHalfM; ++i) {
                        valid[i] = vs[i];
                        got[i] = gs[i];
                        tgt[i] = ts[i];
                        lab[i] = ls[i];
                    }
                    if (mi == 1u && rows > 0) {
                        AscendC::Adds(preMax, preMax1, 0.0f, rows);
                        AscendC::Adds(preSum, preSum1, 0.0f, rows);
                    }
                    // Pass1 already done; skip N loop (tileIter stays 0 → no extra MTE3 wait).
                } else {
                    for (uint32_t i = 0; i < kHalfM; ++i) {
                        valid[i] = false;
                        got[i] = false;
                        tgt[i] = 0.0f;
                        lab[i] = params.ignoreIndex;
                    }
                    if (rows > 0) {
                        AscendC::Duplicate(preMax.template ReinterpretCast<int32_t>(), kNegInfBits, rows);
                        AscendC::Duplicate(preSum, 0.0f, rows);
                        auto labUb = maxTensor.template ReinterpretCast<int64_t>();
                        if (sparseTargets) {
                            const AscendC::DataCopyPadExtParams<int64_t> noPad{false, 0, 0, 0};
                            AscendC::DataCopyPad(labUb, gmLabel[m0 + rowBegin],
                                                 {1, static_cast<uint32_t>(rows * sizeof(int64_t)), 0, 0, 0}, noPad);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                        }
                        for (uint32_t i = 0; i < rows; ++i) {
                            lab[i] = sparseTargets ? labUb.GetValue(i) : gmLabel.GetValue(m0 + rowBegin + i);
                            valid[i] = lab[i] != params.ignoreIndex && lab[i] >= 0 &&
                                       lab[i] < static_cast<int64_t>(params.v);
                            if (sparseTargets && valid[i]) {
                                const uint32_t labelTile = static_cast<uint32_t>(lab[i]) / kTileN;
                                if (labelTile >= ntBegin && labelTile < ntEnd && (labelTile - ntBegin) % ntStep == 0u) {
                                    uint32_t pos = targetCount++;
                                    while (pos > 0u && lab[targetRows[pos - 1u]] > lab[i]) {
                                        targetRows[pos] = targetRows[pos - 1u];
                                        --pos;
                                    }
                                    targetRows[pos] = i;
                                }
                            }
                        }
                    }

                    for (uint32_t nt = ntBegin; nt < ntEnd; nt += ntStep) {
                        VTail vts[2];
                        uint32_t nVt = CollectVTails(nt, params.v, vts);
                        for (uint32_t vi = 0; vi < nVt; ++vi) {
                            uint32_t stage = tileIter % kPass1Q;
                            if constexpr (kUseL0cToUb) {
                                // Mode 4 wait on PIPE_V: Fixpipe→UB visible before CE (matmul_full_dequant).
                                AscendC::CrossCoreWaitFlag<kSyncModeIntraBlock, PIPE_V>(kFlagAicDone);
                            } else {
                                AscendC::CrossCoreWaitFlag<2>(kFlagAicDone);
                            }
                            VTail vt = vts[vi];
                            uint64_t slot = (static_cast<uint64_t>(core) * kStages + stage) * TileM * kTileN;
                            if (rows > 0) {
                                if (tileIter > 0u) {
                                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                                }
                                if constexpr (kUseL0cToUb) {
                                    // CE on Fixpipe float at same byte offsets AIC SetUbDst uses.
                                    logits = ubBuf.GetWithOffset<float>(kHalfM * kTileN, stage * kUbLogitStageBytes);
                                    if (vt.nCube < kTileN) {
                                        for (uint32_t r = 0; r < rows; ++r) {
                                            AscendC::Duplicate(logits[r * kTileN + vt.nCube], kPadLogit,
                                                               kTileN - vt.nCube);
                                        }
                                        AscendC::PipeBarrier<PIPE_V>();
                                    }
                                } else {
                                    NsChunkLoss::CopyLogits(logits,
                                                            gmLogit[slot + static_cast<uint64_t>(rowBegin) * kTileN],
                                                            rows, vt.nCube);
                                }
                                NsChunkLoss::MaskPadLeftLogits(logits, rows, vt.padLeft);
                                if (useElemZ) {
                                    AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_RINT, rows * kTileN);
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                    NsChunkLoss::StoreDzTile(gmZe, dzUb, zBase, rowBegin, rows, vt.n0, vt.actualN,
                                                             TileM, vt.padLeft);
                                } else {
                                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                    if (vt.padLeft > 0u) {
                                        // stub：src 32B 对齐时用 Adds 收拢，避免逐点 Get/SetValue。
                                        const bool srcAligned = ((vt.padLeft * sizeof(float)) % 32u) == 0u;
                                        for (uint32_t r = 0; r < rows; ++r) {
                                            if (srcAligned) {
                                                uint32_t nCopy = ((vt.actualN + 7u) / 8u) * 8u;
                                                if (nCopy > 32u) {
                                                    nCopy = 32u;
                                                }
                                                AscendC::Adds(scratch, logits[r * kTileN + vt.padLeft], 0.0f, nCopy);
                                            } else {
                                                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                                                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                                                for (uint32_t c = 0; c < vt.actualN; ++c) {
                                                    scratch.SetValue(c, logits.GetValue(r * kTileN + vt.padLeft + c));
                                                }
                                                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                                                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                                            }
                                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                                            const uint64_t dst = NsChunkLoss::ZPackedAddr(zBase, TileM, rowBegin + r,
                                                                                          vt.n0);
                                            AscendC::DataCopyPad(
                                                gmZf[dst], scratch,
                                                {1, static_cast<uint32_t>(vt.actualN * sizeof(float)), 0, 0, 0});
                                            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                                        }
                                    } else {
                                        NsChunkLoss::StoreDzTile(gmZf, logits, zBase, rowBegin, rows, vt.n0, vt.actualN,
                                                                 TileM, 0);
                                    }
                                }
                                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                                int64_t nBegin = static_cast<int64_t>(vt.n0);
                                int64_t nCube0 = static_cast<int64_t>(vt.n0Cube);
                                if (sparseTargets) {
                                    const uint32_t firstTarget = targetCursor;
                                    const int64_t nEnd = nBegin + static_cast<int64_t>(vt.actualN);
                                    while (targetCursor < targetCount && lab[targetRows[targetCursor]] < nEnd) {
                                        ++targetCursor;
                                    }
                                    if (firstTarget < targetCursor) {
                                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                                        for (uint32_t k = firstTarget; k < targetCursor; ++k) {
                                            const uint32_t i = targetRows[k];
                                            tgt[i] = logits.GetValue(i * kTileN +
                                                                     static_cast<uint32_t>(lab[i] - nCube0));
                                            got[i] = true;
                                        }
                                    }
                                } else {
                                    for (uint32_t i = 0; i < rows; ++i) {
                                        if (!valid[i] || got[i]) {
                                            continue;
                                        }
                                        int64_t y = lab[i];
                                        if (y >= nBegin && y < nBegin + static_cast<int64_t>(vt.actualN)) {
                                            tgt[i] = logits.GetValue(i * kTileN + static_cast<uint32_t>(y - nCube0));
                                            got[i] = true;
                                        }
                                    }
                                }
                                if ((rows & 1u) != 0) {
                                    NsChunkLoss::UpdateOddRowAt(logits, rows - 1u, vt.nCube, oddM, oddS, scratch);
                                }
                                if (rowsEven > 0) {
                                    NsChunkLoss::OnlineMax(logits, maxTensor, preMax, rowsEven);
                                    AscendC::Adds(keepMax, maxTensor, 0.0f, rowsEven);
                                    NsChunkLoss::OnlineSum(logits, sumTensor, brcbMax, preMax, preSum, maxTensor,
                                                           rowsEven);
                                    AscendC::Adds(preMax, keepMax, 0.0f, rowsEven);
                                    AscendC::Adds(preSum, sumTensor, 0.0f, rowsEven);
                                }
                            }
                            uint16_t freeFlag = FlagAivFree(stage);
                            if constexpr (kUseL0cToUb) {
                                AscendC::CrossCoreSetFlag<kSyncModeIntraBlock, PIPE_MTE2>(freeFlag);
                            } else {
                                AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(freeFlag);
                            }
                            ++tileIter;
                        } // vi
                    } // nt
                    if (rows > 0 && tileIter > 0u) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    }
                } // !dualMMode Pass1

                if (rows > 0) {
                    if ((rows & 1u) != 0) {
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        preMax.SetValue(rows - 1u, oddM);
                        preSum.SetValue(rows - 1u, oddS);
                    }
                }

                uint64_t dhBase = DhAccBaseFloats(sharedDh ? mt : core, TileM, params.h);
                if (nSplit > 1u) {
                    if (rows > 0) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::DataCopyPad(gmState[static_cast<uint64_t>(core) * TileM + rowBegin], preMax,
                                             {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                        AscendC::DataCopyPad(gmState[static_cast<uint64_t>(blockNum) * TileM +
                                                     static_cast<uint64_t>(core) * TileM + rowBegin],
                                             preSum, {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    }
                    // sharedDh only: H-shard zero before SyncAll (private: first FIX overwrite, no clear).
                    if (sharedDh && rows > 0) {
                        uint32_t htPer = (hTiles + nSplit - 1u) / nSplit;
                        uint32_t ztBegin = ni * htPer;
                        uint32_t ztEnd = ztBegin + htPer;
                        if (ztEnd > hTiles) {
                            ztEnd = hTiles;
                        }
                        for (uint32_t ht = ztBegin; ht < ztEnd; ++ht) {
                            uint32_t h0 = ht * kTileHPass2;
                            uint32_t actualH = h0 + kTileHPass2 <= params.h ? kTileHPass2 : params.h - h0;
                            NsChunkLoss::ZeroDhTile(gmDhAcc, dhTmp, dhBase, rowBegin, rows, h0, actualH, params.h);
                        }
                    }
                    if ((sharedDh || UseLocalPass2Pair(params, nSplit, pairedDh)) && !useVecDh) {
                        AscendC::SyncAll<false>();
                    } else {
                        AscendC::SyncAll();
                    }
                    if (rows > 0) {
                        // Vector fold when UB fits: nSplit*kHalfM*2 <= kHalfM*kTileWide (kTileWide>=256).
                        // Scalar fallback for extreme nSplit (should not hit on ascend950 caps).
                        constexpr bool kVecLseMerge = (TileM <= 128u);
                        if constexpr (kVecLseMerge) {
                            AscendC::LocalTensor<float> mBuf = logits;
                            AscendC::LocalTensor<float> sBuf = logits[nSplit * kHalfM];
                            AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
                            for (uint32_t c = 0; c < nSplit; ++c) {
                                uint32_t sib = pairMode ? (pair + c * nPairs) : (mt + c * mTiles);
                                AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
                                AscendC::DataCopyPad(mBuf[c * kHalfM],
                                                     gmState[static_cast<uint64_t>(sib) * TileM + rowBegin], cp, pad);
                                AscendC::DataCopyPad(sBuf[c * kHalfM],
                                                     gmState[static_cast<uint64_t>(blockNum) * TileM +
                                                             static_cast<uint64_t>(sib) * TileM + rowBegin],
                                                     cp, pad);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                            AscendC::LocalTensor<float> t0 = keepMax;
                            AscendC::LocalTensor<float> t1 = maxTensor;
                            AscendC::Adds(preMax, mBuf, 0.0f, rows);
                            AscendC::Adds(preSum, sBuf, 0.0f, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                            for (uint32_t c = 1; c < nSplit; ++c) {
                                AscendC::Max(t1, preMax, mBuf[c * kHalfM], rows);
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::Sub(t0, preMax, t1, rows);
                                AscendC::Sub(preMax, mBuf[c * kHalfM], t1, rows);
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::Exp(t0, t0, rows);
                                AscendC::Exp(preMax, preMax, rows);
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::Mul(t0, preSum, t0, rows);
                                AscendC::Mul(preMax, sBuf[c * kHalfM], preMax, rows);
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::Add(preSum, t0, preMax, rows);
                                AscendC::Adds(preMax, t1, 0.0f, rows);
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                        } else {
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                            for (uint32_t i = 0; i < rows; ++i) {
                                float newMax = kPadLogit;
                                for (uint32_t c = 0; c < nSplit; ++c) {
                                    uint32_t sib = pairMode ? (pair + c * nPairs) : (mt + c * mTiles);
                                    float pm = gmState.GetValue(static_cast<uint64_t>(sib) * TileM + rowBegin + i);
                                    if (pm > newMax) {
                                        newMax = pm;
                                    }
                                }
                                float newSum = 0.0f;
                                for (uint32_t c = 0; c < nSplit; ++c) {
                                    uint32_t sib = pairMode ? (pair + c * nPairs) : (mt + c * mTiles);
                                    float pm = gmState.GetValue(static_cast<uint64_t>(sib) * TileM + rowBegin + i);
                                    float ps = gmState.GetValue(static_cast<uint64_t>(blockNum) * TileM +
                                                                static_cast<uint64_t>(sib) * TileM + rowBegin + i);
                                    scratch.SetValue(0, pm - newMax);
                                    for (uint32_t t = 1; t < 8; ++t) {
                                        scratch.SetValue(t, -kLseUnderflow);
                                    }
                                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                                    AscendC::Exp(scratch, scratch, 8);
                                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                                    newSum += ps * scratch.GetValue(0);
                                }
                                preMax.SetValue(i, newMax);
                                preSum.SetValue(i, newSum);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                        }
                    }
                }

                if (rows > 0) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    if (nSplit == 1u || ni == 0u) {
                        AscendC::DataCopyPad(gmMaxOut[m0 + rowBegin], preMax,
                                             {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                        AscendC::DataCopyPad(gmSumOut[m0 + rowBegin], preSum,
                                             {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    for (uint32_t base = 0; base < rows; base += 8) {
                        uint32_t n = rows - base > 8 ? 8 : rows - base;
                        for (uint32_t i = 0; i < 8; ++i) {
                            scratch.SetValue(i, i < n ? preSum.GetValue(base + i) : 1.0f);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                        AscendC::Ln(keepMax, scratch, 8);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        for (uint32_t i = 0; i < n; ++i) {
                            if (!valid[base + i] || !got[base + i]) {
                                continue;
                            }
                            acc += preMax.GetValue(base + i) + keepMax.GetValue(i) - tgt[base + i];
                        }
                    }
                }
                // private only: barrier before Pass2 (no shared zero). sharedDh already synced after zero.
                if (nSplit > 1u && !sharedDh && !pairedDh) {
                    AscendC::SyncAll();
                }
                uint64_t dzCore = static_cast<uint64_t>(core) * kDzBanks * TileM * kTileN;
                uint64_t tempBase = static_cast<uint64_t>(core) * TileM * params.h;
                uint32_t localTiles = 0;
                for (uint32_t nt = ntBegin; nt < ntEnd; nt += ntStep) {
                    VTail tmp[2];
                    localTiles += CollectVTails(nt, params.v, tmp);
                }
                const bool localPair = UseLocalPass2Pair(params, nSplit, sharedDh || pairedDh);
                if (pairedDh && rows > 0u) {
                    PrepareDzRows(preMax, preSum, brcbMax, brcbScale, keepMax, valid, rows, dzScale);
                }
                if (localPair) {
                    static_assert(kStages == kDzBanks, "Retired logit ring must match dZ event banks");
                    const uint32_t peer = mt ^ 1u;
                    const uint32_t ownPart = mt & 1u;
                    int64_t peerLabel[kHalfM];
                    bool peerValid[kHalfM];
                    for (uint32_t i = 0; i < rows; ++i) {
                        const int64_t label = gmLabel.GetValue(peer * TileM + rowBegin + i);
                        peerLabel[i] = label;
                        peerValid[i] = label != params.ignoreIndex && label >= 0 &&
                                       label < static_cast<int64_t>(params.v);
                    }

                    // Pass1 SyncAll makes partial LSE for the other M tile available in GM.
                    auto peerMax = logits;
                    auto peerSum = logits[nSplit * kHalfM];
                    const AscendC::DataCopyExtParams rowCopy{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
                    const AscendC::DataCopyPadExtParams<float> statPad{false, 0, 0, 0.0f};
                    for (uint32_t c = 0; c < nSplit; ++c) {
                        const uint64_t src = static_cast<uint64_t>(peer + c * mTiles) * TileM + rowBegin;
                        AscendC::DataCopyPad(peerMax[c * kHalfM], gmState[src], rowCopy, statPad);
                        AscendC::DataCopyPad(peerSum[c * kHalfM],
                                             gmState[static_cast<uint64_t>(blockNum) * TileM + src], rowCopy, statPad);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::Adds(preMax1, peerMax, 0.0f, rows);
                    AscendC::Adds(preSum1, peerSum, 0.0f, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t c = 1; c < nSplit; ++c) {
                        AscendC::Max(maxTensor, preMax1, peerMax[c * kHalfM], rows);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Sub(keepMax, preMax1, maxTensor, rows);
                        AscendC::Sub(preMax1, peerMax[c * kHalfM], maxTensor, rows);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Exp(keepMax, keepMax, rows);
                        AscendC::Exp(preMax1, preMax1, rows);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Mul(keepMax, preSum1, keepMax, rows);
                        AscendC::Mul(preMax1, peerSum[c * kHalfM], preMax1, rows);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(preSum1, keepMax, preMax1, rows);
                        AscendC::Adds(preMax1, maxTensor, 0.0f, rows);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    if (pairedDh) {
                        PrepareDzRows(preMax1, preSum1, peerBrcbMax, peerBrcbScale, keepMax, peerValid, rows, dzScale);
                    }

                    // Each dZ window holds both M tiles. Ordered mode retains every window for later H tiles.
                    AscendC::GlobalTensor<Element> gmPairedDz;
                    gmPairedDz = gmDz;
                    if (!pairedDh) {
                        gmPairedDz.SetGlobalBuffer((__gm__ Element*)params.workspace);
                    }
                    const uint32_t dzSlots = pairedDh ? kPairedDzWindows : kStages;
                    const uint64_t pairedDzBase = static_cast<uint64_t>(core) * dzSlots * 2u * TileM * kTileN;
                    const uint64_t peerZBase = static_cast<uint64_t>(peer) * TileM * NsChunkLoss::ZFullVPad(params.v);
                    const AscendC::DataCopyExtParams dzCopy{static_cast<uint16_t>(rows),
                                                            static_cast<uint32_t>(kTileN * sizeof(Element)), 0, 0, 0};
                    tileIter = 0;
                    const uint32_t shard = ntBegin + ownPart * ntStep;
                    const uint32_t pairedStep = 2u * ntStep;
                    const uint32_t pairedEnd = LocalPairVEnd(shard, ntEnd, pairedStep);
                    for (uint32_t nt = shard; nt < pairedEnd; nt += pairedStep, ++tileIter) {
                        const auto vt = LocalPairVWindow(nt, shard, params.v);
                        const uint32_t bank = tileIter % kDzBanks;
                        const uint32_t dzSlot = pairedDh ? tileIter : bank;
                        const uint64_t dst = pairedDzBase + static_cast<uint64_t>(dzSlot) * 2u * TileM * kTileN;
                        for (uint32_t mi = 0; mi < 2u; ++mi) {
                            const bool own = mi == ownPart;
                            const auto event = mi == 0u ? EVENT_ID0 : EVENT_ID1;
                            auto tempDz = mi == 0u ? dzUb : dzUb1;
                            // Wait for the preceding GM write to release this UB slot before reusing it.
                            if (tileIter != 0u) {
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event);
                            }
                            const uint64_t zSource = own ? zBase : peerZBase;
                            if (vt.nCube == kTileN) {
                                NsChunkLoss::LoadZAsLogits(logits, tempDz, gmZe, zSource, rowBegin, rows, vt.n0Cube,
                                                           vt.nCube, TileM);
                            } else {
                                constexpr uint32_t halfBytes = kTileN / 2u * sizeof(Element);
                                AscendC::Duplicate(tempDz, static_cast<Element>(0), rows * kTileN);
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                                const AscendC::DataCopyExtParams halfCopy{static_cast<uint16_t>(rows), halfBytes,
                                                                          halfBytes, halfBytes / kUbBlockBytes, 0};
                                const AscendC::DataCopyPadExtParams<Element> noPad{false, 0, 0,
                                                                                   static_cast<Element>(0)};
                                const uint64_t zOffset = NsChunkLoss::ZPackedAddr(zSource, TileM, rowBegin, vt.n0Cube);
                                AscendC::DataCopyPad(tempDz, gmZe[zOffset], halfCopy, noPad);
                                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                AscendC::Cast(logits, tempDz, AscendC::RoundMode::CAST_NONE, rows * kTileN);
                            }
                            NsChunkLoss::BuildDz<Element>(
                                logits, tempDz, own ? preMax : preMax1, own ? preSum : preSum1,
                                pairedDh && !own ? peerBrcbMax : brcbMax, pairedDh && !own ? peerBrcbScale : brcbScale,
                                keepMax, own ? valid : peerValid, own ? lab : peerLabel, rows, vt.nCube, vt.n0Cube,
                                dzScale, 0u, true, pairedDh);
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(event);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(event);
                            // On wraparound, reclaim the GM bank before writing either M tile.
                            if (!pairedDh && mi == 0u && tileIter >= kDzBanks) {
                                WaitDzReleased<PIPE_MTE3>(bank);
                            }
                            const uint32_t row = mi * TileM + rowBegin;
                            if (pairedDh) {
                                // Store each C0 column strip in NZ order. Each AIV owns disjoint rows.
                                constexpr uint32_t kC0Bytes = kC0Fp16 * sizeof(Element);
                                constexpr uint32_t kRowGap = (kTileN - kC0Fp16) * sizeof(Element) / kUbBlockBytes;
                                const AscendC::DataCopyExtParams nzCopy{static_cast<uint16_t>(rows), kC0Bytes, kRowGap,
                                                                        0, 0};
                                const AscendC::LoopModeParams loop{vt.nCube / kC0Fp16,    1u, kC0Bytes,
                                                                   2u * TileM * kC0Bytes, 0u, 0u};
                                AscendC::SetLoopModePara(loop, AscendC::DataCopyMVType::UB_TO_OUT);
                                AscendC::DataCopyPad(gmPairedDz[dst + row * kC0Fp16], tempDz, nzCopy);
                                AscendC::ResetLoopModePara(AscendC::DataCopyMVType::UB_TO_OUT);
                            } else {
                                AscendC::DataCopyPad(gmPairedDz[dst + static_cast<uint64_t>(row) * kTileN], tempDz,
                                                     dzCopy);
                            }
                            // MTE3 publishes readiness after this AIV writes its rows for both M tiles.
                            if (mi == 1u) {
                                PublishDzReady(bank);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event);
                        }
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                    if (!pairedDh) {
                        const uint32_t pending = tileIter < kDzBanks ? tileIter : kDzBanks;
                        for (uint32_t i = tileIter - pending; i < tileIter; ++i) {
                            WaitDzReleased(i % kDzBanks);
                        }
                    }
                } else if (useVecDh) {
                    // Vector float dH：清零 stripe 后在 UB 累加 dZ@W。
                    if (rows > 0) {
                        for (uint32_t ht = 0; ht < hTiles; ++ht) {
                            uint32_t h0 = ht * kTileHPass2;
                            uint32_t actualH = h0 + kTileHPass2 <= params.h ? kTileHPass2 : params.h - h0;
                            NsChunkLoss::ZeroDhTile(gmDhAcc, dhTmp, dhBase, rowBegin, rows, h0, actualH, params.h);
                        }
                        tileIter = 0;
                        for (uint32_t nt = ntBegin; nt < ntEnd; nt += ntStep) {
                            VTail vts[2];
                            uint32_t nVt = CollectVTails(nt, params.v, vts);
                            for (uint32_t vi = 0; vi < nVt; ++vi) {
                                VTail vt = vts[vi];
                                if (useElemZ) {
                                    NsChunkLoss::LoadZAsLogits(logits, dzUb, gmZe, zBase, rowBegin, rows, vt.n0Cube,
                                                               vt.nCube, TileM);
                                } else {
                                    NsChunkLoss::LoadZAsLogits(logits, gmZf, zBase, rowBegin, rows, vt.n0Cube, vt.nCube,
                                                               TileM);
                                }
                                NsChunkLoss::MaskPadLeftLogits(logits, rows, vt.padLeft);
                                // BuildDz leaves float dZ in logits; dzUb is half cast (scratch for W load).
                                NsChunkLoss::BuildDz<Element>(logits, dzUb, preMax, preSum, brcbMax, brcbScale, keepMax,
                                                              valid, lab, rows, vt.nCube, vt.n0Cube, dzScale,
                                                              vt.padLeft, true);
                                for (uint32_t ht = 0; ht < hTiles; ++ht) {
                                    uint32_t h0 = ht * kTileHPass2;
                                    uint32_t actualH = h0 + kTileHPass2 <= params.h ? kTileHPass2 : params.h - h0;
                                    NsChunkLoss::LoadDhTile(dhTmp, gmDhAcc, dhBase, rowBegin, rows, h0, actualH,
                                                            params.h);
                                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                    NsChunkLoss::VecAccumDhTile<Element>(dhTmp, logits, dzUb, maxTensor, gmW, rows,
                                                                         vt.n0Cube, vt.nCube, h0, actualH, params.h);
                                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                    NsChunkLoss::StoreDhTile(gmDhAcc, dhTmp, dhBase, rowBegin, rows, h0, actualH,
                                                             params.h);
                                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                                }
                                ++tileIter;
                            }
                        }
                    }
                } else {
                    tileIter = 0;
                    for (uint32_t nt = ntBegin; nt < ntEnd; nt += ntStep) {
                        VTail vts[2];
                        uint32_t nVt = CollectVTails(nt, params.v, vts);
                        for (uint32_t vi = 0; vi < nVt; ++vi) {
                            VTail vt = vts[vi];
                            uint32_t bank = tileIter % kDzBanks;
                            uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * TileM * kTileN;
                            bool useTempDh = (deterministic == 2u);
                            if (rows > 0) {
                                // dzUb/dzUb1 ping-pong：复用同槽才等 MTE3，藏 DataCopy 延迟。
                                const uint32_t dzStage = tileIter & 1u;
                                auto dzCur = dzStage == 0u ? dzUb : dzUb1;
                                const AscendC::TEventID dzEv = dzStage == 0u ? EVENT_ID0 : EVENT_ID1;
                                if (!useTempDh && tileIter >= 2u) {
                                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(dzEv);
                                }
                                // LoadZ/BuildDz 只碰 ZFull+UB，可与上一 bank 的 AIC AtomicAdd 重叠；
                                // TempReady 在写 GM dZ 之前发出。
                                if (useElemZ) {
                                    NsChunkLoss::LoadZAsLogits(logits, dzCur, gmZe, zBase, rowBegin, rows, vt.n0Cube,
                                                               vt.nCube, TileM);
                                } else {
                                    NsChunkLoss::LoadZAsLogits(logits, gmZf, zBase, rowBegin, rows, vt.n0Cube, vt.nCube,
                                                               TileM);
                                }
                                NsChunkLoss::MaskPadLeftLogits(logits, rows, vt.padLeft);
                                // Cube: S*(softmax-oh) in half; S capped so -S is finite.
                                NsChunkLoss::BuildDz<Element>(logits, dzCur, preMax, preSum, brcbMax, brcbScale,
                                                              keepMax, valid, lab, rows, vt.nCube, vt.n0Cube, dzScale,
                                                              vt.padLeft, true);
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(dzEv);
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(dzEv);
                                if (!useTempDh && tileIter >= kTempBanks) {
                                    WaitDzReleased<PIPE_MTE3>(bank);
                                }
                                AscendC::DataCopyExtParams dzParams{static_cast<uint16_t>(rows),
                                                                    static_cast<uint32_t>(kTileN * sizeof(Element)), 0,
                                                                    0, 0};
                                AscendC::DataCopyPad(gmDz[dzSlot + static_cast<uint64_t>(rowBegin) * kTileN], dzCur,
                                                     dzParams);
                                // 先挂 CrossCore（跟在 MTE3 DataCopy 后），再本地记事件，避免推迟 AIC。
                                PublishDzReady(bank);
                                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(dzEv);
                                if (useTempDh) {
                                    // Retire the dZ event before the ordered dH update reuses EVENT_ID0.
                                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(dzEv);
                                }
                            } else {
                                if (!useTempDh && tileIter >= kTempBanks) {
                                    WaitDzReleased<PIPE_MTE3>(bank);
                                }
                                PublishDzReady(bank);
                            }
                            if (useTempDh) {
                                WaitDzReleased(bank);
                                if (tileIter > 0u && rows > 0) {
                                    for (uint32_t ht = 0; ht < hTiles; ++ht) {
                                        uint32_t h0 = ht * kTileHPass2;
                                        uint32_t actualH = h0 + kTileHPass2 <= params.h ? kTileHPass2 : params.h - h0;
                                        NsChunkLoss::LoadDhTile(logits, gmDhAcc, dhBase, rowBegin, rows, h0, actualH,
                                                                params.h);
                                        NsChunkLoss::LoadDhTile(dhTmp, gmTempDh, tempBase, rowBegin, rows, h0, actualH,
                                                                params.h);
                                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                        AscendC::Add(logits, logits, dhTmp, rows * kTileHPass2);
                                        AscendC::PipeBarrier<PIPE_V>();
                                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                        NsChunkLoss::StoreDhTile(gmDhAcc, logits, dhBase, rowBegin, rows, h0, actualH,
                                                                 params.h);
                                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                                    }
                                }
                            }
                            ++tileIter;
                        } // vi
                    } // nt
                    if (deterministic != 2u && rows > 0 && tileIter > 0u) {
                        uint32_t pendDz = tileIter < 2u ? tileIter : 2u;
                        for (uint32_t i = 0; i < pendDz; ++i) {
                            uint32_t st = (tileIter - pendDz + i) & 1u;
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(st == 0u ? EVENT_ID0 : EVENT_ID1);
                        }
                    }
                    // Drain the remaining dZ bank flags when not on TempDh path.
                    const bool useTempDhDrain = (deterministic == 2u);
                    if (!useTempDhDrain) {
                        uint32_t pending = localTiles < kTempBanks ? localTiles : kTempBanks;
                        for (uint32_t i = 0; i < pending; ++i) {
                            uint32_t bank = (localTiles - pending + i) % kDzBanks;
                            // Keep reuse and drain waits ordered on MTE3.
                            WaitDzReleased<PIPE_MTE3>(bank);
                        }
                        if (nSplit == 1u) {
                            // Finish the drain before reading dH without a split-N barrier.
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    }
                }

                if (!useVecDh && UseBatchedDh(sharedDh || pairedDh, hTiles)) {
                    AscendC::CrossCoreWaitFlag<2>(kFlagDhDone);
                }

                // Each output H tile has one writer. Paired Pass2 reads both AICs in each M pair.
                const bool packedPair = pairedDh && localPair;
                const bool parallelFold = sharedDh || packedPair;
                const uint32_t pairFirst = mt & ~1u;
                const uint32_t firstStripe = packedPair ? 2u * pairFirst : (sharedDh ? mt : core);
                uint64_t dhDst = DhAccBaseFloats(firstStripe, TileM, params.h);
                if (rows > 0 && (nSplit == 1u || ni == 0u || parallelFold)) {
                    if (nSplit > 1u) {
                        AscendC::SyncAll();
                    }
                    uint32_t htBegin = 0;
                    const uint32_t foldWidth = packedPair ? kTileHPass2 / 2u : kTileHPass2;
                    const uint32_t foldTiles = packedPair ? 2u * hTiles : hTiles;
                    uint32_t htEnd = foldTiles;
                    if (parallelFold && nSplit > 1u) {
                        uint32_t htPer = (foldTiles + nSplit - 1u) / nSplit;
                        htBegin = ni * htPer;
                        htEnd = htBegin + htPer;
                        if (htEnd > foldTiles) {
                            htEnd = foldTiles;
                        }
                    }
                    for (uint32_t ht = htBegin; ht < htEnd; ++ht) {
                        uint32_t h0 = ht * foldWidth;
                        uint32_t actualH = h0 + foldWidth <= params.h ? foldWidth : params.h - h0;
                        const uint64_t packedOff = packedPair ? (static_cast<uint64_t>(2u * ht + (mt & 1u)) * TileM *
                                                                 foldWidth) :
                                                                0u;
                        const uint32_t foldElems = rows * foldWidth;
                        const uint32_t loadH = packedPair ? foldWidth : params.h;
                        const uint32_t loadH0 = packedPair ? 0u : h0;
                        NsChunkLoss::LoadDhTile(logits, gmDhAcc, dhDst + packedOff, rowBegin, rows, loadH0, actualH,
                                                loadH, packedPair);
                        // The paired path loads two partials together and adds them in core order.
                        if (packedPair) {
                            // Both dZ slots are retired. Together they hold one more FP32 H tile.
                            auto nextPartial = ubBuf.GetWithOffset<float>(kHalfM * kTileHPass2, kOffDz);
                            const uint32_t shards = 2u * nSplit;
                            for (uint32_t c = 1u; c < shards; c += 2u) {
                                const uint32_t sib = pairFirst + (c & 1u) + (c / 2u) * mTiles;
                                const uint64_t sibBase = DhAccBaseFloats(2u * sib, TileM, params.h);
                                NsChunkLoss::LoadDhTile(dhTmp, gmDhAcc, sibBase + packedOff, rowBegin, rows, loadH0,
                                                        actualH, loadH, packedPair);
                                const bool hasNext = c + 1u < shards;
                                if (hasNext) {
                                    const uint32_t next = c + 1u;
                                    const uint32_t nextCore = pairFirst + (next & 1u) + (next / 2u) * mTiles;
                                    const uint64_t nextBase = DhAccBaseFloats(2u * nextCore, TileM, params.h);
                                    NsChunkLoss::LoadDhTile(nextPartial, gmDhAcc, nextBase + packedOff, rowBegin, rows,
                                                            loadH0, actualH, loadH, packedPair);
                                }
                                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                AscendC::Add(logits, logits, dhTmp, foldElems);
                                if (hasNext) {
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::Add(logits, logits, nextPartial, foldElems);
                                }
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                            }
                        } else if (nSplit > 1u && !sharedDh) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                            for (uint32_t c = 1u; c < nSplit; ++c) {
                                uint32_t sib = pairMode ? (pair + c * nPairs) : (mt + c * mTiles);
                                uint64_t sibBase = DhAccBaseFloats(sib, TileM, params.h);
                                NsChunkLoss::LoadDhTile(dhTmp, gmDhAcc, sibBase, rowBegin, rows, h0, actualH, params.h);
                                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                AscendC::Add(logits, logits, dhTmp, rows * kTileHPass2);
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                            }
                        } else {
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                        }
                        // Undo dZ scale and apply *alpha on float dhAcc before fp16 store.
                        AscendC::Muls(logits, logits, dhScale, foldElems);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_ROUND, foldElems);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                        const uint64_t dst = static_cast<uint64_t>(m0 + rowBegin) * params.h + h0;
                        if (packedPair) {
                            AscendC::DataCopyPad(
                                gmDH[dst], dzUb,
                                {static_cast<uint16_t>(rows), static_cast<uint32_t>(foldWidth * sizeof(Element)), 0,
                                 static_cast<uint32_t>((params.h - foldWidth) * sizeof(Element)), 0});
                        } else {
                            NsChunkLoss::StoreDhElem(gmDH, dzUb, dst, rows, actualH, params.h);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                    }
                } else if (nSplit > 1u) {
                    AscendC::SyncAll();
                }
            }
        } else if (nSplit > 1u) {
            // Idle: match active SyncAll count (sharedDh skips private Pass2 barrier).
            // Pair-mode: active runs 2 m-tiles → 2× SyncAll rounds.
            const bool idleShared = UseSharedDhAtomic(nSplit, params.h, deterministic, TileM);
            const uint32_t idleRounds = pairMode ? 2u : 1u;
            for (uint32_t ir = 0; ir < idleRounds; ++ir) {
                if (idleShared && !useVecDh) {
                    AscendC::SyncAll<false>();
                } else {
                    AscendC::SyncAll();
                }
                if (!idleShared && !pairedDh) {
                    AscendC::SyncAll();
                }
                AscendC::SyncAll();
            }
        }

        AscendC::Duplicate(scratch, 0.0f, kPartialStride);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        scratch.SetValue(0, acc);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams partialParams{1, static_cast<uint32_t>(kPartialStride * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(gmPartial[(core * kStages + sub) * kPartialStride], scratch, partialParams);
        AscendC::SyncAll();
        if (core == 0 && sub == 0) {
            uint32_t nPartial = AscendC::GetBlockNum() * kStages;
            AscendC::DataCopyExtParams loadParams{1, static_cast<uint32_t>(nPartial * kPartialStride * sizeof(float)),
                                                  0, 0, 0};
            AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            AscendC::DataCopyPad(logits, gmPartial, loadParams, pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            float total = 0.0f;
            for (uint32_t i = 0; i < nPartial; ++i) {
                total += logits.GetValue(i * kPartialStride);
            }
            scratch.SetValue(0, total * params.alpha);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(gmLoss, scratch, {1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0});
        }
    }
};

} // namespace NsChunkLoss

#endif
