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
 * \file quant_batch_matmul_v3_x2_pergroup.h
 * \brief 1952 (MC62CM12AA, __NPU_ARCH__ == 5102) X2 Per-Group kernel for quant_batch_matmul_v3.
 *        AIC and AIV classes live in this one file so the GM ring-slot contract (D6) and the
 *        three-phase cross-core handshake (D7) stay in a single place.
 *
 *        Stage 2 (S2.3/S2.4) A8W8 implementation, low-level primitives only (F27):
 *          - AIC: computes scale groups with MMAD and hands each group's dequantized FP16 block P_g
 *            to the AIV through a per-core GM ring window in user1. The C310 vector-scale FixPipe
 *            (VDEQF16, L1 scale tensor) writes P_g directly to the ring slot -- the GM-dst backend
 *            is the bring-up default: the 5102 driver's UB-dst FixPipe variant (CFG_ROW_MAJOR_UB,
 *            used by the existing pertile kernels) needs no ring staging in L1 but is deferred
 *            (coding plan P26 changelog #19, TODO(S2.6)).
 *          - AIV: never touches x1/x2/scale and never dequantizes (N2): it reads P_g (already
 *            FP16) from the ring, accumulates all groups of an output block in FP32, adds bias once
 *            (P2/N3, bias is NOT in the cube path, matmulTiling.isBias stays 0) and casts back to
 *            FP16 (y dtype is FP16, checker-enforced) for the final store.
 *
 *        Block structure (design doc 7.3 / coding plan 1): M1 == baseM is the L1-resident tile
 *        height and is NEVER computed on directly; M0 == baseM / 2 (X2_PERGROUP_L0_M_SPLIT == 2)
 *        is the L0A/B + MMAD + ring-slot row count; N0 == baseN; K0 == baseK (chunk K span).
 *
 *        Frame determinism (D7): both sides decode the SAME tile id and derive the SAME
 *        (tile, t, m0, g) production order from the SAME tilingData fields -- identical formulas,
 *        unchanged order. The host guarantees (CalcL1StepK) that kAL1 | groupSizeK or the whole
 *        group fits into one kL1 tile, so a kL1 tile never straddles group boundaries: for a given
 *        (t, g) the group's K span inside the tile is well-defined on both sides.
 *
 *        Cross-core handshake (D7 three-phase, no first-round skip):
 *          - VEC2CUBE = {8, 9}, CUBE2VEC = {10, 11}: depth-2, families do not overlap (coding plan
 *            P9; the older cmct mix-kernel's overlapping {8,9}/{9,10} would serialize a stale
 *            count, rejected as a footgun). Ring slot is selected by group parity (g & 1).
 *            Fusion-only TQueSync uses VEC2CUBE={2,3}, CUBE2VEC={4,5} instead: in-core IDs
 *            are 0..7, scale slots already use 0/1, and SDK IDs 6/7 are reserved.
 *          - AIV pre-releases BOTH VEC2CUBE credits once at Process start -- before anything else,
 *            including the idle-core early exit; the AIC drains both at Process end.
 *            Unconditional on both sides, so idle CV pairs exit balanced.
 *          - Per (tile, t, m0, g): AIC waits VEC2CUBE+slot (PIPE_FIX, the pipe that writes the
 *            ring) before the group FixPipe, sets CUBE2VEC+slot (PIPE_FIX) after it. The AIV waits
 *            CUBE2VEC+slot, consumes the ring slot via MTE2 into UB, runs the vector chain and
 *            returns VEC2CUBE+slot. Both sides use PIPE_MTE2 for the return leg: the slot's LAST
 *            touch on the wait side is the MTE2 read (vector ops act on the UB copy, D7/S6);
 *            PipeBarrier<PIPE_ALL> retires every access to the slot before the credit returns.
 *          - The AIV replays the AIC's exact (tile, t, m0, g) order (t-major with m0 inner): a
 *            m0-major consumer would let the ring slot of (t, m0=0, g) be overwritten before use
 *            whenever kL1TileCnt > 1. Consequence: two FP32 accumulators accUB[2] (one per m0
 *            half), both live until the whole t-loop of a tile is done; copy-outs run afterwards.
 *
 *        dbL0c tier: L0C halves pingpong per group (l0c slot = g & 1). Each group end moves its
 *        block out via FixPipe (unitFlag = 0, F26 contract) and releases the half with
 *        SetFlag<FIX_M> for group g+2; the next user waits FIX_M once before its first MMAD.
 *        N1: integer results of different scale groups NEVER merge in L0C -- every group end
 *        FixPipe moves the block out and the next group re-initialises its half
 *        (cmatrixInitVal on chunk 0).
 *
 *        In-core event ids (pre-set in the AIC Process prologue, drained at its end; each id has
 *        exactly one pre-set and one drain so counts can never leak on 950, F27/S3):
 *          MTE1_MTE2 0/1  L1 A+B tile double buffer (t & 1); paired MTE2_MTE1 self-sync per load.
 *          FIX_MTE2  0/1  per-group scale row L1 slot (g & 1); MTE2_FIX self-sync per load.
 *          M_MTE1    3/4  L0A/B chunk double buffer (ci & 1); MTE1_M 0/1 self-sync per load.
 *          FIX_M     0/1  L0C half availability (g & 1 under dbL0c); M_FIX self-pair at group end.
 *          TPipe::Init/Destroy own M_MTE1 IDs 0/1/2 on 5102. Our pre-sets and drains use 3/4,
 *          matching block_mmad_pertile's QBMM_CUBE_SYNC_MTE1_FLAG=3, to avoid duplicate SetFlag.
 *
 *        A8W8 scope (Phase 2 decision): the A8W4 kernel (BType = AscendC::int4b_t) is deferred --
 *        TODO(A8W4) markers here and a hard checker gate with the same tag.
 *        No fixShiftVal usage for A8W8 on 5102: the repo's fixShiftVal material is A16-only
 *        (pingpong/iterbatch/mergebatch FIX_SHIFT_VAL_LEN_A16W16=58, antiquant A16W8=29,
 *        shiftValue_{42} under __NPU_ARCH__==5102). Deviation from plan R2/F25 --
 *        TODO(S2.6) verify the driver's default shift handling on real hardware.
 *        L2 policy: BasicAPITilingData carries no l2CacheDisable field, so under 5102
 *        CACHE_MODE_DISABLE is applied unconditionally to x1/x2/scale and to the ring on BOTH
 *        sides (the ring is written by the AIC's FixPipe and read by the AIV's MTE2; a stale L2
 *        line would cross the CV pair).
 *
 *        Host-side coupling (S2.2, must stay in sync with op_host/arch35/x2_pergroup_tiling.cpp):
 *          - GetWorkspaceSize reserves usedCoreNum x X2PG_DEPTH x M0 x baseN x 2 bytes (user1);
 *            both sides derive the per-core window here as 2 x (baseM/2) x baseN halfs.
 *          - CalcBaseBlock budgets the AIV UB floor plan as 14 * M0N0 + 4 * N0 bytes
 *            (2*M0N0*4 accUB + M0N0*4 castTmp + M0N0*2 blockG + N0*4 bias below).
 *          - CalcBaseBlock pins baseM to a multiple of 32 and >= 32: the m0 row-block math below
 *            (l1M0BlockOff = m0 * (m0Size_ / X2PG_BLOCK_CUBE), mStep = ceilDiv(mActual, 16)) holds
 *            only when every m0 half is whole 16-row fractals; it also caps baseM at 256 (uint8
 *            repeat masks, M0 <= 128). A ceiled baseM may exceed m -- every consumer is topped at
 *            mTileActual / mActual, so the padded area is never read.
 */
#pragma once

#include "../../inc/macro.h"
#include "../quant_batch_matmul_v3_base.h"
#include "utils/std/algorithm.h"
#include "quant_batch_matmul_v3_tiling_data.h"

// The main kernel enables diagnostics before including this file. Standalone use defaults off.
#ifndef QBMM_X2PG_DEBUG
#define QBMM_X2PG_DEBUG 0
#endif
// Some MC62 SDKs implement DumpTensor as a no-op. Enable L0C dump only after
// confirming support in the target SDK; UB/GM samples below always use PRINTF.
#ifndef QBMM_X2PG_DUMP_L0C
#define QBMM_X2PG_DUMP_L0C 0
#endif

// Older MC62 SDKs do not define the repository's fusion-only feature macro.
// Prefer the SDK value when available; 5102 is the known coupled Cube/Vector target.
#if defined(__CUBE_VECTOR_FUSION_ONLY__)
#define X2PG_CV_FUSION_ONLY __CUBE_VECTOR_FUSION_ONLY__
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
#define X2PG_CV_FUSION_ONLY 1
#else
#define X2PG_CV_FUSION_ONLY 0
#endif

// Same scalar dispatch pattern as conv3d_bp_util_arch35.h. On fusion-only devices
// both stages execute in one scalar program; separated MIX tasks execute their own stage.
#if X2PG_CV_FUSION_ONLY
#define X2PG_IS_AIC_SCALAR constexpr(true)
#define X2PG_IS_AIV_SCALAR constexpr(true)
#else
#define X2PG_IS_AIC_SCALAR ASCEND_IS_AIC
#define X2PG_IS_AIV_SCALAR ASCEND_IS_AIV
#endif

namespace QuantBatchMatmulV3 {
using namespace AscendC;

#if QBMM_X2PG_DEBUG
// A print proves scalar progress only. Wait on the producing pipe explicitly before reporting
// completion, so a timeout can be attributed to MMAD, Fixpipe, DMA, or the all-pipe barrier.
template <AscendC::HardEvent EVENT>
__aicore__ inline void X2pgDebugSyncToScalar()
{
    const AscendC::TEventID eventId = GetTPipePtr()->FetchEventID(EVENT);
    AscendC::PRINTF("[X2PG][scalar sync] event=%u id=%d\n",
                    static_cast<uint32_t>(EVENT), static_cast<int32_t>(eventId));
    AscendC::SetFlag<EVENT>(eventId);
    AscendC::WaitFlag<EVENT>(eventId);
}

template <typename T>
__aicore__ inline void X2pgDebugPrintLocal(const AscendC::LocalTensor<T>& tensor, uint32_t desc)
{
#if X2PG_CV_FUSION_ONLY
    // The UB sample can come from either MTE2 or Vector. Do not use an all-pipe barrier here:
    // targeted waits identify the producer that has not completed, without waiting on Cube pipes.
    AscendC::PRINTF("[X2PG][sample sync] desc=%u MTE2->S begin\n", desc);
    X2pgDebugSyncToScalar<AscendC::HardEvent::MTE2_S>();
    AscendC::PRINTF("[X2PG][sample sync] desc=%u MTE2->S done, V->S begin\n", desc);
    X2pgDebugSyncToScalar<AscendC::HardEvent::V_S>();
    AscendC::PRINTF("[X2PG][sample sync] desc=%u V->S done\n", desc);
#else
    PipeBarrier<PIPE_ALL>(); // vector/MTE work must finish before scalar GetValue.
#endif
    for (uint32_t i = 0; i < 8; ++i) {
        AscendC::PRINTF("[X2PG][sample] desc=%u i=%u value=%f\n",
                        desc, i, static_cast<float>(tensor.GetValue(i)));
    }
}
#endif

// ---------------------------------------------------------------------------------------------
// Ring + handshake constants shared by both sides (derived identically on AIC and AIV so the
// fixed slot addressing can never drift apart, design doc D6).
// ---------------------------------------------------------------------------------------------
#if X2PG_CV_FUSION_ONLY
// TQueSync uses in-core event IDs (0..7), unlike CrossCoreFlag.
// MTE2_FIX/FIX_MTE2 IDs 0/1 already belong to the L1 scale slots; SDK IDs 6/7 are reserved.
constexpr uint16_t X2PG_VEC2CUBE_FLAG = 2;   // MTE2 -> FIX: ring slot free, IDs 2/3
constexpr uint16_t X2PG_CUBE2VEC_FLAG = 4;   // FIX -> MTE2: fresh P_g, IDs 4/5
static_assert(X2PG_VEC2CUBE_FLAG >= 2 && X2PG_VEC2CUBE_FLAG + 1 < 6 &&
              X2PG_CUBE2VEC_FLAG >= 2 && X2PG_CUBE2VEC_FLAG + 1 < 6,
              "fusion ring events must avoid scale IDs 0/1 and SDK-reserved IDs 6/7");
#else
constexpr uint16_t X2PG_VEC2CUBE_FLAG = 8;   // AIV -> AIC: slot free to overwrite (coding plan P9)
constexpr uint16_t X2PG_CUBE2VEC_FLAG = 10;  // AIC -> AIV: fresh P_g in slot
#endif
constexpr uint32_t X2PG_DEPTH = 2;           // ring slots per core; slot parity (g & 1) assumes 2

// In-core HardEvent ids (see file-header comment for the per-kind protocol).
constexpr uint8_t X2PG_L1_BUF_0 = 0;      // MTE1_MTE2 / MTE2_MTE1
constexpr uint8_t X2PG_L1_BUF_1 = 1;
constexpr uint8_t X2PG_SCALE_SLOT_0 = 0;  // FIX_MTE2 / MTE2_FIX
constexpr uint8_t X2PG_SCALE_SLOT_1 = 1;
constexpr uint8_t X2PG_L0_HALF_0 = 0;     // logical L0 slot / MTE1_M id
constexpr uint8_t X2PG_L0_HALF_1 = 1;
// TPipe pre-sets and drains M_MTE1 IDs 0/1/2. Same offset as block_mmad_pertile.
constexpr uint8_t X2PG_L0_REUSE_EVENT_BASE = 3; // M_MTE1 IDs 3/4; memory slot indices stay 0/1.
static_assert(X2PG_L0_REUSE_EVENT_BASE >= 3 && X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_1 < 6,
              "L0 reuse events must avoid TPipe IDs 0/1/2 and SDK-reserved IDs 6/7");
constexpr uint8_t X2PG_L0C_HALF_0 = 0;    // FIX_M / M_FIX
constexpr uint8_t X2PG_L0C_HALF_1 = 1;

constexpr uint32_t X2PG_L0_SPLIT = 2;     // M0 = baseM / 2; must equal host X2_PERGROUP_L0_M_SPLIT
constexpr uint32_t X2PG_BLOCK_CUBE = 16;  // fractal m0 / n1 / transposed-LoadData step base
constexpr uint32_t X2PG_B8_MIN_STEP = 2;  // two K16 blocks become one K32 L0B row (int8 transpose)
constexpr uint32_t X2PG_C0_BYTES = 32;    // K0_INT8 = AuxGetC0Size<int8_t>() for A/B

// Same UnitFlag values as cmct/utils/quant_batch_matmul_constant.h.
constexpr uint8_t X2PG_NON_FINAL_ACCUMULATION = 2;
constexpr uint8_t X2PG_FINAL_ACCUMULATION = 3;

static_assert(X2PG_DEPTH == 2, "per-group ring slot parity (g & 1) assumes a depth-2 ring");

// Fusion-only additions: synchronization adaptation.
// Repository pattern: conv3d_backprop_input_v2/.../impl/conv_bp_input_sub_func_sync.h,
// CvCrossCoreSet/CvCrossCoreWait.  Keep the producer/consumer protocol identical in both modes.
// A separated MIX launch synchronizes the AIC and AIV task streams through CrossCoreFlag.
// On fusion-only devices one scalar program drives both pipelines, so the same dependency becomes
// an in-core TQueSync between the producer and consumer pipes.
template <pipe_t SRC_PIPE, pipe_t DST_PIPE>
__aicore__ inline void X2pgSetCvFlag(uint16_t flagId)
{
#if X2PG_CV_FUSION_ONLY
    AscendC::TQueSync<SRC_PIPE, DST_PIPE> sync;
    sync.SetFlag(flagId);
#else
    AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE, SRC_PIPE>(flagId);
#endif
}

template <pipe_t SRC_PIPE, pipe_t DST_PIPE>
__aicore__ inline void X2pgWaitCvFlag(uint16_t flagId)
{
#if X2PG_CV_FUSION_ONLY
    AscendC::TQueSync<SRC_PIPE, DST_PIPE> sync;
    sync.WaitFlag(flagId);
#else
    AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, DST_PIPE>(flagId);
#endif
}


template <typename AType, typename BType, typename AccType, typename ScaleType, typename GroupOutType,
          bool TPL_BTRANS>
class QbmmX2PergroupAic {
public:
    __aicore__ inline QbmmX2PergroupAic() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR user1,
                                const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData)
    {
        tilingData_ = tilingData;
        aGm_.SetGlobalBuffer((__gm__ AType*)x1);
        bGm_.SetGlobalBuffer((__gm__ BType*)x2);
        scaleGm_.SetGlobalBuffer((__gm__ ScaleType*)scale);
        user1_ = user1;
        const auto& tt = tilingData->matmulTiling;
        m_ = tt.m;
        n_ = tt.n;
        k_ = tt.k;
        baseM_ = tt.baseM;
        baseN_ = tt.baseN;
        baseK_ = tt.baseK;
        kAL1_ = tt.kAL1;
        groupSizeK_ = tilingData->params.groupSizeK;
        groupCount_ = DequantBmm::CeilDiv(k_, groupSizeK_);
        batchC_ = tilingData->params.batchC;
        dbL0c_ = tt.dbL0C;
        m0Size_ = baseM_ / X2PG_L0_SPLIT;   // M0: MMAD row count of one half
        // Independent logical slot strides in elements; neither is a fixed half of physical L0.
        l0AHalfElems_ = m0Size_ * baseK_;
        l0BHalfElems_ = baseN_ * baseK_;
        // Slot 1 offset is used only when dbL0C == 2; slot 0 starts at the full L0C base.
        l0cHalfElems_ = TOTAL_L0C_SIZE / X2PG_DEPTH / sizeof(AccType);
        ringSlotHalfs_ = m0Size_ * baseN_;  // one ring slot (GroupOutType elements)
        ringPerCoreHalfs_ = X2PG_DEPTH * ringSlotHalfs_;
    }

    __aicore__ inline void Process()
    {
        // ---- prologue: the op instance runs exactly one Process, so the pre-sets that block-based
        // templates put in their constructor live here; every id is drained at the end ----
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_L1_BUF_0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_L1_BUF_1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_SCALE_SLOT_0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_SCALE_SLOT_1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(X2PG_L0C_HALF_0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(X2PG_L0C_HALF_1);
        AscendC::SetMMLayoutTransform(true); // column-first fixpipe_l0c2out (cmct verbatim)
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        aGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        bGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        scaleGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
#endif

        const uint64_t mCnt = DequantBmm::CeilDiv(m_, baseM_);
        const uint64_t nCnt = DequantBmm::CeilDiv(n_, baseN_);
        const uint64_t tileCnt = static_cast<uint64_t>(batchC_) * mCnt * nCnt;
        const uint32_t businessId = AscendC::GetBlockIdx() / DequantBmm::GetTaskRation();
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint64_t kL1TileCnt = DequantBmm::CeilDiv(k_, kAL1_);
        AscendC::GlobalTensor<GroupOutType> ringGm;
        ringGm.SetGlobalBuffer((__gm__ GroupOutType*)(user1_ + static_cast<uint64_t>(businessId) *
                                                                    ringPerCoreHalfs_ * sizeof(GroupOutType)));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        ringGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
#endif

        // NOTE: the (tile, t, m0, g) frame order here is the D7 replay contract -- re-derived
        // bit-for-bit in QbmmX2PergroupAiv::Process; any change here must land there too.
        for (uint32_t tileIdx = businessId; tileIdx < tileCnt; tileIdx += blockNum) {
            const uint32_t mIdx = tileIdx % mCnt;
            const uint32_t rest = tileIdx / mCnt;
            const uint32_t nIdx = rest % nCnt;
            const uint32_t batchIdx = rest / nCnt;
            uint64_t batchAOffset = 0;
            uint64_t batchBOffset = 0;
            DecodeBatch(batchIdx, batchAOffset, batchBOffset);
            const uint64_t mStart = static_cast<uint64_t>(mIdx) * baseM_;
            const uint64_t nStart = static_cast<uint64_t>(nIdx) * baseN_;
            const uint32_t mTileActual =
                static_cast<uint32_t>(AscendC::Std::min(baseM_, m_ >= mStart ? m_ - mStart : 0));
            const uint32_t nTileActual =
                static_cast<uint32_t>(AscendC::Std::min(baseN_, n_ >= nStart ? n_ - nStart : 0));
            const uint32_t m0Cnt = (mTileActual + m0Size_ - 1) / m0Size_;

            for (uint64_t t = 0; t < kL1TileCnt; ++t) {
                const uint64_t kTileStart = t * kAL1_;
                const uint32_t kTileLen =
                    static_cast<uint32_t>(AscendC::Std::min(kAL1_, k_ - kTileStart));
                const uint16_t l1Buf = t & 1;
                // L1 double-buffer cadence (cmct block lines 630-700 verbatim): acquire ->
                // MTE2 load -> MTE2 self-sync (landing) -> MTE1/cube work -> release at tile end.
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1Buf);
                CopyA1Tile(batchAOffset, mStart, mTileActual, kTileStart, kTileLen, l1Buf);
                CopyB1Tile(batchBOffset, nStart, nTileActual, kTileStart, kTileLen, l1Buf);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1Buf);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1Buf);

                // Host invariant (CalcL1StepK): kAL1 | G or G | kAL1, so every g in this range has
                // a non-empty K span inside this tile.
                const uint64_t gStart = kTileStart / groupSizeK_;
                const uint64_t gEnd = AscendC::Std::min(DequantBmm::CeilDiv(kTileStart + kTileLen,
                                                                            groupSizeK_),
                                                        groupCount_);
                for (uint32_t m0 = 0; m0 < m0Cnt; ++m0) {
                    const uint32_t mActual = AscendC::Std::min(
                        static_cast<uint64_t>(m0Size_),
                        static_cast<uint64_t>(mTileActual) - m0 * m0Size_);
                    // L1 A tile spans baseM (M1); this m0 half is the m1 row slice starting at
                    // l1M0BlockOff (in 16-element fractal rows).
                    const uint64_t l1M0BlockOff = static_cast<uint64_t>(m0) * (m0Size_ / X2PG_BLOCK_CUBE);
                    for (uint64_t g = gStart; g < gEnd; ++g) {
                        const uint32_t ringSlot = g & 1;
                        ProcessOneGroup(batchBOffset, nStart, nTileActual, mTileActual, mActual, kTileStart,
                                        kTileLen, l1Buf, l1M0BlockOff, g, ringSlot, ringGm);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1Buf); // L1 half reusable at t + 2
            }
        }

        // ---- end drains: each prologue pre-set is closed exactly once (F27/S3) ----
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_L1_BUF_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_L1_BUF_1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_SCALE_SLOT_0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_SCALE_SLOT_1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(X2PG_L0C_HALF_0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(X2PG_L0C_HALF_1);
        CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(X2PG_VEC2CUBE_FLAG);     // D7 step 3
        CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_FIX>(X2PG_VEC2CUBE_FLAG + 1); // D7 step 3
        AscendC::SetMMLayoutTransform(false);
    }

private:
    // Flat batch decode: exact inverse of qbmm ComputeBmmOptiLoop's forward accumulation (dim1
    // outermost). Zero batch dims fold into 1 so batchC==1 (no-batch input, R4) still works.
    __aicore__ inline void DecodeBatch(uint32_t batchIdx, uint64_t& batchAOffset, uint64_t& batchBOffset) const
    {
        const auto& p = tilingData_->params;
        const uint32_t c1 = p.batchC1 > 0 ? p.batchC1 : 1;
        const uint32_t c2 = p.batchC2 > 0 ? p.batchC2 : 1;
        const uint32_t c3 = p.batchC3 > 0 ? p.batchC3 : 1;
        const uint32_t c4 = p.batchC4 > 0 ? p.batchC4 : 1;
        const uint32_t b4 = batchIdx % c4;
        uint32_t r = batchIdx / c4;
        const uint32_t b3 = r % c3;
        r /= c3;
        const uint32_t b2 = r % c2;
        const uint32_t b1 = r / c2;
        const uint64_t a3a4 = static_cast<uint64_t>(p.batchA3) * p.batchA4;
        const uint64_t a2a3a4 = static_cast<uint64_t>(p.batchA2) * a3a4;
        const uint64_t b3b4 = static_cast<uint64_t>(p.batchB3) * p.batchB4;
        const uint64_t b2b3b4 = static_cast<uint64_t>(p.batchB2) * b3b4;
        batchAOffset = static_cast<uint64_t>(b1) * (a2a3a4 * (p.batchA1 / c1)) +
                       static_cast<uint64_t>(b2) * (a3a4 * (p.batchA2 / c2)) +
                       static_cast<uint64_t>(b3) * (p.batchA4 * (p.batchA3 / c3)) +
                       static_cast<uint64_t>(b4) * (p.batchA4 / c4);
        batchBOffset = static_cast<uint64_t>(b1) * (b2b3b4 * (p.batchB1 / c1)) +
                       static_cast<uint64_t>(b2) * (b3b4 * (p.batchB2 / c2)) +
                       static_cast<uint64_t>(b3) * (p.batchB4 * (p.batchB3 / c3)) +
                       static_cast<uint64_t>(b4) * (p.batchB4 / c4);
    }

    // A (ND, transA == false always): GM -> L1 NZ tile, cmct DataCopyA verbatim plus batch/m-window
    // offsets. dValue clips the K window; the NZ conversion never over-reads GM (P24).
    __aicore__ inline void CopyA1Tile(uint64_t batchAOffset, uint64_t mStart, uint32_t mTileActual,
                                      uint64_t kTileStart, uint32_t kTileLen, uint16_t l1Buf)
    {
        AscendC::Nd2NzParams nd2nzParams;
        nd2nzParams.ndNum = 1;
        nd2nzParams.nValue = mTileActual;
        nd2nzParams.dValue = kTileLen;
        nd2nzParams.srcNdMatrixStride = 1;
        nd2nzParams.srcDValue = k_;
        nd2nzParams.dstNzC0Stride = DequantBmm::Align(mTileActual, X2PG_BLOCK_CUBE);
        nd2nzParams.dstNzNStride = 1;
        nd2nzParams.dstNzMatrixStride = 1;
        // Offsets are AType elements: batch matrix + ND row + column within that row.
        const uint64_t gmOff = batchAOffset * m_ * k_ + mStart * k_ + kTileStart;
        AscendC::DataCopy(aL1Local_[L1TileAOff(l1Buf)], aGm_[gmOff], nd2nzParams);
    }

    // B already uses NZ in GM: copy strips without changing their ordering in L1.
    // DataCopyPad Ext uses byte lengths/source gaps and 32-byte destination gaps for GM -> L1.
    __aicore__ inline void CopyB1Tile(uint64_t batchBOffset, uint32_t nStart, uint32_t nTileActual,
                                      uint32_t kTileStart, uint32_t kTileLen, uint16_t l1Buf)
    {
        auto bGmU8 = bGm_.template ReinterpretCast<uint8_t>();
        auto bL1U8 = aL1Local_[L1TileBOff(l1Buf)].template ReinterpretCast<uint8_t>();
        AscendC::DataCopyExtParams dataCopyParams;
        AscendC::DataCopyPadExtParams<uint8_t> padParams;
        uint64_t gmOff = 0;
        if constexpr (TPL_BTRANS) {
            // B[N,K] NZ: K32 strips, with N16-aligned rows inside each strip.
            const uint64_t gmNAlign16 = DequantBmm::Align(n_, X2PG_BLOCK_CUBE);
            const uint64_t gmKAlign32 = DequantBmm::Align(k_, X2PG_C0_BYTES);
            const uint64_t tileNAlign16 = DequantBmm::Align(nTileActual, X2PG_BLOCK_CUBE);
            const uint64_t tileK32Blocks = DequantBmm::CeilDiv(kTileLen, X2PG_C0_BYTES);
            const uint64_t k32BlockStart = kTileStart / X2PG_C0_BYTES;
            dataCopyParams.blockCount = tileK32Blocks;
            dataCopyParams.blockLen = tileNAlign16 * X2PG_C0_BYTES;
            dataCopyParams.srcStride = (gmNAlign16 - tileNAlign16) * X2PG_C0_BYTES;
            dataCopyParams.dstStride = 0; // L1 packs the copied N rows without an extra gap.
            // Byte offset: batch NZ matrix + K32 strip + N row inside the strip.
            gmOff = batchBOffset * gmNAlign16 * gmKAlign32 +
                    k32BlockStart * gmNAlign16 * X2PG_C0_BYTES + nStart * X2PG_C0_BYTES;
        } else {
            // B[K,N] NZ: N32 strips; GM pads K to 16, while L1 pads K to 32 for LoadData.
            const uint64_t gmKAlign16 = DequantBmm::Align(k_, X2PG_BLOCK_CUBE);
            const uint64_t gmNAlign32 = DequantBmm::Align(n_, X2PG_C0_BYTES);
            const uint64_t tileKAlign16 = DequantBmm::Align(kTileLen, X2PG_BLOCK_CUBE);
            const uint64_t l1KAlign32 = DequantBmm::Align(kTileLen, X2PG_C0_BYTES);
            const uint64_t tileN32Blocks = DequantBmm::CeilDiv(nTileActual, X2PG_C0_BYTES);
            const uint64_t n32BlockStart = nStart / X2PG_C0_BYTES;
            dataCopyParams.blockCount = tileN32Blocks;
            dataCopyParams.blockLen = tileKAlign16 * X2PG_C0_BYTES;
            dataCopyParams.srcStride = (gmKAlign16 - tileKAlign16) * X2PG_C0_BYTES;
            dataCopyParams.dstStride = l1KAlign32 - tileKAlign16;
            // Byte offset: batch NZ matrix + N32 strip + K row inside the strip.
            gmOff = batchBOffset * gmKAlign16 * gmNAlign32 +
                    n32BlockStart * gmKAlign16 * X2PG_C0_BYTES + kTileStart * X2PG_C0_BYTES;
        }
        // dstStride reserves gaps between strips; it does not zero-fill those gaps.
        AscendC::DataCopyPad(bL1U8, bGmU8[gmOff], dataCopyParams, padParams);
    }

    // Scale row of group g for the n-window lands in the L1 scale slot of the current L1 half
    // (uint64 row, 8 bytes per column, one row per group; the L1 tile carries both tiles' scale).
    // The consuming FixPipe releases the slot with FIX_MTE2 at the group end; the MTE2_FIX
    // self-pair is the landing barrier (cmct CopyX2ScaleInL1 verbatim).
    __aicore__ inline void CopyScale1L1(uint64_t batchBOffset, uint32_t nStart, uint32_t nActual, uint64_t g,
                                        uint16_t l1Buf, uint32_t slot)
    {
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(slot);
        AscendC::DataCopyPadParams padParams;
        const uint64_t gmOff = batchBOffset * groupCount_ * n_ + g * n_ + nStart;
        // nActual is 32-mult, so nActual * sizeof(uint64_t) rows are 32B-aligned.
        AscendC::DataCopyPad(scaleL1Local_[L1ScaleOff(l1Buf, slot)], scaleGm_[gmOff],
                             AscendC::DataCopyParams{1, static_cast<uint16_t>(nActual * sizeof(uint64_t)), 0, 0},
                             padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_FIX>(slot);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_FIX>(slot);
    }

    // Per-group compute: scale load, k-chunk MMADs with L0 double buffering, group-end C310 FixPipe
    // into the ring slot, cross-core handshake. N1: the group always re-initialises its L0C half
    // (cmatrixInitVal on chunk 0) -- integer partials of different scale groups never merge.
    __aicore__ inline void ProcessOneGroup(uint64_t batchBOffset, uint32_t nStart, uint32_t nTileActual,
                                           uint32_t mTileActual, uint32_t mActual, uint64_t kTileStart,
                                           uint32_t kTileLen, uint16_t l1Buf, uint64_t l1M0BlockOff, uint64_t g,
                                           uint32_t ringSlot, const AscendC::GlobalTensor<GroupOutType>& ringGm)
    {
        // This group's K span inside the tile (host invariant: non-empty for every g in range).
        const uint64_t kGroupStart = g * groupSizeK_;
        const uint64_t kSpanStart = kGroupStart > kTileStart ? kGroupStart : kTileStart;
        const uint64_t kSpanEnd = AscendC::Std::min(kTileStart + kTileLen,
                                                    AscendC::Std::min(kGroupStart + groupSizeK_, k_));
        const uint64_t kChunkLen = kSpanEnd - kSpanStart;
        const uint64_t chunkCnt = DequantBmm::CeilDiv(kChunkLen, baseK_);
        // dbL0C is a buffer count: alternate only for 2; a single buffer always uses L0C base.
        const uint64_t l0cSlot = (dbL0c_ == 2) ? (g & 1) : 0;

        CopyScale1L1(batchBOffset, nStart, nTileActual, g, l1Buf, ringSlot);

#if QBMM_X2PG_DEBUG
        const bool debugFirstFrame = !debugSampled_ && AscendC::GetBlockIdx() == 0 &&
                                     kTileStart == 0 && l1M0BlockOff == 0 && g == 0;
        debugSampled_ = debugSampled_ || debugFirstFrame;
        if (debugFirstFrame) {
            // At most 128 products. For the basic G=K=128 case this is the complete y[0,0] dot.
            // This scalar GM reference bypasses CopyA/CopyB, LoadData and MMAD.
            const uint32_t debugK = static_cast<uint32_t>(AscendC::Std::min(kSpanEnd, uint64_t{128}));
            int32_t referenceDot = 0;
            const uint64_t bBatchOff = TPL_BTRANS ?
                batchBOffset * DequantBmm::Align(n_, X2PG_BLOCK_CUBE) * DequantBmm::Align(k_, X2PG_C0_BYTES) :
                batchBOffset * DequantBmm::Align(k_, X2PG_BLOCK_CUBE) * DequantBmm::Align(n_, X2PG_C0_BYTES);
            for (uint32_t kk = 0; kk < debugK; ++kk) {
                // Frame 0 has batchAOffset=mStart=nStart=0; only the first dot is sampled.
                const uint64_t bIndex = TPL_BTRANS ?
                    (kk / X2PG_C0_BYTES) * DequantBmm::Align(n_, X2PG_BLOCK_CUBE) * X2PG_C0_BYTES +
                        nStart * X2PG_C0_BYTES + kk % X2PG_C0_BYTES :
                    (nStart / X2PG_C0_BYTES) * DequantBmm::Align(k_, X2PG_BLOCK_CUBE) * X2PG_C0_BYTES +
                        static_cast<uint64_t>(kk) * X2PG_C0_BYTES;
                referenceDot += static_cast<int32_t>(aGm_.GetValue(kk)) *
                                static_cast<int32_t>(bGm_.GetValue(bBatchOff + bIndex));
            }
            const uint64_t scaleBits = scaleGm_.GetValue(batchBOffset * groupCount_ * n_ + nStart);
            AscendC::PRINTF("[X2PG][AIC reference] sampledK=%u groupK=%lu dot00=%d scaleBits=%lu\n",
                            debugK, kSpanEnd, referenceDot, scaleBits);
            AscendC::PRINTF("[X2PG][AIC frame] M=%u N=%u chunkCnt=%lu L0Cslot=%lu ringSlot=%u\n",
                            mActual, nTileActual, chunkCnt, l0cSlot, ringSlot);
        }
#endif
#if QBMM_X2PG_DEBUG && X2PG_CV_FUSION_ONLY
        if (debugFirstFrame) {
            // Confirm M->S works before any MMAD, with only the initial L0 credits preceding it.
            AscendC::PRINTF("[X2PG][AIC M prologue wait] M->S begin\n");
            X2pgDebugSyncToScalar<AscendC::HardEvent::M_S>();
            AscendC::PRINTF("[X2PG][AIC M prologue done] M->S complete, FIX_M gate begin\n");
        }
#endif
        // L0C slot gate: wait for the previous Fixpipe on this slot before the first MMAD.
        // The slot belongs to this group until its own Fixpipe finishes reading.
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(l0cSlot);
#if QBMM_X2PG_DEBUG && X2PG_CV_FUSION_ONLY
        if (debugFirstFrame) {
            // FIX_M waits on the M pipe; M->S confirms that this gate has actually retired.
            X2pgDebugSyncToScalar<AscendC::HardEvent::M_S>();
            AscendC::PRINTF("[X2PG][AIC L0C ready] slot=%lu FIX_M gate complete\n", l0cSlot);
        }
#endif
        for (uint64_t ci = 0; ci < chunkCnt; ++ci) {
            const uint64_t curKL0 = AscendC::Std::min(baseK_, kChunkLen - ci * baseK_);
            const uint64_t chunkKOffInTile = (kSpanStart - kTileStart) + ci * baseK_;
            const uint16_t l0Half = ci & 1;
            const uint64_t l0AOff = l0Half * l0AHalfElems_;
            const uint64_t l0BOff = l0Half * l0BHalfElems_;
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + l0Half); // L0 half free for reload
            CopyInL0A(mActual, mTileActual, kTileLen, curKL0, chunkKOffInTile, l1Buf, l1M0BlockOff, l0AOff);
            CopyInL0B(nTileActual, kTileLen, curKL0, chunkKOffInTile, l1Buf, l0BOff);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Half);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Half);
#if QBMM_X2PG_DEBUG && X2PG_CV_FUSION_ONLY
            if (debugFirstFrame) {
                // This fence covers the L0 reuse gate, both LoadData calls and MTE1_M.
                AscendC::PRINTF("[X2PG][AIC L0 load wait] ci=%lu MTE1_M gate begin\n", ci);
                X2pgDebugSyncToScalar<AscendC::HardEvent::M_S>();
                AscendC::PRINTF("[X2PG][AIC L0 load done] ci=%lu Aoff=%lu Boff=%lu K=%lu\n",
                                ci, l0AOff, l0BOff, curKL0);
            }
#endif

            AscendC::MmadParams mmadParams;
            mmadParams.m = mActual; // raw actual (checker invariants M%16 / N%32 kill the tails)
            mmadParams.n = nTileActual;
            mmadParams.k = curKL0;
            mmadParams.disableGemv = true;
            mmadParams.cmatrixSource = false; // 3-arg Mmad, no bias (F4: bias lives on the AIV)
            // Single-buffer UnitFlag retains the block until the final chunk hands it to Fixpipe.
            mmadParams.unitFlag = (dbL0c_ == 2) ? 0 : (ci + 1 == chunkCnt ? X2PG_FINAL_ACCUMULATION
                                                                        : X2PG_NON_FINAL_ACCUMULATION);
            mmadParams.cmatrixInitVal = (ci == 0); // per-GROUP init (N1), chunks accumulate within
            AscendC::Mmad(c1Local_[l0cSlot * l0cHalfElems_], aL0Local_[l0AOff], bL0Local_[l0BOff],
                         mmadParams);
#if QBMM_X2PG_DEBUG && X2PG_CV_FUSION_ONLY
            if (debugFirstFrame) {
                // All preconditions were fenced above. The returned L0 credit is issued AFTER
                // this wait, separating actual MMAD completion from credit-release problems.
                AscendC::PRINTF("[X2PG][AIC MMAD instruction wait] ci=%lu M=%u N=%u K=%lu unitFlag=%u\n",
                                ci, mActual, nTileActual, curKL0, static_cast<uint32_t>(mmadParams.unitFlag));
                X2pgDebugSyncToScalar<AscendC::HardEvent::M_S>();
                AscendC::PRINTF("[X2PG][AIC MMAD instruction done] ci=%lu\n", ci);
            }
#endif
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + l0Half); // L0 half consumable again
        }

#if QBMM_X2PG_DEBUG && X2PG_CV_FUSION_ONLY
        if (debugFirstFrame) {
            AscendC::PRINTF("[X2PG][AIC L0 release wait] M->S begin\n");
            X2pgDebugSyncToScalar<AscendC::HardEvent::M_S>();
            AscendC::PRINTF("[X2PG][AIC L0 release done] M->S complete\n");
        }
#endif
        // Group end: FixPipe the dequantized FP16 block into the ring slot (ringSlot == g & 1).
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(l0cSlot);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(l0cSlot); // all MMAD writes landed in L0C
#if QBMM_X2PG_DEBUG && QBMM_X2PG_DUMP_L0C
        if (debugFirstFrame) {
            // Raw L0C storage, not ND row order. Its first element is the first dot product.
            PipeBarrier<PIPE_ALL>();
            AscendC::PRINTF("[X2PG][AIC MMAD] desc=1201, first raw L0C values\n");
            AscendC::DumpTensor(c1Local_[l0cSlot * l0cHalfElems_], 1201, 16);
        }
#endif
        X2pgWaitCvFlag<PIPE_MTE2, PIPE_FIX>(X2PG_VEC2CUBE_FLAG + ringSlot); // slot free (D7)
        AscendC::FixpipeParamsC310 intriParams;
        intriParams.nSize = nTileActual;
        intriParams.mSize = mActual;
        intriParams.dstStride = nTileActual; // ring slot rows are packed (32B-mult rows)
        intriParams.srcStride = DequantBmm::Align(mActual, X2PG_BLOCK_CUBE);
        intriParams.quantPre = QuantMode_t::VDEQF16; // L0C is int32, output dtype is half (cmct verbatim)
        intriParams.unitFlag = (dbL0c_ == 2) ? 0 : X2PG_FINAL_ACCUMULATION; // release single-buffer UnitFlag
        intriParams.params = {1, 1, 1};
#if QBMM_X2PG_DEBUG && X2PG_CV_FUSION_ONLY
        if (debugFirstFrame) {
            AscendC::PRINTF("[X2PG][Fixpipe params] M=%u N=%u srcStride=%u dstStride=%u quantPre=%u unitFlag=%u\n",
                            mActual, nTileActual, static_cast<uint32_t>(intriParams.srcStride),
                            intriParams.dstStride, static_cast<uint32_t>(intriParams.quantPre),
                            static_cast<uint32_t>(intriParams.unitFlag));
            AscendC::PRINTF("[X2PG][Fixpipe address] gmDst=%lu l0cByteOff=%lu scaleL1ByteOff=%lu slotBytes=%lu\n",
                            reinterpret_cast<uint64_t>(ringGm[ringSlot * ringSlotHalfs_].GetPhyAddr()),
                            l0cSlot * l0cHalfElems_ * sizeof(AccType),
                            L1ScaleOff(l1Buf, ringSlot) * sizeof(uint64_t),
                            ringSlotHalfs_ * sizeof(GroupOutType));
            // The compiler wrapper already passes the user workspace. Compare it with
            // the system allocation base before touching GM; host must budget this prefix.
            const uint64_t sysWorkspaceAddr = reinterpret_cast<uint64_t>(GetSysWorkSpacePtr());
            const uint64_t userWorkspaceAddr = reinterpret_cast<uint64_t>(user1_);
            const uint64_t ringBytes = ringPerCoreHalfs_ * sizeof(GroupOutType) * AscendC::GetBlockNum();
            AscendC::PRINTF("[X2PG][workspace bounds] sys=%lu user=%lu offset=%lu reserved=%lu ringBytes=%lu required=%lu\n",
                            sysWorkspaceAddr, userWorkspaceAddr,
                            userWorkspaceAddr >= sysWorkspaceAddr ? userWorkspaceAddr - sysWorkspaceAddr : 0,
                            static_cast<uint64_t>(AscendC::RESERVED_WORKSPACE), ringBytes,
                            static_cast<uint64_t>(AscendC::RESERVED_WORKSPACE) + ringBytes);
            // Validate FIX->S and the preceding scale/MMAD/ring gates BEFORE any transfer.
            AscendC::PRINTF("[X2PG][AIC FIX preflight wait] FIX->S before transfers\n");
            X2pgDebugSyncToScalar<AscendC::HardEvent::FIX_S>();
            AscendC::PRINTF("[X2PG][AIC FIX preflight done] FIX pipeline ready\n");
            // Probe the base L0C->GM path before enabling tensor dequantization. Borrow ONLY
            // the current acquired slot, and skip when an int32 tile would exceed its capacity.
            // The normal half Fixpipe below overwrites this scratch data before notifying AIV.
            const uint64_t rawBytes = static_cast<uint64_t>(mActual) * nTileActual * sizeof(AccType);
            if (rawBytes <= ringSlotHalfs_ * sizeof(GroupOutType)) {
                auto rawGm = ringGm[ringSlot * ringSlotHalfs_].template ReinterpretCast<AccType>();
                // This confirms scalar access to the acquired slot, not DMA access. Clean the
                // scalar cache line before and after the probe so later DMA samples stay fresh.
                constexpr AccType gmProbe = static_cast<AccType>(0x12345678);
                AscendC::PRINTF("[X2PG][AIC GM probe begin] scalar write/read\n");
                rawGm.SetValue(0, gmProbe);
                AscendC::PRINTF("[X2PG][AIC GM probe store submitted] DCCI begin\n");
                AscendC::DataCacheCleanAndInvalid<AccType, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                                AscendC::DcciDst::CACHELINE_OUT>(rawGm);
                AscendC::PRINTF("[X2PG][AIC GM probe DCCI submitted] DDR barrier begin\n");
                AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
                AscendC::PRINTF("[X2PG][AIC GM probe DDR done] scalar read begin\n");
                const AccType gmProbeActual = rawGm.GetValue(0);
                AscendC::PRINTF("[X2PG][AIC GM probe done] value=%d expected=%d\n",
                                static_cast<int32_t>(gmProbeActual), static_cast<int32_t>(gmProbe));
                AscendC::DataCacheCleanAndInvalid<AccType, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                                AscendC::DcciDst::CACHELINE_OUT>(rawGm);
                // NZ bypasses NZ2ND. Its dstStride is in 32-byte blocks, not ND elements.
                const uint64_t nzRows = DequantBmm::Align(mActual, X2PG_BLOCK_CUBE);
                const uint64_t nzBytes = nzRows * DequantBmm::Align(nTileActual, X2PG_BLOCK_CUBE) * sizeof(AccType);
                if (nzBytes <= ringSlotHalfs_ * sizeof(GroupOutType)) {
                    AscendC::FixpipeParamsC310<AscendC::CO2Layout::NZ> nzParams;
                    nzParams.nSize = nTileActual;
                    nzParams.mSize = mActual;
                    nzParams.srcStride = intriParams.srcStride;
                    nzParams.dstStride = nzRows * X2PG_BLOCK_CUBE * sizeof(AccType) / X2PG_C0_BYTES;
                    nzParams.quantPre = QuantMode_t::NoQuant;
                    nzParams.unitFlag = 0;
                    AscendC::PRINTF("[X2PG][AIC raw NZ Fixpipe wait] dstStrideBlocks32B=%u bytes=%lu\n",
                                    nzParams.dstStride, nzBytes);
                    AscendC::Fixpipe<AccType, AccType, AscendC::CFG_NZ>(
                        rawGm, c1Local_[l0cSlot * l0cHalfElems_], nzParams);
                    X2pgDebugSyncToScalar<AscendC::HardEvent::FIX_S>();
                    AscendC::DataCacheCleanAndInvalid<AccType, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                                    AscendC::DcciDst::CACHELINE_OUT>(rawGm);
                    AscendC::PRINTF("[X2PG][AIC raw NZ Fixpipe done] dot00=%d\n",
                                    static_cast<int32_t>(rawGm.GetValue(0)));
                }
                auto rawParams = intriParams;
                rawParams.quantPre = QuantMode_t::NoQuant;
                rawParams.deqScalar = 0;
                rawParams.unitFlag = 0; // do not change the UnitFlag bits needed by the real Fixpipe
                AscendC::PRINTF("[X2PG][AIC raw ND Fixpipe wait] int32->int32 begin, bytes=%lu\n", rawBytes);
                AscendC::Fixpipe(rawGm, c1Local_[l0cSlot * l0cHalfElems_], rawParams);
                X2pgDebugSyncToScalar<AscendC::HardEvent::FIX_S>();
                AscendC::DataCacheCleanAndInvalid<AccType, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                                AscendC::DcciDst::CACHELINE_OUT>(rawGm);
                AscendC::PRINTF("[X2PG][AIC raw ND Fixpipe done] dot00=%d\n",
                                static_cast<int32_t>(rawGm.GetValue(0)));
            } else {
                AscendC::PRINTF("[X2PG][AIC raw Fixpipe skipped] int32 tile exceeds ring slot\n");
            }
            AscendC::PRINTF("[X2PG][AIC quant Fixpipe begin] L1 scale -> FB -> half GM\n");
        }
#endif
        AscendC::Fixpipe(ringGm[ringSlot * ringSlotHalfs_], c1Local_[l0cSlot * l0cHalfElems_],
                         scaleL1Local_[L1ScaleOff(l1Buf, ringSlot)], intriParams);
        X2pgSetCvFlag<PIPE_FIX, PIPE_MTE2>(X2PG_CUBE2VEC_FLAG + ringSlot);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(l0cSlot); // L0C slot free for its next group
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(ringSlot); // scale slot reloadable at g + 2
#if QBMM_X2PG_DEBUG && X2PG_CV_FUSION_ONLY
        if (debugFirstFrame) {
            AscendC::PRINTF("[X2PG][AIC Fixpipe wait] FIX->S begin\n");
            X2pgDebugSyncToScalar<AscendC::HardEvent::FIX_S>();
            AscendC::PRINTF("[X2PG][AIC Fixpipe done] FIX->S complete\n");
        }
#endif
    }

    // cmct CopyInL0A (non-transA branch) with the m0 half slice (m1-row start/width) and the chunk
    // K offset relative to the CURRENT L1 tile. All offsets in L1/L0 elements (int8: 1 B).
    __aicore__ inline void CopyInL0A(uint32_t mActual, uint32_t mTileActual, uint32_t kTileLen, uint64_t curKL0,
                                     uint64_t chunkKOffInTile, uint16_t l1Buf, uint64_t l1M0BlockOff,
                                     uint64_t l0Off)
    {
        AscendC::LoadData2DParamsV2 loadDataParams;
        const uint64_t mStep = DequantBmm::CeilDiv(mActual, X2PG_BLOCK_CUBE);
        loadDataParams.mStartPosition = l1M0BlockOff;
        loadDataParams.kStartPosition = chunkKOffInTile / X2PG_C0_BYTES; // exact: chunk offsets are 32-mult
        loadDataParams.mStep = mStep;
        loadDataParams.kStep = DequantBmm::CeilDiv(curKL0, X2PG_C0_BYTES);
        loadDataParams.srcStride = DequantBmm::CeilDiv(mTileActual, X2PG_BLOCK_CUBE); // full-M1 row stride
        loadDataParams.dstStride = mStep;
        loadDataParams.ifTranspose = false;
        AscendC::LoadData(aL0Local_[l0Off], aL1Local_[L1TileAOff(l1Buf)], loadDataParams);
    }

    // Copy B from its L1 NZ layout to L0B ZN. LoadData M/K fields describe the source axes,
    // not necessarily the logical matmul M/K axes. K chunk offsets are relative to this L1 tile.
    __aicore__ inline void CopyInL0B(uint32_t nActual, uint32_t kTileLen, uint64_t curKL0,
                                     uint64_t chunkKOffInTile, uint16_t l1Buf, uint64_t l0Off)
    {
        AscendC::LoadData2DParamsV2 loadDataParams;
        const uint64_t nBlocks16 = DequantBmm::CeilDiv(nActual, X2PG_BLOCK_CUBE);
        if constexpr (TPL_BTRANS) {
            // Source B[N,K]: LoadData M advances N16 rows; LoadData K advances K32 blocks.
            const uint64_t kChunkStartBlock32 = chunkKOffInTile / X2PG_C0_BYTES;
            const uint64_t kChunkBlocks32 = DequantBmm::CeilDiv(curKL0, X2PG_C0_BYTES);
            loadDataParams.mStartPosition = 0;
            loadDataParams.kStartPosition = kChunkStartBlock32;
            loadDataParams.mStep = nBlocks16;
            loadDataParams.kStep = kChunkBlocks32;
            loadDataParams.srcStride = nBlocks16;
            loadDataParams.dstStride = nBlocks16;
            loadDataParams.ifTranspose = false;
            AscendC::LoadData(bL0Local_[l0Off], bL1Local_[L1TileBOff(l1Buf)], loadDataParams);
        } else {
            // Source B[K,N]: LoadData M advances K16 rows; LoadData K advances N32 blocks.
            const uint64_t kChunkStartBlock16 = chunkKOffInTile / X2PG_BLOCK_CUBE;
            const uint64_t kChunkBlocks16 = DequantBmm::CeilDiv(curKL0, X2PG_BLOCK_CUBE);
            const uint64_t nBlocks32 = DequantBmm::CeilDiv(nActual, X2PG_C0_BYTES);
            // CopyB1Tile reserves K32-aligned rows; this pitch is measured in 512B fractals.
            const uint64_t l1KStrideFractals = DequantBmm::Align(kTileLen, X2PG_C0_BYTES) / X2PG_BLOCK_CUBE;
            loadDataParams.mStartPosition = kChunkStartBlock16;
            loadDataParams.kStartPosition = 0;
            if ((nBlocks16 & 1) == 0) {
                loadDataParams.mStep = DequantBmm::Align(kChunkBlocks16, X2PG_B8_MIN_STEP);
            } else {
                loadDataParams.mStep = X2PG_B8_MIN_STEP;
            }
            loadDataParams.kStep = nBlocks32;
            loadDataParams.srcStride = l1KStrideFractals;
            loadDataParams.dstStride = nBlocks16;
            loadDataParams.ifTranspose = true;
            AscendC::LoadData(bL0Local_[l0Off], bL1Local_[L1TileBOff(l1Buf)], loadDataParams);
            if ((nBlocks16 & 1) != 0) {
                // Never taken under the checker N%32==0 invariant: N16 block count is even.
                // One step reads 2 K16 blocks and advances one K32 L0B row.
                // Finish the previous MTE1 load before issuing the next possibly overlapping write.
                PipeBarrier<PIPE_MTE1>();
                const uint64_t loadTimes = DequantBmm::CeilDiv(kChunkBlocks16, X2PG_B8_MIN_STEP);
                for (uint16_t i = 1; i < loadTimes; i++) {
                    loadDataParams.mStartPosition = X2PG_B8_MIN_STEP * i + kChunkStartBlock16;
                    // One L0B K32 row contains nBlocks16 fractals (16 * 32 int8 elements each).
                    AscendC::LoadData(bL0Local_[l0Off + i * nBlocks16 * X2PG_BLOCK_CUBE * X2PG_C0_BYTES],
                                      bL1Local_[L1TileBOff(l1Buf)], loadDataParams);
                    PipeBarrier<PIPE_MTE1>();
                }
            }
        }
    }

    // L1 half layout (byte offsets; the host budget guarantees A + B + 2 scale rows fit in L1/2):
    //   [A tile: baseM x kAL1][B tile: baseN x kAL1][scale slot0: baseN x 8][scale slot1: baseN x 8]
    __aicore__ inline uint64_t L1TileAOff(uint16_t l1Buf) const
    {
        return static_cast<uint64_t>(l1Buf) * (TOTAL_L1_SIZE >> 1);
    }
    __aicore__ inline uint64_t L1TileBOff(uint16_t l1Buf) const
    {
        return L1TileAOff(l1Buf) + baseM_ * kAL1_;
    }
    __aicore__ inline uint64_t L1ScaleOff(uint16_t l1Buf, uint32_t slot) const
    {
        // uint64-element offset; /8 is exact because kAL1 is 64-aligned.
        return (L1TileBOff(l1Buf) + baseN_ * kAL1_) / sizeof(uint64_t) + static_cast<uint64_t>(slot) * baseN_;
    }

    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData_ = nullptr;
    AscendC::GlobalTensor<AType> aGm_;
    AscendC::GlobalTensor<BType> bGm_;
    AscendC::GlobalTensor<ScaleType> scaleGm_;
    GM_ADDR user1_ = nullptr;
    uint64_t m_ = 0;
    uint64_t n_ = 0;
    uint64_t k_ = 0;
    uint64_t baseM_ = 0;
    uint64_t baseN_ = 0;
    uint64_t baseK_ = 0;
    uint64_t kAL1_ = 0;
    uint64_t groupSizeK_ = 0;
    uint64_t groupCount_ = 0;
    uint32_t batchC_ = 0;
    uint8_t dbL0c_ = 0;
    uint64_t m0Size_ = 0;
    uint64_t l0AHalfElems_ = 0; // A slot: m0Size_ * baseK_ elements, not physical L0A / 2.
    uint64_t l0BHalfElems_ = 0; // B slot: baseN_ * baseK_ elements, not physical L0B / 2.
    uint64_t l0cHalfElems_ = 0;
    uint64_t ringSlotHalfs_ = 0;
    uint64_t ringPerCoreHalfs_ = 0;

#if QBMM_X2PG_DEBUG
    bool debugSampled_ = false;
#endif
    AscendC::LocalTensor<AType> aL0Local_{AscendC::TPosition::A2, 0, AscendC::TOTAL_L0A_SIZE};
    AscendC::LocalTensor<BType> bL0Local_{AscendC::TPosition::B2, 0, AscendC::TOTAL_L0B_SIZE};
    AscendC::LocalTensor<AccType> c1Local_{AscendC::TPosition::CO1, 0, TOTAL_L0C_SIZE / sizeof(AccType)};
    AscendC::LocalTensor<AType> aL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
    AscendC::LocalTensor<BType> bL1Local_{AscendC::TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
    AscendC::LocalTensor<uint64_t> scaleL1Local_{AscendC::TPosition::A1, 0,
                                                 AscendC::TOTAL_L1_SIZE / sizeof(uint64_t)};
    // Fusion-only additions. Original Process() and memory/compute helpers stay above.
    // The controller reuses the private helpers in their original declaration order.
    template <typename, typename, typename, typename, typename, typename, typename, bool>
    friend class QuantBatchMatmulV3X2PerGroup;

public:
    __aicore__ inline void BeginProcess()
    {
        // ---- prologue: the op instance runs exactly one Process, so the pre-sets that block-based
        // templates put in their constructor live here; every id is drained at the end ----
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_L1_BUF_0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_L1_BUF_1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_SCALE_SLOT_0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_SCALE_SLOT_1);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_1);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(X2PG_L0C_HALF_0);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(X2PG_L0C_HALF_1);
        AscendC::SetMMLayoutTransform(true); // column-first fixpipe_l0c2out (cmct verbatim)
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        aGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        bGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        scaleGm_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
#endif
    }

    __aicore__ inline void EndProcess()
    {
        // ---- end drains: each prologue pre-set is closed exactly once (F27/S3) ----
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_L1_BUF_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(X2PG_L1_BUF_1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_SCALE_SLOT_0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(X2PG_SCALE_SLOT_1);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(X2PG_L0_REUSE_EVENT_BASE + X2PG_L0_HALF_1);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(X2PG_L0C_HALF_0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(X2PG_L0C_HALF_1);
        X2pgWaitCvFlag<PIPE_MTE2, PIPE_FIX>(X2PG_VEC2CUBE_FLAG);     // D7 step 3
        X2pgWaitCvFlag<PIPE_MTE2, PIPE_FIX>(X2PG_VEC2CUBE_FLAG + 1); // D7 step 3
        AscendC::SetMMLayoutTransform(false);
    }

};

template <typename GroupOutType, typename ReduceType, typename YType>
class QbmmX2PergroupAiv {
public:
    __aicore__ inline QbmmX2PergroupAiv() {}

    __aicore__ inline void Init(GM_ADDR bias, GM_ADDR y, GM_ADDR user1,
                                const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData,
                                AscendC::TPipe* tPipe)
    {
        tilingData_ = tilingData;
        tPipe_ = tPipe;
        yGm_.SetGlobalBuffer((__gm__ YType*)y);
        user1_ = user1;
        const auto& tt = tilingData->matmulTiling;
        m_ = tt.m;
        n_ = tt.n;
        k_ = tt.k;
        baseM_ = tt.baseM;
        baseN_ = tt.baseN;
        kAL1_ = tt.kAL1;
        groupSizeK_ = tilingData->params.groupSizeK;
        groupCount_ = DequantBmm::CeilDiv(k_, groupSizeK_);
        batchC_ = tilingData->params.batchC;
        // F4/P2 bias contract: the cube path keeps isBias == 0; the only reliable bias presence
        // signal is params.biasDtype == DT_FLOAT (an ABSENT bias input reads INT32 after
        // AnalyzeDtype). The AIV adds it once after the FP32 accumulation of all groups (N3).
        hasBias_ = (tilingData->params.biasDtype == static_cast<uint32_t>(DT_FLOAT));
        if (hasBias_) {
            biasGm_.SetGlobalBuffer((__gm__ float*)bias); // FLOAT bias is FP32 already
        }
        m0Size_ = baseM_ / X2PG_L0_SPLIT;
        m0n0Elems_ = m0Size_ * baseN_;
        ringSlotHalfs_ = m0n0Elems_;
        ringPerCoreHalfs_ = X2PG_DEPTH * m0n0Elems_; // host GetWorkspaceSize reserves this x 2 bytes
        // UB floor plan (byte offsets, element lengths); the host CalcBaseBlock budgets exactly
        //   14 * M0N0 + 4 * N0 bytes  ->  biasU | blockG | castTmp | accUB0 | accUB1
        //                                N0*4 | M0N0*2 | M0N0*4  | M0N0*4 | M0N0*4
        const uint64_t biasUBytes = baseN_ * sizeof(ReduceType);
        const uint64_t blockGBytes = m0n0Elems_ * sizeof(GroupOutType);
        const uint64_t castTmpBytes = m0n0Elems_ * sizeof(ReduceType);
        biasU_ = AscendC::LocalTensor<ReduceType>(AscendC::TPosition::VECCALC, 0, baseN_);
        blockG_ = AscendC::LocalTensor<GroupOutType>(AscendC::TPosition::VECCALC, biasUBytes, m0n0Elems_);
        castTmp_ = AscendC::LocalTensor<ReduceType>(AscendC::TPosition::VECCALC, biasUBytes + blockGBytes,
                                                    m0n0Elems_);
        accUB_ = AscendC::LocalTensor<ReduceType>(AscendC::TPosition::VECCALC,
                                                  biasUBytes + blockGBytes + castTmpBytes,
                                                  X2PG_L0_SPLIT * m0n0Elems_);
    }

    __aicore__ inline void Process()
    {
        // D7 step 1: pre-release BOTH VEC2CUBE credits before anything else (incl. the idle-core
        // early exit); the AIC drains symmetrically at its Process end.
        CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE2>(X2PG_VEC2CUBE_FLAG);
        CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE2>(X2PG_VEC2CUBE_FLAG + 1);

        const uint64_t mCnt = DequantBmm::CeilDiv(m_, baseM_);
        const uint64_t nCnt = DequantBmm::CeilDiv(n_, baseN_);
        const uint64_t tileCnt = static_cast<uint64_t>(batchC_) * mCnt * nCnt;
        const uint32_t businessId = AscendC::GetBlockIdx() / DequantBmm::GetTaskRation();
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint64_t kL1TileCnt = DequantBmm::CeilDiv(k_, kAL1_);
        AscendC::GlobalTensor<GroupOutType> ringGm;
        ringGm.SetGlobalBuffer((__gm__ GroupOutType*)(user1_ + static_cast<uint64_t>(businessId) *
                                                                    ringPerCoreHalfs_ * sizeof(GroupOutType)));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        ringGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
#endif

        // Frame replay contract (D7): same tile id decode, same (tile, t, m0, g) nesting AND order
        // as QbmmX2PergroupAic::Process -- every ring slot is consumed before its overwrite.
        for (uint32_t tileIdx = businessId; tileIdx < tileCnt; tileIdx += blockNum) {
            const uint32_t mIdx = tileIdx % mCnt;
            const uint32_t rest = tileIdx / mCnt;
            const uint32_t nIdx = rest % nCnt;
            const uint32_t batchIdx = rest / nCnt;
            const uint64_t mStart = static_cast<uint64_t>(mIdx) * baseM_;
            const uint64_t nStart = static_cast<uint64_t>(nIdx) * baseN_;
            const uint32_t mTileActual =
                static_cast<uint32_t>(AscendC::Std::min(baseM_, m_ >= mStart ? m_ - mStart : 0));
            const uint32_t nTileActual =
                static_cast<uint32_t>(AscendC::Std::min(baseN_, n_ >= nStart ? n_ - nStart : 0));
            const uint32_t m0Cnt = (mTileActual + m0Size_ - 1) / m0Size_;
            const uint64_t yTileOff = (static_cast<uint64_t>(batchIdx) * m_ + mStart) * n_ + nStart;

            // Bias: once per output tile, OUTSIDE the handshake frame (D7 rule 5).
            if (hasBias_) {
                CopyBiasInUB(nTileActual, nStart);
            }

            bool accInit[X2PG_L0_SPLIT] = {false, false}; // m0Cnt <= 2 by construction (mTile <= baseM)
            for (uint64_t t = 0; t < kL1TileCnt; ++t) {
                const uint64_t kTileStart = t * kAL1_;
                const uint32_t kTileLen =
                    static_cast<uint32_t>(AscendC::Std::min(kAL1_, k_ - kTileStart));
                const uint64_t gStart = kTileStart / groupSizeK_;
                const uint64_t gEnd = AscendC::Std::min(DequantBmm::CeilDiv(kTileStart + kTileLen,
                                                                            groupSizeK_),
                                                        groupCount_);
                for (uint32_t m0 = 0; m0 < m0Cnt; ++m0) {
                    const uint32_t mActual = AscendC::Std::min(
                        static_cast<uint64_t>(m0Size_),
                        static_cast<uint64_t>(mTileActual) - m0 * m0Size_);
                    for (uint64_t g = gStart; g < gEnd; ++g) {
                        const uint32_t ringSlot = g & 1;
                        CrossCoreWaitFlag<AIC_SYNC_AIV_MODE, PIPE_MTE2>(X2PG_CUBE2VEC_FLAG + ringSlot);
                        // Block-level P_g read; exact fit, no padding (nActual is 32-mult).
                        AscendC::DataCopyPadParams padParams;
                        AscendC::DataCopyPad(
                            blockG_, ringGm[ringSlot * ringSlotHalfs_],
                            AscendC::DataCopyParams{static_cast<uint16_t>(mActual),
                                                    static_cast<uint16_t>(nTileActual * sizeof(GroupOutType)),
                                                    0, 0},
                            padParams);
                        SyncMte2V();
#if QBMM_X2PG_DEBUG
                        if (businessId == 0 && tileIdx == 0 && t == 0 && g == 0) {
                            AscendC::PRINTF("[X2PG][AIV ring] m0=%u desc=%u rows=%u cols=%u\n",
                                            m0, 1210 + m0, mActual, nTileActual);
                            X2pgDebugPrintLocal(blockG_, 1210 + m0);
                        }
#endif
                        const uint32_t cnt = mActual * nTileActual;
                        // FP16 -> FP32 is exact; MC62 accepts CAST_NONE for this type pair.
                        if (accInit[m0]) {
                            AscendC::Cast(castTmp_, blockG_, AscendC::RoundMode::CAST_NONE, cnt);
                            PipeBarrier<PIPE_V>(); // Add must read the completed FP32 conversion.
                            AscendC::Add(accUB_[m0 * m0n0Elems_], accUB_[m0 * m0n0Elems_], castTmp_, cnt);
                        } else {
                            // First group of this (tile, m0): open the FP32 accumulator.
                            AscendC::Cast(accUB_[m0 * m0n0Elems_], blockG_, AscendC::RoundMode::CAST_NONE, cnt);
                            accInit[m0] = true;
                        }
                        // F27/S1: every access to this slot is retired before the credit returns.
                        PipeBarrier<PIPE_ALL>();
#if QBMM_X2PG_DEBUG
                        if (businessId == 0 && tileIdx == 0 && t == 0 && g == 0) {
                            AscendC::PRINTF("[X2PG][AIV accumulated] m0=%u desc=%u\n", m0, 1220 + m0);
                            X2pgDebugPrintLocal(accUB_[m0 * m0n0Elems_], 1220 + m0);
                        }
#endif
                        CrossCoreSetFlag<AIC_SYNC_AIV_MODE, PIPE_MTE2>(X2PG_VEC2CUBE_FLAG + ringSlot);
                    }
                }
            }

            // All groups of this tile are accumulated: bias once (P2/N3), cast, copy out per m0.
            for (uint32_t m0 = 0; m0 < m0Cnt; ++m0) {
                const uint32_t mActual = AscendC::Std::min(
                    static_cast<uint64_t>(m0Size_),
                    static_cast<uint64_t>(mTileActual) - m0 * m0Size_);
                const uint32_t cnt = mActual * nTileActual;
                if (hasBias_) {
                    AddBiasBroadcast(mActual, nTileActual, m0);
                    PipeBarrier<PIPE_V>(); // Final Cast consumes the bias-adjusted accumulator.
                }
                AscendC::Cast(blockG_, accUB_[m0 * m0n0Elems_], AscendC::RoundMode::CAST_RINT, cnt);
                SyncVMte3();
#if QBMM_X2PG_DEBUG
                if (businessId == 0 && tileIdx == 0) {
                    AscendC::PRINTF("[X2PG][AIV final] m0=%u desc=%u yOffset=%lu\n",
                                    m0, 1230 + m0, yTileOff + static_cast<uint64_t>(m0) * m0Size_ * n_);
                    PipeBarrier<PIPE_ALL>();
                    X2pgDebugPrintLocal(blockG_, 1230 + m0);
                }
#endif
                AscendC::DataCopyExtParams copyParams;
                copyParams.blockCount = mActual;
                copyParams.blockLen = nTileActual * sizeof(YType);
                copyParams.srcStride = 0;
                copyParams.dstStride = (n_ - nTileActual) * sizeof(YType);
                AscendC::DataCopyPad<YType>(yGm_[yTileOff + static_cast<uint64_t>(m0) * m0Size_ * n_],
                                            blockG_, copyParams);
                SyncMte3V();
#if QBMM_X2PG_DEBUG
                if (businessId == 0 && tileIdx == 0) {
                    PipeBarrier<PIPE_ALL>();
                    AscendC::PRINTF("[X2PG][AIV stored] m0=%u desc=%u\n", m0, 1240 + m0);
                    const uint64_t debugYOff = yTileOff + static_cast<uint64_t>(m0) * m0Size_ * n_;
                    for (uint32_t i = 0; i < 8; ++i) {
                        AscendC::PRINTF("[X2PG][sample] desc=%u i=%u value=%f\n", 1240 + m0, i,
                                        static_cast<float>(yGm_.GetValue(debugYOff + i)));
                    }
                }
#endif
            }
        }
        // No end drains on the AIV: the two pre-released credits are consumed by the AIC's drains.
    }

private:
    __aicore__ inline void SyncMte2V()
    {
        const AscendC::TEventID eventId = tPipe_->FetchEventID<AscendC::HardEvent::MTE2_V>();
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventId);
    }

    __aicore__ inline void SyncVMte3()
    {
        const AscendC::TEventID eventId = tPipe_->FetchEventID<AscendC::HardEvent::V_MTE3>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventId);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventId);
    }

    __aicore__ inline void SyncMte3V()
    {
        const AscendC::TEventID eventId = tPipe_->FetchEventID<AscendC::HardEvent::MTE3_V>();
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventId);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventId);
    }

    __aicore__ inline void CopyBiasInUB(uint32_t nActual, uint32_t nStart)
    {
        AscendC::DataCopyPadParams padParams;
        AscendC::DataCopyPad(biasU_, biasGm_[nStart],
                             AscendC::DataCopyParams{1, static_cast<uint16_t>(nActual * sizeof(float)), 0, 0},
                             padParams);
        SyncMte2V();
    }

    // Add the FP32 bias once after all groups: repeat across rows, splitting columns into
    // 256-byte vector repeats. Each repeat reads contiguous blocks and reuses the same bias row.
    __aicore__ inline void AddBiasBroadcast(uint32_t mActual, uint32_t nActual, uint32_t m0)
    {
        constexpr uint32_t elemsPerRepeat = 256 / sizeof(ReduceType); // 64 FP32 elements
        const uint8_t rowStride = static_cast<uint8_t>(nActual * sizeof(ReduceType) / X2PG_C0_BYTES);
        const uint64_t accOffset = static_cast<uint64_t>(m0) * m0n0Elems_;
        for (uint32_t col = 0; col < nActual; col += elemsPerRepeat) {
            const uint32_t width = AscendC::Std::min(nActual - col, elemsPerRepeat);
            AscendC::Add<ReduceType>(accUB_[accOffset + col], accUB_[accOffset + col], biasU_[col],
                                    static_cast<uint64_t>(width), static_cast<uint8_t>(mActual),
                                    AscendC::BinaryRepeatParams(1, 1, 1, rowStride, rowStride, 0));
        }
    }

    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData_ = nullptr;
    AscendC::TPipe* tPipe_ = nullptr;
    AscendC::GlobalTensor<float> biasGm_;
    AscendC::GlobalTensor<YType> yGm_;
    GM_ADDR user1_ = nullptr;
    uint64_t m_ = 0;
    uint64_t n_ = 0;
    uint64_t k_ = 0;
    uint64_t baseM_ = 0;
    uint64_t baseN_ = 0;
    uint64_t kAL1_ = 0;
    uint64_t groupSizeK_ = 0;
    uint64_t groupCount_ = 0;
    uint32_t batchC_ = 0;
    bool hasBias_ = false;
    uint64_t m0Size_ = 0;
    uint64_t m0n0Elems_ = 0;
    uint64_t ringSlotHalfs_ = 0;
    uint64_t ringPerCoreHalfs_ = 0;

    AscendC::LocalTensor<ReduceType> biasU_;
    AscendC::LocalTensor<GroupOutType> blockG_;
    AscendC::LocalTensor<ReduceType> castTmp_;
    AscendC::LocalTensor<ReduceType> accUB_; // two M0N0 halves back to back (m0 * m0n0Elems_)
public:
    // Fusion-only additions. Original Process() and its local accInit remain above.
    // The new traversal owns its own accInit and calls these stages once per frame.
    __aicore__ inline void ReleaseInitialRingCredits()
    {
        // D7 step 1: pre-release both slots.  The AIC drains the two final credits at Process end.
        X2pgSetCvFlag<PIPE_MTE2, PIPE_FIX>(X2PG_VEC2CUBE_FLAG);
        X2pgSetCvFlag<PIPE_MTE2, PIPE_FIX>(X2PG_VEC2CUBE_FLAG + 1);
    }

    __aicore__ inline void PrepareOutputTile(uint32_t nTileActual, uint64_t nStart)
    {
        if (hasBias_) {
            CopyBiasInUB(nTileActual, nStart);
        }
    }

    __aicore__ inline void AccumulateGroupFromRing(uint32_t mActual, uint32_t nTileActual, uint32_t m0,
                                           uint32_t ringSlot,
                                           const AscendC::GlobalTensor<GroupOutType>& ringGm,
                                           uint32_t businessId, uint32_t tileIdx, uint64_t t, uint64_t g,
                                           bool (&accInit)[X2PG_L0_SPLIT])
    {
        X2pgWaitCvFlag<PIPE_FIX, PIPE_MTE2>(X2PG_CUBE2VEC_FLAG + ringSlot);
        AscendC::DataCopyPadParams padParams;
        AscendC::DataCopyPad(
            blockG_, ringGm[ringSlot * ringSlotHalfs_],
            AscendC::DataCopyParams{static_cast<uint16_t>(mActual),
                                    static_cast<uint16_t>(nTileActual * sizeof(GroupOutType)), 0, 0},
            padParams);
        SyncMte2V();
#if QBMM_X2PG_DEBUG
        if (businessId == 0 && tileIdx == 0 && t == 0 && g == 0) {
            AscendC::PRINTF("[X2PG][AIV ring] m0=%u desc=%u rows=%u cols=%u\n",
                            m0, 1210 + m0, mActual, nTileActual);
            X2pgDebugPrintLocal(blockG_, 1210 + m0);
        }
#endif
        const uint32_t cnt = mActual * nTileActual;
        // FP16 -> FP32 is exact; MC62 accepts CAST_NONE for this type pair.
        if (accInit[m0]) {
            AscendC::Cast(castTmp_, blockG_, AscendC::RoundMode::CAST_NONE, cnt);
            PipeBarrier<PIPE_V>(); // Add must read the completed FP32 conversion.
            AscendC::Add(accUB_[m0 * m0n0Elems_], accUB_[m0 * m0n0Elems_], castTmp_, cnt);
        } else {
            AscendC::Cast(accUB_[m0 * m0n0Elems_], blockG_, AscendC::RoundMode::CAST_NONE, cnt);
            accInit[m0] = true;
        }
#if QBMM_X2PG_DEBUG
        if (businessId == 0 && tileIdx == 0 && t == 0 && g == 0) {
            AscendC::PRINTF("[X2PG][AIV vector wait] m0=%u V->S begin\n", m0);
            X2pgDebugSyncToScalar<AscendC::HardEvent::V_S>();
            AscendC::PRINTF("[X2PG][AIV barrier] m0=%u vector done, PIPE_ALL begin\n", m0);
        }
#endif
        PipeBarrier<PIPE_ALL>();
#if QBMM_X2PG_DEBUG
        if (businessId == 0 && tileIdx == 0 && t == 0 && g == 0) {
            AscendC::PRINTF("[X2PG][AIV accumulated] m0=%u desc=%u\n", m0, 1220 + m0);
            X2pgDebugPrintLocal(accUB_[m0 * m0n0Elems_], 1220 + m0);
        }
#endif
        X2pgSetCvFlag<PIPE_MTE2, PIPE_FIX>(X2PG_VEC2CUBE_FLAG + ringSlot);
    }

    __aicore__ inline void FinalizeAndStoreOutputTile(uint32_t mTileActual, uint32_t nTileActual, uint32_t m0Cnt,
                                      uint32_t batchIdx, uint64_t mStart, uint64_t nStart,
                                      uint32_t businessId, uint32_t tileIdx)
    {
        const uint64_t yTileOff = (static_cast<uint64_t>(batchIdx) * m_ + mStart) * n_ + nStart;
        for (uint32_t m0 = 0; m0 < m0Cnt; ++m0) {
            const uint32_t mActual = AscendC::Std::min(
                static_cast<uint64_t>(m0Size_), static_cast<uint64_t>(mTileActual) - m0 * m0Size_);
            const uint32_t cnt = mActual * nTileActual;
            if (hasBias_) {
                AddBiasBroadcast(mActual, nTileActual, m0);
                PipeBarrier<PIPE_V>(); // Final Cast consumes the bias-adjusted accumulator.
            }
            AscendC::Cast(blockG_, accUB_[m0 * m0n0Elems_], AscendC::RoundMode::CAST_RINT, cnt);
            SyncVMte3();
#if QBMM_X2PG_DEBUG
            if (businessId == 0 && tileIdx == 0) {
                AscendC::PRINTF("[X2PG][AIV final] m0=%u desc=%u yOffset=%lu\n",
                                m0, 1230 + m0, yTileOff + static_cast<uint64_t>(m0) * m0Size_ * n_);
                PipeBarrier<PIPE_ALL>();
                X2pgDebugPrintLocal(blockG_, 1230 + m0);
            }
#endif
            AscendC::DataCopyExtParams copyParams;
            copyParams.blockCount = mActual;
            copyParams.blockLen = nTileActual * sizeof(YType);
            copyParams.srcStride = 0;
            copyParams.dstStride = (n_ - nTileActual) * sizeof(YType);
            AscendC::DataCopyPad<YType>(yGm_[yTileOff + static_cast<uint64_t>(m0) * m0Size_ * n_],
                                        blockG_, copyParams);
            SyncMte3V();
#if QBMM_X2PG_DEBUG
            if (businessId == 0 && tileIdx == 0) {
                PipeBarrier<PIPE_ALL>();
                AscendC::PRINTF("[X2PG][AIV stored] m0=%u desc=%u\n", m0, 1240 + m0);
                const uint64_t debugYOff = yTileOff + static_cast<uint64_t>(m0) * m0Size_ * n_;
                for (uint32_t i = 0; i < 8; ++i) {
                    AscendC::PRINTF("[X2PG][sample] desc=%u i=%u value=%f\n", 1240 + m0, i,
                                    static_cast<float>(yGm_.GetValue(debugYOff + i)));
                }
            }
#endif
        }
    }

};

// Total control. P11: full signature including bias and user1; offset/pertokenScale are rejected by
// the checker for this mode and never reach this kernel.
template <typename AType, typename BType, typename AccType, typename ScaleType, typename GroupOutType,
          typename ReduceType, typename YType, bool TPL_BTRANS>
class QuantBatchMatmulV3X2PerGroup {
    // A8W8-only deliverable; the A8W4 (BType = AscendC::int4b_t) kernel is deferred and the checker
    // rejects INT4 with an explicit TODO(A8W4) error (coding plan S2.1).
    static_assert(AscendC::IsSameType<AType, int8_t>::value, "X2 Per-Group requires int8 x1 (A8W8)");
    static_assert(AscendC::IsSameType<BType, int8_t>::value,
                  "X2 Per-Group kernel is A8W8-only for now (TODO(A8W4))");

public:
    __aicore__ inline QuantBatchMatmulV3X2PerGroup() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR y, GM_ADDR user1,
                                const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData,
                                AscendC::TPipe* tPipe)
    {
        InitTilingData(tilingData);
        x1Gm_ = x1;
        x2Gm_ = x2;
        scaleGm_ = scale;
        biasGm_ = bias;
        yGm_ = y;
        user1_ = user1;
        tPipe_ = tPipe;
        // Bias is an AIV-side-only input (P2): the AIC never sees it.
        aic_.Init(x1, x2, scale, user1, tilingData);
        aiv_.Init(bias, y, user1, tilingData, tPipe);
    }

    __aicore__ inline void Process()
    {
#if X2PG_CV_FUSION_ONLY
        ProcessFusion();
#else
        // Original separated AIC/AIV dispatch.
        if ASCEND_IS_AIC {
#if QBMM_X2PG_DEBUG
            if (AscendC::GetBlockIdx() == 0) {
                AscendC::PRINTF("[X2PG][AIC start] M=%lu N=%lu K=%lu baseM=%lu baseN=%lu G=%lu\n",
                                m_, n_, k_, baseM_, baseN_, groupSizeK_);
            }
#endif
            aic_.Process();
        }
        if ASCEND_IS_AIV {
#if QBMM_X2PG_DEBUG
            if (AscendC::GetBlockIdx() == 0) {
                AscendC::PRINTF("[X2PG][AIV start] M=%lu N=%lu K=%lu baseM=%lu baseN=%lu G=%lu\n",
                                m_, n_, k_, baseM_, baseN_, groupSizeK_);
            }
#endif
            aiv_.Process();
        }

#endif
    }

    __aicore__ inline const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* GetTilingData() const
    {
        return tilingData_;
    }
    __aicore__ inline AscendC::TPipe* GetTilingPipe() const { return tPipe_; }
    __aicore__ inline uint64_t GetGroupCount() const { return groupCount_; }
    __aicore__ inline uint64_t GetGroupSizeK() const { return groupSizeK_; }

private:
    // Fusion-only addition: interleave existing Cube and Vector operations per group.
    // The separated path continues to use the original Process() methods above.
    __aicore__ inline void ProcessFusion()
    {
        // Release both ring slots before any producer work, including on idle tasks.
        if X2PG_IS_AIV_SCALAR {
            aiv_.ReleaseInitialRingCredits();
        }
        if X2PG_IS_AIC_SCALAR {
            aic_.BeginProcess();
        }

        const uint64_t mCnt = DequantBmm::CeilDiv(m_, baseM_);
        const uint64_t nCnt = DequantBmm::CeilDiv(n_, baseN_);
        const uint64_t tileCnt = static_cast<uint64_t>(batchC_) * mCnt * nCnt;
        const uint32_t businessId = AscendC::GetBlockIdx() / DequantBmm::GetTaskRation();
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint64_t kL1TileCnt = DequantBmm::CeilDiv(k_, kAL1_);
        const uint64_t m0Size_ = baseM_ / X2PG_L0_SPLIT;
        const uint64_t ringPerCoreHalfs_ = X2PG_DEPTH * m0Size_ * baseN_;
        AscendC::GlobalTensor<GroupOutType> ringGm;
        ringGm.SetGlobalBuffer((__gm__ GroupOutType*)(user1_ + static_cast<uint64_t>(businessId) *
                                                            ringPerCoreHalfs_ * sizeof(GroupOutType)));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        ringGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
#endif
#if QBMM_X2PG_DEBUG
        if (businessId == 0) {
            if X2PG_IS_AIC_SCALAR {
                AscendC::PRINTF("[X2PG][AIC start] M=%lu N=%lu K=%lu baseM=%lu baseN=%lu G=%lu\n",
                                m_, n_, k_, baseM_, baseN_, groupSizeK_);
            }
            if X2PG_IS_AIV_SCALAR {
                AscendC::PRINTF("[X2PG][AIV start] M=%lu N=%lu K=%lu baseM=%lu baseN=%lu G=%lu\n",
                                m_, n_, k_, baseM_, baseN_, groupSizeK_);
            }
        }
#endif

        // Replay the original tile -> t -> m0 -> g order.
        // Scalar branches follow conv3d_bp_util_arch35.h; both run in fusion-only mode.
        for (uint32_t tileIdx = businessId; tileIdx < tileCnt; tileIdx += blockNum) {
            const uint32_t mIdx = tileIdx % mCnt;
            const uint32_t rest = tileIdx / mCnt;
            const uint32_t nIdx = rest % nCnt;
            const uint32_t batchIdx = rest / nCnt;
            uint64_t batchAOffset = 0;
            uint64_t batchBOffset = 0;
            if X2PG_IS_AIC_SCALAR {
                aic_.DecodeBatch(batchIdx, batchAOffset, batchBOffset);
            }
            const uint64_t mStart = static_cast<uint64_t>(mIdx) * baseM_;
            const uint64_t nStart = static_cast<uint64_t>(nIdx) * baseN_;
            const uint32_t mTileActual =
                static_cast<uint32_t>(AscendC::Std::min(baseM_, m_ >= mStart ? m_ - mStart : 0));
            const uint32_t nTileActual =
                static_cast<uint32_t>(AscendC::Std::min(baseN_, n_ >= nStart ? n_ - nStart : 0));
            const uint32_t m0Cnt = (mTileActual + m0Size_ - 1) / m0Size_;
            if X2PG_IS_AIV_SCALAR {
                aiv_.PrepareOutputTile(nTileActual, nStart);
            }
            bool accInit[X2PG_L0_SPLIT] = {false, false};

            for (uint64_t t = 0; t < kL1TileCnt; ++t) {
                const uint64_t kTileStart = t * kAL1_;
                const uint32_t kTileLen =
                    static_cast<uint32_t>(AscendC::Std::min(kAL1_, k_ - kTileStart));
                const uint16_t l1Buf = t & 1;
                if X2PG_IS_AIC_SCALAR {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(l1Buf);
                    aic_.CopyA1Tile(batchAOffset, mStart, mTileActual, kTileStart, kTileLen, l1Buf);
                    aic_.CopyB1Tile(batchBOffset, nStart, nTileActual, kTileStart, kTileLen, l1Buf);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(l1Buf);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(l1Buf);
                }
                const uint64_t gStart = kTileStart / groupSizeK_;
                const uint64_t gEnd = AscendC::Std::min(
                    DequantBmm::CeilDiv(kTileStart + kTileLen, groupSizeK_), groupCount_);
                for (uint32_t m0 = 0; m0 < m0Cnt; ++m0) {
                    const uint32_t mActual = AscendC::Std::min(
                        m0Size_, static_cast<uint64_t>(mTileActual) - m0 * m0Size_);
                    const uint64_t l1M0BlockOff = static_cast<uint64_t>(m0) * (m0Size_ / X2PG_BLOCK_CUBE);
                    for (uint64_t g = gStart; g < gEnd; ++g) {
                        const uint32_t ringSlot = g & 1;
                        if X2PG_IS_AIC_SCALAR {
                            aic_.ProcessOneGroup(batchBOffset, nStart, nTileActual, mTileActual, mActual,
                                                 kTileStart, kTileLen, l1Buf, l1M0BlockOff, g, ringSlot, ringGm);
                        }
                        if X2PG_IS_AIV_SCALAR {
                            aiv_.AccumulateGroupFromRing(mActual, nTileActual, m0, ringSlot, ringGm,
                                                         businessId, tileIdx, t, g, accInit);
                        }
                    }
                }
                if X2PG_IS_AIC_SCALAR {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(l1Buf);
                }
            }
            if X2PG_IS_AIV_SCALAR {
                aiv_.FinalizeAndStoreOutputTile(mTileActual, nTileActual, m0Cnt, batchIdx, mStart, nStart,
                                                businessId, tileIdx);
            }
        }
        if X2PG_IS_AIC_SCALAR {
            aic_.EndProcess();
        }
    }

    __aicore__ inline void InitTilingData(const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData)
    {
        tilingData_ = tilingData;
        m_ = tilingData->matmulTiling.m;
        n_ = tilingData->matmulTiling.n;
        k_ = tilingData->matmulTiling.k;
        baseM_ = tilingData->matmulTiling.baseM;
        baseN_ = tilingData->matmulTiling.baseN;
        baseK_ = tilingData->matmulTiling.baseK;
        kAL1_ = tilingData->matmulTiling.kAL1;
        // scaleKL1 is reused to carry "how many scale rows fall inside one kBL1 span" (host
        // DoLibApiTiling comment); the AIC loads one scale row per group per m0 half (S2.6 hook).
        scaleKL1_ = tilingData->matmulTiling.scaleKL1;
        groupSizeK_ = tilingData->params.groupSizeK;
        groupCount_ = (k_ + groupSizeK_ - 1U) / groupSizeK_;
        batchC_ = tilingData->params.batchC;
        hasBias_ = (tilingData->params.biasDtype == static_cast<uint32_t>(DT_FLOAT));
        dbL0c_ = tilingData->matmulTiling.dbL0C;
        nBufferNum_ = tilingData->matmulTiling.nBufferNum;
        weightMustHitL2_ = tilingData->matmulTiling.weightMustHitL2;
    }

    const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData_ = nullptr;
    AscendC::TPipe* tPipe_ = nullptr;
    GM_ADDR x1Gm_ = nullptr;
    GM_ADDR x2Gm_ = nullptr;
    GM_ADDR scaleGm_ = nullptr;
    GM_ADDR biasGm_ = nullptr;
    GM_ADDR yGm_ = nullptr;
    GM_ADDR user1_ = nullptr;

    // Copied tiling fields (BasicAPI struct has no usedCoreNum/tileNum/tail fields -- the kernel
    // derives tails from m_ % baseM_ etc. and the core id via GetBlockIdx()/GetTaskRation(), P22).
    uint64_t m_ = 0;
    uint64_t n_ = 0;
    uint64_t k_ = 0;
    uint64_t baseM_ = 0;
    uint64_t baseN_ = 0;
    uint64_t baseK_ = 0;
    uint64_t kAL1_ = 0;
    uint64_t scaleKL1_ = 0;
    uint64_t groupSizeK_ = 0;
    uint64_t groupCount_ = 0;
    uint32_t batchC_ = 0;
    bool hasBias_ = false;
    uint8_t dbL0c_ = 0;
    uint8_t nBufferNum_ = 0;
    uint8_t weightMustHitL2_ = 1;

    QbmmX2PergroupAic<AType, BType, AccType, ScaleType, GroupOutType, TPL_BTRANS> aic_;
    QbmmX2PergroupAiv<GroupOutType, ReduceType, YType> aiv_;
};

} // namespace QuantBatchMatmulV3

#undef X2PG_IS_AIC_SCALAR
#undef X2PG_IS_AIV_SCALAR
#undef X2PG_CV_FUSION_ONLY
