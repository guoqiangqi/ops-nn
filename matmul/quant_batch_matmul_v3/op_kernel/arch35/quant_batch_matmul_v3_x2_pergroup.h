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
 * \brief MC62 X2 per-group fused scalar controller (AIC producer and AIV consumer).
 */
#pragma once

#include "qbmm_x2_pergroup_aic.h"
#include "qbmm_x2_pergroup_aiv.h"

#if !X2PG_CV_FUSION_ONLY
#error "X2 per-group controller requires the MC62 fusion scalar"
#endif

// The 5102 fusion scalar drives Cube and Vector in one invocation.
#define X2PG_IS_AIC_SCALAR constexpr(true)
#define X2PG_IS_AIV_SCALAR constexpr(true)

namespace QuantBatchMatmulV3 {

// Total control. P11: full signature including bias and user1; offset/pertokenScale are rejected by
// the checker for this mode and never reach this kernel.
template <typename AType, typename BType, typename AccType, typename ScaleType, typename GroupOutType,
          typename ReduceType, typename YType, bool TPL_BTRANS>
class QuantBatchMatmulV3X2PerGroup {
    static_assert(AscendC::IsSameType<AType, int8_t>::value, "X2 Per-Group requires int8 x1");
    static_assert(AscendC::IsSameType<BType, int8_t>::value ||
                      AscendC::IsSameType<BType, AscendC::int4b_t>::value,
                  "X2 Per-Group requires int8 or packed int4 x2");

public:
    __aicore__ inline QuantBatchMatmulV3X2PerGroup() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR bias, GM_ADDR y, GM_ADDR user1,
                                const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData,
                                AscendC::TPipe* tPipe)
    {
        InitTilingData(tilingData);
        (void)user1;
        // Bias is an AIV-side-only input (P2): the AIC never sees it.
        aic_.Init(x1, x2, scale, tilingData);
        aiv_.Init(bias, y, tilingData, tPipe);
    }

    __aicore__ inline void Process()
    {
        ProcessFusion();
    }

private:
    // Number of consecutive output batches that use the same A or B batch.
    // Only one-sided broadcast is grouped: mixed A/B broadcast keeps the flat schedule.
    __aicore__ inline uint64_t CalcBroadcastRun(
        const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData) const
    {
        const auto& p = tilingData->params;
        const uint32_t aDims[4] = {p.batchA1, p.batchA2, p.batchA3, p.batchA4};
        const uint32_t bDims[4] = {p.batchB1, p.batchB2, p.batchB3, p.batchB4};
        const uint32_t cDims[4] = {p.batchC1, p.batchC2, p.batchC3, p.batchC4};
        uint64_t aBatchCount = 1;
        uint64_t bBatchCount = 1;
        for (uint32_t i = 0; i < 4; ++i) {
            aBatchCount *= aDims[i] > 0 ? aDims[i] : 1;
            bBatchCount *= bDims[i] > 0 ? bDims[i] : 1;
        }
        const bool broadcastA = aBatchCount < batchC_;
        const bool broadcastB = bBatchCount < batchC_;
        if (broadcastA == broadcastB) {
            return 1;
        }

        const uint32_t* sharedDims = broadcastA ? aDims : bDims;
        uint64_t run = 1;
        for (int32_t i = 3; i >= 0; --i) {
            if (sharedDims[i] > 1) {
                break;
            }
            run *= cDims[i] > 0 ? cDims[i] : 1;
        }
        return run;
    }

    // Keep a group within one source-batch run and small enough to spread work across cores.
    __aicore__ inline uint64_t CalcBatchSpan(uint64_t tileCnt, uint32_t blockNum) const
    {
        if (broadcastRun_ == 1) {
            return 1;
        }
        uint64_t run = broadcastRun_;
        uint64_t divisor = AscendC::Std::min(run, DequantBmm::CeilDiv(tileCnt, blockNum));
        while (divisor != 0) {
            const uint64_t remainder = run % divisor;
            run = divisor;
            divisor = remainder;
        }
        return run; // gcd(broadcastRun_, per-core tile count)
    }

    // Interleave Cube production and Vector consumption for each group.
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
        const uint64_t spatialTileCnt = mCnt * nCnt;
        const uint64_t tileCnt = static_cast<uint64_t>(batchC_) * spatialTileCnt;
        const uint32_t businessId = AscendC::GetBlockIdx() / DequantBmm::GetTaskRation();
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint64_t kL1TileCnt = DequantBmm::CeilDiv(k_, kAL1_);
        const uint64_t m0Size_ = baseM_ / X2PG_L0_SPLIT;
        const auto& groupSlots = aiv_.GetGroupSlots();

        const uint64_t batchSpan = CalcBatchSpan(tileCnt, blockNum);
        const uint64_t workGroupCnt = spatialTileCnt * DequantBmm::CeilDiv(batchC_, batchSpan);
        // Scalar branches follow conv3d_bp_util_arch35.h; both run in fusion-only mode.
        for (uint64_t workGroup = businessId; workGroup < workGroupCnt; workGroup += blockNum) {
            const uint64_t spatialTile = workGroup % spatialTileCnt;
            const uint64_t mIdx = spatialTile % mCnt;
            const uint64_t nIdx = spatialTile / mCnt;
            const uint64_t batchBegin = (workGroup / spatialTileCnt) * batchSpan;
            const uint64_t batchEnd = AscendC::Std::min(batchBegin + batchSpan,
                                                         static_cast<uint64_t>(batchC_));
            for (uint32_t batchIdx = batchBegin; batchIdx < batchEnd; ++batchIdx) {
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

                for (uint32_t m0 = 0; m0 < m0Cnt; ++m0) {
                    const uint32_t mActual = AscendC::Std::min(
                        m0Size_, static_cast<uint64_t>(mTileActual) - m0 * m0Size_);
                    const uint64_t l1M0BlockOff = static_cast<uint64_t>(m0) * (m0Size_ / X2PG_BLOCK_CUBE);
                    for (uint64_t t = 0; t < kL1TileCnt; ++t) {
                        const uint64_t kTileStart = t * kAL1_;
                        const uint32_t kTileLen =
                            static_cast<uint32_t>(AscendC::Std::min(kAL1_, k_ - kTileStart));
                        const uint16_t l1Buf = t & 1;
                        if X2PG_IS_AIC_SCALAR {
                            aic_.LoadL1Tile(batchAOffset, batchBOffset, mStart, mTileActual,
                                            nStart, nTileActual, kTileStart, kTileLen, l1Buf);
                        }
                        const uint64_t gStart = kTileStart / groupSizeK_;
                        const uint64_t gEnd = AscendC::Std::min(
                            DequantBmm::CeilDiv(kTileStart + kTileLen, groupSizeK_), groupCount_);
                        for (uint64_t g = gStart; g < gEnd; ++g) {
                            const uint32_t ringSlot = g & 1;
                            if X2PG_IS_AIC_SCALAR {
                                aic_.ProcessOneGroup(batchBOffset, nStart, nTileActual, mTileActual, mActual,
                                                     kTileStart, kTileLen, l1Buf, l1M0BlockOff, g, ringSlot, groupSlots);
                            }
                            if (kTileStart + kTileLen >= AscendC::Std::min((g + 1) * groupSizeK_, k_)) {
                                if X2PG_IS_AIV_SCALAR {
                                    aiv_.AccumulateGroupFromRing(mActual, nTileActual, m0, ringSlot, accInit);
                                }
                            }
                        }
                        if X2PG_IS_AIC_SCALAR {
                            aic_.ReleaseL1Tile(l1Buf);
                        }
                    }
                }
                if X2PG_IS_AIV_SCALAR {
                    aiv_.FinalizeAndStoreOutputTile(mTileActual, nTileActual, m0Cnt, batchIdx, mStart, nStart);
                }
            }
        }
        if X2PG_IS_AIC_SCALAR {
            aic_.EndProcess();
        }
    }

    __aicore__ inline void InitTilingData(const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData)
    {
        m_ = tilingData->matmulTiling.m;
        n_ = tilingData->matmulTiling.n;
        k_ = tilingData->matmulTiling.k;
        baseM_ = tilingData->matmulTiling.baseM;
        baseN_ = tilingData->matmulTiling.baseN;
        kAL1_ = tilingData->matmulTiling.kAL1;
        groupSizeK_ = tilingData->params.groupSizeK;
        groupCount_ = (k_ + groupSizeK_ - 1U) / groupSizeK_;
        batchC_ = tilingData->params.batchC;
        broadcastRun_ = CalcBroadcastRun(tilingData);
    }

    // Derive tails from the matrix dimensions and tile sizes at traversal time.
    uint64_t m_ = 0;
    uint64_t n_ = 0;
    uint64_t k_ = 0;
    uint64_t baseM_ = 0;
    uint64_t baseN_ = 0;
    uint64_t kAL1_ = 0;
    uint64_t groupSizeK_ = 0;
    uint64_t groupCount_ = 0;
    uint32_t batchC_ = 0;
    uint64_t broadcastRun_ = 1;

    QbmmX2PergroupAic<AType, BType, AccType, ScaleType, GroupOutType, TPL_BTRANS> aic_;
    QbmmX2PergroupAiv<GroupOutType, ReduceType, YType> aiv_;
};

} // namespace QuantBatchMatmulV3

#undef X2PG_IS_AIC_SCALAR
#undef X2PG_IS_AIV_SCALAR
