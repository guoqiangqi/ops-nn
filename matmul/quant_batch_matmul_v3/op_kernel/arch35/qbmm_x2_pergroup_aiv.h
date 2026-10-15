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
 * \file qbmm_x2_pergroup_aiv.h
 * \brief Vector side of MC62 X2 per-group. May be included independently.
 */
#pragma once

#include "qbmm_x2_pergroup_common.h"

namespace QuantBatchMatmulV3 {

template <typename GroupOutType, typename ReduceType, typename YType>
class QbmmX2PergroupAiv {
public:
    __aicore__ inline QbmmX2PergroupAiv() {}

    __aicore__ inline void Init(GM_ADDR bias, GM_ADDR y,
                                const DequantBmm::QuantBatchMatmulV3BasicAPITilingData* tilingData,
                                AscendC::TPipe* tPipe)
    {
        tPipe_ = tPipe;
        yGm_.SetGlobalBuffer((__gm__ YType*)y);
        const auto& tt = tilingData->matmulTiling;
        m_ = tt.m;
        n_ = tt.n;
        baseM_ = tt.baseM;
        baseN_ = tt.baseN;
        // F4/P2 bias contract: the cube path keeps isBias == 0; the only reliable bias presence
        // signal is params.biasDtype == DT_FLOAT16 (an ABSENT bias input reads INT32 after
        // AnalyzeDtype). The AIV adds it once after the FP32 accumulation of all groups (N3).
        hasBias_ = (tilingData->params.biasDtype == static_cast<uint32_t>(DT_FLOAT16));
        if (hasBias_) {
            biasGm_.SetGlobalBuffer((__gm__ half*)bias);
        }
        m0Size_ = baseM_ / X2PG_L0_SPLIT;
        m0n0Elems_ = m0Size_ * baseN_;
        ringSlotHalfs_ = m0n0Elems_;
        // UB floor plan: two FP16 group slots, FP32 castTmp, two FP32 accumulators,
        // and one FP32 bias row when present: 16 * M0N0 + optional 4 * N0 bytes.
        // The FP16 bias staging row aliases castTmp's upper half. Final FP16 output
        // uses only its lower half, so neither Fixpipe nor MTE3 touches the staging row.
        const uint64_t biasUBytes = hasBias_ ? baseN_ * sizeof(ReduceType) : 0UL;
        const uint64_t blockGBytes = X2PG_DEPTH * m0n0Elems_ * sizeof(GroupOutType);
        const uint64_t castTmpBytes = m0n0Elems_ * sizeof(ReduceType);
        if (hasBias_) {
            biasU_ = AscendC::LocalTensor<ReduceType>(AscendC::TPosition::VECCALC, 0, baseN_);
            biasStage_ = AscendC::LocalTensor<half>(AscendC::TPosition::VECCALC,
                                                   biasUBytes + blockGBytes + castTmpBytes / 2, baseN_);
        }
        groupSlots_ = AscendC::LocalTensor<GroupOutType>(AscendC::TPosition::VECCALC,
                                                        biasUBytes, X2PG_DEPTH * m0n0Elems_);
        castTmp_ = AscendC::LocalTensor<ReduceType>(AscendC::TPosition::VECCALC, biasUBytes + blockGBytes,
                                                    m0n0Elems_);
        accUB_ = AscendC::LocalTensor<ReduceType>(AscendC::TPosition::VECCALC,
                                                  biasUBytes + blockGBytes + castTmpBytes,
                                                  X2PG_L0_SPLIT * m0n0Elems_);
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
        // The first group's V barrier retires this Cast before a later group can
        // overwrite the full FP32 castTmp buffer, including its upper half.
        AscendC::DataCopyPad(biasStage_, biasGm_[nStart],
                             AscendC::DataCopyParams{1, static_cast<uint16_t>(nActual * sizeof(half)), 0, 0},
                             padParams);
        SyncMte2V();
        AscendC::Cast(biasU_, biasStage_, AscendC::RoundMode::CAST_NONE, nActual);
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

    AscendC::TPipe* tPipe_ = nullptr;
    AscendC::GlobalTensor<half> biasGm_;
    AscendC::GlobalTensor<YType> yGm_;
    uint64_t m_ = 0;
    uint64_t n_ = 0;
    uint64_t baseM_ = 0;
    uint64_t baseN_ = 0;
    bool hasBias_ = false;
    uint64_t m0Size_ = 0;
    uint64_t m0n0Elems_ = 0;
    uint64_t ringSlotHalfs_ = 0;

    AscendC::LocalTensor<ReduceType> biasU_;
    AscendC::LocalTensor<half> biasStage_;
    AscendC::LocalTensor<GroupOutType> groupSlots_;
    AscendC::LocalTensor<ReduceType> castTmp_;
    AscendC::LocalTensor<ReduceType> accUB_; // two M0N0 halves back to back (m0 * m0n0Elems_)
public:
    __aicore__ inline const AscendC::LocalTensor<GroupOutType>& GetGroupSlots() const
    {
        return groupSlots_;
    }

    // The controller owns traversal; Vector operations stay in this class.
    __aicore__ inline void ReleaseInitialRingCredits()
    {
        // D7 step 1: pre-release both slots.  The AIC drains the two final credits at Process end.
        X2pgSetCvFlag<PIPE_V, PIPE_FIX>(X2PG_VEC2CUBE_FLAG);
        X2pgSetCvFlag<PIPE_V, PIPE_FIX>(X2PG_VEC2CUBE_FLAG + 1);
    }

    __aicore__ inline void PrepareOutputTile(uint32_t nTileActual, uint64_t nStart)
    {
        if (hasBias_) {
            CopyBiasInUB(nTileActual, nStart);
        }
    }

    __aicore__ inline void AccumulateGroupFromRing(uint32_t mActual, uint32_t nTileActual, uint32_t m0,
                                                    uint32_t ringSlot, bool (&accInit)[X2PG_L0_SPLIT])
    {
        X2pgWaitCvFlag<PIPE_FIX, PIPE_V>(X2PG_CUBE2VEC_FLAG + ringSlot);
        const auto groupBlock = groupSlots_[ringSlot * ringSlotHalfs_];
        const uint32_t cnt = mActual * nTileActual;
        // FP16 -> FP32 is exact; MC62 accepts CAST_NONE for this type pair.
        if (accInit[m0]) {
            AscendC::Cast(castTmp_, groupBlock, AscendC::RoundMode::CAST_NONE, cnt);
            PipeBarrier<PIPE_V>(); // Add must read the completed FP32 conversion.
            AscendC::Add(accUB_[m0 * m0n0Elems_], accUB_[m0 * m0n0Elems_], castTmp_, cnt);
        } else {
            AscendC::Cast(accUB_[m0 * m0n0Elems_], groupBlock, AscendC::RoundMode::CAST_NONE, cnt);
            accInit[m0] = true;
        }
        PipeBarrier<PIPE_V>();
        X2pgSetCvFlag<PIPE_V, PIPE_FIX>(X2PG_VEC2CUBE_FLAG + ringSlot);
    }

    __aicore__ inline void FinalizeAndStoreOutputTile(uint32_t mTileActual, uint32_t nTileActual, uint32_t m0Cnt,
                                                      uint32_t batchIdx, uint64_t mStart, uint64_t nStart)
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
            AscendC::Cast(castTmp_.template ReinterpretCast<GroupOutType>(), accUB_[m0 * m0n0Elems_], AscendC::RoundMode::CAST_RINT, cnt);
            SyncVMte3();
            AscendC::DataCopyExtParams copyParams;
            copyParams.blockCount = mActual;
            copyParams.blockLen = nTileActual * sizeof(YType);
            copyParams.srcStride = 0;
            copyParams.dstStride = (n_ - nTileActual) * sizeof(YType);
            AscendC::DataCopyPad<YType>(yGm_[yTileOff + static_cast<uint64_t>(m0) * m0Size_ * n_],
                                        castTmp_.template ReinterpretCast<GroupOutType>(), copyParams);
            SyncMte3V();
        }
    }

};

} // namespace QuantBatchMatmulV3
