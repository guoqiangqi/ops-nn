/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file qbmm_x2_pergroup_aiv.h
 * \brief AIV-side GM-ring consumption and FP32 group accumulation for A8W4 per-group QBMM.
 */
#pragma once

#include "qbmm_x2_pergroup_aic.h"

namespace QuantBatchMatmulV3 {

class QbmmX2PerGroupAiv {
public:
    using TilingData = DequantBmm::QuantBatchMatmulV3BasicAPITilingData;

    __aicore__ inline void Init(const QbmmX2PerGroupA8W4Args& args, const TilingData* tilingData,
                                AscendC::TPipe* pipe)
    {
        tilingData_ = tilingData;
        inputReadyEvent_ = pipe->FetchEventID<AscendC::HardEvent::MTE2_V>();
        inputReleasedEvent_ = pipe->FetchEventID<AscendC::HardEvent::V_MTE2>();
        outputReadyEvent_ = pipe->FetchEventID<AscendC::HardEvent::V_MTE3>();
        outputReleasedEvent_ = pipe->FetchEventID<AscendC::HardEvent::MTE3_V>();
        const uint64_t subBlockNum = AscendC::GetSubBlockNum();
        blockIdx_ = AscendC::GetBlockIdx() / subBlockNum;
        blockNum_ = AscendC::GetBlockNum() / subBlockNum;

        const auto& mm = tilingData_->matmulTiling;
        tileM_ = mm.baseM;
        m0_ = mm.baseM / QBMM_X2_PERGROUP_M_SPLIT;
        mTileCount_ = CeilDiv(mm.m, tileM_);
        nTileCount_ = CeilDiv(mm.n, mm.baseN);
        groupCount_ = CeilDiv(mm.k, tilingData_->params.groupSizeK);
        ringSlotElements_ = m0_ * mm.baseN;

        ring_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(args.workspace) +
                              blockIdx_ * QBMM_X2_PERGROUP_RING_DEPTH * ringSlotElements_);
        yGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(args.y));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        ring_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
#endif

        const uint64_t halfBytes = ringSlotElements_ * sizeof(half);
        const uint64_t fp32Bytes = ringSlotElements_ * sizeof(float);
        groupResult_ = AscendC::LocalTensor<half>(AscendC::TPosition::VECCALC, 0, ringSlotElements_);
        castTmp_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, halfBytes, ringSlotElements_);
        accumulation0_ =
            AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, halfBytes + fp32Bytes, ringSlotElements_);
        accumulation1_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC,
                                                      halfBytes + fp32Bytes * 2UL, ringSlotElements_);
    }

    __aicore__ inline void Process()
    {
        // Both slots start owned by AIC. Every consumed message returns one
        // credit; AIC drains the two final credits before leaving the kernel.
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            NotifyRingCredit(slot);
        }

        const uint64_t tileCountPerBatch = mTileCount_ * nTileCount_;
        const uint64_t totalTileCount = tileCountPerBatch * tilingData_->params.batchC;
        for (uint64_t flatTile = blockIdx_; flatTile < totalTileCount; flatTile += blockNum_) {
            const uint64_t batchC = flatTile / tileCountPerBatch;
            const uint64_t tileInBatch = flatTile % tileCountPerBatch;
            ProcessTile(MakeTile(batchC, tileInBatch / nTileCount_, tileInBatch % nTileCount_));
        }
    }

private:
    __aicore__ inline static uint64_t CeilDiv(uint64_t value, uint64_t divisor)
    {
        return (value + divisor - 1UL) / divisor;
    }

    __aicore__ inline QbmmX2PerGroupTile MakeTile(uint64_t batchC, uint64_t mTile, uint64_t nTile) const
    {
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t mOffset = mTile * tileM_;
        const uint64_t nOffset = nTile * mm.baseN;
        return {0UL, 0UL, batchC, mOffset, nOffset,
                static_cast<uint32_t>(AscendC::Std::min(tileM_, static_cast<uint64_t>(mm.m) - mOffset)),
                static_cast<uint32_t>(AscendC::Std::min(static_cast<uint64_t>(mm.baseN), mm.n - nOffset))};
    }

    __aicore__ inline void ProcessTile(const QbmmX2PerGroupTile& tile)
    {
        for (uint64_t m0Index = 0; m0Index < QBMM_X2_PERGROUP_M_SPLIT; ++m0Index) {
            const uint64_t m0Offset = m0Index * m0_;
            if (m0Offset >= tile.actualM) {
                continue;
            }
            const uint32_t m0Actual = static_cast<uint32_t>(AscendC::Std::min(
                m0_, static_cast<uint64_t>(tile.actualM) - m0Offset));
            AscendC::LocalTensor<float> accumulation = m0Index == 0UL ? accumulation0_ : accumulation1_;
            for (uint64_t group = 0; group < groupCount_; ++group) {
                const uint8_t slot = static_cast<uint8_t>(group & 1UL);
                WaitRingReady(slot);
                CopyRingToUb(slot, m0Actual, tile.actualN);
                AccumulateGroup(accumulation, m0Actual, tile.actualN, group == 0UL);
                // Do not let the next MTE2 overwrite groupResult_ until the
                // current vector cast/add has consumed it completely.
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputReleasedEvent_);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputReleasedEvent_);
                NotifyRingCredit(slot);
            }
        }
        CopyOut(tile);
    }

    __aicore__ inline void CopyRingToUb(uint8_t slot, uint32_t actualM, uint32_t actualN)
    {
        const uint64_t rowStride = tilingData_->matmulTiling.baseN;
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(actualN * sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<half> padParams;
        const uint64_t slotOffset = slot * ringSlotElements_;
        for (uint32_t row = 0; row < actualM; ++row) {
            const uint64_t rowOffset = static_cast<uint64_t>(row) * rowStride;
            AscendC::DataCopyPad(groupResult_[rowOffset], ring_[slotOffset + rowOffset], params, padParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_);
    }

    __aicore__ inline void AccumulateGroup(const AscendC::LocalTensor<float>& accumulation, uint32_t actualM,
                                            uint32_t actualN, bool firstGroup)
    {
        const uint64_t rowStride = tilingData_->matmulTiling.baseN;
        for (uint32_t row = 0; row < actualM; ++row) {
            const uint64_t rowOffset = static_cast<uint64_t>(row) * rowStride;
            if (firstGroup) {
                // The first group initializes FP32 accumulation directly. This
                // follows the mathematical order P0, P0+P1, ... and avoids a
                // full-block Duplicate plus one redundant vector Add.
                AscendC::Cast(accumulation[rowOffset], groupResult_[rowOffset],
                              AscendC::RoundMode::CAST_NONE, actualN);
            } else {
                AscendC::Cast(castTmp_[rowOffset], groupResult_[rowOffset],
                              AscendC::RoundMode::CAST_NONE, actualN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accumulation[rowOffset], accumulation[rowOffset], castTmp_[rowOffset], actualN);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CopyOut(const QbmmX2PerGroupTile& tile)
    {
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t rowStride = mm.baseN;
        const uint64_t yBase = tile.batchC * static_cast<uint64_t>(mm.m) * mm.n +
                               tile.mOffset * mm.n + tile.nOffset;

        for (uint64_t m0Index = 0; m0Index < QBMM_X2_PERGROUP_M_SPLIT; ++m0Index) {
            const uint64_t m0Offset = m0Index * m0_;
            if (m0Offset >= tile.actualM) {
                continue;
            }
            const uint32_t m0Actual = static_cast<uint32_t>(AscendC::Std::min(
                m0_, static_cast<uint64_t>(tile.actualM) - m0Offset));
            AscendC::LocalTensor<float> accumulation = m0Index == 0UL ? accumulation0_ : accumulation1_;
            for (uint32_t row = 0; row < m0Actual; ++row) {
                const uint64_t rowOffset = static_cast<uint64_t>(row) * rowStride;
                AscendC::Cast(groupResult_[rowOffset], accumulation[rowOffset], AscendC::RoundMode::CAST_RINT,
                              tile.actualN);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
            for (uint32_t row = 0; row < m0Actual; ++row) {
                const uint64_t rowOffset = static_cast<uint64_t>(row) * rowStride;
                AscendC::DataCopyExtParams params{
                    1, static_cast<uint32_t>(tile.actualN * sizeof(half)), 0, 0, 0};
                AscendC::DataCopyPad(
                    yGlobal_[yBase + (m0Offset + row) * mm.n], groupResult_[rowOffset], params);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
        }
    }

    __aicore__ inline void WaitRingReady(uint8_t slot)
    {
        AscendC::CrossCoreWaitFlag<QBMM_X2_PERGROUP_SYNC_MODE, PIPE_MTE2>(
            QBMM_X2_PERGROUP_CUBE2VEC_FLAG + slot);
    }

    __aicore__ inline void NotifyRingCredit(uint8_t slot)
    {
        AscendC::CrossCoreSetFlag<QBMM_X2_PERGROUP_SYNC_MODE, PIPE_MTE2>(
            QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
    }

private:
    const TilingData* tilingData_{nullptr};
    AscendC::GlobalTensor<half> ring_;
    AscendC::GlobalTensor<half> yGlobal_;
    AscendC::LocalTensor<half> groupResult_;
    AscendC::LocalTensor<float> castTmp_;
    AscendC::LocalTensor<float> accumulation0_;
    AscendC::LocalTensor<float> accumulation1_;
    uint64_t blockIdx_{0};
    uint64_t blockNum_{0};
    uint64_t mTileCount_{0};
    uint64_t nTileCount_{0};
    uint64_t groupCount_{0};
    uint64_t tileM_{0};
    uint64_t m0_{0};
    uint64_t ringSlotElements_{0};
    AscendC::TEventID inputReadyEvent_{};
    AscendC::TEventID inputReleasedEvent_{};
    AscendC::TEventID outputReadyEvent_{};
    AscendC::TEventID outputReleasedEvent_{};
};

} // namespace QuantBatchMatmulV3
