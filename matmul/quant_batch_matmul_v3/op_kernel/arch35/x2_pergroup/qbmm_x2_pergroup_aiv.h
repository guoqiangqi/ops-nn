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
        pipe_ = pipe;
        inputReadyEvent_ = pipe->FetchEventID<AscendC::HardEvent::MTE2_V>();
        inputReleasedEvent_ = pipe->FetchEventID<AscendC::HardEvent::V_MTE2>();
        outputReadyEvent_ = pipe->FetchEventID<AscendC::HardEvent::V_MTE3>();
        outputReleasedEvent_ = pipe->FetchEventID<AscendC::HardEvent::MTE3_V>();
        const uint64_t blockIdx = AscendC::GetBlockIdx();

        const auto& mm = tilingData_->matmulTiling;
        m0_ = mm.baseM / QBMM_X2_PERGROUP_M_SPLIT;
        ringSlotElements_ = m0_ * mm.baseN;

        ring_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(args.workspace) +
                              blockIdx * QBMM_X2_PERGROUP_RING_DEPTH * ringSlotElements_);
        yGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(args.y));
        hasBias_ = args.bias != nullptr;
        if (hasBias_) {
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(args.bias));
        }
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
        if (hasBias_) {
            biasU_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC,
                                                halfBytes + fp32Bytes * 3UL, mm.baseN);
        }
    }

    __aicore__ inline void BeginProcess()
    {
        // Both slots start owned by Cube. Every consumed message returns one
        // credit; the coupled scheduler drains both final credits on exit.
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            NotifyRingCredit(slot);
        }
    }

    __aicore__ inline void ConsumeGroup(uint64_t m0Index, uint64_t group, uint32_t actualM, uint32_t actualN)
    {
        const uint8_t slot = static_cast<uint8_t>(group & 1UL);
        AscendC::LocalTensor<float> accumulation = m0Index == 0UL ? accumulation0_ : accumulation1_;
        WaitRingReady(slot);
        CopyRingToUb(slot, actualM, actualN);
        AccumulateGroup(accumulation, actualM, actualN, group == 0UL);
#if QBMM_X2PG_DEBUG
        if (AscendC::GetBlockIdx() == 0 && m0Index == 0UL && debugSamples_ < 3U) {
            // Scalar samples must wait for actual DMA/Vector completion. Only
            // the first row of the first three consumed groups is printed.
            const auto dmaEvent = pipe_->FetchEventID<AscendC::HardEvent::MTE2_S>();
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(dmaEvent);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(dmaEvent);
            const auto vecEvent = pipe_->FetchEventID<AscendC::HardEvent::V_S>();
            AscendC::SetFlag<AscendC::HardEvent::V_S>(vecEvent);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(vecEvent);
            AscendC::PRINTF("[A8W4][Vector done] g=%u\n", static_cast<uint32_t>(group));
            for (uint32_t i = 0; i < QbmmX2PerGroupMin(actualN, 8UL); ++i) {
                AscendC::PRINTF("[A8W4][sample] g=%u i=%u partial=%f acc=%f\n",
                                static_cast<uint32_t>(group), i,
                                static_cast<float>(groupResult_.GetValue(i)), accumulation.GetValue(i));
            }
            ++debugSamples_;
        }
#endif
        // Finish reading the GM slot and consuming the shared UB group buffer
        // before either is reused by the next group or the next tile.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(inputReleasedEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(inputReleasedEvent_);
        NotifyRingCredit(slot);
    }

    __aicore__ inline void StoreTile(const QbmmX2PerGroupTile& tile)
    {
        if (hasBias_) {
            CopyBiasToUb(tile);
        }
        CopyOut(tile);
    }

private:
    __aicore__ inline void CopyBiasToUb(const QbmmX2PerGroupTile& tile)
    {
        const uint64_t batch = tilingData_->params.biasThreeDim == 0U ? 0UL : tile.batchC;
        const uint64_t gmOffset = batch * tilingData_->matmulTiling.n + tile.nOffset;
        // All groups have been consumed. Reuse the now-dead FP16 input buffer
        // for the INT32 DMA row; keep the converted FP32 bias in a separate row.
        auto biasRaw = groupResult_.template ReinterpretCast<int32_t>();
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(tile.actualN * sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> padParams;
        AscendC::DataCopyPad(biasRaw, biasGlobal_[gmOffset], params, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_);
        AscendC::Cast(biasU_, biasRaw, AscendC::RoundMode::CAST_NONE, tile.actualN);
        AscendC::PipeBarrier<PIPE_V>();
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
            const uint32_t m0Actual = static_cast<uint32_t>(QbmmX2PerGroupMin(
                m0_, static_cast<uint64_t>(tile.actualM) - m0Offset));
            AscendC::LocalTensor<float> accumulation = m0Index == 0UL ? accumulation0_ : accumulation1_;
            for (uint32_t row = 0; row < m0Actual; ++row) {
                const uint64_t rowOffset = static_cast<uint64_t>(row) * rowStride;
                if (hasBias_) {
                    // Output-domain bias: exactly once per element, after all
                    // groups and before the final FP32-to-FP16 conversion.
                    AscendC::Add(accumulation[rowOffset], accumulation[rowOffset], biasU_, tile.actualN);
                    AscendC::PipeBarrier<PIPE_V>();
                }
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
        QbmmX2PerGroupWaitCvFlag<PIPE_FIX, PIPE_MTE2>(
            QBMM_X2_PERGROUP_CUBE2VEC_FLAG + slot);
    }

    __aicore__ inline void NotifyRingCredit(uint8_t slot)
    {
        QbmmX2PerGroupSetCvFlag<PIPE_MTE2, PIPE_FIX>(
            QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
    }

private:
    const TilingData* tilingData_{nullptr};
    AscendC::TPipe* pipe_{nullptr};
    AscendC::GlobalTensor<half> ring_;
    AscendC::GlobalTensor<half> yGlobal_;
    AscendC::GlobalTensor<int32_t> biasGlobal_;
    AscendC::LocalTensor<half> groupResult_;
    AscendC::LocalTensor<float> castTmp_;
    AscendC::LocalTensor<float> accumulation0_;
    AscendC::LocalTensor<float> accumulation1_;
    AscendC::LocalTensor<float> biasU_;
    bool hasBias_{false};
    uint64_t m0_{0};
    uint64_t ringSlotElements_{0};
    AscendC::TEventID inputReadyEvent_{};
    AscendC::TEventID inputReleasedEvent_{};
    AscendC::TEventID outputReadyEvent_{};
    AscendC::TEventID outputReleasedEvent_{};
#if QBMM_X2PG_DEBUG
    uint8_t debugSamples_{0};
#endif
};

} // namespace QuantBatchMatmulV3
