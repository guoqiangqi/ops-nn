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
 * \file block_epilogue_qbmm_pergroup.h
 * \brief Direct-UB group consumption, FP32 reduction and FP16 bias/output for X2 per-group.
 */
#pragma once

#include "../utils/qbmm_pergroup_group_pipeline.h"

namespace Cmct {
namespace Gemm {
namespace Block {

class BlockEpilogueX2PerGroup {
public:
    struct Params {
        GM_ADDR outGmAddr{nullptr};
        GM_ADDR biasGmAddr{nullptr};
        uint64_t m{0}, n{0};
        uint32_t baseM{0}, baseN{0};
        bool pairReduction{false};
    };

    __aicore__ inline void Init(const Params& params, AscendC::TPipe* pipe,
                                X2PerGroupPipeline& pipeline)
    {
        params_ = &params;
        pipe_ = pipe;
        groupPipeline_ = &pipeline;
        pairReduction_ = params.pairReduction;
        InitEvents();
        ringSlotElements_ = static_cast<uint64_t>(params_->baseM) *
                            params_->baseN;
        InitGlobalTensor(params);
        InitUbBuffer();
        outputInFlight_ = false;
    }

    __aicore__ inline QbmmX2PerGroupOutputTensor GetGroupOutput(uint64_t group)
    {
        return groupResult_[groupPipeline_->GetResultSlot(group)];
    }

    __aicore__ inline void BeginConsumeGroup(uint64_t group, uint32_t actualM,
                                             uint32_t actualN)
    {
        BeginConsumeGroupCast(group, actualM, actualN);
        FinishConsumeGroupCast(group, actualM, actualN);
    }

    __aicore__ inline void BeginConsumeGroupCast(uint64_t group,
                                                 uint32_t actualM, uint32_t actualN)
    {
        const uint8_t slot = groupPipeline_->GetResultSlot(group);
        groupPipeline_->Wait(group);
        // The previous Add must finish before castTmp_ or accumulation_ is reused.
        WaitPendingAccumulation();
        const uint32_t count = actualM * GetUbRowStride(actualN);
        if (group == 0UL) {
            AscendC::Cast(accumulation_, groupResult_[slot], AscendC::RoundMode::CAST_NONE, count);
        } else {
            AscendC::Cast(castTmp_, groupResult_[slot], AscendC::RoundMode::CAST_NONE, count);
        }
        groupPipeline_->Release(group);
    }

    __aicore__ inline void FinishConsumeGroupCast(uint64_t group,
                                                  uint32_t actualM, uint32_t actualN)
    {
        if (group != 0UL) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accumulation_, accumulation_, castTmp_, actualM * GetUbRowStride(actualN));
        }
        // First-group Cast must also complete before bias or output reads accumulation_.
        accumulationPending_ = true;
    }

    __aicore__ inline void ConsumeGroupPair(uint64_t firstGroup, bool hasSecond,
                                           uint32_t actualM, uint32_t actualN)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        groupPipeline_->Wait(firstGroup);
        WaitPendingAccumulation();
        const uint8_t firstSlot = groupPipeline_->GetResultSlot(firstGroup);
        const uint32_t count = actualM * GetUbRowStride(actualN);
        if (firstGroup == 0UL) {
            ReducePair<true, true>(firstSlot, count);
        } else if (hasSecond) {
            ReducePair<false, true>(firstSlot, count);
        } else {
            ReducePair<false, false>(firstSlot, count);
        }
        groupPipeline_->Release(firstGroup);
        accumulationPending_ = true;
#endif
    }

    __aicore__ inline void Process(const QbmmX2PerGroupTile& tile)
    {
        WaitPendingAccumulation();
        WaitPreviousStore();
        if (hasBias_) {
            CopyBiasToUb(tile);
        }
        CopyOut(tile);
    }

    __aicore__ inline void EndProcess()
    {
        WaitPendingAccumulation();
        WaitPreviousStore();
    }

private:
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
    template <bool isFirstPair, bool hasSecond>
    static __simd_vf__ inline void ReducePairVf(__ubuf__ float* dst, __ubuf__ half* first,
                                               __ubuf__ half* second, uint32_t count,
                                               uint16_t repeats, uint32_t lanes)
    {
        static constexpr AscendC::Reg::CastTrait halfToFloat = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
            AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
        AscendC::Reg::RegTensor<half> input;
        AscendC::Reg::RegTensor<float> converted;
        AscendC::Reg::RegTensor<float> acc;
        for (uint16_t i = 0; i < repeats; ++i) {
            auto mask = AscendC::Reg::UpdateMask<float>(count);
            const uint32_t offset = static_cast<uint32_t>(i) * lanes;
            AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(input, first + offset);
            if constexpr (isFirstPair) {
                // Initialize from group zero, not +0: preserve signed zero.
                AscendC::Reg::Cast<float, half, halfToFloat>(acc, input, mask);
            } else {
                AscendC::Reg::Cast<float, half, halfToFloat>(converted, input, mask);
                AscendC::Reg::LoadAlign(acc, dst + offset);
                AscendC::Reg::Add(acc, acc, converted, mask);
            }
            if constexpr (hasSecond) {
                AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(input, second + offset);
                AscendC::Reg::Cast<float, half, halfToFloat>(converted, input, mask);
                // Two ordered FP32 adds, never acc + (first + second).
                AscendC::Reg::Add(acc, acc, converted, mask);
            }
            AscendC::Reg::StoreAlign(dst + offset, acc, mask);
        }
    }

    template <bool isFirstPair, bool hasSecond>
    __aicore__ inline void ReducePair(uint8_t firstSlot, uint32_t count)
    {
        const uint32_t lanes = AscendC::GetVecLen() / sizeof(float);
        const uint16_t repeats = static_cast<uint16_t>(
            Cmct::Gemm::CeilDiv(static_cast<uint64_t>(count), static_cast<uint64_t>(lanes)));
        auto dst = reinterpret_cast<__ubuf__ float*>(accumulation_.GetPhyAddr());
        auto first = reinterpret_cast<__ubuf__ half*>(groupResult_[firstSlot].GetPhyAddr());
        auto second = reinterpret_cast<__ubuf__ half*>(groupResult_[firstSlot + 1U].GetPhyAddr());
        // The final full-register read stays inside baseM*baseN capacity;
        // only actualM*aligned(actualN) elements are written under the mask.
        AscendC::VF_CALL<ReducePairVf<isFirstPair, hasSecond>>(dst, first, second, count, repeats, lanes);
    }
#endif

    __aicore__ inline void InitEvents()
    {
        outputReadyEvent_ = pipe_->FetchEventID<AscendC::HardEvent::V_MTE3>();
        outputReleasedEvent_ = pipe_->FetchEventID<AscendC::HardEvent::MTE3_V>();
    }

    __aicore__ inline void InitGlobalTensor(const Params& params)
    {
        yGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(params.outGmAddr));
        hasBias_ = params.biasGmAddr != nullptr;
        if (hasBias_) {
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(params.biasGmAddr));
        }
    }

    __aicore__ inline void InitUbBuffer()
    {
        const auto& mm = *params_;
        const uint64_t halfBytes = ringSlotElements_ * sizeof(half);
        const uint64_t floatBytes = ringSlotElements_ * sizeof(float);
        const uint8_t resultSlots = groupPipeline_->GetResultSlotCount();
        const uint64_t groupBytes = halfBytes * resultSlots;
        for (uint8_t slot = 0; slot < resultSlots; ++slot) {
            groupResult_[slot] = AscendC::LocalTensor<half>(
                AscendC::TPosition::VECCALC, slot * halfBytes, ringSlotElements_);
        }
        // Both modes use 14 bytes per tile element, plus optional FP32 bias.
        accumulation_ =
            AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, groupBytes, ringSlotElements_);
        uint64_t outputOffset = groupBytes + floatBytes;
        if (!pairReduction_) {
            castTmp_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC,
                                                   outputOffset, ringSlotElements_);
            outputOffset += floatBytes;
        }
        output_ = AscendC::LocalTensor<half>(AscendC::TPosition::VECCALC,
                                             outputOffset, ringSlotElements_);
        if (hasBias_) {
            biasU_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC,
                                                outputOffset + halfBytes, mm.baseN);
        }
    }

    __aicore__ inline void WaitPendingAccumulation()
    {
        if (accumulationPending_) {
            AscendC::PipeBarrier<PIPE_V>();
            accumulationPending_ = false;
        }
    }

    __aicore__ inline static uint32_t GetUbRowStride(uint32_t actualN)
    {
        constexpr uint32_t halfPerBlock = 32U / sizeof(half);
        return static_cast<uint32_t>(Cmct::Gemm::Align(actualN, halfPerBlock));
    }

    __aicore__ inline void CopyBiasToUb(const QbmmX2PerGroupTile& tile)
    {
        groupPipeline_->BeforeBiasOverwrite();
        const uint64_t gmOffset = tile.nOffset;
        // All groups are consumed; FP16 input slot 0 can hold the bias row.
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(tile.actualN * sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<half> padParams;
        AscendC::DataCopyPad(groupResult_[0], biasGlobal_[gmOffset], params, padParams);
        groupPipeline_->WaitBiasReady();
        // Bias is in the output domain, with no group scale.
        AscendC::Cast(biasU_, groupResult_[0], AscendC::RoundMode::CAST_NONE, tile.actualN);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AddBiasBlock(const AscendC::LocalTensor<float>& accumulation,
                                        uint32_t actualM, uint32_t actualN)
    {
        constexpr uint32_t elemsPerRepeat = 256U / sizeof(float);
        const uint8_t rowStride = static_cast<uint8_t>(GetUbRowStride(actualN) * sizeof(float) / 32U);
        // Split Vector repeats because a tile can have 256 rows but the repeat field is uint8.
        constexpr uint32_t maxRepeat = 255U;
        const uint32_t ubRowStride = GetUbRowStride(actualN);
        for (uint32_t row = 0; row < actualM; row += maxRepeat) {
            const uint8_t repeats = static_cast<uint8_t>(Cmct::Gemm::Min<uint64_t>(actualM - row, maxRepeat));
            const uint64_t rowOffset = static_cast<uint64_t>(row) * ubRowStride;
            for (uint32_t col = 0; col < actualN; col += elemsPerRepeat) {
                const uint32_t width = static_cast<uint32_t>(Cmct::Gemm::Min<uint64_t>(actualN - col, elemsPerRepeat));
                AscendC::Add<float>(accumulation[rowOffset + col], accumulation[rowOffset + col], biasU_[col],
                                  static_cast<uint64_t>(width), repeats,
                                  AscendC::BinaryRepeatParams(1, 1, 1, rowStride, rowStride, 0));
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyOut(const QbmmX2PerGroupTile& tile)
    {
        const auto& mm = *params_;
        const uint64_t yBase = tile.batchC * static_cast<uint64_t>(mm.m) * mm.n +
                               tile.mOffset * mm.n + tile.nOffset;

        if (hasBias_) {
            AddBiasBlock(accumulation_, tile.actualM, tile.actualN);
        }
        // A separate FP16 output buffer lets the next tile reuse group slots during MTE3.
        AscendC::LocalTensor<half> output = output_;
        const uint32_t count = tile.actualM * GetUbRowStride(tile.actualN);
        AscendC::Cast(output, accumulation_, AscendC::RoundMode::CAST_RINT, count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(tile.actualM),
            static_cast<uint32_t>(tile.actualN * sizeof(half)), 0,
            static_cast<uint32_t>((mm.n - tile.actualN) * sizeof(half)), 0};
        AscendC::DataCopyPad(yGlobal_[yBase], output, params);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
        outputInFlight_ = true;
    }

    __aicore__ inline void WaitPreviousStore()
    {
        if (outputInFlight_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
            outputInFlight_ = false;
        }
    }

private:
    const Params* params_{nullptr};
    AscendC::TPipe* pipe_{nullptr};
    X2PerGroupPipeline* groupPipeline_{nullptr};
    AscendC::GlobalTensor<half> yGlobal_;
    AscendC::GlobalTensor<half> biasGlobal_;
    AscendC::LocalTensor<half> groupResult_[X2PerGroupPipeline::MAX_RESULT_SLOTS];
    AscendC::LocalTensor<half> output_;
    AscendC::LocalTensor<float> accumulation_;
    AscendC::LocalTensor<float> castTmp_;
    AscendC::LocalTensor<float> biasU_;
    bool hasBias_{false};
    bool pairReduction_{false};
    bool outputInFlight_{false};
    bool accumulationPending_{false};
    uint64_t ringSlotElements_{0};
    AscendC::TEventID outputReadyEvent_{};
    AscendC::TEventID outputReleasedEvent_{};
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct
