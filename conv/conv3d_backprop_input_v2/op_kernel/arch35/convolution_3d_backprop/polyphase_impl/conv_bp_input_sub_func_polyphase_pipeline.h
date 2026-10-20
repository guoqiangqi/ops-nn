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
 * \file conv_bp_input_sub_func_polyphase_pipeline.h
 * \brief Full-tap Polyphase computation and DX scheduling.
 */

#ifndef CONV_BP_INPUT_SUB_FUNC_POLYPHASE_PIPELINE_H
#define CONV_BP_INPUT_SUB_FUNC_POLYPHASE_PIPELINE_H

// Cube computation
__aicore__ inline void ComputePhaseTileToUb(const PolyphaseWorkGeometry& geometry, uint32_t innerStart, uint32_t curM,
                                            uint32_t outputPitch, uint32_t outputBank, uint32_t phase,
                                            uint32_t outputInnerOffset, const LocalTensor<T>& a1,
                                            const LocalTensor<T>& b1) const
{
    const uint32_t slotElements = tiling_->baseN * outputPitch;
    const uint32_t bankBytes = GetOutputBankBytes(outputPitch);
    if (tiling_->polyphaseDense != 0U) {
        const uint32_t offsetBytes = outputBank * bankBytes +
                                     (phase * slotElements + outputInnerOffset) * sizeof(float);
        LocalTensor<float> phaseOut(TPosition::VECIN, offsetBytes, slotElements);
        ComputeDensePhaseTile(geometry, innerStart, curM, outputPitch, a1, b1, phaseOut);
        return;
    }

    const uint32_t phaseBytes = slotElements * sizeof(T);
    const uint32_t offsetBytes = outputBank * bankBytes + phase * phaseBytes + outputInnerOffset * sizeof(T);
    LocalTensor<T> phaseOut(TPosition::VECIN, offsetBytes, slotElements);
    ComputePhaseTile(geometry, innerStart, curM, outputPitch, a1, b1, phaseOut);
}

__aicore__ inline void ComputeDepthwiseKTile(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                             uint32_t mAlign, uint32_t kOffset, uint32_t curK, uint32_t bank,
                                             bool firstK, const LocalTensor<T>& a1, const LocalTensor<T>& b1,
                                             LocalTensor<L0cT>& c0) const
{
    const uint32_t a2BankElements = tiling_->baseM * tiling_->baseK;
    const uint32_t b2BankElements = tiling_->baseN * tiling_->baseK;
    const event_t event = static_cast<event_t>(bank);
    LocalTensor<T> a2(TPosition::A2, bank * a2BankElements * sizeof(T), a2BankElements);
    LocalTensor<T> b2(TPosition::B2, bank * b2BankElements * sizeof(T), b2BankElements);
    WaitFlag<HardEvent::M_MTE1>(event);
    LoadA1ToA2<false>(geometry, innerStart, mAlign, kOffset, curK, 0U, a1, a2);
    LoadB1ToB2<false>(kOffset, curK, geometry.curN, 0U, b1, b2);
    SetFlag<HardEvent::MTE1_M>(event);
    WaitFlag<HardEvent::MTE1_M>(event);
    ComputeMatmul(c0, a2, b2, static_cast<uint16_t>(mAlign),
                  static_cast<uint16_t>(Ops::Base::CeilDiv<uint64_t>(geometry.curN, POLYPHASE_C0) * POLYPHASE_C0),
                  static_cast<uint16_t>(curK), firstK);
    // Wait for MMAD to consume L0A/L0B before signaling M_MTE1. Otherwise, the third K tile
    // can overwrite a bank that MMAD is still reading, causing nondeterministic phase errors.
    PipeBarrier<PIPE_M>();
    SetFlag<HardEvent::M_MTE1>(event);
}

__aicore__ inline void ComputePhaseTile(const PolyphaseWorkGeometry& geometry, uint32_t innerStart, uint32_t curM,
                                        uint32_t outputStride, const LocalTensor<T>& a1, const LocalTensor<T>& b1,
                                        LocalTensor<T>& phaseOut) const
{
    const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(curM, POLYPHASE_C0);
    const uint32_t kCompact = static_cast<uint32_t>(tiling_->kValueSegment);
    LocalTensor<L0cT> c0(TPosition::CO1, 0, tiling_->baseM * tiling_->baseN);
    // Double buffering prevents the next K tile from overwriting the current MMAD input.
    // Keep an independent event for each A2/B2 bank, as in the SmallShape kernel.
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    bool firstK = true;
    uint32_t localKOrdinal = 0U;
    for (uint32_t kOffset = 0; kOffset < kCompact; kOffset += tiling_->baseK) {
        const uint32_t curK = Std::min(tiling_->baseK, kCompact - kOffset);
        const uint32_t bank = localKOrdinal++ & 1U;

        ComputeDepthwiseKTile(geometry, innerStart, mAlign, kOffset, curK, bank, firstK, a1, b1, c0);
        firstK = false;
    }
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

    SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));

    DataMove::L0cToUb(phaseOut, c0, mAlign, POLYPHASE_C0, mAlign, outputStride,
                      (std::is_same<T, half>::value ? QuantMode_t::F322F16 : QuantMode_t::F322BF16));
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
}

__aicore__ inline void ComputeDensePhaseTile(const PolyphaseWorkGeometry& geometry, uint32_t innerStart, uint32_t curM,
                                             uint32_t outputStride, const LocalTensor<T>& a1, const LocalTensor<T>& b1,
                                             LocalTensor<float>& phaseOut) const
{
    const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(curM, POLYPHASE_C0);
    const uint32_t channels = tiling_->polyphaseDense != 0U ? tiling_->cout : POLYPHASE_C0;
    const uint32_t channelTile = tiling_->baseK / tiling_->stepKa;
    const uint32_t a2BankElements = tiling_->baseM * channelTile;
    const uint32_t b2BankElements = tiling_->baseN * channelTile;
    LocalTensor<L0cT> c0(TPosition::CO1, 0, tiling_->baseM * tiling_->baseN);
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    bool firstK = true;
    uint32_t ordinal = 0U;
    // B1 stores taps in reverse order; reverse traversal preserves physical tap accumulation order.
    for (uint32_t tapDown = tiling_->stepKa; tapDown > 0U; --tapDown) {
        const uint32_t tap = tapDown - 1U;
        for (uint32_t channel = 0U; channel < channels; channel += channelTile, ++ordinal) {
            const uint32_t curK = Std::min(channelTile, channels - channel);
            const uint32_t bank = ordinal & 1U;
            const event_t event = static_cast<event_t>(bank);
            LocalTensor<T> a2(TPosition::A2, bank * a2BankElements * sizeof(T), a2BankElements);
            LocalTensor<T> b2(TPosition::B2, bank * b2BankElements * sizeof(T), b2BankElements);
            WaitFlag<HardEvent::M_MTE1>(event);
            LoadA1ToA2<true>(geometry, innerStart, mAlign, channel, curK, tap, a1, a2);
            LoadB1ToB2<true>(channel, curK, geometry.curN, tap, b1, b2);
            SetFlag<HardEvent::MTE1_M>(event);
            WaitFlag<HardEvent::MTE1_M>(event);
            ComputeMatmul(c0, a2, b2, static_cast<uint16_t>(mAlign), static_cast<uint16_t>(POLYPHASE_C0),
                          static_cast<uint16_t>(curK), firstK);
            PipeBarrier<PIPE_M>();
            firstK = false;
            SetFlag<HardEvent::M_MTE1>(event);
        }
    }
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    DataMove::L0cToUb(phaseOut, c0, mAlign, POLYPHASE_C0, mAlign, outputStride, QuantMode_t::NoQuant);
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
}

// DX full-tap PHASED scheduling
__aicore__ inline void ProcessDxPhased()
{
    PrepareMemoryLayout(tiling_->polyphaseDense != 0U);
    const uint64_t blockIdx = GetAicBlockIdx();
    if (blockIdx >= tiling_->coreNum) {
        return;
    }
    if (GetRounds(blockIdx) == 0U) {
        return;
    }
    if ASCEND_IS_AIC_SCALAR {
        ProcessDxAic(blockIdx);
    }
    if ASCEND_IS_AIV_SCALAR {
        if (GetSubBlockIdx() == 0U) {
            ProcessDxAiv0(blockIdx);
        } else {
            ProcessDxAiv1(blockIdx);
        }
    }
}

__aicore__ inline void SeedAicProtocol() const
{
    // AIC flag POLYPHASE_AIV1_FLAG_BASE + bank releases the corresponding AIV1 filter bank.
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_AIV1_FLAG_BASE);
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_AIV1_FLAG_BASE + 1U);
}

__aicore__ inline void DrainAicProtocol() const
{
    // Wait for AIV0 to release both output banks.
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(0);
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(1);
}

__aicore__ inline void ProcessDxAicAllPhase(uint64_t blockIdx) const
{
    const uint32_t phaseElements = tiling_->baseN * static_cast<uint32_t>(tiling_->kValueSegment);
    const uint64_t rounds = GetRounds(blockIdx);
    uint64_t basic = blockIdx;
    uint32_t outputTileOrdinal = 0;
    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    SeedAicProtocol();
    for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        DecodeGeometry(basic, geometry);
        const uint32_t workBank = static_cast<uint32_t>(round & 1U);
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        LocalTensor<T> a1(TPosition::A1, 0, static_cast<uint32_t>(memoryLayout_.a1Bytes / sizeof(T)));
        LoadA1(geometry, a1);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_AIV1_FLAG_BASE + workBank);
        for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
            const uint32_t curM = Std::min(tiling_->baseM, geometry.curJ - inner);
            const uint32_t outputBank = outputTileOrdinal & 1U;
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
            for (uint32_t phase = 0; phase < tiling_->stepKb; ++phase) {
                const uint32_t bOffset = memoryLayout_.a1Bytes + workBank * memoryLayout_.b1BankBytes +
                                         phase * phaseElements * sizeof(T);
                LocalTensor<T> b1(TPosition::B1, bOffset, phaseElements);
                ComputePhaseTileToUb(geometry, inner, curM,
                                     Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0), outputBank, phase,
                                     0U, a1, b1);
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
            ++outputTileOrdinal;
        }
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_AIV1_FLAG_BASE + workBank);
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    }
    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    DrainAicProtocol();
}

__aicore__ inline void ProcessDxAicOnePhase(uint64_t blockIdx) const
{
    const uint32_t phaseElements = tiling_->baseN * static_cast<uint32_t>(tiling_->kValueSegment);
    const uint64_t rounds = GetRounds(blockIdx);
    uint64_t basic = blockIdx;
    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    SeedAicProtocol();
    for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        DecodeGeometry(basic, geometry);
        const uint32_t outputBank = static_cast<uint32_t>(round & 1U);
        const uint32_t stripeAlign = Ops::Base::CeilAlign<uint32_t>(static_cast<uint32_t>(tiling_->singleCoreM),
                                                                    POLYPHASE_C0);
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        LocalTensor<T> a1(TPosition::A1, 0, static_cast<uint32_t>(memoryLayout_.a1Bytes / sizeof(T)));
        LoadA1(geometry, a1);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
        uint32_t filterPhaseOrdinal = static_cast<uint32_t>(round * tiling_->stepKb);
        for (uint32_t phase = 0; phase < tiling_->stepKb; ++phase, ++filterPhaseOrdinal) {
            const uint32_t bBank = filterPhaseOrdinal & 1U;
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_AIV1_FLAG_BASE + bBank);
            const uint32_t bOffset = memoryLayout_.a1Bytes + bBank * memoryLayout_.b1BankBytes;
            LocalTensor<T> b1(TPosition::B1, bOffset, phaseElements);
            for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
                const uint32_t curM = Std::min(tiling_->baseM, geometry.curJ - inner);
                ComputePhaseTileToUb(geometry, inner, curM, stripeAlign, outputBank, phase, inner, a1, b1);
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_AIV1_FLAG_BASE + bBank);
        }
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    }
    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    DrainAicProtocol();
}

__aicore__ inline void ProcessDxAic(uint64_t blockIdx) const
{
    if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
        ProcessDxAicAllPhase(blockIdx);
    } else {
        ProcessDxAicOnePhase(blockIdx);
    }
}

__aicore__ inline void ProcessDxAiv1(uint64_t blockIdx) const
{
    const uint32_t phaseElements = tiling_->baseN * static_cast<uint32_t>(tiling_->kValueSegment);
    const uint64_t rounds = GetRounds(blockIdx);
    uint64_t basic = blockIdx;
    if (tiling_->polyphaseDense == 0U) {
        LocalTensor<uint16_t> index(TPosition::VECIN, POLYPHASE_FILTER_PACK_BUFFERS * phaseElements * sizeof(T),
                                    (Ops::Base::GetVRegSize() / sizeof(T)));
        SetFilterGatherIndex(index, tiling_->stepKa, static_cast<uint32_t>(tiling_->kValueSegment));
    }
    NdDmaDci();
    uint32_t filterPhaseOrdinal = 0;
    for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        DecodeGeometry(basic, geometry);
        if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
            const uint32_t bank = static_cast<uint32_t>(round & 1U);
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            for (uint32_t phase = 0; phase < tiling_->stepKb; ++phase) {
                const uint32_t bOffset = memoryLayout_.a1Bytes + bank * memoryLayout_.b1BankBytes +
                                         phase * phaseElements * sizeof(T);
                PackPhaseFilter(geometry, phase, bOffset);
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
        } else {
            for (uint32_t phase = 0; phase < tiling_->stepKb; ++phase, ++filterPhaseOrdinal) {
                const uint32_t bank = filterPhaseOrdinal & 1U;
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                const uint32_t bOffset = memoryLayout_.a1Bytes + bank * memoryLayout_.b1BankBytes;
                PackPhaseFilter(geometry, phase, bOffset);
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            }
        }
    }
    // AIC must consume both banks before the kernel exits.
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
}

__aicore__ inline void ProcessDxAiv0(uint64_t blockIdx) const
{
    const uint64_t rounds = GetRounds(blockIdx);
    uint64_t basic = blockIdx;
    uint32_t outputTileOrdinal = 0;
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
    for (uint64_t round = 0; round < rounds; ++round, basic += tiling_->coreNum) {
        PolyphaseWorkGeometry geometry;
        DecodeGeometry(basic, geometry);
        if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
            const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0);
            bool biasReady[POLYPHASE_DOUBLE_BUFFER] = {false, false};
            for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
                const uint32_t curM = Std::min(tiling_->baseM, geometry.curJ - inner);
                const uint32_t bank = outputTileOrdinal & 1U;
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
                TransformAndStore(geometry, inner, curM, mAlign, bank, !biasReady[bank]);
                biasReady[bank] = true;
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
                ++outputTileOrdinal;
            }
        } else {
            const uint32_t bank = static_cast<uint32_t>(round & 1U);
            const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(static_cast<uint32_t>(tiling_->singleCoreM),
                                                                   POLYPHASE_C0);
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
            TransformAndStore(geometry, 0, geometry.curJ, mAlign, bank, tiling_->polyphaseDense != 0U);
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
        }
    }
    // The AIC drain consumes the final two release signals; no additional barrier is needed.
}

#endif // CONV_BP_INPUT_SUB_FUNC_POLYPHASE_PIPELINE_H
