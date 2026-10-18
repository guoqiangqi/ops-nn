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
 * \file conv_bp_input_sub_func_polyphase_transpose_phased.h
 * \brief Transpose PHASED task, phase and tap-segment traversal.
 */

#ifndef CONV_BP_INPUT_SUB_FUNC_POLYPHASE_TRANSPOSE_PHASED_H
#define CONV_BP_INPUT_SUB_FUNC_POLYPHASE_TRANSPOSE_PHASED_H

// PHASED task, phase and tap-segment scheduling.

template <PolyphaseRole role, PhasedStrategy strategy, bool persistL0>
__aicore__ inline void ProcessFullTapPhase(const PhasedTaskDescriptor& work, uint32_t phase, uint32_t inner,
                                           uint32_t curM, uint32_t outputBank, PhasedCoreState& state) const
{
    const auto& geometry = work.geometry;
    const uint32_t bBank = strategy == PhasedStrategy::ALL_PHASE ? static_cast<uint32_t>(work.round & 1U) :
                                                                   state.filterPhaseOrdinal++ & 1U;
    const uint32_t bOffset = GetB1OffsetBytes() +
                             (bBank * GetB1BankElements() +
                              (strategy == PhasedStrategy::ALL_PHASE ? phase * GetPhaseB1Elements() : 0U)) *
                                 sizeof(T);
    if constexpr (role == PolyphaseRole::CUBE) {
        if constexpr (strategy == PhasedStrategy::ONE_PHASE) {
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_AIV1_FLAG_BASE + bBank);
        }
        LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
        LocalTensor<T> b1(TPosition::B1, bOffset, GetPhaseB1Elements());
        if constexpr (strategy == PhasedStrategy::ALL_PHASE) {
            ComputePhaseTileToUb<persistL0>(geometry, inner, curM,
                                            Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0), outputBank,
                                            phase, 0U, a1, b1, state.fullTapKTileOrdinal);
        } else {
            const uint32_t stripeAlign = Ops::Base::CeilAlign<uint32_t>(static_cast<uint32_t>(tiling_->singleCoreM),
                                                                        POLYPHASE_C0);
            for (uint32_t inner = 0; inner < geometry.curJ; inner += tiling_->baseM) {
                const uint32_t curM = MinU32(tiling_->baseM, geometry.curJ - inner);
                ComputePhaseTileToUb<persistL0>(geometry, inner, curM, stripeAlign, outputBank, phase, inner, a1, b1,
                                                state.fullTapKTileOrdinal);
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_AIV1_FLAG_BASE + bBank);
        }
    } else {
        if constexpr (strategy == PhasedStrategy::ONE_PHASE) {
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bBank);
        }
        PackPhaseFilter(geometry, phase, bOffset);
        if constexpr (strategy == PhasedStrategy::ONE_PHASE) {
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bBank);
        }
    }
}

template <PhasedStrategy strategy>
__aicore__ inline void StorePhasedOutput(const PhasedTaskDescriptor& work, uint32_t inner, uint32_t curM, uint32_t bank,
                                         bool* biasReady, PhasedCoreState& state) const
{
    const auto& geometry = work.geometry;
    if constexpr (strategy == PhasedStrategy::ALL_PHASE) {
        const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(tiling_->baseM, POLYPHASE_C0);
        TransformAndStore(geometry, inner, curM, mAlign, bank, !biasReady[bank]);
        biasReady[bank] = true;
    } else if constexpr (strategy == PhasedStrategy::ONE_PHASE) {
        const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(static_cast<uint32_t>(tiling_->singleCoreM),
                                                               POLYPHASE_C0);
        TransformAndStore(geometry, 0, geometry.curJ, mAlign, bank, IsDenseNzIngress());
    } else if constexpr (strategy == PhasedStrategy::COARSE) {
        PolyphaseWorkGeometry tile;
        DeriveInnerGeometry(geometry, inner, tile);
        TransformAndStore(tile, 0, tile.curJ, tiling_->baseM, bank, true);
        if (tiling_->singleCoreM != tiling_->baseM || work.round + 1U < work.rounds) {
            PipeBarrier<PIPE_ALL>();
        }
    } else if constexpr (strategy == PhasedStrategy::DENSE_SEGMENTED) {
        const auto output = DenseSegmentedOutput(geometry, work.phaseGroup);
        DenseSegmentedStore(geometry, output, bank);
    } else if constexpr (strategy == PhasedStrategy::PARALLEL_DEPTHWISE) {
        const auto output = SegmentedParallelOutput(geometry, work.phaseGroup);
        InitDepthwiseOutputIndex<true>(output.allZero, state.outputInitialized);
        SegmentedParallelStore(geometry, output, bank);
    } else {
        const auto output = SegmentedOutput(geometry);
        InitDepthwiseOutputIndex<false>(output.allZero, state.outputInitialized);
        SegmentedStore(geometry, output, bank);
    }
}

template <PhasedStrategy strategy, bool persistL0>
__aicore__ inline void RunPhasedCubeTile(const PhasedTaskDescriptor& work, PhasedCoreState& state, uint32_t inner,
                                         uint32_t curM, uint32_t bank) const
{
    const auto& geometry = work.geometry;
    PolyphaseWorkGeometry tile;
    if constexpr (strategy == PhasedStrategy::COARSE) {
        DeriveInnerGeometry(geometry, inner, tile);
        LocalTensor<T> a1(TPosition::A1, 0U, GetA1Elements());
        if (tiling_->mDim != 1U || tiling_->singleCoreM != tiling_->baseM || tile.batchIdx != state.cachedBatch) {
            LoadA1(tile, a1);
            state.cachedBatch = tile.batchIdx;
        }
    }
    CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(bank);
    if constexpr (strategy == PhasedStrategy::COARSE) {
        ComputeCoarseOutput(tile, work.round, work.rounds);
    } else {
        if constexpr (strategy == PhasedStrategy::ONE_PHASE) {
            state.filterPhaseOrdinal = static_cast<uint32_t>(work.round * tiling_->stepKb);
        }
        ForEachActivePhase<PolyphaseRole::CUBE, strategy, persistL0>(work, inner, curM, bank, state);
    }
    CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(bank);
}

template <PolyphaseRole role, PhasedStrategy strategy>
__aicore__ inline void PreparePhasedTaskInput(const PhasedTaskDescriptor& work) const
{
    const auto& geometry = work.geometry;
    const uint32_t workBank = static_cast<uint32_t>(work.round & 1U);
    if constexpr (role == PolyphaseRole::CUBE && !IsCappedStrategy<strategy>() && strategy != PhasedStrategy::COARSE) {
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        LocalTensor<T> a1(TPosition::A1, 0, GetA1Elements());
        LoadA1(geometry, a1);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
        if constexpr (strategy == PhasedStrategy::ALL_PHASE) {
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_AIV1_FLAG_BASE + workBank);
        }
    }
}

template <PolyphaseRole role, PhasedStrategy strategy, bool persistL0>
__aicore__ inline void RunPhasedTask(const PhasedTaskDescriptor& work, PhasedCoreState& state) const
{
    const auto& geometry = work.geometry;
    const uint32_t workBank = static_cast<uint32_t>(work.round & 1U);
    PreparePhasedTaskInput<role, strategy>(work);
    if constexpr (role == PolyphaseRole::FILTER) {
        if constexpr (strategy == PhasedStrategy::ALL_PHASE) {
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(workBank);
        }
        ForEachActivePhase<role, strategy, persistL0>(work, 0U, geometry.curJ, 0U, state);
        if constexpr (strategy == PhasedStrategy::ALL_PHASE) {
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(workBank);
        }
    } else {
        bool biasReady[POLYPHASE_DOUBLE_BUFFER] = {false, false};
        constexpr bool splitOutputTiles = strategy == PhasedStrategy::ALL_PHASE || strategy == PhasedStrategy::COARSE;
        const uint32_t span = splitOutputTiles ? geometry.curJ : 1U;
        const uint32_t step = splitOutputTiles ? tiling_->baseM : 1U;
        // Cube produces each output tile; AIV0 stores it and releases the buffer.
        for (uint32_t inner = 0U; inner < span; inner += step) {
            const uint32_t curM = splitOutputTiles ? MinU32(tiling_->baseM, geometry.curJ - inner) : geometry.curJ;
            const uint32_t bank = strategy == PhasedStrategy::ALL_PHASE ? state.outputTileOrdinal & 1U :
                                  strategy == PhasedStrategy::COARSE    ? 0U :
                                                                          workBank;
            if constexpr (role == PolyphaseRole::CUBE) {
                RunPhasedCubeTile<strategy, persistL0>(work, state, inner, curM, bank);
            } else {
                CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_V>(bank);
                StorePhasedOutput<strategy>(work, inner, curM, bank, biasReady, state);
                CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(bank);
            }
            if constexpr (strategy == PhasedStrategy::ALL_PHASE) {
                ++state.outputTileOrdinal;
            }
        }
    }
    if constexpr (role == PolyphaseRole::CUBE && !IsCappedStrategy<strategy>() && strategy != PhasedStrategy::COARSE) {
        if constexpr (strategy == PhasedStrategy::ALL_PHASE) {
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE1>(POLYPHASE_AIV1_FLAG_BASE + workBank);
        }
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
    }
}

template <PhasedStrategy strategy>
__aicore__ inline static constexpr bool IsCappedStrategy()
{
    return strategy == PhasedStrategy::SERIAL_DEPTHWISE || strategy == PhasedStrategy::PARALLEL_DEPTHWISE ||
           strategy == PhasedStrategy::DENSE_SEGMENTED;
}

template <PolyphaseRole role, PhasedStrategy strategy>
__aicore__ inline void ForEachTapSegment(const PolyphaseWorkGeometry& geometry, const SegmentedPhaseRange& range,
                                         PhasedCoreState& state, SegmentedParallelA1Cache& cache) const
{
    const uint32_t cap = tiling_->stepKa;
    bool firstK = true;
    // The sole capped traversal, shared by dense/DW producers and consumers.
    for (uint64_t first = range.first; first < range.end; first += cap) {
        const PhaseSegment segment{
            first, MinU32(cap, static_cast<uint32_t>(range.end - first)),
            static_cast<uint32_t>(state.filterSegmentOrdinal++ & 1U),
            static_cast<int64_t>(geometry.uStart) + range.inputShift - static_cast<int64_t>(first + cap - 1U)};
        if constexpr (role == PolyphaseRole::CUBE) {
            if constexpr (strategy == PhasedStrategy::DENSE_SEGMENTED) {
                DenseSegment(geometry, segment, state.denseKTileOrdinal, firstK);
            } else {
                DepthwiseSegment<strategy == PhasedStrategy::PARALLEL_DEPTHWISE>(geometry, range, segment, cache);
            }
        } else {
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(segment.bank);
            if constexpr (strategy == PhasedStrategy::DENSE_SEGMENTED) {
                const DenseSegmentedPhaseRange denseRange{static_cast<int64_t>(range.first),
                                                          static_cast<int64_t>(range.end), range.inputShift, range.k0};
                DenseSegmentedPackB(geometry, denseRange, static_cast<int64_t>(first), segment.bank);
            } else {
                if (!state.filterInitialized) {
                    LocalTensor<uint16_t> index(TPosition::VECIN,
                                                POLYPHASE_FILTER_PACK_BUFFERS * memoryLayout_.phaseB1Bytes,
                                                POLYPHASE_VECTOR_BF16);
                    SetFilterGatherIndex(index, tiling_->stepKa, tiling_->baseK);
                    NdDmaDci();
                    state.filterInitialized = true;
                }
                SegmentedPackFilter(geometry, range, first, segment.length, segment.bank);
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(segment.bank);
        }
    }
}

template <PhasedStrategy strategy>
__aicore__ inline void FinishCappedPhase(uint32_t localPhase, uint32_t outputBank) const
{
    const uint32_t m = tiling_->baseM;
    LocalTensor<L0cT> c0(TPosition::CO1, 0, m * POLYPHASE_C0);
    SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
    if constexpr (strategy == PhasedStrategy::DENSE_SEGMENTED) {
        LocalTensor<float> phaseOut(
            TPosition::VECIN,
            outputBank * memoryLayout_.outputBankPitchBytes + localPhase * POLYPHASE_C0 * m * sizeof(float),
            POLYPHASE_C0 * m);
        DataMove::L0cToUb(phaseOut, c0, m, POLYPHASE_C0, m, m, QuantMode_t::NoQuant);
    } else {
        LocalTensor<T> phaseOut(
            TPosition::VECIN,
            outputBank * memoryLayout_.outputBankPitchBytes + localPhase * POLYPHASE_C0 * m * sizeof(T),
            POLYPHASE_C0 * m);
        DataMove::L0cToUb(phaseOut, c0, m, POLYPHASE_C0, m, m, QuantMode_t::F322BF16);
    }
    SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
}

template <PhasedStrategy strategy>
__aicore__ inline SegmentedPhaseIterator ActivePhases(const PhasedTaskDescriptor& work, uint32_t& phaseBase) const
{
    phaseBase = 0U;
    if constexpr (strategy == PhasedStrategy::SERIAL_DEPTHWISE) {
        const auto output = SegmentedOutput(work.geometry);
        return output.allZero ? SegmentedPhaseIterator{0U, 0U, 0U, 0U} : SegmentedPhases(output.phases);
    } else if constexpr (strategy == PhasedStrategy::PARALLEL_DEPTHWISE) {
        const auto output = SegmentedParallelOutput(work.geometry, work.phaseGroup);
        phaseBase = output.begin;
        return output.allZero ? SegmentedPhaseIterator{0U, 0U, 0U, 0U} : SegmentedParallelPhases(output);
    } else if constexpr (strategy == PhasedStrategy::DENSE_SEGMENTED) {
        const auto output = DenseSegmentedOutput(work.geometry, work.phaseGroup);
        phaseBase = output.begin;
        return {output.begin, output.begin + output.width, 0U, 0U};
    } else {
        return {0U, tiling_->stepKb, 0U, 0U};
    }
}

template <PolyphaseRole role, PhasedStrategy strategy, bool persistL0>
__aicore__ inline void ForEachActivePhase(const PhasedTaskDescriptor& work, uint32_t inner, uint32_t curM,
                                          uint32_t outputBank, PhasedCoreState& state) const
{
    uint32_t phaseBase;
    auto iterator = ActivePhases<strategy>(work, phaseBase);
    // A1 reuse is deliberately task-local for parallel DW; this invocation is
    // its single output tile. Full-tap paths do not use the cache.
    SegmentedParallelA1Cache cache;
    for (uint32_t phase; SegmentedNextPhase(iterator, phase);) {
        if constexpr (IsCappedStrategy<strategy>()) {
            const auto range = SegmentedRange(work.geometry, phase);
            if (range.end > range.first) {
                if constexpr (role == PolyphaseRole::CUBE) {
                    WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
                }
                ForEachTapSegment<role, strategy>(work.geometry, range, state, cache);
                if constexpr (role == PolyphaseRole::CUBE) {
                    FinishCappedPhase<strategy>(phase - phaseBase, outputBank);
                }
            }
        } else {
            // Full-tap computes the whole phase in one call.
            ProcessFullTapPhase<role, strategy, persistL0>(work, phase, inner, curM, outputBank, state);
        }
    }
}

template <PhasedStrategy strategy>
__aicore__ inline uint32_t GetPhaseGroupCount() const
{
    if constexpr (strategy == PhasedStrategy::PARALLEL_DEPTHWISE || strategy == PhasedStrategy::DENSE_SEGMENTED) {
        return tiling_->dDim;
    }
    return 1U;
}

template <PhasedStrategy strategy>
__aicore__ inline PhasedTaskDescriptor DecodePhasedTask(uint64_t task, uint64_t round, uint64_t rounds) const
{
    PhasedTaskDescriptor work;
    const uint32_t phaseGroups = GetPhaseGroupCount<strategy>();
    work.phaseGroup = static_cast<uint32_t>(task % phaseGroups);
    work.round = round;
    work.rounds = rounds;
    const uint64_t basic = task / phaseGroups;
    const uint64_t perBatch = static_cast<uint64_t>(tiling_->nDim) * tiling_->mDim;
    const uint64_t remainder = basic % perBatch;
    auto& geometry = work.geometry;
    geometry.batchIdx = static_cast<uint32_t>(basic / perBatch);
    const uint32_t n = IsCappedStrategy<strategy>() ? POLYPHASE_C0 : tiling_->baseN;
    geometry.nStart = static_cast<uint32_t>(remainder / tiling_->mDim) * n;
    geometry.curN = MinU32(n, tiling_->cin - geometry.nStart);
    if constexpr (IsCappedStrategy<strategy>()) {
        geometry.uStart = remainder % tiling_->mDim * tiling_->baseM;
        const uint64_t j = (static_cast<uint64_t>(tiling_->wi) + tiling_->stepKb - 1U) / tiling_->stepKb;
        geometry.curJ = MinU32(tiling_->baseM, static_cast<uint32_t>(j - geometry.uStart));
        geometry.localA1W = tiling_->baseM + tiling_->stepKa - 1U;
    } else {
        geometry.uStart = remainder % tiling_->mDim * tiling_->singleCoreM;
        const uint64_t j = static_cast<uint64_t>(tiling_->wo) + tiling_->stepKa - 1U;
        geometry.curJ = MinU32(static_cast<uint32_t>(tiling_->singleCoreM), static_cast<uint32_t>(j - geometry.uStart));
        geometry.localA1W = Ops::Base::CeilAlign<uint32_t>(geometry.curJ, POLYPHASE_C0) + tiling_->stepKa - 1U;
        const uint64_t halo = tiling_->stepKa - 1U;
        geometry.xStart = geometry.uStart >= halo ? static_cast<int64_t>(geometry.uStart - halo) :
                                                    -static_cast<int64_t>(halo - geometry.uStart);
    }
    return work;
}

template <PolyphaseRole role, PhasedStrategy strategy, bool persistL0>
__aicore__ inline void InitPhasedSync() const
{
    if constexpr (role == PolyphaseRole::CUBE) {
        if constexpr (strategy == PhasedStrategy::COARSE) {
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        } else if constexpr (IsCappedStrategy<strategy>()) {
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
            SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
            SeedAicProtocol();
        } else {
            if constexpr (persistL0) {
                SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
                SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
            SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
            SeedAicProtocol();
        }
    } else if constexpr (role == PolyphaseRole::OUTPUT) {
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
        CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
    } else if constexpr (!IsCappedStrategy<strategy>()) {
        if (!IsDenseNzIngress()) {
            LocalTensor<uint16_t> index(TPosition::VECIN,
                                        POLYPHASE_FILTER_PACK_BUFFERS * GetPhaseB1Elements() * sizeof(T),
                                        POLYPHASE_VECTOR_BF16);
            SetFilterGatherIndex(index, tiling_->stepKa, GetKCompact());
        }
        NdDmaDci();
    } else if constexpr (strategy == PhasedStrategy::DENSE_SEGMENTED) {
        NdDmaDci();
    }
}

template <PolyphaseRole role, PhasedStrategy strategy, bool persistL0>
__aicore__ inline void DrainPhasedSync() const
{
    if constexpr (role == PolyphaseRole::CUBE) {
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        if constexpr (strategy == PhasedStrategy::COARSE) {
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        } else {
            if constexpr (persistL0 || IsCappedStrategy<strategy>()) {
                WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
                WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
            }
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        }
        DrainAicProtocol();
    } else if constexpr (role == PolyphaseRole::FILTER) {
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(0);
        CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_MTE3>(1);
    }
}

template <PolyphaseRole role, PhasedStrategy strategy, bool persistL0 = false>
__aicore__ inline void ProcessPhased()
{
    if constexpr (strategy == PhasedStrategy::DENSE_SEGMENTED) {
        DenseSegmentedPrepareMemory();
    } else if constexpr (strategy == PhasedStrategy::PARALLEL_DEPTHWISE) {
        PrepareDepthwiseSegmentedMemory<true>();
    } else if constexpr (strategy == PhasedStrategy::SERIAL_DEPTHWISE) {
        PrepareDepthwiseSegmentedMemory<false>();
    } else if constexpr (persistL0) {
        PrepareMemoryLayout(false, false);
    } else {
        PrepareMemoryLayout(IsDenseNzIngress(), IsCoarseFilterMode());
    }
    const uint64_t block = GetAicBlockIdx();
    const uint64_t tasks = static_cast<uint64_t>(tiling_->batch) * tiling_->nDim * tiling_->mDim *
                           GetPhaseGroupCount<strategy>();
    if (tasks == 0U || tiling_->coreNum == 0U || tiling_->coreNum > tasks || block >= tiling_->coreNum) {
        return;
    }
    if constexpr (role == PolyphaseRole::FILTER && strategy == PhasedStrategy::COARSE) {
        return;
    }
    const uint64_t rounds = 1U + (tasks - 1U - block) / tiling_->coreNum;
    PhasedCoreState state;
    state.cachedBatch = tiling_->batch;
    InitPhasedSync<role, strategy, persistL0>();
    // Tasks are ordered by batch, channel tile, spatial tile, then phase group.
    uint64_t task = block;
    for (uint64_t round = 0U; round < rounds; ++round, task += tiling_->coreNum) {
        const auto work = DecodePhasedTask<strategy>(task, round, rounds);
        RunPhasedTask<role, strategy, persistL0>(work, state);
    }
    DrainPhasedSync<role, strategy, persistL0>();
}

template <PolyphaseRole role>
__aicore__ inline void DispatchPhased()
{
    if ((tiling_->reserved[POLYPHASE_FLAGS_INDEX] & POLYPHASE_SEGMENTED_DENSE_FLAG) != 0U) {
        ProcessPhased<role, PhasedStrategy::DENSE_SEGMENTED>();
    } else if ((tiling_->reserved[POLYPHASE_FLAGS_INDEX] & POLYPHASE_SEGMENTED_DEPTHWISE_FLAG) != 0U) {
        if ((tiling_->reserved[POLYPHASE_FLAGS_INDEX] & POLYPHASE_SEGMENTED_PARALLEL_FLAG) != 0U) {
            ProcessPhased<role, PhasedStrategy::PARALLEL_DEPTHWISE>();
        } else {
            ProcessPhased<role, PhasedStrategy::SERIAL_DEPTHWISE>();
        }
    } else if ((tiling_->reserved[POLYPHASE_FLAGS_INDEX] & POLYPHASE_PERSIST_L0_FLAG) != 0U) {
        ProcessPhased<role, PhasedStrategy::ALL_PHASE, true>();
    } else if (IsCoarseFilterMode()) {
        ProcessPhased<role, PhasedStrategy::COARSE>();
    } else if (tiling_->enableFullLoad == POLYPHASE_ALL_PHASE_B1) {
        ProcessPhased<role, PhasedStrategy::ALL_PHASE>();
    } else {
        ProcessPhased<role, PhasedStrategy::ONE_PHASE>();
    }
}

template <PolyphaseRole role>
__aicore__ inline void ProcessRole()
{
    switch (tiling_->reserved[POLYPHASE_MODE_INDEX]) {
        case POLYPHASE_MODE_PHASED:
            DispatchPhased<role>();
            break;
        case POLYPHASE_MODE_DIRECT_DENSE:
            if ((tiling_->reserved[POLYPHASE_FLAGS_INDEX] & POLYPHASE_DUAL_AIV_FLAG) != 0U) {
                ProcessDirectDense<role, true>();
            } else {
                ProcessDirectDense<role, false>();
            }
            break;
        default:
            break;
    }
}

#endif // CONV_BP_INPUT_SUB_FUNC_POLYPHASE_TRANSPOSE_PHASED_H
