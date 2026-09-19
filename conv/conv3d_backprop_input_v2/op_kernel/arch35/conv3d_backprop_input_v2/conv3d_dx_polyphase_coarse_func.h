/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Dense coarse-filter: channel-chunk B1/L0 and AIC schedule.
 * Included once inside Conv3dDxOneDimWTilePolyphase; members share its state.
 */

    __aicore__ inline void LoadCoarseFilterChunk(
        const PolyphaseWorkGeometry& geometry, uint32_t channelStart,
        uint32_t curChannel, LocalTensor<T>& b1) const
    {
        const uint32_t channelBlocks = curChannel / POLYPHASE_C0;
        const uint32_t nFrac = tiling_->baseN / POLYPHASE_C0;
        Dn2NzParams params;
        params.dnNum = geometry.curN;
        params.nValue = static_cast<uint16_t>(tiling_->wk);
        params.dValue = curChannel;
        params.srcDnMatrixStride = tiling_->wk;
        params.srcDValue = tiling_->cin * tiling_->wk;
        params.dstNzMatrixStride = POLYPHASE_C0;
        // Put all channel fractals of one tap next to each other.  The old
        // channel-major layout forced one L1->L0B command per 16 channels for
        // every MMAD.  Tap-major B1 lets LoadData consume the complete K tile
        // with a single multi-kStep command.
        params.dstNzC0Stride = nFrac * POLYPHASE_C0;
        params.dstNzNStride = channelBlocks * nFrac * POLYPHASE_C0;
        const uint64_t srcOffset =
            (static_cast<uint64_t>(channelStart) * tiling_->cin + geometry.nStart) *
            tiling_->wk;
        DataCopy(b1, filterGm_[srcOffset], params);
    }

    __aicore__ inline void LoadCoarseB1ToB2Tap(
        uint32_t curChannel, uint32_t curN, uint32_t originalTap,
        LocalTensor<T>& b1, LocalTensor<T>& b2) const
    {
        const uint32_t channelBlocks = curChannel / POLYPHASE_C0;
        const uint32_t nFrac = tiling_->baseN / POLYPHASE_C0;
        const uint32_t nFracCur = static_cast<uint32_t>(
            Ops::Base::CeilDiv<uint64_t>(curN, POLYPHASE_C0));
        LoadData2DParamsV2 params;
        params.ifTranspose = false;
        params.srcStride = static_cast<int32_t>(nFrac);
        params.mStep = static_cast<uint16_t>(nFracCur);
        params.dstStride = static_cast<uint16_t>(nFracCur);
        params.mStartPosition = 0;
        params.kStep = static_cast<uint16_t>(channelBlocks);
        params.kStartPosition = 0;
        const uint32_t srcOffset =
            originalTap * channelBlocks * nFrac * POLYPHASE_C0 * POLYPHASE_C0;
        LoadData(b2, b1[srcOffset], params);
    }

    __aicore__ inline void ProcessAicCoarse(uint64_t blockIdx) const
    {
        const uint64_t rounds = GetRounds(blockIdx);
        uint64_t basic = blockIdx;
        const uint32_t channelTile = static_cast<uint32_t>(memoryLayout_.channelTile);
        const uint32_t a2BankElements =
            static_cast<uint32_t>(memoryLayout_.a2BankBytes / sizeof(T));
        const uint32_t b2BankElements =
            static_cast<uint32_t>(memoryLayout_.b2BankBytes / sizeof(T));
        const uint32_t phaseCBytes = static_cast<uint32_t>(
            memoryLayout_.l0CNeedBytes / GetStride());
        const uint32_t phaseCElements = phaseCBytes / sizeof(L0cT);
        const uint32_t slotElements = tiling_->baseN * tiling_->baseM;

        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        LocalTensor<T> a1(TPosition::A1, 0U, GetA1Elements());
        uint32_t cachedBatch = tiling_->batch;
        for (uint64_t round = 0U; round < rounds;
             ++round, basic += tiling_->coreNum) {
            PolyphaseWorkCoord coord;
            PolyphaseWorkGeometry bundle;
            if (!DecodeWork(basic, coord)) {
                return;
            }
            DeriveGeometry(coord, bundle);
            for (uint32_t inner = 0U; inner < bundle.curJ; inner += tiling_->baseM) {
            PolyphaseWorkGeometry geometry;
            DeriveInnerGeometry(bundle, inner, geometry);
            const uint32_t outputBank = 0U;

            // Reuse A1 only when every task on a core has the same width window.
            if (tiling_->mDim != 1U ||
                tiling_->singleCoreM != tiling_->baseM ||
                coord.batchIdx != cachedBatch) {
                LoadA1(geometry, a1);
                cachedBatch = coord.batchIdx;
            }
            CrossCoreWaitFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);

            uint32_t operationOrdinal = 0U;
            uint32_t chunkOrdinal = 0U;
            // Prime bank 0. After each bank becomes readable by MTE1,
            // issue the next GM->B1 transfer into the other bank before
            // consuming this bank in the tap loop.
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
            LocalTensor<T> firstB1(
                TPosition::B1, GetB1OffsetBytes(),
                GetB1BankElements());
            LoadCoarseFilterChunk(
                geometry, 0U, MinU32(channelTile, tiling_->cout),
                firstB1);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(0));
            for (uint32_t channelStart = 0U; channelStart < tiling_->cout;
                 channelStart += channelTile, ++chunkOrdinal) {
                const uint32_t curChannel =
                    MinU32(channelTile, tiling_->cout - channelStart);
                const uint32_t b1Bank = chunkOrdinal & 1U;
                const event_t b1Event = static_cast<event_t>(b1Bank);
                LocalTensor<T> b1(
                    TPosition::B1,
                    GetB1OffsetBytes() + b1Bank * GetB1BankElements() * sizeof(T),
                    GetB1BankElements());
                WaitFlag<HardEvent::MTE2_MTE1>(b1Event);
                const uint32_t nextStart = channelStart + curChannel;
                if (nextStart < tiling_->cout) {
                    const uint32_t nextBank = b1Bank ^ 1U;
                    const event_t nextEvent = static_cast<event_t>(nextBank);
                    WaitFlag<HardEvent::MTE1_MTE2>(nextEvent);
                    LocalTensor<T> nextB1(
                        TPosition::B1,
                        GetB1OffsetBytes() +
                            nextBank * GetB1BankElements() * sizeof(T),
                        GetB1BankElements());
                    LoadCoarseFilterChunk(
                        geometry, nextStart,
                        MinU32(channelTile, tiling_->cout - nextStart),
                        nextB1);
                    SetFlag<HardEvent::MTE2_MTE1>(nextEvent);
                }

                for (uint32_t phase = 0U; phase < GetStride(); ++phase) {
                    LocalTensor<L0cT> c0(
                        TPosition::CO1, phase * phaseCBytes, phaseCElements);
                    for (uint32_t logicalTap = 0U; logicalTap < GetQ();
                         ++logicalTap, ++operationOrdinal) {
                        const uint32_t originalTap =
                            phase + GetStride() * (GetQ() - 1U - logicalTap);
                        const uint32_t l0Bank = 0U;
                        const event_t l0Event = static_cast<event_t>(l0Bank);
                        LocalTensor<T> a2(
                            TPosition::A2,
                            l0Bank * memoryLayout_.a2BankBytes, a2BankElements);
                        LocalTensor<T> b2(
                            TPosition::B2,
                            l0Bank * memoryLayout_.b2BankBytes, b2BankElements);
                        WaitFlag<HardEvent::M_MTE1>(l0Event);
                        LoadA1ToA2Tap(
                            geometry, 0U, tiling_->baseM, channelStart,
                            curChannel, logicalTap, a1, a2);
                        LoadCoarseB1ToB2Tap(
                            curChannel, geometry.curN, originalTap, b1, b2);
                        SetFlag<HardEvent::MTE1_M>(l0Event);
                        WaitFlag<HardEvent::MTE1_M>(l0Event);
                        MmadParams mm;
                        mm.m = static_cast<uint16_t>(tiling_->baseM);
                        mm.n = static_cast<uint16_t>(geometry.curN);
                        mm.k = static_cast<uint16_t>(curChannel);
                        mm.cmatrixInitVal =
                            channelStart == 0U && logicalTap == 0U;
                        mm.cmatrixSource = false;
                        mm.isBias = false;
                        Mmad(c0, a2, b2, mm);
                        PipeBarrier<PIPE_M>();
                        SetFlag<HardEvent::M_MTE1>(l0Event);
                    }
                }
                SetFlag<HardEvent::MTE1_MTE2>(b1Event);
            }

            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
            SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
            WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
            for (uint32_t phase = 0U; phase < GetStride(); ++phase) {
                const uint32_t outputOffset = outputBank *
                    static_cast<uint32_t>(memoryLayout_.outputBankPitchBytes) +
                    static_cast<uint32_t>(memoryLayout_.sourceOffsetBytes) +
                    phase * slotElements * sizeof(float);
                LocalTensor<float> phaseOut(
                    TPosition::VECIN, outputOffset, slotElements);
                LocalTensor<L0cT> c0(
                    TPosition::CO1, phase * phaseCBytes, phaseCElements);
                FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fix;
                fix.params.dnNum = 1;
                fix.params.srcNzMatrixStride = 0;
                fix.params.dstDnMatrixStride = 0;
                fix.params.srcNzC0Stride = 1;
                fix.mSize = static_cast<uint16_t>(tiling_->baseM);
                fix.nSize = static_cast<uint16_t>(geometry.curN);
                fix.srcStride = static_cast<uint16_t>(tiling_->baseM);
                fix.dstStride = static_cast<uint16_t>(tiling_->baseM);
                fix.quantPre = QuantMode_t::NoQuant;
                Fixpipe<float, L0cT, POLYPHASE_COLUMN_MAJOR_UB>(
                    phaseOut, c0, fix);
            }
            SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
            if (tiling_->singleCoreM != tiling_->baseM || round + 1U < rounds) {
                PipeBarrier<PIPE_ALL>();
            }
            CrossCoreSetFlag<POLYPHASE_SYNC_MODE, PIPE_FIX>(outputBank);
            }
        }
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(1));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        DrainAicProtocol();
    }
