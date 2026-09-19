/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Dense: tap-major L0, direct-NZ filter ingress and bias loading.
 * Included once inside Conv3dDxOneDimWTilePolyphase; members share its state.
 */

    __aicore__ inline void LoadA1ToA2Tap(
        const PolyphaseWorkGeometry& geometry, uint32_t innerStart, uint32_t mAlign,
        uint32_t channelOffset, uint32_t curK, uint32_t tap,
        LocalTensor<T>& a1, LocalTensor<T>& a2) const
    {
        LoadData3DParamsV2<T> params;
        params.filterH = 1;
        params.filterW = 1;
        params.filterSizeH = false;
        params.filterSizeW = false;
        params.dilationFilterH = 1;
        params.dilationFilterW = 1;
        params.channelSize = static_cast<uint16_t>(GetAlignedCout());
        params.l1H = 1;
        params.l1W = static_cast<uint16_t>(geometry.localA1W);
        params.padList[0] = 0;
        params.padList[1] = 0;
        params.padList[2] = 0;
        params.padList[3] = 255;
        params.strideH = 1;
        params.strideW = 1;
        params.mStartPt = static_cast<uint16_t>(innerStart + tap);
        params.mExtension = static_cast<uint16_t>(mAlign);
        params.kStartPt = static_cast<uint16_t>(channelOffset);
        params.kExtension = static_cast<uint16_t>(curK);
        params.enTranspose = false;
        params.enSmallK = false;
        params.fMatrixCtrl = false;
        LoadDataRepeatParamWithStride repeat;
        repeat.repeatStride = 0;
        repeat.repeatTime = 1;
        repeat.repeatMode = 0;
        repeat.dstStride = static_cast<uint16_t>(Ops::Base::CeilDiv<uint64_t>(mAlign, POLYPHASE_C0));
        SetLoadDataRepeatWithStride(repeat);
        LoadDataWithStride(a2, a1, params);
    }

    __aicore__ inline void LoadB1ToB2Tap(
        uint32_t channelOffset, uint32_t curK, uint32_t curN, uint32_t tap,
        LocalTensor<T>& b1, LocalTensor<T>& b2) const
    {
        const uint32_t channelBlocks = curK / POLYPHASE_C0;
        const uint32_t inputBlocks = GetAlignedCout() / POLYPHASE_C0;
        const uint32_t nFracPitch = tiling_->baseN / POLYPHASE_C0;
        const uint32_t nFracCur = static_cast<uint32_t>(
            Ops::Base::CeilDiv<uint64_t>(curN, POLYPHASE_C0));
        const uint32_t tapOffset = tap * inputBlocks * POLYPHASE_C0 * POLYPHASE_C0;
        LoadData2DParamsV2 params;
        params.ifTranspose = false;
        params.srcStride = static_cast<uint16_t>(nFracPitch);
        params.mStep = static_cast<uint16_t>(nFracCur);
        params.dstStride = static_cast<uint16_t>(nFracCur);
        params.mStartPosition = 0;
        params.kStep = 1;
        for (uint32_t block = 0U; block < channelBlocks; ++block) {
            params.kStartPosition = static_cast<uint16_t>(channelOffset / POLYPHASE_C0 + block);
            LoadData(b2[block * nFracCur * POLYPHASE_C0 * POLYPHASE_C0],
                     b1[tapOffset], params);
        }
    }

    __aicore__ inline void ComputeDensePhaseTile(
        const PolyphaseWorkGeometry& geometry, uint32_t innerStart, uint32_t curM,
        uint32_t outputStride, LocalTensor<T>& a1, LocalTensor<T>& b1,
        LocalTensor<float>& phaseOut) const
    {
        const uint32_t mAlign = Ops::Base::CeilAlign<uint32_t>(curM, POLYPHASE_C0);
        const uint32_t channelTile = static_cast<uint32_t>(memoryLayout_.channelTile);
        const uint32_t a2BankElements = tiling_->baseM * channelTile;
        const uint32_t b2BankElements = tiling_->baseN * channelTile;
        LocalTensor<L0cT> c0(TPosition::CO1, 0, tiling_->baseM * tiling_->baseN);
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        bool firstK = true;
        uint32_t ordinal = 0U;
        // B1 的 tap 轴逆序，倒序读取即可保持物理 tap 的升序累加。
        for (uint32_t tapDown = GetQ(); tapDown > 0U; --tapDown) {
            const uint32_t tap = tapDown - 1U;
            for (uint32_t channel = 0U; channel < GetAlignedCout();
                 channel += channelTile, ++ordinal) {
                const uint32_t curK = MinU32(channelTile, GetAlignedCout() - channel);
                const uint32_t bank = ordinal & 1U;
                const event_t event = static_cast<event_t>(bank);
                LocalTensor<T> a2(TPosition::A2, bank * a2BankElements * sizeof(T), a2BankElements);
                LocalTensor<T> b2(TPosition::B2, bank * b2BankElements * sizeof(T), b2BankElements);
                WaitFlag<HardEvent::M_MTE1>(event);
                LoadA1ToA2Tap(geometry, innerStart, mAlign, channel, curK, tap, a1, a2);
                LoadB1ToB2Tap(channel, curK, geometry.curN, tap, b1, b2);
                SetFlag<HardEvent::MTE1_M>(event);
                WaitFlag<HardEvent::MTE1_M>(event);
                MmadParams mm;
                mm.m = static_cast<uint16_t>(mAlign);
                mm.n = static_cast<uint16_t>(POLYPHASE_C0);
                mm.k = static_cast<uint16_t>(curK);
                mm.cmatrixInitVal = firstK;
                mm.cmatrixSource = false;
                mm.isBias = false;
                Mmad(c0, a2, b2, mm);
                PipeBarrier<PIPE_M>();
                firstK = false;
                SetFlag<HardEvent::M_MTE1>(event);
            }
        }
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(0));
        FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fix;
        fix.params.dnNum = 1;
        fix.params.srcNzMatrixStride = 0;
        fix.params.dstDnMatrixStride = 0;
        fix.params.srcNzC0Stride = 1;
        fix.mSize = static_cast<uint16_t>(mAlign);
        fix.nSize = static_cast<uint16_t>(POLYPHASE_C0);
        fix.srcStride = static_cast<uint16_t>(mAlign);
        fix.dstStride = static_cast<uint16_t>(outputStride);
        fix.quantPre = QuantMode_t::NoQuant;
        Fixpipe<float, L0cT, POLYPHASE_COLUMN_MAJOR_UB>(phaseOut, c0, fix);
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
    }

    __aicore__ inline void PackDenseFilterPhaseDirectNz(
        const PolyphaseWorkGeometry& geometry, uint32_t phase, uint32_t bOffsetBytes) const
    {
        const uint32_t q = GetQ();
        const uint32_t nFracPitch = tiling_->baseN / POLYPHASE_C0;
        const uint32_t fullNBlocks = geometry.curN / POLYPHASE_C0;
        const uint32_t nTail = geometry.curN % POLYPHASE_C0;
        const uint32_t coutBlocks = tiling_->cout / POLYPHASE_C0;
        LocalTensor<T> nz(TPosition::VECIN, 0, GetPhaseB1Elements());
        Duplicate<T>(nz, static_cast<T>(0), GetPhaseB1Elements());
        const event_t event = static_cast<event_t>(0);
        SetFlag<HardEvent::V_MTE2>(event);
        WaitFlag<HardEvent::V_MTE2>(event);
        for (uint32_t h = 0U; h < q; ++h) {
            const uint32_t originalTap = phase + GetStride() * (q - 1U - h);
            const uint32_t hDstOffset =
                h * coutBlocks * nFracPitch * POLYPHASE_C0 * POLYPHASE_C0;
            if (fullNBlocks != 0U) {
                NdDmaParams<T, 4> params;
                params.constantValue = static_cast<T>(0);
                params.loopInfo.loopSize[0] = POLYPHASE_C0;
                params.loopInfo.loopSrcStride[0] = static_cast<uint64_t>(tiling_->cin) * tiling_->wk;
                params.loopInfo.loopDstStride[0] = 1;
                params.loopInfo.loopSize[1] = POLYPHASE_C0;
                params.loopInfo.loopSrcStride[1] = tiling_->wk;
                params.loopInfo.loopDstStride[1] = POLYPHASE_C0;
                params.loopInfo.loopSize[2] = fullNBlocks;
                params.loopInfo.loopSrcStride[2] = static_cast<uint64_t>(POLYPHASE_C0) * tiling_->wk;
                params.loopInfo.loopDstStride[2] = POLYPHASE_C0 * POLYPHASE_C0;
                params.loopInfo.loopSize[3] = coutBlocks;
                params.loopInfo.loopSrcStride[3] =
                    static_cast<uint64_t>(POLYPHASE_C0) * tiling_->cin * tiling_->wk;
                params.loopInfo.loopDstStride[3] = nFracPitch * POLYPHASE_C0 * POLYPHASE_C0;
                const uint64_t srcOffset = static_cast<uint64_t>(geometry.nStart) * tiling_->wk + originalTap;
                DataCopy<T, 4, POLYPHASE_NDDMA_CONFIG>(nz[hDstOffset], filterGm_[srcOffset], params);
            }
            if (nTail != 0U) {
                NdDmaParams<T, 3> tail;
                tail.constantValue = static_cast<T>(0);
                tail.loopInfo.loopSize[0] = POLYPHASE_C0;
                tail.loopInfo.loopSrcStride[0] = static_cast<uint64_t>(tiling_->cin) * tiling_->wk;
                tail.loopInfo.loopDstStride[0] = 1;
                tail.loopInfo.loopSize[1] = nTail;
                tail.loopInfo.loopSrcStride[1] = tiling_->wk;
                tail.loopInfo.loopDstStride[1] = POLYPHASE_C0;
                tail.loopInfo.loopSize[2] = coutBlocks;
                tail.loopInfo.loopSrcStride[2] =
                    static_cast<uint64_t>(POLYPHASE_C0) * tiling_->cin * tiling_->wk;
                tail.loopInfo.loopDstStride[2] = nFracPitch * POLYPHASE_C0 * POLYPHASE_C0;
                const uint64_t srcOffset = static_cast<uint64_t>(
                    geometry.nStart + fullNBlocks * POLYPHASE_C0) * tiling_->wk + originalTap;
                const uint32_t dstOffset = hDstOffset +
                    fullNBlocks * POLYPHASE_C0 * POLYPHASE_C0;
                DataCopy<T, 3, POLYPHASE_NDDMA_CONFIG>(nz[dstOffset], filterGm_[srcOffset], tail);
            }
        }
        SetFlag<HardEvent::MTE2_MTE3>(event);
        WaitFlag<HardEvent::MTE2_MTE3>(event);
        LocalTensor<T> b1(TPosition::B1, bOffsetBytes, GetPhaseB1Elements());
        DataCopy(b1, nz, GetPhaseB1Elements());
        SetFlag<HardEvent::MTE3_V>(event);
        WaitFlag<HardEvent::MTE3_V>(event);
    }

    __aicore__ inline void LoadBiasToBank(
        const PolyphaseWorkGeometry& geometry, uint32_t outputBank, uint32_t mAlign) const
    {
        const uint32_t bankBase = outputBank * GetOutputBankBytes(mAlign);
        const uint32_t biasOffset = bankBase + static_cast<uint32_t>(memoryLayout_.biasOffsetBytes);
        const uint32_t biasElements = static_cast<uint32_t>(memoryLayout_.biasBytes / sizeof(float));
        LocalTensor<float> bias(TPosition::VECIN, biasOffset, biasElements);
        Duplicate<float>(bias, 0.0F, biasElements);
        event_t event = static_cast<event_t>(0);
        SetFlag<HardEvent::V_MTE2>(event);
        WaitFlag<HardEvent::V_MTE2>(event);
        DataCopyExtParams copy;
        copy.blockCount = 1U;
        copy.blockLen = geometry.curN * sizeof(float);
        copy.srcStride = 0U;
        copy.dstStride = 0U;
        const uint32_t blockElements = POLYPHASE_DATA_BLOCK_BYTES / sizeof(float);
        const uint8_t rightPadding = static_cast<uint8_t>(
            (blockElements - geometry.curN % blockElements) % blockElements);
        DataCopyPadExtParams<float> pad{true, 0U, rightPadding, 0.0F};
        DataCopyPad<float>(bias, biasGm_[geometry.nStart], copy, pad);
        event = static_cast<event_t>(0);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
    }
