/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Polyphase data movement and format conversion members.
 * Included only inside Conv3dDxOneDimWTilePolyphase.
 */

    // Shared A1 ingress and output movement.
    template <typename DataType>
    __aicore__ inline void ZeroL1(const LocalTensor<DataType>& tensor) const
    {
        InitConstValueParams<DataType> params;
        params.repeatTimes = 1;
        params.blockNum = static_cast<uint16_t>(
            tensor.GetSize() * sizeof(DataType) / POLYPHASE_DATA_BLOCK_BYTES);
        params.dstGap = 0;
        params.initValue = static_cast<DataType>(0);
        Fill(tensor, params);
    }

    __aicore__ inline void LoadA1(const PolyphaseWorkGeometry& geometry, LocalTensor<T>& a1) const
    {
        ZeroL1(a1);
        int64_t end = 0;
        int64_t ignoredStart = 0;
        if (!Conv3DPolyphaseContract::TrySignedWindow(
                geometry.uStart, GetQ() - 1U, geometry.localA1W, ignoredStart, end)) {
            return;
        }
        const int64_t validStart = geometry.xStart > 0 ? geometry.xStart : 0;
        const int64_t sourceLast = static_cast<int64_t>(tiling_->wo) - 1;
        const int64_t validEnd = end < sourceLast ? end : sourceLast;
        if (validStart <= validEnd) {
            const uint32_t srcCols = static_cast<uint32_t>(validEnd - validStart + 1);
            const uint32_t dstCol = static_cast<uint32_t>(validStart - geometry.xStart);
            const uint32_t channelStart = IsDenseNzIngress() ? 0U : geometry.nStart;
            const uint32_t channelCount = IsDenseNzIngress() ? tiling_->cout : geometry.curN;
            uint64_t srcOffset = 0U;
            if (!Conv3DPolyphaseContract::TryNcdhwElementRange(
                    geometry.batchIdx, channelStart, static_cast<uint64_t>(validStart),
                    channelCount, srcCols, tiling_->batch, tiling_->cout, tiling_->wo,
                    gmAccess_.x.batchStrideElements, gmAccess_.x.elementCount, srcOffset)) {
                return;
            }
            Dn2NzParams params;
            params.dnNum = 1;
            params.nValue = static_cast<uint16_t>(srcCols);
            params.dValue = channelCount;
            params.srcDnMatrixStride = tiling_->wo;
            params.srcDValue = tiling_->wo;
            params.dstNzMatrixStride = geometry.localA1W * POLYPHASE_C0;
            params.dstNzC0Stride = static_cast<uint16_t>(geometry.localA1W);
            params.dstNzNStride = 1;
            DataCopy(a1[dstCol * POLYPHASE_C0], dedyGm_[srcOffset], params);
        }
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline uint32_t GetOutputRowAlign(uint32_t mAlign) const
    {
        // s=2 的 Interleave 产物是紧凑 [N, 2M]；s=3/4/5 的逐行 Gather 才需向量补齐。
        return GetStride() == 2U ? GetStride() * mAlign :
                                  Ops::Base::CeilAlign<uint32_t>(GetStride() * mAlign, POLYPHASE_VECTOR_BF16);
    }

    __aicore__ inline uint32_t GetOutputBankElements(uint32_t mAlign) const
    {
        const uint32_t slot = tiling_->baseN * mAlign;
        const uint32_t dst = tiling_->baseN * GetOutputRowAlign(mAlign);
        const uint32_t index = GetStride() == 2U ? 0U : GetOutputRowAlign(mAlign);
        return GetStride() * slot + dst + index;
    }

    __aicore__ inline uint32_t GetOutputSourceOffsetBytes(uint32_t mAlign,
                                                          uint32_t outputBank) const
    {
        return outputBank * GetOutputBankBytes(mAlign) +
               (IsDenseNzIngress() ? static_cast<uint32_t>(memoryLayout_.phaseBf16OffsetBytes) : 0U);
    }

    __aicore__ inline uint32_t GetOutputTransformOffsetBytes(uint32_t mAlign,
                                                              uint32_t outputBank) const
    {
        const uint32_t bankBase = outputBank * GetOutputBankBytes(mAlign);
        if (IsDenseNzIngress()) {
            return bankBase + static_cast<uint32_t>(memoryLayout_.outputOffsetBytes);
        }
        const uint32_t phaseBytes = GetStride() * tiling_->baseN * mAlign * sizeof(T);
        return bankBase + phaseBytes;
    }

    __aicore__ inline uint32_t GetOutputIndexOffsetBytes(uint32_t mAlign,
                                                           uint32_t outputBank) const
    {
        const uint32_t outputRowAlign = GetOutputRowAlign(mAlign);
        if (IsDenseNzIngress()) {
            return outputBank * GetOutputBankBytes(mAlign) +
                   static_cast<uint32_t>(memoryLayout_.indexOffsetBytes);
        }
        return GetOutputTransformOffsetBytes(mAlign, outputBank) +
               tiling_->baseN * outputRowAlign * sizeof(T);
    }

    __aicore__ inline uint32_t GetOutputBankBytes(uint32_t mAlign) const
    {
        return IsDenseNzIngress() ? static_cast<uint32_t>(memoryLayout_.outputBankPitchBytes) :
                                    GetOutputBankElements(mAlign) * sizeof(T);
    }

    __aicore__ inline void SetOutputGatherIndex(LocalTensor<uint16_t>& index, uint32_t mAlign,
                                                uint32_t outputRowAlign) const
    {
        const uint32_t slotElements = tiling_->baseN * mAlign;
        const uint32_t valid = GetStride() * mAlign;
        for (uint32_t w = 0; w < outputRowAlign; ++w) {
            const uint32_t src = w < valid ? (w % GetStride()) * slotElements + w / GetStride() : 0U;
            index.SetValue(w, static_cast<uint16_t>(src));
        }
        const event_t event = static_cast<event_t>(0);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
    }

    __aicore__ inline void TransformAndStore(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                             uint32_t curM, uint32_t mAlign, uint32_t outputBank,
                                             bool loadBias) const
    {
        const uint32_t slotElements = tiling_->baseN * mAlign;
        const uint32_t outputRowAlign = GetOutputRowAlign(mAlign);
        if (IsDenseNzIngress()) {
            const uint32_t bankBase = outputBank * GetOutputBankBytes(mAlign);
            LocalTensor<float> source(
                TPosition::VECIN, bankBase + static_cast<uint32_t>(memoryLayout_.sourceOffsetBytes),
                GetStride() * slotElements);
            LocalTensor<float> bias(
                TPosition::VECIN, bankBase + static_cast<uint32_t>(memoryLayout_.biasOffsetBytes),
                tiling_->baseN);
            LocalTensor<T> phase(
                TPosition::VECIN, bankBase + static_cast<uint32_t>(memoryLayout_.phaseBf16OffsetBytes),
                GetStride() * slotElements);
            if (tiling_->isBiasFullLoad != 0U) {
                if (loadBias) {
                    LoadBiasToBank(geometry, outputBank, mAlign);
                }
                PolyphaseAddBiasCast(
                    reinterpret_cast<__ubuf__ float*>(source.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ float*>(bias.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(phase.GetPhyAddr()),
                    static_cast<uint16_t>(GetStride()), static_cast<uint16_t>(geometry.curN),
                    static_cast<uint16_t>(tiling_->baseN), static_cast<uint16_t>(mAlign));
            } else {
                PolyphaseCastNoBias(
                    reinterpret_cast<__ubuf__ float*>(source.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(phase.GetPhyAddr()),
                    static_cast<uint16_t>(GetStride()), static_cast<uint16_t>(geometry.curN),
                    static_cast<uint16_t>(tiling_->baseN), static_cast<uint16_t>(mAlign));
            }
        }
        const uint32_t dstOffsetBytes = GetOutputTransformOffsetBytes(mAlign, outputBank);
        LocalTensor<T> dst(TPosition::VECIN, dstOffsetBytes, tiling_->baseN * outputRowAlign);
        const uint32_t srcOffsetBytes = GetOutputSourceOffsetBytes(mAlign, outputBank);
        LocalTensor<T> src(TPosition::VECIN, srcOffsetBytes, GetStride() * slotElements);
        if (GetStride() == 2U) {
            const uint32_t vfLen = POLYPHASE_VECTOR_BF16;
            const uint16_t repeats =
                static_cast<uint16_t>(Ops::Base::CeilDiv<uint64_t>(slotElements, vfLen));
            PolyphaseCompactK::InterleaveKernelSplitNormal<T>(
                reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(src[slotElements].GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()),
                reinterpret_cast<__ubuf__ T*>(dst[vfLen].GetPhyAddr()),
                vfLen, vfLen * 2U, repeats);
        } else {
            const uint32_t indexOffsetBytes = GetOutputIndexOffsetBytes(mAlign, outputBank);
            LocalTensor<uint16_t> index(TPosition::VECIN, indexOffsetBytes, outputRowAlign);
            SetOutputGatherIndex(index, mAlign, outputRowAlign);
            switch (GetStride()) {
            case 3U:
                GatherPhaseMajorToW<3>(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), static_cast<uint16_t>(geometry.curN),
                    static_cast<uint16_t>(mAlign), static_cast<uint16_t>(outputRowAlign));
                break;
            case 4U:
                GatherPhaseMajorToW<4>(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), static_cast<uint16_t>(geometry.curN),
                    static_cast<uint16_t>(mAlign), static_cast<uint16_t>(outputRowAlign));
                break;
            case 5U:
                GatherPhaseMajorToW<5>(reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(src.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ T*>(dst.GetPhyAddr()), static_cast<uint16_t>(geometry.curN),
                    static_cast<uint16_t>(mAlign), static_cast<uint16_t>(outputRowAlign));
                break;
            default:
                return;
            }
        }
        const event_t event = static_cast<event_t>(0);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        const uint32_t validW = GetStride() * curM;
        uint64_t outputPosition = 0U;
        if (!Conv3DPolyphaseContract::TryAddU64(geometry.uStart, innerStart, outputPosition) ||
            !Conv3DPolyphaseContract::TryMulU64(GetStride(), outputPosition, outputPosition)) {
            return;
        }
        if (IsDenseNzIngress()) {
            DataCopyExtParams copy;
            copy.blockCount = 1U;
            copy.blockLen = validW * sizeof(T);
            copy.srcStride = 0U;
            copy.dstStride = 0U;
            for (uint32_t n = 0U; n < geometry.curN; ++n) {
                uint64_t gmOffset = 0U;
                if (!Conv3DPolyphaseContract::TryNcdhwElementRange(
                        geometry.batchIdx, geometry.nStart + n, outputPosition, 1U, validW,
                        tiling_->batch, tiling_->cin, tiling_->wi, gmAccess_.y.batchStrideElements,
                        gmAccess_.y.elementCount, gmOffset)) {
                    return;
                }
                DataCopyPad<T>(yGm_[gmOffset], dst[n * outputRowAlign], copy);
            }
            return;
        }
        DataCopyExtParams copy;
        copy.blockCount = static_cast<uint16_t>(geometry.curN);
        copy.blockLen = validW * sizeof(T);
        copy.srcStride = (outputRowAlign - validW) * sizeof(T) / POLYPHASE_DATA_BLOCK_BYTES;
        copy.dstStride = (tiling_->wi - validW) * sizeof(T);
        uint64_t gmOffset = 0U;
        if (!Conv3DPolyphaseContract::TryNcdhwElementRange(
                geometry.batchIdx, geometry.nStart, outputPosition, geometry.curN, validW,
                tiling_->batch, tiling_->cin, tiling_->wi, gmAccess_.y.batchStrideElements,
                gmAccess_.y.elementCount, gmOffset)) {
            return;
        }
        DataCopyPad<T>(yGm_[gmOffset], dst, copy);
    }

    // Depthwise loads and filter packing.
    __aicore__ inline void LoadA1ToA2(const PolyphaseWorkGeometry& geometry, uint32_t innerStart,
                                      uint32_t mAlign, uint32_t kOffset, uint32_t curK,
                                      LocalTensor<T>& a1, LocalTensor<T>& a2) const
    {
        LoadData3DParamsV2<T> params;
        params.filterH = 1;
        params.filterW = static_cast<uint8_t>(GetQ());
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
        params.mStartPt = static_cast<uint16_t>(innerStart);
        params.mExtension = static_cast<uint16_t>(mAlign);
        params.kStartPt = static_cast<uint16_t>(kOffset);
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

    __aicore__ inline void LoadB1ToB2(uint32_t kOffset, uint32_t curK,
                                      uint32_t curN, LocalTensor<T>& b1, LocalTensor<T>& b2) const
    {
        const uint32_t q = GetQ();
        const uint32_t firstCoutBlock = kOffset / (q * POLYPHASE_C0);
        const uint32_t coutBlocks = curK / (q * POLYPHASE_C0);
        const uint32_t nFracPitch = tiling_->baseN / POLYPHASE_C0;
        const uint32_t nFracCur = static_cast<uint32_t>(Ops::Base::CeilDiv<uint64_t>(curN, POLYPHASE_C0));
        LoadData2DParamsV2 params;
        params.ifTranspose = false;
        params.srcStride = static_cast<uint16_t>(nFracPitch);
        params.mStep = static_cast<uint16_t>(nFracCur);
        params.dstStride = static_cast<uint16_t>(nFracCur);
        params.mStartPosition = 0;
        params.kStep = static_cast<uint16_t>(q);
        for (uint32_t block = 0; block < coutBlocks; ++block) {
            params.kStartPosition = static_cast<uint16_t>((firstCoutBlock + block) * q);
            LoadData(b2[block * q * nFracCur * POLYPHASE_C0 * POLYPHASE_C0], b1, params);
        }
    }

    __aicore__ inline void SetFilterGatherIndex(LocalTensor<uint16_t>& index) const
    {
        const uint32_t q = GetQ();
        const uint32_t kCompact = GetKCompact();
        // B1 的 16x16 分形内存序是 N-lane 在外、K-lane 在内。
        // 一个 VReg 先收集前 8 个 N lane 的完整 16 个 K lane；第二个 VReg
        // 复用相同索引并把 raw 基址推进 8*Kcompact。
        for (uint32_t n = 0; n < 8U; ++n) {
            for (uint32_t cout = 0; cout < POLYPHASE_C0; ++cout) {
                index.SetValue(n * POLYPHASE_C0 + cout,
                    static_cast<uint16_t>(n * kCompact + cout * q));
            }
        }
        const event_t event = static_cast<event_t>(0);
        SetFlag<HardEvent::S_V>(event);
        WaitFlag<HardEvent::S_V>(event);
    }

    __aicore__ inline void PackFilterPhase(const PolyphaseWorkGeometry& geometry, uint32_t phase,
                                           uint32_t bOffsetBytes) const
    {
        const uint32_t rawElements = GetPhaseB1Elements();
        const uint32_t rawBytes = rawElements * sizeof(T);
        LocalTensor<T> raw(TPosition::VECIN, 0, rawElements);
        LocalTensor<T> nz(TPosition::VECIN, rawBytes, rawElements);
        LocalTensor<uint16_t> index(TPosition::VECIN, 2U * rawBytes, POLYPHASE_VECTOR_BF16);
        Duplicate<T>(raw, static_cast<T>(0), rawElements);
        event_t event = static_cast<event_t>(0);
        SetFlag<HardEvent::V_MTE2>(event);
        WaitFlag<HardEvent::V_MTE2>(event);
        NdDmaParams<T, 2> params;
        params.loopInfo.loopSize[0] = GetQ();
        params.loopInfo.loopSrcStride[0] = GetStride();
        params.loopInfo.loopDstStride[0] = 1;
        params.loopInfo.loopSize[1] = geometry.curN;
        params.loopInfo.loopSrcStride[1] = tiling_->wk;
        params.loopInfo.loopDstStride[1] = (POLYPHASE_C0 + 1U) * GetQ();
        const uint64_t srcOffset = static_cast<uint64_t>(geometry.nStart) * tiling_->wk + phase;
        DataCopy<T, 2, POLYPHASE_NDDMA_CONFIG>(raw, filterGm_[srcOffset], params);
        event = static_cast<event_t>(0);
        SetFlag<HardEvent::MTE2_V>(event);
        WaitFlag<HardEvent::MTE2_V>(event);
        PolyphaseFilterDn2Nz(
            reinterpret_cast<__ubuf__ uint16_t*>(index.GetPhyAddr()),
            reinterpret_cast<__ubuf__ T*>(raw.GetPhyAddr()),
            reinterpret_cast<__ubuf__ T*>(nz.GetPhyAddr()),
            static_cast<uint16_t>(GetAlignedCout() / POLYPHASE_C0),
            static_cast<uint16_t>(GetQ()), static_cast<uint16_t>(GetKCompact()));
        event = static_cast<event_t>(0);
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        LocalTensor<T> b1(TPosition::B1, bOffsetBytes, GetPhaseB1Elements());
        DataCopy(b1, nz, GetPhaseB1Elements());
        // 下一相位会复用同一 raw/nz UB，必须等本次 MTE3 完成后再让 V 覆写。
        event = static_cast<event_t>(0);
        SetFlag<HardEvent::MTE3_V>(event);
        WaitFlag<HardEvent::MTE3_V>(event);
    }
    // Dense direct-NZ loads and bias ingress.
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
    // Coarse channel-chunk loads.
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
