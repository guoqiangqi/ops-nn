template <typename PARAMS_T, typename INDICES_T, typename TYPE_T, typename OFFSET_T>
__aicore__ inline void ScatterNdUpdateDeterministicCommon<PARAMS_T, INDICES_T, TYPE_T, OFFSET_T>::InitMaskGm(
    uint64_t totalSize, GM_ADDR workspace) 
{
    uint64_t blockNum = GetBlockNum();
    uint64_t perCoreInitNum = Ops::Base::CeilDiv(totalSize, blockNum);
    uint64_t alignFactor = LEAST_DEAL_SIZE / sizeof(PARAMS_T);
    perCoreInitNum = Ops::Base::CeilDiv(perCoreInitNum, alignFactor) * alignFactor;

    uint64_t initUsedCore = Ops::Base::CeilDiv(totalSize, perCoreInitNum);
    if (GetBlockIdx() >= initUsedCore) {
        return;
    }
    uint64_t tailCoreInitNum = totalSize - (initUsedCore - 1) * perCoreInitNum;

    uint64_t maskBlockOffset = GetBlockIdx() * perCoreInitNum;
    maskBlockGm.SetGlobalBuffer((__gm__ TYPE_T*)workspace + maskBlockOffset);

    uint64_t maskBlockLen = perCoreInitNum;
    if (GetBlockIdx() == initUsedCore - 1) {
        maskBlockLen = tailCoreInitNum;
    }
    InitGlobalMemory(maskBlockGm, maskBlockLen, static_cast<TYPE_T>(MASK_DEFAULT));
}

template <typename PARAMS_T, typename INDICES_T, typename TYPE_T, typename OFFSET_T>
__aicore__ inline void ScatterNdUpdateDeterministicCommon<PARAMS_T, INDICES_T, TYPE_T, OFFSET_T>::InitBase(
    GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace)
{
    blockIdx = GetBlockIdx();
    indicesUbFactor = tiling_.indicesUbFactor;
    rankSize_ = tiling_.rankSize;

    idxGm.SetGlobalBuffer((__gm__ INDICES_T*)indices);
    updateGm.SetGlobalBuffer((__gm__ PARAMS_T*)updates);
    outputGm.SetGlobalBuffer((__gm__ PARAMS_T*)y);
    maskGm.SetGlobalBuffer((__gm__ TYPE_T*)workspace);
    varIdxGm.SetGlobalBuffer((__gm__ TYPE_T*)workspace + (tiling_.varStorageInAxis + 1));

    InitMaskGm(tiling_.varInAxis, workspace);
    if (blockIdx >= tiling_.calcMaskUsedCoreNum) {
        return;
    }

    this->indiceBlockOffSet = static_cast<TYPE_T>(blockIdx * tiling_.normCoreHandleIdx);

    if (blockIdx == tiling_.calcMaskUsedCoreNum - 1) {
        this->currBlockHandleIdx = tiling_.tailCoreHandleIdx;
    } else {
        this->currBlockHandleIdx = tiling_.normCoreHandleIdx;
    }

    pipe_.InitBuffer(
        indicesQue_, 1, Ops::Base::CeilAlign(tiling_.indicesUbFactor * rankSize_ * sizeof(INDICES_T), UB_AGLIN_VALUE));

    pipe_.InitBuffer(this->strideBuf_, MAX_SHAPE_RANK * sizeof(INDICES_T));
    pipe_.InitBuffer(
        this->outOfstBuf_, Ops::Base::CeilAlign(tiling_.indicesUbFactor * sizeof(OFFSET_T), UB_AGLIN_VALUE));

    pipe_.InitBuffer(this->maxScoreBuf_, HASH_SCORE_BUF_SIZE * sizeof(float));

    indicesBlockLoop_ = tiling_.normBlockLoop;
    indicesTailLoopSize_ = tiling_.normBlockTail;
    if (blockIdx == tiling_.calcMaskUsedCoreNum - 1) {
        indicesBlockLoop_ = tiling_.tailBlockLoop;
        indicesTailLoopSize_ = tiling_.tailBlockTail;
    }

    pipe_.InitBuffer(
        this->sortIndicesQue_, Ops::Base::CeilAlign(tiling_.indicesUbFactor * sizeof(OFFSET_T), UB_AGLIN_VALUE) + SORT_PAD_NUM * UB_AGLIN_VALUE);
    pipe_.InitBuffer(
        deterUpdatesOriginIdxBuf_, Ops::Base::CeilAlign(tiling_.indicesUbFactor * sizeof(uint32_t), UB_AGLIN_VALUE));
    pipe_.InitBuffer(
        deterUniqueIdCountBuf_, Ops::Base::CeilAlign(tiling_.indicesUbFactor * sizeof(int32_t), UB_AGLIN_VALUE) + SORT_PAD_NUM * UB_AGLIN_VALUE);
}

template <typename PARAMS_T, typename INDICES_T, typename TYPE_T, typename OFFSET_T>
__aicore__ inline void ScatterNdUpdateDeterministicCommon<PARAMS_T, INDICES_T, TYPE_T, OFFSET_T>::CopyInIndices(
    uint64_t indicesGmOffset, uint32_t indicesCount)
{
    LocalTensor<INDICES_T> indicesLocal = indicesQue_.AllocTensor<INDICES_T>();

    DataCopyExtParams indicesCopyParams{1, static_cast<uint32_t>(indicesCount * sizeof(INDICES_T)), 0, 0, 0};
    DataCopyPadExtParams<INDICES_T> indicesPadParams{false, 0, 0, 0};
    DataCopyPad(indicesLocal, idxGm[indicesGmOffset], indicesCopyParams, indicesPadParams);
    indicesQue_.EnQue<INDICES_T>(indicesLocal);
}

template <typename PARAMS_T, typename INDICES_T, typename TYPE_T, typename OFFSET_T>
__aicore__ inline uint32_t
ScatterNdUpdateDeterministicCommon<PARAMS_T, INDICES_T, TYPE_T, OFFSET_T>::DeterministicSortAndComputeUniqueIdx(
    int64_t rowLen, LocalTensor<OFFSET_T> indicesSrcLocal, LocalTensor<OFFSET_T> sortIndicesLocal,
    LocalTensor<int32_t> uniqueIdCountLocal, LocalTensor<uint32_t> updatesOriginIdexLocal)
{
    event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIDVToS);
    WaitFlag<HardEvent::V_S>(eventIDVToS);
    LocalTensor<OFFSET_T> shiftSortLocal = sortIndicesLocal[this->shiftOffset_];
    AscendC::Sort<OFFSET_T, true, sortConfig>(
        shiftSortLocal, updatesOriginIdexLocal, indicesSrcLocal, static_cast<uint32_t>(rowLen));
    Duplicate(sortIndicesLocal, (OFFSET_T)-1, this->shiftOffset_);
    SetFlag<HardEvent::V_S>(eventIDVToS);
    WaitFlag<HardEvent::V_S>(eventIDVToS);
    shiftSortLocal(rowLen) = -1;

    event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIdSToV);
    WaitFlag<HardEvent::S_V>(eventIdSToV);
    return this->ComputeUniqueIdNum(sortIndicesLocal, uniqueIdCountLocal, rowLen);
}

template <typename PARAMS_T, typename INDICES_T, typename TYPE_T, typename OFFSET_T>
__aicore__ inline void ScatterNdUpdateDeterministicCommon<PARAMS_T, INDICES_T, TYPE_T, OFFSET_T>::CalcMask()
{
    if (blockIdx >= tiling_.calcMaskUsedCoreNum) {
        return;
    }

    LocalTensor<INDICES_T> strideLocal = this->strideBuf_.template Get<INDICES_T>();
    for (uint32_t i = 0; i < MAX_SHAPE_RANK; i++) {
        strideLocal(i) = static_cast<INDICES_T>(tiling_.strideList[i]);
    }

    int64_t varFirstDimSize = tiling_.varStorageInAxis;
    int64_t varFullDimSize = tiling_.outputStorageShapeSize;
    __gm__ TYPE_T* workspaceMaskAddr = (__gm__ TYPE_T*)(maskGm.GetPhyAddr());
    __gm__ TYPE_T* varIdxGmAddr = (__gm__ TYPE_T*)(varIdxGm.GetPhyAddr());

    uint32_t indicesCount = tiling_.indicesUbFactor;
    for (uint64_t idx = 0; idx < indicesBlockLoop_; idx++) {
        if (idx == indicesBlockLoop_ - 1) {
            indicesCount = indicesTailLoopSize_;
        }
        uint64_t indicesStartGmOffset = blockIdx * tiling_.normCoreHandleIdx + idx * tiling_.indicesUbFactor;

        LocalTensor<OFFSET_T> flatOfstLocal;

        CopyInIndices(indicesStartGmOffset * rankSize_, indicesCount * rankSize_);
        LocalTensor<INDICES_T> indicesLocal = indicesQue_.DeQue<INDICES_T>();

        flatOfstLocal = this->outOfstBuf_.template Get<OFFSET_T>();
        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        this->ComputeOutOfset(indicesLocal, flatOfstLocal, indicesCount, rankSize_);
        indicesQue_.FreeTensor(indicesLocal);

        LocalTensor<float> hashLocal = this->maxScoreBuf_.template Get<float>();
        float maxScore = 0.0f;
        if constexpr (IsSameType<OFFSET_T, int32_t>::value) {
            IndexStatisticInt32(flatOfstLocal, hashLocal, maxScore, indicesCount, tiling_.afterAxis);
        } else {
            IndexStatisticInt64(flatOfstLocal, hashLocal, maxScore, indicesCount, tiling_.afterAxis);
        }

        __local_mem__ OFFSET_T* flatOfstAddr = (__local_mem__ OFFSET_T*)(flatOfstLocal.GetPhyAddr());

        if (maxScore > SORT_HIST_THRESHOLD) {
            asc_vf_call<ScatterNdUpdateSimtWriteVarIdx<PARAMS_T, INDICES_T, TYPE_T, OFFSET_T>>(
                dim3(THREAD_NUM_DETERMINISTIC), indicesCount, varFullDimSize, indicesStartGmOffset, varIdxGmAddr,
                flatOfstAddr);

            LocalTensor<OFFSET_T> indicesSortedLocal = this->sortIndicesQue_.template Get<OFFSET_T>();
            LocalTensor<uint32_t> updatesOriginIdxLocal = deterUpdatesOriginIdxBuf_.template Get<uint32_t>();
            LocalTensor<int32_t> uniqueIdCountLocal = deterUniqueIdCountBuf_.template Get<int32_t>();
            __local_mem__ OFFSET_T* indicesSortedPtr =
                (__local_mem__ OFFSET_T*)(indicesSortedLocal.GetPhyAddr()) + this->shiftOffset_;
            __local_mem__ uint32_t* updatesOriginIdxAddr =
                (__local_mem__ uint32_t*)(updatesOriginIdxLocal.GetPhyAddr());
            __local_mem__ int32_t* uniqueIdCountAddr = (__local_mem__ int32_t*)(uniqueIdCountLocal.GetPhyAddr());
            uint32_t uniqueIdNum = this->DeterministicSortAndComputeUniqueIdx(
                indicesCount, flatOfstLocal, indicesSortedLocal, uniqueIdCountLocal, updatesOriginIdxLocal);

            asc_vf_call<ScatterNdUpdateSimtCalcMaskSort<PARAMS_T, INDICES_T, TYPE_T, OFFSET_T>>(
                dim3(THREAD_NUM_DETERMINISTIC), uniqueIdNum, varFirstDimSize, indicesStartGmOffset,
                workspaceMaskAddr, indicesSortedPtr, updatesOriginIdxAddr, uniqueIdCountAddr, this->tiling_.sliceSize);
        } else {
            asc_vf_call<ScatterNdUpdateSimtCalcMaskUnSort<PARAMS_T, INDICES_T, TYPE_T, OFFSET_T>>(
                dim3(THREAD_NUM_DETERMINISTIC), indicesCount, varFullDimSize, indicesStartGmOffset,
                workspaceMaskAddr, varIdxGmAddr, flatOfstAddr, this->tiling_.sliceSize);
        }
    }
}

template <typename PARAMS_T, typename INDICES_T, typename TYPE_T, typename OFFSET_T>
__aicore__ inline void ScatterNdUpdateDeterministicCommon<PARAMS_T, INDICES_T, TYPE_T, OFFSET_T>::InitUpdateBuffer()
{
    pipe_.Reset();
    pipe_.InitBuffer(inQueX, DOUBLE_BUFFER, Ops::Base::CeilAlign(tiling_.afterAxisFactor * sizeof(PARAMS_T), UB_AGLIN_VALUE));
}
