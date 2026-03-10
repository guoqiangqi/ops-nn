/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_put_with_sort_v2.h
 * \brief
 */

#ifndef INDEX_PUT_WITH_SORT_V2_SIMD_H
#define INDEX_PUT_WITH_SORT_V2_SIMD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "index_put_with_sort_v2_struct.h"

namespace AscendC
{

template<typename TX, typename TIDX, bool ACCUMULATE, bool ALL_INDEXED, bool INDEXED_BLOCK_MODE>
class IndexPutWithSortV2SIMDKernel {
public:
    __aicore__ inline IndexPutWithSortV2SIMDKernel(TPipe *pipe, const IndexPutWithSortV2SimdTilingData *tilingData)
        : Ppipe_(pipe), tiling_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR sortIndices, GM_ADDR posIdx, GM_ADDR values,
        GM_ADDR output)
    {
        outputGm_.SetGlobalBuffer((__gm__ TX *)output);
        indicesGm_.SetGlobalBuffer((__gm__ TIDX *)sortIndices);
        posIdxGm_.SetGlobalBuffer((__gm__ int32_t *)posIdx);
        valuesGm_.SetGlobalBuffer((__gm__ TX *)values);

        Ppipe_->InitBuffer(tilingBuf_, TILING_NUM * sizeof(int64_t));
    }

    __aicore__ inline void Process()
    {
        __gm__ TX *output = (__gm__ TX *)outputGm_.GetPhyAddr();
        __gm__ TX *values = (__gm__ TX *)valuesGm_.GetPhyAddr();
        __gm__ TIDX *sortIndices = (__gm__ TIDX *)indicesGm_.GetPhyAddr();
        __gm__ int32_t *posIdx = (__gm__ int32_t *)posIdxGm_.GetPhyAddr();
    }

private:
    TPipe *Ppipe_;
    const IndexPutWithSortV2SimdTilingData *tiling_;

    AscendC::GlobalTensor<SELF_TYPE> outputGm_;
    AscendC::GlobalTensor<IDX_TYPE> indicesGm_;
    AscendC::GlobalTensor<int32_t> posIdxGm_;
    AscendC::GlobalTensor<SELF_TYPE> valuesGm_;

    AscendC::GlobalTensor<CAST_TYPE> valuesTempSumWsGm_;
    AscendC::GlobalTensor<IDX_TYPE> indexSumWsGm_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> indexQue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> posidxQue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> valueQue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> valueSumQue_;
    TBuf<TPosition::VECCALC> valueCastBuff_;

    IDX_T indexValue_=-1;
    IDX_T startIdx_=-1;
    IDX_T endIdx_=-1;
};

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void GetComputeRangeIdx() 
{
    int64_t gmOffset = 128;
    IDX_T afterIdx = (GetBlockIdx() * 2 + 1) * gmOffset;
    if (indexSumWsGm_(afterIdx) == - 1 ){ // 当前核本身没有起始点
        return;
    }
    IDX_T preCoreAfterIdx = afterIdx - gmOffset * 2;
    if (preCoreAfterIdx  > 0 && indexSumWsGm_(preCoreAfterIdx) == indexSumWsGm_(afterIdx) ){ // 当前核是中间位置
        return;
    }
    startIdx_ = afterIdx;
    indexValue_ = indexSumWsGm_(afterIdx);
    for (IDX_T idx = startIdx_ + gmOffset; idx += gmOffset * 2;idx < gmOffset * 2 * coreNum) {
        if (indexSumWsGm_(idx) == indexSumWsGm_(afterIdx)) { // 结束于某个核前半部分
            endIdx_ = idx;
            break;
        }
    }
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void CopyInValueFromWs(int64_t offset, int64_t dataLen)
{
    DataCopyExtParams inParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(dataLen * sizeof(CAST_TYPE)), 0, 0, 0 };
    DataCopyPadExtParams<CAST_TYPE> padParams = { false, 0, 0, 0 };
    LocalTensor<CAST_TYPE> valueLocal = valueQue_.AllocTensor<CAST_TYPE>();
    DataCopyPad(valueLocal, valuesTempSumWsGm_[offset], inParams, padParams);
    valueQue_.EnQue(valueLocal);
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void GetSumValueStep2(int64_t count) {
    LocalTensor<CAST_TYPE> valueLocal = valueQue_.DeQue<CAST_TYPE>();
    __local_mem__ CAST_TYPE* valueAddr = (__ubuf__ CAST_TYPE*)valueLocal.GetPhyAddr();
    LocalTensor<CAST_TYPE> valueSumLocal = valueCastBuff_.Get<CAST_TYPE>();
    __local_mem__ CAST_TYPE* valueSumAddr = (__ubuf__ CAST_TYPE*)valueSumLocal.GetPhyAddr();
    
    uint32_t vfLen = platform::GetVRegSize() / sizeof(CAST_TYPE);
    uint16_t loopCnt = (count + vfLen - 1) / vfLen;
    uint32_t maskCount = static_cast<uint32_t>(count);
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<CAST_TYPE> valueReg;
        AscendC::MicroAPI::RegTensor<CAST_TYPE> sumReg;
        AscendC::MicroAPI::MaskReg valueMaskReg;
        for (uint16_t i = 0; i < loopCnt; i++) {
            valueMaskReg = AscendC::MicroAPI::UpdateMask<CAST_TYPE>(maskCount);
            auto addrOfst = i * vfLen;
            DataCopy(valueReg, valueAddr + addrOfst);
            DataCopy(sumReg, valueSumAddr + addrOfst);
            if (IsSameType<SELF_TYPE, int64_t>::bool) {
                AscendC::MicroAPI::Or(sumReg, sumReg, valueReg, valueMaskReg);
            } else {
                AscendC::MicroAPI::Add(sumReg, sumReg, valueReg, valueMaskReg);
            }
            DataCopy(valueSumAddr + addrOfst, sumReg, valueMaskReg);
        }
    }
}

constexpr static AscendC::MicroAPI::CastTrait castTraitFloatTo16 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void CastSumValueStep2(int64_t count) {
    LocalTensor<CAST_TYPE> valueSumLocal = valueCastBuff_.Get<CAST_TYPE>();
    __local_mem__ CAST_TYPE* valueSumAddr = (__ubuf__ CAST_TYPE*)valueSumLocal.GetPhyAddr();
    LocalTensor<CAST_TYPE> valueResult = valueSumQue_.DeQue<SELF_TYPE>();
    __local_mem__ CAST_TYPE* valueResultAddr = (__ubuf__ CAST_TYPE*)valueResult.GetPhyAddr();
    
    uint32_t vfLen = platform::GetVRegSize() / sizeof(CAST_TYPE);
    uint16_t loopCnt = (count + vfLen - 1) / vfLen;
    uint32_t maskCount = static_cast<uint32_t>(count);
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<CAST_TYPE> valueSumReg;
        AscendC::MicroAPI::RegTensor<SELF_TYPE> valueResultReg;
        AscendC::MicroAPI::MaskReg valueMaskReg;
        for (uint16_t i = 0; i < loopCnt; i++) {
            valueMaskReg = AscendC::MicroAPI::UpdateMask<CAST_TYPE>(maskCount);
            auto addrOfst = i * vfLen;
            DataCopy(valueSumReg, valueSumAddr + addrOfst);
            AscendC::MicroAPI::Cast<SELF_TYPE, CAST_TYPE, castTraitFloatTo16>(valueResultReg, valueSumReg, valueMaskReg);
            DataCopy(valueResultAddr + addrOfst, valueResultReg, valueMaskReg);
        }
    }
}

template <typename VAR_T>
__aicore__ inline void PIPE_E() {
    event_t eventIdVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(VAR_T));
    SetFlag<VAR_T>(eventIdVToMte2);
    WaitFlag<VAR_T>(eventIdVToMte2);
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void ProcessSecondStep()
{
    if (GetBlockIdx() >= tilingData_.usedCoreNumBefore) {
        return;
    }
    pipe_.Reset(); //
    pipe_.InitBuffer(valueQue_, DOUBLE_BUFFER, tilingData_.ubFactor * sizeof(CAST_TYPE));
    pipe_.InitBuffer(valueCastBuff_, DOUBLE_BUFFER, tilingData_.ubFactor * sizeof(CAST_TYPE));
    if constexpr (IS_CAST) {
        pipe_.InitBuffer(valueSumQue_, DOUBLE_BUFFER, tilingData_.ubFactor * sizeof(VAR_T));
    }

    GetComputeRangeIdx();
    PIPE_E<HardEvent::S_V>();
    int64_t gmOffset = 128;
    Duplicate(valueCastBuff_, (CAST_TYPE)0, tilingData_.nonIndexedDimSize_);
    for (int32_t i = 0; i < tiling_->colLoop; i++) {
        int64_t colOffset = i * tiling_->ubFactor_;
        int64_t curUbFactor = (i == tiling_->colLoop -1) ? tiling_->ubTailFactor_ : tiling_->ubFactor_;
        for (IDX_T idx = startIdx_ / gmOffset; idx <= endIdx_/gmOffset; idx++) {
            PIPE_E<HardEvent::V_S>();
            if (indexSumWsGm_(idx) == -1) {
                continue;
            }
            CopyInValueFromWs(idx * tiling_->nonIndexedDimSize_ + colOffset, curUbFactor);
            GetSumValueStep2(curUbFactor);   // castbuf
        }

        if constexpr (IS_CAST) {
            CastSumValueStep2(curUbFactor); // out
            LocalTensor<CAST_TYPE> valueLocal = valueSumQue_.DeQue();
            DataCopyExtParams outParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(dataLen * sizeof(SELF_TYPE)), 0, 0, 0 };
            DataCopyPad(outputGm_[indexValue_ * tiling_->nonIndexedDimSize_ + colOffset], valueLocal, outParams);
            valueSumQue_.FreeTensor(valueLocal);
        } else {
            LocalTensor<CAST_TYPE> valueLocal = valueCastBuff_.Get();
            DataCopyExtParams outParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(dataLen * sizeof(SELF_TYPE)), 0, 0, 0 };
            PIPE_E<HardEvent::V_MTE3>();
            DataCopyPad(outputGm_[indexValue_ * tiling_->nonIndexedDimSize_ + colOffset], valueLocal, outParams);
        }
    }
}


__aicore__ inline void Process()
{
    // ProcessFirstStep(preAxisIdx);
    AscendC::SyncAll();

    ProcessSecondStep();
}  // namespace AscendC

#endif // INDEX_PUT_WITH_SORT_V2_H