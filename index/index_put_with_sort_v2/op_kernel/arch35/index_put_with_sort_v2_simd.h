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

namespace IndexPutWithSortV2 {
using namespace AscendC;

constexpr static AscendC::MicroAPI::CastTrait castTraitFloatTo16 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t TWO = 2;
constexpr uint32_t HIGH_TYPE = 4;
constexpr uint32_t UB_BLOCK = 512;
constexpr uint32_t IDX_BLOCK = 128;

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
class IndexPutWithSortV2SIMDKernel {
public:
    __aicore__ inline IndexPutWithSortV2SIMDKernel(TPipe *pipe, const IndexPutWithSortV2SimdTilingData *tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR sortIndices, GM_ADDR posIdx, GM_ADDR values,
        GM_ADDR output, GM_ADDR workspace);

    __aicore__ inline void ProcessSecondStep();

    __aicore__ inline void GetComputeRangeIdx();
    __aicore__ inline void CopyInValueFromWs(int64_t offset, int64_t dataLen);
    __aicore__ inline void GetSumValueStep2(int64_t count);
    __aicore__ inline void CastSumValueStep2(int64_t count);
    __aicore__ inline void Process();

private:
    TPipe *pipe_;
    const IndexPutWithSortV2SimdTilingData *tilingData_;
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

    IDX_TYPE indexValue_=-1;
    IDX_TYPE startIdx_=-1;
    IDX_TYPE endIdx_=-1;

    constexpr static uint32_t V_REG_SIZE = 32;

    int64_t valueCols_{0};
    int64_t blockId_{0};
    int64_t blockNum_{0};
    int64_t rowUseCoreNum_{0};
    int64_t colUseCoreNum_{0};
    int64_t indexFactor_{0};
    int64_t rowBlockFactor_{0};
    int64_t lastLoopRepateCount_{0};
    int64_t lastLoopPreIndex_{-1};
    int64_t dupIdxStart_{0};
    int64_t valueTmpCols_{0};
    int64_t indexBlockNum_{0};

    int64_t lastLoopIdxCount_{0};
};

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::Init(GM_ADDR self, GM_ADDR sortIndices, 
            GM_ADDR posIdx, GM_ADDR values, GM_ADDR output, GM_ADDR workspace)
{

}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::GetComputeRangeIdx() 
{
    int64_t gmOffset = 128;
    IDX_TYPE afterIdx = (GetBlockIdx() * 2 + 1) * gmOffset;
    if (indexSumWsGm_(afterIdx) == - 1 ){ // 当前核本身没有起始点
        return;
    }
    IDX_TYPE preCoreAfterIdx = afterIdx - gmOffset * 2;
    if (preCoreAfterIdx  > 0 && indexSumWsGm_(preCoreAfterIdx) == indexSumWsGm_(afterIdx) ){ // 当前核是中间位置
        return;
    }
    startIdx_ = afterIdx;
    indexValue_ = indexSumWsGm_(afterIdx);
    for (IDX_TYPE idx = startIdx_ + gmOffset; idx += gmOffset * 2;idx < gmOffset * 2 * tilingData_->rowUseCoreNum * tilingData_->colUseCoreNum) {
        if (indexSumWsGm_(idx) == indexSumWsGm_(afterIdx)) { // 结束于某个核前半部分
            endIdx_ = idx;
            break;
        }
    }
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::CopyInValueFromWs(int64_t offset, int64_t dataLen)
{
    DataCopyExtParams inParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(dataLen * sizeof(CAST_TYPE)), 0, 0, 0 };
    DataCopyPadExtParams<CAST_TYPE> padParams = { false, 0, 0, 0 };
    LocalTensor<CAST_TYPE> valueLocal = valueQue_.AllocTensor<CAST_TYPE>();
    DataCopyPad(valueLocal, valuesTempSumWsGm_[offset], inParams, padParams);
    valueQue_.EnQue(valueLocal);
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::GetSumValueStep2(int64_t count) {
    LocalTensor<CAST_TYPE> valueLocal = valueQue_.DeQue<CAST_TYPE>();
    __local_mem__ CAST_TYPE* valueAddr = (__ubuf__ CAST_TYPE*)valueLocal.GetPhyAddr();
    LocalTensor<CAST_TYPE> valueSumLocal = valueCastBuff_.Get<CAST_TYPE>();
    __local_mem__ CAST_TYPE* valueSumAddr = (__ubuf__ CAST_TYPE*)valueSumLocal.GetPhyAddr();
    
    uint32_t vfLen = 32 / sizeof(CAST_TYPE);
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
            if constexpr(IsSameType<SELF_TYPE, bool>::value) {
                AscendC::MicroAPI::Or(sumReg, sumReg, valueReg, valueMaskReg);
            } else {
                AscendC::MicroAPI::Add(sumReg, sumReg, valueReg, valueMaskReg);
            }
            DataCopy(valueSumAddr + addrOfst, sumReg, valueMaskReg);
        }
    }
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::CastSumValueStep2(int64_t count) {
    LocalTensor<CAST_TYPE> valueSumLocal = valueCastBuff_.Get<CAST_TYPE>();
    __local_mem__ CAST_TYPE* valueSumAddr = (__ubuf__ CAST_TYPE*)valueSumLocal.GetPhyAddr();
    LocalTensor<CAST_TYPE> valueResult = valueSumQue_.DeQue<SELF_TYPE>();
    __local_mem__ CAST_TYPE* valueResultAddr = (__ubuf__ CAST_TYPE*)valueResult.GetPhyAddr();
    
    uint32_t vfLen = 32 / sizeof(CAST_TYPE);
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

// template <typename VAR_T>
// // __aicore__ inline void PIPE_E() {
//     event_t eventIdVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(VAR_T));
//     SetFlag<VAR_T>(eventIdVToMte2);
//     WaitFlag<VAR_T>(eventIdVToMte2);
// }

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::ProcessSecondStep()
{
    if (GetBlockIdx() >= tilingData_->rowUseCoreNum * tilingData_->colUseCoreNum) {
        return;
    }
    pipe_->Reset(); //
    pipe_->InitBuffer(valueQue_, DOUBLE_BUFFER, tilingData_->ubFactor * sizeof(CAST_TYPE));
    pipe_->InitBuffer(valueCastBuff_, DOUBLE_BUFFER, tilingData_->ubFactor * sizeof(CAST_TYPE));
    if constexpr (IS_CAST) {
        pipe_->InitBuffer(valueSumQue_, DOUBLE_BUFFER, tilingData_->ubFactor * sizeof(SELF_TYPE));
    }

    GetComputeRangeIdx();
    // PIPE_E<HardEvent::S_V>();
    int64_t gmOffset = 128;
    Duplicate(valueCastBuff_, (CAST_TYPE)0, tilingData_->nonIndexedDimSize);
    for (int32_t i = 0; i < tilingData_->colLoop; i++) {
        int64_t colOffset = i * tilingData_->ubFactor;
        int64_t curUbFactor = (i == tilingData_->colLoop -1) ? tilingData_->ubTailFactor : tilingData_->ubFactor;
        for (IDX_TYPE idx = startIdx_ / gmOffset; idx <= endIdx_/gmOffset; idx++) {
            // PIPE_E<HardEvent::V_S>();
            if (indexSumWsGm_(idx) == -1) {
                continue;
            }
            CopyInValueFromWs(idx * tilingData_->nonIndexedDimSize + colOffset, curUbFactor);
            GetSumValueStep2(curUbFactor);   // castbuf
        }

        if constexpr (IS_CAST) {
            CastSumValueStep2(curUbFactor); // out
            LocalTensor<CAST_TYPE> valueLocal = valueSumQue_.DeQue();
            DataCopyExtParams outParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(curUbFactor * sizeof(SELF_TYPE)), 0, 0, 0 };
            DataCopyPad(outputGm_[indexValue_ * tilingData_->nonIndexedDimSize + colOffset], valueLocal, outParams);
            valueSumQue_.FreeTensor(valueLocal);
        } else {
            LocalTensor<CAST_TYPE> valueLocal = valueCastBuff_.Get<CAST_TYPE>();
            DataCopyExtParams outParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(curUbFactor * sizeof(SELF_TYPE)), 0, 0, 0 };
            // PIPE_E<HardEvent::V_MTE3>();
            DataCopyPad(outputGm_[indexValue_ * tilingData_->nonIndexedDimSize + colOffset], valueLocal, outParams);
        }
    }
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::Process() 
{
    AscendC::SyncAll();
    ProcessSecondStep();
}

};

#endif // INDEX_PUT_WITH_SORT_V2_H