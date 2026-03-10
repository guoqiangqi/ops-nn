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

template <typename VAR_T, typename IDX_T>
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

template<typename T >
__aicore__ inline void CopyInValueFromWs(int64_t offset, int64_t dataLen)
{
    DataCopyExtParams inParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(dataLen * sizeof(T)), 0, 0, 0 };
    DataCopyPadExtParams<T> padParams = { false, 0, 0, 0 };
    LocalTensor<T> valueLocal = valueQue_.AllocTensor<T>();
    DataCopyPad(valueLocal, valuesTempSumWsGm_[offset], inParams, padParams);
    valueQue_.EnQue(valueLocal);
}

template<typename T >
__aicore__ inline void  CopyOutToGm(LocalTensor<T> &valueLocal, int64_t offset, int64_t dataLen)
{
    DataCopyExtParams outParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(dataLen * sizeof(T)), 0, 0, 0 };
    // SetAtomicAdd<T>();
    DataCopyPad(outputGm_[offset], valueLocal, outParams);
    // SetAtomicNone();
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void GetSumValue(int64_t colLen, uint32_t vfLen, uint16_t loopCnt, __local_mem__ SELF_TYPE* valueAddr, __local_mem__ SELF_TYPE* valueSumAddr) {
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<SELF_TYPE> valueReg;
        AscendC::MicroAPI::RegTensor<CAST_TYPE> valueCastReg;
        AscendC::MicroAPI::RegTensor<CAST_TYPE> castsumReg;
        AscendC::MicroAPI::RegTensor<CAST_TYPE> valueSumReg;
        AscendC::MicroAPI::MaskReg valueMaskReg;
        for (uint16_t i = 0; i < loopCnt; i++) {
            valueMaskReg = AscendC::MicroAPI::UpdateMask<CAST_TYPE>(colLen);
            auto valueAddrOfst = valueAddr + i * vfLen;
            DataCopy(valueReg, valueAddrOfst);
            auto sumAddrOfst = valueSumAddr + i * vfLen;
            DataCopy(sumReg, sumAddrOfst);
            AscendC::MicroAPI::Add(sumReg, sumReg, valueReg, valueMaskReg);
            DataCopy(sumAddrOfst, sumReg, valueMaskReg);
        }
    }
}


template <typename VAR_T, typename IDX_T>
__aicore__ inline void ProcessSecondStep(int64_t preAxisIdx)
{
    if (GetBlockIdx() >= tilingData_.usedCoreNumBefore) {
        return;
    }
    SyncAll();

    pipe_.Reset(); //
    pipe_->InitBuffer(dataQueue_, TILING_NUM * sizeof(int64_t));

    GetComputeRangeIdx();
    
    int64_t gmOffset = 128;
    Duplicate(valueCastBuff_, (SELF_TYPE)0, tilingData_.nonIndexedDimSize_);
    for (int32_t i = 0; i < tiling_->colLoop; i++) {
        for (IDX_T idx = startIdx_ / gmOffset; idx <= endIdx_/gmOffset; idx++) {
            if (idx == -1) {
                continue;
            }
            
            int64_t curUbFactor = (i == tiling_->colLoop -1) ? tiling_->ubTailFactor_ : tiling_->ubFactor_;
            int64_t offset = idx * tiling_->nonIndexedDimSize_ + i * tiling_->ubFactor_;
            CopyInValueFromWs(offset, curUbFactor);  // xvalue
            GetSumValue();   // castbuf
        }
        if(IS_CAST) {
            CastSumValue(); // out

            LocalTensor<T> valueLocal = valueSumQue_.DeQue();
            CopyOutToGm(valueLocal, offset, curUbFactor);
            valueSumQue_.FreeTensor(valueLocal);
        } else {
            LocalTensor<T> valueLocal = valueCastBuff_.Get();
            CopyOutToGm(valueLocal, offset, curUbFactor);
        }
    }
}


__aicore__ inline void Process()
{
    for (int64_t preAxisIdx = 0; preAxisIdx < tilingData_.preAxis; preAxisIdx++) {
        ProcessFirstStep(preAxisIdx);
        AscendC::SyncAll();

        ProcessSecondStep(preAxisIdx);
        AscendC::SyncAll();
    }
}  // namespace AscendC

#endif // INDEX_PUT_WITH_SORT_V2_H