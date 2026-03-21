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
 * \file index_put_with_sort_v2_simd.h
 * \brief
 */

#ifndef INDEX_PUT_WITH_SORT_V2_SIMD_H
#define INDEX_PUT_WITH_SORT_V2_SIMD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "index_put_with_sort_v2_common.h"
#include "index_put_with_sort_v2_struct.h"
namespace IndexPutWithSortV2 {
using namespace AscendC;

constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t TWO = 2;
constexpr uint32_t ONE = 1;
constexpr uint32_t HIGH_TYPE = 4;
constexpr uint64_t UB_BLOCK = 32;
constexpr uint64_t COL_ALIGN = 512;
constexpr uint32_t IDX_BLOCK = 128;

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
class IndexPutWithSortV2SIMDKernel {
public:
    __aicore__ inline IndexPutWithSortV2SIMDKernel(TPipe *pipe, const IndexPutWithSortV2SimdTilingData *tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR self, GM_ADDR sortIndices, GM_ADDR posIdx, GM_ADDR values,
        GM_ADDR output, GM_ADDR workspace);
    __aicore__ inline void Process(void);

private:
    __aicore__ inline void ProcessFirstStep(void);
    __aicore__ inline void ProcessSecondStep(void);

    __aicore__ inline void CopyInIdx(int64_t rowIdx, int64_t rowLen, bool isRowLoopEnd);
    __aicore__ inline void ComputeFirstStep(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen, bool isRowLoopEnd);
    
    __aicore__ inline void GetComputeRangeIdx(IDX_TYPE &startIdx, IDX_TYPE &endIdx, IDX_TYPE &indexValue) ;
    __aicore__ inline void CopyInValueFromWs(int64_t offset, int64_t dataLen);
    __aicore__ inline void GetSumValueStep2(int64_t offset, int64_t dataLen);
    __aicore__ inline void CastSumValueStep2(int64_t offset, int64_t dataLen);
    
private:
    TPipe *pipe_;
    const IndexPutWithSortV2SimdTilingData *tilingData_;
    AscendC::GlobalTensor<SELF_TYPE> outputGm_;
    AscendC::GlobalTensor<IDX_TYPE> indicesGm_;
    AscendC::GlobalTensor<int32_t> posIdxGm_;
    AscendC::GlobalTensor<SELF_TYPE> valuesGm_;

    AscendC::GlobalTensor<CAST_TYPE> valuesTempSumWsGm_;
    AscendC::GlobalTensor<IDX_TYPE> indexSumWsGm_;
    AscendC::GlobalTensor<IDX_TYPE> indexSumInitWsGm_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> indexQue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> posidxQue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> valueQue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> valueSumQue_;
    TBuf<TPosition::VECCALC> valueCastBuff_;

    constexpr static uint32_t V_REG_SIZE = platform::GetVRegSize();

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
    int64_t coreLoopOfst_{0};
    int64_t lastLoopIdxCount_{0};
    int64_t blockRow_{0};
    int64_t blockCol_{0};
    int64_t colFactor_{0};
};

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::Init(GM_ADDR self, GM_ADDR sortIndices, 
            GM_ADDR posIdx, GM_ADDR values, GM_ADDR output, GM_ADDR workspace)
{
    outputGm_.SetGlobalBuffer((__gm__ SELF_TYPE *)output);
    indicesGm_.SetGlobalBuffer((__gm__ IDX_TYPE *)sortIndices);
    posIdxGm_.SetGlobalBuffer((__gm__ int32_t *)posIdx);
    valuesGm_.SetGlobalBuffer((__gm__ SELF_TYPE *)values);

    blockId_ = GetBlockIdx();
    blockNum_ = GetBlockNum();
    rowUseCoreNum_ = tilingData_->rowUseCoreNum;
    colUseCoreNum_ = tilingData_->colUseCoreNum;
    rowBlockFactor_ = (blockId_ == blockNum_ - 1) ? tilingData_->rowTailBlockFactor : tilingData_->rowBlockFactor;
    coreLoopOfst_ = UB_BLOCK / sizeof(IDX_TYPE);
    blockRow_ = blockId_ / colUseCoreNum_;
    blockCol_ = blockId_ % colUseCoreNum_; 

    valueTmpCols_ = ops::CeilAlign(tilingData_->nonIndexedDimSize * sizeof(CAST_TYPE), COL_ALIGN) / sizeof(CAST_TYPE);
    indexBlockNum_ = IDX_BLOCK / sizeof(IDX_TYPE);

    valuesTempSumWsGm_.SetGlobalBuffer((__gm__ CAST_TYPE*)workspace, valueTmpCols_ * rowUseCoreNum_ * TWO);
    auto indexSumStartAddr = (__gm__ CAST_TYPE*)workspace + valueTmpCols_ * rowUseCoreNum_ * TWO;
    indexSumWsGm_.SetGlobalBuffer((__gm__ IDX_TYPE*)indexSumStartAddr, rowUseCoreNum_ * indexBlockNum_);
    if (blockId_ < rowUseCoreNum_) {
        indexSumInitWsGm_.SetGlobalBuffer((__gm__ IDX_TYPE*)indexSumStartAddr + blockId_ * indexBlockNum_, indexBlockNum_);
        InitGlobalMemory(indexSumInitWsGm_, indexBlockNum_, IDX_TYPE(-1));
    }
    AscendC::SyncAll();
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::CopyInIdx(int64_t rowIdx, int64_t rowLen, 
        bool isRowLoopEnd)
{
    LocalTensor<IDX_TYPE> indexLocal = indexQue_.AllocTensor<IDX_TYPE>();
    LocalTensor<int32_t> posidxLocal = posidxQue_.AllocTensor<int32_t>(); 
  
    int64_t posidxGmOfst = blockRow * tilingData_->rowBlockFactor + rowIdx * indexFactor_;
    int64_t indexGmOfst = posidxGmOfst;
    int64_t indexLen = rowLen + TWO;      //头尾多搬一个

    if ((blockRow_ == 0) && (rowIdx == 0)) {     //第一个核的第一次循环，头部少搬一个
        indexLen -= 1;
        CopyIn<IDX_TYPE>(indexLocal[coreLoopOfst_], indicesGm_[indexGmOfst], indexLen);
        indexLocal.SetValue(coreLoopOfst_ - 1, (IDX_TYPE)-1);
    } else if ((blockRow_ == rowUseCoreNum_ - 1) && isRowLoopEnd) {       //最后一个核的最后一次循环，尾部少搬一个
        indexLen -= 1;
        indexGmOfst -= 1;
        CopyIn<IDX_TYPE>(indexLocal, indicesGm_[indexGmOfst], indexLen);
        indexLocal.SetValue(indexLen, (IDX_TYPE)-1);
    } else {                    //其他情况，头尾多搬一个
        indexGmOfst -= 1;
        CopyIn<IDX_TYPE>(indexLocal, indicesGm_[indexGmOfst], indexLen);
    }
    CopyIn<int32_t>(posidxLocal, posIdxGm_[posidxGmOfst], rowLen);
    
    indexQue_.EnQue(indexLocal);
    posidxQue_.EnQue(posidxLocal);
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::ComputeFirstStep(int64_t rowIdx, int64_t colIdx, 
    int64_t rowLen, int64_t colLen, bool isRowLoopEnd)
{
    LocalTensor<IDX_TYPE> indexTotalLocal = indexQue_.DeQue<IDX_TYPE>();
    LocalTensor<int32_t> posidxLocal = posidxQue_.DeQue<int32_t>();
    LocalTensor<SELF_TYPE> valueSumLocal = valueSumQue_.DeQue<SELF_TYPE>();   //存放除cast外累加结果     
    LocalTensor<SELF_TYPE> valueLocal = valueQue_.AllocTensor<SELF_TYPE>();   
    LocalTensor<IDX_TYPE> indexLocal = ((blockRow_ == 0) && (rowIdx == 0)) ? indexTotalLocal[coreLoopOfst_ - 1] : indexTotalLocal[0];
    LocalTensor<CAST_TYPE> castLocal;    //存放cast累加结果

    __local_mem__ SELF_TYPE* valueAddr = (__ubuf__ SELF_TYPE*)valueLocal.GetPhyAddr();
    __local_mem__ SELF_TYPE* valueSumAddr = (__ubuf__ SELF_TYPE*)valueSumLocal.GetPhyAddr();
    __local_mem__ CAST_TYPE* castSumAddr;
    uint32_t vfLen = V_REG_SIZE / sizeof(SELF_TYPE);
    if constexpr (IS_CAST) {
        castLocal = valueCastBuff_.Get<CAST_TYPE>();
        castSumAddr = (__ubuf__ CAST_TYPE*)castLocal.GetPhyAddr();
        vfLen = V_REG_SIZE / sizeof(CAST_TYPE);
    }

    uint16_t loopCnt = (colLen + vfLen - 1) / vfLen;
    int64_t repeatCount = 0;

    for (int64_t row = 0; row < rowLen; row++) {
        IDX_TYPE preIndex = -1;
        IDX_TYPE curIndex = indexLocal(row + 1);
        IDX_TYPE nextIndex = indexLocal(row + 2);
        repeatCount++;                  //统计相同索引重复度，如果需要cast，相同索引完成累加后cast回去
        if (curIndex != nextIndex || row == rowLen - 1) {
            IDX_TYPE curPreIndex = indexLocal(row - repeatCount + 1);
            preIndex = (lastLoopRepateCount_ == 0) ? curPreIndex : lastLoopPreIndex_;
            for (int64_t k = 0; k < repeatCount; k++) {
                if ((rowIdx == 0 && row == 0) || (curIndex != curPreIndex && k == 0)) {         //index在该核第一次出现或者第一次循环
                    if constexpr (IS_CAST) {
                        Duplicate(castLocal, (CAST_TYPE)0, colLen);
                    } else {
                        Duplicate(valueSumLocal, (SELF_TYPE)0, colLen);
                    }
                }
                if constexpr (!ACCUMULATE) {
                    if (preIndex != curIndex && k == 0) {
                        int64_t gmOfset = curIndex + blockCol_ * tilingData_->colBlockFactor
                                + colIdx * colFactor_;
                        int64_t valueGmOfst = posidxLocal(row) * tilingData_->nonIndexedDimSize + blockCol_ * tilingData_->colBlockFactor
                            + colIdx * colFactor_;
                        CopyIn<SELF_TYPE>(valueLocal, valuesGm_[valueGmOfst], colLen);
                        CopyOut<SELF_TYPE>(outputGm_[gmOfset], valueLocal, colLen);
                        break;
                    }
                } else {
                    if (preIndex != curIndex && k == 0) {    //索引在全局第一次出现,需要先将src完成累加
                        int64_t selfGmOfst = curIndex + blockCol_ * tilingData_->colBlockFactor + colIdx * colFactor_;
                        if constexpr (IS_CAST || IsSameType<SELF_TYPE, int64_t>::value || IsSameType<SELF_TYPE, uint8_t>::value || 
                                    IsSameType<SELF_TYPE, bool>::value) {
                            CopyIn<SELF_TYPE>(valueLocal, outputGm_[selfGmOfst], colLen);
                            event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
                            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                            GetSumValue<IS_CAST, SELF_TYPE, CAST_TYPE>(valueAddr, valueSumAddr, castSumAddr, colLen, vfLen, loopCnt);
                        }
                    }
                }

                int64_t valueGmOfst = posidxLocal(row) * tilingData_->nonIndexedDimSize + blockCol_ * tilingData_->colBlockFactor
                    + colIdx * colFactor_;
                CopyIn<SELF_TYPE>(valueLocal, valuesGm_[valueGmOfst], colLen);
                event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
                SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                GetSumValue<IS_CAST, SELF_TYPE, CAST_TYPE>(valueAddr, valueSumAddr, castSumAddr, colLen, vfLen, loopCnt);
            }

            bool isFullUniqueIdx = (repeatCount + lastLoopRepateCount_) == tilingData_->rowBlockFactor && curIndex == preIndex && curIndex == nextIndex;
            bool isFrontHalf = dupIdxStart_ == 0 && curIndex == preIndex && curIndex != nextIndex;
            bool isRearHalf = isRowLoopEnd && row == rowLen - 1 && curIndex == nextIndex;

            if ((isFullUniqueIdx || isFrontHalf || isRearHalf) && ACCUMULATE) {  //索引重复等于rowBlockFactor + 前半部分 + 后半部分
                int64_t sumWsOfset = 0;
                int64_t idxWsOfset = 0;
                if (isFullUniqueIdx || isRearHalf) {
                    sumWsOfset = (blockRow_ * TWO + 1) * valueTmpCols_ + colIdx * colFactor_;
                    idxWsOfset = blockRow_ * indexBlockNum_ + 1;
                } else {
                    sumWsOfset = blockRow_ * TWO * valueTmpCols_ + colIdx * colFactor_;
                    idxWsOfset = blockRow_ * indexBlockNum_;
                }
                indexSumWsGm_.SetValue(idxWsOfset, curIndex);
                if constexpr (IS_CAST) {
                    CopyOut<CAST_TYPE>(valuesTempSumWsGm_[sumWsOfset], castLocal, colLen);
                } else {
                    CopyOut<CAST_TYPE>(valuesTempSumWsGm_[sumWsOfset], valueSumLocal, colLen);
                }
                event_t eventIdMte3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
                SetFlag<HardEvent::MTE3_S>(eventIdMte3ToS);
                WaitFlag<HardEvent::MTE3_S>(eventIdMte3ToS);
            } else if (curIndex != preIndex && curIndex != nextIndex && ACCUMULATE) {
                int64_t gmOfset = curIndex + blockCol_ * tilingData_->colBlockFactor + colIdx * colFactor_;
                if constexpr (IsSameType<SELF_TYPE, int64_t>::value || IsSameType<SELF_TYPE, uint8_t>::value || IsSameType<SELF_TYPE, bool>::value) {        
                    CopyOut<SELF_TYPE>(outputGm_[gmOfset], valueSumLocal, colLen);
                } else if (IS_CAST) {
                    CastSumValue(valueSumAddr, castSumAddr, colLen, vfLen, loopCnt);
                    CopyOut<SELF_TYPE>(outputGm_[gmOfset], valueSumLocal, colLen);
                } else {
                    SetAtomicAdd<SELF_TYPE>();
                    CopyOut<SELF_TYPE>(outputGm_[gmOfset], valueSumLocal, colLen);
                    SetAtomicNone();
                }
            }

            if (curIndex == nextIndex) {
                lastLoopRepateCount_ += repeatCount;
                lastLoopPreIndex_ = preIndex;
            } else {
                dupIdxStart_ += repeatCount + lastLoopRepateCount_;
                lastLoopPreIndex_ = -1;
                lastLoopRepateCount_ = 0;
            }
            repeatCount = 0;
        }
    }
    valueSumQue_.EnQue(valueSumLocal);
    indexQue_.FreeTensor(indexLocal);
    posidxQue_.FreeTensor(posidxLocal);
    valueQue_.FreeTensor(valueLocal);
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::ProcessFirstStep(void)
{
    if (blockId_ >= blockNum_) {
        return;
    }
    pipe_->InitBuffer(indexQue_, DOUBLE_BUFFER, tilingData_->indicesFactor * sizeof(IDX_TYPE));
    pipe_->InitBuffer(posidxQue_, DOUBLE_BUFFER, tilingData_->indicesFactor * sizeof(int32_t));
    pipe_->InitBuffer(valueQue_, DOUBLE_BUFFER, tilingData_->ubFactor * sizeof(SELF_TYPE));
    pipe_->InitBuffer(valueSumQue_, DOUBLE_BUFFER, tilingData_->ubFactor * sizeof(SELF_TYPE));
    if constexpr (IS_CAST) {
        pipe_->InitBuffer(valueCastBuff_, tilingData_->ubFactor * HIGH_TYPE);
    }

    int64_t rowLoopDataLen = 0;
    int64_t curCoreProcessRowCount = 0;
    int64_t rowLoopNum = 0;
    int64_t rowTailDataLen = 0;
    int64_t colLoopDataLen = 0;
    int64_t curCoreProcessColCount = 0;
    int64_t colLoopNum = 0;
    int64_t colTailDataLen = 0;

    int64_t actualIndicesFactor = tilingData_->indicesFactor - coreLoopOfst_ - 1;
    curCoreProcessRowCount = (blockRow_ == rowUseCoreNum_ - 1) ? tilingData_->rowTailBlockFactor : tilingData_->rowBlockFactor;
    indicesFactor_ = actualIndicesFactor >= curCoreProcessRowCount ? curCoreProcessRowCount : actualIndicesFactor;
    rowLoopDataLen = indicesFactor_;
    rowLoopNum = ops::CeilDiv(curCoreProcessRowCount, rowLoopDataLen);
    rowTailDataLen = curCoreProcessRowCount - rowLoopDataLen * (rowLoopNum - 1);
    if (colUseCoreNum_ == 1) {
        curCoreProcessColCount = tilingData_->colBlockFactor;
    } else {
        curCoreProcessColCount = (blockCol_ == colUseCoreNum_ - 1) ? tilingData_->colBlockFactor : tilingData_->colTailBlockFactor;
    }
    colFactor_ = curCoreProcessColCount >= tilingData_->ubFactor ? tilingData_->ubFactor : curCoreProcessColCount;
    colLoopDataLen= colFactor_;
    colLoopNum = ops::CeilDiv(curCoreProcessColCount, colLoopDataLen);
    colTailDataLen = curCoreProcessColCount - colLoopDataLen * (colLoopNum - 1); 

    LocalTensor<SELF_TYPE> valueSumLocal = valueSumQue_.AllocTensor<SELF_TYPE>();
    valueSumLocal.EnQue(valueSumLocal);
    for (uint64_t rowIdx = 0; rowIdx < rowLoopNum - 1; rowIdx++) {
        CopyInIdx(rowIdx, rowLoopDataLen, false);
        for (uint64_t colIdx = 0; colIdx < colLoopNum - 1; colIdx++) {
            ComputeFirstStep(rowIdx, colIdx, rowLoopDataLen, colLoopDataLen, false);
        }
        ComputeFirstStep(rowIdx, colLoopNum - 1, rowLoopDataLen, colTailDataLen, false);
    }

    CopyInIdx(rowLoopNum - 1, rowTailDataLen, true);
    for (uint64_t colIdx = 0; colIdx < colLoopNum - 1; colIdx++) {
        ComputeFirstStep(rowLoopNum - 1, colIdx, rowTailDataLen, colLoopDataLen, true);
    }
    ComputeFirstStep(rowLoopNum - 1, colLoopNum - 1, rowTailDataLen, colTailDataLen, true);
    valueSumQue_.FreeTensor(valueSumLocal);
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::Process(void) 
{
    ProcessFirstStep();
    AscendC::SyncAll();

    ProcessSecondStep();
}


template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::GetComputeRangeIdx(
    IDX_TYPE &startIdx, IDX_TYPE &endIdx, IDX_TYPE &indexValue) 
{
    IDX_TYPE afterIdx = (blockRow_ * TWO + ONE) * indexBlockNum_;
    if (indexSumWsGm_(afterIdx) == -1){ // 当前核本身没有起始点
        return;
    }
    IDX_TYPE preCoreAfterIdx = afterIdx - indexBlockNum_ * TWO;
    if (preCoreAfterIdx  >= 0 && indexSumWsGm_(preCoreAfterIdx) == indexSumWsGm_(afterIdx) ){ // 当前核是中间位置
        return;
    }
    startIdx = afterIdx;
    indexValue = indexSumWsGm_(afterIdx);
    for (IDX_TYPE idx = startIdx + indexBlockNum_; idx < indexBlockNum_ * TWO * tilingData_->rowUseCoreNum * tilingData_->colUseCoreNum; idx += indexBlockNum_ * TWO) {
        if (indexSumWsGm_(idx) == indexSumWsGm_(afterIdx)) { // 结束于某个核前半部分
            endIdx = idx;
            break;
        }
    }
    startIdx /= indexBlockNum_;
    endIdx /= indexBlockNum_;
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
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::GetSumValueStep2(int64_t offset, int64_t dataLen) {
    LocalTensor<CAST_TYPE> valueLocal = valueQue_.DeQue<CAST_TYPE>();
    __local_mem__ CAST_TYPE* valueAddr = (__ubuf__ CAST_TYPE*)valueLocal.GetPhyAddr();
    LocalTensor<CAST_TYPE> valueSumLocal = valueCastBuff_.Get<CAST_TYPE>();
    __local_mem__ CAST_TYPE* valueSumAddr = (__ubuf__ CAST_TYPE*)valueSumLocal.GetPhyAddr();
    
    uint32_t vfLen = V_REG_SIZE / sizeof(CAST_TYPE);
    uint16_t loopCnt = (dataLen + vfLen - 1) / vfLen;
    uint32_t maskCount = static_cast<uint32_t>(dataLen);
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<CAST_TYPE> valueReg;
        AscendC::MicroAPI::RegTensor<CAST_TYPE> sumReg;
        AscendC::MicroAPI::MaskReg valueMaskReg;
        for (uint16_t i = 0; i < loopCnt; i++) {
            valueMaskReg = AscendC::MicroAPI::UpdateMask<CAST_TYPE>(maskCount);
            auto addrOfst = i * vfLen + offset;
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
    valueQue_.FreeTensor(valueLocal);
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::CastSumValueStep2(int64_t offset, int64_t dataLen) {
    LocalTensor<CAST_TYPE> valueSumLocal = valueCastBuff_.Get<CAST_TYPE>();
    __local_mem__ CAST_TYPE* valueSumAddr = (__ubuf__ CAST_TYPE*)valueSumLocal.GetPhyAddr();
    LocalTensor<SELF_TYPE> valueResult = valueSumQue_.AllocTensor<SELF_TYPE>();
    __local_mem__ SELF_TYPE* valueResultAddr = (__ubuf__ SELF_TYPE*)valueResult.GetPhyAddr();
    
    uint32_t vfLen = V_REG_SIZE / sizeof(CAST_TYPE);
    uint16_t loopCnt = (dataLen + vfLen - 1) / vfLen;
    uint32_t maskCount = static_cast<uint32_t>(dataLen);
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<CAST_TYPE> valueSumReg;
        AscendC::MicroAPI::RegTensor<SELF_TYPE> valueResultReg;
        AscendC::MicroAPI::MaskReg valueMaskReg;
        for (uint16_t i = 0; i < loopCnt; i++) {
            valueMaskReg = AscendC::MicroAPI::UpdateMask<CAST_TYPE>(maskCount);
            auto addrOfst = i * vfLen + offset;
            DataCopy(valueSumReg, valueSumAddr + addrOfst);
            AscendC::MicroAPI::Cast<SELF_TYPE, CAST_TYPE, castTraitFloatTo16>(valueResultReg, valueSumReg, valueMaskReg);
            DataCopy(valueResultAddr + addrOfst, valueResultReg, valueMaskReg);
        }
    }
    valueSumQue_.EnQue(valueResult);
}

template <AscendC::HardEvent VAR_T>
__aicore__ inline void EventMsg() {
    event_t event = static_cast<event_t>(GetTPipePtr()->FetchEventID(VAR_T));
    SetFlag<VAR_T>(event);
    WaitFlag<VAR_T>(event);
}

template<typename SELF_TYPE, typename IDX_TYPE, bool ACCUMULATE, bool IS_CAST, typename CAST_TYPE>
__aicore__ inline void IndexPutWithSortV2SIMDKernel<SELF_TYPE, IDX_TYPE, ACCUMULATE, IS_CAST, CAST_TYPE>::ProcessSecondStep(void)
{
    if (GetBlockIdx() >= blockNum_) {
        return;
    }
    pipe_->Reset(); //
    pipe_->InitBuffer(valueQue_, DOUBLE_BUFFER, tilingData_->ubFactor * sizeof(CAST_TYPE));
    pipe_->InitBuffer(valueCastBuff_, tilingData_->ubFactor * sizeof(CAST_TYPE));
    if constexpr (IS_CAST) {
        pipe_->InitBuffer(valueSumQue_, DOUBLE_BUFFER, tilingData_->ubFactor * sizeof(SELF_TYPE));
    }
    IDX_TYPE indexValue = -1, startIdx = -1, endIdx = -1;
    GetComputeRangeIdx(startIdx, endIdx, indexValue);
    if (indexValue == -1) {
        return;
    }
    LocalTensor<CAST_TYPE> castLocal = valueCastBuff_.Get<CAST_TYPE>();
    Duplicate(castLocal, (CAST_TYPE)0, tilingData_->nonIndexedDimSize);
    int64_t curCoreProcessColCount = (blockCol_ == tilingData_->colUseCoreNum - 1) ? 
        tilingData_->colTailBlockFactor : tilingData_->colBlockFactor;

    int64_t colFactor = (curCoreProcessColCount >= tilingData_->ubFactor) ? tilingData_->ubFactor: curCoreProcessColCount;
    int64_t colLoopNum = ops::CeilDiv(curCoreProcessColCount, colFactor);
    int64_t colTailFactor = curCoreProcessColCount - (colLoopNum - ONE) * colFactor;

    for (int32_t i = 0; i < colLoopNum; i++) {
        int64_t colOffset = blockCol_ * tilingData_->colBlockFactor + i * colFactor;
        int64_t curUbFactor = (i == colLoopNum -1) ? colTailFactor : colFactor;
        for (IDX_TYPE idx = startIdx; idx >=0 && idx <= endIdx; idx++) {
            if (indexSumWsGm_(idx * indexBlockNum_) == -1) {
                continue;
            }
            CopyInValueFromWs(idx * valueTmpCols_ + colOffset, curUbFactor);
            GetSumValueStep2(colOffset, curUbFactor);
        }

        int64_t outLineOffset = indexValue  + colOffset;
        if constexpr (IS_CAST) {
            CastSumValueStep2(colOffset, curUbFactor);
            LocalTensor<SELF_TYPE> valueLocal = valueSumQue_.DeQue<SELF_TYPE>();
            DataCopyExtParams outParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(curUbFactor * sizeof(SELF_TYPE)), 0, 0, 0 };
            DataCopyPad(outputGm_[outLineOffset], valueLocal, outParams);
            valueSumQue_.FreeTensor(valueLocal);
        } else {
            LocalTensor<CAST_TYPE> valueLocal = valueCastBuff_.Get<CAST_TYPE>();
            DataCopyExtParams outParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(curUbFactor * sizeof(CAST_TYPE)), 0, 0, 0 };
            EventMsg<HardEvent::V_MTE3>();
            DataCopyPad(outputGm_[outLineOffset], valueLocal, outParams);
        }
    }
}

};


#endif