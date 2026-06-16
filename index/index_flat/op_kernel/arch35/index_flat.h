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
 * \file index_flat.h
 * \brief
 */
#ifndef INDEX_FLAT_KERNEL_H
#define INDEX_FLAT_KERNEL_H

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "index_flat_struct.h"

namespace IndexFlat {

using namespace AscendC;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int16_t FIRST_AXIS_IDX = 0;
static constexpr int16_t DIM_AXIS_IDX = 1;
static constexpr int16_t LAST_AXIS_IDX = 2;


template <typename T>
class IndexFlat
{
public:
    __aicore__ inline IndexFlat(TPipe *pipe, const IndexFlatTilingData *tilingData)
                        : pipe_(pipe), tilingData_(tilingData) {};
    __aicore__ inline void Init(GM_ADDR indices, GM_ADDR index);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t offset, int64_t blockLen);
    __aicore__ inline void IndexFlat(int64_t blockLen);
    __aicore__ inline void CopyOut(int64_t offset, int64_t blockLen);

    TPipe *pipe_;
    const IndexFlatTilingData *tilingData_;    
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inputQue_;
    // 输出ub
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQue_;

    GlobalTensor<T> indicesGm_;
    GlobalTensor<T> indexGm_;
    int64_t ubBlockSize_ = platform::GetUbBlockSize();
    int64_t curUbLoop_ = 0;
    int64_t perUbSize_ = 0;
    int64_t tailUbSize_ = 0;
    int64_t blockIdx_ = 0;
};

template <typename T>
__aicore__ inline void IndexFlat<T>::Init(GM_ADDR indices, GM_ADDR index)
{
    // GM
    indicesGm_.SetGlobalBuffer((__gm__ T*)indices);
    indexGm_.SetGlobalBuffer((__gm__ T*)index);

    curUbLoop_ = tilingData_->indicesUbLoop;
    perUbSize_ = tilingData_->indicesUbFactor;
    tailUbSize_ = tilingData_->indicesTailUbFactor;
    blockIdx_ = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx_ == tilingData_->usedCoreNums - 1) {
        curUbLoop_ = tilingData_->indicesTailCoreLoop;
        tailUbSize_ = tilingData_->indicesTailCoreTailLoopSize;
    }
}

template <typename T>
__aicore__ inline void IndexFlat<T>::Process()
{
    if (blockIdx_ >= tilingData_->usedCoreNums) {
        return;
    }

    int64_t curOffset = blockIdx_ * tilingData_->perCoreHandleNums;
    for (int i = 0; i < curUbLoop_ - 1; ++i) {
        curOffset += i * perUbSize_;
        CopyIn(curOffset, perUbSize_);
        FlatCompute(perUbSize_);
        CopyOut(curOffset, perUbSize_);
    }
    CopyIn(curOffset, tailUbSize_);
    FlatCompute(tailUbSize_);
    CopyOut(curOffset, tailUbSize_);
}

template <typename T>
__aicore__ inline void IndexFlat<T>::CopyIn(int64_t offset, int64_t blockLen)
{
    LocalTensor<T> indicesLocal = inputQue_.AllocTensor<T>();
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams copyExtParams;
    copyExtParams.blockCount = 1;
    copyExtParams.blockLen = blockLen * sizeof(T);
    copyExtParams.srcStride = 0;
    copyExtParams.dstStride = 0;
    DataCopyPad(indicesLocal, indicesGm_[offset], copyExtParams, padParams);
    inputQue_.EnQue<T>(indicesLocal);
}

template <typename T>
__aicore__ inline void IndexFlat<T>::FlatCompute(int64_t oneUbLen)
{
    int64_t varLastTwoAxis = tilingData_->varCombineShape[DIM_AXIS_IDX] * tilingData_->varCombineShape[LAST_AXIS_IDX];
    int64_t varLastAxis = tilingData_->varCombineShape[LAST_AXIS_IDX];
    int64_t indicesLastTwoAxis = tilingData_->indicesCombineShape[DIM_AXIS_IDX] * tilingData_->indicesCombineShape[LAST_AXIS_IDX];
    int64_t indicesLastAxis = tilingData_->indicesCombineShape[LAST_AXIS_IDX];

    LocalTensor<T> indicesLocal = inputQue_.DeQue<T>();
    LocalTensor<T> indexLocal =  indexQueue_.AllocTensor<T>();
    indicesAddr = (__local_mem__ T*)indicesLocal.GetPhyAddr();
    indexAddr = (__local_mem__ T*)indexLocal.GetPhyAddr();

    constexpr uint16_t repeatElm = Ops::Base::GetVRegSize() / sizeof(T);
    uint16_t loopN = Ops::Base::CeilDiv(oneUbLen, repeatElm);
    uint32_t count = oneUbLen;
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T> v0;
        MicroAPI::RegTensor<T> v1;
        MicroAPI::RegTensor<T> v2;

        MicroAPI::RegTensor<T> vd0;
        MicroAPI::RegTensor<T> vd1;
        MicroAPI::RegTensor<T> vd2;
        MicroAPI::RegTensor<T> vd3;
        MicroAPI::RegTensor<T> vd4;
        MicroAPI::RegTensor<T> vd5;
        MicroAPI::RegTensor<T> vd6;
        MicroAPI::RegTensor<T> vd7;
        MicroAPI::MaskReg maskRegUpdate;
        MicroAPI::Duplicate(v0, indicesLastTwoAxis, mask);
        MicroAPI::Duplicate(v1, indicesLastAxis, mask);
        for (uint16_t i = 0; i < loopN; i++) {
            auto startAddr = indicesAddr + i * vfLen;
            mask = AscendC::MicroAPI::UpdateMask<T>(count);
            MicroAPI::DataCopy(v2, startAddr);

            MicroAPI::Div(vd0, v2, v0, mask); // i = idx / F * G 
            MicroAPI::Mul(vd1, vd0, v0, mask); // i * F * G
            MicroAPI::Sub(vd2, v2, vd1, mask); // idx % F * G 
            MicroAPI::Div(vd3, vd2, v1, mask); // j = idx % F * G / G
            MicroAPI::Mul(vd4, vd3, v1, mask); // j * G
            MicroAPI::Sub(vd5, vd2, vd4, mask); // k = idx % F % G 
            
            MicroAPI::Muls(vd6, vd0, varLastTwoAxis, mask); // i * B * C
            MicroAPI::Muls(vd7, vd3, varLastAxis, mask); // j * C
            MicroAPI::Add(vd6, vd6, vd7, mask); // i * B * C + j * C
            MicroAPI::Add(vd6, vd6, vd5, mask); // i * B * C + j * C + k
            MicroAPI::DataCopy(indexAddr, vd6, mask);
    }
    indicesQue_.FreeTensor(indicesLocal);
    indexQue_.EnQue<T>(indexLocal);
}

template <typename T>
__aicore__ inline void IndexFlat<T>::CopyOut(int64_t offset, int64_t blockLen)
{
    DataCopyExtParams copyExtParams;
    copyExtParams.blockCount = 1;
    copyExtParams.blockLen = blockLen * sizeof(T);
    copyExtParams.srcStride = 0;
    copyExtParams.dstStride = 0;
    LocalTensor<T> indexLocal = indexQue_.DeQue<T>();
    DataCopyPad(indexGm_[offset], indexLocal, copyExtParams);
    indexQue_.FreeTensor(indexLocal);
}
}

#endif