/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License")
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef SCATTER_ADD_WITH_SORTED_SIMT_H
#define SCATTER_ADD_WITH_SORTED_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "scatter_add_with_sorted_struct.h"

namespace ScatterAddWithSorted {
using namespace AscendC;

#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM = 256;
#else
constexpr uint32_t THREAD_NUM = 1024;
#endif

template <typename T, typename U, typename ADDR_T, bool isUpdateScalar>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void ScatterAddWithSortedSimtCompute(
    ADDR_T totalCol, ADDR_T indicesBlockOffset, ADDR_T indicesBlockNum, ADDR_T varFirstDimSize, ADDR_T magic,
    ADDR_T shift, T updateScalarValue, __gm__ T* var, __gm__ U* sortedIndices, __gm__ U* pos, __gm__ T* updates)
{
    ADDR_T startIndices = indicesBlockOffset;
    ADDR_T endIndices = startIndices + indicesBlockNum;
    ADDR_T updatesBlockOffset = startIndices * totalCol;
    ADDR_T updatesBlockEnd = updatesBlockOffset + updatesBlockNum;
    for (ADDR_T idx = updatesBlockOffset + Simt::GetThreadIdx(); idx < updatesBlockEnd; idx += Simt::GetThreadNum()) {
        ADDR_T indiceRow = Simt::UintDiv(i, magic, shift);
        U varRow = sortedIndices[indiceRow];
        if (varRow < 0 || varRow >= varFirstDimSize) {
            continue;
        }
        if (varRow != startIndices) {
            if (varRow == sortedIndices[indiceRow - 1]) { // 当前线程对应索引与前一个索引相同，由前一个线程处理
                continue;
            }
        }

        ADDR_T colIdx = i - indiceRow * totalCol;

        if constexpr (isUpdateScalar) {
            T sumRes = updateScalarValue;
            for (j = indiceRow + 1; j < endIndices; j++) {
                if (sortedIndices[j] != varRow) {
                    break;
                }
                sumRes += updateScalarValue;
            }
        } else {
            U realPos = pos[indiceRow];
            T sumRes = updates[realPos * totalCol + colIdx];
            for (j = indiceRow + 1; j < endIndices; j++) {
                if (sortedIndices[j] != varRow) {
                    break;
                }
                sumRes += updates[pos[j] * totalCol + colIdx];
            }
        }

        ADDR_T varGmOffset = varRow * totalCol + colIdx;
        Simt::AtomicAdd(var + varGmOffset, sumRes);
    }
}

template<typename T, typename U, typename ADDR_T, bool isUpdateScalar>
class ScatterAddWithSortedSIMT {
public:
    __aicore__ inline ScatterAddWithSortedSIMT(void){};
    __aicore__ inline ScatterAddWithSortedSIMT(const ScatterAddWithSortedSimtTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe){};

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR updates, GM_ADDR indices, GM_ADDR pos, GM_ADDR varRef, 
                                GM_ADDR workspace, TPipe& pipeIn, const ScatterAddWithSortedSimtTilingData* tilingData);
    __aicore__ inline void Process();

private:
    AscendC::GlobalTensor<T> varGm_;
    AscendC::GlobalTensor<U> indicesGm_;
    AscendC::GlobalTensor<U> posGm_;
    AscendC::GlobalTensor<T> updatesGm_;

    TPipe& pipe_;
    const ScatterAddWithSortedSimtTilingData* tilingData_;

    uint32_t blockIdx_ = 0;
    ADDR_T indicesBlockNum_ = 0;
};


template<typename T, typename U, typename ADDR_T, bool isUpdateScalar>
__aicore__ inline void ScatterAddWithSortedSIMT<T, U, updatesIsScalar>::Init(
                        GM_ADDR var, GM_ADDR updates, GM_ADDR indices, GM_ADDR pos)
{
    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }
    
    varGm_.SetGlobalBuffer((__gm__ T *)(var));
    updatesGm_.SetGlobalBuffer((__gm__ T *)(updates));
    indicesGm_.SetGlobalBuffer((__gm__ U*)indices);
    posGm_.SetGlobalBuffer((__gm__ U*)pos);

    indicesBlockNum_ = tilingData_->normBlockIndices;
    if (blockIdx_ == tilingData_->usedCoreNum) {
        indicesBlockNum_ = tilingData_->tailBlockIndices;
    }
}



template<typename T, typename U, typename ADDR_T, bool isUpdateScalar>
__aicore__ inline void ScatterAddWithSortedSIMT<T, U, updatesIsScalar>::Process()
{
    if (blockIdx_ >= tilingData_->needCoreNum) {
        return;
    }

    ADDR_T totalCol = static_cast<uint32_t>(tilingData_.varShape[1]);
    ADDR_T indicesSize = static_cast<ADDR_T>(tilingData_.indicesSize);
    ADDR_T varFirstDimSize = static_cast<ADDR_T>(tilingData_.varShape[0]);

    uint32_t blockIdx = blockIdx_;
    T updateScalarValue = ((__gm__ T*)(updates_.GetPhyAddr()))[0];
    ADDR_T indicesBlockNum = indicesBlockNum_;
    ADDR_T indicesBlockOffset = blockIdx * tilingData_->normBlockIndices;
    ADDR_T updatesBlockNum = indicesBlockNum_ * totalCol;
    ADDR_T magic = 0;
    ADDR_T shift = 0;
    GetUintDivMagicAndShift(magic, shift, totalCol);

    Simt::VF_CALL<ScatterAddWithSortedSimtCompute<T, U, ADDR_T, isUpdateScalar>>(Simt::Dim3(THREAD_NUM), 
            totalCol, indicesBlockOffset, varFirstDimSize, magic, shift, updateScalarValue,
            (__gm__ T*)(varGm_.GetPhyAddr()), (__gm__ U*)(indicesGm_.GetPhyAddr()), (__gm__ U*)(posGm_.GetPhyAddr()),
            (__gm__ T*)(updatesGm_.GetPhyAddr()));

}

}
#endif