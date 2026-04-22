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
 * \file index_check.h
 * \brief
 */
#ifndef INDEX_CHECK_H
#define INDEX_CHECK_H
#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t BLOCK_SIZE = 32;

template <typename T>
class IndexCheckKernel
{
public:
    __aicore__ inline IndexCheckKernel() = delete;
    __aicore__ inline IndexCheckKernel(
        GM_ADDR bounds, GM_ADDR indexList, GM_ADDR workSpace, const IndexCheckTilingData& tiling, TPipe& pipe)
    {
        InitParams(tiling, indexList);
        InitBounds(bounds);
        InitBuffers(pipe);
    }

    __aicore__ inline void Process()
    {
        for (int i = 0; i < tensorId_; i++) {
            indexGm_.SetGlobalBuffer(GetTensorAddr(indexList_, i) + idxAddrOffset_);
            for (int j = 0; j < dataNum_; j++) {
                CheckIndex(i, j);
            }
        }
    }

private:
    __aicore__ inline void InitParams(const IndexCheckTilingData& tiling, GM_ADDR indexList)
    {
        indexList_ = indexList;
        blockIdx_ = GetBlockIdx();
        formerCoreNum_ = tiling.params.formerCoreNum;
        tensorId_ = tiling.params.tensorId;
        
        if (blockIdx_ < formerCoreNum_) {
            dataNum_ = tiling.params.formerCoreDataNum;
            idxAddrOffset_ = tiling.params.formerCoreDataNum * blockIdx_;
        } else {
            dataNum_ = tiling.params.tailCoreDataNum;
            idxAddrOffset_ = tiling.params.formerCoreDataNum * formerCoreNum_ +
                             tiling.params.tailCoreDataNum * (blockIdx_ - formerCoreNum_);
        }
    }

    __aicore__ inline void InitBounds(GM_ADDR bounds)
    {
        boundsGm_.SetGlobalBuffer((__gm__ int64_t*)bounds);
        for (int i = 0; i < tensorId_; i++) {
            bounds_[i] = boundsGm_.GetValue(i);
        }
    }

    __aicore__ inline void InitBuffers(TPipe& pipe)
    {
        uint32_t idxInBlock = BLOCK_SIZE / sizeof(T);
        uint32_t idxAlignNum = ((dataNum_ + idxInBlock - 1) / idxInBlock) * idxInBlock;
        pipe.InitBuffer(indexInQue_, BUFFER_NUM, idxAlignNum * sizeof(T));
    }

    __aicore__ inline void CheckIndex(const int tensorIdx, const int dataIdx)
    {
        LocalTensor<T> indexLocal = indexInQue_.AllocTensor<T>();
        DataCopyExtParams idxCopyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        DataCopyPad(indexLocal, indexGm_[dataIdx], idxCopyParams, padParams);
        
        T indexValue = indexLocal.GetValue(0);
        int64_t idx = static_cast<int64_t>(indexValue);
        
        int64_t dimSize = bounds_[tensorIdx];
        
        if (idx < 0) {
            idx += dimSize;
        }
        
        ascendc_assert((0 <= idx && idx < dimSize), 
               "Index %ld out of range[%d, %ld) in dimension %d!\n", 
               idx, 0, dimSize, tensorIdx);
        
        indexInQue_.FreeTensor<T>(indexLocal);
    }

    __aicore__ inline __gm__ T* GetTensorAddr(GM_ADDR indexListPtr, const int offset)
    {
        __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(indexListPtr);
        uint64_t tensorPtrOffset = *dataAddr;
        __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> 3);
        return reinterpret_cast<__gm__ T*>(*(tensorPtr + offset));
    }

private:
    GM_ADDR indexList_;
    GlobalTensor<T> indexGm_;
    GlobalTensor<int64_t> boundsGm_;
    
    TQue<TPosition::VECIN, BUFFER_NUM> indexInQue_;
    
    uint64_t idxAddrOffset_;
    uint64_t blockIdx_;
    uint64_t tensorId_;
    uint64_t dataNum_;
    uint64_t formerCoreNum_;
    int64_t bounds_[8];
};

#endif // INDEX_CHECK_H
