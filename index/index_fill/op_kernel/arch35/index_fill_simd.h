/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_fill_simd.h
 * \brief simd kernel of index_fill
 */

#ifndef INDEX_FILL_SIMD_IMPL_H
#define INDEX_FILL_SIMD_IMPL_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "index_fill_struct.h"

namespace IndexFillSimd {
using namespace AscendC;

constexpr int32_t DOUBLE_BUFFER = 2;
constexpr uint32_t THREAD_NUM = 512;


template<typename T, typename INDICES_TYPE, typename V>
class IndexFillSimdImpl {
public:
    __aicore__ inline IndexFillSimdImpl(const IndexFillSimdTilingData& tilingData, TPipe& pipe) :
        tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessMaskInit();
    static __simt_vf__ __aicore__ inline void IndexFillSimtFillOne(
        COMP_T numValues, COMP_T numDims, COMP_T sparseUsedCoreNum, COMP_T sparseBlockOffset, COMP_T sparseDataNum,
        __gm__ IDX_T* indices, __gm__ IDX_T* outputShape, __gm__ Y_T* values, __gm__ Y_T* y);

private:
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<INDICES_TYPE> indicesGm_;
    AscendC::GlobalTensor<V> varGm_; 
    AscendC::GlobalTensor<T> yGm_;
    AscendC::GlobalTensor<int8_t> maskGm_;

    //TQueBind<TPosition::VECIN, TPosition::GM, DOUBLE_BUFFER> xQueue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> xQueue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> maskQueue_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> valueQueue_;
    TPipe& pipe_;
    const IndexFillSimdTilingData& tilingData_;
};

template<typename T, typename INDICES_TYPE, typename V>
__aicore__ inline void IndexFillSimdImpl<T, INDICES_TYPE, V>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value, GM_ADDR y, GM_ADDR workspace)
{
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }
    xGm_.SetGlobalBuffer((__gm__ T*)(x));
    indicesGm_.SetGlobalBuffer((__gm__ INDICES_TYPE*)(indices));
    varGm_.SetGlobalBuffer((__gm__ V*)(value));
    YGm_.SetGlobalBuffer((__gm__ T*)(y));
    maskGm_.SetGlobalBuffer((__gm__ int8_t*)(workspace), tilingData_.n * sizeof(int8_t));

    pipe_.InitBuffer(xQueue_, DOUBLE_BUFFER, tilingData_.n * sizeof(T));
    pipe_.InitBuffer(maskQueue_, DOUBLE_BUFFER, tilingData_.n * sizeof(int8_t));
    pipe_.InitBuffer(valueQueue_, tilingData_.q * sizeof(V));
}

template<typename T, typename INDICES_TYPE, typename V>
__aicore__ inline void IndexFillSimdImpl<T, INDICES_TYPE, V>::ProcessMaskInit()
{
    LocalTensor<int8_t> maskLocal = maskQueue_.AllocTensor<int8_t>();     
    int8_t maskValue = static_cast<int8_t>(0);
    Duplicate(maskLocal, maskValue, tilingData_.n);
    maskQueue_.EnQue<int8_t>(maskLocal);
}

template<typename T, typename INDICES_TYPE, typename V>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void IndexFillSimtFill(
    ADDR_T totalCol, ADDR_T indicesSize, ADDR_T varFirstDimSize, ADDR_T magic, ADDR_T shift, __gm__ int8_t* maskGm_,
    __gm__ INDICES_TYPE* indices, __gm__ VAR_T* updates, __gm__ CAST_T* varWorkspaceGm, ADDR_T blockIdx, ADDR_T blockNum)
{
    for (INDICES_TYPE idx = Simt::GetThreadIdx() + GetBlockIdx() * THREAD_NUM; idx < tilingData_.n; idx += (block_num * THREAD_NUM)) {
        INDICES_TYPE indices_value = indices[idx];
        if indices_value < 0:
            indices_value = indices_value + tilingData_.n
        if ((0 <= indices_value) && (indices_value < tilingData_.n)) {
            maskGm_[indices_value] = static_cast<int8_t>(1);
        }
    }
}

template<typename T, typename INDICES_TYPE, typename V>
__aicore__ inline void IndexFillSimdImpl<T, INDICES_TYPE, V>::Process()
{
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }
    ProcessMaskInit();
    SyncAll();
    AscendC::Simt::VF_CALL<IndexFillSimdImpl<T, INDICES_TYPE, V>::IndexFillSimtFill>(
        AscendC::Simt::Dim3(USED_THREAD), numValues, numDims, sparseUsedCoreNum, sparseBlockOffset, sparseDataNum,
        (__gm__ IDX_T*)(indices_.GetPhyAddr()), (__gm__ IDX_T*)(outputShape_.GetPhyAddr()),
        (__gm__ Y_T*)(values_.GetPhyAddr()), (__gm__ Y_T*)(y_.GetPhyAddr()));
}
}
#endif  // INDEX_FILL_SIMD_IMPL_H