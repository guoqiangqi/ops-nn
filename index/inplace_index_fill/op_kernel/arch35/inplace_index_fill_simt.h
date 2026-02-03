/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file inplace_index_fill_simt.h
 * \brief
 */
#ifdef INPLACE_INDEX_FILL_SIMT_H_
#define INPLACE_INDEX_FILL_SIMT_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "inplace_index_fill_struct.h"

namespace InplaceIndexFillSimt {
using using namespace AscendC;
constexpr uint32_t THREAD_NUM = InplaceIndexFillSimtTilingData.threadNum;

template <typename T_X, typename INDEX_TYPE>
class InplaceIndexFIllSimtImpl {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value);

private:
    AscendC::GlobalTensor<T_X> xGm_;
    AscendC::GlobalTensor<V> valueGm_;
    AscendC::GlobalTensor<INDEX_TYPE> indices_;
    // uint32_t blockIdx_ = 0;
    // int64_t offset_ = 0;
    T_X fillValue;
    const InplaceIndexFill::InplaceIndexFillSimtTilingData* tilingData_;
};

// 初始化
template <typename T_X, typename INDEX_TYPE>
__aicore__ inline void InplaceIndexFillSimtImpl<T_X, INDEX_TYPE>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value)
{
    xGm_.SetGlobalBuffer((__gm__ T_X*)(x) + offset_);
    valueGm_.SetGlobalBuffer((__gm__ T_X*)(value));
    indices_.SetGlobalBuffer((__gm__ INDEX_TYPE*)(indices));
    fillValue = valueGm_.GetValue(0);
}

// 核心操作
template <typename T_X, typename INDEX_TYPE>
__simt_vf__ __aicore__
LAUNCH_BOUND(THREAD_NUM) inline void InplaceIndexFillSimtCompute()
{
    for (T_X i = threadIdx; i < curCoreData; i += threadNum) {
        uint64_t curIdx = i + ? ? ? ? ;
        // sliceId = i / (tilingData->p * tilingData->q);
        T_X sliceId = Simt::UintDiv(i, magic, shift);
        uint64_t innerId = curIdx - sliceIdx * (tilingData->p * tilingData->q);
        uint64_t nIdx = indices[sliceId];
        uint64_t pIdx = innerId / tilingData->q;         // 这里快除？
        uint64_t qOffset = innerId - pIdx* tilingData->q // innerId % tilingData->q;
                                         uint64_t offset =
                               pIdx * tilingData->n * tilingData->q + nIdx * tilingData->q + qOffset;
        x[offset] = value;
    }
}
// 主函数
template <typename T_X, typename INDEX_TYPE>
__aicore__ inline void InplaceIndexFillSimtImpl<T_X, INDEX_TYPE>::Process()
{
    T_X threadIdx = static_cast<T_X>(Simt::GetThreadIdx());
    // T_X totalSize = tilingData->totalDataSize;
    T_X curOffset = static_cast<T_X>(Simt::GetBlockIdx() * tilingData_->perBlockData);
    T_X perBlockData = static_cast<T_X>(tilingData_->perBlockData);
    T_X threadNum = THREAD_NUM;

    T_X magic0 = 0;
    T_X shift0 = 0;
    GetUintDivMagicAndShift(magic0, shift0, static_cast<T_X>(tilingData_->p * tilingData_->q));
    T_X magic1 = 0;
    T_X shift1 = 0;
    GetUintDivMagicAndShift(magic1, shift1, static_cast<T_X>(tilingData_->q));

    // 执行inplace_index_fill核心逻辑
    AscendC::Simt::VF_CALL<InplaceIndexFillSimtCompute<T_X>>(
        AscendC::Simt::Dim3{THREAD_NUM}, (__gm__ T_X*)x_.GetPhyAddr(), (__gm__ INDEX_TYPE*)indices_.GetPhyAddr(),
        fillValue);
}

} // namespace InplaceIndexFillSimt

#endif // INPLACE_INDEX_FILL_SIMT_H_