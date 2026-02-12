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
#ifndef INPLACE_INDEX_FILL_SIMT_H_
#define INPLACE_INDEX_FILL_SIMT_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "inplace_index_fill_struct.h"

namespace InplaceIndexFillSimt {
using namespace AscendC;

constexpr uint32_t THREAD_NUM = 512;

template <typename T_X, typename INDEX_TYPE, typename V>
class InplaceIndexFillSimtImpl {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value);
    __aicore__ inline void Process();

private:
    AscendC::GlobalTensor<T_X> xGm_;
    AscendC::GlobalTensor<T_X> valueGm_;
    AscendC::GlobalTensor<INDEX_TYPE> indices_;
    T_X fillValue;
    const InplaceIndexFill::InplaceIndexFillSimtTilingData* tilingData_;
};

// 初始化
template <typename T_X, typename INDEX_TYPE, typename V>
__aicore__ inline void InplaceIndexFillSimtImpl<T_X, INDEX_TYPE, V>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value)
{
    xGm_.SetGlobalBuffer((__gm__ T_X*)(x));
    valueGm_.SetGlobalBuffer((__gm__ T_X*)(value));
    indices_.SetGlobalBuffer((__gm__ INDEX_TYPE*)(indices));
    fillValue = valueGm_.GetValue(0);
}

// 核心操作
template <typename T_X, typename INDEX_TYPE, typename V>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void InplaceIndexFillSimtCompute(
    V threadIdx, V perBlockData, V threadNum, V curOffset, V magic0, V shift0, V magic1, V shift1, V indicesNum, V q,
    __gm__ INDEX_TYPE* indices, V n, T_X value, __gm__ T_X* x)
{
    for (V i = threadIdx; i < perBlockData; i += threadNum) {
        V curIdx = i + curOffset;
        V pIdx = Simt::UintDiv(curIdx, magic0, shift0);
        V mIdx = Simt::UintDiv(static_cast<V>(curIdx - pIdx * (indicesNum * q)), magic1, shift1);
        V qIdx = (curIdx - pIdx * (indicesNum * q)) - mIdx * q;
        V nIdx = indices[mIdx] >= 0 ? indices[mIdx] : indices[mIdx] + n;
        V offset = pIdx * n * q + nIdx * q + qIdx;
        x[offset] = value;
    }
}
// 主函数
template <typename T_X, typename INDEX_TYPE, typename V>
__aicore__ inline void InplaceIndexFillSimtImpl<T_X, INDEX_TYPE, V>::Process()
{
    V threadIdx = static_cast<T_X>(Simt::GetThreadIdx());
    V curOffset = static_cast<T_X>(Simt::GetBlockIdx() * tilingData_->perBlockData);
    V perBlockData = static_cast<T_X>(tilingData_->perBlockData);
    V threadNum = THREAD_NUM;
    V indicesNum = static_cast<T_X>(tilingData_->indicesNum);
    V q = static_cast<T_X>(tilingData_->q);
    V n = static_cast<T_X>(tilingData_->n);
    V totalSize = tilingData_->totalDataSize;

    V magic0 = 0;
    V shift0 = 0;
    GetUintDivMagicAndShift(magic0, shift0, indicesNum * q);
    V magic1 = 0;
    V shift1 = 0;
    GetUintDivMagicAndShift(magic1, shift1, q);

    V usedCoreNum = static_cast<T_X>(tilingData_->usedCoreNum);
    V blockIdx = Simt::GetBlockIdx();
    // 执行inplace_index_fill核心逻辑
    if (blockIdx == usedCoreNum - 1) {
        perBlockData = static_cast<V>(tilingData_->tailBlockData);
    }

    AscendC::Simt::VF_CALL<InplaceIndexFillSimtCompute<T_X>>(
        AscendC::Simt::Dim3{THREAD_NUM}, threadIdx, perBlockData, threadNum, curOffset, magic0, shift0, magic1, shift1,
        indicesNum, q, (__gm__ INDEX_TYPE*)(indices_.GetPhyAddr()), n, fillValue, (__gm__ T_X*)(xGm_.GetPhyAddr()));
}

} // namespace InplaceIndexFillSimt

#endif // INPLACE_INDEX_FILL_SIMT_H_