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

constexpr uint32_t THREAD_NUM = 1024;

template <typename T_X, typename INDEX_TYPE, typename COM_T>
class InplaceIndexFillSimtImpl {
public:
    __aicore__ inline InplaceIndexFillSimtImpl(const InplaceIndexFill::InplaceIndexFillSimtTilingData* tilingData):tilingData_(tilingData) {};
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
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void InplaceIndexFillSimtImpl<T_X, INDEX_TYPE, COM_T>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR value)
{
    xGm_.SetGlobalBuffer((__gm__ T_X*)(x));
    valueGm_.SetGlobalBuffer((__gm__ T_X*)(value));
    indices_.SetGlobalBuffer((__gm__ INDEX_TYPE*)(indices));
    fillValue = valueGm_.GetValue(0);
}

// 核心操作
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void InplaceIndexFillSimtCompute(
    COM_T perBlockData, COM_T n, COM_T magic0, COM_T shift0, COM_T magic1, COM_T shift1, COM_T indicesNum, COM_T q,
    __gm__ INDEX_TYPE* indices, T_X fillValue, __gm__ T_X* x)
{
    uint32_t threadIdx = Simt::GetThreadIdx();
    COM_T curOffset = Simt::GetBlockIdx() * perBlockData;
    uint32_t threadNum = THREAD_NUM;

    for (COM_T i = threadIdx; i < perBlockData; i += threadNum) {
        COM_T curIdx = i + curOffset;
        COM_T pIdx = Simt::UintDiv(curIdx, magic0, shift0);
        COM_T mIdx = Simt::UintDiv(static_cast<COM_T>(curIdx - pIdx * (indicesNum * q)), magic1, shift1);
        COM_T qIdx = (curIdx - pIdx * (indicesNum * q)) - mIdx * q;
        COM_T nIdx = indices[mIdx] >= 0 ? indices[mIdx] : indices[mIdx] + n;
        if (nIdx < 0 && nIdx > n) {
            continue;
        }
        COM_T offset = pIdx * n * q + nIdx * q + qIdx;
        // AscendC::Simt::printf("!!!!!!!!!!Kernel Value!!!!!!!!!!\n x[offset]0 = %f;\n", x[offset]);
        x[offset] = fillValue;
        // AscendC::Simt::printf("!!!!!!!!!!Kernel Value!!!!!!!!!!\n x[offset]1 = %f;\n fillValue = %f;\n", x[offset], fillValue); 
    }
}
// 主函数
template <typename T_X, typename INDEX_TYPE, typename COM_T>
__aicore__ inline void InplaceIndexFillSimtImpl<T_X, INDEX_TYPE, COM_T>::Process()
{
    COM_T indicesNum = tilingData_->indicesNum;
    COM_T q = tilingData_->q;
    COM_T perBlockData = tilingData_->perBlockData;
    COM_T n = tilingData_->n;

    COM_T magic0 = 0;
    COM_T shift0 = 0;
    GetUintDivMagicAndShift(magic0, shift0, indicesNum * q);
    COM_T magic1 = 0;
    COM_T shift1 = 0;
    GetUintDivMagicAndShift(magic1, shift1, q);

    COM_T usedCoreNum = tilingData_->usedCoreNum;
    COM_T blockIdx = GetBlockIdx();

    // 执行打印，判断kernel侧传入数据是否正确
    COM_T p = tilingData_->p;
    AscendC::printf("!!!!!!!!!!Kernel Value!!!!!!!!!!\n p = %d;\n n = %d;\n q = %d;\n perBlockData = %d;\n usedCoreNum = %d;\n blockIdx = %d;\n", p, n, q, perBlockData, usedCoreNum, blockIdx);

    // 执行inplace_index_fill核心逻辑
    if (blockIdx == usedCoreNum - 1) {
        perBlockData = tilingData_->tailBlockData;
    }

    AscendC::Simt::VF_CALL<InplaceIndexFillSimtCompute<T_X, INDEX_TYPE, COM_T>>(
        AscendC::Simt::Dim3{THREAD_NUM}, perBlockData, n, magic0, shift0, magic1, shift1, indicesNum, q,
        (__gm__ INDEX_TYPE*)(indices_.GetPhyAddr()), fillValue, (__gm__ T_X*)(xGm_.GetPhyAddr()));
}

} // namespace InplaceIndexFillSimt

#endif // INPLACE_INDEX_FILL_SIMT_H_