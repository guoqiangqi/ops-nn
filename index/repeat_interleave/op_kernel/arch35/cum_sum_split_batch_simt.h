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
 * \file cum_sum_split_batch_simt.h
 * \brief
 */

#ifndef CUM_SUM_SPLIT_BATCH_SIMT_H
#define CUM_SUM_SPLIT_BATCH_SIMT_H

#include "op_kernel/platform_util.h"
#include "repeat_interleave_base.h"
#include "op_kernel/math_util.h"

namespace RepeatInterleave {
using namespace AscendC;

// constexpr uint32_t REPEAT_THREAD_NUM = 2048;


template <typename T, typename U, typename V, typename AddrType>
class SplitBatchSimt {
public:
    __aicore__ inline SplitBatchSimt(const RepeatInterleaveCumSumTilingData& tilingData)
        : tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace);

    __aicore__ inline void Process();

private:
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<U> repeatsGm_;
    AscendC::GlobalTensor<T> yGm_;
    AscendC::GlobalTensor<V> prefixSumGm_;

    // TPipe& pipe_;
    const RepeatInterleaveCumSumTilingData& tilingData_;

    AddrType curBatchCount_ = 0;
    AddrType inputBatchOffset_ = 0;
    AddrType outputBatchOffset_ = 0;
};

template <typename T, typename U, typename V, typename AddrType>
__aicore__ inline void SplitBatchSimt<T, U, V, AddrType>::Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x + GetBlockIdx() * tilingData_.eachCoreBatchCount * tilingData_.mergedDims[1] * tilingData_.mergedDims[2]);
    repeatsGm_.SetGlobalBuffer((__gm__ U*)repeats);
    yGm_.SetGlobalBuffer((__gm__ T*)y + GetBlockIdx() * tilingData_.eachCoreBatchCount * tilingData_.totalRepeatSum * tilingData_.mergedDims[2]);
    prefixSumGm_.SetGlobalBuffer((__gm__ V*)workspace);

    curBatchCount_ = (GetBlockIdx() == tilingData_.usedCoreNum - 1) ? tilingData_.tailCoreBatchCount : tilingData_.eachCoreBatchCount;
    inputBatchOffset_ = tilingData_.mergedDims[1] * tilingData_.mergedDims[2];
    outputBatchOffset_ = tilingData_.totalRepeatSum * tilingData_.mergedDims[2];
}


template <typename T, typename U, typename V, typename AddrType>
__aicore__ inline void SplitBatchSimt<T, U, V, AddrType>::Process()
{
    if (GetBlockIdx() >= tilingData_.usedCoreNum) {
        return;
    }

    uint32_t threadNumX = static_cast<uint32_t>(tilingData_->threadNumX);
    uint32_t threadNumY = static_cast<uint32_t>(tilingData_->threadNumY);
    uint32_t threadNumZ = static_cast<uint32_t>(tilingData_->threadNumZ);

    asc_vf_call<SimtRepeatSplitBatch<T, U, V, AddrType>>(
        dim3{threadNumX, threadNumY, threadNumZ}, curBatchCount_, tilingData_.mergedDims[1], inputBatchOffset_, outputBatchOffset_, tilingData_.mergedDims[2],
        (__gm__ T*)(xGm_.GetPhyAddr()), (__gm__ U*)(repeatsGm_.GetPhyAddr()), (__gm__ T*)(yGm_.GetPhyAddr()),
        (__gm__ V*)(prefixSumGm_.GetPhyAddr()));

}



} // namespace RepeatInterleave

#endif
