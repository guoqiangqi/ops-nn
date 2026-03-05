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
    GlobalTensor<TX> outputGm_;
    GlobalTensor<TIDX> indicesGm_;
    GlobalTensor<int32_t> posIdxGm_;
    GlobalTensor<TX> valuesGm_;

    TBuf<TPosition::VECCALC> tilingBuf_;
};
}  // namespace AscendC

#endif // INDEX_PUT_WITH_SORT_V2_H