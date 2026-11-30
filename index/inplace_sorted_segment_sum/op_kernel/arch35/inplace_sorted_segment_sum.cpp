/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <type_traits>

#include "sorted_segment_sum_simd.h"
#include "sorted_segment_sum_simd_low_precision.h"
#include "sorted_segment_sum_simt.h"
#include "sorted_segment_sum_tiling_key.h"

template <uint32_t MODE>
__global__ __aicore__ void inplace_sorted_segment_sum(GM_ADDR var, GM_ADDR value, GM_ADDR sorted_indices,
                                                      GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SortedSegmentSumTilingData);
    GET_TILING_DATA_WITH_STRUCT(SortedSegmentSumTilingData, data, tiling);
    if constexpr (MODE == SORTED_SEGMENT_SIMD) {
        if constexpr (std::is_same_v<DTYPE_VAR, float>) {
            SortedSegmentSum::SimdSegmentSum<DTYPE_SORTED_INDICES> op;
            op.Run(var, value, sorted_indices, data);
        } else {
            SortedSegmentSum::LowPrecisionSegmentSum<DTYPE_VAR, DTYPE_SORTED_INDICES> op;
            op.Run(var, value, sorted_indices, data);
        }
    } else {
        asc_vf_call<SortedSegmentSum::SumSegments<DTYPE_VAR, DTYPE_SORTED_INDICES>>(
            dim3(SORTED_SEGMENT_SUM_THREADS), reinterpret_cast<__gm__ DTYPE_VAR*>(var),
            reinterpret_cast<__gm__ DTYPE_VAR*>(value), reinterpret_cast<__gm__ DTYPE_SORTED_INDICES*>(sorted_indices),
            data.indicesCount, data.varDimNum, data.innerSize, data.outputElements, AscendC::GetBlockIdx(),
            data.usedCoreNum);
    }
}
